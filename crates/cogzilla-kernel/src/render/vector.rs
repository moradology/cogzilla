//! 2-band `(U, V)` vector-field frame rotation, physical kinematics (`divergence`,
//! `vorticity`, `shear_strain`), Mapbox/Deck.gl `wind_png` encoding, and glyph rendering.

use bytes::Bytes;
use cogzilla_proj::{CoordPlan, CrsModel, GRID_DIM, GeoMetricRow};
use cogzilla_raster::Affine2D;

use crate::jpeg_fast::encode_jpeg_rgba;
use crate::png_fast::encode_filtered_png_depth;
use crate::source::BandSource;
use crate::webp_fast::encode_webp_rgba;

use super::dem::{encode_scalar_plane, sample_halo_plane_into};
use super::{
    OutputFormat, ResampleMode, SingleBandStyle, empty_tile_bytes, encode_rgba_tile, fill_uv_row,
    sample_bilinear, sample_nearest,
};

pub use cogzilla_raster::vector::{
    UvFrame, VectorFieldAlgorithm, VectorKinematicsKind, VectorUnits,
};

/// Vector speed magnitude `sqrt(u^2 + v^2)`, returning `NaN` when either component is non-finite.
#[inline]
pub fn vector_magnitude(u: f32, v: f32) -> f32 {
    if u.is_finite() && v.is_finite() {
        u.hypot(v)
    } else {
        f32::NAN
    }
}

/// Compass "toward" bearing in `[0, 360)` degrees clockwise from North (`0=N, 90=E, 180=S, 270=W`).
#[inline]
pub fn vector_direction(u: f32, v: f32) -> f32 {
    if u.is_finite() && v.is_finite() {
        u.atan2(v).to_degrees().rem_euclid(360.0)
    } else {
        f32::NAN
    }
}

/// WMO meteorological "from" bearing in `[0, 360)` degrees (`atan2(-u, -v)`).
#[inline]
pub fn vector_from_bearing_deg(u: f32, v: f32) -> f32 {
    if u.is_finite() && v.is_finite() {
        (-u).atan2(-v).to_degrees().rem_euclid(360.0)
    } else {
        f32::NAN
    }
}

#[inline(always)]
fn mul_2x2(a: [[f64; 2]; 2], b: [[f64; 2]; 2]) -> [[f64; 2]; 2] {
    [
        [
            a[0][0] * b[0][0] + a[0][1] * b[1][0],
            a[0][0] * b[0][1] + a[0][1] * b[1][1],
        ],
        [
            a[1][0] * b[0][0] + a[1][1] * b[1][0],
            a[1][0] * b[0][1] + a[1][1] * b[1][1],
        ],
    ]
}

#[inline(always)]
fn transpose_2x2(m: [[f64; 2]; 2]) -> [[f64; 2]; 2] {
    [[m[0][0], m[1][0]], [m[0][1], m[1][1]]]
}

/// Amortized `17x17` control grid storing the local `(u_src, v_src) -> (u_out, v_out)`
/// orthonormal vector rotation across a destination grid (and its `halo` border).
///
/// Cells with rapid angular variation (such as Polar Stereographic tiles enclosing a pole)
/// automatically fall back to exact per-point Jacobian evaluation.
#[derive(Clone)]
pub struct VectorFrameGrid {
    identity: bool,
    cos_g: [f64; GRID_DIM * GRID_DIM],
    sin_g: [f64; GRID_DIM * GRID_DIM],
    cell_needs_exact: [bool; (GRID_DIM - 1) * (GRID_DIM - 1)],
    pad_min_x: f64,
    pad_max_y: f64,
    step_x: f64,
    step_y: f64,
    src_crs: CrsModel,
    dst_crs: CrsModel,
    px_rot: [[f64; 2]; 2],
    use_src_frame: bool,
    rotate_to_dst: bool,
}

impl VectorFrameGrid {
    /// Build a `VectorFrameGrid` covering `(out_w + 2*halo) x (out_h + 2*halo)` pixels
    /// anchored on `dst_bounds = [min_x, min_y, max_x, max_y]` in `dst_crs`.
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        src_crs: &CrsModel,
        src_pixel_to_crs: &Affine2D,
        dst_crs: &CrsModel,
        dst_bounds: [f64; 4],
        out_w: usize,
        out_h: usize,
        halo: usize,
        uv_frame: UvFrame,
        cf_standard_names: Option<(&str, &str)>,
        rotate_to_dst: bool,
    ) -> Self {
        let src_cyl = src_crs.is_cylindrical_or_geographic();
        let eff_frame = uv_frame.resolve(src_cyl, src_pixel_to_crs.is_axis_aligned(), cf_standard_names);
        let use_src_frame = eff_frame == UvFrame::Grid;
        let px_rot = if use_src_frame {
            src_pixel_to_crs.pixel_axes_rotation()
        } else {
            [[1.0, 0.0], [0.0, 1.0]]
        };
        let src_has_conv = !src_crs.is_cylindrical_or_geographic();
        let dst_has_conv = rotate_to_dst && !dst_crs.is_cylindrical_or_geographic();
        let px_is_identity = px_rot == [[1.0, 0.0], [0.0, 1.0]];
        let identity = (!use_src_frame || (!src_has_conv && px_is_identity)) && !dst_has_conv;

        let step_x = ((dst_bounds[2] - dst_bounds[0]) / (out_w.max(1) as f64)).abs().max(1e-12);
        let step_y = ((dst_bounds[3] - dst_bounds[1]) / (out_h.max(1) as f64)).abs().max(1e-12);
        let pad_min_x = dst_bounds[0] - (halo as f64) * step_x;
        let pad_max_y = dst_bounds[3] + (halo as f64) * step_y;

        if identity {
            return Self {
                identity: true,
                cos_g: [1.0; GRID_DIM * GRID_DIM],
                sin_g: [0.0; GRID_DIM * GRID_DIM],
                cell_needs_exact: [false; (GRID_DIM - 1) * (GRID_DIM - 1)],
                pad_min_x,
                pad_max_y,
                step_x,
                step_y,
                src_crs: src_crs.clone(),
                dst_crs: dst_crs.clone(),
                px_rot,
                use_src_frame,
                rotate_to_dst,
            };
        }

        let rw = (out_w + 2 * halo).max(1);
        let rh = (out_h + 2 * halo).max(1);
        let mut cos_g = [1.0f64; GRID_DIM * GRID_DIM];
        let mut sin_g = [0.0f64; GRID_DIM * GRID_DIM];
        let mut valid_g = [false; GRID_DIM * GRID_DIM];

        for gy in 0..GRID_DIM {
            let py = (gy as f64 / (GRID_DIM - 1) as f64) * ((rh - 1) as f64);
            let dy = pad_max_y - (py + 0.5) * step_y;
            for gx in 0..GRID_DIM {
                let px = (gx as f64 / (GRID_DIM - 1) as f64) * ((rw - 1) as f64);
                let dx = pad_min_x + (px + 0.5) * step_x;
                let idx = gy * GRID_DIM + gx;
                if let Some((c, s)) = Self::eval_cs_at(
                    src_crs,
                    dst_crs,
                    px_rot,
                    use_src_frame,
                    rotate_to_dst,
                    dx,
                    dy,
                ) {
                    cos_g[idx] = c;
                    sin_g[idx] = s;
                    valid_g[idx] = true;
                }
            }
        }

        let mut cell_needs_exact = [false; (GRID_DIM - 1) * (GRID_DIM - 1)];
        for cy in 0..(GRID_DIM - 1) {
            for cx in 0..(GRID_DIM - 1) {
                let i00 = cy * GRID_DIM + cx;
                let i10 = i00 + 1;
                let i01 = i00 + GRID_DIM;
                let i11 = i01 + 1;
                let all_ok = valid_g[i00] && valid_g[i10] && valid_g[i01] && valid_g[i11];
                let rapid = !all_ok
                    || (cos_g[i00] * cos_g[i10] + sin_g[i00] * sin_g[i10]) < 0.90
                    || (cos_g[i00] * cos_g[i01] + sin_g[i00] * sin_g[i01]) < 0.90
                    || (cos_g[i10] * cos_g[i11] + sin_g[i10] * sin_g[i11]) < 0.90
                    || (cos_g[i01] * cos_g[i11] + sin_g[i01] * sin_g[i11]) < 0.90;
                cell_needs_exact[cy * (GRID_DIM - 1) + cx] = rapid;
            }
        }

        Self {
            identity: false,
            cos_g,
            sin_g,
            cell_needs_exact,
            pad_min_x,
            pad_max_y,
            step_x,
            step_y,
            src_crs: src_crs.clone(),
            dst_crs: dst_crs.clone(),
            px_rot,
            use_src_frame,
            rotate_to_dst,
        }
    }

    #[inline]
    fn eval_cs_at(
        src_crs: &CrsModel,
        dst_crs: &CrsModel,
        px_rot: [[f64; 2]; 2],
        use_src_frame: bool,
        rotate_to_dst: bool,
        dx: f64,
        dy: f64,
    ) -> Option<(f64, f64)> {
        let mut mat = if use_src_frame {
            let (lon, lat) = dst_crs.to_lonlat_deg(dx, dy);
            if !lon.is_finite() || !lat.is_finite() {
                return None;
            }
            let (sx, sy) = src_crs.from_lonlat_deg(lon, lat);
            let src_frame = src_crs.local_east_north_frame(sx, sy)?;
            mul_2x2(src_frame, px_rot)
        } else {
            [[1.0, 0.0], [0.0, 1.0]]
        };
        if rotate_to_dst && let Some(dst_frame) = dst_crs.local_east_north_frame(dx, dy) {
            mat = mul_2x2(transpose_2x2(dst_frame), mat);
        }
        let c = mat[0][0];
        let s = mat[0][1];
        let len = c.hypot(s);
        if len.is_finite() && len > 1e-12 {
            Some((c / len, s / len))
        } else {
            None
        }
    }

    /// True if this transform is the exact identity everywhere.
    #[inline]
    pub const fn is_identity(&self) -> bool {
        self.identity
    }

    /// Sample `(cos, sin)` at floating-point padded grid coordinates `(px_g, py_g)`.
    #[inline]
    pub fn cos_sin_at(&self, px_g: f64, py_g: f64, rw: usize, rh: usize) -> (f64, f64) {
        if self.identity {
            return (1.0, 0.0);
        }
        let fx = if rw > 1 {
            (px_g / ((rw - 1) as f64)).clamp(0.0, 1.0) * ((GRID_DIM - 1) as f64)
        } else {
            0.0
        };
        let fy = if rh > 1 {
            (py_g / ((rh - 1) as f64)).clamp(0.0, 1.0) * ((GRID_DIM - 1) as f64)
        } else {
            0.0
        };
        let cx = (fx.floor() as usize).min(GRID_DIM - 2);
        let cy = (fy.floor() as usize).min(GRID_DIM - 2);
        if self.cell_needs_exact[cy * (GRID_DIM - 1) + cx] {
            let dx = self.pad_min_x + (px_g + 0.5) * self.step_x;
            let dy = self.pad_max_y - (py_g + 0.5) * self.step_y;
            if let Some(cs) = Self::eval_cs_at(
                &self.src_crs,
                &self.dst_crs,
                self.px_rot,
                self.use_src_frame,
                self.rotate_to_dst,
                dx,
                dy,
            ) {
                return cs;
            }
        }
        let tx = fx - (cx as f64);
        let ty = fy - (cy as f64);
        let i00 = cy * GRID_DIM + cx;
        let i10 = i00 + 1;
        let i01 = i00 + GRID_DIM;
        let i11 = i01 + 1;
        let w00 = (1.0 - tx) * (1.0 - ty);
        let w10 = tx * (1.0 - ty);
        let w01 = (1.0 - tx) * ty;
        let w11 = tx * ty;
        let c = self.cos_g[i00] * w00
            + self.cos_g[i10] * w10
            + self.cos_g[i01] * w01
            + self.cos_g[i11] * w11;
        let s = self.sin_g[i00] * w00
            + self.sin_g[i10] * w10
            + self.sin_g[i01] * w01
            + self.sin_g[i11] * w11;
        let len = c.hypot(s);
        if len > 1e-12 {
            (c / len, s / len)
        } else {
            (1.0, 0.0)
        }
    }

    /// Rotate a single `(u, v)` sample at padded grid coordinates `(px_g, py_g)`.
    #[inline]
    pub fn rotate_sample(&self, px_g: f64, py_g: f64, rw: usize, rh: usize, u: f32, v: f32) -> (f32, f32) {
        if self.identity || !u.is_finite() || !v.is_finite() {
            return (u, v);
        }
        let (c, s) = self.cos_sin_at(px_g, py_g, rw, rh);
        let uf = u as f64;
        let vf = v as f64;
        ((c * uf + s * vf) as f32, (-s * uf + c * vf) as f32)
    }

    /// Rotate a single `(u, v)` sample directly at world coordinates `(wx, wy)` in `dst_crs`.
    #[inline]
    pub fn rotate_sample_at_world(
        &self,
        wx: f64,
        wy: f64,
        rw: usize,
        rh: usize,
        u: f32,
        v: f32,
    ) -> (f32, f32) {
        if self.identity || !u.is_finite() || !v.is_finite() {
            return (u, v);
        }
        let px_g = (wx - self.pad_min_x) / self.step_x - 0.5;
        let py_g = (self.pad_max_y - wy) / self.step_y - 0.5;
        self.rotate_sample(px_g, py_g, rw, rh, u, v)
    }

    /// Rotate paired `(u_plane, v_plane)` buffers of dimension `rw x rh` in place.
    pub fn rotate_planes_in_place(&self, u_plane: &mut [f32], v_plane: &mut [f32], rw: usize, rh: usize) {
        if self.identity {
            return;
        }
        for py in 0..rh {
            let row_off = py * rw;
            for px in 0..rw {
                let idx = row_off + px;
                let u = u_plane[idx];
                let v = v_plane[idx];
                if u.is_finite() && v.is_finite() {
                    let (ur, vr) = self.rotate_sample(px as f64, py as f64, rw, rh, u, v);
                    u_plane[idx] = ur;
                    v_plane[idx] = vr;
                }
            }
        }
    }
}

/// Evaluate 3x3 finite-difference horizontal vector kinematics (`divergence`, `vorticity`, or
/// `shear_strain`) in `s^-1` from rotated `(u_east, v_north)` halo-padded planes of size
/// `(w + 2*halo) x (h + 2*halo)` (`halo >= 1`), applying per-row WGS84 ground-meter spacing and
/// spherical metric convergence terms (`-v * tan(lat)/R` for divergence, `+u * tan(lat)/R` for vorticity).
pub fn eval_vector_kinematics(
    u_ring: &[f32],
    v_ring: &[f32],
    w: usize,
    h: usize,
    halo: usize,
    metric_rows: &[GeoMetricRow],
    kind: VectorKinematicsKind,
) -> Vec<f32> {
    let mut out = vec![f32::NAN; w * h];
    if w == 0 || h == 0 || halo == 0 || metric_rows.len() < h {
        return out;
    }
    let rw = w + 2 * halo;
    for py in 0..h {
        let row_metric = metric_rows[py];
        let r = py + halo;
        let r_n = (r - 1) * rw;
        let r_c = r * rw;
        let r_s = (r + 1) * rw;
        let out_off = py * w;
        for px in 0..w {
            let c = px + halo;
            let uc = u_ring[r_c + c] as f64;
            let vc = v_ring[r_c + c] as f64;
            if !uc.is_finite() || !vc.is_finite() {
                continue;
            }
            let uw = u_ring[r_c + c - 1] as f64;
            let ue = u_ring[r_c + c + 1] as f64;
            let un = u_ring[r_n + c] as f64;
            let us = u_ring[r_s + c] as f64;

            let vw = v_ring[r_c + c - 1] as f64;
            let ve = v_ring[r_c + c + 1] as f64;
            let vn = v_ring[r_n + c] as f64;
            let vs = v_ring[r_s + c] as f64;

            let du_dx = if ue.is_finite() && uw.is_finite() {
                0.5 * (ue - uw) * row_metric.inv_dx_m
            } else if ue.is_finite() {
                (ue - uc) * row_metric.inv_dx_m
            } else if uw.is_finite() {
                (uc - uw) * row_metric.inv_dx_m
            } else {
                0.0
            };

            let dv_dx = if ve.is_finite() && vw.is_finite() {
                0.5 * (ve - vw) * row_metric.inv_dx_m
            } else if ve.is_finite() {
                (ve - vc) * row_metric.inv_dx_m
            } else if vw.is_finite() {
                (vc - vw) * row_metric.inv_dx_m
            } else {
                0.0
            };

            // Row `r - 1` is North (+y), row `r + 1` is South (-y).
            let du_dy = if un.is_finite() && us.is_finite() {
                0.5 * (un - us) * row_metric.inv_dy_m
            } else if un.is_finite() {
                (un - uc) * row_metric.inv_dy_m
            } else if us.is_finite() {
                (uc - us) * row_metric.inv_dy_m
            } else {
                0.0
            };

            let dv_dy = if vn.is_finite() && vs.is_finite() {
                0.5 * (vn - vs) * row_metric.inv_dy_m
            } else if vn.is_finite() {
                (vn - vc) * row_metric.inv_dy_m
            } else if vs.is_finite() {
                (vc - vs) * row_metric.inv_dy_m
            } else {
                0.0
            };

            let val = match kind {
                VectorKinematicsKind::Divergence => {
                    du_dx + dv_dy - vc * row_metric.tan_lat_over_r
                }
                VectorKinematicsKind::Vorticity => {
                    dv_dx - du_dy + uc * row_metric.tan_lat_over_r
                }
                VectorKinematicsKind::ShearStrain => {
                    let d1 = du_dx - dv_dy + vc * row_metric.tan_lat_over_r;
                    let d2 = dv_dx + du_dy - uc * row_metric.tan_lat_over_r;
                    d1.hypot(d2)
                }
            };
            out[out_off + px] = val as f32;
        }
    }
    out
}

/// Resolve `[u_min, u_max, v_min, v_max]` for `wind_png` encoding, using caller overrides when
/// supplied or computing tight non-degenerate bounds over finite pixels.
pub fn resolve_vector_ranges(
    u_plane: &[f32],
    v_plane: &[f32],
    u_range: Option<(f32, f32)>,
    v_range: Option<(f32, f32)>,
) -> [f32; 4] {
    let mut u_lo = f32::INFINITY;
    let mut u_hi = f32::NEG_INFINITY;
    let mut v_lo = f32::INFINITY;
    let mut v_hi = f32::NEG_INFINITY;
    if u_range.is_none() || v_range.is_none() {
        for (&u, &v) in u_plane.iter().zip(v_plane.iter()) {
            if u.is_finite() && v.is_finite() {
                u_lo = u_lo.min(u);
                u_hi = u_hi.max(u);
                v_lo = v_lo.min(v);
                v_hi = v_hi.max(v);
            }
        }
    }
    let fix = |pair: Option<(f32, f32)>, lo: f32, hi: f32| -> (f32, f32) {
        let (a, b) = match pair {
            Some((x, y)) if x.is_finite() && y.is_finite() => (x.min(y), x.max(y)),
            _ if lo.is_finite() && hi.is_finite() => (lo, hi),
            _ => (-1.0, 1.0),
        };
        if (b - a).abs() < 1e-6 {
            (a - 0.5, b + 0.5)
        } else {
            (a, b)
        }
    };
    let (u0, u1) = fix(u_range, u_lo, u_hi);
    let (v0, v1) = fix(v_range, v_lo, v_hi);
    [u0, u1, v0, v1]
}

/// Pack rotated `(u, v)` planes into interleaved `RGBA8` (`R=u_norm, G=v_norm, B=speed_norm, A=mask`).
pub fn pack_wind_rgba8(u_plane: &[f32], v_plane: &[f32], range: [f32; 4]) -> (Vec<u8>, bool) {
    let [u_min, u_max, v_min, v_max] = range;
    let u_span = (u_max - u_min).max(1e-12);
    let v_span = (v_max - v_min).max(1e-12);
    let max_speed = u_min.abs().max(u_max.abs()).hypot(v_min.abs().max(v_max.abs())).max(1e-6);
    let n = u_plane.len().min(v_plane.len());
    let mut rgba = vec![0u8; n * 4];
    let mut all_opaque = true;
    for i in 0..n {
        let u = u_plane[i];
        let v = v_plane[i];
        if u.is_finite() && v.is_finite() {
            let r = (((u - u_min) / u_span) * 255.0).round().clamp(0.0, 255.0) as u8;
            let g = (((v - v_min) / v_span) * 255.0).round().clamp(0.0, 255.0) as u8;
            let b = ((u.hypot(v) / max_speed) * 255.0).round().clamp(0.0, 255.0) as u8;
            rgba[i * 4] = r;
            rgba[i * 4 + 1] = g;
            rgba[i * 4 + 2] = b;
            rgba[i * 4 + 3] = 255;
        } else {
            all_opaque = false;
        }
    }
    (rgba, all_opaque)
}

/// Pack rotated `(u, v)` planes into a 16-bit RGBA PNG (`color_type=6, bit_depth=16`).
pub fn encode_wind_png_16(
    u_plane: &[f32],
    v_plane: &[f32],
    w: u32,
    h: u32,
    range: [f32; 4],
) -> Bytes {
    let [u_min, u_max, v_min, v_max] = range;
    let u_span = (u_max - u_min).max(1e-12) as f64;
    let v_span = (v_max - v_min).max(1e-12) as f64;
    let max_speed = (u_min.abs().max(u_max.abs()) as f64)
        .hypot(v_min.abs().max(v_max.abs()) as f64)
        .max(1e-6);
    let wu = w as usize;
    let hu = h as usize;
    let row_stride = 1 + wu * 8;
    let mut filtered = vec![0u8; hu * row_stride];
    for py in 0..hu {
        let row_out = &mut filtered[py * row_stride..(py + 1) * row_stride];
        row_out[0] = 0;
        let pixels = &mut row_out[1..];
        let src_off = py * wu;
        for px in 0..wu {
            let u = u_plane[src_off + px];
            let v = v_plane[src_off + px];
            if u.is_finite() && v.is_finite() {
                let r = ((((u - u_min) as f64) / u_span) * 65535.0)
                    .round()
                    .clamp(0.0, 65535.0) as u16;
                let g = ((((v - v_min) as f64) / v_span) * 65535.0)
                    .round()
                    .clamp(0.0, 65535.0) as u16;
                let b = (((u as f64).hypot(v as f64) / max_speed) * 65535.0)
                    .round()
                    .clamp(0.0, 65535.0) as u16;
                let o = px * 8;
                pixels[o..o + 2].copy_from_slice(&r.to_be_bytes());
                pixels[o + 2..o + 4].copy_from_slice(&g.to_be_bytes());
                pixels[o + 4..o + 6].copy_from_slice(&b.to_be_bytes());
                pixels[o + 6..o + 8].copy_from_slice(&65535u16.to_be_bytes());
            }
        }
    }
    encode_filtered_png_depth(w, h, 6, 16, &filtered)
}

/// Format `[u_min, u_max, v_min, v_max]` for the `X-Vector-Range` HTTP response header.
#[inline]
pub fn format_vector_range_header(range: [f32; 4]) -> String {
    format!("{},{},{},{}", range[0], range[1], range[2], range[3])
}

#[inline]
fn encode_rgba_bytes(
    rgba: Vec<u8>,
    all_opaque: bool,
    w: u32,
    h: u32,
    fmt: OutputFormat,
) -> Bytes {
    match fmt {
        OutputFormat::RawRgba => Bytes::from(rgba),
        OutputFormat::Png if w == h => encode_rgba_tile(&rgba, w, all_opaque, fmt),
        OutputFormat::Png => {
            let wu = w as usize;
            let hu = h as usize;
            let stride = 1 + wu * 4;
            let mut filtered = vec![0u8; hu * stride];
            for py in 0..hu {
                filtered[py * stride] = 0;
                filtered[py * stride + 1..(py + 1) * stride]
                    .copy_from_slice(&rgba[py * wu * 4..(py + 1) * wu * 4]);
            }
            encode_filtered_png_depth(w, h, 6, 8, &filtered)
        }
        OutputFormat::Webp { quality } => encode_webp_rgba(w, h, &rgba, quality),
        OutputFormat::Jpeg { quality } => encode_jpeg_rgba(w, h, &rgba, quality),
        OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64 => {
            let n = (w as usize) * (h as usize);
            let mut planes = vec![0u8; n * 4 * 4];
            let (rp, rest) = planes.split_at_mut(n * 4);
            let (gp, rest) = rest.split_at_mut(n * 4);
            let (bp, ap) = rest.split_at_mut(n * 4);
            for i in 0..n {
                let off = i * 4;
                rp[off..off + 4].copy_from_slice(&f32::from(rgba[off]).to_le_bytes());
                gp[off..off + 4].copy_from_slice(&f32::from(rgba[off + 1]).to_le_bytes());
                bp[off..off + 4].copy_from_slice(&f32::from(rgba[off + 2]).to_le_bytes());
                ap[off..off + 4].copy_from_slice(&f32::from(rgba[off + 3]).to_le_bytes());
            }
            Bytes::from(planes)
        }
    }
}

/// Encode `wind_png` (`bit_depth=8` or `16`) into the requested output format, returning
/// `(encoded_bytes, resolved_range)`.
pub fn encode_wind_png_output(
    u_plane: &[f32],
    v_plane: &[f32],
    w: u32,
    h: u32,
    bit_depth: u8,
    u_range: Option<(f32, f32)>,
    v_range: Option<(f32, f32)>,
    fmt: OutputFormat,
) -> (Bytes, [f32; 4]) {
    let range = resolve_vector_ranges(u_plane, v_plane, u_range, v_range);
    if bit_depth == 16 && matches!(fmt, OutputFormat::Png) {
        return (encode_wind_png_16(u_plane, v_plane, w, h, range), range);
    }
    let (rgba, all_opaque) = pack_wind_rgba8(u_plane, v_plane, range);
    (encode_rgba_bytes(rgba, all_opaque, w, h, fmt), range)
}

#[derive(Debug, Clone, Copy)]
struct VectorGlyphSample {
    ax_edge: f64,
    ay_edge: f64,
    lat_deg: f64,
    u_screen: f32,
    v_screen: f32,
}

/// Enumerate deterministic global lattice glyph anchors `(ax_edge, ay_edge, wx, wy)` inside
/// `[-halo .. w + halo, -halo .. h + halo]`, invariant across adjacent tiles and stitched bboxes.
fn global_lattice_anchors(
    dst_bounds: [f64; 4],
    w: usize,
    h: usize,
    halo: f64,
    spacing_px: u16,
) -> Vec<(f64, f64, f64, f64)> {
    let step_px = (spacing_px as i64).max(8);
    let step_x = ((dst_bounds[2] - dst_bounds[0]) / (w.max(1) as f64)).abs().max(1e-12);
    let step_y = ((dst_bounds[3] - dst_bounds[1]) / (h.max(1) as f64)).abs().max(1e-12);
    let half_step = step_px / 2;

    let gx_min = (dst_bounds[0] / step_x) - halo;
    let gx_max = (dst_bounds[0] / step_x) + (w as f64) + halo;
    let ix_start = ((gx_min - 0.5 - half_step as f64) / step_px as f64).floor() as i64;
    let ix_end = ((gx_max - 0.5 - half_step as f64) / step_px as f64).ceil() as i64;

    let gy_max = (dst_bounds[3] / step_y) + halo;
    let gy_min = (dst_bounds[3] / step_y) - (h as f64) - halo;
    let iy_start = ((gy_min + 0.5 - half_step as f64) / step_px as f64).floor() as i64;
    let iy_end = ((gy_max + 0.5 - half_step as f64) / step_px as f64).ceil() as i64;

    let xs: Vec<(f64, f64)> = (ix_start..=ix_end)
        .filter_map(|ix| {
            let col_g = ix * step_px + half_step;
            let wx = (col_g as f64 + 0.5) * step_x;
            let ax_edge = (wx - dst_bounds[0]) / step_x;
            (ax_edge >= -halo && ax_edge <= (w as f64) + halo).then_some((ax_edge, wx))
        })
        .collect();
    let ys: Vec<(f64, f64)> = (iy_start..=iy_end)
        .filter_map(|iy| {
            let row_g = iy * step_px + half_step;
            let wy = (row_g as f64 - 0.5) * step_y;
            let ay_edge = (dst_bounds[3] - wy) / step_y;
            (ay_edge >= -halo && ay_edge <= (h as f64) + halo).then_some((ay_edge, wy))
        })
        .collect();

    let mut anchors = Vec::with_capacity(xs.len() * ys.len());
    for &(ay_edge, wy) in &ys {
        for &(ax_edge, wx) in &xs {
            anchors.push((ax_edge, ay_edge, wx, wy));
        }
    }
    anchors
}

#[inline(always)]
fn sd_segment(px: f64, py: f64, ax: f64, ay: f64, bx: f64, by: f64) -> f64 {
    let vx = bx - ax;
    let vy = by - ay;
    let wx = px - ax;
    let wy = py - ay;
    let denom = vx * vx + vy * vy;
    if denom <= 1e-18 {
        return wx.hypot(wy);
    }
    let t = ((wx * vx + wy * vy) / denom).clamp(0.0, 1.0);
    (wx - vx * t).hypot(wy - vy * t)
}

#[inline(always)]
fn sd_triangle(px: f64, py: f64, a: (f64, f64), b: (f64, f64), c: (f64, f64)) -> f64 {
    let dot2 = |x: f64, y: f64| x * x + y * y;
    let cross = |ux: f64, uy: f64, vx: f64, vy: f64| ux * vy - uy * vx;
    let (e0x, e0y) = (b.0 - a.0, b.1 - a.1);
    let (e1x, e1y) = (c.0 - b.0, c.1 - b.1);
    let (e2x, e2y) = (a.0 - c.0, a.1 - c.1);
    let (v0x, v0y) = (px - a.0, py - a.1);
    let (v1x, v1y) = (px - b.0, py - b.1);
    let (v2x, v2y) = (px - c.0, py - c.1);
    let t0 = ((v0x * e0x + v0y * e0y) / dot2(e0x, e0y).max(1e-18)).clamp(0.0, 1.0);
    let t1 = ((v1x * e1x + v1y * e1y) / dot2(e1x, e1y).max(1e-18)).clamp(0.0, 1.0);
    let t2 = ((v2x * e2x + v2y * e2y) / dot2(e2x, e2y).max(1e-18)).clamp(0.0, 1.0);
    let (pq0x, pq0y) = (v0x - e0x * t0, v0y - e0y * t0);
    let (pq1x, pq1y) = (v1x - e1x * t1, v1y - e1y * t1);
    let (pq2x, pq2y) = (v2x - e2x * t2, v2y - e2y * t2);
    let s = cross(e0x, e0y, e2x, e2y).signum();
    let d0 = (dot2(pq0x, pq0y), s * cross(v0x, v0y, e0x, e0y));
    let d1 = (dot2(pq1x, pq1y), s * cross(v1x, v1y, e1x, e1y));
    let d2 = (dot2(pq2x, pq2y), s * cross(v2x, v2y, e2x, e2y));
    let min_sq = d0.0.min(d1.0).min(d2.0);
    let min_side = d0.1.min(d1.1).min(d2.1);
    -min_sq.sqrt() * min_side.signum()
}

fn render_glyphs_from_samples(
    samples: &[VectorGlyphSample],
    w: usize,
    h: usize,
    alg: VectorFieldAlgorithm,
) -> (Vec<u8>, bool) {
    let mut cov = vec![0.0f32; w * h];
    let hw = 0.75_f64;

    let color = match alg {
        VectorFieldAlgorithm::WindBarbs {
            barb_size_px,
            units,
            color,
            ..
        } => {
            let l = (barb_size_px as f64).max(8.0);
            let flen = 0.42 * l;
            let pen_w = 0.18 * l;
            let fstep = (0.14 * l).max(2.6_f64);
            let margin = (l * 1.25 + 2.5).ceil() as isize;

            for s in samples {
                if !s.u_screen.is_finite() || !s.v_screen.is_finite() {
                    continue;
                }
                let speed = s.u_screen.hypot(s.v_screen);
                let speed_kt = speed * units.to_knots_scale();
                let kt5 = ((speed_kt + 2.5) / 5.0).floor().max(0.0) as u32 * 5;

                let x0 = ((s.ax_edge - margin as f64).floor() as isize).max(0) as usize;
                let x1 = ((s.ax_edge + margin as f64).ceil() as isize).min(w as isize - 1);
                let y0 = ((s.ay_edge - margin as f64).floor() as isize).max(0) as usize;
                let y1 = ((s.ay_edge + margin as f64).ceil() as isize).min(h as isize - 1);
                if x1 < x0 as isize || y1 < y0 as isize {
                    continue;
                }

                if kt5 == 0 {
                    let r = (0.18 * l).max(2.5_f64);
                    for py in y0..=y1 as usize {
                        let fy = py as f64 + 0.5;
                        for px in x0..=x1 as usize {
                            let fx = px as f64 + 0.5;
                            let d = ((fx - s.ax_edge).hypot(fy - s.ay_edge) - r).abs();
                            let a = (hw + 0.5 - d).clamp(0.0, 1.0) as f32;
                            if a > cov[py * w + px] {
                                cov[py * w + px] = a;
                            }
                        }
                    }
                    continue;
                }

                let inv_sp = 1.0 / (speed as f64).max(1e-12);
                // Staff extends INTO the wind ("from") in screen coords (+x right, -y up).
                let sdir = (-(s.u_screen as f64) * inv_sp, (s.v_screen as f64) * inv_sp);
                // NH feathers point left when facing downstream; flip across staff for SH (lat < 0).
                let sh = s.lat_deg.is_finite() && s.lat_deg < 0.0;
                let perp = if sh {
                    (sdir.1, -sdir.0)
                } else {
                    (-sdir.1, sdir.0)
                };

                let tip = (s.ax_edge + sdir.0 * l, s.ay_edge + sdir.1 * l);

                let mut rem = kt5;
                let n50 = rem / 50;
                rem %= 50;
                let n10 = rem / 10;
                rem %= 10;
                let n5 = rem / 5;

                let mut tris: [((f64, f64), (f64, f64), (f64, f64)); 8] =
                    [((0.0, 0.0), (0.0, 0.0), (0.0, 0.0)); 8];
                let mut n_tris = 0usize;
                let mut segs: [(f64, f64, f64, f64); 16] = [(0.0, 0.0, 0.0, 0.0); 16];
                let mut n_segs = 0usize;

                // Staff segment
                segs[n_segs] = (s.ax_edge, s.ay_edge, tip.0, tip.1);
                n_segs += 1;

                let mut pos = 0.0_f64;
                for _ in 0..n50.min(7) {
                    let b0 = (tip.0 - sdir.0 * pos, tip.1 - sdir.1 * pos);
                    let b1 = (
                        tip.0 - sdir.0 * (pos + pen_w),
                        tip.1 - sdir.1 * (pos + pen_w),
                    );
                    let apex = (
                        b0.0 + perp.0 * flen + sdir.0 * (0.12 * l),
                        b0.1 + perp.1 * flen + sdir.1 * (0.12 * l),
                    );
                    tris[n_tris] = (b0, b1, apex);
                    n_tris += 1;
                    pos += pen_w + 0.06 * l;
                }
                for _ in 0..n10.min(9) {
                    let base = (tip.0 - sdir.0 * pos, tip.1 - sdir.1 * pos);
                    let end = (
                        base.0 + perp.0 * flen + sdir.0 * (0.28 * flen),
                        base.1 + perp.1 * flen + sdir.1 * (0.28 * flen),
                    );
                    segs[n_segs] = (base.0, base.1, end.0, end.1);
                    n_segs += 1;
                    pos += fstep;
                }
                if n5 > 0 {
                    if n50 == 0 && n10 == 0 {
                        pos += fstep;
                    }
                    let half_flen = 0.52 * flen;
                    let base = (tip.0 - sdir.0 * pos, tip.1 - sdir.1 * pos);
                    let end = (
                        base.0 + perp.0 * half_flen + sdir.0 * (0.28 * half_flen),
                        base.1 + perp.1 * half_flen + sdir.1 * (0.28 * half_flen),
                    );
                    segs[n_segs] = (base.0, base.1, end.0, end.1);
                    n_segs += 1;
                }

                for py in y0..=y1 as usize {
                    let fy = py as f64 + 0.5;
                    for px in x0..=x1 as usize {
                        let fx = px as f64 + 0.5;
                        let mut d_stroke = f64::INFINITY;
                        for &(sx0, sy0, sx1, sy1) in &segs[..n_segs] {
                            d_stroke = d_stroke.min(sd_segment(fx, fy, sx0, sy0, sx1, sy1));
                        }
                        let mut a = (hw + 0.5 - d_stroke).clamp(0.0, 1.0);
                        // Small station anchor dot for crisp alignment feedback.
                        let d_dot = (fx - s.ax_edge).hypot(fy - s.ay_edge) - 1.5;
                        a = a.max((0.5 - d_dot).clamp(0.0, 1.0));
                        for &(ta, tb, tc) in &tris[..n_tris] {
                            let d_tri = sd_triangle(fx, fy, ta, tb, tc);
                            a = a.max((0.5 - d_tri).clamp(0.0, 1.0));
                        }
                        let af = a as f32;
                        if af > cov[py * w + px] {
                            cov[py * w + px] = af;
                        }
                    }
                }
            }
            color
        }
        VectorFieldAlgorithm::Quiver {
            max_len_px,
            max_speed,
            color,
            ..
        } => {
            let l_max = (max_len_px as f64).max(4.0);
            let denom = (max_speed as f64).max(1e-6);
            let margin = (l_max * 1.25 + 2.5).ceil() as isize;

            for s in samples {
                if !s.u_screen.is_finite() || !s.v_screen.is_finite() {
                    continue;
                }
                let speed = s.u_screen.hypot(s.v_screen) as f64;
                if speed <= 1e-6 {
                    continue;
                }
                let len = (speed / denom).clamp(0.0, 1.0) * l_max;
                let x0 = ((s.ax_edge - margin as f64).floor() as isize).max(0) as usize;
                let x1 = ((s.ax_edge + margin as f64).ceil() as isize).min(w as isize - 1);
                let y0 = ((s.ay_edge - margin as f64).floor() as isize).max(0) as usize;
                let y1 = ((s.ay_edge + margin as f64).ceil() as isize).min(h as isize - 1);
                if x1 < x0 as isize || y1 < y0 as isize {
                    continue;
                }

                if len < 1.2 {
                    for py in y0..=y1 as usize {
                        let fy = py as f64 + 0.5;
                        for px in x0..=x1 as usize {
                            let fx = px as f64 + 0.5;
                            let d = (fx - s.ax_edge).hypot(fy - s.ay_edge) - 1.2;
                            let a = (0.5 - d).clamp(0.0, 1.0) as f32;
                            if a > cov[py * w + px] {
                                cov[py * w + px] = a;
                            }
                        }
                    }
                    continue;
                }

                let inv_sp = 1.0 / speed;
                let qdir = ((s.u_screen as f64) * inv_sp, -(s.v_screen as f64) * inv_sp);
                let perp = (-qdir.1, qdir.0);
                let tip = (s.ax_edge + qdir.0 * len, s.ay_edge + qdir.1 * len);
                let head = (len * 0.38).clamp(3.0, 8.5);
                let w1 = (
                    tip.0 - qdir.0 * head + perp.0 * (head * 0.55),
                    tip.1 - qdir.1 * head + perp.1 * (head * 0.55),
                );
                let w2 = (
                    tip.0 - qdir.0 * head - perp.0 * (head * 0.55),
                    tip.1 - qdir.1 * head - perp.1 * (head * 0.55),
                );
                let segs = [
                    (s.ax_edge, s.ay_edge, tip.0, tip.1),
                    (tip.0, tip.1, w1.0, w1.1),
                    (tip.0, tip.1, w2.0, w2.1),
                ];

                for py in y0..=y1 as usize {
                    let fy = py as f64 + 0.5;
                    for px in x0..=x1 as usize {
                        let fx = px as f64 + 0.5;
                        let mut d = f64::INFINITY;
                        for &(sx0, sy0, sx1, sy1) in &segs {
                            d = d.min(sd_segment(fx, fy, sx0, sy0, sx1, sy1));
                        }
                        let a = (hw + 0.5 - d).clamp(0.0, 1.0) as f32;
                        if a > cov[py * w + px] {
                            cov[py * w + px] = a;
                        }
                    }
                }
            }
            color
        }
        _ => [255, 255, 255, 255],
    };

    let mut rgba = vec![0u8; w * h * 4];
    let mut all_opaque = color[3] == 255;
    let alpha_scale = color[3] as f64;
    for (i, &c) in cov.iter().enumerate() {
        let a = ((c as f64) * alpha_scale).round().clamp(0.0, 255.0) as u8;
        if a > 0 {
            rgba[i * 4] = color[0];
            rgba[i * 4 + 1] = color[1];
            rgba[i * 4 + 2] = color[2];
            rgba[i * 4 + 3] = a;
        } else {
            all_opaque = false;
        }
        if a < 255 {
            all_opaque = false;
        }
    }
    (rgba, all_opaque)
}

#[inline]
fn sample_ring_bilinear(plane: &[f32], rw: usize, rh: usize, rx: f64, ry: f64) -> f32 {
    if rw == 0 || rh == 0 || !rx.is_finite() || !ry.is_finite() {
        return f32::NAN;
    }
    if rx < -0.5 || ry < -0.5 || rx > (rw as f64 - 0.5) || ry > (rh as f64 - 0.5) {
        return f32::NAN;
    }
    let rx_c = rx.clamp(0.0, (rw - 1) as f64);
    let ry_c = ry.clamp(0.0, (rh - 1) as f64);
    let x0 = rx_c.floor() as usize;
    let y0 = ry_c.floor() as usize;
    let fx = rx_c - x0 as f64;
    let fy = ry_c - y0 as f64;
    if fx.abs() < 1e-6 && fy.abs() < 1e-6 {
        return plane[y0 * rw + x0];
    }
    let x1 = (x0 + 1).min(rw - 1);
    let y1 = (y0 + 1).min(rh - 1);
    let v00 = plane[y0 * rw + x0] as f64;
    let v10 = plane[y0 * rw + x1] as f64;
    let v01 = plane[y1 * rw + x0] as f64;
    let v11 = plane[y1 * rw + x1] as f64;
    if v00.is_finite() && v10.is_finite() && v01.is_finite() && v11.is_finite() {
        let top = v00 * (1.0 - fx) + v10 * fx;
        let bot = v01 * (1.0 - fx) + v11 * fx;
        (top * (1.0 - fy) + bot * fy) as f32
    } else {
        let nx = (rx_c.round() as usize).min(rw - 1);
        let ny = (ry_c.round() as usize).min(rh - 1);
        plane[ny * rw + nx]
    }
}

/// Rasterize `wind_barbs` or `quiver` glyphs into `RGBA8` (`w * h * 4`) from already-rotated
/// `(u_ring, v_ring)` screen-aligned planes of dimensions `(w + 2*halo) x (h + 2*halo)`.
#[allow(clippy::too_many_arguments)]
pub fn eval_vector_glyphs_from_ring(
    u_ring: &[f32],
    v_ring: &[f32],
    w: usize,
    h: usize,
    halo: usize,
    dst_crs: &CrsModel,
    dst_bounds: [f64; 4],
    alg: VectorFieldAlgorithm,
) -> Vec<u8> {
    let spacing_px = match alg {
        VectorFieldAlgorithm::WindBarbs { spacing_px, .. }
        | VectorFieldAlgorithm::Quiver { spacing_px, .. } => spacing_px,
        _ => return vec![0u8; w * h * 4],
    };
    let rw = w + 2 * halo;
    let rh = h + 2 * halo;
    if u_ring.len() < rw * rh || v_ring.len() < rw * rh {
        return vec![0u8; w * h * 4];
    }
    let anchors = global_lattice_anchors(dst_bounds, w, h, halo as f64, spacing_px);
    let mut samples = Vec::with_capacity(anchors.len());
    for (ax_edge, ay_edge, wx, wy) in anchors {
        let rx = ax_edge - 0.5 + halo as f64;
        let ry = ay_edge - 0.5 + halo as f64;
        let u = sample_ring_bilinear(u_ring, rw, rh, rx, ry);
        let v = sample_ring_bilinear(v_ring, rw, rh, rx, ry);
        if u.is_finite() && v.is_finite() {
            let (_, lat_deg) = dst_crs.to_lonlat_deg(wx, wy);
            samples.push(VectorGlyphSample {
                ax_edge,
                ay_edge,
                lat_deg,
                u_screen: u,
                v_screen: v,
            });
        }
    }
    render_glyphs_from_samples(&samples, w, h, alg).0
}

/// Encode rendered `wind_barbs` or `quiver` glyphs directly into the requested [`OutputFormat`].
#[allow(clippy::too_many_arguments)]
pub fn encode_vector_glyph_output(
    u_ring: &[f32],
    v_ring: &[f32],
    w: usize,
    h: usize,
    halo: usize,
    dst_crs: &CrsModel,
    dst_bounds: [f64; 4],
    alg: VectorFieldAlgorithm,
    fmt: OutputFormat,
) -> Bytes {
    let rgba = eval_vector_glyphs_from_ring(u_ring, v_ring, w, h, halo, dst_crs, dst_bounds, alg);
    let all_opaque = rgba.chunks_exact(4).all(|px| px[3] == 255);
    encode_rgba_bytes(rgba, all_opaque, w as u32, h as u32, fmt)
}

#[inline]
fn sample_plan_uv_at<const N: usize>(plan: &CoordPlan<N>, px_c: f64, py_c: f64) -> (f32, f32) {
    let x0 = (px_c.floor() as isize).clamp(0, N as isize - 1) as usize;
    let y0 = (py_c.floor() as isize).clamp(0, N as isize - 1) as usize;
    let x1 = (x0 + 1).min(N - 1);
    let y1 = (y0 + 1).min(N - 1);
    let fx = (px_c - x0 as f64).clamp(0.0, 1.0) as f32;
    let fy = (py_c - y0 as f64).clamp(0.0, 1.0) as f32;
    let mut u0 = [0.0f32; N];
    let mut v0 = [0.0f32; N];
    let mut u1 = [0.0f32; N];
    let mut v1 = [0.0f32; N];
    fill_uv_row(plan, y0, &mut u0, &mut v0);
    if y1 == y0 {
        u1 = u0;
        v1 = v0;
    } else {
        fill_uv_row(plan, y1, &mut u1, &mut v1);
    }
    let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let u = lerp(lerp(u0[x0], u0[x1], fx), lerp(u1[x0], u1[x1], fx), fy);
    let v = lerp(lerp(v0[x0], v0[x1], fx), lerp(v1[x0], v1[x1], fx), fy);
    (u, v)
}

/// Render a 2-band `(U, V)` vector-field tile over `plan` (`N x N`), returning
/// `(encoded_bytes, optional_vector_range)`.
#[allow(clippy::too_many_arguments)]
pub fn render_vector_tile<const N: usize>(
    plan: &CoordPlan<N>,
    src_u: &BandSource<'_>,
    src_v: &BandSource<'_>,
    src_crs: &CrsModel,
    src_pixel_to_crs: &Affine2D,
    dst_crs: &CrsModel,
    dst_bounds: [f64; 4],
    alg: VectorFieldAlgorithm,
    style: &SingleBandStyle,
    cf_standard_names: Option<(&str, &str)>,
) -> (Bytes, Option<[f32; 4]>) {
    if src_u.all_nodata || src_v.all_nodata {
        return (
            empty_tile_bytes(N as u32, style.format, alg.output_channels()),
            None,
        );
    }

    let halo = alg.halo_pixels() as usize;
    let pad = N + 2 * halo;
    let rotate_to_dst = matches!(
        alg,
        VectorFieldAlgorithm::WindBarbs { .. } | VectorFieldAlgorithm::Quiver { .. }
    );
    let frame_grid = VectorFrameGrid::build(
        src_crs,
        src_pixel_to_crs,
        dst_crs,
        dst_bounds,
        N,
        N,
        halo,
        alg.frame(),
        cf_standard_names,
        rotate_to_dst,
    );

    if let VectorFieldAlgorithm::WindBarbs { spacing_px, .. }
    | VectorFieldAlgorithm::Quiver { spacing_px, .. } = alg
    {
        let src_crs_to_px = src_pixel_to_crs.invert();
        let anchors = global_lattice_anchors(dst_bounds, N, N, halo as f64, spacing_px);
        let mut samples = Vec::with_capacity(anchors.len());
        for (ax_edge, ay_edge, wx, wy) in anchors {
            let (su, sv) = if let Some(ref c2p) = src_crs_to_px
                && !matches!(plan, CoordPlan::Exact2D { .. })
            {
                let (sx, sy) = if matches!(
                    (src_crs, dst_crs),
                    (CrsModel::Epsg3857, CrsModel::Epsg3857)
                        | (CrsModel::Geographic, CrsModel::Geographic)
                ) {
                    (wx, wy)
                } else {
                    let (lon, lat) = dst_crs.to_lonlat_deg(wx, wy);
                    if !lon.is_finite() || !lat.is_finite() {
                        continue;
                    }
                    src_crs.from_lonlat_deg(lon, lat)
                };
                if !sx.is_finite() || !sy.is_finite() {
                    continue;
                }
                let (col, row) = c2p.forward(sx, sy);
                ((col - 0.5) as f32, (row - 0.5) as f32)
            } else {
                let px_c = (ax_edge - 0.5).clamp(0.0, N.saturating_sub(1) as f64);
                let py_c = (ay_edge - 0.5).clamp(0.0, N.saturating_sub(1) as f64);
                sample_plan_uv_at(plan, px_c, py_c)
            };
            if !su.is_finite() || !sv.is_finite() {
                continue;
            }
            let u_raw = match style.resample {
                ResampleMode::Nearest => sample_nearest::<false>(src_u, su, sv),
                _ => sample_bilinear::<false>(src_u, su, sv),
            };
            let v_raw = match style.resample {
                ResampleMode::Nearest => sample_nearest::<false>(src_v, su, sv),
                _ => sample_bilinear::<false>(src_v, su, sv),
            };
            if !u_raw.is_finite() || !v_raw.is_finite() {
                continue;
            }
            let (u_screen, v_screen) =
                frame_grid.rotate_sample_at_world(wx, wy, pad, pad, u_raw, v_raw);
            let (_, lat_deg) = dst_crs.to_lonlat_deg(wx, wy);
            samples.push(VectorGlyphSample {
                ax_edge,
                ay_edge,
                lat_deg,
                u_screen,
                v_screen,
            });
        }
        let (rgba, all_opaque) = render_glyphs_from_samples(&samples, N, N, alg);
        return (encode_rgba_bytes(rgba, all_opaque, N as u32, N as u32, style.format), None);
    }

    let mut u_ring = vec![f32::NAN; pad * pad];
    let mut v_ring = vec![f32::NAN; pad * pad];
    let (clean_u, _) = sample_halo_plane_into::<N>(plan, src_u, style.resample, halo, &mut u_ring);
    let (clean_v, _) = sample_halo_plane_into::<N>(plan, src_v, style.resample, halo, &mut v_ring);
    let clean = clean_u && clean_v;

    frame_grid.rotate_planes_in_place(&mut u_ring, &mut v_ring, pad, pad);

    match alg {
        VectorFieldAlgorithm::Divergence { .. }
        | VectorFieldAlgorithm::Vorticity { .. }
        | VectorFieldAlgorithm::ShearStrain { .. } => {
            let kind = alg.kinematics_kind().unwrap();
            let metric_rows = dst_crs.geo_metric_rows(dst_bounds, N, N);
            let plane = eval_vector_kinematics(&u_ring, &v_ring, N, N, halo, &metric_rows, kind);
            let mut img_buf = Vec::new();
            let mut row_buf = Vec::new();
            let bytes = encode_scalar_plane(
                N,
                style,
                clean,
                &mut img_buf,
                &mut row_buf,
                |px, py| plane[py * N + px],
            );
            (bytes, None)
        }
        VectorFieldAlgorithm::WindPng {
            bit_depth,
            u_range,
            v_range,
            ..
        } => {
            let (bytes, range) = encode_wind_png_output(
                &u_ring,
                &v_ring,
                N as u32,
                N as u32,
                bit_depth,
                u_range,
                v_range,
                style.format,
            );
            (bytes, Some(range))
        }
        VectorFieldAlgorithm::WindBarbs { .. } | VectorFieldAlgorithm::Quiver { .. } => {
            unreachable!("handled by sparse lattice branch above")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_proj::Ellipsoid;

    #[test]
    fn analytical_solid_body_rotation_and_radial_source() {
        let w = 16usize;
        let h = 16usize;
        let halo = 1usize;
        let rw = w + 2 * halo;
        let rh = h + 2 * halo;
        let dx = 100.0_f64;
        let dy = 100.0_f64;
        let metric = vec![GeoMetricRow::projected(dx, dy); h];

        // 1. Solid-body rotation: u = -omega * y, v = omega * x => div = 0, zeta = 2*omega, shear = 0
        let omega = 1.5e-4_f64;
        let mut u_rot = vec![0.0f32; rw * rh];
        let mut v_rot = vec![0.0f32; rw * rh];
        for r in 0..rh {
            let y = ((rh - 1) as f64 - r as f64) * dy;
            for c in 0..rw {
                let x = (c as f64) * dx;
                u_rot[r * rw + c] = (-omega * y) as f32;
                v_rot[r * rw + c] = (omega * x) as f32;
            }
        }
        let div = eval_vector_kinematics(&u_rot, &v_rot, w, h, halo, &metric, VectorKinematicsKind::Divergence);
        let vort = eval_vector_kinematics(&u_rot, &v_rot, w, h, halo, &metric, VectorKinematicsKind::Vorticity);
        let shear = eval_vector_kinematics(&u_rot, &v_rot, w, h, halo, &metric, VectorKinematicsKind::ShearStrain);
        for i in 0..w * h {
            assert!(div[i].abs() < 1e-7, "solid-body div={}", div[i]);
            assert!(((vort[i] as f64) - 2.0 * omega).abs() < 1e-7, "solid-body vort={}", vort[i]);
            assert!(shear[i].abs() < 1e-7, "solid-body shear={}", shear[i]);
        }

        // 2. Radial source: u = k * x, v = k * y => div = 2k, vort = 0, shear = 0
        let k = 2.0e-4_f64;
        let mut u_rad = vec![0.0f32; rw * rh];
        let mut v_rad = vec![0.0f32; rw * rh];
        for r in 0..rh {
            let y = ((rh - 1) as f64 - r as f64) * dy;
            for c in 0..rw {
                let x = (c as f64) * dx;
                u_rad[r * rw + c] = (k * x) as f32;
                v_rad[r * rw + c] = (k * y) as f32;
            }
        }
        let div_r = eval_vector_kinematics(&u_rad, &v_rad, w, h, halo, &metric, VectorKinematicsKind::Divergence);
        let vort_r = eval_vector_kinematics(&u_rad, &v_rad, w, h, halo, &metric, VectorKinematicsKind::Vorticity);
        for i in 0..w * h {
            assert!(((div_r[i] as f64) - 2.0 * k).abs() < 1e-7, "radial div={}", div_r[i]);
            assert!(vort_r[i].abs() < 1e-7, "radial vort={}", vort_r[i]);
        }
    }

    #[test]
    fn geographic_epsg4326_spherical_convergence_term() {
        let w = 8usize;
        let h = 61usize; // latitudes +75 .. -75 at 2.5 deg steps -> 150 deg
        let halo = 1usize;
        let rw = w + 2 * halo;
        let rh = h + 2 * halo;
        let dlat = 2.5_f64;
        let dlon = 2.5_f64;
        let max_lat = 75.0 + 0.5 * dlat;
        let min_lat = max_lat - (h as f64) * dlat;
        let bounds = [0.0, min_lat, (w as f64) * dlon, max_lat];
        let metric = CrsModel::Geographic.geo_metric_rows(bounds, w, h);

        // Case A: constant northward wind u=0, v=v0 => div = -v0 * tan(lat) / R_M(lat)
        let v0 = 10.0_f64;
        let u_const = vec![0.0f32; rw * rh];
        let v_const = vec![v0 as f32; rw * rh];
        let div_const = eval_vector_kinematics(
            &u_const,
            &v_const,
            w,
            h,
            halo,
            &metric,
            VectorKinematicsKind::Divergence,
        );
        for py in 0..h {
            let lat = max_lat - (py as f64 + 0.5) * dlat;
            let (_, m_lat) = Ellipsoid::WGS84.meters_per_degree(lat);
            let r_m = m_lat * (180.0 / std::f64::consts::PI);
            let expected = -v0 * lat.to_radians().tan() / r_m;
            let got = div_const[py * w] as f64;
            assert!(
                (got - expected).abs() < 1e-10,
                "lat={lat}: got={got}, expected={expected}"
            );
        }

        // Case B: v = v0 / cos(lat) => zero divergence across [-75, 75] up to O(dlat^2) truncation
        let h_fine = 151usize; // latitudes +75 .. -75 at 1.0 deg steps, or test 0.1 deg strip at +-75
        let _ = h_fine;
        for center_lat in [-75.0_f64, -45.0, 0.0, 45.0, 75.0] {
            let dlat_f = 0.1_f64;
            let bounds_f = [0.0, center_lat - 1.5 * dlat_f, 0.8, center_lat + 1.5 * dlat_f];
            let metric_f = CrsModel::Geographic.geo_metric_rows(bounds_f, 8, 3);
            let mut v_nd = vec![0.0f32; (8 + 2) * (3 + 2)];
            for r in 0..5 {
                let py_s = r as isize - 1;
                let lat = bounds_f[3] - (py_s as f64 + 0.5) * dlat_f;
                let v = (v0 / lat.to_radians().cos()) as f32;
                for c in 0..10 {
                    v_nd[r * 10 + c] = v;
                }
            }
            let div_z = eval_vector_kinematics(
                &u_const[..50],
                &v_nd,
                8,
                3,
                1,
                &metric_f,
                VectorKinematicsKind::Divergence,
            );
            for py in 0..3 {
                let got = div_z[py * 8].abs();
                assert!(got < 2e-9, "center_lat={center_lat}, py={py}: non-zero divergence {got}");
            }
        }
    }

    #[test]
    fn wind_png_8bit_and_16bit_roundtrip_within_quantization_tolerance() {
        let w = 16u32;
        let h = 16u32;
        let mut u = Vec::with_capacity((w * h) as usize);
        let mut v = Vec::with_capacity((w * h) as usize);
        for i in 0..(w * h) {
            let t = i as f32 / (w * h - 1) as f32;
            u.push(-25.0 + 50.0 * t);
            v.push(15.0 - 30.0 * t);
        }
        let range = resolve_vector_ranges(&u, &v, None, None);
        assert_eq!(range, [-25.0, 25.0, -15.0, 15.0]);

        // 8-bit roundtrip < 0.5% of range
        let (rgba8, opaque) = pack_wind_rgba8(&u, &v, range);
        assert!(opaque);
        for i in 0..u.len() {
            let u_rec = range[0] + (rgba8[i * 4] as f32 / 255.0) * (range[1] - range[0]);
            let v_rec = range[2] + (rgba8[i * 4 + 1] as f32 / 255.0) * (range[3] - range[2]);
            assert!((u_rec - u[i]).abs() < 0.005 * 50.0);
            assert!((v_rec - v[i]).abs() < 0.005 * 30.0);
        }

        // 16-bit PNG decode + roundtrip < 0.002% of range
        let (png16, r16) = encode_wind_png_output(&u, &v, w, h, 16, None, None, OutputFormat::Png);
        assert_eq!(r16, range);
        assert_eq!(png16[24], 16); // bit_depth = 16
        assert_eq!(png16[25], 6); // color_type = RGBA
        let idat_at = 8 + 25;
        let idat_len = u32::from_be_bytes([png16[idat_at], png16[idat_at + 1], png16[idat_at + 2], png16[idat_at + 3]]) as usize;
        let mut raw = vec![0u8; (h as usize) * (1 + (w as usize) * 8)];
        let n = libdeflater::Decompressor::new()
            .zlib_decompress(&png16[idat_at + 8..idat_at + 8 + idat_len], &mut raw)
            .unwrap();
        assert_eq!(n, raw.len());
        let row_stride = 1 + (w as usize) * 8;
        for py in 0..h as usize {
            for px in 0..w as usize {
                let i = py * (w as usize) + px;
                let off = py * row_stride + 1 + px * 8;
                let rq = u16::from_be_bytes([raw[off], raw[off + 1]]);
                let gq = u16::from_be_bytes([raw[off + 2], raw[off + 3]]);
                let u_rec = range[0] + (rq as f32 / 65535.0) * (range[1] - range[0]);
                let v_rec = range[2] + (gq as f32 / 65535.0) * (range[3] - range[2]);
                assert!((u_rec - u[i]).abs() < 0.00002 * 50.0);
                assert!((v_rec - v[i]).abs() < 0.00002 * 30.0);
            }
        }
    }

    #[test]
    fn grid_relative_polar_stereographic_rotates_to_true_east() {
        let ps = CrsModel::from_epsg(3413).unwrap(); // Arctic Polar Stereographic (lon0 = -45°)
        let dst = CrsModel::Epsg3857;
        let bounds = cogzilla_proj::tile_bounds_3857(cogzilla_proj::TileCoord { z: 2, x: 2, y: 0 });
        let dst_bounds = [bounds.0, bounds.1, bounds.2, bounds.3];
        let w = 32usize;
        let h = 32usize;
        let fg = VectorFrameGrid::build(
            &ps,
            &Affine2D { a: 1000.0, b: 0.0, c: 0.0, d: 0.0, e: -1000.0, f: 0.0 },
            &dst,
            dst_bounds,
            w,
            h,
            0,
            UvFrame::Auto,
            None,
            false,
        );
        let step_x = (dst_bounds[2] - dst_bounds[0]) / w as f64;
        let step_y = (dst_bounds[3] - dst_bounds[1]) / h as f64;
        for py in 0..h {
            let dy = dst_bounds[3] - (py as f64 + 0.5) * step_y;
            for px in 0..w {
                let dx = dst_bounds[0] + (px as f64 + 0.5) * step_x;
                let (lon, lat) = dst.to_lonlat_deg(dx, dy);
                let (sx, sy) = ps.from_lonlat_deg(lon, lat);
                // Construct a synthetic pure eastward (10 m/s East, 0 North) vector in Polar Stereographic grid coords
                let dlon = lon.to_radians() - (-45.0_f64.to_radians());
                let (sd, cd) = dlon.sin_cos();
                // In EPSG:3413: e_east_crs = (cos(dlon), sin(dlon))
                let u_grid = (10.0 * cd) as f32;
                let v_grid = (10.0 * sd) as f32;
                let _ = (sx, sy);
                let (u_east, v_north) = fg.rotate_sample(px as f64, py as f64, w, h, u_grid, v_grid);
                let dir = vector_direction(u_east, v_north);
                assert!(
                    (dir - 90.0).abs() < 0.05,
                    "py={py},px={px},lon={lon:.1}: dir={dir:.3} (u={u_east:.3},v={v_north:.3})"
                );
            }
        }
    }

    fn count_opaque_in_quadrant(rgba: &[u8], w: usize, x0: usize, x1: usize, y0: usize, y1: usize) -> usize {
        let mut count = 0;
        for py in y0..y1 {
            for px in x0..x1 {
                if rgba[(py * w + px) * 4 + 3] > 20 {
                    count += 1;
                }
            }
        }
        count
    }

    #[test]
    fn wind_barbs_wmo_pennant_feathers_calm_and_hemisphere_flip() {
        let w = 64usize;
        let h = 64usize;
        // 1. 25.72 m/s pure East wind in Northern Hemisphere (lat +45):
        //    50 kt pennant, staff extends WEST (-x) from anchor, NH pennant points NORTH (-py).
        let ax = 32.5_f64;
        let ay = 32.5_f64;
        let sample_50_nh = VectorGlyphSample {
            ax_edge: ax,
            ay_edge: ay,
            lat_deg: 45.0,
            u_screen: 25.72,
            v_screen: 0.0,
        };
        let (rgba_nh, _) = render_glyphs_from_samples(
            &[sample_50_nh],
            w,
            h,
            VectorFieldAlgorithm::WindBarbs {
                frame: UvFrame::Auto,
                spacing_px: 32,
                barb_size_px: 24,
                units: VectorUnits::MetersPerSecond,
                color: [255, 255, 255, 255],
            },
        );
        // Staff extends WEST -> left side (x < 30) has ink, right side (x > 36) is empty.
        assert!(count_opaque_in_quadrant(&rgba_nh, w, 6, 30, 15, 45) > 20);
        assert_eq!(count_opaque_in_quadrant(&rgba_nh, w, 36, 60, 0, h), 0);
        // NH pennant is NORTH of staff (py < 30), while SOUTH of staff (py > 35) has no feather/pennant.
        let north_ink = count_opaque_in_quadrant(&rgba_nh, w, 6, 26, 15, 30);
        let south_ink = count_opaque_in_quadrant(&rgba_nh, w, 6, 26, 36, 52);
        assert!(north_ink > 15 && south_ink == 0, "NH north={north_ink}, south={south_ink}");

        // 2. Flip to Southern Hemisphere (lat -45): pennant flips SOUTH (py > 35), zero on North!
        let mut sample_50_sh = sample_50_nh;
        sample_50_sh.lat_deg = -45.0;
        let (rgba_sh, _) = render_glyphs_from_samples(
            &[sample_50_sh],
            w,
            h,
            VectorFieldAlgorithm::WindBarbs {
                frame: UvFrame::Auto,
                spacing_px: 32,
                barb_size_px: 24,
                units: VectorUnits::MetersPerSecond,
                color: [255, 255, 255, 255],
            },
        );
        let sh_north = count_opaque_in_quadrant(&rgba_sh, w, 6, 26, 15, 30);
        let sh_south = count_opaque_in_quadrant(&rgba_sh, w, 6, 26, 35, 50);
        assert!(sh_south > 15 && sh_north == 0, "SH north={sh_north}, south={sh_south}");

        // 3. Calm wind (1.0 m/s < 2.5 kt) renders small centered ring around (32, 32), empty far away.
        let sample_calm = VectorGlyphSample {
            ax_edge: ax,
            ay_edge: ay,
            lat_deg: 45.0,
            u_screen: 1.0,
            v_screen: 0.0,
        };
        let (rgba_calm, _) = render_glyphs_from_samples(
            &[sample_calm],
            w,
            h,
            VectorFieldAlgorithm::WindBarbs {
                frame: UvFrame::Auto,
                spacing_px: 32,
                barb_size_px: 24,
                units: VectorUnits::MetersPerSecond,
                color: [255, 255, 255, 255],
            },
        );
        assert_eq!(rgba_calm[(32 * w + 32) * 4 + 3], 0); // Ring center hollow
        assert!(count_opaque_in_quadrant(&rgba_calm, w, 26, 39, 26, 39) >= 12);
        assert_eq!(count_opaque_in_quadrant(&rgba_calm, w, 0, 20, 0, h), 0);

        // 4. Units="kt": 50.0 kt matches 25.72 m/s; 7.5 kt full feather has more ink than 2.6 kt half feather.
        let sample_75_kt = VectorGlyphSample {
            ax_edge: ax,
            ay_edge: ay,
            lat_deg: 45.0,
            u_screen: 7.5,
            v_screen: 0.0,
        };
        let sample_26_kt = VectorGlyphSample {
            ax_edge: ax,
            ay_edge: ay,
            lat_deg: 45.0,
            u_screen: 2.6,
            v_screen: 0.0,
        };
        let barb_kt = VectorFieldAlgorithm::WindBarbs {
            frame: UvFrame::Auto,
            spacing_px: 32,
            barb_size_px: 24,
            units: VectorUnits::Knots,
            color: [255, 255, 255, 255],
        };
        let (rgba_75, _) = render_glyphs_from_samples(&[sample_75_kt], w, h, barb_kt);
        let (rgba_26, _) = render_glyphs_from_samples(&[sample_26_kt], w, h, barb_kt);
        let ink_75 = count_opaque_in_quadrant(&rgba_75, w, 0, w, 15, 31);
        let ink_26 = count_opaque_in_quadrant(&rgba_26, w, 0, w, 15, 31);
        assert!(ink_75 > ink_26 && ink_26 > 0, "ink_75={ink_75}, ink_26={ink_26}");
    }

    #[test]
    fn quiver_arrow_points_downstream_and_scales_with_speed() {
        let w = 64usize;
        let h = 64usize;
        let s_east = VectorGlyphSample {
            ax_edge: 24.5,
            ay_edge: 32.5,
            lat_deg: 0.0,
            u_screen: 30.0,
            v_screen: 0.0,
        };
        let (rgba, _) = render_glyphs_from_samples(
            &[s_east],
            w,
            h,
            VectorFieldAlgorithm::Quiver {
                frame: UvFrame::Auto,
                spacing_px: 32,
                max_len_px: 24,
                max_speed: 30.0,
                color: [255, 100, 0, 255],
            },
        );
        // Downstream East points right (+x > 26); west of anchor (x < 22) has zero ink.
        assert!(count_opaque_in_quadrant(&rgba, w, 26, 52, 24, 41) > 18);
        assert_eq!(count_opaque_in_quadrant(&rgba, w, 0, 22, 0, h), 0);
    }

    #[test]
    fn cross_tile_wind_barbs_and_quiver_match_stitched_bbox_pixel_for_pixel() {
        // Two horizontally adjacent WebMercatorQuad tiles z=2, x=1, y=1 and z=2, x=2, y=1 (32x32)
        // vs one stitched 64x32 bbox over a smooth varying (U, V) field anchored in EPSG:3857.
        let t_l = cogzilla_proj::TileCoord { z: 2, x: 1, y: 1 };
        let t_r = cogzilla_proj::TileCoord { z: 2, x: 2, y: 1 };
        let bl = cogzilla_proj::tile_bounds_3857(t_l);
        let br = cogzilla_proj::tile_bounds_3857(t_r);
        let bbox = [bl.0, bl.1, br.2, bl.3];

        let src_w = 512u32;
        let src_h = 256u32;
        let dx = (bbox[2] - bbox[0]) / src_w as f64;
        let dy = (bbox[3] - bbox[1]) / src_h as f64;
        let src_crs_to_px = Affine2D {
            a: dx,
            b: 0.0,
            c: bbox[0],
            d: 0.0,
            e: -dy,
            f: bbox[3],
        };
        let crs_to_px = src_crs_to_px.invert().unwrap();
        let mut u_slab = cogzilla_codec::AlignedF32Slab::filled((src_w * src_h) as usize, 0.0);
        let mut v_slab = cogzilla_codec::AlignedF32Slab::filled((src_w * src_h) as usize, 0.0);
        for py in 0..src_h {
            for px in 0..src_w {
                let idx = (py * src_w + px) as usize;
                u_slab.as_mut_slice()[idx] = 12.0 * ((px as f32) * 0.03).cos() + 5.0;
                v_slab.as_mut_slice()[idx] = 8.0 * ((py as f32) * 0.04).sin() - 3.0;
            }
        }
        let stats = cogzilla_codec::BlockStats {
            all_nodata: false,
            no_nodata: true,
            min: -30.0,
            max: 30.0,
        };
        let u_tile = cogzilla_codec::DecodedBand {
            width: src_w,
            height: src_h,
            data: cogzilla_codec::BandData::F32(u_slab),
            stats,
        };
        let v_tile = cogzilla_codec::DecodedBand {
            width: src_w,
            height: src_h,
            data: cogzilla_codec::BandData::F32(v_slab),
            stats,
        };
        let u_grid = vec![Some(&u_tile)];
        let v_grid = vec![Some(&v_tile)];
        let src_u = BandSource::new(src_w, src_h, src_w, src_h, 0, 0, 1, 1, &u_grid);
        let src_v = BandSource::new(src_w, src_h, src_w, src_h, 0, 0, 1, 1, &v_grid);

        const N: usize = 32;
        let plan_l = CoordPlan::<N>::build(&CrsModel::Epsg3857, &crs_to_px, None, src_w, src_h, t_l).unwrap();
        let plan_r = CoordPlan::<N>::build(&CrsModel::Epsg3857, &crs_to_px, None, src_w, src_h, t_r).unwrap();

        let alg = VectorFieldAlgorithm::WindBarbs {
            frame: UvFrame::Earth,
            spacing_px: 16,
            barb_size_px: 20,
            units: VectorUnits::MetersPerSecond,
            color: [255, 255, 255, 255],
        };
        let style = SingleBandStyle {
            rescale_min: 0.0,
            rescale_max: 255.0,
            colormap: crate::ColormapName::Viridis,
            resample: ResampleMode::Bilinear,
            format: OutputFormat::RawRgba,
        };
        let (left_bytes, _) = render_vector_tile::<N>(
            &plan_l,
            &src_u,
            &src_v,
            &CrsModel::Epsg3857,
            &src_crs_to_px,
            &CrsModel::Epsg3857,
            [bl.0, bl.1, bl.2, bl.3],
            alg,
            &style,
            None,
        );
        let (right_bytes, _) = render_vector_tile::<N>(
            &plan_r,
            &src_u,
            &src_v,
            &CrsModel::Epsg3857,
            &src_crs_to_px,
            &CrsModel::Epsg3857,
            [br.0, br.1, br.2, br.3],
            alg,
            &style,
            None,
        );

        // Stitched 64x32 ring evaluated via eval_vector_glyphs_from_ring
        let halo = alg.halo_pixels() as usize;
        let rw = 64 + 2 * halo;
        let rh = 32 + 2 * halo;
        let mut u_ring = vec![f32::NAN; rw * rh];
        let mut v_ring = vec![f32::NAN; rw * rh];
        let step_x = (bbox[2] - bbox[0]) / 64.0;
        let step_y = (bbox[3] - bbox[1]) / 32.0;
        for ry in 0..rh {
            let py = ry as isize - halo as isize;
            let wy = bbox[3] - (py as f64 + 0.5) * step_y;
            for rx in 0..rw {
                let px = rx as isize - halo as isize;
                let wx = bbox[0] + (px as f64 + 0.5) * step_x;
                let (col, row) = crs_to_px.forward(wx, wy);
                let su = (col - 0.5) as f32;
                let sv = (row - 0.5) as f32;
                u_ring[ry * rw + rx] = sample_bilinear::<false>(&src_u, su, sv);
                v_ring[ry * rw + rx] = sample_bilinear::<false>(&src_v, su, sv);
            }
        }
        let stitched = eval_vector_glyphs_from_ring(
            &u_ring,
            &v_ring,
            64,
            32,
            halo,
            &CrsModel::Epsg3857,
            bbox,
            alg,
        );
        // Must have non-empty ink right across the x=31|32 seam AND match pixel-for-pixel!
        let seam_ink: usize = (0..N)
            .filter(|&py| stitched[(py * 64 + 31) * 4 + 3] > 0 || stitched[(py * 64 + 32) * 4 + 3] > 0)
            .count();
        assert!(seam_ink > 0, "expected glyph crossing tile seam");
        for py in 0..N {
            for px in 0..N {
                let l_px = &left_bytes[(py * N + px) * 4..(py * N + px) * 4 + 4];
                let s_l = &stitched[(py * 64 + px) * 4..(py * 64 + px) * 4 + 4];
                assert_eq!(l_px, s_l, "left mismatch at ({px},{py})");

                let r_px = &right_bytes[(py * N + px) * 4..(py * N + px) * 4 + 4];
                let s_r = &stitched[(py * 64 + N + px) * 4..(py * 64 + N + px) * 4 + 4];
                assert_eq!(r_px, s_r, "right mismatch at ({px},{py})");
            }
        }
    }
}
