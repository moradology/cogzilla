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
use super::{OutputFormat, SingleBandStyle, empty_tile_bytes, encode_rgba_tile};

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
    let bytes = match fmt {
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
    };
    (bytes, range)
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
    let mut u_ring = vec![f32::NAN; pad * pad];
    let mut v_ring = vec![f32::NAN; pad * pad];
    let (clean_u, _) = sample_halo_plane_into::<N>(plan, src_u, style.resample, halo, &mut u_ring);
    let (clean_v, _) = sample_halo_plane_into::<N>(plan, src_v, style.resample, halo, &mut v_ring);
    let clean = clean_u && clean_v;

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
            (empty_tile_bytes(N as u32, style.format, 4), None)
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
}
