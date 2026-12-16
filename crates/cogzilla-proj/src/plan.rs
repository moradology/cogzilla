//! Precomputed tile coordinate plans (`CoordPlan`) mapping output XYZ/TMS pixels to source IFD space.

use crate::Affine2D;

use crate::ElevationSampler;
use crate::sensor::RpcModel;
use crate::tiles::from_3857;
use crate::{CrsModel, Projection};
use crate::{TileCoord, mercator_to_lonlat_deg, mercator_to_lonlat_rad, tile_bounds_3857};

/// Absolute raster pixel represented by local coordinates (0, 0).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PlanOrigin {
    pub col: i32,
    pub row: i32,
}

fn pick_origin(min: f64, dim: u32) -> i32 {
    let value = min.floor().clamp(0.0, dim.saturating_sub(1) as f64);
    if min.is_finite() && value <= i32::MAX as f64 {
        value as i32
    } else {
        0
    }
}

// A plan is shared by nearest and interpolating samplers. Move only one ULP
// when rounding would promote a coordinate just below a half-integer.
fn compact(c: f64) -> f32 {
    let x = c as f32;
    if f64::from(x) > c + 1e-11 && x - x.floor() == 0.5 {
        x.next_down()
    } else {
        x
    }
}

// Retain a clipped fetch anchor when only the output footprint intersects.
// The renderer adds the mode-specific fetch margin around this window.
fn fetch_axis(lo: f64, hi: f64, dim: u32, scale: f32) -> Option<(f64, f64)> {
    let end = f64::from(dim) - 0.5;
    let half = 0.5 * f64::from(scale);
    let outside = if scale > 1.0 {
        hi + half <= -0.5 || lo - half >= end
    } else {
        hi < -0.5 || lo > end
    };
    if outside {
        return None;
    }
    Some((lo.min(end), hi.max(-0.5)))
}

impl PlanOrigin {
    fn local(self, (u, v): (f64, f64)) -> (f32, f32) {
        (compact(u - self.col as f64), compact(v - self.row as f64))
    }

    // The estimate only sets the precision centre. Interior samples may be negative.
    fn estimate<const N: usize>(
        w: u32,
        h: u32,
        project: &impl Fn(usize, usize) -> (f64, f64),
    ) -> Self {
        let Some(end) = N.checked_sub(1) else {
            return Self::default();
        };
        let (mut x, mut y) = (f64::INFINITY, f64::INFINITY);
        for (i, j) in [(0, 0), (end, 0), (0, end), (end, end), (N / 2, N / 2)] {
            let (u, v) = project(i, j);
            if u.is_finite() && v.is_finite() {
                x = x.min(u);
                y = y.min(v);
            }
        }
        Self {
            col: pick_origin(x, w),
            row: pick_origin(y, h),
        }
    }

    fn limits(self, w: f64, h: f64) -> [f32; 4] {
        let (x, y) = (self.col as f64, self.row as f64);
        [-x as f32, (w - x) as f32, -y as f32, (h - y) as f32]
    }
}

/// Configuration for adaptive quadtree coordinate-grid filling ([`fill_cell`] / [`fill_adaptive_grid`]).
#[derive(Debug, Clone, Copy)]
pub struct AdaptiveGridConfig {
    /// Absolute source pixel at local (0, 0).
    pub origin: PlanOrigin,
    /// Total buffer width in pixels (`out_w + 2 * halo`).
    pub grid_w: usize,
    /// Total buffer height in pixels (`out_h + 2 * halo`).
    pub grid_h: usize,
    /// Border halo pixels on each side (excluded from `any_in`, included in `(u, v)` bounds).
    pub halo: usize,
    /// Interior output width (`grid_w - 2 * halo`).
    pub out_w: usize,
    /// Interior output height (`grid_h - 2 * halo`).
    pub out_h: usize,
    /// Absolute source raster width.
    pub src_w: f64,
    /// Absolute source raster height.
    pub src_h: f64,
    /// Probe `(1/4, 1/4)` and `(3/4, 3/4)` quarter-points on cells `>= 8×8` (for steep DEM relief).
    pub check_subcell: bool,
    /// Refuse bilinear fill when corner span exceeds `0.35 * max(src_dim, 4.0)` (branch-cut guard).
    pub jump_guard: bool,
}

/// Accumulated source-pixel bounds and interior-intersection flag produced by [`fill_cell`].
#[derive(Debug, Clone, Copy)]
pub struct AdaptiveGridBounds {
    pub min_u: f32,
    pub max_u: f32,
    pub min_v: f32,
    pub max_v: f32,
    pub any_in: bool,
}

impl Default for AdaptiveGridBounds {
    fn default() -> Self {
        Self {
            min_u: f32::INFINITY,
            max_u: f32::NEG_INFINITY,
            min_v: f32::INFINITY,
            max_v: f32::NEG_INFINITY,
            any_in: false,
        }
    }
}

impl AdaptiveGridBounds {
    #[inline(always)]
    fn record(&mut self, uu: f32, vv: f32, [left, fw, top, fh]: [f32; 4], in_interior: bool) {
        if uu >= left - 1.0 && uu <= fw && vv >= top - 1.0 && vv <= fh {
            if in_interior {
                self.any_in = true;
            }
            self.min_u = self.min_u.min(uu);
            self.max_u = self.max_u.max(uu);
            self.min_v = self.min_v.min(vv);
            self.max_v = self.max_v.max(vv);
        }
    }
}

#[inline(always)]
fn wrap_rad_pi(d: f64) -> f64 {
    (d + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI
}

/// Clamp a source `u/v` extent to the raster's pixel window, padded by one pixel on the
/// high side for bilinear taps. Returns `(min_col, max_col, min_row, max_row)`, or `None`
/// when the clamped window is empty or exceeds `i32::MAX`.
#[inline(always)]
#[doc(hidden)]
pub fn checked_src_bounds(
    min_u: f32,
    max_u: f32,
    min_v: f32,
    max_v: f32,
    ifd_w: u32,
    ifd_h: u32,
) -> Option<(i32, i32, i32, i32)> {
    checked_src_bounds_at(
        PlanOrigin::default(),
        min_u,
        max_u,
        min_v,
        max_v,
        ifd_w,
        ifd_h,
    )
}

fn checked_src_bounds_at(
    origin: PlanOrigin,
    min_u: f32,
    max_u: f32,
    min_v: f32,
    max_v: f32,
    ifd_w: u32,
    ifd_h: u32,
) -> Option<(i32, i32, i32, i32)> {
    absolute_bounds(
        origin,
        min_u.into(),
        max_u.into(),
        min_v.into(),
        max_v.into(),
        ifd_w,
        ifd_h,
    )
}

fn absolute_bounds(
    origin: PlanOrigin,
    min_u: f64,
    max_u: f64,
    min_v: f64,
    max_v: f64,
    ifd_w: u32,
    ifd_h: u32,
) -> Option<(i32, i32, i32, i32)> {
    if ifd_w == 0
        || ifd_h == 0
        || !min_u.is_finite()
        || !max_u.is_finite()
        || !min_v.is_finite()
        || !max_v.is_finite()
    {
        return None;
    }
    let absolute =
        |value: f64, offset: i32| (value.floor() as i64).saturating_add(i64::from(offset));
    let c0 = absolute(min_u, origin.col).max(0);
    let c1 = absolute(max_u, origin.col)
        .saturating_add(1)
        .min(i64::from(ifd_w) - 1);
    let r0 = absolute(min_v, origin.row).max(0);
    let r1 = absolute(max_v, origin.row)
        .saturating_add(1)
        .min(i64::from(ifd_h) - 1);
    if c0 > c1 || r0 > r1 {
        return None;
    }
    Some((
        i32::try_from(c0).ok()?,
        i32::try_from(c1).ok()?,
        i32::try_from(r0).ok()?,
        i32::try_from(r1).ok()?,
    ))
}

/// Whether the source `u/v` extent, including the `+1` bilinear tap, lies wholly inside the
/// raster, so samplers can skip per-pixel bounds checks.
#[inline(always)]
#[doc(hidden)]
pub fn src_window_all_in_bounds(
    min_u: f32,
    max_u: f32,
    min_v: f32,
    max_v: f32,
    ifd_w: u32,
    ifd_h: u32,
) -> bool {
    grid::UvBounds {
        min_u,
        max_u,
        min_v,
        max_v,
    }
    .window(
        PlanOrigin::default(),
        FilterFootprint::Bilinear,
        ifd_w,
        ifd_h,
    )
    .is_some()
}

#[inline(always)]
fn fill_axis<const N: usize>(
    dim: u32,
    eval: impl Fn(usize) -> f64,
    scale: f64,
    offset: f64,
) -> (Box<[f32; N]>, f64, f64, i32) {
    let at = |i| scale * eval(i) + offset - 0.5;
    let org = if N == 0 {
        0
    } else {
        pick_origin(at(0).min(at(N - 1)), dim)
    };
    let mut out = Box::new([0.0f32; N]);
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for i in 0..N {
        let val = at(i);
        out[i] = compact(val - org as f64);
        lo = lo.min(val);
        hi = hi.max(val);
    }
    (out, lo, hi, org)
}

/// Inclusive cell rectangle `[x0..=x1, y0..=y1]` and its 4 pre-projected corners `(c00, c10, c01, c11)`.
#[derive(Debug, Clone, Copy)]
pub struct AdaptiveCell {
    pub x0: usize,
    pub y0: usize,
    pub x1: usize,
    pub y1: usize,
    pub c00: (f32, f32),
    pub c10: (f32, f32),
    pub c01: (f32, f32),
    pub c11: (f32, f32),
}

/// Raster and elevation parameters for [`CoordPlan::build_rpc`].
#[derive(Debug, Clone, Copy)]
pub struct RpcPlanSpec {
    /// Fallback or constant ellipsoidal height in metres (used when `dem` is `None` or returns `None`).
    pub rpc_height: f64,
    /// Full-resolution to IFD overview X scale factor.
    pub scale_x: f64,
    /// Full-resolution to IFD overview Y scale factor.
    pub scale_y: f64,
    /// Target IFD width in pixels.
    pub ifd_w: u32,
    /// Target IFD height in pixels.
    pub ifd_h: u32,
}

/// Recursively fill `(u, v)` source-pixel coordinates for `cell` using adaptive error-bounded
/// quadtree subdivision.
///
/// Subdivides wherever projection or terrain curvature exceeds `0.05` source pixels, crosses a
/// domain boundary, or trips `cfg.jump_guard` across a branch cut; skips provably empty cells in
/// `O(1)`; and linearly interpolates smooth cells.
#[inline]
pub fn fill_cell<F, G>(
    cell: AdaptiveCell,
    cfg: &AdaptiveGridConfig,
    project_px: &F,
    skip_all_nan_cell: &G,
    u: &mut [f32],
    v: &mut [f32],
    bounds: &mut AdaptiveGridBounds,
) where
    F: Fn(usize, usize) -> (f32, f32),
    G: Fn(usize, usize, usize, usize) -> bool,
{
    let AdaptiveCell {
        x0,
        y0,
        x1,
        y1,
        c00,
        c10,
        c01,
        c11,
    } = cell;
    let limits @ [left, fw, top, fh] = cfg.origin.limits(cfg.src_w, cfg.src_h);

    let interior_x0 = cfg.halo;
    let interior_x1 = cfg.halo + cfg.out_w;
    let interior_y0 = cfg.halo;
    let interior_y1 = cfg.halo + cfg.out_h;

    let w = x1 - x0;
    let h = y1 - y0;
    if w <= 2 || h <= 2 {
        for py in y0..=y1 {
            let row_off = py * cfg.grid_w;
            let row_in_interior = py >= interior_y0 && py < interior_y1;
            let u_row = &mut u[row_off + x0..=row_off + x1];
            let v_row = &mut v[row_off + x0..=row_off + x1];
            for (dx, (u_slot, v_slot)) in u_row.iter_mut().zip(v_row.iter_mut()).enumerate() {
                let px = x0 + dx;
                let (uu, vv) = project_px(px, py);
                *u_slot = uu;
                *v_slot = vv;
                bounds.record(
                    uu,
                    vv,
                    limits,
                    row_in_interior && px >= interior_x0 && px < interior_x1,
                );
            }
        }
        return;
    }

    let all_finite = c00.0.is_finite()
        && c00.1.is_finite()
        && c10.0.is_finite()
        && c10.1.is_finite()
        && c01.0.is_finite()
        && c01.1.is_finite()
        && c11.0.is_finite()
        && c11.1.is_finite();

    let xm = (x0 + x1) / 2;
    let ym = (y0 + y1) / 2;

    if !c00.0.is_finite()
        && !c10.0.is_finite()
        && !c01.0.is_finite()
        && !c11.0.is_finite()
        && skip_all_nan_cell(x0, y0, x1, y1)
    {
        return;
    }

    let cm = project_px(xm, ym);
    let ct = project_px(xm, y0);
    let cb = project_px(xm, y1);
    let cl = project_px(x0, ym);
    let cr = project_px(x1, ym);
    if all_finite {
        let tx = (xm - x0) as f32 / (w as f32);
        let ty = (ym - y0) as f32 / (h as f32);
        let interp = |fx: f32, fy: f32| -> (f32, f32) {
            let top_u = c00.0 + (c10.0 - c00.0) * fx;
            let bot_u = c01.0 + (c11.0 - c01.0) * fx;
            let top_v = c00.1 + (c10.1 - c00.1) * fx;
            let bot_v = c01.1 + (c11.1 - c01.1) * fx;
            (top_u + (bot_u - top_u) * fy, top_v + (bot_v - top_v) * fy)
        };

        let probes = [
            (cm, interp(tx, ty)),
            (ct, interp(tx, 0.0)),
            (cb, interp(tx, 1.0)),
            (cl, interp(0.0, ty)),
            (cr, interp(1.0, ty)),
        ];
        if probes
            .iter()
            .all(|(p, _)| p.0.is_finite() && p.1.is_finite())
        {
            // Curvature on opposite edges can cancel at the center. Require
            // every probe to be outside on the same side before rejecting.
            let err = probes.iter().fold(0.0_f32, |err, (p, est)| {
                err.max((p.0 - est.0).abs()).max((p.1 - est.1).abs())
            });
            let margin = 2.0 + err * 2.0;
            let pts = [c00, c10, c01, c11, cm, ct, cb, cl, cr];
            let all_outside = pts.iter().all(|p| p.0 < left - margin)
                || pts.iter().all(|p| p.0 > fw + margin)
                || pts.iter().all(|p| p.1 < top - margin)
                || pts.iter().all(|p| p.1 > fh + margin);
            if all_outside && err < 4.0 {
                return;
            }

            // Branch-cut / antimeridian jump guard: refuse to bilinearly fill across a
            // discontinuity spanning > 35% of the source raster across any pair of corners.
            let jump_ok = !cfg.jump_guard || {
                let u_min = c00.0.min(c10.0).min(c01.0).min(c11.0);
                let u_max = c00.0.max(c10.0).max(c01.0).max(c11.0);
                let v_min = c00.1.min(c10.1).min(c01.1).min(c11.1);
                let v_max = c00.1.max(c10.1).max(c01.1).max(c11.1);
                (u_max - u_min) <= 0.35 * (cfg.src_w as f32).max(4.0)
                    && (v_max - v_min) <= 0.35 * (cfg.src_h as f32).max(4.0)
            };

            if jump_ok && err <= 0.05 {
                let sub_ok = if cfg.check_subcell && (w >= 4 || h >= 4) {
                    let xq1 = x0 + w / 4;
                    let yq1 = y0 + h / 4;
                    let xq3 = x0 + (3 * w) / 4;
                    let yq3 = y0 + (3 * h) / 4;
                    let q1 = project_px(xq1, yq1);
                    let q3 = project_px(xq3, yq3);
                    let eq1 = interp(
                        (xq1 - x0) as f32 / w as f32,
                        (yq1 - y0) as f32 / h as f32,
                    );
                    let eq3 = interp(
                        (xq3 - x0) as f32 / w as f32,
                        (yq3 - y0) as f32 / h as f32,
                    );
                    q1.0.is_finite()
                        && q1.1.is_finite()
                        && q3.0.is_finite()
                        && q3.1.is_finite()
                        && (q1.0 - eq1.0).abs().max((q1.1 - eq1.1).abs()) <= 0.05
                        && (q3.0 - eq3.0).abs().max((q3.1 - eq3.1).abs()) <= 0.05
                } else {
                    true
                };
                if sub_ok {
                    let inv_w = 1.0f32 / (w as f32);
                    let inv_h = 1.0f32 / (h as f32);
                    // By convexity of bilinear interpolation, if all 4 corners lie inside
                    // `[-1, fw] x [-1, fh]`, every interior pixel does too: update bounds ONCE
                    // in O(1) and run a branchless auto-vectorizable inner fill loop.
                    let c_min_u = c00.0.min(c10.0).min(c01.0).min(c11.0);
                    let c_max_u = c00.0.max(c10.0).max(c01.0).max(c11.0);
                    let c_min_v = c00.1.min(c10.1).min(c01.1).min(c11.1);
                    let c_max_v = c00.1.max(c10.1).max(c01.1).max(c11.1);
                    let all_in_src = c_min_u >= left - 1.0
                        && c_max_u <= fw
                        && c_min_v >= top - 1.0
                        && c_max_v <= fh;

                    if all_in_src {
                        bounds.min_u = bounds.min_u.min(c_min_u);
                        bounds.max_u = bounds.max_u.max(c_max_u);
                        bounds.min_v = bounds.min_v.min(c_min_v);
                        bounds.max_v = bounds.max_v.max(c_max_v);
                        if x0 < interior_x1
                            && x1 >= interior_x0
                            && y0 < interior_y1
                            && y1 >= interior_y0
                        {
                            bounds.any_in = true;
                        }
                        for py in y0..=y1 {
                            let fy = (py - y0) as f32 * inv_h;
                            let lu = c00.0 + (c01.0 - c00.0) * fy;
                            let ru = c10.0 + (c11.0 - c10.0) * fy;
                            let lv = c00.1 + (c01.1 - c00.1) * fy;
                            let rv = c10.1 + (c11.1 - c10.1) * fy;
                            let du = (ru - lu) * inv_w;
                            let dv = (rv - lv) * inv_w;
                            let row_off = py * cfg.grid_w;
                            let u_row = &mut u[row_off + x0..=row_off + x1];
                            let v_row = &mut v[row_off + x0..=row_off + x1];
                            for (dx, (u_slot, v_slot)) in
                                u_row.iter_mut().zip(v_row.iter_mut()).enumerate()
                            {
                                let dxf = dx as f32;
                                *u_slot = lu + du * dxf;
                                *v_slot = lv + dv * dxf;
                            }
                        }
                    } else {
                        for py in y0..=y1 {
                            let fy = (py - y0) as f32 * inv_h;
                            let lu = c00.0 + (c01.0 - c00.0) * fy;
                            let ru = c10.0 + (c11.0 - c10.0) * fy;
                            let lv = c00.1 + (c01.1 - c00.1) * fy;
                            let rv = c10.1 + (c11.1 - c10.1) * fy;
                            let du = (ru - lu) * inv_w;
                            let dv = (rv - lv) * inv_w;
                            let row_off = py * cfg.grid_w;
                            let row_in_interior = py >= interior_y0 && py < interior_y1;
                            let u_row = &mut u[row_off + x0..=row_off + x1];
                            let v_row = &mut v[row_off + x0..=row_off + x1];
                            for (dx, (u_slot, v_slot)) in
                                u_row.iter_mut().zip(v_row.iter_mut()).enumerate()
                            {
                                let dxf = dx as f32;
                                let uu = lu + du * dxf;
                                let vv = lv + dv * dxf;
                                *u_slot = uu;
                                *v_slot = vv;
                                let px = x0 + dx;
                                bounds.record(
                                    uu,
                                    vv,
                                    limits,
                                    row_in_interior && px >= interior_x0 && px < interior_x1,
                                );
                            }
                        }
                    }
                    return;
                }
            }
        }
    }

    // Reuse the midpoint probes as corners of the non-overlapping quadrants.
    fill_cell(
        AdaptiveCell {
            x0,
            y0,
            x1: xm,
            y1: ym,
            c00,
            c10: ct,
            c01: cl,
            c11: cm,
        },
        cfg,
        project_px,
        skip_all_nan_cell,
        u,
        v,
        bounds,
    );

    if xm < x1 {
        let q10_00 = project_px(xm + 1, y0);
        let q10_01 = project_px(xm + 1, ym);
        fill_cell(
            AdaptiveCell {
                x0: xm + 1,
                y0,
                x1,
                y1: ym,
                c00: q10_00,
                c10,
                c01: q10_01,
                c11: cr,
            },
            cfg,
            project_px,
            skip_all_nan_cell,
            u,
            v,
            bounds,
        );
    }

    if ym < y1 {
        let q01_00 = project_px(x0, ym + 1);
        let q01_10 = project_px(xm, ym + 1);
        fill_cell(
            AdaptiveCell {
                x0,
                y0: ym + 1,
                x1: xm,
                y1,
                c00: q01_00,
                c10: q01_10,
                c01,
                c11: cb,
            },
            cfg,
            project_px,
            skip_all_nan_cell,
            u,
            v,
            bounds,
        );
    }

    if xm < x1 && ym < y1 {
        let q11_00 = project_px(xm + 1, ym + 1);
        let q11_10 = project_px(x1, ym + 1);
        let q11_01 = project_px(xm + 1, y1);
        fill_cell(
            AdaptiveCell {
                x0: xm + 1,
                y0: ym + 1,
                x1,
                y1,
                c00: q11_00,
                c10: q11_10,
                c01: q11_01,
                c11,
            },
            cfg,
            project_px,
            skip_all_nan_cell,
            u,
            v,
            bounds,
        );
    }
}

/// Tile a `cfg.grid_w × cfg.grid_h` output buffer into `16×16` top-level cells and fill each via
/// [`fill_cell`]. `u` and `v` must be pre-initialized (typically to `f32::NAN`) with length
/// `>= cfg.grid_w * cfg.grid_h`.
#[inline]
pub fn fill_adaptive_grid<F, G>(
    cfg: &AdaptiveGridConfig,
    project_px: F,
    skip_all_nan_cell: G,
    u: &mut [f32],
    v: &mut [f32],
) -> AdaptiveGridBounds
where
    F: Fn(usize, usize) -> (f32, f32),
    G: Fn(usize, usize, usize, usize) -> bool,
{
    let mut bounds = AdaptiveGridBounds::default();
    if cfg.grid_w == 0 || cfg.grid_h == 0 {
        return bounds;
    }
    let step = 16usize;
    let mut y0 = 0usize;
    while y0 < cfg.grid_h {
        let y1 = (y0 + step - 1).min(cfg.grid_h - 1);
        let mut x0 = 0usize;
        while x0 < cfg.grid_w {
            let x1 = (x0 + step - 1).min(cfg.grid_w - 1);
            let c00 = project_px(x0, y0);
            let c10 = project_px(x1, y0);
            let c01 = project_px(x0, y1);
            let c11 = project_px(x1, y1);
            fill_cell(
                AdaptiveCell {
                    x0,
                    y0,
                    x1,
                    y1,
                    c00,
                    c10,
                    c01,
                    c11,
                },
                cfg,
                &project_px,
                &skip_all_nan_cell,
                u,
                v,
                &mut bounds,
            );
            x0 += step;
        }
        y0 += step;
    }
    bounds
}

pub use cogzilla_raster::coord_scale::GRID_DIM;

mod grid;
pub use grid::{ControlGrid, FilterFootprint, GridPlan};

/// Returns `true` if any cell of a `GRID_DIM × GRID_DIM` (`17×17`) bilinear control grid
/// exhibits a seam/branch-cut discontinuity (any cell corner span exceeding `35%` of the
/// source raster extent) or excessive second-difference curvature (`> 0.4` px, corresponding
/// to `> 0.05` px bilinear midpoint error) that would smear pixels across a longitude seam
/// (such as `±180°` in polar/conic projections) or near a pole.
pub fn grid2d_has_seam_or_curvature(
    grid_u: &[f32; GRID_DIM * GRID_DIM],
    grid_v: &[f32; GRID_DIM * GRID_DIM],
    src_w: f32,
    src_h: f32,
) -> bool {
    let max_span_u = 0.35 * src_w.max(4.0);
    let max_span_v = 0.35 * src_h.max(4.0);
    for gy in 0..(GRID_DIM - 1) {
        let row0 = gy * GRID_DIM;
        let row1 = row0 + GRID_DIM;
        for gx in 0..(GRID_DIM - 1) {
            let u00 = grid_u[row0 + gx];
            let u10 = grid_u[row0 + gx + 1];
            let u01 = grid_u[row1 + gx];
            let u11 = grid_u[row1 + gx + 1];
            let v00 = grid_v[row0 + gx];
            let v10 = grid_v[row0 + gx + 1];
            let v01 = grid_v[row1 + gx];
            let v11 = grid_v[row1 + gx + 1];
            if !u00.is_finite()
                || !u10.is_finite()
                || !u01.is_finite()
                || !u11.is_finite()
                || !v00.is_finite()
                || !v10.is_finite()
                || !v01.is_finite()
                || !v11.is_finite()
            {
                return true;
            }
            let u_min = u00.min(u10).min(u01).min(u11);
            let u_max = u00.max(u10).max(u01).max(u11);
            let v_min = v00.min(v10).min(v01).min(v11);
            let v_max = v00.max(v10).max(v01).max(v11);
            if (u_max - u_min) > max_span_u || (v_max - v_min) > max_span_v {
                return true;
            }
        }
    }
    const MAX_D2: f32 = 0.4;
    for gy in 0..GRID_DIM {
        let row = gy * GRID_DIM;
        for gx in 1..(GRID_DIM - 1) {
            let d2u = (grid_u[row + gx + 1] - 2.0 * grid_u[row + gx] + grid_u[row + gx - 1]).abs();
            let d2v = (grid_v[row + gx + 1] - 2.0 * grid_v[row + gx] + grid_v[row + gx - 1]).abs();
            if d2u > MAX_D2 || d2v > MAX_D2 {
                return true;
            }
        }
    }
    for gy in 1..(GRID_DIM - 1) {
        let prev = (gy - 1) * GRID_DIM;
        let curr = gy * GRID_DIM;
        let next = (gy + 1) * GRID_DIM;
        for gx in 0..GRID_DIM {
            let d2u = (grid_u[next + gx] - 2.0 * grid_u[curr + gx] + grid_u[prev + gx]).abs();
            let d2v = (grid_v[next + gx] - 2.0 * grid_v[curr + gx] + grid_v[prev + gx]).abs();
            if d2u > MAX_D2 || d2v > MAX_D2 {
                return true;
            }
        }
    }
    false
}

/// Precomputed coordinate mapping from output XYZ tile pixels -> source IFD pixel-center space
/// relative to [Self::origin]. Source windows and tile ranges are absolute.
#[allow(clippy::large_enum_variant)] // Grid2D keeps 17x17 f32 control grids stack-inline on the tile hot path
pub enum CoordPlan<const N: usize> {
    /// Separable 1D mapping (`EPSG:3857` and `EPSG:4326` with axis-aligned GeoTransform).
    /// Vertical weight and source row pointers are invariant across every output scanline!
    Separable1D {
        origin: PlanOrigin,
        u: Box<[f32; N]>,
        v: Box<[f32; N]>,
        src_min_col: i32,
        src_max_col: i32,
        src_min_row: i32,
        src_max_row: i32,
        all_in_bounds: bool,
    },
    /// Validated 17×17 control grid.
    Grid2D(GridPlan<N>),
    /// Exact per-pixel closed-form coordinates for low-zoom (z <= 8) projected tiles where
    /// wide tile spans (~100s–1000s km) exceed linear grid curvature or cross projection boundaries.
    Exact2D {
        origin: PlanOrigin,
        u: Box<[f32]>,
        v: Box<[f32]>,
        src_min_col: i32,
        src_max_col: i32,
        src_min_row: i32,
        src_max_row: i32,
        all_in_bounds: bool,
    },
}

impl<const N: usize> std::fmt::Debug for CoordPlan<N> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (name, size_key, size_val) = match self {
            Self::Separable1D { .. } => ("CoordPlan::Separable1D", "n", N),
            Self::Grid2D(_) => ("CoordPlan::Grid2D", "n", N),
            Self::Exact2D { u, .. } => ("CoordPlan::Exact2D", "len", u.len()),
        };
        let (src_min_col, src_max_col, src_min_row, src_max_row) = self.src_pixel_bounds();
        f.debug_struct(name)
            .field(size_key, &size_val)
            .field("src_min_col", &src_min_col)
            .field("src_max_col", &src_max_col)
            .field("src_min_row", &src_min_row)
            .field("src_max_row", &src_max_row)
            .field("all_in_bounds", &self.all_in_bounds())
            .finish_non_exhaustive()
    }
}

impl<const N: usize> CoordPlan<N> {
    /// Build a coordinate plan for output XYZ `tile`, using a nonlinear `GcpPoly` when present
    /// or delegating directly to the zero-overhead affine path when `gcp_poly` is `None`.
    /// Returns `None` if the tile lies completely outside `[0..ifd_w, 0..ifd_h]`.
    pub fn build(
        crs: &CrsModel,
        crs_to_pixel: &Affine2D,
        gcp_poly: Option<&cogzilla_raster::GcpPoly>,
        ifd_w: u32,
        ifd_h: u32,
        tile: TileCoord,
    ) -> Option<Self> {
        let Some(poly) = gcp_poly else {
            return Self::build_affine(crs, crs_to_pixel, ifd_w, ifd_h, tile);
        };
        let [min_x, min_y, max_x, max_y] = tile_bounds_3857(tile).to_array();
        let step_x = (max_x - min_x) / (N as f64);
        let step_y = (max_y - min_y) / (N as f64);
        let domain = crs.lon_domain_from_crs_to_pixel(crs_to_pixel, ifd_w);
        Self::build_exact_2d(ifd_w, ifd_h, |px, py| {
            let my = max_y - (py as f64 + 0.5) * step_y;
            let mx = min_x + (px as f64 + 0.5) * step_x;
            let (sx, sy) = from_3857(crs, mx, my);
            if !sx.is_finite() || !sy.is_finite() {
                return (f64::NAN, f64::NAN);
            }
            let (col, row) = poly.crs_to_pixel(domain.wrap(sx), sy);
            (col - 0.5, row - 0.5)
        })
    }

    /// Affine-only fast path for [`Self::build`].
    fn build_affine(
        crs: &CrsModel,
        crs_to_pixel: &Affine2D,
        ifd_w: u32,
        ifd_h: u32,
        tile: TileCoord,
    ) -> Option<Self> {
        let [min_x, min_y, max_x, max_y] = tile_bounds_3857(tile).to_array();
        let step_x = (max_x - min_x) / (N as f64);
        let step_y = (max_y - min_y) / (N as f64);

        let branch_lon0: Option<f64> = match crs.projection() {
            Projection::Sinusoidal(p) => Some(p.lon0_deg()),
            Projection::EqualEarth(p) => Some(p.lon0_deg()),
            Projection::Mollweide(p) => Some(p.lon0_deg()),
            Projection::Albers(p) => Some(p.lon0_deg()),
            Projection::LambertConformalConic(p) => Some(p.lon0_deg()),
            Projection::CylindricalEqualArea(p) => Some(p.lon0_deg()),
            Projection::Equirectangular(p) => Some(p.lon0_deg()),
            Projection::Mercator(p) => Some(p.lon0_deg()),
            Projection::Geostationary(p) => Some(p.lon0_deg()),
            _ => None,
        }
        .map(f64::to_radians);
        let straddles_branch_cut = branch_lon0.is_some_and(|lon0| {
            let (lon_w, _) = mercator_to_lonlat_rad(min_x + 0.5 * step_x, max_y);
            let (lon_e, _) = mercator_to_lonlat_rad(max_x - 0.5 * step_x, max_y);
            wrap_rad_pi(lon_w - lon0) > 0.0 && wrap_rad_pi(lon_e - lon0) < 0.0
        });

        // The separable fast path assumes no datum shift between WGS84 and the source CRS.
        if crs_to_pixel.is_axis_aligned()
            && !straddles_branch_cut
            && crs.datum_bridge().is_wgs84()
            && matches!(
                crs.projection(),
                Projection::WebMercator
                    | Projection::WorldMercator
                    | Projection::Geographic
                    | Projection::CylindricalEqualArea(_)
                    | Projection::Equirectangular(_)
                    | Projection::Mercator(_)
            )
        {
            let mx_at = |px: usize| min_x + (px as f64 + 0.5) * step_x;
            let my_at = |py: usize| max_y - (py as f64 + 0.5) * step_y;
            let (u, min_u, max_u, v, min_v, max_v, col, row) = match crs.projection() {
                Projection::WebMercator => {
                    let (u, lo_u, hi_u, col) =
                        fill_axis::<N>(ifd_w, mx_at, crs_to_pixel.a, crs_to_pixel.c);
                    let (v, lo_v, hi_v, row) =
                        fill_axis::<N>(ifd_h, my_at, crs_to_pixel.e, crs_to_pixel.f);
                    (u, lo_u, hi_u, v, lo_v, hi_v, col, row)
                }
                Projection::WorldMercator => {
                    let (u, lo_u, hi_u, col) =
                        fill_axis::<N>(ifd_w, mx_at, crs_to_pixel.a, crs_to_pixel.c);
                    let (v, lo_v, hi_v, row) = fill_axis::<N>(
                        ifd_h,
                        |py| from_3857(crs, 0.0, my_at(py)).1,
                        crs_to_pixel.e,
                        crs_to_pixel.f,
                    );
                    (u, lo_u, hi_u, v, lo_v, hi_v, col, row)
                }
                Projection::Geographic => {
                    let lon_domain = crs.lon_domain_from_crs_to_pixel(crs_to_pixel, ifd_w);
                    let (u, lo_u, hi_u, col) = fill_axis::<N>(
                        ifd_w,
                        |px| lon_domain.wrap(mercator_to_lonlat_deg(mx_at(px), 0.0).0),
                        crs_to_pixel.a,
                        crs_to_pixel.c,
                    );
                    let (v, lo_v, hi_v, row) = fill_axis::<N>(
                        ifd_h,
                        |py| mercator_to_lonlat_deg(0.0, my_at(py)).1,
                        crs_to_pixel.e,
                        crs_to_pixel.f,
                    );
                    (u, lo_u, hi_u, v, lo_v, hi_v, col, row)
                }
                Projection::CylindricalEqualArea(cea) => {
                    let (u, lo_u, hi_u, col) = fill_axis::<N>(
                        ifd_w,
                        |px| cea.forward_x(mercator_to_lonlat_rad(mx_at(px), 0.0).0),
                        crs_to_pixel.a,
                        crs_to_pixel.c,
                    );
                    let (v, lo_v, hi_v, row) = fill_axis::<N>(
                        ifd_h,
                        |py| cea.forward_y(mercator_to_lonlat_rad(0.0, my_at(py)).1),
                        crs_to_pixel.e,
                        crs_to_pixel.f,
                    );
                    (u, lo_u, hi_u, v, lo_v, hi_v, col, row)
                }
                Projection::Equirectangular(eqc) => {
                    let (u, lo_u, hi_u, col) = fill_axis::<N>(
                        ifd_w,
                        |px| eqc.forward_x(mercator_to_lonlat_rad(mx_at(px), 0.0).0),
                        crs_to_pixel.a,
                        crs_to_pixel.c,
                    );
                    let (v, lo_v, hi_v, row) = fill_axis::<N>(
                        ifd_h,
                        |py| eqc.forward_y(mercator_to_lonlat_rad(0.0, my_at(py)).1),
                        crs_to_pixel.e,
                        crs_to_pixel.f,
                    );
                    (u, lo_u, hi_u, v, lo_v, hi_v, col, row)
                }
                Projection::Mercator(merc) => {
                    let (u, lo_u, hi_u, col) = fill_axis::<N>(
                        ifd_w,
                        |px| merc.forward_x(mercator_to_lonlat_rad(mx_at(px), 0.0).0),
                        crs_to_pixel.a,
                        crs_to_pixel.c,
                    );
                    let (v, lo_v, hi_v, row) = fill_axis::<N>(
                        ifd_h,
                        |py| merc.forward_y(mercator_to_lonlat_rad(0.0, my_at(py)).1),
                        crs_to_pixel.e,
                        crs_to_pixel.f,
                    );
                    (u, lo_u, hi_u, v, lo_v, hi_v, col, row)
                }
                _ => unreachable!(),
            };

            let (sx, sy) = cogzilla_raster::coord_scale::separable_coord_scale(&u[..], &v[..]);
            let (left, right) = fetch_axis(min_u, max_u, ifd_w, sx)?;
            let (top, bottom) = fetch_axis(min_v, max_v, ifd_h, sy)?;
            let (src_min_col, src_max_col, src_min_row, src_max_row) = absolute_bounds(
                PlanOrigin::default(),
                left,
                right,
                top,
                bottom,
                ifd_w,
                ifd_h,
            )?;

            let all_in_bounds = min_u >= 0.0
                && min_v >= 0.0
                && max_u.floor() + 1.0 < ifd_w as f64
                && max_v.floor() + 1.0 < ifd_h as f64;

            Some(Self::Separable1D {
                origin: PlanOrigin { col, row },
                u,
                v,
                src_min_col,
                src_max_col,
                src_min_row,
                src_max_row,
                all_in_bounds,
            })
        } else {
            // For z >= 9 (and not on the eastern antimeridian tile column or an interior
            // `lon0 ± π` projection branch cut), try the fast 17x17 bilinear control grid first.
            // If all 289 control points are finite, return `Grid2D` (or `None` if strictly outside
            // the raster); if any control point hits a projection domain boundary, fall through
            // to adaptive `Exact2D` so boundary 16x16 blocks are never dropped or smeared.
            let tile_center =
                || mercator_to_lonlat_rad(0.5 * (min_x + max_x), 0.5 * (min_y + max_y));
            // Projection centres come from inverting the false origin (the projection structs
            // keep their internal radians private).
            let near_singularity = match crs.projection() {
                Projection::Laea(p) => {
                    let (lon0, lat0) = p.inverse(p.false_easting(), p.false_northing());
                    // Polar aspects have no interior antipodal singularity.
                    let polar = (lat0.abs() - std::f64::consts::FRAC_PI_2).abs() < 1e-9;
                    !polar && {
                        let (lon_c, lat_c) = tile_center();
                        let cos_dist = lat0.sin() * lat_c.sin()
                            + lat0.cos() * lat_c.cos() * (lon_c - lon0).cos();
                        1.0 + cos_dist < 0.02
                    }
                }
                Projection::ObliqueStereographic(p) => {
                    let (lon0, lat0) = p.inverse(p.false_easting(), p.false_northing());
                    let (lon_c, lat_c) = tile_center();
                    let cos_dist =
                        lat0.sin() * lat_c.sin() + lat0.cos() * lat_c.cos() * (lon_c - lon0).cos();
                    1.0 + cos_dist < 0.05
                }
                Projection::SwissObliqueMercator(p) => {
                    let (lon0, lat0) = p.inverse(p.false_easting(), p.false_northing());
                    let (lon_c, lat_c) = tile_center();
                    let sin_br =
                        lat0.cos() * lat_c.sin() - lat0.sin() * lat_c.cos() * (lon_c - lon0).cos();
                    sin_br.abs() > 0.98
                }
                Projection::Geostationary(p) => {
                    let (lon_c, lat_c) = tile_center();
                    let cos_psi = lat_c.cos() * (lon_c - p.lon0_deg().to_radians()).cos();
                    // `sin(max_limb_angle)` is `a / H`.
                    cos_psi < p.max_limb_angle_rad().sin() + 0.08
                }
                _ => false,
            };
            let lon_domain = crs.lon_domain_from_crs_to_pixel(crs_to_pixel, ifd_w);
            let eval_px_uv = |px_f: f64, py_f: f64| -> (f64, f64) {
                let mx = min_x + (px_f + 0.5) * step_x;
                let my = max_y - (py_f + 0.5) * step_y;
                let (sx, sy) = from_3857(crs, mx, my);
                let sx = lon_domain.wrap(sx);
                if !sx.is_finite() || !sy.is_finite() {
                    return (f64::NAN, f64::NAN);
                }
                let (col, row) = crs_to_pixel.forward(sx, sy);
                (col - 0.5, row - 0.5)
            };
            // Error-bounded `Grid2D` promotion: try the compact 17x17 bilinear control grid
            // starting at `z >= 2` (not only `z > 8`), verifying `<= 0.05 px` midpoint accuracy
            // for `z <= 8` (after `grid2d_has_seam_or_curvature`) so low-zoom smooth tiles avoid
            // 512 KiB–2 MiB `Exact2D` allocations and GPU uploads while curved tiles fall back cleanly.
            let try_grid_2d = tile.z() >= 2
                && ((tile.x() as u64) + 1 < (1u64 << tile.z().min(30)))
                && !straddles_branch_cut
                && !near_singularity;
            if try_grid_2d
                && let Some(grid) = ControlGrid::build(None, N, N, ifd_w, ifd_h, eval_px_uv)
            {
                let (grid_u, grid_v) = grid.knots();
                let mut accurate = true;
                if matches!(crs.projection(), Projection::RotatedPole(_)) {
                    // Reject Grid2D if adjacent control knots jump across the rotated ±180° antimeridian.
                    let max_step_px =
                        (180.0 * crs_to_pixel.a.hypot(crs_to_pixel.b)).max(1.0) as f32;
                    'rot_check: for gy in 0..GRID_DIM {
                        for gx in 0..GRID_DIM {
                            let u0 = grid_u[gy * GRID_DIM + gx];
                            if gx + 1 < GRID_DIM
                                && (grid_u[gy * GRID_DIM + gx + 1] - u0).abs() > max_step_px
                            {
                                accurate = false;
                                break 'rot_check;
                            }
                            if gy + 1 < GRID_DIM
                                && (grid_u[(gy + 1) * GRID_DIM + gx] - u0).abs() > max_step_px
                            {
                                accurate = false;
                                break 'rot_check;
                            }
                        }
                    }
                }

                // For low-zoom tiles (`z <= 8`), verify that bilinear interpolation across EVERY
                // in-bounds 16x16 cell stays within `0.05` source pixels. Seam/branch-cut jumps
                // across all 4 corners are already rejected by `grid2d_has_seam_or_curvature` above.
                if accurate && tile.z() <= 8 {
                    let cell_px = N as f64 / (GRID_DIM - 1) as f64;
                    let [left, fw, top, fh] = grid.origin.limits(ifd_w.into(), ifd_h.into());

                    'low_z_check: for gy_i in 0..(GRID_DIM - 1) {
                        for gx_i in 0..(GRID_DIM - 1) {
                            let i00 = gy_i * GRID_DIM + gx_i;
                            let u00 = grid_u[i00];
                            let u10 = grid_u[i00 + 1];
                            let u01 = grid_u[i00 + GRID_DIM];
                            let u11 = grid_u[i00 + GRID_DIM + 1];
                            let v00 = grid_v[i00];
                            let v10 = grid_v[i00 + 1];
                            let v01 = grid_v[i00 + GRID_DIM];
                            let v11 = grid_v[i00 + GRID_DIM + 1];
                            let cu_min = u00.min(u10).min(u01).min(u11);
                            let cu_max = u00.max(u10).max(u01).max(u11);
                            let cv_min = v00.min(v10).min(v01).min(v11);
                            let cv_max = v00.max(v10).max(v01).max(v11);
                            if cu_max < left - 4.0
                                || cu_min > fw + 4.0
                                || cv_max < top - 4.0
                                || cv_min > fh + 4.0
                            {
                                continue;
                            }
                            let check_pt = |fx: f64, fy: f64| -> bool {
                                let (bi_u, bi_v) = cogzilla_raster::grid::eval_grid_cell(
                                    grid_u, grid_v, gx_i, gy_i, fx, fy,
                                );
                                let (ex_u, ex_v) = grid.origin.local(eval_px_uv(
                                    (gx_i as f64 + fx) * cell_px,
                                    (gy_i as f64 + fy) * cell_px,
                                ));
                                ex_u.is_finite()
                                    && ex_v.is_finite()
                                    && (ex_u - bi_u).abs() <= 0.045
                                    && (ex_v - bi_v).abs() <= 0.045
                            };
                            // Check center AND top/left edge midpoints (plus outer right/bottom
                            // borders) so saddle curvature (where d2u/dx2 and d2u/dy2 cancel at
                            // the center) is always caught on every edge.
                            if !check_pt(0.5, 0.5)
                                || !check_pt(0.5, 0.0)
                                || !check_pt(0.0, 0.5)
                                || (gx_i == GRID_DIM - 2 && !check_pt(1.0, 0.5))
                                || (gy_i == GRID_DIM - 2 && !check_pt(0.5, 1.0))
                            {
                                accurate = false;
                                break 'low_z_check;
                            }
                        }
                    }
                }

                if accurate {
                    return GridPlan::finish(grid, ifd_w, ifd_h).map(Self::Grid2D);
                }
            }

            // Low-zoom projected tile (z=0..8) or z>=9 tile straddling a projection boundary:
            // adaptive error-bounded quadtree subdivision.
            let project_px = |px: usize, py: usize| eval_px_uv(px as f64, py as f64);
            let geos_limb_guard = match crs.projection() {
                // `sin(min_limb_angle)` is `b / H`.
                Projection::Geostationary(p) => Some((
                    p.lon0_deg().to_radians(),
                    p.min_limb_angle_rad().sin() - 0.02,
                )),
                _ => None,
            };
            let cell_outside_geos = |x0: usize, y0: usize, x1: usize, y1: usize| -> bool {
                let Some((lon0, min_cos)) = geos_limb_guard else {
                    return false;
                };
                let (lon_l, lat_max) = mercator_to_lonlat_rad(
                    min_x + (x0 as f64 + 0.5) * step_x,
                    max_y - (y0 as f64 + 0.5) * step_y,
                );
                let (lon_r, lat_min) = mercator_to_lonlat_rad(
                    min_x + (x1 as f64 + 0.5) * step_x,
                    max_y - (y1 as f64 + 0.5) * step_y,
                );
                if lon_r - lon_l >= std::f64::consts::PI {
                    return false;
                }
                let abs_lat_min = if lat_min <= 0.0 && lat_max >= 0.0 {
                    0.0
                } else {
                    lat_min.abs().min(lat_max.abs())
                };
                let dl_l = wrap_rad_pi(lon_l - lon0);
                let dl_r = wrap_rad_pi(lon_r - lon0);
                let min_abs_dlon = if dl_l <= 0.0 && dl_r >= 0.0 {
                    0.0
                } else {
                    dl_l.abs().min(dl_r.abs())
                };
                abs_lat_min.cos() * min_abs_dlon.cos() < min_cos
            };
            Self::build_adaptive_exact_2d(ifd_w, ifd_h, project_px, cell_outside_geos)
        }
    }

    /// Build a coordinate plan for an RPC00B sensor model with either constant ellipsoidal height
    /// (`dem == None`) or live DEM-sampled elevations (`dem == Some(...)`).
    ///
    /// Evaluate each output pixel because samples within a cell cannot bound rational
    /// polynomial curvature or the elevation between those samples.
    pub fn build_rpc(
        rpc: &RpcModel,
        dem: Option<&dyn ElevationSampler>,
        spec: RpcPlanSpec,
        tile: TileCoord,
    ) -> Option<Self> {
        let RpcPlanSpec {
            rpc_height,
            scale_x,
            scale_y,
            ifd_w,
            ifd_h,
        } = spec;
        let [min_x, min_y, max_x, max_y] = tile_bounds_3857(tile).to_array();
        let step_x = (max_x - min_x) / (N as f64);
        let step_y = (max_y - min_y) / (N as f64);

        let lon: [f64; N] = std::array::from_fn(|px| {
            mercator_to_lonlat_deg(min_x + (px as f64 + 0.5) * step_x, 0.0).0
        });
        let lat: [f64; N] = std::array::from_fn(|py| {
            mercator_to_lonlat_deg(0.0, max_y - (py as f64 + 0.5) * step_y).1
        });
        Self::build_exact_2d(ifd_w, ifd_h, |px, py| {
            let (lon, lat) = (lon[px], lat[py]);
            let h = dem
                .and_then(|d| d.sample_lonlat(lon, lat))
                .unwrap_or(rpc_height);
            rpc.forward_to_ifd_uv(lon, lat, h, scale_x, scale_y)
        })
    }

    fn build_exact_2d(
        ifd_w: u32,
        ifd_h: u32,
        project: impl Fn(usize, usize) -> (f64, f64),
    ) -> Option<Self> {
        let origin = PlanOrigin::estimate::<N>(ifd_w, ifd_h, &project);
        let limits = origin.limits(ifd_w.into(), ifd_h.into());
        let mut u = Vec::with_capacity(N * N);
        let mut v = Vec::with_capacity(N * N);
        let mut bounds = AdaptiveGridBounds::default();
        for py in 0..N {
            for px in 0..N {
                let (uu, vv) = origin.local(project(px, py));
                u.push(uu);
                v.push(vv);
                bounds.record(uu, vv, limits, true);
            }
        }
        Self::finish_exact_2d(
            origin,
            bounds,
            u.into_boxed_slice(),
            v.into_boxed_slice(),
            ifd_w,
            ifd_h,
        )
    }

    fn build_adaptive_exact_2d<
        F: Fn(usize, usize) -> (f64, f64),
        G: Fn(usize, usize, usize, usize) -> bool,
    >(
        ifd_w: u32,
        ifd_h: u32,
        project_px: F,
        cell_outside_geos: G,
    ) -> Option<Self> {
        let mut u = vec![f32::NAN; N * N].into_boxed_slice();
        let mut v = vec![f32::NAN; N * N].into_boxed_slice();
        let origin = PlanOrigin::estimate::<N>(ifd_w, ifd_h, &project_px);
        let cfg = AdaptiveGridConfig {
            origin,
            grid_w: N,
            grid_h: N,
            halo: 0,
            out_w: N,
            out_h: N,
            src_w: ifd_w.into(),
            src_h: ifd_h.into(),
            check_subcell: true,
            jump_guard: true,
        };
        let bounds = fill_adaptive_grid(
            &cfg,
            |x, y| origin.local(project_px(x, y)),
            cell_outside_geos,
            &mut u,
            &mut v,
        );
        Self::finish_exact_2d(origin, bounds, u, v, ifd_w, ifd_h)
    }

    fn finish_exact_2d(
        origin: PlanOrigin,
        mut bounds: AdaptiveGridBounds,
        u: Box<[f32]>,
        v: Box<[f32]>,
        ifd_w: u32,
        ifd_h: u32,
    ) -> Option<Self> {
        if !bounds.any_in {
            // The adaptive pass only records bilinear neighbours. Test paired
            // coordinates here so a rotated tile cannot pass on extrema alone.
            let (sx, sy) = cogzilla_raster::coord_scale::exact_coord_scale(&u, &v, N, N);
            let limits @ [left, right, top, bottom] = origin.limits(ifd_w.into(), ifd_h.into());
            for (&x, &y) in u.iter().zip(v.iter()) {
                if x + sx * 0.5 > left - 0.5
                    && x - sx * 0.5 < right - 0.5
                    && y + sy * 0.5 > top - 0.5
                    && y - sy * 0.5 < bottom - 0.5
                {
                    bounds.record(
                        x.clamp(left - 0.5, right - 0.5),
                        y.clamp(top - 0.5, bottom - 0.5),
                        limits,
                        true,
                    );
                }
            }
            if !bounds.any_in {
                return None;
            }
        }
        let (src_min_col, src_max_col, src_min_row, src_max_row) = checked_src_bounds_at(
            origin,
            bounds.min_u,
            bounds.max_u,
            bounds.min_v,
            bounds.max_v,
            ifd_w,
            ifd_h,
        )?;

        Some(Self::Exact2D {
            origin,
            u,
            v,
            src_min_col,
            src_max_col,
            src_min_row,
            src_max_row,
            all_in_bounds: false,
        })
    }
    /// Absolute source pixel at local (0, 0).
    pub fn origin(&self) -> PlanOrigin {
        match self {
            Self::Separable1D { origin, .. } | Self::Exact2D { origin, .. } => *origin,
            Self::Grid2D(grid) => grid.origin(),
        }
    }

    /// Cached coverage hint (bilinear for projection-built grids). Use [`Self::in_bounds_window`] before skipping sampler checks.
    #[inline(always)]
    pub fn all_in_bounds(&self) -> bool {
        match self {
            Self::Separable1D { all_in_bounds, .. } | Self::Exact2D { all_in_bounds, .. } => {
                *all_in_bounds
            }
            Self::Grid2D(grid) => grid.bilinear_in_bounds(),
        }
    }

    /// Inclusive source pixel coordinate bounds `(min_col, max_col, min_row, max_row)` covered
    /// by this plan's resampling footprint.
    ///
    /// Note: coordinates are inclusive and unclamped (may be negative or exceed the source raster
    /// dimensions before clamping). Prefer [`Self::src_pixel_window`] when a clamped half-open
    /// [`cogzilla_raster::PixelWindow`] is needed.
    #[inline(always)]
    pub fn src_pixel_bounds(&self) -> (i32, i32, i32, i32) {
        match self {
            Self::Separable1D {
                src_min_col,
                src_max_col,
                src_min_row,
                src_max_row,
                ..
            }
            | Self::Exact2D {
                src_min_col,
                src_max_col,
                src_min_row,
                src_max_row,
                ..
            } => (*src_min_col, *src_max_col, *src_min_row, *src_max_row),
            Self::Grid2D(grid) => grid.source_window(),
        }
    }

    /// Clamped half-open [`cogzilla_raster::PixelWindow`] (`[col_start..col_end) × [row_start..row_end)`)
    /// covering the intersection of [`Self::src_pixel_bounds`] with a source raster of dimensions
    /// `width × height`.
    ///
    /// Returns `None` when the footprint does not intersect `[0..width) × [0..height)` or either
    /// dimension is zero.
    #[inline]
    pub fn src_pixel_window(
        &self,
        width: u32,
        height: u32,
    ) -> Option<cogzilla_raster::PixelWindow> {
        if width == 0 || height == 0 {
            return None;
        }
        let (c0, c1, r0, r1) = self.src_pixel_bounds();
        if c1 < 0 || r1 < 0 || c0 > c1 || r0 > r1 {
            return None;
        }
        let col_start = u32::try_from(c0.max(0)).ok()?;
        let row_start = u32::try_from(r0.max(0)).ok()?;
        let col_end = u32::try_from(c1).ok()?.saturating_add(1).min(width);
        let row_end = u32::try_from(r1).ok()?.saturating_add(1).min(height);
        cogzilla_raster::PixelWindow::new(col_start..col_end, row_start..row_end)
    }

    /// Inclusive internal COG tile coordinate range `(tx_min..=tx_max, ty_min..=ty_max)`,
    /// or `None` when the tile dimensions, tile grid, or clamped pixel window are empty.
    #[inline(always)]
    pub fn src_tile_range(
        &self,
        tile_w: u32,
        tile_h: u32,
        tiles_across: u32,
        tiles_down: u32,
    ) -> Option<(u32, u32, u32, u32)> {
        if tile_w == 0 || tile_h == 0 || tiles_across == 0 || tiles_down == 0 {
            return None;
        }
        let (c0, c1, r0, r1) = self.src_pixel_bounds();
        if c1 < 0 || r1 < 0 || c0 > c1 || r0 > r1 {
            return None;
        }
        let tx0 = (c0.max(0) as u32) / tile_w;
        let tx1 = ((c1 as u32) / tile_w).min(tiles_across - 1);
        let ty0 = (r0.max(0) as u32) / tile_h;
        let ty1 = ((r1 as u32) / tile_h).min(tiles_down - 1);
        (tx0 <= tx1 && ty0 <= ty1).then_some((tx0, tx1, ty0, ty1))
    }
}

#[cfg(test)]
mod rpc_plan_tests;

#[cfg(test)]
mod xyz_tests;
