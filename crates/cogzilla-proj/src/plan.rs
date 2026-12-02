//! Precomputed tile coordinate plans (`CoordPlan`) mapping output XYZ/TMS pixels to source IFD space.

use cogzilla_raster::Affine2D;

use crate::crs::CrsModel;
use crate::mercator::{TileCoord, mercator_to_lonlat_deg, mercator_to_lonlat_rad, tile_bounds_3857};
use crate::rpc::{ElevationSampler, RpcModel};

/// Configuration for adaptive quadtree coordinate-grid filling ([`fill_cell`] / [`fill_adaptive_grid`]).
#[derive(Debug, Clone, Copy)]
pub struct AdaptiveGridConfig {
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
    /// Source raster width (`ifd_w as f32`).
    pub src_w: f32,
    /// Source raster height (`ifd_h as f32`).
    pub src_h: f32,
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
    let fw = cfg.src_w;
    let fh = cfg.src_h;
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
                if uu >= -1.0 && uu <= fw && vv >= -1.0 && vv <= fh {
                    if row_in_interior && px >= interior_x0 && px < interior_x1 {
                        bounds.any_in = true;
                    }
                    bounds.min_u = bounds.min_u.min(uu);
                    bounds.max_u = bounds.max_u.max(uu);
                    bounds.min_v = bounds.min_v.min(vv);
                    bounds.max_v = bounds.max_v.max(vv);
                }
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

        let cm = project_px(xm, ym);
        if cm.0.is_finite() && cm.1.is_finite() {
            let est_m = interp(tx, ty);
            let err_m = (cm.0 - est_m.0).abs().max((cm.1 - est_m.1).abs());

            // Fast empty-cell reject when all 5 sample points lie strictly outside on
            // the same side and curvature is bounded.
            let margin = 2.0 + err_m * 2.0;
            let all_left = c00.0 < -margin
                && c10.0 < -margin
                && c01.0 < -margin
                && c11.0 < -margin
                && cm.0 < -margin;
            let all_right = c00.0 > fw + margin
                && c10.0 > fw + margin
                && c01.0 > fw + margin
                && c11.0 > fw + margin
                && cm.0 > fw + margin;
            let all_above = c00.1 < -margin
                && c10.1 < -margin
                && c01.1 < -margin
                && c11.1 < -margin
                && cm.1 < -margin;
            let all_below = c00.1 > fh + margin
                && c10.1 > fh + margin
                && c01.1 > fh + margin
                && c11.1 > fh + margin
                && cm.1 > fh + margin;
            if (all_left || all_right || all_above || all_below) && err_m < 4.0 {
                return;
            }

            // Branch-cut / antimeridian jump guard: refuse to bilinearly fill across a
            // discontinuity spanning > 35% of the source raster across any pair of corners.
            let jump_ok = !cfg.jump_guard || {
                let u_min = c00.0.min(c10.0).min(c01.0).min(c11.0);
                let u_max = c00.0.max(c10.0).max(c01.0).max(c11.0);
                let v_min = c00.1.min(c10.1).min(c01.1).min(c11.1);
                let v_max = c00.1.max(c10.1).max(c01.1).max(c11.1);
                (u_max - u_min) <= 0.35 * fw.max(4.0) && (v_max - v_min) <= 0.35 * fh.max(4.0)
            };

            // Smooth-cell fast fill when center + 2 edge midpoints (+ sub-cell probes for DEMs) agree within 0.05 px
            if jump_ok && err_m <= 0.05 {
                let ct = project_px(xm, y0);
                let cl = project_px(x0, ym);
                let est_t = interp(tx, 0.0);
                let est_l = interp(0.0, ty);
                let err_t = (ct.0 - est_t.0).abs().max((ct.1 - est_t.1).abs());
                let err_l = (cl.0 - est_l.0).abs().max((cl.1 - est_l.1).abs());
                let sub_ok = if cfg.check_subcell && w >= 8 && h >= 8 {
                    let xq1 = x0 + w / 4;
                    let yq1 = y0 + h / 4;
                    let xq3 = x0 + (3 * w) / 4;
                    let yq3 = y0 + (3 * h) / 4;
                    let q1 = project_px(xq1, yq1);
                    let q3 = project_px(xq3, yq3);
                    let eq1 = interp((xq1 - x0) as f32 / w as f32, (yq1 - y0) as f32 / h as f32);
                    let eq3 = interp((xq3 - x0) as f32 / w as f32, (yq3 - y0) as f32 / h as f32);
                    q1.0.is_finite()
                        && q1.1.is_finite()
                        && q3.0.is_finite()
                        && q3.1.is_finite()
                        && (q1.0 - eq1.0).abs().max((q1.1 - eq1.1).abs()) <= 0.05
                        && (q3.0 - eq3.0).abs().max((q3.1 - eq3.1).abs()) <= 0.05
                } else {
                    true
                };
                if ct.0.is_finite()
                    && ct.1.is_finite()
                    && cl.0.is_finite()
                    && cl.1.is_finite()
                    && err_t <= 0.05
                    && err_l <= 0.05
                    && sub_ok
                {
                    let inv_w = 1.0f32 / (w as f32);
                    let inv_h = 1.0f32 / (h as f32);
                    // By convexity of bilinear interpolation, if all 4 corners lie inside
                    // `[-1, fw] x [-1, fh]`, every interior pixel does too: update bounds ONCE
                    // in O(1) and run a branchless auto-vectorizable inner fill loop.
                    let c_min_u = c00.0.min(c10.0).min(c01.0).min(c11.0);
                    let c_max_u = c00.0.max(c10.0).max(c01.0).max(c11.0);
                    let c_min_v = c00.1.min(c10.1).min(c01.1).min(c11.1);
                    let c_max_v = c00.1.max(c10.1).max(c01.1).max(c11.1);
                    let all_in_src =
                        c_min_u >= -1.0 && c_max_u <= fw && c_min_v >= -1.0 && c_max_v <= fh;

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
                                if uu >= -1.0 && uu <= fw && vv >= -1.0 && vv <= fh {
                                    let px = x0 + dx;
                                    if row_in_interior && px >= interior_x0 && px < interior_x1 {
                                        bounds.any_in = true;
                                    }
                                    bounds.min_u = bounds.min_u.min(uu);
                                    bounds.max_u = bounds.max_u.max(uu);
                                    bounds.min_v = bounds.min_v.min(vv);
                                    bounds.max_v = bounds.max_v.max(vv);
                                }
                            }
                        }
                    }
                    return;
                }
            }
        }
    } else if !c00.0.is_finite()
        && !c10.0.is_finite()
        && !c01.0.is_finite()
        && !c11.0.is_finite()
        && skip_all_nan_cell(x0, y0, x1, y1)
    {
        return;
    }

    // Subdivide into 4 non-overlapping quadrants
    let q00_10 = project_px(xm, y0);
    let q00_01 = project_px(x0, ym);
    let q00_11 = project_px(xm, ym);
    fill_cell(
        AdaptiveCell {
            x0,
            y0,
            x1: xm,
            y1: ym,
            c00,
            c10: q00_10,
            c01: q00_01,
            c11: q00_11,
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
        let q10_11 = project_px(x1, ym);
        fill_cell(
            AdaptiveCell {
                x0: xm + 1,
                y0,
                x1,
                y1: ym,
                c00: q10_00,
                c10,
                c01: q10_01,
                c11: q10_11,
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
        let q01_11 = project_px(xm, y1);
        fill_cell(
            AdaptiveCell {
                x0,
                y0: ym + 1,
                x1: xm,
                y1,
                c00: q01_00,
                c10: q01_10,
                c01,
                c11: q01_11,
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

/// Control grid dimension: `17x17` points = `16x16` bilinear cells across any tile.
pub const GRID_DIM: usize = 17;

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
            let d2u =
                (grid_u[row + gx + 1] - 2.0 * grid_u[row + gx] + grid_u[row + gx - 1]).abs();
            let d2v =
                (grid_v[row + gx + 1] - 2.0 * grid_v[row + gx] + grid_v[row + gx - 1]).abs();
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
/// `(u = col - 0.5, v = row - 0.5)` so `(0.0, 0.0)` samples 100% of source pixel `(0, 0)`.
#[allow(clippy::large_enum_variant)] // Grid2D keeps 17x17 f32 control grids stack-inline on the tile hot path
pub enum CoordPlan<const N: usize> {
    /// Separable 1D mapping (`EPSG:3857` and `EPSG:4326` with axis-aligned GeoTransform).
    /// Vertical weight and source row pointers are invariant across every output scanline!
    Separable1D {
        u: Box<[f32; N]>,
        v: Box<[f32; N]>,
        src_min_col: i32,
        src_max_col: i32,
        src_min_row: i32,
        src_max_row: i32,
        all_in_bounds: bool,
    },
    /// 17x17 exact closed-form control grid (z >= 9: UTM, Albers, LCC, Polar Stereo).
    Grid2D {
        grid_u: [f32; GRID_DIM * GRID_DIM],
        grid_v: [f32; GRID_DIM * GRID_DIM],
        src_min_col: i32,
        src_max_col: i32,
        src_min_row: i32,
        src_max_row: i32,
        all_in_bounds: bool,
    },
    /// Exact per-pixel closed-form coordinates for low-zoom (z <= 8) projected tiles where
    /// wide tile spans (~100s–1000s km) exceed linear grid curvature or cross projection boundaries.
    Exact2D {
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
        match self {
            Self::Separable1D {
                src_min_col,
                src_max_col,
                src_min_row,
                src_max_row,
                all_in_bounds,
                ..
            } => f
                .debug_struct("CoordPlan::Separable1D")
                .field("n", &N)
                .field("src_min_col", src_min_col)
                .field("src_max_col", src_max_col)
                .field("src_min_row", src_min_row)
                .field("src_max_row", src_max_row)
                .field("all_in_bounds", all_in_bounds)
                .finish_non_exhaustive(),
            Self::Grid2D {
                src_min_col,
                src_max_col,
                src_min_row,
                src_max_row,
                all_in_bounds,
                ..
            } => f
                .debug_struct("CoordPlan::Grid2D")
                .field("n", &N)
                .field("src_min_col", src_min_col)
                .field("src_max_col", src_max_col)
                .field("src_min_row", src_min_row)
                .field("src_max_row", src_max_row)
                .field("all_in_bounds", all_in_bounds)
                .finish_non_exhaustive(),
            Self::Exact2D {
                u,
                src_min_col,
                src_max_col,
                src_min_row,
                src_max_row,
                all_in_bounds,
                ..
            } => f
                .debug_struct("CoordPlan::Exact2D")
                .field("len", &u.len())
                .field("src_min_col", src_min_col)
                .field("src_max_col", src_max_col)
                .field("src_min_row", src_min_row)
                .field("src_max_row", src_max_row)
                .field("all_in_bounds", all_in_bounds)
                .finish_non_exhaustive(),
        }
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
        let (min_x, min_y, max_x, max_y) = tile_bounds_3857(tile);
        let step_x = (max_x - min_x) / (N as f64);
        let step_y = (max_y - min_y) / (N as f64);
        let mut u = vec![f32::NAN; N * N].into_boxed_slice();
        let mut v = vec![f32::NAN; N * N].into_boxed_slice();
        let mut min_u = f32::INFINITY;
        let mut max_u = f32::NEG_INFINITY;
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        let mut any_in = false;
        let fw = ifd_w as f32;
        let fh = ifd_h as f32;
        for py in 0..N {
            let my = max_y - (py as f64 + 0.5) * step_y;
            let row_off = py * N;
            for px in 0..N {
                let mx = min_x + (px as f64 + 0.5) * step_x;
                let (sx, sy) = crs.from_3857(mx, my);
                if sx.is_finite() && sy.is_finite() {
                    let (col, row) = crate::gcp::gcp_crs_to_pixel(poly, sx, sy);
                    let uu = (col - 0.5) as f32;
                    let vv = (row - 0.5) as f32;
                    u[row_off + px] = uu;
                    v[row_off + px] = vv;
                    if uu >= -1.0 && uu <= fw && vv >= -1.0 && vv <= fh {
                        any_in = true;
                        min_u = min_u.min(uu);
                        max_u = max_u.max(uu);
                        min_v = min_v.min(vv);
                        max_v = max_v.max(vv);
                    }
                }
            }
        }
        if !any_in {
            return None;
        }
        let src_min_col = (min_u.floor() as i32).max(0);
        let src_max_col = (max_u.floor() as i32).saturating_add(1).min(ifd_w as i32 - 1);
        let src_min_row = (min_v.floor() as i32).max(0);
        let src_max_row = (max_v.floor() as i32).saturating_add(1).min(ifd_h as i32 - 1);
        if src_min_col > src_max_col || src_min_row > src_max_row {
            return None;
        }
        Some(Self::Exact2D {
            u,
            v,
            src_min_col,
            src_max_col,
            src_min_row,
            src_max_row,
            all_in_bounds: false,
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
        let (min_x, min_y, max_x, max_y) = tile_bounds_3857(tile);
        let step_x = (max_x - min_x) / (N as f64);
        let step_y = (max_y - min_y) / (N as f64);

        let branch_lon0: Option<f64> = match crs.unshifted() {
            CrsModel::Sinusoidal(p) => Some(p.lon0),
            CrsModel::EqualEarth(p) => Some(p.lon0),
            CrsModel::Albers(p) => Some(p.lon0),
            CrsModel::LambertConformalConic(p) => Some(p.lon0),
            CrsModel::CylindricalEqualArea(p) => Some(p.lon0),
            CrsModel::Equirectangular(p) => Some(p.lon0),
            CrsModel::Mercator(p) => Some(p.lon0),
            CrsModel::Geostationary(p) => Some(p.lon0),
            _ => None,
        };
        let straddles_branch_cut = branch_lon0.is_some_and(|lon0| {
            let (lon_w, _) = mercator_to_lonlat_rad(min_x + 0.5 * step_x, max_y);
            let (lon_e, _) = mercator_to_lonlat_rad(max_x - 0.5 * step_x, max_y);
            let wrap = |d: f64| {
                (d + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI
            };
            wrap(lon_w - lon0) > 0.0 && wrap(lon_e - lon0) < 0.0
        });

        if crs_to_pixel.is_axis_aligned()
            && !straddles_branch_cut
            && matches!(
                crs,
                CrsModel::Epsg3857
                    | CrsModel::WorldMercator
                    | CrsModel::Geographic
                    | CrsModel::CylindricalEqualArea(_)
                    | CrsModel::Equirectangular(_)
                    | CrsModel::Mercator(_)
            )
        {
            let mut u = Box::new([0.0f32; N]);
            let mut v = Box::new([0.0f32; N]);

            let mut min_u = f32::INFINITY;
            let mut max_u = f32::NEG_INFINITY;
            let mut min_v = f32::INFINITY;
            let mut max_v = f32::NEG_INFINITY;

            match crs {
                CrsModel::Epsg3857 => {
                    for px in 0..N {
                        let mx = min_x + (px as f64 + 0.5) * step_x;
                        let uu = (crs_to_pixel.a * mx + crs_to_pixel.c - 0.5) as f32;
                        u[px] = uu;
                        min_u = min_u.min(uu);
                        max_u = max_u.max(uu);
                    }
                    for py in 0..N {
                        let my = max_y - (py as f64 + 0.5) * step_y;
                        let vv = (crs_to_pixel.e * my + crs_to_pixel.f - 0.5) as f32;
                        v[py] = vv;
                        min_v = min_v.min(vv);
                        max_v = max_v.max(vv);
                    }
                }
                CrsModel::WorldMercator => {
                    for px in 0..N {
                        let mx = min_x + (px as f64 + 0.5) * step_x;
                        let uu = (crs_to_pixel.a * mx + crs_to_pixel.c - 0.5) as f32;
                        u[px] = uu;
                        min_u = min_u.min(uu);
                        max_u = max_u.max(uu);
                    }
                    for py in 0..N {
                        let my = max_y - (py as f64 + 0.5) * step_y;
                        let (_, sy) = crs.from_3857(0.0, my);
                        let vv = (crs_to_pixel.e * sy + crs_to_pixel.f - 0.5) as f32;
                        v[py] = vv;
                        min_v = min_v.min(vv);
                        max_v = max_v.max(vv);
                    }
                }
                CrsModel::Geographic => {
                    let lon_domain = crs.lon_domain_from_crs_to_pixel(crs_to_pixel, ifd_w);
                    for px in 0..N {
                        let mx = min_x + (px as f64 + 0.5) * step_x;
                        let (lon, _) = mercator_to_lonlat_deg(mx, 0.0);
                        let lon = lon_domain.wrap_lon_into_domain(lon);
                        let uu = (crs_to_pixel.a * lon + crs_to_pixel.c - 0.5) as f32;
                        u[px] = uu;
                        min_u = min_u.min(uu);
                        max_u = max_u.max(uu);
                    }
                    for py in 0..N {
                        let my = max_y - (py as f64 + 0.5) * step_y;
                        let (_, lat) = mercator_to_lonlat_deg(0.0, my);
                        let vv = (crs_to_pixel.e * lat + crs_to_pixel.f - 0.5) as f32;
                        v[py] = vv;
                        min_v = min_v.min(vv);
                        max_v = max_v.max(vv);
                    }
                }
                CrsModel::CylindricalEqualArea(cea) => {
                    for px in 0..N {
                        let mx = min_x + (px as f64 + 0.5) * step_x;
                        let (lon, _) = mercator_to_lonlat_rad(mx, 0.0);
                        let sx = cea.forward_x(lon);
                        let uu = (crs_to_pixel.a * sx + crs_to_pixel.c - 0.5) as f32;
                        u[px] = uu;
                        min_u = min_u.min(uu);
                        max_u = max_u.max(uu);
                    }
                    for py in 0..N {
                        let my = max_y - (py as f64 + 0.5) * step_y;
                        let (_, lat) = mercator_to_lonlat_rad(0.0, my);
                        let sy = cea.forward_y(lat);
                        let vv = (crs_to_pixel.e * sy + crs_to_pixel.f - 0.5) as f32;
                        v[py] = vv;
                        min_v = min_v.min(vv);
                        max_v = max_v.max(vv);
                    }
                }
                CrsModel::Equirectangular(eqc) => {
                    for px in 0..N {
                        let mx = min_x + (px as f64 + 0.5) * step_x;
                        let (lon, _) = mercator_to_lonlat_rad(mx, 0.0);
                        let sx = eqc.forward_x(lon);
                        let uu = (crs_to_pixel.a * sx + crs_to_pixel.c - 0.5) as f32;
                        u[px] = uu;
                        min_u = min_u.min(uu);
                        max_u = max_u.max(uu);
                    }
                    for py in 0..N {
                        let my = max_y - (py as f64 + 0.5) * step_y;
                        let (_, lat) = mercator_to_lonlat_rad(0.0, my);
                        let sy = eqc.forward_y(lat);
                        let vv = (crs_to_pixel.e * sy + crs_to_pixel.f - 0.5) as f32;
                        v[py] = vv;
                        min_v = min_v.min(vv);
                        max_v = max_v.max(vv);
                    }
                }
                CrsModel::Mercator(merc) => {
                    for px in 0..N {
                        let mx = min_x + (px as f64 + 0.5) * step_x;
                        let (lon, _) = mercator_to_lonlat_rad(mx, 0.0);
                        let sx = merc.forward_x(lon);
                        let uu = (crs_to_pixel.a * sx + crs_to_pixel.c - 0.5) as f32;
                        u[px] = uu;
                        min_u = min_u.min(uu);
                        max_u = max_u.max(uu);
                    }
                    for py in 0..N {
                        let my = max_y - (py as f64 + 0.5) * step_y;
                        let (_, lat) = mercator_to_lonlat_rad(0.0, my);
                        let sy = merc.forward_y(lat);
                        let vv = (crs_to_pixel.e * sy + crs_to_pixel.f - 0.5) as f32;
                        v[py] = vv;
                        min_v = min_v.min(vv);
                        max_v = max_v.max(vv);
                    }
                }
                _ => unreachable!(),
            }

            // Exact bilinear pixel footprint `[floor(min), floor(max) + 1]`.
            // Use saturating arithmetic so extreme low-zoom coordinates on high-res COGs
            // (|u| > i32::MAX) never panic in debug or wrap to i32::MIN in release.
            let src_min_col = (min_u.floor() as i32).max(0);
            let src_max_col = (max_u.floor() as i32).saturating_add(1).min(ifd_w as i32 - 1);
            let src_min_row = (min_v.floor() as i32).max(0);
            let src_max_row = (max_v.floor() as i32).saturating_add(1).min(ifd_h as i32 - 1);

            if max_u < -0.5 || min_u > (ifd_w as f32 - 0.5) || max_v < -0.5 || min_v > (ifd_h as f32 - 0.5) {
                return None;
            }
            if src_min_col > src_max_col || src_min_row > src_max_row {
                return None;
            }

            let all_in_bounds = min_u >= 0.0
                && min_v >= 0.0
                && (max_u.floor() as i32).saturating_add(1) < ifd_w as i32
                && (max_v.floor() as i32).saturating_add(1) < ifd_h as i32;

            Some(Self::Separable1D {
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
            let near_singularity = match crs.unshifted() {
                CrsModel::Laea(p) if p.pole == 0 => {
                    let (lon_c, lat_c) =
                        mercator_to_lonlat_rad(0.5 * (min_x + max_x), 0.5 * (min_y + max_y));
                    let cos_dist = p.lat0.sin() * lat_c.sin()
                        + p.lat0.cos() * lat_c.cos() * (lon_c - p.lon0).cos();
                    1.0 + cos_dist < 0.02
                }
                CrsModel::ObliqueStereographic(p) => {
                    let (lon_c, lat_c) =
                        mercator_to_lonlat_rad(0.5 * (min_x + max_x), 0.5 * (min_y + max_y));
                    let cos_dist = p.sin_chi0 * lat_c.sin()
                        + p.cos_chi0 * lat_c.cos() * (lon_c - p.lon0).cos();
                    1.0 + cos_dist < 0.05
                }
                CrsModel::SwissObliqueMercator(p) => {
                    let (lon_c, lat_c) =
                        mercator_to_lonlat_rad(0.5 * (min_x + max_x), 0.5 * (min_y + max_y));
                    let sin_br = p.cos_b0 * lat_c.sin()
                        - p.sin_b0 * lat_c.cos() * (lon_c - p.lon0).cos();
                    sin_br.abs() > 0.98
                }
                CrsModel::Geostationary(p) => {
                    let (lon_c, lat_c) =
                        mercator_to_lonlat_rad(0.5 * (min_x + max_x), 0.5 * (min_y + max_y));
                    let cos_psi = lat_c.cos() * (lon_c - p.lon0).cos();
                    cos_psi < (p.a / p.big_h) + 0.08
                }
                _ => false,
            };
            let lon_domain = crs.lon_domain_from_crs_to_pixel(crs_to_pixel, ifd_w);
            // Error-bounded `Grid2D` promotion: try the compact 17x17 bilinear control grid
            // starting at `z >= 2` (not only `z > 8`), verifying `<= 0.05 px` midpoint accuracy
            // for `z <= 8` (after `grid2d_has_seam_or_curvature`) so low-zoom smooth tiles avoid
            // 512 KiB–2 MiB `Exact2D` allocations and GPU uploads while curved tiles fall back cleanly.
            let try_grid_2d = tile.z >= 2
                && ((tile.x as u64) + 1 < (1u64 << tile.z.min(30)))
                && !straddles_branch_cut
                && !near_singularity;
            if try_grid_2d {
                let eval_knot = |px_f: f64, py_f: f64| -> (f32, f32) {
                    let mx = min_x + (px_f + 0.5) * step_x;
                    let my = max_y - (py_f + 0.5) * step_y;
                    let (sx, sy) = crs.from_3857(mx, my);
                    let sx = lon_domain.wrap_lon_into_domain(sx);
                    if sx.is_finite() && sy.is_finite() {
                        let (col, row) = crs_to_pixel.forward(sx, sy);
                        ((col - 0.5) as f32, (row - 0.5) as f32)
                    } else {
                        (f32::NAN, f32::NAN)
                    }
                };

                // Fast 5-point linearity pre-check for low-zoom tiles (`z <= 8`): bilinear error
                // scales as O(h^2), so subdividing by 16 reduces error by ~256x. If the tile
                // center deviates from the 4-corner bilinear average by > 16 source px (or any
                // corner/center is non-finite), reject after 5 projections instead of 289.
                let mut all_finite = true;
                if tile.z <= 8 {
                    let nf = N as f64;
                    let (u00, v00) = eval_knot(0.0, 0.0);
                    let (u10, v10) = eval_knot(nf, 0.0);
                    let (u01, v01) = eval_knot(0.0, nf);
                    let (u11, v11) = eval_knot(nf, nf);
                    let (uc, vc) = eval_knot(0.5 * nf, 0.5 * nf);
                    let avg_u = 0.25 * (u00 + u10 + u01 + u11);
                    let avg_v = 0.25 * (v00 + v10 + v01 + v11);
                    if !avg_u.is_finite()
                        || !avg_v.is_finite()
                        || !uc.is_finite()
                        || !vc.is_finite()
                        || (uc - avg_u).abs() > 16.0
                        || (vc - avg_v).abs() > 16.0
                    {
                        all_finite = false;
                    }
                }

                let mut grid_u = [0.0f32; GRID_DIM * GRID_DIM];
                let mut grid_v = [0.0f32; GRID_DIM * GRID_DIM];

                let cell_px = (N as f64) / ((GRID_DIM - 1) as f64);
                if all_finite {
                    for gy in 0..GRID_DIM {
                        let py_f = (gy as f64) * cell_px;
                        for gx in 0..GRID_DIM {
                            let px_f = (gx as f64) * cell_px;
                            let (uu, vv) = eval_knot(px_f, py_f);
                            grid_u[gy * GRID_DIM + gx] = uu;
                            grid_v[gy * GRID_DIM + gx] = vv;
                            if !uu.is_finite() || !vv.is_finite() {
                                all_finite = false;
                            }
                        }
                    }
                }
                if all_finite
                    && grid2d_has_seam_or_curvature(&grid_u, &grid_v, ifd_w as f32, ifd_h as f32)
                {
                    all_finite = false;
                }
                if all_finite && matches!(crs.unshifted(), CrsModel::RotatedPole(_)) {
                    // Reject Grid2D if adjacent control knots jump across the rotated ±180° antimeridian.
                    let max_step_px = (180.0 * crs_to_pixel.a.hypot(crs_to_pixel.b)).max(1.0) as f32;
                    'rot_check: for gy in 0..GRID_DIM {
                        for gx in 0..GRID_DIM {
                            let u0 = grid_u[gy * GRID_DIM + gx];
                            if gx + 1 < GRID_DIM
                                && (grid_u[gy * GRID_DIM + gx + 1] - u0).abs() > max_step_px
                            {
                                all_finite = false;
                                break 'rot_check;
                            }
                            if gy + 1 < GRID_DIM
                                && (grid_u[(gy + 1) * GRID_DIM + gx] - u0).abs() > max_step_px
                            {
                                all_finite = false;
                                break 'rot_check;
                            }
                        }
                    }
                }

                // For low-zoom tiles (`z <= 8`), verify that bilinear interpolation across EVERY
                // in-bounds 16x16 cell stays within `0.05` source pixels. Seam/branch-cut jumps
                // across all 4 corners are already rejected by `grid2d_has_seam_or_curvature` above.
                if all_finite && tile.z <= 8 {
                    let fw = ifd_w as f32;
                    let fh = ifd_h as f32;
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
                            if cu_max < -4.0 || cu_min > fw + 4.0 || cv_max < -4.0 || cv_min > fh + 4.0
                            {
                                continue;
                            }
                            let check_pt = |fx: f64, fy: f64, bi_u: f32, bi_v: f32| -> bool {
                                let mx = min_x + ((gx_i as f64 + fx) * cell_px + 0.5) * step_x;
                                let my = max_y - ((gy_i as f64 + fy) * cell_px + 0.5) * step_y;
                                let (sx, sy) = crs.from_3857(mx, my);
                                let sx = lon_domain.wrap_lon_into_domain(sx);
                                if !sx.is_finite() || !sy.is_finite() {
                                    return false;
                                }
                                let (col, row) = crs_to_pixel.forward(sx, sy);
                                let ex_u = (col - 0.5) as f32;
                                let ex_v = (row - 0.5) as f32;
                                ex_u.is_finite()
                                    && ex_v.is_finite()
                                    && (ex_u - bi_u).abs() <= 0.045
                                    && (ex_v - bi_v).abs() <= 0.045
                            };
                            // Check center AND top/left edge midpoints (plus outer right/bottom
                            // borders) so saddle curvature (where d2u/dx2 and d2u/dy2 cancel at
                            // the center) is always caught on every edge.
                            if !check_pt(
                                0.5,
                                0.5,
                                0.25 * (u00 + u10 + u01 + u11),
                                0.25 * (v00 + v10 + v01 + v11),
                            ) || !check_pt(0.5, 0.0, 0.5 * (u00 + u10), 0.5 * (v00 + v10))
                                || !check_pt(0.0, 0.5, 0.5 * (u00 + u01), 0.5 * (v00 + v01))
                                || (gx_i == GRID_DIM - 2
                                    && !check_pt(1.0, 0.5, 0.5 * (u10 + u11), 0.5 * (v10 + v11)))
                                || (gy_i == GRID_DIM - 2
                                    && !check_pt(0.5, 1.0, 0.5 * (u01 + u11), 0.5 * (v01 + v11)))
                            {
                                all_finite = false;
                                break 'low_z_check;
                            }
                        }
                    }
                }

                if all_finite {
                    return Self::finish_grid_2d(grid_u, grid_v, ifd_w, ifd_h);
                }
            }

            // Low-zoom projected tile (z=0..8) or z>=9 tile straddling a projection boundary:
            // adaptive error-bounded quadtree subdivision.
            let project_px = |px: usize, py: usize| -> (f32, f32) {
                let mx = min_x + (px as f64 + 0.5) * step_x;
                let my = max_y - (py as f64 + 0.5) * step_y;
                let (sx, sy) = crs.from_3857(mx, my);
                let sx = lon_domain.wrap_lon_into_domain(sx);
                if !sx.is_finite() || !sy.is_finite() {
                    return (f32::NAN, f32::NAN);
                }
                let (col, row) = crs_to_pixel.forward(sx, sy);
                ((col - 0.5) as f32, (row - 0.5) as f32)
            };
            let geos_limb_guard = match crs.unshifted() {
                CrsModel::Geostationary(p) => Some((p.lon0, (p.b / p.big_h) - 0.02)),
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
                let wrap = |d: f64| {
                    (d + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU)
                        - std::f64::consts::PI
                };
                let dl_l = wrap(lon_l - lon0);
                let dl_r = wrap(lon_r - lon0);
                let min_abs_dlon = if dl_l <= 0.0 && dl_r >= 0.0 {
                    0.0
                } else {
                    dl_l.abs().min(dl_r.abs())
                };
                abs_lat_min.cos() * min_abs_dlon.cos() < min_cos
            };
            Self::build_adaptive_exact_2d(ifd_w, ifd_h, false, project_px, cell_outside_geos)
        }
    }

    /// Build a coordinate plan for an RPC00B sensor model with either constant ellipsoidal height
    /// (`dem == None`) or live DEM-sampled elevations (`dem == Some(...)`).
    ///
    /// Uses the `17×17` `Grid2D` fast path (`< 5 µs`) whenever bilinear cell residual is `<= 0.05 px`,
    /// and automatically subdivides to adaptive `Exact2D` over low-zoom tiles or steep DEM relief.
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
        let (min_x, min_y, max_x, max_y) = tile_bounds_3857(tile);
        let step_x = (max_x - min_x) / (N as f64);
        let step_y = (max_y - min_y) / (N as f64);

        let eval_px_uv = |px_f: f64, py_f: f64| -> (f32, f32) {
            let mx = min_x + (px_f + 0.5) * step_x;
            let my = max_y - (py_f + 0.5) * step_y;
            let (lon, lat) = mercator_to_lonlat_deg(mx, my);
            let h = match dem {
                Some(sampler) => sampler.sample_lonlat(lon, lat).unwrap_or(rpc_height),
                None => rpc_height,
            };
            let (u, v) = rpc.forward_to_ifd_uv(lon, lat, h, scale_x, scale_y);
            (u as f32, v as f32)
        };

        let try_grid_2d =
            tile.z > 8 && ((tile.x as u64) + 1 < (1u64 << tile.z.min(30)));
        if try_grid_2d {
            let mut grid_u = [0.0f32; GRID_DIM * GRID_DIM];
            let mut grid_v = [0.0f32; GRID_DIM * GRID_DIM];
            let mut all_finite = true;
            let cell_px = (N as f64) / ((GRID_DIM - 1) as f64);
            for gy in 0..GRID_DIM {
                let py_f = (gy as f64) * cell_px;
                for gx in 0..GRID_DIM {
                    let px_f = (gx as f64) * cell_px;
                    let (uu, vv) = eval_px_uv(px_f, py_f);
                    grid_u[gy * GRID_DIM + gx] = uu;
                    grid_v[gy * GRID_DIM + gx] = vv;
                    if !uu.is_finite() || !vv.is_finite() {
                        all_finite = false;
                    }
                }
            }

            if all_finite {
                let fw = ifd_w as f32;
                let fh = ifd_h as f32;
                let mut accurate = !grid2d_has_seam_or_curvature(&grid_u, &grid_v, fw, fh);
                let cell_within_tol = |gx_i: usize, gy_i: usize, fx: f64, fy: f64| -> bool {
                    let i00 = gy_i * GRID_DIM + gx_i;
                    let u00 = grid_u[i00];
                    let u10 = grid_u[i00 + 1];
                    let u01 = grid_u[i00 + GRID_DIM];
                    let u11 = grid_u[i00 + GRID_DIM + 1];
                    let v00 = grid_v[i00];
                    let v10 = grid_v[i00 + 1];
                    let v01 = grid_v[i00 + GRID_DIM];
                    let v11 = grid_v[i00 + GRID_DIM + 1];
                    let fxf = fx as f32;
                    let fyf = fy as f32;
                    let bi_u = (u00 + (u10 - u00) * fxf) * (1.0 - fyf)
                        + (u01 + (u11 - u01) * fxf) * fyf;
                    let bi_v = (v00 + (v10 - v00) * fxf) * (1.0 - fyf)
                        + (v01 + (v11 - v01) * fxf) * fyf;
                    let (ex_u, ex_v) =
                        eval_px_uv((gx_i as f64 + fx) * cell_px, (gy_i as f64 + fy) * cell_px);
                    ex_u.is_finite()
                        && ex_v.is_finite()
                        && (ex_u - bi_u).abs() <= 0.05
                        && (ex_v - bi_v).abs() <= 0.05
                };

                if dem.is_some() {
                    let check_subcell = dem.is_some_and(|d| d.may_have_subcell_relief());
                    'cells: for gy_i in 0..(GRID_DIM - 1) {
                        for gx_i in 0..(GRID_DIM - 1) {
                            let i00 = gy_i * GRID_DIM + gx_i;
                            let cu_min = grid_u[i00]
                                .min(grid_u[i00 + 1])
                                .min(grid_u[i00 + GRID_DIM])
                                .min(grid_u[i00 + GRID_DIM + 1]);
                            let cu_max = grid_u[i00]
                                .max(grid_u[i00 + 1])
                                .max(grid_u[i00 + GRID_DIM])
                                .max(grid_u[i00 + GRID_DIM + 1]);
                            let cv_min = grid_v[i00]
                                .min(grid_v[i00 + 1])
                                .min(grid_v[i00 + GRID_DIM])
                                .min(grid_v[i00 + GRID_DIM + 1]);
                            let cv_max = grid_v[i00]
                                .max(grid_v[i00 + 1])
                                .max(grid_v[i00 + GRID_DIM])
                                .max(grid_v[i00 + GRID_DIM + 1]);
                            if cu_max < -4.0 || cu_min > fw + 4.0 || cv_max < -4.0 || cv_min > fh + 4.0
                            {
                                continue;
                            }
                            if !cell_within_tol(gx_i, gy_i, 0.5, 0.5)
                                || (check_subcell
                                    && (!cell_within_tol(gx_i, gy_i, 0.25, 0.75)
                                        || !cell_within_tol(gx_i, gy_i, 0.75, 0.25)))
                            {
                                accurate = false;
                                break 'cells;
                            }
                        }
                    }
                } else {
                    for (gx_i, gy_i) in [(3usize, 3usize), (11, 3), (3, 11), (11, 11), (8, 8)] {
                        if !cell_within_tol(gx_i, gy_i, 0.5, 0.5) {
                            accurate = false;
                            break;
                        }
                    }
                }

                if accurate {
                    return Self::finish_grid_2d(grid_u, grid_v, ifd_w, ifd_h);
                }
            }
        }

        let check_subcell = dem.is_some();
        Self::build_adaptive_exact_2d(
            ifd_w,
            ifd_h,
            check_subcell,
            |px, py| eval_px_uv(px as f64, py as f64),
            |_, _, _, _| false,
        )
    }

    fn finish_grid_2d(
        grid_u: [f32; GRID_DIM * GRID_DIM],
        grid_v: [f32; GRID_DIM * GRID_DIM],
        ifd_w: u32,
        ifd_h: u32,
    ) -> Option<Self> {
        let cell_px = (N as f64) / ((GRID_DIM - 1) as f64);
        let mut min_u = f32::INFINITY;
        let mut max_u = f32::NEG_INFINITY;
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        let last = GRID_DIM - 1;
        let t_edge = ((cell_px - 1.0) / cell_px) as f32;
        let mut track = |uu: f32, vv: f32| {
            min_u = min_u.min(uu);
            max_u = max_u.max(uu);
            min_v = min_v.min(vv);
            max_v = max_v.max(vv);
        };
        for gy in 0..last {
            for gx in 0..last {
                track(grid_u[gy * GRID_DIM + gx], grid_v[gy * GRID_DIM + gx]);
            }
            let i0 = gy * GRID_DIM + (last - 1);
            let i1 = gy * GRID_DIM + last;
            track(
                grid_u[i0] + t_edge * (grid_u[i1] - grid_u[i0]),
                grid_v[i0] + t_edge * (grid_v[i1] - grid_v[i0]),
            );
        }
        for gx in 0..last {
            let i0 = (last - 1) * GRID_DIM + gx;
            let i1 = last * GRID_DIM + gx;
            track(
                grid_u[i0] + t_edge * (grid_u[i1] - grid_u[i0]),
                grid_v[i0] + t_edge * (grid_v[i1] - grid_v[i0]),
            );
        }
        let c00 = (last - 1) * GRID_DIM + (last - 1);
        let c10 = (last - 1) * GRID_DIM + last;
        let c01 = last * GRID_DIM + (last - 1);
        let c11 = last * GRID_DIM + last;
        let u_top = grid_u[c00] + t_edge * (grid_u[c10] - grid_u[c00]);
        let u_bot = grid_u[c01] + t_edge * (grid_u[c11] - grid_u[c01]);
        let v_top = grid_v[c00] + t_edge * (grid_v[c10] - grid_v[c00]);
        let v_bot = grid_v[c01] + t_edge * (grid_v[c11] - grid_v[c01]);
        track(
            u_top + t_edge * (u_bot - u_top),
            v_top + t_edge * (v_bot - v_top),
        );

        if !min_u.is_finite()
            || max_u < -0.5
            || min_u > (ifd_w as f32 - 0.5)
            || max_v < -0.5
            || min_v > (ifd_h as f32 - 0.5)
        {
            return None;
        }

        // Per-cell convex-hull check: on curved low-zoom footprints, the global knot AABB can
        // overlap the raster even when zero 16x16 cells intersect `[-0.5..w-0.5] x [-0.5..h-0.5]`.
        // Reject empty curved tiles and tighten source bounds to overlapping cells only.
        let max_u_bound = ifd_w as f32 - 0.5;
        let max_v_bound = ifd_h as f32 - 0.5;
        let mut hit_min_u = f32::INFINITY;
        let mut hit_max_u = f32::NEG_INFINITY;
        let mut hit_min_v = f32::INFINITY;
        let mut hit_max_v = f32::NEG_INFINITY;
        let mut any_cell_overlaps = false;
        for gy in 0..last {
            for gx in 0..last {
                let i00 = gy * GRID_DIM + gx;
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
                if cu_max >= -0.5 && cu_min <= max_u_bound && cv_max >= -0.5 && cv_min <= max_v_bound
                {
                    any_cell_overlaps = true;
                    hit_min_u = hit_min_u.min(cu_min);
                    hit_max_u = hit_max_u.max(cu_max);
                    hit_min_v = hit_min_v.min(cv_min);
                    hit_max_v = hit_max_v.max(cv_max);
                }
            }
        }
        if !any_cell_overlaps {
            return None;
        }
        let (min_u, max_u, min_v, max_v) = (hit_min_u, hit_max_u, hit_min_v, hit_max_v);

        let src_min_col = (min_u.floor() as i32).max(0);
        let src_max_col = (max_u.floor() as i32).saturating_add(1).min(ifd_w as i32 - 1);
        let src_min_row = (min_v.floor() as i32).max(0);
        let src_max_row = (max_v.floor() as i32).saturating_add(1).min(ifd_h as i32 - 1);

        if src_min_col > src_max_col || src_min_row > src_max_row {
            return None;
        }

        let all_in_bounds = min_u >= 0.0
            && min_v >= 0.0
            && (max_u.floor() as i32).saturating_add(1) < ifd_w as i32
            && (max_v.floor() as i32).saturating_add(1) < ifd_h as i32;

        Some(Self::Grid2D {
            grid_u,
            grid_v,
            src_min_col,
            src_max_col,
            src_min_row,
            src_max_row,
            all_in_bounds,
        })
    }

    fn build_adaptive_exact_2d<
        F: Fn(usize, usize) -> (f32, f32),
        G: Fn(usize, usize, usize, usize) -> bool,
    >(
        ifd_w: u32,
        ifd_h: u32,
        check_subcell: bool,
        project_px: F,
        cell_outside_geos: G,
    ) -> Option<Self> {
        let mut u = vec![f32::NAN; N * N].into_boxed_slice();
        let mut v = vec![f32::NAN; N * N].into_boxed_slice();
        let cfg = AdaptiveGridConfig {
            grid_w: N,
            grid_h: N,
            halo: 0,
            out_w: N,
            out_h: N,
            src_w: ifd_w as f32,
            src_h: ifd_h as f32,
            check_subcell,
            jump_guard: true,
        };
        let bounds = fill_adaptive_grid(&cfg, project_px, cell_outside_geos, &mut u, &mut v);
        if !bounds.any_in {
            return None;
        }
        let src_min_col = (bounds.min_u.floor() as i32).max(0);
        let src_max_col = (bounds.max_u.floor() as i32)
            .saturating_add(1)
            .min(ifd_w as i32 - 1);
        let src_min_row = (bounds.min_v.floor() as i32).max(0);
        let src_max_row = (bounds.max_v.floor() as i32)
            .saturating_add(1)
            .min(ifd_h as i32 - 1);
        if src_min_col > src_max_col || src_min_row > src_max_row {
            return None;
        }

        Some(Self::Exact2D {
            u,
            v,
            src_min_col,
            src_max_col,
            src_min_row,
            src_max_row,
            all_in_bounds: false,
        })
    }

    /// True iff EVERY output pixel's bilinear footprint lies strictly inside `[0..ifd_w, 0..ifd_h]`.
    #[inline(always)]
    pub fn all_in_bounds(&self) -> bool {
        match self {
            Self::Separable1D { all_in_bounds, .. }
            | Self::Grid2D { all_in_bounds, .. }
            | Self::Exact2D { all_in_bounds, .. } => *all_in_bounds,
        }
    }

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
            | Self::Grid2D {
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
        }
    }

    /// Inclusive internal COG tile coordinate range `(tx_min..=tx_max, ty_min..=ty_max)`.
    #[inline(always)]
    pub fn src_tile_range(
        &self,
        tile_w: u32,
        tile_h: u32,
        tiles_across: u32,
        tiles_down: u32,
    ) -> (u32, u32, u32, u32) {
        let (c0, c1, r0, r1) = self.src_pixel_bounds();
        let tx0 = (c0.max(0) as u32) / tile_w;
        let tx1 = ((c1.max(0) as u32) / tile_w).min(tiles_across.saturating_sub(1));
        let ty0 = (r0.max(0) as u32) / tile_h;
        let ty1 = ((r1.max(0) as u32) / tile_h).min(tiles_down.saturating_sub(1));
        (tx0, tx1, ty0, ty1)
    }
}

#[cfg(test)]
mod rpc_plan_tests {
    use super::*;
    use cogzilla_raster::RpcCoeffs;

    fn make_off_nadir_rpc() -> RpcModel {
        let mut ln = [0.0; 20];
        let mut ld = [0.0; 20];
        let mut sn = [0.0; 20];
        let mut sd = [0.0; 20];
        ln[2] = -1.0;
        ln[3] = 0.03;
        ln[7] = 0.004;
        ld[0] = 1.0;
        sn[1] = 1.0;
        sn[3] = 0.20; // strong off-nadir parallax: 100 m relief across 500 m scale = 0.04 * 2048 = 82 px
        sn[8] = -0.005;
        sd[0] = 1.0;
        let coeffs = RpcCoeffs {
            err_bias: 0.0,
            err_rand: 0.0,
            line_off: 2048.0,
            samp_off: 2048.0,
            lat_off: 37.75,
            long_off: -122.25,
            height_off: 0.0,
            line_scale: 2048.0,
            samp_scale: 2048.0,
            lat_scale: 0.04,
            long_scale: 0.04,
            height_scale: 500.0,
            line_num_coeff: ln,
            line_den_coeff: ld,
            samp_num_coeff: sn,
            samp_den_coeff: sd,
            pixel_is_area: false,
        };
        RpcModel::new(coeffs).unwrap()
    }

    struct RidgeDem;
    impl ElevationSampler for RidgeDem {
        fn sample_lonlat(&self, lon_deg: f64, _lat_deg: f64) -> Option<f64> {
            // Sharp 400 m ridge centred at -122.25 with ~100 m half-width (inside a z14 cell)
            let dx = (lon_deg - (-122.25)) / 0.0005;
            Some(400.0 * (-dx * dx).exp())
        }
        fn may_have_subcell_relief(&self) -> bool {
            true
        }
    }

    #[test]
    fn constant_height_rpc_uses_grid2d_and_steep_dem_subdivides_to_exact2d() {
        let rpc = make_off_nadir_rpc();
        // Tile at z=14 covering (-122.25, 37.75)
        let n = 1u32 << 14;
        let tx = (((-122.25 + 180.0) / 360.0) * (n as f64)).floor() as u32;
        let lat_r = 37.75_f64.to_radians();
        let ty = (((1.0 - (lat_r.tan() + 1.0 / lat_r.cos()).ln() / std::f64::consts::PI) / 2.0)
            * (n as f64))
            .floor() as u32;
        let tile = TileCoord { z: 14, x: tx, y: ty };

        let const_plan = CoordPlan::<256>::build_rpc(
            &rpc,
            None,
            RpcPlanSpec {
                rpc_height: 100.0,
                scale_x: 1.0,
                scale_y: 1.0,
                ifd_w: 4096,
                ifd_h: 4096,
            },
            tile,
        )
        .expect("constant height tile intersects");
        assert!(
            matches!(const_plan, CoordPlan::Grid2D { .. }),
            "constant-height z14 RPC tile must use 17x17 Grid2D fast path"
        );

        let dem = RidgeDem;
        let dem_plan = CoordPlan::<256>::build_rpc(
            &rpc,
            Some(&dem),
            RpcPlanSpec {
                rpc_height: 0.0,
                scale_x: 1.0,
                scale_y: 1.0,
                ifd_w: 4096,
                ifd_h: 4096,
            },
            tile,
        )
        .expect("DEM tile intersects");
        let CoordPlan::Exact2D { ref u, ref v, .. } = dem_plan else {
            panic!("steep ridge DEM must subdivide to Exact2D instead of aliasing on 17x17 Grid2D");
        };

        // Verify every pixel against exact RPC + DEM elevation (< 0.05 px)
        let (min_x, min_y, max_x, max_y) = tile_bounds_3857(tile);
        let step_x = (max_x - min_x) / 256.0;
        let step_y = (max_y - min_y) / 256.0;
        let mut max_err = 0.0f64;
        for py in 0..256 {
            let my = max_y - (py as f64 + 0.5) * step_y;
            for px in 0..256 {
                let mx = min_x + (px as f64 + 0.5) * step_x;
                let (lon, lat) = mercator_to_lonlat_deg(mx, my);
                let h = dem.sample_lonlat(lon, lat).unwrap();
                let (eu, ev) = rpc.forward_to_ifd_uv(lon, lat, h, 1.0, 1.0);
                let idx = py * 256 + px;
                max_err = max_err
                    .max((u[idx] as f64 - eu).abs())
                    .max((v[idx] as f64 - ev).abs());
            }
        }
        assert!(max_err < 0.05, "steep DEM Exact2D max_err={max_err}");
    }

    #[test]
    fn global_geographic_half_cell_antimeridian_clamps_without_seam() {
        // Global 0.25° GFS grid: cell centers -180.0 .. 179.75 -> outer bounds [-180.125, 179.875]
        let pixel_to_crs = Affine2D {
            a: 0.25,
            b: 0.0,
            c: -180.125,
            d: 0.0,
            e: -0.25,
            f: 90.125,
        };
        let crs_to_pixel = pixel_to_crs.invert().unwrap();
        // Rightmost z=4 tile touching 180° (lon in [157.5°, 180.0°])
        let tile = TileCoord { z: 4, x: 15, y: 6 };
        let plan = CoordPlan::<256>::build(&CrsModel::Geographic, &crs_to_pixel, None, 1440, 721, tile)
            .expect("antimeridian tile intersects global GFS grid");
        let CoordPlan::Separable1D { ref u, src_min_col, src_max_col, .. } = plan else {
            panic!("expected Separable1D for global Geographic grid");
        };
        // Every pixel including lon in (179.875°, 180.0°] must stay inside valid sample bounds
        assert!(
            u[255] <= 1439.5,
            "rightmost pixel at ~179.96° must clamp into [-0.5, 1439.5], got {}",
            u[255]
        );
        // Must NOT wrap src_min_col back to 0 (which would fetch every chunk around the globe)
        assert!(src_min_col > 1300 && src_max_col == 1439, "bounds={src_min_col}..={src_max_col}");
    }

    #[test]
    fn fill_adaptive_grid_jump_guard_subdivides_branch_cut() {
        // Synthetic antimeridian wrap on a 16x16 cell over a 100x100 source raster:
        // left half maps near u=95, right half wraps to u=5, and the exact midpoint (xm=7)
        // happens to return u=50 so err_m would be small without jump_guard.
        let project = |px: usize, py: usize| -> (f32, f32) {
            let u = if px < 7 {
                95.0
            } else if px == 7 {
                50.0
            } else {
                5.0
            };
            (u, py as f32)
        };
        let cfg = AdaptiveGridConfig {
            grid_w: 16,
            grid_h: 16,
            halo: 0,
            out_w: 16,
            out_h: 16,
            src_w: 100.0,
            src_h: 100.0,
            check_subcell: false,
            jump_guard: true,
        };
        let mut u = vec![f32::NAN; 16 * 16];
        let mut v = vec![f32::NAN; 16 * 16];
        let bounds = fill_adaptive_grid(&cfg, project, |_, _, _, _| false, &mut u, &mut v);
        assert!(bounds.any_in);
        // Every pixel must match the true step function rather than being smeared linearly.
        for py in 0..16 {
            for px in 0..16 {
                let (eu, ev) = project(px, py);
                let idx = py * 16 + px;
                assert!(
                    (u[idx] - eu).abs() < 1e-3 && (v[idx] - ev).abs() < 1e-3,
                    "pixel ({px},{py}) smeared across branch cut: got ({}, {}), expected ({eu}, {ev})",
                    u[idx],
                    v[idx]
                );
            }
        }
    }

    #[test]
    fn fill_adaptive_grid_halo_excludes_border_from_any_in() {
        // 8x8 interior + 2px halo => 12x12 grid. Only px == 0 (halo) lands inside [0..100].
        let cfg = AdaptiveGridConfig {
            grid_w: 12,
            grid_h: 12,
            halo: 2,
            out_w: 8,
            out_h: 8,
            src_w: 100.0,
            src_h: 100.0,
            check_subcell: false,
            jump_guard: true,
        };
        let mut u = vec![f32::NAN; 12 * 12];
        let mut v = vec![f32::NAN; 12 * 12];
        let bounds = fill_adaptive_grid(
            &cfg,
            |px, py| (5.0 - (px as f32) * 4.0, py as f32),
            |_, _, _, _| false,
            &mut u,
            &mut v,
        );
        // px=0 -> u=5 (in halo), px=1 -> u=1 (in halo), px>=2 (interior) -> u <= -3 (out of bounds)
        assert!(!bounds.any_in, "halo-only intersection must not set any_in");
        assert!((bounds.min_u - 1.0).abs() < 1e-3 && (bounds.max_u - 5.0).abs() < 1e-3);
    }

    #[test]
    fn fill_adaptive_grid_check_subcell_catches_quarter_point_bump() {
        // Bump localized around (px=4, py=4) = (1/4, 1/4) of a 16x16 cell; corners, center,
        // and edge midpoints are exact linear (px, py) so only check_subcell detects it.
        let project = |px: usize, py: usize| -> (f32, f32) {
            let bump = if px == 3 && py == 3 { 2.0 } else { 0.0 };
            (px as f32 + bump, py as f32)
        };
        let cfg = AdaptiveGridConfig {
            grid_w: 16,
            grid_h: 16,
            halo: 0,
            out_w: 16,
            out_h: 16,
            src_w: 100.0,
            src_h: 100.0,
            check_subcell: true,
            jump_guard: true,
        };
        let mut u = vec![f32::NAN; 16 * 16];
        let mut v = vec![f32::NAN; 16 * 16];
        fill_adaptive_grid(&cfg, project, |_, _, _, _| false, &mut u, &mut v);
        assert!(
            (u[3 * 16 + 3] - 5.0).abs() < 1e-3,
            "check_subcell must detect quarter-point bump at (3,3), got {}",
            u[3 * 16 + 3]
        );
    }

    #[test]
    fn fill_adaptive_grid_skips_all_nan_cell() {
        let calls = std::cell::Cell::new(0usize);
        let cfg = AdaptiveGridConfig {
            grid_w: 16,
            grid_h: 16,
            halo: 0,
            out_w: 16,
            out_h: 16,
            src_w: 100.0,
            src_h: 100.0,
            check_subcell: false,
            jump_guard: true,
        };
        let mut u = vec![f32::NAN; 16 * 16];
        let mut v = vec![f32::NAN; 16 * 16];
        let bounds = fill_adaptive_grid(
            &cfg,
            |_px, _py| {
                calls.set(calls.get() + 1);
                (f32::NAN, f32::NAN)
            },
            |_, _, _, _| true,
            &mut u,
            &mut v,
        );
        assert!(!bounds.any_in);
        // Only the 4 top-level corners should be evaluated before skip_all_nan_cell returns.
        assert_eq!(calls.get(), 4);
    }

    #[test]
    fn coord_plan_debug_formats_concisely() {
        let plan: CoordPlan<4> = CoordPlan::Separable1D {
            u: Box::new([0.0, 1.0, 2.0, 3.0]),
            v: Box::new([0.0, 1.0, 2.0, 3.0]),
            src_min_col: 0,
            src_max_col: 3,
            src_min_row: 0,
            src_max_row: 3,
            all_in_bounds: true,
        };
        let dbg = format!("{plan:?}");
        assert!(dbg.contains("CoordPlan::Separable1D"));
        assert!(dbg.contains("all_in_bounds: true"));
    }

    #[test]
    fn grid2d_has_seam_or_curvature_detects_antimeridian_and_pole_curvature() {
        let mut grid_u = [0.0f32; GRID_DIM * GRID_DIM];
        let mut grid_v = [0.0f32; GRID_DIM * GRID_DIM];
        for gy in 0..GRID_DIM {
            for gx in 0..GRID_DIM {
                grid_u[gy * GRID_DIM + gx] = (gx as f32) * 2.0;
                grid_v[gy * GRID_DIM + gx] = (gy as f32) * 2.0;
            }
        }
        assert!(
            !grid2d_has_seam_or_curvature(&grid_u, &grid_v, 1440.0, 1440.0),
            "smooth affine grid must pass"
        );

        // Antimeridian wrap on rightmost column (gx = 16), mimicking UPSArcticWGS84Quad/5/15/14.
        let mut right_seam_u = grid_u;
        for gy in 0..GRID_DIM {
            right_seam_u[gy * GRID_DIM + (GRID_DIM - 1)] = 1439.5;
        }
        assert!(
            grid2d_has_seam_or_curvature(&right_seam_u, &grid_v, 1440.0, 1440.0),
            "right-edge antimeridian jump must be detected"
        );

        // Antimeridian wrap in center column (gx = 8), mimicking EPSG:3995 bbox centered on x=0.
        let mut center_seam_u = grid_u;
        for gy in 0..GRID_DIM {
            for gx in 8..GRID_DIM {
                center_seam_u[gy * GRID_DIM + gx] = 1430.0 - ((gx - 8) as f32) * 2.0;
            }
        }
        assert!(
            grid2d_has_seam_or_curvature(&center_seam_u, &grid_v, 1440.0, 1440.0),
            "interior antimeridian jump must be detected"
        );

        // Local curvature (> 0.05 px midpoint error => |d2| > 0.4) in corner cell (0,0) only.
        let mut curved_u = grid_u;
        curved_u[0] += 1.0;
        assert!(
            grid2d_has_seam_or_curvature(&curved_u, &grid_v, 1440.0, 1440.0),
            "corner curvature > 0.05 px must be detected"
        );

        // Non-finite knot must also be rejected.
        let mut nan_u = grid_u;
        nan_u[GRID_DIM * GRID_DIM - 1] = f32::NAN;
        assert!(
            grid2d_has_seam_or_curvature(&nan_u, &grid_v, 1440.0, 1440.0),
            "non-finite knot must be rejected"
        );
    }

    #[test]
    fn fill_adaptive_grid_jump_guard_catches_single_corner_wrap() {
        // Only the bottom-right corner wraps across the antimeridian (from u=5 to u=95).
        let project = |px: usize, py: usize| -> (f32, f32) {
            let u = if px >= 12 && py >= 12 { 95.0 } else { 5.0 };
            (u, py as f32)
        };
        let cfg = AdaptiveGridConfig {
            grid_w: 16,
            grid_h: 16,
            halo: 0,
            out_w: 16,
            out_h: 16,
            src_w: 100.0,
            src_h: 100.0,
            check_subcell: false,
            jump_guard: true,
        };
        let mut u = vec![f32::NAN; 16 * 16];
        let mut v = vec![f32::NAN; 16 * 16];
        fill_adaptive_grid(&cfg, project, |_, _, _, _| false, &mut u, &mut v);
        for py in 0..16 {
            for px in 0..16 {
                let (eu, ev) = project(px, py);
                let idx = py * 16 + px;
                assert!(
                    (u[idx] - eu).abs() < 1e-3 && (v[idx] - ev).abs() < 1e-3,
                    "pixel ({px},{py}) smeared: got ({}, {}), expected ({eu}, {ev})",
                    u[idx],
                    v[idx]
                );
            }
        }
    }

    struct NodataDem;
    impl ElevationSampler for NodataDem {
        fn sample_lonlat(&self, _lon_deg: f64, _lat_deg: f64) -> Option<f64> {
            None
        }
    }

    #[test]
    fn build_rpc_low_zoom_off_tile_dem_fallback_and_overview_scale() {
        let rpc = make_off_nadir_rpc();

        // Tile completely outside RPC footprint (opposite hemisphere) returns None
        let far_tile = TileCoord { z: 14, x: 12000, y: 8000 };
        assert!(
            CoordPlan::<256>::build_rpc(
                &rpc,
                None,
                RpcPlanSpec {
                    rpc_height: 0.0,
                    scale_x: 1.0,
                    scale_y: 1.0,
                    ifd_w: 4096,
                    ifd_h: 4096,
                },
                far_tile,
            )
            .is_none()
        );

        // Low zoom (z <= 8) bypasses Grid2D and builds Exact2D
        let n8 = 1u32 << 8;
        let tx8 = (((-122.25 + 180.0) / 360.0) * (n8 as f64)).floor() as u32;
        let lat_r = 37.75_f64.to_radians();
        let ty8 = (((1.0 - (lat_r.tan() + 1.0 / lat_r.cos()).ln() / std::f64::consts::PI) / 2.0)
            * (n8 as f64))
            .floor() as u32;
        let low_z_tile = TileCoord { z: 8, x: tx8, y: ty8 };
        let low_plan = CoordPlan::<64>::build_rpc(
            &rpc,
            None,
            RpcPlanSpec {
                rpc_height: 50.0,
                scale_x: 2.0,
                scale_y: 2.0,
                ifd_w: 2048,
                ifd_h: 2048,
            },
            low_z_tile,
        )
        .expect("z=8 tile covers RPC scene");
        assert!(matches!(low_plan, CoordPlan::Exact2D { .. }));
        let (c0, c1, r0, r1) = low_plan.src_pixel_bounds();
        assert!(c0 >= 0 && c0 <= c1 && c1 < 2048);
        assert!(r0 >= 0 && r0 <= r1 && r1 < 2048);
        let (tx0, tx1, ty0, ty1) = low_plan.src_tile_range(256, 256, 8, 8);
        assert!(tx0 <= tx1 && tx1 < 8 && ty0 <= ty1 && ty1 < 8);

        // Nodata DEM falls back to RpcPlanSpec::rpc_height identically to dem = None
        let n14 = 1u32 << 14;
        let tx14 = (((-122.25 + 180.0) / 360.0) * (n14 as f64)).floor() as u32;
        let ty14 = (((1.0 - (lat_r.tan() + 1.0 / lat_r.cos()).ln() / std::f64::consts::PI) / 2.0)
            * (n14 as f64))
            .floor() as u32;
        let tile14 = TileCoord { z: 14, x: tx14, y: ty14 };
        let spec_ov = RpcPlanSpec {
            rpc_height: 125.0,
            scale_x: 2.0,
            scale_y: 2.0,
            ifd_w: 2048,
            ifd_h: 2048,
        };
        let plan_none = CoordPlan::<256>::build_rpc(&rpc, None, spec_ov, tile14).unwrap();
        let nodata = NodataDem;
        let plan_nodata = CoordPlan::<256>::build_rpc(&rpc, Some(&nodata), spec_ov, tile14).unwrap();
        assert_eq!(plan_none.src_pixel_bounds(), plan_nodata.src_pixel_bounds());
        assert_eq!(plan_none.all_in_bounds(), plan_nodata.all_in_bounds());

        // Verify Grid2D knots match exact forward_to_ifd_uv at overview scale (2.0, 2.0)
        let CoordPlan::Grid2D { ref grid_u, ref grid_v, .. } = plan_none else {
            panic!("expected Grid2D for z=14 constant-height overview RPC");
        };
        let (min_x, min_y, max_x, max_y) = tile_bounds_3857(tile14);
        let step_x = (max_x - min_x) / 256.0;
        let step_y = (max_y - min_y) / 256.0;
        let (lon_c, lat_c) = mercator_to_lonlat_deg(
            min_x + (128.0 + 0.5) * step_x,
            max_y - (128.0 + 0.5) * step_y,
        );
        let (eu, ev) = rpc.forward_to_ifd_uv(lon_c, lat_c, 125.0, 2.0, 2.0);
        let mid_idx = 8 * GRID_DIM + 8;
        assert!((grid_u[mid_idx] as f64 - eu).abs() < 1e-3);
        assert!((grid_v[mid_idx] as f64 - ev).abs() < 1e-3);
    }

    #[test]
    fn coord_plan_debug_variants_and_zero_size_adaptive_grid() {
        let grid_plan: CoordPlan<4> = CoordPlan::Grid2D {
            grid_u: [0.0; GRID_DIM * GRID_DIM],
            grid_v: [0.0; GRID_DIM * GRID_DIM],
            src_min_col: 0,
            src_max_col: 3,
            src_min_row: 0,
            src_max_row: 3,
            all_in_bounds: false,
        };
        let exact_plan: CoordPlan<4> = CoordPlan::Exact2D {
            u: vec![0.0; 16].into_boxed_slice(),
            v: vec![0.0; 16].into_boxed_slice(),
            src_min_col: 1,
            src_max_col: 2,
            src_min_row: 1,
            src_max_row: 2,
            all_in_bounds: false,
        };
        assert!(format!("{grid_plan:?}").contains("CoordPlan::Grid2D"));
        assert!(format!("{exact_plan:?}").contains("CoordPlan::Exact2D"));
        assert!(!grid_plan.all_in_bounds());
        assert_eq!(exact_plan.src_pixel_bounds(), (1, 2, 1, 2));

        // Zero-sized adaptive grid returns empty default bounds without panicking
        let cfg = AdaptiveGridConfig {
            grid_w: 0,
            grid_h: 0,
            halo: 0,
            out_w: 0,
            out_h: 0,
            src_w: 10.0,
            src_h: 10.0,
            check_subcell: false,
            jump_guard: true,
        };
        let bounds = fill_adaptive_grid(&cfg, |_, _| (0.0, 0.0), |_, _, _, _| false, &mut [], &mut []);
        assert!(!bounds.any_in);
    }
}

