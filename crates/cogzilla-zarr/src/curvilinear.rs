//! 2-D curvilinear `(lon(y, x), lat(y, x))` grid indexing and inversion (#783).
//!
//! Uses a coarse `16×16`-cell patch AABB BVH paired with a Jacobian-guarded damped
//! Newton-Raphson / Levenberg-Marquardt bilinear quad solver:
//! - Local corner longitude unwrapping via `cogzilla_proj::unwrap_lon_near` and 3-D unit-sphere
//!   BVH AABBs for geographic grids eliminate `±180°` and `0..360°` whole-Earth bounding boxes.
//! - High-latitude / wide-span cells (`|lat| > 80°` or `lon_span > 90°`) evaluate and invert in
//!   3-D unit-sphere tangent coordinates, guaranteeing zero polar singularity and exact
//!   round-trip consistency with `pixel_to_crs`.
//! - `NaN` / fill-value swath margins exclude only affected quads so valid neighbor quads in the
//!   same `16×16` patch remain queryable.
//! - Multi-hit / bowtie overlaps evaluate all intersecting leaf candidates deterministically.

use cogzilla_proj::{CrsModel, geodesic_inverse, normalize_geographic_lon, unwrap_lon_near};

use crate::ZarrError;

const PATCH_DIM: usize = 16;
const MAX_NEWTON_ITERS: usize = 16;

/// A 2-D curvilinear grid `(xs[row * w + col], ys[row * w + col])` representing cell centers.
#[derive(Debug, Clone)]
pub struct CurvilinearGrid2D {
    pub width: u32,
    pub height: u32,
    pub xs: Vec<f64>,
    pub ys: Vec<f64>,
    pub is_geographic: bool,
    /// `1` when all 4 corners of quad `(ix, iy)` (`ix < width - 1`, `iy < height - 1`) are valid.
    valid_quads: Vec<u8>,
    patches: Vec<PatchLeaf>,
    bvh: Vec<BvhNode>,
    pub bounds: [f64; 4],
    pub wgs84_bounds_cached: [f64; 4],
    pub lon_0_360: bool,
    pub crosses_antimeridian: bool,
    pub median_step: f64,
}

#[derive(Debug, Clone)]
struct PatchLeaf {
    px0: u32,
    py0: u32,
    px1: u32,
    py1: u32,
    ref_lon: f64,
    use_tangent: bool,
    /// `[min_x, min_y, max_x, max_y]` in local unwrapped coords (padded for boundary half-cell).
    aabb_2d: [f64; 4],
    /// `[min_sx, min_sy, min_sz, max_sx, max_sy, max_sz]` on unit sphere (when `is_geographic`).
    aabb_3d: [f64; 6],
    centroid_3d: [f64; 3],
    centroid_2d: [f64; 2],
}

#[derive(Debug, Clone)]
enum BvhKind {
    Leaf(u32),
    Internal { left: u32, right: u32 },
}

#[derive(Debug, Clone)]
struct BvhNode {
    aabb_2d: [f64; 4],
    aabb_3d: [f64; 6],
    kind: BvhKind,
}

impl CurvilinearGrid2D {
    /// Construct a 2-D curvilinear grid from row-major cell-center arrays `xs` (`lon`/`x`) and
    /// `ys` (`lat`/`y`) of length `width * height`.
    pub fn new(
        x_dim: &str,
        y_dim: &str,
        width: u32,
        height: u32,
        mut xs: Vec<f64>,
        mut ys: Vec<f64>,
        is_geographic: bool,
    ) -> Result<Self, ZarrError> {
        if width < 2 || height < 2 {
            return Err(ZarrError::IrregularGrid {
                dim: x_dim.to_string(),
                index: 0,
                detail: format!("2D curvilinear grid requires at least 2x2 cells, got {width}x{height}"),
            });
        }
        let expected = (width as usize) * (height as usize);
        if xs.len() != expected {
            return Err(ZarrError::IrregularGrid {
                dim: x_dim.to_string(),
                index: 0,
                detail: format!("2D X coordinate length {} != {width}*{height}", xs.len()),
            });
        }
        if ys.len() != expected {
            return Err(ZarrError::IrregularGrid {
                dim: y_dim.to_string(),
                index: 0,
                detail: format!("2D Y coordinate length {} != {width}*{height}", ys.len()),
            });
        }

        // Normalize out-of-domain geographic latitudes or non-finite pairs to NaN together.
        for i in 0..expected {
            let x = xs[i];
            let y = ys[i];
            let valid = x.is_finite()
                && y.is_finite()
                && (!is_geographic || y.abs() <= 90.0 + 1e-6);
            if !valid {
                xs[i] = f64::NAN;
                ys[i] = f64::NAN;
            }
        }

        let w = width as usize;
        let h = height as usize;
        let qw = w - 1;
        let qh = h - 1;
        let mut valid_quads = vec![0u8; qw * qh];
        let mut any_valid_quad = false;
        let mut step_samples = Vec::new();
        let mut min_raw_lon = f64::INFINITY;
        let mut max_raw_lon = f64::NEG_INFINITY;

        for iy in 0..qh {
            for ix in 0..qw {
                let i00 = iy * w + ix;
                let i10 = i00 + 1;
                let i01 = i00 + w;
                let i11 = i01 + 1;
                if xs[i00].is_finite()
                    && ys[i00].is_finite()
                    && xs[i10].is_finite()
                    && ys[i10].is_finite()
                    && xs[i01].is_finite()
                    && ys[i01].is_finite()
                    && xs[i11].is_finite()
                    && ys[i11].is_finite()
                {
                    valid_quads[iy * qw + ix] = 1;
                    any_valid_quad = true;
                    min_raw_lon = min_raw_lon.min(xs[i00]).min(xs[i10]).min(xs[i01]).min(xs[i11]);
                    max_raw_lon = max_raw_lon.max(xs[i00]).max(xs[i10]).max(xs[i01]).max(xs[i11]);
                    if step_samples.len() < 256 && (iy + ix) % ((qw + qh) / 32).max(1) == 0 {
                        let dx = if is_geographic {
                            unwrap_lon_near(xs[i10], xs[i00]) - xs[i00]
                        } else {
                            xs[i10] - xs[i00]
                        };
                        let dy = ys[i10] - ys[i00];
                        let s1 = dx.hypot(dy);
                        let dx2 = if is_geographic {
                            unwrap_lon_near(xs[i01], xs[i00]) - xs[i00]
                        } else {
                            xs[i01] - xs[i00]
                        };
                        let dy2 = ys[i01] - ys[i00];
                        let s2 = dx2.hypot(dy2);
                        let s = s1.min(s2);
                        if s.is_finite() && s > 0.0 {
                            step_samples.push(s);
                        }
                    }
                }
            }
        }

        if !any_valid_quad {
            return Err(ZarrError::IrregularGrid {
                dim: y_dim.to_string(),
                index: 0,
                detail: "all 2D curvilinear coordinate cells are NaN or invalid".into(),
            });
        }

        step_samples.sort_by(f64::total_cmp);
        let median_step = step_samples
            .get(step_samples.len() / 2)
            .copied()
            .unwrap_or(1e-3)
            .max(1e-9);

        let lon_0_360 = is_geographic && min_raw_lon >= -1e-6 && max_raw_lon > 180.0;

        // Build coarse 16x16 patches over valid finite quads.
        let mut patches = Vec::new();
        let mut py0 = 0usize;
        while py0 < qh {
            let py1 = (py0 + PATCH_DIM).min(qh);
            let mut px0 = 0usize;
            while px0 < qw {
                let px1 = (px0 + PATCH_DIM).min(qw);
                if let Some(leaf) = build_patch_leaf(
                    w,
                    qw,
                    &xs,
                    &ys,
                    &valid_quads,
                    is_geographic,
                    px0,
                    py0,
                    px1,
                    py1,
                ) {
                    patches.push(leaf);
                }
                px0 += PATCH_DIM;
            }
            py0 += PATCH_DIM;
        }

        let mut leaf_indices: Vec<usize> = (0..patches.len()).collect();
        let mut bvh = Vec::with_capacity(patches.len() * 2);
        build_bvh_recursive(&patches, &mut leaf_indices, is_geographic, &mut bvh);

        // Compute outer bounds with 0.5-cell extrapolation around valid boundary centers.
        let (bounds, crosses_antimeridian) =
            compute_outer_bounds(w, h, qw, qh, &xs, &ys, &valid_quads, is_geographic, lon_0_360);

        Ok(Self {
            width,
            height,
            xs,
            ys,
            is_geographic,
            valid_quads,
            patches,
            bvh,
            bounds,
            wgs84_bounds_cached: bounds,
            lon_0_360,
            crosses_antimeridian,
            median_step,
        })
    }

    #[inline]
    fn quad_is_valid(&self, ix: isize, iy: isize) -> bool {
        if ix < 0 || iy < 0 {
            return false;
        }
        let ix = ix as usize;
        let iy = iy as usize;
        let qw = (self.width - 1) as usize;
        let qh = (self.height - 1) as usize;
        if ix >= qw || iy >= qh {
            return false;
        }
        self.valid_quads[iy * qw + ix] != 0
    }

    /// Evaluate forward bilinear coordinate `(x, y)` at fractional pixel `(col, row)` where
    /// `(0.5, 0.5)` is the center of pixel `(0, 0)`.
    pub fn pixel_to_crs(&self, col: f64, row: f64) -> (f64, f64) {
        if !col.is_finite() || !row.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        let w = self.width as usize;
        let h = self.height as usize;
        let qw = w - 1;
        let qh = h - 1;
        let u = col - 0.5;
        let v = row - 0.5;
        let ix0 = (u.floor() as isize).clamp(0, (qw - 1) as isize) as usize;
        let iy0 = (v.floor() as isize).clamp(0, (qh - 1) as isize) as usize;

        // If primary quad has a NaN corner (e.g. querying exact center of a swath-edge pixel),
        // fall back to an adjacent valid quad that shares that vertex.
        let (ix, iy) = if self.valid_quads[iy0 * qw + ix0] != 0 {
            (ix0, iy0)
        } else if let Some(adj) = self.find_nearest_valid_quad(ix0, iy0, u, v) {
            adj
        } else {
            // Single isolated corner vertex check
            let cx = (u.round() as isize).clamp(0, (w - 1) as isize) as usize;
            let cy = (v.round() as isize).clamp(0, (h - 1) as isize) as usize;
            if (u - cx as f64).abs() <= 0.55 && (v - cy as f64).abs() <= 0.55 {
                let idx = cy * w + cx;
                return (self.xs[idx], self.ys[idx]);
            }
            return (f64::NAN, f64::NAN);
        };

        let s = u - (ix as f64);
        let t = v - (iy as f64);
        let (p00, p10, p01, p11) = self.quad_corners(ix, iy);
        eval_quad_forward(p00, p10, p01, p11, s, t, self.is_geographic)
    }

    fn find_nearest_valid_quad(&self, ix0: usize, iy0: usize, u: f64, v: f64) -> Option<(usize, usize)> {
        let mut best: Option<(f64, usize, usize)> = None;
        for dy in -1isize..=1 {
            for dx in -1isize..=1 {
                let nx = ix0 as isize + dx;
                let ny = iy0 as isize + dy;
                if self.quad_is_valid(nx, ny) {
                    let s = u - (nx as f64);
                    let t = v - (ny as f64);
                    if (-0.6..=1.6).contains(&s) && (-0.6..=1.6).contains(&t) {
                        let dist = (s - s.clamp(0.0, 1.0)).hypot(t - t.clamp(0.0, 1.0));
                        if best.is_none_or(|b| dist < b.0) {
                            best = Some((dist, nx as usize, ny as usize));
                        }
                    }
                }
            }
        }
        best.map(|(_, x, y)| (x, y))
    }

    #[inline]
    fn quad_corners(&self, ix: usize, iy: usize) -> ((f64, f64), (f64, f64), (f64, f64), (f64, f64)) {
        let w = self.width as usize;
        let i00 = iy * w + ix;
        let i10 = i00 + 1;
        let i01 = i00 + w;
        let i11 = i01 + 1;
        (
            (self.xs[i00], self.ys[i00]),
            (self.xs[i10], self.ys[i10]),
            (self.xs[i01], self.ys[i01]),
            (self.xs[i11], self.ys[i11]),
        )
    }

    /// Invert native CRS `(sx, sy)` -> fractional pixel `(col, row)` via BVH traversal +
    /// Jacobian-guarded Levenberg-Marquardt / Newton-Raphson bilinear quad inversion.
    pub fn crs_to_pixel(&self, sx: f64, sy: f64) -> Option<(f64, f64)> {
        if !sx.is_finite() || !sy.is_finite() || self.bvh.is_empty() {
            return None;
        }
        if self.is_geographic && sy.abs() > 90.0 + 1.0 {
            return None;
        }
        let q_sph = if self.is_geographic {
            lonlat_to_unit(sx, sy)
        } else {
            [0.0; 3]
        };

        let mut stack = [0u32; 64];
        let mut sp = 0usize;
        stack[sp] = (self.bvh.len() - 1) as u32;
        sp += 1;

        let mut best: Option<QuadHit> = None;

        while sp > 0 {
            sp -= 1;
            let node = &self.bvh[stack[sp] as usize];
            if self.is_geographic {
                if !point_in_aabb3(&q_sph, &node.aabb_3d) {
                    continue;
                }
            } else if !point_in_aabb2(sx, sy, &node.aabb_2d) {
                continue;
            }
            match node.kind {
                BvhKind::Internal { left, right } => {
                    if sp + 2 <= stack.len() {
                        stack[sp] = left;
                        stack[sp + 1] = right;
                        sp += 2;
                    }
                }
                BvhKind::Leaf(leaf_idx) => {
                    let leaf = &self.patches[leaf_idx as usize];
                    if self.is_geographic && !leaf.use_tangent {
                        let qx = unwrap_lon_near(sx, leaf.ref_lon);
                        if !point_in_aabb2(qx, sy, &leaf.aabb_2d) {
                            continue;
                        }
                    }
                    self.search_patch_leaf(leaf, sx, sy, &q_sph, &mut best);
                }
            }
        }

        best.map(|h| (h.ix as f64 + 0.5 + h.s, h.iy as f64 + 0.5 + h.t))
    }

    fn search_patch_leaf(
        &self,
        leaf: &PatchLeaf,
        sx: f64,
        sy: f64,
        q_sph: &[f64; 3],
        best: &mut Option<QuadHit>,
    ) {
        let qw = (self.width - 1) as usize;
        let q_basis = if leaf.use_tangent {
            Some(tangent_basis_at_point(q_sph))
        } else {
            None
        };

        for iy in leaf.py0 as usize..leaf.py1 as usize {
            for ix in leaf.px0 as usize..leaf.px1 as usize {
                if self.valid_quads[iy * qw + ix] == 0 {
                    continue;
                }
                let (p00, p10, p01, p11) = self.quad_corners(ix, iy);
                let boundary_left = !self.quad_is_valid(ix as isize - 1, iy as isize);
                let boundary_right = !self.quad_is_valid(ix as isize + 1, iy as isize);
                let boundary_top = !self.quad_is_valid(ix as isize, iy as isize - 1);
                let boundary_bottom = !self.quad_is_valid(ix as isize, iy as isize + 1);
                let is_boundary = boundary_left || boundary_right || boundary_top || boundary_bottom;

                let (c00, c10, c01, c11, qx, qy) = if let Some((e1, e2)) = q_basis {
                    let u00 = lonlat_to_unit(p00.0, p00.1);
                    let u10 = lonlat_to_unit(p10.0, p10.1);
                    let u01 = lonlat_to_unit(p01.0, p01.1);
                    let u11 = lonlat_to_unit(p11.0, p11.1);
                    // Reject back-hemisphere quads
                    let avg_dot = dot3(&u00, q_sph)
                        + dot3(&u10, q_sph)
                        + dot3(&u01, q_sph)
                        + dot3(&u11, q_sph);
                    if avg_dot <= 0.0 {
                        continue;
                    }
                    // Quick 3D sphere AABB check on quad
                    let pad3 = if is_boundary { 0.65 } else { 0.15 };
                    let (mut mn3, mut mx3) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
                    for u in [&u00, &u10, &u01, &u11] {
                        for k in 0..3 {
                            mn3[k] = mn3[k].min(u[k]);
                            mx3[k] = mx3[k].max(u[k]);
                        }
                    }
                    let span3 = (mx3[0] - mn3[0])
                        .max(mx3[1] - mn3[1])
                        .max(mx3[2] - mn3[2])
                        .max(1e-6);
                    let m3 = span3 * pad3 + 1e-4;
                    if q_sph[0] < mn3[0] - m3
                        || q_sph[0] > mx3[0] + m3
                        || q_sph[1] < mn3[1] - m3
                        || q_sph[1] > mx3[1] + m3
                        || q_sph[2] < mn3[2] - m3
                        || q_sph[2] > mx3[2] + m3
                    {
                        continue;
                    }
                    let proj = |u: [f64; 3]| (dot3(&u, &e1), dot3(&u, &e2));
                    (proj(u00), proj(u10), proj(u01), proj(u11), 0.0, 0.0)
                } else {
                    let (x00, y00) = p00;
                    let (x10, y10) = if self.is_geographic {
                        (unwrap_lon_near(p10.0, x00), p10.1)
                    } else {
                        p10
                    };
                    let (x01, y01) = if self.is_geographic {
                        (unwrap_lon_near(p01.0, x00), p01.1)
                    } else {
                        p01
                    };
                    let (x11, y11) = if self.is_geographic {
                        (unwrap_lon_near(p11.0, x00), p11.1)
                    } else {
                        p11
                    };
                    let qx = if self.is_geographic {
                        unwrap_lon_near(sx, x00)
                    } else {
                        sx
                    };
                    let qy = sy;

                    // Quick quad AABB check
                    let q_min_x = x00.min(x10).min(x01).min(x11);
                    let q_max_x = x00.max(x10).max(x01).max(x11);
                    let q_min_y = y00.min(y10).min(y01).min(y11);
                    let q_max_y = y00.max(y10).max(y01).max(y11);
                    let pad_frac = if is_boundary { 1.15 } else { 0.15 };
                    let mx = (q_max_x - q_min_x).max(1e-9) * pad_frac;
                    let my = (q_max_y - q_min_y).max(1e-9) * pad_frac;
                    if qx < q_min_x - mx || qx > q_max_x + mx || qy < q_min_y - my || qy > q_max_y + my {
                        continue;
                    }
                    ((x00, y00), (x10, y10), (x01, y01), (x11, y11), qx, qy)
                };

                let Some((s, t, res_sq, scale)) = solve_bilinear_quad(c00, c10, c01, c11, qx, qy)
                else {
                    continue;
                };

                // Strict post-check residual verification: < 1e-4 px equivalent in CRS space
                let tol_sq = (1e-4_f64 * 1e-4_f64) * scale;
                if res_sq > tol_sq {
                    continue;
                }

                // Enforce [0, 1]^2 for interior quads, and outer boundary extrapolation only on
                // genuinely boundary sides.
                let eps = 1e-4;
                let s_min = if boundary_left { -1.05 } else { -eps };
                let s_max = if boundary_right { 2.05 } else { 1.0 + eps };
                let t_min = if boundary_top { -1.05 } else { -eps };
                let t_max = if boundary_bottom { 2.05 } else { 1.0 + eps };
                if s < s_min || s > s_max || t < t_min || t > t_max {
                    continue;
                }

                let in_unit = s >= -eps && s <= 1.0 + eps && t >= -eps && t <= 1.0 + eps;
                let out_dist = (s - s.clamp(0.0, 1.0)).hypot(t - t.clamp(0.0, 1.0));
                let hit = QuadHit {
                    ix: ix as u32,
                    iy: iy as u32,
                    s,
                    t,
                    in_unit,
                    out_dist,
                    res_sq,
                };
                if best.as_ref().is_none_or(|b| hit.is_better_than(b)) {
                    *best = Some(hit);
                }
            }
        }
    }

    /// True iff any BVH patch AABB intersects the CRS bbox `[min_x, min_y, max_x, max_y]`.
    pub fn intersects_crs_bbox(&self, min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> bool {
        self.covering_pixel_bounds_for_crs_bbox(min_x, min_y, max_x, max_y)
            .is_some()
    }

    /// Return conservative covering pixel bounds `[x0, y0, x1, y1]` for a CRS bbox by traversing
    /// the BVH over `16×16` patches.
    pub fn covering_pixel_bounds_for_crs_bbox(
        &self,
        min_x: f64,
        min_y: f64,
        max_x: f64,
        max_y: f64,
    ) -> Option<[u32; 4]> {
        if self.bvh.is_empty()
            || !(min_x.is_finite() && min_y.is_finite() && max_x.is_finite() && max_y.is_finite())
        {
            return None;
        }
        let bbox_3d = if self.is_geographic {
            sphere_aabb_for_lonlat_bbox(min_x, min_y, max_x, max_y)
        } else {
            [0.0; 6]
        };

        let mut stack = [0u32; 64];
        let mut sp = 0usize;
        stack[sp] = (self.bvh.len() - 1) as u32;
        sp += 1;

        let mut x0 = u32::MAX;
        let mut y0 = u32::MAX;
        let mut x1 = 0u32;
        let mut y1 = 0u32;
        let mut any = false;

        while sp > 0 {
            sp -= 1;
            let node = &self.bvh[stack[sp] as usize];
            if self.is_geographic {
                if !aabb3_intersects(&bbox_3d, &node.aabb_3d) {
                    continue;
                }
            } else if !aabb2_intersects(min_x, min_y, max_x, max_y, &node.aabb_2d) {
                continue;
            }
            match node.kind {
                BvhKind::Internal { left, right } => {
                    if sp + 2 <= stack.len() {
                        stack[sp] = left;
                        stack[sp + 1] = right;
                        sp += 2;
                    }
                }
                BvhKind::Leaf(leaf_idx) => {
                    let leaf = &self.patches[leaf_idx as usize];
                    if self.is_geographic && !leaf.use_tangent {
                        // Unwrap bbox center longitude near leaf.ref_lon
                        let box_lon_c = 0.5 * (min_x + max_x);
                        let half_w = 0.5 * (max_x - min_x);
                        let u_c = unwrap_lon_near(box_lon_c, leaf.ref_lon);
                        if !aabb2_intersects(
                            u_c - half_w,
                            min_y,
                            u_c + half_w,
                            max_y,
                            &leaf.aabb_2d,
                        ) {
                            continue;
                        }
                    }
                    any = true;
                    x0 = x0.min(leaf.px0);
                    y0 = y0.min(leaf.py0);
                    x1 = x1.max((leaf.px1 + 1).min(self.width));
                    y1 = y1.max((leaf.py1 + 1).min(self.height));
                }
            }
        }

        any.then_some([x0, y0, x1, y1])
    }

    /// Outer WGS84 bounding box `[min_lon, min_lat, max_lon, max_lat]`.
    pub fn wgs84_bounds(&self, crs: &CrsModel) -> [f64; 4] {
        if crs.is_wgs84_degrees() {
            return self.bounds;
        }
        let mut min_lon = f64::INFINITY;
        let mut min_lat = f64::INFINITY;
        let mut max_lon = f64::NEG_INFINITY;
        let mut max_lat = f64::NEG_INFINITY;
        let mut crosses_am = false;
        let w = self.width as f64;
        let h = self.height as f64;
        let steps = 24usize;
        for edge in 0..4 {
            let mut prev_lon: Option<f64> = None;
            for i in 0..=steps {
                let t = i as f64 / steps as f64;
                let (col, row) = match edge {
                    0 => (t * w, 0.0),
                    1 => (t * w, h),
                    2 => (0.0, t * h),
                    _ => (w, t * h),
                };
                let (sx, sy) = self.pixel_to_crs(col, row);
                if sx.is_finite() && sy.is_finite() {
                    let (lon, lat) = crs.to_lonlat_deg(sx, sy);
                    if lon.is_finite() && lat.is_finite() {
                        if let Some(pl) = prev_lon
                            && (lon - pl).abs() > 180.0
                        {
                            crosses_am = true;
                        }
                        prev_lon = Some(lon);
                        min_lon = min_lon.min(lon);
                        max_lon = max_lon.max(lon);
                        min_lat = min_lat.min(lat);
                        max_lat = max_lat.max(lat);
                    }
                }
            }
        }
        if !min_lon.is_finite() || !min_lat.is_finite() {
            return [
                -180.0,
                -cogzilla_proj::WEB_MERCATOR_MAX_LAT,
                180.0,
                cogzilla_proj::WEB_MERCATOR_MAX_LAT,
            ];
        }
        if crosses_am {
            min_lon = -180.0;
            max_lon = 180.0;
        }
        [min_lon, min_lat, max_lon, max_lat]
    }

    /// Estimate ground resolution in metres per pixel at a valid central cell.
    pub fn estimate_ground_m_per_px(&self, crs: &CrsModel) -> f64 {
        let qw = (self.width - 1) as usize;
        let qh = (self.height - 1) as usize;
        let cx = qw / 2;
        let cy = qh / 2;
        let (ix, iy) = if self.valid_quads[cy * qw + cx] != 0 {
            (cx, cy)
        } else {
            let mut found = None;
            for r in 0..qh {
                for c in 0..qw {
                    if self.valid_quads[r * qw + c] != 0 {
                        found = Some((c, r));
                        break;
                    }
                }
                if found.is_some() {
                    break;
                }
            }
            match found {
                Some(pair) => pair,
                None => return 0.0,
            }
        };
        let (p00, p10, p01, _) = self.quad_corners(ix, iy);
        let (lo0, la0) = crs.to_lonlat_deg(p00.0, p00.1);
        let (lox, lax) = crs.to_lonlat_deg(p10.0, p10.1);
        let (loy, lay) = crs.to_lonlat_deg(p01.0, p01.1);
        if !(lo0.is_finite()
            && la0.is_finite()
            && lox.is_finite()
            && lax.is_finite()
            && loy.is_finite()
            && lay.is_finite())
        {
            return 0.0;
        }
        let dx_m = geodesic_inverse(lo0, la0, lox, lax).distance_m;
        let dy_m = geodesic_inverse(lo0, la0, loy, lay).distance_m;
        dx_m.min(dy_m).max(0.0)
    }
}

#[derive(Debug, Clone, Copy)]
struct QuadHit {
    ix: u32,
    iy: u32,
    s: f64,
    t: f64,
    in_unit: bool,
    out_dist: f64,
    res_sq: f64,
}

impl QuadHit {
    fn is_better_than(&self, other: &Self) -> bool {
        match (self.in_unit, other.in_unit) {
            (true, false) => true,
            (false, true) => false,
            (true, true) => {
                if (self.res_sq - other.res_sq).abs() > 1e-24 {
                    self.res_sq < other.res_sq
                } else {
                    (self.iy, self.ix) < (other.iy, other.ix)
                }
            }
            (false, false) => {
                if (self.out_dist - other.out_dist).abs() > 1e-6 {
                    self.out_dist < other.out_dist
                } else if (self.res_sq - other.res_sq).abs() > 1e-24 {
                    self.res_sq < other.res_sq
                } else {
                    (self.iy, self.ix) < (other.iy, other.ix)
                }
            }
        }
    }
}

/// Evaluate forward bilinear interpolation over one quad in local unwrapped or tangent coords.
#[inline]
fn eval_quad_forward(
    p00: (f64, f64),
    p10: (f64, f64),
    p01: (f64, f64),
    p11: (f64, f64),
    s: f64,
    t: f64,
    is_geographic: bool,
) -> (f64, f64) {
    if !is_geographic {
        let w00 = (1.0 - s) * (1.0 - t);
        let w10 = s * (1.0 - t);
        let w01 = (1.0 - s) * t;
        let w11 = s * t;
        return (
            w00 * p00.0 + w10 * p10.0 + w01 * p01.0 + w11 * p11.0,
            w00 * p00.1 + w10 * p10.1 + w01 * p01.1 + w11 * p11.1,
        );
    }
    let x00 = p00.0;
    let x10 = unwrap_lon_near(p10.0, x00);
    let x01 = unwrap_lon_near(p01.0, x00);
    let x11 = unwrap_lon_near(p11.0, x00);
    let min_lon = x00.min(x10).min(x01).min(x11);
    let max_lon = x00.max(x10).max(x01).max(x11);
    let max_lat_abs = p00.1.abs().max(p10.1.abs()).max(p01.1.abs()).max(p11.1.abs());

    if max_lat_abs > 80.0 || (max_lon - min_lon) > 90.0 {
        let u00 = lonlat_to_unit(p00.0, p00.1);
        let u10 = lonlat_to_unit(p10.0, p10.1);
        let u01 = lonlat_to_unit(p01.0, p01.1);
        let u11 = lonlat_to_unit(p11.0, p11.1);
        let w00 = (1.0 - s) * (1.0 - t);
        let w10 = s * (1.0 - t);
        let w01 = (1.0 - s) * t;
        let w11 = s * t;
        let bx = w00 * u00[0] + w10 * u10[0] + w01 * u01[0] + w11 * u11[0];
        let by = w00 * u00[1] + w10 * u10[1] + w01 * u01[1] + w11 * u11[1];
        let bz = w00 * u00[2] + w10 * u10[2] + w01 * u01[2] + w11 * u11[2];
        return unit_to_lonlat([bx, by, bz], x00);
    }

    let w00 = (1.0 - s) * (1.0 - t);
    let w10 = s * (1.0 - t);
    let w01 = (1.0 - s) * t;
    let w11 = s * t;
    let lon = w00 * x00 + w10 * x10 + w01 * x01 + w11 * x11;
    let lat = w00 * p00.1 + w10 * p10.1 + w01 * p01.1 + w11 * p11.1;
    (lon, lat)
}

/// Damped Newton-Raphson / Levenberg-Marquardt solver for bilinear quad inversion:
/// `F(s, t) = P00 + A*s + B*t + C*s*t == (qx, qy)`.
/// Returns `Some((s, t, residual_sq, scale))`.
fn solve_bilinear_quad(
    p00: (f64, f64),
    p10: (f64, f64),
    p01: (f64, f64),
    p11: (f64, f64),
    qx: f64,
    qy: f64,
) -> Option<(f64, f64, f64, f64)> {
    let ax = p10.0 - p00.0;
    let ay = p10.1 - p00.1;
    let bx = p01.0 - p00.0;
    let by = p01.1 - p00.1;
    let cx = p11.0 - p10.0 - p01.0 + p00.0;
    let cy = p11.1 - p10.1 - p01.1 + p00.1;

    let scale = (ax * ax + ay * ay).max(bx * bx + by * by).max(1e-24);
    let conv_sq = 1e-22 * scale;
    let det_guard = 1e-18 * scale;

    let eval_res = |s: f64, t: f64| -> (f64, f64, f64) {
        let rx = p00.0 + ax * s + bx * t + cx * s * t - qx;
        let ry = p00.1 + ay * s + by * t + cy * s * t - qy;
        (rx, ry, rx * rx + ry * ry)
    };

    let mut s = 0.5_f64;
    let mut t = 0.5_f64;
    let mut lambda = 1e-6 * scale;

    for _ in 0..MAX_NEWTON_ITERS {
        let (rx, ry, res_sq) = eval_res(s, t);
        if !res_sq.is_finite() {
            return None;
        }
        if res_sq <= conv_sq {
            return Some((s, t, res_sq, scale));
        }

        let j00 = ax + cx * t;
        let j01 = bx + cx * s;
        let j10 = ay + cy * t;
        let j11 = by + cy * s;
        let det = j00 * j11 - j01 * j10;

        let mut accepted = false;
        // 1. Try pure Newton when Jacobian is well-conditioned
        if det.abs() > det_guard {
            let mut ds = -(j11 * rx - j01 * ry) / det;
            let mut dt = -(-j10 * rx + j00 * ry) / det;
            let max_step = ds.abs().max(dt.abs());
            if max_step > 0.5 {
                let k = 0.5 / max_step;
                ds *= k;
                dt *= k;
            }
            for alpha in [1.0, 0.5, 0.25, 0.125] {
                let ns = (s + alpha * ds).clamp(-1.5, 2.5);
                let nt = (t + alpha * dt).clamp(-1.5, 2.5);
                let (_, _, nres) = eval_res(ns, nt);
                if nres < res_sq {
                    s = ns;
                    t = nt;
                    accepted = true;
                    break;
                }
            }
        }

        // 2. Levenberg-Marquardt damped fallback `(J^T J + lambda * I) delta = -J^T r`
        if !accepted {
            let jt_j00 = j00 * j00 + j10 * j10;
            let jt_j01 = j00 * j01 + j10 * j11;
            let jt_j11 = j01 * j01 + j11 * j11;
            let g0 = -(j00 * rx + j10 * ry);
            let g1 = -(j01 * rx + j11 * ry);

            for _ in 0..4 {
                let h00 = jt_j00 + lambda;
                let h11 = jt_j11 + lambda;
                let hdet = h00 * h11 - jt_j01 * jt_j01;
                if hdet.abs() > 1e-30 * scale * scale {
                    let mut ds = (h11 * g0 - jt_j01 * g1) / hdet;
                    let mut dt = (h00 * g1 - jt_j01 * g0) / hdet;
                    let max_step = ds.abs().max(dt.abs());
                    if max_step > 0.5 {
                        let k = 0.5 / max_step;
                        ds *= k;
                        dt *= k;
                    }
                    let ns = (s + ds).clamp(-1.5, 2.5);
                    let nt = (t + dt).clamp(-1.5, 2.5);
                    let (_, _, nres) = eval_res(ns, nt);
                    if nres < res_sq {
                        s = ns;
                        t = nt;
                        lambda = (lambda * 0.5).max(1e-12 * scale);
                        accepted = true;
                        break;
                    }
                }
                lambda *= 10.0;
            }
        }

        if !accepted {
            break;
        }
    }

    let (_, _, final_res_sq) = eval_res(s, t);
    final_res_sq.is_finite().then_some((s, t, final_res_sq, scale))
}

#[allow(clippy::too_many_arguments)]
fn build_patch_leaf(
    w: usize,
    qw: usize,
    xs: &[f64],
    ys: &[f64],
    valid_quads: &[u8],
    is_geographic: bool,
    px0: usize,
    py0: usize,
    px1: usize,
    py1: usize,
) -> Option<PatchLeaf> {
    let mut ref_lon = f64::NAN;
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut max_dx = 0.0_f64;
    let mut max_dy = 0.0_f64;
    let mut max_lat_abs = 0.0_f64;

    let mut min_s = [f64::INFINITY; 3];
    let mut max_s = [f64::NEG_INFINITY; 3];
    let mut sum_s = [0.0_f64; 3];
    let mut count = 0usize;
    let mut max_chord = 0.0_f64;

    for iy in py0..py1 {
        for ix in px0..px1 {
            if valid_quads[iy * qw + ix] == 0 {
                continue;
            }
            let i00 = iy * w + ix;
            let i10 = i00 + 1;
            let i01 = i00 + w;
            let i11 = i01 + 1;
            if ref_lon.is_nan() {
                ref_lon = xs[i00];
            }
            let x00 = if is_geographic {
                unwrap_lon_near(xs[i00], ref_lon)
            } else {
                xs[i00]
            };
            let x10 = if is_geographic {
                unwrap_lon_near(xs[i10], x00)
            } else {
                xs[i10]
            };
            let x01 = if is_geographic {
                unwrap_lon_near(xs[i01], x00)
            } else {
                xs[i01]
            };
            let x11 = if is_geographic {
                unwrap_lon_near(xs[i11], x00)
            } else {
                xs[i11]
            };
            let (y00, y10, y01, y11) = (ys[i00], ys[i10], ys[i01], ys[i11]);

            let qx_min = x00.min(x10).min(x01).min(x11);
            let qx_max = x00.max(x10).max(x01).max(x11);
            let qy_min = y00.min(y10).min(y01).min(y11);
            let qy_max = y00.max(y10).max(y01).max(y11);
            min_x = min_x.min(qx_min);
            max_x = max_x.max(qx_max);
            min_y = min_y.min(qy_min);
            max_y = max_y.max(qy_max);
            max_dx = max_dx.max(qx_max - qx_min);
            max_dy = max_dy.max(qy_max - qy_min);
            max_lat_abs = max_lat_abs
                .max(y00.abs())
                .max(y10.abs())
                .max(y01.abs())
                .max(y11.abs());

            if is_geographic {
                let u00 = lonlat_to_unit(xs[i00], y00);
                let u10 = lonlat_to_unit(xs[i10], y10);
                let u01 = lonlat_to_unit(xs[i01], y01);
                let u11 = lonlat_to_unit(xs[i11], y11);
                let mut q3_min = [f64::INFINITY; 3];
                let mut q3_max = [f64::NEG_INFINITY; 3];
                for u in [&u00, &u10, &u01, &u11] {
                    for k in 0..3 {
                        q3_min[k] = q3_min[k].min(u[k]);
                        q3_max[k] = q3_max[k].max(u[k]);
                        min_s[k] = min_s[k].min(u[k]);
                        max_s[k] = max_s[k].max(u[k]);
                        sum_s[k] += u[k];
                    }
                }
                let chord = (q3_max[0] - q3_min[0])
                    .max(q3_max[1] - q3_min[1])
                    .max(q3_max[2] - q3_min[2]);
                max_chord = max_chord.max(chord);
            }
            count += 1;
        }
    }

    if count == 0 {
        return None;
    }

    let lon_span = max_x - min_x;
    let use_tangent = is_geographic && (max_lat_abs > 80.0 || lon_span > 90.0);

    // Pad by >0.5 cell span so boundary half-cell extrapolation hits the leaf AABB.
    let pad_x = max_dx.max(1e-9) * 1.15;
    let pad_y = max_dy.max(1e-9) * 1.15;
    let aabb_2d = [min_x - pad_x, min_y - pad_y, max_x + pad_x, max_y + pad_y];

    let aabb_3d = if is_geographic {
        let patch_chord = (max_s[0] - min_s[0])
            .max(max_s[1] - min_s[1])
            .max(max_s[2] - min_s[2]);
        // Account for spherical chord sagitta (1 - cos(theta/2) ~ chord^2 / 8) + boundary half-cell pad.
        let pad_3d = max_chord * 1.15 + 0.15 * patch_chord * patch_chord + 1e-4;
        [
            min_s[0] - pad_3d,
            min_s[1] - pad_3d,
            min_s[2] - pad_3d,
            max_s[0] + pad_3d,
            max_s[1] + pad_3d,
            max_s[2] + pad_3d,
        ]
    } else {
        [0.0; 6]
    };

    let centroid_2d = [0.5 * (min_x + max_x), 0.5 * (min_y + max_y)];
    let centroid_3d = if is_geographic {
        let n = (count * 4) as f64;
        [sum_s[0] / n, sum_s[1] / n, sum_s[2] / n]
    } else {
        [0.0; 3]
    };

    Some(PatchLeaf {
        px0: px0 as u32,
        py0: py0 as u32,
        px1: px1 as u32,
        py1: py1 as u32,
        ref_lon,
        use_tangent,
        aabb_2d,
        aabb_3d,
        centroid_3d,
        centroid_2d,
    })
}

fn build_bvh_recursive(
    patches: &[PatchLeaf],
    indices: &mut [usize],
    is_geographic: bool,
    out: &mut Vec<BvhNode>,
) -> u32 {
    if indices.len() == 1 {
        let leaf = &patches[indices[0]];
        let id = out.len() as u32;
        out.push(BvhNode {
            aabb_2d: leaf.aabb_2d,
            aabb_3d: leaf.aabb_3d,
            kind: BvhKind::Leaf(indices[0] as u32),
        });
        return id;
    }

    // Split along axis of widest centroid spread.
    if is_geographic {
        let mut mn = [f64::INFINITY; 3];
        let mut mx = [f64::NEG_INFINITY; 3];
        for &idx in indices.iter() {
            let c = patches[idx].centroid_3d;
            for k in 0..3 {
                mn[k] = mn[k].min(c[k]);
                mx[k] = mx[k].max(c[k]);
            }
        }
        let spans = [mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2]];
        let axis = if spans[0] >= spans[1] && spans[0] >= spans[2] {
            0
        } else if spans[1] >= spans[2] {
            1
        } else {
            2
        };
        indices.sort_by(|&a, &b| patches[a].centroid_3d[axis].total_cmp(&patches[b].centroid_3d[axis]));
    } else {
        let mut mn = [f64::INFINITY; 2];
        let mut mx = [f64::NEG_INFINITY; 2];
        for &idx in indices.iter() {
            let c = patches[idx].centroid_2d;
            for k in 0..2 {
                mn[k] = mn[k].min(c[k]);
                mx[k] = mx[k].max(c[k]);
            }
        }
        let axis = if mx[0] - mn[0] >= mx[1] - mn[1] { 0 } else { 1 };
        indices.sort_by(|&a, &b| patches[a].centroid_2d[axis].total_cmp(&patches[b].centroid_2d[axis]));
    }

    let mid = indices.len() / 2;
    let (left_slice, right_slice) = indices.split_at_mut(mid);
    let left_id = build_bvh_recursive(patches, left_slice, is_geographic, out);
    let right_id = build_bvh_recursive(patches, right_slice, is_geographic, out);

    let lb = &out[left_id as usize];
    let rb = &out[right_id as usize];
    let aabb_2d = [
        lb.aabb_2d[0].min(rb.aabb_2d[0]),
        lb.aabb_2d[1].min(rb.aabb_2d[1]),
        lb.aabb_2d[2].max(rb.aabb_2d[2]),
        lb.aabb_2d[3].max(rb.aabb_2d[3]),
    ];
    let aabb_3d = [
        lb.aabb_3d[0].min(rb.aabb_3d[0]),
        lb.aabb_3d[1].min(rb.aabb_3d[1]),
        lb.aabb_3d[2].min(rb.aabb_3d[2]),
        lb.aabb_3d[3].max(rb.aabb_3d[3]),
        lb.aabb_3d[4].max(rb.aabb_3d[4]),
        lb.aabb_3d[5].max(rb.aabb_3d[5]),
    ];
    let id = out.len() as u32;
    out.push(BvhNode {
        aabb_2d,
        aabb_3d,
        kind: BvhKind::Internal {
            left: left_id,
            right: right_id,
        },
    });
    id
}

#[allow(clippy::too_many_arguments)]
fn compute_outer_bounds(
    w: usize,
    _h: usize,
    qw: usize,
    qh: usize,
    xs: &[f64],
    ys: &[f64],
    valid_quads: &[u8],
    is_geographic: bool,
    lon_0_360: bool,
) -> ([f64; 4], bool) {
    let mut ref_lon = f64::NAN;
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;

    for iy in 0..qh {
        for ix in 0..qw {
            if valid_quads[iy * qw + ix] == 0 {
                continue;
            }
            let i00 = iy * w + ix;
            let i10 = i00 + 1;
            let i01 = i00 + w;
            let i11 = i01 + 1;
            if ref_lon.is_nan() {
                ref_lon = xs[i00];
            }
            let unwrap_pt = |lon: f64| -> f64 {
                if is_geographic {
                    unwrap_lon_near(lon, ref_lon)
                } else {
                    lon
                }
            };
            let (x00, y00) = (unwrap_pt(xs[i00]), ys[i00]);
            let (x10, y10) = (unwrap_lon_near_if(xs[i10], x00, is_geographic), ys[i10]);
            let (x01, y01) = (unwrap_lon_near_if(xs[i01], x00, is_geographic), ys[i01]);
            let (x11, y11) = (unwrap_lon_near_if(xs[i11], x00, is_geographic), ys[i11]);

            let b_left = ix == 0 || valid_quads[iy * qw + ix - 1] == 0;
            let b_right = ix + 1 == qw || valid_quads[iy * qw + ix + 1] == 0;
            let b_top = iy == 0 || valid_quads[(iy - 1) * qw + ix] == 0;
            let b_bottom = iy + 1 == qh || valid_quads[(iy + 1) * qw + ix] == 0;

            let s_min = if b_left { -0.5 } else { 0.0 };
            let s_max = if b_right { 1.5 } else { 1.0 };
            let t_min = if b_top { -0.5 } else { 0.0 };
            let t_max = if b_bottom { 1.5 } else { 1.0 };

            for &s in &[s_min, s_max] {
                for &t in &[t_min, t_max] {
                    let w00 = (1.0 - s) * (1.0 - t);
                    let w10 = s * (1.0 - t);
                    let w01 = (1.0 - s) * t;
                    let w11 = s * t;
                    let px = w00 * x00 + w10 * x10 + w01 * x01 + w11 * x11;
                    let py = w00 * y00 + w10 * y10 + w01 * y01 + w11 * y11;
                    min_x = min_x.min(px);
                    max_x = max_x.max(px);
                    min_y = min_y.min(py);
                    max_y = max_y.max(py);
                }
            }
        }
    }

    if is_geographic {
        min_y = min_y.clamp(-90.0, 90.0);
        max_y = max_y.clamp(-90.0, 90.0);
        if max_x - min_x >= 359.0 {
            return ([-180.0, min_y, 180.0, max_y], true);
        }
        if lon_0_360
            && min_x >= 180.0 - 1e-6
            && let Some(n0) = normalize_geographic_lon(min_x)
        {
            let span = max_x - min_x;
            return ([n0, min_y, n0 + span, max_y], n0 + span > 180.0 + 1e-6);
        }
        let crosses = (min_x < -180.0 - 1e-6) || (max_x > 180.0 + 1e-6);
        return ([min_x, min_y, max_x, max_y], crosses);
    }

    ([min_x, min_y, max_x, max_y], false)
}

#[inline]
fn unwrap_lon_near_if(lon: f64, ref_lon: f64, is_geo: bool) -> f64 {
    if is_geo {
        unwrap_lon_near(lon, ref_lon)
    } else {
        lon
    }
}

#[inline]
fn lonlat_to_unit(lon_deg: f64, lat_deg: f64) -> [f64; 3] {
    let (sin_la, cos_la) = lat_deg.clamp(-90.0, 90.0).to_radians().sin_cos();
    let (sin_lo, cos_lo) = lon_deg.to_radians().sin_cos();
    [cos_la * cos_lo, cos_la * sin_lo, sin_la]
}

#[inline]
fn unit_to_lonlat(u: [f64; 3], ref_lon: f64) -> (f64, f64) {
    let norm = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
    if norm <= 1e-18 || !norm.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    let x = u[0] / norm;
    let y = u[1] / norm;
    let z = (u[2] / norm).clamp(-1.0, 1.0);
    let lat = z.asin().to_degrees();
    let lon = y.atan2(x).to_degrees();
    (unwrap_lon_near(lon, ref_lon), lat)
}

#[inline]
fn dot3(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn tangent_basis_at_point(p: &[f64; 3]) -> ([f64; 3], [f64; 3]) {
    let mut e1 = if p[2].abs() < 0.99 {
        [-p[1], p[0], 0.0]
    } else {
        [p[2], 0.0, -p[0]]
    };
    let n1 = (e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]).sqrt();
    e1 = [e1[0] / n1, e1[1] / n1, e1[2] / n1];
    // e2 = p x e1
    let mut e2 = [
        p[1] * e1[2] - p[2] * e1[1],
        p[2] * e1[0] - p[0] * e1[2],
        p[0] * e1[1] - p[1] * e1[0],
    ];
    let n2 = (e2[0] * e2[0] + e2[1] * e2[1] + e2[2] * e2[2]).sqrt();
    e2 = [e2[0] / n2, e2[1] / n2, e2[2] / n2];
    (e1, e2)
}

#[inline]
fn point_in_aabb2(x: f64, y: f64, b: &[f64; 4]) -> bool {
    x >= b[0] && x <= b[2] && y >= b[1] && y <= b[3]
}

#[inline]
fn point_in_aabb3(p: &[f64; 3], b: &[f64; 6]) -> bool {
    p[0] >= b[0]
        && p[0] <= b[3]
        && p[1] >= b[1]
        && p[1] <= b[4]
        && p[2] >= b[2]
        && p[2] <= b[5]
}

#[inline]
fn aabb2_intersects(min_x: f64, min_y: f64, max_x: f64, max_y: f64, b: &[f64; 4]) -> bool {
    max_x >= b[0] && min_x <= b[2] && max_y >= b[1] && min_y <= b[3]
}

#[inline]
fn aabb3_intersects(a: &[f64; 6], b: &[f64; 6]) -> bool {
    a[3] >= b[0]
        && a[0] <= b[3]
        && a[4] >= b[1]
        && a[1] <= b[4]
        && a[5] >= b[2]
        && a[2] <= b[5]
}

fn sphere_aabb_for_lonlat_bbox(min_lon: f64, min_lat: f64, max_lon: f64, max_lat: f64) -> [f64; 6] {
    let lon_span = (max_lon - min_lon).abs();
    let la0 = min_lat.clamp(-90.0, 90.0);
    let la1 = max_lat.clamp(-90.0, 90.0);
    if lon_span >= 180.0 {
        // Wide box: conservative latitude band on unit sphere
        let min_z = la0.to_radians().sin();
        let max_z = la1.to_radians().sin();
        let max_r = la0.abs().min(la1.abs()).to_radians().cos().max(if la0 <= 0.0 && la1 >= 0.0 { 1.0 } else { 0.0 });
        return [-max_r, -max_r, min_z - 1e-4, max_r, max_r, max_z + 1e-4];
    }
    let mut mn = [f64::INFINITY; 3];
    let mut mx = [f64::NEG_INFINITY; 3];
    let steps = 4usize;
    for j in 0..=steps {
        let lat = la0 + (la1 - la0) * (j as f64 / steps as f64);
        for i in 0..=steps {
            let lon = min_lon + (max_lon - min_lon) * (i as f64 / steps as f64);
            let u = lonlat_to_unit(lon, lat);
            for k in 0..3 {
                mn[k] = mn[k].min(u[k]);
                mx[k] = mx[k].max(u[k]);
            }
        }
    }
    let pad = 0.05;
    [
        mn[0] - pad,
        mn[1] - pad,
        mn[2] - pad,
        mx[0] + pad,
        mx[1] + pad,
        mx[2] + pad,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_rotated_swath(w: u32, h: u32, origin_lon: f64, origin_lat: f64, theta_deg: f64) -> CurvilinearGrid2D {
        let th = theta_deg.to_radians();
        let (st, ct) = th.sin_cos();
        let mut xs = Vec::with_capacity((w * h) as usize);
        let mut ys = Vec::with_capacity((w * h) as usize);
        let sx = 0.12;
        let sy = 0.09;
        for r in 0..h {
            for c in 0..w {
                let u = c as f64;
                let v = r as f64;
                // Rotated + nonlinear sinusoidal swath curvature
                let curve_x = 0.015 * (v * 0.18).sin() + 0.0008 * u * v;
                let curve_y = 0.012 * (u * 0.14).cos() - 0.0005 * u * v;
                let lx = u * sx + curve_x;
                let ly = v * sy + curve_y;
                let lon = origin_lon + lx * ct - ly * st;
                let lat = origin_lat + lx * st + ly * ct;
                xs.push(lon);
                ys.push(lat);
            }
        }
        CurvilinearGrid2D::new("lon", "lat", w, h, xs, ys, true).unwrap()
    }

    #[test]
    fn rotated_and_curved_swath_round_trips_under_1e4_px() {
        let g = make_rotated_swath(40, 36, -124.0, 34.0, 32.0);
        assert!(!g.crosses_antimeridian);
        for &(col, row) in &[
            (0.5, 0.5),
            (5.5, 4.5),
            (15.25, 16.75),
            (23.81, 19.37),
            (38.9, 34.85),
            (0.2, 0.2),   // outer half-cell margin
            (39.8, 35.8), // far outer half-cell margin
        ] {
            let (lon, lat) = g.pixel_to_crs(col, row);
            let (ic, ir) = g.crs_to_pixel(lon, lat)
                .unwrap_or_else(|| panic!("missed ({col}, {row}) -> ({lon}, {lat})"));
            let err = (ic - col).hypot(ir - row);
            assert!(
                err < 1e-4,
                "round-trip error {err:.2e} px at ({col}, {row}) -> ({ic}, {ir})"
            );
        }

        // Far outside swath must return None
        assert!(g.crs_to_pixel(-10.0, -10.0).is_none());
        assert!(g.crs_to_pixel(-150.0, 60.0).is_none());
    }

    #[test]
    fn antimeridian_crossing_swath_does_not_span_earth_and_inverts_under_1e4_px() {
        // 36x28 swath centered right on +/-180 deg
        let g = make_rotated_swath(36, 28, 177.5, -18.0, 22.0);
        assert!(g.crosses_antimeridian);
        let wgs = g.wgs84_bounds(&CrsModel::Geographic);
        assert!(
            wgs[0] > 175.0 && wgs[2] > 180.0 && (wgs[2] - wgs[0]) < 15.0,
            "expected compact unwrapped antimeridian bounds, got {wgs:?}"
        );

        // Check both sides of the antimeridian with wrapped (-180..180) AND 0..360 query longitudes
        for &(col, row) in &[(2.5, 3.5), (17.37, 14.62), (33.8, 25.4)] {
            let (lon_raw, lat) = g.pixel_to_crs(col, row);
            let lon_neg180 = normalize_geographic_lon(lon_raw).unwrap();
            let lon_0_360 = lon_neg180.rem_euclid(360.0);
            for &qlon in &[lon_neg180, lon_0_360] {
                let (ic, ir) = g.crs_to_pixel(qlon, lat)
                    .unwrap_or_else(|| panic!("missed antimeridian point ({col}, {row}) at qlon={qlon}"));
                let err = (ic - col).hypot(ir - row);
                assert!(err < 1e-4, "antimeridian error {err:.2e} px at qlon={qlon}");
            }
        }

        // Far side of globe (0, 0) must NOT match any patch
        assert!(g.crs_to_pixel(0.0, 0.0).is_none());
        assert!(!g.intersects_crs_bbox(-10.0, -10.0, 10.0, 10.0));
    }

    #[test]
    fn nan_swath_margin_excludes_affected_quads_while_keeping_neighbors_queryable() {
        let w = 24u32;
        let h = 24u32;
        let mut g = make_rotated_swath(w, h, 10.0, 45.0, 15.0);
        // Set corner bow-margin triangles (row 0..4, col 0..4 and row 20..24, col 20..24) to NaN
        for r in 0..h {
            for c in 0..w {
                if (r < 3 && c < 3) || (r >= 21 && c >= 21) {
                    let idx = (r * w + c) as usize;
                    g.xs[idx] = f64::NAN;
                    g.ys[idx] = f64::NAN;
                }
            }
        }
        let g = CurvilinearGrid2D::new("lon", "lat", w, h, g.xs, g.ys, true).unwrap();

        // Cell inside valid neighbor of the same 16x16 first patch remains queryable to < 1e-4 px
        for &(col, row) in &[(6.42, 7.19), (12.25, 10.75), (18.6, 14.3)] {
            let (lon, lat) = g.pixel_to_crs(col, row);
            let (ic, ir) = g.crs_to_pixel(lon, lat).unwrap();
            assert!((ic - col).hypot(ir - row) < 1e-4);
        }

        // Entirely NaN 2x2 grid is refused
        let err = CurvilinearGrid2D::new(
            "lon",
            "lat",
            2,
            2,
            vec![f64::NAN; 4],
            vec![f64::NAN; 4],
            true,
        )
        .unwrap_err();
        assert!(matches!(err, ZarrError::IrregularGrid { .. }));
    }

    #[test]
    fn high_latitude_polar_curvilinear_swath_round_trips_via_tangent_plane() {
        // Curved grid over 84N..89.5N wrapping right past the North Pole & 180E
        let w = 20u32;
        let h = 20u32;
        let mut xs = Vec::with_capacity((w * h) as usize);
        let mut ys = Vec::with_capacity((w * h) as usize);
        // Polar stereographic-like tangent offsets around North Pole (in degrees-equivalent offset)
        for r in 0..h {
            for c in 0..w {
                let x = (c as f64 - 9.5) * 0.45 + 0.08 * (r as f64 * 0.2).sin();
                let y = (r as f64 - 9.5) * 0.45 + 0.08 * (c as f64 * 0.2).cos();
                let radius_deg = x.hypot(y).max(0.2);
                let lat = 90.0 - radius_deg;
                let lon = y.atan2(x).to_degrees();
                xs.push(lon);
                ys.push(lat);
            }
        }
        let g = CurvilinearGrid2D::new("lon", "lat", w, h, xs, ys, true).unwrap();
        for &(col, row) in &[(5.3, 6.7), (9.8, 9.6), (13.4, 14.1), (10.5, 4.5)] {
            let (lon, lat) = g.pixel_to_crs(col, row);
            assert!(lat > 80.0);
            let (ic, ir) = g.crs_to_pixel(lon, lat)
                .unwrap_or_else(|| panic!("polar miss at ({col}, {row}) -> ({lon}, {lat})"));
            let err = (ic - col).hypot(ir - row);
            assert!(err < 1e-4, "polar error {err:.2e} px at ({col}, {row}) -> ({ic}, {ir})");
        }
    }

    #[test]
    fn self_folding_bowtie_quad_resolves_deterministically_without_nan() {
        // Quad corners flip/cross inside a 3x3 grid; valid non-folded interior must still invert cleanly
        // and any query inside overlapping region must stay finite & deterministic.
        let xs = vec![
            0.0, 1.0, 2.0,
            0.0, 1.5, 2.0,
            0.0, 0.5, 2.0, // twisted quad at bottom row
        ];
        let ys = vec![
            2.0, 2.0, 2.0,
            1.0, 1.0, 1.0,
            0.0, 0.0, 0.0,
        ];
        let g = CurvilinearGrid2D::new("x", "y", 3, 3, xs, ys, false).unwrap();
        let (sx, sy) = g.pixel_to_crs(0.75, 0.75);
        let r1 = g.crs_to_pixel(sx, sy);
        let r2 = g.crs_to_pixel(sx, sy);
        assert_eq!(r1, r2);
        let (ic, ir) = r1.unwrap();
        assert!(ic.is_finite() && ir.is_finite());
        assert!((ic - 0.75).hypot(ir - 0.75) < 1e-4);
    }
}
