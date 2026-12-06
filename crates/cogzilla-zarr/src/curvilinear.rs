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

use cogzilla_proj::crs::walk_edge_bounds;
use cogzilla_proj::{CrsModel, geodesic_inverse, normalize_geographic_lon, unwrap_lon_near};

use crate::ZarrError;

const PATCH_DIM: usize = 16;
const MAX_NEWTON_ITERS: usize = 16;

type QuadCorners = ((f64, f64), (f64, f64), (f64, f64), (f64, f64));

/// Coherent warm-start cursor for raster-scan queries (`CurvilinearGrid2D::crs_to_pixel_with_cursor`).
///
/// Tracks the last matched quad `(ix, iy)` so adjacent pixels in a tile scan resolve in O(1)
/// (1–2 bilinear quad evaluations) instead of traversing the full BVH and scanning 256-quad
/// patches, while automatically falling back to exact BVH traversal in bowtie/overlapping patches.
#[derive(Debug, Clone, Copy, Default)]
pub struct CurvilinearCursor {
    last_quad: Option<(u32, u32)>,
}

impl CurvilinearCursor {
    #[inline]
    pub const fn new() -> Self {
        Self { last_quad: None }
    }

    #[inline]
    pub fn reset(&mut self) {
        self.last_quad = None;
    }
}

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
    patch_grid_w: usize,
    /// Maps `(iy / PATCH_DIM) * patch_grid_w + (ix / PATCH_DIM)` -> index in `patches` (or `u32::MAX`).
    patch_cell_to_leaf: Vec<u32>,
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
    /// `true` if this patch has a local fold/Jacobian sign flip, invalid/NaN quads, or its AABB
    /// overlaps another patch (e.g. MODIS/VIIRS bowtie overlap or NaN-torn seam). When `false`,
    /// an interior `in_unit` quad hit is guaranteed unique and coherent warm-start returns in O(1).
    may_overlap: bool,
    /// `[min_x, min_y, max_x, max_y]` in local unwrapped coords (padded for boundary half-cell).
    aabb_2d: [f64; 4],
    /// `[min_sx, min_sy, min_sz, max_sx, max_sy, max_sz]` on unit sphere (when `is_geographic`).
    aabb_3d: [f64; 6],
    /// Unpadded tight AABB in 2D / 3D for exact inter-patch overlap certification.
    tight_2d: [f64; 4],
    tight_3d: [f64; 6],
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

        let grid = CurvilinearGridView {
            w,
            qw,
            qh,
            xs: &xs,
            ys: &ys,
            valid_quads: &valid_quads,
            is_geographic,
        };

        // Build coarse 16x16 patches over valid finite quads.
        let patch_grid_w = qw.div_ceil(PATCH_DIM);
        let patch_grid_h = qh.div_ceil(PATCH_DIM);
        let mut patch_cell_to_leaf = vec![u32::MAX; patch_grid_w * patch_grid_h];
        let mut patches = Vec::new();
        let mut py0 = 0usize;
        while py0 < qh {
            let py1 = (py0 + PATCH_DIM).min(qh);
            let mut px0 = 0usize;
            while px0 < qw {
                let px1 = (px0 + PATCH_DIM).min(qw);
                if let Some(leaf) = build_patch_leaf(&grid, px0, py0, px1, py1) {
                    let leaf_idx = patches.len() as u32;
                    patch_cell_to_leaf[(py0 / PATCH_DIM) * patch_grid_w + (px0 / PATCH_DIM)] =
                        leaf_idx;
                    patches.push(leaf);
                }
                px0 += PATCH_DIM;
            }
            py0 += PATCH_DIM;
        }

        let mut leaf_indices: Vec<usize> = (0..patches.len()).collect();
        let mut bvh = Vec::with_capacity(patches.len() * 2);
        build_bvh_recursive(&patches, &mut leaf_indices, is_geographic, &mut bvh);

        // Certify per-patch injectivity (`may_overlap = false`) by checking:
        // (1) all quads in the patch are valid with uniform nonzero Jacobian orientation,
        // (2) 8-connected neighbor patches are present and share the same orientation, and
        // (3) zero BVH tight-AABB overlap with any non-adjacent patch or any patch containing
        //     invalid/NaN quads.
        mark_overlapping_patches(
            &grid,
            patch_grid_w,
            patch_grid_h,
            &patch_cell_to_leaf,
            &bvh,
            &mut patches,
        );

        // Compute outer bounds with 0.5-cell extrapolation around valid boundary centers.
        let (bounds, crosses_antimeridian) = compute_outer_bounds(&grid, lon_0_360);

        Ok(Self {
            width,
            height,
            xs,
            ys,
            is_geographic,
            valid_quads,
            patches,
            patch_grid_w,
            patch_cell_to_leaf,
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

    /// Outer cell footprint corners `[(col, row), (col+1, row), (col+1, row+1), (col, row+1)]`
    /// in native CRS coordinates.
    ///
    /// Returns `None` if `(col, row)` is out of bounds, its cell center is non-finite, no adjacent
    /// coordinate quad is valid, or any outer corner evaluates to a non-finite coordinate.
    pub fn cell_corners(&self, col: u32, row: u32) -> Option<[(f64, f64); 4]> {
        if col >= self.width || row >= self.height {
            return None;
        }
        let w = self.width as usize;
        let c = col as usize;
        let r = row as usize;
        let center_idx = r * w + c;
        if !(self.xs[center_idx].is_finite() && self.ys[center_idx].is_finite()) {
            return None;
        }
        let ci = c as isize;
        let ri = r as isize;
        let has_valid_quad = self.quad_is_valid(ci - 1, ri - 1)
            || self.quad_is_valid(ci, ri - 1)
            || self.quad_is_valid(ci - 1, ri)
            || self.quad_is_valid(ci, ri);
        if !has_valid_quad {
            return None;
        }
        let cf = col as f64;
        let rf = row as f64;
        let corners = [
            self.pixel_to_crs(cf, rf),
            self.pixel_to_crs(cf + 1.0, rf),
            self.pixel_to_crs(cf + 1.0, rf + 1.0),
            self.pixel_to_crs(cf, rf + 1.0),
        ];
        if corners.iter().all(|&(x, y)| x.is_finite() && y.is_finite()) {
            Some(corners)
        } else {
            None
        }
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
    fn quad_corners(&self, ix: usize, iy: usize) -> QuadCorners {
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
        self.crs_to_pixel_bvh(sx, sy)
            .map(|h| (h.ix as f64 + 0.5 + h.s, h.iy as f64 + 0.5 + h.t))
    }

    /// Coherent warm-start variant of [`Self::crs_to_pixel`] for tile raster scans.
    ///
    /// Probes the cursor's last matched quad `(ix, iy)` and takes up to 4 Newton-guided neighbor
    /// hops. When an interior `in_unit` hit is found inside a certified non-overlapping patch
    /// (`!leaf.may_overlap`), returns immediately in O(1) without BVH traversal; otherwise falls
    /// back seamlessly to exact BVH traversal (preserving exact bowtie/antimeridian tie-breaking).
    pub fn crs_to_pixel_with_cursor(
        &self,
        sx: f64,
        sy: f64,
        cursor: &mut CurvilinearCursor,
    ) -> Option<(f64, f64)> {
        if !sx.is_finite() || !sy.is_finite() || self.bvh.is_empty() {
            return None;
        }
        if self.is_geographic && sy.abs() > 90.0 + 1.0 {
            return None;
        }
        let qw = (self.width - 1) as usize;
        let qh = (self.height - 1) as usize;

        if let Some((mut ix, mut iy)) = cursor.last_quad {
            let mut q_sph_opt: Option<[f64; 3]> = None;
            let mut q_basis_opt: Option<([f64; 3], [f64; 3])> = None;

            for _step in 0..4 {
                let ix_u = ix as usize;
                let iy_u = iy as usize;
                if ix_u >= qw || iy_u >= qh || self.valid_quads[iy_u * qw + ix_u] == 0 {
                    break;
                }
                let cell_idx = (iy_u / PATCH_DIM) * self.patch_grid_w + (ix_u / PATCH_DIM);
                let leaf_idx = self.patch_cell_to_leaf[cell_idx];
                if leaf_idx == u32::MAX {
                    break;
                }
                let leaf = &self.patches[leaf_idx as usize];
                if leaf.may_overlap {
                    break;
                }

                let (c00, c10, c01, c11, qx, qy) = if leaf.use_tangent {
                    let q_sph = *q_sph_opt.get_or_insert_with(|| lonlat_to_unit(sx, sy));
                    let (e1, e2) =
                        *q_basis_opt.get_or_insert_with(|| tangent_basis_at_point(&q_sph));
                    let (p00, p10, p01, p11) = self.quad_corners(ix_u, iy_u);
                    let u00 = lonlat_to_unit(p00.0, p00.1);
                    let u10 = lonlat_to_unit(p10.0, p10.1);
                    let u01 = lonlat_to_unit(p01.0, p01.1);
                    let u11 = lonlat_to_unit(p11.0, p11.1);
                    if dot3(&u00, &q_sph)
                        + dot3(&u10, &q_sph)
                        + dot3(&u01, &q_sph)
                        + dot3(&u11, &q_sph)
                        <= 0.0
                    {
                        break;
                    }
                    let proj = |u: [f64; 3]| (dot3(&u, &e1), dot3(&u, &e2));
                    (proj(u00), proj(u10), proj(u01), proj(u11), 0.0, 0.0)
                } else {
                    let (p00, p10, p01, p11) = self.quad_corners(ix_u, iy_u);
                    let (x00, y00) = p00;
                    if self.is_geographic {
                        let x10 = unwrap_lon_near(p10.0, x00);
                        let x01 = unwrap_lon_near(p01.0, x00);
                        let x11 = unwrap_lon_near(p11.0, x00);
                        let qx = unwrap_lon_near(sx, x00);
                        ((x00, y00), (x10, p10.1), (x01, p01.1), (x11, p11.1), qx, sy)
                    } else {
                        (p00, p10, p01, p11, sx, sy)
                    }
                };

                let Some((s, t, res_sq, scale)) = solve_bilinear_quad(c00, c10, c01, c11, qx, qy)
                else {
                    break;
                };
                let tol_sq = (1e-4_f64 * 1e-4_f64) * scale;
                // Require strictly inside `[0.0, 1.0]^2` (not the `±1e-4` shared-edge fringe) so
                // no adjacent quad can compete for the same point.
                if res_sq <= tol_sq && (0.0..=1.0).contains(&s) && (0.0..=1.0).contains(&t) {
                    cursor.last_quad = Some((ix, iy));
                    return Some((ix as f64 + 0.5 + s, iy as f64 + 0.5 + t));
                }
                // Greedy Newton-guided hop to the predicted neighbor quad.
                if s.is_finite() && t.is_finite() && s.abs() <= 6.0 && t.abs() <= 6.0 {
                    let ds = s.floor() as isize;
                    let dt = t.floor() as isize;
                    let nx = (ix as isize + ds).clamp(0, (qw - 1) as isize) as u32;
                    let ny = (iy as isize + dt).clamp(0, (qh - 1) as isize) as u32;
                    if (nx, ny) == (ix, iy) {
                        break;
                    }
                    ix = nx;
                    iy = ny;
                } else {
                    break;
                }
            }
        }

        let hit = self.crs_to_pixel_bvh(sx, sy);
        if let Some(h) = hit {
            cursor.last_quad = Some((h.ix, h.iy));
            Some((h.ix as f64 + 0.5 + h.s, h.iy as f64 + 0.5 + h.t))
        } else {
            // Clear stale cursor on miss so sparse-coverage tiles don't pay 16 wasted warm
            // Newton iterations on every subsequent out-of-swath pixel.
            cursor.last_quad = None;
            None
        }
    }

    fn crs_to_pixel_bvh(&self, sx: f64, sy: f64) -> Option<QuadHit> {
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
                    if !leaf.may_overlap
                        && best.as_ref().is_some_and(|b| {
                            b.in_unit
                                && b.ix >= leaf.px0
                                && b.ix < leaf.px1
                                && b.iy >= leaf.py0
                                && b.iy < leaf.py1
                        })
                    {
                        return best;
                    }
                }
            }
        }

        best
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
                    if hit.in_unit && !leaf.may_overlap {
                        return;
                    }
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
                        // Any whole-turn copy of the literal longitude interval can hit this leaf.
                        let [west, south, east, north] = leaf.aabb_2d;
                        if max_y < south
                            || min_y > north
                            || ((west - max_x) / 360.0).ceil() > ((east - min_x) / 360.0).floor()
                        {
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
        let mut acc = walk_edge_bounds(
            self.width as f64,
            self.height as f64,
            24,
            180.0,
            |col, row| {
                let (sx, sy) = self.pixel_to_crs(col, row);
                (sx.is_finite() && sy.is_finite()).then(|| crs.to_lonlat_deg(sx, sy))
            },
        );
        if !acc.is_valid() {
            return [
                -180.0,
                -cogzilla_proj::WEB_MERCATOR_MAX_LAT,
                180.0,
                cogzilla_proj::WEB_MERCATOR_MAX_LAT,
            ];
        }
        if acc.crosses_seam {
            acc.min_x = -180.0;
            acc.max_x = 180.0;
        }
        acc.bounds()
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

#[derive(Clone, Copy)]
struct CurvilinearGridView<'a> {
    w: usize,
    qw: usize,
    qh: usize,
    xs: &'a [f64],
    ys: &'a [f64],
    valid_quads: &'a [u8],
    is_geographic: bool,
}

fn build_patch_leaf(
    grid: &CurvilinearGridView<'_>,
    px0: usize,
    py0: usize,
    px1: usize,
    py1: usize,
) -> Option<PatchLeaf> {
    let CurvilinearGridView {
        w,
        qw,
        xs,
        ys,
        valid_quads,
        is_geographic,
        ..
    } = *grid;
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

    let tight_2d = [min_x, min_y, max_x, max_y];
    let tight_3d = if is_geographic {
        [min_s[0], min_s[1], min_s[2], max_s[0], max_s[1], max_s[2]]
    } else {
        [0.0; 6]
    };

    Some(PatchLeaf {
        px0: px0 as u32,
        py0: py0 as u32,
        px1: px1 as u32,
        py1: py1 as u32,
        ref_lon,
        use_tangent,
        may_overlap: false,
        aabb_2d,
        aabb_3d,
        tight_2d,
        tight_3d,
        centroid_3d,
        centroid_2d,
    })
}

/// Certify per-patch injectivity (`may_overlap = false`) so coherent warm-start hits are
/// mathematically guaranteed unique, while bowtie / self-folding / NaN-seam / overlapping patches
/// keep `may_overlap = true` and fall back to exact deterministic BVH traversal.
fn mark_overlapping_patches(
    grid: &CurvilinearGridView<'_>,
    patch_grid_w: usize,
    patch_grid_h: usize,
    patch_cell_to_leaf: &[u32],
    bvh: &[BvhNode],
    patches: &mut [PatchLeaf],
) {
    if bvh.is_empty() || patches.is_empty() {
        return;
    }
    let CurvilinearGridView {
        w,
        qw,
        xs,
        ys,
        valid_quads,
        is_geographic,
        ..
    } = *grid;

    // 1. Compute per-patch Jacobian orientation sign (`1` = all positive, `-1` = all negative,
    //    `0` = mixed/degenerate/folded) and detect any invalid/NaN quads inside the patch.
    //    For geographic tangent-plane patches we use the coordinate-free 3D sphere triple product
    //    `(e_s × e_t) · u` so neighbor patches across the pole never flip sign due to local
    //    tangent-basis choice.
    let mut orient = vec![0i8; patches.len()];
    let mut has_invalid = vec![false; patches.len()];
    for (p_idx, leaf) in patches.iter_mut().enumerate() {
        let mut sign = 0i8;
        let mut mixed = false;
        let mut any_invalid = false;
        'outer: for iy in leaf.py0 as usize..leaf.py1 as usize {
            for ix in leaf.px0 as usize..leaf.px1 as usize {
                if valid_quads[iy * qw + ix] == 0 {
                    any_invalid = true;
                    continue;
                }
                let i00 = iy * w + ix;
                let i10 = i00 + 1;
                let i01 = i00 + w;
                let i11 = i01 + 1;
                let dets = if leaf.use_tangent {
                    let u00 = lonlat_to_unit(xs[i00], ys[i00]);
                    let u10 = lonlat_to_unit(xs[i10], ys[i10]);
                    let u01 = lonlat_to_unit(xs[i01], ys[i01]);
                    let u11 = lonlat_to_unit(xs[i11], ys[i11]);
                    let sub3 = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
                    let cross3 = |a: &[f64; 3], b: &[f64; 3]| [
                        a[1] * b[2] - a[2] * b[1],
                        a[2] * b[0] - a[0] * b[2],
                        a[0] * b[1] - a[1] * b[0],
                    ];
                    let e01 = sub3(u10, u00);
                    let e02 = sub3(u01, u00);
                    let e13 = sub3(u11, u10);
                    let e23 = sub3(u11, u01);
                    [
                        dot3(&cross3(&e01, &e02), &u00),
                        dot3(&cross3(&e01, &e13), &u10),
                        dot3(&cross3(&e23, &e02), &u01),
                        dot3(&cross3(&e23, &e13), &u11),
                    ]
                } else {
                    let (c00, c10, c01, c11) = if is_geographic {
                        let x00 = xs[i00];
                        (
                            (x00, ys[i00]),
                            (unwrap_lon_near(xs[i10], x00), ys[i10]),
                            (unwrap_lon_near(xs[i01], x00), ys[i01]),
                            (unwrap_lon_near(xs[i11], x00), ys[i11]),
                        )
                    } else {
                        (
                            (xs[i00], ys[i00]),
                            (xs[i10], ys[i10]),
                            (xs[i01], ys[i01]),
                            (xs[i11], ys[i11]),
                        )
                    };
                    let e01x = c10.0 - c00.0;
                    let e01y = c10.1 - c00.1;
                    let e02x = c01.0 - c00.0;
                    let e02y = c01.1 - c00.1;
                    let e13x = c11.0 - c10.0;
                    let e13y = c11.1 - c10.1;
                    let e23x = c11.0 - c01.0;
                    let e23y = c11.1 - c01.1;
                    [
                        e01x * e02y - e01y * e02x,
                        e01x * e13y - e01y * e13x,
                        e23x * e02y - e23y * e02x,
                        e23x * e13y - e23y * e13x,
                    ]
                };
                for d in dets {
                    if !d.is_finite() || d == 0.0 {
                        mixed = true;
                        break 'outer;
                    }
                    let s: i8 = if d > 0.0 { 1 } else { -1 };
                    if sign == 0 {
                        sign = s;
                    } else if sign != s {
                        mixed = true;
                        break 'outer;
                    }
                }
            }
        }
        has_invalid[p_idx] = any_invalid;
        if mixed || sign == 0 || any_invalid {
            leaf.may_overlap = true;
            orient[p_idx] = if mixed || sign == 0 { 0 } else { sign };
        } else {
            orient[p_idx] = sign;
        }
    }

    // 2. Check orientation consistency with 8-connected neighbor patches (catches folds right
    //    along a patch boundary, e.g. 16-row MODIS/VIIRS bowtie scan boundaries, as well as
    //    missing all-NaN neighbor patches).
    for py in 0..patch_grid_h {
        for px in 0..patch_grid_w {
            let a_idx = patch_cell_to_leaf[py * patch_grid_w + px];
            if a_idx == u32::MAX || patches[a_idx as usize].may_overlap {
                continue;
            }
            let oa = orient[a_idx as usize];
            for dy in -1isize..=1 {
                for dx in -1isize..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx = px as isize + dx;
                    let ny = py as isize + dy;
                    if nx < 0
                        || ny < 0
                        || nx >= patch_grid_w as isize
                        || ny >= patch_grid_h as isize
                    {
                        continue;
                    }
                    let b_idx = patch_cell_to_leaf[(ny as usize) * patch_grid_w + (nx as usize)];
                    if b_idx == u32::MAX || orient[b_idx as usize] != oa {
                        patches[a_idx as usize].may_overlap = true;
                    }
                }
            }
        }
    }

    // 3. Check BVH tight-AABB overlap against all non-adjacent patches
    //    (|gx_a - gx_b| > 1 || |gy_a - gy_b| > 1) AND any adjacent patch containing invalid/NaN
    //    quads (closing the NaN-seam tear hole where an adjacent patch jumps across a NaN seam
    //    to overlap a 100%-valid neighbor with the same orientation).
    let root = (bvh.len() - 1) as u32;
    let mut stack = [0u32; 64];
    for p_idx in 0..patches.len() {
        if patches[p_idx].may_overlap {
            continue;
        }
        let gx_a = (patches[p_idx].px0 as usize) / PATCH_DIM;
        let gy_a = (patches[p_idx].py0 as usize) / PATCH_DIM;
        let a2 = patches[p_idx].tight_2d;
        let a3 = patches[p_idx].tight_3d;
        let mut sp = 0usize;
        stack[sp] = root;
        sp += 1;
        while sp > 0 {
            sp -= 1;
            let node = &bvh[stack[sp] as usize];
            let hits_node = if is_geographic {
                aabb3_intersects(&a3, &node.aabb_3d)
            } else {
                aabb2_intersects(a2[0], a2[1], a2[2], a2[3], &node.aabb_2d)
            };
            if !hits_node {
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
                BvhKind::Leaf(q_idx) => {
                    let q = q_idx as usize;
                    if q == p_idx {
                        continue;
                    }
                    let gx_b = (patches[q].px0 as usize) / PATCH_DIM;
                    let gy_b = (patches[q].py0 as usize) / PATCH_DIM;
                    // Adjacent patches sharing a seam normally have overlapping AABBs at the shared
                    // edge; skip them UNLESS either patch wraps widely around the globe (> ~100° on
                    // the unit sphere, e.g. a 33x17 grid winding 400° across 2 patches where
                    // `use_tangent` is true) so overlapping copies across the wrap are never certified.
                    let max_3d_span = |b: &[f64; 6]| (b[3] - b[0]).max(b[4] - b[1]).max(b[5] - b[2]);
                    let wraps_globe = is_geographic
                        && (max_3d_span(&a3) > 1.5
                            || max_3d_span(&patches[q].tight_3d) > 1.5
                            || (!patches[p_idx].use_tangent
                                && !patches[q].use_tangent
                                && ((patches[p_idx].tight_2d[2] - patches[p_idx].tight_2d[0])
                                    > 120.0
                                    || (patches[q].tight_2d[2] - patches[q].tight_2d[0]) > 120.0)));
                    if wraps_globe || gx_a.abs_diff(gx_b) > 1 || gy_a.abs_diff(gy_b) > 1 || has_invalid[q] {
                        let tight_hit = if is_geographic {
                            aabb3_intersects(&a3, &patches[q].tight_3d)
                        } else {
                            aabb2_intersects(a2[0], a2[1], a2[2], a2[3], &patches[q].tight_2d)
                        };
                        if tight_hit {
                            patches[p_idx].may_overlap = true;
                            break;
                        }
                    }
                }
            }
        }
    }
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

fn compute_outer_bounds(
    grid: &CurvilinearGridView<'_>,
    lon_0_360: bool,
) -> ([f64; 4], bool) {
    let CurvilinearGridView {
        w,
        qw,
        qh,
        xs,
        ys,
        valid_quads,
        is_geographic,
    } = *grid;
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
    let la0 = min_lat.min(max_lat).clamp(-90.0, 90.0);
    let la1 = min_lat.max(max_lat).clamp(-90.0, 90.0);
    let lo0 = min_lon.min(max_lon);
    let lo1 = min_lon.max(max_lon);

    let min_z = la0.to_radians().sin();
    let max_z = la1.to_radians().sin();
    let c0 = la0.to_radians().cos().max(0.0);
    let c1 = la1.to_radians().cos().max(0.0);
    let r_min = c0.min(c1);
    let r_max = if la0 <= 0.0 && la1 >= 0.0 {
        1.0
    } else {
        c0.max(c1)
    };

    let contains_angle = |angle_deg: f64| -> bool {
        ((lo0 - angle_deg) / 360.0).ceil() <= ((lo1 - angle_deg) / 360.0).floor()
    };

    let (cos_min, cos_max, sin_min, sin_max) = if (lo1 - lo0) >= 360.0 {
        (-1.0_f64, 1.0_f64, -1.0_f64, 1.0_f64)
    } else {
        let (s0, k0) = lo0.to_radians().sin_cos();
        let (s1, k1) = lo1.to_radians().sin_cos();
        let mut cmin = k0.min(k1);
        let mut cmax = k0.max(k1);
        let mut smin = s0.min(s1);
        let mut smax = s0.max(s1);
        if contains_angle(0.0) {
            cmax = 1.0;
        }
        if contains_angle(180.0) {
            cmin = -1.0;
        }
        if contains_angle(90.0) {
            smax = 1.0;
        }
        if contains_angle(270.0) {
            smin = -1.0;
        }
        (cmin, cmax, smin, smax)
    };

    let min_x = if cos_min < 0.0 { r_max * cos_min } else { r_min * cos_min };
    let max_x = if cos_max > 0.0 { r_max * cos_max } else { r_min * cos_max };
    let min_y = if sin_min < 0.0 { r_max * sin_min } else { r_min * sin_min };
    let max_y = if sin_max > 0.0 { r_max * sin_max } else { r_min * sin_max };

    const EPS: f64 = 1e-6;
    [
        min_x - EPS,
        min_y - EPS,
        min_z - EPS,
        max_x + EPS,
        max_y + EPS,
        max_z + EPS,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wide_ring_overlaps_shifted_dateline_leaf() {
        let xs = (0..22).map(|i| 179.5 + (i % 11) as f64).collect();
        let ys = (0..22).map(|i| if i < 11 { -0.5 } else { 0.5 }).collect();
        let grid = CurvilinearGrid2D::new("lon", "lat", 11, 2, xs, ys, true).unwrap();
        // [-176, 176] shifted east by one turn contains cell 7, spanning [186, 187].
        let [x0, y0, x1, y1] = grid
            .covering_pixel_bounds_for_crs_bbox(-176.0, -2.0, 176.0, 2.0)
            .unwrap();
        assert!(x0 <= 7 && x1 > 7 && y0 == 0 && y1 == 2);
        assert!(!grid.intersects_crs_bbox(-160.0, -2.0, 160.0, 2.0));
    }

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

    #[test]
    fn cursor_matches_bvh_on_rotated_and_polar_swaths() {
        // 1. Smooth rotated geographic swath: all patches should be certified non-overlapping.
        let g = make_rotated_swath(40, 36, -124.0, 34.0, 32.0);
        assert!(
            g.patches.iter().all(|p| !p.may_overlap),
            "smooth rotated swath should certify all patches non-overlapping"
        );
        let mut cursor = CurvilinearCursor::new();
        for iy in 0..30 {
            for ix in 0..34 {
                let col = 1.2 + ix as f64 * 1.1;
                let row = 1.2 + iy as f64 * 1.1;
                let (lon, lat) = g.pixel_to_crs(col, row);
                let ref_px = g.crs_to_pixel(lon, lat);
                let cur_px = g.crs_to_pixel_with_cursor(lon, lat, &mut cursor);
                match (ref_px, cur_px) {
                    (Some((rc, rr)), Some((cc, cr))) => {
                        let diff = (rc - cc).hypot(rr - cr);
                        assert!(
                            diff < 1e-6,
                            "cursor/BVH mismatch {diff:.2e} px at ({col}, {row}): ref=({rc},{rr}) cur=({cc},{cr})"
                        );
                    }
                    (None, None) => {}
                    _ => panic!("presence mismatch at ({col}, {row}): ref={ref_px:?} cur={cur_px:?}"),
                }
            }
        }

        // 2. Polar tangent-plane swath spanning multiple 16x16 patches (use_tangent = true).
        let w = 40u32;
        let h = 40u32;
        let mut xs = Vec::with_capacity((w * h) as usize);
        let mut ys = Vec::with_capacity((w * h) as usize);
        for r in 0..h {
            for c in 0..w {
                let x = (c as f64 - 19.5) * 0.22 + 0.03 * (r as f64 * 0.15).sin();
                let y = (r as f64 - 19.5) * 0.22 + 0.03 * (c as f64 * 0.15).cos();
                let radius_deg = x.hypot(y).max(0.05);
                let lat = 90.0 - radius_deg;
                let lon = y.atan2(x).to_degrees();
                xs.push(lon);
                ys.push(lat);
            }
        }
        let polar = CurvilinearGrid2D::new("lon", "lat", w, h, xs, ys, true).unwrap();
        assert!(polar.patches.iter().all(|p| p.use_tangent));
        assert!(
            polar.patches.iter().any(|p| !p.may_overlap),
            "polar tangent-plane swath should certify non-overlapping patches via 3D triple product"
        );
        cursor.reset();
        for iy in 2..36 {
            for ix in 2..36 {
                let (lon, lat) = polar.pixel_to_crs(ix as f64 + 0.37, iy as f64 + 0.63);
                let ref_px = polar.crs_to_pixel(lon, lat);
                let cur_px = polar.crs_to_pixel_with_cursor(lon, lat, &mut cursor);
                match (ref_px, cur_px) {
                    (Some((rc, rr)), Some((cc, cr))) => {
                        let diff = (rc - cc).hypot(rr - cr);
                        assert!(
                            diff < 1e-6,
                            "polar cursor/BVH mismatch {diff:.2e} px at ({ix},{iy})"
                        );
                    }
                    (None, None) => {}
                    _ => panic!("polar presence mismatch at ({ix},{iy}): ref={ref_px:?} cur={cur_px:?}"),
                }
            }
        }
    }

    #[test]
    fn cursor_matches_bvh_on_nan_seam_adjacent_patch_overlap() {
        // Adjacent patches separated by a NaN seam where patch row 1 (iy = 16..32) jumps
        // backwards to overlap patch row 0 (iy = 0..16) with the exact SAME Jacobian orientation.
        // Patch row 0 has 100% valid quads; patch row 1 has NaN quads at iy = 16, 17.
        let w = 20u32;
        let h = 35u32;
        let mut xs = Vec::with_capacity((w * h) as usize);
        let mut ys = Vec::with_capacity((w * h) as usize);
        for r in 0..h {
            for c in 0..w {
                if r == 17 {
                    xs.push(f64::NAN);
                    ys.push(f64::NAN);
                } else if r <= 16 {
                    xs.push(c as f64);
                    ys.push(r as f64);
                } else {
                    // Jump backwards to overlap y in [4.25, 20.25] with identical positive orientation
                    xs.push(c as f64 + 0.15);
                    ys.push((r - 18) as f64 + 4.25);
                }
            }
        }
        let g = CurvilinearGrid2D::new("x", "y", w, h, xs, ys, false).unwrap();

        // Both patch row 0 (100% valid quads) and patch row 1 (NaN seam) must be marked may_overlap.
        for leaf in &g.patches {
            if leaf.py0 < 32 {
                assert!(
                    leaf.may_overlap,
                    "patch ({}..{}, {}..{}) must be marked may_overlap across NaN seam",
                    leaf.px0, leaf.px1, leaf.py0, leaf.py1
                );
            }
        }

        // Coherent scan starting in non-overlapping patch 0 (y = 1.0) and walking into the overlap
        // zone (y = 4.0..16.0) must match crs_to_pixel exactly at every point.
        let mut cursor = CurvilinearCursor::new();
        for sy_step in 2..36 {
            let sy = sy_step as f64 * 0.5;
            for sx_step in 2..34 {
                let sx = sx_step as f64 * 0.5;
                let ref_px = g.crs_to_pixel(sx, sy);
                let cur_px = g.crs_to_pixel_with_cursor(sx, sy, &mut cursor);
                assert_eq!(
                    cur_px, ref_px,
                    "NaN-seam overlap mismatch at ({sx}, {sy}): cur={cur_px:?} vs ref={ref_px:?}"
                );
            }
        }
    }

    #[test]
    fn cursor_matches_bvh_on_bowtie_scan_boundary_overlap() {
        // 20x33 grid simulating a 16-row MODIS/VIIRS bowtie scan overlap at row 16:
        // rows 0..=16 advance in +y, then row 17 steps backwards by 3 rows and continues in +y.
        let w = 20u32;
        let h = 33u32;
        let mut xs = Vec::with_capacity((w * h) as usize);
        let mut ys = Vec::with_capacity((w * h) as usize);
        for r in 0..h {
            for c in 0..w {
                let x = c as f64;
                let y = if r <= 16 {
                    r as f64
                } else {
                    (r as f64) - 3.5
                };
                xs.push(x);
                ys.push(y);
            }
        }
        let g = CurvilinearGrid2D::new("x", "y", w, h, xs, ys, false).unwrap();
        assert!(
            g.patches.iter().any(|p| p.may_overlap),
            "bowtie scan overlap must mark affected patches may_overlap"
        );
        let mut cursor = CurvilinearCursor::new();
        for sy_step in 0..56 {
            let sy = sy_step as f64 * 0.5;
            for sx_step in 0..38 {
                let sx = sx_step as f64 * 0.5;
                let ref_px = g.crs_to_pixel(sx, sy);
                let cur_px = g.crs_to_pixel_with_cursor(sx, sy, &mut cursor);
                assert_eq!(
                    cur_px, ref_px,
                    "bowtie overlap mismatch at ({sx}, {sy}): cur={cur_px:?} vs ref={ref_px:?}"
                );
            }
        }
    }

    #[test]
    fn winding_400deg_two_patch_grid_is_not_certified_and_cursor_matches_bvh() {
        // 33x17 geographic grid winding 400° of longitude across 2 adjacent patches (0..16, 16..32).
        // Each patch spans 200° (crossing ±180°, so `use_tangent` is true). Certification MUST mark
        // both patches `may_overlap` so cursor and cold BVH agree everywhere with no scan-history drift.
        let w = 33u32;
        let h = 17u32;
        let mut lons = Vec::with_capacity((w * h) as usize);
        let mut lats = Vec::with_capacity((w * h) as usize);
        for r in 0..h {
            let lat = -10.0 + (r as f64) * 1.25;
            for c in 0..w {
                let raw_lon = (c as f64) * (400.0 / 32.0);
                let lon = if raw_lon > 180.0 { raw_lon - 360.0 } else { raw_lon };
                lons.push(lon);
                lats.push(lat);
            }
        }
        let g = CurvilinearGrid2D::new("lon", "lat", w, h, lons, lats, true).unwrap();
        assert!(
            g.patches.iter().all(|p| p.may_overlap),
            "400°-winding 2-patch grid must not certify either patch as injective"
        );
        let mut cursor = CurvilinearCursor::new();
        for lat_i in 0..16 {
            let lat = -9.5 + (lat_i as f64) * 1.2;
            for lon_i in 0..36 {
                let lon = -175.0 + (lon_i as f64) * 10.0;
                let ref_px = g.crs_to_pixel(lon, lat);
                let cur_px = g.crs_to_pixel_with_cursor(lon, lat, &mut cursor);
                assert_eq!(
                    cur_px, ref_px,
                    "400°-winding mismatch at ({lon}, {lat}): cur={cur_px:?} vs ref={ref_px:?}"
                );
            }
        }
    }

    #[test]
    fn polar_curvilinear_grid_certification_and_warm_start_accuracy() {
        // Arctic North-Pole stereographic curvilinear grid (64x64 vertices -> 4x4 = 16 patches)
        // spanning latitudes ~75°N..89.76°N across all longitudes [-180, 180].
        //
        // Fast-path certification measurement (thresholds in `mark_overlapping_patches`:
        // 3D chord span > 1.5, 2D lon span > 120°):
        //   - Total patches:     16 (all 16 use tangent-plane projection, max_lat > 80°)
        //   - Certified patches: 16 (may_overlap = false)
        //   - Declined patches:   0 (may_overlap = true)
        //   - Fast-path decline rate: 0 / 16 (0.0%)
        let w = 64u32;
        let h = 64u32;
        let cx = (w as f64 - 1.0) * 0.5;
        let cy = (h as f64 - 1.0) * 0.5;
        // Scale so corner radius (31.5 * sqrt(2)) maps to colatitude 15° (lat = 75°N)
        // under polar stereographic projection rho = 2 * tan(colat / 2).
        let corner_rho = 2.0 * (15.0_f64.to_radians() * 0.5).tan();
        let scale = corner_rho / (cx * std::f64::consts::SQRT_2);

        let mut xs = Vec::with_capacity((w * h) as usize);
        let mut ys = Vec::with_capacity((w * h) as usize);
        let mut min_lat = f64::INFINITY;
        let mut max_lat = f64::NEG_INFINITY;
        let mut min_lon = f64::INFINITY;
        let mut max_lon = f64::NEG_INFINITY;
        for r in 0..h {
            for c in 0..w {
                let u = (c as f64) - cx;
                let v = (r as f64) - cy;
                // Gentle curvilinear warp around polar stereographic plane.
                let x = (u + 0.15 * (v * 0.12).sin()) * scale;
                let y = (v + 0.15 * (u * 0.12).cos()) * scale;
                let rho = x.hypot(y);
                let colat_deg = (2.0 * (rho * 0.5).atan()).to_degrees();
                let lat = 90.0 - colat_deg;
                let lon = y.atan2(x).to_degrees();
                min_lat = min_lat.min(lat);
                max_lat = max_lat.max(lat);
                min_lon = min_lon.min(lon);
                max_lon = max_lon.max(lon);
                xs.push(lon);
                ys.push(lat);
            }
        }
        assert!(
            (74.5..=75.5).contains(&min_lat) && (89.5..90.0).contains(&max_lat),
            "unexpected polar lat range: [{min_lat}, {max_lat}]"
        );
        assert!(
            min_lon < -175.0 && max_lon > 175.0,
            "expected full [-180, 180] longitude span, got [{min_lon}, {max_lon}]"
        );

        let g = CurvilinearGrid2D::new("lon", "lat", w, h, xs, ys, true).unwrap();
        let total_patches = g.patches.len();
        let declined_patches = g.patches.iter().filter(|p| p.may_overlap).count();
        let certified_patches = total_patches - declined_patches;
        let tangent_patches = g.patches.iter().filter(|p| p.use_tangent).count();
        assert_eq!(total_patches, 16);
        assert_eq!(tangent_patches, 16);
        assert_eq!(certified_patches, 16);
        assert_eq!(declined_patches, 0);

        let mut cursor = CurvilinearCursor::new();
        for iy in 1..(h - 2) {
            for ix in 1..(w - 2) {
                let col = ix as f64 + 0.37;
                let row = iy as f64 + 0.63;
                let (lon, lat) = g.pixel_to_crs(col, row);
                let ref_px = g
                    .crs_to_pixel(lon, lat)
                    .unwrap_or_else(|| panic!("polar cold BVH miss at ({col}, {row}) -> ({lon}, {lat})"));
                let cur_px = g
                    .crs_to_pixel_with_cursor(lon, lat, &mut cursor)
                    .unwrap_or_else(|| panic!("polar cursor miss at ({col}, {row}) -> ({lon}, {lat})"));
                let ref_err = (ref_px.0 - col).hypot(ref_px.1 - row);
                let cur_err = (cur_px.0 - col).hypot(cur_px.1 - row);
                let diff = (ref_px.0 - cur_px.0).hypot(ref_px.1 - cur_px.1);
                // Above 80.5°N both `pixel_to_crs` and tangent-plane `crs_to_pixel` use spherical
                // interpolation (round-trip < 1e-4 px; observed ~1.2e-12 px). In the 75°N..80°N
                // fringe, `eval_quad_forward` uses planar lon/lat while the patch uses tangent
                // plane, giving < 2.5e-3 px (observed ~1.9e-3 px). Warm-start matches cold BVH
                // to < 1e-6 px everywhere (observed 0.0 px).
                let tol = if lat > 80.5 { 1e-4 } else { 2.5e-3 };
                assert!(
                    ref_err < tol,
                    "polar ref error {ref_err:.2e} px at ({col}, {row}) lat={lat:.2} -> {ref_px:?}"
                );
                assert!(
                    cur_err < tol,
                    "polar cursor error {cur_err:.2e} px at ({col}, {row}) lat={lat:.2} -> {cur_px:?}"
                );
                assert!(
                    diff < 1e-6,
                    "polar cursor/BVH mismatch {diff:.2e} px at ({col}, {row}): ref={ref_px:?} cur={cur_px:?}"
                );
            }
        }
    }

    #[test]
    fn antimeridian_curvilinear_grid_certification_and_warm_start_accuracy() {
        // Pacific curvilinear swath (64x48 vertices -> 4x3 = 12 patches) crossing ±180°
        // from ~170°E to ~170°W (unwrapped 170°..190°, stored wrapped in [-180, 180]).
        //
        // Fast-path certification measurement (thresholds in `mark_overlapping_patches`:
        // 3D chord span > 1.5, 2D lon span > 120°):
        //   - Total patches:     12 (all 12 stay in unwrapped 2D lon/lat, use_tangent = false)
        //   - Certified patches: 12 (may_overlap = false)
        //   - Declined patches:   0 (may_overlap = true)
        //   - Fast-path decline rate: 0 / 12 (0.0%)
        let w = 64u32;
        let h = 48u32;
        let th = 14.0_f64.to_radians();
        let (st, ct) = th.sin_cos();
        let mut xs = Vec::with_capacity((w * h) as usize);
        let mut ys = Vec::with_capacity((w * h) as usize);
        for r in 0..h {
            for c in 0..w {
                let u = c as f64;
                let v = r as f64;
                // 20° longitude span across 63 intervals, rotated + gentle sinusoidal curvature.
                let lx = u * (20.0 / 63.0) + 0.08 * (v * 0.14).sin();
                let ly = v * (14.0 / 47.0) + 0.06 * (u * 0.11).cos();
                let raw_lon = 170.0 + lx * ct - ly * st;
                let lat = -5.0 + lx * st + ly * ct;
                let lon = normalize_geographic_lon(raw_lon).unwrap();
                xs.push(lon);
                ys.push(lat);
            }
        }
        let g = CurvilinearGrid2D::new("lon", "lat", w, h, xs, ys, true).unwrap();
        assert!(g.crosses_antimeridian);

        let total_patches = g.patches.len();
        let declined_patches = g.patches.iter().filter(|p| p.may_overlap).count();
        let certified_patches = total_patches - declined_patches;
        let tangent_patches = g.patches.iter().filter(|p| p.use_tangent).count();
        assert_eq!(total_patches, 12);
        assert_eq!(tangent_patches, 0);
        assert_eq!(certified_patches, 12);
        assert_eq!(declined_patches, 0);

        // Two separate coherent cursor scans: one in [-180, 180] (stepping directly across the
        // +180°/-180° discontinuity) and one in [0, 360] (stepping smoothly across 180°).
        let mut cursor_neg180 = CurvilinearCursor::new();
        let mut cursor_0_360 = CurvilinearCursor::new();
        let mut east_count = 0usize;
        let mut west_count = 0usize;
        for iy in 1..(h - 2) {
            for ix in 1..(w - 2) {
                let col = ix as f64 + 0.41;
                let row = iy as f64 + 0.59;
                let (lon_raw, lat) = g.pixel_to_crs(col, row);
                let lon_neg180 = normalize_geographic_lon(lon_raw).unwrap();
                let lon_0_360 = lon_neg180.rem_euclid(360.0);
                if lon_neg180 > 0.0 {
                    east_count += 1;
                } else {
                    west_count += 1;
                }
                for (qlon, cursor) in [
                    (lon_neg180, &mut cursor_neg180),
                    (lon_0_360, &mut cursor_0_360),
                ] {
                    let ref_px = g
                        .crs_to_pixel(qlon, lat)
                        .unwrap_or_else(|| panic!("antimeridian ref miss at ({col}, {row}) qlon={qlon}"));
                    let cur_px = g
                        .crs_to_pixel_with_cursor(qlon, lat, cursor)
                        .unwrap_or_else(|| panic!("antimeridian cursor miss at ({col}, {row}) qlon={qlon}"));
                    let ref_err = (ref_px.0 - col).hypot(ref_px.1 - row);
                    let cur_err = (cur_px.0 - col).hypot(cur_px.1 - row);
                    let diff = (ref_px.0 - cur_px.0).hypot(ref_px.1 - cur_px.1);
                    assert!(
                        ref_err < 1e-4,
                        "antimeridian ref error {ref_err:.2e} px at ({col}, {row}) qlon={qlon}"
                    );
                    assert!(
                        cur_err < 1e-4,
                        "antimeridian cursor error {cur_err:.2e} px at ({col}, {row}) qlon={qlon}"
                    );
                    assert!(
                        diff < 1e-6,
                        "antimeridian cursor/BVH mismatch {diff:.2e} px at ({col}, {row}) qlon={qlon}"
                    );
                }
            }
        }
        assert!(east_count > 100 && west_count > 100);

        // Opposite hemisphere (Prime Meridian) must never snap onto the Pacific swath.
        assert!(g.crs_to_pixel(0.0, 2.0).is_none());
        assert!(g.crs_to_pixel_with_cursor(0.0, 2.0, &mut cursor_neg180).is_none());
        assert!(g.crs_to_pixel_with_cursor(0.0, 2.0, &mut cursor_0_360).is_none());
    }
}
