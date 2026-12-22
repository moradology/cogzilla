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

use cogzilla_proj::edge_bounds::walk_edge_bounds;
use cogzilla_proj::{CrsModel, normalize_geographic_lon, unwrap_lon_near};

use crate::ZarrError;

const PATCH_DIM: usize = 16;
const MAX_NEWTON_ITERS: usize = 16;

type Domain = [f64; 4];
const UNIT: Domain = [0.0, 0.0, 1.0, 1.0];
type Basis = ([f64; 3], [f64; 3]);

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
    // Wide or spherical patch: use the 3D BVH for geographic rejection.
    use_tangent: bool,
    /// `true` if this patch has a local fold/Jacobian sign flip, invalid/NaN quads, or its AABB
    /// overlaps another patch (e.g. MODIS/VIIRS bowtie overlap or NaN-torn seam). When `false`,
    /// an interior `in_unit` quad hit is guaranteed unique and coherent warm-start returns in O(1).
    may_overlap: bool,
    /// `[min_x, min_y, max_x, max_y]` in local unwrapped coords (padded for boundary half-cell).
    aabb_2d: [f64; 4],
    /// `[min_sx, min_sy, min_sz, max_sx, max_sy, max_sz]` on unit sphere (when `is_geographic`).
    aabb_3d: [f64; 6],
    /// Bounds of the center quads, excluding boundary half-cells, for overlap checks.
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
                detail: format!(
                    "2D curvilinear grid requires at least 2x2 cells, got {width}x{height}"
                ),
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
            let valid =
                x.is_finite() && y.is_finite() && (!is_geographic || y.abs() <= 90.0 + 1e-6);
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
                    min_raw_lon = min_raw_lon
                        .min(xs[i00])
                        .min(xs[i10])
                        .min(xs[i01])
                        .min(xs[i11]);
                    max_raw_lon = max_raw_lon
                        .max(xs[i00])
                        .max(xs[i10])
                        .max(xs[i01])
                        .max(xs[i11]);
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
        // (2) non-neighbor quads within the patch have disjoint bounds,
        // (3) 8-connected neighbor patches are present and share the same orientation, and
        // (4) zero BVH tight-AABB overlap with any non-adjacent patch or any patch containing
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
        let (bounds, crosses_antimeridian) =
            compute_outer_bounds(&patches, is_geographic, lon_0_360);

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
        self.view().valid(ix, iy)
    }

    fn view(&self) -> CurvilinearGridView<'_> {
        CurvilinearGridView {
            w: self.width as usize,
            qw: self.width as usize - 1,
            qh: self.height as usize - 1,
            xs: &self.xs,
            ys: &self.ys,
            valid_quads: &self.valid_quads,
            is_geographic: self.is_geographic,
        }
    }

    /// Evaluate forward bilinear coordinate `(x, y)` at fractional pixel `(col, row)` where
    /// `(0.5, 0.5)` is the center of pixel `(0, 0)`. Returns NaNs outside the grid footprint.
    pub fn pixel_to_crs(&self, col: f64, row: f64) -> (f64, f64) {
        if !(0.0..=f64::from(self.width)).contains(&col)
            || !(0.0..=f64::from(self.height)).contains(&row)
        {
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
            if (u - cx as f64).abs() <= 0.5 && (v - cy as f64).abs() <= 0.5 {
                let idx = cy * w + cx;
                return (self.xs[idx], self.ys[idx]);
            }
            return (f64::NAN, f64::NAN);
        };

        let s = u - (ix as f64);
        let t = v - (iy as f64);
        self.view().quad(ix, iy).forward(s, t)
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

    fn find_nearest_valid_quad(
        &self,
        ix0: usize,
        iy0: usize,
        u: f64,
        v: f64,
    ) -> Option<(usize, usize)> {
        let mut best: Option<(f64, usize, usize)> = None;
        for dy in -1isize..=1 {
            for dx in -1isize..=1 {
                let nx = ix0 as isize + dx;
                let ny = iy0 as isize + dy;
                if self.quad_is_valid(nx, ny) {
                    let s = u - (nx as f64);
                    let t = v - (ny as f64);
                    if (-0.5..=1.5).contains(&s) && (-0.5..=1.5).contains(&t) {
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
            let mut spherical_query = None;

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

                let view = self.view();
                let quad = view.quad(ix_u, iy_u);
                let Some((s, t, res_sq, scale)) = quad.inverse(
                    sx,
                    sy,
                    self.is_geographic,
                    &mut spherical_query,
                    view.domain(ix_u, iy_u),
                    false,
                ) else {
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
                    self.search_patch_leaf(leaf, sx, sy, &mut best);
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

    fn search_patch_leaf(&self, leaf: &PatchLeaf, sx: f64, sy: f64, best: &mut Option<QuadHit>) {
        let qw = (self.width - 1) as usize;
        let view = self.view();
        let mut spherical_query = None;

        for iy in leaf.py0 as usize..leaf.py1 as usize {
            for ix in leaf.px0 as usize..leaf.px1 as usize {
                if self.valid_quads[iy * qw + ix] == 0 {
                    continue;
                }
                let domain = view.domain(ix, iy);
                let Some((s, t, res_sq, scale)) = view.quad(ix, iy).inverse(
                    sx,
                    sy,
                    self.is_geographic,
                    &mut spherical_query,
                    domain,
                    true,
                ) else {
                    continue;
                };

                // Strict post-check residual verification: < 1e-4 px equivalent in CRS space
                let tol_sq = (1e-4_f64 * 1e-4_f64) * scale;
                if res_sq > tol_sq {
                    continue;
                }

                // Enforce [0, 1]^2 for interior quads, and outer boundary extrapolation only on
                // genuinely boundary sides.
                let bounded_s = s.clamp(domain[0], domain[2]);
                let bounded_t = t.clamp(domain[1], domain[3]);
                // A root on a half-cell edge may round just outside the domain.
                if (bounded_s - s).abs().max((bounded_t - t).abs()) > 1e-10 {
                    continue;
                }

                let (s, t) = (bounded_s, bounded_t);
                let in_unit = point_in_aabb2(s, t, &UNIT);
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

    /// Return conservative half-open covering pixel bounds `[x0, y0, x1, y1]`
    /// (`[x0..x1) × [y0..y1)`) for a CRS bbox by traversing the BVH over `16×16` patches.
    ///
    /// Prefer [`Self::covering_pixel_window_for_crs_bbox`] for a typed
    /// [`cogzilla_raster::PixelWindow`].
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

    /// Return the checked half-open covering [`cogzilla_raster::PixelWindow`] for a CRS bbox.
    #[inline]
    pub fn covering_pixel_window_for_crs_bbox(
        &self,
        min_x: f64,
        min_y: f64,
        max_x: f64,
        max_y: f64,
    ) -> Option<cogzilla_raster::PixelWindow> {
        self.covering_pixel_bounds_for_crs_bbox(min_x, min_y, max_x, max_y)
            .and_then(cogzilla_raster::PixelWindow::from_xy_bounds)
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
                (sx.is_finite() && sy.is_finite()).then(|| crs.to_lonlat_deg_raw(sx, sy))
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
        let [p00, p10, p01, _] = self.view().corners(ix, iy);
        crs.ground_resolution_m(p00.into(), p10.into(), p01.into())
            .unwrap_or(0.0)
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

/// A quad chooses its interpolation space once from its own unwrapped vertices.
enum Quad {
    Planar([[f64; 2]; 4]),
    Spherical([[f64; 3]; 4], f64),
}

fn bilinear<const N: usize>(p: &[[f64; N]; 4], s: f64, t: f64) -> [f64; N] {
    std::array::from_fn(|k| {
        (1.0 - t) * ((1.0 - s) * p[0][k] + s * p[1][k]) + t * ((1.0 - s) * p[2][k] + s * p[3][k])
    })
}

fn domain_corners<const N: usize>(p: &[[f64; N]; 4], d: Domain) -> [[f64; N]; 4] {
    if d == UNIT {
        return *p;
    }
    [[d[0], d[1]], [d[2], d[1]], [d[0], d[3]], [d[2], d[3]]].map(|[s, t]| bilinear(p, s, t))
}

fn limits<const N: usize>(p: &[[f64; N]; 4], k: usize) -> (f64, f64) {
    p.iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
            (lo.min(v[k]), hi.max(v[k]))
        })
}

fn planar_bounds(p: &[[f64; 2]; 4]) -> [f64; 4] {
    let (x0, x1) = limits(p, 0);
    let (y0, y1) = limits(p, 1);
    [x0, y0, x1, y1]
}

impl Quad {
    fn forward(&self, s: f64, t: f64) -> (f64, f64) {
        match self {
            Self::Planar(p) => bilinear(p, s, t).into(),
            Self::Spherical(p, lon) => unit_to_lonlat(bilinear(p, s, t), *lon),
        }
    }

    fn inverse(
        &self,
        sx: f64,
        sy: f64,
        geo: bool,
        query: &mut Option<([f64; 3], Basis)>,
        domain: Domain,
        reject_outside: bool,
    ) -> Option<(f64, f64, f64, f64)> {
        let (p, x, y) = match self {
            Self::Planar(p) => (*p, unwrap_lon_near_if(sx, p[0][0], geo), sy),
            Self::Spherical(p, _) => {
                let (_, (east, north)) = query.get_or_insert_with(|| {
                    let u = lonlat_to_unit(sx, sy);
                    (u, tangent_basis_at_point(&u))
                });
                (p.map(|u| [dot3(&u, east), dot3(&u, north)]), 0.0, 0.0)
            }
        };
        if reject_outside {
            let b = planar_bounds(&domain_corners(&p, domain));
            // Allow roundoff from interpolation, unwrapping and tangent projection.
            let eps = 32.0 * f64::EPSILON * b.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
            if x < b[0] - eps || y < b[1] - eps || x > b[2] + eps || y > b[3] + eps {
                return None;
            }
        }
        let hit = solve_bilinear_quad(p, x, y, domain)?;
        if let Self::Spherical(u, _) = self
            && dot3(&bilinear(u, hit.0, hit.1), &query.as_ref()?.0) <= 0.0
        {
            return None; // Tangent projection also has a zero at the antipode.
        }
        Some(hit)
    }

    /// Bound the full parameter rectangle, including its half-cell extrapolation.
    fn bounds(&self, d: Domain, geo: bool) -> ([f64; 4], [f64; 6]) {
        match self {
            Self::Planar(p) => {
                let b = planar_bounds(&domain_corners(p, d));
                let xyz = if geo {
                    sphere_aabb_for_lonlat_bbox(b[0], b[1], b[2], b[3])
                } else {
                    [b[0], b[1], 0.0, b[2], b[3], 0.0]
                };
                (b, xyz)
            }
            Self::Spherical(p, lon) => {
                // Before normalization every vector component is bilinear and hence
                // bounded by its four corners. Latitude is atan2(z, hypot(x, y)).
                let v = domain_corners(p, d);
                let ranges = [limits(&v, 0), limits(&v, 1), limits(&v, 2)];
                let near = ranges.map(|(lo, hi)| 0.0_f64.clamp(lo, hi));
                let far = ranges.map(|(lo, hi)| lo.abs().max(hi.abs()));
                let r_min = near[0].hypot(near[1]);
                let r_max = far[0].hypot(far[1]);
                let (z0, z1) = ranges[2];
                let south = z0.atan2(if z0 < 0.0 { r_min } else { r_max }).to_degrees();
                let north = z1.atan2(if z1 > 0.0 { r_min } else { r_max }).to_degrees();
                // A sector narrower than a half-plane contains all convex combinations
                // of the four horizontal vectors. Otherwise the domain may contain a pole.
                let angles = v.map(|[x, y, _]| [unwrap_lon_near(y.atan2(x).to_degrees(), *lon)]);
                let (mut west, mut east) = limits(&angles, 0);
                if east - west >= 180.0 || v.iter().any(|u| u[0] == 0.0 && u[1] == 0.0) {
                    (west, east) = (*lon - 180.0, *lon + 180.0);
                }
                let n_min = r_min.hypot(near[2]);
                let n_max = r_max.hypot(far[2]);
                let mut xyz = [-1., -1., -1., 1., 1., 1.];
                if n_min > 0.0 {
                    for (k, (lo, hi)) in ranges.into_iter().enumerate() {
                        xyz[k] = (lo / if lo < 0.0 { n_min } else { n_max } - 1e-14).max(-1.0);
                        xyz[k + 3] = (hi / if hi > 0.0 { n_min } else { n_max } + 1e-14).min(1.0);
                    }
                }
                ([west, south, east, north], xyz)
            }
        }
    }
}

/// Damped Newton-Raphson / Levenberg-Marquardt solver for bilinear quad inversion:
/// `F(s, t) = P00 + A*s + B*t + C*s*t == (qx, qy)`.
/// Returns `Some((s, t, residual_sq, scale))`.
fn solve_bilinear_quad(
    [p00, p10, p01, p11]: [[f64; 2]; 4],
    qx: f64,
    qy: f64,
    domain: Domain,
) -> Option<(f64, f64, f64, f64)> {
    let ax = p10[0] - p00[0];
    let ay = p10[1] - p00[1];
    let bx = p01[0] - p00[0];
    let by = p01[1] - p00[1];
    let cx = p11[0] - p10[0] - p01[0] + p00[0];
    let cy = p11[1] - p10[1] - p01[1] + p00[1];

    let scale = (ax * ax + ay * ay).max(bx * bx + by * by).max(1e-24);
    let conv_sq = 1e-22 * scale;
    let det_guard = 1e-18 * scale;

    let eval_res = |s: f64, t: f64| -> (f64, f64, f64) {
        let rx = p00[0] + ax * s + bx * t + cx * s * t - qx;
        let ry = p00[1] + ay * s + by * t + cy * s * t - qy;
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
    if final_res_sq > conv_sq {
        // Eliminate t with cross(Q - A*s, B + C*s) = 0, Q = query - P00.
        let (dx, dy) = (qx - p00[0], qy - p00[1]);
        let a = ay * cx - ax * cy;
        let b = dx * cy - dy * cx - ax * by + ay * bx;
        let c = dx * by - dy * bx;
        let disc = b.mul_add(b, -4.0 * a * c);
        if disc >= 0.0 {
            let q = -0.5 * (b + disc.sqrt().copysign(b));
            let roots = if a == 0.0 {
                [-c / b; 2]
            } else if q == 0.0 {
                [-b / (2.0 * a); 2]
            } else {
                [q / a, c / q]
            };
            // Prefer a center-quad root over a boundary extrapolation.
            let mut best = None;
            for s in roots {
                let (ux, uy) = (bx + cx * s, by + cy * s);
                let t = if ux.abs() > uy.abs() {
                    (dx - ax * s) / ux
                } else if uy != 0.0 {
                    (dy - ay * s) / uy
                } else {
                    0.5
                };
                let (_, _, res) = eval_res(s, t);
                if point_in_aabb2(s, t, &domain) && res <= conv_sq {
                    best = Some((s, t, res, scale));
                    if point_in_aabb2(s, t, &UNIT) {
                        break;
                    }
                }
            }
            if best.is_some() {
                return best;
            }
        }
    }
    final_res_sq
        .is_finite()
        .then_some((s, t, final_res_sq, scale))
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

impl CurvilinearGridView<'_> {
    fn valid(&self, ix: isize, iy: isize) -> bool {
        let (x, y) = (ix as usize, iy as usize);
        x < self.qw && y < self.qh && self.valid_quads[y * self.qw + x] != 0
    }

    fn domain(&self, ix: usize, iy: usize) -> Domain {
        let (x, y) = (ix as isize, iy as isize);
        [
            if self.valid(x - 1, y) { 0.0 } else { -0.5 },
            if self.valid(x, y - 1) { 0.0 } else { -0.5 },
            if self.valid(x + 1, y) { 1.0 } else { 1.5 },
            if self.valid(x, y + 1) { 1.0 } else { 1.5 },
        ]
    }

    fn corners(&self, ix: usize, iy: usize) -> [[f64; 2]; 4] {
        let i = iy * self.w + ix;
        [i, i + 1, i + self.w, i + self.w + 1].map(|j| [self.xs[j], self.ys[j]])
    }

    fn quad(&self, ix: usize, iy: usize) -> Quad {
        let mut p = self.corners(ix, iy);
        if self.is_geographic {
            let lon = p[0][0];
            for v in &mut p[1..] {
                v[0] = unwrap_lon_near(v[0], lon);
            }
            let (lo, hi) = limits(&p, 0);
            if hi - lo > 90.0 || p.iter().any(|v| v[1].abs() > 80.0) {
                return Quad::Spherical(p.map(|[x, y]| lonlat_to_unit(x, y)), lon);
            }
        }
        Quad::Planar(p)
    }
}

fn union_bounds<const N: usize>(a: &mut [f64; N], b: [f64; N]) {
    for k in 0..N / 2 {
        a[k] = a[k].min(b[k]);
        a[k + N / 2] = a[k + N / 2].max(b[k + N / 2]);
    }
}

fn build_patch_leaf(
    grid: &CurvilinearGridView<'_>,
    px0: usize,
    py0: usize,
    px1: usize,
    py1: usize,
) -> Option<PatchLeaf> {
    let mut ref_lon = None;
    let mut tight_2d = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    let mut tight_3d = [f64::INFINITY; 6];
    tight_3d[3..].fill(f64::NEG_INFINITY);
    let (mut aabb_2d, mut aabb_3d) = (tight_2d, tight_3d);
    let mut use_tangent = false;
    let mut boxes = Vec::with_capacity((px1 - px0) * (py1 - py0));
    for iy in py0..py1 {
        for ix in px0..px1 {
            if !grid.valid(ix as isize, iy as isize) {
                continue;
            }
            let quad = grid.quad(ix, iy);
            use_tangent |= matches!(quad, Quad::Spherical(..));
            let lon = grid.xs[iy * grid.w + ix];
            let shift =
                unwrap_lon_near_if(lon, *ref_lon.get_or_insert(lon), grid.is_geographic) - lon;
            let bounds = |domain| {
                let (mut b, xyz) = quad.bounds(domain, grid.is_geographic);
                b[0] += shift;
                b[2] += shift;
                (b, xyz)
            };
            let (b, xyz) = bounds(UNIT);
            boxes.push((ix, iy, xyz, b));
            union_bounds(&mut tight_2d, b);
            union_bounds(&mut tight_3d, xyz);
            let domain = grid.domain(ix, iy);
            let (b, xyz) = if domain == UNIT {
                (b, xyz)
            } else {
                bounds(domain)
            };
            union_bounds(&mut aabb_2d, b);
            union_bounds(&mut aabb_3d, xyz);
        }
    }
    let ref_lon = ref_lon?;
    // Sweep unextrapolated quad boxes. Neighbors share vertices by construction.
    boxes.sort_unstable_by(|a, b| a.2[0].total_cmp(&b.2[0]));
    let may_overlap = boxes.iter().enumerate().any(|(i, (x, y, a, a2))| {
        boxes[i + 1..]
            .iter()
            .take_while(|(_, _, b, _)| b[0] <= a[3])
            .any(|(xx, yy, b, b2)| {
                (x.abs_diff(*xx) > 1 || y.abs_diff(*yy) > 1)
                    && aabb3_intersects(a, b)
                    && (!grid.is_geographic || {
                        let center = b2[0].midpoint(b2[2]);
                        let shift = unwrap_lon_near(center, a2[0].midpoint(a2[2])) - center;
                        aabb2_intersects(b2[0] + shift, b2[1], b2[2] + shift, b2[3], a2)
                    })
            })
    });
    Some(PatchLeaf {
        px0: px0 as u32,
        py0: py0 as u32,
        px1: px1 as u32,
        py1: py1 as u32,
        ref_lon,
        use_tangent: use_tangent || (grid.is_geographic && tight_2d[2] - tight_2d[0] > 90.0),
        may_overlap,
        aabb_2d,
        aabb_3d,
        tight_2d,
        tight_3d,
        centroid_2d: std::array::from_fn(|k| tight_2d[k].midpoint(tight_2d[k + 2])),
        centroid_3d: std::array::from_fn(|k| tight_3d[k].midpoint(tight_3d[k + 3])),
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
        qw,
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
                let dets = match grid.quad(ix, iy) {
                    Quad::Spherical([u00, u10, u01, u11], _) => {
                        let sub3 =
                            |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
                        let cross3 = |a: &[f64; 3], b: &[f64; 3]| {
                            [
                                a[1] * b[2] - a[2] * b[1],
                                a[2] * b[0] - a[0] * b[2],
                                a[0] * b[1] - a[1] * b[0],
                            ]
                        };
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
                    }
                    Quad::Planar([c00, c10, c01, c11]) => {
                        let e01x = c10[0] - c00[0];
                        let e01y = c10[1] - c00[1];
                        let e02x = c01[0] - c00[0];
                        let e02y = c01[1] - c00[1];
                        let e13x = c11[0] - c10[0];
                        let e13y = c11[1] - c10[1];
                        let e23x = c11[0] - c01[0];
                        let e23y = c11[1] - c01[1];
                        [
                            e01x * e02y - e01y * e02x,
                            e01x * e13y - e01y * e13x,
                            e23x * e02y - e23y * e02x,
                            e23x * e13y - e23y * e13x,
                        ]
                    }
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
                    let max_3d_span =
                        |b: &[f64; 6]| (b[3] - b[0]).max(b[4] - b[1]).max(b[5] - b[2]);
                    let wraps_globe = is_geographic
                        && (max_3d_span(&a3) > 1.5
                            || max_3d_span(&patches[q].tight_3d) > 1.5
                            || (!patches[p_idx].use_tangent
                                && !patches[q].use_tangent
                                && ((patches[p_idx].tight_2d[2] - patches[p_idx].tight_2d[0])
                                    > 120.0
                                    || (patches[q].tight_2d[2] - patches[q].tight_2d[0]) > 120.0)));
                    if wraps_globe
                        || gx_a.abs_diff(gx_b) > 1
                        || gy_a.abs_diff(gy_b) > 1
                        || has_invalid[q]
                    {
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
        indices.sort_by(|&a, &b| {
            patches[a].centroid_3d[axis].total_cmp(&patches[b].centroid_3d[axis])
        });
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
        indices.sort_by(|&a, &b| {
            patches[a].centroid_2d[axis].total_cmp(&patches[b].centroid_2d[axis])
        });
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
    patches: &[PatchLeaf],
    is_geographic: bool,
    lon_0_360: bool,
) -> ([f64; 4], bool) {
    let first = &patches[0];
    let mut bounds = first.aabb_2d;
    for patch in &patches[1..] {
        let mut b = patch.aabb_2d;
        let shift = unwrap_lon_near_if(patch.ref_lon, first.ref_lon, is_geographic) - patch.ref_lon;
        b[0] += shift;
        b[2] += shift;
        union_bounds(&mut bounds, b);
    }
    let [min_x, mut min_y, max_x, mut max_y] = bounds;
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
    let lat = u[2].atan2(u[0].hypot(u[1])).to_degrees();
    let lon = u[1].atan2(u[0]).to_degrees();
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
    p[0] >= b[0] && p[0] <= b[3] && p[1] >= b[1] && p[1] <= b[4] && p[2] >= b[2] && p[2] <= b[5]
}

#[inline]
fn aabb2_intersects(min_x: f64, min_y: f64, max_x: f64, max_y: f64, b: &[f64; 4]) -> bool {
    max_x >= b[0] && min_x <= b[2] && max_y >= b[1] && min_y <= b[3]
}

#[inline]
fn aabb3_intersects(a: &[f64; 6], b: &[f64; 6]) -> bool {
    a[3] >= b[0] && a[0] <= b[3] && a[4] >= b[1] && a[1] <= b[4] && a[5] >= b[2] && a[2] <= b[5]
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

    let min_x = if cos_min < 0.0 {
        r_max * cos_min
    } else {
        r_min * cos_min
    };
    let max_x = if cos_max > 0.0 {
        r_max * cos_max
    } else {
        r_min * cos_max
    };
    let min_y = if sin_min < 0.0 {
        r_max * sin_min
    } else {
        r_min * sin_min
    };
    let max_y = if sin_max > 0.0 {
        r_max * sin_max
    } else {
        r_min * sin_max
    };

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
mod tests;
