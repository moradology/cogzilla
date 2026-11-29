//! Local hillslope hydrology & flow-routing DEM kernels (`twi`, `spi`, `d8_flow`, `d_inf`).
//!
//! Operates on an `(h + 2*halo) × (w + 2*halo)` padded elevation grid conditioned in-place with:
//! 1. Barnes (2014) two-queue Priority-Flood (`BinaryHeap` + `VecDeque` `PitQueue`) using
//!    IEEE-754 `f32::next_up` $\epsilon$-gradient progression, seeded simultaneously from all
//!    finite outer-halo perimeter cells and all finite cells 8-adjacent to `NaN` sinks.
//! 2. Exact Tarboton (1997) Table 1 anisotropic 8-facet D-infinity flow angles & weights,
//!    Quinn et al. (1991) MFD weights, or steepest-descent D8 flow routing (`esri` / `tau_dem`).
//! 3. $O(M)$ descending-elevation topological flow accumulation weighted by physical cell area
//!    `dx_m * dy_m` and anisotropic contour width `max(dy_m |cos θ|, dx_m |sin θ|)`.

use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, VecDeque};
use std::f64::consts::{FRAC_PI_2, TAU};

use cogzilla_raster::{D8Convention, DemAlgorithm, FlowMethod};

/// Explicit working-memory budget (`384 MiB`) for `/bbox` and `/zarr` hydrology requests so
/// pathological large-grid + `halo=128` allocations return `400 Bad Request` cleanly instead of OOMing.
pub const MAX_HYDROLOGY_BYTES: usize = 384 * 1024 * 1024;

/// Estimated working-memory footprint in bytes for hydrology conditioning + accumulation on an
/// `(w + 2*halo) × (h + 2*halo)` grid (`elev` + `visited` bitset + `order` + `acc` + `out`).
#[inline]
pub const fn hydrology_working_bytes(w: usize, h: usize, halo: usize) -> Option<usize> {
    let Some(pad2) = halo.checked_mul(2) else {
        return None;
    };
    let (Some(rw), Some(rh)) = (w.checked_add(pad2), h.checked_add(pad2)) else {
        return None;
    };
    let Some(m) = rw.checked_mul(rh) else {
        return None;
    };
    let Some(out_cells) = w.checked_mul(h) else {
        return None;
    };
    // elev (4B) + order (4B) + acc (4B) = 12B per padded cell + bitset (~0.125B) + output (4B/interior cell).
    let Some(padded_bytes) = m.checked_mul(12) else {
        return None;
    };
    let bitset_bytes = m.div_ceil(64).saturating_mul(8);
    let Some(out_bytes) = out_cells.checked_mul(4) else {
        return None;
    };
    let Some(sum1) = padded_bytes.checked_add(bitset_bytes) else {
        return None;
    };
    sum1.checked_add(out_bytes)
}

/// 8-neighbor `(dc, dr)` offsets in `(col, row)` where `col` increases East and `row` increases South.
const NEIGHBORS_8: [(isize, isize); 8] = [
    (1, 0),   // E
    (1, -1),  // NE
    (0, -1),  // N
    (-1, -1), // NW
    (-1, 0),  // W
    (-1, 1),  // SW
    (0, 1),   // S
    (1, 1),   // SE
];

#[derive(Clone, Copy)]
struct HeapCell {
    z: f32,
    idx: u32,
}

impl PartialEq for HeapCell {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.idx == other.idx && self.z.to_bits() == other.z.to_bits()
    }
}

impl Eq for HeapCell {}

impl PartialOrd for HeapCell {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapCell {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.z.total_cmp(&other.z).then_with(|| self.idx.cmp(&other.idx))
    }
}

#[inline(always)]
fn is_visited(bits: &[u64], idx: usize) -> bool {
    (bits[idx >> 6] & (1u64 << (idx & 63))) != 0
}

#[inline(always)]
fn set_visited(bits: &mut [u64], idx: usize) {
    bits[idx >> 6] |= 1u64 << (idx & 63);
}

/// Condition an `rw × rh` elevation grid in-place using Barnes (2014) Priority-Flood + `PitQueue`
/// with strictly monotonic IEEE-754 `f32::next_up` $\epsilon$-gradient depression filling.
///
/// Seeds simultaneously from:
/// - every finite cell on the outer `(rw, rh)` perimeter, and
/// - every finite cell that has at least one non-finite (`NaN` / `±Inf`) 8-neighbor,
///   so coastlines, lakes, and raster footprints drain directly into `NaN` sinks without damming.
///
/// Returns the descending-elevation topological index order (`Vec<u32>`) over all finite cells,
/// guaranteeing that any downhill step `u -> v` (`elev[v] < elev[u]`) visits `u` before `v`.
pub fn priority_flood_epsilon(elev: &mut [f32], rw: usize, rh: usize) -> Vec<u32> {
    if rw == 0 || rh == 0 {
        return Vec::new();
    }
    let total = rw * rh;
    let elev = &mut elev[..total];
    let mut visited = vec![0u64; total.div_ceil(64)];
    let mut open: BinaryHeap<Reverse<HeapCell>> = BinaryHeap::new();
    let mut pit_queue: VecDeque<u32> = VecDeque::new();
    let mut finite_count = 0usize;

    for (idx, &z) in elev.iter().enumerate() {
        if !z.is_finite() {
            set_visited(&mut visited, idx);
        } else {
            finite_count += 1;
        }
    }
    if finite_count == 0 {
        return Vec::new();
    }

    for y in 0..rh {
        let on_y_edge = y == 0 || y + 1 == rh;
        let row_off = y * rw;
        for x in 0..rw {
            let idx = row_off + x;
            if is_visited(&visited, idx) {
                continue;
            }
            let on_edge = on_y_edge || x == 0 || x + 1 == rw;
            let mut touches_nan = false;
            if !on_edge {
                for (dc, dr) in NEIGHBORS_8 {
                    let nx = (x as isize + dc) as usize;
                    let ny = (y as isize + dr) as usize;
                    if !elev[ny * rw + nx].is_finite() {
                        touches_nan = true;
                        break;
                    }
                }
            }
            if on_edge || touches_nan {
                set_visited(&mut visited, idx);
                open.push(Reverse(HeapCell {
                    z: elev[idx],
                    idx: idx as u32,
                }));
            }
        }
    }

    let mut order = Vec::with_capacity(finite_count);
    while !open.is_empty() || !pit_queue.is_empty() {
        let cur_idx = match (pit_queue.front(), open.peek()) {
            (Some(&pit_idx), Some(Reverse(top))) if elev[pit_idx as usize] <= top.z => {
                pit_queue.pop_front();
                pit_idx as usize
            }
            (Some(&pit_idx), None) => {
                pit_queue.pop_front();
                pit_idx as usize
            }
            _ => open.pop().unwrap().0.idx as usize,
        };
        order.push(cur_idx as u32);
        let z_cur = elev[cur_idx];
        let cx = cur_idx % rw;
        let cy = cur_idx / rw;

        for (dc, dr) in NEIGHBORS_8 {
            let nx = cx as isize + dc;
            let ny = cy as isize + dr;
            if nx < 0 || ny < 0 || nx >= rw as isize || ny >= rh as isize {
                continue;
            }
            let n_idx = (ny as usize) * rw + (nx as usize);
            if is_visited(&visited, n_idx) {
                continue;
            }
            set_visited(&mut visited, n_idx);
            let z_n = elev[n_idx];
            if z_n <= z_cur {
                let next_z = z_cur.next_up();
                let z_eps = if next_z.is_finite() { next_z } else { z_cur };
                elev[n_idx] = z_eps;
                let pit_sorted = pit_queue
                    .back()
                    .is_none_or(|&back| elev[back as usize] <= z_eps);
                let below_heap = open.peek().is_none_or(|Reverse(top)| z_eps <= top.z);
                if pit_sorted && below_heap {
                    pit_queue.push_back(n_idx as u32);
                } else {
                    open.push(Reverse(HeapCell {
                        z: z_eps,
                        idx: n_idx as u32,
                    }));
                }
            } else {
                open.push(Reverse(HeapCell {
                    z: z_n,
                    idx: n_idx as u32,
                }));
            }
        }
    }

    order.reverse();
    order
}

/// Result of evaluating local steepest-descent D8 routing at cell `(x, y)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct D8Step {
    /// Column offset in `{-1, 0, 1}` (East = `+1`).
    pub dc: isize,
    /// Row offset in `{-1, 0, 1}` (South = `+1`).
    pub dr: isize,
    /// Steepest downhill slope `tan(beta) > 0`.
    pub slope: f64,
    /// Effective contour width perpendicular to the chosen D8 link (`m`).
    pub contour_width_m: f64,
    /// ESRI power-of-two flow code (`1, 2, 4, 8, 16, 32, 64, 128`).
    pub esri_code: u8,
    /// TauDEM `1..=8` flow code counter-clockwise from East.
    pub tau_dem_code: u8,
}

/// Evaluate local steepest-descent D8 flow direction on an `rw × rh` grid with ground-metre
/// cell spacings `(dx_m, dy_m)`. Returns `None` if `(x, y)` is non-finite or has no strictly
/// downhill finite neighbor (pit/outlet).
#[inline]
pub fn d8_steepest(
    elev: &[f32],
    rw: usize,
    rh: usize,
    x: usize,
    y: usize,
    dx_m: f64,
    dy_m: f64,
) -> Option<D8Step> {
    let e0 = elev[y * rw + x];
    if !e0.is_finite() {
        return None;
    }
    let e0 = e0 as f64;
    let diag_d = dx_m.hypot(dy_m);
    let diag_w = (dx_m * dy_m) / diag_d;
    // (dc, dr, step_dist, contour_width, esri_code, tau_dem_code)
    let dirs: [(isize, isize, f64, f64, u8, u8); 8] = [
        (1, 0, dx_m, dy_m, 1, 1),       // E
        (1, -1, diag_d, diag_w, 128, 2), // NE
        (0, -1, dy_m, dx_m, 64, 3),      // N
        (-1, -1, diag_d, diag_w, 32, 4), // NW
        (-1, 0, dx_m, dy_m, 16, 5),      // W
        (-1, 1, diag_d, diag_w, 8, 6),   // SW
        (0, 1, dy_m, dx_m, 4, 7),        // S
        (1, 1, diag_d, diag_w, 2, 8),    // SE
    ];

    let mut best: Option<D8Step> = None;
    let mut best_s = 0.0_f64;
    for (dc, dr, dist, width, esri_code, tau_dem_code) in dirs {
        let nx = x as isize + dc;
        let ny = y as isize + dr;
        if nx < 0 || ny < 0 || nx >= rw as isize || ny >= rh as isize {
            continue;
        }
        let en = elev[(ny as usize) * rw + (nx as usize)];
        if !en.is_finite() {
            continue;
        }
        let s = (e0 - en as f64) / dist;
        if s > best_s {
            best_s = s;
            best = Some(D8Step {
                dc,
                dr,
                slope: s,
                contour_width_m: width,
                esri_code,
                tau_dem_code,
            });
        }
    }
    best
}

/// Result of Tarboton (1997) Table 1 anisotropic 8-facet D-infinity evaluation at cell `(x, y)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DInfFacet {
    /// Continuous flow angle `theta in [0, 2*pi)` radians counter-clockwise from East.
    pub angle_rad: f64,
    /// Steepest downhill slope `tan(beta) > 0`.
    pub slope: f64,
    /// Effective contour width `max(dy_m * |cos(theta)|, dx_m * |sin(theta)|)` (`m`).
    pub contour_width_m: f64,
    /// Cardinal neighbor offset `(dc1, dr1)` receiving `w1 = 1 - r / r_max`.
    pub n1: (isize, isize),
    pub w1: f64,
    /// Diagonal neighbor offset `(dc2, dr2)` receiving `w2 = r / r_max`.
    pub n2: (isize, isize),
    pub w2: f64,
}

#[inline(always)]
fn sample_finite(elev: &[f32], rw: usize, rh: usize, x: isize, y: isize) -> Option<f64> {
    if x < 0 || y < 0 || x >= rw as isize || y >= rh as isize {
        return None;
    }
    let v = elev[(y as usize) * rw + (x as usize)];
    v.is_finite().then_some(v as f64)
}

#[inline(always)]
fn contour_width_for_angle(theta: f64, dx_m: f64, dy_m: f64) -> f64 {
    let (sin_t, cos_t) = theta.sin_cos();
    (dy_m * cos_t.abs()).max(dx_m * sin_t.abs()).max(1e-9)
}

/// Evaluate Tarboton (1997) Table 1 anisotropic 8-facet D-infinity steepest-descent flow
/// direction and weights at cell `(x, y)` on an `rw × rh` grid with ground spacings `(dx_m, dy_m)`.
///
/// Returns `None` if `(x, y)` is non-finite or has no downhill finite facet/neighbor (flat/outlet).
pub fn d_inf_facet(
    elev: &[f32],
    rw: usize,
    rh: usize,
    x: usize,
    y: usize,
    dx_m: f64,
    dy_m: f64,
) -> Option<DInfFacet> {
    let e0 = elev[y * rw + x];
    if !e0.is_finite() {
        return None;
    }
    let e0 = e0 as f64;
    let xi = x as isize;
    let yi = y as isize;

    // Tarboton (1997) Table 1 facets k = 0..8: (e1_off, e2_off, d1, d2, a_c, a_f).
    let facets: [((isize, isize), (isize, isize), f64, f64, f64, f64); 8] = [
        ((1, 0), (1, -1), dx_m, dy_m, 0.0, 1.0),   // k=0: E, NE
        ((0, -1), (1, -1), dy_m, dx_m, 1.0, -1.0), // k=1: N, NE
        ((0, -1), (-1, -1), dy_m, dx_m, 1.0, 1.0), // k=2: N, NW
        ((-1, 0), (-1, -1), dx_m, dy_m, 2.0, -1.0), // k=3: W, NW
        ((-1, 0), (-1, 1), dx_m, dy_m, 2.0, 1.0),  // k=4: W, SW
        ((0, 1), (-1, 1), dy_m, dx_m, 3.0, -1.0),  // k=5: S, SW
        ((0, 1), (1, 1), dy_m, dx_m, 3.0, 1.0),    // k=6: S, SE
        ((1, 0), (1, 1), dx_m, dy_m, 4.0, -1.0),   // k=7: E, SE
    ];

    let mut best_s = 0.0_f64;
    let mut best: Option<DInfFacet> = None;

    for (n1, n2, d1, d2, ac, af) in facets {
        let Some(e1) = sample_finite(elev, rw, rh, xi + n1.0, yi + n1.1) else {
            continue;
        };
        let Some(e2) = sample_finite(elev, rw, rh, xi + n2.0, yi + n2.1) else {
            continue;
        };
        let s1 = (e0 - e1) / d1;
        let s2 = (e1 - e2) / d2;
        if s1 <= 0.0 && e0 - e2 <= 0.0 {
            continue;
        }
        let r_max = d2.atan2(d1);
        let r_raw = s2.atan2(s1);
        let (r, s, w1, w2) = if r_raw <= 0.0 {
            (0.0, s1, 1.0, 0.0)
        } else if r_raw >= r_max {
            (r_max, (e0 - e2) / d1.hypot(d2), 0.0, 1.0)
        } else {
            let w2 = (r_raw / r_max).clamp(0.0, 1.0);
            (r_raw, s1.hypot(s2), 1.0 - w2, w2)
        };
        if s > best_s {
            best_s = s;
            let mut theta = (af * r + ac * FRAC_PI_2).rem_euclid(TAU);
            if theta >= TAU || theta == -0.0 {
                theta = 0.0;
            }
            best = Some(DInfFacet {
                angle_rad: theta,
                slope: s,
                contour_width_m: contour_width_for_angle(theta, dx_m, dy_m),
                n1,
                w1,
                n2,
                w2,
            });
        }
    }

    if best.is_some() {
        return best;
    }

    // Coastal / NaN-mask edge fallback: if incomplete triangles skipped a single finite downhill
    // neighbor whose triangle partner was NaN, route directly along the steepest valid link.
    let mut fb_s = 0.0_f64;
    let mut fb: Option<DInfFacet> = None;
    for (dc, dr) in NEIGHBORS_8 {
        let Some(en) = sample_finite(elev, rw, rh, xi + dc, yi + dr) else {
            continue;
        };
        let dx = (dc as f64) * dx_m;
        let dy = -(dr as f64) * dy_m; // North (+y) is dr = -1
        let dist = dx.hypot(dy);
        let s = (e0 - en) / dist;
        if s > fb_s {
            fb_s = s;
            let mut theta = dy.atan2(dx).rem_euclid(TAU);
            if theta >= TAU || theta == -0.0 {
                theta = 0.0;
            }
            fb = Some(DInfFacet {
                angle_rad: theta,
                slope: s,
                contour_width_m: contour_width_for_angle(theta, dx_m, dy_m),
                n1: (dc, dr),
                w1: 1.0,
                n2: (dc, dr),
                w2: 0.0,
            });
        }
    }
    fb
}

/// Evaluate local hydrology / flow-routing algorithm (`Twi`, `Spi`, `D8Flow`, `DInf`) over a
/// read-only `(h + 2*halo) × (w + 2*halo)` padded elevation plane, returning the cropped `w × h`
/// interior output plane.
pub fn eval_hydrology_plane(
    elev: &[f32],
    w: usize,
    h: usize,
    halo: usize,
    dx_m: f32,
    dy_m: f32,
    alg: DemAlgorithm,
) -> Vec<f32> {
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let rw = w + 2 * halo;
    let rh = h + 2 * halo;
    let total = rw * rh;
    let mut work = Vec::with_capacity(total);
    work.extend_from_slice(&elev[..total]);
    eval_hydrology_plane_in_place(&mut work, w, h, halo, dx_m, dy_m, alg)
}

/// In-place variant of [`eval_hydrology_plane`] that reuses `elev` (`(h + 2*halo) × (w + 2*halo)`)
/// directly for Barnes Priority-Flood conditioning, saving `4 bytes/cell` on large `/bbox` requests.
pub fn eval_hydrology_plane_in_place(
    elev: &mut [f32],
    w: usize,
    h: usize,
    halo: usize,
    dx_m: f32,
    dy_m: f32,
    alg: DemAlgorithm,
) -> Vec<f32> {
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let rw = w + 2 * halo;
    let rh = h + 2 * halo;
    let total = rw * rh;
    let elev = &mut elev[..total];
    let dx = (dx_m as f64).abs().max(1e-6);
    let dy = (dy_m as f64).abs().max(1e-6);

    let order = priority_flood_epsilon(elev, rw, rh);
    let mut out = vec![f32::NAN; w * h];

    match alg {
        DemAlgorithm::D8Flow { convention, .. } => {
            for py in 0..h {
                let y = py + halo;
                let row_off = py * w;
                for px in 0..w {
                    let x = px + halo;
                    let z = elev[y * rw + x];
                    if !z.is_finite() {
                        continue;
                    }
                    out[row_off + px] = match d8_steepest(elev, rw, rh, x, y, dx, dy) {
                        Some(step) => match convention {
                            D8Convention::Esri => step.esri_code as f32,
                            D8Convention::TauDem => step.tau_dem_code as f32,
                        },
                        None => 0.0,
                    };
                }
            }
            out
        }
        DemAlgorithm::DInf { .. } => {
            for py in 0..h {
                let y = py + halo;
                let row_off = py * w;
                for px in 0..w {
                    let x = px + halo;
                    if !elev[y * rw + x].is_finite() {
                        continue;
                    }
                    if let Some(f) = d_inf_facet(elev, rw, rh, x, y, dx, dy) {
                        out[row_off + px] = f.angle_rad as f32;
                    }
                }
            }
            out
        }
        DemAlgorithm::Twi {
            method,
            min_slope,
            z_factor,
            ..
        }
        | DemAlgorithm::Spi {
            method,
            min_slope,
            z_factor,
            ..
        } => {
            let is_twi = matches!(alg, DemAlgorithm::Twi { .. });
            let zf = (z_factor as f64).max(1e-6);
            let min_s = (min_slope as f64).clamp(1e-6, 0.1);
            let cell_area = (dx * dy) as f32;
            let mut acc = vec![0.0_f32; total];
            for (i, &z) in elev.iter().enumerate() {
                if z.is_finite() {
                    acc[i] = cell_area;
                }
            }

            let diag_d = dx.hypot(dy);
            let mfd_l: [f64; 8] = {
                let l_ew = 0.5 * dy;
                let l_ns = 0.5 * dx;
                let l_diag = 0.5 * (dx * dy) / diag_d;
                [l_ew, l_diag, l_ns, l_diag, l_ew, l_diag, l_ns, l_diag]
            };
            let mfd_dist: [f64; 8] = [dx, diag_d, dy, diag_d, dx, diag_d, dy, diag_d];

            for &idx_u32 in &order {
                let idx = idx_u32 as usize;
                let a_cur = acc[idx] as f64;
                if a_cur <= 0.0 {
                    continue;
                }
                let x = idx % rw;
                let y = idx / rw;
                match method {
                    FlowMethod::DInf => {
                        if let Some(f) = d_inf_facet(elev, rw, rh, x, y, dx, dy) {
                            if f.w1 > 0.0 {
                                let n1_idx = ((y as isize + f.n1.1) as usize) * rw
                                    + ((x as isize + f.n1.0) as usize);
                                acc[n1_idx] += (a_cur * f.w1) as f32;
                            }
                            if f.w2 > 0.0 {
                                let n2_idx = ((y as isize + f.n2.1) as usize) * rw
                                    + ((x as isize + f.n2.0) as usize);
                                acc[n2_idx] += (a_cur * f.w2) as f32;
                            }
                        }
                    }
                    FlowMethod::D8 => {
                        if let Some(step) = d8_steepest(elev, rw, rh, x, y, dx, dy) {
                            let n_idx = ((y as isize + step.dr) as usize) * rw
                                + ((x as isize + step.dc) as usize);
                            acc[n_idx] += a_cur as f32;
                        }
                    }
                    FlowMethod::Mfd => {
                        let e0 = elev[idx] as f64;
                        let mut weights = [0.0_f64; 8];
                        let mut targets = [0_usize; 8];
                        let mut sum_w = 0.0_f64;
                        let mut count = 0usize;
                        for (k, &(dc, dr)) in NEIGHBORS_8.iter().enumerate() {
                            let nx = x as isize + dc;
                            let ny = y as isize + dr;
                            if nx < 0 || ny < 0 || nx >= rw as isize || ny >= rh as isize {
                                continue;
                            }
                            let n_idx = (ny as usize) * rw + (nx as usize);
                            let en = elev[n_idx];
                            if !en.is_finite() {
                                continue;
                            }
                            let s = (e0 - en as f64) / mfd_dist[k];
                            if s > 0.0 {
                                let w_k = mfd_l[k] * s;
                                weights[count] = w_k;
                                targets[count] = n_idx;
                                sum_w += w_k;
                                count += 1;
                            }
                        }
                        if sum_w > 0.0 {
                            let inv_sum = a_cur / sum_w;
                            for i in 0..count {
                                acc[targets[i]] += (weights[i] * inv_sum) as f32;
                            }
                        }
                    }
                }
            }

            let fallback_w = 0.5 * (dx + dy);
            for py in 0..h {
                let y = py + halo;
                let row_off = py * w;
                for px in 0..w {
                    let x = px + halo;
                    let idx = y * rw + x;
                    if !elev[idx].is_finite() {
                        continue;
                    }
                    let area = acc[idx] as f64;
                    let (slope_raw, width_m) = match method {
                        FlowMethod::DInf | FlowMethod::Mfd => {
                            match d_inf_facet(elev, rw, rh, x, y, dx, dy) {
                                Some(f) => (f.slope * zf, f.contour_width_m),
                                None => (0.0, fallback_w),
                            }
                        }
                        FlowMethod::D8 => match d8_steepest(elev, rw, rh, x, y, dx, dy) {
                            Some(step) => (step.slope * zf, step.contour_width_m),
                            None => (0.0, fallback_w),
                        },
                    };
                    let spec_a = area / width_m.max(1e-6);
                    out[row_off + px] = if is_twi {
                        (spec_a / slope_raw.max(min_s)).ln() as f32
                    } else {
                        (spec_a * slope_raw) as f32
                    };
                }
            }
            out
        }
        _ => out,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};

    fn make_plane(w: usize, h: usize, dx: f64, dy: f64, angle_rad: f64, slope: f64) -> Vec<f32> {
        // z(x, y) decreases in direction (cos(angle), sin(angle)) where +x is East and +y is North (row 0 = top/North).
        let (sin_a, cos_a) = angle_rad.sin_cos();
        let mut out = vec![0.0_f32; w * h];
        for r in 0..h {
            let y_north = ((h - 1 - r) as f64) * dy;
            for c in 0..w {
                let x_east = (c as f64) * dx;
                let z = 1000.0 - slope * (cos_a * x_east + sin_a * y_north);
                out[r * w + c] = z as f32;
            }
        }
        out
    }

    #[test]
    fn d_inf_reproduces_all_eight_octants_and_d8_conventions() {
        let dx = 30.0_f64;
        let dy = 30.0_f64;
        let expected_angles: [(f64, u8, u8); 8] = [
            (0.0, 1, 1),                // E
            (FRAC_PI_4, 128, 2),        // NE
            (FRAC_PI_2, 64, 3),         // N
            (3.0 * FRAC_PI_4, 32, 4),   // NW
            (PI, 16, 5),                // W
            (5.0 * FRAC_PI_4, 8, 6),    // SW
            (3.0 * FRAC_PI_2, 4, 7),    // S
            (7.0 * FRAC_PI_4, 2, 8),    // SE
        ];

        for (target_theta, esri, taudem) in expected_angles {
            let grid = make_plane(9, 9, dx, dy, target_theta, 0.25);
            let f = d_inf_facet(&grid, 9, 9, 4, 4, dx, dy).expect("downhill facet");
            let diff = ((f.angle_rad - target_theta + PI).rem_euclid(TAU) - PI).abs();
            assert!(
                diff < 1e-3,
                "angle mismatch for target {target_theta}: got {}",
                f.angle_rad
            );
            assert!((f.slope - 0.25).abs() < 1e-4, "slope mismatch: {}", f.slope);
            let step = d8_steepest(&grid, 9, 9, 4, 4, dx, dy).expect("d8 step");
            assert_eq!(step.esri_code, esri, "ESRI code for {target_theta}");
            assert_eq!(step.tau_dem_code, taudem, "TauDEM code for {target_theta}");
        }

        // Intermediate continuous angles across all 8 octants (e.g. 22.5° + k*45°)
        for k in 0..8 {
            let theta = (k as f64) * FRAC_PI_4 + 0.35;
            let grid = make_plane(9, 9, dx, dy, theta, 0.15);
            let f = d_inf_facet(&grid, 9, 9, 4, 4, dx, dy).expect("octant facet");
            let diff = ((f.angle_rad - theta + PI).rem_euclid(TAU) - PI).abs();
            assert!(diff < 1e-3, "octant {k} mismatch: expected {theta}, got {}", f.angle_rad);
            assert!((f.slope - 0.15).abs() < 1e-4);
        }
    }

    #[test]
    fn analytical_planar_slope_specific_catchment_area_equals_length() {
        // 64x64 grid (w=32, h=32, halo=16 -> rw=64) sloping due East at slope = 0.1.
        // At column x from the west boundary (x=0), physical slope length L = (x + 1) * dx_m,
        // so a = L => TWI = ln(L / 0.1) and SPI = L * 0.1.
        let w = 32usize;
        let h = 32usize;
        let halo = 16usize;
        let rw = w + 2 * halo;
        let rh = h + 2 * halo;
        let dx = 25.0_f32;
        let dy = 25.0_f32;
        let slope = 0.1_f64;
        let elev = make_plane(rw, rh, dx as f64, dy as f64, 0.0, slope);

        for method in [FlowMethod::DInf, FlowMethod::Mfd, FlowMethod::D8] {
            let twi = eval_hydrology_plane(
                &elev,
                w,
                h,
                halo,
                dx,
                dy,
                DemAlgorithm::Twi {
                    halo: halo as u8,
                    method,
                    min_slope: 1e-4,
                    z_factor: 1.0,
                },
            );
            let spi = eval_hydrology_plane(
                &elev,
                w,
                h,
                halo,
                dx,
                dy,
                DemAlgorithm::Spi {
                    halo: halo as u8,
                    method,
                    min_slope: 1e-4,
                    z_factor: 1.0,
                },
            );
            let py = h / 2;
            for px in 0..w {
                let l_expected = ((px + halo + 1) as f64) * (dx as f64);
                let expected_twi = (l_expected / slope).ln();
                let expected_spi = l_expected * slope;
                let got_twi = twi[py * w + px] as f64;
                let got_spi = spi[py * w + px] as f64;
                assert!(
                    (got_twi - expected_twi).abs() < 1e-3,
                    "method={method:?} px={px}: expected TWI {expected_twi}, got {got_twi}"
                );
                assert!(
                    ((got_spi - expected_spi) / expected_spi).abs() < 1e-3,
                    "method={method:?} px={px}: expected SPI {expected_spi}, got {got_spi}"
                );
            }
        }
    }

    #[test]
    fn convergent_parabolic_valley_and_flat_slope_floor() {
        // Convergent V/parabolic trough draining South:
        // z(x, y) = 500 + 0.02 * (x - x0)^2 + 0.05 * y_north
        let w = 21usize;
        let h = 21usize;
        let halo = 16usize;
        let rw = w + 2 * halo;
        let rh = h + 2 * halo;
        let dx = 10.0_f32;
        let dy = 10.0_f32;
        let x0 = (rw as f64 - 1.0) * 0.5 * (dx as f64);
        let mut elev = vec![0.0_f32; rw * rh];
        for r in 0..rh {
            let y_north = ((rh - 1 - r) as f64) * (dy as f64);
            for c in 0..rw {
                let x = (c as f64) * (dx as f64);
                let d = x - x0;
                elev[r * rw + c] = (500.0 + 0.002 * d * d + 0.05 * y_north) as f32;
            }
        }
        let twi = eval_hydrology_plane(
            &elev,
            w,
            h,
            halo,
            dx,
            dy,
            DemAlgorithm::Twi {
                halo: halo as u8,
                method: FlowMethod::DInf,
                min_slope: 1e-4,
                z_factor: 1.0,
            },
        );
        let spi = eval_hydrology_plane(
            &elev,
            w,
            h,
            halo,
            dx,
            dy,
            DemAlgorithm::Spi {
                halo: halo as u8,
                method: FlowMethod::DInf,
                min_slope: 1e-4,
                z_factor: 1.0,
            },
        );

        let mid_c = w / 2;
        // Thalweg has strictly higher TWI than ridge edges at every row.
        for py in 0..h {
            assert!(
                twi[py * w + mid_c] > twi[py * w],
                "row {py}: thalweg {} should exceed ridge {}",
                twi[py * w + mid_c],
                twi[py * w]
            );
            assert!(spi[py * w + mid_c] > 0.0);
        }
        // Along the thalweg, TWI and SPI increase monotonically downslope (increasing py = South).
        for py in 1..h {
            assert!(
                twi[py * w + mid_c] > twi[(py - 1) * w + mid_c],
                "TWI not monotonic at row {py}"
            );
            assert!(
                spi[py * w + mid_c] > spi[(py - 1) * w + mid_c],
                "SPI not monotonic at row {py}"
            );
        }

        // Perfectly flat plateau at high elevation (4000 m): must never produce +Inf/NaN, and
        // must respect f32::next_up ULP progression + min_slope floor.
        let flat = vec![4000.0_f32; rw * rh];
        let flat_twi = eval_hydrology_plane(
            &flat,
            w,
            h,
            halo,
            dx,
            dy,
            DemAlgorithm::Twi {
                halo: halo as u8,
                method: FlowMethod::DInf,
                min_slope: 1e-4,
                z_factor: 1.0,
            },
        );
        assert!(flat_twi.iter().all(|v| v.is_finite()));
        let flat_twi_strict = eval_hydrology_plane(
            &flat,
            w,
            h,
            halo,
            dx,
            dy,
            DemAlgorithm::Twi {
                halo: halo as u8,
                method: FlowMethod::DInf,
                min_slope: 1e-2,
                z_factor: 1.0,
            },
        );
        // Raising min_slope by 100x lowers TWI by ln(100) ≈ 4.605 on flats.
        assert!((flat_twi[0] - flat_twi_strict[0] - 100.0_f32.ln()).abs() < 0.05);
    }

    #[test]
    fn priority_flood_fills_high_elevation_pit_and_drains_into_nan_sink() {
        // 1. Artificial closed pit at 4200 m where a fixed 1e-5 epsilon would underflow completely!
        let rw = 21usize;
        let rh = 21usize;
        let mut elev = vec![0.0_f32; rw * rh];
        for r in 0..rh {
            for c in 0..rw {
                // Slopes down toward right edge (East), with a closed crater at center.
                let base = 4250.0 - (c as f32) * 1.5;
                let dr = r as f32 - 10.0;
                let dc = c as f32 - 10.0;
                let dist = (dr * dr + dc * dc).sqrt();
                elev[r * rw + c] = if dist <= 3.5 {
                    base - 25.0 + dist * 2.0
                } else {
                    base
                };
            }
        }
        let mut filled = elev.clone();
        let order = priority_flood_epsilon(&mut filled, rw, rh);
        assert_eq!(order.len(), rw * rh);
        // Every non-perimeter cell must have at least one strictly lower 8-neighbor after filling!
        for r in 1..rh - 1 {
            for c in 1..rw - 1 {
                let z = filled[r * rw + c];
                let has_lower = NEIGHBORS_8
                    .iter()
                    .any(|&(dc, dr)| filled[(r as isize + dr) as usize * rw + (c as isize + dc) as usize] < z);
                assert!(has_lower, "cell ({c}, {r}) at z={z} remained a pit!");
            }
        }
        // Topological order: every index must appear at higher or equal elevation than later indices.
        for pair in order.windows(2) {
            assert!(filled[pair[0] as usize] >= filled[pair[1] as usize]);
        }

        // 2. Internal NaN water mask: surrounding slopes must drain into the NaN sink without damming.
        let mut coastal = vec![0.0_f32; rw * rh];
        for r in 0..rh {
            for c in 0..rw {
                let dr = r as f32 - 10.0;
                let dc = c as f32 - 10.0;
                let dist = (dr * dr + dc * dc).sqrt();
                coastal[r * rw + c] = if dist <= 2.2 {
                    f32::NAN
                } else {
                    10.0 + dist * 5.0
                };
            }
        }
        let mut coastal_filled = coastal.clone();
        let _ = priority_flood_epsilon(&mut coastal_filled, rw, rh);
        // Shoreline cell next to NaN (e.g. r=10, c=13 at dist=3.0, z=25.0) must NOT be raised to the
        // outer rim elevation (~60 m), because NaN-adjacent cells were seeded directly!
        assert!((coastal_filled[10 * rw + 13] - 25.0).abs() < 1e-4);
        let d8 = eval_hydrology_plane(
            &coastal,
            11,
            11,
            5,
            10.0,
            10.0,
            DemAlgorithm::D8Flow {
                halo: 5,
                convention: D8Convention::Esri,
            },
        );
        // Interior NaN cells yield NaN; surrounding cells drain inward toward the lake.
        assert!(d8[5 * 11 + 5].is_nan());
        // Cell 2 px East of lake center (px=8, py=5 -> c=13, r=10) has shoreline right next to NaN,
        // and cell 1 px further East (px=9, py=5 -> c=14, r=10) must flow West (ESRI code 16) toward the lake!
        assert_eq!(d8[5 * 11 + 9], 16.0);
    }

    #[test]
    fn anisotropic_crs_invariance_on_physical_hillslope() {
        // Physical hillslope: 1200m (E) x 1800m (N) sloping at 35° CCW from East, slope = 0.2.
        // Test identical physical terrain under:
        // 1) UTM (30m x 30m) and Web Mercator at 60° N (60m * cos(60°) = 30m x 30m)
        // 2) Geographic EPSG:4326 at 60° N (anisotropic dx_m = 15m, dy_m = 30m)
        let angle = 35.0_f64.to_radians();
        let slope = 0.2_f64;

        let utm_elev = make_plane(40, 60, 30.0, 30.0, angle, slope);
        let geo_elev = make_plane(80, 60, 15.0, 30.0, angle, slope);

        let utm_twi = eval_hydrology_plane(
            &utm_elev,
            20,
            40,
            10,
            30.0,
            30.0,
            DemAlgorithm::Twi {
                halo: 10,
                method: FlowMethod::DInf,
                min_slope: 1e-4,
                z_factor: 1.0,
            },
        );
        let geo_twi = eval_hydrology_plane(
            &geo_elev,
            60,
            40,
            10,
            15.0,
            30.0,
            DemAlgorithm::Twi {
                halo: 10,
                method: FlowMethod::DInf,
                min_slope: 1e-4,
                z_factor: 1.0,
            },
        );
        let utm_spi = eval_hydrology_plane(
            &utm_elev,
            20,
            40,
            10,
            30.0,
            30.0,
            DemAlgorithm::Spi {
                halo: 10,
                method: FlowMethod::DInf,
                min_slope: 1e-4,
                z_factor: 1.0,
            },
        );
        let geo_spi = eval_hydrology_plane(
            &geo_elev,
            60,
            40,
            10,
            15.0,
            30.0,
            DemAlgorithm::Spi {
                halo: 10,
                method: FlowMethod::DInf,
                min_slope: 1e-4,
                z_factor: 1.0,
            },
        );

        // Compare identical physical coordinate at 900 m East of divide (c_utm=29 -> 30*30=900m,
        // c_geo=59 -> 60*15=900m) and 1500 m North of south boundary (r=9 -> (59-9)*30=1500m),
        // which corresponds to interior (px_utm=19, py= -1? Wait: halo=10, so py=0 is r=10!).
        // At py=0 (r=10, y_north=1470m), px_utm=19 (c=29, x=900m), px_geo=49 (c=59, x=900m):
        let utm_idx = 19;
        let geo_idx = 49;
        let twi_diff = (utm_twi[utm_idx] - geo_twi[geo_idx]).abs();
        let spi_rel = ((utm_spi[utm_idx] - geo_spi[geo_idx]) / utm_spi[utm_idx]).abs();
        assert!(
            twi_diff < 0.05,
            "CRS TWI discrepancy: utm={} vs 4326={} (diff={twi_diff})",
            utm_twi[utm_idx],
            geo_twi[geo_idx]
        );
        assert!(
            spi_rel < 0.01,
            "CRS SPI/a relative discrepancy: utm={} vs 4326={} (rel={spi_rel})",
            utm_spi[utm_idx],
            geo_spi[geo_idx]
        );
    }
}
