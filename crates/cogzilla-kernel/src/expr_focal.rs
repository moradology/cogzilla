//! Separable O(1)/px 2D spatial focal & morphological kernels for [`crate::expr_vm::ExprProgram`].
//!
//! All window operators (`focal_max`, `focal_min`, `focal_mean`, `focal_std`) use a
//! subtraction-free 2D separable Van Herk / Gil–Werman block scan (`O(radius * width)` scratch,
//! 3 operations per pixel per axis independent of `radius`).
//!
//! - `focal_max` / `focal_min` ignore `NaN` (`nanmax` / `nanmin`; return `NaN` only when every
//!   sample in the `(2r+1) × (2r+1)` window is `NaN`).
//! - `focal_mean` / `focal_std` ignore non-finite values (`nanmean` / `nanstd`, `ddof = 0`),
//!   using `f64` accumulation with parallel-axis anchor translation and zero subtractions so
//!   constant high-valued reflectance planes (e.g. `10_000.0`) always yield exact `0.0` for
//!   `focal_std` without catastrophic cancellation.
//! - `dx` / `dy` / `grad` evaluate the 3×3 Sobel derivative in pixel units, propagating `NaN`
//!   when any required stencil neighbor is `NaN`.

use std::cell::RefCell;

/// Spatial neighborhood operator defining an [`crate::expr_vm::ExprStage`] boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpatialOp {
    FocalMax,
    FocalMin,
    FocalMean,
    FocalStd,
    Dx,
    Dy,
    Grad,
}

impl SpatialOp {
    /// Canonical function name as written in expressions.
    pub const fn name(self) -> &'static str {
        match self {
            Self::FocalMax => "focal_max",
            Self::FocalMin => "focal_min",
            Self::FocalMean => "focal_mean",
            Self::FocalStd => "focal_std",
            Self::Dx => "dx",
            Self::Dy => "dy",
            Self::Grad => "grad",
        }
    }
}

trait FocalMonoid {
    type Acc: Copy;
    const IDENTITY: Self::Acc;
    fn from_f32(v: f32) -> Self::Acc;
    fn combine(a: Self::Acc, b: Self::Acc) -> Self::Acc;
    fn finalize(acc: Self::Acc) -> f32;
}

struct MaxMonoid;

impl FocalMonoid for MaxMonoid {
    type Acc = f32;
    const IDENTITY: f32 = f32::NAN;

    #[inline(always)]
    fn from_f32(v: f32) -> f32 {
        v
    }

    #[inline(always)]
    fn combine(a: f32, b: f32) -> f32 {
        a.max(b)
    }

    #[inline(always)]
    fn finalize(acc: f32) -> f32 {
        acc
    }
}

struct MinMonoid;

impl FocalMonoid for MinMonoid {
    type Acc = f32;
    const IDENTITY: f32 = f32::NAN;

    #[inline(always)]
    fn from_f32(v: f32) -> f32 {
        v
    }

    #[inline(always)]
    fn combine(a: f32, b: f32) -> f32 {
        a.min(b)
    }

    #[inline(always)]
    fn finalize(acc: f32) -> f32 {
        acc
    }
}

#[derive(Clone, Copy)]
struct MeanAcc {
    sum: f64,
    cnt: u32,
}

struct MeanMonoid;

impl FocalMonoid for MeanMonoid {
    type Acc = MeanAcc;
    const IDENTITY: MeanAcc = MeanAcc { sum: 0.0, cnt: 0 };

    #[inline(always)]
    fn from_f32(v: f32) -> MeanAcc {
        if v.is_finite() {
            MeanAcc {
                sum: v as f64,
                cnt: 1,
            }
        } else {
            Self::IDENTITY
        }
    }

    #[inline(always)]
    fn combine(a: MeanAcc, b: MeanAcc) -> MeanAcc {
        MeanAcc {
            sum: a.sum + b.sum,
            cnt: a.cnt + b.cnt,
        }
    }

    #[inline(always)]
    fn finalize(acc: MeanAcc) -> f32 {
        if acc.cnt == 0 {
            f32::NAN
        } else {
            (acc.sum / (acc.cnt as f64)) as f32
        }
    }
}

#[derive(Clone, Copy)]
struct StdAcc {
    cnt: u32,
    anchor: f64,
    sum: f64,
    sq: f64,
}

struct StdMonoid;

impl FocalMonoid for StdMonoid {
    type Acc = StdAcc;
    const IDENTITY: StdAcc = StdAcc {
        cnt: 0,
        anchor: 0.0,
        sum: 0.0,
        sq: 0.0,
    };

    #[inline(always)]
    fn from_f32(v: f32) -> StdAcc {
        if v.is_finite() {
            StdAcc {
                cnt: 1,
                anchor: v as f64,
                sum: 0.0,
                sq: 0.0,
            }
        } else {
            Self::IDENTITY
        }
    }

    #[inline(always)]
    fn combine(a: StdAcc, b: StdAcc) -> StdAcc {
        if a.cnt == 0 {
            return b;
        }
        if b.cnt == 0 {
            return a;
        }
        let delta = b.anchor - a.anchor;
        if delta == 0.0 {
            StdAcc {
                cnt: a.cnt + b.cnt,
                anchor: a.anchor,
                sum: a.sum + b.sum,
                sq: a.sq + b.sq,
            }
        } else {
            let nb = b.cnt as f64;
            StdAcc {
                cnt: a.cnt + b.cnt,
                anchor: a.anchor,
                sum: a.sum + b.sum + nb * delta,
                sq: a.sq + b.sq + delta * (2.0 * b.sum + nb * delta),
            }
        }
    }

    #[inline(always)]
    fn finalize(acc: StdAcc) -> f32 {
        if acc.cnt == 0 {
            f32::NAN
        } else if acc.cnt == 1 {
            0.0
        } else {
            let nf = acc.cnt as f64;
            let mean_shift = acc.sum / nf;
            let var = ((acc.sq - acc.sum * mean_shift) / nf).max(0.0);
            var.sqrt() as f32
        }
    }
}

struct MonoidScratch<A> {
    h_l: Vec<A>,
    h_r: Vec<A>,
    v_right: Vec<A>,
    v_left: Vec<A>,
    cur: Vec<A>,
}

impl<A> Default for MonoidScratch<A> {
    fn default() -> Self {
        Self {
            h_l: Vec::new(),
            h_r: Vec::new(),
            v_right: Vec::new(),
            v_left: Vec::new(),
            cur: Vec::new(),
        }
    }
}

/// Maximum aggregate byte capacity retained in thread-local [`FOCAL_SCRATCH`] across all
/// monoid scratch buffers (`4 MiB`). Keeps `512×512` radius-32 focal tiles zero-alloc while
/// releasing oversized `4096`-wide bbox/export scratch on drop (#1686).
const MAX_FOCAL_SCRATCH_BYTES: usize = 4 * 1024 * 1024;

impl<T> MonoidScratch<T> {
    #[inline]
    fn retained_bytes(&self) -> usize {
        (self.h_l.capacity()
            + self.h_r.capacity()
            + self.v_right.capacity()
            + self.v_left.capacity()
            + self.cur.capacity())
            * std::mem::size_of::<T>()
    }

    #[inline]
    fn release(&mut self) {
        self.h_l = Vec::new();
        self.h_r = Vec::new();
        self.v_right = Vec::new();
        self.v_left = Vec::new();
        self.cur = Vec::new();
    }
}

struct FocalScratch {
    f32_buf: MonoidScratch<f32>,
    mean_buf: MonoidScratch<MeanAcc>,
    std_buf: MonoidScratch<StdAcc>,
}

impl FocalScratch {
    fn new() -> Self {
        Self {
            f32_buf: MonoidScratch::default(),
            mean_buf: MonoidScratch::default(),
            std_buf: MonoidScratch::default(),
        }
    }

    #[inline]
    fn retained_bytes(&self) -> usize {
        self.f32_buf.retained_bytes()
            + self.mean_buf.retained_bytes()
            + self.std_buf.retained_bytes()
    }

    #[inline]
    fn trim_if_oversized(&mut self) {
        if self.retained_bytes() > MAX_FOCAL_SCRATCH_BYTES {
            self.f32_buf.release();
            self.mean_buf.release();
            self.std_buf.release();
        }
    }
}

struct FocalScratchGuard<'a>(std::cell::RefMut<'a, FocalScratch>);

impl Drop for FocalScratchGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.trim_if_oversized();
    }
}

thread_local! {
    static FOCAL_SCRATCH: RefCell<FocalScratch> = RefCell::new(FocalScratch::new());
}

fn gil_werman_2d<M: FocalMonoid>(
    src: &[f32],
    out_w: usize,
    out_h: usize,
    radius: usize,
    scratch: &mut MonoidScratch<M::Acc>,
    out: &mut [f32],
) {
    let rw = out_w + 2 * radius;
    let rh = out_h + 2 * radius;
    let k = 2 * radius + 1;
    assert!(src.len() >= rw * rh && out.len() >= out_w * out_h);

    if scratch.h_l.len() < rw {
        scratch.h_l.resize(rw, M::IDENTITY);
    }
    if scratch.h_r.len() < rw {
        scratch.h_r.resize(rw, M::IDENTITY);
    }
    let vw = k * out_w;
    if scratch.v_right.len() < vw {
        scratch.v_right.resize(vw, M::IDENTITY);
    }
    if scratch.v_left.len() < out_w {
        scratch.v_left.resize(out_w, M::IDENTITY);
    }
    if scratch.cur.len() < out_w {
        scratch.cur.resize(out_w, M::IDENTITY);
    }

    let h_l = &mut scratch.h_l[..rw];
    let h_r = &mut scratch.h_r[..rw];
    let v_right = &mut scratch.v_right[..vw];
    let v_left = &mut scratch.v_left[..out_w];
    let cur = &mut scratch.cur[..out_w];

    let horiz_row = |ry: usize, dst: &mut [M::Acc], h_l: &mut [M::Acc], h_r: &mut [M::Acc]| {
        let row = &src[ry * rw..(ry + 1) * rw];
        let mut bs = 0usize;
        while bs < rw {
            let be = (bs + k).min(rw);
            let mut acc_l = M::IDENTITY;
            for i in bs..be {
                acc_l = M::combine(acc_l, M::from_f32(row[i]));
                h_l[i] = acc_l;
            }
            let mut acc_r = M::IDENTITY;
            for i in (bs..be).rev() {
                acc_r = M::combine(M::from_f32(row[i]), acc_r);
                h_r[i] = acc_r;
            }
            bs = be;
        }
        let mut rem = 0usize;
        for px in 0..out_w {
            if rem == 0 {
                dst[px] = h_r[px];
            } else {
                dst[px] = M::combine(h_r[px], h_l[px + k - 1]);
            }
            rem += 1;
            if rem == k {
                rem = 0;
            }
        }
    };

    let mut blk_start = 0usize;
    while blk_start < out_h {
        let blk_end = (blk_start + k).min(rh);
        let blk_len = blk_end - blk_start;
        for off in 0..blk_len {
            let s_off = off * out_w;
            horiz_row(blk_start + off, &mut v_right[s_off..s_off + out_w], h_l, h_r);
        }
        for off in (0..blk_len.saturating_sub(1)).rev() {
            let dst_off = off * out_w;
            let src_off = (off + 1) * out_w;
            for px in 0..out_w {
                v_right[dst_off + px] = M::combine(v_right[dst_off + px], v_right[src_off + px]);
            }
        }
        v_left.fill(M::IDENTITY);

        let py_end = (blk_start + k).min(out_h);
        for py in blk_start..py_end {
            let off = py - blk_start;
            if off > 0 {
                let enter_ry = blk_start + k + (off - 1);
                horiz_row(enter_ry, cur, h_l, h_r);
                for px in 0..out_w {
                    v_left[px] = M::combine(v_left[px], cur[px]);
                }
            }
            let r_off = off * out_w;
            let out_row = py * out_w;
            if off == 0 {
                for px in 0..out_w {
                    out[out_row + px] = M::finalize(v_right[r_off + px]);
                }
            } else {
                for px in 0..out_w {
                    out[out_row + px] = M::finalize(M::combine(v_right[r_off + px], v_left[px]));
                }
            }
        }

        blk_start += k;
    }
}

fn sobel_grad_2d(src: &[f32], out_w: usize, out_h: usize, op: SpatialOp, out: &mut [f32]) {
    let rw = out_w + 2;
    let rh = out_h + 2;
    assert!(src.len() >= rw * rh && out.len() >= out_w * out_h);

    for py in 0..out_h {
        let r0 = &src[py * rw..(py + 1) * rw];
        let r1 = &src[(py + 1) * rw..(py + 2) * rw];
        let r2 = &src[(py + 2) * rw..(py + 3) * rw];
        let dst = &mut out[py * out_w..(py + 1) * out_w];
        for px in 0..out_w {
            let c = px + 1;
            if r1[c].is_nan() {
                dst[px] = f32::NAN;
                continue;
            }
            let nw = r0[c - 1] as f64;
            let n = r0[c] as f64;
            let ne = r0[c + 1] as f64;
            let w = r1[c - 1] as f64;
            let e = r1[c + 1] as f64;
            let sw = r2[c - 1] as f64;
            let s = r2[c] as f64;
            let se = r2[c + 1] as f64;

            let dx = || ((ne - nw) + 2.0 * (e - w) + (se - sw)) * 0.125;
            let dy = || ((sw - nw) + 2.0 * (s - n) + (se - ne)) * 0.125;
            dst[px] = match op {
                SpatialOp::Dx => dx() as f32,
                SpatialOp::Dy => dy() as f32,
                SpatialOp::Grad => dx().hypot(dy()) as f32,
                _ => unreachable!(),
            };
        }
    }
}

/// Evaluate a single 2D spatial focal or gradient operator over a `(out_w + 2*radius) x (out_h + 2*radius)`
/// input plane, writing the `out_w x out_h` interior result into `out`.
pub fn eval_spatial_op(
    op: SpatialOp,
    src: &[f32],
    out_w: usize,
    out_h: usize,
    radius: usize,
    out: &mut [f32],
) {
    if out_w == 0 || out_h == 0 {
        return;
    }
    match op {
        SpatialOp::FocalMax => FOCAL_SCRATCH.with(|cell| {
            let mut guard = FocalScratchGuard(cell.borrow_mut());
            gil_werman_2d::<MaxMonoid>(src, out_w, out_h, radius, &mut guard.0.f32_buf, out);
        }),
        SpatialOp::FocalMin => FOCAL_SCRATCH.with(|cell| {
            let mut guard = FocalScratchGuard(cell.borrow_mut());
            gil_werman_2d::<MinMonoid>(src, out_w, out_h, radius, &mut guard.0.f32_buf, out);
        }),
        SpatialOp::FocalMean => FOCAL_SCRATCH.with(|cell| {
            let mut guard = FocalScratchGuard(cell.borrow_mut());
            gil_werman_2d::<MeanMonoid>(src, out_w, out_h, radius, &mut guard.0.mean_buf, out);
        }),
        SpatialOp::FocalStd => FOCAL_SCRATCH.with(|cell| {
            let mut guard = FocalScratchGuard(cell.borrow_mut());
            gil_werman_2d::<StdMonoid>(src, out_w, out_h, radius, &mut guard.0.std_buf, out);
        }),
        SpatialOp::Dx | SpatialOp::Dy | SpatialOp::Grad => {
            debug_assert_eq!(radius, 1);
            sobel_grad_2d(src, out_w, out_h, op, out);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sobel_differences_opposing_large_taps_before_adding() {
        let h = 2.0_f32.powi(54);
        for (op, patch) in [
            (SpatialOp::Dx, [h, 0.0, h, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
            (SpatialOp::Dy, [h, 0.0, 0.0, 0.0, 0.0, 0.0, h, 1.0, 0.0]),
            (SpatialOp::Grad, [h, 0.0, h, 0.0, 0.0, 1.0, h, 0.0, h]),
        ] {
            let mut out = [0.0];
            eval_spatial_op(op, &patch, 1, 1, 1, &mut out);
            assert_eq!(out, [0.25]);
        }
    }

    #[test]
    fn focal_scratch_releases_oversized_buffers_after_wide_eval_1686() {
        let out_w = 4096;
        let out_h = 2;
        let radius = 32;
        let src = vec![1.0f32; (out_w + 2 * radius) * (out_h + 2 * radius)];
        let mut out = vec![0.0f32; out_w * out_h];
        eval_spatial_op(SpatialOp::FocalStd, &src, out_w, out_h, radius, &mut out);
        let retained_after_wide = FOCAL_SCRATCH.with(|cell| cell.borrow().retained_bytes());
        assert!(
            retained_after_wide <= MAX_FOCAL_SCRATCH_BYTES,
            "FOCAL_SCRATCH retained {retained_after_wide} B > cap {MAX_FOCAL_SCRATCH_BYTES}"
        );
        assert_eq!(retained_after_wide, 0);

        // Normal tile call stays retained for zero-alloc reuse.
        let tile_w = 64;
        let tile_h = 64;
        let tile_src = vec![2.0f32; (tile_w + 2) * (tile_h + 2)];
        let mut tile_out = vec![0.0f32; tile_w * tile_h];
        eval_spatial_op(SpatialOp::FocalStd, &tile_src, tile_w, tile_h, 1, &mut tile_out);
        let retained_after_tile = FOCAL_SCRATCH.with(|cell| cell.borrow().retained_bytes());
        assert!(retained_after_tile > 0 && retained_after_tile <= MAX_FOCAL_SCRATCH_BYTES);
    }

    /// Simple deterministic xorshift32 PRNG for reproducible test planes.
    struct Rng(u32);

    impl Rng {
        fn next_u32(&mut self) -> u32 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            self.0 = x;
            x
        }

        fn next_f32(&mut self, lo: f32, hi: f32) -> f32 {
            let t = (self.next_u32() as f32) / (u32::MAX as f32);
            lo + t * (hi - lo)
        }
    }

    fn naive_focal_2d(
        op: SpatialOp,
        src: &[f32],
        out_w: usize,
        out_h: usize,
        radius: usize,
    ) -> Vec<f32> {
        let rw = out_w + 2 * radius;
        let k = 2 * radius + 1;
        let mut out = vec![0.0f32; out_w * out_h];
        for py in 0..out_h {
            for px in 0..out_w {
                let mut vals = Vec::with_capacity(k * k);
                for dy in 0..k {
                    let row = (py + dy) * rw;
                    for dx in 0..k {
                        vals.push(src[row + px + dx]);
                    }
                }
                out[py * out_w + px] = match op {
                    SpatialOp::FocalMax => {
                        let mut acc = f32::NAN;
                        for v in vals {
                            acc = acc.max(v);
                        }
                        acc
                    }
                    SpatialOp::FocalMin => {
                        let mut acc = f32::NAN;
                        for v in vals {
                            acc = acc.min(v);
                        }
                        acc
                    }
                    SpatialOp::FocalMean => {
                        let mut sum = 0.0f64;
                        let mut cnt = 0u32;
                        for v in vals {
                            if v.is_finite() {
                                sum += v as f64;
                                cnt += 1;
                            }
                        }
                        if cnt == 0 {
                            f32::NAN
                        } else {
                            (sum / cnt as f64) as f32
                        }
                    }
                    SpatialOp::FocalStd => {
                        let finite: Vec<f64> =
                            vals.into_iter().filter(|v| v.is_finite()).map(|v| v as f64).collect();
                        if finite.is_empty() {
                            f32::NAN
                        } else if finite.len() == 1 {
                            0.0
                        } else {
                            let mean = finite.iter().sum::<f64>() / finite.len() as f64;
                            let var = finite
                                .iter()
                                .map(|&x| {
                                    let d = x - mean;
                                    d * d
                                })
                                .sum::<f64>()
                                / finite.len() as f64;
                            var.sqrt() as f32
                        }
                    }
                    _ => unreachable!(),
                };
            }
        }
        out
    }

    fn assert_planes_close(got: &[f32], want: &[f32], tol: f32, ctx: &str) {
        assert_eq!(got.len(), want.len(), "{ctx}: length mismatch");
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            if w.is_nan() {
                assert!(g.is_nan(), "{ctx}[{i}]: expected NaN, got {g}");
            } else if w.is_infinite() {
                assert_eq!(g, w, "{ctx}[{i}]: expected {w}, got {g}");
            } else {
                assert!(
                    (g - w).abs() <= tol,
                    "{ctx}[{i}]: got {g}, expected {w} (diff {}, tol {tol})",
                    (g - w).abs()
                );
            }
        }
    }

    #[test]
    fn spatial_op_names_are_canonical() {
        assert_eq!(SpatialOp::FocalMax.name(), "focal_max");
        assert_eq!(SpatialOp::FocalMin.name(), "focal_min");
        assert_eq!(SpatialOp::FocalMean.name(), "focal_mean");
        assert_eq!(SpatialOp::FocalStd.name(), "focal_std");
        assert_eq!(SpatialOp::Dx.name(), "dx");
        assert_eq!(SpatialOp::Dy.name(), "dy");
        assert_eq!(SpatialOp::Grad.name(), "grad");
    }

    #[test]
    fn zero_output_dimensions_are_noop_for_all_ops() {
        let all_ops = [
            SpatialOp::FocalMax,
            SpatialOp::FocalMin,
            SpatialOp::FocalMean,
            SpatialOp::FocalStd,
            SpatialOp::Dx,
            SpatialOp::Dy,
            SpatialOp::Grad,
        ];
        for op in all_ops {
            let mut empty: [f32; 0] = [];
            eval_spatial_op(op, &[], 0, 0, 1, &mut empty);
            eval_spatial_op(op, &[], 0, 5, 1, &mut empty);
            eval_spatial_op(op, &[], 5, 0, 1, &mut empty);
        }
    }

    #[test]
    fn gil_werman_matches_naive_across_radii_and_block_boundaries() {
        let mut rng = Rng(0xC062_111A);
        let ops = [
            SpatialOp::FocalMax,
            SpatialOp::FocalMin,
            SpatialOp::FocalMean,
            SpatialOp::FocalStd,
        ];
        // Exercise out_w / out_h smaller than, equal to, and spanning multiple k = 2*r + 1 blocks.
        let cases: &[(usize, usize, usize)] = &[
            (1, 1, 0),
            (5, 4, 0),
            (1, 1, 1),
            (2, 2, 1),
            (3, 3, 1),
            (4, 3, 1),
            (7, 1, 1),
            (1, 7, 1),
            (10, 9, 1),
            (4, 5, 2),
            (5, 5, 2),
            (11, 13, 2),
            (6, 8, 3),
            (15, 9, 3),
            (12, 11, 5),
        ];

        for &(out_w, out_h, radius) in cases {
            let rw = out_w + 2 * radius;
            let rh = out_h + 2 * radius;
            let src: Vec<f32> = (0..rw * rh).map(|_| rng.next_f32(-50.0, 50.0)).collect();

            for &op in &ops {
                let mut got = vec![f32::NAN; out_w * out_h];
                eval_spatial_op(op, &src, out_w, out_h, radius, &mut got);
                let want = naive_focal_2d(op, &src, out_w, out_h, radius);
                let tol = match op {
                    SpatialOp::FocalMax | SpatialOp::FocalMin => 0.0,
                    SpatialOp::FocalMean | SpatialOp::FocalStd => 1e-4,
                    _ => unreachable!(),
                };
                assert_planes_close(
                    &got,
                    &want,
                    tol,
                    &format!("{:?} {out_w}x{out_h} r={radius}", op),
                );
            }
        }
    }

    #[test]
    fn focal_nan_and_non_finite_handling_matches_naive() {
        let mut rng = Rng(0x5EED_CAFE);
        let (out_w, out_h, radius) = (11, 9, 2);
        let rw = out_w + 2 * radius;
        let rh = out_h + 2 * radius;

        // Mix finite values, NaNs, +Inf, -Inf, plus an all-NaN 5x5 patch.
        let mut src: Vec<f32> = (0..rw * rh)
            .map(|i| match i % 7 {
                0 => f32::NAN,
                1 => f32::INFINITY,
                2 => f32::NEG_INFINITY,
                _ => rng.next_f32(-20.0, 20.0),
            })
            .collect();

        // Carve an all-NaN 5x5 window centered on output pixel (2, 2) -> src rows 2..7, cols 2..7.
        for r in 2..7 {
            for c in 2..7 {
                src[r * rw + c] = f32::NAN;
            }
        }

        // Carve a single-finite-pixel 5x5 window centered on output pixel (8, 6) -> src rows 6..11, cols 8..13.
        for r in 6..11 {
            for c in 8..13 {
                src[r * rw + c] = f32::NAN;
            }
        }
        src[8 * rw + 10] = 7.25;

        for op in [
            SpatialOp::FocalMax,
            SpatialOp::FocalMin,
            SpatialOp::FocalMean,
            SpatialOp::FocalStd,
        ] {
            let mut got = vec![0.0f32; out_w * out_h];
            eval_spatial_op(op, &src, out_w, out_h, radius, &mut got);
            let want = naive_focal_2d(op, &src, out_w, out_h, radius);
            let tol = match op {
                SpatialOp::FocalMax | SpatialOp::FocalMin => 0.0,
                _ => 1e-4,
            };
            assert_planes_close(&got, &want, tol, &format!("nan_nonfinite {:?}", op));

            // Center of all-NaN window must be NaN for every focal op.
            assert!(got[2 * out_w + 2].is_nan(), "{op:?}: all-NaN window must yield NaN");
            // Center of single-finite window: max/min/mean == 7.25, std == 0.0.
            let single = got[6 * out_w + 8];
            match op {
                SpatialOp::FocalStd => assert_eq!(single, 0.0),
                _ => assert_eq!(single, 7.25),
            }
        }
    }

    #[test]
    fn focal_std_avoids_catastrophic_cancellation_on_large_offsets() {
        let (out_w, out_h, radius) = (8, 8, 2);
        let rw = out_w + 2 * radius;
        let rh = out_h + 2 * radius;

        // Constant high-valued planes must produce exact 0.0.
        for &val in &[10_000.0f32, 1_000_000.0, -50_000.0] {
            let src = vec![val; rw * rh];
            let mut out = vec![f32::NAN; out_w * out_h];
            eval_spatial_op(SpatialOp::FocalStd, &src, out_w, out_h, radius, &mut out);
            for (i, &v) in out.iter().enumerate() {
                assert_eq!(v, 0.0, "constant {val} at idx {i} should yield exact 0.0");
            }
        }

        // High offset + small +/-1.0 alternation: exact ddof=0 population std matches f64 oracle.
        let mut src = vec![0.0f32; rw * rh];
        for r in 0..rh {
            for c in 0..rw {
                src[r * rw + c] = 100_000.0 + if (r + c) % 2 == 0 { 1.0 } else { -1.0 };
            }
        }
        let mut got = vec![0.0f32; out_w * out_h];
        eval_spatial_op(SpatialOp::FocalStd, &src, out_w, out_h, radius, &mut got);
        let want = naive_focal_2d(SpatialOp::FocalStd, &src, out_w, out_h, radius);
        assert_planes_close(&got, &want, 1e-5, "high_offset_std");
    }

    #[test]
    fn sobel_dx_dy_grad_exact_on_linear_ramp() {
        let (out_w, out_h) = (7, 5);
        let rw = out_w + 2;
        let rh = out_h + 2;
        let (a, b, c) = (3.5f32, -2.25f32, 17.0f32);
        let mut src = vec![0.0f32; rw * rh];
        for r in 0..rh {
            for col in 0..rw {
                src[r * rw + col] = a * (col as f32) + b * (r as f32) + c;
            }
        }

        let mut dx = vec![0.0f32; out_w * out_h];
        let mut dy = vec![0.0f32; out_w * out_h];
        let mut grad = vec![0.0f32; out_w * out_h];
        eval_spatial_op(SpatialOp::Dx, &src, out_w, out_h, 1, &mut dx);
        eval_spatial_op(SpatialOp::Dy, &src, out_w, out_h, 1, &mut dy);
        eval_spatial_op(SpatialOp::Grad, &src, out_w, out_h, 1, &mut grad);

        let expected_grad = ((a as f64).hypot(b as f64)) as f32;
        for i in 0..out_w * out_h {
            assert!((dx[i] - a).abs() < 1e-5, "dx[{i}] = {}, expected {a}", dx[i]);
            assert!((dy[i] - b).abs() < 1e-5, "dy[{i}] = {}, expected {b}", dy[i]);
            assert!(
                (grad[i] - expected_grad).abs() < 1e-5,
                "grad[{i}] = {}, expected {expected_grad}",
                grad[i]
            );
        }
    }

    #[test]
    fn sobel_nan_propagation_respects_stencil_weights() {
        // 3x3 input -> 1x1 output, testing NaN in each of the 9 positions.
        let base = [1.0f32, 2.0, 4.0, 3.0, 5.0, 7.0, 6.0, 8.0, 10.0];
        for pos in 0..9 {
            let mut src = base;
            src[pos] = f32::NAN;

            let mut dx = [0.0f32];
            let mut dy = [0.0f32];
            let mut grad = [0.0f32];
            eval_spatial_op(SpatialOp::Dx, &src, 1, 1, 1, &mut dx);
            eval_spatial_op(SpatialOp::Dy, &src, 1, 1, 1, &mut dy);
            eval_spatial_op(SpatialOp::Grad, &src, 1, 1, 1, &mut grad);

            // Center (pos 4) is checked explicitly for all three ops.
            // Dx ignores N (pos 1) and S (pos 7); Dy ignores W (pos 3) and E (pos 5).
            let dx_should_be_nan = pos != 1 && pos != 7;
            let dy_should_be_nan = pos != 3 && pos != 5;
            assert_eq!(dx[0].is_nan(), dx_should_be_nan, "Dx NaN mismatch at pos {pos}");
            assert_eq!(dy[0].is_nan(), dy_should_be_nan, "Dy NaN mismatch at pos {pos}");
            assert!(grad[0].is_nan(), "Grad must be NaN when pos {pos} is NaN");
        }
    }

    #[test]
    fn focal_scratch_reuse_across_varying_sizes_has_no_stale_state() {
        // Run large -> small -> larger to verify thread-local FOCAL_SCRATCH resizing/slicing.
        for &(out_w, out_h, radius, val) in &[
            (16, 16, 3, 100.0f32),
            (3, 2, 1, -5.0f32),
            (20, 14, 2, 2.5f32),
        ] {
            let rw = out_w + 2 * radius;
            let rh = out_h + 2 * radius;
            let src = vec![val; rw * rh];
            for op in [SpatialOp::FocalMax, SpatialOp::FocalMin, SpatialOp::FocalMean] {
                let mut out = vec![f32::NAN; out_w * out_h];
                eval_spatial_op(op, &src, out_w, out_h, radius, &mut out);
                assert!(out.iter().all(|&v| v == val), "{op:?} stale scratch for {out_w}x{out_h}");
            }
            let mut out = vec![f32::NAN; out_w * out_h];
            eval_spatial_op(SpatialOp::FocalStd, &src, out_w, out_h, radius, &mut out);
            assert!(out.iter().all(|&v| v == 0.0), "FocalStd stale scratch for {out_w}x{out_h}");
        }
    }
}
