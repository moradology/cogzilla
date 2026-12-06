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
mod tests;
