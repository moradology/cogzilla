//! Horizon-angle terrain ray-marching (`svf`, `openness`, `shadows`) and `shaded_relief`
//! ambient sky-occlusion + solar cast-shadow OKLab fusion.
//!
//! All ray marching runs in physical ground metres `(dx_m, dy_m)` with anisotropic pixel
//! stepping `(sin(az) / dx_m, -cos(az) / dy_m)` normalized to <= 1 px along the dominant axis.
//! On clean interior planes (where all elevation samples and neighbor differences are finite),
//! SIMD execution uses a single generic ray-marching kernel in `mod simd` (`eval_horizon_row`,
//! `march_slice`, `march_slice_4x`, `sample_flat_tap_generic`) parameterized over a thin
//! per-architecture `ops` layer (`aarch64` NEON `f32x4`, `x86_64` AVX2+FMA `f32x8`, `wasm32`
//! `simd128` `f32x4`). Planes with non-finite elevations or overflow-prone differences fall back
//! to the finite-checked scalar path (`eval_horizon_row_scalar`) for coastline/`NaN`/`±Inf` safety.

use std::f32::consts::TAU;

use cogzilla_raster::dem::{DemAlgorithm, OpennessKind};


use super::dem::{
    dem_gradient, fast_cbrt_nonneg_f32, hillshade_dot_from_grad, linear_to_srgb_ch,
    oklab_modulate_rgb, srgb_to_linear_lut,
};
use super::rescale_u8;

const RAD_TO_DEG: f32 = 180.0 / std::f32::consts::PI;

#[derive(Debug, Clone, Copy)]
enum TapKind {
    Exact,
    Horiz,
    Vert,
    Bilinear,
}

#[derive(Debug, Clone, Copy)]
struct RayTap {
    ix_off: isize,
    iy_off: isize,
    wx: f32,
    wy: f32,
    inv_dist_m: f32,
    kind: TapKind,
}

#[inline]
fn snap_coord_offset(offset: f32, max_halo: usize) -> (isize, f32) {
    let h_f = max_halo as f32;
    let clamped = offset.clamp(-h_f, h_f);
    if clamped >= h_f - 1e-5 {
        return (max_halo as isize, 0.0);
    }
    if clamped <= -h_f + 1e-5 {
        return (-(max_halo as isize), 0.0);
    }
    let mut i0 = clamped.floor() as isize;
    let mut w = clamped - (i0 as f32);
    if w < 1e-5 {
        w = 0.0;
    } else if w > 1.0 - 1e-5 {
        i0 += 1;
        w = 0.0;
    }
    (i0, w)
}

fn build_ray_taps(
    azimuth_rad: f32,
    dx_m: f32,
    dy_m: f32,
    steps: usize,
    max_halo: usize,
) -> Vec<RayTap> {
    let dx = dx_m.abs().max(1e-9);
    let dy = dy_m.abs().max(1e-9);
    let (sin_a, cos_a) = azimuth_rad.sin_cos();
    let vx = sin_a / dx;
    let vy = -cos_a / dy;
    let max_v = vx.abs().max(vy.abs()).max(1e-12);
    let step_x = vx / max_v;
    let step_y = vy / max_v;
    let ds_m = (step_x * dx).hypot(step_y * dy).max(1e-9);

    let mut taps = Vec::with_capacity(steps);
    for k in 1..=steps {
        let kf = k as f32;
        let (ix_off, wx) = snap_coord_offset(kf * step_x, max_halo);
        let (iy_off, wy) = snap_coord_offset(kf * step_y, max_halo);
        let kind = match (wx > 0.0, wy > 0.0) {
            (false, false) => TapKind::Exact,
            (true, false) => TapKind::Horiz,
            (false, true) => TapKind::Vert,
            (true, true) => TapKind::Bilinear,
        };
        taps.push(RayTap {
            ix_off,
            iy_off,
            wx,
            wy,
            inv_dist_m: 1.0 / (kf * ds_m),
            kind,
        });
    }
    taps
}

#[inline(always)]
fn sample_tap_scalar(elev: &[f32], pad: usize, cx: isize, cy: isize, tap: RayTap) -> f32 {
    let x0 = (cx + tap.ix_off) as usize;
    let y0 = (cy + tap.iy_off) as usize;
    let r0 = y0 * pad + x0;
    match tap.kind {
        TapKind::Exact => elev[r0],
        TapKind::Horiz => {
            let z0 = elev[r0];
            let z1 = elev[r0 + 1];
            if z0.is_finite() && z1.is_finite() {
                z0 + tap.wx * (z1 - z0)
            } else {
                f32::NAN
            }
        }
        TapKind::Vert => {
            let z0 = elev[r0];
            let z1 = elev[r0 + pad];
            if z0.is_finite() && z1.is_finite() {
                z0 + tap.wy * (z1 - z0)
            } else {
                f32::NAN
            }
        }
        TapKind::Bilinear => {
            let z00 = elev[r0];
            let z10 = elev[r0 + 1];
            let z01 = elev[r0 + pad];
            let z11 = elev[r0 + pad + 1];
            if z00.is_finite() && z10.is_finite() && z01.is_finite() && z11.is_finite() {
                let top = z00 + tap.wx * (z10 - z00);
                let bot = z01 + tap.wx * (z11 - z01);
                top + tap.wy * (bot - top)
            } else {
                f32::NAN
            }
        }
    }
}

#[inline(always)]
fn shadow_lit_from_max_tan(max_tan: f32, altitude_deg: f32, penumbra_deg: f32, tan_alt: f32) -> f32 {
    if altitude_deg <= 0.0 && (penumbra_deg <= 1e-4 || altitude_deg <= -0.5 * penumbra_deg) {
        return 0.0;
    }
    if penumbra_deg <= 1e-4 {
        return if max_tan > tan_alt { 0.0 } else { 1.0 };
    }
    let horizon_deg = max_tan.max(0.0).atan() * RAD_TO_DEG;
    let lo = altitude_deg - 0.5 * penumbra_deg;
    let hi = altitude_deg + 0.5 * penumbra_deg;
    let t = ((horizon_deg - lo) / (hi - lo).max(1e-6)).clamp(0.0, 1.0);
    let smooth = t * t * (3.0 - 2.0 * t);
    1.0 - smooth
}

#[cfg_attr(
    not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )),
    allow(dead_code)
)]
#[derive(Debug, Clone, Copy)]
struct FlatTap {
    off: isize,
    wx: f32,
    wy: f32,
    scale: f32,
    kind: TapKind,
}

#[cfg_attr(
    not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )),
    allow(dead_code)
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RayPattern {
    ExactOnly,
    HorizOnly,
    VertOnly,
    Generic,
}

#[cfg_attr(
    not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )),
    allow(dead_code)
)]
#[derive(Debug, Clone)]
struct FlatRay {
    pattern: RayPattern,
    taps: Vec<FlatTap>,
}

#[cfg_attr(
    not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )),
    allow(dead_code)
)]
fn flatten_ray(
    ray: &[RayTap],
    pad: usize,
    halo: usize,
    z_factor: f32,
    all_diffs_finite: bool,
) -> FlatRay {
    let pad_i = pad as isize;
    let halo_i = halo as isize;
    let mut taps = Vec::with_capacity(ray.len());
    let mut all_exact = true;
    let mut can_horiz = all_diffs_finite;
    let mut can_vert = all_diffs_finite;

    for &t in ray {
        let off = t.iy_off * pad_i + t.ix_off;
        match t.kind {
            TapKind::Exact => {
                if t.ix_off >= halo_i {
                    can_horiz = false;
                }
                if t.iy_off >= halo_i {
                    can_vert = false;
                }
            }
            TapKind::Horiz => {
                all_exact = false;
                can_vert = false;
            }
            TapKind::Vert => {
                all_exact = false;
                can_horiz = false;
            }
            TapKind::Bilinear => {
                all_exact = false;
                can_horiz = false;
                can_vert = false;
            }
        }
        taps.push(FlatTap {
            off,
            wx: t.wx,
            wy: t.wy,
            scale: z_factor * t.inv_dist_m,
            kind: t.kind,
        });
    }

    let pattern = if all_exact {
        RayPattern::ExactOnly
    } else if can_horiz {
        RayPattern::HorizOnly
    } else if can_vert {
        RayPattern::VertOnly
    } else {
        RayPattern::Generic
    };

    FlatRay { pattern, taps }
}

/// Fast check whether `max(elev) - min(elev)` is finite (guarantees `z1 - z0` cannot overflow
/// to `±Inf`, preventing `Inf * 0.0 = NaN` on exact taps inside `HorizOnly`/`VertOnly` rays).
#[cfg_attr(
    not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )),
    allow(dead_code)
)]
#[inline]
fn plane_diffs_finite(elev: &[f32]) -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        if elev.len() >= 8 {
            return unsafe { plane_diffs_finite_neon(elev) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if elev.len() >= 16 && std::is_x86_feature_detected!("avx2") {
            return unsafe { plane_diffs_finite_avx2(elev) };
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if elev.len() >= 8 {
            return unsafe { plane_diffs_finite_wasm(elev) };
        }
    }
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for &v in elev {
        if !v.is_finite() {
            return false;
        }
        if v < lo {
            lo = v;
        }
        if v > hi {
            hi = v;
        }
    }
    (hi - lo).is_finite()
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
unsafe fn plane_diffs_finite_wasm(elev: &[f32]) -> bool {
    use core::arch::wasm32::*;
    unsafe {
        let mut vmin = f32x4_splat(f32::INFINITY);
        let mut vmax = f32x4_splat(f32::NEG_INFINITY);
        let mut vfin = f32x4_splat(0.0);
        let ptr = elev.as_ptr();
        let n = elev.len();
        let mut i = 0usize;
        while i + 8 <= n {
            let v0 = v128_load(ptr.add(i) as *const v128);
            let v1 = v128_load(ptr.add(i + 4) as *const v128);
            vfin = f32x4_add(vfin, f32x4_add(f32x4_sub(v0, v0), f32x4_sub(v1, v1)));
            vmin = f32x4_pmin(vmin, f32x4_pmin(v0, v1));
            vmax = f32x4_pmax(vmax, f32x4_pmax(v0, v1));
            i += 8;
        }
        let mut fin_arr = [0.0f32; 4];
        v128_store(fin_arr.as_mut_ptr() as *mut v128, vfin);
        if !(fin_arr[0] + fin_arr[1] + fin_arr[2] + fin_arr[3]).is_finite() {
            return false;
        }
        let mut lo_arr = [0.0f32; 4];
        let mut hi_arr = [0.0f32; 4];
        v128_store(lo_arr.as_mut_ptr() as *mut v128, vmin);
        v128_store(hi_arr.as_mut_ptr() as *mut v128, vmax);
        let mut lo = lo_arr[0].min(lo_arr[1]).min(lo_arr[2]).min(lo_arr[3]);
        let mut hi = hi_arr[0].max(hi_arr[1]).max(hi_arr[2]).max(hi_arr[3]);
        while i < n {
            let v = *ptr.add(i);
            if !v.is_finite() {
                return false;
            }
            if v < lo {
                lo = v;
            }
            if v > hi {
                hi = v;
            }
            i += 1;
        }
        (hi - lo).is_finite()
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn plane_diffs_finite_neon(elev: &[f32]) -> bool {
    use std::arch::aarch64::*;
    unsafe {
        let mut vmin = vdupq_n_f32(f32::INFINITY);
        let mut vmax = vdupq_n_f32(f32::NEG_INFINITY);
        let mut vfin = vdupq_n_f32(0.0);
        let ptr = elev.as_ptr();
        let n = elev.len();
        let mut i = 0usize;
        while i + 8 <= n {
            let v0 = vld1q_f32(ptr.add(i));
            let v1 = vld1q_f32(ptr.add(i + 4));
            vfin = vaddq_f32(vfin, vaddq_f32(vsubq_f32(v0, v0), vsubq_f32(v1, v1)));
            vmin = vminq_f32(vmin, vminq_f32(v0, v1));
            vmax = vmaxq_f32(vmax, vmaxq_f32(v0, v1));
            i += 8;
        }
        if !vaddvq_f32(vfin).is_finite() {
            return false;
        }
        let mut lo = vminvq_f32(vmin);
        let mut hi = vmaxvq_f32(vmax);
        while i < n {
            let v = *ptr.add(i);
            if !v.is_finite() {
                return false;
            }
            if v < lo {
                lo = v;
            }
            if v > hi {
                hi = v;
            }
            i += 1;
        }
        (hi - lo).is_finite()
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn plane_diffs_finite_avx2(elev: &[f32]) -> bool {
    use std::arch::x86_64::*;
    unsafe {
        let mut vmin = _mm256_set1_ps(f32::INFINITY);
        let mut vmax = _mm256_set1_ps(f32::NEG_INFINITY);
        let mut vfin = _mm256_setzero_ps();
        let ptr = elev.as_ptr();
        let n = elev.len();
        let mut i = 0usize;
        while i + 16 <= n {
            let v0 = _mm256_loadu_ps(ptr.add(i));
            let v1 = _mm256_loadu_ps(ptr.add(i + 8));
            let d0 = _mm256_sub_ps(v0, v0);
            let d1 = _mm256_sub_ps(v1, v1);
            vfin = _mm256_add_ps(vfin, _mm256_add_ps(d0, d1));
            vmin = _mm256_min_ps(vmin, _mm256_min_ps(v0, v1));
            vmax = _mm256_max_ps(vmax, _mm256_max_ps(v0, v1));
            i += 16;
        }
        let mut fin_arr = [0.0f32; 8];
        _mm256_storeu_ps(fin_arr.as_mut_ptr(), vfin);
        if !fin_arr.iter().copied().sum::<f32>().is_finite() {
            return false;
        }
        let mut lo_arr = [0.0f32; 8];
        let mut hi_arr = [0.0f32; 8];
        _mm256_storeu_ps(lo_arr.as_mut_ptr(), vmin);
        _mm256_storeu_ps(hi_arr.as_mut_ptr(), vmax);
        let mut lo = lo_arr[0];
        let mut hi = hi_arr[0];
        for k in 1..8 {
            if lo_arr[k] < lo {
                lo = lo_arr[k];
            }
            if hi_arr[k] > hi {
                hi = hi_arr[k];
            }
        }
        while i < n {
            let v = *ptr.add(i);
            if !v.is_finite() {
                return false;
            }
            if v < lo {
                lo = v;
            }
            if v > hi {
                hi = v;
            }
            i += 1;
        }
        (hi - lo).is_finite()
    }
}

/// Compute conservative `(lit_tan, sat_tan)` thresholds for penumbra shadows:
/// - `max_tan <= lit_tan` guarantees `shadow_lit_from_max_tan == 1.0`
/// - `max_tan >= sat_tan` guarantees `shadow_lit_from_max_tan == 0.0`
#[cfg_attr(
    not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )),
    allow(dead_code)
)]
#[inline]
fn penumbra_tan_bounds(altitude_deg: f32, penumbra_deg: f32, tan_alt: f32) -> (f32, f32) {
    let lo_deg = altitude_deg - 0.5 * penumbra_deg;
    let hi_deg = altitude_deg + 0.5 * penumbra_deg;
    let lit_tan = if lo_deg <= 0.0 {
        f32::NEG_INFINITY
    } else {
        let cand = (lo_deg - 0.02).max(0.0).to_radians().tan();
        if shadow_lit_from_max_tan(cand, altitude_deg, penumbra_deg, tan_alt) == 1.0 {
            cand
        } else {
            f32::NEG_INFINITY
        }
    };
    let sat_tan = if hi_deg >= 89.9 {
        f32::INFINITY
    } else {
        let cand = (hi_deg + 0.02).to_radians().tan();
        if cand.is_finite()
            && shadow_lit_from_max_tan(cand, altitude_deg, penumbra_deg, tan_alt) == 0.0
        {
            cand
        } else {
            f32::INFINITY
        }
    };
    (lit_tan, sat_tan)
}

#[cfg_attr(
    not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )),
    allow(dead_code)
)]
enum FlatOp<'a> {
    Svf {
        rays: &'a [FlatRay],
    },
    Openness {
        kind: OpennessKind,
        rays: &'a [FlatRay],
    },
    Shadows {
        ray: &'a FlatRay,
        altitude_deg: f32,
        penumbra_deg: f32,
        tan_alt: f32,
        lit_tan: f32,
        sat_tan: f32,
    },
}

#[derive(Debug, Clone, Copy)]
enum HorizonOp<'a> {
    Svf {
        rays: &'a [Vec<RayTap>],
        z_factor: f32,
    },
    Openness {
        kind: OpennessKind,
        rays: &'a [Vec<RayTap>],
        z_factor: f32,
    },
    Shadows {
        ray: &'a [RayTap],
        altitude_deg: f32,
        penumbra_deg: f32,
        z_factor: f32,
    },
}

#[allow(clippy::too_many_arguments)]
fn eval_horizon_row_scalar(
    elev: &[f32],
    w: usize,
    pad: usize,
    halo: usize,
    py: usize,
    start_px: usize,
    op: HorizonOp<'_>,
    out_row: &mut [f32],
) {
    let cy = (py + halo) as isize;
    let center_row = (py + halo) * pad;
    for px in start_px..w {
        let z_c = elev[center_row + halo + px];
        if !z_c.is_finite() {
            out_row[px] = f32::NAN;
            continue;
        }
        let cx = (px + halo) as isize;
        out_row[px] = match op {
            HorizonOp::Svf { rays, z_factor } => {
                let d_count = rays.len().max(1);
                let mut sum_sin = 0.0f32;
                for ray in rays {
                    let mut max_tan = 0.0f32;
                    for &tap in ray {
                        let z_k = sample_tap_scalar(elev, pad, cx, cy, tap);
                        if !z_k.is_finite() {
                            break;
                        }
                        let slope_tan = z_factor * (z_k - z_c) * tap.inv_dist_m;
                        max_tan = max_tan.max(slope_tan);
                    }
                    if max_tan > 1e18 {
                        sum_sin += 1.0;
                    } else if max_tan > 0.0 {
                        sum_sin += max_tan / (1.0 + max_tan * max_tan).sqrt();
                    }
                }
                (1.0 - sum_sin / (d_count as f32)).clamp(0.0, 1.0)
            }
            HorizonOp::Openness {
                kind,
                rays,
                z_factor,
            } => {
                let d_count = rays.len().max(1);
                let mut sum_deg = 0.0f32;
                for ray in rays {
                    let mut extreme = match kind {
                        OpennessKind::Positive => f32::NEG_INFINITY,
                        OpennessKind::Negative => f32::INFINITY,
                    };
                    let mut has_valid = false;
                    for &tap in ray {
                        let z_k = sample_tap_scalar(elev, pad, cx, cy, tap);
                        if !z_k.is_finite() {
                            continue;
                        }
                        let slope_tan = z_factor * (z_k - z_c) * tap.inv_dist_m;
                        extreme = match kind {
                            OpennessKind::Positive => extreme.max(slope_tan),
                            OpennessKind::Negative => extreme.min(slope_tan),
                        };
                        has_valid = true;
                    }
                    let deg = if has_valid {
                        let theta = extreme.atan() * RAD_TO_DEG;
                        match kind {
                            OpennessKind::Positive => 90.0 - theta,
                            OpennessKind::Negative => 90.0 + theta,
                        }
                    } else {
                        90.0
                    };
                    sum_deg += deg;
                }
                (sum_deg / (d_count as f32)).clamp(0.0, 180.0)
            }
            HorizonOp::Shadows {
                ray,
                altitude_deg,
                penumbra_deg,
                z_factor,
            } => {
                if altitude_deg <= 0.0 && (penumbra_deg <= 1e-4 || altitude_deg <= -0.5 * penumbra_deg)
                {
                    0.0
                } else {
                    let tan_alt = altitude_deg.to_radians().tan();
                    let mut max_tan = 0.0f32;
                    for &tap in ray {
                        let z_k = sample_tap_scalar(elev, pad, cx, cy, tap);
                        if !z_k.is_finite() {
                            break;
                        }
                        let slope_tan = z_factor * (z_k - z_c) * tap.inv_dist_m;
                        max_tan = max_tan.max(slope_tan);
                    }
                    shadow_lit_from_max_tan(max_tan, altitude_deg, penumbra_deg, tan_alt)
                }
            }
        };
    }
}

#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
mod simd {
    use super::{
        FlatOp, FlatTap, OpennessKind, RAD_TO_DEG, RayPattern, TapKind, shadow_lit_from_max_tan,
    };

    #[cfg(target_arch = "aarch64")]
    pub(super) mod ops {
        use std::arch::aarch64::*;

        pub(super) const LANES: usize = 4;
        pub(super) type V = float32x4_t;
        pub(super) type Mask = uint32x4_t;

        #[inline(always)]
        pub(super) unsafe fn splat(x: f32) -> V {
            unsafe { vdupq_n_f32(x) }
        }
        #[inline(always)]
        pub(super) unsafe fn load(ptr: *const f32) -> V {
            unsafe { vld1q_f32(ptr) }
        }
        #[inline(always)]
        pub(super) unsafe fn store(ptr: *mut f32, v: V) {
            unsafe { vst1q_f32(ptr, v) }
        }
        #[inline(always)]
        pub(super) unsafe fn add(a: V, b: V) -> V {
            unsafe { vaddq_f32(a, b) }
        }
        #[inline(always)]
        pub(super) unsafe fn sub(a: V, b: V) -> V {
            unsafe { vsubq_f32(a, b) }
        }
        #[inline(always)]
        pub(super) unsafe fn mul(a: V, b: V) -> V {
            unsafe { vmulq_f32(a, b) }
        }
        #[inline(always)]
        pub(super) unsafe fn div(a: V, b: V) -> V {
            unsafe { vdivq_f32(a, b) }
        }
        /// Computes `a * b + c`.
        #[inline(always)]
        pub(super) unsafe fn fma(a: V, b: V, c: V) -> V {
            unsafe { vfmaq_f32(c, a, b) }
        }
        /// Computes `c - a * b`.
        #[inline(always)]
        pub(super) unsafe fn fnmadd(a: V, b: V, c: V) -> V {
            unsafe { vfmsq_f32(c, a, b) }
        }
        #[inline(always)]
        pub(super) unsafe fn max(a: V, b: V) -> V {
            unsafe { vmaxq_f32(a, b) }
        }
        #[inline(always)]
        pub(super) unsafe fn min(a: V, b: V) -> V {
            unsafe { vminq_f32(a, b) }
        }
        #[inline(always)]
        pub(super) unsafe fn abs_and_sign(x: V) -> (V, Mask) {
            unsafe {
                let sign = vandq_u32(vreinterpretq_u32_f32(x), vdupq_n_u32(0x8000_0000));
                (vabsq_f32(x), sign)
            }
        }
        #[inline(always)]
        pub(super) unsafe fn apply_sign(x: V, sign: Mask) -> V {
            unsafe { vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(x), sign)) }
        }
        #[inline(always)]
        pub(super) unsafe fn gt(a: V, b: V) -> Mask {
            unsafe { vcgtq_f32(a, b) }
        }
        #[inline(always)]
        pub(super) unsafe fn ge(a: V, b: V) -> Mask {
            unsafe { vcgeq_f32(a, b) }
        }
        #[inline(always)]
        pub(super) unsafe fn le(a: V, b: V) -> Mask {
            unsafe { vcleq_f32(a, b) }
        }
        #[inline(always)]
        pub(super) unsafe fn select(mask: Mask, if_true: V, if_false: V) -> V {
            unsafe { vbslq_f32(mask, if_true, if_false) }
        }
        #[inline(always)]
        pub(super) unsafe fn all_true(mask: Mask) -> bool {
            unsafe { vminvq_u32(mask) != 0 }
        }
        /// `max_tan / sqrt(1 + max_tan^2)` using NEON `vrsqrteq_f32` + 2 Newton-Raphson steps (~24-bit).
        #[inline(always)]
        pub(super) unsafe fn sin_atan_nonneg(max_tan: V) -> V {
            unsafe {
                let v_one = vdupq_n_f32(1.0);
                let x2_1 = vfmaq_f32(v_one, max_tan, max_tan);
                let r0 = vrsqrteq_f32(x2_1);
                let r1 = vmulq_f32(r0, vrsqrtsq_f32(vmulq_f32(x2_1, r0), r0));
                let r2 = vmulq_f32(r1, vrsqrtsq_f32(vmulq_f32(x2_1, r1), r1));
                let res = vmulq_f32(max_tan, r2);
                let huge = vcgtq_f32(max_tan, vdupq_n_f32(1e18));
                vbslq_f32(huge, v_one, res)
            }
        }
        /// Load 4 consecutive vectors and their +1-shifted right neighbors without reading past `p + 16`.
        #[inline(always)]
        pub(super) unsafe fn load_horiz_4x(p: *const f32) -> ([V; 4], [V; 4]) {
            unsafe {
                let l0 = vld1q_f32(p);
                let l1 = vld1q_f32(p.add(4));
                let l2 = vld1q_f32(p.add(8));
                let l3 = vld1q_f32(p.add(12));
                let r0 = vextq_f32::<1>(l0, l1);
                let r1 = vextq_f32::<1>(l1, l2);
                let r2 = vextq_f32::<1>(l2, l3);
                let r3 = vld1q_f32(p.add(13));
                ([l0, l1, l2, l3], [r0, r1, r2, r3])
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    pub(super) mod ops {
        use std::arch::x86_64::*;

        pub(super) const LANES: usize = 8;
        pub(super) type V = __m256;
        pub(super) type Mask = __m256;

        #[target_feature(enable = "avx2", enable = "fma")]
        #[inline]
        pub(super) unsafe fn splat(x: f32) -> V {
            _mm256_set1_ps(x)
        }
        #[target_feature(enable = "avx2", enable = "fma")]
        #[inline]
        pub(super) unsafe fn load(ptr: *const f32) -> V {
            unsafe { _mm256_loadu_ps(ptr) }
        }
        #[target_feature(enable = "avx2", enable = "fma")]
        #[inline]
        pub(super) unsafe fn store(ptr: *mut f32, v: V) {
            unsafe { _mm256_storeu_ps(ptr, v) }
        }
        #[target_feature(enable = "avx2", enable = "fma")]
        #[inline]
        pub(super) unsafe fn add(a: V, b: V) -> V {
            _mm256_add_ps(a, b)
        }
        #[target_feature(enable = "avx2", enable = "fma")]
        #[inline]
        pub(super) unsafe fn sub(a: V, b: V) -> V {
            _mm256_sub_ps(a, b)
        }
        #[target_feature(enable = "avx2", enable = "fma")]
        #[inline]
        pub(super) unsafe fn mul(a: V, b: V) -> V {
            _mm256_mul_ps(a, b)
        }
        #[target_feature(enable = "avx2", enable = "fma")]
        #[inline]
        pub(super) unsafe fn div(a: V, b: V) -> V {
            _mm256_div_ps(a, b)
        }
        /// Computes `a * b + c`.
        #[target_feature(enable = "avx2", enable = "fma")]
        #[inline]
        pub(super) unsafe fn fma(a: V, b: V, c: V) -> V {
            _mm256_fmadd_ps(a, b, c)
        }
        /// Computes `c - a * b`.
        #[target_feature(enable = "avx2", enable = "fma")]
        #[inline]
        pub(super) unsafe fn fnmadd(a: V, b: V, c: V) -> V {
            _mm256_fnmadd_ps(a, b, c)
        }
        #[target_feature(enable = "avx2", enable = "fma")]
        #[inline]
        pub(super) unsafe fn max(a: V, b: V) -> V {
            _mm256_max_ps(a, b)
        }
        #[target_feature(enable = "avx2", enable = "fma")]
        #[inline]
        pub(super) unsafe fn min(a: V, b: V) -> V {
            _mm256_min_ps(a, b)
        }
        #[target_feature(enable = "avx2", enable = "fma")]
        #[inline]
        pub(super) unsafe fn abs_and_sign(x: V) -> (V, Mask) {
            let sign_mask = _mm256_set1_ps(-0.0);
            (_mm256_andnot_ps(sign_mask, x), _mm256_and_ps(x, sign_mask))
        }
        #[target_feature(enable = "avx2", enable = "fma")]
        #[inline]
        pub(super) unsafe fn apply_sign(x: V, sign: Mask) -> V {
            _mm256_or_ps(x, sign)
        }
        #[target_feature(enable = "avx2", enable = "fma")]
        #[inline]
        pub(super) unsafe fn gt(a: V, b: V) -> Mask {
            _mm256_cmp_ps::<_CMP_GT_OQ>(a, b)
        }
        #[target_feature(enable = "avx2", enable = "fma")]
        #[inline]
        pub(super) unsafe fn ge(a: V, b: V) -> Mask {
            _mm256_cmp_ps::<_CMP_GE_OQ>(a, b)
        }
        #[target_feature(enable = "avx2", enable = "fma")]
        #[inline]
        pub(super) unsafe fn le(a: V, b: V) -> Mask {
            _mm256_cmp_ps::<_CMP_LE_OQ>(a, b)
        }
        #[target_feature(enable = "avx2", enable = "fma")]
        #[inline]
        pub(super) unsafe fn select(mask: Mask, if_true: V, if_false: V) -> V {
            _mm256_blendv_ps(if_false, if_true, mask)
        }
        #[target_feature(enable = "avx2", enable = "fma")]
        #[inline]
        pub(super) unsafe fn all_true(mask: Mask) -> bool {
            _mm256_movemask_ps(mask) == 0xff
        }
        /// `max_tan / sqrt(1 + max_tan^2)` using `_mm256_rsqrt_ps` + 1 Newton-Raphson step (~23-bit).
        #[target_feature(enable = "avx2", enable = "fma")]
        #[inline]
        pub(super) unsafe fn sin_atan_nonneg(max_tan: V) -> V {
            let v_one = _mm256_set1_ps(1.0);
            let v_half = _mm256_set1_ps(0.5);
            let v_three_half = _mm256_set1_ps(1.5);
            let x2_1 = _mm256_fmadd_ps(max_tan, max_tan, v_one);
            let r0 = _mm256_rsqrt_ps(x2_1);
            let r = _mm256_mul_ps(
                r0,
                _mm256_fnmadd_ps(_mm256_mul_ps(v_half, x2_1), _mm256_mul_ps(r0, r0), v_three_half),
            );
            let res = _mm256_mul_ps(max_tan, r);
            let huge = _mm256_cmp_ps::<_CMP_GT_OQ>(max_tan, _mm256_set1_ps(1e18));
            _mm256_blendv_ps(res, v_one, huge)
        }
        /// Load 4 consecutive 8-lane vectors and their +1-shifted right neighbors.
        #[target_feature(enable = "avx2", enable = "fma")]
        #[inline]
        pub(super) unsafe fn load_horiz_4x(p: *const f32) -> ([V; 4], [V; 4]) {
            unsafe {
                (
                    [
                        _mm256_loadu_ps(p),
                        _mm256_loadu_ps(p.add(8)),
                        _mm256_loadu_ps(p.add(16)),
                        _mm256_loadu_ps(p.add(24)),
                    ],
                    [
                        _mm256_loadu_ps(p.add(1)),
                        _mm256_loadu_ps(p.add(9)),
                        _mm256_loadu_ps(p.add(17)),
                        _mm256_loadu_ps(p.add(25)),
                    ],
                )
            }
        }
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    pub(super) mod ops {
        use core::arch::wasm32::*;

        pub(super) const LANES: usize = 4;
        pub(super) type V = v128;
        pub(super) type Mask = v128;

        #[inline(always)]
        pub(super) unsafe fn splat(x: f32) -> V {
            f32x4_splat(x)
        }
        #[inline(always)]
        pub(super) unsafe fn load(ptr: *const f32) -> V {
            unsafe { v128_load(ptr as *const v128) }
        }
        #[inline(always)]
        pub(super) unsafe fn store(ptr: *mut f32, v: V) {
            unsafe { v128_store(ptr as *mut v128, v) }
        }
        #[inline(always)]
        pub(super) unsafe fn add(a: V, b: V) -> V {
            f32x4_add(a, b)
        }
        #[inline(always)]
        pub(super) unsafe fn sub(a: V, b: V) -> V {
            f32x4_sub(a, b)
        }
        #[inline(always)]
        pub(super) unsafe fn mul(a: V, b: V) -> V {
            f32x4_mul(a, b)
        }
        #[inline(always)]
        pub(super) unsafe fn div(a: V, b: V) -> V {
            f32x4_div(a, b)
        }
        /// Computes `a * b + c`.
        #[inline(always)]
        pub(super) unsafe fn fma(a: V, b: V, c: V) -> V {
            f32x4_add(f32x4_mul(a, b), c)
        }
        /// Computes `c - a * b`.
        #[inline(always)]
        pub(super) unsafe fn fnmadd(a: V, b: V, c: V) -> V {
            f32x4_sub(c, f32x4_mul(a, b))
        }
        #[inline(always)]
        pub(super) unsafe fn max(a: V, b: V) -> V {
            f32x4_pmax(a, b)
        }
        #[inline(always)]
        pub(super) unsafe fn min(a: V, b: V) -> V {
            f32x4_pmin(a, b)
        }
        #[inline(always)]
        pub(super) unsafe fn abs_and_sign(x: V) -> (V, Mask) {
            let sign = v128_and(x, u32x4_splat(0x8000_0000));
            (f32x4_abs(x), sign)
        }
        #[inline(always)]
        pub(super) unsafe fn apply_sign(x: V, sign: Mask) -> V {
            v128_or(x, sign)
        }
        #[inline(always)]
        pub(super) unsafe fn gt(a: V, b: V) -> Mask {
            f32x4_gt(a, b)
        }
        #[inline(always)]
        pub(super) unsafe fn ge(a: V, b: V) -> Mask {
            f32x4_ge(a, b)
        }
        #[inline(always)]
        pub(super) unsafe fn le(a: V, b: V) -> Mask {
            f32x4_le(a, b)
        }
        #[inline(always)]
        pub(super) unsafe fn select(mask: Mask, if_true: V, if_false: V) -> V {
            v128_bitselect(if_true, if_false, mask)
        }
        #[inline(always)]
        pub(super) unsafe fn all_true(mask: Mask) -> bool {
            u32x4_all_true(mask)
        }
        /// `max_tan / sqrt(1 + max_tan^2)` using WASM SIMD128 `f32x4_sqrt` + `f32x4_div`.
        #[inline(always)]
        pub(super) unsafe fn sin_atan_nonneg(max_tan: V) -> V {
            let v_one = f32x4_splat(1.0);
            let denom = f32x4_sqrt(f32x4_add(v_one, f32x4_mul(max_tan, max_tan)));
            let res = f32x4_div(max_tan, denom);
            let huge = f32x4_gt(max_tan, f32x4_splat(1e18));
            v128_bitselect(v_one, res, huge)
        }
        /// Load 4 consecutive vectors and their +1-shifted right neighbors without reading past `p + 16`.
        #[inline(always)]
        pub(super) unsafe fn load_horiz_4x(p: *const f32) -> ([V; 4], [V; 4]) {
            unsafe {
                let l0 = v128_load(p as *const v128);
                let l1 = v128_load(p.add(4) as *const v128);
                let l2 = v128_load(p.add(8) as *const v128);
                let l3 = v128_load(p.add(12) as *const v128);
                let r0 = u32x4_shuffle::<1, 2, 3, 4>(l0, l1);
                let r1 = u32x4_shuffle::<1, 2, 3, 4>(l1, l2);
                let r2 = u32x4_shuffle::<1, 2, 3, 4>(l2, l3);
                let r3 = v128_load(p.add(13) as *const v128);
                ([l0, l1, l2, l3], [r0, r1, r2, r3])
            }
        }
    }

    #[cfg(test)]
    pub(super) const LANES: usize = ops::LANES;

    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2", enable = "fma"))]
    #[cfg_attr(not(target_arch = "x86_64"), inline(always))]
    #[cfg_attr(target_arch = "x86_64", inline)]
    unsafe fn combine<const IS_MIN: bool>(acc: ops::V, slope: ops::V) -> ops::V {
        unsafe {
            if IS_MIN {
                ops::min(acc, slope)
            } else {
                ops::max(acc, slope)
            }
        }
    }

    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2", enable = "fma"))]
    #[cfg_attr(not(target_arch = "x86_64"), inline(always))]
    #[cfg_attr(target_arch = "x86_64", inline)]
    unsafe fn sample_flat_tap_generic(base_ptr: *const f32, pad: usize, tap: FlatTap) -> ops::V {
        unsafe {
            let p0 = base_ptr.offset(tap.off);
            match tap.kind {
                TapKind::Exact => ops::load(p0),
                TapKind::Horiz => {
                    let z0 = ops::load(p0);
                    let z1 = ops::load(p0.add(1));
                    ops::fma(ops::sub(z1, z0), ops::splat(tap.wx), z0)
                }
                TapKind::Vert => {
                    let z0 = ops::load(p0);
                    let z1 = ops::load(p0.add(pad));
                    ops::fma(ops::sub(z1, z0), ops::splat(tap.wy), z0)
                }
                TapKind::Bilinear => {
                    let z00 = ops::load(p0);
                    let z10 = ops::load(p0.add(1));
                    let z01 = ops::load(p0.add(pad));
                    let z11 = ops::load(p0.add(pad + 1));
                    let v_wx = ops::splat(tap.wx);
                    let v_wy = ops::splat(tap.wy);
                    let top = ops::fma(ops::sub(z10, z00), v_wx, z00);
                    let bot = ops::fma(ops::sub(z11, z01), v_wx, z01);
                    ops::fma(ops::sub(bot, top), v_wy, top)
                }
            }
        }
    }

    /// Vectorized `atan(x)` using Cephes 3-interval range reduction.
    /// Max error < 2e-7 rad (< 1.2e-5 deg) across all finite `f32` and `±Inf`.
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2", enable = "fma"))]
    #[cfg_attr(not(target_arch = "x86_64"), inline(always))]
    #[cfg_attr(target_arch = "x86_64", inline)]
    pub(super) unsafe fn atan_ps(x: ops::V) -> ops::V {
        unsafe {
            let (ax, sign) = ops::abs_and_sign(x);

            let v_one = ops::splat(1.0);
            let t_hi = ops::splat(2.414_213_7); // tan(3*pi/8)
            let t_lo = ops::splat(0.414_213_57); // tan(pi/8)
            let pi_2 = ops::splat(std::f32::consts::FRAC_PI_2);
            let pi_4 = ops::splat(std::f32::consts::FRAC_PI_4);

            let gt_hi = ops::gt(ax, t_hi);
            let gt_lo = ops::gt(ax, t_lo);

            // Mid interval: z = (ax - 1) / (ax + 1), offset = pi/4
            let z_mid = ops::div(ops::sub(ax, v_one), ops::add(ax, v_one));
            // High interval: z = -1 / ax, offset = pi/2
            let z_hi = ops::div(ops::splat(-1.0), ax);

            let z = ops::select(gt_hi, z_hi, ops::select(gt_lo, z_mid, ax));
            let offset = ops::select(gt_hi, pi_2, ops::select(gt_lo, pi_4, ops::splat(0.0)));

            // Degree-9 odd Cephes minimax polynomial on [-tan(pi/8), tan(pi/8)]
            let z2 = ops::mul(z, z);
            let mut p = ops::splat(8.053_744_6e-2);
            p = ops::fma(p, z2, ops::splat(-1.387_768_5e-1));
            p = ops::fma(p, z2, ops::splat(1.997_771_1e-1));
            p = ops::fma(p, z2, ops::splat(-3.333_295e-1));
            let poly = ops::fma(ops::mul(p, z2), z, z);

            ops::apply_sign(ops::add(offset, poly), sign)
        }
    }

    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2", enable = "fma"))]
    #[cfg_attr(not(target_arch = "x86_64"), inline(always))]
    #[cfg_attr(target_arch = "x86_64", inline)]
    unsafe fn march_slice<const IS_MIN: bool>(
        base_ptr: *const f32,
        pad: usize,
        z_c: ops::V,
        pattern: RayPattern,
        taps: &[FlatTap],
        mut acc: ops::V,
    ) -> ops::V {
        unsafe {
            match pattern {
                RayPattern::ExactOnly => {
                    for t in taps {
                        let z_k = ops::load(base_ptr.offset(t.off));
                        let slope = ops::mul(ops::sub(z_k, z_c), ops::splat(t.scale));
                        acc = combine::<IS_MIN>(acc, slope);
                    }
                }
                RayPattern::HorizOnly => {
                    for t in taps {
                        let p0 = base_ptr.offset(t.off);
                        let z0 = ops::load(p0);
                        let z1 = ops::load(p0.add(1));
                        let z_k = ops::fma(ops::sub(z1, z0), ops::splat(t.wx), z0);
                        let slope = ops::mul(ops::sub(z_k, z_c), ops::splat(t.scale));
                        acc = combine::<IS_MIN>(acc, slope);
                    }
                }
                RayPattern::VertOnly => {
                    for t in taps {
                        let p0 = base_ptr.offset(t.off);
                        let z0 = ops::load(p0);
                        let z1 = ops::load(p0.add(pad));
                        let z_k = ops::fma(ops::sub(z1, z0), ops::splat(t.wy), z0);
                        let slope = ops::mul(ops::sub(z_k, z_c), ops::splat(t.scale));
                        acc = combine::<IS_MIN>(acc, slope);
                    }
                }
                RayPattern::Generic => {
                    for &t in taps {
                        let z_k = sample_flat_tap_generic(base_ptr, pad, t);
                        let slope = ops::mul(ops::sub(z_k, z_c), ops::splat(t.scale));
                        acc = combine::<IS_MIN>(acc, slope);
                    }
                }
            }
            acc
        }
    }

    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2", enable = "fma"))]
    #[cfg_attr(not(target_arch = "x86_64"), inline(always))]
    #[cfg_attr(target_arch = "x86_64", inline)]
    unsafe fn march_slice_4x<const IS_MIN: bool>(
        base_ptr: *const f32,
        pad: usize,
        z_c: [ops::V; 4],
        pattern: RayPattern,
        taps: &[FlatTap],
        mut acc: [ops::V; 4],
    ) -> [ops::V; 4] {
        const L: usize = ops::LANES;
        unsafe {
            match pattern {
                RayPattern::ExactOnly => {
                    for t in taps {
                        let p = base_ptr.offset(t.off);
                        let sc = ops::splat(t.scale);
                        acc[0] =
                            combine::<IS_MIN>(acc[0], ops::mul(ops::sub(ops::load(p), z_c[0]), sc));
                        acc[1] = combine::<IS_MIN>(
                            acc[1],
                            ops::mul(ops::sub(ops::load(p.add(L)), z_c[1]), sc),
                        );
                        acc[2] = combine::<IS_MIN>(
                            acc[2],
                            ops::mul(ops::sub(ops::load(p.add(2 * L)), z_c[2]), sc),
                        );
                        acc[3] = combine::<IS_MIN>(
                            acc[3],
                            ops::mul(ops::sub(ops::load(p.add(3 * L)), z_c[3]), sc),
                        );
                    }
                }
                RayPattern::HorizOnly => {
                    for t in taps {
                        let p = base_ptr.offset(t.off);
                        let wx = ops::splat(t.wx);
                        let sc = ops::splat(t.scale);
                        let (l, r) = ops::load_horiz_4x(p);
                        let z0 = ops::fma(ops::sub(r[0], l[0]), wx, l[0]);
                        let z1 = ops::fma(ops::sub(r[1], l[1]), wx, l[1]);
                        let z2 = ops::fma(ops::sub(r[2], l[2]), wx, l[2]);
                        let z3 = ops::fma(ops::sub(r[3], l[3]), wx, l[3]);
                        acc[0] = combine::<IS_MIN>(acc[0], ops::mul(ops::sub(z0, z_c[0]), sc));
                        acc[1] = combine::<IS_MIN>(acc[1], ops::mul(ops::sub(z1, z_c[1]), sc));
                        acc[2] = combine::<IS_MIN>(acc[2], ops::mul(ops::sub(z2, z_c[2]), sc));
                        acc[3] = combine::<IS_MIN>(acc[3], ops::mul(ops::sub(z3, z_c[3]), sc));
                    }
                }
                RayPattern::VertOnly => {
                    for t in taps {
                        let p = base_ptr.offset(t.off);
                        let p1 = p.add(pad);
                        let wy = ops::splat(t.wy);
                        let sc = ops::splat(t.scale);
                        for k in 0..4 {
                            let off = k * L;
                            let top = ops::load(p.add(off));
                            let bot = ops::load(p1.add(off));
                            let z = ops::fma(ops::sub(bot, top), wy, top);
                            acc[k] = combine::<IS_MIN>(acc[k], ops::mul(ops::sub(z, z_c[k]), sc));
                        }
                    }
                }
                RayPattern::Generic => {
                    for &t in taps {
                        let sc = ops::splat(t.scale);
                        let z0 = sample_flat_tap_generic(base_ptr, pad, t);
                        let z1 = sample_flat_tap_generic(base_ptr.add(L), pad, t);
                        let z2 = sample_flat_tap_generic(base_ptr.add(2 * L), pad, t);
                        let z3 = sample_flat_tap_generic(base_ptr.add(3 * L), pad, t);
                        acc[0] = combine::<IS_MIN>(acc[0], ops::mul(ops::sub(z0, z_c[0]), sc));
                        acc[1] = combine::<IS_MIN>(acc[1], ops::mul(ops::sub(z1, z_c[1]), sc));
                        acc[2] = combine::<IS_MIN>(acc[2], ops::mul(ops::sub(z2, z_c[2]), sc));
                        acc[3] = combine::<IS_MIN>(acc[3], ops::mul(ops::sub(z3, z_c[3]), sc));
                    }
                }
            }
            acc
        }
    }

    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2", enable = "fma"))]
    pub(super) unsafe fn eval_horizon_row(
        elev: &[f32],
        w: usize,
        pad: usize,
        halo: usize,
        py: usize,
        op: &FlatOp<'_>,
        out_row: &mut [f32],
    ) -> usize {
        const L: usize = ops::LANES;
        const L4: usize = 4 * L;
        unsafe {
            let row_base = (py + halo) * pad + halo;
            let mut px = 0usize;
            let out_ptr = out_row.as_mut_ptr();
            let v_zero = ops::splat(0.0);
            let v_one = ops::splat(1.0);

            match *op {
                FlatOp::Svf { rays } => {
                    let inv_d = ops::splat(1.0 / (rays.len().max(1) as f32));
                    while px + L4 <= w {
                        let base_ptr = elev.as_ptr().add(row_base + px);
                        let z_c = [
                            ops::load(base_ptr),
                            ops::load(base_ptr.add(L)),
                            ops::load(base_ptr.add(2 * L)),
                            ops::load(base_ptr.add(3 * L)),
                        ];
                        let mut s = [v_zero; 4];
                        for ray in rays {
                            let m = march_slice_4x::<false>(
                                base_ptr,
                                pad,
                                z_c,
                                ray.pattern,
                                &ray.taps,
                                [v_zero; 4],
                            );
                            for k in 0..4 {
                                s[k] = ops::add(s[k], ops::sin_atan_nonneg(m[k]));
                            }
                        }
                        for k in 0..4 {
                            let svf = ops::min(ops::max(ops::fnmadd(s[k], inv_d, v_one), v_zero), v_one);
                            ops::store(out_ptr.add(px + k * L), svf);
                        }
                        px += L4;
                    }
                    while px + L <= w {
                        let base_ptr = elev.as_ptr().add(row_base + px);
                        let z_c = ops::load(base_ptr);
                        let mut sum_sin = v_zero;
                        for ray in rays {
                            let max_tan = march_slice::<false>(
                                base_ptr,
                                pad,
                                z_c,
                                ray.pattern,
                                &ray.taps,
                                v_zero,
                            );
                            sum_sin = ops::add(sum_sin, ops::sin_atan_nonneg(max_tan));
                        }
                        let svf =
                            ops::min(ops::max(ops::fnmadd(sum_sin, inv_d, v_one), v_zero), v_one);
                        ops::store(out_ptr.add(px), svf);
                        px += L;
                    }
                }
                FlatOp::Openness { kind, rays } => {
                    let v_90 = ops::splat(90.0);
                    let v_180 = ops::splat(180.0);
                    let v_rad_to_deg = ops::splat(RAD_TO_DEG);
                    let inv_d = ops::splat(1.0 / (rays.len().max(1) as f32));
                    while px + L4 <= w {
                        let base_ptr = elev.as_ptr().add(row_base + px);
                        let z_c = [
                            ops::load(base_ptr),
                            ops::load(base_ptr.add(L)),
                            ops::load(base_ptr.add(2 * L)),
                            ops::load(base_ptr.add(3 * L)),
                        ];
                        let mut s = [v_zero; 4];
                        match kind {
                            OpennessKind::Positive => {
                                let v_init = ops::splat(f32::NEG_INFINITY);
                                for ray in rays {
                                    if ray.taps.is_empty() {
                                        for sk in &mut s {
                                            *sk = ops::add(*sk, v_90);
                                        }
                                        continue;
                                    }
                                    let e = march_slice_4x::<false>(
                                        base_ptr,
                                        pad,
                                        z_c,
                                        ray.pattern,
                                        &ray.taps,
                                        [v_init; 4],
                                    );
                                    for k in 0..4 {
                                        s[k] = ops::add(
                                            s[k],
                                            ops::fnmadd(atan_ps(e[k]), v_rad_to_deg, v_90),
                                        );
                                    }
                                }
                            }
                            OpennessKind::Negative => {
                                let v_init = ops::splat(f32::INFINITY);
                                for ray in rays {
                                    if ray.taps.is_empty() {
                                        for sk in &mut s {
                                            *sk = ops::add(*sk, v_90);
                                        }
                                        continue;
                                    }
                                    let e = march_slice_4x::<true>(
                                        base_ptr,
                                        pad,
                                        z_c,
                                        ray.pattern,
                                        &ray.taps,
                                        [v_init; 4],
                                    );
                                    for k in 0..4 {
                                        s[k] = ops::add(
                                            s[k],
                                            ops::fma(atan_ps(e[k]), v_rad_to_deg, v_90),
                                        );
                                    }
                                }
                            }
                        }
                        for k in 0..4 {
                            let res = ops::min(ops::max(ops::mul(s[k], inv_d), v_zero), v_180);
                            ops::store(out_ptr.add(px + k * L), res);
                        }
                        px += L4;
                    }
                    while px + L <= w {
                        let base_ptr = elev.as_ptr().add(row_base + px);
                        let z_c = ops::load(base_ptr);
                        let mut sum_deg = v_zero;
                        match kind {
                            OpennessKind::Positive => {
                                let v_init = ops::splat(f32::NEG_INFINITY);
                                for ray in rays {
                                    if ray.taps.is_empty() {
                                        sum_deg = ops::add(sum_deg, v_90);
                                        continue;
                                    }
                                    let extreme = march_slice::<false>(
                                        base_ptr,
                                        pad,
                                        z_c,
                                        ray.pattern,
                                        &ray.taps,
                                        v_init,
                                    );
                                    sum_deg = ops::add(
                                        sum_deg,
                                        ops::fnmadd(atan_ps(extreme), v_rad_to_deg, v_90),
                                    );
                                }
                            }
                            OpennessKind::Negative => {
                                let v_init = ops::splat(f32::INFINITY);
                                for ray in rays {
                                    if ray.taps.is_empty() {
                                        sum_deg = ops::add(sum_deg, v_90);
                                        continue;
                                    }
                                    let extreme = march_slice::<true>(
                                        base_ptr,
                                        pad,
                                        z_c,
                                        ray.pattern,
                                        &ray.taps,
                                        v_init,
                                    );
                                    sum_deg = ops::add(
                                        sum_deg,
                                        ops::fma(atan_ps(extreme), v_rad_to_deg, v_90),
                                    );
                                }
                            }
                        }
                        let res = ops::min(ops::max(ops::mul(sum_deg, inv_d), v_zero), v_180);
                        ops::store(out_ptr.add(px), res);
                        px += L;
                    }
                }
                FlatOp::Shadows {
                    ray,
                    altitude_deg,
                    penumbra_deg,
                    tan_alt,
                    lit_tan,
                    sat_tan,
                } => {
                    if altitude_deg <= 0.0
                        && (penumbra_deg <= 1e-4 || altitude_deg <= -0.5 * penumbra_deg)
                    {
                        while px + L <= w {
                            ops::store(out_ptr.add(px), v_zero);
                            px += L;
                        }
                    } else if penumbra_deg <= 1e-4 {
                        let v_tan_alt = ops::splat(tan_alt);
                        while px + L <= w {
                            let base_ptr = elev.as_ptr().add(row_base + px);
                            let z_c = ops::load(base_ptr);
                            let mut max_tan = v_zero;
                            for chunk in ray.taps.chunks(4) {
                                max_tan = march_slice::<false>(
                                    base_ptr,
                                    pad,
                                    z_c,
                                    ray.pattern,
                                    chunk,
                                    max_tan,
                                );
                                if ops::all_true(ops::gt(max_tan, v_tan_alt)) {
                                    break;
                                }
                            }
                            let shadowed = ops::gt(max_tan, v_tan_alt);
                            let lit = ops::select(shadowed, v_zero, v_one);
                            ops::store(out_ptr.add(px), lit);
                            px += L;
                        }
                    } else {
                        let sat_enabled = sat_tan.is_finite();
                        let v_sat = ops::splat(sat_tan);
                        let v_lit = ops::splat(lit_tan);
                        let mut buf = [0.0f32; L];
                        while px + L <= w {
                            let base_ptr = elev.as_ptr().add(row_base + px);
                            let z_c = ops::load(base_ptr);
                            let mut max_tan = v_zero;
                            for chunk in ray.taps.chunks(4) {
                                max_tan = march_slice::<false>(
                                    base_ptr,
                                    pad,
                                    z_c,
                                    ray.pattern,
                                    chunk,
                                    max_tan,
                                );
                                if sat_enabled && ops::all_true(ops::ge(max_tan, v_sat)) {
                                    break;
                                }
                            }
                            if sat_enabled && ops::all_true(ops::ge(max_tan, v_sat)) {
                                ops::store(out_ptr.add(px), v_zero);
                            } else if ops::all_true(ops::le(max_tan, v_lit)) {
                                ops::store(out_ptr.add(px), v_one);
                            } else {
                                ops::store(buf.as_mut_ptr(), max_tan);
                                for (lane, &v) in buf.iter().enumerate() {
                                    out_row[px + lane] = if sat_enabled && v >= sat_tan {
                                        0.0
                                    } else if v <= lit_tan {
                                        1.0
                                    } else {
                                        shadow_lit_from_max_tan(
                                            v,
                                            altitude_deg,
                                            penumbra_deg,
                                            tan_alt,
                                        )
                                    };
                                }
                            }
                            px += L;
                        }
                    }
                }
            }
            px
        }
    }

    #[cfg(test)]
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2", enable = "fma"))]
    pub(super) unsafe fn eval_atan_chunk(input: &[f32], out: &mut [f32]) {
        debug_assert_eq!(input.len(), ops::LANES);
        debug_assert_eq!(out.len(), ops::LANES);
        unsafe {
            let v = ops::load(input.as_ptr());
            ops::store(out.as_mut_ptr(), atan_ps(v));
        }
    }

    #[cfg(test)]
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2", enable = "fma"))]
    pub(super) unsafe fn eval_sin_atan_chunk(input: &[f32], out: &mut [f32]) {
        debug_assert_eq!(input.len(), ops::LANES);
        debug_assert_eq!(out.len(), ops::LANES);
        unsafe {
            let v = ops::load(input.as_ptr());
            ops::store(out.as_mut_ptr(), ops::sin_atan_nonneg(v));
        }
    }
}

fn eval_horizon_op_plane(
    elev: &[f32],
    w: usize,
    h: usize,
    halo: usize,
    op: HorizonOp<'_>,
    all_finite: bool,
) -> Vec<f32> {
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let pad = w + 2 * halo;
    let ph = h + 2 * halo;
    let mut out = vec![f32::NAN; w * h];

    let use_flat_simd = if !all_finite {
        false
    } else {
        #[cfg(target_arch = "aarch64")]
        {
            w >= 4
        }
        #[cfg(target_arch = "x86_64")]
        {
            w >= 8 && std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            w >= 4
        }
        #[cfg(not(any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        {
            let _ = ph;
            false
        }
    };

    // Gate SIMD on verified finiteness of BOTH every elevation sample AND the full elevation
    // range (`hi - lo`), so neither NaN samples (even when caller passed `all_finite = true`)
    // nor overflowing elevation spans (`-3e38..+3e38`) can diverge from scalar IEEE semantics.
    let use_flat_simd = use_flat_simd && plane_diffs_finite(&elev[..pad * ph]);

    let flat_rays_storage: Vec<FlatRay> = if use_flat_simd {
        match op {
            HorizonOp::Svf { rays, z_factor } | HorizonOp::Openness { rays, z_factor, .. } => rays
                .iter()
                .map(|r| flatten_ray(r, pad, halo, z_factor, true))
                .collect(),
            HorizonOp::Shadows { ray, z_factor, .. } => {
                vec![flatten_ray(ray, pad, halo, z_factor, true)]
            }
        }
    } else {
        Vec::new()
    };

    let flat_op: Option<FlatOp<'_>> = if use_flat_simd {
        Some(match op {
            HorizonOp::Svf { .. } => FlatOp::Svf {
                rays: &flat_rays_storage,
            },
            HorizonOp::Openness { kind, .. } => FlatOp::Openness {
                kind,
                rays: &flat_rays_storage,
            },
            HorizonOp::Shadows {
                altitude_deg,
                penumbra_deg,
                ..
            } => {
                let tan_alt = altitude_deg.to_radians().tan();
                let (lit_tan, sat_tan) = if penumbra_deg > 1e-4 {
                    penumbra_tan_bounds(altitude_deg, penumbra_deg, tan_alt)
                } else {
                    (f32::NEG_INFINITY, f32::INFINITY)
                };
                FlatOp::Shadows {
                    ray: &flat_rays_storage[0],
                    altitude_deg,
                    penumbra_deg,
                    tan_alt,
                    lit_tan,
                    sat_tan,
                }
            }
        })
    } else {
        None
    };

    for py in 0..h {
        let out_row = &mut out[py * w..(py + 1) * w];
        let start_px = if all_finite {
            #[cfg(any(
                target_arch = "aarch64",
                target_arch = "x86_64",
                all(target_arch = "wasm32", target_feature = "simd128")
            ))]
            {
                if let Some(ref fop) = flat_op {
                    unsafe { simd::eval_horizon_row(elev, w, pad, halo, py, fop, out_row) }
                } else {
                    0
                }
            }
            #[cfg(not(any(
                target_arch = "aarch64",
                target_arch = "x86_64",
                all(target_arch = "wasm32", target_feature = "simd128")
            )))]
            {
                let _ = &flat_op;
                0
            }
        } else {
            0
        };
        if start_px < w {
            eval_horizon_row_scalar(elev, w, pad, halo, py, start_px, op, out_row);
        }
    }
    out
}

/// Evaluate horizon ray-marching (`Svf`, `Openness`, or `Shadows`) over an `(h + 2*halo) x (w + 2*halo)`
/// padded elevation buffer with ground-metre spacings `(dx_m, dy_m)`.
///
/// When `all_finite` is true (e.g. from `sample_halo_plane_into` when `halo_clean` is true),
/// uses the branchless SIMD path; otherwise uses finite-checked coastline/`NaN` ray safety.
#[allow(clippy::too_many_arguments)]
pub fn eval_horizon_plane_with_clean(
    elev: &[f32],
    w: usize,
    h: usize,
    halo: usize,
    dx_m: f32,
    dy_m: f32,
    alg: DemAlgorithm,
    all_finite: bool,
) -> Vec<f32> {
    let Some(nout) = w.checked_mul(h) else {
        return Vec::new();
    };
    if nout == 0 {
        return Vec::new();
    }
    let Some((pad, _ph, needed)) = super::checked_halo_dims(w, h, halo) else {
        return vec![f32::NAN; nout];
    };
    if elev.len() < needed {
        return vec![f32::NAN; nout];
    }
    match alg {
        DemAlgorithm::Svf {
            radius,
            directions,
            z_factor,
        } => {
            let dirs = (directions as usize).clamp(1, 32);
            let steps = (radius as usize).min(halo);
            let rays: Vec<Vec<RayTap>> = (0..dirs)
                .map(|d| {
                    let az = (d as f32) * (TAU / (dirs as f32));
                    build_ray_taps(az, dx_m, dy_m, steps, halo)
                })
                .collect();
            eval_horizon_op_plane(
                elev,
                w,
                h,
                halo,
                HorizonOp::Svf {
                    rays: &rays,
                    z_factor,
                },
                all_finite,
            )
        }
        DemAlgorithm::Openness {
            kind,
            radius,
            directions,
            z_factor,
        } => {
            let dirs = (directions as usize).clamp(1, 32);
            let steps = (radius as usize).min(halo);
            // Zero-step openness (radius == 0 or halo == 0) has no neighbor samples along any
            // ray, so both positive and negative openness are defined as exactly 90.0 deg at
            // every finite center pixel (and NaN at non-finite centers). Hoisting this avoids
            // SIMD/scalar divergence and 1/dirs rounding drift (e.g. 630 * (1/7)).
            if steps == 0 {
                // Always verify center finiteness even when `all_finite` is true (e.g. bilinear
                // resampling of extreme ±3e38 finite inputs can produce an interior NaN while
                // `sample_halo_plane_into` reports `halo_clean = true`).
                let mut out = vec![f32::NAN; nout];
                for py in 0..h {
                    let row_start = (py + halo) * pad + halo;
                    let out_row = &mut out[py * w..(py + 1) * w];
                    for px in 0..w {
                        if elev[row_start + px].is_finite() {
                            out_row[px] = 90.0;
                        }
                    }
                }
                return out;
            }
            let rays: Vec<Vec<RayTap>> = (0..dirs)
                .map(|d| {
                    let az = (d as f32) * (TAU / (dirs as f32));
                    build_ray_taps(az, dx_m, dy_m, steps, halo)
                })
                .collect();
            eval_horizon_op_plane(
                elev,
                w,
                h,
                halo,
                HorizonOp::Openness {
                    kind,
                    rays: &rays,
                    z_factor,
                },
                all_finite,
            )
        }
        DemAlgorithm::Shadows {
            azimuth_deg,
            altitude_deg,
            radius,
            z_factor,
            penumbra_deg,
        } => {
            let steps = (radius as usize).min(halo);
            let ray = build_ray_taps(azimuth_deg.to_radians(), dx_m, dy_m, steps, halo);
            eval_horizon_op_plane(
                elev,
                w,
                h,
                halo,
                HorizonOp::Shadows {
                    ray: &ray,
                    altitude_deg,
                    penumbra_deg,
                    z_factor,
                },
                all_finite,
            )
        }
        _ => vec![f32::NAN; w * h],
    }
}

/// Evaluate horizon ray-marching (`Svf`, `Openness`, or `Shadows`) over an `(h + 2*halo) x (w + 2*halo)`
/// padded elevation buffer, automatically detecting whether the padded buffer is all-finite.
pub fn eval_horizon_plane(
    elev: &[f32],
    w: usize,
    h: usize,
    halo: usize,
    dx_m: f32,
    dy_m: f32,
    alg: DemAlgorithm,
) -> Vec<f32> {
    let all_finite = super::checked_halo_dims(w, h, halo)
        .is_some_and(|(_, _, needed)| elev.len() >= needed && elev[..needed].iter().all(|v| v.is_finite()));
    eval_horizon_plane_with_clean(elev, w, h, halo, dx_m, dy_m, alg, all_finite)
}

/// Modulate an sRGB color in OKLab space combining local Lambertian relief (`dot`, `flat_dot`,
/// `blend_intensity`), optional ray-marched solar cast shadow (`shadow_lit` in `[0, 1]`), and
/// optional Sky-View Factor ambient occlusion (`svf` in `[0, 1]`, `ambient_svf` strength).
/// Horizon lighting, shadow, and sky-view-factor modulation parameters for OKLab shaded relief.
#[derive(Debug, Clone, Copy)]
pub struct HorizonModulateParams {
    /// Surface-normal dot product with the sun direction.
    pub dot: f32,
    /// Reference dot product of a flat horizontal surface.
    pub flat_dot: f32,
    /// Blend intensity in `0.0..=1.0`.
    pub blend_intensity: f32,
    /// Direct-sun illumination factor from horizon shadowing (`0.0..=1.0`).
    pub shadow_lit: f32,
    /// Whether cast shadows are enabled.
    pub cast_shadows: bool,
    /// Sky-view factor in `0.0..=1.0`.
    pub svf: f32,
    /// Ambient sky-view-factor modulation weight in `0.0..=1.0`.
    pub ambient_svf: f32,
}

#[inline(always)]
#[allow(clippy::excessive_precision)]
pub fn oklab_modulate_rgb_horizon(rgb: [u8; 3], p: HorizonModulateParams) -> [u8; 3] {
    let HorizonModulateParams {
        dot,
        flat_dot,
        blend_intensity,
        shadow_lit,
        cast_shadows,
        svf,
        ambient_svf,
    } = p;
    let blend = blend_intensity.clamp(0.0, 1.0);
    let amb = ambient_svf.clamp(0.0, 1.0);
    if !cast_shadows && amb <= 0.0 {
        return oklab_modulate_rgb(rgb, dot, flat_dot, blend);
    }
    if blend <= 0.0 && amb <= 0.0 {
        return rgb;
    }

    let eff_dot = if cast_shadows {
        let shadow_target = dot.min(-0.25);
        shadow_target + (dot - shadow_target) * shadow_lit.clamp(0.0, 1.0)
    } else {
        dot
    };

    let s2l = srgb_to_linear_lut();
    let lr = s2l[usize::from(rgb[0])];
    let lg = s2l[usize::from(rgb[1])];
    let lb = s2l[usize::from(rgb[2])];

    let l = 0.4122214708 * lr + 0.5363325363 * lg + 0.0514459929 * lb;
    let m = 0.2119034982 * lr + 0.6806995451 * lg + 0.1073969566 * lb;
    let s = 0.0883024619 * lr + 0.2817188376 * lg + 0.6299787005 * lb;

    let l_ = fast_cbrt_nonneg_f32(l);
    let m_ = fast_cbrt_nonneg_f32(m);
    let s_ = fast_cbrt_nonneg_f32(s);

    let l_ok = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_;
    let a_ok = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_;
    let b_ok = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_;

    let mut l_new = if blend > 0.0 {
        let delta = eff_dot - flat_dot;
        let rel = if delta >= 0.0 {
            delta / (1.0 - flat_dot).max(1e-4)
        } else {
            delta / (1.0 + flat_dot).max(1e-4)
        }
        .clamp(-1.0, 1.0);
        if rel >= 0.0 {
            l_ok + (1.0 - l_ok) * rel * blend * 0.65
        } else {
            l_ok * (1.0 + rel * blend * 0.85)
        }
    } else {
        l_ok
    };
    if amb > 0.0 {
        let svf_factor = 1.0 - amb * (1.0 - svf.clamp(0.0, 1.0));
        l_new *= svf_factor;
    }
    l_new = l_new.clamp(0.0, 1.0);

    let l_p = l_new + 0.3963377774 * a_ok + 0.2158037573 * b_ok;
    let m_p = l_new - 0.1055613458 * a_ok - 0.0638541728 * b_ok;
    let s_p = l_new - 0.0894841775 * a_ok - 1.2914855480 * b_ok;

    let l3 = l_p * l_p * l_p;
    let m3 = m_p * m_p * m_p;
    let s3 = s_p * s_p * s_p;

    let mut or = 4.0767416621 * l3 - 3.3077115913 * m3 + 0.2309699292 * s3;
    let mut og = -1.2684380046 * l3 + 2.6097574011 * m3 - 0.3413193965 * s3;
    let mut ob = -0.0041960863 * l3 - 0.7034186147 * m3 + 1.7076147010 * s3;

    let g_gray = (l_new * l_new * l_new).clamp(0.0, 1.0);
    let mut t = 1.0f32;
    let c_min = or.min(og).min(ob);
    if c_min < 0.0 {
        t = t.min(g_gray / (g_gray - c_min).max(1e-6));
    }
    let c_max = or.max(og).max(ob);
    if c_max > 1.0 {
        t = t.min((1.0 - g_gray) / (c_max - g_gray).max(1e-6));
    }
    if t < 1.0 {
        let t = t.max(0.0);
        or = g_gray + t * (or - g_gray);
        og = g_gray + t * (og - g_gray);
        ob = g_gray + t * (ob - g_gray);
    }

    [linear_to_srgb_ch(or), linear_to_srgb_ch(og), linear_to_srgb_ch(ob)]
}

/// Evaluate fused hypsometric `ShadedRelief` with optional horizon cast shadows and Sky-View Factor
/// ambient occlusion over an `(h + 2*halo) x (w + 2*halo)` padded elevation buffer.
/// Output dimensions, halo width, and ground pixel spacing for horizon shaded-relief evaluation.
#[derive(Debug, Clone, Copy)]
pub struct HorizonPlaneGrid {
    /// Output width in pixels.
    pub w: usize,
    /// Output height in pixels.
    pub h: usize,
    /// Padding halo around the output plane in pixels.
    pub halo: usize,
    /// Ground pixel width in meters.
    pub dx_m: f32,
    /// Ground pixel height in meters.
    pub dy_m: f32,
}

pub fn eval_shaded_relief_horizon_plane(
    elev: &[f32],
    grid: HorizonPlaneGrid,
    style: super::dem::ShadedReliefStyle<'_>,
    all_finite: bool,
) -> Vec<[u8; 4]> {
    let HorizonPlaneGrid {
        w,
        h,
        halo,
        dx_m,
        dy_m,
    } = grid;
    let super::dem::ShadedReliefStyle {
        min_val,
        inv_range,
        lut_rgb,
        custom,
        alg,
    } = style;
    let Some(nout) = w.checked_mul(h) else {
        return Vec::new();
    };
    if nout == 0 {
        return Vec::new();
    }
    if halo == 0 {
        return vec![[0, 0, 0, 0]; nout];
    }
    let Some((pad, _ph, needed)) = super::checked_halo_dims(w, h, halo) else {
        return vec![[0, 0, 0, 0]; nout];
    };
    if elev.len() < needed {
        return vec![[0, 0, 0, 0]; nout];
    }
    let DemAlgorithm::ShadedRelief {
        azimuth_deg,
        altitude_deg,
        z_factor,
        blend_intensity,
        multidirectional,
        cast_shadows,
        ambient_svf,
        shadow_radius,
        penumbra_deg,
    } = alg
    else {
        return vec![[0, 0, 0, 0]; nout];
    };

    let radius = shadow_radius.clamp(8, 64);
    let shadow_plane = if cast_shadows {
        Some(eval_horizon_plane_with_clean(
            elev,
            w,
            h,
            halo,
            dx_m,
            dy_m,
            DemAlgorithm::Shadows {
                azimuth_deg,
                altitude_deg,
                radius,
                z_factor,
                penumbra_deg,
            },
            all_finite,
        ))
    } else {
        None
    };
    let svf_plane = if ambient_svf > 0.0 {
        Some(eval_horizon_plane_with_clean(
            elev,
            w,
            h,
            halo,
            dx_m,
            dy_m,
            DemAlgorithm::Svf {
                radius,
                directions: 8,
                z_factor,
            },
            all_finite,
        ))
    } else {
        None
    };

    let mut out = vec![[0u8; 4]; nout];
    for py in 0..h {
        let r0 = (py + halo - 1) * pad;
        let r1 = (py + halo) * pad;
        let r2 = (py + halo + 1) * pad;
        for px in 0..w {
            let c = px + halo;
            let z_c = elev[r1 + c];
            if !z_c.is_finite() {
                continue;
            }
            let [r, g, b, a] = if let Some(cmap) = custom {
                cmap.lookup(z_c, min_val, inv_range)
            } else {
                let idx = rescale_u8(z_c, inv_range, min_val) as usize;
                let [cr, cg, cb] = lut_rgb[idx];
                [cr, cg, cb, 255]
            };
            if a == 0 {
                continue;
            }
            let gx = dem_gradient(elev[r1 + c - 1], z_c, elev[r1 + c + 1]);
            let gy = dem_gradient(elev[r0 + c], z_c, elev[r2 + c]);
            let (dot, flat_dot) =
                hillshade_dot_from_grad(gx, gy, azimuth_deg, altitude_deg, z_factor, multidirectional);
            let i = py * w + px;
            let shadow_lit = shadow_plane.as_ref().map_or(1.0, |p| p[i]);
            let svf = svf_plane.as_ref().map_or(1.0, |p| p[i]);
            let [mr, mg, mb] = oklab_modulate_rgb_horizon(
                [r, g, b],
                HorizonModulateParams {
                    dot,
                    flat_dot,
                    blend_intensity,
                    shadow_lit,
                    cast_shadows,
                    svf,
                    ambient_svf,
                },
            );
            out[i] = [mr, mg, mb, a];
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_dem(w: usize, h: usize, halo: usize) -> Vec<f32> {
        let pad = w + 2 * halo;
        let ph = h + 2 * halo;
        let mut elev = vec![0.0f32; pad * ph];
        for y in 0..ph {
            for x in 0..pad {
                let fx = x as f32 * 0.13;
                let fy = y as f32 * 0.17;
                elev[y * pad + x] =
                    400.0 + 180.0 * fx.sin() * fy.cos() + 90.0 * (fx * 2.3 + fy * 1.9).sin()
                        + 35.0 * ((fx - fy) * 0.7).cos();
            }
        }
        elev
    }

    #[cfg_attr(not(target_arch = "wasm32"), test)]
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    fn horizon_flat_simd_parity_svf_openness_shadows_and_exact_taps() {
        // w = 53 exercises 4x-unrolled (16px NEON / 32px AVX2), 1x tail, and scalar tail.
        let (w, h, halo) = (53usize, 19usize, 16usize);
        let elev = synthetic_dem(w, h, halo);

        // Verify all 4 RayPatterns are exercised across isotropic & anisotropic rays.
        let pad = w + 2 * halo;
        let mut saw_exact = false;
        let mut saw_horiz = false;
        let mut saw_vert = false;
        let mut saw_generic = false;
        for d in 0..16 {
            let az = (d as f32) * (TAU / 16.0);
            let taps = build_ray_taps(az, 30.0, 30.0, 16, halo);
            match flatten_ray(&taps, pad, halo, 1.0, true).pattern {
                RayPattern::ExactOnly => saw_exact = true,
                RayPattern::HorizOnly => saw_horiz = true,
                RayPattern::VertOnly => saw_vert = true,
                RayPattern::Generic => saw_generic = true,
            }
        }
        // Anisotropic diagonal with exact tap at halo boundary forces Generic.
        let aniso_taps = build_ray_taps(22.5f32.to_radians(), 15.0, 30.0, 16, halo);
        if flatten_ray(&aniso_taps, pad, halo, 1.0, false).pattern == RayPattern::Generic {
            saw_generic = true;
        }
        assert!(saw_exact, "expected ExactOnly ray pattern");
        assert!(saw_horiz, "expected HorizOnly ray pattern");
        assert!(saw_vert, "expected VertOnly ray pattern");
        assert!(saw_generic, "expected Generic ray pattern");

        let cases = [
            (
                "svf_iso",
                30.0f32,
                30.0f32,
                DemAlgorithm::Svf {
                    radius: 16,
                    directions: 16,
                    z_factor: 1.5,
                },
            ),
            (
                "svf_aniso",
                15.0,
                30.0,
                DemAlgorithm::Svf {
                    radius: 16,
                    directions: 16,
                    z_factor: 1.0,
                },
            ),
            (
                "openness_pos_iso",
                30.0,
                30.0,
                DemAlgorithm::Openness {
                    kind: OpennessKind::Positive,
                    radius: 16,
                    directions: 16,
                    z_factor: 1.2,
                },
            ),
            (
                "openness_neg_aniso",
                15.0,
                30.0,
                DemAlgorithm::Openness {
                    kind: OpennessKind::Negative,
                    radius: 16,
                    directions: 16,
                    z_factor: 1.2,
                },
            ),
            (
                "openness_zero_radius",
                30.0,
                30.0,
                DemAlgorithm::Openness {
                    kind: OpennessKind::Positive,
                    radius: 0,
                    directions: 8,
                    z_factor: 1.0,
                },
            ),
            (
                "shadows_hard_low",
                30.0,
                30.0,
                DemAlgorithm::Shadows {
                    azimuth_deg: 22.5,
                    altitude_deg: 12.0,
                    radius: 16,
                    z_factor: 2.0,
                    penumbra_deg: 0.0,
                },
            ),
            (
                "shadows_hard_exact_cardinal",
                30.0,
                30.0,
                DemAlgorithm::Shadows {
                    azimuth_deg: 90.0,
                    altitude_deg: 18.0,
                    radius: 16,
                    z_factor: 1.5,
                    penumbra_deg: 0.0,
                },
            ),
            (
                "shadows_soft_penumbra",
                30.0,
                30.0,
                DemAlgorithm::Shadows {
                    azimuth_deg: 315.0,
                    altitude_deg: 15.0,
                    radius: 16,
                    z_factor: 2.0,
                    penumbra_deg: 2.5,
                },
            ),
            (
                "shadows_below_horizon",
                30.0,
                30.0,
                DemAlgorithm::Shadows {
                    azimuth_deg: 135.0,
                    altitude_deg: -2.0,
                    radius: 16,
                    z_factor: 1.0,
                    penumbra_deg: 0.53,
                },
            ),
        ];

        for (name, dx_m, dy_m, alg) in cases {
            let simd = eval_horizon_plane_with_clean(&elev, w, h, halo, dx_m, dy_m, alg, true);
            let scalar = eval_horizon_plane_with_clean(&elev, w, h, halo, dx_m, dy_m, alg, false);
            assert_eq!(simd.len(), scalar.len(), "{name}: length mismatch");
            let mut max_diff = 0.0f32;
            for (i, (&a, &b)) in simd.iter().zip(scalar.iter()).enumerate() {
                assert!(
                    a.is_finite() && b.is_finite(),
                    "{name}: non-finite at pixel {i}: simd={a}, scalar={b}"
                );
                max_diff = max_diff.max((a - b).abs());
            }
            let tol = match alg {
                DemAlgorithm::Openness { .. } => 5e-5, // ~6 ULP of f32 at 90 deg (< 6e-7 rel)
                _ => 1e-5,
            };
            assert!(
                max_diff < tol,
                "{name}: SIMD vs scalar max_diff={max_diff} >= {tol}"
            );
        }
    }

    #[cfg_attr(not(target_arch = "wasm32"), test)]
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    fn horizon_nan_inf_and_extreme_diff_edges() {
        let (w, h, halo) = (24usize, 12usize, 8usize);
        let pad = w + 2 * halo;

        // 1) NaN and ±Inf in plane -> eval_horizon_plane auto-detects non-finite safely.
        let mut dirty = synthetic_dem(w, h, halo);
        dirty[(halo + 3) * pad + (halo + 5)] = f32::NAN;
        dirty[(halo + 6) * pad + (halo + 10)] = f32::INFINITY;
        dirty[(halo + 9) * pad + (halo + 15)] = f32::NEG_INFINITY;
        for alg in [
            DemAlgorithm::Svf {
                radius: 8,
                directions: 8,
                z_factor: 1.0,
            },
            DemAlgorithm::Openness {
                kind: OpennessKind::Positive,
                radius: 8,
                directions: 8,
                z_factor: 1.0,
            },
            DemAlgorithm::Shadows {
                azimuth_deg: 45.0,
                altitude_deg: 20.0,
                radius: 8,
                z_factor: 1.0,
                penumbra_deg: 0.53,
            },
        ] {
            let out = eval_horizon_plane(&dirty, w, h, halo, 30.0, 30.0, alg);
            assert!(out[3 * w + 5].is_nan());
            assert!(out[6 * w + 10].is_nan());
            assert!(out[9 * w + 15].is_nan());
            assert!(out[0].is_finite());
        }

        // 2) Extreme finite elevation diffs (hi - lo = Inf) at halo corners must make
        // `plane_diffs_finite` return false so `flatten_ray` falls back to `Generic`
        // (preventing `Inf * 0.0 = NaN` on exact taps inside `HorizOnly`/`VertOnly` rays).
        let mut extreme = synthetic_dem(w, h, halo);
        extreme[0] = -3.0e38f32;
        extreme[1] = 3.0e38f32;
        assert!(!plane_diffs_finite(&extreme));
        let alg = DemAlgorithm::Svf {
            radius: 4,
            directions: 16,
            z_factor: 1.0,
        };
        let simd = eval_horizon_plane_with_clean(&extreme, w, h, halo, 30.0, 30.0, alg, true);
        let scalar = eval_horizon_plane_with_clean(&extreme, w, h, halo, 30.0, 30.0, alg, false);
        for (i, (&a, &b)) in simd.iter().zip(scalar.iter()).enumerate() {
            assert!(
                a.is_finite() && b.is_finite(),
                "extreme diff produced non-finite at {i}: simd={a}, scalar={b}"
            );
            assert!(
                (a - b).abs() < 1e-5,
                "extreme diff mismatch at {i}: simd={a}, scalar={b}"
            );
        }
    }

    #[cfg_attr(not(target_arch = "wasm32"), test)]
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    fn horizon_openness_zero_steps_exact_90() {
        // Width 53 exercises 4x SIMD, 1x SIMD, and scalar tail; 7 directions exposes
        // 630.0 * (1.0 / 7.0) rounding drift if zero-step openness is not hoisted.
        let (w, h) = (53usize, 5usize);
        for (radius, halo) in [(0u8, 8usize), (8u8, 0usize)] {
            let clean = synthetic_dem(w, h, halo);
            let mut dirty = clean.clone();
            let pad = w + 2 * halo;
            dirty[(halo + 2) * pad + (halo + 17)] = f32::NAN;
            dirty[(halo + 4) * pad + (halo + 52)] = f32::INFINITY;

            for kind in [OpennessKind::Positive, OpennessKind::Negative] {
                let alg = DemAlgorithm::Openness {
                    kind,
                    radius,
                    directions: 7,
                    z_factor: 1.0,
                };
                for all_finite in [true, false] {
                    let out = eval_horizon_plane_with_clean(
                        &clean, w, h, halo, 30.0, 30.0, alg, all_finite,
                    );
                    assert_eq!(out.len(), w * h);
                    assert!(
                        out.iter().all(|&v| v == 90.0),
                        "clean zero-step openness ({kind:?}, r={radius}, halo={halo}, clean={all_finite}) must be exact 90.0"
                    );
                }

                let out_dirty = eval_horizon_plane(&dirty, w, h, halo, 30.0, 30.0, alg);
                assert_eq!(out_dirty.len(), w * h);
                for py in 0..h {
                    for px in 0..w {
                        let got = out_dirty[py * w + px];
                        if (py == 2 && px == 17) || (py == 4 && px == 52) {
                            assert!(got.is_nan(), "nonfinite center ({px},{py}) must be NaN");
                        } else {
                            assert_eq!(got, 90.0, "finite center ({px},{py}) must be exact 90.0");
                        }
                    }
                }
                // Even if caller passes `all_finite = true` with a NaN center, center finiteness
                // is still enforced on the zero-step path.
                let out_dirty_clean_flag =
                    eval_horizon_plane_with_clean(&dirty, w, h, halo, 30.0, 30.0, alg, true);
                assert!(out_dirty_clean_flag[2 * w + 17].is_nan());
                assert!(out_dirty_clean_flag[4 * w + 52].is_nan());
            }
        }
    }

    #[cfg_attr(not(target_arch = "wasm32"), test)]
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    fn horizon_svf_and_soft_shadow_extreme_slope_simd_scalar_parity() {
        // 1) SVF with huge slopes (1e20) must not overflow scalar `max_tan^2` at the scalar tail.
        let (w, h, halo) = (9usize, 1usize, 8usize);
        let pad = w + 2 * halo;
        let ph = h + 2 * halo;
        let mut elev = vec![1e20f32; pad * ph];
        for x in 0..pad {
            elev[halo * pad + x] = 0.0;
        }
        let svf_alg = DemAlgorithm::Svf {
            radius: 8,
            directions: 8,
            z_factor: 1.0,
        };
        let svf_simd = eval_horizon_plane_with_clean(&elev, w, h, halo, 1.0, 1.0, svf_alg, true);
        let svf_scalar = eval_horizon_plane_with_clean(&elev, w, h, halo, 1.0, 1.0, svf_alg, false);
        for i in 0..w {
            assert!(
                (svf_simd[i] - svf_scalar[i]).abs() < 1e-5,
                "SVF extreme-slope mismatch at col {i}: simd={}, scalar={}",
                svf_simd[i],
                svf_scalar[i]
            );
            assert!(
                (svf_simd[i] - 0.25).abs() < 1e-5,
                "SVF extreme-slope expected 0.25 at col {i}, got {}",
                svf_simd[i]
            );
        }

        // 2) Soft shadow with disabled saturation (`altitude + penumbra/2 >= 90° => sat_tan = +Inf`)
        //    must not treat `max_tan = +Inf` as saturated full shadow `0.0`.
        let mut sh_elev = vec![-3e38f32; pad * ph];
        for y in 0..halo {
            for x in 0..pad {
                sh_elev[y * pad + x] = 3e38f32;
            }
        }
        let sh_alg = DemAlgorithm::Shadows {
            azimuth_deg: 0.0,
            altitude_deg: 89.0,
            radius: 8,
            z_factor: 1.0,
            penumbra_deg: 4.0,
        };
        let sh_simd = eval_horizon_plane_with_clean(&sh_elev, w, h, halo, 1.0, 1.0, sh_alg, true);
        let sh_scalar = eval_horizon_plane_with_clean(&sh_elev, w, h, halo, 1.0, 1.0, sh_alg, false);
        for i in 0..w {
            assert!(
                (sh_simd[i] - sh_scalar[i]).abs() < 1e-5,
                "soft-shadow +Inf sat_tan mismatch at col {i}: simd={}, scalar={}",
                sh_simd[i],
                sh_scalar[i]
            );
            assert!(sh_simd[i] > 0.1, "expected partial illumination, got {}", sh_simd[i]);
        }
    }

    #[cfg(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2", enable = "fma"))]
    unsafe fn check_simd_math_helpers() {
        const L: usize = simd::LANES;
        let atan_inputs: [f32; 16] = [
            -1e6,
            -10.0,
            -2.414_213_7,
            -1.0,
            -0.414_213_57,
            -0.1,
            -0.0,
            0.0,
            0.1,
            0.414_213_57,
            1.0,
            2.414_213_7,
            10.0,
            1e6,
            f32::NEG_INFINITY,
            f32::INFINITY,
        ];
        for chunk in atan_inputs.chunks_exact(L) {
            let mut out = [0.0f32; L];
            unsafe { simd::eval_atan_chunk(chunk, &mut out) };
            for (&x, &got) in chunk.iter().zip(out.iter()) {
                let want = x.atan();
                assert!(
                    (got - want).abs() < 1e-6,
                    "atan_ps({x}) = {got}, want {want}"
                );
            }
        }

        let sin_inputs: [f32; 16] = [
            0.0,
            1e-4,
            0.25,
            0.5,
            1.0,
            2.0,
            10.0,
            1e4,
            1e9,
            1e15,
            1e17,
            1e18,
            1e19,
            1e30,
            f32::MAX,
            f32::INFINITY,
        ];
        for chunk in sin_inputs.chunks_exact(L) {
            let mut out = [0.0f32; L];
            unsafe { simd::eval_sin_atan_chunk(chunk, &mut out) };
            for (&x, &got) in chunk.iter().zip(out.iter()) {
                let want = if x > 1e18 {
                    1.0
                } else {
                    x / (1.0 + x * x).sqrt()
                };
                assert!(
                    (got - want).abs() < 1e-6,
                    "sin_atan_nonneg({x}) = {got}, want {want}"
                );
            }
        }
    }

    #[cfg(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    fn horizon_simd_math_helpers_accuracy() {
        #[cfg(target_arch = "x86_64")]
        if !(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")) {
            return;
        }
        unsafe { check_simd_math_helpers() };
    }
}
