//! Horizon-angle terrain ray-marching (`svf`, `openness`, `shadows`) and `shaded_relief`
//! ambient sky-occlusion + solar cast-shadow OKLab fusion.
//!
//! All ray marching runs in physical ground metres `(dx_m, dy_m)` with anisotropic pixel
//! stepping `(sin(az) / dx_m, -cos(az) / dy_m)` normalized to <= 1 px along the dominant axis,
//! SIMD vectorization (`aarch64` NEON `f32x4` / `x86_64` AVX2+FMA `f32x8` / `wasm32` `simd128`
//! `f32x4`) on clean interior planes, and finite-checked coastline/`NaN`/`±Inf` ray safety.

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
        let ptr = elev.as_ptr();
        let n = elev.len();
        let mut i = 0usize;
        while i + 8 <= n {
            let v0 = v128_load(ptr.add(i) as *const v128);
            let v1 = v128_load(ptr.add(i + 4) as *const v128);
            vmin = f32x4_pmin(vmin, f32x4_pmin(v0, v1));
            vmax = f32x4_pmax(vmax, f32x4_pmax(v0, v1));
            i += 8;
        }
        let mut lo_arr = [0.0f32; 4];
        let mut hi_arr = [0.0f32; 4];
        v128_store(lo_arr.as_mut_ptr() as *mut v128, vmin);
        v128_store(hi_arr.as_mut_ptr() as *mut v128, vmax);
        let mut lo = lo_arr[0].min(lo_arr[1]).min(lo_arr[2]).min(lo_arr[3]);
        let mut hi = hi_arr[0].max(hi_arr[1]).max(hi_arr[2]).max(hi_arr[3]);
        while i < n {
            let v = *ptr.add(i);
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
        let ptr = elev.as_ptr();
        let n = elev.len();
        let mut i = 0usize;
        while i + 8 <= n {
            let v0 = vld1q_f32(ptr.add(i));
            let v1 = vld1q_f32(ptr.add(i + 4));
            vmin = vminq_f32(vmin, vminq_f32(v0, v1));
            vmax = vmaxq_f32(vmax, vmaxq_f32(v0, v1));
            i += 8;
        }
        let mut lo = vminvq_f32(vmin);
        let mut hi = vmaxvq_f32(vmax);
        while i < n {
            let v = *ptr.add(i);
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
        let ptr = elev.as_ptr();
        let n = elev.len();
        let mut i = 0usize;
        while i + 16 <= n {
            let v0 = _mm256_loadu_ps(ptr.add(i));
            let v1 = _mm256_loadu_ps(ptr.add(i + 8));
            vmin = _mm256_min_ps(vmin, _mm256_min_ps(v0, v1));
            vmax = _mm256_max_ps(vmax, _mm256_max_ps(v0, v1));
            i += 16;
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
                    if max_tan > 0.0 {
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

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
unsafe fn sample_flat_tap_generic_wasm(
    base_ptr: *const f32,
    pad: usize,
    tap: FlatTap,
) -> core::arch::wasm32::v128 {
    use core::arch::wasm32::*;
    let p0 = unsafe { base_ptr.offset(tap.off) };
    match tap.kind {
        TapKind::Exact => unsafe { v128_load(p0 as *const v128) },
        TapKind::Horiz => unsafe {
            let z0 = v128_load(p0 as *const v128);
            let z1 = v128_load(p0.add(1) as *const v128);
            f32x4_add(z0, f32x4_mul(f32x4_sub(z1, z0), f32x4_splat(tap.wx)))
        },
        TapKind::Vert => unsafe {
            let z0 = v128_load(p0 as *const v128);
            let z1 = v128_load(p0.add(pad) as *const v128);
            f32x4_add(z0, f32x4_mul(f32x4_sub(z1, z0), f32x4_splat(tap.wy)))
        },
        TapKind::Bilinear => unsafe {
            let z00 = v128_load(p0 as *const v128);
            let z10 = v128_load(p0.add(1) as *const v128);
            let z01 = v128_load(p0.add(pad) as *const v128);
            let z11 = v128_load(p0.add(pad + 1) as *const v128);
            let v_wx = f32x4_splat(tap.wx);
            let v_wy = f32x4_splat(tap.wy);
            let top = f32x4_add(z00, f32x4_mul(f32x4_sub(z10, z00), v_wx));
            let bot = f32x4_add(z01, f32x4_mul(f32x4_sub(z11, z01), v_wx));
            f32x4_add(top, f32x4_mul(f32x4_sub(bot, top), v_wy))
        },
    }
}

/// Vectorized `atan(x)` in WASM SIMD128 using Cephes 3-interval range reduction.
/// Max error < 2e-7 rad (< 1.2e-5 deg) across all finite `f32` and `±Inf`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn atan_ps_wasm(x: core::arch::wasm32::v128) -> core::arch::wasm32::v128 {
    use core::arch::wasm32::*;
    let sign_mask = u32x4_splat(0x8000_0000);
    let sign = v128_and(x, sign_mask);
    let ax = f32x4_abs(x);

    let v_one = f32x4_splat(1.0);
    let t_hi = f32x4_splat(2.414_213_7); // tan(3*pi/8)
    let t_lo = f32x4_splat(0.414_213_57); // tan(pi/8)
    let pi_2 = f32x4_splat(std::f32::consts::FRAC_PI_2);
    let pi_4 = f32x4_splat(std::f32::consts::FRAC_PI_4);

    let gt_hi = f32x4_gt(ax, t_hi);
    let gt_lo = f32x4_gt(ax, t_lo);

    // Mid interval: z = (ax - 1) / (ax + 1), offset = pi/4
    let z_mid = f32x4_div(f32x4_sub(ax, v_one), f32x4_add(ax, v_one));
    // High interval: z = -1 / ax, offset = pi/2
    let z_hi = f32x4_div(f32x4_splat(-1.0), ax);

    let z = v128_bitselect(z_hi, v128_bitselect(z_mid, ax, gt_lo), gt_hi);
    let offset = v128_bitselect(
        pi_2,
        v128_bitselect(pi_4, f32x4_splat(0.0), gt_lo),
        gt_hi,
    );

    // Degree-9 odd Cephes minimax polynomial on [-tan(pi/8), tan(pi/8)]
    let z2 = f32x4_mul(z, z);
    let mut p = f32x4_splat(8.053_744_6e-2);
    p = f32x4_add(f32x4_mul(p, z2), f32x4_splat(-1.387_768_5e-1));
    p = f32x4_add(f32x4_mul(p, z2), f32x4_splat(1.997_771_1e-1));
    p = f32x4_add(f32x4_mul(p, z2), f32x4_splat(-3.333_295e-1));
    let poly = f32x4_add(f32x4_mul(f32x4_mul(p, z2), z), z);

    let res = f32x4_add(offset, poly);
    v128_or(res, sign)
}

/// Vectorized `max_tan / sqrt(1 + max_tan^2)` using WASM SIMD128 `f32x4_sqrt` + `f32x4_div`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn sin_atan_nonneg_wasm(max_tan: core::arch::wasm32::v128) -> core::arch::wasm32::v128 {
    use core::arch::wasm32::*;
    let v_one = f32x4_splat(1.0);
    let denom = f32x4_sqrt(f32x4_add(v_one, f32x4_mul(max_tan, max_tan)));
    let res = f32x4_div(max_tan, denom);
    // Avoid overflow to Inf in max_tan^2 (which yields 0.0 or NaN) if max_tan > 1e18
    let huge = f32x4_gt(max_tan, f32x4_splat(1e18));
    v128_bitselect(v_one, res, huge)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
unsafe fn march_max_slice_wasm(
    base_ptr: *const f32,
    pad: usize,
    z_c: core::arch::wasm32::v128,
    pattern: RayPattern,
    taps: &[FlatTap],
    mut acc: core::arch::wasm32::v128,
) -> core::arch::wasm32::v128 {
    use core::arch::wasm32::*;
    unsafe {
        match pattern {
            RayPattern::ExactOnly => {
                for t in taps {
                    let z_k = v128_load(base_ptr.offset(t.off) as *const v128);
                    let slope = f32x4_mul(f32x4_sub(z_k, z_c), f32x4_splat(t.scale));
                    acc = f32x4_pmax(acc, slope);
                }
            }
            RayPattern::HorizOnly => {
                for t in taps {
                    let p0 = base_ptr.offset(t.off);
                    let z0 = v128_load(p0 as *const v128);
                    let z1 = v128_load(p0.add(1) as *const v128);
                    let z_k = f32x4_add(z0, f32x4_mul(f32x4_sub(z1, z0), f32x4_splat(t.wx)));
                    let slope = f32x4_mul(f32x4_sub(z_k, z_c), f32x4_splat(t.scale));
                    acc = f32x4_pmax(acc, slope);
                }
            }
            RayPattern::VertOnly => {
                for t in taps {
                    let p0 = base_ptr.offset(t.off);
                    let z0 = v128_load(p0 as *const v128);
                    let z1 = v128_load(p0.add(pad) as *const v128);
                    let z_k = f32x4_add(z0, f32x4_mul(f32x4_sub(z1, z0), f32x4_splat(t.wy)));
                    let slope = f32x4_mul(f32x4_sub(z_k, z_c), f32x4_splat(t.scale));
                    acc = f32x4_pmax(acc, slope);
                }
            }
            RayPattern::Generic => {
                for &t in taps {
                    let z_k = sample_flat_tap_generic_wasm(base_ptr, pad, t);
                    let slope = f32x4_mul(f32x4_sub(z_k, z_c), f32x4_splat(t.scale));
                    acc = f32x4_pmax(acc, slope);
                }
            }
        }
        acc
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
unsafe fn march_min_slice_wasm(
    base_ptr: *const f32,
    pad: usize,
    z_c: core::arch::wasm32::v128,
    pattern: RayPattern,
    taps: &[FlatTap],
    mut acc: core::arch::wasm32::v128,
) -> core::arch::wasm32::v128 {
    use core::arch::wasm32::*;
    unsafe {
        match pattern {
            RayPattern::ExactOnly => {
                for t in taps {
                    let z_k = v128_load(base_ptr.offset(t.off) as *const v128);
                    let slope = f32x4_mul(f32x4_sub(z_k, z_c), f32x4_splat(t.scale));
                    acc = f32x4_pmin(acc, slope);
                }
            }
            RayPattern::HorizOnly => {
                for t in taps {
                    let p0 = base_ptr.offset(t.off);
                    let z0 = v128_load(p0 as *const v128);
                    let z1 = v128_load(p0.add(1) as *const v128);
                    let z_k = f32x4_add(z0, f32x4_mul(f32x4_sub(z1, z0), f32x4_splat(t.wx)));
                    let slope = f32x4_mul(f32x4_sub(z_k, z_c), f32x4_splat(t.scale));
                    acc = f32x4_pmin(acc, slope);
                }
            }
            RayPattern::VertOnly => {
                for t in taps {
                    let p0 = base_ptr.offset(t.off);
                    let z0 = v128_load(p0 as *const v128);
                    let z1 = v128_load(p0.add(pad) as *const v128);
                    let z_k = f32x4_add(z0, f32x4_mul(f32x4_sub(z1, z0), f32x4_splat(t.wy)));
                    let slope = f32x4_mul(f32x4_sub(z_k, z_c), f32x4_splat(t.scale));
                    acc = f32x4_pmin(acc, slope);
                }
            }
            RayPattern::Generic => {
                for &t in taps {
                    let z_k = sample_flat_tap_generic_wasm(base_ptr, pad, t);
                    let slope = f32x4_mul(f32x4_sub(z_k, z_c), f32x4_splat(t.scale));
                    acc = f32x4_pmin(acc, slope);
                }
            }
        }
        acc
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
unsafe fn march_max_slice_4x_wasm(
    base_ptr: *const f32,
    pad: usize,
    z_c: [core::arch::wasm32::v128; 4],
    pattern: RayPattern,
    taps: &[FlatTap],
    mut acc: [core::arch::wasm32::v128; 4],
) -> [core::arch::wasm32::v128; 4] {
    use core::arch::wasm32::*;
    unsafe {
        match pattern {
            RayPattern::ExactOnly => {
                for t in taps {
                    let p = base_ptr.offset(t.off);
                    let sc = f32x4_splat(t.scale);
                    acc[0] = f32x4_pmax(
                        acc[0],
                        f32x4_mul(f32x4_sub(v128_load(p as *const v128), z_c[0]), sc),
                    );
                    acc[1] = f32x4_pmax(
                        acc[1],
                        f32x4_mul(f32x4_sub(v128_load(p.add(4) as *const v128), z_c[1]), sc),
                    );
                    acc[2] = f32x4_pmax(
                        acc[2],
                        f32x4_mul(f32x4_sub(v128_load(p.add(8) as *const v128), z_c[2]), sc),
                    );
                    acc[3] = f32x4_pmax(
                        acc[3],
                        f32x4_mul(f32x4_sub(v128_load(p.add(12) as *const v128), z_c[3]), sc),
                    );
                }
            }
            RayPattern::HorizOnly => {
                for t in taps {
                    let p = base_ptr.offset(t.off);
                    let wx = f32x4_splat(t.wx);
                    let sc = f32x4_splat(t.scale);
                    let l0 = v128_load(p as *const v128);
                    let l1 = v128_load(p.add(4) as *const v128);
                    let l2 = v128_load(p.add(8) as *const v128);
                    let l3 = v128_load(p.add(12) as *const v128);
                    let r0 = u32x4_shuffle::<1, 2, 3, 4>(l0, l1);
                    let r1 = u32x4_shuffle::<1, 2, 3, 4>(l1, l2);
                    let r2 = u32x4_shuffle::<1, 2, 3, 4>(l2, l3);
                    let r3 = v128_load(p.add(13) as *const v128);
                    let z0 = f32x4_add(l0, f32x4_mul(f32x4_sub(r0, l0), wx));
                    let z1 = f32x4_add(l1, f32x4_mul(f32x4_sub(r1, l1), wx));
                    let z2 = f32x4_add(l2, f32x4_mul(f32x4_sub(r2, l2), wx));
                    let z3 = f32x4_add(l3, f32x4_mul(f32x4_sub(r3, l3), wx));
                    acc[0] = f32x4_pmax(acc[0], f32x4_mul(f32x4_sub(z0, z_c[0]), sc));
                    acc[1] = f32x4_pmax(acc[1], f32x4_mul(f32x4_sub(z1, z_c[1]), sc));
                    acc[2] = f32x4_pmax(acc[2], f32x4_mul(f32x4_sub(z2, z_c[2]), sc));
                    acc[3] = f32x4_pmax(acc[3], f32x4_mul(f32x4_sub(z3, z_c[3]), sc));
                }
            }
            RayPattern::VertOnly => {
                for t in taps {
                    let p = base_ptr.offset(t.off);
                    let p1 = p.add(pad);
                    let wy = f32x4_splat(t.wy);
                    let sc = f32x4_splat(t.scale);
                    let t0 = v128_load(p as *const v128);
                    let b0 = v128_load(p1 as *const v128);
                    let z0 = f32x4_add(t0, f32x4_mul(f32x4_sub(b0, t0), wy));
                    acc[0] = f32x4_pmax(acc[0], f32x4_mul(f32x4_sub(z0, z_c[0]), sc));

                    let t1 = v128_load(p.add(4) as *const v128);
                    let b1 = v128_load(p1.add(4) as *const v128);
                    let z1 = f32x4_add(t1, f32x4_mul(f32x4_sub(b1, t1), wy));
                    acc[1] = f32x4_pmax(acc[1], f32x4_mul(f32x4_sub(z1, z_c[1]), sc));

                    let t2 = v128_load(p.add(8) as *const v128);
                    let b2 = v128_load(p1.add(8) as *const v128);
                    let z2 = f32x4_add(t2, f32x4_mul(f32x4_sub(b2, t2), wy));
                    acc[2] = f32x4_pmax(acc[2], f32x4_mul(f32x4_sub(z2, z_c[2]), sc));

                    let t3 = v128_load(p.add(12) as *const v128);
                    let b3 = v128_load(p1.add(12) as *const v128);
                    let z3 = f32x4_add(t3, f32x4_mul(f32x4_sub(b3, t3), wy));
                    acc[3] = f32x4_pmax(acc[3], f32x4_mul(f32x4_sub(z3, z_c[3]), sc));
                }
            }
            RayPattern::Generic => {
                for &t in taps {
                    let sc = f32x4_splat(t.scale);
                    let z0 = sample_flat_tap_generic_wasm(base_ptr, pad, t);
                    let z1 = sample_flat_tap_generic_wasm(base_ptr.add(4), pad, t);
                    let z2 = sample_flat_tap_generic_wasm(base_ptr.add(8), pad, t);
                    let z3 = sample_flat_tap_generic_wasm(base_ptr.add(12), pad, t);
                    acc[0] = f32x4_pmax(acc[0], f32x4_mul(f32x4_sub(z0, z_c[0]), sc));
                    acc[1] = f32x4_pmax(acc[1], f32x4_mul(f32x4_sub(z1, z_c[1]), sc));
                    acc[2] = f32x4_pmax(acc[2], f32x4_mul(f32x4_sub(z2, z_c[2]), sc));
                    acc[3] = f32x4_pmax(acc[3], f32x4_mul(f32x4_sub(z3, z_c[3]), sc));
                }
            }
        }
        acc
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
unsafe fn march_min_slice_4x_wasm(
    base_ptr: *const f32,
    pad: usize,
    z_c: [core::arch::wasm32::v128; 4],
    pattern: RayPattern,
    taps: &[FlatTap],
    mut acc: [core::arch::wasm32::v128; 4],
) -> [core::arch::wasm32::v128; 4] {
    use core::arch::wasm32::*;
    unsafe {
        match pattern {
            RayPattern::ExactOnly => {
                for t in taps {
                    let p = base_ptr.offset(t.off);
                    let sc = f32x4_splat(t.scale);
                    acc[0] = f32x4_pmin(
                        acc[0],
                        f32x4_mul(f32x4_sub(v128_load(p as *const v128), z_c[0]), sc),
                    );
                    acc[1] = f32x4_pmin(
                        acc[1],
                        f32x4_mul(f32x4_sub(v128_load(p.add(4) as *const v128), z_c[1]), sc),
                    );
                    acc[2] = f32x4_pmin(
                        acc[2],
                        f32x4_mul(f32x4_sub(v128_load(p.add(8) as *const v128), z_c[2]), sc),
                    );
                    acc[3] = f32x4_pmin(
                        acc[3],
                        f32x4_mul(f32x4_sub(v128_load(p.add(12) as *const v128), z_c[3]), sc),
                    );
                }
            }
            RayPattern::HorizOnly => {
                for t in taps {
                    let p = base_ptr.offset(t.off);
                    let wx = f32x4_splat(t.wx);
                    let sc = f32x4_splat(t.scale);
                    let l0 = v128_load(p as *const v128);
                    let l1 = v128_load(p.add(4) as *const v128);
                    let l2 = v128_load(p.add(8) as *const v128);
                    let l3 = v128_load(p.add(12) as *const v128);
                    let r0 = u32x4_shuffle::<1, 2, 3, 4>(l0, l1);
                    let r1 = u32x4_shuffle::<1, 2, 3, 4>(l1, l2);
                    let r2 = u32x4_shuffle::<1, 2, 3, 4>(l2, l3);
                    let r3 = v128_load(p.add(13) as *const v128);
                    let z0 = f32x4_add(l0, f32x4_mul(f32x4_sub(r0, l0), wx));
                    let z1 = f32x4_add(l1, f32x4_mul(f32x4_sub(r1, l1), wx));
                    let z2 = f32x4_add(l2, f32x4_mul(f32x4_sub(r2, l2), wx));
                    let z3 = f32x4_add(l3, f32x4_mul(f32x4_sub(r3, l3), wx));
                    acc[0] = f32x4_pmin(acc[0], f32x4_mul(f32x4_sub(z0, z_c[0]), sc));
                    acc[1] = f32x4_pmin(acc[1], f32x4_mul(f32x4_sub(z1, z_c[1]), sc));
                    acc[2] = f32x4_pmin(acc[2], f32x4_mul(f32x4_sub(z2, z_c[2]), sc));
                    acc[3] = f32x4_pmin(acc[3], f32x4_mul(f32x4_sub(z3, z_c[3]), sc));
                }
            }
            RayPattern::VertOnly => {
                for t in taps {
                    let p = base_ptr.offset(t.off);
                    let p1 = p.add(pad);
                    let wy = f32x4_splat(t.wy);
                    let sc = f32x4_splat(t.scale);
                    let t0 = v128_load(p as *const v128);
                    let b0 = v128_load(p1 as *const v128);
                    let z0 = f32x4_add(t0, f32x4_mul(f32x4_sub(b0, t0), wy));
                    acc[0] = f32x4_pmin(acc[0], f32x4_mul(f32x4_sub(z0, z_c[0]), sc));

                    let t1 = v128_load(p.add(4) as *const v128);
                    let b1 = v128_load(p1.add(4) as *const v128);
                    let z1 = f32x4_add(t1, f32x4_mul(f32x4_sub(b1, t1), wy));
                    acc[1] = f32x4_pmin(acc[1], f32x4_mul(f32x4_sub(z1, z_c[1]), sc));

                    let t2 = v128_load(p.add(8) as *const v128);
                    let b2 = v128_load(p1.add(8) as *const v128);
                    let z2 = f32x4_add(t2, f32x4_mul(f32x4_sub(b2, t2), wy));
                    acc[2] = f32x4_pmin(acc[2], f32x4_mul(f32x4_sub(z2, z_c[2]), sc));

                    let t3 = v128_load(p.add(12) as *const v128);
                    let b3 = v128_load(p1.add(12) as *const v128);
                    let z3 = f32x4_add(t3, f32x4_mul(f32x4_sub(b3, t3), wy));
                    acc[3] = f32x4_pmin(acc[3], f32x4_mul(f32x4_sub(z3, z_c[3]), sc));
                }
            }
            RayPattern::Generic => {
                for &t in taps {
                    let sc = f32x4_splat(t.scale);
                    let z0 = sample_flat_tap_generic_wasm(base_ptr, pad, t);
                    let z1 = sample_flat_tap_generic_wasm(base_ptr.add(4), pad, t);
                    let z2 = sample_flat_tap_generic_wasm(base_ptr.add(8), pad, t);
                    let z3 = sample_flat_tap_generic_wasm(base_ptr.add(12), pad, t);
                    acc[0] = f32x4_pmin(acc[0], f32x4_mul(f32x4_sub(z0, z_c[0]), sc));
                    acc[1] = f32x4_pmin(acc[1], f32x4_mul(f32x4_sub(z1, z_c[1]), sc));
                    acc[2] = f32x4_pmin(acc[2], f32x4_mul(f32x4_sub(z2, z_c[2]), sc));
                    acc[3] = f32x4_pmin(acc[3], f32x4_mul(f32x4_sub(z3, z_c[3]), sc));
                }
            }
        }
        acc
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
unsafe fn eval_horizon_row_wasm(
    elev: &[f32],
    w: usize,
    pad: usize,
    halo: usize,
    py: usize,
    op: &FlatOp<'_>,
    out_row: &mut [f32],
) -> usize {
    use core::arch::wasm32::*;
    unsafe {
        let row_base = (py + halo) * pad + halo;
        let mut px = 0usize;
        let out_ptr = out_row.as_mut_ptr();
        let v_zero = f32x4_splat(0.0);
        let v_one = f32x4_splat(1.0);

        match *op {
            FlatOp::Svf { rays } => {
                let inv_d = f32x4_splat(1.0 / (rays.len().max(1) as f32));
                while px + 16 <= w {
                    let base_ptr = elev.as_ptr().add(row_base + px);
                    let z_c = [
                        v128_load(base_ptr as *const v128),
                        v128_load(base_ptr.add(4) as *const v128),
                        v128_load(base_ptr.add(8) as *const v128),
                        v128_load(base_ptr.add(12) as *const v128),
                    ];
                    let mut s0 = v_zero;
                    let mut s1 = v_zero;
                    let mut s2 = v_zero;
                    let mut s3 = v_zero;
                    for ray in rays {
                        let [m0, m1, m2, m3] = march_max_slice_4x_wasm(
                            base_ptr,
                            pad,
                            z_c,
                            ray.pattern,
                            &ray.taps,
                            [v_zero; 4],
                        );
                        s0 = f32x4_add(s0, sin_atan_nonneg_wasm(m0));
                        s1 = f32x4_add(s1, sin_atan_nonneg_wasm(m1));
                        s2 = f32x4_add(s2, sin_atan_nonneg_wasm(m2));
                        s3 = f32x4_add(s3, sin_atan_nonneg_wasm(m3));
                    }
                    let svf0 = f32x4_pmin(
                        f32x4_pmax(f32x4_sub(v_one, f32x4_mul(s0, inv_d)), v_zero),
                        v_one,
                    );
                    let svf1 = f32x4_pmin(
                        f32x4_pmax(f32x4_sub(v_one, f32x4_mul(s1, inv_d)), v_zero),
                        v_one,
                    );
                    let svf2 = f32x4_pmin(
                        f32x4_pmax(f32x4_sub(v_one, f32x4_mul(s2, inv_d)), v_zero),
                        v_one,
                    );
                    let svf3 = f32x4_pmin(
                        f32x4_pmax(f32x4_sub(v_one, f32x4_mul(s3, inv_d)), v_zero),
                        v_one,
                    );
                    v128_store(out_ptr.add(px) as *mut v128, svf0);
                    v128_store(out_ptr.add(px + 4) as *mut v128, svf1);
                    v128_store(out_ptr.add(px + 8) as *mut v128, svf2);
                    v128_store(out_ptr.add(px + 12) as *mut v128, svf3);
                    px += 16;
                }
                while px + 4 <= w {
                    let base_ptr = elev.as_ptr().add(row_base + px);
                    let z_c = v128_load(base_ptr as *const v128);
                    let mut sum_sin = v_zero;
                    for ray in rays {
                        let max_tan = march_max_slice_wasm(
                            base_ptr,
                            pad,
                            z_c,
                            ray.pattern,
                            &ray.taps,
                            v_zero,
                        );
                        sum_sin = f32x4_add(sum_sin, sin_atan_nonneg_wasm(max_tan));
                    }
                    let svf = f32x4_pmin(
                        f32x4_pmax(f32x4_sub(v_one, f32x4_mul(sum_sin, inv_d)), v_zero),
                        v_one,
                    );
                    v128_store(out_ptr.add(px) as *mut v128, svf);
                    px += 4;
                }
            }
            FlatOp::Openness { kind, rays } => {
                let v_90 = f32x4_splat(90.0);
                let v_180 = f32x4_splat(180.0);
                let v_rad_to_deg = f32x4_splat(RAD_TO_DEG);
                let inv_d = f32x4_splat(1.0 / (rays.len().max(1) as f32));
                while px + 16 <= w {
                    let base_ptr = elev.as_ptr().add(row_base + px);
                    let z_c = [
                        v128_load(base_ptr as *const v128),
                        v128_load(base_ptr.add(4) as *const v128),
                        v128_load(base_ptr.add(8) as *const v128),
                        v128_load(base_ptr.add(12) as *const v128),
                    ];
                    let mut s0 = v_zero;
                    let mut s1 = v_zero;
                    let mut s2 = v_zero;
                    let mut s3 = v_zero;
                    match kind {
                        OpennessKind::Positive => {
                            let v_init = f32x4_splat(f32::NEG_INFINITY);
                            for ray in rays {
                                if ray.taps.is_empty() {
                                    s0 = f32x4_add(s0, v_90);
                                    s1 = f32x4_add(s1, v_90);
                                    s2 = f32x4_add(s2, v_90);
                                    s3 = f32x4_add(s3, v_90);
                                    continue;
                                }
                                let [e0, e1, e2, e3] = march_max_slice_4x_wasm(
                                    base_ptr,
                                    pad,
                                    z_c,
                                    ray.pattern,
                                    &ray.taps,
                                    [v_init; 4],
                                );
                                s0 = f32x4_add(
                                    s0,
                                    f32x4_sub(v_90, f32x4_mul(atan_ps_wasm(e0), v_rad_to_deg)),
                                );
                                s1 = f32x4_add(
                                    s1,
                                    f32x4_sub(v_90, f32x4_mul(atan_ps_wasm(e1), v_rad_to_deg)),
                                );
                                s2 = f32x4_add(
                                    s2,
                                    f32x4_sub(v_90, f32x4_mul(atan_ps_wasm(e2), v_rad_to_deg)),
                                );
                                s3 = f32x4_add(
                                    s3,
                                    f32x4_sub(v_90, f32x4_mul(atan_ps_wasm(e3), v_rad_to_deg)),
                                );
                            }
                        }
                        OpennessKind::Negative => {
                            let v_init = f32x4_splat(f32::INFINITY);
                            for ray in rays {
                                if ray.taps.is_empty() {
                                    s0 = f32x4_add(s0, v_90);
                                    s1 = f32x4_add(s1, v_90);
                                    s2 = f32x4_add(s2, v_90);
                                    s3 = f32x4_add(s3, v_90);
                                    continue;
                                }
                                let [e0, e1, e2, e3] = march_min_slice_4x_wasm(
                                    base_ptr,
                                    pad,
                                    z_c,
                                    ray.pattern,
                                    &ray.taps,
                                    [v_init; 4],
                                );
                                s0 = f32x4_add(
                                    s0,
                                    f32x4_add(v_90, f32x4_mul(atan_ps_wasm(e0), v_rad_to_deg)),
                                );
                                s1 = f32x4_add(
                                    s1,
                                    f32x4_add(v_90, f32x4_mul(atan_ps_wasm(e1), v_rad_to_deg)),
                                );
                                s2 = f32x4_add(
                                    s2,
                                    f32x4_add(v_90, f32x4_mul(atan_ps_wasm(e2), v_rad_to_deg)),
                                );
                                s3 = f32x4_add(
                                    s3,
                                    f32x4_add(v_90, f32x4_mul(atan_ps_wasm(e3), v_rad_to_deg)),
                                );
                            }
                        }
                    }
                    v128_store(
                        out_ptr.add(px) as *mut v128,
                        f32x4_pmin(f32x4_pmax(f32x4_mul(s0, inv_d), v_zero), v_180),
                    );
                    v128_store(
                        out_ptr.add(px + 4) as *mut v128,
                        f32x4_pmin(f32x4_pmax(f32x4_mul(s1, inv_d), v_zero), v_180),
                    );
                    v128_store(
                        out_ptr.add(px + 8) as *mut v128,
                        f32x4_pmin(f32x4_pmax(f32x4_mul(s2, inv_d), v_zero), v_180),
                    );
                    v128_store(
                        out_ptr.add(px + 12) as *mut v128,
                        f32x4_pmin(f32x4_pmax(f32x4_mul(s3, inv_d), v_zero), v_180),
                    );
                    px += 16;
                }
                while px + 4 <= w {
                    let base_ptr = elev.as_ptr().add(row_base + px);
                    let z_c = v128_load(base_ptr as *const v128);
                    let mut sum_deg = v_zero;
                    match kind {
                        OpennessKind::Positive => {
                            let v_init = f32x4_splat(f32::NEG_INFINITY);
                            for ray in rays {
                                if ray.taps.is_empty() {
                                    sum_deg = f32x4_add(sum_deg, v_90);
                                    continue;
                                }
                                let extreme = march_max_slice_wasm(
                                    base_ptr,
                                    pad,
                                    z_c,
                                    ray.pattern,
                                    &ray.taps,
                                    v_init,
                                );
                                sum_deg = f32x4_add(
                                    sum_deg,
                                    f32x4_sub(v_90, f32x4_mul(atan_ps_wasm(extreme), v_rad_to_deg)),
                                );
                            }
                        }
                        OpennessKind::Negative => {
                            let v_init = f32x4_splat(f32::INFINITY);
                            for ray in rays {
                                if ray.taps.is_empty() {
                                    sum_deg = f32x4_add(sum_deg, v_90);
                                    continue;
                                }
                                let extreme = march_min_slice_wasm(
                                    base_ptr,
                                    pad,
                                    z_c,
                                    ray.pattern,
                                    &ray.taps,
                                    v_init,
                                );
                                sum_deg = f32x4_add(
                                    sum_deg,
                                    f32x4_add(v_90, f32x4_mul(atan_ps_wasm(extreme), v_rad_to_deg)),
                                );
                            }
                        }
                    }
                    let res = f32x4_pmin(f32x4_pmax(f32x4_mul(sum_deg, inv_d), v_zero), v_180);
                    v128_store(out_ptr.add(px) as *mut v128, res);
                    px += 4;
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
                    while px + 4 <= w {
                        v128_store(out_ptr.add(px) as *mut v128, v_zero);
                        px += 4;
                    }
                } else if penumbra_deg <= 1e-4 {
                    let v_tan_alt = f32x4_splat(tan_alt);
                    while px + 4 <= w {
                        let base_ptr = elev.as_ptr().add(row_base + px);
                        let z_c = v128_load(base_ptr as *const v128);
                        let mut max_tan = v_zero;
                        for chunk in ray.taps.chunks(4) {
                            max_tan = march_max_slice_wasm(
                                base_ptr,
                                pad,
                                z_c,
                                ray.pattern,
                                chunk,
                                max_tan,
                            );
                            if u32x4_all_true(f32x4_gt(max_tan, v_tan_alt)) {
                                break;
                            }
                        }
                        let shadowed = f32x4_gt(max_tan, v_tan_alt);
                        let lit = v128_bitselect(v_zero, v_one, shadowed);
                        v128_store(out_ptr.add(px) as *mut v128, lit);
                        px += 4;
                    }
                } else {
                    let v_sat = f32x4_splat(sat_tan);
                    let v_lit = f32x4_splat(lit_tan);
                    let mut buf = [0.0f32; 4];
                    while px + 4 <= w {
                        let base_ptr = elev.as_ptr().add(row_base + px);
                        let z_c = v128_load(base_ptr as *const v128);
                        let mut max_tan = v_zero;
                        for chunk in ray.taps.chunks(4) {
                            max_tan = march_max_slice_wasm(
                                base_ptr,
                                pad,
                                z_c,
                                ray.pattern,
                                chunk,
                                max_tan,
                            );
                            if u32x4_all_true(f32x4_ge(max_tan, v_sat)) {
                                break;
                            }
                        }
                        if u32x4_all_true(f32x4_ge(max_tan, v_sat)) {
                            v128_store(out_ptr.add(px) as *mut v128, v_zero);
                        } else if u32x4_all_true(f32x4_le(max_tan, v_lit)) {
                            v128_store(out_ptr.add(px) as *mut v128, v_one);
                        } else {
                            v128_store(buf.as_mut_ptr() as *mut v128, max_tan);
                            for lane in 0..4 {
                                let v = buf[lane];
                                out_row[px + lane] = if v >= sat_tan {
                                    0.0
                                } else if v <= lit_tan {
                                    1.0
                                } else {
                                    shadow_lit_from_max_tan(v, altitude_deg, penumbra_deg, tan_alt)
                                };
                            }
                        }
                        px += 4;
                    }
                }
            }
        }
        px
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn sample_flat_tap_generic_neon(
    base_ptr: *const f32,
    pad: usize,
    tap: FlatTap,
) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    let p0 = unsafe { base_ptr.offset(tap.off) };
    match tap.kind {
        TapKind::Exact => unsafe { vld1q_f32(p0) },
        TapKind::Horiz => unsafe {
            let z0 = vld1q_f32(p0);
            let z1 = vld1q_f32(p0.add(1));
            vfmaq_f32(z0, vsubq_f32(z1, z0), vdupq_n_f32(tap.wx))
        },
        TapKind::Vert => unsafe {
            let z0 = vld1q_f32(p0);
            let z1 = vld1q_f32(p0.add(pad));
            vfmaq_f32(z0, vsubq_f32(z1, z0), vdupq_n_f32(tap.wy))
        },
        TapKind::Bilinear => unsafe {
            let z00 = vld1q_f32(p0);
            let z10 = vld1q_f32(p0.add(1));
            let z01 = vld1q_f32(p0.add(pad));
            let z11 = vld1q_f32(p0.add(pad + 1));
            let v_wx = vdupq_n_f32(tap.wx);
            let v_wy = vdupq_n_f32(tap.wy);
            let top = vfmaq_f32(z00, vsubq_f32(z10, z00), v_wx);
            let bot = vfmaq_f32(z01, vsubq_f32(z11, z01), v_wx);
            vfmaq_f32(top, vsubq_f32(bot, top), v_wy)
        },
    }
}

/// Vectorized `atan(x)` in NEON using Cephes 3-interval range reduction.
/// Max error < 2e-7 rad (< 1.2e-5 deg) across all finite `f32` and `±Inf`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn atan_ps_neon(x: std::arch::aarch64::float32x4_t) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    unsafe {
        let sign_mask = vdupq_n_u32(0x8000_0000);
        let sign = vandq_u32(vreinterpretq_u32_f32(x), sign_mask);
        let ax = vabsq_f32(x);

        let v_one = vdupq_n_f32(1.0);
        let t_hi = vdupq_n_f32(2.414_213_7); // tan(3*pi/8)
        let t_lo = vdupq_n_f32(0.414_213_57); // tan(pi/8)
        let pi_2 = vdupq_n_f32(std::f32::consts::FRAC_PI_2);
        let pi_4 = vdupq_n_f32(std::f32::consts::FRAC_PI_4);

        let gt_hi = vcgtq_f32(ax, t_hi);
        let gt_lo = vcgtq_f32(ax, t_lo);

        // Mid interval: z = (ax - 1) / (ax + 1), offset = pi/4
        let z_mid = vdivq_f32(vsubq_f32(ax, v_one), vaddq_f32(ax, v_one));
        // High interval: z = -1 / ax, offset = pi/2
        let z_hi = vdivq_f32(vdupq_n_f32(-1.0), ax);

        let z = vbslq_f32(gt_hi, z_hi, vbslq_f32(gt_lo, z_mid, ax));
        let offset = vbslq_f32(gt_hi, pi_2, vbslq_f32(gt_lo, pi_4, vdupq_n_f32(0.0)));

        // Degree-9 odd Cephes minimax polynomial on [-tan(pi/8), tan(pi/8)]
        let z2 = vmulq_f32(z, z);
        let mut p = vdupq_n_f32(8.053_744_6e-2);
        p = vfmaq_f32(vdupq_n_f32(-1.387_768_5e-1), p, z2);
        p = vfmaq_f32(vdupq_n_f32(1.997_771_1e-1), p, z2);
        p = vfmaq_f32(vdupq_n_f32(-3.333_295e-1), p, z2);
        let poly = vfmaq_f32(z, vmulq_f32(p, z2), z);

        let res = vaddq_f32(offset, poly);
        vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(res), sign))
    }
}

/// Vectorized `max_tan / sqrt(1 + max_tan^2)` using NEON `vrsqrteq_f32` + 2 Newton-Raphson steps (~24-bit).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn sin_atan_nonneg_neon(
    max_tan: std::arch::aarch64::float32x4_t,
) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    unsafe {
        let v_one = vdupq_n_f32(1.0);
        let x2_1 = vfmaq_f32(v_one, max_tan, max_tan);
        let r0 = vrsqrteq_f32(x2_1);
        let r1 = vmulq_f32(r0, vrsqrtsq_f32(vmulq_f32(x2_1, r0), r0));
        let r2 = vmulq_f32(r1, vrsqrtsq_f32(vmulq_f32(x2_1, r1), r1));
        let res = vmulq_f32(max_tan, r2);
        // Avoid Inf * 0 = NaN if max_tan > 1e18 (where sin(atan(max_tan)) == 1.0)
        let huge = vcgtq_f32(max_tan, vdupq_n_f32(1e18));
        vbslq_f32(huge, v_one, res)
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn march_max_slice_neon(
    base_ptr: *const f32,
    pad: usize,
    z_c: std::arch::aarch64::float32x4_t,
    pattern: RayPattern,
    taps: &[FlatTap],
    mut acc: std::arch::aarch64::float32x4_t,
) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    unsafe {
        match pattern {
            RayPattern::ExactOnly => {
                for t in taps {
                    let z_k = vld1q_f32(base_ptr.offset(t.off));
                    let slope = vmulq_f32(vsubq_f32(z_k, z_c), vdupq_n_f32(t.scale));
                    acc = vmaxq_f32(acc, slope);
                }
            }
            RayPattern::HorizOnly => {
                for t in taps {
                    let p0 = base_ptr.offset(t.off);
                    let z0 = vld1q_f32(p0);
                    let z1 = vld1q_f32(p0.add(1));
                    let z_k = vfmaq_f32(z0, vsubq_f32(z1, z0), vdupq_n_f32(t.wx));
                    let slope = vmulq_f32(vsubq_f32(z_k, z_c), vdupq_n_f32(t.scale));
                    acc = vmaxq_f32(acc, slope);
                }
            }
            RayPattern::VertOnly => {
                for t in taps {
                    let p0 = base_ptr.offset(t.off);
                    let z0 = vld1q_f32(p0);
                    let z1 = vld1q_f32(p0.add(pad));
                    let z_k = vfmaq_f32(z0, vsubq_f32(z1, z0), vdupq_n_f32(t.wy));
                    let slope = vmulq_f32(vsubq_f32(z_k, z_c), vdupq_n_f32(t.scale));
                    acc = vmaxq_f32(acc, slope);
                }
            }
            RayPattern::Generic => {
                for &t in taps {
                    let z_k = sample_flat_tap_generic_neon(base_ptr, pad, t);
                    let slope = vmulq_f32(vsubq_f32(z_k, z_c), vdupq_n_f32(t.scale));
                    acc = vmaxq_f32(acc, slope);
                }
            }
        }
        acc
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn march_min_slice_neon(
    base_ptr: *const f32,
    pad: usize,
    z_c: std::arch::aarch64::float32x4_t,
    pattern: RayPattern,
    taps: &[FlatTap],
    mut acc: std::arch::aarch64::float32x4_t,
) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    unsafe {
        match pattern {
            RayPattern::ExactOnly => {
                for t in taps {
                    let z_k = vld1q_f32(base_ptr.offset(t.off));
                    let slope = vmulq_f32(vsubq_f32(z_k, z_c), vdupq_n_f32(t.scale));
                    acc = vminq_f32(acc, slope);
                }
            }
            RayPattern::HorizOnly => {
                for t in taps {
                    let p0 = base_ptr.offset(t.off);
                    let z0 = vld1q_f32(p0);
                    let z1 = vld1q_f32(p0.add(1));
                    let z_k = vfmaq_f32(z0, vsubq_f32(z1, z0), vdupq_n_f32(t.wx));
                    let slope = vmulq_f32(vsubq_f32(z_k, z_c), vdupq_n_f32(t.scale));
                    acc = vminq_f32(acc, slope);
                }
            }
            RayPattern::VertOnly => {
                for t in taps {
                    let p0 = base_ptr.offset(t.off);
                    let z0 = vld1q_f32(p0);
                    let z1 = vld1q_f32(p0.add(pad));
                    let z_k = vfmaq_f32(z0, vsubq_f32(z1, z0), vdupq_n_f32(t.wy));
                    let slope = vmulq_f32(vsubq_f32(z_k, z_c), vdupq_n_f32(t.scale));
                    acc = vminq_f32(acc, slope);
                }
            }
            RayPattern::Generic => {
                for &t in taps {
                    let z_k = sample_flat_tap_generic_neon(base_ptr, pad, t);
                    let slope = vmulq_f32(vsubq_f32(z_k, z_c), vdupq_n_f32(t.scale));
                    acc = vminq_f32(acc, slope);
                }
            }
        }
        acc
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn march_max_slice_4x_neon(
    base_ptr: *const f32,
    pad: usize,
    z_c: [std::arch::aarch64::float32x4_t; 4],
    pattern: RayPattern,
    taps: &[FlatTap],
    mut acc: [std::arch::aarch64::float32x4_t; 4],
) -> [std::arch::aarch64::float32x4_t; 4] {
    use std::arch::aarch64::*;
    unsafe {
        match pattern {
            RayPattern::ExactOnly => {
                for t in taps {
                    let p = base_ptr.offset(t.off);
                    let sc = vdupq_n_f32(t.scale);
                    acc[0] = vmaxq_f32(acc[0], vmulq_f32(vsubq_f32(vld1q_f32(p), z_c[0]), sc));
                    acc[1] = vmaxq_f32(acc[1], vmulq_f32(vsubq_f32(vld1q_f32(p.add(4)), z_c[1]), sc));
                    acc[2] = vmaxq_f32(acc[2], vmulq_f32(vsubq_f32(vld1q_f32(p.add(8)), z_c[2]), sc));
                    acc[3] = vmaxq_f32(acc[3], vmulq_f32(vsubq_f32(vld1q_f32(p.add(12)), z_c[3]), sc));
                }
            }
            RayPattern::HorizOnly => {
                for t in taps {
                    let p = base_ptr.offset(t.off);
                    let wx = vdupq_n_f32(t.wx);
                    let sc = vdupq_n_f32(t.scale);
                    let l0 = vld1q_f32(p);
                    let l1 = vld1q_f32(p.add(4));
                    let l2 = vld1q_f32(p.add(8));
                    let l3 = vld1q_f32(p.add(12));
                    let r0 = vextq_f32::<1>(l0, l1);
                    let r1 = vextq_f32::<1>(l1, l2);
                    let r2 = vextq_f32::<1>(l2, l3);
                    let r3 = vld1q_f32(p.add(13));
                    let z0 = vfmaq_f32(l0, vsubq_f32(r0, l0), wx);
                    let z1 = vfmaq_f32(l1, vsubq_f32(r1, l1), wx);
                    let z2 = vfmaq_f32(l2, vsubq_f32(r2, l2), wx);
                    let z3 = vfmaq_f32(l3, vsubq_f32(r3, l3), wx);
                    acc[0] = vmaxq_f32(acc[0], vmulq_f32(vsubq_f32(z0, z_c[0]), sc));
                    acc[1] = vmaxq_f32(acc[1], vmulq_f32(vsubq_f32(z1, z_c[1]), sc));
                    acc[2] = vmaxq_f32(acc[2], vmulq_f32(vsubq_f32(z2, z_c[2]), sc));
                    acc[3] = vmaxq_f32(acc[3], vmulq_f32(vsubq_f32(z3, z_c[3]), sc));
                }
            }
            RayPattern::VertOnly => {
                for t in taps {
                    let p = base_ptr.offset(t.off);
                    let p1 = p.add(pad);
                    let wy = vdupq_n_f32(t.wy);
                    let sc = vdupq_n_f32(t.scale);
                    let t0 = vld1q_f32(p);
                    let b0 = vld1q_f32(p1);
                    let z0 = vfmaq_f32(t0, vsubq_f32(b0, t0), wy);
                    acc[0] = vmaxq_f32(acc[0], vmulq_f32(vsubq_f32(z0, z_c[0]), sc));

                    let t1 = vld1q_f32(p.add(4));
                    let b1 = vld1q_f32(p1.add(4));
                    let z1 = vfmaq_f32(t1, vsubq_f32(b1, t1), wy);
                    acc[1] = vmaxq_f32(acc[1], vmulq_f32(vsubq_f32(z1, z_c[1]), sc));

                    let t2 = vld1q_f32(p.add(8));
                    let b2 = vld1q_f32(p1.add(8));
                    let z2 = vfmaq_f32(t2, vsubq_f32(b2, t2), wy);
                    acc[2] = vmaxq_f32(acc[2], vmulq_f32(vsubq_f32(z2, z_c[2]), sc));

                    let t3 = vld1q_f32(p.add(12));
                    let b3 = vld1q_f32(p1.add(12));
                    let z3 = vfmaq_f32(t3, vsubq_f32(b3, t3), wy);
                    acc[3] = vmaxq_f32(acc[3], vmulq_f32(vsubq_f32(z3, z_c[3]), sc));
                }
            }
            RayPattern::Generic => {
                for &t in taps {
                    let sc = vdupq_n_f32(t.scale);
                    let z0 = sample_flat_tap_generic_neon(base_ptr, pad, t);
                    let z1 = sample_flat_tap_generic_neon(base_ptr.add(4), pad, t);
                    let z2 = sample_flat_tap_generic_neon(base_ptr.add(8), pad, t);
                    let z3 = sample_flat_tap_generic_neon(base_ptr.add(12), pad, t);
                    acc[0] = vmaxq_f32(acc[0], vmulq_f32(vsubq_f32(z0, z_c[0]), sc));
                    acc[1] = vmaxq_f32(acc[1], vmulq_f32(vsubq_f32(z1, z_c[1]), sc));
                    acc[2] = vmaxq_f32(acc[2], vmulq_f32(vsubq_f32(z2, z_c[2]), sc));
                    acc[3] = vmaxq_f32(acc[3], vmulq_f32(vsubq_f32(z3, z_c[3]), sc));
                }
            }
        }
        acc
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn march_min_slice_4x_neon(
    base_ptr: *const f32,
    pad: usize,
    z_c: [std::arch::aarch64::float32x4_t; 4],
    pattern: RayPattern,
    taps: &[FlatTap],
    mut acc: [std::arch::aarch64::float32x4_t; 4],
) -> [std::arch::aarch64::float32x4_t; 4] {
    use std::arch::aarch64::*;
    unsafe {
        match pattern {
            RayPattern::ExactOnly => {
                for t in taps {
                    let p = base_ptr.offset(t.off);
                    let sc = vdupq_n_f32(t.scale);
                    acc[0] = vminq_f32(acc[0], vmulq_f32(vsubq_f32(vld1q_f32(p), z_c[0]), sc));
                    acc[1] = vminq_f32(acc[1], vmulq_f32(vsubq_f32(vld1q_f32(p.add(4)), z_c[1]), sc));
                    acc[2] = vminq_f32(acc[2], vmulq_f32(vsubq_f32(vld1q_f32(p.add(8)), z_c[2]), sc));
                    acc[3] = vminq_f32(acc[3], vmulq_f32(vsubq_f32(vld1q_f32(p.add(12)), z_c[3]), sc));
                }
            }
            RayPattern::HorizOnly => {
                for t in taps {
                    let p = base_ptr.offset(t.off);
                    let wx = vdupq_n_f32(t.wx);
                    let sc = vdupq_n_f32(t.scale);
                    let l0 = vld1q_f32(p);
                    let l1 = vld1q_f32(p.add(4));
                    let l2 = vld1q_f32(p.add(8));
                    let l3 = vld1q_f32(p.add(12));
                    let r0 = vextq_f32::<1>(l0, l1);
                    let r1 = vextq_f32::<1>(l1, l2);
                    let r2 = vextq_f32::<1>(l2, l3);
                    let r3 = vld1q_f32(p.add(13));
                    let z0 = vfmaq_f32(l0, vsubq_f32(r0, l0), wx);
                    let z1 = vfmaq_f32(l1, vsubq_f32(r1, l1), wx);
                    let z2 = vfmaq_f32(l2, vsubq_f32(r2, l2), wx);
                    let z3 = vfmaq_f32(l3, vsubq_f32(r3, l3), wx);
                    acc[0] = vminq_f32(acc[0], vmulq_f32(vsubq_f32(z0, z_c[0]), sc));
                    acc[1] = vminq_f32(acc[1], vmulq_f32(vsubq_f32(z1, z_c[1]), sc));
                    acc[2] = vminq_f32(acc[2], vmulq_f32(vsubq_f32(z2, z_c[2]), sc));
                    acc[3] = vminq_f32(acc[3], vmulq_f32(vsubq_f32(z3, z_c[3]), sc));
                }
            }
            RayPattern::VertOnly => {
                for t in taps {
                    let p = base_ptr.offset(t.off);
                    let p1 = p.add(pad);
                    let wy = vdupq_n_f32(t.wy);
                    let sc = vdupq_n_f32(t.scale);
                    let t0 = vld1q_f32(p);
                    let b0 = vld1q_f32(p1);
                    let z0 = vfmaq_f32(t0, vsubq_f32(b0, t0), wy);
                    acc[0] = vminq_f32(acc[0], vmulq_f32(vsubq_f32(z0, z_c[0]), sc));

                    let t1 = vld1q_f32(p.add(4));
                    let b1 = vld1q_f32(p1.add(4));
                    let z1 = vfmaq_f32(t1, vsubq_f32(b1, t1), wy);
                    acc[1] = vminq_f32(acc[1], vmulq_f32(vsubq_f32(z1, z_c[1]), sc));

                    let t2 = vld1q_f32(p.add(8));
                    let b2 = vld1q_f32(p1.add(8));
                    let z2 = vfmaq_f32(t2, vsubq_f32(b2, t2), wy);
                    acc[2] = vminq_f32(acc[2], vmulq_f32(vsubq_f32(z2, z_c[2]), sc));

                    let t3 = vld1q_f32(p.add(12));
                    let b3 = vld1q_f32(p1.add(12));
                    let z3 = vfmaq_f32(t3, vsubq_f32(b3, t3), wy);
                    acc[3] = vminq_f32(acc[3], vmulq_f32(vsubq_f32(z3, z_c[3]), sc));
                }
            }
            RayPattern::Generic => {
                for &t in taps {
                    let sc = vdupq_n_f32(t.scale);
                    let z0 = sample_flat_tap_generic_neon(base_ptr, pad, t);
                    let z1 = sample_flat_tap_generic_neon(base_ptr.add(4), pad, t);
                    let z2 = sample_flat_tap_generic_neon(base_ptr.add(8), pad, t);
                    let z3 = sample_flat_tap_generic_neon(base_ptr.add(12), pad, t);
                    acc[0] = vminq_f32(acc[0], vmulq_f32(vsubq_f32(z0, z_c[0]), sc));
                    acc[1] = vminq_f32(acc[1], vmulq_f32(vsubq_f32(z1, z_c[1]), sc));
                    acc[2] = vminq_f32(acc[2], vmulq_f32(vsubq_f32(z2, z_c[2]), sc));
                    acc[3] = vminq_f32(acc[3], vmulq_f32(vsubq_f32(z3, z_c[3]), sc));
                }
            }
        }
        acc
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn eval_horizon_row_neon(
    elev: &[f32],
    w: usize,
    pad: usize,
    halo: usize,
    py: usize,
    op: &FlatOp<'_>,
    out_row: &mut [f32],
) -> usize {
    use std::arch::aarch64::*;
    unsafe {
        let row_base = (py + halo) * pad + halo;
        let mut px = 0usize;
        let out_ptr = out_row.as_mut_ptr();
        let v_zero = vdupq_n_f32(0.0);
        let v_one = vdupq_n_f32(1.0);

        match *op {
            FlatOp::Svf { rays } => {
                let inv_d = vdupq_n_f32(1.0 / (rays.len().max(1) as f32));
                while px + 16 <= w {
                    let base_ptr = elev.as_ptr().add(row_base + px);
                    let z_c = [
                        vld1q_f32(base_ptr),
                        vld1q_f32(base_ptr.add(4)),
                        vld1q_f32(base_ptr.add(8)),
                        vld1q_f32(base_ptr.add(12)),
                    ];
                    let mut s0 = v_zero;
                    let mut s1 = v_zero;
                    let mut s2 = v_zero;
                    let mut s3 = v_zero;
                    for ray in rays {
                        let [m0, m1, m2, m3] = march_max_slice_4x_neon(
                            base_ptr,
                            pad,
                            z_c,
                            ray.pattern,
                            &ray.taps,
                            [v_zero; 4],
                        );
                        s0 = vaddq_f32(s0, sin_atan_nonneg_neon(m0));
                        s1 = vaddq_f32(s1, sin_atan_nonneg_neon(m1));
                        s2 = vaddq_f32(s2, sin_atan_nonneg_neon(m2));
                        s3 = vaddq_f32(s3, sin_atan_nonneg_neon(m3));
                    }
                    let svf0 = vminq_f32(vmaxq_f32(vfmsq_f32(v_one, s0, inv_d), v_zero), v_one);
                    let svf1 = vminq_f32(vmaxq_f32(vfmsq_f32(v_one, s1, inv_d), v_zero), v_one);
                    let svf2 = vminq_f32(vmaxq_f32(vfmsq_f32(v_one, s2, inv_d), v_zero), v_one);
                    let svf3 = vminq_f32(vmaxq_f32(vfmsq_f32(v_one, s3, inv_d), v_zero), v_one);
                    vst1q_f32(out_ptr.add(px), svf0);
                    vst1q_f32(out_ptr.add(px + 4), svf1);
                    vst1q_f32(out_ptr.add(px + 8), svf2);
                    vst1q_f32(out_ptr.add(px + 12), svf3);
                    px += 16;
                }
                while px + 4 <= w {
                    let base_ptr = elev.as_ptr().add(row_base + px);
                    let z_c = vld1q_f32(base_ptr);
                    let mut sum_sin = v_zero;
                    for ray in rays {
                        let max_tan = march_max_slice_neon(
                            base_ptr,
                            pad,
                            z_c,
                            ray.pattern,
                            &ray.taps,
                            v_zero,
                        );
                        sum_sin = vaddq_f32(sum_sin, sin_atan_nonneg_neon(max_tan));
                    }
                    let svf = vminq_f32(vmaxq_f32(vfmsq_f32(v_one, sum_sin, inv_d), v_zero), v_one);
                    vst1q_f32(out_ptr.add(px), svf);
                    px += 4;
                }
            }
            FlatOp::Openness { kind, rays } => {
                let v_90 = vdupq_n_f32(90.0);
                let v_180 = vdupq_n_f32(180.0);
                let v_rad_to_deg = vdupq_n_f32(RAD_TO_DEG);
                let inv_d = vdupq_n_f32(1.0 / (rays.len().max(1) as f32));
                while px + 16 <= w {
                    let base_ptr = elev.as_ptr().add(row_base + px);
                    let z_c = [
                        vld1q_f32(base_ptr),
                        vld1q_f32(base_ptr.add(4)),
                        vld1q_f32(base_ptr.add(8)),
                        vld1q_f32(base_ptr.add(12)),
                    ];
                    let mut s0 = v_zero;
                    let mut s1 = v_zero;
                    let mut s2 = v_zero;
                    let mut s3 = v_zero;
                    match kind {
                        OpennessKind::Positive => {
                            let v_init = vdupq_n_f32(f32::NEG_INFINITY);
                            for ray in rays {
                                if ray.taps.is_empty() {
                                    s0 = vaddq_f32(s0, v_90);
                                    s1 = vaddq_f32(s1, v_90);
                                    s2 = vaddq_f32(s2, v_90);
                                    s3 = vaddq_f32(s3, v_90);
                                    continue;
                                }
                                let [e0, e1, e2, e3] = march_max_slice_4x_neon(
                                    base_ptr,
                                    pad,
                                    z_c,
                                    ray.pattern,
                                    &ray.taps,
                                    [v_init; 4],
                                );
                                s0 = vaddq_f32(s0, vfmsq_f32(v_90, atan_ps_neon(e0), v_rad_to_deg));
                                s1 = vaddq_f32(s1, vfmsq_f32(v_90, atan_ps_neon(e1), v_rad_to_deg));
                                s2 = vaddq_f32(s2, vfmsq_f32(v_90, atan_ps_neon(e2), v_rad_to_deg));
                                s3 = vaddq_f32(s3, vfmsq_f32(v_90, atan_ps_neon(e3), v_rad_to_deg));
                            }
                        }
                        OpennessKind::Negative => {
                            let v_init = vdupq_n_f32(f32::INFINITY);
                            for ray in rays {
                                if ray.taps.is_empty() {
                                    s0 = vaddq_f32(s0, v_90);
                                    s1 = vaddq_f32(s1, v_90);
                                    s2 = vaddq_f32(s2, v_90);
                                    s3 = vaddq_f32(s3, v_90);
                                    continue;
                                }
                                let [e0, e1, e2, e3] = march_min_slice_4x_neon(
                                    base_ptr,
                                    pad,
                                    z_c,
                                    ray.pattern,
                                    &ray.taps,
                                    [v_init; 4],
                                );
                                s0 = vaddq_f32(s0, vfmaq_f32(v_90, atan_ps_neon(e0), v_rad_to_deg));
                                s1 = vaddq_f32(s1, vfmaq_f32(v_90, atan_ps_neon(e1), v_rad_to_deg));
                                s2 = vaddq_f32(s2, vfmaq_f32(v_90, atan_ps_neon(e2), v_rad_to_deg));
                                s3 = vaddq_f32(s3, vfmaq_f32(v_90, atan_ps_neon(e3), v_rad_to_deg));
                            }
                        }
                    }
                    vst1q_f32(
                        out_ptr.add(px),
                        vminq_f32(vmaxq_f32(vmulq_f32(s0, inv_d), v_zero), v_180),
                    );
                    vst1q_f32(
                        out_ptr.add(px + 4),
                        vminq_f32(vmaxq_f32(vmulq_f32(s1, inv_d), v_zero), v_180),
                    );
                    vst1q_f32(
                        out_ptr.add(px + 8),
                        vminq_f32(vmaxq_f32(vmulq_f32(s2, inv_d), v_zero), v_180),
                    );
                    vst1q_f32(
                        out_ptr.add(px + 12),
                        vminq_f32(vmaxq_f32(vmulq_f32(s3, inv_d), v_zero), v_180),
                    );
                    px += 16;
                }
                while px + 4 <= w {
                    let base_ptr = elev.as_ptr().add(row_base + px);
                    let z_c = vld1q_f32(base_ptr);
                    let mut sum_deg = v_zero;
                    match kind {
                        OpennessKind::Positive => {
                            let v_init = vdupq_n_f32(f32::NEG_INFINITY);
                            for ray in rays {
                                if ray.taps.is_empty() {
                                    sum_deg = vaddq_f32(sum_deg, v_90);
                                    continue;
                                }
                                let extreme = march_max_slice_neon(
                                    base_ptr,
                                    pad,
                                    z_c,
                                    ray.pattern,
                                    &ray.taps,
                                    v_init,
                                );
                                sum_deg = vaddq_f32(
                                    sum_deg,
                                    vfmsq_f32(v_90, atan_ps_neon(extreme), v_rad_to_deg),
                                );
                            }
                        }
                        OpennessKind::Negative => {
                            let v_init = vdupq_n_f32(f32::INFINITY);
                            for ray in rays {
                                if ray.taps.is_empty() {
                                    sum_deg = vaddq_f32(sum_deg, v_90);
                                    continue;
                                }
                                let extreme = march_min_slice_neon(
                                    base_ptr,
                                    pad,
                                    z_c,
                                    ray.pattern,
                                    &ray.taps,
                                    v_init,
                                );
                                sum_deg = vaddq_f32(
                                    sum_deg,
                                    vfmaq_f32(v_90, atan_ps_neon(extreme), v_rad_to_deg),
                                );
                            }
                        }
                    }
                    let res = vminq_f32(vmaxq_f32(vmulq_f32(sum_deg, inv_d), v_zero), v_180);
                    vst1q_f32(out_ptr.add(px), res);
                    px += 4;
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
                    while px + 4 <= w {
                        vst1q_f32(out_ptr.add(px), v_zero);
                        px += 4;
                    }
                } else if penumbra_deg <= 1e-4 {
                    let v_tan_alt = vdupq_n_f32(tan_alt);
                    while px + 4 <= w {
                        let base_ptr = elev.as_ptr().add(row_base + px);
                        let z_c = vld1q_f32(base_ptr);
                        let mut max_tan = v_zero;
                        for chunk in ray.taps.chunks(4) {
                            max_tan = march_max_slice_neon(
                                base_ptr,
                                pad,
                                z_c,
                                ray.pattern,
                                chunk,
                                max_tan,
                            );
                            if vminvq_u32(vcgtq_f32(max_tan, v_tan_alt)) != 0 {
                                break;
                            }
                        }
                        let shadowed = vcgtq_f32(max_tan, v_tan_alt);
                        let lit = vbslq_f32(shadowed, v_zero, v_one);
                        vst1q_f32(out_ptr.add(px), lit);
                        px += 4;
                    }
                } else {
                    let v_sat = vdupq_n_f32(sat_tan);
                    let v_lit = vdupq_n_f32(lit_tan);
                    let mut buf = [0.0f32; 4];
                    while px + 4 <= w {
                        let base_ptr = elev.as_ptr().add(row_base + px);
                        let z_c = vld1q_f32(base_ptr);
                        let mut max_tan = v_zero;
                        for chunk in ray.taps.chunks(4) {
                            max_tan = march_max_slice_neon(
                                base_ptr,
                                pad,
                                z_c,
                                ray.pattern,
                                chunk,
                                max_tan,
                            );
                            if vminvq_u32(vcgeq_f32(max_tan, v_sat)) != 0 {
                                break;
                            }
                        }
                        if vminvq_u32(vcgeq_f32(max_tan, v_sat)) != 0 {
                            vst1q_f32(out_ptr.add(px), v_zero);
                        } else if vminvq_u32(vcleq_f32(max_tan, v_lit)) != 0 {
                            vst1q_f32(out_ptr.add(px), v_one);
                        } else {
                            vst1q_f32(buf.as_mut_ptr(), max_tan);
                            for lane in 0..4 {
                                let v = buf[lane];
                                out_row[px + lane] = if v >= sat_tan {
                                    0.0
                                } else if v <= lit_tan {
                                    1.0
                                } else {
                                    shadow_lit_from_max_tan(v, altitude_deg, penumbra_deg, tan_alt)
                                };
                            }
                        }
                        px += 4;
                    }
                }
            }
        }
        px
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn sample_flat_tap_generic_avx2(
    base_ptr: *const f32,
    pad: usize,
    tap: FlatTap,
) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let p0 = unsafe { base_ptr.offset(tap.off) };
    match tap.kind {
        TapKind::Exact => unsafe { _mm256_loadu_ps(p0) },
        TapKind::Horiz => unsafe {
            let z0 = _mm256_loadu_ps(p0);
            let z1 = _mm256_loadu_ps(p0.add(1));
            _mm256_fmadd_ps(_mm256_sub_ps(z1, z0), _mm256_set1_ps(tap.wx), z0)
        },
        TapKind::Vert => unsafe {
            let z0 = _mm256_loadu_ps(p0);
            let z1 = _mm256_loadu_ps(p0.add(pad));
            _mm256_fmadd_ps(_mm256_sub_ps(z1, z0), _mm256_set1_ps(tap.wy), z0)
        },
        TapKind::Bilinear => unsafe {
            let z00 = _mm256_loadu_ps(p0);
            let z10 = _mm256_loadu_ps(p0.add(1));
            let z01 = _mm256_loadu_ps(p0.add(pad));
            let z11 = _mm256_loadu_ps(p0.add(pad + 1));
            let v_wx = _mm256_set1_ps(tap.wx);
            let v_wy = _mm256_set1_ps(tap.wy);
            let top = _mm256_fmadd_ps(_mm256_sub_ps(z10, z00), v_wx, z00);
            let bot = _mm256_fmadd_ps(_mm256_sub_ps(z11, z01), v_wx, z01);
            _mm256_fmadd_ps(_mm256_sub_ps(bot, top), v_wy, top)
        },
    }
}

/// Vectorized `atan(x)` in AVX2+FMA using Cephes 3-interval range reduction.
/// Max error < 2e-7 rad (< 1.2e-5 deg) across all finite `f32` and `±Inf`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn atan_ps_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    unsafe {
        let sign_mask = _mm256_set1_ps(-0.0);
        let sign = _mm256_and_ps(x, sign_mask);
        let ax = _mm256_andnot_ps(sign_mask, x);

        let v_one = _mm256_set1_ps(1.0);
        let t_hi = _mm256_set1_ps(2.414_213_7); // tan(3*pi/8)
        let t_lo = _mm256_set1_ps(0.414_213_57); // tan(pi/8)
        let pi_2 = _mm256_set1_ps(std::f32::consts::FRAC_PI_2);
        let pi_4 = _mm256_set1_ps(std::f32::consts::FRAC_PI_4);

        let gt_hi = _mm256_cmp_ps::<_CMP_GT_OQ>(ax, t_hi);
        let gt_lo = _mm256_cmp_ps::<_CMP_GT_OQ>(ax, t_lo);

        // Mid interval: z = (ax - 1) / (ax + 1), offset = pi/4
        let z_mid = _mm256_div_ps(_mm256_sub_ps(ax, v_one), _mm256_add_ps(ax, v_one));
        // High interval: z = -1 / ax, offset = pi/2
        let z_hi = _mm256_div_ps(_mm256_set1_ps(-1.0), ax);

        let z = _mm256_blendv_ps(_mm256_blendv_ps(ax, z_mid, gt_lo), z_hi, gt_hi);
        let offset =
            _mm256_blendv_ps(_mm256_blendv_ps(_mm256_setzero_ps(), pi_4, gt_lo), pi_2, gt_hi);

        // Degree-9 odd Cephes minimax polynomial on [-tan(pi/8), tan(pi/8)]
        let z2 = _mm256_mul_ps(z, z);
        let mut p = _mm256_set1_ps(8.053_744_6e-2);
        p = _mm256_fmadd_ps(p, z2, _mm256_set1_ps(-1.387_768_5e-1));
        p = _mm256_fmadd_ps(p, z2, _mm256_set1_ps(1.997_771_1e-1));
        p = _mm256_fmadd_ps(p, z2, _mm256_set1_ps(-3.333_295e-1));
        let poly = _mm256_fmadd_ps(_mm256_mul_ps(p, z2), z, z);

        _mm256_or_ps(_mm256_add_ps(offset, poly), sign)
    }
}

/// Vectorized `max_tan / sqrt(1 + max_tan^2)` using `rsqrt` + 1 Newton-Raphson step (~23-bit).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn sin_atan_nonneg_avx2(max_tan: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    unsafe {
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
        // Avoid Inf * 0 = NaN if max_tan > 1e18 (where sin(atan(max_tan)) == 1.0)
        let huge = _mm256_cmp_ps::<_CMP_GT_OQ>(max_tan, _mm256_set1_ps(1e18));
        _mm256_blendv_ps(res, v_one, huge)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn march_max_slice_avx2(
    base_ptr: *const f32,
    pad: usize,
    z_c: std::arch::x86_64::__m256,
    pattern: RayPattern,
    taps: &[FlatTap],
    mut acc: std::arch::x86_64::__m256,
) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    unsafe {
        match pattern {
            RayPattern::ExactOnly => {
                for t in taps {
                    let z_k = _mm256_loadu_ps(base_ptr.offset(t.off));
                    let slope = _mm256_mul_ps(_mm256_sub_ps(z_k, z_c), _mm256_set1_ps(t.scale));
                    acc = _mm256_max_ps(acc, slope);
                }
            }
            RayPattern::HorizOnly => {
                for t in taps {
                    let p0 = base_ptr.offset(t.off);
                    let z0 = _mm256_loadu_ps(p0);
                    let z1 = _mm256_loadu_ps(p0.add(1));
                    let z_k = _mm256_fmadd_ps(_mm256_sub_ps(z1, z0), _mm256_set1_ps(t.wx), z0);
                    let slope = _mm256_mul_ps(_mm256_sub_ps(z_k, z_c), _mm256_set1_ps(t.scale));
                    acc = _mm256_max_ps(acc, slope);
                }
            }
            RayPattern::VertOnly => {
                for t in taps {
                    let p0 = base_ptr.offset(t.off);
                    let z0 = _mm256_loadu_ps(p0);
                    let z1 = _mm256_loadu_ps(p0.add(pad));
                    let z_k = _mm256_fmadd_ps(_mm256_sub_ps(z1, z0), _mm256_set1_ps(t.wy), z0);
                    let slope = _mm256_mul_ps(_mm256_sub_ps(z_k, z_c), _mm256_set1_ps(t.scale));
                    acc = _mm256_max_ps(acc, slope);
                }
            }
            RayPattern::Generic => {
                for &t in taps {
                    let z_k = sample_flat_tap_generic_avx2(base_ptr, pad, t);
                    let slope = _mm256_mul_ps(_mm256_sub_ps(z_k, z_c), _mm256_set1_ps(t.scale));
                    acc = _mm256_max_ps(acc, slope);
                }
            }
        }
        acc
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn march_min_slice_avx2(
    base_ptr: *const f32,
    pad: usize,
    z_c: std::arch::x86_64::__m256,
    pattern: RayPattern,
    taps: &[FlatTap],
    mut acc: std::arch::x86_64::__m256,
) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    unsafe {
        match pattern {
            RayPattern::ExactOnly => {
                for t in taps {
                    let z_k = _mm256_loadu_ps(base_ptr.offset(t.off));
                    let slope = _mm256_mul_ps(_mm256_sub_ps(z_k, z_c), _mm256_set1_ps(t.scale));
                    acc = _mm256_min_ps(acc, slope);
                }
            }
            RayPattern::HorizOnly => {
                for t in taps {
                    let p0 = base_ptr.offset(t.off);
                    let z0 = _mm256_loadu_ps(p0);
                    let z1 = _mm256_loadu_ps(p0.add(1));
                    let z_k = _mm256_fmadd_ps(_mm256_sub_ps(z1, z0), _mm256_set1_ps(t.wx), z0);
                    let slope = _mm256_mul_ps(_mm256_sub_ps(z_k, z_c), _mm256_set1_ps(t.scale));
                    acc = _mm256_min_ps(acc, slope);
                }
            }
            RayPattern::VertOnly => {
                for t in taps {
                    let p0 = base_ptr.offset(t.off);
                    let z0 = _mm256_loadu_ps(p0);
                    let z1 = _mm256_loadu_ps(p0.add(pad));
                    let z_k = _mm256_fmadd_ps(_mm256_sub_ps(z1, z0), _mm256_set1_ps(t.wy), z0);
                    let slope = _mm256_mul_ps(_mm256_sub_ps(z_k, z_c), _mm256_set1_ps(t.scale));
                    acc = _mm256_min_ps(acc, slope);
                }
            }
            RayPattern::Generic => {
                for &t in taps {
                    let z_k = sample_flat_tap_generic_avx2(base_ptr, pad, t);
                    let slope = _mm256_mul_ps(_mm256_sub_ps(z_k, z_c), _mm256_set1_ps(t.scale));
                    acc = _mm256_min_ps(acc, slope);
                }
            }
        }
        acc
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn march_max_slice_4x_avx2(
    base_ptr: *const f32,
    pad: usize,
    z_c: [std::arch::x86_64::__m256; 4],
    pattern: RayPattern,
    taps: &[FlatTap],
    mut acc: [std::arch::x86_64::__m256; 4],
) -> [std::arch::x86_64::__m256; 4] {
    use std::arch::x86_64::*;
    unsafe {
        match pattern {
            RayPattern::ExactOnly => {
                for t in taps {
                    let p = base_ptr.offset(t.off);
                    let sc = _mm256_set1_ps(t.scale);
                    acc[0] = _mm256_max_ps(
                        acc[0],
                        _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(p), z_c[0]), sc),
                    );
                    acc[1] = _mm256_max_ps(
                        acc[1],
                        _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(p.add(8)), z_c[1]), sc),
                    );
                    acc[2] = _mm256_max_ps(
                        acc[2],
                        _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(p.add(16)), z_c[2]), sc),
                    );
                    acc[3] = _mm256_max_ps(
                        acc[3],
                        _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(p.add(24)), z_c[3]), sc),
                    );
                }
            }
            RayPattern::HorizOnly => {
                for t in taps {
                    let p = base_ptr.offset(t.off);
                    let wx = _mm256_set1_ps(t.wx);
                    let sc = _mm256_set1_ps(t.scale);
                    let l0 = _mm256_loadu_ps(p);
                    let r0 = _mm256_loadu_ps(p.add(1));
                    let z0 = _mm256_fmadd_ps(_mm256_sub_ps(r0, l0), wx, l0);
                    acc[0] = _mm256_max_ps(acc[0], _mm256_mul_ps(_mm256_sub_ps(z0, z_c[0]), sc));

                    let l1 = _mm256_loadu_ps(p.add(8));
                    let r1 = _mm256_loadu_ps(p.add(9));
                    let z1 = _mm256_fmadd_ps(_mm256_sub_ps(r1, l1), wx, l1);
                    acc[1] = _mm256_max_ps(acc[1], _mm256_mul_ps(_mm256_sub_ps(z1, z_c[1]), sc));

                    let l2 = _mm256_loadu_ps(p.add(16));
                    let r2 = _mm256_loadu_ps(p.add(17));
                    let z2 = _mm256_fmadd_ps(_mm256_sub_ps(r2, l2), wx, l2);
                    acc[2] = _mm256_max_ps(acc[2], _mm256_mul_ps(_mm256_sub_ps(z2, z_c[2]), sc));

                    let l3 = _mm256_loadu_ps(p.add(24));
                    let r3 = _mm256_loadu_ps(p.add(25));
                    let z3 = _mm256_fmadd_ps(_mm256_sub_ps(r3, l3), wx, l3);
                    acc[3] = _mm256_max_ps(acc[3], _mm256_mul_ps(_mm256_sub_ps(z3, z_c[3]), sc));
                }
            }
            RayPattern::VertOnly => {
                for t in taps {
                    let p = base_ptr.offset(t.off);
                    let p1 = p.add(pad);
                    let wy = _mm256_set1_ps(t.wy);
                    let sc = _mm256_set1_ps(t.scale);
                    let t0 = _mm256_loadu_ps(p);
                    let b0 = _mm256_loadu_ps(p1);
                    let z0 = _mm256_fmadd_ps(_mm256_sub_ps(b0, t0), wy, t0);
                    acc[0] = _mm256_max_ps(acc[0], _mm256_mul_ps(_mm256_sub_ps(z0, z_c[0]), sc));

                    let t1 = _mm256_loadu_ps(p.add(8));
                    let b1 = _mm256_loadu_ps(p1.add(8));
                    let z1 = _mm256_fmadd_ps(_mm256_sub_ps(b1, t1), wy, t1);
                    acc[1] = _mm256_max_ps(acc[1], _mm256_mul_ps(_mm256_sub_ps(z1, z_c[1]), sc));

                    let t2 = _mm256_loadu_ps(p.add(16));
                    let b2 = _mm256_loadu_ps(p1.add(16));
                    let z2 = _mm256_fmadd_ps(_mm256_sub_ps(b2, t2), wy, t2);
                    acc[2] = _mm256_max_ps(acc[2], _mm256_mul_ps(_mm256_sub_ps(z2, z_c[2]), sc));

                    let t3 = _mm256_loadu_ps(p.add(24));
                    let b3 = _mm256_loadu_ps(p1.add(24));
                    let z3 = _mm256_fmadd_ps(_mm256_sub_ps(b3, t3), wy, t3);
                    acc[3] = _mm256_max_ps(acc[3], _mm256_mul_ps(_mm256_sub_ps(z3, z_c[3]), sc));
                }
            }
            RayPattern::Generic => {
                for &t in taps {
                    let sc = _mm256_set1_ps(t.scale);
                    let z0 = sample_flat_tap_generic_avx2(base_ptr, pad, t);
                    let z1 = sample_flat_tap_generic_avx2(base_ptr.add(8), pad, t);
                    let z2 = sample_flat_tap_generic_avx2(base_ptr.add(16), pad, t);
                    let z3 = sample_flat_tap_generic_avx2(base_ptr.add(24), pad, t);
                    acc[0] = _mm256_max_ps(acc[0], _mm256_mul_ps(_mm256_sub_ps(z0, z_c[0]), sc));
                    acc[1] = _mm256_max_ps(acc[1], _mm256_mul_ps(_mm256_sub_ps(z1, z_c[1]), sc));
                    acc[2] = _mm256_max_ps(acc[2], _mm256_mul_ps(_mm256_sub_ps(z2, z_c[2]), sc));
                    acc[3] = _mm256_max_ps(acc[3], _mm256_mul_ps(_mm256_sub_ps(z3, z_c[3]), sc));
                }
            }
        }
        acc
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn march_min_slice_4x_avx2(
    base_ptr: *const f32,
    pad: usize,
    z_c: [std::arch::x86_64::__m256; 4],
    pattern: RayPattern,
    taps: &[FlatTap],
    mut acc: [std::arch::x86_64::__m256; 4],
) -> [std::arch::x86_64::__m256; 4] {
    use std::arch::x86_64::*;
    unsafe {
        match pattern {
            RayPattern::ExactOnly => {
                for t in taps {
                    let p = base_ptr.offset(t.off);
                    let sc = _mm256_set1_ps(t.scale);
                    acc[0] = _mm256_min_ps(
                        acc[0],
                        _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(p), z_c[0]), sc),
                    );
                    acc[1] = _mm256_min_ps(
                        acc[1],
                        _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(p.add(8)), z_c[1]), sc),
                    );
                    acc[2] = _mm256_min_ps(
                        acc[2],
                        _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(p.add(16)), z_c[2]), sc),
                    );
                    acc[3] = _mm256_min_ps(
                        acc[3],
                        _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(p.add(24)), z_c[3]), sc),
                    );
                }
            }
            RayPattern::HorizOnly => {
                for t in taps {
                    let p = base_ptr.offset(t.off);
                    let wx = _mm256_set1_ps(t.wx);
                    let sc = _mm256_set1_ps(t.scale);
                    let l0 = _mm256_loadu_ps(p);
                    let r0 = _mm256_loadu_ps(p.add(1));
                    let z0 = _mm256_fmadd_ps(_mm256_sub_ps(r0, l0), wx, l0);
                    acc[0] = _mm256_min_ps(acc[0], _mm256_mul_ps(_mm256_sub_ps(z0, z_c[0]), sc));

                    let l1 = _mm256_loadu_ps(p.add(8));
                    let r1 = _mm256_loadu_ps(p.add(9));
                    let z1 = _mm256_fmadd_ps(_mm256_sub_ps(r1, l1), wx, l1);
                    acc[1] = _mm256_min_ps(acc[1], _mm256_mul_ps(_mm256_sub_ps(z1, z_c[1]), sc));

                    let l2 = _mm256_loadu_ps(p.add(16));
                    let r2 = _mm256_loadu_ps(p.add(17));
                    let z2 = _mm256_fmadd_ps(_mm256_sub_ps(r2, l2), wx, l2);
                    acc[2] = _mm256_min_ps(acc[2], _mm256_mul_ps(_mm256_sub_ps(z2, z_c[2]), sc));

                    let l3 = _mm256_loadu_ps(p.add(24));
                    let r3 = _mm256_loadu_ps(p.add(25));
                    let z3 = _mm256_fmadd_ps(_mm256_sub_ps(r3, l3), wx, l3);
                    acc[3] = _mm256_min_ps(acc[3], _mm256_mul_ps(_mm256_sub_ps(z3, z_c[3]), sc));
                }
            }
            RayPattern::VertOnly => {
                for t in taps {
                    let p = base_ptr.offset(t.off);
                    let p1 = p.add(pad);
                    let wy = _mm256_set1_ps(t.wy);
                    let sc = _mm256_set1_ps(t.scale);
                    let t0 = _mm256_loadu_ps(p);
                    let b0 = _mm256_loadu_ps(p1);
                    let z0 = _mm256_fmadd_ps(_mm256_sub_ps(b0, t0), wy, t0);
                    acc[0] = _mm256_min_ps(acc[0], _mm256_mul_ps(_mm256_sub_ps(z0, z_c[0]), sc));

                    let t1 = _mm256_loadu_ps(p.add(8));
                    let b1 = _mm256_loadu_ps(p1.add(8));
                    let z1 = _mm256_fmadd_ps(_mm256_sub_ps(b1, t1), wy, t1);
                    acc[1] = _mm256_min_ps(acc[1], _mm256_mul_ps(_mm256_sub_ps(z1, z_c[1]), sc));

                    let t2 = _mm256_loadu_ps(p.add(16));
                    let b2 = _mm256_loadu_ps(p1.add(16));
                    let z2 = _mm256_fmadd_ps(_mm256_sub_ps(b2, t2), wy, t2);
                    acc[2] = _mm256_min_ps(acc[2], _mm256_mul_ps(_mm256_sub_ps(z2, z_c[2]), sc));

                    let t3 = _mm256_loadu_ps(p.add(24));
                    let b3 = _mm256_loadu_ps(p1.add(24));
                    let z3 = _mm256_fmadd_ps(_mm256_sub_ps(b3, t3), wy, t3);
                    acc[3] = _mm256_min_ps(acc[3], _mm256_mul_ps(_mm256_sub_ps(z3, z_c[3]), sc));
                }
            }
            RayPattern::Generic => {
                for &t in taps {
                    let sc = _mm256_set1_ps(t.scale);
                    let z0 = sample_flat_tap_generic_avx2(base_ptr, pad, t);
                    let z1 = sample_flat_tap_generic_avx2(base_ptr.add(8), pad, t);
                    let z2 = sample_flat_tap_generic_avx2(base_ptr.add(16), pad, t);
                    let z3 = sample_flat_tap_generic_avx2(base_ptr.add(24), pad, t);
                    acc[0] = _mm256_min_ps(acc[0], _mm256_mul_ps(_mm256_sub_ps(z0, z_c[0]), sc));
                    acc[1] = _mm256_min_ps(acc[1], _mm256_mul_ps(_mm256_sub_ps(z1, z_c[1]), sc));
                    acc[2] = _mm256_min_ps(acc[2], _mm256_mul_ps(_mm256_sub_ps(z2, z_c[2]), sc));
                    acc[3] = _mm256_min_ps(acc[3], _mm256_mul_ps(_mm256_sub_ps(z3, z_c[3]), sc));
                }
            }
        }
        acc
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn eval_horizon_row_avx2(
    elev: &[f32],
    w: usize,
    pad: usize,
    halo: usize,
    py: usize,
    op: &FlatOp<'_>,
    out_row: &mut [f32],
) -> usize {
    use std::arch::x86_64::*;
    unsafe {
        let row_base = (py + halo) * pad + halo;
        let mut px = 0usize;
        let out_ptr = out_row.as_mut_ptr();
        let v_zero = _mm256_setzero_ps();
        let v_one = _mm256_set1_ps(1.0);

        match *op {
            FlatOp::Svf { rays } => {
                let inv_d = _mm256_set1_ps(1.0 / (rays.len().max(1) as f32));
                while px + 32 <= w {
                    let base_ptr = elev.as_ptr().add(row_base + px);
                    let z_c = [
                        _mm256_loadu_ps(base_ptr),
                        _mm256_loadu_ps(base_ptr.add(8)),
                        _mm256_loadu_ps(base_ptr.add(16)),
                        _mm256_loadu_ps(base_ptr.add(24)),
                    ];
                    let mut s0 = v_zero;
                    let mut s1 = v_zero;
                    let mut s2 = v_zero;
                    let mut s3 = v_zero;
                    for ray in rays {
                        let [m0, m1, m2, m3] = march_max_slice_4x_avx2(
                            base_ptr,
                            pad,
                            z_c,
                            ray.pattern,
                            &ray.taps,
                            [v_zero; 4],
                        );
                        s0 = _mm256_add_ps(s0, sin_atan_nonneg_avx2(m0));
                        s1 = _mm256_add_ps(s1, sin_atan_nonneg_avx2(m1));
                        s2 = _mm256_add_ps(s2, sin_atan_nonneg_avx2(m2));
                        s3 = _mm256_add_ps(s3, sin_atan_nonneg_avx2(m3));
                    }
                    let svf0 = _mm256_min_ps(
                        _mm256_max_ps(_mm256_fnmadd_ps(s0, inv_d, v_one), v_zero),
                        v_one,
                    );
                    let svf1 = _mm256_min_ps(
                        _mm256_max_ps(_mm256_fnmadd_ps(s1, inv_d, v_one), v_zero),
                        v_one,
                    );
                    let svf2 = _mm256_min_ps(
                        _mm256_max_ps(_mm256_fnmadd_ps(s2, inv_d, v_one), v_zero),
                        v_one,
                    );
                    let svf3 = _mm256_min_ps(
                        _mm256_max_ps(_mm256_fnmadd_ps(s3, inv_d, v_one), v_zero),
                        v_one,
                    );
                    _mm256_storeu_ps(out_ptr.add(px), svf0);
                    _mm256_storeu_ps(out_ptr.add(px + 8), svf1);
                    _mm256_storeu_ps(out_ptr.add(px + 16), svf2);
                    _mm256_storeu_ps(out_ptr.add(px + 24), svf3);
                    px += 32;
                }
                while px + 8 <= w {
                    let base_ptr = elev.as_ptr().add(row_base + px);
                    let z_c = _mm256_loadu_ps(base_ptr);
                    let mut sum_sin = v_zero;
                    for ray in rays {
                        let max_tan = march_max_slice_avx2(
                            base_ptr,
                            pad,
                            z_c,
                            ray.pattern,
                            &ray.taps,
                            v_zero,
                        );
                        sum_sin = _mm256_add_ps(sum_sin, sin_atan_nonneg_avx2(max_tan));
                    }
                    let svf = _mm256_min_ps(
                        _mm256_max_ps(_mm256_fnmadd_ps(sum_sin, inv_d, v_one), v_zero),
                        v_one,
                    );
                    _mm256_storeu_ps(out_ptr.add(px), svf);
                    px += 8;
                }
            }
            FlatOp::Openness { kind, rays } => {
                let v_90 = _mm256_set1_ps(90.0);
                let v_180 = _mm256_set1_ps(180.0);
                let v_rad_to_deg = _mm256_set1_ps(RAD_TO_DEG);
                let inv_d = _mm256_set1_ps(1.0 / (rays.len().max(1) as f32));
                while px + 32 <= w {
                    let base_ptr = elev.as_ptr().add(row_base + px);
                    let z_c = [
                        _mm256_loadu_ps(base_ptr),
                        _mm256_loadu_ps(base_ptr.add(8)),
                        _mm256_loadu_ps(base_ptr.add(16)),
                        _mm256_loadu_ps(base_ptr.add(24)),
                    ];
                    let mut s0 = v_zero;
                    let mut s1 = v_zero;
                    let mut s2 = v_zero;
                    let mut s3 = v_zero;
                    match kind {
                        OpennessKind::Positive => {
                            let v_init = _mm256_set1_ps(f32::NEG_INFINITY);
                            for ray in rays {
                                if ray.taps.is_empty() {
                                    s0 = _mm256_add_ps(s0, v_90);
                                    s1 = _mm256_add_ps(s1, v_90);
                                    s2 = _mm256_add_ps(s2, v_90);
                                    s3 = _mm256_add_ps(s3, v_90);
                                    continue;
                                }
                                let [e0, e1, e2, e3] = march_max_slice_4x_avx2(
                                    base_ptr,
                                    pad,
                                    z_c,
                                    ray.pattern,
                                    &ray.taps,
                                    [v_init; 4],
                                );
                                s0 = _mm256_add_ps(
                                    s0,
                                    _mm256_fnmadd_ps(atan_ps_avx2(e0), v_rad_to_deg, v_90),
                                );
                                s1 = _mm256_add_ps(
                                    s1,
                                    _mm256_fnmadd_ps(atan_ps_avx2(e1), v_rad_to_deg, v_90),
                                );
                                s2 = _mm256_add_ps(
                                    s2,
                                    _mm256_fnmadd_ps(atan_ps_avx2(e2), v_rad_to_deg, v_90),
                                );
                                s3 = _mm256_add_ps(
                                    s3,
                                    _mm256_fnmadd_ps(atan_ps_avx2(e3), v_rad_to_deg, v_90),
                                );
                            }
                        }
                        OpennessKind::Negative => {
                            let v_init = _mm256_set1_ps(f32::INFINITY);
                            for ray in rays {
                                if ray.taps.is_empty() {
                                    s0 = _mm256_add_ps(s0, v_90);
                                    s1 = _mm256_add_ps(s1, v_90);
                                    s2 = _mm256_add_ps(s2, v_90);
                                    s3 = _mm256_add_ps(s3, v_90);
                                    continue;
                                }
                                let [e0, e1, e2, e3] = march_min_slice_4x_avx2(
                                    base_ptr,
                                    pad,
                                    z_c,
                                    ray.pattern,
                                    &ray.taps,
                                    [v_init; 4],
                                );
                                s0 = _mm256_add_ps(
                                    s0,
                                    _mm256_fmadd_ps(atan_ps_avx2(e0), v_rad_to_deg, v_90),
                                );
                                s1 = _mm256_add_ps(
                                    s1,
                                    _mm256_fmadd_ps(atan_ps_avx2(e1), v_rad_to_deg, v_90),
                                );
                                s2 = _mm256_add_ps(
                                    s2,
                                    _mm256_fmadd_ps(atan_ps_avx2(e2), v_rad_to_deg, v_90),
                                );
                                s3 = _mm256_add_ps(
                                    s3,
                                    _mm256_fmadd_ps(atan_ps_avx2(e3), v_rad_to_deg, v_90),
                                );
                            }
                        }
                    }
                    _mm256_storeu_ps(
                        out_ptr.add(px),
                        _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(s0, inv_d), v_zero), v_180),
                    );
                    _mm256_storeu_ps(
                        out_ptr.add(px + 8),
                        _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(s1, inv_d), v_zero), v_180),
                    );
                    _mm256_storeu_ps(
                        out_ptr.add(px + 16),
                        _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(s2, inv_d), v_zero), v_180),
                    );
                    _mm256_storeu_ps(
                        out_ptr.add(px + 24),
                        _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(s3, inv_d), v_zero), v_180),
                    );
                    px += 32;
                }
                while px + 8 <= w {
                    let base_ptr = elev.as_ptr().add(row_base + px);
                    let z_c = _mm256_loadu_ps(base_ptr);
                    let mut sum_deg = v_zero;
                    match kind {
                        OpennessKind::Positive => {
                            let v_init = _mm256_set1_ps(f32::NEG_INFINITY);
                            for ray in rays {
                                if ray.taps.is_empty() {
                                    sum_deg = _mm256_add_ps(sum_deg, v_90);
                                    continue;
                                }
                                let extreme = march_max_slice_avx2(
                                    base_ptr,
                                    pad,
                                    z_c,
                                    ray.pattern,
                                    &ray.taps,
                                    v_init,
                                );
                                sum_deg = _mm256_add_ps(
                                    sum_deg,
                                    _mm256_fnmadd_ps(atan_ps_avx2(extreme), v_rad_to_deg, v_90),
                                );
                            }
                        }
                        OpennessKind::Negative => {
                            let v_init = _mm256_set1_ps(f32::INFINITY);
                            for ray in rays {
                                if ray.taps.is_empty() {
                                    sum_deg = _mm256_add_ps(sum_deg, v_90);
                                    continue;
                                }
                                let extreme = march_min_slice_avx2(
                                    base_ptr,
                                    pad,
                                    z_c,
                                    ray.pattern,
                                    &ray.taps,
                                    v_init,
                                );
                                sum_deg = _mm256_add_ps(
                                    sum_deg,
                                    _mm256_fmadd_ps(atan_ps_avx2(extreme), v_rad_to_deg, v_90),
                                );
                            }
                        }
                    }
                    let res = _mm256_min_ps(
                        _mm256_max_ps(_mm256_mul_ps(sum_deg, inv_d), v_zero),
                        v_180,
                    );
                    _mm256_storeu_ps(out_ptr.add(px), res);
                    px += 8;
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
                    while px + 8 <= w {
                        _mm256_storeu_ps(out_ptr.add(px), v_zero);
                        px += 8;
                    }
                } else if penumbra_deg <= 1e-4 {
                    let v_tan_alt = _mm256_set1_ps(tan_alt);
                    while px + 8 <= w {
                        let base_ptr = elev.as_ptr().add(row_base + px);
                        let z_c = _mm256_loadu_ps(base_ptr);
                        let mut max_tan = v_zero;
                        for chunk in ray.taps.chunks(4) {
                            max_tan = march_max_slice_avx2(
                                base_ptr,
                                pad,
                                z_c,
                                ray.pattern,
                                chunk,
                                max_tan,
                            );
                            let mask = _mm256_cmp_ps::<_CMP_GT_OQ>(max_tan, v_tan_alt);
                            if _mm256_movemask_ps(mask) == 0xff {
                                break;
                            }
                        }
                        let mask = _mm256_cmp_ps::<_CMP_GT_OQ>(max_tan, v_tan_alt);
                        let lit = _mm256_blendv_ps(v_one, v_zero, mask);
                        _mm256_storeu_ps(out_ptr.add(px), lit);
                        px += 8;
                    }
                } else {
                    let v_sat = _mm256_set1_ps(sat_tan);
                    let v_lit = _mm256_set1_ps(lit_tan);
                    let mut buf = [0.0f32; 8];
                    while px + 8 <= w {
                        let base_ptr = elev.as_ptr().add(row_base + px);
                        let z_c = _mm256_loadu_ps(base_ptr);
                        let mut max_tan = v_zero;
                        for chunk in ray.taps.chunks(4) {
                            max_tan = march_max_slice_avx2(
                                base_ptr,
                                pad,
                                z_c,
                                ray.pattern,
                                chunk,
                                max_tan,
                            );
                            if _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GE_OQ>(max_tan, v_sat))
                                == 0xff
                            {
                                break;
                            }
                        }
                        let dark_mask =
                            _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GE_OQ>(max_tan, v_sat));
                        if dark_mask == 0xff {
                            _mm256_storeu_ps(out_ptr.add(px), v_zero);
                        } else {
                            let lit_mask =
                                _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LE_OQ>(max_tan, v_lit));
                            if lit_mask == 0xff {
                                _mm256_storeu_ps(out_ptr.add(px), v_one);
                            } else {
                                _mm256_storeu_ps(buf.as_mut_ptr(), max_tan);
                                for lane in 0..8 {
                                    let bit = 1 << lane;
                                    out_row[px + lane] = if (dark_mask & bit) != 0 {
                                        0.0
                                    } else if (lit_mask & bit) != 0 {
                                        1.0
                                    } else {
                                        shadow_lit_from_max_tan(
                                            buf[lane],
                                            altitude_deg,
                                            penumbra_deg,
                                            tan_alt,
                                        )
                                    };
                                }
                            }
                        }
                        px += 8;
                    }
                }
            }
        }
        px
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

    let flat_rays_storage: Vec<FlatRay> = if use_flat_simd {
        let all_diffs_finite = plane_diffs_finite(&elev[..pad * ph]);
        match op {
            HorizonOp::Svf { rays, z_factor } | HorizonOp::Openness { rays, z_factor, .. } => rays
                .iter()
                .map(|r| flatten_ray(r, pad, halo, z_factor, all_diffs_finite))
                .collect(),
            HorizonOp::Shadows { ray, z_factor, .. } => {
                vec![flatten_ray(ray, pad, halo, z_factor, all_diffs_finite)]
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
            #[cfg(target_arch = "aarch64")]
            {
                if let Some(ref fop) = flat_op {
                    unsafe { eval_horizon_row_neon(elev, w, pad, halo, py, fop, out_row) }
                } else {
                    0
                }
            }
            #[cfg(target_arch = "x86_64")]
            {
                if let Some(ref fop) = flat_op {
                    unsafe { eval_horizon_row_avx2(elev, w, pad, halo, py, fop, out_row) }
                } else {
                    0
                }
            }
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            {
                if let Some(ref fop) = flat_op {
                    unsafe { eval_horizon_row_wasm(elev, w, pad, halo, py, fop, out_row) }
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
    let Some((_pad, _ph, needed)) = super::checked_halo_dims(w, h, halo) else {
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

    #[test]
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

    #[test]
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

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn horizon_neon_math_helpers_accuracy() {
        use std::arch::aarch64::*;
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
        for chunk in atan_inputs.chunks_exact(4) {
            let mut out = [0.0f32; 4];
            unsafe {
                let v = vld1q_f32(chunk.as_ptr());
                vst1q_f32(out.as_mut_ptr(), atan_ps_neon(v));
            }
            for (&x, &got) in chunk.iter().zip(out.iter()) {
                let want = x.atan();
                assert!(
                    (got - want).abs() < 1e-6,
                    "atan_ps_neon({x}) = {got}, want {want}"
                );
            }
        }

        let sin_inputs: [f32; 12] = [
            0.0,
            1e-4,
            0.25,
            0.5,
            1.0,
            2.0,
            10.0,
            1e4,
            1e9,
            1e19,
            f32::MAX,
            f32::INFINITY,
        ];
        for chunk in sin_inputs.chunks_exact(4) {
            let mut out = [0.0f32; 4];
            unsafe {
                let v = vld1q_f32(chunk.as_ptr());
                vst1q_f32(out.as_mut_ptr(), sin_atan_nonneg_neon(v));
            }
            for (&x, &got) in chunk.iter().zip(out.iter()) {
                let want = if x > 1e18 {
                    1.0
                } else {
                    x / (1.0 + x * x).sqrt()
                };
                assert!(
                    (got - want).abs() < 1e-6,
                    "sin_atan_nonneg_neon({x}) = {got}, want {want}"
                );
            }
        }
    }
}
