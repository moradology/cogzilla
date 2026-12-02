//! Horizon-angle terrain ray-marching (`svf`, `openness`, `shadows`) and `shaded_relief`
//! ambient sky-occlusion + solar cast-shadow OKLab fusion.
//!
//! All ray marching runs in physical ground metres `(dx_m, dy_m)` with anisotropic pixel
//! stepping `(sin(az) / dx_m, -cos(az) / dy_m)` normalized to <= 1 px along the dominant axis,
//! SIMD vectorization (`aarch64` NEON `f32x4` / `x86_64` AVX2+FMA `f32x8`) on clean interior
//! planes, and finite-checked coastline/`NaN`/`±Inf` ray safety.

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
unsafe fn sample_tap_wasm(
    base_ptr: *const f32,
    pad: usize,
    tap: RayTap,
) -> core::arch::wasm32::v128 {
    use core::arch::wasm32::*;
    let p0 = unsafe { base_ptr.offset(tap.iy_off * (pad as isize) + tap.ix_off) };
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

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
unsafe fn eval_horizon_row_wasm(
    elev: &[f32],
    w: usize,
    pad: usize,
    halo: usize,
    py: usize,
    op: HorizonOp<'_>,
    out_row: &mut [f32],
) -> usize {
    use core::arch::wasm32::*;
    unsafe {
        let row_base = (py + halo) * pad + halo;
        let mut px = 0usize;
        let out_ptr = out_row.as_mut_ptr();
        let v_zero = f32x4_splat(0.0);
        let v_one = f32x4_splat(1.0);

        while px + 4 <= w {
            let base_ptr = elev.as_ptr().add(row_base + px);
            let z_c = v128_load(base_ptr as *const v128);

            match op {
                HorizonOp::Svf { rays, z_factor } => {
                    let mut sum_sin = v_zero;
                    for ray in rays {
                        let mut max_tan = v_zero;
                        for &tap in ray {
                            let z_k = sample_tap_wasm(base_ptr, pad, tap);
                            let scale = f32x4_splat(z_factor * tap.inv_dist_m);
                            let slope_tan = f32x4_mul(f32x4_sub(z_k, z_c), scale);
                            max_tan = f32x4_pmax(max_tan, slope_tan);
                        }
                        let denom = f32x4_sqrt(f32x4_add(v_one, f32x4_mul(max_tan, max_tan)));
                        let sin_g = f32x4_div(max_tan, denom);
                        sum_sin = f32x4_add(sum_sin, sin_g);
                    }
                    let inv_d = f32x4_splat(1.0 / (rays.len().max(1) as f32));
                    let svf = f32x4_min(
                        f32x4_max(f32x4_sub(v_one, f32x4_mul(sum_sin, inv_d)), v_zero),
                        v_one,
                    );
                    v128_store(out_ptr.add(px) as *mut v128, svf);
                }
                HorizonOp::Openness {
                    kind,
                    rays,
                    z_factor,
                } => {
                    let mut buf = [0.0f32; 4];
                    let mut sum_deg = [0.0f32; 4];
                    for ray in rays {
                        let mut extreme = match kind {
                            OpennessKind::Positive => f32x4_splat(f32::NEG_INFINITY),
                            OpennessKind::Negative => f32x4_splat(f32::INFINITY),
                        };
                        for &tap in ray {
                            let z_k = sample_tap_wasm(base_ptr, pad, tap);
                            let scale = f32x4_splat(z_factor * tap.inv_dist_m);
                            let slope_tan = f32x4_mul(f32x4_sub(z_k, z_c), scale);
                            extreme = match kind {
                                OpennessKind::Positive => f32x4_pmax(extreme, slope_tan),
                                OpennessKind::Negative => f32x4_pmin(extreme, slope_tan),
                            };
                        }
                        v128_store(buf.as_mut_ptr() as *mut v128, extreme);
                        for lane in 0..4 {
                            let theta = buf[lane].atan() * RAD_TO_DEG;
                            sum_deg[lane] += match kind {
                                OpennessKind::Positive => 90.0 - theta,
                                OpennessKind::Negative => 90.0 + theta,
                            };
                        }
                    }
                    let inv_d = 1.0 / (rays.len().max(1) as f32);
                    for lane in 0..4 {
                        out_row[px + lane] = (sum_deg[lane] * inv_d).clamp(0.0, 180.0);
                    }
                }
                HorizonOp::Shadows {
                    ray,
                    altitude_deg,
                    penumbra_deg,
                    z_factor,
                } => {
                    if altitude_deg <= 0.0
                        && (penumbra_deg <= 1e-4 || altitude_deg <= -0.5 * penumbra_deg)
                    {
                        v128_store(out_ptr.add(px) as *mut v128, v_zero);
                    } else {
                        let mut max_tan = v_zero;
                        for &tap in ray {
                            let z_k = sample_tap_wasm(base_ptr, pad, tap);
                            let scale = f32x4_splat(z_factor * tap.inv_dist_m);
                            let slope_tan = f32x4_mul(f32x4_sub(z_k, z_c), scale);
                            max_tan = f32x4_pmax(max_tan, slope_tan);
                        }
                        if penumbra_deg <= 1e-4 {
                            let v_tan_alt = f32x4_splat(altitude_deg.to_radians().tan());
                            let shadowed = f32x4_gt(max_tan, v_tan_alt);
                            let lit = v128_bitselect(v_zero, v_one, shadowed);
                            v128_store(out_ptr.add(px) as *mut v128, lit);
                        } else {
                            let mut buf = [0.0f32; 4];
                            v128_store(buf.as_mut_ptr() as *mut v128, max_tan);
                            let tan_alt = altitude_deg.to_radians().tan();
                            for lane in 0..4 {
                                out_row[px + lane] = shadow_lit_from_max_tan(
                                    buf[lane],
                                    altitude_deg,
                                    penumbra_deg,
                                    tan_alt,
                                );
                            }
                        }
                    }
                }
            }
            px += 4;
        }
        px
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn sample_tap_neon(
    base_ptr: *const f32,
    pad: usize,
    tap: RayTap,
) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    let p0 = unsafe { base_ptr.offset(tap.iy_off * (pad as isize) + tap.ix_off) };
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

#[cfg(target_arch = "aarch64")]
unsafe fn eval_horizon_row_neon(
    elev: &[f32],
    w: usize,
    pad: usize,
    halo: usize,
    py: usize,
    op: HorizonOp<'_>,
    out_row: &mut [f32],
) -> usize {
    use std::arch::aarch64::*;
    unsafe {
        let row_base = (py + halo) * pad + halo;
        let mut px = 0usize;
        let out_ptr = out_row.as_mut_ptr();
        let v_zero = vdupq_n_f32(0.0);
        let v_one = vdupq_n_f32(1.0);

        while px + 4 <= w {
            let base_ptr = elev.as_ptr().add(row_base + px);
            let z_c = vld1q_f32(base_ptr);

            match op {
                HorizonOp::Svf { rays, z_factor } => {
                    let mut sum_sin = v_zero;
                    for ray in rays {
                        let mut max_tan = v_zero;
                        for &tap in ray {
                            let z_k = sample_tap_neon(base_ptr, pad, tap);
                            let scale = vdupq_n_f32(z_factor * tap.inv_dist_m);
                            let slope_tan = vmulq_f32(vsubq_f32(z_k, z_c), scale);
                            max_tan = vmaxq_f32(max_tan, slope_tan);
                        }
                        let denom = vsqrtq_f32(vfmaq_f32(v_one, max_tan, max_tan));
                        let sin_g = vdivq_f32(max_tan, denom);
                        sum_sin = vaddq_f32(sum_sin, sin_g);
                    }
                    let inv_d = vdupq_n_f32(1.0 / (rays.len().max(1) as f32));
                    let svf = vminq_f32(vmaxq_f32(vfmsq_f32(v_one, sum_sin, inv_d), v_zero), v_one);
                    vst1q_f32(out_ptr.add(px), svf);
                }
                HorizonOp::Openness {
                    kind,
                    rays,
                    z_factor,
                } => {
                    let mut buf = [0.0f32; 4];
                    let mut sum_deg = [0.0f32; 4];
                    for ray in rays {
                        let mut extreme = match kind {
                            OpennessKind::Positive => vdupq_n_f32(f32::NEG_INFINITY),
                            OpennessKind::Negative => vdupq_n_f32(f32::INFINITY),
                        };
                        for &tap in ray {
                            let z_k = sample_tap_neon(base_ptr, pad, tap);
                            let scale = vdupq_n_f32(z_factor * tap.inv_dist_m);
                            let slope_tan = vmulq_f32(vsubq_f32(z_k, z_c), scale);
                            extreme = match kind {
                                OpennessKind::Positive => vmaxq_f32(extreme, slope_tan),
                                OpennessKind::Negative => vminq_f32(extreme, slope_tan),
                            };
                        }
                        vst1q_f32(buf.as_mut_ptr(), extreme);
                        for lane in 0..4 {
                            let theta = buf[lane].atan() * RAD_TO_DEG;
                            sum_deg[lane] += match kind {
                                OpennessKind::Positive => 90.0 - theta,
                                OpennessKind::Negative => 90.0 + theta,
                            };
                        }
                    }
                    let inv_d = 1.0 / (rays.len().max(1) as f32);
                    for lane in 0..4 {
                        out_row[px + lane] = (sum_deg[lane] * inv_d).clamp(0.0, 180.0);
                    }
                }
                HorizonOp::Shadows {
                    ray,
                    altitude_deg,
                    penumbra_deg,
                    z_factor,
                } => {
                    if altitude_deg <= 0.0
                        && (penumbra_deg <= 1e-4 || altitude_deg <= -0.5 * penumbra_deg)
                    {
                        vst1q_f32(out_ptr.add(px), v_zero);
                    } else {
                        let mut max_tan = v_zero;
                        for &tap in ray {
                            let z_k = sample_tap_neon(base_ptr, pad, tap);
                            let scale = vdupq_n_f32(z_factor * tap.inv_dist_m);
                            let slope_tan = vmulq_f32(vsubq_f32(z_k, z_c), scale);
                            max_tan = vmaxq_f32(max_tan, slope_tan);
                        }
                        if penumbra_deg <= 1e-4 {
                            let v_tan_alt = vdupq_n_f32(altitude_deg.to_radians().tan());
                            let shadowed = vcgtq_f32(max_tan, v_tan_alt);
                            let lit = vbslq_f32(shadowed, v_zero, v_one);
                            vst1q_f32(out_ptr.add(px), lit);
                        } else {
                            let mut buf = [0.0f32; 4];
                            vst1q_f32(buf.as_mut_ptr(), max_tan);
                            let tan_alt = altitude_deg.to_radians().tan();
                            for lane in 0..4 {
                                out_row[px + lane] = shadow_lit_from_max_tan(
                                    buf[lane],
                                    altitude_deg,
                                    penumbra_deg,
                                    tan_alt,
                                );
                            }
                        }
                    }
                }
            }
            px += 4;
        }
        px
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn sample_tap_avx2(
    base_ptr: *const f32,
    pad: usize,
    tap: RayTap,
) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let p0 = unsafe { base_ptr.offset(tap.iy_off * (pad as isize) + tap.ix_off) };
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn eval_horizon_row_avx2(
    elev: &[f32],
    w: usize,
    pad: usize,
    halo: usize,
    py: usize,
    op: HorizonOp<'_>,
    out_row: &mut [f32],
) -> usize {
    use std::arch::x86_64::*;
    unsafe {
        let row_base = (py + halo) * pad + halo;
        let mut px = 0usize;
        let out_ptr = out_row.as_mut_ptr();
        let v_zero = _mm256_setzero_ps();
        let v_one = _mm256_set1_ps(1.0);

        while px + 8 <= w {
            let base_ptr = elev.as_ptr().add(row_base + px);
            let z_c = _mm256_loadu_ps(base_ptr);

            match op {
                HorizonOp::Svf { rays, z_factor } => {
                    let mut sum_sin = v_zero;
                    for ray in rays {
                        let mut max_tan = v_zero;
                        for &tap in ray {
                            let z_k = sample_tap_avx2(base_ptr, pad, tap);
                            let scale = _mm256_set1_ps(z_factor * tap.inv_dist_m);
                            let slope_tan = _mm256_mul_ps(_mm256_sub_ps(z_k, z_c), scale);
                            max_tan = _mm256_max_ps(max_tan, slope_tan);
                        }
                        let denom = _mm256_sqrt_ps(_mm256_fmadd_ps(max_tan, max_tan, v_one));
                        let sin_g = _mm256_div_ps(max_tan, denom);
                        sum_sin = _mm256_add_ps(sum_sin, sin_g);
                    }
                    let inv_d = _mm256_set1_ps(1.0 / (rays.len().max(1) as f32));
                    let svf = _mm256_min_ps(
                        _mm256_max_ps(_mm256_fnmadd_ps(sum_sin, inv_d, v_one), v_zero),
                        v_one,
                    );
                    _mm256_storeu_ps(out_ptr.add(px), svf);
                }
                HorizonOp::Openness {
                    kind,
                    rays,
                    z_factor,
                } => {
                    let mut buf = [0.0f32; 8];
                    let mut sum_deg = [0.0f32; 8];
                    for ray in rays {
                        let mut extreme = match kind {
                            OpennessKind::Positive => _mm256_set1_ps(f32::NEG_INFINITY),
                            OpennessKind::Negative => _mm256_set1_ps(f32::INFINITY),
                        };
                        for &tap in ray {
                            let z_k = sample_tap_avx2(base_ptr, pad, tap);
                            let scale = _mm256_set1_ps(z_factor * tap.inv_dist_m);
                            let slope_tan = _mm256_mul_ps(_mm256_sub_ps(z_k, z_c), scale);
                            extreme = match kind {
                                OpennessKind::Positive => _mm256_max_ps(extreme, slope_tan),
                                OpennessKind::Negative => _mm256_min_ps(extreme, slope_tan),
                            };
                        }
                        _mm256_storeu_ps(buf.as_mut_ptr(), extreme);
                        for lane in 0..8 {
                            let theta = buf[lane].atan() * RAD_TO_DEG;
                            sum_deg[lane] += match kind {
                                OpennessKind::Positive => 90.0 - theta,
                                OpennessKind::Negative => 90.0 + theta,
                            };
                        }
                    }
                    let inv_d = 1.0 / (rays.len().max(1) as f32);
                    for lane in 0..8 {
                        out_row[px + lane] = (sum_deg[lane] * inv_d).clamp(0.0, 180.0);
                    }
                }
                HorizonOp::Shadows {
                    ray,
                    altitude_deg,
                    penumbra_deg,
                    z_factor,
                } => {
                    if altitude_deg <= 0.0
                        && (penumbra_deg <= 1e-4 || altitude_deg <= -0.5 * penumbra_deg)
                    {
                        _mm256_storeu_ps(out_ptr.add(px), v_zero);
                    } else {
                        let mut max_tan = v_zero;
                        for &tap in ray {
                            let z_k = sample_tap_avx2(base_ptr, pad, tap);
                            let scale = _mm256_set1_ps(z_factor * tap.inv_dist_m);
                            let slope_tan = _mm256_mul_ps(_mm256_sub_ps(z_k, z_c), scale);
                            max_tan = _mm256_max_ps(max_tan, slope_tan);
                        }
                        if penumbra_deg <= 1e-4 {
                            let v_tan_alt = _mm256_set1_ps(altitude_deg.to_radians().tan());
                            let mask = _mm256_cmp_ps::<_CMP_GT_OQ>(max_tan, v_tan_alt);
                            let lit = _mm256_blendv_ps(v_one, v_zero, mask);
                            _mm256_storeu_ps(out_ptr.add(px), lit);
                        } else {
                            let mut buf = [0.0f32; 8];
                            _mm256_storeu_ps(buf.as_mut_ptr(), max_tan);
                            let tan_alt = altitude_deg.to_radians().tan();
                            for lane in 0..8 {
                                out_row[px + lane] = shadow_lit_from_max_tan(
                                    buf[lane],
                                    altitude_deg,
                                    penumbra_deg,
                                    tan_alt,
                                );
                            }
                        }
                    }
                }
            }
            px += 8;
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
    let mut out = vec![f32::NAN; w * h];
    for py in 0..h {
        let out_row = &mut out[py * w..(py + 1) * w];
        let start_px = if all_finite {
            #[cfg(target_arch = "aarch64")]
            {
                unsafe { eval_horizon_row_neon(elev, w, pad, halo, py, op, out_row) }
            }
            #[cfg(target_arch = "x86_64")]
            {
                if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                    unsafe { eval_horizon_row_avx2(elev, w, pad, halo, py, op, out_row) }
                } else {
                    0
                }
            }
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            {
                unsafe { eval_horizon_row_wasm(elev, w, pad, halo, py, op, out_row) }
            }
            #[cfg(not(any(
                target_arch = "aarch64",
                target_arch = "x86_64",
                all(target_arch = "wasm32", target_feature = "simd128")
            )))]
            {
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
