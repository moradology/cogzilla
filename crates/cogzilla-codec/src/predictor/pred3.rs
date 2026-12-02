//! Predictor 3 (TIFF Technical Note 3 floating-point byte-unshuffle) decoders, SIMD kernels,
//! and forward encoders.

use crate::ByteOrder;

use super::pred1::{f16_to_f32, quantize_f16_nodata, reconstruct_f16_uncompressed};
use super::{
    check_complex_f32, check_complex_f64, check_val, check_val_f64, clamp_f64_stat, finalize_stats,
    prefix_sum_scalar, validate_tile_buf,
};
#[cfg(target_arch = "x86_64")]
use super::{prefix_sum_stride1_avx2, prefix_sum_stride3_avx2};
#[cfg(target_arch = "aarch64")]
use super::{prefix_sum_stride1_neon, prefix_sum_stride3_neon};
use crate::CodecError;
use crate::slab::{AlignedF32Slab, BandData, DecodedBand};

// ============================================================================
// ARM64 NEON Unshuffle Kernels
// ============================================================================

/// Transpose 4×16 byte planes `(b0=LSB .. b3=MSB)` into 16 `f32` values, normalize nodata,
/// accumulate min/max/valid/nodata masks, and store to `dst_f32`.
///
/// # Safety
/// Must be called on an `aarch64` target (NEON is mandatory). Caller must ensure `dst_f32`
/// points to at least 16 writable `f32` elements.
#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[derive(Debug)]
struct BandF32Stats<'a> {
    any_valid: &'a mut bool,
    any_nodata: &'a mut bool,
    min_val: &'a mut f32,
    max_val: &'a mut f32,
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[derive(Debug)]
struct Rgb3F32Stats<'a> {
    any_valid: &'a mut [bool; 3],
    any_nodata: &'a mut [bool; 3],
    min_val: &'a mut [f32; 3],
    max_val: &'a mut [f32; 3],
}

#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy)]
struct NeonNodataCfg {
    has_finite_nd: bool,
    v_nd: std::arch::aarch64::float32x4_t,
    v_nan: std::arch::aarch64::float32x4_t,
}

#[cfg(target_arch = "aarch64")]
struct NeonStatsAcc<'a> {
    v_min: &'a mut std::arch::aarch64::float32x4_t,
    v_max: &'a mut std::arch::aarch64::float32x4_t,
    v_any_valid: &'a mut std::arch::aarch64::uint32x4_t,
    v_any_nodata: &'a mut std::arch::aarch64::uint32x4_t,
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use super::{prefix_sum_stride1_wasm, prefix_sum_stride3_wasm};

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn transpose_and_store_16_f32_wasm(
    bytes: [core::arch::wasm32::v128; 4], // [LSB (p3), byte 1 (p2), byte 2 (p1), MSB (p0)]
    dst_f32: *mut f32,
    has_finite_nd: bool,
    v_nd: core::arch::wasm32::v128,
    v_nan: core::arch::wasm32::v128,
    v_min: &mut core::arch::wasm32::v128,
    v_max: &mut core::arch::wasm32::v128,
    v_any_valid: &mut core::arch::wasm32::v128,
    v_any_nodata: &mut core::arch::wasm32::v128,
) {
    use core::arch::wasm32::*;
    let [b0, b1, b2, b3] = bytes;
    // SAFETY: `simd128` enabled and caller guarantees 16 writable `f32`s at `dst_f32`.
    unsafe {
        let lo01 = i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(b0, b1);
        let hi01 = i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(b0, b1);
        let lo23 = i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(b2, b3);
        let hi23 = i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(b2, b3);

        let mut f0 = u16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(lo01, lo23);
        let mut f1 = u16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(lo01, lo23);
        let mut f2 = u16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(hi01, hi23);
        let mut f3 = u16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(hi01, hi23);

        macro_rules! proc_v {
            ($fv:expr) => {{
                let not_nan = f32x4_eq($fv, $fv);
                let valid = if has_finite_nd {
                    v128_andnot(not_nan, f32x4_eq($fv, v_nd))
                } else {
                    not_nan
                };
                *v_any_valid = v128_or(*v_any_valid, valid);
                *v_any_nodata = v128_or(*v_any_nodata, v128_not(valid));
                if has_finite_nd {
                    $fv = v128_bitselect($fv, v_nan, valid);
                }
                *v_min = f32x4_pmin(*v_min, $fv);
                *v_max = f32x4_pmax(*v_max, $fv);
            }};
        }

        proc_v!(f0);
        proc_v!(f1);
        proc_v!(f2);
        proc_v!(f3);

        v128_store(dst_f32 as *mut v128, f0);
        v128_store(dst_f32.add(4) as *mut v128, f1);
        v128_store(dst_f32.add(8) as *mut v128, f2);
        v128_store(dst_f32.add(12) as *mut v128, f3);
    }
}

/// Hardware-accelerated 1-band Predictor-3 byte-unshuffle on WASM `simd128`.
///
/// # Safety
/// Must be called on `wasm32` with `simd128` enabled; `p0..p3` each have length `>= dst.len()`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
unsafe fn unshuffle_row_stride1_wasm(
    planes: [&[u8]; 4],
    dst: &mut [f32],
    finite_nodata: Option<f32>,
    stats: BandF32Stats<'_>,
) {
    use core::arch::wasm32::*;
    let [p0, p1, p2, p3] = planes;
    let BandF32Stats {
        any_valid,
        any_nodata,
        min_val,
        max_val,
    } = stats;
    let n = dst.len();
    let mut i = 0usize;

    let mut v_min = f32x4_splat(f32::INFINITY);
    let mut v_max = f32x4_splat(f32::NEG_INFINITY);
    let mut v_any_valid = u32x4_splat(0);
    let mut v_any_nodata = u32x4_splat(0);
    let v_nan = f32x4_splat(f32::NAN);
    let has_finite_nd = finite_nodata.is_some();
    let v_nd = f32x4_splat(finite_nodata.unwrap_or(0.0));

    while i + 16 <= n {
        // SAFETY: `i + 16 <= n == dst.len()` and `p0..p3` each have `>= n` bytes.
        unsafe {
            let b0 = v128_load(p3.as_ptr().add(i) as *const v128);
            let b1 = v128_load(p2.as_ptr().add(i) as *const v128);
            let b2 = v128_load(p1.as_ptr().add(i) as *const v128);
            let b3 = v128_load(p0.as_ptr().add(i) as *const v128);
            transpose_and_store_16_f32_wasm(
                [b0, b1, b2, b3],
                dst.as_mut_ptr().add(i),
                has_finite_nd,
                v_nd,
                v_nan,
                &mut v_min,
                &mut v_max,
                &mut v_any_valid,
                &mut v_any_nodata,
            );
        }
        i += 16;
    }

    if v128_any_true(v_any_valid) {
        *any_valid = true;
        let mn = f32x4_extract_lane::<0>(v_min)
            .min(f32x4_extract_lane::<1>(v_min))
            .min(f32x4_extract_lane::<2>(v_min))
            .min(f32x4_extract_lane::<3>(v_min));
        let mx = f32x4_extract_lane::<0>(v_max)
            .max(f32x4_extract_lane::<1>(v_max))
            .max(f32x4_extract_lane::<2>(v_max))
            .max(f32x4_extract_lane::<3>(v_max));
        if mn < *min_val {
            *min_val = mn;
        }
        if mx > *max_val {
            *max_val = mx;
        }
    }
    if v128_any_true(v_any_nodata) {
        *any_nodata = true;
    }

    while i < n {
        let raw = f32::from_le_bytes([p3[i], p2[i], p1[i], p0[i]]);
        let (v, is_nd) = check_val(raw, finite_nodata);
        dst[i] = v;
        if is_nd {
            *any_nodata = true;
        } else {
            *any_valid = true;
            if v < *min_val {
                *min_val = v;
            }
            if v > *max_val {
                *max_val = v;
            }
        }
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn transpose_and_store_16_f32_neon(
    bytes: [std::arch::aarch64::uint8x16_t; 4], // [LSB (p3), byte 1 (p2), byte 2 (p1), MSB (p0)]
    dst_f32: *mut f32,
    nd: NeonNodataCfg,
    acc: NeonStatsAcc<'_>,
) {
    let [b0, b1, b2, b3] = bytes;
    let NeonNodataCfg {
        has_finite_nd,
        v_nd,
        v_nan,
    } = nd;
    let NeonStatsAcc {
        v_min,
        v_max,
        v_any_valid,
        v_any_nodata,
    } = acc;
    use std::arch::aarch64::*;
    // SAFETY: NEON is mandatory on `aarch64`, and caller guarantees 16 writable `f32`s at `dst_f32`;
    // `vst1q_f32` accepts unaligned pointers on AArch64.
    unsafe {
        let lo01 = vzip1q_u8(b0, b1);
        let hi01 = vzip2q_u8(b0, b1);
        let lo23 = vzip1q_u8(b2, b3);
        let hi23 = vzip2q_u8(b2, b3);

        let mut f0 = vreinterpretq_f32_u16(vzip1q_u16(
            vreinterpretq_u16_u8(lo01),
            vreinterpretq_u16_u8(lo23),
        ));
        let mut f1 = vreinterpretq_f32_u16(vzip2q_u16(
            vreinterpretq_u16_u8(lo01),
            vreinterpretq_u16_u8(lo23),
        ));
        let mut f2 = vreinterpretq_f32_u16(vzip1q_u16(
            vreinterpretq_u16_u8(hi01),
            vreinterpretq_u16_u8(hi23),
        ));
        let mut f3 = vreinterpretq_f32_u16(vzip2q_u16(
            vreinterpretq_u16_u8(hi01),
            vreinterpretq_u16_u8(hi23),
        ));

        macro_rules! proc_v {
            ($fv:expr) => {{
                let not_nan = vceqq_f32($fv, $fv);
                let valid = if has_finite_nd {
                    vbicq_u32(not_nan, vceqq_f32($fv, v_nd))
                } else {
                    not_nan
                };
                *v_any_valid = vorrq_u32(*v_any_valid, valid);
                *v_any_nodata = vorrq_u32(*v_any_nodata, vmvnq_u32(valid));
                if has_finite_nd {
                    $fv = vbslq_f32(valid, $fv, v_nan);
                }
                *v_min = vminnmq_f32(*v_min, $fv);
                *v_max = vmaxnmq_f32(*v_max, $fv);
            }};
        }

        proc_v!(f0);
        proc_v!(f1);
        proc_v!(f2);
        proc_v!(f3);

        vst1q_f32(dst_f32, f0);
        vst1q_f32(dst_f32.add(4), f1);
        vst1q_f32(dst_f32.add(8), f2);
        vst1q_f32(dst_f32.add(12), f3);
    }
}

/// Hardware-accelerated 1-band Predictor-3 byte-unshuffle on ARM64 NEON.
///
/// # Safety
/// Must be called on an `aarch64` target (NEON is mandatory). Caller must ensure
/// `p0..p3` each have length `>= dst.len()`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn unshuffle_row_stride1_neon(
    planes: [&[u8]; 4],
    dst: &mut [f32],
    finite_nodata: Option<f32>,
    stats: BandF32Stats<'_>,
) {
    let [p0, p1, p2, p3] = planes;
    let BandF32Stats {
        any_valid,
        any_nodata,
        min_val,
        max_val,
    } = stats;
    use std::arch::aarch64::*;
    let n = dst.len();
    let mut i = 0usize;

    // SAFETY: NEON is mandatory on `aarch64`; pure register splat intrinsics.
    let mut v_min = unsafe { vdupq_n_f32(f32::INFINITY) };
    // SAFETY: NEON is mandatory on `aarch64`; pure register splat intrinsic.
    let mut v_max = unsafe { vdupq_n_f32(f32::NEG_INFINITY) };
    // SAFETY: NEON is mandatory on `aarch64`; pure register splat intrinsic.
    let mut v_any_valid = unsafe { vdupq_n_u32(0) };
    // SAFETY: NEON is mandatory on `aarch64`; pure register splat intrinsic.
    let mut v_any_nodata = unsafe { vdupq_n_u32(0) };
    // SAFETY: NEON is mandatory on `aarch64`; pure register splat intrinsic.
    let v_nan = unsafe { vdupq_n_f32(f32::NAN) };
    let has_finite_nd = finite_nodata.is_some();
    // SAFETY: NEON is mandatory on `aarch64`; pure register splat intrinsic.
    let v_nd = unsafe { vdupq_n_f32(finite_nodata.unwrap_or(0.0)) };

    while i + 16 <= n {
        // SAFETY: `i + 16 <= n == dst.len()` and caller guarantees `p0..p3` each have `>= n` bytes,
        // so 16 readable bytes exist at `p*.as_ptr().add(i)` and 16 writable `f32`s at `dst.as_mut_ptr().add(i)`.
        unsafe {
            let b0 = vld1q_u8(p3.as_ptr().add(i));
            let b1 = vld1q_u8(p2.as_ptr().add(i));
            let b2 = vld1q_u8(p1.as_ptr().add(i));
            let b3 = vld1q_u8(p0.as_ptr().add(i));
            transpose_and_store_16_f32_neon(
                [b0, b1, b2, b3],
                dst.as_mut_ptr().add(i),
                NeonNodataCfg {
                    has_finite_nd,
                    v_nd,
                    v_nan,
                },
                NeonStatsAcc {
                    v_min: &mut v_min,
                    v_max: &mut v_max,
                    v_any_valid: &mut v_any_valid,
                    v_any_nodata: &mut v_any_nodata,
                },
            );
        }
        i += 16;
    }

    // SAFETY: NEON is mandatory on `aarch64`; pure horizontal reduction intrinsics.
    unsafe {
        if vmaxvq_u32(v_any_valid) != 0 {
            *any_valid = true;
            let mn = vminnmvq_f32(v_min);
            let mx = vmaxnmvq_f32(v_max);
            if mn < *min_val {
                *min_val = mn;
            }
            if mx > *max_val {
                *max_val = mx;
            }
        }
        if vmaxvq_u32(v_any_nodata) != 0 {
            *any_nodata = true;
        }
    }

    while i < n {
        let raw = f32::from_le_bytes([p3[i], p2[i], p1[i], p0[i]]);
        let (v, is_nd) = check_val(raw, finite_nodata);
        dst[i] = v;
        if is_nd {
            *any_nodata = true;
        } else {
            *any_valid = true;
            if v < *min_val {
                *min_val = v;
            }
            if v > *max_val {
                *max_val = v;
            }
        }
        i += 1;
    }
}

/// Hardware-accelerated 3-band chunky Predictor-3 unshuffle + planar deinterleave on ARM64 NEON
/// using `vld3q_u8` (deinterleaves 16 RGB pixels / 48 floats / 192 bytes per iteration in registers!).
///
/// # Safety
/// Must be called on an `aarch64` target (NEON is mandatory). Caller must ensure
/// `p0..p3` each have `>= dst0.len() * 3` bytes and `dst1.len() >= dst0.len()`, `dst2.len() >= dst0.len()`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn unshuffle_row_stride3_neon(
    planes: [&[u8]; 4],
    dst: [&mut [f32]; 3],
    finite_nodata: Option<f32>,
    stats: &mut Rgb3F32Stats<'_>,
) {
    let [p0, p1, p2, p3] = planes;
    let [dst0, dst1, dst2] = dst;
    let Rgb3F32Stats {
        any_valid,
        any_nodata,
        min_val,
        max_val,
    } = stats;
    use std::arch::aarch64::*;
    let w = dst0.len();
    let mut x = 0usize;

    // SAFETY: NEON is mandatory on `aarch64`; pure register splat intrinsics.
    let v_nan = unsafe { vdupq_n_f32(f32::NAN) };
    let has_finite_nd = finite_nodata.is_some();
    // SAFETY: NEON is mandatory on `aarch64`; pure register splat intrinsic.
    let v_nd = unsafe { vdupq_n_f32(finite_nodata.unwrap_or(0.0)) };

    // SAFETY: NEON is mandatory on `aarch64`; pure register splat intrinsics.
    let mut v_min = unsafe { [vdupq_n_f32(f32::INFINITY); 3] };
    // SAFETY: NEON is mandatory on `aarch64`; pure register splat intrinsics.
    let mut v_max = unsafe { [vdupq_n_f32(f32::NEG_INFINITY); 3] };
    // SAFETY: NEON is mandatory on `aarch64`; pure register splat intrinsics.
    let mut v_av = unsafe { [vdupq_n_u32(0); 3] };
    // SAFETY: NEON is mandatory on `aarch64`; pure register splat intrinsics.
    let mut v_an = unsafe { [vdupq_n_u32(0); 3] };

    while x + 16 <= w {
        let byte_off = x * 3;
        // SAFETY: `x + 16 <= w` guarantees `byte_off + 48 <= w * 3 <= p*.len()` for each plane
        // and 16 writable `f32`s at `dst{0,1,2}.as_mut_ptr().add(x)`.
        unsafe {
            // 4 hardware 3-way deinterleaving loads (48 bytes each)
            let d3 = vld3q_u8(p3.as_ptr().add(byte_off));
            let d2 = vld3q_u8(p2.as_ptr().add(byte_off));
            let d1 = vld3q_u8(p1.as_ptr().add(byte_off));
            let d0 = vld3q_u8(p0.as_ptr().add(byte_off));

            let nd_cfg = NeonNodataCfg {
                has_finite_nd,
                v_nd,
                v_nan,
            };
            transpose_and_store_16_f32_neon(
                [d3.0, d2.0, d1.0, d0.0],
                dst0.as_mut_ptr().add(x),
                nd_cfg,
                NeonStatsAcc {
                    v_min: &mut v_min[0],
                    v_max: &mut v_max[0],
                    v_any_valid: &mut v_av[0],
                    v_any_nodata: &mut v_an[0],
                },
            );
            transpose_and_store_16_f32_neon(
                [d3.1, d2.1, d1.1, d0.1],
                dst1.as_mut_ptr().add(x),
                nd_cfg,
                NeonStatsAcc {
                    v_min: &mut v_min[1],
                    v_max: &mut v_max[1],
                    v_any_valid: &mut v_av[1],
                    v_any_nodata: &mut v_an[1],
                },
            );
            transpose_and_store_16_f32_neon(
                [d3.2, d2.2, d1.2, d0.2],
                dst2.as_mut_ptr().add(x),
                nd_cfg,
                NeonStatsAcc {
                    v_min: &mut v_min[2],
                    v_max: &mut v_max[2],
                    v_any_valid: &mut v_av[2],
                    v_any_nodata: &mut v_an[2],
                },
            );
        }
        x += 16;
    }

    // SAFETY: NEON is mandatory on `aarch64`; pure horizontal reduction intrinsics.
    unsafe {
        for b in 0..3 {
            if vmaxvq_u32(v_av[b]) != 0 {
                any_valid[b] = true;
                let mn = vminnmvq_f32(v_min[b]);
                let mx = vmaxnmvq_f32(v_max[b]);
                if mn < min_val[b] {
                    min_val[b] = mn;
                }
                if mx > max_val[b] {
                    max_val[b] = mx;
                }
            }
            if vmaxvq_u32(v_an[b]) != 0 {
                any_nodata[b] = true;
            }
        }
    }

    while x < w {
        let base = x * 3;
        for (b, dst) in [(0, &mut *dst0), (1, &mut *dst1), (2, &mut *dst2)] {
            let idx = base + b;
            let raw = f32::from_le_bytes([p3[idx], p2[idx], p1[idx], p0[idx]]);
            let (v, is_nd) = check_val(raw, finite_nodata);
            dst[x] = v;
            if is_nd {
                any_nodata[b] = true;
            } else {
                any_valid[b] = true;
                if v < min_val[b] {
                    min_val[b] = v;
                }
                if v > max_val[b] {
                    max_val[b] = v;
                }
            }
        }
        x += 1;
    }
}

// ============================================================================
// x86_64 AVX2 Unshuffle Kernels
// ============================================================================

/// Hardware-accelerated 1-band Predictor-3 byte-unshuffle on x86_64 AVX2.
///
/// # Safety
/// Caller must verify `is_x86_feature_detected!("avx2")` and ensure `p0..p3` each have `>= dst.len()` bytes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn unshuffle_row_stride1_avx2(
    planes: [&[u8]; 4],
    dst: &mut [f32],
    finite_nodata: Option<f32>,
    stats: BandF32Stats<'_>,
) {
    let [p0, p1, p2, p3] = planes;
    let BandF32Stats {
        any_valid,
        any_nodata,
        min_val,
        max_val,
    } = stats;
    use std::arch::x86_64::*;
    let n = dst.len();
    let mut i = 0usize;

    let mut v_min = _mm256_set1_ps(f32::INFINITY);
    let mut v_max = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut v_any_valid = _mm256_setzero_ps();
    let mut v_any_nodata = _mm256_setzero_ps();
    let v_nan = _mm256_set1_ps(f32::NAN);
    let has_finite_nd = finite_nodata.is_some();
    let v_nd = _mm256_set1_ps(finite_nodata.unwrap_or(0.0));

    while i + 32 <= n {
        // SAFETY: `i + 32 <= n` and caller guarantees `p0..p3` each have `>= n` bytes,
        // so 32 readable bytes exist at `p*.as_ptr().add(i)` with unaligned loads.
        let (b0, b1, b2, b3) = unsafe {
            (
                _mm256_loadu_si256(p3.as_ptr().add(i) as *const __m256i),
                _mm256_loadu_si256(p2.as_ptr().add(i) as *const __m256i),
                _mm256_loadu_si256(p1.as_ptr().add(i) as *const __m256i),
                _mm256_loadu_si256(p0.as_ptr().add(i) as *const __m256i),
            )
        };

        // Permute lanes to keep linear order after in-lane AVX2 unpacks
        let lo01 = _mm256_unpacklo_epi8(b0, b1);
        let hi01 = _mm256_unpackhi_epi8(b0, b1);
        let lo23 = _mm256_unpacklo_epi8(b2, b3);
        let hi23 = _mm256_unpackhi_epi8(b2, b3);

        let t0 = _mm256_unpacklo_epi16(lo01, lo23); // lanes: [0..3 | 16..19]
        let t1 = _mm256_unpackhi_epi16(lo01, lo23); // lanes: [4..7 | 20..23]
        let t2 = _mm256_unpacklo_epi16(hi01, hi23); // lanes: [8..11 | 24..27]
        let t3 = _mm256_unpackhi_epi16(hi01, hi23); // lanes: [12..15 | 28..31]

        let mut f0 = _mm256_castsi256_ps(_mm256_permute2x128_si256::<0x20>(t0, t1)); // [0..7]
        let mut f1 = _mm256_castsi256_ps(_mm256_permute2x128_si256::<0x20>(t2, t3)); // [8..15]
        let mut f2 = _mm256_castsi256_ps(_mm256_permute2x128_si256::<0x31>(t0, t1)); // [16..23]
        let mut f3 = _mm256_castsi256_ps(_mm256_permute2x128_si256::<0x31>(t2, t3)); // [24..31]

        macro_rules! proc_avx {
            ($fv:expr) => {{
                let not_nan = _mm256_cmp_ps::<_CMP_ORD_Q>($fv, $fv);
                let valid = if has_finite_nd {
                    _mm256_andnot_ps(_mm256_cmp_ps::<_CMP_EQ_OQ>($fv, v_nd), not_nan)
                } else {
                    not_nan
                };
                v_any_valid = _mm256_or_ps(v_any_valid, valid);
                v_any_nodata = _mm256_or_ps(
                    v_any_nodata,
                    _mm256_andnot_ps(valid, _mm256_castsi256_ps(_mm256_set1_epi32(-1))),
                );
                if has_finite_nd {
                    $fv = _mm256_blendv_ps(v_nan, $fv, valid);
                }
                // Masked min/max preserving valid finite extrema
                let mn_cand = _mm256_blendv_ps(v_min, $fv, valid);
                let mx_cand = _mm256_blendv_ps(v_max, $fv, valid);
                v_min = _mm256_min_ps(v_min, mn_cand);
                v_max = _mm256_max_ps(v_max, mx_cand);
            }};
        }

        proc_avx!(f0);
        proc_avx!(f1);
        proc_avx!(f2);
        proc_avx!(f3);

        // SAFETY: `i + 32 <= dst.len()` guarantees 32 writable `f32`s at `dst.as_mut_ptr().add(i)`
        // with unaligned stores.
        unsafe {
            _mm256_storeu_ps(dst.as_mut_ptr().add(i), f0);
            _mm256_storeu_ps(dst.as_mut_ptr().add(i + 8), f1);
            _mm256_storeu_ps(dst.as_mut_ptr().add(i + 16), f2);
            _mm256_storeu_ps(dst.as_mut_ptr().add(i + 24), f3);
        }
        i += 32;
    }

    if _mm256_movemask_ps(v_any_valid) != 0 {
        *any_valid = true;
        let mut mn_arr = [0.0f32; 8];
        let mut mx_arr = [0.0f32; 8];
        // SAFETY: `mn_arr` and `mx_arr` are 8-element `f32` stack arrays (32 bytes each).
        unsafe {
            _mm256_storeu_ps(mn_arr.as_mut_ptr(), v_min);
            _mm256_storeu_ps(mx_arr.as_mut_ptr(), v_max);
        }
        for k in 0..8 {
            if mn_arr[k] < *min_val {
                *min_val = mn_arr[k];
            }
            if mx_arr[k] > *max_val {
                *max_val = mx_arr[k];
            }
        }
    }
    if _mm256_movemask_ps(v_any_nodata) != 0 {
        *any_nodata = true;
    }

    while i < n {
        let raw = f32::from_le_bytes([p3[i], p2[i], p1[i], p0[i]]);
        let (v, is_nd) = check_val(raw, finite_nodata);
        dst[i] = v;
        if is_nd {
            *any_nodata = true;
        } else {
            *any_valid = true;
            if v < *min_val {
                *min_val = v;
            }
            if v > *max_val {
                *max_val = v;
            }
        }
        i += 1;
    }
}

/// Hardware-accelerated 3-band chunky Predictor-3 unshuffle + planar deinterleave on x86_64 AVX2
/// using `pshufb` 3-way deinterleave (16 RGB pixels / 48 floats / 192 bytes per iteration).
///
/// # Safety
/// Caller must verify `is_x86_feature_detected!("avx2")` and ensure `p0..p3` have `>= w * 3` bytes
/// and `dst0..dst2` each have `>= w` elements (where `w = dst0.len()`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn unshuffle_row_stride3_avx2(
    planes: [&[u8]; 4],
    dst: [&mut [f32]; 3],
    finite_nodata: Option<f32>,
    stats: &mut Rgb3F32Stats<'_>,
) {
    let [p0, p1, p2, p3] = planes;
    let [dst0, dst1, dst2] = dst;
    let Rgb3F32Stats {
        any_valid,
        any_nodata,
        min_val,
        max_val,
    } = stats;
    use std::arch::x86_64::*;
    let w = dst0.len();
    let mut x = 0usize;

    let v_nan = _mm256_set1_ps(f32::NAN);
    let has_finite_nd = finite_nodata.is_some();
    let v_nd = _mm256_set1_ps(finite_nodata.unwrap_or(0.0));
    let all_ones = _mm256_castsi256_ps(_mm256_set1_epi32(-1));

    let mut v_min = [_mm256_set1_ps(f32::INFINITY); 3];
    let mut v_max = [_mm256_set1_ps(f32::NEG_INFINITY); 3];
    let mut v_av = [_mm256_setzero_ps(); 3];
    let mut v_an = [_mm256_setzero_ps(); 3];

    // 3-way deinterleave masks for 48 bytes (a=0..15, b=16..31, c=32..47) -> 16 bytes per band
    let r_a = _mm_setr_epi8(0, 3, 6, 9, 12, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    let r_b = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, 2, 5, 8, 11, 14, -1, -1, -1, -1, -1);
    let r_c = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 1, 4, 7, 10, 13);

    let g_a = _mm_setr_epi8(1, 4, 7, 10, 13, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    let g_b = _mm_setr_epi8(-1, -1, -1, -1, -1, 0, 3, 6, 9, 12, 15, -1, -1, -1, -1, -1);
    let g_c = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 2, 5, 8, 11, 14);

    let b_a = _mm_setr_epi8(2, 5, 8, 11, 14, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    let b_b = _mm_setr_epi8(-1, -1, -1, -1, -1, 1, 4, 7, 10, 13, -1, -1, -1, -1, -1, -1);
    let b_c = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 3, 6, 9, 12, 15);

    macro_rules! deinterleave_plane {
        ($ptr:expr) => {{
            let p = $ptr;
            // SAFETY: `x + 16 <= w` guarantees `byte_off + 48 <= w * 3 <= p*.len()`, so 48 readable bytes exist at `p`.
            let (a, b, c) = unsafe {
                (
                    _mm_loadu_si128(p as *const __m128i),
                    _mm_loadu_si128(p.add(16) as *const __m128i),
                    _mm_loadu_si128(p.add(32) as *const __m128i),
                )
            };
            let c0 = _mm_or_si128(
                _mm_or_si128(_mm_shuffle_epi8(a, r_a), _mm_shuffle_epi8(b, r_b)),
                _mm_shuffle_epi8(c, r_c),
            );
            let c1 = _mm_or_si128(
                _mm_or_si128(_mm_shuffle_epi8(a, g_a), _mm_shuffle_epi8(b, g_b)),
                _mm_shuffle_epi8(c, g_c),
            );
            let c2 = _mm_or_si128(
                _mm_or_si128(_mm_shuffle_epi8(a, b_a), _mm_shuffle_epi8(b, b_b)),
                _mm_shuffle_epi8(c, b_c),
            );
            (c0, c1, c2)
        }};
    }

    macro_rules! transpose_store_16 {
        ($b0:expr, $b1:expr, $b2:expr, $b3:expr, $dst:expr, $bi:expr) => {{
            let lo01 = _mm_unpacklo_epi8($b0, $b1);
            let hi01 = _mm_unpackhi_epi8($b0, $b1);
            let lo23 = _mm_unpacklo_epi8($b2, $b3);
            let hi23 = _mm_unpackhi_epi8($b2, $b3);

            let f0 = _mm_castsi128_ps(_mm_unpacklo_epi16(lo01, lo23));
            let f1 = _mm_castsi128_ps(_mm_unpackhi_epi16(lo01, lo23));
            let f2 = _mm_castsi128_ps(_mm_unpacklo_epi16(hi01, hi23));
            let f3 = _mm_castsi128_ps(_mm_unpackhi_epi16(hi01, hi23));

            let mut v0 = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(f0), f1);
            let mut v1 = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(f2), f3);

            for fv in [&mut v0, &mut v1] {
                let not_nan = _mm256_cmp_ps::<_CMP_ORD_Q>(*fv, *fv);
                let valid = if has_finite_nd {
                    _mm256_andnot_ps(_mm256_cmp_ps::<_CMP_EQ_OQ>(*fv, v_nd), not_nan)
                } else {
                    not_nan
                };
                v_av[$bi] = _mm256_or_ps(v_av[$bi], valid);
                v_an[$bi] = _mm256_or_ps(v_an[$bi], _mm256_andnot_ps(valid, all_ones));
                if has_finite_nd {
                    *fv = _mm256_blendv_ps(v_nan, *fv, valid);
                }
                v_min[$bi] = _mm256_min_ps(v_min[$bi], _mm256_blendv_ps(v_min[$bi], *fv, valid));
                v_max[$bi] = _mm256_max_ps(v_max[$bi], _mm256_blendv_ps(v_max[$bi], *fv, valid));
            }
            let dst_p = $dst;
            // SAFETY: `x + 16 <= w` guarantees 16 writable `f32` elements at `dst_p` with unaligned stores.
            unsafe {
                _mm256_storeu_ps(dst_p, v0);
                _mm256_storeu_ps(dst_p.add(8), v1);
            }
        }};
    }

    while x + 16 <= w {
        let byte_off = x * 3;
        // SAFETY: `byte_off + 48 <= w * 3 <= p3.len()`.
        let d3 = deinterleave_plane!(unsafe { p3.as_ptr().add(byte_off) });
        // SAFETY: `byte_off + 48 <= w * 3 <= p2.len()`.
        let d2 = deinterleave_plane!(unsafe { p2.as_ptr().add(byte_off) });
        // SAFETY: `byte_off + 48 <= w * 3 <= p1.len()`.
        let d1 = deinterleave_plane!(unsafe { p1.as_ptr().add(byte_off) });
        // SAFETY: `byte_off + 48 <= w * 3 <= p0.len()`.
        let d0 = deinterleave_plane!(unsafe { p0.as_ptr().add(byte_off) });

        // SAFETY: `x + 16 <= w == dst0.len()`.
        let dst0_p = unsafe { dst0.as_mut_ptr().add(x) };
        // SAFETY: `x + 16 <= w <= dst1.len()`.
        let dst1_p = unsafe { dst1.as_mut_ptr().add(x) };
        // SAFETY: `x + 16 <= w <= dst2.len()`.
        let dst2_p = unsafe { dst2.as_mut_ptr().add(x) };
        transpose_store_16!(d3.0, d2.0, d1.0, d0.0, dst0_p, 0);
        transpose_store_16!(d3.1, d2.1, d1.1, d0.1, dst1_p, 1);
        transpose_store_16!(d3.2, d2.2, d1.2, d0.2, dst2_p, 2);
        x += 16;
    }

    for b in 0..3 {
        if _mm256_movemask_ps(v_av[b]) != 0 {
            any_valid[b] = true;
            let mut mn_arr = [0.0f32; 8];
            let mut mx_arr = [0.0f32; 8];
            // SAFETY: `mn_arr` and `mx_arr` are 8-element `f32` stack arrays (32 bytes each).
            unsafe {
                _mm256_storeu_ps(mn_arr.as_mut_ptr(), v_min[b]);
                _mm256_storeu_ps(mx_arr.as_mut_ptr(), v_max[b]);
            }
            for k in 0..8 {
                if mn_arr[k] < min_val[b] {
                    min_val[b] = mn_arr[k];
                }
                if mx_arr[k] > max_val[b] {
                    max_val[b] = mx_arr[k];
                }
            }
        }
        if _mm256_movemask_ps(v_an[b]) != 0 {
            any_nodata[b] = true;
        }
    }

    while x < w {
        let base = x * 3;
        for (b, dst) in [(0, &mut *dst0), (1, &mut *dst1), (2, &mut *dst2)] {
            let idx = base + b;
            let raw = f32::from_le_bytes([p3[idx], p2[idx], p1[idx], p0[idx]]);
            let (v, is_nd) = check_val(raw, finite_nodata);
            dst[x] = v;
            if is_nd {
                any_nodata[b] = true;
            } else {
                any_valid[b] = true;
                if v < min_val[b] {
                    min_val[b] = v;
                }
                if v > max_val[b] {
                    max_val[b] = v;
                }
            }
        }
        x += 1;
    }
}

// ============================================================================
// Public Predictor 3 & Floating-Point Reconstructors
// ============================================================================

/// Reconstruct Predictor 3 (TIFF Technical Note 3 floating-point horizontal differencing + byte shuffle)
/// into `bands_in_tile` contiguous planar `DecodedBand`s.
pub fn reconstruct_predictor3(
    raw: &mut [u8],
    tile_w: u32,
    tile_h: u32,
    bands_in_tile: usize,
    nodata: Option<f32>,
) -> Result<Vec<DecodedBand>, CodecError> {
    let (pixels, samples_per_row, row_bytes) =
        validate_tile_buf(raw.len(), tile_w, tile_h, bands_in_tile, 4)?;
    let finite_nodata = nodata.filter(|v| !v.is_nan());
    let w = tile_w as usize;
    let h = tile_h as usize;

    if bands_in_tile == 1 {
        let mut slab = AlignedF32Slab::new_uninit(pixels);
        let mut any_valid = false;
        let mut any_nodata = false;
        let mut min_val = f32::INFINITY;
        let mut max_val = f32::NEG_INFINITY;

        #[cfg(target_arch = "x86_64")]
        let has_avx2 = std::is_x86_feature_detected!("avx2");

        for y in 0..h {
            let row = &mut raw[y * row_bytes..(y + 1) * row_bytes];
            #[cfg(target_arch = "aarch64")]
            // SAFETY: NEON is mandatory on `aarch64`; `prefix_sum_stride1_neon` bounds all accesses to `row.len()`.
            unsafe {
                prefix_sum_stride1_neon(row);
            }
            #[cfg(target_arch = "x86_64")]
            {
                if has_avx2 {
                    // SAFETY: AVX2 availability verified above; `prefix_sum_stride1_avx2` bounds all accesses to `row.len()`.
                    unsafe { prefix_sum_stride1_avx2(row) };
                } else {
                    prefix_sum_scalar(row, 1);
                }
            }
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            // SAFETY: `simd128` enabled; `prefix_sum_stride1_wasm` bounds all accesses to `row.len()`.
            unsafe {
                prefix_sum_stride1_wasm(row);
            }
            #[cfg(not(any(
                target_arch = "aarch64",
                target_arch = "x86_64",
                all(target_arch = "wasm32", target_feature = "simd128")
            )))]
            prefix_sum_scalar(row, 1);

            let p0 = &row[0..w];
            let p1 = &row[w..2 * w];
            let p2 = &row[2 * w..3 * w];
            let p3 = &row[3 * w..4 * w];
            let dst_row = &mut slab[y * w..(y + 1) * w];

            #[cfg(target_arch = "aarch64")]
            // SAFETY: NEON is mandatory on `aarch64`; `p0..p3` and `dst_row` all have length `w`.
            unsafe {
                unshuffle_row_stride1_neon(
                    [p0, p1, p2, p3],
                    dst_row,
                    finite_nodata,
                    BandF32Stats {
                        any_valid: &mut any_valid,
                        any_nodata: &mut any_nodata,
                        min_val: &mut min_val,
                        max_val: &mut max_val,
                    },
                );
            }
            #[cfg(target_arch = "x86_64")]
            {
                if has_avx2 {
                    // SAFETY: AVX2 availability verified above; `p0..p3` and `dst_row` all have length `w`.
                    unsafe {
                        unshuffle_row_stride1_avx2(
                            [p0, p1, p2, p3],
                            dst_row,
                            finite_nodata,
                            BandF32Stats {
                                any_valid: &mut any_valid,
                                any_nodata: &mut any_nodata,
                                min_val: &mut min_val,
                                max_val: &mut max_val,
                            },
                        );
                    }
                } else {
                    for x in 0..w {
                        let v_raw = f32::from_le_bytes([p3[x], p2[x], p1[x], p0[x]]);
                        let (v, is_nd) = check_val(v_raw, finite_nodata);
                        dst_row[x] = v;
                        if is_nd {
                            any_nodata = true;
                        } else {
                            any_valid = true;
                            if v < min_val {
                                min_val = v;
                            }
                            if v > max_val {
                                max_val = v;
                            }
                        }
                    }
                }
            }
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            // SAFETY: `simd128` enabled; `p0..p3` and `dst_row` all have length `w`.
            unsafe {
                unshuffle_row_stride1_wasm(
                    [p0, p1, p2, p3],
                    dst_row,
                    finite_nodata,
                    BandF32Stats {
                        any_valid: &mut any_valid,
                        any_nodata: &mut any_nodata,
                        min_val: &mut min_val,
                        max_val: &mut max_val,
                    },
                );
            }
            #[cfg(not(any(
                target_arch = "aarch64",
                target_arch = "x86_64",
                all(target_arch = "wasm32", target_feature = "simd128")
            )))]
            {
                for x in 0..w {
                    let v_raw = f32::from_le_bytes([p3[x], p2[x], p1[x], p0[x]]);
                    let (v, is_nd) = check_val(v_raw, finite_nodata);
                    dst_row[x] = v;
                    if is_nd {
                        any_nodata = true;
                    } else {
                        any_valid = true;
                        if v < min_val {
                            min_val = v;
                        }
                        if v > max_val {
                            max_val = v;
                        }
                    }
                }
            }
        }

        Ok(vec![DecodedBand {
            data: BandData::F32(slab),
            width: tile_w,
            height: tile_h,
            stats: finalize_stats(any_valid, any_nodata, min_val, max_val),
        }])
    } else if bands_in_tile == 3 {
        // Dedicated 3-band chunky satellite RGB fast path!
        let mut s0 = AlignedF32Slab::new_uninit(pixels);
        let mut s1 = AlignedF32Slab::new_uninit(pixels);
        let mut s2 = AlignedF32Slab::new_uninit(pixels);
        let mut any_valid = [false; 3];
        let mut any_nodata = [false; 3];
        let mut min_val = [f32::INFINITY; 3];
        let mut max_val = [f32::NEG_INFINITY; 3];

        #[cfg(target_arch = "x86_64")]
        let has_avx2 = std::is_x86_feature_detected!("avx2");

        for y in 0..h {
            let row = &mut raw[y * row_bytes..(y + 1) * row_bytes];
            #[cfg(target_arch = "aarch64")]
            // SAFETY: NEON is mandatory on `aarch64`; `prefix_sum_stride3_neon` bounds all accesses to `row.len()`.
            unsafe {
                prefix_sum_stride3_neon(row);
            }
            #[cfg(target_arch = "x86_64")]
            {
                if has_avx2 {
                    // SAFETY: AVX2 availability verified above; `prefix_sum_stride3_avx2` bounds all accesses to `row.len()`.
                    unsafe { prefix_sum_stride3_avx2(row) };
                } else {
                    prefix_sum_scalar(row, 3);
                }
            }
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            // SAFETY: `simd128` enabled; `prefix_sum_stride3_wasm` bounds all accesses to `row.len()`.
            unsafe {
                prefix_sum_stride3_wasm(row);
            }
            #[cfg(not(any(
                target_arch = "aarch64",
                target_arch = "x86_64",
                all(target_arch = "wasm32", target_feature = "simd128")
            )))]
            prefix_sum_scalar(row, 3);

            let p0 = &row[0..samples_per_row];
            let p1 = &row[samples_per_row..2 * samples_per_row];
            let p2 = &row[2 * samples_per_row..3 * samples_per_row];
            let p3 = &row[3 * samples_per_row..4 * samples_per_row];
            let row_off = y * w;

            #[cfg(target_arch = "aarch64")]
            // SAFETY: NEON is mandatory on `aarch64`; `p0..p3` each have `samples_per_row == w * 3` bytes
            // and each destination row slice has length `w`.
            unsafe {
                let mut stats = Rgb3F32Stats {
                    any_valid: &mut any_valid,
                    any_nodata: &mut any_nodata,
                    min_val: &mut min_val,
                    max_val: &mut max_val,
                };
                unshuffle_row_stride3_neon(
                    [p0, p1, p2, p3],
                    [
                        &mut s0[row_off..row_off + w],
                        &mut s1[row_off..row_off + w],
                        &mut s2[row_off..row_off + w],
                    ],
                    finite_nodata,
                    &mut stats,
                );
            }
            #[cfg(target_arch = "x86_64")]
            {
                if has_avx2 {
                    // SAFETY: AVX2 availability verified above; `p0..p3` each have `samples_per_row == w * 3` bytes
                    // and each destination row slice has length `w`.
                    unsafe {
                        let mut stats = Rgb3F32Stats {
                            any_valid: &mut any_valid,
                            any_nodata: &mut any_nodata,
                            min_val: &mut min_val,
                            max_val: &mut max_val,
                        };
                        unshuffle_row_stride3_avx2(
                            [p0, p1, p2, p3],
                            [
                                &mut s0[row_off..row_off + w],
                                &mut s1[row_off..row_off + w],
                                &mut s2[row_off..row_off + w],
                            ],
                            finite_nodata,
                            &mut stats,
                        );
                    }
                } else {
                    for x in 0..w {
                        let base = x * 3;
                        for (b, slab) in [(0, &mut s0), (1, &mut s1), (2, &mut s2)] {
                            let idx = base + b;
                            let v_raw = f32::from_le_bytes([p3[idx], p2[idx], p1[idx], p0[idx]]);
                            let (v, is_nd) = check_val(v_raw, finite_nodata);
                            slab[row_off + x] = v;
                            if is_nd {
                                any_nodata[b] = true;
                            } else {
                                any_valid[b] = true;
                                if v < min_val[b] {
                                    min_val[b] = v;
                                }
                                if v > max_val[b] {
                                    max_val[b] = v;
                                }
                            }
                        }
                    }
                }
            }
            #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
            {
                for x in 0..w {
                    let base = x * 3;
                    for (b, slab) in [(0, &mut s0), (1, &mut s1), (2, &mut s2)] {
                        let idx = base + b;
                        let v_raw = f32::from_le_bytes([p3[idx], p2[idx], p1[idx], p0[idx]]);
                        let (v, is_nd) = check_val(v_raw, finite_nodata);
                        slab[row_off + x] = v;
                        if is_nd {
                            any_nodata[b] = true;
                        } else {
                            any_valid[b] = true;
                            if v < min_val[b] {
                                min_val[b] = v;
                            }
                            if v > max_val[b] {
                                max_val[b] = v;
                            }
                        }
                    }
                }
            }
        }

        Ok(vec![
            DecodedBand {
                data: BandData::F32(s0),
                width: tile_w,
                height: tile_h,
                stats: finalize_stats(any_valid[0], any_nodata[0], min_val[0], max_val[0]),
            },
            DecodedBand {
                data: BandData::F32(s1),
                width: tile_w,
                height: tile_h,
                stats: finalize_stats(any_valid[1], any_nodata[1], min_val[1], max_val[1]),
            },
            DecodedBand {
                data: BandData::F32(s2),
                width: tile_w,
                height: tile_h,
                stats: finalize_stats(any_valid[2], any_nodata[2], min_val[2], max_val[2]),
            },
        ])
    } else {
        let mut slabs: Vec<AlignedF32Slab> = (0..bands_in_tile)
            .map(|_| AlignedF32Slab::new_uninit(pixels))
            .collect();
        let mut any_valid = vec![false; bands_in_tile];
        let mut any_nodata = vec![false; bands_in_tile];
        let mut min_val = vec![f32::INFINITY; bands_in_tile];
        let mut max_val = vec![f32::NEG_INFINITY; bands_in_tile];

        for y in 0..h {
            let row = &mut raw[y * row_bytes..(y + 1) * row_bytes];
            prefix_sum_scalar(row, bands_in_tile);

            let p0 = &row[0..samples_per_row];
            let p1 = &row[samples_per_row..2 * samples_per_row];
            let p2 = &row[2 * samples_per_row..3 * samples_per_row];
            let p3 = &row[3 * samples_per_row..4 * samples_per_row];
            let row_off = y * w;

            for x in 0..w {
                let base = x * bands_in_tile;
                for b in 0..bands_in_tile {
                    let idx = base + b;
                    let v_raw = f32::from_le_bytes([p3[idx], p2[idx], p1[idx], p0[idx]]);
                    let (v, is_nd) = check_val(v_raw, finite_nodata);
                    slabs[b][row_off + x] = v;
                    if is_nd {
                        any_nodata[b] = true;
                    } else {
                        any_valid[b] = true;
                        if v < min_val[b] {
                            min_val[b] = v;
                        }
                        if v > max_val[b] {
                            max_val[b] = v;
                        }
                    }
                }
            }
        }

        Ok(slabs
            .into_iter()
            .enumerate()
            .map(|(b, data)| DecodedBand {
                data: BandData::F32(data),
                width: tile_w,
                height: tile_h,
                stats: finalize_stats(any_valid[b], any_nodata[b], min_val[b], max_val[b]),
            })
            .collect())
    }
}

/// Reconstruct IEEE 754 `float16` (Predictor 1, Predictor 2, or 2-plane Predictor 3) -> `BandData::F32`.
pub fn reconstruct_f16(
    raw: &mut [u8],
    tile_w: u32,
    tile_h: u32,
    bands_in_tile: usize,
    byte_order: ByteOrder,
    predictor: crate::Predictor,
    nodata: Option<f32>,
) -> Result<Vec<DecodedBand>, CodecError> {
    let is_floating_point = match predictor {
        crate::Predictor::None => {
            return reconstruct_f16_uncompressed(
                raw,
                tile_w,
                tile_h,
                bands_in_tile,
                byte_order,
                nodata,
            );
        }
        crate::Predictor::FloatingPoint => true,
        crate::Predictor::HorizontalInt => false,
    };

    let (pixels, samples_per_row, row_bytes) =
        validate_tile_buf(raw.len(), tile_w, tile_h, bands_in_tile, 2)?;
    let finite_nodata = nodata.filter(|v| !v.is_nan()).map(quantize_f16_nodata);
    let w = tile_w as usize;
    let h = tile_h as usize;
    let mut slabs: Vec<AlignedF32Slab> = (0..bands_in_tile)
        .map(|_| AlignedF32Slab::new_uninit(pixels))
        .collect();
    let mut any_valid = vec![false; bands_in_tile];
    let mut any_nodata = vec![false; bands_in_tile];
    let mut min_val = vec![f32::INFINITY; bands_in_tile];
    let mut max_val = vec![f32::NEG_INFINITY; bands_in_tile];

    if is_floating_point {
        for y in 0..h {
            let row = &mut raw[y * row_bytes..(y + 1) * row_bytes];
            prefix_sum_scalar(row, bands_in_tile);
            let row_off = y * w;
            for x in 0..w {
                let base = x * bands_in_tile;
                for b in 0..bands_in_tile {
                    let idx = base + b;
                    let bits = u16::from_be_bytes([row[idx], row[samples_per_row + idx]]);
                    let (v, is_nd) = check_val(f16_to_f32(bits), finite_nodata);
                    slabs[b].as_mut_slice()[row_off + x] = v;
                    if is_nd {
                        any_nodata[b] = true;
                    } else {
                        any_valid[b] = true;
                        if v < min_val[b] {
                            min_val[b] = v;
                        }
                        if v > max_val[b] {
                            max_val[b] = v;
                        }
                    }
                }
            }
        }
    } else {
        let mut acc = vec![0u16; bands_in_tile];
        for y in 0..h {
            acc.fill(0);
            let row_off = y * w;
            for x in 0..w {
                for b in 0..bands_in_tile {
                    let off = ((row_off + x) * bands_in_tile + b) * 2;
                    let bytes = [raw[off], raw[off + 1]];
                    let delta = match byte_order {
                        ByteOrder::Little => u16::from_le_bytes(bytes),
                        ByteOrder::Big => u16::from_be_bytes(bytes),
                    };
                    acc[b] = acc[b].wrapping_add(delta);
                    let (v, is_nd) = check_val(f16_to_f32(acc[b]), finite_nodata);
                    slabs[b].as_mut_slice()[row_off + x] = v;
                    if is_nd {
                        any_nodata[b] = true;
                    } else {
                        any_valid[b] = true;
                        if v < min_val[b] {
                            min_val[b] = v;
                        }
                        if v > max_val[b] {
                            max_val[b] = v;
                        }
                    }
                }
            }
        }
    }

    Ok(slabs
        .into_iter()
        .enumerate()
        .map(|(b, slab)| DecodedBand {
            data: BandData::F32(slab),
            width: tile_w,
            height: tile_h,
            stats: finalize_stats(any_valid[b], any_nodata[b], min_val[b], max_val[b]),
        })
        .collect())
}

/// Reconstruct `float64` (Predictor 1, Predictor 2, or 8-plane Predictor 3) -> exact `BandData::F64`.
pub fn reconstruct_f64(
    raw: &mut [u8],
    tile_w: u32,
    tile_h: u32,
    bands_in_tile: usize,
    byte_order: ByteOrder,
    predictor: crate::Predictor,
    nodata: Option<f64>,
) -> Result<Vec<DecodedBand>, CodecError> {
    let (pixels, samples_per_row, row_bytes) =
        validate_tile_buf(raw.len(), tile_w, tile_h, bands_in_tile, 8)?;
    let finite_nodata = nodata.filter(|v| !v.is_nan());
    let w = tile_w as usize;
    let h = tile_h as usize;
    let mut slabs: Vec<Vec<f64>> = (0..bands_in_tile)
        .map(|_| vec![0.0f64; pixels])
        .collect();
    let mut any_valid = vec![false; bands_in_tile];
    let mut any_nodata = vec![false; bands_in_tile];
    let mut min_val = vec![f64::INFINITY; bands_in_tile];
    let mut max_val = vec![f64::NEG_INFINITY; bands_in_tile];

    match predictor {
        crate::Predictor::FloatingPoint => {
            for y in 0..h {
                let row = &mut raw[y * row_bytes..(y + 1) * row_bytes];
                prefix_sum_scalar(row, bands_in_tile);
                let row_off = y * w;
                for x in 0..w {
                    let base = x * bands_in_tile;
                    for b in 0..bands_in_tile {
                        let idx = base + b;
                        let bytes = [
                            row[7 * samples_per_row + idx],
                            row[6 * samples_per_row + idx],
                            row[5 * samples_per_row + idx],
                            row[4 * samples_per_row + idx],
                            row[3 * samples_per_row + idx],
                            row[2 * samples_per_row + idx],
                            row[samples_per_row + idx],
                            row[idx],
                        ];
                        let vf = f64::from_le_bytes(bytes);
                        let (v, is_nd) = check_val_f64(vf, finite_nodata);
                        slabs[b][row_off + x] = v;
                        if is_nd {
                            any_nodata[b] = true;
                        } else {
                            any_valid[b] = true;
                            if v < min_val[b] {
                                min_val[b] = v;
                            }
                            if v > max_val[b] {
                                max_val[b] = v;
                            }
                        }
                    }
                }
            }
        }
        crate::Predictor::HorizontalInt => {
            let (chunks, _) = raw.as_chunks::<8>();
            let mut acc = vec![0u64; bands_in_tile];
            for y in 0..h {
                acc.fill(0);
                let row_off = y * w;
                for x in 0..w {
                    for b in 0..bands_in_tile {
                        let bytes = chunks[(row_off + x) * bands_in_tile + b];
                        let delta = match byte_order {
                            ByteOrder::Little => u64::from_le_bytes(bytes),
                            ByteOrder::Big => u64::from_be_bytes(bytes),
                        };
                        acc[b] = acc[b].wrapping_add(delta);
                        let vf = f64::from_bits(acc[b]);
                        let (v, is_nd) = check_val_f64(vf, finite_nodata);
                        slabs[b][row_off + x] = v;
                        if is_nd {
                            any_nodata[b] = true;
                        } else {
                            any_valid[b] = true;
                            if v < min_val[b] {
                                min_val[b] = v;
                            }
                            if v > max_val[b] {
                                max_val[b] = v;
                            }
                        }
                    }
                }
            }
        }
        crate::Predictor::None => {
            let (chunks, _) = raw.as_chunks::<8>();
            for i in 0..pixels {
                for b in 0..bands_in_tile {
                    let bytes = chunks[i * bands_in_tile + b];
                    let vf = match byte_order {
                        ByteOrder::Little => f64::from_le_bytes(bytes),
                        ByteOrder::Big => f64::from_be_bytes(bytes),
                    };
                    let (v, is_nd) = check_val_f64(vf, finite_nodata);
                    slabs[b][i] = v;
                    if is_nd {
                        any_nodata[b] = true;
                    } else {
                        any_valid[b] = true;
                        if v < min_val[b] {
                            min_val[b] = v;
                        }
                        if v > max_val[b] {
                            max_val[b] = v;
                        }
                    }
                }
            }
        }
    }

    Ok(slabs
        .into_iter()
        .enumerate()
        .map(|(b, data)| DecodedBand {
            data: BandData::F64(data.into_boxed_slice()),
            width: tile_w,
            height: tile_h,
            stats: finalize_stats(
                any_valid[b],
                any_nodata[b],
                clamp_f64_stat(min_val[b]),
                clamp_f64_stat(max_val[b]),
            ),
        })
        .collect())
}

/// Reconstruct complex floating-point tiles (`CFloat32` when `!is_f64`, `CFloat64` when `is_f64`)
/// across Predictor 1 (`None`), Predictor 2 (`HorizontalInt`), and Predictor 3 (`FloatingPoint`)
/// using component stride `2 * bands_in_tile`, deinterleaving `(re, im)` into paired planar slabs.
pub fn reconstruct_complex_float(
    raw: &[u8],
    raw_mut: Option<&mut [u8]>,
    tile: super::ReconstructTileSpec,
    is_f64: bool,
    predictor: crate::Predictor,
    nodata_f64: Option<f64>,
) -> Result<Vec<DecodedBand>, CodecError> {
    let super::ReconstructTileSpec {
        tile_w,
        tile_h,
        bands_in_tile,
        byte_order,
    } = tile;
    let bytes_per_complex = if is_f64 { 16 } else { 8 };
    let (buf_mut, active_len) = match predictor {
        crate::Predictor::FloatingPoint => {
            let b = raw_mut.ok_or_else(|| {
                CodecError::Unsupported(
                    "Predictor::FloatingPoint requires a mutable buffer".into(),
                )
            })?;
            let len = b.len();
            (Some(b), len)
        }
        crate::Predictor::HorizontalInt | crate::Predictor::None => {
            (None, raw.len())
        }
    };
    let (pixels, _, row_bytes) =
        validate_tile_buf(active_len, tile_w, tile_h, bands_in_tile, bytes_per_complex)?;
    let w = tile_w as usize;
    let h = tile_h as usize;
    let comp_stride = 2usize
        .checked_mul(bands_in_tile)
        .ok_or(CodecError::SizeMismatch {
            expected: usize::MAX,
            got: active_len,
        })?;
    let samples_per_row = w
        .checked_mul(comp_stride)
        .ok_or(CodecError::SizeMismatch {
            expected: usize::MAX,
            got: active_len,
        })?;

    if !is_f64 {
        let finite_nodata = nodata_f64.filter(|v| !v.is_nan()).map(|v| v as f32);
        let mut re_slabs: Vec<AlignedF32Slab> = (0..bands_in_tile)
            .map(|_| AlignedF32Slab::new_uninit(pixels))
            .collect();
        let mut im_slabs: Vec<AlignedF32Slab> = (0..bands_in_tile)
            .map(|_| AlignedF32Slab::new_uninit(pixels))
            .collect();
        let mut any_valid = vec![false; bands_in_tile];
        let mut any_nodata = vec![false; bands_in_tile];
        let mut min_val = vec![f32::INFINITY; bands_in_tile];
        let mut max_val = vec![f32::NEG_INFINITY; bands_in_tile];

        match predictor {
            crate::Predictor::FloatingPoint => {
                let Some(buf) = buf_mut else {
                    return Err(CodecError::Unsupported(
                        "Predictor::FloatingPoint requires a mutable buffer".into(),
                    ));
                };
                for y in 0..h {
                    let row = &mut buf[y * row_bytes..(y + 1) * row_bytes];
                    prefix_sum_scalar(row, comp_stride);
                    let p0 = &row[0..samples_per_row];
                    let p1 = &row[samples_per_row..2 * samples_per_row];
                    let p2 = &row[2 * samples_per_row..3 * samples_per_row];
                    let p3 = &row[3 * samples_per_row..4 * samples_per_row];
                    let row_off = y * w;
                    for x in 0..w {
                        for b in 0..bands_in_tile {
                            let idx_re = (x * bands_in_tile + b) * 2;
                            let idx_im = idx_re + 1;
                            let re_raw = f32::from_le_bytes([
                                p3[idx_re], p2[idx_re], p1[idx_re], p0[idx_re],
                            ]);
                            let im_raw = f32::from_le_bytes([
                                p3[idx_im], p2[idx_im], p1[idx_im], p0[idx_im],
                            ]);
                            let (re_v, im_v) = check_complex_f32(
                                re_raw,
                                im_raw,
                                finite_nodata,
                                &mut any_valid[b],
                                &mut any_nodata[b],
                                &mut min_val[b],
                                &mut max_val[b],
                            );
                            re_slabs[b][row_off + x] = re_v;
                            im_slabs[b][row_off + x] = im_v;
                        }
                    }
                }
            }
            crate::Predictor::HorizontalInt => {
                let (chunks, _) = raw.as_chunks::<4>();
                let mut acc = vec![0u32; comp_stride];
                for y in 0..h {
                    acc.fill(0);
                    let row_off = y * w;
                    for x in 0..w {
                        for b in 0..bands_in_tile {
                            let c_re = b * 2;
                            let c_im = c_re + 1;
                            let idx_re = (row_off + x) * comp_stride + c_re;
                            let b_re = chunks[idx_re];
                            let b_im = chunks[idx_re + 1];
                            let d_re = match byte_order {
                                ByteOrder::Little => u32::from_le_bytes(b_re),
                                ByteOrder::Big => u32::from_be_bytes(b_re),
                            };
                            let d_im = match byte_order {
                                ByteOrder::Little => u32::from_le_bytes(b_im),
                                ByteOrder::Big => u32::from_be_bytes(b_im),
                            };
                            acc[c_re] = acc[c_re].wrapping_add(d_re);
                            acc[c_im] = acc[c_im].wrapping_add(d_im);
                            let (re_v, im_v) = check_complex_f32(
                                f32::from_bits(acc[c_re]),
                                f32::from_bits(acc[c_im]),
                                finite_nodata,
                                &mut any_valid[b],
                                &mut any_nodata[b],
                                &mut min_val[b],
                                &mut max_val[b],
                            );
                            re_slabs[b][row_off + x] = re_v;
                            im_slabs[b][row_off + x] = im_v;
                        }
                    }
                }
            }
            crate::Predictor::None => {
                let (chunks, _) = raw.as_chunks::<4>();
                for i in 0..pixels {
                    for b in 0..bands_in_tile {
                        let idx_re = (i * bands_in_tile + b) * 2;
                        let b_re = chunks[idx_re];
                        let b_im = chunks[idx_re + 1];
                        let re_raw = match byte_order {
                            ByteOrder::Little => f32::from_le_bytes(b_re),
                            ByteOrder::Big => f32::from_be_bytes(b_re),
                        };
                        let im_raw = match byte_order {
                            ByteOrder::Little => f32::from_le_bytes(b_im),
                            ByteOrder::Big => f32::from_be_bytes(b_im),
                        };
                        let (re_v, im_v) = check_complex_f32(
                            re_raw,
                            im_raw,
                            finite_nodata,
                            &mut any_valid[b],
                            &mut any_nodata[b],
                            &mut min_val[b],
                            &mut max_val[b],
                        );
                        re_slabs[b][i] = re_v;
                        im_slabs[b][i] = im_v;
                    }
                }
            }
        }

        return Ok(re_slabs
            .into_iter()
            .zip(im_slabs)
            .enumerate()
            .map(|(b, (re, im))| DecodedBand {
                data: BandData::ComplexF32 { re, im },
                width: tile_w,
                height: tile_h,
                stats: finalize_stats(any_valid[b], any_nodata[b], min_val[b], max_val[b]),
            })
            .collect());
    }

    // CFloat64 path (`BandData::ComplexF64`).
    let finite_nodata = nodata_f64.filter(|v| !v.is_nan());
    let mut re_slabs: Vec<Vec<f64>> = (0..bands_in_tile).map(|_| vec![0.0f64; pixels]).collect();
    let mut im_slabs: Vec<Vec<f64>> = (0..bands_in_tile).map(|_| vec![0.0f64; pixels]).collect();
    let mut any_valid = vec![false; bands_in_tile];
    let mut any_nodata = vec![false; bands_in_tile];
    let mut min_val = vec![f64::INFINITY; bands_in_tile];
    let mut max_val = vec![f64::NEG_INFINITY; bands_in_tile];

    match predictor {
        crate::Predictor::FloatingPoint => {
            let Some(buf) = buf_mut else {
                return Err(CodecError::Unsupported(
                    "Predictor::FloatingPoint requires a mutable buffer".into(),
                ));
            };
            for y in 0..h {
                let row = &mut buf[y * row_bytes..(y + 1) * row_bytes];
                prefix_sum_scalar(row, comp_stride);
                let row_off = y * w;
                for x in 0..w {
                    for b in 0..bands_in_tile {
                        let idx_re = (x * bands_in_tile + b) * 2;
                        let idx_im = idx_re + 1;
                        let re_raw = f64::from_le_bytes([
                            row[7 * samples_per_row + idx_re],
                            row[6 * samples_per_row + idx_re],
                            row[5 * samples_per_row + idx_re],
                            row[4 * samples_per_row + idx_re],
                            row[3 * samples_per_row + idx_re],
                            row[2 * samples_per_row + idx_re],
                            row[samples_per_row + idx_re],
                            row[idx_re],
                        ]);
                        let im_raw = f64::from_le_bytes([
                            row[7 * samples_per_row + idx_im],
                            row[6 * samples_per_row + idx_im],
                            row[5 * samples_per_row + idx_im],
                            row[4 * samples_per_row + idx_im],
                            row[3 * samples_per_row + idx_im],
                            row[2 * samples_per_row + idx_im],
                            row[samples_per_row + idx_im],
                            row[idx_im],
                        ]);
                        let (re_v, im_v) = check_complex_f64(
                            re_raw,
                            im_raw,
                            finite_nodata,
                            &mut any_valid[b],
                            &mut any_nodata[b],
                            &mut min_val[b],
                            &mut max_val[b],
                        );
                        re_slabs[b][row_off + x] = re_v;
                        im_slabs[b][row_off + x] = im_v;
                    }
                }
            }
        }
        crate::Predictor::HorizontalInt => {
            let (chunks, _) = raw.as_chunks::<8>();
            let mut acc = vec![0u64; comp_stride];
            for y in 0..h {
                acc.fill(0);
                let row_off = y * w;
                for x in 0..w {
                    for b in 0..bands_in_tile {
                        let c_re = b * 2;
                        let c_im = c_re + 1;
                        let idx_re = (row_off + x) * comp_stride + c_re;
                        let b_re = chunks[idx_re];
                        let b_im = chunks[idx_re + 1];
                        let d_re = match byte_order {
                            ByteOrder::Little => u64::from_le_bytes(b_re),
                            ByteOrder::Big => u64::from_be_bytes(b_re),
                        };
                        let d_im = match byte_order {
                            ByteOrder::Little => u64::from_le_bytes(b_im),
                            ByteOrder::Big => u64::from_be_bytes(b_im),
                        };
                        acc[c_re] = acc[c_re].wrapping_add(d_re);
                        acc[c_im] = acc[c_im].wrapping_add(d_im);
                        let (re_v, im_v) = check_complex_f64(
                            f64::from_bits(acc[c_re]),
                            f64::from_bits(acc[c_im]),
                            finite_nodata,
                            &mut any_valid[b],
                            &mut any_nodata[b],
                            &mut min_val[b],
                            &mut max_val[b],
                        );
                        re_slabs[b][row_off + x] = re_v;
                        im_slabs[b][row_off + x] = im_v;
                    }
                }
            }
        }
        crate::Predictor::None => {
            let (chunks, _) = raw.as_chunks::<8>();
            for i in 0..pixels {
                for b in 0..bands_in_tile {
                    let idx_re = (i * bands_in_tile + b) * 2;
                    let b_re = chunks[idx_re];
                    let b_im = chunks[idx_re + 1];
                    let re_raw = match byte_order {
                        ByteOrder::Little => f64::from_le_bytes(b_re),
                        ByteOrder::Big => f64::from_be_bytes(b_re),
                    };
                    let im_raw = match byte_order {
                        ByteOrder::Little => f64::from_le_bytes(b_im),
                        ByteOrder::Big => f64::from_be_bytes(b_im),
                    };
                    let (re_v, im_v) = check_complex_f64(
                        re_raw,
                        im_raw,
                        finite_nodata,
                        &mut any_valid[b],
                        &mut any_nodata[b],
                        &mut min_val[b],
                        &mut max_val[b],
                    );
                    re_slabs[b][i] = re_v;
                    im_slabs[b][i] = im_v;
                }
            }
        }
    }

    Ok(re_slabs
        .into_iter()
        .zip(im_slabs)
        .enumerate()
        .map(|(b, (re, im))| DecodedBand {
            data: BandData::ComplexF64 {
                re: re.into_boxed_slice(),
                im: im.into_boxed_slice(),
            },
            width: tile_w,
            height: tile_h,
            stats: finalize_stats(
                any_valid[b],
                any_nodata[b],
                clamp_f64_stat(min_val[b]),
                clamp_f64_stat(max_val[b]),
            ),
        })
        .collect())
}

// ============================================================================
// Forward Predictor 3 Encoders (NEON / AVX2 + Scalar)
// ============================================================================

#[inline(always)]
fn diff_bytes_from(src: &[u8], dst: &mut [u8], stride: usize) {
    let len = src.len();
    debug_assert_eq!(len, dst.len());
    let head = stride.min(len);
    dst[..head].copy_from_slice(&src[..head]);
    let mut i = head;
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        while i + 16 <= len {
            // SAFETY: NEON is mandatory on `aarch64`; `i >= stride` and `i + 16 <= len == dst.len()`
            // guarantee 16 readable bytes at `src.as_ptr().add(i)` and `src.as_ptr().add(i - stride)`
            // and 16 writable bytes at `dst.as_mut_ptr().add(i)`.
            unsafe {
                let a = vld1q_u8(src.as_ptr().add(i));
                let b = vld1q_u8(src.as_ptr().add(i - stride));
                vst1q_u8(dst.as_mut_ptr().add(i), vsubq_u8(a, b));
            }
            i += 16;
        }
    }
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 availability verified above; `*i >= stride` and `src.len() == dst.len()`.
        unsafe { diff_bytes_from_avx2_tail(src, dst, stride, &mut i) };
    }
    while i < len {
        dst[i] = src[i].wrapping_sub(src[i - stride]);
        i += 1;
    }
}

/// AVX2 32-byte horizontal byte differencing loop `dst[i] = src[i] - src[i - stride]`.
///
/// # Safety
/// Caller must verify `is_x86_feature_detected!("avx2")`, ensure `src.len() == dst.len()`,
/// and ensure `*i >= stride`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn diff_bytes_from_avx2_tail(src: &[u8], dst: &mut [u8], stride: usize, i: &mut usize) {
    use std::arch::x86_64::*;
    let len = src.len();
    while *i + 32 <= len {
        // SAFETY: `*i + 32 <= len` guarantees 32 readable bytes at `src.as_ptr().add(*i)`.
        let a = unsafe { _mm256_loadu_si256(src.as_ptr().add(*i) as *const __m256i) };
        // SAFETY: `*i >= stride` and `*i + 32 <= len` guarantee 32 readable bytes at `src.as_ptr().add(*i - stride)`.
        let b = unsafe { _mm256_loadu_si256(src.as_ptr().add(*i - stride) as *const __m256i) };
        // SAFETY: `*i + 32 <= len == dst.len()` guarantees 32 writable bytes at `dst.as_mut_ptr().add(*i)`.
        unsafe {
            _mm256_storeu_si256(
                dst.as_mut_ptr().add(*i) as *mut __m256i,
                _mm256_sub_epi8(a, b),
            );
        }
        *i += 32;
    }
}

/// AVX2/SSSE3 4-plane MSB-first byte shuffle for little-endian `f32` rows.
///
/// # Safety
/// Caller must verify `is_x86_feature_detected!("avx2")` and ensure `src.len() >= samples_per_row * 4`
/// and `shuffled.len() >= samples_per_row * 4`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn shuffle_f32_row_avx2(src: &[u8], shuffled: &mut [u8], samples_per_row: usize) {
    use std::arch::x86_64::*;
    // 4-lane byte transpose per 16 samples using 4x4 SSE unpacks.
    let mut i = 0usize;
    let p0 = shuffled.as_mut_ptr();
    // SAFETY: Caller guarantees `shuffled.len() >= samples_per_row * 4`, so `p1`, `p2`, `p3` stay within `shuffled`.
    let p1 = unsafe { p0.add(samples_per_row) };
    // SAFETY: Caller guarantees `shuffled.len() >= samples_per_row * 4`.
    let p2 = unsafe { p0.add(2 * samples_per_row) };
    // SAFETY: Caller guarantees `shuffled.len() >= samples_per_row * 4`.
    let p3 = unsafe { p0.add(3 * samples_per_row) };
    let sptr = src.as_ptr();
    while i + 16 <= samples_per_row {
        // Load 16 f32s = 64 bytes as 4x 16-byte vectors (each holding 4 f32s).
        // SAFETY: `i + 16 <= samples_per_row` and `src.len() >= samples_per_row * 4` guarantee 64 readable bytes at `sptr.add(i * 4)`.
        let r0 = unsafe { _mm_loadu_si128(sptr.add(i * 4) as *const __m128i) };
        // SAFETY: `i * 4 + 32 <= samples_per_row * 4 <= src.len()`.
        let r1 = unsafe { _mm_loadu_si128(sptr.add(i * 4 + 16) as *const __m128i) };
        // SAFETY: `i * 4 + 48 <= samples_per_row * 4 <= src.len()`.
        let r2 = unsafe { _mm_loadu_si128(sptr.add(i * 4 + 32) as *const __m128i) };
        // SAFETY: `i * 4 + 64 <= samples_per_row * 4 <= src.len()`.
        let r3 = unsafe { _mm_loadu_si128(sptr.add(i * 4 + 48) as *const __m128i) };

        let t0 = _mm_unpacklo_epi8(r0, r1); // s0b0,s4b0, s0b1,s4b1, ...
        let t1 = _mm_unpackhi_epi8(r0, r1);
        let t2 = _mm_unpacklo_epi8(r2, r3);
        let t3 = _mm_unpackhi_epi8(r2, r3);

        let shuf = _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
        let _ = (t0, t1, t2, t3);
        let a0 = _mm_shuffle_epi8(r0, shuf);
        let a1 = _mm_shuffle_epi8(r1, shuf);
        let a2 = _mm_shuffle_epi8(r2, shuf);
        let a3 = _mm_shuffle_epi8(r3, shuf);

        let lo01 = _mm_unpacklo_epi32(a0, a1); // [b0:0..7, b1:0..7]
        let lo23 = _mm_unpacklo_epi32(a2, a3); // [b0:8..15, b1:8..15]
        let hi01 = _mm_unpackhi_epi32(a0, a1); // [b2:0..7, b3:0..7]
        let hi23 = _mm_unpackhi_epi32(a2, a3); // [b2:8..15, b3:8..15]

        let lsb = _mm_unpacklo_epi64(lo01, lo23); // b0 (LSB)
        let b1 = _mm_unpackhi_epi64(lo01, lo23);
        let b2 = _mm_unpacklo_epi64(hi01, hi23);
        let msb = _mm_unpackhi_epi64(hi01, hi23); // b3 (MSB)

        // SAFETY: `i + 16 <= samples_per_row` guarantees 16 writable bytes at `p{0..3}.add(i)`.
        unsafe {
            _mm_storeu_si128(p0.add(i) as *mut __m128i, msb);
            _mm_storeu_si128(p1.add(i) as *mut __m128i, b2);
            _mm_storeu_si128(p2.add(i) as *mut __m128i, b1);
            _mm_storeu_si128(p3.add(i) as *mut __m128i, lsb);
        }
        i += 16;
    }
    while i < samples_per_row {
        shuffled[i] = src[i * 4 + 3];
        shuffled[samples_per_row + i] = src[i * 4 + 2];
        shuffled[2 * samples_per_row + i] = src[i * 4 + 1];
        shuffled[3 * samples_per_row + i] = src[i * 4];
        i += 1;
    }
}

fn encode_predictor3_le_impl<const B: usize>(
    buf: &mut [u8],
    tile_w: u32,
    tile_h: u32,
    bands_in_tile: usize,
) -> Result<(), CodecError> {
    if bands_in_tile < 1 {
        return Err(CodecError::Unsupported(
            "encode_predictor3: bands_in_tile must be >= 1".into(),
        ));
    }
    let (_, samples_per_row, row_bytes) =
        validate_tile_buf(buf.len(), tile_w, tile_h, bands_in_tile, B)?;
    if row_bytes == 0 || tile_h == 0 {
        return Ok(());
    }

    let mut stack_buf = [0u8; 16384];
    let mut heap_buf = if row_bytes > stack_buf.len() {
        vec![0u8; row_bytes]
    } else {
        Vec::new()
    };
    let shuffled = if row_bytes > stack_buf.len() {
        &mut heap_buf[..row_bytes]
    } else {
        &mut stack_buf[..row_bytes]
    };

    #[cfg(target_arch = "x86_64")]
    let has_avx2 = std::is_x86_feature_detected!("avx2");

    for y in 0..tile_h as usize {
        let row = &mut buf[y * row_bytes..(y + 1) * row_bytes];
        if B == 4 {
            #[cfg(target_arch = "aarch64")]
            {
                use std::arch::aarch64::*;
                let mut i = 0usize;
                let sp = row.as_ptr();
                let dp = shuffled.as_mut_ptr();
                while i + 16 <= samples_per_row {
                    // SAFETY: NEON is mandatory on `aarch64`; `row.len() == shuffled.len() == samples_per_row * 4`
                    // and `i + 16 <= samples_per_row` guarantee 64 readable bytes at `sp.add(i * 4)`
                    // and 16 writable bytes in each of the 4 byte planes of `shuffled`.
                    unsafe {
                        let v = vld4q_u8(sp.add(i * 4));
                        vst1q_u8(dp.add(i), v.3);
                        vst1q_u8(dp.add(samples_per_row + i), v.2);
                        vst1q_u8(dp.add(2 * samples_per_row + i), v.1);
                        vst1q_u8(dp.add(3 * samples_per_row + i), v.0);
                    }
                    i += 16;
                }
                while i < samples_per_row {
                    shuffled[i] = row[i * 4 + 3];
                    shuffled[samples_per_row + i] = row[i * 4 + 2];
                    shuffled[2 * samples_per_row + i] = row[i * 4 + 1];
                    shuffled[3 * samples_per_row + i] = row[i * 4];
                    i += 1;
                }
            }
            #[cfg(target_arch = "x86_64")]
            {
                if has_avx2 {
                    // SAFETY: AVX2 availability verified above; `row.len() == shuffled.len() == samples_per_row * 4`.
                    unsafe { shuffle_f32_row_avx2(row, shuffled, samples_per_row) };
                } else {
                    for i in 0..samples_per_row {
                        shuffled[i] = row[i * 4 + 3];
                        shuffled[samples_per_row + i] = row[i * 4 + 2];
                        shuffled[2 * samples_per_row + i] = row[i * 4 + 1];
                        shuffled[3 * samples_per_row + i] = row[i * 4];
                    }
                }
            }
            #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
            {
                for i in 0..samples_per_row {
                    shuffled[i] = row[i * 4 + 3];
                    shuffled[samples_per_row + i] = row[i * 4 + 2];
                    shuffled[2 * samples_per_row + i] = row[i * 4 + 1];
                    shuffled[3 * samples_per_row + i] = row[i * 4];
                }
            }
        } else {
            for i in 0..samples_per_row {
                for k in 0..B {
                    shuffled[k * samples_per_row + i] = row[i * B + (B - 1 - k)];
                }
            }
        }
        diff_bytes_from(shuffled, row, bands_in_tile);
    }
    Ok(())
}

/// Apply TIFF Technical Note 3 floating-point Predictor 3 (MSB-first 4-plane byte shuffle +
/// horizontal byte differencing with stride `bands_in_tile`) in-place on little-endian `f32` samples.
pub fn encode_predictor3_f32(
    buf: &mut [u8],
    tile_w: u32,
    tile_h: u32,
    bands_in_tile: usize,
) -> Result<(), CodecError> {
    encode_predictor3_le_impl::<4>(buf, tile_w, tile_h, bands_in_tile)
}

/// Apply TIFF Technical Note 3 floating-point Predictor 3 (MSB-first 8-plane byte shuffle +
/// horizontal byte differencing with stride `bands_in_tile`) in-place on little-endian `f64` samples.
pub fn encode_predictor3_f64(
    buf: &mut [u8],
    tile_w: u32,
    tile_h: u32,
    bands_in_tile: usize,
) -> Result<(), CodecError> {
    encode_predictor3_le_impl::<8>(buf, tile_w, tile_h, bands_in_tile)
}

/// Apply TIFF Technical Note 3 floating-point Predictor 3 (MSB-first 2-plane byte shuffle +
/// horizontal byte differencing with stride `bands_in_tile`) in-place on little-endian `f16` samples.
pub fn encode_predictor3_f16(
    buf: &mut [u8],
    tile_w: u32,
    tile_h: u32,
    bands_in_tile: usize,
) -> Result<(), CodecError> {
    encode_predictor3_le_impl::<2>(buf, tile_w, tile_h, bands_in_tile)
}
