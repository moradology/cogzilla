//! Predictor 2 (horizontal differencing) decoders, integer reconstructors, and forward encoders.

use crate::ByteOrder;

use super::{
    check_complex_f32, check_complex_f64, check_val, check_val_f64, clamp_f64_stat, finalize_stats,
    validate_tile_buf,
};
#[cfg(target_arch = "x86_64")]
use super::prefix_sum_stride1_avx2;
#[cfg(target_arch = "aarch64")]
use super::prefix_sum_stride1_neon;
use crate::CodecError;
use crate::slab::{AlignedF32Slab, BandData, DecodedBand};

#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
use crate::slab::BlockStats;

// ============================================================================
// ARM64 NEON Kernels (Apple Silicon / AWS Graviton)
// ============================================================================

/// Single-pass NEON 3-band chunky `uint8` horizontal differencing (optional) + min/max/nodata stats.
/// Uses `vld3q_u8`/`vst3q_u8` to eliminate both the scalar prefix-sum and the second pass over RAM.
///
/// # Safety
/// Must be called on an `aarch64` target (NEON is mandatory). Caller must ensure
/// `slice.len() >= w * h * 3`.
#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[derive(Debug)]
struct Rgb3U8Stats<'a> {
    any_valid: &'a mut [bool; 3],
    any_nodata: &'a mut [bool; 3],
    min_u8: &'a mut [u8; 3],
    max_u8: &'a mut [u8; 3],
}

/// SIMD 4-lane `u32` horizontal prefix-sum -> `f32` + nodata/stats on WASM `simd128` (Predictor 2).
///
/// # Safety
/// Must be called on `wasm32` with `simd128` enabled. Caller must ensure
/// `raw.len() >= (tile_w as usize) * (tile_h as usize) * 4` and
/// `dst.len() >= (tile_w as usize) * (tile_h as usize)`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
unsafe fn reconstruct_predictor2_le_wasm(
    raw: &[u8],
    tile_w: u32,
    tile_h: u32,
    dst: &mut [f32],
    finite_nodata: Option<f32>,
) -> BlockStats {
    use core::arch::wasm32::*;
    let w = tile_w as usize;
    let h = tile_h as usize;
    let row_bytes = w * 4;
    let zero = u32x4_splat(0);
    let v_nan = f32x4_splat(f32::NAN);
    let has_finite_nd = finite_nodata.is_some();
    let v_nd = f32x4_splat(finite_nodata.unwrap_or(0.0));

    let mut v_min = f32x4_splat(f32::INFINITY);
    let mut v_max = f32x4_splat(f32::NEG_INFINITY);
    let mut v_av = zero;
    let mut v_an = zero;
    let mut any_valid = false;
    let mut any_nodata = false;
    let mut min_val = f32::INFINITY;
    let mut max_val = f32::NEG_INFINITY;

    for y in 0..h {
        let row_src = &raw[y * row_bytes..(y + 1) * row_bytes];
        let row_dst = &mut dst[y * w..(y + 1) * w];
        let mut carry = zero;
        let mut i = 0usize;

        while i + 4 <= w {
            // SAFETY: `i + 4 <= w` with `row_src.len() == w * 4` and `row_dst.len() == w`.
            unsafe {
                let mut v = v128_load(row_src.as_ptr().add(i * 4) as *const v128);
                v = u32x4_add(v, u32x4_shuffle::<3, 4, 5, 6>(zero, v));
                v = u32x4_add(v, u32x4_shuffle::<2, 3, 4, 5>(zero, v));
                v = u32x4_add(v, carry);
                carry = u32x4_shuffle::<3, 3, 3, 3>(v, v);

                let mut fv = v;
                let not_nan = f32x4_eq(fv, fv);
                let valid = if has_finite_nd {
                    v128_andnot(not_nan, f32x4_eq(fv, v_nd))
                } else {
                    not_nan
                };
                v_av = v128_or(v_av, valid);
                v_an = v128_or(v_an, v128_not(valid));
                if has_finite_nd {
                    fv = v128_bitselect(fv, v_nan, valid);
                }
                v_min = f32x4_pmin(v_min, fv);
                v_max = f32x4_pmax(v_max, fv);
                v128_store(row_dst.as_mut_ptr().add(i) as *mut v128, fv);
            }
            i += 4;
        }

        if i < w {
            let mut acc: u32 = if i > 0 {
                u32x4_extract_lane::<3>(carry)
            } else {
                0
            };
            while i < w {
                let off = i * 4;
                let delta = u32::from_le_bytes([
                    row_src[off],
                    row_src[off + 1],
                    row_src[off + 2],
                    row_src[off + 3],
                ]);
                acc = acc.wrapping_add(delta);
                let (v, is_nd) = check_val(f32::from_bits(acc), finite_nodata);
                row_dst[i] = v;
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
                i += 1;
            }
        }
    }

    if v128_any_true(v_av) {
        any_valid = true;
        let mn = f32x4_extract_lane::<0>(v_min)
            .min(f32x4_extract_lane::<1>(v_min))
            .min(f32x4_extract_lane::<2>(v_min))
            .min(f32x4_extract_lane::<3>(v_min));
        let mx = f32x4_extract_lane::<0>(v_max)
            .max(f32x4_extract_lane::<1>(v_max))
            .max(f32x4_extract_lane::<2>(v_max))
            .max(f32x4_extract_lane::<3>(v_max));
        if mn < min_val {
            min_val = mn;
        }
        if mx > max_val {
            max_val = mx;
        }
    }
    if v128_any_true(v_an) {
        any_nodata = true;
    }

    finalize_stats(any_valid, any_nodata, min_val, max_val)
}

/// SIMD 8-lane `u16` horizontal prefix-sum directly into compact `u16` + nodata/stats on WASM `simd128`.
///
/// # Safety
/// Must be called on `wasm32` with `simd128` enabled. Caller must ensure `src_u16.len() >= dst_u16.len() * 2`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
unsafe fn u16_pred2_row_wasm(
    src_u16: &[u8],
    dst_u16: &mut [u16],
    nd_u16: Option<u16>,
    any_valid: &mut bool,
    any_nodata: &mut bool,
    min_val: &mut f32,
    max_val: &mut f32,
) {
    use core::arch::wasm32::*;
    let w = dst_u16.len();
    let zero = u16x8_splat(0);
    let mut carry = zero;
    let max_u16 = u16x8_splat(u16::MAX);
    let mut v_min = max_u16;
    let mut v_max = zero;
    let mut v_av = zero;
    let mut v_an = zero;
    let has_nd = nd_u16.is_some();
    let v_nd = u16x8_splat(nd_u16.unwrap_or(0));

    let mut i = 0usize;
    while i + 8 <= w {
        // SAFETY: `i + 8 <= w` and caller guarantees `src_u16.len() >= w * 2`, `dst_u16.len() == w`.
        unsafe {
            let mut v = v128_load(src_u16.as_ptr().add(i * 2) as *const v128);
            v = u16x8_add(v, u16x8_shuffle::<7, 8, 9, 10, 11, 12, 13, 14>(zero, v));
            v = u16x8_add(v, u16x8_shuffle::<6, 7, 8, 9, 10, 11, 12, 13>(zero, v));
            v = u16x8_add(v, u16x8_shuffle::<4, 5, 6, 7, 8, 9, 10, 11>(zero, v));
            v = u16x8_add(v, carry);
            carry = u16x8_shuffle::<7, 7, 7, 7, 7, 7, 7, 7>(v, v);
            v128_store(dst_u16.as_mut_ptr().add(i) as *mut v128, v);

            if has_nd {
                let is_nd = u16x8_eq(v, v_nd);
                let valid = v128_not(is_nd);
                v_av = v128_or(v_av, valid);
                v_an = v128_or(v_an, is_nd);
                v_min = u16x8_min(v_min, v128_bitselect(v, max_u16, valid));
                v_max = u16x8_max(v_max, v128_bitselect(v, zero, valid));
            } else {
                v_av = max_u16;
                v_min = u16x8_min(v_min, v);
                v_max = u16x8_max(v_max, v);
            }
        }
        i += 8;
    }

    if v128_any_true(v_av) {
        *any_valid = true;
        let mn = u16x8_extract_lane::<0>(v_min)
            .min(u16x8_extract_lane::<1>(v_min))
            .min(u16x8_extract_lane::<2>(v_min))
            .min(u16x8_extract_lane::<3>(v_min))
            .min(u16x8_extract_lane::<4>(v_min))
            .min(u16x8_extract_lane::<5>(v_min))
            .min(u16x8_extract_lane::<6>(v_min))
            .min(u16x8_extract_lane::<7>(v_min)) as f32;
        let mx = u16x8_extract_lane::<0>(v_max)
            .max(u16x8_extract_lane::<1>(v_max))
            .max(u16x8_extract_lane::<2>(v_max))
            .max(u16x8_extract_lane::<3>(v_max))
            .max(u16x8_extract_lane::<4>(v_max))
            .max(u16x8_extract_lane::<5>(v_max))
            .max(u16x8_extract_lane::<6>(v_max))
            .max(u16x8_extract_lane::<7>(v_max)) as f32;
        if mn < *min_val {
            *min_val = mn;
        }
        if mx > *max_val {
            *max_val = mx;
        }
    }
    if v128_any_true(v_an) {
        *any_nodata = true;
    }

    let mut acc = if i > 0 { dst_u16[i - 1] } else { 0 };
    while i < w {
        let delta = u16::from_le_bytes([src_u16[i * 2], src_u16[i * 2 + 1]]);
        acc = acc.wrapping_add(delta);
        dst_u16[i] = acc;
        if nd_u16 == Some(acc) {
            *any_nodata = true;
        } else {
            *any_valid = true;
            let f = acc as f32;
            if f < *min_val {
                *min_val = f;
            }
            if f > *max_val {
                *max_val = f;
            }
        }
        i += 1;
    }
}

/// 12-byte WASM `simd128` 3-band chunky RGB `u8` horizontal diff + stats.
///
/// # Safety
/// Must be called on `wasm32` with `simd128` enabled; `slice.len() == w * h * 3`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
unsafe fn reconstruct_u8_rgb3_wasm(
    slice: &mut [u8],
    w: usize,
    h: usize,
    horizontal_diff: bool,
    nd_u8: Option<u8>,
    stats: &mut Rgb3U8Stats<'_>,
) {
    use core::arch::wasm32::*;
    let Rgb3U8Stats {
        any_valid,
        any_nodata,
        min_u8,
        max_u8,
    } = stats;
    let zero = u8x16_splat(0);
    let v255 = u8x16_splat(255);
    let v_nd = u8x16_splat(nd_u8.unwrap_or(0));
    let has_nd = nd_u8.is_some();
    let mut vmin_r = v255;
    let mut vmin_g = v255;
    let mut vmin_b = v255;
    let mut vmax_r = zero;
    let mut vmax_g = zero;
    let mut vmax_b = zero;
    let mut v_av_r = zero;
    let mut v_av_g = zero;
    let mut v_av_b = zero;
    let mut v_an_r = zero;
    let mut v_an_g = zero;
    let mut v_an_b = zero;
    let mut simd_any_pixels = false;

    for y in 0..h {
        let row = &mut slice[y * w * 3..(y + 1) * w * 3];
        let len = row.len();
        let ptr = row.as_mut_ptr();
        let mut carry = zero;
        let mut i = 0usize;

        while i + 16 <= len {
            simd_any_pixels = true;
            // SAFETY: `i + 16 <= len` guarantees 16 readable bytes and 12 writable bytes at `ptr.add(i)`.
            unsafe {
                let mut v = v128_load(ptr.add(i) as *const v128);
                if horizontal_diff {
                    v = u8x16_add(v, i8x16_shuffle::<13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28>(zero, v));
                    v = u8x16_add(v, i8x16_shuffle::<10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25>(zero, v));
                    v = u8x16_add(v, carry);
                    v128_store64_lane::<0>(v, ptr.add(i) as *mut u64);
                    v128_store32_lane::<2>(v, ptr.add(i + 8) as *mut u32);
                    carry = i8x16_shuffle::<9, 10, 11, 9, 10, 11, 9, 10, 11, 9, 10, 11, 16, 16, 16, 16>(v, zero);
                }

                let vr = i8x16_shuffle::<0, 3, 6, 9, 0, 3, 6, 9, 0, 3, 6, 9, 0, 3, 6, 9>(v, v);
                let vg = i8x16_shuffle::<1, 4, 7, 10, 1, 4, 7, 10, 1, 4, 7, 10, 1, 4, 7, 10>(v, v);
                let vb = i8x16_shuffle::<2, 5, 8, 11, 2, 5, 8, 11, 2, 5, 8, 11, 2, 5, 8, 11>(v, v);

                if has_nd {
                    macro_rules! acc_nd {
                        ($ch:expr, $mn:expr, $mx:expr, $av:expr, $an:expr) => {
                            let is_nd = u8x16_eq($ch, v_nd);
                            let is_val = v128_not(is_nd);
                            $an = v128_or($an, is_nd);
                            $av = v128_or($av, is_val);
                            $mn = u8x16_min($mn, v128_bitselect($ch, v255, is_val));
                            $mx = u8x16_max($mx, v128_bitselect($ch, zero, is_val));
                        };
                    }
                    acc_nd!(vr, vmin_r, vmax_r, v_av_r, v_an_r);
                    acc_nd!(vg, vmin_g, vmax_g, v_av_g, v_an_g);
                    acc_nd!(vb, vmin_b, vmax_b, v_av_b, v_an_b);
                } else {
                    vmin_r = u8x16_min(vmin_r, vr);
                    vmax_r = u8x16_max(vmax_r, vr);
                    vmin_g = u8x16_min(vmin_g, vg);
                    vmax_g = u8x16_max(vmax_g, vg);
                    vmin_b = u8x16_min(vmin_b, vb);
                    vmax_b = u8x16_max(vmax_b, vb);
                }
            }
            i += 12;
        }

        let x = i / 3;
        if x < w {
            let mut acc = if horizontal_diff && x > 0 {
                [row[(x - 1) * 3], row[(x - 1) * 3 + 1], row[(x - 1) * 3 + 2]]
            } else {
                [0u8; 3]
            };
            for px in row[x * 3..].chunks_exact_mut(3) {
                for b in 0..3 {
                    let v = if horizontal_diff {
                        acc[b] = acc[b].wrapping_add(px[b]);
                        px[b] = acc[b];
                        acc[b]
                    } else {
                        px[b]
                    };
                    if nd_u8 == Some(v) {
                        any_nodata[b] = true;
                    } else {
                        any_valid[b] = true;
                        if v < min_u8[b] {
                            min_u8[b] = v;
                        }
                        if v > max_u8[b] {
                            max_u8[b] = v;
                        }
                    }
                }
            }
        }
    }

    if simd_any_pixels {
        let mins = [vmin_r, vmin_g, vmin_b];
        let maxs = [vmax_r, vmax_g, vmax_b];
        let avs = [v_av_r, v_av_g, v_av_b];
        let ans = [v_an_r, v_an_g, v_an_b];
        for b in 0..3 {
            let reduce_min = |v: v128| {
                u8x16_extract_lane::<0>(v)
                    .min(u8x16_extract_lane::<1>(v))
                    .min(u8x16_extract_lane::<2>(v))
                    .min(u8x16_extract_lane::<3>(v))
            };
            let reduce_max = |v: v128| {
                u8x16_extract_lane::<0>(v)
                    .max(u8x16_extract_lane::<1>(v))
                    .max(u8x16_extract_lane::<2>(v))
                    .max(u8x16_extract_lane::<3>(v))
            };
            if has_nd {
                if v128_any_true(ans[b]) {
                    any_nodata[b] = true;
                }
                if v128_any_true(avs[b]) {
                    any_valid[b] = true;
                    min_u8[b] = min_u8[b].min(reduce_min(mins[b]));
                    max_u8[b] = max_u8[b].max(reduce_max(maxs[b]));
                }
            } else {
                any_valid[b] = true;
                min_u8[b] = min_u8[b].min(reduce_min(mins[b]));
                max_u8[b] = max_u8[b].max(reduce_max(maxs[b]));
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn reconstruct_u8_rgb3_neon(
    slice: &mut [u8],
    w: usize,
    h: usize,
    horizontal_diff: bool,
    nd_u8: Option<u8>,
    stats: &mut Rgb3U8Stats<'_>,
) {
    let Rgb3U8Stats {
        any_valid,
        any_nodata,
        min_u8,
        max_u8,
    } = stats;
    use std::arch::aarch64::*;
    // SAFETY: NEON is mandatory on `aarch64`; pure register splat intrinsics.
    let zero = unsafe { vdupq_n_u8(0) };
    // SAFETY: NEON is mandatory on `aarch64`; pure register splat intrinsic.
    let v255 = unsafe { vdupq_n_u8(255) };
    let mut vmin = [v255; 3];
    let mut vmax = [zero; 3];
    let mut v_any_valid = [zero; 3];
    let mut v_any_nodata = [zero; 3];
    // SAFETY: NEON is mandatory on `aarch64`; pure register splat intrinsic.
    let v_nd = unsafe { vdupq_n_u8(nd_u8.unwrap_or(0)) };
    let has_nd = nd_u8.is_some();

    for y in 0..h {
        let row = &mut slice[y * w * 3..(y + 1) * w * 3];
        let ptr = row.as_mut_ptr();
        let mut c0 = zero;
        let mut c1 = zero;
        let mut c2 = zero;
        let mut x = 0usize;

        while x + 16 <= w {
            // SAFETY: `row.len() == w * 3` and `x + 16 <= w` guarantee 48 readable/writable bytes
            // at `ptr.add(x * 3)`; `vld3q_u8`/`vst3q_u8` accept unaligned byte pointers.
            unsafe {
                let mut v = vld3q_u8(ptr.add(x * 3));
                if horizontal_diff {
                    macro_rules! kstone {
                        ($ch:expr, $carry:expr) => {
                            $ch = vaddq_u8($ch, vextq_u8::<15>(zero, $ch));
                            $ch = vaddq_u8($ch, vextq_u8::<14>(zero, $ch));
                            $ch = vaddq_u8($ch, vextq_u8::<12>(zero, $ch));
                            $ch = vaddq_u8($ch, vextq_u8::<8>(zero, $ch));
                            $ch = vaddq_u8($ch, $carry);
                            $carry = vdupq_laneq_u8::<15>($ch);
                        };
                    }
                    kstone!(v.0, c0);
                    kstone!(v.1, c1);
                    kstone!(v.2, c2);
                    vst3q_u8(ptr.add(x * 3), v);
                }

                let chs = [v.0, v.1, v.2];
                if has_nd {
                    for b in 0..3 {
                        let is_nd = vceqq_u8(chs[b], v_nd);
                        let is_val = vmvnq_u8(is_nd);
                        v_any_nodata[b] = vorrq_u8(v_any_nodata[b], is_nd);
                        v_any_valid[b] = vorrq_u8(v_any_valid[b], is_val);
                        vmin[b] = vminq_u8(vmin[b], vbslq_u8(is_val, chs[b], v255));
                        vmax[b] = vmaxq_u8(vmax[b], vbslq_u8(is_val, chs[b], zero));
                    }
                } else {
                    for b in 0..3 {
                        vmin[b] = vminq_u8(vmin[b], chs[b]);
                        vmax[b] = vmaxq_u8(vmax[b], chs[b]);
                    }
                }
            }
            x += 16;
        }

        if x < w {
            let mut acc = if horizontal_diff && x > 0 {
                [row[(x - 1) * 3], row[(x - 1) * 3 + 1], row[(x - 1) * 3 + 2]]
            } else {
                [0u8; 3]
            };
            for px in row[x * 3..].chunks_exact_mut(3) {
                for b in 0..3 {
                    let v = if horizontal_diff {
                        acc[b] = acc[b].wrapping_add(px[b]);
                        px[b] = acc[b];
                        acc[b]
                    } else {
                        px[b]
                    };
                    if nd_u8 == Some(v) {
                        any_nodata[b] = true;
                    } else {
                        any_valid[b] = true;
                        if v < min_u8[b] {
                            min_u8[b] = v;
                        }
                        if v > max_u8[b] {
                            max_u8[b] = v;
                        }
                    }
                }
            }
        }
    }

    if w >= 16 && h > 0 {
        // SAFETY: NEON is mandatory on `aarch64`; pure horizontal reduction intrinsics.
        unsafe {
            for b in 0..3 {
                if has_nd {
                    if vmaxvq_u8(v_any_nodata[b]) != 0 {
                        any_nodata[b] = true;
                    }
                    if vmaxvq_u8(v_any_valid[b]) != 0 {
                        any_valid[b] = true;
                        min_u8[b] = min_u8[b].min(vminvq_u8(vmin[b]));
                        max_u8[b] = max_u8[b].max(vmaxvq_u8(vmax[b]));
                    }
                } else {
                    any_valid[b] = true;
                    min_u8[b] = min_u8[b].min(vminvq_u8(vmin[b]));
                    max_u8[b] = max_u8[b].max(vmaxvq_u8(vmax[b]));
                }
            }
        }
    }
}

/// SIMD 4-lane `u32` horizontal prefix-sum -> `f32` + nodata/stats on ARM64 NEON (Predictor 2).
///
/// # Safety
/// Must be called on an `aarch64` target (NEON is mandatory). Caller must ensure
/// `raw.len() >= (tile_w as usize) * (tile_h as usize) * 4` and
/// `dst.len() >= (tile_w as usize) * (tile_h as usize)`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn reconstruct_predictor2_le_neon(
    raw: &[u8],
    tile_w: u32,
    tile_h: u32,
    dst: &mut [f32],
    finite_nodata: Option<f32>,
) -> BlockStats {
    use std::arch::aarch64::*;
    let w = tile_w as usize;
    let h = tile_h as usize;
    let row_bytes = w * 4;
    // SAFETY: NEON is mandatory on `aarch64`; pure register splat intrinsics.
    let zero = unsafe { vdupq_n_u32(0) };
    // SAFETY: NEON is mandatory on `aarch64`; pure register splat intrinsic.
    let v_nan = unsafe { vdupq_n_f32(f32::NAN) };
    let has_finite_nd = finite_nodata.is_some();
    // SAFETY: NEON is mandatory on `aarch64`; pure register splat intrinsic.
    let v_nd = unsafe { vdupq_n_f32(finite_nodata.unwrap_or(0.0)) };

    // SAFETY: NEON is mandatory on `aarch64`; pure register splat intrinsics.
    let mut v_min = unsafe { vdupq_n_f32(f32::INFINITY) };
    // SAFETY: NEON is mandatory on `aarch64`; pure register splat intrinsic.
    let mut v_max = unsafe { vdupq_n_f32(f32::NEG_INFINITY) };
    // SAFETY: NEON is mandatory on `aarch64`; pure register splat intrinsic.
    let mut v_av = unsafe { vdupq_n_u32(0) };
    // SAFETY: NEON is mandatory on `aarch64`; pure register splat intrinsic.
    let mut v_an = unsafe { vdupq_n_u32(0) };
    let mut any_valid = false;
    let mut any_nodata = false;
    let mut min_val = f32::INFINITY;
    let mut max_val = f32::NEG_INFINITY;

    for y in 0..h {
        let row_src = &raw[y * row_bytes..(y + 1) * row_bytes];
        let row_dst = &mut dst[y * w..(y + 1) * w];
        let mut carry = zero;
        let mut i = 0usize;

        while i + 4 <= w {
            // SAFETY: `i + 4 <= w` with `row_src.len() == w * 4` and `row_dst.len() == w`
            // guarantees 16 readable bytes at `row_src.as_ptr().add(i * 4)` and 4 writable `f32`s
            // at `row_dst.as_mut_ptr().add(i)`; `vld1q_u32`/`vst1q_f32` accept unaligned pointers.
            unsafe {
                let mut v = vld1q_u32(row_src.as_ptr().add(i * 4) as *const u32);
                v = vaddq_u32(v, vextq_u32::<3>(zero, v));
                v = vaddq_u32(v, vextq_u32::<2>(zero, v));
                v = vaddq_u32(v, carry);
                carry = vdupq_laneq_u32::<3>(v);

                let mut fv = vreinterpretq_f32_u32(v);
                let not_nan = vceqq_f32(fv, fv);
                let valid = if has_finite_nd {
                    vbicq_u32(not_nan, vceqq_f32(fv, v_nd))
                } else {
                    not_nan
                };
                v_av = vorrq_u32(v_av, valid);
                v_an = vorrq_u32(v_an, vmvnq_u32(valid));
                if has_finite_nd {
                    fv = vbslq_f32(valid, fv, v_nan);
                }
                v_min = vminnmq_f32(v_min, fv);
                v_max = vmaxnmq_f32(v_max, fv);
                vst1q_f32(row_dst.as_mut_ptr().add(i), fv);
            }
            i += 4;
        }

        if i < w {
            let mut acc: u32 = if i > 0 {
                // SAFETY: NEON is mandatory on `aarch64`; pure register lane extract intrinsic.
                unsafe { vgetq_lane_u32::<3>(carry) }
            } else {
                0
            };
            while i < w {
                let off = i * 4;
                let delta = u32::from_le_bytes([
                    row_src[off],
                    row_src[off + 1],
                    row_src[off + 2],
                    row_src[off + 3],
                ]);
                acc = acc.wrapping_add(delta);
                let (v, is_nd) = check_val(f32::from_bits(acc), finite_nodata);
                row_dst[i] = v;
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
                i += 1;
            }
        }
    }

    // SAFETY: NEON is mandatory on `aarch64`; pure horizontal reduction intrinsics.
    unsafe {
        if vmaxvq_u32(v_av) != 0 {
            any_valid = true;
            let mn = vminnmvq_f32(v_min);
            let mx = vmaxnmvq_f32(v_max);
            if mn < min_val {
                min_val = mn;
            }
            if mx > max_val {
                max_val = mx;
            }
        }
        if vmaxvq_u32(v_an) != 0 {
            any_nodata = true;
        }
    }

    finalize_stats(any_valid, any_nodata, min_val, max_val)
}

/// SIMD 8-lane `u16` horizontal prefix-sum directly into compact `u16` + nodata/stats on ARM64 NEON.
///
/// # Safety
/// Must be called on an `aarch64` target (NEON is mandatory). Caller must ensure
/// `src_u16.len() >= dst_u16.len() * 2`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn u16_pred2_row_neon(
    src_u16: &[u8],
    dst_u16: &mut [u16],
    nd_u16: Option<u16>,
    any_valid: &mut bool,
    any_nodata: &mut bool,
    min_val: &mut f32,
    max_val: &mut f32,
) {
    use std::arch::aarch64::*;
    let w = dst_u16.len();
    // SAFETY: NEON is mandatory on `aarch64`; pure register splat intrinsic.
    let zero = unsafe { vdupq_n_u16(0) };
    let mut carry = zero;
    // SAFETY: NEON is mandatory on `aarch64`; pure register splat intrinsic.
    let max_u16 = unsafe { vdupq_n_u16(u16::MAX) };
    let mut v_min = max_u16;
    let mut v_max = zero;
    let mut v_av = zero;
    let mut v_an = zero;
    let has_nd = nd_u16.is_some();
    // SAFETY: NEON is mandatory on `aarch64`; pure register splat intrinsic.
    let v_nd = unsafe { vdupq_n_u16(nd_u16.unwrap_or(0)) };

    let mut i = 0usize;
    while i + 8 <= w {
        // SAFETY: `i + 8 <= w` and caller guarantees `src_u16.len() >= w * 2`, `dst_u16.len() == w`,
        // so 16 readable bytes exist at `src_u16.as_ptr().add(i * 2)` and 8 writable `u16`s at
        // `dst_u16.as_mut_ptr().add(i)`; `vld1q_u16`/`vst1q_u16` accept unaligned pointers.
        unsafe {
            let mut v = vld1q_u16(src_u16.as_ptr().add(i * 2) as *const u16);
            // 8-lane Kogge-Stone u16 prefix sum
            v = vaddq_u16(v, vextq_u16::<7>(zero, v));
            v = vaddq_u16(v, vextq_u16::<6>(zero, v));
            v = vaddq_u16(v, vextq_u16::<4>(zero, v));
            v = vaddq_u16(v, carry);
            carry = vdupq_laneq_u16::<7>(v);
            vst1q_u16(dst_u16.as_mut_ptr().add(i), v);

            if has_nd {
                let is_nd = vceqq_u16(v, v_nd);
                let valid = vmvnq_u16(is_nd);
                v_av = vorrq_u16(v_av, valid);
                v_an = vorrq_u16(v_an, is_nd);
                v_min = vminq_u16(v_min, vbslq_u16(valid, v, max_u16));
                v_max = vmaxq_u16(v_max, vbslq_u16(valid, v, zero));
            } else {
                v_av = max_u16;
                v_min = vminq_u16(v_min, v);
                v_max = vmaxq_u16(v_max, v);
            }
        }
        i += 8;
    }

    // SAFETY: NEON is mandatory on `aarch64`; pure horizontal reduction intrinsics.
    unsafe {
        if vmaxvq_u16(v_av) != 0 {
            *any_valid = true;
            let mn = vminvq_u16(v_min) as f32;
            let mx = vmaxvq_u16(v_max) as f32;
            if mn < *min_val {
                *min_val = mn;
            }
            if mx > *max_val {
                *max_val = mx;
            }
        }
        if vmaxvq_u16(v_an) != 0 {
            *any_nodata = true;
        }
    }

    if i < w {
        let mut acc: u16 = if i > 0 {
            // SAFETY: NEON is mandatory on `aarch64`; pure register lane extract intrinsic.
            unsafe { vgetq_lane_u16::<7>(carry) }
        } else {
            0
        };
        while i < w {
            let off = i * 2;
            acc = acc.wrapping_add(u16::from_le_bytes([src_u16[off], src_u16[off + 1]]));
            dst_u16[i] = acc;
            if nd_u16 == Some(acc) {
                *any_nodata = true;
            } else {
                *any_valid = true;
                let vf = acc as f32;
                if vf < *min_val {
                    *min_val = vf;
                }
                if vf > *max_val {
                    *max_val = vf;
                }
            }
            i += 1;
        }
    }
}

// ============================================================================
// x86_64 AVX2 Kernels (AMD EPYC / Intel Xeon Cloud Servers)
// ============================================================================

/// Single-pass AVX2 3-band chunky `uint8` horizontal differencing (optional) + min/max/nodata stats.
///
/// # Safety
/// Caller must verify `is_x86_feature_detected!("avx2")` and ensure `slice.len() >= w * h * 3`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn reconstruct_u8_rgb3_avx2(
    slice: &mut [u8],
    w: usize,
    h: usize,
    horizontal_diff: bool,
    nd_u8: Option<u8>,
    stats: &mut Rgb3U8Stats<'_>,
) {
    let Rgb3U8Stats {
        any_valid,
        any_nodata,
        min_u8,
        max_u8,
    } = stats;
    use std::arch::x86_64::*;
    let zero = _mm_setzero_si128();
    let v255 = _mm_set1_epi8(-1i8);
    let bcast_last3 = _mm_setr_epi8(9, 10, 11, 9, 10, 11, 9, 10, 11, 9, 10, 11, -1, -1, -1, -1);
    let mut vmin = v255;
    let mut vmax = zero;
    let mut v_any_valid = zero;
    let mut v_any_nodata = zero;
    let has_nd = nd_u8.is_some();
    let v_nd = _mm_set1_epi8(nd_u8.unwrap_or(0) as i8);
    let mut simd_ran = false;

    for y in 0..h {
        let row = &mut slice[y * w * 3..(y + 1) * w * 3];
        let row_bytes = w * 3;
        let ptr = row.as_mut_ptr();
        let mut carry = zero;
        let mut byte_i = 0usize;

        while byte_i + 16 <= row_bytes {
            simd_ran = true;
            // SAFETY: `byte_i + 16 <= row_bytes` guarantees 16 readable bytes at `ptr.add(byte_i)`
            // with unaligned load.
            let mut v = unsafe { _mm_loadu_si128(ptr.add(byte_i) as *const __m128i) };
            if horizontal_diff {
                v = _mm_add_epi8(v, _mm_slli_si128::<3>(v));
                v = _mm_add_epi8(v, _mm_slli_si128::<6>(v));
                v = _mm_add_epi8(v, carry);
                // SAFETY: `byte_i + 16 <= row_bytes` guarantees 12 writable bytes at `ptr.add(byte_i)`
                // with unaligned stores.
                unsafe {
                    _mm_storel_epi64(ptr.add(byte_i) as *mut __m128i, v);
                    (ptr.add(byte_i + 8) as *mut i32).write_unaligned(_mm_extract_epi32::<2>(v));
                }
                carry = _mm_shuffle_epi8(v, bcast_last3);
            }
            if has_nd {
                let is_nd = _mm_cmpeq_epi8(v, v_nd);
                let is_val = _mm_andnot_si128(is_nd, v255);
                v_any_nodata = _mm_or_si128(v_any_nodata, is_nd);
                v_any_valid = _mm_or_si128(v_any_valid, is_val);
                vmin = _mm_min_epu8(vmin, _mm_blendv_epi8(v255, v, is_val));
                vmax = _mm_max_epu8(vmax, _mm_blendv_epi8(zero, v, is_val));
            } else {
                vmin = _mm_min_epu8(vmin, v);
                vmax = _mm_max_epu8(vmax, v);
            }
            byte_i += 12;
        }

        if byte_i < row_bytes {
            let mut acc = if horizontal_diff && byte_i >= 3 {
                [row[byte_i - 3], row[byte_i - 2], row[byte_i - 1]]
            } else {
                [0u8; 3]
            };
            for px in row[byte_i..].chunks_exact_mut(3) {
                for b in 0..3 {
                    let v = if horizontal_diff {
                        acc[b] = acc[b].wrapping_add(px[b]);
                        px[b] = acc[b];
                        acc[b]
                    } else {
                        px[b]
                    };
                    if nd_u8 == Some(v) {
                        any_nodata[b] = true;
                    } else {
                        any_valid[b] = true;
                        if v < min_u8[b] {
                            min_u8[b] = v;
                        }
                        if v > max_u8[b] {
                            max_u8[b] = v;
                        }
                    }
                }
            }
        }
    }

    if simd_ran {
        let mut mn_arr = [0u8; 16];
        let mut mx_arr = [0u8; 16];
        let mut av_arr = [0u8; 16];
        let mut an_arr = [0u8; 16];
        // SAFETY: All four destination arrays are 16-byte stack arrays; `_mm_storeu_si128` allows unaligned stores.
        unsafe {
            _mm_storeu_si128(mn_arr.as_mut_ptr() as *mut __m128i, vmin);
            _mm_storeu_si128(mx_arr.as_mut_ptr() as *mut __m128i, vmax);
            _mm_storeu_si128(av_arr.as_mut_ptr() as *mut __m128i, v_any_valid);
            _mm_storeu_si128(an_arr.as_mut_ptr() as *mut __m128i, v_any_nodata);
        }
        for k in 0..12 {
            let b = k % 3;
            if has_nd {
                if an_arr[k] != 0 {
                    any_nodata[b] = true;
                }
                if av_arr[k] != 0 {
                    any_valid[b] = true;
                    min_u8[b] = min_u8[b].min(mn_arr[k]);
                    max_u8[b] = max_u8[b].max(mx_arr[k]);
                }
            } else {
                any_valid[b] = true;
                min_u8[b] = min_u8[b].min(mn_arr[k]);
                max_u8[b] = max_u8[b].max(mx_arr[k]);
            }
        }
    }
}

/// SIMD 8-lane `u32` horizontal prefix-sum -> `f32` + nodata/stats on x86_64 AVX2 (Predictor 2).
///
/// # Safety
/// Caller must verify `is_x86_feature_detected!("avx2")` and ensure
/// `raw.len() >= (tile_w as usize) * (tile_h as usize) * 4` and
/// `dst.len() >= (tile_w as usize) * (tile_h as usize)`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn reconstruct_predictor2_le_avx2(
    raw: &[u8],
    tile_w: u32,
    tile_h: u32,
    dst: &mut [f32],
    finite_nodata: Option<f32>,
) -> BlockStats {
    use std::arch::x86_64::*;
    let w = tile_w as usize;
    let h = tile_h as usize;
    let row_bytes = w * 4;

    let mut v_min = _mm256_set1_ps(f32::INFINITY);
    let mut v_max = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut v_any_valid = _mm256_setzero_ps();
    let mut v_any_nodata = _mm256_setzero_ps();
    let v_nan = _mm256_set1_ps(f32::NAN);
    let has_finite_nd = finite_nodata.is_some();
    let v_nd = _mm256_set1_ps(finite_nodata.unwrap_or(0.0));
    let all_ones = _mm256_castsi256_ps(_mm256_set1_epi32(-1));

    let mut any_valid = false;
    let mut any_nodata = false;
    let mut min_val = f32::INFINITY;
    let mut max_val = f32::NEG_INFINITY;

    for y in 0..h {
        let row_src = &raw[y * row_bytes..(y + 1) * row_bytes];
        let row_dst = &mut dst[y * w..(y + 1) * w];
        let mut carry = _mm256_setzero_si256();
        let mut i = 0usize;

        while i + 8 <= w {
            // SAFETY: `i + 8 <= w` and `row_src.len() == w * 4` guarantee 32 readable bytes
            // at `row_src.as_ptr().add(i * 4)` with unaligned load.
            let mut v =
                unsafe { _mm256_loadu_si256(row_src.as_ptr().add(i * 4) as *const __m256i) };
            // In-lane 4-wide u32 prefix sum
            v = _mm256_add_epi32(v, _mm256_slli_si256::<4>(v));
            v = _mm256_add_epi32(v, _mm256_slli_si256::<8>(v));
            // Propagate lane-3 sum into upper 128-bit lane
            let hi_carry = _mm256_shuffle_epi32::<0xFF>(_mm256_permute2x128_si256::<0x08>(v, v));
            v = _mm256_add_epi32(v, hi_carry);
            v = _mm256_add_epi32(v, carry);
            // Broadcast lane 7 as next carry
            carry = _mm256_shuffle_epi32::<0xFF>(_mm256_permute2x128_si256::<0x11>(v, v));

            let mut fv = _mm256_castsi256_ps(v);
            let not_nan = _mm256_cmp_ps::<_CMP_ORD_Q>(fv, fv);
            let valid = if has_finite_nd {
                _mm256_andnot_ps(_mm256_cmp_ps::<_CMP_EQ_OQ>(fv, v_nd), not_nan)
            } else {
                not_nan
            };
            v_any_valid = _mm256_or_ps(v_any_valid, valid);
            v_any_nodata = _mm256_or_ps(v_any_nodata, _mm256_andnot_ps(valid, all_ones));
            if has_finite_nd {
                fv = _mm256_blendv_ps(v_nan, fv, valid);
            }
            v_min = _mm256_min_ps(v_min, _mm256_blendv_ps(v_min, fv, valid));
            v_max = _mm256_max_ps(v_max, _mm256_blendv_ps(v_max, fv, valid));
            // SAFETY: `i + 8 <= w == row_dst.len()` guarantees 8 writable `f32`s at `row_dst.as_mut_ptr().add(i)`.
            unsafe { _mm256_storeu_ps(row_dst.as_mut_ptr().add(i), fv) };
            i += 8;
        }

        if i < w {
            let mut acc = _mm_cvtsi128_si32(_mm256_castsi256_si128(carry)) as u32;
            while i < w {
                let off = i * 4;
                let delta = u32::from_le_bytes([
                    row_src[off],
                    row_src[off + 1],
                    row_src[off + 2],
                    row_src[off + 3],
                ]);
                acc = acc.wrapping_add(delta);
                let (v, is_nd) = check_val(f32::from_bits(acc), finite_nodata);
                row_dst[i] = v;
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
                i += 1;
            }
        }
    }

    if _mm256_movemask_ps(v_any_valid) != 0 {
        any_valid = true;
        let mut mn_arr = [0.0f32; 8];
        let mut mx_arr = [0.0f32; 8];
        // SAFETY: `mn_arr` and `mx_arr` are 8-element `f32` stack arrays (32 bytes each).
        unsafe {
            _mm256_storeu_ps(mn_arr.as_mut_ptr(), v_min);
            _mm256_storeu_ps(mx_arr.as_mut_ptr(), v_max);
        }
        for k in 0..8 {
            if mn_arr[k] < min_val {
                min_val = mn_arr[k];
            }
            if mx_arr[k] > max_val {
                max_val = mx_arr[k];
            }
        }
    }
    if _mm256_movemask_ps(v_any_nodata) != 0 {
        any_nodata = true;
    }

    finalize_stats(any_valid, any_nodata, min_val, max_val)
}

/// SIMD 8-lane `u16` horizontal prefix-sum directly into compact `u16` + nodata/stats on x86_64 AVX2.
///
/// # Safety
/// Caller must verify `is_x86_feature_detected!("avx2")` and ensure `src_u16.len() >= dst_u16.len() * 2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn u16_pred2_row_avx2(
    src_u16: &[u8],
    dst_u16: &mut [u16],
    nd_u16: Option<u16>,
    any_valid: &mut bool,
    any_nodata: &mut bool,
    min_val: &mut f32,
    max_val: &mut f32,
) {
    use std::arch::x86_64::*;
    let w = dst_u16.len();
    let mut carry = _mm_setzero_si128();
    let bcast_last = _mm_setr_epi8(14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15);

    let has_nd = nd_u16.is_some();
    let v_nd = _mm_set1_epi16(nd_u16.unwrap_or(0) as i16);
    let v_max_u16 = _mm_set1_epi16(-1i16);
    let v_zero = _mm_setzero_si128();

    let mut v_min = v_max_u16;
    let mut v_max = v_zero;
    let mut v_av = v_zero;
    let mut v_an = v_zero;

    let mut i = 0usize;
    while i + 8 <= w {
        // SAFETY: `i + 8 <= w` and caller guarantees `src_u16.len() >= w * 2`, so 16 readable bytes
        // exist at `src_u16.as_ptr().add(i * 2)` with unaligned load.
        let mut v = unsafe { _mm_loadu_si128(src_u16.as_ptr().add(i * 2) as *const __m128i) };
        v = _mm_add_epi16(v, _mm_slli_si128::<2>(v));
        v = _mm_add_epi16(v, _mm_slli_si128::<4>(v));
        v = _mm_add_epi16(v, _mm_slli_si128::<8>(v));
        v = _mm_add_epi16(v, carry);
        carry = _mm_shuffle_epi8(v, bcast_last);
        // SAFETY: `i + 8 <= w == dst_u16.len()` guarantees 8 writable `u16`s (16 bytes) at `dst_u16.as_mut_ptr().add(i)`.
        unsafe { _mm_storeu_si128(dst_u16.as_mut_ptr().add(i) as *mut __m128i, v) };

        if has_nd {
            let is_nd = _mm_cmpeq_epi16(v, v_nd);
            let valid = _mm_andnot_si128(is_nd, v_max_u16);
            v_av = _mm_or_si128(v_av, valid);
            v_an = _mm_or_si128(v_an, is_nd);
            // Replace nodata lanes with 65535 for min and 0 for max
            let mn_c = _mm_or_si128(_mm_and_si128(valid, v), _mm_and_si128(is_nd, v_max_u16));
            let mx_c = _mm_and_si128(valid, v);
            v_min = _mm_min_epu16(v_min, mn_c);
            v_max = _mm_max_epu16(v_max, mx_c);
        } else {
            v_av = v_max_u16;
            v_min = _mm_min_epu16(v_min, v);
            v_max = _mm_max_epu16(v_max, v);
        }
        i += 8;
    }

    if _mm_movemask_epi8(v_av) != 0 {
        *any_valid = true;
        let mut mn_arr = [0u16; 8];
        let mut mx_arr = [0u16; 8];
        // SAFETY: `mn_arr` and `mx_arr` are 8-element `u16` stack arrays (16 bytes each).
        unsafe {
            _mm_storeu_si128(mn_arr.as_mut_ptr() as *mut __m128i, v_min);
            _mm_storeu_si128(mx_arr.as_mut_ptr() as *mut __m128i, v_max);
        }
        for k in 0..8 {
            let mn = mn_arr[k] as f32;
            let mx = mx_arr[k] as f32;
            if mn < *min_val {
                *min_val = mn;
            }
            if mx > *max_val {
                *max_val = mx;
            }
        }
    }
    if _mm_movemask_epi8(v_an) != 0 {
        *any_nodata = true;
    }

    if i < w {
        let mut acc: u16 = if i > 0 {
            _mm_extract_epi16::<7>(carry) as u16
        } else {
            0
        };
        while i < w {
            let off = i * 2;
            acc = acc.wrapping_add(u16::from_le_bytes([src_u16[off], src_u16[off + 1]]));
            dst_u16[i] = acc;
            if nd_u16 == Some(acc) {
                *any_nodata = true;
            } else {
                *any_valid = true;
                let vf = acc as f32;
                if vf < *min_val {
                    *min_val = vf;
                }
                if vf > *max_val {
                    *max_val = vf;
                }
            }
            i += 1;
        }
    }
}

// ============================================================================
// Public Predictor 2 & Integer Reconstructors
// ============================================================================

/// Reconstruct Predictor 2 (Horizontal 32-bit integer differencing) into planar `DecodedBand`s.
pub fn reconstruct_predictor2(
    raw: &[u8],
    tile_w: u32,
    tile_h: u32,
    bands_in_tile: usize,
    byte_order: ByteOrder,
    nodata: Option<f32>,
) -> Result<Vec<DecodedBand>, CodecError> {
    let (pixels, _, _) = validate_tile_buf(raw.len(), tile_w, tile_h, bands_in_tile, 4)?;
    let finite_nodata = nodata.filter(|v| !v.is_nan());
    let w = tile_w as usize;
    let h = tile_h as usize;

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if bands_in_tile == 1 && byte_order == ByteOrder::Little {
        let mut slab = AlignedF32Slab::new_uninit(pixels);
        // SAFETY: `simd128` enabled; `validate_tile_buf` verified `raw.len() >= pixels * 4`
        // and `slab.len() == pixels`.
        let stats = unsafe {
            reconstruct_predictor2_le_wasm(raw, tile_w, tile_h, slab.as_mut_slice(), finite_nodata)
        };
        return Ok(vec![DecodedBand {
            data: BandData::F32(slab),
            width: tile_w,
            height: tile_h,
            stats,
        }]);
    }

    #[cfg(target_arch = "aarch64")]
    if bands_in_tile == 1 && byte_order == ByteOrder::Little {
        let mut slab = AlignedF32Slab::new_uninit(pixels);
        // SAFETY: NEON is mandatory on `aarch64`; `validate_tile_buf` verified `raw.len() >= pixels * 4`
        // and `slab.len() == pixels`.
        let stats = unsafe {
            reconstruct_predictor2_le_neon(raw, tile_w, tile_h, slab.as_mut_slice(), finite_nodata)
        };
        return Ok(vec![DecodedBand {
            data: BandData::F32(slab),
            width: tile_w,
            height: tile_h,
            stats,
        }]);
    }

    #[cfg(target_arch = "x86_64")]
    if bands_in_tile == 1
        && byte_order == ByteOrder::Little
        && std::is_x86_feature_detected!("avx2")
    {
        let mut slab = AlignedF32Slab::new_uninit(pixels);
        // SAFETY: AVX2 availability verified above; `validate_tile_buf` verified `raw.len() >= pixels * 4`
        // and `slab.len() == pixels`.
        let stats = unsafe {
            reconstruct_predictor2_le_avx2(raw, tile_w, tile_h, slab.as_mut_slice(), finite_nodata)
        };
        return Ok(vec![DecodedBand {
            data: BandData::F32(slab),
            width: tile_w,
            height: tile_h,
            stats,
        }]);
    }

    let mut slabs: Vec<AlignedF32Slab> = (0..bands_in_tile)
        .map(|_| AlignedF32Slab::new_uninit(pixels))
        .collect();
    let mut any_valid = vec![false; bands_in_tile];
    let mut any_nodata = vec![false; bands_in_tile];
    let mut min_val = vec![f32::INFINITY; bands_in_tile];
    let mut max_val = vec![f32::NEG_INFINITY; bands_in_tile];

    let mut acc = vec![0u32; bands_in_tile];

    for y in 0..h {
        acc.fill(0);
        let row_off = y * w;
        for x in 0..w {
            for b in 0..bands_in_tile {
                let off = ((row_off + x) * bands_in_tile + b) * 4;
                let bytes = [raw[off], raw[off + 1], raw[off + 2], raw[off + 3]];
                let delta = match byte_order {
                    ByteOrder::Little => u32::from_le_bytes(bytes),
                    ByteOrder::Big => u32::from_be_bytes(bytes),
                };
                acc[b] = acc[b].wrapping_add(delta);
                let v_raw = f32::from_bits(acc[b]);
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

/// Reconstruct `uint16` Predictor 1 (None) or Predictor 2 (16-bit horizontal diff, Landsat C2)
/// directly into compact `BandData::U16` (2 bytes/pixel, 2× less cache RAM) with `BlockStats`.
pub fn reconstruct_u16(
    raw: &[u8],
    tile_w: u32,
    tile_h: u32,
    bands_in_tile: usize,
    byte_order: ByteOrder,
    horizontal_diff: bool,
    nodata: Option<f32>,
) -> Result<Vec<DecodedBand>, CodecError> {
    let (pixels, _, row_bytes) = validate_tile_buf(raw.len(), tile_w, tile_h, bands_in_tile, 2)?;
    let finite_nodata = nodata.filter(|v| !v.is_nan());
    let nd_u16 = finite_nodata.and_then(|nd| {
        if nd >= 0.0 && nd <= (u16::MAX as f32) && (nd as u16) as f32 == nd {
            Some(nd as u16)
        } else {
            None
        }
    });
    let w = tile_w as usize;
    let h = tile_h as usize;

    // Fast path: single-band little-endian u16 + Predictor 2 (Landsat Collection 2 & Sentinel-2!)
    #[cfg(target_arch = "aarch64")]
    if bands_in_tile == 1 && byte_order == ByteOrder::Little && horizontal_diff {
        let mut data = vec![0u16; pixels].into_boxed_slice();
        let mut any_valid = false;
        let mut any_nodata = false;
        let mut min_val = f32::INFINITY;
        let mut max_val = f32::NEG_INFINITY;
        for y in 0..h {
            // SAFETY: NEON is mandatory on `aarch64`; `row_bytes == w * 2`, so the row slice
            // has `>= w * 2` bytes matching `dst_u16.len() == w`.
            unsafe {
                u16_pred2_row_neon(
                    &raw[y * row_bytes..(y + 1) * row_bytes],
                    &mut data[y * w..(y + 1) * w],
                    nd_u16,
                    &mut any_valid,
                    &mut any_nodata,
                    &mut min_val,
                    &mut max_val,
                );
            }
        }
        return Ok(vec![DecodedBand {
            data: BandData::U16 {
                data,
                nodata: nd_u16,
            },
            width: tile_w,
            height: tile_h,
            stats: finalize_stats(any_valid, any_nodata, min_val, max_val),
        }]);
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if bands_in_tile == 1 && byte_order == ByteOrder::Little && horizontal_diff {
        let mut data = vec![0u16; pixels].into_boxed_slice();
        let mut any_valid = false;
        let mut any_nodata = false;
        let mut min_val = f32::INFINITY;
        let mut max_val = f32::NEG_INFINITY;
        for y in 0..h {
            // SAFETY: `simd128` enabled; `row_bytes == w * 2`, matching `dst_u16.len() == w`.
            unsafe {
                u16_pred2_row_wasm(
                    &raw[y * row_bytes..(y + 1) * row_bytes],
                    &mut data[y * w..(y + 1) * w],
                    nd_u16,
                    &mut any_valid,
                    &mut any_nodata,
                    &mut min_val,
                    &mut max_val,
                );
            }
        }
        return Ok(vec![DecodedBand {
            data: BandData::U16 {
                data,
                nodata: nd_u16,
            },
            width: tile_w,
            height: tile_h,
            stats: finalize_stats(any_valid, any_nodata, min_val, max_val),
        }]);
    }

    #[cfg(target_arch = "x86_64")]
    if bands_in_tile == 1
        && byte_order == ByteOrder::Little
        && horizontal_diff
        && std::is_x86_feature_detected!("avx2")
    {
        let mut data = vec![0u16; pixels].into_boxed_slice();
        let mut any_valid = false;
        let mut any_nodata = false;
        let mut min_val = f32::INFINITY;
        let mut max_val = f32::NEG_INFINITY;
        for y in 0..h {
            // SAFETY: AVX2 availability verified above; `row_bytes == w * 2`, so the row slice
            // has `>= w * 2` bytes matching `dst_u16.len() == w`.
            unsafe {
                u16_pred2_row_avx2(
                    &raw[y * row_bytes..(y + 1) * row_bytes],
                    &mut data[y * w..(y + 1) * w],
                    nd_u16,
                    &mut any_valid,
                    &mut any_nodata,
                    &mut min_val,
                    &mut max_val,
                );
            }
        }
        return Ok(vec![DecodedBand {
            data: BandData::U16 {
                data,
                nodata: nd_u16,
            },
            width: tile_w,
            height: tile_h,
            stats: finalize_stats(any_valid, any_nodata, min_val, max_val),
        }]);
    }
    let _ = row_bytes;

    // Fast path: 1-band Little-Endian Predictor 1 (`!horizontal_diff`) with integer min/max.
    if bands_in_tile == 1 && !horizontal_diff && matches!(byte_order, ByteOrder::Little) {
        let mut data = vec![0u16; pixels].into_boxed_slice();
        let mut any_valid = false;
        let mut any_nodata = false;
        let mut min_u = u16::MAX;
        let mut max_u = u16::MIN;
        if let Some(nd) = nd_u16 {
            for (dst, chunk) in data.iter_mut().zip(raw.chunks_exact(2)) {
                let v = u16::from_le_bytes([chunk[0], chunk[1]]);
                *dst = v;
                if v == nd {
                    any_nodata = true;
                } else {
                    any_valid = true;
                    if v < min_u {
                        min_u = v;
                    }
                    if v > max_u {
                        max_u = v;
                    }
                }
            }
        } else {
            for (dst, chunk) in data.iter_mut().zip(raw.chunks_exact(2)) {
                let v = u16::from_le_bytes([chunk[0], chunk[1]]);
                *dst = v;
                if v < min_u {
                    min_u = v;
                }
                if v > max_u {
                    max_u = v;
                }
            }
            any_valid = pixels > 0;
        }
        return Ok(vec![DecodedBand {
            data: BandData::U16 {
                data,
                nodata: nd_u16,
            },
            width: tile_w,
            height: tile_h,
            stats: finalize_stats(
                any_valid,
                any_nodata,
                if any_valid {
                    min_u as f32
                } else {
                    f32::INFINITY
                },
                if any_valid {
                    max_u as f32
                } else {
                    f32::NEG_INFINITY
                },
            ),
        }]);
    }

    // General path (Predictor 1, Big-Endian, or multi-band chunky u16) -> compact U16
    let mut slabs: Vec<Box<[u16]>> = (0..bands_in_tile)
        .map(|_| vec![0u16; pixels].into_boxed_slice())
        .collect();
    let mut any_valid = vec![false; bands_in_tile];
    let mut any_nodata = vec![false; bands_in_tile];
    let mut min_u = vec![u16::MAX; bands_in_tile];
    let mut max_u = vec![u16::MIN; bands_in_tile];
    let mut acc = vec![0u16; bands_in_tile];

    for y in 0..h {
        if horizontal_diff {
            acc.fill(0);
        }
        let row_off = y * w;
        for x in 0..w {
            for b in 0..bands_in_tile {
                let off = ((row_off + x) * bands_in_tile + b) * 2;
                let sample = match byte_order {
                    ByteOrder::Little => u16::from_le_bytes([raw[off], raw[off + 1]]),
                    ByteOrder::Big => u16::from_be_bytes([raw[off], raw[off + 1]]),
                };
                let val_u16 = if horizontal_diff {
                    acc[b] = acc[b].wrapping_add(sample);
                    acc[b]
                } else {
                    sample
                };
                slabs[b][row_off + x] = val_u16;
                if nd_u16 == Some(val_u16) {
                    any_nodata[b] = true;
                } else {
                    any_valid[b] = true;
                    if val_u16 < min_u[b] {
                        min_u[b] = val_u16;
                    }
                    if val_u16 > max_u[b] {
                        max_u[b] = val_u16;
                    }
                }
            }
        }
    }

    Ok(slabs
        .into_iter()
        .enumerate()
        .map(|(b, data)| DecodedBand {
            data: BandData::U16 {
                data,
                nodata: nd_u16,
            },
            width: tile_w,
            height: tile_h,
            stats: finalize_stats(
                any_valid[b],
                any_nodata[b],
                if any_valid[b] {
                    min_u[b] as f32
                } else {
                    f32::INFINITY
                },
                if any_valid[b] {
                    max_u[b] as f32
                } else {
                    f32::NEG_INFINITY
                },
            ),
        })
        .collect())
}

/// Zero-cost generic integer reconstructor (Predictor 1 or Predictor 2) into `BandData::F32`.
#[derive(Debug, Clone, Copy)]
struct IntTileSpec {
    tile_w: u32,
    tile_h: u32,
    bands_in_tile: usize,
    bytes_per_sample: usize,
    horizontal_diff: bool,
}

#[inline(always)]
fn reconstruct_int_to_f32<T: Copy + Default>(
    raw: &[u8],
    spec: IntTileSpec,
    nodata: Option<f32>,
    read_sample: impl Fn(&[u8], usize) -> T,
    wrapping_add: impl Fn(T, T) -> T,
    to_f32: impl Fn(T) -> f32,
) -> Result<Vec<DecodedBand>, CodecError> {
    let IntTileSpec {
        tile_w,
        tile_h,
        bands_in_tile,
        bytes_per_sample,
        horizontal_diff,
    } = spec;
    let (pixels, _, _) =
        validate_tile_buf(raw.len(), tile_w, tile_h, bands_in_tile, bytes_per_sample)?;
    let finite_nodata = nodata.filter(|v| !v.is_nan());
    let w = tile_w as usize;
    let h = tile_h as usize;

    let mut slabs: Vec<AlignedF32Slab> = (0..bands_in_tile)
        .map(|_| AlignedF32Slab::new_uninit(pixels))
        .collect();
    let mut any_valid = vec![false; bands_in_tile];
    let mut any_nodata = vec![false; bands_in_tile];
    let mut min_val = vec![f32::INFINITY; bands_in_tile];
    let mut max_val = vec![f32::NEG_INFINITY; bands_in_tile];
    let mut acc = vec![T::default(); bands_in_tile];

    for y in 0..h {
        if horizontal_diff {
            acc.fill(T::default());
        }
        let row_off = y * w;
        for x in 0..w {
            for b in 0..bands_in_tile {
                let idx = (row_off + x) * bands_in_tile + b;
                let sample = read_sample(raw, idx);
                let val = if horizontal_diff {
                    acc[b] = wrapping_add(acc[b], sample);
                    acc[b]
                } else {
                    sample
                };
                let (v, is_nd) = check_val(to_f32(val), finite_nodata);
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

/// Zero-cost generic integer reconstructor (Predictor 1 or Predictor 2) into `BandData::F64`.
#[inline(always)]
fn reconstruct_int_to_f64<T: Copy + Default>(
    raw: &[u8],
    spec: IntTileSpec,
    nodata: Option<f64>,
    read_sample: impl Fn(&[u8], usize) -> T,
    wrapping_add: impl Fn(T, T) -> T,
    to_f64: impl Fn(T) -> f64,
) -> Result<Vec<DecodedBand>, CodecError> {
    let IntTileSpec {
        tile_w,
        tile_h,
        bands_in_tile,
        bytes_per_sample,
        horizontal_diff,
    } = spec;
    let (pixels, _, _) =
        validate_tile_buf(raw.len(), tile_w, tile_h, bands_in_tile, bytes_per_sample)?;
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
    let mut acc = vec![T::default(); bands_in_tile];

    for y in 0..h {
        if horizontal_diff {
            acc.fill(T::default());
        }
        let row_off = y * w;
        for x in 0..w {
            for b in 0..bands_in_tile {
                let idx = (row_off + x) * bands_in_tile + b;
                let sample = read_sample(raw, idx);
                let val = if horizontal_diff {
                    acc[b] = wrapping_add(acc[b], sample);
                    acc[b]
                } else {
                    sample
                };
                let (v, is_nd) = check_val_f64(to_f64(val), finite_nodata);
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

/// Reconstruct `int16` Predictor 1 or Predictor 2 (SRTM / Copernicus DEMs, MODIS) -> `AlignedF32Slab`.
pub fn reconstruct_i16(
    raw: &[u8],
    tile_w: u32,
    tile_h: u32,
    bands_in_tile: usize,
    byte_order: ByteOrder,
    horizontal_diff: bool,
    nodata: Option<f32>,
) -> Result<Vec<DecodedBand>, CodecError> {
    reconstruct_int_to_f32(
        raw,
        IntTileSpec {
            tile_w,
            tile_h,
            bands_in_tile,
            bytes_per_sample: 2,
            horizontal_diff,
        },
        nodata,
        |buf, idx| {
            let off = idx * 2;
            match byte_order {
                ByteOrder::Little => i16::from_le_bytes([buf[off], buf[off + 1]]),
                ByteOrder::Big => i16::from_be_bytes([buf[off], buf[off + 1]]),
            }
        },
        i16::wrapping_add,
        |v| v as f32,
    )
}

/// Reconstruct `int8` Predictor 1 or Predictor 2 -> `AlignedF32Slab`.
pub fn reconstruct_i8(
    raw: &[u8],
    tile_w: u32,
    tile_h: u32,
    bands_in_tile: usize,
    horizontal_diff: bool,
    nodata: Option<f32>,
) -> Result<Vec<DecodedBand>, CodecError> {
    reconstruct_int_to_f32(
        raw,
        IntTileSpec {
            tile_w,
            tile_h,
            bands_in_tile,
            bytes_per_sample: 1,
            horizontal_diff,
        },
        nodata,
        |buf, idx| buf[idx] as i8,
        i8::wrapping_add,
        |v| v as f32,
    )
}

/// Reconstruct `uint32` or `int32` Predictor 1 or Predictor 2 -> `BandData::F64`.
pub fn reconstruct_int32(
    raw: &[u8],
    tile: super::ReconstructTileSpec,
    signed: bool,
    horizontal_diff: bool,
    nodata: Option<f64>,
) -> Result<Vec<DecodedBand>, CodecError> {
    let super::ReconstructTileSpec {
        tile_w,
        tile_h,
        bands_in_tile,
        byte_order,
    } = tile;
    reconstruct_int_to_f64(
        raw,
        IntTileSpec {
            tile_w,
            tile_h,
            bands_in_tile,
            bytes_per_sample: 4,
            horizontal_diff,
        },
        nodata,
        |buf, idx| {
            let off = idx * 4;
            let bytes = [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]];
            match byte_order {
                ByteOrder::Little => u32::from_le_bytes(bytes),
                ByteOrder::Big => u32::from_be_bytes(bytes),
            }
        },
        u32::wrapping_add,
        |bits| if signed { (bits as i32) as f64 } else { bits as f64 },
    )
}

/// Reconstruct 64-bit unsigned (`Uint64`) or signed (`Int64`) integer tiles into exact
/// `BandData::U64` / `BandData::I64`, supporting both `Predictor::None` and
/// `Predictor::HorizontalInt` with optional exact `i64`/`u64` nodata matching.
pub fn reconstruct_int64_exact(
    raw: &[u8],
    tile: super::ReconstructTileSpec,
    signed: bool,
    horizontal_diff: bool,
    nodata_i64: Option<i64>,
    nodata_u64: Option<u64>,
) -> Result<Vec<DecodedBand>, CodecError> {
    let super::ReconstructTileSpec {
        tile_w,
        tile_h,
        bands_in_tile,
        byte_order,
    } = tile;
    let (pixels, _, _) = validate_tile_buf(raw.len(), tile_w, tile_h, bands_in_tile, 8)?;
    let w = tile_w as usize;
    let h = tile_h as usize;
    let (chunks, _) = raw.as_chunks::<8>();
    let read_u64 = |idx: usize| -> u64 {
        let bytes = chunks[idx];
        match byte_order {
            ByteOrder::Little => u64::from_le_bytes(bytes),
            ByteOrder::Big => u64::from_be_bytes(bytes),
        }
    };

    if signed {
        let mut datas: Vec<Vec<i64>> = (0..bands_in_tile)
            .map(|_| vec![0i64; pixels])
            .collect();
        let mut any_valid = vec![false; bands_in_tile];
        let mut any_nodata = vec![false; bands_in_tile];
        let mut min_val = vec![i64::MAX; bands_in_tile];
        let mut max_val = vec![i64::MIN; bands_in_tile];
        let mut acc = vec![0u64; bands_in_tile];
        for row in 0..h {
            if horizontal_diff {
                acc.fill(0);
            }
            let row_px = row * w;
            for col in 0..w {
                let p = row_px + col;
                let base = p * bands_in_tile;
                for b in 0..bands_in_tile {
                    let bits = if horizontal_diff {
                        acc[b] = acc[b].wrapping_add(read_u64(base + b));
                        acc[b]
                    } else {
                        read_u64(base + b)
                    };
                    let v = bits as i64;
                    datas[b][p] = v;
                    if nodata_i64 == Some(v) {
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
        return Ok(datas
            .into_iter()
            .enumerate()
            .map(|(b, data)| DecodedBand {
                data: BandData::I64 {
                    data: data.into_boxed_slice(),
                    nodata: nodata_i64,
                    valid: None,
                },
                width: tile_w,
                height: tile_h,
                stats: crate::slab::BlockStats {
                    all_nodata: !any_valid[b],
                    no_nodata: !any_nodata[b],
                    min: if any_valid[b] {
                        (min_val[b] as f32).clamp(f32::MIN, f32::MAX)
                    } else {
                        f32::NAN
                    },
                    max: if any_valid[b] {
                        (max_val[b] as f32).clamp(f32::MIN, f32::MAX)
                    } else {
                        f32::NAN
                    },
                },
            })
            .collect());
    }

    let mut datas: Vec<Vec<u64>> = (0..bands_in_tile)
        .map(|_| vec![0u64; pixels])
        .collect();
    let mut any_valid = vec![false; bands_in_tile];
    let mut any_nodata = vec![false; bands_in_tile];
    let mut min_val = vec![u64::MAX; bands_in_tile];
    let mut max_val = vec![u64::MIN; bands_in_tile];
    let mut acc = vec![0u64; bands_in_tile];
    for row in 0..h {
        if horizontal_diff {
            acc.fill(0);
        }
        let row_px = row * w;
        for col in 0..w {
            let p = row_px + col;
            let base = p * bands_in_tile;
            for b in 0..bands_in_tile {
                let v = if horizontal_diff {
                    acc[b] = acc[b].wrapping_add(read_u64(base + b));
                    acc[b]
                } else {
                    read_u64(base + b)
                };
                datas[b][p] = v;
                if nodata_u64 == Some(v) {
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
    Ok(datas
        .into_iter()
        .enumerate()
        .map(|(b, data)| DecodedBand {
            data: BandData::U64 {
                data: data.into_boxed_slice(),
                nodata: nodata_u64,
                valid: None,
            },
            width: tile_w,
            height: tile_h,
            stats: crate::slab::BlockStats {
                all_nodata: !any_valid[b],
                no_nodata: !any_nodata[b],
                min: if any_valid[b] {
                    (min_val[b] as f32).clamp(f32::MIN, f32::MAX)
                } else {
                    f32::NAN
                },
                max: if any_valid[b] {
                    (max_val[b] as f32).clamp(f32::MIN, f32::MAX)
                } else {
                    f32::NAN
                },
            },
        })
        .collect())
}

/// Reconstruct 64-bit unsigned (`Uint64`) or signed (`Int64`) integer tiles into exact
/// `BandData::U64` / `BandData::I64`, supporting both `Predictor::None` and
/// `Predictor::HorizontalInt`.
pub fn reconstruct_int64(
    raw: &[u8],
    tile: super::ReconstructTileSpec,
    signed: bool,
    horizontal_diff: bool,
    nodata: Option<f64>,
) -> Result<Vec<DecodedBand>, CodecError> {
    let nodata_i64 = nodata.and_then(cogzilla_raster::exact_i64_from_f64);
    let nodata_u64 = nodata.and_then(cogzilla_raster::exact_u64_from_f64);
    reconstruct_int64_exact(raw, tile, signed, horizontal_diff, nodata_i64, nodata_u64)
}

/// Reconstruct complex signed integer tiles (`CInt16` when `!is_i32` -> `ComplexF32`,
/// `CInt32` when `is_i32` -> `ComplexF64`) across Predictor 1 (`None`) and component-strided
/// Predictor 2 (`HorizontalInt`, stride `2 * bands_in_tile`).
pub fn reconstruct_complex_int(
    raw: &[u8],
    tile: super::ReconstructTileSpec,
    is_i32: bool,
    horizontal_diff: bool,
    nodata_f64: Option<f64>,
) -> Result<Vec<DecodedBand>, CodecError> {
    let super::ReconstructTileSpec {
        tile_w,
        tile_h,
        bands_in_tile,
        byte_order,
    } = tile;
    let bytes_per_complex = if is_i32 { 8 } else { 4 };
    let (pixels, _, _) =
        validate_tile_buf(raw.len(), tile_w, tile_h, bands_in_tile, bytes_per_complex)?;
    let w = tile_w as usize;
    let h = tile_h as usize;
    let comp_stride = 2usize
        .checked_mul(bands_in_tile)
        .ok_or(CodecError::SizeMismatch {
            expected: usize::MAX,
            got: raw.len(),
        })?;

    if !is_i32 {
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
        let mut acc = vec![0i16; comp_stride];

        for y in 0..h {
            if horizontal_diff {
                acc.fill(0);
            }
            let row_off = y * w;
            for x in 0..w {
                for b in 0..bands_in_tile {
                    let c_re = b * 2;
                    let c_im = c_re + 1;
                    let off_re = ((row_off + x) * comp_stride + c_re) * 2;
                    let off_im = off_re + 2;
                    let d_re = match byte_order {
                        ByteOrder::Little => i16::from_le_bytes([raw[off_re], raw[off_re + 1]]),
                        ByteOrder::Big => i16::from_be_bytes([raw[off_re], raw[off_re + 1]]),
                    };
                    let d_im = match byte_order {
                        ByteOrder::Little => i16::from_le_bytes([raw[off_im], raw[off_im + 1]]),
                        ByteOrder::Big => i16::from_be_bytes([raw[off_im], raw[off_im + 1]]),
                    };
                    let (re_i, im_i) = if horizontal_diff {
                        acc[c_re] = acc[c_re].wrapping_add(d_re);
                        acc[c_im] = acc[c_im].wrapping_add(d_im);
                        (acc[c_re], acc[c_im])
                    } else {
                        (d_re, d_im)
                    };
                    let (re_v, im_v) = check_complex_f32(
                        re_i as f32,
                        im_i as f32,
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

    // CInt32 path (`BandData::ComplexF64`).
    let finite_nodata = nodata_f64.filter(|v| !v.is_nan());
    let mut re_slabs: Vec<Vec<f64>> = (0..bands_in_tile).map(|_| vec![0.0f64; pixels]).collect();
    let mut im_slabs: Vec<Vec<f64>> = (0..bands_in_tile).map(|_| vec![0.0f64; pixels]).collect();
    let mut any_valid = vec![false; bands_in_tile];
    let mut any_nodata = vec![false; bands_in_tile];
    let mut min_val = vec![f64::INFINITY; bands_in_tile];
    let mut max_val = vec![f64::NEG_INFINITY; bands_in_tile];
    let mut acc = vec![0i32; comp_stride];

    let (chunks, _) = raw.as_chunks::<4>();
    for y in 0..h {
        if horizontal_diff {
            acc.fill(0);
        }
        let row_off = y * w;
        for x in 0..w {
            for b in 0..bands_in_tile {
                let c_re = b * 2;
                let c_im = c_re + 1;
                let idx_re = (row_off + x) * comp_stride + c_re;
                let b_re = chunks[idx_re];
                let b_im = chunks[idx_re + 1];
                let d_re = match byte_order {
                    ByteOrder::Little => i32::from_le_bytes(b_re),
                    ByteOrder::Big => i32::from_be_bytes(b_re),
                };
                let d_im = match byte_order {
                    ByteOrder::Little => i32::from_le_bytes(b_im),
                    ByteOrder::Big => i32::from_be_bytes(b_im),
                };
                let (re_i, im_i) = if horizontal_diff {
                    acc[c_re] = acc[c_re].wrapping_add(d_re);
                    acc[c_im] = acc[c_im].wrapping_add(d_im);
                    (acc[c_re], acc[c_im])
                } else {
                    (d_re, d_im)
                };
                let (re_v, im_v) = check_complex_f64(
                    f64::from(re_i),
                    f64::from(im_i),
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

/// Reconstruct `uint8` Predictor 1 or Predictor 2 (Sentinel-2 TCI, visual RGB, masks) -> compact `BandData::U8` (1 B/px).
pub fn reconstruct_u8(
    raw: &[u8],
    tile_w: u32,
    tile_h: u32,
    bands_in_tile: usize,
    horizontal_diff: bool,
    nodata: Option<f32>,
) -> Result<Vec<DecodedBand>, CodecError> {
    let (pixels, _, _) = validate_tile_buf(raw.len(), tile_w, tile_h, bands_in_tile, 1)?;
    let finite_nodata = nodata.filter(|v| !v.is_nan());
    let nd_u8 = finite_nodata.and_then(|nd| {
        if nd >= 0.0 && nd <= (u8::MAX as f32) && (nd as u8) as f32 == nd {
            Some(nd as u8)
        } else {
            None
        }
    });
    let w = tile_w as usize;
    let h = tile_h as usize;

    // Zero-deinterleave fast path for chunky 3-band uint8 COGs (Sentinel-2 TCI, NAIP, JPEG/WebP RGB):
    // allocate a single shared Arc<[u8]> directly (undoing horizontal differencing in-place via
    // Arc::get_mut when enabled), eliminating a redundant 768 KiB Vec<u8> -> Arc<[u8]> copy!
    if bands_in_tile == 3 {
        let mut rgb: std::sync::Arc<[u8]> = std::sync::Arc::from(&raw[..pixels * 3]);
        let mut any_valid = [false; 3];
        let mut any_nodata = [false; 3];
        let mut min_u8 = [255u8; 3];
        let mut max_u8 = [0u8; 3];

        #[cfg(target_arch = "aarch64")]
        let handled = if let Some(slice) = std::sync::Arc::get_mut(&mut rgb) {
            let mut stats = Rgb3U8Stats {
                any_valid: &mut any_valid,
                any_nodata: &mut any_nodata,
                min_u8: &mut min_u8,
                max_u8: &mut max_u8,
            };
            // SAFETY: NEON is mandatory on `aarch64`; `slice.len() == pixels * 3 == w * h * 3`.
            unsafe {
                reconstruct_u8_rgb3_neon(slice, w, h, horizontal_diff, nd_u8, &mut stats);
            }
            true
        } else {
            false
        };

        #[cfg(target_arch = "x86_64")]
        let handled = if std::is_x86_feature_detected!("avx2")
            && let Some(slice) = std::sync::Arc::get_mut(&mut rgb)
        {
            let mut stats = Rgb3U8Stats {
                any_valid: &mut any_valid,
                any_nodata: &mut any_nodata,
                min_u8: &mut min_u8,
                max_u8: &mut max_u8,
            };
            // SAFETY: AVX2 availability verified above; `slice.len() == pixels * 3 == w * h * 3`.
            unsafe {
                reconstruct_u8_rgb3_avx2(slice, w, h, horizontal_diff, nd_u8, &mut stats);
            }
            true
        } else {
            false
        };

        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        let handled = if let Some(slice) = std::sync::Arc::get_mut(&mut rgb) {
            let mut stats = Rgb3U8Stats {
                any_valid: &mut any_valid,
                any_nodata: &mut any_nodata,
                min_u8: &mut min_u8,
                max_u8: &mut max_u8,
            };
            // SAFETY: `simd128` enabled; `slice.len() == pixels * 3 == w * h * 3`.
            unsafe {
                reconstruct_u8_rgb3_wasm(slice, w, h, horizontal_diff, nd_u8, &mut stats);
            }
            true
        } else {
            false
        };

        #[cfg(not(any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        let handled = false;

        if !handled {
            if horizontal_diff
                && let Some(slice) = std::sync::Arc::get_mut(&mut rgb)
            {
                for y in 0..h {
                    let row = &mut slice[y * w * 3..(y + 1) * w * 3];
                    let mut acc = [0u8; 3];
                    for px in row.chunks_exact_mut(3) {
                        acc[0] = acc[0].wrapping_add(px[0]);
                        acc[1] = acc[1].wrapping_add(px[1]);
                        acc[2] = acc[2].wrapping_add(px[2]);
                        px[0] = acc[0];
                        px[1] = acc[1];
                        px[2] = acc[2];
                    }
                }
            }

            if let Some(nd) = nd_u8 {
                for px in rgb.chunks_exact(3) {
                    for b in 0..3 {
                        let v = px[b];
                        if v == nd {
                            any_nodata[b] = true;
                        } else {
                            any_valid[b] = true;
                            if v < min_u8[b] {
                                min_u8[b] = v;
                            }
                            if v > max_u8[b] {
                                max_u8[b] = v;
                            }
                        }
                    }
                }
            } else {
                any_valid = [pixels > 0; 3];
                for px in rgb.chunks_exact(3) {
                    if px[0] < min_u8[0] {
                        min_u8[0] = px[0];
                    }
                    if px[0] > max_u8[0] {
                        max_u8[0] = px[0];
                    }
                    if px[1] < min_u8[1] {
                        min_u8[1] = px[1];
                    }
                    if px[1] > max_u8[1] {
                        max_u8[1] = px[1];
                    }
                    if px[2] < min_u8[2] {
                        min_u8[2] = px[2];
                    }
                    if px[2] > max_u8[2] {
                        max_u8[2] = px[2];
                    }
                }
            }
        }
        return Ok((0..3u8)
            .map(|b| {
                let bi = b as usize;
                DecodedBand {
                    data: BandData::RgbU8Channel {
                        rgb: rgb.clone(),
                        channel: b,
                        nodata: nd_u8,
                    },
                    width: tile_w,
                    height: tile_h,
                    stats: finalize_stats(
                        any_valid[bi],
                        any_nodata[bi],
                        if any_valid[bi] {
                            min_u8[bi] as f32
                        } else {
                            f32::INFINITY
                        },
                        if any_valid[bi] {
                            max_u8[bi] as f32
                        } else {
                            f32::NEG_INFINITY
                        },
                    ),
                }
            })
            .collect());
    }

    // Fast path: 1-band u8 (Predictor 1 & 2) using memcpy + SIMD prefix-sum + integer min/max.
    if bands_in_tile == 1 {
        let mut data: Box<[u8]> = Box::from(&raw[..pixels]);
        if horizontal_diff {
            for y in 0..h {
                let row = &mut data[y * w..(y + 1) * w];
                #[cfg(target_arch = "aarch64")]
                // SAFETY: NEON is mandatory on `aarch64`; `prefix_sum_stride1_neon` bounds all accesses to `row.len()`.
                unsafe {
                    prefix_sum_stride1_neon(row);
                }
                #[cfg(target_arch = "x86_64")]
                {
                    if is_x86_feature_detected!("avx2") {
                        // SAFETY: AVX2 availability verified above; `prefix_sum_stride1_avx2` bounds all accesses to `row.len()`.
                        unsafe {
                            prefix_sum_stride1_avx2(row);
                        }
                    } else {
                        let mut acc = 0u8;
                        for v in row.iter_mut() {
                            acc = acc.wrapping_add(*v);
                            *v = acc;
                        }
                    }
                }
                #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
                {
                    let mut acc = 0u8;
                    for v in row.iter_mut() {
                        acc = acc.wrapping_add(*v);
                        *v = acc;
                    }
                }
            }
        }
        let mut any_valid = false;
        let mut any_nodata = false;
        let mut min_u = u8::MAX;
        let mut max_u = u8::MIN;
        if let Some(nd) = nd_u8 {
            for &v in data.iter() {
                if v == nd {
                    any_nodata = true;
                } else {
                    any_valid = true;
                    if v < min_u {
                        min_u = v;
                    }
                    if v > max_u {
                        max_u = v;
                    }
                }
            }
        } else {
            for &v in data.iter() {
                if v < min_u {
                    min_u = v;
                }
                if v > max_u {
                    max_u = v;
                }
            }
            any_valid = pixels > 0;
        }
        return Ok(vec![DecodedBand {
            data: BandData::U8 {
                data,
                nodata: nd_u8,
            },
            width: tile_w,
            height: tile_h,
            stats: finalize_stats(
                any_valid,
                any_nodata,
                if any_valid {
                    min_u as f32
                } else {
                    f32::INFINITY
                },
                if any_valid {
                    max_u as f32
                } else {
                    f32::NEG_INFINITY
                },
            ),
        }]);
    }

    let mut slabs: Vec<Box<[u8]>> = (0..bands_in_tile)
        .map(|_| vec![0u8; pixels].into_boxed_slice())
        .collect();
    let mut any_valid = vec![false; bands_in_tile];
    let mut any_nodata = vec![false; bands_in_tile];
    let mut min_u = vec![u8::MAX; bands_in_tile];
    let mut max_u = vec![u8::MIN; bands_in_tile];
    let mut acc = vec![0u8; bands_in_tile];

    for y in 0..h {
        if horizontal_diff {
            acc.fill(0);
        }
        let row_off = y * w;
        for x in 0..w {
            for b in 0..bands_in_tile {
                let off = (row_off + x) * bands_in_tile + b;
                let sample = raw[off];
                let val_u8 = if horizontal_diff {
                    acc[b] = acc[b].wrapping_add(sample);
                    acc[b]
                } else {
                    sample
                };
                slabs[b][row_off + x] = val_u8;
                if nd_u8 == Some(val_u8) {
                    any_nodata[b] = true;
                } else {
                    any_valid[b] = true;
                    if val_u8 < min_u[b] {
                        min_u[b] = val_u8;
                    }
                    if val_u8 > max_u[b] {
                        max_u[b] = val_u8;
                    }
                }
            }
        }
    }

    Ok(slabs
        .into_iter()
        .enumerate()
        .map(|(b, data)| DecodedBand {
            data: BandData::U8 {
                data,
                nodata: nd_u8,
            },
            width: tile_w,
            height: tile_h,
            stats: finalize_stats(
                any_valid[b],
                any_nodata[b],
                if any_valid[b] {
                    min_u[b] as f32
                } else {
                    f32::INFINITY
                },
                if any_valid[b] {
                    max_u[b] as f32
                } else {
                    f32::NEG_INFINITY
                },
            ),
        })
        .collect())
}

// ============================================================================
// Forward Predictor 2 Encoders (NEON / AVX2 + Scalar)
// ============================================================================

/// In-place NEON forward horizontal differencing for stride-1 `u8` rows.
///
/// # Safety
/// Must be called on an `aarch64` target (NEON is mandatory).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn diff_u8_stride1_neon(row: &mut [u8]) {
    use std::arch::aarch64::*;
    let len = row.len();
    let ptr = row.as_mut_ptr();
    // SAFETY: NEON is mandatory on `aarch64`; pure register splat intrinsic.
    let mut prev = unsafe { vdupq_n_u8(0) };
    let mut i = 0usize;
    while i + 16 <= len {
        // SAFETY: `i + 16 <= len` guarantees 16 readable/writable bytes at `ptr.add(i)`;
        // `vld1q_u8`/`vst1q_u8` accept unaligned byte pointers.
        unsafe {
            let v = vld1q_u8(ptr.add(i));
            let shifted = vextq_u8::<15>(prev, v);
            vst1q_u8(ptr.add(i), vsubq_u8(v, shifted));
            prev = v;
        }
        i += 16;
    }
    if i < len {
        let mut prev_b = if i > 0 {
            // SAFETY: NEON is mandatory on `aarch64`; pure register lane extract intrinsic.
            unsafe { vgetq_lane_u8::<15>(prev) }
        } else {
            0
        };
        for b in &mut row[i..] {
            let orig = *b;
            *b = orig.wrapping_sub(prev_b);
            prev_b = orig;
        }
    }
}

/// In-place NEON forward horizontal differencing for stride-3 interleaved `u8` rows.
///
/// # Safety
/// Must be called on an `aarch64` target (NEON is mandatory).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn diff_u8_stride3_neon(row: &mut [u8]) {
    use std::arch::aarch64::*;
    let len = row.len();
    let ptr = row.as_mut_ptr();
    // SAFETY: NEON is mandatory on `aarch64`; pure register splat intrinsics.
    let mut p0 = unsafe { vdupq_n_u8(0) };
    // SAFETY: NEON is mandatory on `aarch64`; pure register splat intrinsic.
    let mut p1 = unsafe { vdupq_n_u8(0) };
    // SAFETY: NEON is mandatory on `aarch64`; pure register splat intrinsic.
    let mut p2 = unsafe { vdupq_n_u8(0) };
    let mut i = 0usize;
    while i + 48 <= len {
        // SAFETY: `i + 48 <= len` guarantees 48 readable/writable bytes at `ptr.add(i)`;
        // `vld3q_u8`/`vst3q_u8` accept unaligned byte pointers.
        unsafe {
            let mut v = vld3q_u8(ptr.add(i));
            let s0 = vextq_u8::<15>(p0, v.0);
            let s1 = vextq_u8::<15>(p1, v.1);
            let s2 = vextq_u8::<15>(p2, v.2);
            p0 = v.0;
            p1 = v.1;
            p2 = v.2;
            v.0 = vsubq_u8(v.0, s0);
            v.1 = vsubq_u8(v.1, s1);
            v.2 = vsubq_u8(v.2, s2);
            vst3q_u8(ptr.add(i), v);
        }
        i += 48;
    }
    if i < len {
        let mut prev = if i >= 3 {
            // SAFETY: NEON is mandatory on `aarch64`; pure register lane extract intrinsics.
            unsafe {
                [
                    vgetq_lane_u8::<15>(p0),
                    vgetq_lane_u8::<15>(p1),
                    vgetq_lane_u8::<15>(p2),
                ]
            }
        } else {
            [0u8; 3]
        };
        let mut idx = i;
        while idx + 3 <= len {
            for c in 0..3 {
                let orig = row[idx + c];
                row[idx + c] = orig.wrapping_sub(prev[c]);
                prev[c] = orig;
            }
            idx += 3;
        }
    }
}

/// In-place NEON forward horizontal differencing for stride-1 little-endian `u16` rows.
///
/// # Safety
/// Must be called on an `aarch64` target (NEON is mandatory).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn diff_u16_stride1_neon(row: &mut [u8]) {
    use std::arch::aarch64::*;
    let samples = row.len() / 2;
    let ptr = row.as_mut_ptr() as *mut u16;
    // SAFETY: NEON is mandatory on `aarch64`; pure register splat intrinsic.
    let mut prev = unsafe { vdupq_n_u16(0) };
    let mut i = 0usize;
    while i + 8 <= samples {
        // SAFETY: `i + 8 <= samples == row.len() / 2` guarantees 16 readable/writable bytes
        // at `ptr.add(i)`; `vld1q_u16`/`vst1q_u16` accept unaligned pointers on AArch64.
        unsafe {
            let v = vld1q_u16(ptr.add(i));
            let shifted = vextq_u16::<7>(prev, v);
            vst1q_u16(ptr.add(i), vsubq_u16(v, shifted));
            prev = v;
        }
        i += 8;
    }
    if i < samples {
        let mut prev_s = if i > 0 {
            // SAFETY: NEON is mandatory on `aarch64`; pure register lane extract intrinsic.
            unsafe { vgetq_lane_u16::<7>(prev) }
        } else {
            0
        };
        while i < samples {
            let off = i * 2;
            let orig = u16::from_le_bytes([row[off], row[off + 1]]);
            let diff = orig.wrapping_sub(prev_s).to_le_bytes();
            row[off] = diff[0];
            row[off + 1] = diff[1];
            prev_s = orig;
            i += 1;
        }
    }
}

/// In-place NEON forward horizontal differencing for stride-1 little-endian `u32` rows.
///
/// # Safety
/// Must be called on an `aarch64` target (NEON is mandatory).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn diff_u32_stride1_neon(row: &mut [u8]) {
    use std::arch::aarch64::*;
    let samples = row.len() / 4;
    let ptr = row.as_mut_ptr() as *mut u32;
    // SAFETY: NEON is mandatory on `aarch64`; pure register splat intrinsic.
    let mut prev = unsafe { vdupq_n_u32(0) };
    let mut i = 0usize;
    while i + 4 <= samples {
        // SAFETY: `i + 4 <= samples == row.len() / 4` guarantees 16 readable/writable bytes
        // at `ptr.add(i)`; `vld1q_u32`/`vst1q_u32` accept unaligned pointers on AArch64.
        unsafe {
            let v = vld1q_u32(ptr.add(i));
            let shifted = vextq_u32::<3>(prev, v);
            vst1q_u32(ptr.add(i), vsubq_u32(v, shifted));
            prev = v;
        }
        i += 4;
    }
    if i < samples {
        let mut prev_s = if i > 0 {
            // SAFETY: NEON is mandatory on `aarch64`; pure register lane extract intrinsic.
            unsafe { vgetq_lane_u32::<3>(prev) }
        } else {
            0
        };
        while i < samples {
            let off = i * 4;
            let orig = u32::from_le_bytes([row[off], row[off + 1], row[off + 2], row[off + 3]]);
            let diff = orig.wrapping_sub(prev_s).to_le_bytes();
            row[off..off + 4].copy_from_slice(&diff);
            prev_s = orig;
            i += 1;
        }
    }
}

/// In-place NEON forward horizontal differencing for stride-1 little-endian `u64` rows.
///
/// # Safety
/// Must be called on an `aarch64` target (NEON is mandatory).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn diff_u64_stride1_neon(row: &mut [u8]) {
    use std::arch::aarch64::*;
    let samples = row.len() / 8;
    let ptr = row.as_mut_ptr() as *mut u64;
    // SAFETY: NEON is mandatory on `aarch64`; pure register splat intrinsic.
    let mut prev = unsafe { vdupq_n_u64(0) };
    let mut i = 0usize;
    while i + 2 <= samples {
        // SAFETY: `i + 2 <= samples == row.len() / 8` guarantees 16 readable/writable bytes
        // at `ptr.add(i)`; `vld1q_u64`/`vst1q_u64` accept unaligned pointers on AArch64.
        unsafe {
            let v = vld1q_u64(ptr.add(i));
            let shifted = vextq_u64::<1>(prev, v);
            vst1q_u64(ptr.add(i), vsubq_u64(v, shifted));
            prev = v;
        }
        i += 2;
    }
    if i < samples {
        let mut prev_s = if i > 0 {
            // SAFETY: NEON is mandatory on `aarch64`; pure register lane extract intrinsic.
            unsafe { vgetq_lane_u64::<1>(prev) }
        } else {
            0
        };
        let (chunks, _) = row.as_chunks_mut::<8>();
        while i < chunks.len() {
            let orig = u64::from_le_bytes(chunks[i]);
            chunks[i] = orig.wrapping_sub(prev_s).to_le_bytes();
            prev_s = orig;
            i += 1;
        }
    }
}

/// In-place AVX2/SSSE3 forward horizontal differencing for stride-1 or stride-3 `u8` rows.
///
/// # Safety
/// Caller must verify `is_x86_feature_detected!("avx2")` and pass `stride` equal to `1` or `3`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn diff_u8_stride_1_or_3_avx2(row: &mut [u8], stride: usize) {
    use std::arch::x86_64::*;
    let len = row.len();
    let ptr = row.as_mut_ptr();
    let mut prev = _mm_setzero_si128();
    let mut i = 0usize;
    while i + 16 <= len {
        // SAFETY: `i + 16 <= len` guarantees 16 readable bytes at `ptr.add(i)` with unaligned load.
        let v = unsafe { _mm_loadu_si128(ptr.add(i) as *const __m128i) };
        let shifted = if stride == 1 {
            _mm_alignr_epi8::<15>(v, prev)
        } else {
            _mm_alignr_epi8::<13>(v, prev)
        };
        // SAFETY: `i + 16 <= len` guarantees 16 writable bytes at `ptr.add(i)` with unaligned store.
        unsafe { _mm_storeu_si128(ptr.add(i) as *mut __m128i, _mm_sub_epi8(v, shifted)) };
        prev = v;
        i += 16;
    }
    if i < len {
        let mut tail_prev = [0u8; 3];
        if i >= stride {
            let mut pbuf = [0u8; 16];
            // SAFETY: `pbuf` is a 16-byte stack array; `_mm_storeu_si128` allows unaligned stores.
            unsafe { _mm_storeu_si128(pbuf.as_mut_ptr() as *mut __m128i, prev) };
            for c in 0..stride {
                tail_prev[c] = pbuf[16 - stride + c];
            }
        }
        let mut idx = i;
        while idx < len {
            let lane = (idx - i) % stride;
            let orig = row[idx];
            row[idx] = orig.wrapping_sub(tail_prev[lane]);
            tail_prev[lane] = orig;
            idx += 1;
        }
    }
}

/// In-place AVX2/SSSE3 forward horizontal differencing for stride-1 little-endian `u16` rows.
///
/// # Safety
/// Caller must verify `is_x86_feature_detected!("avx2")`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn diff_u16_stride1_avx2(row: &mut [u8]) {
    use std::arch::x86_64::*;
    let samples = row.len() / 2;
    let ptr = row.as_mut_ptr();
    let mut prev = _mm_setzero_si128();
    let mut i = 0usize;
    while i + 8 <= samples {
        // SAFETY: `i + 8 <= samples == row.len() / 2` guarantees 16 readable bytes at `ptr.add(i * 2)`.
        let v = unsafe { _mm_loadu_si128(ptr.add(i * 2) as *const __m128i) };
        let shifted = _mm_alignr_epi8::<14>(v, prev);
        // SAFETY: `i + 8 <= samples == row.len() / 2` guarantees 16 writable bytes at `ptr.add(i * 2)`.
        unsafe { _mm_storeu_si128(ptr.add(i * 2) as *mut __m128i, _mm_sub_epi16(v, shifted)) };
        prev = v;
        i += 8;
    }
    if i < samples {
        let mut prev_s = if i > 0 {
            _mm_extract_epi16::<7>(prev) as u16
        } else {
            0
        };
        while i < samples {
            let off = i * 2;
            let orig = u16::from_le_bytes([row[off], row[off + 1]]);
            let diff = orig.wrapping_sub(prev_s).to_le_bytes();
            row[off] = diff[0];
            row[off + 1] = diff[1];
            prev_s = orig;
            i += 1;
        }
    }
}

/// In-place AVX2/SSSE3 forward horizontal differencing for stride-1 little-endian `u32` rows.
///
/// # Safety
/// Caller must verify `is_x86_feature_detected!("avx2")`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn diff_u32_stride1_avx2(row: &mut [u8]) {
    use std::arch::x86_64::*;
    let samples = row.len() / 4;
    let ptr = row.as_mut_ptr();
    let mut prev = _mm_setzero_si128();
    let mut i = 0usize;
    while i + 4 <= samples {
        // SAFETY: `i + 4 <= samples == row.len() / 4` guarantees 16 readable bytes at `ptr.add(i * 4)`.
        let v = unsafe { _mm_loadu_si128(ptr.add(i * 4) as *const __m128i) };
        let shifted = _mm_alignr_epi8::<12>(v, prev);
        // SAFETY: `i + 4 <= samples == row.len() / 4` guarantees 16 writable bytes at `ptr.add(i * 4)`.
        unsafe { _mm_storeu_si128(ptr.add(i * 4) as *mut __m128i, _mm_sub_epi32(v, shifted)) };
        prev = v;
        i += 4;
    }
    if i < samples {
        let mut prev_s = if i > 0 {
            _mm_extract_epi32::<3>(prev) as u32
        } else {
            0
        };
        while i < samples {
            let off = i * 4;
            let orig = u32::from_le_bytes([row[off], row[off + 1], row[off + 2], row[off + 3]]);
            let diff = orig.wrapping_sub(prev_s).to_le_bytes();
            row[off..off + 4].copy_from_slice(&diff);
            prev_s = orig;
            i += 1;
        }
    }
}

/// In-place AVX2/SSSE3 forward horizontal differencing for stride-1 little-endian `u64` rows.
///
/// # Safety
/// Caller must verify `is_x86_feature_detected!("avx2")`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn diff_u64_stride1_avx2(row: &mut [u8]) {
    use std::arch::x86_64::*;
    let samples = row.len() / 8;
    let ptr = row.as_mut_ptr();
    let mut prev = _mm_setzero_si128();
    let mut i = 0usize;
    while i + 2 <= samples {
        // SAFETY: `i + 2 <= samples == row.len() / 8` guarantees 16 readable bytes at `ptr.add(i * 8)`.
        let v = unsafe { _mm_loadu_si128(ptr.add(i * 8) as *const __m128i) };
        let shifted = _mm_alignr_epi8::<8>(v, prev);
        // SAFETY: `i + 2 <= samples == row.len() / 8` guarantees 16 writable bytes at `ptr.add(i * 8)`.
        unsafe { _mm_storeu_si128(ptr.add(i * 8) as *mut __m128i, _mm_sub_epi64(v, shifted)) };
        prev = v;
        i += 2;
    }
    if i < samples {
        let mut prev_s = if i > 0 {
            _mm_extract_epi64::<1>(prev) as u64
        } else {
            0
        };
        let (chunks, _) = row.as_chunks_mut::<8>();
        while i < chunks.len() {
            let orig = u64::from_le_bytes(chunks[i]);
            chunks[i] = orig.wrapping_sub(prev_s).to_le_bytes();
            prev_s = orig;
            i += 1;
        }
    }
}

#[inline(always)]
fn diff_u8_backward_scalar(row: &mut [u8], stride: usize) {
    for i in (stride..row.len()).rev() {
        row[i] = row[i].wrapping_sub(row[i - stride]);
    }
}

#[inline(always)]
fn diff_u16_backward_scalar(row: &mut [u8], stride: usize) {
    let samples = row.len() / 2;
    for i in (stride..samples).rev() {
        let off = i * 2;
        let prev_off = (i - stride) * 2;
        let a = u16::from_le_bytes([row[off], row[off + 1]]);
        let b = u16::from_le_bytes([row[prev_off], row[prev_off + 1]]);
        let d = a.wrapping_sub(b).to_le_bytes();
        row[off] = d[0];
        row[off + 1] = d[1];
    }
}

#[inline(always)]
fn diff_u32_backward_scalar(row: &mut [u8], stride: usize) {
    let samples = row.len() / 4;
    for i in (stride..samples).rev() {
        let off = i * 4;
        let prev_off = (i - stride) * 4;
        let a = u32::from_le_bytes([row[off], row[off + 1], row[off + 2], row[off + 3]]);
        let b = u32::from_le_bytes([
            row[prev_off],
            row[prev_off + 1],
            row[prev_off + 2],
            row[prev_off + 3],
        ]);
        let d = a.wrapping_sub(b).to_le_bytes();
        row[off..off + 4].copy_from_slice(&d);
    }
}

#[inline(always)]
fn diff_u64_backward_scalar(row: &mut [u8], stride: usize) {
    let (chunks, _) = row.as_chunks_mut::<8>();
    for i in (stride..chunks.len()).rev() {
        let a = u64::from_le_bytes(chunks[i]);
        let b = u64::from_le_bytes(chunks[i - stride]);
        chunks[i] = a.wrapping_sub(b).to_le_bytes();
    }
}

/// Apply TIFF Predictor 2 (horizontal sample-width wrapping differencing, little-endian)
/// in-place across each scanline of a tile/strip buffer.
///
/// `bytes_per_sample` must be `1`, `2`, `4`, or `8`, and `bands_in_tile` is the sample
/// stride within each scanline (`samples_per_pixel` for Chunky, `1` for Planar).
pub fn encode_predictor2_le(
    buf: &mut [u8],
    tile_w: u32,
    tile_h: u32,
    bands_in_tile: usize,
    bytes_per_sample: usize,
) -> Result<(), CodecError> {
    if !matches!(bytes_per_sample, 1 | 2 | 4 | 8) {
        return Err(CodecError::Unsupported(format!(
            "encode_predictor2_le: unsupported sample width {bytes_per_sample}"
        )));
    }
    if bands_in_tile < 1 {
        return Err(CodecError::Unsupported(
            "encode_predictor2_le: bands_in_tile must be >= 1".into(),
        ));
    }
    let (_, _, row_bytes) =
        validate_tile_buf(buf.len(), tile_w, tile_h, bands_in_tile, bytes_per_sample)?;
    if row_bytes == 0 || tile_h == 0 {
        return Ok(());
    }

    #[cfg(target_arch = "x86_64")]
    let has_avx2 = std::is_x86_feature_detected!("avx2");

    for y in 0..tile_h as usize {
        let row = &mut buf[y * row_bytes..(y + 1) * row_bytes];
        match (bytes_per_sample, bands_in_tile) {
            (1, 1) => {
                #[cfg(target_arch = "aarch64")]
                // SAFETY: NEON is mandatory on `aarch64`; `diff_u8_stride1_neon` bounds all accesses to `row.len()`.
                unsafe {
                    diff_u8_stride1_neon(row);
                }
                #[cfg(target_arch = "x86_64")]
                {
                    if has_avx2 {
                        // SAFETY: AVX2 availability verified above; stride is 1.
                        unsafe { diff_u8_stride_1_or_3_avx2(row, 1) };
                    } else {
                        diff_u8_backward_scalar(row, 1);
                    }
                }
                #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
                diff_u8_backward_scalar(row, 1);
            }
            (1, 3) => {
                #[cfg(target_arch = "aarch64")]
                // SAFETY: NEON is mandatory on `aarch64`; `diff_u8_stride3_neon` bounds all accesses to `row.len()`.
                unsafe {
                    diff_u8_stride3_neon(row);
                }
                #[cfg(target_arch = "x86_64")]
                {
                    if has_avx2 {
                        // SAFETY: AVX2 availability verified above; stride is 3.
                        unsafe { diff_u8_stride_1_or_3_avx2(row, 3) };
                    } else {
                        diff_u8_backward_scalar(row, 3);
                    }
                }
                #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
                diff_u8_backward_scalar(row, 3);
            }
            (1, s) => diff_u8_backward_scalar(row, s),
            (2, 1) => {
                #[cfg(target_arch = "aarch64")]
                // SAFETY: NEON is mandatory on `aarch64`; `diff_u16_stride1_neon` bounds all accesses to `row.len()`.
                unsafe {
                    diff_u16_stride1_neon(row);
                }
                #[cfg(target_arch = "x86_64")]
                {
                    if has_avx2 {
                        // SAFETY: AVX2 availability verified above; `diff_u16_stride1_avx2` bounds all accesses to `row.len()`.
                        unsafe { diff_u16_stride1_avx2(row) };
                    } else {
                        diff_u16_backward_scalar(row, 1);
                    }
                }
                #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
                diff_u16_backward_scalar(row, 1);
            }
            (2, s) => diff_u16_backward_scalar(row, s),
            (4, 1) => {
                #[cfg(target_arch = "aarch64")]
                // SAFETY: NEON is mandatory on `aarch64`; `diff_u32_stride1_neon` bounds all accesses to `row.len()`.
                unsafe {
                    diff_u32_stride1_neon(row);
                }
                #[cfg(target_arch = "x86_64")]
                {
                    if has_avx2 {
                        // SAFETY: AVX2 availability verified above; `diff_u32_stride1_avx2` bounds all accesses to `row.len()`.
                        unsafe { diff_u32_stride1_avx2(row) };
                    } else {
                        diff_u32_backward_scalar(row, 1);
                    }
                }
                #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
                diff_u32_backward_scalar(row, 1);
            }
            (4, s) => diff_u32_backward_scalar(row, s),
            (8, 1) => {
                #[cfg(target_arch = "aarch64")]
                // SAFETY: NEON is mandatory on `aarch64`; `diff_u64_stride1_neon` bounds all accesses to `row.len()`.
                unsafe {
                    diff_u64_stride1_neon(row);
                }
                #[cfg(target_arch = "x86_64")]
                {
                    if has_avx2 {
                        // SAFETY: AVX2 availability verified above; `diff_u64_stride1_avx2` bounds all accesses to `row.len()`.
                        unsafe { diff_u64_stride1_avx2(row) };
                    } else {
                        diff_u64_backward_scalar(row, 1);
                    }
                }
                #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
                diff_u64_backward_scalar(row, 1);
            }
            (8, s) => diff_u64_backward_scalar(row, s),
            _ => unreachable!(),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::predictor::ReconstructTileSpec;
    use crate::slab::BlockStats;

    fn assert_stats_eq(got: BlockStats, exp: BlockStats, ctx: &str) {
        assert_eq!(got.all_nodata, exp.all_nodata, "all_nodata mismatch: {ctx}");
        assert_eq!(got.no_nodata, exp.no_nodata, "no_nodata mismatch: {ctx}");
        assert_eq!(got.min.to_bits(), exp.min.to_bits(), "min mismatch: {ctx}");
        assert_eq!(got.max.to_bits(), exp.max.to_bits(), "max mismatch: {ctx}");
    }

    fn scalar_pred2_f32_le(
        raw: &[u8],
        w: usize,
        h: usize,
        finite_nodata: Option<f32>,
    ) -> (Vec<f32>, BlockStats) {
        let mut dst = vec![0.0f32; w * h];
        let mut any_valid = false;
        let mut any_nodata = false;
        let mut min_val = f32::INFINITY;
        let mut max_val = f32::NEG_INFINITY;
        for y in 0..h {
            let mut acc = 0u32;
            for x in 0..w {
                let off = (y * w + x) * 4;
                let delta = u32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
                acc = acc.wrapping_add(delta);
                let (v, is_nd) = check_val(f32::from_bits(acc), finite_nodata);
                dst[y * w + x] = v;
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
        (dst, finalize_stats(any_valid, any_nodata, min_val, max_val))
    }

    fn scalar_u16_pred2_row(src_u16: &[u8], w: usize, nd_u16: Option<u16>) -> (Vec<u16>, BlockStats) {
        let mut dst = vec![0u16; w];
        let mut acc = 0u16;
        let mut any_valid = false;
        let mut any_nodata = false;
        let mut min_val = f32::INFINITY;
        let mut max_val = f32::NEG_INFINITY;
        for i in 0..w {
            let off = i * 2;
            acc = acc.wrapping_add(u16::from_le_bytes([src_u16[off], src_u16[off + 1]]));
            dst[i] = acc;
            if nd_u16 == Some(acc) {
                any_nodata = true;
            } else {
                any_valid = true;
                let vf = acc as f32;
                if vf < min_val {
                    min_val = vf;
                }
                if vf > max_val {
                    max_val = vf;
                }
            }
        }
        (dst, finalize_stats(any_valid, any_nodata, min_val, max_val))
    }

    fn scalar_u8_rgb3(
        src: &[u8],
        w: usize,
        h: usize,
        horizontal_diff: bool,
        nd_u8: Option<u8>,
    ) -> (Vec<u8>, [BlockStats; 3]) {
        let mut buf = src.to_vec();
        if horizontal_diff {
            for y in 0..h {
                let row = &mut buf[y * w * 3..(y + 1) * w * 3];
                let mut acc = [0u8; 3];
                for px in row.chunks_exact_mut(3) {
                    for b in 0..3 {
                        acc[b] = acc[b].wrapping_add(px[b]);
                        px[b] = acc[b];
                    }
                }
            }
        }
        let mut any_valid = [false; 3];
        let mut any_nodata = [false; 3];
        let mut min_u8 = [255u8; 3];
        let mut max_u8 = [0u8; 3];
        for px in buf.chunks_exact(3) {
            for b in 0..3 {
                if nd_u8 == Some(px[b]) {
                    any_nodata[b] = true;
                } else {
                    any_valid[b] = true;
                    min_u8[b] = min_u8[b].min(px[b]);
                    max_u8[b] = max_u8[b].max(px[b]);
                }
            }
        }
        let stats = std::array::from_fn(|b| {
            finalize_stats(
                any_valid[b],
                any_nodata[b],
                if any_valid[b] { min_u8[b] as f32 } else { f32::INFINITY },
                if any_valid[b] { max_u8[b] as f32 } else { f32::NEG_INFINITY },
            )
        });
        (buf, stats)
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_forward_diff_kernels_match_scalar_across_lengths_and_tails() {
        for len in [0usize, 1, 2, 15, 16, 17, 31, 32, 33, 65] {
            let input: Vec<u8> = (0..len)
                .map(|i| ((i.wrapping_mul(67) ^ (i >> 2) ^ 0xA5) & 0xFF) as u8)
                .collect();
            let mut scalar = input.clone();
            let mut simd = input;
            diff_u8_backward_scalar(&mut scalar, 1);
            // SAFETY: NEON is mandatory on `aarch64`.
            unsafe { diff_u8_stride1_neon(&mut simd) };
            assert_eq!(simd, scalar, "diff_u8_stride1_neon len={len}");
        }

        for w in [0usize, 1, 2, 15, 16, 17, 31, 32, 33, 65] {
            let input: Vec<u8> = (0..w * 3)
                .map(|i| ((i.wrapping_mul(41) ^ (i >> 1) ^ 0x3C) & 0xFF) as u8)
                .collect();
            let mut scalar = input.clone();
            let mut simd = input;
            diff_u8_backward_scalar(&mut scalar, 3);
            // SAFETY: NEON is mandatory on `aarch64`.
            unsafe { diff_u8_stride3_neon(&mut simd) };
            assert_eq!(simd, scalar, "diff_u8_stride3_neon w={w}");
        }

        for samples in [0usize, 1, 7, 8, 9, 15, 16, 17, 33] {
            let input: Vec<u8> = (0..samples)
                .flat_map(|i| ((i.wrapping_mul(997) ^ (i << 5)) as u16).to_le_bytes())
                .collect();
            let mut scalar = input.clone();
            let mut simd = input;
            diff_u16_backward_scalar(&mut scalar, 1);
            // SAFETY: NEON is mandatory on `aarch64`.
            unsafe { diff_u16_stride1_neon(&mut simd) };
            assert_eq!(simd, scalar, "diff_u16_stride1_neon samples={samples}");
        }

        for samples in [0usize, 1, 3, 4, 5, 8, 9, 17] {
            let input: Vec<u8> = (0..samples)
                .flat_map(|i| ((i as u32).wrapping_mul(2654435761)).to_le_bytes())
                .collect();
            let mut scalar = input.clone();
            let mut simd = input;
            diff_u32_backward_scalar(&mut scalar, 1);
            // SAFETY: NEON is mandatory on `aarch64`.
            unsafe { diff_u32_stride1_neon(&mut simd) };
            assert_eq!(simd, scalar, "diff_u32_stride1_neon samples={samples}");
        }

        for samples in [0usize, 1, 2, 3, 4, 5, 9] {
            let input: Vec<u8> = (0..samples)
                .flat_map(|i| ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)).to_le_bytes())
                .collect();
            let mut scalar = input.clone();
            let mut simd = input;
            diff_u64_backward_scalar(&mut scalar, 1);
            // SAFETY: NEON is mandatory on `aarch64`.
            unsafe { diff_u64_stride1_neon(&mut simd) };
            assert_eq!(simd, scalar, "diff_u64_stride1_neon samples={samples}");
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_forward_diff_kernels_match_scalar_across_lengths_and_tails() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        for len in [0usize, 1, 2, 15, 16, 17, 31, 32, 33, 65] {
            let input: Vec<u8> = (0..len)
                .map(|i| ((i.wrapping_mul(67) ^ (i >> 2) ^ 0xA5) & 0xFF) as u8)
                .collect();
            let mut scalar = input.clone();
            let mut simd = input;
            diff_u8_backward_scalar(&mut scalar, 1);
            // SAFETY: AVX2 availability verified above; stride is 1.
            unsafe { diff_u8_stride_1_or_3_avx2(&mut simd, 1) };
            assert_eq!(simd, scalar, "diff_u8_stride1_avx2 len={len}");
        }

        for w in [0usize, 1, 2, 5, 6, 15, 16, 17, 33] {
            let input: Vec<u8> = (0..w * 3)
                .map(|i| ((i.wrapping_mul(41) ^ (i >> 1) ^ 0x3C) & 0xFF) as u8)
                .collect();
            let mut scalar = input.clone();
            let mut simd = input;
            diff_u8_backward_scalar(&mut scalar, 3);
            // SAFETY: AVX2 availability verified above; stride is 3.
            unsafe { diff_u8_stride_1_or_3_avx2(&mut simd, 3) };
            assert_eq!(simd, scalar, "diff_u8_stride3_avx2 w={w}");
        }

        for samples in [0usize, 1, 7, 8, 9, 15, 16, 17, 33] {
            let input: Vec<u8> = (0..samples)
                .flat_map(|i| ((i.wrapping_mul(997) ^ (i << 5)) as u16).to_le_bytes())
                .collect();
            let mut scalar = input.clone();
            let mut simd = input;
            diff_u16_backward_scalar(&mut scalar, 1);
            // SAFETY: AVX2 availability verified above.
            unsafe { diff_u16_stride1_avx2(&mut simd) };
            assert_eq!(simd, scalar, "diff_u16_stride1_avx2 samples={samples}");
        }

        for samples in [0usize, 1, 3, 4, 5, 8, 9, 17] {
            let input: Vec<u8> = (0..samples)
                .flat_map(|i| ((i as u32).wrapping_mul(2654435761)).to_le_bytes())
                .collect();
            let mut scalar = input.clone();
            let mut simd = input;
            diff_u32_backward_scalar(&mut scalar, 1);
            // SAFETY: AVX2 availability verified above.
            unsafe { diff_u32_stride1_avx2(&mut simd) };
            assert_eq!(simd, scalar, "diff_u32_stride1_avx2 samples={samples}");
        }

        for samples in [0usize, 1, 2, 3, 4, 5, 9] {
            let input: Vec<u8> = (0..samples)
                .flat_map(|i| ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)).to_le_bytes())
                .collect();
            let mut scalar = input.clone();
            let mut simd = input;
            diff_u64_backward_scalar(&mut scalar, 1);
            // SAFETY: AVX2 availability verified above.
            unsafe { diff_u64_stride1_avx2(&mut simd) };
            assert_eq!(simd, scalar, "diff_u64_stride1_avx2 samples={samples}");
        }
    }

    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    #[test]
    fn simd_reconstruct_kernels_match_scalar_across_widths_and_nodata() {
        #[cfg(target_arch = "x86_64")]
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }

        // 1. f32 Predictor 2 LE SIMD kernel vs scalar
        for &w in &[1u32, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33] {
            let h = 3u32;
            let pixels = (w * h) as usize;
            let vals: Vec<f32> = (0..pixels)
                .map(|i| match i % 11 {
                    0 => -9999.0,
                    3 => f32::NAN,
                    5 => f32::INFINITY,
                    7 => f32::NEG_INFINITY,
                    9 => -0.0,
                    _ => (i as f32) * 0.75 - 20.5,
                })
                .collect();
            let mut raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            encode_predictor2_le(&mut raw, w, h, 1, 4).unwrap();

            for nd in [None, Some(-9999.0f32), Some(0.0f32)] {
                let (exp_dst, exp_stats) = scalar_pred2_f32_le(&raw, w as usize, h as usize, nd);
                let mut got_dst = vec![0.0f32; pixels];
                #[cfg(target_arch = "aarch64")]
                // SAFETY: NEON is mandatory on `aarch64`; buffer sizes match `w * h`.
                let got_stats = unsafe {
                    reconstruct_predictor2_le_neon(&raw, w, h, &mut got_dst, nd)
                };
                #[cfg(target_arch = "x86_64")]
                // SAFETY: AVX2 verified above; buffer sizes match `w * h`.
                let got_stats = unsafe {
                    reconstruct_predictor2_le_avx2(&raw, w, h, &mut got_dst, nd)
                };
                for p in 0..pixels {
                    if exp_dst[p].is_nan() {
                        assert!(got_dst[p].is_nan(), "f32 SIMD NaN w={w} nd={nd:?} p={p}");
                    } else {
                        assert_eq!(
                            got_dst[p].to_bits(),
                            exp_dst[p].to_bits(),
                            "f32 SIMD bits w={w} nd={nd:?} p={p}"
                        );
                    }
                }
                assert_stats_eq(got_stats, exp_stats, &format!("f32 SIMD w={w} nd={nd:?}"));
            }
        }

        // 2. u16 Predictor 2 LE row SIMD kernel vs scalar (including wrapping & all-nodata)
        for &w in &[1usize, 7, 8, 9, 15, 16, 17, 33] {
            let vals: Vec<u16> = (0..w)
                .map(|i| match i % 7 {
                    0 => 0,
                    3 => u16::MAX,
                    _ => (i.wrapping_mul(4093) & 0xFFFF) as u16,
                })
                .collect();
            let mut raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            encode_predictor2_le(&mut raw, w as u32, 1, 1, 2).unwrap();

            for nd in [None, Some(0u16), Some(u16::MAX)] {
                let (exp_dst, exp_stats) = scalar_u16_pred2_row(&raw, w, nd);
                let mut got_dst = vec![0u16; w];
                let mut av = false;
                let mut an = false;
                let mut mn = f32::INFINITY;
                let mut mx = f32::NEG_INFINITY;
                #[cfg(target_arch = "aarch64")]
                // SAFETY: NEON is mandatory on `aarch64`; `raw.len() == w * 2`.
                unsafe {
                    u16_pred2_row_neon(&raw, &mut got_dst, nd, &mut av, &mut an, &mut mn, &mut mx);
                }
                #[cfg(target_arch = "x86_64")]
                // SAFETY: AVX2 verified above; `raw.len() == w * 2`.
                unsafe {
                    u16_pred2_row_avx2(&raw, &mut got_dst, nd, &mut av, &mut an, &mut mn, &mut mx);
                }
                assert_eq!(got_dst, exp_dst, "u16 SIMD w={w} nd={nd:?}");
                assert_stats_eq(
                    finalize_stats(av, an, mn, mx),
                    exp_stats,
                    &format!("u16 SIMD w={w} nd={nd:?}"),
                );
            }
        }

        // 3. RGB3 u8 SIMD kernel vs scalar with mixed per-band nodata states
        for &w in &[1usize, 3, 4, 5, 15, 16, 17, 33] {
            let h = 2usize;
            // Band 0: all nodata (255), Band 1: mixed (some 255, some valid), Band 2: all valid
            let mut orig = vec![0u8; w * h * 3];
            for p in 0..w * h {
                orig[p * 3] = 255;
                orig[p * 3 + 1] = if p % 3 == 0 { 255 } else { ((p * 17) % 250) as u8 };
                orig[p * 3 + 2] = ((p * 29 + 5) % 250) as u8;
            }
            for horiz in [false, true] {
                let mut raw = orig.clone();
                if horiz {
                    encode_predictor2_le(&mut raw, w as u32, h as u32, 3, 1).unwrap();
                }
                for nd in [None, Some(255u8)] {
                    let (exp_buf, exp_stats) = scalar_u8_rgb3(&raw, w, h, horiz, nd);
                    let mut got_buf = raw.clone();
                    let mut av = [false; 3];
                    let mut an = [false; 3];
                    let mut mn = [255u8; 3];
                    let mut mx = [0u8; 3];
                    let mut stats = Rgb3U8Stats {
                        any_valid: &mut av,
                        any_nodata: &mut an,
                        min_u8: &mut mn,
                        max_u8: &mut mx,
                    };
                    #[cfg(target_arch = "aarch64")]
                    // SAFETY: NEON is mandatory on `aarch64`; `got_buf.len() == w * h * 3`.
                    unsafe {
                        reconstruct_u8_rgb3_neon(&mut got_buf, w, h, horiz, nd, &mut stats);
                    }
                    #[cfg(target_arch = "x86_64")]
                    // SAFETY: AVX2 verified above; `got_buf.len() == w * h * 3`.
                    unsafe {
                        reconstruct_u8_rgb3_avx2(&mut got_buf, w, h, horiz, nd, &mut stats);
                    }
                    assert_eq!(got_buf, exp_buf, "rgb3 SIMD w={w} horiz={horiz} nd={nd:?}");
                    for b in 0..3 {
                        let got_st = finalize_stats(
                            av[b],
                            an[b],
                            if av[b] { mn[b] as f32 } else { f32::INFINITY },
                            if av[b] { mx[b] as f32 } else { f32::NEG_INFINITY },
                        );
                        assert_stats_eq(
                            got_st,
                            exp_stats[b],
                            &format!("rgb3 SIMD stats w={w} horiz={horiz} nd={nd:?} b={b}"),
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn reconstruct_predictor2_handles_le_be_special_floats_nodata_and_all_nodata() {
        let w = 9u32;
        let h = 2u32;
        let pixels = (w * h) as usize;
        // Band 0: all nodata (-9999.0); Band 1: special floats + valid; Band 2: NaN + valid
        let mut target = vec![0.0f32; pixels * 3];
        for p in 0..pixels {
            target[p * 3] = -9999.0;
            target[p * 3 + 1] = match p {
                0 => -0.0,
                1 => f32::INFINITY,
                2 => f32::NEG_INFINITY,
                3 => f32::from_bits(1),
                4 => -9999.0,
                _ => (p as f32) * 1.5 - 5.0,
            };
            target[p * 3 + 2] = if p % 2 == 0 { f32::NAN } else { (p as f32) * 2.0 };
        }

        let mut delta_u32: Vec<u32> = target.iter().map(|v| v.to_bits()).collect();
        for row in delta_u32.chunks_exact_mut((w as usize) * 3) {
            for i in (3..row.len()).rev() {
                row[i] = row[i].wrapping_sub(row[i - 3]);
            }
        }

        for bo in [ByteOrder::Little, ByteOrder::Big] {
            let raw: Vec<u8> = delta_u32
                .iter()
                .flat_map(|v| match bo {
                    ByteOrder::Little => v.to_le_bytes(),
                    ByteOrder::Big => v.to_be_bytes(),
                })
                .collect();

            let bands = reconstruct_predictor2(&raw, w, h, 3, bo, Some(-9999.0)).unwrap();
            assert_eq!(bands.len(), 3);
            assert_stats_eq(bands[0].stats, BlockStats::ALL_NODATA, "pred2 band 0 all_nodata");
            assert!(bands[0].data.get_f32(0).is_nan());

            assert!(!bands[1].stats.all_nodata);
            assert!(!bands[1].stats.no_nodata);
            assert_eq!(bands[1].stats.min, f32::NEG_INFINITY);
            assert_eq!(bands[1].stats.max, f32::INFINITY);
            assert_eq!(bands[1].data.get_f32(0).to_bits(), (-0.0f32).to_bits());
            assert_eq!(bands[1].data.get_f32(3).to_bits(), 1u32);
            assert!(bands[1].data.get_f32(4).is_nan());

            assert!(!bands[2].stats.all_nodata);
            assert!(!bands[2].stats.no_nodata);
            assert_eq!(bands[2].stats.min, 2.0);
            assert_eq!(bands[2].stats.max, 34.0);
        }

        // Single-band all-nodata tile (exercises SIMD path on LE)
        let mut all_nd: Vec<u8> = vec![-9999.0f32; pixels]
            .into_iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        encode_predictor2_le(&mut all_nd, w, h, 1, 4).unwrap();
        let b_nd = reconstruct_predictor2(&all_nd, w, h, 1, ByteOrder::Little, Some(-9999.0)).unwrap();
        assert_stats_eq(b_nd[0].stats, BlockStats::ALL_NODATA, "pred2 1-band all_nodata");

        // NaN nodata parameter is treated as "no finite nodata" (only NaN samples are nodata)
        let b_nan_nd = reconstruct_predictor2(&all_nd, w, h, 1, ByteOrder::Little, Some(f32::NAN)).unwrap();
        assert!(!b_nan_nd[0].stats.all_nodata);
        assert!(b_nan_nd[0].stats.no_nodata);
        assert_eq!(b_nan_nd[0].stats.min, -9999.0);
        assert_eq!(b_nan_nd[0].stats.max, -9999.0);
    }

    #[test]
    fn reconstruct_u8_and_u16_ignore_non_integer_or_out_of_range_nodata_and_compute_stats() {
        // u8: 1-band and 4-band with out-of-range / fractional nodata
        let raw_u8 = vec![0u8, 10, 200, 255, 1, 2, 3, 4];
        for bad_nd in [Some(-1.0f32), Some(256.0), Some(1.5), Some(f32::NAN)] {
            let b1 = reconstruct_u8(&raw_u8, 4, 2, 1, false, bad_nd).unwrap();
            assert!(matches!(b1[0].data, BandData::U8 { nodata: None, .. }));
            assert!(b1[0].stats.no_nodata);
            assert_eq!(b1[0].stats.min, 0.0);
            assert_eq!(b1[0].stats.max, 255.0);
        }

        // u8 1-band all-nodata
        let all_zero = vec![0u8; 20];
        let b_all_nd = reconstruct_u8(&all_zero, 10, 2, 1, true, Some(0.0)).unwrap();
        assert_stats_eq(b_all_nd[0].stats, BlockStats::ALL_NODATA, "u8 1-band all_nodata");

        // u16: 1-band LE Predictor 1 fast path with nodata & all-nodata
        let vals_u16: [u16; 6] = [0, 500, 65535, 0, 1234, 42];
        let raw_u16: Vec<u8> = vals_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
        let b16 = reconstruct_u16(&raw_u16, 3, 2, 1, ByteOrder::Little, false, Some(0.0)).unwrap();
        assert!(!b16[0].stats.all_nodata);
        assert!(!b16[0].stats.no_nodata);
        assert_eq!(b16[0].stats.min, 42.0);
        assert_eq!(b16[0].stats.max, 65535.0);

        for bad_nd in [Some(-1.0f32), Some(65536.0), Some(12.25), Some(f32::NAN)] {
            let b16_bad = reconstruct_u16(&raw_u16, 3, 2, 1, ByteOrder::Little, false, bad_nd).unwrap();
            assert!(matches!(b16_bad[0].data, BandData::U16 { nodata: None, .. }));
            assert!(b16_bad[0].stats.no_nodata);
            assert_eq!(b16_bad[0].stats.min, 0.0);
            assert_eq!(b16_bad[0].stats.max, 65535.0);
        }

        // u16 2-band Big-Endian with wrapping horizontal diff and independent band stats
        let b0_vals: [u16; 4] = [65530, 5, 10, 65535];
        let b1_vals: [u16; 4] = [0, 0, 0, 0];
        let mut raw_be = Vec::new();
        for y in 0..2 {
            let mut prev = [0u16; 2];
            for x in 0..2 {
                let p = y * 2 + x;
                for (b, val) in [b0_vals[p], b1_vals[p]].into_iter().enumerate() {
                    let d = val.wrapping_sub(prev[b]);
                    raw_be.extend_from_slice(&d.to_be_bytes());
                    prev[b] = val;
                }
            }
        }
        let b16_be = reconstruct_u16(&raw_be, 2, 2, 2, ByteOrder::Big, true, Some(0.0)).unwrap();
        assert!(b16_be[0].stats.no_nodata);
        assert_eq!(b16_be[0].stats.min, 5.0);
        assert_eq!(b16_be[0].stats.max, 65535.0);
        assert_stats_eq(b16_be[1].stats, BlockStats::ALL_NODATA, "u16 BE band 1 all_nodata");
    }

    #[test]
    fn reconstruct_i8_i16_int32_int64_wrapping_le_be_and_nodata() {
        // i8 wrapping across i8::MAX -> i8::MIN with nodata = -128
        let i8_vals: [i8; 6] = [120, -128, 127, -128, -50, 50];
        let mut enc_i8: Vec<u8> = i8_vals.iter().map(|&v| v as u8).collect();
        encode_predictor2_le(&mut enc_i8, 3, 2, 1, 1).unwrap();
        let b_i8 = reconstruct_i8(&enc_i8, 3, 2, 1, true, Some(-128.0)).unwrap();
        assert_eq!(b_i8[0].data.get_f32(0), 120.0);
        assert!(b_i8[0].data.get_f32(1).is_nan());
        assert_eq!(b_i8[0].data.get_f32(2), 127.0);
        assert!(b_i8[0].data.get_f32(3).is_nan());
        assert_eq!(b_i8[0].data.get_f32(4), -50.0);
        assert_eq!(b_i8[0].data.get_f32(5), 50.0);
        assert_eq!(b_i8[0].stats.min, -50.0);
        assert_eq!(b_i8[0].stats.max, 127.0);
        assert!(!b_i8[0].stats.no_nodata);

        // i16 wrapping across i16::MIN/MAX with nodata = -32768
        let i16_vals: [i16; 4] = [32760, -32768, -100, 32767];
        let mut enc_i16: Vec<u8> = i16_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        encode_predictor2_le(&mut enc_i16, 2, 2, 1, 2).unwrap();
        let b_i16 = reconstruct_i16(&enc_i16, 2, 2, 1, ByteOrder::Little, true, Some(-32768.0)).unwrap();
        assert_eq!(b_i16[0].data.get_f32(0), 32760.0);
        assert!(b_i16[0].data.get_f32(1).is_nan());
        assert_eq!(b_i16[0].data.get_f32(2), -100.0);
        assert_eq!(b_i16[0].data.get_f32(3), 32767.0);
        assert_eq!(b_i16[0].stats.min, -100.0);
        assert_eq!(b_i16[0].stats.max, 32767.0);

        // int32 signed & unsigned with nodata
        let i32_vals: [i32; 4] = [i32::MAX, i32::MIN, -9999, 42];
        let mut enc_i32: Vec<u8> = i32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        encode_predictor2_le(&mut enc_i32, 2, 2, 1, 4).unwrap();
        let spec = ReconstructTileSpec {
            tile_w: 2,
            tile_h: 2,
            bands_in_tile: 1,
            byte_order: ByteOrder::Little,
        };
        let b_i32 = reconstruct_int32(&enc_i32, spec, true, true, Some(-9999.0)).unwrap();
        assert_eq!(b_i32[0].data.get_f64(0), f64::from(i32::MAX));
        assert_eq!(b_i32[0].data.get_f64(1), f64::from(i32::MIN));
        assert!(b_i32[0].data.get_f64(2).is_nan());
        assert_eq!(b_i32[0].data.get_f64(3), 42.0);
        assert!(!b_i32[0].stats.no_nodata);

        // int64 Big-Endian horizontal diff & all-nodata stats
        let u64_vals: [u64; 4] = [u64::MAX - 5, 10, 0, u64::MAX];
        let mut raw_u64_be = Vec::new();
        for y in 0..2 {
            let v0 = u64_vals[y * 2];
            let v1 = u64_vals[y * 2 + 1];
            raw_u64_be.extend_from_slice(&v0.to_be_bytes());
            raw_u64_be.extend_from_slice(&v1.wrapping_sub(v0).to_be_bytes());
        }
        let spec_be = ReconstructTileSpec {
            tile_w: 2,
            tile_h: 2,
            bands_in_tile: 1,
            byte_order: ByteOrder::Big,
        };
        let b_u64 = reconstruct_int64_exact(&raw_u64_be, spec_be, false, true, None, Some(0)).unwrap();
        assert_eq!(b_u64[0].data.get_u64(0), Some(u64::MAX - 5));
        assert_eq!(b_u64[0].data.get_u64(1), Some(10));
        assert_eq!(b_u64[0].data.get_u64(2), None);
        assert_eq!(b_u64[0].data.get_u64(3), Some(u64::MAX));
        assert!(!b_u64[0].stats.all_nodata);
        assert!(!b_u64[0].stats.no_nodata);

        // All-nodata i64 tile
        let nd_i64 = -42i64;
        let raw_all_nd: Vec<u8> = [nd_i64; 4].iter().flat_map(|v| v.to_le_bytes()).collect();
        let b_i64_nd = reconstruct_int64(&raw_all_nd, spec, true, false, Some(nd_i64 as f64)).unwrap();
        assert_stats_eq(b_i64_nd[0].stats, BlockStats::ALL_NODATA, "i64 all_nodata");
    }

    #[test]
    fn reconstruct_complex_int_cint16_and_cint32_nodata_and_amplitude_stats() {
        // CInt16: (3, 4) -> amp 5.0; (-99, 0) -> nodata; (-99, -99) -> nodata; (-99, 1) -> valid (amp hypot(-99, 1))
        let pairs_16: [(i16, i16); 4] = [(3, 4), (-99, 0), (-99, -99), (-99, 1)];
        for bo in [ByteOrder::Little, ByteOrder::Big] {
            for horiz in [false, true] {
                let mut raw = Vec::new();
                for y in 0..2 {
                    let mut prev = (0i16, 0i16);
                    for x in 0..2 {
                        let (r, i) = pairs_16[y * 2 + x];
                        let (dr, di) = if horiz {
                            (r.wrapping_sub(prev.0), i.wrapping_sub(prev.1))
                        } else {
                            (r, i)
                        };
                        prev = (r, i);
                        match bo {
                            ByteOrder::Little => {
                                raw.extend_from_slice(&dr.to_le_bytes());
                                raw.extend_from_slice(&di.to_le_bytes());
                            }
                            ByteOrder::Big => {
                                raw.extend_from_slice(&dr.to_be_bytes());
                                raw.extend_from_slice(&di.to_be_bytes());
                            }
                        }
                    }
                }
                let spec = ReconstructTileSpec {
                    tile_w: 2,
                    tile_h: 2,
                    bands_in_tile: 1,
                    byte_order: bo,
                };
                let bands = reconstruct_complex_int(&raw, spec, false, horiz, Some(-99.0)).unwrap();
                assert_eq!(bands[0].data.get_complex_f32(0), (3.0, 4.0));
                assert!(bands[0].data.get_complex_f32(1).0.is_nan());
                assert!(bands[0].data.get_complex_f32(2).0.is_nan());
                assert_eq!(bands[0].data.get_complex_f32(3), (-99.0, 1.0));
                assert!(!bands[0].stats.all_nodata);
                assert!(!bands[0].stats.no_nodata);
                assert_eq!(bands[0].stats.min, 5.0);
                assert!((bands[0].stats.max - (-99.0f32).hypot(1.0)).abs() < 1e-4);
            }
        }

        // CInt32: 2-band LE/BE horizontal diff with large 32-bit values
        let pairs_32: [(i32, i32); 4] = [
            (300_000, 400_000),   // p0 b0 -> amp 500_000
            (-999, 0),            // p0 b1 -> nodata
            (-600_000, 800_000),  // p1 b0 -> amp 1_000_000
            (-999, -999),         // p1 b1 -> nodata (b1 all nodata)
        ];
        for bo in [ByteOrder::Little, ByteOrder::Big] {
            let mut raw = Vec::new();
            let mut prev = [(0i32, 0i32); 2];
            for x in 0..2 {
                for b in 0..2 {
                    let (r, i) = pairs_32[x * 2 + b];
                    let dr = r.wrapping_sub(prev[b].0);
                    let di = i.wrapping_sub(prev[b].1);
                    prev[b] = (r, i);
                    match bo {
                        ByteOrder::Little => {
                            raw.extend_from_slice(&dr.to_le_bytes());
                            raw.extend_from_slice(&di.to_le_bytes());
                        }
                        ByteOrder::Big => {
                            raw.extend_from_slice(&dr.to_be_bytes());
                            raw.extend_from_slice(&di.to_be_bytes());
                        }
                    }
                }
            }
            let spec = ReconstructTileSpec {
                tile_w: 2,
                tile_h: 1,
                bands_in_tile: 2,
                byte_order: bo,
            };
            let bands = reconstruct_complex_int(&raw, spec, true, true, Some(-999.0)).unwrap();
            assert_eq!(bands.len(), 2);
            assert_eq!(bands[0].data.get_complex_f64(0), (300_000.0, 400_000.0));
            assert_eq!(bands[0].data.get_complex_f64(1), (-600_000.0, 800_000.0));
            assert!(bands[0].stats.no_nodata);
            assert_eq!(bands[0].stats.min, 500_000.0);
            assert_eq!(bands[0].stats.max, 1_000_000.0);
            assert_stats_eq(bands[1].stats, BlockStats::ALL_NODATA, "cint32 band 1 all_nodata");
        }
    }

    #[test]
    fn encode_predictor2_le_zero_dims_and_error_paths() {
        let mut empty: [u8; 0] = [];
        encode_predictor2_le(&mut empty, 0, 4, 1, 1).unwrap();
        encode_predictor2_le(&mut empty, 4, 0, 3, 2).unwrap();

        let mut buf = [0u8; 7];
        assert!(matches!(
            encode_predictor2_le(&mut buf, 2, 2, 1, 3),
            Err(CodecError::Unsupported(_))
        ));
        assert!(matches!(
            encode_predictor2_le(&mut buf, 2, 2, 1, 16),
            Err(CodecError::Unsupported(_))
        ));
        assert!(matches!(
            encode_predictor2_le(&mut buf, 2, 2, 0, 2),
            Err(CodecError::Unsupported(_))
        ));
        assert!(matches!(
            encode_predictor2_le(&mut buf, 2, 2, 1, 2),
            Err(CodecError::SizeMismatch { expected: 8, got: 7 })
        ));

        let spec = ReconstructTileSpec {
            tile_w: 2,
            tile_h: 2,
            bands_in_tile: 1,
            byte_order: ByteOrder::Little,
        };
        assert!(matches!(
            reconstruct_predictor2(&buf, 2, 2, 1, ByteOrder::Little, None),
            Err(CodecError::SizeMismatch { expected: 16, got: 7 })
        ));
        assert!(matches!(
            reconstruct_u16(&buf, 2, 2, 1, ByteOrder::Little, true, None),
            Err(CodecError::SizeMismatch { expected: 8, got: 7 })
        ));
        assert!(matches!(
            reconstruct_int64_exact(&buf, spec, true, true, None, None),
            Err(CodecError::SizeMismatch { expected: 32, got: 7 })
        ));
        assert!(matches!(
            reconstruct_complex_int(&buf, spec, false, true, None),
            Err(CodecError::SizeMismatch { expected: 16, got: 7 })
        ));
    }
}
