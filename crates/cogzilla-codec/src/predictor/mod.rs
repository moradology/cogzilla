//! TIFF predictor decoders and encoders (Predictor 1/2/3) across integer, float, and complex types.

mod pred1;
mod pred2;
mod pred3;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
mod simd_ops;

#[cfg(test)]
mod tests;

pub use pred1::{
    f16_to_f32, f32_to_f16_bits, quantize_f16_nodata, reconstruct_f16_uncompressed,
    reconstruct_f64_uncompressed, reconstruct_predictor1, reconstruct_subbyte, reconstruct_uint12,
};
pub use pred2::{
    encode_predictor2_le, reconstruct_complex_int, reconstruct_i16, reconstruct_i8,
    reconstruct_int32, reconstruct_int64, reconstruct_int64_exact, reconstruct_predictor2,
    reconstruct_u16, reconstruct_u8,
};
pub use pred3::{
    encode_predictor3_f16, encode_predictor3_f32, encode_predictor3_f64, reconstruct_complex_float,
    reconstruct_f16, reconstruct_f64, reconstruct_predictor3,
};

use crate::{ByteOrder, CodecError};
use crate::slab::BlockStats;

/// Tile dimensions and byte order shared across predictor reconstruction entry points.
#[derive(Debug, Clone, Copy)]
pub struct ReconstructTileSpec {
    /// Tile width in pixels.
    pub tile_w: u32,
    /// Tile height in pixels.
    pub tile_h: u32,
    /// Number of interleaved bands in the tile.
    pub bands_in_tile: usize,
    /// Byte order of multi-byte samples in the raw tile buffer.
    pub byte_order: ByteOrder,
}

/// Validate tile dimensions and input buffer length once before entering any reconstruction loop.
///
/// Returns `(pixels, samples_per_row, row_bytes)` on success, or `CodecError::SizeMismatch` on
/// arithmetic overflow or a short input slice.
#[inline]
pub(super) fn validate_tile_buf(
    raw_len: usize,
    tile_w: u32,
    tile_h: u32,
    bands_in_tile: usize,
    bytes_per_sample: usize,
) -> Result<(usize, usize, usize), CodecError> {
    let w = tile_w as usize;
    let h = tile_h as usize;
    let pixels = w.checked_mul(h).ok_or(CodecError::SizeMismatch {
        expected: usize::MAX,
        got: raw_len,
    })?;
    let samples_per_row = w.checked_mul(bands_in_tile).ok_or(CodecError::SizeMismatch {
        expected: usize::MAX,
        got: raw_len,
    })?;
    let row_bytes = samples_per_row
        .checked_mul(bytes_per_sample)
        .ok_or(CodecError::SizeMismatch {
            expected: usize::MAX,
            got: raw_len,
        })?;
    let expected_bytes = row_bytes.checked_mul(h).ok_or(CodecError::SizeMismatch {
        expected: usize::MAX,
        got: raw_len,
    })?;
    if raw_len < expected_bytes {
        return Err(CodecError::SizeMismatch {
            expected: expected_bytes,
            got: raw_len,
        });
    }
    Ok((pixels, samples_per_row, row_bytes))
}

#[inline(always)]
pub(crate) fn finalize_stats(any_valid: bool, any_nodata: bool, min: f32, max: f32) -> BlockStats {
    if !any_valid {
        BlockStats::ALL_NODATA
    } else {
        BlockStats {
            all_nodata: false,
            no_nodata: !any_nodata,
            min,
            max,
        }
    }
}

/// Per-band running min/max/validity accumulator replacing 4 parallel `Vec`s in tile loops.
#[derive(Clone, Copy)]
pub(super) struct BandStatAcc<T> {
    pub any_valid: bool,
    pub any_nodata: bool,
    pub min: T,
    pub max: T,
}

impl BandStatAcc<f32> {
    pub(super) const EMPTY: Self = Self {
        any_valid: false,
        any_nodata: false,
        min: f32::INFINITY,
        max: f32::NEG_INFINITY,
    };

    #[inline(always)]
    pub(super) fn record(&mut self, v: f32, is_nd: bool) {
        if is_nd {
            self.any_nodata = true;
        } else {
            self.any_valid = true;
            if v < self.min {
                self.min = v;
            }
            if v > self.max {
                self.max = v;
            }
        }
    }

    #[inline(always)]
    pub(super) fn finalize(self) -> BlockStats {
        finalize_stats(self.any_valid, self.any_nodata, self.min, self.max)
    }
}

impl BandStatAcc<f64> {
    pub(super) const EMPTY: Self = Self {
        any_valid: false,
        any_nodata: false,
        min: f64::INFINITY,
        max: f64::NEG_INFINITY,
    };

    #[inline(always)]
    pub(super) fn record(&mut self, v: f64, is_nd: bool) {
        if is_nd {
            self.any_nodata = true;
        } else {
            self.any_valid = true;
            if v < self.min {
                self.min = v;
            }
            if v > self.max {
                self.max = v;
            }
        }
    }

    #[inline(always)]
    pub(super) fn finalize(self) -> BlockStats {
        finalize_stats(
            self.any_valid,
            self.any_nodata,
            clamp_f64_stat(self.min),
            clamp_f64_stat(self.max),
        )
    }
}

#[inline(always)]
pub(super) fn check_val(v: f32, finite_nodata: Option<f32>) -> (f32, bool) {
    if v.is_nan() {
        (f32::NAN, true)
    } else if let Some(nd) = finite_nodata {
        if v == nd {
            (f32::NAN, true)
        } else {
            (v, false)
        }
    } else {
        (v, false)
    }
}

#[inline(always)]
pub(super) fn check_val_f64(v: f64, finite_nodata: Option<f64>) -> (f64, bool) {
    if v.is_nan() {
        return (f64::NAN, true);
    }
    if let Some(nd) = finite_nodata
        && v == nd
    {
        return (f64::NAN, true);
    }
    (v, false)
}

#[inline(always)]
pub(super) fn clamp_f64_stat(v: f64) -> f32 {
    if !v.is_finite() {
        v as f32
    } else {
        (v as f32).clamp(f32::MIN, f32::MAX)
    }
}

/// Normalize complex `(re, im)` against `finite_nodata` and update `BlockStats` on amplitude `hypot(re, im)`.
#[inline(always)]
pub(super) fn check_complex_f32(
    re_raw: f32,
    im_raw: f32,
    finite_nodata: Option<f32>,
    any_valid: &mut bool,
    any_nodata: &mut bool,
    min_amp: &mut f32,
    max_amp: &mut f32,
) -> (f32, f32) {
    if !re_raw.is_finite()
        || !im_raw.is_finite()
        || finite_nodata.is_some_and(|nd| re_raw == nd && (im_raw == 0.0 || im_raw == nd))
    {
        *any_nodata = true;
        (f32::NAN, f32::NAN)
    } else {
        *any_valid = true;
        let amp = re_raw.hypot(im_raw);
        if amp < *min_amp {
            *min_amp = amp;
        }
        if amp > *max_amp {
            *max_amp = amp;
        }
        (re_raw, im_raw)
    }
}

/// Normalize wide complex `(re, im)` against `finite_nodata` and update `BlockStats` on amplitude `hypot(re, im)`.
#[inline(always)]
pub(super) fn check_complex_f64(
    re_raw: f64,
    im_raw: f64,
    finite_nodata: Option<f64>,
    any_valid: &mut bool,
    any_nodata: &mut bool,
    min_amp: &mut f64,
    max_amp: &mut f64,
) -> (f64, f64) {
    if !re_raw.is_finite()
        || !im_raw.is_finite()
        || finite_nodata.is_some_and(|nd| re_raw == nd && (im_raw == 0.0 || im_raw == nd))
    {
        *any_nodata = true;
        (f64::NAN, f64::NAN)
    } else {
        *any_valid = true;
        let amp = re_raw.hypot(im_raw);
        if amp < *min_amp {
            *min_amp = amp;
        }
        if amp > *max_amp {
            *max_amp = amp;
        }
        (re_raw, im_raw)
    }
}

// ============================================================================
// Shared Byte-Level Prefix-Sum Kernels (NEON / AVX2 / Scalar)
// ============================================================================

/// 16-lane NEON Kogge-Stone prefix sum for stride-1 byte streams.
///
/// # Safety
/// Must be called on an `aarch64` target (NEON is mandatory on AArch64).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(super) unsafe fn prefix_sum_stride1_neon(row: &mut [u8]) {
    use std::arch::aarch64::*;
    let len = row.len();
    let ptr = row.as_mut_ptr();
    // SAFETY: NEON is mandatory on `aarch64`; pure register intrinsic.
    let zero = unsafe { vdupq_n_u8(0) };
    let mut carry = zero;
    let mut i = 0usize;

    while i + 16 <= len {
        // SAFETY: `i + 16 <= len` guarantees 16 readable/writable bytes at `ptr.add(i)`;
        // `vld1q_u8`/`vst1q_u8` accept unaligned byte pointers.
        unsafe {
            let mut v = vld1q_u8(ptr.add(i));
            v = vaddq_u8(v, vextq_u8::<15>(zero, v));
            v = vaddq_u8(v, vextq_u8::<14>(zero, v));
            v = vaddq_u8(v, vextq_u8::<12>(zero, v));
            v = vaddq_u8(v, vextq_u8::<8>(zero, v));
            v = vaddq_u8(v, carry);
            vst1q_u8(ptr.add(i), v);
            carry = vdupq_laneq_u8::<15>(v);
        }
        i += 16;
    }

    if i < len {
        let mut acc = if i > 0 { row[i - 1] } else { 0 };
        for b in &mut row[i..] {
            acc = acc.wrapping_add(*b);
            *b = acc;
        }
    }
}

/// 16-lane NEON Kogge-Stone prefix sum for stride-3 interleaved byte streams (e.g. 3-band chunky
/// float32 Predictor 3 rows) using `vld3q_u8`/`vst3q_u8` to deinterleave all 3 channels in hardware.
///
/// # Safety
/// Must be called on an `aarch64` target (NEON is mandatory on AArch64).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(super) unsafe fn prefix_sum_stride3_neon(row: &mut [u8]) {
    use std::arch::aarch64::*;
    let len = row.len();
    let ptr = row.as_mut_ptr();
    // SAFETY: NEON is mandatory on `aarch64`; pure register intrinsic.
    let zero = unsafe { vdupq_n_u8(0) };
    let mut c0 = zero;
    let mut c1 = zero;
    let mut c2 = zero;
    let mut i = 0usize;

    while i + 48 <= len {
        // SAFETY: `i + 48 <= len` guarantees 48 readable/writable bytes at `ptr.add(i)`;
        // `vld3q_u8`/`vst3q_u8` accept unaligned byte pointers.
        unsafe {
            let mut v = vld3q_u8(ptr.add(i));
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
            vst3q_u8(ptr.add(i), v);
        }
        i += 48;
    }

    if i < len {
        let mut idx = i.max(3);
        while idx < len {
            row[idx] = row[idx].wrapping_add(row[idx - 3]);
            idx += 1;
        }
    }
}

/// 16-lane AVX2/SSSE3 Kogge-Stone prefix sum for stride-1 byte streams.
///
/// # Safety
/// Caller must verify `is_x86_feature_detected!("avx2")` before invoking.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn prefix_sum_stride1_avx2(row: &mut [u8]) {
    use std::arch::x86_64::*;
    let len = row.len();
    let ptr = row.as_mut_ptr();
    let mut carry = _mm_setzero_si128();
    let bcast_last = _mm_set1_epi8(15);
    let mut i = 0usize;

    while i + 16 <= len {
        // SAFETY: `i + 16 <= len` guarantees 16 readable bytes at `ptr.add(i)` with unaligned load.
        let mut v = unsafe { _mm_loadu_si128(ptr.add(i) as *const __m128i) };
        v = _mm_add_epi8(v, _mm_slli_si128::<1>(v));
        v = _mm_add_epi8(v, _mm_slli_si128::<2>(v));
        v = _mm_add_epi8(v, _mm_slli_si128::<4>(v));
        v = _mm_add_epi8(v, _mm_slli_si128::<8>(v));
        v = _mm_add_epi8(v, carry);
        // SAFETY: `i + 16 <= len` guarantees 16 writable bytes at `ptr.add(i)` with unaligned store.
        unsafe { _mm_storeu_si128(ptr.add(i) as *mut __m128i, v) };
        carry = _mm_shuffle_epi8(v, bcast_last);
        i += 16;
    }
    if i < len {
        let mut acc = if i > 0 { row[i - 1] } else { 0 };
        for b in &mut row[i..] {
            acc = acc.wrapping_add(*b);
            *b = acc;
        }
    }
}

/// 12-byte (4-triplet) AVX2/SSSE3 Kogge-Stone prefix sum for stride-3 interleaved byte streams
/// (3-band chunky float32 Predictor 3 rows on x86_64 cloud servers).
///
/// # Safety
/// Caller must verify `is_x86_feature_detected!("avx2")` before invoking.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn prefix_sum_stride3_avx2(row: &mut [u8]) {
    use std::arch::x86_64::*;
    let len = row.len();
    let ptr = row.as_mut_ptr();
    let mut carry = _mm_setzero_si128();
    // Broadcast lanes [9, 10, 11] across all four 3-byte triplets in lanes 0..12.
    let bcast_last3 = _mm_setr_epi8(9, 10, 11, 9, 10, 11, 9, 10, 11, 9, 10, 11, -1, -1, -1, -1);
    let mut i = 0usize;

    while i + 16 <= len {
        // SAFETY: `i + 16 <= len` guarantees 16 readable bytes at `ptr.add(i)` with unaligned load.
        let mut v = unsafe { _mm_loadu_si128(ptr.add(i) as *const __m128i) };
        v = _mm_add_epi8(v, _mm_slli_si128::<3>(v));
        v = _mm_add_epi8(v, _mm_slli_si128::<6>(v));
        v = _mm_add_epi8(v, carry);
        // Write exact 12 bytes (8 + 4) so bytes i+12..i+16 are never clobbered before next load.
        // SAFETY: `i + 16 <= len` guarantees 12 writable bytes at `ptr.add(i)` and unaligned writes.
        unsafe {
            _mm_storel_epi64(ptr.add(i) as *mut __m128i, v);
            (ptr.add(i + 8) as *mut i32).write_unaligned(_mm_extract_epi32::<2>(v));
        }
        carry = _mm_shuffle_epi8(v, bcast_last3);
        i += 12;
    }

    if i < len {
        let mut idx = i.max(3);
        while idx < len {
            row[idx] = row[idx].wrapping_add(row[idx - 3]);
            idx += 1;
        }
    }
}

/// 16-lane WASM SIMD128 Kogge-Stone prefix sum for stride-1 byte streams.
///
/// # Safety
/// Must be called on `wasm32` with `simd128` enabled.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
pub(super) unsafe fn prefix_sum_stride1_wasm(row: &mut [u8]) {
    use core::arch::wasm32::*;
    let len = row.len();
    let ptr = row.as_mut_ptr();
    let zero = u8x16_splat(0);
    let mut carry = zero;
    let mut i = 0usize;

    while i + 16 <= len {
        // SAFETY: `i + 16 <= len` guarantees 16 readable/writable bytes at `ptr.add(i)`.
        unsafe {
            let mut v = v128_load(ptr.add(i) as *const v128);
            v = u8x16_add(v, i8x16_shuffle::<15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30>(zero, v));
            v = u8x16_add(v, i8x16_shuffle::<14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29>(zero, v));
            v = u8x16_add(v, i8x16_shuffle::<12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27>(zero, v));
            v = u8x16_add(v, i8x16_shuffle::<8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23>(zero, v));
            v = u8x16_add(v, carry);
            v128_store(ptr.add(i) as *mut v128, v);
            carry = i8x16_shuffle::<15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15>(v, v);
        }
        i += 16;
    }

    if i < len {
        let mut acc = if i > 0 { row[i - 1] } else { 0 };
        for b in &mut row[i..] {
            acc = acc.wrapping_add(*b);
            *b = acc;
        }
    }
}

/// 12-byte WASM SIMD128 Kogge-Stone prefix sum for stride-3 interleaved byte streams.
///
/// # Safety
/// Must be called on `wasm32` with `simd128` enabled.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
pub(super) unsafe fn prefix_sum_stride3_wasm(row: &mut [u8]) {
    use core::arch::wasm32::*;
    let len = row.len();
    let ptr = row.as_mut_ptr();
    let zero = u8x16_splat(0);
    let mut carry = zero;
    let mut i = 0usize;

    while i + 16 <= len {
        // SAFETY: `i + 16 <= len` guarantees 16 readable bytes and 12 writable bytes at `ptr.add(i)`.
        unsafe {
            let mut v = v128_load(ptr.add(i) as *const v128);
            v = u8x16_add(v, i8x16_shuffle::<13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28>(zero, v));
            v = u8x16_add(v, i8x16_shuffle::<10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25>(zero, v));
            v = u8x16_add(v, carry);
            v128_store64_lane::<0>(v, ptr.add(i) as *mut u64);
            v128_store32_lane::<2>(v, ptr.add(i + 8) as *mut u32);
            carry = i8x16_shuffle::<9, 10, 11, 9, 10, 11, 9, 10, 11, 9, 10, 11, 16, 16, 16, 16>(v, zero);
        }
        i += 12;
    }

    if i < len {
        let mut idx = i.max(3);
        while idx < len {
            row[idx] = row[idx].wrapping_add(row[idx - 3]);
            idx += 1;
        }
    }
}

#[inline(always)]
pub(super) fn prefix_sum_scalar(row: &mut [u8], stride: usize) {
    if stride == 1 {
        let mut acc = 0u8;
        for b in row.iter_mut() {
            acc = acc.wrapping_add(*b);
            *b = acc;
        }
    } else if stride == 3 {
        let mut a0 = 0u8;
        let mut a1 = 0u8;
        let mut a2 = 0u8;
        let mut i = 0usize;
        let len = row.len();
        while i + 3 <= len {
            a0 = a0.wrapping_add(row[i]);
            row[i] = a0;
            a1 = a1.wrapping_add(row[i + 1]);
            row[i + 1] = a1;
            a2 = a2.wrapping_add(row[i + 2]);
            row[i + 2] = a2;
            i += 3;
        }
        while i < len {
            row[i] = row[i].wrapping_add(row[i - 3]);
            i += 1;
        }
    } else {
        for i in stride..row.len() {
            row[i] = row[i].wrapping_add(row[i - stride]);
        }
    }
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    fn assert_block_stats_eq(got: BlockStats, exp: BlockStats, ctx: &str) {
        assert_eq!(got.all_nodata, exp.all_nodata, "all_nodata mismatch: {ctx}");
        assert_eq!(got.no_nodata, exp.no_nodata, "no_nodata mismatch: {ctx}");
        if exp.min.is_nan() {
            assert!(got.min.is_nan(), "expected NaN min: {ctx}");
        } else {
            assert_eq!(got.min.to_bits(), exp.min.to_bits(), "min mismatch: {ctx}");
        }
        if exp.max.is_nan() {
            assert!(got.max.is_nan(), "expected NaN max: {ctx}");
        } else {
            assert_eq!(got.max.to_bits(), exp.max.to_bits(), "max mismatch: {ctx}");
        }
    }

    #[test]
    fn validate_tile_buf_accepts_exact_oversized_and_zero_dims() {
        assert_eq!(validate_tile_buf(24, 3, 2, 1, 4).unwrap(), (6, 3, 12));
        // Trailing extra bytes are permitted.
        assert_eq!(validate_tile_buf(100, 3, 2, 4, 2).unwrap(), (6, 12, 24));
        // Zero dimensions succeed with empty buffers.
        assert_eq!(validate_tile_buf(0, 0, 4, 3, 4).unwrap(), (0, 0, 0));
        assert_eq!(validate_tile_buf(0, 4, 0, 3, 4).unwrap(), (0, 12, 48));
        assert_eq!(validate_tile_buf(0, 4, 4, 0, 4).unwrap(), (16, 0, 0));
    }

    #[test]
    fn validate_tile_buf_rejects_short_and_overflowing_dims() {
        assert!(matches!(
            validate_tile_buf(23, 3, 2, 1, 4),
            Err(CodecError::SizeMismatch { expected: 24, got: 23 })
        ));
        // Overflow in w * bands_in_tile.
        assert!(matches!(
            validate_tile_buf(64, 2, 1, usize::MAX, 1),
            Err(CodecError::SizeMismatch { expected: usize::MAX, got: 64 })
        ));
        // Overflow in samples_per_row * bytes_per_sample.
        assert!(matches!(
            validate_tile_buf(64, 1, 1, (usize::MAX / 2) + 1, 2),
            Err(CodecError::SizeMismatch { expected: usize::MAX, got: 64 })
        ));
        // Overflow in row_bytes * h.
        assert!(matches!(
            validate_tile_buf(64, 1, 2, usize::MAX / 2, 2),
            Err(CodecError::SizeMismatch { expected: usize::MAX, got: 64 })
        ));
    }

    #[test]
    fn finalize_stats_handles_all_nodata_all_valid_and_mixed() {
        assert_block_stats_eq(
            finalize_stats(false, true, f32::INFINITY, f32::NEG_INFINITY),
            BlockStats::ALL_NODATA,
            "all nodata",
        );
        assert_block_stats_eq(
            finalize_stats(false, false, f32::INFINITY, f32::NEG_INFINITY),
            BlockStats::ALL_NODATA,
            "empty tile",
        );
        assert_block_stats_eq(
            finalize_stats(true, false, -12.5, 42.25),
            BlockStats {
                all_nodata: false,
                no_nodata: true,
                min: -12.5,
                max: 42.25,
            },
            "all valid",
        );
        assert_block_stats_eq(
            finalize_stats(true, true, -12.5, 42.25),
            BlockStats {
                all_nodata: false,
                no_nodata: false,
                min: -12.5,
                max: 42.25,
            },
            "mixed valid and nodata",
        );
    }

    #[test]
    fn check_val_f32_and_f64_handle_nan_signed_zero_infinities_and_nodata() {
        // f32
        let (v, nd) = check_val(f32::NAN, None);
        assert!(v.is_nan() && nd);
        let (v, nd) = check_val(f32::from_bits(0xFFC0_0001), Some(-9999.0));
        assert!(v.is_nan() && nd);
        let (v, nd) = check_val(-9999.0, Some(-9999.0));
        assert!(v.is_nan() && nd);
        // IEEE 754: -0.0 == 0.0
        let (v, nd) = check_val(-0.0, Some(0.0));
        assert!(v.is_nan() && nd);
        // Preserves -0.0 sign bit and subnormals when not nodata.
        let (v, nd) = check_val(-0.0, Some(1.0));
        assert!(!nd && v.to_bits() == (-0.0f32).to_bits());
        let sub32 = f32::from_bits(1);
        let (v, nd) = check_val(sub32, None);
        assert!(!nd && v.to_bits() == sub32.to_bits());
        let (v, nd) = check_val(f32::INFINITY, Some(-9999.0));
        assert!(!nd && v == f32::INFINITY);
        let (v, nd) = check_val(f32::NEG_INFINITY, None);
        assert!(!nd && v == f32::NEG_INFINITY);

        // f64
        let (v, nd) = check_val_f64(f64::NAN, None);
        assert!(v.is_nan() && nd);
        let (v, nd) = check_val_f64(-9999.0, Some(-9999.0));
        assert!(v.is_nan() && nd);
        let (v, nd) = check_val_f64(-0.0, Some(0.0));
        assert!(v.is_nan() && nd);
        let (v, nd) = check_val_f64(-0.0, Some(1.0));
        assert!(!nd && v.to_bits() == (-0.0f64).to_bits());
        let sub64 = f64::from_bits(1);
        let (v, nd) = check_val_f64(sub64, None);
        assert!(!nd && v.to_bits() == sub64.to_bits());
        let (v, nd) = check_val_f64(f64::INFINITY, Some(0.0));
        assert!(!nd && v == f64::INFINITY);
    }

    #[test]
    fn clamp_f64_stat_clamps_finite_extremes_and_preserves_non_finite() {
        assert_eq!(clamp_f64_stat(0.0), 0.0f32);
        assert_eq!(clamp_f64_stat(-123.5), -123.5f32);
        assert_eq!(clamp_f64_stat(1e100), f32::MAX);
        assert_eq!(clamp_f64_stat(f64::MAX), f32::MAX);
        assert_eq!(clamp_f64_stat(-1e100), f32::MIN);
        assert_eq!(clamp_f64_stat(f64::MIN), f32::MIN);
        assert_eq!(clamp_f64_stat(f64::INFINITY), f32::INFINITY);
        assert_eq!(clamp_f64_stat(f64::NEG_INFINITY), f32::NEG_INFINITY);
        assert!(clamp_f64_stat(f64::NAN).is_nan());
    }

    #[test]
    fn check_complex_f32_and_f64_normalize_nodata_non_finite_and_track_amplitude() {
        // f32 complex
        let mut av = false;
        let mut an = false;
        let mut mn = f32::INFINITY;
        let mut mx = f32::NEG_INFINITY;

        // Valid (3, 4) -> amp 5.0
        let (re, im) = check_complex_f32(3.0, 4.0, Some(-9999.0), &mut av, &mut an, &mut mn, &mut mx);
        assert_eq!((re, im), (3.0, 4.0));
        assert!(av && !an && (mn - 5.0).abs() < 1e-6 && (mx - 5.0).abs() < 1e-6);

        // Nodata sentinel forms: (nd, 0.0), (nd, -0.0), (nd, nd)
        for (r, i) in [(-9999.0, 0.0), (-9999.0, -0.0), (-9999.0, -9999.0)] {
            let (re, im) = check_complex_f32(r, i, Some(-9999.0), &mut av, &mut an, &mut mn, &mut mx);
            assert!(re.is_nan() && im.is_nan());
        }
        assert!(an);

        // Non-matching imaginary component with re == nd is valid, not nodata.
        let (re, im) = check_complex_f32(-9999.0, 1.0, Some(-9999.0), &mut av, &mut an, &mut mn, &mut mx);
        assert_eq!((re, im), (-9999.0, 1.0));
        assert!(mx > 9998.0);

        // Non-finite real or imaginary becomes (NaN, NaN).
        for (r, i) in [
            (f32::NAN, 1.0),
            (1.0, f32::NAN),
            (f32::INFINITY, 0.0),
            (0.0, f32::NEG_INFINITY),
        ] {
            let (re, im) = check_complex_f32(r, i, None, &mut av, &mut an, &mut mn, &mut mx);
            assert!(re.is_nan() && im.is_nan());
        }

        // f64 complex
        let mut av64 = false;
        let mut an64 = false;
        let mut mn64 = f64::INFINITY;
        let mut mx64 = f64::NEG_INFINITY;

        let (re, im) = check_complex_f64(-5.0, 12.0, Some(-9999.0), &mut av64, &mut an64, &mut mn64, &mut mx64);
        assert_eq!((re, im), (-5.0, 12.0));
        assert!(av64 && !an64 && (mn64 - 13.0).abs() < 1e-12 && (mx64 - 13.0).abs() < 1e-12);

        let (re, im) = check_complex_f64(-9999.0, 0.0, Some(-9999.0), &mut av64, &mut an64, &mut mn64, &mut mx64);
        assert!(re.is_nan() && im.is_nan() && an64);

        let (re, im) = check_complex_f64(-9999.0, -9999.0, Some(-9999.0), &mut av64, &mut an64, &mut mn64, &mut mx64);
        assert!(re.is_nan() && im.is_nan());

        let (re, im) = check_complex_f64(0.0, -9999.0, Some(-9999.0), &mut av64, &mut an64, &mut mn64, &mut mx64);
        assert_eq!((re, im), (0.0, -9999.0));
        assert!((mx64 - 9999.0).abs() < 1e-12);

        let (re, im) = check_complex_f64(1.0, f64::INFINITY, None, &mut av64, &mut an64, &mut mn64, &mut mx64);
        assert!(re.is_nan() && im.is_nan());
    }

    #[test]
    fn prefix_sum_scalar_roundtrips_horizontal_diff_across_strides_and_wrapping() {
        for stride in [1usize, 2, 3, 4, 5, 7, 8, 16] {
            for len in [0usize, 1, 2, 3, 4, 5, 7, 15, 16, 17, 31, 32, 33, 48, 49, 64, 65] {
                // `prefix_sum_scalar` stride-3 fast path expects len == 0 or len >= 3.
                if stride == 3 && (len == 1 || len == 2) {
                    continue;
                }
                for pattern in 0..4u8 {
                    let orig: Vec<u8> = (0..len)
                        .map(|i| match pattern {
                            0 => 0xFF,
                            1 => if i % 2 == 0 { 0x80 } else { 0x7F },
                            2 => (i as u8).wrapping_mul(17).wrapping_add(1),
                            _ => ((i.wrapping_mul(131) ^ (i >> 2) ^ 0xA5) & 0xFF) as u8,
                        })
                        .collect();
                    let mut diff = orig.clone();
                    for i in (stride..len).rev() {
                        diff[i] = diff[i].wrapping_sub(diff[i - stride]);
                    }
                    prefix_sum_scalar(&mut diff, stride);
                    assert_eq!(diff, orig, "roundtrip mismatch stride={stride} len={len} pattern={pattern}");
                }
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn prefix_sum_stride1_neon_matches_scalar_exhaustive_tails_and_wrapping() {
        let mut lens: Vec<usize> = (0..=67).collect();
        lens.extend([127, 128, 129, 255, 256, 257]);
        for len in lens {
            for pattern in 0..4u8 {
                let input: Vec<u8> = (0..len)
                    .map(|i| match pattern {
                        0 => 0xFF,
                        1 => 0x01,
                        2 => 0x80,
                        _ => ((i.wrapping_mul(59) ^ (i >> 3) ^ 0xC3) & 0xFF) as u8,
                    })
                    .collect();
                let mut expected = input.clone();
                let mut got = input;
                prefix_sum_scalar(&mut expected, 1);
                // SAFETY: NEON is mandatory on `aarch64`; bounds are checked inside `prefix_sum_stride1_neon`.
                unsafe { prefix_sum_stride1_neon(&mut got) };
                assert_eq!(got, expected, "stride1 NEON mismatch len={len} pattern={pattern}");
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn prefix_sum_stride3_neon_matches_scalar_exhaustive_tails_and_wrapping() {
        let mut lens: Vec<usize> = vec![0];
        lens.extend(3..=105);
        lens.extend([143, 144, 145, 287, 288, 291]);
        for len in lens {
            for pattern in 0..4u8 {
                let input: Vec<u8> = (0..len)
                    .map(|i| match pattern {
                        0 => 0xFF,
                        1 => 0x01,
                        2 => 0x80,
                        _ => ((i.wrapping_mul(67) ^ (i >> 2) ^ 0x5A) & 0xFF) as u8,
                    })
                    .collect();
                let mut expected = input.clone();
                let mut got = input;
                prefix_sum_scalar(&mut expected, 3);
                // SAFETY: NEON is mandatory on `aarch64`; bounds are checked inside `prefix_sum_stride3_neon`.
                unsafe { prefix_sum_stride3_neon(&mut got) };
                assert_eq!(got, expected, "stride3 NEON mismatch len={len} pattern={pattern}");
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn prefix_sum_stride1_avx2_matches_scalar_exhaustive_tails_and_wrapping() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut lens: Vec<usize> = (0..=67).collect();
        lens.extend([127, 128, 129, 255, 256, 257]);
        for len in lens {
            for pattern in 0..4u8 {
                let input: Vec<u8> = (0..len)
                    .map(|i| match pattern {
                        0 => 0xFF,
                        1 => 0x01,
                        2 => 0x80,
                        _ => ((i.wrapping_mul(59) ^ (i >> 3) ^ 0xC3) & 0xFF) as u8,
                    })
                    .collect();
                let mut expected = input.clone();
                let mut got = input;
                prefix_sum_scalar(&mut expected, 1);
                // SAFETY: AVX2 availability verified above; bounds are checked inside `prefix_sum_stride1_avx2`.
                unsafe { prefix_sum_stride1_avx2(&mut got) };
                assert_eq!(got, expected, "stride1 AVX2 mismatch len={len} pattern={pattern}");
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn prefix_sum_stride3_avx2_matches_scalar_exhaustive_tails_and_wrapping() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut lens: Vec<usize> = vec![0];
        lens.extend(3..=105);
        lens.extend([143, 144, 145, 287, 288, 291]);
        for len in lens {
            for pattern in 0..4u8 {
                let input: Vec<u8> = (0..len)
                    .map(|i| match pattern {
                        0 => 0xFF,
                        1 => 0x01,
                        2 => 0x80,
                        _ => ((i.wrapping_mul(67) ^ (i >> 2) ^ 0x5A) & 0xFF) as u8,
                    })
                    .collect();
                let mut expected = input.clone();
                let mut got = input;
                prefix_sum_scalar(&mut expected, 3);
                // SAFETY: AVX2 availability verified above; bounds are checked inside `prefix_sum_stride3_avx2`.
                unsafe { prefix_sum_stride3_avx2(&mut got) };
                assert_eq!(got, expected, "stride3 AVX2 mismatch len={len} pattern={pattern}");
            }
        }
    }
}
