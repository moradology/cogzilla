//! TIFF predictor decoders and encoders (Predictor 1/2/3) across integer, float, and complex types.

mod pred1;
mod pred2;
mod pred3;
#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
mod simd_ops;

#[cfg(test)]
mod tests;

pub use pred1::{
    f16_to_f32, f32_to_f16_bits, quantize_f16_nodata, reconstruct_f16_uncompressed,
    reconstruct_f64_uncompressed, reconstruct_predictor1, reconstruct_subbyte, reconstruct_uint12,
};
pub use pred2::{
    encode_predictor2_le, reconstruct_complex_int, reconstruct_i8, reconstruct_i16,
    reconstruct_int32, reconstruct_int64, reconstruct_int64_exact, reconstruct_predictor2,
    reconstruct_u8, reconstruct_u16,
};
pub(crate) use pred3::reconstruct_complex_float_impl;
pub use pred3::{
    encode_predictor3_f16, encode_predictor3_f32, encode_predictor3_f64, reconstruct_complex_float,
    reconstruct_f16, reconstruct_f64, reconstruct_predictor3,
};

use crate::slab::BlockStats;
use crate::{ByteOrder, CodecError};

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

/// Convert a complex sample to a little-endian word with the real component in its low half.
/// LibTIFF swaps the entire Predictor 2 difference word. Raw samples swap each component.
fn complex_le_bytes<const N: usize>(
    mut bytes: [u8; N],
    byte_order: ByteOrder,
    horizontal: bool,
) -> [u8; N] {
    if byte_order == ByteOrder::Big {
        if horizontal {
            bytes.reverse();
        } else {
            let (re, im) = bytes.split_at_mut(N / 2);
            re.reverse();
            im.reverse();
        }
    }
    bytes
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
    let samples_per_row = w
        .checked_mul(bands_in_tile)
        .ok_or(CodecError::SizeMismatch {
            expected: usize::MAX,
            got: raw_len,
        })?;
    let row_bytes =
        samples_per_row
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
            // Give zero extrema a stable representation across scalar and SIMD reductions.
            min: if min == 0.0 { 0.0 } else { min },
            max: if max == 0.0 { 0.0 } else { max },
        }
    }
}

/// Per-band running min/max/validity accumulator for tile reconstruction loops.
///
/// Reconstructors walk each row band-outer and copy the band's accumulator into a local for the
/// run, so it stays in registers across the slab writes instead of being reloaded per sample.
#[derive(Clone, Copy)]
pub(super) struct BandStatAcc<T> {
    pub any_valid: bool,
    pub any_nodata: bool,
    pub min: T,
    pub max: T,
}

impl<T: Copy + PartialOrd> BandStatAcc<T> {
    /// Empty accumulator whose running `min`/`max` start at `init_min`/`init_max`.
    pub(super) const fn new(init_min: T, init_max: T) -> Self {
        Self {
            any_valid: false,
            any_nodata: false,
            min: init_min,
            max: init_max,
        }
    }

    #[inline(always)]
    pub(super) fn record(&mut self, v: T, is_nd: bool) {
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
}

impl BandStatAcc<f32> {
    pub(super) const EMPTY: Self = Self::new(f32::INFINITY, f32::NEG_INFINITY);

    #[inline(always)]
    pub(super) fn finalize(self) -> BlockStats {
        finalize_stats(self.any_valid, self.any_nodata, self.min, self.max)
    }
}

impl BandStatAcc<f64> {
    pub(super) const EMPTY: Self = Self::new(f64::INFINITY, f64::NEG_INFINITY);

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
// Shared Byte-Level Prefix-Sum Kernels (NEON / AVX2 / WASM simd128 / Scalar)
// ============================================================================

/// Portable SIMD 16-lane Kogge-Stone prefix sum for stride-1 byte streams.
///
/// # Safety
/// On `x86_64`, caller must verify `is_x86_feature_detected!("avx2")`.
#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
#[cfg_attr(not(target_arch = "x86_64"), inline(always))]
pub(super) unsafe fn prefix_sum_stride1_simd(row: &mut [u8]) {
    use simd_ops::decode;
    let len = row.len();
    let ptr = row.as_mut_ptr();
    // SAFETY: Caller guarantees target SIMD availability.
    let mut carry = unsafe { decode::carry1_zero() };
    let mut i = 0usize;

    while i + 16 <= len {
        // SAFETY: `i + 16 <= len` guarantees 16 readable/writable bytes at `ptr.add(i)`.
        unsafe { decode::prefix_sum_u8_stride1_16(ptr.add(i), &mut carry) };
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

/// Portable SIMD Kogge-Stone prefix sum for stride-3 interleaved byte streams
/// (48-byte `vld3q_u8`/`vst3q_u8` on NEON; 16-byte load / 12-byte commit on AVX2 & WASM `simd128`).
///
/// # Safety
/// On `x86_64`, caller must verify `is_x86_feature_detected!("avx2")`.
#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
#[cfg_attr(not(target_arch = "x86_64"), inline(always))]
pub(super) unsafe fn prefix_sum_stride3_simd(row: &mut [u8]) {
    use simd_ops::decode;
    let len = row.len();
    let ptr = row.as_mut_ptr();
    // SAFETY: Caller guarantees target SIMD availability.
    let mut carry = unsafe { decode::carry3_zero() };
    let mut i = 0usize;

    while i + decode::STRIDE3_READ_BYTES <= len {
        // SAFETY: `i + STRIDE3_READ_BYTES <= len` guarantees readable/writable chunk bytes at `ptr.add(i)`.
        unsafe { decode::prefix_sum_u8_stride3_chunk(ptr.add(i), &mut carry) };
        i += decode::STRIDE3_ADVANCE_BYTES;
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
mod unit_tests;
