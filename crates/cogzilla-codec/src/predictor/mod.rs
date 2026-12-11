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
pub(super) fn map_deltiff_err(e: deltiff::Error) -> CodecError {
    match e {
        deltiff::Error::BufferTooSmall { needed, got, .. } => CodecError::SizeMismatch {
            expected: needed,
            got,
        },
        deltiff::Error::LayoutOverflow => CodecError::SizeMismatch {
            expected: usize::MAX,
            got: 0,
        },
        other => CodecError::Unsupported(other.to_string()),
    }
}

pub(super) fn deltiff_p2_decode_in_place(
    raw: &mut [u8],
    tile_w: u32,
    tile_h: u32,
    bands_in_tile: usize,
    width: deltiff::SampleWidth,
    big_endian: bool,
) -> Result<(), CodecError> {
    if tile_w == 0 || tile_h == 0 {
        return Ok(());
    }
    let layout = deltiff::Layout::new(tile_w as usize, tile_h as usize, bands_in_tile)
        .map_err(map_deltiff_err)?;
    let order = if big_endian {
        deltiff::ByteOrder::Big
    } else {
        deltiff::ByteOrder::Little
    };
    deltiff::predictor2::decode_in_place(raw, layout, width, order).map_err(map_deltiff_err)
}

pub(super) fn deltiff_prefix_sum_row(row: &mut [u8], stride: usize) {
    if row.len() <= stride || stride == 0 {
        return;
    }
    if row.len().is_multiple_of(stride)
        && let Ok(layout) = deltiff::Layout::new(row.len() / stride, 1, stride)
        && deltiff::predictor2::decode_row_in_place(
            row,
            layout,
            deltiff::SampleWidth::One,
            deltiff::ByteOrder::Little,
        )
        .is_ok()
    {
        return;
    }
    for i in stride..row.len() {
        row[i] = row[i].wrapping_add(row[i - stride]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn normalize_f32_slice_avx2(
    dst: &mut [f32],
    finite_nodata: Option<f32>,
    acc: &mut BandStatAcc<f32>,
) {
    use simd_ops::decode;
    use std::arch::x86_64::{_mm256_loadu_ps, _mm256_storeu_ps};
    let mut st = unsafe { decode::f32_stats_init(finite_nodata) };
    let ptr = dst.as_mut_ptr();
    let len = dst.len();
    let mut i = 0usize;
    while i + 32 <= len {
        // SAFETY: `i + 32 <= len` bounds all four 8-lane unaligned loads/stores.
        unsafe {
            let p = ptr.add(i);
            let f0 = decode::f32_stats_update(_mm256_loadu_ps(p), &mut st);
            let f1 = decode::f32_stats_update(_mm256_loadu_ps(p.add(8)), &mut st);
            let f2 = decode::f32_stats_update(_mm256_loadu_ps(p.add(16)), &mut st);
            let f3 = decode::f32_stats_update(_mm256_loadu_ps(p.add(24)), &mut st);
            _mm256_storeu_ps(p, f0);
            _mm256_storeu_ps(p.add(8), f1);
            _mm256_storeu_ps(p.add(16), f2);
            _mm256_storeu_ps(p.add(24), f3);
        }
        i += 32;
    }
    while i + 8 <= len {
        // SAFETY: `i + 8 <= len` bounds the 8-lane unaligned load/store.
        unsafe {
            let p = ptr.add(i);
            let f0 = decode::f32_stats_update(_mm256_loadu_ps(p), &mut st);
            _mm256_storeu_ps(p, f0);
        }
        i += 8;
    }
    // SAFETY: AVX2 enabled by target_feature.
    unsafe {
        decode::f32_stats_reduce(
            &st,
            &mut acc.any_valid,
            &mut acc.any_nodata,
            &mut acc.min,
            &mut acc.max,
        );
    }
    for slot in &mut dst[i..] {
        let (v, is_nd) = check_val(*slot, finite_nodata);
        *slot = v;
        acc.record(v, is_nd);
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn normalize_f32_slice_neon(
    dst: &mut [f32],
    finite_nodata: Option<f32>,
    acc: &mut BandStatAcc<f32>,
) {
    use simd_ops::decode;
    use std::arch::aarch64::{vld1q_f32, vst1q_f32};
    let mut st = unsafe { decode::f32_stats_init(finite_nodata) };
    let ptr = dst.as_mut_ptr();
    let len = dst.len();
    let mut i = 0usize;
    while i + 16 <= len {
        // SAFETY: `i + 16 <= len` bounds all four 4-lane loads/stores.
        unsafe {
            let p = ptr.add(i);
            let f0 = decode::f32_stats_update(vld1q_f32(p), &mut st);
            let f1 = decode::f32_stats_update(vld1q_f32(p.add(4)), &mut st);
            let f2 = decode::f32_stats_update(vld1q_f32(p.add(8)), &mut st);
            let f3 = decode::f32_stats_update(vld1q_f32(p.add(12)), &mut st);
            vst1q_f32(p, f0);
            vst1q_f32(p.add(4), f1);
            vst1q_f32(p.add(8), f2);
            vst1q_f32(p.add(12), f3);
        }
        i += 16;
    }
    while i + 4 <= len {
        // SAFETY: `i + 4 <= len` bounds the 4-lane load/store.
        unsafe {
            let p = ptr.add(i);
            let f0 = decode::f32_stats_update(vld1q_f32(p), &mut st);
            vst1q_f32(p, f0);
        }
        i += 4;
    }
    // SAFETY: NEON is mandatory on aarch64.
    unsafe {
        decode::f32_stats_reduce(
            &st,
            &mut acc.any_valid,
            &mut acc.any_nodata,
            &mut acc.min,
            &mut acc.max,
        );
    }
    for slot in &mut dst[i..] {
        let (v, is_nd) = check_val(*slot, finite_nodata);
        *slot = v;
        acc.record(v, is_nd);
    }
}

/// Hoisted CPU-feature token for SIMD `f32` nodata-normalization + stats accumulation.
#[derive(Clone, Copy)]
pub(super) struct F32StatsToken {
    #[cfg(target_arch = "x86_64")]
    avx2: bool,
}

impl F32StatsToken {
    #[inline]
    pub(super) fn detect() -> Self {
        Self {
            #[cfg(target_arch = "x86_64")]
            avx2: std::is_x86_feature_detected!("avx2"),
        }
    }

    #[inline(always)]
    pub(super) fn normalize_row(
        self,
        dst: &mut [f32],
        finite_nodata: Option<f32>,
        acc: &mut BandStatAcc<f32>,
    ) {
        #[cfg(target_arch = "x86_64")]
        if self.avx2 {
            // SAFETY: AVX2 availability verified once in `detect()`.
            unsafe { normalize_f32_slice_avx2(dst, finite_nodata, acc) };
            return;
        }
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: NEON is mandatory on aarch64.
            unsafe { normalize_f32_slice_neon(dst, finite_nodata, acc) };
            return;
        }
        #[allow(unreachable_code)]
        for slot in dst.iter_mut() {
            let (v, is_nd) = check_val(*slot, finite_nodata);
            *slot = v;
            acc.record(v, is_nd);
        }
    }
}

#[cfg(test)]
mod unit_tests;
