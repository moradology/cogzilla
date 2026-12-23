//! TIFF predictor decoders and encoders (Predictor 1/2/3) across integer, float, and complex types.

mod pred1;
mod pred2;
mod pred3;
#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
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

use crate::slab::{AlignedF32Slab, BandData, BlockStats, DecodedBand};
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

/// Sample whose range is taken over an integer key, since only integer extrema vectorize.
pub(crate) trait Sample: Copy + Default + PartialOrd {
    type Key: Copy + Ord + From<bool> + std::ops::BitOrAssign;
    const MIN: Self;
    const MAX: Self;
    /// Order-preserving for every value but `NaN`; `-0.0` sorts below `0.0`.
    fn key(self) -> Self::Key;
    fn from_key(key: Self::Key) -> Self;
}

macro_rules! int_sample {
    ($($t:ty => $key:ty),*) => {$(
        impl Sample for $t {
            type Key = $key;
            const MIN: $t = <$t>::MIN;
            const MAX: $t = <$t>::MAX;
            #[inline(always)]
            fn key(self) -> $key {
                self as $key
            }
            #[inline(always)]
            fn from_key(key: $key) -> $t {
                key as $t
            }
        }
    )*};
}
int_sample!(i64 => i64, u64 => u64);
// WebAssembly has no narrow registers and would mask every comparison. Elsewhere the narrow key gives
// a vector more lanes.
#[cfg(target_arch = "wasm32")]
int_sample!(u8 => u32, u16 => u32);
#[cfg(not(target_arch = "wasm32"))]
int_sample!(u8 => u8, u16 => u16);

impl<T: Sample> BandStatAcc<T> {
    /// Record `samples` in a single scalar loop.
    #[inline(always)]
    pub(super) fn record_each(&mut self, samples: impl Iterator<Item = T>, nodata: Option<T>) {
        let mut s = BandStatAcc {
            any_valid: self.any_valid,
            any_nodata: self.any_nodata,
            min: self.min.key(),
            max: self.max.key(),
        };
        for v in samples {
            s.record(v.key(), nodata == Some(v));
        }
        *self = Self {
            any_valid: s.any_valid,
            any_nodata: s.any_nodata,
            min: T::from_key(s.min),
            max: T::from_key(s.max),
        };
    }

    /// [`Self::record_row`] for integers, whose only nodata is `nodata` itself.
    #[inline(always)]
    pub(super) fn record_ints(&mut self, row: &[T], nodata: Option<T>) {
        if single_pass::<T>() {
            return self.record_each(row.iter().copied(), nodata);
        }
        match nodata {
            Some(nd) => self.record_row(row, |v| v == nd),
            None => self.record_row(row, |_| false),
        };
    }
}

impl<F: FloatSample> BandStatAcc<F> {
    /// Fill `dst` with `samples` in a single pass, with a loop of its own when there is no nodata.
    #[inline(always)]
    pub(super) fn fill_row(
        &mut self,
        dst: &mut [F],
        samples: impl Iterator<Item = F>,
        finite_nodata: Option<F>,
    ) {
        let mut s = *self;
        let rows = dst.iter_mut().zip(samples);
        if finite_nodata.is_some() {
            for (out, sample) in rows {
                let (v, is_nd) = sample.check(finite_nodata);
                *out = v;
                s.record(v, is_nd);
            }
        } else {
            for (out, sample) in rows {
                let (v, is_nd) = sample.check(None);
                *out = v;
                s.record(v, is_nd);
            }
        }
        *self = s;
    }

    #[inline(always)]
    pub(super) fn finalize(self) -> BlockStats {
        finalize_stats(
            self.any_valid,
            self.any_nodata,
            self.min.to_stat(),
            self.max.to_stat(),
        )
    }
}

/// Decoded output in one float width: its slab, nodata rules and band variants.
pub(crate) trait FloatSample: Sample {
    type Slab: std::ops::DerefMut<Target = [Self]>;

    /// The value as a [`BlockStats`] extremum.
    fn to_stat(self) -> f32;
    fn new_slab(pixels: usize) -> Self::Slab;
    /// Canonical `NaN` and `true` when the value is `NaN` or nodata.
    fn check(self, finite_nodata: Option<Self>) -> (Self, bool);
    /// Normalize complex `(re, im)` against `finite_nodata` and record its amplitude in `stat`.
    fn check_complex(
        re: Self,
        im: Self,
        finite_nodata: Option<Self>,
        stat: &mut BandStatAcc<Self>,
    ) -> (Self, Self);
    fn into_band_data(slab: Self::Slab) -> BandData;
    fn into_complex_band_data(re: Self::Slab, im: Self::Slab) -> BandData;
}

macro_rules! float_sample {
    ($f:ident, $key:ident, $check_val:ident, $check_complex:ident, $slab:ty, $new_slab:expr, $to_stat:expr,
     |$d:ident| $band:expr, |$re:ident, $im:ident| $complex_band:expr) => {
        #[inline(always)]
        pub(super) fn $check_val(v: $f, finite_nodata: Option<$f>) -> ($f, bool) {
            let is_nd = if single_pass::<$f>() {
                v.is_nan() || finite_nodata.is_some_and(|nd| v == nd)
            } else {
                // Without branches, for loops to vectorize. `NaN` equals nothing, so means "none".
                v.is_nan() | (v == finite_nodata.unwrap_or($f::NAN))
            };
            (if is_nd { $f::NAN } else { v }, is_nd)
        }

        /// Normalize complex `(re, im)` against `finite_nodata` and update `BlockStats` on
        /// amplitude `hypot(re, im)`.
        #[inline(always)]
        pub(super) fn $check_complex(
            re_raw: $f,
            im_raw: $f,
            finite_nodata: Option<$f>,
            any_valid: &mut bool,
            any_nodata: &mut bool,
            min_amp: &mut $f,
            max_amp: &mut $f,
        ) -> ($f, $f) {
            if !re_raw.is_finite()
                || !im_raw.is_finite()
                || finite_nodata.is_some_and(|nd| re_raw == nd && (im_raw == 0.0 || im_raw == nd))
            {
                *any_nodata = true;
                ($f::NAN, $f::NAN)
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

        impl Sample for $f {
            type Key = $key;
            const MIN: $f = $f::NEG_INFINITY;
            const MAX: $f = $f::INFINITY;
            #[inline(always)]
            fn key(self) -> $key {
                let bits = self.to_bits() as $key;
                bits ^ ((bits >> ($key::BITS - 1)) & $key::MAX)
            }
            #[inline(always)]
            fn from_key(key: $key) -> $f {
                $f::from_bits((key ^ ((key >> ($key::BITS - 1)) & $key::MAX)) as _)
            }
        }

        impl FloatSample for $f {
            type Slab = $slab;

            #[inline(always)]
            fn to_stat(self) -> f32 {
                $to_stat(self)
            }
            #[inline(always)]
            fn new_slab(pixels: usize) -> $slab {
                $new_slab(pixels)
            }
            #[inline(always)]
            fn check(self, finite_nodata: Option<$f>) -> ($f, bool) {
                $check_val(self, finite_nodata)
            }
            #[inline(always)]
            fn check_complex(
                re: $f,
                im: $f,
                finite_nodata: Option<$f>,
                s: &mut BandStatAcc<$f>,
            ) -> ($f, $f) {
                $check_complex(
                    re,
                    im,
                    finite_nodata,
                    &mut s.any_valid,
                    &mut s.any_nodata,
                    &mut s.min,
                    &mut s.max,
                )
            }
            #[inline(always)]
            fn into_band_data($d: $slab) -> BandData {
                $band
            }
            #[inline(always)]
            fn into_complex_band_data($re: $slab, $im: $slab) -> BandData {
                $complex_band
            }
        }
    };
}

float_sample!(
    f32,
    i32,
    check_val,
    check_complex_f32,
    AlignedF32Slab,
    AlignedF32Slab::new_uninit,
    std::convert::identity,
    |d| BandData::F32(d),
    |re, im| BandData::ComplexF32 { re, im }
);
float_sample!(
    f64,
    i64,
    check_val_f64,
    check_complex_f64,
    Vec<f64>,
    |n| vec![0.0f64; n],
    clamp_f64_stat,
    |d| BandData::F64(d.into_boxed_slice()),
    |re, im| BandData::ComplexF64 {
        re: re.into_boxed_slice(),
        im: im.into_boxed_slice(),
    }
);

#[inline(always)]
pub(super) fn clamp_f64_stat(v: f64) -> f32 {
    if !v.is_finite() {
        v as f32
    } else {
        (v as f32).clamp(f32::MIN, f32::MAX)
    }
}

/// Mask complex nodata across a whole band in place, returning its amplitude statistics.
pub(crate) fn mask_complex_nodata<F: FloatSample>(
    re: &mut [F],
    im: &mut [F],
    finite_nodata: Option<F>,
) -> BlockStats {
    let mut stat = BandStatAcc::<F>::EMPTY;
    normalize_complex_row(re, im, finite_nodata, false, &mut stat);
    stat.finalize()
}

/// Read one `$t` from its raw bytes in the tile's byte order.
macro_rules! read_word {
    ($t:ident, $bytes:expr, $byte_order:expr) => {{
        let bytes = $bytes;
        match $byte_order {
            ByteOrder::Little => $t::from_le_bytes(bytes),
            ByteOrder::Big => $t::from_be_bytes(bytes),
        }
    }};
}
use read_word;

/// Read a complex sample as one `$t` with the real component in its low half. LibTIFF swaps the
/// entire Predictor 2 difference word, but raw samples swap each component.
macro_rules! read_complex_word {
    ($t:ident, $bytes:expr, $byte_order:expr, $horizontal:expr) => {{
        let word = read_word!($t, $bytes, $byte_order);
        if $byte_order == ByteOrder::Big && !$horizontal {
            word.rotate_left($t::BITS / 2)
        } else {
            word
        }
    }};
}
use read_complex_word;

/// Evaluate `$call` with `$bo` bound to the constant byte order, so each order gets its own loop. A
/// swap chosen per sample inside a shared loop slows most sample types.
macro_rules! per_byte_order {
    ($byte_order:expr, |$bo:ident| $call:expr) => {
        match $byte_order {
            ByteOrder::Little => {
                const $bo: ByteOrder = ByteOrder::Little;
                $call
            }
            ByteOrder::Big => {
                const $bo: ByteOrder = ByteOrder::Big;
                $call
            }
        }
    };
}
use per_byte_order;

/// Planar float bands from interleaved `N`-byte samples: `from_bytes` words, summed along each row
/// when `horizontal_diff`, then converted by `to_float`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn reconstruct_words<const N: usize, T: Copy + Default, F: FloatSample>(
    raw: &[u8],
    tile: ReconstructTileSpec,
    horizontal_diff: bool,
    finite_nodata: Option<F>,
    from_bytes: impl Fn([u8; N]) -> T,
    wrapping_add: impl Fn(T, T) -> T,
    to_float: impl Fn(T) -> F,
) -> Result<Vec<DecodedBand>, CodecError> {
    let ReconstructTileSpec {
        tile_w,
        tile_h,
        bands_in_tile,
        ..
    } = tile;
    let (pixels, samples_per_row, _) =
        validate_tile_buf(raw.len(), tile_w, tile_h, bands_in_tile, N)?;
    let (samples, _) = raw.as_chunks::<N>();
    let w = tile_w as usize;
    let mut slabs: Vec<F::Slab> = (0..bands_in_tile).map(|_| F::new_slab(pixels)).collect();
    let mut stats = vec![BandStatAcc::<F>::EMPTY; bands_in_tile];

    for y in 0..tile_h as usize {
        let row = &samples[y * samples_per_row..(y + 1) * samples_per_row];
        // Band-outer per row: stats stay in registers; per-band sample order is unchanged.
        for (b, (slab, stat)) in slabs.iter_mut().zip(stats.iter_mut()).enumerate() {
            let dst = &mut slab[y * w..(y + 1) * w];
            let mut acc = T::default();
            let mut sample = |bytes| {
                let sample = from_bytes(bytes);
                to_float(if horizontal_diff {
                    acc = wrapping_add(acc, sample);
                    acc
                } else {
                    sample
                })
            };
            if single_pass::<F>() {
                // Each loop has the form that runs faster on WebAssembly.
                if finite_nodata.is_some() {
                    let pixels = row.chunks_exact(bands_in_tile);
                    stat.fill_row(dst, pixels.map(|pixel| sample(pixel[b])), finite_nodata);
                } else {
                    let samples = (0..w).map(|x| sample(row[x * bands_in_tile + b]));
                    stat.fill_row(dst, samples, None);
                }
                continue;
            }
            fill_row(dst, stat, finite_nodata, |x, block| {
                let pixels = row[x * bands_in_tile..].chunks_exact(bands_in_tile);
                for (out, pixel) in block.iter_mut().zip(pixels) {
                    *out = sample(pixel[b]);
                }
            });
        }
    }
    Ok(float_bands::<F>(slabs, stats, tile_w, tile_h))
}

/// Planar `(re, im)` bands from interleaved `N`-byte complex words, summed along each row when
/// `horizontal_diff`, then split by `components`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn reconstruct_complex_words<const N: usize, T: Copy + Default, F: FloatSample>(
    raw: &[u8],
    tile: ReconstructTileSpec,
    horizontal_diff: bool,
    finite_nodata: Option<F>,
    preserve_components: bool,
    from_bytes: impl Fn([u8; N]) -> T,
    wrapping_add: impl Fn(T, T) -> T,
    components: impl Fn(T) -> (F, F),
) -> Result<Vec<DecodedBand>, CodecError> {
    let ReconstructTileSpec {
        tile_w,
        tile_h,
        bands_in_tile,
        ..
    } = tile;
    let (_, samples_per_row, _) = validate_tile_buf(raw.len(), tile_w, tile_h, bands_in_tile, N)?;
    let (samples, _) = raw.as_chunks::<N>();
    let mut bands = ComplexBands::<F>::new(tile);
    for y in 0..tile_h as usize {
        let row = &samples[y * samples_per_row..(y + 1) * samples_per_row];
        // Band-outer per row: stats stay in registers; per-band sample order is unchanged.
        for b in 0..bands_in_tile {
            let mut acc = T::default();
            let pixel = |x| {
                let sample = from_bytes(row[x * bands_in_tile + b]);
                components(if horizontal_diff {
                    acc = wrapping_add(acc, sample);
                    acc
                } else {
                    sample
                })
            };
            bands.fill_row(b, y, finite_nodata, preserve_components, pixel);
        }
    }
    Ok(bands.finish())
}

/// Normalize one decoded complex row and record its amplitudes. On WebAssembly one copy serves every
/// predictor and byte order: V8 inlines `hypot` where a loop was hot when it optimized it, which
/// leaves a loop per predictor slow for all but the first.
#[inline(never)]
fn normalize_complex_row<F: FloatSample>(
    re: &mut [F],
    im: &mut [F],
    finite_nodata: Option<F>,
    preserve_components: bool,
    stat: &mut BandStatAcc<F>,
) {
    let mut s = *stat;
    for (re, im) in re.iter_mut().zip(im) {
        let normalized = F::check_complex(*re, *im, finite_nodata, &mut s);
        if !preserve_components {
            (*re, *im) = normalized;
        }
    }
    *stat = s;
}

/// Paired `(re, im)` slabs and amplitude statistics of the bands of one complex tile.
struct ComplexBands<F: FloatSample> {
    tile: ReconstructTileSpec,
    bands: Vec<(F::Slab, F::Slab, BandStatAcc<F>)>,
}

impl<F: FloatSample> ComplexBands<F> {
    /// Allocate the slabs of `tile`, whose dimensions the caller has validated.
    fn new(tile: ReconstructTileSpec) -> Self {
        let pixels = tile.tile_w as usize * tile.tile_h as usize;
        let band = |_| (F::new_slab(pixels), F::new_slab(pixels), BandStatAcc::EMPTY);
        Self {
            tile,
            bands: (0..tile.bands_in_tile).map(band).collect(),
        }
    }

    /// Fill row `y` of band `b` with `sample(x)`. `preserve_components` keeps the samples as
    /// stored while the statistics still skip nodata.
    #[inline(always)]
    fn fill_row(
        &mut self,
        b: usize,
        y: usize,
        finite_nodata: Option<F>,
        preserve_components: bool,
        mut sample: impl FnMut(usize) -> (F, F),
    ) {
        let w = self.tile.tile_w as usize;
        let (re, im, stat) = &mut self.bands[b];
        let re_row = &mut re[y * w..(y + 1) * w];
        let im_row = &mut im[y * w..(y + 1) * w];
        if cfg!(target_arch = "wasm32") {
            for (x, (re, im)) in re_row.iter_mut().zip(im_row.iter_mut()).enumerate() {
                (*re, *im) = sample(x);
            }
            normalize_complex_row(re_row, im_row, finite_nodata, preserve_components, stat);
            return;
        }
        let mut s = *stat;
        for (x, (re_out, im_out)) in re_row.iter_mut().zip(im_row).enumerate() {
            let (re, im) = sample(x);
            let normalized = F::check_complex(re, im, finite_nodata, &mut s);
            (*re_out, *im_out) = if preserve_components {
                (re, im)
            } else {
                normalized
            };
        }
        *stat = s;
    }

    fn finish(self) -> Vec<DecodedBand> {
        self.bands
            .into_iter()
            .map(|(re, im, stat)| DecodedBand {
                data: F::into_complex_band_data(re, im),
                width: self.tile.tile_w,
                height: self.tile.tile_h,
                stats: stat.finalize(),
            })
            .collect()
    }
}

/// Statistics of a band of small samples from the set of values it contains. Marking a value takes one
/// store per sample, cheaper than any comparison. `sample(i)` gives value `i` and whether it is nodata.
fn stats_of_seen(seen: &[bool], sample: impl Fn(usize) -> (f32, bool)) -> BlockStats {
    let mut stat = BandStatAcc::<f32>::EMPTY;
    for (i, _) in seen.iter().enumerate().filter(|(_, seen)| **seen) {
        let (v, is_nd) = sample(i);
        stat.record(v, is_nd);
    }
    stat.finalize()
}

/// Whether samples of type `T` are decoded, checked and measured in one scalar loop, rather than in
/// separate loops that vectorize. WebAssembly is linked for size, which leaves separate loops scalar
/// too, and baseline x86-64 has vector extrema for the narrow integers only.
const fn single_pass<T>() -> bool {
    cfg!(target_arch = "wasm32") || (cfg!(not(target_arch = "aarch64")) && size_of::<T>() > 2)
}

/// Samples decoded at a time, few enough for a serial prefix sum to overlap the vector loops that
/// normalize and measure its output.
const BLOCK: usize = 48;

/// Fill one band's row, normalizing nodata and recording statistics. `decode(x, block)` decodes the
/// samples from column `x` on, called in column order.
#[inline(always)]
fn fill_row<F: FloatSample>(
    dst: &mut [F],
    stat: &mut BandStatAcc<F>,
    finite_nodata: Option<F>,
    mut decode: impl FnMut(usize, &mut [F]),
) {
    let mut block = [F::default(); BLOCK];
    for (i, dst) in dst.chunks_mut(BLOCK).enumerate() {
        let block = &mut block[..dst.len()];
        decode(i * BLOCK, block);
        if stat.record_row(block, |v| v.check(finite_nodata).1) {
            for (out, v) in dst.iter_mut().zip(&*block) {
                *out = v.check(finite_nodata).0;
            }
        } else {
            dst.copy_from_slice(block);
        }
    }
}

impl<T: Sample> BandStatAcc<T> {
    pub(super) const EMPTY: Self = Self {
        any_valid: false,
        any_nodata: false,
        min: T::MAX,
        max: T::MIN,
    };

    /// Record samples and return whether `is_nd` marks any of them as nodata. Nodata counts in the
    /// range as a sample known to be valid, which leaves a loop without branches that vectorizes.
    #[inline(always)]
    pub(super) fn record_row(&mut self, row: &[T], is_nd: impl Fn(T) -> bool) -> bool {
        let valid = if self.any_valid {
            self.min.key()
        } else if let Some(v) = row.iter().find(|v| !is_nd(**v)) {
            v.key()
        } else {
            self.any_nodata |= !row.is_empty();
            return !row.is_empty();
        };
        let (mut min, mut max) = (self.min.key(), self.max.key());
        // As wide as the key, so the flag needs no conversion between lane widths.
        let mut any_nodata = T::Key::from(false);
        for &v in row {
            let nd = is_nd(v);
            let key = if nd { valid } else { v.key() };
            min = min.min(key);
            max = max.max(key);
            any_nodata |= T::Key::from(nd);
        }
        self.min = T::from_key(min);
        self.max = T::from_key(max);
        self.any_valid = true;
        let any_nodata = any_nodata != T::Key::from(false);
        self.any_nodata |= any_nodata;
        any_nodata
    }
}

/// Wrap planar slabs and their running statistics as decoded bands.
#[inline(always)]
fn float_bands<F: FloatSample>(
    slabs: Vec<F::Slab>,
    stats: Vec<BandStatAcc<F>>,
    width: u32,
    height: u32,
) -> Vec<DecodedBand> {
    slabs
        .into_iter()
        .zip(stats)
        .map(|(slab, stat)| DecodedBand {
            data: F::into_band_data(slab),
            width,
            height,
            stats: stat.finalize(),
        })
        .collect()
}

// ============================================================================
// Shared Byte-Level Prefix-Sum Kernels (NEON / AVX2 / WASM simd128 / Scalar)
// ============================================================================

/// Portable SIMD 16-lane Kogge-Stone prefix sum for stride-1 byte streams.
///
pub(super) fn map_deltiff_err(e: deltiff::Error) -> CodecError {
    map_deltiff_err_at(e, 0, "")
}

/// [`map_deltiff_err`] reporting `got` bytes on a layout overflow and prefixing other messages.
fn map_deltiff_err_at(e: deltiff::Error, got: usize, prefix: &str) -> CodecError {
    match e {
        deltiff::Error::BufferTooSmall { needed, got, .. } => CodecError::SizeMismatch {
            expected: needed,
            got,
        },
        deltiff::Error::LayoutOverflow => CodecError::SizeMismatch {
            expected: usize::MAX,
            got,
        },
        other => CodecError::Unsupported(format!("{prefix}{other}")),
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
    deltiff::Predictor2::new(layout, width, order)
        .decode_in_place(raw)
        .map_err(map_deltiff_err)
}

pub(super) fn deltiff_prefix_sum_row(row: &mut [u8], stride: usize) {
    if row.len() <= stride || stride == 0 {
        return;
    }
    if row.len().is_multiple_of(stride)
        && let Ok(layout) = deltiff::Layout::new(row.len() / stride, 1, stride)
        && deltiff::Predictor2::new(
            layout,
            deltiff::SampleWidth::One,
            deltiff::ByteOrder::Little,
        )
        .decode_row_in_place(row)
        .is_ok()
    {
        return;
    }
    for i in stride..row.len() {
        row[i] = row[i].wrapping_add(row[i - stride]);
    }
}

#[inline]
pub(super) fn finalize_deltiff_stats(s: deltiff::F32Stats) -> BlockStats {
    finalize_stats(s.any_valid, s.any_nodata, s.min, s.max)
}

#[cfg(test)]
mod unit_tests;
