//! Predictor 3 (TIFF Technical Note 3 floating-point byte-unshuffle) decoders, SIMD kernels,
//! and forward encoders.

use crate::ByteOrder;

use super::pred1::{
    f16_to_f32, quantize_f16_nodata, reconstruct_f16_uncompressed, reconstruct_f64_uncompressed,
};
use super::{
    BandStatAcc, check_complex_f32, check_complex_f64, check_val, check_val_f64,
    deltiff_prefix_sum_row, map_deltiff_err, validate_tile_buf,
};
use crate::CodecError;
use crate::slab::{AlignedF32Slab, BandData, DecodedBand};

// ============================================================================
// ARM64 NEON Unshuffle Kernels
// ============================================================================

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
    let (pixels, _, _) = validate_tile_buf(raw.len(), tile_w, tile_h, bands_in_tile, 4)?;
    let finite_nodata = nodata.filter(|v| !v.is_nan());

    let mut bands = Vec::with_capacity(bands_in_tile);
    if bands_in_tile == 1 {
        let mut slab = AlignedF32Slab::new_uninit(pixels);
        if pixels > 0 {
            let layout = deltiff::Layout::new(tile_w as usize, tile_h as usize, 1)
                .map_err(map_deltiff_err)?;
            deltiff::predictor3::decode_to_planar_in_place(raw, layout, slab.as_mut_slice())
                .map_err(map_deltiff_err)?;
        }
        let mut acc = BandStatAcc::<f32>::EMPTY;
        for slot in slab.as_mut_slice().iter_mut() {
            let (v, is_nd) = check_val(*slot, finite_nodata);
            *slot = v;
            acc.record(v, is_nd);
        }
        bands.push(DecodedBand {
            data: BandData::F32(slab),
            width: tile_w,
            height: tile_h,
            stats: acc.finalize(),
        });
    } else {
        let mut planar = vec![0.0f32; pixels * bands_in_tile];
        if pixels > 0 {
            let layout = deltiff::Layout::new(tile_w as usize, tile_h as usize, bands_in_tile)
                .map_err(map_deltiff_err)?;
            deltiff::predictor3::decode_to_planar_in_place(raw, layout, &mut planar)
                .map_err(map_deltiff_err)?;
        }
        for b in 0..bands_in_tile {
            let mut slab = AlignedF32Slab::new_uninit(pixels);
            let mut acc = BandStatAcc::<f32>::EMPTY;
            for (dst, &src) in slab
                .as_mut_slice()
                .iter_mut()
                .zip(&planar[b * pixels..(b + 1) * pixels])
            {
                let (v, is_nd) = check_val(src, finite_nodata);
                *dst = v;
                acc.record(v, is_nd);
            }
            bands.push(DecodedBand {
                data: BandData::F32(slab),
                width: tile_w,
                height: tile_h,
                stats: acc.finalize(),
            });
        }
    }
    Ok(bands)
}

/// Reconstruct IEEE 754 `float16` (Predictor 1, Predictor 2, or 2-plane Predictor 3) -> `BandData::F32`.
#[allow(clippy::too_many_arguments)]
fn reconstruct_float_pred<Out, Slab, const B: usize>(
    raw: &mut [u8],
    tile_w: u32,
    tile_h: u32,
    bands_in_tile: usize,
    is_floating_point: bool,
    mut slabs: Vec<Slab>,
    empty_stat: BandStatAcc<Out>,
    mut check: impl FnMut(Out) -> (Out, bool),
    mut from_planes: impl FnMut(&[u8], usize, usize) -> Out,
    mut decode_int_row: impl FnMut(&[[u8; B]], usize, &mut [Out], &mut BandStatAcc<Out>),
    to_band: impl Fn(Slab, BandStatAcc<Out>) -> DecodedBand,
) -> Result<Vec<DecodedBand>, CodecError>
where
    Out: Copy + PartialOrd,
    Slab: std::ops::DerefMut<Target = [Out]>,
{
    const { assert!(B == 2 || B == 8) };
    let (_, samples_per_row, row_bytes) =
        validate_tile_buf(raw.len(), tile_w, tile_h, bands_in_tile, B)?;
    let w = tile_w as usize;
    let h = tile_h as usize;
    let mut stats = vec![empty_stat; bands_in_tile];

    if is_floating_point {
        for y in 0..h {
            let row = &mut raw[y * row_bytes..(y + 1) * row_bytes];
            deltiff_prefix_sum_row(row, bands_in_tile);
            let row = &*row;
            // Band-outer per row: stats stay in registers; per-band sample order is unchanged.
            for (b, (slab, stat)) in slabs.iter_mut().zip(stats.iter_mut()).enumerate() {
                let dst = &mut slab[y * w..(y + 1) * w];
                let mut s = *stat;
                for (x, out) in dst.iter_mut().enumerate() {
                    let (v, is_nd) =
                        check(from_planes(row, samples_per_row, x * bands_in_tile + b));
                    *out = v;
                    s.record(v, is_nd);
                }
                *stat = s;
            }
        }
    } else {
        for y in 0..h {
            let (row, _) = raw[y * row_bytes..(y + 1) * row_bytes].as_chunks::<B>();
            for (b, (slab, stat)) in slabs.iter_mut().zip(stats.iter_mut()).enumerate() {
                let mut s = *stat;
                decode_int_row(row, b, &mut slab[y * w..(y + 1) * w], &mut s);
                *stat = s;
            }
        }
    }

    Ok(slabs
        .into_iter()
        .zip(stats)
        .map(|(slab, stat)| to_band(slab, stat))
        .collect())
}

pub fn reconstruct_f16(
    raw: &mut [u8],
    tile_w: u32,
    tile_h: u32,
    bands_in_tile: usize,
    byte_order: ByteOrder,
    predictor: crate::Predictor,
    nodata: Option<f32>,
) -> Result<Vec<DecodedBand>, CodecError> {
    let is_fp = match predictor {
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
    let (pixels, _, _) = validate_tile_buf(raw.len(), tile_w, tile_h, bands_in_tile, 2)?;
    let finite_nodata = nodata.filter(|v| !v.is_nan()).map(quantize_f16_nodata);
    let slabs = (0..bands_in_tile)
        .map(|_| AlignedF32Slab::new_uninit(pixels))
        .collect();
    reconstruct_float_pred::<f32, AlignedF32Slab, 2>(
        raw,
        tile_w,
        tile_h,
        bands_in_tile,
        is_fp,
        slabs,
        BandStatAcc::<f32>::EMPTY,
        |v| check_val(v, finite_nodata),
        |row, spr, idx| f16_to_f32(u16::from_be_bytes([row[idx], row[spr + idx]])),
        |row, b, dst, s| {
            let mut acc = 0u16;
            for (x, out) in dst.iter_mut().enumerate() {
                let bytes = row[x * bands_in_tile + b];
                let delta = match byte_order {
                    ByteOrder::Little => u16::from_le_bytes(bytes),
                    ByteOrder::Big => u16::from_be_bytes(bytes),
                };
                acc = acc.wrapping_add(delta);
                let (v, is_nd) = check_val(f16_to_f32(acc), finite_nodata);
                *out = v;
                s.record(v, is_nd);
            }
        },
        |slab, stat| DecodedBand {
            data: BandData::F32(slab),
            width: tile_w,
            height: tile_h,
            stats: stat.finalize(),
        },
    )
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
    let is_fp = match predictor {
        crate::Predictor::None => {
            return reconstruct_f64_uncompressed(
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
    let (pixels, _, _) = validate_tile_buf(raw.len(), tile_w, tile_h, bands_in_tile, 8)?;
    let finite_nodata = nodata.filter(|v| !v.is_nan());
    let slabs = (0..bands_in_tile).map(|_| vec![0.0f64; pixels]).collect();
    reconstruct_float_pred::<f64, Vec<f64>, 8>(
        raw,
        tile_w,
        tile_h,
        bands_in_tile,
        is_fp,
        slabs,
        BandStatAcc::<f64>::EMPTY,
        |v| check_val_f64(v, finite_nodata),
        |row, spr, idx| f64::from_le_bytes(std::array::from_fn(|k| row[(7 - k) * spr + idx])),
        |row, b, dst, s| {
            let mut acc = 0u64;
            for (x, out) in dst.iter_mut().enumerate() {
                let bytes = row[x * bands_in_tile + b];
                let delta = match byte_order {
                    ByteOrder::Little => u64::from_le_bytes(bytes),
                    ByteOrder::Big => u64::from_be_bytes(bytes),
                };
                acc = acc.wrapping_add(delta);
                let (v, is_nd) = check_val_f64(f64::from_bits(acc), finite_nodata);
                *out = v;
                s.record(v, is_nd);
            }
        },
        |data, stat| DecodedBand {
            data: BandData::F64(data.into_boxed_slice()),
            width: tile_w,
            height: tile_h,
            stats: stat.finalize(),
        },
    )
}

trait ComplexFloatSample: Copy {
    type Word: Copy + Default;
    type Chunk: Copy;
    type Slab: std::ops::DerefMut<Target = [Self]>;
    const COMP_BYTES: usize;
    const EMPTY_STAT: BandStatAcc<Self>;

    fn new_slab(pixels: usize) -> Self::Slab;
    fn nodata_from_f64(nd: Option<f64>) -> Option<Self>;
    fn from_planes(planes: &[&[u8]; 8], idx: usize) -> Self;
    fn as_chunks(raw: &[u8]) -> &[Self::Chunk];
    fn read_word(chunk: Self::Chunk, bo: ByteOrder, horizontal: bool) -> Self::Word;
    fn add_words(a: Self::Word, b: Self::Word) -> Self::Word;
    fn components(word: Self::Word) -> (Self, Self);
    fn check(
        re: Self,
        im: Self,
        nodata: Option<Self>,
        stat: &mut BandStatAcc<Self>,
    ) -> (Self, Self);
    fn into_band_data(re: Self::Slab, im: Self::Slab) -> BandData;
    fn finalize_stat(stat: BandStatAcc<Self>) -> crate::slab::BlockStats;
}

impl ComplexFloatSample for f32 {
    type Word = u64;
    type Chunk = [u8; 8];
    type Slab = AlignedF32Slab;
    const COMP_BYTES: usize = 4;
    const EMPTY_STAT: BandStatAcc<f32> = BandStatAcc::<f32>::EMPTY;

    #[inline(always)]
    fn new_slab(pixels: usize) -> Self::Slab {
        AlignedF32Slab::new_uninit(pixels)
    }
    #[inline(always)]
    fn nodata_from_f64(nd: Option<f64>) -> Option<f32> {
        nd.filter(|v| !v.is_nan()).map(|v| v as f32)
    }
    #[inline(always)]
    fn from_planes(planes: &[&[u8]; 8], idx: usize) -> f32 {
        f32::from_le_bytes([
            planes[3][idx],
            planes[2][idx],
            planes[1][idx],
            planes[0][idx],
        ])
    }
    #[inline(always)]
    fn as_chunks(raw: &[u8]) -> &[[u8; 8]] {
        raw.as_chunks::<8>().0
    }
    #[inline(always)]
    fn read_word(chunk: Self::Chunk, bo: ByteOrder, horizontal: bool) -> Self::Word {
        u64::from_le_bytes(super::complex_le_bytes(chunk, bo, horizontal))
    }
    #[inline(always)]
    fn add_words(a: Self::Word, b: Self::Word) -> Self::Word {
        a.wrapping_add(b)
    }
    #[inline(always)]
    fn components(word: Self::Word) -> (Self, Self) {
        (
            Self::from_bits(word as u32),
            Self::from_bits((word >> 32) as u32),
        )
    }
    #[inline(always)]
    fn check(re: f32, im: f32, nodata: Option<f32>, s: &mut BandStatAcc<f32>) -> (f32, f32) {
        check_complex_f32(
            re,
            im,
            nodata,
            &mut s.any_valid,
            &mut s.any_nodata,
            &mut s.min,
            &mut s.max,
        )
    }
    #[inline(always)]
    fn into_band_data(re: AlignedF32Slab, im: AlignedF32Slab) -> BandData {
        BandData::ComplexF32 { re, im }
    }
    #[inline(always)]
    fn finalize_stat(stat: BandStatAcc<f32>) -> crate::slab::BlockStats {
        stat.finalize()
    }
}

impl ComplexFloatSample for f64 {
    type Word = u128;
    type Chunk = [u8; 16];
    type Slab = Vec<f64>;
    const COMP_BYTES: usize = 8;
    const EMPTY_STAT: BandStatAcc<f64> = BandStatAcc::<f64>::EMPTY;

    #[inline(always)]
    fn new_slab(pixels: usize) -> Self::Slab {
        vec![0.0f64; pixels]
    }
    #[inline(always)]
    fn nodata_from_f64(nd: Option<f64>) -> Option<f64> {
        nd.filter(|v| !v.is_nan())
    }
    #[inline(always)]
    fn from_planes(planes: &[&[u8]; 8], idx: usize) -> f64 {
        f64::from_le_bytes(std::array::from_fn(|k| planes[7 - k][idx]))
    }
    #[inline(always)]
    fn as_chunks(raw: &[u8]) -> &[[u8; 16]] {
        raw.as_chunks::<16>().0
    }
    #[inline(always)]
    fn read_word(chunk: Self::Chunk, bo: ByteOrder, horizontal: bool) -> Self::Word {
        u128::from_le_bytes(super::complex_le_bytes(chunk, bo, horizontal))
    }
    #[inline(always)]
    fn add_words(a: Self::Word, b: Self::Word) -> Self::Word {
        a.wrapping_add(b)
    }
    #[inline(always)]
    fn components(word: Self::Word) -> (Self, Self) {
        (
            Self::from_bits(word as u64),
            Self::from_bits((word >> 64) as u64),
        )
    }
    #[inline(always)]
    fn check(re: f64, im: f64, nodata: Option<f64>, s: &mut BandStatAcc<f64>) -> (f64, f64) {
        check_complex_f64(
            re,
            im,
            nodata,
            &mut s.any_valid,
            &mut s.any_nodata,
            &mut s.min,
            &mut s.max,
        )
    }
    #[inline(always)]
    fn into_band_data(re: Vec<f64>, im: Vec<f64>) -> BandData {
        BandData::ComplexF64 {
            re: re.into_boxed_slice(),
            im: im.into_boxed_slice(),
        }
    }
    #[inline(always)]
    fn finalize_stat(stat: BandStatAcc<f64>) -> crate::slab::BlockStats {
        stat.finalize()
    }
}

fn reconstruct_complex_float_typed<S: ComplexFloatSample>(
    raw: &[u8],
    raw_mut: Option<&mut [u8]>,
    tile: super::ReconstructTileSpec,
    predictor: crate::Predictor,
    nodata_f64: Option<f64>,
    preserve_components: bool,
) -> Result<Vec<DecodedBand>, CodecError> {
    let super::ReconstructTileSpec {
        tile_w,
        tile_h,
        bands_in_tile,
        byte_order,
    } = tile;
    let (buf_mut, active_len) = match predictor {
        crate::Predictor::FloatingPoint => {
            let b = raw_mut.ok_or_else(|| {
                CodecError::Unsupported("Predictor::FloatingPoint requires a mutable buffer".into())
            })?;
            let len = b.len();
            (Some(b), len)
        }
        crate::Predictor::HorizontalInt | crate::Predictor::None => (None, raw.len()),
    };
    let (pixels, _, row_bytes) =
        validate_tile_buf(active_len, tile_w, tile_h, bands_in_tile, S::COMP_BYTES * 2)?;
    let w = tile_w as usize;
    let h = tile_h as usize;
    let comp_stride = 2usize
        .checked_mul(bands_in_tile)
        .ok_or(CodecError::SizeMismatch {
            expected: usize::MAX,
            got: active_len,
        })?;
    let samples_per_row = w.checked_mul(comp_stride).ok_or(CodecError::SizeMismatch {
        expected: usize::MAX,
        got: active_len,
    })?;

    let finite_nodata = S::nodata_from_f64(nodata_f64);
    let mut re_slabs: Vec<S::Slab> = (0..bands_in_tile).map(|_| S::new_slab(pixels)).collect();
    let mut im_slabs: Vec<S::Slab> = (0..bands_in_tile).map(|_| S::new_slab(pixels)).collect();
    let mut stats = vec![S::EMPTY_STAT; bands_in_tile];

    let sample = |re, im, stat: &mut BandStatAcc<S>| {
        let normalized = S::check(re, im, finite_nodata, stat);
        if preserve_components {
            (re, im)
        } else {
            normalized
        }
    };

    match predictor {
        crate::Predictor::FloatingPoint => {
            let Some(buf) = buf_mut else {
                return Err(CodecError::Unsupported(
                    "Predictor::FloatingPoint requires a mutable buffer".into(),
                ));
            };
            for y in 0..h {
                let row = &mut buf[y * row_bytes..(y + 1) * row_bytes];
                deltiff_prefix_sum_row(row, comp_stride);
                let row = &*row;
                // Byte planes sliced once per row (unused trailing planes stay empty).
                let planes: [&[u8]; 8] = std::array::from_fn(|k| {
                    row.get(k * samples_per_row..(k + 1) * samples_per_row)
                        .unwrap_or(&[])
                });
                let row_off = y * w;
                // Band-outer per row: stats stay in registers; per-band sample order is unchanged.
                for (b, (slab, stat)) in re_slabs.iter_mut().zip(stats.iter_mut()).enumerate() {
                    let re_row = &mut slab[row_off..row_off + w];
                    let mut s = *stat;
                    let im_row = &mut im_slabs[b][row_off..row_off + w];
                    for (x, (re_out, im_out)) in re_row.iter_mut().zip(im_row).enumerate() {
                        let idx_re = (x * bands_in_tile + b) * 2;
                        let re_raw = S::from_planes(&planes, idx_re);
                        let im_raw = S::from_planes(&planes, idx_re + 1);
                        (*re_out, *im_out) = sample(re_raw, im_raw, &mut s);
                    }
                    *stat = s;
                }
            }
        }
        crate::Predictor::HorizontalInt | crate::Predictor::None => {
            let horizontal = matches!(predictor, crate::Predictor::HorizontalInt);
            let chunks = S::as_chunks(raw);
            for y in 0..h {
                let row_off = y * w;
                // Band-outer per row: stats stay in registers; per-band sample order is unchanged.
                for (b, (slab, stat)) in re_slabs.iter_mut().zip(stats.iter_mut()).enumerate() {
                    let re_row = &mut slab[row_off..row_off + w];
                    let mut s = *stat;
                    let im_row = &mut im_slabs[b][row_off..row_off + w];
                    let mut acc = S::Word::default();
                    for (x, (re_out, im_out)) in re_row.iter_mut().zip(im_row).enumerate() {
                        let idx = (row_off + x) * bands_in_tile + b;
                        let mut word = S::read_word(chunks[idx], byte_order, horizontal);
                        if horizontal {
                            word = S::add_words(acc, word);
                            acc = word;
                        }
                        let (re, im) = S::components(word);
                        (*re_out, *im_out) = sample(re, im, &mut s);
                    }
                    *stat = s;
                }
            }
        }
    }

    Ok(re_slabs
        .into_iter()
        .zip(im_slabs)
        .enumerate()
        .map(|(b, (re, im))| DecodedBand {
            data: S::into_band_data(re, im),
            width: tile_w,
            height: tile_h,
            stats: S::finalize_stat(stats[b]),
        })
        .collect())
}

/// Reconstruct complex floating-point tiles (`CFloat32` when `!is_f64`, `CFloat64` when `is_f64`)
/// across Predictor 1 (`None`), Predictor 2 (`HorizontalInt`), and Predictor 3 (`FloatingPoint`)
/// deinterleaving `(re, im)` into paired planar slabs.
pub fn reconstruct_complex_float(
    raw: &[u8],
    raw_mut: Option<&mut [u8]>,
    tile: super::ReconstructTileSpec,
    is_f64: bool,
    predictor: crate::Predictor,
    nodata_f64: Option<f64>,
) -> Result<Vec<DecodedBand>, CodecError> {
    reconstruct_complex_float_impl(raw, raw_mut, tile, is_f64, predictor, nodata_f64, false)
}

pub(crate) fn reconstruct_complex_float_impl(
    raw: &[u8],
    raw_mut: Option<&mut [u8]>,
    tile: super::ReconstructTileSpec,
    is_f64: bool,
    predictor: crate::Predictor,
    nodata_f64: Option<f64>,
    preserve_components: bool,
) -> Result<Vec<DecodedBand>, CodecError> {
    if is_f64 {
        reconstruct_complex_float_typed::<f64>(
            raw,
            raw_mut,
            tile,
            predictor,
            nodata_f64,
            preserve_components,
        )
    } else {
        reconstruct_complex_float_typed::<f32>(
            raw,
            raw_mut,
            tile,
            predictor,
            nodata_f64,
            preserve_components,
        )
    }
}

// ============================================================================
// Forward Predictor 3 encoders (delegated to `deltiff`)
// ============================================================================

const MAX_RETAINED_PRED3_SCRATCH_BYTES: usize = 4 * 1024 * 1024;

thread_local! {
    static PRED3_ENCODE_SCRATCH: std::cell::RefCell<Vec<u8>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

fn encode_predictor3_le(
    bytes_per_sample: usize,
    buf: &mut [u8],
    tile_w: u32,
    tile_h: u32,
    bands_in_tile: usize,
) -> Result<(), CodecError> {
    let buf_len = buf.len();
    let map_err = |e: deltiff::Error| match e {
        deltiff::Error::BufferTooSmall { needed, got, .. } => CodecError::SizeMismatch {
            expected: needed,
            got,
        },
        deltiff::Error::LayoutOverflow => CodecError::SizeMismatch {
            expected: usize::MAX,
            got: buf_len,
        },
        other => CodecError::Unsupported(format!("encode_predictor3: {other}")),
    };
    let width = deltiff::FloatWidth::try_from(bytes_per_sample).map_err(map_err)?;
    let layout =
        deltiff::Layout::new(tile_w as usize, tile_h as usize, bands_in_tile).map_err(map_err)?;
    let needed_scratch = deltiff::predictor3::scratch_len(layout, width);
    // Reuse a bounded thread-local scanline scratch buffer instead of allocating per tile.
    PRED3_ENCODE_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        if scratch.len() < needed_scratch {
            scratch.resize(needed_scratch, 0);
        }
        let res = deltiff::predictor3::encode_chunky_in_place(
            buf,
            layout,
            width,
            deltiff::ByteOrder::Little,
            &mut scratch[..needed_scratch],
        );
        if scratch.capacity() > MAX_RETAINED_PRED3_SCRATCH_BYTES {
            scratch.truncate(MAX_RETAINED_PRED3_SCRATCH_BYTES);
            scratch.shrink_to(MAX_RETAINED_PRED3_SCRATCH_BYTES);
        }
        res.map_err(map_err)
    })
}

/// Apply TIFF Technical Note 3 floating-point Predictor 3 (MSB-first 4-plane byte shuffle +
/// horizontal byte differencing with stride `bands_in_tile`) in-place on little-endian `f32` samples.
pub fn encode_predictor3_f32(
    buf: &mut [u8],
    tile_w: u32,
    tile_h: u32,
    bands_in_tile: usize,
) -> Result<(), CodecError> {
    encode_predictor3_le(4, buf, tile_w, tile_h, bands_in_tile)
}

/// Apply TIFF Technical Note 3 floating-point Predictor 3 (MSB-first 8-plane byte shuffle +
/// horizontal byte differencing with stride `bands_in_tile`) in-place on little-endian `f64` samples.
pub fn encode_predictor3_f64(
    buf: &mut [u8],
    tile_w: u32,
    tile_h: u32,
    bands_in_tile: usize,
) -> Result<(), CodecError> {
    encode_predictor3_le(8, buf, tile_w, tile_h, bands_in_tile)
}

/// Apply TIFF Technical Note 3 floating-point Predictor 3 (MSB-first 2-plane byte shuffle +
/// horizontal byte differencing with stride `bands_in_tile`) in-place on little-endian `f16` samples.
pub fn encode_predictor3_f16(
    buf: &mut [u8],
    tile_w: u32,
    tile_h: u32,
    bands_in_tile: usize,
) -> Result<(), CodecError> {
    encode_predictor3_le(2, buf, tile_w, tile_h, bands_in_tile)
}

#[cfg(test)]
mod tests;
