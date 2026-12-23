//! Predictor 3 (TIFF Technical Note 3 floating-point byte-unshuffle) decoders, SIMD kernels,
//! and forward encoders.

use crate::ByteOrder;

use super::pred1::{f16_to_f32, quantize_f16_nodata, reconstruct_f16_words, reconstruct_f64_words};
use super::{
    BandStatAcc, ComplexBands, FloatSample, ReconstructTileSpec, deltiff_prefix_sum_row, fill_row,
    finalize_deltiff_stats, float_bands, map_deltiff_err, map_deltiff_err_at, per_byte_order,
    read_complex_word, read_word, reconstruct_complex_words, single_pass, validate_tile_buf,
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

    // The common single-band path needs only the returned Vec and pixel storage.
    if bands_in_tile == 1 && pixels > 0 {
        let layout =
            deltiff::Layout::new(tile_w as usize, tile_h as usize, 1).map_err(map_deltiff_err)?;
        let mut slab = AlignedF32Slab::new_uninit(pixels);
        let mut stats = [deltiff::F32Stats::EMPTY];
        deltiff::stats::decode_predictor3_in_place(
            raw,
            layout,
            &mut [slab.as_mut_slice()],
            &mut stats,
            finite_nodata,
        )
        .map_err(map_deltiff_err)?;
        return Ok(vec![DecodedBand {
            data: BandData::F32(slab),
            width: tile_w,
            height: tile_h,
            stats: finalize_deltiff_stats(stats[0]),
        }]);
    }

    let mut slabs: Vec<AlignedF32Slab> = (0..bands_in_tile)
        .map(|_| AlignedF32Slab::new_uninit(pixels))
        .collect();
    let mut stats = vec![deltiff::F32Stats::EMPTY; bands_in_tile];

    if pixels > 0 {
        let layout = deltiff::Layout::new(tile_w as usize, tile_h as usize, bands_in_tile)
            .map_err(map_deltiff_err)?;
        let mut dst_slices: Vec<&mut [f32]> = slabs.iter_mut().map(|s| s.as_mut_slice()).collect();
        deltiff::stats::decode_predictor3_in_place(
            raw,
            layout,
            &mut dst_slices,
            &mut stats,
            finite_nodata,
        )
        .map_err(map_deltiff_err)?;
    }

    Ok(slabs
        .into_iter()
        .zip(stats)
        .map(|(data, s)| DecodedBand {
            data: BandData::F32(data),
            width: tile_w,
            height: tile_h,
            stats: finalize_deltiff_stats(s),
        })
        .collect())
}

/// The `N` byte planes of one row, least significant first so joining them needs no byte swap, which
/// wasm lacks. Slicing each to the same length leaves one bounds check per sample.
#[inline(always)]
fn byte_planes<const N: usize>(row: &[u8], samples_per_row: usize) -> [&[u8]; N] {
    std::array::from_fn(|k| &row[(N - 1 - k) * samples_per_row..][..samples_per_row])
}

/// Undo byte-plane Predictor 3 row by row; `from_planes(planes, index)` joins one sample's bytes.
#[inline(never)]
fn reconstruct_float_planes<const N: usize, F: FloatSample>(
    raw: &mut [u8],
    tile: ReconstructTileSpec,
    finite_nodata: Option<F>,
    from_planes: impl Fn([&[u8]; N], usize) -> F,
) -> Result<Vec<DecodedBand>, CodecError> {
    let ReconstructTileSpec {
        tile_w,
        tile_h,
        bands_in_tile,
        ..
    } = tile;
    let (pixels, samples_per_row, row_bytes) =
        validate_tile_buf(raw.len(), tile_w, tile_h, bands_in_tile, N)?;
    let w = tile_w as usize;
    let mut slabs: Vec<F::Slab> = (0..bands_in_tile).map(|_| F::new_slab(pixels)).collect();
    let mut stats = vec![BandStatAcc::<F>::EMPTY; bands_in_tile];

    for y in 0..tile_h as usize {
        let row = &mut raw[y * row_bytes..(y + 1) * row_bytes];
        deltiff_prefix_sum_row(row, bands_in_tile);
        let planes = byte_planes(row, samples_per_row);
        // Band-outer per row: stats stay in registers; per-band sample order is unchanged.
        for (b, (slab, stat)) in slabs.iter_mut().zip(stats.iter_mut()).enumerate() {
            let dst = &mut slab[y * w..(y + 1) * w];
            let sample = |x| from_planes(planes, x * bands_in_tile + b);
            if single_pass::<F>() {
                stat.fill_row(dst, (0..w).map(sample), finite_nodata);
                continue;
            }
            fill_row(dst, stat, finite_nodata, |x, block| {
                for (i, out) in block.iter_mut().enumerate() {
                    *out = sample(x + i);
                }
            });
        }
    }
    Ok(float_bands::<F>(slabs, stats, tile_w, tile_h))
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
    let tile = ReconstructTileSpec {
        tile_w,
        tile_h,
        bands_in_tile,
        byte_order,
    };
    match predictor {
        crate::Predictor::None => reconstruct_f16_words(raw, tile, false, nodata),
        crate::Predictor::HorizontalInt => reconstruct_f16_words(raw, tile, true, nodata),
        crate::Predictor::FloatingPoint => reconstruct_float_planes(
            raw,
            tile,
            nodata.filter(|v| !v.is_nan()).map(quantize_f16_nodata),
            |planes, i| f16_to_f32(u16::from_le_bytes(planes.map(|p| p[i]))),
        ),
    }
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
    let tile = ReconstructTileSpec {
        tile_w,
        tile_h,
        bands_in_tile,
        byte_order,
    };
    match predictor {
        crate::Predictor::None => reconstruct_f64_words(raw, tile, false, nodata),
        crate::Predictor::HorizontalInt => reconstruct_f64_words(raw, tile, true, nodata),
        crate::Predictor::FloatingPoint => {
            reconstruct_float_planes(raw, tile, nodata.filter(|v| !v.is_nan()), |planes, i| {
                f64::from_le_bytes(planes.map(|p| p[i]))
            })
        }
    }
}

/// Undo byte-plane Predictor 3 on interleaved `(re, im)` components.
#[inline(always)]
fn reconstruct_complex_planes<const N: usize, F: FloatSample>(
    buf: &mut [u8],
    tile: ReconstructTileSpec,
    finite_nodata: Option<F>,
    preserve_components: bool,
    from_planes: impl Fn([&[u8]; N], usize) -> F,
) -> Result<Vec<DecodedBand>, CodecError> {
    let ReconstructTileSpec {
        tile_w,
        tile_h,
        bands_in_tile,
        ..
    } = tile;
    let comp_stride = bands_in_tile
        .checked_mul(2)
        .ok_or(CodecError::SizeMismatch {
            expected: usize::MAX,
            got: buf.len(),
        })?;
    let (_, samples_per_row, row_bytes) =
        validate_tile_buf(buf.len(), tile_w, tile_h, comp_stride, N)?;
    let mut bands = ComplexBands::<F>::new(tile);

    for y in 0..tile_h as usize {
        let row = &mut buf[y * row_bytes..(y + 1) * row_bytes];
        deltiff_prefix_sum_row(row, comp_stride);
        let planes = byte_planes(row, samples_per_row);
        // Band-outer per row: stats stay in registers; per-band sample order is unchanged.
        for b in 0..bands_in_tile {
            let pixel = |x| {
                let idx_re = (x * bands_in_tile + b) * 2;
                (from_planes(planes, idx_re), from_planes(planes, idx_re + 1))
            };
            bands.fill_row(b, y, finite_nodata, preserve_components, pixel);
        }
    }
    Ok(bands.finish())
}

/// Reconstruct complex floating-point tiles (`CFloat32` when `!is_f64`, `CFloat64` when `is_f64`)
/// across Predictor 1 (`None`), Predictor 2 (`HorizontalInt`), and Predictor 3 (`FloatingPoint`)
/// deinterleaving `(re, im)` into paired planar slabs.
pub fn reconstruct_complex_float(
    raw: &[u8],
    raw_mut: Option<&mut [u8]>,
    tile: ReconstructTileSpec,
    is_f64: bool,
    predictor: crate::Predictor,
    nodata_f64: Option<f64>,
) -> Result<Vec<DecodedBand>, CodecError> {
    reconstruct_complex_float_impl(raw, raw_mut, tile, is_f64, predictor, nodata_f64, false)
}

pub(crate) fn reconstruct_complex_float_impl(
    raw: &[u8],
    raw_mut: Option<&mut [u8]>,
    tile: ReconstructTileSpec,
    is_f64: bool,
    predictor: crate::Predictor,
    nodata_f64: Option<f64>,
    preserve_components: bool,
) -> Result<Vec<DecodedBand>, CodecError> {
    let nd = nodata_f64.filter(|v| !v.is_nan());
    let nd_f32 = nd.map(|v| v as f32);
    let horizontal = match predictor {
        crate::Predictor::None => false,
        crate::Predictor::HorizontalInt => true,
        crate::Predictor::FloatingPoint => {
            let buf = raw_mut.ok_or_else(|| {
                CodecError::Unsupported("Predictor::FloatingPoint requires a mutable buffer".into())
            })?;
            return if is_f64 {
                reconstruct_complex_planes(buf, tile, nd, preserve_components, |planes, i| {
                    f64::from_le_bytes(planes.map(|p| p[i]))
                })
            } else {
                reconstruct_complex_planes(buf, tile, nd_f32, preserve_components, |planes, i| {
                    f32::from_le_bytes(planes.map(|p| p[i]))
                })
            };
        }
    };
    if is_f64 {
        per_byte_order!(tile.byte_order, |BO| reconstruct_complex_words(
            raw,
            tile,
            horizontal,
            nd,
            preserve_components,
            |bytes| read_complex_word!(u128, bytes, BO, horizontal),
            u128::wrapping_add,
            |w| (f64::from_bits(w as u64), f64::from_bits((w >> 64) as u64)),
        ))
    } else {
        per_byte_order!(tile.byte_order, |BO| reconstruct_complex_words(
            raw,
            tile,
            horizontal,
            nd_f32,
            preserve_components,
            |bytes| read_complex_word!(u64, bytes, BO, horizontal),
            u64::wrapping_add,
            |w| (f32::from_bits(w as u32), f32::from_bits((w >> 32) as u32)),
        ))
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
    let map_err = |e| map_deltiff_err_at(e, buf_len, "encode_predictor3: ");
    let width = deltiff::FloatWidth::try_from(bytes_per_sample).map_err(map_err)?;
    let layout =
        deltiff::Layout::new(tile_w as usize, tile_h as usize, bands_in_tile).map_err(map_err)?;
    let codec = deltiff::Predictor3::new(layout);
    let needed_scratch = codec.scratch_len(width);
    // Reuse a bounded thread-local scanline scratch buffer instead of allocating per tile.
    PRED3_ENCODE_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        if scratch.len() < needed_scratch {
            scratch.resize(needed_scratch, 0);
        }
        let res = codec.encode_chunky_in_place(
            buf,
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
