//! Predictor 1 (None / raw) integer, sub-byte, and floating-point reconstruction.

use crate::ByteOrder;

use super::{
    ReconstructTileSpec, finalize_deltiff_stats, map_deltiff_err, per_byte_order, read_word,
    reconstruct_words, stats_of_seen, validate_tile_buf,
};
#[cfg(test)]
use super::{check_val, check_val_f64, finalize_stats};
use crate::CodecError;
use crate::slab::{AlignedF32Slab, BandData, DecodedBand};

/// Reconstruct Predictor 1 (None) into planar `DecodedBand`s with nodata normalization + `BlockStats`.
pub fn reconstruct_predictor1(
    raw: &[u8],
    tile_w: u32,
    tile_h: u32,
    bands_in_tile: usize,
    byte_order: ByteOrder,
    nodata: Option<f32>,
) -> Result<Vec<DecodedBand>, CodecError> {
    let (pixels, _, _) = validate_tile_buf(raw.len(), tile_w, tile_h, bands_in_tile, 4)?;
    let finite_nodata = nodata.filter(|v| !v.is_nan());

    if bands_in_tile == 1 && byte_order == ByteOrder::Little {
        let mut slab = AlignedF32Slab::new_uninit(pixels);
        let stats = deltiff::stats::copy_le(raw, slab.as_mut_slice(), finite_nodata)
            .map_err(map_deltiff_err)?;
        return Ok(vec![DecodedBand {
            data: BandData::F32(slab),
            width: tile_w,
            height: tile_h,
            stats: finalize_deltiff_stats(stats),
        }]);
    }
    let tile = ReconstructTileSpec {
        tile_w,
        tile_h,
        bands_in_tile,
        byte_order,
    };
    per_byte_order!(tile.byte_order, |BO| reconstruct_words(
        raw,
        tile,
        false,
        finite_nodata,
        |bytes| read_word!(f32, bytes, BO),
        |_, v| v,
        |v| v,
    ))
}

/// Distinct values of a packed sample, at most 12 bits wide.
const PACKED_VALUES: usize = 1 << 12;

/// Unpack packed unsigned samples (`unpack(row, sample_index)`) from rows of `row_bytes` bytes
/// into compact per-band buffers with per-band stats.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn reconstruct_packed_uint<T: Copy + Default + Into<u16>>(
    raw: &[u8],
    tile_w: u32,
    tile_h: u32,
    bands_in_tile: usize,
    row_bytes: usize,
    nd: Option<T>,
    unpack: impl Fn(&[u8], usize) -> T,
    into_band: impl Fn(Box<[T]>, Option<T>) -> BandData,
) -> Result<Vec<DecodedBand>, CodecError> {
    let w = tile_w as usize;
    let h = tile_h as usize;
    let pixels = w.checked_mul(h).ok_or(CodecError::SizeMismatch {
        expected: usize::MAX,
        got: raw.len(),
    })?;
    let expected_bytes = row_bytes.checked_mul(h).ok_or(CodecError::SizeMismatch {
        expected: usize::MAX,
        got: raw.len(),
    })?;
    if raw.len() < expected_bytes {
        return Err(CodecError::SizeMismatch {
            expected: expected_bytes,
            got: raw.len(),
        });
    }
    let mut bufs: Vec<Vec<T>> = (0..bands_in_tile)
        .map(|_| vec![T::default(); pixels])
        .collect();
    let mut seen = vec![[false; PACKED_VALUES]; bands_in_tile];

    for y in 0..h {
        let row = &raw[y * row_bytes..(y + 1) * row_bytes];
        for (b, (slab, seen)) in bufs.iter_mut().zip(seen.iter_mut()).enumerate() {
            let dst = &mut slab[y * w..(y + 1) * w];
            for (x, out) in dst.iter_mut().enumerate() {
                let v = unpack(row, x * bands_in_tile + b);
                *out = v;
                seen[usize::from(v.into()) % PACKED_VALUES] = true;
            }
        }
    }
    let nd_value = nd.map(Into::into);
    Ok(bufs
        .into_iter()
        .zip(&seen)
        .map(|(data, seen)| DecodedBand {
            data: into_band(data.into_boxed_slice(), nd),
            width: tile_w,
            height: tile_h,
            stats: stats_of_seen(seen, |v| (v as f32, nd_value == Some(v as u16))),
        })
        .collect())
}

/// Unpack MSB-first sub-byte (`bits == 1` or `bits == 4`) TIFF tiles into compact `BandData::U8`
/// bands (`0..=1` for 1-bit, `0..=15` for 4-bit), respecting TIFF's per-scanline byte padding.
pub fn reconstruct_subbyte(
    raw: &[u8],
    tile_w: u32,
    tile_h: u32,
    bands_in_tile: usize,
    bits: u8,
    nodata: Option<f32>,
) -> Result<Vec<DecodedBand>, CodecError> {
    if bits != 1 && bits != 4 {
        return Err(CodecError::Unsupported(format!(
            "unsupported sub-byte bit depth {bits}"
        )));
    }
    let samples_per_row =
        (tile_w as usize)
            .checked_mul(bands_in_tile)
            .ok_or(CodecError::SizeMismatch {
                expected: usize::MAX,
                got: raw.len(),
            })?;
    let nd_u8 = nodata
        .filter(|v| v.is_finite() && *v >= 0.0 && *v <= 255.0 && v.fract() == 0.0)
        .map(|v| v as u8);
    let mk_u8 = |data, nodata| BandData::U8 { data, nodata };
    if bits == 1 {
        reconstruct_packed_uint(
            raw,
            tile_w,
            tile_h,
            bands_in_tile,
            samples_per_row.div_ceil(8),
            nd_u8,
            |row, s| (row[s >> 3] >> (7 - (s & 7))) & 1,
            mk_u8,
        )
    } else {
        reconstruct_packed_uint(
            raw,
            tile_w,
            tile_h,
            bands_in_tile,
            samples_per_row.div_ceil(2),
            nd_u8,
            |row, s| (row[s >> 1] >> (4 * (1 - (s & 1)))) & 0x0F,
            mk_u8,
        )
    }
}

/// Unpack MSB-first 12-bit packed TIFF rows (`NBITS=12`, 2 samples per 3 bytes, rows padded to
/// a byte boundary) into native `BandData::U16` (`0..=4095`).
pub fn reconstruct_uint12(
    raw: &[u8],
    tile_w: u32,
    tile_h: u32,
    bands_in_tile: usize,
    nodata: Option<f32>,
) -> Result<Vec<DecodedBand>, CodecError> {
    let samples_per_row =
        (tile_w as usize)
            .checked_mul(bands_in_tile)
            .ok_or(CodecError::SizeMismatch {
                expected: usize::MAX,
                got: raw.len(),
            })?;
    let row_bytes = samples_per_row
        .checked_mul(3)
        .map(|n| n.div_ceil(2))
        .ok_or(CodecError::SizeMismatch {
            expected: usize::MAX,
            got: raw.len(),
        })?;
    let nd_u16 = nodata
        .filter(|v| v.is_finite() && *v >= 0.0 && *v <= 4095.0 && v.fract() == 0.0)
        .map(|v| v as u16);
    reconstruct_packed_uint(
        raw,
        tile_w,
        tile_h,
        bands_in_tile,
        row_bytes,
        nd_u16,
        |row, s| {
            let byte_off = (s >> 1) * 3;
            if (s & 1) == 0 {
                ((row[byte_off] as u16) << 4) | ((row[byte_off + 1] as u16) >> 4)
            } else {
                (((row[byte_off + 1] & 0x0F) as u16) << 8) | (row[byte_off + 2] as u16)
            }
        },
        |data, nodata| BandData::U16 { data, nodata },
    )
}

pub use deltiff::{f16_to_f32, f32_to_f16_bits};

/// Round an IEEE-754 `f32` to the nearest `f16` (round-to-nearest-even) and convert back to `f32`.
/// Used to quantize `GDAL_NODATA` values (e.g. `-9999.0` -> `-10000.0`) so they match the
/// binary16 samples actually stored in `Float16` TIFF tiles, matching GDAL's nodata matching.
#[inline(always)]
pub fn quantize_f16_nodata(v: f32) -> f32 {
    f16_to_f32(f32_to_f16_bits(v))
}

/// Zero-copy IEEE 754 `float16` (`Predictor::None`) decode directly into `BandData::F32`.
pub fn reconstruct_f16_uncompressed(
    raw: &[u8],
    tile_w: u32,
    tile_h: u32,
    bands_in_tile: usize,
    byte_order: ByteOrder,
    nodata: Option<f32>,
) -> Result<Vec<DecodedBand>, CodecError> {
    let tile = ReconstructTileSpec {
        tile_w,
        tile_h,
        bands_in_tile,
        byte_order,
    };
    reconstruct_f16_words(raw, tile, false, nodata)
}

/// `float16` samples stored as whole words: Predictor 1, or Predictor 2 when `horizontal_diff`.
#[inline(always)]
pub(super) fn reconstruct_f16_words(
    raw: &[u8],
    tile: ReconstructTileSpec,
    horizontal_diff: bool,
    nodata: Option<f32>,
) -> Result<Vec<DecodedBand>, CodecError> {
    per_byte_order!(tile.byte_order, |BO| reconstruct_words(
        raw,
        tile,
        horizontal_diff,
        nodata.filter(|v| !v.is_nan()).map(quantize_f16_nodata),
        |bytes| read_word!(u16, bytes, BO),
        u16::wrapping_add,
        f16_to_f32,
    ))
}

/// Zero-copy `float64` (`Predictor::None`) decode directly into exact `BandData::F64`.
pub fn reconstruct_f64_uncompressed(
    raw: &[u8],
    tile_w: u32,
    tile_h: u32,
    bands_in_tile: usize,
    byte_order: ByteOrder,
    nodata: Option<f64>,
) -> Result<Vec<DecodedBand>, CodecError> {
    let tile = ReconstructTileSpec {
        tile_w,
        tile_h,
        bands_in_tile,
        byte_order,
    };
    reconstruct_f64_words(raw, tile, false, nodata)
}

/// `float64` samples stored as whole words: Predictor 1, or Predictor 2 when `horizontal_diff`.
#[inline(always)]
pub(super) fn reconstruct_f64_words(
    raw: &[u8],
    tile: ReconstructTileSpec,
    horizontal_diff: bool,
    nodata: Option<f64>,
) -> Result<Vec<DecodedBand>, CodecError> {
    per_byte_order!(tile.byte_order, |BO| reconstruct_words(
        raw,
        tile,
        horizontal_diff,
        nodata.filter(|v| !v.is_nan()),
        |bytes| read_word!(u64, bytes, BO),
        u64::wrapping_add,
        f64::from_bits,
    ))
}

#[cfg(test)]
mod tests;
