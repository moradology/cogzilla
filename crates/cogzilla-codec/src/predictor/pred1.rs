//! Predictor 1 (None / raw) integer, sub-byte, and floating-point reconstruction.

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
use crate::ByteOrder;

#[cfg(test)]
use super::finalize_stats;
use super::{
    BandStatAcc, check_val, check_val_f64, finalize_deltiff_stats, map_deltiff_err,
    validate_tile_buf,
};
use crate::CodecError;
use crate::slab::{AlignedF32Slab, BandData, DecodedBand};

/// SIMD 32-float unrolled Predictor 1 little-endian `f32` copy + nodata/stats on x86_64 AVX2.
///
/// # Safety
/// Caller must verify `is_x86_feature_detected!("avx2")` and ensure `raw.len() >= dst.len() * 4`.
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

    if bands_in_tile == 1 {
        let mut slab = AlignedF32Slab::new_uninit(pixels);

        if byte_order == ByteOrder::Little {
            let stats =
                deltiff::stats::copy_f32_le_with_stats(raw, slab.as_mut_slice(), finite_nodata)
                    .map_err(map_deltiff_err)?;
            return Ok(vec![DecodedBand {
                data: BandData::F32(slab),
                width: tile_w,
                height: tile_h,
                stats: finalize_deltiff_stats(stats),
            }]);
        }

        let mut acc = BandStatAcc::<f32>::EMPTY;
        for i in 0..pixels {
            let off = i * 4;
            let bytes = [raw[off], raw[off + 1], raw[off + 2], raw[off + 3]];
            let v_raw = match byte_order {
                ByteOrder::Little => f32::from_le_bytes(bytes),
                ByteOrder::Big => f32::from_be_bytes(bytes),
            };
            let (v, is_nd) = check_val(v_raw, finite_nodata);
            slab[i] = v;
            acc.record(v, is_nd);
        }

        Ok(vec![DecodedBand {
            data: BandData::F32(slab),
            width: tile_w,
            height: tile_h,
            stats: acc.finalize(),
        }])
    } else {
        let mut slabs: Vec<AlignedF32Slab> = (0..bands_in_tile)
            .map(|_| AlignedF32Slab::new_uninit(pixels))
            .collect();
        let mut stats = vec![BandStatAcc::<f32>::EMPTY; bands_in_tile];
        let (chunks, _) = raw.as_chunks::<4>();
        let w = tile_w as usize;

        for y in 0..tile_h as usize {
            let row_off = y * w;
            // Band-outer per row: stats stay in registers; per-band sample order is unchanged.
            for (b, (slab, stat)) in slabs.iter_mut().zip(stats.iter_mut()).enumerate() {
                let dst = &mut slab[row_off..row_off + w];
                let mut s = *stat;
                for (x, out) in dst.iter_mut().enumerate() {
                    let bytes = chunks[(row_off + x) * bands_in_tile + b];
                    let v_raw = match byte_order {
                        ByteOrder::Little => f32::from_le_bytes(bytes),
                        ByteOrder::Big => f32::from_be_bytes(bytes),
                    };
                    let (v, is_nd) = check_val(v_raw, finite_nodata);
                    *out = v;
                    s.record(v, is_nd);
                }
                *stat = s;
            }
        }

        Ok(slabs
            .into_iter()
            .enumerate()
            .map(|(b, data)| DecodedBand {
                data: BandData::F32(data),
                width: tile_w,
                height: tile_h,
                stats: stats[b].finalize(),
            })
            .collect())
    }
}

/// Unpack packed unsigned samples (`unpack(row, sample_index)`) from rows of `row_bytes` bytes
/// into compact per-band buffers with per-band stats.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn reconstruct_packed_uint<T: Copy + Default + PartialEq + Into<f32>>(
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
    let mut stats = vec![BandStatAcc::<f32>::EMPTY; bands_in_tile];

    for y in 0..h {
        let row = &raw[y * row_bytes..(y + 1) * row_bytes];
        // Band-outer per row: stats stay in registers; per-band sample order is unchanged.
        for (b, (slab, stat)) in bufs.iter_mut().zip(stats.iter_mut()).enumerate() {
            let dst = &mut slab[y * w..(y + 1) * w];
            let mut s = *stat;
            for (x, out) in dst.iter_mut().enumerate() {
                let v = unpack(row, x * bands_in_tile + b);
                *out = v;
                s.record(v.into(), nd == Some(v));
            }
            *stat = s;
        }
    }
    Ok(bufs
        .into_iter()
        .enumerate()
        .map(|(b, data)| DecodedBand {
            data: into_band(data.into_boxed_slice(), nd),
            width: tile_w,
            height: tile_h,
            stats: stats[b].finalize(),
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
    let (pixels, _, _) = validate_tile_buf(raw.len(), tile_w, tile_h, bands_in_tile, 2)?;
    let finite_nodata = nodata.filter(|v| !v.is_nan()).map(quantize_f16_nodata);
    let mut slabs: Vec<AlignedF32Slab> = (0..bands_in_tile)
        .map(|_| AlignedF32Slab::new_uninit(pixels))
        .collect();
    let mut stats = vec![BandStatAcc::<f32>::EMPTY; bands_in_tile];
    let (chunks, _) = raw.as_chunks::<2>();
    let w = tile_w as usize;

    for y in 0..tile_h as usize {
        let row_off = y * w;
        // Band-outer per row: stats stay in registers; per-band sample order is unchanged.
        for (b, (slab, stat)) in slabs.iter_mut().zip(stats.iter_mut()).enumerate() {
            let dst = &mut slab[row_off..row_off + w];
            let mut s = *stat;
            for (x, out) in dst.iter_mut().enumerate() {
                let bytes = chunks[(row_off + x) * bands_in_tile + b];
                let bits = match byte_order {
                    ByteOrder::Little => u16::from_le_bytes(bytes),
                    ByteOrder::Big => u16::from_be_bytes(bytes),
                };
                let (v, is_nd) = check_val(f16_to_f32(bits), finite_nodata);
                *out = v;
                s.record(v, is_nd);
            }
            *stat = s;
        }
    }

    Ok(slabs
        .into_iter()
        .enumerate()
        .map(|(b, slab)| DecodedBand {
            data: BandData::F32(slab),
            width: tile_w,
            height: tile_h,
            stats: stats[b].finalize(),
        })
        .collect())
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
    let (pixels, _, _) = validate_tile_buf(raw.len(), tile_w, tile_h, bands_in_tile, 8)?;
    let finite_nodata = nodata.filter(|v| !v.is_nan());
    let mut slabs: Vec<Vec<f64>> = (0..bands_in_tile).map(|_| vec![0.0f64; pixels]).collect();
    let mut stats = vec![BandStatAcc::<f64>::EMPTY; bands_in_tile];

    let (chunks, _) = raw.as_chunks::<8>();
    let w = tile_w as usize;
    for y in 0..tile_h as usize {
        let row_off = y * w;
        // Band-outer per row: stats stay in registers; per-band sample order is unchanged.
        for (b, (slab, stat)) in slabs.iter_mut().zip(stats.iter_mut()).enumerate() {
            let dst = &mut slab[row_off..row_off + w];
            let mut s = *stat;
            for (x, out) in dst.iter_mut().enumerate() {
                let bytes = chunks[(row_off + x) * bands_in_tile + b];
                let vf = match byte_order {
                    ByteOrder::Little => f64::from_le_bytes(bytes),
                    ByteOrder::Big => f64::from_be_bytes(bytes),
                };
                let (v, is_nd) = check_val_f64(vf, finite_nodata);
                *out = v;
                s.record(v, is_nd);
            }
            *stat = s;
        }
    }

    Ok(slabs
        .into_iter()
        .enumerate()
        .map(|(b, data)| DecodedBand {
            data: BandData::F64(data.into_boxed_slice()),
            width: tile_w,
            height: tile_h,
            stats: stats[b].finalize(),
        })
        .collect())
}

#[cfg(test)]
mod tests;
