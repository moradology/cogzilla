//! Predictor 1 (None / raw) integer, sub-byte, and floating-point reconstruction.

use crate::ByteOrder;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
use super::simd_ops::decode;

use super::{BandStatAcc, check_val, check_val_f64, finalize_stats, validate_tile_buf};
use crate::CodecError;
use crate::slab::{AlignedF32Slab, BandData, DecodedBand};

#[cfg(target_arch = "x86_64")]
use crate::slab::BlockStats;

/// SIMD 32-float unrolled Predictor 1 little-endian `f32` copy + nodata/stats on x86_64 AVX2.
///
/// # Safety
/// Caller must verify `is_x86_feature_detected!("avx2")` and ensure `raw.len() >= dst.len() * 4`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn reconstruct_predictor1_le_avx2(
    raw: &[u8],
    dst: &mut [f32],
    finite_nodata: Option<f32>,
) -> BlockStats {
    use std::arch::x86_64::*;
    let pixels = dst.len();
    let mut i = 0usize;
    let mut any_valid = false;
    let mut any_nodata = false;
    let mut min_val = f32::INFINITY;
    let mut max_val = f32::NEG_INFINITY;

    // SAFETY: The caller verified AVX2 availability.
    let mut stats = unsafe { decode::f32_stats_init(finite_nodata) };

    while i + 32 <= pixels {
        // SAFETY: `i + 32 <= pixels` and caller guarantees `raw.len() >= pixels * 4`,
        // so 128 readable bytes exist at `raw.as_ptr().add(i * 4)`; `_mm256_loadu_ps` allows unaligned loads.
        let (f0, f1, f2, f3) = unsafe {
            let src_ptr = raw.as_ptr().add(i * 4) as *const f32;
            (
                _mm256_loadu_ps(src_ptr),
                _mm256_loadu_ps(src_ptr.add(8)),
                _mm256_loadu_ps(src_ptr.add(16)),
                _mm256_loadu_ps(src_ptr.add(24)),
            )
        };

        // SAFETY: `i + 32 <= dst.len()` guarantees 32 writable `f32`s at `dst.as_mut_ptr().add(i)`;
        // `_mm256_storeu_ps` allows unaligned stores.
        unsafe {
            let dst_ptr = dst.as_mut_ptr().add(i);
            _mm256_storeu_ps(dst_ptr, decode::f32_stats_update(f0, &mut stats));
            _mm256_storeu_ps(dst_ptr.add(8), decode::f32_stats_update(f1, &mut stats));
            _mm256_storeu_ps(dst_ptr.add(16), decode::f32_stats_update(f2, &mut stats));
            _mm256_storeu_ps(dst_ptr.add(24), decode::f32_stats_update(f3, &mut stats));
        }
        i += 32;
    }

    // SAFETY: The caller verified AVX2 availability.
    unsafe {
        decode::f32_stats_reduce(
            &stats,
            &mut any_valid,
            &mut any_nodata,
            &mut min_val,
            &mut max_val,
        )
    };

    while i < pixels {
        let off = i * 4;
        let v_raw = f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
        let (v, is_nd) = check_val(v_raw, finite_nodata);
        dst[i] = v;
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
    finalize_stats(any_valid, any_nodata, min_val, max_val)
}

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

        #[cfg(target_arch = "aarch64")]
        if byte_order == ByteOrder::Little {
            use std::arch::aarch64::*;
            let dst = slab.as_mut_slice();
            let mut i = 0usize;
            let mut any_valid = false;
            let mut any_nodata = false;
            let mut min_val = f32::INFINITY;
            let mut max_val = f32::NEG_INFINITY;
            // SAFETY: NEON is mandatory on aarch64.
            let mut stats = unsafe { decode::f32_stats_init(finite_nodata) };

            while i + 16 <= pixels {
                // SAFETY: `validate_tile_buf` verified `raw.len() >= pixels * 4` and `dst.len() == pixels`.
                // `i + 16 <= pixels` guarantees 64 readable bytes in `raw` and 16 writable `f32`s in `dst`;
                // `vld1q_f32`/`vst1q_f32` handle unaligned loads/stores on AArch64.
                unsafe {
                    let src_ptr = raw.as_ptr().add(i * 4) as *const f32;
                    let f0 = vld1q_f32(src_ptr);
                    let f1 = vld1q_f32(src_ptr.add(4));
                    let f2 = vld1q_f32(src_ptr.add(8));
                    let f3 = vld1q_f32(src_ptr.add(12));

                    let dst_ptr = dst.as_mut_ptr().add(i);
                    vst1q_f32(dst_ptr, decode::f32_stats_update(f0, &mut stats));
                    vst1q_f32(dst_ptr.add(4), decode::f32_stats_update(f1, &mut stats));
                    vst1q_f32(dst_ptr.add(8), decode::f32_stats_update(f2, &mut stats));
                    vst1q_f32(dst_ptr.add(12), decode::f32_stats_update(f3, &mut stats));
                }
                i += 16;
            }
            // SAFETY: NEON is mandatory on `aarch64`; pure horizontal reduction intrinsics.
            unsafe {
                decode::f32_stats_reduce(
                    &stats,
                    &mut any_valid,
                    &mut any_nodata,
                    &mut min_val,
                    &mut max_val,
                );
            }
            while i < pixels {
                let off = i * 4;
                let v_raw = f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
                let (v, is_nd) = check_val(v_raw, finite_nodata);
                dst[i] = v;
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
            return Ok(vec![DecodedBand {
                data: BandData::F32(slab),
                width: tile_w,
                height: tile_h,
                stats: finalize_stats(any_valid, any_nodata, min_val, max_val),
            }]);
        }

        #[cfg(target_arch = "x86_64")]
        if byte_order == ByteOrder::Little && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 availability verified above; `validate_tile_buf` verified `raw.len() >= pixels * 4 == slab.len() * 4`.
            let stats =
                unsafe { reconstruct_predictor1_le_avx2(raw, slab.as_mut_slice(), finite_nodata) };
            return Ok(vec![DecodedBand {
                data: BandData::F32(slab),
                width: tile_w,
                height: tile_h,
                stats,
            }]);
        }

        let mut any_valid = false;
        let mut any_nodata = false;
        let mut min_val = f32::INFINITY;
        let mut max_val = f32::NEG_INFINITY;
        for i in 0..pixels {
            let off = i * 4;
            let bytes = [raw[off], raw[off + 1], raw[off + 2], raw[off + 3]];
            let v_raw = match byte_order {
                ByteOrder::Little => f32::from_le_bytes(bytes),
                ByteOrder::Big => f32::from_be_bytes(bytes),
            };
            let (v, is_nd) = check_val(v_raw, finite_nodata);
            slab[i] = v;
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

        Ok(vec![DecodedBand {
            data: BandData::F32(slab),
            width: tile_w,
            height: tile_h,
            stats: finalize_stats(any_valid, any_nodata, min_val, max_val),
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

/// Convert IEEE 754 binary16 bit pattern to `f32`.
#[inline(always)]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    let f_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal: normalize to binary32
            let mut m = mant;
            let mut e = 127u32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        // Inf or NaN (preserve quiet/signaling payload bits)
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(f_bits)
}

/// Convert IEEE 754 `f32` to binary16 bit pattern (round-to-nearest-even).
#[inline(always)]
pub fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp32 = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp32 == 255 {
        if mant == 0 {
            sign | 0x7C00
        } else {
            sign | 0x7E00
        }
    } else {
        let mut exp16 = exp32 - 127 + 15;
        if exp16 >= 31 {
            sign | 0x7C00
        } else if exp16 <= 0 {
            if exp16 < -10 {
                sign
            } else {
                let shift = (14 - exp16) as u32;
                let full = mant | 0x0080_0000;
                let half = 1u32 << (shift - 1);
                let rem = full & ((1u32 << shift) - 1);
                let mut m16 = full >> shift;
                if rem > half || (rem == half && (m16 & 1) != 0) {
                    m16 += 1;
                }
                sign | (m16 as u16)
            }
        } else {
            let half = mant & 0x1FFF;
            let mut m16 = mant >> 13;
            if half > 0x1000 || (half == 0x1000 && (m16 & 1) != 0) {
                m16 += 1;
            }
            if m16 == 0x0400 {
                m16 = 0;
                exp16 += 1;
            }
            if exp16 >= 31 {
                sign | 0x7C00
            } else {
                sign | ((exp16 as u16) << 10) | (m16 as u16)
            }
        }
    }
}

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
    let mut slabs: Vec<Vec<f64>> = (0..bands_in_tile)
        .map(|_| vec![0.0f64; pixels])
        .collect();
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
