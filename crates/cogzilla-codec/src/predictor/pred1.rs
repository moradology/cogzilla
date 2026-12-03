//! Predictor 1 (None / raw) integer, sub-byte, and floating-point reconstruction.

use crate::ByteOrder;

use super::{check_val, check_val_f64, clamp_f64_stat, finalize_stats, validate_tile_buf};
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

    let mut v_min = _mm256_set1_ps(f32::INFINITY);
    let mut v_max = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut v_any_valid = _mm256_setzero_ps();
    let mut v_any_nodata = _mm256_setzero_ps();
    let v_nan = _mm256_set1_ps(f32::NAN);
    let has_finite_nd = finite_nodata.is_some();
    let v_nd = _mm256_set1_ps(finite_nodata.unwrap_or(0.0));
    let all_ones = _mm256_castsi256_ps(_mm256_set1_epi32(-1));

    while i + 32 <= pixels {
        // SAFETY: `i + 32 <= pixels` and caller guarantees `raw.len() >= pixels * 4`,
        // so 128 readable bytes exist at `raw.as_ptr().add(i * 4)`; `_mm256_loadu_ps` allows unaligned loads.
        let (mut f0, mut f1, mut f2, mut f3) = unsafe {
            let src_ptr = raw.as_ptr().add(i * 4) as *const f32;
            (
                _mm256_loadu_ps(src_ptr),
                _mm256_loadu_ps(src_ptr.add(8)),
                _mm256_loadu_ps(src_ptr.add(16)),
                _mm256_loadu_ps(src_ptr.add(24)),
            )
        };

        macro_rules! proc_avx1 {
            ($fv:expr) => {{
                let not_nan = _mm256_cmp_ps::<_CMP_ORD_Q>($fv, $fv);
                let valid = if has_finite_nd {
                    _mm256_andnot_ps(_mm256_cmp_ps::<_CMP_EQ_OQ>($fv, v_nd), not_nan)
                } else {
                    not_nan
                };
                v_any_valid = _mm256_or_ps(v_any_valid, valid);
                v_any_nodata = _mm256_or_ps(v_any_nodata, _mm256_andnot_ps(valid, all_ones));
                if has_finite_nd {
                    $fv = _mm256_blendv_ps(v_nan, $fv, valid);
                }
                v_min = _mm256_min_ps(v_min, _mm256_blendv_ps(v_min, $fv, valid));
                v_max = _mm256_max_ps(v_max, _mm256_blendv_ps(v_max, $fv, valid));
            }};
        }

        proc_avx1!(f0);
        proc_avx1!(f1);
        proc_avx1!(f2);
        proc_avx1!(f3);

        // SAFETY: `i + 32 <= dst.len()` guarantees 32 writable `f32`s at `dst.as_mut_ptr().add(i)`;
        // `_mm256_storeu_ps` allows unaligned stores.
        unsafe {
            let dst_ptr = dst.as_mut_ptr().add(i);
            _mm256_storeu_ps(dst_ptr, f0);
            _mm256_storeu_ps(dst_ptr.add(8), f1);
            _mm256_storeu_ps(dst_ptr.add(16), f2);
            _mm256_storeu_ps(dst_ptr.add(24), f3);
        }
        i += 32;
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
            // SAFETY: NEON is mandatory on `aarch64`; pure register splat intrinsics.
            let mut v_min = unsafe { vdupq_n_f32(f32::INFINITY) };
            // SAFETY: NEON is mandatory on `aarch64`; pure register splat intrinsic.
            let mut v_max = unsafe { vdupq_n_f32(f32::NEG_INFINITY) };
            // SAFETY: NEON is mandatory on `aarch64`; pure register splat intrinsic.
            let mut v_any_valid = unsafe { vdupq_n_u32(0) };
            // SAFETY: NEON is mandatory on `aarch64`; pure register splat intrinsic.
            let mut v_any_nodata = unsafe { vdupq_n_u32(0) };
            // SAFETY: NEON is mandatory on `aarch64`; pure register splat intrinsic.
            let v_nan = unsafe { vdupq_n_f32(f32::NAN) };
            let has_finite_nd = finite_nodata.is_some();
            // SAFETY: NEON is mandatory on `aarch64`; pure register splat intrinsic.
            let v_nd = unsafe { vdupq_n_f32(finite_nodata.unwrap_or(0.0)) };

            while i + 16 <= pixels {
                // SAFETY: `validate_tile_buf` verified `raw.len() >= pixels * 4` and `dst.len() == pixels`.
                // `i + 16 <= pixels` guarantees 64 readable bytes in `raw` and 16 writable `f32`s in `dst`;
                // `vld1q_f32`/`vst1q_f32` handle unaligned loads/stores on AArch64.
                unsafe {
                    let src_ptr = raw.as_ptr().add(i * 4) as *const f32;
                    let mut f0 = vld1q_f32(src_ptr);
                    let mut f1 = vld1q_f32(src_ptr.add(4));
                    let mut f2 = vld1q_f32(src_ptr.add(8));
                    let mut f3 = vld1q_f32(src_ptr.add(12));

                    macro_rules! proc1 {
                        ($fv:expr) => {{
                            let not_nan = vceqq_f32($fv, $fv);
                            let valid = if has_finite_nd {
                                vbicq_u32(not_nan, vceqq_f32($fv, v_nd))
                            } else {
                                not_nan
                            };
                            v_any_valid = vorrq_u32(v_any_valid, valid);
                            v_any_nodata = vorrq_u32(v_any_nodata, vmvnq_u32(valid));
                            if has_finite_nd {
                                $fv = vbslq_f32(valid, $fv, v_nan);
                            }
                            v_min = vminnmq_f32(v_min, $fv);
                            v_max = vmaxnmq_f32(v_max, $fv);
                        }};
                    }

                    proc1!(f0);
                    proc1!(f1);
                    proc1!(f2);
                    proc1!(f3);

                    let dst_ptr = dst.as_mut_ptr().add(i);
                    vst1q_f32(dst_ptr, f0);
                    vst1q_f32(dst_ptr.add(4), f1);
                    vst1q_f32(dst_ptr.add(8), f2);
                    vst1q_f32(dst_ptr.add(12), f3);
                }
                i += 16;
            }
            // SAFETY: NEON is mandatory on `aarch64`; pure horizontal reduction intrinsics.
            unsafe {
                if vmaxvq_u32(v_any_valid) != 0 {
                    any_valid = true;
                    min_val = vminnmvq_f32(v_min);
                    max_val = vmaxnmvq_f32(v_max);
                }
                if vmaxvq_u32(v_any_nodata) != 0 {
                    any_nodata = true;
                }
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
        let mut any_valid = vec![false; bands_in_tile];
        let mut any_nodata = vec![false; bands_in_tile];
        let mut min_val = vec![f32::INFINITY; bands_in_tile];
        let mut max_val = vec![f32::NEG_INFINITY; bands_in_tile];

        for i in 0..pixels {
            for b in 0..bands_in_tile {
                let off = (i * bands_in_tile + b) * 4;
                let bytes = [raw[off], raw[off + 1], raw[off + 2], raw[off + 3]];
                let v_raw = match byte_order {
                    ByteOrder::Little => f32::from_le_bytes(bytes),
                    ByteOrder::Big => f32::from_be_bytes(bytes),
                };
                let (v, is_nd) = check_val(v_raw, finite_nodata);
                slabs[b][i] = v;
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
    let w = tile_w as usize;
    let h = tile_h as usize;
    let pixels = w.checked_mul(h).ok_or(CodecError::SizeMismatch {
        expected: usize::MAX,
        got: raw.len(),
    })?;
    let samples_per_row = w.checked_mul(bands_in_tile).ok_or(CodecError::SizeMismatch {
        expected: usize::MAX,
        got: raw.len(),
    })?;
    let row_bytes = if bits == 1 {
        samples_per_row.div_ceil(8)
    } else {
        samples_per_row.div_ceil(2)
    };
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
    let nd_u8: Option<u8> = nodata
        .filter(|v| v.is_finite() && *v >= 0.0 && *v <= 255.0 && v.fract() == 0.0)
        .map(|v| v as u8);
    let mut bufs: Vec<Vec<u8>> = (0..bands_in_tile).map(|_| vec![0u8; pixels]).collect();
    let mut any_valid = vec![false; bands_in_tile];
    let mut any_nodata = vec![false; bands_in_tile];
    let mut min_val = vec![f32::INFINITY; bands_in_tile];
    let mut max_val = vec![f32::NEG_INFINITY; bands_in_tile];

    for y in 0..h {
        let row = &raw[y * row_bytes..(y + 1) * row_bytes];
        let row_px = y * w;
        for x in 0..w {
            for b in 0..bands_in_tile {
                let s = x * bands_in_tile + b;
                let v = if bits == 1 {
                    (row[s >> 3] >> (7 - (s & 7))) & 1
                } else {
                    (row[s >> 1] >> (4 * (1 - (s & 1)))) & 0x0F
                };
                bufs[b][row_px + x] = v;
                if nd_u8 == Some(v) {
                    any_nodata[b] = true;
                } else {
                    any_valid[b] = true;
                    let vf = v as f32;
                    if vf < min_val[b] {
                        min_val[b] = vf;
                    }
                    if vf > max_val[b] {
                        max_val[b] = vf;
                    }
                }
            }
        }
    }
    Ok(bufs
        .into_iter()
        .enumerate()
        .map(|(b, data)| DecodedBand {
            data: BandData::U8 {
                data: data.into_boxed_slice(),
                nodata: nd_u8,
            },
            width: tile_w,
            height: tile_h,
            stats: finalize_stats(any_valid[b], any_nodata[b], min_val[b], max_val[b]),
        })
        .collect())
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
    let w = tile_w as usize;
    let h = tile_h as usize;
    let pixels = w.checked_mul(h).ok_or(CodecError::SizeMismatch {
        expected: usize::MAX,
        got: raw.len(),
    })?;
    let samples_per_row = w.checked_mul(bands_in_tile).ok_or(CodecError::SizeMismatch {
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
    let nd_u16: Option<u16> = nodata
        .filter(|v| v.is_finite() && *v >= 0.0 && *v <= 4095.0 && v.fract() == 0.0)
        .map(|v| v as u16);
    let mut bufs: Vec<Vec<u16>> = (0..bands_in_tile).map(|_| vec![0u16; pixels]).collect();
    let mut any_valid = vec![false; bands_in_tile];
    let mut any_nodata = vec![false; bands_in_tile];
    let mut min_val = vec![f32::INFINITY; bands_in_tile];
    let mut max_val = vec![f32::NEG_INFINITY; bands_in_tile];

    for y in 0..h {
        let row = &raw[y * row_bytes..(y + 1) * row_bytes];
        let row_px = y * w;
        for x in 0..w {
            for b in 0..bands_in_tile {
                let s = x * bands_in_tile + b;
                let byte_off = (s >> 1) * 3;
                let v = if (s & 1) == 0 {
                    ((row[byte_off] as u16) << 4) | ((row[byte_off + 1] as u16) >> 4)
                } else {
                    (((row[byte_off + 1] & 0x0F) as u16) << 8) | (row[byte_off + 2] as u16)
                };
                bufs[b][row_px + x] = v;
                if nd_u16 == Some(v) {
                    any_nodata[b] = true;
                } else {
                    any_valid[b] = true;
                    let vf = v as f32;
                    if vf < min_val[b] {
                        min_val[b] = vf;
                    }
                    if vf > max_val[b] {
                        max_val[b] = vf;
                    }
                }
            }
        }
    }
    Ok(bufs
        .into_iter()
        .enumerate()
        .map(|(b, data)| DecodedBand {
            data: BandData::U16 {
                data: data.into_boxed_slice(),
                nodata: nd_u16,
            },
            width: tile_w,
            height: tile_h,
            stats: finalize_stats(any_valid[b], any_nodata[b], min_val[b], max_val[b]),
        })
        .collect())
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
    let mut any_valid = vec![false; bands_in_tile];
    let mut any_nodata = vec![false; bands_in_tile];
    let mut min_val = vec![f32::INFINITY; bands_in_tile];
    let mut max_val = vec![f32::NEG_INFINITY; bands_in_tile];

    for i in 0..pixels {
        for b in 0..bands_in_tile {
            let off = (i * bands_in_tile + b) * 2;
            let bytes = [raw[off], raw[off + 1]];
            let bits = match byte_order {
                ByteOrder::Little => u16::from_le_bytes(bytes),
                ByteOrder::Big => u16::from_be_bytes(bytes),
            };
            let (v, is_nd) = check_val(f16_to_f32(bits), finite_nodata);
            slabs[b].as_mut_slice()[i] = v;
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

    Ok(slabs
        .into_iter()
        .enumerate()
        .map(|(b, slab)| DecodedBand {
            data: BandData::F32(slab),
            width: tile_w,
            height: tile_h,
            stats: finalize_stats(any_valid[b], any_nodata[b], min_val[b], max_val[b]),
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
    let mut any_valid = vec![false; bands_in_tile];
    let mut any_nodata = vec![false; bands_in_tile];
    let mut min_val = vec![f64::INFINITY; bands_in_tile];
    let mut max_val = vec![f64::NEG_INFINITY; bands_in_tile];

    let (chunks, _) = raw.as_chunks::<8>();
    for i in 0..pixels {
        for b in 0..bands_in_tile {
            let bytes = chunks[i * bands_in_tile + b];
            let vf = match byte_order {
                ByteOrder::Little => f64::from_le_bytes(bytes),
                ByteOrder::Big => f64::from_be_bytes(bytes),
            };
            let (v, is_nd) = check_val_f64(vf, finite_nodata);
            slabs[b][i] = v;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::slab::BlockStats;

    fn assert_stats_eq(got: BlockStats, exp: BlockStats, ctx: &str) {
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
    fn f16_exhaustive_65536_bit_roundtrip() {
        for bits in 0u16..=u16::MAX {
            let f = f16_to_f32(bits);
            let rt = f32_to_f16_bits(f);
            if f.is_nan() {
                assert!(
                    f16_to_f32(rt).is_nan(),
                    "NaN lost for bits={bits:#06x} -> rt={rt:#06x}"
                );
                assert_eq!(
                    rt & 0x8000,
                    bits & 0x8000,
                    "NaN sign lost for bits={bits:#06x}"
                );
            } else {
                assert_eq!(
                    rt, bits,
                    "f16 roundtrip mismatch for bits={bits:#06x} (f={f}) -> rt={rt:#06x}"
                );
            }
        }
    }

    #[test]
    fn f32_to_f16_bits_round_to_nearest_even_and_overflow_underflow_edges() {
        // Normal ties-to-even around 1.0 (0x3C00) and 1.0 + 2^-10 (0x3C01).
        let ulp10 = 2.0f32.powi(-10);
        let half_ulp = ulp10 * 0.5;
        assert_eq!(f32_to_f16_bits(1.0 + half_ulp), 0x3C00); // tie -> even (0)
        assert_eq!(f32_to_f16_bits(1.0 + ulp10 + half_ulp), 0x3C02); // tie -> even (2)
        assert_eq!(f32_to_f16_bits(1.0 + half_ulp + 2.0f32.powi(-23)), 0x3C01); // above tie -> up

        // Subnormal ties-to-even around smallest subnormal 2^-24 (0x0001).
        let min_sub = 2.0f32.powi(-24);
        assert_eq!(f32_to_f16_bits(min_sub * 0.5), 0x0000); // tie -> even (0)
        assert_eq!(f32_to_f16_bits(-min_sub * 0.5), 0x8000); // negative zero preserved
        assert_eq!(f32_to_f16_bits(min_sub * 0.5001), 0x0001);
        assert_eq!(f32_to_f16_bits(min_sub * 1.5), 0x0002); // tie between 1 and 2 -> even (2)
        assert_eq!(f32_to_f16_bits(min_sub * 2.5), 0x0002); // tie between 2 and 3 -> even (2)

        // Subnormal-to-normal carry: midpoint between 0x03FF and 0x0400 rounds to even (0x0400).
        let min_norm = 2.0f32.powi(-14);
        assert_eq!(f32_to_f16_bits(min_norm - min_sub * 0.5), 0x0400);

        // Underflow well below subnormal range preserves sign.
        assert_eq!(f32_to_f16_bits(1e-20), 0x0000);
        assert_eq!(f32_to_f16_bits(-1e-20), 0x8000);
        assert_eq!(f32_to_f16_bits(f32::MIN_POSITIVE), 0x0000);

        // Overflow boundary: max finite f16 is 65504.0 (0x7BFF); 65520.0 ties to even -> +Inf.
        assert_eq!(f32_to_f16_bits(65504.0), 0x7BFF);
        assert_eq!(f32_to_f16_bits(65519.996), 0x7BFF);
        assert_eq!(f32_to_f16_bits(65520.0), 0x7C00);
        assert_eq!(f32_to_f16_bits(-65520.0), 0xFC00);
        assert_eq!(f32_to_f16_bits(f32::INFINITY), 0x7C00);
        assert_eq!(f32_to_f16_bits(f32::NEG_INFINITY), 0xFC00);
        assert!(f16_to_f32(f32_to_f16_bits(f32::NAN)).is_nan());
        assert!(f16_to_f32(f32_to_f16_bits(-f32::NAN)).is_nan());

        // quantize_f16_nodata idempotence and GDAL nodata mapping.
        for &v in &[-9999.0f32, -32768.0, -0.1, 0.0, 1.5, 65504.0] {
            let q = quantize_f16_nodata(v);
            assert_eq!(quantize_f16_nodata(q).to_bits(), q.to_bits());
        }
        assert!(quantize_f16_nodata(f32::NAN).is_nan());
    }

    #[test]
    fn reconstruct_predictor1_simd_and_scalar_tail_transitions_and_all_nodata() {
        let widths = [1u32, 3, 7, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65];
        for &w in &widths {
            let pixels = w as usize;

            // 1. All-nodata (mix of NaN and finite nodata sentinel).
            let all_nd: Vec<f32> = (0..pixels)
                .map(|i| if i % 2 == 0 { -9999.0 } else { f32::NAN })
                .collect();
            let raw_nd: Vec<u8> = all_nd.iter().flat_map(|v| v.to_le_bytes()).collect();
            let bands = reconstruct_predictor1(&raw_nd, w, 1, 1, ByteOrder::Little, Some(-9999.0)).unwrap();
            assert_stats_eq(bands[0].stats, BlockStats::ALL_NODATA, &format!("all_nd w={w}"));
            for p in 0..pixels {
                assert!(bands[0].data.get_f32(p).is_nan(), "expected NaN at p={p} w={w}");
            }

            // 2. Valid-in-tail-only (all pixels before the last are nodata; last pixel is valid).
            let mut tail_valid = vec![-9999.0f32; pixels];
            tail_valid[pixels - 1] = 7.25;
            let raw_tv: Vec<u8> = tail_valid.iter().flat_map(|v| v.to_le_bytes()).collect();
            let bands = reconstruct_predictor1(&raw_tv, w, 1, 1, ByteOrder::Little, Some(-9999.0)).unwrap();
            let exp_stats = finalize_stats(true, pixels > 1, 7.25, 7.25);
            assert_stats_eq(bands[0].stats, exp_stats, &format!("tail_valid w={w}"));
            assert_eq!(bands[0].data.get_f32(pixels - 1), 7.25);

            // 3. Nodata-in-tail-only (all pixels before the last are valid; last pixel is nodata).
            let mut tail_nd: Vec<f32> = (0..pixels).map(|i| (i as f32) * 1.5 - 10.0).collect();
            tail_nd[pixels - 1] = -9999.0;
            let raw_tn: Vec<u8> = tail_nd.iter().flat_map(|v| v.to_le_bytes()).collect();
            let bands = reconstruct_predictor1(&raw_tn, w, 1, 1, ByteOrder::Little, Some(-9999.0)).unwrap();
            if pixels == 1 {
                assert_stats_eq(bands[0].stats, BlockStats::ALL_NODATA, "tail_nd w=1");
            } else {
                let exp_min = -10.0f32;
                let exp_max = ((pixels - 2) as f32) * 1.5 - 10.0;
                assert_stats_eq(
                    bands[0].stats,
                    finalize_stats(true, true, exp_min, exp_max),
                    &format!("tail_nd w={w}"),
                );
            }
            assert!(bands[0].data.get_f32(pixels - 1).is_nan());

            // 4. nodata = Some(f32::NAN) only masks NaN pixels, preserving finite values.
            let vals: Vec<f32> = (0..pixels).map(|i| (i as f32) - 5.0).collect();
            let raw_vals: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            let bands = reconstruct_predictor1(&raw_vals, w, 1, 1, ByteOrder::Little, Some(f32::NAN)).unwrap();
            assert_stats_eq(
                bands[0].stats,
                finalize_stats(true, false, -5.0, (pixels - 1) as f32 - 5.0),
                &format!("nan_nodata w={w}"),
            );
        }

        // 5. Unaligned input slices (offsets 1, 2, 3) + extra trailing padding bytes.
        let vals: Vec<f32> = (0..35).map(|i| (i as f32) * 0.5 - 8.0).collect();
        let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        for offset in 1usize..=3 {
            let mut padded = vec![0xAAu8; offset];
            padded.extend_from_slice(&raw);
            padded.extend_from_slice(&[0x55; 7]);
            let bands = reconstruct_predictor1(&padded[offset..], 35, 1, 1, ByteOrder::Little, None).unwrap();
            for (i, &want) in vals.iter().enumerate() {
                assert_eq!(bands[0].data.get_f32(i).to_bits(), want.to_bits());
            }
            assert_stats_eq(
                bands[0].stats,
                finalize_stats(true, false, -8.0, 9.0),
                &format!("unaligned offset={offset}"),
            );
        }

        // 6. Zero-dimension tile succeeds with ALL_NODATA stats.
        let z = reconstruct_predictor1(&[], 0, 4, 1, ByteOrder::Little, None).unwrap();
        assert_eq!(z.len(), 1);
        assert_stats_eq(z[0].stats, BlockStats::ALL_NODATA, "zero dim");
    }

    #[test]
    fn reconstruct_predictor1_multiband_independent_band_stats_and_byte_orders() {
        let w = 7u32;
        let h = 3u32;
        let pixels = (w * h) as usize;
        let bands_count = 3usize;
        // Band 0: all valid (including -0.0 and subnormal)
        // Band 1: all nodata (-9999.0 and NaN)
        // Band 2: mixed valid and nodata
        let mut interleaved = Vec::with_capacity(pixels * bands_count);
        for p in 0..pixels {
            let b0 = if p == 0 {
                -0.0f32
            } else if p == 1 {
                f32::from_bits(1)
            } else {
                (p as f32) * 2.0
            };
            let b1 = if p % 2 == 0 { -9999.0 } else { f32::NAN };
            let b2 = if p % 3 == 0 { -9999.0 } else { -(p as f32) };
            interleaved.extend_from_slice(&[b0, b1, b2]);
        }

        for bo in [ByteOrder::Little, ByteOrder::Big] {
            let raw: Vec<u8> = interleaved
                .iter()
                .flat_map(|v| match bo {
                    ByteOrder::Little => v.to_le_bytes(),
                    ByteOrder::Big => v.to_be_bytes(),
                })
                .collect();
            let out = reconstruct_predictor1(&raw, w, h, bands_count, bo, Some(-9999.0)).unwrap();
            assert_eq!(out.len(), 3);

            // Band 0: all valid, -0.0 and subnormal bit-exact.
            assert!(out[0].stats.no_nodata && !out[0].stats.all_nodata);
            assert_eq!(out[0].data.get_f32(0).to_bits(), (-0.0f32).to_bits());
            assert_eq!(out[0].data.get_f32(1).to_bits(), 1u32);
            assert_eq!(out[0].stats.max, ((pixels - 1) as f32) * 2.0);

            // Band 1: all nodata.
            assert_stats_eq(out[1].stats, BlockStats::ALL_NODATA, &format!("b1 bo={bo:?}"));

            // Band 2: mixed.
            assert!(!out[2].stats.all_nodata && !out[2].stats.no_nodata);
            assert_eq!(out[2].stats.min, -((pixels - 1) as f32));
            assert_eq!(out[2].stats.max, -1.0);
        }
    }

    #[test]
    fn reconstruct_subbyte_1bit_msb_first_row_padding_multiband_and_nodata() {
        // Explicit MSB-first single-byte check: 0b1011_0100 -> [1, 0, 1, 1, 0, 1, 0, 0]
        let out = reconstruct_subbyte(&[0b1011_0100], 8, 1, 1, 1, None).unwrap();
        let BandData::U8 { ref data, nodata } = out[0].data else {
            panic!("expected BandData::U8");
        };
        assert_eq!(nodata, None);
        assert_eq!(&**data, &[1, 0, 1, 1, 0, 1, 0, 0]);
        assert_stats_eq(out[0].stats, finalize_stats(true, false, 0.0, 1.0), "1bit basic");

        // Multi-row, odd widths, multi-band with non-zero trailing pad bits per row.
        for &w in &[1u32, 3, 7, 8, 9, 15, 16, 17] {
            let h = 3u32;
            for bands in [1usize, 2, 3, 4] {
                let samples_per_row = (w as usize) * bands;
                let row_bytes = samples_per_row.div_ceil(8);
                let mut raw = vec![0xFFu8; row_bytes * (h as usize)]; // fill with 1s so pad bits are non-zero
                let mut expected = vec![vec![0u8; (w * h) as usize]; bands];

                for y in 0..h as usize {
                    let row = &mut raw[y * row_bytes..(y + 1) * row_bytes];
                    // Clear data bits, keep trailing pad bits set to 1.
                    for s in 0..samples_per_row {
                        let bit = ((y * 7 + s * 3 + 1) & 1) as u8;
                        let byte_idx = s >> 3;
                        let shift = 7 - (s & 7);
                        if bit == 0 {
                            row[byte_idx] &= !(1u8 << shift);
                        } else {
                            row[byte_idx] |= 1u8 << shift;
                        }
                        let x = s / bands;
                        let b = s % bands;
                        expected[b][y * (w as usize) + x] = bit;
                    }
                }

                for nd in [None, Some(0.0f32), Some(1.0), Some(0.5), Some(-1.0), Some(256.0), Some(f32::NAN)] {
                    let decoded = reconstruct_subbyte(&raw, w, h, bands, 1, nd).unwrap();
                    assert_eq!(decoded.len(), bands);
                    let exp_nd = nd
                        .filter(|v| v.is_finite() && *v >= 0.0 && *v <= 255.0 && v.fract() == 0.0)
                        .map(|v| v as u8);
                    for b in 0..bands {
                        let BandData::U8 { ref data, nodata } = decoded[b].data else {
                            panic!("expected BandData::U8");
                        };
                        assert_eq!(nodata, exp_nd);
                        assert_eq!(&**data, expected[b].as_slice(), "1bit w={w} bands={bands} b={b}");
                    }
                }
            }
        }

        // All-nodata 1-bit tile.
        let zeros = [0u8; 2];
        let nd_only = reconstruct_subbyte(&zeros, 5, 2, 1, 1, Some(0.0)).unwrap();
        assert_stats_eq(nd_only[0].stats, BlockStats::ALL_NODATA, "1bit all nodata");
    }

    #[test]
    fn reconstruct_subbyte_4bit_msb_first_row_padding_multiband_and_nodata() {
        // Explicit MSB-first nibble check: 0xA5 -> [10, 5]
        let out = reconstruct_subbyte(&[0xA5], 2, 1, 1, 4, None).unwrap();
        let BandData::U8 { ref data, nodata } = out[0].data else {
            panic!("expected BandData::U8");
        };
        assert_eq!(nodata, None);
        assert_eq!(&**data, &[0xA, 0x5]);
        assert_stats_eq(out[0].stats, finalize_stats(true, false, 5.0, 10.0), "4bit basic");

        // Multi-row, odd/even widths, multi-band with non-zero trailing pad nibbles per row.
        for &w in &[1u32, 2, 3, 5, 16, 17] {
            let h = 3u32;
            for bands in [1usize, 2, 3, 4] {
                let samples_per_row = (w as usize) * bands;
                let row_bytes = samples_per_row.div_ceil(2);
                let mut raw = vec![0xFFu8; row_bytes * (h as usize)]; // non-zero pad nibble
                let mut expected = vec![vec![0u8; (w * h) as usize]; bands];

                for y in 0..h as usize {
                    let row = &mut raw[y * row_bytes..(y + 1) * row_bytes];
                    for s in 0..samples_per_row {
                        let nib = ((y * 5 + s * 3 + 2) & 0x0F) as u8;
                        let byte_idx = s >> 1;
                        if (s & 1) == 0 {
                            row[byte_idx] = (nib << 4) | (row[byte_idx] & 0x0F);
                        } else {
                            row[byte_idx] = (row[byte_idx] & 0xF0) | nib;
                        }
                        let x = s / bands;
                        let b = s % bands;
                        expected[b][y * (w as usize) + x] = nib;
                    }
                }

                let decoded = reconstruct_subbyte(&raw, w, h, bands, 4, Some(15.0)).unwrap();
                assert_eq!(decoded.len(), bands);
                for b in 0..bands {
                    let BandData::U8 { ref data, nodata } = decoded[b].data else {
                        panic!("expected BandData::U8");
                    };
                    assert_eq!(nodata, Some(15));
                    assert_eq!(&**data, expected[b].as_slice(), "4bit w={w} bands={bands} b={b}");
                }
            }
        }

        // Unsupported sub-byte bit depths return Err(Unsupported).
        for bad_bits in [0u8, 2, 3, 5, 8, 16] {
            assert!(matches!(
                reconstruct_subbyte(&[0u8; 16], 2, 2, 1, bad_bits, None),
                Err(CodecError::Unsupported(_))
            ));
        }
    }

    #[test]
    fn reconstruct_uint12_msb_first_odd_even_rows_padding_multiband_and_nodata() {
        for &w in &[1u32, 2, 3, 4, 5, 17] {
            let h = 3u32;
            for bands in [1usize, 2, 3, 4] {
                let samples_per_row = (w as usize) * bands;
                let row_bytes = (samples_per_row * 3).div_ceil(2);
                let mut raw = vec![0xFFu8; row_bytes * (h as usize)]; // non-zero trailing pad nibble
                let mut expected = vec![vec![0u16; (w * h) as usize]; bands];

                for y in 0..h as usize {
                    let row = &mut raw[y * row_bytes..(y + 1) * row_bytes];
                    let mut s = 0usize;
                    while s < samples_per_row {
                        let v0 = (((y * 257 + s * 409) & 0x0FFF) as u16).min(4095);
                        let x0 = s / bands;
                        let b0 = s % bands;
                        expected[b0][y * (w as usize) + x0] = v0;
                        let byte_off = (s >> 1) * 3;
                        row[byte_off] = (v0 >> 4) as u8;
                        if s + 1 < samples_per_row {
                            let v1 = (((y * 257 + (s + 1) * 409) & 0x0FFF) as u16).min(4095);
                            let x1 = (s + 1) / bands;
                            let b1 = (s + 1) % bands;
                            expected[b1][y * (w as usize) + x1] = v1;
                            row[byte_off + 1] = (((v0 & 0x0F) as u8) << 4) | ((v1 >> 8) as u8);
                            row[byte_off + 2] = (v1 & 0xFF) as u8;
                        } else {
                            // Keep low nibble as 0x0F to prove row padding is ignored.
                            row[byte_off + 1] = (((v0 & 0x0F) as u8) << 4) | 0x0F;
                        }
                        s += 2;
                    }
                }

                for nd in [None, Some(0.0f32), Some(4095.0), Some(4096.0), Some(-1.0), Some(1.5), Some(f32::NAN)] {
                    let decoded = reconstruct_uint12(&raw, w, h, bands, nd).unwrap();
                    assert_eq!(decoded.len(), bands);
                    let exp_nd = nd
                        .filter(|v| v.is_finite() && *v >= 0.0 && *v <= 4095.0 && v.fract() == 0.0)
                        .map(|v| v as u16);
                    for b in 0..bands {
                        let BandData::U16 { ref data, nodata } = decoded[b].data else {
                            panic!("expected BandData::U16");
                        };
                        assert_eq!(nodata, exp_nd);
                        assert_eq!(&**data, expected[b].as_slice(), "uint12 w={w} bands={bands} b={b}");
                    }
                }
            }
        }

        // All-nodata 12-bit tile (two samples = 4095, 4095 -> 0xFF, 0xFF, 0xFF).
        let nd_only = reconstruct_uint12(&[0xFF, 0xFF, 0xFF], 2, 1, 1, Some(4095.0)).unwrap();
        assert_stats_eq(nd_only[0].stats, BlockStats::ALL_NODATA, "uint12 all nodata");
    }

    #[test]
    fn reconstruct_f16_uncompressed_le_be_multiband_and_quantized_nodata() {
        let f16_nd_bits = f32_to_f16_bits(-9999.0); // quantizes to -10000.0
        assert_eq!(f16_to_f32(f16_nd_bits), -10000.0);

        for &w in &[1u32, 3, 7, 17] {
            let h = 2u32;
            let pixels = (w * h) as usize;
            for bands in [1usize, 2, 3, 4] {
                let sample_bits: Vec<u16> = (0..pixels * bands)
                    .map(|i| match i % 8 {
                        0 => f16_nd_bits,
                        1 => 0x0001, // smallest subnormal
                        2 => 0x8000, // -0.0
                        3 => 0x3C00, // 1.0
                        4 => 0xBC00, // -1.0
                        5 => 0x7E00, // NaN
                        6 => 0x7C00, // +Inf
                        _ => 0x4500, // 5.0
                    })
                    .collect();

                for bo in [ByteOrder::Little, ByteOrder::Big] {
                    let raw: Vec<u8> = sample_bits
                        .iter()
                        .flat_map(|b| match bo {
                            ByteOrder::Little => b.to_le_bytes(),
                            ByteOrder::Big => b.to_be_bytes(),
                        })
                        .collect();
                    let decoded = reconstruct_f16_uncompressed(&raw, w, h, bands, bo, Some(-9999.0)).unwrap();
                    assert_eq!(decoded.len(), bands);
                    let qnd = Some(quantize_f16_nodata(-9999.0));
                    for b in 0..bands {
                        let mut av = false;
                        let mut an = false;
                        let mut mn = f32::INFINITY;
                        let mut mx = f32::NEG_INFINITY;
                        for p in 0..pixels {
                            let (exp, is_nd) = check_val(f16_to_f32(sample_bits[p * bands + b]), qnd);
                            let got = decoded[b].data.get_f32(p);
                            if is_nd {
                                an = true;
                                assert!(got.is_nan(), "f16 NaN mismatch w={w} bands={bands} bo={bo:?} b={b} p={p}");
                            } else {
                                av = true;
                                mn = mn.min(exp);
                                mx = mx.max(exp);
                                assert_eq!(got.to_bits(), exp.to_bits());
                            }
                        }
                        assert_stats_eq(
                            decoded[b].stats,
                            finalize_stats(av, an, mn, mx),
                            &format!("f16 w={w} bands={bands} bo={bo:?} b={b}"),
                        );
                    }
                }
            }
        }

        // All-nodata f16 tile via quantized nodata.
        let raw_all_nd: Vec<u8> = [f16_nd_bits; 4].iter().flat_map(|b| b.to_be_bytes()).collect();
        let all_nd = reconstruct_f16_uncompressed(&raw_all_nd, 2, 2, 1, ByteOrder::Big, Some(-9999.0)).unwrap();
        assert_stats_eq(all_nd[0].stats, BlockStats::ALL_NODATA, "f16 all nodata");
    }

    #[test]
    fn reconstruct_f64_uncompressed_le_be_multiband_precision_and_stat_clamping() {
        for &w in &[1u32, 3, 7, 17] {
            let h = 2u32;
            let pixels = (w * h) as usize;
            for bands in [1usize, 2, 3, 4] {
                let vals: Vec<f64> = (0..pixels * bands)
                    .map(|i| match i % 7 {
                        0 => -9999.0,
                        1 => 1.0 + 1e-15, // exceeds f32 precision
                        2 => 1e100,       // exceeds f32::MAX -> clamps stat to f32::MAX
                        3 => -1e100,      // below f32::MIN -> clamps stat to f32::MIN
                        4 => -0.0,
                        5 => f64::NAN,
                        _ => std::f64::consts::PI * (i as f64),
                    })
                    .collect();

                for bo in [ByteOrder::Little, ByteOrder::Big] {
                    let raw: Vec<u8> = vals
                        .iter()
                        .flat_map(|v| match bo {
                            ByteOrder::Little => v.to_le_bytes(),
                            ByteOrder::Big => v.to_be_bytes(),
                        })
                        .collect();
                    let decoded = reconstruct_f64_uncompressed(&raw, w, h, bands, bo, Some(-9999.0)).unwrap();
                    assert_eq!(decoded.len(), bands);
                    for b in 0..bands {
                        let BandData::F64(ref slice) = decoded[b].data else {
                            panic!("expected BandData::F64");
                        };
                        let mut av = false;
                        let mut an = false;
                        let mut mn = f64::INFINITY;
                        let mut mx = f64::NEG_INFINITY;
                        for p in 0..pixels {
                            let (exp, is_nd) = check_val_f64(vals[p * bands + b], Some(-9999.0));
                            let got = slice[p];
                            if is_nd {
                                an = true;
                                assert!(got.is_nan(), "f64 NaN mismatch w={w} bands={bands} bo={bo:?} b={b} p={p}");
                            } else {
                                av = true;
                                mn = mn.min(exp);
                                mx = mx.max(exp);
                                assert_eq!(
                                    got.to_bits(),
                                    exp.to_bits(),
                                    "f64 bit mismatch w={w} bands={bands} bo={bo:?} b={b} p={p}"
                                );
                            }
                        }
                        assert_stats_eq(
                            decoded[b].stats,
                            finalize_stats(av, an, clamp_f64_stat(mn), clamp_f64_stat(mx)),
                            &format!("f64 w={w} bands={bands} bo={bo:?} b={b}"),
                        );
                    }
                }
            }
        }

        // All-nodata f64 tile.
        let raw_all_nd: Vec<u8> = [-9999.0f64, f64::NAN]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let all_nd = reconstruct_f64_uncompressed(&raw_all_nd, 2, 1, 1, ByteOrder::Little, Some(-9999.0)).unwrap();
        assert_stats_eq(all_nd[0].stats, BlockStats::ALL_NODATA, "f64 all nodata");
    }
}
