//! Predictor 3 (TIFF Technical Note 3 floating-point byte-unshuffle) decoders, SIMD kernels,
//! and forward encoders.

use crate::ByteOrder;

use super::pred1::{
    f16_to_f32, quantize_f16_nodata, reconstruct_f16_uncompressed, reconstruct_f64_uncompressed,
};
use super::{
    BandStatAcc, check_complex_f32, check_complex_f64, check_val, check_val_f64, finalize_stats,
    prefix_sum_scalar, validate_tile_buf,
};
#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
use super::{prefix_sum_stride1_simd, prefix_sum_stride3_simd};
use crate::CodecError;
use crate::slab::{AlignedF32Slab, BandData, DecodedBand};

// ============================================================================
// ARM64 NEON Unshuffle Kernels
// ============================================================================

/// Transpose 4×16 byte planes `(b0=LSB .. b3=MSB)` into 16 `f32` values, normalize nodata,
/// accumulate min/max/valid/nodata masks, and store to `dst_f32`.
///
/// # Safety
/// Must be called on an `aarch64` target (NEON is mandatory). Caller must ensure `dst_f32`
/// points to at least 16 writable `f32` elements.
#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[derive(Debug)]
struct BandF32Stats<'a> {
    any_valid: &'a mut bool,
    any_nodata: &'a mut bool,
    min_val: &'a mut f32,
    max_val: &'a mut f32,
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[derive(Debug)]
struct Rgb3F32Stats<'a> {
    any_valid: &'a mut [bool; 3],
    any_nodata: &'a mut [bool; 3],
    min_val: &'a mut [f32; 3],
    max_val: &'a mut [f32; 3],
}

/// Portable SIMD 1-band Predictor-3 byte-unshuffle across NEON (16-wide), AVX2 (32-wide),
/// and WASM `simd128` (16-wide).
///
/// # Safety
/// On `x86_64`, caller must verify `is_x86_feature_detected!("avx2")`. Caller must ensure
/// `p0..p3` each have length `>= dst.len()`.
#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
#[cfg_attr(not(target_arch = "x86_64"), inline(always))]
unsafe fn unshuffle_row_stride1_simd(
    planes: [&[u8]; 4],
    dst: &mut [f32],
    finite_nodata: Option<f32>,
    stats: BandF32Stats<'_>,
) {
    use super::simd_ops::decode;
    let [p0, p1, p2, p3] = planes;
    let BandF32Stats {
        any_valid,
        any_nodata,
        min_val,
        max_val,
    } = stats;
    let n = dst.len();
    let mut i = 0usize;

    // SAFETY: Caller guarantees target SIMD availability.
    let mut st = unsafe { decode::f32_stats_init(finite_nodata) };

    while i + decode::P3_STRIDE1_LANES <= n {
        // SAFETY: `i + P3_STRIDE1_LANES <= n == dst.len()` and caller guarantees `p0..p3`
        // each have `>= n` bytes.
        unsafe {
            decode::p3_unshuffle_stride1_chunk(
                [
                    p0.as_ptr().add(i),
                    p1.as_ptr().add(i),
                    p2.as_ptr().add(i),
                    p3.as_ptr().add(i),
                ],
                dst.as_mut_ptr().add(i),
                &mut st,
            );
        }
        i += decode::P3_STRIDE1_LANES;
    }

    // SAFETY: Caller guarantees target SIMD availability.
    unsafe { decode::f32_stats_reduce(&st, any_valid, any_nodata, min_val, max_val) };

    while i < n {
        let raw = f32::from_le_bytes([p3[i], p2[i], p1[i], p0[i]]);
        let (v, is_nd) = check_val(raw, finite_nodata);
        dst[i] = v;
        if is_nd {
            *any_nodata = true;
        } else {
            *any_valid = true;
            if v < *min_val {
                *min_val = v;
            }
            if v > *max_val {
                *max_val = v;
            }
        }
        i += 1;
    }
}

/// Portable SIMD 3-band chunky Predictor-3 byte-unshuffle + planar deinterleave (16 RGB pixels /
/// 48 floats / 192 bytes per iteration) across NEON (`vld3q_u8`) and AVX2 (`pshufb`).
///
/// # Safety
/// On `x86_64`, caller must verify `is_x86_feature_detected!("avx2")`. Caller must ensure
/// `p0..p3` each have `>= dst0.len() * 3` bytes and `dst1.len() >= dst0.len()`,
/// `dst2.len() >= dst0.len()`.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
#[cfg_attr(not(target_arch = "x86_64"), inline(always))]
unsafe fn unshuffle_row_stride3_simd(
    planes: [&[u8]; 4],
    dst: [&mut [f32]; 3],
    finite_nodata: Option<f32>,
    stats: &mut Rgb3F32Stats<'_>,
) {
    use super::simd_ops::decode;
    let [p0, p1, p2, p3] = planes;
    let [dst0, dst1, dst2] = dst;
    let Rgb3F32Stats {
        any_valid,
        any_nodata,
        min_val,
        max_val,
    } = stats;
    let w = dst0.len();
    let mut x = 0usize;

    // SAFETY: Caller guarantees target SIMD availability.
    let mut states = unsafe { [decode::f32_stats_init(finite_nodata); 3] };

    while x + 16 <= w {
        let byte_off = x * 3;
        // SAFETY: `x + 16 <= w` guarantees `byte_off + 48 <= w * 3 <= p*.len()` and 16 writable
        // `f32`s at `dst{0,1,2}.as_mut_ptr().add(x)`.
        unsafe {
            decode::p3_unshuffle_stride3_16(
                [
                    p0.as_ptr().add(byte_off),
                    p1.as_ptr().add(byte_off),
                    p2.as_ptr().add(byte_off),
                    p3.as_ptr().add(byte_off),
                ],
                [
                    dst0.as_mut_ptr().add(x),
                    dst1.as_mut_ptr().add(x),
                    dst2.as_mut_ptr().add(x),
                ],
                &mut states,
            );
        }
        x += 16;
    }

    for b in 0..3 {
        // SAFETY: Caller guarantees target SIMD availability.
        unsafe {
            decode::f32_stats_reduce(
                &states[b],
                &mut any_valid[b],
                &mut any_nodata[b],
                &mut min_val[b],
                &mut max_val[b],
            );
        }
    }

    while x < w {
        let base = x * 3;
        for (b, dst) in [(0, &mut *dst0), (1, &mut *dst1), (2, &mut *dst2)] {
            let idx = base + b;
            let raw = f32::from_le_bytes([p3[idx], p2[idx], p1[idx], p0[idx]]);
            let (v, is_nd) = check_val(raw, finite_nodata);
            dst[x] = v;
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
        x += 1;
    }
}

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
    let (pixels, samples_per_row, row_bytes) =
        validate_tile_buf(raw.len(), tile_w, tile_h, bands_in_tile, 4)?;
    let finite_nodata = nodata.filter(|v| !v.is_nan());
    let w = tile_w as usize;
    let h = tile_h as usize;

    if bands_in_tile == 1 {
        let mut slab = AlignedF32Slab::new_uninit(pixels);
        let mut any_valid = false;
        let mut any_nodata = false;
        let mut min_val = f32::INFINITY;
        let mut max_val = f32::NEG_INFINITY;

        #[cfg(target_arch = "x86_64")]
        let use_simd = std::is_x86_feature_detected!("avx2");
        #[cfg(any(
            target_arch = "aarch64",
            all(target_arch = "wasm32", target_feature = "simd128")
        ))]
        let use_simd = true;

        for y in 0..h {
            let row = &mut raw[y * row_bytes..(y + 1) * row_bytes];
            #[cfg(any(
                target_arch = "aarch64",
                target_arch = "x86_64",
                all(target_arch = "wasm32", target_feature = "simd128")
            ))]
            if use_simd {
                // SAFETY: Target SIMD (+AVX2 on x86_64) verified above; `prefix_sum_stride1_simd`
                // bounds all accesses to `row.len()`.
                unsafe { prefix_sum_stride1_simd(row) };
            } else {
                prefix_sum_scalar(row, 1);
            }
            #[cfg(not(any(
                target_arch = "aarch64",
                target_arch = "x86_64",
                all(target_arch = "wasm32", target_feature = "simd128")
            )))]
            prefix_sum_scalar(row, 1);

            let p0 = &row[0..w];
            let p1 = &row[w..2 * w];
            let p2 = &row[2 * w..3 * w];
            let p3 = &row[3 * w..4 * w];
            let dst_row = &mut slab[y * w..(y + 1) * w];

            #[cfg(any(
                target_arch = "aarch64",
                target_arch = "x86_64",
                all(target_arch = "wasm32", target_feature = "simd128")
            ))]
            if use_simd {
                // SAFETY: Target SIMD (+AVX2 on x86_64) verified above; `p0..p3` and `dst_row` all have length `w`.
                unsafe {
                    unshuffle_row_stride1_simd(
                        [p0, p1, p2, p3],
                        dst_row,
                        finite_nodata,
                        BandF32Stats {
                            any_valid: &mut any_valid,
                            any_nodata: &mut any_nodata,
                            min_val: &mut min_val,
                            max_val: &mut max_val,
                        },
                    );
                }
                continue;
            }
            for x in 0..w {
                let v_raw = f32::from_le_bytes([p3[x], p2[x], p1[x], p0[x]]);
                let (v, is_nd) = check_val(v_raw, finite_nodata);
                dst_row[x] = v;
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
        }

        Ok(vec![DecodedBand {
            data: BandData::F32(slab),
            width: tile_w,
            height: tile_h,
            stats: finalize_stats(any_valid, any_nodata, min_val, max_val),
        }])
    } else if bands_in_tile == 3 {
        // Dedicated 3-band chunky satellite RGB fast path!
        let mut s0 = AlignedF32Slab::new_uninit(pixels);
        let mut s1 = AlignedF32Slab::new_uninit(pixels);
        let mut s2 = AlignedF32Slab::new_uninit(pixels);
        let mut any_valid = [false; 3];
        let mut any_nodata = [false; 3];
        let mut min_val = [f32::INFINITY; 3];
        let mut max_val = [f32::NEG_INFINITY; 3];

        #[cfg(target_arch = "x86_64")]
        let use_simd = std::is_x86_feature_detected!("avx2");
        #[cfg(any(
            target_arch = "aarch64",
            all(target_arch = "wasm32", target_feature = "simd128")
        ))]
        let use_simd = true;

        for y in 0..h {
            let row = &mut raw[y * row_bytes..(y + 1) * row_bytes];
            #[cfg(any(
                target_arch = "aarch64",
                target_arch = "x86_64",
                all(target_arch = "wasm32", target_feature = "simd128")
            ))]
            if use_simd {
                // SAFETY: Target SIMD (+AVX2 on x86_64) verified above; `prefix_sum_stride3_simd`
                // bounds all accesses to `row.len()`.
                unsafe { prefix_sum_stride3_simd(row) };
            } else {
                prefix_sum_scalar(row, 3);
            }
            #[cfg(not(any(
                target_arch = "aarch64",
                target_arch = "x86_64",
                all(target_arch = "wasm32", target_feature = "simd128")
            )))]
            prefix_sum_scalar(row, 3);

            let p0 = &row[0..samples_per_row];
            let p1 = &row[samples_per_row..2 * samples_per_row];
            let p2 = &row[2 * samples_per_row..3 * samples_per_row];
            let p3 = &row[3 * samples_per_row..4 * samples_per_row];
            let row_off = y * w;

            #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
            if use_simd {
                // SAFETY: Target SIMD (+AVX2 on x86_64) verified above; `p0..p3` each have
                // `samples_per_row == w * 3` bytes and each destination row slice has length `w`.
                unsafe {
                    let mut stats = Rgb3F32Stats {
                        any_valid: &mut any_valid,
                        any_nodata: &mut any_nodata,
                        min_val: &mut min_val,
                        max_val: &mut max_val,
                    };
                    unshuffle_row_stride3_simd(
                        [p0, p1, p2, p3],
                        [
                            &mut s0[row_off..row_off + w],
                            &mut s1[row_off..row_off + w],
                            &mut s2[row_off..row_off + w],
                        ],
                        finite_nodata,
                        &mut stats,
                    );
                }
                continue;
            }
            for x in 0..w {
                let base = x * 3;
                for (b, slab) in [(0, &mut s0), (1, &mut s1), (2, &mut s2)] {
                    let idx = base + b;
                    let v_raw = f32::from_le_bytes([p3[idx], p2[idx], p1[idx], p0[idx]]);
                    let (v, is_nd) = check_val(v_raw, finite_nodata);
                    slab[row_off + x] = v;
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
        }

        Ok(vec![
            DecodedBand {
                data: BandData::F32(s0),
                width: tile_w,
                height: tile_h,
                stats: finalize_stats(any_valid[0], any_nodata[0], min_val[0], max_val[0]),
            },
            DecodedBand {
                data: BandData::F32(s1),
                width: tile_w,
                height: tile_h,
                stats: finalize_stats(any_valid[1], any_nodata[1], min_val[1], max_val[1]),
            },
            DecodedBand {
                data: BandData::F32(s2),
                width: tile_w,
                height: tile_h,
                stats: finalize_stats(any_valid[2], any_nodata[2], min_val[2], max_val[2]),
            },
        ])
    } else {
        let mut slabs: Vec<AlignedF32Slab> = (0..bands_in_tile)
            .map(|_| AlignedF32Slab::new_uninit(pixels))
            .collect();
        let mut any_valid = vec![false; bands_in_tile];
        let mut any_nodata = vec![false; bands_in_tile];
        let mut min_val = vec![f32::INFINITY; bands_in_tile];
        let mut max_val = vec![f32::NEG_INFINITY; bands_in_tile];

        for y in 0..h {
            let row = &mut raw[y * row_bytes..(y + 1) * row_bytes];
            prefix_sum_scalar(row, bands_in_tile);

            let p0 = &row[0..samples_per_row];
            let p1 = &row[samples_per_row..2 * samples_per_row];
            let p2 = &row[2 * samples_per_row..3 * samples_per_row];
            let p3 = &row[3 * samples_per_row..4 * samples_per_row];
            let row_off = y * w;

            for x in 0..w {
                let base = x * bands_in_tile;
                for b in 0..bands_in_tile {
                    let idx = base + b;
                    let v_raw = f32::from_le_bytes([p3[idx], p2[idx], p1[idx], p0[idx]]);
                    let (v, is_nd) = check_val(v_raw, finite_nodata);
                    slabs[b][row_off + x] = v;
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
    let is_floating_point = match predictor {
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

    let (pixels, samples_per_row, row_bytes) =
        validate_tile_buf(raw.len(), tile_w, tile_h, bands_in_tile, 2)?;
    let finite_nodata = nodata.filter(|v| !v.is_nan()).map(quantize_f16_nodata);
    let w = tile_w as usize;
    let h = tile_h as usize;
    let mut slabs: Vec<AlignedF32Slab> = (0..bands_in_tile)
        .map(|_| AlignedF32Slab::new_uninit(pixels))
        .collect();
    let mut stats = vec![BandStatAcc::<f32>::EMPTY; bands_in_tile];

    if is_floating_point {
        for y in 0..h {
            let row = &mut raw[y * row_bytes..(y + 1) * row_bytes];
            prefix_sum_scalar(row, bands_in_tile);
            let (hi, lo) = row.split_at(samples_per_row);
            // Band-outer per row: stats stay in registers; per-band sample order is unchanged.
            for (b, (slab, stat)) in slabs.iter_mut().zip(stats.iter_mut()).enumerate() {
                let dst = &mut slab[y * w..(y + 1) * w];
                let mut s = *stat;
                for (x, out) in dst.iter_mut().enumerate() {
                    let idx = x * bands_in_tile + b;
                    let bits = u16::from_be_bytes([hi[idx], lo[idx]]);
                    let (v, is_nd) = check_val(f16_to_f32(bits), finite_nodata);
                    *out = v;
                    s.record(v, is_nd);
                }
                *stat = s;
            }
        }
    } else {
        for y in 0..h {
            let (row, _) = raw[y * row_bytes..(y + 1) * row_bytes].as_chunks::<2>();
            // Band-outer per row: stats stay in registers; per-band sample order is unchanged.
            for (b, (slab, stat)) in slabs.iter_mut().zip(stats.iter_mut()).enumerate() {
                let dst = &mut slab[y * w..(y + 1) * w];
                let mut s = *stat;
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
                *stat = s;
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
            stats: stats[b].finalize(),
        })
        .collect())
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
    let is_floating_point = match predictor {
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
    let (pixels, samples_per_row, row_bytes) =
        validate_tile_buf(raw.len(), tile_w, tile_h, bands_in_tile, 8)?;
    let finite_nodata = nodata.filter(|v| !v.is_nan());
    let w = tile_w as usize;
    let h = tile_h as usize;
    let mut slabs: Vec<Vec<f64>> = (0..bands_in_tile)
        .map(|_| vec![0.0f64; pixels])
        .collect();
    let mut stats = vec![BandStatAcc::<f64>::EMPTY; bands_in_tile];

    if is_floating_point {
        for y in 0..h {
            let row = &mut raw[y * row_bytes..(y + 1) * row_bytes];
            prefix_sum_scalar(row, bands_in_tile);
            let row = &*row;
            // Band-outer per row: stats stay in registers; per-band sample order is unchanged.
            for (b, (slab, stat)) in slabs.iter_mut().zip(stats.iter_mut()).enumerate() {
                let dst = &mut slab[y * w..(y + 1) * w];
                let mut s = *stat;
                for (x, out) in dst.iter_mut().enumerate() {
                    let idx = x * bands_in_tile + b;
                    let vf = f64::from_le_bytes(std::array::from_fn(|k| {
                        row[(7 - k) * samples_per_row + idx]
                    }));
                    let (v, is_nd) = check_val_f64(vf, finite_nodata);
                    *out = v;
                    s.record(v, is_nd);
                }
                *stat = s;
            }
        }
    } else {
        let (chunks, _) = raw.as_chunks::<8>();
        for y in 0..h {
            let row_off = y * w;
            // Band-outer per row: stats stay in registers; per-band sample order is unchanged.
            for (b, (slab, stat)) in slabs.iter_mut().zip(stats.iter_mut()).enumerate() {
                let dst = &mut slab[row_off..row_off + w];
                let mut s = *stat;
                let mut acc = 0u64;
                for (x, out) in dst.iter_mut().enumerate() {
                    let bytes = chunks[(row_off + x) * bands_in_tile + b];
                    let delta = match byte_order {
                        ByteOrder::Little => u64::from_le_bytes(bytes),
                        ByteOrder::Big => u64::from_be_bytes(bytes),
                    };
                    acc = acc.wrapping_add(delta);
                    let (v, is_nd) = check_val_f64(f64::from_bits(acc), finite_nodata);
                    *out = v;
                    s.record(v, is_nd);
                }
                *stat = s;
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
            stats: stats[b].finalize(),
        })
        .collect())
}

trait ComplexFloatSample: Copy {
    type Bits: Copy + Default;
    type Chunk: Copy;
    type Slab: std::ops::DerefMut<Target = [Self]>;
    const COMP_BYTES: usize;
    const EMPTY_STAT: BandStatAcc<Self>;

    fn new_slab(pixels: usize) -> Self::Slab;
    fn nodata_from_f64(nd: Option<f64>) -> Option<Self>;
    fn from_planes(planes: &[&[u8]; 8], idx: usize) -> Self;
    fn as_chunks(raw: &[u8]) -> &[Self::Chunk];
    fn bits_from_chunk(chunk: Self::Chunk, bo: ByteOrder) -> Self::Bits;
    fn add_bits(a: Self::Bits, b: Self::Bits) -> Self::Bits;
    fn from_bits(b: Self::Bits) -> Self;
    fn check(re: Self, im: Self, nodata: Option<Self>, stat: &mut BandStatAcc<Self>) -> (Self, Self);
    fn into_band_data(re: Self::Slab, im: Self::Slab) -> BandData;
    fn finalize_stat(stat: BandStatAcc<Self>) -> crate::slab::BlockStats;
}

impl ComplexFloatSample for f32 {
    type Bits = u32;
    type Chunk = [u8; 4];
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
    fn as_chunks(raw: &[u8]) -> &[[u8; 4]] {
        raw.as_chunks::<4>().0
    }
    #[inline(always)]
    fn bits_from_chunk(b: [u8; 4], bo: ByteOrder) -> u32 {
        match bo {
            ByteOrder::Little => u32::from_le_bytes(b),
            ByteOrder::Big => u32::from_be_bytes(b),
        }
    }
    #[inline(always)]
    fn add_bits(a: u32, b: u32) -> u32 {
        a.wrapping_add(b)
    }
    #[inline(always)]
    fn from_bits(b: u32) -> f32 {
        f32::from_bits(b)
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
    type Bits = u64;
    type Chunk = [u8; 8];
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
    fn as_chunks(raw: &[u8]) -> &[[u8; 8]] {
        raw.as_chunks::<8>().0
    }
    #[inline(always)]
    fn bits_from_chunk(b: [u8; 8], bo: ByteOrder) -> u64 {
        match bo {
            ByteOrder::Little => u64::from_le_bytes(b),
            ByteOrder::Big => u64::from_be_bytes(b),
        }
    }
    #[inline(always)]
    fn add_bits(a: u64, b: u64) -> u64 {
        a.wrapping_add(b)
    }
    #[inline(always)]
    fn from_bits(b: u64) -> f64 {
        f64::from_bits(b)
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
                CodecError::Unsupported(
                    "Predictor::FloatingPoint requires a mutable buffer".into(),
                )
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
    let samples_per_row = w
        .checked_mul(comp_stride)
        .ok_or(CodecError::SizeMismatch {
            expected: usize::MAX,
            got: active_len,
        })?;

    let finite_nodata = S::nodata_from_f64(nodata_f64);
    let mut re_slabs: Vec<S::Slab> = (0..bands_in_tile).map(|_| S::new_slab(pixels)).collect();
    let mut im_slabs: Vec<S::Slab> = (0..bands_in_tile).map(|_| S::new_slab(pixels)).collect();
    let mut stats = vec![S::EMPTY_STAT; bands_in_tile];

    match predictor {
        crate::Predictor::FloatingPoint => {
            let Some(buf) = buf_mut else {
                return Err(CodecError::Unsupported(
                    "Predictor::FloatingPoint requires a mutable buffer".into(),
                ));
            };
            for y in 0..h {
                let row = &mut buf[y * row_bytes..(y + 1) * row_bytes];
                prefix_sum_scalar(row, comp_stride);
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
                        (*re_out, *im_out) = S::check(re_raw, im_raw, finite_nodata, &mut s);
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
                    let (mut acc_re, mut acc_im) = (S::Bits::default(), S::Bits::default());
                    for (x, (re_out, im_out)) in re_row.iter_mut().zip(im_row).enumerate() {
                        let idx_re = (row_off + x) * comp_stride + b * 2;
                        let d_re = S::bits_from_chunk(chunks[idx_re], byte_order);
                        let d_im = S::bits_from_chunk(chunks[idx_re + 1], byte_order);
                        let (re_bits, im_bits) = if horizontal {
                            acc_re = S::add_bits(acc_re, d_re);
                            acc_im = S::add_bits(acc_im, d_im);
                            (acc_re, acc_im)
                        } else {
                            (d_re, d_im)
                        };
                        (*re_out, *im_out) = S::check(
                            S::from_bits(re_bits),
                            S::from_bits(im_bits),
                            finite_nodata,
                            &mut s,
                        );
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
/// using component stride `2 * bands_in_tile`, deinterleaving `(re, im)` into paired planar slabs.
pub fn reconstruct_complex_float(
    raw: &[u8],
    raw_mut: Option<&mut [u8]>,
    tile: super::ReconstructTileSpec,
    is_f64: bool,
    predictor: crate::Predictor,
    nodata_f64: Option<f64>,
) -> Result<Vec<DecodedBand>, CodecError> {
    if is_f64 {
        reconstruct_complex_float_typed::<f64>(raw, raw_mut, tile, predictor, nodata_f64)
    } else {
        reconstruct_complex_float_typed::<f32>(raw, raw_mut, tile, predictor, nodata_f64)
    }
}

// ============================================================================
// Forward Predictor 3 Encoders (NEON / AVX2 + Scalar)
// ============================================================================

#[inline(always)]
fn diff_bytes_from(src: &[u8], dst: &mut [u8], stride: usize) {
    let len = src.len();
    debug_assert_eq!(len, dst.len());
    let head = stride.min(len);
    dst[..head].copy_from_slice(&src[..head]);
    let mut i = head;
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        while i + 16 <= len {
            // SAFETY: NEON is mandatory on `aarch64`; `i >= stride` and `i + 16 <= len == dst.len()`
            // guarantee 16 readable bytes at `src.as_ptr().add(i)` and `src.as_ptr().add(i - stride)`
            // and 16 writable bytes at `dst.as_mut_ptr().add(i)`.
            unsafe {
                let a = vld1q_u8(src.as_ptr().add(i));
                let b = vld1q_u8(src.as_ptr().add(i - stride));
                vst1q_u8(dst.as_mut_ptr().add(i), vsubq_u8(a, b));
            }
            i += 16;
        }
    }
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 availability verified above; `*i >= stride` and `src.len() == dst.len()`.
        unsafe { diff_bytes_from_avx2_tail(src, dst, stride, &mut i) };
    }
    while i < len {
        dst[i] = src[i].wrapping_sub(src[i - stride]);
        i += 1;
    }
}

/// AVX2 32-byte horizontal byte differencing loop `dst[i] = src[i] - src[i - stride]`.
///
/// # Safety
/// Caller must verify `is_x86_feature_detected!("avx2")`, ensure `src.len() == dst.len()`,
/// and ensure `*i >= stride`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn diff_bytes_from_avx2_tail(src: &[u8], dst: &mut [u8], stride: usize, i: &mut usize) {
    use std::arch::x86_64::*;
    let len = src.len();
    while *i + 32 <= len {
        // SAFETY: `*i + 32 <= len` guarantees 32 readable bytes at `src.as_ptr().add(*i)`.
        let a = unsafe { _mm256_loadu_si256(src.as_ptr().add(*i) as *const __m256i) };
        // SAFETY: `*i >= stride` and `*i + 32 <= len` guarantee 32 readable bytes at `src.as_ptr().add(*i - stride)`.
        let b = unsafe { _mm256_loadu_si256(src.as_ptr().add(*i - stride) as *const __m256i) };
        // SAFETY: `*i + 32 <= len == dst.len()` guarantees 32 writable bytes at `dst.as_mut_ptr().add(*i)`.
        unsafe {
            _mm256_storeu_si256(
                dst.as_mut_ptr().add(*i) as *mut __m256i,
                _mm256_sub_epi8(a, b),
            );
        }
        *i += 32;
    }
}

/// AVX2/SSSE3 4-plane MSB-first byte shuffle for little-endian `f32` rows.
///
/// # Safety
/// Caller must verify `is_x86_feature_detected!("avx2")` and ensure `src.len() >= samples_per_row * 4`
/// and `shuffled.len() >= samples_per_row * 4`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn shuffle_f32_row_avx2(src: &[u8], shuffled: &mut [u8], samples_per_row: usize) {
    use std::arch::x86_64::*;
    // 4-lane byte transpose per 16 samples using 4x4 SSE unpacks.
    let mut i = 0usize;
    let p0 = shuffled.as_mut_ptr();
    // SAFETY: Caller guarantees `shuffled.len() >= samples_per_row * 4`, so `p1`, `p2`, `p3` stay within `shuffled`.
    let p1 = unsafe { p0.add(samples_per_row) };
    // SAFETY: Caller guarantees `shuffled.len() >= samples_per_row * 4`.
    let p2 = unsafe { p0.add(2 * samples_per_row) };
    // SAFETY: Caller guarantees `shuffled.len() >= samples_per_row * 4`.
    let p3 = unsafe { p0.add(3 * samples_per_row) };
    let sptr = src.as_ptr();
    while i + 16 <= samples_per_row {
        // Load 16 f32s = 64 bytes as 4x 16-byte vectors (each holding 4 f32s).
        // SAFETY: `i + 16 <= samples_per_row` and `src.len() >= samples_per_row * 4` guarantee 64 readable bytes at `sptr.add(i * 4)`.
        let r0 = unsafe { _mm_loadu_si128(sptr.add(i * 4) as *const __m128i) };
        // SAFETY: `i * 4 + 32 <= samples_per_row * 4 <= src.len()`.
        let r1 = unsafe { _mm_loadu_si128(sptr.add(i * 4 + 16) as *const __m128i) };
        // SAFETY: `i * 4 + 48 <= samples_per_row * 4 <= src.len()`.
        let r2 = unsafe { _mm_loadu_si128(sptr.add(i * 4 + 32) as *const __m128i) };
        // SAFETY: `i * 4 + 64 <= samples_per_row * 4 <= src.len()`.
        let r3 = unsafe { _mm_loadu_si128(sptr.add(i * 4 + 48) as *const __m128i) };

        let t0 = _mm_unpacklo_epi8(r0, r1); // s0b0,s4b0, s0b1,s4b1, ...
        let t1 = _mm_unpackhi_epi8(r0, r1);
        let t2 = _mm_unpacklo_epi8(r2, r3);
        let t3 = _mm_unpackhi_epi8(r2, r3);

        let shuf = _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
        let _ = (t0, t1, t2, t3);
        let a0 = _mm_shuffle_epi8(r0, shuf);
        let a1 = _mm_shuffle_epi8(r1, shuf);
        let a2 = _mm_shuffle_epi8(r2, shuf);
        let a3 = _mm_shuffle_epi8(r3, shuf);

        let lo01 = _mm_unpacklo_epi32(a0, a1); // [b0:0..7, b1:0..7]
        let lo23 = _mm_unpacklo_epi32(a2, a3); // [b0:8..15, b1:8..15]
        let hi01 = _mm_unpackhi_epi32(a0, a1); // [b2:0..7, b3:0..7]
        let hi23 = _mm_unpackhi_epi32(a2, a3); // [b2:8..15, b3:8..15]

        let lsb = _mm_unpacklo_epi64(lo01, lo23); // b0 (LSB)
        let b1 = _mm_unpackhi_epi64(lo01, lo23);
        let b2 = _mm_unpacklo_epi64(hi01, hi23);
        let msb = _mm_unpackhi_epi64(hi01, hi23); // b3 (MSB)

        // SAFETY: `i + 16 <= samples_per_row` guarantees 16 writable bytes at `p{0..3}.add(i)`.
        unsafe {
            _mm_storeu_si128(p0.add(i) as *mut __m128i, msb);
            _mm_storeu_si128(p1.add(i) as *mut __m128i, b2);
            _mm_storeu_si128(p2.add(i) as *mut __m128i, b1);
            _mm_storeu_si128(p3.add(i) as *mut __m128i, lsb);
        }
        i += 16;
    }
    while i < samples_per_row {
        shuffled[i] = src[i * 4 + 3];
        shuffled[samples_per_row + i] = src[i * 4 + 2];
        shuffled[2 * samples_per_row + i] = src[i * 4 + 1];
        shuffled[3 * samples_per_row + i] = src[i * 4];
        i += 1;
    }
}

fn encode_predictor3_le_impl<const B: usize>(
    buf: &mut [u8],
    tile_w: u32,
    tile_h: u32,
    bands_in_tile: usize,
) -> Result<(), CodecError> {
    if bands_in_tile < 1 {
        return Err(CodecError::Unsupported(
            "encode_predictor3: bands_in_tile must be >= 1".into(),
        ));
    }
    let (_, samples_per_row, row_bytes) =
        validate_tile_buf(buf.len(), tile_w, tile_h, bands_in_tile, B)?;
    if row_bytes == 0 || tile_h == 0 {
        return Ok(());
    }

    let mut stack_buf = [0u8; 16384];
    let mut heap_buf = if row_bytes > stack_buf.len() {
        vec![0u8; row_bytes]
    } else {
        Vec::new()
    };
    let shuffled = if row_bytes > stack_buf.len() {
        &mut heap_buf[..row_bytes]
    } else {
        &mut stack_buf[..row_bytes]
    };

    #[cfg(target_arch = "x86_64")]
    let has_avx2 = std::is_x86_feature_detected!("avx2");

    for y in 0..tile_h as usize {
        let row = &mut buf[y * row_bytes..(y + 1) * row_bytes];
        if B == 4 {
            #[cfg(target_arch = "aarch64")]
            {
                use std::arch::aarch64::*;
                let mut i = 0usize;
                let sp = row.as_ptr();
                let dp = shuffled.as_mut_ptr();
                while i + 16 <= samples_per_row {
                    // SAFETY: NEON is mandatory on `aarch64`; `row.len() == shuffled.len() == samples_per_row * 4`
                    // and `i + 16 <= samples_per_row` guarantee 64 readable bytes at `sp.add(i * 4)`
                    // and 16 writable bytes in each of the 4 byte planes of `shuffled`.
                    unsafe {
                        let v = vld4q_u8(sp.add(i * 4));
                        vst1q_u8(dp.add(i), v.3);
                        vst1q_u8(dp.add(samples_per_row + i), v.2);
                        vst1q_u8(dp.add(2 * samples_per_row + i), v.1);
                        vst1q_u8(dp.add(3 * samples_per_row + i), v.0);
                    }
                    i += 16;
                }
                while i < samples_per_row {
                    shuffled[i] = row[i * 4 + 3];
                    shuffled[samples_per_row + i] = row[i * 4 + 2];
                    shuffled[2 * samples_per_row + i] = row[i * 4 + 1];
                    shuffled[3 * samples_per_row + i] = row[i * 4];
                    i += 1;
                }
            }
            #[cfg(target_arch = "x86_64")]
            {
                if has_avx2 {
                    // SAFETY: AVX2 availability verified above; `row.len() == shuffled.len() == samples_per_row * 4`.
                    unsafe { shuffle_f32_row_avx2(row, shuffled, samples_per_row) };
                } else {
                    for i in 0..samples_per_row {
                        shuffled[i] = row[i * 4 + 3];
                        shuffled[samples_per_row + i] = row[i * 4 + 2];
                        shuffled[2 * samples_per_row + i] = row[i * 4 + 1];
                        shuffled[3 * samples_per_row + i] = row[i * 4];
                    }
                }
            }
            #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
            {
                for i in 0..samples_per_row {
                    shuffled[i] = row[i * 4 + 3];
                    shuffled[samples_per_row + i] = row[i * 4 + 2];
                    shuffled[2 * samples_per_row + i] = row[i * 4 + 1];
                    shuffled[3 * samples_per_row + i] = row[i * 4];
                }
            }
        } else {
            for i in 0..samples_per_row {
                for k in 0..B {
                    shuffled[k * samples_per_row + i] = row[i * B + (B - 1 - k)];
                }
            }
        }
        diff_bytes_from(shuffled, row, bands_in_tile);
    }
    Ok(())
}

/// Apply TIFF Technical Note 3 floating-point Predictor 3 (MSB-first 4-plane byte shuffle +
/// horizontal byte differencing with stride `bands_in_tile`) in-place on little-endian `f32` samples.
pub fn encode_predictor3_f32(
    buf: &mut [u8],
    tile_w: u32,
    tile_h: u32,
    bands_in_tile: usize,
) -> Result<(), CodecError> {
    encode_predictor3_le_impl::<4>(buf, tile_w, tile_h, bands_in_tile)
}

/// Apply TIFF Technical Note 3 floating-point Predictor 3 (MSB-first 8-plane byte shuffle +
/// horizontal byte differencing with stride `bands_in_tile`) in-place on little-endian `f64` samples.
pub fn encode_predictor3_f64(
    buf: &mut [u8],
    tile_w: u32,
    tile_h: u32,
    bands_in_tile: usize,
) -> Result<(), CodecError> {
    encode_predictor3_le_impl::<8>(buf, tile_w, tile_h, bands_in_tile)
}

/// Apply TIFF Technical Note 3 floating-point Predictor 3 (MSB-first 2-plane byte shuffle +
/// horizontal byte differencing with stride `bands_in_tile`) in-place on little-endian `f16` samples.
pub fn encode_predictor3_f16(
    buf: &mut [u8],
    tile_w: u32,
    tile_h: u32,
    bands_in_tile: usize,
) -> Result<(), CodecError> {
    encode_predictor3_le_impl::<2>(buf, tile_w, tile_h, bands_in_tile)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Predictor;
    use crate::predictor::ReconstructTileSpec;
    use crate::predictor::pred1::f32_to_f16_bits;
    use crate::slab::BlockStats;

    fn assert_stats_eq(got: BlockStats, exp: BlockStats, ctx: &str) {
        assert_eq!(got.all_nodata, exp.all_nodata, "all_nodata mismatch: {ctx}");
        assert_eq!(got.no_nodata, exp.no_nodata, "no_nodata mismatch: {ctx}");
        assert_eq!(got.min.to_bits(), exp.min.to_bits(), "min mismatch: {ctx}");
        assert_eq!(got.max.to_bits(), exp.max.to_bits(), "max mismatch: {ctx}");
    }

    fn scalar_unshuffle_stride1(
        planes: [&[u8]; 4],
        finite_nodata: Option<f32>,
    ) -> (Vec<f32>, BlockStats) {
        let [p0, p1, p2, p3] = planes;
        let n = p0.len();
        let mut dst = vec![0.0f32; n];
        let mut any_valid = false;
        let mut any_nodata = false;
        let mut min_val = f32::INFINITY;
        let mut max_val = f32::NEG_INFINITY;
        for i in 0..n {
            let raw = f32::from_le_bytes([p3[i], p2[i], p1[i], p0[i]]);
            let (v, is_nd) = check_val(raw, finite_nodata);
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
        }
        (dst, finalize_stats(any_valid, any_nodata, min_val, max_val))
    }

    fn scalar_unshuffle_stride3(
        planes: [&[u8]; 4],
        w: usize,
        finite_nodata: Option<f32>,
    ) -> ([Vec<f32>; 3], [BlockStats; 3]) {
        let [p0, p1, p2, p3] = planes;
        let mut dst = [vec![0.0f32; w], vec![0.0f32; w], vec![0.0f32; w]];
        let mut any_valid = [false; 3];
        let mut any_nodata = [false; 3];
        let mut min_val = [f32::INFINITY; 3];
        let mut max_val = [f32::NEG_INFINITY; 3];
        for x in 0..w {
            for b in 0..3 {
                let idx = x * 3 + b;
                let raw = f32::from_le_bytes([p3[idx], p2[idx], p1[idx], p0[idx]]);
                let (v, is_nd) = check_val(raw, finite_nodata);
                dst[b][x] = v;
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
        let stats = std::array::from_fn(|b| {
            finalize_stats(any_valid[b], any_nodata[b], min_val[b], max_val[b])
        });
        (dst, stats)
    }

    fn build_f32_planes(vals: &[f32]) -> [Vec<u8>; 4] {
        let n = vals.len();
        let mut p0 = Vec::with_capacity(n);
        let mut p1 = Vec::with_capacity(n);
        let mut p2 = Vec::with_capacity(n);
        let mut p3 = Vec::with_capacity(n);
        for &v in vals {
            let be = v.to_be_bytes();
            p0.push(be[0]);
            p1.push(be[1]);
            p2.push(be[2]);
            p3.push(be[3]);
        }
        [p0, p1, p2, p3]
    }

    #[test]
    fn diff_bytes_from_matches_scalar_across_strides_and_lengths() {
        for stride in [1usize, 2, 3, 4] {
            for len in [0usize, 1, 2, 3, 4, 15, 16, 17, 31, 32, 33, 65] {
                let src: Vec<u8> = (0..len)
                    .map(|i| ((i.wrapping_mul(59) ^ (i >> 2) ^ 0x7E) & 0xFF) as u8)
                    .collect();
                let mut got = vec![0u8; len];
                diff_bytes_from(&src, &mut got, stride);

                let mut exp = src.clone();
                for i in stride..len {
                    exp[i] = src[i].wrapping_sub(src[i - stride]);
                }
                assert_eq!(got, exp, "diff_bytes_from stride={stride} len={len}");
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn shuffle_f32_row_avx2_matches_scalar() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        for samples in [0usize, 1, 15, 16, 17, 31, 32, 33, 65] {
            let src: Vec<u8> = (0..samples * 4)
                .map(|i| ((i.wrapping_mul(37) ^ (i >> 1)) & 0xFF) as u8)
                .collect();
            let mut got = vec![0u8; samples * 4];
            // SAFETY: AVX2 availability verified above; both slices have length `samples * 4`.
            unsafe { shuffle_f32_row_avx2(&src, &mut got, samples) };

            let mut exp = vec![0u8; samples * 4];
            for i in 0..samples {
                exp[i] = src[i * 4 + 3];
                exp[samples + i] = src[i * 4 + 2];
                exp[2 * samples + i] = src[i * 4 + 1];
                exp[3 * samples + i] = src[i * 4];
            }
            assert_eq!(got, exp, "shuffle_f32_row_avx2 samples={samples}");
        }
    }

    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    #[test]
    fn simd_unshuffle_stride1_and_stride3_match_scalar_across_widths_and_nodata() {
        #[cfg(target_arch = "x86_64")]
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }

        // 1. Stride-1 unshuffle kernel
        for &w in &[0usize, 1, 3, 15, 16, 17, 31, 32, 33, 65] {
            let vals: Vec<f32> = (0..w)
                .map(|i| match i % 11 {
                    0 => -9999.0,
                    2 => f32::NAN,
                    4 => f32::INFINITY,
                    6 => f32::NEG_INFINITY,
                    8 => -0.0,
                    10 => f32::from_bits(1),
                    _ => (i as f32) * 1.25 - 40.5,
                })
                .collect();
            let [p0, p1, p2, p3] = build_f32_planes(&vals);

            for nd in [None, Some(-9999.0f32), Some(0.0f32)] {
                let (exp_dst, exp_stats) = scalar_unshuffle_stride1([&p0, &p1, &p2, &p3], nd);
                let mut got_dst = vec![0.0f32; w];
                let mut av = false;
                let mut an = false;
                let mut mn = f32::INFINITY;
                let mut mx = f32::NEG_INFINITY;
                // SAFETY: Target SIMD verified above; planes and `got_dst` have length `w`.
                unsafe {
                    unshuffle_row_stride1_simd(
                        [&p0, &p1, &p2, &p3],
                        &mut got_dst,
                        nd,
                        BandF32Stats {
                            any_valid: &mut av,
                            any_nodata: &mut an,
                            min_val: &mut mn,
                            max_val: &mut mx,
                        },
                    );
                }
                for i in 0..w {
                    if exp_dst[i].is_nan() {
                        assert!(got_dst[i].is_nan(), "stride1 SIMD NaN w={w} nd={nd:?} i={i}");
                    } else {
                        assert_eq!(
                            got_dst[i].to_bits(),
                            exp_dst[i].to_bits(),
                            "stride1 SIMD bits w={w} nd={nd:?} i={i}"
                        );
                    }
                }
                assert_stats_eq(
                    finalize_stats(av, an, mn, mx),
                    exp_stats,
                    &format!("stride1 SIMD w={w} nd={nd:?}"),
                );
            }
        }

        // 2. Stride-3 unshuffle kernel with band 0 all-nodata, band 1 mixed, band 2 all-valid
        for &w in &[0usize, 1, 7, 15, 16, 17, 31, 32, 33, 65] {
            let mut vals = vec![0.0f32; w * 3];
            for x in 0..w {
                vals[x * 3] = -9999.0;
                vals[x * 3 + 1] = match x % 5 {
                    0 => -9999.0,
                    2 => f32::NAN,
                    _ => (x as f32) * 0.5 - 10.0,
                };
                vals[x * 3 + 2] = (x as f32) * 2.0 + 1.0;
            }
            let [p0, p1, p2, p3] = build_f32_planes(&vals);

            for nd in [None, Some(-9999.0f32)] {
                let (exp_dst, exp_stats) = scalar_unshuffle_stride3([&p0, &p1, &p2, &p3], w, nd);
                let mut d0 = vec![0.0f32; w];
                let mut d1 = vec![0.0f32; w];
                let mut d2 = vec![0.0f32; w];
                let mut av = [false; 3];
                let mut an = [false; 3];
                let mut mn = [f32::INFINITY; 3];
                let mut mx = [f32::NEG_INFINITY; 3];
                let mut stats = Rgb3F32Stats {
                    any_valid: &mut av,
                    any_nodata: &mut an,
                    min_val: &mut mn,
                    max_val: &mut mx,
                };
                // SAFETY: Target SIMD verified above; planes have `w * 3` bytes and dsts have `w` elements.
                unsafe {
                    unshuffle_row_stride3_simd(
                        [&p0, &p1, &p2, &p3],
                        [&mut d0, &mut d1, &mut d2],
                        nd,
                        &mut stats,
                    );
                }
                let got_dsts = [&d0, &d1, &d2];
                for b in 0..3 {
                    for x in 0..w {
                        if exp_dst[b][x].is_nan() {
                            assert!(got_dsts[b][x].is_nan(), "stride3 SIMD NaN w={w} b={b} x={x}");
                        } else {
                            assert_eq!(
                                got_dsts[b][x].to_bits(),
                                exp_dst[b][x].to_bits(),
                                "stride3 SIMD bits w={w} b={b} x={x}"
                            );
                        }
                    }
                    assert_stats_eq(
                        finalize_stats(av[b], an[b], mn[b], mx[b]),
                        exp_stats[b],
                        &format!("stride3 SIMD w={w} nd={nd:?} b={b}"),
                    );
                }
            }
        }
    }

    #[test]
    fn encode_and_reconstruct_predictor3_f32_heap_row_specials_and_all_nodata() {
        // Wide row (> 16384 bytes) exercises heap scratch buffer in `encode_predictor3_le_impl`.
        let w = 4100u32;
        let h = 2u32;
        let pixels = (w * h) as usize;
        let vals: Vec<f32> = (0..pixels)
            .map(|i| match i {
                0 => 0.0,
                1 => -0.0,
                2 => f32::from_bits(1),
                3 => f32::MIN_POSITIVE,
                4 => f32::MAX,
                5 => f32::MIN,
                6 => f32::INFINITY,
                7 => f32::NEG_INFINITY,
                8 => f32::NAN,
                9 => -9999.0,
                _ => ((i % 251) as f32) * 0.125 - 15.5,
            })
            .collect();
        let mut buf: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        encode_predictor3_f32(&mut buf, w, h, 1).unwrap();
        let bands = reconstruct_predictor3(&mut buf, w, h, 1, Some(-9999.0)).unwrap();
        assert_eq!(bands.len(), 1);
        for (i, &exp) in vals.iter().enumerate() {
            let got = bands[0].data.get_f32(i);
            if exp.is_nan() || exp == -9999.0 {
                assert!(got.is_nan(), "wide row NaN/nodata at {i}");
            } else {
                assert_eq!(got.to_bits(), exp.to_bits(), "wide row bits at {i}");
            }
        }
        assert!(!bands[0].stats.all_nodata);
        assert!(!bands[0].stats.no_nodata);
        assert_eq!(bands[0].stats.min, f32::NEG_INFINITY);
        assert_eq!(bands[0].stats.max, f32::INFINITY);

        // All-nodata tile -> BlockStats::ALL_NODATA
        let mut all_nd: Vec<u8> = vec![-9999.0f32; 34]
            .into_iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        encode_predictor3_f32(&mut all_nd, 17, 2, 1).unwrap();
        let b_nd = reconstruct_predictor3(&mut all_nd, 17, 2, 1, Some(-9999.0)).unwrap();
        assert_stats_eq(b_nd[0].stats, BlockStats::ALL_NODATA, "pred3 f32 all_nodata");
    }

    #[test]
    fn reconstruct_f64_all_predictors_le_be_clamped_stats_and_all_nodata() {
        let w = 3u32;
        let h = 2u32;
        let pixels = (w * h) as usize;
        // Band 0: extreme f64 values (> f32::MAX) + -0.0 + nodata; Band 1: all nodata
        let b0 = [1e300f64, -1e300, -0.0, -9999.0, f64::NAN, 42.125];
        let b1 = [-9999.0f64; 6];
        let mut interleaved = Vec::with_capacity(pixels * 2);
        for p in 0..pixels {
            interleaved.push(b0[p]);
            interleaved.push(b1[p]);
        }

        // 1. Predictor::FloatingPoint roundtrip
        let mut raw_p3: Vec<u8> = interleaved.iter().flat_map(|v| v.to_le_bytes()).collect();
        encode_predictor3_f64(&mut raw_p3, w, h, 2).unwrap();
        let dec_p3 = reconstruct_f64(
            &mut raw_p3,
            w,
            h,
            2,
            ByteOrder::Little,
            Predictor::FloatingPoint,
            Some(-9999.0),
        )
        .unwrap();
        assert_eq!(dec_p3[0].data.get_f64(0), 1e300);
        assert_eq!(dec_p3[0].data.get_f64(1), -1e300);
        assert_eq!(dec_p3[0].data.get_f64(2).to_bits(), (-0.0f64).to_bits());
        assert!(dec_p3[0].data.get_f64(3).is_nan());
        assert!(dec_p3[0].data.get_f64(4).is_nan());
        assert_eq!(dec_p3[0].data.get_f64(5), 42.125);
        assert_eq!(dec_p3[0].stats.min, f32::MIN);
        assert_eq!(dec_p3[0].stats.max, f32::MAX);
        assert!(!dec_p3[0].stats.no_nodata);
        assert_stats_eq(dec_p3[1].stats, BlockStats::ALL_NODATA, "f64 p3 band 1 all_nodata");

        // 2. Predictor::None and Predictor::HorizontalInt across LE & BE
        for bo in [ByteOrder::Little, ByteOrder::Big] {
            let mut raw_p1: Vec<u8> = interleaved
                .iter()
                .flat_map(|v| match bo {
                    ByteOrder::Little => v.to_le_bytes(),
                    ByteOrder::Big => v.to_be_bytes(),
                })
                .collect();
            let dec_p1 = reconstruct_f64(&mut raw_p1, w, h, 2, bo, Predictor::None, Some(-9999.0)).unwrap();
            assert_eq!(dec_p1[0].data.get_f64(0), 1e300);
            assert_eq!(dec_p1[0].data.get_f64(5), 42.125);
            assert_stats_eq(dec_p1[1].stats, BlockStats::ALL_NODATA, "f64 p1 band 1 all_nodata");

            let mut raw_p2 = Vec::with_capacity(interleaved.len() * 8);
            for y in 0..h as usize {
                let mut prev = [0u64; 2];
                for x in 0..w as usize {
                    for b in 0..2 {
                        let bits = interleaved[(y * w as usize + x) * 2 + b].to_bits();
                        let delta = bits.wrapping_sub(prev[b]);
                        prev[b] = bits;
                        match bo {
                            ByteOrder::Little => raw_p2.extend_from_slice(&delta.to_le_bytes()),
                            ByteOrder::Big => raw_p2.extend_from_slice(&delta.to_be_bytes()),
                        }
                    }
                }
            }
            let dec_p2 = reconstruct_f64(
                &mut raw_p2,
                w,
                h,
                2,
                bo,
                Predictor::HorizontalInt,
                Some(-9999.0),
            )
            .unwrap();
            assert_eq!(dec_p2[0].data.get_f64(0), 1e300);
            assert_eq!(dec_p2[0].data.get_f64(2).to_bits(), (-0.0f64).to_bits());
            assert!(dec_p2[0].data.get_f64(3).is_nan());
            assert_stats_eq(dec_p2[1].stats, BlockStats::ALL_NODATA, "f64 p2 band 1 all_nodata");
        }
    }

    #[test]
    fn reconstruct_f16_all_predictors_quantized_nodata_and_specials() {
        // -9999.0 quantizes to -10000.0 in f16 (0xE4E2)
        let nd_bits = f32_to_f16_bits(-9999.0);
        assert_eq!(f16_to_f32(nd_bits), -10000.0);

        let bits: [u16; 6] = [
            0x3C00,  // 1.0
            0x0001,  // smallest subnormal (2^-24)
            0x8000,  // -0.0
            nd_bits, // -10000.0 (matches nodata = -9999.0)
            0x7C00,  // +Inf
            0x7E00,  // NaN
        ];

        // Predictor::FloatingPoint roundtrip
        let mut raw_p3: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
        encode_predictor3_f16(&mut raw_p3, 3, 2, 1).unwrap();
        let dec_p3 = reconstruct_f16(
            &mut raw_p3,
            3,
            2,
            1,
            ByteOrder::Little,
            Predictor::FloatingPoint,
            Some(-9999.0),
        )
        .unwrap();
        assert_eq!(dec_p3[0].data.get_f32(0), 1.0);
        assert_eq!(dec_p3[0].data.get_f32(1), 2.0f32.powi(-24));
        assert_eq!(dec_p3[0].data.get_f32(2).to_bits(), (-0.0f32).to_bits());
        assert!(dec_p3[0].data.get_f32(3).is_nan());
        assert_eq!(dec_p3[0].data.get_f32(4), f32::INFINITY);
        assert!(dec_p3[0].data.get_f32(5).is_nan());
        assert!(!dec_p3[0].stats.all_nodata);
        assert!(!dec_p3[0].stats.no_nodata);
        assert_eq!(dec_p3[0].stats.min, -0.0);
        assert_eq!(dec_p3[0].stats.max, f32::INFINITY);

        // Predictor::HorizontalInt (LE & BE) and Predictor::None (BE)
        for bo in [ByteOrder::Little, ByteOrder::Big] {
            let mut raw_p2 = Vec::with_capacity(bits.len() * 2);
            for y in 0..2 {
                let mut prev = 0u16;
                for x in 0..3 {
                    let v = bits[y * 3 + x];
                    let d = v.wrapping_sub(prev);
                    prev = v;
                    match bo {
                        ByteOrder::Little => raw_p2.extend_from_slice(&d.to_le_bytes()),
                        ByteOrder::Big => raw_p2.extend_from_slice(&d.to_be_bytes()),
                    }
                }
            }
            let dec_p2 = reconstruct_f16(
                &mut raw_p2,
                3,
                2,
                1,
                bo,
                Predictor::HorizontalInt,
                Some(-9999.0),
            )
            .unwrap();
            assert_eq!(dec_p2[0].data.get_f32(0), 1.0);
            assert!(dec_p2[0].data.get_f32(3).is_nan());
            assert_eq!(dec_p2[0].data.get_f32(4), f32::INFINITY);
        }
    }

    #[test]
    fn reconstruct_complex_float_cfloat32_and_cfloat64_all_predictors_nodata_and_stats() {
        // 2x2 tile, 1 band:
        // p0: (3.0, 4.0) -> amp 5.0
        // p1: (-999.0, 0.0) -> nodata
        // p2: (-999.0, 2.0) -> valid (im != 0 && im != nd)
        // p3: (f32::INFINITY, 1.0) -> nodata (non-finite)
        let cf32_pairs: [(f32, f32); 4] = [
            (3.0, 4.0),
            (-999.0, 0.0),
            (-999.0, 2.0),
            (f32::INFINITY, 1.0),
        ];

        for bo in [ByteOrder::Little, ByteOrder::Big] {
            // Predictor::None
            let raw_none: Vec<u8> = cf32_pairs
                .iter()
                .flat_map(|&(r, i)| match bo {
                    ByteOrder::Little => [r.to_le_bytes(), i.to_le_bytes()].concat(),
                    ByteOrder::Big => [r.to_be_bytes(), i.to_be_bytes()].concat(),
                })
                .collect();
            let spec = ReconstructTileSpec {
                tile_w: 2,
                tile_h: 2,
                bands_in_tile: 1,
                byte_order: bo,
            };
            let b_none = reconstruct_complex_float(
                &raw_none,
                None,
                spec,
                false,
                Predictor::None,
                Some(-999.0),
            )
            .unwrap();
            assert_eq!(b_none[0].data.get_complex_f32(0), (3.0, 4.0));
            assert!(b_none[0].data.get_complex_f32(1).0.is_nan());
            assert_eq!(b_none[0].data.get_complex_f32(2), (-999.0, 2.0));
            assert!(b_none[0].data.get_complex_f32(3).0.is_nan());
            assert!(!b_none[0].stats.all_nodata);
            assert!(!b_none[0].stats.no_nodata);
            assert_eq!(b_none[0].stats.min, 5.0);
            assert!((b_none[0].stats.max - (-999.0f32).hypot(2.0)).abs() < 1e-4);

            // Predictor::HorizontalInt
            let mut raw_p2 = Vec::new();
            for y in 0..2 {
                let mut prev = (0u32, 0u32);
                for x in 0..2 {
                    let (r, i) = cf32_pairs[y * 2 + x];
                    let dr = r.to_bits().wrapping_sub(prev.0);
                    let di = i.to_bits().wrapping_sub(prev.1);
                    prev = (r.to_bits(), i.to_bits());
                    match bo {
                        ByteOrder::Little => {
                            raw_p2.extend_from_slice(&dr.to_le_bytes());
                            raw_p2.extend_from_slice(&di.to_le_bytes());
                        }
                        ByteOrder::Big => {
                            raw_p2.extend_from_slice(&dr.to_be_bytes());
                            raw_p2.extend_from_slice(&di.to_be_bytes());
                        }
                    }
                }
            }
            let b_p2 = reconstruct_complex_float(
                &raw_p2,
                None,
                spec,
                false,
                Predictor::HorizontalInt,
                Some(-999.0),
            )
            .unwrap();
            assert_eq!(b_p2[0].data.get_complex_f32(0), (3.0, 4.0));
            assert!(b_p2[0].data.get_complex_f32(1).0.is_nan());
            assert_eq!(b_p2[0].data.get_complex_f32(2), (-999.0, 2.0));
            assert!(b_p2[0].data.get_complex_f32(3).0.is_nan());
        }

        // CFloat64: Predictor::None, Predictor::HorizontalInt (LE & BE), and Predictor::FloatingPoint
        let cf64_pairs: [(f64, f64); 4] = [
            (6.0, 8.0),           // amp 10.0
            (-999.0, -999.0),     // nodata
            (0.0, f64::NAN),      // nodata
            (-12.0, 5.0),         // amp 13.0
        ];
        for bo in [ByteOrder::Little, ByteOrder::Big] {
            let spec = ReconstructTileSpec {
                tile_w: 2,
                tile_h: 2,
                bands_in_tile: 1,
                byte_order: bo,
            };
            let raw_none: Vec<u8> = cf64_pairs
                .iter()
                .flat_map(|&(r, i)| match bo {
                    ByteOrder::Little => [r.to_le_bytes(), i.to_le_bytes()].concat(),
                    ByteOrder::Big => [r.to_be_bytes(), i.to_be_bytes()].concat(),
                })
                .collect();
            let b_none = reconstruct_complex_float(
                &raw_none,
                None,
                spec,
                true,
                Predictor::None,
                Some(-999.0),
            )
            .unwrap();
            assert_eq!(b_none[0].data.get_complex_f64(0), (6.0, 8.0));
            assert!(b_none[0].data.get_complex_f64(1).0.is_nan());
            assert!(b_none[0].data.get_complex_f64(2).0.is_nan());
            assert_eq!(b_none[0].data.get_complex_f64(3), (-12.0, 5.0));
            assert_eq!(b_none[0].stats.min, 10.0);
            assert_eq!(b_none[0].stats.max, 13.0);

            let mut raw_p2 = Vec::new();
            for y in 0..2 {
                let mut prev = (0u64, 0u64);
                for x in 0..2 {
                    let (r, i) = cf64_pairs[y * 2 + x];
                    let dr = r.to_bits().wrapping_sub(prev.0);
                    let di = i.to_bits().wrapping_sub(prev.1);
                    prev = (r.to_bits(), i.to_bits());
                    match bo {
                        ByteOrder::Little => {
                            raw_p2.extend_from_slice(&dr.to_le_bytes());
                            raw_p2.extend_from_slice(&di.to_le_bytes());
                        }
                        ByteOrder::Big => {
                            raw_p2.extend_from_slice(&dr.to_be_bytes());
                            raw_p2.extend_from_slice(&di.to_be_bytes());
                        }
                    }
                }
            }
            let b_p2 = reconstruct_complex_float(
                &raw_p2,
                None,
                spec,
                true,
                Predictor::HorizontalInt,
                Some(-999.0),
            )
            .unwrap();
            assert_eq!(b_p2[0].data.get_complex_f64(0), (6.0, 8.0));
            assert_eq!(b_p2[0].data.get_complex_f64(3), (-12.0, 5.0));
        }

        // CFloat32 Predictor::FloatingPoint roundtrip via encode_predictor3_f32 (stride = 2 * bands)
        let mut cf32_p3: Vec<u8> = cf32_pairs
            .iter()
            .flat_map(|&(r, i)| [r.to_le_bytes(), i.to_le_bytes()].concat())
            .collect();
        encode_predictor3_f32(&mut cf32_p3, 2, 2, 2).unwrap();
        let b_cf32_p3 = reconstruct_complex_float(
            &[],
            Some(&mut cf32_p3),
            ReconstructTileSpec {
                tile_w: 2,
                tile_h: 2,
                bands_in_tile: 1,
                byte_order: ByteOrder::Little,
            },
            false,
            Predictor::FloatingPoint,
            Some(-999.0),
        )
        .unwrap();
        assert_eq!(b_cf32_p3[0].data.get_complex_f32(0), (3.0, 4.0));
        assert!(b_cf32_p3[0].data.get_complex_f32(1).0.is_nan());
        assert_eq!(b_cf32_p3[0].data.get_complex_f32(2), (-999.0, 2.0));
        assert!(b_cf32_p3[0].data.get_complex_f32(3).0.is_nan());
    }

    #[test]
    fn encode_and_reconstruct_predictor3_zero_dims_and_error_paths() {
        let mut empty: [u8; 0] = [];
        encode_predictor3_f32(&mut empty, 0, 4, 1).unwrap();
        encode_predictor3_f32(&mut empty, 4, 0, 3).unwrap();
        encode_predictor3_f64(&mut empty, 0, 2, 1).unwrap();
        encode_predictor3_f16(&mut empty, 2, 0, 1).unwrap();

        let mut short = [0u8; 7];
        assert!(matches!(
            encode_predictor3_f32(&mut short, 2, 2, 0),
            Err(CodecError::Unsupported(_))
        ));
        assert!(matches!(
            encode_predictor3_f64(&mut short, 2, 2, 0),
            Err(CodecError::Unsupported(_))
        ));
        assert!(matches!(
            encode_predictor3_f16(&mut short, 2, 2, 0),
            Err(CodecError::Unsupported(_))
        ));
        assert!(matches!(
            encode_predictor3_f32(&mut short, 2, 2, 1),
            Err(CodecError::SizeMismatch { expected: 16, got: 7 })
        ));
        assert!(matches!(
            encode_predictor3_f64(&mut short, 2, 2, 1),
            Err(CodecError::SizeMismatch { expected: 32, got: 7 })
        ));
        assert!(matches!(
            encode_predictor3_f16(&mut short, 2, 2, 1),
            Err(CodecError::SizeMismatch { expected: 8, got: 7 })
        ));

        assert!(matches!(
            reconstruct_predictor3(&mut short, 2, 2, 1, None),
            Err(CodecError::SizeMismatch { expected: 16, got: 7 })
        ));
        assert!(matches!(
            reconstruct_f16(&mut short, 2, 2, 1, ByteOrder::Little, Predictor::FloatingPoint, None),
            Err(CodecError::SizeMismatch { expected: 8, got: 7 })
        ));
        assert!(matches!(
            reconstruct_f64(&mut short, 2, 2, 1, ByteOrder::Little, Predictor::FloatingPoint, None),
            Err(CodecError::SizeMismatch { expected: 32, got: 7 })
        ));

        let spec = ReconstructTileSpec {
            tile_w: 2,
            tile_h: 2,
            bands_in_tile: 1,
            byte_order: ByteOrder::Little,
        };
        for is_f64 in [false, true] {
            assert!(matches!(
                reconstruct_complex_float(&short, None, spec, is_f64, Predictor::FloatingPoint, None),
                Err(CodecError::Unsupported(_))
            ));
            let exp = if is_f64 { 64 } else { 32 };
            assert!(matches!(
                reconstruct_complex_float(&[], Some(&mut short), spec, is_f64, Predictor::FloatingPoint, None),
                Err(CodecError::SizeMismatch { expected, got: 7 }) if expected == exp
            ));
            assert!(matches!(
                reconstruct_complex_float(&short, None, spec, is_f64, Predictor::HorizontalInt, None),
                Err(CodecError::SizeMismatch { expected, got: 7 }) if expected == exp
            ));
        }
    }
}
