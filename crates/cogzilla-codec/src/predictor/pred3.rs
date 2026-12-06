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
            prefix_sum_scalar(row, bands_in_tile);
            let row = &*row;
            // Band-outer per row: stats stay in registers; per-band sample order is unchanged.
            for (b, (slab, stat)) in slabs.iter_mut().zip(stats.iter_mut()).enumerate() {
                let dst = &mut slab[y * w..(y + 1) * w];
                let mut s = *stat;
                for (x, out) in dst.iter_mut().enumerate() {
                    let (v, is_nd) = check(from_planes(row, samples_per_row, x * bands_in_tile + b));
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
            return reconstruct_f16_uncompressed(raw, tile_w, tile_h, bands_in_tile, byte_order, nodata);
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
            return reconstruct_f64_uncompressed(raw, tile_w, tile_h, bands_in_tile, byte_order, nodata);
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
    fn check(re: Self, im: Self, nodata: Option<Self>, stat: &mut BandStatAcc<Self>) -> (Self, Self);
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

        let shuf = _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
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
    shuffle_f32_row_scalar(src, shuffled, samples_per_row, i);
}

#[inline(always)]
fn shuffle_f32_row_scalar(src: &[u8], shuffled: &mut [u8], samples_per_row: usize, start: usize) {
    for i in start..samples_per_row {
        shuffled[i] = src[i * 4 + 3];
        shuffled[samples_per_row + i] = src[i * 4 + 2];
        shuffled[2 * samples_per_row + i] = src[i * 4 + 1];
        shuffled[3 * samples_per_row + i] = src[i * 4];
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
                shuffle_f32_row_scalar(row, shuffled, samples_per_row, i);
            }
            #[cfg(target_arch = "x86_64")]
            if has_avx2 {
                // SAFETY: AVX2 availability verified above; `row.len() == shuffled.len() == samples_per_row * 4`.
                unsafe { shuffle_f32_row_avx2(row, shuffled, samples_per_row) };
            } else {
                shuffle_f32_row_scalar(row, shuffled, samples_per_row, 0);
            }
            #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
            shuffle_f32_row_scalar(row, shuffled, samples_per_row, 0);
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
mod tests;
