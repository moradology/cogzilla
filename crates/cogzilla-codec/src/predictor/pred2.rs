//! Predictor 2 (horizontal differencing) decoders, integer reconstructors, and forward encoders.

use crate::ByteOrder;

use super::{
    BandStatAcc, check_complex_f32, check_complex_f64, check_val, check_val_f64, finalize_stats,
    validate_tile_buf,
};
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
use super::prefix_sum_stride1_simd;
use crate::CodecError;
use crate::slab::{AlignedF32Slab, BandData, DecodedBand};

#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
use crate::slab::BlockStats;

// ============================================================================
// ARM64 NEON Kernels (Apple Silicon / AWS Graviton)
// ============================================================================

/// Single-pass NEON 3-band chunky `uint8` horizontal differencing (optional) + min/max/nodata stats.
/// Uses `vld3q_u8`/`vst3q_u8` to eliminate both the scalar prefix-sum and the second pass over RAM.
///
/// # Safety
/// Must be called on an `aarch64` target (NEON is mandatory). Caller must ensure
/// `slice.len() >= w * h * 3`.
#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[derive(Debug)]
struct Rgb3U8Stats<'a> {
    any_valid: &'a mut [bool; 3],
    any_nodata: &'a mut [bool; 3],
    min_u8: &'a mut [u8; 3],
    max_u8: &'a mut [u8; 3],
}

/// Portable SIMD `u32` horizontal prefix-sum -> `f32` + nodata/stats (Predictor 2)
/// across NEON (4-wide), AVX2 (8-wide), and WASM `simd128` (4-wide).
///
/// # Safety
/// On `x86_64`, caller must verify `is_x86_feature_detected!("avx2")`. Caller must ensure
/// `raw.len() >= (tile_w as usize) * (tile_h as usize) * 4` and
/// `dst.len() >= (tile_w as usize) * (tile_h as usize)`.
#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
#[cfg_attr(not(target_arch = "x86_64"), inline(always))]
unsafe fn reconstruct_predictor2_le_simd(
    raw: &[u8],
    tile_w: u32,
    tile_h: u32,
    dst: &mut [f32],
    finite_nodata: Option<f32>,
) -> BlockStats {
    use super::simd_ops::decode;
    let w = tile_w as usize;
    let h = tile_h as usize;
    let row_bytes = w * 4;

    // SAFETY: Caller guarantees target SIMD availability.
    let mut st = unsafe { decode::f32_stats_init(finite_nodata) };
    let mut any_valid = false;
    let mut any_nodata = false;
    let mut min_val = f32::INFINITY;
    let mut max_val = f32::NEG_INFINITY;

    for y in 0..h {
        let row_src = &raw[y * row_bytes..(y + 1) * row_bytes];
        let row_dst = &mut dst[y * w..(y + 1) * w];
        // SAFETY: Caller guarantees target SIMD availability.
        let mut carry = unsafe { decode::p2_f32_carry_zero() };
        let mut i = 0usize;

        while i + decode::P2_F32_LANES <= w {
            // SAFETY: `i + P2_F32_LANES <= w` guarantees `P2_F32_LANES * 4` readable bytes at
            // `row_src.as_ptr().add(i * 4)` and `P2_F32_LANES` writable `f32`s at `row_dst.as_mut_ptr().add(i)`.
            unsafe {
                decode::p2_f32_step_chunk(
                    row_src.as_ptr().add(i * 4),
                    row_dst.as_mut_ptr().add(i),
                    &mut carry,
                    &mut st,
                );
            }
            i += decode::P2_F32_LANES;
        }

        if i < w {
            // SAFETY: Caller guarantees target SIMD availability; carry holds last reconstructed u32.
            let mut acc = unsafe { decode::p2_f32_carry_scalar(carry) };
            while i < w {
                let off = i * 4;
                let delta = u32::from_le_bytes([
                    row_src[off],
                    row_src[off + 1],
                    row_src[off + 2],
                    row_src[off + 3],
                ]);
                acc = acc.wrapping_add(delta);
                let (v, is_nd) = check_val(f32::from_bits(acc), finite_nodata);
                row_dst[i] = v;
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
        }
    }

    // SAFETY: Caller guarantees target SIMD availability.
    unsafe {
        decode::f32_stats_reduce(&st, &mut any_valid, &mut any_nodata, &mut min_val, &mut max_val);
    }
    finalize_stats(any_valid, any_nodata, min_val, max_val)
}

/// Portable SIMD 8-lane `u16` horizontal prefix-sum directly into compact `u16` + nodata/stats
/// across NEON, AVX2, and WASM `simd128`.
///
/// # Safety
/// On `x86_64`, caller must verify `is_x86_feature_detected!("avx2")`. Caller must ensure
/// `src_u16.len() >= dst_u16.len() * 2`.
#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
#[cfg_attr(not(target_arch = "x86_64"), inline(always))]
unsafe fn u16_pred2_row_simd(
    src_u16: &[u8],
    dst_u16: &mut [u16],
    nd_u16: Option<u16>,
    any_valid: &mut bool,
    any_nodata: &mut bool,
    min_val: &mut f32,
    max_val: &mut f32,
) {
    use super::simd_ops::decode;
    let w = dst_u16.len();
    // SAFETY: Caller guarantees target SIMD availability.
    let mut st = unsafe { decode::p2_u16_init(nd_u16) };
    // SAFETY: Caller guarantees target SIMD availability.
    let mut carry = unsafe { decode::p2_u16_carry_zero() };

    let mut i = 0usize;
    while i + 8 <= w {
        // SAFETY: `i + 8 <= w` and caller guarantees `src_u16.len() >= w * 2`, `dst_u16.len() == w`.
        unsafe {
            decode::p2_u16_step_8(
                src_u16.as_ptr().add(i * 2),
                dst_u16.as_mut_ptr().add(i),
                &mut carry,
                &mut st,
            );
        }
        i += 8;
    }

    // SAFETY: Caller guarantees target SIMD availability.
    unsafe { decode::p2_u16_reduce(&st, any_valid, any_nodata, min_val, max_val) };

    if i < w {
        let mut acc: u16 = if i > 0 { dst_u16[i - 1] } else { 0 };
        while i < w {
            let off = i * 2;
            acc = acc.wrapping_add(u16::from_le_bytes([src_u16[off], src_u16[off + 1]]));
            dst_u16[i] = acc;
            if nd_u16 == Some(acc) {
                *any_nodata = true;
            } else {
                *any_valid = true;
                let vf = acc as f32;
                if vf < *min_val {
                    *min_val = vf;
                }
                if vf > *max_val {
                    *max_val = vf;
                }
            }
            i += 1;
        }
    }
}

/// Portable SIMD single-pass 3-band chunky `uint8` horizontal differencing (optional) +
/// per-channel min/max/nodata stats across NEON (48B `vld3q_u8`/`vst3q_u8`), AVX2 (16B/12B),
/// and WASM `simd128` (16B/12B).
///
/// # Safety
/// On `x86_64`, caller must verify `is_x86_feature_detected!("avx2")`. Caller must ensure
/// `slice.len() >= w * h * 3`.
#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
#[cfg_attr(not(target_arch = "x86_64"), inline(always))]
unsafe fn reconstruct_u8_rgb3_simd(
    slice: &mut [u8],
    w: usize,
    h: usize,
    horizontal_diff: bool,
    nd_u8: Option<u8>,
    stats: &mut Rgb3U8Stats<'_>,
) {
    use super::simd_ops::decode;
    let Rgb3U8Stats {
        any_valid,
        any_nodata,
        min_u8,
        max_u8,
    } = stats;
    // SAFETY: Caller guarantees target SIMD availability.
    let mut st = unsafe { decode::rgb3_u8_init(nd_u8) };
    let mut simd_ran = false;

    for y in 0..h {
        let row = &mut slice[y * w * 3..(y + 1) * w * 3];
        let row_bytes = w * 3;
        let ptr = row.as_mut_ptr();
        // SAFETY: Caller guarantees target SIMD availability.
        let mut carry = unsafe { decode::carry3_zero() };
        let mut byte_i = 0usize;

        while byte_i + decode::STRIDE3_READ_BYTES <= row_bytes {
            simd_ran = true;
            // SAFETY: `byte_i + STRIDE3_READ_BYTES <= row_bytes` guarantees readable/writable chunk bytes.
            unsafe {
                decode::rgb3_u8_step_chunk(ptr.add(byte_i), horizontal_diff, &mut carry, &mut st);
            }
            byte_i += decode::STRIDE3_ADVANCE_BYTES;
        }

        if byte_i < row_bytes {
            let mut acc = if horizontal_diff && byte_i >= 3 {
                [row[byte_i - 3], row[byte_i - 2], row[byte_i - 1]]
            } else {
                [0u8; 3]
            };
            for px in row[byte_i..].chunks_exact_mut(3) {
                for b in 0..3 {
                    let v = if horizontal_diff {
                        acc[b] = acc[b].wrapping_add(px[b]);
                        px[b] = acc[b];
                        acc[b]
                    } else {
                        px[b]
                    };
                    if nd_u8 == Some(v) {
                        any_nodata[b] = true;
                    } else {
                        any_valid[b] = true;
                        if v < min_u8[b] {
                            min_u8[b] = v;
                        }
                        if v > max_u8[b] {
                            max_u8[b] = v;
                        }
                    }
                }
            }
        }
    }

    if simd_ran {
        // SAFETY: Caller guarantees target SIMD availability.
        unsafe { decode::rgb3_u8_reduce(&st, any_valid, any_nodata, min_u8, max_u8) };
    }
}

// ============================================================================
// Public Predictor 2 & Integer Reconstructors
// ============================================================================

/// Reconstruct Predictor 2 (Horizontal 32-bit integer differencing) into planar `DecodedBand`s.
pub fn reconstruct_predictor2(
    raw: &[u8],
    tile_w: u32,
    tile_h: u32,
    bands_in_tile: usize,
    byte_order: ByteOrder,
    nodata: Option<f32>,
) -> Result<Vec<DecodedBand>, CodecError> {
    let (pixels, _, _) = validate_tile_buf(raw.len(), tile_w, tile_h, bands_in_tile, 4)?;
    let finite_nodata = nodata.filter(|v| !v.is_nan());
    let w = tile_w as usize;
    let h = tile_h as usize;

    #[cfg(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    if bands_in_tile == 1 && byte_order == ByteOrder::Little {
        #[cfg(target_arch = "x86_64")]
        let use_simd = std::is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let use_simd = true;
        if use_simd {
            let mut slab = AlignedF32Slab::new_uninit(pixels);
            // SAFETY: Target SIMD (+AVX2 on x86_64) verified above; `validate_tile_buf` verified
            // `raw.len() >= pixels * 4` and `slab.len() == pixels`.
            let stats = unsafe {
                reconstruct_predictor2_le_simd(
                    raw,
                    tile_w,
                    tile_h,
                    slab.as_mut_slice(),
                    finite_nodata,
                )
            };
            return Ok(vec![DecodedBand {
                data: BandData::F32(slab),
                width: tile_w,
                height: tile_h,
                stats,
            }]);
        }
    }

    let mut slabs: Vec<AlignedF32Slab> = (0..bands_in_tile)
        .map(|_| AlignedF32Slab::new_uninit(pixels))
        .collect();
    let mut any_valid = vec![false; bands_in_tile];
    let mut any_nodata = vec![false; bands_in_tile];
    let mut min_val = vec![f32::INFINITY; bands_in_tile];
    let mut max_val = vec![f32::NEG_INFINITY; bands_in_tile];

    let mut acc = vec![0u32; bands_in_tile];

    for y in 0..h {
        acc.fill(0);
        let row_off = y * w;
        for x in 0..w {
            for b in 0..bands_in_tile {
                let off = ((row_off + x) * bands_in_tile + b) * 4;
                let bytes = [raw[off], raw[off + 1], raw[off + 2], raw[off + 3]];
                let delta = match byte_order {
                    ByteOrder::Little => u32::from_le_bytes(bytes),
                    ByteOrder::Big => u32::from_be_bytes(bytes),
                };
                acc[b] = acc[b].wrapping_add(delta);
                let v_raw = f32::from_bits(acc[b]);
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

/// Reconstruct `uint16` Predictor 1 (None) or Predictor 2 (16-bit horizontal diff, Landsat C2)
/// directly into compact `BandData::U16` (2 bytes/pixel, 2× less cache RAM) with `BlockStats`.
pub fn reconstruct_u16(
    raw: &[u8],
    tile_w: u32,
    tile_h: u32,
    bands_in_tile: usize,
    byte_order: ByteOrder,
    horizontal_diff: bool,
    nodata: Option<f32>,
) -> Result<Vec<DecodedBand>, CodecError> {
    let (pixels, _, row_bytes) = validate_tile_buf(raw.len(), tile_w, tile_h, bands_in_tile, 2)?;
    let finite_nodata = nodata.filter(|v| !v.is_nan());
    let nd_u16 = finite_nodata.and_then(|nd| {
        if nd >= 0.0 && nd <= (u16::MAX as f32) && (nd as u16) as f32 == nd {
            Some(nd as u16)
        } else {
            None
        }
    });
    let w = tile_w as usize;
    let h = tile_h as usize;

    // Fast path: single-band little-endian u16 + Predictor 2 (Landsat Collection 2 & Sentinel-2!)
    #[cfg(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    if bands_in_tile == 1 && byte_order == ByteOrder::Little && horizontal_diff {
        #[cfg(target_arch = "x86_64")]
        let use_simd = std::is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let use_simd = true;
        if use_simd {
            let mut data = vec![0u16; pixels].into_boxed_slice();
            let mut any_valid = false;
            let mut any_nodata = false;
            let mut min_val = f32::INFINITY;
            let mut max_val = f32::NEG_INFINITY;
            for y in 0..h {
                // SAFETY: Target SIMD (+AVX2 on x86_64) verified above; `row_bytes == w * 2`,
                // matching `dst_u16.len() == w`.
                unsafe {
                    u16_pred2_row_simd(
                        &raw[y * row_bytes..(y + 1) * row_bytes],
                        &mut data[y * w..(y + 1) * w],
                        nd_u16,
                        &mut any_valid,
                        &mut any_nodata,
                        &mut min_val,
                        &mut max_val,
                    );
                }
            }
            return Ok(vec![DecodedBand {
                data: BandData::U16 {
                    data,
                    nodata: nd_u16,
                },
                width: tile_w,
                height: tile_h,
                stats: finalize_stats(any_valid, any_nodata, min_val, max_val),
            }]);
        }
    }
    let _ = (w, h, row_bytes);

    // Fast path: 1-band Little-Endian Predictor 1 (`!horizontal_diff`) with integer min/max.
    if bands_in_tile == 1 && !horizontal_diff && matches!(byte_order, ByteOrder::Little) {
        let mut data = vec![0u16; pixels].into_boxed_slice();
        let mut any_valid = false;
        let mut any_nodata = false;
        let mut min_u = u16::MAX;
        let mut max_u = u16::MIN;
        if let Some(nd) = nd_u16 {
            for (dst, chunk) in data.iter_mut().zip(raw.chunks_exact(2)) {
                let v = u16::from_le_bytes([chunk[0], chunk[1]]);
                *dst = v;
                if v == nd {
                    any_nodata = true;
                } else {
                    any_valid = true;
                    if v < min_u {
                        min_u = v;
                    }
                    if v > max_u {
                        max_u = v;
                    }
                }
            }
        } else {
            for (dst, chunk) in data.iter_mut().zip(raw.chunks_exact(2)) {
                let v = u16::from_le_bytes([chunk[0], chunk[1]]);
                *dst = v;
                if v < min_u {
                    min_u = v;
                }
                if v > max_u {
                    max_u = v;
                }
            }
            any_valid = pixels > 0;
        }
        return Ok(vec![DecodedBand {
            data: BandData::U16 {
                data,
                nodata: nd_u16,
            },
            width: tile_w,
            height: tile_h,
            stats: finalize_stats(
                any_valid,
                any_nodata,
                if any_valid {
                    min_u as f32
                } else {
                    f32::INFINITY
                },
                if any_valid {
                    max_u as f32
                } else {
                    f32::NEG_INFINITY
                },
            ),
        }]);
    }

    // General path (Predictor 1, Big-Endian, or multi-band chunky u16) -> compact U16
    Ok(reconstruct_compact_uint(
        raw,
        tile_w,
        tile_h,
        bands_in_tile,
        horizontal_diff,
        nd_u16,
        u16::MAX,
        u16::MIN,
        |buf, idx| {
            let off = idx * 2;
            match byte_order {
                ByteOrder::Little => u16::from_le_bytes([buf[off], buf[off + 1]]),
                ByteOrder::Big => u16::from_be_bytes([buf[off], buf[off + 1]]),
            }
        },
        u16::wrapping_add,
        |v| v as f32,
        |data, nodata| BandData::U16 { data, nodata },
    ))
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn reconstruct_compact_uint<T: Copy + Default + Ord>(
    raw: &[u8],
    tile_w: u32,
    tile_h: u32,
    bands_in_tile: usize,
    horizontal_diff: bool,
    nd: Option<T>,
    init_min: T,
    init_max: T,
    read_sample: impl Fn(&[u8], usize) -> T,
    wrapping_add: impl Fn(T, T) -> T,
    to_f32: impl Fn(T) -> f32,
    into_band: impl Fn(Box<[T]>, Option<T>) -> BandData,
) -> Vec<DecodedBand> {
    let w = tile_w as usize;
    let h = tile_h as usize;
    let pixels = w * h;
    let mut slabs: Vec<Box<[T]>> = (0..bands_in_tile)
        .map(|_| vec![T::default(); pixels].into_boxed_slice())
        .collect();
    let mut any_valid = vec![false; bands_in_tile];
    let mut any_nodata = vec![false; bands_in_tile];
    let mut min_u = vec![init_min; bands_in_tile];
    let mut max_u = vec![init_max; bands_in_tile];
    let mut acc = vec![T::default(); bands_in_tile];

    for y in 0..h {
        if horizontal_diff {
            acc.fill(T::default());
        }
        let row_off = y * w;
        for x in 0..w {
            for b in 0..bands_in_tile {
                let sample = read_sample(raw, (row_off + x) * bands_in_tile + b);
                let val = if horizontal_diff {
                    acc[b] = wrapping_add(acc[b], sample);
                    acc[b]
                } else {
                    sample
                };
                slabs[b][row_off + x] = val;
                if nd == Some(val) {
                    any_nodata[b] = true;
                } else {
                    any_valid[b] = true;
                    if val < min_u[b] {
                        min_u[b] = val;
                    }
                    if val > max_u[b] {
                        max_u[b] = val;
                    }
                }
            }
        }
    }

    slabs
        .into_iter()
        .enumerate()
        .map(|(b, data)| DecodedBand {
            data: into_band(data, nd),
            width: tile_w,
            height: tile_h,
            stats: finalize_stats(
                any_valid[b],
                any_nodata[b],
                if any_valid[b] {
                    to_f32(min_u[b])
                } else {
                    f32::INFINITY
                },
                if any_valid[b] {
                    to_f32(max_u[b])
                } else {
                    f32::NEG_INFINITY
                },
            ),
        })
        .collect()
}

/// Zero-cost generic integer reconstructor (Predictor 1 or Predictor 2) into `BandData::F32` / `F64`.
#[derive(Debug, Clone, Copy)]
struct IntTileSpec {
    tile_w: u32,
    tile_h: u32,
    bands_in_tile: usize,
    bytes_per_sample: usize,
    horizontal_diff: bool,
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn reconstruct_int_to_float<T: Copy + Default, F: Copy, S: std::ops::DerefMut<Target = [F]>>(
    raw: &[u8],
    spec: IntTileSpec,
    new_slab: impl Fn(usize) -> S,
    empty_stat: BandStatAcc<F>,
    read_sample: impl Fn(&[u8], usize) -> T,
    wrapping_add: impl Fn(T, T) -> T,
    convert_and_record: impl Fn(T, &mut BandStatAcc<F>) -> F,
    into_band: impl Fn(S) -> BandData,
    finalize: impl Fn(BandStatAcc<F>) -> crate::slab::BlockStats,
) -> Result<Vec<DecodedBand>, CodecError> {
    let IntTileSpec {
        tile_w,
        tile_h,
        bands_in_tile,
        bytes_per_sample,
        horizontal_diff,
    } = spec;
    let (pixels, _, _) =
        validate_tile_buf(raw.len(), tile_w, tile_h, bands_in_tile, bytes_per_sample)?;
    let w = tile_w as usize;
    let h = tile_h as usize;

    let mut slabs: Vec<S> = (0..bands_in_tile).map(|_| new_slab(pixels)).collect();
    let mut stats = vec![empty_stat; bands_in_tile];
    let mut acc = vec![T::default(); bands_in_tile];

    for y in 0..h {
        if horizontal_diff {
            acc.fill(T::default());
        }
        let row_off = y * w;
        for x in 0..w {
            for b in 0..bands_in_tile {
                let sample = read_sample(raw, (row_off + x) * bands_in_tile + b);
                let val = if horizontal_diff {
                    acc[b] = wrapping_add(acc[b], sample);
                    acc[b]
                } else {
                    sample
                };
                slabs[b][row_off + x] = convert_and_record(val, &mut stats[b]);
            }
        }
    }

    Ok(slabs
        .into_iter()
        .enumerate()
        .map(|(b, data)| DecodedBand {
            data: into_band(data),
            width: tile_w,
            height: tile_h,
            stats: finalize(stats[b]),
        })
        .collect())
}

#[inline(always)]
fn reconstruct_int_to_f32<T: Copy + Default>(
    raw: &[u8],
    spec: IntTileSpec,
    nodata: Option<f32>,
    read_sample: impl Fn(&[u8], usize) -> T,
    wrapping_add: impl Fn(T, T) -> T,
    to_f32: impl Fn(T) -> f32,
) -> Result<Vec<DecodedBand>, CodecError> {
    let finite_nodata = nodata.filter(|v| !v.is_nan());
    reconstruct_int_to_float(
        raw,
        spec,
        AlignedF32Slab::new_uninit,
        BandStatAcc::<f32>::EMPTY,
        read_sample,
        wrapping_add,
        |val, stat| {
            let (v, is_nd) = check_val(to_f32(val), finite_nodata);
            stat.record(v, is_nd);
            v
        },
        BandData::F32,
        BandStatAcc::<f32>::finalize,
    )
}

#[inline(always)]
fn reconstruct_int_to_f64<T: Copy + Default>(
    raw: &[u8],
    spec: IntTileSpec,
    nodata: Option<f64>,
    read_sample: impl Fn(&[u8], usize) -> T,
    wrapping_add: impl Fn(T, T) -> T,
    to_f64: impl Fn(T) -> f64,
) -> Result<Vec<DecodedBand>, CodecError> {
    let finite_nodata = nodata.filter(|v| !v.is_nan());
    reconstruct_int_to_float(
        raw,
        spec,
        |n| vec![0.0f64; n],
        BandStatAcc::<f64>::EMPTY,
        read_sample,
        wrapping_add,
        |val, stat| {
            let (v, is_nd) = check_val_f64(to_f64(val), finite_nodata);
            stat.record(v, is_nd);
            v
        },
        |d| BandData::F64(d.into_boxed_slice()),
        BandStatAcc::<f64>::finalize,
    )
}

/// Reconstruct `int16` Predictor 1 or Predictor 2 (SRTM / Copernicus DEMs, MODIS) -> `AlignedF32Slab`.
pub fn reconstruct_i16(
    raw: &[u8],
    tile_w: u32,
    tile_h: u32,
    bands_in_tile: usize,
    byte_order: ByteOrder,
    horizontal_diff: bool,
    nodata: Option<f32>,
) -> Result<Vec<DecodedBand>, CodecError> {
    reconstruct_int_to_f32(
        raw,
        IntTileSpec {
            tile_w,
            tile_h,
            bands_in_tile,
            bytes_per_sample: 2,
            horizontal_diff,
        },
        nodata,
        |buf, idx| {
            let off = idx * 2;
            match byte_order {
                ByteOrder::Little => i16::from_le_bytes([buf[off], buf[off + 1]]),
                ByteOrder::Big => i16::from_be_bytes([buf[off], buf[off + 1]]),
            }
        },
        i16::wrapping_add,
        |v| v as f32,
    )
}

/// Reconstruct `int8` Predictor 1 or Predictor 2 -> `AlignedF32Slab`.
pub fn reconstruct_i8(
    raw: &[u8],
    tile_w: u32,
    tile_h: u32,
    bands_in_tile: usize,
    horizontal_diff: bool,
    nodata: Option<f32>,
) -> Result<Vec<DecodedBand>, CodecError> {
    reconstruct_int_to_f32(
        raw,
        IntTileSpec {
            tile_w,
            tile_h,
            bands_in_tile,
            bytes_per_sample: 1,
            horizontal_diff,
        },
        nodata,
        |buf, idx| buf[idx] as i8,
        i8::wrapping_add,
        |v| v as f32,
    )
}

/// Reconstruct `uint32` or `int32` Predictor 1 or Predictor 2 -> `BandData::F64`.
pub fn reconstruct_int32(
    raw: &[u8],
    tile: super::ReconstructTileSpec,
    signed: bool,
    horizontal_diff: bool,
    nodata: Option<f64>,
) -> Result<Vec<DecodedBand>, CodecError> {
    let super::ReconstructTileSpec {
        tile_w,
        tile_h,
        bands_in_tile,
        byte_order,
    } = tile;
    reconstruct_int_to_f64(
        raw,
        IntTileSpec {
            tile_w,
            tile_h,
            bands_in_tile,
            bytes_per_sample: 4,
            horizontal_diff,
        },
        nodata,
        |buf, idx| {
            let off = idx * 4;
            let bytes = [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]];
            match byte_order {
                ByteOrder::Little => u32::from_le_bytes(bytes),
                ByteOrder::Big => u32::from_be_bytes(bytes),
            }
        },
        u32::wrapping_add,
        |bits| if signed { (bits as i32) as f64 } else { bits as f64 },
    )
}

/// Reconstruct 64-bit unsigned (`Uint64`) or signed (`Int64`) integer tiles into exact
/// `BandData::U64` / `BandData::I64`, supporting both `Predictor::None` and
/// `Predictor::HorizontalInt` with optional exact `i64`/`u64` nodata matching.
pub fn reconstruct_int64_exact(
    raw: &[u8],
    tile: super::ReconstructTileSpec,
    signed: bool,
    horizontal_diff: bool,
    nodata_i64: Option<i64>,
    nodata_u64: Option<u64>,
) -> Result<Vec<DecodedBand>, CodecError> {
    let (pixels, _, _) =
        validate_tile_buf(raw.len(), tile.tile_w, tile.tile_h, tile.bands_in_tile, 8)?;
    let (chunks, _) = raw.as_chunks::<8>();

    if signed {
        Ok(reconstruct_64bit_int(
            chunks,
            tile,
            pixels,
            horizontal_diff,
            nodata_i64,
            i64::MAX,
            i64::MIN,
            |bits| bits as i64,
            |v| (v as f32).clamp(f32::MIN, f32::MAX),
            |data, nodata| BandData::I64 {
                data,
                nodata,
                valid: None,
            },
        ))
    } else {
        Ok(reconstruct_64bit_int(
            chunks,
            tile,
            pixels,
            horizontal_diff,
            nodata_u64,
            u64::MAX,
            u64::MIN,
            |bits| bits,
            |v| (v as f32).clamp(f32::MIN, f32::MAX),
            |data, nodata| BandData::U64 {
                data,
                nodata,
                valid: None,
            },
        ))
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn reconstruct_64bit_int<T: Copy + Default + Ord>(
    chunks: &[[u8; 8]],
    tile: super::ReconstructTileSpec,
    pixels: usize,
    horizontal_diff: bool,
    nodata: Option<T>,
    init_min: T,
    init_max: T,
    from_bits: impl Fn(u64) -> T,
    to_stat_f32: impl Fn(T) -> f32,
    into_band: impl Fn(Box<[T]>, Option<T>) -> BandData,
) -> Vec<DecodedBand> {
    let super::ReconstructTileSpec {
        tile_w,
        tile_h,
        bands_in_tile,
        byte_order,
    } = tile;
    let w = tile_w as usize;
    let h = tile_h as usize;
    let mut datas: Vec<Vec<T>> = (0..bands_in_tile)
        .map(|_| vec![T::default(); pixels])
        .collect();
    let mut any_valid = vec![false; bands_in_tile];
    let mut any_nodata = vec![false; bands_in_tile];
    let mut min_val = vec![init_min; bands_in_tile];
    let mut max_val = vec![init_max; bands_in_tile];
    let mut acc = vec![0u64; bands_in_tile];

    for row in 0..h {
        if horizontal_diff {
            acc.fill(0);
        }
        let row_px = row * w;
        for col in 0..w {
            let p = row_px + col;
            let base = p * bands_in_tile;
            for b in 0..bands_in_tile {
                let raw_u64 = match byte_order {
                    ByteOrder::Little => u64::from_le_bytes(chunks[base + b]),
                    ByteOrder::Big => u64::from_be_bytes(chunks[base + b]),
                };
                let bits = if horizontal_diff {
                    acc[b] = acc[b].wrapping_add(raw_u64);
                    acc[b]
                } else {
                    raw_u64
                };
                let v = from_bits(bits);
                datas[b][p] = v;
                if nodata == Some(v) {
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

    datas
        .into_iter()
        .enumerate()
        .map(|(b, data)| DecodedBand {
            data: into_band(data.into_boxed_slice(), nodata),
            width: tile_w,
            height: tile_h,
            stats: crate::slab::BlockStats {
                all_nodata: !any_valid[b],
                no_nodata: !any_nodata[b],
                min: if any_valid[b] {
                    to_stat_f32(min_val[b])
                } else {
                    f32::NAN
                },
                max: if any_valid[b] {
                    to_stat_f32(max_val[b])
                } else {
                    f32::NAN
                },
            },
        })
        .collect()
}

/// Reconstruct 64-bit unsigned (`Uint64`) or signed (`Int64`) integer tiles into exact
/// `BandData::U64` / `BandData::I64`, supporting both `Predictor::None` and
/// `Predictor::HorizontalInt`.
pub fn reconstruct_int64(
    raw: &[u8],
    tile: super::ReconstructTileSpec,
    signed: bool,
    horizontal_diff: bool,
    nodata: Option<f64>,
) -> Result<Vec<DecodedBand>, CodecError> {
    let nodata_i64 = nodata.and_then(cogzilla_raster::exact_i64_from_f64);
    let nodata_u64 = nodata.and_then(cogzilla_raster::exact_u64_from_f64);
    reconstruct_int64_exact(raw, tile, signed, horizontal_diff, nodata_i64, nodata_u64)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn reconstruct_complex_int_impl<
    T: Copy + Default,
    F: Copy,
    S: std::ops::DerefMut<Target = [F]>,
>(
    raw_len: usize,
    tile: super::ReconstructTileSpec,
    bytes_per_complex: usize,
    horizontal_diff: bool,
    new_slab: impl Fn(usize) -> S,
    empty_stat: BandStatAcc<F>,
    read_comp: impl Fn(usize) -> T,
    wrapping_add: impl Fn(T, T) -> T,
    check: impl Fn(T, T, &mut BandStatAcc<F>) -> (F, F),
    into_band: impl Fn(S, S) -> BandData,
    finalize: impl Fn(BandStatAcc<F>) -> crate::slab::BlockStats,
) -> Result<Vec<DecodedBand>, CodecError> {
    let super::ReconstructTileSpec {
        tile_w,
        tile_h,
        bands_in_tile,
        ..
    } = tile;
    let (pixels, _, _) =
        validate_tile_buf(raw_len, tile_w, tile_h, bands_in_tile, bytes_per_complex)?;
    let w = tile_w as usize;
    let h = tile_h as usize;
    let comp_stride = 2usize
        .checked_mul(bands_in_tile)
        .ok_or(CodecError::SizeMismatch {
            expected: usize::MAX,
            got: raw_len,
        })?;

    let mut re_slabs: Vec<S> = (0..bands_in_tile).map(|_| new_slab(pixels)).collect();
    let mut im_slabs: Vec<S> = (0..bands_in_tile).map(|_| new_slab(pixels)).collect();
    let mut stats = vec![empty_stat; bands_in_tile];
    let mut acc = vec![T::default(); comp_stride];

    for y in 0..h {
        if horizontal_diff {
            acc.fill(T::default());
        }
        let row_off = y * w;
        for x in 0..w {
            for b in 0..bands_in_tile {
                let c_re = b * 2;
                let c_im = c_re + 1;
                let idx_re = (row_off + x) * comp_stride + c_re;
                let d_re = read_comp(idx_re);
                let d_im = read_comp(idx_re + 1);
                let (re_i, im_i) = if horizontal_diff {
                    acc[c_re] = wrapping_add(acc[c_re], d_re);
                    acc[c_im] = wrapping_add(acc[c_im], d_im);
                    (acc[c_re], acc[c_im])
                } else {
                    (d_re, d_im)
                };
                let (re_v, im_v) = check(re_i, im_i, &mut stats[b]);
                re_slabs[b][row_off + x] = re_v;
                im_slabs[b][row_off + x] = im_v;
            }
        }
    }

    Ok(re_slabs
        .into_iter()
        .zip(im_slabs)
        .enumerate()
        .map(|(b, (re, im))| DecodedBand {
            data: into_band(re, im),
            width: tile_w,
            height: tile_h,
            stats: finalize(stats[b]),
        })
        .collect())
}

/// Reconstruct complex signed integer tiles (`CInt16` when `!is_i32` -> `ComplexF32`,
/// `CInt32` when `is_i32` -> `ComplexF64`) across Predictor 1 (`None`) and component-strided
/// Predictor 2 (`HorizontalInt`, stride `2 * bands_in_tile`).
pub fn reconstruct_complex_int(
    raw: &[u8],
    tile: super::ReconstructTileSpec,
    is_i32: bool,
    horizontal_diff: bool,
    nodata_f64: Option<f64>,
) -> Result<Vec<DecodedBand>, CodecError> {
    let bo = tile.byte_order;
    if !is_i32 {
        let nd = nodata_f64.filter(|v| !v.is_nan()).map(|v| v as f32);
        let (chunks, _) = raw.as_chunks::<2>();
        reconstruct_complex_int_impl(
            raw.len(),
            tile,
            4,
            horizontal_diff,
            AlignedF32Slab::new_uninit,
            BandStatAcc::<f32>::EMPTY,
            |idx| match bo {
                ByteOrder::Little => i16::from_le_bytes(chunks[idx]),
                ByteOrder::Big => i16::from_be_bytes(chunks[idx]),
            },
            i16::wrapping_add,
            |re, im, s| {
                check_complex_f32(
                    re as f32,
                    im as f32,
                    nd,
                    &mut s.any_valid,
                    &mut s.any_nodata,
                    &mut s.min,
                    &mut s.max,
                )
            },
            |re, im| BandData::ComplexF32 { re, im },
            BandStatAcc::<f32>::finalize,
        )
    } else {
        let nd = nodata_f64.filter(|v| !v.is_nan());
        let (chunks, _) = raw.as_chunks::<4>();
        reconstruct_complex_int_impl(
            raw.len(),
            tile,
            8,
            horizontal_diff,
            |n| vec![0.0f64; n],
            BandStatAcc::<f64>::EMPTY,
            |idx| match bo {
                ByteOrder::Little => i32::from_le_bytes(chunks[idx]),
                ByteOrder::Big => i32::from_be_bytes(chunks[idx]),
            },
            i32::wrapping_add,
            |re, im, s| {
                check_complex_f64(
                    f64::from(re),
                    f64::from(im),
                    nd,
                    &mut s.any_valid,
                    &mut s.any_nodata,
                    &mut s.min,
                    &mut s.max,
                )
            },
            |re, im| BandData::ComplexF64 {
                re: re.into_boxed_slice(),
                im: im.into_boxed_slice(),
            },
            BandStatAcc::<f64>::finalize,
        )
    }
}

/// Reconstruct `uint8` Predictor 1 or Predictor 2 (Sentinel-2 TCI, visual RGB, masks) -> compact `BandData::U8` (1 B/px).
pub fn reconstruct_u8(
    raw: &[u8],
    tile_w: u32,
    tile_h: u32,
    bands_in_tile: usize,
    horizontal_diff: bool,
    nodata: Option<f32>,
) -> Result<Vec<DecodedBand>, CodecError> {
    let (pixels, _, _) = validate_tile_buf(raw.len(), tile_w, tile_h, bands_in_tile, 1)?;
    let finite_nodata = nodata.filter(|v| !v.is_nan());
    let nd_u8 = finite_nodata.and_then(|nd| {
        if nd >= 0.0 && nd <= (u8::MAX as f32) && (nd as u8) as f32 == nd {
            Some(nd as u8)
        } else {
            None
        }
    });
    let w = tile_w as usize;
    let h = tile_h as usize;

    // Zero-deinterleave fast path for chunky 3-band uint8 COGs (Sentinel-2 TCI, NAIP, JPEG/WebP RGB):
    // allocate a single shared Arc<[u8]> directly (undoing horizontal differencing in-place via
    // Arc::get_mut when enabled), eliminating a redundant 768 KiB Vec<u8> -> Arc<[u8]> copy!
    if bands_in_tile == 3 {
        let mut rgb: std::sync::Arc<[u8]> = std::sync::Arc::from(&raw[..pixels * 3]);
        let mut any_valid = [false; 3];
        let mut any_nodata = [false; 3];
        let mut min_u8 = [255u8; 3];
        let mut max_u8 = [0u8; 3];

        #[cfg(any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128")
        ))]
        let handled = {
            #[cfg(target_arch = "x86_64")]
            let use_simd = std::is_x86_feature_detected!("avx2");
            #[cfg(not(target_arch = "x86_64"))]
            let use_simd = true;
            if use_simd && let Some(slice) = std::sync::Arc::get_mut(&mut rgb) {
                let mut stats = Rgb3U8Stats {
                    any_valid: &mut any_valid,
                    any_nodata: &mut any_nodata,
                    min_u8: &mut min_u8,
                    max_u8: &mut max_u8,
                };
                // SAFETY: Target SIMD (+AVX2 on x86_64) verified above; `slice.len() == w * h * 3`.
                unsafe {
                    reconstruct_u8_rgb3_simd(slice, w, h, horizontal_diff, nd_u8, &mut stats);
                }
                true
            } else {
                false
            }
        };

        #[cfg(not(any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        let handled = false;

        if !handled {
            if horizontal_diff
                && let Some(slice) = std::sync::Arc::get_mut(&mut rgb)
            {
                for y in 0..h {
                    let row = &mut slice[y * w * 3..(y + 1) * w * 3];
                    let mut acc = [0u8; 3];
                    for px in row.chunks_exact_mut(3) {
                        acc[0] = acc[0].wrapping_add(px[0]);
                        acc[1] = acc[1].wrapping_add(px[1]);
                        acc[2] = acc[2].wrapping_add(px[2]);
                        px[0] = acc[0];
                        px[1] = acc[1];
                        px[2] = acc[2];
                    }
                }
            }

            if let Some(nd) = nd_u8 {
                for px in rgb.chunks_exact(3) {
                    for b in 0..3 {
                        let v = px[b];
                        if v == nd {
                            any_nodata[b] = true;
                        } else {
                            any_valid[b] = true;
                            if v < min_u8[b] {
                                min_u8[b] = v;
                            }
                            if v > max_u8[b] {
                                max_u8[b] = v;
                            }
                        }
                    }
                }
            } else {
                any_valid = [pixels > 0; 3];
                for px in rgb.chunks_exact(3) {
                    if px[0] < min_u8[0] {
                        min_u8[0] = px[0];
                    }
                    if px[0] > max_u8[0] {
                        max_u8[0] = px[0];
                    }
                    if px[1] < min_u8[1] {
                        min_u8[1] = px[1];
                    }
                    if px[1] > max_u8[1] {
                        max_u8[1] = px[1];
                    }
                    if px[2] < min_u8[2] {
                        min_u8[2] = px[2];
                    }
                    if px[2] > max_u8[2] {
                        max_u8[2] = px[2];
                    }
                }
            }
        }
        return Ok((0..3u8)
            .map(|b| {
                let bi = b as usize;
                DecodedBand {
                    data: BandData::RgbU8Channel {
                        rgb: rgb.clone(),
                        channel: b,
                        nodata: nd_u8,
                    },
                    width: tile_w,
                    height: tile_h,
                    stats: finalize_stats(
                        any_valid[bi],
                        any_nodata[bi],
                        if any_valid[bi] {
                            min_u8[bi] as f32
                        } else {
                            f32::INFINITY
                        },
                        if any_valid[bi] {
                            max_u8[bi] as f32
                        } else {
                            f32::NEG_INFINITY
                        },
                    ),
                }
            })
            .collect());
    }

    // Fast path: 1-band u8 (Predictor 1 & 2) using memcpy + SIMD prefix-sum + integer min/max.
    if bands_in_tile == 1 {
        let mut data: Box<[u8]> = Box::from(&raw[..pixels]);
        if horizontal_diff {
            for y in 0..h {
                let row = &mut data[y * w..(y + 1) * w];
                #[cfg(target_arch = "aarch64")]
                // SAFETY: NEON is mandatory on `aarch64`; `prefix_sum_stride1_simd` bounds all accesses to `row.len()`.
                unsafe {
                    prefix_sum_stride1_simd(row);
                }
                #[cfg(target_arch = "x86_64")]
                {
                    if is_x86_feature_detected!("avx2") {
                        // SAFETY: AVX2 availability verified above; `prefix_sum_stride1_simd` bounds all accesses to `row.len()`.
                        unsafe {
                            prefix_sum_stride1_simd(row);
                        }
                    } else {
                        let mut acc = 0u8;
                        for v in row.iter_mut() {
                            acc = acc.wrapping_add(*v);
                            *v = acc;
                        }
                    }
                }
                #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
                {
                    let mut acc = 0u8;
                    for v in row.iter_mut() {
                        acc = acc.wrapping_add(*v);
                        *v = acc;
                    }
                }
            }
        }
        let mut any_valid = false;
        let mut any_nodata = false;
        let mut min_u = u8::MAX;
        let mut max_u = u8::MIN;
        if let Some(nd) = nd_u8 {
            for &v in data.iter() {
                if v == nd {
                    any_nodata = true;
                } else {
                    any_valid = true;
                    if v < min_u {
                        min_u = v;
                    }
                    if v > max_u {
                        max_u = v;
                    }
                }
            }
        } else {
            for &v in data.iter() {
                if v < min_u {
                    min_u = v;
                }
                if v > max_u {
                    max_u = v;
                }
            }
            any_valid = pixels > 0;
        }
        return Ok(vec![DecodedBand {
            data: BandData::U8 {
                data,
                nodata: nd_u8,
            },
            width: tile_w,
            height: tile_h,
            stats: finalize_stats(
                any_valid,
                any_nodata,
                if any_valid {
                    min_u as f32
                } else {
                    f32::INFINITY
                },
                if any_valid {
                    max_u as f32
                } else {
                    f32::NEG_INFINITY
                },
            ),
        }]);
    }

    Ok(reconstruct_compact_uint(
        raw,
        tile_w,
        tile_h,
        bands_in_tile,
        horizontal_diff,
        nd_u8,
        u8::MAX,
        u8::MIN,
        |buf, idx| buf[idx],
        u8::wrapping_add,
        |v| v as f32,
        |data, nodata| BandData::U8 { data, nodata },
    ))
}

// ============================================================================
// Forward Predictor 2 Encoders (NEON / AVX2 + Scalar)
// ============================================================================

/// In-place NEON forward horizontal differencing for stride-1 `u8` rows.
///
/// # Safety
/// In-place SIMD forward horizontal differencing for stride-1 little-endian rows (`ELEM_BYTES`
/// in `{1, 2, 4, 8}`) on `aarch64` NEON and `x86_64` AVX2.
///
/// # Safety
/// On `x86_64`, caller must verify `is_x86_feature_detected!("avx2")`. On `aarch64`, NEON is
/// mandatory.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
#[cfg_attr(target_arch = "aarch64", inline(always))]
unsafe fn diff_stride1_simd<const ELEM_BYTES: usize>(row: &mut [u8]) {
    use super::simd_ops::ops;
    let byte_len = (row.len() / ELEM_BYTES) * ELEM_BYTES;
    let ptr = row.as_mut_ptr();
    // SAFETY: Caller verified target SIMD availability.
    let mut prev = unsafe { ops::zero() };
    let mut i = 0usize;
    while i + 16 <= byte_len {
        // SAFETY: `i + 16 <= byte_len <= row.len()` guarantees 16 readable/writable bytes.
        unsafe {
            let v = ops::load16(ptr.add(i));
            let shifted = ops::alignr_prev::<ELEM_BYTES>(prev, v);
            ops::store16(ptr.add(i), ops::sub_elem::<ELEM_BYTES>(v, shifted));
            prev = v;
        }
        i += 16;
    }
    if i < byte_len {
        let mut pbuf = [0u8; 16];
        if i > 0 {
            // SAFETY: `pbuf` is a 16-byte stack array.
            unsafe { ops::store16(pbuf.as_mut_ptr(), prev) };
        }
        let tail = &mut row[i..byte_len];
        match ELEM_BYTES {
            1 => {
                let mut prev_s = pbuf[15];
                for b in tail {
                    let orig = *b;
                    *b = orig.wrapping_sub(prev_s);
                    prev_s = orig;
                }
            }
            2 => {
                let mut prev_s = u16::from_le_bytes([pbuf[14], pbuf[15]]);
                for c in tail.chunks_exact_mut(2) {
                    let orig = u16::from_le_bytes([c[0], c[1]]);
                    c.copy_from_slice(&orig.wrapping_sub(prev_s).to_le_bytes());
                    prev_s = orig;
                }
            }
            4 => {
                let mut prev_s = u32::from_le_bytes([pbuf[12], pbuf[13], pbuf[14], pbuf[15]]);
                for c in tail.chunks_exact_mut(4) {
                    let orig = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    c.copy_from_slice(&orig.wrapping_sub(prev_s).to_le_bytes());
                    prev_s = orig;
                }
            }
            8 => {
                let mut prev_s = u64::from_le_bytes([
                    pbuf[8], pbuf[9], pbuf[10], pbuf[11], pbuf[12], pbuf[13], pbuf[14], pbuf[15],
                ]);
                for c in tail.chunks_exact_mut(8) {
                    let orig = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
                    c.copy_from_slice(&orig.wrapping_sub(prev_s).to_le_bytes());
                    prev_s = orig;
                }
            }
            _ => unreachable!(),
        }
    }
}

/// In-place NEON forward horizontal differencing for stride-3 interleaved `u8` rows.
///
/// # Safety
/// Must be called on an `aarch64` target (NEON is mandatory).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn diff_u8_stride3_neon(row: &mut [u8]) {
    use std::arch::aarch64::*;
    let len = row.len();
    let ptr = row.as_mut_ptr();
    // SAFETY: NEON is mandatory on `aarch64`; pure register splat intrinsics.
    let mut p0 = unsafe { vdupq_n_u8(0) };
    let mut p1 = unsafe { vdupq_n_u8(0) };
    let mut p2 = unsafe { vdupq_n_u8(0) };
    let mut i = 0usize;
    while i + 48 <= len {
        // SAFETY: `i + 48 <= len` guarantees 48 readable/writable bytes at `ptr.add(i)`.
        unsafe {
            let mut v = vld3q_u8(ptr.add(i));
            let s0 = vextq_u8::<15>(p0, v.0);
            let s1 = vextq_u8::<15>(p1, v.1);
            let s2 = vextq_u8::<15>(p2, v.2);
            p0 = v.0;
            p1 = v.1;
            p2 = v.2;
            v.0 = vsubq_u8(v.0, s0);
            v.1 = vsubq_u8(v.1, s1);
            v.2 = vsubq_u8(v.2, s2);
            vst3q_u8(ptr.add(i), v);
        }
        i += 48;
    }
    if i < len {
        let mut prev = if i >= 3 {
            // SAFETY: NEON is mandatory on `aarch64`; pure register lane extract intrinsics.
            unsafe {
                [
                    vgetq_lane_u8::<15>(p0),
                    vgetq_lane_u8::<15>(p1),
                    vgetq_lane_u8::<15>(p2),
                ]
            }
        } else {
            [0u8; 3]
        };
        let mut idx = i;
        while idx + 3 <= len {
            for c in 0..3 {
                let orig = row[idx + c];
                row[idx + c] = orig.wrapping_sub(prev[c]);
                prev[c] = orig;
            }
            idx += 3;
        }
    }
}

/// In-place AVX2/SSSE3 forward horizontal differencing for stride-3 `u8` rows.
///
/// # Safety
/// Caller must verify `is_x86_feature_detected!("avx2")`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn diff_u8_stride3_avx2(row: &mut [u8]) {
    use std::arch::x86_64::*;
    let len = row.len();
    let ptr = row.as_mut_ptr();
    let mut prev = _mm_setzero_si128();
    let mut i = 0usize;
    while i + 16 <= len {
        // SAFETY: `i + 16 <= len` guarantees 16 readable/writable bytes at `ptr.add(i)`.
        let v = unsafe { _mm_loadu_si128(ptr.add(i) as *const __m128i) };
        let shifted = _mm_alignr_epi8::<13>(v, prev);
        unsafe { _mm_storeu_si128(ptr.add(i) as *mut __m128i, _mm_sub_epi8(v, shifted)) };
        prev = v;
        i += 16;
    }
    if i < len {
        let mut tail_prev = [0u8; 3];
        if i >= 3 {
            let mut pbuf = [0u8; 16];
            // SAFETY: `pbuf` is a 16-byte stack array.
            unsafe { _mm_storeu_si128(pbuf.as_mut_ptr() as *mut __m128i, prev) };
            tail_prev.copy_from_slice(&pbuf[13..16]);
        }
        let mut idx = i;
        while idx < len {
            let lane = (idx - i) % 3;
            let orig = row[idx];
            row[idx] = orig.wrapping_sub(tail_prev[lane]);
            tail_prev[lane] = orig;
            idx += 1;
        }
    }
}

#[inline(always)]
fn diff_u8_backward_scalar(row: &mut [u8], stride: usize) {
    for i in (stride..row.len()).rev() {
        row[i] = row[i].wrapping_sub(row[i - stride]);
    }
}

#[inline(always)]
fn diff_u16_backward_scalar(row: &mut [u8], stride: usize) {
    let samples = row.len() / 2;
    for i in (stride..samples).rev() {
        let off = i * 2;
        let prev_off = (i - stride) * 2;
        let a = u16::from_le_bytes([row[off], row[off + 1]]);
        let b = u16::from_le_bytes([row[prev_off], row[prev_off + 1]]);
        let d = a.wrapping_sub(b).to_le_bytes();
        row[off] = d[0];
        row[off + 1] = d[1];
    }
}

#[inline(always)]
fn diff_u32_backward_scalar(row: &mut [u8], stride: usize) {
    let samples = row.len() / 4;
    for i in (stride..samples).rev() {
        let off = i * 4;
        let prev_off = (i - stride) * 4;
        let a = u32::from_le_bytes([row[off], row[off + 1], row[off + 2], row[off + 3]]);
        let b = u32::from_le_bytes([
            row[prev_off],
            row[prev_off + 1],
            row[prev_off + 2],
            row[prev_off + 3],
        ]);
        let d = a.wrapping_sub(b).to_le_bytes();
        row[off..off + 4].copy_from_slice(&d);
    }
}

#[inline(always)]
fn diff_u64_backward_scalar(row: &mut [u8], stride: usize) {
    let (chunks, _) = row.as_chunks_mut::<8>();
    for i in (stride..chunks.len()).rev() {
        let a = u64::from_le_bytes(chunks[i]);
        let b = u64::from_le_bytes(chunks[i - stride]);
        chunks[i] = a.wrapping_sub(b).to_le_bytes();
    }
}

/// Apply TIFF Predictor 2 (horizontal sample-width wrapping differencing, little-endian)
/// in-place across each scanline of a tile/strip buffer.
///
/// `bytes_per_sample` must be `1`, `2`, `4`, or `8`, and `bands_in_tile` is the sample
/// stride within each scanline (`samples_per_pixel` for Chunky, `1` for Planar).
pub fn encode_predictor2_le(
    buf: &mut [u8],
    tile_w: u32,
    tile_h: u32,
    bands_in_tile: usize,
    bytes_per_sample: usize,
) -> Result<(), CodecError> {
    if !matches!(bytes_per_sample, 1 | 2 | 4 | 8) {
        return Err(CodecError::Unsupported(format!(
            "encode_predictor2_le: unsupported sample width {bytes_per_sample}"
        )));
    }
    if bands_in_tile < 1 {
        return Err(CodecError::Unsupported(
            "encode_predictor2_le: bands_in_tile must be >= 1".into(),
        ));
    }
    let (_, _, row_bytes) =
        validate_tile_buf(buf.len(), tile_w, tile_h, bands_in_tile, bytes_per_sample)?;
    if row_bytes == 0 || tile_h == 0 {
        return Ok(());
    }

    #[cfg(target_arch = "x86_64")]
    let has_avx2 = std::is_x86_feature_detected!("avx2");

    for y in 0..tile_h as usize {
        let row = &mut buf[y * row_bytes..(y + 1) * row_bytes];
        match (bytes_per_sample, bands_in_tile) {
            (1, 1) => {
                #[cfg(target_arch = "aarch64")]
                // SAFETY: NEON is mandatory on `aarch64`.
                unsafe { diff_stride1_simd::<1>(row); }
                #[cfg(target_arch = "x86_64")]
                if has_avx2 {
                    // SAFETY: AVX2 availability verified above.
                    unsafe { diff_stride1_simd::<1>(row) };
                } else {
                    diff_u8_backward_scalar(row, 1);
                }
                #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
                diff_u8_backward_scalar(row, 1);
            }
            (1, 3) => {
                #[cfg(target_arch = "aarch64")]
                // SAFETY: NEON is mandatory on `aarch64`.
                unsafe { diff_u8_stride3_neon(row); }
                #[cfg(target_arch = "x86_64")]
                if has_avx2 {
                    // SAFETY: AVX2 availability verified above.
                    unsafe { diff_u8_stride3_avx2(row) };
                } else {
                    diff_u8_backward_scalar(row, 3);
                }
                #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
                diff_u8_backward_scalar(row, 3);
            }
            (1, s) => diff_u8_backward_scalar(row, s),
            (2, 1) => {
                #[cfg(target_arch = "aarch64")]
                // SAFETY: NEON is mandatory on `aarch64`.
                unsafe { diff_stride1_simd::<2>(row); }
                #[cfg(target_arch = "x86_64")]
                if has_avx2 {
                    // SAFETY: AVX2 availability verified above.
                    unsafe { diff_stride1_simd::<2>(row) };
                } else {
                    diff_u16_backward_scalar(row, 1);
                }
                #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
                diff_u16_backward_scalar(row, 1);
            }
            (2, s) => diff_u16_backward_scalar(row, s),
            (4, 1) => {
                #[cfg(target_arch = "aarch64")]
                // SAFETY: NEON is mandatory on `aarch64`.
                unsafe { diff_stride1_simd::<4>(row); }
                #[cfg(target_arch = "x86_64")]
                if has_avx2 {
                    // SAFETY: AVX2 availability verified above.
                    unsafe { diff_stride1_simd::<4>(row) };
                } else {
                    diff_u32_backward_scalar(row, 1);
                }
                #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
                diff_u32_backward_scalar(row, 1);
            }
            (4, s) => diff_u32_backward_scalar(row, s),
            (8, 1) => {
                #[cfg(target_arch = "aarch64")]
                // SAFETY: NEON is mandatory on `aarch64`.
                unsafe { diff_stride1_simd::<8>(row); }
                #[cfg(target_arch = "x86_64")]
                if has_avx2 {
                    // SAFETY: AVX2 availability verified above.
                    unsafe { diff_stride1_simd::<8>(row) };
                } else {
                    diff_u64_backward_scalar(row, 1);
                }
                #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
                diff_u64_backward_scalar(row, 1);
            }
            (8, s) => diff_u64_backward_scalar(row, s),
            _ => unreachable!(),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::predictor::ReconstructTileSpec;
    use crate::slab::BlockStats;

    fn assert_stats_eq(got: BlockStats, exp: BlockStats, ctx: &str) {
        assert_eq!(got.all_nodata, exp.all_nodata, "all_nodata mismatch: {ctx}");
        assert_eq!(got.no_nodata, exp.no_nodata, "no_nodata mismatch: {ctx}");
        assert_eq!(got.min.to_bits(), exp.min.to_bits(), "min mismatch: {ctx}");
        assert_eq!(got.max.to_bits(), exp.max.to_bits(), "max mismatch: {ctx}");
    }

    fn scalar_pred2_f32_le(
        raw: &[u8],
        w: usize,
        h: usize,
        finite_nodata: Option<f32>,
    ) -> (Vec<f32>, BlockStats) {
        let mut dst = vec![0.0f32; w * h];
        let mut any_valid = false;
        let mut any_nodata = false;
        let mut min_val = f32::INFINITY;
        let mut max_val = f32::NEG_INFINITY;
        for y in 0..h {
            let mut acc = 0u32;
            for x in 0..w {
                let off = (y * w + x) * 4;
                let delta = u32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
                acc = acc.wrapping_add(delta);
                let (v, is_nd) = check_val(f32::from_bits(acc), finite_nodata);
                dst[y * w + x] = v;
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
        (dst, finalize_stats(any_valid, any_nodata, min_val, max_val))
    }

    fn scalar_u16_pred2_row(src_u16: &[u8], w: usize, nd_u16: Option<u16>) -> (Vec<u16>, BlockStats) {
        let mut dst = vec![0u16; w];
        let mut acc = 0u16;
        let mut any_valid = false;
        let mut any_nodata = false;
        let mut min_val = f32::INFINITY;
        let mut max_val = f32::NEG_INFINITY;
        for i in 0..w {
            let off = i * 2;
            acc = acc.wrapping_add(u16::from_le_bytes([src_u16[off], src_u16[off + 1]]));
            dst[i] = acc;
            if nd_u16 == Some(acc) {
                any_nodata = true;
            } else {
                any_valid = true;
                let vf = acc as f32;
                if vf < min_val {
                    min_val = vf;
                }
                if vf > max_val {
                    max_val = vf;
                }
            }
        }
        (dst, finalize_stats(any_valid, any_nodata, min_val, max_val))
    }

    fn scalar_u8_rgb3(
        src: &[u8],
        w: usize,
        h: usize,
        horizontal_diff: bool,
        nd_u8: Option<u8>,
    ) -> (Vec<u8>, [BlockStats; 3]) {
        let mut buf = src.to_vec();
        if horizontal_diff {
            for y in 0..h {
                let row = &mut buf[y * w * 3..(y + 1) * w * 3];
                let mut acc = [0u8; 3];
                for px in row.chunks_exact_mut(3) {
                    for b in 0..3 {
                        acc[b] = acc[b].wrapping_add(px[b]);
                        px[b] = acc[b];
                    }
                }
            }
        }
        let mut any_valid = [false; 3];
        let mut any_nodata = [false; 3];
        let mut min_u8 = [255u8; 3];
        let mut max_u8 = [0u8; 3];
        for px in buf.chunks_exact(3) {
            for b in 0..3 {
                if nd_u8 == Some(px[b]) {
                    any_nodata[b] = true;
                } else {
                    any_valid[b] = true;
                    min_u8[b] = min_u8[b].min(px[b]);
                    max_u8[b] = max_u8[b].max(px[b]);
                }
            }
        }
        let stats = std::array::from_fn(|b| {
            finalize_stats(
                any_valid[b],
                any_nodata[b],
                if any_valid[b] { min_u8[b] as f32 } else { f32::INFINITY },
                if any_valid[b] { max_u8[b] as f32 } else { f32::NEG_INFINITY },
            )
        });
        (buf, stats)
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_forward_diff_kernels_match_scalar_across_lengths_and_tails() {
        for len in [0usize, 1, 2, 15, 16, 17, 31, 32, 33, 65] {
            let input: Vec<u8> = (0..len)
                .map(|i| ((i.wrapping_mul(67) ^ (i >> 2) ^ 0xA5) & 0xFF) as u8)
                .collect();
            let mut scalar = input.clone();
            let mut simd = input;
            diff_u8_backward_scalar(&mut scalar, 1);
            // SAFETY: NEON is mandatory on `aarch64`.
            unsafe { diff_stride1_simd::<1>(&mut simd) };
            assert_eq!(simd, scalar, "diff_stride1_simd::<1> neon len={len}");
        }

        for w in [0usize, 1, 2, 15, 16, 17, 31, 32, 33, 65] {
            let input: Vec<u8> = (0..w * 3)
                .map(|i| ((i.wrapping_mul(41) ^ (i >> 1) ^ 0x3C) & 0xFF) as u8)
                .collect();
            let mut scalar = input.clone();
            let mut simd = input;
            diff_u8_backward_scalar(&mut scalar, 3);
            // SAFETY: NEON is mandatory on `aarch64`.
            unsafe { diff_u8_stride3_neon(&mut simd) };
            assert_eq!(simd, scalar, "diff_u8_stride3_neon w={w}");
        }

        for samples in [0usize, 1, 7, 8, 9, 15, 16, 17, 33] {
            let input: Vec<u8> = (0..samples)
                .flat_map(|i| ((i.wrapping_mul(997) ^ (i << 5)) as u16).to_le_bytes())
                .collect();
            let mut scalar = input.clone();
            let mut simd = input;
            diff_u16_backward_scalar(&mut scalar, 1);
            // SAFETY: NEON is mandatory on `aarch64`.
            unsafe { diff_stride1_simd::<2>(&mut simd) };
            assert_eq!(simd, scalar, "diff_stride1_simd::<2> neon samples={samples}");
        }

        for samples in [0usize, 1, 3, 4, 5, 8, 9, 17] {
            let input: Vec<u8> = (0..samples)
                .flat_map(|i| ((i as u32).wrapping_mul(2654435761)).to_le_bytes())
                .collect();
            let mut scalar = input.clone();
            let mut simd = input;
            diff_u32_backward_scalar(&mut scalar, 1);
            // SAFETY: NEON is mandatory on `aarch64`.
            unsafe { diff_stride1_simd::<4>(&mut simd) };
            assert_eq!(simd, scalar, "diff_stride1_simd::<4> neon samples={samples}");
        }

        for samples in [0usize, 1, 2, 3, 4, 5, 9] {
            let input: Vec<u8> = (0..samples)
                .flat_map(|i| ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)).to_le_bytes())
                .collect();
            let mut scalar = input.clone();
            let mut simd = input;
            diff_u64_backward_scalar(&mut scalar, 1);
            // SAFETY: NEON is mandatory on `aarch64`.
            unsafe { diff_stride1_simd::<8>(&mut simd) };
            assert_eq!(simd, scalar, "diff_stride1_simd::<8> neon samples={samples}");
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_forward_diff_kernels_match_scalar_across_lengths_and_tails() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        for len in [0usize, 1, 2, 15, 16, 17, 31, 32, 33, 65] {
            let input: Vec<u8> = (0..len)
                .map(|i| ((i.wrapping_mul(67) ^ (i >> 2) ^ 0xA5) & 0xFF) as u8)
                .collect();
            let mut scalar = input.clone();
            let mut simd = input;
            diff_u8_backward_scalar(&mut scalar, 1);
            // SAFETY: AVX2 availability verified above.
            unsafe { diff_stride1_simd::<1>(&mut simd) };
            assert_eq!(simd, scalar, "diff_stride1_simd::<1> avx2 len={len}");
        }

        for w in [0usize, 1, 2, 5, 6, 15, 16, 17, 33] {
            let input: Vec<u8> = (0..w * 3)
                .map(|i| ((i.wrapping_mul(41) ^ (i >> 1) ^ 0x3C) & 0xFF) as u8)
                .collect();
            let mut scalar = input.clone();
            let mut simd = input;
            diff_u8_backward_scalar(&mut scalar, 3);
            // SAFETY: AVX2 availability verified above.
            unsafe { diff_u8_stride3_avx2(&mut simd) };
            assert_eq!(simd, scalar, "diff_u8_stride3_avx2 w={w}");
        }

        for samples in [0usize, 1, 7, 8, 9, 15, 16, 17, 33] {
            let input: Vec<u8> = (0..samples)
                .flat_map(|i| ((i.wrapping_mul(997) ^ (i << 5)) as u16).to_le_bytes())
                .collect();
            let mut scalar = input.clone();
            let mut simd = input;
            diff_u16_backward_scalar(&mut scalar, 1);
            // SAFETY: AVX2 availability verified above.
            unsafe { diff_stride1_simd::<2>(&mut simd) };
            assert_eq!(simd, scalar, "diff_stride1_simd::<2> avx2 samples={samples}");
        }

        for samples in [0usize, 1, 3, 4, 5, 8, 9, 17] {
            let input: Vec<u8> = (0..samples)
                .flat_map(|i| ((i as u32).wrapping_mul(2654435761)).to_le_bytes())
                .collect();
            let mut scalar = input.clone();
            let mut simd = input;
            diff_u32_backward_scalar(&mut scalar, 1);
            // SAFETY: AVX2 availability verified above.
            unsafe { diff_stride1_simd::<4>(&mut simd) };
            assert_eq!(simd, scalar, "diff_stride1_simd::<4> avx2 samples={samples}");
        }

        for samples in [0usize, 1, 2, 3, 4, 5, 9] {
            let input: Vec<u8> = (0..samples)
                .flat_map(|i| ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)).to_le_bytes())
                .collect();
            let mut scalar = input.clone();
            let mut simd = input;
            diff_u64_backward_scalar(&mut scalar, 1);
            // SAFETY: AVX2 availability verified above.
            unsafe { diff_stride1_simd::<8>(&mut simd) };
            assert_eq!(simd, scalar, "diff_stride1_simd::<8> avx2 samples={samples}");
        }
    }

    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    #[test]
    fn simd_reconstruct_kernels_match_scalar_across_widths_and_nodata() {
        #[cfg(target_arch = "x86_64")]
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }

        // 1. f32 Predictor 2 LE SIMD kernel vs scalar
        for &w in &[1u32, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33] {
            let h = 3u32;
            let pixels = (w * h) as usize;
            let vals: Vec<f32> = (0..pixels)
                .map(|i| match i % 11 {
                    0 => -9999.0,
                    3 => f32::NAN,
                    5 => f32::INFINITY,
                    7 => f32::NEG_INFINITY,
                    9 => -0.0,
                    _ => (i as f32) * 0.75 - 20.5,
                })
                .collect();
            let mut raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            encode_predictor2_le(&mut raw, w, h, 1, 4).unwrap();

            for nd in [None, Some(-9999.0f32), Some(0.0f32)] {
                let (exp_dst, exp_stats) = scalar_pred2_f32_le(&raw, w as usize, h as usize, nd);
                let mut got_dst = vec![0.0f32; pixels];
                // SAFETY: Target SIMD verified above; buffer sizes match `w * h`.
                let got_stats = unsafe {
                    reconstruct_predictor2_le_simd(&raw, w, h, &mut got_dst, nd)
                };
                for p in 0..pixels {
                    if exp_dst[p].is_nan() {
                        assert!(got_dst[p].is_nan(), "f32 SIMD NaN w={w} nd={nd:?} p={p}");
                    } else {
                        assert_eq!(
                            got_dst[p].to_bits(),
                            exp_dst[p].to_bits(),
                            "f32 SIMD bits w={w} nd={nd:?} p={p}"
                        );
                    }
                }
                assert_stats_eq(got_stats, exp_stats, &format!("f32 SIMD w={w} nd={nd:?}"));
            }
        }

        // 2. u16 Predictor 2 LE row SIMD kernel vs scalar (including wrapping & all-nodata)
        for &w in &[1usize, 7, 8, 9, 15, 16, 17, 33] {
            let vals: Vec<u16> = (0..w)
                .map(|i| match i % 7 {
                    0 => 0,
                    3 => u16::MAX,
                    _ => (i.wrapping_mul(4093) & 0xFFFF) as u16,
                })
                .collect();
            let mut raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            encode_predictor2_le(&mut raw, w as u32, 1, 1, 2).unwrap();

            for nd in [None, Some(0u16), Some(u16::MAX)] {
                let (exp_dst, exp_stats) = scalar_u16_pred2_row(&raw, w, nd);
                let mut got_dst = vec![0u16; w];
                let mut av = false;
                let mut an = false;
                let mut mn = f32::INFINITY;
                let mut mx = f32::NEG_INFINITY;
                // SAFETY: Target SIMD verified above; `raw.len() == w * 2`.
                unsafe {
                    u16_pred2_row_simd(&raw, &mut got_dst, nd, &mut av, &mut an, &mut mn, &mut mx);
                }
                assert_eq!(got_dst, exp_dst, "u16 SIMD w={w} nd={nd:?}");
                assert_stats_eq(
                    finalize_stats(av, an, mn, mx),
                    exp_stats,
                    &format!("u16 SIMD w={w} nd={nd:?}"),
                );
            }
        }

        // 3. RGB3 u8 SIMD kernel vs scalar with mixed per-band nodata states
        for &w in &[1usize, 3, 4, 5, 15, 16, 17, 33] {
            let h = 2usize;
            // Band 0: all nodata (255), Band 1: mixed (some 255, some valid), Band 2: all valid
            let mut orig = vec![0u8; w * h * 3];
            for p in 0..w * h {
                orig[p * 3] = 255;
                orig[p * 3 + 1] = if p % 3 == 0 { 255 } else { ((p * 17) % 250) as u8 };
                orig[p * 3 + 2] = ((p * 29 + 5) % 250) as u8;
            }
            for horiz in [false, true] {
                let mut raw = orig.clone();
                if horiz {
                    encode_predictor2_le(&mut raw, w as u32, h as u32, 3, 1).unwrap();
                }
                for nd in [None, Some(255u8)] {
                    let (exp_buf, exp_stats) = scalar_u8_rgb3(&raw, w, h, horiz, nd);
                    let mut got_buf = raw.clone();
                    let mut av = [false; 3];
                    let mut an = [false; 3];
                    let mut mn = [255u8; 3];
                    let mut mx = [0u8; 3];
                    let mut stats = Rgb3U8Stats {
                        any_valid: &mut av,
                        any_nodata: &mut an,
                        min_u8: &mut mn,
                        max_u8: &mut mx,
                    };
                    // SAFETY: Target SIMD verified above; `got_buf.len() == w * h * 3`.
                    unsafe {
                        reconstruct_u8_rgb3_simd(&mut got_buf, w, h, horiz, nd, &mut stats);
                    }
                    assert_eq!(got_buf, exp_buf, "rgb3 SIMD w={w} horiz={horiz} nd={nd:?}");
                    for b in 0..3 {
                        let got_st = finalize_stats(
                            av[b],
                            an[b],
                            if av[b] { mn[b] as f32 } else { f32::INFINITY },
                            if av[b] { mx[b] as f32 } else { f32::NEG_INFINITY },
                        );
                        assert_stats_eq(
                            got_st,
                            exp_stats[b],
                            &format!("rgb3 SIMD stats w={w} horiz={horiz} nd={nd:?} b={b}"),
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn reconstruct_predictor2_handles_le_be_special_floats_nodata_and_all_nodata() {
        let w = 9u32;
        let h = 2u32;
        let pixels = (w * h) as usize;
        // Band 0: all nodata (-9999.0); Band 1: special floats + valid; Band 2: NaN + valid
        let mut target = vec![0.0f32; pixels * 3];
        for p in 0..pixels {
            target[p * 3] = -9999.0;
            target[p * 3 + 1] = match p {
                0 => -0.0,
                1 => f32::INFINITY,
                2 => f32::NEG_INFINITY,
                3 => f32::from_bits(1),
                4 => -9999.0,
                _ => (p as f32) * 1.5 - 5.0,
            };
            target[p * 3 + 2] = if p % 2 == 0 { f32::NAN } else { (p as f32) * 2.0 };
        }

        let mut delta_u32: Vec<u32> = target.iter().map(|v| v.to_bits()).collect();
        for row in delta_u32.chunks_exact_mut((w as usize) * 3) {
            for i in (3..row.len()).rev() {
                row[i] = row[i].wrapping_sub(row[i - 3]);
            }
        }

        for bo in [ByteOrder::Little, ByteOrder::Big] {
            let raw: Vec<u8> = delta_u32
                .iter()
                .flat_map(|v| match bo {
                    ByteOrder::Little => v.to_le_bytes(),
                    ByteOrder::Big => v.to_be_bytes(),
                })
                .collect();

            let bands = reconstruct_predictor2(&raw, w, h, 3, bo, Some(-9999.0)).unwrap();
            assert_eq!(bands.len(), 3);
            assert_stats_eq(bands[0].stats, BlockStats::ALL_NODATA, "pred2 band 0 all_nodata");
            assert!(bands[0].data.get_f32(0).is_nan());

            assert!(!bands[1].stats.all_nodata);
            assert!(!bands[1].stats.no_nodata);
            assert_eq!(bands[1].stats.min, f32::NEG_INFINITY);
            assert_eq!(bands[1].stats.max, f32::INFINITY);
            assert_eq!(bands[1].data.get_f32(0).to_bits(), (-0.0f32).to_bits());
            assert_eq!(bands[1].data.get_f32(3).to_bits(), 1u32);
            assert!(bands[1].data.get_f32(4).is_nan());

            assert!(!bands[2].stats.all_nodata);
            assert!(!bands[2].stats.no_nodata);
            assert_eq!(bands[2].stats.min, 2.0);
            assert_eq!(bands[2].stats.max, 34.0);
        }

        // Single-band all-nodata tile (exercises SIMD path on LE)
        let mut all_nd: Vec<u8> = vec![-9999.0f32; pixels]
            .into_iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        encode_predictor2_le(&mut all_nd, w, h, 1, 4).unwrap();
        let b_nd = reconstruct_predictor2(&all_nd, w, h, 1, ByteOrder::Little, Some(-9999.0)).unwrap();
        assert_stats_eq(b_nd[0].stats, BlockStats::ALL_NODATA, "pred2 1-band all_nodata");

        // NaN nodata parameter is treated as "no finite nodata" (only NaN samples are nodata)
        let b_nan_nd = reconstruct_predictor2(&all_nd, w, h, 1, ByteOrder::Little, Some(f32::NAN)).unwrap();
        assert!(!b_nan_nd[0].stats.all_nodata);
        assert!(b_nan_nd[0].stats.no_nodata);
        assert_eq!(b_nan_nd[0].stats.min, -9999.0);
        assert_eq!(b_nan_nd[0].stats.max, -9999.0);
    }

    #[test]
    fn reconstruct_u8_and_u16_ignore_non_integer_or_out_of_range_nodata_and_compute_stats() {
        // u8: 1-band and 4-band with out-of-range / fractional nodata
        let raw_u8 = vec![0u8, 10, 200, 255, 1, 2, 3, 4];
        for bad_nd in [Some(-1.0f32), Some(256.0), Some(1.5), Some(f32::NAN)] {
            let b1 = reconstruct_u8(&raw_u8, 4, 2, 1, false, bad_nd).unwrap();
            assert!(matches!(b1[0].data, BandData::U8 { nodata: None, .. }));
            assert!(b1[0].stats.no_nodata);
            assert_eq!(b1[0].stats.min, 0.0);
            assert_eq!(b1[0].stats.max, 255.0);
        }

        // u8 1-band all-nodata
        let all_zero = vec![0u8; 20];
        let b_all_nd = reconstruct_u8(&all_zero, 10, 2, 1, true, Some(0.0)).unwrap();
        assert_stats_eq(b_all_nd[0].stats, BlockStats::ALL_NODATA, "u8 1-band all_nodata");

        // u16: 1-band LE Predictor 1 fast path with nodata & all-nodata
        let vals_u16: [u16; 6] = [0, 500, 65535, 0, 1234, 42];
        let raw_u16: Vec<u8> = vals_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
        let b16 = reconstruct_u16(&raw_u16, 3, 2, 1, ByteOrder::Little, false, Some(0.0)).unwrap();
        assert!(!b16[0].stats.all_nodata);
        assert!(!b16[0].stats.no_nodata);
        assert_eq!(b16[0].stats.min, 42.0);
        assert_eq!(b16[0].stats.max, 65535.0);

        for bad_nd in [Some(-1.0f32), Some(65536.0), Some(12.25), Some(f32::NAN)] {
            let b16_bad = reconstruct_u16(&raw_u16, 3, 2, 1, ByteOrder::Little, false, bad_nd).unwrap();
            assert!(matches!(b16_bad[0].data, BandData::U16 { nodata: None, .. }));
            assert!(b16_bad[0].stats.no_nodata);
            assert_eq!(b16_bad[0].stats.min, 0.0);
            assert_eq!(b16_bad[0].stats.max, 65535.0);
        }

        // u16 2-band Big-Endian with wrapping horizontal diff and independent band stats
        let b0_vals: [u16; 4] = [65530, 5, 10, 65535];
        let b1_vals: [u16; 4] = [0, 0, 0, 0];
        let mut raw_be = Vec::new();
        for y in 0..2 {
            let mut prev = [0u16; 2];
            for x in 0..2 {
                let p = y * 2 + x;
                for (b, val) in [b0_vals[p], b1_vals[p]].into_iter().enumerate() {
                    let d = val.wrapping_sub(prev[b]);
                    raw_be.extend_from_slice(&d.to_be_bytes());
                    prev[b] = val;
                }
            }
        }
        let b16_be = reconstruct_u16(&raw_be, 2, 2, 2, ByteOrder::Big, true, Some(0.0)).unwrap();
        assert!(b16_be[0].stats.no_nodata);
        assert_eq!(b16_be[0].stats.min, 5.0);
        assert_eq!(b16_be[0].stats.max, 65535.0);
        assert_stats_eq(b16_be[1].stats, BlockStats::ALL_NODATA, "u16 BE band 1 all_nodata");
    }

    #[test]
    fn reconstruct_i8_i16_int32_int64_wrapping_le_be_and_nodata() {
        // i8 wrapping across i8::MAX -> i8::MIN with nodata = -128
        let i8_vals: [i8; 6] = [120, -128, 127, -128, -50, 50];
        let mut enc_i8: Vec<u8> = i8_vals.iter().map(|&v| v as u8).collect();
        encode_predictor2_le(&mut enc_i8, 3, 2, 1, 1).unwrap();
        let b_i8 = reconstruct_i8(&enc_i8, 3, 2, 1, true, Some(-128.0)).unwrap();
        assert_eq!(b_i8[0].data.get_f32(0), 120.0);
        assert!(b_i8[0].data.get_f32(1).is_nan());
        assert_eq!(b_i8[0].data.get_f32(2), 127.0);
        assert!(b_i8[0].data.get_f32(3).is_nan());
        assert_eq!(b_i8[0].data.get_f32(4), -50.0);
        assert_eq!(b_i8[0].data.get_f32(5), 50.0);
        assert_eq!(b_i8[0].stats.min, -50.0);
        assert_eq!(b_i8[0].stats.max, 127.0);
        assert!(!b_i8[0].stats.no_nodata);

        // i16 wrapping across i16::MIN/MAX with nodata = -32768
        let i16_vals: [i16; 4] = [32760, -32768, -100, 32767];
        let mut enc_i16: Vec<u8> = i16_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        encode_predictor2_le(&mut enc_i16, 2, 2, 1, 2).unwrap();
        let b_i16 = reconstruct_i16(&enc_i16, 2, 2, 1, ByteOrder::Little, true, Some(-32768.0)).unwrap();
        assert_eq!(b_i16[0].data.get_f32(0), 32760.0);
        assert!(b_i16[0].data.get_f32(1).is_nan());
        assert_eq!(b_i16[0].data.get_f32(2), -100.0);
        assert_eq!(b_i16[0].data.get_f32(3), 32767.0);
        assert_eq!(b_i16[0].stats.min, -100.0);
        assert_eq!(b_i16[0].stats.max, 32767.0);

        // int32 signed & unsigned with nodata
        let i32_vals: [i32; 4] = [i32::MAX, i32::MIN, -9999, 42];
        let mut enc_i32: Vec<u8> = i32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        encode_predictor2_le(&mut enc_i32, 2, 2, 1, 4).unwrap();
        let spec = ReconstructTileSpec {
            tile_w: 2,
            tile_h: 2,
            bands_in_tile: 1,
            byte_order: ByteOrder::Little,
        };
        let b_i32 = reconstruct_int32(&enc_i32, spec, true, true, Some(-9999.0)).unwrap();
        assert_eq!(b_i32[0].data.get_f64(0), f64::from(i32::MAX));
        assert_eq!(b_i32[0].data.get_f64(1), f64::from(i32::MIN));
        assert!(b_i32[0].data.get_f64(2).is_nan());
        assert_eq!(b_i32[0].data.get_f64(3), 42.0);
        assert!(!b_i32[0].stats.no_nodata);

        // int64 Big-Endian horizontal diff & all-nodata stats
        let u64_vals: [u64; 4] = [u64::MAX - 5, 10, 0, u64::MAX];
        let mut raw_u64_be = Vec::new();
        for y in 0..2 {
            let v0 = u64_vals[y * 2];
            let v1 = u64_vals[y * 2 + 1];
            raw_u64_be.extend_from_slice(&v0.to_be_bytes());
            raw_u64_be.extend_from_slice(&v1.wrapping_sub(v0).to_be_bytes());
        }
        let spec_be = ReconstructTileSpec {
            tile_w: 2,
            tile_h: 2,
            bands_in_tile: 1,
            byte_order: ByteOrder::Big,
        };
        let b_u64 = reconstruct_int64_exact(&raw_u64_be, spec_be, false, true, None, Some(0)).unwrap();
        assert_eq!(b_u64[0].data.get_u64(0), Some(u64::MAX - 5));
        assert_eq!(b_u64[0].data.get_u64(1), Some(10));
        assert_eq!(b_u64[0].data.get_u64(2), None);
        assert_eq!(b_u64[0].data.get_u64(3), Some(u64::MAX));
        assert!(!b_u64[0].stats.all_nodata);
        assert!(!b_u64[0].stats.no_nodata);

        // All-nodata i64 tile
        let nd_i64 = -42i64;
        let raw_all_nd: Vec<u8> = [nd_i64; 4].iter().flat_map(|v| v.to_le_bytes()).collect();
        let b_i64_nd = reconstruct_int64(&raw_all_nd, spec, true, false, Some(nd_i64 as f64)).unwrap();
        assert_stats_eq(b_i64_nd[0].stats, BlockStats::ALL_NODATA, "i64 all_nodata");
    }

    #[test]
    fn reconstruct_complex_int_cint16_and_cint32_nodata_and_amplitude_stats() {
        // CInt16: (3, 4) -> amp 5.0; (-99, 0) -> nodata; (-99, -99) -> nodata; (-99, 1) -> valid (amp hypot(-99, 1))
        let pairs_16: [(i16, i16); 4] = [(3, 4), (-99, 0), (-99, -99), (-99, 1)];
        for bo in [ByteOrder::Little, ByteOrder::Big] {
            for horiz in [false, true] {
                let mut raw = Vec::new();
                for y in 0..2 {
                    let mut prev = (0i16, 0i16);
                    for x in 0..2 {
                        let (r, i) = pairs_16[y * 2 + x];
                        let (dr, di) = if horiz {
                            (r.wrapping_sub(prev.0), i.wrapping_sub(prev.1))
                        } else {
                            (r, i)
                        };
                        prev = (r, i);
                        match bo {
                            ByteOrder::Little => {
                                raw.extend_from_slice(&dr.to_le_bytes());
                                raw.extend_from_slice(&di.to_le_bytes());
                            }
                            ByteOrder::Big => {
                                raw.extend_from_slice(&dr.to_be_bytes());
                                raw.extend_from_slice(&di.to_be_bytes());
                            }
                        }
                    }
                }
                let spec = ReconstructTileSpec {
                    tile_w: 2,
                    tile_h: 2,
                    bands_in_tile: 1,
                    byte_order: bo,
                };
                let bands = reconstruct_complex_int(&raw, spec, false, horiz, Some(-99.0)).unwrap();
                assert_eq!(bands[0].data.get_complex_f32(0), (3.0, 4.0));
                assert!(bands[0].data.get_complex_f32(1).0.is_nan());
                assert!(bands[0].data.get_complex_f32(2).0.is_nan());
                assert_eq!(bands[0].data.get_complex_f32(3), (-99.0, 1.0));
                assert!(!bands[0].stats.all_nodata);
                assert!(!bands[0].stats.no_nodata);
                assert_eq!(bands[0].stats.min, 5.0);
                assert!((bands[0].stats.max - (-99.0f32).hypot(1.0)).abs() < 1e-4);
            }
        }

        // CInt32: 2-band LE/BE horizontal diff with large 32-bit values
        let pairs_32: [(i32, i32); 4] = [
            (300_000, 400_000),   // p0 b0 -> amp 500_000
            (-999, 0),            // p0 b1 -> nodata
            (-600_000, 800_000),  // p1 b0 -> amp 1_000_000
            (-999, -999),         // p1 b1 -> nodata (b1 all nodata)
        ];
        for bo in [ByteOrder::Little, ByteOrder::Big] {
            let mut raw = Vec::new();
            let mut prev = [(0i32, 0i32); 2];
            for x in 0..2 {
                for b in 0..2 {
                    let (r, i) = pairs_32[x * 2 + b];
                    let dr = r.wrapping_sub(prev[b].0);
                    let di = i.wrapping_sub(prev[b].1);
                    prev[b] = (r, i);
                    match bo {
                        ByteOrder::Little => {
                            raw.extend_from_slice(&dr.to_le_bytes());
                            raw.extend_from_slice(&di.to_le_bytes());
                        }
                        ByteOrder::Big => {
                            raw.extend_from_slice(&dr.to_be_bytes());
                            raw.extend_from_slice(&di.to_be_bytes());
                        }
                    }
                }
            }
            let spec = ReconstructTileSpec {
                tile_w: 2,
                tile_h: 1,
                bands_in_tile: 2,
                byte_order: bo,
            };
            let bands = reconstruct_complex_int(&raw, spec, true, true, Some(-999.0)).unwrap();
            assert_eq!(bands.len(), 2);
            assert_eq!(bands[0].data.get_complex_f64(0), (300_000.0, 400_000.0));
            assert_eq!(bands[0].data.get_complex_f64(1), (-600_000.0, 800_000.0));
            assert!(bands[0].stats.no_nodata);
            assert_eq!(bands[0].stats.min, 500_000.0);
            assert_eq!(bands[0].stats.max, 1_000_000.0);
            assert_stats_eq(bands[1].stats, BlockStats::ALL_NODATA, "cint32 band 1 all_nodata");
        }
    }

    #[test]
    fn encode_predictor2_le_zero_dims_and_error_paths() {
        let mut empty: [u8; 0] = [];
        encode_predictor2_le(&mut empty, 0, 4, 1, 1).unwrap();
        encode_predictor2_le(&mut empty, 4, 0, 3, 2).unwrap();

        let mut buf = [0u8; 7];
        assert!(matches!(
            encode_predictor2_le(&mut buf, 2, 2, 1, 3),
            Err(CodecError::Unsupported(_))
        ));
        assert!(matches!(
            encode_predictor2_le(&mut buf, 2, 2, 1, 16),
            Err(CodecError::Unsupported(_))
        ));
        assert!(matches!(
            encode_predictor2_le(&mut buf, 2, 2, 0, 2),
            Err(CodecError::Unsupported(_))
        ));
        assert!(matches!(
            encode_predictor2_le(&mut buf, 2, 2, 1, 2),
            Err(CodecError::SizeMismatch { expected: 8, got: 7 })
        ));

        let spec = ReconstructTileSpec {
            tile_w: 2,
            tile_h: 2,
            bands_in_tile: 1,
            byte_order: ByteOrder::Little,
        };
        assert!(matches!(
            reconstruct_predictor2(&buf, 2, 2, 1, ByteOrder::Little, None),
            Err(CodecError::SizeMismatch { expected: 16, got: 7 })
        ));
        assert!(matches!(
            reconstruct_u16(&buf, 2, 2, 1, ByteOrder::Little, true, None),
            Err(CodecError::SizeMismatch { expected: 8, got: 7 })
        ));
        assert!(matches!(
            reconstruct_int64_exact(&buf, spec, true, true, None, None),
            Err(CodecError::SizeMismatch { expected: 32, got: 7 })
        ));
        assert!(matches!(
            reconstruct_complex_int(&buf, spec, false, true, None),
            Err(CodecError::SizeMismatch { expected: 16, got: 7 })
        ));
    }

    #[test]
    fn predictor2_and_predictor3_preserve_extrema_across_signaling_nan() {
        let snan = f32::from_bits(0x7f80_0001);
        let p2_vals = [-9.0f32, 1.0, 2.0, 3.0, snan, 4.0, 5.0, 6.0];
        let mut p2_raw: Vec<u8> = p2_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        encode_predictor2_le(&mut p2_raw, 8, 1, 1, 4).unwrap();
        let bands = reconstruct_predictor2(&p2_raw, 8, 1, 1, ByteOrder::Little, None).unwrap();
        assert_eq!(bands[0].stats.min, -9.0);
        assert_eq!(bands[0].stats.max, 6.0);
        assert!(!bands[0].stats.no_nodata);
        assert!(!bands[0].stats.all_nodata);

        let mut p3_vals = [1.0f32; 16];
        p3_vals[0] = -9.0;
        p3_vals[4] = snan;
        p3_vals[15] = 12.0;
        let mut p3_raw: Vec<u8> = p3_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        super::super::pred3::encode_predictor3_f32(&mut p3_raw, 16, 1, 1).unwrap();
        let bands3 = super::super::pred3::reconstruct_predictor3(&mut p3_raw, 16, 1, 1, None).unwrap();
        assert_eq!(bands3[0].stats.min, -9.0);
        assert_eq!(bands3[0].stats.max, 12.0);
        assert!(!bands3[0].stats.no_nodata);
        assert!(!bands3[0].stats.all_nodata);
    }
}
