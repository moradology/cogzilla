//! Predictor 2 (horizontal differencing) decoders, integer reconstructors, and forward encoders.

use super::{F32StatsToken, deltiff_p2_decode_in_place, map_deltiff_err};
use crate::ByteOrder;

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
use super::{
    BandStatAcc, check_complex_f32, check_complex_f64, check_val, check_val_f64, finalize_stats,
    validate_tile_buf,
};
use crate::CodecError;
use crate::slab::{AlignedF32Slab, BandData, DecodedBand};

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

    #[cfg(target_endian = "little")]
    if bands_in_tile == 1 && byte_order == ByteOrder::Little {
        let mut slab = AlignedF32Slab::new_uninit(pixels);
        let mut acc = BandStatAcc::<f32>::EMPTY;
        if pixels > 0 {
            let row_bytes = w * 4;
            let row_layout = deltiff::Layout::new(w, 1, 1).map_err(map_deltiff_err)?;
            let codec = deltiff::predictor2::RowCodec::new(
                row_layout,
                deltiff::SampleWidth::Four,
                deltiff::ByteOrder::Little,
            );
            let stats_tok = F32StatsToken::detect();
            for y in 0..h {
                let dst_row = &mut slab[y * w..(y + 1) * w];
                // SAFETY: `dst_row` owns `w` writable `f32` elements (`row_bytes` bytes),
                // fully initialized from `raw` before being read as `f32`.
                let dst_bytes = unsafe {
                    std::slice::from_raw_parts_mut(dst_row.as_mut_ptr().cast::<u8>(), row_bytes)
                };
                dst_bytes.copy_from_slice(&raw[y * row_bytes..(y + 1) * row_bytes]);
                codec
                    .decode_row_in_place(dst_bytes)
                    .map_err(map_deltiff_err)?;
                stats_tok.normalize_row(dst_row, finite_nodata, &mut acc);
            }
        }
        return Ok(vec![DecodedBand {
            data: BandData::F32(slab),
            width: tile_w,
            height: tile_h,
            stats: acc.finalize(),
        }]);
    }

    let mut slabs: Vec<AlignedF32Slab> = (0..bands_in_tile)
        .map(|_| AlignedF32Slab::new_uninit(pixels))
        .collect();
    let mut stats = vec![BandStatAcc::<f32>::EMPTY; bands_in_tile];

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
                stats[b].record(v, is_nd);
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
            stats: stats[b].finalize(),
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
    let _ = (w, h, row_bytes);

    #[cfg(target_endian = "little")]
    if bands_in_tile == 1 && byte_order == ByteOrder::Little && horizontal_diff {
        let mut data = vec![0u16; pixels].into_boxed_slice();
        let mut any_valid = false;
        let mut any_nodata = false;
        let mut min_u = u16::MAX;
        let mut max_u = u16::MIN;
        if pixels > 0 {
            let row_layout = deltiff::Layout::new(w, 1, 1).map_err(map_deltiff_err)?;
            let codec = deltiff::predictor2::RowCodec::new(
                row_layout,
                deltiff::SampleWidth::Two,
                deltiff::ByteOrder::Little,
            );
            for y in 0..h {
                let dst_row = &mut data[y * w..(y + 1) * w];
                // SAFETY: `dst_row` owns `w` initialized `u16` elements (`row_bytes` bytes).
                let dst_bytes = unsafe {
                    std::slice::from_raw_parts_mut(dst_row.as_mut_ptr().cast::<u8>(), row_bytes)
                };
                dst_bytes.copy_from_slice(&raw[y * row_bytes..(y + 1) * row_bytes]);
                codec
                    .decode_row_in_place(dst_bytes)
                    .map_err(map_deltiff_err)?;
                if let Some(nd) = nd_u16 {
                    for &v in dst_row.iter() {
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
                    any_valid = true;
                    for &v in dst_row.iter() {
                        if v < min_u {
                            min_u = v;
                        }
                        if v > max_u {
                            max_u = v;
                        }
                    }
                }
            }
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
    let mut stats = vec![BandStatAcc::new(init_min, init_max); bands_in_tile];

    for y in 0..h {
        let row_off = y * w;
        // Band-outer per row: stats stay in registers; per-band sample order is unchanged.
        for (b, (slab, stat)) in slabs.iter_mut().zip(stats.iter_mut()).enumerate() {
            let dst = &mut slab[row_off..row_off + w];
            let mut s = *stat;
            let mut acc = T::default();
            for (x, out) in dst.iter_mut().enumerate() {
                let sample = read_sample(raw, (row_off + x) * bands_in_tile + b);
                let val = if horizontal_diff {
                    acc = wrapping_add(acc, sample);
                    acc
                } else {
                    sample
                };
                *out = val;
                s.record(val, nd == Some(val));
            }
            *stat = s;
        }
    }

    slabs
        .into_iter()
        .zip(stats)
        .map(|(data, s)| DecodedBand {
            data: into_band(data, nd),
            width: tile_w,
            height: tile_h,
            stats: finalize_stats(
                s.any_valid,
                s.any_nodata,
                if s.any_valid {
                    to_f32(s.min)
                } else {
                    f32::INFINITY
                },
                if s.any_valid {
                    to_f32(s.max)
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

    for y in 0..h {
        let row_off = y * w;
        // Band-outer per row: stats stay in registers; per-band sample order is unchanged.
        for (b, (slab, stat)) in slabs.iter_mut().zip(stats.iter_mut()).enumerate() {
            let dst = &mut slab[row_off..row_off + w];
            let mut s = *stat;
            let mut acc = T::default();
            for (x, out) in dst.iter_mut().enumerate() {
                let sample = read_sample(raw, (row_off + x) * bands_in_tile + b);
                let val = if horizontal_diff {
                    acc = wrapping_add(acc, sample);
                    acc
                } else {
                    sample
                };
                *out = convert_and_record(val, &mut s);
            }
            *stat = s;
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
        |bits| {
            if signed {
                (bits as i32) as f64
            } else {
                bits as f64
            }
        },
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
    let mut stats = vec![BandStatAcc::new(init_min, init_max); bands_in_tile];

    for row in 0..h {
        let row_px = row * w;
        // Band-outer per row: stats stay in registers; per-band sample order is unchanged.
        for (b, (slab, stat)) in datas.iter_mut().zip(stats.iter_mut()).enumerate() {
            let dst = &mut slab[row_px..row_px + w];
            let mut s = *stat;
            let mut acc = 0u64;
            for (col, out) in dst.iter_mut().enumerate() {
                let chunk = chunks[(row_px + col) * bands_in_tile + b];
                let raw_u64 = match byte_order {
                    ByteOrder::Little => u64::from_le_bytes(chunk),
                    ByteOrder::Big => u64::from_be_bytes(chunk),
                };
                let bits = if horizontal_diff {
                    acc = acc.wrapping_add(raw_u64);
                    acc
                } else {
                    raw_u64
                };
                let v = from_bits(bits);
                *out = v;
                s.record(v, nodata == Some(v));
            }
            *stat = s;
        }
    }

    datas
        .into_iter()
        .zip(stats)
        .map(|(data, s)| DecodedBand {
            data: into_band(data.into_boxed_slice(), nodata),
            width: tile_w,
            height: tile_h,
            stats: crate::slab::BlockStats {
                all_nodata: !s.any_valid,
                no_nodata: !s.any_nodata,
                min: if s.any_valid {
                    to_stat_f32(s.min)
                } else {
                    f32::NAN
                },
                max: if s.any_valid {
                    to_stat_f32(s.max)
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
fn reconstruct_complex_int_impl<T: Copy + Default, F: Copy, S: std::ops::DerefMut<Target = [F]>>(
    raw_len: usize,
    tile: super::ReconstructTileSpec,
    bytes_per_complex: usize,
    horizontal_diff: bool,
    new_slab: impl Fn(usize) -> S,
    empty_stat: BandStatAcc<F>,
    read_word: impl Fn(usize) -> T,
    wrapping_add: impl Fn(T, T) -> T,
    check: impl Fn(T, &mut BandStatAcc<F>) -> (F, F),
    into_band: impl Fn(S, S) -> BandData,
    finalize: impl Fn(BandStatAcc<F>) -> crate::slab::BlockStats,
) -> Result<Vec<DecodedBand>, CodecError> {
    let super::ReconstructTileSpec {
        tile_w,
        tile_h,
        bands_in_tile,
        ..
    } = tile;
    let pixel_bytes =
        bands_in_tile
            .checked_mul(bytes_per_complex)
            .ok_or(CodecError::SizeMismatch {
                expected: usize::MAX,
                got: raw_len,
            })?;
    let (pixels, _, _) = validate_tile_buf(raw_len, tile_w, tile_h, 1, pixel_bytes)?;
    let w = tile_w as usize;
    let h = tile_h as usize;
    let mut re_slabs: Vec<S> = (0..bands_in_tile).map(|_| new_slab(pixels)).collect();
    let mut im_slabs: Vec<S> = (0..bands_in_tile).map(|_| new_slab(pixels)).collect();
    let mut stats = vec![empty_stat; bands_in_tile];
    let mut acc = vec![T::default(); bands_in_tile];

    for y in 0..h {
        if horizontal_diff {
            acc.fill(T::default());
        }
        let row_off = y * w;
        for x in 0..w {
            for b in 0..bands_in_tile {
                let mut word = read_word((row_off + x) * bands_in_tile + b);
                if horizontal_diff {
                    word = wrapping_add(acc[b], word);
                    acc[b] = word;
                }
                let (re_v, im_v) = check(word, &mut stats[b]);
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
/// `CInt32` when `is_i32` -> `ComplexF64`) across Predictor 1 (`None`) and packed-word
/// Predictor 2 (`HorizontalInt`, stride `bands_in_tile`).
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
        let (chunks, _) = raw.as_chunks::<4>();
        reconstruct_complex_int_impl(
            raw.len(),
            tile,
            4,
            horizontal_diff,
            AlignedF32Slab::new_uninit,
            BandStatAcc::<f32>::EMPTY,
            |idx| u32::from_le_bytes(super::complex_le_bytes(chunks[idx], bo, horizontal_diff)),
            u32::wrapping_add,
            |word, s| {
                check_complex_f32(
                    f32::from(word as i16),
                    f32::from((word >> 16) as i16),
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
        let (chunks, _) = raw.as_chunks::<8>();
        reconstruct_complex_int_impl(
            raw.len(),
            tile,
            8,
            horizontal_diff,
            |n| vec![0.0f64; n],
            BandStatAcc::<f64>::EMPTY,
            |idx| u64::from_le_bytes(super::complex_le_bytes(chunks[idx], bo, horizontal_diff)),
            u64::wrapping_add,
            |word, s| {
                check_complex_f64(
                    f64::from(word as i32),
                    f64::from((word >> 32) as i32),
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
    // Zero-deinterleave fast path for chunky 3-band uint8 COGs (Sentinel-2 TCI, NAIP, JPEG/WebP RGB):
    // allocate a single shared Arc<[u8]> directly (undoing horizontal differencing in-place via
    // Arc::get_mut when enabled), eliminating a redundant 768 KiB Vec<u8> -> Arc<[u8]> copy!
    if bands_in_tile == 3 {
        let mut rgb: std::sync::Arc<[u8]> = std::sync::Arc::from(&raw[..pixels * 3]);
        let mut any_valid = [false; 3];
        let mut any_nodata = [false; 3];
        let mut min_u8 = [255u8; 3];
        let mut max_u8 = [0u8; 3];

        if horizontal_diff && let Some(slice) = std::sync::Arc::get_mut(&mut rgb) {
            deltiff_p2_decode_in_place(slice, tile_w, tile_h, 3, deltiff::SampleWidth::One, false)?;
        }
        {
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
            deltiff_p2_decode_in_place(
                &mut data,
                tile_w,
                tile_h,
                1,
                deltiff::SampleWidth::One,
                false,
            )?;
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
// Forward Predictor 2 encoder (delegated to `deltiff`)
// ============================================================================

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
        other => CodecError::Unsupported(format!("encode_predictor2_le: {other}")),
    };
    let width = deltiff::SampleWidth::try_from(bytes_per_sample).map_err(map_err)?;
    let layout =
        deltiff::Layout::new(tile_w as usize, tile_h as usize, bands_in_tile).map_err(map_err)?;
    deltiff::predictor2::encode_in_place(buf, layout, width, deltiff::ByteOrder::Little)
        .map_err(map_err)
}

#[cfg(test)]
mod tests;
