//! Predictor 2 (horizontal differencing) decoders, integer reconstructors, and forward encoders.

use super::{
    BandStatAcc, ReconstructTileSpec, complex_le_bytes, deltiff_p2_decode_in_place,
    finalize_deltiff_stats, finalize_stats, map_deltiff_err, map_deltiff_err_at, read_word,
    reconstruct_complex_words, reconstruct_words, validate_tile_buf,
};
use crate::ByteOrder;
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

    if bands_in_tile == 1 && byte_order == ByteOrder::Little {
        let mut slab = AlignedF32Slab::new_uninit(pixels);
        let layout = deltiff::Layout::new(w, h, 1).map_err(map_deltiff_err)?;
        let stats = deltiff::stats::decode_predictor2(
            raw,
            layout,
            slab.as_mut_slice(),
            deltiff::ByteOrder::Little,
            finite_nodata,
        )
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
    reconstruct_words(
        raw,
        tile,
        true,
        finite_nodata,
        |bytes| read_word!(u32, bytes, byte_order),
        u32::wrapping_add,
        f32::from_bits,
    )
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
            let codec = deltiff::Predictor2::new(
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
            stats: finalize_stats(any_valid, any_nodata, min_u as f32, max_u as f32),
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
            stats: finalize_stats(any_valid, any_nodata, min_u as f32, max_u as f32),
        }]);
    }

    // General path (Predictor 1, Big-Endian, or multi-band chunky u16) -> compact U16
    Ok(reconstruct_compact_int(
        raw,
        tile_w,
        tile_h,
        bands_in_tile,
        horizontal_diff,
        nd_u16,
        u16::MAX,
        u16::MIN,
        |bytes| read_word!(u16, bytes, byte_order),
        u16::wrapping_add,
        |v| v as f32,
        |data, nodata| BandData::U16 { data, nodata },
    ))
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn reconstruct_compact_int<const N: usize, T: Copy + Default + Ord>(
    raw: &[u8],
    tile_w: u32,
    tile_h: u32,
    bands_in_tile: usize,
    horizontal_diff: bool,
    nd: Option<T>,
    init_min: T,
    init_max: T,
    from_bytes: impl Fn([u8; N]) -> T,
    wrapping_add: impl Fn(T, T) -> T,
    to_f32: impl Fn(T) -> f32,
    into_band: impl Fn(Box<[T]>, Option<T>) -> BandData,
) -> Vec<DecodedBand> {
    let w = tile_w as usize;
    let h = tile_h as usize;
    let samples_per_row = w * bands_in_tile;
    let (samples, _) = raw.as_chunks::<N>();
    let mut slabs: Vec<Box<[T]>> = (0..bands_in_tile)
        .map(|_| vec![T::default(); w * h].into_boxed_slice())
        .collect();
    let mut stats = vec![BandStatAcc::new(init_min, init_max); bands_in_tile];

    for y in 0..h {
        let row = &samples[y * samples_per_row..(y + 1) * samples_per_row];
        // Band-outer per row: stats stay in registers; per-band sample order is unchanged.
        for (b, (slab, stat)) in slabs.iter_mut().zip(stats.iter_mut()).enumerate() {
            let dst = &mut slab[y * w..(y + 1) * w];
            let mut s = *stat;
            let mut acc = T::default();
            for (out, pixel) in dst.iter_mut().zip(row.chunks_exact(bands_in_tile)) {
                let sample = from_bytes(pixel[b]);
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
            stats: finalize_stats(s.any_valid, s.any_nodata, to_f32(s.min), to_f32(s.max)),
        })
        .collect()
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
    let tile = ReconstructTileSpec {
        tile_w,
        tile_h,
        bands_in_tile,
        byte_order,
    };
    macro_rules! words {
        ($from_bytes:expr) => {
            reconstruct_words(
                raw,
                tile,
                horizontal_diff,
                nodata.filter(|v| !v.is_nan()),
                $from_bytes,
                i16::wrapping_add,
                f32::from,
            )
        };
    }
    // One loop per byte order: a swap chosen inside the shared loop costs 8% on big-endian tiles.
    match byte_order {
        ByteOrder::Little => words!(i16::from_le_bytes),
        ByteOrder::Big => words!(i16::from_be_bytes),
    }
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
    let tile = ReconstructTileSpec {
        tile_w,
        tile_h,
        bands_in_tile,
        byte_order: ByteOrder::Little,
    };
    reconstruct_words(
        raw,
        tile,
        horizontal_diff,
        nodata.filter(|v| !v.is_nan()),
        i8::from_le_bytes,
        i8::wrapping_add,
        f32::from,
    )
}

/// Reconstruct `uint32` or `int32` Predictor 1 or Predictor 2 -> `BandData::F64`.
pub fn reconstruct_int32(
    raw: &[u8],
    tile: ReconstructTileSpec,
    signed: bool,
    horizontal_diff: bool,
    nodata: Option<f64>,
) -> Result<Vec<DecodedBand>, CodecError> {
    reconstruct_words(
        raw,
        tile,
        horizontal_diff,
        nodata.filter(|v| !v.is_nan()),
        |bytes| read_word!(u32, bytes, tile.byte_order),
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
    tile: ReconstructTileSpec,
    signed: bool,
    horizontal_diff: bool,
    nodata_i64: Option<i64>,
    nodata_u64: Option<u64>,
) -> Result<Vec<DecodedBand>, CodecError> {
    let ReconstructTileSpec {
        tile_w,
        tile_h,
        bands_in_tile,
        byte_order,
    } = tile;
    validate_tile_buf(raw.len(), tile_w, tile_h, bands_in_tile, 8)?;
    macro_rules! exact_bands {
        ($t:ident, $variant:ident, $nodata:expr) => {
            reconstruct_compact_int(
                raw,
                tile_w,
                tile_h,
                bands_in_tile,
                horizontal_diff,
                $nodata,
                $t::MAX,
                $t::MIN,
                |bytes| read_word!($t, bytes, byte_order),
                $t::wrapping_add,
                |v| (v as f32).clamp(f32::MIN, f32::MAX),
                |data, nodata| BandData::$variant {
                    data,
                    nodata,
                    valid: None,
                },
            )
        };
    }
    Ok(if signed {
        exact_bands!(i64, I64, nodata_i64)
    } else {
        exact_bands!(u64, U64, nodata_u64)
    })
}

/// Reconstruct 64-bit unsigned (`Uint64`) or signed (`Int64`) integer tiles into exact
/// `BandData::U64` / `BandData::I64`, supporting both `Predictor::None` and
/// `Predictor::HorizontalInt`.
pub fn reconstruct_int64(
    raw: &[u8],
    tile: ReconstructTileSpec,
    signed: bool,
    horizontal_diff: bool,
    nodata: Option<f64>,
) -> Result<Vec<DecodedBand>, CodecError> {
    let nodata_i64 = nodata.and_then(cogzilla_raster::exact_i64_from_f64);
    let nodata_u64 = nodata.and_then(cogzilla_raster::exact_u64_from_f64);
    reconstruct_int64_exact(raw, tile, signed, horizontal_diff, nodata_i64, nodata_u64)
}

/// Reconstruct complex signed integer tiles (`CInt16` when `!is_i32` -> `ComplexF32`,
/// `CInt32` when `is_i32` -> `ComplexF64`) across Predictor 1 (`None`) and packed-word
/// Predictor 2 (`HorizontalInt`, stride `bands_in_tile`).
pub fn reconstruct_complex_int(
    raw: &[u8],
    tile: ReconstructTileSpec,
    is_i32: bool,
    horizontal_diff: bool,
    nodata_f64: Option<f64>,
) -> Result<Vec<DecodedBand>, CodecError> {
    let bo = tile.byte_order;
    let nd = nodata_f64.filter(|v| !v.is_nan());
    if is_i32 {
        reconstruct_complex_words(
            raw,
            tile,
            horizontal_diff,
            nd,
            false,
            |bytes| u64::from_le_bytes(complex_le_bytes(bytes, bo, horizontal_diff)),
            u64::wrapping_add,
            |word| (f64::from(word as i32), f64::from((word >> 32) as i32)),
        )
    } else {
        reconstruct_complex_words(
            raw,
            tile,
            horizontal_diff,
            nd.map(|v| v as f32),
            false,
            |bytes| u32::from_le_bytes(complex_le_bytes(bytes, bo, horizontal_diff)),
            u32::wrapping_add,
            |word| (f32::from(word as i16), f32::from((word >> 16) as i16)),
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
                        min_u8[bi] as f32,
                        max_u8[bi] as f32,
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
            stats: finalize_stats(any_valid, any_nodata, min_u as f32, max_u as f32),
        }]);
    }

    Ok(reconstruct_compact_int(
        raw,
        tile_w,
        tile_h,
        bands_in_tile,
        horizontal_diff,
        nd_u8,
        u8::MAX,
        u8::MIN,
        u8::from_le_bytes,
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
/// `bytes_per_sample` must be `1`, `2`, `4`, `8`, or `16`, and `bands_in_tile` is the sample
/// stride within each scanline (`samples_per_pixel` for Chunky, `1` for Planar).
pub fn encode_predictor2_le(
    buf: &mut [u8],
    tile_w: u32,
    tile_h: u32,
    bands_in_tile: usize,
    bytes_per_sample: usize,
) -> Result<(), CodecError> {
    let buf_len = buf.len();
    let map_err = |e| map_deltiff_err_at(e, buf_len, "encode_predictor2_le: ");
    let width = deltiff::SampleWidth::try_from(bytes_per_sample).map_err(map_err)?;
    let layout =
        deltiff::Layout::new(tile_w as usize, tile_h as usize, bands_in_tile).map_err(map_err)?;
    deltiff::Predictor2::new(layout, width, deltiff::ByteOrder::Little)
        .encode_in_place(buf)
        .map_err(map_err)
}

#[cfg(test)]
mod tests;
