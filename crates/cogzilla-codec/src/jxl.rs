//! Pure-Rust JPEG-XL tile decompression via `jxl-oxide` (`COMPRESSION_JXL = 50002 / 52546`).

#![forbid(unsafe_code)]

use cogzilla_raster::SampleType;
use jxl_oxide::image::{BitDepth, ExtraChannelType};
use jxl_oxide::{AllocTracker, InitializeResult, JxlImage, JxlThreadPool};
use jxl_render::ImageBuffer;

use crate::predictor::{finalize_stats, f16_to_f32, quantize_f16_nodata};
use crate::slab::{AlignedF32Slab, BandData, DecodedBand};
use crate::{BlockLayout, CodecError, MAX_DECODED_TILE_BYTES};

/// Upper bound on `feed_bytes` loop iterations per tile so a hostile or stalled
/// codestream cannot spin a worker thread even if the parser makes minimal progress.
const MAX_JXL_FEED_ITERS: usize = 65_536;

/// Map a `jxl-oxide` error to `CodecError::Unsupported` (501) for unsupported profiles/CMS
/// gaps or `CodecError::Jxl` (502) for truncated or corrupt bitstreams.
fn classify_jxl_error(err: &(dyn std::error::Error + 'static)) -> CodecError {
    let msg = err.to_string();
    let lower = msg.to_ascii_lowercase();
    if lower.contains("not supported")
        || lower.contains("unsupported")
        || lower.contains("color management system is not available")
    {
        CodecError::Unsupported(format!("JPEG-XL feature unsupported: {msg}"))
    } else {
        CodecError::Jxl(msg)
    }
}

/// Convert a modular integer-stored JXL float sample into IEEE-754 `f32`, properly handling
/// zeros, subnormals, infinities, and NaNs across binary16 (`16/5`), binary32 (`32/8`),
/// and custom JXL `FloatSample` configurations.
#[inline]
fn decode_jxl_float_sample(raw: i32, bits_per_sample: u32, exp_bits: u32) -> f32 {
    let raw_u = raw as u32;
    if exp_bits == 8 {
        // Same exponent bias as binary32, including exponent zero for subnormals.
        return f32::from_bits(raw_u << (32 - bits_per_sample));
    }
    if bits_per_sample == 16 && exp_bits == 5 {
        return f16_to_f32((raw_u & 0xFFFF) as u16);
    }
    let sign_shift = bits_per_sample.saturating_sub(1);
    let mant_bits = bits_per_sample.saturating_sub(exp_bits + 1);
    let mant_mask = if mant_bits >= 32 { u32::MAX } else { (1u32 << mant_bits) - 1 };
    let exp_mask = (1u32 << exp_bits) - 1;
    let sign = (raw_u >> sign_shift) & 1;
    let exp = (raw_u >> mant_bits) & exp_mask;
    let mant = raw_u & mant_mask;
    let bias = (1i32 << (exp_bits - 1)) - 1;

    let bits32 = if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
            // Normalize subnormal into binary32
            let mut m = mant;
            let mut e32 = 127i32 - bias + 1;
            let leading = 1u32 << mant_bits;
            while (m & leading) == 0 {
                m <<= 1;
                e32 -= 1;
            }
            m &= mant_mask;
            let mant32 = if mant_bits <= 23 {
                m << (23 - mant_bits)
            } else {
                m >> (mant_bits - 23)
            };
            if e32 <= 0 {
                sign << 31
            } else {
                (sign << 31) | ((e32 as u32) << 23) | mant32
            }
        }
    } else if exp == exp_mask {
        let mant32 = if mant_bits <= 23 {
            mant << (23 - mant_bits)
        } else {
            mant >> (mant_bits - 23)
        };
        (sign << 31) | 0x7F80_0000 | mant32
    } else {
        let e32 = (exp as i32) - bias + 127;
        if e32 >= 255 {
            (sign << 31) | 0x7F80_0000
        } else if e32 <= 0 {
            sign << 31
        } else {
            let mant32 = if mant_bits <= 23 {
                mant << (23 - mant_bits)
            } else {
                mant >> (mant_bits - 23)
            };
            (sign << 31) | ((e32 as u32) << 23) | mant32
        }
    };
    f32::from_bits(bits32)
}

/// Decode a single JPEG-XL TIFF tile (bare codestream or ISOBMFF container) directly into
/// compact planar [`DecodedBand`]s, bypassing TIFF byte-stream predictors and sub-byte unpacking.
pub(crate) fn decode_jxl_tile(
    compressed: &[u8],
    ifd: &BlockLayout,
    tile_h: u32,
    bands_in_tile: usize,
    nodata: Option<f32>,
) -> Result<Vec<DecodedBand>, CodecError> {
    if !matches!(
        ifd.sample_type,
        SampleType::Uint8
            | SampleType::Uint12
            | SampleType::Uint16
            | SampleType::Float16
            | SampleType::Float32
    ) {
        return Err(CodecError::Unsupported(format!(
            "JPEG-XL does not support sample type {:?}",
            ifd.sample_type
        )));
    }
    if compressed.is_empty() {
        return Err(CodecError::Jxl("empty JPEG-XL tile payload".into()));
    }

    let tracker = AllocTracker::with_limit(MAX_DECODED_TILE_BYTES.saturating_mul(2));
    let mut uninit = JxlImage::builder()
        .pool(JxlThreadPool::none())
        .alloc_tracker(tracker)
        .build_uninit();

    let mut rest = compressed;
    let mut init_iters = 0usize;
    let mut image = loop {
        init_iters += 1;
        if init_iters > MAX_JXL_FEED_ITERS {
            return Err(CodecError::Jxl(
                "JPEG-XL header initialization exceeded iteration limit".into(),
            ));
        }
        let consumed = uninit
            .feed_bytes(rest)
            .map_err(|e| classify_jxl_error(&*e))?;
        rest = rest.get(consumed..).ok_or_else(|| {
            CodecError::Jxl("JPEG-XL decoder reported consumed bytes past end of tile".into())
        })?;
        match uninit.try_init().map_err(|e| classify_jxl_error(&*e))? {
            InitializeResult::NeedMoreData(next) => {
                if rest.is_empty() {
                    return Err(CodecError::Jxl("truncated JPEG-XL header".into()));
                }
                if consumed == 0 {
                    return Err(CodecError::Jxl(
                        "JPEG-XL decoder stalled during header initialization".into(),
                    ));
                }
                uninit = next;
            }
            InitializeResult::Initialized(img) => break img,
        }
    };

    // Pre-decode header DoS & compatibility guards.
    let (jxl_w, jxl_h, color_bd, ec_bds) = {
        let hdr = image.image_header();
        let meta = &hdr.metadata;
        if meta.orientation != 1 {
            return Err(CodecError::Unsupported(format!(
                "non-identity JPEG-XL orientation {} is unsupported",
                meta.orientation
            )));
        }
        let is_cmyk = image.pixel_format().has_black()
            || meta
                .ec_info
                .iter()
                .any(|ec| matches!(ec.ty, ExtraChannelType::Black));
        if is_cmyk {
            return Err(CodecError::Unsupported(
                "CMYK JPEG-XL tiles are not supported".into(),
            ));
        }

        let w = hdr.size.width;
        let h = hdr.size.height;
        if w == 0 || h == 0 || w > ifd.tile_width || h > tile_h {
            return Err(CodecError::Jxl(format!(
                "JPEG-XL dimensions {w}x{h} do not fit tile {}x{tile_h}",
                ifd.tile_width
            )));
        }
        let color_ch = if meta.grayscale() { 1usize } else { 3usize };
        let total_ch = color_ch.saturating_add(meta.ec_info.len());
        if total_ch < bands_in_tile {
            return Err(CodecError::Jxl(format!(
                "JPEG-XL stream has {total_ch} channels, expected at least {bands_in_tile}"
            )));
        }
        let max_bytes = (w as usize)
            .checked_mul(h as usize)
            .and_then(|px| px.checked_mul(bands_in_tile))
            .and_then(|s| s.checked_mul(crate::decoded_bytes_per_sample(ifd.sample_type)))
            .filter(|&b| b > 0 && b <= MAX_DECODED_TILE_BYTES);
        if max_bytes.is_none() {
            return Err(CodecError::SizeMismatch {
                expected: MAX_DECODED_TILE_BYTES,
                got: compressed.len(),
            });
        }
        let ec_bds: Vec<BitDepth> = meta.ec_info.iter().map(|ec| ec.bit_depth).collect();
        (w, h, meta.bit_depth, ec_bds)
    };

    let mut feed_iters = 0usize;
    while !rest.is_empty() && !image.is_loading_done() {
        feed_iters += 1;
        if feed_iters > MAX_JXL_FEED_ITERS {
            return Err(CodecError::Jxl(
                "JPEG-XL frame decode exceeded iteration limit".into(),
            ));
        }
        let consumed = image
            .feed_bytes(rest)
            .map_err(|e| classify_jxl_error(&*e))?;
        rest = rest.get(consumed..).ok_or_else(|| {
            CodecError::Jxl("JPEG-XL decoder reported consumed bytes past end of tile".into())
        })?;
        if consumed == 0 {
            return Err(CodecError::Jxl(
                "JPEG-XL decoder stalled before consuming tile bytes".into(),
            ));
        }
    }
    image.finalize().map_err(|e| classify_jxl_error(&*e))?;

    let keyframes = image.num_loaded_keyframes();
    if keyframes == 0 || !image.is_loading_done() {
        return Err(CodecError::Jxl("truncated JPEG-XL frame data".into()));
    }
    if keyframes > 1 {
        return Err(CodecError::Unsupported(
            "animated multi-keyframe JPEG-XL TIFF tiles are not supported".into(),
        ));
    }

    let render = image.render_frame(0).map_err(|e| classify_jxl_error(&*e))?;
    let color_bufs = render.color_channels();
    let (_, extra_bufs) = render.extra_channels();

    let mut channels = Vec::with_capacity(color_bufs.len() + extra_bufs.len());
    for buf in color_bufs {
        channels.push((buf, color_bd));
    }
    for (idx, buf) in extra_bufs.iter().enumerate() {
        let bd = ec_bds.get(idx).copied().unwrap_or(color_bd);
        channels.push((buf, bd));
    }
    if channels.len() < bands_in_tile {
        return Err(CodecError::Jxl(format!(
            "rendered JPEG-XL frame has {} channels, expected at least {bands_in_tile}",
            channels.len()
        )));
    }

    let dst_w = ifd.tile_width as usize;
    let dst_h = tile_h as usize;
    let copy_w = (jxl_w as usize).min(dst_w);
    let copy_h = (jxl_h as usize).min(dst_h);

    let mut out = Vec::with_capacity(bands_in_tile);
    for (buf, bd) in channels.into_iter().take(bands_in_tile) {
        out.push(extract_band(
            buf,
            bd,
            ifd.sample_type,
            ifd.tile_width,
            tile_h,
            copy_w,
            copy_h,
            nodata,
        )?);
    }
    Ok(out)
}

#[inline]
fn grid_sample_i32(buf: &ImageBuffer, x: usize, y: usize, bd: BitDepth) -> i32 {
    match buf {
        ImageBuffer::I16(g) => g.buf()[y * g.width() + x] as i32,
        ImageBuffer::I32(g) => g.buf()[y * g.width() + x],
        ImageBuffer::F32(g) => {
            let max_i = match bd {
                BitDepth::IntegerSample { bits_per_sample } => {
                    ((1i64 << bits_per_sample) - 1) as f32
                }
                BitDepth::FloatSample { .. } => 1.0,
            };
            (g.buf()[y * g.width() + x] * max_i + 0.5).round() as i32
        }
    }
}

#[inline]
fn grid_sample_f32(buf: &ImageBuffer, x: usize, y: usize, bd: BitDepth) -> f32 {
    match buf {
        ImageBuffer::F32(g) => g.buf()[y * g.width() + x],
        ImageBuffer::I16(g) => {
            let raw = g.buf()[y * g.width() + x] as i32;
            match bd {
                BitDepth::FloatSample {
                    bits_per_sample,
                    exp_bits,
                } => decode_jxl_float_sample(raw, bits_per_sample, exp_bits),
                BitDepth::IntegerSample { .. } => bd.parse_integer_sample(raw),
            }
        }
        ImageBuffer::I32(g) => {
            let raw = g.buf()[y * g.width() + x];
            match bd {
                BitDepth::FloatSample {
                    bits_per_sample,
                    exp_bits,
                } => decode_jxl_float_sample(raw, bits_per_sample, exp_bits),
                BitDepth::IntegerSample { .. } => bd.parse_integer_sample(raw),
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn extract_band(
    buf: &ImageBuffer,
    bd: BitDepth,
    sample_type: SampleType,
    tile_w: u32,
    tile_h: u32,
    copy_w: usize,
    copy_h: usize,
    nodata: Option<f32>,
) -> Result<DecodedBand, CodecError> {
    let dst_w = tile_w as usize;
    let dst_h = tile_h as usize;
    let pixels = dst_w * dst_h;
    if buf.width() < copy_w || buf.height() < copy_h {
        return Err(CodecError::Jxl(format!(
            "JPEG-XL channel plane {}x{} smaller than expected {copy_w}x{copy_h}",
            buf.width(),
            buf.height()
        )));
    }

    match sample_type {
        SampleType::Uint8 => {
            let nd_u8 = nodata.and_then(|nd| {
                (nd.is_finite() && (0.0..=255.0).contains(&nd) && (nd as u8) as f32 == nd)
                    .then_some(nd as u8)
            });
            let mut data = vec![0u8; pixels];
            let mut any_valid = false;
            let mut any_nodata = false;
            let mut mn = 255u8;
            let mut mx = 0u8;

            for y in 0..copy_h {
                let row_off = y * dst_w;
                for x in 0..copy_w {
                    let v = match buf {
                        ImageBuffer::I16(_) | ImageBuffer::I32(_) => {
                            let s = grid_sample_i32(buf, x, y, bd);
                            match bd {
                                BitDepth::IntegerSample { bits_per_sample }
                                    if bits_per_sample <= 8 =>
                                {
                                    s.clamp(0, 255) as u8
                                }
                                BitDepth::IntegerSample { bits_per_sample } => {
                                    let shift = bits_per_sample - 8;
                                    (s >> shift).clamp(0, 255) as u8
                                }
                                BitDepth::FloatSample { .. } => {
                                    (grid_sample_f32(buf, x, y, bd) * 255.0 + 0.5)
                                        .clamp(0.0, 255.0) as u8
                                }
                            }
                        }
                        ImageBuffer::F32(g) => {
                            (g.buf()[y * g.width() + x] * 255.0 + 0.5).clamp(0.0, 255.0) as u8
                        }
                    };
                    data[row_off + x] = v;
                    if nd_u8 == Some(v) {
                        any_nodata = true;
                    } else {
                        any_valid = true;
                        mn = mn.min(v);
                        mx = mx.max(v);
                    }
                }
            }
            if copy_w < dst_w || copy_h < dst_h {
                if nd_u8 == Some(0) {
                    any_nodata = true;
                } else {
                    any_valid = true;
                    mn = 0;
                }
            }
            let stats = finalize_stats(any_valid, any_nodata, mn as f32, mx as f32);
            Ok(DecodedBand {
                data: BandData::U8 {
                    data: data.into_boxed_slice(),
                    nodata: nd_u8,
                },
                width: tile_w,
                height: tile_h,
                stats,
            })
        }
        SampleType::Uint12 | SampleType::Uint16 => {
            let max_u16: u16 = if sample_type == SampleType::Uint12 {
                4095
            } else {
                u16::MAX
            };
            let nd_u16 = nodata.and_then(|nd| {
                (nd.is_finite()
                    && nd >= 0.0
                    && nd <= max_u16 as f32
                    && nd.fract() == 0.0)
                    .then_some(nd as u16)
            });
            let mut data = vec![0u16; pixels];
            let mut any_valid = false;
            let mut any_nodata = false;
            let mut mn = u16::MAX;
            let mut mx = 0u16;
            let scale_f = max_u16 as f32;

            for y in 0..copy_h {
                let row_off = y * dst_w;
                for x in 0..copy_w {
                    let v = match buf {
                        ImageBuffer::I16(_) | ImageBuffer::I32(_) => {
                            let s = grid_sample_i32(buf, x, y, bd);
                            match bd {
                                BitDepth::IntegerSample { bits_per_sample }
                                    if bits_per_sample <= 16 =>
                                {
                                    s.clamp(0, i32::from(max_u16)) as u16
                                }
                                BitDepth::IntegerSample { bits_per_sample } => {
                                    let shift = bits_per_sample - 16;
                                    (s >> shift).clamp(0, i32::from(max_u16)) as u16
                                }
                                BitDepth::FloatSample { .. } => {
                                    (grid_sample_f32(buf, x, y, bd) * scale_f + 0.5)
                                        .clamp(0.0, scale_f) as u16
                                }
                            }
                        }
                        ImageBuffer::F32(g) => {
                            (g.buf()[y * g.width() + x] * scale_f + 0.5).clamp(0.0, scale_f) as u16
                        }
                    };
                    data[row_off + x] = v;
                    if nd_u16 == Some(v) {
                        any_nodata = true;
                    } else {
                        any_valid = true;
                        mn = mn.min(v);
                        mx = mx.max(v);
                    }
                }
            }
            if copy_w < dst_w || copy_h < dst_h {
                if nd_u16 == Some(0) {
                    any_nodata = true;
                } else {
                    any_valid = true;
                    mn = 0;
                }
            }
            let stats = finalize_stats(any_valid, any_nodata, mn as f32, mx as f32);
            Ok(DecodedBand {
                data: BandData::U16 {
                    data: data.into_boxed_slice(),
                    nodata: nd_u16,
                },
                width: tile_w,
                height: tile_h,
                stats,
            })
        }
        SampleType::Float16 | SampleType::Float32 => {
            let finite_nodata = if sample_type == SampleType::Float16 {
                nodata.filter(|v| !v.is_nan()).map(quantize_f16_nodata)
            } else {
                nodata.filter(|v| !v.is_nan())
            };
            let mut slab = AlignedF32Slab::filled(pixels, f32::NAN);
            let dst = slab.as_mut_slice();
            let mut any_valid = false;
            let mut any_nodata = copy_w < dst_w || copy_h < dst_h;
            let mut mn = f32::INFINITY;
            let mut mx = f32::NEG_INFINITY;

            for y in 0..copy_h {
                let row_off = y * dst_w;
                for x in 0..copy_w {
                    let raw_v = grid_sample_f32(buf, x, y, bd);
                    let is_nd = raw_v.is_nan()
                        || finite_nodata.is_some_and(|nd| raw_v == nd);
                    if is_nd {
                        dst[row_off + x] = f32::NAN;
                        any_nodata = true;
                    } else {
                        dst[row_off + x] = raw_v;
                        any_valid = true;
                        if raw_v < mn {
                            mn = raw_v;
                        }
                        if raw_v > mx {
                            mx = raw_v;
                        }
                    }
                }
            }
            let stats = finalize_stats(any_valid, any_nodata, mn, mx);
            Ok(DecodedBand {
                data: BandData::F32(slab),
                width: tile_w,
                height: tile_h,
                stats,
            })
        }
        other => Err(CodecError::Unsupported(format!(
            "JPEG-XL does not support sample type {other:?}"
        ))),
    }
}

#[cfg(test)]
mod tests;
