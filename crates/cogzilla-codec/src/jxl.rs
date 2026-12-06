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
mod tests {
    use super::*;
    use crate::{
        ByteOrder, Compression, PlanarConfig, Predictor, decode_tile,
        decode_tile_rows_exact_unmasked,
    };

    struct BitWriter {
        bytes: Vec<u8>,
        cur: u64,
        bits: usize,
    }

    impl BitWriter {
        fn new() -> Self {
            Self {
                bytes: Vec::new(),
                cur: 0,
                bits: 0,
            }
        }

        fn write_bits(&mut self, n: usize, val: u64) {
            let masked = if n == 64 { val } else { val & ((1u64 << n) - 1) };
            self.cur |= masked << self.bits;
            self.bits += n;
            while self.bits >= 8 {
                self.bytes.push((self.cur & 0xFF) as u8);
                self.cur >>= 8;
                self.bits -= 8;
            }
        }

        fn write_bool(&mut self, b: bool) {
            self.write_bits(1, u64::from(b));
        }

        fn write_u32_dist(
            &mut self,
            val: u32,
            c0: Option<u32>,
            c1: Option<u32>,
            base2: Option<(u32, usize)>,
            base3: (u32, usize),
        ) {
            if c0 == Some(val) {
                self.write_bits(2, 0);
            } else if c1 == Some(val) {
                self.write_bits(2, 1);
            } else if let Some((off, n)) = base2
                && val >= off
                && ((val - off) as u64) < (1u64 << n)
            {
                self.write_bits(2, 2);
                self.write_bits(n, u64::from(val - off));
            } else {
                self.write_bits(2, 3);
                self.write_bits(base3.1, u64::from(val - base3.0));
            }
        }

        fn write_enum(&mut self, val: u32) {
            self.write_u32_dist(val, Some(0), Some(1), Some((2, 4)), (18, 6));
        }

        fn zero_pad_to_byte(&mut self) {
            if self.bits > 0 {
                self.bytes.push((self.cur & 0xFF) as u8);
                self.cur = 0;
                self.bits = 0;
            }
        }

        fn finish(mut self) -> Vec<u8> {
            self.zero_pad_to_byte();
            self.bytes
        }
    }

    fn write_simple_single_symbol_decoder(bw: &mut BitWriter, num_dist: usize) {
        bw.write_bool(false); // lz77 disabled
        if num_dist > 1 {
            bw.write_bool(true); // simple cluster
            bw.write_bits(2, 0); // nbits = 0
        }
        bw.write_bool(true); // use_prefix_code = true
        // IntegerConfig for log_alphabet_size=15: split_exponent=0 (4 bits); msb/lsb take 0 bits.
        bw.write_bits(4, 0);
        // count = 1 (`0`), histogram for alphabet_size=1 reads 0 bits.
        bw.write_bool(false);
    }

    fn write_flat64_prefix_decoder(bw: &mut BitWriter) {
        // Decoder::parse(num_dist = 1)
        bw.write_bool(false); // lz77 disabled
        // num_dist == 1 -> no clusters bits read
        bw.write_bool(true); // use_prefix_code = true
        // IntegerConfig(log_alphabet_size = 15): split_exponent = 0 (4 bits); msb/lsb take 0 bits.
        bw.write_bits(4, 0);
        // count = 64: bool(true), n = 5 (4 bits), rem = 31 (5 bits) -> 1 + 32 + 31 = 64
        bw.write_bool(true);
        bw.write_bits(4, 5);
        bw.write_bits(5, 31);
        // Prefix histogram parse_complex for 64 symbols, all length 6:
        // hskip = 0 (`00` -> order starts at [1,2,3,4,0,5,17, 6, 16,7,8,9,10,11,12,13,14,15])
        bw.write_bits(2, 0);
        // 7 zeros for [1,2,3,4,0,5,17]
        for _ in 0..7 {
            bw.write_bits(2, 0);
        }
        // symbol 6 gets code_length = 1: `base=8` (`11`), then `1` (`read_bool`), then `0` (`read_bool`) -> 1
        bw.write_bits(2, 3);
        bw.write_bool(true);
        bw.write_bool(false);
        // remaining 10 symbols in CODE_LENGTH_ORDER get 0 (`00`) -> nonzero_count == 1 -> single_symbol(6)!
        for _ in 0..10 {
            bw.write_bits(2, 0);
        }
        // all 64 code lengths decode symbol 6 with 0 bits each -> flat 6-bit codes for 0..=63!
    }

    fn write_modular_uint(bw: &mut BitWriter, u: u32) {
        // Canonical 6-bit flat code: token k is written MSB-first (`(k as u8).reverse_bits() >> 2` LSB-first).
        if u == 0 {
            bw.write_bits(6, 0);
        } else {
            let n = 31 - u.leading_zeros(); // 0..=31
            let token = (n + 1) as u8; // 1..=32
            let rev = token.reverse_bits() >> 2;
            bw.write_bits(6, u64::from(rev));
            if n > 0 {
                bw.write_bits(n as usize, u64::from(u & ((1u32 << n) - 1)));
            }
        }
    }

    #[derive(Clone, Copy)]
    enum JxlTestBitDepth {
        Uint(u32),
        Float16(u64),
        Float32,
    }

    #[derive(Clone, Copy)]
    enum JxlExtraKind {
        Alpha,
        Optional,
    }

    fn write_bit_depth(bw: &mut BitWriter, bd: JxlTestBitDepth) {
        match bd {
            JxlTestBitDepth::Uint(bits) => {
                bw.write_bool(false);
                bw.write_u32_dist(bits, Some(8), Some(10), Some((12, 0)), (1, 6));
            }
            JxlTestBitDepth::Float16(exp_bits) => {
                bw.write_bool(true);
                bw.write_bits(2, 1); // 16 bits
                bw.write_bits(4, exp_bits - 1);
            }
            JxlTestBitDepth::Float32 => {
                bw.write_bool(true);
                bw.write_bits(2, 0); // 32 bits
                bw.write_bits(4, 7); // exp_bits - 1 = 7 -> 8
            }
        }
    }

    /// Build a valid uncompressed lossless JXL Modular codestream (all_default=false, xyb=false).
    fn encode_modular_jxl(
        width: u32,
        height: u32,
        color_channels: usize, // 1 or 3
        bd: JxlTestBitDepth,
        extras: &[JxlExtraKind],
        channel_planes: &[&[i32]],
    ) -> Vec<u8> {
        assert_eq!(channel_planes.len(), color_channels + extras.len());
        assert!(width <= 256 && height <= 256);

        let mut hdr = BitWriter::new();
        hdr.write_bits(16, 0x0AFF);
        hdr.write_bool(false); // div8 = false
        hdr.write_bits(2, 0);
        hdr.write_bits(9, u64::from(height - 1));
        hdr.write_bits(3, 0); // ratio = 0
        hdr.write_bits(2, 0);
        hdr.write_bits(9, u64::from(width - 1));

        // ImageMetadata
        hdr.write_bool(false); // all_default = false
        hdr.write_bool(false); // extra_fields = false
        write_bit_depth(&mut hdr, bd);
        hdr.write_bool(false); // modular_16bit_buffers = false (use i32 always)
        hdr.write_u32_dist(extras.len() as u32, Some(0), Some(1), Some((2, 4)), (1, 12));
        for &kind in extras {
            hdr.write_bool(false); // default_alpha_channel = false
            match kind {
                JxlExtraKind::Alpha => hdr.write_enum(0),
                JxlExtraKind::Optional => hdr.write_enum(16),
            }
            write_bit_depth(&mut hdr, bd);
            hdr.write_u32_dist(0, Some(0), Some(3), Some((4, 0)), (1, 3)); // dim_shift = 0
            hdr.write_bits(2, 0); // empty name
            if matches!(kind, JxlExtraKind::Alpha) {
                hdr.write_bool(false); // alpha_associated = false
            }
        }
        hdr.write_bool(false); // xyb_encoded = false
        // ColourEncoding
        if color_channels == 3 {
            hdr.write_bool(true); // all_default sRGB
        } else {
            hdr.write_bool(false); // all_default = false
            hdr.write_bool(false); // want_icc = false
            hdr.write_enum(1); // ColourSpace::Grey
            hdr.write_enum(1); // WhitePoint::D65
            hdr.write_bool(false); // tf not gamma
            hdr.write_enum(13); // TransferFunction::Srgb
            hdr.write_enum(1); // RenderingIntent::Relative
        }
        hdr.write_bits(2, 0); // Extensions = 0
        hdr.write_bool(true); // default_m = true
        hdr.zero_pad_to_byte();

        // FrameHeader
        hdr.write_bool(false); // all_default = false
        hdr.write_enum(0); // FrameType::RegularFrame
        hdr.write_bits(1, 1); // Encoding::Modular (Bool true)
        hdr.write_bits(2, 0); // flags = 0
        hdr.write_bool(false); // do_ycbcr = false
        hdr.write_bits(2, 0); // upsampling = 1
        for _ in extras {
            hdr.write_bits(2, 0); // ec_upsampling = 1
        }
        hdr.write_bits(2, 1); // group_size_shift = 1 (256x256)
        hdr.write_bits(2, 0); // num_passes = 1
        hdr.write_bool(false); // have_crop = false
        // blending_info (mode = 0)
        hdr.write_bits(2, 0);
        for _ in extras {
            hdr.write_bits(2, 0);
        }
        hdr.write_bool(true); // is_last = true
        hdr.write_bits(2, 0); // empty name
        hdr.write_bool(false); // restoration_filter all_default = false
        hdr.write_bool(false); // gab = Disabled
        hdr.write_bits(2, 0); // epf iters = 0 (Disabled)
        hdr.write_bits(2, 0); // restoration_filter extensions = 0
        hdr.write_bits(2, 0); // frame extensions = 0

        // Build frame body (LfGlobal + gmodular for 1 group)
        let mut body = BitWriter::new();
        body.write_bool(true); // LfChannelDequantization all_default = true
        body.write_bool(false); // GlobalModular has_ma_config = false
        body.write_bool(false); // ModularHeader use_global_tree = false
        body.write_bool(true); // WpHeader all_default = true
        body.write_bits(2, 0); // nb_transforms = 0

        // MaConfig: single leaf (predictor = Zero, offset = 0, mul = 1)
        write_simple_single_symbol_decoder(&mut body, 6);
        write_flat64_prefix_decoder(&mut body);

        for plane in channel_planes {
            assert_eq!(plane.len(), (width * height) as usize);
            for &s in *plane {
                let u = if s >= 0 {
                    (s as u32) << 1
                } else {
                    ((!s as u32) << 1) | 1
                };
                write_modular_uint(&mut body, u);
            }
        }
        let body_bytes = body.finish();

        // TOC
        hdr.write_bool(false); // permutated_toc = false
        hdr.zero_pad_to_byte();
        let sz = body_bytes.len() as u32;
        if sz < 1024 {
            hdr.write_bits(2, 0);
            hdr.write_bits(10, u64::from(sz));
        } else {
            hdr.write_bits(2, 1);
            hdr.write_bits(14, u64::from(sz - 1024));
        }
        let mut out = hdr.finish();
        out.extend_from_slice(&body_bytes);
        out
    }

    fn wrap_isobmff_jxl(codestream: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        let push_box = |dst: &mut Vec<u8>, tag: &[u8; 4], payload: &[u8]| {
            let total = (8 + payload.len()) as u32;
            dst.extend_from_slice(&total.to_be_bytes());
            dst.extend_from_slice(tag);
            dst.extend_from_slice(payload);
        };
        push_box(&mut out, b"JXL ", b"\r\n\x87\n");
        push_box(&mut out, b"ftyp", b"jxl \0\0\0\0jxl ");
        push_box(&mut out, b"jxlc", codestream);
        out
    }

    fn test_ifd(
        w: u32,
        h: u32,
        spp: u16,
        st: SampleType,
        planar: PlanarConfig,
        extra_samples: Vec<u16>,
    ) -> BlockLayout {
        BlockLayout {
            tile_width: w,
            tile_height: h,
            samples_per_pixel: spp,
            sample_type: st,
            compression: Compression::Jxl,
            predictor: Predictor::HorizontalInt, // intentionally non-None to prove JXL bypasses it
            planar_config: planar,
            byte_order: ByteOrder::Little,
            photometric: if spp >= 3 { 2 } else { 1 },
            extra_samples,
            jpeg_tables: None,
            is_stripped: false,
            ycbcr: None,
        }
    }

    #[test]
    fn jxl_decodes_uint8_uint12_uint16_bit_exact() {
        // uint8 3-band RGB
        let r8 = [0, 17, 128, 255];
        let g8 = [10, 40, 200, 250];
        let b8 = [5, 99, 150, 200];
        let cs8 = encode_modular_jxl(2, 2, 3, JxlTestBitDepth::Uint(8), &[], &[&r8, &g8, &b8]);
        let ifd8 = test_ifd(2, 2, 3, SampleType::Uint8, PlanarConfig::Chunky, vec![]);
        let t8 = decode_tile(&cs8, &ifd8, None).unwrap();
        assert_eq!(t8.bands.len(), 3);
        match &t8.bands[0].data {
            BandData::U8 { data, .. } => assert_eq!(data.as_ref(), &[0, 17, 128, 255]),
            _ => panic!("expected BandData::U8"),
        }

        // uint12 (NBITS=12) grayscale: values must NOT be rescaled to 0..65535
        let p12 = [0, 123, 2048, 4095];
        let cs12 = encode_modular_jxl(2, 2, 1, JxlTestBitDepth::Uint(12), &[], &[&p12]);
        let ifd12 = test_ifd(2, 2, 1, SampleType::Uint12, PlanarConfig::Chunky, vec![]);
        let t12 = decode_tile(&cs12, &ifd12, Some(0.0)).unwrap();
        match &t12.bands[0].data {
            BandData::U16 { data, nodata } => {
                assert_eq!(data.as_ref(), &[0, 123, 2048, 4095]);
                assert_eq!(*nodata, Some(0));
            }
            _ => panic!("expected BandData::U16 for Uint12"),
        }

        // uint16 full 0..=65535 range inside ISOBMFF container
        let p16 = [0, 1, 32768, 65535];
        let cs16 = wrap_isobmff_jxl(&encode_modular_jxl(
            2,
            2,
            1,
            JxlTestBitDepth::Uint(16),
            &[],
            &[&p16],
        ));
        let ifd16 = test_ifd(2, 2, 1, SampleType::Uint16, PlanarConfig::Chunky, vec![]);
        let t16 = decode_tile(&cs16, &ifd16, None).unwrap();
        match &t16.bands[0].data {
            BandData::U16 { data, .. } => assert_eq!(data.as_ref(), &[0, 1, 32768, 65535]),
            _ => panic!("expected BandData::U16"),
        }
    }

    #[test]
    fn jxl_decodes_float16_and_unbounded_float32_bit_exact() {
        // float16 including +0.0, -2.5, 42.0, subnormal 0x0001
        let f16_raw_bits = [0x0000i32, 0xC100, 0x5140, 0x0001]; // 0.0, -2.5, 42.0, 2^-24
        let cs16 = encode_modular_jxl(2, 2, 1, JxlTestBitDepth::Float16(5), &[], &[&f16_raw_bits]);
        let ifd16 = test_ifd(2, 2, 1, SampleType::Float16, PlanarConfig::Chunky, vec![]);
        let t16 = decode_tile(&cs16, &ifd16, None).unwrap();
        let s16 = t16.bands[0].data.as_f32_slice().unwrap();
        assert_eq!(s16[0].to_bits(), 0.0f32.to_bits());
        assert_eq!(s16[1], -2.5);
        assert_eq!(s16[2], 42.0);
        assert!((s16[3] - 5.9604645e-8).abs() < 1e-12);

        let cs = encode_modular_jxl(2, 1, 1, JxlTestBitDepth::Float16(8), &[], &[&[1, 0x8001]]);
        let layout = test_ifd(2, 1, 1, SampleType::Float32, PlanarConfig::Chunky, vec![]);
        let tile = decode_tile(&cs, &layout, Some(0.0)).unwrap();
        assert_eq!(tile.bands[0].data.get_f32(0).to_bits(), 0x0001_0000);
        assert_eq!(tile.bands[0].data.get_f32(1).to_bits(), 0x8001_0000);
        assert!(tile.bands[0].stats.no_nodata);

        // unbounded DEM float32: -500.25, 0.0, 8848.75, -9999.0 (nodata)
        let f32_vals = [-500.25f32, 0.0, 8848.75, -9999.0];
        let f32_bits: [i32; 4] = f32_vals.map(|v| v.to_bits() as i32);
        let cs32 = encode_modular_jxl(2, 2, 1, JxlTestBitDepth::Float32, &[], &[&f32_bits]);
        let ifd32 = test_ifd(2, 2, 1, SampleType::Float32, PlanarConfig::Chunky, vec![]);
        let t32 = decode_tile(&cs32, &ifd32, Some(-9999.0)).unwrap();
        let s32 = t32.bands[0].data.as_f32_slice().unwrap();
        assert_eq!(s32[0].to_bits(), (-500.25f32).to_bits());
        assert_eq!(s32[1].to_bits(), 0.0f32.to_bits());
        assert_eq!(s32[2].to_bits(), 8848.75f32.to_bits());
        assert!(s32[3].is_nan());
    }

    #[test]
    fn jxl_handles_rgbn_vs_rgba_and_planar_and_error_classification() {
        let r = [10, 20, 30, 40];
        let g = [50, 60, 70, 80];
        let b = [90, 100, 110, 120];
        let extra = [255, 0, 128, 255];

        // 4-band RGBN (ExtraSamples = [] -> band 3 NOT treated as alpha, zero pixel masking)
        let cs_rgbn = encode_modular_jxl(
            2,
            2,
            3,
            JxlTestBitDepth::Uint(8),
            &[JxlExtraKind::Optional],
            &[&r, &g, &b, &extra],
        );
        let ifd_rgbn = test_ifd(2, 2, 4, SampleType::Uint8, PlanarConfig::Chunky, vec![]);
        let rgbn = decode_tile(&cs_rgbn, &ifd_rgbn, None).unwrap();
        assert_eq!(rgbn.bands.len(), 4);
        assert_eq!(rgbn.bands[0].data.get_f32(1), 20.0);
        assert_eq!(rgbn.bands[3].data.get_f32(1), 0.0);

        // 4-band RGBA (ExtraSamples = [2] -> alpha=0 pixel becomes NaN on return_mask=true, preserved on false)
        let cs_rgba = encode_modular_jxl(
            2,
            2,
            3,
            JxlTestBitDepth::Uint(8),
            &[JxlExtraKind::Alpha],
            &[&r, &g, &b, &extra],
        );
        let ifd_rgba = test_ifd(2, 2, 4, SampleType::Uint8, PlanarConfig::Chunky, vec![2]);
        let rgba_masked = decode_tile(&cs_rgba, &ifd_rgba, None).unwrap();
        assert!(rgba_masked.bands[0].data.get_f32(1).is_nan());
        assert_eq!(rgba_masked.bands[0].data.get_f32(0), 10.0);
        let rgba_unmasked =
            decode_tile_rows_exact_unmasked(&cs_rgba, &ifd_rgba, None, 2).unwrap();
        assert_eq!(rgba_unmasked.bands[0].data.get_f32(1), 20.0);

        // Truncated/corrupt JXL -> CodecError::Jxl (maps to 502)
        let err_bad = match decode_tile(&cs_rgba[..8], &ifd_rgba, None) {
            Err(e) => e,
            Ok(_) => panic!("expected error on truncated JXL"),
        };
        assert!(matches!(err_bad, CodecError::Jxl(_)), "got {err_bad:?}");

        // Unsupported sample type -> CodecError::Unsupported (maps to 501)
        let ifd_f64 = test_ifd(2, 2, 1, SampleType::Float64, PlanarConfig::Chunky, vec![]);
        let err_unsup = match decode_tile(&cs_rgba, &ifd_f64, None) {
            Err(e) => e,
            Ok(_) => panic!("expected error on Float64 JXL"),
        };
        assert!(
            matches!(err_unsup, CodecError::Unsupported(_)),
            "got {err_unsup:?}"
        );

        // PlanarConfiguration = 2 (each band is a 1-channel JXL tile)
        let p_b0 = [100i32, 200, 300, 400];
        let p_b1 = [1000i32, 2000, 3000, 4000];
        let cs_p0 = encode_modular_jxl(2, 2, 1, JxlTestBitDepth::Uint(16), &[], &[&p_b0]);
        let cs_p1 = encode_modular_jxl(2, 2, 1, JxlTestBitDepth::Uint(16), &[], &[&p_b1]);
        let ifd_planar = test_ifd(2, 2, 2, SampleType::Uint16, PlanarConfig::Planar, vec![]);
        let tp0 = decode_tile(&cs_p0, &ifd_planar, None).unwrap();
        let tp1 = decode_tile(&cs_p1, &ifd_planar, None).unwrap();
        assert_eq!(tp0.bands.len(), 1);
        assert_eq!(tp1.bands.len(), 1);
        assert_eq!(tp0.bands[0].data.get_f32(3), 400.0);
        assert_eq!(tp1.bands[0].data.get_f32(3), 4000.0);

        // Partial strip row count (JXL frame 2x1 decoded into 2x2 padded IFD)
        let p_row = [12i32, 34];
        let cs_edge = encode_modular_jxl(2, 1, 1, JxlTestBitDepth::Uint(8), &[], &[&p_row]);
        let t_edge = decode_tile(
            &cs_edge,
            &test_ifd(2, 2, 1, SampleType::Uint8, PlanarConfig::Chunky, vec![]),
            None,
        )
        .unwrap();
        assert_eq!(t_edge.bands[0].data.get_f32(0), 12.0);
        assert_eq!(t_edge.bands[0].data.get_f32(1), 34.0);
        assert_eq!(t_edge.bands[0].data.get_f32(2), 0.0);
    }

    #[test]
    fn jxl_stalling_and_malformed_codestreams_fail_fast() {
        use std::time::{Duration, Instant};

        let ifd = test_ifd(16, 16, 1, SampleType::Uint8, PlanarConfig::Chunky, vec![]);
        let valid = encode_modular_jxl(2, 2, 1, JxlTestBitDepth::Uint(8), &[], &[&[1, 2, 3, 4]]);

        // 1. 1-byte bare codestream signature prefix (0xFF): WaitingSignature consumes 0 bytes.
        let bare_sig_prefix = vec![0xFF];

        // 2. Partial ISOBMFF container signature prefix: WaitingSignature consumes 0 bytes.
        let isobmff_sig_prefix = vec![0x00, 0x00, 0x00, 0x0C, b'J', b'X', b'L'];

        // 3. ~60-byte ISOBMFF container with JXL signature + ftyp + truncated jxlc + 3-byte
        //    trailing box header fragment: WaitingBoxHeader returns NeedMoreData with 0 consumed.
        let mut isobmff_trailing_hdr = wrap_isobmff_jxl(&valid[..4]);
        isobmff_trailing_hdr.extend_from_slice(&[0x00, 0x00, 0x00]);
        assert!(
            isobmff_trailing_hdr.len() <= 64,
            "expected ~60-byte payload, got {}",
            isobmff_trailing_hdr.len()
        );

        // 4. ISOBMFF container with jxlp box header followed by < 4 index bytes:
        //    WaitingJxlpIndex consumes 0 bytes.
        let mut isobmff_short_jxlp = Vec::new();
        isobmff_short_jxlp.extend_from_slice(&12u32.to_be_bytes());
        isobmff_short_jxlp.extend_from_slice(b"JXL \r\n\x87\n");
        isobmff_short_jxlp.extend_from_slice(&20u32.to_be_bytes());
        isobmff_short_jxlp.extend_from_slice(b"jxlp");
        isobmff_short_jxlp.extend_from_slice(&[0x00, 0x00]);

        // 5. ISOBMFF container with brob box header followed by < 4 inner type bytes:
        //    InAuxBox(brob) consumes 0 bytes.
        let mut isobmff_short_brob = Vec::new();
        isobmff_short_brob.extend_from_slice(&12u32.to_be_bytes());
        isobmff_short_brob.extend_from_slice(b"JXL \r\n\x87\n");
        isobmff_short_brob.extend_from_slice(&20u32.to_be_bytes());
        isobmff_short_brob.extend_from_slice(b"brob");
        isobmff_short_brob.extend_from_slice(b"Ex");

        // 6. ISOBMFF container with extended-size box header (size == 1) truncated before 16 bytes.
        let mut isobmff_ext_size_trunc = Vec::new();
        isobmff_ext_size_trunc.extend_from_slice(&12u32.to_be_bytes());
        isobmff_ext_size_trunc.extend_from_slice(b"JXL \r\n\x87\n");
        isobmff_ext_size_trunc.extend_from_slice(&1u32.to_be_bytes());
        isobmff_ext_size_trunc.extend_from_slice(b"jxlc");
        isobmff_ext_size_trunc.extend_from_slice(&[0x00, 0x00, 0x00, 0x40]);

        // 7. ISOBMFF container with valid header + truncated frame + trailing partial box header
        //    (exercises the post-init feed_bytes loop).
        let mut isobmff_post_init_stall = wrap_isobmff_jxl(&valid[..valid.len() - 2]);
        isobmff_post_init_stall.extend_from_slice(&[0x00, 0x00, 0x10]);

        // 8. Crafted ~60-byte bare codestream (0xFF 0x0A followed by corrupt/zero-padded bytes).
        let mut bare_corrupt_60 = vec![0xFF, 0x0A];
        bare_corrupt_60.resize(60, 0x00);

        let cases: &[(&str, &[u8])] = &[
            ("bare_sig_prefix", &bare_sig_prefix),
            ("isobmff_sig_prefix", &isobmff_sig_prefix),
            ("isobmff_trailing_hdr", &isobmff_trailing_hdr),
            ("isobmff_short_jxlp", &isobmff_short_jxlp),
            ("isobmff_short_brob", &isobmff_short_brob),
            ("isobmff_ext_size_trunc", &isobmff_ext_size_trunc),
            ("isobmff_post_init_stall", &isobmff_post_init_stall),
            ("bare_corrupt_60", &bare_corrupt_60),
        ];

        for (name, payload) in cases {
            let start = Instant::now();
            let res = decode_tile(payload, &ifd, None);
            let elapsed = start.elapsed();
            assert!(
                elapsed < Duration::from_millis(100),
                "case {name} took {elapsed:?} (expected < 100ms)"
            );
            let err = match res {
                Err(e) => e,
                Ok(_) => panic!("case {name} unexpectedly decoded"),
            };
            assert!(
                matches!(err, CodecError::Jxl(_) | CodecError::Unsupported(_)),
                "case {name} returned unexpected error: {err:?}"
            );
        }
    }
}
