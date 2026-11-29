//! Pure-Rust bounded PNG decoder backed by `libdeflater` (`inflate_to_vec`) and `crc32fast`.
//!
//! Supports 1/2/4/8/16-bit Grayscale, RGB, Indexed (`PLTE` + `tRNS`), GrayAlpha, and RGBA
//! (both non-interlaced and Adam7 interlaced), enforcing `MAX_DECODED_TILE_BYTES` before
//! allocating scanline or pixel buffers.

use crate::{CodecError, DecodedImage, DeflateWrapper, MAX_DECODED_TILE_BYTES, inflate_to_vec};

const PNG_SIG: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];
const MAX_PNG_DIM: u32 = 16_384;

const ADAM7_X0: [u32; 7] = [0, 4, 0, 2, 0, 1, 0];
const ADAM7_Y0: [u32; 7] = [0, 0, 4, 0, 2, 0, 1];
const ADAM7_XSTEP: [u32; 7] = [8, 8, 4, 4, 2, 2, 1];
const ADAM7_YSTEP: [u32; 7] = [8, 8, 8, 4, 4, 2, 2];

#[derive(Clone, Copy)]
struct Ihdr {
    width: u32,
    height: u32,
    bit_depth: u8,
    color_type: u8,
    interlace: u8,
}

impl Ihdr {
    fn sample_channels(self) -> usize {
        match self.color_type {
            0 | 3 => 1,
            2 => 3,
            4 => 2,
            6 => 4,
            _ => 0,
        }
    }

    fn bits_per_pixel(self) -> usize {
        self.sample_channels() * (self.bit_depth as usize)
    }

    fn filter_bpp(self) -> usize {
        self.bits_per_pixel().div_ceil(8).max(1)
    }
}

#[inline(always)]
fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let a = a as i32;
    let b = b as i32;
    let c = c as i32;
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc {
        a as u8
    } else if pb <= pc {
        b as u8
    } else {
        c as u8
    }
}

fn unfilter_scanline(
    filter: u8,
    row: &mut [u8],
    prev: &[u8],
    bpp: usize,
) -> Result<(), CodecError> {
    match filter {
        0 => Ok(()),
        1 => {
            for i in bpp..row.len() {
                row[i] = row[i].wrapping_add(row[i - bpp]);
            }
            Ok(())
        }
        2 => {
            if !prev.is_empty() {
                for (dst, &up) in row.iter_mut().zip(prev.iter()) {
                    *dst = dst.wrapping_add(up);
                }
            }
            Ok(())
        }
        3 => {
            for i in 0..row.len() {
                let left = if i >= bpp { row[i - bpp] as u16 } else { 0 };
                let up = if !prev.is_empty() { prev[i] as u16 } else { 0 };
                row[i] = row[i].wrapping_add(((left + up) >> 1) as u8);
            }
            Ok(())
        }
        4 => {
            for i in 0..row.len() {
                let a = if i >= bpp { row[i - bpp] } else { 0 };
                let b = if !prev.is_empty() { prev[i] } else { 0 };
                let c = if i >= bpp && !prev.is_empty() {
                    prev[i - bpp]
                } else {
                    0
                };
                row[i] = row[i].wrapping_add(paeth_predictor(a, b, c));
            }
            Ok(())
        }
        other => Err(CodecError::Png(format!("unsupported PNG row filter {other}"))),
    }
}

/// Raw unfiltered PNG sample buffer preserving exact bit depth and color channels
/// (without 8-bit truncation or contrast rescaling).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawPngSamples {
    pub width: u32,
    pub height: u32,
    pub bit_depth: u8,
    pub color_type: u8,
    /// Unfiltered scanline bytes in row-major order (`height * ((width * bpp_bits).div_ceil(8))`).
    pub data: Vec<u8>,
}

fn validate_ihdr(data: &[u8], allow_unbounded_axis: bool) -> Result<Ihdr, CodecError> {
    if data.len() != 13 {
        return Err(CodecError::Png("invalid IHDR length".into()));
    }
    let width = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
    let height = u32::from_be_bytes([data[4], data[5], data[6], data[7]]);
    let bit_depth = data[8];
    let color_type = data[9];
    let compression = data[10];
    let filter = data[11];
    let interlace = data[12];

    if width == 0
        || height == 0
        || (!allow_unbounded_axis && (width > MAX_PNG_DIM || height > MAX_PNG_DIM))
    {
        return Err(CodecError::Png(format!(
            "PNG dimensions {width}x{height} out of allowed bounds"
        )));
    }
    let valid_combo = matches!(
        (color_type, bit_depth),
        (0, 1 | 2 | 4 | 8 | 16)
            | (2, 8 | 16)
            | (3, 1 | 2 | 4 | 8)
            | (4, 8 | 16)
            | (6, 8 | 16)
    );
    if !valid_combo {
        return Err(CodecError::Png(format!(
            "unsupported PNG color_type={color_type} bit_depth={bit_depth}"
        )));
    }
    if compression != 0 || filter != 0 || interlace > 1 {
        return Err(CodecError::Png(format!(
            "unsupported PNG compression={compression} filter={filter} interlace={interlace}"
        )));
    }
    // Bound output pixel/sample buffer by `MAX_DECODED_TILE_BYTES` before any allocation.
    let bytes_per_px_bound = if allow_unbounded_axis {
        ((color_type_channels(color_type) * (bit_depth as usize)).div_ceil(8)).max(1)
    } else {
        4
    };
    let out_bound = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(bytes_per_px_bound))
        .filter(|&b| b > 0 && b <= MAX_DECODED_TILE_BYTES)
        .ok_or_else(|| CodecError::Png("PNG output size exceeds decoded tile limit".into()))?;
    let _ = out_bound;

    Ok(Ihdr {
        width,
        height,
        bit_depth,
        color_type,
        interlace,
    })
}

#[inline(always)]
fn color_type_channels(color_type: u8) -> usize {
    match color_type {
        0 | 3 => 1,
        2 => 3,
        4 => 2,
        6 => 4,
        _ => 0,
    }
}

fn pass_filtered_bytes(pw: u32, ph: u32, bpp_bits: usize) -> Option<usize> {
    if pw == 0 || ph == 0 {
        return Some(0);
    }
    let row_bytes = (pw as usize).checked_mul(bpp_bits)?.div_ceil(8);
    (ph as usize).checked_mul(row_bytes.checked_add(1)?)
}

#[inline(always)]
fn read_packed_sample(row: &[u8], x: usize, bit_depth: u8) -> u8 {
    match bit_depth {
        1 => (row[x >> 3] >> (7 - (x & 7))) & 1,
        2 => (row[x >> 2] >> (6 - ((x & 3) << 1))) & 3,
        4 => (row[x >> 1] >> (4 - ((x & 1) << 2))) & 0x0F,
        8 => row[x],
        _ => 0,
    }
}

#[inline(always)]
fn write_packed_sample(row: &mut [u8], x: usize, bit_depth: u8, val: u8) {
    match bit_depth {
        1 => {
            let shift = 7 - (x & 7);
            row[x >> 3] = (row[x >> 3] & !(1 << shift)) | ((val & 1) << shift);
        }
        2 => {
            let shift = 6 - ((x & 3) << 1);
            row[x >> 2] = (row[x >> 2] & !(3 << shift)) | ((val & 3) << shift);
        }
        4 => {
            let shift = 4 - ((x & 1) << 2);
            row[x >> 1] = (row[x >> 1] & !(0x0F << shift)) | ((val & 0x0F) << shift);
        }
        8 => row[x] = val,
        _ => {}
    }
}

#[inline(always)]
fn scale_subbyte_gray(val: u8, bit_depth: u8) -> u8 {
    match bit_depth {
        1 => val * 255,
        2 => val * 85,
        4 => val * 17,
        _ => val,
    }
}

struct ParsedPng {
    ihdr: Ihdr,
    palette: Option<Vec<[u8; 3]>>,
    trns: Option<Vec<u8>>,
    filtered: Vec<u8>,
}

fn parse_png_and_inflate(src: &[u8], allow_unbounded_axis: bool) -> Result<ParsedPng, CodecError> {
    if src.len() < PNG_SIG.len() || src[..8] != PNG_SIG {
        return Err(CodecError::Png("invalid PNG signature".into()));
    }

    let mut pos = 8usize;
    let mut ihdr: Option<Ihdr> = None;
    let mut palette: Option<Vec<[u8; 3]>> = None;
    let mut trns: Option<Vec<u8>> = None;
    let mut idat_single: Option<&[u8]> = None;
    let mut idat_multi: Option<Vec<u8>> = None;
    let mut saw_iend = false;

    while pos + 12 <= src.len() {
        let len = u32::from_be_bytes([src[pos], src[pos + 1], src[pos + 2], src[pos + 3]]) as usize;
        let ctype = [src[pos + 4], src[pos + 5], src[pos + 6], src[pos + 7]];
        let data_start = pos + 8;
        let Some(data_end) = data_start.checked_add(len) else {
            return Err(CodecError::Png("PNG chunk length overflow".into()));
        };
        let Some(crc_end) = data_end.checked_add(4) else {
            return Err(CodecError::Png("PNG chunk CRC overflow".into()));
        };
        if crc_end > src.len() {
            return Err(CodecError::Png("truncated PNG chunk".into()));
        }
        let payload = &src[data_start..data_end];
        let expected_crc = u32::from_be_bytes([
            src[data_end],
            src[data_end + 1],
            src[data_end + 2],
            src[data_end + 3],
        ]);
        let mut hasher = crc32fast::Hasher::new();
        hasher.update(&ctype);
        hasher.update(payload);
        if hasher.finalize() != expected_crc {
            return Err(CodecError::Png(format!(
                "PNG CRC mismatch in chunk {}",
                String::from_utf8_lossy(&ctype)
            )));
        }
        pos = crc_end;

        if ihdr.is_none() && &ctype != b"IHDR" {
            return Err(CodecError::Png("first PNG chunk must be IHDR".into()));
        }
        match &ctype {
            b"IHDR" => {
                if ihdr.is_some() {
                    return Err(CodecError::Png("duplicate IHDR chunk".into()));
                }
                ihdr = Some(validate_ihdr(payload, allow_unbounded_axis)?);
            }
            b"PLTE" => {
                if ihdr.is_none() || idat_single.is_some() || idat_multi.is_some() {
                    return Err(CodecError::Png("misplaced PLTE chunk".into()));
                }
                if payload.is_empty() || !payload.len().is_multiple_of(3) || payload.len() > 768 {
                    return Err(CodecError::Png("invalid PLTE chunk length".into()));
                }
                let entries = payload
                    .chunks_exact(3)
                    .map(|c| [c[0], c[1], c[2]])
                    .collect();
                palette = Some(entries);
            }
            b"tRNS" => {
                if ihdr.is_none() || idat_single.is_some() || idat_multi.is_some() {
                    return Err(CodecError::Png("misplaced tRNS chunk".into()));
                }
                if payload.len() > 256 {
                    return Err(CodecError::Png("invalid tRNS chunk length".into()));
                }
                trns = Some(payload.to_vec());
            }
            b"IDAT" => {
                if ihdr.is_none() {
                    return Err(CodecError::Png("IDAT before IHDR".into()));
                }
                if let Some(ref mut buf) = idat_multi {
                    if buf.len().saturating_add(payload.len()) > MAX_DECODED_TILE_BYTES {
                        return Err(CodecError::Png("compressed IDAT exceeds tile limit".into()));
                    }
                    buf.extend_from_slice(payload);
                } else if let Some(first) = idat_single.take() {
                    let combined_len = first.len().saturating_add(payload.len());
                    if combined_len > MAX_DECODED_TILE_BYTES {
                        return Err(CodecError::Png("compressed IDAT exceeds tile limit".into()));
                    }
                    let mut buf = Vec::with_capacity(combined_len);
                    buf.extend_from_slice(first);
                    buf.extend_from_slice(payload);
                    idat_multi = Some(buf);
                } else {
                    idat_single = Some(payload);
                }
            }
            b"IEND" => {
                saw_iend = true;
                break;
            }
            _ => {}
        }
    }

    if !saw_iend {
        return Err(CodecError::Png("truncated PNG stream (missing IEND)".into()));
    }
    let ihdr = ihdr.ok_or_else(|| CodecError::Png("missing IHDR chunk".into()))?;
    if ihdr.color_type == 3 && palette.is_none() {
        return Err(CodecError::Png("indexed PNG missing PLTE chunk".into()));
    }
    let compressed_idat = match (idat_multi.as_deref(), idat_single) {
        (Some(m), _) => m,
        (None, Some(s)) => s,
        (None, None) => return Err(CodecError::Png("PNG missing IDAT chunk".into())),
    };

    let bpp_bits = ihdr.bits_per_pixel();
    let expected_filtered = if ihdr.interlace == 0 {
        pass_filtered_bytes(ihdr.width, ihdr.height, bpp_bits)
    } else {
        let mut sum = Some(0usize);
        for p in 0..7 {
            let pw = ihdr.width.saturating_sub(ADAM7_X0[p]).div_ceil(ADAM7_XSTEP[p]);
            let ph = ihdr.height.saturating_sub(ADAM7_Y0[p]).div_ceil(ADAM7_YSTEP[p]);
            sum = sum.and_then(|acc| acc.checked_add(pass_filtered_bytes(pw, ph, bpp_bits)?));
        }
        sum
    }
    .filter(|&b| b > 0 && b <= MAX_DECODED_TILE_BYTES)
    .ok_or_else(|| CodecError::Png("PNG filtered buffer size exceeds decoded tile limit".into()))?;

    let filtered = inflate_to_vec(compressed_idat, expected_filtered, DeflateWrapper::Zlib)?;
    if filtered.len() != expected_filtered {
        return Err(CodecError::Png(format!(
            "PNG IDAT length mismatch: expected {expected_filtered} bytes, got {}",
            filtered.len()
        )));
    }

    Ok(ParsedPng {
        ihdr,
        palette,
        trns,
        filtered,
    })
}

/// Decode a PNG payload into raw unfiltered sample bytes without 8-bit truncation or sub-byte
/// contrast rescaling, and allowing wide 1-D strips (`N×1`) bounded by `MAX_DECODED_TILE_BYTES`.
///
/// Used by WMO GRIB2 Data Representation Template `5.41` (PNG packing).
pub fn decode_png_raw_samples(src: &[u8]) -> Result<RawPngSamples, CodecError> {
    let ParsedPng {
        ihdr,
        mut filtered,
        ..
    } = parse_png_and_inflate(src, true)?;

    let w = ihdr.width as usize;
    let h = ihdr.height as usize;
    let bpp_bits = ihdr.bits_per_pixel();
    let filter_bpp = ihdr.filter_bpp();
    let row_bytes = (w * bpp_bits).div_ceil(8);
    let mut raw = vec![0u8; h * row_bytes];
    let mut fpos = 0usize;

    if ihdr.interlace == 0 {
        let stride = 1 + row_bytes;
        for y in 0..h {
            let cur_start = fpos + 1;
            let cur_end = cur_start + row_bytes;
            let filter = filtered[fpos];
            if y == 0 {
                unfilter_scanline(filter, &mut filtered[cur_start..cur_end], &[], filter_bpp)?;
            } else {
                let prev_start = fpos - row_bytes;
                let (before, cur_and_after) = filtered.split_at_mut(cur_start);
                let prev = &before[prev_start..prev_start + row_bytes];
                unfilter_scanline(filter, &mut cur_and_after[..row_bytes], prev, filter_bpp)?;
            }
            raw[y * row_bytes..(y + 1) * row_bytes].copy_from_slice(&filtered[cur_start..cur_end]);
            fpos += stride;
        }
    } else {
        for pass in 0..7 {
            let x0 = ADAM7_X0[pass] as usize;
            let y0 = ADAM7_Y0[pass] as usize;
            let xstep = ADAM7_XSTEP[pass] as usize;
            let ystep = ADAM7_YSTEP[pass] as usize;
            if x0 >= w || y0 >= h {
                continue;
            }
            let pw = (w - x0).div_ceil(xstep);
            let ph = (h - y0).div_ceil(ystep);
            let p_row_bytes = (pw * bpp_bits).div_ceil(8);
            let stride = 1 + p_row_bytes;
            for py in 0..ph {
                let cur_start = fpos + 1;
                let cur_end = cur_start + p_row_bytes;
                let filter = filtered[fpos];
                if py == 0 {
                    unfilter_scanline(filter, &mut filtered[cur_start..cur_end], &[], filter_bpp)?;
                } else {
                    let prev_start = fpos - p_row_bytes;
                    let (before, cur_and_after) = filtered.split_at_mut(cur_start);
                    let prev = &before[prev_start..prev_start + p_row_bytes];
                    unfilter_scanline(filter, &mut cur_and_after[..p_row_bytes], prev, filter_bpp)?;
                }
                let row = &filtered[cur_start..cur_end];
                let dst_y = y0 + py * ystep;
                let dst_row = &mut raw[dst_y * row_bytes..(dst_y + 1) * row_bytes];
                if ihdr.bit_depth < 8 {
                    for px in 0..pw {
                        let v = read_packed_sample(row, px, ihdr.bit_depth);
                        write_packed_sample(dst_row, x0 + px * xstep, ihdr.bit_depth, v);
                    }
                } else {
                    let px_bytes = bpp_bits / 8;
                    for px in 0..pw {
                        let dst_x = x0 + px * xstep;
                        dst_row[dst_x * px_bytes..(dst_x + 1) * px_bytes]
                            .copy_from_slice(&row[px * px_bytes..(px + 1) * px_bytes]);
                    }
                }
                fpos += stride;
            }
        }
    }

    Ok(RawPngSamples {
        width: ihdr.width,
        height: ihdr.height,
        bit_depth: ihdr.bit_depth,
        color_type: ihdr.color_type,
        data: raw,
    })
}

/// Decode a PNG payload into a compact [`DecodedImage`] (`1` Gray, `3` RGB, or `4` RGBA channels).
pub fn decode_png_image(src: &[u8]) -> Result<DecodedImage, CodecError> {
    let ParsedPng {
        ihdr,
        palette,
        trns,
        mut filtered,
    } = parse_png_and_inflate(src, false)?;
    let bpp_bits = ihdr.bits_per_pixel();

    let has_trns = trns.as_ref().is_some_and(|t| match ihdr.color_type {
        3 => t.iter().any(|&a| a < 255),
        0 => t.len() >= 2,
        2 => t.len() >= 6,
        _ => false,
    });
    let out_channels: u8 = match ihdr.color_type {
        0 if !has_trns => 1,
        2 | 3 if !has_trns => 3,
        _ => 4,
    };
    let w = ihdr.width as usize;
    let h = ihdr.height as usize;
    let ch = out_channels as usize;
    let mut pixels = vec![0u8; w * h * ch];
    let filter_bpp = ihdr.filter_bpp();

    let trns_gray_key = trns
        .as_deref()
        .filter(|t| ihdr.color_type == 0 && t.len() >= 2)
        .map(|t| u16::from_be_bytes([t[0], t[1]]));
    let trns_rgb_key = trns
        .as_deref()
        .filter(|t| ihdr.color_type == 2 && t.len() >= 6)
        .map(|t| {
            [
                u16::from_be_bytes([t[0], t[1]]),
                u16::from_be_bytes([t[2], t[3]]),
                u16::from_be_bytes([t[4], t[5]]),
            ]
        });

    let write_pixel = |pixels: &mut [u8],
                       dst_x: usize,
                       dst_y: usize,
                       row: &[u8],
                       src_x: usize|
     -> Result<(), CodecError> {
        let out_off = (dst_y * w + dst_x) * ch;
        match (ihdr.color_type, ihdr.bit_depth) {
            (0, 8) => {
                let g = row[src_x];
                if ch == 1 {
                    pixels[out_off] = g;
                } else {
                    let a = if trns_gray_key == Some(g as u16) { 0 } else { 255 };
                    pixels[out_off..out_off + 4].copy_from_slice(&[g, g, g, a]);
                }
            }
            (0, 1 | 2 | 4) => {
                let raw = read_packed_sample(row, src_x, ihdr.bit_depth);
                let g = scale_subbyte_gray(raw, ihdr.bit_depth);
                if ch == 1 {
                    pixels[out_off] = g;
                } else {
                    let a = if trns_gray_key == Some(raw as u16) {
                        0
                    } else {
                        255
                    };
                    pixels[out_off..out_off + 4].copy_from_slice(&[g, g, g, a]);
                }
            }
            (0, 16) => {
                let v16 = u16::from_be_bytes([row[src_x * 2], row[src_x * 2 + 1]]);
                let g = (v16 >> 8) as u8;
                if ch == 1 {
                    pixels[out_off] = g;
                } else {
                    let a = if trns_gray_key == Some(v16) { 0 } else { 255 };
                    pixels[out_off..out_off + 4].copy_from_slice(&[g, g, g, a]);
                }
            }
            (2, 8) => {
                let off = src_x * 3;
                let (r, g, b) = (row[off], row[off + 1], row[off + 2]);
                if ch == 3 {
                    pixels[out_off..out_off + 3].copy_from_slice(&[r, g, b]);
                } else {
                    let a = if trns_rgb_key == Some([r as u16, g as u16, b as u16]) {
                        0
                    } else {
                        255
                    };
                    pixels[out_off..out_off + 4].copy_from_slice(&[r, g, b, a]);
                }
            }
            (2, 16) => {
                let off = src_x * 6;
                let r16 = u16::from_be_bytes([row[off], row[off + 1]]);
                let g16 = u16::from_be_bytes([row[off + 2], row[off + 3]]);
                let b16 = u16::from_be_bytes([row[off + 4], row[off + 5]]);
                let (r, g, b) = ((r16 >> 8) as u8, (g16 >> 8) as u8, (b16 >> 8) as u8);
                if ch == 3 {
                    pixels[out_off..out_off + 3].copy_from_slice(&[r, g, b]);
                } else {
                    let a = if trns_rgb_key == Some([r16, g16, b16]) {
                        0
                    } else {
                        255
                    };
                    pixels[out_off..out_off + 4].copy_from_slice(&[r, g, b, a]);
                }
            }
            (3, bd) => {
                let idx = read_packed_sample(row, src_x, bd) as usize;
                let pal = palette.as_deref().unwrap_or(&[]);
                let [r, g, b] = *pal.get(idx).ok_or_else(|| {
                    CodecError::Png(format!("PNG palette index {idx} out of range"))
                })?;
                if ch == 3 {
                    pixels[out_off..out_off + 3].copy_from_slice(&[r, g, b]);
                } else {
                    let a = trns
                        .as_deref()
                        .and_then(|t| t.get(idx).copied())
                        .unwrap_or(255);
                    pixels[out_off..out_off + 4].copy_from_slice(&[r, g, b, a]);
                }
            }
            (4, 8) => {
                let off = src_x * 2;
                let (g, a) = (row[off], row[off + 1]);
                pixels[out_off..out_off + 4].copy_from_slice(&[g, g, g, a]);
            }
            (4, 16) => {
                let off = src_x * 4;
                let g = row[off];
                let a = row[off + 2];
                pixels[out_off..out_off + 4].copy_from_slice(&[g, g, g, a]);
            }
            (6, 8) => {
                let off = src_x * 4;
                pixels[out_off..out_off + 4].copy_from_slice(&row[off..off + 4]);
            }
            (6, 16) => {
                let off = src_x * 8;
                pixels[out_off..out_off + 4].copy_from_slice(&[
                    row[off],
                    row[off + 2],
                    row[off + 4],
                    row[off + 6],
                ]);
            }
            _ => unreachable!(),
        }
        Ok(())
    };

    let mut fpos = 0usize;
    if ihdr.interlace == 0 {
        let row_bytes = (w * bpp_bits).div_ceil(8);
        let stride = 1 + row_bytes;
        for y in 0..h {
            let cur_start = fpos + 1;
            let cur_end = cur_start + row_bytes;
            let filter = filtered[fpos];
            if y == 0 {
                unfilter_scanline(filter, &mut filtered[cur_start..cur_end], &[], filter_bpp)?;
            } else {
                let prev_start = fpos - row_bytes;
                let (before, cur_and_after) = filtered.split_at_mut(cur_start);
                let prev = &before[prev_start..prev_start + row_bytes];
                unfilter_scanline(filter, &mut cur_and_after[..row_bytes], prev, filter_bpp)?;
            }
            let row = &filtered[cur_start..cur_end];
            if ihdr.color_type == 6 && ihdr.bit_depth == 8 && ch == 4 {
                pixels[y * w * 4..(y + 1) * w * 4].copy_from_slice(row);
            } else if ihdr.color_type == 2 && ihdr.bit_depth == 8 && ch == 3 {
                pixels[y * w * 3..(y + 1) * w * 3].copy_from_slice(row);
            } else if ihdr.color_type == 0 && ihdr.bit_depth == 8 && ch == 1 {
                pixels[y * w..(y + 1) * w].copy_from_slice(row);
            } else {
                for x in 0..w {
                    write_pixel(&mut pixels, x, y, row, x)?;
                }
            }
            fpos += stride;
        }
    } else {
        for pass in 0..7 {
            let x0 = ADAM7_X0[pass] as usize;
            let y0 = ADAM7_Y0[pass] as usize;
            let xstep = ADAM7_XSTEP[pass] as usize;
            let ystep = ADAM7_YSTEP[pass] as usize;
            if x0 >= w || y0 >= h {
                continue;
            }
            let pw = (w - x0).div_ceil(xstep);
            let ph = (h - y0).div_ceil(ystep);
            let row_bytes = (pw * bpp_bits).div_ceil(8);
            let stride = 1 + row_bytes;
            for py in 0..ph {
                let cur_start = fpos + 1;
                let cur_end = cur_start + row_bytes;
                let filter = filtered[fpos];
                if py == 0 {
                    unfilter_scanline(filter, &mut filtered[cur_start..cur_end], &[], filter_bpp)?;
                } else {
                    let prev_start = fpos - row_bytes;
                    let (before, cur_and_after) = filtered.split_at_mut(cur_start);
                    let prev = &before[prev_start..prev_start + row_bytes];
                    unfilter_scanline(filter, &mut cur_and_after[..row_bytes], prev, filter_bpp)?;
                }
                let row = &filtered[cur_start..cur_end];
                let dst_y = y0 + py * ystep;
                for px in 0..pw {
                    write_pixel(&mut pixels, x0 + px * xstep, dst_y, row, px)?;
                }
                fpos += stride;
            }
        }
    }

    Ok(DecodedImage {
        width: ihdr.width,
        height: ihdr.height,
        channels: out_channels,
        pixels,
    })
}

/// Convenience wrapper decoding any PNG into RGBA8 `(width, height, rgba_bytes)`.
pub fn decode_png_rgba(src: &[u8]) -> Result<(u32, u32, Vec<u8>), CodecError> {
    let img = decode_png_image(src)?;
    let rgba = match img.channels {
        4 => img.pixels,
        3 => {
            let mut out = Vec::with_capacity((img.width as usize) * (img.height as usize) * 4);
            for c in img.pixels.chunks_exact(3) {
                out.extend_from_slice(&[c[0], c[1], c[2], 255]);
            }
            out
        }
        1 => {
            let mut out = Vec::with_capacity((img.width as usize) * (img.height as usize) * 4);
            for &g in &img.pixels {
                out.extend_from_slice(&[g, g, g, 255]);
            }
            out
        }
        _ => unreachable!(),
    };
    Ok((img.width, img.height, rgba))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_png(width: u32, height: u32, bit_depth: u8, color_type: u8, filtered: &[u8]) -> Vec<u8> {
        let mut out = Vec::from(PNG_SIG);
        let push_chunk = |dst: &mut Vec<u8>, ctype: &[u8; 4], payload: &[u8]| {
            dst.extend_from_slice(&(payload.len() as u32).to_be_bytes());
            dst.extend_from_slice(ctype);
            dst.extend_from_slice(payload);
            let mut h = crc32fast::Hasher::new();
            h.update(ctype);
            h.update(payload);
            dst.extend_from_slice(&h.finalize().to_be_bytes());
        };
        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&width.to_be_bytes());
        ihdr.extend_from_slice(&height.to_be_bytes());
        ihdr.push(bit_depth);
        ihdr.push(color_type);
        ihdr.push(0); // compression
        ihdr.push(0); // filter
        ihdr.push(0); // interlace
        push_chunk(&mut out, b"IHDR", &ihdr);
        let idat = crate::compress_zlib(filtered).unwrap();
        push_chunk(&mut out, b"IDAT", &idat);
        push_chunk(&mut out, b"IEND", &[]);
        out
    }

    #[test]
    fn raw_samples_preserves_16bit_subbyte_and_wide_1d_strips() {
        // 16-bit grayscale (color_type=0, bit_depth=16): exact low bytes preserved (unlike decode_png_image).
        let filtered_16 = [0u8, 0x01, 0x23, 0xAB, 0xCD, 2, 0x00, 0x01, 0x00, 0x01];
        let png16 = make_png(2, 2, 16, 0, &filtered_16);
        let raw16 = decode_png_raw_samples(&png16).unwrap();
        assert_eq!((raw16.width, raw16.height, raw16.bit_depth, raw16.color_type), (2, 2, 16, 0));
        assert_eq!(raw16.data, vec![0x01, 0x23, 0xAB, 0xCD, 0x01, 0x24, 0xAB, 0xCE]);

        // 4-bit grayscale (no *17 contrast rescaling).
        let filtered_4 = [0u8, 0x12, 0x34];
        let png4 = make_png(4, 1, 4, 0, &filtered_4);
        let raw4 = decode_png_raw_samples(&png4).unwrap();
        assert_eq!(raw4.data, vec![0x12, 0x34]);

        // 24-bit RGB (color_type=2, bit_depth=8).
        let filtered_24 = [0u8, 0x01, 0x02, 0x03, 0x10, 0x20, 0x30];
        let png24 = make_png(2, 1, 8, 2, &filtered_24);
        let raw24 = decode_png_raw_samples(&png24).unwrap();
        assert_eq!(raw24.data, vec![0x01, 0x02, 0x03, 0x10, 0x20, 0x30]);

        // Wide 20_000 x 1 1-D strip (> MAX_PNG_DIM = 16_384) succeeds in raw decoder,
        // while decode_png_image still enforces MAX_PNG_DIM.
        let mut wide_filtered = vec![0u8; 1 + 20_000 * 2];
        wide_filtered[1] = 0x12;
        wide_filtered[2] = 0x34;
        wide_filtered[1 + 19_999 * 2] = 0xFE;
        wide_filtered[1 + 19_999 * 2 + 1] = 0xDC;
        let png_wide = make_png(20_000, 1, 16, 0, &wide_filtered);
        assert!(decode_png_image(&png_wide).is_err());
        let raw_wide = decode_png_raw_samples(&png_wide).unwrap();
        assert_eq!(raw_wide.data.len(), 40_000);
        assert_eq!(&raw_wide.data[0..2], &[0x12, 0x34]);
        assert_eq!(&raw_wide.data[39_998..40_000], &[0xFE, 0xDC]);
    }
}
