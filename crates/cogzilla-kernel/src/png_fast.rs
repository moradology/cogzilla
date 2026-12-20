//! Fast PNG encoding helpers built on the standalone `pnjet` crate's [`pnjet::Encoder`].
//!
//! Callers Sub-filter scanlines into a scratch buffer (fused with their per-pixel render loops)
//! and hand the prefiltered rows to [`pnjet::Encoder::encode_filtered`] /
//! [`pnjet::Encoder::encode_indexed_filtered`]. A thread-local encoder is reused so the
//! compressor state is allocated once per thread.

use std::cell::RefCell;

use bytes::Bytes;
pub use pnjet::{BitDepth, ColorType, Encoder, Error};

thread_local! {
    static ENCODER: RefCell<Encoder> = RefCell::new(Encoder::new());
}

fn with_encoder<R>(f: impl FnOnce(&mut Encoder) -> R) -> R {
    ENCODER.with(|enc| match enc.try_borrow_mut() {
        Ok(mut enc) => f(&mut enc),
        // Re-entrant use (should not happen); fall back to a fresh encoder.
        Err(_) => f(&mut Encoder::new()),
    })
}

fn color_type_from_code(color_type: u8) -> ColorType {
    match color_type {
        0 => ColorType::Gray,
        2 => ColorType::Rgb,
        3 => ColorType::Indexed,
        4 => ColorType::GrayAlpha,
        6 => ColorType::Rgba,
        other => panic!("png_fast: unsupported PNG colour type {other}"),
    }
}

fn bit_depth_from_bits(bits: u8) -> BitDepth {
    match bits {
        1 => BitDepth::One,
        2 => BitDepth::Two,
        4 => BitDepth::Four,
        8 => BitDepth::Eight,
        16 => BitDepth::Sixteen,
        other => panic!("png_fast: unsupported PNG bit depth {other}"),
    }
}

#[inline(always)]
fn filter_sub_row<const BPP: usize>(src: &[u8], dst: &mut [u8]) {
    let len = src.len();
    assert!(
        dst.len() > len,
        "png_fast: filter_sub_row dst too short ({} <= {len})",
        dst.len()
    );
    dst[0] = 1; // PNG Sub filter type byte
    let out = &mut dst[1..1 + len];
    let head = BPP.min(len);
    out[..head].copy_from_slice(&src[..head]);
    for i in BPP..len {
        out[i] = src[i].wrapping_sub(src[i - BPP]);
    }
}

/// Apply the PNG Sub filter to an RGBA8 scanline (`bpp = 4`); writes the leading filter byte (`1`)
/// at `dst_filtered[0]` and filtered bytes into `dst_filtered[1..1 + src_rgba.len()]`.
#[inline]
pub fn filter_sub_rgba_row(src_rgba: &[u8], dst_filtered: &mut [u8]) {
    filter_sub_row::<4>(src_rgba, dst_filtered);
}

/// Apply the PNG Sub filter to an RGB8 scanline (`bpp = 3`); writes the leading filter byte (`1`)
/// at `dst_filtered[0]` and filtered bytes into `dst_filtered[1..1 + src_rgb.len()]`.
#[inline]
pub fn filter_sub_rgb_row(src_rgb: &[u8], dst_filtered: &mut [u8]) {
    filter_sub_row::<3>(src_rgb, dst_filtered);
}

/// Apply the PNG Sub filter to an 8-bit gray/indexed scanline (`bpp = 1`), including the leading
/// filter byte (`1`).
#[inline]
pub fn filter_sub_u8_row(src: &[u8], dst_filtered: &mut [u8]) {
    filter_sub_row::<1>(src, dst_filtered);
}

/// Apply the PNG Sub filter to a Gray+Alpha8 scanline (`bpp = 2`), including the leading filter
/// byte (`1`).
#[inline]
pub fn filter_sub_ga_row(src_ga: &[u8], dst_filtered: &mut [u8]) {
    filter_sub_row::<2>(src_ga, dst_filtered);
}

/// Ensure `width x height` fits within `pnjet 0.2`'s `MAX_DECODED_BYTES` limit (256 MiB, where
/// RGBA, GrayAlpha, and indexed+tRNS each count as 4 bytes/pixel).
pub fn check_png_dimensions(width: u32, height: u32) -> Result<(), cogzilla_codec::CodecError> {
    if u64::from(width) * u64::from(height) * 4 > pnjet::MAX_DECODED_BYTES as u64 {
        return Err(cogzilla_codec::CodecError::Unsupported(format!(
            "PNG encoder rejects {width}x{height} image (exceeds {} MiB limit)",
            pnjet::MAX_DECODED_BYTES / (1024 * 1024)
        )));
    }
    Ok(())
}

/// Ensure `scratch` holds at least `filtered_len` initialized bytes for PNG-filtered scanlines.
#[inline]
pub fn prepare_png_scratch(scratch: &mut Vec<u8>, filtered_len: usize) {
    if scratch.len() < filtered_len {
        scratch.resize(filtered_len, 0);
    }
}

/// Encode prefiltered 8-bit scanlines (each row prefixed with its filter byte) as a PNG.
///
/// # Panics
///
/// Panics if the dimensions, colour type, or buffer length are invalid (internal invariant).
pub fn encode_filtered_png(width: u32, height: u32, color_type: u8, filtered: &[u8]) -> Bytes {
    encode_filtered_png_depth(width, height, color_type, 8, filtered)
}

/// Encode prefiltered scanlines at `bit_depth` as a PNG.
///
/// # Panics
///
/// Panics if the dimensions, colour type, bit depth, or buffer length are invalid.
pub fn encode_filtered_png_depth(
    width: u32,
    height: u32,
    color_type: u8,
    bit_depth: u8,
    filtered: &[u8],
) -> Bytes {
    let color = color_type_from_code(color_type);
    let depth = bit_depth_from_bits(bit_depth);
    let out = with_encoder(|enc| enc.encode_filtered(filtered, width, height, color, depth))
        .unwrap_or_else(|e| panic!("png_fast: prefiltered PNG encode failed: {e}"));
    Bytes::from(out)
}

/// Encode prefiltered 8-bit palette-index scanlines with a `PLTE` (and optional `tRNS`) chunk.
///
/// # Panics
///
/// Panics if the dimensions, palette, or buffer length are invalid.
pub fn encode_indexed_png(
    width: u32,
    height: u32,
    plte: &[u8],
    trns: Option<&[u8]>,
    filtered: &[u8],
) -> Bytes {
    let out = with_encoder(|enc| enc.encode_indexed_filtered(filtered, width, height, plte, trns))
        .unwrap_or_else(|e| panic!("png_fast: indexed PNG encode failed: {e}"));
    Bytes::from(out)
}

/// Encode `scratch[..filtered_len]` prefiltered 8-bit scanlines as a PNG.
#[allow(clippy::ptr_arg, reason = "mirrors prepare_png_scratch's scratch Vec")]
pub fn encode_filtered_png_from_scratch(
    width: u32,
    height: u32,
    color_type: u8,
    scratch: &mut Vec<u8>,
    filtered_len: usize,
) -> Bytes {
    encode_filtered_png(width, height, color_type, &scratch[..filtered_len])
}

/// Indexed counterpart to [`encode_filtered_png_from_scratch`].
#[allow(clippy::ptr_arg, reason = "mirrors prepare_png_scratch's scratch Vec")]
pub fn encode_indexed_png_from_scratch(
    width: u32,
    height: u32,
    plte: &[u8],
    trns: Option<&[u8]>,
    scratch: &mut Vec<u8>,
    filtered_len: usize,
) -> Bytes {
    encode_indexed_png(width, height, plte, trns, &scratch[..filtered_len])
}

/// Fully transparent `size`×`size` RGBA8 PNG (cached by `pnjet` for 256 and 512).
///
/// # Panics
///
/// Panics if `size == 0` (ISO/IEC 15948 forbids zero-dimension PNGs).
pub fn empty_transparent_png(size: u32) -> Bytes {
    Bytes::from(
        pnjet::empty_transparent_png(size)
            .unwrap_or_else(|e| panic!("empty_transparent_png({size}) failed: {e}")),
    )
}
