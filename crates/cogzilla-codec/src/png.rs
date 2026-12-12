//! Thin `CodecError` wrapper around the standalone `pnjet` PNG decoder crate.

use crate::{CodecError, DecodedImage};

fn map_err(e: pnjet::Error) -> CodecError {
    match e {
        pnjet::Error::Png(msg) => CodecError::Png(msg),
    }
}

pub(super) fn dimensions(src: &[u8]) -> Result<(u32, u32), CodecError> {
    pnjet::dimensions(src).map_err(map_err)
}

/// Decode a PNG stream into a [`DecodedImage`] (Gray, GrayAlpha, RGB, or RGBA).
pub fn decode_png_image(src: &[u8]) -> Result<DecodedImage, CodecError> {
    let img = pnjet::decode_png_image(src).map_err(map_err)?;
    Ok(DecodedImage {
        width: img.width,
        height: img.height,
        channels: img.channels,
        pixels: img.pixels,
    })
}

/// Decode a PNG stream into an 8-bit RGBA buffer `(width, height, rgba)`.
pub fn decode_png_rgba(src: &[u8]) -> Result<(u32, u32, Vec<u8>), CodecError> {
    pnjet::decode_png_rgba(src).map_err(map_err)
}
