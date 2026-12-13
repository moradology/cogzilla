//! Thin `CodecError` wrapper around the standalone `jxlite` JPEG-XL Modular encoder crate.

use crate::CodecError;

pub use jxlite::{AlphaMode, JxlBitDepth, JxlEncodeOptions, JxlPlanes};

fn map_err(e: jxlite::Error) -> CodecError {
    match e {
        jxlite::Error::InvalidInput(msg) => CodecError::Jxl(msg),
        jxlite::Error::SizeMismatch { expected, got } => CodecError::SizeMismatch { expected, got },
        jxlite::Error::Unsupported(msg) => CodecError::Unsupported(msg),
    }
}

/// Encode an interleaved 8-bit RGBA image to a JPEG-XL Modular codestream.
pub fn encode_jxl_rgba8(
    src: &[u8],
    width: u32,
    height: u32,
    quality: Option<f32>,
    lossless: bool,
) -> Result<Vec<u8>, CodecError> {
    jxlite::encode_jxl_rgba8(src, width, height, quality, lossless).map_err(map_err)
}

/// Encode an all-transparent RGBA8 tile to a minimal JPEG-XL Modular codestream.
pub fn encode_jxl_empty_rgba8(width: u32, height: u32) -> Result<Vec<u8>, CodecError> {
    jxlite::encode_jxl_empty_rgba8(width, height).map_err(map_err)
}

/// Encode an interleaved 8-bit RGB image to a JPEG-XL Modular codestream.
pub fn encode_jxl_rgb8(
    src: &[u8],
    width: u32,
    height: u32,
    quality: Option<f32>,
    lossless: bool,
) -> Result<Vec<u8>, CodecError> {
    jxlite::encode_jxl_rgb8(src, width, height, quality, lossless).map_err(map_err)
}

/// Encode an interleaved 8-bit GrayAlpha image to a JPEG-XL Modular codestream.
pub fn encode_jxl_gray_alpha8(
    src: &[u8],
    width: u32,
    height: u32,
    quality: Option<f32>,
    lossless: bool,
) -> Result<Vec<u8>, CodecError> {
    jxlite::encode_jxl_gray_alpha8(src, width, height, quality, lossless).map_err(map_err)
}

/// Encode planar multi-band data (uint8/uint16/int16/float32) to a JPEG-XL Modular codestream.
pub fn encode_jxl_planes(
    planes: JxlPlanes<'_>,
    width: u32,
    height: u32,
    bit_depth: JxlBitDepth,
    options: JxlEncodeOptions,
) -> Result<Vec<u8>, CodecError> {
    jxlite::encode_jxl_planes(planes, width, height, bit_depth, options).map_err(map_err)
}
