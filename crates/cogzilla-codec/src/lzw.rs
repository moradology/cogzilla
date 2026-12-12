//! Thin `CodecError` wrapper around the standalone `tifflzw` crate.

use crate::CodecError;

fn map_err(e: tifflzw::Error) -> CodecError {
    match e {
        tifflzw::Error::InvalidStream(msg) => CodecError::Lzw(msg),
        tifflzw::Error::OutputOverflow { capacity, required } => CodecError::SizeMismatch {
            expected: capacity,
            got: required,
        },
    }
}

/// Reusable TIFF LZW decoder backed by [`tifflzw::LzwDecoder`].
#[derive(Debug, Default)]
pub struct LzwDecoder(tifflzw::LzwDecoder);

impl LzwDecoder {
    /// Allocate a fresh TIFF LZW decoder.
    pub fn new() -> Self {
        Self(tifflzw::LzwDecoder::new())
    }

    /// Decode a TIFF LZW bitstream into `out`, returning the number of bytes written.
    pub fn decode(&mut self, src: &[u8], out: &mut [u8]) -> Result<usize, CodecError> {
        self.0.decode(src, out).map_err(map_err)
    }

    pub(super) fn decode_into(
        &mut self,
        src: &[u8],
        out: &mut [u8],
        allow_prefix: bool,
    ) -> Result<usize, CodecError> {
        self.0.decode_into(src, out, allow_prefix).map_err(map_err)
    }
}
