//! Thin `CodecError` wrapper around the standalone `tifflzw` crate.

use crate::CodecError;

fn map_err(e: tifflzw::Error) -> CodecError {
    match e {
        tifflzw::Error::InvalidStream(msg) => CodecError::Lzw(msg),
        tifflzw::Error::OutputOverflow { capacity, required } => CodecError::SizeMismatch {
            expected: capacity,
            got: required,
        },
        other => CodecError::Lzw(lzw_static_msg(&other)),
    }
}

fn lzw_static_msg(e: &tifflzw::Error) -> &'static str {
    match e {
        tifflzw::Error::MissingEoi => "LZW stream ended without EOI",
        _ => "invalid TIFF LZW stream",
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
        self.0.decode_prefix(src, out).map_err(map_err)
    }

    pub(super) fn decode_into(
        &mut self,
        src: &[u8],
        out: &mut [u8],
        allow_prefix: bool,
    ) -> Result<usize, CodecError> {
        if allow_prefix {
            self.0.decode_prefix(src, out).map_err(map_err)
        } else {
            match self.0.decode_complete(src, out) {
                Ok(n) => Ok(n),
                // Tolerate streams missing a trailing EOI when they did not overflow `out`:
                // exact-size blocks decode cleanly and truncated streams surface `SizeMismatch`
                // from the caller's length check.
                Err(tifflzw::Error::MissingEoi) => self.0.decode_prefix(src, out).map_err(map_err),
                Err(e) => Err(map_err(e)),
            }
        }
    }
}
