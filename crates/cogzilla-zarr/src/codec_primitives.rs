//! Low-level Zarr codec primitives shared across `codecs`, `blosc`, `scientific`, `sharding`, and
//! `virtual_store`.

use crate::ZarrError;

/// Upper bound on any single decoded chunk (128 MiB) to guard against zip-bomb chunks.
pub const MAX_DECODED_CHUNK_BYTES: usize = 128 * 1024 * 1024;

/// LZ4 raw block decoder, appending at most `max_out` bytes to `out`.
///
/// Delegates to [`blosc_decode::lz4::decompress_append`], which avoids pre-zeroing `max_out`
/// bytes on literal-heavy blocks and caps pre-allocation on compressed blocks.
pub fn decompress_lz4_block(
    src: &[u8],
    out: &mut Vec<u8>,
    max_out: usize,
    chunk_key: &str,
) -> Result<(), ZarrError> {
    if src.is_empty() {
        return Ok(());
    }
    blosc_decode::lz4::decompress_append(src, out, max_out)
        .map(|_| ())
        .map_err(|error| match error {
            // The raw decoder reports only that the cap was crossed.
            blosc_decode::lz4::Error::OutputTooSmall => ZarrError::ChunkTooLarge {
                chunk_key: chunk_key.into(),
                bytes: max_out.saturating_add(1),
                cap: max_out,
            },
            _ => ZarrError::Codec {
                codec: "lz4".into(),
                chunk_key: chunk_key.into(),
                detail: error.to_string(),
            },
        })
}

/// Byte-unshuffle (inverse of `numcodecs.Shuffle` and Blosc byte-shuffle) into a caller-supplied
/// destination buffer (resized to `src.len()`, reusing its existing allocation without zeroing
/// when `dst.len() >= src.len()`).
pub fn unshuffle_bytes_into(
    src: &[u8],
    dst: &mut Vec<u8>,
    elem_size: usize,
    chunk_key: &str,
) -> Result<(), ZarrError> {
    if elem_size == 0
        && let Err(err) = blosc_decode::shuffle::unshuffle_into(&[], &mut [], 0)
    {
        return Err(ZarrError::Codec {
            codec: "shuffle".into(),
            chunk_key: chunk_key.into(),
            detail: err.to_string(),
        });
    }
    dst.resize(src.len(), 0);
    blosc_decode::shuffle::unshuffle_into(src, dst, elem_size).map_err(|e| ZarrError::Codec {
        codec: "shuffle".into(),
        chunk_key: chunk_key.into(),
        detail: e.to_string(),
    })
}

/// Byte-unshuffle (inverse of `numcodecs.Shuffle` and Blosc byte-shuffle).
pub fn unshuffle_bytes(
    src: &[u8],
    elem_size: usize,
    chunk_key: &str,
) -> Result<Vec<u8>, ZarrError> {
    blosc_decode::shuffle::unshuffle_bytes(src, elem_size).map_err(|e| ZarrError::Codec {
        codec: "shuffle".into(),
        chunk_key: chunk_key.into(),
        detail: e.to_string(),
    })
}

/// Bit-unshuffle a buffer into a caller-supplied destination buffer (resized to `src.len()`,
/// reusing its existing allocation without zeroing when `dst.len() >= src.len()`), using `scratch`
/// for non-standard element widths (`elem_size` not in `{1, 2, 4, 8, 16}`).
///
/// Groups of 8 elements (`8 * elem_size` bytes) have their bits transposed across the 8 elements;
/// trailing elements `< 8` are byte-unshuffled, and any remaining bytes `< elem_size` are copied.
pub fn unbitshuffle_bytes_into(
    src: &[u8],
    dst: &mut Vec<u8>,
    scratch: &mut Vec<u8>,
    elem_size: usize,
    chunk_key: &str,
) -> Result<(), ZarrError> {
    blosc_decode::shuffle::unbitshuffle_bytes_into(src, dst, elem_size, scratch).map_err(|e| {
        ZarrError::Codec {
            codec: "bitshuffle".into(),
            chunk_key: chunk_key.into(),
            detail: e.to_string(),
        }
    })
}

/// Bit-unshuffle a buffer whose bits were transposed across all of its elements.
pub fn unbitshuffle_bytes(
    src: &[u8],
    elem_size: usize,
    chunk_key: &str,
) -> Result<Vec<u8>, ZarrError> {
    blosc_decode::shuffle::unbitshuffle_bytes(src, elem_size).map_err(|e| ZarrError::Codec {
        codec: "bitshuffle".into(),
        chunk_key: chunk_key.into(),
        detail: e.to_string(),
    })
}

/// Castagnoli CRC32C (polynomial `0x82F63B78`) used by Zarr v3 `crc32c` codecs.
///
/// Hardware-accelerated on x86-64 (SSE 4.2) and aarch64 (CRC extension), with a
/// table-driven software path elsewhere, including wasm32.
pub(crate) use crc32c::crc32c;

#[cfg(test)]
mod crc32c_tests;

#[cfg(test)]
mod shuffle_tests;
