//! Low-level Zarr codec primitives shared across `codecs`, `blosc`, `scientific`, `sharding`, and
//! `virtual_store`.

use crate::ZarrError;

/// Upper bound on any single decoded chunk (128 MiB) to guard against zip-bomb chunks.
pub const MAX_DECODED_CHUNK_BYTES: usize = 128 * 1024 * 1024;

/// LZ4 raw block decoder, appending at most `max_out` bytes to `out`.
///
/// Decoding is done by `lz4_flex` in safe mode, which writes into an initialised slice, so the
/// output is zero-filled first. Two things keep that fill from costing more than the data
/// warrants:
///
/// - The slice is `max_out` capped at 255 times the input length, the most LZ4 can expand it to,
///   so a short input never costs a fill of the caller's whole limit.
/// - A block that is almost all long literal runs (all of it, when LZ4 could not compress the
///   data) is appended by `copy_lz4_sequences` instead, which writes each byte once. For such
///   a block the fill is a large share of the work.
pub fn decompress_lz4_block(
    src: &[u8],
    out: &mut Vec<u8>,
    max_out: usize,
    chunk_key: &str,
) -> Result<(), ZarrError> {
    if src.is_empty() {
        return Ok(());
    }

    let codec_error = |detail| ZarrError::Codec {
        codec: "lz4".into(),
        chunk_key: chunk_key.into(),
        detail,
    };
    let start = out.len();
    // Only a block that is not at least 10% smaller than its output can be literal-heavy.
    if src.len() >= max_out - max_out / 10 && is_literal_heavy_lz4_block(src) {
        if copy_lz4_sequences(src, out, max_out).is_some() {
            return Ok(());
        }
        // Malformed or too long: `lz4_flex` reports which.
        out.truncate(start);
    }
    let room = max_out.min(src.len().saturating_mul(255));
    out.try_reserve_exact(room)
        .map_err(|error| codec_error(error.to_string()))?;
    out.resize(start + room, 0);
    match blosc_decode::lz4::decompress_into(src, &mut out[start..]) {
        Ok(written) => {
            out.truncate(start + written);
            Ok(())
        }
        Err(error) => {
            out.truncate(start);
            Err(codec_error(error.to_string()))
        }
    }
}

/// One sequence of an LZ4 block: a literal run, then a match as `(offset, length)`. The last
/// sequence of a block has no match.
struct Lz4Sequence<'a> {
    literals: &'a [u8],
    back_reference: Option<(usize, usize)>,
    /// Encoded length of the sequence.
    len: usize,
}

/// Parse the sequence at the start of `src`, the rest of an LZ4 block. `None` when the input
/// ends inside the sequence or right after its match.
fn parse_lz4_sequence(src: &[u8]) -> Option<Lz4Sequence<'_>> {
    // A length is the token's 4 bits, extended while the bytes that follow are all set.
    let length = |nibble: u8, pos: &mut usize| {
        let mut len = nibble as usize;
        if nibble == 15 {
            // A long literal run has one 0xFF per 255 bytes: take those eight at a time.
            while src.get(*pos..*pos + 8) == Some(&[255; 8][..]) {
                len += 8 * 255;
                *pos += 8;
            }
            loop {
                let byte = *src.get(*pos)?;
                *pos += 1;
                len += byte as usize;
                if byte != 255 {
                    break;
                }
            }
        }
        Some(len)
    };
    let token = *src.first()?;
    let mut pos = 1;
    let literal_len = length(token >> 4, &mut pos)?;
    let literals = src.get(pos..pos.checked_add(literal_len)?)?;
    pos += literal_len;
    let mut back_reference = None;
    if pos < src.len() {
        let offset = u16::from_le_bytes(*src[pos..].first_chunk::<2>()?) as usize;
        pos += 2;
        back_reference = Some((offset, 4 + length(token & 0x0F, &mut pos)?));
        if pos == src.len() {
            return None;
        }
    }
    Some(Lz4Sequence {
        literals,
        back_reference,
        len: pos,
    })
}

/// Whether a well-formed LZ4 block has at most 32 sequences with a literal run under 1 KiB.
/// The walk reads sequence headers only and stops at the 33rd such sequence.
fn is_literal_heavy_lz4_block(mut src: &[u8]) -> bool {
    let mut short_runs = 0;
    while !src.is_empty() {
        let Some(sequence) = parse_lz4_sequence(src) else {
            return false;
        };
        short_runs += u32::from(sequence.literals.len() < 1024);
        if short_runs > 32 {
            return false;
        }
        src = &src[sequence.len..];
    }
    true
}

/// Decode the LZ4 block `src` by appending its sequences to `out`. `None` when the block is
/// malformed or decodes to more than `max_out` bytes; `out` then holds a partial result.
fn copy_lz4_sequences(mut src: &[u8], out: &mut Vec<u8>, max_out: usize) -> Option<()> {
    let start = out.len();
    while !src.is_empty() {
        let sequence = parse_lz4_sequence(src)?;
        if sequence.literals.len() > max_out - (out.len() - start) {
            return None;
        }
        out.extend_from_slice(sequence.literals);
        if let Some((offset, match_len)) = sequence.back_reference {
            let written = out.len() - start;
            if offset == 0 || offset > written || match_len > max_out - written {
                return None;
            }
            let from = out.len() - offset;
            if offset >= match_len {
                out.extend_from_within(from..from + match_len);
            } else {
                // The match overlaps its own output.
                for index in from..from + match_len {
                    out.push(out[index]);
                }
            }
        }
        src = &src[sequence.len..];
    }
    Some(())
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
    blosc_decode::shuffle::unshuffle_bytes_into(src, dst, elem_size).map_err(|e| ZarrError::Codec {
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
