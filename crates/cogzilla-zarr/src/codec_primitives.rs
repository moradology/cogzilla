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
///   data) is appended by [`copy_lz4_sequences`] instead, which writes each byte once. For such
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
    match lz4_flex::block::decompress_into(src, &mut out[start..]) {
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

/// Byte-unshuffle (inverse of `numcodecs.Shuffle` and Blosc byte-shuffle).
pub fn unshuffle_bytes(
    src: &[u8],
    elem_size: usize,
    chunk_key: &str,
) -> Result<Vec<u8>, ZarrError> {
    if elem_size == 0 {
        return Err(ZarrError::Codec {
            codec: "shuffle".into(),
            chunk_key: chunk_key.into(),
            detail: "elementsize must be >= 1".into(),
        });
    }
    if elem_size == 1 || src.is_empty() {
        return Ok(src.to_vec());
    }
    let count = src.len() / elem_size;
    let rem = src.len() % elem_size;
    let mut out = vec![0u8; src.len()];
    for i in 0..count {
        for b in 0..elem_size {
            out[i * elem_size + b] = src[b * count + i];
        }
    }
    if rem > 0 {
        let tail = count * elem_size;
        out[tail..].copy_from_slice(&src[tail..]);
    }
    Ok(out)
}

/// Bit-unshuffle a buffer whose bits were transposed across all of its elements.
///
/// Groups of 8 elements (`8 * elem_size` bytes) have their bits transposed across the 8 elements;
/// trailing elements `< 8` are byte-unshuffled, and any remaining bytes `< elem_size` are copied.
///
/// Blosc does not use the trailing-element rule: c-blosc stores a block whose element count is
/// not a multiple of 8 as-is. `blosc::decompress_blosc` therefore calls this only for blocks
/// with a multiple-of-8 element count and copies the others.
pub fn unbitshuffle_bytes(
    src: &[u8],
    elem_size: usize,
    chunk_key: &str,
) -> Result<Vec<u8>, ZarrError> {
    if elem_size == 0 {
        return Err(ZarrError::Codec {
            codec: "bitshuffle".into(),
            chunk_key: chunk_key.into(),
            detail: "elementsize must be >= 1".into(),
        });
    }
    if src.is_empty() {
        return Ok(Vec::new());
    }
    let n_elems = src.len() / elem_size;
    let block_elems = (n_elems / 8) * 8;
    let block_bytes = block_elems * elem_size;
    let mut out = vec![0u8; src.len()];

    // Bit-untranspose the main 8-element-aligned region:
    // Bit `bit_idx` (0..8*elem_size) of element `elem_idx` (0..block_elems) is stored at
    // bit `(elem_idx % 8)` of byte `(bit_idx * (block_elems / 8) + elem_idx / 8)`.
    let n_groups = block_elems / 8;
    let n_bits = elem_size * 8;
    for g in 0..n_groups {
        let base_elem = g * 8;
        for bit in 0..n_bits {
            let src_byte = src[bit * n_groups + g];
            if src_byte == 0 {
                continue;
            }
            let dst_byte_in_elem = bit / 8;
            let dst_bit_mask = 1u8 << (bit % 8);
            for lane in 0..8 {
                if (src_byte & (1u8 << lane)) != 0 {
                    out[(base_elem + lane) * elem_size + dst_byte_in_elem] |= dst_bit_mask;
                }
            }
        }
    }

    // Trailing elements (< 8) are byte-unshuffled (standalone `bitshuffle` codec only; see above).
    let rem_elems = n_elems - block_elems;
    if rem_elems > 0 {
        let rem_bytes = rem_elems * elem_size;
        let tail_src = &src[block_bytes..block_bytes + rem_bytes];
        let tail_out = unshuffle_bytes(tail_src, elem_size, chunk_key)?;
        out[block_bytes..block_bytes + rem_bytes].copy_from_slice(&tail_out);
    }

    // Any leftover bytes (< elem_size) are copied verbatim.
    let covered = n_elems * elem_size;
    if covered < src.len() {
        out[covered..].copy_from_slice(&src[covered..]);
    }
    Ok(out)
}

/// Castagnoli CRC32C (polynomial `0x82F63B78`) used by Zarr v3 `crc32c` codecs.
///
/// Hardware-accelerated on x86-64 (SSE 4.2) and aarch64 (CRC extension), with a
/// table-driven software path elsewhere, including wasm32.
pub(crate) use crc32c::crc32c;

#[cfg(test)]
mod crc32c_tests {
    use super::crc32c;

    /// The bit-at-a-time loop this crate used before, kept as the reference.
    fn reference(data: &[u8]) -> u32 {
        let mut crc = !0u32;
        for &byte in data {
            crc ^= byte as u32;
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0x82F6_3B78 & mask);
            }
        }
        !crc
    }

    #[test]
    fn known_vectors() {
        assert_eq!(crc32c(b""), 0);
        assert_eq!(crc32c(b"123456789"), 0xE306_9283);
        assert_eq!(crc32c(&[0u8; 32]), 0x8A91_36AA);
        assert_eq!(crc32c(&[0xFFu8; 32]), 0x62A8_AB43);
    }

    #[test]
    fn matches_reference_across_lengths_and_alignments() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut data = vec![0u8; 70_000];
        for byte in &mut data {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            *byte = state as u8;
        }
        for len in (0..300).chain([1023, 1024, 1025, 4096, 65_535, 65_536, 69_000]) {
            for offset in 0..16 {
                let slice = &data[offset..offset + len];
                assert_eq!(crc32c(slice), reference(slice), "len={len} offset={offset}");
            }
        }
    }
}
