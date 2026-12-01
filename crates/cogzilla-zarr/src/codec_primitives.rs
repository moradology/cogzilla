//! Low-level Zarr codec primitives shared across `codecs`, `blosc`, `scientific`, `sharding`, and
//! `virtual_store`.

use crate::ZarrError;

/// Upper bound on any single decoded chunk (128 MiB) to guard against zip-bomb chunks.
pub const MAX_DECODED_CHUNK_BYTES: usize = 128 * 1024 * 1024;

/// Pure-Rust bounds-checked LZ4 raw block decoder.
pub fn decompress_lz4_block(
    src: &[u8],
    out: &mut Vec<u8>,
    max_out: usize,
    chunk_key: &str,
) -> Result<(), ZarrError> {
    let mut i = 0usize;
    let start_len = out.len();
    let limit = start_len.saturating_add(max_out);
    while i < src.len() {
        let token = src[i];
        i += 1;

        // Literal length
        let mut lit_len = (token >> 4) as usize;
        if lit_len == 15 {
            loop {
                if i >= src.len() {
                    return Err(ZarrError::Codec {
                        codec: "lz4".into(),
                        chunk_key: chunk_key.into(),
                        detail: "truncated literal length extension".into(),
                    });
                }
                let b = src[i] as usize;
                i += 1;
                lit_len = lit_len.saturating_add(b);
                if b != 255 {
                    break;
                }
            }
        }
        if i + lit_len > src.len() {
            return Err(ZarrError::Codec {
                codec: "lz4".into(),
                chunk_key: chunk_key.into(),
                detail: "truncated literal run".into(),
            });
        }
        if out.len() + lit_len > limit {
            return Err(ZarrError::Codec {
                codec: "lz4".into(),
                chunk_key: chunk_key.into(),
                detail: "lz4 output exceeds declared bound".into(),
            });
        }
        out.extend_from_slice(&src[i..i + lit_len]);
        i += lit_len;

        // End of block (last sequence has no match)
        if i >= src.len() {
            break;
        }

        // Match offset (2 bytes little-endian)
        if i + 2 > src.len() {
            return Err(ZarrError::Codec {
                codec: "lz4".into(),
                chunk_key: chunk_key.into(),
                detail: "truncated match offset".into(),
            });
        }
        let offset = u16::from_le_bytes([src[i], src[i + 1]]) as usize;
        i += 2;
        if offset == 0 || offset > out.len() - start_len {
            return Err(ZarrError::Codec {
                codec: "lz4".into(),
                chunk_key: chunk_key.into(),
                detail: format!("invalid lz4 match offset {offset}"),
            });
        }

        // Match length
        let mut match_len = ((token & 0x0F) as usize) + 4;
        if (token & 0x0F) == 15 {
            loop {
                if i >= src.len() {
                    return Err(ZarrError::Codec {
                        codec: "lz4".into(),
                        chunk_key: chunk_key.into(),
                        detail: "truncated match length extension".into(),
                    });
                }
                let b = src[i] as usize;
                i += 1;
                match_len = match_len.saturating_add(b);
                if b != 255 {
                    break;
                }
            }
        }
        if out.len() + match_len > limit {
            return Err(ZarrError::Codec {
                codec: "lz4".into(),
                chunk_key: chunk_key.into(),
                detail: "lz4 match exceeds declared bound".into(),
            });
        }
        // Byte-by-byte copy handles overlapping matches (offset < match_len) safely.
        for _ in 0..match_len {
            let b = out[out.len() - offset];
            out.push(b);
        }
    }
    Ok(())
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

/// Bit-unshuffle (inverse of Blosc/numcodecs bitshuffle).
///
/// Groups of 8 elements (`8 * elem_size` bytes) have their bits transposed across the 8 elements;
/// trailing elements `< 8` are byte-unshuffled, and any remaining bytes `< elem_size` are copied.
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

    // Trailing elements (< 8) are byte-shuffled by Blosc/bitshuffle.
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
