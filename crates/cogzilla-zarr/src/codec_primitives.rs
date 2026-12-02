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
    match cogzilla_lz4::decompress_into(src, &mut out[start..]) {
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
    let mut out = vec![0u8; src.len()];
    unshuffle_into(src, &mut out, elem_size);
    Ok(out)
}

pub(crate) fn unshuffle_into(src: &[u8], dst: &mut [u8], elem_size: usize) {
    debug_assert_eq!(src.len(), dst.len());
    debug_assert!(elem_size >= 1);

    let count = src.len() / elem_size;
    match elem_size {
        2 => cogzilla_codec::unshuffle::unshuffle_planes_2(
            &src[..count],
            &src[count..2 * count],
            dst,
        ),
        4 => cogzilla_codec::unshuffle::unshuffle_planes_4(
            &src[..count],
            &src[count..2 * count],
            &src[2 * count..3 * count],
            &src[3 * count..4 * count],
            dst,
        ),
        8 => cogzilla_codec::unshuffle::unshuffle_planes_8(
            std::array::from_fn(|b| &src[b * count..(b + 1) * count]),
            dst,
        ),
        16 => unshuffle_16(src, dst),
        _ => {
            for i in 0..count {
                for b in 0..elem_size {
                    dst[i * elem_size + b] = src[b * count + i];
                }
            }
        }
    }
    let tail = count * elem_size;
    if tail < src.len() {
        dst[tail..].copy_from_slice(&src[tail..]);
    }
}

#[inline(always)]
fn pack_4_planes_16(p0: &[u8; 16], p1: &[u8; 16], p2: &[u8; 16], p3: &[u8; 16]) -> [u32; 16] {
    std::array::from_fn(|i| u32::from_le_bytes([p0[i], p1[i], p2[i], p3[i]]))
}

/// 4-stream-at-a-time blocked byte-unshuffle for 16-byte elements (prevents LLVM from falling
/// back to 16-stream scalar byte gathers, lifting 16-byte unshuffle by ~6× on 256 KiB blocks).
fn unshuffle_16(src: &[u8], dst: &mut [u8]) {
    let count = src.len() / 16;
    let planes: [&[u8]; 16] = std::array::from_fn(|b| &src[b * count..(b + 1) * count]);
    let chunks: [&[[u8; 16]]; 16] = std::array::from_fn(|b| planes[b].as_chunks::<16>().0);
    let (dst_blocks, dst_rem) = dst[..count * 16].as_chunks_mut::<256>();

    for (blk_idx, out_blk) in dst_blocks.iter_mut().enumerate() {
        let q0 = pack_4_planes_16(
            &chunks[0][blk_idx],
            &chunks[1][blk_idx],
            &chunks[2][blk_idx],
            &chunks[3][blk_idx],
        );
        let q1 = pack_4_planes_16(
            &chunks[4][blk_idx],
            &chunks[5][blk_idx],
            &chunks[6][blk_idx],
            &chunks[7][blk_idx],
        );
        let q2 = pack_4_planes_16(
            &chunks[8][blk_idx],
            &chunks[9][blk_idx],
            &chunks[10][blk_idx],
            &chunks[11][blk_idx],
        );
        let q3 = pack_4_planes_16(
            &chunks[12][blk_idx],
            &chunks[13][blk_idx],
            &chunks[14][blk_idx],
            &chunks[15][blk_idx],
        );
        for (i, slot) in out_blk.as_chunks_mut::<16>().0.iter_mut().enumerate() {
            let w0 = u64::from(q0[i]) | (u64::from(q1[i]) << 32);
            let w1 = u64::from(q2[i]) | (u64::from(q3[i]) << 32);
            slot[0..8].copy_from_slice(&w0.to_le_bytes());
            slot[8..16].copy_from_slice(&w1.to_le_bytes());
        }
    }

    let done = dst_blocks.len() * 16;
    for (j, out) in dst_rem.chunks_exact_mut(16).enumerate() {
        let i = done + j;
        for b in 0..16 {
            out[b] = planes[b][i];
        }
    }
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
    let mut out = vec![0u8; src.len()];
    unbitshuffle_into(src, &mut out, elem_size, &mut Vec::new());
    Ok(out)
}

/// Stack-tiled single-allocation-free `unbitshuffle` for fixed element widths `N in {2, 4, 8, 16}`:
/// processes 32 groups (256 elements = `256 * N` bytes <= 4 KiB) per L1D-resident stack tile,
/// running the auto-vectorized 32-group SWAR transpose into the tile and immediately byte-unshuffling
/// into `dst`. Eliminates the 256 KiB–4 MiB `bit_scratch` heap allocation and second memory pass.
fn unbitshuffle_tiled<const N: usize>(src: &[u8], dst: &mut [u8], n_groups: usize) {
    let mut tile = [[0u8; 256]; N];
    let n_tiles = n_groups / 32;

    for tile_idx in 0..n_tiles {
        let g_start = tile_idx * 32;
        for (k, plane_dst) in tile.iter_mut().enumerate() {
            let byte_planes = &src[k * 8 * n_groups..(k + 1) * 8 * n_groups];
            let planes = bit_planes(byte_planes, n_groups);
            transpose_bit_tile32(&planes, g_start, plane_dst);
        }
        let out_slice = &mut dst[tile_idx * 256 * N..(tile_idx + 1) * 256 * N];
        unshuffle_tile256::<N>(&tile, out_slice);
    }

    let done_groups = n_tiles * 32;
    let rem_groups = n_groups - done_groups;
    if rem_groups > 0 {
        let rem_bytes_per_plane = rem_groups * 8;
        for (k, plane_dst) in tile.iter_mut().enumerate() {
            let byte_planes = &src[k * 8 * n_groups..(k + 1) * 8 * n_groups];
            let planes = bit_planes(byte_planes, n_groups);
            for (i, group) in plane_dst[..rem_bytes_per_plane]
                .chunks_exact_mut(8)
                .enumerate()
            {
                group.copy_from_slice(&transpose_bit_group(&planes, done_groups + i));
            }
        }
        let out_slice = &mut dst[done_groups * 8 * N..n_groups * 8 * N];
        for (i, out) in out_slice.chunks_exact_mut(N).enumerate() {
            for k in 0..N {
                out[k] = tile[k][i];
            }
        }
    }
}

#[inline(always)]
fn transpose_bit_tile32(planes: &[&[u8]; 8], g_start: usize, dst: &mut [u8; 256]) {
    let mut rows = [[0u8; 32]; 8];
    for b in 0..8 {
        rows[b].copy_from_slice(&planes[b][g_start..g_start + 32]);
    }
    for (i, group) in dst.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        *group = transpose_bit_group_rows(std::array::from_fn(|b| rows[b][i]));
    }
}

#[inline(always)]
fn unshuffle_tile256<const N: usize>(tile: &[[u8; 256]; N], dst: &mut [u8]) {
    if N == 2 {
        cogzilla_codec::unshuffle::unshuffle_planes_2(&tile[0], &tile[1], dst);
        return;
    }
    if N == 4 {
        cogzilla_codec::unshuffle::unshuffle_planes_4(&tile[0], &tile[1], &tile[2], &tile[3], dst);
        return;
    }
    if N == 8 {
        cogzilla_codec::unshuffle::unshuffle_planes_8(
            std::array::from_fn(|k| tile[k].as_slice()),
            dst,
        );
        return;
    }
    if N == 16 {
        let (dst_blocks, _) = dst.as_chunks_mut::<256>();
        for (blk_idx, out_blk) in dst_blocks.iter_mut().enumerate() {
            let p = |k: usize| -> &[u8; 16] { &tile[k].as_chunks::<16>().0[blk_idx] };
            let q0 = pack_4_planes_16(p(0), p(1), p(2), p(3));
            let q1 = pack_4_planes_16(p(4), p(5), p(6), p(7));
            let q2 = pack_4_planes_16(p(8), p(9), p(10), p(11));
            let q3 = pack_4_planes_16(p(12), p(13), p(14), p(15));
            for (i, slot) in out_blk.as_chunks_mut::<16>().0.iter_mut().enumerate() {
                let w0 = u64::from(q0[i]) | (u64::from(q1[i]) << 32);
                let w1 = u64::from(q2[i]) | (u64::from(q3[i]) << 32);
                slot[0..8].copy_from_slice(&w0.to_le_bytes());
                slot[8..16].copy_from_slice(&w1.to_le_bytes());
            }
        }
        return;
    }
    for (i, out) in dst.chunks_exact_mut(N).enumerate() {
        for k in 0..N {
            out[k] = tile[k][i];
        }
    }
}

/// `scratch` is working space for non-standard `elem_size` (not in `{1, 2, 4, 8, 16}`);
/// standard widths `{1, 2, 4, 8, 16}` run completely scratch-free in L1D-resident stack tiles.
pub(crate) fn unbitshuffle_into(
    src: &[u8],
    dst: &mut [u8],
    elem_size: usize,
    scratch: &mut Vec<u8>,
) {
    debug_assert_eq!(src.len(), dst.len());
    debug_assert!(elem_size >= 1);

    let n_elems = src.len() / elem_size;
    let n_groups = n_elems / 8;
    let block_elems = n_groups * 8;
    let block_bytes = block_elems * elem_size;

    if n_groups > 0 {
        let block_src = &src[..block_bytes];
        let block_dst = &mut dst[..block_bytes];
        match elem_size {
            1 => {
                let planes = bit_planes(block_src, n_groups);
                transpose_bit_plane_batch32(&planes, block_dst);
            }
            2 => unbitshuffle_tiled::<2>(block_src, block_dst, n_groups),
            4 => unbitshuffle_tiled::<4>(block_src, block_dst, n_groups),
            8 => unbitshuffle_tiled::<8>(block_src, block_dst, n_groups),
            16 => unbitshuffle_tiled::<16>(block_src, block_dst, n_groups),
            _ => {
                if scratch.len() < block_bytes {
                    scratch.resize(block_bytes, 0);
                }
                let planes = &mut scratch[..block_bytes];
                unbitshuffle_aligned(block_src, block_dst, planes, elem_size, n_groups);
            }
        }
    }

    // Trailing elements (< 8) are byte-unshuffled (standalone `bitshuffle` codec only; see above).
    let rem_elems = n_elems - block_elems;
    if rem_elems > 0 {
        let rem_bytes = rem_elems * elem_size;
        let tail = block_bytes..block_bytes + rem_bytes;
        unshuffle_into(&src[tail.clone()], &mut dst[tail], elem_size);
    }

    // Any leftover bytes (< elem_size) are copied verbatim.
    let covered = n_elems * elem_size;
    if covered < src.len() {
        dst[covered..].copy_from_slice(&src[covered..]);
    }
}

/// Undo the bit transposition into `tmp` (which leaves byte-shuffled data), then byte-unshuffle
/// `tmp` into `dst`.
fn unbitshuffle_aligned(
    src: &[u8],
    dst: &mut [u8],
    tmp: &mut [u8],
    elem_size: usize,
    n_groups: usize,
) {
    for (byte_planes, byte_dst) in src
        .chunks_exact(8 * n_groups)
        .zip(tmp.chunks_exact_mut(8 * n_groups))
    {
        let planes = bit_planes(byte_planes, n_groups);
        transpose_bit_plane_batch32(&planes, byte_dst);
    }
    unshuffle_into(tmp, dst, elem_size);
}

fn bit_planes(src: &[u8], n_groups: usize) -> [&[u8]; 8] {
    std::array::from_fn(|bit| &src[bit * n_groups..][..n_groups])
}

#[inline(always)]
fn transpose_bit_group_rows(rows: [u8; 8]) -> [u8; 8] {
    let mut x = u64::from_le_bytes(rows);
    let mut t = (x ^ (x >> 7)) & 0x00AA_00AA_00AA_00AA;
    x ^= t ^ (t << 7);
    t = (x ^ (x >> 14)) & 0x0000_CCCC_0000_CCCC;
    x ^= t ^ (t << 14);
    t = (x ^ (x >> 28)) & 0x0000_0000_F0F0_F0F0;
    (x ^ t ^ (t << 28)).to_le_bytes()
}

/// Transpose 32 consecutive 8×8 bit groups (256 bytes) per iteration using fixed-size chunks
/// so bounds checks are hoisted once per 256 bytes and LLVM auto-vectorizes the SWAR shifts/XORs
/// into AVX2/NEON/WASM128 instructions in 100% safe Rust.
#[inline(never)]
fn transpose_bit_plane_batch32(planes: &[&[u8]; 8], byte_dst: &mut [u8]) {
    let plane_chunks: [&[[u8; 32]]; 8] = std::array::from_fn(|b| planes[b].as_chunks::<32>().0);
    let (dst_tiles, dst_rem) = byte_dst.as_chunks_mut::<256>();

    for (tile_idx, tile) in dst_tiles.iter_mut().enumerate() {
        let rows: [&[u8; 32]; 8] = std::array::from_fn(|b| &plane_chunks[b][tile_idx]);
        for (i, group) in tile.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            *group = transpose_bit_group_rows(std::array::from_fn(|b| rows[b][i]));
        }
    }

    let done = dst_tiles.len() * 32;
    for (i, group) in dst_rem.chunks_exact_mut(8).enumerate() {
        group.copy_from_slice(&transpose_bit_group(planes, done + i));
    }
}

#[inline]
fn transpose_bit_group(planes: &[&[u8]; 8], g: usize) -> [u8; 8] {
    transpose_bit_group_rows([
        planes[0][g],
        planes[1][g],
        planes[2][g],
        planes[3][g],
        planes[4][g],
        planes[5][g],
        planes[6][g],
        planes[7][g],
    ])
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

#[cfg(test)]
mod shuffle_tests {
    use std::{hint::black_box, time::Instant};

    // Keep the legacy bitshuffle tail on the original byte-unshuffle routine.
    use self::legacy_unshuffle_bytes as unshuffle_bytes;
    use super::{
        ZarrError, bit_planes, transpose_bit_group, unbitshuffle_bytes, unbitshuffle_into,
        unshuffle_into,
    };

    const CHUNK_KEY: &str = "c/0/0";

    fn legacy_unshuffle_bytes(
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

    fn legacy_unbitshuffle_bytes(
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

    fn xorshift_bytes(len: usize) -> Vec<u8> {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state as u8
            })
            .collect()
    }

    // What a Blosc chunk decodes to is checked against c-blosc output in
    // `tests/blosc_reference.rs`. The two tests below compare the fast loops with the plain
    // loops they replaced, over lengths the fixtures do not reach.

    #[test]
    fn unshuffle_matches_the_plain_loop() {
        let input = xorshift_bytes(1_048_579);
        for elem_size in [1, 2, 3, 4, 5, 7, 8, 16] {
            for len in (0..=130).chain([4096, 65_536, 65_537, 1_048_579]) {
                let src = &input[..len];
                assert_eq!(
                    super::unshuffle_bytes(src, elem_size, CHUNK_KEY).unwrap(),
                    legacy_unshuffle_bytes(src, elem_size, CHUNK_KEY).unwrap(),
                    "unshuffle elem_size={elem_size} len={len}",
                );
            }
        }
    }

    /// For an element count that is a multiple of 8 the bitwise loop is the inverse of what
    /// c-blosc writes. For any other count it is only what the standalone `bitshuffle` codec
    /// did before (Blosc never reaches that case), so those lengths pin that the codec's
    /// output did not change, not that it is right.
    #[test]
    fn unbitshuffle_matches_the_bitwise_loop() {
        let input = xorshift_bytes(1_048_579);
        // One scratch vector for every call: a stale or oversized scratch must not leak.
        let mut scratch = Vec::new();
        for elem_size in [1, 2, 3, 4, 5, 7, 8, 16] {
            for len in [1_048_579, 65_537, 65_536, 4096].into_iter().chain(0..=130) {
                let src = &input[..len];
                let expected = legacy_unbitshuffle_bytes(src, elem_size, CHUNK_KEY).unwrap();
                assert_eq!(
                    unbitshuffle_bytes(src, elem_size, CHUNK_KEY).unwrap(),
                    expected,
                    "unbitshuffle elem_size={elem_size} len={len}",
                );
                let mut dst = vec![0xA5u8; len];
                unbitshuffle_into(src, &mut dst, elem_size, &mut scratch);
                assert_eq!(dst, expected, "shared scratch elem_size={elem_size} len={len}");
            }
        }
    }

    fn unbitshuffle_aligned_variant_a(src: &[u8], elem_size: usize) -> Vec<u8> {
        let n_groups = src.len() / (8 * elem_size);
        let mut dst = vec![0u8; src.len()];
        for (k, byte_planes) in src.chunks_exact(8 * n_groups).enumerate() {
            let planes = bit_planes(byte_planes, n_groups);
            for (g, group) in dst.chunks_exact_mut(8 * elem_size).enumerate() {
                let lanes = transpose_bit_group(&planes, g);
                for (lane, byte) in lanes.into_iter().enumerate() {
                    group[lane * elem_size + k] = byte;
                }
            }
        }
        dst
    }

    type DecoderFn<'a> = &'a dyn Fn(&[u8]) -> Vec<u8>;

    fn median_mbps<const N: usize>(src: &[u8], decoders: [DecoderFn<'_>; N]) -> [f64; N] {
        const RUNS: usize = 9;
        const MIN_RUN_BYTES: usize = 256 * 1024 * 1024;
        let repeats = MIN_RUN_BYTES.div_ceil(src.len());
        let mut samples = [[0.0; RUNS]; N];
        for run in 0..RUNS {
            for offset in 0..N {
                let decoder = (run + offset) % N;
                let start = Instant::now();
                for _ in 0..repeats {
                    black_box(decoders[decoder](black_box(src)));
                }
                samples[decoder][run] =
                    (src.len() * repeats) as f64 / 1_000_000.0 / start.elapsed().as_secs_f64();
            }
        }
        samples.map(|mut rates| {
            rates.sort_by(f64::total_cmp);
            rates[RUNS / 2]
        })
    }

    #[test]
    #[ignore = "manual microbenchmark for unshuffle/unbitshuffle throughput"]
    fn bench_unshuffle_unbitshuffle() {
        let input = xorshift_bytes(4 * 1024 * 1024);
        for elem_size in [2, 4, 8] {
            assert_eq!(
                unbitshuffle_bytes(&input, elem_size, CHUNK_KEY).unwrap(),
                unbitshuffle_aligned_variant_a(&input, elem_size),
            );

            let [legacy, new] = median_mbps(
                &input,
                [
                    &|src| legacy_unshuffle_bytes(src, elem_size, CHUNK_KEY).unwrap(),
                    &|src| {
                        let mut dst = vec![0u8; src.len()];
                        unshuffle_into(src, &mut dst, elem_size);
                        dst
                    },
                ],
            );
            println!("unshuffle\t{elem_size}\tlegacy={legacy:.6} MB/s\tnew={new:.6} MB/s");

            let [legacy, a, b] = median_mbps(
                &input,
                [
                    &|src| legacy_unbitshuffle_bytes(src, elem_size, CHUNK_KEY).unwrap(),
                    &|src| unbitshuffle_aligned_variant_a(src, elem_size),
                    &|src| unbitshuffle_bytes(src, elem_size, CHUNK_KEY).unwrap(),
                ],
            );
            println!(
                "unbitshuffle\t{elem_size}\tlegacy={legacy:.6} MB/s\tvariant A={a:.6} MB/s\tvariant B (kept)={b:.6} MB/s"
            );
        }
    }
}
