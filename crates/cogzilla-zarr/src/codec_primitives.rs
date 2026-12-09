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
    if elem_size == 0 {
        return Err(ZarrError::Codec {
            codec: "shuffle".into(),
            chunk_key: chunk_key.into(),
            detail: "elementsize must be >= 1".into(),
        });
    }
    dst.resize(src.len(), 0);
    if elem_size == 1 || src.is_empty() {
        dst.copy_from_slice(src);
        return Ok(());
    }
    unshuffle_into(src, dst, elem_size);
    Ok(())
}

/// Byte-unshuffle (inverse of `numcodecs.Shuffle` and Blosc byte-shuffle).
pub fn unshuffle_bytes(
    src: &[u8],
    elem_size: usize,
    chunk_key: &str,
) -> Result<Vec<u8>, ZarrError> {
    let mut out = Vec::new();
    unshuffle_bytes_into(src, &mut out, elem_size, chunk_key)?;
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

/// Bit-unshuffle a buffer into a caller-supplied destination buffer (resized to `src.len()`,
/// reusing its existing allocation without zeroing when `dst.len() >= src.len()`), using `scratch`
/// for non-standard element widths (`elem_size` not in `{1, 2, 4, 8, 16}`).
///
/// Groups of 8 elements (`8 * elem_size` bytes) have their bits transposed across the 8 elements;
/// trailing elements `< 8` are byte-unshuffled, and any remaining bytes `< elem_size` are copied.
///
/// Blosc does not use the trailing-element rule: c-blosc stores a block whose element count is
/// not a multiple of 8 as-is. `codecs::decompress_blosc` therefore calls `unbitshuffle_into` only
/// for blocks with a multiple-of-8 element count and copies the others.
pub fn unbitshuffle_bytes_into(
    src: &[u8],
    dst: &mut Vec<u8>,
    scratch: &mut Vec<u8>,
    elem_size: usize,
    chunk_key: &str,
) -> Result<(), ZarrError> {
    if elem_size == 0 {
        return Err(ZarrError::Codec {
            codec: "bitshuffle".into(),
            chunk_key: chunk_key.into(),
            detail: "elementsize must be >= 1".into(),
        });
    }
    dst.resize(src.len(), 0);
    if src.is_empty() {
        return Ok(());
    }
    unbitshuffle_into(src, dst, elem_size, scratch);
    Ok(())
}

/// Bit-unshuffle a buffer whose bits were transposed across all of its elements.
pub fn unbitshuffle_bytes(
    src: &[u8],
    elem_size: usize,
    chunk_key: &str,
) -> Result<Vec<u8>, ZarrError> {
    let mut out = Vec::new();
    unbitshuffle_bytes_into(src, &mut out, &mut Vec::new(), elem_size, chunk_key)?;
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
mod crc32c_tests;

#[cfg(test)]
mod shuffle_tests;
