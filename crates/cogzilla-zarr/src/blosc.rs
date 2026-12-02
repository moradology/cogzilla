//! Pure-Rust Blosc 1.x container decoder.
//!
//! Parses the 16-byte Blosc header and block offset table, dispatches each block/stream to the
//! workspace's existing decoders (`cogzilla-codec` zstd/zlib, `lz4` decoded with `lz4_flex` in safe mode, and pure-Rust
//! `blosclz`), and applies the header's `shuffle` or `bitshuffle` inverse filter.

use crate::ZarrError;
use crate::codec_primitives::{MAX_DECODED_CHUNK_BYTES, unbitshuffle_into, unshuffle_into};

const BLOSC_MIN_HEADER_LEN: usize = 16;

// Header flag bits (Blosc 1.x)
const BLOSC_DOSHUFFLE: u8 = 0x01;
const BLOSC_MEMCPYED: u8 = 0x02;
const BLOSC_DOBITSHUFFLE: u8 = 0x04;
const BLOSC_DODELTA: u8 = 0x08;
// Bit 4 (0x10) is set by c-blosc when blocks are NOT split. With c-blosc's default split mode
// that is zstd, and any chunk whose typesize is above 16 or whose block holds fewer than 128
// elements. When the bit is clear (blosclz, lz4, lz4hc, zlib), each full block is split into
// `typesize` streams, whichever shuffle mode was used: none, byte-shuffle or bitshuffle.
const BLOSC_NON_SPLIT: u8 = 0x10;
// c-blosc `blosc_d` also refuses to split above this typesize or below this element count, so
// that chunks written before the no-split bit existed (bit clear, block not split) still read.
const BLOSC_MAX_SPLITS: usize = 16;
const BLOSC_MIN_BUFFERSIZE: usize = 128;

// Compressor codes stored in bits 5..7 of `flags`
const COMP_BLOSCLZ: u8 = 0;
const COMP_LZ4: u8 = 1; // covers both lz4 and lz4hc
const COMP_SNAPPY: u8 = 2;
const COMP_ZLIB: u8 = 3;
const COMP_ZSTD: u8 = 4;

/// Parsed 16-byte Blosc 1.x header.
#[derive(Debug, Clone, Copy)]
pub struct BloscHeader {
    pub version: u8,
    pub versionlz: u8,
    pub flags: u8,
    pub typesize: usize,
    pub nbytes: usize,
    pub blocksize: usize,
    pub cbytes: usize,
}

impl BloscHeader {
    pub fn parse(src: &[u8], chunk_key: &str) -> Result<Self, ZarrError> {
        let Some((hdr, _)) = src.split_first_chunk::<BLOSC_MIN_HEADER_LEN>() else {
            return Err(blosc_err(
                chunk_key,
                format!("truncated blosc header ({} < 16 bytes)", src.len()),
            ));
        };
        let version = hdr[0];
        let versionlz = hdr[1];
        let flags = hdr[2];
        let typesize = hdr[3] as usize;
        let nbytes = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
        let blocksize = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]) as usize;
        let cbytes = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]) as usize;

        if typesize == 0 {
            return Err(blosc_err(chunk_key, "blosc header has typesize 0"));
        }
        if cbytes < BLOSC_MIN_HEADER_LEN || cbytes > src.len() {
            return Err(blosc_err(
                chunk_key,
                format!(
                    "blosc cbytes {cbytes} out of bounds for buffer of {} bytes",
                    src.len()
                ),
            ));
        }

        Ok(Self {
            version,
            versionlz,
            flags,
            typesize,
            nbytes,
            blocksize,
            cbytes,
        })
    }

    pub fn compcode(&self) -> u8 {
        self.flags >> 5
    }
}

fn blosc_err(chunk_key: &str, detail: impl Into<String>) -> ZarrError {
    ZarrError::Codec {
        codec: "blosc".into(),
        chunk_key: chunk_key.into(),
        detail: detail.into(),
    }
}

/// Decompress a Blosc 1.x buffer, enforcing `expected` and `MAX_DECODED_CHUNK_BYTES` before
/// allocating.
pub fn decompress_blosc(
    src: &[u8],
    expected: usize,
    chunk_key: &str,
) -> Result<Vec<u8>, ZarrError> {
    let hdr = BloscHeader::parse(src, chunk_key)?;
    if hdr.nbytes > expected || hdr.nbytes > MAX_DECODED_CHUNK_BYTES {
        return Err(blosc_err(
            chunk_key,
            format!(
                "blosc header declares {} bytes, exceeding cap {expected}",
                hdr.nbytes
            ),
        ));
    }
    if hdr.nbytes == 0 {
        return Ok(Vec::new());
    }

    // Fast path: raw uncompressed memcpy'd payload right after the 16-byte header.
    if (hdr.flags & BLOSC_MEMCPYED) != 0 {
        let end = BLOSC_MIN_HEADER_LEN + hdr.nbytes;
        if end > src.len() {
            return Err(blosc_err(
                chunk_key,
                format!("truncated blosc memcpy payload (need {end}, have {})", src.len()),
            ));
        }
        return Ok(src[BLOSC_MIN_HEADER_LEN..end].to_vec());
    }

    if hdr.blocksize == 0 {
        return Err(blosc_err(chunk_key, "blosc header has blocksize 0"));
    }

    let nblocks = hdr.nbytes.div_ceil(hdr.blocksize);
    let bstarts_end = BLOSC_MIN_HEADER_LEN
        .checked_add(nblocks.checked_mul(4).ok_or_else(|| blosc_err(chunk_key, "nblocks overflow"))?)
        .ok_or_else(|| blosc_err(chunk_key, "bstarts overflow"))?;
    if bstarts_end > hdr.cbytes {
        return Err(blosc_err(
            chunk_key,
            format!("truncated blosc block index (need {bstarts_end}, cbytes {})", hdr.cbytes),
        ));
    }

    let compcode = hdr.compcode();
    // c-blosc applies one filter: byte-shuffle when its flag is set and typesize > 1, otherwise
    // bitshuffle when that flag is set.
    let do_shuffle = (hdr.flags & BLOSC_DOSHUFFLE) != 0 && hdr.typesize > 1;
    let do_bitshuffle = !do_shuffle && (hdr.flags & BLOSC_DOBITSHUFFLE) != 0;
    let do_delta = (hdr.flags & BLOSC_DODELTA) != 0;
    let split = (hdr.flags & BLOSC_NON_SPLIT) == 0;

    let mut out = vec![0u8; hdr.nbytes];
    // Allocated lazily on the first block that actually decompresses into a filtered layout.
    let mut block_scratch: Vec<u8> = Vec::new();
    // Second buffer for bitshuffle with typesize > 1, sized on first use and reused.
    let mut bit_scratch = Vec::new();

    for j in 0..nblocks {
        let off_pos = BLOSC_MIN_HEADER_LEN + j * 4;
        let Some(&off_bytes) = src
            .get(off_pos..hdr.cbytes)
            .and_then(|s| s.first_chunk::<4>())
        else {
            return Err(blosc_err(
                chunk_key,
                format!("truncated blosc block {j} offset"),
            ));
        };
        let bstart = i32::from_le_bytes(off_bytes);
        if bstart < 0 || (bstart as usize) < bstarts_end || (bstart as usize) > hdr.cbytes {
            return Err(blosc_err(
                chunk_key,
                format!("invalid blosc block {j} offset {bstart}"),
            ));
        }
        let bsize = if j + 1 == nblocks {
            hdr.nbytes - j * hdr.blocksize
        } else {
            hdr.blocksize
        };

        let mut pos = bstart as usize;

        // Blosc 1.x splits a full block into `typesize` independent streams when the no-split
        // bit is clear; the trailing partial block (`bsize < hdr.blocksize`) is never split.
        let is_split_block = split
            && hdr.typesize <= BLOSC_MAX_SPLITS
            && bsize / hdr.typesize >= BLOSC_MIN_BUFFERSIZE
            && bsize == hdr.blocksize;
        if is_split_block && !bsize.is_multiple_of(hdr.typesize) {
            // c-blosc rejects this too: the streams would not cover the block.
            return Err(blosc_err(
                chunk_key,
                format!(
                    "split block {j} of {bsize} bytes is not a multiple of typesize {}",
                    hdr.typesize
                ),
            ));
        }
        let nstreams = if is_split_block { hdr.typesize } else { 1 };
        let stream_uncomp = bsize / nstreams;

        let dst_start = j * hdr.blocksize;
        let out_block = &mut out[dst_start..dst_start + bsize];
        // A bitshuffle block whose element count is not a multiple of 8 was stored as-is.
        let filter_block =
            do_shuffle || (do_bitshuffle && blosc_block_is_bitshuffled(bsize, hdr.typesize));

        // Fast path: unsplit verbatim filtered block — unshuffle/unbitshuffle directly from the
        // borrowed input slice into `out_block`, skipping `block_scratch` entirely.
        if filter_block && nstreams == 1 {
            let Some(&ct_bytes) = src
                .get(pos..hdr.cbytes)
                .and_then(|s| s.first_chunk::<4>())
            else {
                return Err(blosc_err(chunk_key, format!("truncated stream header in block {j}")));
            };
            let ctbytes_raw = i32::from_le_bytes(ct_bytes);
            if ctbytes_raw < 0 {
                return Err(blosc_err(
                    chunk_key,
                    format!("negative stream cbytes {ctbytes_raw} in block {j}"),
                ));
            }
            let ctbytes = ctbytes_raw as usize;
            if ctbytes == bsize {
                pos += 4;
                if pos + ctbytes > hdr.cbytes {
                    return Err(blosc_err(
                        chunk_key,
                        format!("truncated stream payload in block {j} (need {ctbytes})"),
                    ));
                }
                let comp_slice = &src[pos..pos + ctbytes];
                if do_shuffle {
                    unshuffle_into(comp_slice, out_block, hdr.typesize);
                } else {
                    unbitshuffle_into(comp_slice, out_block, hdr.typesize, &mut bit_scratch);
                }
                continue;
            }
            if ctbytes == 0 {
                // Zero-run optimization: filtering all zeros produces all zeros.
                out_block.fill(0);
                continue;
            }
        }

        let block_dst = if filter_block {
            if block_scratch.len() < bsize {
                block_scratch.resize(hdr.blocksize.min(hdr.nbytes).max(bsize), 0);
            }
            &mut block_scratch[..bsize]
        } else {
            &mut *out_block
        };

        for stream_dst in block_dst.chunks_exact_mut(stream_uncomp) {
            let Some(&ct_bytes) = src
                .get(pos..hdr.cbytes)
                .and_then(|s| s.first_chunk::<4>())
            else {
                return Err(blosc_err(chunk_key, format!("truncated stream header in block {j}")));
            };
            let ctbytes_raw = i32::from_le_bytes(ct_bytes);
            pos += 4;
            if ctbytes_raw < 0 {
                return Err(blosc_err(
                    chunk_key,
                    format!("negative stream cbytes {ctbytes_raw} in block {j}"),
                ));
            }
            let ctbytes = ctbytes_raw as usize;
            if ctbytes == 0 {
                // Zero-run optimization: stream is all zero bytes.
                stream_dst.fill(0);
                continue;
            }
            if pos + ctbytes > hdr.cbytes {
                return Err(blosc_err(
                    chunk_key,
                    format!("truncated stream payload in block {j} (need {ctbytes})"),
                ));
            }
            let comp_slice = &src[pos..pos + ctbytes];
            pos += ctbytes;

            if ctbytes == stream_uncomp {
                // Uncompressed stream (stored verbatim because compression did not shrink it).
                stream_dst.copy_from_slice(comp_slice);
            } else {
                decompress_blosc_stream(compcode, comp_slice, stream_dst, j, chunk_key)?;
            }
        }

        // Apply inverse filter(s) to the decoded block.
        if filter_block {
            let block_src = &block_scratch[..bsize];
            if do_shuffle {
                unshuffle_into(block_src, out_block, hdr.typesize);
            } else {
                unbitshuffle_into(block_src, out_block, hdr.typesize, &mut bit_scratch);
            }
        }
    }

    if do_delta {
        // Blosc delta filter stores differences relative to the first block's reference bytes.
        // Undo per-block delta against the first block (if multiple blocks).
        let ref_len = hdr.blocksize.min(hdr.nbytes);
        for j in 1..nblocks {
            let start = j * hdr.blocksize;
            let len = (hdr.nbytes - start).min(ref_len);
            for k in 0..len {
                out[start + k] = out[start + k].wrapping_add(out[k]);
            }
        }
    }

    Ok(out)
}

/// Whether c-blosc 1.x bit-shuffled a block of `bsize` bytes that carries the bitshuffle flag.
///
/// `blosc_internal_bitshuffle` (c-blosc `blosc/shuffle.c`) transposes a block only when its
/// whole-element count is a multiple of 8, then copies the bytes after the last whole element.
/// Any other block is stored as-is with the flag still set, and `blosc_c`/`blosc_d` skip the
/// filter for a block shorter than one element. The count is per block, so the partial last
/// block of a chunk is judged on its own length.
fn blosc_block_is_bitshuffled(bsize: usize, typesize: usize) -> bool {
    bsize >= typesize && (bsize / typesize).is_multiple_of(8)
}

fn decompress_blosc_stream(
    compcode: u8,
    src: &[u8],
    dst: &mut [u8],
    block_index: usize,
    chunk_key: &str,
) -> Result<(), ZarrError> {
    let codec_error = |codec: &str, detail| ZarrError::Codec {
        codec: codec.into(),
        chunk_key: chunk_key.into(),
        detail,
    };
    let written = match compcode {
        COMP_BLOSCLZ => return decompress_blosclz(src, dst, block_index, chunk_key),
        COMP_LZ4 => cogzilla_lz4::decompress_into(src, dst)
            .map_err(|e| codec_error("lz4", e.to_string()))?,
        COMP_ZLIB => {
            cogzilla_codec::validate_deflate_header(src, cogzilla_codec::DeflateWrapper::Zlib)
                .map_err(|e| codec_error("zlib", e.to_string()))?;
            cogzilla_codec::inflate_into(src, dst, cogzilla_codec::DeflateWrapper::Zlib)
                .map_err(|e| codec_error("zlib", e.to_string()))?
        }
        COMP_ZSTD => {
            cogzilla_codec::validate_zstd_header(src, dst.len())
                .map_err(|e| codec_error("zstd", e.to_string()))?;
            cogzilla_codec::zstd_into(src, dst).map_err(|e| codec_error("zstd", e.to_string()))?
        }
        COMP_SNAPPY => {
            return Err(blosc_err(
                chunk_key,
                "blosc snappy sub-codec is not supported (supported: blosclz, lz4, zlib, zstd)",
            ));
        }
        other => {
            return Err(blosc_err(
                chunk_key,
                format!("unknown blosc sub-codec id {other}"),
            ));
        }
    };
    check_blosc_stream_size(written, dst.len(), block_index, chunk_key)
}

fn check_blosc_stream_size(
    written: usize,
    expected: usize,
    block_index: usize,
    chunk_key: &str,
) -> Result<(), ZarrError> {
    if written != expected {
        return Err(blosc_err(
            chunk_key,
            format!("block {block_index} stream decoded {written} bytes, expected {expected}"),
        ));
    }
    Ok(())
}

/// Pure-Rust bounds-checked BloscLZ decoder (Blosc1 format).
fn decompress_blosclz(
    src: &[u8],
    dst: &mut [u8],
    block_index: usize,
    chunk_key: &str,
) -> Result<(), ZarrError> {
    let mut ip = 0usize;
    let mut op = 0usize;
    let mut first = true;
    while ip < src.len() {
        // The top 3 bits of the very first byte in a BloscLZ/FastLZ stream carry the format
        // level; masking with 31 yields the initial literal run count.
        let ctrl = if first {
            first = false;
            src[ip] & 31
        } else {
            src[ip]
        };
        ip += 1;
        if ctrl < 32 {
            // Literal run: (ctrl + 1) bytes
            let lit_len = (ctrl as usize) + 1;
            if ip + lit_len > src.len() {
                return Err(blosc_err(chunk_key, "blosclz truncated literal run"));
            }
            if lit_len > dst.len() - op {
                return Err(blosc_err(
                    chunk_key,
                    "blosclz literal run exceeds block size",
                ));
            }
            dst[op..op + lit_len].copy_from_slice(&src[ip..ip + lit_len]);
            ip += lit_len;
            op += lit_len;
        } else {
            // Match copy
            let mut match_len = (ctrl >> 5) as usize;
            let mut ofs = ((ctrl & 31) as usize) << 8;
            if match_len == 7 {
                loop {
                    if ip >= src.len() {
                        return Err(blosc_err(chunk_key, "blosclz truncated match length"));
                    }
                    let code = src[ip] as usize;
                    ip += 1;
                    match_len = match_len.saturating_add(code);
                    if code != 255 {
                        break;
                    }
                }
            }
            let match_len = match_len.saturating_add(2);
            if ip >= src.len() {
                return Err(blosc_err(chunk_key, "blosclz truncated match offset"));
            }
            let ofs_lo = src[ip] as usize;
            ip += 1;
            ofs += ofs_lo;
            // BloscLZ extended 16-bit big-endian offset when low 13 bits are all ones (0x1FFF).
            if ofs == 0x1FFF {
                if ip + 2 > src.len() {
                    return Err(blosc_err(chunk_key, "blosclz truncated extended offset"));
                }
                ofs += ((src[ip] as usize) << 8) | (src[ip + 1] as usize);
                ip += 2;
            }
            let dist = ofs + 1;
            if dist > op {
                return Err(blosc_err(
                    chunk_key,
                    format!("blosclz invalid match distance {dist} at output len {op}"),
                ));
            }
            if match_len > dst.len() - op {
                return Err(blosc_err(chunk_key, "blosclz match exceeds block size"));
            }
            if dist >= match_len {
                dst.copy_within(op - dist..op - dist + match_len, op);
            } else if dist == 1 {
                let b = dst[op - 1];
                dst[op..op + match_len].fill(b);
            } else {
                dst.copy_within(op - dist..op, op);
                let mut copied = dist;
                while copied < match_len {
                    let take = copied.min(match_len - copied);
                    dst.copy_within(op..op + take, op + copied);
                    copied += take;
                }
            }
            op += match_len;
        }
    }
    check_blosc_stream_size(op, dst.len(), block_index, chunk_key)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blosc_memcpy_and_hostile_headers_are_handled() {
        // Valid memcpy'd blosc buffer (4 float32s = 16 bytes)
        let payload: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let mut buf = vec![0u8; 16 + payload.len()];
        buf[0] = 2; // version
        buf[1] = 1; // versionlz
        buf[2] = BLOSC_MEMCPYED;
        buf[3] = 4; // typesize
        buf[4..8].copy_from_slice(&(payload.len() as u32).to_le_bytes());
        buf[8..12].copy_from_slice(&(payload.len() as u32).to_le_bytes());
        let total_len = buf.len() as u32;
        buf[12..16].copy_from_slice(&total_len.to_le_bytes());
        buf[16..].copy_from_slice(&payload);

        let dec = decompress_blosc(&buf, payload.len(), "c/0/0").unwrap();
        assert_eq!(dec, payload);

        // Hostile header claiming 1 GiB nbytes
        let mut hostile = buf.clone();
        hostile[4..8].copy_from_slice(&(1024u32 * 1024 * 1024).to_le_bytes());
        assert!(decompress_blosc(&hostile, payload.len(), "c/0/0").is_err());

        // Truncated header
        assert!(decompress_blosc(&[2, 1, 0, 4], 16, "c/0/0").is_err());
    }

    #[test]
    fn blosc_trailing_partial_block_is_not_split() {
        // Construct a valid Blosc 1.x split-shuffle payload with 2 blocks:
        // block 0: full blocksize=512 (typesize=4, 128 elements -> 4 split streams of 128
        //          uncompressed bytes each; c-blosc does not split a block of fewer elements)
        // block 1: trailing partial bsize=8 < blocksize (NOT split -> 1 stream of 8 bytes)
        let typesize = 4usize;
        let blocksize = 512usize;
        let nbytes = 520usize;
        let expected: Vec<u8> = (0..nbytes).map(|i| (i * 7 % 251) as u8).collect();
        let shuffle = |raw: &[u8]| -> Vec<u8> {
            let count = raw.len() / typesize;
            (0..raw.len())
                .map(|k| raw[(k % count) * typesize + k / count])
                .collect()
        };
        let b0_shuffled = shuffle(&expected[..blocksize]);
        let b1_shuffled = shuffle(&expected[blocksize..]);

        let mut buf = vec![0u8; 16 + 8]; // 16-byte header + 2 * 4-byte bstarts
        let b0_start = buf.len() as i32;
        for stream in b0_shuffled.chunks_exact(128) {
            buf.extend_from_slice(&128i32.to_le_bytes()); // uncompressed stream
            buf.extend_from_slice(stream);
        }
        let b1_start = buf.len() as i32;
        buf.extend_from_slice(&8i32.to_le_bytes()); // single unsplit stream for partial block
        buf.extend_from_slice(&b1_shuffled);

        let cbytes = buf.len() as i32;
        buf[0] = 2; // version
        buf[1] = 1; // versionlz
        buf[2] = BLOSC_DOSHUFFLE | 0x20; // shuffle + split (BLOSC_NON_SPLIT=0) + LZ4
        buf[3] = typesize as u8;
        buf[4..8].copy_from_slice(&(nbytes as i32).to_le_bytes());
        buf[8..12].copy_from_slice(&(blocksize as i32).to_le_bytes());
        buf[12..16].copy_from_slice(&cbytes.to_le_bytes());
        buf[16..20].copy_from_slice(&b0_start.to_le_bytes());
        buf[20..24].copy_from_slice(&b1_start.to_le_bytes());

        let decoded = decompress_blosc(&buf, nbytes, "era5/0.0.0").unwrap();
        assert_eq!(decoded, expected);
    }

    #[test]
    fn blosc_hostile_streams_error_without_panicking() {
        let lz4 = include_bytes!("../tests/fixtures/blosc_split/steps_i32.lz4_bitshuffle.blosc");
        let blosclz =
            include_bytes!("../tests/fixtures/blosc_split/steps_i32.blosclz_shuffle.blosc");
        let steps = include_bytes!("../tests/fixtures/blosc_split/steps_i32.raw.bin");

        // A single-segment Zstd frame with one RLE block of 64 bytes.
        let zstd_frame = [0x28, 0xb5, 0x2f, 0xfd, 0x20, 64, 0x03, 0x02, 0, 42];
        let nbytes = 64u32;
        let bstart = BLOSC_MIN_HEADER_LEN as u32 + 4;
        let frame_size = zstd_frame.len() as u32;
        let cbytes = bstart + 4 + frame_size;
        let mut zstd = vec![2, 1, BLOSC_NON_SPLIT | (COMP_ZSTD << 5), 1];
        for value in [nbytes, nbytes, cbytes, bstart, frame_size] {
            zstd.extend_from_slice(&value.to_le_bytes());
        }
        zstd.extend_from_slice(&zstd_frame);

        for (name, encoded, raw) in [
            ("lz4", lz4.as_slice(), steps.as_slice()),
            ("blosclz", blosclz.as_slice(), steps.as_slice()),
            ("zstd", zstd.as_slice(), [42u8; 64].as_slice()),
        ] {
            assert_eq!(decompress_blosc(encoded, raw.len(), name).unwrap(), raw);
            for len in (BLOSC_MIN_HEADER_LEN..=encoded.len()).step_by(7) {
                let _ = decompress_blosc(&encoded[..len], raw.len(), name);
            }

            let mut corrupted = encoded.to_vec();
            for offset in (BLOSC_MIN_HEADER_LEN..encoded.len()).step_by(5) {
                corrupted[offset] ^= 0xff;
                let _ = decompress_blosc(&corrupted, raw.len(), name);
                corrupted[offset] ^= 0xff;
            }

            // Header fields: version, flags, typesize, nbytes, blocksize, cbytes.
            for offset in 0..BLOSC_MIN_HEADER_LEN {
                let original = corrupted[offset];
                for value in [0x00, 0x01, 0x02, 0x7f, 0x80, 0xff] {
                    corrupted[offset] = value;
                    let _ = decompress_blosc(&corrupted, raw.len(), name);
                }
                corrupted[offset] = original;
            }
        }
    }

    #[test]
    #[ignore = "manual benchmark requiring /tmp/blosc_bench/*.blosc fixtures"]
    fn bench_blosc_throughput_4mb() {
        let dir = std::path::Path::new("/tmp/blosc_bench");
        for name in ["zstd", "lz4", "blosclz", "zlib"] {
            let enc = std::fs::read(dir.join(format!("{name}.blosc"))).unwrap();
            let expected = 1024 * 1024 * 4;
            for _ in 0..3 {
                let d = decompress_blosc(&enc, expected, name).unwrap();
                assert_eq!(d.len(), expected);
            }
            let iters = 50usize;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                let d = decompress_blosc(&enc, expected, name).unwrap();
                std::hint::black_box(d);
            }
            let dt = t0.elapsed().as_secs_f64();
            let mb_s = (expected * iters) as f64 / 1e6 / dt;
            eprintln!("rust-blosc {name:8}: {mb_s:7.1} MB/s (1-thread)");
        }
    }
}
