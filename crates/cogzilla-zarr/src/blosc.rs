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

/// Reusable scratch buffers for [`BloscBlockDecoder::decode_block_into`], allocated lazily on
/// the first filtered block and reused across blocks without per-block heap churn.
#[derive(Default)]
pub(crate) struct BloscScratch {
    block_scratch: Vec<u8>,
    bit_scratch: Vec<u8>,
}

/// Parsed, validated Blosc 1.x chunk handle capable of decoding arbitrary individual blocks
/// in place (for selective N-D slice pushdown and L2-resident block-streaming scatter).
pub(crate) struct BloscBlockDecoder<'a> {
    src: &'a [u8],
    hdr: BloscHeader,
    nblocks: usize,
    bstarts_end: usize,
    compcode: u8,
    do_shuffle: bool,
    do_bitshuffle: bool,
    do_delta: bool,
    split: bool,
}

impl<'a> BloscBlockDecoder<'a> {
    pub(crate) fn open(
        src: &'a [u8],
        expected: usize,
        chunk_key: &str,
    ) -> Result<Self, ZarrError> {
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
        if (hdr.flags & BLOSC_DODELTA) != 0 {
            // Blosc 1.x reserves bit 0x08 and c-blosc rejects it; reject consistently across
            // both full and block-level decoding rather than silently applying incompatible math.
            return Err(blosc_err(
                chunk_key,
                "unsupported blosc delta filter flag (0x08) in Blosc 1.x stream",
            ));
        }
        if hdr.nbytes == 0 || (hdr.flags & BLOSC_MEMCPYED) != 0 {
            if (hdr.flags & BLOSC_MEMCPYED) != 0 {
                let end = BLOSC_MIN_HEADER_LEN
                    .checked_add(hdr.nbytes)
                    .ok_or_else(|| blosc_err(chunk_key, "blosc memcpy length overflow"))?;
                if hdr.cbytes != end || end > src.len() {
                    return Err(blosc_err(
                        chunk_key,
                        format!(
                            "inconsistent blosc memcpy payload (need cbytes={end}, got cbytes={}, src_len={})",
                            hdr.cbytes,
                            src.len()
                        ),
                    ));
                }
            }
            return Ok(Self {
                src,
                hdr,
                nblocks: 0,
                bstarts_end: BLOSC_MIN_HEADER_LEN,
                compcode: hdr.compcode(),
                do_shuffle: false,
                do_bitshuffle: false,
                do_delta: false,
                split: false,
            });
        }

        if hdr.blocksize == 0 {
            return Err(blosc_err(chunk_key, "blosc header has blocksize 0"));
        }

        let nblocks = hdr.nbytes.div_ceil(hdr.blocksize);
        let bstarts_end = BLOSC_MIN_HEADER_LEN
            .checked_add(
                nblocks
                    .checked_mul(4)
                    .ok_or_else(|| blosc_err(chunk_key, "nblocks overflow"))?,
            )
            .ok_or_else(|| blosc_err(chunk_key, "bstarts overflow"))?;
        if bstarts_end > hdr.cbytes {
            return Err(blosc_err(
                chunk_key,
                format!(
                    "truncated blosc block index (need {bstarts_end}, cbytes {})",
                    hdr.cbytes
                ),
            ));
        }

        let compcode = hdr.compcode();
        // c-blosc applies one filter: byte-shuffle when its flag is set and typesize > 1,
        // otherwise bitshuffle when that flag is set.
        let do_shuffle = (hdr.flags & BLOSC_DOSHUFFLE) != 0 && hdr.typesize > 1;
        let do_bitshuffle = !do_shuffle && (hdr.flags & BLOSC_DOBITSHUFFLE) != 0;
        let do_delta = (hdr.flags & BLOSC_DODELTA) != 0;
        let split = (hdr.flags & BLOSC_NON_SPLIT) == 0;

        Ok(Self {
            src,
            hdr,
            nblocks,
            bstarts_end,
            compcode,
            do_shuffle,
            do_bitshuffle,
            do_delta,
            split,
        })
    }

    #[inline]
    pub(crate) fn nbytes(&self) -> usize {
        self.hdr.nbytes
    }

    #[inline]
    pub(crate) fn blocksize(&self) -> usize {
        self.hdr.blocksize
    }

    /// Maximum *actual* decoded length of any block in this chunk (`min(blocksize, nbytes)`).
    /// Always use this (never raw `blocksize()`) to size scratch buffers so a crafted header
    /// declaring `blocksize >> nbytes` cannot trigger an oversized allocation.
    #[inline]
    #[allow(dead_code)]
    pub(crate) fn max_block_len(&self) -> usize {
        if self.nblocks == 0 {
            0
        } else {
            self.hdr.blocksize.min(self.hdr.nbytes)
        }
    }

    #[inline]
    pub(crate) fn nblocks(&self) -> usize {
        self.nblocks
    }

    #[inline]
    pub(crate) fn do_delta(&self) -> bool {
        self.do_delta
    }

    #[inline]
    pub(crate) fn block_len(&self, j: usize) -> usize {
        if j + 1 == self.nblocks {
            self.hdr.nbytes - j * self.hdr.blocksize
        } else {
            self.hdr.blocksize
        }
    }

    #[inline]
    pub(crate) fn memcpy_slice(&self) -> Option<&'a [u8]> {
        if self.hdr.nbytes == 0 {
            Some(&[])
        } else if (self.hdr.flags & BLOSC_MEMCPYED) != 0 {
            Some(&self.src[BLOSC_MIN_HEADER_LEN..BLOSC_MIN_HEADER_LEN + self.hdr.nbytes])
        } else {
            None
        }
    }

    /// Decode and unfilter block `j` directly into `&mut out_block[..bsize]` using in-place
    /// decompression and `unshuffle_into` / `unbitshuffle_into`.
    pub(crate) fn decode_block_into(
        &self,
        j: usize,
        out_block: &mut [u8],
        scratch: &mut BloscScratch,
        chunk_key: &str,
    ) -> Result<usize, ZarrError> {
        if j >= self.nblocks {
            return Err(blosc_err(
                chunk_key,
                format!("blosc block index {j} out of range (nblocks {})", self.nblocks),
            ));
        }
        let bsize = self.block_len(j);
        if out_block.len() < bsize {
            return Err(blosc_err(
                chunk_key,
                format!(
                    "blosc block {j} output buffer too small (need {bsize}, have {})",
                    out_block.len()
                ),
            ));
        }
        let off_pos = BLOSC_MIN_HEADER_LEN
            .checked_add(j.checked_mul(4).ok_or_else(|| blosc_err(chunk_key, "block offset overflow"))?)
            .ok_or_else(|| blosc_err(chunk_key, "block offset overflow"))?;
        let Some(&off_bytes) = self
            .src
            .get(off_pos..self.hdr.cbytes)
            .and_then(|s| s.first_chunk::<4>())
        else {
            return Err(blosc_err(
                chunk_key,
                format!("truncated blosc block {j} offset"),
            ));
        };
        let bstart = i32::from_le_bytes(off_bytes);
        if bstart < 0 || (bstart as usize) < self.bstarts_end || (bstart as usize) > self.hdr.cbytes
        {
            return Err(blosc_err(
                chunk_key,
                format!("invalid blosc block {j} offset {bstart}"),
            ));
        }
        let out_block = &mut out_block[..bsize];

        let mut pos = bstart as usize;

        // Blosc 1.x splits a full block into `typesize` independent streams when the no-split
        // bit is clear; the trailing partial block (`bsize < hdr.blocksize`) is never split.
        let is_split_block = self.split
            && self.hdr.typesize <= BLOSC_MAX_SPLITS
            && bsize / self.hdr.typesize >= BLOSC_MIN_BUFFERSIZE
            && bsize == self.hdr.blocksize;
        if is_split_block && !bsize.is_multiple_of(self.hdr.typesize) {
            // c-blosc rejects this too: the streams would not cover the block.
            return Err(blosc_err(
                chunk_key,
                format!(
                    "split block {j} of {bsize} bytes is not a multiple of typesize {}",
                    self.hdr.typesize
                ),
            ));
        }
        let nstreams = if is_split_block { self.hdr.typesize } else { 1 };
        let stream_uncomp = bsize / nstreams;

        // A bitshuffle block whose element count is not a multiple of 8 was stored as-is.
        let filter_block = self.do_shuffle
            || (self.do_bitshuffle && blosc_block_is_bitshuffled(bsize, self.hdr.typesize));

        // Fast path: unsplit verbatim filtered block — unshuffle/unbitshuffle directly from the
        // borrowed input slice into `out_block`, skipping `block_scratch` entirely.
        if filter_block && nstreams == 1 {
            let Some(&ct_bytes) = self
                .src
                .get(pos..self.hdr.cbytes)
                .and_then(|s| s.first_chunk::<4>())
            else {
                return Err(blosc_err(
                    chunk_key,
                    format!("truncated stream header in block {j}"),
                ));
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
                if pos + ctbytes > self.hdr.cbytes {
                    return Err(blosc_err(
                        chunk_key,
                        format!("truncated stream payload in block {j} (need {ctbytes})"),
                    ));
                }
                let comp_slice = &self.src[pos..pos + ctbytes];
                if self.do_shuffle {
                    unshuffle_into(comp_slice, out_block, self.hdr.typesize);
                } else {
                    unbitshuffle_into(
                        comp_slice,
                        out_block,
                        self.hdr.typesize,
                        &mut scratch.bit_scratch,
                    );
                }
                return Ok(bsize);
            }
            if ctbytes == 0 {
                // Zero-run optimization: filtering all zeros produces all zeros.
                out_block.fill(0);
                return Ok(bsize);
            }
        }

        let block_dst = if filter_block {
            if scratch.block_scratch.len() < bsize {
                scratch
                    .block_scratch
                    .resize(self.hdr.blocksize.min(self.hdr.nbytes).max(bsize), 0);
            }
            &mut scratch.block_scratch[..bsize]
        } else {
            &mut *out_block
        };

        for stream_dst in block_dst.chunks_exact_mut(stream_uncomp) {
            let Some(&ct_bytes) = self
                .src
                .get(pos..self.hdr.cbytes)
                .and_then(|s| s.first_chunk::<4>())
            else {
                return Err(blosc_err(
                    chunk_key,
                    format!("truncated stream header in block {j}"),
                ));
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
            if pos + ctbytes > self.hdr.cbytes {
                return Err(blosc_err(
                    chunk_key,
                    format!("truncated stream payload in block {j} (need {ctbytes})"),
                ));
            }
            let comp_slice = &self.src[pos..pos + ctbytes];
            pos += ctbytes;

            if ctbytes == stream_uncomp {
                // Uncompressed stream (stored verbatim because compression did not shrink it).
                stream_dst.copy_from_slice(comp_slice);
            } else {
                decompress_blosc_stream(self.compcode, comp_slice, stream_dst, j, chunk_key)?;
            }
        }

        // Apply inverse filter(s) to the decoded block.
        if filter_block {
            let block_src = &scratch.block_scratch[..bsize];
            if self.do_shuffle {
                unshuffle_into(block_src, out_block, self.hdr.typesize);
            } else {
                unbitshuffle_into(
                    block_src,
                    out_block,
                    self.hdr.typesize,
                    &mut scratch.bit_scratch,
                );
            }
        }

        Ok(bsize)
    }

    /// Decode contiguous block range `b_start..=b_end` into a compact `Vec<u8>` whose byte 0
    /// corresponds to logical offset `b_start * self.blocksize()`.
    #[allow(dead_code)]
    pub(crate) fn decode_block_range(
        &self,
        b_start: usize,
        b_end: usize,
        chunk_key: &str,
    ) -> Result<Vec<u8>, ZarrError> {
        if self.nblocks == 0 || b_start > b_end || b_end >= self.nblocks {
            return Err(blosc_err(
                chunk_key,
                format!(
                    "invalid blosc block range {b_start}..={b_end} (nblocks {})",
                    self.nblocks
                ),
            ));
        }
        let start_byte = b_start
            .checked_mul(self.hdr.blocksize)
            .ok_or_else(|| blosc_err(chunk_key, "block range start overflow"))?;
        let end_byte = b_end
            .checked_add(1)
            .and_then(|n| n.checked_mul(self.hdr.blocksize))
            .map(|e| e.min(self.hdr.nbytes))
            .unwrap_or(self.hdr.nbytes);
        let mut out = vec![0u8; end_byte.saturating_sub(start_byte)];
        let mut scratch = BloscScratch::default();
        for j in b_start..=b_end {
            let dst_off = j * self.hdr.blocksize - start_byte;
            let bsize = self.block_len(j);
            self.decode_block_into(j, &mut out[dst_off..dst_off + bsize], &mut scratch, chunk_key)?;
        }
        Ok(out)
    }
}

/// Decompress a Blosc 1.x buffer, enforcing `expected` and `MAX_DECODED_CHUNK_BYTES` before
/// allocating.
pub fn decompress_blosc(
    src: &[u8],
    expected: usize,
    chunk_key: &str,
) -> Result<Vec<u8>, ZarrError> {
    let dec = BloscBlockDecoder::open(src, expected, chunk_key)?;
    if let Some(raw) = dec.memcpy_slice() {
        return Ok(raw.to_vec());
    }

    let mut out = vec![0u8; dec.nbytes()];
    let mut scratch = BloscScratch::default();

    for j in 0..dec.nblocks() {
        let dst_start = j * dec.blocksize();
        let bsize = dec.block_len(j);
        dec.decode_block_into(
            j,
            &mut out[dst_start..dst_start + bsize],
            &mut scratch,
            chunk_key,
        )?;
    }

    if dec.do_delta() {
        // Blosc delta filter stores differences relative to the first block's reference bytes.
        // Undo per-block delta against the first block (if multiple blocks).
        let ref_len = dec.blocksize().min(dec.nbytes());
        for j in 1..dec.nblocks() {
            let start = j * dec.blocksize();
            let len = (dec.nbytes() - start).min(ref_len);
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

        // Verify BloscBlockDecoder partial range + bounded max_block_len on multi-block chunk.
        let dec = BloscBlockDecoder::open(&buf, nbytes, "era5/0.0.0").unwrap();
        assert_eq!(dec.nblocks(), 2);
        assert_eq!(dec.max_block_len(), blocksize);
        assert_eq!(dec.decode_block_range(1, 1, "era5/0.0.0").unwrap(), &expected[blocksize..]);
        assert!(dec.decode_block_range(0, 2, "era5/0.0.0").is_err());
    }

    #[test]
    fn blosc_block_decoder_bounds_oversized_blocksize_header() {
        // Crafted header: nbytes=64, blocksize=1 GiB, valid pre-encoded Zstd RLE frame (pure-Rust).
        let zstd_frame = [0x28, 0xb5, 0x2f, 0xfd, 0x20, 64, 0x03, 0x02, 0, 77];
        let nbytes = 64u32;
        let huge_blocksize = 1u32 << 30;
        let bstart = BLOSC_MIN_HEADER_LEN as u32 + 4;
        let frame_size = zstd_frame.len() as u32;
        let cbytes = bstart + 4 + frame_size;
        let mut zstd = vec![2, 1, BLOSC_NON_SPLIT | (COMP_ZSTD << 5), 1];
        for value in [nbytes, huge_blocksize, cbytes, bstart, frame_size] {
            zstd.extend_from_slice(&value.to_le_bytes());
        }
        zstd.extend_from_slice(&zstd_frame);

        let dec = BloscBlockDecoder::open(&zstd, 64, "c/0").unwrap();
        assert_eq!(dec.nblocks(), 1);
        assert_eq!(dec.max_block_len(), 64, "max_block_len must clamp to nbytes");
        let mut out = vec![0u8; dec.max_block_len()];
        let mut scratch = BloscScratch::default();
        assert_eq!(dec.decode_block_into(0, &mut out, &mut scratch, "c/0").unwrap(), 64);
        assert_eq!(out, [77u8; 64]);
        assert!(dec.decode_block_into(1, &mut out, &mut scratch, "c/0").is_err());
        assert!(dec.decode_block_into(0, &mut out[..16], &mut scratch, "c/0").is_err());

        // Memcpy frame with inconsistent cbytes (smaller than 16 + nbytes) must be rejected
        // rather than reading trailing buffer bytes past cbytes.
        let mut bad_memcpy = vec![2, 1, BLOSC_MEMCPYED, 1];
        for value in [8u32, 8, 20 /* != 16 + 8 */, 0] {
            bad_memcpy.extend_from_slice(&value.to_le_bytes());
        }
        bad_memcpy.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        assert!(BloscBlockDecoder::open(&bad_memcpy, 8, "c/0").is_err());

        // Blosc 1.x reserved delta flag (0x08) must be rejected consistently.
        let mut delta_frame = zstd.clone();
        delta_frame[2] |= BLOSC_DODELTA;
        assert!(BloscBlockDecoder::open(&delta_frame, 64, "c/0").is_err());
        assert!(decompress_blosc(&delta_frame, 64, "c/0").is_err());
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
