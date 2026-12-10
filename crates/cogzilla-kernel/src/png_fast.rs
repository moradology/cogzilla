#[cfg(any(
    all(feature = "c-codecs", not(target_arch = "wasm32")),
    target_arch = "wasm32",
    test
))]
use std::cell::RefCell;
use std::sync::OnceLock;

use bytes::Bytes;
#[cfg(all(feature = "c-codecs", not(target_arch = "wasm32")))]
use libdeflater::{CompressionLvl, Compressor};

const PNG_SIG: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];
const PNG_IEND: [u8; 12] = [0, 0, 0, 0, b'I', b'E', b'N', b'D', 0xAE, 0x42, 0x60, 0x82];

#[cfg(any(
    all(feature = "c-codecs", not(target_arch = "wasm32")),
    target_arch = "wasm32",
    test
))]
const MAX_RETAINED_PNG_SCRATCH_BYTES: usize = 2 * 1024 * 1024;

#[cfg(any(target_arch = "wasm32", test))]
const MAX_POOLED_PNG_BUFS: usize = 1;

/// Minimum encoded PNG byte size eligible for `WASM_PNG_OUT_POOL` (`16 KiB`), so tiny 1×1 /
/// thumbnail PNGs allocate exact buffers without pinning a tile-sized pooled buffer.
#[cfg(any(target_arch = "wasm32", test))]
const MIN_POOLED_PNG_CAP_BYTES: usize = 16 * 1024;

/// Canonical pooled capacity tier (`68 KiB`) for 256×256 8-bit grayscale (`65,833 B`) and indexed
/// palette (`~66,645..66,800 B`) stored-block PNG tiles.
#[cfg(any(target_arch = "wasm32", test))]
const INDEXED_TILE_PNG_CAP_BYTES: usize = 68 * 1024;

/// Canonical pooled capacity tier (`264 KiB`) for 256×256 GrayAlpha8 / RGB8 (`196,947 B`) / RGBA8
/// (`262,488 B`) stored-block PNG tiles, avoiding stepwise `197 KiB -> 262 KiB` reallocations.
#[cfg(any(target_arch = "wasm32", test))]
const RGBA_TILE_PNG_CAP_BYTES: usize = 264 * 1024;

#[cfg(all(feature = "c-codecs", not(target_arch = "wasm32")))]
struct PngTlsState {
    compressor: Compressor,
    scratch: Vec<u8>,
}

#[cfg(all(feature = "c-codecs", not(target_arch = "wasm32")))]
thread_local! {
    static PNG_TLS: RefCell<PngTlsState> = RefCell::new(PngTlsState {
        compressor: Compressor::new(CompressionLvl::new(1).unwrap_or_default()),
        scratch: Vec::new(),
    });
}

#[cfg(any(target_arch = "wasm32", test))]
thread_local! {
    static WASM_PNG_OUT_POOL: RefCell<Vec<Vec<u8>>> =
        const { RefCell::new(Vec::new()) };
}

#[cfg(any(target_arch = "wasm32", test))]
struct PooledPngBuf(Vec<u8>);

#[cfg(any(target_arch = "wasm32", test))]
impl AsRef<[u8]> for PooledPngBuf {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.0.as_slice()
    }
}

#[cfg(any(target_arch = "wasm32", test))]
impl Drop for PooledPngBuf {
    #[inline]
    fn drop(&mut self) {
        let mut buf = std::mem::take(&mut self.0);
        if buf.capacity() == 0 || buf.capacity() > MAX_RETAINED_PNG_SCRATCH_BYTES {
            return;
        }
        buf.clear();
        let _ = WASM_PNG_OUT_POOL.try_with(|cell| {
            if let Ok(mut pool) = cell.try_borrow_mut()
                && pool.len() < MAX_POOLED_PNG_BUFS
            {
                pool.push(buf);
            }
        });
    }
}

#[cfg(any(target_arch = "wasm32", test))]
#[inline]
fn pop_pooled_png_buf(min_cap: usize) -> Vec<u8> {
    WASM_PNG_OUT_POOL
        .try_with(|cell| {
            let Ok(mut pool) = cell.try_borrow_mut() else {
                return Vec::new();
            };
            if let Some(idx) = pool.iter().rposition(|b| b.capacity() >= min_cap) {
                return pool.swap_remove(idx);
            }
            if let Some((idx, _)) = pool.iter().enumerate().max_by_key(|(_, b)| b.capacity()) {
                return pool.swap_remove(idx);
            }
            Vec::new()
        })
        .unwrap_or_default()
}

#[cfg(any(target_arch = "wasm32", test))]
#[inline]
fn stored_png_exact_len(header_len: usize, filtered_len: usize) -> usize {
    let blocks = filtered_len.div_ceil(65_535).max(1);
    let zlib_len = 2 + blocks * 5 + filtered_len + 4;
    header_len + 8 + zlib_len + 4 + PNG_IEND.len()
}

#[cfg(any(target_arch = "wasm32", test))]
#[inline]
fn pooled_png_target_cap(min_cap: usize) -> usize {
    if min_cap <= INDEXED_TILE_PNG_CAP_BYTES {
        INDEXED_TILE_PNG_CAP_BYTES
    } else if min_cap <= RGBA_TILE_PNG_CAP_BYTES {
        RGBA_TILE_PNG_CAP_BYTES
    } else {
        min_cap
    }
}

/// Ensure `scratch` has at least `filtered_len` initialized bytes ready to receive PNG-filtered
/// scanlines; on `wasm32`, leases any available pooled PNG output buffer from `WASM_PNG_OUT_POOL`
/// with enough headroom for in-place stored-block framing so `SCRATCH.img_buf`,
/// `PNG_SCRATCH.filtered`, and `WASM_PNG_OUT_POOL` share a single `264 KiB` allocation.
#[inline]
pub fn prepare_png_scratch(scratch: &mut Vec<u8>, filtered_len: usize) {
    #[cfg(target_arch = "wasm32")]
    {
        // Worst-case header is indexed PNG with 256-entry PLTE + 1-byte tRNS (826 bytes).
        let worst_exact = stored_png_exact_len(PNG_SIG.len() + 25 + 12 + 768 + 13, filtered_len);
        if (MIN_POOLED_PNG_CAP_BYTES..=MAX_RETAINED_PNG_SCRATCH_BYTES).contains(&worst_exact) {
            let target_cap = pooled_png_target_cap(worst_exact);
            if scratch.capacity() == 0 {
                *scratch = pop_pooled_png_buf(target_cap);
            }
            if scratch.capacity() < target_cap {
                scratch.reserve_exact(target_cap - scratch.len());
            }
        }
    }
    if scratch.len() < filtered_len {
        scratch.resize(filtered_len, 0);
    }
}

#[inline(always)]
fn write_chunk(out: &mut Vec<u8>, chunk_type: [u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(&chunk_type);
    out.extend_from_slice(data);
    let mut hasher = crc32fast::Hasher::new();
    hasher.update(&chunk_type);
    hasher.update(data);
    out.extend_from_slice(&hasher.finalize().to_be_bytes());
}

#[cfg(all(feature = "c-codecs", not(target_arch = "wasm32")))]
#[inline]
fn encode_png_libdeflate(
    compressor: &mut Compressor,
    header_len: usize,
    filtered: &[u8],
    dst: &mut Vec<u8>,
    write_headers: impl FnOnce(&mut Vec<u8>),
) {
    let bound = compressor.zlib_compress_bound(filtered.len());
    let needed = header_len + 8 + bound + 4 + PNG_IEND.len();
    dst.clear();
    if dst.capacity() < needed {
        dst.reserve(needed);
    }
    dst.extend_from_slice(&PNG_SIG);
    write_headers(dst);

    let idat_hdr = dst.len();
    dst.extend_from_slice(&[0, 0, 0, 0, b'I', b'D', b'A', b'T']);
    let data_start = dst.len();
    dst.resize(data_start + bound, 0);

    #[allow(clippy::expect_used)]
    // invariant: dst slice length equals compressor.zlib_compress_bound(filtered.len())
    let written = compressor
        .zlib_compress(filtered, &mut dst[data_start..data_start + bound])
        .expect("invariant: libdeflate zlib_compress_bound guarantees sufficient space");
    dst.truncate(data_start + written);

    dst[idat_hdr..idat_hdr + 4].copy_from_slice(&(written as u32).to_be_bytes());
    let crc = crc32fast::hash(&dst[idat_hdr + 4..data_start + written]);
    dst.extend_from_slice(&crc.to_be_bytes());
    dst.extend_from_slice(&PNG_IEND);
}

/// Frame `filtered` PNG scanlines directly into caller-owned `out` (clearing any previous bytes
/// while reusing `out`'s existing heap capacity).
#[inline]
fn encode_png_direct_into(
    header_len: usize,
    filtered: &[u8],
    out: &mut Vec<u8>,
    write_headers: impl FnOnce(&mut Vec<u8>),
) {
    out.clear();
    #[cfg(all(feature = "c-codecs", not(target_arch = "wasm32")))]
    {
        PNG_TLS.with(|cell| {
            if let Ok(mut state) = cell.try_borrow_mut() {
                encode_png_libdeflate(
                    &mut state.compressor,
                    header_len,
                    filtered,
                    out,
                    write_headers,
                );
            } else {
                let mut fallback = Compressor::new(CompressionLvl::new(1).unwrap_or_default());
                encode_png_libdeflate(&mut fallback, header_len, filtered, out, write_headers);
            }
        });
    }
    #[cfg(target_arch = "wasm32")]
    {
        // Browser/WASM tiles stay local in memory and never cross a network, so emit an RFC 1950 /
        // RFC 1951 stored-block zlib stream directly into `out` without allocating a 32 KiB+
        // `flate2`/`zlib-rs` compressor state per tile.
        let needed = stored_png_exact_len(header_len, filtered.len());
        if out.capacity() < needed {
            out.reserve_exact(needed - out.len());
        }
        out.extend_from_slice(&PNG_SIG);
        write_headers(out);

        let idat_hdr = out.len();
        out.extend_from_slice(&[0, 0, 0, 0, b'I', b'D', b'A', b'T']);
        let data_start = out.len();
        write_zlib_stored(out, filtered);
        let written = out.len() - data_start;

        out[idat_hdr..idat_hdr + 4].copy_from_slice(&(written as u32).to_be_bytes());
        let crc = crc32fast::hash(&out[idat_hdr + 4..data_start + written]);
        out.extend_from_slice(&crc.to_be_bytes());
        out.extend_from_slice(&PNG_IEND);
    }
    #[cfg(not(any(
        all(feature = "c-codecs", not(target_arch = "wasm32")),
        target_arch = "wasm32"
    )))]
    {
        use std::io::Write;
        let needed = header_len + 8 + filtered.len() + 64 + 4 + PNG_IEND.len();
        if out.capacity() < needed {
            out.reserve(needed - out.len());
        }
        out.extend_from_slice(&PNG_SIG);
        write_headers(out);

        let idat_hdr = out.len();
        out.extend_from_slice(&[0, 0, 0, 0, b'I', b'D', b'A', b'T']);
        let data_start = out.len();
        {
            let mut enc = flate2::write::ZlibEncoder::new(&mut *out, flate2::Compression::fast());
            #[allow(clippy::expect_used)] // invariant: io::Write for Vec<u8> is infallible
            enc.write_all(filtered)
                .expect("invariant: flate2 write to Vec<u8> is infallible");
            #[allow(clippy::expect_used)] // invariant: io::Write for Vec<u8> is infallible
            enc.finish()
                .expect("invariant: flate2 finish to Vec<u8> is infallible");
        }
        let written = out.len() - data_start;

        out[idat_hdr..idat_hdr + 4].copy_from_slice(&(written as u32).to_be_bytes());
        let crc = crc32fast::hash(&out[idat_hdr + 4..data_start + written]);
        out.extend_from_slice(&crc.to_be_bytes());
        out.extend_from_slice(&PNG_IEND);
    }
}

#[cfg(any(target_arch = "wasm32", test))]
#[inline]
fn encode_png_pooled(
    header_len: usize,
    filtered: &[u8],
    write_headers: impl FnOnce(&mut Vec<u8>),
) -> Bytes {
    let min_cap = stored_png_exact_len(header_len, filtered.len());
    if !(MIN_POOLED_PNG_CAP_BYTES..=MAX_RETAINED_PNG_SCRATCH_BYTES).contains(&min_cap) {
        let mut out = Vec::with_capacity(min_cap);
        encode_png_direct_into(header_len, filtered, &mut out, write_headers);
        return Bytes::from(out);
    }
    let target_cap = pooled_png_target_cap(min_cap);
    let mut out = pop_pooled_png_buf(target_cap);
    if out.capacity() < target_cap {
        out.reserve_exact(target_cap - out.len());
    }
    encode_png_direct_into(header_len, filtered, &mut out, write_headers);
    Bytes::from_owner(PooledPngBuf(out))
}

/// Compress `filtered` into a reusable bounded TLS scratch buffer and return an exact-sized
/// `Bytes` (`capacity == len`) on native servers (so downstream byte-budgeted caches like
/// `TileCache` never pin 12×–52× unused `zlib_compress_bound` capacity), or lease a pooled
/// reusable output `Vec<u8>` via [`Bytes::from_owner`] on `wasm32` where tiles are copied out
/// to a JS `Uint8Array` and dropped immediately.
#[inline]
fn encode_png_direct(
    header_len: usize,
    filtered: &[u8],
    write_headers: impl FnOnce(&mut Vec<u8>),
) -> Bytes {
    #[cfg(all(feature = "c-codecs", not(target_arch = "wasm32")))]
    {
        PNG_TLS.with(|cell| {
            let mut state = cell.borrow_mut();
            let PngTlsState {
                compressor,
                scratch,
            } = &mut *state;
            encode_png_libdeflate(compressor, header_len, filtered, scratch, write_headers);
            let bytes = Bytes::copy_from_slice(scratch);
            scratch.clear();
            if scratch.capacity() > MAX_RETAINED_PNG_SCRATCH_BYTES {
                *scratch = Vec::new();
            }
            bytes
        })
    }
    #[cfg(target_arch = "wasm32")]
    {
        encode_png_pooled(header_len, filtered, write_headers)
    }
    #[cfg(not(any(
        all(feature = "c-codecs", not(target_arch = "wasm32")),
        target_arch = "wasm32"
    )))]
    {
        let mut out = Vec::new();
        encode_png_direct_into(header_len, filtered, &mut out, write_headers);
        Bytes::copy_from_slice(&out)
    }
}

#[cfg(any(target_arch = "wasm32", all(test, feature = "deflate")))]
#[inline]
fn adler32_slice(data: &[u8]) -> u32 {
    // Adler-32 checksum (mod 65521 deferred every 5552 bytes; max s2 before mod fits in u32).
    const MOD_ADLER: u32 = 65_521;
    let mut s1: u32 = 1;
    let mut s2: u32 = 0;
    for chunk in data.chunks(5_552) {
        for &b in chunk {
            s1 += b as u32;
            s2 += s1;
        }
        s1 %= MOD_ADLER;
        s2 %= MOD_ADLER;
    }
    (s2 << 16) | s1
}

#[cfg(any(target_arch = "wasm32", all(test, feature = "deflate")))]
struct HeaderCursor<'a> {
    dst: &'a mut [u8],
    pos: usize,
}

#[cfg(any(target_arch = "wasm32", all(test, feature = "deflate")))]
impl HeaderCursor<'_> {
    #[inline(always)]
    fn push_bytes(&mut self, bytes: &[u8]) {
        self.dst[self.pos..self.pos + bytes.len()].copy_from_slice(bytes);
        self.pos += bytes.len();
    }

    #[inline(always)]
    fn write_chunk(&mut self, chunk_type: [u8; 4], data: &[u8]) {
        self.push_bytes(&(data.len() as u32).to_be_bytes());
        self.push_bytes(&chunk_type);
        self.push_bytes(data);
        let mut hasher = crc32fast::Hasher::new();
        hasher.update(&chunk_type);
        hasher.update(data);
        self.push_bytes(&hasher.finalize().to_be_bytes());
    }
}

/// Frame `filtered_len` scanline bytes already placed at `buf[..filtered_len]` into a complete
/// RFC 1950 / RFC 1951 stored-block PNG **in-place** inside `buf` (`0` extra heap allocations when
/// `buf.capacity() >= stored_png_exact_len(header_len, filtered_len)` and `0` `unsafe` code).
/// Outlined and non-generic on `wasm32` so all PNG encoders share one codegen site.
#[cfg(any(target_arch = "wasm32", all(test, feature = "deflate")))]
#[cfg_attr(target_arch = "wasm32", inline(never))]
fn frame_png_stored_in_place(
    ihdr: &[u8; 13],
    plte_trns: Option<(&[u8], Option<&[u8]>)>,
    buf: &mut Vec<u8>,
    filtered_len: usize,
) {
    let extra = plte_trns
        .map(|(plte, trns)| 12 + plte.len() + trns.map(|t| 12 + t.len()).unwrap_or(0))
        .unwrap_or(0);
    let header_len = PNG_SIG.len() + 25 + extra;
    assert!(buf.len() >= filtered_len);
    let exact_len = stored_png_exact_len(header_len, filtered_len);
    let adler = adler32_slice(&buf[..filtered_len]);
    buf.truncate(filtered_len);
    if buf.capacity() < exact_len {
        buf.reserve_exact(exact_len - buf.len());
    }
    buf.resize(exact_len, 0);

    let blocks_start = header_len + 10;
    let zlib_data_end = if filtered_len == 0 {
        buf[blocks_start..blocks_start + 5].copy_from_slice(&[0x01, 0x00, 0x00, 0xFF, 0xFF]);
        blocks_start + 5
    } else {
        let num_blocks = filtered_len.div_ceil(65_535);
        for j in (0..num_blocks).rev() {
            let src_off = j * 65_535;
            let chunk_len = (filtered_len - src_off).min(65_535);
            let hdr_off = blocks_start + j * 5 + src_off;
            let dst_off = hdr_off + 5;
            buf.copy_within(src_off..src_off + chunk_len, dst_off);
            let bfinal = u8::from(j + 1 == num_blocks);
            let len_u16 = chunk_len as u16;
            let nlen_u16 = !len_u16;
            buf[hdr_off] = bfinal;
            buf[hdr_off + 1..hdr_off + 3].copy_from_slice(&len_u16.to_le_bytes());
            buf[hdr_off + 3..hdr_off + 5].copy_from_slice(&nlen_u16.to_le_bytes());
        }
        blocks_start + num_blocks * 5 + filtered_len
    };

    buf[zlib_data_end..zlib_data_end + 4].copy_from_slice(&adler.to_be_bytes());
    let zlib_end = zlib_data_end + 4;
    let zlib_len = zlib_end - (header_len + 8);

    {
        let mut cursor = HeaderCursor {
            dst: &mut buf[..header_len],
            pos: 0,
        };
        cursor.push_bytes(&PNG_SIG);
        cursor.write_chunk(*b"IHDR", ihdr);
        if let Some((plte, trns)) = plte_trns {
            cursor.write_chunk(*b"PLTE", plte);
            if let Some(t) = trns {
                cursor.write_chunk(*b"tRNS", t);
            }
        }
        debug_assert_eq!(cursor.pos, header_len);
    }

    buf[header_len..header_len + 4].copy_from_slice(&(zlib_len as u32).to_be_bytes());
    buf[header_len + 4..header_len + 8].copy_from_slice(b"IDAT");
    buf[header_len + 8..header_len + 10].copy_from_slice(&[0x78, 0x01]);

    let crc = crc32fast::hash(&buf[header_len + 4..zlib_end]);
    buf[zlib_end..zlib_end + 4].copy_from_slice(&crc.to_be_bytes());
    buf[zlib_end + 4..zlib_end + 16].copy_from_slice(&PNG_IEND);
    debug_assert_eq!(zlib_end + 16, exact_len);
}

#[cfg(any(target_arch = "wasm32", all(test, feature = "deflate")))]
#[cfg_attr(target_arch = "wasm32", inline(never))]
fn encode_png_stored_from_scratch(
    ihdr: &[u8; 13],
    plte_trns: Option<(&[u8], Option<&[u8]>)>,
    scratch: &mut Vec<u8>,
    filtered_len: usize,
) -> Bytes {
    let extra = plte_trns
        .map(|(plte, trns)| 12 + plte.len() + trns.map(|t| 12 + t.len()).unwrap_or(0))
        .unwrap_or(0);
    let header_len = PNG_SIG.len() + 25 + extra;
    let exact_len = stored_png_exact_len(header_len, filtered_len);
    if !(MIN_POOLED_PNG_CAP_BYTES..=MAX_RETAINED_PNG_SCRATCH_BYTES).contains(&exact_len) {
        let mut out = Vec::with_capacity(exact_len);
        let filtered = &scratch[..filtered_len];
        out.extend_from_slice(&PNG_SIG);
        write_chunk(&mut out, *b"IHDR", ihdr);
        if let Some((plte, trns)) = plte_trns {
            write_chunk(&mut out, *b"PLTE", plte);
            if let Some(t) = trns {
                write_chunk(&mut out, *b"tRNS", t);
            }
        }
        let idat_hdr = out.len();
        out.extend_from_slice(&[0, 0, 0, 0, b'I', b'D', b'A', b'T']);
        let data_start = out.len();
        write_zlib_stored(&mut out, filtered);
        let written = out.len() - data_start;
        out[idat_hdr..idat_hdr + 4].copy_from_slice(&(written as u32).to_be_bytes());
        let crc = crc32fast::hash(&out[idat_hdr + 4..data_start + written]);
        out.extend_from_slice(&crc.to_be_bytes());
        out.extend_from_slice(&PNG_IEND);
        return Bytes::from(out);
    }
    let mut buf = std::mem::take(scratch);
    let target_cap = pooled_png_target_cap(exact_len);
    if buf.capacity() < target_cap {
        buf.reserve_exact(target_cap - buf.len());
    }
    frame_png_stored_in_place(ihdr, plte_trns, &mut buf, filtered_len);
    Bytes::from_owner(PooledPngBuf(buf))
}

/// Append an RFC 1950 / RFC 1951 uncompressed (stored-block) zlib stream for `data` directly into
/// `out` with zero intermediate heap allocations.
#[cfg(any(target_arch = "wasm32", all(test, feature = "deflate")))]
fn write_zlib_stored(out: &mut Vec<u8>, data: &[u8]) {
    // Zlib header: CMF = 0x78 (deflate, 32 KiB window), FLG = 0x01 ((0x7801 % 31) == 0).
    out.extend_from_slice(&[0x78, 0x01]);
    if data.is_empty() {
        // Single empty final stored block: BFINAL=1, BTYPE=00, LEN=0, NLEN=0xFFFF.
        out.extend_from_slice(&[0x01, 0x00, 0x00, 0xFF, 0xFF]);
    } else {
        let mut rem = data;
        while !rem.is_empty() {
            let chunk_len = rem.len().min(65_535);
            let (chunk, rest) = rem.split_at(chunk_len);
            let bfinal = u8::from(rest.is_empty());
            let len_u16 = chunk_len as u16;
            let nlen_u16 = !len_u16;
            out.push(bfinal);
            out.extend_from_slice(&len_u16.to_le_bytes());
            out.extend_from_slice(&nlen_u16.to_le_bytes());
            out.extend_from_slice(chunk);
            rem = rest;
        }
    }
    out.extend_from_slice(&adler32_slice(data).to_be_bytes());
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn filter_sub_avx2<const BPP: usize, const SHIFT: i32>(src: &[u8], out: &mut [u8]) {
    use std::arch::x86_64::*;
    let len = src.len();
    let mut i = 0usize;
    unsafe {
        let mut prev = _mm_setzero_si128();
        while i + 16 <= len {
            let cur = _mm_loadu_si128(src.as_ptr().add(i) as *const __m128i);
            let left = _mm_alignr_epi8::<SHIFT>(cur, prev);
            let diff = _mm_sub_epi8(cur, left);
            _mm_storeu_si128(out.as_mut_ptr().add(i) as *mut __m128i, diff);
            prev = cur;
            i += 16;
        }
    }
    while i < len {
        let left = if i >= BPP { src[i - BPP] } else { 0 };
        out[i] = src[i].wrapping_sub(left);
        i += 1;
    }
}

#[inline(always)]
fn filter_sub_row<const BPP: usize, const SHIFT: i32>(src: &[u8], dst_filtered: &mut [u8]) {
    dst_filtered[0] = 1;
    let out = &mut dst_filtered[1..1 + src.len()];
    let len = src.len();

    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        let mut i = 0usize;
        let mut prev = unsafe { vdupq_n_u8(0) };
        while i + 16 <= len {
            unsafe {
                let cur = vld1q_u8(src.as_ptr().add(i));
                let left = vextq_u8::<SHIFT>(prev, cur);
                let diff = vsubq_u8(cur, left);
                vst1q_u8(out.as_mut_ptr().add(i), diff);
                prev = cur;
            }
            i += 16;
        }
        while i < len {
            let left = if i >= BPP { src[i - BPP] } else { 0 };
            out[i] = src[i].wrapping_sub(left);
            i += 1;
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            unsafe { filter_sub_avx2::<BPP, SHIFT>(src, out) };
            return;
        }
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        let mut i = 0usize;
        let mut prev = u8x16_splat(0);
        while i + 16 <= len {
            unsafe {
                let cur = v128_load(src.as_ptr().add(i) as *const v128);
                let left = match BPP {
                    1 => i8x16_shuffle::<
                        15,
                        16,
                        17,
                        18,
                        19,
                        20,
                        21,
                        22,
                        23,
                        24,
                        25,
                        26,
                        27,
                        28,
                        29,
                        30,
                    >(prev, cur),
                    2 => i8x16_shuffle::<
                        14,
                        15,
                        16,
                        17,
                        18,
                        19,
                        20,
                        21,
                        22,
                        23,
                        24,
                        25,
                        26,
                        27,
                        28,
                        29,
                    >(prev, cur),
                    3 => i8x16_shuffle::<
                        13,
                        14,
                        15,
                        16,
                        17,
                        18,
                        19,
                        20,
                        21,
                        22,
                        23,
                        24,
                        25,
                        26,
                        27,
                        28,
                    >(prev, cur),
                    4 => i8x16_shuffle::<
                        12,
                        13,
                        14,
                        15,
                        16,
                        17,
                        18,
                        19,
                        20,
                        21,
                        22,
                        23,
                        24,
                        25,
                        26,
                        27,
                    >(prev, cur),
                    _ => unreachable!(),
                };
                let diff = i8x16_sub(cur, left);
                v128_store(out.as_mut_ptr().add(i) as *mut v128, diff);
                prev = cur;
            }
            i += 16;
        }
        while i < len {
            let left = if i >= BPP { src[i - BPP] } else { 0 };
            out[i] = src[i].wrapping_sub(left);
            i += 1;
        }
    }

    #[cfg(not(any(
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        let head = BPP.min(len);
        out[..head].copy_from_slice(&src[..head]);
        for i in BPP..len {
            out[i] = src[i].wrapping_sub(src[i - BPP]);
        }
    }
}

/// Apply PNG Sub filter (type = 1) to an RGBA8 scanline (`bpp = 4`) using ARM64 NEON or x86_64 AVX2.
#[inline(always)]
pub fn filter_sub_rgba_row(src_rgba: &[u8], dst_filtered: &mut [u8]) {
    filter_sub_row::<4, 12>(src_rgba, dst_filtered);
}

/// Apply PNG Sub filter (type = 1) to an opaque RGB8 scanline (`bpp = 3`) using NEON or AVX2.
#[inline(always)]
pub fn filter_sub_rgb_row(src_rgb: &[u8], dst_filtered: &mut [u8]) {
    filter_sub_row::<3, 13>(src_rgb, dst_filtered);
}

/// Apply PNG Sub filter (type = 1) to an 8-bit indexed/grayscale scanline (`bpp = 1`) using NEON or AVX2.
#[inline(always)]
pub fn filter_sub_u8_row(src: &[u8], dst_filtered: &mut [u8]) {
    filter_sub_row::<1, 15>(src, dst_filtered);
}

/// Apply PNG Sub filter (type = 1) to a Gray+Alpha (`bpp = 2`) scanline using NEON or AVX2.
#[inline(always)]
pub fn filter_sub_ga_row(src_ga: &[u8], dst_filtered: &mut [u8]) {
    filter_sub_row::<2, 14>(src_ga, dst_filtered);
}

#[inline(always)]
fn build_ihdr(width: u32, height: u32, bit_depth: u8, color_type: u8) -> [u8; 13] {
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = bit_depth;
    ihdr[9] = color_type;
    ihdr
}

/// Compress already-filtered PNG scanlines in a single whole-buffer `libdeflate` (native) or
/// stored-block (WASM) call directly into caller-owned `out`, reusing `out`'s heap capacity.
/// `color_type`: `0` = Gray8 (`L`), `2` = RGB8, `4` = GrayAlpha8 (`LA`), `6` = RGBA8.
pub fn encode_filtered_png_into(
    width: u32,
    height: u32,
    color_type: u8,
    filtered: &[u8],
    out: &mut Vec<u8>,
) {
    encode_filtered_png_depth_into(width, height, color_type, 8, filtered, out);
}

/// [`encode_filtered_png_into`] for samples of `bit_depth` bits (`8` or big-endian `16`).
pub fn encode_filtered_png_depth_into(
    width: u32,
    height: u32,
    color_type: u8,
    bit_depth: u8,
    filtered: &[u8],
    out: &mut Vec<u8>,
) {
    let ihdr = build_ihdr(width, height, bit_depth, color_type);
    encode_png_direct_into(PNG_SIG.len() + 25, filtered, out, |dst| {
        write_chunk(dst, *b"IHDR", &ihdr);
    });
}

/// Compress already-filtered 8-bit indexed (`color_type = 3`) PNG scanlines with a `PLTE`
/// palette chunk and optional `tRNS` transparency chunk directly into caller-owned `out`,
/// reusing `out`'s existing heap capacity.
pub fn encode_indexed_png_into(
    width: u32,
    height: u32,
    plte: &[u8],
    trns: Option<&[u8]>,
    filtered: &[u8],
    out: &mut Vec<u8>,
) {
    let ihdr = build_ihdr(width, height, 8, 3);
    let extra = 12 + plte.len() + trns.map(|t| 12 + t.len()).unwrap_or(0);
    encode_png_direct_into(PNG_SIG.len() + 25 + extra, filtered, out, |dst| {
        write_chunk(dst, *b"IHDR", &ihdr);
        write_chunk(dst, *b"PLTE", plte);
        if let Some(t) = trns {
            write_chunk(dst, *b"tRNS", t);
        }
    });
}

/// Compress already-filtered PNG scanlines in a single whole-buffer `libdeflate` call
/// and frame into a complete valid PNG `Bytes` buffer.
/// `color_type`: `0` = Gray8 (`L`), `2` = RGB8, `4` = GrayAlpha8 (`LA`), `6` = RGBA8.
pub fn encode_filtered_png(width: u32, height: u32, color_type: u8, filtered: &[u8]) -> Bytes {
    encode_filtered_png_depth(width, height, color_type, 8, filtered)
}

/// [`encode_filtered_png`] for samples of `bit_depth` bits: 8, or 16 with each sample
/// big-endian as PNG has them. The scanlines are filtered already, a filter byte before each.
pub fn encode_filtered_png_depth(
    width: u32,
    height: u32,
    color_type: u8,
    bit_depth: u8,
    filtered: &[u8],
) -> Bytes {
    let ihdr = build_ihdr(width, height, bit_depth, color_type);
    encode_png_direct(PNG_SIG.len() + 25, filtered, |out| {
        write_chunk(out, *b"IHDR", &ihdr);
    })
}

/// Compress already-filtered 8-bit indexed (`color_type = 3`) PNG scanlines with a `PLTE`
/// palette chunk and optional `tRNS` transparency chunk (3–4× smaller raw buffer & faster deflate
/// than 24/32-bit RGB/RGBA for colormapped single-band tiles!).
pub fn encode_indexed_png(
    width: u32,
    height: u32,
    plte: &[u8],
    trns: Option<&[u8]>,
    filtered: &[u8],
) -> Bytes {
    let ihdr = build_ihdr(width, height, 8, 3);
    let extra = 12 + plte.len() + trns.map(|t| 12 + t.len()).unwrap_or(0);
    encode_png_direct(PNG_SIG.len() + 25 + extra, filtered, |out| {
        write_chunk(out, *b"IHDR", &ihdr);
        write_chunk(out, *b"PLTE", plte);
        if let Some(t) = trns {
            write_chunk(out, *b"tRNS", t);
        }
    })
}

/// Encode `filtered_len` PNG-filtered scanline bytes sitting at `scratch[..filtered_len]`.
/// On `wasm32`, transfers ownership of `scratch` to frame stored-block PNG headers in-place and
/// recycles the underlying buffer back into `WASM_PNG_OUT_POOL` when the returned [`Bytes`] drops.
#[allow(
    clippy::ptr_arg,
    reason = "wasm32 transfers ownership of scratch Vec for in-place stored-block framing"
)]
pub fn encode_filtered_png_from_scratch(
    width: u32,
    height: u32,
    color_type: u8,
    scratch: &mut Vec<u8>,
    filtered_len: usize,
) -> Bytes {
    #[cfg(target_arch = "wasm32")]
    {
        let ihdr = build_ihdr(width, height, 8, color_type);
        encode_png_stored_from_scratch(&ihdr, None, scratch, filtered_len)
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        encode_filtered_png(width, height, color_type, &scratch[..filtered_len])
    }
}

/// Indexed (`color_type = 3`) counterpart to [`encode_filtered_png_from_scratch`].
#[allow(
    clippy::ptr_arg,
    reason = "wasm32 transfers ownership of scratch Vec for in-place stored-block framing"
)]
pub fn encode_indexed_png_from_scratch(
    width: u32,
    height: u32,
    plte: &[u8],
    trns: Option<&[u8]>,
    scratch: &mut Vec<u8>,
    filtered_len: usize,
) -> Bytes {
    #[cfg(target_arch = "wasm32")]
    {
        let ihdr = build_ihdr(width, height, 8, 3);
        encode_png_stored_from_scratch(&ihdr, Some((plte, trns)), scratch, filtered_len)
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        encode_indexed_png(width, height, plte, trns, &scratch[..filtered_len])
    }
}

/// Pre-encoded static transparent RGBA8 PNG for instant `<200ns` empty/nodata tile responses.
pub fn empty_transparent_png(size: u32) -> Bytes {
    let build_exact = |dim: u32| -> Bytes {
        let raw = vec![0u8; (dim as usize) * (1 + (dim as usize) * 4)];
        let mut out = Vec::new();
        encode_filtered_png_into(dim, dim, 6, &raw, &mut out);
        out.shrink_to_fit();
        Bytes::from(out)
    };
    match size {
        256 => {
            static PNG_256: OnceLock<Bytes> = OnceLock::new();
            PNG_256.get_or_init(|| build_exact(256)).clone()
        }
        512 => {
            static PNG_512: OnceLock<Bytes> = OnceLock::new();
            PNG_512.get_or_init(|| build_exact(512)).clone()
        }
        other => build_exact(other),
    }
}

#[cfg(test)]
mod depth_tests;

#[cfg(test)]
mod scratch_reuse_tests {
    use super::*;

    #[test]
    fn encode_into_matches_owned_and_reuses_buffer_capacity() {
        let mut out = Vec::with_capacity(512 * 1024);
        let orig_ptr = out.as_ptr();
        let orig_cap = out.capacity();

        let rgba_filtered: Vec<u8> = (0usize..(256 * (1 + 256 * 4)))
            .map(|i| {
                if i % (1 + 256 * 4) == 0 {
                    1
                } else {
                    (i.wrapping_mul(37) & 0xFF) as u8
                }
            })
            .collect();
        encode_filtered_png_into(256, 256, 6, &rgba_filtered, &mut out);
        assert_eq!(
            out.as_slice(),
            encode_filtered_png(256, 256, 6, &rgba_filtered).as_ref()
        );
        assert_eq!(out.as_ptr(), orig_ptr);
        assert_eq!(out.capacity(), orig_cap);

        let idx_filtered: Vec<u8> = (0usize..(256 * (1 + 256)))
            .map(|i| {
                if i % (1 + 256) == 0 {
                    1
                } else {
                    (i.wrapping_mul(19) & 0xFF) as u8
                }
            })
            .collect();
        let plte: Vec<u8> = (0..256)
            .flat_map(|i| [i as u8, (255 - i) as u8, (i / 2) as u8])
            .collect();
        encode_indexed_png_into(256, 256, &plte, Some(&[0u8]), &idx_filtered, &mut out);
        assert_eq!(
            out.as_slice(),
            encode_indexed_png(256, 256, &plte, Some(&[0u8]), &idx_filtered).as_ref()
        );
        assert_eq!(out.as_ptr(), orig_ptr);
        assert_eq!(out.capacity(), orig_cap);

        let gray16_filtered: Vec<u8> = (0..(32 * (1 + 32 * 2)))
            .map(|i| {
                if i % (1 + 32 * 2) == 0 {
                    0
                } else {
                    (i & 0xFF) as u8
                }
            })
            .collect();
        encode_filtered_png_depth_into(32, 32, 0, 16, &gray16_filtered, &mut out);
        assert_eq!(
            out.as_slice(),
            encode_filtered_png_depth(32, 32, 0, 16, &gray16_filtered).as_ref()
        );
        assert_eq!(out.as_ptr(), orig_ptr);
    }

    #[test]
    fn pooled_png_bytes_recycles_and_trims_oversized_buffers() {
        WASM_PNG_OUT_POOL.with(|cell| cell.borrow_mut().clear());

        // Pseudo-random incompressible scanlines so native `libdeflate` output (> 262 KiB) also
        // stays above the `capacity > len * 2` slack guard and exercises `Bytes::from_owner`.
        let mut s = 0x9E37_79B9_u32;
        let rgba_filtered: Vec<u8> = (0usize..(256 * (1 + 256 * 4)))
            .map(|i| {
                if i % (1 + 256 * 4) == 0 {
                    1
                } else {
                    s ^= s << 13;
                    s ^= s >> 17;
                    s ^= s << 5;
                    (s & 0xFF) as u8
                }
            })
            .collect();
        let ihdr = build_ihdr(256, 256, 8, 6);
        let mut expected_rgba = Vec::new();
        encode_filtered_png_into(256, 256, 6, &rgba_filtered, &mut expected_rgba);
        let first = encode_png_pooled(PNG_SIG.len() + 25, &rgba_filtered, |dst| {
            write_chunk(dst, *b"IHDR", &ihdr);
        });
        let first_ptr = first.as_ptr();
        assert_eq!(first.as_ref(), expected_rgba.as_slice());
        drop(first);
        assert_eq!(WASM_PNG_OUT_POOL.with(|cell| cell.borrow().len()), 1);

        // Next full-sized tile encode must reuse the exact underlying heap buffer after `Bytes` drop.
        let second = encode_png_pooled(PNG_SIG.len() + 25, &rgba_filtered, |dst| {
            write_chunk(dst, *b"IHDR", &ihdr);
        });
        assert_eq!(second.as_ptr(), first_ptr);
        drop(second);

        // 256x256 indexed/grayscale tile (~66 KiB) must also reuse the pooled buffer directly,
        // while tiny <16 KiB thumbnails allocate exact unpooled buffers without pinning 264 KiB.
        let gray256_filtered = vec![0u8; 256 * (1 + 256)];
        let gray256_ihdr = build_ihdr(256, 256, 8, 0);
        let mut expected_gray = Vec::new();
        encode_filtered_png_into(256, 256, 0, &gray256_filtered, &mut expected_gray);
        let gray256 = encode_png_pooled(PNG_SIG.len() + 25, &gray256_filtered, |dst| {
            write_chunk(dst, *b"IHDR", &gray256_ihdr);
        });
        assert_eq!(gray256.as_ptr(), first_ptr);
        assert_eq!(gray256.as_ref(), expected_gray.as_slice());
        drop(gray256);
        assert_eq!(WASM_PNG_OUT_POOL.with(|cell| cell.borrow().len()), 1);

        let tiny_filtered = vec![0u8; 4 * (1 + 4)];
        let tiny_ihdr = build_ihdr(4, 4, 8, 0);
        let mut expected_tiny = Vec::new();
        encode_filtered_png_into(4, 4, 0, &tiny_filtered, &mut expected_tiny);
        let tiny = encode_png_pooled(PNG_SIG.len() + 25, &tiny_filtered, |dst| {
            write_chunk(dst, *b"IHDR", &tiny_ihdr);
        });
        assert_ne!(tiny.as_ptr(), first_ptr);
        assert_eq!(tiny.as_ref(), expected_tiny.as_slice());
        assert_eq!(WASM_PNG_OUT_POOL.with(|cell| cell.borrow().len()), 1);
        drop(tiny);

        // Oversized (> MAX_RETAINED_PNG_SCRATCH_BYTES) buffer must be dropped rather than retained.
        WASM_PNG_OUT_POOL.with(|cell| cell.borrow_mut().clear());
        let huge = Vec::with_capacity(MAX_RETAINED_PNG_SCRATCH_BYTES + 4096);
        drop(Bytes::from_owner(PooledPngBuf(huge)));
        assert_eq!(WASM_PNG_OUT_POOL.with(|cell| cell.borrow().len()), 0);
    }

    #[cfg(feature = "deflate")]
    #[test]
    fn in_place_stored_png_framing_matches_reference_byte_for_byte_and_recycles() {
        WASM_PNG_OUT_POOL.with(|cell| cell.borrow_mut().clear());
        let plte: Vec<u8> = (0..256)
            .flat_map(|i| [i as u8, (255 - i) as u8, ((i * 3) & 0xFF) as u8])
            .collect();
        let trns = [0u8, 128u8, 255u8];

        let build_ref =
            |header_len: usize, payload: &[u8], write_headers: &dyn Fn(&mut Vec<u8>)| -> Vec<u8> {
                let mut out = Vec::with_capacity(stored_png_exact_len(header_len, payload.len()));
                out.extend_from_slice(&PNG_SIG);
                write_headers(&mut out);
                let idat_hdr = out.len();
                out.extend_from_slice(&[0, 0, 0, 0, b'I', b'D', b'A', b'T']);
                let data_start = out.len();
                write_zlib_stored(&mut out, payload);
                let written = out.len() - data_start;
                out[idat_hdr..idat_hdr + 4].copy_from_slice(&(written as u32).to_be_bytes());
                let crc = crc32fast::hash(&out[idat_hdr + 4..data_start + written]);
                out.extend_from_slice(&crc.to_be_bytes());
                out.extend_from_slice(&PNG_IEND);
                out
            };

        // Boundary lengths across stored-block (65,535) and Adler-32 (5,552) chunk boundaries.
        for &len in &[
            0usize, 1, 2, 5_552, 5_553, 65_534, 65_535, 65_536, 131_070, 131_071, 262_400,
        ] {
            let payload: Vec<u8> = (0..len)
                .map(|i| ((i.wrapping_mul(97) ^ (i >> 7) ^ 0xA5) & 0xFF) as u8)
                .collect();

            // 1. Direct RGBA/Gray IHDR header, with trailing stale bytes in `buf` beyond `len`.
            let ihdr = build_ihdr(256, 256, 8, 6);
            let expected_ihdr = build_ref(PNG_SIG.len() + 25, &payload, &|dst| {
                write_chunk(dst, *b"IHDR", &ihdr);
            });
            let mut buf = payload.clone();
            buf.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF, 0x11, 0x22, 0x33]);
            frame_png_stored_in_place(&ihdr, None, &mut buf, len);
            assert_eq!(buf, expected_ihdr, "IHDR in-place mismatch at len={len}");

            // 2. Indexed IHDR + PLTE + tRNS header via `encode_png_stored_from_scratch` + pool reuse.
            let idx_ihdr = build_ihdr(256, 256, 8, 3);
            let idx_hdr_len = PNG_SIG.len() + 25 + 12 + plte.len() + 12 + trns.len();
            let expected_idx = build_ref(idx_hdr_len, &payload, &|dst| {
                write_chunk(dst, *b"IHDR", &idx_ihdr);
                write_chunk(dst, *b"PLTE", &plte);
                write_chunk(dst, *b"tRNS", &trns);
            });
            let mut scratch = pop_pooled_png_buf(RGBA_TILE_PNG_CAP_BYTES);
            if scratch.len() < len {
                scratch.resize(len, 0);
            }
            scratch[..len].copy_from_slice(&payload);
            let pooled_ptr_before = (len >= MIN_POOLED_PNG_CAP_BYTES
                && scratch.capacity() >= RGBA_TILE_PNG_CAP_BYTES)
                .then_some(scratch.as_ptr());
            let bytes = encode_png_stored_from_scratch(
                &idx_ihdr,
                Some((&plte, Some(&trns))),
                &mut scratch,
                len,
            );
            assert_eq!(
                bytes.as_ref(),
                expected_idx.as_slice(),
                "PLTE+tRNS mismatch at len={len}"
            );
            if let Some(prev_ptr) = pooled_ptr_before {
                assert_eq!(
                    bytes.as_ptr(),
                    prev_ptr,
                    "must frame in-place without realloc at len={len}"
                );
            }
            drop(bytes);
        }
    }
}

#[cfg(test)]
mod filter_sub_tests {
    use super::*;

    fn filter_sub_scalar<const BPP: usize>(src: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(1 + src.len());
        out.push(1);
        for i in 0..src.len() {
            let left = if i >= BPP { src[i - BPP] } else { 0 };
            out.push(src[i].wrapping_sub(left));
        }
        out
    }

    #[test]
    fn filter_sub_simd_matches_scalar_across_bpp_and_lengths() {
        let lengths = [
            0usize, 1, 2, 3, 4, 7, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 255, 256, 257,
        ];
        for &len in &lengths {
            let src: Vec<u8> = (0..len)
                .map(|i| ((i.wrapping_mul(73) ^ (i >> 2) ^ 0x5A) & 0xFF) as u8)
                .collect();

            let mut dst = vec![0xEEu8; 1 + len];
            filter_sub_u8_row(&src, &mut dst);
            assert_eq!(dst, filter_sub_scalar::<1>(&src), "bpp=1 len={len}");

            dst.fill(0xEE);
            filter_sub_ga_row(&src, &mut dst);
            assert_eq!(dst, filter_sub_scalar::<2>(&src), "bpp=2 len={len}");

            dst.fill(0xEE);
            filter_sub_rgb_row(&src, &mut dst);
            assert_eq!(dst, filter_sub_scalar::<3>(&src), "bpp=3 len={len}");

            dst.fill(0xEE);
            filter_sub_rgba_row(&src, &mut dst);
            assert_eq!(dst, filter_sub_scalar::<4>(&src), "bpp=4 len={len}");

            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx2") {
                let mut avx = vec![0xDDu8; len];
                // SAFETY: AVX2 availability verified above; `avx.len() == src.len()`.
                unsafe { filter_sub_avx2::<1, 15>(&src, &mut avx) };
                assert_eq!(
                    &avx,
                    &filter_sub_scalar::<1>(&src)[1..],
                    "avx2 bpp=1 len={len}"
                );

                avx.fill(0xDD);
                unsafe { filter_sub_avx2::<2, 14>(&src, &mut avx) };
                assert_eq!(
                    &avx,
                    &filter_sub_scalar::<2>(&src)[1..],
                    "avx2 bpp=2 len={len}"
                );

                avx.fill(0xDD);
                unsafe { filter_sub_avx2::<3, 13>(&src, &mut avx) };
                assert_eq!(
                    &avx,
                    &filter_sub_scalar::<3>(&src)[1..],
                    "avx2 bpp=3 len={len}"
                );

                avx.fill(0xDD);
                unsafe { filter_sub_avx2::<4, 12>(&src, &mut avx) };
                assert_eq!(
                    &avx,
                    &filter_sub_scalar::<4>(&src)[1..],
                    "avx2 bpp=4 len={len}"
                );
            }
        }
    }
}
