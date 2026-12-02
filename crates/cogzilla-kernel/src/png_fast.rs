#[cfg(all(feature = "c-codecs", not(target_arch = "wasm32")))]
use std::cell::RefCell;
use std::sync::OnceLock;

use bytes::Bytes;
#[cfg(all(feature = "c-codecs", not(target_arch = "wasm32")))]
use libdeflater::{CompressionLvl, Compressor};

const PNG_SIG: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];
const PNG_IEND: [u8; 12] = [0, 0, 0, 0, b'I', b'E', b'N', b'D', 0xAE, 0x42, 0x60, 0x82];

#[cfg(all(feature = "c-codecs", not(target_arch = "wasm32")))]
thread_local! {
    static PNG_COMPRESSOR: RefCell<Compressor> = RefCell::new(
        Compressor::new(CompressionLvl::new(1).unwrap_or_default()),
    );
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

/// Reserve an output PNG buffer, write the header chunks via `write_headers`, then compress
/// `filtered` directly into the `IDAT` payload in place and append CRC + `IEND` with zero
/// intermediate copy.
#[inline]
fn encode_png_direct(
    header_len: usize,
    filtered: &[u8],
    write_headers: impl FnOnce(&mut Vec<u8>),
) -> Bytes {
    #[cfg(all(feature = "c-codecs", not(target_arch = "wasm32")))]
    {
        PNG_COMPRESSOR.with(|cell| {
            let mut compressor = cell.borrow_mut();
            let bound = compressor.zlib_compress_bound(filtered.len());
            let mut out = Vec::with_capacity(header_len + 8 + bound + 4 + PNG_IEND.len());
            out.extend_from_slice(&PNG_SIG);
            write_headers(&mut out);

            let idat_hdr = out.len();
            out.extend_from_slice(&[0, 0, 0, 0, b'I', b'D', b'A', b'T']);
            let data_start = out.len();
            out.resize(data_start + bound, 0);

            #[allow(clippy::expect_used)] // invariant: dst length equals compressor.zlib_compress_bound(filtered.len())
            let written = compressor
                .zlib_compress(filtered, &mut out[data_start..data_start + bound])
                .expect("invariant: libdeflate zlib_compress_bound guarantees sufficient space");
            out.truncate(data_start + written);

            out[idat_hdr..idat_hdr + 4].copy_from_slice(&(written as u32).to_be_bytes());
            let crc = crc32fast::hash(&out[idat_hdr + 4..data_start + written]);
            out.extend_from_slice(&crc.to_be_bytes());
            out.extend_from_slice(&PNG_IEND);
            Bytes::from(out)
        })
    }
    #[cfg(not(all(feature = "c-codecs", not(target_arch = "wasm32"))))]
    {
        use std::io::Write;
        let mut out = Vec::with_capacity(header_len + 8 + filtered.len() + 64 + 4 + PNG_IEND.len());
        out.extend_from_slice(&PNG_SIG);
        write_headers(&mut out);

        let idat_hdr = out.len();
        out.extend_from_slice(&[0, 0, 0, 0, b'I', b'D', b'A', b'T']);
        let data_start = out.len();
        {
            // Browser/WASM tiles stay local in memory and never cross a network, so skip pure-Rust
            // miniz_oxide LZ77/Huffman compression and emit RFC 1950/1951 stored blocks instead.
            #[cfg(target_arch = "wasm32")]
            let compression = flate2::Compression::none();
            #[cfg(not(target_arch = "wasm32"))]
            let compression = flate2::Compression::fast();
            let mut enc = flate2::write::ZlibEncoder::new(&mut out, compression);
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
        Bytes::from(out)
    }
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

    #[cfg(not(target_arch = "aarch64"))]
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

/// Compress already-filtered PNG scanlines in a single whole-buffer `libdeflate` call
/// and frame into a complete valid PNG `Bytes` buffer.
/// `color_type`: `0` = Gray8 (`L`), `2` = RGB8, `4` = GrayAlpha8 (`LA`), `6` = RGBA8.
pub fn encode_filtered_png(width: u32, height: u32, color_type: u8, filtered: &[u8]) -> Bytes {
    encode_filtered_png_depth(width, height, color_type, 8, filtered)
}

/// [`encode_filtered_png`] for samples of `bit_depth` bits: 8, or 16 with each sample
/// big-endian as PNG has them. The scanlines are filtered already, a filter byte before each.
pub fn encode_filtered_png_depth(width: u32, height: u32, color_type: u8, bit_depth: u8, filtered: &[u8]) -> Bytes {
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = bit_depth;
    ihdr[9] = color_type;
    ihdr[10] = 0;
    ihdr[11] = 0;
    ihdr[12] = 0;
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
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8; // 8-bit palette index
    ihdr[9] = 3; // color_type = 3 (Indexed-color)
    ihdr[10] = 0;
    ihdr[11] = 0;
    ihdr[12] = 0;
    let extra = 12 + plte.len() + trns.map(|t| 12 + t.len()).unwrap_or(0);
    encode_png_direct(PNG_SIG.len() + 25 + extra, filtered, |out| {
        write_chunk(out, *b"IHDR", &ihdr);
        write_chunk(out, *b"PLTE", plte);
        if let Some(t) = trns {
            write_chunk(out, *b"tRNS", t);
        }
    })
}

/// Pre-encoded static transparent RGBA8 PNG for instant `<200ns` empty/nodata tile responses.
pub fn empty_transparent_png(size: u32) -> Bytes {
    match size {
        256 => {
            static PNG_256: OnceLock<Bytes> = OnceLock::new();
            PNG_256
                .get_or_init(|| {
                    let raw = vec![0u8; 256 * (1 + 256 * 4)];
                    encode_filtered_png(256, 256, 6, &raw)
                })
                .clone()
        }
        512 => {
            static PNG_512: OnceLock<Bytes> = OnceLock::new();
            PNG_512
                .get_or_init(|| {
                    let raw = vec![0u8; 512 * (1 + 512 * 4)];
                    encode_filtered_png(512, 512, 6, &raw)
                })
                .clone()
        }
        other => {
            let raw = vec![0u8; (other as usize) * (1 + (other as usize) * 4)];
            encode_filtered_png(other, other, 6, &raw)
        }
    }
}

#[cfg(test)]
mod depth_tests {
    use super::*;

    /// The IHDR of a PNG: width, height, bit depth, colour type.
    fn header(png: &[u8]) -> (u32, u32, u8, u8) {
        assert_eq!(&png[..8], &PNG_SIG);
        assert_eq!(&png[12..16], b"IHDR");
        (
            u32::from_be_bytes([png[16], png[17], png[18], png[19]]),
            u32::from_be_bytes([png[20], png[21], png[22], png[23]]),
            png[24],
            png[25],
        )
    }

    #[test]
    fn eight_bits_is_what_it_was() {
        // Two rows of three grey pixels, unfiltered.
        let rows = [0u8, 1, 2, 3, 0, 4, 5, 6];
        let plain = encode_filtered_png(3, 2, 0, &rows);
        assert_eq!(plain, encode_filtered_png_depth(3, 2, 0, 8, &rows));
        assert_eq!(header(&plain), (3, 2, 8, 0));
    }

    #[test]
    fn sixteen_bits_says_so_and_holds_its_rows() {
        // One row of two grey-and-alpha pixels of 16 bits: 0x0102 opaque, 0xfffe clear.
        let rows = [0u8, 0x01, 0x02, 0xff, 0xff, 0xff, 0xfe, 0x00, 0x00];
        let png = encode_filtered_png_depth(2, 1, 4, 16, &rows);
        assert_eq!(header(&png), (2, 1, 16, 4));
        // IDAT follows IHDR: length, tag, a zlib stream that inflates to the rows.
        let at = 8 + 25;
        assert_eq!(&png[at + 4..at + 8], b"IDAT");
        let len = u32::from_be_bytes([png[at], png[at + 1], png[at + 2], png[at + 3]]) as usize;
        let mut out = vec![0u8; rows.len()];
        let n = cogzilla_codec::inflate_into(
            &png[at + 8..at + 8 + len],
            &mut out,
            cogzilla_codec::DeflateWrapper::Zlib,
        )
        .expect("a zlib stream");
        assert_eq!(&out[..n], &rows);
    }

    #[test]
    fn direct_png_encoding_is_byte_identical_to_two_buffer_reference() {
        let mut filtered = Vec::with_capacity(16 * 17);
        for y in 0..16u8 {
            filtered.push(1);
            for x in 0..16u8 {
                filtered.push(y.wrapping_mul(13).wrapping_add(x.wrapping_mul(7)));
            }
        }
        let mut plte = vec![0u8; 256 * 3];
        for i in 0..256 {
            plte[i * 3] = i as u8;
            plte[i * 3 + 1] = (255 - i) as u8;
            plte[i * 3 + 2] = ((i * 3) & 0xFF) as u8;
        }

        let reference_zlib = |input: &[u8]| -> Vec<u8> {
            #[cfg(all(feature = "c-codecs", not(target_arch = "wasm32")))]
            {
                let mut c = Compressor::new(CompressionLvl::new(1).unwrap());
                let bound = c.zlib_compress_bound(input.len());
                let mut z = vec![0u8; bound];
                let n = c.zlib_compress(input, &mut z).unwrap();
                z.truncate(n);
                z
            }
            #[cfg(not(all(feature = "c-codecs", not(target_arch = "wasm32"))))]
            {
                use std::io::Write;
                let mut z = Vec::new();
                let mut enc = flate2::write::ZlibEncoder::new(&mut z, flate2::Compression::fast());
                enc.write_all(input).unwrap();
                enc.finish().unwrap();
                z
            }
        };

        let zlib = reference_zlib(&filtered);

        // 1. Gray8 filtered PNG
        let got_gray = encode_filtered_png(16, 16, 0, &filtered);
        let mut exp_gray = Vec::new();
        exp_gray.extend_from_slice(&PNG_SIG);
        let mut ihdr = [0u8; 13];
        ihdr[0..4].copy_from_slice(&16u32.to_be_bytes());
        ihdr[4..8].copy_from_slice(&16u32.to_be_bytes());
        ihdr[8] = 8;
        ihdr[9] = 0;
        write_chunk(&mut exp_gray, *b"IHDR", &ihdr);
        write_chunk(&mut exp_gray, *b"IDAT", &zlib);
        exp_gray.extend_from_slice(&PNG_IEND);
        assert_eq!(got_gray.as_ref(), exp_gray.as_slice());

        // 2. Indexed PNG with tRNS
        let got_idx = encode_indexed_png(16, 16, &plte, Some(&[0u8]), &filtered);
        let mut exp_idx = Vec::new();
        exp_idx.extend_from_slice(&PNG_SIG);
        ihdr[9] = 3;
        write_chunk(&mut exp_idx, *b"IHDR", &ihdr);
        write_chunk(&mut exp_idx, *b"PLTE", &plte);
        write_chunk(&mut exp_idx, *b"tRNS", &[0u8]);
        write_chunk(&mut exp_idx, *b"IDAT", &zlib);
        exp_idx.extend_from_slice(&PNG_IEND);
        assert_eq!(got_idx.as_ref(), exp_idx.as_slice());
    }
}
