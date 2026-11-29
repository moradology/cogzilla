use std::cell::RefCell;
use std::sync::OnceLock;

use bytes::{BufMut, Bytes, BytesMut};
#[cfg(all(feature = "c-codecs", not(target_arch = "wasm32")))]
use libdeflater::{CompressionLvl, Compressor};

const PNG_SIG: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];
const PNG_IEND: [u8; 12] = [0, 0, 0, 0, b'I', b'E', b'N', b'D', 0xAE, 0x42, 0x60, 0x82];

struct ThreadPngEncoder {
    #[cfg(all(feature = "c-codecs", not(target_arch = "wasm32")))]
    compressor: Compressor,
    zlib_buf: Vec<u8>,
}

impl ThreadPngEncoder {
    fn new() -> Self {
        Self {
            #[cfg(all(feature = "c-codecs", not(target_arch = "wasm32")))]
            compressor: Compressor::new(CompressionLvl::new(1).expect("valid level 1")),
            zlib_buf: Vec::with_capacity(512 * 512 * 4 + 1024),
        }
    }

    fn compress_zlib(&mut self, input: &[u8]) -> usize {
        #[cfg(all(feature = "c-codecs", not(target_arch = "wasm32")))]
        {
            let bound = self.compressor.zlib_compress_bound(input.len());
            if self.zlib_buf.len() < bound {
                self.zlib_buf.resize(bound, 0);
            }
            self.compressor
                .zlib_compress(input, &mut self.zlib_buf[..bound])
                .expect("libdeflate zlib compress")
        }
        #[cfg(not(all(feature = "c-codecs", not(target_arch = "wasm32"))))]
        {
            use std::io::Write;
            self.zlib_buf.clear();
            let mut enc = flate2::write::ZlibEncoder::new(
                &mut self.zlib_buf,
                flate2::Compression::fast(),
            );
            enc.write_all(input).expect("flate2 zlib write");
            enc.finish().expect("flate2 zlib finish");
            self.zlib_buf.len()
        }
    }
}

thread_local! {
    static PNG_ENC: RefCell<ThreadPngEncoder> = RefCell::new(ThreadPngEncoder::new());
}

#[inline(always)]
fn write_chunk(out: &mut BytesMut, chunk_type: [u8; 4], data: &[u8]) {
    out.put_u32(data.len() as u32);
    out.put_slice(&chunk_type);
    out.put_slice(data);
    let mut hasher = crc32fast::Hasher::new();
    hasher.update(&chunk_type);
    hasher.update(data);
    out.put_u32(hasher.finalize());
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
        return;
    }

    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            unsafe { filter_sub_avx2::<BPP, SHIFT>(src, out) };
            return;
        }
    }

    #[allow(unreachable_code)]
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
    PNG_ENC.with(|cell| {
        let mut guard = cell.borrow_mut();
        let enc = &mut *guard;
        let written = enc.compress_zlib(filtered);

        let mut out = BytesMut::with_capacity(8 + 25 + 12 + written + 12);
        out.put_slice(&PNG_SIG);

        let mut ihdr = [0u8; 13];
        ihdr[0..4].copy_from_slice(&width.to_be_bytes());
        ihdr[4..8].copy_from_slice(&height.to_be_bytes());
        ihdr[8] = bit_depth;
        ihdr[9] = color_type;
        ihdr[10] = 0;
        ihdr[11] = 0;
        ihdr[12] = 0;
        write_chunk(&mut out, *b"IHDR", &ihdr);
        write_chunk(&mut out, *b"IDAT", &enc.zlib_buf[..written]);
        out.put_slice(&PNG_IEND);
        if enc.zlib_buf.capacity() > 4 * 1024 * 1024 {
            enc.zlib_buf = Vec::with_capacity(512 * 1024);
        }
        out.freeze()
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
    PNG_ENC.with(|cell| {
        let mut guard = cell.borrow_mut();
        let enc = &mut *guard;
        let written = enc.compress_zlib(filtered);

        let extra = 12 + plte.len() + trns.map(|t| 12 + t.len()).unwrap_or(0);
        let mut out = BytesMut::with_capacity(8 + 25 + extra + 12 + written + 12);
        out.put_slice(&PNG_SIG);

        let mut ihdr = [0u8; 13];
        ihdr[0..4].copy_from_slice(&width.to_be_bytes());
        ihdr[4..8].copy_from_slice(&height.to_be_bytes());
        ihdr[8] = 8; // 8-bit palette index
        ihdr[9] = 3; // color_type = 3 (Indexed-color)
        ihdr[10] = 0;
        ihdr[11] = 0;
        ihdr[12] = 0;
        write_chunk(&mut out, *b"IHDR", &ihdr);
        write_chunk(&mut out, *b"PLTE", plte);
        if let Some(t) = trns {
            write_chunk(&mut out, *b"tRNS", t);
        }
        write_chunk(&mut out, *b"IDAT", &enc.zlib_buf[..written]);
        out.put_slice(&PNG_IEND);
        if enc.zlib_buf.capacity() > 4 * 1024 * 1024 {
            enc.zlib_buf = Vec::new();
        }
        out.freeze()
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
}
