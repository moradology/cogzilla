#![warn(missing_debug_implementations)]
#![warn(unreachable_pub)]
#![cfg_attr(not(test), warn(clippy::unwrap_used, clippy::expect_used))]

//! Tile/chunk decompression and general-purpose compression codecs (Deflate, Gzip, Zstd, Brotli,
//! LZW, PackBits, JPEG, PNG, WebP, LERC, JPEG-XL), TIFF predictor decoding, and protobuf varint
//! helpers.
//!
//! Use [`CompressionCodec`] for a unified compress/decompress API with consistent argument order
//! and [`CodecError`] reporting, [`decode_block`] for checked typed block decoding with
//! [`BlockDecodeOptions`], or [`decode_tile`] with a [`BlockLayout`] to decode compressed
//! raster tiles/strips without depending on a container parser.
//!
//! # Where to Find Common Operations
//!
//! | Operation | Where to find it |
//! |---|---|
//! | Unified general-purpose compress/decompress | [`CompressionCodec`], [`CodecError`] |
//! | Checked typed raster block decoding with nodata | [`decode_block`], [`BlockDecodeOptions`], [`DecodedBlock`], [`DecodedBlockBand`], [`BlockLayout`] |
//! | Low-level raster tile/strip and mask decoding | [`decode_tile`], [`decode_tile_rows`], [`decode_mask_tile`], [`MaskBlockLayout`] |
//! | Image and terrain tile decoding (PNG, JPEG, WebP) | [`decode_image`], [`decode_png_image`], [`decode_jpeg_image`], [`decode_webp_image`], [`decode_terrain_tile`] |
//! | Raw stream decompression and reusable scratch buffers | [`inflate_into`], [`zstd_into`], [`brotli_to_vec`], [`with_codec_scratch`], [`DeflateWrapper`] |
//! | TIFF predictors, float16 helpers, and varints | [`predictor`], [`f16_to_f32`], [`f32_to_f16_bits`], [`encode_varint_u64`], [`decode_varint_u64`] |
//!
//! # Examples
//!
//! Encode/decode varints and round-trip a zlib/deflate payload:
//!
//! ```
//! use cogzilla_codec::{decode_varint_u64, encode_varint_u64};
//!
//! let mut buf = Vec::new();
//! encode_varint_u64(300, &mut buf);
//! let mut pos = 0;
//! assert_eq!(decode_varint_u64(&buf, &mut pos), Ok(300));
//!
//! # #[cfg(feature = "deflate")]
//! # {
//! use cogzilla_codec::CompressionCodec;
//! let compressed = CompressionCodec::Deflate.compress(b"cogzilla-tile-payload", 6)?;
//! let restored = CompressionCodec::Deflate.decompress(&compressed, 64)?;
//! assert_eq!(restored, b"cogzilla-tile-payload");
//! # }
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! Decode a 2×2 `Uint16` raster block with a typed nodata sentinel via [`decode_block`]:
//!
//! ```
//! use cogzilla_codec::{
//!     BlockDecodeOptions, BlockLayout, ByteOrder, Compression, PlanarConfig, Predictor,
//!     decode_block,
//! };
//! use cogzilla_raster::{BandIndex, SampleType, SampleValue};
//!
//! let layout = BlockLayout {
//!     tile_width: 2,
//!     tile_height: 2,
//!     sample_type: SampleType::Uint16,
//!     samples_per_pixel: 1,
//!     planar_config: PlanarConfig::Chunky,
//!     compression: Compression::None,
//!     predictor: Predictor::None,
//!     byte_order: ByteOrder::Little,
//!     photometric: 1,
//!     extra_samples: Vec::new(),
//!     jpeg_tables: None,
//!     is_stripped: false,
//!     ycbcr: None,
//! };
//! let raw: Vec<u8> = [10u16, 0, 30, 40]
//!     .into_iter()
//!     .flat_map(u16::to_le_bytes)
//!     .collect();
//! let opts = BlockDecodeOptions::new(2).with_nodata(SampleValue::U16(0));
//!
//! let block = decode_block(&raw, &layout, &opts)?;
//! let band = block.band(BandIndex::new(1).unwrap()).expect("band 1");
//! assert_eq!(band.sample(0).map(|s| (s.value, s.valid)), Some((SampleValue::U16(10), true)));
//! assert_eq!(band.sample(1).map(|s| (s.value, s.valid)), Some((SampleValue::U16(0), false)));
//! # Ok::<(), cogzilla_codec::CodecError>(())
//! ```

mod block;
#[cfg(feature = "jxl")]
pub mod jxl;
#[cfg(all(feature = "jxl-encode", not(target_arch = "wasm32")))]
pub mod jxl_encode;
pub(crate) mod layout;
pub mod lzw;
pub mod png;
pub mod predictor;
pub mod unshuffle;
pub(crate) mod varint;

use std::cell::RefCell;

use cogzilla_raster::SampleType;
use thiserror::Error;
#[cfg(feature = "jpeg")]
use zune_jpeg::zune_core::bytestream::ZCursor;

pub use block::{BlockDecodeOptions, DecodedBlock, DecodedBlockBand, decode_block};
pub use cogzilla_raster::slab;
pub use cogzilla_raster::slab::{AlignedF32Slab, BandData, BlockStats, DecodedBand, DecodedTile};
pub use layout::{
    BlockLayout, ByteOrder, Compression, MaskBlockLayout, PlanarConfig, Predictor, YCbCrParams,
    sample_type_label,
};
pub use png::{decode_png_image, decode_png_rgba};
pub use predictor::{f16_to_f32, f32_to_f16_bits, quantize_f16_nodata};
pub use varint::{
    VarintError, decode_varint_u32, decode_varint_u64, encode_varint_u32, encode_varint_u64,
};

/// Unified general-purpose compression codec with consistent argument order and [`CodecError`]
/// error reporting across all supported algorithms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CompressionCodec {
    /// RFC 1950 zlib-wrapped deflate stream.
    Deflate,
    /// RFC 1952 gzip stream.
    Gzip,
    /// Zstandard frame. Compression requires both `zstd` and `c-codecs` on a native target.
    Zstd,
    /// RFC 7932 Brotli stream.
    Brotli,
}

/// Verified leading bytes only. A prefix does not certify the rest of the stream.
#[derive(Debug, PartialEq, Eq)]
pub struct DecodedPrefix {
    bytes: Vec<u8>,
    expected_total: usize,
}

impl DecodedPrefix {
    /// Exactly the bytes produced by the prefix decoder.
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
    /// Exclusive end of the verified range, measured from byte zero.
    pub fn decoded_end(&self) -> usize {
        self.bytes.len()
    }
    /// Expected length of the complete decoded stream.
    pub fn expected_total(&self) -> usize {
        self.expected_total
    }
    /// Take ownership of just the verified bytes.
    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }
}

impl CompressionCodec {
    /// Decode the complete stream, requiring exactly `expected` bytes across all frames.
    pub fn decode_exact(self, data: &[u8], expected: usize) -> Result<Vec<u8>, CodecError> {
        let bytes = match self {
            Self::Zstd => zstd_to_vec(data, expected)?,
            Self::Deflate => inflate_to_vec(data, expected, DeflateWrapper::Zlib)?,
            Self::Gzip => inflate_to_vec(data, expected, DeflateWrapper::Gzip)?,
            Self::Brotli => self.decompress(data, expected)?,
        };
        if bytes.len() != expected {
            return Err(CodecError::SizeMismatch {
                expected,
                got: bytes.len(),
            });
        }
        Ok(bytes)
    }

    /// Decode a proper prefix. Fall back to a full read on `None`, including for
    /// codecs without a prefix decoder and streams requiring checksum verification.
    pub fn decode_prefix(
        self,
        data: &[u8],
        end: usize,
        expected_total: usize,
    ) -> Result<Option<DecodedPrefix>, CodecError> {
        if self != Self::Zstd || end >= expected_total || !zstd_prefix_supported() {
            return Ok(None);
        }
        let mut bytes = vec![0; end];
        if zstd_prefix_into(data, &mut bytes, Some(expected_total))? != Some(end) {
            return Ok(None);
        }
        Ok(Some(DecodedPrefix {
            bytes,
            expected_total,
        }))
    }

    /// Compress `data` at the requested compression `level`.
    ///
    /// Out-of-range levels are clamped to each codec's valid range (`0..=12` for libdeflater /
    /// `0..=9` for pure-Rust deflate & gzip, `0..=11` for Brotli; Zstd accepts its native range).
    pub fn compress(&self, data: &[u8], level: i32) -> Result<Vec<u8>, CodecError> {
        match self {
            Self::Deflate => compress_deflate_level(data, level, false),
            Self::Gzip => compress_deflate_level(data, level, true),
            Self::Zstd => {
                let mut out = Vec::new();
                compress_zstd_into(data, level, &mut out)?;
                Ok(out)
            }
            Self::Brotli => compress_brotli_level(data, level.clamp(0, 11) as u32),
        }
    }

    /// Decompress `data`, rejecting any payload whose decompressed size exceeds `max_bytes`.
    pub fn decompress(&self, data: &[u8], max_bytes: usize) -> Result<Vec<u8>, CodecError> {
        match self {
            Self::Deflate => decompress_deflate_capped(data, max_bytes, DeflateWrapper::Zlib),
            Self::Gzip => decompress_deflate_capped(data, max_bytes, DeflateWrapper::Gzip),
            Self::Zstd => decompress_zstd_limited(data, max_bytes),
            Self::Brotli => brotli_to_vec(data, max_bytes),
        }
    }
}

#[cfg(all(feature = "deflate", feature = "c-codecs", not(target_arch = "wasm32")))]
fn compress_deflate_level(data: &[u8], level: i32, gzip: bool) -> Result<Vec<u8>, CodecError> {
    let lvl = libdeflater::CompressionLvl::new(level.clamp(0, 12)).unwrap_or_default();
    let mut comp = libdeflater::Compressor::new(lvl);
    let bound = if gzip {
        comp.gzip_compress_bound(data.len())
    } else {
        comp.zlib_compress_bound(data.len())
    };
    let mut out = vec![0u8; bound];
    let n = if gzip {
        comp.gzip_compress(data, &mut out)
            .map_err(|e| CodecError::Deflate(format!("gzip compress error: {e}")))?
    } else {
        comp.zlib_compress(data, &mut out)
            .map_err(|e| CodecError::Deflate(format!("zlib compress error: {e}")))?
    };
    out.truncate(n);
    Ok(out)
}

#[cfg(all(
    feature = "deflate",
    not(all(feature = "c-codecs", not(target_arch = "wasm32")))
))]
fn compress_deflate_level(data: &[u8], level: i32, gzip: bool) -> Result<Vec<u8>, CodecError> {
    use std::io::Write;
    let lvl = flate2::Compression::new(level.clamp(0, 9) as u32);
    if gzip {
        let mut enc = flate2::write::GzEncoder::new(Vec::new(), lvl);
        enc.write_all(data)
            .map_err(|e| CodecError::Deflate(format!("gzip compress error: {e}")))?;
        enc.finish()
            .map_err(|e| CodecError::Deflate(format!("gzip compress finish error: {e}")))
    } else {
        let mut enc = flate2::write::ZlibEncoder::new(Vec::new(), lvl);
        enc.write_all(data)
            .map_err(|e| CodecError::Deflate(format!("zlib compress error: {e}")))?;
        enc.finish()
            .map_err(|e| CodecError::Deflate(format!("zlib compress finish error: {e}")))
    }
}

#[cfg(not(feature = "deflate"))]
fn compress_deflate_level(_data: &[u8], _level: i32, _gzip: bool) -> Result<Vec<u8>, CodecError> {
    Err(CodecError::Unsupported(
        "deflate/gzip compression requires the `deflate` feature".into(),
    ))
}

#[cfg(all(feature = "deflate", feature = "c-codecs", not(target_arch = "wasm32")))]
fn decompress_deflate_capped(
    src: &[u8],
    max_bytes: usize,
    wrapper: DeflateWrapper,
) -> Result<Vec<u8>, CodecError> {
    if matches!(wrapper, DeflateWrapper::Gzip) {
        return decompress_gzip_capped(src, max_bytes);
    }
    validate_deflate_header(src, wrapper)?;
    let max_initial = src.len().saturating_mul(16).max(65_536);
    let hint = src.len().saturating_mul(4);
    let min_cap = 4096usize.min(max_bytes);
    let cap = hint
        .min(max_initial)
        .max(src.len().saturating_mul(2))
        .clamp(min_cap, max_bytes);
    CODEC_STATE.with(|cell| {
        cell.borrow_mut()
            .decompress_deflate_capped_vec(src, max_bytes, cap, wrapper, false)
    })
}

#[cfg(any(feature = "brotli", feature = "deflate"))]
fn read_to_vec_capped(
    reader: &mut dyn std::io::Read,
    init_cap: usize,
    max_bytes: usize,
    on_err: impl Fn(std::io::Error) -> CodecError,
    on_limit: impl FnOnce(usize) -> CodecError,
) -> Result<Vec<u8>, CodecError> {
    let mut out = Vec::with_capacity(init_cap.min(max_bytes));
    let mut buf = [0u8; 8192];
    loop {
        let n = reader.read(&mut buf).map_err(&on_err)?;
        if n == 0 {
            return Ok(out);
        }
        let next_len = out.len().saturating_add(n);
        if next_len > max_bytes {
            return Err(on_limit(next_len));
        }
        out.extend_from_slice(&buf[..n]);
    }
}

/// Decompress one or more concatenated RFC 1952 gzip members with a cumulative output cap.
#[cfg(feature = "deflate")]
fn decompress_gzip_capped(src: &[u8], max_bytes: usize) -> Result<Vec<u8>, CodecError> {
    validate_deflate_header(src, DeflateWrapper::Gzip)?;
    let on_err = |e| CodecError::Deflate(format!("flate2 gzip error: {e}"));
    let on_limit = |got| CodecError::SizeMismatch {
        expected: max_bytes,
        got,
    };
    read_to_vec_capped(
        &mut flate2::bufread::MultiGzDecoder::new(src),
        src.len(),
        max_bytes,
        on_err,
        on_limit,
    )
}

#[cfg(all(
    feature = "deflate",
    not(all(feature = "c-codecs", not(target_arch = "wasm32")))
))]
fn decompress_deflate_capped(
    src: &[u8],
    max_bytes: usize,
    wrapper: DeflateWrapper,
) -> Result<Vec<u8>, CodecError> {
    if matches!(wrapper, DeflateWrapper::Gzip) {
        return decompress_gzip_capped(src, max_bytes);
    }
    validate_deflate_header(src, wrapper)?;
    let on_err = |e| CodecError::Deflate(format!("flate2 {} error: {e}", wrapper.label()));
    let on_limit = |got| CodecError::SizeMismatch {
        expected: max_bytes,
        got,
    };
    match wrapper {
        DeflateWrapper::Gzip => unreachable!("handled above"),
        DeflateWrapper::Zlib => read_to_vec_capped(
            &mut flate2::read::ZlibDecoder::new(src),
            src.len(),
            max_bytes,
            on_err,
            on_limit,
        ),
        DeflateWrapper::Raw => read_to_vec_capped(
            &mut flate2::read::DeflateDecoder::new(src),
            src.len(),
            max_bytes,
            on_err,
            on_limit,
        ),
    }
}

#[cfg(not(feature = "deflate"))]
fn decompress_deflate_capped(
    _src: &[u8],
    _max_bytes: usize,
    _wrapper: DeflateWrapper,
) -> Result<Vec<u8>, CodecError> {
    Err(CodecError::Unsupported(
        "deflate/gzip decompression requires the `deflate` feature".into(),
    ))
}

/// Decode TIFF PackBits (compression code 32773) RLE stream into `dst`.
fn decode_packbits(src: &[u8], dst: &mut [u8]) -> Result<usize, CodecError> {
    let mut si = 0usize;
    let mut di = 0usize;
    while si < src.len() && di < dst.len() {
        let hdr = src[si] as i8;
        si += 1;
        if hdr >= 0 {
            let count = (hdr as usize) + 1;
            if si + count > src.len() {
                return Err(CodecError::Deflate("truncated PackBits literal run".into()));
            }
            let copy = count.min(dst.len() - di);
            dst[di..di + copy].copy_from_slice(&src[si..si + copy]);
            si += count;
            di += copy;
        } else if hdr != -128 {
            let count = (1i16 - hdr as i16) as usize;
            if si >= src.len() {
                return Err(CodecError::Deflate("truncated PackBits repeat run".into()));
            }
            let byte = src[si];
            si += 1;
            let copy = count.min(dst.len() - di);
            dst[di..di + copy].fill(byte);
            di += copy;
        }
    }
    Ok(di)
}

/// Compress a byte slice into a gzip stream (RFC 1952) at default level.
pub fn compress_gzip(input: &[u8]) -> Result<Vec<u8>, CodecError> {
    compress_deflate_level(input, 6, true)
}

/// Compress a byte slice into a zlib stream (RFC 1950) at default level.
pub fn compress_zlib(input: &[u8]) -> Result<Vec<u8>, CodecError> {
    let mut out = Vec::new();
    compress_zlib_into(input, &mut out)?;
    Ok(out)
}

/// Compress a byte slice into a Zstd frame at `level` (e.g. `3`).
pub fn compress_zstd(input: &[u8], level: i32) -> Result<Vec<u8>, CodecError> {
    let mut out = Vec::new();
    compress_zstd_into(input, level, &mut out)?;
    Ok(out)
}

/// Compress `src` into an RFC 1950 zlib stream inside `out`, reusing a thread-local
/// `libdeflater::Compressor`. `out` is overwritten (its capacity is reused).
#[cfg(all(feature = "deflate", feature = "c-codecs", not(target_arch = "wasm32")))]
pub fn compress_zlib_into(src: &[u8], out: &mut Vec<u8>) -> Result<(), CodecError> {
    let mut run = |comp: &mut libdeflater::Compressor| -> Result<(), CodecError> {
        let bound = comp.zlib_compress_bound(src.len());
        out.resize(bound, 0);
        let n = comp
            .zlib_compress(src, out)
            .map_err(|e| CodecError::Deflate(format!("zlib compress error: {e}")))?;
        out.truncate(n);
        Ok(())
    };
    CODEC_STATE.with(|cell| {
        if let Ok(mut st) = cell.try_borrow_mut() {
            let comp = st.deflate_enc.get_or_insert_with(|| {
                libdeflater::Compressor::new(libdeflater::CompressionLvl::default())
            });
            run(comp)
        } else {
            let mut local = libdeflater::Compressor::new(libdeflater::CompressionLvl::default());
            run(&mut local)
        }
    })
}

/// Compress `src` into an RFC 1950 zlib stream inside `out` using pure-Rust `flate2`.
/// `out` is overwritten (its capacity is reused).
#[cfg(all(
    feature = "deflate",
    not(all(feature = "c-codecs", not(target_arch = "wasm32")))
))]
pub fn compress_zlib_into(src: &[u8], out: &mut Vec<u8>) -> Result<(), CodecError> {
    use std::io::Write;
    out.clear();
    let mut enc = flate2::write::ZlibEncoder::new(out, flate2::Compression::default());
    enc.write_all(src)
        .map_err(|e| CodecError::Deflate(format!("zlib compress error: {e}")))?;
    enc.finish()
        .map_err(|e| CodecError::Deflate(format!("zlib compress finish error: {e}")))?;
    Ok(())
}

#[cfg(not(feature = "deflate"))]
pub fn compress_zlib_into(_src: &[u8], _out: &mut Vec<u8>) -> Result<(), CodecError> {
    Err(CodecError::Unsupported(
        "zlib compression requires the `deflate` feature".into(),
    ))
}

/// Compress `src` into a Zstd frame at `level` inside `out`, reusing a thread-local
/// `zstd_sys::ZSTD_CCtx`. `out` is overwritten (its capacity is reused).
#[cfg(all(feature = "zstd", feature = "c-codecs", not(target_arch = "wasm32")))]
pub fn compress_zstd_into(src: &[u8], level: i32, out: &mut Vec<u8>) -> Result<(), CodecError> {
    let mut run = |cctx: *mut zstd_sys::ZSTD_CCtx| -> Result<(), CodecError> {
        // SAFETY: `ZSTD_compressBound` is a pure size calculation.
        let bound = unsafe { zstd_sys::ZSTD_compressBound(src.len()) };
        out.resize(bound, 0);
        // SAFETY: `cctx` is non-null, `out` has `out.len()` writable bytes, and `src` has `src.len()` readable bytes.
        let rc = unsafe {
            zstd_sys::ZSTD_compressCCtx(
                cctx,
                out.as_mut_ptr().cast(),
                out.len(),
                src.as_ptr().cast(),
                src.len(),
                level,
            )
        };
        // SAFETY: `ZSTD_isError` inspects the return code only.
        if unsafe { zstd_sys::ZSTD_isError(rc) } != 0 {
            return Err(CodecError::Zstd(rc));
        }
        out.truncate(rc);
        Ok(())
    };
    CODEC_STATE.with(|cell| {
        if let Ok(mut st) = cell.try_borrow_mut() {
            if st.zstd_cctx.is_null() {
                // SAFETY: allocates a ZSTD_CCtx or returns null on OOM.
                let ctx = unsafe { zstd_sys::ZSTD_createCCtx() };
                if ctx.is_null() {
                    return Err(CodecError::ZstdHeader("failed to allocate ZSTD_CCtx"));
                }
                st.zstd_cctx = ctx;
            }
            run(st.zstd_cctx)
        } else {
            // SAFETY: re-entrant fallback allocates and frees a local ZSTD_CCtx.
            let ctx = unsafe { zstd_sys::ZSTD_createCCtx() };
            if ctx.is_null() {
                return Err(CodecError::ZstdHeader("failed to allocate ZSTD_CCtx"));
            }
            let res = run(ctx);
            // SAFETY: `ctx` was allocated by `ZSTD_createCCtx` above, checked non-null, and is not used after freeing.
            unsafe {
                zstd_sys::ZSTD_freeCCtx(ctx);
            }
            res
        }
    })
}

/// Zstd compression is unavailable without the `zstd` and `c-codecs` features (or on `wasm32`,
/// where `ruzstd` is decoder-only).
#[cfg(not(all(feature = "zstd", feature = "c-codecs", not(target_arch = "wasm32"))))]
pub fn compress_zstd_into(_src: &[u8], _level: i32, _out: &mut Vec<u8>) -> Result<(), CodecError> {
    Err(CodecError::Unsupported(
        "zstd compression requires the `zstd` and `c-codecs` features (unavailable on wasm32)"
            .into(),
    ))
}

#[cfg(feature = "brotli")]
fn compress_brotli_level(input: &[u8], quality: u32) -> Result<Vec<u8>, CodecError> {
    use std::io::Write;
    let mut out = Vec::with_capacity(input.len() / 2);
    {
        let mut writer = brotli::CompressorWriter::new(&mut out, 4096, quality, 22);
        writer
            .write_all(input)
            .map_err(|e| CodecError::Brotli(format!("brotli compress error: {e}")))?;
    }
    Ok(out)
}

#[cfg(not(feature = "brotli"))]
fn compress_brotli_level(_input: &[u8], _quality: u32) -> Result<Vec<u8>, CodecError> {
    Err(CodecError::Unsupported(
        "brotli compression requires the `brotli` feature".into(),
    ))
}

/// Compress a byte slice into a Brotli stream (RFC 7932) at fast HTTP quality (level 4, lgwin 22).
pub fn compress_brotli(input: &[u8]) -> Result<Vec<u8>, CodecError> {
    compress_brotli_level(input, 4)
}

/// Decompress a Brotli-encoded buffer with an upper bound on decompressed size.
#[cfg(feature = "brotli")]
pub fn decompress_brotli_limited(
    input: &[u8],
    max_out_bytes: usize,
) -> Result<Vec<u8>, CodecError> {
    let mut reader = brotli::Decompressor::new(input, 4096);
    read_to_vec_capped(
        &mut reader,
        input.len(),
        max_out_bytes,
        |e| CodecError::Brotli(format!("brotli decompress error: {e}")),
        |_| CodecError::OutputLimitExceeded {
            limit: max_out_bytes,
        },
    )
}

#[cfg(not(feature = "brotli"))]
pub fn decompress_brotli_limited(
    _input: &[u8],
    _max_out_bytes: usize,
) -> Result<Vec<u8>, CodecError> {
    Err(CodecError::Unsupported(
        "brotli decompression requires the `brotli` feature".into(),
    ))
}

/// Decompress a gzip-encoded buffer with an upper bound on decompressed size
/// to guard against decompression bombs.
pub fn decompress_gzip_limited(input: &[u8], max_out_bytes: usize) -> Result<Vec<u8>, CodecError> {
    #[cfg(not(feature = "deflate"))]
    {
        let _ = (input, max_out_bytes);
        Err(CodecError::Unsupported(
            "gzip decompression requires the `deflate` feature".into(),
        ))
    }
    #[cfg(feature = "deflate")]
    {
        decompress_deflate_capped(input, max_out_bytes, DeflateWrapper::Gzip).map_err(|e| match e {
            CodecError::SizeMismatch { .. } => CodecError::OutputLimitExceeded {
                limit: max_out_bytes,
            },
            other => other,
        })
    }
}

pub use cogzilla_rt::ErrorKind;

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum CodecError {
    #[error("deflate codec failed: {0}")]
    Deflate(String),
    #[error("brotli codec failed: {0}")]
    Brotli(String),
    #[error("zstd decompression failed: code {0}")]
    Zstd(usize),
    #[error("zstd decompression failed: {0}")]
    ZstdHeader(&'static str),
    #[error("LZW decompression failed: {0}")]
    Lzw(&'static str),
    #[error("JPEG decompression failed: {0}")]
    Jpeg(String),
    #[error("PNG decompression failed: {0}")]
    Png(String),
    #[error("WebP decompression failed")]
    Webp,
    #[error("LERC decompression failed: {0}")]
    Lerc(String),
    #[error("JPEG-XL decompression failed: {0}")]
    Jxl(String),
    #[error("unsupported codec feature: {0}")]
    Unsupported(String),
    #[error("uncompressed tile size mismatch: expected {expected} bytes, got {got}")]
    SizeMismatch { expected: usize, got: usize },
    #[error("decompressed output exceeds {limit} B limit")]
    OutputLimitExceeded { limit: usize },
}

impl CodecError {
    /// Classify this error into a high-level [`ErrorKind`] cause.
    pub fn kind(&self) -> ErrorKind {
        match self {
            Self::Unsupported(_) => ErrorKind::Unsupported,
            Self::OutputLimitExceeded { .. } => ErrorKind::LimitExceeded,
            Self::Deflate(_)
            | Self::Brotli(_)
            | Self::Zstd(_)
            | Self::ZstdHeader(_)
            | Self::Lzw(_)
            | Self::Jpeg(_)
            | Self::Png(_)
            | Self::Webp
            | Self::Lerc(_)
            | Self::Jxl(_)
            | Self::SizeMismatch { .. } => ErrorKind::Corrupt,
        }
    }
}

struct ThreadCodecState {
    #[cfg(all(feature = "deflate", feature = "c-codecs", not(target_arch = "wasm32")))]
    deflate: libdeflater::Decompressor,
    #[cfg(all(feature = "deflate", feature = "c-codecs", not(target_arch = "wasm32")))]
    deflate_enc: Option<libdeflater::Compressor>,
    #[cfg(all(feature = "zstd", feature = "c-codecs", not(target_arch = "wasm32")))]
    zstd_dctx: *mut zstd_sys::ZSTD_DCtx,
    #[cfg(all(feature = "zstd", feature = "c-codecs", not(target_arch = "wasm32")))]
    zstd_cctx: *mut zstd_sys::ZSTD_CCtx,
    lzw: lzw::LzwDecoder,
    scratch: Vec<u8>,
    #[cfg(feature = "jpeg")]
    jpeg_merge: Vec<u8>,
}

impl ThreadCodecState {
    fn new() -> Self {
        #[cfg(all(feature = "zstd", feature = "c-codecs", not(target_arch = "wasm32")))]
        let zstd_dctx = {
            // SAFETY: Allocates a fresh `ZSTD_DCtx` (returns null on OOM, checked immediately below).
            let ctx = unsafe { zstd_sys::ZSTD_createDCtx() };
            assert!(!ctx.is_null(), "failed to allocate ZSTD_DCtx");
            ctx
        };
        Self {
            #[cfg(all(feature = "deflate", feature = "c-codecs", not(target_arch = "wasm32")))]
            deflate: libdeflater::Decompressor::new(),
            #[cfg(all(feature = "deflate", feature = "c-codecs", not(target_arch = "wasm32")))]
            deflate_enc: None,
            #[cfg(all(feature = "zstd", feature = "c-codecs", not(target_arch = "wasm32")))]
            zstd_dctx,
            #[cfg(all(feature = "zstd", feature = "c-codecs", not(target_arch = "wasm32")))]
            zstd_cctx: std::ptr::null_mut(),
            lzw: lzw::LzwDecoder::new(),
            scratch: Vec::new(),
            #[cfg(feature = "jpeg")]
            jpeg_merge: Vec::new(),
        }
    }

    /// Decompress a byte-stream TIFF compression (`None`, `PackBits`, `Deflate`, `Zstd`, `Lzw`)
    /// directly into `dst`, validating that at least `dst.len()` bytes were produced.
    fn decompress_block_into(
        &mut self,
        compression: Compression,
        compressed: &[u8],
        dst: &mut [u8],
        partial_rows: bool,
    ) -> Result<(), CodecError> {
        let written = match compression {
            Compression::None => {
                if compressed.len() < dst.len() {
                    return Err(CodecError::SizeMismatch {
                        expected: dst.len(),
                        got: compressed.len(),
                    });
                }
                dst.copy_from_slice(&compressed[..dst.len()]);
                dst.len()
            }
            Compression::PackBits => decode_packbits(compressed, dst)?,
            Compression::Deflate => {
                // TIFF Adobe Deflate (code 8 / 32946) uses zlib framing; fall back to raw deflate.
                #[cfg(all(feature = "deflate", feature = "c-codecs", not(target_arch = "wasm32")))]
                {
                    match self.deflate.zlib_decompress(compressed, dst) {
                        Ok(n) => n,
                        Err(e1) => self
                            .deflate
                            .deflate_decompress(compressed, dst)
                            .map_err(|_| CodecError::Deflate(e1.to_string()))?,
                    }
                }
                #[cfg(not(all(
                    feature = "deflate",
                    feature = "c-codecs",
                    not(target_arch = "wasm32")
                )))]
                {
                    inflate_into(compressed, dst, DeflateWrapper::Zlib)
                        .or_else(|_| inflate_into(compressed, dst, DeflateWrapper::Raw))?
                }
            }
            Compression::Zstd => {
                #[cfg(all(feature = "zstd", feature = "c-codecs", not(target_arch = "wasm32")))]
                {
                    // SAFETY: `self.zstd_dctx` is non-null, `dst` has `dst.len()` writable bytes,
                    // and `compressed` has `compressed.len()` readable bytes.
                    let code = unsafe {
                        zstd_sys::ZSTD_decompressDCtx(
                            self.zstd_dctx,
                            dst.as_mut_ptr().cast(),
                            dst.len(),
                            compressed.as_ptr().cast(),
                            compressed.len(),
                        )
                    };
                    // SAFETY: `ZSTD_isError` inspects the return code only.
                    if unsafe { zstd_sys::ZSTD_isError(code) } != 0 {
                        return Err(CodecError::Zstd(code));
                    }
                    code
                }
                #[cfg(not(all(
                    feature = "zstd",
                    feature = "c-codecs",
                    not(target_arch = "wasm32")
                )))]
                {
                    zstd_into(compressed, dst)?
                }
            }
            Compression::Lzw => self.lzw.decode_into(compressed, dst, partial_rows)?,
            _ => {
                return Err(CodecError::Deflate(
                    "unsupported compression in internal mask IFD".into(),
                ));
            }
        };
        if written < dst.len() {
            return Err(CodecError::SizeMismatch {
                expected: dst.len(),
                got: written,
            });
        }
        Ok(())
    }

    fn decompress_block_into_scratch(
        &mut self,
        compression: Compression,
        compressed: &[u8],
        expected: usize,
        partial_rows: bool,
    ) -> Result<(), CodecError> {
        if self.scratch.len() < expected {
            self.scratch.resize(expected, 0);
        }
        let mut buf = std::mem::take(&mut self.scratch);
        let res =
            self.decompress_block_into(compression, compressed, &mut buf[..expected], partial_rows);
        self.scratch = buf;
        res
    }

    #[cfg(all(feature = "deflate", feature = "c-codecs", not(target_arch = "wasm32")))]
    fn decompress_deflate_capped_vec(
        &mut self,
        src: &[u8],
        max_bytes: usize,
        initial_cap: usize,
        wrapper: DeflateWrapper,
        fallback_raw: bool,
    ) -> Result<Vec<u8>, CodecError> {
        let mut cap = initial_cap.clamp(1.min(max_bytes), max_bytes);
        loop {
            let mut out = vec![0u8; cap];
            let res = match wrapper {
                DeflateWrapper::Gzip => self.deflate.gzip_decompress(src, &mut out),
                DeflateWrapper::Zlib => self.deflate.zlib_decompress(src, &mut out),
                DeflateWrapper::Raw => self.deflate.deflate_decompress(src, &mut out),
            };
            let res = match res {
                Err(e1)
                    if fallback_raw
                        && !matches!(e1, libdeflater::DecompressionError::InsufficientSpace) =>
                {
                    match self.deflate.deflate_decompress(src, &mut out) {
                        Ok(n) => Ok(n),
                        Err(e2 @ libdeflater::DecompressionError::InsufficientSpace) => Err(e2),
                        Err(_) => Err(e1),
                    }
                }
                other => other,
            };
            match res {
                Ok(n) => {
                    out.truncate(n);
                    return Ok(out);
                }
                Err(libdeflater::DecompressionError::InsufficientSpace) => {
                    if cap >= max_bytes {
                        return Err(CodecError::SizeMismatch {
                            expected: max_bytes,
                            got: max_bytes.saturating_add(1),
                        });
                    }
                    cap = cap.saturating_mul(2).max(1).min(max_bytes);
                }
                Err(e) => {
                    return Err(CodecError::Deflate(format!(
                        "libdeflater {} error: {e}",
                        wrapper.label()
                    )));
                }
            }
        }
    }

    #[cfg(all(feature = "zstd", feature = "c-codecs", not(target_arch = "wasm32")))]
    fn decompress_zstd_capped_vec(
        &mut self,
        src: &[u8],
        max_out_bytes: usize,
        initial_cap: usize,
    ) -> Result<Vec<u8>, CodecError> {
        let mut cap = initial_cap.clamp(1.min(max_out_bytes), max_out_bytes);
        loop {
            let mut dst = vec![0u8; cap];
            // SAFETY: `self.zstd_dctx` is valid, `dst` has `cap` writable bytes, `src` is valid.
            let rc = unsafe {
                zstd_sys::ZSTD_decompressDCtx(
                    self.zstd_dctx,
                    dst.as_mut_ptr().cast(),
                    dst.len(),
                    src.as_ptr().cast(),
                    src.len(),
                )
            };
            // SAFETY: `ZSTD_isError` inspects return code only.
            if unsafe { zstd_sys::ZSTD_isError(rc) } == 0 {
                dst.truncate(rc);
                return Ok(dst);
            }
            // SAFETY: `ZSTD_getErrorCode` inspects return code only.
            let err_code = unsafe { zstd_sys::ZSTD_getErrorCode(rc) };
            if err_code == zstd_sys::ZSTD_ErrorCode::ZSTD_error_dstSize_tooSmall {
                if cap < max_out_bytes {
                    cap = cap.saturating_mul(2).min(max_out_bytes);
                    continue;
                }
                return Err(CodecError::SizeMismatch {
                    expected: max_out_bytes,
                    got: max_out_bytes.saturating_add(1),
                });
            }
            return Err(CodecError::Zstd(rc));
        }
    }
    #[cfg(all(feature = "zstd", feature = "c-codecs", not(target_arch = "wasm32")))]
    fn decompress_zstd_limited_vec(
        &mut self,
        src: &[u8],
        max_out_bytes: usize,
    ) -> Result<Vec<u8>, CodecError> {
        let limit_exceeded = CodecError::OutputLimitExceeded {
            limit: max_out_bytes,
        };
        // A declared content size above the cap is a limit violation, not a corrupt frame.
        match validate_zstd_header(src, max_out_bytes) {
            Err(CodecError::SizeMismatch { .. }) => return Err(limit_exceeded),
            other => other?,
        }
        // SAFETY: `validate_zstd_header` checked `src.len() >= 4` and a valid non-error header.
        let content_size =
            unsafe { zstd_sys::ZSTD_getFrameContentSize(src.as_ptr().cast(), src.len()) };
        let initial_cap = if content_size != zstd_sys::ZSTD_CONTENTSIZE_UNKNOWN as u64 {
            let sz = usize::try_from(content_size)
                .unwrap_or(max_out_bytes)
                .min(max_out_bytes);
            let ratio_cap = src
                .len()
                .saturating_mul(16)
                .clamp(4096usize.min(max_out_bytes), max_out_bytes);
            sz.min(ratio_cap).max(1)
        } else {
            src.len()
                .saturating_mul(8)
                .clamp(4096usize.min(max_out_bytes), max_out_bytes)
        };
        // `decompress_zstd_capped_vec` reports `SizeMismatch` only when zstd still returns
        // `dstSize_tooSmall` with the buffer already grown to `max_out_bytes`.
        self.decompress_zstd_capped_vec(src, max_out_bytes, initial_cap)
            .map_err(|e| match e {
                CodecError::SizeMismatch { .. } => limit_exceeded,
                other => other,
            })
    }

    #[cfg(all(
        feature = "lerc",
        not(all(feature = "zstd", feature = "c-codecs", not(target_arch = "wasm32")))
    ))]
    fn decompress_zstd_limited_vec(
        &mut self,
        src: &[u8],
        max_out_bytes: usize,
    ) -> Result<Vec<u8>, CodecError> {
        decompress_zstd_limited(src, max_out_bytes)
    }
}

struct ScratchShrinkGuard<'a>(&'a mut ThreadCodecState);

impl Drop for ScratchShrinkGuard<'_> {
    fn drop(&mut self) {
        if self.0.scratch.capacity() > 4 * 1024 * 1024 {
            #[cfg(target_arch = "wasm32")]
            {
                self.0.scratch = Vec::new();
            }
            #[cfg(not(target_arch = "wasm32"))]
            {
                self.0.scratch = Vec::with_capacity(512 * 512 * 4);
            }
        }
        #[cfg(feature = "jpeg")]
        if self.0.jpeg_merge.capacity() > 1024 * 1024 {
            self.0.jpeg_merge = Vec::new();
        }
    }
}

#[cfg(all(feature = "zstd", feature = "c-codecs", not(target_arch = "wasm32")))]
impl Drop for ThreadCodecState {
    fn drop(&mut self) {
        if !self.zstd_dctx.is_null() {
            // SAFETY: `self.zstd_dctx` was allocated by `ZSTD_createDCtx`, is non-null, and is freed once on drop.
            unsafe {
                zstd_sys::ZSTD_freeDCtx(self.zstd_dctx);
            }
        }
        if !self.zstd_cctx.is_null() {
            // SAFETY: `self.zstd_cctx` was allocated by `ZSTD_createCCtx`, is non-null, and is freed once on drop.
            unsafe {
                zstd_sys::ZSTD_freeCCtx(self.zstd_cctx);
            }
        }
    }
}

thread_local! {
    static CODEC_STATE: RefCell<ThreadCodecState> = RefCell::new(ThreadCodecState::new());
    static EXTERNAL_SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// Framing wrapper for deflate decompression via [`inflate_into`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeflateWrapper {
    /// RFC 1952 gzip stream.
    Gzip,
    /// RFC 1950 zlib stream.
    Zlib,
    /// RFC 1951 raw deflate stream.
    Raw,
}

#[cfg(feature = "deflate")]
impl DeflateWrapper {
    const fn label(self) -> &'static str {
        match self {
            Self::Gzip => "gzip",
            Self::Zlib => "zlib",
            Self::Raw => "raw deflate",
        }
    }
}

/// Reusable thread-local byte buffer exposed by [`with_codec_scratch`].
#[derive(Debug)]
pub struct CodecScratch<'a> {
    buf: &'a mut Vec<u8>,
}

impl CodecScratch<'_> {
    /// Resize the scratch buffer to `len` zero-initialized bytes and return it as a mutable slice.
    pub fn resize_zeroed(&mut self, len: usize) -> &mut [u8] {
        self.buf.clear();
        self.buf.resize(len, 0);
        self.buf.as_mut_slice()
    }

    /// Access the underlying reusable `Vec<u8>`.
    pub fn as_vec_mut(&mut self) -> &mut Vec<u8> {
        self.buf
    }
}

/// Borrow a thread-local reusable byte scratch buffer without per-chunk heap allocation.
///
/// Safe to combine with [`inflate_into`] and [`zstd_into`] inside `f` (uses a separate
/// thread-local cell from the codec context state). Clears the buffer on entry and exit,
/// shrinks oversized (>4 MiB) buffers back to 1 MiB on drop, and falls back to a local
/// `Vec` if called re-entrantly.
pub fn with_codec_scratch<R>(f: impl FnOnce(&mut CodecScratch<'_>) -> R) -> R {
    struct ExternalScratchGuard<'a>(&'a mut Vec<u8>);
    impl Drop for ExternalScratchGuard<'_> {
        fn drop(&mut self) {
            self.0.clear();
            if self.0.capacity() > 4 * 1024 * 1024 {
                *self.0 = Vec::with_capacity(512 * 512 * 4);
            }
        }
    }
    EXTERNAL_SCRATCH.with(|cell| {
        if let Ok(mut buf) = cell.try_borrow_mut() {
            buf.clear();
            let guard = ExternalScratchGuard(&mut buf);
            let mut scratch = CodecScratch { buf: guard.0 };
            f(&mut scratch)
        } else {
            let mut local = Vec::new();
            let mut scratch = CodecScratch { buf: &mut local };
            f(&mut scratch)
        }
    })
}

/// Validate minimal framing headers for gzip/zlib before allocating output buffers.
pub fn validate_deflate_header(src: &[u8], wrapper: DeflateWrapper) -> Result<(), CodecError> {
    match wrapper {
        DeflateWrapper::Gzip => {
            if src.len() < 18 || src[0] != 0x1f || src[1] != 0x8b {
                return Err(CodecError::Deflate(
                    "invalid or truncated gzip header".into(),
                ));
            }
        }
        DeflateWrapper::Zlib => {
            if src.len() < 6 {
                return Err(CodecError::Deflate("truncated zlib stream".into()));
            }
        }
        DeflateWrapper::Raw => {}
    }
    Ok(())
}

/// Validate Zstd frame header and declared content size against `max_out` before allocating.
#[cfg(all(feature = "zstd", feature = "c-codecs", not(target_arch = "wasm32")))]
pub fn validate_zstd_header(src: &[u8], max_out: usize) -> Result<(), CodecError> {
    if src.len() < 4 {
        return Err(CodecError::ZstdHeader("truncated zstd frame"));
    }
    // SAFETY: `src.as_ptr()` is valid for `src.len()` readable bytes.
    let content_size =
        unsafe { zstd_sys::ZSTD_getFrameContentSize(src.as_ptr().cast(), src.len()) };
    if content_size == zstd_sys::ZSTD_CONTENTSIZE_ERROR as u64 {
        return Err(CodecError::ZstdHeader("corrupt zstd frame header"));
    }
    if content_size != zstd_sys::ZSTD_CONTENTSIZE_UNKNOWN as u64 && content_size > max_out as u64 {
        return Err(CodecError::SizeMismatch {
            expected: max_out,
            got: usize::try_from(content_size).unwrap_or(usize::MAX),
        });
    }
    Ok(())
}

#[cfg(not(all(feature = "zstd", feature = "c-codecs", not(target_arch = "wasm32"))))]
pub fn validate_zstd_header(src: &[u8], max_out: usize) -> Result<(), CodecError> {
    validate_pure_zstd_header(src, max_out)
}

#[cfg(any(
    test,
    not(all(feature = "zstd", feature = "c-codecs", not(target_arch = "wasm32")))
))]
fn validate_pure_zstd_header(src: &[u8], max_out: usize) -> Result<(), CodecError> {
    if src.len() < 4 {
        return Err(CodecError::ZstdHeader("truncated zstd frame"));
    }
    // Zstd magic number: 0xFD2FB528 (little-endian) or skippable frame 0x184D2A50..=0x184D2A5F
    let magic = u32::from_le_bytes([src[0], src[1], src[2], src[3]]);
    if (magic & 0xFFFF_FFF0) == 0x184D_2A50 {
        return Ok(());
    }
    if magic != 0xFD2F_B528 {
        return Err(CodecError::ZstdHeader("corrupt zstd frame header"));
    }
    // Parse RFC 8878 §3.1.1.1 Frame_Header_Descriptor to check declared Frame_Content_Size
    // before initializing ruzstd (whose default 128 MiB window cap would otherwise report
    // single-segment oversized frames as ZstdHeader instead of SizeMismatch/OutputLimitExceeded).
    let Some(&fhd) = src.get(4) else {
        return Err(CodecError::ZstdHeader("truncated zstd frame"));
    };
    // RFC 8878 §3.1.1.1.1: Reserved_Bit (bit 3) MUST be zero.
    if (fhd & 0x08) != 0 {
        return Err(CodecError::ZstdHeader("corrupt zstd frame header"));
    }
    let fcs_flag = fhd >> 6;
    let single_segment = (fhd & 0x20) != 0;
    let dict_id_flag = fhd & 0x03;
    let window_len = usize::from(!single_segment);
    let dict_id_len = match dict_id_flag {
        0 => 0,
        1 => 1,
        2 => 2,
        _ => 4,
    };
    let fcs_len = match (fcs_flag, single_segment) {
        (0, false) => 0,
        (0, true) => 1,
        (1, _) => 2,
        (2, _) => 4,
        _ => 8,
    };
    let fcs_off = 5 + window_len + dict_id_len;
    if src.len() < fcs_off + fcs_len {
        return Err(CodecError::ZstdHeader("truncated zstd frame"));
    }
    if fcs_len > 0 {
        let fcs = &src[fcs_off..fcs_off + fcs_len];
        let content_size = match fcs_len {
            1 => u64::from(fcs[0]),
            2 => u64::from(u16::from_le_bytes([fcs[0], fcs[1]])) + 256,
            4 => u64::from(u32::from_le_bytes([fcs[0], fcs[1], fcs[2], fcs[3]])),
            _ => u64::from_le_bytes([
                fcs[0], fcs[1], fcs[2], fcs[3], fcs[4], fcs[5], fcs[6], fcs[7],
            ]),
        };
        if content_size > max_out as u64 {
            return Err(CodecError::SizeMismatch {
                expected: max_out,
                got: usize::try_from(content_size).unwrap_or(usize::MAX),
            });
        }
    }
    Ok(())
}

#[cfg(feature = "deflate")]
fn inflate_gzip_into(src: &[u8], dst: &mut [u8]) -> Result<usize, CodecError> {
    use std::io::Read;
    validate_deflate_header(src, DeflateWrapper::Gzip)?;
    let mut r = flate2::bufread::MultiGzDecoder::new(src);
    let mut total = 0usize;
    while total < dst.len() {
        let n = r
            .read(&mut dst[total..])
            .map_err(|e| CodecError::Deflate(format!("flate2 gzip error: {e}")))?;
        if n == 0 {
            return Ok(total);
        }
        total += n;
    }
    let mut extra = [0u8; 1];
    if r.read(&mut extra)
        .map_err(|e| CodecError::Deflate(format!("flate2 gzip error: {e}")))?
        > 0
    {
        return Err(CodecError::SizeMismatch {
            expected: dst.len(),
            got: dst.len().saturating_add(1),
        });
    }
    Ok(total)
}

/// Decompress a gzip, zlib, or raw-deflate payload directly into `dst`.
///
/// Enforces the caller's exact `dst.len()` bound without growing or over-allocating.
#[cfg(all(feature = "deflate", feature = "c-codecs", not(target_arch = "wasm32")))]
pub fn inflate_into(
    src: &[u8],
    dst: &mut [u8],
    wrapper: DeflateWrapper,
) -> Result<usize, CodecError> {
    if matches!(wrapper, DeflateWrapper::Gzip) {
        return inflate_gzip_into(src, dst);
    }
    validate_deflate_header(src, wrapper)?;
    CODEC_STATE.with(|cell| {
        let mut state = cell.borrow_mut();
        let res = match wrapper {
            DeflateWrapper::Gzip => unreachable!("handled above"),
            DeflateWrapper::Zlib => state.deflate.zlib_decompress(src, dst),
            DeflateWrapper::Raw => state.deflate.deflate_decompress(src, dst),
        };
        res.map_err(|e| CodecError::Deflate(format!("libdeflater {} error: {e}", wrapper.label())))
    })
}

#[cfg(all(
    feature = "deflate",
    not(all(feature = "c-codecs", not(target_arch = "wasm32")))
))]
pub fn inflate_into(
    src: &[u8],
    dst: &mut [u8],
    wrapper: DeflateWrapper,
) -> Result<usize, CodecError> {
    if matches!(wrapper, DeflateWrapper::Gzip) {
        return inflate_gzip_into(src, dst);
    }
    validate_deflate_header(src, wrapper)?;
    match wrapper {
        DeflateWrapper::Gzip => unreachable!("handled above"),
        DeflateWrapper::Zlib | DeflateWrapper::Raw => {
            let zlib_header = matches!(wrapper, DeflateWrapper::Zlib);
            let mut dec = flate2::Decompress::new(zlib_header);
            let status = dec
                .decompress(src, dst, flate2::FlushDecompress::Finish)
                .map_err(|e| {
                    CodecError::Deflate(format!("flate2 {} error: {e}", wrapper.label()))
                })?;
            let out_len = dec.total_out() as usize;
            if matches!(status, flate2::Status::StreamEnd) {
                Ok(out_len)
            } else {
                Err(CodecError::Deflate(format!(
                    "flate2 {} incomplete stream or output buffer too small",
                    wrapper.label()
                )))
            }
        }
    }
}

#[cfg(not(feature = "deflate"))]
pub fn inflate_into(
    _src: &[u8],
    _dst: &mut [u8],
    _wrapper: DeflateWrapper,
) -> Result<usize, CodecError> {
    Err(CodecError::Unsupported(
        "deflate decompression requires the `deflate` feature".into(),
    ))
}

/// Validate header, allocate at most `expected` bytes, and decompress gzip/zlib/raw-deflate
/// into an owned `Vec<u8>` without an intermediate scratch copy.
pub fn inflate_to_vec(
    src: &[u8],
    expected: usize,
    wrapper: DeflateWrapper,
) -> Result<Vec<u8>, CodecError> {
    validate_deflate_header(src, wrapper)?;
    let mut dst = vec![0u8; expected];
    let n = inflate_into(src, &mut dst, wrapper)?;
    dst.truncate(n);
    Ok(dst)
}

/// Decompress a Zstd frame directly into `dst`.
#[cfg(all(feature = "zstd", feature = "c-codecs", not(target_arch = "wasm32")))]
pub fn zstd_into(src: &[u8], dst: &mut [u8]) -> Result<usize, CodecError> {
    validate_zstd_header(src, dst.len())?;
    CODEC_STATE.with(|cell| {
        let state = cell.borrow_mut();
        // SAFETY: `state.zstd_dctx` is a valid thread-local `ZSTD_DCtx`, `dst` is writable
        // for `dst.len()` bytes, and `src` is readable for `src.len()` bytes.
        let rc = unsafe {
            zstd_sys::ZSTD_decompressDCtx(
                state.zstd_dctx,
                dst.as_mut_ptr().cast(),
                dst.len(),
                src.as_ptr().cast(),
                src.len(),
            )
        };
        // SAFETY: `ZSTD_isError` inspects the return code only.
        if unsafe { zstd_sys::ZSTD_isError(rc) } != 0 {
            return Err(CodecError::Zstd(rc));
        }
        Ok(rc)
    })
}

#[cfg(all(
    feature = "zstd",
    not(all(feature = "c-codecs", not(target_arch = "wasm32")))
))]
pub fn zstd_into(src: &[u8], dst: &mut [u8]) -> Result<usize, CodecError> {
    decode_zstd_frames(src, dst.len(), |offset, bytes| {
        dst[offset..offset + bytes.len()].copy_from_slice(bytes);
    })
}

// StreamingDecoder stops after one frame and exposes (but does not compare) its
// checksum. Drain each frame before comparing, including when the budget is exhausted.
#[cfg(all(
    feature = "zstd",
    any(test, not(all(feature = "c-codecs", not(target_arch = "wasm32"))))
))]
fn decode_zstd_frames(
    mut src: &[u8],
    limit: usize,
    mut emit: impl FnMut(usize, &[u8]),
) -> Result<usize, CodecError> {
    use std::io::Read;
    let mut total = 0;
    let mut buf = [0; 8192];
    loop {
        validate_pure_zstd_header(src, limit - total).map_err(|err| match err {
            CodecError::SizeMismatch { got, .. } => CodecError::SizeMismatch {
                expected: limit,
                got: total.saturating_add(got),
            },
            other => other,
        })?;
        // Skippable frames have an independent little-endian payload length.
        if let [0x50..=0x5f, 0x2a, 0x4d, 0x18, rest @ ..] = src {
            let Some((len, payload)) = rest.split_first_chunk::<4>() else {
                return Err(CodecError::ZstdHeader("truncated skippable frame"));
            };
            let n = usize::try_from(u32::from_le_bytes(*len)).map_err(|_| CodecError::Zstd(1))?;
            src = payload
                .get(n..)
                .ok_or(CodecError::ZstdHeader("truncated skippable frame"))?;
        } else {
            let start = total;
            let has_size = src[4] & 0xe0 != 0;
            let mut dec = ruzstd::decoding::StreamingDecoder::new(src)
                .map_err(|_| CodecError::ZstdHeader("corrupt zstd frame header"))?;
            loop {
                let n = dec.read(&mut buf).map_err(|_| CodecError::Zstd(1))?;
                if n == 0 {
                    break;
                }
                if n > limit - total {
                    return Err(CodecError::SizeMismatch {
                        expected: limit,
                        got: total.saturating_add(n),
                    });
                }
                emit(total, &buf[..n]);
                total += n;
            }
            if !dec.decoder.is_finished()
                || (has_size && dec.decoder.content_size() != (total - start) as u64)
            {
                return Err(CodecError::ZstdHeader(
                    "incomplete or incorrect frame content size",
                ));
            }
            if src[4] & 4 != 0 {
                let checksum = dec
                    .decoder
                    .get_checksum_from_data()
                    .ok_or(CodecError::ZstdHeader("truncated zstd content checksum"))?;
                if Some(checksum) != dec.decoder.get_calculated_checksum() {
                    return Err(CodecError::ZstdHeader("zstd content checksum mismatch"));
                }
            }
            src = dec.into_inner();
        }
        if src.is_empty() {
            return Ok(total);
        }
    }
}

#[cfg(not(feature = "zstd"))]
pub fn zstd_into(_src: &[u8], _dst: &mut [u8]) -> Result<usize, CodecError> {
    Err(CodecError::Unsupported(
        "zstd decompression requires the `zstd` feature".into(),
    ))
}

/// Validate Zstd header/content-size, allocate at most `expected` bytes, and decompress into an
/// owned `Vec<u8>` without an intermediate scratch copy or redundant zero-fill.
pub fn zstd_to_vec(src: &[u8], expected: usize) -> Result<Vec<u8>, CodecError> {
    validate_zstd_header(src, expected)?;
    #[cfg(all(feature = "zstd", feature = "c-codecs", not(target_arch = "wasm32")))]
    {
        let mut dst: Vec<u8> = Vec::with_capacity(expected);
        let n = CODEC_STATE.with(|cell| {
            let state = cell.borrow_mut();
            // SAFETY: `state.zstd_dctx` is a valid thread-local `ZSTD_DCtx`, `dst` has writable
            // capacity for `expected` bytes, and `src` is readable for `src.len()` bytes.
            let rc = unsafe {
                zstd_sys::ZSTD_decompressDCtx(
                    state.zstd_dctx,
                    dst.as_mut_ptr().cast(),
                    expected,
                    src.as_ptr().cast(),
                    src.len(),
                )
            };
            // SAFETY: `ZSTD_isError` inspects the return code only.
            if unsafe { zstd_sys::ZSTD_isError(rc) } != 0 {
                return Err(CodecError::Zstd(rc));
            }
            Ok(rc)
        })?;
        debug_assert!(n <= expected);
        // SAFETY: `ZSTD_decompressDCtx` initialized exactly `n <= expected` bytes of `dst`.
        unsafe { dst.set_len(n) };
        Ok(dst)
    }
    #[cfg(not(all(feature = "zstd", feature = "c-codecs", not(target_arch = "wasm32"))))]
    {
        let mut dst = vec![0u8; expected];
        let n = zstd_into(src, &mut dst)?;
        dst.truncate(n);
        Ok(dst)
    }
}

#[cfg(feature = "zstd")]
fn check_zstd_prefix_bounds(
    fcs: u64,
    dst_len: usize,
    expected_frame_size: Option<usize>,
) -> Result<bool, CodecError> {
    if let Some(exp) = expected_frame_size {
        if fcs > exp as u64 {
            return Err(CodecError::SizeMismatch {
                expected: exp,
                got: usize::try_from(fcs).unwrap_or(usize::MAX),
            });
        }
        if fcs < exp as u64 {
            // Could be the first frame of a concatenated multi-frame stream: fall back.
            return Ok(false);
        }
    }
    Ok((dst_len as u64) <= fcs)
}

/// Whether the active Zstd backend supports streaming prefix decoding without downloading
/// trailing compressed blocks (supported on both native `zstd-sys` and pure-Rust `ruzstd`
/// via [`ruzstd::decoding::FrameDecoder`]).
pub const fn zstd_prefix_supported() -> bool {
    cfg!(feature = "zstd")
}

#[cfg(feature = "zstd")]
fn zstd_prefix_header_ready(src: &[u8]) -> bool {
    const ZSTD_MAGIC: [u8; 4] = [0x28, 0xB5, 0x2F, 0xFD];
    if src.len() < 5 || src[0..4] != ZSTD_MAGIC {
        return false;
    }
    let desc = src[4];
    // Reject checksummed frames (bit 2) and non-zero reserved bit (bit 3, RFC 8878 §3.1.1.1.1).
    if (desc & 0x0C) != 0 {
        return false;
    }
    let single_seg = (desc & 0x20) != 0;
    let dict_id_bytes = match desc & 0x03 {
        0 => 0usize,
        1 => 1,
        2 => 2,
        _ => 4,
    };
    let fcs_bytes = match desc >> 6 {
        0 => usize::from(single_seg),
        1 => 2,
        2 => 4,
        _ => 8,
    };
    let header_len = 5 + usize::from(!single_seg) + dict_id_bytes + fcs_bytes;
    src.len() >= header_len
}

/// Stream-decompress the first `dst.len()` uncompressed bytes from a compressed prefix `src` of a
/// single Zstd data frame without content checksums (`Content_Checksum_flag == 0`).
///
/// Returns `Ok(Some(dst.len()))` when filled, `Ok(None)` when the frame cannot be satisfied from
/// a prefix (skippable/multi-frame, checksummed, incomplete header, window too large, or truncated
/// prefix), or `Err(_)` on corrupt data.
#[cfg(all(feature = "zstd", feature = "c-codecs", not(target_arch = "wasm32")))]
pub fn zstd_prefix_into(
    src: &[u8],
    dst: &mut [u8],
    expected_frame_size: Option<usize>,
) -> Result<Option<usize>, CodecError> {
    if !zstd_prefix_header_ready(src) {
        return Ok(None);
    }
    // SAFETY: `src` contains a complete Zstd frame header starting with `ZSTD_MAGIC`.
    let fcs = unsafe { zstd_sys::ZSTD_getFrameContentSize(src.as_ptr().cast(), src.len()) };
    if fcs == zstd_sys::ZSTD_CONTENTSIZE_ERROR as u64 {
        return Err(CodecError::ZstdHeader("corrupt zstd frame header"));
    }
    if fcs != zstd_sys::ZSTD_CONTENTSIZE_UNKNOWN as u64
        && !check_zstd_prefix_bounds(fcs, dst.len(), expected_frame_size)?
    {
        return Ok(None);
    }
    if dst.is_empty() {
        return Ok(Some(0));
    }
    CODEC_STATE.with(|cell| {
        let state = cell.borrow_mut();
        struct ResetGuard(*mut zstd_sys::ZSTD_DCtx);
        impl Drop for ResetGuard {
            fn drop(&mut self) {
                // SAFETY: `self.0` is the live thread-local `ZSTD_DCtx`.
                unsafe {
                    zstd_sys::ZSTD_DCtx_reset(
                        self.0,
                        zstd_sys::ZSTD_ResetDirective::ZSTD_reset_session_only,
                    );
                }
            }
        }
        // SAFETY: `state.zstd_dctx` is a valid thread-local `ZSTD_DCtx`.
        unsafe {
            zstd_sys::ZSTD_DCtx_reset(
                state.zstd_dctx,
                zstd_sys::ZSTD_ResetDirective::ZSTD_reset_session_only,
            );
        }
        let _guard = ResetGuard(state.zstd_dctx);
        let mut input = zstd_sys::ZSTD_inBuffer {
            src: src.as_ptr().cast(),
            size: src.len(),
            pos: 0,
        };
        let mut output = zstd_sys::ZSTD_outBuffer {
            dst: dst.as_mut_ptr().cast(),
            size: dst.len(),
            pos: 0,
        };
        while output.pos < dst.len() {
            let (prev_in, prev_out) = (input.pos, output.pos);
            // SAFETY: `state.zstd_dctx`, `output.dst[..dst.len()]`, and `input.src[..src.len()]` are valid.
            let rc = unsafe {
                zstd_sys::ZSTD_decompressStream(state.zstd_dctx, &mut output, &mut input)
            };
            // SAFETY: `ZSTD_isError` and `ZSTD_getErrorCode` inspect the return code only.
            if unsafe { zstd_sys::ZSTD_isError(rc) } != 0 {
                // SAFETY: rc is an error code returned by ZSTD_decompressStream.
                if unsafe { zstd_sys::ZSTD_getErrorCode(rc) }
                    == zstd_sys::ZSTD_ErrorCode::ZSTD_error_frameParameter_windowTooLarge
                {
                    return Ok(None);
                }
                return Err(CodecError::Zstd(rc));
            }
            if output.pos == dst.len() {
                return Ok(Some(output.pos));
            }
            if rc == 0 || (input.pos == prev_in && output.pos == prev_out) {
                return Ok(None);
            }
        }
        Ok(Some(output.pos))
    })
}

/// Pure-Rust `ruzstd` implementation of [`zstd_prefix_into`] using [`ruzstd::decoding::FrameDecoder`]
/// block-level decoding so single-segment frames yield their leading prefix after decoding only
/// the blocks covering `dst.len()` (enabling sub-chunk prefix Range GETs on `wasm32` too).
#[cfg(all(
    feature = "zstd",
    not(all(feature = "c-codecs", not(target_arch = "wasm32")))
))]
pub fn zstd_prefix_into(
    src: &[u8],
    dst: &mut [u8],
    expected_frame_size: Option<usize>,
) -> Result<Option<usize>, CodecError> {
    use ruzstd::decoding::{BlockDecodingStrategy, FrameDecoder};
    if !zstd_prefix_header_ready(src) {
        return Ok(None);
    }
    let mut cursor = src;
    let mut dec = FrameDecoder::new();
    // Cap `max_window_size` BEFORE `init()` so a hostile 9-byte header cannot reserve 100 MiB
    // inside `DecodeBuffer::reset` before `check_zstd_prefix_bounds` runs (important on wasm32).
    let window_cap = expected_frame_size
        .unwrap_or(dst.len())
        .max(dst.len())
        .max(128 * 1024) as u64;
    dec.set_max_window_size(window_cap);
    if dec.init(&mut cursor).is_err() {
        return Ok(None);
    }
    let has_fcs = (src[4] >> 6) != 0 || (src[4] & 0x20) != 0;
    let declared_fcs = dec.content_size();
    if has_fcs && !check_zstd_prefix_bounds(declared_fcs, dst.len(), expected_frame_size)? {
        return Ok(None);
    }
    if dst.is_empty() {
        return Ok(Some(0));
    }
    let Ok(finished) = dec.decode_blocks(&mut cursor, BlockDecodingStrategy::UptoBytes(dst.len()))
    else {
        return Ok(None);
    };
    if !finished {
        // `FrameDecoder::collect` retains `window_size` bytes (the full FCS on single-segment
        // frames) while `!is_finished()`. Since `zstd_prefix_header_ready` already verified
        // `Content_Checksum_flag == 0`, feeding a 3-byte empty `Last_Block=1, Raw, Size=0`
        // header cleanly finalizes the decoder so `collect()` drains the decoded prefix.
        debug_assert_eq!(
            src[4] & 0x04,
            0,
            "synthetic last block requires no checksum"
        );
        const EMPTY_LAST_RAW_BLOCK: [u8; 3] = [0x01, 0x00, 0x00];
        if dec
            .decode_blocks(
                &EMPTY_LAST_RAW_BLOCK[..],
                BlockDecodingStrategy::UptoBlocks(1),
            )
            .is_err()
        {
            return Ok(None);
        }
    }
    let Some(buf) = dec.collect() else {
        return Ok(None);
    };
    if finished && has_fcs && buf.len() as u64 != declared_fcs {
        return Err(CodecError::SizeMismatch {
            expected: usize::try_from(declared_fcs).unwrap_or(usize::MAX),
            got: buf.len(),
        });
    }
    if buf.len() < dst.len() {
        return Ok(None);
    }
    dst.copy_from_slice(&buf[..dst.len()]);
    Ok(Some(dst.len()))
}

#[cfg(not(feature = "zstd"))]
pub fn zstd_prefix_into(
    _src: &[u8],
    _dst: &mut [u8],
    _expected_frame_size: Option<usize>,
) -> Result<Option<usize>, CodecError> {
    Ok(None)
}

/// Decompress a Brotli stream into an owned `Vec<u8>`, enforcing an upper cap of `max_bytes`.
#[cfg(feature = "brotli")]
pub fn brotli_to_vec(src: &[u8], max_bytes: usize) -> Result<Vec<u8>, CodecError> {
    let mut reader = brotli::Decompressor::new(src, 4096);
    read_to_vec_capped(
        &mut reader,
        src.len(),
        max_bytes,
        |e| CodecError::Brotli(format!("brotli decompress error: {e}")),
        |_| CodecError::OutputLimitExceeded { limit: max_bytes },
    )
}

#[cfg(not(feature = "brotli"))]
pub fn brotli_to_vec(_src: &[u8], _max_bytes: usize) -> Result<Vec<u8>, CodecError> {
    Err(CodecError::Unsupported(
        "brotli decompression requires the `brotli` feature".into(),
    ))
}

/// Decompress a Zstd frame with an upper bound `max_out_bytes`, using an exponential growth loop
/// when the frame header omits `content_size` (`ZSTD_CONTENTSIZE_UNKNOWN`).
///
/// Output larger than `max_out_bytes` (declared in the header or found while decoding) returns
/// [`CodecError::OutputLimitExceeded`]; malformed frames keep their corrupt-data errors.
#[cfg(all(feature = "zstd", feature = "c-codecs", not(target_arch = "wasm32")))]
pub fn decompress_zstd_limited(src: &[u8], max_out_bytes: usize) -> Result<Vec<u8>, CodecError> {
    CODEC_STATE.with(|cell| {
        cell.borrow_mut()
            .decompress_zstd_limited_vec(src, max_out_bytes)
    })
}

#[cfg(all(
    feature = "zstd",
    not(all(feature = "c-codecs", not(target_arch = "wasm32")))
))]
pub fn decompress_zstd_limited(src: &[u8], max_out_bytes: usize) -> Result<Vec<u8>, CodecError> {
    let mut out = Vec::with_capacity(src.len().min(max_out_bytes));
    decode_zstd_frames(src, max_out_bytes, |_, bytes| out.extend_from_slice(bytes)).map_err(
        |e| match e {
            CodecError::SizeMismatch { .. } => CodecError::OutputLimitExceeded {
                limit: max_out_bytes,
            },
            other => other,
        },
    )?;
    Ok(out)
}

#[cfg(not(feature = "zstd"))]
pub fn decompress_zstd_limited(_src: &[u8], _max_out_bytes: usize) -> Result<Vec<u8>, CodecError> {
    Err(CodecError::Unsupported(
        "zstd decompression requires the `zstd` feature".into(),
    ))
}

/// Hard upper bound on a single decoded TIFF tile/strip (128 MiB) to prevent integer wrap
/// overflows and zip-bomb OOMs on hostile remote GeoTIFFs.
pub(crate) const MAX_DECODED_TILE_BYTES: usize = 128 * 1024 * 1024;

/// Format hint for standalone compressed raster tile payloads (e.g. PMTiles).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageFormatHint {
    Png,
    Jpeg,
    Webp,
}

/// Decoded single raster image payload (`1` Gray, `3` RGB, or `4` RGBA interleaved `u8` channels).
#[derive(Clone, Debug)]
pub struct DecodedImage {
    pub width: u32,
    pub height: u32,
    pub channels: u8,
    pub pixels: Vec<u8>,
}

/// RGB DEM terrain elevation encoding standard.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TerrainEncoding {
    /// Mapzen Terrarium (`(R * 256 + G + B / 256) - 32768` meters).
    Terrarium,
    /// Mapbox Terrain-RGB (`-10000 + ((R * 65536 + G * 256 + B) * 0.1)` meters).
    TerrainRgb,
}

impl TerrainEncoding {
    /// Canonical lowercase string label (`"terrarium"` or `"terrainrgb"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Terrarium => "terrarium",
            Self::TerrainRgb => "terrainrgb",
        }
    }

    /// Parse a terrain encoding identifier (`"terrarium"`, `"terrainrgb"`, `"terrain-rgb"`,
    /// `"mapbox"`), trimming whitespace and matching ASCII case-insensitively.
    pub fn parse(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        if trimmed.eq_ignore_ascii_case("terrarium") {
            Some(Self::Terrarium)
        } else if trimmed.eq_ignore_ascii_case("mapbox")
            || trimmed.eq_ignore_ascii_case("terrainrgb")
            || trimmed.eq_ignore_ascii_case("terrain-rgb")
        {
            Some(Self::TerrainRgb)
        } else {
            None
        }
    }
}

impl std::fmt::Display for TerrainEncoding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for TerrainEncoding {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s).ok_or_else(|| {
            format!("unsupported terrain encoding '{s}' (expected 'terrarium' or 'terrainrgb')")
        })
    }
}

#[cfg(feature = "jpeg")]
mod jpeg420;

#[cfg(feature = "jpeg")]
type OpenedJpeg<'a> = (
    zune_jpeg::JpegDecoder<ZCursor<&'a [u8]>>,
    zune_jpeg::zune_core::options::DecoderOptions,
    usize,
    usize,
);

#[cfg(feature = "jpeg")]
fn open_jpeg_decoder(src: &[u8], max_w: usize, max_h: usize) -> Result<OpenedJpeg<'_>, CodecError> {
    use zune_jpeg::zune_core::options::DecoderOptions;
    let opts = DecoderOptions::default()
        .set_max_width(max_w)
        .set_max_height(max_h);
    let mut dec = zune_jpeg::JpegDecoder::new_with_options(ZCursor::new(src), opts);
    dec.decode_headers()
        .map_err(|e| CodecError::Jpeg(e.to_string()))?;
    let (jw, jh) = dec
        .dimensions()
        .ok_or_else(|| CodecError::Jpeg("JPEG header missing dimensions".into()))?;
    Ok((dec, opts, jw, jh))
}

#[cfg(feature = "jpeg")]
fn validate_jpeg_tile_bytes(jw: usize, jh: usize, channels: usize) -> Result<usize, CodecError> {
    jw.checked_mul(jh)
        .and_then(|px| px.checked_mul(channels))
        .filter(|&b| b > 0 && b <= MAX_DECODED_TILE_BYTES)
        .ok_or_else(|| {
            CodecError::Jpeg(format!(
                "JPEG dimensions {jw}x{jh}x{channels} exceed max decoded tile size"
            ))
        })
}

#[cfg(feature = "jpeg")]
fn decode_jpeg_into_slice(
    dec: &mut zune_jpeg::JpegDecoder<ZCursor<&[u8]>>,
    dst: &mut [u8],
    allow_short_zero_tail: bool,
) -> Result<(), CodecError> {
    let expected = dst.len();
    let out_len = dec.output_buffer_size().unwrap_or(expected);
    if out_len == expected || (allow_short_zero_tail && out_len < expected) {
        dec.decode_into(&mut dst[..out_len])
            .map_err(|e| CodecError::Jpeg(e.to_string()))?;
        if out_len < expected {
            dst[out_len..expected].fill(0);
        }
    } else {
        let pixels = dec.decode().map_err(|e| CodecError::Jpeg(e.to_string()))?;
        if pixels.len() < expected {
            return Err(CodecError::Jpeg(format!(
                "decoded JPEG buffer too small: {} < {expected}",
                pixels.len()
            )));
        }
        dst.copy_from_slice(&pixels[..expected]);
    }
    Ok(())
}

/// Decode a standalone JPEG tile payload into [`DecodedImage`] (`1` Gray, `3` RGB, or `4` RGBA).
#[cfg(feature = "jpeg")]
pub fn decode_jpeg_image(src: &[u8]) -> Result<DecodedImage, CodecError> {
    use zune_jpeg::zune_core::colorspace::ColorSpace;

    let (mut dec, opts, jw, jh) = open_jpeg_decoder(src, 16_384, 16_384)?;
    if jw == 0 || jh == 0 || jw > 16_384 || jh > 16_384 {
        return Err(CodecError::Jpeg(format!(
            "invalid JPEG dimensions {jw}x{jh}"
        )));
    }
    let in_cs = dec.input_colorspace().unwrap_or(ColorSpace::YCbCr);
    let (out_cs, channels): (ColorSpace, u8) = match in_cs.num_components() {
        1 => (ColorSpace::Luma, 1),
        4 => (in_cs, 4),
        _ => (ColorSpace::RGB, 3),
    };
    let expected = validate_jpeg_tile_bytes(jw, jh, channels as usize)?;
    dec.set_options(opts.jpeg_set_out_colorspace(out_cs));
    let mut pixels = vec![0u8; expected];
    if in_cs != ColorSpace::YCbCr || jpeg420::decode(src, jw, jh, &mut pixels, jw).is_none() {
        decode_jpeg_into_slice(&mut dec, &mut pixels, false)?;
    }
    Ok(DecodedImage {
        width: jw as u32,
        height: jh as u32,
        channels,
        pixels,
    })
}

#[cfg(not(feature = "jpeg"))]
pub fn decode_jpeg_image(_src: &[u8]) -> Result<DecodedImage, CodecError> {
    Err(CodecError::Unsupported(
        "JPEG decompression requires the `jpeg` feature".into(),
    ))
}

/// Shared TIFF/standalone JPEG decode into a pre-sized `raw_slice` (`tile_w * tile_h * bands_in_tile`).
#[cfg(feature = "jpeg")]
fn decode_jpeg_into_buf(
    jpeg_bytes: &[u8],
    tile_w: usize,
    tile_h: usize,
    bands_in_tile: usize,
    photometric: u16,
    raw_slice: &mut [u8],
) -> Result<(), CodecError> {
    use zune_jpeg::zune_core::colorspace::ColorSpace;

    let (mut dec, opts, jw, jh) = open_jpeg_decoder(
        jpeg_bytes,
        tile_w.next_multiple_of(16),
        tile_h.next_multiple_of(16),
    )?;
    let out_cs = match (bands_in_tile, photometric) {
        (1, _) => ColorSpace::Luma,
        // Photometric=2 (RGB): match the stream's own input colorspace (RGB if an Adobe
        // APP14 transform=0 marker is present, YCbCr if stripped) so zune-jpeg performs
        // zero colorspace conversion instead of failing on RGB->YCbCr.
        (3, 2) => match dec.input_colorspace() {
            // zune-jpeg provisionally labels Adobe transform 0 as CMYK until decode.
            Some(ColorSpace::CMYK) if dec.info().is_some_and(|info| info.components == 3) => {
                ColorSpace::RGB
            }
            cs => cs.unwrap_or(ColorSpace::YCbCr),
        },
        (3, _) => ColorSpace::RGB,
        (4, _) => dec.input_colorspace().unwrap_or(ColorSpace::RGBA),
        _ => {
            return Err(CodecError::Jpeg(format!(
                "unsupported JPEG band count: {bands_in_tile}"
            )));
        }
    };
    if out_cs.num_components() != bands_in_tile {
        return Err(CodecError::Jpeg(format!(
            "JPEG colorspace {out_cs:?} has {} components, expected {bands_in_tile}",
            out_cs.num_components()
        )));
    }
    let _decoded_jpeg_bytes = validate_jpeg_tile_bytes(jw, jh, bands_in_tile)?;
    dec.set_options(opts.jpeg_set_out_colorspace(out_cs));
    if out_cs == ColorSpace::RGB
        && dec.input_colorspace() == Some(ColorSpace::YCbCr)
        && jpeg420::decode(jpeg_bytes, jw, jh, raw_slice, tile_w).is_some()
    {
        return Ok(());
    }
    if jw == tile_w {
        decode_jpeg_into_slice(&mut dec, raw_slice, true)?;
    } else {
        // MCU-padded or narrower JPEG stream: copy row-by-row so rows don't shear.
        let pixels = dec.decode().map_err(|e| CodecError::Jpeg(e.to_string()))?;
        let src_stride = jw * bands_in_tile;
        let dst_stride = tile_w * bands_in_tile;
        let copy_bytes = jw.min(tile_w) * bands_in_tile;
        let copy_rows = jh.min(tile_h);
        raw_slice.fill(0);
        for y in 0..copy_rows {
            let src_off = y * src_stride;
            if src_off + copy_bytes > pixels.len() {
                break;
            }
            let dst_off = y * dst_stride;
            raw_slice[dst_off..dst_off + copy_bytes]
                .copy_from_slice(&pixels[src_off..src_off + copy_bytes]);
        }
    }
    Ok(())
}

/// Shared WebP decode into a pre-sized `raw_slice` (`tile_w * tile_h * bands_in_tile`, where
/// `bands_in_tile` is `3` or `4`).
#[cfg(all(feature = "webp", feature = "c-codecs", not(target_arch = "wasm32")))]
fn decode_webp_into_buf(
    compressed: &[u8],
    tile_w: u32,
    tile_h: u32,
    bands_in_tile: usize,
    raw_slice: &mut [u8],
) -> Result<(), CodecError> {
    if bands_in_tile != 3 && bands_in_tile != 4 {
        return Err(CodecError::Webp);
    }
    let mut webp_w: std::ffi::c_int = 0;
    let mut webp_h: std::ffi::c_int = 0;
    // SAFETY: `compressed` is valid for `compressed.len()` readable bytes; `webp_w` and `webp_h` are valid writable out-pointers.
    let info_ok = unsafe {
        libwebp_sys::WebPGetInfo(
            compressed.as_ptr(),
            compressed.len(),
            &mut webp_w,
            &mut webp_h,
        )
    };
    if info_ok == 0
        || webp_w <= 0
        || webp_h <= 0
        || webp_w as u32 > tile_w
        || webp_h as u32 > tile_h
    {
        return Err(CodecError::Webp);
    }
    if webp_w as u32 != tile_w || webp_h as u32 != tile_h {
        raw_slice.fill(0);
    }
    let expected_bytes = raw_slice.len();
    let stride = (tile_w as i32) * (bands_in_tile as i32);
    // SAFETY: `compressed` is valid for `compressed.len()` readable bytes and `raw_slice` has `expected_bytes` writable bytes.
    let ptr = unsafe {
        if bands_in_tile == 4 {
            libwebp_sys::WebPDecodeRGBAInto(
                compressed.as_ptr(),
                compressed.len(),
                raw_slice.as_mut_ptr(),
                expected_bytes,
                stride,
            )
        } else {
            libwebp_sys::WebPDecodeRGBInto(
                compressed.as_ptr(),
                compressed.len(),
                raw_slice.as_mut_ptr(),
                expected_bytes,
                stride,
            )
        }
    };
    if ptr.is_null() {
        return Err(CodecError::Webp);
    }
    Ok(())
}

#[cfg(all(
    feature = "webp",
    not(all(feature = "c-codecs", not(target_arch = "wasm32")))
))]
fn decode_webp_into_buf(
    compressed: &[u8],
    tile_w: u32,
    tile_h: u32,
    bands_in_tile: usize,
    raw_slice: &mut [u8],
) -> Result<(), CodecError> {
    if bands_in_tile != 3 && bands_in_tile != 4 {
        return Err(CodecError::Webp);
    }
    let mut dec = image_webp::WebPDecoder::new(std::io::Cursor::new(compressed))
        .map_err(|_| CodecError::Webp)?;
    let (webp_w, webp_h) = dec.dimensions();
    if webp_w == 0 || webp_h == 0 || webp_w > tile_w || webp_h > tile_h {
        return Err(CodecError::Webp);
    }
    let src_ch = if dec.has_alpha() { 4usize } else { 3usize };
    let buf_len = (webp_w as usize)
        .checked_mul(webp_h as usize)
        .and_then(|n| n.checked_mul(src_ch))
        .filter(|&b| b <= MAX_DECODED_TILE_BYTES)
        .ok_or(CodecError::Webp)?;
    let mut tmp = vec![0u8; buf_len];
    dec.read_image(&mut tmp).map_err(|_| CodecError::Webp)?;
    if webp_w != tile_w || webp_h != tile_h {
        raw_slice.fill(0);
    }
    let dst_row_bytes = (tile_w as usize) * bands_in_tile;
    for y in 0..webp_h as usize {
        let src_row = &tmp[y * (webp_w as usize) * src_ch..(y + 1) * (webp_w as usize) * src_ch];
        let dst_row = &mut raw_slice
            [y * dst_row_bytes..y * dst_row_bytes + (webp_w as usize) * bands_in_tile];
        if src_ch == bands_in_tile {
            dst_row.copy_from_slice(src_row);
        } else if src_ch == 3 && bands_in_tile == 4 {
            for (s, d) in src_row.chunks_exact(3).zip(dst_row.chunks_exact_mut(4)) {
                d[0] = s[0];
                d[1] = s[1];
                d[2] = s[2];
                d[3] = 255;
            }
        } else {
            for (s, d) in src_row.chunks_exact(4).zip(dst_row.chunks_exact_mut(3)) {
                d[0] = s[0];
                d[1] = s[1];
                d[2] = s[2];
            }
        }
    }
    Ok(())
}

#[cfg(not(feature = "webp"))]
fn decode_webp_into_buf(
    _compressed: &[u8],
    _tile_w: u32,
    _tile_h: u32,
    _bands_in_tile: usize,
    _raw_slice: &mut [u8],
) -> Result<(), CodecError> {
    Err(CodecError::Unsupported(
        "WebP decompression requires the `webp` feature".into(),
    ))
}

/// Decode a standalone WebP tile payload into [`DecodedImage`] (`3` RGB or `4` RGBA).
#[cfg(all(feature = "webp", feature = "c-codecs", not(target_arch = "wasm32")))]
pub fn decode_webp_image(src: &[u8]) -> Result<DecodedImage, CodecError> {
    // SAFETY: `WebPBitstreamFeatures` is a C POD struct where all-zeroes is a valid initial state.
    let mut features: libwebp_sys::WebPBitstreamFeatures = unsafe { std::mem::zeroed() };
    // SAFETY: `src` is valid for `src.len()` readable bytes and `features` is a valid writable struct pointer.
    let st = unsafe { libwebp_sys::WebPGetFeatures(src.as_ptr(), src.len(), &mut features) };
    if st != libwebp_sys::VP8StatusCode::VP8_STATUS_OK
        || features.width <= 0
        || features.height <= 0
        || features.width > 16_384
        || features.height > 16_384
    {
        return Err(CodecError::Webp);
    }
    let w = features.width as u32;
    let h = features.height as u32;
    let channels: u8 = if features.has_alpha != 0 { 4 } else { 3 };
    let byte_len = (w as usize)
        .checked_mul(h as usize)
        .and_then(|px| px.checked_mul(channels as usize))
        .filter(|&b| b > 0 && b <= MAX_DECODED_TILE_BYTES)
        .ok_or(CodecError::Webp)?;
    let mut pixels = vec![0u8; byte_len];
    decode_webp_into_buf(src, w, h, channels as usize, &mut pixels)?;
    Ok(DecodedImage {
        width: w,
        height: h,
        channels,
        pixels,
    })
}

#[cfg(all(
    feature = "webp",
    not(all(feature = "c-codecs", not(target_arch = "wasm32")))
))]
pub fn decode_webp_image(src: &[u8]) -> Result<DecodedImage, CodecError> {
    let mut dec =
        image_webp::WebPDecoder::new(std::io::Cursor::new(src)).map_err(|_| CodecError::Webp)?;
    let (w, h) = dec.dimensions();
    if w == 0 || h == 0 || w > 16_384 || h > 16_384 {
        return Err(CodecError::Webp);
    }
    let channels: u8 = if dec.has_alpha() { 4 } else { 3 };
    let byte_len = (w as usize)
        .checked_mul(h as usize)
        .and_then(|px| px.checked_mul(channels as usize))
        .filter(|&b| b > 0 && b <= MAX_DECODED_TILE_BYTES)
        .ok_or(CodecError::Webp)?;
    let mut pixels = vec![0u8; byte_len];
    dec.read_image(&mut pixels).map_err(|_| CodecError::Webp)?;
    Ok(DecodedImage {
        width: w,
        height: h,
        channels,
        pixels,
    })
}

#[cfg(not(feature = "webp"))]
pub fn decode_webp_image(_src: &[u8]) -> Result<DecodedImage, CodecError> {
    Err(CodecError::Unsupported(
        "WebP decompression requires the `webp` feature".into(),
    ))
}

/// Read image dimensions for working-memory admission before decoding pixels.
pub fn raster_image_dimensions(
    src: &[u8],
    hint: ImageFormatHint,
) -> Result<(u32, u32), CodecError> {
    match hint {
        ImageFormatHint::Png => png::dimensions(src),
        #[cfg(feature = "jpeg")]
        ImageFormatHint::Jpeg => {
            let mut decoder = zune_jpeg::JpegDecoder::new(ZCursor::new(src));
            decoder
                .decode_headers()
                .map_err(|e| CodecError::Jpeg(e.to_string()))?;
            decoder
                .dimensions()
                .map(|(w, h)| (w as u32, h as u32))
                .ok_or_else(|| CodecError::Jpeg("missing image dimensions".into()))
        }
        #[cfg(all(feature = "webp", feature = "c-codecs", not(target_arch = "wasm32")))]
        ImageFormatHint::Webp => {
            let (mut width, mut height) = (0, 0);
            // SAFETY: src and both output pointers are valid for the call.
            if unsafe { libwebp_sys::WebPGetInfo(src.as_ptr(), src.len(), &mut width, &mut height) }
                == 0
            {
                return Err(CodecError::Webp);
            }
            Ok((width as u32, height as u32))
        }
        #[cfg(all(
            feature = "webp",
            not(all(feature = "c-codecs", not(target_arch = "wasm32")))
        ))]
        ImageFormatHint::Webp => image_webp::WebPDecoder::new(std::io::Cursor::new(src))
            .map(|d| d.dimensions())
            .map_err(|_| CodecError::Webp),
        #[cfg(not(all(feature = "jpeg", feature = "webp")))]
        _ => Err(CodecError::Unsupported("image codec unavailable".into())),
    }
}

/// Decode a PNG, JPEG, or WebP payload into [`DecodedImage`] using `cogzilla-codec`'s caps.
pub fn decode_image(src: &[u8], hint: ImageFormatHint) -> Result<DecodedImage, CodecError> {
    match hint {
        ImageFormatHint::Png => decode_png_image(src),
        ImageFormatHint::Jpeg => decode_jpeg_image(src),
        ImageFormatHint::Webp => decode_webp_image(src),
    }
}

/// Decode a standalone raster tile payload (`PNG`/`JPEG`/`WebP`) into a [`DecodedTile`] whose
/// `BandData` representation (`RgbU8Channel`, `U8`, or alpha-masked `F32`) matches COG decoding.
pub fn decode_raster_tile(
    src: &[u8],
    hint: ImageFormatHint,
    apply_alpha_mask: bool,
) -> Result<DecodedTile, CodecError> {
    let img = decode_image(src, hint)?;
    let mut bands = predictor::reconstruct_u8(
        &img.pixels,
        img.width,
        img.height,
        img.channels as usize,
        false,
        None,
    )?;
    if apply_alpha_mask && img.channels == 4 {
        let alpha_stats = bands[3].stats;
        let has_zero = !alpha_stats.no_nodata || alpha_stats.min <= 0.0;
        if has_zero {
            let (color, alpha_rest) = bands.split_at_mut(3);
            let alpha = &alpha_rest[0];
            for b in color {
                apply_alpha_data_to_band(b, &alpha.data);
            }
        }
    }
    Ok(DecodedTile { bands })
}

/// Decode a Terrarium or Mapbox Terrain-RGB raster tile into an elevation [`DecodedBand`]
/// (`BandData::F32` in meters, with `alpha == 0` pixels mapped to `f32::NAN`).
pub fn decode_terrain_tile(
    src: &[u8],
    hint: ImageFormatHint,
    encoding: TerrainEncoding,
) -> Result<(u32, u32, DecodedBand), CodecError> {
    let img = decode_image(src, hint)?;
    if img.channels != 3 && img.channels != 4 {
        return Err(CodecError::SizeMismatch {
            expected: 3,
            got: img.channels as usize,
        });
    }
    let ch = img.channels as usize;
    let pixels = (img.width as usize) * (img.height as usize);
    let mut slab = AlignedF32Slab::new_uninit(pixels);
    let dst = slab.as_mut_slice();
    let mut any_valid = false;
    let mut any_nodata = false;
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;

    for i in 0..pixels {
        let off = i * ch;
        let r = img.pixels[off];
        let g = img.pixels[off + 1];
        let b = img.pixels[off + 2];
        if ch == 4 && img.pixels[off + 3] == 0 {
            dst[i] = f32::NAN;
            any_nodata = true;
            continue;
        }
        let elev = match encoding {
            TerrainEncoding::Terrarium => {
                (r as f32) * 256.0 + (g as f32) + (b as f32) * (1.0 / 256.0) - 32_768.0
            }
            TerrainEncoding::TerrainRgb => {
                let raw = ((r as u32) << 16) | ((g as u32) << 8) | (b as u32);
                (-10_000.0 + (raw as f64) * 0.1) as f32
            }
        };
        dst[i] = elev;
        any_valid = true;
        if elev < min {
            min = elev;
        }
        if elev > max {
            max = elev;
        }
    }

    let stats = if !any_valid {
        BlockStats::ALL_NODATA
    } else {
        BlockStats {
            all_nodata: false,
            no_nodata: !any_nodata,
            min,
            max,
        }
    };

    Ok((
        img.width,
        img.height,
        DecodedBand {
            width: img.width,
            height: img.height,
            data: BandData::F32(slab),
            stats,
        },
    ))
}

/// Resident in-memory bytes per sample of the [`BandData`] produced by [`decode_tile_rows`]
/// for a given TIFF [`SampleType`].
///
/// Differs from [`SampleType::bytes_per_sample`] (on-disk width) because `Int8`/`Int16`
/// reconstruct into `BandData::F32` (4 B) and `Uint32`/`Int32` reconstruct into
/// `BandData::F64` (8 B) to preserve full 32-bit integer precision.
#[inline(always)]
pub const fn decoded_bytes_per_sample(st: SampleType) -> usize {
    match st {
        SampleType::Bool | SampleType::Uint1 | SampleType::Uint4 | SampleType::Uint8 => 1,
        SampleType::Uint12 | SampleType::Uint16 => 2,
        SampleType::Int8 | SampleType::Int16 | SampleType::Float16 | SampleType::Float32 => 4,
        SampleType::Uint32
        | SampleType::Int32
        | SampleType::Uint64
        | SampleType::Int64
        | SampleType::Float64
        | SampleType::CInt16
        | SampleType::CFloat32 => 8,
        SampleType::CInt32 | SampleType::CFloat64 => 16,
    }
}

/// Decompress and reconstruct a single internal COG tile into planar 64-byte-aligned `f32` bands
/// with precomputed `BlockStats`, reusing thread-local codec contexts and scratch memory.
pub fn decode_tile(
    compressed: &[u8],
    layout: &BlockLayout,
    nodata: Option<f32>,
) -> Result<DecodedTile, CodecError> {
    decode_tile_rows(compressed, layout, nodata, layout.tile_height)
}

/// Decompress and reconstruct a single TIFF tile or strip with an explicit row count `actual_rows`
/// (which is `< layout.tile_height` for the final partial strip of a stripped TIFF).
///
/// Decoding only `actual_rows` avoids trailing zero-padding in `BlockStats`, prevents false
/// `alpha == 0` detection on stripped RGBA rasters, and eliminates stale scratch bytes on WebP strips.
pub fn decode_tile_rows(
    compressed: &[u8],
    layout: &BlockLayout,
    nodata: Option<f32>,
    actual_rows: u32,
) -> Result<DecodedTile, CodecError> {
    decode_tile_rows_exact(compressed, layout, nodata.map(|v| v as f64), actual_rows)
}

/// Nodata values carried into tile decoding, preserving exact 64-bit integer sentinels
/// beyond IEEE-754 `f64`'s ±2^53 exact-integer boundary alongside the `f64` representation.
#[derive(Debug, Clone, Copy, Default)]
pub struct TileNodata {
    /// Full-precision `f64` nodata (used by float and <=32-bit integer decoders).
    pub f64: Option<f64>,
    /// Exact `i64` nodata for `SampleType::Int64` tiles.
    pub i64: Option<i64>,
    /// Exact `u64` nodata for `SampleType::Uint64` tiles.
    pub u64: Option<u64>,
}

impl TileNodata {
    /// Construct from an `Option<f64>`, deriving exact `i64`/`u64` sentinels when integral
    /// and in-range.
    #[inline]
    pub fn from_f64(nd: Option<f64>) -> Self {
        Self {
            f64: nd,
            i64: nd.and_then(cogzilla_raster::exact_i64_from_f64),
            u64: nd.and_then(cogzilla_raster::exact_u64_from_f64),
        }
    }
}

/// Like [`decode_tile_rows`], accepting full-precision `Option<f64>` nodata for wide sample types
/// (`Uint32`, `Int32`, `Uint64`, `Int64`, `Float64`).
pub fn decode_tile_rows_exact(
    compressed: &[u8],
    layout: &BlockLayout,
    nodata_f64: Option<f64>,
    actual_rows: u32,
) -> Result<DecodedTile, CodecError> {
    decode_tile_rows_exact_impl(
        compressed,
        layout,
        TileNodata::from_f64(nodata_f64),
        actual_rows,
        TileDecodeMode::Masked,
    )
}

/// Like [`decode_tile_rows_exact`], accepting exact `i64`/`u64` nodata sentinels alongside `f64`.
pub fn decode_tile_rows_with_nodata(
    compressed: &[u8],
    layout: &BlockLayout,
    nodata: TileNodata,
    actual_rows: u32,
) -> Result<DecodedTile, CodecError> {
    decode_tile_rows_exact_impl(
        compressed,
        layout,
        nodata,
        actual_rows,
        TileDecodeMode::Masked,
    )
}

/// Like [`decode_tile_rows_exact`], but preserves underlying color samples behind `alpha == 0`
/// (and skips LERC internal validity-mask zeroing) for `return_mask=false` requests (#620).
pub fn decode_tile_rows_exact_unmasked(
    compressed: &[u8],
    layout: &BlockLayout,
    nodata_f64: Option<f64>,
    actual_rows: u32,
) -> Result<DecodedTile, CodecError> {
    decode_tile_rows_exact_impl(
        compressed,
        layout,
        TileNodata::from_f64(nodata_f64),
        actual_rows,
        TileDecodeMode::Unmasked,
    )
}

/// Controls alpha masking, LERC validity, and native component preservation during tile decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TileDecodeMode {
    /// Apply alpha masking and intrinsic LERC validity.
    Masked,
    /// Skip alpha masking while honoring intrinsic LERC validity.
    IgnoreAlpha,
    /// Preserve samples behind alpha and LERC validity masks.
    Unmasked,
    /// Preserve native components and honor intrinsic LERC validity without applying alpha.
    Native,
}

/// Decode up to `actual_rows` of a tile using exact nodata sentinels and an explicit mode.
pub fn decode_tile_rows_with_mode(
    compressed: &[u8],
    layout: &BlockLayout,
    nodata: TileNodata,
    actual_rows: usize,
    mode: TileDecodeMode,
) -> Result<DecodedTile, CodecError> {
    // The decoder clamps to the layout's u32 tile height.
    let rows = u32::try_from(actual_rows).unwrap_or(u32::MAX);
    decode_tile_rows_exact_impl(compressed, layout, nodata, rows, mode)
}

fn decode_tile_rows_exact_impl(
    compressed: &[u8],
    ifd: &BlockLayout,
    tile_nodata: TileNodata,
    actual_rows: u32,
    mode: TileDecodeMode,
) -> Result<DecodedTile, CodecError> {
    let apply_alpha_mask = mode == TileDecodeMode::Masked;
    let apply_lerc_mask = mode != TileDecodeMode::Unmasked;
    let byte_order = ifd.byte_order;
    let nodata_f64 = tile_nodata.f64;
    let nodata: Option<f32> = nodata_f64.map(|v| v as f32);
    let tile_h = actual_rows.min(ifd.tile_height).max(1);
    let bands_in_tile = match ifd.planar_config {
        PlanarConfig::Chunky => ifd.samples_per_pixel as usize,
        PlanarConfig::Planar => 1,
    };
    let expected_bytes = ifd
        .sample_type
        .row_bytes(ifd.tile_width as usize, bands_in_tile)
        .and_then(|rb| rb.checked_mul(tile_h as usize))
        .filter(|&b| b > 0 && b <= MAX_DECODED_TILE_BYTES)
        .ok_or(CodecError::SizeMismatch {
            expected: MAX_DECODED_TILE_BYTES,
            got: compressed.len(),
        })?;
    // For sub-byte types (`Uint1`/`Uint4`), also bound the unpacked 1-byte-per-sample allocation.
    let _unpacked_bytes = cogzilla_raster::RasterLayout::try_new(
        ifd.tile_width,
        tile_h,
        bands_in_tile,
        ifd.sample_type.bytes_per_sample(),
    )
    .map(cogzilla_raster::RasterLayout::total_bytes)
    .filter(|&b| b > 0 && b <= MAX_DECODED_TILE_BYTES)
    .ok_or(CodecError::SizeMismatch {
        expected: MAX_DECODED_TILE_BYTES,
        got: compressed.len(),
    })?;

    // Never apply GDAL_NODATA to an ExtraSamples alpha channel (e.g. GDAL_NODATA=255 on RGBA
    // would turn opaque alpha=255 into NaN and blank every pixel). For U8/U16, raw samples stay
    // intact so apply_rgba_alpha_if_present simply clears nodata on the alpha band; for
    // F32-backed dtypes we defer nodata masking to the non-alpha color bands only.
    let chunky_alpha_idx = if ifd.planar_config == PlanarConfig::Chunky {
        alpha_channel_index(bands_in_tile, &ifd.extra_samples)
    } else {
        None
    };
    let defer_color_nodata = chunky_alpha_idx.is_some()
        && nodata.is_some()
        && !matches!(
            ifd.sample_type,
            SampleType::Uint8
                | SampleType::Uint12
                | SampleType::Uint16
                | SampleType::Int64
                | SampleType::Uint64
        );
    let recon_nodata = if defer_color_nodata { None } else { nodata };
    let recon_nodata_f64 = if defer_color_nodata { None } else { nodata_f64 };
    let recon_nodata_i64 = if defer_color_nodata {
        None
    } else {
        tile_nodata.i64
    };
    let recon_nodata_u64 = if defer_color_nodata {
        None
    } else {
        tile_nodata.u64
    };
    let deferred_nodata = if defer_color_nodata { nodata_f64 } else { None };

    // Non-JPEG YCbCr (Photometric=6): only 1x1-subsampled 8-bit chunky >=3-band tiles with
    // byte-oriented encodings are converted via ITU-R BT.601; JPEG keeps its own color-aware
    // decoder path. Reject unsupported combinations rather than returning raw YCbCr bytes as RGB.
    let convert_non_jpeg_ycbcr = ifd.photometric == 6 && ifd.compression != Compression::Jpeg;
    if convert_non_jpeg_ycbcr {
        let supported_compression = matches!(
            ifd.compression,
            Compression::None
                | Compression::Deflate
                | Compression::Lzw
                | Compression::Zstd
                | Compression::PackBits
        );
        if !supported_compression
            || ifd.sample_type != SampleType::Uint8
            || ifd.planar_config != PlanarConfig::Chunky
            || bands_in_tile < 3
        {
            return Err(CodecError::Unsupported(format!(
                "non-JPEG YCbCr decoding requires 8-bit chunky >=3-band layout with None/Deflate/LZW/Zstd/PackBits compression (got {:?}, {:?}, {:?}, {} bands)",
                ifd.compression, ifd.sample_type, ifd.planar_config, bands_in_tile
            )));
        }
    }

    if ifd.compression == Compression::Jxl {
        #[cfg(feature = "jxl")]
        {
            let mut bands =
                jxl::decode_jxl_tile(compressed, ifd, tile_h, bands_in_tile, recon_nodata)?;
            apply_rgba_alpha_if_present(&mut bands, ifd, deferred_nodata, apply_alpha_mask);
            return Ok(DecodedTile { bands });
        }
        #[cfg(not(feature = "jxl"))]
        {
            return Err(CodecError::Unsupported(
                "JPEG-XL decompression requires the `jxl` feature".into(),
            ));
        }
    }

    if !matches!(
        ifd.compression,
        Compression::Lerc
            | Compression::LercDeflate
            | Compression::LercZstd
            | Compression::Jpeg
            | Compression::Webp
    ) {
        validate_predictor_for_sample_type(ifd.predictor, ifd.sample_type)?;
    }

    // Fast path: Uncompressed + Predictor::None (non-YCbCr) avoids touching thread-local scratch completely!
    if ifd.compression == Compression::None
        && ifd.predictor == Predictor::None
        && !convert_non_jpeg_ycbcr
        && compressed.len() >= expected_bytes
    {
        let mut bands = reconstruct_bands(
            RawTileBuf::Shared(&compressed[..expected_bytes]),
            ifd,
            ReconstructBandsParams {
                preserve_components: mode == TileDecodeMode::Native,
                tile_h,
                bands_in_tile,
                byte_order,
                pred: Predictor::None,
                recon_nodata,
                recon_nodata_f64,
                recon_nodata_i64,
                recon_nodata_u64,
            },
        )?;
        apply_rgba_alpha_if_present(&mut bands, ifd, deferred_nodata, apply_alpha_mask);
        return Ok(DecodedTile { bands });
    }

    CODEC_STATE.with(|cell| {
        let mut guard = cell.borrow_mut();
        let st_guard = ScratchShrinkGuard(&mut guard);
        let st = &mut *st_guard.0;
        if st.scratch.len() < expected_bytes {
            st.scratch.resize(expected_bytes, 0);
        }
        #[cfg(feature = "lerc")]
        let mut lerc_int_mask = None;

        match ifd.compression {
            Compression::Jxl => unreachable!("Compression::Jxl handled before reconstruct_bands"),
            Compression::None
            | Compression::PackBits
            | Compression::Deflate
            | Compression::Zstd
            | Compression::Lzw => {
                st.decompress_block_into_scratch(
                    ifd.compression,
                    compressed,
                    expected_bytes,
                    tile_h < ifd.tile_height,
                )?;
            }
            Compression::Jpeg => {
                let raw_slice = &mut st.scratch[..expected_bytes];
                #[cfg(feature = "jpeg")]
                {
                    if ifd.sample_type != SampleType::Uint8 {
                        return Err(CodecError::Jpeg(format!(
                            "JPEG compression requires uint8 samples, got {:?}",
                            ifd.sample_type
                        )));
                    }
                    // Merge shared TIFF JPEGTables (tag 347) with abbreviated tile bitstream if present
                    let jpeg_bytes: &[u8] = if let Some(tables) = ifd.jpeg_tables.as_deref() {
                        if tables.len() >= 4 && compressed.len() >= 2 {
                            let t_end = if tables.ends_with(&[0xFF, 0xD9]) {
                                tables.len() - 2
                            } else {
                                tables.len()
                            };
                            let c_start = if compressed.starts_with(&[0xFF, 0xD8]) {
                                2
                            } else {
                                0
                            };
                            st.jpeg_merge.clear();
                            st.jpeg_merge.reserve(t_end + (compressed.len() - c_start));
                            st.jpeg_merge.extend_from_slice(&tables[..t_end]);
                            st.jpeg_merge.extend_from_slice(&compressed[c_start..]);
                            &st.jpeg_merge
                        } else {
                            compressed
                        }
                    } else {
                        compressed
                    };

                    decode_jpeg_into_buf(
                        jpeg_bytes,
                        ifd.tile_width as usize,
                        tile_h as usize,
                        bands_in_tile,
                        ifd.photometric,
                        raw_slice,
                    )?;
                }
                #[cfg(not(feature = "jpeg"))]
                {
                    let _ = raw_slice;
                    return Err(CodecError::Unsupported(
                        "JPEG decompression requires the `jpeg` feature".into(),
                    ));
                }
            }
            Compression::Webp => {
                let raw_slice = &mut st.scratch[..expected_bytes];
                if ifd.sample_type != SampleType::Uint8 {
                    return Err(CodecError::Webp);
                }
                decode_webp_into_buf(compressed, ifd.tile_width, tile_h, bands_in_tile, raw_slice)?;
            }
            #[cfg(feature = "lerc")]
            Compression::Lerc | Compression::LercDeflate | Compression::LercZstd => {
                let unwrapped: Option<Vec<u8>> = match ifd.compression {
                    Compression::Lerc => None,
                    Compression::LercDeflate => {
                        let max_cap = expected_bytes
                            .saturating_mul(2)
                            .clamp(65_536, MAX_DECODED_TILE_BYTES);
                        #[cfg(all(
                            feature = "deflate",
                            feature = "c-codecs",
                            not(target_arch = "wasm32")
                        ))]
                        let buf = {
                            let cap = compressed
                                .len()
                                .saturating_mul(16)
                                .clamp(4096usize.min(max_cap), max_cap);
                            st.decompress_deflate_capped_vec(
                                compressed,
                                max_cap,
                                cap,
                                DeflateWrapper::Zlib,
                                true,
                            )
                            .map_err(|e| match e {
                                CodecError::SizeMismatch { .. } => CodecError::Lerc(
                                    "LERC_DEFLATE payload exceeds tile size cap".into(),
                                ),
                                other => CodecError::Lerc(format!(
                                    "LERC_DEFLATE outer inflate failed: {other}"
                                )),
                            })?
                        };
                        #[cfg(not(all(
                            feature = "deflate",
                            feature = "c-codecs",
                            not(target_arch = "wasm32")
                        )))]
                        let buf = inflate_to_vec(compressed, max_cap, DeflateWrapper::Zlib)
                            .or_else(|_| inflate_to_vec(compressed, max_cap, DeflateWrapper::Raw))
                            .map_err(|e| {
                                CodecError::Lerc(format!("LERC_DEFLATE outer inflate failed: {e}"))
                            })?;
                        Some(buf)
                    }
                    Compression::LercZstd => {
                        let max_cap = expected_bytes
                            .saturating_mul(2)
                            .clamp(65_536, MAX_DECODED_TILE_BYTES);
                        Some(
                            st.decompress_zstd_limited_vec(compressed, max_cap)
                                .map_err(|e| match e {
                                    CodecError::OutputLimitExceeded { .. } => CodecError::Lerc(
                                        "LERC_ZSTD payload exceeds tile size cap".into(),
                                    ),
                                    other => other,
                                })?,
                        )
                    }
                    _ => None,
                };
                let raw_slice = &mut st.scratch[..expected_bytes];
                let lerc_blob: &[u8] = unwrapped.as_deref().unwrap_or(compressed);
                // Pre-decode LERC1/LERC2 header dimension guard so a crafted tiny tile cannot
                // trigger a multi-hundred-MiB allocation inside `lerc_reader::decode_first`.
                if let Some((hdr_w, hdr_h, hdr_d)) = parse_lerc_header_dims(lerc_blob)
                    && (hdr_w == 0
                        || hdr_h == 0
                        || hdr_d == 0
                        || hdr_w > ifd.tile_width as usize
                        || hdr_h > tile_h as usize
                        || hdr_d > bands_in_tile)
                {
                    return Err(CodecError::Lerc(format!(
                        "LERC header dimensions {}x{}x{} exceed tile {}x{}x{}",
                        hdr_w, hdr_h, hdr_d, ifd.tile_width, tile_h, bands_in_tile
                    )));
                }
                let decoded = lerc_reader::decode_first(lerc_blob)
                    .map_err(|e| CodecError::Lerc(e.to_string()))?;
                let w = decoded.info.width as usize;
                let h = decoded.info.height as usize;
                let depth = decoded.info.depth as usize;
                if w == 0 || h == 0 || depth == 0 {
                    return Err(CodecError::Lerc("empty LERC block".into()));
                }
                // LibTIFF can store binary unassociated alpha in the LERC validity bitmap.
                let binary_alpha = ifd.sample_type == SampleType::Uint8
                    && ifd.planar_config == PlanarConfig::Chunky
                    && ifd.extra_samples == [2]
                    && depth + 1 == bands_in_tile;
                if w > ifd.tile_width as usize
                    || h > tile_h as usize
                    || (depth != bands_in_tile && !binary_alpha)
                {
                    return Err(CodecError::Lerc(format!(
                        "LERC shape {}x{}x{} does not match tile {}x{}x{}",
                        w, h, depth, ifd.tile_width, tile_h, bands_in_tile
                    )));
                }
                raw_slice.fill(0);
                let tile_w = ifd.tile_width as usize;
                let mask = decoded.mask.as_deref().filter(|_| apply_lerc_mask);
                #[inline(always)]
                fn copy_lerc_samples<T: Copy, const N: usize>(
                    raw: &mut [u8],
                    v: &[T],
                    mask: Option<&[u8]>,
                    dims: (usize, usize, usize, usize),
                    nodata: T,
                    to_le: impl Fn(T) -> [u8; N],
                ) {
                    let (w, h, tile_w, depth) = dims;
                    for row in 0..h {
                        for col in 0..w {
                            let src_px = row * w + col;
                            let dst_px = row * tile_w + col;
                            let masked =
                                mask.is_some_and(|m| m.get(src_px).copied().unwrap_or(1) == 0);
                            for b in 0..depth {
                                let val = if masked {
                                    nodata
                                } else {
                                    v[src_px * depth + b]
                                };
                                let di = (dst_px * depth + b) * N;
                                raw[di..di + N].copy_from_slice(&to_le(val));
                            }
                        }
                    }
                }
                let dims = (w, h, tile_w, depth);
                use lerc_core::PixelData;
                match (&decoded.pixels, ifd.sample_type) {
                    (PixelData::F32(v), SampleType::Float32) => {
                        copy_lerc_samples(raw_slice, v, mask, dims, f32::NAN, f32::to_le_bytes);
                    }
                    (PixelData::F64(v), SampleType::Float64) => {
                        copy_lerc_samples(raw_slice, v, mask, dims, f64::NAN, f64::to_le_bytes);
                    }
                    (PixelData::U8(v), SampleType::Uint8) if binary_alpha => {
                        // Alpha is a sample even in unmasked mode.
                        for row in 0..h {
                            for col in 0..w {
                                let px = row * w + col;
                                let dst = (row * tile_w + col) * bands_in_tile;
                                raw_slice[dst..dst + depth]
                                    .copy_from_slice(&v[px * depth..][..depth]);
                                let valid = decoded.mask.as_ref().is_none_or(|m| m[px] != 0);
                                raw_slice[dst + depth] = if valid { 255 } else { 0 };
                            }
                        }
                    }
                    (PixelData::U8(v), SampleType::Uint8) => {
                        copy_lerc_samples(
                            raw_slice,
                            v,
                            mask,
                            dims,
                            nodata.map_or(0, |n| n as u8),
                            u8::to_le_bytes,
                        );
                    }
                    (PixelData::I8(v), SampleType::Int8) => {
                        copy_lerc_samples(
                            raw_slice,
                            v,
                            mask,
                            dims,
                            nodata.map_or(0, |n| n as i8),
                            i8::to_le_bytes,
                        );
                    }
                    (PixelData::U16(v), SampleType::Uint16) => {
                        copy_lerc_samples(
                            raw_slice,
                            v,
                            mask,
                            dims,
                            nodata.map_or(0, |n| n as u16),
                            u16::to_le_bytes,
                        );
                    }
                    (PixelData::I16(v), SampleType::Int16) => {
                        copy_lerc_samples(
                            raw_slice,
                            v,
                            mask,
                            dims,
                            nodata.map_or(0, |n| n as i16),
                            i16::to_le_bytes,
                        );
                    }
                    (PixelData::U32(v), SampleType::Uint32) => {
                        copy_lerc_samples(
                            raw_slice,
                            v,
                            mask,
                            dims,
                            nodata.map_or(0, |n| n as u32),
                            u32::to_le_bytes,
                        );
                    }
                    (PixelData::I32(v), SampleType::Int32) => {
                        copy_lerc_samples(
                            raw_slice,
                            v,
                            mask,
                            dims,
                            nodata.map_or(0, |n| n as i32),
                            i32::to_le_bytes,
                        );
                    }
                    (other, st) => {
                        return Err(CodecError::Lerc(format!(
                            "LERC pixel type {:?} does not match TIFF sample type {:?}",
                            other.data_type(),
                            st
                        )));
                    }
                }
                // Preserve LERC per-pixel validity mask on integer dtypes even when no GDAL_NODATA
                // is configured (or nodata is out of range for the integer type).
                if !matches!(ifd.sample_type, SampleType::Float32 | SampleType::Float64)
                    && let Some(m) = mask
                    && m.contains(&0)
                {
                    let mut padded = vec![1u8; tile_w * tile_h as usize];
                    for row in 0..h {
                        for col in 0..w {
                            if m.get(row * w + col).copied().unwrap_or(1) == 0 {
                                padded[row * tile_w + col] = 0;
                            }
                        }
                    }
                    lerc_int_mask = Some((padded, depth));
                }
            }
            #[cfg(not(feature = "lerc"))]
            Compression::Lerc | Compression::LercDeflate | Compression::LercZstd => {
                return Err(CodecError::Unsupported(
                    "LERC decompression requires the `lerc` feature".into(),
                ));
            }
        }
        let raw_slice = &mut st.scratch[..expected_bytes];

        let (eff_byte_order, mut eff_predictor) = if matches!(
            ifd.compression,
            Compression::Lerc | Compression::LercDeflate | Compression::LercZstd
        ) {
            (ByteOrder::Little, Predictor::None)
        } else {
            (byte_order, ifd.predictor)
        };

        if convert_non_jpeg_ycbcr {
            if eff_predictor == Predictor::HorizontalInt {
                let row_bytes = (ifd.tile_width as usize) * bands_in_tile;
                for row in raw_slice.chunks_exact_mut(row_bytes) {
                    for i in bands_in_tile..row_bytes {
                        row[i] = row[i].wrapping_add(row[i - bands_in_tile]);
                    }
                }
                eff_predictor = Predictor::None;
            }
            ycbcr_to_rgb_u8_inplace(raw_slice, bands_in_tile, ifd.ycbcr);
        }

        let mut bands = reconstruct_bands(
            RawTileBuf::Mut(raw_slice),
            ifd,
            ReconstructBandsParams {
                preserve_components: mode == TileDecodeMode::Native,
                tile_h,
                bands_in_tile,
                byte_order: eff_byte_order,
                pred: eff_predictor,
                recon_nodata,
                recon_nodata_f64,
                recon_nodata_i64,
                recon_nodata_u64,
            },
        )?;

        apply_rgba_alpha_if_present(&mut bands, ifd, deferred_nodata, apply_alpha_mask);
        #[cfg(feature = "lerc")]
        let mut tile = DecodedTile { bands };
        #[cfg(not(feature = "lerc"))]
        let tile = DecodedTile { bands };
        // LERC's per-pixel validity bitmap is intrinsic codec validity (just like Float32/Float64
        // LERC NaN masking), not optional alpha masking, so always apply it even when chunky alpha
        // masking is deferred or handled by a sidecar.
        #[cfg(feature = "lerc")]
        if let Some((m, depth)) = lerc_int_mask {
            // Mask only stored components, leaving synthesized alpha at zero.
            for band in &mut tile.bands[..depth] {
                mask_band_where(band, m.len(), |i, _| m[i] == 0);
            }
        }
        #[cfg(not(feature = "lerc"))]
        let _ = apply_lerc_mask;
        Ok(tile)
    })
}

/// Convert interleaved 8-bit YCbCr (1x1 subsampling) into RGB in-place, preserving any trailing
/// extra channels (e.g. alpha) untouched. Uses TIFF 6.0 Section 21 / libtiff defaults
/// (`LumaRed=0.299`, `LumaGreen=0.587`, `LumaBlue=0.114`,
/// `ReferenceBlackWhite=[0,255,128,255,128,255]`) when `params` is `None`, or applies explicit
/// tags 529 (`YCbCrCoefficients`) and 532 (`ReferenceBlackWhite`) matching libtiff's
/// `TIFFYCbCrToRGBInit` (`Code2V` coding ranges 255 for Y and 127 for Cb/Cr).
#[inline]
fn ycbcr_to_rgb_u8_inplace(raw: &mut [u8], bands_in_tile: usize, params: Option<YCbCrParams>) {
    let Some(p) = params else {
        for px in raw.chunks_exact_mut(bands_in_tile) {
            let y = f64::from(px[0]);
            let cb = f64::from(px[1]) - 128.0;
            let cr = f64::from(px[2]) - 128.0;
            let r = (y + 1.402 * cr).round().clamp(0.0, 255.0) as u8;
            let g = (y - 0.344_136_286_201_022_14 * cb - 0.714_136_286_201_022_1 * cr)
                .round()
                .clamp(0.0, 255.0) as u8;
            let b = (y + 1.772 * cb).round().clamp(0.0, 255.0) as u8;
            px[0] = r;
            px[1] = g;
            px[2] = b;
        }
        return;
    };

    let rat = |(num, den): (u32, u32)| -> f64 {
        if den == 0 {
            0.0
        } else {
            f64::from(num) / f64::from(den)
        }
    };
    let luma_r = rat(p.coefficients[0]);
    let luma_g = rat(p.coefficients[1]);
    let luma_b = rat(p.coefficients[2]);
    let (d1, d2, d3, d4) = if luma_g > 0.0 {
        let d1 = 2.0 - 2.0 * luma_r;
        let d2 = d1 * luma_r / luma_g;
        let d3 = 2.0 - 2.0 * luma_b;
        let d4 = d3 * luma_b / luma_g;
        (d1, d2, d3, d4)
    } else {
        (
            1.402,
            0.714_136_286_201_022_1,
            1.772,
            0.344_136_286_201_022_14,
        )
    };
    let rb_y = rat(p.reference_black_white[0]);
    let rw_y = rat(p.reference_black_white[1]);
    let rb_cb = rat(p.reference_black_white[2]);
    let rw_cb = rat(p.reference_black_white[3]);
    let rb_cr = rat(p.reference_black_white[4]);
    let rw_cr = rat(p.reference_black_white[5]);
    let scale_y = if rw_y != rb_y {
        255.0 / (rw_y - rb_y)
    } else {
        1.0
    };
    let scale_cb = if rw_cb != rb_cb {
        127.0 / (rw_cb - rb_cb)
    } else {
        1.0
    };
    let scale_cr = if rw_cr != rb_cr {
        127.0 / (rw_cr - rb_cr)
    } else {
        1.0
    };

    for px in raw.chunks_exact_mut(bands_in_tile) {
        let y = (f64::from(px[0]) - rb_y) * scale_y;
        let cb = (f64::from(px[1]) - rb_cb) * scale_cb;
        let cr = (f64::from(px[2]) - rb_cr) * scale_cr;
        let r = (y + d1 * cr).round().clamp(0.0, 255.0) as u8;
        let g = (y - d4 * cb - d2 * cr).round().clamp(0.0, 255.0) as u8;
        let b = (y + d3 * cb).round().clamp(0.0, 255.0) as u8;
        px[0] = r;
        px[1] = g;
        px[2] = b;
    }
}

/// Return the 0-based alpha channel index from `ExtraSamples` (tag 338 = 1 or 2), supporting
/// both 2-band Gray+Alpha (`samples_per_pixel == 2`) and 4-band RGBA (`samples_per_pixel >= 4`).
pub fn alpha_channel_index(samples_per_pixel: usize, extra_samples: &[u16]) -> Option<usize> {
    alpha_channel(samples_per_pixel, extra_samples).map(|(index, _)| index)
}

/// TIFF association of color samples with the selected alpha channel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlphaKind {
    Associated,
    Unassociated,
}

/// Select the first declared alpha channel, skipping unspecified extra bands.
pub fn alpha_channel(
    samples_per_pixel: usize,
    extra_samples: &[u16],
) -> Option<(usize, AlphaKind)> {
    if samples_per_pixel < 2 || extra_samples.is_empty() || extra_samples.len() >= samples_per_pixel
    {
        return None;
    }
    let pos = extra_samples.iter().position(|&v| v == 1 || v == 2)?;
    let base_samples = samples_per_pixel - extra_samples.len();
    let kind = if extra_samples[pos] == 2 {
        AlphaKind::Unassociated
    } else {
        AlphaKind::Associated
    };
    Some((base_samples + pos, kind))
}

/// If a chunky multi-band tile carries an alpha channel via `ExtraSamples` (tag 338 = 1 or 2,
/// e.g. 2-band Gray+Alpha or 4-band RGBA), mask transparent pixels (`alpha == 0`) to `f32::NAN`
/// in the color bands and recompute their `BlockStats` so every downstream kernel renders alpha
/// identically to TiTiler.
/// Parse `(width, height, depth)` directly from a LERC1 (`CntZImage`) or LERC2 (`Lerc2 `) header
/// before calling `lerc_reader::decode_first`, preventing crafted tiny tiles from triggering
/// multi-hundred-MiB allocations.
#[cfg(feature = "lerc")]
fn parse_lerc_header_dims(blob: &[u8]) -> Option<(usize, usize, usize)> {
    if blob.len() >= 10 && blob.starts_with(b"Lerc2 ") {
        let version = i32::from_le_bytes([blob[6], blob[7], blob[8], blob[9]]);
        if !(1..=6).contains(&version) {
            return None;
        }
        let (h_off, w_off, d_off) = if version <= 2 {
            if blob.len() < 18 {
                return None;
            }
            (10usize, 14usize, None)
        } else if version == 3 {
            if blob.len() < 22 {
                return None;
            }
            (14usize, 18usize, None)
        } else {
            if blob.len() < 26 {
                return None;
            }
            (14usize, 18usize, Some(22usize))
        };
        let h = u32::from_le_bytes([
            blob[h_off],
            blob[h_off + 1],
            blob[h_off + 2],
            blob[h_off + 3],
        ]) as usize;
        let w = u32::from_le_bytes([
            blob[w_off],
            blob[w_off + 1],
            blob[w_off + 2],
            blob[w_off + 3],
        ]) as usize;
        let d = d_off
            .map(|o| u32::from_le_bytes([blob[o], blob[o + 1], blob[o + 2], blob[o + 3]]) as usize)
            .unwrap_or(1);
        return Some((w, h, d));
    }
    if blob.len() >= 26 && blob.starts_with(b"CntZImage") {
        let h = u32::from_le_bytes([blob[18], blob[19], blob[20], blob[21]]) as usize;
        let w = u32::from_le_bytes([blob[22], blob[23], blob[24], blob[25]]) as usize;
        return Some((w, h, 1));
    }
    None
}

#[inline]
fn opaque_stats<T: Copy + Ord>(
    mut iter: impl Iterator<Item = T>,
    to_f32: impl Fn(T) -> f32,
) -> BlockStats {
    let Some(first) = iter.next() else {
        return BlockStats {
            all_nodata: true,
            no_nodata: true,
            min: f32::NAN,
            max: f32::NAN,
        };
    };
    let (mn, mx) = iter.fold((first, first), |(mn, mx), v| (mn.min(v), mx.max(v)));
    BlockStats {
        all_nodata: false,
        no_nodata: true,
        min: to_f32(mn),
        max: to_f32(mx),
    }
}

fn alpha_is_all_opaque(alpha: &DecodedBand) -> bool {
    if alpha.stats.no_nodata && alpha.stats.min > 0.0 {
        return true;
    }
    (0..alpha.data.len()).all(|i| alpha.data.get_f64(i) > 0.0)
}

fn apply_rgba_alpha_if_present(
    bands: &mut [DecodedBand],
    ifd: &BlockLayout,
    deferred_color_nodata: Option<f64>,
    apply_alpha_mask: bool,
) {
    if ifd.planar_config != PlanarConfig::Chunky {
        return;
    }
    let Some((alpha_idx, alpha_kind)) = alpha_channel(bands.len(), &ifd.extra_samples) else {
        return;
    };
    // Clear any GDAL_NODATA metadata accidentally attached to a U8/U16 alpha band so e.g.
    // GDAL_NODATA=255 does not treat opaque alpha=255 as NaN.
    let cleared_stats = match &mut bands[alpha_idx].data {
        BandData::U8 { data, nodata } if nodata.is_some() => {
            *nodata = None;
            Some(opaque_stats(data.iter().copied(), |v| v as f32))
        }
        BandData::U16 { data, nodata } if nodata.is_some() => {
            *nodata = None;
            Some(opaque_stats(data.iter().copied(), |v| v as f32))
        }
        BandData::RgbU8Channel {
            rgb,
            channel,
            nodata,
        } if nodata.is_some() => {
            *nodata = None;
            let ch = *channel as usize;
            Some(opaque_stats(
                rgb.as_chunks::<3>().0.iter().map(|px| px[ch]),
                |v| v as f32,
            ))
        }
        BandData::I64 { data, nodata, .. } if nodata.is_some() => {
            *nodata = None;
            Some(opaque_stats(data.iter().copied(), |v| {
                (v as f32).clamp(f32::MIN, f32::MAX)
            }))
        }
        BandData::U64 { data, nodata, .. } if nodata.is_some() => {
            *nodata = None;
            Some(opaque_stats(data.iter().copied(), |v| {
                (v as f32).clamp(f32::MIN, f32::MAX)
            }))
        }
        _ => None,
    };
    if let Some(stats) = cleared_stats {
        bands[alpha_idx].stats = stats;
    }

    // Apply deferred GDAL_NODATA to non-alpha color bands only, using the same per-dtype
    // nodata rule as `predictor::reconstruct_*` (binary16 quantization for Float16; real/imag
    // matching for Complex bands rather than amplitude comparison).
    if let Some(nd_f64) = deferred_color_nodata {
        let nd_f32 = if ifd.sample_type == SampleType::Float16 {
            if nd_f64.is_nan() {
                f32::NAN
            } else {
                quantize_f16_nodata(nd_f64 as f32)
            }
        } else {
            nd_f64 as f32
        };
        for (idx, b) in bands.iter_mut().enumerate() {
            if idx == alpha_idx {
                continue;
            }
            match &mut b.data {
                BandData::ComplexF32 { re, im } => {
                    let finite_nd = (!nd_f64.is_nan()).then_some(nd_f64 as f32);
                    let mut any_valid = false;
                    let mut any_nodata = false;
                    let mut min_amp = f32::INFINITY;
                    let mut max_amp = f32::NEG_INFINITY;
                    for (r, i) in re.iter_mut().zip(im.iter_mut()) {
                        let (nr, ni) = predictor::check_complex_f32(
                            *r,
                            *i,
                            finite_nd,
                            &mut any_valid,
                            &mut any_nodata,
                            &mut min_amp,
                            &mut max_amp,
                        );
                        *r = nr;
                        *i = ni;
                    }
                    b.stats = predictor::finalize_stats(any_valid, any_nodata, min_amp, max_amp);
                }
                BandData::ComplexF64 { re, im } => {
                    let finite_nd = (!nd_f64.is_nan()).then_some(nd_f64);
                    let mut any_valid = false;
                    let mut any_nodata = false;
                    let mut min_amp = f64::INFINITY;
                    let mut max_amp = f64::NEG_INFINITY;
                    for (r, i) in re.iter_mut().zip(im.iter_mut()) {
                        let (nr, ni) = predictor::check_complex_f64(
                            *r,
                            *i,
                            finite_nd,
                            &mut any_valid,
                            &mut any_nodata,
                            &mut min_amp,
                            &mut max_amp,
                        );
                        *r = nr;
                        *i = ni;
                    }
                    b.stats = predictor::finalize_stats(
                        any_valid,
                        any_nodata,
                        predictor::clamp_f64_stat(min_amp),
                        predictor::clamp_f64_stat(max_amp),
                    );
                }
                _ => {
                    let is_f64 = matches!(b.data, BandData::F64(_));
                    let nd_cmp = if is_f64 { nd_f64 } else { f64::from(nd_f32) };
                    let limit = b.data.len();
                    mask_band_where(b, limit, |_, v| !nd_cmp.is_nan() && v == nd_cmp);
                }
            }
        }
    }

    // #3100: Associated alpha (ExtraSamples=1) is a color encoding on the `base_samples` color
    // channels, not masking — unpremultiply unconditionally (even under `IgnoreAlpha` / `Unmasked`),
    // and never touch unrelated extra bands (e.g. RGB+NIR+Alpha).
    let needs_unpremul = alpha_kind == AlphaKind::Associated;
    let base_samples = bands.len().saturating_sub(ifd.extra_samples.len());
    if !needs_unpremul && (!apply_alpha_mask || alpha_is_all_opaque(&bands[alpha_idx])) {
        return;
    }
    let (before, rest) = bands.split_at_mut(alpha_idx);
    let Some((alpha_band, after)) = rest.split_first_mut() else {
        return;
    };
    if needs_unpremul {
        for b in before.iter_mut().take(base_samples) {
            unpremultiply_associated_alpha_band(b, &alpha_band.data, ifd.sample_type);
        }
    }
    if apply_alpha_mask && !alpha_is_all_opaque(alpha_band) {
        for b in before.iter_mut().chain(after.iter_mut()) {
            apply_alpha_data_to_band(b, &alpha_band.data);
        }
    }
}

/// Convert premultiplied (`ExtraSamples=1`) color samples to straight RGB/gray (#3100).
/// Leaves fully opaque (`alpha == alpha_max`) and fully transparent (`alpha == 0`) pixels untouched.
/// When a `U8`/`U16` band carries an explicit `nodata` sentinel, promotes to `F32` before
/// unpremultiplying so valid straight samples can never collide with the packed nodata sentinel.
fn unpremultiply_associated_alpha_band(
    band: &mut DecodedBand,
    alpha: &BandData,
    sample_type: SampleType,
) {
    let alpha_max = match sample_type {
        SampleType::Uint8 => 255.0_f64,
        SampleType::Uint12 => 4095.0_f64,
        SampleType::Uint16 => 65535.0_f64,
        SampleType::Float16 | SampleType::Float32 | SampleType::Float64 => 1.0_f64,
        _ => return,
    };
    let n = band.data.len().min(alpha.len());
    let has_partial = (0..n).any(|i| {
        let a = alpha.get_f64(i);
        a.is_finite() && a > 0.0 && a < alpha_max
    });
    if !has_partial {
        return;
    }
    let mut any_valid = false;
    let mut any_nodata = false;
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    let mut observe = |v: f32| {
        if v.is_finite() {
            any_valid = true;
            min = min.min(v);
            max = max.max(v);
        } else {
            any_nodata = true;
        }
    };
    match &mut band.data {
        BandData::U8 { data, nodata: None } => {
            for (i, px) in data.iter_mut().enumerate() {
                if i < n {
                    let a = alpha.get_f64(i);
                    if a.is_finite() && a > 0.0 && a < alpha_max {
                        *px = ((f64::from(*px) * alpha_max / a)
                            .round()
                            .clamp(0.0, alpha_max)) as u8;
                    }
                }
                observe(f32::from(*px));
            }
        }
        BandData::U16 { data, nodata: None } => {
            for (i, px) in data.iter_mut().enumerate() {
                if i < n {
                    let a = alpha.get_f64(i);
                    if a.is_finite() && a > 0.0 && a < alpha_max {
                        *px = ((f64::from(*px) * alpha_max / a)
                            .round()
                            .clamp(0.0, alpha_max)) as u16;
                    }
                }
                observe(f32::from(*px));
            }
        }
        BandData::F32(slab) => {
            for (i, px) in slab.as_mut_slice().iter_mut().enumerate() {
                if i < n && px.is_finite() {
                    let a = alpha.get_f64(i);
                    if a.is_finite() && a > 0.0 && a < alpha_max {
                        *px = (f64::from(*px) * alpha_max / a) as f32;
                    }
                }
                observe(*px);
            }
        }
        BandData::F64(data) => {
            for (i, px) in data.iter_mut().enumerate() {
                if i < n && px.is_finite() {
                    let a = alpha.get_f64(i);
                    if a.is_finite() && a > 0.0 && a < alpha_max {
                        *px = *px * alpha_max / a;
                    }
                }
                observe(predictor::clamp_f64_stat(*px));
            }
        }
        _ => {
            let slab = band.data.make_f32_mut();
            for (i, px) in slab.iter_mut().enumerate() {
                if i < n && px.is_finite() {
                    let a = alpha.get_f64(i);
                    if a.is_finite() && a > 0.0 && a < alpha_max {
                        *px = (f64::from(*px) * alpha_max / a)
                            .round()
                            .clamp(0.0, alpha_max) as f32;
                    }
                }
                observe(*px);
            }
        }
    }
    band.stats = predictor::finalize_stats(any_valid, any_nodata, min, max);
}

enum RawTileBuf<'a> {
    Shared(&'a [u8]),
    Mut(&'a mut [u8]),
}

impl RawTileBuf<'_> {
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Shared(s) => s,
            Self::Mut(s) => s,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct ReconstructBandsParams {
    preserve_components: bool,
    tile_h: u32,
    bands_in_tile: usize,
    byte_order: ByteOrder,
    pred: Predictor,
    recon_nodata: Option<f32>,
    recon_nodata_f64: Option<f64>,
    recon_nodata_i64: Option<i64>,
    recon_nodata_u64: Option<u64>,
}

fn validate_predictor_for_sample_type(
    pred: Predictor,
    sample_type: SampleType,
) -> Result<(), CodecError> {
    if pred.is_supported_for(sample_type) {
        Ok(())
    } else {
        Err(CodecError::Unsupported(format!(
            "unsupported TIFF predictor {} ({}) for sample type {}",
            pred.tiff_code(),
            pred.name(),
            sample_type_label(sample_type),
        )))
    }
}

fn reconstruct_bands(
    raw: RawTileBuf<'_>,
    ifd: &BlockLayout,
    params: ReconstructBandsParams,
) -> Result<Vec<DecodedBand>, CodecError> {
    let ReconstructBandsParams {
        preserve_components,
        tile_h,
        bands_in_tile,
        byte_order,
        pred,
        recon_nodata,
        recon_nodata_f64,
        recon_nodata_i64,
        recon_nodata_u64,
    } = params;
    validate_predictor_for_sample_type(pred, ifd.sample_type)?;
    let tile = predictor::ReconstructTileSpec {
        tile_w: ifd.tile_width,
        tile_h,
        bands_in_tile,
        byte_order,
    };
    let horiz = pred == Predictor::HorizontalInt;
    match (ifd.sample_type, pred, raw) {
        (SampleType::Float32, Predictor::None, r) => predictor::reconstruct_predictor1(
            r.as_slice(),
            ifd.tile_width,
            tile_h,
            bands_in_tile,
            byte_order,
            recon_nodata,
        ),
        (SampleType::Float32, Predictor::HorizontalInt, r) => predictor::reconstruct_predictor2(
            r.as_slice(),
            ifd.tile_width,
            tile_h,
            bands_in_tile,
            byte_order,
            recon_nodata,
        ),
        (SampleType::Float32, Predictor::FloatingPoint, RawTileBuf::Mut(r)) => {
            predictor::reconstruct_predictor3(
                r,
                ifd.tile_width,
                tile_h,
                bands_in_tile,
                recon_nodata,
            )
        }
        (SampleType::Float32, Predictor::FloatingPoint, RawTileBuf::Shared(_)) => {
            unreachable!("Predictor::FloatingPoint always uses scratch buffer")
        }
        (SampleType::Uint16, _, r) => predictor::reconstruct_u16(
            r.as_slice(),
            ifd.tile_width,
            tile_h,
            bands_in_tile,
            byte_order,
            horiz,
            recon_nodata,
        ),
        (SampleType::Int16, _, r) => predictor::reconstruct_i16(
            r.as_slice(),
            ifd.tile_width,
            tile_h,
            bands_in_tile,
            byte_order,
            horiz,
            recon_nodata,
        ),
        (SampleType::Uint8, _, r) => predictor::reconstruct_u8(
            r.as_slice(),
            ifd.tile_width,
            tile_h,
            bands_in_tile,
            horiz,
            recon_nodata,
        ),
        (SampleType::Int8, _, r) => predictor::reconstruct_i8(
            r.as_slice(),
            ifd.tile_width,
            tile_h,
            bands_in_tile,
            horiz,
            recon_nodata,
        ),
        (SampleType::Uint32, _, r) => {
            predictor::reconstruct_int32(r.as_slice(), tile, false, horiz, recon_nodata_f64)
        }
        (SampleType::Int32, _, r) => {
            predictor::reconstruct_int32(r.as_slice(), tile, true, horiz, recon_nodata_f64)
        }
        (SampleType::Uint1, _, r) => predictor::reconstruct_subbyte(
            r.as_slice(),
            ifd.tile_width,
            tile_h,
            bands_in_tile,
            1,
            recon_nodata,
        ),
        (SampleType::Uint4, _, r) => predictor::reconstruct_subbyte(
            r.as_slice(),
            ifd.tile_width,
            tile_h,
            bands_in_tile,
            4,
            recon_nodata,
        ),
        (SampleType::Uint12, _, r) => predictor::reconstruct_uint12(
            r.as_slice(),
            ifd.tile_width,
            tile_h,
            bands_in_tile,
            recon_nodata,
        ),
        (SampleType::Uint64, _, r) => predictor::reconstruct_int64_exact(
            r.as_slice(),
            tile,
            false,
            horiz,
            None,
            recon_nodata_u64,
        ),
        (SampleType::Int64, _, r) => predictor::reconstruct_int64_exact(
            r.as_slice(),
            tile,
            true,
            horiz,
            recon_nodata_i64,
            None,
        ),
        (SampleType::Float16, Predictor::None, r) => predictor::reconstruct_f16_uncompressed(
            r.as_slice(),
            ifd.tile_width,
            tile_h,
            bands_in_tile,
            byte_order,
            recon_nodata,
        ),
        (SampleType::Float16, p, RawTileBuf::Mut(r)) => predictor::reconstruct_f16(
            r,
            ifd.tile_width,
            tile_h,
            bands_in_tile,
            byte_order,
            p,
            recon_nodata,
        ),
        (SampleType::Float16, _, RawTileBuf::Shared(_)) => {
            unreachable!("Float16 with predictor always uses scratch buffer")
        }
        (SampleType::Float64, Predictor::None, r) => predictor::reconstruct_f64_uncompressed(
            r.as_slice(),
            ifd.tile_width,
            tile_h,
            bands_in_tile,
            byte_order,
            recon_nodata_f64,
        ),
        (SampleType::Float64, p, RawTileBuf::Mut(r)) => predictor::reconstruct_f64(
            r,
            ifd.tile_width,
            tile_h,
            bands_in_tile,
            byte_order,
            p,
            recon_nodata_f64,
        ),
        (SampleType::Float64, _, RawTileBuf::Shared(_)) => {
            unreachable!("Float64 with predictor always uses scratch buffer")
        }
        (SampleType::CInt16, _, r) => {
            predictor::reconstruct_complex_int(r.as_slice(), tile, false, horiz, recon_nodata_f64)
        }
        (SampleType::CInt32, _, r) => {
            predictor::reconstruct_complex_int(r.as_slice(), tile, true, horiz, recon_nodata_f64)
        }
        (SampleType::CFloat32 | SampleType::CFloat64, p, r) => {
            let (raw, raw_mut) = match r {
                RawTileBuf::Mut(buf) if p == Predictor::FloatingPoint => (&[][..], Some(buf)),
                _ => (r.as_slice(), None),
            };
            predictor::reconstruct_complex_float_impl(
                raw,
                raw_mut,
                tile,
                ifd.sample_type == SampleType::CFloat64,
                p,
                recon_nodata_f64,
                preserve_components,
            )
        }
        (SampleType::Bool, _, _) => {
            unreachable!("TIFF IFDs never produce Bool sample types")
        }
    }
}

#[inline(always)]
fn mask_scan<T: Copy + PartialOrd>(
    n: usize,
    init_min: T,
    init_max: T,
    to_stat_f32: impl Fn(T) -> f32,
    mut step: impl FnMut(usize) -> Option<T>,
) -> BlockStats {
    let (mut all_nd, mut no_nd, mut mn, mut mx) = (true, true, init_min, init_max);
    for i in 0..n {
        if let Some(v) = step(i) {
            all_nd = false;
            if v < mn {
                mn = v;
            }
            if v > mx {
                mx = v;
            }
        } else {
            no_nd = false;
        }
    }
    BlockStats {
        all_nodata: all_nd,
        no_nodata: no_nd,
        min: if all_nd { f32::NAN } else { to_stat_f32(mn) },
        max: if all_nd { f32::NAN } else { to_stat_f32(mx) },
    }
}

/// Mask pixels in `b` where `is_masked(i, value)` returns `true` (setting them to `NaN`)
/// and recompute `b.stats` in a single pass across all `BandData` storage variants.
fn mask_band_where(
    b: &mut DecodedBand,
    limit: usize,
    mut is_masked: impl FnMut(usize, f64) -> bool,
) {
    let clamp_f64 = |v: f64| (v as f32).clamp(f32::MIN, f32::MAX);
    b.stats = match &mut b.data {
        BandData::ComplexF32 { re, im } => mask_scan(
            re.len().min(limit),
            f32::INFINITY,
            f32::NEG_INFINITY,
            |v| v,
            |i| {
                let (r, im_v) = (re[i], im[i]);
                if r.is_finite() && im_v.is_finite() {
                    let amp = r.hypot(im_v);
                    if !is_masked(i, f64::from(amp)) {
                        return Some(amp);
                    }
                }
                re[i] = f32::NAN;
                im[i] = f32::NAN;
                None
            },
        ),
        BandData::ComplexF64 { re, im } => mask_scan(
            re.len().min(limit),
            f64::INFINITY,
            f64::NEG_INFINITY,
            clamp_f64,
            |i| {
                let (r, im_v) = (re[i], im[i]);
                if r.is_finite() && im_v.is_finite() {
                    let amp = r.hypot(im_v);
                    if !is_masked(i, amp) {
                        return Some(amp);
                    }
                }
                re[i] = f64::NAN;
                im[i] = f64::NAN;
                None
            },
        ),
        BandData::I64 {
            data,
            nodata,
            valid,
        } => {
            let mask_buf = valid.get_or_insert_with(|| vec![1u8; data.len()].into_boxed_slice());
            mask_scan(
                data.len().min(limit),
                i64::MAX,
                i64::MIN,
                |v| (v as f32).clamp(f32::MIN, f32::MAX),
                |i| {
                    let v = data[i];
                    if mask_buf[i] == 0 || *nodata == Some(v) || is_masked(i, v as f64) {
                        mask_buf[i] = 0;
                        None
                    } else {
                        Some(v)
                    }
                },
            )
        }
        BandData::U64 {
            data,
            nodata,
            valid,
        } => {
            let mask_buf = valid.get_or_insert_with(|| vec![1u8; data.len()].into_boxed_slice());
            mask_scan(
                data.len().min(limit),
                u64::MAX,
                u64::MIN,
                |v| (v as f32).clamp(f32::MIN, f32::MAX),
                |i| {
                    let v = data[i];
                    if mask_buf[i] == 0 || *nodata == Some(v) || is_masked(i, v as f64) {
                        mask_buf[i] = 0;
                        None
                    } else {
                        Some(v)
                    }
                },
            )
        }
        BandData::F64(slice) => mask_scan(
            slice.len().min(limit),
            f64::INFINITY,
            f64::NEG_INFINITY,
            clamp_f64,
            |i| {
                let v = slice[i];
                if v.is_nan() || is_masked(i, v) {
                    slice[i] = f64::NAN;
                    None
                } else {
                    Some(v)
                }
            },
        ),
        _ => {
            let slice = b.data.make_f32_mut();
            mask_scan(
                slice.len().min(limit),
                f32::INFINITY,
                f32::NEG_INFINITY,
                |v| v,
                |i| {
                    let v = slice[i];
                    if v.is_nan() || is_masked(i, f64::from(v)) {
                        slice[i] = f32::NAN;
                        None
                    } else {
                        Some(v)
                    }
                },
            )
        }
    };
}

/// Unpremultiply associated alpha (`ExtraSamples=1`) on a single-plane decoded tile
/// (used for `PlanarConfig::Planar` COGs when the plane belongs to the base color channels).
pub fn unpremultiply_alpha_band_on_tile(
    tile: &mut DecodedTile,
    alpha: &DecodedBand,
    sample_type: SampleType,
) {
    for b in &mut tile.bands {
        unpremultiply_associated_alpha_band(b, &alpha.data, sample_type);
    }
}

/// Mask transparent pixels (`alpha == 0` or `NaN`) to `f32::NAN` in a single-band decoded tile
/// (used for `PlanarConfig::Planar` Gray+Alpha / RGBA COGs where the alpha channel lives in a separate plane).
pub fn apply_alpha_band_to_tile(tile: &mut DecodedTile, alpha: &DecodedBand) {
    if alpha_is_all_opaque(alpha) {
        return;
    }
    for b in &mut tile.bands {
        apply_alpha_data_to_band(b, &alpha.data);
    }
}

fn apply_alpha_data_to_band(b: &mut DecodedBand, alpha: &BandData) {
    mask_band_where(b, alpha.len(), |i, _| {
        let a = alpha.get_f64(i);
        a <= 0.0 || a.is_nan()
    });
}

/// Decompress a 1-bit (packed MSB-first per row) or 8-bit internal transparency mask tile
/// (`NewSubfileType & 4 != 0`) into a `tile_width * tile_height` byte mask (`0` = transparent, `255` = opaque).
pub fn decode_mask_tile(compressed: &[u8], mask: &MaskBlockLayout) -> Result<Vec<u8>, CodecError> {
    decode_mask_tile_rows(compressed, mask, mask.tile_height)
}

/// Decompress a 1-bit or 8-bit internal transparency mask tile or strip with an explicit row count
/// `actual_rows` (which is `< mask.tile_height` for the final partial strip of a stripped mask IFD).
pub fn decode_mask_tile_rows(
    compressed: &[u8],
    mask: &MaskBlockLayout,
    actual_rows: u32,
) -> Result<Vec<u8>, CodecError> {
    let mask_sample_type = if mask.bits_per_sample == 1 {
        SampleType::Uint1
    } else {
        SampleType::Uint8
    };
    validate_predictor_for_sample_type(mask.predictor, mask_sample_type)?;
    let w = mask.tile_width as usize;
    let h = actual_rows.min(mask.tile_height).max(1) as usize;
    // Enforce MAX_DECODED_TILE_BYTES on the unpacked output pixel count (1 byte/px),
    // not just packed 1-bit row_bytes (which would allow 8x larger 1 GiB allocations).
    let unpacked_bytes = w
        .checked_mul(h)
        .filter(|&px| px > 0 && px <= MAX_DECODED_TILE_BYTES)
        .ok_or(CodecError::SizeMismatch {
            expected: MAX_DECODED_TILE_BYTES,
            got: compressed.len(),
        })?;
    let row_bytes = if mask.bits_per_sample == 1 {
        w.div_ceil(8)
    } else {
        w
    };
    let expected = row_bytes
        .checked_mul(h)
        .filter(|&b| b > 0 && b <= unpacked_bytes)
        .ok_or(CodecError::SizeMismatch {
            expected: MAX_DECODED_TILE_BYTES,
            got: compressed.len(),
        })?;

    if mask.bits_per_sample == 1 {
        CODEC_STATE.with(|cell| {
            let mut guard = cell.borrow_mut();
            let st_guard = ScratchShrinkGuard(&mut guard);
            let st = &mut *st_guard.0;
            st.decompress_block_into_scratch(
                mask.compression,
                compressed,
                expected,
                h < mask.tile_height as usize,
            )?;
            let packed = &st.scratch[..expected];
            if w.is_multiple_of(8) && packed.iter().all(|&b| b == 0xFF) {
                return Ok(vec![255u8; w * h]);
            }
            let mut out = vec![0u8; w * h];
            for r in 0..h {
                let src_row = &packed[r * row_bytes..(r + 1) * row_bytes];
                let dst_row = &mut out[r * w..(r + 1) * w];
                for c in 0..w {
                    let bit = (src_row[c >> 3] >> (7 - (c & 7))) & 1;
                    dst_row[c] = if bit != 0 { 255 } else { 0 };
                }
            }
            Ok(out)
        })
    } else {
        let mut out = vec![0u8; expected];
        CODEC_STATE.with(|cell| {
            cell.borrow_mut().decompress_block_into(
                mask.compression,
                compressed,
                &mut out,
                h < mask.tile_height as usize,
            )
        })?;
        if mask.predictor == Predictor::HorizontalInt {
            for r in 0..h {
                let row = &mut out[r * w..(r + 1) * w];
                let mut acc = 0u8;
                for px in row.iter_mut() {
                    acc = acc.wrapping_add(*px);
                    *px = acc;
                }
            }
        }
        Ok(out)
    }
}

/// Apply an unpacked `0`/`255` transparency mask to every band of a `DecodedTile`,
/// setting masked pixels to `f32::NAN` and updating `BlockStats`.
pub fn apply_mask_to_tile(tile: &mut DecodedTile, mask: &[u8]) {
    if mask.iter().all(|&m| m != 0) {
        return;
    }
    for b in &mut tile.bands {
        mask_band_where(b, mask.len(), |i, _| mask[i] == 0);
    }
}

#[cfg(test)]
mod tests;
