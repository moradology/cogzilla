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
pub mod layout;
pub mod lzw;
pub mod png;
pub mod predictor;
pub mod unshuffle;
pub mod varint;

use std::cell::RefCell;

use cogzilla_raster::SampleType;
use thiserror::Error;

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
    /// Zstandard frame (compression requires the `c-codecs` feature on non-`wasm32` targets).
    Zstd,
    /// RFC 7932 Brotli stream.
    Brotli,
}

impl CompressionCodec {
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
            Self::Brotli => {
                #[cfg(feature = "brotli")]
                {
                    use std::io::Write;
                    let quality = level.clamp(0, 11) as u32;
                    let mut out = Vec::with_capacity(data.len() / 2);
                    {
                        let mut writer = brotli::CompressorWriter::new(&mut out, 4096, quality, 22);
                        writer
                            .write_all(data)
                            .map_err(|e| CodecError::Brotli(format!("brotli compress error: {e}")))?;
                    }
                    Ok(out)
                }
                #[cfg(not(feature = "brotli"))]
                {
                    let _ = (data, level);
                    Err(CodecError::Unsupported(
                        "brotli compression requires the `brotli` feature".into(),
                    ))
                }
            }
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
    validate_deflate_header(src, wrapper)?;
    let max_initial = src.len().saturating_mul(16).max(65_536);
    let hint = if matches!(wrapper, DeflateWrapper::Gzip) {
        u32::from_le_bytes([
            src[src.len() - 4],
            src[src.len() - 3],
            src[src.len() - 2],
            src[src.len() - 1],
        ]) as usize
    } else {
        src.len().saturating_mul(4)
    };
    let min_cap = 4096usize.min(max_bytes);
    let mut cap = hint
        .min(max_initial)
        .max(src.len().saturating_mul(2))
        .clamp(min_cap, max_bytes);
    loop {
        let mut out = vec![0u8; cap];
        let res = CODEC_STATE.with(|cell| {
            let mut state = cell.borrow_mut();
            match wrapper {
                DeflateWrapper::Gzip => state.deflate.gzip_decompress(src, &mut out),
                DeflateWrapper::Zlib => state.deflate.zlib_decompress(src, &mut out),
                DeflateWrapper::Raw => state.deflate.deflate_decompress(src, &mut out),
            }
        });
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

#[cfg(all(
    feature = "deflate",
    not(all(feature = "c-codecs", not(target_arch = "wasm32")))
))]
fn decompress_deflate_capped(
    src: &[u8],
    max_bytes: usize,
    wrapper: DeflateWrapper,
) -> Result<Vec<u8>, CodecError> {
    use std::io::Read;
    validate_deflate_header(src, wrapper)?;
    let mut out = Vec::with_capacity(src.len().min(max_bytes));
    let mut buf = [0u8; 8192];
    let mut read_capped = |reader: &mut dyn Read| -> Result<(), CodecError> {
        loop {
            let n = reader.read(&mut buf).map_err(|e| {
                CodecError::Deflate(format!("flate2 {} error: {e}", wrapper.label()))
            })?;
            if n == 0 {
                return Ok(());
            }
            if out.len().saturating_add(n) > max_bytes {
                return Err(CodecError::SizeMismatch {
                    expected: max_bytes,
                    got: out.len().saturating_add(n),
                });
            }
            out.extend_from_slice(&buf[..n]);
        }
    };
    match wrapper {
        DeflateWrapper::Gzip => {
            let mut dec = flate2::read::GzDecoder::new(src);
            read_capped(&mut dec)?;
        }
        DeflateWrapper::Zlib => {
            let mut dec = flate2::read::ZlibDecoder::new(src);
            read_capped(&mut dec)?;
        }
        DeflateWrapper::Raw => {
            let mut dec = flate2::read::DeflateDecoder::new(src);
            read_capped(&mut dec)?;
        }
    }
    Ok(out)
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
#[cfg(all(feature = "deflate", feature = "c-codecs", not(target_arch = "wasm32")))]
pub fn compress_gzip(input: &[u8]) -> Result<Vec<u8>, CodecError> {
    let mut compressor = libdeflater::Compressor::new(libdeflater::CompressionLvl::default());
    let max_sz = compressor.gzip_compress_bound(input.len());
    let mut out = vec![0u8; max_sz];
    let n = compressor
        .gzip_compress(input, &mut out)
        .map_err(|e| CodecError::Deflate(format!("gzip compress error: {e}")))?;
    out.truncate(n);
    Ok(out)
}

#[cfg(all(
    feature = "deflate",
    not(all(feature = "c-codecs", not(target_arch = "wasm32")))
))]
pub fn compress_gzip(input: &[u8]) -> Result<Vec<u8>, CodecError> {
    use std::io::Write;
    let mut enc = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    enc.write_all(input)
        .map_err(|e| CodecError::Deflate(format!("gzip compress error: {e}")))?;
    enc.finish()
        .map_err(|e| CodecError::Deflate(format!("gzip compress finish error: {e}")))
}

#[cfg(not(feature = "deflate"))]
pub fn compress_gzip(_input: &[u8]) -> Result<Vec<u8>, CodecError> {
    Err(CodecError::Unsupported(
        "gzip compression requires the `deflate` feature".into(),
    ))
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
            let comp = st
                .deflate_enc
                .get_or_insert_with(|| libdeflater::Compressor::new(libdeflater::CompressionLvl::default()));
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

/// Compress a byte slice into a Brotli stream (RFC 7932) at fast HTTP quality (level 4, lgwin 22).
#[cfg(feature = "brotli")]
pub fn compress_brotli(input: &[u8]) -> Result<Vec<u8>, CodecError> {
    use std::io::Write;
    let mut out = Vec::with_capacity(input.len() / 2);
    {
        let mut writer = brotli::CompressorWriter::new(&mut out, 4096, 4, 22);
        writer
            .write_all(input)
            .map_err(|e| CodecError::Brotli(format!("brotli compress error: {e}")))?;
    }
    Ok(out)
}

#[cfg(not(feature = "brotli"))]
pub fn compress_brotli(_input: &[u8]) -> Result<Vec<u8>, CodecError> {
    Err(CodecError::Unsupported(
        "brotli compression requires the `brotli` feature".into(),
    ))
}

/// Decompress a Brotli-encoded buffer with an upper bound on decompressed size.
#[cfg(feature = "brotli")]
pub fn decompress_brotli_limited(input: &[u8], max_out_bytes: usize) -> Result<Vec<u8>, CodecError> {
    use std::io::Read;
    if max_out_bytes == 0 {
        return Err(CodecError::OutputLimitExceeded { limit: 0 });
    }
    let mut reader = brotli::Decompressor::new(input, 4096);
    let mut out = Vec::with_capacity(input.len().min(max_out_bytes));
    let mut chunk = [0u8; 8192];
    loop {
        let n = reader
            .read(&mut chunk)
            .map_err(|e| CodecError::Brotli(format!("brotli decompress error: {e}")))?;
        if n == 0 {
            break;
        }
        if out.len().saturating_add(n) > max_out_bytes {
            return Err(CodecError::OutputLimitExceeded {
                limit: max_out_bytes,
            });
        }
        out.extend_from_slice(&chunk[..n]);
    }
    Ok(out)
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
#[cfg(all(feature = "deflate", feature = "c-codecs", not(target_arch = "wasm32")))]
pub fn decompress_gzip_limited(input: &[u8], max_out_bytes: usize) -> Result<Vec<u8>, CodecError> {
    if max_out_bytes == 0 {
        return Err(CodecError::OutputLimitExceeded { limit: 0 });
    }
    if input.len() < 18 || input[0] != 0x1f || input[1] != 0x8b {
        return Err(CodecError::Deflate("invalid gzip header".into()));
    }
    let isize_hint = u32::from_le_bytes([
        input[input.len() - 4],
        input[input.len() - 3],
        input[input.len() - 2],
        input[input.len() - 1],
    ]) as usize;
    // Cap initial allocation against an attacker-controlled ISIZE trailer; legitimate high-ratio
    // streams still grow smoothly via the 2x `InsufficientSpace` loop up to `max_out_bytes`.
    let max_initial = input.len().saturating_mul(16).max(65_536);
    let min_cap = 4096usize.min(max_out_bytes);
    let mut cap = isize_hint
        .min(max_initial)
        .max(input.len().saturating_mul(2))
        .clamp(min_cap, max_out_bytes);
    loop {
        let mut out = vec![0u8; cap];
        let res = CODEC_STATE.with(|cell| cell.borrow_mut().deflate.gzip_decompress(input, &mut out));
        match res {
            Ok(n) => {
                out.truncate(n);
                return Ok(out);
            }
            Err(libdeflater::DecompressionError::InsufficientSpace) => {
                if cap >= max_out_bytes {
                    return Err(CodecError::OutputLimitExceeded {
                        limit: max_out_bytes,
                    });
                }
                cap = cap.saturating_mul(2).min(max_out_bytes);
            }
            Err(e) => return Err(CodecError::Deflate(format!("gzip decompression failed: {e}"))),
        }
    }
}

#[cfg(all(
    feature = "deflate",
    not(all(feature = "c-codecs", not(target_arch = "wasm32")))
))]
pub fn decompress_gzip_limited(input: &[u8], max_out_bytes: usize) -> Result<Vec<u8>, CodecError> {
    use std::io::Read;
    if max_out_bytes == 0 {
        return Err(CodecError::OutputLimitExceeded { limit: 0 });
    }
    if input.len() < 18 || input[0] != 0x1f || input[1] != 0x8b {
        return Err(CodecError::Deflate("invalid gzip header".into()));
    }
    let mut dec = flate2::read::GzDecoder::new(input);
    let mut out = Vec::with_capacity(input.len().min(max_out_bytes));
    let mut buf = [0u8; 8192];
    loop {
        let n = dec
            .read(&mut buf)
            .map_err(|e| CodecError::Deflate(format!("gzip decompression failed: {e}")))?;
        if n == 0 {
            break;
        }
        if out.len().saturating_add(n) > max_out_bytes {
            return Err(CodecError::OutputLimitExceeded {
                limit: max_out_bytes,
            });
        }
        out.extend_from_slice(&buf[..n]);
    }
    Ok(out)
}

#[cfg(not(feature = "deflate"))]
pub fn decompress_gzip_limited(
    _input: &[u8],
    _max_out_bytes: usize,
) -> Result<Vec<u8>, CodecError> {
    Err(CodecError::Unsupported(
        "gzip decompression requires the `deflate` feature".into(),
    ))
}

/// High-level cause classification for [`CodecError`] and downstream codec/container errors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ErrorKind {
    /// Malformed or invalid caller input.
    InvalidInput,
    /// Requested object or entry does not exist.
    NotFound,
    /// Coordinate or index falls outside the valid range.
    OutOfBounds,
    /// Access refused by policy or authorization.
    Forbidden,
    /// Codec, compression method, predictor, or sample layout is not supported.
    Unsupported,
    /// Decompressed output exceeded a configured size limit.
    LimitExceeded,
    /// Remote origin or upstream service failed.
    Upstream,
    /// Request or upstream operation timed out.
    Timeout,
    /// Compressed stream or encoded block is structurally corrupt, truncated, or mismatched in size.
    Corrupt,
    /// Underlying I/O failure.
    Io,
    /// Unexpected internal error.
    Internal,
}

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
pub fn validate_zstd_header(src: &[u8], _max_out: usize) -> Result<(), CodecError> {
    if src.len() < 4 {
        return Err(CodecError::ZstdHeader("truncated zstd frame"));
    }
    // Zstd magic number: 0xFD2FB528 (little-endian) or skippable frame 0x184D2A50..=0x184D2A5F
    let magic = u32::from_le_bytes([src[0], src[1], src[2], src[3]]);
    if magic != 0xFD2F_B528 && (magic & 0xFFFF_FFF0) != 0x184D_2A50 {
        return Err(CodecError::ZstdHeader("corrupt zstd frame header"));
    }
    Ok(())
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
    validate_deflate_header(src, wrapper)?;
    CODEC_STATE.with(|cell| {
        let mut state = cell.borrow_mut();
        let res = match wrapper {
            DeflateWrapper::Gzip => state.deflate.gzip_decompress(src, dst),
            DeflateWrapper::Zlib => state.deflate.zlib_decompress(src, dst),
            DeflateWrapper::Raw => state.deflate.deflate_decompress(src, dst),
        };
        res.map_err(|e| {
            CodecError::Deflate(format!("libdeflater {} error: {e}", wrapper.label()))
        })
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
    validate_deflate_header(src, wrapper)?;
    match wrapper {
        DeflateWrapper::Gzip => {
            use std::io::Read;
            let mut r = flate2::read::GzDecoder::new(src);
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
    use std::io::Read;
    validate_zstd_header(src, dst.len())?;
    let mut dec = ruzstd::decoding::StreamingDecoder::new(src)
        .map_err(|_| CodecError::ZstdHeader("corrupt zstd frame header"))?;
    let mut total = 0usize;
    while total < dst.len() {
        let n = dec.read(&mut dst[total..]).map_err(|_| CodecError::Zstd(1))?;
        if n == 0 {
            return Ok(total);
        }
        total += n;
    }
    let mut extra = [0u8; 1];
    if dec.read(&mut extra).map_err(|_| CodecError::Zstd(1))? > 0 {
        return Err(CodecError::SizeMismatch {
            expected: dst.len(),
            got: dst.len().saturating_add(1),
        });
    }
    Ok(total)
}

#[cfg(not(feature = "zstd"))]
pub fn zstd_into(_src: &[u8], _dst: &mut [u8]) -> Result<usize, CodecError> {
    Err(CodecError::Unsupported(
        "zstd decompression requires the `zstd` feature".into(),
    ))
}

/// Validate Zstd header/content-size, allocate at most `expected` bytes, and decompress into an
/// owned `Vec<u8>` without an intermediate scratch copy.
pub fn zstd_to_vec(src: &[u8], expected: usize) -> Result<Vec<u8>, CodecError> {
    validate_zstd_header(src, expected)?;
    let mut dst = vec![0u8; expected];
    let n = zstd_into(src, &mut dst)?;
    dst.truncate(n);
    Ok(dst)
}

/// Decompress a Brotli stream into an owned `Vec<u8>`, enforcing an upper cap of `max_bytes`.
#[cfg(feature = "brotli")]
pub fn brotli_to_vec(src: &[u8], max_bytes: usize) -> Result<Vec<u8>, CodecError> {
    use std::io::Read;
    let mut decoder = brotli::Decompressor::new(src, 4096);
    let mut out = Vec::with_capacity(max_bytes.min(64 * 1024));
    let mut buf = [0u8; 8192];
    loop {
        let n = decoder
            .read(&mut buf)
            .map_err(|e| CodecError::Brotli(format!("brotli decompress error: {e}")))?;
        if n == 0 {
            break;
        }
        if out.len().saturating_add(n) > max_bytes {
            return Err(CodecError::OutputLimitExceeded { limit: max_bytes });
        }
        out.extend_from_slice(&buf[..n]);
    }
    Ok(out)
}

#[cfg(not(feature = "brotli"))]
pub fn brotli_to_vec(_src: &[u8], _max_bytes: usize) -> Result<Vec<u8>, CodecError> {
    Err(CodecError::Unsupported(
        "brotli decompression requires the `brotli` feature".into(),
    ))
}

/// Decompress a Zstd frame with an upper bound `max_out_bytes`, using an exponential growth loop
/// when the frame header omits `content_size` (`ZSTD_CONTENTSIZE_UNKNOWN`).
#[cfg(all(feature = "zstd", feature = "c-codecs", not(target_arch = "wasm32")))]
pub fn decompress_zstd_limited(src: &[u8], max_out_bytes: usize) -> Result<Vec<u8>, CodecError> {
    if max_out_bytes == 0 {
        return Err(CodecError::ZstdHeader("zstd payload exceeds 0 B limit"));
    }
    validate_zstd_header(src, max_out_bytes)?;
    // SAFETY: `validate_zstd_header` checked `src.len() >= 4` and non-error header.
    let content_size =
        unsafe { zstd_sys::ZSTD_getFrameContentSize(src.as_ptr().cast(), src.len()) };
    if content_size != zstd_sys::ZSTD_CONTENTSIZE_UNKNOWN as u64 {
        let exact = usize::try_from(content_size).unwrap_or(max_out_bytes).min(max_out_bytes);
        let cap = exact.max(1);
        let mut dst = vec![0u8; cap];
        let n = zstd_into(src, &mut dst)?;
        dst.truncate(n);
        return Ok(dst);
    }
    let mut cap = src
        .len()
        .saturating_mul(8)
        .clamp(4096usize.min(max_out_bytes), max_out_bytes);
    loop {
        let mut dst = vec![0u8; cap];
        let res = CODEC_STATE.with(|cell| {
            let state = cell.borrow_mut();
            // SAFETY: `state.zstd_dctx` is valid, `dst` has `cap` writable bytes, `src` is valid.
            let rc = unsafe {
                zstd_sys::ZSTD_decompressDCtx(
                    state.zstd_dctx,
                    dst.as_mut_ptr().cast(),
                    dst.len(),
                    src.as_ptr().cast(),
                    src.len(),
                )
            };
            // SAFETY: `ZSTD_isError` inspects return code only.
            if unsafe { zstd_sys::ZSTD_isError(rc) } == 0 {
                Ok(rc)
            } else {
                // SAFETY: `ZSTD_getErrorCode` inspects return code only.
                let err_code = unsafe { zstd_sys::ZSTD_getErrorCode(rc) };
                Err((rc, err_code))
            }
        });
        match res {
            Ok(n) => {
                dst.truncate(n);
                return Ok(dst);
            }
            Err((_, zstd_sys::ZSTD_ErrorCode::ZSTD_error_dstSize_tooSmall)) if cap < max_out_bytes => {
                cap = cap.saturating_mul(2).min(max_out_bytes);
            }
            Err((rc, zstd_sys::ZSTD_ErrorCode::ZSTD_error_dstSize_tooSmall)) => {
                let _ = rc;
                return Err(CodecError::SizeMismatch {
                    expected: max_out_bytes,
                    got: max_out_bytes.saturating_add(1),
                });
            }
            Err((rc, _)) => return Err(CodecError::Zstd(rc)),
        }
    }
}

#[cfg(all(
    feature = "zstd",
    not(all(feature = "c-codecs", not(target_arch = "wasm32")))
))]
pub fn decompress_zstd_limited(src: &[u8], max_out_bytes: usize) -> Result<Vec<u8>, CodecError> {
    use std::io::Read;
    if max_out_bytes == 0 {
        return Err(CodecError::ZstdHeader("zstd payload exceeds 0 B limit"));
    }
    validate_zstd_header(src, max_out_bytes)?;
    let mut dec = ruzstd::decoding::StreamingDecoder::new(src)
        .map_err(|_| CodecError::ZstdHeader("corrupt zstd frame header"))?;
    let mut out = Vec::with_capacity(src.len().min(max_out_bytes));
    let mut buf = [0u8; 8192];
    loop {
        let n = dec.read(&mut buf).map_err(|_| CodecError::Zstd(1))?;
        if n == 0 {
            break;
        }
        if out.len().saturating_add(n) > max_out_bytes {
            return Err(CodecError::SizeMismatch {
                expected: max_out_bytes,
                got: out.len().saturating_add(n),
            });
        }
        out.extend_from_slice(&buf[..n]);
    }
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

/// Decode a standalone JPEG tile payload into [`DecodedImage`] (`1` Gray, `3` RGB, or `4` RGBA).
#[cfg(feature = "jpeg")]
pub fn decode_jpeg_image(src: &[u8]) -> Result<DecodedImage, CodecError> {
    use zune_jpeg::zune_core::colorspace::ColorSpace;
    use zune_jpeg::zune_core::options::DecoderOptions;

    let opts = DecoderOptions::default()
        .set_max_width(16_384)
        .set_max_height(16_384);
    let mut dec = zune_jpeg::JpegDecoder::new_with_options(src, opts);
    dec.decode_headers()
        .map_err(|e| CodecError::Jpeg(e.to_string()))?;
    let (jw, jh) = dec
        .dimensions()
        .ok_or_else(|| CodecError::Jpeg("JPEG header missing dimensions".into()))?;
    if jw == 0 || jh == 0 || jw > 16_384 || jh > 16_384 {
        return Err(CodecError::Jpeg(format!("invalid JPEG dimensions {jw}x{jh}")));
    }
    let in_cs = dec.get_input_colorspace().unwrap_or(ColorSpace::YCbCr);
    let (out_cs, channels): (ColorSpace, u8) = match in_cs.num_components() {
        1 => (ColorSpace::Luma, 1),
        4 => (in_cs, 4),
        _ => (ColorSpace::RGB, 3),
    };
    let expected = jw
        .checked_mul(jh)
        .and_then(|px| px.checked_mul(channels as usize))
        .filter(|&b| b > 0 && b <= MAX_DECODED_TILE_BYTES)
        .ok_or_else(|| {
            CodecError::Jpeg(format!(
                "JPEG dimensions {jw}x{jh}x{channels} exceed max decoded tile size"
            ))
        })?;
    dec.set_options(opts.jpeg_set_out_colorspace(out_cs));
    let mut pixels = vec![0u8; expected];
    let out_len = dec.output_buffer_size().unwrap_or(expected);
    if out_len == expected {
        dec.decode_into(&mut pixels)
            .map_err(|e| CodecError::Jpeg(e.to_string()))?;
    } else {
        let decoded = dec
            .decode()
            .map_err(|e| CodecError::Jpeg(e.to_string()))?;
        if decoded.len() < expected {
            return Err(CodecError::Jpeg(format!(
                "decoded JPEG buffer too small: {} < {expected}",
                decoded.len()
            )));
        }
        pixels.copy_from_slice(&decoded[..expected]);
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
    use zune_jpeg::zune_core::options::DecoderOptions;

    let expected_bytes = raw_slice.len();
    let opts = DecoderOptions::default()
        .set_max_width(tile_w.next_multiple_of(16))
        .set_max_height(tile_h.next_multiple_of(16));
    let mut dec = zune_jpeg::JpegDecoder::new_with_options(jpeg_bytes, opts);
    dec.decode_headers()
        .map_err(|e| CodecError::Jpeg(e.to_string()))?;
    let out_cs = match (bands_in_tile, photometric) {
        (1, _) => ColorSpace::Luma,
        // Photometric=2 (RGB): match the stream's own input colorspace (RGB if an Adobe
        // APP14 transform=0 marker is present, YCbCr if stripped) so zune-jpeg performs
        // zero colorspace conversion instead of failing on RGB->YCbCr.
        (3, 2) => dec.get_input_colorspace().unwrap_or(ColorSpace::YCbCr),
        (3, _) => ColorSpace::RGB,
        (4, _) => dec.get_input_colorspace().unwrap_or(ColorSpace::RGBA),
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
    let (jw, jh) = dec
        .dimensions()
        .ok_or_else(|| CodecError::Jpeg("JPEG header missing dimensions".into()))?;
    let _decoded_jpeg_bytes = jw
        .checked_mul(jh)
        .and_then(|px| px.checked_mul(bands_in_tile))
        .filter(|&b| b > 0 && b <= MAX_DECODED_TILE_BYTES)
        .ok_or_else(|| {
            CodecError::Jpeg(format!(
                "JPEG dimensions {jw}x{jh}x{bands_in_tile} exceed max decoded tile size"
            ))
        })?;
    dec.set_options(opts.jpeg_set_out_colorspace(out_cs));
    if jw == tile_w {
        let out_len = dec.output_buffer_size().unwrap_or(expected_bytes);
        if out_len <= expected_bytes {
            dec.decode_into(&mut raw_slice[..out_len])
                .map_err(|e| CodecError::Jpeg(e.to_string()))?;
            if out_len < expected_bytes {
                raw_slice[out_len..expected_bytes].fill(0);
            }
        } else {
            let pixels = dec
                .decode()
                .map_err(|e| CodecError::Jpeg(e.to_string()))?;
            if pixels.len() < expected_bytes {
                return Err(CodecError::Jpeg(format!(
                    "decoded JPEG buffer too small: {} < {expected_bytes}",
                    pixels.len()
                )));
            }
            raw_slice[..expected_bytes].copy_from_slice(&pixels[..expected_bytes]);
        }
    } else {
        // MCU-padded or narrower JPEG stream: copy row-by-row so rows don't shear.
        let pixels = dec
            .decode()
            .map_err(|e| CodecError::Jpeg(e.to_string()))?;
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
        let dst_row = &mut raw_slice[y * dst_row_bytes..y * dst_row_bytes + (webp_w as usize) * bands_in_tile];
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
    let st = unsafe {
        libwebp_sys::WebPGetFeatures(src.as_ptr(), src.len(), &mut features)
    };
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
    let mut dec = image_webp::WebPDecoder::new(std::io::Cursor::new(src))
        .map_err(|_| CodecError::Webp)?;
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
    decode_tile_rows_exact(
        compressed,
        layout,
        nodata.map(|v| v as f64),
        actual_rows,
    )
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
        true,
        true,
    )
}

/// Like [`decode_tile_rows_exact`], accepting exact `i64`/`u64` nodata sentinels alongside `f64`.
pub fn decode_tile_rows_with_nodata(
    compressed: &[u8],
    layout: &BlockLayout,
    nodata: TileNodata,
    actual_rows: u32,
) -> Result<DecodedTile, CodecError> {
    decode_tile_rows_exact_impl(compressed, layout, nodata, actual_rows, true, true)
}

/// Like [`decode_tile_rows_with_nodata`], keeping LERC internal validity masks active while
/// skipping `ExtraSamples` alpha masking (used when a separate TIFF mask IFD is authoritative,
/// avoiding a per-tile `BlockLayout` clone).
pub fn decode_tile_rows_ignoring_alpha_with_nodata(
    compressed: &[u8],
    layout: &BlockLayout,
    nodata: TileNodata,
    actual_rows: u32,
) -> Result<DecodedTile, CodecError> {
    decode_tile_rows_exact_impl(compressed, layout, nodata, actual_rows, false, true)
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
        false,
        false,
    )
}

/// Like [`decode_tile_rows_exact_unmasked`], accepting exact `i64`/`u64` nodata sentinels.
pub fn decode_tile_rows_unmasked_with_nodata(
    compressed: &[u8],
    layout: &BlockLayout,
    nodata: TileNodata,
    actual_rows: u32,
) -> Result<DecodedTile, CodecError> {
    decode_tile_rows_exact_impl(compressed, layout, nodata, actual_rows, false, false)
}

fn decode_tile_rows_exact_impl(
    compressed: &[u8],
    ifd: &BlockLayout,
    tile_nodata: TileNodata,
    actual_rows: u32,
    apply_alpha_mask: bool,
    apply_lerc_mask: bool,
) -> Result<DecodedTile, CodecError> {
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
    let _unpacked_bytes = (ifd.tile_width as usize)
        .checked_mul(tile_h as usize)
        .and_then(|n| n.checked_mul(bands_in_tile))
        .and_then(|n| n.checked_mul(ifd.sample_type.bytes_per_sample()))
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
    let recon_nodata_i64 = if defer_color_nodata { None } else { tile_nodata.i64 };
    let recon_nodata_u64 = if defer_color_nodata { None } else { tile_nodata.u64 };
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
        let mut guard = cell.borrow_mut();
        let st_guard = ScratchShrinkGuard(&mut guard);
        let st = &mut *st_guard.0;
        if st.scratch.len() < expected_bytes {
            st.scratch.resize(expected_bytes, 0);
        }
        let raw_slice = &mut st.scratch[..expected_bytes];
        #[cfg(feature = "lerc")]
        let mut lerc_int_mask: Option<Vec<u8>> = None;

        match ifd.compression {
            Compression::Jxl => unreachable!("Compression::Jxl handled before reconstruct_bands"),
            Compression::None => {
                if compressed.len() < expected_bytes {
                    return Err(CodecError::SizeMismatch {
                        expected: expected_bytes,
                        got: compressed.len(),
                    });
                }
                raw_slice.copy_from_slice(&compressed[..expected_bytes]);
            }
            Compression::PackBits => {
                let written = decode_packbits(compressed, raw_slice)?;
                if written < expected_bytes {
                    return Err(CodecError::SizeMismatch {
                        expected: expected_bytes,
                        got: written,
                    });
                }
            }
            Compression::Deflate => {
                // TIFF Adobe Deflate (code 8 / 32946) uses zlib framing; fall back to raw deflate if needed.
                #[cfg(all(feature = "deflate", feature = "c-codecs", not(target_arch = "wasm32")))]
                let written = match st.deflate.zlib_decompress(compressed, raw_slice) {
                    Ok(n) => n,
                    Err(e1) => st
                        .deflate
                        .deflate_decompress(compressed, raw_slice)
                        .map_err(|_| CodecError::Deflate(e1.to_string()))?,
                };
                #[cfg(not(all(feature = "deflate", feature = "c-codecs", not(target_arch = "wasm32"))))]
                let written = inflate_into(compressed, raw_slice, DeflateWrapper::Zlib)
                    .or_else(|_| inflate_into(compressed, raw_slice, DeflateWrapper::Raw))?;
                if written < expected_bytes {
                    return Err(CodecError::SizeMismatch {
                        expected: expected_bytes,
                        got: written,
                    });
                }
            }
            Compression::Zstd => {
                #[cfg(all(feature = "zstd", feature = "c-codecs", not(target_arch = "wasm32")))]
                let code = {
                    // SAFETY: `st.zstd_dctx` is non-null, `raw_slice` has `expected_bytes` writable bytes,
                    // and `compressed` has `compressed.len()` readable bytes.
                    let c = unsafe {
                        zstd_sys::ZSTD_decompressDCtx(
                            st.zstd_dctx,
                            raw_slice.as_mut_ptr() as *mut std::ffi::c_void,
                            expected_bytes,
                            compressed.as_ptr() as *const std::ffi::c_void,
                            compressed.len(),
                        )
                    };
                    // SAFETY: `ZSTD_isError` inspects the return code only.
                    if unsafe { zstd_sys::ZSTD_isError(c) } != 0 {
                        return Err(CodecError::Zstd(c));
                    }
                    c
                };
                #[cfg(not(all(feature = "zstd", feature = "c-codecs", not(target_arch = "wasm32"))))]
                let code = zstd_into(compressed, raw_slice)?;
                if code < expected_bytes {
                    return Err(CodecError::SizeMismatch {
                        expected: expected_bytes,
                        got: code,
                    });
                }
            }
            Compression::Lzw => {
                let written = st.lzw.decode(compressed, raw_slice)?;
                if written < expected_bytes {
                    return Err(CodecError::SizeMismatch {
                        expected: expected_bytes,
                        got: written,
                    });
                }
            }
            Compression::Jpeg => {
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
                    return Err(CodecError::Unsupported(
                        "JPEG decompression requires the `jpeg` feature".into(),
                    ));
                }
            }
            Compression::Webp => {
                if ifd.sample_type != SampleType::Uint8 {
                    return Err(CodecError::Webp);
                }
                decode_webp_into_buf(
                    compressed,
                    ifd.tile_width,
                    tile_h,
                    bands_in_tile,
                    raw_slice,
                )?;
            }
            #[cfg(feature = "lerc")]
            Compression::Lerc | Compression::LercDeflate | Compression::LercZstd => {
                let unwrapped: Option<Vec<u8>> = match ifd.compression {
                    Compression::Lerc => None,
                    Compression::LercDeflate => {
                        let max_cap = expected_bytes.saturating_mul(2).clamp(65_536, MAX_DECODED_TILE_BYTES);
                        #[cfg(all(feature = "deflate", feature = "c-codecs", not(target_arch = "wasm32")))]
                        let buf = {
                            let mut cap = compressed
                                .len()
                                .saturating_mul(16)
                                .clamp(4096usize.min(max_cap), max_cap);
                            loop {
                                let mut out = vec![0u8; cap];
                                match st.deflate.zlib_decompress(compressed, &mut out) {
                                    Ok(n) => {
                                        out.truncate(n);
                                        break out;
                                    }
                                    Err(libdeflater::DecompressionError::InsufficientSpace) => {
                                        if cap >= max_cap {
                                            return Err(CodecError::Lerc(
                                                "LERC_DEFLATE payload exceeds tile size cap".into(),
                                            ));
                                        }
                                        cap = cap.saturating_mul(2).min(max_cap);
                                    }
                                    Err(e1) => match st.deflate.deflate_decompress(compressed, &mut out) {
                                        Ok(n) => {
                                            out.truncate(n);
                                            break out;
                                        }
                                        Err(libdeflater::DecompressionError::InsufficientSpace) => {
                                            if cap >= max_cap {
                                                return Err(CodecError::Lerc(
                                                    "LERC_DEFLATE payload exceeds tile size cap".into(),
                                                ));
                                            }
                                            cap = cap.saturating_mul(2).min(max_cap);
                                        }
                                        Err(_) => {
                                            return Err(CodecError::Lerc(format!(
                                                "LERC_DEFLATE outer inflate failed: {e1}"
                                            )));
                                        }
                                    },
                                }
                            }
                        };
                        #[cfg(not(all(feature = "deflate", feature = "c-codecs", not(target_arch = "wasm32"))))]
                        let buf = inflate_to_vec(compressed, max_cap, DeflateWrapper::Zlib)
                            .or_else(|_| inflate_to_vec(compressed, max_cap, DeflateWrapper::Raw))
                            .map_err(|e| CodecError::Lerc(format!("LERC_DEFLATE outer inflate failed: {e}")))?;
                        Some(buf)
                    }
                    Compression::LercZstd => {
                        let max_cap = expected_bytes.saturating_mul(2).clamp(65_536, MAX_DECODED_TILE_BYTES);
                        #[cfg(all(feature = "zstd", feature = "c-codecs", not(target_arch = "wasm32")))]
                        let out = {
                            // SAFETY: `compressed` is valid for `compressed.len()` readable bytes.
                            let content_sz = unsafe {
                                zstd_sys::ZSTD_getFrameContentSize(
                                    compressed.as_ptr() as *const std::ffi::c_void,
                                    compressed.len(),
                                )
                            };
                            if content_sz == zstd_sys::ZSTD_CONTENTSIZE_ERROR as u64 {
                                return Err(CodecError::Lerc(
                                    "invalid LERC_ZSTD frame header".into(),
                                ));
                            }
                            let mut cap = if content_sz != zstd_sys::ZSTD_CONTENTSIZE_UNKNOWN as u64 {
                                let sz = content_sz as usize;
                                if sz > max_cap {
                                    return Err(CodecError::Lerc(
                                        "LERC_ZSTD payload exceeds tile size cap".into(),
                                    ));
                                }
                                let ratio_cap = compressed
                                    .len()
                                    .saturating_mul(16)
                                    .clamp(4096usize.min(max_cap), max_cap);
                                sz.min(ratio_cap).max(1)
                            } else {
                                compressed
                                    .len()
                                    .saturating_mul(8)
                                    .clamp(65_536usize.min(max_cap), max_cap)
                            };
                            loop {
                                let mut buf = vec![0u8; cap];
                                // SAFETY: `st.zstd_dctx` is non-null, `buf` has `buf.len()` writable bytes,
                                // and `compressed` has `compressed.len()` readable bytes.
                                let code = unsafe {
                                    zstd_sys::ZSTD_decompressDCtx(
                                        st.zstd_dctx,
                                        buf.as_mut_ptr() as *mut std::ffi::c_void,
                                        buf.len(),
                                        compressed.as_ptr() as *const std::ffi::c_void,
                                        compressed.len(),
                                    )
                                };
                                // SAFETY: `ZSTD_isError` inspects the return code only.
                                if unsafe { zstd_sys::ZSTD_isError(code) } == 0 {
                                    buf.truncate(code);
                                    break buf;
                                }
                                // SAFETY: `ZSTD_getErrorCode` inspects the return code only.
                                let err_code = unsafe { zstd_sys::ZSTD_getErrorCode(code) };
                                if err_code == zstd_sys::ZSTD_ErrorCode::ZSTD_error_dstSize_tooSmall
                                    && cap < max_cap
                                {
                                    cap = cap.saturating_mul(2).min(max_cap);
                                    continue;
                                }
                                return Err(CodecError::Zstd(code));
                            }
                        };
                        #[cfg(not(all(feature = "zstd", feature = "c-codecs", not(target_arch = "wasm32"))))]
                        let out = decompress_zstd_limited(compressed, max_cap)?;
                        Some(out)
                    }
                    _ => None,
                };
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
                if w > ifd.tile_width as usize
                    || h > tile_h as usize
                    || depth != bands_in_tile
                {
                    return Err(CodecError::Lerc(format!(
                        "LERC shape {}x{}x{} does not match tile {}x{}x{}",
                        w, h, depth, ifd.tile_width, tile_h, bands_in_tile
                    )));
                }
                raw_slice.fill(0);
                let tile_w = ifd.tile_width as usize;
                let mask = decoded.mask.as_deref();
                let copy_row_major = |raw: &mut [u8], bps: usize, write_sample: &dyn Fn(usize, &mut [u8])| {
                    for row in 0..h {
                        for col in 0..w {
                            let src_px = row * w + col;
                            let dst_px = row * tile_w + col;
                            for b in 0..depth {
                                let si = src_px * depth + b;
                                let di = (dst_px * depth + b) * bps;
                                write_sample(si, &mut raw[di..di + bps]);
                            }
                        }
                    }
                };
                let is_masked = |si: usize| -> bool {
                    mask.is_some_and(|m| m.get(si / depth).copied().unwrap_or(1) == 0)
                };
                use lerc_core::PixelData;
                match (&decoded.pixels, ifd.sample_type) {
                    (PixelData::F32(v), SampleType::Float32) => {
                        copy_row_major(raw_slice, 4, &|si, dst| {
                            let val = if is_masked(si) { f32::NAN } else { v[si] };
                            dst.copy_from_slice(&val.to_le_bytes());
                        });
                    }
                    (PixelData::F64(v), SampleType::Float64) => {
                        copy_row_major(raw_slice, 8, &|si, dst| {
                            let val = if is_masked(si) { f64::NAN } else { v[si] };
                            dst.copy_from_slice(&val.to_le_bytes());
                        });
                    }
                    (PixelData::U8(v), SampleType::Uint8) => {
                        let nd = nodata.map(|n| n as u8).unwrap_or(0);
                        copy_row_major(raw_slice, 1, &|si, dst| {
                            dst[0] = if is_masked(si) { nd } else { v[si] };
                        });
                    }
                    (PixelData::I8(v), SampleType::Int8) => {
                        let nd = nodata.map(|n| n as i8).unwrap_or(0);
                        copy_row_major(raw_slice, 1, &|si, dst| {
                            dst[0] = (if is_masked(si) { nd } else { v[si] }) as u8;
                        });
                    }
                    (PixelData::U16(v), SampleType::Uint16) => {
                        let nd = nodata.map(|n| n as u16).unwrap_or(0);
                        copy_row_major(raw_slice, 2, &|si, dst| {
                            let val = if is_masked(si) { nd } else { v[si] };
                            dst.copy_from_slice(&val.to_le_bytes());
                        });
                    }
                    (PixelData::I16(v), SampleType::Int16) => {
                        let nd = nodata.map(|n| n as i16).unwrap_or(0);
                        copy_row_major(raw_slice, 2, &|si, dst| {
                            let val = if is_masked(si) { nd } else { v[si] };
                            dst.copy_from_slice(&val.to_le_bytes());
                        });
                    }
                    (PixelData::U32(v), SampleType::Uint32) => {
                        let nd = nodata.map(|n| n as u32).unwrap_or(0);
                        copy_row_major(raw_slice, 4, &|si, dst| {
                            let val = if is_masked(si) { nd } else { v[si] };
                            dst.copy_from_slice(&val.to_le_bytes());
                        });
                    }
                    (PixelData::I32(v), SampleType::Int32) => {
                        let nd = nodata.map(|n| n as i32).unwrap_or(0);
                        copy_row_major(raw_slice, 4, &|si, dst| {
                            let val = if is_masked(si) { nd } else { v[si] };
                            dst.copy_from_slice(&val.to_le_bytes());
                        });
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
                    lerc_int_mask = Some(padded);
                }
            }
            #[cfg(not(feature = "lerc"))]
            Compression::Lerc | Compression::LercDeflate | Compression::LercZstd => {
                return Err(CodecError::Unsupported(
                    "LERC decompression requires the `lerc` feature".into(),
                ));
            }
        }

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
        if apply_lerc_mask && let Some(ref m) = lerc_int_mask {
            apply_mask_to_tile(&mut tile, m);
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
    let scale_y = if rw_y != rb_y { 255.0 / (rw_y - rb_y) } else { 1.0 };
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
    if samples_per_pixel < 2 || extra_samples.is_empty() || extra_samples.len() >= samples_per_pixel
    {
        return None;
    }
    let pos = extra_samples.iter().position(|&v| v == 1 || v == 2)?;
    let base_samples = samples_per_pixel - extra_samples.len();
    Some(base_samples + pos)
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
        let h = u32::from_le_bytes([blob[h_off], blob[h_off + 1], blob[h_off + 2], blob[h_off + 3]]) as usize;
        let w = u32::from_le_bytes([blob[w_off], blob[w_off + 1], blob[w_off + 2], blob[w_off + 3]]) as usize;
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

fn apply_rgba_alpha_if_present(
    bands: &mut [DecodedBand],
    ifd: &BlockLayout,
    deferred_color_nodata: Option<f64>,
    apply_alpha_mask: bool,
) {
    if ifd.planar_config != PlanarConfig::Chunky {
        return;
    }
    let Some(alpha_idx) = alpha_channel_index(bands.len(), &ifd.extra_samples) else {
        return;
    };
    // Clear any GDAL_NODATA metadata accidentally attached to a U8/U16 alpha band so e.g.
    // GDAL_NODATA=255 does not treat opaque alpha=255 as NaN.
    match &mut bands[alpha_idx].data {
        BandData::U8 { data, nodata } if nodata.is_some() => {
            *nodata = None;
            let mut mn = u8::MAX;
            let mut mx = u8::MIN;
            for &v in data.iter() {
                mn = mn.min(v);
                mx = mx.max(v);
            }
            bands[alpha_idx].stats = BlockStats {
                all_nodata: data.is_empty(),
                no_nodata: true,
                min: if data.is_empty() { f32::NAN } else { mn as f32 },
                max: if data.is_empty() { f32::NAN } else { mx as f32 },
            };
        }
        BandData::U16 { data, nodata } if nodata.is_some() => {
            *nodata = None;
            let mut mn = u16::MAX;
            let mut mx = u16::MIN;
            for &v in data.iter() {
                mn = mn.min(v);
                mx = mx.max(v);
            }
            bands[alpha_idx].stats = BlockStats {
                all_nodata: data.is_empty(),
                no_nodata: true,
                min: if data.is_empty() { f32::NAN } else { mn as f32 },
                max: if data.is_empty() { f32::NAN } else { mx as f32 },
            };
        }
        BandData::RgbU8Channel { rgb, channel, nodata } if nodata.is_some() => {
            *nodata = None;
            let ch = *channel as usize;
            let n = rgb.len() / 3;
            let mut mn = u8::MAX;
            let mut mx = u8::MIN;
            for i in 0..n {
                let v = rgb[i * 3 + ch];
                mn = mn.min(v);
                mx = mx.max(v);
            }
            bands[alpha_idx].stats = BlockStats {
                all_nodata: n == 0,
                no_nodata: true,
                min: if n == 0 { f32::NAN } else { mn as f32 },
                max: if n == 0 { f32::NAN } else { mx as f32 },
            };
        }
        BandData::I64 { data, nodata, .. } if nodata.is_some() => {
            *nodata = None;
            let mut mn = i64::MAX;
            let mut mx = i64::MIN;
            for &v in data.iter() {
                mn = mn.min(v);
                mx = mx.max(v);
            }
            bands[alpha_idx].stats = BlockStats {
                all_nodata: data.is_empty(),
                no_nodata: true,
                min: if data.is_empty() { f32::NAN } else { (mn as f32).clamp(f32::MIN, f32::MAX) },
                max: if data.is_empty() { f32::NAN } else { (mx as f32).clamp(f32::MIN, f32::MAX) },
            };
        }
        BandData::U64 { data, nodata, .. } if nodata.is_some() => {
            *nodata = None;
            let mut mn = u64::MAX;
            let mut mx = u64::MIN;
            for &v in data.iter() {
                mn = mn.min(v);
                mx = mx.max(v);
            }
            bands[alpha_idx].stats = BlockStats {
                all_nodata: data.is_empty(),
                no_nodata: true,
                min: if data.is_empty() { f32::NAN } else { (mn as f32).clamp(f32::MIN, f32::MAX) },
                max: if data.is_empty() { f32::NAN } else { (mx as f32).clamp(f32::MIN, f32::MAX) },
            };
        }
        _ => {}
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

    if !apply_alpha_mask {
        return;
    }

    // O(1) fast-path: if the alpha band has no nodata and min > 0, every pixel is opaque!
    let alpha_stats = bands[alpha_idx].stats;
    if alpha_stats.no_nodata && alpha_stats.min > 0.0 {
        return;
    }
    let n = bands[alpha_idx].data.len();
    if (0..n).all(|i| bands[alpha_idx].data.get_f32(i) > 0.0) {
        return;
    }
    let (before, rest) = bands.split_at_mut(alpha_idx);
    let Some((alpha_band, after)) = rest.split_first_mut() else {
        return;
    };
    for b in before.iter_mut().chain(after.iter_mut()) {
        apply_alpha_data_to_band(b, &alpha_band.data);
    }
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
            predictor::reconstruct_predictor3(r, ifd.tile_width, tile_h, bands_in_tile, recon_nodata)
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
        (SampleType::CFloat32, Predictor::FloatingPoint, RawTileBuf::Mut(r)) => {
            predictor::reconstruct_complex_float(
                &[],
                Some(r),
                tile,
                false,
                Predictor::FloatingPoint,
                recon_nodata_f64,
            )
        }
        (SampleType::CFloat32, Predictor::FloatingPoint, RawTileBuf::Shared(_)) => {
            unreachable!("CFloat32 Predictor::FloatingPoint always uses scratch buffer")
        }
        (SampleType::CFloat32, p, r) => predictor::reconstruct_complex_float(
            r.as_slice(),
            None,
            tile,
            false,
            p,
            recon_nodata_f64,
        ),
        (SampleType::CFloat64, Predictor::FloatingPoint, RawTileBuf::Mut(r)) => {
            predictor::reconstruct_complex_float(
                &[],
                Some(r),
                tile,
                true,
                Predictor::FloatingPoint,
                recon_nodata_f64,
            )
        }
        (SampleType::CFloat64, Predictor::FloatingPoint, RawTileBuf::Shared(_)) => {
            unreachable!("CFloat64 Predictor::FloatingPoint always uses scratch buffer")
        }
        (SampleType::CFloat64, p, r) => predictor::reconstruct_complex_float(
            r.as_slice(),
            None,
            tile,
            true,
            p,
            recon_nodata_f64,
        ),
        (SampleType::Bool, _, _) => {
            unreachable!("TIFF IFDs never produce Bool sample types")
        }
    }
}

/// Mask pixels in `b` where `is_masked(i, value)` returns `true` (setting them to `NaN`)
/// and recompute `b.stats` in a single pass across both `BandData::F64` and `f32` storage.
fn mask_band_where(b: &mut DecodedBand, limit: usize, mut is_masked: impl FnMut(usize, f64) -> bool) {
    if let BandData::ComplexF32 { ref mut re, ref mut im } = b.data {
        let n = re.len().min(limit);
        let mut all_nd = true;
        let mut no_nd = true;
        let mut mn = f32::INFINITY;
        let mut mx = f32::NEG_INFINITY;
        for i in 0..n {
            let rv = re[i];
            let iv = im[i];
            let amp = if rv.is_finite() && iv.is_finite() { rv.hypot(iv) } else { f32::NAN };
            if amp.is_nan() || is_masked(i, f64::from(amp)) {
                re[i] = f32::NAN;
                im[i] = f32::NAN;
                no_nd = false;
            } else {
                all_nd = false;
                if amp < mn { mn = amp; }
                if amp > mx { mx = amp; }
            }
        }
        b.stats = BlockStats {
            all_nodata: all_nd,
            no_nodata: no_nd,
            min: if all_nd { f32::NAN } else { mn },
            max: if all_nd { f32::NAN } else { mx },
        };
        return;
    }
    if let BandData::ComplexF64 { ref mut re, ref mut im } = b.data {
        let n = re.len().min(limit);
        let mut all_nd = true;
        let mut no_nd = true;
        let mut mn = f64::INFINITY;
        let mut mx = f64::NEG_INFINITY;
        for i in 0..n {
            let rv = re[i];
            let iv = im[i];
            let amp = if rv.is_finite() && iv.is_finite() { rv.hypot(iv) } else { f64::NAN };
            if amp.is_nan() || is_masked(i, amp) {
                re[i] = f64::NAN;
                im[i] = f64::NAN;
                no_nd = false;
            } else {
                all_nd = false;
                if amp < mn { mn = amp; }
                if amp > mx { mx = amp; }
            }
        }
        b.stats = BlockStats {
            all_nodata: all_nd,
            no_nodata: no_nd,
            min: if all_nd { f32::NAN } else { (mn as f32).clamp(f32::MIN, f32::MAX) },
            max: if all_nd { f32::NAN } else { (mx as f32).clamp(f32::MIN, f32::MAX) },
        };
        return;
    }
    if let BandData::I64 { ref data, nodata, ref mut valid } = b.data {
        let len = data.len();
        let n = len.min(limit);
        let mask_buf = valid.get_or_insert_with(|| vec![1u8; len].into_boxed_slice());
        let mut all_nd = true;
        let mut no_nd = true;
        let mut mn = i64::MAX;
        let mut mx = i64::MIN;
        for i in 0..n {
            let v = data[i];
            if mask_buf[i] == 0 || nodata == Some(v) || is_masked(i, v as f64) {
                mask_buf[i] = 0;
                no_nd = false;
            } else {
                all_nd = false;
                if v < mn { mn = v; }
                if v > mx { mx = v; }
            }
        }
        b.stats = BlockStats {
            all_nodata: all_nd,
            no_nodata: no_nd,
            min: if all_nd { f32::NAN } else { (mn as f32).clamp(f32::MIN, f32::MAX) },
            max: if all_nd { f32::NAN } else { (mx as f32).clamp(f32::MIN, f32::MAX) },
        };
        return;
    }
    if let BandData::U64 { ref data, nodata, ref mut valid } = b.data {
        let len = data.len();
        let n = len.min(limit);
        let mask_buf = valid.get_or_insert_with(|| vec![1u8; len].into_boxed_slice());
        let mut all_nd = true;
        let mut no_nd = true;
        let mut mn = u64::MAX;
        let mut mx = u64::MIN;
        for i in 0..n {
            let v = data[i];
            if mask_buf[i] == 0 || nodata == Some(v) || is_masked(i, v as f64) {
                mask_buf[i] = 0;
                no_nd = false;
            } else {
                all_nd = false;
                if v < mn { mn = v; }
                if v > mx { mx = v; }
            }
        }
        b.stats = BlockStats {
            all_nodata: all_nd,
            no_nodata: no_nd,
            min: if all_nd { f32::NAN } else { (mn as f32).clamp(f32::MIN, f32::MAX) },
            max: if all_nd { f32::NAN } else { (mx as f32).clamp(f32::MIN, f32::MAX) },
        };
        return;
    }
    if let BandData::F64(ref mut slice) = b.data {
        let n = slice.len().min(limit);
        let mut all_nd = true;
        let mut no_nd = true;
        let mut mn = f64::INFINITY;
        let mut mx = f64::NEG_INFINITY;
        for (i, slot) in slice[..n].iter_mut().enumerate() {
            let v = *slot;
            if v.is_nan() || is_masked(i, v) {
                *slot = f64::NAN;
                no_nd = false;
            } else {
                all_nd = false;
                if v < mn {
                    mn = v;
                }
                if v > mx {
                    mx = v;
                }
            }
        }
        b.stats = BlockStats {
            all_nodata: all_nd,
            no_nodata: no_nd,
            min: if all_nd {
                f32::NAN
            } else {
                (mn as f32).clamp(f32::MIN, f32::MAX)
            },
            max: if all_nd {
                f32::NAN
            } else {
                (mx as f32).clamp(f32::MIN, f32::MAX)
            },
        };
        return;
    }
    let slice = b.data.make_f32_mut();
    let n = slice.len().min(limit);
    let mut all_nd = true;
    let mut no_nd = true;
    let mut mn = f32::INFINITY;
    let mut mx = f32::NEG_INFINITY;
    for (i, slot) in slice[..n].iter_mut().enumerate() {
        let v = *slot;
        if v.is_nan() || is_masked(i, f64::from(v)) {
            *slot = f32::NAN;
            no_nd = false;
        } else {
            all_nd = false;
            if v < mn {
                mn = v;
            }
            if v > mx {
                mx = v;
            }
        }
    }
    b.stats = BlockStats {
        all_nodata: all_nd,
        no_nodata: no_nd,
        min: if all_nd { f32::NAN } else { mn },
        max: if all_nd { f32::NAN } else { mx },
    };
}

/// Mask transparent pixels (`alpha == 0` or `NaN`) to `f32::NAN` in a single-band decoded tile
/// (used for `PlanarConfig::Planar` Gray+Alpha / RGBA COGs where the alpha channel lives in a separate plane).
pub fn apply_alpha_band_to_tile(tile: &mut DecodedTile, alpha: &DecodedBand) {
    if alpha.stats.no_nodata && alpha.stats.min > 0.0 {
        return;
    }
    let n = alpha.data.len();
    if (0..n).all(|i| alpha.data.get_f32(i) > 0.0) {
        return;
    }
    for b in &mut tile.bands {
        apply_alpha_data_to_band(b, &alpha.data);
    }
}

fn apply_alpha_data_to_band(b: &mut DecodedBand, alpha: &BandData) {
    mask_band_where(b, alpha.len(), |i, _| {
        let a = alpha.get_f32(i);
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

    let decompress_into = |st: &mut ThreadCodecState, dst: &mut [u8]| -> Result<(), CodecError> {
        let written = match mask.compression {
            Compression::None => {
                let n = compressed.len().min(dst.len());
                dst[..n].copy_from_slice(&compressed[..n]);
                n
            }
            Compression::Deflate => {
                #[cfg(all(feature = "deflate", feature = "c-codecs", not(target_arch = "wasm32")))]
                {
                    match st.deflate.zlib_decompress(compressed, dst) {
                        Ok(n) => n,
                        Err(e1) => st
                            .deflate
                            .deflate_decompress(compressed, dst)
                            .map_err(|_| CodecError::Deflate(e1.to_string()))?,
                    }
                }
                #[cfg(not(all(feature = "deflate", feature = "c-codecs", not(target_arch = "wasm32"))))]
                {
                    inflate_into(compressed, dst, DeflateWrapper::Zlib)
                        .or_else(|_| inflate_into(compressed, dst, DeflateWrapper::Raw))?
                }
            }
            Compression::Zstd => {
                #[cfg(all(feature = "zstd", feature = "c-codecs", not(target_arch = "wasm32")))]
                {
                    // SAFETY: `st.zstd_dctx` is non-null, `dst` has `dst.len()` writable bytes,
                    // and `compressed` has `compressed.len()` readable bytes.
                    let code = unsafe {
                        zstd_sys::ZSTD_decompressDCtx(
                            st.zstd_dctx,
                            dst.as_mut_ptr() as *mut std::ffi::c_void,
                            dst.len(),
                            compressed.as_ptr() as *const std::ffi::c_void,
                            compressed.len(),
                        )
                    };
                    // SAFETY: `ZSTD_isError` inspects the return code only.
                    if unsafe { zstd_sys::ZSTD_isError(code) } != 0 {
                        return Err(CodecError::Zstd(code));
                    }
                    code
                }
                #[cfg(not(all(feature = "zstd", feature = "c-codecs", not(target_arch = "wasm32"))))]
                {
                    zstd_into(compressed, dst)?
                }
            }
            Compression::Lzw => st.lzw.decode(compressed, dst)?,
            Compression::PackBits => decode_packbits(compressed, dst)?,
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
    };

    if mask.bits_per_sample == 1 {
        CODEC_STATE.with(|cell| {
            let mut guard = cell.borrow_mut();
            let st = &mut *guard;
            if st.scratch.len() < expected {
                st.scratch.resize(expected, 0);
            }
            let mut tmp_scratch = std::mem::take(&mut st.scratch);
            let res = decompress_into(st, &mut tmp_scratch[..expected]);
            let unpacked = res.map(|()| {
                let packed = &tmp_scratch[..expected];
                if w.is_multiple_of(8) && packed.iter().all(|&b| b == 0xFF) {
                    return vec![255u8; w * h];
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
                out
            });
            st.scratch = if tmp_scratch.capacity() > 4 * 1024 * 1024 {
                Vec::with_capacity(512 * 512 * 4)
            } else {
                tmp_scratch
            };
            unpacked
        })
    } else {
        let mut out = vec![0u8; expected];
        CODEC_STATE.with(|cell| {
            let mut guard = cell.borrow_mut();
            decompress_into(&mut guard, &mut out)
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
mod tests {
    use super::*;

    #[test]
    fn hostile_tile_dimension_overflow_is_rejected_without_allocation() {
        // 2_147_418_113 * 2_147_549_185 * 1 * 4 wraps mod 2^64 to 4 bytes in release mode!
        let layout = BlockLayout {
            tile_width: 2_147_418_113,
            tile_height: 2_147_549_185,
            samples_per_pixel: 1,
            sample_type: SampleType::Float32,
            compression: Compression::None,
            predictor: Predictor::None,
            planar_config: PlanarConfig::Chunky,
            byte_order: ByteOrder::Little,
            photometric: 1,
            extra_samples: Vec::new(),
            is_stripped: false,
            ycbcr: None,
            jpeg_tables: None,
        };
        assert!(matches!(
            decode_tile(&[0u8; 4], &layout, None),
            Err(CodecError::SizeMismatch { .. })
        ));
    }

    #[test]
    fn apply_alpha_band_to_tile_masks_zero_alpha_and_updates_stats() {
        let mut tile = DecodedTile {
            bands: vec![DecodedBand {
                width: 2,
                height: 2,
                data: BandData::U8 {
                    data: vec![10u8, 20, 30, 40].into_boxed_slice(),
                    nodata: None,
                },
                stats: BlockStats {
                    all_nodata: false,
                    no_nodata: true,
                    min: 10.0,
                    max: 40.0,
                },
            }],
        };
        let alpha = DecodedBand {
            width: 2,
            height: 2,
            data: BandData::U8 {
                data: vec![255u8, 0, 255, 0].into_boxed_slice(),
                nodata: None,
            },
            stats: BlockStats {
                all_nodata: false,
                no_nodata: true,
                min: 0.0,
                max: 255.0,
            },
        };
        apply_alpha_band_to_tile(&mut tile, &alpha);
        let b = &tile.bands[0];
        assert!(!b.stats.all_nodata);
        assert!(!b.stats.no_nodata);
        assert_eq!(b.data.get_f32(0), 10.0);
        assert!(b.data.get_f32(1).is_nan());
        assert_eq!(b.data.get_f32(2), 30.0);
        assert!(b.data.get_f32(3).is_nan());
    }

    #[test]
    fn decode_mask_tile_undoes_horizontal_predictor_on_8bit_mask_and_gray_alpha_index() {
        // Horizontal-differenced opaque 4x2 8-bit mask: [255, 0, 0, 0] per row -> [255, 255, 255, 255]
        let mask_meta = MaskBlockLayout {
            tile_width: 4,
            tile_height: 2,
            bits_per_sample: 8,
            compression: Compression::None,
            predictor: Predictor::HorizontalInt,
        };
        let raw_diff = [255u8, 0, 0, 0, 0, 255, 0, 1];
        let decoded = decode_mask_tile(&raw_diff, &mask_meta).unwrap();
        assert_eq!(decoded, vec![255, 255, 255, 255, 0, 255, 255, 0]);

        // 2-band Gray+Alpha and 4-band RGBA ExtraSamples index detection
        assert_eq!(alpha_channel_index(2, &[2]), Some(1));
        assert_eq!(alpha_channel_index(4, &[1]), Some(3));
        assert_eq!(alpha_channel_index(4, &[0]), None);
    }

    #[test]
    fn decode_tile_rows_clamps_partial_final_strip_stats_and_rgba_alpha() {
        // 2x5 stripped RGBA image with tile_height=4: final strip has actual_rows=1 (2 pixels = 8 bytes).
        // All alpha values in that 1 row are 255 (opaque), so stats must stay no_nodata=true
        // and min=100.0 (not polluted by zero-padded rows 1..4!).
        let layout = BlockLayout {
            tile_width: 2,
            tile_height: 4,
            samples_per_pixel: 4,
            sample_type: SampleType::Uint8,
            planar_config: PlanarConfig::Chunky,
            compression: Compression::None,
            predictor: Predictor::None,
            byte_order: ByteOrder::Little,
            photometric: 2,
            extra_samples: vec![2],
            jpeg_tables: None,
            is_stripped: true,
            ycbcr: None,
        };

        let raw_last_strip = [100u8, 120, 140, 255, 200, 210, 220, 255];
        let tile = decode_tile_rows(&raw_last_strip, &layout, None, 1).unwrap();
        assert_eq!(tile.bands[0].height, 1);
        assert_eq!(tile.bands[0].data.len(), 2);
        assert!(tile.bands[0].stats.no_nodata);
        assert_eq!(tile.bands[0].stats.min, 100.0);
        assert_eq!(tile.bands[0].stats.max, 200.0);
        assert_eq!(tile.bands[3].stats.min, 255.0);
    }

    #[test]
    fn one_bit_mask_enforces_unpacked_byte_limit_and_recomputes_stats() {
        let huge_mask = MaskBlockLayout {
            tile_width: 32768,
            tile_height: 32768,
            bits_per_sample: 1,
            compression: Compression::None,
            predictor: Predictor::None,
        };
        assert!(
            matches!(decode_mask_tile(&[0u8], &huge_mask), Err(CodecError::SizeMismatch { .. })),
            "32768x32768 1-bit mask unpacks to 1 GiB and must be rejected"
        );

        let mut slab = AlignedF32Slab::new_uninit(4);
        slab.as_mut_slice().copy_from_slice(&[1.0, 10.0, 20.0, 999.0]);
        let mut tile = DecodedTile {
            bands: vec![DecodedBand {
                width: 2,
                height: 2,
                data: BandData::F32(slab),
                stats: BlockStats {
                    all_nodata: false,
                    no_nodata: true,
                    min: 1.0,
                    max: 999.0,
                },
            }],
        };
        apply_mask_to_tile(&mut tile, &[0, 255, 255, 0]);
        assert!(!tile.bands[0].stats.all_nodata);
        assert!(!tile.bands[0].stats.no_nodata);
        assert_eq!(tile.bands[0].stats.min, 10.0);
        assert_eq!(tile.bands[0].stats.max, 20.0);

        apply_mask_to_tile(&mut tile, &[0, 0, 0, 0]);
        assert!(tile.bands[0].stats.all_nodata);
        assert!(tile.bands[0].stats.min.is_nan());
        assert!(tile.bands[0].stats.max.is_nan());
    }

    #[test]
    fn chunky_rgba_and_gray_alpha_ignore_gdal_nodata_on_alpha_channel() {
        let mut layout = BlockLayout {
            tile_width: 2,
            tile_height: 1,
            samples_per_pixel: 4,
            sample_type: SampleType::Uint8,
            planar_config: PlanarConfig::Chunky,
            compression: Compression::None,
            predictor: Predictor::None,
            byte_order: ByteOrder::Little,
            photometric: 2,
            extra_samples: vec![2],
            jpeg_tables: None,
            is_stripped: false,
            ycbcr: None,
        };
        // Pixel 0: opaque (R=10, G=20, B=30, A=255), Pixel 1: transparent (R=40, G=50, B=60, A=0)
        // With GDAL_NODATA = 255, opaque alpha=255 MUST NOT become NaN and blank pixel 0!
        let raw_u8 = [10u8, 20, 30, 255, 40, 50, 60, 0];
        let tile_u8 = decode_tile(&raw_u8, &layout, Some(255.0)).unwrap();
        assert_eq!(tile_u8.bands[0].data.get_f32(0), 10.0);
        assert_eq!(tile_u8.bands[1].data.get_f32(0), 20.0);
        assert_eq!(tile_u8.bands[2].data.get_f32(0), 30.0);
        assert!(tile_u8.bands[0].data.get_f32(1).is_nan());

        // Float32 Gray+Alpha with GDAL_NODATA = 1.0: opaque alpha=1.0 must stay opaque,
        // while color value 1.0 is masked to NaN.
        layout.samples_per_pixel = 2;
        layout.sample_type = SampleType::Float32;
        layout.photometric = 1;
        let mut raw_f32 = Vec::new();
        for v in [42.0f32, 1.0f32, 1.0f32, 1.0f32] {
            raw_f32.extend_from_slice(&v.to_le_bytes());
        }
        let tile_f32 = decode_tile(&raw_f32, &layout, Some(1.0)).unwrap();
        assert_eq!(tile_f32.bands[0].data.get_f32(0), 42.0);
        assert!(tile_f32.bands[0].data.get_f32(1).is_nan());

        // Float16 Gray+Alpha with GDAL_NODATA = -9999.0 (binary16 rounds to -10000.0).
        layout.sample_type = SampleType::Float16;
        let raw_f16: Vec<u8> = [42.0f32, 1.0, -9999.0, 1.0]
            .into_iter()
            .flat_map(|v| f32_to_f16_bits(v).to_le_bytes())
            .collect();
        let tile_f16 = decode_tile(&raw_f16, &layout, Some(-9999.0)).unwrap();
        assert_eq!(tile_f16.bands[0].data.get_f32(0), 42.0);
        assert!(tile_f16.bands[0].data.get_f32(1).is_nan());

        // CFloat32 Gray+Alpha with GDAL_NODATA = 5.0: (3,4) has amplitude 5.0 but must NOT be
        // masked; (5,0) matches the complex nodata rule and must become NaN.
        layout.sample_type = SampleType::CFloat32;
        let raw_cf32: Vec<u8> = [3.0f32, 4.0, 1.0, 0.0, 5.0, 0.0, 1.0, 0.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let tile_cf32 = decode_tile(&raw_cf32, &layout, Some(5.0)).unwrap();
        assert_eq!(tile_cf32.bands[0].data.get_f32(0), 5.0);
        assert!(tile_cf32.bands[0].data.get_f32(1).is_nan());
    }

    #[cfg(feature = "lerc")]
    #[test]
    fn parse_lerc_header_dims_respects_lerc1_and_lerc2_versions() {
        // LERC2 v2: 0..6 magic, 6..10 version=2, 10..14 height, 14..18 width (depth=1)
        let mut v2 = Vec::new();
        v2.extend_from_slice(b"Lerc2 ");
        v2.extend_from_slice(&2i32.to_le_bytes());
        v2.extend_from_slice(&256u32.to_le_bytes()); // height
        v2.extend_from_slice(&128u32.to_le_bytes()); // width
        v2.extend_from_slice(&32768u32.to_le_bytes()); // valid_pixel_count (must not be read as w/h)
        assert_eq!(parse_lerc_header_dims(&v2), Some((128, 256, 1)));

        // LERC2 v3: 10..14 checksum, 14..18 height, 18..22 width (depth=1)
        let mut v3 = Vec::new();
        v3.extend_from_slice(b"Lerc2 ");
        v3.extend_from_slice(&3i32.to_le_bytes());
        v3.extend_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        v3.extend_from_slice(&64u32.to_le_bytes()); // height
        v3.extend_from_slice(&512u32.to_le_bytes()); // width
        v3.extend_from_slice(&32768u32.to_le_bytes());
        assert_eq!(parse_lerc_header_dims(&v3), Some((512, 64, 1)));

        // LERC2 v4: 10..14 checksum, 14..18 height, 18..22 width, 22..26 depth
        let mut v4 = Vec::new();
        v4.extend_from_slice(b"Lerc2 ");
        v4.extend_from_slice(&4i32.to_le_bytes());
        v4.extend_from_slice(&0u32.to_le_bytes());
        v4.extend_from_slice(&1u32.to_le_bytes()); // partial strip height=1
        v4.extend_from_slice(&256u32.to_le_bytes()); // width=256
        v4.extend_from_slice(&3u32.to_le_bytes()); // depth=3 RGB
        assert_eq!(parse_lerc_header_dims(&v4), Some((256, 1, 3)));

        // Crafted LERC2 v4 OOM attempt: height = 100_000_000, width = 1, depth = 1
        let mut v4_oom = Vec::new();
        v4_oom.extend_from_slice(b"Lerc2 ");
        v4_oom.extend_from_slice(&4i32.to_le_bytes());
        v4_oom.extend_from_slice(&0u32.to_le_bytes());
        v4_oom.extend_from_slice(&100_000_000u32.to_le_bytes());
        v4_oom.extend_from_slice(&1u32.to_le_bytes());
        v4_oom.extend_from_slice(&1u32.to_le_bytes());
        assert_eq!(parse_lerc_header_dims(&v4_oom), Some((1, 100_000_000, 1)));

        // LERC1 with 9-byte prefix + NUL (no trailing space)
        let mut v1 = Vec::new();
        v1.extend_from_slice(b"CntZImage\0");
        v1.extend_from_slice(&11i32.to_le_bytes()); // version
        v1.extend_from_slice(&8i32.to_le_bytes()); // image_type
        v1.extend_from_slice(&1024u32.to_le_bytes()); // height
        v1.extend_from_slice(&2048u32.to_le_bytes()); // width
        assert_eq!(parse_lerc_header_dims(&v1), Some((2048, 1024, 1)));
    }

    #[cfg(feature = "deflate")]
    #[test]
    fn decompress_gzip_limited_handles_small_cap_and_hostile_isize_trailer() {
        // Must not panic when max_out_bytes < 4096 or == 0.
        let gz = compress_gzip(b"hello cogzilla").unwrap();
        assert_eq!(decompress_gzip_limited(&gz, 64).unwrap(), b"hello cogzilla");
        assert!(matches!(
            decompress_gzip_limited(&gz, 4),
            Err(CodecError::OutputLimitExceeded { limit: 4 })
        ));
        assert!(matches!(
            decompress_gzip_limited(&gz, 0),
            Err(CodecError::OutputLimitExceeded { limit: 0 })
        ));
        // Invalid header reports Deflate error.
        assert!(matches!(
            decompress_gzip_limited(b"not-a-gzip-stream", 64),
            Err(CodecError::Deflate(_))
        ));
        // Hostile 18-byte gzip header with 0xFFFF_FFFF ISIZE trailer must fail cleanly without OOM.
        let mut hostile = [0u8; 18];
        hostile[0] = 0x1f;
        hostile[1] = 0x8b;
        hostile[14..18].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(
            decompress_gzip_limited(&hostile, 64 * 1024 * 1024),
            Err(CodecError::Deflate(_))
        ));
    }

    #[cfg(feature = "brotli")]
    #[test]
    fn compress_and_decompress_brotli_roundtrip_and_limit() {
        let payload = b"cogzilla brotli roundtrip test payload ".repeat(64);
        let br = compress_brotli(&payload).unwrap();
        assert!(br.len() < payload.len());
        assert_eq!(decompress_brotli_limited(&br, payload.len()).unwrap(), payload);
        assert!(matches!(
            decompress_brotli_limited(&br, 16),
            Err(CodecError::OutputLimitExceeded { limit: 16 })
        ));
        assert!(matches!(
            decompress_brotli_limited(&br, 0),
            Err(CodecError::OutputLimitExceeded { limit: 0 })
        ));
        // Invalid/corrupt brotli payload reports Brotli error.
        let corrupt = [0xFFu8; 32];
        assert!(matches!(
            decompress_brotli_limited(&corrupt, 1024),
            Err(CodecError::Brotli(_))
        ));
    }

    #[test]
    fn typed_codec_helpers_report_unsupported_when_feature_disabled() {
        let sample = b"cogzilla";
        #[cfg(not(feature = "deflate"))]
        {
            assert!(matches!(compress_gzip(sample), Err(CodecError::Unsupported(_))));
            assert!(matches!(compress_zlib(sample), Err(CodecError::Unsupported(_))));
            assert!(matches!(
                decompress_gzip_limited(sample, 64),
                Err(CodecError::Unsupported(_))
            ));
        }
        #[cfg(not(feature = "brotli"))]
        {
            assert!(matches!(compress_brotli(sample), Err(CodecError::Unsupported(_))));
            assert!(matches!(
                decompress_brotli_limited(sample, 64),
                Err(CodecError::Unsupported(_))
            ));
        }
        #[cfg(not(all(feature = "zstd", feature = "c-codecs", not(target_arch = "wasm32"))))]
        {
            assert!(matches!(compress_zstd(sample, 3), Err(CodecError::Unsupported(_))));
        }
        let _ = sample;
    }

    #[cfg(all(feature = "deflate", feature = "zstd"))]
    #[test]
    fn inflate_into_zstd_into_and_scratch_reuse_roundtrip_and_bounds() {
        let payload: Vec<u8> = (0..1024u32).flat_map(|v| v.to_le_bytes()).collect();
        let gz = compress_gzip(&payload).unwrap();
        let zl = compress_zlib(&payload).unwrap();
        #[cfg(all(feature = "c-codecs", not(target_arch = "wasm32")))]
        let zs = compress_zstd(&payload, 3).unwrap();

        with_codec_scratch(|scratch| {
            let dst = scratch.resize_zeroed(payload.len());
            let n_gz = inflate_into(&gz, dst, DeflateWrapper::Gzip).unwrap();
            assert_eq!(&dst[..n_gz], payload.as_slice());

            let dst = scratch.resize_zeroed(payload.len());
            let n_zl = inflate_into(&zl, dst, DeflateWrapper::Zlib).unwrap();
            assert_eq!(&dst[..n_zl], payload.as_slice());

            #[cfg(all(feature = "c-codecs", not(target_arch = "wasm32")))]
            {
                let dst = scratch.resize_zeroed(payload.len());
                let n_zs = zstd_into(&zs, dst).unwrap();
                assert_eq!(&dst[..n_zs], payload.as_slice());
            }

            // Oversized frame must be refused before decompressing without over-allocating.
            let tiny = scratch.resize_zeroed(16);
            #[cfg(all(feature = "c-codecs", not(target_arch = "wasm32")))]
            assert!(matches!(
                zstd_into(&zs, tiny),
                Err(CodecError::SizeMismatch { expected: 16, got }) if got == payload.len()
            ));
            assert!(inflate_into(&gz, tiny, DeflateWrapper::Gzip).is_err());
            assert!(inflate_into(&zl, tiny, DeflateWrapper::Zlib).is_err());

            // Truncated/corrupt zstd headers report ZstdHeader, not Deflate.
            assert!(matches!(
                zstd_into(&[0, 1], tiny),
                Err(CodecError::ZstdHeader(_))
            ));
            assert!(matches!(
                zstd_into(&[0, 0, 0, 0], tiny),
                Err(CodecError::ZstdHeader(_))
            ));

            // Re-entrant with_codec_scratch falls back safely without panicking.
            with_codec_scratch(|inner| {
                let d = inner.resize_zeroed(payload.len());
                assert_eq!(inflate_into(&zl, d, DeflateWrapper::Zlib).unwrap(), payload.len());
                #[cfg(all(feature = "c-codecs", not(target_arch = "wasm32")))]
                assert_eq!(zstd_into(&zs, d).unwrap(), payload.len());
            });
        });

        // Oversized (>4 MiB) scratch allocation is shrunk back to 1 MiB on drop, and cleared on entry.
        with_codec_scratch(|scratch| {
            let _ = scratch.resize_zeroed(5 * 1024 * 1024);
        });
        with_codec_scratch(|scratch| {
            assert!(scratch.as_vec_mut().is_empty());
            assert!(scratch.as_vec_mut().capacity() <= 4 * 1024 * 1024);
        });

        // Direct owned-vec helpers roundtrip and reject hostile headers before allocating.
        assert_eq!(inflate_to_vec(&gz, payload.len(), DeflateWrapper::Gzip).unwrap(), payload);
        assert_eq!(inflate_to_vec(&zl, payload.len(), DeflateWrapper::Zlib).unwrap(), payload);
        #[cfg(all(feature = "c-codecs", not(target_arch = "wasm32")))]
        assert_eq!(zstd_to_vec(&zs, payload.len()).unwrap(), payload);
        assert!(matches!(
            zstd_to_vec(&[0, 1], 128 * 1024 * 1024),
            Err(CodecError::ZstdHeader(_))
        ));
    }

    #[cfg(feature = "deflate")]
    fn build_test_png(
        width: u32,
        height: u32,
        color_type: u8,
        filtered_scanlines: &[u8],
        plte: Option<&[u8]>,
        trns: Option<&[u8]>,
    ) -> Vec<u8> {
        let mut out = vec![137, 80, 78, 71, 13, 10, 26, 10];
        let push_chunk = |buf: &mut Vec<u8>, tag: [u8; 4], data: &[u8]| {
            buf.extend_from_slice(&(data.len() as u32).to_be_bytes());
            buf.extend_from_slice(&tag);
            buf.extend_from_slice(data);
            let mut h = crc32fast::Hasher::new();
            h.update(&tag);
            h.update(data);
            buf.extend_from_slice(&h.finalize().to_be_bytes());
        };
        let mut ihdr = [0u8; 13];
        ihdr[0..4].copy_from_slice(&width.to_be_bytes());
        ihdr[4..8].copy_from_slice(&height.to_be_bytes());
        ihdr[8] = 8;
        ihdr[9] = color_type;
        push_chunk(&mut out, *b"IHDR", &ihdr);
        if let Some(p) = plte {
            push_chunk(&mut out, *b"PLTE", p);
        }
        if let Some(t) = trns {
            push_chunk(&mut out, *b"tRNS", t);
        }
        let zlib = compress_zlib(filtered_scanlines).unwrap();
        // Split across 2 IDAT chunks to exercise multi-IDAT concatenation.
        let mid = zlib.len() / 2;
        push_chunk(&mut out, *b"IDAT", &zlib[..mid]);
        push_chunk(&mut out, *b"IDAT", &zlib[mid..]);
        push_chunk(&mut out, *b"IEND", &[]);
        out
    }

    #[cfg(feature = "deflate")]
    #[test]
    fn png_decoder_handles_all_row_filters_indexed_trns_and_rejects_corrupt_crc() {
        // 5x5 RGBA image where rows use filters 0 (None), 1 (Sub), 2 (Up), 3 (Avg), 4 (Paeth).
        let w = 4usize;
        let h = 5usize;
        let bpp = 4usize;
        let mut raw_rgba = Vec::with_capacity(w * h * bpp);
        for y in 0..h {
            for x in 0..w {
                raw_rgba.push(((x * 40 + y * 20) & 0xFF) as u8);
                raw_rgba.push(((x * 15 + y * 50) & 0xFF) as u8);
                raw_rgba.push(((x * 70 + y * 10) & 0xFF) as u8);
                raw_rgba.push(if y == 4 && x == 3 { 0 } else { 255 });
            }
        }
        let mut filtered = Vec::with_capacity(h * (1 + w * bpp));
        for y in 0..h {
            let filter = y as u8;
            filtered.push(filter);
            let cur = &raw_rgba[y * w * bpp..(y + 1) * w * bpp];
            let prev = if y > 0 {
                &raw_rgba[(y - 1) * w * bpp..y * w * bpp]
            } else {
                &[][..]
            };
            for i in 0..w * bpp {
                let left = if i >= bpp { cur[i - bpp] } else { 0 };
                let up = if !prev.is_empty() { prev[i] } else { 0 };
                let up_left = if i >= bpp && !prev.is_empty() {
                    prev[i - bpp]
                } else {
                    0
                };
                let pred = match filter {
                    0 => 0,
                    1 => left,
                    2 => up,
                    3 => ((left as u16 + up as u16) >> 1) as u8,
                    4 => {
                        let p = left as i32 + up as i32 - up_left as i32;
                        let pa = (p - left as i32).abs();
                        let pb = (p - up as i32).abs();
                        let pc = (p - up_left as i32).abs();
                        if pa <= pb && pa <= pc {
                            left
                        } else if pb <= pc {
                            up
                        } else {
                            up_left
                        }
                    }
                    _ => unreachable!(),
                };
                filtered.push(cur[i].wrapping_sub(pred));
            }
        }
        let mut png_bytes = build_test_png(w as u32, h as u32, 6, &filtered, None, None);
        let dec = decode_png_image(&png_bytes).unwrap();
        assert_eq!(dec.width, 4);
        assert_eq!(dec.height, 5);
        assert_eq!(dec.channels, 4);
        assert_eq!(dec.pixels, raw_rgba);

        // Corrupt a byte inside the PNG and verify CRC check catches it cleanly.
        png_bytes[20] ^= 0xFF;
        assert!(matches!(decode_png_image(&png_bytes), Err(CodecError::Png(_))));

        // Indexed color_type=3 with PLTE + tRNS
        let plte = [10u8, 20, 30, 200, 100, 50];
        let trns = [0u8, 255];
        let indexed_filtered = [0u8, 0, 1, 0, 1, 0]; // 2x2
        let idx_png = build_test_png(2, 2, 3, &indexed_filtered, Some(&plte), Some(&trns));
        let dec_idx = decode_png_image(&idx_png).unwrap();
        assert_eq!(dec_idx.channels, 4);
        assert_eq!(
            dec_idx.pixels,
            vec![10, 20, 30, 0, 200, 100, 50, 255, 200, 100, 50, 255, 10, 20, 30, 0]
        );
    }

    #[cfg(feature = "deflate")]
    #[test]
    fn decode_terrain_tile_roundtrips_terrarium_and_terrainrgb_with_nodata() {
        // 2x1 Terrarium RGBA PNG: pixel 0 = 4392.125 m (Mt. Rainier), pixel 1 = nodata (alpha=0)
        // Terrarium: v = 4392.125 + 32768 = 37160.125 -> R=145, G=40, B=32
        let elev = 4392.125f32;
        let v = elev as f64 + 32768.0;
        let r = (v / 256.0).floor() as u8;
        let g = (v.floor() as u32 & 0xFF) as u8;
        let b = ((v - v.floor()) * 256.0).floor() as u8;
        let filtered = [0u8, r, g, b, 255, 0, 0, 0, 0];
        let png = build_test_png(2, 1, 6, &filtered, None, None);
        let (w, h, band) = decode_terrain_tile(&png, ImageFormatHint::Png, TerrainEncoding::Terrarium).unwrap();
        assert_eq!((w, h), (2, 1));
        assert!((band.data.get_f32(0) - elev).abs() < 1e-3);
        assert!(band.data.get_f32(1).is_nan());
        assert!(!band.stats.all_nodata);
        assert!(!band.stats.no_nodata);

        // 2x1 Terrain-RGB RGB PNG: pixel 0 = 1234.5 m -> raw = (1234.5 + 10000) * 10 = 112345
        let raw_trgb: u32 = 112_345;
        let trgb_filtered = [
            0u8,
            ((raw_trgb >> 16) & 0xFF) as u8,
            ((raw_trgb >> 8) & 0xFF) as u8,
            (raw_trgb & 0xFF) as u8,
            1,
            134,
            160, // 100000 * 0.1 - 10000 = 0.0 m
        ];
        let png_trgb = build_test_png(2, 1, 2, &trgb_filtered, None, None);
        let (_, _, band_trgb) =
            decode_terrain_tile(&png_trgb, ImageFormatHint::Png, TerrainEncoding::TerrainRgb).unwrap();
        assert!((band_trgb.data.get_f32(0) - 1234.5).abs() < 1e-3);
        assert!((band_trgb.data.get_f32(1) - 0.0).abs() < 1e-3);
        assert!(band_trgb.stats.no_nodata);
    }

    #[cfg(all(feature = "zstd", feature = "c-codecs", not(target_arch = "wasm32")))]
    #[test]
    fn decompress_zstd_limited_roundtrip_and_bounds() {
        let payload = b"cogzilla pmtiles zstd directory payload ".repeat(32);
        let zs = compress_zstd(&payload, 3).unwrap();
        assert_eq!(decompress_zstd_limited(&zs, payload.len()).unwrap(), payload);
        assert!(decompress_zstd_limited(&zs, 16).is_err());
        assert!(decompress_zstd_limited(&zs, 0).is_err());
    }

    #[cfg(feature = "deflate")]
    #[test]
    fn compress_zlib_into_and_zstd_into_reuse_buffers_and_roundtrip() {
        let mut buf = Vec::new();
        for n in [0usize, 1, 17, 1024, 65536] {
            let src: Vec<u8> = (0..n).map(|i| ((i * 13) ^ (i >> 5)) as u8).collect();
            compress_zlib_into(&src, &mut buf).unwrap();
            let mut dec = vec![0u8; n.max(1)];
            let got = inflate_into(&buf, &mut dec[..n], DeflateWrapper::Zlib).unwrap();
            assert_eq!(got, n);
            assert_eq!(&dec[..n], &src[..]);

            #[cfg(all(feature = "zstd", feature = "c-codecs", not(target_arch = "wasm32")))]
            {
                compress_zstd_into(&src, 3, &mut buf).unwrap();
                let got_z = zstd_into(&buf, &mut dec[..n]).unwrap();
                assert_eq!(got_z, n);
                assert_eq!(&dec[..n], &src[..]);
            }
            #[cfg(not(all(feature = "zstd", feature = "c-codecs", not(target_arch = "wasm32"))))]
            {
                assert!(matches!(
                    compress_zstd_into(&src, 3, &mut buf),
                    Err(CodecError::Unsupported(_))
                ));
            }
        }
    }

    #[test]
    fn terrain_encoding_parse_display_and_from_str() {
        assert_eq!(TerrainEncoding::Terrarium.as_str(), "terrarium");
        assert_eq!(TerrainEncoding::TerrainRgb.as_str(), "terrainrgb");
        assert_eq!(TerrainEncoding::Terrarium.to_string(), "terrarium");
        assert_eq!(TerrainEncoding::TerrainRgb.to_string(), "terrainrgb");

        for (raw, expected) in [
            ("terrarium", TerrainEncoding::Terrarium),
            ("  TERRARIUM ", TerrainEncoding::Terrarium),
            ("terrainrgb", TerrainEncoding::TerrainRgb),
            ("terrain-rgb", TerrainEncoding::TerrainRgb),
            ("Terrain-RGB", TerrainEncoding::TerrainRgb),
            ("mapbox", TerrainEncoding::TerrainRgb),
            (" MapBox\t", TerrainEncoding::TerrainRgb),
        ] {
            assert_eq!(TerrainEncoding::parse(raw), Some(expected), "raw={raw:?}");
            assert_eq!(raw.parse::<TerrainEncoding>().unwrap(), expected, "raw={raw:?}");
        }

        for bad in ["", "   ", "png", "dem", "terrain_rgb"] {
            assert_eq!(TerrainEncoding::parse(bad), None, "bad={bad:?}");
            assert!(bad.parse::<TerrainEncoding>().is_err(), "bad={bad:?}");
        }
    }

    #[test]
    fn compression_codec_roundtrip_and_max_bytes_rejection() {
        let payload = b"cogzilla unified CompressionCodec payload -- repeated text ".repeat(32);

        let codecs: &[(CompressionCodec, i32)] = &[
            #[cfg(feature = "deflate")]
            (CompressionCodec::Deflate, 6),
            #[cfg(feature = "deflate")]
            (CompressionCodec::Gzip, 6),
            #[cfg(all(feature = "zstd", feature = "c-codecs", not(target_arch = "wasm32")))]
            (CompressionCodec::Zstd, 3),
            #[cfg(feature = "brotli")]
            (CompressionCodec::Brotli, 4),
        ];

        for &(codec, level) in codecs {
            let compressed = codec.compress(&payload, level).unwrap();
            assert!(!compressed.is_empty(), "{codec:?} produced empty stream");

            // Exact and larger caps succeed.
            assert_eq!(
                codec.decompress(&compressed, payload.len()).unwrap(),
                payload,
                "{codec:?} exact-cap roundtrip"
            );
            assert_eq!(
                codec.decompress(&compressed, payload.len() * 4).unwrap(),
                payload,
                "{codec:?} generous-cap roundtrip"
            );

            // Smaller cap and zero cap reject with CodecError.
            let err_small: CodecError = codec.decompress(&compressed, 16).unwrap_err();
            assert!(
                !err_small.to_string().is_empty(),
                "{codec:?} small-cap error should have display text"
            );
            let err_zero: CodecError = codec.decompress(&compressed, 0).unwrap_err();
            assert!(
                !err_zero.to_string().is_empty(),
                "{codec:?} zero-cap error should have display text"
            );
        }

        #[cfg(not(all(feature = "zstd", feature = "c-codecs", not(target_arch = "wasm32"))))]
        {
            assert!(matches!(
                CompressionCodec::Zstd.compress(&payload, 3),
                Err(CodecError::Unsupported(_))
            ));
        }

        #[cfg(not(feature = "deflate"))]
        {
            assert!(matches!(
                CompressionCodec::Deflate.compress(&payload, 6),
                Err(CodecError::Unsupported(_))
            ));
            assert!(matches!(
                CompressionCodec::Deflate.decompress(&payload, 64),
                Err(CodecError::Unsupported(_))
            ));
        }

        #[cfg(not(feature = "brotli"))]
        {
            assert!(matches!(
                CompressionCodec::Brotli.compress(&payload, 4),
                Err(CodecError::Unsupported(_))
            ));
            assert!(matches!(
                CompressionCodec::Brotli.decompress(&payload, 64),
                Err(CodecError::Unsupported(_))
            ));
        }
    }

    /// Minimal TIFF MSB-first early-change LZW encoder for codec regression tests.
    fn encode_tiff_lzw(data: &[u8]) -> Vec<u8> {
        const CLEAR: u16 = 256;
        const EOI: u16 = 257;
        let mut out = Vec::new();
        let mut bit_buf: u64 = 0;
        let mut bit_count: u32 = 0;
        let push_code = |code: u16, bits: u32, buf: &mut u64, cnt: &mut u32, dst: &mut Vec<u8>| {
            *buf = (*buf << bits) | u64::from(code);
            *cnt += bits;
            while *cnt >= 8 {
                *cnt -= 8;
                dst.push((*buf >> *cnt) as u8);
            }
        };

        let mut table: std::collections::HashMap<(u16, u8), u16> = std::collections::HashMap::new();
        let mut next_code: u16 = 258;
        let mut code_bits: u32 = 9;
        push_code(CLEAR, code_bits, &mut bit_buf, &mut bit_count, &mut out);

        if let Some((&first, rest)) = data.split_first() {
            let mut prefix = u16::from(first);
            for &b in rest {
                if let Some(&entry) = table.get(&(prefix, b)) {
                    prefix = entry;
                } else {
                    push_code(prefix, code_bits, &mut bit_buf, &mut bit_count, &mut out);
                    if next_code < 4094 {
                        table.insert((prefix, b), next_code);
                        next_code += 1;
                        // TIFF LZW early-change: encoder is 1 code ahead of decoder, so bump
                        // when `next_code == 2^code_bits` (decoder bumps at `2^code_bits - 1`).
                        if next_code == (1u16 << code_bits) && code_bits < 12 {
                            code_bits += 1;
                        }
                    } else {
                        push_code(CLEAR, code_bits, &mut bit_buf, &mut bit_count, &mut out);
                        table.clear();
                        next_code = 258;
                        code_bits = 9;
                    }
                    prefix = u16::from(b);
                }
            }
            push_code(prefix, code_bits, &mut bit_buf, &mut bit_count, &mut out);
        }
        push_code(EOI, code_bits, &mut bit_buf, &mut bit_count, &mut out);
        if bit_count > 0 {
            out.push((bit_buf << (8 - bit_count)) as u8);
        }
        out
    }

    /// Minimal PackBits literal encoder for codec regression tests.
    fn encode_packbits_literals(data: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        for chunk in data.chunks(128) {
            out.push((chunk.len() - 1) as u8);
            out.extend_from_slice(chunk);
        }
        out
    }

    #[test]
    fn short_tile_and_strip_decodes_return_size_mismatch_1190() {
        let tile_w = 256u32;
        let tile_h = 256u32;
        let full_len = (tile_w * tile_h) as usize;
        let half_len = full_len / 2;
        let full_raw: Vec<u8> = (0..full_len)
            .map(|i| (((i * 31) ^ (i >> 3)) % 251 + 1) as u8)
            .collect();
        let half_raw = &full_raw[..half_len];

        let make_layout = |compression: Compression, predictor: Predictor, is_stripped: bool| {
            BlockLayout {
                tile_width: tile_w,
                tile_height: tile_h,
                samples_per_pixel: 1,
                sample_type: SampleType::Uint8,
                compression,
                predictor,
                planar_config: PlanarConfig::Chunky,
                byte_order: ByteOrder::Little,
                photometric: 1,
                extra_samples: Vec::new(),
                jpeg_tables: None,
                is_stripped,
                ycbcr: None,
            }
        };

        // 1. LZW: halved TileByteCounts (truncated stream) and valid short stream (with EOI)
        // must both return SizeMismatch, for both Predictor::None and Predictor::HorizontalInt,
        // and for both tiled and stripped layouts.
        let lzw_full = encode_tiff_lzw(&full_raw);
        let lzw_halved = &lzw_full[..lzw_full.len() / 2];
        let lzw_short_eoi = encode_tiff_lzw(half_raw);

        for is_stripped in [false, true] {
            for pred in [Predictor::None, Predictor::HorizontalInt] {
                let layout = make_layout(Compression::Lzw, pred, is_stripped);
                assert!(
                    decode_tile(&lzw_full, &layout, None).is_ok(),
                    "valid full LZW tile should decode (stripped={is_stripped}, pred={pred:?})"
                );
                assert!(
                    matches!(
                        decode_tile(lzw_halved, &layout, None),
                        Err(CodecError::SizeMismatch { expected, got })
                            if expected == full_len && got < full_len
                    ),
                    "halved LZW stream must fail with SizeMismatch (stripped={is_stripped}, pred={pred:?})"
                );
                assert!(
                    matches!(
                        decode_tile(&lzw_short_eoi, &layout, None),
                        Err(CodecError::SizeMismatch { expected, got })
                            if expected == full_len && got == half_len
                    ),
                    "short EOI LZW stream must fail with SizeMismatch (stripped={is_stripped}, pred={pred:?})"
                );
            }
        }

        // 2. Deflate: valid stream decoding to half a tile must return SizeMismatch.
        #[cfg(feature = "deflate")]
        {
            let deflate_full = CompressionCodec::Deflate.compress(&full_raw, 6).unwrap();
            let deflate_half = CompressionCodec::Deflate.compress(half_raw, 6).unwrap();
            for is_stripped in [false, true] {
                for pred in [Predictor::None, Predictor::HorizontalInt] {
                    let layout = make_layout(Compression::Deflate, pred, is_stripped);
                    assert!(decode_tile(&deflate_full, &layout, None).is_ok());
                    assert!(
                        matches!(
                            decode_tile(&deflate_half, &layout, None),
                            Err(CodecError::SizeMismatch { expected, got })
                                if expected == full_len && got == half_len
                        ),
                        "short Deflate stream must fail with SizeMismatch (stripped={is_stripped}, pred={pred:?})"
                    );
                }
            }
        }

        // 3. Zstd: valid stream decoding to half a tile must return SizeMismatch.
        #[cfg(all(feature = "zstd", feature = "c-codecs", not(target_arch = "wasm32")))]
        {
            let zstd_full = CompressionCodec::Zstd.compress(&full_raw, 3).unwrap();
            let zstd_half = CompressionCodec::Zstd.compress(half_raw, 3).unwrap();
            for is_stripped in [false, true] {
                for pred in [Predictor::None, Predictor::HorizontalInt] {
                    let layout = make_layout(Compression::Zstd, pred, is_stripped);
                    assert!(decode_tile(&zstd_full, &layout, None).is_ok());
                    assert!(
                        matches!(
                            decode_tile(&zstd_half, &layout, None),
                            Err(CodecError::SizeMismatch { expected, got })
                                if expected == full_len && got == half_len
                        ),
                        "short Zstd stream must fail with SizeMismatch (stripped={is_stripped}, pred={pred:?})"
                    );
                }
            }
        }

        // 4. Uncompressed and PackBits: short tiled AND short stripped payloads must return SizeMismatch.
        let packbits_full = encode_packbits_literals(&full_raw);
        let packbits_half = encode_packbits_literals(half_raw);
        for is_stripped in [false, true] {
            let raw_layout = make_layout(Compression::None, Predictor::None, is_stripped);
            assert!(decode_tile(&full_raw, &raw_layout, None).is_ok());
            assert!(matches!(
                decode_tile(half_raw, &raw_layout, None),
                Err(CodecError::SizeMismatch { expected, got })
                    if expected == full_len && got == half_len
            ));

            let pb_layout = make_layout(Compression::PackBits, Predictor::None, is_stripped);
            assert!(decode_tile(&packbits_full, &pb_layout, None).is_ok());
            assert!(matches!(
                decode_tile(&packbits_half, &pb_layout, None),
                Err(CodecError::SizeMismatch { expected, got })
                    if expected == full_len && got == half_len
            ));
        }

        // 5. Valid partial final strips (exact actual_rows < tile_height) continue to decode cleanly.
        let strip_w = 32u32;
        let rows_per_strip = 16u32;
        let actual_rows = 5u32;
        let partial_len = (strip_w * actual_rows) as usize;
        let partial_raw: Vec<u8> = (0..partial_len).map(|i| ((i * 7) % 250 + 1) as u8).collect();
        let make_strip_layout = |compression: Compression| BlockLayout {
            tile_width: strip_w,
            tile_height: rows_per_strip,
            samples_per_pixel: 1,
            sample_type: SampleType::Uint8,
            compression,
            predictor: Predictor::None,
            planar_config: PlanarConfig::Chunky,
            byte_order: ByteOrder::Little,
            photometric: 1,
            extra_samples: Vec::new(),
            jpeg_tables: None,
            is_stripped: true,
            ycbcr: None,
        };

        let mut strip_cases: Vec<(Compression, Vec<u8>)> = vec![
            (Compression::None, partial_raw.clone()),
            (Compression::PackBits, encode_packbits_literals(&partial_raw)),
            (Compression::Lzw, encode_tiff_lzw(&partial_raw)),
        ];
        #[cfg(feature = "deflate")]
        strip_cases.push((
            Compression::Deflate,
            CompressionCodec::Deflate.compress(&partial_raw, 6).unwrap(),
        ));
        #[cfg(all(feature = "zstd", feature = "c-codecs", not(target_arch = "wasm32")))]
        strip_cases.push((
            Compression::Zstd,
            CompressionCodec::Zstd.compress(&partial_raw, 3).unwrap(),
        ));

        for (comp, encoded) in strip_cases {
            let layout = make_strip_layout(comp);
            let tile = decode_tile_rows(&encoded, &layout, None, actual_rows).unwrap();
            assert_eq!(tile.bands[0].width, strip_w);
            assert_eq!(tile.bands[0].height, actual_rows);
            for (i, &px) in partial_raw.iter().enumerate() {
                assert_eq!(tile.bands[0].data.get_f32(i), f32::from(px));
            }
        }

        // 6. Internal mask tiles also reject short decodes instead of zero-filling transparency.
        let mask_raw = vec![255u8; 16 * 16];
        let mask_half = &mask_raw[..16 * 8];
        let make_mask = |compression: Compression| MaskBlockLayout {
            tile_width: 16,
            tile_height: 16,
            bits_per_sample: 8,
            compression,
            predictor: Predictor::None,
        };
        assert!(matches!(
            decode_mask_tile(mask_half, &make_mask(Compression::None)),
            Err(CodecError::SizeMismatch { expected: 256, got: 128 })
        ));
        assert!(matches!(
            decode_mask_tile(&encode_tiff_lzw(mask_half), &make_mask(Compression::Lzw)),
            Err(CodecError::SizeMismatch { expected: 256, got: 128 })
        ));
        assert!(matches!(
            decode_mask_tile(&encode_packbits_literals(mask_half), &make_mask(Compression::PackBits)),
            Err(CodecError::SizeMismatch { expected: 256, got: 128 })
        ));
        #[cfg(feature = "deflate")]
        assert!(matches!(
            decode_mask_tile(
                &CompressionCodec::Deflate.compress(mask_half, 6).unwrap(),
                &make_mask(Compression::Deflate)
            ),
            Err(CodecError::SizeMismatch { expected: 256, got: 128 })
        ));
        #[cfg(all(feature = "zstd", feature = "c-codecs", not(target_arch = "wasm32")))]
        assert!(matches!(
            decode_mask_tile(
                &CompressionCodec::Zstd.compress(mask_half, 3).unwrap(),
                &make_mask(Compression::Zstd)
            ),
            Err(CodecError::SizeMismatch { expected: 256, got: 128 })
        ));
    }

    #[test]
    fn decode_tile_rejects_unsupported_predictor_for_sample_type() {
        let make_layout = |sample_type: SampleType, predictor: Predictor| BlockLayout {
            tile_width: 8,
            tile_height: 4,
            samples_per_pixel: 1,
            sample_type,
            compression: Compression::None,
            predictor,
            planar_config: PlanarConfig::Chunky,
            byte_order: ByteOrder::Little,
            photometric: 1,
            extra_samples: Vec::new(),
            is_stripped: false,
            ycbcr: None,
            jpeg_tables: None,
        };

        // Predictor 3 (floating-point) is unsupported on all integer & complex-int sample types.
        for (st, expected_substr) in [
            (SampleType::Uint1, "uint1"),
            (SampleType::Uint4, "uint4"),
            (SampleType::Uint8, "uint8"),
            (SampleType::Int8, "int8"),
            (SampleType::Uint12, "uint12"),
            (SampleType::Uint16, "uint16"),
            (SampleType::Int16, "int16"),
            (SampleType::Uint32, "uint32"),
            (SampleType::Int32, "int32"),
            (SampleType::Uint64, "uint64"),
            (SampleType::Int64, "int64"),
            (SampleType::CInt16, "cint16"),
            (SampleType::CInt32, "cint32"),
        ] {
            let layout = make_layout(st, Predictor::FloatingPoint);
            let bytes = vec![0u8; st.row_bytes(8, 1).unwrap() * 4];
            let err = decode_tile(&bytes, &layout, None).unwrap_err();
            assert!(
                matches!(err, CodecError::Unsupported(_)),
                "expected CodecError::Unsupported for predictor 3 on {st:?}, got {err:?}"
            );
            let msg = err.to_string();
            assert!(
                msg.contains("predictor 3") && msg.contains(expected_substr),
                "error message must name both predictor and sample type, got: {msg}"
            );
        }

        // Predictor 2 (horizontal differencing) is unsupported on 1-, 4-, and 12-bit packed types.
        for (st, expected_substr) in [
            (SampleType::Uint1, "1-bit"),
            (SampleType::Uint4, "4-bit"),
            (SampleType::Uint12, "12-bit"),
        ] {
            let layout = make_layout(st, Predictor::HorizontalInt);
            let bytes = vec![0u8; st.row_bytes(8, 1).unwrap() * 4];
            let err = decode_tile(&bytes, &layout, None).unwrap_err();
            assert!(
                matches!(err, CodecError::Unsupported(_)),
                "expected CodecError::Unsupported for predictor 2 on {st:?}, got {err:?}"
            );
            let msg = err.to_string();
            assert!(
                msg.contains("predictor 2") && msg.contains(expected_substr),
                "error message must name both predictor and bit depth, got: {msg}"
            );
        }

        // Mask tiles: 1-bit masks reject predictors 2 & 3; 8-bit masks reject predictor 3.
        for (bps, pred, pred_str, type_str) in [
            (1u16, Predictor::HorizontalInt, "predictor 2", "1-bit"),
            (1u16, Predictor::FloatingPoint, "predictor 3", "1-bit"),
            (8u16, Predictor::FloatingPoint, "predictor 3", "uint8"),
        ] {
            let mask = MaskBlockLayout {
                tile_width: 8,
                tile_height: 4,
                bits_per_sample: bps,
                compression: Compression::None,
                predictor: pred,
            };
            let bytes = vec![0u8; if bps == 1 { 4 } else { 32 }];
            let err = decode_mask_tile(&bytes, &mask).unwrap_err();
            let msg = err.to_string();
            assert!(
                matches!(err, CodecError::Unsupported(_))
                    && msg.contains(pred_str)
                    && msg.contains(type_str),
                "expected Unsupported naming {pred_str} and {type_str}, got: {msg}"
            );
        }

        // Valid combinations continue to decode cleanly.
        for (st, pred) in [
            (SampleType::Uint8, Predictor::HorizontalInt),
            (SampleType::Uint16, Predictor::HorizontalInt),
            (SampleType::Int32, Predictor::HorizontalInt),
            (SampleType::Float16, Predictor::FloatingPoint),
            (SampleType::Float32, Predictor::FloatingPoint),
            (SampleType::Float64, Predictor::FloatingPoint),
            (SampleType::CFloat32, Predictor::FloatingPoint),
            (SampleType::CFloat64, Predictor::FloatingPoint),
        ] {
            let layout = make_layout(st, pred);
            let bytes = vec![0u8; st.row_bytes(8, 1).unwrap() * 4];
            decode_tile(&bytes, &layout, None)
                .unwrap_or_else(|e| panic!("expected {pred:?} on {st:?} to succeed, got {e:?}"));
        }
    }

    #[test]
    fn codec_error_kind_classifies_every_variant() {
        let cases: &[(CodecError, ErrorKind)] = &[
            (CodecError::Deflate("bad stream".into()), ErrorKind::Corrupt),
            (CodecError::Brotli("bad stream".into()), ErrorKind::Corrupt),
            (CodecError::Zstd(1), ErrorKind::Corrupt),
            (CodecError::ZstdHeader("truncated frame"), ErrorKind::Corrupt),
            (CodecError::Lzw("invalid code"), ErrorKind::Corrupt),
            (CodecError::Jpeg("bad SOI".into()), ErrorKind::Corrupt),
            (CodecError::Png("bad CRC".into()), ErrorKind::Corrupt),
            (CodecError::Webp, ErrorKind::Corrupt),
            (CodecError::Lerc("bad header".into()), ErrorKind::Corrupt),
            (CodecError::Jxl("bad codestream".into()), ErrorKind::Corrupt),
            (
                CodecError::Unsupported("compression 99".into()),
                ErrorKind::Unsupported,
            ),
            (
                CodecError::SizeMismatch {
                    expected: 64,
                    got: 32,
                },
                ErrorKind::Corrupt,
            ),
            (
                CodecError::OutputLimitExceeded { limit: 1024 },
                ErrorKind::LimitExceeded,
            ),
        ];

        for (err, expected) in cases {
            assert_eq!(err.kind(), *expected, "unexpected kind for {err:?}");
        }
    }

    #[test]
    fn packbits_decodes_literals_repeats_noop_and_rejects_truncated_runs() {
        // Mixed PackBits stream:
        //   0x02 (literal 3 bytes): 10, 20, 30
        //   0x80 (-128 = no-op, skipped)
        //   0xFD (-3 => repeat 1 - (-3) = 4 times): 0xAA
        //   0x00 (literal 1 byte): 99
        let stream = [0x02u8, 10, 20, 30, 0x80, 0xFD, 0xAA, 0x00, 99];
        let mut dst = [0u8; 8];
        let n = decode_packbits(&stream, &mut dst).unwrap();
        assert_eq!(n, 8);
        assert_eq!(dst, [10, 20, 30, 0xAA, 0xAA, 0xAA, 0xAA, 99]);

        // Repeat run longer than remaining dst clamps safely without OOB.
        let overflow_repeat = [0xF0u8, 0x55]; // repeat 17 times into 4-byte dst
        let mut small = [0u8; 4];
        assert_eq!(decode_packbits(&overflow_repeat, &mut small).unwrap(), 4);
        assert_eq!(small, [0x55; 4]);

        // Truncated literal run (header claims 5 bytes, only 2 present) -> Err(CodecError::Deflate)
        let trunc_lit = [0x04u8, 1, 2];
        assert!(matches!(
            decode_packbits(&trunc_lit, &mut dst),
            Err(CodecError::Deflate(_))
        ));

        // Truncated repeat run (missing value byte after -2 header) -> Err(CodecError::Deflate)
        let trunc_rep = [0xFEu8];
        assert!(matches!(
            decode_packbits(&trunc_rep, &mut dst),
            Err(CodecError::Deflate(_))
        ));
    }

    #[test]
    fn decompress_output_limit_and_corrupt_streams_across_codecs() {
        let payload = b"cogzilla deterministic codec limit & corruption test payload ".repeat(16);

        #[cfg(feature = "deflate")]
        {
            // Gzip exact boundary vs off-by-one OutputLimitExceeded
            let gz = compress_gzip(&payload).unwrap();
            assert_eq!(
                decompress_gzip_limited(&gz, payload.len()).unwrap(),
                payload
            );
            assert!(matches!(
                decompress_gzip_limited(&gz, payload.len() - 1),
                Err(CodecError::OutputLimitExceeded { limit }) if limit == payload.len() - 1
            ));
            // Truncated gzip & corrupted CRC32 trailer
            assert!(matches!(
                decompress_gzip_limited(&gz[..gz.len() / 2], payload.len()),
                Err(CodecError::Deflate(_))
            ));
            let mut corrupt_gz = gz.clone();
            let crc_idx = corrupt_gz.len() - 6;
            corrupt_gz[crc_idx] ^= 0xFF;
            assert!(matches!(
                decompress_gzip_limited(&corrupt_gz, payload.len()),
                Err(CodecError::Deflate(_))
            ));

            // Zlib truncated & corrupted Adler-32 trailer
            let zl = compress_zlib(&payload).unwrap();
            assert!(matches!(
                CompressionCodec::Deflate.decompress(&zl[..zl.len() / 2], payload.len()),
                Err(CodecError::Deflate(_))
            ));
            let mut corrupt_zl = zl.clone();
            let adler_idx = corrupt_zl.len() - 1;
            corrupt_zl[adler_idx] ^= 0xFF;
            assert!(matches!(
                CompressionCodec::Deflate.decompress(&corrupt_zl, payload.len()),
                Err(CodecError::Deflate(_))
            ));
        }

        #[cfg(feature = "brotli")]
        {
            let br = compress_brotli(&payload).unwrap();
            assert_eq!(brotli_to_vec(&br, payload.len()).unwrap(), payload);
            assert!(matches!(
                brotli_to_vec(&br, payload.len() - 1),
                Err(CodecError::OutputLimitExceeded { limit }) if limit == payload.len() - 1
            ));
            assert!(matches!(
                decompress_brotli_limited(&br, payload.len() - 1),
                Err(CodecError::OutputLimitExceeded { limit }) if limit == payload.len() - 1
            ));
            // Truncated brotli stream
            assert!(matches!(
                brotli_to_vec(&br[..br.len() / 2], payload.len()),
                Err(CodecError::Brotli(_))
            ));
        }

        #[cfg(all(feature = "zstd", feature = "c-codecs", not(target_arch = "wasm32")))]
        {
            let zs = compress_zstd(&payload, 3).unwrap();
            assert!(decompress_zstd_limited(&zs, payload.len() - 1).is_err());
            assert!(decompress_zstd_limited(&zs[..zs.len() / 2], payload.len()).is_err());
            let mut corrupt_zs = zs.clone();
            let last = corrupt_zs.len() - 1;
            corrupt_zs[last] ^= 0xFF;
            assert!(decompress_zstd_limited(&corrupt_zs, payload.len()).is_err());
        }

        // Suppress unused variable warning when compiled with --no-default-features.
        let _ = &payload;
    }

    #[test]
    fn corrupt_jpeg_and_deflate_errors_use_display_formatting() {
        #[cfg(feature = "jpeg")]
        {
            let err = decode_jpeg_image(b"not a valid jpeg").unwrap_err();
            let msg = err.to_string();
            assert!(!msg.is_empty(), "JPEG error display should be non-empty");
            assert!(
                !msg.contains("FormatStatic(") && !msg.contains("Format(\""),
                "JPEG error should use Display rather than Debug dump: {msg}"
            );
        }

        #[cfg(feature = "deflate")]
        {
            // Valid zlib header (0x78, 0x9c) followed by corrupt compressed payload.
            let corrupt_zlib = [0x78u8, 0x9c, 0xff, 0xff, 0xff, 0xff, 0x00, 0x00];
            let err = CompressionCodec::Deflate
                .decompress(&corrupt_zlib, 64)
                .unwrap_err();
            let msg = err.to_string();
            assert!(!msg.is_empty(), "Deflate error display should be non-empty");
            assert!(
                !msg.contains("BadData")
                    && !msg.contains("InsufficientSpace")
                    && !msg.contains("Zlib")
                    && !msg.contains("Gzip"),
                "Deflate error should use Display and lowercase wrapper label rather than Debug dump: {msg}"
            );
        }
    }
}
