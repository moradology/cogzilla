//! JPEG-XL (`.jxl`, ISO/IEC 18181-1) Modular tile encoding via `cogzilla-codec::jxl_encode`.
//!
//! Built only with the `jxl-encode` feature on non-`wasm32` targets; without it every encode
//! returns empty bytes, matching [`crate::avif`] and [`crate::webp_fast`].

use bytes::Bytes;

/// Encode a packed RGBA8 `width x height` buffer as Modular JPEG-XL.
///
/// Alpha is straight (`alpha_associated = false`); fully transparent pixels get zero RGB so edges
/// show no dark fringe, and the alpha extra channel is omitted when every pixel is opaque.
pub fn encode_jxl_rgba(
    width: u32,
    height: u32,
    rgba: &[u8],
    quality: Option<f32>,
    lossless: bool,
) -> Bytes {
    imp::encode_rgba(width, height, rgba, quality, lossless)
}

/// Encode a packed RGB8 `width x height` buffer as Modular JPEG-XL.
pub fn encode_jxl_rgb(
    width: u32,
    height: u32,
    rgb: &[u8],
    quality: Option<f32>,
    lossless: bool,
) -> Bytes {
    imp::encode_rgb(width, height, rgb, quality, lossless)
}

/// Encode a packed 8-bit grayscale (`width x height` bytes) buffer as Modular JPEG-XL.
pub fn encode_jxl_gray(
    width: u32,
    height: u32,
    gray: &[u8],
    quality: Option<f32>,
    lossless: bool,
) -> Bytes {
    imp::encode_gray(width, height, gray, quality, lossless)
}

/// Encode an RGBA8 buffer whose RGB channels are grey (`R == G == B` where `A > 0`) as compact
/// 1-channel (`L`) or 2-channel (`LA`) Modular JPEG-XL.
pub fn encode_jxl_grey_rgba(
    width: u32,
    height: u32,
    rgba: &[u8],
    all_opaque: bool,
    quality: Option<f32>,
    lossless: bool,
) -> Bytes {
    imp::encode_grey_rgba(width, height, rgba, all_opaque, quality, lossless)
}

/// Fully transparent JPEG-XL tile, cached statically per common tile size (`256` and `512`).
pub fn empty_transparent_jxl(size: u32) -> Bytes {
    imp::empty_transparent(size)
}

#[cfg(all(feature = "jxl-encode", not(target_arch = "wasm32")))]
mod imp {
    use std::sync::OnceLock;

    use bytes::Bytes;
    use cogzilla_codec::jxl_encode::{
        JxlBitDepth, JxlEncodeOptions, JxlPlanes, encode_jxl_empty_rgba8, encode_jxl_gray_alpha8,
        encode_jxl_planes, encode_jxl_rgb8, encode_jxl_rgba8,
    };

    pub(super) fn empty_transparent(size: u32) -> Bytes {
        static JXL_256: OnceLock<Bytes> = OnceLock::new();
        static JXL_512: OnceLock<Bytes> = OnceLock::new();
        let build = |n: u32| {
            if n == 0 || n > 16_384 {
                return Bytes::new();
            }
            encode_jxl_empty_rgba8(n, n).map_or_else(|_| Bytes::new(), Bytes::from)
        };
        match size {
            256 => JXL_256.get_or_init(|| build(256)).clone(),
            512 => JXL_512.get_or_init(|| build(512)).clone(),
            other => build(other),
        }
    }

    pub(super) fn encode_rgba(
        w: u32,
        h: u32,
        rgba: &[u8],
        quality: Option<f32>,
        lossless: bool,
    ) -> Bytes {
        encode_jxl_rgba8(rgba, w, h, quality, lossless).map_or_else(|_| Bytes::new(), Bytes::from)
    }

    pub(super) fn encode_rgb(
        w: u32,
        h: u32,
        rgb: &[u8],
        quality: Option<f32>,
        lossless: bool,
    ) -> Bytes {
        encode_jxl_rgb8(rgb, w, h, quality, lossless).map_or_else(|_| Bytes::new(), Bytes::from)
    }

    pub(super) fn encode_gray(
        w: u32,
        h: u32,
        gray: &[u8],
        quality: Option<f32>,
        lossless: bool,
    ) -> Bytes {
        encode_jxl_planes(
            JxlPlanes::U8(&[gray]),
            w,
            h,
            JxlBitDepth::Uint8,
            JxlEncodeOptions {
                quality,
                lossless,
                has_alpha: false,
            },
        )
        .map_or_else(|_| Bytes::new(), Bytes::from)
    }

    pub(super) fn encode_grey_rgba(
        w: u32,
        h: u32,
        rgba: &[u8],
        all_opaque: bool,
        quality: Option<f32>,
        lossless: bool,
    ) -> Bytes {
        let Some(pixels) = (w as usize).checked_mul(h as usize) else {
            return Bytes::new();
        };
        let Some(expected) = pixels.checked_mul(4) else {
            return Bytes::new();
        };
        if w == 0 || h == 0 || rgba.len() < expected {
            return Bytes::new();
        }
        let src = &rgba[..expected];
        if all_opaque || src.chunks_exact(4).all(|p| p[3] == 255) {
            let gray: Vec<u8> = src
                .chunks_exact(4)
                .map(|p| if p[3] == 0 { 0 } else { p[0] })
                .collect();
            encode_gray(w, h, &gray, quality, lossless)
        } else {
            let mut ga = Vec::with_capacity(pixels * 2);
            for p in src.chunks_exact(4) {
                ga.push(if p[3] == 0 { 0 } else { p[0] });
                ga.push(p[3]);
            }
            encode_jxl_gray_alpha8(&ga, w, h, quality, lossless)
                .map_or_else(|_| Bytes::new(), Bytes::from)
        }
    }
}

#[cfg(not(all(feature = "jxl-encode", not(target_arch = "wasm32"))))]
mod imp {
    use bytes::Bytes;

    pub(super) fn empty_transparent(_: u32) -> Bytes {
        Bytes::new()
    }

    pub(super) fn encode_rgba(_: u32, _: u32, _: &[u8], _: Option<f32>, _: bool) -> Bytes {
        Bytes::new()
    }

    pub(super) fn encode_rgb(_: u32, _: u32, _: &[u8], _: Option<f32>, _: bool) -> Bytes {
        Bytes::new()
    }

    pub(super) fn encode_gray(_: u32, _: u32, _: &[u8], _: Option<f32>, _: bool) -> Bytes {
        Bytes::new()
    }

    pub(super) fn encode_grey_rgba(
        _: u32,
        _: u32,
        _: &[u8],
        _: bool,
        _: Option<f32>,
        _: bool,
    ) -> Bytes {
        Bytes::new()
    }
}

#[cfg(all(test, feature = "jxl-encode", not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use crate::render::OutputFormat;

    #[test]
    fn jxl_encodes_empty_opaque_and_transparent_tiles() {
        let empty = empty_transparent_jxl(256);
        assert!(empty.len() >= 10 && empty.len() <= 64);
        assert_eq!(&empty[..2], &[0xFF, 0x0A]);
        // Cached OnceLock pointer equality on repeated 256 call:
        assert_eq!(empty.as_ptr(), empty_transparent_jxl(256).as_ptr());

        let n = 32usize;
        let rgba: Vec<u8> = (0..n * n)
            .flat_map(|i| [(i % 251) as u8, 90, 200, 255])
            .collect();
        let opaque = encode_jxl_rgba(32, 32, &rgba, None, true);
        assert_eq!(&opaque[..2], &[0xFF, 0x0A]);

        let f: OutputFormat = "jxl".parse().unwrap();
        assert_eq!(
            f,
            OutputFormat::Jxl {
                quality: None,
                lossless: true
            }
        );
        assert_eq!(f.as_str(), "jxl");

        // Large 4096 and 16384 empty tiles encode directly without allocating raw RGBA buffers.
        let empty_16k = empty_transparent_jxl(16_384);
        assert!(!empty_16k.is_empty() && empty_16k.len() <= 4096);
        assert_eq!(&empty_16k[..2], &[0xFF, 0x0A]);
    }
}
