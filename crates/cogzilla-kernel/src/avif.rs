//! AVIF (AV1 still image) tile encoding via the pure-Rust `ravif`/`rav1e` encoder.
//!
//! Built only with the `avif-encode` feature (never for wasm or Lambda); without it every
//! encode returns empty bytes.

use bytes::Bytes;
use std::sync::OnceLock;

/// Default AVIF quality (`1..=100`).
pub const DEFAULT_AVIF_QUALITY: u8 = 65;
/// Default rav1e speed (`1..=10`, higher is faster).
pub const DEFAULT_AVIF_SPEED: u8 = 8;

/// Encode a packed RGBA8 `width x height` buffer as AVIF.
///
/// Alpha is straight (unassociated); fully transparent pixels get zero RGB so edges show no
/// dark fringe, and the alpha plane is dropped when every pixel is opaque.
pub fn encode_avif_rgba(width: u32, height: u32, rgba: &[u8], quality: u8, speed: u8) -> Bytes {
    imp::encode(width, height, rgba, true, quality, speed)
}

/// Encode a packed RGB8 `width x height` buffer as AVIF.
pub fn encode_avif_rgb(width: u32, height: u32, rgb: &[u8], quality: u8, speed: u8) -> Bytes {
    imp::encode(width, height, rgb, false, quality, speed)
}

/// Fully transparent AVIF tile, cached per common tile size.
/// Returns empty bytes outside `1..=16_384` or when AVIF encoding is unavailable.
pub fn empty_transparent_avif(size: u32) -> Bytes {
    if !(1..=16_384).contains(&size)
        || !cfg!(all(feature = "avif-encode", not(target_arch = "wasm32")))
    {
        return Bytes::new();
    }
    static AVIF_256: OnceLock<Bytes> = OnceLock::new();
    static AVIF_512: OnceLock<Bytes> = OnceLock::new();
    let build = |n: u32| {
        let raw = vec![0u8; (n as usize) * (n as usize) * 4];
        encode_avif_rgba(n, n, &raw, DEFAULT_AVIF_QUALITY, DEFAULT_AVIF_SPEED)
    };
    match size {
        256 => AVIF_256.get_or_init(|| build(256)).clone(),
        512 => AVIF_512.get_or_init(|| build(512)).clone(),
        other => build(other),
    }
}

#[cfg(all(feature = "avif-encode", not(target_arch = "wasm32")))]
mod imp {
    use bytes::Bytes;
    use ravif::{AlphaColorMode, Encoder, Img, RGB8, RGBA8};

    pub(super) fn encode(
        w: u32,
        h: u32,
        data: &[u8],
        has_alpha: bool,
        quality: u8,
        speed: u8,
    ) -> Bytes {
        let (wu, hu) = (w as usize, h as usize);
        let bpp = if has_alpha { 4 } else { 3 };
        let Some(expected) = wu.checked_mul(hu).and_then(|n| n.checked_mul(bpp)) else {
            return Bytes::new();
        };
        if w == 0 || h == 0 || data.len() < expected {
            return Bytes::new();
        }
        let enc = Encoder::new()
            .with_quality(f32::from(quality.clamp(1, 100)))
            .with_alpha_quality(f32::from(quality.clamp(1, 100)))
            .with_speed(speed.clamp(1, 10))
            .with_num_threads(Some(1))
            .with_alpha_color_mode(AlphaColorMode::UnassociatedDirty);
        let data = &data[..expected];
        let opaque = !has_alpha || data.chunks_exact(4).all(|p| p[3] == 255);
        let res = if opaque {
            let px: Vec<RGB8> = data
                .chunks_exact(bpp)
                .map(|p| RGB8::new(p[0], p[1], p[2]))
                .collect();
            enc.encode_rgb(Img::new(&px[..], wu, hu))
        } else {
            let px: Vec<RGBA8> = data
                .chunks_exact(4)
                .map(|p| {
                    if p[3] == 0 {
                        RGBA8::new(0, 0, 0, 0)
                    } else {
                        RGBA8::new(p[0], p[1], p[2], p[3])
                    }
                })
                .collect();
            enc.encode_rgba(Img::new(&px[..], wu, hu))
        };
        res.map_or_else(|_| Bytes::new(), |e| Bytes::from(e.avif_file))
    }
}

#[cfg(not(all(feature = "avif-encode", not(target_arch = "wasm32"))))]
mod imp {
    use bytes::Bytes;

    pub(super) fn encode(_: u32, _: u32, _: &[u8], _: bool, _: u8, _: u8) -> Bytes {
        Bytes::new()
    }
}

#[cfg(all(test, feature = "avif-encode", not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use crate::render::OutputFormat;

    fn assert_avif(b: &[u8]) {
        assert!(b.len() > 32, "empty AVIF");
        assert_eq!(&b[4..8], b"ftyp");
        assert_eq!(&b[8..12], b"avif");
    }

    /// An alpha auxiliary image is signalled by an `auxC` property box.
    fn has_alpha_item(b: &[u8]) -> bool {
        b.windows(4).any(|w| w == b"auxC")
    }

    #[test]
    fn avif_encodes_opaque_and_transparent_rgba() {
        let n = 32usize;
        let mut rgba: Vec<u8> = (0..n * n)
            .flat_map(|i| [(i % 251) as u8, 90, 200, 255])
            .collect();
        let opaque = encode_avif_rgba(32, 32, &rgba, 65, 8);
        assert_avif(&opaque);
        assert!(
            !has_alpha_item(&opaque),
            "opaque RGBA must drop the alpha plane"
        );
        // Transparent border with garbage RGB under alpha == 0.
        for y in 0..n {
            for x in 0..n {
                if x < 4 || y < 4 {
                    rgba[(y * n + x) * 4..][..4].copy_from_slice(&[255, 0, 255, 0]);
                }
            }
        }
        let transparent = encode_avif_rgba(32, 32, &rgba, 65, 8);
        assert_avif(&transparent);
        assert!(
            has_alpha_item(&transparent),
            "transparent RGBA must carry an alpha item"
        );
        assert_avif(&empty_transparent_avif(256));
    }

    #[test]
    fn avif_output_format_round_trips() {
        let f: OutputFormat = "avif".parse().unwrap();
        assert_eq!(
            f,
            OutputFormat::Avif {
                quality: DEFAULT_AVIF_QUALITY,
                speed: DEFAULT_AVIF_SPEED
            }
        );
        assert_eq!(f.to_string().parse::<OutputFormat>().unwrap(), f);
    }
}
