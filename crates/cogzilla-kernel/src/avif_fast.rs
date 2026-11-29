use std::sync::OnceLock;

use bytes::Bytes;
use ravif::{AlphaColorMode, BitDepth, Encoder, Img, RGB8, RGBA8};

/// Encode an RGB8 buffer to AVIF via pure-Rust `ravif` / `rav1e` (`threads = Some(1)`).
/// `quality` is clamped to `1..=100` (default `80`), `speed` is clamped to `1..=10` (default `8`).
pub fn encode_avif_rgb(width: u32, height: u32, rgb: &[u8], quality: u8, speed: u8) -> Bytes {
    let w = width as usize;
    let h = height as usize;
    let Some(npix) = w.checked_mul(h) else {
        return Bytes::new();
    };
    let Some(expected) = npix.checked_mul(3) else {
        return Bytes::new();
    };
    if w == 0 || h == 0 || rgb.len() < expected {
        return Bytes::new();
    }

    let pixels: Vec<RGB8> = rgb[..expected]
        .chunks_exact(3)
        .map(|p| RGB8::new(p[0], p[1], p[2]))
        .collect();
    let enc = Encoder::new()
        .with_quality(f32::from(quality.clamp(1, 100)))
        .with_speed(speed.clamp(1, 10))
        .with_bit_depth(BitDepth::Eight)
        .with_num_threads(Some(1));
    match enc.encode_rgb(Img::new(&pixels, w, h)) {
        Ok(res) => Bytes::from(res.avif_file),
        Err(_) => Bytes::new(),
    }
}

/// Encode an RGBA8 buffer (straight alpha) to AVIF via pure-Rust `ravif` / `rav1e` (`threads = Some(1)`).
///
/// Uses `AlphaColorMode::UnassociatedClean` and zeros RGB on `a == 0` pixels so transparent areas
/// do not cause dark fringes or chroma bloat. When all pixels are opaque (`a == 255`), automatically
/// omits the auxiliary alpha plane via [`encode_avif_rgb`].
pub fn encode_avif_rgba(width: u32, height: u32, rgba: &[u8], quality: u8, speed: u8) -> Bytes {
    let w = width as usize;
    let h = height as usize;
    let Some(npix) = w.checked_mul(h) else {
        return Bytes::new();
    };
    let Some(expected) = npix.checked_mul(4) else {
        return Bytes::new();
    };
    if w == 0 || h == 0 || rgba.len() < expected {
        return Bytes::new();
    }

    let slice = &rgba[..expected];
    if slice.chunks_exact(4).all(|p| p[3] == 255) {
        let rgb: Vec<RGB8> = slice
            .chunks_exact(4)
            .map(|p| RGB8::new(p[0], p[1], p[2]))
            .collect();
        let enc = Encoder::new()
            .with_quality(f32::from(quality.clamp(1, 100)))
            .with_speed(speed.clamp(1, 10))
            .with_bit_depth(BitDepth::Eight)
            .with_num_threads(Some(1));
        return match enc.encode_rgb(Img::new(&rgb, w, h)) {
            Ok(res) => Bytes::from(res.avif_file),
            Err(_) => Bytes::new(),
        };
    }

    let pixels: Vec<RGBA8> = slice
        .chunks_exact(4)
        .map(|p| {
            if p[3] == 0 {
                RGBA8::new(0, 0, 0, 0)
            } else {
                RGBA8::new(p[0], p[1], p[2], p[3])
            }
        })
        .collect();
    let q = f32::from(quality.clamp(1, 100));
    let enc = Encoder::new()
        .with_quality(q)
        .with_alpha_quality(q)
        .with_speed(speed.clamp(1, 10))
        .with_bit_depth(BitDepth::Eight)
        .with_alpha_color_mode(AlphaColorMode::UnassociatedClean)
        .with_num_threads(Some(1));
    match enc.encode_rgba(Img::new(&pixels, w, h)) {
        Ok(res) => Bytes::from(res.avif_file),
        Err(_) => Bytes::new(),
    }
}

/// Pre-encoded static transparent AVIF for instant empty/nodata tile responses.
pub fn empty_transparent_avif(size: u32) -> Bytes {
    match size {
        256 => {
            static AVIF_256: OnceLock<Bytes> = OnceLock::new();
            AVIF_256
                .get_or_init(|| {
                    let raw = vec![0u8; 256 * 256 * 4];
                    encode_avif_rgba(256, 256, &raw, 80, 10)
                })
                .clone()
        }
        512 => {
            static AVIF_512: OnceLock<Bytes> = OnceLock::new();
            AVIF_512
                .get_or_init(|| {
                    let raw = vec![0u8; 512 * 512 * 4];
                    encode_avif_rgba(512, 512, &raw, 80, 10)
                })
                .clone()
        }
        other => {
            let raw = vec![0u8; (other as usize) * (other as usize) * 4];
            encode_avif_rgba(other, other, &raw, 80, 10)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn avif_encodes_valid_opaque_and_transparent_tiles() {
        let rgb: Vec<u8> = (0..(64 * 64 * 3)).map(|i| ((i * 7) % 256) as u8).collect();
        let avif_rgb = encode_avif_rgb(64, 64, &rgb, 80, 8);
        assert!(avif_rgb.len() > 32);
        assert_eq!(&avif_rgb[4..12], b"ftypavif");

        // Opaque RGBA omits alpha plane (check with zero-dirty transparent vs opaque)
        let opaque_rgba: Vec<u8> = (0..(64 * 64))
            .flat_map(|i| [(i % 256) as u8, ((i * 3) % 256) as u8, ((i * 5) % 256) as u8, 255])
            .collect();
        let avif_opaque = encode_avif_rgba(64, 64, &opaque_rgba, 80, 8);
        assert_eq!(&avif_opaque[4..12], b"ftypavif");

        // Translucent RGBA with dirty RGB behind a == 0 produces identical output to clean RGB=0
        let mut dirty_rgba = opaque_rgba.clone();
        let mut clean_rgba = opaque_rgba;
        for i in 0..(64 * 16) {
            dirty_rgba[i * 4] = 250;
            dirty_rgba[i * 4 + 1] = 10;
            dirty_rgba[i * 4 + 2] = 10;
            dirty_rgba[i * 4 + 3] = 0;
            clean_rgba[i * 4] = 0;
            clean_rgba[i * 4 + 1] = 0;
            clean_rgba[i * 4 + 2] = 0;
            clean_rgba[i * 4 + 3] = 0;
        }
        let enc_dirty = encode_avif_rgba(64, 64, &dirty_rgba, 80, 8);
        let enc_clean = encode_avif_rgba(64, 64, &clean_rgba, 80, 8);
        assert_eq!(enc_dirty, enc_clean);

        let empty = empty_transparent_avif(256);
        assert!(empty.len() > 32);
        assert_eq!(&empty[4..12], b"ftypavif");

        // Translucent/border 256x256 tile: AVIF shrinks dramatically vs WebP and PNG
        let mut border = vec![0u8; 256 * 256 * 4];
        for y in 0..256u32 {
            for x in 0..256u32 {
                let idx = ((y * 256 + x) * 4) as usize;
                if x < 48 || y < 48 {
                    // masked border with a == 0
                    continue;
                }
                let alpha = if x < 64 || y < 64 { 140 } else { 255 };
                let tex = ((x.wrapping_mul(17) ^ y.wrapping_mul(31)) & 63) as u8;
                border[idx] = ((80.0 + 60.0 * (x as f32 * 0.15).sin()) as u8).wrapping_add(tex);
                border[idx + 1] = ((110.0 + 70.0 * (y as f32 * 0.12).cos()) as u8).wrapping_add(tex / 2);
                border[idx + 2] = ((70.0 + 50.0 * ((x + y) as f32 * 0.09).sin()) as u8).wrapping_add(tex / 3);
                border[idx + 3] = alpha;
            }
        }
        let t0 = std::time::Instant::now();
        let avif_tile = encode_avif_rgba(256, 256, &border, 75, 8);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let webp_tile = crate::webp_fast::encode_webp_rgba(256, 256, &border, Some(82.0));
        let png_tile = crate::render::encode_rgba_tile(&border, 256, false, crate::render::OutputFormat::Png);
        assert!(
            avif_tile.len() * 100 <= png_tile.len() * 20,
            "avif={} vs png={} (elapsed={elapsed_ms:.2}ms)",
            avif_tile.len(),
            png_tile.len()
        );
        assert!(
            avif_tile.len() < webp_tile.len(),
            "avif={} vs webp={} (elapsed={elapsed_ms:.2}ms)",
            avif_tile.len(),
            webp_tile.len()
        );
    }
}
