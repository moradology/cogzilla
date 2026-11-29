use std::sync::OnceLock;

use bytes::Bytes;

/// Encode an RGB8 buffer to a Modular JPEG-XL codestream (`lossless` or quantized near-lossless).
pub fn encode_jxl_rgb(
    width: u32,
    height: u32,
    rgb: &[u8],
    quality: Option<f32>,
    lossless: bool,
) -> Bytes {
    let out = cogzilla_codec::jxl_encode::encode_jxl_rgb_u8(width, height, rgb, quality, lossless);
    Bytes::from(out)
}

/// Encode an RGBA8 buffer (straight alpha) to a Modular JPEG-XL codestream.
/// Automatically omits the alpha channel when all pixels are opaque (`a == 255`).
pub fn encode_jxl_rgba(
    width: u32,
    height: u32,
    rgba: &[u8],
    quality: Option<f32>,
    lossless: bool,
) -> Bytes {
    let out =
        cogzilla_codec::jxl_encode::encode_jxl_rgba_u8(width, height, rgba, quality, lossless);
    Bytes::from(out)
}

/// Encode a greyscale RGBA8 tile (where opaque pixels have `r == g == b`) to 1-channel (opaque)
/// or 2-channel (`LA`) Modular JPEG-XL.
pub fn encode_jxl_grey_rgba(
    width: u32,
    height: u32,
    rgba: &[u8],
    all_opaque: bool,
    quality: Option<f32>,
    lossless: bool,
) -> Bytes {
    let npix = (width as usize).saturating_mul(height as usize);
    if width == 0 || height == 0 || rgba.len() < npix.saturating_mul(4) {
        return Bytes::new();
    }
    let mut gray = Vec::with_capacity(npix);
    if all_opaque {
        for px in rgba[..npix * 4].chunks_exact(4) {
            gray.push(px[0]);
        }
        return Bytes::from(cogzilla_codec::jxl_encode::encode_jxl_gray_u8(
            width, height, &gray, None, quality, lossless,
        ));
    }
    let mut alpha = Vec::with_capacity(npix);
    for px in rgba[..npix * 4].chunks_exact(4) {
        gray.push(if px[3] == 0 { 0 } else { px[0] });
        alpha.push(px[3]);
    }
    Bytes::from(cogzilla_codec::jxl_encode::encode_jxl_gray_u8(
        width,
        height,
        &gray,
        Some(&alpha),
        quality,
        lossless,
    ))
}

/// Pre-encoded static transparent JPEG-XL for instant empty/nodata tile responses.
pub fn empty_transparent_jxl(size: u32) -> Bytes {
    match size {
        256 => {
            static JXL_256: OnceLock<Bytes> = OnceLock::new();
            JXL_256
                .get_or_init(|| {
                    let raw = vec![0u8; 256 * 256 * 4];
                    encode_jxl_rgba(256, 256, &raw, None, true)
                })
                .clone()
        }
        512 => {
            static JXL_512: OnceLock<Bytes> = OnceLock::new();
            JXL_512
                .get_or_init(|| {
                    let raw = vec![0u8; 512 * 512 * 4];
                    encode_jxl_rgba(512, 512, &raw, None, true)
                })
                .clone()
        }
        other => {
            let raw = vec![0u8; (other as usize) * (other as usize) * 4];
            encode_jxl_rgba(other, other, &raw, None, true)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jxl_fast_encodes_rgb_rgba_grey_and_empty() {
        let rgb = vec![120u8; 32 * 32 * 3];
        let j_rgb = encode_jxl_rgb(32, 32, &rgb, None, true);
        assert!(j_rgb.starts_with(&[0xFF, 0x0A]));

        let mut rgba = vec![200u8; 32 * 32 * 4];
        rgba[3] = 0;
        let j_rgba = encode_jxl_rgba(32, 32, &rgba, Some(85.0), false);
        assert!(j_rgba.starts_with(&[0xFF, 0x0A]));

        let j_grey = encode_jxl_grey_rgba(32, 32, &rgba, false, None, true);
        assert!(j_grey.starts_with(&[0xFF, 0x0A]));

        let empty = empty_transparent_jxl(256);
        assert!(empty.starts_with(&[0xFF, 0x0A]));
    }
}
