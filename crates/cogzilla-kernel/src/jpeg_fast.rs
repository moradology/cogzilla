use std::cell::RefCell;
use std::sync::OnceLock;

use bytes::Bytes;
use cogzilla_codec::CodecError;
#[cfg(all(feature = "mozjpeg", not(target_arch = "wasm32")))]
use mozjpeg::{ColorSpace, Compress};

thread_local! {
    static JPEG_RGB_SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    #[cfg(all(feature = "mozjpeg", not(target_arch = "wasm32")))]
    static JPEG_OUT_SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// JPEG maximum dimension per ITU-T T.81 / libjpeg `JPEG_MAX_DIMENSION`.
const JPEG_MAX_DIMENSION: usize = 65_500;

fn validate_jpeg_buffer(
    width: u32,
    height: u32,
    channels: usize,
    actual_len: usize,
) -> Result<(usize, usize, usize), CodecError> {
    let (w, h) = (width as usize, height as usize);
    if w == 0 || h == 0 || w > JPEG_MAX_DIMENSION || h > JPEG_MAX_DIMENSION {
        return Err(CodecError::Jpeg(format!(
            "invalid JPEG dimensions {width}x{height} (must be 1..={JPEG_MAX_DIMENSION})"
        )));
    }
    let pixels = w.checked_mul(h).ok_or_else(|| {
        CodecError::Jpeg(format!("JPEG pixel count overflow for {width}x{height}"))
    })?;
    let expected = pixels.checked_mul(channels).ok_or_else(|| {
        CodecError::Jpeg(format!(
            "JPEG buffer size overflow for {width}x{height}x{channels}"
        ))
    })?;
    if actual_len < expected {
        return Err(CodecError::SizeMismatch {
            expected,
            got: actual_len,
        });
    }
    Ok((w, h, expected))
}

#[cfg(all(feature = "mozjpeg", not(target_arch = "wasm32")))]
fn try_encode_mozjpeg(
    width: u32,
    height: u32,
    color: ColorSpace,
    pixels: &[u8],
    quality: u8,
) -> Result<Bytes, CodecError> {
    let channels: usize = match color {
        ColorSpace::JCS_GRAYSCALE => 1,
        ColorSpace::JCS_RGB => 3,
        _ => {
            return Err(CodecError::Jpeg(
                "unsupported mozjpeg color space".to_string(),
            ));
        }
    };
    let (w, h, expected_len) = validate_jpeg_buffer(width, height, channels, pixels.len())?;
    let pixels = &pixels[..expected_len];
    JPEG_OUT_SCRATCH.with(|cell| {
        let mut out = cell.borrow_mut();
        out.clear();
        let target_cap = (pixels.len() / 6).max(16 * 1024);
        if out.capacity() < target_cap {
            out.reserve(target_cap);
        }
        let encoded =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> std::io::Result<()> {
                let mut comp = Compress::new(color);
                comp.set_fastest_defaults();
                comp.set_size(w, h);
                comp.set_quality(quality.clamp(1, 100) as f32);
                let mut started = comp.start_compress(&mut *out)?;
                started.write_scanlines(pixels)?;
                started.finish()?;
                Ok(())
            }));
        match encoded {
            Ok(Ok(())) => {}
            Ok(Err(io_err)) => {
                return Err(CodecError::Jpeg(format!("mozjpeg encode failed: {io_err}")));
            }
            Err(_) => {
                return Err(CodecError::Jpeg(
                    "mozjpeg encoder panicked during compression".to_string(),
                ));
            }
        }
        let bytes = Bytes::copy_from_slice(&out);
        if out.capacity() > 4 * 1024 * 1024 {
            *out = Vec::new();
        }
        Ok(bytes)
    })
}

#[cfg(all(
    not(all(feature = "mozjpeg", not(target_arch = "wasm32"))),
    feature = "jpeg-encode"
))]
fn try_encode_jpeg_pure_rust(
    width: u32,
    height: u32,
    color: jpeg_encoder::ColorType,
    pixels: &[u8],
    quality: u8,
) -> Result<Bytes, CodecError> {
    let channels: usize = match color {
        jpeg_encoder::ColorType::Luma => 1,
        jpeg_encoder::ColorType::Rgb => 3,
        _ => {
            return Err(CodecError::Jpeg(
                "unsupported jpeg-encoder color type".to_string(),
            ));
        }
    };
    let (_, _, expected_len) = validate_jpeg_buffer(width, height, channels, pixels.len())?;
    let (Ok(w), Ok(h)) = (u16::try_from(width), u16::try_from(height)) else {
        return Err(CodecError::Jpeg(format!(
            "invalid JPEG dimensions {width}x{height} (exceeds u16)"
        )));
    };
    let mut out = Vec::with_capacity((expected_len / 6).max(4 * 1024));
    let enc = jpeg_encoder::Encoder::new(&mut out, quality.clamp(1, 100));
    enc.encode(&pixels[..expected_len], w, h, color)
        .map_err(|e| CodecError::Jpeg(format!("jpeg-encoder failed: {e}")))?;
    Ok(Bytes::from(out))
}

#[cfg(all(feature = "mozjpeg", not(target_arch = "wasm32")))]
fn try_encode_jpeg_rgb_raw(
    width: u32,
    height: u32,
    rgb: &[u8],
    quality: u8,
) -> Result<Bytes, CodecError> {
    try_encode_mozjpeg(width, height, ColorSpace::JCS_RGB, rgb, quality)
}

#[cfg(all(
    not(all(feature = "mozjpeg", not(target_arch = "wasm32"))),
    feature = "jpeg-encode"
))]
fn try_encode_jpeg_rgb_raw(
    width: u32,
    height: u32,
    rgb: &[u8],
    quality: u8,
) -> Result<Bytes, CodecError> {
    try_encode_jpeg_pure_rust(width, height, jpeg_encoder::ColorType::Rgb, rgb, quality)
}

#[cfg(not(any(
    all(feature = "mozjpeg", not(target_arch = "wasm32")),
    feature = "jpeg-encode"
)))]
fn try_encode_jpeg_rgb_raw(
    _width: u32,
    _height: u32,
    _rgb: &[u8],
    _quality: u8,
) -> Result<Bytes, CodecError> {
    Err(CodecError::Jpeg(
        "JPEG encoding disabled (enable the `jpeg-encode` or `mozjpeg` feature)".to_string(),
    ))
}

/// Fallible counterpart to [`encode_jpeg_rgb`]: validates dimensions and buffer length and
/// propagates `mozjpeg` / `jpeg-encoder` failures as [`CodecError`] instead of returning empty bytes.
/// Automatically emits 1-component `Luma` JPEG when all pixels have `r == g == b`.
pub fn try_encode_jpeg_rgb(
    width: u32,
    height: u32,
    rgb: &[u8],
    quality: u8,
) -> Result<Bytes, CodecError> {
    let (w, h, _) = validate_jpeg_buffer(width, height, 3, rgb.len())?;
    let pixels = w * h;
    let is_gray = rgb
        .chunks_exact(3)
        .take(pixels)
        .all(|p| p[0] == p[1] && p[1] == p[2]);
    if is_gray {
        return JPEG_RGB_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            scratch.clear();
            scratch.resize(pixels, 0);
            for (src, dst) in rgb.chunks_exact(3).take(pixels).zip(scratch.iter_mut()) {
                *dst = src[0];
            }
            let encoded = try_encode_jpeg_gray(width, height, &scratch, quality);
            if scratch.capacity() > 4 * 1024 * 1024 {
                *scratch = Vec::new();
            }
            encoded
        });
    }
    try_encode_jpeg_rgb_raw(width, height, rgb, quality)
}

/// Encode an RGB8 buffer to JPEG via SIMD `mozjpeg` (baseline fastest).
/// Automatically emits 1-component `Luma` JPEG when all pixels have `r == g == b`.
pub fn encode_jpeg_rgb(width: u32, height: u32, rgb: &[u8], quality: u8) -> Bytes {
    match try_encode_jpeg_rgb(width, height, rgb, quality) {
        Ok(bytes) => bytes,
        Err(err) => {
            eprintln!("cogzilla-kernel: warning: encode_jpeg_rgb failed: {err}");
            Bytes::new()
        }
    }
}

/// Fallible counterpart to [`encode_jpeg_gray`]: encodes a 1-channel Grayscale (`Luma`) buffer
/// to JPEG and propagates dimension, buffer-length, or encoder errors as [`CodecError`].
#[cfg(all(feature = "mozjpeg", not(target_arch = "wasm32")))]
pub fn try_encode_jpeg_gray(
    width: u32,
    height: u32,
    gray: &[u8],
    quality: u8,
) -> Result<Bytes, CodecError> {
    try_encode_mozjpeg(width, height, ColorSpace::JCS_GRAYSCALE, gray, quality)
}

/// Fallible counterpart to [`encode_jpeg_gray`]: encodes a 1-channel Grayscale (`Luma`) buffer
/// to JPEG and propagates dimension, buffer-length, or encoder errors as [`CodecError`].
#[cfg(all(
    not(all(feature = "mozjpeg", not(target_arch = "wasm32"))),
    feature = "jpeg-encode"
))]
pub fn try_encode_jpeg_gray(
    width: u32,
    height: u32,
    gray: &[u8],
    quality: u8,
) -> Result<Bytes, CodecError> {
    try_encode_jpeg_pure_rust(width, height, jpeg_encoder::ColorType::Luma, gray, quality)
}

/// Fallible counterpart to [`encode_jpeg_gray`]: encodes a 1-channel Grayscale (`Luma`) buffer
/// to JPEG and propagates dimension, buffer-length, or encoder errors as [`CodecError`].
#[cfg(not(any(
    all(feature = "mozjpeg", not(target_arch = "wasm32")),
    feature = "jpeg-encode"
)))]
pub fn try_encode_jpeg_gray(
    _width: u32,
    _height: u32,
    _gray: &[u8],
    _quality: u8,
) -> Result<Bytes, CodecError> {
    Err(CodecError::Jpeg(
        "JPEG encoding disabled (enable the `jpeg-encode` or `mozjpeg` feature)".to_string(),
    ))
}

/// Encode a 1-channel Grayscale (`Luma`) buffer to JPEG (SIMD `mozjpeg` or pure-Rust `jpeg-encoder`).
pub fn encode_jpeg_gray(width: u32, height: u32, gray: &[u8], quality: u8) -> Bytes {
    match try_encode_jpeg_gray(width, height, gray, quality) {
        Ok(bytes) => bytes,
        Err(err) => {
            eprintln!("cogzilla-kernel: warning: encode_jpeg_gray failed: {err}");
            Bytes::new()
        }
    }
}

/// Fallible counterpart to [`encode_jpeg_rgba`]: encodes an RGBA8 buffer to JPEG (stripping alpha
/// onto black background), emitting 1-component `Luma` when `grey_if_grey` is true and all opaque
/// pixels are grayscale.
pub fn try_encode_jpeg_rgba_as(
    width: u32,
    height: u32,
    rgba: &[u8],
    quality: u8,
    grey_if_grey: bool,
) -> Result<Bytes, CodecError> {
    let (w, h, _) = validate_jpeg_buffer(width, height, 4, rgba.len())?;
    let pixels = w * h;
    let is_gray = grey_if_grey
        && rgba
            .chunks_exact(4)
            .take(pixels)
            .all(|p| p[3] == 0 || (p[0] == p[1] && p[1] == p[2]));
    JPEG_RGB_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        scratch.clear();
        let encoded = if is_gray {
            scratch.resize(pixels, 0);
            for (src, dst) in rgba.chunks_exact(4).take(pixels).zip(scratch.iter_mut()) {
                *dst = if src[3] != 0 { src[0] } else { 0 };
            }
            try_encode_jpeg_gray(width, height, &scratch, quality)
        } else {
            let needed = pixels.saturating_mul(3);
            scratch.resize(needed, 0);
            for (src, dst) in rgba
                .chunks_exact(4)
                .take(pixels)
                .zip(scratch.chunks_exact_mut(3))
            {
                if src[3] != 0 {
                    dst[0] = src[0];
                    dst[1] = src[1];
                    dst[2] = src[2];
                }
            }
            try_encode_jpeg_rgb_raw(width, height, &scratch, quality)
        };
        if scratch.capacity() > 4 * 1024 * 1024 {
            *scratch = Vec::new();
        }
        encoded
    })
}

/// Fallible counterpart to [`encode_jpeg_rgba`] (auto-detecting grayscale output).
pub fn try_encode_jpeg_rgba(
    width: u32,
    height: u32,
    rgba: &[u8],
    quality: u8,
) -> Result<Bytes, CodecError> {
    try_encode_jpeg_rgba_as(width, height, rgba, quality, true)
}

/// Encode an RGBA8 buffer to JPEG (stripping alpha onto black background, matching TiTiler).
/// Automatically emits a 1-component `Luma` JPEG when all opaque pixels are grayscale (`r==g==b`),
/// matching TiTiler's 1-band greyscale JPEG output and reducing size by ~30%.
/// Reuses a thread-local scratch buffer to avoid per-tile heap allocations.
pub fn encode_jpeg_rgba(width: u32, height: u32, rgba: &[u8], quality: u8) -> Bytes {
    encode_jpeg_rgba_as(width, height, rgba, quality, true)
}

/// [`encode_jpeg_rgba`], always in three components: for a caller that knows the picture
/// is of three bands, whatever its pixels happen to hold.
pub fn encode_jpeg_rgba_colour(width: u32, height: u32, rgba: &[u8], quality: u8) -> Bytes {
    encode_jpeg_rgba_as(width, height, rgba, quality, false)
}

fn encode_jpeg_rgba_as(width: u32, height: u32, rgba: &[u8], quality: u8, grey_if_grey: bool) -> Bytes {
    match try_encode_jpeg_rgba_as(width, height, rgba, quality, grey_if_grey) {
        Ok(bytes) => bytes,
        Err(err) => {
            eprintln!("cogzilla-kernel: warning: encode_jpeg_rgba_as failed: {err}");
            Bytes::new()
        }
    }
}

/// Pre-encoded static black JPEG for empty/out-of-bounds tiles.
pub fn empty_black_jpeg(size: u32) -> Bytes {
    match size {
        256 => {
            static JPG_256: OnceLock<Bytes> = OnceLock::new();
            JPG_256
                .get_or_init(|| encode_jpeg_rgb(256, 256, &vec![0u8; 256 * 256 * 3], 85))
                .clone()
        }
        512 => {
            static JPG_512: OnceLock<Bytes> = OnceLock::new();
            JPG_512
                .get_or_init(|| encode_jpeg_rgb(512, 512, &vec![0u8; 512 * 512 * 3], 85))
                .clone()
        }
        0 => Bytes::new(),
        other if other > 65_500 => Bytes::new(),
        other => {
            let Some(len) = (other as usize)
                .checked_mul(other as usize)
                .and_then(|px| px.checked_mul(3))
            else {
                return Bytes::new();
            };
            encode_jpeg_rgb(other, other, &vec![0u8; len], 85)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(any(
        all(feature = "mozjpeg", not(target_arch = "wasm32")),
        feature = "jpeg-encode"
    ))]
    fn mozjpeg_encodes_valid_rgb_gray_rgba_and_empty_black() {
        let mut rgb = vec![0u8; 64 * 64 * 3];
        for (i, px) in rgb.chunks_exact_mut(3).enumerate() {
            px[0] = (i & 0xff) as u8;
            px[1] = ((i * 3) & 0xff) as u8;
            px[2] = ((i * 7) & 0xff) as u8;
        }
        let jpg_rgb = encode_jpeg_rgb(64, 64, &rgb, 85);
        assert!(jpg_rgb.starts_with(&[0xFF, 0xD8, 0xFF]));
        assert!(jpg_rgb.ends_with(&[0xFF, 0xD9]));

        let gray: Vec<u8> = (0..64 * 64).map(|i| (i & 0xff) as u8).collect();
        let jpg_gray = encode_jpeg_gray(64, 64, &gray, 85);
        assert!(jpg_gray.starts_with(&[0xFF, 0xD8, 0xFF]));
        assert!(jpg_gray.ends_with(&[0xFF, 0xD9]));

        let rgba = vec![128u8; 32 * 32 * 4];
        let jpg_rgba = encode_jpeg_rgba(32, 32, &rgba, 85);
        assert!(jpg_rgba.starts_with(&[0xFF, 0xD8, 0xFF]));
        assert!(jpg_rgba.ends_with(&[0xFF, 0xD9]));

        let empty = empty_black_jpeg(256);
        assert!(empty.starts_with(&[0xFF, 0xD8, 0xFF]));
        assert!(empty.ends_with(&[0xFF, 0xD9]));
    }

    #[test]
    fn jpeg_encoders_reject_oversized_zero_and_short_buffers_without_panicking() {
        assert!(encode_jpeg_rgb(0, 64, &[], 85).is_empty());
        assert!(encode_jpeg_rgb(64, 0, &[], 85).is_empty());
        assert!(encode_jpeg_rgb(70_000, 1, &[0u8; 3], 85).is_empty());
        assert!(encode_jpeg_gray(70_000, 1, &[0u8; 1], 85).is_empty());
        assert!(encode_jpeg_rgb(16, 16, &[0u8; 10], 85).is_empty());
        assert!(encode_jpeg_gray(16, 16, &[0u8; 10], 85).is_empty());
        assert!(empty_black_jpeg(0).is_empty());
        assert!(empty_black_jpeg(70_000).is_empty());
    }

    #[test]
    fn try_encode_jpeg_returns_typed_errors_instead_of_empty_bytes() {
        // Zero and oversized dimensions return CodecError::Jpeg
        assert!(matches!(
            try_encode_jpeg_rgb(0, 64, &[], 85),
            Err(CodecError::Jpeg(_))
        ));
        assert!(matches!(
            try_encode_jpeg_rgb(64, 0, &[], 85),
            Err(CodecError::Jpeg(_))
        ));
        assert!(matches!(
            try_encode_jpeg_rgb(70_000, 1, &[0u8; 3], 85),
            Err(CodecError::Jpeg(_))
        ));
        assert!(matches!(
            try_encode_jpeg_gray(70_000, 1, &[0u8; 1], 85),
            Err(CodecError::Jpeg(_))
        ));
        assert!(matches!(
            try_encode_jpeg_rgba_as(0, 16, &[], 85, true),
            Err(CodecError::Jpeg(_))
        ));

        // Short buffers return CodecError::SizeMismatch with exact expected/got counts
        assert!(matches!(
            try_encode_jpeg_rgb(16, 16, &[0u8; 10], 85),
            Err(CodecError::SizeMismatch {
                expected: 768,
                got: 10
            })
        ));
        #[cfg(any(
            all(feature = "mozjpeg", not(target_arch = "wasm32")),
            feature = "jpeg-encode"
        ))]
        assert!(matches!(
            try_encode_jpeg_gray(16, 16, &[0u8; 10], 85),
            Err(CodecError::SizeMismatch {
                expected: 256,
                got: 10
            })
        ));
        #[cfg(not(any(
            all(feature = "mozjpeg", not(target_arch = "wasm32")),
            feature = "jpeg-encode"
        )))]
        assert!(matches!(
            try_encode_jpeg_gray(16, 16, &[0u8; 10], 85),
            Err(CodecError::Jpeg(ref msg)) if msg.contains("disabled")
        ));
        assert!(matches!(
            try_encode_jpeg_rgba_as(16, 16, &[0u8; 10], 85, false),
            Err(CodecError::SizeMismatch {
                expected: 1024,
                got: 10
            })
        ));

        // Valid buffers succeed with SOI..EOI JPEG bytes when an encoder feature is enabled,
        // or return a disabled-encoder CodecError::Jpeg when neither feature is enabled.
        let rgb = vec![42u8; 16 * 16 * 3];
        let rgba = vec![200u8; 16 * 16 * 4];
        #[cfg(any(
            all(feature = "mozjpeg", not(target_arch = "wasm32")),
            feature = "jpeg-encode"
        ))]
        {
            let jpg_rgb = try_encode_jpeg_rgb(16, 16, &rgb, 85).expect("valid RGB JPEG");
            assert!(jpg_rgb.starts_with(&[0xFF, 0xD8, 0xFF]));
            assert!(jpg_rgb.ends_with(&[0xFF, 0xD9]));

            let jpg_rgba =
                try_encode_jpeg_rgba_as(16, 16, &rgba, 85, false).expect("valid RGBA JPEG");
            assert!(jpg_rgba.starts_with(&[0xFF, 0xD8, 0xFF]));
            assert!(jpg_rgba.ends_with(&[0xFF, 0xD9]));
        }
        #[cfg(not(any(
            all(feature = "mozjpeg", not(target_arch = "wasm32")),
            feature = "jpeg-encode"
        )))]
        {
            assert!(matches!(
                try_encode_jpeg_rgb(16, 16, &rgb, 85),
                Err(CodecError::Jpeg(ref msg)) if msg.contains("disabled")
            ));
            assert!(matches!(
                try_encode_jpeg_rgba_as(16, 16, &rgba, 85, false),
                Err(CodecError::Jpeg(ref msg)) if msg.contains("disabled")
            ));
        }
    }
}
