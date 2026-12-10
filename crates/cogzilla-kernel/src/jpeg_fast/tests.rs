use super::*;

#[cfg(any(
    all(feature = "mozjpeg", not(target_arch = "wasm32")),
    feature = "jpeg-encode"
))]
#[test]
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

#[cfg(any(
    all(feature = "mozjpeg", not(target_arch = "wasm32")),
    feature = "jpeg-encode"
))]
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
    assert!(matches!(
        try_encode_jpeg_gray(16, 16, &[0u8; 10], 85),
        Err(CodecError::SizeMismatch {
            expected: 256,
            got: 10
        })
    ));
    assert!(matches!(
        try_encode_jpeg_rgba_as(16, 16, &[0u8; 10], 85, false),
        Err(CodecError::SizeMismatch {
            expected: 1024,
            got: 10
        })
    ));

    // Valid buffers succeed with SOI..EOI JPEG bytes
    let rgb = vec![42u8; 16 * 16 * 3];
    let jpg_rgb = try_encode_jpeg_rgb(16, 16, &rgb, 85).expect("valid RGB JPEG");
    assert!(jpg_rgb.starts_with(&[0xFF, 0xD8, 0xFF]));
    assert!(jpg_rgb.ends_with(&[0xFF, 0xD9]));

    let rgba = vec![200u8; 16 * 16 * 4];
    let jpg_rgba = try_encode_jpeg_rgba_as(16, 16, &rgba, 85, false).expect("valid RGBA JPEG");
    assert!(jpg_rgba.starts_with(&[0xFF, 0xD8, 0xFF]));
    assert!(jpg_rgba.ends_with(&[0xFF, 0xD9]));
}
