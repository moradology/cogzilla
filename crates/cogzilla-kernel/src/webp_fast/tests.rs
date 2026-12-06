use super::*;

#[test]
fn fast_webp_encodes_valid_lossy_and_lossless_rgb_and_rgba() {
    let rgb: Vec<u8> = (0..(64 * 64 * 3)).map(|i| (i * 7 % 256) as u8).collect();
    let rgba: Vec<u8> = (0..(64 * 64 * 4)).map(|i| (i * 11 % 256) as u8).collect();

    for (bytes, expected_w, expected_h) in [
        (encode_webp_rgb(64, 64, &rgb, Some(82.0)), 64, 64),
        (encode_webp_rgb(64, 64, &rgb, None), 64, 64),
        (encode_webp_rgba(64, 64, &rgba, Some(82.0)), 64, 64),
        (encode_webp_rgba(64, 64, &rgba, None), 64, 64),
    ] {
        assert!(bytes.len() > 16);
        assert_eq!(&bytes[0..4], b"RIFF");
        assert_eq!(&bytes[8..12], b"WEBP");
        let decoded = cogzilla_codec::decode_webp_image(&bytes).expect("valid webp image");
        assert_eq!((decoded.width, decoded.height), (expected_w, expected_h));
    }
}
