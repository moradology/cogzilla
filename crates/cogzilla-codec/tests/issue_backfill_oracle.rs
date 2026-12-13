//! Ignored differential oracle cases surfacing #2837 (`cogzilla-codec`).

use cogzilla_codec::CompressionCodec;

#[test]
#[ignore = "tracks #2837: CompressionCodec::Gzip discards concatenated RFC 1952 members"]
fn gzip_decompress_preserves_concatenated_members_2837() {
    let mut concat = CompressionCodec::Gzip.compress(b"abc", 6).unwrap();
    concat.extend_from_slice(&CompressionCodec::Gzip.compress(b"def", 6).unwrap());
    let decoded = CompressionCodec::Gzip.decompress(&concat, 1024).unwrap();
    assert_eq!(
        decoded, b"abcdef",
        "concatenated RFC 1952 gzip members must decode to full payload"
    );
}
