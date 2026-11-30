use cogzilla_zarr::{blosc::decompress_blosc, codecs::decompress_lz4};

const RAW: &[u8] = include_bytes!("fixtures/lz4_interop/raw.bin");
const SHUFFLED: &[u8] = include_bytes!("fixtures/lz4_interop/shuffled.bin");
const RAW_X5: &[u8] = include_bytes!("fixtures/lz4_interop/raw_x5.bin");

fn assert_bytes_eq(decoded: &[u8], expected: &[u8]) {
    assert_eq!(decoded.len(), expected.len(), "decoded length");
    assert_eq!(
        decoded
            .iter()
            .zip(expected)
            .position(|(got, want)| got != want),
        None,
        "first differing byte"
    );
}

#[test]
fn numcodecs_lz4() {
    let encoded = include_bytes!("fixtures/lz4_interop/numcodecs_lz4.bin");
    let decoded = decompress_lz4(encoded, RAW.len(), "numcodecs_lz4").unwrap();
    assert_bytes_eq(&decoded, RAW);
}

#[test]
fn numcodecs_lz4_shuffled() {
    let encoded = include_bytes!("fixtures/lz4_interop/numcodecs_lz4_shuffled.bin");
    let decoded = decompress_lz4(encoded, SHUFFLED.len(), "numcodecs_lz4_shuffled").unwrap();
    assert_bytes_eq(&decoded, SHUFFLED);
}

#[test]
fn blosc_lz4_noshuffle() {
    let encoded = include_bytes!("fixtures/lz4_interop/blosc_lz4_noshuffle.bin");
    let decoded = decompress_blosc(encoded, RAW.len(), "blosc_lz4_noshuffle").unwrap();
    assert_bytes_eq(&decoded, RAW);
}

#[test]
fn blosc_lz4_shuffle() {
    let encoded = include_bytes!("fixtures/lz4_interop/blosc_lz4_shuffle.bin");
    let decoded = decompress_blosc(encoded, RAW.len(), "blosc_lz4_shuffle").unwrap();
    assert_bytes_eq(&decoded, RAW);
}

#[test]
fn blosc_lz4hc_shuffle() {
    let encoded = include_bytes!("fixtures/lz4_interop/blosc_lz4hc_shuffle.bin");
    let decoded = decompress_blosc(encoded, RAW.len(), "blosc_lz4hc_shuffle").unwrap();
    assert_bytes_eq(&decoded, RAW);
}

#[test]
fn frame_default() {
    let encoded = include_bytes!("fixtures/lz4_interop/frame_default.bin");
    let decoded = decompress_lz4(encoded, RAW.len(), "frame_default").unwrap();
    assert_bytes_eq(&decoded, RAW);
}

#[test]
fn frame_content_checksum() {
    let encoded = include_bytes!("fixtures/lz4_interop/frame_content_checksum.bin");
    let decoded = decompress_lz4(encoded, RAW.len(), "frame_content_checksum").unwrap();
    assert_bytes_eq(&decoded, RAW);
}

#[test]
fn frame_linked_small_blocks() {
    let encoded = include_bytes!("fixtures/lz4_interop/frame_linked_small_blocks.bin");
    let decoded = decompress_lz4(encoded, RAW_X5.len(), "frame_linked_small_blocks").unwrap();
    assert_bytes_eq(&decoded, RAW_X5);
}
