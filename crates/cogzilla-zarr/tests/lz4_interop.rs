use blosc_decode::{DecodeLimits, decompress_with};
use cogzilla_zarr::codecs::decompress_lz4;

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
    let decoded = decompress_with(encoded, DecodeLimits::new(RAW.len())).unwrap();
    assert_bytes_eq(&decoded, RAW);
}

#[test]
fn blosc_lz4_shuffle() {
    let encoded = include_bytes!("fixtures/lz4_interop/blosc_lz4_shuffle.bin");
    let decoded = decompress_with(encoded, DecodeLimits::new(RAW.len())).unwrap();
    assert_bytes_eq(&decoded, RAW);
}

#[test]
fn blosc_lz4hc_shuffle() {
    let encoded = include_bytes!("fixtures/lz4_interop/blosc_lz4hc_shuffle.bin");
    let decoded = decompress_with(encoded, DecodeLimits::new(RAW.len())).unwrap();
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

/// The 70,000 bytes LZ4 cannot compress that `generate.py` builds two fixtures from.
fn noise() -> Vec<u8> {
    let mut state = 0x9E3779B97F4A7C15u64;
    std::iter::repeat_with(|| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state as u8
    })
    .take(70_000)
    .collect()
}

/// The payload of `frame_stored_then_linked.bin`.
fn noise_payload() -> Vec<u8> {
    let noise = noise();
    [&noise[..], &noise[60_000..], &noise[60_000..]].concat()
}

/// A block that is long literal runs with two matches between them, the shape LZ4 gives data it
/// can barely compress. `decompress_lz4_block` copies such a block itself.
#[test]
fn numcodecs_lz4_sparse_matches() {
    let noise = noise();
    let payload = [
        &noise[..8000],
        &noise[2000..2400],
        &noise[8000..11_000],
        &noise[9000..9100],
    ]
    .concat();
    let encoded = include_bytes!("fixtures/lz4_interop/numcodecs_lz4_sparse_matches.bin");
    assert!(encoded.len() * 10 >= payload.len() * 9 && encoded.len() < payload.len());
    let decoded = decompress_lz4(encoded, payload.len(), "numcodecs_lz4_sparse_matches").unwrap();
    assert_bytes_eq(&decoded, &payload);
    for cut in 4..encoded.len() {
        assert!(
            decompress_lz4(&encoded[..cut], payload.len(), "cut").is_err(),
            "cut at {cut} of {}",
            encoded.len()
        );
    }
}

/// Every frame fixture written by `lz4.frame.compress`, with the bytes it holds.
fn reference_frames() -> Vec<(&'static str, &'static [u8], Vec<u8>)> {
    vec![
        (
            "frame_default",
            &include_bytes!("fixtures/lz4_interop/frame_default.bin")[..],
            RAW.to_vec(),
        ),
        (
            "frame_content_checksum",
            include_bytes!("fixtures/lz4_interop/frame_content_checksum.bin"),
            RAW.to_vec(),
        ),
        (
            "frame_linked_small_blocks",
            include_bytes!("fixtures/lz4_interop/frame_linked_small_blocks.bin"),
            RAW_X5.to_vec(),
        ),
        (
            "frame_no_content_size",
            include_bytes!("fixtures/lz4_interop/frame_no_content_size.bin"),
            RAW.to_vec(),
        ),
        (
            "frame_stored_then_linked",
            include_bytes!("fixtures/lz4_interop/frame_stored_then_linked.bin"),
            noise_payload(),
        ),
        (
            "frame_empty",
            include_bytes!("fixtures/lz4_interop/frame_empty.bin"),
            Vec::new(),
        ),
    ]
}

/// Frames with and without the optional fields decode to the source bytes, both when the caller
/// knows the decoded size and when it passes the 128 MiB cap because it does not.
#[test]
fn reference_frames_decode_with_exact_and_unknown_size() {
    for (name, encoded, payload) in reference_frames() {
        for expected in [payload.len(), cogzilla_zarr::MAX_DECODED_CHUNK_BYTES] {
            let decoded = decompress_lz4(encoded, expected, name)
                .unwrap_or_else(|error| panic!("{name} with expected={expected}: {error}"));
            assert_bytes_eq(&decoded, &payload);
        }
        if let Some(short) = payload.len().checked_sub(1) {
            assert!(
                decompress_lz4(encoded, short, name).is_err(),
                "{name} decoded past expected={short}"
            );
        }
    }
}

/// A cut-off frame is an error wherever the cut falls, as it is for `lz4.frame.decompress`
/// ("Frame incomplete"): no cut may yield a short `Ok`.
#[test]
fn truncated_reference_frames_are_errors() {
    for (name, encoded, payload) in reference_frames() {
        // Every cut for the short frames. For the 70 KB one: the header, every 101st byte of the
        // stored block, and every byte from before the second block to the end.
        let cuts = (4..encoded.len()).filter(|&cut| {
            encoded.len() <= 20_000 || cut < 64 || cut % 101 == 0 || cut + 5_000 >= encoded.len()
        });
        for cut in cuts {
            for expected in [payload.len(), cogzilla_zarr::MAX_DECODED_CHUNK_BYTES] {
                let result = decompress_lz4(&encoded[..cut], expected, name);
                assert!(
                    result.is_err(),
                    "{name} cut at {cut} of {} with expected={expected} returned {} bytes",
                    encoded.len(),
                    result.map_or(0, |decoded| decoded.len())
                );
            }
        }
    }
}
