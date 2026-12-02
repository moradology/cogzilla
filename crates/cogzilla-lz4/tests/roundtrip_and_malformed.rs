//! Deterministic round-trip, boundary, multi-block, and adversarial integration tests
//! for `cogzilla_lz4::decompress_into`.

use cogzilla_lz4::{decompress_into, DecodeError};

/// Deterministic SplitMix64-based byte generator for incompressible payloads.
fn prng_bytes(seed: u64, len: usize) -> Vec<u8> {
    let mut state = seed;
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let bytes = z.to_le_bytes();
        let take = (len - out.len()).min(8);
        out.extend_from_slice(&bytes[..take]);
    }
    out
}

fn assert_roundtrip(payload: &[u8], label: &str) {
    let compressed = lz4_flex::block::compress(payload);

    // Exact-size buffer.
    let mut exact = vec![0xA5u8; payload.len()];
    let n = decompress_into(&compressed, &mut exact)
        .unwrap_or_else(|e| panic!("{label}: exact decode failed: {e}"));
    assert_eq!(n, payload.len(), "{label}: exact length mismatch");
    assert_eq!(exact, payload, "{label}: exact content mismatch");

    // Oversized buffer (+96 bytes, exercises fastloop when applicable).
    let mut big = vec![0x5Au8; payload.len() + 96];
    let n_big = decompress_into(&compressed, &mut big)
        .unwrap_or_else(|e| panic!("{label}: oversized decode failed: {e}"));
    assert_eq!(n_big, payload.len(), "{label}: oversized length mismatch");
    assert_eq!(
        &big[..n_big],
        payload,
        "{label}: oversized content mismatch"
    );

    // Undersized buffer must cleanly fail.
    if !payload.is_empty() {
        let mut short = vec![0u8; payload.len() - 1];
        assert_eq!(
            decompress_into(&compressed, &mut short),
            Err(DecodeError),
            "{label}: undersized buffer should fail"
        );
    }
}

#[test]
fn roundtrip_empty_one_byte_and_short_payloads() {
    assert_roundtrip(&[], "empty");
    assert_roundtrip(&[0x00], "1-byte zero");
    assert_roundtrip(&[0xFF], "1-byte 0xFF");
    for len in 2usize..=32 {
        let data: Vec<u8> = (0..len).map(|i| (i * 17 + 3) as u8).collect();
        assert_roundtrip(&data, &format!("short-{len}"));
    }
}

#[test]
fn roundtrip_exact_boundary_lengths() {
    let boundary_lengths = [
        12usize, 13, 14, 15, 16, 17, 18, 31, 32, 33, 63, 64, 65, 255, 256, 269, 270, 271, 525,
        1024, 2055, 4096, 65_535, 65_536,
    ];
    for len in boundary_lengths {
        // Repeating structured data (triggers matches & extended lengths).
        let rep: Vec<u8> = (0..len).map(|i| ((i % 29) as u8).wrapping_mul(7)).collect();
        assert_roundtrip(&rep, &format!("boundary-rep-{len}"));

        // Incompressible data (triggers extended literal lengths >= 15, >= 270, >= 2055).
        let rand = prng_bytes(0xC062_111A ^ len as u64, len);
        assert_roundtrip(&rand, &format!("boundary-rand-{len}"));
    }
}

#[test]
fn roundtrip_repeating_patterns_offsets_1_to_16() {
    for period in 1usize..=16 {
        let motif: Vec<u8> = (0..period)
            .map(|i| (i as u8).wrapping_mul(41).wrapping_add(11))
            .collect();
        for total_len in [period, 16, 64, 300, 4096] {
            let payload: Vec<u8> = (0..total_len).map(|i| motif[i % period]).collect();
            assert_roundtrip(&payload, &format!("period-{period}-len-{total_len}"));
        }
    }
}

#[test]
fn roundtrip_incompressible_payloads() {
    for (idx, len) in [1usize, 15, 64, 270, 1024, 4096, 32_768].iter().enumerate() {
        let payload = prng_bytes(0x1234_5678_9ABC_DEF0 + idx as u64, *len);
        assert_roundtrip(&payload, &format!("incompressible-{len}"));
    }
}

#[test]
fn roundtrip_multi_block_payload_stream() {
    // Mix of empty, 1-byte, RLE, periodic, incompressible, and large blocks.
    let blocks: Vec<Vec<u8>> = vec![
        vec![],
        vec![0x42],
        vec![0x77; 3000],
        (0..1500usize).map(|i| (i % 7) as u8).collect(),
        prng_bytes(0xDEAD_BEEF, 2500),
        b"short literal block".to_vec(),
        (0..8192usize)
            .map(|i| ((i % 13) ^ (i / 256)) as u8)
            .collect(),
    ];

    let encoded: Vec<(Vec<u8>, usize)> = blocks
        .iter()
        .map(|b| (lz4_flex::block::compress(b), b.len()))
        .collect();

    let total_len: usize = blocks.iter().map(Vec::len).sum();
    let expected: Vec<u8> = blocks.iter().flatten().copied().collect();

    // Decode all blocks sequentially into a single contiguous output buffer.
    let mut assembled = vec![0xCCu8; total_len];
    let mut cursor = 0usize;
    for (i, (comp, orig_len)) in encoded.iter().enumerate() {
        let n = decompress_into(comp, &mut assembled[cursor..cursor + orig_len])
            .unwrap_or_else(|e| panic!("block {i} failed: {e}"));
        assert_eq!(n, *orig_len, "block {i} decoded length mismatch");
        cursor += n;
    }
    assert_eq!(cursor, total_len);
    assert_eq!(assembled, expected);
}

#[test]
fn malformed_truncated_and_corrupted_compressed_streams() {
    let payload: Vec<u8> = (0..4096usize)
        .map(|i| {
            if i % 64 < 48 {
                (i % 5) as u8
            } else {
                (i * 31) as u8
            }
        })
        .collect();
    let compressed = lz4_flex::block::compress(&payload);
    assert!(compressed.len() > 32);

    // Every strict prefix truncation must not panic, and dropping the last byte must fail.
    let mut out = vec![0u8; payload.len()];
    assert_eq!(
        decompress_into(&compressed[..compressed.len() - 1], &mut out),
        Err(DecodeError)
    );
    for cut in 0..compressed.len() {
        let _ = decompress_into(&compressed[..cut], &mut out);
    }

    // Appending trailing garbage must fail cleanly.
    let mut with_trailing = compressed.clone();
    with_trailing.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
    assert_eq!(decompress_into(&with_trailing, &mut out), Err(DecodeError));
}
