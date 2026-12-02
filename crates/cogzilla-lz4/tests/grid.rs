//! One match for every offset and match length in a grid, against the definition of a match.

fn push_length(block: &mut Vec<u8>, mut rest: usize) {
    while rest >= 255 {
        block.push(255);
        rest -= 255;
    }
    block.push(rest as u8);
}

/// `offset` literals, one match of `match_length` at `offset`, then 12 final literals.
fn block(offset: usize, match_length: usize) -> (Vec<u8>, Vec<u8>) {
    let literals: Vec<u8> = (0..offset).map(|i| (i * 31 + i / 251) as u8).collect();
    let mut block = vec![(offset.min(15) << 4 | (match_length - 4).min(15)) as u8];
    if offset >= 15 {
        push_length(&mut block, offset - 15);
    }
    block.extend_from_slice(&literals);
    block.extend_from_slice(&(offset as u16).to_le_bytes());
    if match_length - 4 >= 15 {
        push_length(&mut block, match_length - 19);
    }
    block.push(12 << 4);
    block.extend_from_slice(&[0xA5; 12]);

    let mut expected = literals;
    for _ in 0..match_length {
        expected.push(expected[expected.len() - offset]);
    }
    expected.extend_from_slice(&[0xA5; 12]);
    (block, expected)
}

#[test]
fn every_offset_and_match_length() {
    for offset in (1..=40).chain([255, 256, 257, 1000, 65535]) {
        for match_length in (4..=600).chain([4096, 70_000]) {
            let (packed, expected) = block(offset, match_length);
            let mut out = vec![0u8; expected.len()];
            let n = cogzilla_lz4::decompress_into(&packed, &mut out)
                .unwrap_or_else(|_| panic!("offset {offset}, match length {match_length}"));
            assert_eq!(n, expected.len());
            assert_eq!(
                out, expected,
                "offset {offset}, match length {match_length}"
            );
        }
    }
}

#[test]
fn round_trips_what_lz4_flex_compresses() {
    let mut seed = 0x9E37_79B9u32;
    for size in [0usize, 1, 12, 13, 64, 65, 1000, 70_000, 1 << 20] {
        for period in [1usize, 2, 3, 4, 7, 16, 100, 1 << 30] {
            let data: Vec<u8> = (0..size)
                .map(|i| {
                    if i >= period {
                        return 0;
                    }
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (seed >> 24) as u8
                })
                .collect();
            let data: Vec<u8> = (0..size)
                .map(|i| data[i % period.min(size.max(1))])
                .collect();
            let packed = lz4_flex::block::compress(&data);
            let mut out = vec![0u8; size];
            assert_eq!(cogzilla_lz4::decompress_into(&packed, &mut out), Ok(size));
            assert_eq!(out, data, "size {size}, period {period}");
        }
    }
}

#[test]
fn damaged_and_truncated_blocks_never_panic() {
    let data: Vec<u8> = (0..20_000u32)
        .map(|i| (i % 251) as u8 ^ (i / 97) as u8)
        .collect();
    let packed = lz4_flex::block::compress(&data);
    let mut out = vec![0u8; data.len()];
    for cut in 0..packed.len().min(600) {
        let _ = cogzilla_lz4::decompress_into(&packed[..cut], &mut out);
    }
    for at in 0..packed.len().min(600) {
        for value in [0u8, 1, 0x0F, 0xF0, 0xFF] {
            let mut bad = packed.clone();
            bad[at] = value;
            let _ = cogzilla_lz4::decompress_into(&bad, &mut out);
            let _ = cogzilla_lz4::decompress_into(&bad, &mut out[..data.len() / 2]);
        }
    }
}

#[test]
fn reference_c_edge_and_capacity_acceptance_rules() {
    // Empty input is always rejected.
    assert!(cogzilla_lz4::decompress_into(&[], &mut []).is_err());
    assert!(cogzilla_lz4::decompress_into(&[], &mut [0u8; 16]).is_err());

    // Zero output capacity accepts exactly `[0x00]`.
    assert_eq!(cogzilla_lz4::decompress_into(&[0x00], &mut []), Ok(0));
    assert!(cogzilla_lz4::decompress_into(&[0x01], &mut []).is_err());

    // Positive capacity accepts `[0x01]` as 0 bytes (final token low nibble ignored).
    assert_eq!(cogzilla_lz4::decompress_into(&[0x01], &mut [0u8; 1]), Ok(0));
    assert_eq!(cogzilla_lz4::decompress_into(&[0x01], &mut [0u8; 16]), Ok(0));

    // Capacity-dependent acceptance matching lz4 1.10.0 guards:
    // capacity 10 is rejected by the near-end guard; capacity 13 succeeds and returns 10 bytes.
    let cap_dep = [0x10, b'A', 1, 0, 0x50, b'1', b'2', b'3', b'4', b'5'];
    let mut out10 = [0xCCu8; 10];
    assert!(cogzilla_lz4::decompress_into(&cap_dep, &mut out10).is_err());
    let mut out13 = [0xCCu8; 13];
    assert_eq!(cogzilla_lz4::decompress_into(&cap_dep, &mut out13), Ok(10));
    assert_eq!(&out13[..10], b"AAAAA12345");

    // Exact-capacity 4 KiB 1-byte RLE (hits tail path when dst is exact length).
    let (rle4k, expected) = block(1, 4096);
    let mut out = vec![0xCCu8; expected.len()];
    assert_eq!(cogzilla_lz4::decompress_into(&rle4k, &mut out), Ok(expected.len()));
    assert_eq!(out, expected);
}
