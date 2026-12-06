use super::crc32c;

/// The bit-at-a-time loop this crate used before, kept as the reference.
fn reference(data: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &byte in data {
        crc ^= byte as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0x82F6_3B78 & mask);
        }
    }
    !crc
}

#[test]
fn known_vectors() {
    assert_eq!(crc32c(b""), 0);
    assert_eq!(crc32c(b"123456789"), 0xE306_9283);
    assert_eq!(crc32c(&[0u8; 32]), 0x8A91_36AA);
    assert_eq!(crc32c(&[0xFFu8; 32]), 0x62A8_AB43);
}

#[test]
fn matches_reference_across_lengths_and_alignments() {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut data = vec![0u8; 70_000];
    for byte in &mut data {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        *byte = state as u8;
    }
    for len in (0..300).chain([1023, 1024, 1025, 4096, 65_535, 65_536, 69_000]) {
        for offset in 0..16 {
            let slice = &data[offset..offset + len];
            assert_eq!(crc32c(slice), reference(slice), "len={len} offset={offset}");
        }
    }
}
