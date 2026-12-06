extern crate std;

use super::*;
use std::format;
use std::vec;
use std::vec::Vec;

fn push_ext_len(buf: &mut Vec<u8>, mut rest: usize) {
    while rest >= 255 {
        buf.push(255);
        rest -= 255;
    }
    buf.push(rest as u8);
}

fn push_literal_only_block(literals: &[u8]) -> Vec<u8> {
    let mut block = Vec::with_capacity(literals.len() + 16);
    let tok_lit = literals.len().min(15);
    block.push((tok_lit << 4) as u8);
    if literals.len() >= 15 {
        push_ext_len(&mut block, literals.len() - 15);
    }
    block.extend_from_slice(literals);
    block
}

/// Encode a single-match LZ4 block: `literals`, one match `(offset, match_len)`, then `tail`.
fn encode_single_match_block(
    literals: &[u8],
    offset: u16,
    match_len: usize,
    tail: &[u8],
) -> Vec<u8> {
    assert!(match_len >= MINMATCH);
    let ml_enc = match_len - MINMATCH;
    let mut block = Vec::new();
    block.push(((literals.len().min(15) << 4) | ml_enc.min(15)) as u8);
    if literals.len() >= 15 {
        push_ext_len(&mut block, literals.len() - 15);
    }
    block.extend_from_slice(literals);
    block.extend_from_slice(&offset.to_le_bytes());
    if ml_enc >= 15 {
        push_ext_len(&mut block, ml_enc - 15);
    }
    let tail_tok = tail.len().min(15);
    block.push((tail_tok << 4) as u8);
    if tail.len() >= 15 {
        push_ext_len(&mut block, tail.len() - 15);
    }
    block.extend_from_slice(tail);
    block
}

fn expected_single_match(
    literals: &[u8],
    offset: usize,
    match_len: usize,
    tail: &[u8],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(literals.len() + match_len + tail.len());
    out.extend_from_slice(literals);
    for _ in 0..match_len {
        let b = out[out.len() - offset];
        out.push(b);
    }
    out.extend_from_slice(tail);
    out
}

#[test]
fn decode_error_traits_and_display() {
    let err = DecodeError;
    let copied = err;
    let cloned = err;
    assert_eq!(err, copied);
    assert_eq!(err, cloned);
    assert_eq!(format!("{err}"), "invalid LZ4 block");
    assert_eq!(format!("{err:?}"), "DecodeError");
}

#[test]
fn read_var_len_single_and_multi_byte_boundaries() {
    // Single byte: 0, 1, 254.
    for val in [0u8, 1, 127, 254] {
        let buf = [val];
        let mut ip = 0;
        assert_eq!(read_var_len(&buf, &mut ip, buf.len(), true), Ok(val as usize));
        assert_eq!(ip, 1);
    }

    // 255 + 0 = 255, 255 + 1 = 256, 255 + 254 = 509.
    for tail in [0u8, 1, 254] {
        let buf = [255, tail];
        let mut ip = 0;
        assert_eq!(
            read_var_len(&buf, &mut ip, buf.len(), true),
            Ok(255 + tail as usize)
        );
        assert_eq!(ip, 2);
    }

    // 9 x 255 + 0 (exercises the 8-byte u64::MAX fast path in read_var_len).
    let mut buf = vec![255u8; 9];
    buf.push(0);
    let mut ip = 0;
    assert_eq!(read_var_len(&buf, &mut ip, buf.len(), true), Ok(9 * 255));
    assert_eq!(ip, 10);

    // 17 x 255 + 42 (two 8-byte u64::MAX iterations + remainder).
    let mut buf = vec![255u8; 17];
    buf.push(42);
    let mut ip = 0;
    assert_eq!(
        read_var_len(&buf, &mut ip, buf.len(), true),
        Ok(17 * 255 + 42)
    );
    assert_eq!(ip, 18);
}

#[test]
fn read_var_len_rejects_truncated_and_limit_violations() {
    // Empty input.
    let mut ip = 0;
    assert_eq!(read_var_len(&[], &mut ip, 0, true), Err(DecodeError));
    assert_eq!(read_var_len(&[], &mut ip, 0, false), Err(DecodeError));

    // initial_check = true rejects pos >= ilimit even when byte exists.
    let buf = [5u8];
    let mut ip = 0;
    assert_eq!(read_var_len(&buf, &mut ip, 0, true), Err(DecodeError));

    // initial_check = false still rejects when pos + 1 > ilimit.
    let mut ip = 0;
    assert_eq!(read_var_len(&buf, &mut ip, 0, false), Err(DecodeError));

    // Unterminated 0xFF sequences (short and >= 16 bytes).
    for count in [1usize, 2, 8, 9, 17] {
        let buf = vec![255u8; count];
        let mut ip = 0;
        assert_eq!(read_var_len(&buf, &mut ip, buf.len(), true), Err(DecodeError));
    }

    // Terminator lies past ilimit.
    let buf = [255u8, 255, 10];
    let mut ip = 0;
    assert_eq!(read_var_len(&buf, &mut ip, 2, true), Err(DecodeError));
}

#[test]
fn literal_only_blocks_exact_boundary_lengths() {
    let lengths = [
        0usize, 1, 2, 4, 5, 11, 12, 13, 14, 15, 16, 17, 18, 31, 32, 33, 63, 64, 65, 269, 270,
        271, 524, 525, 526, 2054, 2055, 2056, 2317,
    ];
    for len in lengths {
        let payload: Vec<u8> = (0..len).map(|i| ((i * 73 + 19) & 0xFF) as u8).collect();
        let block = push_literal_only_block(&payload);

        // Exact-capacity output buffer.
        let mut exact = vec![0xAAu8; len];
        assert_eq!(
            decompress_into(&block, &mut exact),
            Ok(len),
            "exact literal-only len={len}"
        );
        assert_eq!(exact, payload, "exact content len={len}");

        // Oversized output buffer (+80 bytes, enters fastloop when len >= 18).
        let mut big = vec![0xBBu8; len + 80];
        assert_eq!(
            decompress_into(&block, &mut big),
            Ok(len),
            "oversized literal-only len={len}"
        );
        assert_eq!(&big[..len], &payload[..], "oversized content len={len}");

        // Undersized output buffer (when len > 0).
        if len > 0 {
            let mut short = vec![0u8; len - 1];
            assert_eq!(
                decompress_into(&block, &mut short),
                Err(DecodeError),
                "undersized literal-only len={len}"
            );
        }
    }
}

#[test]
fn extended_literal_lengths_with_match_fastloop_and_safe_paths() {
    let tail = b"END123456789"; // 12 bytes
    for lit_len in [14usize, 15, 16, 269, 270, 271, 525, 2055, 2317] {
        let lits: Vec<u8> = (0..lit_len).map(|i| ((i * 37 + 7) & 0xFF) as u8).collect();
        let block = encode_single_match_block(&lits, 10, 12, tail);
        let expected = expected_single_match(&lits, 10, 12, tail);

        // Exact capacity (hits safe tail path / Entry::SafeLiteralCopy).
        let mut exact = vec![0xCCu8; expected.len()];
        assert_eq!(
            decompress_into(&block, &mut exact),
            Ok(expected.len()),
            "exact ext lit_len={lit_len}"
        );
        assert_eq!(exact, expected);

        // Slack capacity (stays in fastloop).
        let mut slack = vec![0xDDu8; expected.len() + 128];
        assert_eq!(
            decompress_into(&block, &mut slack),
            Ok(expected.len()),
            "slack ext lit_len={lit_len}"
        );
        assert_eq!(&slack[..expected.len()], &expected[..]);
    }
}

#[test]
fn extended_match_lengths_fastloop_and_safe_paths() {
    let lits: Vec<u8> = (0..32u8).map(|i| i.wrapping_mul(13).wrapping_add(5)).collect();
    let tail = b"TAIL_BYTES!!"; // 12 bytes
    for match_len in [4usize, 18, 19, 20, 273, 274, 275, 529, 2059, 2327] {
        for offset in [1u16, 3, 7, 16, 32] {
            let block = encode_single_match_block(&lits, offset, match_len, tail);
            let expected = expected_single_match(&lits, offset as usize, match_len, tail);

            // Exact capacity (exercises SafeMatchCopy & copy_match_general).
            let mut exact = vec![0xEEu8; expected.len()];
            assert_eq!(
                decompress_into(&block, &mut exact),
                Ok(expected.len()),
                "exact offset={offset} match_len={match_len}"
            );
            assert_eq!(exact, expected);

            // Slack capacity (exercises copy_match_fastloop).
            let mut slack = vec![0xFFu8; expected.len() + 128];
            assert_eq!(
                decompress_into(&block, &mut slack),
                Ok(expected.len()),
                "slack offset={offset} match_len={match_len}"
            );
            assert_eq!(&slack[..expected.len()], &expected[..]);
        }
    }
}

#[test]
fn small_offsets_1_to_16_fastloop_and_exact_tail() {
    let tail = b"0123456789AB"; // 12 bytes
    let lengths = [4usize, 5, 8, 15, 16, 17, 18, 23, 24, 25, 31, 32, 33, 47, 48, 49, 100];
    for offset in 1usize..=16 {
        let lits: Vec<u8> = (0..offset).map(|i| (i as u8).wrapping_mul(29).wrapping_add(3)).collect();
        for &match_len in &lengths {
            let block = encode_single_match_block(&lits, offset as u16, match_len, tail);
            let expected = expected_single_match(&lits, offset, match_len, tail);

            let mut exact = vec![0x55u8; expected.len()];
            assert_eq!(
                decompress_into(&block, &mut exact),
                Ok(expected.len()),
                "exact offset={offset} len={match_len}"
            );
            assert_eq!(exact, expected);

            let mut slack = vec![0x66u8; expected.len() + 128];
            assert_eq!(
                decompress_into(&block, &mut slack),
                Ok(expected.len()),
                "slack offset={offset} len={match_len}"
            );
            assert_eq!(&slack[..expected.len()], &expected[..]);
        }
    }

    // Offset 1 >= 1024 threshold (hits `.fill(b)` branch in both fast and exact paths).
    for match_len in [1023usize, 1024, 1025, 2048] {
        let block = encode_single_match_block(&[0x7A], 1, match_len, tail);
        let expected = expected_single_match(&[0x7A], 1, match_len, tail);

        let mut exact = vec![0u8; expected.len()];
        assert_eq!(decompress_into(&block, &mut exact), Ok(expected.len()));
        assert_eq!(exact, expected);

        let mut slack = vec![0u8; expected.len() + 128];
        assert_eq!(decompress_into(&block, &mut slack), Ok(expected.len()));
        assert_eq!(&slack[..expected.len()], &expected[..]);
    }
}

#[test]
fn match_copy_branch_matrix_non_overlapping_and_overlapping() {
    let tail = b"FINAL_12_BYT"; // 12 bytes
    let lits: Vec<u8> = (0..400usize).map(|i| ((i * 53 + 11) & 0xFF) as u8).collect();
    // Covers:
    // - copy_short_match_18: offset in 8..18 vs >= 18 (match_len 4..=18)
    // - copy_match_fastloop: len <= 32 with offset in 16..32 vs >= 32
    // - copy_match_fastloop: len > 32 with offset >= len (len <= 256 padded 32B vs len > 256)
    // - copy_match_fastloop: len > 32 with 16 <= offset < len (overlapping doubling loop)
    let cases = [
        (8u16, 10usize),
        (17, 18),
        (18, 18),
        (20, 24),
        (31, 32),
        (32, 32),
        (64, 32),
        (100, 64),
        (256, 256),
        (300, 257),
        (350, 300),
        (16, 65),
        (23, 130),
        (40, 300),
    ];
    for (offset, match_len) in cases {
        let block = encode_single_match_block(&lits, offset, match_len, tail);
        let expected = expected_single_match(&lits, offset as usize, match_len, tail);

        // Fastloop path (large slack).
        let mut slack = vec![0x99u8; expected.len() + 128];
        assert_eq!(
            decompress_into(&block, &mut slack),
            Ok(expected.len()),
            "fastloop offset={offset} match_len={match_len}"
        );
        assert_eq!(&slack[..expected.len()], &expected[..]);

        // Safe tail path (exact capacity).
        let mut exact = vec![0x88u8; expected.len()];
        assert_eq!(
            decompress_into(&block, &mut exact),
            Ok(expected.len()),
            "exact offset={offset} match_len={match_len}"
        );
        assert_eq!(exact, expected);
    }
}

#[test]
fn exact_lastliterals_and_mflimit_boundaries() {
    // 4 literals + 8-byte match + 5 final literals = 17 bytes output.
    // At oend = 17:
    //   - after literals: cpy = 4 <= oend - MFLIMIT (5)
    //   - after match:    cpy = 12 <= oend - LASTLITERALS (12) -> exact boundary, accepted.
    let valid17 = encode_single_match_block(b"abcd", 4, 8, b"12345");
    let mut out17 = [0u8; 17];
    assert_eq!(decompress_into(&valid17, &mut out17), Ok(17));
    assert_eq!(&out17, b"abcdabcdabcd12345");

    // At oend = 16: after literals passes (4 <= 4), but after match cpy (12) > 16 - 5 (11) -> Err.
    let mut out16 = [0u8; 16];
    assert_eq!(decompress_into(&valid17, &mut out16), Err(DecodeError));

    // 4 literals + 8-byte match + 4 final literals (violates LASTLITERALS = 5 for exact dst).
    let short_tail = encode_single_match_block(b"abcd", 4, 8, b"1234");
    let mut out_short = [0u8; 16];
    assert_eq!(decompress_into(&short_tail, &mut out_short), Err(DecodeError));

    // MFLIMIT = 12 guard: 4 literals + 4-byte match + 5 final literals = 13 bytes output.
    // Capacity 15 fails (4 > 15 - 12 = 3); capacity 16 succeeds (4 <= 16 - 12 = 4) and returns 13.
    let mflimit_blk = encode_single_match_block(b"abcd", 4, 4, b"12345");
    let mut out15 = [0u8; 15];
    assert_eq!(decompress_into(&mflimit_blk, &mut out15), Err(DecodeError));
    let mut out16_ok = [0u8; 16];
    assert_eq!(decompress_into(&mflimit_blk, &mut out16_ok), Ok(13));
    assert_eq!(&out16_ok[..13], b"abcdabcd12345");
}

#[test]
fn malformed_empty_and_zero_capacity() {
    assert_eq!(decompress_into(&[], &mut []), Err(DecodeError));
    assert_eq!(decompress_into(&[], &mut [0u8; 1]), Err(DecodeError));
    assert_eq!(decompress_into(&[], &mut [0u8; 128]), Err(DecodeError));

    assert_eq!(decompress_into(&[0x00], &mut []), Ok(0));
    assert_eq!(decompress_into(&[0x01], &mut []), Err(DecodeError));
    assert_eq!(decompress_into(&[0x10, b'a'], &mut []), Err(DecodeError));
    assert_eq!(decompress_into(&[0x00, 0x00], &mut []), Err(DecodeError));
}

#[test]
fn malformed_truncated_literals_and_lengths() {
    let mut out = [0u8; 256];

    // Claims 5 literals, provides 0, 1, 4.
    assert_eq!(decompress_into(&[0x50], &mut out), Err(DecodeError));
    assert_eq!(decompress_into(&[0x50, b'a'], &mut out), Err(DecodeError));
    assert_eq!(
        decompress_into(&[0x50, b'a', b'b', b'c', b'd'], &mut out),
        Err(DecodeError)
    );

    // Extended literal length token with no length byte.
    assert_eq!(decompress_into(&[0xF0], &mut out), Err(DecodeError));

    // Extended literal length with unterminated 0xFF bytes (short and >= 20 bytes).
    for n in [1usize, 2, 8, 20] {
        let mut bad = vec![0xF0];
        bad.extend(core::iter::repeat_n(0xFF, n));
        assert_eq!(decompress_into(&bad, &mut out), Err(DecodeError));
    }

    // Extended literal length claims 15 + 10 = 25 bytes, only 24 provided.
    let mut bad = vec![0xF0, 10];
    bad.extend(core::iter::repeat_n(b'x', 24));
    assert_eq!(decompress_into(&bad, &mut out), Err(DecodeError));
}

#[test]
fn malformed_truncated_offset_and_match_length() {
    let mut out = [0u8; 256];

    // 4 literals + 1-byte truncated offset (not end of block since 1 extra byte remains).
    assert_eq!(
        decompress_into(&[0x40, b'a', b'b', b'c', b'd', 0x01], &mut out),
        Err(DecodeError)
    );

    // Extended match length with missing length byte (0x4F = 4 lit, 15+ match).
    assert_eq!(
        decompress_into(&[0x4F, b'a', b'b', b'c', b'd', 4, 0], &mut out),
        Err(DecodeError)
    );

    // Extended match length with unterminated 0xFF run in fastloop and safe path.
    for n in [1usize, 4, 16] {
        let mut bad = vec![0x4F, b'a', b'b', b'c', b'd', 4, 0];
        bad.extend(core::iter::repeat_n(0xFF, n));
        assert_eq!(decompress_into(&bad, &mut out), Err(DecodeError));
        assert_eq!(decompress_into(&bad, &mut out[..32]), Err(DecodeError));
    }
}

#[test]
fn malformed_zero_offset_fastloop_and_safe_path() {
    // Zero offset in safe path (small dst) and fastloop (large dst & src >= 18).
    let block = encode_single_match_block(b"abcdefgh", 0, 8, b"0123456789AB");
    assert!(block.len() >= 18);
    let mut small = [0u8; 32];
    let mut large = [0u8; 256];
    assert_eq!(decompress_into(&block, &mut small), Err(DecodeError));
    assert_eq!(decompress_into(&block, &mut large), Err(DecodeError));

    // Zero offset with extended match length.
    let block_ext = encode_single_match_block(b"abcdefgh", 0, 30, b"0123456789AB");
    assert_eq!(decompress_into(&block_ext, &mut large), Err(DecodeError));
}

#[test]
fn malformed_offset_exceeding_output_length() {
    let mut large = [0u8; 256];
    let mut small = [0u8; 32];

    // op == 0, offset == 1 (no literals before match).
    let no_lit = encode_single_match_block(b"", 1, 4, b"0123456789AB");
    assert_eq!(decompress_into(&no_lit, &mut large), Err(DecodeError));
    assert_eq!(decompress_into(&no_lit, &mut small), Err(DecodeError));

    // op == 4, offset == 5, 8, 16, 65535 (covers offset < 8 and offset >= 8 guards).
    for bad_offset in [5u16, 8, 16, 255, u16::MAX] {
        let blk = encode_single_match_block(b"abcd", bad_offset, 6, b"0123456789AB");
        assert_eq!(
            decompress_into(&blk, &mut large),
            Err(DecodeError),
            "fastloop bad_offset={bad_offset}"
        );
        assert_eq!(
            decompress_into(&blk, &mut small),
            Err(DecodeError),
            "safe bad_offset={bad_offset}"
        );

        let blk_ext = encode_single_match_block(b"abcd", bad_offset, 25, b"0123456789AB");
        assert_eq!(
            decompress_into(&blk_ext, &mut large),
            Err(DecodeError),
            "fastloop ext bad_offset={bad_offset}"
        );
    }
}

#[test]
fn malformed_output_buffer_overflow_and_trailing_garbage() {
    // Match + tail overflowing dst by 1 byte.
    let valid = encode_single_match_block(b"abcd", 4, 20, b"0123456789AB");
    let mut exact = vec![0u8; 36];
    assert_eq!(decompress_into(&valid, &mut exact), Ok(36));
    let mut short = vec![0u8; 35];
    assert_eq!(decompress_into(&valid, &mut short), Err(DecodeError));

    // Trailing garbage after a valid literal-only block.
    let mut with_garbage = push_literal_only_block(b"hello");
    with_garbage.push(0x00);
    let mut out = [0u8; 64];
    assert_eq!(decompress_into(&with_garbage, &mut out), Err(DecodeError));

    // Trailing garbage after a valid match + final literals block.
    let mut match_garbage = valid.clone();
    match_garbage.extend_from_slice(&[0x00, 0x01, 0x02]);
    assert_eq!(decompress_into(&match_garbage, &mut out), Err(DecodeError));

    // Block ending right after a match with no final literal sequence.
    let no_final_lits = [0x40, b'a', b'b', b'c', b'd', 4, 0];
    assert_eq!(decompress_into(&no_final_lits, &mut out), Err(DecodeError));
}

#[test]
fn framed_lz4_header_and_all_single_byte_inputs_never_panic() {
    // Standard LZ4 frame magic header (0x184D2204 LE) is not a valid raw block.
    let lz4_frame = [0x04, 0x22, 0x4D, 0x18, 0x64, 0x40, 0xA7, 0x00, 0x00, 0x00, 0x00];
    let mut out = [0u8; 128];
    assert_eq!(decompress_into(&lz4_frame, &mut out), Err(DecodeError));

    // Every possible 1-byte input across multiple buffer sizes.
    for b in 0u8..=255 {
        for cap in [0usize, 1, 4, 16, 64, 128] {
            let mut dst = vec![0u8; cap];
            let res = decompress_into(&[b], &mut dst);
            if cap == 0 {
                if b == 0 {
                    assert_eq!(res, Ok(0));
                } else {
                    assert_eq!(res, Err(DecodeError));
                }
            } else if (b >> 4) == 0 {
                assert_eq!(res, Ok(0));
            } else {
                assert_eq!(res, Err(DecodeError));
            }
        }
    }
}

#[test]
fn dirty_buffer_reuse_and_multi_block_slice_decoding() {
    let b1 = push_literal_only_block(b"first-block!");
    let b2 = encode_single_match_block(b"xy", 2, 10, b"12345");
    let b3 = push_literal_only_block(b"");

    let mut shared = [0xDEu8; 64];
    let n1 = decompress_into(&b1, &mut shared[..12]).unwrap();
    assert_eq!(n1, 12);
    assert_eq!(&shared[..12], b"first-block!");

    let n2 = decompress_into(&b2, &mut shared[12..12 + 17]).unwrap();
    assert_eq!(n2, 17);
    assert_eq!(&shared[12..29], b"xyxyxyxyxyxy12345");

    // Adjacent sentinel bytes untouched when decoding into exact sub-slices.
    assert!(shared[29..].iter().all(|&b| b == 0xDE));

    let n3 = decompress_into(&b3, &mut shared[29..29]).unwrap();
    assert_eq!(n3, 0);
    assert_eq!(&shared[..29], b"first-block!xyxyxyxyxyxy12345");
}
