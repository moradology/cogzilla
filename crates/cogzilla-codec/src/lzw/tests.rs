use super::*;

/// Encode a sequence of MSB-first TIFF LZW codes at variable bit widths (9..=12).
fn pack_lzw_codes(codes: &[(u16, u8)]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut acc: u64 = 0;
    let mut bits: u32 = 0;
    for &(code, width) in codes {
        acc = (acc << width) | (code as u64);
        bits += width as u32;
        while bits >= 8 {
            bits -= 8;
            out.push(((acc >> bits) & 0xFF) as u8);
        }
    }
    if bits > 0 {
        out.push(((acc << (8 - bits)) & 0xFF) as u8);
    }
    // Pad with 16 trailing bytes so `(bit_pos >> 3) + 8 <= src_len` holds in the 12-bit batch loop.
    out.extend_from_slice(&[0u8; 16]);
    out
}

#[test]
fn full_output_allows_control_codes_and_counts_a_dictionary_phrase() {
    let stream = |codes: &[u16]| pack_lzw_codes(&codes.iter().map(|&c| (c, 9)).collect::<Vec<_>>());
    let mut dec = LzwDecoder::new();
    let mut out = [0; 1];
    assert_eq!(
        dec.decode_into(&stream(&[65, CLEAR_CODE, EOI_CODE]), &mut out, false)
            .unwrap(),
        1
    );
    assert!(matches!(
        dec.decode_into(&stream(&[65, FIRST_CODE, EOI_CODE]), &mut out, false),
        Err(CodecError::SizeMismatch {
            expected: 1,
            got: 3
        })
    ));
}

#[test]
fn packed_literal_store_has_stream_byte_order() {
    let codes: Vec<_> = [CLEAR_CODE]
        .into_iter()
        .chain(65..=80)
        .chain([EOI_CODE])
        .map(|code| (code, 9))
        .collect();
    let mut dst = [0; 16];
    assert_eq!(
        LzwDecoder::new()
            .decode(&pack_lzw_codes(&codes), &mut dst)
            .unwrap(),
        16
    );
    assert_eq!(&dst, b"ABCDEFGHIJKLMNOP");
}

#[test]
fn lzw_12bit_batch_long_followed_by_short_never_overflows_or_underflows() {
    // Build a valid TIFF LZW stream that reaches 12-bit mode with a long entry (len = 36)
    // and a short entry (len = 2), then emits [long(36), short(2), short(2), short(2)]
    // starting right at `out_pos = out_len - 40` (inside the 4-code 12-bit batch loop).
    // Previously, `c0` advanced `out_pos` to `out_len - 4` and `c1..c3` wrote 8 bytes
    // unaligned past `out_len` (heap OOB write) and could underflow `out_len - out_pos`.
    let mut codes: Vec<(u16, u8)> = Vec::new();
    let mut width: u8 = 9;
    let mut next_code: u16 = 258;
    codes.push((256, width)); // CLEAR

    // First emit a run of 'A' (65) to grow a long dictionary string up to length 36:
    // code 258 = AA (len 2), 259 = AAA (len 3), ..., 292 = A*36 (len 36).
    let mut emitted: usize = 0;
    codes.push((65, width));
    emitted += 1;
    let mut long_code: u16 = 65;
    for _ in 0..35 {
        // Re-emit previous code to grow length by 1, then emit literal 65 to step steadily
        codes.push((long_code, width));
        emitted += long_code.saturating_sub(256).max(1) as usize;
        long_code = next_code;
        next_code += 1;
        if next_code == (1u16 << width) - 1 && width < 12 {
            width += 1;
        }
    }
    // Actually compute exact lengths by decoding into a generous buffer first.
    // Fill table past 2047 so code_bits reaches 12.
    let short_code: u16 = 258; // len 2 ("AA")
    let mut sym: u16 = 0;
    while width < 12 {
        codes.push((sym & 0xFF, width));
        emitted += 1;
        sym = sym.wrapping_add(17);
        next_code += 1;
        if next_code == (1u16 << width) - 1 && width < 12 {
            width += 1;
        }
    }
    // Ensure we are strictly inside 12-bit mode (`width == 12`) with `prev_code != CLEAR`.
    for _ in 0..4 {
        codes.push((66, width));
        emitted += 1;
    }
    // Now measure exact decoded length up to this prefix.
    let mut dec = LzwDecoder::new();
    let mut probe = vec![0u8; emitted + 4096];
    let mut prefix_with_eoi = codes.clone();
    prefix_with_eoi.push((257, width));
    let prefix_len = dec
        .decode(&pack_lzw_codes(&prefix_with_eoi), &mut probe)
        .unwrap();

    // Append the 4-code 12-bit batch: [long_code (len 36), short_code (2), short_code (2), long_code (36)]
    // Case A: out_len = prefix_len + 40 -> `c0` leaves 4 bytes, `c1` (len 2) leaves 2 bytes,
    // `c2` (len 2) fills to exact `out_len`, `c3` (len 36) hits `avail = 0`.
    // Case B: out_len = prefix_len + 39 -> `c0` leaves 3 bytes, `c1` (len 2) leaves 1 byte,
    // `c2` (len 2) overflows by 1 byte -> must clamp & return Ok(out_len) without OOB write or underflow!
    codes.push((long_code, 12));
    codes.push((short_code, 12));
    codes.push((short_code, 12));
    codes.push((long_code, 12));
    codes.push((257, 12)); // EOI
    let stream = pack_lzw_codes(&codes);

    for extra in [40usize, 39, 38, 37, 41] {
        let mut out = vec![0xCDu8; prefix_len + extra];
        let got = dec.decode(&stream, &mut out).unwrap();
        assert_eq!(got, prefix_len + extra);
        assert!(matches!(dec.decode_into(&stream, &mut out, false),
            Err(CodecError::SizeMismatch { expected, got }) if expected == out.len() && got > expected));
    }
}

/// Safe, single-code-at-a-time reference TIFF MSB-first (early-change) LZW decoder.
fn reference_lzw_decode_single_code(src: &[u8], max_out: usize) -> Result<Vec<u8>, CodecError> {
    let mut dict: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
    dict.push(Vec::new()); // 256 = CLEAR
    dict.push(Vec::new()); // 257 = EOI

    let mut out = Vec::new();
    let mut bit_pos: usize = 0;
    let src_bits = src.len() * 8;
    let mut code_bits: u32 = 9;
    let mut prev: Option<Vec<u8>> = None;

    while bit_pos + (code_bits as usize) <= src_bits && out.len() < max_out {
        let mut code: u16 = 0;
        for _ in 0..code_bits {
            let byte = src[bit_pos >> 3];
            let bit = (byte >> (7 - (bit_pos & 7))) & 1;
            code = (code << 1) | (bit as u16);
            bit_pos += 1;
        }
        if code == EOI_CODE {
            break;
        }
        if code == CLEAR_CODE {
            dict.truncate(FIRST_CODE as usize);
            code_bits = 9;
            prev = None;
            continue;
        }
        let entry = if let Some(ref prev_str) = prev {
            if (code as usize) < dict.len() {
                let s = dict[code as usize].clone();
                if dict.len() < MAX_TABLE {
                    let mut new_s = prev_str.clone();
                    new_s.push(s[0]);
                    dict.push(new_s);
                }
                s
            } else if (code as usize) == dict.len() {
                let mut s = prev_str.clone();
                s.push(prev_str[0]);
                if dict.len() < MAX_TABLE {
                    dict.push(s.clone());
                }
                s
            } else {
                return Err(CodecError::Lzw("out-of-range LZW code"));
            }
        } else {
            if code >= 256 {
                return Err(CodecError::Lzw("first code after CLEAR must be literal"));
            }
            dict[code as usize].clone()
        };

        let remain = max_out - out.len();
        let take = entry.len().min(remain);
        out.extend_from_slice(&entry[..take]);
        if take < entry.len() {
            break;
        }
        prev = Some(entry);
        if dict.len() == ((1usize << code_bits) - 1) && code_bits < 12 {
            code_bits += 1;
        }
    }
    Ok(out)
}

#[test]
fn lzw_hostile_truncated_corrupt_all_zero_and_all_ff_streams_never_panic_or_oob() {
    let mut dec = LzwDecoder::new();
    let out_sizes = [0usize, 1, 2, 7, 8, 15, 16, 39, 40, 64, 512];

    // 1. Empty and short truncated streams
    let truncated_cases: Vec<Vec<u8>> = vec![
        vec![],
        vec![0x80],
        vec![0x80, 0x00],
        vec![0x80, 0x01, 0x02],
        vec![0x80, 0x20, 0x90, 0x48, 0x24],
        pack_lzw_codes(&[(CLEAR_CODE, 9)]),
        pack_lzw_codes(&[(CLEAR_CODE, 9), (65, 9)]),
    ];
    for src in &truncated_cases {
        for &out_len in &out_sizes {
            let mut out = vec![0xAAu8; out_len];
            match dec.decode(src, &mut out) {
                Ok(n) => assert!(n <= out_len, "decoded len {n} exceeded out_len {out_len}"),
                Err(CodecError::Lzw(_)) => {}
                Err(other) => panic!("unexpected error variant: {other:?}"),
            }
        }
    }

    // 2. All-0x00 and all-0xFF streams across tail-loop and fast-loop lengths
    for &fill in &[0x00u8, 0xFFu8] {
        for &src_len in &[1usize, 2, 7, 8, 15, 16, 64, 512] {
            let src = vec![fill; src_len];
            for &out_len in &out_sizes {
                let mut out = vec![0x55u8; out_len];
                match dec.decode(&src, &mut out) {
                    Ok(n) => assert!(n <= out_len),
                    Err(CodecError::Lzw(_)) => {}
                    Err(other) => panic!("unexpected error variant: {other:?}"),
                }
            }
        }
    }

    // 3. Explicitly corrupt code streams must return Err(CodecError::Lzw) without panicking
    let corrupt_streams = [
        // Non-literal immediately after CLEAR (in fast loop and tail loop)
        pack_lzw_codes(&[(CLEAR_CODE, 9), (258, 9), (EOI_CODE, 9)]),
        pack_lzw_codes(&[(CLEAR_CODE, 9), (400, 9), (EOI_CODE, 9)]),
        // Out-of-range code mid-stream
        pack_lzw_codes(&[(CLEAR_CODE, 9), (65, 9), (66, 9), (500, 9), (EOI_CODE, 9)]),
        // Out-of-range code without CLEAR
        pack_lzw_codes(&[(300, 9), (EOI_CODE, 9)]),
    ];
    for src in &corrupt_streams {
        // With room past any valid prefix literals, the corrupt code must be reached and rejected.
        for &out_len in &[8usize, 32, 256] {
            let mut out = vec![0u8; out_len];
            let res = dec.decode(src, &mut out);
            assert!(
                matches!(res, Err(CodecError::Lzw(_))),
                "expected Lzw error for corrupt stream with out_len={out_len}, got {res:?}"
            );
        }
        // With tiny output buffer (1 byte), decoder either stops cleanly at out_len or rejects.
        let mut tiny = [0u8; 1];
        match dec.decode(src, &mut tiny) {
            Ok(n) => assert!(n <= 1),
            Err(CodecError::Lzw(_)) => {}
            Err(other) => panic!("unexpected error variant: {other:?}"),
        }
    }
}

#[test]
fn lzw_max_code_overflow_table_full_and_reset_never_panics() {
    let mut codes: Vec<(u16, u8)> = Vec::new();
    let mut width: u8 = 9;
    let mut next_code: u16 = FIRST_CODE;
    codes.push((CLEAR_CODE, width));
    codes.push((65, width)); // first literal after CLEAR

    // Fill the entire 4096-entry table without CLEAR so `next_code` reaches MAX_TABLE (4096).
    let mut sym: u16 = 0;
    while (next_code as usize) < MAX_TABLE {
        codes.push((sym & 0xFF, width));
        sym = sym.wrapping_add(13);
        next_code += 1;
        if next_code == (1u16 << width) - 1 && width < 12 {
            width += 1;
        }
    }
    assert_eq!(width, 12);
    assert_eq!(next_code as usize, MAX_TABLE);

    // Continue emitting valid 12-bit codes at table-full (exercises `insert_table = false`
    // in both the 4-code 12-bit batch path and the single-code loop), including code 4095.
    for batch in 0..8u16 {
        codes.push((4095, 12));
        codes.push((258 + batch, 12));
        codes.push(((batch * 31) & 0xFF, 12));
        codes.push((4094 - batch, 12));
    }
    // Reset table with CLEAR, emit a few more literals, then EOI.
    codes.push((CLEAR_CODE, 12));
    codes.push((90, 9));
    codes.push((91, 9));
    codes.push((EOI_CODE, 9));

    let stream = pack_lzw_codes(&codes);
    let expected = reference_lzw_decode_single_code(&stream, 65536).unwrap();

    let mut dec = LzwDecoder::new();
    let mut out = vec![0xCDu8; expected.len() + 64];
    let got = dec.decode(&stream, &mut out).unwrap();
    assert_eq!(got, expected.len());
    assert_eq!(&out[..got], expected.as_slice());

    // Also test truncated output when table is full.
    let trunc_len = expected.len().saturating_sub(17);
    let mut trunc_out = vec![0xCDu8; trunc_len];
    let got_trunc = dec.decode(&stream, &mut trunc_out).unwrap();
    assert_eq!(got_trunc, trunc_len);
    assert_eq!(trunc_out.as_slice(), &expected[..trunc_len]);
}

#[test]
fn lzw_deterministic_pseudorandom_streams_never_panic_or_oob() {
    let mut dec = LzwDecoder::new();
    let mut state: u64 = 0xDEAD_BEEF_CAFE_BABEu64;
    let next_u8 = |s: &mut u64| -> u8 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        (*s & 0xFF) as u8
    };

    for case in 0..256usize {
        let src_len = 1 + ((case * 37) % 512);
        let mut src = Vec::with_capacity(src_len + 2);
        // Prefix half the streams with a 9-bit CLEAR code (0x80, 0x00) so decoding
        // enters the main table-building loop instead of failing on the very first code.
        if case % 2 == 0 {
            src.push(0x80);
            src.push(0x00);
        }
        for _ in 0..src_len {
            src.push(next_u8(&mut state));
        }
        for &out_len in &[0usize, 1, 7, 16, 40, 256, 2048] {
            let mut out = vec![0xEEu8; out_len];
            match dec.decode(&src, &mut out) {
                Ok(n) => assert!(n <= out_len, "case={case} n={n} > out_len={out_len}"),
                Err(CodecError::Lzw(_)) => {}
                Err(other) => panic!("case={case} unexpected error: {other:?}"),
            }
        }
    }
}

#[test]
fn lzw_12bit_batch_path_matches_single_code_reference() {
    // Build a rich TIFF LZW stream that exercises:
    // - 9 -> 10 -> 11 -> 12 bit-width transitions
    // - inline entries (len <= 6) and long out-of-line entries (len > 6)
    // - KwKwK (`code == next_code`) codes
    // - 4-code 12-bit batch fast path both while inserting (`next_code < 4096`) and full (`next_code == 4096`)
    // - mid-stream CLEAR reset and re-entry into 12-bit batch mode
    let mut codes: Vec<(u16, u8)> = Vec::new();
    let mut width: u8 = 9;
    let mut next_code: u16 = FIRST_CODE;
    codes.push((CLEAR_CODE, width));
    codes.push((b'A' as u16, width));

    // Grow long strings via repeated 'A' runs (produces len 2..=25 entries + KwKwK)
    let mut prev_run_code: u16 = b'A' as u16;
    for step in 0..24u16 {
        // Alternate direct emission and KwKwK (`next_code`) to exercise both paths.
        if step % 3 == 1 {
            codes.push((next_code, width));
            prev_run_code = next_code;
        } else {
            codes.push((prev_run_code, width));
            prev_run_code = next_code;
        }
        next_code += 1;
        if next_code == (1u16 << width) - 1 && width < 12 {
            width += 1;
        }
    }
    let long_code_a = 270u16; // len > 6
    let short_code_a = 258u16; // len == 2

    // Advance into 12-bit mode with varied literals
    let mut sym: u16 = 0;
    while width < 12 {
        codes.push((sym & 0xFF, width));
        sym = sym.wrapping_add(29);
        next_code += 1;
        if next_code == (1u16 << width) - 1 && width < 12 {
            width += 1;
        }
    }

    // Emit many 4-code 12-bit batches mixing literals, inline entries (len 2..=6),
    // and long entries (len > 6) while `next_code` climbs from 2047 all the way to 4096+.
    let mut i = 0u16;
    while i < 600 {
        let c0 = long_code_a + (i % 5);
        let c1 = short_code_a + (i % 4);
        let c2 = i.wrapping_mul(53) & 0xFF;
        let c3 = 260 + (i % 12);
        codes.push((c0, 12));
        codes.push((c1, 12));
        codes.push((c2, 12));
        codes.push((c3, 12));
        next_code = (next_code + 4).min(MAX_TABLE as u16);
        i += 1;
    }
    assert_eq!(next_code as usize, MAX_TABLE);

    // Emit a CLEAR mid-stream and a small 9-bit suffix, then EOI.
    codes.push((CLEAR_CODE, 12));
    codes.push((b'X' as u16, 9));
    codes.push((b'Y' as u16, 9));
    codes.push((258, 9)); // "XY"
    codes.push((EOI_CODE, 9));

    let stream = pack_lzw_codes(&codes);
    let expected = reference_lzw_decode_single_code(&stream, 1 << 20).unwrap();
    assert!(
        expected.len() > 8000,
        "expected substantial 12-bit decoded stream"
    );

    let mut dec = LzwDecoder::new();
    // Exact buffer size
    let mut out_exact = vec![0xABu8; expected.len()];
    let got_exact = dec.decode_into(&stream, &mut out_exact, false).unwrap();
    assert_eq!(got_exact, expected.len());
    assert_eq!(out_exact, expected);

    // Generous buffer size (also verifies trailing 8-byte scrub leaves decoded prefix intact)
    let mut out_large = vec![0xCDu8; expected.len() + 64];
    let got_large = dec.decode(&stream, &mut out_large).unwrap();
    assert_eq!(got_large, expected.len());
    assert_eq!(&out_large[..got_large], expected.as_slice());

    // Truncated output sizes right across batch boundaries
    for trunc in [
        1usize,
        15,
        16,
        39,
        40,
        41,
        expected.len() / 2,
        expected.len() - 1,
    ] {
        let mut out_trunc = vec![0xEFu8; trunc];
        let got_trunc = dec.decode(&stream, &mut out_trunc).unwrap();
        assert_eq!(got_trunc, trunc);
        assert_eq!(out_trunc.as_slice(), &expected[..trunc]);
    }
}

/// Minimal TIFF MSB-first (early-change) LZW encoder for property testing.
fn encode_tiff_lzw(data: &[u8]) -> Vec<u8> {
    use std::collections::HashMap;
    let mut codes: Vec<(u16, u8)> = Vec::with_capacity(data.len() + 2);
    let mut table: HashMap<(u16, u8), u16> = HashMap::new();
    let mut width: u8 = 9;
    let mut next_code: u16 = FIRST_CODE;

    codes.push((CLEAR_CODE, width));
    if let Some((&first, rest)) = data.split_first() {
        let mut prefix = first as u16;
        for &byte in rest {
            if let Some(&existing) = table.get(&(prefix, byte)) {
                prefix = existing;
            } else {
                codes.push((prefix, width));
                table.insert((prefix, byte), next_code);
                next_code += 1;
                // Decoder inserts one code behind the encoder, so early-change bumps
                // width after the encoder inserts `(1 << width) - 1` (next_code == 1 << width).
                if next_code == (1u16 << width) && width < 12 {
                    width += 1;
                } else if next_code == (MAX_TABLE as u16) - 1 {
                    codes.push((CLEAR_CODE, width));
                    table.clear();
                    width = 9;
                    next_code = FIRST_CODE;
                }
                prefix = byte as u16;
            }
        }
        codes.push((prefix, width));
        // If emitting the final `prefix` causes the decoder to insert code `(1 << width) - 2`
        // (reaching `next_code == (1 << width) - 1`), early-change bumps `code_bits` before EOI.
        if next_code == (1u16 << width) - 1 && width < 12 {
            width += 1;
        }
    }
    codes.push((EOI_CODE, width));
    pack_lzw_codes(&codes)
}

#[test]
fn lzw_encoder_eoi_width_bump_at_bit_width_boundaries_and_12bit() {
    // 254 distinct bytes hits the exact 9->10 bit early-change boundary right before EOI.
    let exact_254: Vec<u8> = (0u8..=253).collect();
    // High-entropy stream crossing 9->10, 10->11, 11->12, and 4096-entry table reset.
    let mut long_12bit = Vec::with_capacity(4500);
    let mut s = 0x1234_5678_9ABC_DEF0u64;
    for _ in 0..4500 {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        long_12bit.push((s >> 56) as u8);
    }

    let mut dec = LzwDecoder::new();
    for payload in [
        &exact_254[..253],
        &exact_254[..254],
        &long_12bit[..766],
        &long_12bit[..1790],
        &long_12bit[..],
    ] {
        let encoded = encode_tiff_lzw(payload);
        let mut out = vec![0xAAu8; payload.len()];
        let got = dec
            .decode_into(&encoded, &mut out, false)
            .unwrap_or_else(|e| panic!("len={} failed: {e:?}", payload.len()));
        assert_eq!(got, payload.len());
        assert_eq!(out.as_slice(), payload, "len={} mismatch", payload.len());

        let ref_out = reference_lzw_decode_single_code(&encoded, payload.len().max(1)).unwrap();
        assert_eq!(ref_out.as_slice(), payload);
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod proptests {
    use super::*;
    use proptest::prelude::*;

    fn lzw_payload_strategy() -> impl Strategy<Value = Vec<u8>> {
        prop_oneof![
            // Arbitrary byte payloads (short to medium, including 9->10 boundary)
            proptest::collection::vec(any::<u8>(), 0..=512),
            // Repetitive / structured payloads that build long dictionary chains
            (proptest::collection::vec(any::<u8>(), 1..=16), 1usize..=64,).prop_map(
                |(pat, reps)| {
                    let mut out = Vec::with_capacity(pat.len() * reps);
                    for i in 0..reps {
                        for &b in &pat {
                            out.push(b.wrapping_add((i & 3) as u8));
                        }
                    }
                    out
                }
            ),
            // Seeded high-entropy 12-bit-reaching payloads (2100..=2600 bytes)
            (any::<u64>(), 2100usize..=2600).prop_map(|(seed, len)| {
                let mut x = seed;
                (0..len)
                    .map(|_| {
                        x = x
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        (x >> 56) as u8
                    })
                    .collect()
            }),
        ]
    }

    proptest! {
        #[test]
        fn lzw_encode_decode_roundtrip_matches_reference(data in lzw_payload_strategy()) {
            let encoded = encode_tiff_lzw(&data);
            let mut dec = LzwDecoder::new();
            let mut out = vec![0xAAu8; data.len()];
            let got = dec.decode_into(&encoded, &mut out, false)
                .expect("valid TIFF LZW stream must decode");
            prop_assert_eq!(got, data.len());
            prop_assert_eq!(&out, &data);

            let ref_out = reference_lzw_decode_single_code(&encoded, data.len().max(1))
                .expect("reference single-code decoder must succeed");
            prop_assert_eq!(&ref_out, &data);
        }

        #[test]
        fn lzw_hostile_random_streams_never_panic_or_oob(
            src in proptest::collection::vec(any::<u8>(), 0..=256),
            out_len in 0usize..=512,
        ) {
            let mut dec = LzwDecoder::new();
            let mut out = vec![0x5Au8; out_len];
            match dec.decode(&src, &mut out) {
                Ok(n) => prop_assert!(n <= out_len),
                Err(CodecError::Lzw(_)) => {}
                Err(other) => prop_assert!(false, "unexpected error: {other:?}"),
            }
        }
    }
}
