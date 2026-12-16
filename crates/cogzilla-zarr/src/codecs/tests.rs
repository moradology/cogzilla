use super::*;
use crate::fixture::little_endian_bytes;
use crate::{ChunkKeyEncoding, CodecSpec};

fn make_meta(
    shape: Vec<u64>,
    dtype: SampleType,
    endian: Endianness,
    codecs: Vec<CodecSpec>,
) -> ArrayMeta {
    ArrayMeta {
        version: ZarrVersion::V3,
        shape: shape.clone(),
        chunk_shape: shape,
        dtype,
        string_dtype: None,
        endianness: endian,
        fill_value: None,
        fill_value_typed: None,
        codecs,
        chunk_key: ChunkKeyEncoding::Default { separator: '/' },
        dimension_names: None,
        attributes: Default::default(),
        unreadable: None,
        cf_unsigned: false,
        stage_plan: None,
    }
}

fn v2_filters(dtype: &str, shape: &[u64], filters: Value) -> ArrayMeta {
    ArrayMeta::from_v2_value(
        &serde_json::json!({
            "zarr_format": 2, "dtype": dtype, "shape": shape, "chunks": shape, "filters": filters
        }),
        None,
    )
    .unwrap()
}

#[test]
fn numcodecs_wire_dtypes_and_shuffle_default() {
    use serde_json::json;
    let shuffle = v2_filters("|u1", &[8], json!([{"id":"shuffle"}]));
    assert_eq!(
        decode_chunk_bytes(&shuffle, &[1, 5, 2, 6, 3, 7, 4, 8], "0").unwrap(),
        [1, 2, 3, 4, 5, 6, 7, 8]
    );
    let delta = v2_filters(
        "<f2",
        &[3],
        json!([{"id":"delta","dtype":"<f2","astype":"<f4"}]),
    );
    let raw: Vec<_> = [0.25f32, 2048.0, -2048.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let got = decode_chunk_bytes(&delta, &raw, "0").unwrap();
    let vals: Vec<_> = got
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| half::f16::from_ne_bytes(b).to_f32())
        .collect();
    assert_eq!(vals, [0.25, 2048.0, 0.25]);
    let fixed = v2_filters(
        "|u1",
        &[1],
        json!([{"id":"fixedscaleoffset","dtype":"|u1","astype":"<i2","offset":10.0,"scale":0.09}]),
    );
    assert_eq!(
        decode_chunk_bytes(&fixed, &(-1i16).to_le_bytes(), "0").unwrap(),
        [255]
    );

    let bits = v2_filters(
        "<f4",
        &[1],
        json!([{"id":"bitround","keepbits":8},{"id":"delta","dtype":"<i4"}]),
    );
    assert_eq!(
        decode_chunk_bytes(&bits, &0x3fa00000i32.to_le_bytes(), "0").unwrap(),
        1.25f32.to_ne_bytes()
    );
    let v3 = make_meta(
        vec![1],
        SampleType::Uint8,
        Endianness::Little,
        vec![
            CodecSpec {
                name: "bitround".into(),
                configuration: json!({"keepbits":3}),
            },
            little_endian_bytes(),
        ],
    );
    assert_eq!(decode_chunk_bytes(&v3, &[0xc0], "c/0").unwrap(), [192]);
}

#[test]
fn crc32c_prefix_in_numeric_string_and_streamed_plane() {
    let filters = serde_json::json!([{"id":"crc32c","location":"start"}]);
    let numbers = v2_filters("|u1", &[3, 1, 3], filters.clone());
    let strings = v2_filters("|S9", &[1], filters);
    let raw = [
        0x83, 0x92, 0x06, 0xe3, b'1', b'2', b'3', b'4', b'5', b'6', b'7', b'8', b'9',
    ];
    assert_eq!(
        decode_chunk_bytes(&numbers, &raw, "0").unwrap(),
        b"123456789"
    );
    assert_eq!(
        decode_string_chunk(&strings, &raw, "0", 1).unwrap(),
        ["123456789"]
    );
    let plan = PlaneSlicePlan::try_compile(
        &numbers,
        &numbers.shape,
        &numbers.codecs,
        1,
        2,
        &[(0, 1)],
        "0",
    )
    .unwrap()
    .unwrap();
    assert_eq!(
        plan.extract_plane_bytes(&raw, "0").unwrap().as_ref(),
        b"456"
    );
    let mut bad = raw;
    bad[0] ^= 1;
    assert!(plan.extract_plane_bytes(&bad, "0").is_err());
}

#[test]
fn blosc_wrapped_gzip_has_variable_intermediate_length() {
    let meta = v2_filters(
        "|u1",
        &[1],
        serde_json::json!([{"id":"gzip"},{"id":"blosc"}]),
    );
    // Numcodecs 0.17.1 Blosc wrapping a 21-byte gzip stream.
    let raw = b64_decode("AgEzARUAAAAVAAAAJQAAAB+LCAAAAAAAAhPTAgBbJrkJAQAAAA==");
    assert_eq!(decode_chunk_bytes(&meta, &raw, "0").unwrap(), [42]);
}

fn shuffle_bytes(src: &[u8], elem_size: usize) -> Vec<u8> {
    let count = src.len() / elem_size;
    let mut out = vec![0u8; src.len()];
    for i in 0..count {
        for b in 0..elem_size {
            out[b * count + i] = src[i * elem_size + b];
        }
    }
    out
}

fn compress_zstd(src: &[u8]) -> Vec<u8> {
    if cfg!(all(feature = "c-codecs", not(target_arch = "wasm32"))) {
        return cogzilla_codec::compress_zstd(src, 3).unwrap();
    }
    // The pure-Rust build only decodes Zstd. Wrap these small fixtures in
    // a single-segment frame with one final raw block (RFC 8878).
    assert!(src.len() <= 128 * 1024);
    let size = src.len() as u32;
    let mut frame = vec![0x28, 0xb5, 0x2f, 0xfd, 0xa0];
    frame.extend_from_slice(&size.to_le_bytes());
    frame.extend_from_slice(&((size << 3) | 1).to_le_bytes()[..3]);
    frame.extend_from_slice(src);
    frame
}

#[test]
fn three_codec_chain_bytes_shuffle_zstd_decodes_exact_samples() {
    let samples: Vec<f32> = (0..64).map(|i| i as f32 * 1.25 - 10.0).collect();
    // Encode order: bytes(big) -> shuffle(4) -> zstd
    let mut be_bytes = Vec::with_capacity(samples.len() * 4);
    for &v in &samples {
        be_bytes.extend_from_slice(&v.to_be_bytes());
    }
    let shuffled = shuffle_bytes(&be_bytes, 4);
    let compressed = compress_zstd(&shuffled);

    let meta = make_meta(
        vec![8, 8],
        SampleType::Float32,
        Endianness::Big,
        vec![
            CodecSpec {
                name: "bytes".into(),
                configuration: serde_json::json!({"endian": "big"}),
            },
            CodecSpec {
                name: "shuffle".into(),
                configuration: serde_json::json!({"elementsize": 4}),
            },
            CodecSpec {
                name: "zstd".into(),
                configuration: serde_json::json!({"level": 3}),
            },
        ],
    );

    let decoded = decode_chunk_bytes(&meta, &compressed, "c/0/0").unwrap();
    let got: Vec<f32> = decoded
        .chunks_exact(4)
        .map(|c| f32::from_ne_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(got, samples);
}

#[test]
fn zlib_and_lz4_block_and_frame_decode_cleanly() {
    let payload: Vec<u8> = (0..256u32).flat_map(|v| v.to_le_bytes()).collect();

    // zlib round-trip
    let zbuf = cogzilla_codec::compress_zlib(&payload).unwrap();
    let meta_z = make_meta(
        vec![16, 16],
        SampleType::Uint32,
        Endianness::Little,
        vec![
            little_endian_bytes(),
            CodecSpec {
                name: "zlib".into(),
                configuration: Value::Null,
            },
        ],
    );
    assert_eq!(decode_chunk_bytes(&meta_z, &zbuf, "0.0").unwrap(), payload);

    // numcodecs LZ4 raw block (literal-only block: 16 bytes)
    let small: Vec<u8> = (0..16u8).collect();
    let mut lz4_raw = Vec::new();
    lz4_raw.extend_from_slice(&(16u32).to_le_bytes());
    lz4_raw.push(0xF0); // lit_len = 15 + next byte
    lz4_raw.push(1); // +1 = 16 literals, no match
    lz4_raw.extend_from_slice(&small);
    let meta_lz4 = make_meta(
        vec![4, 4],
        SampleType::Uint8,
        Endianness::Little,
        vec![
            little_endian_bytes(),
            CodecSpec {
                name: "lz4".into(),
                configuration: Value::Null,
            },
        ],
    );
    assert_eq!(
        decode_chunk_bytes(&meta_lz4, &lz4_raw, "0.0").unwrap(),
        small
    );

    // LZ4 frame with uncompressed block
    let mut lz4_frame = vec![0x04, 0x22, 0x4D, 0x18, 0x60, 0x40, 0x82];
    lz4_frame.extend_from_slice(&(0x8000_0000u32 | 16).to_le_bytes());
    lz4_frame.extend_from_slice(&small);
    lz4_frame.extend_from_slice(&0u32.to_le_bytes());
    assert_eq!(
        decode_chunk_bytes(&meta_lz4, &lz4_frame, "0.0").unwrap(),
        small
    );
}

#[test]
fn unknown_codec_is_named_error_listing_supported() {
    let meta = make_meta(
        vec![4, 4],
        SampleType::Uint8,
        Endianness::Little,
        vec![CodecSpec {
            name: "mystery_codec".into(),
            configuration: Value::Null,
        }],
    );
    let err = decode_chunk_bytes(&meta, &[0u8; 16], "c/1/2").unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("mystery_codec"), "{msg}");
    assert!(msg.contains("c/1/2"), "{msg}");
    assert!(msg.contains("zstd"), "{msg}");
}

#[test]
fn truncated_and_oversized_payloads_never_panic_or_overallocate() {
    let meta_zstd = make_meta(
        vec![4, 4],
        SampleType::Float32,
        Endianness::Little,
        vec![
            little_endian_bytes(),
            CodecSpec {
                name: "zstd".into(),
                configuration: Value::Null,
            },
        ],
    );
    // Truncated zstd
    assert!(decode_chunk_bytes(&meta_zstd, &[0x28, 0xb5], "c/0/0").is_err());

    // Hostile LZ4 header claiming 2 GiB
    let meta_lz4 = make_meta(
        vec![4, 4],
        SampleType::Float32,
        Endianness::Little,
        vec![
            little_endian_bytes(),
            CodecSpec {
                name: "lz4".into(),
                configuration: Value::Null,
            },
        ],
    );
    let hostile = 0x7FFF_FFFFu32.to_le_bytes();
    assert!(decode_chunk_bytes(&meta_lz4, &hostile, "c/0/0").is_err());

    // Chunk shape exceeding MAX_DECODED_CHUNK_BYTES (e.g. 10000 x 10000 f32 = 400 MB)
    let huge = make_meta(
        vec![10000, 10000],
        SampleType::Float32,
        Endianness::Little,
        vec![little_endian_bytes()],
    );
    let err = decode_chunk_bytes(&huge, &[], "c/0/0").unwrap_err();
    assert!(matches!(err, ZarrError::ChunkTooLarge { .. }), "{err}");
}

#[test]
fn zarr_v3_crc32c_codec_verifies_and_rejects_corrupt_or_truncated_payloads() {
    let vals: [f32; 4] = [1.5, -2.25, 42.0, 0.0];
    let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let crc = crate::codec_primitives::crc32c(&raw);
    let mut with_crc = raw.clone();
    with_crc.extend_from_slice(&crc.to_le_bytes());

    let meta = make_meta(
        vec![2, 2],
        SampleType::Float32,
        Endianness::Little,
        vec![
            CodecSpec {
                name: "bytes".into(),
                configuration: serde_json::json!({"endian": "little"}),
            },
            CodecSpec {
                name: "crc32c".into(),
                configuration: serde_json::json!({}),
            },
        ],
    );

    let decoded = decode_chunk_bytes(&meta, &with_crc, "c/0/0").expect("valid crc32c");
    assert_eq!(decoded, raw);

    // Corrupt one payload byte -> Codec error
    let mut bad = with_crc.clone();
    bad[0] ^= 0x01;
    let err = decode_chunk_bytes(&meta, &bad, "c/0/0").unwrap_err();
    assert!(
        matches!(err, ZarrError::Codec { ref codec, .. } if codec == "crc32c"),
        "{err}"
    );

    // Truncated (< 4 bytes) -> Codec error
    let err_short = decode_chunk_bytes(&meta, &[1, 2, 3], "c/0/0").unwrap_err();
    assert!(
        matches!(err_short, ZarrError::Codec { ref codec, .. } if codec == "crc32c"),
        "{err_short}"
    );
}

#[test]
fn hdf5_fletcher32_matches_spec_odd_even_multiblock_and_rejects_corruption() {
    // Test exact H5_checksum_fletcher32 vectors:
    // Odd length: b"abc" -> words [0x6162, 0x6300]
    // sum1 = 0x6162 + 0x6300 = 0xc462
    // sum2 = 0x6162 + 0xc462 = 0x125c4 -> reduce -> 0x25c5
    // expected = (0x25c5 << 16) | 0xc462 = 0x25c5_c462
    assert_eq!(hdf5_fletcher32(b"abc"), 0x25c5_c462);

    // Even length: b"abcd" -> words [0x6162, 0x6364]
    // sum1 = 0xc4c6, sum2 = 0x6162 + 0xc4c6 = 0x12628 -> 0x2629
    assert_eq!(hdf5_fletcher32(b"abcd"), 0x2629_c4c6);

    // Multi-block (> 360 words = 720 bytes, plus odd trailing byte)
    let big_payload: Vec<u8> = (0..1025).map(|i| (i % 251) as u8).collect();
    let sum = hdf5_fletcher32(&big_payload);
    let mut with_trailer = big_payload.clone();
    with_trailer.extend_from_slice(&sum.to_le_bytes());

    // Filter on 4x1 u8 array + zlib outer compressor + fletcher32 filter
    let vals: [u8; 4] = [0x10, 0x20, 0x30, 0x40];
    let mut raw_f = vals.to_vec();
    raw_f.extend_from_slice(&hdf5_fletcher32(&vals).to_le_bytes());
    let compressed = cogzilla_codec::compress_zlib(&raw_f).unwrap();
    let meta = make_meta(
        vec![2, 2],
        SampleType::Uint8,
        Endianness::Little,
        vec![
            little_endian_bytes(),
            CodecSpec {
                name: "fletcher32".into(),
                configuration: Value::Null,
            },
            CodecSpec {
                name: "zlib".into(),
                configuration: serde_json::json!({"level": 6}),
            },
        ],
    );
    let decoded = decode_chunk_bytes(&meta, &compressed, "c/0/0").expect("valid zlib+fletcher32");
    assert_eq!(decoded, vals);

    // Flip 1 bit in raw fletcher32 stream -> ZarrError::Codec (maps to 400)
    let mut corrupt_f = raw_f.clone();
    corrupt_f[2] ^= 0x80;
    let meta_only_f = make_meta(
        vec![2, 2],
        SampleType::Uint8,
        Endianness::Little,
        vec![
            little_endian_bytes(),
            CodecSpec {
                name: "fletcher32".into(),
                configuration: Value::Null,
            },
        ],
    );
    let err = decode_chunk_bytes(&meta_only_f, &corrupt_f, "c/0/0").unwrap_err();
    assert!(
        matches!(err, ZarrError::Codec { ref codec, .. } if codec == "fletcher32"),
        "{err}"
    );

    // Truncated (< 4 bytes) -> Codec error
    let err_short = decode_chunk_bytes(&meta_only_f, &[1, 2, 3], "c/0/0").unwrap_err();
    assert!(
        matches!(err_short, ZarrError::Codec { ref codec, .. } if codec == "fletcher32"),
        "{err_short}"
    );
    assert_eq!(with_trailer.len(), 1029);
}

#[test]
fn decodes_fixed_bytes_utf32_and_vlen_utf8_string_chunks() {
    // 1. |S6 fixed ASCII/UTF-8 bytes (NUL-padded)
    let s_meta = ArrayMeta::from_v2(
        br#"{"zarr_format":2,"shape":[3],"chunks":[3],"dtype":"|S6"}"#,
        None,
    )
    .unwrap();
    let mut s_raw = Vec::new();
    for w in [b"ctrl\0\0", b"ens01\0", b"ens02\0"] {
        s_raw.extend_from_slice(w);
    }
    assert_eq!(
        decode_string_chunk(&s_meta, &s_raw, "0", 3).unwrap(),
        vec!["ctrl", "ens01", "ens02"]
    );

    // 2. >U4 big-endian UTF-32 codepoints compressed with zstd
    let u_meta = ArrayMeta::from_v2(
        br#"{"zarr_format":2,"shape":[2],"chunks":[3],"dtype":">U4","compressor":{"id":"zstd","level":3}}"#,
        None,
    )
    .unwrap();
    let mut u_raw = Vec::new();
    for s in ["ssp1", "ssp5", ""] {
        let mut chars: Vec<char> = s.chars().collect();
        chars.resize(4, '\0');
        for c in chars {
            u_raw.extend_from_slice(&(c as u32).to_be_bytes());
        }
    }
    let u_comp = compress_zstd(&u_raw);
    assert_eq!(
        decode_string_chunk(&u_meta, &u_comp, "0", 2).unwrap(),
        vec!["ssp1", "ssp5"]
    );

    // 3. |O + vlen-utf8 + zstd
    let v_meta = ArrayMeta::from_v2(
        br#"{"zarr_format":2,"shape":[2],"chunks":[3],"dtype":"|O","filters":[{"id":"vlen-utf8"}],"compressor":{"id":"zstd","level":3}}"#,
        None,
    )
    .unwrap();
    let mut v_raw = Vec::new();
    v_raw.extend_from_slice(&3u32.to_le_bytes());
    for s in ["historical", "ssp245", "tail"] {
        v_raw.extend_from_slice(&(s.len() as u32).to_le_bytes());
        v_raw.extend_from_slice(s.as_bytes());
    }
    let v_comp = compress_zstd(&v_raw);
    assert_eq!(
        decode_string_chunk(&v_meta, &v_comp, "0", 2).unwrap(),
        vec!["historical", "ssp245"]
    );
}

#[test]
fn complex_big_endian_swaps_per_component_not_across_re_im() {
    // >c8 (big-endian complex64): byteswapping must use component width 4 (keeping re then im),
    // NOT 8 (which would swap re and im).
    let meta = ArrayMeta::from_v2(
        br#"{"zarr_format":2,"shape":[2,2],"chunks":[2,2],"dtype":">c8"}"#,
        None,
    )
    .unwrap();
    let pairs: [(f32, f32); 4] = [(1.25, -3.5), (-7.0, 0.25), (10.0, 20.0), (-0.5, -1.5)];
    let mut raw = Vec::with_capacity(32);
    for (r, i) in pairs {
        raw.extend_from_slice(&r.to_be_bytes());
        raw.extend_from_slice(&i.to_be_bytes());
    }
    let decoded = decode_chunk_bytes(&meta, &raw, "0.0").unwrap();
    for (idx, (want_r, want_i)) in pairs.iter().enumerate() {
        let r = f32::from_ne_bytes(decoded[idx * 8..idx * 8 + 4].try_into().unwrap());
        let i = f32::from_ne_bytes(decoded[idx * 8 + 4..idx * 8 + 8].try_into().unwrap());
        assert_eq!(r, *want_r);
        assert_eq!(i, *want_i);
    }

    // v3 complex128 with big-endian bytes codec + transpose
    let meta_v3 = ArrayMeta::from_v3(
        br#"{"zarr_format":3,"node_type":"array","shape":[2,2],"data_type":"complex128","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2,2]}},"fill_value":[0.0,0.0],"codecs":[{"name":"bytes","configuration":{"endian":"big"}}]}"#,
    )
    .unwrap();
    let dpairs: [(f64, f64); 4] = [(1.5, -2.5), (3.25, -4.75), (5.5, 6.5), (-7.25, 8.125)];
    let mut raw_v3 = Vec::with_capacity(64);
    for (r, i) in dpairs {
        raw_v3.extend_from_slice(&r.to_be_bytes());
        raw_v3.extend_from_slice(&i.to_be_bytes());
    }
    let dec_v3 = decode_chunk_bytes(&meta_v3, &raw_v3, "c/0/0").unwrap();
    for (idx, (want_r, want_i)) in dpairs.iter().enumerate() {
        let r = f64::from_ne_bytes(dec_v3[idx * 16..idx * 16 + 8].try_into().unwrap());
        let i = f64::from_ne_bytes(dec_v3[idx * 16 + 8..idx * 16 + 16].try_into().unwrap());
        assert_eq!(r, *want_r);
        assert_eq!(i, *want_i);
    }
}

fn b64_decode(s: &str) -> Vec<u8> {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD.decode(s).unwrap()
}

#[test]
fn v2_and_v3_metadata_decode_identically() {
    use serde_json::json;

    let check = |v2: Value, dtype: &str, codecs: Value, raw: &[u8], expected: &[u8]| {
        let v3 = json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": v2["shape"],
            "data_type": dtype,
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": v2["chunks"]}},
            "fill_value": v2.get("fill_value").cloned().unwrap_or(Value::Null),
            "codecs": codecs,
        });
        let v2_meta = ArrayMeta::from_v2_value(&v2, None).unwrap();
        let v3_meta = ArrayMeta::from_v3_value(&v3).unwrap();
        assert_eq!(
            decode_chunk_bytes(&v2_meta, raw, "0.0").unwrap(),
            expected,
            "{v2}"
        );
        assert_eq!(
            decode_chunk_bytes(&v3_meta, raw, "c/0/0").unwrap(),
            expected,
            "{v3}"
        );
    };

    let samples = [1i16, -2, 258, 1024, -12345, 3210];
    let big: Vec<u8> = samples.into_iter().flat_map(i16::to_be_bytes).collect();
    let native: Vec<u8> = samples.into_iter().flat_map(i16::to_ne_bytes).collect();
    check(
        json!({
            "shape": [2, 3], "chunks": [2, 3], "dtype": ">i2",
            "compressor": {"id": "zstd", "level": 3},
        }),
        "int16",
        json!([
            {"name": "bytes", "configuration": {"endian": "big"}},
            {"name": "zstd", "configuration": {"level": 3}},
        ]),
        &compress_zstd(&big),
        &native,
    );

    let samples: [f32; 12] = std::array::from_fn(|i| i as f32 * 0.5 - 2.5);
    let f_order: Vec<u8> = (0..4)
        .flat_map(|col| (0..3).map(move |row| row * 4 + col))
        .flat_map(|i| samples[i].to_le_bytes())
        .collect();
    let native: Vec<u8> = samples.into_iter().flat_map(f32::to_ne_bytes).collect();
    check(
        json!({
            "shape": [3, 4], "chunks": [3, 4], "dtype": "<f4", "order": "F",
            "compressor": {"id": "zlib", "level": 6},
        }),
        "float32",
        json!([
            {"name": "transpose", "configuration": {"order": [1, 0]}},
            {"name": "bytes", "configuration": {"endian": "little"}},
            {"name": "zlib", "configuration": {"level": 6}},
        ]),
        &cogzilla_codec::compress_zlib(&f_order).unwrap(),
        &native,
    );

    let little: Vec<u8> = samples.into_iter().flat_map(f32::to_le_bytes).collect();
    let mut kerchunk = cogzilla_codec::compress_zlib(&shuffle_bytes(&little, 4)).unwrap();
    kerchunk.extend_from_slice(&hdf5_fletcher32(&kerchunk).to_le_bytes());
    check(
        json!({
            "shape": [3, 4], "chunks": [3, 4], "dtype": "<f4",
            "filters": [{"id": "shuffle", "elementsize": 4}, {"id": "zlib"}, {"id": "fletcher32"}],
            "compressor": null,
        }),
        "float32",
        json!([
            {"name": "bytes", "configuration": {"endian": "little"}},
            {"name": "shuffle", "configuration": {"elementsize": 4}},
            {"name": "zlib"},
            {"name": "fletcher32"},
        ]),
        &kerchunk,
        &native,
    );

    let scaled: Vec<u8> = [-7i16, 0, 1, 8, 13, 127]
        .into_iter()
        .flat_map(i16::to_le_bytes)
        .collect();
    let native: Vec<u8> = [98.25f64, 100.0, 100.25, 102.0, 103.25, 131.75]
        .into_iter()
        .flat_map(f64::to_ne_bytes)
        .collect();
    check(
        json!({
            "shape": [2, 3], "chunks": [2, 3], "dtype": "<f8",
            "filters": [
                {"id": "fixedscaleoffset", "dtype": "<f8", "astype": "<i2", "scale": 4.0, "offset": 100.0},
                {"id": "shuffle", "elementsize": 2},
            ],
            "compressor": {"id": "zstd", "level": 3},
        }),
        "float64",
        json!([
            {"name": "fixedscaleoffset", "configuration": {"dtype": "<f8", "astype": "<i2", "scale": 4.0, "offset": 100.0}},
            {"name": "bytes", "configuration": {"endian": "little"}},
            {"name": "shuffle", "configuration": {"elementsize": 2}},
            {"name": "zstd", "configuration": {"level": 3}},
        ]),
        &compress_zstd(&shuffle_bytes(&scaled, 2)),
        &native,
    );

    // numcodecs 0.15.1 Blosc(lz4, bitshuffle) on eight rows of [0, ..., 7] as <f4.
    let blosc = b64_decode(
        "AgE0BAABAAAAAQAAOwAAABQAAAAjAAAAHwABAJQToAEAE8gBABPyAQAfAgEAHBP8AQCAAAAAAAAAAAA=",
    );
    let native: Vec<u8> = (0..64)
        .flat_map(|i| ((i % 8) as f32).to_ne_bytes())
        .collect();
    check(
        json!({
            "shape": [8, 8], "chunks": [8, 8], "dtype": "<f4",
            "compressor": {"id": "blosc", "cname": "lz4", "clevel": 5, "shuffle": 2, "blocksize": 0},
        }),
        "float32",
        json!([
            {"name": "bytes", "configuration": {"endian": "little"}},
            {"name": "blosc", "configuration": {"cname": "lz4", "clevel": 5, "shuffle": "bitshuffle", "typesize": 4, "blocksize": 0}},
        ]),
        &blosc,
        &native,
    );
}

#[test]
fn python_parity_fixedscaleoffset_v2_shuffle_zstd_and_v3_be_blosc() {
    // 1. V2 FixedScaleOffset(f8->i2) + Shuffle(2) + Zstd
    let v2_zarray = br#"{"shape":[2,3],"chunks":[2,3],"dtype":"<f8","fill_value":0.0,"order":"C","filters":[{"id":"fixedscaleoffset","scale":100.0,"offset":250.0,"dtype":"<f8","astype":"<i2"},{"id":"shuffle","elementsize":2}],"dimension_separator":".","compressor":{"id":"zstd","level":3},"zarr_format":2}"#;
    let v2_meta = ArrayMeta::from_v2(v2_zarray, None).unwrap();
    let v2_raw = b64_decode("KLUv/SAMYQAADIahCwCbAAD/CQD/");
    let v2_dec = decode_chunk_bytes(&v2_meta, &v2_raw, "0.0").unwrap();
    let v2_vals: Vec<f64> = v2_dec
        .chunks_exact(8)
        .map(|c| f64::from_ne_bytes(c.try_into().unwrap()))
        .collect();
    let expected = [250.12_f64, 251.34, 249.05, 273.15, 250.0, 248.99];
    assert_eq!(v2_vals, expected);

    // 2. V3 numcodecs.fixedscaleoffset(f8->i2) + bytes(big) + blosc(zstd+shuffle)
    let v3_json = br#"{"node_type":"array","shape":[2,3],"data_type":"float64","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2,3]}},"chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},"fill_value":0.0,"codecs":[{"name":"numcodecs.fixedscaleoffset","configuration":{"offset":250.0,"scale":100.0,"dtype":"float64","astype":"int16"}},{"name":"bytes","configuration":{"endian":"big"}},{"name":"blosc","configuration":{"typesize":2,"cname":"zstd","clevel":3,"shuffle":"shuffle","blocksize":0}}],"zarr_format":3}"#;
    let v3_meta = ArrayMeta::from_v3(v3_json).unwrap();
    let v3_raw = b64_decode("AgGTAgwAAAAMAAAAHAAAAAAMAIb/oQkLAAD/mw==");
    let v3_dec = decode_chunk_bytes(&v3_meta, &v3_raw, "c/0/0").unwrap();
    let v3_vals: Vec<f64> = v3_dec
        .chunks_exact(8)
        .map(|c| f64::from_ne_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(v3_vals, expected);
}

#[test]
fn python_parity_fixedscaleoffset_nan_propagation_and_errors() {
    let zarray = br#"{"shape":[2,2],"chunks":[2,2],"dtype":"<f8","fill_value":0.0,"order":"C","filters":[{"id":"fixedscaleoffset","scale":2.0,"offset":1.5,"dtype":"<f8","astype":"<f4"}],"dimension_separator":".","compressor":{"id":"zstd","level":3},"zarr_format":2}"#;
    let meta = ArrayMeta::from_v2(zarray, None).unwrap();
    let raw = b64_decode("KLUv/SAQgQAAAACQQQAAwH8AACDBAABAwA==");
    let dec = decode_chunk_bytes(&meta, &raw, "0.0").unwrap();
    let bits: Vec<u64> = dec
        .chunks_exact(8)
        .map(|c| u64::from_ne_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(
        bits,
        [
            4622100592565682176,
            9221120237041090560,
            13838435755002691584,
            0
        ]
    );

    // scale == 0.0 -> ZarrError::Codec
    let zero_scale = make_meta(
        vec![2, 2],
        SampleType::Float64,
        Endianness::Little,
        vec![
            CodecSpec {
                name: "fixedscaleoffset".into(),
                configuration: serde_json::json!({"scale": 0.0, "offset": 0.0, "dtype": "<f8", "astype": "<i2"}),
            },
            little_endian_bytes(),
        ],
    );
    let err = decode_chunk_bytes(&zero_scale, &[0u8; 8], "c/0/0").unwrap_err();
    assert!(
        matches!(err, ZarrError::Codec { ref codec, .. } if codec == "fixedscaleoffset"),
        "{err}"
    );
}

#[test]
fn python_parity_v2_order_f_delta_crossing_i32_max_and_omitted_astype() {
    let zarray = br#"{"shape":[3,4],"chunks":[3,4],"dtype":"<i8","fill_value":0,"order":"F","filters":[{"id":"delta","dtype":"<i8","astype":"<i4"}],"dimension_separator":".","compressor":{"id":"zstd","level":3},"zarr_format":2}"#;
    let meta = ArrayMeta::from_v2(zarray, None).unwrap();
    let raw = b64_decode("KLUv/SAwpQAAYACUNXcADicHgKd78wIAL0hmHRc=");
    let dec = decode_chunk_bytes(&meta, &raw, "0.0").unwrap();
    let vals: Vec<i64> = dec
        .chunks_exact(8)
        .map(|c| i64::from_ne_bytes(c.try_into().unwrap()))
        .collect();
    let expected: Vec<i64> = (0..12).map(|i| 2_000_000_000 + i * 30_000_000).collect();
    assert_eq!(vals, expected);

    // Delta with astype: null (defaults to dtype) and u4 <- i2 wrapping negative deltas
    let meta_null = make_meta(
        vec![4],
        SampleType::Int32,
        Endianness::Little,
        vec![
            CodecSpec {
                name: "numcodecs.delta".into(),
                configuration: serde_json::json!({"dtype": "int32", "astype": null}),
            },
            little_endian_bytes(),
        ],
    );
    let enc_null: Vec<u8> = [10i32, -3, 5, 2]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let dec_null: Vec<i32> = decode_chunk_bytes(&meta_null, &enc_null, "c/0")
        .unwrap()
        .chunks_exact(4)
        .map(|c| i32::from_ne_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(dec_null, [10, 7, 12, 14]);

    let meta_u4_i2 = make_meta(
        vec![4],
        SampleType::Uint32,
        Endianness::Little,
        vec![
            CodecSpec {
                name: "delta".into(),
                configuration: serde_json::json!({"dtype": "<u4", "astype": "<i2"}),
            },
            little_endian_bytes(),
        ],
    );
    let enc_u4_i2: Vec<u8> = [100i16, -5, 20, -10]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let dec_u4_i2: Vec<u32> = decode_chunk_bytes(&meta_u4_i2, &enc_u4_i2, "c/0")
        .unwrap()
        .chunks_exact(4)
        .map(|c| u32::from_ne_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(dec_u4_i2, [100, 95, 115, 105]);
}

#[test]
fn python_parity_bitround_quantize_and_astype_v2_and_v3() {
    // V3 numcodecs.bitround + numcodecs.astype + bytes + zstd
    let v3_json = br#"{"node_type":"array","shape":[2,2],"data_type":"float64","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2,2]}},"chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},"fill_value":0.0,"codecs":[{"name":"numcodecs.bitround","configuration":{"keepbits":10}},{"name":"numcodecs.astype","configuration":{"encode_dtype":"<f4","decode_dtype":"<f8"}},{"name":"bytes","configuration":{"endian":"little"}},{"name":"zstd","configuration":{"level":3,"checksum":false}}],"zarr_format":3}"#;
    let v3_meta = ArrayMeta::from_v3(v3_json).unwrap();
    let v3_raw = b64_decode("KLUv/SAQgQAAAACePwBgGsYAgAE5AAAqQg==");
    let v3_bits: Vec<u64> = decode_chunk_bytes(&v3_meta, &v3_raw, "c/0/0")
        .unwrap()
        .chunks_exact(8)
        .map(|c| u64::from_ne_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(
        v3_bits,
        [
            4608237949962682368,
            13890029238624452608,
            4548688400202334208,
            4631178160564600832
        ]
    );

    // V2 quantize + bitround + zstd
    let v2_zarray = br#"{"shape":[2,3],"chunks":[2,3],"dtype":"<f8","fill_value":0.0,"order":"C","filters":[{"id":"quantize","digits":3,"dtype":"<f8","astype":"<f8"},{"id":"bitround","keepbits":12}],"dimension_separator":".","compressor":{"id":"zstd","level":3},"zarr_format":2}"#;
    let v2_meta = ArrayMeta::from_v2(v2_zarray, None).unwrap();
    let v2_raw = b64_decode("KLUv/SAw5QAAeAAAoMk/AKDZMOOY6QDwPwUAYGAw8MpgEIgBsA==");
    let v2_bits: Vec<u64> = decode_chunk_bytes(&v2_meta, &v2_raw, "0.0")
        .unwrap()
        .chunks_exact(8)
        .map(|c| u64::from_ne_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(
        v2_bits,
        [
            0,
            4596380816568745984,
            4600884416196116480,
            4603576020660912128,
            4605379219730464768,
            4607182418800017408
        ]
    );

    // Invalid bitround keepbits > 23 for float32 -> Codec error
    let bad_br = make_meta(
        vec![2, 2],
        SampleType::Float32,
        Endianness::Little,
        vec![
            CodecSpec {
                name: "bitround".into(),
                configuration: serde_json::json!({"keepbits": 24}),
            },
            little_endian_bytes(),
        ],
    );
    let err = decode_chunk_bytes(&bad_br, &[0u8; 16], "c/0/0").unwrap_err();
    assert!(
        matches!(err, ZarrError::Codec { ref codec, .. } if codec == "bitround"),
        "{err}"
    );

    // Invalid quantize on integer dtype -> Codec error
    let bad_q = make_meta(
        vec![2, 2],
        SampleType::Int16,
        Endianness::Little,
        vec![
            CodecSpec {
                name: "quantize".into(),
                configuration: serde_json::json!({"digits": 2}),
            },
            little_endian_bytes(),
        ],
    );
    let err_q = decode_chunk_bytes(&bad_q, &[0u8; 8], "c/0/0").unwrap_err();
    assert!(
        matches!(err_q, ZarrError::Codec { ref codec, .. } if codec == "quantize"),
        "{err_q}"
    );
}

#[test]
fn transpose_combined_with_fixedscaleoffset_tracks_wire_vs_logical_elem_size() {
    // Non-square [2, 3] chunk: logical f64 -> fixedscaleoffset(i16) -> transpose([1, 0]) -> bytes(little)
    let samples = [10.0_f64, 11.0, 12.0, 13.0, 14.0, 15.0];
    // Encoded i16 values (scale=10, offset=0): [100, 110, 120, 130, 140, 150]
    // Transposed [3, 2] stored order: [(0,0)=100, (1,0)=130, (0,1)=110, (1,1)=140, (0,2)=120, (1,2)=150]
    let wire: Vec<u8> = [100i16, 130, 110, 140, 120, 150]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let meta = make_meta(
        vec![2, 3],
        SampleType::Float64,
        Endianness::Little,
        vec![
            CodecSpec {
                name: "numcodecs.fixedscaleoffset".into(),
                configuration: serde_json::json!({"scale": 10.0, "offset": 0.0, "dtype": "float64", "astype": "int16"}),
            },
            CodecSpec {
                name: "transpose".into(),
                configuration: serde_json::json!({"order": [1, 0]}),
            },
            CodecSpec {
                name: "bytes".into(),
                configuration: serde_json::json!({"endian": "little"}),
            },
        ],
    );
    let dec = decode_chunk_bytes(&meta, &wire, "c/0/0").unwrap();
    let got: Vec<f64> = dec
        .chunks_exact(8)
        .map(|c| f64::from_ne_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(got, samples);

    // Chained rectangular transposes: [2, 3] -> [1, 0] -> [3, 2] -> [1, 0] -> [2, 3] (identity).
    let t_codec = CodecSpec {
        name: "transpose".into(),
        configuration: serde_json::json!({"order": [1, 0]}),
    };
    let chained_meta = make_meta(
        vec![2, 3],
        SampleType::Uint8,
        Endianness::Little,
        vec![t_codec.clone(), t_codec, little_endian_bytes()],
    );
    let raw = [0u8, 1, 2, 3, 4, 5];
    assert_eq!(
        decode_chunk_bytes(&chained_meta, &raw, "c/0/0").unwrap(),
        raw
    );
}

#[test]
fn hostile_u8_to_f64_expansion_exceeding_128mib_fails_before_allocation() {
    // 32 MiB of u8 wire (33_554_432 elements) expands 8x to 256 MiB of f64 (> 128 MiB cap).
    let meta = make_meta(
        vec![4096, 8192],
        SampleType::Float64,
        Endianness::Little,
        vec![
            CodecSpec {
                name: "fixedscaleoffset".into(),
                configuration: serde_json::json!({"scale": 1.0, "offset": 0.0, "dtype": "<f8", "astype": "|u1"}),
            },
            little_endian_bytes(),
        ],
    );
    let err = decode_chunk_bytes(&meta, &[], "c/0/0").unwrap_err();
    assert!(matches!(err, ZarrError::ChunkTooLarge { .. }), "{err}");
}

#[cfg(feature = "pcodec")]
#[test]
fn python_parity_pcodec_all_dtypes_multichunk_v2_v3_and_fso() {
    // V2 pcodec across f32, f64, f16, i16, i32, u16, u32 (including >f4 no double-swap)
    let f32_raw = b64_decode("cGNvIQMAAgEEAQUDAAAAEAD4///+AQEBAMB/AAAAAAEAkIABACBAAA==");
    let f32_meta = ArrayMeta::from_v2(
        br#"{"zarr_format":2,"shape":[2,2],"chunks":[2,2],"dtype":"<f4","compressor":{"id":"pcodec","level":4}}"#,
        None,
    )
    .unwrap();
    let f32_got: Vec<f32> = decode_chunk_bytes(&f32_meta, &f32_raw, "0.0")
        .unwrap()
        .chunks_exact(4)
        .map(|c| f32::from_ne_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(f32_got, [1.25_f32, -2.5, 3.75, 0.0]);

    // Same payload on a V2 >f4 array: pcodec outputs native endianness, must NOT double-swap!
    let f32_be_meta = ArrayMeta::from_v2(
        br#"{"zarr_format":2,"shape":[2,2],"chunks":[2,2],"dtype":">f4","compressor":{"id":"pcodec"}}"#,
        None,
    )
    .unwrap();
    let f32_be_got: Vec<f32> = decode_chunk_bytes(&f32_be_meta, &f32_raw, "0.0")
        .unwrap()
        .chunks_exact(4)
        .map(|c| f32::from_ne_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(f32_be_got, [1.25_f32, -2.5, 3.75, 0.0]);

    let f64_raw =
        b64_decode("cGNvIQMAAgEEAQYDAAAAQgDg///////d8gcAAAAAAABCFjAAAAAAAABmOWAAAAAAAAAAecAAYwAA");
    let f64_meta = ArrayMeta::from_v2(
        br#"{"zarr_format":2,"shape":[2,2],"chunks":[2,2],"dtype":"<f8","compressor":{"id":"pcodec","level":4}}"#,
        None,
    )
    .unwrap();
    let f64_got: Vec<f64> = decode_chunk_bytes(&f64_meta, &f64_raw, "0.0")
        .unwrap()
        .chunks_exact(8)
        .map(|c| f64::from_ne_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(f64_got, [100.125_f64, -200.5, 300.75, 400.0]);

    let f16_raw = b64_decode("cGNvIQMAAgEEAQkDAAAAEAD4+4GBfgAAwZGBQAA=");
    let f16_meta = ArrayMeta::from_v2(
        br#"{"zarr_format":2,"shape":[2,2],"chunks":[2,2],"dtype":"<f2","compressor":{"id":"pcodec","level":4}}"#,
        None,
    )
    .unwrap();
    let f16_bits: Vec<u16> = decode_chunk_bytes(&f16_meta, &f16_raw, "0.0")
        .unwrap()
        .chunks_exact(2)
        .map(|c| u16::from_ne_bytes(c.try_into().unwrap()))
        .collect();
    // 1.5=0x3E00, -2.25=0xC080, 42.0=0x5140, 0.0=0x0000
    assert_eq!(f16_bits, [0x3E00, 0xC080, 0x5140, 0x0000]);

    let i16_raw = b64_decode("cGNvIQMAAgEEAQgDAAAAEAAAg2uWj/YxQwAAAA==");
    let i16_meta = ArrayMeta::from_v2(
        br#"{"zarr_format":2,"shape":[2,2],"chunks":[2,2],"dtype":"<i2","compressor":{"id":"pcodec","level":4}}"#,
        None,
    )
    .unwrap();
    let i16_got: Vec<i16> = decode_chunk_bytes(&i16_meta, &i16_raw, "0.0")
        .unwrap()
        .chunks_exact(2)
        .map(|c| i16::from_ne_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(i16_got, [-10i16, 20, 300, -4000]);

    let i32_raw = b64_decode("cGNvIQMAAgEEAQMDAAAAEAAAuBf+uwBggjsgCyDwsxoAAAAA");
    let i32_meta = ArrayMeta::from_v2(
        br#"{"zarr_format":2,"shape":[2,2],"chunks":[2,2],"dtype":"<i4","compressor":{"id":"pcodec","level":4}}"#,
        None,
    )
    .unwrap();
    let i32_got: Vec<i32> = decode_chunk_bytes(&i32_meta, &i32_raw, "0.0")
        .unwrap()
        .chunks_exact(4)
        .map(|c| i32::from_ne_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(i32_got, [-100_000i32, 200_000, 3_000_000, -4_000_000]);

    let u16_raw = b64_decode("cGNvIQMAAgEEAQcDAAAAEAAAAIAAAGQAiBPc/wA=");
    let u16_meta = ArrayMeta::from_v2(
        br#"{"zarr_format":2,"shape":[2,2],"chunks":[2,2],"dtype":"<u2","compressor":{"id":"pcodec","level":4}}"#,
        None,
    )
    .unwrap();
    let u16_got: Vec<u16> = decode_chunk_bytes(&u16_meta, &u16_raw, "0.0")
        .unwrap()
        .chunks_exact(2)
        .map(|c| u16::from_ne_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(u16_got, [0u16, 100, 5000, 65500]);

    let u32_raw = b64_decode("cGNvIQMAAgEEAQEDAAAAIgAQAAAA4AIAZc0dAGoAAABADQNAS0wA");
    let u32_meta = ArrayMeta::from_v2(
        br#"{"zarr_format":2,"shape":[2,2],"chunks":[2,2],"dtype":"<u4","compressor":{"id":"pcodec","level":4}}"#,
        None,
    )
    .unwrap();
    let u32_got: Vec<u32> = decode_chunk_bytes(&u32_meta, &u32_raw, "0.0")
        .unwrap()
        .chunks_exact(4)
        .map(|c| u32::from_ne_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(u32_got, [0u32, 100_000, 5_000_000, 4_000_000_000]);

    // Multi-pco-chunk stream (10 elements across multiple pco chunks, V3 bare pcodec without bytes)
    let mc_raw = b64_decode(
        "cGNvIQMAgwIEAQUDAAAAEAD4///9AQEAAAAAAACAAAEAQEABAACABQIAAAAQAAAAAALGAAAAAAAAUAAAgAUCAAAAEAAAAIAHtgAAAAAAAAgAgAMA",
    );
    let mc_meta = make_meta(
        vec![10],
        SampleType::Float32,
        Endianness::Little,
        vec![CodecSpec {
            name: "pcodec".into(),
            configuration: Value::Null,
        }],
    );
    let mc_got: Vec<f32> = decode_chunk_bytes(&mc_meta, &mc_raw, "c/0")
        .unwrap()
        .chunks_exact(4)
        .map(|c| f32::from_ne_bytes(c.try_into().unwrap()))
        .collect();
    let mc_exp: Vec<f32> = (0..10).map(|i| i as f32 * 1.5 - 3.0).collect();
    assert_eq!(mc_got, mc_exp);

    // V3 numcodecs.fixedscaleoffset + numcodecs.pcodec + zstd (no bytes codec)
    let v3_fso_pco_json = br#"{"node_type":"array","shape":[2,3],"data_type":"float64","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2,3]}},"chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},"fill_value":0.0,"codecs":[{"name":"numcodecs.fixedscaleoffset","configuration":{"offset":20.0,"scale":10.0,"dtype":"float64","astype":"int16"}},{"name":"numcodecs.pcodec","configuration":{"level":4}},{"name":"zstd","configuration":{"level":0,"checksum":false}}],"zarr_format":3}"#;
    let v3_fso_pco_meta = ArrayMeta::from_v3(v3_fso_pco_json).unwrap();
    let v3_fso_pco_raw = b64_decode("KLUv/SAb2QAAcGNvIQMAggEEAQgFAAAAEACA/zuRj0MIAQAA");
    let v3_fso_pco_got: Vec<f64> = decode_chunk_bytes(&v3_fso_pco_meta, &v3_fso_pco_raw, "c/0/0")
        .unwrap()
        .chunks_exact(8)
        .map(|c| f64::from_ne_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(v3_fso_pco_got, [20.1_f64, 21.5, 19.8, 25.0, 20.0, 18.4]);

    // Also cover i64 & u64 via pco::standalone::simple_compress
    let i64_vals = [-9_000_000_000_000_i64, 0, 42, 9_000_000_000_000];
    let i64_comp = pco::standalone::simple_compress(&i64_vals, &Default::default()).unwrap();
    let i64_meta = make_meta(
        vec![4],
        SampleType::Int64,
        Endianness::Little,
        vec![CodecSpec {
            name: "numcodecs.pcodec".into(),
            configuration: Value::Null,
        }],
    );
    let i64_got: Vec<i64> = decode_chunk_bytes(&i64_meta, &i64_comp, "c/0")
        .unwrap()
        .chunks_exact(8)
        .map(|c| i64::from_ne_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(i64_got, i64_vals);

    let u64_vals = [0u64, 1, 1 << 40, u64::MAX - 7];
    let u64_comp = pco::standalone::simple_compress(&u64_vals, &Default::default()).unwrap();
    let u64_meta = make_meta(
        vec![4],
        SampleType::Uint64,
        Endianness::Little,
        vec![CodecSpec {
            name: "pcodec".into(),
            configuration: Value::Null,
        }],
    );
    let u64_got: Vec<u64> = decode_chunk_bytes(&u64_meta, &u64_comp, "c/0")
        .unwrap()
        .chunks_exact(8)
        .map(|c| u64::from_ne_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(u64_got, u64_vals);
}

#[cfg(feature = "pcodec")]
#[test]
fn hostile_pcodec_oversized_counts_truncated_and_dtype_mismatch_fail_safely() {
    // 1. Stream with huge n_hint (1_000_000_000) in header but actual 4 elements succeeds when
    // expected_elems=4 (proving n_hint never causes huge allocation), and fails when expected=2.
    let mut big_hint_pco = Vec::new();
    let fc = pco::standalone::FileCompressor::default().with_n_hint(1_000_000_000);
    fc.write_header(&mut big_hint_pco).unwrap();
    let mut cc = fc
        .chunk_compressor(&[1.0_f32, 2.0, 3.0, 4.0], &Default::default())
        .unwrap();
    cc.write(&mut big_hint_pco).unwrap();
    fc.write_footer(&mut big_hint_pco).unwrap();

    let meta_4 = make_meta(
        vec![2, 2],
        SampleType::Float32,
        Endianness::Little,
        vec![CodecSpec {
            name: "pcodec".into(),
            configuration: Value::Null,
        }],
    );
    let ok_4: Vec<f32> = decode_chunk_bytes(&meta_4, &big_hint_pco, "c/0/0")
        .unwrap()
        .chunks_exact(4)
        .map(|c| f32::from_ne_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(ok_4, [1.0, 2.0, 3.0, 4.0]);

    // Oversized chunk element count (4 > expected 2) fails before allocation
    let meta_2 = make_meta(
        vec![1, 2],
        SampleType::Float32,
        Endianness::Little,
        vec![CodecSpec {
            name: "pcodec".into(),
            configuration: Value::Null,
        }],
    );
    let err_over = decode_chunk_bytes(&meta_2, &big_hint_pco, "c/0/0").unwrap_err();
    assert!(
        matches!(err_over, ZarrError::Codec { ref codec, .. } if codec == "pcodec"),
        "{err_over}"
    );

    // Dtype mismatch (f32 stream decoded as i32)
    let meta_i32 = make_meta(
        vec![2, 2],
        SampleType::Int32,
        Endianness::Little,
        vec![CodecSpec {
            name: "pcodec".into(),
            configuration: Value::Null,
        }],
    );
    let err_dt = decode_chunk_bytes(&meta_i32, &big_hint_pco, "c/0/0").unwrap_err();
    assert!(
        matches!(err_dt, ZarrError::Codec { ref codec, .. } if codec == "pcodec"),
        "{err_dt}"
    );

    // Truncated header
    let err_trunc = decode_chunk_bytes(&meta_4, b"pco!", "c/0/0").unwrap_err();
    assert!(
        matches!(err_trunc, ZarrError::Codec { ref codec, .. } if codec == "pcodec"),
        "{err_trunc}"
    );

    // Unsupported dtype (uint8)
    let meta_u8 = make_meta(
        vec![4],
        SampleType::Uint8,
        Endianness::Little,
        vec![CodecSpec {
            name: "pcodec".into(),
            configuration: Value::Null,
        }],
    );
    let err_u8 = decode_chunk_bytes(&meta_u8, &[], "c/0").unwrap_err();
    assert!(
        matches!(err_u8, ZarrError::Codec { ref codec, .. } if codec == "pcodec"),
        "{err_u8}"
    );
}

#[test]
fn blosc_prefix_extract_zero_blocksize_header_falls_back_instead_of_dividing_by_zero() {
    // Crafted 16-byte Blosc header: nbytes = 0, blocksize = 0, cbytes = 16.
    let mut header = [0u8; 16];
    header[0] = 2; // version
    header[1] = 1; // versionlz
    header[3] = 1; // typesize
    header[12..16].copy_from_slice(&16u32.to_le_bytes());
    let plan = PlaneSlicePlan {
        outer_checksums: Vec::new(),
        compressor: Some(Compressor::Blosc),
        wire_total_bytes: 64,
        swap_from: None,
        dtype: SampleType::Uint8,
        elem_size: 1,
        ch: 4,
        cw: 4,
        base_bytes: 16,
        y_stride_bytes: 4,
        x_stride_bytes: 1,
    };
    let got = plan.try_extract_plane_from_prefix(&header, 16, "c/0/0/0");
    assert!(matches!(got, Ok(None)), "expected Ok(None), got {got:?}");
}

#[test]
fn blosc_bridge_preserves_variant_and_kind() {
    use crate::ZarrErrorKind as K;
    use blosc_decode::{Compressor, Error as E, HeaderError, Unsupported, lz4};

    let err = blosc_err(
        "c",
        E::DecodedLimitExceeded {
            declared: 101,
            limit: 99,
        },
    );
    assert_eq!(err.kind(), K::LimitExceeded);
    assert!(
        matches!(err, ZarrError::ChunkTooLarge { chunk_key, bytes: 101, cap: 99 } if chunk_key == "c")
    );
    let err = blosc_err(
        "c",
        E::WorkingLimitExceeded {
            required: 200,
            limit: 150,
        },
    );
    assert_eq!(err.kind(), K::LimitExceeded);
    assert!(matches!(
        err,
        ZarrError::CapExceeded {
            computed: 200,
            cap: 150,
            ..
        }
    ));

    for feature in [
        Unsupported::FormatVersion(9),
        Unsupported::CodecVersion(9),
        Unsupported::Snappy,
        Unsupported::DeltaFilter,
        Unsupported::CodecDisabled(Compressor::Zstd),
        Unsupported::UnknownCompressor(7),
    ] {
        let source = E::Unsupported(feature);
        let err = blosc_err("c", source);
        assert_eq!(err.kind(), K::Unsupported);
        assert!(
            matches!(err, ZarrError::UnsupportedCodec { codec, chunk_key, .. }
            if chunk_key == "c" && codec.contains(&source.to_string()))
        );
    }
    // Caller buffer mismatches and malformed blocks are distinct from configured limits.
    for source in [
        E::InvalidHeader(HeaderError::ZeroTypesize),
        E::Corrupt {
            block: None,
            reason: "bad table",
        },
        E::Codec {
            compressor: Compressor::Lz4,
            block: 1,
            reason: "bad stream",
        },
        E::OutOfPrefix {
            block: 1,
            available: 2,
        },
        E::BlockOutOfRange {
            index: 1,
            nblocks: 1,
        },
        E::OutputTooSmall { needed: 3, got: 2 },
        E::ScratchTooSmall { needed: 3, got: 2 },
        E::Lz4(lz4::Error::Malformed),
        E::Lz4(lz4::Error::OutputTooSmall),
        E::InvalidArgument("bad argument"),
    ] {
        let err = blosc_err("c", source);
        assert_eq!(err.kind(), K::Corrupt);
        assert!(matches!(err, ZarrError::Codec { codec, chunk_key, detail }
            if codec == "blosc" && chunk_key == "c" && detail == source.to_string()));
    }
}

#[test]
fn raw_lz4_bridge_distinguishes_limit_from_malformed() {
    use crate::ZarrErrorKind as K;
    let err = decompress_lz4_block(&[0x20, 1, 2], &mut Vec::new(), 1, "c").unwrap_err();
    assert_eq!(err.kind(), K::LimitExceeded);
    assert!(
        matches!(err, ZarrError::ChunkTooLarge { chunk_key, bytes: 2, cap: 1 } if chunk_key == "c")
    );
    let err = decompress_lz4_block(&[0x20, 1], &mut Vec::new(), 2, "c").unwrap_err();
    assert_eq!(err.kind(), K::Corrupt);
    assert!(matches!(err, ZarrError::Codec { codec, chunk_key, detail }
        if codec == "lz4" && chunk_key == "c" && detail == blosc_decode::lz4::Error::Malformed.to_string()));
}

fn v3_stage_metadata(dtype: &str, codecs: Value) -> Value {
    serde_json::json!({
        "zarr_format":3, "node_type":"array", "shape":[2,3], "data_type":dtype,
        "chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2,3]}},
        "chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},
        "fill_value":0,"codecs":codecs
    })
}

#[cfg(feature = "brotli")]
#[test]
fn brotli_decodes_v2_and_v3_and_enforces_chunk_size() {
    use serde_json::json;
    let v2 = ArrayMeta::from_v2_value(
        &json!({
            "zarr_format":2, "shape":[2,3], "chunks":[2,3], "dtype":"|u1",
            "compressor":{"id":"brotli","quality":4}
        }),
        None,
    )
    .unwrap();
    let raw = cogzilla_codec::compress_brotli(b"abcdef").unwrap();
    assert_eq!(decode_chunk_bytes(&v2, &raw, "0.0").unwrap(), b"abcdef");
    for name in ["brotli", "numcodecs.brotli"] {
        let v3 = ArrayMeta::from_v3_value(&v3_stage_metadata(
            "uint8",
            json!([
                {"name":"bytes"}, {"name":name,"configuration":{"quality":4}}
            ]),
        ))
        .unwrap();
        assert_eq!(decode_chunk_bytes(&v3, &raw, "c/0/0").unwrap(), b"abcdef");
    }
    for bad in [
        cogzilla_codec::compress_brotli(b"abcdefg").unwrap(),
        cogzilla_codec::compress_brotli(b"abc").unwrap(),
        vec![0xff],
    ] {
        assert!(matches!(
            decode_chunk_bytes(&v2, &bad, "0.0"),
            Err(ZarrError::Codec {codec, chunk_key, ..}) if codec == "brotli" && chunk_key == "0.0"
        ));
    }
}

#[cfg(not(feature = "brotli"))]
#[test]
fn brotli_is_unsupported_without_the_feature() {
    let v2 = br#"{"shape":[1],"chunks":[1],"dtype":"|u1","compressor":{"id":"brotli"}}"#;
    assert!(matches!(
        ArrayMeta::from_v2(v2, None),
        Err(ZarrError::UnsupportedCodecId { .. })
    ));
    let v3 = v3_stage_metadata(
        "uint8",
        serde_json::json!([{"name":"bytes"}, {"name":"brotli"}]),
    );
    let meta = ArrayMeta::from_v3_value_listed(&v3).unwrap();
    assert!(matches!(
        decode_chunk_bytes(&meta, &[], "c/0/0"),
        Err(ZarrError::UnsupportedCodec { .. })
    ));
}

#[test]
fn supported_codecs_reflect_optional_features() {
    let listed = |name| SUPPORTED_CODECS.split(", ").any(|codec| codec == name);
    assert_eq!(listed("brotli"), cfg!(feature = "brotli"));
    assert_eq!(listed("pcodec"), cfg!(feature = "pcodec"));
}

fn sharded_codecs(inner: Value) -> Value {
    serde_json::json!([{"name":"sharding_indexed","configuration":{
        "chunk_shape":[2,3], "codecs":inner,
        "index_codecs":[{"name":"bytes","configuration":{"endian":"little"}}]
    }}])
}

#[tokio::test]
async fn bytes_endian_follows_wire_dtype_at_open_2961() {
    use serde_json::json;
    use std::sync::Arc;
    for filter in [
        json!({"name":"fixedscaleoffset","configuration":{"scale":1,"offset":0,"dtype":"float64","astype":"u1"}}),
        json!({"name":"numcodecs.astype","configuration":{"encode_dtype":"|u1","decode_dtype":"float64"}}),
    ] {
        let chain =
            json!([filter,{"name":"transpose","configuration":{"order":[1,0]}},{"name":"bytes"}]);
        for codecs in [chain.clone(), sharded_codecs(chain)] {
            let doc = v3_stage_metadata("float64", codecs);
            let mut store = crate::MemoryStore::new();
            store.insert("zarr.json", serde_json::to_vec(&doc).unwrap());
            let array = crate::ZarrArray::open(&store, "").await.unwrap();
            let zv = zarr_virtual::ArrayMeta::from_v3_value(&doc).unwrap();
            for meta in [
                array.meta(),
                &ArrayMeta::from_v3_value(&doc).unwrap(),
                &ArrayMeta::from_zv_v3(&zv).unwrap(),
            ] {
                let cfg = crate::ShardingConfig::from_meta(meta).unwrap();
                let (shape, codecs) = match &cfg {
                    Some(c) => (&c.inner_chunk_shape, &c.inner_codecs),
                    None => (&meta.chunk_shape, &meta.codecs),
                };
                let plan = StagePlan::resolve(meta, shape, codecs, "c").unwrap();
                assert!(Arc::ptr_eq(&plan, meta.stage_plan.as_ref().unwrap()));
                assert_eq!(plan.stages[0].wire_dtype, SampleType::Uint8);
                assert_eq!(plan.stages[2].itemsize, 1);
                assert_eq!(&*plan.stages[2].shape, &[3, 2]);
                assert_eq!(max_decoded_bytes_per_sample(meta).unwrap(), 8);
                let decoded =
                    decode_chunk_with_shape(meta, shape, codecs, &[1, 4, 2, 5, 3, 6], "c").unwrap();
                assert_eq!(
                    decoded,
                    (1..=6)
                        .flat_map(|n| f64::from(n).to_ne_bytes())
                        .collect::<Vec<_>>()
                );
            }
        }
    }
    let widening =
        json!([{"name":"astype","configuration":{"encode_dtype":"<u2"}},{"name":"bytes"}]);
    assert!(matches!(
        ArrayMeta::from_v3_value(&v3_stage_metadata("uint8", widening.clone())),
        Err(ZarrError::BadField {
            field: "codecs[].configuration.endian",
            ..
        })
    ));
    let meta =
        ArrayMeta::from_v3_value(&v3_stage_metadata("uint8", sharded_codecs(widening))).unwrap();
    assert!(matches!(
        crate::ShardingConfig::from_meta(&meta),
        Err(ZarrError::BadField {
            field: "sharding_indexed.codecs[].configuration.endian",
            ..
        })
    ));
}

#[test]
fn changed_codec_metadata_invalidates_plan_and_oversize_axis_is_rejected() {
    use serde_json::json;
    let mut meta = ArrayMeta::from_v3_value(&v3_stage_metadata(
        "uint8",
        json!([
            {"name":"transpose","configuration":{"order":[0,1]}},{"name":"bytes"}
        ]),
    ))
    .unwrap();
    assert!(meta.stage_plan.is_some());
    meta.codecs[0].configuration = json!({"order":[4294967296u64,1]});
    assert!(
        matches!(decode_chunk_bytes(&meta, &[1;6],"key"),Err(ZarrError::Codec {codec,chunk_key,..}) if codec=="transpose" && chunk_key=="key")
    );
}

#[test]
fn string_shard_rejects_invalid_explicit_endian() {
    let codecs = sharded_codecs(serde_json::json!([
        {"name":"bytes","configuration":{"endian":false}}
    ]));
    let mut doc = v3_stage_metadata("string", codecs);
    doc["fill_value"] = serde_json::json!("");
    let meta = ArrayMeta::from_v3_value(&doc).unwrap();
    assert!(matches!(
        crate::ShardingConfig::from_meta(&meta),
        Err(ZarrError::BadField {
            field: "sharding_indexed.codecs[].configuration.endian",
            ..
        })
    ));
}

#[test]
fn shard_index_location_must_be_a_string() {
    use serde_json::json;
    for bad in [json!(null), json!(false), json!(1), json!([])] {
        let mut codecs = sharded_codecs(json!([{"name":"bytes"}]));
        codecs[0]["configuration"]["index_location"] = bad;
        let meta = ArrayMeta::from_v3_value(&v3_stage_metadata("uint8", codecs)).unwrap();
        assert!(matches!(
            crate::ShardingConfig::from_meta(&meta),
            Err(ZarrError::BadField {
                field: "sharding_indexed.configuration.index_location",
                ..
            })
        ));
    }
}

#[test]
fn storage_hex_fill_must_match_declared_precision() {
    use serde_json::json;
    let cases = [
        ("float16", "0x3c00"),
        ("float32", "0x3f800000"),
        ("float64", "0x3ff0000000000000"),
    ];
    for (dtype, expected) in cases {
        let mut doc = v3_stage_metadata(
            dtype,
            json!([{"name":"bytes","configuration":{"endian":"little"}}]),
        );
        for (_, value) in cases {
            doc["fill_value"] = json!(value);
            let result = ArrayMeta::from_v3_value(&doc);
            if value == expected {
                assert_eq!(result.unwrap().fill_value, Some(1.0));
            } else {
                assert!(matches!(
                    result,
                    Err(ZarrError::BadField {
                        field: "fill_value",
                        ..
                    })
                ));
            }
        }
    }
}

#[test]
fn invalid_v3_stage_order_is_rejected_for_chunks_and_shards() {
    use serde_json::json;
    let bytes = json!({"name":"bytes","configuration":{"endian":"big"}});
    let transpose = json!({"name":"transpose","configuration":{"order":[1,0]}});
    for chain in [
        json!([bytes, bytes]),
        json!([transpose]),
        json!([]),
        json!([bytes, transpose]),
        json!([{"name":"crc32c"},bytes]),
    ] {
        for codecs in [chain.clone(), sharded_codecs(chain)] {
            let meta = ArrayMeta::from_v3_value(&v3_stage_metadata("float32", codecs)).unwrap();
            assert!(matches!(
                StagePlan::for_array(&meta, "c/0/0"),
                Err(ZarrError::Codec { .. })
            ));
        }
    }
}

#[test]
fn v2_filter_byte_order_at_array_and_intermediate_boundaries() {
    use serde_json::json;
    // numcodecs views the input bytes as dtype before casting to astype.
    for (array, filter, bytes) in [(">i2", "<i2", [0, 1]), ("<i2", ">i2", [1, 0])] {
        for config in [
            json!({"id":"delta","dtype":filter}),
            json!({"id":"fixedscaleoffset","dtype":filter,"scale":1,"offset":0}),
            json!({"id":"astype","decode_dtype":filter,"encode_dtype":filter}),
        ] {
            let meta = v2_filters(array, &[1, 1], json!([config]));
            assert_eq!(
                decode_chunk_bytes(&meta, &bytes, "0.0").unwrap(),
                1i16.to_ne_bytes(),
                "{array} {config}"
            );
        }
    }
    // Delta views [1, 3] as [256, 768], then stores [256, 512] little-endian.
    let meta = v2_filters(
        "<i2",
        &[2],
        json!([{"id":"delta","dtype":">i2","astype":"<i2"}]),
    );
    assert_eq!(
        decode_chunk_bytes(&meta, &[0, 1, 0, 2], "0").unwrap(),
        [1i16.to_ne_bytes(), 3i16.to_ne_bytes()].concat()
    );
    // The second filter views the first filter's big-endian [1, 2] as [256, 512].
    let chain = v2_filters(
        "<i2",
        &[2],
        json!([{"id":"delta","dtype":"<i2","astype":">i2"},{"id":"delta","dtype":"<i2","astype":">i2"}]),
    );
    assert_eq!(
        decode_chunk_bytes(&chain, &[1, 0, 1, 0], "0").unwrap(),
        [1i16.to_ne_bytes(), 3i16.to_ne_bytes()].concat()
    );
    let quant = v2_filters(
        ">f4",
        &[1],
        json!([{"id":"quantize","digits":2,"dtype":"<f4","astype":">f4"}]),
    );
    assert_eq!(
        decode_chunk_bytes(&quant, &1f32.to_be_bytes(), "0").unwrap(),
        1f32.to_bits().swap_bytes().to_ne_bytes()
    );
    let rounded = v2_filters(
        "<f4",
        &[1],
        json!([{"id":"bitround","keepbits":8},{"id":"delta","dtype":">i4","astype":"<i4"}]),
    );
    assert_eq!(
        decode_chunk_bytes(&rounded, &1f32.to_be_bytes(), "0").unwrap(),
        1f32.to_ne_bytes()
    );

    let native = v2_filters(
        ">i2",
        &[1],
        json!([{"id":"delta","dtype":">i2","astype":"=i2"}]),
    );
    assert_eq!(
        decode_chunk_bytes(&native, &1i16.to_ne_bytes(), "0").unwrap(),
        1i16.to_ne_bytes()
    );
}
