use super::*;

#[test]
fn blosc_memcpy_and_hostile_headers_are_handled() {
    // Valid memcpy'd blosc buffer (4 float32s = 16 bytes)
    let payload: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let mut buf = vec![0u8; 16 + payload.len()];
    buf[0] = 2; // version
    buf[1] = 1; // versionlz
    buf[2] = BLOSC_MEMCPYED;
    buf[3] = 4; // typesize
    buf[4..8].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    buf[8..12].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    let total_len = buf.len() as u32;
    buf[12..16].copy_from_slice(&total_len.to_le_bytes());
    buf[16..].copy_from_slice(&payload);

    let dec = decompress_blosc(&buf, payload.len(), "c/0/0").unwrap();
    assert_eq!(dec, payload);

    // Hostile header claiming 1 GiB nbytes
    let mut hostile = buf.clone();
    hostile[4..8].copy_from_slice(&(1024u32 * 1024 * 1024).to_le_bytes());
    assert!(decompress_blosc(&hostile, payload.len(), "c/0/0").is_err());

    // Truncated header
    assert!(decompress_blosc(&[2, 1, 0, 4], 16, "c/0/0").is_err());
}

#[test]
fn blosc_trailing_partial_block_is_not_split() {
    // Construct a valid Blosc 1.x split-shuffle payload with 2 blocks:
    // block 0: full blocksize=512 (typesize=4, 128 elements -> 4 split streams of 128
    //          uncompressed bytes each; c-blosc does not split a block of fewer elements)
    // block 1: trailing partial bsize=8 < blocksize (NOT split -> 1 stream of 8 bytes)
    let typesize = 4usize;
    let blocksize = 512usize;
    let nbytes = 520usize;
    let expected: Vec<u8> = (0..nbytes).map(|i| (i * 7 % 251) as u8).collect();
    let shuffle = |raw: &[u8]| -> Vec<u8> {
        let count = raw.len() / typesize;
        (0..raw.len())
            .map(|k| raw[(k % count) * typesize + k / count])
            .collect()
    };
    let b0_shuffled = shuffle(&expected[..blocksize]);
    let b1_shuffled = shuffle(&expected[blocksize..]);

    let mut buf = vec![0u8; 16 + 8]; // 16-byte header + 2 * 4-byte bstarts
    let b0_start = buf.len() as i32;
    for stream in b0_shuffled.chunks_exact(128) {
        buf.extend_from_slice(&128i32.to_le_bytes()); // uncompressed stream
        buf.extend_from_slice(stream);
    }
    let b1_start = buf.len() as i32;
    buf.extend_from_slice(&8i32.to_le_bytes()); // single unsplit stream for partial block
    buf.extend_from_slice(&b1_shuffled);

    let cbytes = buf.len() as i32;
    buf[0] = 2; // version
    buf[1] = 1; // versionlz
    buf[2] = BLOSC_DOSHUFFLE | 0x20; // shuffle + split (BLOSC_NON_SPLIT=0) + LZ4
    buf[3] = typesize as u8;
    buf[4..8].copy_from_slice(&(nbytes as i32).to_le_bytes());
    buf[8..12].copy_from_slice(&(blocksize as i32).to_le_bytes());
    buf[12..16].copy_from_slice(&cbytes.to_le_bytes());
    buf[16..20].copy_from_slice(&b0_start.to_le_bytes());
    buf[20..24].copy_from_slice(&b1_start.to_le_bytes());

    let decoded = decompress_blosc(&buf, nbytes, "era5/0.0.0").unwrap();
    assert_eq!(decoded, expected);

    // Verify BloscBlockDecoder bounded max_block_len on multi-block chunk.
    let dec = BloscBlockDecoder::open(&buf, nbytes, "era5/0.0.0").unwrap();
    assert_eq!(dec.nblocks(), 2);
    assert_eq!(dec.max_block_len(), blocksize);
}

#[test]
fn blosc_block_decoder_bounds_oversized_blocksize_header() {
    // Crafted header: nbytes=64, blocksize=1 GiB, valid pre-encoded Zstd RLE frame (pure-Rust).
    let zstd_frame = [0x28, 0xb5, 0x2f, 0xfd, 0x20, 64, 0x03, 0x02, 0, 77];
    let nbytes = 64u32;
    let huge_blocksize = 1u32 << 30;
    let bstart = BLOSC_MIN_HEADER_LEN as u32 + 4;
    let frame_size = zstd_frame.len() as u32;
    let cbytes = bstart + 4 + frame_size;
    let mut zstd = vec![2, 1, BLOSC_NON_SPLIT | (COMP_ZSTD << 5), 1];
    for value in [nbytes, huge_blocksize, cbytes, bstart, frame_size] {
        zstd.extend_from_slice(&value.to_le_bytes());
    }
    zstd.extend_from_slice(&zstd_frame);

    let dec = BloscBlockDecoder::open(&zstd, 64, "c/0").unwrap();
    assert_eq!(dec.nblocks(), 1);
    assert_eq!(dec.max_block_len(), 64, "max_block_len must clamp to nbytes");
    let mut out = vec![0u8; dec.max_block_len()];
    let mut scratch = BloscScratch::default();
    assert_eq!(dec.decode_block_into(0, &mut out, &mut scratch, "c/0").unwrap(), 64);
    assert_eq!(out, [77u8; 64]);
    assert!(dec.decode_block_into(1, &mut out, &mut scratch, "c/0").is_err());
    assert!(dec.decode_block_into(0, &mut out[..16], &mut scratch, "c/0").is_err());

    // Memcpy frame with inconsistent cbytes (smaller than 16 + nbytes) must be rejected
    // rather than reading trailing buffer bytes past cbytes.
    let mut bad_memcpy = vec![2, 1, BLOSC_MEMCPYED, 1];
    for value in [8u32, 8, 20 /* != 16 + 8 */, 0] {
        bad_memcpy.extend_from_slice(&value.to_le_bytes());
    }
    bad_memcpy.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
    assert!(BloscBlockDecoder::open(&bad_memcpy, 8, "c/0").is_err());

    // Blosc 1.x reserved delta flag (0x08) must be rejected consistently.
    let mut delta_frame = zstd.clone();
    delta_frame[2] |= BLOSC_DODELTA;
    assert!(BloscBlockDecoder::open(&delta_frame, 64, "c/0").is_err());
    assert!(decompress_blosc(&delta_frame, 64, "c/0").is_err());
}

#[test]
fn blosc_hostile_streams_error_without_panicking() {
    let lz4 = include_bytes!("../../tests/fixtures/blosc_split/steps_i32.lz4_bitshuffle.blosc");
    let blosclz =
        include_bytes!("../../tests/fixtures/blosc_split/steps_i32.blosclz_shuffle.blosc");
    let steps = include_bytes!("../../tests/fixtures/blosc_split/steps_i32.raw.bin");

    // A single-segment Zstd frame with one RLE block of 64 bytes.
    let zstd_frame = [0x28, 0xb5, 0x2f, 0xfd, 0x20, 64, 0x03, 0x02, 0, 42];
    let nbytes = 64u32;
    let bstart = BLOSC_MIN_HEADER_LEN as u32 + 4;
    let frame_size = zstd_frame.len() as u32;
    let cbytes = bstart + 4 + frame_size;
    let mut zstd = vec![2, 1, BLOSC_NON_SPLIT | (COMP_ZSTD << 5), 1];
    for value in [nbytes, nbytes, cbytes, bstart, frame_size] {
        zstd.extend_from_slice(&value.to_le_bytes());
    }
    zstd.extend_from_slice(&zstd_frame);

    for (name, encoded, raw) in [
        ("lz4", lz4.as_slice(), steps.as_slice()),
        ("blosclz", blosclz.as_slice(), steps.as_slice()),
        ("zstd", zstd.as_slice(), [42u8; 64].as_slice()),
    ] {
        assert_eq!(decompress_blosc(encoded, raw.len(), name).unwrap(), raw);
        for len in (BLOSC_MIN_HEADER_LEN..=encoded.len()).step_by(7) {
            let _ = decompress_blosc(&encoded[..len], raw.len(), name);
        }

        let mut corrupted = encoded.to_vec();
        for offset in (BLOSC_MIN_HEADER_LEN..encoded.len()).step_by(5) {
            corrupted[offset] ^= 0xff;
            let _ = decompress_blosc(&corrupted, raw.len(), name);
            corrupted[offset] ^= 0xff;
        }

        // Header fields: version, flags, typesize, nbytes, blocksize, cbytes.
        for offset in 0..BLOSC_MIN_HEADER_LEN {
            let original = corrupted[offset];
            for value in [0x00, 0x01, 0x02, 0x7f, 0x80, 0xff] {
                corrupted[offset] = value;
                let _ = decompress_blosc(&corrupted, raw.len(), name);
            }
            corrupted[offset] = original;
        }
    }
}

#[test]
#[ignore = "manual benchmark requiring /tmp/blosc_bench/*.blosc fixtures"]
fn bench_blosc_throughput_4mb() {
    let dir = std::path::Path::new("/tmp/blosc_bench");
    for name in ["zstd", "lz4", "blosclz", "zlib"] {
        let enc = std::fs::read(dir.join(format!("{name}.blosc"))).unwrap();
        let expected = 1024 * 1024 * 4;
        for _ in 0..3 {
            let d = decompress_blosc(&enc, expected, name).unwrap();
            assert_eq!(d.len(), expected);
        }
        let iters = 50usize;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            let d = decompress_blosc(&enc, expected, name).unwrap();
            std::hint::black_box(d);
        }
        let dt = t0.elapsed().as_secs_f64();
        let mb_s = (expected * iters) as f64 / 1e6 / dt;
        eprintln!("rust-blosc {name:8}: {mb_s:7.1} MB/s (1-thread)");
    }
}
