use std::{hint::black_box, time::Instant};

// Keep the legacy bitshuffle tail on the original byte-unshuffle routine.
use self::legacy_unshuffle_bytes as unshuffle_bytes;
use super::{
    ZarrError, bit_planes, transpose_bit_group, unbitshuffle_bytes, unbitshuffle_into,
    unshuffle_into,
};

const CHUNK_KEY: &str = "c/0/0";

fn legacy_unshuffle_bytes(
    src: &[u8],
    elem_size: usize,
    chunk_key: &str,
) -> Result<Vec<u8>, ZarrError> {
    if elem_size == 0 {
        return Err(ZarrError::Codec {
            codec: "shuffle".into(),
            chunk_key: chunk_key.into(),
            detail: "elementsize must be >= 1".into(),
        });
    }
    if elem_size == 1 || src.is_empty() {
        return Ok(src.to_vec());
    }
    let count = src.len() / elem_size;
    let rem = src.len() % elem_size;
    let mut out = vec![0u8; src.len()];
    for i in 0..count {
        for b in 0..elem_size {
            out[i * elem_size + b] = src[b * count + i];
        }
    }
    if rem > 0 {
        let tail = count * elem_size;
        out[tail..].copy_from_slice(&src[tail..]);
    }
    Ok(out)
}

fn legacy_unbitshuffle_bytes(
    src: &[u8],
    elem_size: usize,
    chunk_key: &str,
) -> Result<Vec<u8>, ZarrError> {
    if elem_size == 0 {
        return Err(ZarrError::Codec {
            codec: "bitshuffle".into(),
            chunk_key: chunk_key.into(),
            detail: "elementsize must be >= 1".into(),
        });
    }
    if src.is_empty() {
        return Ok(Vec::new());
    }
    let n_elems = src.len() / elem_size;
    let block_elems = (n_elems / 8) * 8;
    let block_bytes = block_elems * elem_size;
    let mut out = vec![0u8; src.len()];

    // Bit-untranspose the main 8-element-aligned region:
    // Bit `bit_idx` (0..8*elem_size) of element `elem_idx` (0..block_elems) is stored at
    // bit `(elem_idx % 8)` of byte `(bit_idx * (block_elems / 8) + elem_idx / 8)`.
    let n_groups = block_elems / 8;
    let n_bits = elem_size * 8;
    for g in 0..n_groups {
        let base_elem = g * 8;
        for bit in 0..n_bits {
            let src_byte = src[bit * n_groups + g];
            if src_byte == 0 {
                continue;
            }
            let dst_byte_in_elem = bit / 8;
            let dst_bit_mask = 1u8 << (bit % 8);
            for lane in 0..8 {
                if (src_byte & (1u8 << lane)) != 0 {
                    out[(base_elem + lane) * elem_size + dst_byte_in_elem] |= dst_bit_mask;
                }
            }
        }
    }

    // Trailing elements (< 8) are byte-shuffled by Blosc/bitshuffle.
    let rem_elems = n_elems - block_elems;
    if rem_elems > 0 {
        let rem_bytes = rem_elems * elem_size;
        let tail_src = &src[block_bytes..block_bytes + rem_bytes];
        let tail_out = unshuffle_bytes(tail_src, elem_size, chunk_key)?;
        out[block_bytes..block_bytes + rem_bytes].copy_from_slice(&tail_out);
    }

    // Any leftover bytes (< elem_size) are copied verbatim.
    let covered = n_elems * elem_size;
    if covered < src.len() {
        out[covered..].copy_from_slice(&src[covered..]);
    }
    Ok(out)
}

fn xorshift_bytes(len: usize) -> Vec<u8> {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state as u8
        })
        .collect()
}

// What a Blosc chunk decodes to is checked against c-blosc output in
// `tests/blosc_reference.rs`. The two tests below compare the fast loops with the plain
// loops they replaced, over lengths the fixtures do not reach.

#[test]
fn unshuffle_matches_the_plain_loop() {
    let input = xorshift_bytes(1_048_579);
    for elem_size in [1, 2, 3, 4, 5, 7, 8, 16] {
        for len in (0..=130).chain([4096, 65_536, 65_537, 1_048_579]) {
            let src = &input[..len];
            assert_eq!(
                super::unshuffle_bytes(src, elem_size, CHUNK_KEY).unwrap(),
                legacy_unshuffle_bytes(src, elem_size, CHUNK_KEY).unwrap(),
                "unshuffle elem_size={elem_size} len={len}",
            );
        }
    }
}

/// For an element count that is a multiple of 8 the bitwise loop is the inverse of what
/// c-blosc writes. For any other count it is only what the standalone `bitshuffle` codec
/// did before (Blosc never reaches that case), so those lengths pin that the codec's
/// output did not change, not that it is right.
#[test]
fn unbitshuffle_matches_the_bitwise_loop() {
    let input = xorshift_bytes(1_048_579);
    // One scratch vector for every call: a stale or oversized scratch must not leak.
    let mut scratch = Vec::new();
    for elem_size in [1, 2, 3, 4, 5, 7, 8, 16] {
        for len in [1_048_579, 65_537, 65_536, 4096].into_iter().chain(0..=130) {
            let src = &input[..len];
            let expected = legacy_unbitshuffle_bytes(src, elem_size, CHUNK_KEY).unwrap();
            assert_eq!(
                unbitshuffle_bytes(src, elem_size, CHUNK_KEY).unwrap(),
                expected,
                "unbitshuffle elem_size={elem_size} len={len}",
            );
            let mut dst = vec![0xA5u8; len];
            unbitshuffle_into(src, &mut dst, elem_size, &mut scratch);
            assert_eq!(dst, expected, "shared scratch elem_size={elem_size} len={len}");
        }
    }
}

fn unbitshuffle_aligned_variant_a(src: &[u8], elem_size: usize) -> Vec<u8> {
    let n_groups = src.len() / (8 * elem_size);
    let mut dst = vec![0u8; src.len()];
    for (k, byte_planes) in src.chunks_exact(8 * n_groups).enumerate() {
        let planes = bit_planes(byte_planes, n_groups);
        for (g, group) in dst.chunks_exact_mut(8 * elem_size).enumerate() {
            let lanes = transpose_bit_group(&planes, g);
            for (lane, byte) in lanes.into_iter().enumerate() {
                group[lane * elem_size + k] = byte;
            }
        }
    }
    dst
}

type DecoderFn<'a> = &'a dyn Fn(&[u8]) -> Vec<u8>;

fn median_mbps<const N: usize>(src: &[u8], decoders: [DecoderFn<'_>; N]) -> [f64; N] {
    const RUNS: usize = 9;
    const MIN_RUN_BYTES: usize = 256 * 1024 * 1024;
    let repeats = MIN_RUN_BYTES.div_ceil(src.len());
    let mut samples = [[0.0; RUNS]; N];
    for run in 0..RUNS {
        for offset in 0..N {
            let decoder = (run + offset) % N;
            let start = Instant::now();
            for _ in 0..repeats {
                black_box(decoders[decoder](black_box(src)));
            }
            samples[decoder][run] =
                (src.len() * repeats) as f64 / 1_000_000.0 / start.elapsed().as_secs_f64();
        }
    }
    samples.map(|mut rates| {
        rates.sort_by(f64::total_cmp);
        rates[RUNS / 2]
    })
}

#[test]
#[ignore = "manual microbenchmark for unshuffle/unbitshuffle throughput"]
fn bench_unshuffle_unbitshuffle() {
    let input = xorshift_bytes(4 * 1024 * 1024);
    for elem_size in [2, 4, 8] {
        assert_eq!(
            unbitshuffle_bytes(&input, elem_size, CHUNK_KEY).unwrap(),
            unbitshuffle_aligned_variant_a(&input, elem_size),
        );

        let [legacy, new] = median_mbps(
            &input,
            [
                &|src| legacy_unshuffle_bytes(src, elem_size, CHUNK_KEY).unwrap(),
                &|src| {
                    let mut dst = vec![0u8; src.len()];
                    unshuffle_into(src, &mut dst, elem_size);
                    dst
                },
            ],
        );
        println!("unshuffle\t{elem_size}\tlegacy={legacy:.6} MB/s\tnew={new:.6} MB/s");

        let [legacy, a, b] = median_mbps(
            &input,
            [
                &|src| legacy_unbitshuffle_bytes(src, elem_size, CHUNK_KEY).unwrap(),
                &|src| unbitshuffle_aligned_variant_a(src, elem_size),
                &|src| unbitshuffle_bytes(src, elem_size, CHUNK_KEY).unwrap(),
            ],
        );
        println!(
            "unbitshuffle\t{elem_size}\tlegacy={legacy:.6} MB/s\tvariant A={a:.6} MB/s\tvariant B (kept)={b:.6} MB/s"
        );
    }
}

#[test]
fn unshuffle_and_unbitshuffle_bytes_into_reuse_dst_without_stale_bytes() {
    let mut dst = Vec::with_capacity(2048);
    let initial_ptr = dst.as_ptr();
    let mut bit_scratch = Vec::new();

    // First decode into dst (larger payload), then smaller payload, verifying buffer reuse and exactness.
    for len in [1024usize, 256, 513] {
        let src = xorshift_bytes(len);
        for elem_size in [1usize, 2, 3, 4, 8] {
            super::unshuffle_bytes_into(&src, &mut dst, elem_size, CHUNK_KEY).unwrap();
            assert_eq!(dst.as_ptr(), initial_ptr);
            assert_eq!(dst, legacy_unshuffle_bytes(&src, elem_size, CHUNK_KEY).unwrap());

            super::unbitshuffle_bytes_into(&src, &mut dst, &mut bit_scratch, elem_size, CHUNK_KEY)
                .unwrap();
            assert_eq!(dst.as_ptr(), initial_ptr);
            assert_eq!(
                dst,
                legacy_unbitshuffle_bytes(&src, elem_size, CHUNK_KEY).unwrap()
            );
        }
    }
}
