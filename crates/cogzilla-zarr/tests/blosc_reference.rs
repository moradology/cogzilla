//! Blosc chunks written by numcodecs (c-blosc 1.21.7), decoded against the bytes that went in.
//!
//! The fixtures are committed, so these tests do not depend on the generated `benches/fixtures`.
//! `fixtures/blosc_reference/generate.py` lists what each case covers.

use cogzilla_zarr::blosc::decompress_blosc;

macro_rules! reference_cases {
    ($($name:ident),* $(,)?) => {
        $(
            #[test]
            fn $name() {
                let encoded: &[u8] = include_bytes!(concat!(
                    "fixtures/blosc_reference/",
                    stringify!($name),
                    ".blosc"
                ));
                let raw: &[u8] = include_bytes!(concat!(
                    "fixtures/blosc_reference/",
                    stringify!($name),
                    ".raw"
                ));
                let decoded = decompress_blosc(encoded, raw.len(), stringify!($name)).unwrap();
                assert_eq!(decoded.len(), raw.len(), "decoded length");
                let wrong = decoded.iter().zip(raw).filter(|(got, want)| got != want).count();
                assert_eq!(wrong, 0, "{wrong} of {} bytes differ from the reference", raw.len());
            }
        )*
    };
}

reference_cases!(
    zstd_bitshuffle_f4_4096,
    zstd_bitshuffle_f4_2500,
    zstd_bitshuffle_u1_4099,
    zstd_bitshuffle_u2_3001,
    zstd_bitshuffle_i4_365,
    zstd_bitshuffle_f8_1001,
    zstd_bitshuffle_i4_3003_bs4096,
    zstd_bitshuffle_i4_2500_bs4004,
    zstd_bitshuffle_t4_2056_plus3_bs4096,
    zstd_bitshuffle_t4_2057_plus3_bs4096,
    zstd_bitshuffle_t4_4096_plus3,
    zstd_bitshuffle_t4_2501_plus3,
    zstd_bitshuffle_t8_192_plus5_bs512,
    zstd_bitshuffle_i4_5,
    zlib_noshuffle_f4_4096,
    zlib_shuffle_f4_4096,
    zlib_bitshuffle_f4_4096,
    zlib_bitshuffle_f4_2500,
    zlib_shuffle_i4_3003,
    lz4_bitshuffle_f4_2500,
    lz4_bitshuffle_u1_4099,
    lz4_bitshuffle_i4_19387_bs65536,
    lz4hc_bitshuffle_u2_3001,
    blosclz_bitshuffle_f8_1001,
    lz4_shuffle_i4_365_bs400,
    zstd_bitshuffle_u1_4096,
    zstd_bitshuffle_u2_4096,
    zstd_bitshuffle_f8_1024,
    zstd_bitshuffle_c16_512,
    zstd_bitshuffle_t3_1024,
    zstd_bitshuffle_t12_256,
    zstd_shuffle_u2_3001,
    zstd_shuffle_f4_2500,
    zstd_shuffle_f8_1001,
    zstd_shuffle_c16_513,
    zstd_shuffle_t3_1024_plus2,
    zstd_shuffle_t12_256,
    lz4_shuffle_c16_513,
    legacy_nosplit_bit_clear_127_elems,
    legacy_nosplit_bit_clear_typesize_32,
    legacy_split_128_elems,
    both_shuffle_flags_typesize_4,
);
