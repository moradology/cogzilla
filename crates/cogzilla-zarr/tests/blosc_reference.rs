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
);
