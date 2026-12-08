//! Differential fuzz target for the pure-Rust Modular JPEG-XL encoder.
//!
//! Encodes fuzzed visual (RGBA8/RGB8/Gray8/GrayAlpha8, lossless & near-lossless) and
//! scientific (Uint8/Uint12/Uint16/Float32, 1..=10 bands, Level 10 container, multi-group
//! over 1024px) rasters and verifies exact (or bounded near-lossless) round-trip decode through
//! `jxl-oxide`, plus optional `libjxl` (`djxl --disable_output`) verification when
//! `COGZILLA_FUZZ_DJXL=1` is set.
#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    cogzilla_fuzz::jxl_fuzz::run(data);
});
