//! Hand-crafted Parquet file builders for tests across workspace crates.
//!
//! `parqour` 0.1 no longer ships its fixture builder, so cogzilla keeps its own copy (from
//! `parqour`'s `src/test_support`) for tests that need byte-exact or hostile files the
//! `parqour::writer` API cannot express.
#![allow(
    dead_code,
    unreachable_pub,
    missing_docs,
    missing_debug_implementations,
    clippy::unwrap_used,
    clippy::expect_used
)]

pub mod fixture;
pub mod pages;
pub mod raw_writer;
pub mod thrift;
pub mod writer;

pub use fixture::*;
pub use pages::{
    encode_rle_bits, encode_uleb128, encode_v1_def_levels, encode_zigzag_i64, wrap_data_page_v1,
    wrap_data_page_v2, wrap_dict_page, wrap_footer,
};

/// Parquet file magic (`PAR1`), at both ends of every file.
pub const PARQUET_MAGIC: &[u8; 4] = b"PAR1";
