//! Hand-crafted Parquet file builders for tests across workspace crates.
//!
//! `parqour` 0.1 no longer ships its fixture builder, so cogzilla keeps its own copy (from
//! `parqour`'s `src/test_support`) for tests that need byte-exact or hostile files ordinary writers
//! cannot express.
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
pub mod stac;
pub mod thrift;
pub mod writer;

pub use fixture::*;
pub use pages::{
    encode_bit_packed_bits, encode_rle_bits, encode_uleb128, encode_v1_def_levels,
    wrap_data_page_v1, wrap_data_page_v2, wrap_dict_page, wrap_footer,
};
pub use stac::*;

/// Parquet file magic (`PAR1`), at both ends of every file.
pub const PARQUET_MAGIC: &[u8; 4] = b"PAR1";

#[cfg(all(test, feature = "brotli"))]
#[test]
fn catalog_reads_brotli_pages() -> Result<(), parqour::ParquetError> {
    use parqour::{CompressionCodec, DecodeOptions, ParquetFile};
    use writer::{ParquetWriterOptions, WriteColumn, WriteColumnData, write_parquet};

    let options = ParquetWriterOptions {
        compression: CompressionCodec::Brotli,
        ..Default::default()
    };
    let ids = WriteColumnData::Int64(vec![Some(1), Some(2)]);
    let bytes = write_parquet(&[WriteColumn::required("id", ids)], &options)?;
    let file = ParquetFile::from_slice(&bytes)?;
    let id = file.leaf_index(&["id"])?;
    let mut group = file.decode_slice(0, &[id], &bytes, &DecodeOptions::default())?;
    assert_eq!(group.read::<Vec<Option<i64>>>(id)?, [Some(1), Some(2)]);
    Ok(())
}
