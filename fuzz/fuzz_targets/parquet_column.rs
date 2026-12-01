#![no_main]
//! Parquet column-chunk decode for every physical type and compression codec.
//!
//! Input: a structured header (type, levels, codec, value count) followed by the chunk bytes.
use arbitrary::Arbitrary;
use cogzilla_parquet::*;
use libfuzzer_sys::fuzz_target;
#[derive(Arbitrary, Debug)]
struct In<'a> {
    phys: u8,
    type_length: Option<u8>,
    max_def: u8,
    max_rep: u8,
    codec: u8,
    num_values: u16,
    has_dict: bool,
    bytes: &'a [u8],
}
fuzz_target!(|i: In| {
    let physical_type = match i.phys % 8 {
        0 => PhysicalType::Boolean, 1 => PhysicalType::Int32, 2 => PhysicalType::Int64, 3 => PhysicalType::Int96,
        4 => PhysicalType::Float, 5 => PhysicalType::Double, 6 => PhysicalType::ByteArray, _ => PhysicalType::FixedLenByteArray,
    };
    let codec = match i.codec % 5 {
        0 => CompressionCodec::Uncompressed, 1 => CompressionCodec::Snappy, 2 => CompressionCodec::Gzip,
        3 => CompressionCodec::Brotli, _ => CompressionCodec::Zstd,
    };
    let leaf = LeafColumn {
        leaf_index: 0, path: vec!["c".into()], physical_type,
        type_length: i.type_length.map(|v| v as i32),
        max_def_level: (i.max_def % 4) as u16, max_rep_level: (i.max_rep % 3) as u16,
        converted_type: None, logical_type: None,
    };
    let cm = ColumnMetaData {
        physical_type, encodings: vec![], path_in_schema: vec!["c".into()], codec,
        num_values: i.num_values as i64, total_uncompressed_size: 0,
        total_compressed_size: i.bytes.len() as i64, data_page_offset: 0, index_page_offset: None,
        dictionary_page_offset: i.has_dict.then_some(0), statistics: None,
    };
    if let Ok(dc) = decode_column_chunk(&leaf, &cm, i.bytes) {
        let _ = dc.clone().into_flat_strings();
        let _ = dc.clone().take_flat_bytes();
        let _ = dc.clone().into_flat_i64();
        let _ = dc.clone().into_flat_f64();
        let _ = dc.clone().into_flat_bool();
        let _ = dc.into_row_grouped_strings(4);
    }
});
