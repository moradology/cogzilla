#![no_main]
//! Parquet footer and GeoParquet metadata parsing, as the zone, catalog and Kerchunk-Parquet
//! readers call it.
//!
//! Input: raw bytes, tried as a complete file slice and as the tail of a larger file.
use libfuzzer_sys::fuzz_target;
use parqour::geoparquet::GeoParquetSpatialIndex;
use parqour::*;

fn poke(file: &ParquetFile) {
    let meta = file.metadata();
    let _ = GeoParquetSpatialIndex::from_meta_with_heuristic_bbox(meta);
    for (i, rg) in meta.row_groups().iter().enumerate().take(8) {
        for li in 0..rg.columns().len().min(64) {
            let _ = file.min_max::<i64>(i, li);
            let _ = file.min_max::<f64>(i, li);
            let _ = file.min_max::<String>(i, li);
            let _ = file.min_max::<bool>(i, li);
        }
        let all: Vec<usize> = (0..meta.leaves().len().min(64)).collect();
        let _ = file.plan(i, &all);
    }
}

fuzz_target!(|data: &[u8]| {
    if let Ok(file) = ParquetFile::from_slice(data) {
        poke(&file);
    }
    if let Ok(Open::Ready(file)) = ParquetFile::open(data, data.len() as u64) {
        poke(&file);
    }
    // tail of a larger file
    let _ = ParquetFile::open(data, (data.len() as u64).saturating_mul(3) + 7);
});
