#![no_main]
//! Parquet footer and GeoParquet metadata parsing, as the zone, catalog and Kerchunk-Parquet
//! readers call it.
//!
//! Input: raw bytes, tried as a complete file slice and as the tail of a larger file.
use libfuzzer_sys::fuzz_target;
use mini_parquet::geoparquet::GeoParquetSpatialIndex;
use mini_parquet::*;

fn poke(file: &ParquetFile) {
    let meta = file.metadata();
    let _ = GeoParquetSpatialIndex::from_meta_with_heuristic_bbox(meta);
    for (i, rg) in meta.row_groups().iter().enumerate().take(8) {
        for (li, c) in rg.columns().iter().enumerate().take(64) {
            let order = meta.column_order(li);
            if let (Some(cm), Some(leaf)) = (c.meta_data(), meta.leaves().get(li)) {
                if let Some(st) = cm.statistics() {
                    let _ = st.min_max_i64(leaf, order);
                    let _ = st.min_max_f64(leaf, order);
                    let _ = st.min_max_str(leaf, order);
                    let _ = st.min_max_bool(leaf, order);
                }
            }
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
