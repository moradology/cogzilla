#![no_main]
//! Parquet footer and page-header parsing, as the zone, catalog and Kerchunk-Parquet readers call it.
//!
//! Input: raw bytes, tried as a footer, as the tail of a file, and as a page header.
use cogzilla_parquet::*;
use libfuzzer_sys::fuzz_target;
fn poke(meta: &FileMetaData) {
    let geo = parse_geo_metadata(meta);
    let _ = find_bbox_cols(meta, geo.as_ref().ok().and_then(|g| g.as_ref()).and_then(|g| g.primary()).and_then(|c| c.covering_bbox.as_ref()));
    for (i, rg) in meta.row_groups.iter().enumerate().take(8) {
        for (li, c) in rg.columns.iter().enumerate().take(64) {
            let order = meta.column_order(li);
            if let (Some(cm), Some(leaf)) = (c.meta_data.as_ref(), meta.leaves.get(li)) {
                let _ = cm.byte_range(1 << 20);
                if let Some(st) = cm.statistics.as_ref() {
                    let _ = st.min_max_i64(leaf, order);
                    let _ = st.min_max_f64(leaf, order);
                    let _ = st.min_max_str(leaf, order);
                    let _ = st.min_max_bool(leaf, order);
                }
            }
        }
        let all: Vec<usize> = (0..meta.leaves.len().min(64)).collect();
        let _ = plan_row_group_leaves(meta, i, 1 << 20, &all);
    }
}
fuzz_target!(|data: &[u8]| {
    if let Ok(m) = parse_file_metadata(data) { poke(&m); }
    if let Ok(FooterParse::Complete(m)) = parse_footer_from_tail(data, data.len() as u64) { poke(&m); }
    // tail of a larger file
    let _ = parse_footer_from_tail(data, (data.len() as u64).saturating_mul(3) + 7);
    let _ = cogzilla_parquet::metadata::read_page_header(data);
});
