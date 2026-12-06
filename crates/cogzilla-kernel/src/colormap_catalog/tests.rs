use cogzilla_raster::hash::{FNV1A64_OFFSET_BASIS, fnv1a64_update};
use super::*;

#[test]
fn try_catalog_lut_bounds_check() {
    assert!(try_catalog_lut(0).is_some());
    let last = (COLORMAP_CATALOG_NAMES.len() - 1) as u16;
    assert!(try_catalog_lut(last).is_some());
    assert!(try_catalog_lut(COLORMAP_CATALOG_NAMES.len() as u16).is_none());
    assert!(try_catalog_lut(9999).is_none());
}

#[test]
fn compressed_catalog_matches_uncompressed_bytes_bit_for_bit_1328() {
    let luts = all_catalog_luts();
    assert_eq!(luts.len(), 211);
    let mut h = FNV1A64_OFFSET_BASIS;
    for lut in luts {
        for &px in &lut.rgba_u32 {
            h = fnv1a64_update(h, &px.to_le_bytes());
        }
    }
    assert_eq!(
        h, 0x0298_f5c1_a48c_d5ce,
        "inflated colormap catalog must match original colormaps_all.bin bit-for-bit"
    );
}
