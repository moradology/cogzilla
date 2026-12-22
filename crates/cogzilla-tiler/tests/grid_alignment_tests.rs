//! Integration tests for pixel-coordinate multi-COG grid alignment (#1294).

#[tokio::test]
async fn fractional_pixel_offset_is_a_different_grid() {
    use cogzilla_tiff::fixture::GeoTiffBuilder;
    use cogzilla_tiler::{
        MemoryByteStore, TilerContext, cogs_share_base_grid, validate_multi_cog_grid,
    };

    let fixture = |easting: f64| {
        GeoTiffBuilder::new(4, 4)
            .bounds([easting, 4_100_000.0, easting + 4.0, 4_100_004.0])
            .epsg(32610)
            .build_f32_fn(1, |_, x, y| (y * 4 + x) as f32)
    };

    let store = MemoryByteStore::new();
    store.insert("mem://primary.tif", fixture(500_000.0));
    store.insert("mem://aligned.tif", fixture(500_000.0));
    store.insert("mem://shifted.tif", fixture(500_000.49));
    let context = TilerContext::new(store, 4 * 1024 * 1024);
    let primary = context.open_cog("mem://primary.tif").await.unwrap();
    let aligned = context.open_cog("mem://aligned.tif").await.unwrap();
    let shifted = context.open_cog("mem://shifted.tif").await.unwrap();
    let offset = shifted.index.full_res().pixel_to_crs.c - primary.index.full_res().pixel_to_crs.c;
    assert!((offset - 0.49).abs() < 1e-8);
    assert!(cogs_share_base_grid(&[primary.clone(), aligned.clone()]));
    assert!(validate_multi_cog_grid(&[primary.clone(), aligned], 0).is_ok());
    let shifted = [primary, shifted];
    assert!(!cogs_share_base_grid(&shifted));
    assert!(validate_multi_cog_grid(&shifted, 0).is_err());
}
