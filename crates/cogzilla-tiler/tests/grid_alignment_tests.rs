//! Integration tests for pixel-coordinate multi-COG grid alignment (#1294).

#[tokio::test]
async fn fractional_pixel_offset_is_a_different_grid() {
    use cogzilla_tiler::{
        MemoryByteStore, SampleType, TilerContext, cogs_share_base_grid, geotiff,
        validate_multi_cog_grid,
    };

    let fixture = |easting: f64| {
        let pixels: Vec<u8> = (0..16).flat_map(|i| (i as f32).to_le_bytes()).collect();
        geotiff::write_geotiff_typed_f32_chw_with_options(
            &pixels,
            SampleType::Float32,
            None,
            None,
            |v| v,
            geotiff::GeoTiffGridSpec {
                width: 4,
                height: 4,
                bbox: [easting, 4_100_000.0, easting + 4.0, 4_100_004.0],
                epsg: 32610,
                return_mask: false,
                options: geotiff::GeoTiffWriteOptions::default(),
            },
        )
        .to_vec()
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
