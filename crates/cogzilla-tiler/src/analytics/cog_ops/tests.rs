use super::*;
use cogzilla_io::MemoryByteStore;
use cogzilla_kernel::DemAlgorithm;
use std::sync::Arc;

fn make_synthetic_cog(bands: usize, w: u32, h: u32) -> Vec<u8> {
    cogzilla_tiff::fixture::GeoTiffBuilder::new(w, h)
        .bounds([-10.0, 40.0, -9.0, 41.0])
        .build_f32_fn(bands, |b, x, y| {
            (b as f32) * 100.0 + (x as f32) * 2.0 + (y as f32) * 3.0 + 10.0
        })
}

#[tokio::test]
#[cfg(feature = "zonal")]
async fn build_cog_stac_item_assembles_proj_raster_eo_and_media_types() {
    let store = MemoryByteStore::new();
    store.insert("mem://scene_dem.tif", make_synthetic_cog(2, 16, 16));
    let tiler = Arc::new(TilerContext::new(store, 4 * 1024 * 1024));
    let cog = tiler.open_cog("mem://scene_dem.tif").await.unwrap();

    let item = build_cog_stac_item(
        &tiler,
        &cog,
        &OrthoOptions::default(),
        CogStacItemOpts {
            id: None,
            collection: Some("dem-col".into()),
            collection_url: Some("https://example.com/col.json".into()),
            asset_name: Some("elev".into()),
            asset_href: None,
            asset_media_type: Some("cog".into()),
            asset_roles: vec!["data".into()],
            extensions: vec!["https://example.com/custom.json".into()],
            datetime: "2026-01-01T00:00:00Z".into(),
            with_proj: true,
            with_raster: true,
            with_eo: true,
        },
    )
    .await
    .unwrap();

    assert_eq!(item["stac_version"], "1.1.0");
    assert_eq!(item["id"], "scene_dem.tif");
    assert_eq!(item["collection"], "dem-col");
    assert_eq!(item["properties"]["proj:epsg"], 4326);
    assert_eq!(
        item["properties"]["proj:shape"],
        serde_json::json!([16, 16])
    );
    assert_eq!(
        item["assets"]["elev"]["type"],
        "image/tiff; application=geotiff; profile=cloud-optimized"
    );
    assert_eq!(
        item["assets"]["elev"]["raster:bands"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    assert_eq!(
        item["assets"]["elev"]["eo:bands"].as_array().unwrap().len(),
        2
    );
    assert_eq!(item["links"].as_array().unwrap().len(), 1);
    assert!(
        item["stac_extensions"]
            .as_array()
            .unwrap()
            .iter()
            .any(|e| e == "https://example.com/custom.json")
    );
}

#[tokio::test]
#[cfg(feature = "zonal")]
async fn compute_cog_whole_dem_stats_covers_single_dem_and_multiband_paths() {
    let store = MemoryByteStore::new();
    store.insert("mem://dem.tif", make_synthetic_cog(3, 16, 16));
    let tiler = Arc::new(TilerContext::new(store, 4 * 1024 * 1024));
    let cog = tiler.open_cog("mem://dem.tif").await.unwrap();
    let bbox = [-10.0, 40.0, -9.0, 41.0];

    // Single-band DEM slope path
    let dem_band = RenderStyle::Dem {
        band_1based: 1,
        math: None,
        algorithm: DemAlgorithm::Slope { z_factor: 1.0 },
        rescale: (0.0, 90.0),
        colormap: cogzilla_kernel::ColormapName::Grayscale,
    };
    let slope_stats = compute_cog_whole_dem_stats(
        &tiler,
        std::slice::from_ref(&cog),
        bbox,
        16,
        16,
        &dem_band,
        ResampleMode::Nearest,
        None,
        false,
        "slope",
        &StatsOptions::default(),
        &OrthoOptions::default(),
    )
    .await
    .unwrap();
    assert!(slope_stats["b1"]["valid_pixels"].as_u64().unwrap() > 0);

    // Multi-band RawF32 fallback path
    let multi = RenderStyle::MultiBand {
        bands_1based: vec![1, 2],
    };
    let multi_stats = compute_cog_whole_dem_stats(
        &tiler,
        &[cog],
        bbox,
        16,
        16,
        &multi,
        ResampleMode::Nearest,
        None,
        false,
        "stack",
        &StatsOptions::default(),
        &OrthoOptions::default(),
    )
    .await
    .unwrap();
    assert!(multi_stats["b1"]["mean"].as_f64().unwrap() > 0.0);
    assert!(
        multi_stats["b2"]["mean"].as_f64().unwrap() > multi_stats["b1"]["mean"].as_f64().unwrap()
    );
}

#[tokio::test]
async fn resolve_cog_map_crs_and_bboxes_handles_native_explicit_and_raw_bbox() {
    let store = MemoryByteStore::new();
    store.insert("mem://map.tif", make_synthetic_cog(1, 16, 16));
    let tiler = Arc::new(TilerContext::new(store, 4 * 1024 * 1024));
    let cog = tiler.open_cog("mem://map.tif").await.unwrap();
    let native_bounds = [-10.0, 40.0, -9.0, 41.0];

    // Native CRS, no bbox override
    let (_crs, epsg, used_native, wb, ob) = resolve_cog_map_crs_and_bboxes(
        &tiler,
        &cog,
        &OrthoOptions::default(),
        CrsModel::WGS84,
        Some(4326),
        native_bounds,
        None,
        false,
        None,
        None,
    )
    .unwrap();
    assert_eq!(epsg, Some(4326));
    assert!(used_native);
    assert_eq!(ob, native_bounds);
    assert!((wb[0] - (-10.0)).abs() < 1e-6);

    // Explicit EPSG:3857 with raw WGS84 bbox
    let (_, epsg2, used_native2, wb2, ob2) = resolve_cog_map_crs_and_bboxes(
        &tiler,
        &cog,
        &OrthoOptions::default(),
        CrsModel::WGS84,
        Some(4326),
        native_bounds,
        Some((CrsModel::WEB_MERCATOR, 3857)),
        true,
        Some([-9.8, 40.2, -9.2, 40.8]),
        None,
    )
    .unwrap();
    assert_eq!(epsg2, Some(3857));
    assert!(!used_native2);
    assert!((wb2[0] - (-9.8)).abs() < 1e-6);
    assert!(ob2[0] < -1_000_000.0 && ob2[2] > ob2[0]);
}
