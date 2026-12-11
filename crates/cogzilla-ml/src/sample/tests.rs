use super::*;
use cogzilla_catalog::parquet_fixture::writer::{
    GeoParquetSpec, ParquetWriterOptions, WriteColumn, WriteColumnData, encode_wkb_bbox_polygon,
    write_geoparquet,
};
use cogzilla_tiler::MemoryByteStore;

#[test]
fn stable_scene_hash_is_deterministic_fnv1a() {
    // Standard IETF FNV-1a 64-bit test vectors: "" and "foobar".
    assert_eq!(stable_scene_hash(""), 0xcbf2_9ce4_8422_2325);
    assert_eq!(stable_scene_hash("foobar"), 0x8594_4171_f739_67e8);
    assert_eq!(stable_scene_hash("scene-a"), stable_scene_hash("scene-a"));
    assert_ne!(stable_scene_hash("scene-a"), stable_scene_hash("scene-b"));
}

fn build_test_catalog_geoparquet() -> Vec<u8> {
    two_scene_catalog(
        [-122.50, 37.70, -122.49, 37.71],
        [-122.48, 37.70, -122.47, 37.71],
    )
}

fn two_scene_catalog(bb_clear: [f64; 4], bb_cloudy: [f64; 4]) -> Vec<u8> {
    let cols = vec![
        WriteColumn::required(
            "id",
            WriteColumnData::Utf8(vec![
                Some("scene-clear".into()),
                Some("scene-cloudy".into()),
            ]),
        ),
        WriteColumn::required(
            "cloud_cover",
            WriteColumnData::Float64(vec![Some(5.0), Some(85.0)]),
        ),
        WriteColumn::required(
            "datetime",
            WriteColumnData::Utf8(vec![
                Some("2024-06-01T00:00:00Z".into()),
                Some("2024-06-02T00:00:00Z".into()),
            ]),
        ),
        WriteColumn::required(
            "bbox",
            WriteColumnData::BboxStruct(vec![bb_clear, bb_cloudy]),
        ),
        WriteColumn::required(
            "geometry",
            WriteColumnData::Binary(vec![
                Some(encode_wkb_bbox_polygon(bb_clear)),
                Some(encode_wkb_bbox_polygon(bb_cloudy)),
            ]),
        ),
    ];
    let mut geo = GeoParquetSpec::default().with_geometry_types(["Polygon"]);
    if let Some(bb) = union_bbox([bb_clear, bb_cloudy].into_iter())
        .unwrap()
        .map(catalog_envelope)
    {
        geo = geo.with_bbox(bb);
    }
    write_geoparquet(&cols, &geo, ParquetWriterOptions::default()).unwrap()
}

#[test]
fn scene_enclosure_is_independent_of_order() {
    for order in [[-160.0, -130.0, 50.0], [-130.0, 50.0, -160.0]] {
        let boxes = order.into_iter().map(|lon| [lon, 0.0, lon, 1.0]);
        let (span, _, _) = union_bbox(boxes).unwrap().unwrap();
        assert_eq!(span, LonSpan::from_west_east(50.0, -130.0).unwrap());
        assert_eq!(span.midpoint(), 140.0);
    }
}

#[test]
fn sampling_bounds_preserve_datum_shifts_and_polar_extrema() {
    let nad27 = CrsModel::from_epsg(4267).unwrap();
    let point = [-100.0, 40.0, -100.0, 40.0];
    let wgs = bbox_to_wgs84(&nad27, point).unwrap();
    let native = wgs84_bbox_to_crs(&nad27, point).unwrap();
    assert!((wgs[0] + 100.00041762).abs() < 1e-8 && (wgs[1] - 40.00000948).abs() < 1e-8);
    assert!((native[0] + 99.99958239).abs() < 1e-8 && (native[1] - 39.99999052).abs() < 1e-8);
    let polar = CrsModel::from_epsg(3413).unwrap();
    for west in [-90.0, -87.0] {
        let projected = wgs84_bbox_to_crs(&polar, [west, 70.0, 90.0, 75.0]).unwrap();
        assert!((projected[2] - 2_187_927.65).abs() < 0.01);
    }
}

fn pixel_config() -> SampleConfig {
    SampleConfig {
        catalog: "mem://catalog.parquet".into(),
        patch_size: 1,
        stride: 1,
        resolution: 1.0,
        crs: "EPSG:4326".into(),
        ..Default::default()
    }
}

#[tokio::test]
async fn dateline_cells_and_proportional_scene_cap() {
    let store = MemoryByteStore::new();
    let cfg = SampleConfig {
        bbox: Some([179.0, 0.0, -179.0, 1.0]),
        ..pixel_config()
    };
    store.insert(
        &cfg.catalog,
        two_scene_catalog([-180.0, -90.0, 180.0, 90.0], [-179.8, 0.2, -179.2, 0.8]),
    );
    let patches = sample_patches_with_store(store.clone(), &cfg)
        .await
        .unwrap();
    assert_eq!(patches.len(), 2);
    let east = patches
        .iter()
        .find(|p| p.bbox == [179.0, 0.0, 180.0, 1.0])
        .unwrap();
    let west = patches
        .iter()
        .find(|p| p.bbox == [-180.0, 0.0, -179.0, 1.0])
        .unwrap();
    assert_eq!(east.scene_ids.len(), 1);
    assert_eq!(west.scene_ids.len(), 2);

    let unwrapped = SampleConfig {
        bbox: Some([179.0, 0.0, 181.0, 1.0]),
        ..cfg.clone()
    };
    assert_eq!(
        sample_patches_with_store(store.clone(), &unwrapped)
            .await
            .unwrap(),
        patches
    );

    store.insert(
        &cfg.catalog,
        two_scene_catalog([0.1, 0.1, 1.9, 0.9], [2.1, 0.1, 3.9, 0.9]),
    );
    let cfg = SampleConfig {
        max_patches: Some(2),
        seed: 2,
        ..pixel_config()
    };
    let patches = sample_patches_with_store(store, &cfg).await.unwrap();
    assert_eq!(patches.len(), 2);
    assert_ne!(patches[0].scene_ids, patches[1].scene_ids);
}

#[tokio::test]
async fn one_pixel_sampling_respects_empty_holed_aois_and_projected_labels() {
    let store = MemoryByteStore::new();
    let mut cfg = SampleConfig {
        bbox: Some([1.0, 1.0, 2.0, 2.0]),
        ..pixel_config()
    };
    store.insert(
        &cfg.catalog,
        two_scene_catalog([0.0, 0.0, 5.0, 5.0], [8.0, 8.0, 9.0, 9.0]),
    );
    let labels = "mem://labels.geojson";
    store.insert(labels, br#"{"type":"Polygon","crs":{"type":"name","properties":{"name":"EPSG:3857"}},
            "coordinates":[[[100000,100000],[230000,100000],[230000,230000],[100000,230000],[100000,100000]]]}"#.to_vec());
    cfg.labels = Some(labels.into());
    cfg.min_positive_fraction = Some(1.0);
    assert_eq!(
        sample_patches_with_store(store.clone(), &cfg)
            .await
            .unwrap()
            .len(),
        1
    );

    let aoi = "mem://aoi.geojson";
    cfg.aoi = Some(aoi.into());
    store.insert(
        aoi,
        br#"{"type":"FeatureCollection","features":[]}"#.to_vec(),
    );
    assert!(
        sample_patches_with_store(store.clone(), &cfg)
            .await
            .unwrap()
            .is_empty()
    );
    cfg.labels = None;
    cfg.bbox = Some([2.0, 2.0, 3.0, 3.0]);
    store.insert(
        aoi,
        br#"{"type":"Polygon","coordinates":[[[0,0],[5,0],[5,5],[0,5],[0,0]],
            [[1,1],[1,4],[4,4],[4,1],[1,1]]]}"#
            .to_vec(),
    );
    let patches = sample_patches_with_store(store, &cfg).await.unwrap();
    assert!(patches.iter().all(|p| p.bbox != [2.0, 2.0, 3.0, 3.0]));
    assert!(patches.iter().any(|p| p.bbox == [0.0, 0.0, 1.0, 1.0]));
}

#[tokio::test]
async fn filter_actually_filters_catalog_scenes_and_rejects_unknown_property() {
    let store = MemoryByteStore::new();
    store.insert("mem://catalog.parquet", build_test_catalog_geoparquet());

    let base_cfg = SampleConfig {
        catalog: "mem://catalog.parquet".into(),
        patch_size: 64,
        resolution: 100.0,
        stride: 64,
        crs: "EPSG:32610".into(),
        ..Default::default()
    };

    let all_patches = sample_patches_with_store(store.clone(), &base_cfg)
        .await
        .unwrap();
    assert!(
        all_patches
            .iter()
            .any(|p| p.scene_ids.iter().any(|s| s == "scene-cloudy")),
        "unfiltered catalog must include scene-cloudy"
    );

    let filtered_cfg = SampleConfig {
        filter: Some("cloud_cover < 20".into()),
        ..base_cfg.clone()
    };
    let filtered = sample_patches_with_store(store.clone(), &filtered_cfg)
        .await
        .unwrap();
    assert!(
        !filtered.is_empty(),
        "filtered catalog must keep scene-clear"
    );
    for p in &filtered {
        assert!(
            p.scene_ids.iter().all(|s| s == "scene-clear"),
            "filtered patches must only contain scene-clear, got {:?}",
            p.scene_ids
        );
    }

    let bad_cfg = SampleConfig {
        filter: Some("nonexistent_prop = 'foo'".into()),
        ..base_cfg
    };
    let err = sample_patches_with_store(store, &bad_cfg)
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains("nonexistent_prop"),
        "expected clear error for unknown property, got: {err}"
    );
}

#[test]
fn resolve_target_epsg_handles_auto_utm_explicit_and_errors() {
    assert_eq!(
        resolve_target_epsg("auto-utm", -122.4, 37.8).unwrap(),
        32610
    );
    assert_eq!(resolve_target_epsg("UTM", 151.2, -33.9).unwrap(), 32756);
    assert_eq!(resolve_target_epsg("EPSG:32610", 0.0, 0.0).unwrap(), 32610);
    assert_eq!(resolve_target_epsg("epsg:4326", 0.0, 0.0).unwrap(), 4326);
    assert_eq!(resolve_target_epsg("3857", 0.0, 0.0).unwrap(), 3857);
    assert!(resolve_target_epsg("not-a-crs", 0.0, 0.0).is_err());
}

#[tokio::test]
async fn sample_patches_rejects_invalid_config_parameters() {
    let store = MemoryByteStore::new();
    for bad in [
        SampleConfig {
            catalog: "mem://c.tif".into(),
            patch_size: 0,
            stride: 16,
            resolution: 10.0,
            ..Default::default()
        },
        SampleConfig {
            catalog: "mem://c.tif".into(),
            patch_size: 16,
            stride: 0,
            resolution: 10.0,
            ..Default::default()
        },
        SampleConfig {
            catalog: "mem://c.tif".into(),
            patch_size: 16,
            stride: 16,
            resolution: 0.0,
            ..Default::default()
        },
        SampleConfig {
            catalog: "mem://c.tif".into(),
            patch_size: 16,
            stride: 16,
            resolution: -5.0,
            ..Default::default()
        },
        SampleConfig {
            catalog: "mem://c.tif".into(),
            patch_size: 16,
            stride: 16,
            resolution: f64::NAN,
            ..Default::default()
        },
        SampleConfig {
            catalog: "mem://c.tif".into(),
            patch_size: 16,
            stride: 16,
            resolution: 10.0,
            filter: Some("((( invalid cql2".into()),
            ..Default::default()
        },
    ] {
        assert!(
            sample_patches_with_store(store.clone(), &bad)
                .await
                .is_err()
        );
    }
}

#[tokio::test]
async fn sample_patches_generates_snapped_overlapping_morton_ordered_windows() {
    use crate::tensor::f32_slice_to_le_bytes;
    use cogzilla_tiff::geotiff::{
        GeoTiffGridSpec, GeoTiffWriteOptions, write_geotiff_typed_f32_chw_with_options,
    };
    use cogzilla_tiler::SampleType;

    // Tiny 32x32 1-band F32 GeoTIFF in EPSG:32610 @ 10m resolution (320m x 320m).
    let vals = vec![1.0f32; 32 * 32];
    let raw = f32_slice_to_le_bytes(&vals);
    let cog_bytes = write_geotiff_typed_f32_chw_with_options(
        &raw,
        SampleType::Float32,
        None,
        None,
        |v| v,
        GeoTiffGridSpec {
            width: 32,
            height: 32,
            bbox: [500_000.0, 4_199_680.0, 500_320.0, 4_200_000.0],
            epsg: 32610,
            return_mask: false,
            options: GeoTiffWriteOptions {
                compression: cogzilla_tiler::Compression::Deflate,
                tile_size: Some(16),
                overviews: false,
                ..Default::default()
            },
        },
    )
    .to_vec();

    let store = MemoryByteStore::new();
    store.insert("mem://tiny.tif", cog_bytes);

    // Stride 8 with patch_size 16 produces overlapping 16x16 windows snapped to 10m grid.
    let cfg = SampleConfig {
        catalog: "mem://tiny.tif".into(),
        patch_size: 16,
        resolution: 10.0,
        stride: 8,
        crs: "EPSG:32610".into(),
        ..Default::default()
    };
    let patches = sample_patches_with_store(store.clone(), &cfg)
        .await
        .unwrap();
    assert!(
        patches.len() >= 4,
        "expected overlapping windows, got {}",
        patches.len()
    );

    // Verify snapping, dimensions, sequential patch IDs, and strictly non-decreasing Morton keys.
    let mut prev_key = None;
    for (i, p) in patches.iter().enumerate() {
        assert_eq!(p.patch_id, format!("patch_{i:06}"));
        assert_eq!(p.epsg, 32610);
        assert_eq!((p.width, p.height), (16, 16));
        assert_eq!(p.affine[0], 10.0);
        assert_eq!(p.affine[4], -10.0);
        assert_eq!((p.affine[2] % 10.0).abs(), 0.0);
        assert_eq!((p.affine[5] % 10.0).abs(), 0.0);
        let g_col = (p.affine[2] / 10.0).round() as i64;
        let g_row = (p.affine[5] / 10.0).round() as i64;
        let key = patch_morton_key(p.epsg, stable_scene_hash(&p.scene_ids[0]), g_col, g_row);
        if let Some(pk) = prev_key {
            assert!(key >= pk, "Morton key out of order at patch {i}");
        }
        prev_key = Some(key);
    }

    // Deterministic subsampling with max_patches + seed.
    let sub_cfg = SampleConfig {
        max_patches: Some(3),
        seed: 99,
        ..cfg.clone()
    };
    let sub_a = sample_patches_with_store(store.clone(), &sub_cfg)
        .await
        .unwrap();
    let sub_b = sample_patches_with_store(store.clone(), &sub_cfg)
        .await
        .unwrap();
    assert_eq!(sub_a.len(), 3);
    assert_eq!(sub_a, sub_b);

    // Direct COG CQL2 filter on unavailable property is rejected.
    let bad_filter_cfg = SampleConfig {
        filter: Some("cloud_cover < 10".into()),
        ..cfg
    };
    assert!(
        sample_patches_with_store(store, &bad_filter_cfg)
            .await
            .is_err()
    );
}

#[tokio::test]
async fn sample_patches_aoi_and_positive_fraction_filtering() {
    let store = MemoryByteStore::new();
    store.insert("mem://catalog.parquet", build_test_catalog_geoparquet());

    // AOI covering only the clear scene (-122.50..-122.49, 37.70..37.71).
    let aoi_geojson = r#"{
            "type": "FeatureCollection",
            "features": [{
                "type": "Feature",
                "properties": {},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[
                        [-122.50, 37.70], [-122.49, 37.70],
                        [-122.49, 37.71], [-122.50, 37.71],
                        [-122.50, 37.70]
                    ]]
                }
            }]
        }"#;
    store.insert("mem://aoi.geojson", aoi_geojson.as_bytes().to_vec());

    // Label polygon covering the same AOI so positive fraction > 0.1 passes,
    // while requiring min_positive_fraction = 1.0 filters out edge patches.
    let cfg = SampleConfig {
        catalog: "mem://catalog.parquet".into(),
        aoi: Some("mem://aoi.geojson".into()),
        labels: Some("mem://aoi.geojson".into()),
        min_positive_fraction: Some(0.1),
        patch_size: 32,
        resolution: 20.0,
        stride: 32,
        crs: "EPSG:32610".into(),
        ..Default::default()
    };
    let patches = sample_patches_with_store(store.clone(), &cfg)
        .await
        .unwrap();
    assert!(!patches.is_empty());
    for p in &patches {
        assert!(p.scene_ids.iter().all(|s| s == "scene-clear"));
    }

    let strict_cfg = SampleConfig {
        min_positive_fraction: Some(1.0),
        ..cfg
    };
    let strict_patches = sample_patches_with_store(store.clone(), &strict_cfg)
        .await
        .unwrap();
    assert!(
        strict_patches.len() < patches.len(),
        "min_positive_fraction=1.0 should filter out partial edge patches ({} vs {})",
        strict_patches.len(),
        patches.len()
    );

    // Degenerate point bbox projection helper handles zero-area bboxes without error.
    let utm = CrsModel::from_epsg(32610).unwrap();
    let pt_wgs = bbox_to_wgs84(&utm, [500_000.0, 4_200_000.0, 500_000.0, 4_200_000.0]).unwrap();
    assert!((pt_wgs[0] - pt_wgs[2]).abs() < 1e-12);
    assert!((pt_wgs[1] - pt_wgs[3]).abs() < 1e-12);
}

#[tokio::test]
async fn read_catalog_scenes_recovers_null_bbox_row_from_wkb_geometry() {
    use cogzilla_catalog::parquet_fixture::writer::{
        ParquetWriterOptions, WriteColumn, WriteColumnData, write_parquet,
    };

    // Build a WKB Polygon covering [-122.50, 37.70, -122.49, 37.71].
    let mut wkb = Vec::new();
    wkb.push(1u8); // little-endian
    wkb.extend_from_slice(&3u32.to_le_bytes()); // Polygon
    wkb.extend_from_slice(&1u32.to_le_bytes()); // 1 ring
    wkb.extend_from_slice(&5u32.to_le_bytes()); // 5 vertices
    for [x, y] in [
        [-122.50f64, 37.70],
        [-122.49, 37.70],
        [-122.49, 37.71],
        [-122.50, 37.71],
        [-122.50, 37.70],
    ] {
        wkb.extend_from_slice(&x.to_le_bytes());
        wkb.extend_from_slice(&y.to_le_bytes());
    }

    // Row 0: distant non-null bbox [100.0, 10.0, 101.0, 11.0].
    // Row 1: NULL bbox, but valid WKB intersecting the query bbox.
    let cols = vec![
        WriteColumn {
            name: "id".into(),
            nullable: false,
            data: WriteColumnData::Utf8(vec![
                Some("scene-distant".into()),
                Some("scene-null-bbox-matching-wkb".into()),
            ]),
        },
        WriteColumn {
            name: "xmin".into(),
            nullable: true,
            data: WriteColumnData::Float64(vec![Some(100.0), None]),
        },
        WriteColumn {
            name: "ymin".into(),
            nullable: true,
            data: WriteColumnData::Float64(vec![Some(10.0), None]),
        },
        WriteColumn {
            name: "xmax".into(),
            nullable: true,
            data: WriteColumnData::Float64(vec![Some(101.0), None]),
        },
        WriteColumn {
            name: "ymax".into(),
            nullable: true,
            data: WriteColumnData::Float64(vec![Some(11.0), None]),
        },
        WriteColumn {
            name: "geometry".into(),
            nullable: true,
            data: WriteColumnData::Binary(vec![None, Some(wkb)]),
        },
    ];
    let geo_meta = serde_json::json!({
        "version": "1.1.0",
        "primary_column": "geometry",
        "columns": {
            "geometry": {
                "encoding": "WKB",
                "covering": {
                    "bbox": {
                        "xmin": ["xmin"],
                        "ymin": ["ymin"],
                        "xmax": ["xmax"],
                        "ymax": ["ymax"]
                    }
                }
            }
        }
    })
    .to_string();
    let mut opts = ParquetWriterOptions::default();
    opts.key_value_metadata.insert("geo".into(), geo_meta);
    let pq_bytes = write_parquet(&cols, &opts).unwrap();

    let store = MemoryByteStore::new();
    store.insert("mem://partly_null.parquet", pq_bytes);

    let query_bbox = [-122.50, 37.70, -122.49, 37.71];
    let scenes =
        query_geoparquet_extents(&store, "mem://partly_null.parquet", Some(query_bbox), None)
            .await
            .unwrap();
    assert_eq!(scenes.len(), 1);
    assert_eq!(scenes[0].id, "scene-null-bbox-matching-wkb");
    assert_eq!(scenes[0].bbox, query_bbox);

    // Also run through full sample_patches_with_store to verify end-to-end ML selection.
    let cfg = SampleConfig {
        catalog: "mem://partly_null.parquet".into(),
        bbox: Some(query_bbox),
        patch_size: 32,
        resolution: 50.0,
        stride: 32,
        crs: "EPSG:32610".into(),
        ..Default::default()
    };
    let patches = sample_patches_with_store(store, &cfg).await.unwrap();
    assert!(!patches.is_empty());
    assert!(
        patches
            .iter()
            .all(|p| p.scene_ids == vec!["scene-null-bbox-matching-wkb".to_string()])
    );
}
