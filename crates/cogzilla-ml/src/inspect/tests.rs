use super::*;
use cogzilla_catalog::parquet_fixture::writer::{
    GeoParquetSpec, ParquetWriterOptions, WriteColumn, WriteColumnData, encode_wkb_bbox_polygon,
    write_geoparquet,
};
use cogzilla_tiler::MemoryByteStore;

#[test]
fn format_inspect_human_reads_zarr_time_steps_from_nested_info() {
    let v_nested = json!({
        "kind": "zarr",
        "uri": "mem://cube.zarr",
        "width": 128,
        "height": 64,
        "info": {
            "time_steps": 12
        }
    });
    let s1 = format_inspect_human(&v_nested);
    assert!(s1.contains("time_steps=12"), "unexpected output: {s1}");

    let v_dims = json!({
        "kind": "zarr",
        "uri": "mem://cube.zarr",
        "width": 128,
        "height": 64,
        "info": {
            "non_spatial_dimensions": [
                { "axis": 0, "name": "time", "size": 24 }
            ]
        }
    });
    let s2 = format_inspect_human(&v_dims);
    assert!(s2.contains("time_steps=24"), "unexpected output: {s2}");
}

#[tokio::test]
async fn inspect_parquet_temporal_span_compares_i64_numerically() {
    let bb = [-122.5, 37.7, -122.4, 37.8];
    // Two row groups (max_row_group_rows = 1) with values 9 and 100:
    // lexicographic string comparison would wrongly say min="100", max="9".
    let cols = vec![
        WriteColumn::required("datetime", WriteColumnData::Int64(vec![Some(9), Some(100)])),
        WriteColumn::required("bbox", WriteColumnData::BboxStruct(vec![bb, bb])),
        WriteColumn::required(
            "geometry",
            WriteColumnData::Binary(vec![
                Some(encode_wkb_bbox_polygon(bb)),
                Some(encode_wkb_bbox_polygon(bb)),
            ]),
        ),
    ];
    let geo = GeoParquetSpec::default()
        .with_geometry_types(["Polygon"])
        .with_bbox(bb);
    let opts = ParquetWriterOptions {
        row_group_size: 1,
        ..Default::default()
    };
    let parquet_bytes = write_geoparquet(&cols, &geo, opts).unwrap();

    let store = MemoryByteStore::new();
    store.insert("mem://ts.parquet", parquet_bytes);
    let val = inspect_uri_with_store(store, "mem://ts.parquet", &InspectOptions::default())
        .await
        .unwrap();
    assert_eq!(val["temporal_span"], json!(["9", "100"]));
}

#[tokio::test]
async fn inspect_surfaces_stac_item_errors_instead_of_falling_through_to_cog() {
    let store = MemoryByteStore::new();
    store.insert("mem://broken_item.json", b"{not valid json".to_vec());
    let err = inspect_uri_with_store(store, "mem://broken_item.json", &InspectOptions::default())
        .await
        .unwrap_err();
    assert!(
        matches!(err, MlError::Json(_)),
        "expected JSON error from inspect_stac_item, got: {err:?}"
    );
}

#[test]
fn is_zarr_uri_detects_all_zarr_conventions() {
    for z in [
        "s3://bucket/cube.zarr",
        "s3://bucket/cube.zarr/",
        "mem://cube/zarr.json",
        "mem://cube/.zmetadata",
        "mem://cube/.zgroup",
        "mem://cube/.zarray",
        "s3://bucket/cube.zarr/temperature",
    ] {
        assert!(is_zarr_uri(z), "expected zarr URI: {z}");
    }
    for non_z in [
        "scene.tif",
        "catalog.parquet",
        "item.json",
        "s3://bucket/notzarr/file.tif",
    ] {
        assert!(!is_zarr_uri(non_z), "unexpected zarr URI: {non_z}");
    }
}

#[tokio::test]
async fn inspect_temp_geotiff_on_disk_reports_exact_metadata_and_cleans_up() {
    use cogzilla_tiff::geotiff::{
        BigTiffMode, GeoTiffLayout, GeoTiffPhotometric, GeoTiffSample, GeoTiffSpec,
        GeoTiffWriteOptions, write_geotiff_tiled_with_options,
    };
    use cogzilla_tiler::CogStore;

    struct TempFileGuard(std::path::PathBuf);
    impl Drop for TempFileGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    let path = std::env::temp_dir().join(format!(
        "cogzilla_ml_inspect_fixture_{}.tif",
        std::process::id()
    ));
    let guard = TempFileGuard(path.clone());

    // 2-band 16x16 tiled GeoTIFF in EPSG:32610 @ 10m with explicit nodata=-9999.0
    let spec = GeoTiffSpec {
        width: 16,
        height: 16,
        bands: 2,
        sample: GeoTiffSample::F32,
        sample_format_tag: true,
        layout: GeoTiffLayout::Planar,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &[0],
        nodata: Some("-9999"),
        bbox: [500_000.0, 4_199_840.0, 500_160.0, 4_200_000.0],
        epsg: 32610,
    };
    let opts = GeoTiffWriteOptions {
        compression: cogzilla_tiler::Compression::Deflate,
        predictor: None,
        tile_size: Some(16),
        overviews: false,
        zstd_level: 3,
        bigtiff: BigTiffMode::Auto,
    };
    let tif_bytes = write_geotiff_tiled_with_options(&spec, opts, |_tx, _ty, band, dst| {
        let val = if band == 0 { 12.5f32 } else { 42.0f32 }.to_le_bytes();
        for chunk in dst.chunks_exact_mut(4) {
            chunk.copy_from_slice(&val);
        }
    });
    std::fs::write(&guard.0, &tif_bytes).unwrap();

    let uri = guard.0.to_string_lossy().to_string();
    let store = CogStore::new(4 * 1024 * 1024);
    let val = inspect_uri_with_store(store, &uri, &InspectOptions::default())
        .await
        .unwrap();

    assert_eq!(val["kind"], "cog");
    assert_eq!(val["crs"]["epsg"], 32610);
    assert_eq!(val["crs"]["code"], "EPSG:32610");
    assert_eq!(val["width"], 16);
    assert_eq!(val["height"], 16);
    assert_eq!(val["bands"], 2);
    assert_eq!(val["dtype"], "float32");
    assert_eq!(val["nodata"], -9999.0);
    assert_eq!(val["resolution"], json!([10.0, 10.0]));
    assert_eq!(val["is_cog_tiled"], true);
    assert_eq!(val["overview_count"], 0);

    let human = format_inspect_human(&val);
    assert!(human.contains("Kind:    cog"), "got:\n{human}");
    assert!(human.contains("CRS:     EPSG:32610"), "got:\n{human}");
    assert!(
        human.contains("Shape:   2 x 16 x 16 (float32)"),
        "got:\n{human}"
    );
}

#[tokio::test]
async fn inspect_valid_and_non_stac_json_and_human_formatting() {
    let store = MemoryByteStore::new();
    let stac_item = json!({
        "type": "Feature",
        "stac_version": "1.0.0",
        "id": "S2A_TILE_01",
        "collection": "sentinel-2-l2a",
        "bbox": [-122.5, 37.7, -122.4, 37.8],
        "properties": { "datetime": "2024-06-01T18:00:00Z" },
        "assets": {
            "B04": { "href": "s3://bucket/B04.tif" },
            "B08": { "href": "s3://bucket/B08.tif" }
        }
    });
    store.insert("mem://item.json", serde_json::to_vec(&stac_item).unwrap());
    let val = inspect_uri_with_store(store.clone(), "mem://item.json", &InspectOptions::default())
        .await
        .unwrap();
    assert_eq!(val["kind"], "stac_item");
    assert_eq!(val["id"], "S2A_TILE_01");
    assert_eq!(val["collection"], "sentinel-2-l2a");
    assert_eq!(val["datetime"], "2024-06-01T18:00:00Z");
    let keys = val["asset_keys"].as_array().unwrap();
    assert_eq!(keys.len(), 2);

    let human = format_inspect_human(&val);
    assert!(human.contains("Kind:    stac_item"));
    assert!(human.contains("S2A_TILE_01"));

    // Valid JSON that is not a STAC Item must return InvalidArgument.
    store.insert("mem://plain.json", br#"{"hello":"world"}"#.to_vec());
    let err = inspect_uri_with_store(store, "mem://plain.json", &InspectOptions::default())
        .await
        .unwrap_err();
    assert!(matches!(err, MlError::InvalidArgument(_)), "got: {err:?}");
}

#[tokio::test]
async fn inspect_resolution_includes_rotation_and_shear_3183() {
    use cogzilla_tiff::geotiff::{
        GeoTiffLayout, GeoTiffPhotometric, GeoTiffSample, GeoTiffSpec, GeoTiffWriteOptions,
        try_write_geotiff_affine_with_options,
    };

    let spec = GeoTiffSpec {
        width: 2,
        height: 2,
        bands: 1,
        sample: GeoTiffSample::U8,
        sample_format_tag: false,
        layout: GeoTiffLayout::Chunky,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &[],
        nodata: None,
        bbox: [0.0, 0.0, 2.0, 2.0],
        epsg: 3857,
    };
    let store = MemoryByteStore::new();
    // ((a, b, d, e), Rasterio 1.5.2 `src.res`)
    for (i, ([a, b, d, e], expected)) in [
        ([0.0, 10.0, 10.0, 0.0], [10.0, 10.0]),
        ([3.0, 4.0, 4.0, -3.0], [5.0, 5.0]),
        ([3.0, 0.0, 4.0, 5.0], [5.0, 5.0]),
        ([3.0, 5.0, 4.0, 12.0], [5.0, 13.0]),
    ]
    .into_iter()
    .enumerate()
    {
        let bytes = try_write_geotiff_affine_with_options(
            &spec,
            [a, b, 0.0, d, e, 0.0],
            GeoTiffWriteOptions::default(),
            |dst| dst.extend_from_slice(&[1; 4]),
        )
        .unwrap();
        let uri = format!("mem://rotated_{i}.tif");
        store.insert(uri.as_str(), bytes.to_vec());
        let val = inspect_uri_with_store(store.clone(), &uri, &InspectOptions::default())
            .await
            .unwrap();
        assert_eq!(val["resolution"], json!(expected), "{a} {b} {d} {e}");
    }
}
