use super::*;
#[cfg(feature = "mosaic")]
use crate::test_support::scene_entry;
use std::sync::Arc;

#[tokio::test]
async fn polygon_stats_preserves_native_cell_coverage() {
    let store = cogzilla_io::MemoryByteStore::new();
    let tif = cogzilla_tiff::fixture::GeoTiffBuilder::new(2, 2)
        .bounds([0., 0., 2., 2.])
        .build_u8_planes(&[vec![1, 7, 1, 7]]);
    store.insert("mem://test/cells.tif", tif);
    #[cfg(feature = "stac")]
    store.insert(
        "mem://test/item.json",
        serde_json::json!({
            "type":"Feature","id":"cells","bbox":[0,0,2,2],
            "assets":{"data":{"href":"./cells.tif","type":"image/tiff; application=geotiff"}}
        })
        .to_string()
        .into_bytes(),
    );
    let ctx = Arc::new(crate::TilerContext::new(store, 4 * 1024 * 1024));
    let cog = ctx.open_cog("mem://test/cells.tif").await.unwrap();
    check_cells(&crate::CogReader::from_opened(ctx.clone(), cog)).await;
    #[cfg(feature = "stac")]
    {
        let reader = crate::stac::StacReader::open(
            ctx.clone(),
            "mem://test/item.json",
            &["data".into()],
            None,
            None,
        )
        .await
        .unwrap();
        check_cells(&reader).await;
    }
    #[cfg(feature = "mosaic")]
    {
        use cogzilla_catalog::{InMemoryCatalog, wgs84_bbox_to_3857};
        let catalog = Arc::new(InMemoryCatalog::new(vec![scene_entry(
            "mem://test/cells.tif",
            wgs84_bbox_to_3857([0., 0., 2., 2.]),
            1,
        )]));
        check_cells(&crate::MosaicReader::new(
            ctx,
            catalog,
            crate::MosaicQuery::default(),
        ))
        .await;
    }
}

#[cfg(feature = "zarr")]
#[tokio::test]
async fn polygon_stats_zarr_native_cell_coverage() {
    use serde_json::json;
    let store = cogzilla_io::MemoryByteStore::new();
    let fixture = cogzilla_zarr::fixture::ZarrFixtureBuilder::v2()
        .consolidated(true)
        .lat_lon_f64(&[1.5, 0.5], &[0.5, 1.5])
        .array_meta(
            "cells",
            &[2, 2],
            &[2, 2],
            "|u1",
            &["y", "x"],
            json!(0),
            json!({}),
        )
        .chunk("cells", &[0, 0], vec![1, 7, 1, 7]);
    for (key, bytes) in fixture.build_files() {
        store.insert(format!("mem://test.zarr/{key}"), bytes);
    }
    let reader = crate::ZarrReader::open(
        &store,
        &Arc::new(crate::ZarrCaches::new()),
        crate::gpu::GpuSlot::none(),
        None,
        "mem://test.zarr",
        Some("cells"),
        None,
        &crate::ZarrOpenOpts::default(),
    )
    .await
    .unwrap();
    check_cells(&reader).await;
}

async fn check_cells(reader: &impl DatasetReader) {
    for (x, expected) in [(1.25, [2.5, 5.5, 2.2]), (2., [4., 16., 4.])] {
        let zone =
            serde_json::json!({"type":"Polygon","coordinates":[[[0,0],[x,0],[x,2],[0,2],[0,0]]]});
        let (mask, bbox) = PolygonMask::from_geojson(&zone).unwrap();
        for cap in [0, 1024] {
            let stats = compute_dataset_polygon_stats(
                reader,
                &mask,
                bbox,
                cap,
                &ReadOpts::default(),
                &StatsOptions::default(),
            )
            .await
            .unwrap();
            for (key, value) in ["count", "sum", "mean"].into_iter().zip(expected) {
                assert!(
                    (stats["b1"][key].as_f64().unwrap() - value).abs() < 1e-6,
                    "{key} {x} {cap}: {stats}"
                );
            }
        }
    }
    let (mask, bbox) = PolygonMask::from_geojson(&serde_json::json!({
        "type":"Polygon","coordinates":[[[3,0],[5,0],[5,2],[3,2],[3,0]]]
    }))
    .unwrap();
    for exact in [true, false] {
        let stats = compute_dataset_polygon_stats_with_mode(
            reader,
            &mask,
            bbox,
            1024,
            &ReadOpts::default(),
            &StatsOptions::default(),
            exact,
        )
        .await
        .unwrap();
        assert_eq!(stats["b1"]["count"].as_f64(), Some(0.));
        assert_eq!(stats["b1"]["sum"].as_f64(), Some(0.));
        assert!(stats["b1"]["mean"].is_null());
    }
}

#[test]
fn polygon_grid_snaps_to_offset_origin_before_capping() {
    let source = GeoBox::from_bbox([0.25, 0.5, 8.25, 4.5], CrsModel::WGS84, 8, 4).unwrap();
    let (mask, _) = PolygonMask::from_geojson(&serde_json::json!({
        "type":"Polygon","coordinates":[[[1.5,1.6],[5,1.6],[5,3.4],[1.5,3.4],[1.5,1.6]]]
    }))
    .unwrap();
    for (cap, dims) in [(1024, (4, 2)), (2, (2, 1)), (1, (1, 1))] {
        let grid = polygon_grid(source.clone(), &mask, cap).unwrap().unwrap();
        assert_eq!(grid.bounds(), [1.25, 1.5, 5.25, 3.5]);
        assert_eq!((grid.width, grid.height), dims);
    }
}

#[cfg(all(feature = "mosaic", feature = "zones"))]
#[tokio::test]
async fn polygon_stats_sparse_mosaic_preserves_empty_zone() {
    use serde_json::json;
    let store = cogzilla_io::MemoryByteStore::new();
    let tif = cogzilla_tiff::fixture::GeoTiffBuilder::new(2, 2)
        .bounds([10., 10., 12., 12.])
        .build_u8_planes(&[vec![7; 4], vec![3; 4]]);
    store.insert("mem://test/cells.tif", tif);
    // Quadkey 1 covers the northeast quadrant only.
    let catalog = cogzilla_catalog::MosaicJsonCatalog::from_json_str(
        r#"{"mosaicjson":"0.0.3","version":"1.0.0","minzoom":1,"maxzoom":4,"quadkey_zoom":1,"tiles":{"1":["mem://test/cells.tif"]}}"#,
    ).unwrap();
    let zone = |x: i32| {
        json!({
            "type":"Feature","properties":{},
            "geometry":{"type":"Polygon","coordinates":[[[x,10],[x+2,10],[x+2,12],[x,12],[x,10]]]}
        })
    };
    let zones = json!({"type":"FeatureCollection","features":[zone(10),zone(-12)]});
    let ctx = Arc::new(crate::TilerContext::new(store, 4 * 1024 * 1024));
    let reader = Arc::new(crate::MosaicReader::new(
        ctx,
        Arc::new(catalog),
        crate::MosaicQuery::default(),
    ));
    for (cap, bands) in [
        (1024, crate::BandSelection::All),
        (0, crate::BandSelection::All),
        (1024, crate::BandSelection::Indices(vec![1, 2])),
        (0, crate::BandSelection::Indices(vec![1, 2])),
    ] {
        for exact in [true, false] {
            let features = cogzilla_catalog::zones::geojson_value_to_zone_features(&zones).unwrap();
            let mosaic = reader.clone();
            let bands = bands.clone();
            let compute = Arc::new(move |mask: Arc<PolygonMask>, bbox| {
                let mosaic = mosaic.clone();
                let bands = bands.clone();
                async move {
                    let stats = compute_dataset_polygon_stats_with_mode(
                        mosaic.as_ref(),
                        &mask,
                        bbox,
                        cap,
                        &ReadOpts {
                            bands,
                            ..Default::default()
                        },
                        &StatsOptions::default(),
                        exact,
                    )
                    .await?;
                    Ok((stats, Vec::new()))
                }
            });
            let (records, _) =
                crate::zonal_ext::process_zone_batch(features, None, false, 2, &compute)
                    .await
                    .unwrap();
            assert_eq!(records.len(), 2);
            assert_eq!(records[0].statistics["b1"]["mean"].as_f64(), Some(7.));
            assert_eq!(records[0].statistics["b2"]["mean"].as_f64(), Some(3.));
            for band in ["b1", "b2"] {
                let empty = &records[1].statistics[band];
                assert_eq!(empty.get("mean"), Some(&serde_json::Value::Null), "{empty}");
                assert_eq!(empty["count"].as_f64(), Some(0.));
            }
        }
    }
}

#[tokio::test]
async fn polygon_stats_exact_web_mercator_fractional_cells() {
    let store = cogzilla_io::MemoryByteStore::new();
    let crs = CrsModel::from_epsg(3857).unwrap();
    let (west, south) = crs.from_lonlat_deg_raw(10., 50.);
    let (east, north) = crs.from_lonlat_deg_raw(12., 52.);
    let tif = cogzilla_tiff::fixture::GeoTiffBuilder::new(2, 2)
        .epsg(3857)
        .bounds([west, south, east, north])
        .build_u8_planes(&[vec![1, 7, 1, 7]]);
    store.insert("mem://test/mercator.tif", tif);
    let ctx = Arc::new(crate::TilerContext::new(store, 4 * 1024 * 1024));
    let cog = ctx.open_cog("mem://test/mercator.tif").await.unwrap();
    let reader = crate::CogReader::from_opened(ctx, cog);
    let zone = serde_json::json!({"type":"Polygon","coordinates":[[[10,50],[11.25,50],[11.25,51.5],[10,51.5],[10,50]]]});
    let (mask, bbox) = PolygonMask::from_geojson(&zone).unwrap();
    let stats = compute_dataset_polygon_stats(
        &reader,
        &mask,
        bbox,
        1024,
        &ReadOpts::default(),
        &StatsOptions {
            area_weighted: false,
            ..Default::default()
        },
    )
    .await
    .unwrap();
    // The zone spans 1.25 columns, but its height in Mercator differs from 1.5 rows.
    let (_, top) = crs.from_lonlat_deg_raw(10., 51.5);
    let rows = 2. * (top - south) / (north - south);
    for (key, expected) in [("count", 1.25 * rows), ("sum", 2.75 * rows), ("mean", 2.2)] {
        assert!(
            (stats["b1"][key].as_f64().unwrap() - expected).abs() < 1e-6,
            "{stats}"
        );
    }
}

#[tokio::test]
async fn polygon_stats_clips_native_window_and_preserves_rotation() {
    use cogzilla_tiff::geotiff::{GeoTiffGridSpec, write_geotiff_typed_f64_affine_with_options};
    use serde_json::json;

    let step = 1. / 1024.;
    for (affine, bounds, corners) in [
        (
            [step, 0., 10., 0., -step, 12.],
            [10., 12. - 2. * step, 10. + 2. * step, 12.],
            json!([
                [10, 11.998046875],
                [14, 11.998046875],
                [14, 12],
                [10, 12],
                [10, 11.998046875]
            ]),
        ),
        (
            [1., 0.5, 10., 0.5, -1., 12.],
            [10., 10., 13., 13.],
            json!([[12, 13], [13, 11], [11, 10], [10, 12], [12, 13]]),
        ),
    ] {
        let store = cogzilla_io::MemoryByteStore::new();
        let tif = write_geotiff_typed_f64_affine_with_options(
            &[1., 7., 1., 7.],
            1,
            cogzilla_raster::SampleType::Int16,
            None,
            GeoTiffGridSpec::uncompressed(2, 2, bounds, 4326, false),
            Some(affine),
        );
        store.insert("mem://test/cells.tif", tif);
        let (mask, bbox) = PolygonMask::from_geojson(&json!({
            "type":"Polygon","coordinates":[corners]
        }))
        .unwrap();
        let ctx = Arc::new(crate::TilerContext::new(store, 4 * 1024 * 1024));
        let reader = crate::CogReader::open(ctx, "mem://test/cells.tif")
            .await
            .unwrap();
        let source = reference_grid(reader.try_info().unwrap()).unwrap().unwrap();
        for cap in [0, 1024, 2048] {
            assert_eq!(
                polygon_grid(source.clone(), &mask, cap).unwrap().unwrap(),
                source
            );
            let stats = compute_dataset_polygon_stats(
                &reader,
                &mask,
                bbox,
                cap,
                &ReadOpts {
                    resample: cogzilla_kernel::ResampleMode::Nearest,
                    ..Default::default()
                },
                &StatsOptions::default(),
            )
            .await
            .unwrap();
            let count = stats["b1"]["count"].as_f64().unwrap();
            let sum = stats["b1"]["sum"].as_f64().unwrap();
            assert!((count - 4.).abs() < 1e-12, "{stats}");
            assert!((sum - 16.).abs() < 1e-12, "{stats}");
        }
        let small = polygon_grid(source.clone(), &mask, 1).unwrap().unwrap();
        assert_eq!((small.width, small.height), (1, 1));
        assert_eq!(small.affine.forward(1., 0.), source.affine.forward(2., 0.));
        assert_eq!(small.affine.forward(0., 1.), source.affine.forward(0., 2.));
    }
}

#[cfg(feature = "mosaic")]
#[tokio::test]
async fn polygon_stats_mosaic_clips_to_both_adjacent_scenes() {
    use cogzilla_catalog::{InMemoryCatalog, wgs84_bbox_to_3857};
    let store = cogzilla_io::MemoryByteStore::new();
    let mut scenes = Vec::new();
    for (x, value) in [(10., 1), (12., 7)] {
        let bounds = [x, 10., x + 2., 12.];
        let uri = format!("mem://test/{x}.tif");
        store.insert(
            &uri,
            cogzilla_tiff::fixture::GeoTiffBuilder::new(2, 2)
                .bounds(bounds)
                .build_u8_planes(&[vec![value; 4]]),
        );
        scenes.push(scene_entry(uri, wgs84_bbox_to_3857(bounds), 1));
    }
    let reader = crate::MosaicReader::new(
        Arc::new(crate::TilerContext::new(store, 4 * 1024 * 1024)),
        Arc::new(InMemoryCatalog::new(scenes)),
        crate::MosaicQuery::default(),
    );
    let (mask, bbox) = PolygonMask::from_geojson(&serde_json::json!({
        "type":"Polygon","coordinates":[[[10,10],[20,10],[20,12],[10,12],[10,10]]]
    }))
    .unwrap();
    let stats = compute_dataset_polygon_stats(
        &reader,
        &mask,
        bbox,
        4,
        &ReadOpts::default(),
        &StatsOptions::default(),
    )
    .await
    .unwrap();
    assert_eq!(stats["b1"]["count"].as_f64(), Some(8.), "{stats}");
    assert_eq!(stats["b1"]["sum"].as_f64(), Some(32.), "{stats}");
}

#[cfg(feature = "mosaic")]
#[tokio::test]
async fn polygon_stats_mixed_crs_extends_first_lattice_across_union() {
    use cogzilla_catalog::{InMemoryCatalog, wgs84_bbox_to_3857};
    let store = cogzilla_io::MemoryByteStore::new();
    let mut scenes = Vec::new();
    for (x, epsg) in [(10., 3857), (12., 4326)] {
        let bounds = [x, 10., x + 2., 12.];
        let uri = format!("mem://test/{epsg}.tif");
        let bbox_3857 = wgs84_bbox_to_3857(bounds);
        store.insert(
            &uri,
            cogzilla_tiff::fixture::GeoTiffBuilder::new(2, 2)
                .epsg(epsg)
                .bounds(if epsg == 3857 { bbox_3857 } else { bounds })
                .build_u8_planes(&[vec![if epsg == 3857 { 1 } else { 7 }; 4]]),
        );
        scenes.push(scene_entry(uri, bbox_3857, 1));
    }
    store.insert(
        "mem://test/item.json",
        serde_json::json!({
            "type":"Feature","id":"mixed","bbox":[10,10,14,12],
            "assets":{"a":{"href":"./3857.tif"},"b":{"href":"./4326.tif"}}
        })
        .to_string()
        .into_bytes(),
    );
    let ctx = Arc::new(crate::TilerContext::new(store, 4 * 1024 * 1024));
    let first = crate::CogReader::open(ctx.clone(), &scenes[0].uri)
        .await
        .unwrap();
    let expected = reference_grid(first.try_info().unwrap()).unwrap().unwrap();
    assert_eq!(expected.crs, CrsModel::WEB_MERCATOR);
    let stac = crate::stac::StacReader::open(
        ctx.clone(),
        "mem://test/item.json",
        &["a".into(), "b".into()],
        None,
        None,
    )
    .await
    .unwrap();
    let mosaic = crate::MosaicReader::new(
        ctx,
        Arc::new(InMemoryCatalog::new(scenes)),
        crate::MosaicQuery::default(),
    );
    for (west, count, sum, first_count) in [(10, 8., 32., 4.), (12, 4., 28., 0.)] {
        let (mask, bbox) = PolygonMask::from_geojson(&serde_json::json!({
            "type":"Polygon","coordinates":[[[west,10],[14,10],[14,12],[west,12],[west,10]]]
        }))
        .unwrap();
        let opts = ReadOpts {
            resample: cogzilla_kernel::ResampleMode::Nearest,
            ..Default::default()
        };
        let stats_opts = StatsOptions::default();
        let m = compute_dataset_polygon_stats(&mosaic, &mask, bbox, 0, &opts, &stats_opts)
            .await
            .unwrap();
        let s = compute_dataset_polygon_stats(&stac, &mask, bbox, 0, &opts, &stats_opts)
            .await
            .unwrap();
        assert_eq!(s["b1"]["count"].as_f64(), Some(first_count), "{s}");
        assert_eq!(s["b1"]["sum"].as_f64(), Some(first_count), "{s}");
        assert_eq!(s["b2"]["count"].as_f64(), Some(4.), "{s}");
        assert_eq!(s["b2"]["sum"].as_f64(), Some(28.), "{s}");
        assert_eq!(m["b1"]["count"].as_f64(), Some(count), "{m}");
        assert_eq!(m["b1"]["sum"].as_f64(), Some(sum), "{m}");
    }
    let bounds = [10., 10., 14., 12.];
    let ortho = crate::ortho::OrthoOptions::default();
    for grid in [
        mosaic.stats_reference_grid(bounds, &ortho).await.unwrap(),
        stac.stats_reference_grid(bounds, &ortho).await.unwrap(),
    ] {
        let grid = grid.unwrap();
        assert_eq!(grid.crs, expected.crs);
        grid.window_of(&expected).unwrap();
        assert!(grid.width >= 4);
        assert!(grid.height >= 2);
    }
}

#[test]
fn polygon_grid_clips_seam_copies_before_capping() {
    let global =
        GeoBox::from_bbox([-180., -90., 180., 90.], CrsModel::WGS84, 36000, 18000).unwrap();
    for (west, east, col0, width) in [
        (170., 180., 35000, 1000),
        (-180., -170., 0, 1000),
        (170., 179.997, 35000, 1000), // Within half a pixel, still no overlap.
        (170., 181., 0, 36000),       // A real crossing touches both ends.
    ] {
        let (mask, _) = PolygonMask::from_geojson(&serde_json::json!({
            "type":"Polygon","coordinates":[[[west,0],[east,0],[east,1],[west,1],[west,0]]]
        }))
        .unwrap();
        let win = polygon_window(&global, &mask).unwrap().unwrap();
        assert_eq!((win.col0, win.width, win.height), (col0, width, 100));
    }
}

#[cfg(feature = "stac")]
#[test]
fn union_reference_grid_snaps_rotated_axes_and_rejects_invalid_extents() {
    let mut first = GeoBox::from_bbox([0., -2., 2., 0.], CrsModel::WGS84, 2, 2).unwrap();
    first.affine.b = 1.;
    first.affine.d = 1.;
    let extend = |bounds| union_reference_grid(Some(first.clone()), bounds);
    let grid = extend([-1., -2., 4., 2.]).unwrap().unwrap();
    // Both pixel axes span [-1.5, 3], requiring two cells before the old origin.
    let mut expected = first.affine;
    (expected.c, expected.f) = expected.forward(-2., -2.);
    assert_eq!(grid.affine, expected);
    assert_eq!((grid.width, grid.height), (5, 5));
    assert!(extend([f64::NAN, -2., 4., 2.]).is_err());
    let tiny = GeoBox::from_bbox([0., 0., 1., 1.], CrsModel::WGS84, 100_000_000, 1).unwrap();
    assert!(union_reference_grid(Some(tiny), [0., 0., 90., 1.]).is_err());
}

/// Wide samples reach the reducers without passing through `f32` (#3088).
#[tokio::test]
async fn polygon_stats_keep_wide_samples_exact_3088() {
    use cogzilla_raster::SampleType;
    let zone = serde_json::json!({
        "type":"Polygon","coordinates":[[[0,0],[16,0],[16,16],[0,16],[0,0]]]
    });
    let (mask, bbox) = PolygonMask::from_geojson(&zone).unwrap();
    for (kind, value) in [
        (SampleType::Float64, 16_777_217.0),
        (SampleType::Float64, 1e39),
        (SampleType::Int32, -16_777_217.0),
        (SampleType::Uint32, 4_294_967_295.0),
        (SampleType::Int64, 9_007_199_254_740_991.0),
    ] {
        let store = cogzilla_io::MemoryByteStore::new();
        store.insert(
            "mem://test/wide.tif",
            cogzilla_tiff::fixture::GeoTiffBuilder::new(16, 16)
                .bounds([0., 0., 16., 16.])
                .build_typed_f64(kind, 1, &[value; 256]),
        );
        let ctx = Arc::new(crate::TilerContext::new(store, 4 * 1024 * 1024));
        let reader = crate::CogReader::open(ctx, "mem://test/wide.tif")
            .await
            .unwrap();
        for exact in [true, false] {
            let stats = compute_dataset_polygon_stats_with_mode(
                &reader,
                &mask,
                bbox,
                0,
                &ReadOpts::default(),
                &StatsOptions::default(),
                exact,
            )
            .await
            .unwrap();
            let band = &stats["b1"];
            assert_eq!(band["count"].as_f64(), Some(256.0), "{kind:?} {exact}");
            for key in ["min", "max", "median"] {
                assert_eq!(band[key].as_f64(), Some(value), "{kind:?} {exact} {key}");
            }
            let mean = band["mean"].as_f64().unwrap();
            assert!(
                (mean / value - 1.0).abs() < 1e-14,
                "{kind:?} {exact} {mean}"
            );
        }
    }
}

/// WASM reduces every type as `f64`; narrow bands must give what native `f32` planes give (#3088).
#[test]
fn narrow_planes_reduce_alike_in_f32_and_f64_3088() {
    use crate::buffer::{RasterMask, RasterPlanes, RasterStorage};
    let zone = serde_json::json!({
        "type":"Polygon","coordinates":[[[1.3,0.4],[15.2,2.1],[12.7,15.6],[0.2,9.9],[1.3,0.4]]]
    });
    let (pm, _) = PolygonMask::from_geojson(&zone).unwrap();
    let geobox = GeoBox::from_bbox([0., 0., 16., 16.], CrsModel::WGS84, 16, 16).unwrap();
    let plane =
        |step: f32| -> Vec<f32> { (0..256).map(|i| ((i * 37) % 101) as f32 * step).collect() };
    // Pixel 100 is masked; its fraction must not reach the bins.
    let mut masked_fraction = plane(1.0);
    masked_fraction[100] = 0.5;
    let float32 = |planes: &[&[f32]]| RasterPlanes::from_f32_planes(planes);
    let cases = [
        ("whole", 1, float32(&[&plane(1.0)])),
        ("fractional", 1, float32(&[&plane(0.1)])),
        ("masked fraction", 1, float32(&[&masked_fraction])),
        (
            "mixed",
            3,
            float32(&[&plane(1.0), &plane(0.1), &masked_fraction]),
        ),
        (
            "integer",
            1,
            RasterPlanes::U8(plane(1.0).iter().map(|&v| v as u8).collect()),
        ),
    ];
    let categories = |values: Vec<f64>| StatsOptions {
        categorical: true,
        categories: Some(values),
        ..StatsOptions::default()
    };
    // The edges of seven bins over 0 to 100 differ between `f32` and `f64`.
    let bins = |hist_dtype| StatsOptions {
        histogram_bins: 7,
        hist_dtype,
        ..StatsOptions::default()
    };
    let requests = [
        bins(None),
        bins(Some(HistDtype::Float64)),
        categories(vec![0.1]),
        categories(vec![37.0, 0.1, 1e39]),
    ];
    for (name, bands, planes) in cases {
        let buf = || {
            let mut alpha = vec![255; 256];
            alpha[100] = 0;
            RasterBuffer::try_new(
                geobox.clone(),
                RasterStorage::ContiguousChw {
                    bands,
                    data: planes.clone(),
                },
                RasterMask::AlphaU8(alpha),
                Vec::new(),
            )
            .unwrap()
        };
        for (exact, opts) in [true, false]
            .into_iter()
            .flat_map(|exact| requests.iter().map(move |opts| (exact, opts)))
        {
            let lease = cogzilla_rt::WorkingMemoryLease::inert;
            let zone = || ZoneOnGrid {
                geobox: &geobox,
                pm: &pm,
                opts: opts.clone(),
                exact,
            };
            let narrow = zone()
                .stats(
                    buf(),
                    lease(),
                    RasterBuffer::band_to_f32,
                    f32::NAN,
                    |_| None,
                    cogzilla_zonal::compute_f32_band_stats,
                )
                .unwrap();
            let wide = zone().stats_f64(buf(), lease(), true).unwrap();
            assert_eq!(narrow, wide, "{name} {exact} {opts:?}");
            if name == "fractional" && opts.categories == Some(vec![0.1]) {
                // `plane(0.1)` holds one `0.1_f32`, at pixel 71.
                let count = &wide["b1"]["histogram"][0][0];
                assert!(count.as_f64().unwrap() > 0.0, "{exact} {wide}");
            }
        }
    }
}
