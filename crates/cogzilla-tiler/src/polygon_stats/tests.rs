use super::*;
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
        use cogzilla_catalog::{InMemoryCatalog, SceneEntry, wgs84_bbox_to_3857};
        let catalog = Arc::new(InMemoryCatalog::new(vec![SceneEntry {
            uri: "mem://test/cells.tif".into(),
            bbox_3857: wgs84_bbox_to_3857([0., 0., 2., 2.]),
            priority: 1,
        }]));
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
}

#[test]
fn polygon_grid_snaps_to_offset_origin_before_capping() {
    let source = GeoBox::from_bbox([0.25, 0.5, 8.25, 4.5], CrsModel::WGS84, 8, 4).unwrap();
    let (mask, _) = PolygonMask::from_geojson(&serde_json::json!({
        "type":"Polygon","coordinates":[[[1.5,1.6],[5,1.6],[5,3.4],[1.5,3.4],[1.5,1.6]]]
    }))
    .unwrap();
    for (cap, dims) in [(1024, (4, 2)), (2, (2, 1)), (1, (1, 1))] {
        let grid = polygon_grid(source.clone(), &mask, cap).unwrap();
        assert_eq!(grid.bounds(), [1.25, 1.5, 5.25, 3.5]);
        assert_eq!((grid.width, grid.height), dims);
    }
}
