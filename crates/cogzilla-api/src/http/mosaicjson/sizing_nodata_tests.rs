//! `/mosaicjson` window sizing as `/cog` has it, and a terrain encoding's `nodata_height` on
//! multi-scene float outputs (#3191).
use super::*;
use crate::http::test_support::{TempTestFile, send_req};
use bytes::Bytes;
use cogzilla_tiler::SampleType;
use serde_json::json;

fn scene(bounds: [f64; 4], width: u32, height: u32) -> TempTestFile {
    TempTestFile::write_geotiff(
        "sizing",
        4326,
        bounds,
        1,
        SampleType::Uint8,
        &vec![7.0; (width * height) as usize],
        width,
        height,
    )
}

fn mosaic(urls: &[String]) -> TempTestFile {
    TempTestFile::write_json(
        "sizing",
        &json!({
            "mosaicjson": "0.0.3", "version": "1.0.0",
            "minzoom": 0, "maxzoom": 12, "quadkey_zoom": 0,
            "bounds": [-4., -4., 4., 4.], "tiles": {"": urls}
        }),
    )
}

/// The shape and elements of an NPY response to `route` (`bbox/…` or `feature…`).
async fn npy(engine: &Arc<TileEngine>, uri: &str) -> (Vec<usize>, Vec<f32>) {
    let (method, body) = if uri.contains("/feature") {
        (
            Method::POST,
            Bytes::from_static(
                br#"{"type":"Polygon","coordinates":[[[-2,-2.5],[2.5,-2.5],[2.5,2.9],[-2,2.9],[-2,-2.5]]]}"#,
            ),
        )
    } else {
        (Method::GET, Bytes::new())
    };
    let (status, _, bytes) = send_req(engine, method, uri, &[], body).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "{uri}: {}",
        String::from_utf8_lossy(&bytes)
    );
    let header = cogzilla_raster::parse_npy_header(&bytes).expect("npy");
    let data = &bytes[header.data_offset..];
    let values = match header.descr {
        "|u1" => data.iter().copied().map(f32::from).collect(),
        "<f8" => data
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| f64::from_le_bytes(*b) as f32)
            .collect(),
        "<f4" => data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect(),
        other => panic!("unexpected dtype {other}"),
    };
    (header.shape, values)
}

fn engine() -> Arc<TileEngine> {
    Arc::new(TileEngine::new(4 * 1024 * 1024))
}

#[tokio::test]
async fn mosaic_windows_are_sized_from_the_native_grid_like_cog_3191() {
    let engine = engine();
    // Pixels of 0.1 by 0.05 degrees, and a 3 by 5 raster that must never be upsampled.
    let fine = scene([-3., -3., 3., 3.], 60, 120);
    let coarse = scene([-3., -3., 3., 3.], 3, 5);
    let routes = [
        "bbox/-2.22,-0.95,0.84,0.83.npy?",
        "bbox/-2.22,-0.95,0.84,0.83.npy?dst_crs=epsg:3857&",
        "feature.npy?",
    ];
    let sizes = [
        "",
        "width=37&",
        "height=23&",
        "max_size=29&",
        "max_size=3000&",
        "max_size=0&",
        "width=41&height=13&",
    ];
    for cog in [&fine, &coarse] {
        // Two scenes, so that the composite path is taken.
        let other = scene([3.5, 3.5, 3.9, 3.9], 4, 4);
        for urls in [vec![cog.url()], vec![cog.url(), other.url()]] {
            let m = mosaic(&urls);
            for route in routes {
                for size in sizes {
                    let want = npy(&engine, &format!("/cog/{route}{size}url={}", cog.url())).await;
                    let got = npy(
                        &engine,
                        &format!("/mosaicjson/{route}{size}url={}", m.url()),
                    )
                    .await;
                    assert_eq!(got.0[1..], want.0[1..], "{route}{size} {}", urls.len());
                }
            }
        }
    }
    let m = mosaic(&[fine.url()]);
    for (size, height, width) in [("width=37", 44, 37), ("", 36, 31), ("max_size=29", 29, 25)] {
        let uri = format!(
            "/mosaicjson/bbox/-2.22,-0.95,0.84,0.83.npy?{size}&url={}",
            m.url()
        );
        assert_eq!(npy(&engine, &uri).await.0[1..], [height, width], "{size}");
    }
}

#[tokio::test]
async fn mosaic_window_sizing_skips_a_scene_that_cannot_be_opened_3191() {
    let engine = engine();
    let cog = scene([-3., -3., 3., 3.], 60, 120);
    let m = mosaic(&["/nonexistent/sizing_3191.tif".to_string(), cog.url()]);
    let uri = format!("/mosaicjson/bbox/-2,-1,1,1.npy?url={}", m.url());
    assert_eq!(npy(&engine, &uri).await.0[1..], [40, 30]);
}

#[tokio::test]
async fn multi_scene_terrain_npy_carries_nodata_height_3191() {
    let engine = engine();
    // Both inside the bbox and the tile, neither at their north-west corners.
    let a = scene([-1.5, 0.5, -0.5, 1.5], 10, 10);
    let b = scene([-1., 1., -0.25, 2.25], 10, 10);
    let single = mosaic(&[a.url()]);
    let both = mosaic(&[a.url(), b.url()]);
    let selections = ["first", "highest", "lowest", "mean", "median", "stdev"];
    for (alg, height) in [
        ("terrarium", 0.0),
        ("terrarium", -500.0),
        ("terrainrgb", 1234.5),
    ] {
        for route in [
            "bbox/-2,-2.5,2.5,2.9/47x31.npy?",
            "feature/47x31.npy?",
            "tiles/WebMercatorQuad/6/31/31.npy?",
        ] {
            let params =
                format!("algorithm={alg}&algorithm_params=%7B%22nodata_height%22:{height}%7D");
            // The single scene's corner pixel lies outside it: the encoded `nodata_height`.
            let want = npy(
                &engine,
                &format!("/mosaicjson/{route}{params}&url={}", single.url()),
            )
            .await;
            let bands = want.0[0];
            let px = want.0[1] * want.0[2];
            let corner: Vec<f32> = (0..bands).map(|i| want.1[i * px]).collect();
            if route.starts_with("bbox") && alg == "terrarium" && height == 0.0 {
                assert_eq!(corner[..3], [128.0, 0.0, 0.0], "{route}");
            }
            // A count has a value everywhere, so it has nothing left to fill.
            for selection in selections {
                let uri = format!(
                    "/mosaicjson/{route}{params}&pixel_selection={selection}&url={}",
                    both.url()
                );
                let got = npy(&engine, &uri).await;
                assert_eq!(got.0, want.0, "{uri}");
                let got: Vec<f32> = (0..bands).map(|i| got.1[i * px]).collect();
                assert_eq!(got[..3], corner[..3], "{uri}");
                // The mask plane, in the element type of its array (`stdev` answers in floats).
                assert!(corner[3] > 0.0 && got[3] > 0.0, "{uri} {corner:?} {got:?}");
            }
        }
    }
}

#[tokio::test]
async fn multi_scene_terrain_tif_and_f32_carry_nodata_height_3191() {
    let engine = engine();
    let a = scene([-1., -1., 0., 0.], 10, 10);
    let b = scene([0., 0., 1., 1.], 10, 10);
    let both = mosaic(&[a.url(), b.url()]);
    for ext in ["f32", "tif"] {
        let uri = format!(
            "/mosaicjson/bbox/-2,-2.5,2.5,2.9/47x31.{ext}?algorithm=terrarium&algorithm_params=%7B%22nodata_height%22:0%7D&url={}",
            both.url()
        );
        let (status, _, bytes) = send_req(&engine, Method::GET, &uri, &[], Bytes::new()).await;
        assert_eq!(status, StatusCode::OK, "{uri}");
        let corner: Vec<f32> = if ext == "f32" {
            (0..3)
                .map(|band| {
                    let at = band * 47 * 31 * 4;
                    f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
                })
                .collect()
        } else {
            let file = TempTestFile::write_bytes("sizing_out", "tif", &bytes);
            let point = format!("/cog/point/-1.9,2.8?url={}", file.url());
            let (status, _, json) = send_req(&engine, Method::GET, &point, &[], Bytes::new()).await;
            assert_eq!(status, StatusCode::OK, "{point}");
            let doc: serde_json::Value = serde_json::from_slice(&json).unwrap();
            (0..3)
                .map(|band| doc["values"][band].as_f64().unwrap() as f32)
                .collect()
        };
        assert_eq!(corner, [128.0, 0.0, 0.0], "{ext}");
    }
}

#[tokio::test]
async fn temporal_mosaic_windows_are_sized_from_the_native_grid_3191() {
    let engine = engine();
    // Pixels of 0.1 by 0.05 degrees.
    let cog = scene([-3., -3., 3., 3.], 60, 120);
    let item = |id: &str, datetime: &str| {
        json!({
            "type": "Feature", "id": id, "bbox": [-3., -3., 3., 3.],
            "properties": {"datetime": datetime},
            "assets": {"visual": {"href": cog.url()}}
        })
    };
    // Coarser scenes over the same ground, dated before and after both windows.
    let coarse = scene([-3., -3., 3., 3.], 6, 6);
    let outside = |id: &str, datetime: &str| {
        let mut outside = item(id, datetime);
        outside["assets"]["visual"]["href"] = json!(coarse.url());
        outside
    };
    let catalog = TempTestFile::write_json(
        "sizing_temporal",
        &json!({"type": "FeatureCollection", "features": [
            outside("early", "2024-01-10T00:00:00Z"),
            outside("late", "2024-12-10T00:00:00Z"),
            item("a", "2024-06-10T00:00:00Z"),
            item("b", "2024-09-10T00:00:00Z"),
        ]}),
    );
    let query = format!(
        "datetime_a=2024-06-01/2024-06-30&datetime_b=2024-09-01/2024-09-30&expression=t2_b1-t1_b1&url={}",
        catalog.url()
    );
    for route in ["bbox/-2,-1,1,1.npy", "feature.npy"] {
        let uri = format!("/mosaicjson/{route}?{query}");
        let shape = npy(&engine, &uri).await.0;
        // The `feature` polygon of `npy` is 4.5 by 5.4 degrees.
        let want = if route.starts_with("bbox") {
            [40, 30]
        } else {
            [108, 45]
        };
        assert_eq!(shape[1..], want, "{route}");
    }
}

#[tokio::test]
async fn mosaic_sizing_ignores_a_scene_outside_the_window_3191() {
    let engine = engine();
    let fine = scene([-3., -3., 3., 3.], 60, 120);
    let outside = scene([3., 3., 4., 4.], 2, 2);
    // Both are candidates of the one quadkey; only `fine` is under the window.
    for urls in [[outside.url(), fine.url()], [fine.url(), outside.url()]] {
        let m = mosaic(&urls);
        let uri = format!("/mosaicjson/bbox/-2,-1,1,1.npy?url={}", m.url());
        assert_eq!(npy(&engine, &uri).await.0[1..], [40, 30], "{urls:?}");
    }
}

#[tokio::test]
async fn multi_scene_terrain_npy_without_a_mask_carries_nodata_height_3191() {
    let engine = engine();
    let a = scene([-1.5, 0.5, -0.5, 1.5], 10, 10);
    let b = scene([-1., 1., -0.25, 2.25], 10, 10);
    let both = mosaic(&[a.url(), b.url()]);
    for route in [
        "bbox/-2,-2.5,2.5,2.9/47x31.npy",
        "feature/47x31.npy",
        "tiles/WebMercatorQuad/6/31/31.npy",
    ] {
        for selection in ["first", "mean"] {
            let uri = format!(
                "/mosaicjson/{route}?algorithm=terrarium&algorithm_params=%7B%22nodata_height%22:0%7D&return_mask=false&pixel_selection={selection}&url={}",
                both.url()
            );
            let (shape, values) = npy(&engine, &uri).await;
            assert_eq!(shape[0], 3, "{uri}");
            let px = shape[1] * shape[2];
            assert_eq!(
                [values[0], values[px], values[2 * px]],
                [128.0, 0.0, 0.0],
                "{uri}"
            );
        }
    }
}

#[tokio::test]
async fn mosaic_sizing_needs_every_asset_of_a_scene_under_the_window_3191() {
    let engine = engine();
    let fine = scene([-3., -3., 3., 3.], 60, 120);
    let coarse = scene([-3., -3., 3., 3.], 6, 6);
    let outside = scene([3., 3., 4., 4.], 2, 2);
    let missing = "/nonexistent/sizing_3191.tif".to_string();
    let scenes = [
        vec![coarse.url(), missing],
        vec![outside.url()],
        vec![fine.url(), coarse.url()],
    ];
    let cog = cogzilla_tiler::mosaic::catalog_ops::mosaic_sizing_cog(
        &engine.tiler,
        &scenes,
        [-2., -1., 1., 1.],
        &cogzilla_tiler::ortho::OrthoOptions::default(),
    )
    .await
    .unwrap()
    .expect("the third scene is usable");
    let full = cog.index.full_res();
    assert_eq!((full.width, full.height), (60, 120));
}
