//! STAC sizing uses the selected rasters' common grid, without changing band order.
use crate::common::{
    GeoTiffBuilder, TempDir, TestResp, get, get_ok_json, parse_npy, post_json_raw, test_engine,
};
use serde_json::json;

fn item(dir: &TempDir) -> String {
    // Away from the UTM central meridian, a WGS84 envelope round trip adds border pixels.
    for (name, size, value) in [("red", 512, 3.), ("nir", 512, 8.), ("swir", 256, 7.)] {
        let mut pixels = vec![value; size * size];
        if name == "swir" {
            // 400 missing source pixels occupy 1,600 pixels at 10 m.
            pixels[..400].fill(-9999.);
        }
        GeoTiffBuilder::new(size as u32, size as u32)
            .geo_projected(32614, 700000., 4250000., 5120. / size as f64)
            .nodata("-9999")
            .pixels_f32(&pixels)
            .write(&dir.join(format!("{name}.tif")));
    }
    write_item(dir)
}

fn write_item(dir: &TempDir) -> String {
    let path = dir.join("item.json");
    std::fs::write(
        &path,
        json!({
            "type": "Feature", "id": "mixed", "stac_version": "1.0.0",
            "geometry": null, "properties": {"datetime": "2025-01-01T00:00:00Z"},
            "assets": {
                "red": {"href": dir.join("red.tif"), "type": "image/tiff"},
                "nir": {"href": dir.join("nir.tif"), "type": "image/tiff"},
                "swir": {"href": dir.join("swir.tif"), "type": "image/tiff"}
            }
        })
        .to_string(),
    )
    .unwrap();
    path.display().to_string()
}

fn check_image(resp: TestResp, w: usize, h: usize, values: &[f32]) {
    assert_eq!(resp.status, 200, "{}", String::from_utf8_lossy(&resp.body));
    let npy = parse_npy(&resp.body);
    assert_eq!(npy.shape, [values.len(), h, w]);
    let pixels = npy.as_f32();
    for (i, &expected) in values.iter().enumerate() {
        assert_eq!(pixels[i * w * h + h / 2 * w + w / 2], expected);
        if values.len() == 1 {
            assert!(
                pixels.iter().all(|&v| v == expected),
                "unexpected union border"
            );
        }
    }
}

#[tokio::test]
async fn mixed_resolution_preview_bbox_and_feature() {
    let dir = TempDir::new("stac_render_3259");
    let url = item(&dir);
    let engine = test_engine();
    let polygon = json!({"type":"Polygon", "coordinates":[[
        [701000,4245500],[703728,4245500],[703728,4249140],[701000,4249140],[701000,4245500]
    ]]});
    for (assets, bands) in [("red,swir", [3., 7.]), ("swir,red", [7., 3.])] {
        let query = format!("url={url}&assets={assets}&return_mask=false");
        check_image(
            get(&engine, &format!("/stac/preview.npy?{query}")).await,
            512,
            512,
            &bands,
        );
        check_image(
            get(&engine, &format!("/stac/preview.npy?{query}&max_size=384")).await,
            384,
            384,
            &bands,
        );
        let query = format!("{query}&coord_crs=EPSG:32614");
        check_image(
            get(
                &engine,
                &format!("/stac/bbox/701000,4245500,703728,4249140.npy?{query}"),
            )
            .await,
            273,
            364,
            &bands,
        );
        check_image(
            post_json_raw(&engine, &format!("/stac/feature.npy?{query}"), &polygon).await,
            273,
            364,
            &bands,
        );
    }
}

#[tokio::test]
async fn mixed_resolution_preview_preserves_first_band_selections() {
    let dir = TempDir::new("stac_bands_3259");
    for (name, size, bands) in [("red", 64, [3., 5.]), ("swir", 32, [7., 9.])] {
        GeoTiffBuilder::new(size, size)
            .bands(2)
            .geo_4326(10., 40.64, 0.64 / f64::from(size))
            .pixels_f32(&bands.repeat((size * size) as usize))
            .write(&dir.join(format!("{name}.tif")));
    }
    let url = write_item(&dir);
    let engine = test_engine();
    for (assets, expected) in [("red,swir", 4.), ("swir,red", -4.)] {
        // b2 is the second asset's first band, not the first asset's second band.
        let uri = format!(
            "/stac/preview.npy?url={url}&assets={assets}&asset_bidx=red%7C1&asset_bidx=swir%7C1&expression=b2-b1&max_size=16&return_mask=false"
        );
        check_image(get(&engine, &uri).await, 16, 16, &[expected]);
    }
}

#[tokio::test]
async fn same_grid_expression_statistics() {
    let dir = TempDir::new("stac_same_grid_3259");
    let url = item(&dir);
    let engine = test_engine();
    let uri = format!("/stac/statistics?url={url}&assets=red,nir&expression=nir-red");
    let stats = get_ok_json(&engine, &uri).await;
    let band = &stats["b1"];
    assert_eq!(band["count"].as_f64(), Some(512. * 512.));
    for key in ["min", "mean", "max"] {
        assert_eq!(band[key].as_f64(), Some(5.), "{key}");
    }
}

#[tokio::test]
async fn zero_max_size_keeps_native_statistics_beyond_preview_limit() {
    let dir = TempDir::new("stac_native_stats_3259");
    for (name, scale) in [("red", 1), ("nir", 1), ("swir", 2)] {
        let (w, h) = (6144 / scale, 8 / scale);
        // A partial second render window contributes different values from the first.
        let mut pixels = vec![3.; (w * h) as usize];
        for row in pixels.chunks_mut(w as usize) {
            row[w as usize / 2..].fill(7.);
        }
        GeoTiffBuilder::new(w, h)
            .geo_projected(32614, 700000., 4250000., f64::from(scale))
            .pixels_f32(&pixels)
            .write(&dir.join(format!("{name}.tif")));
    }
    let url = write_item(&dir);
    let engine = test_engine();
    for assets in ["red,nir", "swir,red", "red,swir"] {
        let uri = format!("/stac/statistics?url={url}&assets={assets}&max_size=0");
        for (dims, count) in [("", 6144. * 8.), ("&width=128&height=2", 256.)] {
            let stats = get_ok_json(&engine, &format!("{uri}{dims}")).await;
            for key in ["b1", "b2"] {
                assert_eq!(
                    stats[key]["mean"].as_f64(),
                    Some(5.),
                    "{assets} {key} {dims}"
                );
                assert_eq!(
                    stats[key]["count"].as_f64(),
                    Some(count),
                    "{assets} {key} {dims}"
                );
            }
        }
    }
}

#[tokio::test]
async fn mixed_resolution_statistics() {
    let dir = TempDir::new("stac_stats_3259");
    let url = item(&dir);
    let engine = test_engine();
    let route = format!("/stac/statistics?url={url}");
    for (assets, red, swir) in [
        ("red&assets=swir", "b1", "b2"),
        ("swir&assets=red", "b2", "b1"),
    ] {
        // Multi-output expressions share the input validity mask. Plain bands do not.
        for (expr, red_count) in [("", 262144.), ("&expression=b1;b2", 260544.)] {
            let uri = format!("{route}&assets={assets}{expr}");
            let stats = get_ok_json(&engine, &uri).await;
            for (band, count, mean) in [(red, red_count, 3.), (swir, 260544., 7.)] {
                assert_eq!(stats[band]["count"].as_f64(), Some(count), "{uri} {band}");
                assert_eq!(stats[band]["mean"].as_f64(), Some(mean));
            }
        }
    }
    let single = get_ok_json(&engine, &format!("{route}&assets=swir")).await;
    assert_eq!(single["b1"]["count"].as_f64(), Some(65136.));
    let per_asset = get_ok_json(
        &engine,
        &format!("/stac/asset_statistics?url={url}&assets=red,swir"),
    )
    .await;
    assert_eq!(per_asset["swir"]["b1"]["count"].as_f64(), Some(65136.));
    for (dims, count) in [
        ("max_size=128", 16384.),
        ("max_size=384", 147456.),
        ("width=80&height=20", 1600.),
    ] {
        let stats = get_ok_json(&engine, &format!("{route}&assets=swir,red&{dims}")).await;
        assert_eq!(stats["b2"]["count"].as_f64(), Some(count));
        let swir = &stats["b1"];
        assert_eq!(
            swir["count"].as_f64().unwrap() + swir["masked_pixels"].as_f64().unwrap(),
            count
        );
    }
}

#[tokio::test]
async fn multi_epoch_statistics_and_union_preview() {
    let dir = TempDir::new("stac_epochs_3259");
    let url = item(&dir);
    let engine = test_engine();
    let query = format!("url={url}&url={url}");
    for (dims, w, h) in [
        ("", 512, 512),
        ("&max_size=128", 128, 128),
        ("&max_size=0", 512, 512),
        ("&width=80&height=48", 80, 48),
    ] {
        let uri = format!("/stac/statistics?{query}&expression=t2_nir-t1_red{dims}");
        let stats = get_ok_json(&engine, &uri).await;
        assert_eq!(stats["b1"]["count"].as_f64(), Some((w * h) as f64), "{uri}");
        assert_eq!(stats["b1"]["mean"].as_f64(), Some(5.));
        let uri = format!(
            "/stac/preview.npy?{query}&expression=where(isfinite(t1_red),t1_red,t2_nir)&return_mask=false{dims}"
        );
        let resp = get(&engine, &uri).await;
        check_image(resp, w, h, &[3.]);
    }
}
