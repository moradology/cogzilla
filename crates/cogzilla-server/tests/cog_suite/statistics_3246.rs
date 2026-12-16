use crate::common::{
    GeoTiffBuilder, TempDir, get, get_ok_json, parse_u8_npy_band0, post_json, test_engine,
};
use serde_json::json;

#[tokio::test]
async fn statistics_explicit_polygon_grid() {
    let tmp = TempDir::new("polygon_3246");
    let path = tmp.join("constant.tif");
    std::fs::write(
        &path,
        GeoTiffBuilder::new(16, 16)
            .geo_4326_bbox([0., 0., 1., 1.])
            .pixels_u8(&[7; 256])
            .build(),
    )
    .unwrap();
    let feature = json!({
        "type": "Feature",
        "properties": {},
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[0, 0], [1, 0], [0, 1], [0, 0]]]
        }
    });
    let (status, body) = post_json(
        &test_engine(),
        &format!(
            "/cog/statistics?url={}&bidx=1&width=5&height=3",
            path.display()
        ),
        &feature,
    )
    .await;
    assert_eq!(status, 200, "{body}");
    let band = &body["properties"]["statistics"]["b1"];
    // The triangle covers exactly half of the requested 15 pixels.
    assert!(
        (band["count"].as_f64().unwrap() - 7.5).abs() < 1e-6,
        "{band}"
    );
    assert!(band["area"].as_f64().unwrap() > 0.);
}

#[tokio::test]
async fn statistics_ramp_overviews() {
    let tmp = TempDir::new("ramp_3246");
    let path = tmp.join("ramp256.tif");
    let level = |d: u32| {
        let pixels: Vec<_> = (0..256 / d).map(|x| (x * d) as u8).collect();
        GeoTiffBuilder::new(256 / d, 16 / d)
            .geo_4326_bbox([0., 0., 16., 1.])
            .pixels_u8(&pixels.repeat((16 / d) as usize))
    };
    std::fs::write(
        &path,
        level(1)
            .overview(level(2))
            .overview(level(4))
            .overview(level(8))
            .build(),
    )
    .unwrap();
    let item = tmp.join("item.json");
    let stac = json!({
        "type": "Feature",
        "stac_version": "1.0.0",
        "id": "ramp",
        "geometry": null,
        "properties": {"datetime": "2025-01-01T00:00:00Z"},
        "assets": {"data": {"href": path, "type": "image/tiff"}}
    });
    std::fs::write(&item, stac.to_string()).unwrap();
    let engine = test_engine();
    // Rasterio 1.5.2 / GDAL 3.12.2 reads the 4x overview for bilinear.
    let uri = format!(
        "/cog/statistics?url={}&width=36&height=2&resampling=bilinear",
        path.display()
    );
    let body = get_ok_json(&engine, &uri).await;
    assert_eq!(body["b1"]["max"].as_f64(), Some(250.));
    assert_eq!(body["b1"]["sum"].as_f64(), Some(9072.));
    // 36/32 exceeds the old 1.05 cutoff. 39/32 also exceeds 1.2.
    for (width, max) in [(33, 248), (36, 248), (39, 252)] {
        let dims = format!("width={width}&height=2");
        let preview = get(
            &engine,
            &format!("/cog/preview.npy?url={}&{dims}", path.display()),
        )
        .await;
        assert_eq!(preview.status, 200);
        let pixels = parse_u8_npy_band0(&preview.body);
        let sum = pixels.iter().map(|&x| u32::from(x)).sum::<u32>();
        if width == 33 {
            assert_eq!(sum, 8192);
        }
        assert_eq!(pixels.iter().max(), Some(&max));
        for uri in [
            format!("/cog/statistics?url={}&{dims}", path.display()),
            format!("/stac/statistics?url={}&assets=data&{dims}", item.display()),
        ] {
            let body = get_ok_json(&engine, &uri).await;
            let band = &body["b1"];
            assert_eq!(band["sum"].as_f64(), Some(f64::from(sum)), "{uri}: {body}");
            assert_eq!(band["max"].as_f64(), Some(f64::from(max)));
        }
    }
}

#[tokio::test]
async fn statistics_max_size_overview_boundary() {
    let tmp = TempDir::new("max_size_3246");
    let path = tmp.join("levels.tif");
    // Each level stores its own decimation factor.
    let level = |d: u32| {
        let (w, h) = (1536 / d, 1024 / d);
        GeoTiffBuilder::new(w, h)
            .geo_4326_bbox([0., 0., 3., 2.])
            .pixels_u8(&vec![d as u8; (w * h) as usize])
    };
    std::fs::write(
        &path,
        level(1)
            .overview(level(2))
            .overview(level(4))
            .overview(level(8))
            .build(),
    )
    .unwrap();
    let engine = test_engine();
    // At 233 the short side rounds up to 156, crossing GDAL's cutoff.
    for (size, expected) in [(231, 8.), (232, 8.), (233, 4.), (235, 4.)] {
        let uri = format!("/cog/statistics?url={}&max_size={size}", path.display());
        let body = get_ok_json(&engine, &uri).await;
        assert_eq!(body["b1"]["max"].as_f64(), Some(expected), "{uri}");
    }
}
