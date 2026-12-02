//! Geometry statistics count overlapping parts of a `GeometryCollection` / `MultiPolygon` once
//! in `valid_percent` and `masked_pixels`, both inside the raster and where the geometry extends
//! past it, on the COG (`zonal_native`) and Zarr (`zarr::zonal`) paths.

mod common;

use std::fs;

use cogzilla_tiff::geotiff::{
    GeoTiffLayout, GeoTiffPhotometric, GeoTiffSample, GeoTiffSpec, write_geotiff,
};
use common::{Grid4326, TempDir, post_json, test_engine, write_zarr_v3_f32_4326};
use hyper::StatusCode;
use serde_json::{Value, json};

const SIZE: u32 = 10;

fn square(x0: f64, y0: f64, x1: f64, y1: f64) -> Value {
    json!({"type": "Polygon", "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]})
}

fn feature(geometry: Value) -> Value {
    json!({"type": "Feature", "properties": {}, "geometry": geometry})
}

fn b1(resp: &Value) -> &Value {
    &resp["properties"]["statistics"]["b1"]
}

fn assert_close(actual: &Value, expected: f64, what: &str, label: &str) {
    let v = actual.as_f64().unwrap_or_else(|| panic!("{label}: {what} missing in {actual}"));
    assert!((v - expected).abs() < 1e-6, "{label}: {what} = {v}, expected {expected}");
}

#[tokio::test]
async fn overlapping_parts_count_once_inside_and_outside_the_raster() {
    let tmp = TempDir::new("geometry_union_coverage");

    // 10x10 all-valid float32 rasters over [0, 0, 10, 10] degrees, one pixel per degree.
    let cog_path = tmp.join("ones.tif");
    let raw: Vec<u8> = (0..SIZE * SIZE).flat_map(|_| 1.0f32.to_le_bytes()).collect();
    let bytes = write_geotiff(
        &GeoTiffSpec {
            width: SIZE,
            height: SIZE,
            bands: 1,
            sample: GeoTiffSample::F32,
            sample_format_tag: true,
            layout: GeoTiffLayout::Chunky,
            photometric: GeoTiffPhotometric::MinIsBlack,
            extra_samples: &[],
            nodata: None,
            bbox: [0.0, 0.0, f64::from(SIZE), f64::from(SIZE)],
            epsg: 4326,
        },
        |buf| buf.extend_from_slice(&raw),
    );
    fs::write(&cog_path, bytes).unwrap();
    let zarr_dir = tmp.join("ones.zarr");
    write_zarr_v3_f32_4326(
        &zarr_dir,
        "v",
        Grid4326 {
            width: SIZE,
            height: SIZE,
            origin_lon: 0.0,
            origin_lat: f64::from(SIZE),
            px_w: 1.0,
            px_h: 1.0,
        },
        (SIZE, SIZE),
        |_, _| 1.0,
    );

    let engine = test_engine();
    let routes = [
        format!("/cog/statistics?url={}", cog_path.display()),
        format!("/zarr/statistics?url={}&variable=v", zarr_dir.display()),
    ];

    // Overlap inside the raster: 5x5 + 5x5 squares sharing a 2x2 corner, union 46 px.
    let inside = feature(json!({
        "type": "GeometryCollection",
        "geometries": [square(1.0, 1.0, 6.0, 6.0), square(4.0, 4.0, 9.0, 9.0)]
    }));
    // Identical parts reaching past the raster: union 10x6 = 60 px, 30 px of it over data.
    let outside = feature(json!({
        "type": "MultiPolygon",
        "coordinates": [
            square(5.0, 2.0, 15.0, 8.0)["coordinates"].clone(),
            square(5.0, 2.0, 15.0, 8.0)["coordinates"].clone()
        ]
    }));

    for route in &routes {
        let (st, resp) = post_json(&engine, route, &inside).await;
        assert_eq!(st, StatusCode::OK, "{route}: {resp}");
        let s = b1(&resp);
        assert_close(&s["count"], 46.0, "count", route);
        assert_close(&s["valid_percent"], 100.0, "valid_percent", route);
        assert_close(&s["masked_pixels"], 0.0, "masked_pixels", route);

        let (st, resp) = post_json(&engine, route, &outside).await;
        assert_eq!(st, StatusCode::OK, "{route}: {resp}");
        let s = b1(&resp);
        assert_close(&s["count"], 30.0, "count", route);
        assert_close(&s["valid_percent"], 50.0, "valid_percent", route);
        assert_close(&s["masked_pixels"], 30.0, "masked_pixels", route);
    }
}

/// Two identical parts crossing the prime meridian on a 0–360° raster: each part is rasterized at
/// both 0° and 360°, but the geometry's area is that of one part, 20 x 10 = 200 px, all valid.
#[tokio::test]
async fn overlapping_parts_crossing_the_seam_of_a_0_360_raster_count_once() {
    let tmp = TempDir::new("geometry_union_coverage_0_360");
    let (w, h) = (360u32, 30u32);
    let cog_path = tmp.join("ones_0_360.tif");
    let raw: Vec<u8> = (0..w * h).flat_map(|_| 1.0f32.to_le_bytes()).collect();
    let bytes = write_geotiff(
        &GeoTiffSpec {
            width: w,
            height: h,
            bands: 1,
            sample: GeoTiffSample::F32,
            sample_format_tag: true,
            layout: GeoTiffLayout::Chunky,
            photometric: GeoTiffPhotometric::MinIsBlack,
            extra_samples: &[],
            nodata: None,
            bbox: [0.0, 0.0, f64::from(w), f64::from(h)],
            epsg: 4326,
        },
        |buf| buf.extend_from_slice(&raw),
    );
    fs::write(&cog_path, bytes).unwrap();
    let zarr_dir = tmp.join("ones_0_360.zarr");
    write_zarr_v3_f32_4326(
        &zarr_dir,
        "v",
        Grid4326 {
            width: w,
            height: h,
            origin_lon: 0.0,
            origin_lat: f64::from(h),
            px_w: 1.0,
            px_h: 1.0,
        },
        (w, h),
        |_, _| 1.0,
    );

    let engine = test_engine();
    let part = square(-10.0, 10.0, 10.0, 20.0)["coordinates"].clone();
    let twice = feature(json!({"type": "MultiPolygon", "coordinates": [part.clone(), part]}));
    for route in [
        format!("/cog/statistics?url={}", cog_path.display()),
        format!("/zarr/statistics?url={}&variable=v", zarr_dir.display()),
    ] {
        let (st, resp) = post_json(&engine, &route, &twice).await;
        assert_eq!(st, StatusCode::OK, "{route}: {resp}");
        let s = b1(&resp);
        assert_close(&s["count"], 200.0, "count", &route);
        assert_close(&s["valid_percent"], 100.0, "valid_percent", &route);
        assert_close(&s["masked_pixels"], 0.0, "masked_pixels", &route);
    }
}
