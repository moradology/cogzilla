//! #3266: regional-TMS zooms ignore internal overviews, and `info.geojson` splits at ±180°.

use std::sync::Arc;

use cogzilla_tiff::fixture::RawTiffBuilder;
use hyper::StatusCode;
use serde_json::Value;

use crate::engine::TileEngine;
use crate::http::test_support::{TempTestFile, get};

/// A zero-filled `side` x `side` 8-bit level of 256 px tiles.
fn level(side: u32) -> RawTiffBuilder {
    let tiles = side.div_ceil(256).pow(2) as usize;
    RawTiffBuilder::new(side, side)
        .tiled(256, 256)
        .repeated_tile(vec![0; 256 * 256], tiles)
}

async fn json_of(tif: Vec<u8>, route: &str) -> Value {
    let file = TempTestFile::write_bytes("issue_3266", "tif", &tif);
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    let (status, _, body) = get(&engine, &format!("{route}?url={}", file.url())).await;
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    serde_json::from_slice(&body).unwrap()
}

#[tokio::test]
async fn regional_tilejson_zooms_ignore_internal_overviews() {
    for overviews in [&[][..], &[512], &[512, 256, 128, 64]] {
        let full = level(1024).geo_projected(2193, 1_700_000.0, 5_500_000.0, 10.0);
        let tif = overviews
            .iter()
            .fold(full, |tif, &side| tif.overview(level(side)))
            .build();
        let doc = json_of(tif, "/cog/NZTM2000Quad/tilejson.json").await;
        // rio-tiler 9.6.1.
        assert_eq!(
            (doc["minzoom"].as_u64(), doc["maxzoom"].as_u64()),
            (Some(10), Some(12)),
            "{overviews:?}"
        );
    }
}

#[tokio::test]
async fn cog_info_geojson_splits_a_utm_raster_at_the_antimeridian() {
    // 512 km east from easting 700 km in UTM 60S.
    let tif = level(512)
        .geo_projected(32760, 700_000.0, 8_000_000.0, 1000.0)
        .build();
    let doc = json_of(tif, "/cog/info.geojson").await;
    let at = |v: &Value| v.as_f64().unwrap();
    let (west, east) = (at(&doc["bbox"][0]), at(&doc["bbox"][2]));
    assert!((178.0..180.0).contains(&west), "{west}");
    assert!((-180.0..-175.0).contains(&east), "{east}");
    assert_eq!(doc["geometry"]["type"], "MultiPolygon");
    let parts = &doc["geometry"]["coordinates"];
    assert_eq!(at(&parts[0][0][0][0]), -180.0);
    assert_eq!(at(&parts[0][0][1][0]), east);
    assert_eq!(at(&parts[1][0][0][0]), west);
    assert_eq!(at(&parts[1][0][1][0]), 180.0);
    // The properties stay as `/cog/info` reports them.
    assert_eq!(doc["properties"]["bounds"][2], 1_212_000.0);
    assert!(at(&doc["properties"]["wgs84_bounds"][2]) > 180.0);
}
