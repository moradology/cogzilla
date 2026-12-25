//! HTTP reproducers for #3110: `dst_crs` on `POST /cog/statistics`, direct projected bbox
//! extents, `info.geojson?crs=` footprints and `TileMatrixSetId` in tile URL templates.

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_pmtiles::{PmTilesBuilder, TileType};
use cogzilla_tiler::SampleType;
use hyper::{Method, StatusCode};
use serde_json::{Value, json};

use super::test_support::{TempTestFile, get, send_req};
use crate::engine::TileEngine;

const BOUNDS: [f64; 4] = [-98.0, 62.0, -82.0, 78.0];
const BOUNDS_3857: [f64; 4] = [
    -10_909_310.097_740_81,
    8_859_142.800_565_695,
    -9_128_198.245_048_434,
    14_368_684.282_800_328,
];

/// 16x16 EPSG:4326 raster whose row `r` (from the north) holds `r + 1`.
fn rows_cog() -> TempTestFile {
    let values: Vec<f64> = (0..256).map(|i| f64::from(i / 16 + 1)).collect();
    TempTestFile::write_geotiff(
        "rows3110",
        4326,
        BOUNDS,
        1,
        SampleType::Float32,
        &values,
        16,
        16,
    )
}

fn stac_item(cog: &TempTestFile) -> TempTestFile {
    TempTestFile::write_json(
        "item3110",
        &json!({
            "type": "Feature", "stac_version": "1.0.0", "id": "i", "bbox": BOUNDS,
            "properties": {"datetime": "2025-01-01T00:00:00Z"},
            "assets": {"data": {"href": cog.url(), "type": "image/tiff; application=geotiff"}}
        }),
    )
}

fn mosaic_doc(cog: &TempTestFile) -> TempTestFile {
    TempTestFile::write_json(
        "mosaic3110",
        &json!({
            "mosaicjson": "0.0.3", "version": "1.0.0", "minzoom": 0, "maxzoom": 0,
            "quadkey_zoom": 0, "bounds": BOUNDS, "tiles": {"": [cog.url()]}
        }),
    )
}

fn zarr_store(dir: &std::path::Path) -> String {
    // Cell centers, so that the outer edges are exactly `BOUNDS`.
    super::zarr::test_fixtures::write_geo_zarr_v3_grid(
        dir,
        &[-94.0, -86.0],
        &[74.0, 66.0],
        &[1.0, 2.0, 3.0, 4.0],
    )
}

async fn get_json(engine: &Arc<TileEngine>, uri: &str) -> Value {
    let (status, _, body) = get(engine, uri).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "GET {uri}: {}",
        String::from_utf8_lossy(&body)
    );
    serde_json::from_slice(&body).unwrap()
}

fn assert_close(got: &[f64], want: &[f64], tol: f64, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: {got:?}");
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() <= tol, "{what}: got {got:?}, want {want:?}");
    }
}

fn numbers(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap_or_else(|| panic!("not an array: {v}"))
        .iter()
        .map(|n| n.as_f64().unwrap())
        .collect()
}

#[tokio::test]
async fn post_cog_statistics_honors_dst_crs() {
    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
    let cog = rows_cog();
    let feature = json!({
        "type": "Feature", "properties": {},
        "geometry": {"type": "Polygon", "coordinates": [[
            [-98.0, 62.0], [-82.0, 62.0], [-82.0, 78.0], [-98.0, 78.0], [-98.0, 62.0]
        ]]}
    })
    .to_string();
    for (dst, want) in [
        ("EPSG:4326", [3.0, 15.0, 9.0, 16.0, 144.0]),
        ("EPSG:3857", [2.0, 14.0, 7.5, 16.0, 120.0]),
    ] {
        let uri = format!(
            "/cog/statistics?url={}&width=4&height=4&area_weighted=false&dst_crs={dst}",
            cog.url()
        );
        // A posted Feature, and an empty body standing for the whole dataset.
        for (body, pointer) in [
            (feature.clone(), "/properties/statistics/b1"),
            (String::new(), "/b1"),
        ] {
            let (status, _, bytes) =
                send_req(&engine, Method::POST, &uri, &[], Bytes::from(body)).await;
            assert_eq!(
                status,
                StatusCode::OK,
                "{}",
                String::from_utf8_lossy(&bytes)
            );
            let doc: Value = serde_json::from_slice(&bytes).unwrap();
            let stats = doc
                .pointer(pointer)
                .unwrap_or_else(|| panic!("no {pointer} in {doc}"));
            let got = ["min", "max", "mean", "count", "sum"].map(|k| stats[k].as_f64().unwrap());
            assert_close(&got, &want, 1e-9, &format!("{dst} {pointer}"));
        }
    }
}

#[tokio::test]
async fn bbox_routes_transform_projected_extents_directly() {
    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
    let cog = TempTestFile::write_geotiff(
        "world3110",
        4326,
        [-180.0, -90.0, 180.0, 90.0],
        1,
        SampleType::Float32,
        &[1.0; 64 * 32],
        64,
        32,
    );
    let (item, mosaic) = (stac_item(&cog), mosaic_doc(&cog));
    // The item and mosaic footprints must cover the requested window.
    let world = [-180.0, -90.0, 180.0, 90.0];
    for doc in [&item, &mosaic] {
        let mut value: Value = serde_json::from_slice(&std::fs::read(&doc.path).unwrap()).unwrap();
        let key = if value["bbox"].is_array() {
            "bbox"
        } else {
            "bounds"
        };
        value[key] = json!(world);
        std::fs::write(&doc.path, value.to_string()).unwrap();
    }
    let dir = tempfile::tempdir().unwrap();
    let zarr = super::zarr::test_fixtures::write_geo_zarr_v3_grid(
        dir.path(),
        &[-90.0, 90.0],
        &[45.0, -45.0],
        &[1.0, 2.0, 3.0, 4.0],
    );
    // rio-tiler's bounds; a WGS84 round-trip gives [309205, 7691594, 457275, 7839684].
    let want = [
        314_713.268_931,
        7_694_061.549_172,
        455_915.055_791,
        7_835_260.744_836,
    ];
    for (family, source) in [
        ("cog", cog.url()),
        ("stac", format!("{}&assets=data", item.url())),
        ("mosaicjson", mosaic.url()),
        ("zarr", format!("{zarr}&variable=band")),
    ] {
        let uri = format!(
            "/{family}/bbox/-1600000,-1600000,-1500000,-1500000.tif?url={source}\
             &coord_crs=EPSG:3413&dst_crs=EPSG:32616&width=4&height=4"
        );
        let (status, headers, body) = get(&engine, &uri).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "{uri}: {}",
            String::from_utf8_lossy(&body)
        );
        let got: Vec<f64> = headers["content-bbox"]
            .to_str()
            .unwrap()
            .split(',')
            .map(|v| v.trim().parse().unwrap())
            .collect();
        assert_close(&got, &want, 1e-3, family);
    }
}

#[tokio::test]
async fn info_geojson_crs_moves_the_feature_footprint() {
    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
    let cog = rows_cog();
    let (item, mosaic) = (stac_item(&cog), mosaic_doc(&cog));
    let dir = tempfile::tempdir().unwrap();
    let zarr = zarr_store(dir.path());
    let mut pm = PmTilesBuilder::new(TileType::Png).with_metadata(json!({"bounds": BOUNDS}));
    pm.add_tile(0, 0, 0, vec![0]).unwrap();
    let pm = TempTestFile::write_bytes("pm3110", "pmtiles", &pm.build().unwrap());
    for (family, source) in [
        ("cog", cog.url()),
        ("stac", format!("{}&assets=data", item.url())),
        ("mosaicjson", mosaic.url()),
        ("zarr", format!("{zarr}&variable=band")),
        ("pmtiles", pm.url()),
    ] {
        let uri = format!("/{family}/info.geojson?url={source}");
        let plain = get_json(&engine, &uri).await;
        let native = numbers(&plain["bbox"]);
        assert!(
            native.iter().all(|v| v.abs() <= 180.0),
            "{family}: {native:?}"
        );

        let moved = get_json(&engine, &format!("{uri}&crs=EPSG:3857")).await;
        let bbox = numbers(&moved["bbox"]);
        // PMTiles takes its footprint from the header or metadata, not from the fixture COG.
        let want = if family == "pmtiles" {
            let bounds = get_json(
                &engine,
                &format!("/{family}/bounds?url={source}&crs=EPSG:3857"),
            )
            .await;
            numbers(&bounds["bounds"])
        } else {
            BOUNDS_3857.to_vec()
        };
        assert_close(&bbox, &want, 1e-3, family);
        let [w, s, e, n] = [bbox[0], bbox[1], bbox[2], bbox[3]];
        assert_eq!(
            moved["geometry"],
            json!({"type": "Polygon", "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]}),
            "{family}"
        );
    }
}

#[tokio::test]
async fn tile_templates_drop_tile_matrix_set_id() {
    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
    let cog = rows_cog();
    let (item, mosaic) = (stac_item(&cog), mosaic_doc(&cog));
    let dir = tempfile::tempdir().unwrap();
    let zarr = zarr_store(dir.path());
    let mut pm = PmTilesBuilder::new(TileType::Png);
    pm.add_tile(0, 0, 0, vec![0]).unwrap();
    let pm = TempTestFile::write_bytes("pm3110tms", "pmtiles", &pm.build().unwrap());
    for (family, source, tms) in [
        ("cog", cog.url(), "WorldCRS84Quad"),
        (
            "stac",
            format!("{}&assets=data", item.url()),
            "WorldCRS84Quad",
        ),
        ("mosaicjson", mosaic.url(), "WorldCRS84Quad"),
        ("zarr", format!("{zarr}&variable=band"), "WorldCRS84Quad"),
        ("pmtiles", pm.url(), "WebMercatorQuad"),
    ] {
        for key in ["TileMatrixSetId", "tilematrixsetid", "TileMatrix%53etId"] {
            let query = format!("url={source}&{key}={tms}&tilesize=256");
            let doc = get_json(&engine, &format!("/{family}/{tms}/tilejson.json?{query}")).await;
            let href = doc["tiles"][0].as_str().unwrap();
            assert!(href.contains("tilesize=256"), "{family}: {href}");
            assert!(
                !href.to_ascii_lowercase().contains("tilematrix"),
                "{family}: {href}"
            );

            let (status, _, body) = get(
                &engine,
                &format!("/{family}/{tms}/WMTSCapabilities.xml?{query}"),
            )
            .await;
            let xml = String::from_utf8_lossy(&body);
            assert_eq!(status, StatusCode::OK, "{family}: {xml}");
            let template = xml
                .split_once("template=\"")
                .unwrap()
                .1
                .split('"')
                .next()
                .unwrap();
            let params = template.split_once('?').unwrap().1;
            assert!(
                !params.to_ascii_lowercase().contains("tilematrix"),
                "{family}: {template}"
            );
        }
    }
}
