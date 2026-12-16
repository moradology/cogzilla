//! Whole-object HTTP gzip decoding must leave ranged assets and raw .gz files intact.

use crate::common::{get, get_ok_json, parse_npy, test_engine};
use cogzilla_codec::compress_gzip;
use cogzilla_io::test_http::{MockHttpServer, MockResponse};
use cogzilla_tiff::fixture::GeoTiffBuilder;
use cogzilla_zarr::fixture::ZarrFixtureBuilder;
use hyper::StatusCode;
use serde_json::json;

fn gzip_response(bytes: &[u8]) -> MockResponse {
    MockResponse::ok(compress_gzip(bytes).unwrap()).header("Content-Encoding", "gzip")
}

#[tokio::test]
async fn remote_gzip_stac_item_reads_ranged_geotiff() {
    let origin = MockHttpServer::spawn_with_addr(|addr| {
        let item = json!({
            "type": "Feature", "stac_version": "1.0.0", "id": "gzip-item",
            "bbox": [0, 0, 16, 16],
            "geometry": {"type": "Polygon", "coordinates": [[[0,0],[16,0],[16,16],[0,16],[0,0]]]},
            "properties": {"datetime": "2025-01-01T00:00:00Z"},
            "links": [],
            "assets": {"red": {"href": format!("http://{addr}/red.tif"), "type": "image/tiff"}}
        });
        let tiff = GeoTiffBuilder::new(16, 16).build_f32_const(&[37.25]);
        move |req| match req.path.as_str() {
            "/item.json" => gzip_response(item.to_string().as_bytes()),
            "/red.tif" => MockResponse::range_bytes(&req, &tiff),
            _ => MockResponse::status(404, []),
        }
    })
    .await;
    let uri = format!(
        "/stac/point/8.5,8.5?url={}/item.json&assets=red",
        origin.url()
    );
    let point = get_ok_json(&test_engine(), &uri).await;
    assert_eq!(point["values"], json!([37.25]));
}

#[tokio::test]
async fn remote_gzip_zarr_v3_metadata_coordinates_and_data_chunk() {
    let values = [1.25_f32, -2.0, 3.5, 4.0, 5.25, 6.0];
    let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let files = ZarrFixtureBuilder::v3()
        .consolidated(true)
        .lat_lon_f64(&[1.5, 0.5], &[0.5, 1.5, 2.5])
        .array_meta(
            "data",
            &[2, 3],
            &[2, 3],
            "float32",
            &["y", "x"],
            json!("NaN"),
            json!({}),
        )
        .chunk("data", &[0, 0], raw)
        .build_files();
    let origin = MockHttpServer::spawn(move |req| {
        let Some(key) = req.path.strip_prefix("/store.zarr/") else {
            return MockResponse::status(404, []);
        };
        match files.iter().find(|(path, _)| path == key) {
            Some((_, bytes)) => gzip_response(bytes).header("ETag", format!("\"{key}\"")),
            None => MockResponse::status(404, []),
        }
    })
    .await;
    let uri = format!(
        "/zarr/preview/3x2.npy?url={}/store.zarr&variable=data&resampling=nearest&return_mask=false",
        origin.url()
    );
    let response = get(&test_engine(), &uri).await;
    assert_eq!(
        response.status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&response.body)
    );
    let npy = parse_npy(&response.body);
    assert_eq!(npy.shape, [1, 2, 3]);
    assert_eq!(npy.as_f32(), values);
}

#[tokio::test]
async fn mosaicjson_accepts_both_http_gzip_and_raw_gz_files() {
    let catalog = json!({
        "mosaicjson": "0.0.3", "minzoom": 10, "maxzoom": 12, "quadkey_zoom": 10,
        "bounds": [-123.0, 37.0, -122.0, 38.0],
        "tiles": {"0230102033": ["https://example.com/scene.tif"]}
    });
    let bytes = compress_gzip(catalog.to_string().as_bytes()).unwrap();
    let origin = MockHttpServer::spawn(move |req| match req.path.as_str() {
        "/catalog.json" => MockResponse::ok(&bytes[..]).header("Content-Encoding", "gzip"),
        "/catalog.json.gz" => MockResponse::ok(&bytes[..]),
        _ => MockResponse::status(404, []),
    })
    .await;
    let engine = test_engine();
    for name in ["catalog.json", "catalog.json.gz"] {
        let uri = format!("/mosaicjson/?url={}/{name}", origin.url());
        assert_eq!(get_ok_json(&engine, &uri).await["tiles"], catalog["tiles"]);
    }
}
