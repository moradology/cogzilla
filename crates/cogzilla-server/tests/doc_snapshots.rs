//! Pins the metadata documents each route family returns for local fixtures.
//!
//! Only what differs between runs or machines is replaced; see [`redact_text`]. Namespace
//! URIs, CRS URIs, `rel` URIs and version strings are constants and stay literal, so a wrong
//! one shows up in the snapshot.
//! Fractional numbers are rounded; see [`round_json_floats`] and [`round_text_floats`].
//! After an intended change, run `INSTA_UPDATE=always cargo test -p cogzilla-server --test doc_snapshots`,
//! then review the `.snap` diff in git.

mod common;

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use bytes::Bytes;
use cogzilla_server::TileEngine;
use cogzilla_zarr::fixture::ZarrFixtureBuilder;
use common::{GeoTiffBuilder, TempDir, fixture_str, get_hdrs, test_engine};
use hyper::StatusCode;
use serde_json::{Value, json};

/// The `Host` header every request in this file sends. The requests carry no scheme and no
/// forwarding headers, so the server's own links must start with exactly `http://` + this.
const SERVER_HOST: &str = "doc-snapshots.test:8080";

/// The directory name every fixture lives under, inside a per-run temporary directory.
const FIXTURES_DIR: &str = "fixtures";

/// Replaces the two things that differ between runs, and nothing else:
///
/// - the server's own origin, matched as the exact string `http://` + [`SERVER_HOST`], becomes
///   `http://SERVER`. Any other scheme, host or port is left as the server wrote it.
/// - the absolute path of this run's fixture directory (`fixtures`, when the document was
///   built from one) becomes `FIXTURES`. The path is matched in three spellings, and the
///   separator after it is kept, so they stay distinguishable: raw (`FIXTURES/a.tif`),
///   percent-encoded upper case (`FIXTURES%2Fa.tif`) and lower case (`FIXTURES%2fa.tif`).
///
/// Panics if the temporary directory's name or the checkout path still appears afterwards,
/// which would mean the server spelled a path in a way the list above does not cover.
fn redact_text(text: &str, fixtures: Option<&str>) -> String {
    let mut redacted = text.replace(&format!("http://{SERVER_HOST}"), "http://SERVER");
    if let Some(fixtures) = fixtures {
        assert!(fixtures.starts_with('/') && fixtures.ends_with(FIXTURES_DIR));
        for separator in ["/", "%2F", "%2f"] {
            redacted = redacted.replace(&fixtures.replace('/', separator), "FIXTURES");
        }
    }
    for run_specific in ["cogzilla_itest_", env!("CARGO_MANIFEST_DIR")] {
        assert!(
            !redacted.contains(run_specific),
            "{run_specific:?} left in a document after redaction:\n{redacted}"
        );
    }
    redacted
}

#[test]
fn redact_text_replaces_only_the_server_origin_and_the_fixture_directory() {
    let fixtures = "/tmp/run_1/fixtures";
    let text = concat!(
        "http://doc-snapshots.test:8080/cog/tiles?url=/tmp/run_1/fixtures/a.tif ",
        "http://doc-snapshots.test:8080/cog/tiles?url=%2Ftmp%2Frun_1%2Ffixtures%2Fa.tif ",
        "https://doc-snapshots.test:8080/x http://doc-snapshots.test/x ",
        "http://www.opengis.net/wmts/1.0 version=\"1.0.0\"",
    );
    assert_eq!(
        redact_text(text, Some(fixtures)),
        concat!(
            "http://SERVER/cog/tiles?url=FIXTURES/a.tif ",
            "http://SERVER/cog/tiles?url=FIXTURES%2Fa.tif ",
            "https://doc-snapshots.test:8080/x http://doc-snapshots.test/x ",
            "http://www.opengis.net/wmts/1.0 version=\"1.0.0\"",
        )
    );
}

fn redact_json(value: &mut Value, fixtures: Option<&str>) {
    match value {
        Value::String(text) => *text = redact_text(text, fixtures),
        Value::Array(values) => values.iter_mut().for_each(|v| redact_json(v, fixtures)),
        Value::Object(fields) => fields.values_mut().for_each(|v| redact_json(v, fixtures)),
        _ => {}
    }
}

/// Rounds every finite JSON number with a fractional part to 10 significant decimal digits.
/// Computed values (statistics, reprojected bounds) differ in their last digits between
/// macOS and Linux. Integers and whole-valued floats are left alone.
fn round_json_floats(value: &mut Value) {
    match value {
        Value::Array(values) => values.iter_mut().for_each(round_json_floats),
        Value::Object(fields) => fields.values_mut().for_each(round_json_floats),
        Value::Number(n) if n.is_f64() => {
            let x = n.as_f64().expect("JSON floating-point number");
            if x.is_finite() && x.fract() != 0.0 {
                let rounded = format!("{:.9e}", x).parse::<f64>().expect("rounded float");
                *n = serde_json::Number::from_f64(rounded).expect("finite rounded float");
            }
        }
        _ => {}
    }
}

async fn document(engine: &Arc<TileEngine>, uri: &str) -> Bytes {
    let response = get_hdrs(engine, uri, &[("host", SERVER_HOST)]).await;
    assert_eq!(
        response.status,
        StatusCode::OK,
        "GET {uri}: {}",
        String::from_utf8_lossy(&response.body)
    );
    response.body
}

/// The fixture directory of a fixture's temporary directory, as [`redact_text`] takes it.
fn fixtures_of(temp: &TempDir) -> String {
    temp.join(FIXTURES_DIR).to_string_lossy().into_owned()
}

async fn json_document(temp: Option<&TempDir>, uri: &str) -> Value {
    json_document_with_engine(&test_engine(), temp, uri).await
}

async fn json_document_with_engine(
    engine: &Arc<TileEngine>,
    temp: Option<&TempDir>,
    uri: &str,
) -> Value {
    let mut value =
        serde_json::from_slice(&document(engine, uri).await).expect("valid JSON response");
    redact_json(&mut value, temp.map(fixtures_of).as_deref());
    round_json_floats(&mut value);
    value
}

/// Rounds, to 10 significant decimal digits, every token of XML text that stands alone
/// between whitespace, quotes, `<`, `>` or `=`, consists only of digits, `.`, `-`, `+`, `e`
/// and `E`, contains a `.`, and parses to a finite number with a fractional part. That
/// covers bounding-box corners, whose last digits differ between macOS and Linux. Tokens
/// such as `1.0.0`, `2.0`, `559082264` or `EPSG:3857` are left alone.
fn round_text_floats(text: &str) -> String {
    let delimiter = |c: char| c.is_ascii_whitespace() || matches!(c, '"' | '\'' | '<' | '>' | '=');
    let mut rounded = String::with_capacity(text.len());
    for part in text.split_inclusive(delimiter) {
        let token = part.trim_end_matches(delimiter);
        let is_decimal = token.contains('.')
            && token
                .bytes()
                .all(|c| c.is_ascii_digit() || matches!(c, b'.' | b'-' | b'+' | b'e' | b'E'));
        match token.parse::<f64>() {
            Ok(x) if is_decimal && x.is_finite() && x.fract() != 0.0 => {
                let x = format!("{:.9e}", x).parse::<f64>().expect("rounded float");
                rounded.push_str(&x.to_string());
            }
            _ => rounded.push_str(token),
        }
        rounded.push_str(&part[token.len()..]);
    }
    rounded
}

async fn xml_document(temp: &TempDir, uri: &str) -> String {
    let body = document(&test_engine(), uri).await;
    let text = std::str::from_utf8(&body).expect("UTF-8 XML response");
    round_text_floats(&redact_text(text, Some(&fixtures_of(temp))))
}

#[test]
fn round_text_floats_rounds_only_standalone_fractions() {
    assert_eq!(
        round_text_floats("<a>-123.06919392437445 36.934637432158766</a>"),
        "<a>-123.0691939 36.93463743</a>"
    );
    assert_eq!(
        round_text_floats("<a>36.93463743215874</a>"),
        round_text_floats("<a>36.934637432158766</a>")
    );
    let untouched = r#"<a version="1.0.0" n="256">559082264 2.0 EPSG:3857 v1.2</a>"#;
    assert_eq!(round_text_floats(untouched), untouched);
}

fn temp_fixtures() -> (TempDir, PathBuf) {
    let temp = TempDir::new("doc_snapshots");
    let fixtures = temp.join(FIXTURES_DIR);
    fs::create_dir(&fixtures).unwrap();
    (temp, fixtures)
}

// The satellite COG from full_titiler_cog_api_surface_works_end_to_end.
fn cog_fixture() -> (TempDir, String) {
    let (temp, fixtures) = temp_fixtures();
    let path = fixtures.join("synth_sat_utm10n_rgb.tif");
    let mut tile = Vec::with_capacity(256 * 256 * 3 * 4);
    for y in 0..256u32 {
        for x in 0..256u32 {
            let b1 = 0.10 + 0.20 * (x as f32 / 255.0);
            let b2 = 0.08 + 0.15 * (y as f32 / 255.0);
            let b3 = 0.05 + 0.10 * ((x + y) as f32 / 510.0);
            for value in [b1, b2, b3] {
                tile.extend_from_slice(&value.to_le_bytes());
            }
        }
    }
    GeoTiffBuilder::new(2048, 2048)
        .bands(3)
        .bps(32)
        .sample_format(3)
        .photometric(2)
        .tiled(256, 256)
        .geo_projected(32610, 500_000.0, 4_211_440.0, 30.0)
        .nodata("NaN")
        .repeated_tile(tile, 64)
        .write(&path);
    (temp, path.to_string_lossy().into_owned())
}

// The local item and its single Zarr asset from stac_zarr_single_and_multivar_routes_and_metadata.
fn stac_fixture() -> (TempDir, String) {
    let (temp, fixtures) = temp_fixtures();
    let zarr = fixtures.join("single.zarr");
    let lons: Vec<f64> = (0..8).map(|c| 10.125 + (c as f64) * 0.25).collect();
    let lats: Vec<f64> = (0..8).map(|r| 21.875 - (r as f64) * 0.25).collect();
    let raw: Vec<u8> = (0..8)
        .flat_map(|r| (0..8).flat_map(move |c| (r as f32 * 10.0 + c as f32 + 1.0).to_le_bytes()))
        .collect();
    ZarrFixtureBuilder::v3()
        .coord_f64("lon", &lons, json!({"_ARRAY_DIMENSIONS": ["lon"]}))
        .coord_f64("lat", &lats, json!({"_ARRAY_DIMENSIONS": ["lat"]}))
        .array_meta(
            "temp",
            &[8, 8],
            &[8, 8],
            "float32",
            &["lat", "lon"],
            json!("NaN"),
            json!({"_ARRAY_DIMENSIONS": ["lat", "lon"]}),
        )
        .chunk("temp", &[0, 0], raw)
        .write_to_dir(&zarr);

    let path = fixtures.join("item.json");
    let item = json!({
        "type": "Feature", "stac_version": "1.0.0", "id": "zarr-only-item",
        "bbox": [10.0, 20.0, 12.0, 22.0],
        "geometry": { "type": "Polygon", "coordinates": [[[10.0, 20.0], [12.0, 20.0], [12.0, 22.0], [10.0, 22.0], [10.0, 20.0]]] },
        "properties": { "datetime": "2025-01-01T00:00:00Z" },
        "assets": { "temp_zarr": { "href": zarr.to_string_lossy(), "type": "application/vnd+zarr" } }
    });
    fs::write(&path, serde_json::to_vec(&item).unwrap()).unwrap();
    (temp, path.to_string_lossy().into_owned())
}

// The local MosaicJSON and DEM from full_titiler_cog_api_surface_works_end_to_end.
fn mosaicjson_fixture() -> (TempDir, String) {
    let (temp, fixtures) = temp_fixtures();
    let merc = fixtures.join("synth_merc_dem.tif");
    let mut tiles = Vec::with_capacity(16);
    for ty in 0..4u32 {
        for tx in 0..4u32 {
            let mut tile = Vec::with_capacity(128 * 128 * 4);
            for py in 0..128u32 {
                for px in 0..128u32 {
                    let gx = (tx * 128 + px) as f32;
                    let gy = (ty * 128 + py) as f32;
                    let elev = 1000.0 + 300.0 * (gx * 0.05).sin() * (gy * 0.07).cos() + gx * 0.5;
                    tile.extend_from_slice(&elev.to_le_bytes());
                }
            }
            tiles.push(tile);
        }
    }
    GeoTiffBuilder::new(512, 512)
        .bps(32)
        .sample_format(3)
        .tiled(128, 128)
        .geo_bbox(
            3857,
            [-13_680_000.0, 4_520_000.0, -13_580_000.0, 4_620_000.0],
        )
        .nodata("NaN")
        .tiles_bytes(tiles)
        .write(&merc);

    let qk = cogzilla_server::tile_to_quadkey(12, 655, 1583);
    let mosaic = json!({
        "mosaicjson": "0.0.3", "minzoom": 10, "maxzoom": 16, "quadkey_zoom": 12,
        "bounds": [-123.0, 37.0, -122.0, 38.0],
        "tiles": { qk: [merc.to_string_lossy(), "/nonexistent_bg.tif"] }
    });
    let path = fixtures.join("test_mosaic.json");
    fs::write(&path, serde_json::to_vec(&mosaic).unwrap()).unwrap();
    (temp, path.to_string_lossy().into_owned())
}

fn quoted_fixture_uri(path: &str, url: &str) -> String {
    let mut uri = reqwest::Url::parse(&format!("http://localhost{path}")).unwrap();
    uri.query_pairs_mut().append_pair("url", url);
    format!("{}?{}", uri.path(), uri.query().unwrap())
}

// The local satellite mosaic from ensure_mosaicjson_fixture in titiler_diff_oracle.py.
fn satellite_mosaic_fixture() -> (TempDir, String) {
    let (temp, fixtures) = temp_fixtures();
    let satellite = fixture_str("satellite_utm10n_rgb_zstd_p3.tif");
    let mut tiles = serde_json::Map::new();
    for x in 651..654 {
        for y in 1582..1585 {
            tiles.insert(
                cogzilla_server::tile_to_quadkey(12, x, y),
                json!([satellite]),
            );
        }
    }
    let mosaic = json!({
        "mosaicjson": "0.0.2", "name": "cogzilla_oracle_satellite", "version": "1.0.0",
        "minzoom": 10, "maxzoom": 14, "quadkey_zoom": 12,
        "bounds": [-123.0, 37.5, -122.3, 38.0], "center": [-122.65, 37.75, 12],
        "tiles": tiles
    });
    let path = fixtures.join("satellite_mosaic.json");
    fs::write(&path, serde_json::to_vec(&mosaic).unwrap()).unwrap();
    (temp, path.to_string_lossy().into_owned())
}

// The W28 mosaic and its RGB raster from adversarial_diff_oracle.py, used by its W106 bounds case.
fn mosaicjson_bounds_fixture() -> (TempDir, String) {
    let (temp, fixtures) = temp_fixtures();
    let bounds = [-122.5, 37.5, -122.0, 38.0];
    let raster = fixtures.join("wms_hole.tif");
    let mut tiles = Vec::with_capacity(4);
    for ty in 0..2 {
        for tx in 0..2 {
            let mut rgb = Vec::with_capacity(64 * 64 * 3);
            for y in ty * 64..(ty + 1) * 64 {
                for x in tx * 64..(tx + 1) * 64 {
                    let pixel = if (48..80).contains(&x) && (48..80).contains(&y) {
                        [0, 0, 0]
                    } else {
                        [
                            ((x * 2 % 255) as u8).max(1),
                            ((y * 2 % 255) as u8).max(1),
                            (((x + y) % 255) as u8).max(1),
                        ]
                    };
                    rgb.extend_from_slice(&pixel);
                }
            }
            tiles.push(cogzilla_codec::compress_zlib(&rgb).unwrap());
        }
    }
    GeoTiffBuilder::new(128, 128)
        .bands(3)
        .photometric(2)
        .compression(8)
        .tiled(64, 64)
        .geo_4326_bbox(bounds)
        .nodata("0")
        .tiles_bytes(tiles)
        .write(&raster);

    // The oracle's WebMercatorQuad z=10 samples fall in these four tiles.
    let tiles: serde_json::Map<String, Value> =
        ["0230102033", "0230102122", "0230102211", "0230102300"]
            .into_iter()
            .map(|key| (key.to_string(), json!([raster.to_string_lossy()])))
            .collect();
    let mosaic = json!({
        "mosaicjson": "0.0.3", "minzoom": 8, "maxzoom": 14,
        "bounds": bounds, "quadkey_zoom": 10, "tiles": tiles
    });
    let path = fixtures.join("w28_mosaic.json");
    fs::write(&path, serde_json::to_vec(&mosaic).unwrap()).unwrap();
    (temp, path.to_string_lossy().into_owned())
}

// The locally registered W113 FeatureCollection and scenes from adversarial_diff_oracle.py.
fn named_mosaic_fixture() -> (TempDir, PathBuf) {
    let (temp, fixtures) = temp_fixtures();
    let mut features = Vec::new();
    for (id, pixel, [west, south, east, north], datetime) in [
        (
            "lo",
            55,
            [-122.5, 37.5, -122.1, 38.0],
            "2026-01-02T00:00:00Z",
        ),
        (
            "hi",
            211,
            [-122.4, 37.5, -122.0, 38.0],
            "2026-01-01T00:00:00Z",
        ),
    ] {
        let bounds = [west, south, east, north];
        let raster = fixtures.join(format!("cat_{id}.tif"));
        GeoTiffBuilder::new(64, 64)
            .tiled(64, 64)
            .geo_4326_bbox(bounds)
            .pixels_bytes(vec![pixel; 64 * 64])
            .write(&raster);
        features.push(json!({
            "type": "Feature", "id": id, "bbox": bounds,
            "geometry": { "type": "Polygon", "coordinates": [[[west, south], [east, south], [east, north], [west, north], [west, south]]] },
            "properties": { "datetime": datetime },
            "assets": { "data": { "href": raster.to_string_lossy() } }
        }));
    }
    let path = fixtures.join("w113_catalog.json");
    fs::write(
        &path,
        json!({ "type": "FeatureCollection", "features": features }).to_string(),
    )
    .unwrap();
    (temp, path)
}

// The Zarr v2 store from zarr_metadata_routes_answer_for_v2_v3_sharded_and_3d_time.
fn zarr_metadata_fixture() -> (TempDir, String) {
    let (temp, fixtures) = temp_fixtures();
    let path = fixtures.join("v2_consolidated.zarr");
    let (w, h) = (128usize, 128usize);
    let xs: Vec<_> = (0..w)
        .flat_map(|i| (-122.5 + (i as f64 + 0.5) * (0.5 / w as f64)).to_le_bytes())
        .collect();
    let ys: Vec<_> = (0..h)
        .flat_map(|i| (38.0 - (i as f64 + 0.5) * (0.5 / h as f64)).to_le_bytes())
        .collect();
    let values: Vec<_> = (0..h * w)
        .flat_map(|i| (100.0 + (i % 128) as f32 * 5.0).to_le_bytes())
        .collect();
    for (name, bytes) in [("x/0", xs), ("y/0", ys), ("temp/0.0", values)] {
        let chunk = path.join(name);
        fs::create_dir_all(chunk.parent().unwrap()).unwrap();
        fs::write(chunk, bytes).unwrap();
    }
    let array = |shape: &[usize], dtype: &str| {
        json!({
            "zarr_format": 2, "shape": shape, "chunks": shape, "dtype": dtype,
            "compressor": null, "filters": null, "fill_value": "NaN"
        })
    };
    let metadata = json!({
        "zarr_consolidated_format": 1,
        "metadata": {
            ".zgroup": {"zarr_format": 2},
            ".zattrs": {"Conventions": "CF-1.8"},
            "x/.zarray": array(&[w], "<f8"),
            "x/.zattrs": {"_ARRAY_DIMENSIONS": ["x"], "units": "degrees_east"},
            "y/.zarray": array(&[h], "<f8"),
            "y/.zattrs": {"_ARRAY_DIMENSIONS": ["y"], "units": "degrees_north"},
            "temp/.zarray": array(&[h, w], "<f4"),
            "temp/.zattrs": {"_ARRAY_DIMENSIONS": ["y", "x"]}
        }
    });
    fs::write(
        path.join(".zmetadata"),
        serde_json::to_vec(&metadata).unwrap(),
    )
    .unwrap();
    (temp, path.to_string_lossy().into_owned())
}

// The Zarr v3 store from zarr_raster_routes_and_geotiff_twin_http_tile_parity.
fn zarr_twin_fixture() -> (TempDir, String) {
    let (temp, fixtures) = temp_fixtures();
    let path = fixtures.join("geotiff_twin.zarr");
    let (w, h) = (128usize, 128usize);
    let (mx0, my0, mx1, my1) = (-13_700_000.0, 4_430_000.0, -13_550_000.0, 4_620_000.0);
    let dx = (mx1 - mx0) / w as f64;
    let dy = (my1 - my0) / h as f64;
    let raw: Vec<u8> = (0..h)
        .flat_map(|gy| {
            (0..w).flat_map(move |gx| (100.0 + (gx as f32) * 3.0 + (gy as f32) * 3.0).to_le_bytes())
        })
        .collect();
    let wkt = r#"PROJCS["WGS 84 / Pseudo-Mercator",AUTHORITY["EPSG","3857"]]"#;
    let xs: Vec<f64> = (0..w).map(|i| mx0 + (i as f64 + 0.5) * dx).collect();
    let ys: Vec<f64> = (0..h).map(|i| my1 - (i as f64 + 0.5) * dy).collect();
    ZarrFixtureBuilder::v3()
        .group_attrs(json!({"Conventions": "CF-1.8"}))
        .array_meta(
            "spatial_ref",
            &[],
            &[],
            "int64",
            &[],
            json!(0),
            json!({"crs_wkt": wkt, "spatial_ref": wkt}),
        )
        .coord_f64("x", &xs, json!({"_ARRAY_DIMENSIONS": ["x"], "units": "m"}))
        .coord_f64("y", &ys, json!({"_ARRAY_DIMENSIONS": ["y"], "units": "m"}))
        .array_meta(
            "data",
            &[h as u64, w as u64],
            &[h as u64, w as u64],
            "float32",
            &["y", "x"],
            json!("NaN"),
            json!({"_ARRAY_DIMENSIONS": ["y", "x"], "grid_mapping": "spatial_ref"}),
        )
        .chunk("data", &[0, 0], raw)
        .write_to_dir(&path);
    (temp, path.to_string_lossy().into_owned())
}

#[tokio::test]
async fn snap_cog_info() {
    let (temp, url) = cog_fixture();
    insta::assert_json_snapshot!(json_document(Some(&temp), &format!("/cog/info?url={url}")).await);
}

#[tokio::test]
async fn snap_cog_info_geojson() {
    let (temp, url) = cog_fixture();
    insta::assert_json_snapshot!(
        json_document(Some(&temp), &format!("/cog/info.geojson?url={url}")).await
    );
}

#[tokio::test]
async fn snap_cog_bounds() {
    let (temp, url) = cog_fixture();
    insta::assert_json_snapshot!(
        json_document(Some(&temp), &format!("/cog/bounds?url={url}&crs=epsg:3857")).await
    );
}

#[tokio::test]
async fn snap_cog_statistics() {
    let (temp, url) = cog_fixture();
    insta::assert_json_snapshot!(
        json_document(
            Some(&temp),
            &format!("/cog/statistics?url={url}&max_size=512")
        )
        .await
    );
}

#[tokio::test]
async fn snap_cog_tilejson() {
    let (temp, url) = cog_fixture();
    insta::assert_json_snapshot!(
        json_document(
            Some(&temp),
            &format!("/cog/WebMercatorQuad/tilejson.json?url={url}")
        )
        .await
    );
}

#[tokio::test]
async fn snap_cog_wmts_capabilities() {
    let (temp, url) = cog_fixture();
    insta::assert_snapshot!(
        xml_document(
            &temp,
            &format!("/cog/WebMercatorQuad/WMTSCapabilities.xml?url={url}&tile_scale=1")
        )
        .await
    );
}

#[tokio::test]
async fn snap_stac_info() {
    let (temp, url) = stac_fixture();
    insta::assert_json_snapshot!(
        json_document(
            Some(&temp),
            &format!("/stac/info?url={url}&assets=temp_zarr")
        )
        .await
    );
}

#[tokio::test]
async fn snap_stac_info_geojson() {
    let (temp, url) = stac_fixture();
    insta::assert_json_snapshot!(
        json_document(
            Some(&temp),
            &format!("/stac/info.geojson?url={url}&assets=temp_zarr")
        )
        .await
    );
}

#[tokio::test]
async fn snap_stac_bounds() {
    let (temp, url) = stac_fixture();
    insta::assert_json_snapshot!(
        json_document(Some(&temp), &format!("/stac/bounds?url={url}")).await
    );
}

#[tokio::test]
async fn snap_stac_statistics() {
    let (temp, url) = stac_fixture();
    insta::assert_json_snapshot!(
        json_document(
            Some(&temp),
            &format!("/stac/statistics?url={url}&assets=temp_zarr")
        )
        .await
    );
}

#[tokio::test]
async fn snap_stac_tilejson() {
    let (temp, url) = stac_fixture();
    insta::assert_json_snapshot!(
        json_document(
            Some(&temp),
            &format!("/stac/tilejson.json?url={url}&assets=temp_zarr")
        )
        .await
    );
}

#[tokio::test]
async fn snap_stac_wmts_capabilities() {
    let (temp, url) = stac_fixture();
    insta::assert_snapshot!(
        xml_document(
            &temp,
            &format!("/stac/WMTSCapabilities.xml?url={url}&assets=temp_zarr")
        )
        .await
    );
}

#[tokio::test]
async fn snap_mosaicjson_info() {
    let (temp, url) = mosaicjson_fixture();
    insta::assert_json_snapshot!(
        json_document(Some(&temp), &format!("/mosaicjson/info?url={url}")).await
    );
}

#[tokio::test]
async fn snap_mosaicjson_info_geojson() {
    let (temp, url) = mosaicjson_fixture();
    insta::assert_json_snapshot!(
        json_document(Some(&temp), &format!("/mosaicjson/info.geojson?url={url}")).await
    );
}

#[tokio::test]
async fn snap_mosaicjson_bounds() {
    let (temp, url) = mosaicjson_bounds_fixture();
    insta::assert_json_snapshot!(
        json_document(Some(&temp), &quoted_fixture_uri("/mosaicjson/bounds", &url)).await
    );
}

#[tokio::test]
async fn snap_mosaicjson_statistics() {
    let (temp, url) = mosaicjson_fixture();
    insta::assert_json_snapshot!(
        json_document(
            Some(&temp),
            &format!("/mosaicjson/statistics?url={url}&max_size=128")
        )
        .await
    );
}

#[tokio::test]
async fn snap_mosaicjson_tilejson() {
    let (temp, url) = satellite_mosaic_fixture();
    let uri = quoted_fixture_uri("/mosaicjson/WebMercatorQuad/tilejson.json", &url);
    insta::assert_json_snapshot!(json_document(Some(&temp), &uri).await);
}

#[tokio::test]
async fn snap_mosaicjson_wmts_capabilities() {
    let (temp, url) = satellite_mosaic_fixture();
    let uri = quoted_fixture_uri("/mosaicjson/WebMercatorQuad/WMTSCapabilities.xml", &url);
    insta::assert_snapshot!(xml_document(&temp, &uri).await);
}

#[tokio::test]
async fn snap_mosaic_bounds() {
    let (temp, path) = named_mosaic_fixture();
    let engine = test_engine();
    engine.register_catalog(
        "demo",
        cogzilla_server::load_catalog_json_file(&path).unwrap(),
    );
    insta::assert_json_snapshot!(
        json_document_with_engine(&engine, Some(&temp), "/mosaic/demo/bounds").await
    );
}

#[tokio::test]
async fn snap_zarr_info() {
    let (temp, url) = zarr_metadata_fixture();
    insta::assert_json_snapshot!(
        json_document(Some(&temp), &format!("/zarr/info?url={url}")).await
    );
}

#[tokio::test]
async fn snap_zarr_info_geojson() {
    let (temp, url) = zarr_metadata_fixture();
    insta::assert_json_snapshot!(
        json_document(Some(&temp), &format!("/zarr/info.geojson?url={url}")).await
    );
}

#[tokio::test]
async fn snap_zarr_bounds() {
    let (temp, url) = zarr_metadata_fixture();
    insta::assert_json_snapshot!(
        json_document(Some(&temp), &format!("/zarr/bounds?url={url}")).await
    );
}

#[tokio::test]
async fn snap_zarr_statistics() {
    let (temp, url) = zarr_twin_fixture();
    insta::assert_json_snapshot!(
        json_document(Some(&temp), &format!("/zarr/statistics?url={url}")).await
    );
}

#[tokio::test]
async fn snap_zarr_tilejson() {
    let (temp, url) = zarr_twin_fixture();
    insta::assert_json_snapshot!(
        json_document(
            Some(&temp),
            &format!("/zarr/WebMercatorQuad/tilejson.json?url={url}")
        )
        .await
    );
}

#[tokio::test]
async fn snap_zarr_wmts_capabilities() {
    let (temp, url) = zarr_twin_fixture();
    insta::assert_snapshot!(
        xml_document(
            &temp,
            &format!("/zarr/WebMercatorQuad/WMTSCapabilities.xml?url={url}")
        )
        .await
    );
}

#[tokio::test]
async fn snap_root_tile_matrix_sets() {
    insta::assert_json_snapshot!(json_document(None, "/tileMatrixSets").await);
}

// GetMap formats include feature-gated image/avif and image/jxl; `wms_conformance` verifies
// the exact feature-gated format list under `--no-default-features`.
#[cfg(all(feature = "avif-encode", feature = "jxl-encode"))]
#[tokio::test]
async fn snap_cog_wms_capabilities_1_3_0() {
    let (temp, url) = cog_fixture();
    insta::assert_snapshot!(
        xml_document(
            &temp,
            &format!("/cog/wms?SERVICE=WMS&VERSION=1.3.0&REQUEST=GetCapabilities&url={url}")
        )
        .await
    );
}

#[cfg(all(feature = "avif-encode", feature = "jxl-encode"))]
#[tokio::test]
async fn snap_cog_wms_capabilities_1_1_1() {
    let (temp, url) = cog_fixture();
    insta::assert_snapshot!(
        xml_document(
            &temp,
            &format!("/cog/wms?SERVICE=WMS&VERSION=1.1.1&REQUEST=GetCapabilities&url={url}")
        )
        .await
    );
}

// OGC WMS 1.3.0 §6.2.4 (and WMS 1.1.1 §6.1.4): no VERSION gets the highest supported
// version, a supported one gets itself, an unknown one gets the highest supported version
// below it, and one below every supported version gets the lowest.
#[tokio::test]
async fn wms_getcapabilities_answers_in_the_negotiated_version() {
    let (_temp, url) = cog_fixture();
    let engine = test_engine();
    let v130 = ("<WMS_Capabilities version=\"1.3.0\"", "text/xml");
    let v111 = (
        "<WMT_MS_Capabilities version=\"1.1.1\"",
        "application/vnd.ogc.wms_xml",
    );
    for (version, (root, content_type)) in [
        ("", v130),
        ("&VERSION=1.3.0", v130),
        ("&VERSION=1.1.1", v111),
        ("&version=1.1.1", v111),
        ("&VERSION=1.2.0", v111),
        ("&VERSION=1.1.0", v111),
        ("&VERSION=1.0.0", v111),
        ("&VERSION=0.9", v111),
        ("&VERSION=1.3.1", v130),
        ("&VERSION=2.0.0", v130),
    ] {
        let uri = format!("/cog/wms?SERVICE=WMS&REQUEST=GetCapabilities&url={url}{version}");
        let response = get_hdrs(&engine, &uri, &[("host", SERVER_HOST)]).await;
        assert_eq!(response.status, StatusCode::OK, "{version}");
        let text = String::from_utf8_lossy(&response.body);
        assert!(text.contains(root), "{version}: {text}");
        assert_eq!(response.content_type(), Some(content_type), "{version}");
        // The two documents share no layer vocabulary.
        let (crs, srs) = (text.contains("<CRS>"), text.contains("<SRS>"));
        assert_eq!((crs, srs), (root == v130.0, root == v111.0), "{version}");
        assert_eq!(
            text.contains("<EX_GeographicBoundingBox>"),
            root == v130.0,
            "{version}"
        );
        assert_eq!(
            text.contains("<LatLonBoundingBox "),
            root == v111.0,
            "{version}"
        );
        assert_eq!(text.contains("CRS:84"), root == v130.0, "{version}");
    }
    let uri = format!("/cog/wms?SERVICE=WMS&REQUEST=GetCapabilities&VERSION=latest&url={url}");
    assert_eq!(
        get_hdrs(&engine, &uri, &[]).await.status,
        StatusCode::BAD_REQUEST
    );
}

/// The value of `name="..."` in an XML start tag.
fn xml_attribute<'a>(tag: &'a str, name: &str) -> &'a str {
    let start = tag
        .find(&format!("{name}=\""))
        .unwrap_or_else(|| panic!("{name} in {tag}"))
        + name.len()
        + 2;
    &tag[start..start + tag[start..].find('"').unwrap()]
}

// WMS 1.3.0 §7.2.4.6.8: "The server should provide BoundingBox information for at least the
// native CRS of the Layer", with x the first axis of that CRS (§6.7.4), "A Layer shall not
// provide a BoundingBox for a CRS it does not support" and "a Layer may support CRSs for which
// it does not provide a BoundingBox". The boxes are those of the first CRSs the layer lists
// (CRS:84, EPSG:4326, EPSG:3857 and the dataset's own; the TileMatrixSet ones that follow
// have none), and GetMap over each stated box returns the dataset's pixels.
#[tokio::test]
async fn wms_layer_bounding_boxes_are_of_crs_it_lists_and_serve_the_dataset() {
    let (_temp, url) = cog_fixture();
    let engine = test_engine();
    for (version, crs_element, crs_attribute) in [("1.3.0", "CRS", "CRS"), ("1.1.1", "SRS", "SRS")]
    {
        let uri =
            format!("/cog/wms?SERVICE=WMS&REQUEST=GetCapabilities&VERSION={version}&url={url}");
        let body = document(&engine, &uri).await;
        let text = std::str::from_utf8(&body).unwrap();
        let listed: Vec<&str> = text
            .split(&format!("<{crs_element}>"))
            .skip(1)
            .map(|rest| &rest[..rest.find('<').unwrap()])
            .collect();
        let boxes: Vec<&str> = text
            .split("<BoundingBox ")
            .skip(1)
            .map(|rest| &rest[..rest.find("/>").unwrap()])
            .collect();
        assert!(listed.contains(&"EPSG:32610"), "{version}: {listed:?}");
        let boxed: Vec<&str> = boxes
            .iter()
            .map(|tag| xml_attribute(tag, crs_attribute))
            .collect();
        assert_eq!(
            boxed.len(),
            if version == "1.3.0" { 4 } else { 3 },
            "{version}: {boxed:?}"
        );
        assert_eq!(listed[..boxed.len()], boxed, "{version}");
        // The fixture is 2048 x 2048 pixels of 30 m from (500000, 4211440) in EPSG:32610,
        // whose first axis is the easting; rasterio reports the same bounds.
        let native = boxes
            .iter()
            .find(|tag| xml_attribute(tag, crs_attribute) == "EPSG:32610")
            .unwrap();
        let corner = |name| xml_attribute(native, name).parse::<f64>().unwrap();
        assert_eq!(
            [
                corner("minx"),
                corner("miny"),
                corner("maxx"),
                corner("maxy")
            ],
            [500_000.0, 4_150_000.0, 561_440.0, 4_211_440.0],
            "{version}"
        );
        for tag in &boxes {
            let (crs, bbox) = (
                xml_attribute(tag, crs_attribute),
                ["minx", "miny", "maxx", "maxy"]
                    .map(|name| xml_attribute(tag, name))
                    .join(","),
            );
            let uri = format!(
                "/cog/wms?SERVICE=WMS&REQUEST=GetMap&VERSION={version}&LAYERS=cog&STYLES=&{crs_attribute}={crs}&BBOX={bbox}&WIDTH=64&HEIGHT=64&FORMAT=image/tiff&url={url}&bidx=1"
            );
            let response = get_hdrs(&engine, &uri, &[]).await;
            assert_eq!(
                response.status,
                StatusCode::OK,
                "{version} {crs}: {}",
                String::from_utf8_lossy(&response.body)
            );
            let values = geotiff_f32_values(&response.body);
            let valid = values.iter().filter(|v| !v.is_nan()).count();
            assert!(
                valid * 2 > values.len(),
                "{version} {crs} {bbox}: {valid} of {} pixels",
                values.len()
            );
        }
    }
}

/// The first sample of every pixel of an uncompressed, single-strip, pixel-interleaved
/// float32 GeoTIFF, as GetMap writes one (the data band, then a mask).
fn geotiff_f32_values(tiff: &[u8]) -> Vec<f32> {
    assert_eq!(&tiff[..4], b"II*\0");
    let u16_at = |at: usize| u16::from_le_bytes([tiff[at], tiff[at + 1]]) as usize;
    let u32_at = |at: usize| u32::from_le_bytes(tiff[at..at + 4].try_into().unwrap()) as usize;
    let ifd = u32_at(4);
    let mut tags = std::collections::HashMap::new();
    for entry in 0..u16_at(ifd) {
        let at = ifd + 2 + entry * 12;
        let value = if u16_at(at + 2) == 3 {
            u16_at(at + 8)
        } else {
            u32_at(at + 8)
        };
        tags.insert(u16_at(at), (u32_at(at + 4), value));
    }
    assert_eq!(
        (tags[&258].1, tags[&259].1, tags[&339].1),
        (32, 1, 3),
        "float32, uncompressed"
    );
    let ((strips, offset), (_, bytes)) = (tags[&273], tags[&279]);
    assert_eq!(strips, 1, "one strip");
    let samples = tags.get(&277).map_or(1, |tag| tag.1);
    assert!(
        samples == 1 || tags.get(&284).is_none_or(|tag| tag.1 == 1),
        "pixel-interleaved"
    );
    tiff[offset..offset + bytes]
        .chunks_exact(4 * samples)
        .map(|c| f32::from_le_bytes(c[..4].try_into().unwrap()))
        .collect()
}

// WMS 1.3.0 §6.7.3.3: "EPSG:4326 refers to WGS 84 geographic latitude, then longitude", and
// §6.7.3.2: CRS:84 is longitude then latitude. WMS 1.1.1 §6.5.5.1: BBOX for a geographic
// SRS is "minimum longitude, minimum latitude, maximum longitude, maximum latitude".
#[tokio::test]
async fn wms_getmap_reads_epsg_4326_bbox_in_the_axis_order_of_its_version() {
    let (_temp, url) = cog_fixture();
    let engine = test_engine();
    let (lon_lat, lat_lon) = ("-122.9,37.6,-122.5,37.8", "37.6,-122.9,37.8,-122.5");
    let map = |version: &'static str, crs: &'static str, bbox: &'static str| {
        let (engine, url) = (Arc::clone(&engine), url.clone());
        async move {
            let uri = format!(
                "/cog/wms?SERVICE=WMS&REQUEST=GetMap&VERSION={version}&LAYERS=cog&STYLES=&{crs}&BBOX={bbox}&WIDTH=64&HEIGHT=32&FORMAT=image/tiff&url={url}&bidx=1"
            );
            get_hdrs(&engine, &uri, &[]).await
        }
    };
    let reference = map("1.3.0", "CRS=CRS:84", lon_lat).await;
    assert_eq!(reference.status, StatusCode::OK);
    let reference = geotiff_f32_values(&reference.body);
    assert_eq!(reference.len(), 64 * 32);
    assert!(
        reference.iter().all(|v| !v.is_nan()),
        "the box lies inside the dataset"
    );
    for (version, crs, bbox) in [
        ("1.3.0", "CRS=EPSG:4326", lat_lon),
        ("1.1.1", "SRS=EPSG:4326", lon_lat),
        ("1.0.0", "SRS=EPSG:4326", lon_lat),
    ] {
        let response = map(version, crs, bbox).await;
        assert_eq!(response.status, StatusCode::OK, "{version} {crs}");
        assert_eq!(
            geotiff_f32_values(&response.body),
            reference,
            "{version} {crs} {bbox}"
        );
    }
    // The other order names a box with latitudes near -122: nothing of the dataset is in it.
    for (version, crs, bbox) in [
        ("1.3.0", "CRS=EPSG:4326", lon_lat),
        ("1.1.1", "SRS=EPSG:4326", lat_lon),
    ] {
        let response = map(version, crs, bbox).await;
        let nothing = response.status != StatusCode::OK
            || geotiff_f32_values(&response.body)
                .iter()
                .all(|v| v.is_nan());
        assert!(nothing, "{version} {crs} {bbox}: {}", response.status);
    }
}

/// Whether an OpenAPI path belongs to the pgSTAC route families, which the server documents
/// only when built with the `pgstac` feature.
fn is_pgstac_path(path: &str) -> bool {
    path.starts_with("/searches") || path.starts_with("/collections")
}

/// `/openapi.json` with `info.version` replaced by `VERSION` after checking that it is this
/// workspace's version: that field is the one place a document carries the crate version.
async fn openapi_document() -> Value {
    let mut spec = json_document(None, "/openapi.json").await;
    assert_eq!(spec["info"]["version"], env!("CARGO_PKG_VERSION"));
    spec["info"]["version"] = json!("VERSION");
    spec
}

/// A reduced form of the OpenAPI document. Pretty-printed in full it is about 54,000 lines,
/// nearly all of them the same few hundred parameters repeated under 199 operations. Kept:
///
/// - `openapi`, `info` and `components` in full;
/// - per operation: tags, summary, the request body in full, the parameter names in order
///   (`{name}` for a path parameter, a trailing `*` when required) and the response codes
///   with their content types;
/// - every distinct parameter object and every distinct (code, response object) pair, once.
///
/// Not pinned: which of two same-named parameters with different descriptions or schemas
/// an operation uses, and which operation a response description or schema belongs to.
fn openapi_digest(spec: &Value, keep_path: impl Fn(&str) -> bool) -> Value {
    use std::collections::{BTreeMap, BTreeSet};
    let mut operations = BTreeMap::new();
    let mut parameters = BTreeSet::new();
    let mut responses = BTreeSet::new();
    for (path, item) in spec["paths"].as_object().expect("paths object") {
        if !keep_path(path) {
            continue;
        }
        for (method, operation) in item.as_object().expect("path item object") {
            let mut operation = operation.as_object().expect("operation object").clone();
            let names: Vec<String> = match operation.remove("parameters") {
                Some(Value::Array(list)) => list
                    .iter()
                    .map(|parameter| {
                        parameters.insert(parameter.to_string());
                        let name = parameter["name"].as_str().expect("parameter name");
                        let name = match parameter["in"].as_str() {
                            Some("query") => name.to_string(),
                            Some("path") => format!("{{{name}}}"),
                            other => panic!("{method} {path}: parameter {name} in {other:?}"),
                        };
                        let required = parameter["required"] == json!(true);
                        format!("{name}{}", if required { "*" } else { "" })
                    })
                    .collect(),
                other => panic!("{method} {path}: parameters {other:?}"),
            };
            let codes: Vec<String> = match operation.remove("responses") {
                Some(Value::Object(by_code)) => by_code
                    .iter()
                    .map(|(code, response)| {
                        responses.insert(format!("{code} {response}"));
                        match response["content"].as_object() {
                            Some(content) => {
                                let types: Vec<&str> = content.keys().map(String::as_str).collect();
                                format!("{code} {}", types.join(","))
                            }
                            None => code.clone(),
                        }
                    })
                    .collect(),
                other => panic!("{method} {path}: responses {other:?}"),
            };
            operation.insert("parameters".into(), json!(names.join(" ")));
            operation.insert("responses".into(), json!(codes.join(" | ")));
            operations.insert(
                format!("{} {path}", method.to_uppercase()),
                Value::Object(operation),
            );
        }
    }
    let mut digest = spec.as_object().expect("OpenAPI object").clone();
    digest.remove("paths");
    digest.insert("operations".into(), json!(operations));
    digest.insert("distinct_parameters".into(), json!(parameters));
    digest.insert("distinct_responses".into(), json!(responses));
    Value::Object(digest)
}

// The document without the pgSTAC paths, which is the same in every feature set CI tests.
#[tokio::test]
async fn snap_openapi() {
    let spec = openapi_document().await;
    #[cfg(not(feature = "pgstac"))]
    assert!(
        !spec["paths"]
            .as_object()
            .expect("paths object")
            .keys()
            .any(|path| is_pgstac_path(path))
    );
    insta::assert_json_snapshot!(openapi_digest(&spec, |path| !is_pgstac_path(path)));
}

// The pgSTAC operations, in the same reduced form (without the parts `snap_openapi` pins).
#[cfg(feature = "pgstac")]
#[tokio::test]
async fn snap_openapi_pgstac_paths() {
    let spec = openapi_document().await;
    let mut digest = openapi_digest(&spec, is_pgstac_path);
    let digest = digest.as_object_mut().expect("digest object");
    digest.retain(|key, _| key != "openapi" && key != "info" && key != "components");
    assert!(
        !digest["operations"]
            .as_object()
            .expect("operations")
            .is_empty()
    );
    insta::assert_json_snapshot!(digest);
}

// OpenAPI 3.1.0, Path Item / Parameter Object: a path parameter's name "MUST correspond to a
// template expression occurring within the path field", and each templated segment needs
// one. Every operation of every family also states its responses.
#[tokio::test]
async fn openapi_operations_declare_their_path_parameters_and_responses() {
    let spec = openapi_document().await;
    let mut operations = 0;
    for (path, item) in spec["paths"].as_object().expect("paths object") {
        let mut templated: Vec<&str> = path
            .split('{')
            .skip(1)
            .map(|rest| rest.split_once('}').expect("closed template").0)
            .collect();
        templated.sort_unstable();
        for (method, operation) in item.as_object().expect("path item object") {
            operations += 1;
            let parameters = operation["parameters"]
                .as_array()
                .unwrap_or_else(|| panic!("{method} {path}: no parameters array"));
            let mut in_path: Vec<&str> = parameters
                .iter()
                .filter(|parameter| parameter["in"] == "path")
                .map(|parameter| {
                    assert_eq!(
                        parameter["required"],
                        json!(true),
                        "{method} {path}: {parameter}"
                    );
                    parameter["name"].as_str().expect("parameter name")
                })
                .collect();
            in_path.sort_unstable();
            assert_eq!(in_path, templated, "{method} {path}");
            let mut seen = std::collections::BTreeSet::new();
            for parameter in parameters {
                let key = (parameter["name"].as_str(), parameter["in"].as_str());
                assert!(
                    parameter["schema"].is_object(),
                    "{method} {path}: {parameter}"
                );
                assert!(seen.insert(key), "{method} {path}: {key:?} twice");
            }
            let responses = operation["responses"]
                .as_object()
                .unwrap_or_else(|| panic!("{method} {path}: no responses"));
            assert!(responses.contains_key("200"), "{method} {path}");
            assert!(
                operation["summary"].is_string() && operation["tags"].is_array(),
                "{method} {path}"
            );
            assert_eq!(
                operation.get("requestBody").is_some(),
                method == "post",
                "{method} {path}"
            );
        }
    }
    assert!(operations > 190, "{operations} operations");
    #[cfg(feature = "pgstac")]
    {
        let tile = &spec["paths"]["/searches/{search_id}/tiles/{tileMatrixSetId}/{z}/{x}/{y}.{format}"]
            ["get"];
        let named = |name: &str| {
            tile["parameters"]
                .as_array()
                .unwrap()
                .iter()
                .find(|p| p["name"] == name)
        };
        assert_eq!(named("assets").expect("assets")["required"], json!(true));
        for name in [
            "scan_limit",
            "items_limit",
            "pixel_selection",
            "rescale",
            "tilesize",
        ] {
            assert_eq!(
                named(name).unwrap_or_else(|| panic!("{name}"))["in"],
                "query"
            );
        }
        assert!(named("format").is_some_and(|p| p["in"] == "path"));
    }
}

// TiTiler's `/bounds` (0.19 to 0.24; 0.25 dropped the route) answered with the bounds and
// the CRS they are in: `http://www.opengis.net/def/crs/EPSG/0/4326`, or the `crs=` asked
// for. The reprojected numbers below are what titiler.core / titiler.xarray 0.24.2 return
// for the same grids.
#[tokio::test]
async fn bounds_documents_name_the_crs_of_their_bounds() {
    let wgs84 = "http://www.opengis.net/def/crs/EPSG/0/4326";
    let web_mercator = "http://www.opengis.net/def/crs/EPSG/0/3857";
    let engine = test_engine();
    let (_cog, cog) = cog_fixture();
    let (_stac, stac) = stac_fixture();
    let (_mosaicjson, mosaicjson) = mosaicjson_bounds_fixture();
    let (_zarr, zarr) = zarr_metadata_fixture();
    let (_named, named) = named_mosaic_fixture();
    engine.register_catalog(
        "demo",
        cogzilla_server::load_catalog_json_file(&named).unwrap(),
    );
    let mosaicjson = quoted_fixture_uri("/mosaicjson/bounds", &mosaicjson);
    let cases: [(String, [f64; 4], Option<[f64; 4]>); 5] = [
        (
            format!("/cog/bounds?url={cog}"),
            [
                -123.00000000000001,
                37.49487858304972,
                -122.29974823267558,
                38.05069716439784,
            ],
            Some([
                -13692297.36757265,
                4508312.805344957,
                -13614345.697407005,
                4586590.099473835,
            ]),
        ),
        (
            format!("/stac/bounds?url={stac}"),
            [10.0, 20.0, 12.0, 22.0],
            None,
        ),
        (mosaicjson, [-122.5, 37.5, -122.0, 38.0], None),
        (
            "/mosaic/demo/bounds?".to_string(),
            [-122.5, 37.5, -122.0, 38.0],
            None,
        ),
        (
            format!("/zarr/bounds?url={zarr}"),
            [-122.5, 37.5, -122.0, 38.0],
            Some([
                -13636637.622176014,
                4509031.393076654,
                -13580977.876779376,
                4579425.812870099,
            ]),
        ),
    ];
    let close = |got: &Value, want: [f64; 4], uri: &str| {
        let got: Vec<f64> = got
            .as_array()
            .expect("bounds")
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        assert_eq!(got.len(), 4, "{uri}");
        for (g, w) in got.iter().zip(want) {
            assert!(
                (g - w).abs() <= 1e-9 * w.abs().max(1.0),
                "{uri}: {got:?} is not {want:?}"
            );
        }
    };
    for (uri, degrees, metres) in cases {
        let plain = json_document_with_engine(&engine, None, &uri).await;
        assert_eq!(plain["crs"], wgs84, "{uri}");
        close(&plain["bounds"], degrees, &uri);
        for spelling in ["epsg:4326", "EPSG:4326"] {
            let asked =
                json_document_with_engine(&engine, None, &format!("{uri}&crs={spelling}")).await;
            assert_eq!(
                (&asked["crs"], &asked["bounds"]),
                (&json!(wgs84), &plain["bounds"]),
                "{uri} {spelling}"
            );
        }
        let uri = format!("{uri}&crs=epsg:3857");
        let projected = json_document_with_engine(&engine, None, &uri).await;
        assert_eq!(projected["crs"], web_mercator, "{uri}");
        let bounds = projected["bounds"].as_array().expect("bounds");
        assert!(
            bounds[0].as_f64().unwrap().abs() > 1e6,
            "{uri}: {bounds:?} are not metres"
        );
        if let Some(metres) = metres {
            close(&projected["bounds"], metres, &uri);
        }
    }
}

// titiler.xarray 2.4.1 `/info` names the CRS by its OGC URI, as TiTiler does for a COG.
#[tokio::test]
async fn zarr_info_names_its_crs_by_ogc_uri() {
    for (fixture, epsg) in [
        (zarr_metadata_fixture as fn() -> (TempDir, String), 4326),
        (zarr_twin_fixture, 3857),
    ] {
        let (temp, url) = fixture();
        let uri = format!("http://www.opengis.net/def/crs/EPSG/0/{epsg}");
        let info = json_document(Some(&temp), &format!("/zarr/info?url={url}")).await;
        assert_eq!(info["crs"], uri);
        let feature = json_document(Some(&temp), &format!("/zarr/info.geojson?url={url}")).await;
        assert_eq!(feature["properties"]["crs"], uri);
    }
    let (temp, url) = stac_fixture();
    let info = json_document(
        Some(&temp),
        &format!("/stac/info?url={url}&assets=temp_zarr"),
    )
    .await;
    assert_eq!(
        info["temp_zarr"]["crs"],
        "http://www.opengis.net/def/crs/EPSG/0/4326"
    );
}

/// A file or directory name with every character that has a meaning in a URL query or in
/// XML: `&` and `=` separate pairs, `#` starts a fragment, `+` and `%20` are both a space,
/// `%` starts an escape, `<`, `"`, `'` end XML text or an attribute, and `{z}` is a
/// placeholder in a tile URL template.
const AWKWARD_NAME: &str = "a&b=c #d+e %41f<g>\"h'{z}{x}";

fn copy_tree(from: &std::path::Path, to: &std::path::Path) {
    if from.is_dir() {
        fs::create_dir(to).unwrap();
        for entry in fs::read_dir(from).unwrap() {
            let entry = entry.unwrap();
            copy_tree(&entry.path(), &to.join(entry.file_name()));
        }
    } else {
        fs::copy(from, to).unwrap();
    }
}

/// RFC 3986 percent-encoding of everything but unreserved characters (a space is `%20`).
fn percent_encoded(text: &str) -> String {
    text.bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' => {
                (b as char).to_string()
            }
            _ => format!("%{b:02X}"),
        })
        .collect()
}

/// `application/x-www-form-urlencoded` encoding, as Python's `urlencode` writes it (a space
/// is `+`).
fn form_encoded(text: &str) -> String {
    reqwest::Url::parse_with_params("http://localhost/", [("k", text)])
        .unwrap()
        .query()
        .unwrap()[2..]
        .to_string()
}

fn xml_unescaped(text: &str) -> String {
    text.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&amp;", "&")
}

/// The XYZ tile of `tms` zoom `z` holding a WGS84 point (Web Mercator tiling).
fn web_mercator_tile(lon: f64, lat: f64, z: u32) -> (u32, u32) {
    let n = f64::from(1u32 << z);
    let x = (lon + 180.0) / 360.0 * n;
    let y = (1.0 - lat.to_radians().tan().asinh() / std::f64::consts::PI) / 2.0 * n;
    (x as u32, y as u32)
}

// A tile URL template is only useful if the URL it makes names the dataset the document was
// asked for. TiTiler 2.4.1 rebuilds the query with `urlencode`; cogzilla repeats the query
// it was sent. Either way the `url` in the template has to decode to the same name, the
// tile behind it has to be that dataset's, and inside WMTS XML the `&` between parameters
// has to be `&amp;`.
#[tokio::test]
async fn tile_templates_keep_an_awkwardly_named_dataset_url() {
    let engine = test_engine();
    type Fixture = fn() -> (TempDir, String);
    type TileTemplateCase<'a> = (&'a str, Fixture, &'a str, Option<(u32, u32, u32)>);
    let cases: [TileTemplateCase<'_>; 4] = [
        ("cog", cog_fixture, "&bidx=1&rescale=0,1", None),
        (
            "stac",
            stac_fixture,
            "&assets=temp_zarr&rescale=0,100",
            None,
        ),
        (
            "mosaicjson",
            mosaicjson_fixture,
            "&rescale=0,2000",
            Some((12, 655, 1583)),
        ),
        ("zarr", zarr_twin_fixture, "&rescale=0,1000", None),
    ];
    for (family, fixture, extra, tile) in cases {
        let (_temp, plain) = fixture();
        let plain_path = std::path::Path::new(&plain);
        let extension = plain_path
            .extension()
            .map(|e| format!(".{}", e.to_string_lossy()))
            .unwrap_or_default();
        let awkward_path = plain_path.with_file_name(format!("{AWKWARD_NAME}{extension}"));
        copy_tree(plain_path, &awkward_path);
        let awkward = awkward_path.to_string_lossy().into_owned();

        // Sent raw, the name is cut at its first `&`, in cogzilla as in TiTiler.
        let raw = get_hdrs(
            &engine,
            &format!(
                "/{family}/WebMercatorQuad/tilejson.json?url={}{extra}",
                awkward.replace(' ', "%20")
            ),
            &[],
        )
        .await;
        assert_ne!(raw.status, StatusCode::OK, "{family}: a raw url");

        // `{` and `}` reach a server unencoded from a browser (the WHATWG URL query
        // percent-encode set leaves them alone). In a template they would read as a placeholder.
        let braces = [(
            "braces",
            percent_encoded(&awkward)
                .replace("%7B", "{")
                .replace("%7D", "}"),
        )];
        assert!(braces[0].1.contains("{z}"));
        for (encoding, encoded) in [
            ("percent", percent_encoded(&awkward)),
            ("form", form_encoded(&awkward)),
        ]
        .into_iter()
        .chain(braces)
        {
            let context = format!("{family}, {encoding}-encoded");
            let query = format!("url={encoded}{extra}");
            let headers = [("host", SERVER_HOST)];
            let origin = format!("http://{SERVER_HOST}");

            let tilejson = get_hdrs(
                &engine,
                &format!("/{family}/WebMercatorQuad/tilejson.json?{query}"),
                &headers,
            )
            .await;
            assert_eq!(
                tilejson.status,
                StatusCode::OK,
                "{context}: {}",
                String::from_utf8_lossy(&tilejson.body)
            );
            let tilejson = tilejson.json();
            let (z, x, y) = tile.unwrap_or_else(|| {
                let z = tilejson["minzoom"].as_u64().unwrap() as u32;
                let center = &tilejson["center"];
                let (x, y) =
                    web_mercator_tile(center[0].as_f64().unwrap(), center[1].as_f64().unwrap(), z);
                (z, x, y)
            });
            let xyz_template = tilejson["tiles"][0].as_str().unwrap().to_string();

            let capabilities = get_hdrs(
                &engine,
                &format!("/{family}/WebMercatorQuad/WMTSCapabilities.xml?{query}"),
                &headers,
            )
            .await;
            assert_eq!(capabilities.status, StatusCode::OK, "{context}");
            let capabilities = String::from_utf8(capabilities.body.to_vec()).unwrap();
            // Well-formed where the query is repeated: every `&` starts one of XML's five
            // entities, and no `<` or `"` of the name is left inside an attribute.
            for (at, _) in capabilities.match_indices('&') {
                let rest = &capabilities[at..];
                assert!(
                    ["&amp;", "&lt;", "&gt;", "&quot;", "&apos;"]
                        .iter()
                        .any(|entity| rest.starts_with(entity)),
                    "{context}: bare & in WMTS XML at {}",
                    &rest[..rest.len().min(60)]
                );
            }
            let resource = capabilities
                .split("<ResourceURL ")
                .nth(1)
                .expect("ResourceURL");
            let resource = &resource[..resource.find("/>").unwrap()];
            assert!(!resource.contains('<'), "{context}: {resource}");
            let wmts_template = xml_unescaped(xml_attribute(resource, "template"))
                .replace("{TileMatrix}", "{z}")
                .replace("{TileCol}", "{x}")
                .replace("{TileRow}", "{y}");

            for (document, template) in [("TileJSON", xyz_template), ("WMTS", wmts_template)] {
                let context = format!("{context}, {document} template {template}");
                let filled = template
                    .replace("{z}", &z.to_string())
                    .replace("{x}", &x.to_string())
                    .replace("{y}", &y.to_string());
                assert!(!filled.contains(' '), "{context}");
                // An independent parser (the `url` crate) reads the same name out of it.
                let parsed =
                    reqwest::Url::parse(&filled).unwrap_or_else(|e| panic!("{context}: {e}"));
                let urls: Vec<String> = parsed
                    .query_pairs()
                    .filter(|(key, _)| key == "url")
                    .map(|(_, value)| value.into_owned())
                    .collect();
                assert_eq!(urls, std::slice::from_ref(&awkward), "{context}");

                let uri = filled
                    .strip_prefix(&origin)
                    .unwrap_or_else(|| panic!("{context}: origin"));
                let through_template = get_hdrs(&engine, uri, &[]).await;
                assert_eq!(
                    through_template.status,
                    StatusCode::OK,
                    "{context}: {}",
                    String::from_utf8_lossy(&through_template.body)
                );
                // The same request for the copy under its plain name returns the same tile.
                let mut plain_uri = parsed.clone();
                plain_uri
                    .query_pairs_mut()
                    .clear()
                    .extend_pairs(parsed.query_pairs().map(|(key, value)| {
                        if key == "url" {
                            (key, plain.as_str().into())
                        } else {
                            (key, value)
                        }
                    }));
                let plain_tile = get_hdrs(
                    &engine,
                    &format!("{}?{}", plain_uri.path(), plain_uri.query().unwrap()),
                    &[],
                )
                .await;
                assert_eq!(plain_tile.status, StatusCode::OK, "{context}");
                assert!(plain_tile.body.len() > 100, "{context}");
                assert_eq!(through_template.body, plain_tile.body, "{context}");
            }
        }
    }
}
