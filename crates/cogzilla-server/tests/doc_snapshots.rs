//! Pins the metadata documents each route family returns for local fixtures.
//! Redacts URL schemes and authorities to mask request origins, absolute fixture
//! roots to mask checkout and temporary paths, and the package version to avoid
//! release-only diffs. Rounds fractional numbers, in JSON values and in XML text,
//! to 10 significant decimal digits to absorb platform-dependent differences in
//! the last digits.
//! After an intended change, run `INSTA_UPDATE=always cargo test -p cogzilla-server --test doc_snapshots`,
//! then review the `.snap` diff in git.

mod common;

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use bytes::Bytes;
use cogzilla_server::TileEngine;
use common::{
    GeoTiffBuilder, TempDir, fixture_str, get, test_engine, write_zarr_v3_array_raw,
    write_zarr_v3_coord_f64, write_zarr_v3_group,
};
use hyper::{StatusCode, http::uri::Authority};
use serde_json::{Value, json};

fn redact_text(text: &str) -> String {
    let delimiter =
        |c: char| c.is_ascii_whitespace() || matches!(c, '"' | '\'' | '<' | '>' | '=' | '&');
    let mut redacted = String::with_capacity(text.len());
    for part in text.split_inclusive(delimiter) {
        let token = part.trim_end_matches(delimiter);
        let url_suffix = token.split_once("://").and_then(|(scheme, rest)| {
            if !scheme.starts_with(|c: char| c.is_ascii_alphabetic())
                || !scheme
                    .bytes()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'+' | b'-' | b'.'))
            {
                return None;
            }
            let end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
            rest[..end].parse::<Authority>().ok()?;
            Some(&rest[end..])
        });
        if let Some(suffix) = url_suffix {
            redacted.push_str("http://HOST");
            redacted.push_str(suffix);
        } else if let Some(suffix) = [
            ("/", "/fixtures/"),
            ("%2F", "%2Ffixtures%2F"),
            ("%2f", "%2ffixtures%2f"),
        ]
        .into_iter()
        .find_map(|(root, directory)| {
            if token.starts_with(root) {
                token.split_once(directory).map(|(_, suffix)| suffix)
            } else {
                None
            }
        }) {
            redacted.push_str("FIXTURES/");
            redacted.push_str(suffix);
        } else if token == env!("CARGO_PKG_VERSION") {
            redacted.push_str("VERSION");
        } else if token.strip_prefix('v') == Some(env!("CARGO_PKG_VERSION")) {
            redacted.push_str("vVERSION");
        } else {
            redacted.push_str(token);
        }
        redacted.push_str(&part[token.len()..]);
    }
    redacted
}

fn redact_json(value: &mut Value) {
    match value {
        Value::String(text) => *text = redact_text(text),
        Value::Array(values) => values.iter_mut().for_each(redact_json),
        Value::Object(fields) => fields.values_mut().for_each(redact_json),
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
    let response = get(engine, uri).await;
    assert_eq!(
        response.status,
        StatusCode::OK,
        "GET {uri}: {}",
        String::from_utf8_lossy(&response.body)
    );
    response.body
}

async fn json_document(uri: &str) -> Value {
    json_document_with_engine(&test_engine(), uri).await
}

async fn json_document_with_engine(engine: &Arc<TileEngine>, uri: &str) -> Value {
    let mut value =
        serde_json::from_slice(&document(engine, uri).await).expect("valid JSON response");
    redact_json(&mut value);
    value
}

/// Rounds every fractional decimal number that stands alone between XML
/// delimiters, the same way `redact_json` rounds JSON numbers.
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

async fn xml_document(uri: &str) -> String {
    let body = document(&test_engine(), uri).await;
    let text = std::str::from_utf8(&body).expect("UTF-8 XML response");
    round_text_floats(&redact_text(text))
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
    let fixtures = temp.join("fixtures");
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
    write_zarr_v3_group(&zarr, json!({}));
    let lons: Vec<f64> = (0..8).map(|c| 10.125 + (c as f64) * 0.25).collect();
    let lats: Vec<f64> = (0..8).map(|r| 21.875 - (r as f64) * 0.25).collect();
    write_zarr_v3_coord_f64(&zarr, "lon", "lon", &lons, None);
    write_zarr_v3_coord_f64(&zarr, "lat", "lat", &lats, None);
    let raw: Vec<u8> = (0..8)
        .flat_map(|r| (0..8).flat_map(move |c| (r as f32 * 10.0 + c as f32 + 1.0).to_le_bytes()))
        .collect();
    write_zarr_v3_array_raw(
        &zarr,
        "temp",
        &[8, 8],
        "float32",
        &["lat", "lon"],
        json!("NaN"),
        None,
        &raw,
    );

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
    write_zarr_v3_group(&path, json!({"Conventions": "CF-1.8"}));
    let spatial_ref = path.join("spatial_ref");
    fs::create_dir(&spatial_ref).unwrap();
    let wkt = r#"PROJCS["WGS 84 / Pseudo-Mercator",AUTHORITY["EPSG","3857"]]"#;
    fs::write(
        spatial_ref.join("zarr.json"),
        json!({
            "zarr_format": 3, "node_type": "array", "shape": [], "data_type": "int64",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": []}},
            "chunk_key_encoding": {"name": "default"},
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "fill_value": 0,
            "attributes": {"crs_wkt": wkt, "spatial_ref": wkt}
        })
        .to_string(),
    )
    .unwrap();
    let xs: Vec<f64> = (0..w).map(|i| mx0 + (i as f64 + 0.5) * dx).collect();
    let ys: Vec<f64> = (0..h).map(|i| my1 - (i as f64 + 0.5) * dy).collect();
    write_zarr_v3_coord_f64(&path, "x", "x", &xs, Some("m"));
    write_zarr_v3_coord_f64(&path, "y", "y", &ys, Some("m"));
    write_zarr_v3_array_raw(
        &path,
        "data",
        &[h, w],
        "float32",
        &["y", "x"],
        json!("NaN"),
        Some(json!({"grid_mapping": "spatial_ref"})),
        &raw,
    );
    (temp, path.to_string_lossy().into_owned())
}

#[tokio::test]
async fn snap_cog_info() {
    let (_temp, url) = cog_fixture();
    insta::assert_json_snapshot!(json_document(&format!("/cog/info?url={url}")).await);
}

#[tokio::test]
async fn snap_cog_info_geojson() {
    let (_temp, url) = cog_fixture();
    insta::assert_json_snapshot!(json_document(&format!("/cog/info.geojson?url={url}")).await);
}

#[tokio::test]
async fn snap_cog_bounds() {
    let (_temp, url) = cog_fixture();
    insta::assert_json_snapshot!(
        json_document(&format!("/cog/bounds?url={url}&crs=epsg:3857")).await
    );
}

#[tokio::test]
async fn snap_cog_statistics() {
    let (_temp, url) = cog_fixture();
    insta::assert_json_snapshot!(
        json_document(&format!("/cog/statistics?url={url}&max_size=512")).await
    );
}

#[tokio::test]
async fn snap_cog_tilejson() {
    let (_temp, url) = cog_fixture();
    insta::assert_json_snapshot!(
        json_document(&format!("/cog/WebMercatorQuad/tilejson.json?url={url}")).await
    );
}

#[tokio::test]
async fn snap_cog_wmts_capabilities() {
    let (_temp, url) = cog_fixture();
    insta::assert_snapshot!(
        xml_document(&format!(
            "/cog/WebMercatorQuad/WMTSCapabilities.xml?url={url}&tile_scale=1"
        ))
        .await
    );
}

#[tokio::test]
async fn snap_stac_info() {
    let (_temp, url) = stac_fixture();
    insta::assert_json_snapshot!(
        json_document(&format!("/stac/info?url={url}&assets=temp_zarr")).await
    );
}

#[tokio::test]
async fn snap_stac_info_geojson() {
    let (_temp, url) = stac_fixture();
    insta::assert_json_snapshot!(
        json_document(&format!("/stac/info.geojson?url={url}&assets=temp_zarr")).await
    );
}

#[tokio::test]
async fn snap_stac_bounds() {
    let (_temp, url) = stac_fixture();
    insta::assert_json_snapshot!(json_document(&format!("/stac/bounds?url={url}")).await);
}

#[tokio::test]
async fn snap_stac_statistics() {
    let (_temp, url) = stac_fixture();
    insta::assert_json_snapshot!(
        json_document(&format!("/stac/statistics?url={url}&assets=temp_zarr")).await
    );
}

#[tokio::test]
async fn snap_stac_tilejson() {
    let (_temp, url) = stac_fixture();
    insta::assert_json_snapshot!(
        json_document(&format!("/stac/tilejson.json?url={url}&assets=temp_zarr")).await
    );
}

#[tokio::test]
async fn snap_stac_wmts_capabilities() {
    let (_temp, url) = stac_fixture();
    insta::assert_snapshot!(
        xml_document(&format!(
            "/stac/WMTSCapabilities.xml?url={url}&assets=temp_zarr"
        ))
        .await
    );
}

#[tokio::test]
async fn snap_mosaicjson_info() {
    let (_temp, url) = mosaicjson_fixture();
    insta::assert_json_snapshot!(json_document(&format!("/mosaicjson/info?url={url}")).await);
}

#[tokio::test]
async fn snap_mosaicjson_info_geojson() {
    let (_temp, url) = mosaicjson_fixture();
    insta::assert_json_snapshot!(
        json_document(&format!("/mosaicjson/info.geojson?url={url}")).await
    );
}

#[tokio::test]
async fn snap_mosaicjson_bounds() {
    let (_temp, url) = mosaicjson_bounds_fixture();
    insta::assert_json_snapshot!(
        json_document(&quoted_fixture_uri("/mosaicjson/bounds", &url)).await
    );
}

#[tokio::test]
async fn snap_mosaicjson_statistics() {
    let (_temp, url) = mosaicjson_fixture();
    insta::assert_json_snapshot!(
        json_document(&format!("/mosaicjson/statistics?url={url}&max_size=128")).await
    );
}

#[tokio::test]
async fn snap_mosaicjson_tilejson() {
    let (_temp, url) = satellite_mosaic_fixture();
    let uri = quoted_fixture_uri("/mosaicjson/WebMercatorQuad/tilejson.json", &url);
    insta::assert_json_snapshot!(json_document(&uri).await);
}

#[tokio::test]
async fn snap_mosaicjson_wmts_capabilities() {
    let (_temp, url) = satellite_mosaic_fixture();
    let uri = quoted_fixture_uri("/mosaicjson/WebMercatorQuad/WMTSCapabilities.xml", &url);
    insta::assert_snapshot!(xml_document(&uri).await);
}

#[tokio::test]
async fn snap_mosaic_bounds() {
    let (_temp, path) = named_mosaic_fixture();
    let engine = test_engine();
    engine.register_catalog(
        "demo",
        cogzilla_server::load_catalog_json_file(&path).unwrap(),
    );
    insta::assert_json_snapshot!(json_document_with_engine(&engine, "/mosaic/demo/bounds").await);
}

#[tokio::test]
async fn snap_zarr_info() {
    let (_temp, url) = zarr_metadata_fixture();
    insta::assert_json_snapshot!(json_document(&format!("/zarr/info?url={url}")).await);
}

#[tokio::test]
async fn snap_zarr_info_geojson() {
    let (_temp, url) = zarr_metadata_fixture();
    insta::assert_json_snapshot!(json_document(&format!("/zarr/info.geojson?url={url}")).await);
}

#[tokio::test]
async fn snap_zarr_bounds() {
    let (_temp, url) = zarr_metadata_fixture();
    insta::assert_json_snapshot!(json_document(&format!("/zarr/bounds?url={url}")).await);
}

#[tokio::test]
async fn snap_zarr_statistics() {
    let (_temp, url) = zarr_twin_fixture();
    insta::assert_json_snapshot!(json_document(&format!("/zarr/statistics?url={url}")).await);
}

#[tokio::test]
async fn snap_zarr_tilejson() {
    let (_temp, url) = zarr_twin_fixture();
    insta::assert_json_snapshot!(
        json_document(&format!("/zarr/WebMercatorQuad/tilejson.json?url={url}")).await
    );
}

#[tokio::test]
async fn snap_zarr_wmts_capabilities() {
    let (_temp, url) = zarr_twin_fixture();
    insta::assert_snapshot!(
        xml_document(&format!(
            "/zarr/WebMercatorQuad/WMTSCapabilities.xml?url={url}"
        ))
        .await
    );
}

#[tokio::test]
async fn snap_root_tile_matrix_sets() {
    insta::assert_json_snapshot!(json_document("/tileMatrixSets").await);
}
