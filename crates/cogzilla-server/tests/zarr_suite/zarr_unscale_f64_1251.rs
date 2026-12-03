//! Integration tests for GitHub issue #1251:
//! Double-precision CF `scale_factor` and `add_offset` packing on Zarr data variables
//! must agree across `/zarr/point`, `POST /zarr/points`, `/zarr/preview` / `/zarr/bbox` /
//! `/zarr/tiles` (`.npy` and `.tif`), and `/zarr/timeseries`.

use crate::common;
use common::{
    TempDir, get, post_json, test_engine, write_zarr_v3_coord_f64, write_zarr_v3_group,
};
use hyper::StatusCode;
use serde_json::{Value, json};
use std::fs;
use std::path::Path;

fn write_v3_int16_cube(
    dir: &Path,
    scale_factor: f64,
    add_offset: f64,
) {
    write_zarr_v3_group(dir, json!({}));
    write_zarr_v3_coord_f64(dir, "time", "time", &[0.0, 1.0], Some("days since 2020-01-01"));
    write_zarr_v3_coord_f64(dir, "lat", "lat", &[1.5, 0.5], Some("degrees_north"));
    write_zarr_v3_coord_f64(dir, "lon", "lon", &[0.5, 1.5, 2.5], Some("degrees_east"));

    let v_dir = dir.join("v");
    fs::create_dir_all(v_dir.join("c/0/0")).unwrap();
    let v_meta = json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [2, 2, 3],
        "data_type": "int16",
        "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [2, 2, 3] } },
        "chunk_key_encoding": { "name": "default", "configuration": { "separator": "/" } },
        "fill_value": -32768,
        "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
        "dimension_names": ["time", "lat", "lon"],
        "attributes": {
            "_ARRAY_DIMENSIONS": ["time", "lat", "lon"],
            "scale_factor": scale_factor,
            "add_offset": add_offset
        }
    });
    fs::write(v_dir.join("zarr.json"), serde_json::to_vec(&v_meta).unwrap()).unwrap();
    let raw: Vec<u8> = (1i16..=12i16).flat_map(i16::to_le_bytes).collect();
    fs::write(v_dir.join("c/0/0/0"), raw).unwrap();
}

fn decode_npy_f64(bytes: &[u8]) -> (String, Vec<f64>) {
    assert!(bytes.starts_with(b"\x93NUMPY"), "expected NPY magic header");
    let (hdr_len, start) = if bytes[6] == 1 {
        let n = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        (n, 10 + n)
    } else {
        let n = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        (n, 12 + n)
    };
    let hdr = std::str::from_utf8(&bytes[start - hdr_len..start])
        .unwrap()
        .to_string();
    assert!(
        hdr.contains("'<f8'") || hdr.contains("'float64'"),
        "expected float64 NPY header, got {hdr}"
    );
    let vals = bytes[start..]
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    (hdr, vals)
}

async fn get_ok_json(
    engine: &std::sync::Arc<cogzilla_server::engine::TileEngine>,
    uri: &str,
) -> Value {
    let r = get(engine, uri).await;
    assert_eq!(
        r.status,
        StatusCode::OK,
        "GET {uri} failed ({}): {}",
        r.status,
        String::from_utf8_lossy(&r.body)
    );
    serde_json::from_slice(&r.body).expect("valid JSON response")
}

async fn get_ok_bytes(
    engine: &std::sync::Arc<cogzilla_server::engine::TileEngine>,
    uri: &str,
) -> bytes::Bytes {
    let r = get(engine, uri).await;
    assert_eq!(
        r.status,
        StatusCode::OK,
        "GET {uri} failed ({}): {}",
        r.status,
        String::from_utf8_lossy(&r.body)
    );
    r.body
}

async fn assert_all_routes_match_f64(
    dir_name: &str,
    scale_factor: f64,
    add_offset: f64,
) {
    let tmp = TempDir::new(dir_name);
    let zdir = tmp.path().join("cube.zarr");
    write_v3_int16_cube(&zdir, scale_factor, add_offset);
    let zurl = zdir.to_string_lossy();
    let engine = test_engine();

    let expected_first = 1.0_f64 * scale_factor + add_offset;
    let expected_second_time = 7.0_f64 * scale_factor + add_offset;
    let expected_slice0: Vec<f64> = (1..=6)
        .map(|raw| (raw as f64) * scale_factor + add_offset)
        .collect();

    // 1. GET /zarr/point/0.5,1.5
    let pt = get_ok_json(
        &engine,
        &format!("/zarr/point/0.5,1.5?url={zurl}&variable=v&unscale=true&resampling=nearest"),
    )
    .await;
    let pt_val = pt["values"][0].as_f64().expect("point value f64");
    assert_eq!(
        pt_val, expected_first,
        "GET /zarr/point mismatch for scale={scale_factor}, offset={add_offset}"
    );

    // 2. POST /zarr/points
    let pts_body = json!({
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "properties": {},
            "geometry": { "type": "Point", "coordinates": [0.5, 1.5] }
        }]
    });
    let (pts_status, pts_json) = post_json(
        &engine,
        &format!("/zarr/points?url={zurl}&variable=v&unscale=true&resampling=nearest"),
        &pts_body,
    )
    .await;
    assert_eq!(pts_status, StatusCode::OK, "POST /zarr/points failed: {pts_json}");
    let pts_val = pts_json["values"][0][0]
        .as_f64()
        .expect("batch point value f64");
    assert_eq!(
        pts_val, expected_first,
        "POST /zarr/points mismatch for scale={scale_factor}, offset={add_offset}"
    );

    // 3. GET /zarr/preview/3x2.npy?return_mask=false
    let preview_npy = get_ok_bytes(
        &engine,
        &format!(
            "/zarr/preview/3x2.npy?url={zurl}&variable=v&unscale=true&resampling=nearest&return_mask=false"
        ),
    )
    .await;
    let (_hdr, preview_vals) = decode_npy_f64(&preview_npy);
    assert_eq!(preview_vals, expected_slice0, "preview .npy mismatch");

    // 4. GET /zarr/bbox/0,0,3,2/3x2.npy?return_mask=false
    let bbox_npy = get_ok_bytes(
        &engine,
        &format!(
            "/zarr/bbox/0,0,3,2/3x2.npy?url={zurl}&variable=v&unscale=true&resampling=nearest&return_mask=false"
        ),
    )
    .await;
    let (_hdr, bbox_vals) = decode_npy_f64(&bbox_npy);
    assert_eq!(bbox_vals, expected_slice0, "bbox .npy mismatch");

    // 5. GET /zarr/preview/3x2.tif?return_mask=false (64-bit IEEE float GeoTIFF)
    let preview_tif = get_ok_bytes(
        &engine,
        &format!(
            "/zarr/preview/3x2.tif?url={zurl}&variable=v&unscale=true&resampling=nearest&return_mask=false"
        ),
    )
    .await;
    let cog = cogzilla_tiff::parse_cog(&preview_tif).expect("parse preview GeoTIFF");
    let ifd = cog.full_res();
    assert_eq!(
        ifd.sample_type,
        cogzilla_raster::SampleType::Float64,
        "expected Float64 GeoTIFF"
    );
    let (off, cnt) = ifd.tile_byte_range(0, 0, 0).expect("first block byte range");
    let slice = &preview_tif[off as usize..(off as usize + cnt as usize)];
    let tile_h = ifd.block_height(0);
    let decoded =
        cogzilla_codec::decode_tile_rows_exact_unmasked(slice, &ifd.layout, None, tile_h)
            .expect("decode GeoTIFF block");
    let tif_vals: Vec<f64> = (0..6).map(|i| decoded.bands[0].data.get_f64(i)).collect();
    assert_eq!(tif_vals, expected_slice0, "preview .tif mismatch");

    // 6. GET /zarr/tiles/WorldCRS84Quad/0/1/0.npy?return_mask=false emits <f8
    let tile_npy = get_ok_bytes(
        &engine,
        &format!(
            "/zarr/tiles/WorldCRS84Quad/0/1/0.npy?url={zurl}&variable=v&unscale=true&resampling=nearest&return_mask=false"
        ),
    )
    .await;
    let (_tile_hdr, tile_vals) = decode_npy_f64(&tile_npy);
    assert!(
        tile_vals.contains(&expected_first),
        "expected tile .npy to contain exact f64 sample {expected_first}"
    );

    // 7. GET /zarr/timeseries/0.5,1.5
    let ts = get_ok_json(
        &engine,
        &format!("/zarr/timeseries/0.5,1.5?url={zurl}&variable=v&unscale=true&resampling=nearest"),
    )
    .await;
    let series = ts["series"].as_array().expect("timeseries array");
    assert_eq!(series.len(), 2);
    assert_eq!(
        series[0]["value"].as_f64().unwrap(),
        expected_first,
        "timeseries[0] mismatch"
    );
    assert_eq!(
        series[1]["value"].as_f64().unwrap(),
        expected_second_time,
        "timeseries[1] mismatch"
    );

    // 8. GET /zarr/statistics preserves f64 precision
    let stats = get_ok_json(
        &engine,
        &format!("/zarr/statistics?url={zurl}&variable=v&unscale=true"),
    )
    .await;
    assert_eq!(stats["b1"]["min"].as_f64().unwrap(), expected_slice0[0]);
    assert_eq!(stats["b1"]["max"].as_f64().unwrap(), expected_slice0[5]);

    // 9. Sanity check: unscale=false returns exact raw int16 value (1.0).
    let raw_pt = get_ok_json(
        &engine,
        &format!("/zarr/point/0.5,1.5?url={zurl}&variable=v&unscale=false&resampling=nearest"),
    )
    .await;
    assert_eq!(raw_pt["values"][0].as_f64().unwrap(), 1.0);
}

/// Issue #1251 exact reproduction: `scale_factor=1.0, add_offset=16777217.0` on `int16` 1..12.
/// First sample must be `16777218.0` across point, points, preview/bbox/tiles, and timeseries.
#[tokio::test]
async fn issue_1251_unit_scale_and_large_f64_offset_agree_across_all_routes() {
    assert_all_routes_match_f64("zarr_1251_offset", 1.0, 16_777_217.0).await;
}

/// Issue #1251 acceptance: non-unit scale AND double-precision offset agree across all routes.
#[tokio::test]
async fn issue_1251_non_unit_scale_and_f64_offset_agree_across_all_routes() {
    assert_all_routes_match_f64("zarr_1251_scale_offset_small", 0.0001, 16_777_217.0).await;
    assert_all_routes_match_f64("zarr_1251_scale_offset_mantissa", 1.0000001, 10_000_000.0).await;
}
