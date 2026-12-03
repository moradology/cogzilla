//! Integration tests for GitHub issue #1248:
//! CF `scale_factor` and `add_offset` packing on Zarr coordinate axes (1D spatial,
//! 1D time, offset-only, combined scale+offset, and independence from data `unscale`).

use crate::common;
use common::{TempDir, get, test_engine};
use hyper::StatusCode;
use serde_json::{Value, json};
use std::path::Path;

fn i16_le(vals: &[i16]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn f32_le(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn f64_le(vals: &[f64]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn write_zarr_v2_file(dir: &Path, rel: &str, bytes: &[u8]) {
    let p = dir.join(rel);
    if let Some(parent) = p.parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    std::fs::write(p, bytes).unwrap();
}

async fn get_json(engine: &std::sync::Arc<cogzilla_server::engine::TileEngine>, uri: &str) -> Value {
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

/// Issue #1248 reproduction 1:
/// `int16` longitude `[0, 2, 4]` with `scale_factor = 0.4` (decoded `[0.0, 0.8, 1.6]`),
/// north row samples `[11, 44, 77]` at latitude `1.5`.
/// Also verifies coordinate unpacking is independent of data `unscale=false` vs `unscale=true`.
#[tokio::test]
async fn issue_1248_packed_longitude_point_and_unscale_independence() {
    let tmp = TempDir::new("zarr_1248_lon");
    let zdir = tmp.path().join("packed_lon.zarr");

    // 2x3 grid: lat = [1.5, 0.5], lon = int16 [0, 2, 4] * 0.4 => [0.0, 0.8, 1.6]
    // Variable `v` has raw values [[11, 44, 77], [22, 55, 88]] and data scale_factor=2.0, add_offset=1.0.
    // Variable `v_raw` has raw values [[11, 44, 77], [22, 55, 88]] without data scaling.
    let zmeta = json!({
        "zarr_consolidated_format": 1,
        "metadata": {
            ".zgroup": { "zarr_format": 2 },
            ".zattrs": {},
            "lon/.zarray": {
                "zarr_format": 2, "shape": [3], "chunks": [3],
                "dtype": "<i2", "compressor": null, "fill_value": null, "order": "C", "filters": null
            },
            "lon/.zattrs": {
                "_ARRAY_DIMENSIONS": ["lon"],
                "standard_name": "longitude",
                "units": "degrees_east",
                "scale_factor": 0.4
            },
            "lat/.zarray": {
                "zarr_format": 2, "shape": [2], "chunks": [2],
                "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
            },
            "lat/.zattrs": {
                "_ARRAY_DIMENSIONS": ["lat"],
                "standard_name": "latitude",
                "units": "degrees_north"
            },
            "v/.zarray": {
                "zarr_format": 2, "shape": [2, 3], "chunks": [2, 3],
                "dtype": "<f4", "compressor": null, "fill_value": "NaN", "order": "C", "filters": null
            },
            "v/.zattrs": {
                "_ARRAY_DIMENSIONS": ["lat", "lon"]
            },
            "v_packed/.zarray": {
                "zarr_format": 2, "shape": [2, 3], "chunks": [2, 3],
                "dtype": "<i2", "compressor": null, "fill_value": null, "order": "C", "filters": null
            },
            "v_packed/.zattrs": {
                "_ARRAY_DIMENSIONS": ["lat", "lon"],
                "scale_factor": 2.0,
                "add_offset": 1.0
            }
        }
    });
    write_zarr_v2_file(&zdir, ".zmetadata", zmeta.to_string().as_bytes());
    write_zarr_v2_file(&zdir, "lon/0", &i16_le(&[0, 2, 4]));
    write_zarr_v2_file(&zdir, "lat/0", &f64_le(&[1.5, 0.5]));
    write_zarr_v2_file(&zdir, "v/0.0", &f32_le(&[11.0, 44.0, 77.0, 22.0, 55.0, 88.0]));
    write_zarr_v2_file(&zdir, "v_packed/0.0", &i16_le(&[11, 44, 77, 22, 55, 88]));

    let zurl = zdir.to_string_lossy();
    let engine = test_engine();

    // Direct reproduction: lon=0.8, lat=1.5 -> column 1 -> 44 (not 11!)
    let body = get_json(
        &engine,
        &format!("/zarr/point/0.8,1.5?url={zurl}&variable=v&resampling=nearest"),
    )
    .await;
    assert_eq!(body["values"][0].as_f64().unwrap(), 44.0);

    // Coordinate unpacking MUST still apply when unscale=false (data stays raw 44, not unscaled 89,
    // and still hits column 1 at lon=0.8 rather than column 0!).
    let body_raw = get_json(
        &engine,
        &format!("/zarr/point/0.8,1.5?url={zurl}&variable=v_packed&resampling=nearest&unscale=false"),
    )
    .await;
    assert_eq!(body_raw["values"][0].as_f64().unwrap(), 44.0);

    // With unscale=true, data band is unscaled (44 * 2 + 1 = 89) at the same unpacked lon=0.8.
    let body_unscaled = get_json(
        &engine,
        &format!("/zarr/point/0.8,1.5?url={zurl}&variable=v_packed&resampling=nearest&unscale=true"),
    )
    .await;
    assert_eq!(body_unscaled["values"][0].as_f64().unwrap(), 89.0);
}

/// Issue #1248 reproduction 2:
/// `int16` time `[0, 2, 4]` with `scale_factor = 0.5` and `units = "days since 2000-01-01"`
/// (decoded `[0.0, 1.0, 2.0]` -> `2000-01-01`, `2000-01-02`, `2000-01-03`),
/// time slices constant `11, 44, 77`.
#[tokio::test]
async fn issue_1248_packed_time_point_and_timeseries() {
    let tmp = TempDir::new("zarr_1248_time");
    let zdir = tmp.path().join("packed_time.zarr");

    let zmeta = json!({
        "zarr_consolidated_format": 1,
        "metadata": {
            ".zgroup": { "zarr_format": 2 },
            ".zattrs": {},
            "time/.zarray": {
                "zarr_format": 2, "shape": [3], "chunks": [3],
                "dtype": "<i2", "compressor": null, "fill_value": null, "order": "C", "filters": null
            },
            "time/.zattrs": {
                "_ARRAY_DIMENSIONS": ["time"],
                "units": "days since 2000-01-01",
                "scale_factor": 0.5
            },
            "lat/.zarray": {
                "zarr_format": 2, "shape": [2], "chunks": [2],
                "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
            },
            "lat/.zattrs": {
                "_ARRAY_DIMENSIONS": ["lat"],
                "standard_name": "latitude",
                "units": "degrees_north"
            },
            "lon/.zarray": {
                "zarr_format": 2, "shape": [2], "chunks": [2],
                "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
            },
            "lon/.zattrs": {
                "_ARRAY_DIMENSIONS": ["lon"],
                "standard_name": "longitude",
                "units": "degrees_east"
            },
            "v/.zarray": {
                "zarr_format": 2, "shape": [3, 2, 2], "chunks": [3, 2, 2],
                "dtype": "<f4", "compressor": null, "fill_value": "NaN", "order": "C", "filters": null
            },
            "v/.zattrs": {
                "_ARRAY_DIMENSIONS": ["time", "lat", "lon"]
            }
        }
    });
    write_zarr_v2_file(&zdir, ".zmetadata", zmeta.to_string().as_bytes());
    write_zarr_v2_file(&zdir, "time/0", &i16_le(&[0, 2, 4]));
    write_zarr_v2_file(&zdir, "lat/0", &f64_le(&[1.5, 0.5]));
    write_zarr_v2_file(&zdir, "lon/0", &f64_le(&[0.5, 1.5]));
    let mut data = Vec::with_capacity(12);
    data.extend_from_slice(&[11.0; 4]);
    data.extend_from_slice(&[44.0; 4]);
    data.extend_from_slice(&[77.0; 4]);
    write_zarr_v2_file(&zdir, "v/0.0.0", &f32_le(&data));

    let zurl = zdir.to_string_lossy();
    let engine = test_engine();

    // sel=time=2000-01-03 must select index 2 (value 77), NOT index 1 (value 44)!
    let pt = get_json(
        &engine,
        &format!("/zarr/point/0.5,1.5?url={zurl}&variable=v&sel=time=2000-01-03"),
    )
    .await;
    assert_eq!(pt["values"][0].as_f64().unwrap(), 77.0);

    // /zarr/timeseries must emit 2000-01-01, 2000-01-02, 2000-01-03 (NOT Jan 1, 3, 5).
    let ts = get_json(
        &engine,
        &format!("/zarr/timeseries/0.5,1.5?url={zurl}&variable=v"),
    )
    .await;
    let series = ts["series"].as_array().expect("series array");
    assert_eq!(series.len(), 3);
    let expected = [
        ("2000-01-01", 11.0),
        ("2000-01-02", 44.0),
        ("2000-01-03", 77.0),
    ];
    for (entry, (date_prefix, val)) in series.iter().zip(expected) {
        let t = entry["time"].as_str().expect("ISO time string");
        assert!(
            t.starts_with(date_prefix),
            "expected time starting with {date_prefix}, got {t}"
        );
        assert_eq!(entry["value"].as_f64().unwrap(), val);
    }

    // /zarr/info?show_times=true must also report decoded ISO dates.
    let info = get_json(
        &engine,
        &format!("/zarr/info?url={zurl}&variable=v&show_times=true"),
    )
    .await;
    let times = info["times"].as_array().expect("times array");
    assert_eq!(times.len(), 3);
    assert!(times[0].as_str().unwrap().starts_with("2000-01-01"));
    assert!(times[1].as_str().unwrap().starts_with("2000-01-02"));
    assert!(times[2].as_str().unwrap().starts_with("2000-01-03"));
}

/// Issue #1248 reproduction 3 & combined scale+offset:
/// - Offset-only spatial longitude (`int16` `[0, 1, 2]`, `add_offset = 10.0` -> `[10.0, 11.0, 12.0]`)
/// - Combined `scale_factor` + `add_offset` on latitude and non-spatial `level` axis.
#[tokio::test]
async fn issue_1248_offset_only_and_combined_scale_offset_axes() {
    let tmp = TempDir::new("zarr_1248_offset_combined");
    let zdir = tmp.path().join("offset_combined.zarr");

    // lon: int16 [0, 1, 2] with add_offset=10.0 (no scale_factor) -> [10.0, 11.0, 12.0]
    // lat: int16 [4, 2] with scale_factor=0.5, add_offset=20.0 -> [22.0, 21.0]
    // level: int16 [0, 2, 4] with scale_factor=2.5, add_offset=100.0 -> [100.0, 105.0, 110.0]
    let zmeta = json!({
        "zarr_consolidated_format": 1,
        "metadata": {
            ".zgroup": { "zarr_format": 2 },
            ".zattrs": {},
            "level/.zarray": {
                "zarr_format": 2, "shape": [3], "chunks": [3],
                "dtype": "<i2", "compressor": null, "fill_value": null, "order": "C", "filters": null
            },
            "level/.zattrs": {
                "_ARRAY_DIMENSIONS": ["level"],
                "scale_factor": 2.5,
                "add_offset": 100.0
            },
            "lat/.zarray": {
                "zarr_format": 2, "shape": [2], "chunks": [2],
                "dtype": "<i2", "compressor": null, "fill_value": null, "order": "C", "filters": null
            },
            "lat/.zattrs": {
                "_ARRAY_DIMENSIONS": ["lat"],
                "standard_name": "latitude",
                "units": "degrees_north",
                "scale_factor": 0.5,
                "add_offset": 20.0
            },
            "lon/.zarray": {
                "zarr_format": 2, "shape": [3], "chunks": [3],
                "dtype": "<i2", "compressor": null, "fill_value": null, "order": "C", "filters": null
            },
            "lon/.zattrs": {
                "_ARRAY_DIMENSIONS": ["lon"],
                "standard_name": "longitude",
                "units": "degrees_east",
                "add_offset": 10.0
            },
            "v/.zarray": {
                "zarr_format": 2, "shape": [3, 2, 3], "chunks": [3, 2, 3],
                "dtype": "<f4", "compressor": null, "fill_value": "NaN", "order": "C", "filters": null
            },
            "v/.zattrs": {
                "_ARRAY_DIMENSIONS": ["level", "lat", "lon"]
            }
        }
    });
    write_zarr_v2_file(&zdir, ".zmetadata", zmeta.to_string().as_bytes());
    write_zarr_v2_file(&zdir, "level/0", &i16_le(&[0, 2, 4]));
    write_zarr_v2_file(&zdir, "lat/0", &i16_le(&[4, 2]));
    write_zarr_v2_file(&zdir, "lon/0", &i16_le(&[0, 1, 2]));

    // Value encoding: 100 * level_idx + 10 * lat_idx + lon_idx
    let mut data = Vec::with_capacity(18);
    for l in 0..3 {
        for r in 0..2 {
            for c in 0..3 {
                data.push((l * 100 + r * 10 + c) as f32);
            }
        }
    }
    write_zarr_v2_file(&zdir, "v/0.0.0", &f32_le(&data));

    let zurl = zdir.to_string_lossy();
    let engine = test_engine();

    // level=105.0 (idx 1), lat=21.0 (idx 1), lon=12.0 (idx 2) -> 100 + 10 + 2 = 112.0
    let pt = get_json(
        &engine,
        &format!("/zarr/point/12.0,21.0?url={zurl}&variable=v&sel=level=105.0&resampling=nearest"),
    )
    .await;
    assert_eq!(pt["values"][0].as_f64().unwrap(), 112.0);

    // level=110.0 (idx 2), lat=22.0 (idx 0), lon=11.0 (idx 1) -> 200 + 0 + 1 = 201.0
    let pt2 = get_json(
        &engine,
        &format!("/zarr/point/11.0,22.0?url={zurl}&variable=v&sel=level=110.0&resampling=nearest"),
    )
    .await;
    assert_eq!(pt2["values"][0].as_f64().unwrap(), 201.0);
}
