//! Regression tests for GitHub issue #1300:
//! 1. Local Zarr stores (v2 & v3, consolidated & unconsolidated) with `--tile-cache-mb > 0`:
//!    chunk-only writes (`to_zarr(region=...)`) must take effect immediately on both
//!    `/zarr/tiles` and `/stac/tiles` with fresh pixels and a new `ETag`, never serving stale
//!    cached tiles or `304 Not Modified` for the old ETag.
//! 2. Unconsolidated local Zarr stores (v2 & v3): resizing an array (`<var>/.zarray` or
//!    `<var>/zarr.json` + coordinate array) without touching root `.zgroup` / `zarr.json` must
//!    immediately invalidate the cached hierarchy so `/zarr/info`, `bidx=3`, and `sel=time=...`
//!    reflect the new length without calling `POST /admin/clear-cache`.

use crate::common;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use cogzilla_server::engine::TileEngine;
use common::{TempDir, decode_png_rgba, get, get_hdrs, get_ok_json};
use hyper::StatusCode;
use serde_json::json;

fn f64_le(vals: &[f64]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn f32_le(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn engine_with_64mb_tile_cache() -> Arc<TileEngine> {
    Arc::new(TileEngine::with_store_and_tile_cache(
        Arc::new(cogzilla_tiler::deps::io::CogStore::new(16 * 1024 * 1024)),
        64 * 1024 * 1024,
    ))
}

fn center_pixel_r(png: &[u8]) -> u8 {
    let (w, h, rgba) = decode_png_rgba(png);
    let idx = (((h / 2) * w + (w / 2)) * 4) as usize;
    rgba[idx]
}

fn write_json(path: &Path, val: &serde_json::Value) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(path, serde_json::to_vec(val).unwrap()).unwrap();
}

/// Build a 2-D `[lat=4, lon=4]` global EPSG:4326 local Zarr v2 store (consolidated or not)
/// and return the path to the data chunk file `v/0.0`.
fn build_2d_zarr_v2(root: &Path, consolidated: bool, value: f32) -> PathBuf {
    let lats: Vec<f64> = (0..4).map(|i| 67.5 - (i as f64) * 45.0).collect();
    let lons: Vec<f64> = (0..4).map(|i| -135.0 + (i as f64) * 90.0).collect();

    let zgroup = json!({ "zarr_format": 2 });
    let root_attrs = json!({});
    let lat_zarray = json!({
        "zarr_format": 2,
        "shape": [4],
        "chunks": [4],
        "dtype": "<f8",
        "fill_value": "NaN",
        "order": "C",
        "dimension_separator": ".",
        "filters": null,
        "compressor": null
    });
    let lat_zattrs = json!({
        "_ARRAY_DIMENSIONS": ["lat"],
        "standard_name": "latitude",
        "units": "degrees_north"
    });
    let lon_zarray = json!({
        "zarr_format": 2,
        "shape": [4],
        "chunks": [4],
        "dtype": "<f8",
        "fill_value": "NaN",
        "order": "C",
        "dimension_separator": ".",
        "filters": null,
        "compressor": null
    });
    let lon_zattrs = json!({
        "_ARRAY_DIMENSIONS": ["lon"],
        "standard_name": "longitude",
        "units": "degrees_east"
    });
    let v_zarray = json!({
        "zarr_format": 2,
        "shape": [4, 4],
        "chunks": [4, 4],
        "dtype": "<f4",
        "fill_value": "NaN",
        "order": "C",
        "dimension_separator": ".",
        "filters": null,
        "compressor": null
    });
    let v_zattrs = json!({ "_ARRAY_DIMENSIONS": ["lat", "lon"] });

    write_json(&root.join(".zgroup"), &zgroup);
    write_json(&root.join(".zattrs"), &root_attrs);
    write_json(&root.join("lat/.zarray"), &lat_zarray);
    write_json(&root.join("lat/.zattrs"), &lat_zattrs);
    fs::write(root.join("lat/0"), f64_le(&lats)).unwrap();
    write_json(&root.join("lon/.zarray"), &lon_zarray);
    write_json(&root.join("lon/.zattrs"), &lon_zattrs);
    fs::write(root.join("lon/0"), f64_le(&lons)).unwrap();
    write_json(&root.join("v/.zarray"), &v_zarray);
    write_json(&root.join("v/.zattrs"), &v_zattrs);
    let chunk_path = root.join("v/0.0");
    fs::write(&chunk_path, f32_le(&[value; 16])).unwrap();

    if consolidated {
        let zmeta = json!({
            "zarr_consolidated_format": 1,
            "metadata": {
                ".zgroup": zgroup,
                ".zattrs": root_attrs,
                "lat/.zarray": lat_zarray,
                "lat/.zattrs": lat_zattrs,
                "lon/.zarray": lon_zarray,
                "lon/.zattrs": lon_zattrs,
                "v/.zarray": v_zarray,
                "v/.zattrs": v_zattrs
            }
        });
        write_json(&root.join(".zmetadata"), &zmeta);
    }

    chunk_path
}

/// Build a 2-D `[lat=4, lon=4]` global EPSG:4326 local Zarr v3 store (consolidated or not)
/// and return the path to the data chunk file `v/c/0/0`.
fn build_2d_zarr_v3(root: &Path, consolidated: bool, value: f32) -> PathBuf {
    let lats: Vec<f64> = (0..4).map(|i| 67.5 - (i as f64) * 45.0).collect();
    let lons: Vec<f64> = (0..4).map(|i| -135.0 + (i as f64) * 90.0).collect();

    let lat_meta = json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [4],
        "data_type": "float64",
        "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [4] } },
        "chunk_key_encoding": { "name": "default", "configuration": { "separator": "/" } },
        "fill_value": "NaN",
        "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
        "dimension_names": ["lat"],
        "attributes": { "standard_name": "latitude", "units": "degrees_north" }
    });
    let lon_meta = json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [4],
        "data_type": "float64",
        "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [4] } },
        "chunk_key_encoding": { "name": "default", "configuration": { "separator": "/" } },
        "fill_value": "NaN",
        "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
        "dimension_names": ["lon"],
        "attributes": { "standard_name": "longitude", "units": "degrees_east" }
    });
    let v_meta = json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [4, 4],
        "data_type": "float32",
        "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [4, 4] } },
        "chunk_key_encoding": { "name": "default", "configuration": { "separator": "/" } },
        "fill_value": "NaN",
        "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
        "dimension_names": ["lat", "lon"],
        "attributes": {}
    });

    let root_meta = if consolidated {
        json!({
            "zarr_format": 3,
            "node_type": "group",
            "attributes": {},
            "consolidated_metadata": {
                "kind": "inline",
                "must_understand": false,
                "metadata": {
                    "lat": lat_meta,
                    "lon": lon_meta,
                    "v": v_meta
                }
            }
        })
    } else {
        json!({
            "zarr_format": 3,
            "node_type": "group",
            "attributes": {}
        })
    };

    write_json(&root.join("zarr.json"), &root_meta);
    write_json(&root.join("lat/zarr.json"), &lat_meta);
    fs::create_dir_all(root.join("lat/c")).unwrap();
    fs::write(root.join("lat/c/0"), f64_le(&lats)).unwrap();

    write_json(&root.join("lon/zarr.json"), &lon_meta);
    fs::create_dir_all(root.join("lon/c")).unwrap();
    fs::write(root.join("lon/c/0"), f64_le(&lons)).unwrap();

    write_json(&root.join("v/zarr.json"), &v_meta);
    fs::create_dir_all(root.join("v/c/0")).unwrap();
    let chunk_path = root.join("v/c/0/0");
    fs::write(&chunk_path, f32_le(&[value; 16])).unwrap();

    chunk_path
}

fn write_zarr_stac_item(path: &Path, zarr_root: &Path) {
    let item = json!({
        "type": "Feature",
        "stac_version": "1.0.0",
        "id": "local-zarr-1300",
        "bbox": [-180.0, -85.0, 180.0, 85.0],
        "geometry": {
            "type": "Polygon",
            "coordinates": [[
                [-180.0, -85.0], [180.0, -85.0], [180.0, 85.0], [-180.0, 85.0], [-180.0, -85.0]
            ]]
        },
        "properties": { "datetime": "2020-01-01T00:00:00Z" },
        "assets": {
            "data": {
                "href": zarr_root.to_string_lossy(),
                "type": "application/vnd+zarr"
            }
        }
    });
    write_json(path, &item);
}

#[tokio::test]
async fn local_zarr_chunk_only_writes_bypass_tile_cache_for_zarr_and_stac_tiles() {
    let dir = TempDir::new("local_zarr_chunk_only_1300");
    let engine = engine_with_64mb_tile_cache();

    let cases = [
        ("v2_consolidated", false, true),
        ("v2_unconsolidated", false, false),
        ("v3_consolidated", true, true),
        ("v3_unconsolidated", true, false),
    ];

    for (label, is_v3, consolidated) in cases {
        let store_dir = dir.join(format!("{label}.zarr"));
        let chunk_path = if is_v3 {
            build_2d_zarr_v3(&store_dir, consolidated, 10.0)
        } else {
            build_2d_zarr_v2(&store_dir, consolidated, 10.0)
        };
        let item_path = dir.join(format!("{label}_item.json"));
        write_zarr_stac_item(&item_path, &store_dir);

        let zarr_uri = format!(
            "/zarr/tiles/WebMercatorQuad/0/0/0.png?url={}&variable=v&rescale=0,255",
            store_dir.display()
        );
        let stac_uri = format!(
            "/stac/tiles/WebMercatorQuad/0/0/0.png?url={}&assets=data&variable=v&rescale=0,255",
            item_path.display()
        );

        // 1. Cold requests return value 10 and deterministic ETags.
        let z1 = get(&engine, &zarr_uri).await;
        assert_eq!(z1.status, StatusCode::OK, "{label} zarr initial failed: {}", String::from_utf8_lossy(&z1.body));
        let z_px1 = center_pixel_r(&z1.body);
        assert!((z_px1 as i32 - 10).abs() <= 2, "{label} zarr expected ~10, got {z_px1}");
        let z_etag1 = z1.etag().expect("zarr tile must return ETag").to_string();

        let s1 = get(&engine, &stac_uri).await;
        assert_eq!(s1.status, StatusCode::OK, "{label} stac initial failed: {}", String::from_utf8_lossy(&s1.body));
        let s_px1 = center_pixel_r(&s1.body);
        assert!((s_px1 as i32 - 10).abs() <= 2, "{label} stac expected ~10, got {s_px1}");
        let s_etag1 = s1.etag().expect("stac tile must return ETag").to_string();

        // While chunk is unchanged, If-None-Match still returns 304.
        let z_304 = get_hdrs(&engine, &zarr_uri, &[("if-none-match", &z_etag1)]).await;
        assert_eq!(z_304.status, StatusCode::NOT_MODIFIED, "{label} unchanged zarr tile should 304");
        let s_304 = get_hdrs(&engine, &stac_uri, &[("if-none-match", &s_etag1)]).await;
        assert_eq!(s_304.status, StatusCode::NOT_MODIFIED, "{label} unchanged stac tile should 304");

        // 2. Chunk-only write in place (value 10 -> 150), leaving all metadata untouched.
        fs::write(&chunk_path, f32_le(&[150.0; 16])).unwrap();

        // 3. Next /zarr/tiles and /stac/tiles requests (even with old If-None-Match) MUST
        //    immediately serve 150 with a new ETag — no /admin/clear-cache needed.
        let z2 = get_hdrs(&engine, &zarr_uri, &[("if-none-match", &z_etag1)]).await;
        assert_eq!(z2.status, StatusCode::OK, "{label} updated zarr tile must not return 304");
        let z_px2 = center_pixel_r(&z2.body);
        assert!((z_px2 as i32 - 150).abs() <= 2, "{label} zarr expected ~150 after chunk write, got {z_px2}");
        let z_etag2 = z2.etag().expect("updated zarr tile must return ETag").to_string();
        assert_ne!(z_etag2, z_etag1, "{label} zarr ETag must change after chunk write");

        let s2 = get_hdrs(&engine, &stac_uri, &[("if-none-match", &s_etag1)]).await;
        assert_eq!(s2.status, StatusCode::OK, "{label} updated stac tile must not return 304");
        let s_px2 = center_pixel_r(&s2.body);
        assert!((s_px2 as i32 - 150).abs() <= 2, "{label} stac expected ~150 after chunk write, got {s_px2}");
        let s_etag2 = s2.etag().expect("updated stac tile must return ETag").to_string();
        assert_ne!(s_etag2, s_etag1, "{label} stac ETag must change after chunk write");
    }
}

/// Build an unconsolidated 3-D `[time=2, lat=4, lon=4]` local Zarr v2 store.
fn build_3d_unconsolidated_v2(root: &Path) {
    let lats: Vec<f64> = (0..4).map(|i| 67.5 - (i as f64) * 45.0).collect();
    let lons: Vec<f64> = (0..4).map(|i| -135.0 + (i as f64) * 90.0).collect();

    write_json(&root.join(".zgroup"), &json!({ "zarr_format": 2 }));
    write_json(&root.join(".zattrs"), &json!({}));

    write_json(
        &root.join("time/.zarray"),
        &json!({
            "zarr_format": 2,
            "shape": [2],
            "chunks": [10],
            "dtype": "<f8",
            "fill_value": "NaN",
            "order": "C",
            "dimension_separator": ".",
            "filters": null,
            "compressor": null
        }),
    );
    write_json(
        &root.join("time/.zattrs"),
        &json!({
            "_ARRAY_DIMENSIONS": ["time"],
            "units": "days since 2020-01-01",
            "calendar": "proleptic_gregorian"
        }),
    );
    fs::write(root.join("time/0"), f64_le(&[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])).unwrap();

    write_json(
        &root.join("lat/.zarray"),
        &json!({
            "zarr_format": 2,
            "shape": [4],
            "chunks": [4],
            "dtype": "<f8",
            "fill_value": "NaN",
            "order": "C",
            "dimension_separator": ".",
            "filters": null,
            "compressor": null
        }),
    );
    write_json(
        &root.join("lat/.zattrs"),
        &json!({ "_ARRAY_DIMENSIONS": ["lat"], "standard_name": "latitude", "units": "degrees_north" }),
    );
    fs::write(root.join("lat/0"), f64_le(&lats)).unwrap();

    write_json(
        &root.join("lon/.zarray"),
        &json!({
            "zarr_format": 2,
            "shape": [4],
            "chunks": [4],
            "dtype": "<f8",
            "fill_value": "NaN",
            "order": "C",
            "dimension_separator": ".",
            "filters": null,
            "compressor": null
        }),
    );
    write_json(
        &root.join("lon/.zattrs"),
        &json!({ "_ARRAY_DIMENSIONS": ["lon"], "standard_name": "longitude", "units": "degrees_east" }),
    );
    fs::write(root.join("lon/0"), f64_le(&lons)).unwrap();

    write_json(
        &root.join("v/.zarray"),
        &json!({
            "zarr_format": 2,
            "shape": [2, 4, 4],
            "chunks": [1, 4, 4],
            "dtype": "<f4",
            "fill_value": "NaN",
            "order": "C",
            "dimension_separator": ".",
            "filters": null,
            "compressor": null
        }),
    );
    write_json(
        &root.join("v/.zattrs"),
        &json!({ "_ARRAY_DIMENSIONS": ["time", "lat", "lon"] }),
    );
    fs::write(root.join("v/0.0.0"), f32_le(&[20.0; 16])).unwrap();
    fs::write(root.join("v/1.0.0"), f32_le(&[80.0; 16])).unwrap();
}

/// Resize the unconsolidated v2 store from `time=2` to `time=3` WITHOUT touching root `.zgroup`.
fn resize_3d_unconsolidated_v2(root: &Path) {
    // Sleep briefly so even filesystems with coarse mtime tick forward; also write pretty JSON
    // to ensure len changes in addition to mtime.
    std::thread::sleep(std::time::Duration::from_millis(10));
    fs::write(
        root.join("time/.zarray"),
        serde_json::to_vec_pretty(&json!({
            "zarr_format": 2,
            "shape": [3],
            "chunks": [10],
            "dtype": "<f8",
            "fill_value": "NaN",
            "order": "C",
            "dimension_separator": ".",
            "filters": null,
            "compressor": null
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(root.join("time/0"), f64_le(&[0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])).unwrap();

    fs::write(
        root.join("v/.zarray"),
        serde_json::to_vec_pretty(&json!({
            "zarr_format": 2,
            "shape": [3, 4, 4],
            "chunks": [1, 4, 4],
            "dtype": "<f4",
            "fill_value": "NaN",
            "order": "C",
            "dimension_separator": ".",
            "filters": null,
            "compressor": null
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(root.join("v/2.0.0"), f32_le(&[200.0; 16])).unwrap();
}

/// Build an unconsolidated 3-D `[time=2, lat=4, lon=4]` local Zarr v3 store.
fn build_3d_unconsolidated_v3(root: &Path) {
    let lats: Vec<f64> = (0..4).map(|i| 67.5 - (i as f64) * 45.0).collect();
    let lons: Vec<f64> = (0..4).map(|i| -135.0 + (i as f64) * 90.0).collect();

    write_json(
        &root.join("zarr.json"),
        &json!({ "zarr_format": 3, "node_type": "group", "attributes": {} }),
    );
    write_json(
        &root.join("time/zarr.json"),
        &json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [2],
            "data_type": "float64",
            "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [10] } },
            "chunk_key_encoding": { "name": "default", "configuration": { "separator": "/" } },
            "fill_value": "NaN",
            "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
            "dimension_names": ["time"],
            "attributes": { "units": "days since 2020-01-01", "calendar": "proleptic_gregorian" }
        }),
    );
    fs::create_dir_all(root.join("time/c")).unwrap();
    fs::write(root.join("time/c/0"), f64_le(&[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])).unwrap();

    write_json(
        &root.join("lat/zarr.json"),
        &json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [4],
            "data_type": "float64",
            "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [4] } },
            "chunk_key_encoding": { "name": "default", "configuration": { "separator": "/" } },
            "fill_value": "NaN",
            "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
            "dimension_names": ["lat"],
            "attributes": { "standard_name": "latitude", "units": "degrees_north" }
        }),
    );
    fs::create_dir_all(root.join("lat/c")).unwrap();
    fs::write(root.join("lat/c/0"), f64_le(&lats)).unwrap();

    write_json(
        &root.join("lon/zarr.json"),
        &json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [4],
            "data_type": "float64",
            "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [4] } },
            "chunk_key_encoding": { "name": "default", "configuration": { "separator": "/" } },
            "fill_value": "NaN",
            "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
            "dimension_names": ["lon"],
            "attributes": { "standard_name": "longitude", "units": "degrees_east" }
        }),
    );
    fs::create_dir_all(root.join("lon/c")).unwrap();
    fs::write(root.join("lon/c/0"), f64_le(&lons)).unwrap();

    write_json(
        &root.join("v/zarr.json"),
        &json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [2, 4, 4],
            "data_type": "float32",
            "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [1, 4, 4] } },
            "chunk_key_encoding": { "name": "default", "configuration": { "separator": "/" } },
            "fill_value": "NaN",
            "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
            "dimension_names": ["time", "lat", "lon"],
            "attributes": {}
        }),
    );
    fs::create_dir_all(root.join("v/c/0/0")).unwrap();
    fs::create_dir_all(root.join("v/c/1/0")).unwrap();
    fs::write(root.join("v/c/0/0/0"), f32_le(&[20.0; 16])).unwrap();
    fs::write(root.join("v/c/1/0/0"), f32_le(&[80.0; 16])).unwrap();
}

/// Resize the unconsolidated v3 store from `time=2` to `time=3` WITHOUT touching root `zarr.json`.
fn resize_3d_unconsolidated_v3(root: &Path) {
    std::thread::sleep(std::time::Duration::from_millis(10));
    fs::write(
        root.join("time/zarr.json"),
        serde_json::to_vec_pretty(&json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [3],
            "data_type": "float64",
            "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [10] } },
            "chunk_key_encoding": { "name": "default", "configuration": { "separator": "/" } },
            "fill_value": "NaN",
            "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
            "dimension_names": ["time"],
            "attributes": { "units": "days since 2020-01-01", "calendar": "proleptic_gregorian" }
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(root.join("time/c/0"), f64_le(&[0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])).unwrap();

    fs::write(
        root.join("v/zarr.json"),
        serde_json::to_vec_pretty(&json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [3, 4, 4],
            "data_type": "float32",
            "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [1, 4, 4] } },
            "chunk_key_encoding": { "name": "default", "configuration": { "separator": "/" } },
            "fill_value": "NaN",
            "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
            "dimension_names": ["time", "lat", "lon"],
            "attributes": {}
        }))
        .unwrap(),
    )
    .unwrap();
    fs::create_dir_all(root.join("v/c/2/0")).unwrap();
    fs::write(root.join("v/c/2/0/0"), f32_le(&[200.0; 16])).unwrap();
}

#[tokio::test]
async fn unconsolidated_local_zarr_v2_and_v3_array_resize_invalidates_metadata_immediately() {
    let dir = TempDir::new("local_zarr_resize_1300");
    let engine = engine_with_64mb_tile_cache();

    for (label, is_v3) in [("v2_unconsolidated", false), ("v3_unconsolidated", true)] {
        let store_dir = dir.join(format!("{label}.zarr"));
        if is_v3 {
            build_3d_unconsolidated_v3(&store_dir);
        } else {
            build_3d_unconsolidated_v2(&store_dir);
        }

        let info_uri = format!("/zarr/info?url={}&variable=v", store_dir.display());
        let bidx3_uri = format!(
            "/zarr/tiles/WebMercatorQuad/0/0/0.png?url={}&variable=v&bidx=3&rescale=0,255",
            store_dir.display()
        );
        let sel3_uri = format!(
            "/zarr/tiles/WebMercatorQuad/0/0/0.png?url={}&variable=v&sel=time=2020-01-03&rescale=0,255",
            store_dir.display()
        );

        // 1. Before resize: /zarr/info reports count=2; bidx=3 and sel=time=2020-01-03 return 400.
        let info1 = get_ok_json(&engine, &info_uri).await;
        assert_eq!(info1["count"].as_u64(), Some(2), "{label} initial info={info1}");

        let r_bidx3_before = get(&engine, &bidx3_uri).await;
        assert_eq!(
            r_bidx3_before.status,
            StatusCode::BAD_REQUEST,
            "{label} bidx=3 before resize should be 400"
        );
        let r_sel3_before = get(&engine, &sel3_uri).await;
        assert_eq!(
            r_sel3_before.status,
            StatusCode::BAD_REQUEST,
            "{label} sel=time=2020-01-03 before resize should be 400"
        );

        // 2. Resize v and time arrays to length 3 without touching root .zgroup / zarr.json.
        if is_v3 {
            resize_3d_unconsolidated_v3(&store_dir);
        } else {
            resize_3d_unconsolidated_v2(&store_dir);
        }

        // 3. Immediately after resize (no /admin/clear-cache): /zarr/info reports count=3,
        //    and both bidx=3 and sel=time=2020-01-03 return 200 with pixel value ~200.
        let info2 = get_ok_json(&engine, &info_uri).await;
        assert_eq!(info2["count"].as_u64(), Some(3), "{label} resized info={info2}");

        let r_bidx3_after = get(&engine, &bidx3_uri).await;
        assert_eq!(
            r_bidx3_after.status,
            StatusCode::OK,
            "{label} bidx=3 after resize failed: {}",
            String::from_utf8_lossy(&r_bidx3_after.body)
        );
        let px_bidx3 = center_pixel_r(&r_bidx3_after.body);
        assert!(
            (px_bidx3 as i32 - 200).abs() <= 2,
            "{label} bidx=3 expected ~200, got {px_bidx3}"
        );

        let r_sel3_after = get(&engine, &sel3_uri).await;
        assert_eq!(
            r_sel3_after.status,
            StatusCode::OK,
            "{label} sel=time=2020-01-03 after resize failed: {}",
            String::from_utf8_lossy(&r_sel3_after.body)
        );
        let px_sel3 = center_pixel_r(&r_sel3_after.body);
        assert!(
            (px_sel3 as i32 - 200).abs() <= 2,
            "{label} sel=time=2020-01-03 expected ~200, got {px_sel3}"
        );
    }
}
