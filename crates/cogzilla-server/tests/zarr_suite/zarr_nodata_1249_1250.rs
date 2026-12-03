//! Integration tests for GitHub issues #1249 (vector `missing_value` masking) and #1250
//! (one `nodata` override policy at the decode boundary across all Zarr read paths: the override
//! is masked in addition to the array's declared sentinels).

use crate::common;
use std::path::Path;

use common::{
    TempDir, decode_npy_f32, get, get_ok_json, post_json, test_engine, write_zarr_v3_coord_f64,
    write_zarr_v3_group,
};
use hyper::StatusCode;
use serde_json::{Value, json};

fn i16_le(vals: &[i16]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn f64_le(vals: &[f64]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

struct V3ChunkedArraySpec<'a> {
    name: &'a str,
    dtype: &'a str,
    shape: &'a [u64],
    chunk_shape: &'a [u64],
    dims: &'a [&'a str],
    fill_value: Value,
    attrs: Value,
}

fn write_v3_array_chunks(root: &Path, spec: &V3ChunkedArraySpec<'_>, chunks: &[(&str, Vec<u8>)]) {
    let V3ChunkedArraySpec {
        name,
        dtype,
        shape,
        chunk_shape,
        dims,
        ref fill_value,
        ref attrs,
    } = *spec;
    let arr_dir = root.join(name);
    std::fs::create_dir_all(&arr_dir).unwrap();
    let meta = json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": shape,
        "data_type": dtype,
        "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": chunk_shape } },
        "chunk_key_encoding": { "name": "default", "configuration": { "separator": "/" } },
        "fill_value": fill_value,
        "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
        "dimension_names": dims,
        "attributes": attrs,
    });
    std::fs::write(arr_dir.join("zarr.json"), meta.to_string()).unwrap();
    for (rel_key, bytes) in chunks {
        let p = arr_dir.join("c").join(rel_key);
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(p, bytes).unwrap();
    }
}

fn write_zarr_v2_2x3_i16_store(root: &Path, attrs: Value, data: &[i16]) {
    std::fs::create_dir_all(root.join("x")).unwrap();
    std::fs::create_dir_all(root.join("y")).unwrap();
    std::fs::create_dir_all(root.join("v")).unwrap();

    std::fs::write(root.join(".zgroup"), json!({"zarr_format": 2}).to_string()).unwrap();
    std::fs::write(root.join(".zattrs"), json!({}).to_string()).unwrap();

    std::fs::write(
        root.join("x/.zarray"),
        json!({
            "zarr_format": 2,
            "shape": [3],
            "chunks": [3],
            "dtype": "<f8",
            "compressor": null,
            "fill_value": null,
            "order": "C",
            "filters": null
        })
        .to_string(),
    )
    .unwrap();
    std::fs::write(
        root.join("x/.zattrs"),
        json!({"_ARRAY_DIMENSIONS": ["x"]}).to_string(),
    )
    .unwrap();
    std::fs::write(root.join("x/0"), f64_le(&[0.5, 1.5, 2.5])).unwrap();

    std::fs::write(
        root.join("y/.zarray"),
        json!({
            "zarr_format": 2,
            "shape": [2],
            "chunks": [2],
            "dtype": "<f8",
            "compressor": null,
            "fill_value": null,
            "order": "C",
            "filters": null
        })
        .to_string(),
    )
    .unwrap();
    std::fs::write(
        root.join("y/.zattrs"),
        json!({"_ARRAY_DIMENSIONS": ["y"]}).to_string(),
    )
    .unwrap();
    std::fs::write(root.join("y/0"), f64_le(&[1.5, 0.5])).unwrap();

    std::fs::write(
        root.join("v/.zarray"),
        json!({
            "zarr_format": 2,
            "shape": [2, 3],
            "chunks": [2, 3],
            "dtype": "<i2",
            "compressor": null,
            "fill_value": -12345,
            "order": "C",
            "filters": null
        })
        .to_string(),
    )
    .unwrap();
    std::fs::write(root.join("v/.zattrs"), attrs.to_string()).unwrap();
    std::fs::write(root.join("v/0.0"), i16_le(data)).unwrap();
}

#[tokio::test]
async fn issue_1249_vector_missing_value_masks_all_entries_and_preserves_v3_fill() {
    let dir = TempDir::new("zarr_1249_vec_missing");
    let store_path = dir.path().join("v2.zarr");
    write_zarr_v2_2x3_i16_store(
        &store_path,
        json!({
            "_ARRAY_DIMENSIONS": ["y", "x"],
            "missing_value": [-9999, -32768]
        }),
        &[-9999, -32768, 10, 20, 30, 40],
    );

    let eng = test_engine();
    let url = format!("file://{}", store_path.display());

    // 1) POST /zarr/points at north-row centers: [[null], [null], [10]]
    let pts_body = json!({
        "coordinates": [[0.5, 1.5], [1.5, 1.5], [2.5, 1.5]]
    });
    let (st, pts) = post_json(
        &eng,
        &format!("/zarr/points?url={url}&variable=v&resampling=nearest"),
        &pts_body,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "POST /zarr/points failed: {pts}");
    let vals = pts["values"].as_array().unwrap();
    assert_eq!(vals.len(), 3);
    assert!(vals[0][0].is_null(), "expected -9999 masked, got {:?}", vals[0]);
    assert!(vals[1][0].is_null(), "expected -32768 masked, got {:?}", vals[1]);
    assert_eq!(vals[2][0].as_f64(), Some(10.0));

    // 2) GET /zarr/point at north-row centers
    for (lon, expected) in [(0.5, None), (1.5, None), (2.5, Some(10.0))] {
        let pt = get_ok_json(&eng, &format!("/zarr/point/{lon},1.5?url={url}&variable=v")).await;
        assert_eq!(pt["values"][0].as_f64(), expected, "lon={lon}");
    }

    // 3) GET /zarr/statistics: count=4, masked_pixels=2, mean=25.0
    let stats = get_ok_json(&eng, &format!("/zarr/statistics?url={url}&variable=v")).await;
    let b1 = &stats["b1"];
    assert_eq!(b1["count"].as_u64(), Some(4), "stats={b1}");
    assert_eq!(b1["masked_pixels"].as_u64(), Some(2), "stats={b1}");
    let mean = b1["mean"].as_f64().unwrap();
    assert!((mean - 25.0).abs() < 1e-6, "expected mean=25.0, got {mean}");
    assert_eq!(b1["min"].as_f64(), Some(10.0));
    assert_eq!(b1["max"].as_f64(), Some(40.0));

    // 4) Vector missing_value must be masked BEFORE scale_factor / add_offset
    let scaled_path = dir.path().join("v2_scaled.zarr");
    write_zarr_v2_2x3_i16_store(
        &scaled_path,
        json!({
            "_ARRAY_DIMENSIONS": ["y", "x"],
            "missing_value": [-9999, -32768],
            "scale_factor": 0.5,
            "add_offset": 100.0
        }),
        &[-9999, -32768, 10, 20, 30, 40],
    );
    let scaled_url = format!("file://{}", scaled_path.display());
    let (st, pts_scaled) = post_json(
        &eng,
        &format!("/zarr/points?url={scaled_url}&variable=v&resampling=nearest&unscale=true"),
        &pts_body,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "scaled POST /zarr/points failed: {pts_scaled}");
    let svals = pts_scaled["values"].as_array().unwrap();
    assert!(svals[0][0].is_null());
    assert!(svals[1][0].is_null());
    assert_eq!(svals[2][0].as_f64(), Some(105.0));

    let sstats = get_ok_json(
        &eng,
        &format!("/zarr/statistics?url={scaled_url}&variable=v&unscale=true"),
    )
    .await;
    assert_eq!(sstats["b1"]["count"].as_u64(), Some(4));
    assert_eq!(sstats["b1"]["masked_pixels"].as_u64(), Some(2));
    assert!((sstats["b1"]["mean"].as_f64().unwrap() - 112.5).abs() < 1e-6);

    // 5) Zarr v3 control: vector missing_value masks [-9999, -32768], while storage fill_value
    // (-12345) remains valid when physically written and not declared in CF attributes (#1334).
    let v3_path = dir.path().join("v3.zarr");
    write_zarr_v3_group(&v3_path, json!({}));
    write_zarr_v3_coord_f64(&v3_path, "x", "x", &[0.5, 1.5, 2.5], Some("degrees_east"));
    write_zarr_v3_coord_f64(&v3_path, "y", "y", &[1.5, 0.5], Some("degrees_north"));
    write_v3_array_chunks(
        &v3_path,
        &V3ChunkedArraySpec {
            name: "v",
            dtype: "int16",
            shape: &[2, 3],
            chunk_shape: &[2, 3],
            dims: &["y", "x"],
            fill_value: json!(-12345),
            attrs: json!({"missing_value": [-9999, -32768]}),
        },
        &[(
            "0/0",
            i16_le(&[-9999, -32768, -12345, 20, 30, 40]),
        )],
    );
    let v3_url = format!("file://{}", v3_path.display());
    let (st, v3_pts) = post_json(
        &eng,
        &format!("/zarr/points?url={v3_url}&variable=v&resampling=nearest"),
        &pts_body,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "v3 POST /zarr/points failed: {v3_pts}");
    let v3_vals = v3_pts["values"].as_array().unwrap();
    assert!(v3_vals[0][0].is_null());
    assert!(v3_vals[1][0].is_null());
    assert_eq!(v3_vals[2][0].as_f64(), Some(-12345.0));
}

#[tokio::test]
async fn issue_1250_nodata_override_adds_to_sentinel_consistently_across_all_routes() {
    let dir = TempDir::new("zarr_1250_nodata_override");
    let store_path = dir.path().join("v3_3d.zarr");
    write_zarr_v3_group(&store_path, json!({}));
    write_zarr_v3_coord_f64(&store_path, "time", "time", &[0.0, 1.0], Some("days since 2020-01-01"));
    write_zarr_v3_coord_f64(&store_path, "x", "x", &[0.5, 1.5, 2.5], Some("degrees_east"));
    write_zarr_v3_coord_f64(&store_path, "y", "y", &[1.5, 0.5], Some("degrees_north"));
    write_v3_array_chunks(
        &store_path,
        &V3ChunkedArraySpec {
            name: "v",
            dtype: "int16",
            shape: &[2, 2, 3],
            chunk_shape: &[1, 2, 3],
            dims: &["time", "y", "x"],
            fill_value: json!(-9999),
            attrs: json!({"_FillValue": -9999}),
        },
        &[
            ("0/0/0", i16_le(&[-9999, -7, 10, 20, 30, 40])),
            ("1/0/0", i16_le(&[-9999, -7, 11, 21, 31, 41])),
        ],
    );

    let eng = test_engine();
    let url = format!("file://{}", store_path.display());
    let north_pts = json!({
        "coordinates": [[0.5, 1.5], [1.5, 1.5], [2.5, 1.5]]
    });

    // Baseline (no override): [-9999 -> null, -7, 10]
    let (st, base_pts) = post_json(
        &eng,
        &format!("/zarr/points?url={url}&variable=v&resampling=nearest"),
        &north_pts,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "baseline points failed: {base_pts}");
    let bv = base_pts["values"].as_array().unwrap();
    assert!(bv[0][0].is_null());
    assert_eq!(bv[1][0].as_f64(), Some(-7.0));
    assert_eq!(bv[2][0].as_f64(), Some(10.0));

    // Override nodata=-7 is masked in addition to the CF `_FillValue` -9999 (TiTiler's Zarr
    // behaviour: xarray decodes the sentinel, rio-tiler adds the override), so the north row is
    // [invalid (-9999), invalid (-7), valid (10)] on every route.
    // 1) Single-point GET /zarr/point
    let pt0 = get_ok_json(&eng, &format!("/zarr/point/0.5,1.5?url={url}&variable=v&nodata=-7")).await;
    let pt1 = get_ok_json(&eng, &format!("/zarr/point/1.5,1.5?url={url}&variable=v&nodata=-7")).await;
    let pt2 = get_ok_json(&eng, &format!("/zarr/point/2.5,1.5?url={url}&variable=v&nodata=-7")).await;
    assert!(pt0["values"][0].is_null());
    assert!(pt1["values"][0].is_null());
    assert_eq!(pt2["values"][0].as_f64(), Some(10.0));

    // 2) Batch POST /zarr/points
    let (st, ov_pts) = post_json(
        &eng,
        &format!("/zarr/points?url={url}&variable=v&resampling=nearest&nodata=-7"),
        &north_pts,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "override points failed: {ov_pts}");
    let ov = ov_pts["values"].as_array().unwrap();
    assert!(ov[0][0].is_null());
    assert!(ov[1][0].is_null());
    assert_eq!(ov[2][0].as_f64(), Some(10.0));

    // 3) Preview GET /zarr/preview.npy with return_mask=true: exact validity [invalid, invalid, valid]
    let prev_resp = get(
        &eng,
        &format!(
            "/zarr/preview.npy?url={url}&variable=v&width=3&height=2&resampling=nearest&nodata=-7&return_mask=true"
        ),
    )
    .await;
    assert_eq!(prev_resp.status, StatusCode::OK);
    let prev = decode_npy_f32(&prev_resp.body);
    assert_eq!(prev.len(), 12);
    assert_eq!(prev[2], 10.0);
    assert_eq!(&prev[6..9], &[f32::MIN, f32::MIN, f32::MAX], "preview north-row mask");

    // 4) Bbox GET /zarr/bbox/0,0,3,2/3x2.npy with return_mask=true: exact validity [invalid, invalid, valid]
    let bbox_resp = get(
        &eng,
        &format!(
            "/zarr/bbox/0,0,3,2/3x2.npy?url={url}&variable=v&resampling=nearest&nodata=-7&return_mask=true"
        ),
    )
    .await;
    assert_eq!(bbox_resp.status, StatusCode::OK);
    let bbox = decode_npy_f32(&bbox_resp.body);
    assert_eq!(bbox.len(), 12);
    assert_eq!(bbox[2], 10.0);
    assert_eq!(&bbox[6..9], &[f32::MIN, f32::MIN, f32::MAX], "bbox north-row mask");

    // 5) Statistics GET /zarr/statistics
    let stats = get_ok_json(
        &eng,
        &format!("/zarr/statistics?url={url}&variable=v&nodata=-7"),
    )
    .await;
    let b1 = &stats["b1"];
    assert_eq!(b1["count"].as_u64(), Some(4), "stats={b1}");
    assert_eq!(b1["masked_pixels"].as_u64(), Some(2), "stats={b1}");
    assert_eq!(b1["min"].as_f64(), Some(10.0));
    assert_eq!(b1["max"].as_f64(), Some(40.0));

    // 6) Timeseries GET /zarr/timeseries
    let ts0 = get_ok_json(
        &eng,
        &format!("/zarr/timeseries/0.5,1.5?url={url}&variable=v&nodata=-7"),
    )
    .await;
    let ts1 = get_ok_json(
        &eng,
        &format!("/zarr/timeseries/1.5,1.5?url={url}&variable=v&nodata=-7"),
    )
    .await;
    let ts2 = get_ok_json(
        &eng,
        &format!("/zarr/timeseries/2.5,1.5?url={url}&variable=v&nodata=-7"),
    )
    .await;
    let ts_vals = |doc: &Value| -> Vec<Option<f64>> {
        doc["series"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| e["value"].as_f64())
            .collect()
    };
    assert_eq!(ts_vals(&ts0), vec![None, None]);
    assert_eq!(ts_vals(&ts1), vec![None, None]);
    assert_eq!(ts_vals(&ts2), vec![Some(10.0), Some(11.0)]);

    // 7) Returning to default (no override) on the same engine restores original mask
    let pt0_after = get_ok_json(&eng, &format!("/zarr/point/0.5,1.5?url={url}&variable=v")).await;
    let pt1_after = get_ok_json(&eng, &format!("/zarr/point/1.5,1.5?url={url}&variable=v")).await;
    assert!(pt0_after["values"][0].is_null());
    assert_eq!(pt1_after["values"][0].as_f64(), Some(-7.0));
}
