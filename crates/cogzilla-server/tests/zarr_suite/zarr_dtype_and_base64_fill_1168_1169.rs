//! Integration tests for GitHub issues:
//! - #1168: One Zarr array with an unreadable dtype (e.g. xarray v3 `fixed_length_utf32`,
//!   `numpy.datetime64`, v2 `<M8[ns]`, v2 structured dtype) must not make the whole store
//!   unopenable; readable variables serve normally while requesting the unreadable array
//!   returns HTTP 400 naming the unsupported data type.
//! - #1169: Base64-encoded float `_FillValue` and `missing_value` attributes in Zarr v3 (as
//!   xarray writes them, e.g. `"AAAAAICHw8A="` for `-9999.0` LE float64) are decoded and used
//!   as nodata, while undecodable string attributes fail loudly instead of silently falling
//!   back to the array's `fill_value`.

use crate::common;
use std::path::Path;

use cogzilla_zarr::fixture::ZarrFixtureBuilder;
use common::{TempDir, get, get_ok_json, test_engine};
use hyper::StatusCode;
use serde_json::{Value, json};

fn f32_le(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn write_v3_good_and_unreadable_store(root: &Path, consolidated: bool) {
    let good_vals: Vec<f32> = (1..=16).map(|i| i as f32).collect();
    ZarrFixtureBuilder::v3()
        .consolidated(consolidated)
        .coord_f64(
            "x",
            &[0.5, 1.5, 2.5, 3.5],
            json!({"axis": "X", "standard_name": "longitude"}),
        )
        .coord_f64(
            "y",
            &[3.5, 2.5, 1.5, 0.5],
            json!({"axis": "Y", "standard_name": "latitude"}),
        )
        .array_meta(
            "good",
            &[4, 4],
            &[4, 4],
            "float32",
            &["y", "x"],
            json!("NaN"),
            json!({}),
        )
        .chunk("good", &[0, 0], f32_le(&good_vals))
        .meta_file(
            "labels/zarr.json",
            json!({
                "zarr_format": 3, "node_type": "array", "shape": [3],
                "data_type": {"name": "fixed_length_utf32", "configuration": {"length_bytes": 16}},
                "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [3]}},
                "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                "fill_value": "",
                "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                "dimension_names": ["labels"], "attributes": {}
            }),
        )
        .write_to_dir(root);
}

#[tokio::test]
async fn issue_1168_v3_fixed_length_utf32_coord_keeps_store_open_and_serves_good() {
    let dir = TempDir::new("zarr_1168_v3_utf32");
    let eng = test_engine();

    for (subdir, consolidated) in [("v3_cons.zarr", true), ("v3_walked.zarr", false)] {
        let store_path = dir.path().join(subdir);
        write_v3_good_and_unreadable_store(&store_path, consolidated);
        let url = format!("file://{}", store_path.display());

        // 1) /zarr/info?variable=good -> 200 OK
        let info = get_ok_json(&eng, &format!("/zarr/info?url={url}&variable=good")).await;
        assert_eq!(info["variable"], "good");
        assert_eq!(info["dtype"], "float32");

        // 2) /zarr/point for good at (0.5, 3.5) -> [1.0]
        let pt = get_ok_json(
            &eng,
            &format!("/zarr/point/0.5,3.5?url={url}&variable=good&resampling=nearest"),
        )
        .await;
        assert_eq!(pt["values"][0].as_f64(), Some(1.0));

        // 3) /zarr/tiles for good -> 200 OK PNG
        let tile_resp = get(
            &eng,
            &format!("/zarr/tiles/WebMercatorQuad/2/2/1.png?url={url}&variable=good&rescale=0,16"),
        )
        .await;
        assert_eq!(
            tile_resp.status,
            StatusCode::OK,
            "tile failed for {subdir}: {}",
            String::from_utf8_lossy(&tile_resp.body)
        );
        assert!(tile_resp.body.starts_with(b"\x89PNG\r\n\x1a\n"));

        // 4) Requesting the unreadable array returns HTTP 400 naming `fixed_length_utf32`
        for path in [
            format!("/zarr/info?url={url}&variable=labels"),
            format!("/zarr/point/0.5,3.5?url={url}&variable=labels"),
            format!("/zarr/tiles/WebMercatorQuad/2/2/1.png?url={url}&variable=labels"),
            format!("/zarr/dataset/coordinates/labels?url={url}"),
        ] {
            let resp = get(&eng, &path).await;
            assert_eq!(
                resp.status,
                StatusCode::BAD_REQUEST,
                "expected 400 for {path}, got {}: {}",
                resp.status,
                String::from_utf8_lossy(&resp.body)
            );
            let detail: Value = serde_json::from_slice(&resp.body).unwrap();
            let msg = detail["detail"].as_str().unwrap_or("");
            assert!(
                msg.contains("fixed_length_utf32"),
                "expected error naming fixed_length_utf32 for {path}, got {msg:?}"
            );
        }
    }
}

#[tokio::test]
async fn issue_1168_v2_datetime64_and_structured_dtype_keep_store_open() {
    let dir = TempDir::new("zarr_1168_v2_dtypes");
    let store_path = dir.path().join("v2.zarr");
    ZarrFixtureBuilder::v2()
        .coord_f64("x", &[0.5, 1.5], json!({}))
        .coord_f64("y", &[1.5, 0.5], json!({}))
        .array_meta(
            "good",
            &[2, 2],
            &[2, 2],
            "<f4",
            &["y", "x"],
            json!("NaN"),
            json!({}),
        )
        .chunk("good", &[0, 0], f32_le(&[10.0, 20.0, 30.0, 40.0]))
        .array_meta(
            "dt64",
            &[2, 2],
            &[2, 2],
            "<M8[ns]",
            &["y", "x"],
            Value::Null,
            json!({}),
        )
        .raw_file(
            "structured/.zarray",
            json!({
                "zarr_format": 2, "shape": [2, 2], "chunks": [2, 2],
                "dtype": [["a", "<i4"], ["b", "<f4"]],
                "compressor": null, "fill_value": null, "order": "C", "filters": null
            })
            .to_string(),
        )
        .raw_file("structured/.zattrs", r#"{"_ARRAY_DIMENSIONS":["y","x"]}"#)
        .write_to_dir(&store_path);

    let eng = test_engine();
    let url = format!("file://{}", store_path.display());

    let info = get_ok_json(&eng, &format!("/zarr/info?url={url}&variable=good")).await;
    assert_eq!(info["variable"], "good");
    let pt = get_ok_json(
        &eng,
        &format!("/zarr/point/0.5,1.5?url={url}&variable=good&resampling=nearest"),
    )
    .await;
    assert_eq!(pt["values"][0].as_f64(), Some(10.0));

    let resp_dt = get(&eng, &format!("/zarr/info?url={url}&variable=dt64")).await;
    assert_eq!(resp_dt.status, StatusCode::BAD_REQUEST);
    let detail_dt = serde_json::from_slice::<Value>(&resp_dt.body).unwrap();
    assert!(
        detail_dt["detail"]
            .as_str()
            .unwrap_or("")
            .contains("M8[ns]"),
        "{detail_dt}"
    );

    let resp_st = get(&eng, &format!("/zarr/info?url={url}&variable=structured")).await;
    assert_eq!(resp_st.status, StatusCode::BAD_REQUEST);
    let detail_st = serde_json::from_slice::<Value>(&resp_st.body).unwrap();
    let msg_st = detail_st["detail"].as_str().unwrap_or("");
    assert!(
        msg_st.contains("unsupported data type") && msg_st.contains("<i4"),
        "{detail_st}"
    );
}

#[tokio::test]
async fn issue_1169_v3_base64_fill_value_masks_sentinel_and_preserves_zero() {
    let dir = TempDir::new("zarr_1169_base64_fill");
    let store_path = dir.path().join("v3_fill.zarr");
    let xs: Vec<f64> = (0..10).map(|i| i as f64 + 0.5).collect();
    let ys: Vec<f64> = (0..10).map(|i| 9.5 - i as f64).collect();

    // 10x10 float32: row 0 = -9999.0 (missing sentinel), row 1 = 0.0 (valid), rows 2..10 = 1..=80.
    let mut data = Vec::with_capacity(100);
    for r in 0..10 {
        for c in 0..10 {
            let v = if r == 0 {
                -9999.0_f32
            } else if r == 1 {
                0.0_f32
            } else {
                ((r - 2) * 10 + c + 1) as f32
            };
            data.push(v);
        }
    }

    ZarrFixtureBuilder::v3()
        .coord_f64("x", &xs, json!({"axis": "X"}))
        .coord_f64("y", &ys, json!({"axis": "Y"}))
        .array_meta(
            "var",
            &[10, 10],
            &[10, 10],
            "float32",
            &["y", "x"],
            json!("NaN"),
            json!({"_FillValue": "AAAAAICHw8A="}),
        )
        .chunk("var", &[0, 0], f32_le(&data))
        .write_to_dir(&store_path);

    let eng = test_engine();
    let url = format!("file://{}", store_path.display());

    // 1) /zarr/info reports nodata -9999
    let info = get_ok_json(&eng, &format!("/zarr/info?url={url}&variable=var")).await;
    assert_eq!(info["nodata_type"], "Nodata");
    assert_eq!(info["nodata_value"].as_f64(), Some(-9999.0));

    // 2) /zarr/point on row 0 (y=9.5) returns [null]
    let pt_missing = get_ok_json(
        &eng,
        &format!("/zarr/point/0.5,9.5?url={url}&variable=var&resampling=nearest"),
    )
    .await;
    assert!(
        pt_missing["values"][0].is_null(),
        "expected row 0 sentinel -9999.0 to be null, got {pt_missing}"
    );

    // 3) /zarr/point on row 1 (y=8.5) returns [0.0] (true zero stays valid)
    let pt_zero = get_ok_json(
        &eng,
        &format!("/zarr/point/0.5,8.5?url={url}&variable=var&resampling=nearest"),
    )
    .await;
    assert_eq!(pt_zero["values"][0].as_f64(), Some(0.0));

    // 4) /zarr/statistics reports 90 valid pixels, 10 masked pixels, min = 0.0
    let stats = get_ok_json(&eng, &format!("/zarr/statistics?url={url}&variable=var")).await;
    let b1 = &stats["b1"];
    assert_eq!(b1["valid_pixels"].as_u64(), Some(90), "stats={stats}");
    assert_eq!(b1["masked_pixels"].as_u64(), Some(10), "stats={stats}");
    assert_eq!(b1["min"].as_f64(), Some(0.0), "stats={stats}");
    assert_eq!(b1["max"].as_f64(), Some(80.0), "stats={stats}");
}

#[tokio::test]
async fn issue_1169_undecodable_fill_value_attribute_fails_loudly() {
    let dir = TempDir::new("zarr_1169_bad_fill");
    let store_path = dir.path().join("v3_bad_fill.zarr");
    ZarrFixtureBuilder::v3()
        .coord_f64("x", &[0.5, 1.5], json!({"axis": "X"}))
        .coord_f64("y", &[1.5, 0.5], json!({"axis": "Y"}))
        .array_meta(
            "broken",
            &[2, 2],
            &[2, 2],
            "float32",
            &["y", "x"],
            json!("NaN"),
            json!({"_FillValue": "not-valid-base64!"}),
        )
        .chunk("broken", &[0, 0], f32_le(&[1.0, 2.0, 3.0, 4.0]))
        .write_to_dir(&store_path);

    let eng = test_engine();
    let url = format!("file://{}", store_path.display());
    let resp = get(&eng, &format!("/zarr/info?url={url}&variable=broken")).await;
    assert_eq!(
        resp.status,
        StatusCode::BAD_REQUEST,
        "expected 400 for undecodable _FillValue, got {}: {}",
        resp.status,
        String::from_utf8_lossy(&resp.body)
    );
    let detail: Value = serde_json::from_slice(&resp.body).unwrap();
    assert!(
        detail["detail"]
            .as_str()
            .unwrap_or("")
            .contains("_FillValue"),
        "{detail}"
    );
}
