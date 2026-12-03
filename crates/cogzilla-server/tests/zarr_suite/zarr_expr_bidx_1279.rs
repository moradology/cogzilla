//! Integration tests for GitHub issue #1279:
//! - `expression=` applied on `/zarr/point`, `POST /zarr/points`, `GET /zarr/statistics`,
//!   and `POST /zarr/statistics` (matching `/cog` and `/zarr/bbox`)
//! - repeated `bidx` (`bidx=1&bidx=2&bidx=3` and `bidx=1,2,3`) returns every named band
//!   with the right labels
//! - `rescale=` on `/zarr/bbox/....npy`, `/zarr/tiles/....npy`, and `/zarr/preview.npy`
//!   produces `|u1` rescaled output matching `/cog`
//! - unsupported parameters on Zarr routes return 4xx instead of being silently ignored.

use crate::common;
use common::{GeoTiffBuilder, TempDir, get, post_json, test_engine};
use hyper::StatusCode;
use serde_json::{Value, json};

fn parse_npy(bytes: &[u8]) -> (String, Vec<usize>, &[u8]) {
    assert!(bytes.starts_with(b"\x93NUMPY"), "not an NPY file");
    let hdr_len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
    let data_start = 10 + hdr_len;
    let hdr = std::str::from_utf8(&bytes[10..data_start]).expect("UTF-8 NPY header");

    let descr_key = "'descr': '";
    let d0 = hdr.find(descr_key).expect("descr in NPY header") + descr_key.len();
    let d1 = hdr[d0..].find('\'').expect("closing quote for descr") + d0;
    let descr = hdr[d0..d1].to_string();

    let shape_key = "'shape': (";
    let s0 = hdr.find(shape_key).expect("shape in NPY header") + shape_key.len();
    let s1 = hdr[s0..].find(')').expect("closing paren for shape") + s0;
    let shape: Vec<usize> = hdr[s0..s1]
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<usize>().expect("integer dim"))
        .collect();

    (descr, shape, &bytes[data_start..])
}

/// Write a Zarr v2 store with:
/// - `single`: 2D `[4, 4]` uint16 (row 0 col 0 = 38900, max = 65535)
/// - `stack`:  3D `[3, 4, 4]` uint16 (band 1 = 38900.., band 2 = 12345.., band 3 = 54321..)
///
/// Also writes matching GeoTIFFs (`single.tif`, `stack.tif`) on `[0.0, 0.0, 4.0, 4.0]` EPSG:4326.
fn build_fixtures(tmp: &TempDir) -> (String, String, String) {
    let single_u16: Vec<u16> = vec![
        38900, 1000, 500, 250,
        100, 200, 300, 400,
        500, 600, 700, 800,
        900, 1000, 32768, 65535,
    ];
    let band1_u16 = single_u16.clone();
    let band2_u16: Vec<u16> = (0..16).map(|i| 12345 + i * 10).collect();
    let band3_u16: Vec<u16> = (0..16).map(|i| 54321 - i * 10).collect();

    // Write Zarr v2 store
    let zdir = tmp.path().join("fixture.zarr");
    std::fs::create_dir_all(zdir.join("x")).unwrap();
    std::fs::create_dir_all(zdir.join("y")).unwrap();
    std::fs::create_dir_all(zdir.join("band")).unwrap();
    std::fs::create_dir_all(zdir.join("single")).unwrap();
    std::fs::create_dir_all(zdir.join("stack")).unwrap();

    let zmeta = json!({
        "zarr_consolidated_format": 1,
        "metadata": {
            ".zgroup": { "zarr_format": 2 },
            ".zattrs": {},
            "x/.zarray": {
                "zarr_format": 2, "shape": [4], "chunks": [4],
                "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
            },
            "x/.zattrs": { "_ARRAY_DIMENSIONS": ["x"], "standard_name": "longitude" },
            "y/.zarray": {
                "zarr_format": 2, "shape": [4], "chunks": [4],
                "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
            },
            "y/.zattrs": { "_ARRAY_DIMENSIONS": ["y"], "standard_name": "latitude" },
            "band/.zarray": {
                "zarr_format": 2, "shape": [3], "chunks": [3],
                "dtype": "<i4", "compressor": null, "fill_value": null, "order": "C", "filters": null
            },
            "band/.zattrs": { "_ARRAY_DIMENSIONS": ["band"] },
            "single/.zarray": {
                "zarr_format": 2, "shape": [4, 4], "chunks": [4, 4],
                "dtype": "<u2", "compressor": null, "fill_value": null, "order": "C", "filters": null
            },
            "single/.zattrs": { "_ARRAY_DIMENSIONS": ["y", "x"] },
            "stack/.zarray": {
                "zarr_format": 2, "shape": [3, 4, 4], "chunks": [3, 4, 4],
                "dtype": "<u2", "compressor": null, "fill_value": null, "order": "C", "filters": null
            },
            "stack/.zattrs": { "_ARRAY_DIMENSIONS": ["band", "y", "x"] }
        }
    });
    std::fs::write(zdir.join(".zmetadata"), zmeta.to_string()).unwrap();

    let f64_le = |xs: &[f64]| -> Vec<u8> { xs.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let i32_le = |xs: &[i32]| -> Vec<u8> { xs.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let u16_le = |xs: &[u16]| -> Vec<u8> { xs.iter().flat_map(|v| v.to_le_bytes()).collect() };

    std::fs::write(zdir.join("x/0"), f64_le(&[0.5, 1.5, 2.5, 3.5])).unwrap();
    std::fs::write(zdir.join("y/0"), f64_le(&[3.5, 2.5, 1.5, 0.5])).unwrap();
    std::fs::write(zdir.join("band/0"), i32_le(&[1, 2, 3])).unwrap();
    std::fs::write(zdir.join("single/0.0"), u16_le(&single_u16)).unwrap();
    let mut stack_u16 = Vec::with_capacity(48);
    stack_u16.extend_from_slice(&band1_u16);
    stack_u16.extend_from_slice(&band2_u16);
    stack_u16.extend_from_slice(&band3_u16);
    std::fs::write(zdir.join("stack/0.0.0"), u16_le(&stack_u16)).unwrap();

    // Write matching GeoTIFFs (single-band and 3-band interleaved)
    let single_tif = tmp.path().join("single.tif");
    GeoTiffBuilder::new(4, 4)
        .bands(1)
        .geo_4326(0.0, 4.0, 1.0)
        .pixels_u16(&single_u16)
        .write(&single_tif);

    let mut stack_interleaved = Vec::with_capacity(48);
    for i in 0..16 {
        stack_interleaved.push(band1_u16[i]);
        stack_interleaved.push(band2_u16[i]);
        stack_interleaved.push(band3_u16[i]);
    }
    let stack_tif = tmp.path().join("stack.tif");
    GeoTiffBuilder::new(4, 4)
        .bands(3)
        .geo_4326(0.0, 4.0, 1.0)
        .pixels_u16(&stack_interleaved)
        .write(&stack_tif);

    (
        zdir.to_string_lossy().to_string(),
        single_tif.to_string_lossy().to_string(),
        stack_tif.to_string_lossy().to_string(),
    )
}

#[tokio::test]
async fn issue_1279_zarr_expression_on_point_points_and_statistics() {
    let tmp = TempDir::new("zarr_1279_expr");
    let (zurl, cog_single, _) = build_fixtures(&tmp);
    let engine = test_engine();

    // 1. /zarr/point?expression=b1*2 -> 77800 (matching /cog/point)
    let r_zarr_pt = get(
        &engine,
        &format!("/zarr/point/0.5,3.5?url={zurl}&variable=single&expression=b1*2"),
    )
    .await;
    assert_eq!(r_zarr_pt.status, StatusCode::OK, "body={}", String::from_utf8_lossy(&r_zarr_pt.body));
    let zarr_pt: Value = serde_json::from_slice(&r_zarr_pt.body).unwrap();
    let r_cog_pt = get(
        &engine,
        &format!("/cog/point/0.5,3.5?url={cog_single}&expression=b1*2"),
    )
    .await;
    assert_eq!(r_cog_pt.status, StatusCode::OK);
    let cog_pt: Value = serde_json::from_slice(&r_cog_pt.body).unwrap();
    assert!((zarr_pt["values"][0].as_f64().unwrap() - 77800.0).abs() < 1e-3);
    assert!((zarr_pt["values"][0].as_f64().unwrap() - cog_pt["values"][0].as_f64().unwrap()).abs() < 1e-3);

    // 2. POST /zarr/points?expression=b1*2 -> doubled values
    let pts_body = json!({ "coordinates": [[0.5, 3.5], [1.5, 3.5]] });
    let (st_pts, zarr_pts) = post_json(
        &engine,
        &format!("/zarr/points?url={zurl}&variable=single&expression=b1*2"),
        &pts_body,
    )
    .await;
    assert_eq!(st_pts, StatusCode::OK, "zarr points={zarr_pts}");
    assert!((zarr_pts["values"][0][0].as_f64().unwrap() - 77800.0).abs() < 1e-3);
    assert!((zarr_pts["values"][1][0].as_f64().unwrap() - 2000.0).abs() < 1e-3);

    // 3. GET /zarr/statistics?expression=b1*2 -> doubled min/max/mean (matching /cog)
    let r_zarr_raw = get(&engine, &format!("/zarr/statistics?url={zurl}&variable=single")).await;
    assert_eq!(r_zarr_raw.status, StatusCode::OK);
    let zarr_raw: Value = serde_json::from_slice(&r_zarr_raw.body).unwrap();

    let r_zarr_expr = get(
        &engine,
        &format!("/zarr/statistics?url={zurl}&variable=single&expression=b1*2"),
    )
    .await;
    assert_eq!(r_zarr_expr.status, StatusCode::OK, "body={}", String::from_utf8_lossy(&r_zarr_expr.body));
    let zarr_expr: Value = serde_json::from_slice(&r_zarr_expr.body).unwrap();

    let r_cog_expr = get(
        &engine,
        &format!("/cog/statistics?url={cog_single}&expression=b1*2"),
    )
    .await;
    assert_eq!(r_cog_expr.status, StatusCode::OK);
    let cog_expr: Value = serde_json::from_slice(&r_cog_expr.body).unwrap();

    for metric in ["min", "max", "mean"] {
        let raw_v = zarr_raw["b1"][metric].as_f64().unwrap();
        let expr_v = zarr_expr["b1"][metric].as_f64().unwrap();
        let cog_v = cog_expr["b1"][metric].as_f64().unwrap();
        assert!(
            (expr_v - raw_v * 2.0).abs() < 1e-2,
            "GET /zarr/statistics {metric}: expected {}, got {expr_v}",
            raw_v * 2.0
        );
        assert!(
            (expr_v - cog_v).abs() < 1e-2,
            "GET /zarr/statistics vs /cog/statistics {metric}: zarr={expr_v}, cog={cog_v}"
        );
    }

    // 4. POST /zarr/statistics?expression=b1*2 with polygon Feature -> doubled stats
    let poly = json!({
        "type": "Feature",
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[0.0, 2.0], [2.0, 2.0], [2.0, 4.0], [0.0, 4.0], [0.0, 2.0]]]
        },
        "properties": {}
    });
    let (st_post_raw, post_raw) = post_json(
        &engine,
        &format!("/zarr/statistics?url={zurl}&variable=single"),
        &poly,
    )
    .await;
    assert_eq!(st_post_raw, StatusCode::OK);
    let (st_post_expr, post_expr) = post_json(
        &engine,
        &format!("/zarr/statistics?url={zurl}&variable=single&expression=b1*2"),
        &poly,
    )
    .await;
    assert_eq!(st_post_expr, StatusCode::OK, "post_expr={post_expr}");
    for metric in ["min", "max", "mean"] {
        let raw_v = post_raw["properties"]["statistics"]["b1"][metric].as_f64().unwrap();
        let expr_v = post_expr["properties"]["statistics"]["b1"][metric].as_f64().unwrap();
        assert!(
            (expr_v - raw_v * 2.0).abs() < 1e-2,
            "POST /zarr/statistics {metric}: expected {}, got {expr_v}",
            raw_v * 2.0
        );
    }

    // FeatureCollection POST /zarr/statistics?expression=b1*2
    let fc = json!({ "type": "FeatureCollection", "features": [poly] });
    let (st_fc, post_fc) = post_json(
        &engine,
        &format!("/zarr/statistics?url={zurl}&variable=single&expression=b1*2"),
        &fc,
    )
    .await;
    assert_eq!(st_fc, StatusCode::OK);
    let fc_max = post_fc["features"][0]["properties"]["statistics"]["b1"]["max"]
        .as_f64()
        .unwrap();
    assert!((fc_max - 77800.0).abs() < 1e-2, "expected 77800, got {fc_max}");

    // 5. Invalid expression syntax returns 400 on all routes
    let r_bad_pt = get(
        &engine,
        &format!("/zarr/point/0.5,3.5?url={zurl}&variable=single&expression=b1*("),
    )
    .await;
    assert_eq!(r_bad_pt.status, StatusCode::BAD_REQUEST);

    let r_bad_stats = get(
        &engine,
        &format!("/zarr/statistics?url={zurl}&variable=single&expression=b1*("),
    )
    .await;
    assert_eq!(r_bad_stats.status, StatusCode::BAD_REQUEST);

    let (st_bad_pts, _) = post_json(
        &engine,
        &format!("/zarr/points?url={zurl}&variable=single&expression=b1*("),
        &pts_body,
    )
    .await;
    assert_eq!(st_bad_pts, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn issue_1279_zarr_repeated_bidx_on_point_points_and_statistics() {
    let tmp = TempDir::new("zarr_1279_bidx");
    let (zurl, _, cog_stack) = build_fixtures(&tmp);
    let engine = test_engine();

    // 1. /zarr/point?bidx=1&bidx=2&bidx=3 -> 3 values with labels ["b1", "b2", "b3"]
    for bidx_qs in ["bidx=1&bidx=2&bidx=3", "bidx=1,2,3"] {
        let r_zarr = get(
            &engine,
            &format!("/zarr/point/0.5,3.5?url={zurl}&variable=stack&{bidx_qs}"),
        )
        .await;
        assert_eq!(r_zarr.status, StatusCode::OK, "body={}", String::from_utf8_lossy(&r_zarr.body));
        let zarr_pt: Value = serde_json::from_slice(&r_zarr.body).unwrap();

        let r_cog = get(
            &engine,
            &format!("/cog/point/0.5,3.5?url={cog_stack}&{bidx_qs}"),
        )
        .await;
        assert_eq!(r_cog.status, StatusCode::OK);
        let cog_pt: Value = serde_json::from_slice(&r_cog.body).unwrap();

        assert_eq!(zarr_pt["band_names"], json!(["b1", "b2", "b3"]));
        assert_eq!(zarr_pt["band_names"], cog_pt["band_names"]);
        let zvals: Vec<f64> = zarr_pt["values"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        assert_eq!(zvals, vec![38900.0, 12345.0, 54321.0]);
    }

    // Reordered bidx=3&bidx=1 preserves order and labels
    let r_reord = get(
        &engine,
        &format!("/zarr/point/0.5,3.5?url={zurl}&variable=stack&bidx=3&bidx=1"),
    )
    .await;
    assert_eq!(r_reord.status, StatusCode::OK);
    let reord: Value = serde_json::from_slice(&r_reord.body).unwrap();
    assert_eq!(reord["band_names"], json!(["b3", "b1"]));
    assert_eq!(reord["values"], json!([54321.0, 38900.0]));

    // 2. POST /zarr/points?bidx=1&bidx=2&bidx=3 -> 3 bands
    let pts_body = json!({ "coordinates": [[0.5, 3.5]] });
    let (st_pts, pts_json) = post_json(
        &engine,
        &format!("/zarr/points?url={zurl}&variable=stack&bidx=1&bidx=2&bidx=3"),
        &pts_body,
    )
    .await;
    assert_eq!(st_pts, StatusCode::OK, "pts_json={pts_json}");
    assert_eq!(pts_json["band_names"], json!(["b1", "b2", "b3"]));
    assert_eq!(pts_json["values"][0], json!([38900.0, 12345.0, 54321.0]));

    // 3. GET /zarr/statistics?bidx=1&bidx=2&bidx=3 -> 3 band objects matching /cog
    let r_zarr_stats = get(
        &engine,
        &format!("/zarr/statistics?url={zurl}&variable=stack&bidx=1&bidx=2&bidx=3"),
    )
    .await;
    assert_eq!(r_zarr_stats.status, StatusCode::OK);
    let zarr_stats: Value = serde_json::from_slice(&r_zarr_stats.body).unwrap();

    let r_cog_stats = get(
        &engine,
        &format!("/cog/statistics?url={cog_stack}&bidx=1&bidx=2&bidx=3"),
    )
    .await;
    assert_eq!(r_cog_stats.status, StatusCode::OK);
    let cog_stats: Value = serde_json::from_slice(&r_cog_stats.body).unwrap();

    for key in ["b1", "b2", "b3"] {
        assert!(zarr_stats.get(key).is_some(), "missing {key} in {zarr_stats}");
        let zm = zarr_stats[key]["mean"].as_f64().unwrap();
        let cm = cog_stats[key]["mean"].as_f64().unwrap();
        assert!((zm - cm).abs() < 1e-2, "{key} mean mismatch: zarr={zm}, cog={cm}");
    }

    // 4. POST /zarr/statistics?bidx=1&bidx=2&bidx=3 -> 3 band objects
    let poly = json!({
        "type": "Feature",
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[0.0, 2.0], [2.0, 2.0], [2.0, 4.0], [0.0, 4.0], [0.0, 2.0]]]
        },
        "properties": {}
    });
    let (st_post, post_stats) = post_json(
        &engine,
        &format!("/zarr/statistics?url={zurl}&variable=stack&bidx=1&bidx=2&bidx=3"),
        &poly,
    )
    .await;
    assert_eq!(st_post, StatusCode::OK);
    for key in ["b1", "b2", "b3"] {
        assert!(
            post_stats["properties"]["statistics"].get(key).is_some(),
            "missing {key} in POST stats: {post_stats}"
        );
    }

    // 5. Multi-band expression (b3 - b2) on 3-band Zarr variable
    let r_mb_pt = get(
        &engine,
        &format!("/zarr/point/0.5,3.5?url={zurl}&variable=stack&expression=b3-b2"),
    )
    .await;
    assert_eq!(r_mb_pt.status, StatusCode::OK);
    let mb_pt: Value = serde_json::from_slice(&r_mb_pt.body).unwrap();
    assert!((mb_pt["values"][0].as_f64().unwrap() - (54321.0 - 12345.0)).abs() < 1e-2);
}

#[tokio::test]
async fn issue_1279_zarr_npy_rescale_matches_cog_and_refuses_unsupported_params() {
    let tmp = TempDir::new("zarr_1279_npy");
    let (zurl, cog_single, _) = build_fixtures(&tmp);
    let engine = test_engine();

    // 1. /zarr/bbox/....npy?rescale=0,1000 -> |u1 rescaled, matching /cog/bbox/....npy?rescale=0,1000
    let r_zarr_npy = get(
        &engine,
        &format!("/zarr/bbox/0,0,4,4/4x4.npy?url={zurl}&variable=single&rescale=0,1000&resampling=nearest"),
    )
    .await;
    assert_eq!(r_zarr_npy.status, StatusCode::OK, "body={}", String::from_utf8_lossy(&r_zarr_npy.body));
    let r_cog_npy = get(
        &engine,
        &format!("/cog/bbox/0,0,4,4/4x4.npy?url={cog_single}&rescale=0,1000&resampling=nearest"),
    )
    .await;
    assert_eq!(r_cog_npy.status, StatusCode::OK);

    let (z_descr, z_shape, z_data) = parse_npy(&r_zarr_npy.body);
    let (c_descr, c_shape, c_data) = parse_npy(&r_cog_npy.body);
    assert_eq!(z_descr, "|u1", "expected uint8 .npy for rescaled Zarr bbox");
    assert_eq!(z_descr, c_descr);
    assert_eq!(z_shape, vec![2, 4, 4]);
    assert_eq!(z_shape, c_shape);
    assert_eq!(z_data, c_data, "rescaled Zarr .npy bytes must match /cog .npy bytes");

    // 2. return_mask=false -> shape [1, 4, 4], |u1
    let r_nomask = get(
        &engine,
        &format!("/zarr/bbox/0,0,4,4/4x4.npy?url={zurl}&variable=single&rescale=0,1000&return_mask=false&resampling=nearest"),
    )
    .await;
    assert_eq!(r_nomask.status, StatusCode::OK);
    let (nm_descr, nm_shape, nm_data) = parse_npy(&r_nomask.body);
    assert_eq!(nm_descr, "|u1");
    assert_eq!(nm_shape, vec![1, 4, 4]);
    assert_eq!(nm_data[0], 255); // 38900 clamped to 1000 -> 255
    assert_eq!(nm_data[2], 127); // 500 / 1000 * 255 -> 127

    // 3. /zarr/tiles/....npy?rescale=0,1000 and /zarr/preview/4x4.npy?rescale=0,1000 -> |u1
    let r_tile_npy = get(
        &engine,
        &format!("/zarr/tiles/WebMercatorQuad/0/0/0.npy?url={zurl}&variable=single&rescale=0,1000"),
    )
    .await;
    assert_eq!(r_tile_npy.status, StatusCode::OK);
    let (t_descr, _, _) = parse_npy(&r_tile_npy.body);
    assert_eq!(t_descr, "|u1");

    let r_prev_npy = get(
        &engine,
        &format!("/zarr/preview/4x4.npy?url={zurl}&variable=single&rescale=0,1000"),
    )
    .await;
    assert_eq!(r_prev_npy.status, StatusCode::OK);
    let (p_descr, p_shape, _) = parse_npy(&r_prev_npy.body);
    assert_eq!(p_descr, "|u1");
    assert_eq!(p_shape, vec![2, 4, 4]);

    // 4. Unrescaled /zarr/bbox/....npy still returns <f4
    let r_raw_npy = get(
        &engine,
        &format!("/zarr/bbox/0,0,4,4/4x4.npy?url={zurl}&variable=single"),
    )
    .await;
    assert_eq!(r_raw_npy.status, StatusCode::OK);
    let (raw_descr, _, _) = parse_npy(&r_raw_npy.body);
    assert_eq!(raw_descr, "<f4");

    // 5. Unsupported parameters on Zarr routes return 4xx instead of silently ignoring
    let unsupported_gets = [
        format!("/zarr/bbox/0,0,4,4/4x4.png?url={zurl}&variable=stack&bidx=1&bidx=2&bidx=3"),
        format!("/zarr/tiles/WebMercatorQuad/0/0/0.png?url={zurl}&variable=stack&bidx=1&bidx=2&bidx=3"),
        format!("/zarr/preview.png?url={zurl}&variable=stack&bidx=1&bidx=2&bidx=3"),
        format!("/zarr/statistics?url={zurl}&variable=single&algorithm=hillshade"),
        format!("/zarr/point/0.5,3.5?url={zurl}&variable=single&algorithm=hillshade"),
    ];
    for uri in unsupported_gets {
        let r = get(&engine, &uri).await;
        assert!(
            r.status.is_client_error(),
            "expected 4xx for unsupported Zarr query {uri}, got {} with body {}",
            r.status,
            String::from_utf8_lossy(&r.body)
        );
    }

    let (st_alg_pts, _) = post_json(
        &engine,
        &format!("/zarr/points?url={zurl}&variable=single&algorithm=hillshade"),
        &json!({ "coordinates": [[0.5, 3.5]] }),
    )
    .await;
    assert!(st_alg_pts.is_client_error(), "expected 4xx, got {st_alg_pts}");
}
