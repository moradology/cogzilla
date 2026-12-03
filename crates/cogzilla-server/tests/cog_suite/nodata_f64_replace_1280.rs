//! Regression tests for GitHub issue #1280:
//! `nodata=` must be carried as `f64` all the way to the comparison / decode boundary
//! (no `f32` narrowing above 2^24) and consistently mean **"replace the file's nodata"**
//! (NOT additive) on EVERY route:
//! - `/cog/point`
//! - `/stac/point`
//! - `/mosaicjson/point`
//! - `/mosaic/{name}/point` (FeatureCollection & GeoParquet)
//! - `/zarr/point`
//! - `/mosaicjson/bbox/... .npy`
//! - pgSTAC point / warp / stats `nodata: Option<f64>` propagation
//! - `uint16` out-of-range nodata error message printing exact `16777217` (not `f32`-rounded `16777216`).

use crate::common;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use cogzilla_catalog::geoparquet::test_fixtures::build_custom_stac_geoparquet;
use cogzilla_raster::SampleType;
use cogzilla_tiff::geotiff::{
    GeoTiffLayout, GeoTiffPhotometric, GeoTiffSample, GeoTiffSpec, write_geotiff,
};
use cogzilla_tiler::pgstac_ops::warp_io::{WarpNearestParams, warp_nearest, warp_nearest_f64};
use cogzilla_tiler::pgstac_ops::{
    AssetSpec, PartSize, StatsPlanesParams, WarpPath, burn_polygon_counts,
    compute_feature_stats_planes, nodata_fits, sample_mosaic_points,
};
use common::{
    TempDir, get, get_ok_json, post_json, test_engine, write_stac_item_json, write_zarr_v3_coord_f64,
    write_zarr_v3_group,
};
use hyper::StatusCode;
use serde_json::{Value, json};

const HIGH_VAL: u32 = 16_777_217; // 2^24 + 1: rounds to 16_777_216 in f32
const FILE_NODATA: u32 = 7;
const ZERO_VAL: u32 = 0;

/// Write a 3x1 WGS84 `uint32` GeoTIFF covering `[0.0, 0.0, 3.0, 1.0]` with file nodata `7`
/// and pixels `[16777217, 7, 0]` at pixel centers `(0.5, 0.5)`, `(1.5, 0.5)`, `(2.5, 0.5)`.
fn write_u32_fixture_cog(path: &Path) {
    let pixels = [HIGH_VAL, FILE_NODATA, ZERO_VAL];
    let spec = GeoTiffSpec {
        width: 3,
        height: 1,
        bands: 1,
        sample: GeoTiffSample::U32,
        sample_format_tag: true,
        layout: GeoTiffLayout::Planar,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &[],
        nodata: Some("7"),
        bbox: [0.0, 0.0, 3.0, 1.0],
        epsg: 4326,
    };
    let bytes = write_geotiff(&spec, |buf| {
        for v in pixels {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    });
    fs::write(path, bytes).expect("write uint32 fixture COG");
}

/// Write a 3x1 WGS84 `uint16` GeoTIFF covering `[0.0, 0.0, 3.0, 1.0]` with file nodata `7`.
fn write_u16_fixture_cog(path: &Path) {
    let pixels: [u16; 3] = [100, 7, 0];
    let spec = GeoTiffSpec {
        width: 3,
        height: 1,
        bands: 1,
        sample: GeoTiffSample::U16,
        sample_format_tag: true,
        layout: GeoTiffLayout::Planar,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &[],
        nodata: Some("7"),
        bbox: [0.0, 0.0, 3.0, 1.0],
        epsg: 4326,
    };
    let bytes = write_geotiff(&spec, |buf| {
        for v in pixels {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    });
    fs::write(path, bytes).expect("write uint16 fixture COG");
}

/// Write a Zarr v3 store with a 2x3 `uint32` array `v` covering `[0.0, 0.0, 3.0, 2.0]`,
/// `fill_value: 7`, and pixel values `[16777217, 7, 0]` in each row.
fn write_u32_fixture_zarr(root: &Path) {
    write_zarr_v3_group(root, json!({}));
    write_zarr_v3_coord_f64(root, "x", "X", &[0.5, 1.5, 2.5], Some("degrees_east"));
    write_zarr_v3_coord_f64(root, "y", "Y", &[1.5, 0.5], Some("degrees_north"));

    let arr_dir = root.join("v");
    fs::create_dir_all(arr_dir.join("c/0")).unwrap();
    let meta = json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [2, 3],
        "data_type": "uint32",
        "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [2, 3] } },
        "chunk_key_encoding": { "name": "default", "configuration": { "separator": "/" } },
        "fill_value": FILE_NODATA,
        "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
        "dimension_names": ["y", "x"],
        "attributes": { "_FillValue": FILE_NODATA }
    });
    fs::write(arr_dir.join("zarr.json"), meta.to_string()).unwrap();
    let raw: Vec<u8> = [HIGH_VAL, FILE_NODATA, ZERO_VAL, HIGH_VAL, FILE_NODATA, ZERO_VAL]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    fs::write(arr_dir.join("c/0/0"), raw).unwrap();
}

fn parse_point_value(resp: &Value, is_mosaic: bool) -> Option<f64> {
    let vals = if is_mosaic {
        resp["assets"]
            .as_array()
            .and_then(|a| a.first())
            .and_then(|entry| entry["values"].as_array())
            .expect("mosaic point assets[0].values")
    } else {
        resp["values"].as_array().expect("point values")
    };
    assert_eq!(vals.len(), 1, "expected 1 band in point response: {resp}");
    vals[0].as_f64()
}

fn parse_npy_u32(bytes: &[u8]) -> (Vec<usize>, Vec<u32>) {
    assert!(
        bytes.len() >= 10 && &bytes[..6] == b"\x93NUMPY",
        "response must be valid .npy"
    );
    let hdr_len = usize::from(u16::from_le_bytes([bytes[8], bytes[9]]));
    let hdr_str = std::str::from_utf8(&bytes[10..10 + hdr_len]).expect("utf8 npy header");
    assert!(
        hdr_str.contains("'descr': '<u4'"),
        "expected <u4 descr in npy header, got: {hdr_str}"
    );
    let shape_key = "'shape': (";
    let s_start = hdr_str.find(shape_key).expect("shape") + shape_key.len();
    let s_end = s_start + hdr_str[s_start..].find(')').expect("shape end");
    let shape: Vec<usize> = hdr_str[s_start..s_end]
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<usize>().unwrap())
        .collect();
    let body = &bytes[10 + hdr_len..];
    let vals: Vec<u32> = body
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    (shape, vals)
}

#[tokio::test]
async fn nodata_f64_replace_semantics_across_all_http_routes() {
    let dir = TempDir::new("nodata_f64_replace_1280");
    let cog_path = dir.join("u32_nd7.tif");
    write_u32_fixture_cog(&cog_path);
    let cog_str = cog_path.to_string_lossy().to_string();

    let stac_path = dir.join("item.json");
    write_stac_item_json(
        &stac_path,
        "item-1280",
        [0.0, 0.0, 3.0, 1.0],
        &[("data", &cog_path)],
    );
    let stac_str = stac_path.to_string_lossy().to_string();

    // MosaicJSON covering WebMercator tile (z=0, x=0, y=0) -> quadkey ""
    let mj_path = dir.join("mosaic.json");
    let mj_doc = json!({
        "mosaicjson": "0.0.3",
        "minzoom": 0,
        "maxzoom": 6,
        "quadkey_zoom": 0,
        "bounds": [0.0, 0.0, 3.0, 1.0],
        "tiles": { "": [&cog_str] }
    });
    fs::write(&mj_path, mj_doc.to_string()).unwrap();
    let mj_str = mj_path.to_string_lossy().to_string();

    // GeoParquet catalog
    let gp_path = dir.join("catalog.parquet");
    let (gp_bytes, _) = build_custom_stac_geoparquet(&[([0.0, 0.0, 3.0, 1.0], &cog_str)]);
    fs::write(&gp_path, gp_bytes).unwrap();
    let gp_str = gp_path.to_string_lossy().to_string();

    // Zarr v3 store
    let zarr_dir = dir.join("u32_nd7.zarr");
    write_u32_fixture_zarr(&zarr_dir);
    let zarr_str = zarr_dir.to_string_lossy().to_string();

    let engine = test_engine();

    // Register FeatureCollection named mosaic
    let fc_body = json!({
        "name": "fc1280",
        "catalog": {
            "type": "FeatureCollection",
            "features": [{
                "type": "Feature",
                "id": "scene-1",
                "bbox": [0.0, 0.0, 3.0, 1.0],
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[0.0, 0.0], [3.0, 0.0], [3.0, 1.0], [0.0, 1.0], [0.0, 0.0]]]
                },
                "properties": { "datetime": "2025-01-01T00:00:00Z" },
                "assets": { "visual": { "href": &cog_str } }
            }]
        },
        "assets": ["visual"]
    });
    let (st, _) = post_json(&engine, "/mosaic/register", &fc_body).await;
    assert_eq!(st, StatusCode::OK, "register FC mosaic");

    // Register GeoParquet named mosaic
    let gp_reg = json!({
        "name": "gp1280",
        "geoparquet_url": &gp_str,
        "assets": ["visual"]
    });
    let (st, _) = post_json(&engine, "/mosaic/register", &gp_reg).await;
    assert_eq!(st, StatusCode::OK, "register GeoParquet mosaic");

    let coords = [(0.5_f64, 0.5_f64), (1.5_f64, 0.5_f64), (2.5_f64, 0.5_f64)];
    let cases: &[(&str, [Option<f64>; 3])] = &[
        ("", [Some(f64::from(HIGH_VAL)), None, Some(0.0)]),
        ("&nodata=16777217", [None, Some(f64::from(FILE_NODATA)), Some(0.0)]),
        ("&nodata=0", [Some(f64::from(HIGH_VAL)), Some(f64::from(FILE_NODATA)), None]),
    ];

    type PointRouteCase<'a> = (&'a str, bool, Box<dyn Fn(f64, f64, &str) -> String>);
    let routes: Vec<PointRouteCase<'_>> = vec![
        (
            "/cog/point",
            false,
            Box::new({
                let u = cog_str.clone();
                move |x, y, nd| format!("/cog/point/{x},{y}?url={u}{nd}")
            }),
        ),
        (
            "/stac/point",
            false,
            Box::new({
                let u = stac_str.clone();
                move |x, y, nd| format!("/stac/point/{x},{y}?url={u}&assets=data{nd}")
            }),
        ),
        (
            "/mosaicjson/point",
            true,
            Box::new({
                let u = mj_str.clone();
                move |x, y, nd| format!("/mosaicjson/point/{x},{y}?url={u}{nd}")
            }),
        ),
        (
            "/mosaic/fc1280/point",
            true,
            Box::new(move |x, y, nd| format!("/mosaic/fc1280/point/{x},{y}?assets=visual{nd}")),
        ),
        (
            "/mosaic/gp1280/point",
            true,
            Box::new(move |x, y, nd| format!("/mosaic/gp1280/point/{x},{y}?assets=visual{nd}")),
        ),
        (
            "/zarr/point",
            false,
            Box::new({
                let u = zarr_str.clone();
                move |x, y, nd| format!("/zarr/point/{x},{y}?url={u}&variable=v{nd}")
            }),
        ),
    ];

    for (label, is_mosaic, make_uri) in &routes {
        for (nd_param, expected) in cases {
            // A COG override replaces the file's nodata (as rio-tiler does). A Zarr override is
            // masked in addition to the CF `_FillValue` (as TiTiler's xarray path does), so the
            // `_FillValue` pixel stays masked whatever `nodata=` says (#1250).
            let mut expected = *expected;
            if *label == "/zarr/point" {
                expected[1] = None;
            }
            let expected = &expected;
            let mut actual = [None; 3];
            for (i, &(lon, lat)) in coords.iter().enumerate() {
                let uri = make_uri(lon, lat, nd_param);
                let json = get_ok_json(&engine, &uri).await;
                actual[i] = parse_point_value(&json, *is_mosaic);
            }
            assert_eq!(
                actual, *expected,
                "route {label} with '{nd_param}' expected {expected:?}, got {actual:?}"
            );
        }
    }

    // Verify /mosaicjson/bbox/0,0,3,1/3x1.npy with default, nodata=16777217, and nodata=0
    type NpyCase<'a> = (&'a str, [bool; 3], [Option<u32>; 3]);
    let npy_cases: &[NpyCase<'_>] = &[
        ("", [true, false, true], [Some(HIGH_VAL), None, Some(0)]),
        ("&nodata=16777217", [false, true, true], [None, Some(FILE_NODATA), Some(0)]),
        ("&nodata=0", [true, true, false], [Some(HIGH_VAL), Some(FILE_NODATA), None]),
    ];
    for (nd_param, expected_valid, expected_vals) in npy_cases {
        let uri = format!(
            "/mosaicjson/bbox/0,0,3,1/3x1.npy?url={mj_str}&resampling=nearest{nd_param}"
        );
        let resp = get(&engine, &uri).await;
        assert_eq!(resp.status, StatusCode::OK, "bbox npy failed for '{nd_param}'");
        let (shape, vals) = parse_npy_u32(&resp.body);
        assert_eq!(shape, vec![2, 1, 3], "expected (2, 1, 3) npy shape for '{nd_param}'");
        let data_plane = &vals[0..3];
        let mask_plane = &vals[3..6];
        for i in 0..3 {
            let is_valid = mask_plane[i] == u32::MAX;
            assert_eq!(
                is_valid, expected_valid[i],
                "bbox npy mask mismatch at pixel {i} for '{nd_param}' (mask={mask_plane:?}, data={data_plane:?})"
            );
            if let Some(exp_v) = expected_vals[i] {
                assert_eq!(
                    data_plane[i], exp_v,
                    "bbox npy value mismatch at pixel {i} for '{nd_param}'"
                );
            }
        }
    }
}

#[tokio::test]
async fn pgstac_ops_preserve_f64_nodata_and_replace_semantics() {
    let dir = TempDir::new("pgstac_nodata_f64_1280");
    let u32_path = dir.join("u32_nd7.tif");
    let u16_path = dir.join("u16_nd7.tif");
    write_u32_fixture_cog(&u32_path);
    write_u16_fixture_cog(&u16_path);
    let u32_href = u32_path.to_string_lossy().to_string();
    let u16_href = u16_path.to_string_lossy().to_string();

    let engine = test_engine();
    let tiler = Arc::clone(&engine.tiler);
    let crs = cogzilla_tiler::deps::proj::CrsModel::Geographic;

    // 1. nodata_fits preserves f64 precision
    assert!(nodata_fits(f64::from(HIGH_VAL), SampleType::Uint32));
    assert!(!nodata_fits(f64::from(HIGH_VAL), SampleType::Uint16));

    // 2. uint16 out-of-range error prints exact 16777217 (NOT f32-rounded 16777216)
    let u16_cog = tiler.open_cog(&u16_href).await.unwrap();
    let err = warp_nearest(
        &tiler,
        &WarpNearestParams {
            cog: &u16_cog,
            crs: &crs,
            bounds: [0.0, 0.0, 3.0, 1.0],
            mercator: false,
            size: (3, 1),
            native: (3, 1),
            path: WarpPath::Direct,
            unscale: false,
            pool: false,
            only: &[],
            every_pixel: false,
            nodata: Some(f64::from(HIGH_VAL)),
        },
    )
    .await
    .expect_err("uint16 with nodata=16777217 must return BadRequest");
    let msg = err.to_string();
    assert!(
        msg.contains("16777217") && !msg.contains("16777216"),
        "expected exact 16777217 in error message, got: {msg}"
    );

    // 3. pgSTAC point_ops::sample_mosaic_points with f64 nodata & replace semantics
    let spec = AssetSpec {
        name: "data".to_string(),
        indexes: None,
        expression: None,
    };
    for (nodata, expected) in [
        (None, [Some(f64::from(HIGH_VAL)), None, Some(0.0)]),
        (Some(f64::from(HIGH_VAL)), [None, Some(f64::from(FILE_NODATA)), Some(0.0)]),
        (Some(0.0), [Some(f64::from(HIGH_VAL)), Some(f64::from(FILE_NODATA)), None]),
    ] {
        let mut actual = [None; 3];
        for (i, lon) in [0.5_f64, 1.5_f64, 2.5_f64].into_iter().enumerate() {
            let jobs = vec![("item-1".to_string(), vec![(spec.clone(), u32_href.clone())])];
            let res = sample_mosaic_points(
                Arc::clone(&tiler),
                jobs,
                lon,
                0.5,
                false,
                None,
                false,
                nodata,
                2,
            )
            .await
            .unwrap();
            assert_eq!(res.len(), 1);
            actual[i] = res[0]["values"][0].as_f64();
        }
        assert_eq!(
            actual, expected,
            "pgstac sample_mosaic_points with nodata={nodata:?}"
        );
    }

    // 4. pgSTAC warp_nearest & warp_nearest_f64 with with_nodata
    for (nodata, expected_valid) in [
        (Some(f64::from(HIGH_VAL)), [false, true, true]),
        (Some(0.0), [true, true, false]),
    ] {
        let cog = tiler
            .open_cog(&u32_href)
            .await
            .map(|c| tiler.store.with_nodata(&c, nodata))
            .unwrap();
        let p = WarpNearestParams {
            cog: &cog,
            crs: &crs,
            bounds: [0.0, 0.0, 3.0, 1.0],
            mercator: false,
            size: (3, 1),
            native: (3, 1),
            path: WarpPath::Direct,
            unscale: false,
            pool: false,
            only: &[],
            every_pixel: false,
            nodata,
        };
        let planes32 = warp_nearest(&tiler, &p).await.unwrap();
        let planes64 = warp_nearest_f64(&tiler, &p).await.unwrap();
        for i in 0..3 {
            assert_eq!(
                !planes32[0][i].is_nan(),
                expected_valid[i],
                "warp_nearest validity mismatch at {i} for nodata={nodata:?}: {:?}",
                planes32[0]
            );
            assert_eq!(
                !planes64[0][i].is_nan(),
                expected_valid[i],
                "warp_nearest_f64 validity mismatch at {i} for nodata={nodata:?}: {:?}",
                planes64[0]
            );
        }
        if nodata == Some(0.0) {
            assert_eq!(planes64[0][0], f64::from(HIGH_VAL));
            assert_eq!(planes64[0][1], f64::from(FILE_NODATA));
        } else {
            assert_eq!(planes64[0][1], f64::from(FILE_NODATA));
            assert_eq!(planes64[0][2], 0.0);
        }
    }

    // 5. pgSTAC compute_feature_stats_planes with nodata=16777217 and nodata=0
    let poly_json = json!({
        "type": "Polygon",
        "coordinates": [[[0.0, 0.0], [3.0, 0.0], [3.0, 1.0], [0.0, 1.0], [0.0, 0.0]]]
    });
    let (poly_mask, _) = cogzilla_tiler::deps::zonal::PolygonMask::from_geojson(&poly_json).unwrap();
    for (nodata, expected_valid) in [
        (Some(f64::from(HIGH_VAL)), [false, true, true]),
        (Some(0.0), [true, true, false]),
    ] {
        let stats_planes = compute_feature_stats_planes(
            &tiler,
            vec![("item-1".to_string(), vec![u32_href.clone()])],
            &poly_mask,
            &StatsPlanesParams {
                assets: std::slice::from_ref(&spec),
                asset_as_band: false,
                resampling: cogzilla_tiler::ResampleMode::Nearest,
                reproject: cogzilla_tiler::ResampleMode::Nearest,
                selection: Some(cogzilla_tiler::Selection::First),
                quality_expr: None,
                size: PartSize::Exact(3, 1),
                bbox: [0.0, 0.0, 3.0, 1.0],
                mercator: false,
                expression: None,
                single: false,
                algorithm: None,
                unscale: false,
                nodata,
                cover_scale: 1,
            },
            burn_polygon_counts,
        )
        .await
        .unwrap()
        .expect("non-empty stats planes");
        assert_eq!(stats_planes.canvas.len(), 1);
        assert_eq!(stats_planes.canvas[0].len(), 3);
        for i in 0..3 {
            assert_eq!(
                !stats_planes.canvas[0][i].is_nan(),
                expected_valid[i],
                "compute_feature_stats_planes validity mismatch at {i} for nodata={nodata:?}: {:?}",
                stats_planes.canvas[0]
            );
        }
    }
}
