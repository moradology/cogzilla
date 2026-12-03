//! Reader-vs-server parity integration tests for GitHub issue #957:
//! verifies that `DatasetReader::{info, point, statistics}` on `CogReader` and `ZarrReader`
//! stay in lockstep with the HTTP `/cog/{info,point,statistics}` and `/zarr/{info,point,statistics}`
//! endpoints on the same fixtures so the trait and HTTP routes cannot drift.

use crate::common;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use cogzilla_proj::{TileCoord, tile_bounds_3857};
use cogzilla_raster::SampleType;
use cogzilla_tiff::geotiff::{
    GeoTiffLayout, GeoTiffPhotometric, GeoTiffSample, GeoTiffSpec, write_geotiff,
};
use cogzilla_tiler::{
    CogReader, DatasetReader, DatasetStatsOpts, PointOpts, StatsOptions, TilerError, ZarrOpenOpts,
    ZarrReader,
};
use common::{TempDir, get, get_ok_json, test_engine};
use hyper::StatusCode;
use serde_json::{Value, json};

fn sample_type_dtype_str(st: SampleType) -> &'static str {
    match st {
        SampleType::Bool => "bool",
        SampleType::Uint1 => "uint1",
        SampleType::Uint4 => "uint4",
        SampleType::Uint8 => "uint8",
        SampleType::Uint12 => "uint12",
        SampleType::Uint16 => "uint16",
        SampleType::Uint32 => "uint32",
        SampleType::Uint64 => "uint64",
        SampleType::Int8 => "int8",
        SampleType::Int16 => "int16",
        SampleType::Int32 => "int32",
        SampleType::Int64 => "int64",
        SampleType::Float16 => "float16",
        SampleType::Float32 => "float32",
        SampleType::Float64 => "float64",
        SampleType::CInt16 => "cint16",
        SampleType::CInt32 => "cint32",
        SampleType::CFloat32 => "complex64",
        SampleType::CFloat64 => "complex128",
    }
}

fn assert_json_approx_eq(lhs: &Value, rhs: &Value, tol: f64, ctx: &str) {
    match (lhs, rhs) {
        (Value::Null, Value::Null) => {}
        (Value::Bool(a), Value::Bool(b)) => assert_eq!(a, b, "{ctx}: bool mismatch"),
        (Value::String(a), Value::String(b)) => assert_eq!(a, b, "{ctx}: string mismatch"),
        (Value::Number(a), Value::Number(b)) => {
            let fa = a.as_f64().expect("f64 lhs");
            let fb = b.as_f64().expect("f64 rhs");
            assert!(
                (fa - fb).abs() <= tol,
                "{ctx}: numeric mismatch reader={fa} vs http={fb} (tol={tol})"
            );
        }
        (Value::Array(a), Value::Array(b)) => {
            assert_eq!(a.len(), b.len(), "{ctx}: array len mismatch {a:?} vs {b:?}");
            for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
                assert_json_approx_eq(x, y, tol, &format!("{ctx}[{i}]"));
            }
        }
        (Value::Object(a), Value::Object(b)) => {
            let a_keys: Vec<&String> = a.keys().collect();
            let b_keys: Vec<&String> = b.keys().collect();
            assert_eq!(a_keys, b_keys, "{ctx}: object keys mismatch");
            for (k, va) in a {
                let vb = b.get(k).expect("key present");
                assert_json_approx_eq(va, vb, tol, &format!("{ctx}.{k}"));
            }
        }
        _ => panic!("{ctx}: type mismatch reader={lhs:?} vs http={rhs:?}"),
    }
}

fn write_f32_wgs84_cog_with_nodata(path: &Path) {
    let w = 32u32;
    let h = 32u32;
    let spec = GeoTiffSpec {
        width: w,
        height: h,
        bands: 1,
        sample: GeoTiffSample::F32,
        sample_format_tag: true,
        layout: GeoTiffLayout::Chunky,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &[],
        nodata: Some("-9999"),
        bbox: [10.0, 20.0, 14.0, 24.0],
        epsg: 4326,
    };
    let bytes = write_geotiff(&spec, |buf| {
        for y in 0..h {
            for x in 0..w {
                let v: f32 = if x < 8 && y < 8 {
                    -9999.0
                } else {
                    10.0 + (x as f32) * 2.5 + (y as f32) * 1.25
                };
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
    });
    fs::write(path, bytes).unwrap();
}

fn write_rgb_3857_cog(path: &Path, bbox: [f64; 4]) {
    let w = 16u32;
    let h = 16u32;
    let spec = GeoTiffSpec {
        width: w,
        height: h,
        bands: 3,
        sample: GeoTiffSample::U8,
        sample_format_tag: true,
        layout: GeoTiffLayout::Chunky,
        photometric: GeoTiffPhotometric::Rgb,
        extra_samples: &[],
        nodata: None,
        bbox,
        epsg: 3857,
    };
    let bytes = write_geotiff(&spec, |buf| {
        for y in 0..h {
            for x in 0..w {
                let r = (20 + x * 10) as u8;
                let g = (40 + y * 12) as u8;
                let b = (60 + ((x + y) * 5)) as u8;
                buf.extend_from_slice(&[r, g, b]);
            }
        }
    });
    fs::write(path, bytes).unwrap();
}

fn write_temporal_zarr_v2(root: &Path) {
    for sub in ["time", "x", "y", "temp"] {
        fs::create_dir_all(root.join(sub)).unwrap();
    }
    let zmeta = json!({
        "zarr_consolidated_format": 1,
        "metadata": {
            ".zgroup": { "zarr_format": 2 },
            ".zattrs": {},
            "time/.zarray": {
                "zarr_format": 2, "shape": [2], "chunks": [2],
                "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
            },
            "time/.zattrs": { "_ARRAY_DIMENSIONS": ["time"] },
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
            "temp/.zarray": {
                "zarr_format": 2, "shape": [2, 4, 4], "chunks": [2, 4, 4],
                "dtype": "<f4", "compressor": null, "fill_value": "NaN", "order": "C", "filters": null
            },
            "temp/.zattrs": { "_ARRAY_DIMENSIONS": ["time", "y", "x"] }
        }
    });
    fs::write(root.join(".zmetadata"), zmeta.to_string()).unwrap();

    let f64_bytes = |vals: &[f64]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let f32_bytes = |vals: &[f32]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };

    fs::write(root.join("time/0"), f64_bytes(&[0.0, 1.0])).unwrap();
    fs::write(root.join("x/0"), f64_bytes(&[0.5, 1.5, 2.5, 3.5])).unwrap();
    fs::write(root.join("y/0"), f64_bytes(&[3.5, 2.5, 1.5, 0.5])).unwrap();

    // Slice 0: 10..26, Slice 1: 100..116 (with pixel (0,0) = NaN to exercise masked pixels).
    let mut vals = Vec::with_capacity(32);
    for i in 0..16 {
        vals.push(10.0 + i as f32);
    }
    for i in 0..16 {
        vals.push(if i == 0 { f32::NAN } else { 100.0 + (i as f32) * 2.0 });
    }
    fs::write(root.join("temp/0.0.0"), f32_bytes(&vals)).unwrap();
}

#[tokio::test]
async fn cog_reader_vs_http_info_point_statistics_f32_with_nodata() {
    let dir = TempDir::new("parity_957_f32");
    let cog_path = dir.join("gradient_nodata.tif");
    write_f32_wgs84_cog_with_nodata(&cog_path);
    let url = cog_path.to_string_lossy().into_owned();

    let engine = test_engine();
    let reader = CogReader::open(Arc::clone(&engine.tiler), &url)
        .await
        .expect("open CogReader");

    // 1. info parity: CogReader::info() vs GET /cog/info
    let r_info = reader.info();
    let h_info = get_ok_json(&engine, &format!("/cog/info?url={url}")).await;

    let h_wgs84 = h_info["wgs84_bounds"].as_array().expect("wgs84_bounds array");
    for i in 0..4 {
        assert!(
            (r_info.bounds_wgs84[i] - h_wgs84[i].as_f64().unwrap()).abs() < 1e-6,
            "bounds_wgs84[{i}] mismatch: reader={} http={}",
            r_info.bounds_wgs84[i],
            h_wgs84[i]
        );
    }
    assert_eq!(u64::from(r_info.minzoom), h_info["minzoom"].as_u64().unwrap());
    assert_eq!(u64::from(r_info.maxzoom), h_info["maxzoom"].as_u64().unwrap());
    assert_eq!(u64::from(r_info.width), h_info["width"].as_u64().unwrap());
    assert_eq!(u64::from(r_info.height), h_info["height"].as_u64().unwrap());
    assert_eq!(u64::from(r_info.band_count), h_info["count"].as_u64().unwrap());
    assert_eq!(sample_type_dtype_str(r_info.sample_type), h_info["dtype"].as_str().unwrap());
    assert_eq!(r_info.nodata, h_info["nodata_value"].as_f64());

    // 2a. point parity (valid pixel): CogReader::point() vs GET /cog/point/{lon},{lat}
    let (lon, lat) = (12.5, 21.5);
    let r_pt = reader
        .point(lon, lat, &PointOpts::default())
        .await
        .expect("reader valid point");
    let h_pt = get_ok_json(&engine, &format!("/cog/point/{lon},{lat}?url={url}")).await;
    assert_json_approx_eq(&json!(r_pt.coordinates), &h_pt["coordinates"], 1e-9, "point.coordinates");
    assert_json_approx_eq(&json!(r_pt.values), &h_pt["values"], 1e-5, "point.values");
    assert_eq!(json!(r_pt.band_names), h_pt["band_names"]);
    let sampled_val = r_pt.values[0].expect("valid pixel must be Some");

    // 2b. point parity (declared nodata pixel in top-left 8x8 block: lon=10.5, lat=23.5)
    let (nd_lon, nd_lat) = (10.5, 23.5);
    let r_nd = reader
        .point(nd_lon, nd_lat, &PointOpts::default())
        .await
        .expect("reader nodata point");
    let h_nd = get_ok_json(&engine, &format!("/cog/point/{nd_lon},{nd_lat}?url={url}")).await;
    assert_eq!(r_nd.values, vec![None]);
    assert_eq!(h_nd["values"], json!([null]));

    // 2c. point parity (custom nodata override masking the sampled pixel)
    let nd_opts = PointOpts {
        nodata_override: Some(sampled_val),
        ..PointOpts::default()
    };
    let r_override = reader
        .point(lon, lat, &nd_opts)
        .await
        .expect("reader nodata override point");
    let h_override = get_ok_json(
        &engine,
        &format!("/cog/point/{lon},{lat}?url={url}&nodata={sampled_val}"),
    )
    .await;
    assert_eq!(r_override.values, vec![None]);
    assert_eq!(h_override["values"], json!([null]));

    // 2d. point parity (out of bounds -> NotFound / 404)
    let r_oob = reader.point(80.0, 60.0, &PointOpts::default()).await;
    assert!(
        matches!(r_oob, Err(TilerError::NotFound(_))),
        "expected TilerError::NotFound for OOB point, got {r_oob:?}"
    );
    let h_oob = get(&engine, &format!("/cog/point/80.0,60.0?url={url}")).await;
    assert_eq!(h_oob.status, StatusCode::NOT_FOUND);

    // 3a. statistics parity (default options): CogReader::statistics() vs GET /cog/statistics
    let r_stats = reader
        .statistics(&DatasetStatsOpts::default())
        .await
        .expect("reader default stats");
    let h_stats = get_ok_json(&engine, &format!("/cog/statistics?url={url}")).await;
    assert_json_approx_eq(&r_stats.to_json(), &h_stats, 1e-5, "statistics.default");

    // 3b. statistics parity (custom percentiles, histogram_bins, max_size)
    let custom_opts = DatasetStatsOpts {
        max_size: 16,
        stats: StatsOptions {
            percentiles: vec![10.0, 50.0, 90.0],
            histogram_bins: 5,
            ..StatsOptions::default()
        },
        ..DatasetStatsOpts::default()
    };
    let r_custom = reader
        .statistics(&custom_opts)
        .await
        .expect("reader custom stats");
    let h_custom = get_ok_json(
        &engine,
        &format!("/cog/statistics?url={url}&max_size=16&p=10&p=50&p=90&histogram_bins=5"),
    )
    .await;
    assert_json_approx_eq(&r_custom.to_json(), &h_custom, 1e-5, "statistics.custom");
}

#[tokio::test]
async fn cog_reader_vs_http_multiband_rgb_epsg3857_parity() {
    let dir = TempDir::new("parity_957_rgb");
    let tile = TileCoord { z: 8, x: 41, y: 99 };
    let (minx, miny, maxx, maxy) = tile_bounds_3857(tile);
    let cog_path = dir.join("rgb_3857.tif");
    write_rgb_3857_cog(&cog_path, [minx, miny, maxx, maxy]);
    let url = cog_path.to_string_lossy().into_owned();

    let engine = test_engine();
    let reader = CogReader::open(Arc::clone(&engine.tiler), &url)
        .await
        .expect("open RGB CogReader");

    // 1. info parity
    let r_info = reader.info();
    let h_info = get_ok_json(&engine, &format!("/cog/info?url={url}")).await;
    let h_wgs84 = h_info["wgs84_bounds"].as_array().expect("wgs84_bounds");
    for i in 0..4 {
        assert!(
            (r_info.bounds_wgs84[i] - h_wgs84[i].as_f64().unwrap()).abs() < 1e-5,
            "RGB bounds_wgs84[{i}] mismatch"
        );
    }
    assert_eq!(r_info.band_count, 3);
    assert_eq!(u64::from(r_info.band_count), h_info["count"].as_u64().unwrap());
    assert_eq!(u64::from(r_info.width), h_info["width"].as_u64().unwrap());
    assert_eq!(u64::from(r_info.height), h_info["height"].as_u64().unwrap());
    assert_eq!(u64::from(r_info.minzoom), h_info["minzoom"].as_u64().unwrap());
    assert_eq!(u64::from(r_info.maxzoom), h_info["maxzoom"].as_u64().unwrap());
    assert_eq!(sample_type_dtype_str(r_info.sample_type), h_info["dtype"].as_str().unwrap());

    // 2. point parity at tile center
    let center_lon = (r_info.bounds_wgs84[0] + r_info.bounds_wgs84[2]) * 0.5;
    let center_lat = (r_info.bounds_wgs84[1] + r_info.bounds_wgs84[3]) * 0.5;
    let r_pt = reader
        .point(center_lon, center_lat, &PointOpts::default())
        .await
        .expect("RGB reader point");
    let h_pt = get_ok_json(
        &engine,
        &format!("/cog/point/{center_lon},{center_lat}?url={url}"),
    )
    .await;
    assert_eq!(r_pt.values.len(), 3);
    assert_json_approx_eq(&json!(r_pt.values), &h_pt["values"], 1e-5, "rgb.point.values");
    assert_eq!(json!(r_pt.band_names), h_pt["band_names"]);

    // 3. statistics parity (all bands + bidx subset)
    let r_all = reader
        .statistics(&DatasetStatsOpts::default())
        .await
        .expect("RGB reader stats");
    let h_all = get_ok_json(&engine, &format!("/cog/statistics?url={url}")).await;
    assert_eq!(r_all.bands.len(), 3);
    assert_json_approx_eq(&r_all.to_json(), &h_all, 1e-5, "rgb.statistics.all");

    let sub_opts = DatasetStatsOpts {
        stats: StatsOptions {
            bidx: Some(vec![2, 3]),
            ..StatsOptions::default()
        },
        ..DatasetStatsOpts::default()
    };
    let r_sub = reader
        .statistics(&sub_opts)
        .await
        .expect("RGB reader bidx stats");
    let h_sub = get_ok_json(&engine, &format!("/cog/statistics?url={url}&bidx=2&bidx=3")).await;
    assert_eq!(r_sub.bands.len(), 2);
    assert_json_approx_eq(&r_sub.to_json(), &h_sub, 1e-5, "rgb.statistics.bidx_2_3");

    // 4. statistics parity with explicit nodata override on a COG without declared nodata
    let nd_val = 20.0f32;
    let nd_opts = DatasetStatsOpts {
        nodata_override: Some(f64::from(nd_val)),
        stats: StatsOptions {
            bidx: Some(vec![1]),
            ..StatsOptions::default()
        },
        ..DatasetStatsOpts::default()
    };
    let r_nd = reader
        .statistics(&nd_opts)
        .await
        .expect("RGB reader nodata override stats");
    let h_nd = get_ok_json(
        &engine,
        &format!("/cog/statistics?url={url}&bidx=1&nodata={nd_val}"),
    )
    .await;
    assert_json_approx_eq(&r_nd.to_json(), &h_nd, 1e-5, "rgb.statistics.nodata_override");
}

#[tokio::test]
async fn zarr_reader_vs_http_info_point_statistics_parity() {
    let dir = TempDir::new("parity_957_zarr");
    let zarr_dir = dir.join("temporal.zarr");
    write_temporal_zarr_v2(&zarr_dir);
    let url = zarr_dir.to_string_lossy().into_owned();

    let engine = test_engine();
    let open_opts = ZarrOpenOpts {
        sel: vec!["time=1".to_string()],
        ..ZarrOpenOpts::default_pinned()
    };
    let reader = ZarrReader::open(
        &engine.tiler.store,
        &engine.tiler.zarr_caches,
        engine.tiler.gpu.clone(),
        Some(Arc::clone(&engine.tiler.stats)),
        &url,
        Some("temp"),
        None,
        &open_opts,
    )
    .await
    .expect("open ZarrReader");

    // 1. info parity: ZarrReader::info() vs GET /zarr/info
    let r_info = reader.info();
    let h_info = get_ok_json(
        &engine,
        &format!("/zarr/info?url={url}&variable=temp&sel=time=1"),
    )
    .await;
    let h_bounds = h_info["wgs84_bounds"].as_array().expect("zarr info wgs84_bounds");
    for i in 0..4 {
        assert!(
            (r_info.bounds_wgs84[i] - h_bounds[i].as_f64().unwrap()).abs() < 1e-6,
            "zarr wgs84_bounds[{i}] mismatch"
        );
    }
    assert_eq!(u64::from(r_info.width), h_info["width"].as_u64().unwrap());
    assert_eq!(u64::from(r_info.height), h_info["height"].as_u64().unwrap());
    assert_eq!(u64::from(r_info.band_count), h_info["count"].as_u64().unwrap());
    assert_eq!(sample_type_dtype_str(r_info.sample_type), h_info["dtype"].as_str().unwrap());

    // 2. point parity: ZarrReader::point() vs GET /zarr/point/{lon},{lat}
    let (lon, lat) = (2.5, 1.5);
    let r_pt = reader
        .point(lon, lat, &PointOpts::default())
        .await
        .expect("zarr reader point");
    let h_pt = get_ok_json(
        &engine,
        &format!("/zarr/point/{lon},{lat}?url={url}&variable=temp&sel=time=1"),
    )
    .await;
    assert_json_approx_eq(&json!(r_pt.coordinates), &h_pt["coordinates"], 1e-9, "zarr.point.coordinates");
    assert_json_approx_eq(&json!(r_pt.values), &h_pt["values"], 1e-5, "zarr.point.values");
    assert_eq!(json!(r_pt.band_names), h_pt["band_names"]);

    // 3. statistics parity: ZarrReader::statistics() vs GET /zarr/statistics
    let r_stats = reader
        .statistics(&DatasetStatsOpts::default())
        .await
        .expect("zarr reader stats");
    let h_stats = get_ok_json(
        &engine,
        &format!("/zarr/statistics?url={url}&variable=temp&sel=time=1"),
    )
    .await;
    assert_json_approx_eq(&r_stats.to_json(), &h_stats, 1e-5, "zarr.statistics.default");
}
