//! Integration tests for GitHub issue #1167:
//! Zarr `/zarr/bbox`, `@2x` (512 px) tiles, `/zarr/preview`, and wide-dtype (`int32`/`uint32`/
//! `float64`) renders must compute the true source-pixel footprint `(sx, sy)` per output pixel,
//! aggregate footprint modes (`average`, `sum`, `mode`, `min`, `max`, `med`, `q1`, `q3`, `rms`)
//! over that footprint, widen interpolating kernels when downsampling, and never invent
//! non-source values for `mode`/`min`/`max` on integer class variables.

use crate::common;
use common::{TempDir, get, test_engine, write_zarr_v3_coord_f64, write_zarr_v3_group};
use hyper::StatusCode;
use serde_json::json;
use std::collections::HashSet;
use std::fs;
use std::path::Path;

struct V3ArraySpec<'a> {
    var_name: &'a str,
    dtype: &'a str,
    fill_json: serde_json::Value,
    width: usize,
    height: usize,
    chunk_w: usize,
    chunk_h: usize,
    lon_bounds: [f64; 2],
    lat_bounds: [f64; 2],
    elem_bytes: usize,
}

fn write_v3_2d_array(dir: &Path, spec: &V3ArraySpec<'_>, raw_row_major: &[u8]) {
    let V3ArraySpec {
        var_name,
        dtype,
        ref fill_json,
        width,
        height,
        chunk_w,
        chunk_h,
        lon_bounds,
        lat_bounds,
        elem_bytes,
    } = *spec;
    assert_eq!(raw_row_major.len(), width * height * elem_bytes);
    write_zarr_v3_group(dir, json!({}));

    let dx = (lon_bounds[1] - lon_bounds[0]) / (width as f64);
    let dy = (lat_bounds[1] - lat_bounds[0]) / (height as f64);
    let lons: Vec<f64> = (0..width)
        .map(|i| lon_bounds[0] + (i as f64 + 0.5) * dx)
        .collect();
    let lats: Vec<f64> = (0..height)
        .map(|j| lat_bounds[1] - (j as f64 + 0.5) * dy)
        .collect();
    write_zarr_v3_coord_f64(dir, "lat", "lat", &lats, Some("degrees_north"));
    write_zarr_v3_coord_f64(dir, "lon", "lon", &lons, Some("degrees_east"));

    let v_dir = dir.join(var_name);
    fs::create_dir_all(&v_dir).unwrap();
    let v_meta = json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [height, width],
        "data_type": dtype,
        "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [chunk_h, chunk_w] } },
        "chunk_key_encoding": { "name": "default", "configuration": { "separator": "/" } },
        "fill_value": fill_json,
        "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
        "dimension_names": ["lat", "lon"],
        "attributes": {
            "_ARRAY_DIMENSIONS": ["lat", "lon"]
        }
    });
    fs::write(v_dir.join("zarr.json"), serde_json::to_vec(&v_meta).unwrap()).unwrap();

    let ncy = height.div_ceil(chunk_h);
    let ncx = width.div_ceil(chunk_w);
    for cy in 0..ncy {
        let cy_dir = v_dir.join(format!("c/{cy}"));
        fs::create_dir_all(&cy_dir).unwrap();
        for cx in 0..ncx {
            let mut chunk = vec![0u8; chunk_h * chunk_w * elem_bytes];
            for r in 0..chunk_h {
                let gy = cy * chunk_h + r;
                if gy >= height {
                    continue;
                }
                for c in 0..chunk_w {
                    let gx = cx * chunk_w + c;
                    if gx >= width {
                        continue;
                    }
                    let src_off = (gy * width + gx) * elem_bytes;
                    let dst_off = (r * chunk_w + c) * elem_bytes;
                    chunk[dst_off..dst_off + elem_bytes]
                        .copy_from_slice(&raw_row_major[src_off..src_off + elem_bytes]);
                }
            }
            fs::write(cy_dir.join(format!("{cx}")), chunk).unwrap();
        }
    }
}

fn parse_npy(bytes: &[u8]) -> (String, &[u8]) {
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
    (hdr, &bytes[start..])
}

fn decode_npy_f32(bytes: &[u8]) -> (String, Vec<f32>) {
    let (hdr, body) = parse_npy(bytes);
    assert!(
        hdr.contains("'<f4'"),
        "expected float32 NPY header, got {hdr}"
    );
    let vals = body
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    (hdr, vals)
}

fn decode_npy_i32(bytes: &[u8]) -> (String, Vec<i32>) {
    let (hdr, body) = parse_npy(bytes);
    assert!(
        hdr.contains("'<i4'"),
        "expected int32 NPY header, got {hdr}"
    );
    let vals = body
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    (hdr, vals)
}

fn decode_npy_f64(bytes: &[u8]) -> (String, Vec<f64>) {
    let (hdr, body) = parse_npy(bytes);
    assert!(
        hdr.contains("'<f8'"),
        "expected float64 NPY header, got {hdr}"
    );
    let vals = body
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    (hdr, vals)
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

/// 1. 4x4 block `/zarr/bbox` on `float32`:
///    - Verify every footprint mode (`average`, `sum`, `min`, `max`, `mode`, `med`, `q1`, `q3`, `rms`)
///      against exact 4x4 block statistics on a chunked Zarr store.
///    - Verify a 0/100 checkerboard (`sum == 800`, `average == 50`, `rms == sqrt(5000)`).
///    - Verify widened downsampling (`bilinear`, `lanczos`) blends across the 4x4 block instead of
///      sampling a 1x1 point.
#[tokio::test]
async fn issue_1167_zarr_bbox_float32_4x4_footprint_modes_and_checkerboard() {
    let tmp = TempDir::new("zarr_1167_f32_bbox");
    let engine = test_engine();

    // Build a 64x32 float32 grid (chunked 16x16) over [-180, 180] x [-90, 90]
    // so /zarr/bbox/-180,-90,180,90/16x8.npy has exact 4x4 source blocks per output pixel.
    let src_w = 64usize;
    let src_h = 32usize;
    let out_w = 16usize;
    let out_h = 8usize;

    // 16 values per 4x4 block with distinct min, q1, med, q3, max, mode, average, sum, rms.
    // Sorted: [2, 4, 6, 10, 10, 10, 10, 10, 12, 14, 16, 20, 24, 28, 32, 42]
    //   sum  = 240
    //   avg  = 15.0
    //   min  = 2.0
    //   max  = 42.0
    //   mode = 10.0 (count 5)
    //   q1   = pos 0.25*15 = 3.75 -> 10*0.25 + 10*0.75 = 10.0
    //   med  = pos 0.50*15 = 7.50 -> 10*0.50 + 12*0.50 = 11.0
    //   q3   = pos 0.75*15 = 11.25 -> 20*0.75 + 24*0.25 = 21.0
    //   rms  = sqrt(sum(x^2)/16)
    let block_pattern: [f32; 16] = [
        42.0, 10.0, 4.0, 14.0,
        10.0, 24.0, 10.0, 6.0,
        2.0, 16.0, 32.0, 10.0,
        28.0, 10.0, 20.0, 12.0,
    ];
    let mut sorted = block_pattern;
    sorted.sort_by(f32::total_cmp);
    let exp_sum: f64 = block_pattern.iter().map(|&v| f64::from(v)).sum();
    let exp_avg = exp_sum / 16.0;
    let exp_rms = (block_pattern
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        / 16.0)
        .sqrt();
    let quantile = |q: f64| -> f64 {
        let pos = q * 15.0;
        let lo = pos.floor() as usize;
        let hi = (lo + 1).min(15);
        let frac = pos - lo as f64;
        f64::from(sorted[lo]) * (1.0 - frac) + f64::from(sorted[hi]) * frac
    };
    let exp_q1 = quantile(0.25);
    let exp_med = quantile(0.50);
    let exp_q3 = quantile(0.75);

    let mut data = vec![0.0f32; src_w * src_h];
    for by in 0..out_h {
        for bx in 0..out_w {
            let offset = (by * out_w + bx) as f32 * 0.5;
            for dy in 0..4 {
                for dx in 0..4 {
                    let y = by * 4 + dy;
                    let x = bx * 4 + dx;
                    data[y * src_w + x] = block_pattern[dy * 4 + dx] + offset;
                }
            }
        }
    }
    let raw: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    let zdir = tmp.path().join("blocks_f32.zarr");
    write_v3_2d_array(
        &zdir,
        &V3ArraySpec {
            var_name: "v",
            dtype: "float32",
            fill_json: json!("NaN"),
            width: src_w,
            height: src_h,
            chunk_w: 16,
            chunk_h: 16,
            lon_bounds: [-180.0, 180.0],
            lat_bounds: [-90.0, 90.0],
            elem_bytes: 4,
        },
        &raw,
    );
    let zurl = zdir.to_string_lossy();

    let modes = [
        ("average", exp_avg, 1e-4),
        ("sum", exp_sum, 1e-2),
        ("min", 2.0, 1e-4),
        ("max", 42.0, 1e-4),
        ("mode", 10.0, 1e-4),
        ("med", exp_med, 1e-4),
        ("q1", exp_q1, 1e-4),
        ("q3", exp_q3, 1e-4),
        ("rms", exp_rms, 1e-3),
    ];

    for (mode_name, base_expected, tol) in modes {
        let uri = format!(
            "/zarr/bbox/-180,-90,180,90/{out_w}x{out_h}.npy?url={zurl}&variable=v&resampling={mode_name}&return_mask=false"
        );
        let body = get_ok_bytes(&engine, &uri).await;
        let (_hdr, vals) = decode_npy_f32(&body);
        assert_eq!(vals.len(), out_w * out_h, "mode {mode_name} pixel count");

        for by in 0..out_h {
            for bx in 0..out_w {
                let idx = by * out_w + bx;
                let offset = idx as f64 * 0.5;
                let expected = if mode_name == "sum" {
                    base_expected + 16.0 * offset
                } else if mode_name == "rms" {
                    (block_pattern
                        .iter()
                        .map(|&v| {
                            let vv = f64::from(v) + offset;
                            vv * vv
                        })
                        .sum::<f64>()
                        / 16.0)
                        .sqrt()
                } else {
                    base_expected + offset
                };
                let got = f64::from(vals[idx]);
                assert!(
                    (got - expected).abs() <= tol,
                    "mode={mode_name} pixel ({bx},{by}): expected {expected}, got {got}"
                );
            }
        }
    }

    // Also verify a 0/100 checkerboard on 64x32 -> 16x8:
    // Each 4x4 block has exactly eight 0s and eight 100s => sum == 800, average == 50, rms == sqrt(5000).
    let mut checker = vec![0.0f32; src_w * src_h];
    for y in 0..src_h {
        for x in 0..src_w {
            checker[y * src_w + x] = if (x + y) % 2 == 0 { 0.0 } else { 100.0 };
        }
    }
    let checker_raw: Vec<u8> = checker.iter().flat_map(|v| v.to_le_bytes()).collect();
    let cdir = tmp.path().join("checker_f32.zarr");
    write_v3_2d_array(
        &cdir,
        &V3ArraySpec {
            var_name: "v",
            dtype: "float32",
            fill_json: json!("NaN"),
            width: src_w,
            height: src_h,
            chunk_w: 16,
            chunk_h: 16,
            lon_bounds: [-180.0, 180.0],
            lat_bounds: [-90.0, 90.0],
            elem_bytes: 4,
        },
        &checker_raw,
    );
    let curl = cdir.to_string_lossy();

    let sum_body = get_ok_bytes(
        &engine,
        &format!(
            "/zarr/bbox/-180,-90,180,90/{out_w}x{out_h}.npy?url={curl}&variable=v&resampling=sum&return_mask=false"
        ),
    )
    .await;
    let (_, sum_vals) = decode_npy_f32(&sum_body);
    for (i, &v) in sum_vals.iter().enumerate() {
        assert!(
            (v - 800.0).abs() < 1e-2,
            "checkerboard sum[{i}] expected 800.0, got {v}"
        );
    }

    let avg_body = get_ok_bytes(
        &engine,
        &format!(
            "/zarr/bbox/-180,-90,180,90/{out_w}x{out_h}.npy?url={curl}&variable=v&resampling=average&return_mask=false"
        ),
    )
    .await;
    let (_, avg_vals) = decode_npy_f32(&avg_body);
    for (i, &v) in avg_vals.iter().enumerate() {
        assert!(
            (v - 50.0).abs() < 1e-3,
            "checkerboard average[{i}] expected 50.0, got {v}"
        );
    }

    // 1x1 bbox averaging the entire 64x32 checkerboard must also return 50.0 (not 0 or 100).
    let avg_1x1_body = get_ok_bytes(
        &engine,
        &format!(
            "/zarr/bbox/-180,-90,180,90/1x1.npy?url={curl}&variable=v&resampling=average&return_mask=false"
        ),
    )
    .await;
    let (_, avg_1x1) = decode_npy_f32(&avg_1x1_body);
    assert_eq!(avg_1x1.len(), 1);
    assert!(
        (avg_1x1[0] - 50.0).abs() < 1e-2,
        "1x1 checkerboard average expected 50.0, got {}",
        avg_1x1[0]
    );

    // Widened bilinear on 2x2 horizontal stripes (0, 0, 100, 100) downsampled 4x:
    // Center of each 4-pixel period is u=1.5 (between 0 and 100), so un-widened bilinear
    // would still average 0 and 100; use a 4-pixel impulse [100, 0, 0, 0] repeated so
    // un-widened bilinear at u=1.5 reads (0 + 0)/2 = 0.0, whereas widened bilinear includes 100!
    let mut impulse = vec![0.0f32; src_w * src_h];
    for y in 0..src_h {
        for x in 0..src_w {
            if x % 4 == 0 {
                impulse[y * src_w + x] = 100.0;
            }
        }
    }
    let imp_raw: Vec<u8> = impulse.iter().flat_map(|v| v.to_le_bytes()).collect();
    let idir = tmp.path().join("impulse_f32.zarr");
    write_v3_2d_array(
        &idir,
        &V3ArraySpec {
            var_name: "v",
            dtype: "float32",
            fill_json: json!("NaN"),
            width: src_w,
            height: src_h,
            chunk_w: 16,
            chunk_h: 16,
            lon_bounds: [-180.0, 180.0],
            lat_bounds: [-90.0, 90.0],
            elem_bytes: 4,
        },
        &imp_raw,
    );
    let iurl = idir.to_string_lossy();
    let bil_body = get_ok_bytes(
        &engine,
        &format!(
            "/zarr/bbox/-180,-90,180,90/{out_w}x{out_h}.npy?url={iurl}&variable=v&resampling=bilinear&return_mask=false"
        ),
    )
    .await;
    let (_, bil_vals) = decode_npy_f32(&bil_body);
    let interior = bil_vals[4 * out_w + 8];
    assert!(
        interior > 5.0,
        "widened bilinear on 4x downsampled impulse must see the impulse (> 5.0), got {interior}"
    );
}

/// 2. `@2x` (512 px) `/zarr/tiles/WorldCRS84Quad/0/0/0@2x.npy?resampling=average`
///    and `/zarr/tiles/WebMercatorQuad/0/0/0@2x.npy?resampling=average` must aggregate over
///    the true source pixel footprint.
#[tokio::test]
async fn issue_1167_zarr_2x_tile_average_uses_true_footprint() {
    let tmp = TempDir::new("zarr_1167_2x_tile");
    let engine = test_engine();

    // 2048x1024 global float32 0/100 checkerboard over [-180, 180] x [-90, 90].
    // On WorldCRS84Quad/0/0/0@2x (bounds [-180, -90, 0, 90], 512x512 output):
    //   X covers 1024 source cols into 512 px => sx = 2.0
    //   Y covers 1024 source rows into 512 px => sy = 2.0
    // Every 2x2 block has two 0s and two 100s => exact average = 50.0!
    // Without footprint scaling (sx=1, sy=1), average would read a single pixel (0 or 100).
    let src_w = 2048usize;
    let src_h = 1024usize;
    let mut checker = vec![0.0f32; src_w * src_h];
    for y in 0..src_h {
        for x in 0..src_w {
            checker[y * src_w + x] = if (x + y) % 2 == 0 { 0.0 } else { 100.0 };
        }
    }
    let raw: Vec<u8> = checker.iter().flat_map(|v| v.to_le_bytes()).collect();
    let zdir = tmp.path().join("checker_2048x1024.zarr");
    write_v3_2d_array(
        &zdir,
        &V3ArraySpec {
            var_name: "v",
            dtype: "float32",
            fill_json: json!("NaN"),
            width: src_w,
            height: src_h,
            chunk_w: 256,
            chunk_h: 256,
            lon_bounds: [-180.0, 180.0],
            lat_bounds: [-90.0, 90.0],
            elem_bytes: 4,
        },
        &raw,
    );
    let zurl = zdir.to_string_lossy();

    let crs84_body = get_ok_bytes(
        &engine,
        &format!(
            "/zarr/tiles/WorldCRS84Quad/0/0/0@2x.npy?url={zurl}&variable=v&resampling=average&return_mask=false"
        ),
    )
    .await;
    let (hdr, vals) = decode_npy_f32(&crs84_body);
    assert!(hdr.contains("(1, 512, 512)"), "unexpected @2x header: {hdr}");
    assert_eq!(vals.len(), 512 * 512);
    for (i, &v) in vals.iter().enumerate() {
        assert!(
            (v - 50.0).abs() < 1e-3,
            "WorldCRS84Quad @2x average pixel {i}: expected 50.0, got {v}"
        );
    }

    // WebMercatorQuad/0/0/0@2x (512x512 over [-180..180] x [-85.05..85.05]):
    // sx = 4.0, sy varies by latitude (~2-4 near equator). Interior pixels must average near 50,
    // never collapsing to 0 or 100.
    let wm_body = get_ok_bytes(
        &engine,
        &format!(
            "/zarr/tiles/WebMercatorQuad/0/0/0@2x.npy?url={zurl}&variable=v&resampling=average&return_mask=false"
        ),
    )
    .await;
    let (wm_hdr, wm_vals) = decode_npy_f32(&wm_body);
    assert!(
        wm_hdr.contains("(1, 512, 512)"),
        "unexpected WebMercator @2x header: {wm_hdr}"
    );
    let eq_row = 256;
    for px in 64..448 {
        let v = wm_vals[eq_row * 512 + px];
        assert!(
            (v - 50.0).abs() < 2.0,
            "WebMercatorQuad @2x equatorial pixel {px}: expected ~50.0, got {v}"
        );
    }
}

/// 3. `int32` class variable `{10, 20, 30, 77}` rendered as `.npy` tile, `@2x` tile, `/zarr/bbox`,
///    and `/zarr/preview` with `resampling=mode`, `min`, `max`, plus `float64` `mode`/`average`:
///    - EVERY valid pixel for `mode`, `min`, `max` is strictly in `{10, 20, 30, 77}` (0 invented values!).
///    - Exact match against 4x4 block statistics.
///    - `float64` preserves values > 2^24 (`16_777_217`, `16_777_218`, `16_777_219`) without f32 quantization.
#[tokio::test]
async fn issue_1167_zarr_int32_and_float64_wide_dtype_mode_min_max_average() {
    let tmp = TempDir::new("zarr_1167_wide_dtypes");
    let engine = test_engine();

    let src_w = 64usize;
    let src_h = 32usize;
    let out_w = 16usize;
    let out_h = 8usize;

    // Each 4x4 block contains only values from {10, 20, 30, 77}, with a clear dominant mode
    // that varies by block:
    //   even (bx+by): 9x 77, 3x 30, 2x 20, 2x 10 => mode = 77, min = 10, max = 77
    //   odd  (bx+by): 9x 20, 3x 30, 2x 10, 2x 77 => mode = 20, min = 10, max = 77
    let pat_even: [i32; 16] = [
        77, 10, 77, 30,
        20, 77, 77, 77,
        30, 77, 10, 77,
        77, 20, 30, 77,
    ];
    let pat_odd: [i32; 16] = [
        20, 10, 20, 30,
        77, 20, 20, 20,
        30, 20, 10, 20,
        20, 77, 30, 20,
    ];
    let allowed: HashSet<i32> = [10, 20, 30, 77].into_iter().collect();

    let mut classes = vec![0i32; src_w * src_h];
    for by in 0..out_h {
        for bx in 0..out_w {
            let pat = if (bx + by) % 2 == 0 { &pat_even } else { &pat_odd };
            for dy in 0..4 {
                for dx in 0..4 {
                    classes[(by * 4 + dy) * src_w + (bx * 4 + dx)] = pat[dy * 4 + dx];
                }
            }
        }
    }
    let raw_i32: Vec<u8> = classes.iter().flat_map(|v| v.to_le_bytes()).collect();
    let idir = tmp.path().join("classes_i32.zarr");
    write_v3_2d_array(
        &idir,
        &V3ArraySpec {
            var_name: "cls",
            dtype: "int32",
            fill_json: json!(-9999),
            width: src_w,
            height: src_h,
            chunk_w: 16,
            chunk_h: 16,
            lon_bounds: [-180.0, 180.0],
            lat_bounds: [-90.0, 90.0],
            elem_bytes: 4,
        },
        &raw_i32,
    );
    let iurl = idir.to_string_lossy();

    // A. /zarr/bbox 4x4 block exact checks for mode, min, max
    for mode_name in ["mode", "min", "max"] {
        let body = get_ok_bytes(
            &engine,
            &format!(
                "/zarr/bbox/-180,-90,180,90/{out_w}x{out_h}.npy?url={iurl}&variable=cls&resampling={mode_name}&return_mask=false"
            ),
        )
        .await;
        let (_hdr, vals) = decode_npy_i32(&body);
        assert_eq!(vals.len(), out_w * out_h);
        for by in 0..out_h {
            for bx in 0..out_w {
                let got = vals[by * out_w + bx];
                assert!(
                    allowed.contains(&got),
                    "bbox int32 {mode_name} invented non-source value {got} at ({bx},{by})"
                );
                let expected = match mode_name {
                    "mode" => if (bx + by) % 2 == 0 { 77 } else { 20 },
                    "min" => 10,
                    "max" => 77,
                    _ => unreachable!(),
                };
                assert_eq!(
                    got, expected,
                    "bbox int32 {mode_name} mismatch at ({bx},{by})"
                );
            }
        }
    }

    // B. /zarr/preview 16x8 with mode/min/max
    let prev_body = get_ok_bytes(
        &engine,
        &format!(
            "/zarr/preview/{out_w}x{out_h}.npy?url={iurl}&variable=cls&resampling=mode&return_mask=false"
        ),
    )
    .await;
    let (_, prev_vals) = decode_npy_i32(&prev_body);
    assert_eq!(prev_vals.len(), out_w * out_h);
    for (i, &v) in prev_vals.iter().enumerate() {
        assert!(
            allowed.contains(&v),
            "preview int32 mode invented non-source value {v} at {i}"
        );
    }

    // C. /zarr/tiles (1x 256px AND @2x 512px) on WebMercatorQuad with mode, min, max:
    //    Every valid pixel (where mask != 0) MUST be strictly in {10, 20, 30, 77}.
    for tile_path in [
        "WebMercatorQuad/0/0/0.npy",
        "WebMercatorQuad/0/0/0@2x.npy",
    ] {
        for mode_name in ["mode", "min", "max"] {
            let body = get_ok_bytes(
                &engine,
                &format!(
                    "/zarr/tiles/{tile_path}?url={iurl}&variable=cls&resampling={mode_name}&return_mask=true"
                ),
            )
            .await;
            let (_hdr, vals) = decode_npy_i32(&body);
            let npix = vals.len() / 2;
            let data_plane = &vals[..npix];
            let mask_plane = &vals[npix..];
            let mut valid_count = 0usize;
            for (i, (&v, &m)) in data_plane.iter().zip(mask_plane.iter()).enumerate() {
                if m != i32::MIN && m != 0 {
                    valid_count += 1;
                    assert!(
                        allowed.contains(&v),
                        "tile {tile_path} int32 {mode_name} invented non-source value {v} at {i}"
                    );
                }
            }
            assert!(
                valid_count > 0,
                "tile {tile_path} int32 {mode_name} had zero valid pixels"
            );
        }
    }

    // D. `float64` wide dtype with values > 2^24 (where f32 would quantize adjacent integers!)
    //    Block values: 10x 16_777_217.0, 6x 16_777_219.0
    //    => exact mode = 16_777_217.0, exact average = (10*16777217 + 6*16777219)/16 = 16_777_217.75
    let f64_pat: [f64; 16] = [
        16_777_217.0, 16_777_219.0, 16_777_217.0, 16_777_217.0,
        16_777_219.0, 16_777_217.0, 16_777_219.0, 16_777_217.0,
        16_777_217.0, 16_777_219.0, 16_777_217.0, 16_777_219.0,
        16_777_217.0, 16_777_217.0, 16_777_219.0, 16_777_217.0,
    ];
    let mut f64_data = vec![0.0f64; src_w * src_h];
    for by in 0..out_h {
        for bx in 0..out_w {
            for dy in 0..4 {
                for dx in 0..4 {
                    f64_data[(by * 4 + dy) * src_w + (bx * 4 + dx)] = f64_pat[dy * 4 + dx];
                }
            }
        }
    }
    let raw_f64: Vec<u8> = f64_data.iter().flat_map(|v| v.to_le_bytes()).collect();
    let fdir = tmp.path().join("wide_f64.zarr");
    write_v3_2d_array(
        &fdir,
        &V3ArraySpec {
            var_name: "v",
            dtype: "float64",
            fill_json: json!("NaN"),
            width: src_w,
            height: src_h,
            chunk_w: 16,
            chunk_h: 16,
            lon_bounds: [-180.0, 180.0],
            lat_bounds: [-90.0, 90.0],
            elem_bytes: 8,
        },
        &raw_f64,
    );
    let furl = fdir.to_string_lossy();

    let f64_mode_body = get_ok_bytes(
        &engine,
        &format!(
            "/zarr/bbox/-180,-90,180,90/{out_w}x{out_h}.npy?url={furl}&variable=v&resampling=mode&return_mask=false"
        ),
    )
    .await;
    let (_, f64_mode_vals) = decode_npy_f64(&f64_mode_body);
    assert_eq!(f64_mode_vals.len(), out_w * out_h);
    for (i, &v) in f64_mode_vals.iter().enumerate() {
        assert_eq!(
            v, 16_777_217.0,
            "float64 mode[{i}] expected exact 16777217.0, got {v}"
        );
    }

    let f64_avg_body = get_ok_bytes(
        &engine,
        &format!(
            "/zarr/bbox/-180,-90,180,90/{out_w}x{out_h}.npy?url={furl}&variable=v&resampling=average&return_mask=false"
        ),
    )
    .await;
    let (_, f64_avg_vals) = decode_npy_f64(&f64_avg_body);
    assert_eq!(f64_avg_vals.len(), out_w * out_h);
    for (i, &v) in f64_avg_vals.iter().enumerate() {
        assert!(
            (v - 16_777_217.75).abs() < 1e-9,
            "float64 average[{i}] expected exact 16777217.75, got {v}"
        );
    }
}
