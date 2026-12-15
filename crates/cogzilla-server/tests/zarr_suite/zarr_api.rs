//! Integration tests for `/zarr/*` HTTP metadata routes (#372), error status table (#388),
//! pre-fetch safety caps (#386), temporal/timeseries ops (#729/#797), GPU parity (#805),
//! rectilinear/curvilinear grids, and complex SAR Zarr arrays.

use crate::common;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use bytes::Bytes;
use cogzilla_server::engine::TileEngine;
use cogzilla_zarr::fixture::ZarrFixtureBuilder;
use common::{
    GeoTiffBuilder, Grid4326, MockHttpRangeServer, TempDir, decode_npy_f32, decode_png_rgba, get,
    get_hdrs, get_json, get_ok_json, post_json, post_json_raw, send, test_engine,
    write_zarr_v3_f32_4326,
};
use hyper::StatusCode;
use serde_json::{Value, json};
use zune_jpeg::zune_core::bytestream::ZCursor;

fn f64_le(vals: &[f64]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn f32_le(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

async fn get_ok_png(engine: &Arc<TileEngine>, uri: &str) -> Bytes {
    let r = get(engine, uri).await;
    assert_eq!(
        r.status,
        StatusCode::OK,
        "GET {uri} failed: {}",
        String::from_utf8_lossy(&r.body)
    );
    assert_eq!(&r.body[..4], b"\x89PNG", "GET {uri} did not return PNG");
    r.body
}

async fn get_ok_npy_f32(engine: &Arc<TileEngine>, uri: &str) -> Vec<f32> {
    let r = get(engine, uri).await;
    assert_eq!(r.status, StatusCode::OK, "GET {uri} failed");
    decode_npy_f32(&r.body)
}

async fn get_ok_point(engine: &Arc<TileEngine>, uri: &str) -> f64 {
    get_ok_json(engine, uri).await["values"][0]
        .as_f64()
        .unwrap()
}

async fn post_ok_json(engine: &Arc<TileEngine>, uri: &str, body: &Value) -> Value {
    let (st, v) = post_json(engine, uri, body).await;
    assert_eq!(st, StatusCode::OK, "POST {uri} failed: {v}");
    v
}

fn gpu_always_engine() -> Arc<TileEngine> {
    let mut eng = TileEngine::new(64 * 1024 * 1024);
    eng.force_gpu_always();
    Arc::new(eng)
}

fn cpu_only_engine() -> Arc<TileEngine> {
    let mut eng = TileEngine::new(64 * 1024 * 1024);
    eng.gpu = cogzilla_tiler::GpuSlot::none();
    Arc::new(eng)
}

fn copy_dir_all(src: &Path, dst: &Path) {
    std::fs::create_dir_all(dst).unwrap();
    for entry in std::fs::read_dir(src).unwrap() {
        let entry = entry.unwrap();
        if entry.file_type().unwrap().is_dir() {
            copy_dir_all(&entry.path(), &dst.join(entry.file_name()));
        } else {
            std::fs::copy(entry.path(), dst.join(entry.file_name())).unwrap();
        }
    }
}

fn assert_rgba_parity(
    a: &[u8],
    b: &[u8],
    w: u32,
    h: u32,
    skip_border: bool,
    max_diff: i32,
    ctx: &str,
) {
    assert_eq!(
        (a.len(), b.len()),
        ((w * h * 4) as usize, (w * h * 4) as usize),
        "{ctx}"
    );
    let (r0, c0) = (usize::from(skip_border), usize::from(skip_border));
    let (r1, c1) = (
        (h as usize).saturating_sub(r0),
        (w as usize).saturating_sub(c0),
    );
    let (mut worst, mut bad, total) = (0i32, 0usize, (r1 - r0) * (c1 - c0));
    for row in r0..r1 {
        for col in c0..c1 {
            let off = (row * (w as usize) + col) * 4;
            let d = (0..4)
                .map(|ch| (i32::from(a[off + ch]) - i32::from(b[off + ch])).abs())
                .max()
                .unwrap();
            worst = worst.max(d);
            if d > max_diff {
                bad += 1;
            }
        }
    }
    assert!(
        bad <= total / 200,
        "{ctx}: {bad}/{total} pixels exceeded channel diff {max_diff} (worst={worst})"
    );
}

async fn assert_png_parity(
    cpu: &Arc<TileEngine>,
    gpu: &Arc<TileEngine>,
    uri: &str,
    skip_border: bool,
    max_diff: i32,
) {
    let (cb, gb) = (get_ok_png(cpu, uri).await, get_ok_png(gpu, uri).await);
    let ((cw, ch, cr), (gw, gh, gr)) = (decode_png_rgba(&cb), decode_png_rgba(&gb));
    assert_eq!((cw, ch), (gw, gh), "{uri}");
    assert_rgba_parity(&cr, &gr, cw, ch, skip_border, max_diff, uri);
}

struct V3TemporalCubeSpec {
    w: usize,
    h: usize,
    n_steps: usize,
    chunk_t: usize,
    chunk_y: usize,
    chunk_x: usize,
    day_step: f64,
    consolidated: bool,
    write_chunks: bool,
}

/// Write a 3D `[time, y, x]` Zarr v3 store (optionally inline-consolidated and/or chunk-populated).
fn write_v3_temporal_cube(
    root: &Path,
    spec: &V3TemporalCubeSpec,
    val_at: impl Fn(usize, usize, usize) -> f64,
) {
    let V3TemporalCubeSpec {
        w,
        h,
        n_steps,
        chunk_t,
        chunk_y,
        chunk_x,
        day_step,
        consolidated,
        write_chunks,
    } = *spec;
    let xs: Vec<f64> = (0..w).map(|c| c as f64 + 0.5).collect();
    let ys: Vec<f64> = (0..h).map(|r| (h - 1 - r) as f64 + 0.5).collect();
    let times: Vec<f64> = (0..n_steps).map(|m| (m as f64) * day_step).collect();

    let mut b = ZarrFixtureBuilder::v3()
        .consolidated(consolidated)
        .group_attrs(json!({"Conventions": "CF-1.8"}))
        .lat_lon_f64(&ys, &xs)
        .coord_f64(
            "time",
            &times,
            json!({"standard_name": "time", "units": "days since 2020-01-01", "calendar": "360_day"}),
        )
        .array_meta(
            "tas",
            &[n_steps as u64, h as u64, w as u64],
            &[chunk_t as u64, chunk_y as u64, chunk_x as u64],
            "float64",
            &["time", "y", "x"],
            if write_chunks { json!("NaN") } else { Value::Null },
            json!({"units": "degC"}),
        );

    if write_chunks {
        for tz in 0..n_steps.div_ceil(chunk_t) {
            for ty in 0..h.div_ceil(chunk_y) {
                for tx in 0..w.div_ceil(chunk_x) {
                    let mut chunk = Vec::with_capacity(chunk_t * chunk_y * chunk_x);
                    for lz in 0..chunk_t {
                        let m = tz * chunk_t + lz;
                        for ly in 0..chunk_y {
                            let gy = ty * chunk_y + ly;
                            for lx in 0..chunk_x {
                                let gx = tx * chunk_x + lx;
                                chunk.push(if m < n_steps && gy < h && gx < w {
                                    val_at(m, gy, gx)
                                } else {
                                    f64::NAN
                                });
                            }
                        }
                    }
                    b = b.chunk("tas", &[tz, ty, tx], f64_le(&chunk));
                }
            }
        }
    }
    b.write_to_dir(root);
}

struct V3RasterStoreSpec<'a> {
    var: &'a str,
    dtype_str: &'a str,
    fill_json: Value,
    w: usize,
    h: usize,
    cw: usize,
    ch: usize,
    xs: &'a [f64],
    ys: &'a [f64],
    var_attrs: Value,
}

fn write_v3_raster_store(
    root: &Path,
    spec: V3RasterStoreSpec<'_>,
    chunk_bytes_fn: impl Fn(usize, usize, usize, usize) -> Vec<u8>,
) {
    let V3RasterStoreSpec {
        var,
        dtype_str,
        fill_json,
        w,
        h,
        cw,
        ch,
        xs,
        ys,
        mut var_attrs,
    } = spec;
    let _ = std::fs::remove_dir_all(root);
    var_attrs["grid_mapping"] = json!("spatial_ref");
    let mut b = ZarrFixtureBuilder::v3()
        .group_attrs(json!({"Conventions": "CF-1.8"}))
        .coord_f64("x", xs, json!({"axis": "X"}))
        .coord_f64("y", ys, json!({"axis": "Y"}))
        .array_meta(
            "spatial_ref",
            &[],
            &[],
            "int64",
            &[],
            json!(0),
            json!({"grid_mapping_name": "latitude_longitude"}),
        )
        .array_meta(
            var,
            &[h as u64, w as u64],
            &[ch as u64, cw as u64],
            dtype_str,
            &["y", "x"],
            fill_json,
            var_attrs,
        );
    for cy in 0..h.div_ceil(ch) {
        for cx in 0..w.div_ceil(cw) {
            b = b.chunk(var, &[cy, cx], chunk_bytes_fn(cy, cx, ch, cw));
        }
    }
    b.write_to_dir(root);
}

/// Build a consolidated Zarr v3 2D float32 store (optionally declaring `sharding_indexed`).
fn write_synth_v3_consolidated(root: &Path, var_name: &str, sharded: bool) {
    let (w, h) = (128usize, 128usize);
    let (lon0, lat0, lon1, lat1) = (-122.5f64, 37.5f64, -122.0f64, 38.0f64);
    let (dx, dy) = ((lon1 - lon0) / w as f64, (lat1 - lat0) / h as f64);
    let xs: Vec<f64> = (0..w).map(|i| lon0 + (i as f64 + 0.5) * dx).collect();
    let ys: Vec<f64> = (0..h).map(|i| lat1 - (i as f64 + 0.5) * dy).collect();
    let var_attrs = json!({"_ARRAY_DIMENSIONS": ["y", "x"], "crs": "EPSG:4326", "transform": [dx, 0.0, lon0, 0.0, -dy, lat1]});

    let mut b = ZarrFixtureBuilder::v3()
        .consolidated(true)
        .group_attrs(json!({"Conventions": "CF-1.8"}))
        .coord_f64("x", &xs, json!({"axis": "X", "units": "degrees_east"}))
        .coord_f64("y", &ys, json!({"axis": "Y", "units": "degrees_north"}));
    if sharded {
        b = b.meta_file(
            format!("{var_name}/zarr.json"),
            json!({
                "zarr_format": 3, "node_type": "array", "shape": [h, w], "data_type": "float32",
                "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [h, w]}},
                "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                "fill_value": "NaN", "dimension_names": ["y", "x"], "attributes": var_attrs,
                "codecs": [{
                    "name": "sharding_indexed",
                    "configuration": {
                        "chunk_shape": [32, 32],
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                        "index_codecs": [{"name": "bytes", "configuration": {"endian": "little"}}, {"name": "crc32c"}],
                        "index_location": "end"
                    }
                }]
            }),
        );
    } else {
        let vals: Vec<f32> = (0..h)
            .flat_map(|r| (0..w).map(move |c| 100.0 + (r + c) as f32 * 3.0))
            .collect();
        b = b
            .array_meta(
                var_name,
                &[h as u64, w as u64],
                &[h as u64, w as u64],
                "float32",
                &["y", "x"],
                json!("NaN"),
                var_attrs,
            )
            .chunk(var_name, &[0, 0], f32_le(&vals));
    }
    b.write_to_dir(root);
}

#[tokio::test]
async fn zarr_metadata_routes_answer_for_v2_v3_sharded_and_3d_time() {
    let tmp = TempDir::new("zarr_meta_routes");
    let dir = tmp.path();

    // 1. v2_consolidated.zarr
    {
        let (w, h) = (128usize, 128usize);
        let xs: Vec<f64> = (0..w)
            .map(|i| -122.5 + (i as f64 + 0.5) * (0.5 / w as f64))
            .collect();
        let ys: Vec<f64> = (0..h)
            .map(|i| 38.0 - (i as f64 + 0.5) * (0.5 / h as f64))
            .collect();
        let vals: Vec<f32> = (0..h * w).map(|i| 100.0 + (i % 128) as f32 * 5.0).collect();
        ZarrFixtureBuilder::v2()
            .consolidated(true)
            .group_attrs(json!({"Conventions": "CF-1.8"}))
            .coord_f64("x", &xs, json!({"units": "degrees_east"}))
            .coord_f64("y", &ys, json!({"units": "degrees_north"}))
            .array_meta(
                "temp",
                &[h as u64, w as u64],
                &[h as u64, w as u64],
                "<f4",
                &["y", "x"],
                json!("NaN"),
                json!({}),
            )
            .chunk("temp", &[0, 0], f32_le(&vals))
            .write_to_dir(&dir.join("v2_consolidated.zarr"));
    }
    // 2. v3_consolidated.zarr & v3_sharded.zarr
    write_synth_v3_consolidated(&dir.join("v3_consolidated.zarr"), "temp", false);
    write_synth_v3_consolidated(&dir.join("v3_sharded.zarr"), "data", true);

    // 3. time_3d_noleap.zarr
    ZarrFixtureBuilder::v3()
        .group_attrs(json!({"Conventions": "CF-1.8"}))
        .coord_f64(
            "x",
            &[-122.4, -122.3, -122.2, -122.1],
            json!({"units": "degrees_east"}),
        )
        .coord_f64(
            "y",
            &[37.9, 37.8, 37.7, 37.6],
            json!({"units": "degrees_north"}),
        )
        .coord_f64(
            "time",
            &[0.0, 31.0, 59.0],
            json!({"units": "days since 2000-01-01", "calendar": "noleap"}),
        )
        .array_meta(
            "temp",
            &[3, 4, 4],
            &[3, 4, 4],
            "float32",
            &["time", "y", "x"],
            json!("NaN"),
            json!({}),
        )
        .chunk("temp", &[0, 0, 0], f32_le(&[10.0f32; 3 * 4 * 4]))
        .write_to_dir(&dir.join("time_3d_noleap.zarr"));

    // 4. irregular_coords.zarr
    ZarrFixtureBuilder::v3()
        .group_attrs(json!({"Conventions": "CF-1.8"}))
        .coord_f64(
            "x",
            &[-122.5, -122.4, -122.2, -121.8],
            json!({"units": "degrees_east"}),
        )
        .coord_f64(
            "y",
            &[38.0, 37.9, 37.7, 37.3],
            json!({"units": "degrees_north"}),
        )
        .array_meta(
            "temp",
            &[4, 4],
            &[4, 4],
            "float32",
            &["y", "x"],
            json!("NaN"),
            json!({}),
        )
        .chunk("temp", &[0, 0], f32_le(&[1.0f32; 16]))
        .write_to_dir(&dir.join("irregular_coords.zarr"));

    let engine = test_engine();

    for (store_name, var_name, expected_ver, expected_sharded) in [
        ("v2_consolidated.zarr", "temp", 2, false),
        ("v3_consolidated.zarr", "temp", 3, false),
        ("v3_sharded.zarr", "data", 3, true),
    ] {
        let url = dir.join(store_name).to_string_lossy().to_string();
        let info = get_ok_json(&engine, &format!("/zarr/info?url={url}")).await;
        assert_eq!(
            (
                &info["variable"],
                &info["width"],
                &info["height"],
                &info["dtype"]
            ),
            (
                &json!(var_name),
                &json!(128),
                &json!(128),
                &json!("float32")
            )
        );

        let gj = get_ok_json(&engine, &format!("/zarr/info.geojson?url={url}")).await;
        assert_eq!(
            (
                &gj["type"],
                &gj["geometry"]["type"],
                &gj["properties"]["variable"]
            ),
            (&json!("Feature"), &json!("Polygon"), &json!(var_name))
        );

        assert_eq!(
            get_ok_json(&engine, &format!("/zarr/bounds?url={url}")).await["bounds"]
                .as_array()
                .unwrap()
                .len(),
            4
        );

        let val = get_ok_json(&engine, &format!("/zarr/validate?url={url}")).await;
        assert_eq!(
            (
                &val["valid"],
                &val["version"],
                &val["consolidated"],
                &val["sharded"],
                &val["regular_grid"]
            ),
            (
                &json!(true),
                &json!(expected_ver),
                &json!(true),
                &json!(expected_sharded),
                &json!(true)
            )
        );

        assert!(
            get_ok_json(&engine, &format!("/zarr/dataset/keys?url={url}"))
                .await
                .as_array()
                .unwrap()
                .contains(&json!(var_name))
        );
        let dims = get_ok_json(&engine, &format!("/zarr/dataset/dimensions?url={url}")).await;
        assert_eq!((&dims["x"], &dims["y"]), (&json!(128), &json!(128)));
        assert!(
            get_ok_json(&engine, &format!("/zarr/dataset/dict?url={url}")).await["data_vars"]
                .get(var_name)
                .is_some()
        );
    }

    let t_url = dir
        .join("time_3d_noleap.zarr")
        .to_string_lossy()
        .to_string();
    let t_coord = get_ok_json(
        &engine,
        &format!("/zarr/dataset/coordinates/time?url={t_url}&decode_times=true"),
    )
    .await;
    assert_eq!(
        (&t_coord["data"][0], &t_coord["data"][2]),
        (&json!("2000-01-01T00:00:00"), &json!("2000-03-01T00:00:00"))
    );
    let t_raw = get_ok_json(
        &engine,
        &format!("/zarr/dataset/coordinates/time?url={t_url}&decode_times=false"),
    )
    .await;
    assert_eq!(t_raw["data"][2], 59.0);

    let irr_url = dir
        .join("irregular_coords.zarr")
        .to_string_lossy()
        .to_string();
    let _ = get_ok_json(&engine, &format!("/zarr/info?url={irr_url}")).await;
    assert_eq!(
        get(&engine, "/zarr/info?url=/nonexistent/store.zarr")
            .await
            .status,
        StatusCode::NOT_FOUND
    );
}

#[tokio::test]
async fn zarr_raster_routes_and_geotiff_twin_http_tile_parity() {
    let fixtures_tmp = TempDir::new("zarr_raster_twin");
    let dir = fixtures_tmp.path();

    // Synthesize byte-identical EPSG:3857 GeoTIFF + Zarr v3 twin covering SF Bay (tile 10/163/395, WorldCRS84Quad/8/81/74, etc.).
    let (w, h) = (128u32, 128u32);
    let merc_bounds = [-13_700_000.0f64, 4_430_000.0, -13_550_000.0, 4_620_000.0];
    let (mx0, my0, mx1, my1) = (
        merc_bounds[0],
        merc_bounds[1],
        merc_bounds[2],
        merc_bounds[3],
    );
    let dx = (mx1 - mx0) / f64::from(w);
    let dy = (my1 - my0) / f64::from(h);
    let val_fn = |gx: u32, gy: u32| 100.0 + (gy as f32) * 3.0 + (gx as f32) * 3.0;
    let tif_vals: Vec<f32> = (0..h)
        .flat_map(|gy| (0..w).map(move |gx| val_fn(gx, gy)))
        .collect();
    GeoTiffBuilder::new(w, h)
        .geo_bbox(3857, merc_bounds)
        .nodata("NaN")
        .pixels_f32(&tif_vals)
        .write(&dir.join("geotiff_twin.tif"));
    {
        let xs: Vec<f64> = (0..w).map(|i| mx0 + (i as f64 + 0.5) * dx).collect();
        let ys: Vec<f64> = (0..h).map(|i| my1 - (i as f64 + 0.5) * dy).collect();
        let wkt = "PROJCS[\"WGS 84 / Pseudo-Mercator\",AUTHORITY[\"EPSG\",\"3857\"]]";
        ZarrFixtureBuilder::v3()
            .group_attrs(json!({"Conventions": "CF-1.8"}))
            .array_meta(
                "spatial_ref",
                &[],
                &[],
                "int64",
                &[],
                json!(0),
                json!({"crs_wkt": wkt, "spatial_ref": wkt}),
            )
            .coord_f64("x", &xs, json!({"axis": "x", "units": "m"}))
            .coord_f64("y", &ys, json!({"axis": "y", "units": "m"}))
            .array_meta(
                "data",
                &[u64::from(h), u64::from(w)],
                &[u64::from(h), u64::from(w)],
                "float32",
                &["y", "x"],
                json!("NaN"),
                json!({"grid_mapping": "spatial_ref"}),
            )
            .chunk("data", &[0, 0], f32_le(&tif_vals))
            .write_to_dir(&dir.join("geotiff_twin.zarr"));
    }

    // Synthesize 2-level OME-Zarr multiscale store over SF Bay.
    let (lon0, lon1, lat1) = (-123.0f64, -122.0f64, 38.0f64);
    let px_w = (lon1 - lon0) / f64::from(w);
    let mut ms = ZarrFixtureBuilder::v3().group_attrs(
        json!({"multiscales": [{"name": "temp", "datasets": [{"path": "0"}, {"path": "1"}]}]}),
    );
    for (lvl, dim, scale) in [("0", 128u32, px_w), ("1", 32u32, px_w * 4.0)] {
        let vals: Vec<f32> = (0..dim)
            .flat_map(|r| (0..dim).map(move |c| 100.0 + (r + c) as f32 * 4.0))
            .collect();
        let xs: Vec<f64> = (0..dim).map(|i| lon0 + (i as f64 + 0.5) * scale).collect();
        let ys: Vec<f64> = (0..dim).map(|i| lat1 - (i as f64 + 0.5) * scale).collect();
        let d = u64::from(dim);
        ms = ms
            .group(lvl, json!({}))
            .array_meta(
                &format!("{lvl}/temp"),
                &[d, d],
                &[d, d],
                "float32",
                &["y", "x"],
                json!("NaN"),
                json!({"crs": "EPSG:4326", "transform": [scale, 0.0, lon0, 0.0, -scale, lat1]}),
            )
            .chunk(&format!("{lvl}/temp"), &[0, 0], f32_le(&vals))
            .array_meta(
                &format!("{lvl}/x"),
                &[d],
                &[d],
                "float64",
                &["x"],
                json!("NaN"),
                json!({"axis": "x", "units": "degrees_east"}),
            )
            .chunk(&format!("{lvl}/x"), &[0], f64_le(&xs))
            .array_meta(
                &format!("{lvl}/y"),
                &[d],
                &[d],
                "float64",
                &["y"],
                json!("NaN"),
                json!({"axis": "y", "units": "degrees_north"}),
            )
            .chunk(&format!("{lvl}/y"), &[0], f64_le(&ys));
    }
    ms.write_to_dir(&dir.join("multiscale.zarr"));

    // Synthesize v3_consolidated.zarr for freshness / ETag invalidation checks.
    write_synth_v3_consolidated(&dir.join("v3_consolidated.zarr"), "temp", false);

    let engine = test_engine();
    let zarr_url = dir.join("geotiff_twin.zarr").to_string_lossy().to_string();
    let tif_url = dir.join("geotiff_twin.tif").to_string_lossy().to_string();

    let tj = get_ok_json(
        &engine,
        &format!("/zarr/WebMercatorQuad/tilejson.json?url={zarr_url}"),
    )
    .await;
    assert_eq!(tj["tilejson"], "3.0.0");
    assert!(
        tj["tiles"][0]
            .as_str()
            .unwrap()
            .contains("/zarr/tiles/WebMercatorQuad/")
    );
    for (uri, needle) in [
        (
            format!("/zarr/WebMercatorQuad/map.html?url={zarr_url}"),
            "tilejson.json",
        ),
        (
            format!("/zarr/WebMercatorQuad/WMTSCapabilities.xml?url={zarr_url}"),
            "Capabilities",
        ),
    ] {
        let r = get(&engine, &uri).await;
        assert_eq!(r.status, StatusCode::OK);
        assert!(std::str::from_utf8(&r.body).unwrap().contains(needle));
    }
    assert_eq!(
        get_ok_json(&engine, &format!("/zarr/tiles?url={zarr_url}")).await["tilesets"]
            .as_array()
            .unwrap()
            .len(),
        13
    );

    // HTTP tile parity + ETag/304 + OOB 404 + foreign TMS.
    let z_uri = format!(
        "/zarr/tiles/WebMercatorQuad/10/163/395.png?url={zarr_url}&rescale=100,900&colormap_name=viridis&resampling=bilinear"
    );
    let c_uri = format!(
        "/cog/tiles/WebMercatorQuad/10/163/395.png?url={tif_url}&rescale=100,900&colormap_name=viridis&resampling=bilinear"
    );
    let (zr, cr) = (get(&engine, &z_uri).await, get(&engine, &c_uri).await);
    assert_eq!((zr.status, cr.status), (StatusCode::OK, StatusCode::OK));
    assert_eq!(
        zr.body, cr.body,
        "HTTP /zarr/tiles PNG must be byte-identical to /cog/tiles PNG"
    );

    let etag = zr.etag().expect("expected ETag").to_string();
    let r304 = get_hdrs(&engine, &z_uri, &[("If-None-Match", &etag)]).await;
    assert_eq!(r304.status, StatusCode::NOT_MODIFIED);
    assert!(r304.body.is_empty());

    assert_eq!(
        get(
            &engine,
            &format!("/zarr/tiles/WebMercatorQuad/10/0/0.png?url={zarr_url}")
        )
        .await
        .status,
        StatusCode::NOT_FOUND
    );
    assert!(
        !get_ok_png(
            &engine,
            &format!("/zarr/tiles/WorldCRS84Quad/8/81/74.png?url={zarr_url}&rescale=100,900")
        )
        .await
        .is_empty()
    );

    let zv = get_ok_point(&engine, &format!("/zarr/point/-122.2,37.8?url={zarr_url}")).await;
    let cv = get_ok_point(&engine, &format!("/cog/point/-122.2,37.8?url={tif_url}")).await;
    assert!((zv - cv).abs() < 1e-4, "point mismatch: zarr={zv} cog={cv}");

    let _ = get_ok_png(
        &engine,
        &format!("/zarr/preview/128x128.png?url={zarr_url}&rescale=100,900"),
    )
    .await;
    let _ = get_ok_png(
        &engine,
        &format!("/zarr/bbox/-122.5,37.5,-122.0,38.0/64x64.png?url={zarr_url}&rescale=100,900"),
    )
    .await;

    for qs in [
        "algorithm=curvature&algorithm_params=%7B%22kind%22%3A%22profile%22%7D",
        "algorithm=tri",
        "algorithm=roughness",
        "algorithm=tpi&algorithm_params=%7B%22radius%22%3A8%7D",
    ] {
        for ext in ["png", "npy"] {
            let r = get(
                &engine,
                &format!("/zarr/tiles/WebMercatorQuad/10/163/395.{ext}?url={zarr_url}&{qs}"),
            )
            .await;
            assert_eq!(r.status, StatusCode::OK, "zarr {qs} .{ext} failed");
            assert!(!r.body.is_empty());
        }
    }

    // GET & POST /zarr/statistics parity with /cog/statistics + POST /zarr/feature.
    let zstats = get_ok_json(&engine, &format!("/zarr/statistics?url={zarr_url}")).await;
    let cstats = get_ok_json(
        &engine,
        &format!("/cog/statistics?url={tif_url}&max_size=0"),
    )
    .await;
    assert_eq!(zstats["b1"]["count"], cstats["b1"]["count"]);
    assert!(
        (zstats["b1"]["mean"].as_f64().unwrap() - cstats["b1"]["mean"].as_f64().unwrap()).abs()
            < 1e-4
    );

    let poly = json!({
        "type": "Feature", "properties": {},
        "geometry": {"type": "Polygon", "coordinates": [[[-122.4, 37.6], [-122.0, 37.6], [-122.0, 37.9], [-122.4, 37.9], [-122.4, 37.6]]]}
    });
    let zps = post_ok_json(&engine, &format!("/zarr/statistics?url={zarr_url}"), &poly).await;
    let cps = post_ok_json(
        &engine,
        &format!("/cog/statistics?url={tif_url}&max_size=0"),
        &poly,
    )
    .await;
    let (zb1, cb1) = (
        &zps["properties"]["statistics"]["b1"],
        &cps["properties"]["statistics"]["b1"],
    );
    assert!((zb1["count"].as_f64().unwrap() - cb1["count"].as_f64().unwrap()).abs() < 1e-6);
    assert!((zb1["mean"].as_f64().unwrap() - cb1["mean"].as_f64().unwrap()).abs() < 1e-4);
    assert!((zb1["area"].as_f64().unwrap() - cb1["area"].as_f64().unwrap()).abs() < 1e-2);

    let feat = post_json_raw(
        &engine,
        &format!("/zarr/feature/64x64.png?url={zarr_url}&rescale=100,900"),
        &poly,
    )
    .await;
    assert_eq!(
        (feat.status, &feat.body[..4]),
        (StatusCode::OK, b"\x89PNG".as_slice())
    );

    // /metrics exposes Zarr counters & multiscale fixture serves low/high zoom tiles.
    let mr = get(&engine, "/metrics").await;
    assert_eq!(mr.status, StatusCode::OK);
    let mtxt = std::str::from_utf8(&mr.body).unwrap();
    for metric in [
        "cogzilla_zarr_chunks_fetched_total",
        "cogzilla_zarr_chunk_holes_total",
        "cogzilla_zarr_bytes_decoded_total",
        "cogzilla_zarr_cap_refusals_total",
    ] {
        assert!(mtxt.contains(metric), "missing {metric}");
    }

    let ms_url = dir.join("multiscale.zarr").to_string_lossy().to_string();
    let _ = get_ok_png(
        &engine,
        &format!("/zarr/tiles/WebMercatorQuad/9/81/197.png?url={ms_url}&rescale=100,900"),
    )
    .await;
    let _ = get_ok_png(
        &engine,
        &format!("/zarr/tiles/WebMercatorQuad/11/327/791.png?url={ms_url}&rescale=100,900"),
    )
    .await;

    // Freshness & validator ETag (#387), HEAD, percent-encoded url, unified TileCache (#542).
    let tmp = TempDir::new("zarr_freshness");
    copy_dir_all(&dir.join("v3_consolidated.zarr"), tmp.path());
    let tmp_url = tmp.path().to_string_lossy().to_string();
    let tile_uri =
        format!("/zarr/tiles/WebMercatorQuad/9/81/197.png?url={tmp_url}&rescale=100,900");
    let r1 = get(&engine, &tile_uri).await;
    assert_eq!(r1.status, StatusCode::OK);
    let etag1 = r1.etag().expect("expected ETag").to_string();
    assert!(
        etag1.starts_with("W/\"cgz-"),
        "expected unified weak ETag format, got {etag1}"
    );
    assert_eq!(
        get_hdrs(&engine, &tile_uri, &[("If-None-Match", &etag1)])
            .await
            .status,
        StatusCode::NOT_MODIFIED
    );

    let zjson_path = tmp.join("zarr.json");
    let mut zjson = std::fs::read_to_string(&zjson_path).unwrap();
    zjson.push('\n');
    std::fs::write(&zjson_path, zjson).unwrap();
    let r2 = get_hdrs(&engine, &tile_uri, &[("If-None-Match", &etag1)]).await;
    assert_eq!(
        (r2.status, &r2.body[..4]),
        (StatusCode::OK, b"\x89PNG".as_slice())
    );
    assert_ne!(r2.etag(), Some(etag1.as_str()));

    let head = send(&engine, "HEAD", &tile_uri, &[], None).await;
    assert_eq!(head.status, StatusCode::OK);
    assert!(head.etag().is_some());
    assert!(
        head.header("content-length")
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0)
            > 0
    );
    assert!(head.body.is_empty());

    assert!(
        get_ok_json(&engine, &format!("/zarr/bounds?%75%72%6C={tmp_url}")).await["bounds"]
            .is_array()
    );
    assert!(engine.stats.tiles_served.load(Ordering::Relaxed) > 0);
    let _ = get_ok_png(
        &engine,
        &format!("/zarr/tiles/WebMercatorQuad/9/81/197?url={tmp_url}&rescale=100,900&format=png"),
    )
    .await;
    let rw = get(
        &engine,
        &format!("/zarr/tiles/WebMercatorQuad/9/81/197?url={tmp_url}&rescale=100,900&format=webp"),
    )
    .await;
    assert_eq!(
        (rw.status, &rw.body[..4]),
        (StatusCode::OK, b"RIFF".as_slice())
    );
    assert!(engine.tile_cache.misses.load(Ordering::Relaxed) > 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn zarr_tile_cache_coalesces_concurrent_requests() {
    let tmp = TempDir::new("zarr_coalesce");
    let zarr_dir = tmp.join("geotiff_twin.zarr");
    write_zarr_v3_f32_4326(
        &zarr_dir,
        "temp",
        Grid4326 {
            width: 128,
            height: 128,
            origin_lon: -122.5,
            origin_lat: 38.0,
            px_w: 0.5 / 128.0,
            px_h: 0.5 / 128.0,
        },
        (64, 64),
        |gx, gy| 100.0 + (gy as f32) * 3.0 + (gx as f32) * 3.0,
    );
    let engine = Arc::new(TileEngine::new(64 * 1024 * 1024).with_aimd(
        cogzilla_server::aimd::AimdLimiter::new(false, 64, 1, 64, 1000),
    ));
    let zarr_url = zarr_dir.to_string_lossy().to_string();
    let uri = format!(
        "/zarr/tiles/WebMercatorQuad/10/163/395.png?url={zarr_url}&rescale=100,900&colormap_name=viridis&resampling=bilinear"
    );

    let barrier = Arc::new(tokio::sync::Barrier::new(32));
    let handles: Vec<_> = (0..32)
        .map(|_| {
            let (eng, u, b) = (Arc::clone(&engine), uri.clone(), Arc::clone(&barrier));
            tokio::spawn(async move {
                b.wait().await;
                get(&eng, &u).await
            })
        })
        .collect();

    let mut first_body: Option<Bytes> = None;
    for h in handles {
        let r = h.await.unwrap();
        assert_eq!(
            (r.status, &r.body[..4]),
            (StatusCode::OK, b"\x89PNG".as_slice())
        );
        assert!(r.etag().unwrap_or("").starts_with("W/\"cgz-"));
        if let Some(ref fb) = first_body {
            assert_eq!(&r.body, fb);
        } else {
            first_body = Some(r.body);
        }
    }
    let (misses, coalesced) = (
        engine.tile_cache.misses.load(Ordering::Relaxed),
        engine.tile_cache.coalesced.load(Ordering::Relaxed),
    );
    assert!(
        coalesced > 0 && misses < 32,
        "misses={misses}, coalesced={coalesced}"
    );

    // #724: SAR speckle filters (lee, gamma_map) & expression=db compose cleanly on /zarr/*.
    for u in [
        format!(
            "/zarr/tiles/WebMercatorQuad/10/163/395.png?url={zarr_url}&algorithm=lee&algorithm_params=%7B%22window%22%3A5%2C%22looks%22%3A4%7D&rescale=100,900&colormap_name=viridis"
        ),
        format!(
            "/zarr/tiles/WebMercatorQuad/10/163/395.png?url={zarr_url}&algorithm=gamma_map&expression=db&algorithm_params=%7B%22window%22%3A5%2C%22looks%22%3A4%7D"
        ),
        format!("/zarr/preview.png?url={zarr_url}&expression=db&max_size=32"),
    ] {
        let _ = get_ok_png(&engine, &u).await;
    }
}

/// Issue #729: single-pass Welford temporal `trend_slope`, `anomaly`, `zscore`, `mean`, `std`,
/// range `sel=time=start..end`, colormapped tiles, `POST /zarr/statistics`, and `ZarrCaps` 400.
#[tokio::test]
async fn issue_729_zarr_temporal_welford_trend_anomaly_and_caps() {
    let tmp = TempDir::new("729");
    let cube_dir = tmp.join("cube36.zarr");
    write_v3_temporal_cube(
        &cube_dir,
        &V3TemporalCubeSpec {
            w: 16,
            h: 16,
            n_steps: 36,
            chunk_t: 12,
            chunk_y: 16,
            chunk_x: 16,
            day_step: 30.0,
            consolidated: false,
            write_chunks: true,
        },
        |m, _r, c| {
            let t_yr = (m as f64) / 12.0;
            if c < 4 {
                if matches!(m % 12, 0 | 1 | 11) {
                    f64::NAN
                } else {
                    10.0 + 0.25 * t_yr
                }
            } else if c < 8 {
                10.0 + 0.25 * t_yr + (2.0 * std::f64::consts::PI * (m as f64) / 12.0).sin()
            } else {
                10.0 + 0.25 * t_yr
            }
        },
    );
    let cap_dir = tmp.join("cap300.zarr");
    write_v3_temporal_cube(
        &cap_dir,
        &V3TemporalCubeSpec {
            w: 16,
            h: 16,
            n_steps: 300,
            chunk_t: 1,
            chunk_y: 16,
            chunk_x: 16,
            day_step: 30.0,
            consolidated: false,
            write_chunks: false,
        },
        |_, _, _| 0.0,
    );
    let (url, cap_url) = (
        cube_dir.to_string_lossy().to_string(),
        cap_dir.to_string_lossy().to_string(),
    );

    let engine = test_engine();
    let sel_range = "sel=time=2020-01-01..2022-12-01";

    let _ = get_ok_png(&engine, &format!("/zarr/tiles/WorldCRS84Quad/3/8/3.png?url={url}&variable=tas&{sel_range}&temporal_op=trend_slope&trend_unit=year&rescale=-0.5,0.5&colormap_name=rdbu_r")).await;

    let slopes = get_ok_npy_f32(&engine, &format!("/zarr/bbox/0,0,16,16/16x16.npy?url={url}&variable=tas&{sel_range}&temporal_op=trend_slope&return_mask=false")).await;
    assert_eq!(slopes.len(), 256);
    assert!((slopes[8 * 16 + 12] - 0.25).abs() < 1e-5);
    assert!((slopes[8 * 16 + 2] - 0.25).abs() < 1e-5);

    let poly = json!({"type": "Feature", "properties": {}, "geometry": {"type": "Polygon", "coordinates": [[[8.0, 2.0], [15.0, 2.0], [15.0, 14.0], [8.0, 14.0], [8.0, 2.0]]]}});
    let stat_json = post_ok_json(
        &engine,
        &format!("/zarr/statistics?url={url}&variable=tas&{sel_range}&temporal_op=trend_slope"),
        &poly,
    )
    .await;
    assert!(
        (stat_json["properties"]["statistics"]["b1"]["mean"]
            .as_f64()
            .unwrap()
            - 0.25)
            .abs()
            < 1e-5
    );

    let exp_z = 17.5 / ((0..36).map(|m| ((m as f64) - 17.5).powi(2)).sum::<f64>() / 36.0).sqrt();
    for (qs, expected, tol) in [
        ("temporal_op=zscore", exp_z, 1e-10),
        ("temporal_op=anomaly", 0.25 * 35.0 / 24.0, 1e-10),
        (
            "temporal_op=trend_slope&trend_unit=day",
            0.25 / 360.0,
            1e-12,
        ),
    ] {
        let v = get_ok_point(
            &engine,
            &format!("/zarr/point/12.5,8.5?url={url}&variable=tas&{sel_range}&{qs}"),
        )
        .await;
        assert!((v - expected).abs() < tol, "{qs}: {v} vs {expected}");
    }

    assert_eq!(
        get(
            &engine,
            &format!("/zarr/point/12.5,8.5?url={url}&variable=tas&{sel_range}")
        )
        .await
        .status,
        StatusCode::BAD_REQUEST
    );
    let (st_cap, cap_body) = get_json(
        &engine,
        &format!(
            "/zarr/bbox/0,0,16,16/16x16.npy?url={cap_url}&variable=tas&temporal_op=trend_slope"
        ),
    )
    .await;
    assert_eq!(st_cap, StatusCode::PAYLOAD_TOO_LARGE);
    assert!(
        cap_body.to_string().contains("exceeds configured cap"),
        "{cap_body}"
    );
}

#[tokio::test]
async fn zarr_nd_and_string_coords_http_end_to_end() {
    let engine = test_engine();
    let tmp = TempDir::new("zarr_nd");
    let (store_dir, nc_dir) = (tmp.join("cube5d.zarr"), tmp.join("noncanon4d.zarr"));

    let ys: Vec<f64> = (0..32).map(|r| 48.9375 - (r as f64) * 0.125).collect();
    let xs: Vec<f64> = (0..32).map(|c| -124.9375 + (c as f64) * 0.125).collect();
    let mut b5 = ZarrFixtureBuilder::v2()
        .consolidated(true)
        .group_attrs(json!({"Conventions": "CF-1.8"}))
        .array_meta(
            "member",
            &[2],
            &[2],
            "|S8",
            &["member"],
            Value::Null,
            json!({}),
        )
        .chunk(
            "member",
            &[0],
            [b"ctrl\0\0\0\0".as_slice(), b"pert1\0\0\0"].concat(),
        )
        .array_meta(
            "time",
            &[2],
            &[2],
            "<i8",
            &["time"],
            Value::Null,
            json!({"units": "days since 2024-01-01", "calendar": "standard"}),
        )
        .chunk(
            "time",
            &[0],
            [0i64, 31]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .coord_f64("level", &[500.0, 850.0], json!({}))
        .coord_f64("y", &ys, json!({"standard_name": "latitude", "axis": "Y"}))
        .coord_f64("x", &xs, json!({"standard_name": "longitude", "axis": "X"}))
        .array_meta(
            "tas",
            &[2, 2, 2, 32, 32],
            &[1, 2, 2, 16, 16],
            "<f4",
            &["member", "time", "level", "y", "x"],
            json!("NaN"),
            json!({"grid_mapping": "spatial_ref"}),
        )
        .array_meta(
            "spatial_ref",
            &[],
            &[],
            "<i8",
            &[],
            json!(0),
            json!({"grid_mapping_name": "latitude_longitude"}),
        );
    for m in 0..2usize {
        for cy in 0..2usize {
            for cx in 0..2usize {
                let mut cbuf = Vec::with_capacity(2 * 2 * 16 * 16 * 4);
                for t in 0..2usize {
                    for l in 0..2usize {
                        for ly in 0..16usize {
                            for lx in 0..16usize {
                                let val = (m * 1000 + t * 100 + l * 10) as f32
                                    + ((cy * 16 + ly) as f32) * 0.1
                                    + ((cx * 16 + lx) as f32) * 0.01;
                                cbuf.extend_from_slice(&val.to_le_bytes());
                            }
                        }
                    }
                }
                b5 = b5.chunk("tas", &[m, 0, 0, cy, cx], cbuf);
            }
        }
    }
    b5.write_to_dir(&store_dir);
    let url = store_dir.to_string_lossy().to_string();

    let info = get_ok_json(&engine, &format!("/zarr/info?url={url}&show_times=true")).await;
    assert_eq!(
        (
            &info["width"],
            &info["height"],
            info["non_spatial_dimensions"].as_array().unwrap().len()
        ),
        (&json!(32), &json!(32), 3)
    );
    assert_eq!(
        info["times"],
        json!(["2024-01-01T00:00:00", "2024-02-01T00:00:00"])
    );

    let mcoord = get_ok_json(
        &engine,
        &format!("/zarr/dataset/coordinates/member?url={url}"),
    )
    .await;
    assert_eq!(
        (&mcoord["dtype"], &mcoord["data"]),
        (&json!("|S8"), &json!(["ctrl", "pert1"]))
    );

    let (st, err) = get_json(&engine, &format!("/zarr/point/-123.5,47.5?url={url}")).await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    let msg = err["detail"].as_str().unwrap();
    assert!(
        msg.contains("member") && msg.contains("time") && msg.contains("level"),
        "{msg}"
    );

    let (st, err_p) = get_json(
        &engine,
        &format!("/zarr/point/-123.5,47.5?url={url}&sel=time=2024-01-01"),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    let msg_p = err_p["detail"].as_str().unwrap();
    assert!(
        msg_p.contains("member") && msg_p.contains("level") && !msg_p.contains("time ["),
        "{msg_p}"
    );

    for bad_q in [
        "point/-123.5,47.5?url={url}&sel=member=nearest::ctrl&sel=time=2024-01-01&sel=level=500",
        "point/-123.5,47.5?url={url}&sel=bogus=1",
        "tiles/WebMercatorQuad/7/20/45.png?url={url}&sel=member=ctrl&sel=time=2024-01-01&sel=level=500&sel=level=850",
    ] {
        let (st, body) =
            get_json(&engine, &format!("/zarr/{}", bad_q.replace("{url}", &url))).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{bad_q}");
        if bad_q.contains("level=850") {
            assert!(body["detail"].as_str().unwrap().contains("level"));
        }
    }

    let va = get_ok_point(
        &engine,
        &format!(
            "/zarr/point/{},{}?url={url}&sel=member=ctrl&sel=time=2024-01-01&sel=level=500",
            xs[4], ys[3]
        ),
    )
    .await;
    assert!((va - 0.34).abs() < 1e-4, "got {va}");
    let vb = get_ok_point(&engine, &format!("/zarr/point/{},{}?url={url}&sel=member=pert1&sel=time=nearest::2024-01-28&sel=level=850", xs[4], ys[3])).await;
    assert!((vb - 1110.34).abs() < 1e-3, "got {vb}");

    let r_t1 = get(&engine, &format!("/zarr/tiles/WebMercatorQuad/7/20/45.png?url={url}&sel=member=ctrl&sel=time=2024-01-01&sel=level=500&rescale=0,1200")).await;
    let r_t2 = get(&engine, &format!("/zarr/tiles/WebMercatorQuad/7/20/45.png?url={url}&sel=member=pert1&sel=time=2024-02-01&sel=level=850&rescale=0,1200")).await;
    assert_eq!(
        (r_t1.status, r_t2.status, &r_t1.body[..4]),
        (StatusCode::OK, StatusCode::OK, b"\x89PNG".as_slice())
    );
    assert_ne!(r_t1.etag(), r_t2.etag());
    assert_ne!(r_t1.body, r_t2.body);

    let stats_json = get_ok_json(
        &engine,
        &format!("/zarr/statistics?url={url}&sel=member=pert1&sel=time=2024-02-01&sel=level=850"),
    )
    .await;
    assert!((stats_json["b1"]["min"].as_f64().unwrap() - 1110.0).abs() < 1e-3);

    // Non-canonical 4-D [time, y, x, level].
    let mut ncb = Vec::new();
    for t in 0..2u32 {
        for r in 0..8u32 {
            for c in 0..8u32 {
                for l in 0..2u32 {
                    ncb.extend_from_slice(
                        &((t * 1000 + l * 100 + r * 10 + c) as f32).to_le_bytes(),
                    );
                }
            }
        }
    }
    ZarrFixtureBuilder::v2()
        .consolidated(true)
        .group_attrs(json!({"Conventions": "CF-1.8"}))
        .array_meta("time", &[2], &[2], "<i8", &["time"], Value::Null, json!({}))
        .chunk(
            "time",
            &[0],
            [0i64, 1]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .coord_f64("level", &[100.0, 200.0], json!({}))
        .coord_f64("y", &ys[..8], json!({}))
        .coord_f64("x", &xs[..8], json!({}))
        .array_meta(
            "var",
            &[2, 8, 8, 2],
            &[2, 8, 8, 2],
            "<f4",
            &["time", "y", "x", "level"],
            json!("NaN"),
            json!({"grid_mapping": "spatial_ref"}),
        )
        .chunk("var", &[0, 0, 0, 0], ncb)
        .array_meta(
            "spatial_ref",
            &[],
            &[],
            "<i8",
            &[],
            json!(0),
            json!({"grid_mapping_name": "latitude_longitude"}),
        )
        .write_to_dir(&nc_dir);
    let nc_url = nc_dir.to_string_lossy().to_string();
    let v_nc = get_ok_point(
        &engine,
        &format!(
            "/zarr/point/{},{}?url={nc_url}&sel=time=1&sel=level=200",
            xs[5], ys[2]
        ),
    )
    .await;
    assert!((v_nc - 1125.0).abs() < 1e-4, "expected 1125.0, got {v_nc}");
}

#[tokio::test]
async fn issue_805_zarr_gpu_cpu_parity_across_routes_expr_dem_jpeg_and_stats() {
    let tmp = TempDir::new("805_parity");

    let (w, h) = (1024usize, 1024usize);
    let step = 20.0 / (w as f64);
    let xs: Vec<f64> = (0..w).map(|c| -10.0 + (c as f64 + 0.5) * step).collect();
    let ys: Vec<f64> = (0..h).map(|r| 10.0 - (r as f64 + 0.5) * step).collect();
    let dem_dir = tmp.join("dem_1024.zarr");
    write_v3_raster_store(
        &dem_dir,
        V3RasterStoreSpec {
            var: "elev",
            dtype_str: "float32",
            fill_json: json!("NaN"),
            w,
            h,
            cw: 256,
            ch: 256,
            xs: &xs,
            ys: &ys,
            var_attrs: json!({}),
        },
        |cy, cx, ch, cw| {
            (0..ch)
                .flat_map(|lr| {
                    (0..cw).flat_map(move |lc| {
                        let (r, c) = (cy * ch + lr, cx * cw + lc);
                        (500.0
                            + 200.0 * ((c as f32) * 0.025).sin()
                            + 150.0 * ((r as f32) * 0.03).cos())
                        .to_le_bytes()
                    })
                })
                .collect()
        },
    );
    let dem_url = dem_dir.to_string_lossy().to_string();

    let ew = 300usize;
    let exs: Vec<f64> = (0..ew)
        .map(|c| -3.0 + (c as f64 + 0.5) * (6.0 / ew as f64))
        .collect();
    let eys: Vec<f64> = (0..ew)
        .map(|r| 3.0 - (r as f64 + 0.5) * (6.0 / ew as f64))
        .collect();
    let edge_dir = tmp.join("edge_300.zarr");
    write_v3_raster_store(
        &edge_dir,
        V3RasterStoreSpec {
            var: "val",
            dtype_str: "float32",
            fill_json: json!("NaN"),
            w: ew,
            h: ew,
            cw: 128,
            ch: 128,
            xs: &exs,
            ys: &eys,
            var_attrs: json!({}),
        },
        |cy, cx, ch, cw| {
            (0..ch)
                .flat_map(|lr| {
                    (0..cw).flat_map(move |lc| {
                        let (r, c) = (cy * ch + lr, cx * cw + lc);
                        (if r < ew && c < ew {
                            (r * 300 + c) as f32
                        } else {
                            f32::NAN
                        })
                        .to_le_bytes()
                    })
                })
                .collect()
        },
    );
    let edge_url = edge_dir.to_string_lossy().to_string();

    let (ww, wh) = (128usize, 64usize);
    let wxs: Vec<f64> = (0..ww)
        .map(|c| (c as f64 + 0.5) * (360.0 / ww as f64))
        .collect();
    let wys: Vec<f64> = (0..wh)
        .map(|r| 64.0 - (r as f64 + 0.5) * (128.0 / wh as f64))
        .collect();
    let wrap_dir = tmp.join("wrap360_scaled.zarr");
    write_v3_raster_store(
        &wrap_dir,
        V3RasterStoreSpec {
            var: "sst",
            dtype_str: "int16",
            fill_json: json!(-9999),
            w: ww,
            h: wh,
            cw: 64,
            ch: 64,
            xs: &wxs,
            ys: &wys,
            var_attrs: json!({"scale_factor": 0.01, "add_offset": 273.15}),
        },
        |cy, cx, ch, cw| {
            (0..ch)
                .flat_map(|lr| {
                    (0..cw).flat_map(move |lc| {
                        ((((cy * ch + lr) * 10 + (cx * cw + lc)) % 500) as i16).to_le_bytes()
                    })
                })
                .collect()
        },
    );
    let wrap_url = wrap_dir.to_string_lossy().to_string();

    let f16_xs: Vec<f64> = (0..64).map(|c| (c as f64 + 0.5) * 0.1).collect();
    let f16_ys: Vec<f64> = (0..64).map(|r| 6.4 - (r as f64 + 0.5) * 0.1).collect();
    let f16_dir = tmp.join("f16_nd.zarr");
    write_v3_raster_store(
        &f16_dir,
        V3RasterStoreSpec {
            var: "f16v",
            dtype_str: "float16",
            fill_json: json!("NaN"),
            w: 64,
            h: 64,
            cw: 64,
            ch: 64,
            xs: &f16_xs,
            ys: &f16_ys,
            var_attrs: json!({}),
        },
        |_, _, ch, cw| {
            // IEEE 754 binary16: -10000.0 = 0xF0E2, 42.0 = 0x5140
            (0..ch)
                .flat_map(|r| {
                    (0..cw).flat_map(move |c| {
                        (if (r + c) % 2 == 0 {
                            0xF0E2u16
                        } else {
                            0x5140u16
                        })
                        .to_le_bytes()
                    })
                })
                .collect()
        },
    );
    let f16_url = f16_dir.to_string_lossy().to_string();

    let (cpu, gpu) = (cpu_only_engine(), gpu_always_engine());
    let has_gpu = gpu.gpu.is_some();

    // A. /zarr/tiles, Expression+ColorFormula, Preview PNG parity.
    for uri in [
        format!(
            "/zarr/tiles/WorldCRS84Quad/3/7/3.png?url={dem_url}&rescale=150,850&colormap_name=viridis&resampling=lanczos"
        ),
        format!(
            "/zarr/tiles/WebMercatorQuad/5/15/15.png?url={dem_url}&rescale=150,850&colormap_name=viridis&resampling=bilinear"
        ),
        format!(
            "/zarr/tiles/WorldCRS84Quad/3/7/3.png?url={dem_url}&tilesize=512&rescale=150,850&colormap_name=viridis"
        ),
        format!(
            "/zarr/bbox/-8,-8,8,8/512x512.png?url={dem_url}&expression=(b1-500)/350&rescale=-1,1&colormap_name=viridis&color_formula=Gamma+RGB+2.0"
        ),
        format!("/zarr/preview/512x512.png?url={dem_url}&rescale=150,850&colormap_name=plasma"),
    ] {
        assert_png_parity(&cpu, &gpu, &uri, false, 4).await;
    }

    // B. /zarr/bbox 1024x1024 GPU JPEG parity + Expression NPY parity.
    let jpeg_path = format!(
        "/zarr/bbox/-9,-9,9,9/1024x1024.jpg?url={dem_url}&rescale=150,850&colormap_name=viridis"
    );
    let (jcr, jgr) = (get(&cpu, &jpeg_path).await, get(&gpu, &jpeg_path).await);
    assert_eq!(
        (jcr.status, jgr.status, &jcr.body[..2], &jgr.body[..2]),
        (
            StatusCode::OK,
            StatusCode::OK,
            [0xFF, 0xD8].as_slice(),
            [0xFF, 0xD8].as_slice()
        )
    );
    let cpx = zune_jpeg::JpegDecoder::new(ZCursor::new(jcr.body.as_ref()))
        .decode()
        .unwrap();
    let gpx = zune_jpeg::JpegDecoder::new(ZCursor::new(jgr.body.as_ref()))
        .decode()
        .unwrap();
    let mean_err: f64 = cpx
        .iter()
        .zip(&gpx)
        .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs())
        .sum::<f64>()
        / (cpx.len() as f64);
    assert!(
        mean_err < 3.0,
        "GPU vs CPU JPEG mean err too high: {mean_err}"
    );

    let expr_npy = format!(
        "/zarr/bbox/-8,-8,8,8/256x256.npy?url={dem_url}&expression=(b1-500)*2&resampling=bilinear&return_mask=false"
    );
    let max_expr_err = get_ok_npy_f32(&cpu, &expr_npy)
        .await
        .iter()
        .zip(get_ok_npy_f32(&gpu, &expr_npy).await)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_expr_err < 1e-3, "expr .npy parity err {max_expr_err}");

    // C. DEM algorithms CPU vs GPU parity.
    for dem_qs in [
        "algorithm=hillshade",
        "algorithm=slope",
        "algorithm=aspect",
        "algorithm=curvature",
        "algorithm=tri",
        "algorithm=roughness",
        "algorithm=shaded_relief&minz=150&maxz=850",
        "algorithm=terrarium",
    ] {
        assert_png_parity(
            &cpu,
            &gpu,
            &format!("/zarr/bbox/-8,-8,8,8/256x256.png?url={dem_url}&{dem_qs}"),
            true,
            4,
        )
        .await;
    }

    // D. POST /zarr/feature?shape_mask=true parity.
    let feat_poly = json!({"type": "Polygon", "coordinates": [[[-6.0, -6.0], [6.0, -6.0], [6.0, 6.0], [-6.0, 6.0], [-6.0, -6.0]]]});
    let feat_uri = format!(
        "/zarr/feature/256x256.png?url={dem_url}&shape_mask=true&rescale=150,850&colormap_name=viridis"
    );
    let (fc, fg) = (
        post_json_raw(&cpu, &feat_uri, &feat_poly).await,
        post_json_raw(&gpu, &feat_uri, &feat_poly).await,
    );
    assert_eq!((fc.status, fg.status), (StatusCode::OK, StatusCode::OK));
    let ((fw, fh, fcr), (_, _, fgr)) = (decode_png_rgba(&fc.body), decode_png_rgba(&fg.body));
    assert_rgba_parity(&fcr, &fgr, fw, fh, false, 4, &feat_uri);

    // E. GET & POST /zarr/statistics parity.
    let (gcv, ggv) = (
        get_ok_json(&cpu, &format!("/zarr/statistics?url={dem_url}")).await,
        get_ok_json(&gpu, &format!("/zarr/statistics?url={dem_url}")).await,
    );
    assert_eq!(
        (
            &ggv["b1"]["valid_pixels"],
            &ggv["b1"]["count"],
            &ggv["b1"]["histogram"][0]
        ),
        (
            &gcv["b1"]["valid_pixels"],
            &gcv["b1"]["count"],
            &gcv["b1"]["histogram"][0]
        )
    );
    for (field, tol) in [
        ("min", 1e-2),
        ("max", 1e-2),
        ("mean", 1e-1),
        ("std", 1e-1),
        ("median", 1.5),
    ] {
        assert!(
            (ggv["b1"][field].as_f64().unwrap() - gcv["b1"][field].as_f64().unwrap()).abs() < tol,
            "{field}"
        );
    }
    for aw in ["false", "true"] {
        let post_uri = format!("/zarr/statistics?url={dem_url}&area_weighted={aw}");
        let (pj_c, pj_g) = (
            post_ok_json(&cpu, &post_uri, &feat_poly).await,
            post_ok_json(&gpu, &post_uri, &feat_poly).await,
        );
        let (sb_c, sb_g) = (
            &pj_c["properties"]["statistics"]["b1"],
            &pj_g["properties"]["statistics"]["b1"],
        );
        assert_eq!(sb_g["valid_pixels"], sb_c["valid_pixels"], "aw={aw}");
        for (field, tol) in [("mean", 1e-1), ("std", 1e-1), ("median", 1.5)] {
            assert!(
                (sb_g[field].as_f64().unwrap() - sb_c[field].as_f64().unwrap()).abs() < tol,
                "aw={aw} {field}"
            );
        }
        let (area_g, area_c) = (
            sb_g["area"].as_f64().unwrap(),
            sb_c["area"].as_f64().unwrap(),
        );
        assert!(
            (area_g - area_c).abs() <= area_c.abs() * 1e-4 + 1e-2,
            "aw={aw}: {area_g} vs {area_c}"
        );
    }

    // F. Edge-chunk clamped 300x300 parity.
    let edge_uri = format!(
        "/zarr/bbox/-3,-3,3,3/300x300.npy?url={edge_url}&resampling=nearest&return_mask=false"
    );
    let (edge_c, edge_g) = (
        get_ok_npy_f32(&cpu, &edge_uri).await,
        get_ok_npy_f32(&gpu, &edge_uri).await,
    );
    assert_eq!(edge_c, edge_g);
    assert!((edge_g[299 * 300 + 299] - (299.0 * 300.0 + 299.0)).abs() < 1e-2);

    // G. 0..360 longitude wrapping + scale_factor/add_offset parity.
    let wrap_unscaled_uri = format!(
        "/zarr/bbox/-10,-20,10,20/64x64.npy?url={wrap_url}&unscale=true&resampling=nearest&return_mask=false"
    );
    let (rc_u, rg_u) = (
        get(&cpu, &wrap_unscaled_uri).await,
        get(&gpu, &wrap_unscaled_uri).await,
    );
    assert_eq!((rc_u.status, rg_u.status), (StatusCode::OK, StatusCode::OK));
    assert_eq!(rc_u.body, rg_u.body, "0..360 unscale=true");
    let hdr_end = rg_u.body.iter().position(|&b| b == b'\n').unwrap() + 1;
    assert!(
        std::str::from_utf8(&rg_u.body[10..hdr_end])
            .unwrap()
            .contains("'<f8'")
    );
    let wg_u: Vec<f64> = rg_u.body[hdr_end..]
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert!(wg_u.iter().all(|v| v.is_finite()) && wg_u[0] >= 273.0);

    let wrap_raw_uri = format!(
        "/zarr/bbox/-10,-20,10,20/64x64.npy?url={wrap_url}&unscale=false&resampling=nearest&return_mask=false"
    );
    let (wc, wg) = (
        get_ok_npy_f32(&cpu, &wrap_raw_uri).await,
        get_ok_npy_f32(&gpu, &wrap_raw_uri).await,
    );
    assert_eq!(wc, wg, "0..360 unscale=false");
    assert!(wg.iter().all(|v| v.is_finite()) && wg[0] >= 0.0);

    // H. Float16 quantized nodata (`?nodata=-9999` masks out Float16 `-10000.0`).
    let f16_uri = format!("/zarr/statistics?url={f16_url}&nodata=-9999");
    let (fj_c, fj_g) = (
        get_ok_json(&cpu, &f16_uri).await,
        get_ok_json(&gpu, &f16_uri).await,
    );
    assert_eq!(
        (&fj_c["b1"]["valid_pixels"], &fj_g["b1"]["valid_pixels"]),
        (&json!(2048), &json!(2048))
    );
    assert!((fj_g["b1"]["min"].as_f64().unwrap() - 42.0).abs() < 1e-3);

    // I. Telemetry check on /stats & /metrics when GPU is active.
    if has_gpu {
        let dispatches = gpu.stats.gpu_dispatches.load(Ordering::Relaxed);
        assert!(dispatches >= 15, "got {dispatches}");
        assert!(
            get_ok_json(&gpu, "/stats").await["gpu"]["dispatches"]
                .as_u64()
                .unwrap_or(0)
                >= dispatches
        );
        let mr = get(&gpu, "/metrics").await;
        assert_eq!(mr.status, StatusCode::OK);
        assert!(String::from_utf8_lossy(&mr.body).contains("cogzilla_gpu_dispatches_total"));
    }
}

#[tokio::test]
async fn issue_805_zarr_vram_invalidation_on_mutation_and_admin_clear_cache() {
    let tmp = TempDir::new("805_mut");
    let mut_dir = tmp.join("mut.zarr");
    let n = 256usize;
    let xs: Vec<f64> = (0..n)
        .map(|c| (c as f64 + 0.5) * (10.0 / n as f64))
        .collect();
    let ys: Vec<f64> = (0..n)
        .map(|r| 10.0 - (r as f64 + 0.5) * (10.0 / n as f64))
        .collect();
    write_v3_raster_store(
        &mut_dir,
        V3RasterStoreSpec {
            var: "v",
            dtype_str: "float32",
            fill_json: json!("NaN"),
            w: n,
            h: n,
            cw: n,
            ch: n,
            xs: &xs,
            ys: &ys,
            var_attrs: json!({"rev": "v1"}),
        },
        |_, _, ch, cw| f32_le(&vec![10.0f32; ch * cw]),
    );
    let url = mut_dir.to_string_lossy().to_string();
    let gpu = gpu_always_engine();
    let uri =
        format!("/zarr/bbox/0,0,10,10/256x256.npy?url={url}&resampling=nearest&return_mask=false");

    assert!((get_ok_npy_f32(&gpu, &uri).await[0] - 10.0).abs() < 1e-5);

    std::fs::write(mut_dir.join("v/c/0/0"), f32_le(&vec![99.0f32; n * n])).unwrap();
    ZarrFixtureBuilder::v3()
        .group_attrs(
            json!({"Conventions": "CF-1.8", "revision_tag": "mutated_v2_longer_validator"}),
        )
        .write_to_dir(&mut_dir);
    assert!((get_ok_npy_f32(&gpu, &uri).await[0] - 99.0).abs() < 1e-5);

    std::fs::write(mut_dir.join("v/c/0/0"), f32_le(&vec![123.0f32; n * n])).unwrap();
    assert_eq!(
        send(&gpu, "POST", "/admin/clear-cache", &[], None)
            .await
            .status,
        StatusCode::OK
    );
    assert!((get_ok_npy_f32(&gpu, &uri).await[0] - 123.0).abs() < 1e-5);
}

#[tokio::test]
async fn issue_805_zarr_wide_f64_exact_precision_preserved() {
    let tmp = TempDir::new("805_f64");
    let n = 16usize;
    let xs: Vec<f64> = (0..n).map(|c| c as f64 + 0.5).collect();
    let ys: Vec<f64> = (0..n).map(|r| 16.0 - (r as f64 + 0.5)).collect();

    let i64_dir = tmp.join("i64.zarr");
    write_v3_raster_store(
        &i64_dir,
        V3RasterStoreSpec {
            var: "id",
            dtype_str: "int64",
            fill_json: json!(-1),
            w: n,
            h: n,
            cw: n,
            ch: n,
            xs: &xs,
            ys: &ys,
            var_attrs: json!({}),
        },
        |_, _, ch, cw| {
            (0..ch * cw)
                .flat_map(|i| (100_000_000i64 + i as i64).to_le_bytes())
                .collect()
        },
    );
    let f64_dir = tmp.join("f64.zarr");
    let exact_val: f64 = 123_456.789_012_345_6;
    write_v3_raster_store(
        &f64_dir,
        V3RasterStoreSpec {
            var: "precise",
            dtype_str: "float64",
            fill_json: json!("NaN"),
            w: n,
            h: n,
            cw: n,
            ch: n,
            xs: &xs,
            ys: &ys,
            var_attrs: json!({}),
        },
        |_, _, ch, cw| f64_le(&vec![exact_val; ch * cw]),
    );
    let (i64_url, f64_url) = (
        i64_dir.to_string_lossy().to_string(),
        f64_dir.to_string_lossy().to_string(),
    );

    let gpu = gpu_always_engine();
    let dispatches_before = gpu.stats.gpu_dispatches.load(Ordering::Relaxed);

    let js_i = get_ok_json(&gpu, &format!("/zarr/statistics?url={i64_url}")).await;
    assert_eq!(
        (
            js_i["b1"]["min"].as_f64().unwrap(),
            js_i["b1"]["max"].as_f64().unwrap()
        ),
        (100_000_000.0, 100_000_255.0)
    );
    let js_f = get_ok_json(&gpu, &format!("/zarr/statistics?url={f64_url}")).await;
    assert!((js_f["b1"]["min"].as_f64().unwrap() - exact_val).abs() < 1e-12);

    let poly = json!({"type": "Feature", "properties": {}, "geometry": {"type": "Polygon", "coordinates": [[[0.0, 0.0], [16.0, 0.0], [16.0, 16.0], [0.0, 16.0], [0.0, 0.0]]]}});
    let p_js = post_ok_json(&gpu, &format!("/zarr/statistics?url={i64_url}"), &poly).await;
    assert_eq!(
        (
            p_js["properties"]["statistics"]["b1"]["min"]
                .as_f64()
                .unwrap(),
            p_js["properties"]["statistics"]["b1"]["max"]
                .as_f64()
                .unwrap()
        ),
        (100_000_000.0, 100_000_255.0)
    );

    let r_i = get(
        &gpu,
        &format!(
            "/zarr/bbox/0,0,16,16/16x16.npy?url={i64_url}&resampling=nearest&return_mask=false"
        ),
    )
    .await;
    assert_eq!(r_i.status, StatusCode::OK);
    let hlen_i = u16::from_le_bytes([r_i.body[8], r_i.body[9]]) as usize;
    assert!(
        std::str::from_utf8(&r_i.body[10..10 + hlen_i])
            .unwrap()
            .contains("<i8")
    );
    let i_vals: Vec<i64> = r_i.body[10 + hlen_i..]
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(
        (i_vals[0], i_vals[1], i_vals[255]),
        (100_000_000, 100_000_001, 100_000_255)
    );

    let r_f = get(
        &gpu,
        &format!(
            "/zarr/bbox/0,0,16,16/16x16.npy?url={f64_url}&resampling=nearest&return_mask=false"
        ),
    )
    .await;
    assert_eq!(r_f.status, StatusCode::OK);
    let hlen_f = u16::from_le_bytes([r_f.body[8], r_f.body[9]]) as usize;
    assert!(
        std::str::from_utf8(&r_f.body[10..10 + hlen_f])
            .unwrap()
            .contains("<f8")
    );
    let f0 = f64::from_le_bytes(r_f.body[10 + hlen_f..10 + hlen_f + 8].try_into().unwrap());
    assert_eq!(f0.to_bits(), exact_val.to_bits());
    assert_eq!(
        dispatches_before,
        gpu.stats.gpu_dispatches.load(Ordering::Relaxed),
        "wide f64 paths must stay on exact CPU"
    );
}

#[tokio::test]
async fn zarr_scientific_codecs_http_v2_v3_sharded_and_errors() {
    let engine = test_engine();
    let tmp = TempDir::new("zarr_782");
    let (v3_dir, v2_dir, bad_dir) = (
        tmp.join("v3_sharded_fso_pco"),
        tmp.join("v2_delta_br_q"),
        tmp.join("bad_fso_scale0"),
    );
    let ys: [f64; 4] = [30.3, 30.2, 30.1, 30.0];
    let xs: [f64; 4] = [-100.0, -99.9, -99.8, -99.7];

    // 1. V3 sharded store with numcodecs.fixedscaleoffset + numcodecs.pcodec + zstd.
    let shard_bytes: &[u8] = &[
        40, 181, 47, 253, 32, 25, 201, 0, 0, 112, 99, 111, 33, 3, 0, 2, 1, 4, 1, 8, 3, 0, 0, 0, 16,
        0, 0, 0, 60, 128, 12, 185, 15, 0, 40, 181, 47, 253, 32, 25, 201, 0, 0, 112, 99, 111, 33, 3,
        0, 2, 1, 4, 1, 8, 3, 0, 0, 0, 16, 0, 64, 6, 60, 128, 12, 185, 15, 0, 40, 181, 47, 253, 32,
        25, 201, 0, 0, 112, 99, 111, 33, 3, 0, 2, 1, 4, 1, 8, 3, 0, 0, 0, 16, 0, 144, 1, 60, 128,
        12, 185, 15, 0, 40, 181, 47, 253, 32, 25, 201, 0, 0, 112, 99, 111, 33, 3, 0, 2, 1, 4, 1, 8,
        3, 0, 0, 0, 16, 0, 208, 7, 60, 128, 12, 185, 15, 0, 0, 0, 0, 0, 0, 0, 0, 0, 34, 0, 0, 0, 0,
        0, 0, 0, 68, 0, 0, 0, 0, 0, 0, 0, 34, 0, 0, 0, 0, 0, 0, 0, 34, 0, 0, 0, 0, 0, 0, 0, 34, 0,
        0, 0, 0, 0, 0, 0, 102, 0, 0, 0, 0, 0, 0, 0, 34, 0, 0, 0, 0, 0, 0, 0, 150, 122, 6, 220,
    ];
    ZarrFixtureBuilder::v3()
        .group_attrs(json!({"Conventions": "CF-1.8"}))
        .coord_f64("y", &ys, json!({}))
        .coord_f64("x", &xs, json!({}))
        .meta_file("temp/zarr.json", json!({
            "zarr_format": 3, "node_type": "array", "shape": [4, 4], "data_type": "float64",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4, 4]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": 0.0, "dimension_names": ["y", "x"],
            "codecs": [{
                "name": "sharding_indexed",
                "configuration": {
                    "chunk_shape": [2, 2],
                    "codecs": [
                        {"name": "numcodecs.fixedscaleoffset", "configuration": {"offset": 250.0, "scale": 100.0, "dtype": "float64", "astype": "int16"}},
                        {"name": "numcodecs.pcodec", "configuration": {"level": 4}},
                        {"name": "zstd", "configuration": {"level": 0, "checksum": false}}
                    ],
                    "index_codecs": [{"name": "bytes", "configuration": {"endian": "little"}}, {"name": "crc32c"}],
                    "index_location": "end"
                }
            }]
        }))
        .chunk("temp", &[0, 0], shard_bytes)
        .write_to_dir(&v3_dir);

    let v3_url = v3_dir.to_string_lossy().to_string();
    assert_eq!(
        get_ok_json(&engine, &format!("/zarr/info?url={v3_url}&variable=temp")).await["dtype"],
        "float64"
    );
    assert!(
        (get_ok_point(
            &engine,
            &format!("/zarr/point/{},{}?url={v3_url}&variable=temp", xs[2], ys[1])
        )
        .await
            - 251.5)
            .abs()
            < 1e-9
    );
    let stats = get_ok_json(
        &engine,
        &format!("/zarr/statistics?url={v3_url}&variable=temp"),
    )
    .await;
    assert!(
        (stats["b1"]["min"].as_f64().unwrap() - 250.0).abs() < 1e-9
            && (stats["b1"]["max"].as_f64().unwrap() - 253.75).abs() < 1e-9
    );
    let _ = get_ok_png(
        &engine,
        &format!(
            "/zarr/tiles/WebMercatorQuad/6/14/26.png?url={v3_url}&variable=temp&rescale=250,254"
        ),
    )
    .await;

    // 2. V2 store with bitround + quantize + astype (f64 <- f4) + zstd.
    let f32_wire: Vec<u8> = (0..16)
        .flat_map(|i| (10.0_f32 + i as f32 * 0.5).to_le_bytes())
        .collect();
    ZarrFixtureBuilder::v2()
        .consolidated(true)
        .group_attrs(json!({"Conventions": "CF-1.8"}))
        .coord_f64("y", &ys, json!({}))
        .coord_f64("x", &xs, json!({}))
        .meta_file("precip/.zarray", json!({
            "zarr_format": 2, "shape": [4, 4], "chunks": [4, 4], "dtype": "<f8", "fill_value": null,
            "filters": [
                {"id": "quantize", "digits": 2, "dtype": "<f8"},
                {"id": "astype", "encode_dtype": "<f4", "decode_dtype": "<f8"},
                {"id": "bitround", "keepbits": 12}
            ],
            "compressor": {"id": "zstd", "level": 3}
        }))
        .meta_file("precip/.zattrs", json!({"_ARRAY_DIMENSIONS": ["y", "x"]}))
        .chunk("precip", &[0, 0], cogzilla_codec::compress_zstd(&f32_wire, 3).unwrap())
        .write_to_dir(&v2_dir);
    let v2_stats = get_ok_json(
        &engine,
        &format!(
            "/zarr/statistics?url={}&variable=precip",
            v2_dir.to_string_lossy()
        ),
    )
    .await;
    assert!(
        (v2_stats["b1"]["min"].as_f64().unwrap() - 10.0).abs() < 1e-9
            && (v2_stats["b1"]["max"].as_f64().unwrap() - 17.5).abs() < 1e-9
    );

    // 3. Invalid fixedscaleoffset (scale == 0.0) returns 400 Bad Request.
    ZarrFixtureBuilder::v2()
        .consolidated(true)
        .coord_f64("y", &ys, json!({}))
        .coord_f64("x", &xs, json!({}))
        .meta_file("bad/.zarray", json!({
            "zarr_format": 2, "shape": [4, 4], "chunks": [4, 4], "dtype": "<f8", "fill_value": null,
            "filters": [{"id": "fixedscaleoffset", "scale": 0.0, "offset": 0.0, "dtype": "<f8", "astype": "<i2"}],
            "compressor": null
        }))
        .meta_file("bad/.zattrs", json!({"_ARRAY_DIMENSIONS": ["y", "x"]}))
        .chunk("bad", &[0, 0], vec![0u8; 32])
        .write_to_dir(&bad_dir);
    assert_eq!(
        get(
            &engine,
            &format!(
                "/zarr/statistics?url={}&variable=bad",
                bad_dir.to_string_lossy()
            )
        )
        .await
        .status,
        StatusCode::BAD_REQUEST
    );
}

/// Issue #797: chunk-amortized `GET /zarr/timeseries/{lon},{lat}` & `POST /zarr/timeseries`
/// (JSON + streaming NDJSON) match per-slice `GET /zarr/point` and `POST /zarr/statistics` to `< 1e-6`.
#[tokio::test]
async fn issue_797_zarr_timeseries_chunk_amortized_parity_and_ndjson() {
    let tmp = TempDir::new("797_ts");
    let cube_dir = tmp.join("cube360.zarr");
    write_v3_temporal_cube(
        &cube_dir,
        &V3TemporalCubeSpec {
            w: 16,
            h: 16,
            n_steps: 360,
            chunk_t: 120,
            chunk_y: 8,
            chunk_x: 8,
            day_step: 1.0,
            consolidated: true,
            write_chunks: true,
        },
        |t, gy, gx| {
            10.0 + 0.05 * (t as f64)
                + 0.3 * (gx as f64)
                + 0.2 * (gy as f64)
                + 2.0 * (2.0 * std::f64::consts::PI * (t as f64) / 360.0).sin()
        },
    );
    let srv = MockHttpRangeServer::start_dir(cube_dir.clone(), true).await;
    let base = &srv.base_url;
    let engine = test_engine();
    let local_url = cube_dir.to_string_lossy().to_string();

    // 1. GET /zarr/timeseries/2.5,12.5 (JSON) -> 360 timesteps across 3 time chunks -> 3 GETs.
    srv.stats.reset();
    let pt_ts = get_ok_json(
        &engine,
        &format!("/zarr/timeseries/2.5,12.5?url={base}/run_1&variable=tas"),
    )
    .await;
    assert_eq!(srv.stats.count_path_contains("/tas/c/"), 3);
    let series = pt_ts["series"].as_array().unwrap();
    assert_eq!(series.len(), 360);
    for (idx, iso) in [
        (0usize, "2020-01-01T00:00:00"),
        (125, "2020-05-06T00:00:00"),
        (359, "2020-12-30T00:00:00"),
    ] {
        let v_ref = get_ok_point(
            &engine,
            &format!("/zarr/point/2.5,12.5?url={local_url}&variable=tas&sel=time={iso}"),
        )
        .await;
        assert!((series[idx]["value"].as_f64().unwrap() - v_ref).abs() < 1e-6);
        assert_eq!(series[idx]["time"], iso);
    }

    // 2. GET /zarr/timeseries?f=ndjson -> 360 lines, 3 GETs.
    srv.stats.reset();
    let nd_r = get(
        &engine,
        &format!("/zarr/timeseries/2.5,12.5?url={base}/run_2&variable=tas&f=ndjson"),
    )
    .await;
    assert_eq!(nd_r.status, StatusCode::OK);
    assert!(nd_r.content_type().is_some_and(|s| s.contains("ndjson")));
    assert_eq!(srv.stats.count_path_contains("/tas/c/"), 3);
    let lines: Vec<Value> = std::str::from_utf8(&nd_r.body)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 360);
    assert!(
        (lines[0]["value"].as_f64().unwrap() - series[0]["value"].as_f64().unwrap()).abs() < 1e-12
    );
    assert!(
        (lines[359]["value"].as_f64().unwrap() - series[359]["value"].as_f64().unwrap()).abs()
            < 1e-12
    );

    // 3. POST /zarr/timeseries Polygon -> 3 GETs, matches POST /zarr/statistics.
    let poly = json!({"type": "Feature", "properties": {"id": "basin-1"}, "geometry": {"type": "Polygon", "coordinates": [[[1.2, 9.2], [6.8, 9.2], [6.8, 14.8], [1.2, 14.8], [1.2, 9.2]]]}});
    srv.stats.reset();
    let ts_body = post_ok_json(
        &engine,
        &format!("/zarr/timeseries?url={base}/run_3&variable=tas"),
        &poly,
    )
    .await;
    assert_eq!(srv.stats.count_path_contains("/tas/c/"), 3);
    let zone_series = ts_body["properties"]["timeseries"].as_array().unwrap();
    assert_eq!(zone_series.len(), 360);
    for (idx, iso) in [
        (0usize, "2020-01-01T00:00:00"),
        (180, "2020-07-01T00:00:00"),
        (359, "2020-12-30T00:00:00"),
    ] {
        let ref_j = post_ok_json(
            &engine,
            &format!("/zarr/statistics?url={local_url}&variable=tas&sel=time={iso}"),
            &poly,
        )
        .await;
        let (ref_b1, ts_b1) = (
            &ref_j["properties"]["statistics"]["b1"],
            &zone_series[idx]["statistics"]["b1"],
        );
        for field in ["min", "max", "mean", "std", "sum", "count", "area"] {
            let (a, b) = (
                ts_b1[field].as_f64().unwrap(),
                ref_b1[field].as_f64().unwrap(),
            );
            let tol = match field {
                "area" => 1.0,
                "sum" => 1e-6 * b.abs().max(1.0),
                _ => 1e-6,
            };
            assert!((a - b).abs() < tol, "idx={idx} {field}: {a} vs {b}");
        }
    }

    // 4. POST /zarr/timeseries with Accept: application/x-ndjson and range -> 1 chunk GET.
    srv.stats.reset();
    let nd_post = send(
        &engine,
        "POST",
        &format!("/zarr/timeseries?url={base}/run_4&variable=tas&sel=time=2020-01-01..2020-04-30"),
        &[
            ("content-type", "application/json"),
            ("accept", "application/x-ndjson"),
        ],
        Some(Bytes::from(poly.to_string())),
    )
    .await;
    assert_eq!(nd_post.status, StatusCode::OK);
    assert!(nd_post.content_type().is_some_and(|s| s.contains("ndjson")));
    assert_eq!(
        std::str::from_utf8(&nd_post.body).unwrap().lines().count(),
        120
    );
    assert_eq!(srv.stats.count_path_contains("/tas/c/"), 1);

    // 5. POST /zarr/timeseries MultiPoint with resampling=bilinear matches POST /zarr/points.
    let pts_body = json!({"type": "MultiPoint", "coordinates": [[2.25, 12.75], [12.3, 3.4]]});
    let ts_pts = post_ok_json(&engine, &format!("/zarr/timeseries?url={local_url}&variable=tas&sel=time=2020-01-01..2020-01-05&resampling=bilinear"), &pts_body).await;
    let ref_pts = post_ok_json(&engine, &format!("/zarr/points?url={local_url}&variable=tas&sel=time=2020-01-03T00:00:00&resampling=bilinear"), &pts_body).await;
    for i in 0..2 {
        assert!(
            (ts_pts["series"][2]["values"][i].as_f64().unwrap()
                - ref_pts["values"][i][0].as_f64().unwrap())
            .abs()
                < 1e-10
        );
    }
}

/// Issue #797: harmonic regression, bounded `theil_sen`, and explicit `?threshold=` reducers.
#[tokio::test]
async fn issue_797_zarr_harmonics_theil_sen_and_thresholds() {
    let tmp = TempDir::new("797_ops");
    let cube_dir = tmp.join("ops.zarr");
    write_v3_temporal_cube(
        &cube_dir,
        &V3TemporalCubeSpec {
            w: 8,
            h: 8,
            n_steps: 36,
            chunk_t: 12,
            chunk_y: 8,
            chunk_x: 8,
            day_step: 30.0,
            consolidated: false,
            write_chunks: true,
        },
        |m, _r, c| {
            let t_yr = (m as f64) / 12.0;
            let wt = 2.0 * std::f64::consts::PI * t_yr;
            if c < 2 {
                if matches!(m % 12, 1..=3) {
                    f64::NAN
                } else {
                    15.0 + 4.5 * (wt - 1.1).cos()
                }
            } else if c < 4 {
                15.0 + 4.0 * (wt + 2.0).cos()
            } else if c < 6 {
                let base = 10.0 + 0.5 * t_yr;
                if matches!(m, 2 | 7 | 13 | 19 | 25 | 31 | 34) {
                    base + 500.0
                } else {
                    base
                }
            } else {
                20.0 + (m % 5) as f64 * 5.0
            }
        },
    );
    let url = cube_dir.to_string_lossy().to_string();
    let engine = test_engine();
    let sel = "sel=time=2020-01-01..2022-12-01";

    for (pt, qs, want, tol) in [
        ("1.5,4.5", "temporal_op=harmonic_amp", 4.5, 1e-6),
        ("1.5,4.5", "temporal_op=harmonic_phase", 1.1, 1e-6),
        ("3.5,4.5", "temporal_op=harmonic_phase", -2.0, 1e-6),
        ("1.5,4.5", "temporal_op=deseasonalized_anomaly", 0.0, 1e-6),
        ("5.5,4.5", "temporal_op=theil_sen", 0.5, 1e-6),
        (
            "7.5,4.5",
            "temporal_op=count_above&threshold=30",
            14.0,
            1e-12,
        ),
        (
            "7.5,4.5",
            "temporal_op=count_below&threshold=30",
            15.0,
            1e-12,
        ),
        (
            "7.5,4.5",
            "temporal_op=degree_days&threshold=30",
            3150.0,
            1e-12,
        ),
    ] {
        let v = get_ok_point(
            &engine,
            &format!("/zarr/point/{pt}?url={url}&variable=tas&{sel}&{qs}"),
        )
        .await;
        assert!((v - want).abs() < tol, "{pt} {qs}: {v} vs {want}");
    }
    assert!(
        (get_ok_point(
            &engine,
            &format!("/zarr/point/5.5,4.5?url={url}&variable=tas&{sel}&temporal_op=trend_slope")
        )
        .await
            - 0.5)
            .abs()
            > 1.0
    );

    let cap_dir = tmp.join("ts_cap.zarr");
    write_v3_temporal_cube(
        &cap_dir,
        &V3TemporalCubeSpec {
            w: 16,
            h: 16,
            n_steps: 260,
            chunk_t: 1,
            chunk_y: 16,
            chunk_x: 16,
            day_step: 30.0,
            consolidated: false,
            write_chunks: false,
        },
        |_, _, _| 0.0,
    );
    for bad in [
        format!(
            "/zarr/point/1.5,4.5?url={url}&variable=tas&decode_times=false&temporal_op=harmonic_amp"
        ),
        format!(
            "/zarr/point/12.5,8.5?url={}&variable=tas&temporal_op=theil_sen",
            cap_dir.to_string_lossy()
        ),
        format!("/zarr/point/7.5,4.5?url={url}&variable=tas&{sel}&temporal_op=count_above"),
        format!("/zarr/point/7.5,4.5?url={url}&variable=tas&{sel}&temporal_op=count_below"),
        format!("/zarr/point/7.5,4.5?url={url}&variable=tas&{sel}&temporal_op=degree_days"),
    ] {
        assert_eq!(
            get(&engine, &bad).await.status,
            StatusCode::BAD_REQUEST,
            "{bad}"
        );
    }
}

#[tokio::test]
async fn zarr_rectilinear_1d_and_non_monotonic_refusal_end_to_end() {
    let tmp = TempDir::new("rectilinear");
    let engine = test_engine();

    // 1. Non-monotonic 1D axis fails with 400 naming dimension & index.
    let bad_dir = tmp.join("non_monotonic.zarr");
    ZarrFixtureBuilder::v3()
        .coord_f64("lat", &[40.0, 39.0, 38.0, 37.0], json!({}))
        .coord_f64("lon", &[10.0, 11.0, 10.5, 13.0], json!({}))
        .array_meta(
            "tas",
            &[4, 4],
            &[4, 4],
            "float32",
            &["lat", "lon"],
            json!("NaN"),
            json!({}),
        )
        .chunk("tas", &[0, 0], f32_le(&[1.0; 16]))
        .write_to_dir(&bad_dir);
    let (st_bad, err_bad) = get_json(
        &engine,
        &format!("/zarr/info?url={}", bad_dir.to_string_lossy()),
    )
    .await;
    assert_eq!(st_bad, StatusCode::BAD_REQUEST);
    let detail = err_bad["detail"].as_str().unwrap();
    assert!(
        detail.contains("\"lon\"") && detail.contains("index 2"),
        "{detail}"
    );

    // 2. Monotonic non-uniform 1D rectilinear store across routes.
    let rect_dir = tmp.join("gaussian_1d.zarr");
    let (h, w) = (32usize, 32usize);
    let lats: Vec<f64> = (0..h)
        .map(|i| {
            let t = i as f64 / (h - 1) as f64;
            52.0 - 32.0 * (0.4 * t + 0.6 * t * t)
        })
        .collect();
    let lons: Vec<f64> = (0..w)
        .map(|i| {
            let t = i as f64 / (w - 1) as f64;
            -125.0 + 30.0 * (0.5 * t + 0.5 * t * t)
        })
        .collect();
    let vals: Vec<f32> = lats
        .iter()
        .flat_map(|&lat| lons.iter().map(move |&lon| (lon + 2.0 * lat) as f32))
        .collect();
    ZarrFixtureBuilder::v3()
        .group_attrs(json!({"Conventions": "CF-1.8"}))
        .coord_f64("lat", &lats, json!({"units": "degrees_north"}))
        .coord_f64("lon", &lons, json!({"units": "degrees_east"}))
        .array_meta(
            "tas",
            &[h as u64, w as u64],
            &[h as u64, w as u64],
            "float32",
            &["lat", "lon"],
            json!("NaN"),
            json!({"_ARRAY_DIMENSIONS": ["lat", "lon"]}),
        )
        .chunk("tas", &[0, 0], f32_le(&vals))
        .write_to_dir(&rect_dir);
    let url = rect_dir.to_string_lossy().to_string();

    let val_j = get_ok_json(&engine, &format!("/zarr/validate?url={url}")).await;
    assert_eq!(
        (&val_j["valid"], &val_j["regular_grid"], &val_j["grid_type"]),
        (&json!(true), &json!(false), &json!("rectilinear"))
    );
    assert_eq!(
        get_ok_json(&engine, &format!("/zarr/info?url={url}")).await["width"],
        w
    );
    assert_eq!(
        get_ok_json(&engine, &format!("/zarr/bounds?url={url}")).await["bounds"]
            .as_array()
            .unwrap()
            .len(),
        4
    );

    let (qlon, qlat) = (lons[11], lats[9]);
    assert!(
        (get_ok_point(&engine, &format!("/zarr/point/{qlon},{qlat}?url={url}")).await
            - (qlon + 2.0 * qlat))
            .abs()
            < 1e-3
    );

    let (qlon2, qlat2) = (
        0.3 * lons[15] + 0.7 * lons[16],
        0.4 * lats[18] + 0.6 * lats[19],
    );
    let pts_res = post_ok_json(
        &engine,
        &format!("/zarr/points?url={url}&resampling=bilinear"),
        &json!({"coordinates": [[qlon2, qlat2]]}),
    )
    .await;
    assert!((pts_res["values"][0][0].as_f64().unwrap() - (qlon2 + 2.0 * qlat2)).abs() < 1e-2);

    let prof_res = post_ok_json(
        &engine,
        &format!("/zarr/profile?url={url}&samples=5"),
        &json!({"type": "LineString", "coordinates": [[-120.0, 32.0], [-102.0, 44.0]]}),
    )
    .await;
    assert_eq!(prof_res["values"].as_array().unwrap().len(), 5);

    for u in [
        format!("/zarr/tiles/WebMercatorQuad/4/3/6.png?url={url}&rescale=-60,20"),
        format!("/zarr/bbox/-120,25,-100,45/32x32.png?url={url}&rescale=-60,20"),
        format!("/zarr/preview/32x32.png?url={url}&rescale=-60,20"),
    ] {
        let _ = get_ok_png(&engine, &u).await;
    }
    assert_eq!(
        get_ok_json(
            &engine,
            &format!("/zarr/contours?url={url}&bbox=-120,25,-100,45&increment=5")
        )
        .await["type"],
        "FeatureCollection"
    );

    let poly = json!({"type": "Feature", "properties": {}, "geometry": {"type": "Polygon", "coordinates": [[[-118.0, 30.0], [-105.0, 30.0], [-105.0, 42.0], [-118.0, 42.0], [-118.0, 30.0]]]}});
    let stats_aw = post_ok_json(
        &engine,
        &format!("/zarr/statistics?url={url}&area_weighted=true"),
        &poly,
    )
    .await;
    assert!(
        stats_aw["properties"]["statistics"]["b1"]["count"]
            .as_f64()
            .unwrap()
            > 1.0
    );
    assert!(
        stats_aw["properties"]["statistics"]["b1"]["area"]
            .as_f64()
            .unwrap()
            > 1e10
    );
}

#[tokio::test]
async fn zarr_curvilinear_2d_swath_antimeridian_nan_and_all_routes() {
    let tmp = TempDir::new("curv2d");
    let swath_dir = tmp.join("rotated_swath.zarr");
    let (w, h) = (28usize, 24usize);
    let (st_a, ct_a) = 28.0f64.to_radians().sin_cos();
    let (mut lon2d, mut lat2d, mut sst) = (
        Vec::with_capacity(w * h),
        Vec::with_capacity(w * h),
        Vec::with_capacity(w * h),
    );
    for r in 0..h {
        for c in 0..w {
            if r == 0 && c == 0 {
                lon2d.push(f64::NAN);
                lat2d.push(f64::NAN);
                sst.push(f32::NAN);
                continue;
            }
            let (u, v) = (c as f64, r as f64);
            let (lx, ly) = (
                u * 0.14 + 0.01 * (v * 0.2).sin(),
                v * 0.11 + 0.01 * (u * 0.15).cos(),
            );
            let (lon, lat) = (-121.0 + lx * ct_a - ly * st_a, 35.0 + lx * st_a + ly * ct_a);
            lon2d.push(lon);
            lat2d.push(lat);
            sst.push((lon + 2.0 * lat) as f32);
        }
    }
    let sh = [h as u64, w as u64];
    ZarrFixtureBuilder::v3()
        .group_attrs(json!({"Conventions": "CF-1.8"}))
        .array_meta(
            "nav_lon",
            &sh,
            &sh,
            "float64",
            &["y", "x"],
            json!("NaN"),
            json!({"units": "degrees_east"}),
        )
        .chunk("nav_lon", &[0, 0], f64_le(&lon2d))
        .array_meta(
            "nav_lat",
            &sh,
            &sh,
            "float64",
            &["y", "x"],
            json!("NaN"),
            json!({"units": "degrees_north"}),
        )
        .chunk("nav_lat", &[0, 0], f64_le(&lat2d))
        .array_meta(
            "sst",
            &sh,
            &sh,
            "float32",
            &["y", "x"],
            json!("NaN"),
            json!({"coordinates": "nav_lat nav_lon"}),
        )
        .chunk("sst", &[0, 0], f32_le(&sst))
        .write_to_dir(&swath_dir);

    let url = swath_dir.to_string_lossy().to_string();
    let engine = test_engine();

    let val_j = get_ok_json(&engine, &format!("/zarr/validate?url={url}")).await;
    assert_eq!(
        (&val_j["valid"], &val_j["regular_grid"], &val_j["grid_type"]),
        (&json!(true), &json!(false), &json!("curvilinear"))
    );
    assert_eq!(
        get_ok_json(&engine, &format!("/zarr/dataset/keys?url={url}")).await,
        json!(["sst"])
    );
    let c2d = get_ok_json(
        &engine,
        &format!("/zarr/dataset/coordinates/nav_lon?url={url}"),
    )
    .await;
    assert_eq!(
        (
            c2d["data"].as_array().unwrap().len(),
            c2d["data"][0].as_array().unwrap().len()
        ),
        (h, w)
    );
    assert_eq!(
        get_ok_json(&engine, &format!("/zarr/info?url={url}")).await["variable"],
        "sst"
    );
    let bounds = get_ok_json(&engine, &format!("/zarr/bounds?url={url}")).await;

    let (qlon, qlat) = (lon2d[10 * w + 12], lat2d[10 * w + 12]);
    assert!(
        (get_ok_point(&engine, &format!("/zarr/point/{qlon},{qlat}?url={url}")).await
            - (qlon + 2.0 * qlat))
            .abs()
            < 1e-3
    );

    let (mid_lon, mid_lat) = (
        0.5 * (lon2d[14 * w + 14] + lon2d[14 * w + 15]),
        0.5 * (lat2d[14 * w + 14] + lat2d[14 * w + 15]),
    );
    let pts = post_ok_json(
        &engine,
        &format!("/zarr/points?url={url}&resampling=bilinear"),
        &json!({"coordinates": [[mid_lon, mid_lat]]}),
    )
    .await;
    assert!((pts["values"][0][0].as_f64().unwrap() - (mid_lon + 2.0 * mid_lat)).abs() < 1e-2);

    let prof = post_ok_json(&engine, &format!("/zarr/profile?url={url}&samples=6"), &json!({"type": "LineString", "coordinates": [[lon2d[4 * w + 4], lat2d[4 * w + 4]], [lon2d[18 * w + 22], lat2d[18 * w + 22]]]})).await;
    assert_eq!(prof["values"].as_array().unwrap().len(), 6);

    let tile_z = 7u32;
    let tx = (((qlon + 180.0) / 360.0) * (1u32 << tile_z) as f64).floor() as u32;
    let lat_r = qlat.to_radians();
    let ty = (((1.0 - (lat_r.tan() + 1.0 / lat_r.cos()).ln() / std::f64::consts::PI) / 2.0)
        * (1u32 << tile_z) as f64)
        .floor() as u32;
    let wb = bounds["bounds"].as_array().unwrap();
    let bstr = format!(
        "{},{},{},{}",
        wb[0].as_f64().unwrap(),
        wb[1].as_f64().unwrap(),
        wb[2].as_f64().unwrap(),
        wb[3].as_f64().unwrap()
    );
    for u in [
        format!("/zarr/tiles/WebMercatorQuad/{tile_z}/{tx}/{ty}.png?url={url}&rescale=-60,10"),
        format!("/zarr/bbox/{bstr}/32x32.png?url={url}&rescale=-60,10"),
        format!("/zarr/preview/32x32.png?url={url}&rescale=-60,10"),
    ] {
        let _ = get_ok_png(&engine, &u).await;
    }
    let tif_r = get(&engine, &format!("/zarr/preview/32x32.tif?url={url}")).await;
    assert_eq!(tif_r.status, StatusCode::OK);
    assert!(tif_r.body.starts_with(b"II*\0") || tif_r.body.starts_with(b"MM\0*"));
    assert_eq!(
        get_ok_json(
            &engine,
            &format!("/zarr/contours?url={url}&bbox={bstr}&increment=4")
        )
        .await["type"],
        "FeatureCollection"
    );

    let poly = json!({"type": "Feature", "properties": {}, "geometry": {"type": "Polygon", "coordinates": [[
        [lon2d[5 * w + 5], lat2d[5 * w + 5]], [lon2d[5 * w + 18], lat2d[5 * w + 18]],
        [lon2d[16 * w + 18], lat2d[16 * w + 18]], [lon2d[16 * w + 5], lat2d[16 * w + 5]],
        [lon2d[5 * w + 5], lat2d[5 * w + 5]]
    ]]}});
    let st_aw = post_ok_json(
        &engine,
        &format!("/zarr/statistics?url={url}&area_weighted=true"),
        &poly,
    )
    .await;
    assert!(
        st_aw["properties"]["statistics"]["b1"]["area"]
            .as_f64()
            .unwrap()
            > 1e8
    );

    // 2. Antimeridian-crossing (+/-180 deg) 2D curvilinear swath store.
    let anti_dir = tmp.join("antimeridian_swath.zarr");
    let (aw, ah) = (16usize, 12usize);
    let (mut alon, mut alat, mut aval) = (
        Vec::with_capacity(aw * ah),
        Vec::with_capacity(aw * ah),
        Vec::with_capacity(aw * ah),
    );
    for r in 0..ah {
        for c in 0..aw {
            let raw_lon = 178.0 + (c as f64) * 0.35 + 0.05 * (r as f64);
            alon.push(((raw_lon + 180.0).rem_euclid(360.0)) - 180.0);
            alat.push(-10.0 + (r as f64) * 0.3 + 0.04 * (c as f64));
            aval.push((100.0 + c as f64 * 10.0 + r as f64) as f32);
        }
    }
    let ash = [ah as u64, aw as u64];
    ZarrFixtureBuilder::v3()
        .group_attrs(json!({"Conventions": "CF-1.8"}))
        .array_meta(
            "lon",
            &ash,
            &ash,
            "float64",
            &["y", "x"],
            json!("NaN"),
            json!({"axis": "X"}),
        )
        .chunk("lon", &[0, 0], f64_le(&alon))
        .array_meta(
            "lat",
            &ash,
            &ash,
            "float64",
            &["y", "x"],
            json!("NaN"),
            json!({"axis": "Y"}),
        )
        .chunk("lat", &[0, 0], f64_le(&alat))
        .array_meta(
            "band",
            &ash,
            &ash,
            "float32",
            &["y", "x"],
            json!("NaN"),
            json!({"coordinates": "lat lon"}),
        )
        .chunk("band", &[0, 0], f32_le(&aval))
        .write_to_dir(&anti_dir);
    let aurl = anti_dir.to_string_lossy().to_string();
    for (idx, expect) in [(2 * aw + 2, 122.0), (8 * aw + 12, 228.0)] {
        assert!(
            (get_ok_point(
                &engine,
                &format!("/zarr/point/{},{}?url={aurl}", alon[idx], alat[idx])
            )
            .await
                - expect)
                .abs()
                < 1e-3
        );
    }
}

#[tokio::test]
async fn complex_sar_zarr_c8_and_v8_rejected() {
    let tmp = TempDir::new("zarr_c8");
    let ys: Vec<f64> = (0..16).map(|r| 3.15 - (r as f64) * 0.1).collect();
    let xs: Vec<f64> = (0..16).map(|c| 0.05 + (c as f64) * 0.1).collect();
    let c8_chunk: Vec<u8> = (0..16)
        .flat_map(|_| {
            (0..16).flat_map(|c| {
                let im = if c < 8 { 0.01f32 } else { -0.01f32 };
                [(-1.0f32).to_le_bytes(), im.to_le_bytes()].concat()
            })
        })
        .collect();

    let write_sar = |dir: &Path, dtype: &str, chunk: Vec<u8>| {
        ZarrFixtureBuilder::v2()
            .consolidated(true)
            .group_attrs(json!({"Conventions": "CF-1.8"}))
            .coord_f64("y", &ys, json!({}))
            .coord_f64("x", &xs, json!({}))
            .array_meta(
                "slc",
                &[16, 16],
                &[16, 16],
                dtype,
                &["y", "x"],
                Value::Null,
                json!({"grid_mapping": "spatial_ref"}),
            )
            .chunk("slc", &[0, 0], chunk)
            .array_meta(
                "spatial_ref",
                &[],
                &[],
                "<i8",
                &[],
                json!(0),
                json!({"grid_mapping_name": "latitude_longitude"}),
            )
            .write_to_dir(dir);
    };
    let (c8_dir, v8_dir) = (tmp.join("slc_c8.zarr"), tmp.join("void_v8.zarr"));
    write_sar(&c8_dir, "<c8", c8_chunk);
    write_sar(&v8_dir, "|V8", vec![0u8; 16 * 16 * 8]);

    let engine = test_engine();
    let (c8_url, v8_url) = (
        c8_dir.to_string_lossy().to_string(),
        v8_dir.to_string_lossy().to_string(),
    );

    let amp = get_ok_npy_f32(
        &engine,
        &format!("/zarr/preview.npy?url={c8_url}&complex_mode=amplitude"),
    )
    .await;
    assert!((amp[0] - (1.0f32).hypot(0.01)).abs() < 1e-4);

    let ph = get_ok_npy_f32(&engine, &format!("/zarr/bbox/0.65,1.5,0.95,1.8/3x2.npy?coord_crs=EPSG:4326&dst_crs=EPSG:4326&url={c8_url}&complex_mode=phase&resampling=bilinear")).await;
    assert!(
        ph[1].abs() > 3.1,
        "branch-cut bilinear midpoint must stay near ±π, got {}",
        ph[1]
    );
    assert!(
        get_ok_point(
            &engine,
            &format!(
                "/zarr/point/{},{}?url={c8_url}&complex_mode=phase",
                xs[3], ys[3]
            )
        )
        .await
            > 3.1
    );

    let rv8 = get(&engine, &format!("/zarr/preview.npy?url={v8_url}")).await;
    assert_eq!(rv8.status, StatusCode::BAD_REQUEST);
    assert!(std::str::from_utf8(&rv8.body).unwrap().contains("V8"));
}

#[tokio::test]
async fn kerchunk_missing_target_returns_error_not_cached_fill_1277() {
    fn b64(data: &[u8]) -> String {
        const TAB: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
        for ch in data.chunks(3) {
            let n = ((ch[0] as usize) << 16)
                | ((*ch.get(1).unwrap_or(&0) as usize) << 8)
                | (*ch.get(2).unwrap_or(&0) as usize);
            out.push(TAB[(n >> 18) & 63] as char);
            out.push(TAB[(n >> 12) & 63] as char);
            out.push(if ch.len() > 1 {
                TAB[(n >> 6) & 63] as char
            } else {
                '='
            });
            out.push(if ch.len() > 2 {
                TAB[n & 63] as char
            } else {
                '='
            });
        }
        out
    }

    fn assert_not_publicly_cached(headers: &hyper::HeaderMap, ctx: &str) {
        if let Some(cc) = headers.get(hyper::header::CACHE_CONTROL) {
            let s = cc.to_str().unwrap_or("");
            assert!(
                !s.to_ascii_lowercase().contains("public"),
                "{ctx}: error response must NOT have public cache-control, got {s:?}"
            );
        }
    }

    // 32x32 grid over lon [-31..31], lat [31..-31] with 2x2 chunks of 16x16:
    //   temp/0.0 (lat 31..1,   lon -31..-1): inline valid chunk (value = 42.0)
    //   temp/0.1 (lat 31..1,   lon   1..31): ByteRange pointing to missing HTTP target (404)
    //   temp/1.0 (lat -1..-31, lon -31..-1): WholeObject pointing to missing HTTP target (404)
    //   temp/1.1 (lat -1..-31, lon   1..31): genuinely absent from manifest -> fill value (NaN)
    let lat: Vec<f64> = (0..32).map(|r| 31.0 - (r as f64) * 2.0).collect();
    let lon: Vec<f64> = (0..32).map(|c| -31.0 + (c as f64) * 2.0).collect();
    let inline_c00 = f32_le(&vec![42.0f32; 16 * 16]);

    let srv = MockHttpRangeServer::start().await;
    let manifest = json!({
        "version": 1,
        "refs": {
            ".zgroup": r#"{"zarr_format":2}"#,
            "lat/.zarray": r#"{"zarr_format":2,"shape":[32],"chunks":[32],"dtype":"<f8","fill_value":null,"order":"C","compressor":null}"#,
            "lat/.zattrs": r#"{"_ARRAY_DIMENSIONS":["lat"],"units":"degrees_north"}"#,
            "lat/0": format!("base64:{}", b64(&f64_le(&lat))),
            "lon/.zarray": r#"{"zarr_format":2,"shape":[32],"chunks":[32],"dtype":"<f8","fill_value":null,"order":"C","compressor":null}"#,
            "lon/.zattrs": r#"{"_ARRAY_DIMENSIONS":["lon"],"units":"degrees_east"}"#,
            "lon/0": format!("base64:{}", b64(&f64_le(&lon))),
            "temp/.zarray": r#"{"zarr_format":2,"shape":[32,32],"chunks":[16,16],"dtype":"<f4","fill_value":"NaN","order":"C","dimension_separator":".","compressor":null}"#,
            "temp/.zattrs": r#"{"_ARRAY_DIMENSIONS":["lat","lon"],"units":"K"}"#,
            "temp/0.0": format!("base64:{}", b64(&inline_c00)),
            "temp/0.1": [format!("{}/netcdf/missing_granule.nc", srv.base_url), 0, 1024],
            "temp/1.0": [format!("{}/netcdf/missing_whole.bin", srv.base_url)]
        }
    });
    let manifest_url = srv
        .put(
            "/refs.json",
            serde_json::to_vec(&manifest).unwrap(),
            "kc-1277",
        )
        .await;
    let engine = test_engine();

    // 1) /zarr/point over temp/0.1 (missing ByteRange target) -> 502, names key + target + 404, not public-cached.
    let r_pt_range = get(
        &engine,
        &format!("/zarr/point/10.0,10.0?url={manifest_url}&variable=temp"),
    )
    .await;
    assert_eq!(
        r_pt_range.status,
        StatusCode::BAD_GATEWAY,
        "body={}, req_log={:?}",
        String::from_utf8_lossy(&r_pt_range.body),
        srv.stats.request_log.lock().unwrap()
    );
    assert_not_publicly_cached(&r_pt_range.headers, "point ByteRange 404");
    let body = String::from_utf8_lossy(&r_pt_range.body);
    assert!(
        body.contains("temp/0.1"),
        "expected chunk key in body: {body}"
    );
    assert!(
        body.contains("missing_granule.nc"),
        "expected target URL in body: {body}"
    );
    assert!(
        body.contains("404"),
        "expected upstream 404 in body: {body}"
    );

    // 2) /zarr/point over temp/1.0 (missing WholeObject target) -> 502, names key + target + 404, not public-cached.
    let r_pt_whole = get(
        &engine,
        &format!("/zarr/point/-10.0,-10.0?url={manifest_url}&variable=temp"),
    )
    .await;
    assert_eq!(r_pt_whole.status, StatusCode::BAD_GATEWAY);
    assert_not_publicly_cached(&r_pt_whole.headers, "point WholeObject 404");
    let body = String::from_utf8_lossy(&r_pt_whole.body);
    assert!(
        body.contains("temp/1.0"),
        "expected chunk key in body: {body}"
    );
    assert!(
        body.contains("missing_whole.bin"),
        "expected target URL in body: {body}"
    );
    assert!(
        body.contains("404"),
        "expected upstream 404 in body: {body}"
    );

    // 3) /zarr/statistics -> 502, names chunk key + target + 404, not public-cached.
    let r_stats = get(
        &engine,
        &format!("/zarr/statistics?url={manifest_url}&variable=temp"),
    )
    .await;
    assert_eq!(r_stats.status, StatusCode::BAD_GATEWAY);
    assert_not_publicly_cached(&r_stats.headers, "statistics 404");
    let body = String::from_utf8_lossy(&r_stats.body);
    assert!(
        body.contains("temp/0.1") || body.contains("temp/1.0"),
        "expected chunk key in statistics error: {body}"
    );
    assert!(
        body.contains("missing_granule.nc") || body.contains("missing_whole.bin"),
        "expected target URL in statistics error: {body}"
    );
    assert!(
        body.contains("404"),
        "expected upstream 404 in statistics error: {body}"
    );

    // 4) /zarr/tiles/WebMercatorQuad/0/0/0.png -> 502, names chunk key + target + 404, not public-cached.
    let r_tile = get(
        &engine,
        &format!(
            "/zarr/tiles/WebMercatorQuad/0/0/0.png?url={manifest_url}&variable=temp&rescale=0,100"
        ),
    )
    .await;
    assert_eq!(r_tile.status, StatusCode::BAD_GATEWAY);
    assert_not_publicly_cached(&r_tile.headers, "tile 404");
    let body = String::from_utf8_lossy(&r_tile.body);
    assert!(
        body.contains("temp/0.1") || body.contains("temp/1.0"),
        "expected chunk key in tile error: {body}"
    );
    assert!(
        body.contains("missing_granule.nc") || body.contains("missing_whole.bin"),
        "expected target URL in tile error: {body}"
    );
    assert!(
        body.contains("404"),
        "expected upstream 404 in tile error: {body}"
    );

    // 5) /zarr/point over temp/1.1 (genuinely absent from manifest) -> 200 OK with fill value (null for NaN).
    let r_absent = get(
        &engine,
        &format!("/zarr/point/10.0,-10.0?url={manifest_url}&variable=temp"),
    )
    .await;
    assert_eq!(
        r_absent.status,
        StatusCode::OK,
        "absent chunk key must return 200 fill, got: {}",
        String::from_utf8_lossy(&r_absent.body)
    );
    let absent_json: Value = serde_json::from_slice(&r_absent.body).unwrap();
    assert_eq!(absent_json["values"][0], Value::Null);

    // 6) /zarr/point over temp/0.0 (present inline chunk) -> 200 OK with 42.0.
    assert!(
        (get_ok_point(
            &engine,
            &format!("/zarr/point/-10.0,10.0?url={manifest_url}&variable=temp")
        )
        .await
            - 42.0)
            .abs()
            < 1e-3
    );

    // 7) Local filesystem Kerchunk manifest with missing local target file (ENOENT) -> 502, not public-cached.
    let tmp = TempDir::new("kerchunk_missing_local_1277");
    let local_manifest = json!({
        "version": 1,
        "refs": {
            ".zgroup": r#"{"zarr_format":2}"#,
            "lat/.zarray": r#"{"zarr_format":2,"shape":[32],"chunks":[32],"dtype":"<f8","fill_value":null,"order":"C","compressor":null}"#,
            "lat/.zattrs": r#"{"_ARRAY_DIMENSIONS":["lat"],"units":"degrees_north"}"#,
            "lat/0": format!("base64:{}", b64(&f64_le(&lat))),
            "lon/.zarray": r#"{"zarr_format":2,"shape":[32],"chunks":[32],"dtype":"<f8","fill_value":null,"order":"C","compressor":null}"#,
            "lon/.zattrs": r#"{"_ARRAY_DIMENSIONS":["lon"],"units":"degrees_east"}"#,
            "lon/0": format!("base64:{}", b64(&f64_le(&lon))),
            "temp/.zarray": r#"{"zarr_format":2,"shape":[32,32],"chunks":[16,16],"dtype":"<f4","fill_value":"NaN","order":"C","dimension_separator":".","compressor":null}"#,
            "temp/.zattrs": r#"{"_ARRAY_DIMENSIONS":["lat","lon"],"units":"K"}"#,
            "temp/0.1": ["./nonexistent_local.nc", 0, 1024]
        }
    });
    let local_path = tmp.join("local_refs.json");
    std::fs::write(&local_path, serde_json::to_vec(&local_manifest).unwrap()).unwrap();
    let local_url = local_path.to_string_lossy().to_string();
    let r_local = get(
        &engine,
        &format!("/zarr/point/10.0,10.0?url={local_url}&variable=temp"),
    )
    .await;
    assert_eq!(r_local.status, StatusCode::BAD_GATEWAY);
    assert_not_publicly_cached(&r_local.headers, "local ENOENT");
    let local_body = String::from_utf8_lossy(&r_local.body);
    assert!(
        local_body.contains("temp/0.1"),
        "expected chunk key in local error: {local_body}"
    );
    assert!(
        local_body.contains("nonexistent_local.nc"),
        "expected target path in local error: {local_body}"
    );
    srv.abort();
}

#[tokio::test]
async fn zarr_cf_unsigned_and_missing_value_beside_fill_value_issue_1282() {
    let engine = test_engine();
    let tmp = TempDir::new("zarr_cf_unsigned_1282");
    let store_dir = tmp.join("cf_unsigned.zarr");
    // 2x2 grid covering lon [-20, 20], lat [20, -20] with pixel centers at (-10, 10), (10, 10), (-10, -10), (10, -10).
    let i16_bytes: Vec<u8> = [-1_i16, -2, -32768, 42]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    ZarrFixtureBuilder::v2()
        .coord_f64("lat", &[10.0, -10.0], json!({"units": "degrees_north"}))
        .coord_f64("lon", &[-10.0, 10.0], json!({"units": "degrees_east"}))
        .array_meta(
            "u16_raw",
            &[2, 2],
            &[2, 2],
            "<i2",
            &["lat", "lon"],
            Value::Null,
            json!({"_Unsigned": "true"}),
        )
        .chunk("u16_raw", &[0, 0], i16_bytes.clone())
        .array_meta(
            "u16_scaled",
            &[2, 2],
            &[2, 2],
            "<i2",
            &["lat", "lon"],
            Value::Null,
            json!({"_Unsigned": "true", "scale_factor": 0.01, "add_offset": 100.0}),
        )
        .chunk("u16_scaled", &[0, 0], i16_bytes.clone())
        .array_meta(
            "u16_fill",
            &[2, 2],
            &[2, 2],
            "<i2",
            &["lat", "lon"],
            Value::Null,
            json!({"_Unsigned": "true", "_FillValue": -1}),
        )
        .chunk("u16_fill", &[0, 0], i16_bytes)
        .array_meta(
            "both_mask",
            &[2, 2],
            &[2, 2],
            "<f4",
            &["lat", "lon"],
            json!(-9999.0),
            json!({"_FillValue": -9999.0, "missing_value": -999.0}),
        )
        .chunk("both_mask", &[0, 0], f32_le(&[-9999.0, -999.0, 10.0, 20.0]))
        .write_to_dir(&store_dir);

    let url = store_dir.to_string_lossy().to_string();

    // 1) /zarr/info reports uint16 dtype and reinterpreted nodata_value
    let info_raw = get_ok_json(&engine, &format!("/zarr/info?url={url}&variable=u16_raw")).await;
    assert_eq!(info_raw["dtype"], "uint16", "info_raw={info_raw}");

    let info_fill = get_ok_json(&engine, &format!("/zarr/info?url={url}&variable=u16_fill")).await;
    assert_eq!(info_fill["dtype"], "uint16");
    assert_eq!(info_fill["nodata_value"], 65535.0);

    // 2) /zarr/point reads stored -1, -2, -32768 as 65535, 65534, 32768
    assert_eq!(
        get_ok_point(
            &engine,
            &format!("/zarr/point/-10.0,10.0?url={url}&variable=u16_raw")
        )
        .await,
        65535.0
    );
    assert_eq!(
        get_ok_point(
            &engine,
            &format!("/zarr/point/10.0,10.0?url={url}&variable=u16_raw")
        )
        .await,
        65534.0
    );
    assert_eq!(
        get_ok_point(
            &engine,
            &format!("/zarr/point/-10.0,-10.0?url={url}&variable=u16_raw")
        )
        .await,
        32768.0
    );

    // 3) /zarr/point with unscale=true computes 65535 * 0.01 + 100 = 755.35 (not 99.99)
    let scaled_pt = get_ok_point(
        &engine,
        &format!("/zarr/point/-10.0,10.0?url={url}&variable=u16_scaled&unscale=true"),
    )
    .await;
    assert!((scaled_pt - 755.35).abs() < 1e-3, "got {scaled_pt}");

    // 4) _FillValue = -1 with _Unsigned = "true" masks stored -1 (65535)
    let fill_pt = get_ok_json(
        &engine,
        &format!("/zarr/point/-10.0,10.0?url={url}&variable=u16_fill"),
    )
    .await;
    assert_eq!(fill_pt["values"][0], Value::Null);
    assert_eq!(
        get_ok_point(
            &engine,
            &format!("/zarr/point/10.0,10.0?url={url}&variable=u16_fill")
        )
        .await,
        65534.0
    );

    // 5) BOTH _FillValue = -9999 and missing_value = -999 are masked in point, statistics, and tiles
    let pt_fill = get_ok_json(
        &engine,
        &format!("/zarr/point/-10.0,10.0?url={url}&variable=both_mask"),
    )
    .await;
    assert_eq!(
        pt_fill["values"][0],
        Value::Null,
        "_FillValue=-9999 must be masked"
    );
    let pt_miss = get_ok_json(
        &engine,
        &format!("/zarr/point/10.0,10.0?url={url}&variable=both_mask"),
    )
    .await;
    assert_eq!(
        pt_miss["values"][0],
        Value::Null,
        "missing_value=-999 must also be masked"
    );
    assert_eq!(
        get_ok_point(
            &engine,
            &format!("/zarr/point/-10.0,-10.0?url={url}&variable=both_mask")
        )
        .await,
        10.0
    );

    let stats = get_ok_json(
        &engine,
        &format!("/zarr/statistics?url={url}&variable=both_mask"),
    )
    .await;
    let b1 = &stats["b1"];
    assert_eq!(b1["min"].as_f64().unwrap(), 10.0, "stats={b1}");
    assert_eq!(b1["max"].as_f64().unwrap(), 20.0, "stats={b1}");
    assert_eq!(b1["valid_pixels"].as_u64().unwrap(), 2, "stats={b1}");

    let tile_vals = get_ok_npy_f32(
        &engine,
        &format!(
            "/zarr/tiles/WebMercatorQuad/0/0/0.npy?url={url}&variable=both_mask&resampling=nearest"
        ),
    )
    .await;
    let npix = 256 * 256;
    assert_eq!(tile_vals.len(), 2 * npix, "expected data + mask planes");
    let (data_plane, mask_plane) = tile_vals.split_at(npix);
    for (&v, &m) in data_plane.iter().zip(mask_plane.iter()) {
        if m <= 0.0 {
            assert!(
                v.is_nan() || v == 0.0,
                "masked pixel had unexpected value {v}"
            );
        } else {
            assert!(
                v == 10.0 || v == 20.0,
                "unmasked tile pixel must be 10.0 or 20.0 (not -999 or -9999), got {v}"
            );
        }
    }
    assert!(
        data_plane
            .iter()
            .zip(mask_plane.iter())
            .any(|(&v, &m)| m > 0.0 && v == 10.0)
            && data_plane
                .iter()
                .zip(mask_plane.iter())
                .any(|(&v, &m)| m > 0.0 && v == 20.0),
        "tile must still contain valid 10.0 and 20.0 pixels"
    );

    // 6) Nonsensical _Unsigned = "true" on float32 returns HTTP 400 naming _Unsigned
    let bad_dir = tmp.join("bad_unsigned.zarr");
    std::fs::create_dir_all(&bad_dir).unwrap();
    std::fs::write(
        bad_dir.join(".zarray"),
        br#"{"zarr_format":2,"shape":[2,2],"chunks":[2,2],"dtype":"<f4","fill_value":"NaN","order":"C","compressor":null}"#,
    )
    .unwrap();
    std::fs::write(bad_dir.join(".zattrs"), br#"{"_Unsigned":"true"}"#).unwrap();
    let bad_url = bad_dir.to_string_lossy().to_string();
    let bad_resp = get(&engine, &format!("/zarr/info?url={bad_url}")).await;
    assert_eq!(bad_resp.status, StatusCode::BAD_REQUEST);
    let bad_body = String::from_utf8_lossy(&bad_resp.body);
    assert!(
        bad_body.contains("_Unsigned"),
        "expected 400 naming _Unsigned, got: {bad_body}"
    );
}

type IcTwoCommitFixtures = (String, String, Vec<u8>, Vec<u8>, Vec<(String, Vec<u8>)>);

fn build_ic_two_commit_fixtures() -> IcTwoCommitFixtures {
    use cogzilla_zarr::fixture::{
        IcechunkArraySpec, IcechunkTestChunk, build_icechunk_manifest, build_icechunk_repo_v2,
        build_icechunk_snapshot,
    };
    use cogzilla_zarr::icechunk::encode_crockford;

    let dim = 16u64;
    let n_px = (dim * dim) as usize;
    let raw_v1: Vec<u8> = (0..n_px).flat_map(|_| 10.0f32.to_le_bytes()).collect();
    let raw_v2: Vec<u8> = (0..n_px).flat_map(|_| 200.0f32.to_le_bytes()).collect();
    let comp_v1 = cogzilla_codec::compress_zstd(&raw_v1, 3).unwrap();
    let comp_v2 = cogzilla_codec::compress_zstd(&raw_v2, 3).unwrap();

    let (west, south, east, north) = (-10.0_f64, -10.0_f64, 10.0_f64, 10.0_f64);
    let (dx, dy) = (
        (east - west) / (dim as f64),
        -(north - south) / (dim as f64),
    );
    let lat_raw: Vec<u8> = (0..dim)
        .flat_map(|r| (north + (r as f64 + 0.5) * dy).to_le_bytes())
        .collect();
    let lon_raw: Vec<u8> = (0..dim)
        .flat_map(|c| (west + (c as f64 + 0.5) * dx).to_le_bytes())
        .collect();

    let coord_json = |name: &str, units: &str| {
        serde_json::to_vec(&json!({
            "zarr_format": 3, "node_type": "array", "shape": [dim], "data_type": "float64", "fill_value": "NaN",
            "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [dim] } },
            "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
            "dimension_names": [name], "attributes": { "units": units }
        }))
        .unwrap()
    };
    let lat_json = coord_json("lat", "degrees_north");
    let lon_json = coord_json("lon", "degrees_east");
    let elev_json = serde_json::to_vec(&json!({
        "zarr_format": 3, "node_type": "array", "shape": [dim, dim], "data_type": "float32",
        "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [dim, dim] } },
        "codecs": [
            { "name": "bytes", "configuration": { "endian": "little" } },
            { "name": "zstd", "configuration": { "level": 3 } }
        ],
        "dimension_names": ["lat", "lon"], "fill_value": "NaN"
    }))
    .unwrap();

    let (snap1, snap2) = ([0x11u8; 12], [0x22u8; 12]);
    let (man1, man2) = ([0x31u8; 12], [0x32u8; 12]);
    let (chk1, chk2) = ([0x41u8; 12], [0x42u8; 12]);
    let (lat_id, lon_id, val_id) = ([0xA1u8; 8], [0xA2u8; 8], [0xA3u8; 8]);
    let (snap1_id, snap2_id) = (encode_crockford(&snap1), encode_crockford(&snap2));

    let mk_manifest = |mid: [u8; 12], cid: [u8; 12], clen: u64| {
        let lat_ch = [IcechunkTestChunk::Inline(vec![0], lat_raw.clone())];
        let lon_ch = [IcechunkTestChunk::Inline(vec![0], lon_raw.clone())];
        let val_ch = [IcechunkTestChunk::Native(vec![0, 0], cid, 0, clen)];
        build_icechunk_manifest(
            mid,
            &[(lat_id, &lat_ch), (lon_id, &lon_ch), (val_id, &val_ch)],
        )
    };

    let mk_snapshot = |sid: [u8; 12], mid: [u8; 12]| {
        build_icechunk_snapshot(
            sid,
            br#"{"attributes":{}}"#,
            &[
                IcechunkArraySpec::single_chunk(lat_id, "/lat", &[dim], &["lat"], &lat_json, mid),
                IcechunkArraySpec::single_chunk(lon_id, "/lon", &[dim], &["lon"], &lon_json, mid),
                IcechunkArraySpec::single_chunk(
                    val_id,
                    "/elev",
                    &[dim, dim],
                    &["lat", "lon"],
                    &elev_json,
                    mid,
                ),
            ],
        )
    };

    let objects = vec![
        (format!("snapshots/{snap1_id}"), mk_snapshot(snap1, man1)),
        (format!("snapshots/{snap2_id}"), mk_snapshot(snap2, man2)),
        (
            format!("manifests/{}", encode_crockford(&man1)),
            mk_manifest(man1, chk1, comp_v1.len() as u64),
        ),
        (
            format!("manifests/{}", encode_crockford(&man2)),
            mk_manifest(man2, chk2, comp_v2.len() as u64),
        ),
        (format!("chunks/{}", encode_crockford(&chk1)), comp_v1),
        (format!("chunks/{}", encode_crockford(&chk2)), comp_v2),
    ];
    let repo_v1 = build_icechunk_repo_v2(&[snap1], &[("main", 0)]);
    let repo_v2 = build_icechunk_repo_v2(&[snap1, snap2], &[("main", 1)]);
    (snap1_id, snap2_id, repo_v1, repo_v2, objects)
}

#[tokio::test]
async fn icechunk_remote_branch_revalidates_after_ttl_over_http_and_s3_1298() {
    let srv = MockHttpRangeServer::start().await;
    let (snap1_id, snap2_id, repo_v1, repo_v2, objects) = build_ic_two_commit_fixtures();
    let ttl = std::time::Duration::from_millis(80);

    // Populate HTTP v2 repo, S3 v2 repo, and S3 v1 (refs/branch.main/ref.json) repo.
    for prefix in ["/http-v2", "/test-bucket/s3-v2", "/test-bucket/s3-v1"] {
        for (rel, data) in &objects {
            srv.put(&format!("{prefix}/{rel}"), data.clone(), "imm")
                .await;
        }
    }
    srv.put("/http-v2/repo", repo_v1.clone(), "repo-v1").await;
    srv.put("/test-bucket/s3-v2/repo", repo_v1.clone(), "repo-v1")
        .await;
    srv.put(
        "/test-bucket/s3-v1/refs/branch.main/ref.json",
        format!(r#"{{"snapshot":"{snap1_id}"}}"#).into_bytes(),
        "ref-v1",
    )
    .await;

    let mut store = cogzilla_io::CogStore::new(64 * 1024 * 1024);
    store.remote_cache_ttl = ttl;
    store.s3_cfg = Some(cogzilla_io::s3::S3Config {
        access_key: String::new(),
        secret_key: String::new(),
        session_token: None,
        region: "us-east-1".into(),
        endpoint_url: Some(srv.base_url.clone()),
        no_sign_request: true,
        requester_pays: false,
        force_path_style: true,
        max_retries: 0,
    });
    let engine = Arc::new(TileEngine::with_store_and_tile_cache(
        Arc::new(store),
        32 * 1024 * 1024,
    ));

    // --- Part 1: HTTP Icechunk v2 (`repo`), both with and without `&branch=main` ---
    let http_repo = format!("{}/http-v2", srv.base_url);
    let pt_default = format!("/zarr/point/0.0,0.0?url={http_repo}&variable=elev");
    let pt_branch = format!("/zarr/point/0.0,0.0?url={http_repo}&variable=elev&branch=main");
    let tile_default = format!(
        "/zarr/tiles/WebMercatorQuad/0/0/0.png?url={http_repo}&variable=elev&rescale=0,250"
    );
    let tile_branch = format!(
        "/zarr/tiles/WebMercatorQuad/0/0/0.png?url={http_repo}&variable=elev&branch=main&rescale=0,250"
    );

    assert!((get_ok_point(&engine, &pt_default).await - 10.0).abs() < 1e-3);
    assert!((get_ok_point(&engine, &pt_branch).await - 10.0).abs() < 1e-3);
    let tile_d1 = get(&engine, &tile_default).await;
    let tile_b1 = get(&engine, &tile_branch).await;
    assert_eq!(tile_d1.status, StatusCode::OK);
    assert_eq!(tile_b1.status, StatusCode::OK);

    // Commit 2 on `main` (value 200.0).
    srv.put("/http-v2/repo", repo_v2.clone(), "repo-v2").await;

    // Wait past TTL so ZarrRefCache expires and re-resolves from origin.
    tokio::time::sleep(ttl + std::time::Duration::from_millis(40)).await;

    assert!(
        (get_ok_point(&engine, &pt_default).await - 200.0).abs() < 1e-3,
        "HTTP default branch must serve v2 after TTL expiry"
    );
    assert!(
        (get_ok_point(&engine, &pt_branch).await - 200.0).abs() < 1e-3,
        "HTTP &branch=main must serve v2 after TTL expiry"
    );
    let tile_d2 = get(&engine, &tile_default).await;
    let tile_b2 = get(&engine, &tile_branch).await;
    assert_eq!(tile_d2.status, StatusCode::OK);
    assert_eq!(tile_b2.status, StatusCode::OK);
    assert_ne!(
        tile_d1.body, tile_d2.body,
        "default branch tile must reflect v2 snapshot rather than stale TileCache entry"
    );
    assert_ne!(
        tile_b1.body, tile_b2.body,
        "&branch=main tile must reflect v2 snapshot rather than stale TileCache entry"
    );

    // Immutable snapshot 1 must remain cached even after branch moved to snapshot 2.
    let snap1_path = format!("/http-v2/snapshots/{snap1_id}");
    let snap1_reqs_before = srv
        .stats
        .request_log
        .lock()
        .unwrap()
        .iter()
        .filter(|(m, p, _)| m == "GET" && p == &snap1_path)
        .count();
    let pt_pinned =
        format!("/zarr/point/0.0,0.0?url={http_repo}&variable=elev&snapshot={snap1_id}");
    assert!((get_ok_point(&engine, &pt_pinned).await - 10.0).abs() < 1e-3);
    let snap1_reqs_after = srv
        .stats
        .request_log
        .lock()
        .unwrap()
        .iter()
        .filter(|(m, p, _)| m == "GET" && p == &snap1_path)
        .count();
    assert_eq!(
        snap1_reqs_before, snap1_reqs_after,
        "immutable snapshot object must stay cached"
    );

    // --- Part 2: S3 Icechunk v2 (`repo`) ---
    let s3_v2 = "s3://test-bucket/s3-v2";
    let s3_v2_pt = format!("/zarr/point/0.0,0.0?url={s3_v2}&variable=elev&branch=main");
    let s3_v2_tile = format!(
        "/zarr/tiles/WebMercatorQuad/0/0/0.png?url={s3_v2}&variable=elev&branch=main&rescale=0,250"
    );
    assert!((get_ok_point(&engine, &s3_v2_pt).await - 10.0).abs() < 1e-3);
    let s3_v2_t1 = get(&engine, &s3_v2_tile).await;
    assert_eq!(s3_v2_t1.status, StatusCode::OK);

    srv.put("/test-bucket/s3-v2/repo", repo_v2, "repo-v2").await;
    tokio::time::sleep(ttl + std::time::Duration::from_millis(40)).await;

    assert!(
        (get_ok_point(&engine, &s3_v2_pt).await - 200.0).abs() < 1e-3,
        "S3 v2 &branch=main must serve v2 after TTL expiry"
    );
    let s3_v2_t2 = get(&engine, &s3_v2_tile).await;
    assert_eq!(s3_v2_t2.status, StatusCode::OK);
    assert_ne!(s3_v2_t1.body, s3_v2_t2.body);

    // --- Part 3: S3 Icechunk v1 (`refs/branch.main/ref.json`) ---
    let s3_v1 = "s3://test-bucket/s3-v1";
    let s3_v1_pt = format!("/zarr/point/0.0,0.0?url={s3_v1}&variable=elev&branch=main");
    let s3_v1_tile = format!(
        "/zarr/tiles/WebMercatorQuad/0/0/0.png?url={s3_v1}&variable=elev&branch=main&rescale=0,250"
    );
    assert!((get_ok_point(&engine, &s3_v1_pt).await - 10.0).abs() < 1e-3);
    let s3_v1_t1 = get(&engine, &s3_v1_tile).await;
    assert_eq!(s3_v1_t1.status, StatusCode::OK);

    srv.put(
        "/test-bucket/s3-v1/refs/branch.main/ref.json",
        format!(r#"{{"snapshot":"{snap2_id}"}}"#).into_bytes(),
        "ref-v2",
    )
    .await;
    tokio::time::sleep(ttl + std::time::Duration::from_millis(40)).await;

    assert!(
        (get_ok_point(&engine, &s3_v1_pt).await - 200.0).abs() < 1e-3,
        "S3 v1 &branch=main must serve v2 after TTL expiry"
    );
    let s3_v1_t2 = get(&engine, &s3_v1_tile).await;
    assert_eq!(s3_v1_t2.status, StatusCode::OK);
    assert_ne!(s3_v1_t1.body, s3_v1_t2.body);

    srv.abort();
}

#[tokio::test]
async fn zarr_v3_fill_value_not_nodata_1276() {
    let tmp = TempDir::new("zarr_v3_fill_not_nodata_1276");
    let engine = test_engine();

    // 8x12 = 96 pixels with values 0..=3 (24 pixels of each class), matching issue #1276 repro.
    let (h, w) = (8usize, 12usize);
    let ys: Vec<f64> = (0..h).map(|r| 35.0 - r as f64 * 10.0).collect(); // 35, 25, ..., -35
    let xs: Vec<f64> = (0..w).map(|c| -55.0 + c as f64 * 10.0).collect(); // -55, -45, ..., 55
    let classes: Vec<u8> = (0..(h * w)).map(|i| (i % 4) as u8).collect();
    let mut classes_with_255 = classes.clone();
    classes_with_255[1] = 255; // (row=0, col=1) -> lon=-45, lat=35

    let v3_dir = tmp.join("v3_classes.zarr");
    let sh = [h as u64, w as u64];
    ZarrFixtureBuilder::v3()
        .coord_f64("y", &ys, json!({"axis": "Y", "units": "degrees_north"}))
        .coord_f64("x", &xs, json!({"axis": "X", "units": "degrees_east"}))
        .array_meta(
            "cls_no_cf",
            &sh,
            &sh,
            "uint8",
            &["y", "x"],
            json!(0),
            json!({}),
        )
        .chunk("cls_no_cf", &[0, 0], classes.clone())
        .array_meta(
            "cls_cf_fill",
            &sh,
            &sh,
            "uint8",
            &["y", "x"],
            json!(0),
            json!({"_FillValue": 0}),
        )
        .chunk("cls_cf_fill", &[0, 0], classes.clone())
        .array_meta(
            "cls_cf_miss",
            &sh,
            &sh,
            "uint8",
            &["y", "x"],
            json!(0),
            json!({"missing_value": 255}),
        )
        .chunk("cls_cf_miss", &[0, 0], classes_with_255)
        .write_to_dir(&v3_dir);

    let v3_url = v3_dir.to_string_lossy().to_string();

    // Case 1: cls_no_cf -> nodata is null, all 96 pixels valid (0 masked), min=0.0, 0-cell returns [0.0].
    let info_no_cf = get_ok_json(
        &engine,
        &format!("/zarr/info?url={v3_url}&variable=cls_no_cf"),
    )
    .await;
    assert_eq!(info_no_cf["nodata_value"], Value::Null, "info={info_no_cf}");
    assert_eq!(info_no_cf["nodata_type"], "None", "info={info_no_cf}");

    let stats_no_cf = get_ok_json(
        &engine,
        &format!("/zarr/statistics?url={v3_url}&variable=cls_no_cf"),
    )
    .await;
    let b1 = &stats_no_cf["b1"];
    assert_eq!(b1["valid_pixels"].as_u64().unwrap(), 96, "stats={b1}");
    assert_eq!(b1["masked_pixels"].as_u64().unwrap(), 0, "stats={b1}");
    assert_eq!(b1["min"].as_f64().unwrap(), 0.0, "stats={b1}");
    assert_eq!(b1["max"].as_f64().unwrap(), 3.0, "stats={b1}");

    // Pixel (row=0, col=0) has value 0 at (lon=-55.0, lat=35.0)
    let pt_zero = get_ok_json(
        &engine,
        &format!("/zarr/point/-55.0,35.0?url={v3_url}&variable=cls_no_cf"),
    )
    .await;
    assert_eq!(pt_zero["values"], json!([0.0]), "pt={pt_zero}");

    // Case 2: cls_cf_fill -> _FillValue=0 masks the 24 zero pixels.
    let info_cf_fill = get_ok_json(
        &engine,
        &format!("/zarr/info?url={v3_url}&variable=cls_cf_fill"),
    )
    .await;
    assert_eq!(
        info_cf_fill["nodata_value"],
        json!(0.0),
        "info={info_cf_fill}"
    );
    assert_eq!(info_cf_fill["nodata_type"], "Nodata", "info={info_cf_fill}");

    let stats_cf_fill = get_ok_json(
        &engine,
        &format!("/zarr/statistics?url={v3_url}&variable=cls_cf_fill"),
    )
    .await;
    let b1_fill = &stats_cf_fill["b1"];
    assert_eq!(
        b1_fill["valid_pixels"].as_u64().unwrap(),
        72,
        "stats={b1_fill}"
    );
    assert_eq!(
        b1_fill["masked_pixels"].as_u64().unwrap(),
        24,
        "stats={b1_fill}"
    );
    assert_eq!(b1_fill["min"].as_f64().unwrap(), 1.0, "stats={b1_fill}");

    let pt_fill_zero = get_ok_json(
        &engine,
        &format!("/zarr/point/-55.0,35.0?url={v3_url}&variable=cls_cf_fill"),
    )
    .await;
    assert_eq!(pt_fill_zero["values"], json!([null]), "pt={pt_fill_zero}");

    // Case 3: cls_cf_miss -> missing_value=255 masks pixel (0, 1) only; 0 remains valid.
    let info_cf_miss = get_ok_json(
        &engine,
        &format!("/zarr/info?url={v3_url}&variable=cls_cf_miss"),
    )
    .await;
    assert_eq!(
        info_cf_miss["nodata_value"],
        json!(255.0),
        "info={info_cf_miss}"
    );
    assert_eq!(info_cf_miss["nodata_type"], "Nodata", "info={info_cf_miss}");

    let stats_cf_miss = get_ok_json(
        &engine,
        &format!("/zarr/statistics?url={v3_url}&variable=cls_cf_miss"),
    )
    .await;
    let b1_miss = &stats_cf_miss["b1"];
    assert_eq!(
        b1_miss["valid_pixels"].as_u64().unwrap(),
        95,
        "stats={b1_miss}"
    );
    assert_eq!(
        b1_miss["masked_pixels"].as_u64().unwrap(),
        1,
        "stats={b1_miss}"
    );
    assert_eq!(b1_miss["min"].as_f64().unwrap(), 0.0, "stats={b1_miss}");

    let pt_miss_zero = get_ok_json(
        &engine,
        &format!("/zarr/point/-55.0,35.0?url={v3_url}&variable=cls_cf_miss"),
    )
    .await;
    assert_eq!(pt_miss_zero["values"], json!([0.0]), "pt={pt_miss_zero}");
    let pt_miss_255 = get_ok_json(
        &engine,
        &format!("/zarr/point/-45.0,35.0?url={v3_url}&variable=cls_cf_miss"),
    )
    .await;
    assert_eq!(pt_miss_255["values"], json!([null]), "pt={pt_miss_255}");

    // Case 4: Zarr v2 control with `.zarray` fill_value=0 (masks 0) and fill_value=null (no nodata).
    let v2_dir = tmp.join("v2_classes.zarr");
    ZarrFixtureBuilder::v2()
        .consolidated(true)
        .coord_f64("y", &ys, json!({"standard_name": "latitude"}))
        .coord_f64("x", &xs, json!({"standard_name": "longitude"}))
        .array_meta(
            "v2_fill_zero",
            &sh,
            &sh,
            "|u1",
            &["y", "x"],
            json!(0),
            json!({}),
        )
        .chunk("v2_fill_zero", &[0, 0], classes.clone())
        .array_meta(
            "v2_fill_null",
            &sh,
            &sh,
            "|u1",
            &["y", "x"],
            Value::Null,
            json!({}),
        )
        .chunk("v2_fill_null", &[0, 0], classes)
        .write_to_dir(&v2_dir);
    let v2_url = v2_dir.to_string_lossy().to_string();

    let info_v2_zero = get_ok_json(
        &engine,
        &format!("/zarr/info?url={v2_url}&variable=v2_fill_zero"),
    )
    .await;
    assert_eq!(
        info_v2_zero["nodata_value"],
        json!(0.0),
        "info={info_v2_zero}"
    );
    assert_eq!(info_v2_zero["nodata_type"], "Nodata", "info={info_v2_zero}");
    let pt_v2_zero = get_ok_json(
        &engine,
        &format!("/zarr/point/-55.0,35.0?url={v2_url}&variable=v2_fill_zero"),
    )
    .await;
    assert_eq!(pt_v2_zero["values"], json!([null]), "pt={pt_v2_zero}");

    let info_v2_null = get_ok_json(
        &engine,
        &format!("/zarr/info?url={v2_url}&variable=v2_fill_null"),
    )
    .await;
    assert_eq!(
        info_v2_null["nodata_value"],
        Value::Null,
        "info={info_v2_null}"
    );
    assert_eq!(info_v2_null["nodata_type"], "None", "info={info_v2_null}");
    let pt_v2_null = get_ok_json(
        &engine,
        &format!("/zarr/point/-55.0,35.0?url={v2_url}&variable=v2_fill_null"),
    )
    .await;
    assert_eq!(pt_v2_null["values"], json!([0.0]), "pt={pt_v2_null}");
}
