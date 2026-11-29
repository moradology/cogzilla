//! Integration tests for format-polymorphic Zarr & mixed COG+Zarr STAC assets (#715).

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bytes::Bytes;
use cogzilla_server::engine::TileEngine;
use cogzilla_server::http::handle_request;
use http_body_util::{BodyExt, Full};
use hyper::{Request, StatusCode};
use serde_json::{Value, json};

struct TestDir(PathBuf);

impl TestDir {
    fn new(tag: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "cogzilla_stac_zarr_test_{tag}_{}_{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        Self(p)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn test_engine() -> Arc<TileEngine> {
    Arc::new(TileEngine::new(64 * 1024 * 1024))
}

async fn send(
    engine: &Arc<TileEngine>,
    method: &str,
    uri: &str,
    body: Option<Bytes>,
) -> (StatusCode, Bytes) {
    let mut b = Request::builder().method(method).uri(uri);
    if body.is_some() {
        b = b.header("content-type", "application/json");
    }
    let req = b.body(Full::new(body.unwrap_or_default())).unwrap();
    let resp = handle_request(Arc::clone(engine), req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, bytes)
}

async fn get_json(engine: &Arc<TileEngine>, uri: &str) -> (StatusCode, Value) {
    let (st, bytes) = send(engine, "GET", uri, None).await;
    let val = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (st, val)
}

fn write_v3_coord_1d(dir: &Path, name: &str, axis: &str, values: &[f64]) {
    let var_dir = dir.join(name);
    fs::create_dir_all(var_dir.join("c")).unwrap();
    let meta = json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [values.len()],
        "data_type": "float64",
        "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [values.len()] } },
        "chunk_key_encoding": { "name": "default", "configuration": { "separator": "/" } },
        "fill_value": "NaN",
        "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
        "dimension_names": [axis],
        "attributes": { "_ARRAY_DIMENSIONS": [axis] }
    });
    fs::write(var_dir.join("zarr.json"), serde_json::to_vec_pretty(&meta).unwrap()).unwrap();
    let mut raw = Vec::with_capacity(values.len() * 8);
    for &v in values {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(var_dir.join("c/0"), raw).unwrap();
}

fn write_v3_array_f32(
    dir: &Path,
    name: &str,
    shape: &[usize],
    dim_names: &[&str],
    values: &[f32],
    fill: &str,
) {
    let var_dir = dir.join(name);
    let zeros: Vec<String> = vec!["0".to_string(); shape.len()];
    let chunk_rel = format!("c/{}", zeros.join("/"));
    let chunk_path = var_dir.join(&chunk_rel);
    fs::create_dir_all(chunk_path.parent().unwrap()).unwrap();

    let meta = json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": shape,
        "data_type": "float32",
        "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": shape } },
        "chunk_key_encoding": { "name": "default", "configuration": { "separator": "/" } },
        "fill_value": fill,
        "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
        "dimension_names": dim_names,
        "attributes": { "_ARRAY_DIMENSIONS": dim_names }
    });
    fs::write(var_dir.join("zarr.json"), serde_json::to_vec_pretty(&meta).unwrap()).unwrap();

    let expected_len: usize = shape.iter().product();
    assert_eq!(values.len(), expected_len);
    let mut raw = Vec::with_capacity(values.len() * 4);
    for &v in values {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(chunk_path, raw).unwrap();
}

/// Write a tiny root+group Zarr v3 store covering EPSG:4326 `[10.0..12.0, 20.0..22.0]`.
/// Grid is 8x8 with pixel centers at `lon = 10.125..11.875` (`+0.25`) and
/// `lat = 21.875..20.125` (`-0.25`), matching standard North-up raster placement.
fn build_2d_zarr_v3(root: &Path, vars: &[(&str, f32)], subgroup: Option<&str>) {
    fs::create_dir_all(root).unwrap();
    let root_meta = json!({
        "zarr_format": 3,
        "node_type": "group",
        "attributes": {}
    });
    fs::write(root.join("zarr.json"), serde_json::to_vec_pretty(&root_meta).unwrap()).unwrap();

    let target_dir = match subgroup {
        Some(g) => {
            let sub = root.join(g);
            fs::create_dir_all(&sub).unwrap();
            fs::write(
                sub.join("zarr.json"),
                serde_json::to_vec_pretty(&root_meta).unwrap(),
            )
            .unwrap();
            sub
        }
        None => root.to_path_buf(),
    };

    let lons: Vec<f64> = (0..8).map(|c| 10.125 + (c as f64) * 0.25).collect();
    let lats: Vec<f64> = (0..8).map(|r| 21.875 - (r as f64) * 0.25).collect();
    write_v3_coord_1d(&target_dir, "lon", "lon", &lons);
    write_v3_coord_1d(&target_dir, "lat", "lat", &lats);

    for &(var_name, base_offset) in vars {
        let mut px = Vec::with_capacity(64);
        for r in 0..8 {
            for c in 0..8 {
                px.push(base_offset + (r as f32) * 10.0 + (c as f32) + 1.0);
            }
        }
        write_v3_array_f32(&target_dir, var_name, &[8, 8], &["lat", "lon"], &px, "NaN");
    }
}

/// Write a tiny 4-D Zarr v3 store `[time=2, level=2, lat=8, lon=8]` covering `[10..12, 20..22]`.
fn build_4d_zarr_v3(root: &Path) {
    fs::create_dir_all(root).unwrap();
    let root_meta = json!({
        "zarr_format": 3,
        "node_type": "group",
        "attributes": {}
    });
    fs::write(root.join("zarr.json"), serde_json::to_vec_pretty(&root_meta).unwrap()).unwrap();

    let lons: Vec<f64> = (0..8).map(|c| 10.125 + (c as f64) * 0.25).collect();
    let lats: Vec<f64> = (0..8).map(|r| 21.875 - (r as f64) * 0.25).collect();
    write_v3_coord_1d(root, "lon", "lon", &lons);
    write_v3_coord_1d(root, "lat", "lat", &lats);
    write_v3_coord_1d(root, "time", "time", &[0.0, 1.0]);
    write_v3_coord_1d(root, "level", "level", &[500.0, 850.0]);

    let mut px = Vec::with_capacity(2 * 2 * 64);
    for t in 0..2 {
        for l in 0..2 {
            for r in 0..8 {
                for c in 0..8 {
                    let v = (t as f32) * 1000.0 + (l as f32) * 100.0 + (r as f32) * 10.0 + (c as f32) + 1.0;
                    px.push(v);
                }
            }
        }
    }
    write_v3_array_f32(
        root,
        "temp",
        &[2, 2, 8, 8],
        &["time", "level", "lat", "lon"],
        &px,
        "NaN",
    );
}

/// Write a minimal uncompressed single-strip Float32 GeoTIFF in EPSG:4326 covering `bbox`.
fn write_epsg4326_f32_tif(path: &Path, w: u32, h: u32, bbox: [f64; 4], pixels: &[f32]) {
    assert_eq!(pixels.len(), (w as usize) * (h as usize));
    let dx = (bbox[2] - bbox[0]) / f64::from(w);
    let dy = (bbox[3] - bbox[1]) / f64::from(h);

    let mut buf = Vec::new();
    // Classic little-endian TIFF header
    buf.extend_from_slice(b"II");
    buf.extend_from_slice(&42u16.to_le_bytes());
    buf.extend_from_slice(&8u32.to_le_bytes());

    let n_entries: u16 = 13;
    let ifd_end: u32 = 8 + 2 + u32::from(n_entries) * 12 + 4; // 170
    let scale_off = ifd_end; // 24 bytes -> 194
    let tie_off = scale_off + 24; // 48 bytes -> 242
    let gkd_off = tie_off + 48; // 32 bytes -> 274
    let px_off = gkd_off + 32;

    buf.extend_from_slice(&n_entries.to_le_bytes());
    let push_entry = |b: &mut Vec<u8>, tag: u16, ty: u16, count: u32, val: u32| {
        b.extend_from_slice(&tag.to_le_bytes());
        b.extend_from_slice(&ty.to_le_bytes());
        b.extend_from_slice(&count.to_le_bytes());
        b.extend_from_slice(&val.to_le_bytes());
    };
    push_entry(&mut buf, 256, 4, 1, w); // ImageWidth
    push_entry(&mut buf, 257, 4, 1, h); // ImageLength
    push_entry(&mut buf, 258, 3, 1, 32); // BitsPerSample
    push_entry(&mut buf, 259, 3, 1, 1); // Compression = None
    push_entry(&mut buf, 262, 3, 1, 1); // Photometric = MinIsBlack
    push_entry(&mut buf, 273, 4, 1, px_off); // StripOffsets
    push_entry(&mut buf, 277, 3, 1, 1); // SamplesPerPixel
    push_entry(&mut buf, 278, 4, 1, h); // RowsPerStrip
    push_entry(&mut buf, 279, 4, 1, w * h * 4); // StripByteCounts
    push_entry(&mut buf, 339, 3, 1, 3); // SampleFormat = IEEEFloat
    push_entry(&mut buf, 33550, 12, 3, scale_off); // ModelPixelScaleTag
    push_entry(&mut buf, 33922, 12, 6, tie_off); // ModelTiepointTag
    push_entry(&mut buf, 34735, 3, 16, gkd_off); // GeoKeyDirectoryTag
    buf.extend_from_slice(&0u32.to_le_bytes()); // next IFD

    assert_eq!(buf.len() as u32, scale_off);
    for d in [dx, dy, 0.0f64] {
        buf.extend_from_slice(&d.to_le_bytes());
    }
    assert_eq!(buf.len() as u32, tie_off);
    for d in [0.0f64, 0.0, 0.0, bbox[0], bbox[3], 0.0] {
        buf.extend_from_slice(&d.to_le_bytes());
    }
    assert_eq!(buf.len() as u32, gkd_off);
    for s in [1u16, 1, 0, 3, 1024, 0, 1, 2, 1025, 0, 1, 1, 2048, 0, 1, 4326] {
        buf.extend_from_slice(&s.to_le_bytes());
    }
    assert_eq!(buf.len() as u32, px_off);
    for &p in pixels {
        buf.extend_from_slice(&p.to_le_bytes());
    }
    fs::write(path, buf).unwrap();
}

fn decode_f32_npy(raw: &[u8]) -> (String, Vec<f32>) {
    assert!(raw.starts_with(b"\x93NUMPY"));
    let hdr_len = u16::from_le_bytes([raw[8], raw[9]]) as usize;
    let hdr = std::str::from_utf8(&raw[10..10 + hdr_len]).unwrap().to_string();
    let payload = &raw[10 + hdr_len..];
    let vals = payload
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    (hdr, vals)
}

#[tokio::test]
async fn stac_zarr_single_and_multivar_routes_and_metadata() {
    let dir = TestDir::new("single_mv");
    let zarr_dir = dir.path().join("single.zarr");
    build_2d_zarr_v3(&zarr_dir, &[("temp", 0.0)], None);

    let item_path = dir.path().join("item.json");
    let item = json!({
        "type": "Feature",
        "stac_version": "1.0.0",
        "id": "zarr-only-item",
        "bbox": [10.0, 20.0, 12.0, 22.0],
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[10.0, 20.0], [12.0, 20.0], [12.0, 22.0], [10.0, 22.0], [10.0, 20.0]]]
        },
        "properties": { "datetime": "2025-01-01T00:00:00Z" },
        "assets": {
            "temp_zarr": {
                "href": zarr_dir.to_string_lossy(),
                "type": "application/vnd+zarr"
            }
        }
    });
    fs::write(&item_path, serde_json::to_vec_pretty(&item).unwrap()).unwrap();
    let item_url = item_path.to_string_lossy();
    let engine = test_engine();

    // 1. /stac/assets
    let (st, assets) = get_json(&engine, &format!("/stac/assets?url={item_url}")).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(assets, json!(["temp_zarr"]));

    // 2. /stac/bounds
    let (st, bounds) = get_json(&engine, &format!("/stac/bounds?url={item_url}")).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(bounds["bounds"], json!([10.0, 20.0, 12.0, 22.0]));

    // 3. /stac/info & /stac/info.geojson
    let (st, info) = get_json(&engine, &format!("/stac/info?url={item_url}&assets=temp_zarr")).await;
    assert_eq!(st, StatusCode::OK, "info: {info}");
    assert_eq!(info["temp_zarr"]["driver"], "Zarr");
    assert_eq!(info["temp_zarr"]["variable"], "temp");
    assert_eq!(info["temp_zarr"]["width"], 8);
    assert_eq!(info["temp_zarr"]["height"], 8);
    assert_eq!(info["temp_zarr"]["dtype"], "float32");

    let (st, gj) = get_json(&engine, &format!("/stac/info.geojson?url={item_url}&assets=temp_zarr")).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(gj["type"], "Feature");
    assert_eq!(gj["properties"]["temp_zarr"]["driver"], "Zarr");

    // 4. /stac/asset_statistics, GET /stac/statistics, POST /stac/statistics
    let (st, astats) = get_json(&engine, &format!("/stac/asset_statistics?url={item_url}&assets=temp_zarr")).await;
    assert_eq!(st, StatusCode::OK, "asset_statistics: {astats}");
    assert_eq!(astats["temp_zarr"]["b1"]["min"], 1.0);
    assert_eq!(astats["temp_zarr"]["b1"]["max"], 78.0);
    assert_eq!(astats["temp_zarr"]["b1"]["count"], 64.0);

    let (st, gstats) = get_json(&engine, &format!("/stac/statistics?url={item_url}&assets=temp_zarr")).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(gstats["b1"]["min"], 1.0);
    assert_eq!(gstats["b1"]["max"], 78.0);

    let poly = json!({
        "type": "Feature",
        "properties": {},
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[10.25, 20.25], [11.75, 20.25], [11.75, 21.75], [10.25, 21.75], [10.25, 20.25]]]
        }
    });
    let (st, post_bytes) = send(
        &engine,
        "POST",
        &format!("/stac/statistics?url={item_url}&assets=temp_zarr"),
        Some(Bytes::from(poly.to_string())),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "post stats: {}", String::from_utf8_lossy(&post_bytes));
    let pstats: Value = serde_json::from_slice(&post_bytes).unwrap();
    assert!(pstats["properties"]["statistics"]["b1"]["count"].as_f64().unwrap() > 0.0);

    // 5. /stac/point/{lon},{lat}: row 0 is lat=21.875, col 1 is lon=10.375 -> value = 0*10 + 1 + 1 = 2.0
    let (st, pt) = get_json(&engine, &format!("/stac/point/10.375,21.875?url={item_url}&assets=temp_zarr")).await;
    assert_eq!(st, StatusCode::OK, "point: {pt}");
    assert_eq!(pt["values"], json!([2.0]));

    // 6. /stac/tilejson.json, WMTSCapabilities.xml, tiles, preview, bbox (.png + .npy)
    let (st, tj) = get_json(&engine, &format!("/stac/tilejson.json?url={item_url}&assets=temp_zarr")).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(tj["tilejson"], "3.0.0");

    let (st, wmts) = send(&engine, "GET", &format!("/stac/WMTSCapabilities.xml?url={item_url}&assets=temp_zarr"), None).await;
    assert_eq!(st, StatusCode::OK);
    assert!(std::str::from_utf8(&wmts).unwrap().contains("TileMatrixSetLink"));

    // WebMercator z=5 tile containing (11.0, 21.0): x = floor((11+180)/360*32) = 16, y = 14
    let (st, tile_png) = send(
        &engine,
        "GET",
        &format!("/stac/tiles/WebMercatorQuad/5/16/14.png?url={item_url}&assets=temp_zarr&rescale=0,80"),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(tile_png.starts_with(b"\x89PNG"));

    let (st, prev_png) = send(
        &engine,
        "GET",
        &format!("/stac/preview.png?url={item_url}&assets=temp_zarr&rescale=0,80"),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(prev_png.starts_with(b"\x89PNG"));

    let (st, bbox_npy) = send(
        &engine,
        "GET",
        &format!("/stac/bbox/10.0,20.0,12.0,22.0/8x8.npy?url={item_url}&assets=temp_zarr&return_mask=false"),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let (hdr, vals) = decode_f32_npy(&bbox_npy);
    assert!(hdr.contains("'<f4'"), "expected float32 npy header, got {hdr}");
    assert_eq!(vals.len(), 64);
    assert!((vals[0] - 1.0).abs() < 1e-4, "expected top-left pixel 1.0, got {}", vals[0]);
    assert!((vals[63] - 78.0).abs() < 1e-4, "expected bottom-right pixel 78.0, got {}", vals[63]);
}

#[tokio::test]
async fn stac_zarr_disambiguation_cube_variables_and_4d_pinning() {
    let dir = TestDir::new("single_mv");

    // Multi-variable Zarr inside subgroup "meteo"
    let mv_dir = dir.path().join("multi.zarr");
    build_2d_zarr_v3(&mv_dir, &[("temp", 0.0), ("precip", 500.0)], Some("meteo"));

    // 4-D Zarr [time=2, level=2, lat=8, lon=8]
    let z4_dir = dir.path().join("cube4d.zarr");
    build_4d_zarr_v3(&z4_dir);

    // 1. Ambiguous item (2 vars, no cube:variables, xarray:open_kwargs selects group "meteo")
    let ambig_path = dir.path().join("ambig.json");
    let ambig_item = json!({
        "type": "Feature",
        "stac_version": "1.0.0",
        "id": "ambig-zarr",
        "bbox": [10.0, 20.0, 12.0, 22.0],
        "properties": { "datetime": "2025-01-01T00:00:00Z" },
        "assets": {
            "cube": {
                "href": mv_dir.to_string_lossy(),
                "type": "application/vnd+zarr",
                "xarray:open_kwargs": { "group": "meteo" }
            }
        }
    });
    fs::write(&ambig_path, serde_json::to_vec_pretty(&ambig_item).unwrap()).unwrap();
    let ambig_url = ambig_path.to_string_lossy();
    let engine = test_engine();

    // Missing variable returns 400 listing candidates
    let (st, err) = get_json(&engine, &format!("/stac/info?url={ambig_url}&assets=cube")).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "expected 400 on ambiguous vars: {err}");
    let detail = err["detail"].as_str().unwrap_or("");
    assert!(detail.contains("temp") && detail.contains("precip"), "detail missing candidates: {detail}");

    // Disambiguate with per-asset |variable=precip
    let (st, pt) = get_json(
        &engine,
        &format!("/stac/point/10.125,21.875?url={ambig_url}&assets=cube|variable=precip"),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "point failed: {pt}");
    assert_eq!(pt["values"], json!([501.0]));

    // Disambiguate with top-level ?variable=temp
    let (st, pt2) = get_json(
        &engine,
        &format!("/stac/point/10.125,21.875?url={ambig_url}&assets=cube&variable=temp"),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(pt2["values"], json!([1.0]));

    // 2. STAC Datacube extension auto-selection (`cube:variables`) + 4-D `|sel=` pinning
    let stac_4d_path = dir.path().join("item4d.json");
    let item4d = json!({
        "type": "Feature",
        "stac_version": "1.0.0",
        "id": "item-4d",
        "bbox": [10.0, 20.0, 12.0, 22.0],
        "properties": { "datetime": "2025-01-01T00:00:00Z" },
        "assets": {
            "mv_hinted": {
                "href": mv_dir.to_string_lossy(),
                "type": "application/vnd+zarr",
                "xarray:open_kwargs": { "group": "meteo" },
                "cube:variables": {
                    "precip": { "type": "data" }
                }
            },
            "atmos": {
                "href": z4_dir.to_string_lossy(),
                "type": "application/vnd+zarr"
            }
        }
    });
    fs::write(&stac_4d_path, serde_json::to_vec_pretty(&item4d).unwrap()).unwrap();
    let url4d = stac_4d_path.to_string_lossy();

    // cube:variables single data var selects precip without ?variable=
    let (st, pt_hint) = get_json(
        &engine,
        &format!("/stac/point/10.125,21.875?url={url4d}&assets=mv_hinted"),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "cube:variables failed: {pt_hint}");
    assert_eq!(pt_hint["values"], json!([501.0]));

    // 4-D Zarr metadata inspects without pinning
    let (st, info4d) = get_json(&engine, &format!("/stac/info?url={url4d}&assets=atmos")).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(info4d["atmos"]["non_spatial_dimensions"].as_array().unwrap().len(), 2);

    // 4-D Zarr point without sel= returns 400 naming unpinned dims
    let (st, err4d) = get_json(&engine, &format!("/stac/point/10.125,21.875?url={url4d}&assets=atmos")).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "expected 400 on unpinned 4-D slice: {err4d}");
    let d4 = err4d["detail"].as_str().unwrap_or("");
    assert!(d4.contains("time") && d4.contains("level"), "expected dim names in error: {d4}");

    // 4-D Zarr pinned with |sel=time=1,level=850 returns 1000 + 100 + 1 = 1101.0
    let (st, pt4d) = get_json(
        &engine,
        &format!("/stac/point/10.125,21.875?url={url4d}&assets=atmos|variable=temp|sel=time=1,level=850"),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "pinned 4D failed: {pt4d}");
    assert_eq!(pt4d["values"], json!([1101.0]));

    // Top-level ?sel=time=0&sel=level=850 returns 101.0
    let (st, pt4d_top) = get_json(
        &engine,
        &format!("/stac/point/10.125,21.875?url={url4d}&assets=atmos&sel=time=0&sel=level=850"),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(pt4d_top["values"], json!([101.0]));
}

#[tokio::test]
async fn stac_mixed_cog_and_zarr_compositing_and_band_math() {
    let dir = TestDir::new("single_mv");
    let bbox = [10.0, 20.0, 12.0, 22.0];

    // COG asset: constant 10.0 Float32 8x8 GeoTIFF
    let tif_path = dir.path().join("red.tif");
    write_epsg4326_f32_tif(&tif_path, 8, 8, bbox, &vec![10.0; 64]);

    // Zarr asset: constant 30.0 Float32 8x8 Zarr v3 store
    let zarr_dir = dir.path().join("nir.zarr");
    fs::create_dir_all(&zarr_dir).unwrap();
    fs::write(
        zarr_dir.join("zarr.json"),
        serde_json::to_vec_pretty(&json!({ "zarr_format": 3, "node_type": "group", "attributes": {} })).unwrap(),
    )
    .unwrap();
    let lons: Vec<f64> = (0..8).map(|c| 10.125 + (c as f64) * 0.25).collect();
    let lats: Vec<f64> = (0..8).map(|r| 21.875 - (r as f64) * 0.25).collect();
    write_v3_coord_1d(&zarr_dir, "lon", "lon", &lons);
    write_v3_coord_1d(&zarr_dir, "lat", "lat", &lats);
    write_v3_array_f32(&zarr_dir, "nir", &[8, 8], &["lat", "lon"], &vec![30.0; 64], "NaN");

    let item_path = dir.path().join("mixed.json");
    let item = json!({
        "type": "Feature",
        "stac_version": "1.0.0",
        "id": "mixed-cog-zarr",
        "bbox": bbox,
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[10.0, 20.0], [12.0, 20.0], [12.0, 22.0], [10.0, 22.0], [10.0, 20.0]]]
        },
        "properties": { "datetime": "2025-01-01T00:00:00Z" },
        "assets": {
            "red_cog": { "href": tif_path.to_string_lossy(), "type": "image/tiff; application=geotiff" },
            "nir_zarr": { "href": zarr_dir.to_string_lossy(), "type": "application/vnd+zarr" }
        }
    });
    fs::write(&item_path, serde_json::to_vec_pretty(&item).unwrap()).unwrap();
    let url = item_path.to_string_lossy();
    let engine = test_engine();

    // 1. Mixed NDVI expression via /stac/bbox/.../.npy -> (30 - 10) / (30 + 10) = 0.5 everywhere!
    let (st, npy) = send(
        &engine,
        "GET",
        &format!("/stac/bbox/10.0,20.0,12.0,22.0/8x8.npy?url={url}&assets=red_cog&assets=nir_zarr&expression=(nir_zarr-red_cog)/(nir_zarr%2Bred_cog)&return_mask=false"),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "mixed bbox.npy failed: {}", String::from_utf8_lossy(&npy));
    let (hdr, vals) = decode_f32_npy(&npy);
    assert!(hdr.contains("'<f4'"), "expected float32 header for expr, got {hdr}");
    assert_eq!(vals.len(), 64);
    for &v in &vals {
        assert!((v - 0.5).abs() < 1e-4, "expected NDVI=0.5, got {v}");
    }

    // 2. Mixed /stac/bbox PNG + /stac/tiles PNG
    let (st, png) = send(
        &engine,
        "GET",
        &format!("/stac/bbox/10.0,20.0,12.0,22.0/16x16.png?url={url}&assets=nir_zarr&assets=red_cog&expression=nir_zarr-red_cog&rescale=0,30"),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(png.starts_with(b"\x89PNG"));

    let (st, tile) = send(
        &engine,
        "GET",
        &format!("/stac/tiles/WebMercatorQuad/5/16/14.png?url={url}&assets=nir_zarr&assets=red_cog&expression=nir_zarr-red_cog&rescale=0,30"),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(tile.starts_with(b"\x89PNG"));

    // 3. Mixed /stac/point (stacked assets + point expression)
    let (st, pt) = get_json(
        &engine,
        &format!("/stac/point/11.0,21.0?url={url}&assets=red_cog&assets=nir_zarr"),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "mixed point: {pt}");
    assert_eq!(pt["values"], json!([10.0, 30.0]));

    let (st, pt_expr) = get_json(
        &engine,
        &format!("/stac/point/11.0,21.0?url={url}&assets=red_cog&assets=nir_zarr&expression=nir_zarr%2Bred_cog"),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(pt_expr["values"], json!([40.0]));

    // 4. Mixed /stac/asset_statistics, GET /stac/statistics, and POST /stac/statistics
    let (st, astats) = get_json(
        &engine,
        &format!("/stac/asset_statistics?url={url}&assets=red_cog&assets=nir_zarr"),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(astats["red_cog"]["b1"]["mean"], 10.0);
    assert_eq!(astats["nir_zarr"]["b1"]["mean"], 30.0);

    let (st, gstats) = get_json(
        &engine,
        &format!("/stac/statistics?url={url}&assets=red_cog&assets=nir_zarr&expression=nir_zarr-red_cog"),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "mixed GET stats: {gstats}");
    assert_eq!(gstats["b1"]["mean"], 20.0);

    let poly = json!({
        "type": "Feature",
        "properties": {},
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[10.25, 20.25], [11.75, 20.25], [11.75, 21.75], [10.25, 21.75], [10.25, 20.25]]]
        }
    });
    let (st, post_b) = send(
        &engine,
        "POST",
        &format!("/stac/statistics?url={url}&assets=red_cog&assets=nir_zarr&expression=nir_zarr-red_cog"),
        Some(Bytes::from(poly.to_string())),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "mixed POST stats: {}", String::from_utf8_lossy(&post_b));
    let pval: Value = serde_json::from_slice(&post_b).unwrap();
    assert!((pval["properties"]["statistics"]["b1"]["mean"].as_f64().unwrap() - 20.0).abs() < 1e-3);

    // 5. Terrain algorithm directly over Zarr asset in STAC (/stac/bbox?algorithm=hillshade)
    let (st, hs) = send(
        &engine,
        "GET",
        &format!("/stac/bbox/10.0,20.0,12.0,22.0/16x16.png?url={url}&assets=nir_zarr&algorithm=hillshade"),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(hs.starts_with(b"\x89PNG"));
}

#[tokio::test]
async fn stac_serves_grib2_asset_via_zarr_bridge() {
    let dir = TestDir::new("grib2_stac");
    let wrap_sec = |sec_num: u8, body: &[u8]| -> Vec<u8> {
        let len = (5 + body.len()) as u32;
        let mut out = Vec::with_capacity(len as usize);
        out.extend_from_slice(&len.to_be_bytes());
        out.push(sec_num);
        out.extend_from_slice(body);
        out
    };
    let sm32 = |v: i64| -> [u8; 4] {
        let raw = if v < 0 {
            0x8000_0000 | ((-v) as u32 & 0x7FFF_FFFF)
        } else {
            (v as u32) & 0x7FFF_FFFF
        };
        raw.to_be_bytes()
    };

    let s1 = wrap_sec(1, &[0, 7, 0, 0, 2, 1, 1, 0x07, 0xEA, 4, 15, 0, 0, 0, 0, 1]);
    let mut s3_b = vec![0];
    s3_b.extend_from_slice(&4u32.to_be_bytes());
    s3_b.extend_from_slice(&[0, 0]);
    s3_b.extend_from_slice(&0u16.to_be_bytes());
    s3_b.push(6);
    s3_b.extend_from_slice(&[0; 15]);
    s3_b.extend_from_slice(&2u32.to_be_bytes());
    s3_b.extend_from_slice(&2u32.to_be_bytes());
    s3_b.extend_from_slice(&0u32.to_be_bytes());
    s3_b.extend_from_slice(&0u32.to_be_bytes());
    s3_b.extend_from_slice(&sm32(22_000_000));
    s3_b.extend_from_slice(&sm32(10_000_000));
    s3_b.push(0x30);
    s3_b.extend_from_slice(&sm32(20_000_000));
    s3_b.extend_from_slice(&sm32(12_000_000));
    s3_b.extend_from_slice(&2_000_000u32.to_be_bytes());
    s3_b.extend_from_slice(&2_000_000u32.to_be_bytes());
    s3_b.push(0);
    let s3 = wrap_sec(3, &s3_b);

    let mut s4_b = vec![0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 1];
    s4_b.extend_from_slice(&sm32(0));
    s4_b.push(103);
    s4_b.push(0);
    s4_b.extend_from_slice(&sm32(2));
    s4_b.push(255);
    s4_b.push(0);
    s4_b.extend_from_slice(&[0xFF; 4]);
    let s4 = wrap_sec(4, &s4_b);

    let mut s5_b = Vec::new();
    s5_b.extend_from_slice(&4u32.to_be_bytes());
    s5_b.extend_from_slice(&0u16.to_be_bytes());
    s5_b.extend_from_slice(&275.0_f32.to_be_bytes());
    s5_b.extend_from_slice(&[0, 0, 0, 0, 8, 0]);
    let s5 = wrap_sec(5, &s5_b);
    let s6 = wrap_sec(6, &[255]);
    let s7 = wrap_sec(7, &[5, 5, 5, 5]);

    let body_len = s1.len() + s3.len() + s4.len() + s5.len() + s6.len() + s7.len();
    let total_len = (16 + body_len + 4) as u64;
    let mut grib_msg = Vec::with_capacity(total_len as usize);
    grib_msg.extend_from_slice(b"GRIB");
    grib_msg.extend_from_slice(&[0, 0, 0, 2]);
    grib_msg.extend_from_slice(&total_len.to_be_bytes());
    grib_msg.extend_from_slice(&s1);
    grib_msg.extend_from_slice(&s3);
    grib_msg.extend_from_slice(&s4);
    grib_msg.extend_from_slice(&s5);
    grib_msg.extend_from_slice(&s6);
    grib_msg.extend_from_slice(&s7);
    grib_msg.extend_from_slice(b"7777");

    let grib_path = dir.path().join("hrrr.grib2");
    fs::write(&grib_path, &grib_msg).unwrap();
    fs::write(
        dir.path().join("hrrr.grib2.idx"),
        "1:0:d=2026041500:TMP:2 m above ground:anl:\n",
    )
    .unwrap();

    let item_path = dir.path().join("item.json");
    let item = json!({
        "type": "Feature",
        "stac_version": "1.0.0",
        "id": "grib2-live-forecast",
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[9.0, 19.0], [13.0, 19.0], [13.0, 23.0], [9.0, 23.0], [9.0, 19.0]]]
        },
        "bbox": [9.0, 19.0, 13.0, 23.0],
        "properties": { "datetime": "2026-04-15T00:00:00Z" },
        "assets": {
            "tmp2m": {
                "href": grib_path.to_string_lossy(),
                "type": "application/wmo-grib2",
                "roles": ["data"]
            }
        }
    });
    fs::write(&item_path, serde_json::to_vec_pretty(&item).unwrap()).unwrap();

    let engine = test_engine();
    let url = item_path.to_string_lossy();

    let (st, info) = get_json(&engine, &format!("/stac/info?url={url}&assets=tmp2m")).await;
    assert_eq!(st, StatusCode::OK, "stac info failed: {info}");

    let (st, pt) = get_json(
        &engine,
        &format!("/stac/point/11.0,21.0?url={url}&assets=tmp2m"),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "stac point failed: {pt}");
    assert_eq!(pt["values"], json!([280.0]));

    let (st, stats) = get_json(
        &engine,
        &format!("/stac/statistics?url={url}&assets=tmp2m"),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "stac stats failed: {stats}");
    assert_eq!(stats["b1"]["mean"], json!(280.0));
}
