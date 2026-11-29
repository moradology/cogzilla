//! Integration tests for pure-Rust marching-squares vector GeoJSON isolines (#734):
//! - `GET /{cog,stac,zarr}/contours` (`+0.5` pixel-center accuracy, closed loops, fractional `increment`, `dst_crs`)
//! - `GET /{cog,stac,zarr}/tiles/{tms}/{z}/{x}/{y}.geojson?algorithm=contours` (vertex-aligned `0`-gap seam parity)
//! - Rejection of `.geojson` tiles when `algorithm != contours` (`400`)
//! - Clamping `[minz, maxz]` to finite dataset range BEFORE enforcing `<= 256` levels (`400` on tiny increment)
//! - `405 Allow: GET, HEAD` on non-GET `/contours`.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use bytes::Bytes;
use cogzilla_proj::{TileCoord, tile_bounds_3857, mercator_to_lonlat_deg};
use cogzilla_server::engine::TileEngine;
use cogzilla_server::http::handle_request;
use http_body_util::{BodyExt, Full};
use hyper::{Request, StatusCode};
use serde_json::{Value, json};

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../benches/fixtures")
        .join(name)
}

fn test_engine() -> Arc<TileEngine> {
    Arc::new(TileEngine::new(64 * 1024 * 1024))
}

async fn send_req(
    engine: &Arc<TileEngine>,
    method: &str,
    uri: &str,
) -> (StatusCode, Option<String>, Option<String>, Value) {
    let req = Request::builder()
        .method(method)
        .uri(uri)
        .body(Full::new(Bytes::new()))
        .unwrap();
    let resp = handle_request(Arc::clone(engine), req).await.unwrap();
    let status = resp.status();
    let ct = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let allow = resp
        .headers()
        .get("allow")
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    let val: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    (status, ct, allow, val)
}

/// Write a pure-Rust uncompressed tiled Float32 EPSG:4326 GeoTIFF.
#[allow(clippy::too_many_arguments)]
fn write_f32_cog_4326(
    path: &Path,
    width: u32,
    height: u32,
    origin_lon: f64,
    origin_lat: f64,
    px_w_deg: f64,
    px_h_deg: f64,
    val_at_center: impl Fn(f64, f64) -> f32,
) {
    let tile_w = 64u32.min(width);
    let tile_h = 64u32.min(height);
    let ntx = width.div_ceil(tile_w);
    let nty = height.div_ceil(tile_h);
    let num_tiles = (ntx * nty) as usize;
    let tile_bytes = (tile_w * tile_h * 4) as usize;

    let num_tags: u16 = 15;
    let extra_start = 8u32 + 2 + u32::from(num_tags) * 12 + 4;
    let offsets_off = extra_start;
    let counts_off = offsets_off + (num_tiles as u32) * 4;
    let scale_off = counts_off + (num_tiles as u32) * 4;
    let tie_off = scale_off + 24;
    let geokey_off = tie_off + 48;
    let data_start = geokey_off + 32;

    let mut tile_offsets = Vec::with_capacity(num_tiles);
    let mut tile_counts = Vec::with_capacity(num_tiles);
    let mut payloads = Vec::with_capacity(num_tiles * tile_bytes);
    let mut cur_off = data_start;

    for ty in 0..nty {
        for tx in 0..ntx {
            tile_offsets.push(cur_off);
            tile_counts.push(tile_bytes as u32);
            cur_off += tile_bytes as u32;
            for py in 0..tile_h {
                for px in 0..tile_w {
                    let gx = tx * tile_w + px;
                    let gy = ty * tile_h + py;
                    let lon = origin_lon + (gx as f64 + 0.5) * px_w_deg;
                    let lat = origin_lat - (gy as f64 + 0.5) * px_h_deg;
                    let v = if gx < width && gy < height {
                        val_at_center(lon, lat)
                    } else {
                        f32::NAN
                    };
                    payloads.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
    }

    let mut out = Vec::with_capacity(cur_off as usize);
    out.extend_from_slice(b"II");
    out.extend_from_slice(&42u16.to_le_bytes());
    out.extend_from_slice(&8u32.to_le_bytes());
    out.extend_from_slice(&num_tags.to_le_bytes());
    let push_tag = |buf: &mut Vec<u8>, tag: u16, ty: u16, count: u32, val: u32| {
        buf.extend_from_slice(&tag.to_le_bytes());
        buf.extend_from_slice(&ty.to_le_bytes());
        buf.extend_from_slice(&count.to_le_bytes());
        buf.extend_from_slice(&val.to_le_bytes());
    };
    push_tag(&mut out, 256, 4, 1, width);
    push_tag(&mut out, 257, 4, 1, height);
    push_tag(&mut out, 258, 3, 1, 32);
    push_tag(&mut out, 259, 3, 1, 1);
    push_tag(&mut out, 262, 3, 1, 1);
    push_tag(&mut out, 277, 3, 1, 1);
    push_tag(&mut out, 284, 3, 1, 1);
    push_tag(&mut out, 322, 4, 1, tile_w);
    push_tag(&mut out, 323, 4, 1, tile_h);
    push_tag(&mut out, 324, 4, num_tiles as u32, offsets_off);
    push_tag(&mut out, 325, 4, num_tiles as u32, counts_off);
    push_tag(&mut out, 339, 3, 1, 3);
    push_tag(&mut out, 33550, 12, 3, scale_off);
    push_tag(&mut out, 33922, 12, 6, tie_off);
    push_tag(&mut out, 34735, 3, 16, geokey_off);
    out.extend_from_slice(&0u32.to_le_bytes());

    for o in tile_offsets {
        out.extend_from_slice(&o.to_le_bytes());
    }
    for c in tile_counts {
        out.extend_from_slice(&c.to_le_bytes());
    }
    for v in [px_w_deg, px_h_deg, 0.0_f64] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for v in [0.0, 0.0, 0.0, origin_lon, origin_lat, 0.0_f64] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    let geokeys: [u16; 16] = [1, 1, 0, 3, 1024, 0, 1, 2, 1025, 0, 1, 1, 2048, 0, 1, 4326];
    for g in geokeys {
        out.extend_from_slice(&g.to_le_bytes());
    }
    out.extend_from_slice(&payloads);
    std::fs::write(path, out).unwrap();
}

/// Write a Zarr v3 Float32 store in EPSG:4326 covering `[origin_lon .. origin_lon + w*dx]`.
fn write_zarr_v3_4326(
    dir: &Path,
    width: u32,
    height: u32,
    origin_lon: f64,
    origin_lat: f64,
    px_w: f64,
    px_h: f64,
    val_at_center: impl Fn(f64, f64) -> f32,
) {
    let arr_dir = dir.join("elev");
    std::fs::create_dir_all(arr_dir.join("c/0")).unwrap();
    std::fs::write(
        dir.join("zarr.json"),
        serde_json::to_vec(&json!({"zarr_format": 3, "node_type": "group", "attributes": {}}))
            .unwrap(),
    )
    .unwrap();
    let arr_meta = json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [height, width],
        "data_type": "float32",
        "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [height, width] } },
        "chunk_key_encoding": { "name": "default" },
        "fill_value": "NaN",
        "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
        "attributes": {
            "_ARRAY_DIMENSIONS": ["y", "x"],
            "crs": "EPSG:4326",
            "transform": [px_w, 0.0, origin_lon, 0.0, -px_h, origin_lat]
        }
    });
    std::fs::write(arr_dir.join("zarr.json"), serde_json::to_vec(&arr_meta).unwrap()).unwrap();

    let mut raw = Vec::with_capacity((width * height * 4) as usize);
    for r in 0..height {
        let lat = origin_lat - (r as f64 + 0.5) * px_h;
        for c in 0..width {
            let lon = origin_lon + (c as f64 + 0.5) * px_w;
            raw.extend_from_slice(&val_at_center(lon, lat).to_le_bytes());
        }
    }
    std::fs::write(arr_dir.join("c/0/0"), raw).unwrap();

    for (ax, len, start, step, unit) in [
        ("x", width, origin_lon + 0.5 * px_w, px_w, "degrees_east"),
        ("y", height, origin_lat - 0.5 * px_h, -px_h, "degrees_north"),
    ] {
        let ax_dir = dir.join(ax);
        std::fs::create_dir_all(ax_dir.join("c")).unwrap();
        let ax_meta = json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [len],
            "data_type": "float64",
            "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [len] } },
            "chunk_key_encoding": { "name": "default" },
            "fill_value": "NaN",
            "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
            "attributes": { "_ARRAY_DIMENSIONS": [ax], "units": unit }
        });
        std::fs::write(ax_dir.join("zarr.json"), serde_json::to_vec(&ax_meta).unwrap()).unwrap();
        let mut ax_raw = Vec::with_capacity((len as usize) * 8);
        for i in 0..len {
            ax_raw.extend_from_slice(&(start + (i as f64) * step).to_le_bytes());
        }
        std::fs::write(ax_dir.join("c/0"), ax_raw).unwrap();
    }
}

#[tokio::test]
async fn analytical_gaussian_cog_contours_close_topologically_and_avoid_half_px_shift() {
    let engine = test_engine();
    let tmp = std::env::temp_dir().join(format!("cogzilla_734_hill_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    // 128x128 analytical Gaussian hill centered strictly at (0.0, 0.0) over [-1..1, -1..1]
    let hill_fn = |lon: f64, lat: f64| -> f32 { (100.0 * (-4.0 * (lon * lon + lat * lat)).exp()) as f32 };
    let hill_tif = tmp.join("gaussian_hill.tif");
    write_f32_cog_4326(&hill_tif, 128, 128, -1.0, 1.0, 2.0 / 128.0, 2.0 / 128.0, hill_fn);
    let url = hill_tif.to_string_lossy().to_string();

    // Query with optional bbox omitted (full extent) + explicit 128x128 bilinear grid
    let (st, ct, _, gj) = send_req(
        &engine,
        "GET",
        &format!("/cog/contours?url={url}&increment=20&width=128&height=128&resampling=bilinear"),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "contours failed: {gj}");
    assert_eq!(ct.as_deref(), Some("application/geo+json"));
    assert_eq!(gj["type"], "FeatureCollection");

    let feats = gj["features"].as_array().unwrap();
    assert_eq!(feats.len(), 4, "expected 4 contour levels [20, 40, 60, 80]: {feats:?}");

    for feat in feats {
        assert_eq!(feat["geometry"]["type"], "MultiLineString");
        let target_z = feat["properties"]["elevation"].as_f64().unwrap();
        let rings = feat["geometry"]["coordinates"].as_array().unwrap();
        assert_eq!(rings.len(), 1, "level {target_z} must be 1 closed loop");
        let ring = rings[0].as_array().unwrap();
        assert_eq!(ring.first(), ring.last(), "ring at {target_z} must close");

        // Verify zero +0.5 pixel shift: mean centroid of symmetric circle MUST be ~ (0, 0)!
        let n_unique = ring.len() - 1;
        let mean_lon: f64 = ring[..n_unique].iter().map(|p| p[0].as_f64().unwrap()).sum::<f64>() / (n_unique as f64);
        let mean_lat: f64 = ring[..n_unique].iter().map(|p| p[1].as_f64().unwrap()).sum::<f64>() / (n_unique as f64);
        assert!(mean_lon.abs() < 1e-4, "centroid lon shifted from 0: {mean_lon}");
        assert!(mean_lat.abs() < 1e-4, "centroid lat shifted from 0: {mean_lat}");

        // Verify analytical elevation at every vertex is within < 0.1 of target_z!
        for pt in ring {
            let x = pt[0].as_f64().unwrap();
            let y = pt[1].as_f64().unwrap();
            let z_true = hill_fn(x, y) as f64;
            assert!(
                (z_true - target_z).abs() < 0.1,
                "level {target_z} vertex ({x}, {y}) analytical z={z_true}"
            );
        }
    }

    // Fractional increment=12.5 + clamped minz=-12000 & maxz=8000 -> succeeds cleanly
    let (st_frac, _, _, gj_frac) = send_req(
        &engine,
        "GET",
        &format!("/cog/contours?url={url}&increment=12.5&minz=-12000&maxz=8000&max_size=128"),
    )
    .await;
    assert_eq!(st_frac, StatusCode::OK, "fractional increment failed: {gj_frac}");
    let elevs: Vec<f64> = gj_frac["features"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| f["properties"]["elevation"].as_f64().unwrap())
        .collect();
    assert_eq!(elevs, vec![12.5, 25.0, 37.5, 50.0, 62.5, 75.0, 87.5]);

    // Tiny increment (> 256 active levels) MUST fail fast with 400 naming 256!
    let (st_cap, _, _, err_cap) = send_req(
        &engine,
        "GET",
        &format!("/cog/contours?url={url}&increment=0.1&max_size=64"),
    )
    .await;
    assert_eq!(st_cap, StatusCode::BAD_REQUEST, "expected 400 on >256 levels: {err_cap}");
    assert!(err_cap["detail"].as_str().unwrap().contains("256"));

    let _ = std::fs::remove_dir_all(&tmp);
}

#[tokio::test]
async fn adjacent_geojson_tiles_across_cog_and_zarr_share_exact_boundary_coordinates() {
    let engine = test_engine();
    let tmp = std::env::temp_dir().join(format!("cogzilla_734_tiles_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    // Two adjacent WebMercatorQuad zoom-8 tiles near Seattle/Mt Rainier: (8, 41, 90) and (8, 42, 90)
    let b_left = tile_bounds_3857(TileCoord { z: 8, x: 41, y: 90 });
    let b_right = tile_bounds_3857(TileCoord { z: 8, x: 42, y: 90 });
    let (lon_min, lat_min) = mercator_to_lonlat_deg(b_left.0, b_left.1);
    let (lon_seam, _) = mercator_to_lonlat_deg(b_left.2, b_left.1);
    let (lon_max, lat_max) = mercator_to_lonlat_deg(b_right.2, b_right.3);

    // Sloped ramp across both tiles: z = 500 + 200 * (lon - lon_min) + 100 * (lat - lat_min)
    let slope_fn = |lon: f64, lat: f64| -> f32 {
        (500.0 + 200.0 * (lon - lon_min) + 100.0 * (lat - lat_min)) as f32
    };
    let span_lon = lon_max - lon_min + 0.2;
    let span_lat = lat_max - lat_min + 0.2;
    let orig_lon = lon_min - 0.1;
    let orig_lat = lat_max + 0.1;

    let slope_tif = tmp.join("slope.tif");
    write_f32_cog_4326(&slope_tif, 128, 128, orig_lon, orig_lat, span_lon / 128.0, span_lat / 128.0, slope_fn);
    let cog_url = slope_tif.to_string_lossy().to_string();

    // 1. .geojson tile WITHOUT algorithm=contours MUST return 400!
    let (st_no_alg, _, _, err_no_alg) = send_req(
        &engine,
        "GET",
        &format!("/cog/tiles/WebMercatorQuad/8/41/90.geojson?url={cog_url}"),
    )
    .await;
    assert_eq!(st_no_alg, StatusCode::BAD_REQUEST, "expected 400 without algorithm=contours: {err_no_alg}");

    // 2. COG adjacent .geojson vector tiles MUST agree to < 1e-9 degrees along the shared seam!
    let (st_l, ct_l, _, gj_l) = send_req(
        &engine,
        "GET",
        &format!("/cog/tiles/WebMercatorQuad/8/41/90.geojson?url={cog_url}&algorithm=contours&increment=50&resampling=bilinear"),
    )
    .await;
    let (st_r, ct_r, _, gj_r) = send_req(
        &engine,
        "GET",
        &format!("/cog/tiles/WebMercatorQuad/8/42/90.geojson?url={cog_url}&algorithm=contours&increment=50&resampling=bilinear"),
    )
    .await;
    assert_eq!(st_l, StatusCode::OK, "left tile failed: {gj_l}");
    assert_eq!(st_r, StatusCode::OK, "right tile failed: {gj_r}");
    assert_eq!(ct_l.as_deref(), Some("application/geo+json"));
    assert_eq!(ct_r.as_deref(), Some("application/geo+json"));

    let find_seam_lats = |gj: &Value| -> Vec<(f64, f64)> {
        let mut pts = Vec::new();
        for f in gj["features"].as_array().unwrap() {
            let z = f["properties"]["elevation"].as_f64().unwrap();
            for line in f["geometry"]["coordinates"].as_array().unwrap() {
                for p in line.as_array().unwrap() {
                    let lon = p[0].as_f64().unwrap();
                    let lat = p[1].as_f64().unwrap();
                    if (lon - lon_seam).abs() < 1e-7 {
                        pts.push((z, lat));
                    }
                }
            }
        }
        pts.sort_by(|a, b| a.0.total_cmp(&b.0));
        pts
    };

    let seams_l = find_seam_lats(&gj_l);
    let seams_r = find_seam_lats(&gj_r);
    assert!(!seams_l.is_empty(), "expected contour crossings along shared seam lon={lon_seam}");
    assert_eq!(seams_l.len(), seams_r.len(), "left vs right seam count mismatch: {seams_l:?} vs {seams_r:?}");
    for ((zl, latl), (zr, latr)) in seams_l.iter().zip(seams_r.iter()) {
        assert_eq!(zl, zr);
        assert!(
            (latl - latr).abs() < 1e-9,
            "tile seam mismatch at level {zl}: {latl} vs {latr}"
        );
    }

    // 3. Zarr contours + adjacent .geojson tiles parity + 400 without algorithm=contours!
    let zarr_dir = tmp.join("slope_zarr");
    write_zarr_v3_4326(&zarr_dir, 64, 64, orig_lon, orig_lat, span_lon / 64.0, span_lat / 64.0, slope_fn);
    let z_url = zarr_dir.to_string_lossy().to_string();

    let (st_z, ct_z, _, gj_z) = send_req(
        &engine,
        "GET",
        &format!("/zarr/contours?url={z_url}&variable=elev&increment=100"),
    )
    .await;
    assert_eq!(st_z, StatusCode::OK, "zarr contours failed: {gj_z}");
    assert_eq!(ct_z.as_deref(), Some("application/geo+json"));
    assert!(!gj_z["features"].as_array().unwrap().is_empty());

    let (st_z_bad, _, _, _) = send_req(
        &engine,
        "GET",
        &format!("/zarr/tiles/WebMercatorQuad/8/41/90.geojson?url={z_url}&variable=elev"),
    )
    .await;
    assert_eq!(st_z_bad, StatusCode::BAD_REQUEST);

    let (st_zl, _, _, gj_zl) = send_req(
        &engine,
        "GET",
        &format!("/zarr/tiles/WebMercatorQuad/8/41/90.geojson?url={z_url}&variable=elev&algorithm=contours&increment=50"),
    )
    .await;
    let (st_zr, _, _, gj_zr) = send_req(
        &engine,
        "GET",
        &format!("/zarr/tiles/WebMercatorQuad/8/42/90.geojson?url={z_url}&variable=elev&algorithm=contours&increment=50"),
    )
    .await;
    assert_eq!(st_zl, StatusCode::OK, "zarr left tile failed: {gj_zl}");
    assert_eq!(st_zr, StatusCode::OK, "zarr right tile failed: {gj_zr}");
    let z_seams_l = find_seam_lats(&gj_zl);
    let z_seams_r = find_seam_lats(&gj_zr);
    assert!(!z_seams_l.is_empty());
    assert_eq!(z_seams_l.len(), z_seams_r.len());
    for ((zl, latl), (zr, latr)) in z_seams_l.iter().zip(z_seams_r.iter()) {
        assert_eq!(zl, zr);
        assert!((latl - latr).abs() < 1e-9);
    }

    // 4. STAC contours with band-math expression + 405 Allow: GET, HEAD on POST /*/contours
    let stac_path = fixture("landsat_c2_stac.json");
    if stac_path.exists() {
        let s_url = stac_path.canonicalize().unwrap().to_string_lossy().to_string();
        let (st_s, ct_s, _, gj_s) = send_req(
            &engine,
            "GET",
            &format!("/stac/contours?url={s_url}&assets=green&assets=red&expression=(green-red)/(green%2Bred)&increment=0.01&max_size=128"),
        )
        .await;
        assert_eq!(st_s, StatusCode::OK, "stac contours failed: {gj_s}");
        assert_eq!(ct_s.as_deref(), Some("application/geo+json"));
        assert!(!gj_s["features"].as_array().unwrap().is_empty());
    }

    for path in ["/cog/contours", "/stac/contours"] {
        let (st_405, _, allow, _) = send_req(&engine, "POST", &format!("{path}?url={cog_url}")).await;
        assert_eq!(st_405, StatusCode::METHOD_NOT_ALLOWED);
        assert_eq!(allow.as_deref(), Some("GET, HEAD"));
    }

    let _ = std::fs::remove_dir_all(&tmp);
}
