//! Integration tests for #800: bi-temporal multi-item `/stac/*` algebra & dual-window mosaic differencing.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bytes::Bytes;
use cogzilla_proj::CrsModel;
use cogzilla_server::engine::TileEngine;
use cogzilla_server::http::handle_request;
use http_body_util::{BodyExt, Full};
use hyper::{HeaderMap, Request, StatusCode};
use serde_json::{Value, json};

struct TestDir(PathBuf);

impl TestDir {
    fn new(tag: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "cogzilla_bitemporal_800_{tag}_{}_{id}",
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
) -> (StatusCode, HeaderMap, Bytes) {
    let mut b = Request::builder().method(method).uri(uri);
    if body.is_some() {
        b = b.header("content-type", "application/json");
    }
    let req = b.body(Full::new(body.unwrap_or_default())).unwrap();
    let resp = handle_request(Arc::clone(engine), req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, headers, bytes)
}

#[allow(clippy::too_many_arguments)]
fn write_f32_projected_cog(
    path: &Path,
    width: u32,
    height: u32,
    epsg: u16,
    origin_x: f64,
    origin_y: f64,
    pixel_size: f64,
    pixels: &[f32],
) {
    assert_eq!(pixels.len(), (width * height) as usize);
    let mut buf = Vec::<u8>::new();
    buf.extend_from_slice(b"II");
    buf.extend_from_slice(&42u16.to_le_bytes());
    buf.extend_from_slice(&8u32.to_le_bytes());

    let num_entries: u16 = 13;
    let ifd_size = 2 + (num_entries as usize) * 12 + 4;
    let data_start = 8 + ifd_size;

    let scale_off = data_start as u32;
    let tiepoint_off = scale_off + 24;
    let geokey_off = tiepoint_off + 48;
    let pixel_off = geokey_off + 24;
    let pixel_bytes = (pixels.len() * 4) as u32;

    let push_entry = |b: &mut Vec<u8>, tag: u16, ty: u16, count: u32, val: u32| {
        b.extend_from_slice(&tag.to_le_bytes());
        b.extend_from_slice(&ty.to_le_bytes());
        b.extend_from_slice(&count.to_le_bytes());
        b.extend_from_slice(&val.to_le_bytes());
    };

    buf.extend_from_slice(&num_entries.to_le_bytes());
    push_entry(&mut buf, 256, 4, 1, width);
    push_entry(&mut buf, 257, 4, 1, height);
    push_entry(&mut buf, 258, 3, 1, 32);
    push_entry(&mut buf, 259, 3, 1, 1);
    push_entry(&mut buf, 262, 3, 1, 1);
    push_entry(&mut buf, 273, 4, 1, pixel_off);
    push_entry(&mut buf, 277, 3, 1, 1);
    push_entry(&mut buf, 278, 4, 1, height);
    push_entry(&mut buf, 279, 4, 1, pixel_bytes);
    push_entry(&mut buf, 339, 3, 1, 3);
    push_entry(&mut buf, 33550, 12, 3, scale_off);
    push_entry(&mut buf, 33922, 12, 6, tiepoint_off);
    push_entry(&mut buf, 34735, 3, 12, geokey_off);
    buf.extend_from_slice(&0u32.to_le_bytes());

    for v in [pixel_size, pixel_size, 0.0f64] {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    for v in [0.0f64, 0.0, 0.0, origin_x, origin_y, 0.0] {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    for v in [1u16, 1, 0, 2, 1024, 0, 1, 1, 3072, 0, 1, epsg] {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    for &p in pixels {
        buf.extend_from_slice(&p.to_le_bytes());
    }
    fs::write(path, &buf).unwrap();
}

fn decode_npy_f32_first_plane(bytes: &[u8]) -> Vec<f32> {
    assert!(bytes.starts_with(b"\x93NUMPY"), "expected NPY header");
    let hlen = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
    let hdr = std::str::from_utf8(&bytes[10..10 + hlen]).unwrap();
    assert!(hdr.contains("'<f4'"), "expected float32 NPY, got {hdr}");
    let payload = &bytes[10 + hlen..];
    payload
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn lonlat_to_utm(epsg: u16, lon: f64, lat: f64) -> (f64, f64) {
    let crs = CrsModel::from_epsg(epsg).unwrap();
    crs.from_lonlat_deg(lon, lat)
}

#[tokio::test]
async fn multi_item_stac_cross_utm_dnbr_and_sar_log_ratio_all_routes() {
    let dir = TestDir::new("stac_cross_utm");
    let p = dir.path();

    // Two adjacent UTM zones (EPSG:32610 centered slightly west of -120.0°, EPSG:32611 centered
    // slightly east of -120.0°) with mixed GSD (50m vs 40m) and partial spatial overlap around -120.0°.
    let utm10 = CrsModel::from_epsg(32610).unwrap();
    let utm11 = CrsModel::from_epsg(32611).unwrap();

    // Anchor both tiles around lat=38.0°, lon=-120.0° seam:
    // t1 covers lon ~ [-120.04, -119.99] (64x64 @ 80m = 5120m wide)
    let (ox10, oy10) = lonlat_to_utm(32610, -120.04, 38.03);
    // t2 covers lon ~ [-120.015, -119.95] (64x64 @ 90m = 5760m wide)
    let (ox11, oy11) = lonlat_to_utm(32611, -120.015, 38.03);

    let px_count = 64 * 64;
    let pre_nir_path = p.join("t1_nir.tif");
    let pre_swir_path = p.join("t1_swir.tif");
    let post_nir_path = p.join("t2_nir.tif");
    let post_swir_path = p.join("t2_swir.tif");

    // Pre-fire: NBR = (0.6 - 0.2) / (0.6 + 0.2) = 0.5
    // Post-fire: NBR = (0.3 - 0.5) / (0.3 + 0.5) = -0.25
    // dNBR = pre_NBR - post_NBR = 0.75
    // SAR VV ratio in linear space (post_nir=0.3, pre_nir=0.6) -> 10*log10(0.3/0.6) = -3.0103 dB
    write_f32_projected_cog(&pre_nir_path, 64, 64, 32610, ox10, oy10, 80.0, &vec![0.6f32; px_count]);
    write_f32_projected_cog(&pre_swir_path, 64, 64, 32610, ox10, oy10, 80.0, &vec![0.2f32; px_count]);
    write_f32_projected_cog(&post_nir_path, 64, 64, 32611, ox11, oy11, 90.0, &vec![0.3f32; px_count]);
    write_f32_projected_cog(&post_swir_path, 64, 64, 32611, ox11, oy11, 90.0, &vec![0.5f32; px_count]);

    // Derive exact WGS84 bboxes matching each COG so bounds/tiles tests are consistent
    let wgs10 = utm10.wgs84_bounds(
        &cogzilla_raster::Affine2D { a: 80.0, b: 0.0, c: ox10, d: 0.0, e: -80.0, f: oy10 },
        None,
        64,
        64,
    );
    let wgs11 = utm11.wgs84_bounds(
        &cogzilla_raster::Affine2D { a: 90.0, b: 0.0, c: ox11, d: 0.0, e: -90.0, f: oy11 },
        None,
        64,
        64,
    );

    let pre_item_path = p.join("pre_item.json");
    let post_item_path = p.join("post_item.json");
    fs::write(
        &pre_item_path,
        json!({
            "type": "Feature",
            "id": "pre-fire-utm10",
            "bbox": wgs10,
            "geometry": null,
            "properties": {"datetime": "2024-06-01T00:00:00Z"},
            "assets": {
                "nir": {"href": pre_nir_path.to_str().unwrap(), "type": "image/tiff"},
                "swir": {"href": pre_swir_path.to_str().unwrap(), "type": "image/tiff"}
            }
        })
        .to_string(),
    )
    .unwrap();
    fs::write(
        &post_item_path,
        json!({
            "type": "Feature",
            "id": "post-fire-utm11",
            "bbox": wgs11,
            "geometry": null,
            "properties": {"datetime": "2024-09-01T00:00:00Z"},
            "assets": {
                "nir": {"href": post_nir_path.to_str().unwrap(), "type": "image/tiff"},
                "swir": {"href": post_swir_path.to_str().unwrap(), "type": "image/tiff"}
            }
        })
        .to_string(),
    )
    .unwrap();

    let u1 = pre_item_path.to_str().unwrap();
    let u2 = post_item_path.to_str().unwrap();
    let dnbr_expr = "((t1_nir-t1_swir)/(t1_nir+t1_swir))-((t2_nir-t2_swir)/(t2_nir+t2_swir))";
    let sar_expr = "10.0*log10(t2_nir/t1_nir)";

    let engine = test_engine();

    // 1. Metadata: /stac/assets & /stac/bounds & /stac/info
    let (st, _, body) = send(&engine, "GET", &format!("/stac/assets?url={u1}&url={u2}"), None).await;
    assert_eq!(st, StatusCode::OK);
    let assets_json: Value = serde_json::from_slice(&body).unwrap();
    let arr = assets_json.as_array().unwrap();
    assert!(arr.iter().any(|v| v == "t1:nir"));
    assert!(arr.iter().any(|v| v == "t2:swir"));

    let (st, _, body) = send(&engine, "GET", &format!("/stac/bounds?url={u1}&url={u2}"), None).await;
    assert_eq!(st, StatusCode::OK);
    let bounds_json: Value = serde_json::from_slice(&body).unwrap();
    let ov = bounds_json["bounds"].as_array().unwrap();
    let ov_w = ov[0].as_f64().unwrap();
    let ov_s = ov[1].as_f64().unwrap();
    let ov_e = ov[2].as_f64().unwrap();
    let ov_n = ov[3].as_f64().unwrap();
    assert!(ov_w < ov_e && ov_s < ov_n);
    assert!((ov_w - wgs10[0].max(wgs11[0])).abs() < 1e-6);

    let (st, hdrs, body) = send(
        &engine,
        "GET",
        &format!("/stac/info?url={u1}&url={u2}&assets=nir,swir"),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let x_assets = hdrs
        .get("x-assets")
        .unwrap_or_else(|| {
            panic!(
                "missing x-assets header; headers={hdrs:?} body={}",
                String::from_utf8_lossy(&body)
            )
        })
        .to_str()
        .unwrap();
    assert_eq!(x_assets, "t1:nir,t1:swir,t2:nir,t2:swir");
    let info_json: Value = serde_json::from_slice(&body).unwrap();
    assert!(info_json.get("t1:nir").is_some() && info_json.get("t2:swir").is_some());

    // 2. Point query inside overlap seam (~ lon=-120.005, lat=38.005)
    let mid_lon = 0.5 * (ov_w + ov_e);
    let mid_lat = 0.5 * (ov_s + ov_n);
    let (st, hdrs, body) = send(
        &engine,
        "GET",
        &format!("/stac/point/{mid_lon},{mid_lat}?url={u1}&url={u2}&expression={dnbr_expr}"),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(hdrs.get("x-assets").unwrap().to_str().unwrap(), "t1:nir,t1:swir,t2:nir,t2:swir");
    let pt_json: Value = serde_json::from_slice(&body).unwrap();
    let dnbr_val = pt_json["values"][0].as_f64().unwrap();
    assert!((dnbr_val - 0.75).abs() < 1e-4, "expected dNBR=0.75, got {dnbr_val}");

    // SAR log-ratio in dB at point
    let (st, _, body) = send(
        &engine,
        "GET",
        &format!("/stac/point/{mid_lon},{mid_lat}?url={u1}&url={u2}&expression={sar_expr}"),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let sar_pt: Value = serde_json::from_slice(&body).unwrap();
    let db_val = sar_pt["values"][0].as_f64().unwrap();
    assert!((db_val - (-3.0103)).abs() < 1e-3, "expected -3.0103 dB, got {db_val}");

    // 3. Point outside intersection (inside t1 only, west of t2) -> 404 without where(), 200 with where(isfinite(...))
    let t1_only_lon = 0.5 * (wgs10[0] + wgs11[0].min(wgs10[2]));
    assert!(t1_only_lon < wgs11[0] - 1e-4);
    let (st, _, _) = send(
        &engine,
        "GET",
        &format!("/stac/point/{t1_only_lon},{mid_lat}?url={u1}&url={u2}&expression={sar_expr}"),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::NOT_FOUND);

    let where_expr = "where(isfinite(t2_nir),t2_nir-t1_nir,-t1_nir)";
    let (st, _, body) = send(
        &engine,
        "GET",
        &format!("/stac/point/{t1_only_lon},{mid_lat}?url={u1}&url={u2}&expression={where_expr}"),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "where_expr failed: {}", String::from_utf8_lossy(&body));
    let where_pt: Value = serde_json::from_slice(&body).unwrap();
    assert!((where_pt["values"][0].as_f64().unwrap() - (-0.6)).abs() < 1e-4);

    // 4. POST /stac/points and POST /stac/profile across the seam
    let pts_body = Bytes::from(
        json!({ "coordinates": [[mid_lon, mid_lat]] }).to_string(),
    );
    let (st, _, body) = send(
        &engine,
        "POST",
        &format!("/stac/points?url={u1}&url={u2}&expression={dnbr_expr}"),
        Some(pts_body),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let pts_json: Value = serde_json::from_slice(&body).unwrap();
    assert!((pts_json["values"][0][0].as_f64().unwrap() - 0.75).abs() < 1e-4);

    let prof_body = Bytes::from(
        json!({
            "type": "LineString",
            "coordinates": [[ov_w + 0.002, mid_lat], [ov_e - 0.002, mid_lat]]
        })
        .to_string(),
    );
    let (st, _, body) = send(
        &engine,
        "POST",
        &format!("/stac/profile?url={u1}&url={u2}&samples=8&expression={sar_expr}"),
        Some(prof_body),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let prof_json: Value = serde_json::from_slice(&body).unwrap();
    let prof_vals = prof_json["values"].as_array().unwrap();
    assert_eq!(prof_vals.len(), 8);
    assert!((prof_vals[4][0].as_f64().unwrap() - (-3.0103)).abs() < 1e-3);

    // 5. /stac/bbox, /stac/preview, /stac/tiles & ETag / TileCache isolation + rescale=auto cross-UTM guard
    let sub_w = ov_w + 0.005;
    let sub_s = ov_s + 0.005;
    let sub_e = ov_e - 0.005;
    let sub_n = ov_n - 0.005;
    let (st, hdrs_dnbr, npy_bytes) = send(
        &engine,
        "GET",
        &format!("/stac/bbox/{sub_w},{sub_s},{sub_e},{sub_n}/16x16.npy?url={u1}&url={u2}&expression={dnbr_expr}"),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(hdrs_dnbr.get("x-assets").unwrap().to_str().unwrap(), "t1:nir,t1:swir,t2:nir,t2:swir");
    let vals = decode_npy_f32_first_plane(&npy_bytes);
    assert!((vals[128] - 0.75).abs() < 1e-3);

    // Cross-UTM rescale=auto (even though both COGs are 64x64 with equal pixel dims!)
    let (st, _, preview_png) = send(
        &engine,
        "GET",
        &format!("/stac/preview/32x32.png?url={u1}&url={u2}&expression={dnbr_expr}&rescale=auto"),
        None,
    )
    .await;
    assert_eq!(
        st,
        StatusCode::OK,
        "preview rescale=auto failed: {}",
        String::from_utf8_lossy(&preview_png)
    );
    assert!(preview_png.starts_with(b"\x89PNG"));

    // /stac/tiles + ETag isolation between u1+u2 vs u2+u1 vs single u1
    let z = 12u8;
    let n_tiles = f64::from(1u32 << z);
    let tx = ((mid_lon + 180.0) / 360.0 * n_tiles).floor() as u32;
    let lat_rad = mid_lat.to_radians();
    let ty = ((1.0 - (lat_rad.tan() + 1.0 / lat_rad.cos()).ln() / std::f64::consts::PI) / 2.0
        * n_tiles)
        .floor() as u32;
    let (st, h12, b12) = send(
        &engine,
        "GET",
        &format!("/stac/tiles/WebMercatorQuad/{z}/{tx}/{ty}.png?url={u1}&url={u2}&expression={dnbr_expr}&rescale=-1,1"),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(b12.starts_with(b"\x89PNG"));
    let etag12 = h12.get("etag").unwrap().to_str().unwrap().to_string();

    let (st, h21, b21) = send(
        &engine,
        "GET",
        &format!("/stac/tiles/WebMercatorQuad/{z}/{tx}/{ty}.png?url={u2}&url={u1}&expression={dnbr_expr}&rescale=-1,1"),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_ne!(etag12, h21.get("etag").unwrap().to_str().unwrap());
    // With u1 and u2 swapped, dNBR is negated (-0.75 vs +0.75), so rendered bytes differ too
    assert_ne!(b12, b21);

    // 6. GET /stac/statistics & POST /stac/statistics across cross-UTM zones (metric zonal grid!)
    let (st, _, gstats_bytes) = send(
        &engine,
        "GET",
        &format!("/stac/statistics?url={u1}&url={u2}&expression={dnbr_expr}&max_size=64"),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let gstats: Value = serde_json::from_slice(&gstats_bytes).unwrap();
    let gmean = gstats["b1"]["mean"].as_f64().unwrap();
    assert!((gmean - 0.75).abs() < 1e-3, "GET statistics mean expected 0.75, got {gmean}");

    let poly_body = Bytes::from(
        json!({
            "type": "Feature",
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[sub_w, sub_s], [sub_e, sub_s], [sub_e, sub_n], [sub_w, sub_n], [sub_w, sub_s]]]
            },
            "properties": {}
        })
        .to_string(),
    );
    let (st, _, pstats_bytes) = send(
        &engine,
        "POST",
        &format!("/stac/statistics?url={u1}&url={u2}&expression={dnbr_expr}&max_size=64"),
        Some(poly_body),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let pstats: Value = serde_json::from_slice(&pstats_bytes).unwrap();
    let b1 = &pstats["properties"]["statistics"]["b1"];
    assert!((b1["mean"].as_f64().unwrap() - 0.75).abs() < 1e-3, "got {b1}");
    assert!((b1["valid_percent"].as_f64().unwrap() - 100.0).abs() < 1e-3, "got {b1}");
    assert!(b1["area"].as_f64().unwrap() > 1e5, "expected metric ellipsoidal area, got {b1}");

    // 7. Validation bounds: > 4 epochs -> 400; unqualified band -> 400
    let (st, _, _) = send(
        &engine,
        "GET",
        &format!("/stac/assets?url={u1}&url={u2}&url={u1}&url={u2}&url={u1}"),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);

    let (st, _, _) = send(
        &engine,
        "GET",
        &format!("/stac/point/{mid_lon},{mid_lat}?url={u1}&url={u2}&expression=nir-swir"),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn mosaic_dual_window_stac_catalog_and_validation() {
    let dir = TestDir::new("mosaic_dual_window");
    let p = dir.path();

    // Overlapping scenes over WebMercator/WGS84 region [-122.2, 37.2, -122.0, 37.4]
    // Plus a t1-only scene to test intersection (204/404) vs union (where(isfinite(...))).
    let utm = CrsModel::from_epsg(32610).unwrap();
    let (ox, oy) = lonlat_to_utm(32610, -122.2, 37.4);
    let (ox_t1_only, oy_t1_only) = lonlat_to_utm(32610, -122.4, 37.4);
    let n_px = 64 * 64;

    let t1_low = p.join("t1_low.tif");
    let t1_high = p.join("t1_high.tif");
    let t1_only = p.join("t1_only.tif");
    let t2_low = p.join("t2_low.tif");
    let t2_high = p.join("t2_high.tif");

    write_f32_projected_cog(&t1_low, 64, 64, 32610, ox, oy, 150.0, &vec![0.2f32; n_px]);
    write_f32_projected_cog(&t1_high, 64, 64, 32610, ox, oy, 150.0, &vec![0.6f32; n_px]);
    write_f32_projected_cog(&t1_only, 64, 64, 32610, ox_t1_only, oy_t1_only, 150.0, &vec![0.5f32; n_px]);
    write_f32_projected_cog(&t2_low, 64, 64, 32610, ox, oy, 150.0, &vec![0.8f32; n_px]);
    write_f32_projected_cog(&t2_high, 64, 64, 32610, ox, oy, 150.0, &vec![1.0f32; n_px]);

    let wgs_main = utm.wgs84_bounds(
        &cogzilla_raster::Affine2D { a: 150.0, b: 0.0, c: ox, d: 0.0, e: -150.0, f: oy },
        None,
        64,
        64,
    );
    let wgs_t1_only = utm.wgs84_bounds(
        &cogzilla_raster::Affine2D { a: 150.0, b: 0.0, c: ox_t1_only, d: 0.0, e: -150.0, f: oy_t1_only },
        None,
        64,
        64,
    );

    let fc_path = p.join("catalog.json");
    let fc_json = json!({
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "id": "t1_a",
                "bbox": wgs_main,
                "properties": {"datetime": "2024-06-10T12:00:00Z"},
                "assets": {"visual": {"href": t1_low.to_str().unwrap()}}
            },
            {
                "type": "Feature",
                "id": "t1_b",
                "bbox": wgs_main,
                "properties": {"datetime": "2024-06-20T12:00:00Z"},
                "assets": {"visual": {"href": t1_high.to_str().unwrap()}}
            },
            {
                "type": "Feature",
                "id": "t1_west",
                "bbox": wgs_t1_only,
                "properties": {"datetime": "2024-06-15T12:00:00Z"},
                "assets": {"visual": {"href": t1_only.to_str().unwrap()}}
            },
            {
                "type": "Feature",
                "id": "t2_a",
                "bbox": wgs_main,
                "properties": {"datetime": "2024-09-10T12:00:00Z"},
                "assets": {"visual": {"href": t2_low.to_str().unwrap()}}
            },
            {
                "type": "Feature",
                "id": "t2_b",
                "bbox": wgs_main,
                "properties": {"datetime": "2024-09-20T12:00:00Z"},
                "assets": {"visual": {"href": t2_high.to_str().unwrap()}}
            }
        ]
    });
    fs::write(&fc_path, fc_json.to_string()).unwrap();
    let fc_url = fc_path.to_str().unwrap();

    // Legacy MosaicJSON catalog (must fail loud with 400 when temporal windows are used)
    let mj_path = p.join("legacy.mosaicjson.json");
    let mid_lon = 0.5 * (wgs_main[0] + wgs_main[2]);
    let mid_lat = 0.5 * (wgs_main[1] + wgs_main[3]);
    let z = 12u8;
    let n_tiles = f64::from(1u32 << z);
    let tx = ((mid_lon + 180.0) / 360.0 * n_tiles).floor() as u32;
    let lat_rad = mid_lat.to_radians();
    let ty = ((1.0 - (lat_rad.tan() + 1.0 / lat_rad.cos()).ln() / std::f64::consts::PI) / 2.0
        * n_tiles)
        .floor() as u32;
    let qk = cogzilla_catalog::catalog::tile_to_quadkey(z, tx, ty);
    fs::write(
        &mj_path,
        json!({
            "mosaicjson": "0.0.3",
            "minzoom": 10,
            "maxzoom": 14,
            "quadkey_zoom": 12,
            "bounds": wgs_main,
            "tiles": { qk: [t1_low.to_str().unwrap()] }
        })
        .to_string(),
    )
    .unwrap();

    let engine = test_engine();

    // 1. Register the STAC FeatureCollection catalog under /mosaic/bi_cat/*
    let reg_body = Bytes::from(
        json!({
            "name": "bi_cat",
            "catalog": fc_json,
        })
        .to_string(),
    );
    let (st, _, _) = send(&engine, "POST", "/mosaic/register", Some(reg_body)).await;
    assert_eq!(st, StatusCode::OK);

    // 2. Per-window pixel_selection_a=lowest (0.2) vs pixel_selection_b=highest (1.0) -> diff = 0.8
    let sub_w = wgs_main[0] + 0.01;
    let sub_s = wgs_main[1] + 0.01;
    let sub_e = wgs_main[2] - 0.01;
    let sub_n = wgs_main[3] - 0.01;
    let dt_q = "datetime_a=2024-06-01/2024-06-30&datetime_b=2024-09-01/2024-09-30";
    let (st, hdrs, npy) = send(
        &engine,
        "GET",
        &format!("/mosaicjson/bbox/{sub_w},{sub_s},{sub_e},{sub_n}/16x16.npy?url={fc_url}&{dt_q}&pixel_selection_a=lowest&pixel_selection_b=highest&expression=t2_b1-t1_b1"),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{}", String::from_utf8_lossy(&npy));
    let xa = hdrs.get("x-assets").unwrap().to_str().unwrap();
    assert!(xa.contains("t1:") && xa.contains("t2:"), "expected t1:/t2: X-Assets, got {xa}");
    let arr = decode_npy_f32_first_plane(&npy);
    assert!((arr[128] - 0.8).abs() < 1e-4, "expected 1.0-0.2=0.8, got {}", arr[128]);

    // 3. Registered /mosaic/bi_cat/tiles & ETag isolation between forward vs swapped windows
    let (st, h_fwd, b_fwd) = send(
        &engine,
        "GET",
        &format!("/mosaic/bi_cat/tiles/WebMercatorQuad/{z}/{tx}/{ty}.png?{dt_q}&pixel_selection=mean&expression=t2_b1-t1_b1&rescale=-1,1"),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(b_fwd.starts_with(b"\x89PNG"));
    let (st, h_rev, b_rev) = send(
        &engine,
        "GET",
        &format!("/mosaic/bi_cat/tiles/WebMercatorQuad/{z}/{tx}/{ty}.png?datetime_a=2024-09-01/2024-09-30&datetime_b=2024-06-01/2024-06-30&pixel_selection=mean&expression=t2_b1-t1_b1&rescale=-1,1"),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_ne!(h_fwd.get("etag"), h_rev.get("etag"));
    assert_ne!(b_fwd, b_rev);

    // 4. Point intersection vs Union with where(isfinite(...))
    let (st, _, pt_body) = send(
        &engine,
        "GET",
        &format!("/mosaicjson/point/{mid_lon},{mid_lat}?url={fc_url}&{dt_q}&pixel_selection=mean&expression=t2_b1-t1_b1"),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{}", String::from_utf8_lossy(&pt_body));
    let pt_json: Value = serde_json::from_slice(&pt_body).unwrap();
    // mean(t2) = 0.9, mean(t1) = 0.4 -> 0.5
    assert!((pt_json["values"][0].as_f64().unwrap() - 0.5).abs() < 1e-4);

    let west_lon = 0.5 * (wgs_t1_only[0] + wgs_t1_only[2].min(wgs_main[0]));
    let west_lat = 0.5 * (wgs_t1_only[1] + wgs_t1_only[3]);
    let (st, _, _) = send(
        &engine,
        "GET",
        &format!("/mosaicjson/point/{west_lon},{west_lat}?url={fc_url}&{dt_q}&expression=t2_b1-t1_b1"),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::NO_CONTENT);

    let (st, _, union_pt) = send(
        &engine,
        "GET",
        &format!("/mosaicjson/point/{west_lon},{west_lat}?url={fc_url}&{dt_q}&expression=where(isfinite(t2_b1),t2_b1-t1_b1,-t1_b1)"),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let uj: Value = serde_json::from_slice(&union_pt).unwrap();
    assert!((uj["values"][0].as_f64().unwrap() - (-0.5)).abs() < 1e-4);

    // 5. POST /mosaicjson/points, /profile, /statistics, /feature.png
    let pts_body = Bytes::from(json!({"coordinates": [[mid_lon, mid_lat]]}).to_string());
    let (st, _, pts_res) = send(
        &engine,
        "POST",
        &format!("/mosaicjson/points?url={fc_url}&{dt_q}&pixel_selection_a=highest&pixel_selection_b=lowest&expression=t2_b1-t1_b1"),
        Some(pts_body),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let pts_val: Value = serde_json::from_slice(&pts_res).unwrap();
    // highest(t1)=0.6, lowest(t2)=0.8 -> 0.2
    assert!((pts_val["values"][0][0].as_f64().unwrap() - 0.2).abs() < 1e-4);

    let prof_body = Bytes::from(
        json!({"type": "LineString", "coordinates": [[sub_w, mid_lat], [sub_e, mid_lat]]}).to_string(),
    );
    let (st, _, prof_res) = send(
        &engine,
        "POST",
        &format!("/mosaicjson/profile?url={fc_url}&{dt_q}&samples=6&pixel_selection=mean&expression=t2_b1-t1_b1"),
        Some(prof_body),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let prof_val: Value = serde_json::from_slice(&prof_res).unwrap();
    assert!((prof_val["values"][3][0].as_f64().unwrap() - 0.5).abs() < 1e-3);

    let poly_feat = Bytes::from(
        json!({
            "type": "Feature",
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[sub_w, sub_s], [sub_e, sub_s], [sub_e, sub_n], [sub_w, sub_n], [sub_w, sub_s]]]
            },
            "properties": {}
        })
        .to_string(),
    );
    let (st, _, stats_res) = send(
        &engine,
        "POST",
        &format!("/mosaicjson/statistics?url={fc_url}&{dt_q}&pixel_selection=mean&expression=t2_b1-t1_b1&max_size=32"),
        Some(poly_feat.clone()),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let sv: Value = serde_json::from_slice(&stats_res).unwrap();
    let s_mean = sv["properties"]["statistics"]["b1"]["mean"].as_f64().unwrap();
    assert!((s_mean - 0.5).abs() < 1e-3, "got {s_mean}");

    let (st, _, feat_png) = send(
        &engine,
        "POST",
        &format!("/mosaic/bi_cat/feature.png?{dt_q}&pixel_selection=mean&expression=t2_b1-t1_b1&rescale=0,1&max_size=32"),
        Some(poly_feat),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(feat_png.starts_with(b"\x89PNG"));

    // 6. Strict 400 validation guards
    // Legacy MosaicJSON without per-scene timestamps -> 400
    let mj_url = mj_path.to_str().unwrap();
    let (st, _, _) = send(
        &engine,
        "GET",
        &format!("/mosaicjson/point/{mid_lon},{mid_lat}?url={mj_url}&{dt_q}&expression=t2_b1-t1_b1"),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);

    // rescale=auto on dual-window mosaic -> 400
    let (st, _, _) = send(
        &engine,
        "GET",
        &format!("/mosaic/bi_cat/tiles/WebMercatorQuad/{z}/{tx}/{ty}.png?{dt_q}&expression=t2_b1-t1_b1&rescale=auto"),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);

    // Missing expression on dual-window mosaic -> 400
    let (st, _, _) = send(
        &engine,
        "GET",
        &format!("/mosaic/bi_cat/tiles/WebMercatorQuad/{z}/{tx}/{ty}.png?{dt_q}"),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);

    // > 4 temporal windows -> 400/422; repeatable > 4 datetime= -> 400
    let (st, _, _) = send(
        &engine,
        "GET",
        &format!("/mosaic/bi_cat/tiles/WebMercatorQuad/{z}/{tx}/{ty}.png?url={fc_url}&datetime_a=2024-01-01/2024-01-31&datetime_b=2024-02-01/2024-02-28&datetime_c=2024-03-01/2024-03-31&datetime_d=2024-04-01/2024-04-30&datetime_e=2024-05-01/2024-05-31&expression=t2_b1-t1_b1"),
        None,
    )
    .await;
    assert!(matches!(st, StatusCode::BAD_REQUEST | StatusCode::UNPROCESSABLE_ENTITY), "got {st}");

    let (st, _, _) = send(
        &engine,
        "GET",
        &format!("/mosaic/bi_cat/tiles/WebMercatorQuad/{z}/{tx}/{ty}.png?url={fc_url}&datetime=2024-01-01/2024-01-31&datetime=2024-02-01/2024-02-28&datetime=2024-03-01/2024-03-31&datetime=2024-04-01/2024-04-30&datetime=2024-05-01/2024-05-31&expression=t2_b1-t1_b1"),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
}

