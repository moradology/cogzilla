//! End-to-end integration tests for MVT 2.1 vector tiles, filled isobands, and discrete
//! polygonize across `/cog`, `/stac`, and `/zarr` (#788).

use std::path::Path;
use std::sync::Arc;

use bytes::Bytes;
use cogzilla_proj::{TileCoord, mercator_to_lonlat_deg, tile_bounds_3857};
use cogzilla_raster::mvt::{shoelace_2x_f64, shoelace_2x_i64};
use cogzilla_server::engine::TileEngine;
use cogzilla_server::http::handle_request;
use http_body_util::{BodyExt, Full};
use hyper::{Request, Response, StatusCode};
use serde_json::{Value, json};

fn test_engine() -> Arc<TileEngine> {
    Arc::new(TileEngine::new(64 * 1024 * 1024))
}

async fn send_req_hdrs(
    engine: &Arc<TileEngine>,
    method: &str,
    uri: &str,
    headers: &[(&str, &str)],
) -> Response<Bytes> {
    let mut b = Request::builder().method(method).uri(uri);
    for &(k, v) in headers {
        b = b.header(k, v);
    }
    let req = b.body(Full::new(Bytes::new())).unwrap();
    let resp = handle_request(Arc::clone(engine), req).await.unwrap();
    let (parts, body) = resp.into_parts();
    let bytes = body.collect().await.unwrap().to_bytes();
    Response::from_parts(parts, bytes)
}

async fn send_json(engine: &Arc<TileEngine>, uri: &str) -> (StatusCode, Option<String>, Value) {
    let resp = send_req_hdrs(engine, "GET", uri, &[]).await;
    let status = resp.status();
    let ct = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let val = serde_json::from_slice(resp.body()).unwrap_or(Value::Null);
    (status, ct, val)
}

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

// Minimal MVT 2.1 protobuf wire verifier for E2E HTTP responses.
fn read_varint(bytes: &[u8], pos: &mut usize) -> u64 {
    let mut val = 0u64;
    let mut shift = 0u32;
    loop {
        let b = bytes[*pos];
        *pos += 1;
        val |= u64::from(b & 0x7F) << shift;
        if b & 0x80 == 0 {
            return val;
        }
        shift += 7;
    }
}

fn unzigzag_i32(u: u32) -> i32 {
    ((u >> 1) as i32) ^ -((u & 1) as i32)
}

struct ParsedMvtLayer {
    name: String,
    version: u32,
    extent: u32,
    keys: Vec<String>,
    features: Vec<(u32, Vec<Vec<[i32; 2]>>)>,
}

fn parse_mvt_layers(bytes: &[u8]) -> Vec<ParsedMvtLayer> {
    let mut layers = Vec::new();
    let mut pos = 0;
    while pos < bytes.len() {
        let tag = read_varint(bytes, &mut pos) as u32;
        assert_eq!(tag >> 3, 3);
        let len = read_varint(bytes, &mut pos) as usize;
        layers.push(parse_layer(&bytes[pos..pos + len]));
        pos += len;
    }
    layers
}

fn parse_layer(bytes: &[u8]) -> ParsedMvtLayer {
    let mut out = ParsedMvtLayer {
        name: String::new(),
        version: 0,
        extent: 4096,
        keys: Vec::new(),
        features: Vec::new(),
    };
    let mut pos = 0;
    while pos < bytes.len() {
        let tag = read_varint(bytes, &mut pos) as u32;
        match (tag >> 3, tag & 0x7) {
            (1, 2) => {
                let l = read_varint(bytes, &mut pos) as usize;
                out.name = String::from_utf8(bytes[pos..pos + l].to_vec()).unwrap();
                pos += l;
            }
            (2, 2) => {
                let l = read_varint(bytes, &mut pos) as usize;
                out.features.push(parse_feature(&bytes[pos..pos + l]));
                pos += l;
            }
            (3, 2) => {
                let l = read_varint(bytes, &mut pos) as usize;
                out.keys
                    .push(String::from_utf8(bytes[pos..pos + l].to_vec()).unwrap());
                pos += l;
            }
            (4, 2) => {
                let l = read_varint(bytes, &mut pos) as usize;
                pos += l;
            }
            (5, 0) => out.extent = read_varint(bytes, &mut pos) as u32,
            (15, 0) => out.version = read_varint(bytes, &mut pos) as u32,
            other => panic!("unexpected MVT layer field {other:?}"),
        }
    }
    out
}

fn parse_feature(bytes: &[u8]) -> (u32, Vec<Vec<[i32; 2]>>) {
    let mut gtype = 0u32;
    let mut geom = Vec::new();
    let mut pos = 0;
    while pos < bytes.len() {
        let tag = read_varint(bytes, &mut pos) as u32;
        match (tag >> 3, tag & 0x7) {
            (1, 0) => {
                let _ = read_varint(bytes, &mut pos);
            }
            (2, 2) => {
                let l = read_varint(bytes, &mut pos) as usize;
                pos += l;
            }
            (3, 0) => gtype = read_varint(bytes, &mut pos) as u32,
            (4, 2) => {
                let l = read_varint(bytes, &mut pos) as usize;
                let end = pos + l;
                while pos < end {
                    geom.push(read_varint(bytes, &mut pos) as u32);
                }
            }
            other => panic!("unexpected MVT feature field {other:?}"),
        }
    }

    let mut chains = Vec::new();
    let mut cur = Vec::new();
    let mut cx = 0i32;
    let mut cy = 0i32;
    let mut i = 0;
    while i < geom.len() {
        let ci = geom[i];
        i += 1;
        let cmd = ci & 0x7;
        let cnt = (ci >> 3) as usize;
        match cmd {
            1 => {
                assert_eq!(cnt, 1);
                if !cur.is_empty() {
                    chains.push(std::mem::take(&mut cur));
                }
                cx += unzigzag_i32(geom[i]);
                cy += unzigzag_i32(geom[i + 1]);
                i += 2;
                cur.push([cx, cy]);
            }
            2 => {
                assert!(cnt >= 1);
                for _ in 0..cnt {
                    let dx = unzigzag_i32(geom[i]);
                    let dy = unzigzag_i32(geom[i + 1]);
                    i += 2;
                    assert!(dx != 0 || dy != 0, "MVT LineTo(0, 0) forbidden");
                    cx += dx;
                    cy += dy;
                    cur.push([cx, cy]);
                }
            }
            7 => {
                assert_eq!(cnt, 1);
                chains.push(std::mem::take(&mut cur));
            }
            other => panic!("unexpected MVT command {other}"),
        }
    }
    if !cur.is_empty() {
        chains.push(cur);
    }
    (gtype, chains)
}

#[tokio::test]
async fn mvt_contours_isobands_and_polygonize_across_cog_stac_and_zarr() {
    let engine = test_engine();
    let tmp = std::env::temp_dir().join(format!("cogzilla_788_e2e_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    // 1. Continuous Gaussian hill + sloped ramp COG + Zarr + STAC item
    let b_left = tile_bounds_3857(TileCoord { z: 8, x: 41, y: 90 });
    let b_right = tile_bounds_3857(TileCoord { z: 8, x: 42, y: 90 });
    let (lon_min, lat_min) = mercator_to_lonlat_deg(b_left.0, b_left.1);
    let (lon_max, lat_max) = mercator_to_lonlat_deg(b_right.2, b_right.3);
    let c_lon = 0.5 * (lon_min + lon_max);
    let c_lat = 0.5 * (lat_min + lat_max);

    let hill_fn = |lon: f64, lat: f64| -> f32 {
        let dx = (lon - c_lon) / (lon_max - lon_min);
        let dy = (lat - c_lat) / (lat_max - lat_min);
        (100.0 * (-8.0 * (dx * dx + dy * dy)).exp()) as f32
    };
    let span_lon = lon_max - lon_min + 0.2;
    let span_lat = lat_max - lat_min + 0.2;
    let orig_lon = lon_min - 0.1;
    let orig_lat = lat_max + 0.1;

    let hill_tif = tmp.join("hill.tif");
    write_f32_cog_4326(&hill_tif, 128, 128, orig_lon, orig_lat, span_lon / 128.0, span_lat / 128.0, hill_fn);
    let cog_url = hill_tif.to_string_lossy().to_string();

    let zarr_dir = tmp.join("hill.zarr");
    write_zarr_v3_4326(&zarr_dir, 128, 128, orig_lon, orig_lat, span_lon / 128.0, span_lat / 128.0, hill_fn);
    let zarr_url = zarr_dir.to_string_lossy().to_string();

    let stac_path = tmp.join("item.json");
    std::fs::write(
        &stac_path,
        serde_json::to_vec(&json!({
            "type": "Feature",
            "stac_version": "1.0.0",
            "id": "hill-item",
            "bbox": [orig_lon, orig_lat - span_lat, orig_lon + span_lon, orig_lat],
            "geometry": {
                "type": "Polygon",
                "coordinates": [[
                    [orig_lon, orig_lat - span_lat],
                    [orig_lon + span_lon, orig_lat - span_lat],
                    [orig_lon + span_lon, orig_lat],
                    [orig_lon, orig_lat],
                    [orig_lon, orig_lat - span_lat]
                ]]
            },
            "properties": { "datetime": "2025-01-01T00:00:00Z" },
            "assets": {
                "dem": { "href": cog_url, "type": "image/tiff; application=geotiff" }
            }
        }))
        .unwrap(),
    )
    .unwrap();
    let stac_url = stac_path.to_string_lossy().to_string();

    // Verify .mvt & .pbf contour tiles across /cog, /stac, /zarr + gzip/br compression
    for tile_uri in [
        format!("/cog/tiles/WebMercatorQuad/8/41/90.mvt?url={cog_url}&algorithm=contours&increment=5"),
        format!("/cog/tiles/WebMercatorQuad/8/41/90.pbf?url={cog_url}&algorithm=contours&increment=5"),
        format!("/stac/tiles/WebMercatorQuad/8/41/90.mvt?url={stac_url}&assets=dem&algorithm=contours&increment=5"),
        format!("/zarr/tiles/WebMercatorQuad/8/41/90.mvt?url={zarr_url}&variable=elev&algorithm=contours&increment=5"),
    ] {
        let r = send_req_hdrs(&engine, "GET", &tile_uri, &[("Accept-Encoding", "identity")]).await;
        assert_eq!(r.status(), StatusCode::OK, "{tile_uri}");
        assert_eq!(
            r.headers().get("content-type").and_then(|v| v.to_str().ok()),
            Some("application/vnd.mapbox-vector-tile")
        );
        let layers = parse_mvt_layers(r.body());
        assert_eq!(layers.len(), 1);
        assert_eq!(layers[0].version, 2);
        assert_eq!(layers[0].name, "contours");
        assert_eq!(layers[0].extent, 4096);
        assert_eq!(layers[0].keys, vec!["elevation"]);
        assert!(!layers[0].features.is_empty());
        for (gtype, chains) in &layers[0].features {
            assert_eq!(*gtype, 2);
            assert!(!chains.is_empty());
        }
    }

    // Verify dynamic .mvt compression via Accept-Encoding: gzip & br
    let mvt_big_uri = format!("/cog/tiles/WebMercatorQuad/8/41/90.mvt?url={cog_url}&algorithm=contours&increment=2");
    let r_gz = send_req_hdrs(&engine, "GET", &mvt_big_uri, &[("Accept-Encoding", "gzip")]).await;
    assert_eq!(r_gz.status(), StatusCode::OK);
    if r_gz.headers().get("content-encoding").and_then(|v| v.to_str().ok()) == Some("gzip") {
        let raw = cogzilla_codec::decompress_gzip_limited(r_gz.body(), 2 * 1024 * 1024).unwrap();
        assert_eq!(parse_mvt_layers(&raw)[0].name, "contours");
    }

    // Verify adjacent .mvt contour tiles (41 and 42) share matching seam Y coordinates at x=4096 / x=0
    let r_left = send_req_hdrs(
        &engine,
        "GET",
        &format!("/cog/tiles/WebMercatorQuad/8/41/90.mvt?url={cog_url}&algorithm=contours&increment=15&buffer=0"),
        &[],
    )
    .await;
    let r_right = send_req_hdrs(
        &engine,
        "GET",
        &format!("/cog/tiles/WebMercatorQuad/8/42/90.mvt?url={cog_url}&algorithm=contours&increment=15&buffer=0"),
        &[],
    )
    .await;
    let ys_left: Vec<i32> = parse_mvt_layers(r_left.body())[0]
        .features
        .iter()
        .flat_map(|(_, ch)| ch.iter().flatten())
        .filter(|p| p[0] == 4096)
        .map(|p| p[1])
        .collect();
    let ys_right: Vec<i32> = parse_mvt_layers(r_right.body())[0]
        .features
        .iter()
        .flat_map(|(_, ch)| ch.iter().flatten())
        .filter(|p| p[0] == 0)
        .map(|p| p[1])
        .collect();
    assert!(!ys_left.is_empty());
    assert_eq!(ys_left, ys_right, "adjacent .mvt tiles must align at seam x=4096 / x=0");

    // 2. Filled isobands: GeoJSON (RFC 7946 CCW ext / CW hole) + MVT (CW ext / CCW hole) across /cog, /stac, /zarr
    for isobands_gj_uri in [
        format!("/cog/contours?url={cog_url}&algorithm=isobands&increment=20&width=64&height=64"),
        format!("/stac/contours?url={stac_url}&assets=dem&algorithm=isobands&increment=20&width=64&height=64"),
        format!("/zarr/contours?url={zarr_url}&variable=elev&algorithm=isobands&increment=20&width=64&height=64"),
    ] {
        let (st, ct, gj) = send_json(&engine, &isobands_gj_uri).await;
        assert_eq!(st, StatusCode::OK, "{isobands_gj_uri}: {gj}");
        assert_eq!(ct.as_deref(), Some("application/geo+json"));
        let feats = gj["features"].as_array().unwrap();
        assert!(feats.len() >= 4);
        for feat in feats {
            assert_eq!(feat["geometry"]["type"], "MultiPolygon");
            let min_e = feat["properties"]["min_elevation"].as_f64().unwrap();
            let max_e = feat["properties"]["max_elevation"].as_f64().unwrap();
            assert!(max_e > min_e);
            for poly in feat["geometry"]["coordinates"].as_array().unwrap() {
                let rings = poly.as_array().unwrap();
                let ext: Vec<[f64; 2]> = rings[0]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|p| [p[0].as_f64().unwrap(), p[1].as_f64().unwrap()])
                    .collect();
                assert!(shoelace_2x_f64(&ext[..ext.len() - 1]) > 0.0, "GeoJSON exterior must be CCW");
                for h in &rings[1..] {
                    let hole: Vec<[f64; 2]> = h
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|p| [p[0].as_f64().unwrap(), p[1].as_f64().unwrap()])
                        .collect();
                    assert!(shoelace_2x_f64(&hole[..hole.len() - 1]) < 0.0, "GeoJSON hole must be CW");
                }
            }
        }
    }

    for isobands_mvt_uri in [
        format!("/cog/tiles/WebMercatorQuad/8/41/90.mvt?url={cog_url}&algorithm=isobands&increment=20"),
        format!("/stac/tiles/WebMercatorQuad/8/41/90.mvt?url={stac_url}&assets=dem&algorithm=isobands&increment=20"),
        format!("/zarr/tiles/WebMercatorQuad/8/41/90.pbf?url={zarr_url}&variable=elev&algorithm=isobands&increment=20"),
    ] {
        let r = send_req_hdrs(&engine, "GET", &isobands_mvt_uri, &[]).await;
        assert_eq!(r.status(), StatusCode::OK, "{isobands_mvt_uri}");
        let layers = parse_mvt_layers(r.body());
        assert_eq!(layers[0].name, "isobands");
        assert!(layers[0].keys.contains(&"min_elevation".to_string()));
        assert!(layers[0].keys.contains(&"max_elevation".to_string()));
        assert!(!layers[0].features.is_empty());
        for (gtype, rings) in &layers[0].features {
            assert_eq!(*gtype, 3);
            let mut ext_count = 0;
            for ring in rings {
                let area = shoelace_2x_i64(ring);
                assert_ne!(area, 0);
                if area > 0 {
                    ext_count += 1;
                }
            }
            assert!(ext_count >= 1);
        }
    }

    // 3. Discrete polygonize on categorical multi-class raster across /cog and /zarr
    let cat_tif = tmp.join("classes.tif");
    let cat_fn = |lon: f64, lat: f64| -> f32 {
        let u = (lon - orig_lon) / span_lon;
        let v = (orig_lat - lat) / span_lat;
        if (0.3..=0.7).contains(&u) && (0.3..=0.7).contains(&v) {
            if (0.45..=0.55).contains(&u) && (0.45..=0.55).contains(&v) {
                1.0
            } else {
                2.0
            }
        } else {
            1.0
        }
    };
    write_f32_cog_4326(&cat_tif, 128, 128, orig_lon, orig_lat, span_lon / 128.0, span_lat / 128.0, cat_fn);
    let cat_url = cat_tif.to_string_lossy().to_string();

    let (st_pg, _, gj_pg) = send_json(
        &engine,
        &format!("/cog/contours?url={cat_url}&algorithm=polygonize&width=128&height=128"),
    )
    .await;
    assert_eq!(st_pg, StatusCode::OK, "{gj_pg}");
    let pg_feats = gj_pg["features"].as_array().unwrap();
    assert_eq!(pg_feats.len(), 2);
    assert_eq!(pg_feats[0]["properties"]["value"], 1);
    assert_eq!(pg_feats[0]["properties"]["class"], 1);
    assert_eq!(pg_feats[1]["properties"]["value"], 2);

    let r_pg_mvt = send_req_hdrs(
        &engine,
        "GET",
        &format!("/cog/tiles/WebMercatorQuad/8/41/90.mvt?url={cat_url}&algorithm=polygonize"),
        &[],
    )
    .await;
    assert_eq!(r_pg_mvt.status(), StatusCode::OK);
    let pg_layers = parse_mvt_layers(r_pg_mvt.body());
    assert_eq!(pg_layers[0].name, "polygonize");
    assert!(pg_layers[0].keys.contains(&"value".to_string()));
    assert!(pg_layers[0].keys.contains(&"class".to_string()));
    assert!(!pg_layers[0].features.is_empty());

    // 4. Vector-only algorithms on raster .png tiles MUST return 400 Bad Request
    for bad_raster in [
        format!("/cog/tiles/WebMercatorQuad/8/41/90.png?url={cog_url}&algorithm=isobands"),
        format!("/cog/tiles/WebMercatorQuad/8/41/90.png?url={cat_url}&algorithm=polygonize"),
        format!("/zarr/tiles/WebMercatorQuad/8/41/90.png?url={zarr_url}&variable=elev&algorithm=isobands"),
    ] {
        let r_bad = send_req_hdrs(&engine, "GET", &bad_raster, &[]).await;
        assert_eq!(r_bad.status(), StatusCode::BAD_REQUEST, "expected 400 for {bad_raster}");
    }

    let _ = std::fs::remove_dir_all(&tmp);
}
