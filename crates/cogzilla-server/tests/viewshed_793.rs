//! End-to-end integration tests for real-time geodesic viewshed (`POST /*/viewshed`, #793)
//! across `/cog`, `/stac`, `/mosaicjson`, `/mosaic`, `/zarr`, and `/pmtiles`:
//! - Analytical sphere curvature & atmospheric refraction (`k = 0.13` / `1 - k = 0.87`)
//! - Ridge occlusion, `agl_deficit` (`min_agl`), `horizon_angle`, and azimuthal sector filtering
//! - Output formats: `.png`, `.webp`, `.tif`, `.npy` (Uint8/Float32), `.geojson` (closed RFC 7946 Polygon/MultiPolygon with CCW exterior & CW holes)
//! - OOB `404`, PMTiles sparse hole `204`, observer-on-NaN `400` + override, `max_radius_m` 200 km DoS cap `400`, `405 Allow: POST`.

use std::path::Path;
use std::sync::Arc;

use bytes::Bytes;
use cogzilla_codec::{ImageFormatHint, decode_image};
use cogzilla_kernel::encode_terrain_pixel;
use cogzilla_kernel::png_fast::{encode_filtered_png, filter_sub_rgb_row};
use cogzilla_raster::{DemAlgorithm, ring_signed_area};
use cogzilla_pmtiles::{PmTilesBuilder, TileType};
use cogzilla_proj::{TileCoord, mercator_to_lonlat_deg, tile_bounds_3857};
use cogzilla_server::catalog::tile_to_quadkey;
use cogzilla_server::engine::TileEngine;
use cogzilla_server::http::handle_request;
use http_body_util::{BodyExt, Full};
use hyper::{Request, StatusCode};
use serde_json::{Value, json};

fn test_engine() -> Arc<TileEngine> {
    Arc::new(TileEngine::new(64 * 1024 * 1024))
}

async fn send_req(
    engine: &Arc<TileEngine>,
    method: &str,
    uri: &str,
    body: Option<&Value>,
) -> (StatusCode, Option<String>, Option<String>, Bytes) {
    let payload = body
        .map(|v| Bytes::from(serde_json::to_vec(v).unwrap()))
        .unwrap_or_default();
    let mut builder = Request::builder().method(method).uri(uri);
    if body.is_some() {
        builder = builder.header("content-type", "application/json");
    }
    let req = builder.body(Full::new(payload)).unwrap();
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
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, ct, allow, bytes)
}

/// Write an uncompressed tiled Float32 EPSG:4326 GeoTIFF.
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
    let scale_off = if num_tiles == 1 {
        extra_start
    } else {
        counts_off + (num_tiles as u32) * 4
    };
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
    push_tag(
        &mut out,
        324,
        4,
        num_tiles as u32,
        if num_tiles == 1 { tile_offsets[0] } else { offsets_off },
    );
    push_tag(
        &mut out,
        325,
        4,
        num_tiles as u32,
        if num_tiles == 1 { tile_counts[0] } else { counts_off },
    );
    push_tag(&mut out, 339, 3, 1, 3);
    push_tag(&mut out, 33550, 12, 3, scale_off);
    push_tag(&mut out, 33922, 12, 6, tie_off);
    push_tag(&mut out, 34735, 3, 16, geokey_off);
    out.extend_from_slice(&0u32.to_le_bytes());

    if num_tiles > 1 {
        for o in tile_offsets {
            out.extend_from_slice(&o.to_le_bytes());
        }
        for c in tile_counts {
            out.extend_from_slice(&c.to_le_bytes());
        }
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

/// Write a minimal Zarr v3 Float32 store in EPSG:4326.
#[allow(clippy::too_many_arguments)]
fn write_zarr_v3_4326(
    dir: &Path,
    var: &str,
    w: u32,
    h: u32,
    origin_lon: f64,
    origin_lat: f64,
    dx: f64,
    dy: f64,
    val_at: impl Fn(f64, f64) -> f32,
) {
    let arr_dir = dir.join(var);
    std::fs::create_dir_all(arr_dir.join("c/0")).unwrap();
    let root_meta = json!({ "zarr_format": 3, "node_type": "group", "attributes": {} });
    std::fs::write(dir.join("zarr.json"), serde_json::to_vec_pretty(&root_meta).unwrap()).unwrap();

    let arr_meta = json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [h, w],
        "data_type": "float32",
        "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [h, w] } },
        "chunk_key_encoding": { "name": "default" },
        "fill_value": "NaN",
        "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
        "attributes": {
            "_ARRAY_DIMENSIONS": ["y", "x"],
            "crs": "EPSG:4326",
            "transform": [dx, 0.0, origin_lon, 0.0, -dy, origin_lat]
        }
    });
    std::fs::write(arr_dir.join("zarr.json"), serde_json::to_vec_pretty(&arr_meta).unwrap()).unwrap();

    let mut raw = Vec::with_capacity((w * h * 4) as usize);
    for r in 0..h {
        let lat = origin_lat - (r as f64 + 0.5) * dy;
        for c in 0..w {
            let lon = origin_lon + (c as f64 + 0.5) * dx;
            raw.extend_from_slice(&val_at(lon, lat).to_le_bytes());
        }
    }
    std::fs::write(arr_dir.join("c/0/0"), raw).unwrap();

    for (ax, len, start, step, unit) in [
        ("x", w, origin_lon + 0.5 * dx, dx, "degrees_east"),
        ("y", h, origin_lat - 0.5 * dy, -dy, "degrees_north"),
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
        std::fs::write(ax_dir.join("zarr.json"), serde_json::to_vec_pretty(&ax_meta).unwrap()).unwrap();
        let mut ax_raw = Vec::with_capacity((len as usize) * 8);
        for i in 0..len {
            ax_raw.extend_from_slice(&(start + (i as f64) * step).to_le_bytes());
        }
        std::fs::write(ax_dir.join("c/0"), ax_raw).unwrap();
    }
}

fn parse_npy_u8(bytes: &[u8]) -> (Vec<usize>, Vec<u8>) {
    assert_eq!(&bytes[..6], b"\x93NUMPY");
    let hdr_len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
    let hdr = std::str::from_utf8(&bytes[10..10 + hdr_len]).unwrap();
    assert!(hdr.contains("'|u1'") || hdr.contains("'u1'"), "hdr={hdr}");
    let shape_start = hdr.find('(').unwrap() + 1;
    let shape_end = hdr[shape_start..].find(')').unwrap() + shape_start;
    let shape: Vec<usize> = hdr[shape_start..shape_end]
        .split(',')
        .filter_map(|s| s.trim().parse::<usize>().ok())
        .collect();
    (shape, bytes[10 + hdr_len..].to_vec())
}

fn parse_npy_f32(bytes: &[u8]) -> (Vec<usize>, Vec<f32>) {
    assert_eq!(&bytes[..6], b"\x93NUMPY");
    let hdr_len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
    let hdr = std::str::from_utf8(&bytes[10..10 + hdr_len]).unwrap();
    assert!(hdr.contains("'<f4'"), "hdr={hdr}");
    let shape_start = hdr.find('(').unwrap() + 1;
    let shape_end = hdr[shape_start..].find(')').unwrap() + shape_start;
    let shape: Vec<usize> = hdr[shape_start..shape_end]
        .split(',')
        .filter_map(|s| s.trim().parse::<usize>().ok())
        .collect();
    let vals: Vec<f32> = bytes[10 + hdr_len..]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    (shape, vals)
}

#[tokio::test]
async fn cog_viewshed_formats_modes_sectors_and_error_guards() {
    let engine = test_engine();
    let tmp = std::env::temp_dir().join(format!(
        "cogzilla_viewshed_{}_{:?}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&tmp).unwrap();

    // DEM centered at (-122.0, 47.0), spanning [-122.2, -121.8] x [46.85, 47.15]:
    // Flat 100 m base with an east-side N-S ridge at lon in [-121.95, -121.93] rising to 220 m,
    // plus a single NaN pit on the west side at (-122.10, 47.00) to test NaN-on-observer 400.
    let dem_tif = tmp.join("terrain.tif");
    write_f32_cog_4326(
        &dem_tif,
        128,
        128,
        -122.2,
        47.15,
        0.4 / 128.0,
        0.3 / 128.0,
        |lon, lat| {
            if (lon - (-122.10)).abs() < 0.004 && (lat - 47.00).abs() < 0.004 {
                f32::NAN
            } else if (-121.95..=-121.93).contains(&lon) {
                220.0
            } else {
                100.0
            }
        },
    );
    let url = dem_tif.to_string_lossy().to_string();

    let body = json!({
        "observer": [-122.0, 47.0],
        "observer_height_m": 10.0,
        "target_height_m": 2.0,
        "max_radius_m": 10000.0,
        "refraction_k": 0.13,
        "mode": "binary"
    });

    // 1. PNG, WebP, GeoTIFF, NumPy, GeoJSON format roundtrips
    for (ext, expected_ct, magic) in [
        ("png", "image/png", &b"\x89PNG"[..]),
        ("webp", "image/webp", &b"RIFF"[..]),
        ("tif", "image/tiff; application=geotiff", &b"II\x2a\x00"[..]),
        ("npy", "application/x-binary", &b"\x93NUMPY"[..]),
    ] {
        let (st, ct, _, bytes) = send_req(
            &engine,
            "POST",
            &format!("/cog/viewshed.{ext}?url={url}&max_size=65"),
            Some(&body),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "ext={ext}");
        assert_eq!(ct.as_deref(), Some(expected_ct));
        assert!(bytes.starts_with(magic), "bad magic for {ext}");
        if ext == "png" {
            let decoded = decode_image(&bytes, ImageFormatHint::Png).unwrap();
            assert_eq!((decoded.width, decoded.height), (65, 65));
        }
        if ext == "npy" {
            let (shape, arr) = parse_npy_u8(&bytes);
            assert_eq!(shape, vec![2, 65, 65]);
            // Center pixel (observer) is visible (1)
            assert_eq!(arr[32 * 65 + 32], 1);
            // West side is unobstructed (1), far east behind ridge is occluded (0)
            assert_eq!(arr[32 * 65 + 16], 1);
            assert_eq!(arr[32 * 65 + 58], 0);
        }
    }

    // 2. GeoJSON polygonization: closed RFC 7946 Polygon/MultiPolygon with CCW exterior
    let (st_gj, ct_gj, _, bytes_gj) = send_req(
        &engine,
        "POST",
        &format!("/cog/viewshed.geojson?url={url}&max_size=65"),
        Some(&body),
    )
    .await;
    assert_eq!(st_gj, StatusCode::OK);
    assert_eq!(ct_gj.as_deref(), Some("application/geo+json"));
    let fc: Value = serde_json::from_slice(&bytes_gj).unwrap();
    assert_eq!(fc["type"], "FeatureCollection");
    let feat = &fc["features"][0];
    let gtype = feat["geometry"]["type"].as_str().unwrap();
    assert!(gtype == "Polygon" || gtype == "MultiPolygon", "gtype={gtype}");
    let first_poly_ext: Vec<[f64; 2]> = if gtype == "Polygon" {
        serde_json::from_value(feat["geometry"]["coordinates"][0].clone()).unwrap()
    } else {
        serde_json::from_value(feat["geometry"]["coordinates"][0][0].clone()).unwrap()
    };
    assert_eq!(first_poly_ext.first(), first_poly_ext.last(), "ring must close");
    assert!(ring_signed_area(&first_poly_ext) > 0.0, "exterior ring must be CCW");

    // 3. agl_deficit (min_agl) & horizon_angle modes
    let body_agl = json!({
        "observer": [-122.0, 47.0],
        "observer_height_m": 10.0,
        "target_height_m": 2.0,
        "max_radius_m": 10000.0,
        "mode": "agl_deficit"
    });
    let (st_agl, _, _, bytes_agl) = send_req(
        &engine,
        "POST",
        &format!("/cog/viewshed.npy?url={url}&max_size=65"),
        Some(&body_agl),
    )
    .await;
    assert_eq!(st_agl, StatusCode::OK);
    let (shape_agl, arr_agl) = parse_npy_f32(&bytes_agl);
    assert_eq!(shape_agl, vec![2, 65, 65]);
    assert_eq!(arr_agl[32 * 65 + 32], 0.0);
    assert!(arr_agl[32 * 65 + 58] > 50.0, "deficit behind ridge={}", arr_agl[32 * 65 + 58]);

    let body_hor = json!({
        "observer": [-122.0, 47.0],
        "observer_height_m": 10.0,
        "max_radius_m": 10000.0,
        "mode": "horizon_angle"
    });
    let (st_hor, _, _, bytes_hor) = send_req(
        &engine,
        "POST",
        &format!("/cog/viewshed.npy?url={url}&max_size=65&return_mask=false"),
        Some(&body_hor),
    )
    .await;
    assert_eq!(st_hor, StatusCode::OK);
    let (_, arr_hor) = parse_npy_f32(&bytes_hor);
    assert!(arr_hor[32 * 65 + 58] > 0.5, "ridge horizon angle={}", arr_hor[32 * 65 + 58]);

    // 4. Azimuthal sector filtering [330, 30] wraps across North
    let body_az = json!({
        "observer": [-122.0, 47.0],
        "observer_height_m": 10.0,
        "max_radius_m": 10000.0,
        "azimuth_range": [330, 30]
    });
    let (st_az, _, _, bytes_az) = send_req(
        &engine,
        "POST",
        &format!("/cog/viewshed.npy?url={url}&max_size=65"),
        Some(&body_az),
    )
    .await;
    assert_eq!(st_az, StatusCode::OK);
    let (_, arr_az) = parse_npy_u8(&bytes_az);
    // North cell (row=16, col=32) is visible & valid; South cell (row=48, col=32) is masked out (mask=0)
    assert_eq!(arr_az[16 * 65 + 32], 1);
    assert_eq!(arr_az[65 * 65 + 48 * 65 + 32], 0, "south cell outside sector must have mask=0");

    // 5. OOB observer -> 404, observer on NaN -> 400 (recovers with observer_elevation_m), >200 km -> 400, GET -> 405
    let (st_oob, _, _, _) = send_req(
        &engine,
        "POST",
        &format!("/cog/viewshed.png?url={url}"),
        Some(&json!({ "observer": [0.0, 0.0] })),
    )
    .await;
    assert_eq!(st_oob, StatusCode::NOT_FOUND);

    let (st_nan, _, _, _) = send_req(
        &engine,
        "POST",
        &format!("/cog/viewshed.png?url={url}&max_size=33"),
        Some(&json!({ "observer": [-122.10, 47.00], "max_radius_m": 5000.0 })),
    )
    .await;
    assert_eq!(st_nan, StatusCode::BAD_REQUEST);

    let (st_nan_ovr, _, _, _) = send_req(
        &engine,
        "POST",
        &format!("/cog/viewshed.png?url={url}&max_size=33"),
        Some(&json!({
            "observer": [-122.10, 47.00],
            "observer_elevation_m": 120.0,
            "max_radius_m": 5000.0
        })),
    )
    .await;
    assert_eq!(st_nan_ovr, StatusCode::OK);

    let (st_dos, _, _, _) = send_req(
        &engine,
        "POST",
        &format!("/cog/viewshed.png?url={url}"),
        Some(&json!({ "observer": [-122.0, 47.0], "max_radius_m": 250000.0 })),
    )
    .await;
    assert_eq!(st_dos, StatusCode::BAD_REQUEST);

    let (st_405, _, allow, _) =
        send_req(&engine, "GET", &format!("/cog/viewshed?url={url}"), None).await;
    assert_eq!(st_405, StatusCode::METHOD_NOT_ALLOWED);
    assert_eq!(allow.as_deref(), Some("POST"));

    let _ = std::fs::remove_dir_all(&tmp);
}

#[tokio::test]
async fn viewshed_works_across_stac_mosaicjson_mosaic_zarr_and_pmtiles() {
    let engine = test_engine();
    let tmp = std::env::temp_dir().join(format!(
        "cogzilla_viewshed_families_{}_{:?}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&tmp).unwrap();

    // Shared flat 100 m DEM covering [-122.2, -121.8] x [46.85, 47.15]
    let dem_tif = tmp.join("dem.tif");
    write_f32_cog_4326(&dem_tif, 64, 64, -122.2, 47.15, 0.4 / 64.0, 0.3 / 64.0, |_, _| 100.0);
    let cog_url = dem_tif.to_string_lossy().to_string();
    let body = json!({
        "observer": [-122.0, 47.0],
        "observer_height_m": 10.0,
        "max_radius_m": 5000.0,
        "mode": "binary"
    });

    // 1. STAC
    let stac_path = tmp.join("item.json");
    std::fs::write(
        &stac_path,
        json!({
            "type": "Feature",
            "stac_version": "1.0.0",
            "id": "dem",
            "bbox": [-122.2, 46.85, -121.8, 47.15],
            "geometry": { "type": "Polygon", "coordinates": [[[-122.2, 46.85], [-121.8, 46.85], [-121.8, 47.15], [-122.2, 47.15], [-122.2, 46.85]]] },
            "properties": { "datetime": "2024-01-01T00:00:00Z" },
            "assets": { "dem": { "href": cog_url, "type": "image/tiff; application=geotiff" } }
        })
        .to_string(),
    )
    .unwrap();
    let stac_url = stac_path.to_string_lossy().to_string();
    let (st_stac, ct_stac, _, b_stac) = send_req(
        &engine,
        "POST",
        &format!("/stac/viewshed.geojson?url={stac_url}&assets=dem&max_size=33"),
        Some(&body),
    )
    .await;
    assert_eq!(
        st_stac,
        StatusCode::OK,
        "stac failed: {}",
        String::from_utf8_lossy(&b_stac)
    );
    assert_eq!(ct_stac.as_deref(), Some("application/geo+json"));
    let fc: Value = serde_json::from_slice(&b_stac).unwrap();
    assert!(!fc["features"].as_array().unwrap().is_empty());

    // 2. MosaicJSON & /mosaic/viewshed
    let mj_path = tmp.join("dem.mosaic.json");
    let mut mj_tiles = serde_json::Map::new();
    for tx in 81..=83u32 {
        for ty in 179..=182u32 {
            mj_tiles.insert(tile_to_quadkey(9, tx, ty), json!([cog_url.clone()]));
        }
    }
    std::fs::write(
        &mj_path,
        json!({
            "mosaicjson": "0.0.3",
            "minzoom": 6,
            "maxzoom": 12,
            "quadkey_zoom": 9,
            "bounds": [-122.2, 46.85, -121.8, 47.15],
            "tiles": Value::Object(mj_tiles)
        })
        .to_string(),
    )
    .unwrap();
    let mj_url = mj_path.to_string_lossy().to_string();
    let (st_mj, _, _, b_mj) = send_req(
        &engine,
        "POST",
        &format!("/mosaicjson/viewshed.tif?url={mj_url}&max_size=33"),
        Some(&body),
    )
    .await;
    assert_eq!(st_mj, StatusCode::OK);
    assert!(b_mj.starts_with(b"II\x2a\x00"));

    let (st_m, _, _, b_m) = send_req(
        &engine,
        "POST",
        &format!("/mosaic/viewshed.png?url={cog_url}&max_size=33"),
        Some(&body),
    )
    .await;
    assert_eq!(st_m, StatusCode::OK);
    assert!(b_m.starts_with(b"\x89PNG"));

    // 3. Zarr v3
    let zarr_dir = tmp.join("dem.zarr");
    write_zarr_v3_4326(&zarr_dir, "elev", 64, 64, -122.2, 47.15, 0.4 / 64.0, 0.3 / 64.0, |_, _| 100.0);
    let z_url = zarr_dir.to_string_lossy().to_string();
    let (st_z, _, _, b_z) = send_req(
        &engine,
        "POST",
        &format!("/zarr/viewshed.npy?url={z_url}&variable=elev&max_size=33"),
        Some(&body),
    )
    .await;
    assert_eq!(st_z, StatusCode::OK);
    let (z_shape, z_vals) = parse_npy_u8(&b_z);
    assert_eq!(z_shape, vec![2, 33, 33]);
    assert_eq!(z_vals[16 * 33 + 16], 1);

    // 4. PMTiles (Terrarium): populated tile works; sparse hole at observer returns 204
    let z = 10u8;
    let tc = TileCoord { z, x: 164, y: 360 };
    let (tb0, tb1, tb2, tb3) = tile_bounds_3857(tc);
    let (w, s) = mercator_to_lonlat_deg(tb0, tb1);
    let (e, n) = mercator_to_lonlat_deg(tb2, tb3);
    let obs_lon = 0.5 * (w + e);
    let obs_lat = 0.5 * (s + n);

    let [tr, tg, tb_px] = encode_terrain_pixel(DemAlgorithm::Terrarium, 200.0_f32);
    let row_rgb: Vec<u8> = [tr, tg, tb_px].repeat(256);
    let mut filtered = vec![0u8; 256 * (1 + 256 * 3)];
    for r in 0..256 {
        let stride = 1 + 256 * 3;
        filter_sub_rgb_row(&row_rgb, &mut filtered[r * stride..(r + 1) * stride]);
    }
    let tile_png = encode_filtered_png(256, 256, 2, &filtered).to_vec();

    let mut pm_builder = PmTilesBuilder::new(TileType::Png)
        .with_metadata(json!({ "name": "dem", "encoding": "terrarium" }));
    pm_builder.add_tile(z, 164, 360, tile_png.clone()).unwrap();
    // Anchor right-side tile so (z, 165, 360) is an interior sparse hole within archive bounds!
    pm_builder.add_tile(z, 166, 360, tile_png).unwrap();
    let pm_path = tmp.join("dem.pmtiles");
    std::fs::write(&pm_path, pm_builder.build().unwrap()).unwrap();
    let pm_url = pm_path.to_string_lossy().to_string();

    let (st_pm, _, _, b_pm) = send_req(
        &engine,
        "POST",
        &format!("/pmtiles/viewshed.png?url={pm_url}&max_size=33"),
        Some(&json!({ "observer": [obs_lon, obs_lat], "observer_height_m": 10.0, "max_radius_m": 3000.0 })),
    )
    .await;
    assert_eq!(st_pm, StatusCode::OK);
    assert!(b_pm.starts_with(b"\x89PNG"));

    // Sparse tile hole inside archive bounds -> 204 No Content
    let hole_tc = TileCoord { z, x: 165, y: 360 };
    let (htb0, htb1, htb2, htb3) = tile_bounds_3857(hole_tc);
    let (hw, hs) = mercator_to_lonlat_deg(htb0, htb1);
    let (he, hn) = mercator_to_lonlat_deg(htb2, htb3);
    let (st_hole, _, _, _) = send_req(
        &engine,
        "POST",
        &format!("/pmtiles/viewshed.png?url={pm_url}&max_size=33"),
        Some(&json!({ "observer": [0.5 * (hw + he), 0.5 * (hs + hn)], "max_radius_m": 3000.0 })),
    )
    .await;
    assert_eq!(st_hole, StatusCode::NO_CONTENT);

    // 405 Method Not Allowed on GET /*/viewshed across all families
    for path in ["/cog/viewshed", "/stac/viewshed", "/mosaicjson/viewshed", "/mosaic/viewshed", "/zarr/viewshed", "/pmtiles/viewshed"] {
        let (st, _, allow, _) = send_req(&engine, "GET", &format!("{path}?url={cog_url}"), None).await;
        assert_eq!(st, StatusCode::METHOD_NOT_ALLOWED, "{path}");
        assert_eq!(allow.as_deref(), Some("POST"), "{path}");
    }

    let _ = std::fs::remove_dir_all(&tmp);
}
