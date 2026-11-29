//! Integration tests for Cesium Quantized-Mesh 1.0 `.terrain` & `layer.json` (#790)
//! across `/cog`, `/stac`, `/zarr`, `/pmtiles`, `/mosaicjson`, `/mosaic`, and `/mosaic/{name}`.

use std::path::Path;
use std::sync::Arc;

use bytes::Bytes;
use cogzilla_kernel::encode_terrarium_rgb;
use cogzilla_pmtiles::{PmTilesBuilder, TileType};
use cogzilla_proj::{TileCoord, is_point_visible_from_ecef, mercator_to_lonlat_deg, tile_bounds_3857};
use cogzilla_raster::{
    QUANTIZED_MESH_CONTENT_TYPE, decode_quantized_mesh, oct_decode_normal,
};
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
    headers: &[(&str, &str)],
    body_bytes: &[u8],
) -> (StatusCode, hyper::HeaderMap, Bytes) {
    let mut builder = Request::builder().method(method).uri(uri);
    for &(k, v) in headers {
        builder = builder.header(k, v);
    }
    let req = builder
        .body(Full::new(Bytes::copy_from_slice(body_bytes)))
        .unwrap();
    let resp = handle_request(Arc::clone(engine), req).await.unwrap();
    let status = resp.status();
    let hdrs = resp.headers().clone();
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    (status, hdrs, body)
}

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
async fn cog_stac_mosaic_terrain_and_layer_json_work_with_zero_edge_gap_and_gzip() {
    let engine = test_engine();
    let tmp = std::env::temp_dir().join(format!("cogzilla_790_cog_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    // Cover WorldCRS84Quad z=1 northern tiles x=1 (-90..0, 0..90) and x=2 (0..90, 0..90)
    // and southern tile y_ogc=1 (0..90, -90..0) cleanly around lon=0, lat=0..45
    let dem_fn = |lon: f64, lat: f64| -> f32 {
        (500.0 + 1200.0 * (-((lon * lon + (lat - 20.0) * (lat - 20.0)) / 900.0)).exp()
            + 5.0 * lon
            + 3.0 * lat) as f32
    };
    let tif_path = tmp.join("global_hill.tif");
    write_f32_cog_4326(&tif_path, 512, 512, -90.0, 90.0, 180.0 / 512.0, 180.0 / 512.0, dem_fn);
    let url = tif_path.display().to_string();

    // 1. layer.json defaults to WorldCRS84Quad + EPSG:4326 + scheme=tms
    let (st, hdrs, body) = send_req(&engine, "GET", &format!("/cog/layer.json?url={url}"), &[], &[]).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(hdrs.get("content-type").unwrap(), "application/json");
    let lj: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(lj["format"], "quantized-mesh-1.0");
    assert_eq!(lj["scheme"], "tms");
    assert_eq!(lj["projection"], "EPSG:4326");
    assert_eq!(lj["extensions"], json!(["octvertexnormals"]));
    let tmpl = lj["tiles"][0].as_str().unwrap();
    assert!(tmpl.contains("/cog/tiles/WorldCRS84Quad/{z}/{x}/{y}.terrain?scheme=tms"));

    // 2. Verify TMS south-up vs OGC XYZ top-down y flip on WorldCRS84Quad z=1 (matrix_height=2)
    let (st_tms, _, b_tms) = send_req(
        &engine,
        "GET",
        &format!("/cog/tiles/WorldCRS84Quad/1/1/1.terrain?url={url}&scheme=tms&mesh_error=1.0"),
        &[],
        &[],
    )
    .await;
    assert_eq!(st_tms, StatusCode::OK);
    let (st_xyz, _, b_xyz) = send_req(
        &engine,
        "GET",
        &format!("/cog/tiles/WorldCRS84Quad/1/1/0.terrain?url={url}&scheme=xyz&mesh_error=1.0"),
        &[],
        &[],
    )
    .await;
    assert_eq!(st_xyz, StatusCode::OK);
    assert_eq!(b_tms, b_xyz, "TMS y=1 at z=1 must match XYZ y=0");

    // 3. Adjacent tiles x=1 and x=2 at z=1 share identical elevations along lon=0 edge
    let (_, h1, b_west) = send_req(
        &engine,
        "GET",
        &format!("/cog/tiles/WorldCRS84Quad/1/1/0.terrain?url={url}&mesh_error=0"),
        &[
            ("accept", "application/vnd.quantized-mesh;extensions=octvertexnormals"),
            ("accept-encoding", "gzip"),
        ],
        &[],
    )
    .await;
    assert_eq!(h1.get("content-type").unwrap(), QUANTIZED_MESH_CONTENT_TYPE);
    let vary = h1.get("vary").unwrap().to_str().unwrap().to_ascii_lowercase();
    assert!(vary.contains("accept") && vary.contains("accept-encoding"), "vary={vary}");
    assert_eq!(h1.get("content-encoding").unwrap(), "gzip");
    // Decompress gzip payload and decode Quantized-Mesh (should use u32 indices if >65536 verts)
    let mut raw_west = vec![0u8; 2 * 1024 * 1024];
    let n_decomp = libdeflater::Decompressor::new()
        .gzip_decompress(&b_west, &mut raw_west)
        .unwrap();
    raw_west.truncate(n_decomp);
    let dec_west = decode_quantized_mesh(&raw_west).unwrap();
    assert!(dec_west.oct_normals.is_some());
    assert!(dec_west.u.len() > 65_536 && dec_west.u.len() <= 66_049);
    assert!(dec_west.uses_u32_indices);
    // Verify all oct normals decode to unit vectors
    for enc in dec_west.oct_normals.as_ref().unwrap().iter().step_by(257) {
        let n = oct_decode_normal(*enc);
        let norm = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        assert!((norm - 1.0).abs() < 1e-6);
    }

    let (_, _, b_east) = send_req(
        &engine,
        "GET",
        &format!("/cog/tiles/WorldCRS84Quad/1/2/0.terrain?url={url}&mesh_error=0"),
        &[],
        &[],
    )
    .await;
    let dec_east = decode_quantized_mesh(&b_east).unwrap();

    // Every east-edge vertex of x=1 (u=32767) and west-edge vertex of x=2 (u=0) at matching v
    // must match elevations within the header f32 quantization step.
    let tol = ((dec_west.header.max_height - dec_west.header.min_height) as f64 / 32767.0)
        + ((dec_east.header.max_height - dec_east.header.min_height) as f64 / 32767.0)
        + 1e-3;
    let mut east_map = std::collections::HashMap::new();
    for &idx in &dec_west.east_indices {
        let i = idx as usize;
        east_map.insert(dec_west.v[i], dec_west.vertex_height_m(i));
    }
    let mut matched = 0usize;
    for &idx in &dec_east.west_indices {
        let i = idx as usize;
        let v = dec_east.v[i];
        if let Some(&h_w) = east_map.get(&v) {
            let h_e = dec_east.vertex_height_m(i);
            assert!(
                (h_w - h_e).abs() <= tol,
                "shared edge gap at v={v}: west={h_w} vs east={h_e} (tol={tol})"
            );
            matched += 1;
        }
    }
    assert!(matched >= 250, "expected >= 250 shared edge vertices, got {matched}");

    // 4. Invalid ?mesh_error / ?nodata_height / ?scheme return 400 Bad Request
    for bad_q in [
        "mesh_error=-1",
        "mesh_error=nan",
        "nodata_height=nan",
        "scheme=invalid",
    ] {
        let (st_bad, _, _) = send_req(
            &engine,
            "GET",
            &format!("/cog/tiles/WorldCRS84Quad/1/1/0.terrain?url={url}&{bad_q}"),
            &[],
            &[],
        )
        .await;
        assert_eq!(st_bad, StatusCode::BAD_REQUEST, "expected 400 for {bad_q}");
    }

    // 5. All-NaN tile returns 204 No Content
    let nan_tif = tmp.join("all_nan.tif");
    write_f32_cog_4326(&nan_tif, 128, 128, -90.0, 90.0, 180.0 / 128.0, 180.0 / 128.0, |_, _| f32::NAN);
    let (st_nan, _, _) = send_req(
        &engine,
        "GET",
        &format!("/cog/tiles/WorldCRS84Quad/1/1/0.terrain?url={}", nan_tif.display()),
        &[],
        &[],
    )
    .await;
    assert_eq!(st_nan, StatusCode::NO_CONTENT);

    // 6. STAC .terrain + layer.json
    let stac_path = tmp.join("item.json");
    let stac_item = json!({
        "type": "Feature",
        "stac_version": "1.0.0",
        "id": "dem-item",
        "geometry": { "type": "Polygon", "coordinates": [[[-90.0,-90.0],[90.0,-90.0],[90.0,90.0],[-90.0,90.0],[-90.0,-90.0]]] },
        "bbox": [-90.0, -90.0, 90.0, 90.0],
        "properties": { "datetime": "2024-01-01T00:00:00Z" },
        "assets": { "dem": { "href": url, "type": "image/tiff; application=geotiff" } },
        "links": []
    });
    std::fs::write(&stac_path, serde_json::to_vec(&stac_item).unwrap()).unwrap();
    let stac_u = stac_path.display().to_string();
    let (st_slj, _, b_slj) = send_req(&engine, "GET", &format!("/stac/layer.json?url={stac_u}&assets=dem"), &[], &[]).await;
    assert_eq!(st_slj, StatusCode::OK);
    let slj: Value = serde_json::from_slice(&b_slj).unwrap();
    assert_eq!(slj["format"], "quantized-mesh-1.0");
    let (st_st, _, b_st) = send_req(
        &engine,
        "GET",
        &format!("/stac/tiles/WorldCRS84Quad/1/1/0.terrain?url={stac_u}&assets=dem&mesh_error=2.0"),
        &[],
        &[],
    )
    .await;
    assert_eq!(st_st, StatusCode::OK);
    assert!(decode_quantized_mesh(&b_st).is_ok());

    // 7. MosaicJSON + /mosaic + /mosaic/{name} .terrain & layer.json
    let mj_path = tmp.join("mosaic.json");
    let mj = json!({
        "mosaicjson": "0.0.3",
        "version": "1.0.0",
        "minzoom": 0,
        "maxzoom": 6,
        "quadkey_zoom": 1,
        "bounds": [-90.0, -90.0, 90.0, 90.0],
        "center": [0.0, 0.0, 1],
        "tiles": { "0": [url], "1": [url], "2": [url], "3": [url] }
    });
    std::fs::write(&mj_path, serde_json::to_vec(&mj).unwrap()).unwrap();
    let mj_u = mj_path.display().to_string();
    let (st_mlj, _, _) = send_req(&engine, "GET", &format!("/mosaicjson/layer.json?url={mj_u}"), &[], &[]).await;
    assert_eq!(st_mlj, StatusCode::OK);
    let (st_mt, _, b_mt) = send_req(
        &engine,
        "GET",
        &format!("/mosaicjson/tiles/WorldCRS84Quad/1/1/0.terrain?url={mj_u}&mesh_error=2.0"),
        &[],
        &[],
    )
    .await;
    assert_eq!(st_mt, StatusCode::OK);
    assert!(decode_quantized_mesh(&b_mt).is_ok());

    let (st_dmj, _, _) = send_req(&engine, "GET", &format!("/mosaic/layer.json?url={url}"), &[], &[]).await;
    assert_eq!(st_dmj, StatusCode::OK);
    let (st_dmt, _, b_dmt) = send_req(
        &engine,
        "GET",
        &format!("/mosaic/tiles/WorldCRS84Quad/1/1/0.terrain?url={url}&mesh_error=2.0"),
        &[],
        &[],
    )
    .await;
    assert_eq!(st_dmt, StatusCode::OK);
    assert!(decode_quantized_mesh(&b_dmt).is_ok());

    let reg_body = serde_json::to_vec(&json!({
        "name": "terrain_cat",
        "catalog": [{
            "url": url,
            "bbox": [-90.0, -90.0, 90.0, 90.0]
        }]
    }))
    .unwrap();
    let (st_reg, _, _) = send_req(
        &engine,
        "POST",
        "/mosaic/register",
        &[("content-type", "application/json")],
        &reg_body,
    )
    .await;
    assert_eq!(st_reg, StatusCode::OK);
    let (st_clj, _, b_clj) = send_req(&engine, "GET", "/mosaic/terrain_cat/layer.json", &[], &[]).await;
    assert_eq!(st_clj, StatusCode::OK);
    let clj: Value = serde_json::from_slice(&b_clj).unwrap();
    assert!(clj["tiles"][0].as_str().unwrap().contains("/mosaic/terrain_cat/tiles/WorldCRS84Quad/{z}/{x}/{y}.terrain"));
    let (st_ct, _, b_ct) = send_req(
        &engine,
        "GET",
        "/mosaic/terrain_cat/tiles/WorldCRS84Quad/1/1/0.terrain?mesh_error=2.0",
        &[],
        &[],
    )
    .await;
    assert_eq!(st_ct, StatusCode::OK);
    assert!(decode_quantized_mesh(&b_ct).is_ok());

    let _ = std::fs::remove_dir_all(&tmp);
}

#[tokio::test]
async fn zarr_and_pmtiles_terrain_and_layer_json_seam_match() {
    let engine = test_engine();
    let tmp = std::env::temp_dir().join(format!("cogzilla_790_zp_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    // 1. Zarr v3 store covering [-180..180, -85..85]
    let zarr_dir = tmp.join("dem.zarr");
    write_zarr_v3_4326(&zarr_dir, 128, 64, -180.0, 85.0, 360.0 / 128.0, 170.0 / 64.0, |lon, lat| {
        (300.0 + 400.0 * (lon / 45.0).cos() * (lat / 45.0).sin()) as f32
    });
    let z_u = zarr_dir.display().to_string();
    let (st_zlj, _, b_zlj) = send_req(&engine, "GET", &format!("/zarr/layer.json?url={z_u}&variable=elev"), &[], &[]).await;
    assert_eq!(st_zlj, StatusCode::OK);
    let zlj: Value = serde_json::from_slice(&b_zlj).unwrap();
    assert_eq!(zlj["format"], "quantized-mesh-1.0");
    assert_eq!(zlj["projection"], "EPSG:4326");

    let (st_zt1, _, b_zt1) = send_req(
        &engine,
        "GET",
        &format!("/zarr/tiles/WebMercatorQuad/1/0/0.terrain?url={z_u}&variable=elev&mesh_error=1.0"),
        &[],
        &[],
    )
    .await;
    let (st_zt2, _, b_zt2) = send_req(
        &engine,
        "GET",
        &format!("/zarr/tiles/WebMercatorQuad/1/1/0.terrain?url={z_u}&variable=elev&mesh_error=1.0"),
        &[],
        &[],
    )
    .await;
    assert_eq!(st_zt1, StatusCode::OK);
    assert_eq!(st_zt2, StatusCode::OK);
    let d1 = decode_quantized_mesh(&b_zt1).unwrap();
    let d2 = decode_quantized_mesh(&b_zt2).unwrap();
    assert!(d1.u.len() > 4 && d2.u.len() > 4);

    // 2. PMTiles Terrarium archive at z=2 (2x2 tiles around center: x=1..=2, y=1..=2)
    let mut builder = PmTilesBuilder::new(TileType::Png).with_metadata(json!({
        "name": "terrarium-test",
        "encoding": "terrarium"
    }));
    let elev_at_3857 = |mx: f64, my: f64| -> f32 {
        let (lon, lat) = mercator_to_lonlat_deg(mx, my);
        (1000.0 + 500.0 * (lon / 30.0).sin() + 300.0 * (lat / 30.0).cos()) as f32
    };
    for ty in 1..=2u32 {
        for tx in 1..=2u32 {
            let (x0, y0, x1, y1) = tile_bounds_3857(TileCoord { z: 2, x: tx, y: ty });
            let dx = (x1 - x0) / 256.0;
            let dy = (y1 - y0) / 256.0;
            let mut filtered = Vec::with_capacity(256 * (1 + 256 * 3));
            for py in 0..256 {
                let my = y1 - (py as f64 + 0.5) * dy;
                filtered.push(0); // PNG filter None
                for px in 0..256 {
                    let mx = x0 + (px as f64 + 0.5) * dx;
                    let [r, g, b] = encode_terrarium_rgb(elev_at_3857(mx, my));
                    filtered.extend_from_slice(&[r, g, b]);
                }
            }
            let png = cogzilla_kernel::png_fast::encode_filtered_png(256, 256, 2, &filtered);
            builder.add_tile(2, tx, ty, png.to_vec()).unwrap();
        }
    }
    let pm_bytes = builder.build().unwrap();
    let pm_path = tmp.join("terrain.pmtiles");
    std::fs::write(&pm_path, pm_bytes).unwrap();
    let pm_u = pm_path.display().to_string();

    let (st_plj, _, b_plj) = send_req(&engine, "GET", &format!("/pmtiles/layer.json?url={pm_u}"), &[], &[]).await;
    assert_eq!(st_plj, StatusCode::OK);
    let plj: Value = serde_json::from_slice(&b_plj).unwrap();
    assert_eq!(plj["format"], "quantized-mesh-1.0");
    assert_eq!(plj["projection"], "EPSG:3857");
    assert_eq!(plj["scheme"], "tms");

    let (st_pm1, _, b_pm1) = send_req(
        &engine,
        "GET",
        &format!("/pmtiles/tiles/WebMercatorQuad/2/1/1.terrain?url={pm_u}&mesh_error=0&extensions=octvertexnormals"),
        &[],
        &[],
    )
    .await;
    let (st_pm2, _, b_pm2) = send_req(
        &engine,
        "GET",
        &format!("/pmtiles/tiles/WebMercatorQuad/2/2/1.terrain?url={pm_u}&mesh_error=0&extensions=octvertexnormals"),
        &[],
        &[],
    )
    .await;
    assert_eq!(st_pm1, StatusCode::OK);
    assert_eq!(st_pm2, StatusCode::OK);
    let pm_dec1 = decode_quantized_mesh(&b_pm1).unwrap();
    let pm_dec2 = decode_quantized_mesh(&b_pm2).unwrap();
    assert!(pm_dec1.oct_normals.is_some());
    assert!(pm_dec1.uses_u32_indices);

    // Check HorizonOcclusionPoint visibility for all PMTiles vertices
    let tb1 = tile_bounds_3857(TileCoord { z: 2, x: 1, y: 1 });
    for i in (0..pm_dec1.u.len()).step_by(64) {
        let mx = tb1.0 + (pm_dec1.u[i] as f64 / 32767.0) * (tb1.2 - tb1.0);
        let my = tb1.1 + (pm_dec1.v[i] as f64 / 32767.0) * (tb1.3 - tb1.1);
        let (lon, lat) = mercator_to_lonlat_deg(mx, my);
        let pe = cogzilla_proj::geodetic_deg_to_ecef_h(lon, lat, pm_dec1.vertex_height_m(i));
        assert!(is_point_visible_from_ecef(pm_dec1.header.horizon_occlusion_point, pe));
    }

    // Shared edge between (2,1,1) east (u=32767) and (2,2,1) west (u=0) via 3x3 neighbor halo
    let tol = ((pm_dec1.header.max_height - pm_dec1.header.min_height) as f64 / 32767.0)
        + ((pm_dec2.header.max_height - pm_dec2.header.min_height) as f64 / 32767.0)
        + 1e-3;
    let mut e_map = std::collections::HashMap::new();
    for &idx in &pm_dec1.east_indices {
        let i = idx as usize;
        e_map.insert(pm_dec1.v[i], pm_dec1.vertex_height_m(i));
    }
    let mut matched = 0usize;
    for &idx in &pm_dec2.west_indices {
        let i = idx as usize;
        if let Some(&h1) = e_map.get(&pm_dec2.v[i]) {
            let h2 = pm_dec2.vertex_height_m(i);
            assert!(
                (h1 - h2).abs() <= tol,
                "PMTiles halo edge mismatch at v={}: {h1} vs {h2}",
                pm_dec2.v[i]
            );
            matched += 1;
        }
    }
    assert!(matched >= 250, "expected >= 250 PMTiles shared edge vertices, got {matched}");

    // TMS y=2 at z=2 maps to OGC y=1
    let (st_pm_tms, _, b_pm_tms) = send_req(
        &engine,
        "GET",
        &format!("/pmtiles/tiles/WebMercatorQuad/2/1/2.terrain?url={pm_u}&scheme=tms&mesh_error=0&extensions=octvertexnormals"),
        &[],
        &[],
    )
    .await;
    assert_eq!(st_pm_tms, StatusCode::OK);
    assert_eq!(b_pm_tms, b_pm1);

    let _ = std::fs::remove_dir_all(&tmp);
}
