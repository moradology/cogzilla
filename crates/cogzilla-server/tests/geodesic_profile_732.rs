//! Integration tests for WGS84 geodesic transect & elevation profile endpoint
//! `POST /*/profile` (#732) across `/cog`, `/stac`, `/mosaicjson`, and `/zarr`,
//! covering Karney/Vincenty arc length & curvature, `samples=` / `step_m=` / `mode=native`,
//! automatic COG overview & Zarr multiscale level selection via `ds_m`, antimeridian lines,
//! `MultiLineString` `part_breaks`, `404` out-of-bounds vs partial `null`, and `405 Allow: POST`.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use bytes::Bytes;
use cogzilla_proj::{CrsModel, geodesic_inverse};
use cogzilla_server::catalog::tile_to_quadkey;
use cogzilla_server::engine::TileEngine;
use cogzilla_server::http::handle_request;
use cogzilla_server::stats::profile::select_cog_profile_ifd;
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

async fn get_req(engine: &Arc<TileEngine>, uri: &str) -> (StatusCode, Option<String>, Value) {
    let req = Request::builder()
        .method("GET")
        .uri(uri)
        .body(Full::new(Bytes::new()))
        .unwrap();
    let resp = handle_request(Arc::clone(engine), req).await.unwrap();
    let status = resp.status();
    let allow = resp
        .headers()
        .get("allow")
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    let val: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    (status, allow, val)
}

async fn post_json(engine: &Arc<TileEngine>, uri: &str, body: &Value) -> (StatusCode, Value) {
    let bytes = Bytes::from(serde_json::to_vec(body).unwrap());
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .body(Full::new(bytes))
        .unwrap();
    let resp = handle_request(Arc::clone(engine), req).await.unwrap();
    let status = resp.status();
    let raw = resp.into_body().collect().await.unwrap().to_bytes();
    let val: Value = serde_json::from_slice(&raw).unwrap_or(Value::Null);
    (status, val)
}

/// Write a pure-Rust uncompressed tiled Float32 EPSG:4326 GeoTIFF with optional 1 overview IFD.
#[allow(clippy::too_many_arguments)]
fn write_f32_cog_with_optional_ovr(
    path: &Path,
    width: u32,
    height: u32,
    tile_w: u32,
    tile_h: u32,
    origin_lon: f64,
    origin_lat: f64,
    px_deg: f64,
    val0: impl Fn(u32, u32) -> f32,
    ovr: Option<(u32, u32, f32)>,
) {
    let mut out = Vec::new();
    out.extend_from_slice(b"II");
    out.extend_from_slice(&42u16.to_le_bytes());
    out.extend_from_slice(&8u32.to_le_bytes()); // IFD0 offset

    let append_ifd = |out: &mut Vec<u8>,
                      w: u32,
                      h: u32,
                      tw: u32,
                      th: u32,
                      scale_x: f64,
                      is_ovr: bool,
                      fill_fn: &dyn Fn(u32, u32) -> f32,
                      has_next_patch_pos: Option<usize>| {
        if let Some(patch_pos) = has_next_patch_patch(out, has_next_patch_pos) {
            let cur = out.len() as u32;
            out[patch_pos..patch_pos + 4].copy_from_slice(&cur.to_le_bytes());
        }
        let ntx = w.div_ceil(tw);
        let nty = h.div_ceil(th);
        let num_tiles = (ntx * nty) as usize;
        let tile_bytes = (tw * th * 4) as usize;

        let ifd_start = out.len() as u32;
        let num_tags: u16 = if is_ovr { 13 } else { 15 };
        let extra_start = ifd_start + 2 + u32::from(num_tags) * 12 + 4;
        let offsets_off = extra_start;
        let counts_off = offsets_off + (num_tiles as u32) * 4;
        let (scale_off, tie_off, geokey_off, data_start) = if is_ovr {
            (0u32, 0u32, 0u32, counts_off + (num_tiles as u32) * 4)
        } else {
            let s = counts_off + (num_tiles as u32) * 4;
            let t = s + 24;
            let g = t + 48;
            (s, t, g, g + 32)
        };

        out.extend_from_slice(&num_tags.to_le_bytes());
        let push_tag = |buf: &mut Vec<u8>, tag: u16, ty: u16, count: u32, val: u32| {
            buf.extend_from_slice(&tag.to_le_bytes());
            buf.extend_from_slice(&ty.to_le_bytes());
            buf.extend_from_slice(&count.to_le_bytes());
            buf.extend_from_slice(&val.to_le_bytes());
        };
        if is_ovr {
            push_tag(out, 254, 4, 1, 1); // NewSubfileType = reduced resolution
        }
        push_tag(out, 256, 4, 1, w);
        push_tag(out, 257, 4, 1, h);
        push_tag(out, 258, 3, 1, 32);
        push_tag(out, 259, 3, 1, 1);
        push_tag(out, 262, 3, 1, 1);
        push_tag(out, 277, 3, 1, 1);
        push_tag(out, 284, 3, 1, 1);
        push_tag(out, 322, 4, 1, tw);
        push_tag(out, 323, 4, 1, th);
        push_tag(out, 324, 4, num_tiles as u32, offsets_off);
        push_tag(out, 325, 4, num_tiles as u32, counts_off);
        push_tag(out, 339, 3, 1, 3);
        if !is_ovr {
            push_tag(out, 33550, 12, 3, scale_off);
            push_tag(out, 33922, 12, 6, tie_off);
            push_tag(out, 34735, 3, 16, geokey_off);
        }
        let next_ifd_pos = out.len();
        out.extend_from_slice(&0u32.to_le_bytes());

        let mut cur_off = data_start;
        let mut tile_offsets = Vec::with_capacity(num_tiles);
        let mut tile_counts = Vec::with_capacity(num_tiles);
        let mut payloads = Vec::with_capacity(num_tiles * tile_bytes);
        for ty in 0..nty {
            for tx in 0..ntx {
                tile_offsets.push(cur_off);
                tile_counts.push(tile_bytes as u32);
                cur_off += tile_bytes as u32;
                for py in 0..th {
                    for px in 0..tw {
                        let gx = tx * tw + px;
                        let gy = ty * th + py;
                        let v = if gx < w && gy < h {
                            fill_fn(gx, gy)
                        } else {
                            f32::NAN
                        };
                        payloads.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
        }
        for o in tile_offsets {
            out.extend_from_slice(&o.to_le_bytes());
        }
        for c in tile_counts {
            out.extend_from_slice(&c.to_le_bytes());
        }
        if !is_ovr {
            for v in [scale_x, scale_x, 0.0_f64] {
                out.extend_from_slice(&v.to_le_bytes());
            }
            for v in [0.0, 0.0, 0.0, origin_lon, origin_lat, 0.0_f64] {
                out.extend_from_slice(&v.to_le_bytes());
            }
            let geokeys: [u16; 16] = [1, 1, 0, 3, 1024, 0, 1, 2, 1025, 0, 1, 1, 2048, 0, 1, 4326];
            for g in geokeys {
                out.extend_from_slice(&g.to_le_bytes());
            }
        }
        out.extend_from_slice(&payloads);
        next_ifd_pos
    };

    let next_patch = append_ifd(&mut out, width, height, tile_w, tile_h, px_deg, false, &val0, None);
    if let Some((ow, oh, ovr_val)) = ovr {
        let _ = append_ifd(
            &mut out,
            ow,
            oh,
            (ow / 2).clamp(16, tile_w),
            (oh / 2).clamp(16, tile_h),
            px_deg * (width as f64 / ow as f64),
            true,
            &|_, _| ovr_val,
            Some(next_patch),
        );
    }
    std::fs::write(path, out).unwrap();
}

fn has_next_patch_patch(_out: &[u8], pos: Option<usize>) -> Option<usize> {
    pos
}

/// Write a 2-level OME-Zarr v3 multiscale store (`0/temp` 64x64 -> 100.0, `1/temp` 16x16 -> 200.0).
fn write_multiscale_zarr_v3(dir: &Path, origin_lon: f64, origin_lat: f64, px_deg: f64) {
    std::fs::create_dir_all(dir).unwrap();
    let root_meta = json!({
        "zarr_format": 3,
        "node_type": "group",
        "attributes": {
            "multiscales": [{
                "name": "temp",
                "datasets": [{ "path": "0" }, { "path": "1" }]
            }]
        }
    });
    std::fs::write(dir.join("zarr.json"), serde_json::to_vec_pretty(&root_meta).unwrap()).unwrap();

    for (lvl, dim, scale, fill) in [("0", 64u32, px_deg, 100.0_f32), ("1", 16u32, px_deg * 4.0, 200.0_f32)] {
        let grp_dir = dir.join(lvl);
        let arr_dir = grp_dir.join("temp");
        std::fs::create_dir_all(arr_dir.join("c/0")).unwrap();
        let grp_meta = json!({ "zarr_format": 3, "node_type": "group", "attributes": {} });
        std::fs::write(grp_dir.join("zarr.json"), serde_json::to_vec_pretty(&grp_meta).unwrap()).unwrap();

        let arr_meta = json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [dim, dim],
            "data_type": "float32",
            "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [dim, dim] } },
            "chunk_key_encoding": { "name": "default" },
            "fill_value": "NaN",
            "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
            "attributes": {
                "_ARRAY_DIMENSIONS": ["y", "x"],
                "crs": "EPSG:4326",
                "transform": [scale, 0.0, origin_lon, 0.0, -scale, origin_lat]
            }
        });
        std::fs::write(arr_dir.join("zarr.json"), serde_json::to_vec_pretty(&arr_meta).unwrap()).unwrap();

        let mut raw = Vec::with_capacity((dim * dim * 4) as usize);
        for _ in 0..(dim * dim) {
            raw.extend_from_slice(&fill.to_le_bytes());
        }
        std::fs::write(arr_dir.join("c/0/0"), raw).unwrap();

        for (ax, start, step, unit) in [
            ("x", origin_lon + 0.5 * scale, scale, "degrees_east"),
            ("y", origin_lat - 0.5 * scale, -scale, "degrees_north"),
        ] {
            let ax_dir = grp_dir.join(ax);
            std::fs::create_dir_all(ax_dir.join("c")).unwrap();
            let ax_meta = json!({
                "zarr_format": 3,
                "node_type": "array",
                "shape": [dim],
                "data_type": "float64",
                "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [dim] } },
                "chunk_key_encoding": { "name": "default" },
                "fill_value": "NaN",
                "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
                "attributes": { "_ARRAY_DIMENSIONS": [ax], "units": unit }
            });
            std::fs::write(ax_dir.join("zarr.json"), serde_json::to_vec_pretty(&ax_meta).unwrap()).unwrap();
            let mut ax_raw = Vec::with_capacity((dim as usize) * 8);
            for i in 0..dim {
                ax_raw.extend_from_slice(&(start + (i as f64) * step).to_le_bytes());
            }
            std::fs::write(ax_dir.join("c/0"), ax_raw).unwrap();
        }
    }
}

#[tokio::test]
async fn cog_profile_matches_geodesic_truth_bilinear_parity_and_semicolon_expr() {
    let b4_path = fixture("landsat_c2_B4.tif");
    if !b4_path.exists() {
        eprintln!("skipping: landsat_c2_B4.tif missing");
        return;
    }
    let url = b4_path.canonicalize().unwrap().to_string_lossy().to_string();
    let engine = test_engine();
    let (_, _, bounds_json) = get_req(&engine, &format!("/cog/bounds?url={url}")).await;
    let b = bounds_json["bounds"].as_array().unwrap();
    let minx = b[0].as_f64().unwrap();
    let miny = b[1].as_f64().unwrap();
    let maxx = b[2].as_f64().unwrap();
    let maxy = b[3].as_f64().unwrap();

    let cx = 0.5 * (minx + maxx);
    let cy = 0.5 * (miny + maxy);
    // ~2.5 km transect across interior -> samples=128 gives ds_m ~ 19.5m <= 30m base pixel (IFD0 exact parity)
    let p0 = [cx - 0.012, cy - 0.008];
    let p1 = [cx + 0.012, cy + 0.008];
    let truth_len = geodesic_inverse(p0[0], p0[1], p1[0], p1[1]).distance_m;

    // 1. Default resampling=bilinear profile with 128 samples + ; expression
    let (st, prof) = post_json(
        &engine,
        &format!("/cog/profile?url={url}&samples=128&expression=b1;b1*2"),
        &json!({
            "type": "Feature",
            "geometry": { "type": "LineString", "coordinates": [p0, p1] },
            "properties": {}
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "profile failed: {prof}");
    assert_eq!(prof["band_names"], json!(["b1", "b2"]));
    assert_eq!(prof["band_descriptions"], json!(["b1", "b1*2"]));
    assert!(prof.get("part_breaks").is_none());

    let len_m = prof["length_m"].as_f64().unwrap();
    assert!((len_m - truth_len).abs() / truth_len < 1e-6);

    let dists = prof["distances_m"].as_array().unwrap();
    let coords = prof["coordinates"].as_array().unwrap();
    let vals = prof["values"].as_array().unwrap();
    assert_eq!(dists.len(), 128);
    assert_eq!(coords.len(), 128);
    assert_eq!(vals.len(), 128);
    assert_eq!(dists[0].as_f64().unwrap(), 0.0);
    assert!((dists[127].as_f64().unwrap() - len_m).abs() < 1e-6);

    // Every profile sample agrees with POST /cog/points?resampling=bilinear to < 1e-5 (default resampling is bilinear).
    let (st_pts, pts_resp) = post_json(
        &engine,
        &format!("/cog/points?url={url}&resampling=bilinear&expression=b1;b1*2"),
        &json!({ "coordinates": coords }),
    )
    .await;
    assert_eq!(st_pts, StatusCode::OK);
    let pts_vals = pts_resp["values"].as_array().unwrap();
    assert_eq!(pts_vals.len(), vals.len());
    for (idx, (pr, pt)) in vals.iter().zip(pts_vals.iter()).enumerate() {
        for b in 0..2 {
            let a = pr[b].as_f64();
            let c = pt[b].as_f64();
            match (a, c) {
                (Some(va), Some(vc)) => {
                    assert!((va - vc).abs() < 1e-5, "idx={idx} band={b}: {va} vs {vc}");
                }
                (None, None) => {}
                _ => panic!("nullness mismatch at {idx}: {pr} vs {pt}"),
            }
        }
    }
}

#[tokio::test]
async fn step_m_mode_native_antimeridian_and_overview_selection_work() {
    let engine = test_engine();
    let tmp = std::env::temp_dir().join(format!("cogzilla_732_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    // 1. Gradient 64x64 EPSG:4326 COG + step_m + mode=native
    let grad_tif = tmp.join("grad.tif");
    write_f32_cog_with_optional_ovr(
        &grad_tif,
        64,
        64,
        32,
        32,
        -122.0,
        47.0,
        0.001,
        |x, y| (x + y * 100) as f32,
        None,
    );
    let grad_url = grad_tif.to_string_lossy().to_string();

    let (st_step, r_step) = post_json(
        &engine,
        &format!("/cog/profile?url={grad_url}&step_m=800&resampling=nearest"),
        &json!({ "type": "LineString", "coordinates": [[-121.99, 46.99], [-121.95, 46.99]] }),
    )
    .await;
    assert_eq!(st_step, StatusCode::OK, "step_m failed: {r_step}");
    let dists = r_step["distances_m"].as_array().unwrap();
    let len_m = r_step["length_m"].as_f64().unwrap();
    assert_eq!(dists[0].as_f64().unwrap(), 0.0);
    assert_eq!(dists[1].as_f64().unwrap(), 800.0);
    // Non-multiple step_m MUST append exact final endpoint (`distances_m.last() == length_m`)!
    assert!((dists.last().unwrap().as_f64().unwrap() - len_m).abs() < 1e-6);

    let (st_nat, r_nat) = post_json(
        &engine,
        &format!("/cog/profile?url={grad_url}&mode=native&resampling=nearest"),
        &json!({ "type": "LineString", "coordinates": [[-121.9955, 46.9945], [-121.9755, 46.9845]] }),
    )
    .await;
    assert_eq!(st_nat, StatusCode::OK, "mode=native failed: {r_nat}");
    let nat_vals = r_nat["values"].as_array().unwrap();
    assert!(nat_vals.len() >= 20, "expected cell crossings along 20+ pixels, got {}", nat_vals.len());
    assert!(nat_vals.iter().all(|row| row[0].is_f64()));

    // 2. Antimeridian-crossing COG (179.95 .. 180.05) + shortest-arc crossing LineString
    let anti_tif = tmp.join("anti.tif");
    write_f32_cog_with_optional_ovr(
        &anti_tif,
        100,
        64,
        64,
        64,
        179.95,
        10.05,
        0.001,
        |x, _| 500.0 + (x as f32),
        None,
    );
    let anti_url = anti_tif.to_string_lossy().to_string();
    let (st_anti, r_anti) = post_json(
        &engine,
        &format!("/cog/profile?url={anti_url}&samples=17&resampling=nearest"),
        &json!({ "type": "LineString", "coordinates": [[179.97, 10.02], [-179.97, 10.02]] }),
    )
    .await;
    assert_eq!(st_anti, StatusCode::OK, "antimeridian profile failed: {r_anti}");
    let anti_len = r_anti["length_m"].as_f64().unwrap();
    assert!(anti_len > 6_000.0 && anti_len < 7_200.0, "expected ~6.5 km crossing, got {anti_len}");
    assert!(
        r_anti["values"]
            .as_array()
            .unwrap()
            .iter()
            .all(|v| v[0].as_f64().is_some_and(|n| (500.0..600.0).contains(&n))),
        "all samples across ±180 seam should hit raster: {r_anti}"
    );

    // 3. Overview IFD selection via ds_m (`IFD0 = 512x512 @ 100.0`, `IFD1 = 64x64 @ 200.0`)
    let ovr_tif = tmp.join("with_ovr.tif");
    write_f32_cog_with_optional_ovr(
        &ovr_tif,
        512,
        512,
        128,
        128,
        -122.5,
        47.5,
        0.001,
        |_, _| 100.0,
        Some((64, 64, 200.0)),
    );
    let ovr_url = ovr_tif.to_string_lossy().to_string();
    let cog = engine.store.open_uri(&ovr_url).await.unwrap();
    let crs = engine.get_or_build_crs(&cog).unwrap();
    assert_eq!(select_cog_profile_ifd(&cog, &crs, 50.0), 0);
    assert_eq!(select_cog_profile_ifd(&cog, &crs, 3_000.0), 1);

    let line_50km = json!({
        "type": "LineString",
        "coordinates": [[-122.45, 47.25], [-122.05, 47.25]]
    });
    // Coarse sampling (`samples=8` -> ds_m ~ 4300m) hits overview IFD1 (`200.0`)
    let (st_coarse, r_coarse) = post_json(
        &engine,
        &format!("/cog/profile?url={ovr_url}&samples=8&resampling=nearest"),
        &line_50km,
    )
    .await;
    assert_eq!(st_coarse, StatusCode::OK, "coarse failed: {r_coarse}");
    assert_eq!(r_coarse["values"][4][0].as_f64(), Some(200.0));

    // Fine sampling (`samples=1024` -> ds_m ~ 30m) hits base IFD0 (`100.0`)
    let (st_fine, r_fine) = post_json(
        &engine,
        &format!("/cog/profile?url={ovr_url}&samples=1024&resampling=nearest"),
        &line_50km,
    )
    .await;
    assert_eq!(st_fine, StatusCode::OK, "fine failed: {r_fine}");
    assert_eq!(r_fine["values"][512][0].as_f64(), Some(100.0));

    // 4. coord_crs=EPSG:3857 works, while projected coords without coord_crs return 400 (§1.7)
    let crs3857 = CrsModel::from_epsg(3857).unwrap();
    let (mx0, my0) = crs3857.from_lonlat_deg(-121.99, 46.99);
    let (mx1, my1) = crs3857.from_lonlat_deg(-121.95, 46.99);
    let (st_400, _) = post_json(
        &engine,
        &format!("/cog/profile?url={grad_url}"),
        &json!({ "type": "LineString", "coordinates": [[mx0, my0], [mx1, my1]] }),
    )
    .await;
    assert_eq!(st_400, StatusCode::BAD_REQUEST);

    let (st_3857, r_3857) = post_json(
        &engine,
        &format!("/cog/profile?url={grad_url}&coord_crs=EPSG:3857&samples=16"),
        &json!({ "type": "LineString", "coordinates": [[mx0, my0], [mx1, my1]] }),
    )
    .await;
    assert_eq!(st_3857, StatusCode::OK);
    assert_eq!(r_3857["values"].as_array().unwrap().len(), 16);

    let _ = std::fs::remove_dir_all(&tmp);
}

#[tokio::test]
async fn stac_mosaicjson_zarr_multilinestring_404_and_405_contracts() {
    let engine = test_engine();
    let tmp = std::env::temp_dir().join(format!("cogzilla_732_families_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    // 1. Self-contained MosaicJSON with two overlapping scenes
    let tif_a = tmp.join("a.tif");
    let tif_b = tmp.join("b.tif");
    write_f32_cog_with_optional_ovr(&tif_a, 64, 64, 32, 32, -122.5, 47.5, 0.005, |_, _| 10.0, None);
    write_f32_cog_with_optional_ovr(&tif_b, 64, 64, 32, 32, -122.4, 47.5, 0.005, |_, _| 30.0, None);

    let tx_min = ((-122.5_f64 + 180.0) / 360.0 * 256.0).floor() as u32;
    let tx_max = ((-122.08_f64 + 180.0) / 360.0 * 256.0).floor() as u32;
    let ty_min = ((1.0 - (47.5_f64.to_radians().tan() + 1.0 / 47.5_f64.to_radians().cos()).ln() / std::f64::consts::PI) / 2.0 * 256.0).floor() as u32;
    let ty_max = ((1.0 - (47.18_f64.to_radians().tan() + 1.0 / 47.18_f64.to_radians().cos()).ln() / std::f64::consts::PI) / 2.0 * 256.0).floor() as u32;
    let mut tiles_map = serde_json::Map::new();
    for ty in ty_min..=ty_max {
        for tx in tx_min..=tx_max {
            tiles_map.insert(
                tile_to_quadkey(8, tx, ty),
                json!([tif_a.to_string_lossy(), tif_b.to_string_lossy()]),
            );
        }
    }
    let mj_path = tmp.join("mosaic.json");
    std::fs::write(
        &mj_path,
        serde_json::to_vec(&json!({
            "mosaicjson": "0.0.3",
            "minzoom": 8,
            "maxzoom": 14,
            "bounds": [-122.5, 47.18, -122.08, 47.5],
            "tiles": tiles_map
        }))
        .unwrap(),
    )
    .unwrap();
    let m_url = mj_path.to_string_lossy().to_string();

    // Half inside A only, half inside A+B, plus partial OOB trailing tail -> returns 200 with null tail!
    let (st_mj, r_mj) = post_json(
        &engine,
        &format!("/mosaicjson/profile?url={m_url}&pixel_selection=mean&samples=16&resampling=nearest"),
        &json!({ "type": "LineString", "coordinates": [[-122.48, 47.35], [-122.30, 47.35], [-121.90, 47.35]] }),
    )
    .await;
    assert_eq!(st_mj, StatusCode::OK, "mosaic profile failed: {r_mj}");
    let m_vals = r_mj["values"].as_array().unwrap();
    assert_eq!(m_vals[0][0].as_f64(), Some(10.0));
    assert!(m_vals.iter().any(|v| v[0].as_f64() == Some(20.0)));
    assert_eq!(m_vals.last().unwrap(), &json!([null]));

    // Entirely outside mosaic -> 404 Not Found
    let (st_mj_404, _) = post_json(
        &engine,
        &format!("/mosaicjson/profile?url={m_url}"),
        &json!({ "type": "LineString", "coordinates": [[0.0, 0.0], [0.5, 0.5]] }),
    )
    .await;
    assert_eq!(st_mj_404, StatusCode::NOT_FOUND);

    // 2. Zarr multiscale store (`0/temp` = 100.0, `1/temp` = 200.0)
    let zarr_dir = tmp.join("zarr_ms");
    write_multiscale_zarr_v3(&zarr_dir, -122.5, 47.5, 0.005);
    let z_url = zarr_dir.to_string_lossy().to_string();

    // Coarse samples=4 across 25 km -> ds_m ~ 8000 m picks multiscale level `1` (200.0)!
    let (st_zc, r_zc) = post_json(
        &engine,
        &format!("/zarr/profile?url={z_url}&variable=temp&samples=4&resampling=nearest"),
        &json!({ "type": "LineString", "coordinates": [[-122.45, 47.35], [-122.25, 47.35]] }),
    )
    .await;
    assert_eq!(st_zc, StatusCode::OK, "zarr coarse failed: {r_zc}");
    assert_eq!(r_zc["values"][1][0].as_f64(), Some(200.0));

    // Fine samples=256 -> ds_m ~ 60 m picks base level `0` (100.0)!
    let (st_zf, r_zf) = post_json(
        &engine,
        &format!("/zarr/profile?url={z_url}&variable=temp&samples=256&resampling=nearest"),
        &json!({ "type": "LineString", "coordinates": [[-122.45, 47.35], [-122.25, 47.35]] }),
    )
    .await;
    assert_eq!(st_zf, StatusCode::OK, "zarr fine failed: {r_zf}");
    assert_eq!(r_zf["values"][10][0].as_f64(), Some(100.0));

    // Completely out-of-bounds Zarr profile -> 404
    let (st_z404, _) = post_json(
        &engine,
        &format!("/zarr/profile?url={z_url}&variable=temp&samples=8"),
        &json!({ "type": "LineString", "coordinates": [[10.0, 10.0], [11.0, 11.0]] }),
    )
    .await;
    assert_eq!(st_z404, StatusCode::NOT_FOUND);

    // 3. STAC MultiLineString with part_breaks + band expression + 404 OOB
    let stac_path = fixture("landsat_c2_stac.json");
    if stac_path.exists() {
        let s_url = stac_path.canonicalize().unwrap().to_string_lossy().to_string();
        let (_, _, sb) = get_req(&engine, &format!("/stac/bounds?url={s_url}")).await;
        let sb = sb["bounds"].as_array().unwrap();
        let x0 = sb[0].as_f64().unwrap();
        let y0 = sb[1].as_f64().unwrap();
        let x1 = sb[2].as_f64().unwrap();
        let y1 = sb[3].as_f64().unwrap();
        let cx = 0.5 * (x0 + x1);
        let cy = 0.5 * (y0 + y1);

        let (st_stac, r_stac) = post_json(
            &engine,
            &format!("/stac/profile?url={s_url}&assets=green&assets=red&expression=(green-red)/(green%2Bred)&samples=32"),
            &json!({
                "type": "MultiLineString",
                "coordinates": [
                    [[cx - 0.05, cy], [cx, cy]],
                    [[cx, cy + 0.03], [cx + 0.05, cy + 0.03]]
                ]
            }),
        )
        .await;
        assert_eq!(st_stac, StatusCode::OK, "stac MultiLineString failed: {r_stac}");
        assert_eq!(r_stac["part_breaks"].as_array().unwrap().len(), 2);
        assert_eq!(r_stac["part_breaks"][0].as_u64(), Some(0));
        assert!(r_stac["part_breaks"][1].as_u64().unwrap() > 1);
        assert_eq!(r_stac["values"].as_array().unwrap().len(), 32);

        let (st_s404, _) = post_json(
            &engine,
            &format!("/stac/profile?url={s_url}&assets=red"),
            &json!({ "type": "LineString", "coordinates": [[0.0, 0.0], [1.0, 0.0]] }),
        )
        .await;
        assert_eq!(st_s404, StatusCode::NOT_FOUND);
    }

    // 4. 405 Method Not Allowed + Allow: POST on GET /*/profile across all 4 families
    let a_url = tif_a.to_string_lossy().to_string();
    for path in ["/cog/profile", "/stac/profile", "/mosaicjson/profile", "/zarr/profile"] {
        let (st, allow, _) = get_req(&engine, &format!("{path}?url={a_url}")).await;
        assert_eq!(st, StatusCode::METHOD_NOT_ALLOWED, "{path} GET should return 405");
        assert_eq!(allow.as_deref(), Some("POST"), "{path} GET should return Allow: POST");
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

#[tokio::test]
async fn profile_los_and_fresnel_clearance_across_all_families() {
    let engine = test_engine();
    let tmp = std::env::temp_dir().join(format!(
        "cogzilla_los_fresnel_{}_{:?}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&tmp).unwrap();

    // Flat datum DEM at 100 m spanning [-122.3, -122.0] x [46.9, 47.1] with a 60 m ridge at lon=-122.15
    let dem_tif = tmp.join("ridge_dem.tif");
    write_f32_cog_with_optional_ovr(
        &dem_tif,
        128,
        64,
        64,
        64,
        -122.3,
        47.1,
        0.3 / 128.0,
        |gx, _| {
            if (62..=66).contains(&gx) {
                160.0
            } else {
                100.0
            }
        },
        None,
    );
    let cog_url = dem_tif.to_string_lossy().to_string();
    let line_body = json!({
        "type": "LineString",
        "coordinates": [[-122.28, 47.0], [-122.02, 47.0]]
    });

    // 1. Without LoS params -> no LoS fields emitted (byte-identical contract)
    let (st_plain, r_plain) = post_json(
        &engine,
        &format!("/cog/profile?url={cog_url}&samples=33"),
        &line_body,
    )
    .await;
    assert_eq!(st_plain, StatusCode::OK);
    assert!(r_plain.get("los_visible").is_none());
    assert!(r_plain.get("los_elev_m").is_none());
    assert!(r_plain.get("fresnel_radius_m").is_none());

    // 2. With 20 m towers -> blocked by 60 m ridge (los_visible=false), 75 m towers -> clear (los_visible=true)
    let (st_blk, r_blk) = post_json(
        &engine,
        &format!("/cog/profile?url={cog_url}&samples=33&observer_height_m=20&target_height_m=20&frequency_mhz=2400"),
        &line_body,
    )
    .await;
    assert_eq!(st_blk, StatusCode::OK, "blk={r_blk}");
    assert_eq!(r_blk["los_visible"].as_bool(), Some(false));
    assert_eq!(r_blk["fresnel_60pct_clear"].as_bool(), Some(false));
    assert_eq!(r_blk["visible"].as_array().unwrap().len(), 33);
    assert_eq!(r_blk["los_elev_m"].as_array().unwrap().len(), 33);
    assert_eq!(r_blk["clearance_m"].as_array().unwrap().len(), 33);
    assert_eq!(r_blk["fresnel_radius_m"].as_array().unwrap().len(), 33);

    // Clear link with 90 m towers over 60 m ridge: verify closed-form midpoint curvature & F1 to < 1e-3 m
    let (st_clr, r_clr) = post_json(
        &engine,
        &format!("/cog/profile?url={cog_url}&samples=33&observer_height_m=90&target_height_m=90&refraction_k=0.13&frequency_mhz=2400"),
        &line_body,
    )
    .await;
    assert_eq!(st_clr, StatusCode::OK, "clr={r_clr}");
    assert_eq!(r_clr["los_visible"].as_bool(), Some(true));
    assert_eq!(r_clr["fresnel_60pct_clear"].as_bool(), Some(true));
    let total_d = r_clr["length_m"].as_f64().unwrap();
    let mid_d = r_clr["distances_m"][16].as_f64().unwrap();
    let d1 = mid_d;
    let d2 = total_d - d1;
    let r_local = cogzilla_proj::Ellipsoid::WGS84.gaussian_radius_m(47.0);
    let expected_los_mid = 190.0 - (d1 * d2 * 0.87) / (2.0 * r_local);
    let actual_los_mid = r_clr["los_elev_m"][16].as_f64().unwrap();
    assert!(
        (actual_los_mid - expected_los_mid).abs() < 1e-3,
        "actual={actual_los_mid} vs expected={expected_los_mid}"
    );
    let lam = cogzilla_raster::SPEED_OF_LIGHT_MPS / 2.4e9;
    let expected_f1_mid = (lam * d1 * d2 / total_d).sqrt();
    let actual_f1_mid = r_clr["fresnel_radius_m"][16].as_f64().unwrap();
    assert!(
        (actual_f1_mid - expected_f1_mid).abs() < 1e-3,
        "f1 actual={actual_f1_mid} vs expected={expected_f1_mid}"
    );

    // 3. MosaicJSON / STAC / Zarr parity check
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
            "bounds": [-122.3, 46.9, -122.0, 47.1],
            "tiles": Value::Object(mj_tiles)
        })
        .to_string(),
    )
    .unwrap();
    let mj_url = mj_path.to_string_lossy().to_string();
    let (st_mj, r_mj) = post_json(
        &engine,
        &format!("/mosaicjson/profile?url={mj_url}&samples=33&observer_height_m=90&target_height_m=90&frequency_mhz=2400"),
        &line_body,
    )
    .await;
    assert_eq!(st_mj, StatusCode::OK, "mj={r_mj}");
    assert_eq!(r_mj["los_visible"].as_bool(), Some(true));
    assert!((r_mj["fresnel_radius_m"][16].as_f64().unwrap() - expected_f1_mid).abs() < 1e-3);

    // STAC item wrapping dem_tif
    let stac_path = tmp.join("dem_item.json");
    std::fs::write(
        &stac_path,
        json!({
            "type": "Feature",
            "stac_version": "1.0.0",
            "id": "dem-item",
            "bbox": [-122.3, 46.9, -122.0, 47.1],
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[-122.3, 46.9], [-122.0, 46.9], [-122.0, 47.1], [-122.3, 47.1], [-122.3, 46.9]]]
            },
            "properties": { "datetime": "2024-01-01T00:00:00Z" },
            "assets": {
                "dem": { "href": cog_url, "type": "image/tiff; application=geotiff" }
            }
        })
        .to_string(),
    )
    .unwrap();
    let stac_url = stac_path.to_string_lossy().to_string();
    let (st_stac, r_stac) = post_json(
        &engine,
        &format!("/stac/profile?url={stac_url}&assets=dem&samples=33&observer_height_m=90&target_height_m=90&frequency_mhz=2400"),
        &line_body,
    )
    .await;
    assert_eq!(st_stac, StatusCode::OK, "stac={r_stac}");
    assert_eq!(r_stac["los_visible"].as_bool(), Some(true));

    // Zarr v3 store matching same bounds & flat 100 m elevation
    let zarr_dir = tmp.join("dem.zarr");
    write_multiscale_zarr_v3(&zarr_dir, -122.3, 47.1, 0.3 / 64.0);
    let z_url = zarr_dir.to_string_lossy().to_string();
    let (st_z, r_z) = post_json(
        &engine,
        &format!("/zarr/profile?url={z_url}&variable=temp&samples=33&observer_height_m=20&target_height_m=20&frequency_mhz=2400"),
        &line_body,
    )
    .await;
    assert_eq!(st_z, StatusCode::OK, "zarr={r_z}");
    assert_eq!(r_z["los_visible"].as_bool(), Some(true));
    assert!((r_z["fresnel_radius_m"][16].as_f64().unwrap() - expected_f1_mid).abs() < 1e-3);

    // Invalid frequency_mhz <= 0 -> 400
    let (st_bad_f, _) = post_json(
        &engine,
        &format!("/cog/profile?url={cog_url}&frequency_mhz=0"),
        &line_body,
    )
    .await;
    assert_eq!(st_bad_f, StatusCode::BAD_REQUEST);

    let _ = std::fs::remove_dir_all(&tmp);
}
