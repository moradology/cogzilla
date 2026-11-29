//! Integration tests for Morton-ordered sparse block-grouped `POST /*/points` (#733)
//! across `/cog`, `/stac`, `/mosaicjson`, and `/zarr`, plus exact parity with single-point
//! sampling, planar band deduplication, wide-dtype `f64` precision, MosaicJSON `pixel_selection`,
//! §1.7 `coord_crs` validation, pre-fetch caps, and `405 Allow: POST`.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use bytes::Bytes;
use cogzilla_kernel::ResampleMode;
use cogzilla_proj::CrsModel;
use cogzilla_server::engine::TileEngine;
use cogzilla_server::http::handle_request;
use cogzilla_server::stats::point_batch::{
    morton2d, normalize_batch_coords, sample_cog_points_at_ifd,
};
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

/// Write an uncompressed tiled Float32 EPSG:4326 GeoTIFF for self-contained tests.
fn write_tiled_f32_cog(
    path: &Path,
    width: u32,
    height: u32,
    tile_w: u32,
    tile_h: u32,
    origin_lon: f64,
    origin_lat: f64,
    px_deg: f64,
    value_at: impl Fn(u32, u32) -> f32,
) {
    let ntx = width.div_ceil(tile_w);
    let nty = height.div_ceil(tile_h);
    let num_tiles = (ntx * nty) as usize;
    let tile_bytes = (tile_w * tile_h * 4) as usize;

    let num_tags: u16 = 15;
    let ifd_offset: u32 = 8;
    let extra_start: u32 = ifd_offset + 2 + u32::from(num_tags) * 12 + 4;

    let offsets_off = extra_start;
    let counts_off = offsets_off + (num_tiles as u32) * 4;
    let scale_off = counts_off + (num_tiles as u32) * 4;
    let tie_off = scale_off + 24;
    let geokey_off = tie_off + 48;
    let data_start = geokey_off + 32;

    let mut tile_offsets = Vec::with_capacity(num_tiles);
    let mut tile_counts = Vec::with_capacity(num_tiles);
    let mut tile_payloads = Vec::with_capacity(num_tiles * tile_bytes);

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
                    let v = if gx < width && gy < height {
                        value_at(gx, gy)
                    } else {
                        f32::NAN
                    };
                    tile_payloads.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
    }

    let mut out = Vec::with_capacity(cur_off as usize);
    // Classic TIFF little-endian header
    out.extend_from_slice(b"II");
    out.extend_from_slice(&42u16.to_le_bytes());
    out.extend_from_slice(&ifd_offset.to_le_bytes());

    let push_tag = |out: &mut Vec<u8>, tag: u16, ty: u16, count: u32, val: u32| {
        out.extend_from_slice(&tag.to_le_bytes());
        out.extend_from_slice(&ty.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&val.to_le_bytes());
    };

    out.extend_from_slice(&num_tags.to_le_bytes());
    push_tag(&mut out, 256, 4, 1, width); // ImageWidth
    push_tag(&mut out, 257, 4, 1, height); // ImageLength
    push_tag(&mut out, 258, 3, 1, 32); // BitsPerSample
    push_tag(&mut out, 259, 3, 1, 1); // Compression = None
    push_tag(&mut out, 262, 3, 1, 1); // Photometric = MinIsBlack
    push_tag(&mut out, 277, 3, 1, 1); // SamplesPerPixel = 1
    push_tag(&mut out, 284, 3, 1, 1); // PlanarConfig = Chunky
    push_tag(&mut out, 322, 4, 1, tile_w); // TileWidth
    push_tag(&mut out, 323, 4, 1, tile_h); // TileLength
    push_tag(&mut out, 324, 4, num_tiles as u32, offsets_off); // TileOffsets
    push_tag(&mut out, 325, 4, num_tiles as u32, counts_off); // TileByteCounts
    push_tag(&mut out, 339, 3, 1, 3); // SampleFormat = IEEEFP
    push_tag(&mut out, 33550, 12, 3, scale_off); // ModelPixelScaleTag
    push_tag(&mut out, 33922, 12, 6, tie_off); // ModelTiepointTag
    push_tag(&mut out, 34735, 3, 16, geokey_off); // GeoKeyDirectoryTag
    out.extend_from_slice(&0u32.to_le_bytes()); // Next IFD = 0

    for o in tile_offsets {
        out.extend_from_slice(&o.to_le_bytes());
    }
    for c in tile_counts {
        out.extend_from_slice(&c.to_le_bytes());
    }
    for v in [px_deg, px_deg, 0.0_f64] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for v in [0.0, 0.0, 0.0, origin_lon, origin_lat, 0.0_f64] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    let geokeys: [u16; 16] = [
        1, 1, 0, 3, // header
        1024, 0, 1, 2, // GTModelTypeGeoKey = Geographic
        1025, 0, 1, 1, // GTRasterTypeGeoKey = PixelIsArea
        2048, 0, 1, 4326, // GeographicTypeGeoKey = WGS84
    ];
    for g in geokeys {
        out.extend_from_slice(&g.to_le_bytes());
    }
    out.extend_from_slice(&tile_payloads);
    std::fs::write(path, out).unwrap();
}

/// Write a tiny self-contained Zarr v3 EPSG:4326 store (`temp` float32, chunked 16x16).
fn write_synthetic_zarr_v3(dir: &Path, width: u32, height: u32, origin_lon: f64, origin_lat: f64, px_deg: f64) {
    let arr_dir = dir.join("temp");
    std::fs::create_dir_all(&arr_dir).unwrap();
    let root_meta = json!({
        "zarr_format": 3,
        "node_type": "group",
        "attributes": { "title": "batch_points_733_test" }
    });
    std::fs::write(dir.join("zarr.json"), serde_json::to_vec_pretty(&root_meta).unwrap()).unwrap();

    let chunk_w = 16u32;
    let chunk_h = 16u32;
    let transform = [px_deg, 0.0, origin_lon, 0.0, -px_deg, origin_lat];
    let arr_meta = json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [height, width],
        "data_type": "float32",
        "chunk_grid": {
            "name": "regular",
            "configuration": { "chunk_shape": [chunk_h, chunk_w] }
        },
        "chunk_key_encoding": { "name": "default" },
        "fill_value": "NaN",
        "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
        "attributes": {
            "_ARRAY_DIMENSIONS": ["y", "x"],
            "crs": "EPSG:4326",
            "transform": transform
        }
    });
    std::fs::write(arr_dir.join("zarr.json"), serde_json::to_vec_pretty(&arr_meta).unwrap()).unwrap();

    // Write 1D CF coordinate arrays `x` and `y` (pixel centers) required by GeoZarr CRS inference
    for (axis_name, len, start, step, unit) in [
        ("x", width, origin_lon + 0.5 * px_deg, px_deg, "degrees_east"),
        ("y", height, origin_lat - 0.5 * px_deg, -px_deg, "degrees_north"),
    ] {
        let ax_dir = dir.join(axis_name);
        std::fs::create_dir_all(ax_dir.join("c")).unwrap();
        let ax_meta = json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [len],
            "data_type": "float64",
            "chunk_grid": {
                "name": "regular",
                "configuration": { "chunk_shape": [len] }
            },
            "chunk_key_encoding": { "name": "default" },
            "fill_value": "NaN",
            "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
            "attributes": {
                "_ARRAY_DIMENSIONS": [axis_name],
                "units": unit
            }
        });
        std::fs::write(ax_dir.join("zarr.json"), serde_json::to_vec_pretty(&ax_meta).unwrap()).unwrap();
        let mut raw = Vec::with_capacity((len as usize) * 8);
        for i in 0..len {
            let coord = start + (i as f64) * step;
            raw.extend_from_slice(&coord.to_le_bytes());
        }
        std::fs::write(ax_dir.join("c").join("0"), raw).unwrap();
    }

    let ntx = width.div_ceil(chunk_w);
    let nty = height.div_ceil(chunk_h);
    for ty in 0..nty {
        for tx in 0..ntx {
            let chunk_path = arr_dir.join("c").join(ty.to_string()).join(tx.to_string());
            std::fs::create_dir_all(chunk_path.parent().unwrap()).unwrap();
            let mut raw = Vec::with_capacity((chunk_w * chunk_h * 4) as usize);
            for py in 0..chunk_h {
                for px in 0..chunk_w {
                    let gx = tx * chunk_w + px;
                    let gy = ty * chunk_h + py;
                    let val = if gx < width && gy < height {
                        (gy as f32) * 100.0 + (gx as f32)
                    } else {
                        f32::NAN
                    };
                    raw.extend_from_slice(&val.to_le_bytes());
                }
            }
            std::fs::write(chunk_path, raw).unwrap();
        }
    }
}

#[test]
fn morton2d_interleaves_bits_and_preserves_2d_locality() {
    assert_eq!(morton2d(0, 0), 0);
    assert_eq!(morton2d(1, 0), 1);
    assert_eq!(morton2d(0, 1), 2);
    assert_eq!(morton2d(1, 1), 3);
    assert_eq!(morton2d(2, 0), 4);
    assert!(morton2d(1, 1) < morton2d(2, 0));
}

#[tokio::test]
async fn cog_batch_points_matches_single_point_across_blocks_and_geojson_schemas() {
    let b4_path = fixture("landsat_c2_B4.tif");
    if !b4_path.exists() {
        eprintln!("skipping: landsat_c2_B4.tif missing");
        return;
    }
    let url = b4_path.canonicalize().unwrap().to_string_lossy().to_string();
    let engine = test_engine();

    let (st_bounds, _, bounds_json) = get_req(&engine, &format!("/cog/bounds?url={url}")).await;
    assert_eq!(st_bounds, StatusCode::OK);
    let b = bounds_json["bounds"].as_array().unwrap();
    let minx = b[0].as_f64().unwrap();
    let miny = b[1].as_f64().unwrap();
    let maxx = b[2].as_f64().unwrap();
    let maxy = b[3].as_f64().unwrap();

    // Build 11x11 interior grid (121 points across many blocks) + 2 explicit out-of-bounds points.
    let mut coords: Vec<[f64; 2]> = Vec::with_capacity(123);
    for iy in 0..11 {
        let lat = miny + (maxy - miny) * ((iy as f64 + 0.5) / 11.0);
        for ix in 0..11 {
            let lon = minx + (maxx - minx) * ((ix as f64 + 0.5) / 11.0);
            coords.push([lon, lat]);
        }
    }
    coords.push([0.0, 0.0]);
    coords.push([-179.5, -80.0]);

    // 1. Bare coordinates JSON with resampling=nearest -> exact parity with GET /cog/point/{lon},{lat}
    let (st_batch, batch) = post_json(
        &engine,
        &format!("/cog/points?url={url}&resampling=nearest"),
        &json!({ "coordinates": coords }),
    )
    .await;
    assert_eq!(st_batch, StatusCode::OK, "batch response: {batch}");
    assert_eq!(batch["band_names"], json!(["b1"]));
    let rows = batch["values"].as_array().unwrap();
    assert_eq!(rows.len(), coords.len());

    // Last two points (OOB) must return [null] matching band_names.len()
    assert_eq!(rows[121], json!([null]));
    assert_eq!(rows[122], json!([null]));

    let mut matched = 0usize;
    for (i, &[lon, lat]) in coords[..121].iter().enumerate() {
        if i % 7 == 0 {
            let (st_single, _, single) =
                get_req(&engine, &format!("/cog/point/{lon},{lat}?url={url}")).await;
            if st_single == StatusCode::OK {
                let sv = single["values"][0].as_f64();
                let bv = rows[i][0].as_f64();
                match (sv, bv) {
                    (Some(s), Some(bv)) => assert!((s - bv).abs() < 1e-9, "idx={i}: {s} vs {bv}"),
                    (None, None) => {}
                    _ => panic!("mismatch nullness at {i}: single={single} batch_row={:?}", rows[i]),
                }
                matched += 1;
            }
        }
    }
    assert!(matched > 10, "expected interior point matches against GET /cog/point");

    // 2. GeoJSON MultiPoint schema returns exact same values
    let (st_mp, mp_resp) = post_json(
        &engine,
        &format!("/cog/points?url={url}&resampling=nearest"),
        &json!({ "type": "MultiPoint", "coordinates": coords }),
    )
    .await;
    assert_eq!(st_mp, StatusCode::OK);
    assert_eq!(mp_resp["values"], batch["values"]);

    // 3. GeoJSON FeatureCollection of Point features + bilinear & unscale=true work cleanly
    let features: Vec<Value> = coords[..5]
        .iter()
        .map(|&c| json!({ "type": "Feature", "geometry": { "type": "Point", "coordinates": c }, "properties": {} }))
        .collect();
    let (st_fc, fc_resp) = post_json(
        &engine,
        &format!("/cog/points?url={url}&resampling=bilinear&unscale=true"),
        &json!({ "type": "FeatureCollection", "features": features }),
    )
    .await;
    assert_eq!(st_fc, StatusCode::OK, "FeatureCollection bilinear failed: {fc_resp}");
    assert_eq!(fc_resp["values"].as_array().unwrap().len(), 5);
}

#[tokio::test]
async fn planar_rgb_dedups_band_blocks_and_wide_dtypes_preserve_f64_precision() {
    let planar_path = fixture("parity_corpus/layout_rgb_planar_f32.tif");
    let f64_path = fixture("parity_corpus/dtype_float64.tif");
    let i32_path = fixture("parity_corpus/dtype_int32.tif");
    if !planar_path.exists() || !f64_path.exists() || !i32_path.exists() {
        eprintln!("skipping: parity_corpus planar/wide-dtype fixtures missing");
        return;
    }

    let engine = test_engine();
    let p_url = planar_path.canonicalize().unwrap().to_string_lossy().to_string();
    let cog = engine.store.open_uri(&p_url).await.unwrap();
    let (_, _, pb) = get_req(&engine, &format!("/cog/bounds?url={p_url}")).await;
    let b: Vec<f64> = pb["bounds"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let pts = vec![
        (b[0] + (b[2] - b[0]) * 0.25, b[1] + (b[3] - b[1]) * 0.25),
        (b[0] + (b[2] - b[0]) * 0.75, b[1] + (b[3] - b[1]) * 0.75),
    ];

    // Sampling 1 band of a PlanarConfig=Planar RGB COG should fetch <= 1/3 the blocks of all 3 bands!
    let all_3 = sample_cog_points_at_ifd(
        &engine,
        &cog,
        0,
        &pts,
        None,
        ResampleMode::Nearest,
        false,
        None,
        512,
    )
    .await
    .unwrap();
    let only_b2 = sample_cog_points_at_ifd(
        &engine,
        &cog,
        0,
        &pts,
        Some(&[2]),
        ResampleMode::Nearest,
        false,
        None,
        512,
    )
    .await
    .unwrap();
    assert_eq!(all_3.band_names, vec!["b1", "b2", "b3"]);
    assert_eq!(only_b2.band_names, vec!["b2"]);
    assert!((only_b2.rows[0][0] - all_3.rows[0][1]).abs() < 1e-9);
    assert!(
        only_b2.blocks_fetched < all_3.blocks_fetched,
        "expected planar bidx=[2] ({}) to fetch fewer blocks than 3 bands ({})",
        only_b2.blocks_fetched,
        all_3.blocks_fetched
    );

    // HTTP multi-band order `bidx=3,1` swaps output columns accurately
    let (st_plan, plan_json) = post_json(
        &engine,
        &format!("/cog/points?url={p_url}&bidx=3&bidx=1&resampling=nearest"),
        &json!({ "coordinates": [[pts[0].0, pts[0].1]] }),
    )
    .await;
    assert_eq!(st_plan, StatusCode::OK);
    assert_eq!(plan_json["band_names"], json!(["b3", "b1"]));
    let r0 = plan_json["values"][0].as_array().unwrap();
    assert!((r0[0].as_f64().unwrap() - all_3.rows[0][2]).abs() < 1e-6);
    assert!((r0[1].as_f64().unwrap() - all_3.rows[0][0]).abs() < 1e-6);

    // Wide dtype parity (Float64 & Int32): compare POST /cog/points vs GET /cog/point
    for wide_path in [f64_path, i32_path] {
        let w_url = wide_path.canonicalize().unwrap().to_string_lossy().to_string();
        let (_, _, wb) = get_req(&engine, &format!("/cog/bounds?url={w_url}")).await;
        let wb = wb["bounds"].as_array().unwrap();
        let cx = 0.5 * (wb[0].as_f64().unwrap() + wb[2].as_f64().unwrap());
        let cy = 0.5 * (wb[1].as_f64().unwrap() + wb[3].as_f64().unwrap());
        let (st_s, _, s) = get_req(&engine, &format!("/cog/point/{cx},{cy}?url={w_url}")).await;
        let (st_b, b) = post_json(
            &engine,
            &format!("/cog/points?url={w_url}&resampling=nearest"),
            &json!({ "coordinates": [[cx, cy]] }),
        )
        .await;
        assert_eq!(st_s, StatusCode::OK);
        assert_eq!(st_b, StatusCode::OK);
        let sv = s["values"][0].as_f64().unwrap();
        let bv = b["values"][0][0].as_f64().unwrap();
        assert!((sv - bv).abs() < 1e-9, "wide dtype f64 mismatch: {sv} vs {bv}");
    }
}

#[tokio::test]
async fn stac_mosaicjson_zarr_and_coord_crs_work_end_to_end() {
    let engine = test_engine();
    let tmp = std::env::temp_dir().join(format!("cogzilla_733_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    // 1. Self-contained synthetic overlapping GeoTIFFs for MosaicJSON pixel_selection tests
    let tif_a = tmp.join("scene_a.tif");
    let tif_b = tmp.join("scene_b.tif");
    write_tiled_f32_cog(&tif_a, 64, 64, 16, 16, -122.5, 38.0, 0.005, |x, y| {
        10.0 + (x as f32) * 0.1 + (y as f32) * 0.01
    });
    write_tiled_f32_cog(&tif_b, 64, 64, 16, 16, -122.4, 38.0, 0.005, |_, _| 30.0);

    let mosaic_path = tmp.join("mosaic.json");
    let tx_min = ((-122.5_f64 + 180.0) / 360.0 * 256.0).floor() as u32;
    let tx_max = ((-122.08_f64 + 180.0) / 360.0 * 256.0).floor() as u32;
    let ty_min = ((1.0 - (38.0_f64.to_radians().tan() + 1.0 / 38.0_f64.to_radians().cos()).ln() / std::f64::consts::PI) / 2.0 * 256.0).floor() as u32;
    let ty_max = ((1.0 - (37.68_f64.to_radians().tan() + 1.0 / 37.68_f64.to_radians().cos()).ln() / std::f64::consts::PI) / 2.0 * 256.0).floor() as u32;
    let mut tiles_map = serde_json::Map::new();
    for ty in ty_min..=ty_max {
        for tx in tx_min..=tx_max {
            let qk = cogzilla_catalog::catalog::tile_to_quadkey(8, tx, ty);
            tiles_map.insert(qk, json!([tif_a.to_string_lossy(), tif_b.to_string_lossy()]));
        }
    }
    let mosaic_doc = json!({
        "mosaicjson": "0.0.3",
        "minzoom": 8,
        "maxzoom": 14,
        "bounds": [-122.5, 37.68, -122.08, 38.0],
        "tiles": tiles_map
    });
    std::fs::write(&mosaic_path, serde_json::to_vec(&mosaic_doc).unwrap()).unwrap();
    let m_url = mosaic_path.to_string_lossy().to_string();

    // Sample one point inside both A & B (`-122.35, 37.90`), one inside only A (`-122.48, 37.90`),
    // and one outside both (`0.0, 0.0`).
    let test_pts = json!({ "coordinates": [[-122.35, 37.90], [-122.48, 37.90], [0.0, 0.0]] });
    let (st_first, r_first) = post_json(
        &engine,
        &format!("/mosaicjson/points?url={m_url}&pixel_selection=first&resampling=nearest"),
        &test_pts,
    )
    .await;
    assert_eq!(st_first, StatusCode::OK, "mosaic first failed: {r_first}");
    let v_first_0 = r_first["values"][0][0].as_f64().unwrap();
    let v_first_1 = r_first["values"][1][0].as_f64().unwrap();
    assert!(r_first["values"][2] == json!([null]));
    assert!((v_first_0 - 10.0).abs() < 4.0);
    assert!((v_first_1 - 10.0).abs() < 4.0);

    let (st_mean, r_mean) = post_json(
        &engine,
        &format!("/mosaicjson/points?url={m_url}&pixel_selection=mean&resampling=nearest"),
        &test_pts,
    )
    .await;
    assert_eq!(st_mean, StatusCode::OK);
    let expected_mean_0 = 0.5 * (v_first_0 + 30.0);
    assert!((r_mean["values"][0][0].as_f64().unwrap() - expected_mean_0).abs() < 1e-4);
    assert!((r_mean["values"][1][0].as_f64().unwrap() - v_first_1).abs() < 1e-4);

    let (st_cnt, r_cnt) = post_json(
        &engine,
        &format!("/mosaicjson/points?url={m_url}&pixel_selection=count&resampling=nearest"),
        &test_pts,
    )
    .await;
    assert_eq!(st_cnt, StatusCode::OK);
    assert_eq!(r_cnt["values"][0][0].as_f64(), Some(2.0));
    assert_eq!(r_cnt["values"][1][0].as_f64(), Some(1.0));
    assert_eq!(r_cnt["values"][2][0].as_f64(), Some(0.0));

    // 2. Self-contained synthetic Zarr v3 store + coord_crs=EPSG:3857 + GeoJSON "crs" member
    let zarr_dir = tmp.join("synth_zarr");
    write_synthetic_zarr_v3(&zarr_dir, 64, 64, -122.5, 38.0, 0.005);
    let z_url = zarr_dir.to_string_lossy().to_string();

    let (st_z, r_z) = post_json(
        &engine,
        &format!("/zarr/points?url={z_url}&variable=temp&resampling=nearest"),
        &json!({ "coordinates": [[-122.45, 37.95], [10.0, 10.0]] }),
    )
    .await;
    assert_eq!(st_z, StatusCode::OK, "zarr batch failed: {r_z}");
    let z0 = r_z["values"][0][0].as_f64().unwrap();
    assert!(z0.is_finite() && z0 > 0.0);
    assert_eq!(r_z["values"][1], json!([null]));

    // Exact match against GET /zarr/point/{lon},{lat}
    let (st_zp, _, r_zp) =
        get_req(&engine, &format!("/zarr/point/-122.45,37.95?url={z_url}&variable=temp")).await;
    assert_eq!(st_zp, StatusCode::OK);
    assert!((r_zp["values"][0].as_f64().unwrap() - z0).abs() < 1e-6);

    // WebMercator EPSG:3857 coordinate input via `?coord_crs=EPSG:3857` and GeoJSON `"crs"` member
    let crs3857 = CrsModel::from_epsg(3857).unwrap();
    let (mx, my) = crs3857.from_lonlat_deg(-122.45, 37.95);
    let (st_zm, r_zm) = post_json(
        &engine,
        &format!("/zarr/points?url={z_url}&variable=temp&coord_crs=EPSG:3857&resampling=nearest"),
        &json!({ "coordinates": [[mx, my]] }),
    )
    .await;
    assert_eq!(st_zm, StatusCode::OK);
    assert!((r_zm["values"][0][0].as_f64().unwrap() - z0).abs() < 1e-6);

    let (st_gj_crs, r_gj_crs) = post_json(
        &engine,
        &format!("/zarr/points?url={z_url}&variable=temp&resampling=nearest"),
        &json!({
            "type": "MultiPoint",
            "crs": { "type": "name", "properties": { "name": "EPSG:3857" } },
            "coordinates": [[mx, my]]
        }),
    )
    .await;
    assert_eq!(st_gj_crs, StatusCode::OK);
    assert!((r_gj_crs["values"][0][0].as_f64().unwrap() - z0).abs() < 1e-6);

    // 3. STAC multi-asset NDVI batch points
    let stac_path = fixture("landsat_c2_stac.json");
    if stac_path.exists() {
        let s_url = stac_path.canonicalize().unwrap().to_string_lossy().to_string();
        let (_, _, sb) = get_req(&engine, &format!("/stac/bounds?url={s_url}")).await;
        let sb = sb["bounds"].as_array().unwrap();
        let cx = 0.5 * (sb[0].as_f64().unwrap() + sb[2].as_f64().unwrap());
        let cy = 0.5 * (sb[1].as_f64().unwrap() + sb[3].as_f64().unwrap());
        let (st_stac, r_stac) = post_json(
            &engine,
            &format!("/stac/points?url={s_url}&assets=green&assets=red&expression=(green-red)/(green%2Bred)&resampling=nearest"),
            &json!({ "coordinates": [[cx, cy], [cx + 0.01, cy + 0.01]] }),
        )
        .await;
        assert_eq!(st_stac, StatusCode::OK, "stac points failed: {r_stac}");
        assert_eq!(r_stac["band_names"], json!(["b1"]));
        let nd = r_stac["values"][0][0].as_f64().unwrap();
        assert!((-1.0..=1.0).contains(&nd), "unexpected normalized difference {nd}");
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

#[tokio::test]
async fn batch_points_enforces_error_contracts_400_caps_and_405() {
    let engine = test_engine();
    let tmp = std::env::temp_dir().join(format!("cogzilla_733_caps_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    // 24x24 = 576 tiles (16x16 each) -> exceeds default COGZILLA_MAX_BATCH_BLOCKS (512)
    let big_cog = tmp.join("many_tiles.tif");
    write_tiled_f32_cog(&big_cog, 384, 384, 16, 16, -122.5, 38.0, 0.001, |x, y| {
        (x + y) as f32
    });
    let big_url = big_cog.to_string_lossy().to_string();

    // 1. §1.7 Fail-fast 400 when projected coordinates are passed without coord_crs
    let (st_400_crs, err_crs) = post_json(
        &engine,
        &format!("/cog/points?url={big_url}"),
        &json!({ "coordinates": [[500_000.0, 4_000_000.0]] }),
    )
    .await;
    assert_eq!(st_400_crs, StatusCode::BAD_REQUEST, "expected 400 on projected coords without coord_crs: {err_crs}");

    // 2. HTTP 400 when touched blocks exceed COGZILLA_MAX_BATCH_BLOCKS (512)
    let mut tile_pts = Vec::with_capacity(576);
    for ty in 0..24 {
        let lat = 38.0 - ((ty as f64) * 16.0 + 8.0) * 0.001;
        for tx in 0..24 {
            let lon = -122.5 + ((tx as f64) * 16.0 + 8.0) * 0.001;
            tile_pts.push([lon, lat]);
        }
    }
    let (st_400_blk, err_blk) = post_json(
        &engine,
        &format!("/cog/points?url={big_url}&resampling=nearest"),
        &json!({ "coordinates": tile_pts }),
    )
    .await;
    assert_eq!(st_400_blk, StatusCode::BAD_REQUEST, "expected 400 on >512 blocks: {err_blk}");

    // 3. Direct unit cap check for COGZILLA_MAX_BATCH_POINTS enforcement
    let too_many = normalize_batch_coords(&[[0.0, 0.0]; 6], None, 5);
    assert!(too_many.is_err());

    // 4. 405 Method Not Allowed + Allow: POST for GET on every /*/points family
    for path in ["/cog/points", "/stac/points", "/mosaicjson/points", "/zarr/points"] {
        let (st, allow, _) = get_req(&engine, &format!("{path}?url={big_url}")).await;
        assert_eq!(st, StatusCode::METHOD_NOT_ALLOWED, "{path} should return 405 on GET");
        assert_eq!(allow.as_deref(), Some("POST"), "{path} should return Allow: POST");
    }

    let _ = std::fs::remove_dir_all(&tmp);
}
