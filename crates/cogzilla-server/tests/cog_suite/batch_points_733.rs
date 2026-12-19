//! Integration tests for Morton-ordered sparse block-grouped `POST /*/points` (#733)
//! across `/cog`, `/stac`, `/mosaicjson`, and `/zarr`, plus exact parity with single-point
//! sampling, planar band deduplication, wide-dtype `f64` precision, MosaicJSON `pixel_selection`,
//! §1.7 `coord_crs` validation, pre-fetch caps, and `405 Allow: POST`.

use crate::common;
use common::{
    GeoTiffBuilder, Grid4326, TempDir, get, get_ok_json, post_json, test_engine,
    write_stac_item_json, write_tiled_f32_cog, write_zarr_v3_f32_4326,
};

use cogzilla_kernel::ResampleMode;
use cogzilla_proj::CrsModel;
use cogzilla_tiler::point_batch::{morton2d, normalize_batch_coords, sample_cog_points_at_ifd};
use hyper::StatusCode;
use serde_json::{Value, json};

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
    let tmp = TempDir::new("733_cog_batch");
    let b4_path = tmp.join("synth_b4.tif");
    let mut tiles = Vec::with_capacity(64);
    for ty in 0..8u32 {
        for tx in 0..8u32 {
            let mut tile = Vec::with_capacity(32 * 32 * 2);
            for py in 0..32u32 {
                for px in 0..32u32 {
                    let gx = tx * 32 + px;
                    let gy = ty * 32 + py;
                    let v = (7000 + gx * 40 + gy * 30) as u16;
                    tile.extend_from_slice(&v.to_le_bytes());
                }
            }
            tiles.push(tile);
        }
    }
    GeoTiffBuilder::new(256, 256)
        .bps(16)
        .tiled(32, 32)
        .geo_4326_bbox([-122.8, 37.5, -122.4, 37.9])
        .gdal_metadata(r#"<GDALMetadata><Item name="SCALE" sample="0" role="scale">0.0001</Item><Item name="OFFSET" sample="0" role="offset">-0.1</Item></GDALMetadata>"#)
        .tiles_bytes(tiles)
        .write(&b4_path);
    let url = b4_path.to_string_lossy().to_string();
    let engine = test_engine();

    let bounds_json = get_ok_json(&engine, &format!("/cog/bounds?url={url}")).await;
    let b = bounds_json["bounds"].as_array().unwrap();
    let (minx, miny, maxx, maxy) = (
        b[0].as_f64().unwrap(),
        b[1].as_f64().unwrap(),
        b[2].as_f64().unwrap(),
        b[3].as_f64().unwrap(),
    );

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
            let r = get(&engine, &format!("/cog/point/{lon},{lat}?url={url}")).await;
            if r.status == StatusCode::OK {
                let single = r.json();
                match (single["values"][0].as_f64(), rows[i][0].as_f64()) {
                    (Some(s), Some(bv)) => assert!((s - bv).abs() < 1e-9, "idx={i}: {s} vs {bv}"),
                    (None, None) => {}
                    _ => panic!(
                        "mismatch nullness at {i}: single={single} batch_row={:?}",
                        rows[i]
                    ),
                }
                matched += 1;
            }
        }
    }
    assert!(
        matched > 10,
        "expected interior point matches against GET /cog/point"
    );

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
    assert_eq!(
        st_fc,
        StatusCode::OK,
        "FeatureCollection bilinear failed: {fc_resp}"
    );
    assert_eq!(fc_resp["values"].as_array().unwrap().len(), 5);
}

#[tokio::test]
async fn planar_rgb_dedups_band_blocks_and_wide_dtypes_preserve_f64_precision() {
    let tmp = TempDir::new("733_planar_wide");
    let bbox = [-122.5, 37.5, -122.1, 37.9];

    let planar_path = tmp.join("layout_rgb_planar_f32.tif");
    let mut planar_tiles = Vec::with_capacity(48);
    for band in 0..3u32 {
        let base = (band + 1) as f32 * 100.0;
        for ty in 0..4u32 {
            for tx in 0..4u32 {
                let mut tile = Vec::with_capacity(16 * 16 * 4);
                for py in 0..16u32 {
                    for px in 0..16u32 {
                        let gx = tx * 16 + px;
                        let gy = ty * 16 + py;
                        let v = base + gx as f32 + gy as f32 * 0.1;
                        tile.extend_from_slice(&v.to_le_bytes());
                    }
                }
                planar_tiles.push(tile);
            }
        }
    }
    GeoTiffBuilder::new(64, 64)
        .bands(3)
        .bps(32)
        .sample_format(3)
        .photometric(2)
        .planar(2)
        .tiled(16, 16)
        .geo_4326_bbox(bbox)
        .tiles_bytes(planar_tiles)
        .write(&planar_path);

    let f64_path = tmp.join("dtype_float64.tif");
    let f64_vals: Vec<f64> = (0..32 * 32)
        .map(|i| 12_345_678_901.234_568 + (i as f64) * 0.125)
        .collect();
    GeoTiffBuilder::new(32, 32)
        .geo_4326_bbox(bbox)
        .pixels_f64(&f64_vals)
        .write(&f64_path);

    let i32_path = tmp.join("dtype_int32.tif");
    let i32_vals: Vec<i32> = (0..32 * 32).map(|i| 16_777_217 + i).collect();
    GeoTiffBuilder::new(32, 32)
        .geo_4326_bbox(bbox)
        .pixels_i32(&i32_vals)
        .write(&i32_path);

    let engine = test_engine();
    let p_url = planar_path.to_string_lossy().to_string();
    let cog = engine.store.open_uri(&p_url).await.unwrap();
    let pb = get_ok_json(&engine, &format!("/cog/bounds?url={p_url}")).await;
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
        &engine.tiler,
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
        &engine.tiler,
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
        "expected planar bidx=[2] ({}) < 3 bands ({})",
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
        let w_url = wide_path
            .canonicalize()
            .unwrap()
            .to_string_lossy()
            .to_string();
        let wb = get_ok_json(&engine, &format!("/cog/bounds?url={w_url}")).await;
        let wb = wb["bounds"].as_array().unwrap();
        let cx = 0.5 * (wb[0].as_f64().unwrap() + wb[2].as_f64().unwrap());
        let cy = 0.5 * (wb[1].as_f64().unwrap() + wb[3].as_f64().unwrap());
        let s = get_ok_json(&engine, &format!("/cog/point/{cx},{cy}?url={w_url}")).await;
        let (st_b, b) = post_json(
            &engine,
            &format!("/cog/points?url={w_url}&resampling=nearest"),
            &json!({ "coordinates": [[cx, cy]] }),
        )
        .await;
        assert_eq!(st_b, StatusCode::OK);
        let (sv, bv) = (
            s["values"][0].as_f64().unwrap(),
            b["values"][0][0].as_f64().unwrap(),
        );
        assert!(
            (sv - bv).abs() < 1e-9,
            "wide dtype f64 mismatch: {sv} vs {bv}"
        );
    }
}

#[tokio::test]
async fn stac_mosaicjson_zarr_and_coord_crs_work_end_to_end() {
    let engine = test_engine();
    let tmp = TempDir::new("733_test");

    // 1. Self-contained synthetic overlapping GeoTIFFs for MosaicJSON pixel_selection tests
    let (tif_a, tif_b) = (tmp.join("scene_a.tif"), tmp.join("scene_b.tif"));
    write_tiled_f32_cog(
        &tif_a,
        Grid4326 {
            width: 64,
            height: 64,
            origin_lon: -122.5,
            origin_lat: 38.0,
            px_w: 0.005,
            px_h: 0.005,
        },
        (16, 16),
        |x, y| 10.0 + (x as f32) * 0.1 + (y as f32) * 0.01,
        None,
    );
    write_tiled_f32_cog(
        &tif_b,
        Grid4326 {
            width: 64,
            height: 64,
            origin_lon: -122.4,
            origin_lat: 38.0,
            px_w: 0.005,
            px_h: 0.005,
        },
        (16, 16),
        |_, _| 30.0,
        None,
    );

    let mosaic_path = tmp.join("mosaic.json");
    let tx_min = ((-122.5_f64 + 180.0) / 360.0 * 256.0).floor() as u32;
    let tx_max = ((-122.08_f64 + 180.0) / 360.0 * 256.0).floor() as u32;
    let ty_min = ((1.0
        - (38.0_f64.to_radians().tan() + 1.0 / 38.0_f64.to_radians().cos()).ln()
            / std::f64::consts::PI)
        / 2.0
        * 256.0)
        .floor() as u32;
    let ty_max = ((1.0
        - (37.68_f64.to_radians().tan() + 1.0 / 37.68_f64.to_radians().cos()).ln()
            / std::f64::consts::PI)
        / 2.0
        * 256.0)
        .floor() as u32;
    let mut tiles_map = serde_json::Map::new();
    for ty in ty_min..=ty_max {
        for tx in tx_min..=tx_max {
            let qk = cogzilla_catalog::catalog::tile_to_quadkey(8, tx, ty);
            tiles_map.insert(
                qk,
                json!([tif_a.to_string_lossy(), tif_b.to_string_lossy()]),
            );
        }
    }
    let mosaic_doc = json!({
        "mosaicjson": "0.0.3", "minzoom": 8, "maxzoom": 14,
        "bounds": [-122.5, 37.68, -122.08, 38.0], "tiles": tiles_map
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
    assert_eq!(r_first["values"][2], json!([null]));
    assert!((v_first_0 - 10.0).abs() < 4.0 && (v_first_1 - 10.0).abs() < 4.0);

    let (st_mean, r_mean) = post_json(
        &engine,
        &format!("/mosaicjson/points?url={m_url}&pixel_selection=mean&resampling=nearest"),
        &test_pts,
    )
    .await;
    assert_eq!(st_mean, StatusCode::OK);
    assert!((r_mean["values"][0][0].as_f64().unwrap() - 0.5 * (v_first_0 + 30.0)).abs() < 1e-4);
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
    write_zarr_v3_f32_4326(
        &zarr_dir,
        "temp",
        Grid4326 {
            width: 64,
            height: 64,
            origin_lon: -122.5,
            origin_lat: 38.0,
            px_w: 0.005,
            px_h: 0.005,
        },
        (16, 16),
        |gx, gy| (gy as f32) * 100.0 + (gx as f32),
    );
    let z_url = zarr_dir.to_string_lossy().to_string();

    let (st_z, r_z) = post_json(
        &engine,
        &format!("/zarr/points?url={z_url}&variable=temp&resampling=nearest"),
        &json!({ "coordinates": [[-122.45, 37.95], [10.0, 10.0]] }),
    )
    .await;
    assert_eq!(st_z, StatusCode::OK, "zarr batch failed: {r_z}");
    let z0 = r_z["values"][0][0].as_f64().unwrap();
    assert!(
        (z0 - 1010.0).abs() < 1e-6,
        "expected cell (10, 10) = 1010, got {z0}"
    );
    assert_eq!(r_z["values"][1], json!([null]));

    // Exact match against GET /zarr/point/{lon},{lat}
    let r_zp = get_ok_json(
        &engine,
        &format!("/zarr/point/-122.45,37.95?url={z_url}&variable=temp"),
    )
    .await;
    assert!((r_zp["values"][0].as_f64().unwrap() - z0).abs() < 1e-6);

    // WebMercator EPSG:3857 coordinate input via `?coord_crs=EPSG:3857` and GeoJSON `"crs"` member
    let (mx, my) = CrsModel::from_epsg(3857)
        .unwrap()
        .from_lonlat_deg_raw(-122.45, 37.95);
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
        &json!({ "type": "MultiPoint", "crs": { "type": "name", "properties": { "name": "EPSG:3857" } }, "coordinates": [[mx, my]] }),
    ).await;
    assert_eq!(st_gj_crs, StatusCode::OK);
    assert!((r_gj_crs["values"][0][0].as_f64().unwrap() - z0).abs() < 1e-6);

    // 3. STAC multi-asset NDVI batch points
    let stac_green = tmp.join("stac_green.tif");
    let stac_red = tmp.join("stac_red.tif");
    let stac_grid = Grid4326 {
        width: 64,
        height: 64,
        origin_lon: -122.5,
        origin_lat: 38.0,
        px_w: 0.005,
        px_h: 0.005,
    };
    write_tiled_f32_cog(
        &stac_green,
        stac_grid,
        (16, 16),
        |x, y| 12_000.0 + (x + y) as f32 * 10.0,
        None,
    );
    write_tiled_f32_cog(
        &stac_red,
        stac_grid,
        (16, 16),
        |x, y| 8_000.0 + (x + y) as f32 * 5.0,
        None,
    );
    let stac_path = tmp.join("synth_stac.json");
    write_stac_item_json(
        &stac_path,
        "synth-stac",
        [-122.5, 37.68, -122.18, 38.0],
        &[("green", &stac_green), ("red", &stac_red)],
    );
    let s_url = stac_path.to_string_lossy().to_string();
    let sb = get_ok_json(&engine, &format!("/stac/bounds?url={s_url}")).await;
    let sb = sb["bounds"].as_array().unwrap();
    let cx = 0.5 * (sb[0].as_f64().unwrap() + sb[2].as_f64().unwrap());
    let cy = 0.5 * (sb[1].as_f64().unwrap() + sb[3].as_f64().unwrap());
    let (st_stac, r_stac) = post_json(
        &engine,
        &format!("/stac/points?url={s_url}&assets=green&assets=red&expression=(green-red)/(green%2Bred)&resampling=nearest"),
        &json!({ "coordinates": [[cx, cy], [cx + 0.01, cy + 0.01]] }),
    ).await;
    assert_eq!(st_stac, StatusCode::OK, "stac points failed: {r_stac}");
    assert_eq!(r_stac["band_names"], json!(["b1"]));
    let nd = r_stac["values"][0][0].as_f64().unwrap();
    assert!(
        (-1.0..=1.0).contains(&nd),
        "unexpected normalized difference {nd}"
    );
}

#[tokio::test]
async fn batch_points_enforces_error_contracts_400_caps_and_405() {
    let engine = test_engine();
    let tmp = TempDir::new("733_caps");

    // 24x24 = 576 tiles (16x16 each) -> exceeds default COGZILLA_MAX_BATCH_BLOCKS (512)
    let big_cog = tmp.join("many_tiles.tif");
    write_tiled_f32_cog(
        &big_cog,
        Grid4326 {
            width: 384,
            height: 384,
            origin_lon: -122.5,
            origin_lat: 38.0,
            px_w: 0.001,
            px_h: 0.001,
        },
        (16, 16),
        |x, y| (x + y) as f32,
        None,
    );
    let big_url = big_cog.to_string_lossy().to_string();

    // 1. §1.7 Fail-fast 400 when projected coordinates are passed without coord_crs
    let (st_400_crs, err_crs) = post_json(
        &engine,
        &format!("/cog/points?url={big_url}"),
        &json!({ "coordinates": [[500_000.0, 4_000_000.0]] }),
    )
    .await;
    assert_eq!(
        st_400_crs,
        StatusCode::BAD_REQUEST,
        "expected 400 on projected coords without coord_crs: {err_crs}"
    );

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
    assert_eq!(
        st_400_blk,
        StatusCode::BAD_REQUEST,
        "expected 400 on >512 blocks: {err_blk}"
    );

    // 3. Direct unit cap check for COGZILLA_MAX_BATCH_POINTS enforcement
    assert!(normalize_batch_coords(&[[0.0, 0.0]; 6], None, 5).is_err());

    // 4. 405 Method Not Allowed + Allow: POST for GET on every /*/points family
    for path in [
        "/cog/points",
        "/stac/points",
        "/mosaicjson/points",
        "/zarr/points",
    ] {
        let r = get(&engine, &format!("{path}?url={big_url}")).await;
        assert_eq!(
            r.status,
            StatusCode::METHOD_NOT_ALLOWED,
            "{path} should return 405 on GET"
        );
        assert_eq!(r.allow(), Some("POST"), "{path} should return Allow: POST");
    }
}
