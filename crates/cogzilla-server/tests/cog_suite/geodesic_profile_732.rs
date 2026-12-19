//! Integration tests for WGS84 geodesic transect & elevation profile endpoint
//! `POST /*/profile` (#732) across `/cog`, `/stac`, `/mosaicjson`, and `/zarr`,
//! covering Karney/Vincenty arc length & curvature, `samples=` / `step_m=` / `mode=native`,
//! automatic COG overview & Zarr multiscale level selection via `ds_m`, antimeridian lines,
//! `MultiLineString` `part_breaks`, `404` out-of-bounds vs partial `null`, and `405 Allow: POST`.

use crate::common;
use std::path::Path;

use common::{
    Grid4326, TempDir, get, get_ok_json, post_json, test_engine, write_stac_item_json,
    write_tiled_f32_cog,
};

use cogzilla_catalog::catalog::tile_to_quadkey;
use cogzilla_proj::{CrsModel, geodesic_inverse};
use cogzilla_tiler::profile::select_cog_profile_ifd;
use cogzilla_zarr::fixture::ZarrFixtureBuilder;
use hyper::StatusCode;
use serde_json::json;

/// Write a 2-level OME-Zarr v3 multiscale store (`0/temp` 64x64 -> 100.0, `1/temp` 16x16 -> 200.0).
fn write_multiscale_zarr_v3(dir: &Path, origin_lon: f64, origin_lat: f64, px_deg: f64) {
    let mut b = ZarrFixtureBuilder::v3().group_attrs(
        json!({ "multiscales": [{ "name": "temp", "datasets": [{ "path": "0" }, { "path": "1" }] }] }),
    );
    for (lvl, dim, scale, fill) in [
        ("0", 64u32, px_deg, 100.0_f32),
        ("1", 16u32, px_deg * 4.0, 200.0_f32),
    ] {
        let d = u64::from(dim);
        let raw: Vec<u8> = (0..(dim * dim)).flat_map(|_| fill.to_le_bytes()).collect();
        let xs: Vec<u8> = (0..dim)
            .flat_map(|i| (origin_lon + (i as f64 + 0.5) * scale).to_le_bytes())
            .collect();
        let ys: Vec<u8> = (0..dim)
            .flat_map(|i| (origin_lat - (i as f64 + 0.5) * scale).to_le_bytes())
            .collect();
        b = b
            .group(lvl, json!({}))
            .array_meta(&format!("{lvl}/temp"), &[d, d], &[d, d], "float32", &["y", "x"], json!("NaN"), json!({ "crs": "EPSG:4326", "transform": [scale, 0.0, origin_lon, 0.0, -scale, origin_lat] }))
            .chunk(&format!("{lvl}/temp"), &[0, 0], raw)
            .array_meta(&format!("{lvl}/x"), &[d], &[d], "float64", &["x"], json!("NaN"), json!({ "units": "degrees_east" }))
            .chunk(&format!("{lvl}/x"), &[0], xs)
            .array_meta(&format!("{lvl}/y"), &[d], &[d], "float64", &["y"], json!("NaN"), json!({ "units": "degrees_north" }))
            .chunk(&format!("{lvl}/y"), &[0], ys);
    }
    b.write_to_dir(dir);
}

#[tokio::test]
async fn cog_profile_matches_geodesic_truth_bilinear_parity_and_semicolon_expr() {
    let tmp = TempDir::new("732_cog_profile");
    let b4_path = tmp.join("synth_b4.tif");
    write_tiled_f32_cog(
        &b4_path,
        Grid4326 {
            width: 256,
            height: 256,
            origin_lon: -122.6,
            origin_lat: 37.9,
            px_w: 0.0003,
            px_h: 0.0003,
        },
        (64, 64),
        |x, y| 7000.0 + (x as f32) * 20.0 + (y as f32) * 15.0,
        None,
    );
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

    let (cx, cy) = (0.5 * (minx + maxx), 0.5 * (miny + maxy));
    // ~2.5 km transect across interior -> samples=128 gives ds_m ~ 19.5m <= 30m base pixel (IFD0 exact parity)
    let (p0, p1) = ([cx - 0.012, cy - 0.008], [cx + 0.012, cy + 0.008]);
    let truth_len = geodesic_inverse(p0[0], p0[1], p1[0], p1[1]).distance_m;

    // 1. Default resampling=bilinear profile with 128 samples + ; expression
    let (st, prof) = post_json(
        &engine,
        &format!("/cog/profile?url={url}&samples=128&expression=b1;b1*2"),
        &json!({ "type": "Feature", "geometry": { "type": "LineString", "coordinates": [p0, p1] }, "properties": {} }),
    ).await;
    assert_eq!(st, StatusCode::OK, "profile failed: {prof}");
    assert_eq!(prof["band_names"], json!(["b1", "b2"]));
    assert_eq!(prof["band_descriptions"], json!(["b1", "b1*2"]));
    assert!(prof.get("part_breaks").is_none());

    let len_m = prof["length_m"].as_f64().unwrap();
    assert!((len_m - truth_len).abs() / truth_len < 1e-6);

    let dists = prof["distances_m"].as_array().unwrap();
    let coords = prof["coordinates"].as_array().unwrap();
    let vals = prof["values"].as_array().unwrap();
    assert_eq!((dists.len(), coords.len(), vals.len()), (128, 128, 128));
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
            match (pr[b].as_f64(), pt[b].as_f64()) {
                (Some(va), Some(vc)) => {
                    assert!((va - vc).abs() < 1e-5, "idx={idx} band={b}: {va} vs {vc}")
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
    let tmp = TempDir::new("732_test");

    // 1. Gradient 64x64 EPSG:4326 COG + step_m + mode=native
    let grad_tif = tmp.join("grad.tif");
    write_tiled_f32_cog(
        &grad_tif,
        Grid4326 {
            width: 64,
            height: 64,
            origin_lon: -122.0,
            origin_lat: 47.0,
            px_w: 0.001,
            px_h: 0.001,
        },
        (32, 32),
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
    assert_eq!(
        (dists[0].as_f64().unwrap(), dists[1].as_f64().unwrap()),
        (0.0, 800.0)
    );
    // Non-multiple step_m MUST append exact final endpoint (`distances_m.last() == length_m`)!
    assert!((dists.last().unwrap().as_f64().unwrap() - len_m).abs() < 1e-6);

    let (st_nat, r_nat) = post_json(
        &engine, &format!("/cog/profile?url={grad_url}&mode=native&resampling=nearest"),
        &json!({ "type": "LineString", "coordinates": [[-121.9955, 46.9945], [-121.9755, 46.9845]] }),
    ).await;
    assert_eq!(st_nat, StatusCode::OK, "mode=native failed: {r_nat}");
    let nat_vals = r_nat["values"].as_array().unwrap();
    assert!(
        nat_vals.len() >= 20,
        "expected cell crossings along 20+ pixels, got {}",
        nat_vals.len()
    );
    assert!(nat_vals.iter().all(|row| row[0].is_f64()));

    // 2. Antimeridian-crossing COG (179.95 .. 180.05) + shortest-arc crossing LineString
    let anti_tif = tmp.join("anti.tif");
    write_tiled_f32_cog(
        &anti_tif,
        Grid4326 {
            width: 100,
            height: 64,
            origin_lon: 179.95,
            origin_lat: 10.05,
            px_w: 0.001,
            px_h: 0.001,
        },
        (64, 64),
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
    assert_eq!(
        st_anti,
        StatusCode::OK,
        "antimeridian profile failed: {r_anti}"
    );
    let anti_len = r_anti["length_m"].as_f64().unwrap();
    assert!(
        anti_len > 6_000.0 && anti_len < 7_200.0,
        "expected ~6.5 km crossing, got {anti_len}"
    );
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
    write_tiled_f32_cog(
        &ovr_tif,
        Grid4326 {
            width: 512,
            height: 512,
            origin_lon: -122.5,
            origin_lat: 47.5,
            px_w: 0.001,
            px_h: 0.001,
        },
        (128, 128),
        |_, _| 100.0,
        Some((64, 64, 200.0)),
    );
    let ovr_url = ovr_tif.to_string_lossy().to_string();
    let cog = engine.store.open_uri(&ovr_url).await.unwrap();
    let crs = engine.get_or_build_crs(&cog).unwrap();
    assert_eq!(select_cog_profile_ifd(&cog, &crs, 50.0), 0);
    assert_eq!(select_cog_profile_ifd(&cog, &crs, 3_000.0), 1);

    let line_50km =
        json!({ "type": "LineString", "coordinates": [[-122.45, 47.25], [-122.05, 47.25]] });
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
    let (mx0, my0) = crs3857.from_lonlat_deg_raw(-121.99, 46.99);
    let (mx1, my1) = crs3857.from_lonlat_deg_raw(-121.95, 46.99);
    let mline = json!({ "type": "LineString", "coordinates": [[mx0, my0], [mx1, my1]] });
    assert_eq!(
        post_json(&engine, &format!("/cog/profile?url={grad_url}"), &mline)
            .await
            .0,
        StatusCode::BAD_REQUEST
    );
    let (st_3857, r_3857) = post_json(
        &engine,
        &format!("/cog/profile?url={grad_url}&coord_crs=EPSG:3857&samples=16"),
        &mline,
    )
    .await;
    assert_eq!(st_3857, StatusCode::OK);
    assert_eq!(r_3857["values"].as_array().unwrap().len(), 16);
}

#[tokio::test]
async fn stac_mosaicjson_zarr_multilinestring_404_and_405_contracts() {
    let engine = test_engine();
    let tmp = TempDir::new("732_families");

    // 1. Self-contained MosaicJSON with two overlapping scenes
    let (tif_a, tif_b) = (tmp.join("a.tif"), tmp.join("b.tif"));
    write_tiled_f32_cog(
        &tif_a,
        Grid4326 {
            width: 64,
            height: 64,
            origin_lon: -122.5,
            origin_lat: 47.5,
            px_w: 0.005,
            px_h: 0.005,
        },
        (32, 32),
        |_, _| 10.0,
        None,
    );
    write_tiled_f32_cog(
        &tif_b,
        Grid4326 {
            width: 64,
            height: 64,
            origin_lon: -122.4,
            origin_lat: 47.5,
            px_w: 0.005,
            px_h: 0.005,
        },
        (32, 32),
        |_, _| 30.0,
        None,
    );

    let tx_min = ((-122.5_f64 + 180.0) / 360.0 * 256.0).floor() as u32;
    let tx_max = ((-122.08_f64 + 180.0) / 360.0 * 256.0).floor() as u32;
    let ty_min = ((1.0
        - (47.5_f64.to_radians().tan() + 1.0 / 47.5_f64.to_radians().cos()).ln()
            / std::f64::consts::PI)
        / 2.0
        * 256.0)
        .floor() as u32;
    let ty_max = ((1.0
        - (47.18_f64.to_radians().tan() + 1.0 / 47.18_f64.to_radians().cos()).ln()
            / std::f64::consts::PI)
        / 2.0
        * 256.0)
        .floor() as u32;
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
            "mosaicjson": "0.0.3", "minzoom": 8, "maxzoom": 14,
            "bounds": [-122.5, 47.18, -122.08, 47.5], "tiles": tiles_map
        }))
        .unwrap(),
    )
    .unwrap();
    let m_url = mj_path.to_string_lossy().to_string();

    // Half inside A only, half inside A+B, plus partial OOB trailing tail -> returns 200 with null tail!
    let (st_mj, r_mj) = post_json(
        &engine, &format!("/mosaicjson/profile?url={m_url}&pixel_selection=mean&samples=16&resampling=nearest"),
        &json!({ "type": "LineString", "coordinates": [[-122.48, 47.35], [-122.30, 47.35], [-121.90, 47.35]] }),
    ).await;
    assert_eq!(st_mj, StatusCode::OK, "mosaic profile failed: {r_mj}");
    let m_vals = r_mj["values"].as_array().unwrap();
    assert_eq!(m_vals[0][0].as_f64(), Some(10.0));
    assert!(m_vals.iter().any(|v| v[0].as_f64() == Some(20.0)));
    assert_eq!(m_vals.last().unwrap(), &json!([null]));

    // Entirely outside mosaic -> 404 Not Found
    assert_eq!(
        post_json(
            &engine,
            &format!("/mosaicjson/profile?url={m_url}"),
            &json!({ "type": "LineString", "coordinates": [[0.0, 0.0], [0.5, 0.5]] })
        )
        .await
        .0,
        StatusCode::NOT_FOUND
    );

    // 2. Zarr multiscale store (`0/temp` = 100.0, `1/temp` = 200.0)
    let zarr_dir = tmp.join("zarr_ms");
    write_multiscale_zarr_v3(&zarr_dir, -122.5, 47.5, 0.005);
    let z_url = zarr_dir.to_string_lossy().to_string();
    let zline =
        json!({ "type": "LineString", "coordinates": [[-122.45, 47.35], [-122.25, 47.35]] });

    // Coarse samples=4 across 25 km -> ds_m ~ 8000 m picks multiscale level `1` (200.0)!
    let (st_zc, r_zc) = post_json(
        &engine,
        &format!("/zarr/profile?url={z_url}&variable=temp&samples=4&resampling=nearest"),
        &zline,
    )
    .await;
    assert_eq!(st_zc, StatusCode::OK, "zarr coarse failed: {r_zc}");
    assert_eq!(r_zc["values"][1][0].as_f64(), Some(200.0));

    // Fine samples=256 -> ds_m ~ 60 m picks base level `0` (100.0)!
    let (st_zf, r_zf) = post_json(
        &engine,
        &format!("/zarr/profile?url={z_url}&variable=temp&samples=256&resampling=nearest"),
        &zline,
    )
    .await;
    assert_eq!(st_zf, StatusCode::OK, "zarr fine failed: {r_zf}");
    assert_eq!(r_zf["values"][10][0].as_f64(), Some(100.0));

    // Completely out-of-bounds Zarr profile -> 404
    assert_eq!(
        post_json(
            &engine,
            &format!("/zarr/profile?url={z_url}&variable=temp&samples=8"),
            &json!({ "type": "LineString", "coordinates": [[10.0, 10.0], [11.0, 11.0]] })
        )
        .await
        .0,
        StatusCode::NOT_FOUND
    );

    // 3. STAC MultiLineString with part_breaks + band expression + 404 OOB
    let (stac_green, stac_red) = (tmp.join("stac_green.tif"), tmp.join("stac_red.tif"));
    let stac_grid = Grid4326 {
        width: 128,
        height: 128,
        origin_lon: -122.5,
        origin_lat: 47.5,
        px_w: 0.5 / 128.0,
        px_h: 0.5 / 128.0,
    };
    write_tiled_f32_cog(
        &stac_green,
        stac_grid,
        (32, 32),
        |x, y| 12_000.0 + (x + y) as f32 * 10.0,
        None,
    );
    write_tiled_f32_cog(
        &stac_red,
        stac_grid,
        (32, 32),
        |x, y| 8_000.0 + (x + y) as f32 * 5.0,
        None,
    );
    let stac_path = tmp.join("synth_stac.json");
    write_stac_item_json(
        &stac_path,
        "synth-732",
        [-122.5, 47.0, -122.0, 47.5],
        &[("green", &stac_green), ("red", &stac_red)],
    );
    let s_url = stac_path.to_string_lossy().to_string();
    let sb = get_ok_json(&engine, &format!("/stac/bounds?url={s_url}")).await;
    let sb = sb["bounds"].as_array().unwrap();
    let cx = 0.5 * (sb[0].as_f64().unwrap() + sb[2].as_f64().unwrap());
    let cy = 0.5 * (sb[1].as_f64().unwrap() + sb[3].as_f64().unwrap());

    let (st_stac, r_stac) = post_json(
        &engine, &format!("/stac/profile?url={s_url}&assets=green&assets=red&expression=(green-red)/(green%2Bred)&samples=32"),
        &json!({ "type": "MultiLineString", "coordinates": [[[cx - 0.05, cy], [cx, cy]], [[cx, cy + 0.03], [cx + 0.05, cy + 0.03]]] }),
    ).await;
    assert_eq!(
        st_stac,
        StatusCode::OK,
        "stac MultiLineString failed: {r_stac}"
    );
    assert_eq!(r_stac["part_breaks"].as_array().unwrap().len(), 2);
    assert_eq!(r_stac["part_breaks"][0].as_u64(), Some(0));
    assert!(r_stac["part_breaks"][1].as_u64().unwrap() > 1);
    assert_eq!(r_stac["values"].as_array().unwrap().len(), 32);

    assert_eq!(
        post_json(
            &engine,
            &format!("/stac/profile?url={s_url}&assets=red"),
            &json!({ "type": "LineString", "coordinates": [[0.0, 0.0], [1.0, 0.0]] })
        )
        .await
        .0,
        StatusCode::NOT_FOUND
    );

    // 4. 405 Method Not Allowed + Allow: POST on GET /*/profile across all 4 families
    let a_url = tif_a.to_string_lossy().to_string();
    for path in [
        "/cog/profile",
        "/stac/profile",
        "/mosaicjson/profile",
        "/zarr/profile",
    ] {
        let r = get(&engine, &format!("{path}?url={a_url}")).await;
        assert_eq!(
            r.status,
            StatusCode::METHOD_NOT_ALLOWED,
            "{path} GET should return 405"
        );
        assert_eq!(
            r.allow(),
            Some("POST"),
            "{path} GET should return Allow: POST"
        );
    }
}
