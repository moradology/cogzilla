//! Integration tests for pure-Rust marching-squares vector GeoJSON isolines (#734):
//! - `GET /{cog,stac,zarr}/contours` (`+0.5` pixel-center accuracy, closed loops, fractional `increment`, `dst_crs`)
//! - `GET /{cog,stac,zarr}/tiles/{tms}/{z}/{x}/{y}.geojson?algorithm=contours` (vertex-aligned `0`-gap seam parity)
//! - Rejection of `.geojson` tiles when `algorithm != contours` (`400`)
//! - Clamping `[minz, maxz]` to finite dataset range BEFORE enforcing `<= 256` levels (`400` on tiny increment)
//! - `405 Allow: GET, HEAD` on non-GET `/contours`.

use crate::common;
use common::{
    Grid4326, TempDir, get, send, test_engine, write_f32_cog_4326, write_stac_item_json,
    write_zarr_v3_f32_4326,
};

use cogzilla_proj::{TileCoord, mercator_to_lonlat_deg, tile_bounds_3857};
use hyper::StatusCode;
use serde_json::Value;

#[tokio::test]
async fn analytical_gaussian_cog_contours_close_topologically_and_avoid_half_px_shift() {
    let engine = test_engine();
    let tmp = TempDir::new("734_hill");

    // 128x128 analytical Gaussian hill centered strictly at (0.0, 0.0) over [-1..1, -1..1]
    let hill_fn =
        |lon: f64, lat: f64| -> f32 { (100.0 * (-4.0 * (lon * lon + lat * lat)).exp()) as f32 };
    let hill_tif = tmp.join("gaussian_hill.tif");
    write_f32_cog_4326(
        &hill_tif,
        Grid4326 {
            width: 128,
            height: 128,
            origin_lon: -1.0,
            origin_lat: 1.0,
            px_w: 2.0 / 128.0,
            px_h: 2.0 / 128.0,
        },
        hill_fn,
    );
    let url = hill_tif.to_string_lossy().to_string();

    // Query with optional bbox omitted (full extent) + explicit 128x128 bilinear grid
    let r = get(
        &engine,
        &format!("/cog/contours?url={url}&increment=20&width=128&height=128&resampling=bilinear"),
    )
    .await;
    let gj = r.json();
    assert_eq!(r.status, StatusCode::OK, "contours failed: {gj}");
    assert_eq!(r.content_type(), Some("application/geo+json"));
    assert_eq!(gj["type"], "FeatureCollection");

    let feats = gj["features"].as_array().unwrap();
    assert_eq!(
        feats.len(),
        4,
        "expected 4 contour levels [20, 40, 60, 80]: {feats:?}"
    );

    for feat in feats {
        assert_eq!(feat["geometry"]["type"], "MultiLineString");
        let target_z = feat["properties"]["elevation"].as_f64().unwrap();
        let rings = feat["geometry"]["coordinates"].as_array().unwrap();
        assert_eq!(rings.len(), 1, "level {target_z} must be 1 closed loop");
        let ring = rings[0].as_array().unwrap();
        assert_eq!(ring.first(), ring.last(), "ring at {target_z} must close");

        // Verify zero +0.5 pixel shift: mean centroid of symmetric circle MUST be ~ (0, 0)!
        let n_unique = ring.len() - 1;
        let mean_lon: f64 = ring[..n_unique]
            .iter()
            .map(|p| p[0].as_f64().unwrap())
            .sum::<f64>()
            / (n_unique as f64);
        let mean_lat: f64 = ring[..n_unique]
            .iter()
            .map(|p| p[1].as_f64().unwrap())
            .sum::<f64>()
            / (n_unique as f64);
        assert!(
            mean_lon.abs() < 1e-4,
            "centroid lon shifted from 0: {mean_lon}"
        );
        assert!(
            mean_lat.abs() < 1e-4,
            "centroid lat shifted from 0: {mean_lat}"
        );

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
    let r_frac = get(
        &engine,
        &format!("/cog/contours?url={url}&increment=12.5&minz=-12000&maxz=8000&max_size=128"),
    )
    .await;
    let gj_frac = r_frac.json();
    assert_eq!(
        r_frac.status,
        StatusCode::OK,
        "fractional increment failed: {gj_frac}"
    );
    let elevs: Vec<f64> = gj_frac["features"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| f["properties"]["elevation"].as_f64().unwrap())
        .collect();
    assert_eq!(elevs, vec![12.5, 25.0, 37.5, 50.0, 62.5, 75.0, 87.5]);

    // Tiny increment (> 256 active levels) MUST fail fast with 400 naming 256!
    let r_cap = get(
        &engine,
        &format!("/cog/contours?url={url}&increment=0.1&max_size=64"),
    )
    .await;
    let err_cap = r_cap.json();
    assert_eq!(
        r_cap.status,
        StatusCode::BAD_REQUEST,
        "expected 400 on >256 levels: {err_cap}"
    );
    assert!(err_cap["detail"].as_str().unwrap().contains("256"));
}

#[tokio::test]
async fn adjacent_geojson_tiles_across_cog_and_zarr_share_exact_boundary_coordinates() {
    let engine = test_engine();
    let tmp = TempDir::new("734_tiles");

    // Two adjacent WebMercatorQuad zoom-8 tiles near Seattle/Mt Rainier: (8, 41, 90) and (8, 42, 90)
    let b_left = tile_bounds_3857(TileCoord::new(8, 41, 90));
    let b_right = tile_bounds_3857(TileCoord::new(8, 42, 90));
    let (lon_min, lat_min) = mercator_to_lonlat_deg(b_left.min_x, b_left.min_y);
    let (lon_seam, _) = mercator_to_lonlat_deg(b_left.max_x, b_left.min_y);
    let (lon_max, lat_max) = mercator_to_lonlat_deg(b_right.max_x, b_right.max_y);

    // Sloped ramp across both tiles: z = 500 + 200 * (lon - lon_min) + 100 * (lat - lat_min)
    let slope_fn = |lon: f64, lat: f64| -> f32 {
        (500.0 + 200.0 * (lon - lon_min) + 100.0 * (lat - lat_min)) as f32
    };
    let span_lon = lon_max - lon_min + 0.2;
    let span_lat = lat_max - lat_min + 0.2;
    let orig_lon = lon_min - 0.1;
    let orig_lat = lat_max + 0.1;

    let slope_tif = tmp.join("slope.tif");
    write_f32_cog_4326(
        &slope_tif,
        Grid4326 {
            width: 128,
            height: 128,
            origin_lon: orig_lon,
            origin_lat: orig_lat,
            px_w: span_lon / 128.0,
            px_h: span_lat / 128.0,
        },
        slope_fn,
    );
    let cog_url = slope_tif.to_string_lossy().to_string();

    // 1. .geojson tile WITHOUT algorithm=contours MUST return 400!
    let r_no_alg = get(
        &engine,
        &format!("/cog/tiles/WebMercatorQuad/8/41/90.geojson?url={cog_url}"),
    )
    .await;
    assert_eq!(
        r_no_alg.status,
        StatusCode::BAD_REQUEST,
        "expected 400 without algorithm=contours: {}",
        r_no_alg.json()
    );

    // 2. COG adjacent .geojson vector tiles MUST agree to < 1e-9 degrees along the shared seam!
    let r_l = get(&engine, &format!("/cog/tiles/WebMercatorQuad/8/41/90.geojson?url={cog_url}&algorithm=contours&increment=50&resampling=bilinear")).await;
    let r_r = get(&engine, &format!("/cog/tiles/WebMercatorQuad/8/42/90.geojson?url={cog_url}&algorithm=contours&increment=50&resampling=bilinear")).await;
    let (gj_l, gj_r) = (r_l.json(), r_r.json());
    assert_eq!(r_l.status, StatusCode::OK, "left tile failed: {gj_l}");
    assert_eq!(r_r.status, StatusCode::OK, "right tile failed: {gj_r}");
    assert_eq!(r_l.content_type(), Some("application/geo+json"));
    assert_eq!(r_r.content_type(), Some("application/geo+json"));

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

    let (seams_l, seams_r) = (find_seam_lats(&gj_l), find_seam_lats(&gj_r));
    assert!(
        !seams_l.is_empty(),
        "expected contour crossings along shared seam lon={lon_seam}"
    );
    assert_eq!(
        seams_l.len(),
        seams_r.len(),
        "left vs right seam count mismatch: {seams_l:?} vs {seams_r:?}"
    );
    for ((zl, latl), (zr, latr)) in seams_l.iter().zip(seams_r.iter()) {
        assert_eq!(zl, zr);
        assert!(
            (latl - latr).abs() < 1e-9,
            "tile seam mismatch at level {zl}: {latl} vs {latr}"
        );
    }

    // 3. Zarr contours + adjacent .geojson tiles parity + 400 without algorithm=contours!
    let zarr_dir = tmp.join("slope_zarr");
    let (zw, zh) = (span_lon / 64.0, span_lat / 64.0);
    write_zarr_v3_f32_4326(
        &zarr_dir,
        "elev",
        Grid4326 {
            width: 64,
            height: 64,
            origin_lon: orig_lon,
            origin_lat: orig_lat,
            px_w: zw,
            px_h: zh,
        },
        (64, 64),
        |gx, gy| {
            slope_fn(
                orig_lon + (gx as f64 + 0.5) * zw,
                orig_lat - (gy as f64 + 0.5) * zh,
            )
        },
    );
    let z_url = zarr_dir.to_string_lossy().to_string();

    let r_z = get(
        &engine,
        &format!("/zarr/contours?url={z_url}&variable=elev&increment=100"),
    )
    .await;
    let gj_z = r_z.json();
    assert_eq!(r_z.status, StatusCode::OK, "zarr contours failed: {gj_z}");
    assert_eq!(r_z.content_type(), Some("application/geo+json"));
    assert!(!gj_z["features"].as_array().unwrap().is_empty());

    assert_eq!(
        get(
            &engine,
            &format!("/zarr/tiles/WebMercatorQuad/8/41/90.geojson?url={z_url}&variable=elev")
        )
        .await
        .status,
        StatusCode::BAD_REQUEST
    );

    let r_zl = get(&engine, &format!("/zarr/tiles/WebMercatorQuad/8/41/90.geojson?url={z_url}&variable=elev&algorithm=contours&increment=50")).await;
    let r_zr = get(&engine, &format!("/zarr/tiles/WebMercatorQuad/8/42/90.geojson?url={z_url}&variable=elev&algorithm=contours&increment=50")).await;
    let (gj_zl, gj_zr) = (r_zl.json(), r_zr.json());
    assert_eq!(
        r_zl.status,
        StatusCode::OK,
        "zarr left tile failed: {gj_zl}"
    );
    assert_eq!(
        r_zr.status,
        StatusCode::OK,
        "zarr right tile failed: {gj_zr}"
    );
    let (z_seams_l, z_seams_r) = (find_seam_lats(&gj_zl), find_seam_lats(&gj_zr));
    assert!(!z_seams_l.is_empty());
    assert_eq!(z_seams_l.len(), z_seams_r.len());
    for ((zl, latl), (zr, latr)) in z_seams_l.iter().zip(z_seams_r.iter()) {
        assert_eq!(zl, zr);
        assert!((latl - latr).abs() < 1e-9);
    }

    // 4. STAC contours with band-math expression + 405 Allow: GET, HEAD on POST /*/contours
    let (stac_green, stac_red) = (tmp.join("stac_green.tif"), tmp.join("stac_red.tif"));
    let stac_grid = Grid4326 {
        width: 64,
        height: 64,
        origin_lon: orig_lon,
        origin_lat: orig_lat,
        px_w: span_lon / 64.0,
        px_h: span_lat / 64.0,
    };
    write_f32_cog_4326(&stac_green, stac_grid, |lon, lat| {
        (10_000.0
            + 3_000.0 * ((lon - orig_lon) / span_lon)
            + 1_500.0 * ((orig_lat - lat) / span_lat)) as f32
    });
    write_f32_cog_4326(&stac_red, stac_grid, |_, _| 10_000.0);
    let stac_path = tmp.join("synth_stac.json");
    write_stac_item_json(
        &stac_path,
        "synth-734",
        [orig_lon, orig_lat - span_lat, orig_lon + span_lon, orig_lat],
        &[("green", &stac_green), ("red", &stac_red)],
    );
    let s_url = stac_path.to_string_lossy().to_string();
    let r_s = get(&engine, &format!("/stac/contours?url={s_url}&assets=green&assets=red&expression=(green-red)/(green%2Bred)&increment=0.01&max_size=128")).await;
    let gj_s = r_s.json();
    assert_eq!(r_s.status, StatusCode::OK, "stac contours failed: {gj_s}");
    assert_eq!(r_s.content_type(), Some("application/geo+json"));
    assert!(!gj_s["features"].as_array().unwrap().is_empty());

    for path in ["/cog/contours", "/stac/contours"] {
        let r_405 = send(&engine, "POST", &format!("{path}?url={cog_url}"), &[], None).await;
        assert_eq!(r_405.status, StatusCode::METHOD_NOT_ALLOWED);
        assert_eq!(r_405.allow(), Some("GET, HEAD"));
    }
}
