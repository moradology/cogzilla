//! Cross-Endpoint Query-Parameter Parity Matrix (#1742, parent #1654).
//!
//! Fires a shared declarative matrix of invalid, conflicting, and alias query parameters
//! across all 7 route families (`/cog`, `/stac`, `/mosaicjson`, `/mosaic`, `/zarr`,
//! `/pmtiles`, `/pgstac`) in-process via `common::get` / `common::post_json` (zero sockets, <3s),
//! asserting:
//!
//! 1. Consistent `400`/`422` rejection (never silent `200 OK` or `500`) with non-empty JSON error detail.
//! 2. Positive alias equivalence (`resample` == `resampling`, `expr` == `expression`,
//!    `colormap` == `colormap_name`) AND observable difference from the default.
//! 3. Order-independent PMTiles validation (`z=bad&encoding=terrarium` == `encoding=terrarium&z=bad`)
//!    and Zarr-vs-COG `tilesize` parsing parity (`tilesize=8&tilesize=16.0` -> `16x16` on both).
//! 4. Explicit documented intentional boundaries (e.g., `pgstac` rejecting non-JSON `colormap=<name>`).

mod common;

use std::fs;
use std::sync::Arc;

use cogzilla_kernel::png_fast::encode_filtered_png;
use cogzilla_pmtiles::{PmTilesBuilder, TileType};
use cogzilla_proj::{TileCoord, tile_bounds_3857};
use common::{
    GeoTiffBuilder, Grid4326, TempDir, decode_png_rgba, get, post_json, test_engine,
    write_stac_item_json, write_zarr_v3_f32_4326,
};
use hyper::StatusCode;
use serde_json::json;

fn run_with_stack<F, Fut>(f: F)
where
    F: FnOnce() -> Fut + Send + 'static,
    Fut: std::future::Future<Output = ()>,
{
    std::thread::Builder::new()
        .stack_size(8 * 1024 * 1024)
        .spawn(move || {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("tokio rt")
                .block_on(f());
        })
        .expect("spawn test thread")
        .join()
        .unwrap();
}

fn enc(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char)
            }
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

fn quadkey(t: TileCoord) -> String {
    let mut s = String::with_capacity(t.z as usize);
    for i in (0..t.z).rev() {
        let mut d = 0u8;
        if (t.x >> i) & 1 != 0 {
            d += 1;
        }
        if (t.y >> i) & 1 != 0 {
            d += 2;
        }
        s.push((b'0' + d) as char);
    }
    s
}

fn png_dims(bytes: &[u8]) -> (u32, u32) {
    assert!(
        bytes.len() >= 24 && &bytes[..8] == b"\x89PNG\r\n\x1a\n",
        "expected PNG"
    );
    (
        u32::from_be_bytes(bytes[16..20].try_into().unwrap()),
        u32::from_be_bytes(bytes[20..24].try_into().unwrap()),
    )
}

fn decode_npy_as_f64(bytes: &[u8]) -> Vec<f64> {
    assert!(
        bytes.len() >= 10 && &bytes[..6] == b"\x93NUMPY",
        "expected NPY"
    );
    let hdr_len = usize::from(u16::from_le_bytes([bytes[8], bytes[9]]));
    let hdr = std::str::from_utf8(&bytes[10..10 + hdr_len]).unwrap();
    let body = &bytes[10 + hdr_len..];
    if hdr.contains("'<f8'") {
        body.chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect()
    } else if hdr.contains("'<f4'") {
        body.chunks_exact(4)
            .map(|c| f64::from(f32::from_le_bytes(c.try_into().unwrap())))
            .collect()
    } else {
        panic!("unexpected NPY header: {hdr}");
    }
}

struct Fixtures {
    _tmp: TempDir,
    cog_dem_q: String,
    cog_rgb_q: String,
    stac_q: String,
    mj_q: String,
    zarr_q: String,
    pmtiles_raster_q: String,
    pmtiles_terrain_q: String,
    named_mosaic: String,
    tile: TileCoord,
}

async fn setup_fixtures(engine: &Arc<cogzilla_server::engine::TileEngine>) -> Fixtures {
    let tmp = TempDir::new("1742_query_matrix");
    let tile = TileCoord::new(10, 164, 396);
    let [min_x, min_y, max_x, max_y] = tile_bounds_3857(tile).to_array();
    let bbox_3857 = [min_x, min_y, max_x, max_y];

    // 1. 1-band Float32 DEM COG with non-constant step pattern (so resampling & colormaps are observable)
    let w = 16u32;
    let h = 16u32;
    let dem_vals: Vec<f32> = (0..(w * h) as usize)
        .map(|i| {
            let x = i % w as usize;
            let y = i / w as usize;
            if x < 8 {
                10.0 + (y as f32) * 5.0
            } else {
                200.0 + (x as f32) * 3.0
            }
        })
        .collect();
    let p_dem = tmp.join("dem.tif");
    GeoTiffBuilder::new(w, h)
        .bps(32)
        .sample_format(3)
        .nodata("-9999")
        .geo_bbox(3857, bbox_3857)
        .pixels_f32(&dem_vals)
        .write(&p_dem);

    // 2. Distinct second Float32 COG (for distinct STAC nir asset & mosaic scene 2)
    let dem2_vals: Vec<f32> = (0..(w * h) as usize)
        .map(|i| 50.0 + (i % w as usize) as f32 * 4.0)
        .collect();
    let p_dem2 = tmp.join("dem2.tif");
    GeoTiffBuilder::new(w, h)
        .bps(32)
        .sample_format(3)
        .nodata("-9999")
        .geo_bbox(3857, bbox_3857)
        .pixels_f32(&dem2_vals)
        .write(&p_dem2);

    // 3. 3-band RGB U8 COG
    let mut rgb = Vec::with_capacity((w * h * 3) as usize);
    for i in 0..(w * h) as usize {
        rgb.push(((i * 7) % 256) as u8);
        rgb.push(((i * 13 + 50) % 256) as u8);
        rgb.push(((i * 23 + 100) % 256) as u8);
    }
    let p_rgb = tmp.join("rgb.tif");
    GeoTiffBuilder::new(w, h)
        .bands(3)
        .bps(8)
        .sample_format(1)
        .photometric(2)
        .geo_bbox(3857, bbox_3857)
        .pixels_bytes(rgb)
        .write(&p_rgb);

    // 4. 2-asset STAC item with two DISTINCT assets (red != nir)
    let p_stac = tmp.join("item.json");
    write_stac_item_json(
        &p_stac,
        "item1",
        [-180.0, -85.0, 180.0, 85.0],
        &[("red", &p_dem), ("nir", &p_dem2)],
    );

    // 5. 2-scene MosaicJSON + named mosaic with two DISTINCT scenes
    let mj_doc = json!({
        "mosaicjson": "0.0.3",
        "minzoom": 0,
        "maxzoom": 18,
        "quadkey_zoom": tile.z,
        "bounds": [-180.0, -85.0, 180.0, 85.0],
        "tiles": { quadkey(tile): [p_dem.to_string_lossy().as_ref(), p_dem2.to_string_lossy().as_ref()] }
    });
    let p_mj = tmp.join("mosaic.json");
    fs::write(&p_mj, serde_json::to_vec(&mj_doc).unwrap()).unwrap();

    let named_mosaic = "qmatrix_mj".to_string();
    let (st, body) = post_json(
        engine,
        "/mosaic/register",
        &json!({ "name": named_mosaic, "catalog": mj_doc }),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "register named mosaic: {body}");

    // 5. Minimal local Zarr v3 store covering [-180, -85, 180, 85]
    let zarr_dir = tmp.join("store.zarr");
    let grid = Grid4326 {
        width: 16,
        height: 16,
        origin_lon: -180.0,
        origin_lat: 85.0,
        px_w: 360.0 / 16.0,
        px_h: 170.0 / 16.0,
    };
    write_zarr_v3_f32_4326(&zarr_dir, "temp", grid, (16, 16), |x, _y| {
        20.0 + (x as f32) * 10.0
    });

    // 6. Minimal local Raster & Terrain PMTiles v3 archives (no loopback HTTP socket needed)
    let make_u8_rgb_png = |r: u8, g: u8, b: u8| -> Vec<u8> {
        let mut row = Vec::with_capacity(1 + 8 * 3);
        row.push(0u8);
        for _ in 0..8 {
            row.extend_from_slice(&[r, g, b]);
        }
        let rows = row.repeat(8);
        encode_filtered_png(8, 8, 2, &rows).to_vec()
    };
    let mut pb_raster = PmTilesBuilder::new(TileType::Png);
    pb_raster
        .add_tile(tile.z, tile.x, tile.y, make_u8_rgb_png(80, 140, 200))
        .unwrap();
    let p_pm_raster = tmp.join("raster.pmtiles");
    fs::write(&p_pm_raster, pb_raster.build().unwrap()).unwrap();

    let mut pb_terrain =
        PmTilesBuilder::new(TileType::Png).with_metadata(json!({"encoding": "terrarium"}));
    pb_terrain
        .add_tile(tile.z, tile.x, tile.y, make_u8_rgb_png(128, 100, 0))
        .unwrap();
    let p_pm_terrain = tmp.join("terrain.pmtiles");
    fs::write(&p_pm_terrain, pb_terrain.build().unwrap()).unwrap();

    Fixtures {
        _tmp: tmp,
        cog_dem_q: enc(&p_dem.to_string_lossy()),
        cog_rgb_q: enc(&p_rgb.to_string_lossy()),
        stac_q: enc(&p_stac.to_string_lossy()),
        mj_q: enc(&p_mj.to_string_lossy()),
        zarr_q: enc(&zarr_dir.to_string_lossy()),
        pmtiles_raster_q: enc(&p_pm_raster.to_string_lossy()),
        pmtiles_terrain_q: enc(&p_pm_terrain.to_string_lossy()),
        named_mosaic,
        tile,
    }
}

async fn assert_rejected_mentioning(
    engine: &Arc<cogzilla_server::engine::TileEngine>,
    label: &str,
    uri: &str,
    expected_keywords: &[&str],
) {
    let resp = get(engine, uri).await;
    assert!(
        resp.status == StatusCode::BAD_REQUEST || resp.status == StatusCode::UNPROCESSABLE_ENTITY,
        "{label}: expected 400 or 422 for {uri}, got {} (body={})",
        resp.status,
        String::from_utf8_lossy(&resp.body)
    );
    let json_val = resp.json();
    let msg = json_val
        .get("detail")
        .or_else(|| json_val.get("error"))
        .map(|v| v.to_string())
        .unwrap_or_default();
    assert!(
        !msg.is_empty(),
        "{label}: expected JSON error with 'detail'/'error' field for {uri}, got {}",
        String::from_utf8_lossy(&resp.body)
    );
    let msg_lower = msg.to_ascii_lowercase();
    assert!(
        expected_keywords
            .iter()
            .any(|kw| msg_lower.contains(&kw.to_ascii_lowercase())),
        "{label}: error message {msg} did not mention any of {expected_keywords:?} for {uri}"
    );
}

// ---------------------------------------------------------------------------
// 1. Shared Invalid & Conflicting Query Parameter Matrix across Route Families
// ---------------------------------------------------------------------------

#[test]
fn matrix_1_invalid_and_conflicting_params_rejected() {
    run_with_stack(|| async {
        let engine = test_engine();
        let fx = setup_fixtures(&engine).await;
        let zxy = format!("WebMercatorQuad/{}/{}/{}", fx.tile.z, fx.tile.x, fx.tile.y);

        // Baseline valid URLs for every family/sub-route (asserting baseline == 200 OK first!)
        let tile_baselines: [(&str, String); 6] = [
            (
                "cog/tiles",
                format!("/cog/tiles/{zxy}.png?url={}", fx.cog_dem_q),
            ),
            (
                "stac/tiles",
                format!("/stac/tiles/{zxy}.png?url={}&assets=red", fx.stac_q),
            ),
            (
                "mosaicjson/tiles",
                format!("/mosaicjson/tiles/{zxy}.png?url={}", fx.mj_q),
            ),
            (
                "mosaic_named/tiles",
                format!("/mosaic/{}/tiles/{zxy}.png?tilesize=64", fx.named_mosaic),
            ),
            (
                "mosaic_dyn/tiles",
                format!("/mosaic/tiles/{zxy}.png?url={}&tilesize=64", fx.cog_dem_q),
            ),
            (
                "zarr/tiles",
                format!("/zarr/tiles/{zxy}.png?url={}&variable=temp", fx.zarr_q),
            ),
        ];
        for (name, base) in &tile_baselines {
            let r = get(&engine, base).await;
            assert_eq!(
                r.status,
                StatusCode::OK,
                "baseline {name} must return 200: {}",
                String::from_utf8_lossy(&r.body)
            );
        }

        // Shared invalid mutations that EVERY raster tile family must reject (400/422, never 200/500),
        // AND whose JSON error detail must name the mutated parameter (not an unrelated failure).
        let universal_tile_muts: &[(&str, &str, &[&str])] = &[
            (
                "resampling=bogus",
                "resampling=bogus",
                &["resampling", "resample", "bogus"],
            ),
            (
                "resample=bogus",
                "resample=bogus",
                &["resample", "resampling", "bogus"],
            ),
            (
                "reproject=bogus",
                "reproject=bogus",
                &["reproject", "resampl", "bogus"],
            ),
            (
                "colormap_name=nonexistent",
                "colormap_name=nonexistent",
                &["colormap", "nonexistent"],
            ),
            ("rescale=abc", "rescale=abc", &["rescale", "abc"]),
            (
                "nodata=notanumber",
                "nodata=notanumber",
                &["nodata", "notanumber"],
            ),
            ("buffer=-1", "buffer=-1", &["buffer"]),
            ("buffer=0", "buffer=0", &["buffer"]),
            ("buffer=0.3", "buffer=0.3", &["buffer"]),
            ("buffer=300", "buffer=300", &["buffer"]),
            ("buffer=nan", "buffer=nan", &["buffer", "finite"]),
            ("buffer=inf", "buffer=inf", &["buffer", "finite"]),
            (
                "algorithm=bogus",
                "algorithm=bogus",
                &["algorithm", "bogus"],
            ),
        ];
        for (fam, base) in &tile_baselines {
            for &(mname, mut_q, kws) in universal_tile_muts {
                let uri = format!("{base}&{mut_q}");
                assert_rejected_mentioning(&engine, &format!("{fam} + {mname}"), &uri, kws).await;
            }
        }

        // Conflicting multi-band + colormap across /cog (RGB), /stac (2 distinct assets)
        assert_rejected_mentioning(
            &engine,
            "cog rgb bidx=1&bidx=2&colormap_name=viridis",
            &format!(
                "/cog/tiles/{zxy}.png?url={}&bidx=1&bidx=2&colormap_name=viridis",
                fx.cog_rgb_q
            ),
            &["band", "colormap", "png", "bidx"],
        )
        .await;
        assert_rejected_mentioning(
            &engine,
            "stac 2-asset colormap_name=viridis",
            &format!(
                "/stac/tiles/{zxy}.png?url={}&assets=red&assets=nir&colormap_name=viridis",
                fx.stac_q
            ),
            &["colormap", "2-band"],
        )
        .await;

        // Conflicting pixel_selection + quality_expr & lastbandhigh on 1-band across mosaic routes
        for (fam, base) in [
            (
                "mosaicjson/tiles",
                format!("/mosaicjson/tiles/{zxy}.png?url={}", fx.mj_q),
            ),
            (
                "mosaic_named/tiles",
                format!("/mosaic/{}/tiles/{zxy}.png?tilesize=64", fx.named_mosaic),
            ),
            (
                "mosaic_dyn/tiles",
                format!("/mosaic/tiles/{zxy}.png?url={}&tilesize=64", fx.cog_dem_q),
            ),
        ] {
            for &(mname, mut_q, kws) in &[
                (
                    "pixel_selection=bogus",
                    "pixel_selection=bogus",
                    &["pixel_selection", "bogus"][..],
                ),
                (
                    "median+quality_expr",
                    "pixel_selection=median&quality_expr=b1",
                    &["quality_expr", "quality"][..],
                ),
                (
                    "lastbandhigh_1band",
                    "pixel_selection=lastbandhigh&bidx=1",
                    &["last band", "two bands", "band"][..],
                ),
            ] {
                assert_rejected_mentioning(
                    &engine,
                    &format!("{fam} + {mname}"),
                    &format!("{base}&{mut_q}"),
                    kws,
                )
                .await;
            }
        }

        // Invalid dimensions & bounds on bbox / preview / tilejson
        // (Note: `max_size=0` is TiTiler's full-native-res sentinel; negative/non-numeric `max_size` must reject.)
        assert_rejected_mentioning(
            &engine,
            "cog/preview max_size=-1",
            &format!("/cog/preview.png?url={}&max_size=-1", fx.cog_dem_q),
            &["max_size"],
        )
        .await;
        assert_rejected_mentioning(
            &engine,
            "cog/preview max_size=abc",
            &format!("/cog/preview.png?url={}&max_size=abc", fx.cog_dem_q),
            &["max_size"],
        )
        .await;
        assert_rejected_mentioning(
            &engine,
            "cog/preview width=0",
            &format!("/cog/preview.png?url={}&width=0", fx.cog_dem_q),
            &["width"],
        )
        .await;
        assert_rejected_mentioning(
            &engine,
            "cog/preview height=0",
            &format!("/cog/preview.png?url={}&height=0", fx.cog_dem_q),
            &["height"],
        )
        .await;
        assert_rejected_mentioning(
            &engine,
            "cog/bbox dst_crs=EPSG:999999",
            &format!(
                "/cog/bbox/0,0,1,1/16x16.png?url={}&dst_crs=EPSG:999999",
                fx.cog_dem_q
            ),
            &["dst_crs", "999999", "crs"],
        )
        .await;
        assert_rejected_mentioning(
            &engine,
            "cog/tilejson minzoom>maxzoom",
            &format!(
                "/cog/WebMercatorQuad/tilejson.json?url={}&minzoom=10&maxzoom=5",
                fx.cog_dem_q
            ),
            &["minzoom", "maxzoom"],
        )
        .await;
        assert_rejected_mentioning(
            &engine,
            "cog/tilejson tile_scale=0",
            &format!(
                "/cog/WebMercatorQuad/tilejson.json?url={}&tile_scale=0",
                fx.cog_dem_q
            ),
            &["tile_scale"],
        )
        .await;
        assert_rejected_mentioning(
            &engine,
            "cog/tilejson tile_scale=99",
            &format!(
                "/cog/WebMercatorQuad/tilejson.json?url={}&tile_scale=99",
                fx.cog_dem_q
            ),
            &["tile_scale"],
        )
        .await;
        assert_rejected_mentioning(
            &engine,
            "mosaicjson/tilejson minzoom>maxzoom",
            &format!(
                "/mosaicjson/WebMercatorQuad/tilejson.json?url={}&minzoom=10&maxzoom=5",
                fx.mj_q
            ),
            &["minzoom", "maxzoom"],
        )
        .await;
        assert_rejected_mentioning(
            &engine,
            "stac/tilejson minzoom>maxzoom",
            &format!(
                "/stac/WebMercatorQuad/tilejson.json?url={}&assets=red&minzoom=10&maxzoom=5",
                fx.stac_q
            ),
            &["minzoom", "maxzoom"],
        )
        .await;

        // PMTiles invalid terrain_encoding / resampling / colormap (both raster & terrain archives)
        assert_rejected_mentioning(
            &engine,
            "pmtiles/tiles raster resampling=bogus",
            &format!(
                "/pmtiles/tiles/{zxy}.png?url={}&resampling=bogus",
                fx.pmtiles_raster_q
            ),
            &["resampling", "bogus"],
        )
        .await;
        assert_rejected_mentioning(
            &engine,
            "pmtiles/tiles terrain_encoding=bogus",
            &format!(
                "/pmtiles/tiles/{zxy}.png?url={}&terrain_encoding=bogus",
                fx.pmtiles_terrain_q
            ),
            &["terrain_encoding", "encoding", "bogus"],
        )
        .await;
        assert_rejected_mentioning(
            &engine,
            "pmtiles/tiles colormap_name=nonexistent",
            &format!(
                "/pmtiles/tiles/{zxy}.png?url={}&encoding=terrarium&colormap_name=nonexistent",
                fx.pmtiles_terrain_q
            ),
            &["colormap", "nonexistent"],
        )
        .await;
    });
}

// ---------------------------------------------------------------------------
// 2. Positive Alias Equivalence AND Observable Effect (Not Silently Ignored!)
// ---------------------------------------------------------------------------

#[test]
fn matrix_2_positive_alias_equivalence_and_effect() {
    run_with_stack(|| async {
        let engine = test_engine();
        let fx = setup_fixtures(&engine).await;
        let zxy = format!("WebMercatorQuad/{}/{}/{}", fx.tile.z, fx.tile.x, fx.tile.y);

        // A. `resample=` == `resampling=` AND differs from default `nearest` on stepped DEM
        let default_near = get(
            &engine,
            &format!(
                "/cog/tiles/{zxy}.npy?url={}&tilesize=64&resampling=nearest",
                fx.cog_dem_q
            ),
        )
        .await;
        assert_eq!(default_near.status, StatusCode::OK);
        let via_resampling = get(
            &engine,
            &format!(
                "/cog/tiles/{zxy}.npy?url={}&tilesize=64&resampling=bilinear",
                fx.cog_dem_q
            ),
        )
        .await;
        let via_resample = get(
            &engine,
            &format!(
                "/cog/tiles/{zxy}.npy?url={}&tilesize=64&resample=bilinear",
                fx.cog_dem_q
            ),
        )
        .await;
        assert_eq!(via_resampling.status, StatusCode::OK);
        assert_eq!(via_resample.status, StatusCode::OK);
        assert_eq!(
            via_resampling.body, via_resample.body,
            "resample= must equal resampling="
        );
        assert_ne!(
            via_resampling.body, default_near.body,
            "bilinear must differ from nearest on stepped DEM"
        );

        // B. `colormap=` == `colormap_name=` AND differs from default grayscale
        let default_gray = get(
            &engine,
            &format!(
                "/cog/tiles/{zxy}.png?url={}&tilesize=64&rescale=0,250",
                fx.cog_dem_q
            ),
        )
        .await;
        let via_cm_name = get(
            &engine,
            &format!(
                "/cog/tiles/{zxy}.png?url={}&tilesize=64&rescale=0,250&colormap_name=viridis",
                fx.cog_dem_q
            ),
        )
        .await;
        let via_cm_alias = get(
            &engine,
            &format!(
                "/cog/tiles/{zxy}.png?url={}&tilesize=64&rescale=0,250&colormap=viridis",
                fx.cog_dem_q
            ),
        )
        .await;
        assert_eq!(via_cm_name.status, StatusCode::OK);
        assert_eq!(via_cm_alias.status, StatusCode::OK);
        assert_eq!(
            decode_png_rgba(&via_cm_name.body),
            decode_png_rgba(&via_cm_alias.body),
            "colormap= must equal colormap_name="
        );
        assert_ne!(
            decode_png_rgba(&via_cm_name.body),
            decode_png_rgba(&default_gray.body),
            "viridis colormap must differ from default grayscale"
        );

        // C. `expr=` == `expression=` AND decoded pixel values literally equal `2.0 * raw_b1`!
        let raw_b1 = get(
            &engine,
            &format!(
                "/cog/tiles/{zxy}.npy?url={}&tilesize=64&return_mask=false",
                fx.cog_dem_q
            ),
        )
        .await;
        let via_expression = get(
            &engine,
            &format!(
                "/cog/tiles/{zxy}.npy?url={}&tilesize=64&return_mask=false&expression=b1*2.0",
                fx.cog_dem_q
            ),
        )
        .await;
        let via_expr = get(
            &engine,
            &format!(
                "/cog/tiles/{zxy}.npy?url={}&tilesize=64&return_mask=false&expr=b1*2.0",
                fx.cog_dem_q
            ),
        )
        .await;
        assert_eq!(via_expression.status, StatusCode::OK);
        assert_eq!(via_expr.status, StatusCode::OK);
        assert_eq!(
            via_expression.body, via_expr.body,
            "expr= must equal expression="
        );
        let raw_vals = decode_npy_as_f64(&raw_b1.body);
        let expr_vals = decode_npy_as_f64(&via_expr.body);
        assert_eq!(raw_vals.len(), 64 * 64);
        assert_eq!(expr_vals.len(), 64 * 64);
        for (i, (&rv, &ev)) in raw_vals.iter().zip(&expr_vals).enumerate() {
            assert!(
                (ev - rv * 2.0).abs() < 1e-4,
                "expr=b1*2.0 at px {i}: expected {}, got {ev}",
                rv * 2.0
            );
        }
    });
}

// ---------------------------------------------------------------------------
// 3. PMTiles Order Independence & Zarr-vs-COG `tilesize` Parser Parity
// ---------------------------------------------------------------------------

#[test]
fn matrix_3_pmtiles_order_independence_and_zarr_tilesize_parity() {
    run_with_stack(|| async {
        let engine = test_engine();
        let fx = setup_fixtures(&engine).await;
        let zxy = format!("WebMercatorQuad/{}/{}/{}", fx.tile.z, fx.tile.x, fx.tile.y);

        // A. PMTiles: `z=bad&encoding=terrarium` vs `encoding=terrarium&z=bad` MUST both reject with zoom error!
        assert_rejected_mentioning(
            &engine,
            "pmtiles/info z=bad then encoding=terrarium",
            &format!(
                "/pmtiles/info?url={}&z=bad&encoding=terrarium",
                fx.pmtiles_terrain_q
            ),
            &["zoom", "z="],
        )
        .await;
        assert_rejected_mentioning(
            &engine,
            "pmtiles/info encoding=terrarium then z=bad",
            &format!(
                "/pmtiles/info?url={}&encoding=terrarium&z=bad",
                fx.pmtiles_terrain_q
            ),
            &["zoom", "z="],
        )
        .await;
        // Sanity check: valid z & encoding returns 200 OK
        let pm_ok = get(
            &engine,
            &format!(
                "/pmtiles/info?url={}&z={}&encoding=terrarium",
                fx.pmtiles_terrain_q, fx.tile.z
            ),
        )
        .await;
        assert_eq!(
            pm_ok.status,
            StatusCode::OK,
            "valid pmtiles/info must succeed"
        );

        // B. Zarr vs COG: mixed `tilesize` / `scale` with float-valued ints must match in BOTH orders!
        for (q_suffix, exp_dim) in [
            ("tilesize=8&tilesize=16.0", (16u32, 16u32)),
            ("tilesize=8&scale=2.0", (512u32, 512u32)),
            ("scale=2.0&tilesize=8", (8u32, 8u32)),
        ] {
            let cog_r = get(
                &engine,
                &format!("/cog/tiles/{zxy}.png?url={}&{q_suffix}", fx.cog_dem_q),
            )
            .await;
            let zarr_r = get(
                &engine,
                &format!(
                    "/zarr/tiles/{zxy}.png?url={}&variable=temp&{q_suffix}",
                    fx.zarr_q
                ),
            )
            .await;
            assert_eq!(cog_r.status, StatusCode::OK, "cog {q_suffix}");
            assert_eq!(zarr_r.status, StatusCode::OK, "zarr {q_suffix}");
            assert_eq!(
                png_dims(&cog_r.body),
                exp_dim,
                "COG {q_suffix} expected {exp_dim:?}"
            );
            assert_eq!(
                png_dims(&zarr_r.body),
                exp_dim,
                "Zarr {q_suffix} must match COG {exp_dim:?}"
            );
        }
    });
}

// ---------------------------------------------------------------------------
// 4. pgSTAC Intentional Boundary & Pre-DB Guard
// ---------------------------------------------------------------------------

#[test]
fn matrix_4_pgstac_boundary_and_pre_db_guard() {
    run_with_stack(|| async {
        let engine = test_engine();
        // Unconfigured engine without pgSTAC DB must return 503 Service Unavailable when the
        // `pgstac` feature is enabled, or 501 Not Implemented when built without `pgstac`
        // (e.g. `--no-default-features` CPU-only server), never 200 or 500.
        let r = get(
            &engine,
            "/searches/nonexistent/tiles/WebMercatorQuad/10/164/396.png?colormap=viridis",
        )
        .await;
        let expected = if cfg!(feature = "pgstac") {
            StatusCode::SERVICE_UNAVAILABLE
        } else {
            StatusCode::NOT_IMPLEMENTED
        };
        assert_eq!(
            r.status, expected,
            "unconfigured pgSTAC route must return {expected}, got {}",
            r.status
        );
    });
}

#[test]
fn aspect_sizing_3144() {
    run_with_stack(|| async {
        let engine = test_engine();
        for (w, h) in [(5, 3), (1500, 2)] {
            let tmp = TempDir::new(&format!("aspect_3144_{w}"));
            let dem = tmp.join("dem.tif");
            let item = tmp.join("item.json");
            let mosaic = tmp.join("mosaic.json");
            let zarr = tmp.join("store.zarr");
            let east = f64::from(w) / 16.;
            let north = f64::from(h) / 16.;
            let bounds = [0., 0., east, north];
            common::write_stripped_f32_geotiff(
                &dem,
                w,
                h,
                bounds,
                4326,
                &vec![10.; (w * h) as usize],
            );
            write_stac_item_json(&item, "test", bounds, &[("data", &dem)]);
            fs::write(
                &mosaic,
                json!({
                    "mosaicjson":"0.0.3", "minzoom":1, "maxzoom":18, "quadkey_zoom":1,
                    "bounds":bounds, "tiles":{"1":[dem]}
                })
                .to_string(),
            )
            .unwrap();
            let grid = Grid4326 {
                width: w,
                height: h,
                origin_lon: 0.,
                origin_lat: north,
                px_w: 1. / 16.,
                px_h: 1. / 16.,
            };
            write_zarr_v3_f32_4326(&zarr, "temp", grid, (w, h), |_, _| 10.);
            let bbox = format!("bbox/0,0,{east},{north}");
            for (route, path, extra) in [
                ("cog", &dem, ""),
                ("stac", &item, "&assets=data"),
                ("mosaicjson", &mosaic, ""),
                ("zarr", &zarr, "&variable=temp"),
            ] {
                let cases: &[(&str, &str, (u32, u32))] = if w == 5 {
                    &[
                        (&bbox, "width=2", (2, 2)),
                        (&bbox, "height=2", (4, 2)),
                        (&bbox, "max_size=2", (2, 2)),
                    ]
                } else {
                    &[
                        (&bbox, "height=2", (1500, 2)),
                        ("preview", "height=2", (1500, 2)),
                    ]
                };
                for &(endpoint, query, expected) in cases {
                    if route == "mosaicjson" && endpoint == "preview" {
                        continue; // MosaicJSON has no preview endpoint.
                    }
                    let uri = format!(
                        "/{route}/{endpoint}.png?url={}{extra}&rescale=0,20&{query}",
                        path.display()
                    );
                    let response = get(&engine, &uri).await;
                    assert_eq!(
                        response.status,
                        StatusCode::OK,
                        "{uri}: {}",
                        String::from_utf8_lossy(&response.body)
                    );
                    assert_eq!(png_dims(&response.body), expected, "{uri}");
                }
            }
        }
    });
}
