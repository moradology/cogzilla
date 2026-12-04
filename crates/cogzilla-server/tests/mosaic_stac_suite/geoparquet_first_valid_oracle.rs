//! Empirical Oracle #1: GeoParquet `pixel_selection=first` must never prune a rear scene
//! whose valid pixels are needed to fill nodata holes in a front scene that merely shares
//! the same catalog bbox/footprint.

use crate::common;
use std::sync::Arc;

use cogzilla_catalog::geoparquet::test_fixtures::build_custom_stac_geoparquet;
use common::{MockHttpRangeServer, get, post_json};
use hyper::StatusCode;
use serde_json::json;

const NODATA: f32 = -9999.0;
const VAL_A: f32 = 17.0;
const VAL_B: f32 = 93.0;

fn mk_quadrant_cog(bbox: [f64; 4], w: u32, h: u32, is_scene_a: bool) -> Vec<u8> {
    let mut pixels = vec![NODATA; (w as usize) * (h as usize)];
    let half_r = (h / 2) as usize;
    let half_c = (w / 2) as usize;
    for r in 0..(h as usize) {
        for c in 0..(w as usize) {
            let valid = if is_scene_a {
                // Scene A valid in top-left (both) and top-right (front-only).
                r < half_r
            } else {
                // Scene B valid in top-left (both) and bottom-left (rear-only).
                c < half_c
            };
            if valid {
                pixels[r * (w as usize) + c] = if is_scene_a { VAL_A } else { VAL_B };
            }
        }
    }
    common::GeoTiffBuilder::new(w, h)
        .geo_4326_bbox(bbox)
        .nodata("-9999")
        .pixels_f32(&pixels)
        .build()
}

/// Minimal `.npy` decoder for `(2, H, W)` `<f4` (band 0 = data, band 1 = mask).
fn decode_npy_f32_2band(bytes: &[u8], expected_h: usize, expected_w: usize) -> (Vec<f32>, Vec<f32>) {
    assert!(bytes.len() > 10 && &bytes[0..6] == b"\x93NUMPY", "not a valid NPY payload");
    let major = bytes[6];
    let (hdr_len, hdr_start) = if major == 1 {
        (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10)
    } else {
        (
            u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
            12,
        )
    };
    let hdr = std::str::from_utf8(&bytes[hdr_start..hdr_start + hdr_len]).unwrap();
    let expected_shape = format!("(2, {expected_h}, {expected_w})");
    assert!(
        hdr.contains(&expected_shape) && hdr.contains("<f4"),
        "unexpected NPY header: {hdr}"
    );
    let data_bytes = &bytes[hdr_start + hdr_len..];
    let plane_len = expected_h * expected_w;
    assert_eq!(data_bytes.len(), 2 * plane_len * 4);
    let vals: Vec<f32> = data_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    (vals[..plane_len].to_vec(), vals[plane_len..].to_vec())
}

fn run_on_large_stack<F>(f: F)
where
    F: std::future::Future<Output = ()> + Send + 'static,
{
    let handle = std::thread::Builder::new()
        .stack_size(8 * 1024 * 1024)
        .spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            rt.block_on(f);
        })
        .unwrap();
    handle.join().unwrap();
}

#[test]
fn geoparquet_first_valid_never_prunes_rear_scene_needed_for_nodata_holes() {
    run_on_large_stack(geoparquet_first_valid_impl());
}

async fn geoparquet_first_valid_impl() {
    let srv = MockHttpRangeServer::start().await;

    // 1) Exact 1:1 16x16 bbox fixture: [0, 0, 16, 16]
    let bbox = [0.0, 0.0, 16.0, 16.0];
    let url_a = srv
        .put("/quad_a.tif", mk_quadrant_cog(bbox, 16, 16, true), "\"a1\"")
        .await;
    let url_b = srv
        .put("/quad_b.tif", mk_quadrant_cog(bbox, 16, 16, false), "\"b1\"")
        .await;

    let (gp_ab_bytes, _) = build_custom_stac_geoparquet(&[(bbox, url_a.as_str()), (bbox, url_b.as_str())]);
    let (gp_ba_bytes, _) = build_custom_stac_geoparquet(&[(bbox, url_b.as_str()), (bbox, url_a.as_str())]);
    let (gp_a_bytes, _) = build_custom_stac_geoparquet(&[(bbox, url_a.as_str())]);

    let gp_ab_url = srv.put("/gp_ab.parquet", gp_ab_bytes, "\"gp-ab\"").await;
    let gp_ba_url = srv.put("/gp_ba.parquet", gp_ba_bytes, "\"gp-ba\"").await;
    let gp_a_url = srv.put("/gp_a.parquet", gp_a_bytes, "\"gp-a\"").await;

    let engine = Arc::new(cogzilla_server::TileEngine::new(8 * 1024 * 1024));

    for (name, url) in [
        ("gp_quad_ab", &gp_ab_url),
        ("gp_quad_ba", &gp_ba_url),
        ("gp_quad_a", &gp_a_url),
    ] {
        let (st, _) = Box::pin(post_json(
            &engine,
            "/mosaic/register",
            &json!({
                "name": name,
                "geoparquet_url": url,
                "assets": ["visual"],
            }),
        ))
        .await;
        assert_eq!(st, StatusCode::OK, "register {name}");
    }

    // Check [A, B], [B, A], and [A] on exact 16x16 bbox with pixel_selection=first.
    let fetch = |name: &'static str| {
        let engine = Arc::clone(&engine);
        async move {
            let uri = format!(
                "/mosaic/{name}/bbox/0,0,16,16.npy?width=16&height=16&resampling=nearest&pixel_selection=first"
            );
            let resp = Box::pin(get(&engine, &uri)).await;
            assert_eq!(resp.status, StatusCode::OK, "GET {uri}");
            decode_npy_f32_2band(&resp.body, 16, 16)
        }
    };

    let (ab_data, ab_mask) = fetch("gp_quad_ab").await;
    let (ba_data, ba_mask) = fetch("gp_quad_ba").await;
    let (a_data, a_mask) = fetch("gp_quad_a").await;

    for r in 0..16usize {
        for c in 0..16usize {
            let idx = r * 16 + c;
            let a_valid = r < 8;
            let b_valid = c < 8;

            // Expected [A, B] first-valid fold:
            let exp_ab_valid = a_valid || b_valid;
            let exp_ab_val = if a_valid { VAL_A } else { VAL_B };
            assert_eq!(
                ab_mask[idx] > 0.0,
                exp_ab_valid,
                "gp_quad_ab mask mismatch at ({r},{c}): a_valid={a_valid} b_valid={b_valid} got mask={} val={}",
                ab_mask[idx],
                ab_data[idx]
            );
            if exp_ab_valid {
                assert_eq!(
                    ab_data[idx], exp_ab_val,
                    "gp_quad_ab value mismatch at ({r},{c})"
                );
            }

            // Expected [B, A] swapped fold: ONLY both-valid cells change value!
            let exp_ba_valid = b_valid || a_valid;
            let exp_ba_val = if b_valid { VAL_B } else { VAL_A };
            assert_eq!(
                ba_mask[idx] > 0.0,
                exp_ba_valid,
                "gp_quad_ba mask mismatch at ({r},{c})"
            );
            if exp_ba_valid {
                assert_eq!(
                    ba_data[idx], exp_ba_val,
                    "gp_quad_ba value mismatch at ({r},{c})"
                );
                if a_valid && b_valid {
                    assert_ne!(ab_data[idx], ba_data[idx], "both-valid cell ({r},{c}) must swap");
                } else {
                    assert_eq!(ab_data[idx], ba_data[idx], "single-valid cell ({r},{c}) must stay invariant");
                }
            }

            // Expected [A]-only: ONLY rear-only cells lose validity!
            assert_eq!(
                a_mask[idx] > 0.0,
                a_valid,
                "gp_quad_a mask mismatch at ({r},{c})"
            );
            if a_valid {
                assert_eq!(a_data[idx], VAL_A, "gp_quad_a value mismatch at ({r},{c})");
            }
        }
    }

    // 2) Also verify the WebMercator XYZ /tiles path (where SampleGrid has mercator_rows=true).
    let tile_bbox = [-2.0, -2.0, 48.0, 44.0];
    let t_url_a = srv
        .put("/tile_quad_a.tif", mk_quadrant_cog(tile_bbox, 64, 64, true), "\"ta1\"")
        .await;
    let t_url_b = srv
        .put("/tile_quad_b.tif", mk_quadrant_cog(tile_bbox, 64, 64, false), "\"tb1\"")
        .await;
    let (gp_tile_bytes, _) = build_custom_stac_geoparquet(&[
        (tile_bbox, t_url_a.as_str()),
        (tile_bbox, t_url_b.as_str()),
    ]);
    let gp_tile_url = srv.put("/gp_tile_ab.parquet", gp_tile_bytes, "\"gpt-1\"").await;

    let (st, _) = Box::pin(post_json(
        &engine,
        "/mosaic/register",
        &json!({
            "name": "gp_tile_ab",
            "geoparquet_url": gp_tile_url,
            "assets": ["visual"],
        }),
    ))
    .await;
    assert_eq!(st, StatusCode::OK);

    let r_tile = Box::pin(get(
        &engine,
        "/mosaic/gp_tile_ab/tiles/WebMercatorQuad/3/4/3.npy?resampling=nearest&pixel_selection=first",
    ))
    .await;
    assert_eq!(r_tile.status, StatusCode::OK);
    let (t_data, t_mask) = decode_npy_f32_2band(&r_tile.body, 256, 256);
    let count_a = t_data
        .iter()
        .zip(t_mask.iter())
        .filter(|&(&v, &m)| m > 0.0 && v == VAL_A)
        .count();
    let count_b = t_data
        .iter()
        .zip(t_mask.iter())
        .filter(|&(&v, &m)| m > 0.0 && v == VAL_B)
        .count();
    let count_invalid = t_mask.iter().filter(|&&m| m <= 0.0).count();
    assert!(
        count_a > 1000 && count_b > 1000 && count_invalid > 1000,
        "tile 3/4/3 must contain front-valid ({count_a}), rear-only-valid ({count_b}), and neither-valid ({count_invalid}) pixels"
    );
    // Top-left pixel (both A and B valid) must come from front scene A, not rear scene B.
    assert!(
        t_mask[0] > 0.0 && t_data[0] == VAL_A,
        "top-left pixel of tile 3/4/3 must pick front scene A ({VAL_A}), got val={} mask={}",
        t_data[0],
        t_mask[0]
    );

    // 3) Verify WebP and JPEG also fall back to rear scene B (regression for `_ => false` skip).
    for ext in ["webp", "jpg"] {
        let uri = format!(
            "/mosaic/gp_tile_ab/tiles/WebMercatorQuad/3/4/3.{ext}?resampling=nearest&pixel_selection=first&rescale=0,100&colormap=viridis"
        );
        let r = Box::pin(get(&engine, &uri)).await;
        assert_eq!(r.status, StatusCode::OK, "GET {uri}");
        let x_assets = r
            .headers
            .get("x-assets")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        assert!(
            x_assets.contains("tile_quad_a.tif") && x_assets.contains("tile_quad_b.tif"),
            "{ext} tile 3/4/3 must include both front and rear scenes in X-Assets, got: {x_assets:?}"
        );
    }

    // 4) 3-scene ordered-prefix counterexample:
    //    - A covers the left half [-2, -2, 25, 44] with a nodata hole in its lower half
    //    - B covers the SAME left half [-2, -2, 25, 44] with valid value 20.0 everywhere
    //    - C covers the FULL tile [-2, -2, 48, 44] with valid value 30.0 everywhere
    //    Skipping B because A already covered the left footprint returns [A, C] (100% filled!),
    //    putting 30.0 in A's left-half hole where first-valid requires 20.0!
    let left_bbox = [-2.0, -2.0, 25.0, 44.0];
    let full_bbox = [-2.0, -2.0, 48.0, 44.0];
    let mk_const = |b: [f64; 4], v: f32| {
        common::GeoTiffBuilder::new(64, 64)
            .geo_4326_bbox(b)
            .nodata("-9999")
            .pixels_f32(&vec![v; 64 * 64])
            .build()
    };
    let u3_a = srv
        .put("/three_a.tif", mk_quadrant_cog(left_bbox, 64, 64, true), "\"3a\"")
        .await;
    let u3_b = srv.put("/three_b.tif", mk_const(left_bbox, 20.0), "\"3b\"").await;
    let u3_c = srv.put("/three_c.tif", mk_const(full_bbox, 30.0), "\"3c\"").await;
    let (gp_3_bytes, _) = build_custom_stac_geoparquet(&[
        (left_bbox, u3_a.as_str()),
        (left_bbox, u3_b.as_str()),
        (full_bbox, u3_c.as_str()),
    ]);
    let gp_3_url = srv.put("/gp_three.parquet", gp_3_bytes, "\"gp3\"").await;
    let (st3, _) = Box::pin(post_json(
        &engine,
        "/mosaic/register",
        &json!({
            "name": "gp_three_ordered",
            "geoparquet_url": gp_3_url,
            "assets": ["visual"],
        }),
    ))
    .await;
    assert_eq!(st3, StatusCode::OK);

    let r_three = Box::pin(get(
        &engine,
        "/mosaic/gp_three_ordered/tiles/WebMercatorQuad/3/4/3.npy?resampling=nearest&pixel_selection=first",
    ))
    .await;
    assert_eq!(r_three.status, StatusCode::OK);
    let (d3, m3) = decode_npy_f32_2band(&r_three.body, 256, 256);
    assert!(m3.iter().all(|&m| m > 0.0), "3-scene tile must be 100% valid");
    let count_20 = d3.iter().filter(|&&v| v == 20.0).count();
    let count_30 = d3.iter().filter(|&&v| v == 30.0).count();
    assert!(
        count_20 > 1000 && count_30 > 1000,
        "scene B (20.0) must fill scene A's left-half holes before scene C (30.0); got count_20={count_20}, count_30={count_30}"
    );
}
