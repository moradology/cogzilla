//! `/zarr` vector-field algorithms over `variables=u,v`.

use super::test_fixtures::make_temp_dir;
use super::tests::zarr_get;
use crate::TileEngine;
use hyper::StatusCode;
use serde_json::json;
use std::sync::Arc;

/// A global 5.625° EPSG:4326 store with `u` (5..20 m/s westerlies varying by column) and `v`
/// (2 m/s) on `(y, x)`, and `small`, a coarser variable on its own `(y2, x2)` grid.
fn write_uv_store(dir: &std::path::Path) -> String {
    use cogzilla_zarr::fixture::ZarrFixtureBuilder;
    let (nx, ny) = (64usize, 32usize);
    let axis = |n: usize, start: f64, step: f64| -> Vec<f64> { (0..n).map(|i| start + i as f64 * step).collect() };
    let bytes = |f: &dyn Fn(usize) -> f32, n: usize| -> Vec<u8> { (0..n).flat_map(|i| f(i).to_le_bytes()).collect() };
    let shape = [ny as u64, nx as u64];
    ZarrFixtureBuilder::v3()
        .consolidated(true)
        .group_attrs(json!({"crs": "EPSG:4326"}))
        .coord_f64("x", &axis(nx, -177.1875, 5.625), json!({}))
        .coord_f64("y", &axis(ny, 87.1875, -5.625), json!({}))
        .coord_f64("x2", &axis(nx / 2, -174.375, 11.25), json!({}))
        .coord_f64("y2", &axis(ny / 2, 84.375, -11.25), json!({}))
        .array_meta("u", &shape, &shape, "float32", &["y", "x"], json!("NaN"), json!({}))
        .chunk("u", &[0, 0], bytes(&|i| 5.0 + (i % nx % 4) as f32 * 5.0, nx * ny))
        .array_meta("v", &shape, &shape, "float32", &["y", "x"], json!("NaN"), json!({}))
        .chunk("v", &[0, 0], bytes(&|_| 2.0, nx * ny))
        .array_meta("small", &[16, 32], &[16, 32], "float32", &["y2", "x2"], json!("NaN"), json!({}))
        .chunk("small", &[0, 0], bytes(&|_| 1.0, 16 * 32))
        .write_to_dir(dir);
    dir.to_string_lossy().to_string()
}

fn png_rgba(body: &[u8]) -> (u32, u32, Vec<u8>) {
    cogzilla_codec::decode_png_rgba(body).unwrap()
}

#[tokio::test]
async fn zarr_uv_glyph_tiles_join_seamlessly_and_match_one_bbox_render() {
    let tmp = make_temp_dir("uv_seam");
    let url = write_uv_store(&tmp.0);
    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
    for alg in ["wind_barbs", "quiver"] {
        let q = format!("url={url}&variables=u,v&algorithm={alg}");
        let get = async |uri: String| {
            let (st, _, body) = zarr_get(&engine, &uri).await;
            assert_eq!(st, StatusCode::OK, "{uri}: {}", String::from_utf8_lossy(&body));
            png_rgba(&body)
        };
        let (_, _, left) = get(format!("/zarr/tiles/WebMercatorQuad/1/0/0.png?{q}")).await;
        let (_, _, right) = get(format!("/zarr/tiles/WebMercatorQuad/1/1/0.png?{q}")).await;
        let w = 20_037_508.342_789_244_f64;
        let (bw, bh, whole) = get(format!("/zarr/bbox/{:?},0,{w:?},{w:?}/512x256.png?{q}&coord_crs=EPSG:3857&dst_crs=EPSG:3857", -w)).await;
        assert_eq!((bw, bh), (512, 256));
        let row = |img: &[u8], width: usize, y: usize| img[y * width * 4..(y + 1) * width * 4].to_vec();
        for y in 0..256 {
            assert_eq!([row(&left, 256, y), row(&right, 256, y)].concat(), row(&whole, 512, y), "{alg}: row {y}");
        }
        // Some glyph crosses the seam: both sides of it are drawn in the same row.
        let alpha = |img: &[u8], x: usize, y: usize| img[(y * 256 + x) * 4 + 3];
        assert!((0..256).any(|y| alpha(&left, 255, y) > 0 && alpha(&right, 0, y) > 0), "{alg}: no glyph crosses the seam");
        assert!(left.chunks_exact(4).any(|p| p[3] == 0) && left.chunks_exact(4).any(|p| p[3] == 255));

        // Repeated `variables=` reads the same pair as the comma-separated list.
        let repeated = format!("/zarr/tiles/WebMercatorQuad/1/0/0.png?url={url}&variables=u&variables=v&algorithm={alg}");
        assert_eq!(get(repeated).await.2, left);
    }

    let (st, _, npy) = zarr_get(&engine, &format!("/zarr/tiles/WebMercatorQuad/0/0/0.npy?url={url}&variables=u,v&algorithm=vorticity")).await;
    assert_eq!(st, StatusCode::OK, "{}", String::from_utf8_lossy(&npy));
    assert!(String::from_utf8_lossy(&npy[..128]).contains("(2, 256, 256)"));
    let (st, _, png) = zarr_get(&engine, &format!("/zarr/tiles/WebMercatorQuad/0/0/0.png?url={url}&variables=u,v&algorithm=wind_png")).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(png_rgba(&png).0, 256);

    for bad in [
        "variables=u,small&algorithm=wind_barbs",
        "variables=u&algorithm=wind_barbs",
        "variables=u,v",
        "algorithm=quiver",
        "variables=u,v&variable=u&algorithm=quiver",
        "variables=u,v&algorithm=wind_barbs&algorithm_params=%7B%22spacing%22%3A4%7D",
    ] {
        let (st, _, body) = zarr_get(&engine, &format!("/zarr/tiles/WebMercatorQuad/0/0/0.png?url={url}&{bad}")).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{bad}: {}", String::from_utf8_lossy(&body));
    }
    let (st, _, _) = zarr_get(&engine, &format!("/zarr/tiles/WebMercatorQuad/0/0/0.npy?url={url}&variables=u,v&algorithm=wind_barbs")).await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
}
