//! Regression tests for GitHub issue #1283:
//! Mosaic `.npy` tiles (`/mosaicjson/tiles/....npy` and `/mosaic/{name}/tiles/....npy`)
//! must mask a pixel ONLY when every band equals nodata — matching `/cog/tiles/....npy`,
//! `.png`/`.tif`/`.webp`, and rasterio's dataset mask.

use crate::common;
use std::fs;
use std::path::Path;

use cogzilla_proj::{TileCoord, tile_bounds_3857};
use cogzilla_tiff::fixture::GeoTiffBuilder;
use cogzilla_tiff::geotiff::{GeoTiffLayout, GeoTiffSample};
use common::{
    TempDir, decode_png_rgba, get, parse_npy, post_json, single_scene_mosaicjson_doc, test_engine,
};
use hyper::StatusCode;
use serde_json::json;

/// Parse an `.npy` v1.0 array and count valid pixels (mask > 0) in the last plane (mask band).
/// Supports `|u1`, `<i2`, and `<f4` dtypes.
fn count_npy_mask_valid_pixels(npy: &[u8], expected_dim: usize) -> usize {
    let parsed = parse_npy(npy);
    let (hdr_str, body) = (parsed.header, parsed.body);
    let n_px = expected_dim * expected_dim;

    match parsed.descr.as_str() {
        "|u1" => {
            assert_eq!(
                body.len(),
                4 * n_px,
                "expected (4, H, W) |u1 npy body, header={hdr_str}"
            );
            body[3 * n_px..4 * n_px].iter().filter(|&&m| m > 0).count()
        }
        "<i2" => {
            assert_eq!(
                body.len(),
                4 * n_px * 2,
                "expected (4, H, W) <i2 npy body, header={hdr_str}"
            );
            body[3 * n_px * 2..4 * n_px * 2]
                .chunks_exact(2)
                .filter(|c| i16::from_le_bytes([c[0], c[1]]) > 0)
                .count()
        }
        "<f4" => {
            assert_eq!(
                body.len(),
                4 * n_px * 4,
                "expected (4, H, W) <f4 npy body, header={hdr_str}"
            );
            body[3 * n_px * 4..4 * n_px * 4]
                .chunks_exact(4)
                .filter(|c| {
                    let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    v.is_finite() && v > 0.0
                })
                .count()
        }
        _ => panic!("unexpected npy dtype in header: {hdr_str}"),
    }
}

/// Write a 3-band COG over `tile` whose pixel `idx` (row-major) has per-band values `px(idx)`
/// (little-endian bytes, `N` per sample).
fn write_3band_cog<const N: usize>(
    path: &Path,
    tile: TileCoord,
    dim: u32,
    nodata: f64,
    sample: GeoTiffSample,
    layout: GeoTiffLayout,
    px: impl Fn(u32) -> [[u8; N]; 3],
) {
    let [min_x, min_y, max_x, max_y] = tile_bounds_3857(tile).to_array();
    let bytes = GeoTiffBuilder::new(dim, dim)
        .bounds([min_x, min_y, max_x, max_y])
        .epsg(3857)
        .nodata(Some(nodata))
        .build_raw(3, sample, layout, |buf| match layout {
            GeoTiffLayout::Planar => {
                for b in 0..3 {
                    for idx in 0..dim * dim {
                        buf.extend_from_slice(&px(idx)[b]);
                    }
                }
            }
            _ => {
                for idx in 0..dim * dim {
                    px(idx).iter().for_each(|s| buf.extend_from_slice(s));
                }
            }
        });
    fs::write(path, bytes).expect("write 3-band nodata cog");
}

fn write_3band_u8_nodata7(path: &Path, tile: TileCoord, dim: u32) {
    write_3band_cog(
        path,
        tile,
        dim,
        7.0,
        GeoTiffSample::U8,
        GeoTiffLayout::Chunky,
        |idx| {
            let px: [u8; 3] = if idx < 10 {
                [7, 7, 7] // All 3 bands == nodata -> masked
            } else if idx < 28 {
                [7, 50, 100] // Only band 1 == nodata -> valid
            } else if idx < 46 {
                [50, 7, 100] // Only band 2 == nodata -> valid
            } else if idx < 63 {
                [50, 100, 7] // Only band 3 == nodata -> valid
            } else {
                [20, 40, 60]
            };
            px.map(|v| v.to_le_bytes())
        },
    );
}

fn write_3band_i16_nodata7(path: &Path, tile: TileCoord, dim: u32) {
    write_3band_cog(
        path,
        tile,
        dim,
        7.0,
        GeoTiffSample::I16,
        GeoTiffLayout::Planar,
        |idx| {
            let px: [i16; 3] = if idx < 10 {
                [7, 7, 7]
            } else if idx < 28 {
                [7, -50, 100]
            } else if idx < 46 {
                [-50, 7, 100]
            } else if idx < 63 {
                [-50, 100, 7]
            } else {
                [20, -40, 60]
            };
            px.map(|v| v.to_le_bytes())
        },
    );
}

fn write_3band_f32_nodata_nan(path: &Path, tile: TileCoord, dim: u32) {
    write_3band_cog(
        path,
        tile,
        dim,
        f64::NAN,
        GeoTiffSample::F32,
        GeoTiffLayout::Planar,
        |idx| {
            let px: [f32; 3] = if idx < 10 {
                [f32::NAN, f32::NAN, f32::NAN]
            } else if idx < 63 {
                [f32::NAN, 12.5, 25.0]
            } else {
                [1.0, 2.0, 3.0]
            };
            px.map(|v| v.to_le_bytes())
        },
    );
}

#[tokio::test]
async fn mosaic_npy_nodata_masks_only_when_all_bands_equal_nodata() {
    let dir = TempDir::new("mosaic_npy_nodata_1283");
    let tile = TileCoord::new(9, 270, 173);
    let dim = 256u32;
    let n_px = (dim * dim) as usize;
    let expected_valid = n_px - 10;

    let u8_cog = dir.join("u8_nd7.tif");
    let i16_cog = dir.join("i16_nd7.tif");
    let f32_cog = dir.join("f32_ndnan.tif");
    write_3band_u8_nodata7(&u8_cog, tile, dim);
    write_3band_i16_nodata7(&i16_cog, tile, dim);
    write_3band_f32_nodata_nan(&f32_cog, tile, dim);

    let engine = test_engine();

    for (label, cog_path, check_png) in [
        ("u8_nd7", &u8_cog, true),
        ("i16_nd7", &i16_cog, false),
        ("f32_ndnan", &f32_cog, false),
    ] {
        let mj_doc = single_scene_mosaicjson_doc(tile, cog_path);
        let mj_path = dir.join(format!("{label}.json"));
        fs::write(&mj_path, serde_json::to_vec(&mj_doc).unwrap()).unwrap();

        let (reg_status, _) = post_json(
            &engine,
            "/mosaic/register",
            &json!({ "name": label, "catalog": mj_doc }),
        )
        .await;
        assert_eq!(reg_status, StatusCode::OK, "{label}: /mosaic/register");

        let cog_url = cog_path.to_string_lossy();
        let mj_url = mj_path.to_string_lossy();

        let cog_uri = format!(
            "/cog/tiles/WebMercatorQuad/{}/{}/{}.npy?url={cog_url}",
            tile.z, tile.x, tile.y
        );
        let mj_uri = format!(
            "/mosaicjson/tiles/WebMercatorQuad/{}/{}/{}.npy?url={mj_url}",
            tile.z, tile.x, tile.y
        );
        let named_uri = format!(
            "/mosaic/{label}/tiles/WebMercatorQuad/{}/{}/{}.npy",
            tile.z, tile.x, tile.y
        );

        let r_cog = get(&engine, &cog_uri).await;
        assert_eq!(
            r_cog.status,
            StatusCode::OK,
            "{label} /cog .npy failed: {}",
            String::from_utf8_lossy(&r_cog.body)
        );
        let cog_valid = count_npy_mask_valid_pixels(&r_cog.body, dim as usize);
        assert_eq!(cog_valid, expected_valid, "{label} /cog .npy valid pixels");

        let r_mj = get(&engine, &mj_uri).await;
        assert_eq!(
            r_mj.status,
            StatusCode::OK,
            "{label} /mosaicjson .npy failed: {}",
            String::from_utf8_lossy(&r_mj.body)
        );
        let mj_valid = count_npy_mask_valid_pixels(&r_mj.body, dim as usize);
        assert_eq!(
            mj_valid, cog_valid,
            "{label} /mosaicjson .npy must match /cog .npy"
        );

        let r_named = get(&engine, &named_uri).await;
        assert_eq!(
            r_named.status,
            StatusCode::OK,
            "{label} /mosaic/{{name}} .npy failed: {}",
            String::from_utf8_lossy(&r_named.body)
        );
        let named_valid = count_npy_mask_valid_pixels(&r_named.body, dim as usize);
        assert_eq!(
            named_valid, cog_valid,
            "{label} /mosaic/{{name}} .npy must match /cog .npy"
        );

        if check_png {
            let png_uri = format!(
                "/mosaicjson/tiles/WebMercatorQuad/{}/{}/{}.png?url={mj_url}",
                tile.z, tile.x, tile.y
            );
            let r_png = get(&engine, &png_uri).await;
            assert_eq!(
                r_png.status,
                StatusCode::OK,
                "{label} /mosaicjson .png failed"
            );
            let (w, h, rgba) = decode_png_rgba(&r_png.body);
            assert_eq!((w, h), (dim, dim));
            let png_valid = rgba.chunks_exact(4).filter(|px| px[3] > 0).count();
            assert_eq!(
                png_valid, cog_valid,
                "{label} /mosaicjson .png must match /cog .npy"
            );

            // Also verify @2x (512x512) tile parity between /cog and /mosaicjson.
            let cog_2x = get(
                &engine,
                &format!(
                    "/cog/tiles/WebMercatorQuad/{}/{}/{}@2x.npy?url={cog_url}",
                    tile.z, tile.x, tile.y
                ),
            )
            .await;
            assert_eq!(cog_2x.status, StatusCode::OK);
            let mj_2x = get(
                &engine,
                &format!(
                    "/mosaicjson/tiles/WebMercatorQuad/{}/{}/{}@2x.npy?url={mj_url}",
                    tile.z, tile.x, tile.y
                ),
            )
            .await;
            assert_eq!(mj_2x.status, StatusCode::OK);
            let cog_2x_valid = count_npy_mask_valid_pixels(&cog_2x.body, 512);
            let mj_2x_valid = count_npy_mask_valid_pixels(&mj_2x.body, 512);
            assert_eq!(
                mj_2x_valid, cog_2x_valid,
                "{label} @2x /mosaicjson .npy must match /cog @2x .npy"
            );
        }
    }
}
