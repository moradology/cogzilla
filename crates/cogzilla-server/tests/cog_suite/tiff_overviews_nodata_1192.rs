//! End-to-end HTTP integration tests for #1192:
//! `tiff_overviews=true` must average only valid samples (excluding nodata fill and
//! transparent mask pixels) and reduce the alpha/mask band as a validity mask rather
//! than averaging it to half-opacity.

use crate::common;
use bytes::BufMut;
use cogzilla_tiff::geotiff::{
    GeoTiffLayout, GeoTiffPhotometric, GeoTiffSample, GeoTiffSpec, write_geotiff,
};
use cogzilla_tiff::{IfdMeta, PlanarConfig, parse_cog};
use common::{TempDir, get, test_engine};
use hyper::StatusCode;

/// Decode every band of `ifd` into `Vec<Vec<u8>>` (row-major `width * height` per band).
fn decode_ifd_u8_bands(file: &[u8], ifd: &IfdMeta) -> Vec<Vec<u8>> {
    let w = ifd.width as usize;
    let h = ifd.height as usize;
    let bands = ifd.samples_per_pixel as usize;
    let planar = matches!(ifd.planar_config, PlanarConfig::Planar) && bands > 1;
    let planes = if planar { bands } else { 1 };
    let mut out = vec![vec![0u8; w * h]; bands];

    for plane in 0..planes {
        for ty in 0..ifd.tiles_down {
            for tx in 0..ifd.tiles_across {
                let (off, cnt) = ifd
                    .tile_byte_range(tx, ty, plane as u16)
                    .expect("tile byte range");
                let slice = &file[off as usize..off as usize + cnt as usize];
                let tile_idx = ifd.tile_index(tx, ty, plane as u16);
                let tile_h = ifd.block_height(tile_idx as u32);
                let decoded = cogzilla_codec::decode_tile_rows_exact_unmasked(
                    slice,
                    &ifd.layout,
                    None,
                    tile_h,
                )
                .expect("decode tile");
                let x0 = (tx as usize) * (ifd.tile_width as usize);
                let y0 = (ty as usize) * (ifd.tile_height as usize);
                let vw = w.saturating_sub(x0).min(ifd.tile_width as usize);
                let vh = h.saturating_sub(y0).min(tile_h as usize);
                for (b_local, db) in decoded.bands.iter().enumerate() {
                    let b_global = if planar { plane } else { b_local };
                    for ry in 0..vh {
                        for rx in 0..vw {
                            let src_i = ry * (ifd.tile_width as usize) + rx;
                            out[b_global][(y0 + ry) * w + (x0 + rx)] =
                                db.data.get_f64(src_i).round() as u8;
                        }
                    }
                }
            }
        }
    }
    out
}

fn write_u8_nodata_cog(path: &std::path::Path, valid_cols: usize, bbox: [f64; 4]) {
    let spec = GeoTiffSpec {
        width: 1024,
        height: 1024,
        bands: 1,
        sample: GeoTiffSample::U8,
        sample_format_tag: true,
        layout: GeoTiffLayout::Chunky,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &[],
        nodata: Some("0"),
        bbox,
        epsg: 3857,
    };
    let bytes = write_geotiff(&spec, |buf| {
        for _y in 0..1024 {
            for x in 0..1024 {
                buf.put_u8(if x < valid_cols { 200 } else { 0 });
            }
        }
    });
    std::fs::write(path, bytes).expect("write source u8 cog");
}

#[tokio::test]
async fn cog_bbox_tiff_overviews_exclude_nodata_and_reduce_mask_properly_1192() {
    let tmp = TempDir::new("1192_tiff_overviews_nodata");
    let bbox = [0.0, 0.0, 1024.0, 1024.0];
    let engine = test_engine();

    // Case 1: Exact 1024x1024 uint8 fixture with 200 in cols 0..300 and nodata 0 elsewhere.
    // With tile_size=128 we get Overview 1 (512x512), Overview 2 (256x256), and Overview 3
    // (128x128, where col 37 straddles valid col 74 and nodata col 75 of Overview 2).
    // With tile_size=256 we get Overview 1 (512x512) and Overview 2 (256x256).
    let cog_300 = tmp.join("u8_300.tif");
    write_u8_nodata_cog(&cog_300, 300, bbox);
    let url_300 = cog_300.display().to_string();

    for return_mask in [true, false] {
        let uri_256 = format!(
            "/cog/bbox/0,0,1024,1024/1024x1024.tif?url={url_300}&coord_crs=EPSG:3857&dst_crs=EPSG:3857&resampling=nearest&tiff_tiled=true&tiff_overviews=true&tiff_tile_size=256&return_mask={return_mask}"
        );
        let resp = get(&engine, &uri_256).await;
        assert_eq!(resp.status, StatusCode::OK, "GET {uri_256} failed");
        let idx = parse_cog(&resp.body).expect("parse response COG");
        assert_eq!(idx.ifds.len(), 3, "expected full-res + 2 overviews");
        assert_eq!((idx.ifds[0].width, idx.ifds[0].height), (1024, 1024));
        assert_eq!((idx.ifds[1].width, idx.ifds[1].height), (512, 512));
        assert_eq!((idx.ifds[2].width, idx.ifds[2].height), (256, 256));

        for (level, valid_edge_col) in [(0usize, 299usize), (1, 149), (2, 74)] {
            let bands = decode_ifd_u8_bands(&resp.body, &idx.ifds[level]);
            assert_eq!(bands.len(), if return_mask { 2 } else { 1 });
            assert_eq!(
                bands[0][valid_edge_col], 200,
                "cols 0..300 level {level} edge col {valid_edge_col} (return_mask={return_mask})"
            );
            assert_eq!(
                bands[0][valid_edge_col + 1], 0,
                "cols 0..300 level {level} nodata col {} (return_mask={return_mask})",
                valid_edge_col + 1
            );
            if return_mask {
                assert_eq!(bands[1][valid_edge_col], 255);
                assert_eq!(bands[1][valid_edge_col + 1], 0);
            }
        }

        // Also check tile_size=128 so Overview 3 (128x128) hits the odd 75/2 = 37.5 boundary.
        let uri_128 = format!(
            "/cog/bbox/0,0,1024,1024/1024x1024.tif?url={url_300}&coord_crs=EPSG:3857&dst_crs=EPSG:3857&resampling=nearest&tiff_tiled=true&tiff_overviews=true&tiff_tile_size=128&return_mask={return_mask}"
        );
        let resp128 = get(&engine, &uri_128).await;
        assert_eq!(resp128.status, StatusCode::OK);
        let idx128 = parse_cog(&resp128.body).expect("parse 128-tiled COG");
        assert_eq!(idx128.ifds.len(), 4);
        let ov3 = decode_ifd_u8_bands(&resp128.body, &idx128.ifds[3]);
        assert_eq!(
            ov3[0][37], 200,
            "ov3 mixed edge pixel must stay 200 (return_mask={return_mask})"
        );
        assert_eq!(ov3[0][38], 0);
        if return_mask {
            assert_eq!(ov3[1][37], 255, "ov3 mixed edge mask must stay 255");
            assert_eq!(ov3[1][38], 0);
        }
    }

    // Case 2: 1024x1024 uint8 fixture with 200 in cols 0..=300 (301 cols) and nodata 0 elsewhere.
    // Directly hits a mixed valid/nodata 2x2 block at BOTH Overview 1 (col 150) AND Overview 2
    // (col 75) with tile_size=256 — the exact regression where Overview 1 became (100, alpha 128)
    // and Overview 2 became (50, alpha 64).
    let cog_301 = tmp.join("u8_301.tif");
    write_u8_nodata_cog(&cog_301, 301, bbox);
    let url_301 = cog_301.display().to_string();

    for return_mask in [true, false] {
        let uri = format!(
            "/cog/bbox/0,0,1024,1024/1024x1024.tif?url={url_301}&coord_crs=EPSG:3857&dst_crs=EPSG:3857&resampling=nearest&tiff_tiled=true&tiff_overviews=true&tiff_tile_size=256&return_mask={return_mask}"
        );
        let resp = get(&engine, &uri).await;
        assert_eq!(resp.status, StatusCode::OK, "GET {uri} failed");
        let idx = parse_cog(&resp.body).expect("parse response COG");
        assert_eq!(idx.ifds.len(), 3);

        // Full-res col 300 = valid (200), col 301 = nodata (0)
        // Overview 1 col 150 = mixed [200, 0, 200, 0] -> must remain 200 (and mask 255)
        // Overview 2 col 75  = mixed [200, 0, 200, 0] -> must remain 200 (and mask 255)
        for (level, edge_col) in [(0usize, 300usize), (1, 150), (2, 75)] {
            let bands = decode_ifd_u8_bands(&resp.body, &idx.ifds[level]);
            assert_eq!(bands.len(), if return_mask { 2 } else { 1 });
            assert_eq!(
                bands[0][edge_col], 200,
                "level {level} edge col {edge_col} drifted from 200 (return_mask={return_mask})"
            );
            assert_eq!(
                bands[0][edge_col + 1], 0,
                "level {level} nodata col {} must be 0 (return_mask={return_mask})",
                edge_col + 1
            );
            if return_mask {
                assert_eq!(
                    bands[1][edge_col], 255,
                    "level {level} edge col {edge_col} mask must stay 255"
                );
                assert_eq!(
                    bands[1][edge_col + 1], 0,
                    "level {level} nodata col {} mask must be 0",
                    edge_col + 1
                );
            }
        }
    }
}
