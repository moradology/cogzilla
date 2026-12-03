//! Regression tests for GitHub issue #1258:
//! Polar tiles (`UPSArcticWGS84Quad/5/15/14`, `UPSAntarcticWGS84Quad/5/15/17`),
//! polar bbox crops (`EPSG:3995`, `EPSG:3031`), and `CanadianNAD83_LCC/1/2/6`
//! rendered from a global `EPSG:4326` COG must not exhibit a 15-pixel strip along
//! the antimeridian sampled from the wrong longitude.

use crate::common;
use std::fs;
use std::path::Path;

use cogzilla_proj::CrsModel;
use cogzilla_tiff::geotiff::{
    GeoTiffLayout, GeoTiffPhotometric, GeoTiffSample, GeoTiffSpec, write_geotiff,
};
use cogzilla_tiler::lookup_tms;
use common::{TempDir, get, test_engine};
use hyper::StatusCode;

/// Write a global `1440 × 1440` Float32 `EPSG:4326` COG (`0.25° × 0.125°`) whose
/// pixels encode `3 * lon + 100 * lat` at each pixel center.
fn write_global_position_cog(path: &Path) {
    let w = 1440u32;
    let h = 1440u32;
    let spec = GeoTiffSpec {
        width: w,
        height: h,
        bands: 1,
        sample: GeoTiffSample::F32,
        sample_format_tag: true,
        layout: GeoTiffLayout::Chunky,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &[],
        nodata: None,
        bbox: [-180.0, -90.0, 180.0, 90.0],
        epsg: 4326,
    };
    let bytes = write_geotiff(&spec, |buf| {
        buf.reserve((w * h * 4) as usize);
        for row in 0..h {
            let lat = 90.0 - (row as f64 + 0.5) * (180.0 / h as f64);
            for col in 0..w {
                let lon = -180.0 + (col as f64 + 0.5) * (360.0 / w as f64);
                let val = (3.0 * lon + 100.0 * lat) as f32;
                buf.extend_from_slice(&val.to_le_bytes());
            }
        }
    });
    fs::write(path, bytes).expect("write global position COG");
}

/// Parse a 2-plane `(2, H, W)` `<f4` `.npy` response (band 1 + mask plane).
fn parse_f32_npy(npy: &[u8], w: usize, h: usize) -> (Vec<f32>, Vec<f32>) {
    assert!(npy.len() >= 10 && &npy[..6] == b"\x93NUMPY", "invalid .npy magic");
    let hdr_len = usize::from(u16::from_le_bytes([npy[8], npy[9]]));
    let hdr_str = std::str::from_utf8(&npy[10..10 + hdr_len]).expect("utf8 npy header");
    assert!(hdr_str.contains("'<f4'"), "expected <f4 npy dtype, got {hdr_str}");
    let body = &npy[10 + hdr_len..];
    let n_px = w * h;
    assert_eq!(body.len(), 2 * n_px * 4, "expected (2, {h}, {w}) <f4 npy body, hdr={hdr_str}");
    let vals: Vec<f32> = body[..n_px * 4]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let mask: Vec<f32> = body[n_px * 4..2 * n_px * 4]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    (vals, mask)
}

struct AnalyticGrid<'a> {
    dst_crs: &'a CrsModel,
    bbox: [f64; 4],
    w: usize,
    h: usize,
    tol: f64,
}

/// Verify that every valid pixel in `(vals, mask)` matches the analytic `3 * lon + 100 * lat`
/// value within `tol` (accounting for the equivalent `±180°` longitude representation right on
/// the antimeridian).
fn assert_matches_analytic(label: &str, grid: &AnalyticGrid<'_>, vals: &[f32], mask: &[f32]) {
    let AnalyticGrid {
        dst_crs,
        bbox,
        w,
        h,
        tol,
    } = *grid;
    let dlx = (bbox[2] - bbox[0]) / (w as f64);
    let dly = (bbox[3] - bbox[1]) / (h as f64);
    let mut valid_count = 0usize;
    let mut worst_err = 0.0f64;
    let mut worst_px = (0usize, 0usize, 0.0f64, 0.0f64, 0.0f64, 0.0f64);

    for py in 0..h {
        let y = bbox[3] - (py as f64 + 0.5) * dly;
        for px in 0..w {
            let idx = py * w + px;
            if mask[idx] <= 0.0 {
                continue;
            }
            valid_count += 1;
            let x = bbox[0] + (px as f64 + 0.5) * dlx;
            let (lon, lat) = dst_crs.to_lonlat_deg(x, y);
            assert!(lon.is_finite() && lat.is_finite(), "{label}: non-finite analytic lon/lat at ({px},{py})");
            let actual = vals[idx] as f64;
            let exp0 = 3.0 * lon + 100.0 * lat;
            // Right on the ±180° seam, +180° and -180° are the same geographic point.
            let err = (actual - exp0)
                .abs()
                .min((actual - (3.0 * (lon + 360.0) + 100.0 * lat)).abs())
                .min((actual - (3.0 * (lon - 360.0) + 100.0 * lat)).abs());
            if err > worst_err {
                worst_err = err;
                worst_px = (px, py, lon, lat, actual, exp0);
            }
        }
    }

    assert!(valid_count > 0, "{label}: expected valid pixels, got 0");
    assert!(
        worst_err <= tol,
        "{label}: antimeridian/reproj seam error {worst_err:.3} > tol {tol:.3} at px=({},{}) \
         lon={:.4} lat={:.4} actual={:.3} expected={:.3}",
        worst_px.0,
        worst_px.1,
        worst_px.2,
        worst_px.3,
        worst_px.4,
        worst_px.5,
    );
}

#[tokio::test]
async fn polar_tiles_and_crops_have_no_antimeridian_seam_strip() {
    let tmp = TempDir::new("antimeridian_polar_1258");
    let cog_path = tmp.path().join("global_pos_4326.tif");
    write_global_position_cog(&cog_path);
    let url = cog_path.to_string_lossy().to_string();

    let engine = test_engine();

    // 1. TMS tiles crossing or bordering the ±180° antimeridian:
    let tms_cases: &[(&str, u8, u32, u32)] = &[
        ("UPSArcticWGS84Quad", 5, 15, 14),
        ("UPSAntarcticWGS84Quad", 5, 15, 17),
        ("CanadianNAD83_LCC", 1, 2, 6),
    ];

    for &(tms_id, z, x, y) in tms_cases {
        let tms = lookup_tms(tms_id).expect("known TMS");
        let dst_crs = CrsModel::from_epsg(tms.epsg).expect("known TMS EPSG");
        let bbox = tms.tile_bounds(z, x, y, 0.0, 256).expect("valid tile bounds");

        for &(resampling, tol) in &[("bilinear", 2.0), ("nearest", 7.0)] {
            let uri = format!(
                "/cog/tiles/{tms_id}/{z}/{x}/{y}.npy?url={url}&resampling={resampling}&reproject={resampling}"
            );
            let resp = get(&engine, &uri).await;
            assert_eq!(
                resp.status,
                StatusCode::OK,
                "{tms_id}/{z}/{x}/{y} ({resampling}) failed: {}",
                String::from_utf8_lossy(&resp.body)
            );
            let (vals, mask) = parse_f32_npy(&resp.body, 256, 256);
            assert_matches_analytic(
                &format!("{tms_id}/{z}/{x}/{y} ({resampling})"),
                &AnalyticGrid {
                    dst_crs: &dst_crs,
                    bbox,
                    w: 256,
                    h: 256,
                    tol,
                },
                &vals,
                &mask,
            );
        }
    }

    // 2. Polar bbox crops straddling the antimeridian (x = 0):
    let bbox_cases: &[(&str, u16, [f64; 4])] = &[
        ("EPSG:3995", 3995, [-400_000.0, 500_000.0, 400_000.0, 1_300_000.0]),
        ("EPSG:3031", 3031, [-400_000.0, -1_300_000.0, 400_000.0, -500_000.0]),
    ];

    for &(crs_str, epsg, bbox) in bbox_cases {
        let dst_crs = CrsModel::from_epsg(epsg).expect("known polar EPSG");
        for &(resampling, tol) in &[("bilinear", 2.0), ("nearest", 7.0)] {
            let uri = format!(
                "/cog/bbox/{},{},{},{}/256x256.npy?url={url}&coord_crs={crs_str}&dst_crs={crs_str}&resampling={resampling}&reproject={resampling}",
                bbox[0], bbox[1], bbox[2], bbox[3]
            );
            let resp = get(&engine, &uri).await;
            assert_eq!(
                resp.status,
                StatusCode::OK,
                "{crs_str} bbox ({resampling}) failed: {}",
                String::from_utf8_lossy(&resp.body)
            );
            let (vals, mask) = parse_f32_npy(&resp.body, 256, 256);
            assert_matches_analytic(
                &format!("{crs_str} bbox ({resampling})"),
                &AnalyticGrid {
                    dst_crs: &dst_crs,
                    bbox,
                    w: 256,
                    h: 256,
                    tol,
                },
                &vals,
                &mask,
            );
        }
    }
}
