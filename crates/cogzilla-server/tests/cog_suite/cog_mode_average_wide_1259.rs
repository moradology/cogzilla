//! Regression tests for GitHub issue #1259:
//! COG `mode` and `average` resampling must preserve exact native-grid sample values
//! for wide dtypes (`uint32`, `int32`, `float64`) on both `/cog/preview` and `/cog/bbox`,
//! and compute exact reduced-size modes without `f32` quantization merging adjacent categories.

use crate::common;
use std::fs;
use std::path::Path;

use cogzilla_tiff::geotiff::{
    GeoTiffLayout, GeoTiffPhotometric, GeoTiffSample, GeoTiffSpec, write_geotiff,
};
use common::{TempDir, get, test_engine};
use hyper::StatusCode;

struct ParsedNpy<'a> {
    descr: String,
    shape: Vec<usize>,
    body: &'a [u8],
}

fn parse_npy(bytes: &[u8]) -> ParsedNpy<'_> {
    assert!(
        bytes.len() >= 10 && &bytes[..6] == b"\x93NUMPY",
        "response must start with \\x93NUMPY header (len={})",
        bytes.len()
    );
    let hdr_len = usize::from(u16::from_le_bytes([bytes[8], bytes[9]]));
    let hdr_str = std::str::from_utf8(&bytes[10..10 + hdr_len]).expect("utf8 npy header");

    let descr_key = "'descr': '";
    let d_start = hdr_str.find(descr_key).expect("descr in npy header") + descr_key.len();
    let d_end = d_start + hdr_str[d_start..].find('\'').expect("closing quote for descr");
    let descr = hdr_str[d_start..d_end].to_string();

    let shape_key = "'shape': (";
    let s_start = hdr_str.find(shape_key).expect("shape in npy header") + shape_key.len();
    let s_end = s_start + hdr_str[s_start..].find(')').expect("closing paren for shape");
    let shape: Vec<usize> = hdr_str[s_start..s_end]
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<usize>().expect("shape dim"))
        .collect();

    ParsedNpy {
        descr,
        shape,
        body: &bytes[10 + hdr_len..],
    }
}

fn write_epsg4326_geotiff(
    path: &Path,
    width: u32,
    height: u32,
    sample: GeoTiffSample,
    raw: &[u8],
) {
    let bytes = write_geotiff(
        &GeoTiffSpec {
            width,
            height,
            bands: 1,
            sample,
            sample_format_tag: true,
            layout: GeoTiffLayout::Planar,
            photometric: GeoTiffPhotometric::MinIsBlack,
            extra_samples: &[],
            nodata: None,
            bbox: [0.0, 0.0, f64::from(width), f64::from(height)],
            epsg: 4326,
        },
        |buf| buf.extend_from_slice(raw),
    );
    fs::write(path, bytes).expect("write geotiff");
}

fn read_u32_plane(npy: &ParsedNpy<'_>) -> Vec<u32> {
    assert_eq!(npy.descr, "<u4");
    npy.body
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn read_i32_plane(npy: &ParsedNpy<'_>) -> Vec<i32> {
    assert_eq!(npy.descr, "<i4");
    npy.body
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn read_f64_plane(npy: &ParsedNpy<'_>) -> Vec<f64> {
    assert_eq!(npy.descr, "<f8");
    npy.body
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

#[tokio::test]
async fn cog_uint32_mode_and_average_preserve_native_grid_and_reduced_mode() {
    let dir = TempDir::new("cog_u32_mode_avg_1259");
    let cog_path = dir.path().join("u32_4x4.tif");

    // 4x4 uint32 raster with 9 copies of 16_777_217 and 7 copies of 16_777_219:
    //   TL 2x2: 3x A + 1x B -> mode A
    //   TR 2x2: 0x A + 4x B -> mode B
    //   BL 2x2: 4x A + 0x B -> mode A
    //   BR 2x2: 2x A + 2x B (first seen A)
    let a: u32 = 16_777_217;
    let b: u32 = 16_777_219;
    let grid: [u32; 16] = [
        a, a, b, b,
        a, b, b, b,
        a, a, a, b,
        a, a, a, b,
    ];
    let raw: Vec<u8> = grid.iter().flat_map(|v| v.to_le_bytes()).collect();
    write_epsg4326_geotiff(&cog_path, 4, 4, GeoTiffSample::U32, &raw);

    let engine = test_engine();
    let url = cog_path.to_string_lossy();

    // Native-grid preview and exact-bounds bbox for nearest, mode, and average.
    for resampling in ["nearest", "mode", "average"] {
        for route in [
            format!("/cog/preview/4x4.npy?url={url}&resampling={resampling}&return_mask=false"),
            format!(
                "/cog/bbox/0,0,4,4/4x4.npy?url={url}&resampling={resampling}&return_mask=false"
            ),
        ] {
            let resp = get(&engine, &route).await;
            assert_eq!(resp.status, StatusCode::OK, "route={route}");
            let npy = parse_npy(&resp.body);
            assert_eq!(npy.shape, vec![1, 4, 4], "route={route}");
            let vals = read_u32_plane(&npy);
            assert_eq!(vals, grid, "route={route} must preserve exact uint32 grid");
        }
    }

    // Reduced-size 2x2 mode preview and bbox: TL quadrant (3x A + 1x B) -> exact A.
    for route in [
        format!("/cog/preview/2x2.npy?url={url}&resampling=mode&return_mask=false"),
        format!("/cog/bbox/0,0,4,4/2x2.npy?url={url}&resampling=mode&return_mask=false"),
    ] {
        let resp = get(&engine, &route).await;
        assert_eq!(resp.status, StatusCode::OK, "route={route}");
        let npy = parse_npy(&resp.body);
        assert_eq!(npy.shape, vec![1, 2, 2], "route={route}");
        let vals = read_u32_plane(&npy);
        assert_eq!(vals[0], a, "TL 2x2 mode must be {a} (route={route})");
        assert_eq!(vals[1], b, "TR 2x2 mode must be {b} (route={route})");
        assert_eq!(vals[2], a, "BL 2x2 mode must be {a} (route={route})");
        assert!(
            vals[3] == a || vals[3] == b,
            "BR 2x2 mode must be a source category, got {} (route={route})",
            vals[3]
        );
    }

    // Reduced-size 1x1 mode preview over all 16 pixels (9x A vs 7x B) -> exact A.
    let route_1x1 = format!("/cog/preview/1x1.npy?url={url}&resampling=mode&return_mask=false");
    let resp = get(&engine, &route_1x1).await;
    assert_eq!(resp.status, StatusCode::OK);
    let npy = parse_npy(&resp.body);
    assert_eq!(npy.shape, vec![1, 1, 1]);
    assert_eq!(read_u32_plane(&npy), vec![a]);
}

#[tokio::test]
async fn cog_uint32_mode_distinguishes_adjacent_f32_colliding_categories() {
    let dir = TempDir::new("cog_u32_adjacent_mode_1259");
    let cog_path = dir.path().join("u32_adj.tif");

    // In f32, both 16_777_216 and 16_777_217 round to 16_777_216.0f32!
    // With 1x 16_777_216, 1x 16_777_217, and 2x 16_777_218, f32 binning would tie/merge
    // 16_777_216 + 16_777_217 into 2x 16_777_216 and pick 16_777_216 instead of 16_777_218.
    let grid: [u32; 4] = [16_777_216, 16_777_217, 16_777_218, 16_777_218];
    let raw: Vec<u8> = grid.iter().flat_map(|v| v.to_le_bytes()).collect();
    write_epsg4326_geotiff(&cog_path, 2, 2, GeoTiffSample::U32, &raw);

    let engine = test_engine();
    let url = cog_path.to_string_lossy();
    let route = format!("/cog/preview/1x1.npy?url={url}&resampling=mode&return_mask=false");
    let resp = get(&engine, &route).await;
    assert_eq!(resp.status, StatusCode::OK);
    let npy = parse_npy(&resp.body);
    assert_eq!(npy.shape, vec![1, 1, 1]);
    assert_eq!(read_u32_plane(&npy), vec![16_777_218]);
}

#[tokio::test]
async fn cog_float64_and_int32_mode_and_average_preserve_precision() {
    let dir = TempDir::new("cog_f64_i32_mode_avg_1259");
    let f64_path = dir.path().join("f64_2x2.tif");
    let i32_path = dir.path().join("i32_2x2.tif");

    let f1 = 1.000_000_000_000_000_2_f64;
    let f2 = 1.000_000_000_000_000_4_f64;
    let fgrid: [f64; 4] = [f1, f2, f1, f1];
    let fraw: Vec<u8> = fgrid.iter().flat_map(|v| v.to_le_bytes()).collect();
    write_epsg4326_geotiff(&f64_path, 2, 2, GeoTiffSample::F64, &fraw);

    let i1: i32 = -16_777_217;
    let i2: i32 = -16_777_219;
    let igrid: [i32; 4] = [i1, i2, i1, i1];
    let iraw: Vec<u8> = igrid.iter().flat_map(|v| v.to_le_bytes()).collect();
    write_epsg4326_geotiff(&i32_path, 2, 2, GeoTiffSample::I32, &iraw);

    let engine = test_engine();
    let furl = f64_path.to_string_lossy();
    let iurl = i32_path.to_string_lossy();

    // Float64 native-grid preview and bbox for mode and average.
    for resampling in ["mode", "average"] {
        for route in [
            format!("/cog/preview/2x2.npy?url={furl}&resampling={resampling}&return_mask=false"),
            format!(
                "/cog/bbox/0,0,2,2/2x2.npy?url={furl}&resampling={resampling}&return_mask=false"
            ),
        ] {
            let resp = get(&engine, &route).await;
            assert_eq!(resp.status, StatusCode::OK, "route={route}");
            let npy = parse_npy(&resp.body);
            assert_eq!(npy.shape, vec![1, 2, 2], "route={route}");
            let got: Vec<u64> = read_f64_plane(&npy).into_iter().map(f64::to_bits).collect();
            let want: Vec<u64> = fgrid.into_iter().map(f64::to_bits).collect();
            assert_eq!(got, want, "route={route} must preserve exact float64 bits");
        }
    }

    // Float64 1x1 mode -> exact f1 bits.
    let resp = get(
        &engine,
        &format!("/cog/preview/1x1.npy?url={furl}&resampling=mode&return_mask=false"),
    )
    .await;
    assert_eq!(resp.status, StatusCode::OK);
    let npy = parse_npy(&resp.body);
    assert_eq!(read_f64_plane(&npy)[0].to_bits(), f1.to_bits());

    // Int32 native-grid + reduced 1x1 mode.
    for resampling in ["mode", "average"] {
        let route =
            format!("/cog/preview/2x2.npy?url={iurl}&resampling={resampling}&return_mask=false");
        let resp = get(&engine, &route).await;
        assert_eq!(resp.status, StatusCode::OK, "route={route}");
        let npy = parse_npy(&resp.body);
        assert_eq!(read_i32_plane(&npy), igrid, "route={route}");
    }
    let resp = get(
        &engine,
        &format!("/cog/preview/1x1.npy?url={iurl}&resampling=mode&return_mask=false"),
    )
    .await;
    assert_eq!(resp.status, StatusCode::OK);
    let npy = parse_npy(&resp.body);
    assert_eq!(read_i32_plane(&npy), vec![i1]);
}
