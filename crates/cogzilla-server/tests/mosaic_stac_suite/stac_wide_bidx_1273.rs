//! Regression tests for GitHub issue #1273:
//! STAC NumPy previews, crops, and tiles must preserve exact wide samples
//! (`uint32`, `int32`, `float64`, `int64`, `uint64`) when per-asset bands are
//! selected via `assets=a|bidx=2&assets=b|bidx=2`, `asset_bidx=a|2&asset_bidx=b|2`,
//! or repeated single asset `assets=a|bidx=2&assets=a|bidx=1`, with both
//! `return_mask=false` and `return_mask=true`.

use crate::common;
use std::fs;
use std::path::Path;

use cogzilla_tiff::geotiff::{
    GeoTiffLayout, GeoTiffPhotometric, GeoTiffSample, GeoTiffSpec, write_geotiff,
};
use common::{TempDir, get, test_engine};
use hyper::StatusCode;
use serde_json::json;

struct ParsedNpy<'a> {
    descr: String,
    shape: Vec<usize>,
    body: &'a [u8],
}

fn parse_npy(bytes: &[u8]) -> ParsedNpy<'_> {
    assert!(
        bytes.len() >= 10 && &bytes[..6] == b"\x93NUMPY",
        "response must start with \\x93NUMPY header (len={}, first16={:?})",
        bytes.len(),
        &bytes[..bytes.len().min(16)]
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

fn sample_elem_bytes(descr: &str) -> usize {
    match descr {
        "<i4" | "<u4" | "<f4" => 4,
        "<i8" | "<u8" | "<f8" => 8,
        other => panic!("unexpected npy descr: {other}"),
    }
}

fn read_elem_as_f64(descr: &str, chunk: &[u8]) -> f64 {
    match descr {
        "<i4" => f64::from(i32::from_le_bytes(chunk.try_into().unwrap())),
        "<u4" => f64::from(u32::from_le_bytes(chunk.try_into().unwrap())),
        "<f8" => f64::from_le_bytes(chunk.try_into().unwrap()),
        "<i8" => i64::from_le_bytes(chunk.try_into().unwrap()) as f64,
        "<u8" => u64::from_le_bytes(chunk.try_into().unwrap()) as f64,
        other => panic!("unexpected npy descr: {other}"),
    }
}

fn is_valid_mask_sample(descr: &str, chunk: &[u8]) -> bool {
    match descr {
        "<i4" => i32::from_le_bytes(chunk.try_into().unwrap()) == i32::MAX,
        "<u4" => u32::from_le_bytes(chunk.try_into().unwrap()) == u32::MAX,
        "<f8" => f64::from_le_bytes(chunk.try_into().unwrap()) == f64::MAX,
        "<i8" => i64::from_le_bytes(chunk.try_into().unwrap()) == i64::MAX,
        "<u8" => u64::from_le_bytes(chunk.try_into().unwrap()) == u64::MAX,
        other => panic!("unexpected npy descr: {other}"),
    }
}

fn write_two_band_geotiff(
    path: &Path,
    sample: GeoTiffSample,
    b1_le: &[u8],
    b2_le: &[u8],
) {
    let w = 16u32;
    let h = 16u32;
    let n = (w * h) as usize;
    let spec = GeoTiffSpec {
        width: w,
        height: h,
        bands: 2,
        sample,
        sample_format_tag: true,
        layout: GeoTiffLayout::Planar,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &[],
        bbox: [-20.0, -20.0, 20.0, 20.0],
        epsg: 4326,
        nodata: None,
    };
    let bytes = write_geotiff(&spec, |buf| {
        for _ in 0..n {
            buf.extend_from_slice(b1_le);
        }
        for _ in 0..n {
            buf.extend_from_slice(b2_le);
        }
    });
    fs::write(path, bytes).unwrap();
}

fn write_stac_item(path: &Path, a_path: &Path, b_path: &Path) {
    let doc = json!({
        "type": "Feature",
        "stac_version": "1.0.0",
        "id": "wide-bidx-1273",
        "geometry": {
            "type": "Polygon",
            "coordinates": [[
                [-20.0, -20.0],
                [20.0, -20.0],
                [20.0, 20.0],
                [-20.0, 20.0],
                [-20.0, -20.0]
            ]]
        },
        "bbox": [-20.0, -20.0, 20.0, 20.0],
        "properties": { "datetime": "2025-01-01T00:00:00Z" },
        "assets": {
            "a": { "href": a_path.to_string_lossy(), "type": "image/tiff; application=geotiff" },
            "b": { "href": b_path.to_string_lossy(), "type": "image/tiff; application=geotiff" }
        }
    });
    fs::write(path, doc.to_string()).unwrap();
}

fn verify_npy_planes(
    label: &str,
    bytes: &[u8],
    expected_descr: &str,
    expected_vals: &[f64],
    expected_dim: usize,
    return_mask: bool,
) {
    let npy = parse_npy(bytes);
    assert_eq!(npy.descr, expected_descr, "{label}: dtype mismatch");
    let expected_planes = expected_vals.len() + usize::from(return_mask);
    assert_eq!(
        npy.shape,
        vec![expected_planes, expected_dim, expected_dim],
        "{label}: shape mismatch"
    );
    let elem_sz = sample_elem_bytes(&npy.descr);
    let n_px = expected_dim * expected_dim;
    assert_eq!(
        npy.body.len(),
        expected_planes * n_px * elem_sz,
        "{label}: body byte length mismatch"
    );

    for (band_idx, &expected) in expected_vals.iter().enumerate() {
        let base = band_idx * n_px * elem_sz;
        for px in 0..n_px {
            let off = base + px * elem_sz;
            let got = read_elem_as_f64(&npy.descr, &npy.body[off..off + elem_sz]);
            assert_eq!(
                got.to_bits(),
                expected.to_bits(),
                "{label}: band {band_idx} px {px} expected {expected} got {got}"
            );
        }
    }

    if return_mask {
        let mask_base = expected_vals.len() * n_px * elem_sz;
        for px in 0..n_px {
            let off = mask_base + px * elem_sz;
            assert!(
                is_valid_mask_sample(&npy.descr, &npy.body[off..off + elem_sz]),
                "{label}: mask px {px} expected valid sentinel"
            );
        }
    }
}

#[tokio::test]
async fn stac_uint32_per_asset_bidx_exact_across_preview_bbox_tiles() {
    let dir = TempDir::new("stac_wide_bidx_1273_u32");
    let a_path = dir.join("a.tif");
    let b_path = dir.join("b.tif");
    let item_path = dir.join("item.json");

    write_two_band_geotiff(
        &a_path,
        GeoTiffSample::U32,
        &16_777_217u32.to_le_bytes(),
        &16_777_221u32.to_le_bytes(),
    );
    write_two_band_geotiff(
        &b_path,
        GeoTiffSample::U32,
        &16_777_229u32.to_le_bytes(),
        &16_777_231u32.to_le_bytes(),
    );
    write_stac_item(&item_path, &a_path, &b_path);

    let engine = test_engine();
    let item_url = item_path.to_string_lossy();

    let cases: &[(&str, &str, [f64; 2])] = &[
        (
            "inline_assets_bidx",
            "assets=a|bidx=2&assets=b|bidx=2",
            [16_777_221.0, 16_777_231.0],
        ),
        (
            "asset_bidx_param",
            "assets=a&assets=b&asset_bidx=a|2&asset_bidx=b|2",
            [16_777_221.0, 16_777_231.0],
        ),
        (
            "repeated_single_asset",
            "assets=a|bidx=2&assets=a|bidx=1",
            [16_777_221.0, 16_777_217.0],
        ),
    ];

    for &(case_name, sel_query, expected) in cases {
        // Cross-check against /stac/point/0,0
        let pt_uri = format!("/stac/point/0,0?url={item_url}&{sel_query}");
        let pt_resp = get(&engine, &pt_uri).await;
        assert_eq!(
            pt_resp.status,
            StatusCode::OK,
            "{case_name} point failed: {}",
            String::from_utf8_lossy(&pt_resp.body)
        );
        let pt_vals: Vec<f64> = pt_resp.json()["values"]
            .as_array()
            .expect("point values array")
            .iter()
            .map(|v| v.as_f64().expect("numeric point value"))
            .collect();
        assert_eq!(pt_vals, expected, "{case_name}: /stac/point mismatch");

        for return_mask in [false, true] {
            let suffix = format!(
                "url={item_url}&{sel_query}&resampling=nearest&return_mask={return_mask}"
            );

            // 1. /stac/preview/4x4.npy
            let prev_uri = format!("/stac/preview/4x4.npy?{suffix}");
            let prev_resp = get(&engine, &prev_uri).await;
            assert_eq!(
                prev_resp.status,
                StatusCode::OK,
                "{case_name} preview (mask={return_mask}) failed: {}",
                String::from_utf8_lossy(&prev_resp.body)
            );
            verify_npy_planes(
                &format!("{case_name} preview mask={return_mask}"),
                &prev_resp.body,
                "<u4",
                &expected,
                4,
                return_mask,
            );

            // 2. /stac/bbox/-10,-10,10,10/4x4.npy
            let bbox_uri = format!("/stac/bbox/-10,-10,10,10/4x4.npy?{suffix}");
            let bbox_resp = get(&engine, &bbox_uri).await;
            assert_eq!(
                bbox_resp.status,
                StatusCode::OK,
                "{case_name} bbox (mask={return_mask}) failed: {}",
                String::from_utf8_lossy(&bbox_resp.body)
            );
            verify_npy_planes(
                &format!("{case_name} bbox mask={return_mask}"),
                &bbox_resp.body,
                "<u4",
                &expected,
                4,
                return_mask,
            );

            // 3. /stac/tiles/WebMercatorQuad/5/16/15.npy (strictly inside [-20, -20, 20, 20])
            let tile_uri = format!("/stac/tiles/WebMercatorQuad/5/16/15.npy?{suffix}");
            let tile_resp = get(&engine, &tile_uri).await;
            assert_eq!(
                tile_resp.status,
                StatusCode::OK,
                "{case_name} tile (mask={return_mask}) failed: {}",
                String::from_utf8_lossy(&tile_resp.body)
            );
            verify_npy_planes(
                &format!("{case_name} tile mask={return_mask}"),
                &tile_resp.body,
                "<u4",
                &expected,
                256,
                return_mask,
            );
        }
    }
}

#[tokio::test]
async fn stac_all_wide_dtypes_per_asset_bidx_exact() {
    struct WideCase {
        name: &'static str,
        sample: GeoTiffSample,
        descr: &'static str,
        a1: Vec<u8>,
        a2: Vec<u8>,
        b1: Vec<u8>,
        b2: Vec<u8>,
        expected: [f64; 2],
    }

    let cases = [
        WideCase {
            name: "int32",
            sample: GeoTiffSample::I32,
            descr: "<i4",
            a1: (-16_777_217i32).to_le_bytes().to_vec(),
            a2: (-16_777_221i32).to_le_bytes().to_vec(),
            b1: 16_777_229i32.to_le_bytes().to_vec(),
            b2: 16_777_231i32.to_le_bytes().to_vec(),
            expected: [-16_777_221.0, 16_777_231.0],
        },
        WideCase {
            name: "float64",
            sample: GeoTiffSample::F64,
            descr: "<f8",
            a1: 1_000_000.123_456_789_f64.to_le_bytes().to_vec(),
            a2: 1_000_000.987_654_321_f64.to_le_bytes().to_vec(),
            b1: (-2_000_000.111_111_111_f64).to_le_bytes().to_vec(),
            b2: (-2_000_000.999_888_777_f64).to_le_bytes().to_vec(),
            expected: [1_000_000.987_654_321, -2_000_000.999_888_777],
        },
        WideCase {
            name: "int64",
            sample: GeoTiffSample::I64,
            descr: "<i8",
            a1: (-1_000_000_000_001i64).to_le_bytes().to_vec(),
            a2: (-1_000_000_000_007i64).to_le_bytes().to_vec(),
            b1: 1_000_000_000_013i64.to_le_bytes().to_vec(),
            b2: 1_000_000_000_019i64.to_le_bytes().to_vec(),
            expected: [-1_000_000_000_007.0, 1_000_000_000_019.0],
        },
        WideCase {
            name: "uint64",
            sample: GeoTiffSample::U64,
            descr: "<u8",
            a1: 1_000_000_000_001u64.to_le_bytes().to_vec(),
            a2: 1_000_000_000_007u64.to_le_bytes().to_vec(),
            b1: 2_000_000_000_013u64.to_le_bytes().to_vec(),
            b2: 2_000_000_000_019u64.to_le_bytes().to_vec(),
            expected: [1_000_000_000_007.0, 2_000_000_000_019.0],
        },
    ];

    let engine = test_engine();
    for case in cases {
        let dir = TempDir::new(&format!("stac_wide_bidx_1273_{}", case.name));
        let a_path = dir.join("a.tif");
        let b_path = dir.join("b.tif");
        let item_path = dir.join("item.json");

        write_two_band_geotiff(&a_path, case.sample, &case.a1, &case.a2);
        write_two_band_geotiff(&b_path, case.sample, &case.b1, &case.b2);
        write_stac_item(&item_path, &a_path, &b_path);

        let item_url = item_path.to_string_lossy();
        let sel_query = "assets=a|bidx=2&assets=b|bidx=2";

        let pt_uri = format!("/stac/point/0,0?url={item_url}&{sel_query}");
        let pt_resp = get(&engine, &pt_uri).await;
        assert_eq!(pt_resp.status, StatusCode::OK, "{} point failed", case.name);
        let pt_vals: Vec<f64> = pt_resp.json()["values"]
            .as_array()
            .expect("point values array")
            .iter()
            .map(|v| v.as_f64().expect("numeric point value"))
            .collect();
        assert_eq!(pt_vals, case.expected, "{}: /stac/point mismatch", case.name);

        for return_mask in [false, true] {
            let suffix = format!(
                "url={item_url}&{sel_query}&resampling=nearest&return_mask={return_mask}"
            );

            let prev_resp = get(&engine, &format!("/stac/preview/4x4.npy?{suffix}")).await;
            assert_eq!(prev_resp.status, StatusCode::OK, "{} preview failed", case.name);
            verify_npy_planes(
                &format!("{} preview mask={return_mask}", case.name),
                &prev_resp.body,
                case.descr,
                &case.expected,
                4,
                return_mask,
            );

            let bbox_resp =
                get(&engine, &format!("/stac/bbox/-10,-10,10,10/4x4.npy?{suffix}")).await;
            assert_eq!(bbox_resp.status, StatusCode::OK, "{} bbox failed", case.name);
            verify_npy_planes(
                &format!("{} bbox mask={return_mask}", case.name),
                &bbox_resp.body,
                case.descr,
                &case.expected,
                4,
                return_mask,
            );

            let tile_resp =
                get(&engine, &format!("/stac/tiles/WebMercatorQuad/5/16/15.npy?{suffix}")).await;
            assert_eq!(tile_resp.status, StatusCode::OK, "{} tile failed", case.name);
            verify_npy_planes(
                &format!("{} tile mask={return_mask}", case.name),
                &tile_resp.body,
                case.descr,
                &case.expected,
                256,
                return_mask,
            );
        }
    }
}
