//! End-to-end regression tests for #1191:
//! - Patching tag 317 (Predictor) to Predictor 3 (floating-point) on integer COGs
//!   (`uint8`, `uint16`, `int32`) must fail on open with HTTP 400 and an error message
//!   naming both the predictor and the sample type.
//! - Patching tag 317 (Predictor) to Predictor 2 (horizontal differencing) on 1-, 4-,
//!   and 12-bit COGs must fail on open with HTTP 400 and an error message naming both
//!   the predictor and the bit depth / sample type.
//! - Valid Predictor 2 on `uint8`, `uint16`, `int32` and valid Predictor 3 on `float32`,
//!   `float64` must continue to return HTTP 200 cleanly.

use crate::common;
use cogzilla_codec::CompressionCodec;
use cogzilla_codec::predictor::{
    encode_predictor2_le, encode_predictor3_f32, encode_predictor3_f64,
};
use common::{GeoTiffBuilder, TempDir, get, test_engine};
use hyper::StatusCode;

/// Patch TIFF tag 317 (`Predictor`) in-place in a classic little-endian TIFF's first IFD.
fn patch_tiff_predictor(bytes: &mut [u8], new_predictor: u16) {
    assert_eq!(&bytes[0..2], b"II", "expected little-endian classic TIFF");
    let ifd_off = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
    let count = u16::from_le_bytes(bytes[ifd_off..ifd_off + 2].try_into().unwrap()) as usize;
    for i in 0..count {
        let entry = ifd_off + 2 + i * 12;
        let tag = u16::from_le_bytes(bytes[entry..entry + 2].try_into().unwrap());
        if tag == 317 {
            bytes[entry + 8..entry + 10].copy_from_slice(&new_predictor.to_le_bytes());
            return;
        }
    }
    panic!("TIFF tag 317 (Predictor) not found in IFD 0");
}

/// Build a 256x256 single-tile Deflate COG covering `[0, 0, 10, 10]` in EPSG:4326.
fn build_deflate_cog(bps: u16, sample_format: u16, predictor: u16, raw_tile: &[u8]) -> Vec<u8> {
    let compressed = CompressionCodec::Deflate.compress(raw_tile, 6).unwrap();
    GeoTiffBuilder::new(256, 256)
        .tiled(256, 256)
        .bps(bps)
        .sample_format(sample_format)
        .compression(8)
        .predictor(predictor)
        .geo_4326_bbox([0.0, 0.0, 10.0, 10.0])
        .tiles_bytes(vec![compressed])
        .build()
}

#[tokio::test]
async fn predictor_3_on_integer_cogs_is_rejected_on_open() {
    let tmp = TempDir::new("pred3_int_1191");
    let engine = test_engine();

    let cases: [(&str, u16, u16, usize, &str); 3] = [
        ("u8_pred3.tif", 8, 1, 256 * 256, "uint8"),
        ("u16_pred3.tif", 16, 1, 256 * 256 * 2, "uint16"),
        ("i32_pred3.tif", 32, 2, 256 * 256 * 4, "int32"),
    ];

    for (name, bps, sf, tile_len, expected_type) in cases {
        let raw = vec![42u8; tile_len];
        let mut tiff = build_deflate_cog(bps, sf, 1, &raw);
        patch_tiff_predictor(&mut tiff, 3);
        let path = tmp.join(name);
        std::fs::write(&path, &tiff).unwrap();
        let url = path.to_string_lossy();

        for req_path in [
            format!("/cog/info?url={url}"),
            format!("/cog/tiles/WebMercatorQuad/4/8/7.png?url={url}"),
            format!("/cog/point/5,5?url={url}"),
            format!("/cog/statistics?url={url}"),
        ] {
            let resp = get(&engine, &req_path).await;
            assert_eq!(
                resp.status,
                StatusCode::BAD_REQUEST,
                "expected 400 for {name} on {req_path}, got {} ({})",
                resp.status,
                String::from_utf8_lossy(&resp.body)
            );
            let body = String::from_utf8_lossy(&resp.body);
            assert!(
                body.contains("predictor 3") && body.contains(expected_type),
                "error body for {name} on {req_path} must name predictor 3 and {expected_type}, got: {body}"
            );
        }
    }
}

#[tokio::test]
async fn predictor_2_on_subbyte_and_12bit_cogs_is_rejected_on_open() {
    let tmp = TempDir::new("pred2_packed_1191");
    let engine = test_engine();

    let cases: [(&str, u16, usize, &str, &str); 3] = [
        ("u1_pred2.tif", 1, 256 * 32, "uint1", "1-bit"),
        ("u4_pred2.tif", 4, 256 * 128, "uint4", "4-bit"),
        ("u12_pred2.tif", 12, 256 * 384, "uint12", "12-bit"),
    ];

    for (name, bps, tile_len, expected_type, expected_bits) in cases {
        let raw = vec![0x55u8; tile_len];
        let mut tiff = build_deflate_cog(bps, 1, 1, &raw);
        patch_tiff_predictor(&mut tiff, 2);
        let path = tmp.join(name);
        std::fs::write(&path, &tiff).unwrap();
        let url = path.to_string_lossy();

        for req_path in [
            format!("/cog/info?url={url}"),
            format!("/cog/tiles/WebMercatorQuad/4/8/7.png?url={url}"),
            format!("/cog/point/5,5?url={url}"),
        ] {
            let resp = get(&engine, &req_path).await;
            assert_eq!(
                resp.status,
                StatusCode::BAD_REQUEST,
                "expected 400 for {name} on {req_path}, got {} ({})",
                resp.status,
                String::from_utf8_lossy(&resp.body)
            );
            let body = String::from_utf8_lossy(&resp.body);
            assert!(
                body.contains("predictor 2")
                    && body.contains(expected_type)
                    && body.contains(expected_bits),
                "error body for {name} on {req_path} must name predictor 2, {expected_type}, and {expected_bits}, got: {body}"
            );
        }
    }
}

#[tokio::test]
async fn valid_predictor_2_and_predictor_3_cogs_return_200() {
    let tmp = TempDir::new("valid_preds_1191");
    let engine = test_engine();

    // Valid Predictor 2 on uint8
    let mut u8_raw = vec![77u8; 256 * 256];
    encode_predictor2_le(&mut u8_raw, 256, 256, 1, 1).unwrap();
    let u8_path = tmp.join("u8_pred2.tif");
    std::fs::write(&u8_path, build_deflate_cog(8, 1, 2, &u8_raw)).unwrap();

    // Valid Predictor 2 on uint16
    let mut u16_raw: Vec<u8> = (0..256 * 256)
        .flat_map(|_| 1234u16.to_le_bytes())
        .collect();
    encode_predictor2_le(&mut u16_raw, 256, 256, 1, 2).unwrap();
    let u16_path = tmp.join("u16_pred2.tif");
    std::fs::write(&u16_path, build_deflate_cog(16, 1, 2, &u16_raw)).unwrap();

    // Valid Predictor 2 on int32
    let mut i32_raw: Vec<u8> = (0..256 * 256)
        .flat_map(|_| (-54321i32).to_le_bytes())
        .collect();
    encode_predictor2_le(&mut i32_raw, 256, 256, 1, 4).unwrap();
    let i32_path = tmp.join("i32_pred2.tif");
    std::fs::write(&i32_path, build_deflate_cog(32, 2, 2, &i32_raw)).unwrap();

    // Valid Predictor 3 on float32
    let mut f32_raw: Vec<u8> = (0..256 * 256)
        .flat_map(|_| 12.5f32.to_le_bytes())
        .collect();
    encode_predictor3_f32(&mut f32_raw, 256, 256, 1).unwrap();
    let f32_path = tmp.join("f32_pred3.tif");
    std::fs::write(&f32_path, build_deflate_cog(32, 3, 3, &f32_raw)).unwrap();

    // Valid Predictor 3 on float64
    let mut f64_raw: Vec<u8> = (0..256 * 256)
        .flat_map(|_| 98.75f64.to_le_bytes())
        .collect();
    encode_predictor3_f64(&mut f64_raw, 256, 256, 1).unwrap();
    let f64_path = tmp.join("f64_pred3.tif");
    std::fs::write(&f64_path, build_deflate_cog(64, 3, 3, &f64_raw)).unwrap();

    for (path, expected_val) in [
        (&u8_path, 77.0),
        (&u16_path, 1234.0),
        (&i32_path, -54321.0),
        (&f32_path, 12.5),
        (&f64_path, 98.75),
    ] {
        let url = path.to_string_lossy();
        let info = get(&engine, &format!("/cog/info?url={url}")).await;
        assert_eq!(info.status, StatusCode::OK, "info failed for {url}");

        let tile = get(
            &engine,
            &format!("/cog/tiles/WebMercatorQuad/4/8/7.png?url={url}"),
        )
        .await;
        assert_eq!(tile.status, StatusCode::OK, "tile failed for {url}");

        let pt = get(&engine, &format!("/cog/point/5,5?url={url}")).await;
        assert_eq!(pt.status, StatusCode::OK, "point failed for {url}");
        let got = pt.json()["values"][0].as_f64().unwrap();
        assert!(
            (got - expected_val).abs() < 1e-3,
            "expected {expected_val} for {url}, got {got}"
        );
    }
}
