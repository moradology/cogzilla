//! Regression tests for GitHub issue #1278:
//! Mosaic `.npy` tiles with `nodata=` (`/mosaicjson/tiles/...npy?nodata=N`,
//! `/mosaic/{name}/tiles/...npy?nodata=N`, `/mosaic/tiles/...npy?nodata=N`)
//! must return a valid `\x93NUMPY`-framed `.npy` array with exact `(bands + 1, H, W)`
//! shape, native dtype, full f64 precision, and accurate nodata mask for wide
//! source types (`int32`, `uint32`, `float64`, `int64`, `uint64`) — including
//! single-band, multi-band (`bidx=1&bidx=2`), and `@2x` (`512x512`).

use crate::common;
use std::fs;
use std::path::Path;

use cogzilla_proj::{TileCoord, tile_bounds_3857};
use cogzilla_tiff::geotiff::{
    GeoTiffLayout, GeoTiffPhotometric, GeoTiffSample, GeoTiffSpec, write_geotiff,
};
use common::{TempDir, get, post_json, test_engine};
use hyper::StatusCode;
use serde_json::{Value, json};

fn quadkey(tile: TileCoord) -> String {
    let mut s = String::with_capacity(tile.z as usize);
    for i in (0..tile.z).rev() {
        let mut digit = 0u8;
        let mask = 1u32 << i;
        if (tile.x & mask) != 0 {
            digit += 1;
        }
        if (tile.y & mask) != 0 {
            digit += 2;
        }
        s.push((b'0' + digit) as char);
    }
    s
}

fn single_scene_mosaicjson_doc(tile: TileCoord, cog_path: &Path) -> Value {
    let qk = quadkey(tile);
    json!({
        "mosaicjson": "0.0.3",
        "minzoom": tile.z,
        "maxzoom": tile.z,
        "quadkey_zoom": tile.z,
        "bounds": [-180.0, -85.0511287798066, 180.0, 85.0511287798066],
        "tiles": { qk: [cog_path.to_string_lossy()] }
    })
}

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

fn mask_sample_state(descr: &str, chunk: &[u8]) -> Option<bool> {
    match descr {
        "<i4" => match i32::from_le_bytes(chunk.try_into().unwrap()) {
            i32::MAX => Some(true),
            i32::MIN => Some(false),
            _ => None,
        },
        "<u4" => match u32::from_le_bytes(chunk.try_into().unwrap()) {
            u32::MAX => Some(true),
            u32::MIN => Some(false),
            _ => None,
        },
        "<f8" => {
            let v = f64::from_le_bytes(chunk.try_into().unwrap());
            if v == f64::MAX {
                Some(true)
            } else if v == f64::MIN {
                Some(false)
            } else {
                None
            }
        }
        "<i8" => match i64::from_le_bytes(chunk.try_into().unwrap()) {
            i64::MAX => Some(true),
            i64::MIN => Some(false),
            _ => None,
        },
        "<u8" => match u64::from_le_bytes(chunk.try_into().unwrap()) {
            u64::MAX => Some(true),
            u64::MIN => Some(false),
            _ => None,
        },
        other => panic!("unexpected npy descr: {other}"),
    }
}

struct ExpectedNpyTile<'a> {
    descr: &'a str,
    data_bands: usize,
    dim: usize,
    masked_px: usize,
    b1_valid: f64,
    b2_valid: Option<f64>,
}

fn verify_npy_tile(label: &str, bytes: &[u8], expected: &ExpectedNpyTile<'_>) {
    let ExpectedNpyTile {
        descr: expected_descr,
        data_bands: expected_data_bands,
        dim: expected_dim,
        masked_px: expected_masked_px,
        b1_valid: expected_b1_valid,
        b2_valid: expected_b2_valid,
    } = *expected;
    let npy = parse_npy(bytes);
    assert_eq!(npy.descr, expected_descr, "{label}: dtype mismatch");
    assert_eq!(
        npy.shape,
        vec![expected_data_bands + 1, expected_dim, expected_dim],
        "{label}: shape mismatch"
    );
    let elem_sz = sample_elem_bytes(&npy.descr);
    let n_px = expected_dim * expected_dim;
    assert_eq!(
        npy.body.len(),
        (expected_data_bands + 1) * n_px * elem_sz,
        "{label}: body byte length mismatch"
    );

    let plane_bytes = n_px * elem_sz;
    let mask_plane = &npy.body[expected_data_bands * plane_bytes..(expected_data_bands + 1) * plane_bytes];
    let mut masked_count = 0usize;
    let mut valid_count = 0usize;
    for px in 0..n_px {
        match mask_sample_state(&npy.descr, &mask_plane[px * elem_sz..(px + 1) * elem_sz]) {
            Some(true) => valid_count += 1,
            Some(false) => masked_count += 1,
            None => panic!("{label}: unexpected mask value at px {px}"),
        }
    }
    assert_eq!(masked_count, expected_masked_px, "{label}: masked pixel count mismatch");
    assert_eq!(valid_count, n_px - expected_masked_px, "{label}: valid pixel count mismatch");

    // Check first valid pixel (last pixel in tile) preserves exact value without f32 loss.
    let valid_px = n_px - 1;
    let b1_val = read_elem_as_f64(
        &npy.descr,
        &npy.body[valid_px * elem_sz..(valid_px + 1) * elem_sz],
    );
    assert_eq!(b1_val, expected_b1_valid, "{label}: band 1 valid pixel value mismatch");

    if let Some(exp_b2) = expected_b2_valid {
        let b2_off = plane_bytes + valid_px * elem_sz;
        let b2_val = read_elem_as_f64(&npy.descr, &npy.body[b2_off..b2_off + elem_sz]);
        assert_eq!(b2_val, exp_b2, "{label}: band 2 valid pixel value mismatch");
    }
}

struct WideCogSpec {
    tile: TileCoord,
    dim: u32,
    sample: GeoTiffSample,
    nodata_val: f64,
    b1_valid: f64,
    b2_valid: f64,
    masked_rows: u32,
}

fn write_2band_wide_cog(path: &Path, cog: &WideCogSpec) {
    let WideCogSpec {
        tile,
        dim,
        sample,
        nodata_val,
        b1_valid,
        b2_valid,
        masked_rows,
    } = *cog;
    let (min_x, min_y, max_x, max_y) = tile_bounds_3857(tile);
    let spec = GeoTiffSpec {
        width: dim,
        height: dim,
        bands: 2,
        sample,
        sample_format_tag: true,
        layout: GeoTiffLayout::Planar,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &[],
        nodata: None, // Deliberately no embedded nodata; supplied via `?nodata=...`
        bbox: [min_x, min_y, max_x, max_y],
        epsg: 3857,
    };
    let bytes = write_geotiff(&spec, |buf| {
        for b in 0..2 {
            let valid_val = if b == 0 { b1_valid } else { b2_valid };
            for y in 0..dim {
                for _x in 0..dim {
                    let v = if y < masked_rows { nodata_val } else { valid_val };
                    match sample {
                        GeoTiffSample::I32 => buf.extend_from_slice(&(v as i32).to_le_bytes()),
                        GeoTiffSample::U32 => buf.extend_from_slice(&(v as u32).to_le_bytes()),
                        GeoTiffSample::F64 => buf.extend_from_slice(&v.to_le_bytes()),
                        GeoTiffSample::I64 => buf.extend_from_slice(&(v as i64).to_le_bytes()),
                        GeoTiffSample::U64 => buf.extend_from_slice(&(v as u64).to_le_bytes()),
                        _ => unreachable!(),
                    }
                }
            }
        }
    });
    fs::write(path, bytes).expect("write wide cog");
}

#[tokio::test]
async fn mosaic_npy_with_nodata_preserves_header_bands_and_f64_precision_for_wide_dtypes() {
    let dir = TempDir::new("mosaic_npy_f64_header_1278");
    let tile = TileCoord { z: 9, x: 270, y: 173 };
    let dim = 256u32;
    let masked_rows = 16u32;
    let masked_px_1x = (masked_rows * dim) as usize;
    let masked_px_2x = (masked_rows * 2 * dim * 2) as usize;

    // Values chosen above 2^24 (16_777_216) so f32 quantization would corrupt them!
    let cases: &[(&str, GeoTiffSample, &str, &str, f64, f64, f64)] = &[
        ("int32", GeoTiffSample::I32, "<i4", "-9999", -9999.0, 16_777_217.0, -33_554_435.0),
        ("uint32", GeoTiffSample::U32, "<u4", "0", 0.0, 16_777_219.0, 4_000_000_001.0),
        ("float64", GeoTiffSample::F64, "<f8", "-9999", -9999.0, 16_777_217.25, 1_000_000.125),
        ("int64", GeoTiffSample::I64, "<i8", "-9999", -9999.0, 100_000_003.0, -200_000_007.0),
        ("uint64", GeoTiffSample::U64, "<u8", "0", 0.0, 100_000_005.0, 5_000_000_009.0),
    ];

    let engine = test_engine();

    for &(label, sample, descr, nodata_qs, nodata_val, b1_valid, b2_valid) in cases {
        let cog_path = dir.join(format!("{label}.tif"));
        write_2band_wide_cog(
            &cog_path,
            &WideCogSpec {
                tile,
                dim,
                sample,
                nodata_val,
                b1_valid,
                b2_valid,
                masked_rows,
            },
        );

        let mj_doc = single_scene_mosaicjson_doc(tile, &cog_path);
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

        // 1. Single-band (`bidx=1`) with `nodata=` across /cog, /mosaicjson, /mosaic/{name}, /mosaic/tiles
        let r_cog_1b = get(
            &engine,
            &format!(
                "/cog/tiles/WebMercatorQuad/{}/{}/{}.npy?url={cog_url}&bidx=1&nodata={nodata_qs}",
                tile.z, tile.x, tile.y
            ),
        )
        .await;
        assert_eq!(r_cog_1b.status, StatusCode::OK, "{label} /cog 1b");
        let expected_1b = ExpectedNpyTile {
            descr,
            data_bands: 1,
            dim: 256,
            masked_px: masked_px_1x,
            b1_valid,
            b2_valid: None,
        };
        verify_npy_tile(&format!("{label} /cog 1b"), &r_cog_1b.body, &expected_1b);

        for (route_name, uri) in [
            (
                "mosaicjson 1b",
                format!(
                    "/mosaicjson/tiles/WebMercatorQuad/{}/{}/{}.npy?url={mj_url}&bidx=1&nodata={nodata_qs}",
                    tile.z, tile.x, tile.y
                ),
            ),
            (
                "named mosaic 1b",
                format!(
                    "/mosaic/{label}/tiles/WebMercatorQuad/{}/{}/{}.npy?bidx=1&nodata={nodata_qs}",
                    tile.z, tile.x, tile.y
                ),
            ),
            (
                "dynamic mosaic 1b",
                format!(
                    "/mosaic/tiles/WebMercatorQuad/{}/{}/{}.npy?url={cog_url}&bidx=1&nodata={nodata_qs}",
                    tile.z, tile.x, tile.y
                ),
            ),
        ] {
            let r = get(&engine, &uri).await;
            assert_eq!(
                r.status,
                StatusCode::OK,
                "{label} {route_name}: {}",
                String::from_utf8_lossy(&r.body)
            );
            verify_npy_tile(&format!("{label} {route_name}"), &r.body, &expected_1b);
            assert_eq!(
                r.body, r_cog_1b.body,
                "{label} {route_name} must be byte-identical to /cog"
            );
        }

        // 2. Multi-band (`bidx=1&bidx=2`) with `nodata=` across /cog, /mosaicjson, /mosaic/{name}
        let r_cog_2b = get(
            &engine,
            &format!(
                "/cog/tiles/WebMercatorQuad/{}/{}/{}.npy?url={cog_url}&bidx=1&bidx=2&nodata={nodata_qs}",
                tile.z, tile.x, tile.y
            ),
        )
        .await;
        assert_eq!(r_cog_2b.status, StatusCode::OK, "{label} /cog 2b");
        let expected_2b = ExpectedNpyTile {
            descr,
            data_bands: 2,
            dim: 256,
            masked_px: masked_px_1x,
            b1_valid,
            b2_valid: Some(b2_valid),
        };
        verify_npy_tile(&format!("{label} /cog 2b"), &r_cog_2b.body, &expected_2b);

        for (route_name, uri) in [
            (
                "mosaicjson 2b",
                format!(
                    "/mosaicjson/tiles/WebMercatorQuad/{}/{}/{}.npy?url={mj_url}&bidx=1&bidx=2&nodata={nodata_qs}",
                    tile.z, tile.x, tile.y
                ),
            ),
            (
                "named mosaic 2b",
                format!(
                    "/mosaic/{label}/tiles/WebMercatorQuad/{}/{}/{}.npy?bidx=1&bidx=2&nodata={nodata_qs}",
                    tile.z, tile.x, tile.y
                ),
            ),
        ] {
            let r = get(&engine, &uri).await;
            assert_eq!(
                r.status,
                StatusCode::OK,
                "{label} {route_name}: {}",
                String::from_utf8_lossy(&r.body)
            );
            verify_npy_tile(&format!("{label} {route_name}"), &r.body, &expected_2b);
            assert_eq!(
                r.body, r_cog_2b.body,
                "{label} {route_name} must be byte-identical to /cog"
            );
        }

        // 3. `@2x` (`512x512`) with `bidx=1&bidx=2&nodata=` across /mosaicjson and /mosaic/{name}
        let expected_2b_2x = ExpectedNpyTile {
            descr,
            data_bands: 2,
            dim: 512,
            masked_px: masked_px_2x,
            b1_valid,
            b2_valid: Some(b2_valid),
        };
        for (route_name, uri) in [
            (
                "mosaicjson 2b @2x",
                format!(
                    "/mosaicjson/tiles/WebMercatorQuad/{}/{}/{}@2x.npy?url={mj_url}&bidx=1&bidx=2&nodata={nodata_qs}",
                    tile.z, tile.x, tile.y
                ),
            ),
            (
                "named mosaic 2b @2x",
                format!(
                    "/mosaic/{label}/tiles/WebMercatorQuad/{}/{}/{}@2x.npy?bidx=1&bidx=2&nodata={nodata_qs}",
                    tile.z, tile.x, tile.y
                ),
            ),
        ] {
            let r = get(&engine, &uri).await;
            assert_eq!(
                r.status,
                StatusCode::OK,
                "{label} {route_name}: {}",
                String::from_utf8_lossy(&r.body)
            );
            verify_npy_tile(&format!("{label} {route_name}"), &r.body, &expected_2b_2x);
        }
    }
}
