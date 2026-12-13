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
use cogzilla_raster::SampleType;
use cogzilla_tiff::fixture::GeoTiffBuilder;
use cogzilla_tiff::geotiff::GeoTiffSample;
use common::{
    TempDir, get, npy_elem_bytes as sample_elem_bytes, parse_npy, post_json,
    read_npy_elem_as_f64 as read_elem_as_f64, test_engine,
};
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
    let mask_plane =
        &npy.body[expected_data_bands * plane_bytes..(expected_data_bands + 1) * plane_bytes];
    let mut masked_count = 0usize;
    let mut valid_count = 0usize;
    for px in 0..n_px {
        match mask_sample_state(&npy.descr, &mask_plane[px * elem_sz..(px + 1) * elem_sz]) {
            Some(true) => valid_count += 1,
            Some(false) => masked_count += 1,
            None => panic!("{label}: unexpected mask value at px {px}"),
        }
    }
    assert_eq!(
        masked_count, expected_masked_px,
        "{label}: masked pixel count mismatch"
    );
    assert_eq!(
        valid_count,
        n_px - expected_masked_px,
        "{label}: valid pixel count mismatch"
    );

    // Check first valid pixel (last pixel in tile) preserves exact value without f32 loss.
    let valid_px = n_px - 1;
    let b1_val = read_elem_as_f64(
        &npy.descr,
        &npy.body[valid_px * elem_sz..(valid_px + 1) * elem_sz],
    );
    assert_eq!(
        b1_val, expected_b1_valid,
        "{label}: band 1 valid pixel value mismatch"
    );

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
    let [min_x, min_y, max_x, max_y] = tile_bounds_3857(tile).to_array();
    let st = match sample {
        GeoTiffSample::I32 => SampleType::Int32,
        GeoTiffSample::U32 => SampleType::Uint32,
        GeoTiffSample::F64 => SampleType::Float64,
        GeoTiffSample::I64 => SampleType::Int64,
        GeoTiffSample::U64 => SampleType::Uint64,
        _ => unreachable!(),
    };
    // Deliberately no embedded nodata; supplied via `?nodata=...`
    let bytes = GeoTiffBuilder::new(dim, dim)
        .epsg(3857)
        .bounds([min_x, min_y, max_x, max_y])
        .build_typed_f64_fn(st, 2, |b, _, y| {
            if y < masked_rows {
                nodata_val
            } else if b == 0 {
                b1_valid
            } else {
                b2_valid
            }
        });
    fs::write(path, bytes).expect("write wide cog");
}

#[tokio::test]
async fn mosaic_npy_with_nodata_preserves_header_bands_and_f64_precision_for_wide_dtypes() {
    let dir = TempDir::new("mosaic_npy_f64_header_1278");
    let tile = TileCoord::new(9, 270, 173);
    let dim = 256u32;
    let masked_rows = 16u32;
    let masked_px_1x = (masked_rows * dim) as usize;
    let masked_px_2x = (masked_rows * 2 * dim * 2) as usize;

    // Values chosen above 2^24 (16_777_216) so f32 quantization would corrupt them!
    let cases: &[(&str, GeoTiffSample, &str, &str, f64, f64, f64)] = &[
        (
            "int32",
            GeoTiffSample::I32,
            "<i4",
            "-9999",
            -9999.0,
            16_777_217.0,
            -33_554_435.0,
        ),
        (
            "uint32",
            GeoTiffSample::U32,
            "<u4",
            "0",
            0.0,
            16_777_219.0,
            4_000_000_001.0,
        ),
        (
            "float64",
            GeoTiffSample::F64,
            "<f8",
            "-9999",
            -9999.0,
            16_777_217.25,
            1_000_000.125,
        ),
        (
            "int64",
            GeoTiffSample::I64,
            "<i8",
            "-9999",
            -9999.0,
            100_000_003.0,
            -200_000_007.0,
        ),
        (
            "uint64",
            GeoTiffSample::U64,
            "<u8",
            "0",
            0.0,
            100_000_005.0,
            5_000_000_009.0,
        ),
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

#[tokio::test]
async fn mosaic_tile_precision_scan_and_renderer_admit_the_same_scenes() {
    let dir = TempDir::new("mosaic_tile_admission_1804");
    let tile = TileCoord::new(9, 270, 173);
    let [west, south, east, north] = tile_bounds_3857(tile).to_array();
    let builder = GeoTiffBuilder::new(16, 16)
        .epsg(3857)
        .bounds([west, south, east, north]);
    let narrow = builder
        .clone()
        .build_typed_f64_fn(SampleType::Uint8, 1, |_, _, _| 1.0);
    let wide = builder.build_typed_f64_fn(SampleType::Int32, 1, |_, _, _| 16_777_217.0);
    let mut urls: Vec<_> = (0..64)
        .map(|i| {
            let path = dir.join(format!("{i}.tif"));
            fs::write(&path, &narrow).unwrap();
            path.to_string_lossy().into_owned()
        })
        .collect();
    let wide_path = dir.join("wide.tif");
    fs::write(&wide_path, wide).unwrap();
    urls.push(wide_path.to_string_lossy().into_owned());

    let engine = test_engine();
    for (position, expected) in [(65, 1.0), (64, 16_777_217.0)] {
        let mut doc = single_scene_mosaicjson_doc(tile, &wide_path);
        doc["tiles"][quadkey(tile)] = json!(urls);
        let json_path = dir.join(format!("mosaic-{position}.json"));
        fs::write(&json_path, serde_json::to_vec(&doc).unwrap()).unwrap();

        let response = get(
            &engine,
            &format!(
                "/mosaicjson/tiles/WebMercatorQuad/{}/{}/{}.npy?url={}&pixel_selection=highest&return_mask=false&tilesize=64",
                tile.z, tile.x, tile.y, json_path.display(),
            ),
        )
        .await;
        assert_eq!(
            response.status,
            StatusCode::OK,
            "{}",
            String::from_utf8_lossy(&response.body)
        );
        let npy = parse_npy(&response.body);
        let sample = match npy.descr.as_str() {
            "|u1" => f64::from(npy.body[0]),
            "<i4" => read_elem_as_f64(&npy.descr, &npy.body[..4]),
            descr => panic!("unexpected mosaic dtype {descr}"),
        };
        assert_eq!(sample, expected, "wide scene at position {position}");
        urls.swap(63, 64);
    }
}
