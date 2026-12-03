//! Regression tests for GitHub issue #1275:
//! Toggling `return_mask=true` vs `return_mask=false` on first-valid numeric mosaic tiles
//! (`/mosaicjson/tiles`, `/mosaic/{name}/tiles`, `/mosaic/tiles`) must ONLY toggle whether
//! the validity mask plane is appended — wide pixel values (`float64`, `int32`, `uint32`)
//! must remain bit-for-bit identical across `return_mask=true` and `return_mask=false`.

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

fn two_scene_mosaicjson_doc(tile: TileCoord, s1: &Path, s2: &Path) -> Value {
    let qk = quadkey(tile);
    json!({
        "mosaicjson": "0.0.3",
        "minzoom": tile.z,
        "maxzoom": tile.z,
        "quadkey_zoom": tile.z,
        "bounds": [-180.0, -85.0511287798066, 180.0, 85.0511287798066],
        "tiles": { qk: [s1.to_string_lossy(), s2.to_string_lossy()] }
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

fn write_single_band_cog(
    path: &Path,
    tile: TileCoord,
    dim: u32,
    sample: GeoTiffSample,
    nodata: Option<f64>,
    hole_rows: u32,
    fill_val: f64,
) {
    let (min_x, min_y, max_x, max_y) = tile_bounds_3857(tile);
    let nodata_str = nodata.map(|v| v.to_string());
    let spec = GeoTiffSpec {
        width: dim,
        height: dim,
        bands: 1,
        sample,
        sample_format_tag: true,
        layout: GeoTiffLayout::Planar,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &[],
        nodata: nodata_str.as_deref(),
        bbox: [min_x, min_y, max_x, max_y],
        epsg: 3857,
    };
    let bytes = write_geotiff(&spec, |buf| {
        for y in 0..dim {
            for _x in 0..dim {
                let v = if y < hole_rows {
                    nodata.expect("hole_rows > 0 requires nodata")
                } else {
                    fill_val
                };
                match sample {
                    GeoTiffSample::F64 => buf.extend_from_slice(&v.to_le_bytes()),
                    GeoTiffSample::I32 => buf.extend_from_slice(&(v as i32).to_le_bytes()),
                    GeoTiffSample::U32 => buf.extend_from_slice(&(v as u32).to_le_bytes()),
                    _ => unreachable!(),
                }
            }
        }
    });
    fs::write(path, bytes).expect("write single-band cog");
}

#[tokio::test]
async fn mosaic_f64_return_mask_false_is_bit_exact_with_return_mask_true() {
    let dir = TempDir::new("mosaic_return_mask_f64_1275");
    let tile = TileCoord { z: 9, x: 270, y: 173 };
    let dim = 256usize;
    let n_px = dim * dim;
    let hole_rows = 32u32;
    let hole_px = (hole_rows as usize) * dim;

    let v1: f64 = 1.000_000_000_000_000_2;
    let v2: f64 = 1.000_000_000_000_000_4;
    assert_ne!(v1.to_bits(), 1.0f64.to_bits());
    assert_ne!(v2.to_bits(), 1.0f64.to_bits());
    assert_ne!(v1.to_bits(), v2.to_bits());

    // Scene 1: v1 with a nodata hole on top 32 rows; Scene 2: v2 fills the hole.
    let s1 = dir.path().join("scene1_f64.tif");
    let s2 = dir.path().join("scene2_f64.tif");
    write_single_band_cog(&s1, tile, dim as u32, GeoTiffSample::F64, Some(-9999.0), hole_rows, v1);
    write_single_band_cog(&s2, tile, dim as u32, GeoTiffSample::F64, None, 0, v2);

    let mj_path = dir.path().join("f64_mosaic.json");
    let mj_doc = two_scene_mosaicjson_doc(tile, &s1, &s2);
    fs::write(&mj_path, serde_json::to_vec(&mj_doc).unwrap()).unwrap();

    let engine = test_engine();
    let reg_body = json!({ "name": "f64_1275", "catalog": mj_doc });
    let (reg_st, _) = post_json(&engine, "/mosaic/register", &reg_body).await;
    assert_eq!(reg_st, StatusCode::OK);

    let routes = [
        (
            "mosaicjson",
            format!(
                "/mosaicjson/tiles/WebMercatorQuad/{}/{}/{}.npy?url={}&resampling=nearest&pixel_selection=first",
                tile.z, tile.x, tile.y, mj_path.display()
            ),
        ),
        (
            "registered_mosaic",
            format!(
                "/mosaic/f64_1275/tiles/WebMercatorQuad/{}/{}/{}.npy?resampling=nearest&pixel_selection=first",
                tile.z, tile.x, tile.y
            ),
        ),
        (
            "dynamic_mosaic",
            format!(
                "/mosaic/tiles/WebMercatorQuad/{}/{}/{}.npy?url={}&url={}&resampling=nearest&pixel_selection=first",
                tile.z, tile.x, tile.y, s1.display(), s2.display()
            ),
        ),
    ];

    let plane_bytes = n_px * 8;
    for (label, base_url) in routes {
        let resp_t = get(&engine, &format!("{base_url}&return_mask=true")).await;
        assert_eq!(resp_t.status, StatusCode::OK, "{label} return_mask=true");
        let resp_f = get(&engine, &format!("{base_url}&return_mask=false")).await;
        assert_eq!(resp_f.status, StatusCode::OK, "{label} return_mask=false");

        let npy_t = parse_npy(&resp_t.body);
        let npy_f = parse_npy(&resp_f.body);

        assert_eq!(npy_t.descr, "<f8", "{label} return_mask=true dtype");
        assert_eq!(npy_f.descr, "<f8", "{label} return_mask=false dtype");
        assert_eq!(npy_t.shape, vec![2, dim, dim], "{label} return_mask=true shape");
        assert_eq!(npy_f.shape, vec![1, dim, dim], "{label} return_mask=false shape");
        assert_eq!(npy_t.body.len(), 2 * plane_bytes, "{label} return_mask=true body len");
        assert_eq!(npy_f.body.len(), plane_bytes, "{label} return_mask=false body len");

        // Data plane must be bit-for-bit identical between return_mask=true and return_mask=false!
        assert_eq!(
            &npy_t.body[..plane_bytes],
            npy_f.body,
            "{label}: data plane differs between return_mask=true and return_mask=false"
        );

        // Verify exact f64 values: top hole_px from scene 2 (v2), rest from scene 1 (v1).
        for px in 0..n_px {
            let off = px * 8;
            let got = f64::from_le_bytes(npy_f.body[off..off + 8].try_into().unwrap());
            let expected = if px < hole_px { v2 } else { v1 };
            assert_eq!(
                got.to_bits(),
                expected.to_bits(),
                "{label}: px {px} expected {expected:?} got {got:?}"
            );
            let mask_off = plane_bytes + off;
            let m = f64::from_le_bytes(npy_t.body[mask_off..mask_off + 8].try_into().unwrap());
            assert_eq!(m, f64::MAX, "{label}: px {px} expected valid mask");
        }
    }

    // Also verify GeoTIFF (.tif) with no nodata preserves exact f64 under return_mask=true and false.
    let s1_clean = dir.path().join("scene1_clean_f64.tif");
    write_single_band_cog(&s1_clean, tile, dim as u32, GeoTiffSample::F64, None, 0, v1);
    let mj_clean = dir.path().join("f64_clean_mosaic.json");
    fs::write(
        &mj_clean,
        serde_json::to_vec(&two_scene_mosaicjson_doc(tile, &s1_clean, &s2)).unwrap(),
    )
    .unwrap();

    for return_mask in [true, false] {
        let url = format!(
            "/mosaicjson/tiles/WebMercatorQuad/{}/{}/{}.tif?url={}&resampling=nearest&pixel_selection=first&return_mask={return_mask}",
            tile.z, tile.x, tile.y, mj_clean.display()
        );
        let resp = get(&engine, &url).await;
        assert_eq!(resp.status, StatusCode::OK, "tif return_mask={return_mask}");
        let tif_bytes = &resp.body;
        let index = cogzilla_tiff::parse_cog(tif_bytes).expect("valid geotiff");
        let ifd = index.full_res();
        assert_eq!(ifd.sample_type, cogzilla_raster::SampleType::Float64);
        assert_eq!(ifd.samples_per_pixel, 1);
        assert_eq!(ifd.mask_ifd.is_some(), return_mask);
        let start = *ifd.tile_offsets.first().unwrap() as usize;
        let sample = f64::from_le_bytes(tif_bytes[start..start + 8].try_into().unwrap());
        assert_eq!(
            sample.to_bits(),
            v1.to_bits(),
            "tif return_mask={return_mask}: expected exact f64 {v1:?}, got {sample:?}"
        );
    }
}

#[tokio::test]
async fn mosaic_int32_and_uint32_return_mask_false_is_bit_exact_with_return_mask_true() {
    let dir = TempDir::new("mosaic_return_mask_int32_uint32_1275");
    let tile = TileCoord { z: 9, x: 270, y: 173 };
    let dim = 256usize;
    let n_px = dim * dim;
    let hole_rows = 32u32;
    let hole_px = (hole_rows as usize) * dim;
    let plane_bytes = n_px * 4;

    let engine = test_engine();

    let cases: &[(&str, GeoTiffSample, &str, f64, f64, f64)] = &[
        ("int32", GeoTiffSample::I32, "<i4", -9999.0, 16_777_217.0, 16_777_219.0),
        ("uint32", GeoTiffSample::U32, "<u4", 0.0, 16_777_217.0, 16_777_219.0),
    ];

    for &(tag, sample, expected_descr, nodata, v1, v2) in cases {
        let s1 = dir.path().join(format!("{tag}_s1.tif"));
        let s2 = dir.path().join(format!("{tag}_s2.tif"));
        write_single_band_cog(&s1, tile, dim as u32, sample, Some(nodata), hole_rows, v1);
        write_single_band_cog(&s2, tile, dim as u32, sample, None, 0, v2);

        let mj_path = dir.path().join(format!("{tag}_mosaic.json"));
        let mj_doc = two_scene_mosaicjson_doc(tile, &s1, &s2);
        fs::write(&mj_path, serde_json::to_vec(&mj_doc).unwrap()).unwrap();

        let base_url = format!(
            "/mosaicjson/tiles/WebMercatorQuad/{}/{}/{}.npy?url={}&resampling=nearest&pixel_selection=first",
            tile.z, tile.x, tile.y, mj_path.display()
        );
        let resp_t = get(&engine, &format!("{base_url}&return_mask=true")).await;
        assert_eq!(resp_t.status, StatusCode::OK, "{tag} return_mask=true");
        let resp_f = get(&engine, &format!("{base_url}&return_mask=false")).await;
        assert_eq!(resp_f.status, StatusCode::OK, "{tag} return_mask=false");

        let npy_t = parse_npy(&resp_t.body);
        let npy_f = parse_npy(&resp_f.body);

        assert_eq!(npy_t.descr, expected_descr, "{tag} return_mask=true dtype");
        assert_eq!(npy_f.descr, expected_descr, "{tag} return_mask=false dtype");
        assert_eq!(npy_t.shape, vec![2, dim, dim], "{tag} return_mask=true shape");
        assert_eq!(npy_f.shape, vec![1, dim, dim], "{tag} return_mask=false shape");
        assert_eq!(
            &npy_t.body[..plane_bytes],
            npy_f.body,
            "{tag}: data plane differs between return_mask=true and return_mask=false"
        );

        let top_px = match sample {
            GeoTiffSample::I32 => f64::from(i32::from_le_bytes(npy_f.body[0..4].try_into().unwrap())),
            GeoTiffSample::U32 => f64::from(u32::from_le_bytes(npy_f.body[0..4].try_into().unwrap())),
            _ => unreachable!(),
        };
        let bot_off = hole_px * 4;
        let bot_px = match sample {
            GeoTiffSample::I32 => f64::from(i32::from_le_bytes(npy_f.body[bot_off..bot_off + 4].try_into().unwrap())),
            GeoTiffSample::U32 => f64::from(u32::from_le_bytes(npy_f.body[bot_off..bot_off + 4].try_into().unwrap())),
            _ => unreachable!(),
        };
        assert_eq!(top_px, v2, "{tag}: hole pixel should come from scene 2 without f32 truncation");
        assert_eq!(bot_px, v1, "{tag}: valid pixel should come from scene 1 without f32 truncation");
    }
}
