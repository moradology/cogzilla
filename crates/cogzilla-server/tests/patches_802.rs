//! Integration tests for GeoAI Morton-batched multi-patch tensor streaming (`POST /*/patches`, #802).

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use bytes::Bytes;
use cogzilla_proj::CrsModel;
use cogzilla_server::aimd::AimdLimiter;
use cogzilla_server::catalog::{SceneCatalog, load_catalog_json_str};
use cogzilla_server::config::Config;
use cogzilla_server::engine::TileEngine;
use cogzilla_server::http::handle_request;
use cogzilla_server::stats::patches::{
    MortonGridHint, PatchBatchSpec, PatchDstCrs, PatchFormat, PatchInputs, PatchOnError,
    PatchOrder, plan_chips,
};
use http_body_util::{BodyExt, Full};
use hyper::{Request, StatusCode};
use serde_json::{Value, json};

fn test_engine() -> Arc<TileEngine> {
    Arc::new(TileEngine::new(64 * 1024 * 1024))
}

async fn post_patches(
    engine: &Arc<TileEngine>,
    uri: &str,
    body: Bytes,
) -> (StatusCode, Option<String>, Result<Bytes, String>) {
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .body(Full::new(body))
        .unwrap();
    let resp = handle_request(Arc::clone(engine), req).await.unwrap();
    let status = resp.status();
    let ct = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let collected = resp
        .into_body()
        .collect()
        .await
        .map(|c| c.to_bytes())
        .map_err(|e| e.to_string());
    (status, ct, collected)
}

async fn get_bytes(engine: &Arc<TileEngine>, uri: &str) -> (StatusCode, Option<String>, Bytes) {
    let req = Request::builder()
        .method("GET")
        .uri(uri)
        .body(Full::new(Bytes::new()))
        .unwrap();
    let resp = handle_request(Arc::clone(engine), req).await.unwrap();
    let status = resp.status();
    let allow = resp
        .headers()
        .get("allow")
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, allow, bytes)
}

/// Write an uncompressed tiled planar Float32 GeoTIFF in a projected EPSG (e.g. UTM `32632`).
#[allow(clippy::too_many_arguments)]
fn write_projected_tiled_f32_cog(
    path: &Path,
    epsg: u16,
    bands: u16,
    width: u32,
    height: u32,
    tile_w: u32,
    tile_h: u32,
    origin_x: f64,
    origin_y: f64,
    px_m: f64,
    value_at: impl Fn(u16, u32, u32) -> f32,
) {
    let ntx = width.div_ceil(tile_w);
    let nty = height.div_ceil(tile_h);
    let tiles_per_band = (ntx * nty) as usize;
    let num_tiles = tiles_per_band * (bands as usize);
    let tile_bytes = (tile_w * tile_h * 4) as usize;

    let num_tags: u16 = 15;
    let ifd_offset: u32 = 8;
    let extra_start: u32 = ifd_offset + 2 + u32::from(num_tags) * 12 + 4;

    let offsets_off = extra_start;
    let counts_off = offsets_off + (num_tiles as u32) * 4;
    let scale_off = counts_off + (num_tiles as u32) * 4;
    let tie_off = scale_off + 24;
    let geokey_off = tie_off + 48;
    let data_start = geokey_off + 32;

    let mut tile_offsets = Vec::with_capacity(num_tiles);
    let mut tile_counts = Vec::with_capacity(num_tiles);
    let mut tile_payloads = Vec::with_capacity(num_tiles * tile_bytes);

    let mut cur_off = data_start;
    for b in 0..bands {
        for ty in 0..nty {
            for tx in 0..ntx {
                tile_offsets.push(cur_off);
                tile_counts.push(tile_bytes as u32);
                for py in 0..tile_h {
                    let y = ty * tile_h + py;
                    for px in 0..tile_w {
                        let x = tx * tile_w + px;
                        let v = if x < width && y < height {
                            value_at(b, x, y)
                        } else {
                            f32::NAN
                        };
                        tile_payloads.extend_from_slice(&v.to_le_bytes());
                    }
                }
                cur_off += tile_bytes as u32;
            }
        }
    }

    let mut out = Vec::with_capacity(data_start as usize + tile_payloads.len());
    out.extend_from_slice(b"II");
    out.extend_from_slice(&42u16.to_le_bytes());
    out.extend_from_slice(&ifd_offset.to_le_bytes());
    out.extend_from_slice(&num_tags.to_le_bytes());

    let push_tag = |buf: &mut Vec<u8>, tag: u16, ty: u16, count: u32, val_or_off: u32| {
        buf.extend_from_slice(&tag.to_le_bytes());
        buf.extend_from_slice(&ty.to_le_bytes());
        buf.extend_from_slice(&count.to_le_bytes());
        buf.extend_from_slice(&val_or_off.to_le_bytes());
    };
    push_tag(&mut out, 256, 4, 1, width); // ImageWidth
    push_tag(&mut out, 257, 4, 1, height); // ImageLength
    push_tag(&mut out, 258, 3, 1, 32); // BitsPerSample
    push_tag(&mut out, 259, 3, 1, 1); // Compression = None
    push_tag(&mut out, 262, 3, 1, 1); // Photometric = MinIsBlack
    push_tag(&mut out, 277, 3, 1, u32::from(bands)); // SamplesPerPixel
    push_tag(&mut out, 284, 3, 1, 2); // PlanarConfiguration = Separate (2)
    push_tag(&mut out, 322, 4, 1, tile_w); // TileWidth
    push_tag(&mut out, 323, 4, 1, tile_h); // TileLength
    if num_tiles == 1 {
        push_tag(&mut out, 324, 4, 1, tile_offsets[0]);
        push_tag(&mut out, 325, 4, 1, tile_counts[0]);
    } else {
        push_tag(&mut out, 324, 4, num_tiles as u32, offsets_off);
        push_tag(&mut out, 325, 4, num_tiles as u32, counts_off);
    }
    push_tag(&mut out, 339, 3, 1, 3); // SampleFormat = IEEEFP
    push_tag(&mut out, 33550, 12, 3, scale_off); // ModelPixelScaleTag
    push_tag(&mut out, 33922, 12, 6, tie_off); // ModelTiepointTag
    push_tag(&mut out, 34735, 3, 16, geokey_off); // GeoKeyDirectoryTag
    out.extend_from_slice(&0u32.to_le_bytes()); // Next IFD = 0

    for o in tile_offsets {
        out.extend_from_slice(&o.to_le_bytes());
    }
    for c in tile_counts {
        out.extend_from_slice(&c.to_le_bytes());
    }
    for v in [px_m, px_m, 0.0_f64] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for v in [0.0, 0.0, 0.0, origin_x, origin_y, 0.0_f64] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    let geokeys: [u16; 16] = [
        1, 1, 0, 3, // header
        1024, 0, 1, 1, // GTModelTypeGeoKey = Projected
        1025, 0, 1, 1, // GTRasterTypeGeoKey = PixelIsArea
        3072, 0, 1, epsg, // ProjectedCSTypeGeoKey
    ];
    for g in geokeys {
        out.extend_from_slice(&g.to_le_bytes());
    }
    out.extend_from_slice(&tile_payloads);
    std::fs::write(path, out).unwrap();
}

/// Write a tiny self-contained Zarr v3 EPSG:4326 store (`temp` float32, chunked 32x32).
fn write_synthetic_zarr_v3(
    dir: &Path,
    width: u32,
    height: u32,
    origin_lon: f64,
    origin_lat: f64,
    px_deg: f64,
) {
    let arr_dir = dir.join("temp");
    std::fs::create_dir_all(&arr_dir).unwrap();
    let root_meta = json!({
        "zarr_format": 3,
        "node_type": "group",
        "attributes": { "title": "patches_802_test" }
    });
    std::fs::write(dir.join("zarr.json"), serde_json::to_vec_pretty(&root_meta).unwrap()).unwrap();

    let chunk_w = 32u32;
    let chunk_h = 32u32;
    let transform = [px_deg, 0.0, origin_lon, 0.0, -px_deg, origin_lat];
    let arr_meta = json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [height, width],
        "data_type": "float32",
        "chunk_grid": {
            "name": "regular",
            "configuration": { "chunk_shape": [chunk_h, chunk_w] }
        },
        "chunk_key_encoding": { "name": "default" },
        "fill_value": "NaN",
        "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
        "attributes": {
            "_ARRAY_DIMENSIONS": ["y", "x"],
            "crs": "EPSG:4326",
            "transform": transform
        }
    });
    std::fs::write(arr_dir.join("zarr.json"), serde_json::to_vec_pretty(&arr_meta).unwrap()).unwrap();

    for (axis_name, len, start, step, unit) in [
        ("x", width, origin_lon + 0.5 * px_deg, px_deg, "degrees_east"),
        ("y", height, origin_lat - 0.5 * px_deg, -px_deg, "degrees_north"),
    ] {
        let ax_dir = dir.join(axis_name);
        std::fs::create_dir_all(ax_dir.join("c")).unwrap();
        let ax_meta = json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [len],
            "data_type": "float64",
            "chunk_grid": {
                "name": "regular",
                "configuration": { "chunk_shape": [len] }
            },
            "chunk_key_encoding": { "name": "default" },
            "fill_value": "NaN",
            "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
            "attributes": { "_ARRAY_DIMENSIONS": [axis_name], "units": unit }
        });
        std::fs::write(ax_dir.join("zarr.json"), serde_json::to_vec_pretty(&ax_meta).unwrap()).unwrap();
        let mut raw = Vec::with_capacity((len as usize) * 8);
        for i in 0..len {
            let coord = start + (i as f64) * step;
            raw.extend_from_slice(&coord.to_le_bytes());
        }
        std::fs::write(ax_dir.join("c").join("0"), raw).unwrap();
    }

    let ntx = width.div_ceil(chunk_w);
    let nty = height.div_ceil(chunk_h);
    for cy in 0..nty {
        for cx in 0..ntx {
            let cdir = arr_dir.join("c").join(cy.to_string());
            std::fs::create_dir_all(&cdir).unwrap();
            let mut raw = Vec::with_capacity((chunk_w * chunk_h * 4) as usize);
            for py in 0..chunk_h {
                let y = cy * chunk_h + py;
                for px in 0..chunk_w {
                    let x = cx * chunk_w + px;
                    let v = (x as f32) * 0.5 + (y as f32) * 0.25 + 1.0;
                    raw.extend_from_slice(&v.to_le_bytes());
                }
            }
            std::fs::write(cdir.join(cx.to_string()), raw).unwrap();
        }
    }
}

/// Strict POSIX.1-1988 UStar parser validating 512-byte blocks, checksums, and 1024-byte EOF trailer.
fn parse_ustar_archive(bytes: &[u8]) -> Vec<(String, Vec<u8>)> {
    assert!(
        bytes.len() >= 1024 && bytes.len().is_multiple_of(512),
        "archive length {} must be >=1024 and 512-byte aligned",
        bytes.len()
    );
    assert_eq!(
        &bytes[bytes.len() - 1024..],
        &[0u8; 1024],
        "tar archive missing mandatory 1024-byte zero EOF trailer"
    );

    let mut entries = Vec::new();
    let mut off = 0usize;
    while off + 512 <= bytes.len() {
        let hdr = &bytes[off..off + 512];
        if hdr.iter().all(|&b| b == 0) {
            assert!(
                bytes[off..].iter().all(|&b| b == 0) && bytes.len() - off >= 1024,
                "unexpected data after zero EOF block at offset {off}"
            );
            break;
        }
        assert_eq!(&hdr[257..263], b"ustar\0", "bad UStar magic");
        assert_eq!(&hdr[263..265], b"00", "bad UStar version");
        assert_eq!(hdr[156], b'0', "expected regular file typeflag");

        let stored_chk = std::str::from_utf8(&hdr[148..156])
            .unwrap()
            .trim_end_matches(['\0', ' ']);
        let stored_sum = u32::from_str_radix(stored_chk, 8).unwrap();
        let mut chk_buf = [0u8; 512];
        chk_buf.copy_from_slice(hdr);
        chk_buf[148..156].fill(b' ');
        let computed_sum: u32 = chk_buf.iter().map(|&b| u32::from(b)).sum();
        assert_eq!(stored_sum, computed_sum, "UStar header checksum mismatch");

        let name_end = hdr[..100].iter().position(|&b| b == 0).unwrap_or(100);
        let name = std::str::from_utf8(&hdr[..name_end]).unwrap().to_string();
        let size_str = std::str::from_utf8(&hdr[124..136])
            .unwrap()
            .trim_end_matches(['\0', ' ']);
        let size = usize::from_str_radix(size_str, 8).unwrap();
        off += 512;
        assert!(off + size <= bytes.len(), "truncated payload for {name}");
        let payload = bytes[off..off + size].to_vec();
        let pad = (512 - (size % 512)) % 512;
        assert!(bytes[off + size..off + size + pad].iter().all(|&b| b == 0));
        off += size + pad;
        entries.push((name, payload));
    }
    entries
}

fn parse_safetensors(bytes: &[u8]) -> (Value, &[u8]) {
    assert!(bytes.len() >= 8);
    let hdr_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
    assert_eq!(hdr_len % 8, 0, "SafeTensors header length not 8B-aligned");
    let hdr_str = std::str::from_utf8(&bytes[8..8 + hdr_len]).unwrap();
    let hdr: Value = serde_json::from_str(hdr_str.trim_end()).unwrap();
    (hdr, &bytes[8 + hdr_len..])
}

fn parse_npy_f32(bytes: &[u8]) -> (Vec<usize>, Vec<f32>) {
    assert_eq!(&bytes[0..6], b"\x93NUMPY");
    let hdr_len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
    let hdr = std::str::from_utf8(&bytes[10..10 + hdr_len]).unwrap();
    assert!(hdr.contains("<f4"), "expected <f4 dtype in npy header: {hdr}");
    let s_start = hdr.find('(').unwrap() + 1;
    let s_end = hdr[s_start..].find(')').unwrap() + s_start;
    let shape: Vec<usize> = hdr[s_start..s_end]
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<usize>().unwrap())
        .collect();
    let data = &bytes[10 + hdr_len..];
    let vals: Vec<f32> = data
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    (shape, vals)
}

#[tokio::test]
async fn stac_mixed_resolution_64_chips_webdataset_and_safetensors_roundtrip() {
    let engine = test_engine();
    let tmp = std::env::temp_dir().join(format!("cogzilla_802_stac_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    // Mixed-resolution Sentinel-2-like STAC item in UTM 32N (EPSG:32632, Norway 32V region ~60°N, 5°E):
    // B04/B03/B02 at 10 m (3000 x 3000 -> 30 km x 30 km) + B05 at 20 m (1500 x 1500)
    let utm32 = CrsModel::from_epsg(32632).unwrap();
    let (cx0, cy0) = utm32.from_lonlat_deg(5.0, 60.0);
    let origin_x = cx0 - 15_000.0;
    let origin_y = cy0 + 15_000.0;

    let b04 = tmp.join("B04_10m.tif");
    let b03 = tmp.join("B03_10m.tif");
    let b05 = tmp.join("B05_20m.tif");
    write_projected_tiled_f32_cog(&b04, 32632, 1, 2560, 2560, 256, 256, origin_x, origin_y, 10.0, |_, x, y| {
        100.0 + (x as f32) * 0.1 + (y as f32) * 0.05
    });
    write_projected_tiled_f32_cog(&b03, 32632, 1, 2560, 2560, 256, 256, origin_x, origin_y, 10.0, |_, x, y| {
        200.0 + (x as f32) * 0.05 + (y as f32) * 0.1
    });
    write_projected_tiled_f32_cog(&b05, 32632, 1, 1280, 1280, 128, 128, origin_x, origin_y, 20.0, |_, x, y| {
        500.0 + (x as f32) * 0.2 + (y as f32) * 0.2
    });

    let bbox_wgs = {
        let (w, s) = utm32.to_lonlat_deg(origin_x, origin_y - 25_600.0);
        let (e, n) = utm32.to_lonlat_deg(origin_x + 25_600.0, origin_y);
        [w, s, e, n]
    };
    let stac_path = tmp.join("s2_item.json");
    let stac_item = json!({
        "type": "Feature",
        "stac_version": "1.0.0",
        "id": "s2-mixed-res",
        "bbox": bbox_wgs,
        "geometry": {
            "type": "Polygon",
            "coordinates": [[
                [bbox_wgs[0], bbox_wgs[1]],
                [bbox_wgs[2], bbox_wgs[1]],
                [bbox_wgs[2], bbox_wgs[3]],
                [bbox_wgs[0], bbox_wgs[3]],
                [bbox_wgs[0], bbox_wgs[1]]
            ]]
        },
        "properties": { "datetime": "2026-01-01T00:00:00Z" },
        "assets": {
            "B04": { "href": b04.to_string_lossy(), "type": "image/tiff; application=geotiff", "roles": ["data"] },
            "B03": { "href": b03.to_string_lossy(), "type": "image/tiff; application=geotiff", "roles": ["data"] },
            "B05": { "href": b05.to_string_lossy(), "type": "image/tiff; application=geotiff", "roles": ["data"] }
        }
    });
    std::fs::write(&stac_path, serde_json::to_vec(&stac_item).unwrap()).unwrap();
    let stac_url = stac_path.to_string_lossy().to_string();

    // Build 64 chip centers (8x8 grid well inside the 25.6 km x 25.6 km tile)
    let mut centers = Vec::with_capacity(64);
    for gy in 0..8 {
        for gx in 0..8 {
            let x = origin_x + 2560.0 + (gx as f64) * 2560.0;
            let y = origin_y - 2560.0 - (gy as f64) * 2560.0;
            let (lon, lat) = utm32.to_lonlat_deg(x, y);
            centers.push([lon, lat]);
        }
    }

    // 1. Stream 64 256x256 .npy chips
    let npy_req = json!({
        "centers": centers,
        "patch_size": 256,
        "gsd_m": 10.0,
        "dst_crs": "auto_utm",
        "format": "npy",
        "nodata_max_pct": 20.0,
        "resampling": "bilinear"
    });
    let (st, ct, tar_res) = post_patches(
        &engine,
        &format!("/stac/patches?url={stac_url}&assets=B04&assets=B03&assets=B05"),
        Bytes::from(serde_json::to_vec(&npy_req).unwrap()),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(ct.as_deref(), Some("application/x-tar"));
    let tar_bytes = tar_res.unwrap();
    let entries = parse_ustar_archive(&tar_bytes);
    assert_eq!(entries.len(), 128, "expected 64 (.npy + .json) pairs");

    // Verify every chip index 0..64 is present and inspect sample 0 against /stac/bbox
    let mut by_name: HashMap<String, Vec<u8>> = entries.into_iter().collect();
    for idx in 0..64 {
        assert!(by_name.contains_key(&format!("{idx:06}.npy")));
        assert!(by_name.contains_key(&format!("{idx:06}.json")));
    }
    let meta0: Value = serde_json::from_slice(&by_name["000000.json"]).unwrap();
    assert_eq!(meta0["index"], 0);
    assert_eq!(meta0["epsg"], 32632);
    assert_eq!(meta0["band_names"], json!(["B04", "B03", "B05"]));
    assert_eq!(meta0["nodata_pct"].as_f64().unwrap(), 0.0);
    let b0 = meta0["bbox"].as_array().unwrap();
    let t0 = meta0["transform"].as_array().unwrap();
    assert!((t0[0].as_f64().unwrap() - 10.0).abs() < 1e-6);
    assert!((t0[4].as_f64().unwrap() + 10.0).abs() < 1e-6);

    let (npy_shape, npy_vals) = parse_npy_f32(&by_name.remove("000000.npy").unwrap());
    assert_eq!(npy_shape, vec![4, 256, 256]); // 3 bands + 1 mask band (return_mask=true)

    // Parity check against GET /stac/bbox/.../256x256.npy
    let bbox_str = format!(
        "{},{},{},{}",
        b0[0].as_f64().unwrap(),
        b0[1].as_f64().unwrap(),
        b0[2].as_f64().unwrap(),
        b0[3].as_f64().unwrap()
    );
    let (bst, _, bbox_npy) = get_bytes(
        &engine,
        &format!(
            "/stac/bbox/{bbox_str}/256x256.npy?url={stac_url}&assets=B04&assets=B03&assets=B05&coord_crs=EPSG:32632&dst_crs=EPSG:32632&resampling=bilinear"
        ),
    )
    .await;
    assert_eq!(bst, StatusCode::OK);
    let (bbox_shape, bbox_vals) = parse_npy_f32(&bbox_npy);
    assert_eq!(bbox_shape, npy_shape);
    let data_len = 3 * 256 * 256;
    for (i, (a, b)) in npy_vals[..data_len]
        .iter()
        .zip(bbox_vals[..data_len].iter())
        .enumerate()
    {
        assert!(
            (a - b).abs() < 1e-4,
            "chip 0 vs /stac/bbox mismatch at element {i}: {a} vs {b}"
        );
    }
    assert!(npy_vals[data_len..].iter().all(|&v| v == 255.0));
    assert!(bbox_vals[data_len..].iter().all(|&v| v.is_finite() && v > 0.0));

    // 2. Stream SafeTensors variant (subset of 8 chips, checking "data" [3,256,256] F32 + "valid_mask" [256,256] U8)
    let st_req = json!({
        "centers": &centers[..8],
        "patch_size": 256,
        "gsd_m": 10.0,
        "dst_crs": "auto_utm",
        "format": "safetensors"
    });
    let (st2, ct2, tar_st_res) = post_patches(
        &engine,
        &format!("/stac/patches?url={stac_url}&assets=B04&assets=B03&assets=B05"),
        Bytes::from(serde_json::to_vec(&st_req).unwrap()),
    )
    .await;
    assert_eq!(st2, StatusCode::OK);
    assert_eq!(ct2.as_deref(), Some("application/x-tar"));
    let st_tar = tar_st_res.unwrap();
    let st_entries = parse_ustar_archive(&st_tar);
    assert_eq!(st_entries.len(), 16);
    let st_map: HashMap<String, Vec<u8>> = st_entries.into_iter().collect();
    let (hdr, raw_tensors) = parse_safetensors(&st_map["000000.safetensors"]);
    assert_eq!(hdr["data"]["dtype"], "F32");
    assert_eq!(hdr["data"]["shape"], json!([3, 256, 256]));
    assert_eq!(hdr["data"]["data_offsets"], json!([0, 3 * 256 * 256 * 4]));
    assert_eq!(hdr["valid_mask"]["dtype"], "U8");
    assert_eq!(hdr["valid_mask"]["shape"], json!([256, 256]));
    assert_eq!(
        hdr["valid_mask"]["data_offsets"],
        json!([3 * 256 * 256 * 4, 3 * 256 * 256 * 4 + 256 * 256])
    );
    assert_eq!(raw_tensors.len(), 3 * 256 * 256 * 4 + 256 * 256);

    // Optional live Python tarfile validation when python3 is present on PATH
    let tar_file = tmp.join("verify.tar");
    std::fs::write(&tar_file, &st_tar).unwrap();
    if let Ok(out) = std::process::Command::new("python3")
        .arg("-c")
        .arg("import sys, tarfile; t=tarfile.open(sys.argv[1],'r:'); m=t.getnames(); assert len(m)==16 and m[0].endswith(('.safetensors','.json'))")
        .arg(&tar_file)
        .output()
    {
        assert!(
            out.status.success(),
            "python3 tarfile check failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

#[tokio::test]
async fn morton_reordering_preserves_orig_idx_and_reuses_blocks() {
    let engine = test_engine();
    let tmp = std::env::temp_dir().join(format!("cogzilla_802_morton_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let utm32 = CrsModel::from_epsg(32632).unwrap();
    let (cx0, cy0) = utm32.from_lonlat_deg(6.0, 50.0);
    let cog_path = tmp.join("morton_cog.tif");
    write_projected_tiled_f32_cog(
        &cog_path,
        32632,
        1,
        1024,
        1024,
        256,
        256,
        cx0 - 5120.0,
        cy0 + 5120.0,
        10.0,
        |_, x, y| (x + y) as f32,
    );
    let cog_url = cog_path.to_string_lossy().to_string();

    // Scrambled centers across distant tiles (bottom-right, top-left, bottom-right+1px, top-left+1px)
    let pts_utm = [
        (cx0 + 3000.0, cy0 - 3000.0), // tile (3, 3) -> high Morton key
        (cx0 - 3500.0, cy0 + 3500.0), // tile (0, 0) -> low Morton key
        (cx0 + 3020.0, cy0 - 3020.0), // tile (3, 3) -> high Morton key (shares tile with idx 0!)
        (cx0 - 3480.0, cy0 + 3480.0), // tile (0, 0) -> low Morton key (shares tile with idx 1!)
    ];
    let centers: Vec<[f64; 2]> = pts_utm
        .iter()
        .map(|&(x, y)| {
            let (lon, lat) = utm32.to_lonlat_deg(x, y);
            [lon, lat]
        })
        .collect();

    let body = json!({
        "centers": centers,
        "patch_size": 32,
        "gsd_m": 10.0,
        "dst_crs": "auto_utm",
        "format": "safetensors"
    });
    let (st, _, res) = post_patches(
        &engine,
        &format!("/cog/patches?url={cog_url}"),
        Bytes::from(serde_json::to_vec(&body).unwrap()),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let entries = parse_ustar_archive(&res.unwrap());
    assert_eq!(entries.len(), 8);

    // Check emitted stream order: Morton-ordered (tiles (0,0) indices 1,3 before tiles (3,3) indices 0,2)
    // while tar filenames preserve deterministic `{orig_idx:06d}`!
    let json_metas: Vec<(String, Value)> = entries
        .into_iter()
        .filter(|(n, _)| n.ends_with(".json"))
        .map(|(n, p)| (n, serde_json::from_slice(&p).unwrap()))
        .collect();
    let emitted_indices: Vec<usize> = json_metas
        .iter()
        .map(|(_, v)| v["index"].as_u64().unwrap() as usize)
        .collect();
    assert_eq!(emitted_indices, vec![1, 3, 0, 2]);
    for (rank, (name, meta)) in json_metas.iter().enumerate() {
        assert_eq!(meta["morton_rank"].as_u64().unwrap() as usize, rank);
        let orig = meta["index"].as_u64().unwrap() as usize;
        assert_eq!(name, &format!("{orig:06}.json"));
    }

    // Verify block cache reuse: 4 chips across 2 distinct 256x256 f32 tiles populate exactly 2 tiles (524,288 bytes)
    let ready_bytes = engine.store.cache.exact_ready_bytes();
    assert_eq!(
        ready_bytes,
        2 * 256 * 256 * 4,
        "expected exactly 2 cached tiles for 4 Morton-clustered chips, got {ready_bytes}"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn auto_utm_planner_covers_norway_svalbard_polar_and_bboxes() {
    let spec = PatchBatchSpec {
        inputs: PatchInputs::Centers(vec![
            [5.0, 60.0],  // Norway 32V -> 32632
            [15.0, 78.0], // Svalbard 33X -> 32633
            [0.0, 85.0],  // UPS North -> 32661
            [0.0, -85.0], // UPS South -> 32761
        ]),
        patch_w: 256,
        patch_h: 256,
        gsd_m: Some(10.0),
        dst_crs: PatchDstCrs::AutoUtm,
        coord_crs: None,
        format: PatchFormat::Npy,
        nodata_max_pct: 100.0,
        on_error: PatchOnError::Fail,
        order: PatchOrder::Input,
        raster: Default::default(),
    };
    let chips = plan_chips(&spec, None, &MortonGridHint::Geographic).unwrap();
    let epsgs: Vec<u16> = chips.iter().map(|c| c.dst_epsg).collect();
    assert_eq!(epsgs, vec![32632, 32633, 32661, 32761]);
    for c in &chips {
        assert!(((c.bbox[2] - c.bbox[0]) - 2560.0).abs() < 1e-6);
        assert!(((c.bbox[3] - c.bbox[1]) - 2560.0).abs() < 1e-6);
    }

    // Bboxes + auto_utm
    let bbox_spec = PatchBatchSpec {
        inputs: PatchInputs::Bboxes(vec![[4.95, 59.95, 5.05, 60.05]]),
        patch_w: 128,
        patch_h: 128,
        gsd_m: None,
        dst_crs: PatchDstCrs::AutoUtm,
        coord_crs: None,
        format: PatchFormat::Safetensors,
        nodata_max_pct: 100.0,
        on_error: PatchOnError::Fail,
        order: PatchOrder::Morton,
        raster: Default::default(),
    };
    let bchips = plan_chips(&bbox_spec, None, &MortonGridHint::Geographic).unwrap();
    assert_eq!(bchips[0].dst_epsg, 32632);
    assert!(bchips[0].bbox[2] > bchips[0].bbox[0]);
}

#[tokio::test]
async fn all_route_families_over_8_band_cog_and_405() {
    let engine = test_engine();
    let tmp = std::env::temp_dir().join(format!("cogzilla_802_all_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    // 10-band COG in UTM 32N (>8-band MultiBandF32 GPU chunking / CPU parity)
    let utm32 = CrsModel::from_epsg(32632).unwrap();
    let (cx0, cy0) = utm32.from_lonlat_deg(9.0, 48.0);
    let cog10 = tmp.join("ten_band.tif");
    write_projected_tiled_f32_cog(
        &cog10,
        32632,
        10,
        256,
        256,
        128,
        128,
        cx0 - 1280.0,
        cy0 + 1280.0,
        10.0,
        |b, x, y| (b as f32) * 100.0 + (x + y) as f32 * 0.1,
    );
    let cog10_url = cog10.to_string_lossy().to_string();

    let (lon, lat) = utm32.to_lonlat_deg(cx0, cy0);
    let req_10b = json!({
        "centers": [[lon, lat]],
        "patch_size": 32,
        "gsd_m": 10.0,
        "dst_crs": "auto_utm",
        "format": "safetensors"
    });
    let (st, _, tar10) = post_patches(
        &engine,
        &format!("/cog/patches?url={cog10_url}"),
        Bytes::from(serde_json::to_vec(&req_10b).unwrap()),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let entries10 = parse_ustar_archive(&tar10.unwrap());
    let map10: HashMap<String, Vec<u8>> = entries10.into_iter().collect();
    let (hdr10, _) = parse_safetensors(&map10["000000.safetensors"]);
    assert_eq!(hdr10["data"]["shape"], json!([10, 32, 32]));

    // MosaicJSON + /mosaic/patches + /mosaic/{name}/patches (SceneCatalog)
    let wgs_cog = tmp.join("wgs_scene.tif");
    let (bx0, by0) = utm32.to_lonlat_deg(cx0 - 1280.0, cy0 - 1280.0);
    let (bx1, by1) = utm32.to_lonlat_deg(cx0 + 1280.0, cy0 + 1280.0);
    let _ = &wgs_cog;
    let mosaic_doc = json!({
        "mosaicjson": "0.0.3",
        "minzoom": 8,
        "maxzoom": 14,
        "bounds": [bx0, by0, bx1, by1],
        "tiles": {
            // Cover zoom-8 world or use catalog for registered scene
            cogzilla_server::catalog::tile_to_quadkey(
                8,
                ((lon + 180.0) / 360.0 * 256.0).floor() as u32,
                ((1.0 - (lat.to_radians().tan() + 1.0 / lat.to_radians().cos()).ln() / std::f64::consts::PI) / 2.0 * 256.0).floor() as u32
            ): [cog10_url.clone()]
        }
    });
    let mj_path = tmp.join("mj.json");
    std::fs::write(&mj_path, serde_json::to_vec(&mosaic_doc).unwrap()).unwrap();
    let mj_url = mj_path.to_string_lossy().to_string();

    let mj_req = json!({
        "centers": [[lon, lat]],
        "patch_size": 16,
        "gsd_m": 10.0,
        "dst_crs": "auto_utm",
        "format": "npy",
        "bidx": [1, 2, 3]
    });
    for uri in [
        format!("/mosaicjson/patches?url={mj_url}"),
        format!("/mosaic/patches?url={cog10_url}"),
    ] {
        let (mst, mct, mtar) = post_patches(
            &engine,
            &uri,
            Bytes::from(serde_json::to_vec(&mj_req).unwrap()),
        )
        .await;
        assert_eq!(mst, StatusCode::OK, "failed on {uri}");
        assert_eq!(mct.as_deref(), Some("application/x-tar"));
        let me = parse_ustar_archive(&mtar.unwrap());
        assert_eq!(me.len(), 2);
    }

    // Registered SceneCatalog via /mosaic/{name}/patches
    let cat_json = json!([
        { "url": cog10_url.clone(), "bbox": [bx0, by0, bx1, by1] }
    ])
    .to_string();
    let cat: Arc<dyn SceneCatalog> = load_catalog_json_str(&cat_json).unwrap();
    engine.register_catalog("testcat", cat);
    let (cst, _, ctar) = post_patches(
        &engine,
        "/mosaic/testcat/patches",
        Bytes::from(serde_json::to_vec(&mj_req).unwrap()),
    )
    .await;
    assert_eq!(cst, StatusCode::OK);
    assert_eq!(parse_ustar_archive(&ctar.unwrap()).len(), 2);

    // Zarr v3 /zarr/patches
    let zarr_dir = tmp.join("z3");
    write_synthetic_zarr_v3(&zarr_dir, 64, 64, -122.5, 38.0, 0.005);
    let z_url = zarr_dir.to_string_lossy().to_string();
    let z_req = json!({
        "centers": [[-122.4, 37.9]],
        "patch_size": 16,
        "gsd_m": 500.0,
        "dst_crs": "auto_utm",
        "format": "safetensors"
    });
    let (zst, zct, ztar) = post_patches(
        &engine,
        &format!("/zarr/patches?url={z_url}&variable=temp"),
        Bytes::from(serde_json::to_vec(&z_req).unwrap()),
    )
    .await;
    assert_eq!(zst, StatusCode::OK);
    assert_eq!(zct.as_deref(), Some("application/x-tar"));
    let ze = parse_ustar_archive(&ztar.unwrap());
    assert_eq!(ze.len(), 2);
    let zmap: HashMap<String, Vec<u8>> = ze.into_iter().collect();
    let (zhdr, _) = parse_safetensors(&zmap["000000.safetensors"]);
    assert_eq!(zhdr["data"]["shape"], json!([1, 16, 16]));

    // 405 Method Not Allowed on GET for every /patches endpoint
    for path in [
        format!("/cog/patches?url={cog10_url}"),
        format!("/stac/patches?url={cog10_url}"),
        format!("/mosaicjson/patches?url={mj_url}"),
        format!("/mosaic/patches?url={cog10_url}"),
        "/mosaic/testcat/patches".to_string(),
        format!("/zarr/patches?url={z_url}"),
    ] {
        let (gst, allow, _) = get_bytes(&engine, &path).await;
        assert_eq!(gst, StatusCode::METHOD_NOT_ALLOWED, "{path} GET should be 405");
        assert_eq!(allow.as_deref(), Some("POST"));
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

#[tokio::test]
async fn nodata_max_pct_on_error_caps_and_aimd_isolation() {
    let engine = test_engine();
    let tmp = std::env::temp_dir().join(format!("cogzilla_802_err_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let utm32 = CrsModel::from_epsg(32632).unwrap();
    let (cx0, cy0) = utm32.from_lonlat_deg(9.0, 48.0);
    let cog_path = tmp.join("edge_cog.tif");
    write_projected_tiled_f32_cog(
        &cog_path,
        32632,
        1,
        128,
        128,
        128,
        128,
        cx0 - 640.0,
        cy0 + 640.0,
        10.0,
        |_, x, y| (x + y + 1) as f32,
    );
    let cog_url = cog_path.to_string_lossy().to_string();

    // 1. Pre-flight 400 checks: empty body, oversized patch_size, exceeding COGZILLA_MAX_BATCH_PATCHES
    let (st_empty, _, _) = post_patches(&engine, &format!("/cog/patches?url={cog_url}"), Bytes::new()).await;
    assert_eq!(st_empty, StatusCode::BAD_REQUEST);

    let big_ps = json!({ "centers": [[9.0, 48.0]], "patch_size": 99999, "gsd_m": 10.0 });
    let (st_ps, _, _) = post_patches(
        &engine,
        &format!("/cog/patches?url={cog_url}"),
        Bytes::from(serde_json::to_vec(&big_ps).unwrap()),
    )
    .await;
    assert_eq!(st_ps, StatusCode::BAD_REQUEST);

    let max_patches = Config::global().max_batch_patches;
    if max_patches > 0 {
        let too_many: Vec<[f64; 2]> = vec![[9.0, 48.0]; max_patches + 1];
        let body = json!({ "centers": too_many, "patch_size": 16, "gsd_m": 10.0 });
        let (st_cap, _, _) = post_patches(
            &engine,
            &format!("/cog/patches?url={cog_url}"),
            Bytes::from(serde_json::to_vec(&body).unwrap()),
        )
        .await;
        assert_eq!(st_cap, StatusCode::BAD_REQUEST);
    }

    // 2. nodata_max_pct filtering: chip 0 at center (0% nodata), chip 1 straddling right edge (~50% nodata)
    let (lon_in, lat_in) = utm32.to_lonlat_deg(cx0, cy0);
    let (lon_edge, lat_edge) = utm32.to_lonlat_deg(cx0 + 640.0, cy0);
    let nd_req = json!({
        "centers": [[lon_in, lat_in], [lon_edge, lat_edge]],
        "patch_size": 32,
        "gsd_m": 10.0,
        "dst_crs": "auto_utm",
        "nodata_max_pct": 10.0
    });
    let (st_nd, _, tar_nd) = post_patches(
        &engine,
        &format!("/cog/patches?url={cog_url}"),
        Bytes::from(serde_json::to_vec(&nd_req).unwrap()),
    )
    .await;
    assert_eq!(st_nd, StatusCode::OK);
    let nd_entries = parse_ustar_archive(&tar_nd.unwrap());
    assert_eq!(nd_entries.len(), 2, "edge chip should be omitted cleanly");
    assert_eq!(nd_entries[0].0, "000000.npy");

    // 3. on_error="skip" vs on_error="fail" on an out-of-bounds chip
    let (lon_oob, lat_oob) = utm32.to_lonlat_deg(cx0 + 50_000.0, cy0);
    let skip_req = json!({
        "centers": [[lon_in, lat_in], [lon_oob, lat_oob]],
        "patch_size": 16,
        "gsd_m": 10.0,
        "dst_crs": "auto_utm",
        "on_error": "skip"
    });
    let (st_skip, _, tar_skip) = post_patches(
        &engine,
        &format!("/cog/patches?url={cog_url}"),
        Bytes::from(serde_json::to_vec(&skip_req).unwrap()),
    )
    .await;
    assert_eq!(st_skip, StatusCode::OK);
    let skip_entries = parse_ustar_archive(&tar_skip.unwrap());
    assert_eq!(skip_entries.len(), 2);

    let fail_req = json!({
        "centers": [[lon_in, lat_in], [lon_oob, lat_oob]],
        "patch_size": 16,
        "gsd_m": 10.0,
        "dst_crs": "auto_utm",
        "on_error": "fail"
    });
    let (st_fail, _, res_fail) = post_patches(
        &engine,
        &format!("/cog/patches?url={cog_url}"),
        Bytes::from(serde_json::to_vec(&fail_req).unwrap()),
    )
    .await;
    assert_eq!(st_fail, StatusCode::OK); // headers already flushed
    assert!(
        res_fail.is_err(),
        "on_error='fail' must abort stream with io::Error rather than writing EOF trailer"
    );

    // 4. AIMD RTT isolation: slow streaming /patches must NOT decrease AimdLimiter concurrency limit
    let mut eng_aimd = TileEngine::new(16 * 1024 * 1024);
    eng_aimd.aimd = AimdLimiter::new(true, 64, 8, 128, 30);
    let eng_aimd = Arc::new(eng_aimd);
    assert_eq!(eng_aimd.aimd.current_limit(), 64);

    let body = Bytes::from(serde_json::to_vec(&json!({
        "centers": [[lon_in, lat_in]],
        "patch_size": 32,
        "gsd_m": 10.0,
        "dst_crs": "auto_utm"
    })).unwrap());
    let req = Request::builder()
        .method("POST")
        .uri(format!("/cog/patches?url={cog_url}"))
        .header("content-type", "application/json")
        .body(Full::new(body))
        .unwrap();
    let resp = handle_request(Arc::clone(&eng_aimd), req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    // Hold the streaming response open longer than target_ms=30ms before draining to completion
    tokio::time::sleep(std::time::Duration::from_millis(80)).await;
    let drained = resp.into_body().collect().await.unwrap().to_bytes();
    assert!(!parse_ustar_archive(&drained).is_empty());
    assert_eq!(
        eng_aimd.aimd.current_limit(),
        64,
        "streaming /patches must NOT trigger AimdLimiter RTT decrease"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}
