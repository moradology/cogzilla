//! End-to-end HTTP specification tests for #786:
//! compressed (DEFLATE/ZSTD + Predictor 2/3) & tiled COG writer, native dtypes across routes,
//! HTTP gzip/brotli skip for already-compressed TIFFs, and query validation.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use bytes::Bytes;
use cogzilla_raster::SampleType;
use cogzilla_server::TileEngine;
use cogzilla_server::http::handle_request;
use cogzilla_tiff::{Compression, Predictor, parse_cog};
use http_body_util::{BodyExt, Full};
use hyper::{Request, StatusCode};
use serde_json::json;

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "cogzilla_test_786_{}_{}_{}",
        tag,
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn test_engine() -> Arc<TileEngine> {
    Arc::new(TileEngine::new(64 * 1024 * 1024))
}

async fn get_bytes_with_headers(
    engine: &Arc<TileEngine>,
    method: &str,
    uri: &str,
    accept_encoding: Option<&str>,
    body: Option<&str>,
) -> (StatusCode, hyper::HeaderMap, Bytes) {
    let mut b = Request::builder().method(method).uri(uri);
    if let Some(ae) = accept_encoding {
        b = b.header("accept-encoding", ae);
    }
    let payload = body.map(|s| Bytes::from(s.to_owned())).unwrap_or_default();
    let req = b.body(Full::new(payload)).unwrap();
    let resp = handle_request(Arc::clone(engine), req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, headers, bytes)
}

/// Write a tiny valid uncompressed Classic stripped GeoTIFF in EPSG:4326 covering `bbox`.
fn write_classic_stripped_geotiff(
    path: &Path,
    width: u32,
    height: u32,
    bbox: [f64; 4],
    bits_per_sample: u16,
    sample_format: u16,
    pixels: &[u8],
) {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"II");
    buf.extend_from_slice(&42u16.to_le_bytes());
    buf.extend_from_slice(&8u32.to_le_bytes());

    let n_entries = 14u16;
    let ifd_end = 8u32 + 2 + u32::from(n_entries) * 12 + 4;
    let scale_off = ifd_end;
    let tie_off = scale_off + 24;
    let geokey_off = tie_off + 48;
    let data_off = geokey_off + 32;

    buf.extend_from_slice(&n_entries.to_le_bytes());
    let push = |b: &mut Vec<u8>, tag: u16, ty: u16, count: u32, val: u32| {
        b.extend_from_slice(&tag.to_le_bytes());
        b.extend_from_slice(&ty.to_le_bytes());
        b.extend_from_slice(&count.to_le_bytes());
        b.extend_from_slice(&val.to_le_bytes());
    };
    push(&mut buf, 256, 4, 1, width);
    push(&mut buf, 257, 4, 1, height);
    push(&mut buf, 258, 3, 1, u32::from(bits_per_sample));
    push(&mut buf, 259, 3, 1, 1); // Compression = None
    push(&mut buf, 262, 3, 1, 1); // MinIsBlack
    push(&mut buf, 273, 4, 1, data_off);
    push(&mut buf, 277, 3, 1, 1);
    push(&mut buf, 278, 4, 1, height);
    push(&mut buf, 279, 4, 1, pixels.len() as u32);
    push(&mut buf, 284, 3, 1, 1); // Chunky
    push(&mut buf, 339, 3, 1, u32::from(sample_format));
    push(&mut buf, 33550, 12, 3, scale_off);
    push(&mut buf, 33922, 12, 6, tie_off);
    push(&mut buf, 34735, 3, 16, geokey_off);
    buf.extend_from_slice(&0u32.to_le_bytes());

    let sx = (bbox[2] - bbox[0]) / f64::from(width);
    let sy = (bbox[3] - bbox[1]) / f64::from(height);
    for v in [sx, sy, 0.0f64] {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    for v in [0.0f64, 0.0, 0.0, bbox[0], bbox[3], 0.0] {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    // GeoKeyDirectory: 1,1,0,3 + [1024=2, 1025=1, 2048=4326]
    let geokeys: [u16; 16] = [1, 1, 0, 3, 1024, 0, 1, 2, 1025, 0, 1, 1, 2048, 0, 1, 4326];
    for g in geokeys {
        buf.extend_from_slice(&g.to_le_bytes());
    }
    buf.extend_from_slice(pixels);
    std::fs::write(path, buf).unwrap();
}

/// Write a tiny Zarr v2 geographic store (`lat` / `lon` 1D coords + 2D `val` array).
fn write_zarr_v2_geo_store(dir: &Path, dtype_str: &str, width: usize, height: usize, bbox: [f64; 4], raw: &[u8]) {
    std::fs::create_dir_all(dir.join("val")).unwrap();
    std::fs::create_dir_all(dir.join("lat")).unwrap();
    std::fs::create_dir_all(dir.join("lon")).unwrap();

    std::fs::write(dir.join(".zgroup"), r#"{"zarr_format":2}"#).unwrap();
    std::fs::write(dir.join(".zattrs"), "{}").unwrap();

    let sx = (bbox[2] - bbox[0]) / width as f64;
    let sy = (bbox[3] - bbox[1]) / height as f64;
    let mut lats = Vec::with_capacity(height * 8);
    for r in 0..height {
        let y = bbox[3] - (r as f64 + 0.5) * sy;
        lats.extend_from_slice(&y.to_le_bytes());
    }
    let mut lons = Vec::with_capacity(width * 8);
    for c in 0..width {
        let x = bbox[0] + (c as f64 + 0.5) * sx;
        lons.extend_from_slice(&x.to_le_bytes());
    }

    std::fs::write(
        dir.join("lat/.zarray"),
        json!({
            "zarr_format": 2,
            "shape": [height],
            "chunks": [height],
            "dtype": "<f8",
            "compressor": null,
            "fill_value": null,
            "order": "C",
            "filters": null
        })
        .to_string(),
    )
    .unwrap();
    std::fs::write(dir.join("lat/.zattrs"), r#"{"_ARRAY_DIMENSIONS":["lat"]}"#).unwrap();
    std::fs::write(dir.join("lat/0"), &lats).unwrap();

    std::fs::write(
        dir.join("lon/.zarray"),
        json!({
            "zarr_format": 2,
            "shape": [width],
            "chunks": [width],
            "dtype": "<f8",
            "compressor": null,
            "fill_value": null,
            "order": "C",
            "filters": null
        })
        .to_string(),
    )
    .unwrap();
    std::fs::write(dir.join("lon/.zattrs"), r#"{"_ARRAY_DIMENSIONS":["lon"]}"#).unwrap();
    std::fs::write(dir.join("lon/0"), &lons).unwrap();

    std::fs::write(
        dir.join("val/.zarray"),
        json!({
            "zarr_format": 2,
            "shape": [height, width],
            "chunks": [height, width],
            "dtype": dtype_str,
            "compressor": null,
            "fill_value": null,
            "order": "C",
            "filters": null
        })
        .to_string(),
    )
    .unwrap();
    std::fs::write(
        dir.join("val/.zattrs"),
        r#"{"_ARRAY_DIMENSIONS":["lat","lon"]}"#,
    )
    .unwrap();
    std::fs::write(dir.join("val/0.0"), raw).unwrap();
}

/// Assert strictly ascending IFD tag order for Classic (`42`) or BigTIFF (`43`) bytes.
fn assert_ifd_tags_strictly_ascending(bytes: &[u8]) {
    assert!(bytes.len() >= 16);
    assert_eq!(&bytes[0..2], b"II");
    let ver = u16::from_le_bytes([bytes[2], bytes[3]]);
    let mut ifd_off = if ver == 43 {
        u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize
    } else {
        assert_eq!(ver, 42);
        u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize
    };
    let mut guard = 0;
    while ifd_off != 0 && guard < 32 {
        guard += 1;
        let (cnt, start, stride) = if ver == 43 {
            let c = u64::from_le_bytes(bytes[ifd_off..ifd_off + 8].try_into().unwrap()) as usize;
            (c, ifd_off + 8, 20usize)
        } else {
            let c = u16::from_le_bytes([bytes[ifd_off], bytes[ifd_off + 1]]) as usize;
            (c, ifd_off + 2, 12usize)
        };
        let mut prev_tag: Option<u16> = None;
        for i in 0..cnt {
            let at = start + i * stride;
            let tag = u16::from_le_bytes([bytes[at], bytes[at + 1]]);
            if let Some(p) = prev_tag {
                assert!(tag > p, "IFD tags not strictly ascending: {p} -> {tag}");
            }
            prev_tag = Some(tag);
        }
        let next_pos = start + cnt * stride;
        ifd_off = if ver == 43 {
            u64::from_le_bytes(bytes[next_pos..next_pos + 8].try_into().unwrap()) as usize
        } else {
            u32::from_le_bytes(bytes[next_pos..next_pos + 4].try_into().unwrap()) as usize
        };
    }
}

/// Decode tile `(0, 0)` of band 0 of a GeoTIFF response back via `cogzilla-codec`.
fn decode_first_block_values(bytes: &[u8]) -> (cogzilla_tiff::CogIndex, Vec<f64>) {
    let idx = parse_cog(bytes).expect("parse emitted GeoTIFF");
    let ifd = idx.full_res();
    let (off, cnt) = ifd.tile_byte_range(0, 0, 0).expect("first block byte range");
    let start = off as usize;
    let slice = &bytes[start..start + cnt as usize];
    let tile_h = ifd.block_height(0);
    let decoded = cogzilla_codec::decode_tile_rows_exact_unmasked(
        slice,
        ifd,
        idx.byte_order,
        None,
        tile_h,
    )
    .expect("decode block via cogzilla-codec");
    let n = (ifd.tile_width as usize) * (tile_h as usize);
    let vals: Vec<f64> = (0..n).map(|i| decoded.bands[0].data.get_f64(i)).collect();
    (idx, vals)
}

#[tokio::test]
async fn cog_stac_mosaicjson_preserve_default_and_support_compressed_tiled_overviews() {
    let tmp = temp_dir("cog_stac_mosaic");
    let bbox = [-122.5, 37.5, -122.0, 38.0];
    let w = 256u32;
    let h = 256u32;

    // Int16 smooth ramp dataset -> great Predictor 2 + DEFLATE/ZSTD ratio.
    let mut i16_bytes = Vec::with_capacity((w * h * 2) as usize);
    for y in 0..h {
        for x in 0..w {
            let v = ((x + y * 2) as i16) - 100;
            i16_bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    let cog_i16 = tmp.join("ramp_i16.tif");
    write_classic_stripped_geotiff(&cog_i16, w, h, bbox, 16, 2, &i16_bytes);

    // Second Int16 COG with +10 offset for mosaic dispersion test.
    let mut i16_b_bytes = Vec::with_capacity((w * h * 2) as usize);
    for y in 0..h {
        for x in 0..w {
            let v = ((x + y * 2) as i16) - 90;
            i16_b_bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    let cog_i16_b = tmp.join("ramp_i16_b.tif");
    write_classic_stripped_geotiff(&cog_i16_b, w, h, bbox, 16, 2, &i16_b_bytes);

    let stac_path = tmp.join("item.json");
    let item_json = json!({
        "type": "Feature",
        "stac_version": "1.0.0",
        "id": "test-item",
        "bbox": bbox,
        "geometry": {
            "type": "Polygon",
            "coordinates": [[
                [bbox[0], bbox[1]], [bbox[2], bbox[1]],
                [bbox[2], bbox[3]], [bbox[0], bbox[3]],
                [bbox[0], bbox[1]]
            ]]
        },
        "properties": { "datetime": "2024-01-01T00:00:00Z" },
        "assets": {
            "band1": {
                "href": cog_i16.display().to_string(),
                "type": "image/tiff; application=geotiff"
            }
        }
    });
    std::fs::write(&stac_path, item_json.to_string()).unwrap();

    let quadkey: String = (0..10)
        .rev()
        .map(|i| {
            let mask = 1u32 << i;
            let mut d = 0u8;
            if (163 & mask) != 0 {
                d += 1;
            }
            if (395 & mask) != 0 {
                d += 2;
            }
            char::from(b'0' + d)
        })
        .collect();
    let mj_path = tmp.join("mosaic.json");
    let mj_json = json!({
        "mosaicjson": "0.0.3",
        "minzoom": 8,
        "maxzoom": 12,
        "bounds": bbox,
        "tiles": {
            quadkey: [cog_i16.display().to_string(), cog_i16_b.display().to_string()]
        },
        "quadkey_zoom": 10
    });
    std::fs::write(&mj_path, mj_json.to_string()).unwrap();

    let engine = test_engine();
    let u_i16 = cog_i16.display().to_string();
    let u_stac = stac_path.display().to_string();
    let u_mj = mj_path.display().to_string();

    // 1. Default unparameterized /cog/preview.tif emits Classic uncompressed single-strip Int16.
    let (st, hdrs, raw_default) = get_bytes_with_headers(
        &engine,
        "GET",
        &format!("/cog/preview/128x128.tif?url={u_i16}"),
        None,
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(hdrs["content-type"].to_str().unwrap().contains("image/tiff"));
    assert_eq!(&raw_default[..4], b"II*\0");
    assert_ifd_tags_strictly_ascending(&raw_default);
    let idx_def = parse_cog(&raw_default).unwrap();
    assert_eq!(idx_def.full_res().compression, Compression::None);
    assert!(idx_def.full_res().is_stripped);
    assert_eq!(idx_def.full_res().sample_type, SampleType::Int16);

    // 2. DEFLATE + smart Predictor 2 + tiled + overviews on /cog/preview, plus HTTP gzip skip.
    let (st, hdrs, comp_cog) = get_bytes_with_headers(
        &engine,
        "GET",
        &format!(
            "/cog/preview/256x256.tif?url={u_i16}&tiff_compression=deflate&tiff_tiled=true&tiff_tile_size=128&tiff_overviews=true"
        ),
        Some("gzip, br"),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(
        !hdrs.contains_key("content-encoding"),
        "already-compressed TIFF must skip HTTP gzip/br middleware"
    );
    assert_ifd_tags_strictly_ascending(&comp_cog);
    let (idx_comp, vals_comp) = decode_first_block_values(&comp_cog);
    assert_eq!(idx_comp.full_res().compression, Compression::Deflate);
    assert_eq!(idx_comp.full_res().predictor, Predictor::HorizontalInt);
    assert!(!idx_comp.full_res().is_stripped);
    assert_eq!(idx_comp.full_res().tile_width, 128);
    assert_eq!(idx_comp.full_res().sample_type, SampleType::Int16);
    assert!(idx_comp.ifds.len() >= 2, "expected overviews when 256x256 > 128");
    // Top-left pixel (0, 0) was -100 before return_mask=true, first sample = -100.
    assert_eq!(vals_comp[0], -100.0);

    // 3. ZSTD + explicit Predictor 1 + styled RGBA on /stac/tiles.
    let (st, hdrs, stac_rgba_zstd) = get_bytes_with_headers(
        &engine,
        "GET",
        &format!(
            "/stac/tiles/WebMercatorQuad/10/163/395.tif?url={u_stac}&assets=band1&rescale=-100,400&tiff_compression=zstd&tiff_predictor=1&tiff_tiled=true&tiff_tile_size=64"
        ),
        Some("br"),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(!hdrs.contains_key("content-encoding"));
    assert_ifd_tags_strictly_ascending(&stac_rgba_zstd);
    let idx_stac = parse_cog(&stac_rgba_zstd).unwrap();
    assert_eq!(idx_stac.full_res().compression, Compression::Zstd);
    assert_eq!(idx_stac.full_res().predictor, Predictor::None);
    assert!(!idx_stac.full_res().is_stripped);
    assert_eq!(idx_stac.full_res().tile_width, 64);
    assert_eq!(idx_stac.full_res().sample_type, SampleType::Uint8);

    // 4. Unstyled /stac/tiles preserves Int16 + ZSTD + Predictor 2.
    let (st, _, stac_i16_zstd) = get_bytes_with_headers(
        &engine,
        "GET",
        &format!(
            "/stac/tiles/WebMercatorQuad/10/163/395.tif?url={u_stac}&assets=band1&tiff_compression=zstd"
        ),
        None,
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let idx_stac_i16 = parse_cog(&stac_i16_zstd).unwrap();
    assert_eq!(idx_stac_i16.full_res().compression, Compression::Zstd);
    assert_eq!(idx_stac_i16.full_res().predictor, Predictor::HorizontalInt);
    assert_eq!(idx_stac_i16.full_res().sample_type, SampleType::Int16);

    // 5. /mosaicjson/bbox/...tif?pixel_selection=stdev emits SampleType::Float64 + Predictor 3!
    let (st, hdrs, mj_stdev) = get_bytes_with_headers(
        &engine,
        "GET",
        &format!(
            "/mosaicjson/bbox/-122.4,37.6,-122.1,37.9/64x64.tif?url={u_mj}&pixel_selection=stdev&tiff_compression=deflate"
        ),
        Some("gzip"),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(!hdrs.contains_key("content-encoding"));
    let (idx_mj, vals_mj) = decode_first_block_values(&mj_stdev);
    assert_eq!(idx_mj.full_res().sample_type, SampleType::Float64);
    assert_eq!(idx_mj.full_res().compression, Compression::Deflate);
    assert_eq!(idx_mj.full_res().predictor, Predictor::FloatingPoint);
    // stdev(v, v + 10) across 2 scenes (ddof=1 if sample stdev or 5.0 pop stdev): finite positive > 1.0.
    assert!(vals_mj.iter().any(|&v| v.is_finite() && v > 1.0));

    // 6. Dynamic /mosaic/tiles/...tif?pixel_selection=stdev also emits Float64 + ZSTD.
    let (st, _, dyn_stdev) = get_bytes_with_headers(
        &engine,
        "GET",
        &format!(
            "/mosaic/tiles/WebMercatorQuad/10/163/395.tif?url={cog1}&url={cog2}&pixel_selection=stdev&tiff_compression=zstd",
            cog1 = cog_i16.display(),
            cog2 = cog_i16_b.display()
        ),
        None,
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let idx_dyn = parse_cog(&dyn_stdev).unwrap();
    assert_eq!(idx_dyn.full_res().sample_type, SampleType::Float64);
    assert_eq!(idx_dyn.full_res().compression, Compression::Zstd);
    assert_eq!(idx_dyn.full_res().predictor, Predictor::FloatingPoint);

    // 7. Invalid tiff_* params yield 422 (FastAPI query validation) on /cog, /stac, /mosaicjson.
    for bad in [
        format!("/cog/preview/32x32.tif?url={u_i16}&tiff_compression=lzw"),
        format!("/cog/preview/32x32.tif?url={u_i16}&tiff_tile_size=100"),
        format!("/cog/preview/32x32.tif?url={u_i16}&tiff_predictor=9"),
        format!("/stac/preview/32x32.tif?url={u_stac}&assets=band1&tiff_tiled=maybe"),
        format!("/mosaicjson/bbox/-122.4,37.6,-122.1,37.9/32x32.tif?url={u_mj}&tiff_overviews=nope"),
    ] {
        let (st_bad, _, _) = get_bytes_with_headers(&engine, "GET", &bad, None, None).await;
        assert_eq!(st_bad, StatusCode::UNPROCESSABLE_ENTITY, "expected 422 for {bad}");
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

#[tokio::test]
async fn zarr_tif_preserves_native_dtypes_and_supports_compressed_tiled_cog() {
    let tmp = temp_dir("zarr_tif");
    let bbox = [-122.5, 37.5, -122.0, 38.0];
    let w = 64usize;
    let h = 64usize;

    let mut i16_raw = Vec::with_capacity(w * h * 2);
    for r in 0..h {
        for c in 0..w {
            let v = ((r * 3 + c) as i16) - 50;
            i16_raw.extend_from_slice(&v.to_le_bytes());
        }
    }
    let z_i16 = tmp.join("i16.zarr");
    write_zarr_v2_geo_store(&z_i16, "<i2", w, h, bbox, &i16_raw);

    let mut f64_raw = Vec::with_capacity(w * h * 8);
    for r in 0..h {
        for c in 0..w {
            let v = 1000.125 + (r * w + c) as f64 * 0.25;
            f64_raw.extend_from_slice(&v.to_le_bytes());
        }
    }
    let z_f64 = tmp.join("f64.zarr");
    write_zarr_v2_geo_store(&z_f64, "<f8", w, h, bbox, &f64_raw);

    let engine = test_engine();
    let u_i16 = z_i16.display().to_string();
    let u_f64 = z_f64.display().to_string();

    // 1. Default unparameterized /zarr/tiles/...tif preserves Int16 + Classic uncompressed strip.
    let (st, _, z_tile_def) = get_bytes_with_headers(
        &engine,
        "GET",
        &format!("/zarr/tiles/WebMercatorQuad/10/163/395.tif?url={u_i16}&variable=val"),
        None,
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(&z_tile_def[..4], b"II*\0");
    assert_ifd_tags_strictly_ascending(&z_tile_def);
    let idx_def = parse_cog(&z_tile_def).unwrap();
    assert_eq!(idx_def.full_res().sample_type, SampleType::Int16);
    assert_eq!(idx_def.full_res().compression, Compression::None);

    // 2. ZSTD + tiled 128x128 + Predictor 2 on /zarr/tiles/...tif, skipping gzip middleware.
    let (st, hdrs, z_tile_zstd) = get_bytes_with_headers(
        &engine,
        "GET",
        &format!(
            "/zarr/tiles/WebMercatorQuad/10/163/395.tif?url={u_i16}&variable=val&tiff_compression=zstd&tiff_tiled=true&tiff_tile_size=128"
        ),
        Some("gzip, br"),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(!hdrs.contains_key("content-encoding"));
    assert_ifd_tags_strictly_ascending(&z_tile_zstd);
    let (idx_z, vals_z) = decode_first_block_values(&z_tile_zstd);
    assert_eq!(idx_z.full_res().sample_type, SampleType::Int16);
    assert_eq!(idx_z.full_res().compression, Compression::Zstd);
    assert_eq!(idx_z.full_res().predictor, Predictor::HorizontalInt);
    assert!(!idx_z.full_res().is_stripped);
    assert_eq!(idx_z.full_res().tile_width, 128);
    assert!(vals_z.iter().any(|&v| (-50.0..=300.0).contains(&v)));

    // 3. /zarr/preview/64x64.tif on Float64 store preserves Float64 + DEFLATE Predictor 3.
    let (st, _, z_prev_f64) = get_bytes_with_headers(
        &engine,
        "GET",
        &format!("/zarr/preview/64x64.tif?url={u_f64}&variable=val&tiff_compression=deflate"),
        None,
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let (idx_f64, vals_f64) = decode_first_block_values(&z_prev_f64);
    assert_eq!(idx_f64.full_res().sample_type, SampleType::Float64);
    assert_eq!(idx_f64.full_res().compression, Compression::Deflate);
    assert_eq!(idx_f64.full_res().predictor, Predictor::FloatingPoint);
    assert!(vals_f64[0] >= 1000.0);

    // 4. Styled /zarr/tiles/...tif?rescale=-50,250&colormap_name=viridis&tiff_compression=deflate -> Uint8 RGBA DEFLATE.
    let (st, _, z_rgba) = get_bytes_with_headers(
        &engine,
        "GET",
        &format!(
            "/zarr/tiles/WebMercatorQuad/10/163/395.tif?url={u_i16}&variable=val&rescale=-50,250&colormap_name=viridis&tiff_compression=deflate"
        ),
        None,
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let idx_rgba = parse_cog(&z_rgba).unwrap();
    assert_eq!(idx_rgba.full_res().sample_type, SampleType::Uint8);
    assert_eq!(idx_rgba.full_res().compression, Compression::Deflate);
    assert_eq!(idx_rgba.full_res().predictor, Predictor::HorizontalInt);

    // 5. POST /zarr/feature.tif preserves Int16 + compression.
    let feature = json!({
        "type": "Feature",
        "properties": {},
        "geometry": {
            "type": "Polygon",
            "coordinates": [[
                [-122.4, 37.6], [-122.1, 37.6], [-122.1, 37.9], [-122.4, 37.9], [-122.4, 37.6]
            ]]
        }
    });
    let (st, _, z_feat) = get_bytes_with_headers(
        &engine,
        "POST",
        &format!("/zarr/feature/32x32.tif?url={u_i16}&variable=val&tiff_compression=zstd"),
        None,
        Some(&feature.to_string()),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let idx_feat = parse_cog(&z_feat).unwrap();
    assert_eq!(idx_feat.full_res().sample_type, SampleType::Int16);
    assert_eq!(idx_feat.full_res().compression, Compression::Zstd);

    // 6. Invalid tiff_* parameters return 400 on /zarr.
    let (st_bad, _, _) = get_bytes_with_headers(
        &engine,
        "GET",
        &format!("/zarr/preview/32x32.tif?url={u_i16}&variable=val&tiff_compression=lzw"),
        None,
        None,
    )
    .await;
    assert_eq!(st_bad, StatusCode::BAD_REQUEST);

    let _ = std::fs::remove_dir_all(&tmp);
}
