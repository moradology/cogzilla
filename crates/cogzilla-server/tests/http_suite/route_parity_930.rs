//! Cross-route output parity tests for GitHub issue #930:
//! - Uint16 single-band `.png` with no rescale -> 16-bit greyscale PNG across `/cog`, `/tiles/{ds}`, `/mosaicjson`, `/mosaic`.
//! - RGBA COG with `alpha=0` pixels under `return_mask=false` -> underlying RGB preserved and 3-channel RGB PNG across all routes.
//! - Omitted format extension -> auto-format (`image/jpeg` when opaque, `image/png` when alpha/masked) across all routes.
//! - Multi-COG default bands when the first COG is grey+alpha (`samples_per_pixel=2, data_band_count=1`) -> second COG not dropped.

use crate::common;
use std::fs;
use std::path::Path;

use cogzilla_proj::{TileCoord, tile_bounds_3857};
use common::{StrippedGeoTiffSpec, TempDir, decode_png_rgba, get, test_engine, write_stripped_geotiff};
use hyper::StatusCode;
use serde_json::json;

/// Parse PNG IHDR `(width, height, bit_depth, color_type)`.
fn png_ihdr(bytes: &[u8]) -> (u32, u32, u8, u8) {
    assert!(bytes.len() >= 26, "PNG too short: {}", bytes.len());
    assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n", "missing PNG signature");
    assert_eq!(&bytes[12..16], b"IHDR", "expected IHDR chunk");
    let w = u32::from_be_bytes(bytes[16..20].try_into().unwrap());
    let h = u32::from_be_bytes(bytes[20..24].try_into().unwrap());
    let bit_depth = bytes[24];
    let color_type = bytes[25];
    (w, h, bit_depth, color_type)
}

struct MultibandGeoTiffSpec {
    width: u32,
    height: u32,
    bbox: [f64; 4],
    samples_per_pixel: u16,
    photometric: u16,
    extra_samples: Option<u16>,
}

/// Write a multi-band uncompressed single-strip Classic GeoTIFF (uint8, EPSG:3857)
/// with optional `ExtraSamples` tag (`extra_samples = Some(2)` for unassociated alpha).
fn write_multiband_u8_geotiff(path: &Path, spec: &MultibandGeoTiffSpec, pixels: &[u8]) {
    let MultibandGeoTiffSpec {
        width,
        height,
        bbox,
        samples_per_pixel,
        photometric,
        extra_samples,
    } = *spec;
    assert_eq!(pixels.len(), (width as usize) * (height as usize) * (samples_per_pixel as usize));
    let push_tag = |buf: &mut Vec<u8>, tag: u16, typ: u16, cnt: u32, val: u32| {
        buf.extend_from_slice(&tag.to_le_bytes());
        buf.extend_from_slice(&typ.to_le_bytes());
        buf.extend_from_slice(&cnt.to_le_bytes());
        buf.extend_from_slice(&val.to_le_bytes());
    };

    let mut buf = Vec::with_capacity(512 + pixels.len());
    buf.extend_from_slice(b"II");
    buf.extend_from_slice(&42u16.to_le_bytes());
    buf.extend_from_slice(&8u32.to_le_bytes());

    let n_entries: u16 = if extra_samples.is_some() { 15 } else { 14 };
    let ifd_end = 8u32 + 2 + u32::from(n_entries) * 12 + 4;
    let bps_inline = samples_per_pixel <= 2;
    let bps_off = ifd_end;
    let bps_bytes = if bps_inline { 0u32 } else { u32::from(samples_per_pixel) * 2 };
    let sf_off = bps_off + bps_bytes;
    let sf_bytes = if bps_inline { 0u32 } else { u32::from(samples_per_pixel) * 2 };
    let scale_off = sf_off + sf_bytes;
    let tie_off = scale_off + 24;
    let geokey_off = tie_off + 48;
    let data_off = geokey_off + 32;

    let pack_u16_inline = |v: u16| -> u32 {
        if samples_per_pixel == 1 {
            u32::from(v)
        } else {
            u32::from(v) | (u32::from(v) << 16)
        }
    };

    buf.extend_from_slice(&n_entries.to_le_bytes());
    push_tag(&mut buf, 256, 4, 1, width);
    push_tag(&mut buf, 257, 4, 1, height);
    push_tag(
        &mut buf,
        258,
        3,
        u32::from(samples_per_pixel),
        if bps_inline { pack_u16_inline(8) } else { bps_off },
    );
    push_tag(&mut buf, 259, 3, 1, 1); // Uncompressed
    push_tag(&mut buf, 262, 3, 1, u32::from(photometric));
    push_tag(&mut buf, 273, 4, 1, data_off);
    push_tag(&mut buf, 277, 3, 1, u32::from(samples_per_pixel));
    push_tag(&mut buf, 278, 4, 1, height);
    push_tag(&mut buf, 279, 4, 1, pixels.len() as u32);
    push_tag(&mut buf, 284, 3, 1, 1); // Chunky
    if let Some(es) = extra_samples {
        push_tag(&mut buf, 338, 3, 1, u32::from(es)); // ExtraSamples
    }
    push_tag(
        &mut buf,
        339,
        3,
        u32::from(samples_per_pixel),
        if bps_inline { pack_u16_inline(1) } else { sf_off },
    );
    push_tag(&mut buf, 33550, 12, 3, scale_off);
    push_tag(&mut buf, 33922, 12, 6, tie_off);
    push_tag(&mut buf, 34735, 3, 16, geokey_off);
    buf.extend_from_slice(&0u32.to_le_bytes());

    if !bps_inline {
        for _ in 0..samples_per_pixel {
            buf.extend_from_slice(&8u16.to_le_bytes());
        }
        for _ in 0..samples_per_pixel {
            buf.extend_from_slice(&1u16.to_le_bytes());
        }
    }

    let sx = (bbox[2] - bbox[0]) / f64::from(width);
    let sy = (bbox[3] - bbox[1]) / f64::from(height);
    for v in [sx, sy, 0.0f64] {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    for v in [0.0f64, 0.0, 0.0, bbox[0], bbox[3], 0.0] {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    // EPSG:3857 GeoKeyDirectory
    let geokeys: [u16; 16] = [1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, 3857];
    for g in geokeys {
        buf.extend_from_slice(&g.to_le_bytes());
    }
    buf.extend_from_slice(pixels);
    fs::write(path, buf).unwrap();
}

/// Write a single-scene MosaicJSON covering `tile` pointing to `cog_path`.
fn write_single_scene_mosaicjson(path: &Path, tile: TileCoord, cog_path: &Path) {
    let qk = quadkey(tile);
    let mj = json!({
        "mosaicjson": "0.0.3",
        "minzoom": tile.z,
        "maxzoom": tile.z,
        "quadkey_zoom": tile.z,
        "bounds": [-180.0, -85.0, 180.0, 85.0],
        "tiles": {
            qk: [cog_path.to_string_lossy().to_string()]
        }
    });
    fs::write(path, mj.to_string()).unwrap();
}

fn quadkey(t: TileCoord) -> String {
    let mut s = String::with_capacity(t.z as usize);
    for i in (0..t.z).rev() {
        let mut digit = b'0';
        let mask = 1u32 << i;
        if (t.x & mask) != 0 {
            digit += 1;
        }
        if (t.y & mask) != 0 {
            digit += 2;
        }
        s.push(digit as char);
    }
    s
}

#[tokio::test]
async fn uint16_single_band_png_parity_across_routes() {
    let dir = TempDir::new("parity_u16_png");
    let tile = TileCoord { z: 10, x: 163, y: 395 };
    let (minx, miny, maxx, maxy) = tile_bounds_3857(tile);
    let bbox = [minx, miny, maxx, maxy];

    // 16x16 uint16 single-band COG with high dynamic range values (>255) so 16-bit PNG is distinguishable.
    let mut pixels = Vec::with_capacity(16 * 16 * 2);
    for y in 0..16u16 {
        for x in 0..16u16 {
            let val: u16 = 1000 + y * 500 + x * 20;
            pixels.extend_from_slice(&val.to_le_bytes());
        }
    }
    let cog_path = dir.join("u16_single.tif");
    write_stripped_geotiff(&cog_path, &StrippedGeoTiffSpec { width: 16, height: 16, bbox, epsg: 3857, bits_per_sample: 16, sample_format: 1 }, &pixels);
    let mj_path = dir.join("u16_single.json");
    write_single_scene_mosaicjson(&mj_path, tile, &cog_path);

    let engine = test_engine();
    engine.store.register_local("u16ds", &cog_path).unwrap();

    let cog_url = cog_path.to_string_lossy();
    let mj_url = mj_path.to_string_lossy();

    let routes = [
        ("cog", format!("/cog/tiles/WebMercatorQuad/{}/{}/{}.png?url={cog_url}", tile.z, tile.x, tile.y)),
        ("registered", format!("/tiles/u16ds/{}/{}/{}.png", tile.z, tile.x, tile.y)),
        ("mosaicjson", format!("/mosaicjson/tiles/WebMercatorQuad/{}/{}/{}.png?url={mj_url}", tile.z, tile.x, tile.y)),
        ("mosaic", format!("/mosaic/tiles/WebMercatorQuad/{}/{}/{}.png?url={cog_url}", tile.z, tile.x, tile.y)),
    ];

    let mut reference: Option<Vec<u8>> = None;
    for (label, uri) in &routes {
        let r = get(&engine, uri).await;
        assert_eq!(r.status, StatusCode::OK, "{label} GET {uri} failed: {}", String::from_utf8_lossy(&r.body));
        assert_eq!(r.content_type(), Some("image/png"), "{label} content-type");
        let (w, h, bit_depth, color_type) = png_ihdr(&r.body);
        assert_eq!((w, h), (256, 256), "{label} dims");
        assert_eq!(bit_depth, 16, "{label} expected 16-bit PNG, got {bit_depth}-bit (color_type={color_type})");
        assert!(matches!(color_type, 0 | 4), "{label} expected greyscale PNG color_type 0 or 4, got {color_type}");
        if let Some(ref ref_body) = reference {
            assert_eq!(r.body.as_ref(), ref_body.as_slice(), "{label} 16-bit PNG bytes diverged from /cog");
        } else {
            reference = Some(r.body.to_vec());
        }
    }
}

#[tokio::test]
async fn rgba_alpha_zero_return_mask_false_parity_across_routes() {
    let dir = TempDir::new("parity_rgba_mask_false");
    let tile = TileCoord { z: 10, x: 163, y: 395 };
    let (minx, miny, maxx, maxy) = tile_bounds_3857(tile);
    let bbox = [minx, miny, maxx, maxy];

    // 16x16 RGBA uint8 COG:
    // - Left half (x < 8):  R=200, G=100, B=50,  A=255
    // - Right half (x >= 8): R=20,  G=180, B=240, A=0 (masked out when return_mask=true, preserved when return_mask=false)
    let mut pixels = Vec::with_capacity(16 * 16 * 4);
    for _y in 0..16 {
        for x in 0..16 {
            if x < 8 {
                pixels.extend_from_slice(&[200, 100, 50, 255]);
            } else {
                pixels.extend_from_slice(&[20, 180, 240, 0]);
            }
        }
    }
    let cog_path = dir.join("rgba_alpha0.tif");
    write_multiband_u8_geotiff(
        &cog_path,
        &MultibandGeoTiffSpec {
            width: 16,
            height: 16,
            bbox,
            samples_per_pixel: 4,
            photometric: 2,
            extra_samples: Some(2),
        },
        &pixels,
    );
    let mj_path = dir.join("rgba_alpha0.json");
    write_single_scene_mosaicjson(&mj_path, tile, &cog_path);

    let engine = test_engine();
    engine.store.register_local("rgbads", &cog_path).unwrap();

    let cog_url = cog_path.to_string_lossy();
    let mj_url = mj_path.to_string_lossy();

    let routes = [
        ("cog", format!("/cog/tiles/WebMercatorQuad/{}/{}/{}.png?url={cog_url}&return_mask=false&resampling=nearest", tile.z, tile.x, tile.y)),
        ("registered", format!("/tiles/rgbads/{}/{}/{}.png?return_mask=false&resampling=nearest", tile.z, tile.x, tile.y)),
        ("mosaicjson", format!("/mosaicjson/tiles/WebMercatorQuad/{}/{}/{}.png?url={mj_url}&return_mask=false&resampling=nearest", tile.z, tile.x, tile.y)),
        ("mosaic", format!("/mosaic/tiles/WebMercatorQuad/{}/{}/{}.png?url={cog_url}&return_mask=false&resampling=nearest", tile.z, tile.x, tile.y)),
    ];

    let mut ref_rgba: Option<Vec<u8>> = None;
    for (label, uri) in &routes {
        let r = get(&engine, uri).await;
        assert_eq!(r.status, StatusCode::OK, "{label} GET {uri} failed: {}", String::from_utf8_lossy(&r.body));
        assert_eq!(r.content_type(), Some("image/png"), "{label} content-type");
        let (w, h, bit_depth, color_type) = png_ihdr(&r.body);
        assert_eq!((w, h, bit_depth, color_type), (256, 256, 8, 2), "{label} expected 8-bit RGB PNG (no alpha)");
        let (dw, dh, rgba) = decode_png_rgba(&r.body);
        assert_eq!((dw, dh), (256, 256));
        // Sample left half (row 128, col 32) and right half (row 128, col 224)
        let left_idx = (128 * 256 + 32) * 4;
        let right_idx = (128 * 256 + 224) * 4;
        assert_eq!(&rgba[left_idx..left_idx + 4], &[200, 100, 50, 255], "{label} left pixel");
        assert_eq!(
            &rgba[right_idx..right_idx + 4],
            &[20, 180, 240, 255],
            "{label} right pixel (alpha=0 in source must preserve underlying RGB under return_mask=false)"
        );
        if let Some(ref expected) = ref_rgba {
            assert_eq!(&rgba, expected, "{label} decoded pixels diverged from /cog");
        } else {
            ref_rgba = Some(rgba);
        }
    }

    // With omitted extension and default return_mask=true, all routes must auto-select PNG
    // because the tile has alpha=0 pixels.
    let auto_masked_routes = [
        ("cog", format!("/cog/tiles/WebMercatorQuad/{}/{}/{}?url={cog_url}", tile.z, tile.x, tile.y)),
        ("registered", format!("/tiles/rgbads/{}/{}/{}", tile.z, tile.x, tile.y)),
        ("mosaicjson", format!("/mosaicjson/tiles/WebMercatorQuad/{}/{}/{}?url={mj_url}", tile.z, tile.x, tile.y)),
        ("mosaic", format!("/mosaic/tiles/WebMercatorQuad/{}/{}/{}?url={cog_url}", tile.z, tile.x, tile.y)),
    ];
    for (label, uri) in &auto_masked_routes {
        let r = get(&engine, uri).await;
        assert_eq!(r.status, StatusCode::OK, "{label} auto-masked GET {uri} failed");
        assert_eq!(r.content_type(), Some("image/png"), "{label} auto-format should select PNG when alpha=0 present");
        assert!(r.body.starts_with(b"\x89PNG"), "{label} expected PNG signature");
    }
}

#[tokio::test]
async fn opaque_rgb_omitted_extension_auto_jpeg_parity_across_routes() {
    let dir = TempDir::new("parity_auto_jpeg");
    let tile = TileCoord { z: 10, x: 163, y: 395 };
    let (minx, miny, maxx, maxy) = tile_bounds_3857(tile);
    let bbox = [minx, miny, maxx, maxy];

    let mut pixels = Vec::with_capacity(16 * 16 * 3);
    for y in 0..16u8 {
        for x in 0..16u8 {
            pixels.extend_from_slice(&[40 + x * 10, 80 + y * 8, 160]);
        }
    }
    let cog_path = dir.join("opaque_rgb.tif");
    write_multiband_u8_geotiff(
        &cog_path,
        &MultibandGeoTiffSpec {
            width: 16,
            height: 16,
            bbox,
            samples_per_pixel: 3,
            photometric: 2,
            extra_samples: None,
        },
        &pixels,
    );
    let mj_path = dir.join("opaque_rgb.json");
    write_single_scene_mosaicjson(&mj_path, tile, &cog_path);

    let engine = test_engine();
    engine.store.register_local("opaqueds", &cog_path).unwrap();

    let cog_url = cog_path.to_string_lossy();
    let mj_url = mj_path.to_string_lossy();

    let routes = [
        ("cog", format!("/cog/tiles/WebMercatorQuad/{}/{}/{}?url={cog_url}", tile.z, tile.x, tile.y)),
        ("registered", format!("/tiles/opaqueds/{}/{}/{}", tile.z, tile.x, tile.y)),
        ("mosaicjson", format!("/mosaicjson/tiles/WebMercatorQuad/{}/{}/{}?url={mj_url}", tile.z, tile.x, tile.y)),
        ("mosaic", format!("/mosaic/tiles/WebMercatorQuad/{}/{}/{}?url={cog_url}", tile.z, tile.x, tile.y)),
    ];

    let mut ref_jpeg: Option<Vec<u8>> = None;
    for (label, uri) in &routes {
        let r = get(&engine, uri).await;
        assert_eq!(r.status, StatusCode::OK, "{label} GET {uri} failed: {}", String::from_utf8_lossy(&r.body));
        assert_eq!(r.content_type(), Some("image/jpeg"), "{label} omitted ext on opaque RGB must auto-select image/jpeg");
        assert!(r.body.starts_with(&[0xFF, 0xD8, 0xFF]), "{label} expected JPEG SOI header");
        if let Some(ref expected) = ref_jpeg {
            assert_eq!(r.body.as_ref(), expected.as_slice(), "{label} auto-JPEG bytes diverged from /cog");
        } else {
            ref_jpeg = Some(r.body.to_vec());
        }
    }
}

#[tokio::test]
async fn multi_cog_first_grey_alpha_keeps_second_cog() {
    let dir = TempDir::new("parity_grey_alpha_multi");
    let tile = TileCoord { z: 10, x: 163, y: 395 };
    let (minx, miny, maxx, maxy) = tile_bounds_3857(tile);
    let bbox = [minx, miny, maxx, maxy];

    // First COG: grey + alpha (samples_per_pixel = 2, data_band_count = 1), value = 42.
    let mut ga_pixels = Vec::with_capacity(16 * 16 * 2);
    for _ in 0..(16 * 16) {
        ga_pixels.extend_from_slice(&[42, 255]);
    }
    let cog1 = dir.join("grey_alpha.tif");
    write_multiband_u8_geotiff(
        &cog1,
        &MultibandGeoTiffSpec {
            width: 16,
            height: 16,
            bbox,
            samples_per_pixel: 2,
            photometric: 1,
            extra_samples: Some(2),
        },
        &ga_pixels,
    );

    // Second COG: single-band grey (samples_per_pixel = 1), value = 99.
    let g_pixels = vec![99u8; 16 * 16];
    let cog2 = dir.join("second.tif");
    write_stripped_geotiff(&cog2, &StrippedGeoTiffSpec { width: 16, height: 16, bbox, epsg: 3857, bits_per_sample: 8, sample_format: 1 }, &g_pixels);

    let engine = test_engine();
    let uri = format!(
        "/cog/tiles/WebMercatorQuad/{}/{}/{}.npy?url={}&url={}&return_mask=false&resampling=nearest",
        tile.z,
        tile.x,
        tile.y,
        cog1.to_string_lossy(),
        cog2.to_string_lossy(),
    );
    let r = get(&engine, &uri).await;
    assert_eq!(r.status, StatusCode::OK, "GET {uri} failed: {}", String::from_utf8_lossy(&r.body));

    // Parse NPY header to confirm shape is (2, 256, 256) — second COG must not be dropped!
    assert_eq!(&r.body[..6], b"\x93NUMPY");
    let hdr_len = u16::from_le_bytes([r.body[8], r.body[9]]) as usize;
    let hdr = std::str::from_utf8(&r.body[10..10 + hdr_len]).unwrap();
    assert!(
        hdr.contains("(2, 256, 256)"),
        "expected 2-band NPY output (both COGs preserved), got header: {hdr}"
    );
}
