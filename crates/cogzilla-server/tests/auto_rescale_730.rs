//! Integration & specification tests for #730 (`rescale=auto` & `rescale=p<lo>,p<hi>`).

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use bytes::Bytes;
use cogzilla_server::TileEngine;
use cogzilla_server::config::Config;
use cogzilla_server::http::handle_request;
use http_body_util::{BodyExt, Full};
use hyper::{Request, StatusCode};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../benches/fixtures")
        .join(name)
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "cogzilla_test_730_{}_{}_{}",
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

/// Write a minimal valid uncompressed tiled BigTIFF/Classic GeoTIFF with optional 2x overview IFD,
/// WGS84 EPSG:4326 tags covering `[0, 0, 1, 1]`, optional `GDAL_NODATA` / `GDAL_METADATA` scale.
#[allow(clippy::too_many_arguments)]
fn write_tiled_geotiff_u16(
    path: &Path,
    width: u32,
    height: u32,
    tile_w: u32,
    tile_h: u32,
    spp: u16,
    base_tiles: &[Vec<u8>],
    ovr_tiles: Option<(u32, u32, u32, u32, &[Vec<u8>])>,
    nodata_str: Option<&str>,
) {
    // Write a standard Little-Endian classic TIFF ("II", 42) with IFD0 (+ optional IFD1 overview).
    let mut buf = Vec::<u8>::new();
    buf.extend_from_slice(b"II");
    buf.extend_from_slice(&42u16.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes()); // IFD0 offset placeholder at byte 4

    let write_ifd = |buf: &mut Vec<u8>,
                     w: u32,
                     h: u32,
                     tw: u32,
                     th: u32,
                     spp: u16,
                     tiles: &[Vec<u8>],
                     is_ovr: bool,
                     nodata: Option<&str>,
                     next_ifd_ptr_pos: &mut Option<usize>|
     -> u32 {
        // 1. Write tile payloads first
        let mut offsets = Vec::with_capacity(tiles.len());
        let mut counts = Vec::with_capacity(tiles.len());
        for t in tiles {
            offsets.push(buf.len() as u32);
            counts.push(t.len() as u32);
            buf.extend_from_slice(t);
        }

        // Write external arrays
        let write_u16_arr = |buf: &mut Vec<u8>, vals: &[u16]| -> u32 {
            let off = buf.len() as u32;
            for &v in vals {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            off
        };
        let write_u32_arr = |buf: &mut Vec<u8>, vals: &[u32]| -> u32 {
            let off = buf.len() as u32;
            for &v in vals {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            off
        };
        let write_f64_arr = |buf: &mut Vec<u8>, vals: &[f64]| -> u32 {
            let off = buf.len() as u32;
            for &v in vals {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            off
        };

        let bps_off = if spp > 1 {
            Some(write_u16_arr(buf, &vec![16u16; spp as usize]))
        } else {
            None
        };
        let sf_off = if spp > 1 {
            Some(write_u16_arr(buf, &vec![1u16; spp as usize]))
        } else {
            None
        };
        let off_arr = if offsets.len() > 1 {
            Some(write_u32_arr(buf, &offsets))
        } else {
            None
        };
        let cnt_arr = if counts.len() > 1 {
            Some(write_u32_arr(buf, &counts))
        } else {
            None
        };
        let sx = 1.0 / (w as f64);
        let sy = 1.0 / (h as f64);
        let scale_off = write_f64_arr(buf, &[sx, sy, 0.0]);
        let tie_off = write_f64_arr(buf, &[0.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
        // GeoKeyDirectoryTag: version 1, rev 1.0, 3 keys: GTModelTypeGeoKey(1024)=2, GTRasterTypeGeoKey(1025)=1, GeographicTypeGeoKey(2048)=4326
        let gk_vals = [1u16, 1, 0, 3, 1024, 0, 1, 2, 1025, 0, 1, 1, 2048, 0, 1, 4326];
        let gk_off = write_u16_arr(buf, &gk_vals);
        let nodata_meta = nodata.map(|s| {
            let mut bytes = s.as_bytes().to_vec();
            bytes.push(0);
            let off = buf.len() as u32;
            buf.extend_from_slice(&bytes);
            (off, bytes.len() as u32)
        });

        let mut entries: Vec<(u16, u16, u32, u32)> = Vec::new();
        if is_ovr {
            entries.push((254, 4, 1, 1)); // NewSubfileType = ReducedImage
        }
        entries.push((256, 4, 1, w));
        entries.push((257, 4, 1, h));
        if let Some(off) = bps_off {
            entries.push((258, 3, spp as u32, off));
        } else {
            entries.push((258, 3, 1, 16));
        }
        entries.push((259, 3, 1, 1)); // Compression = None
        entries.push((262, 3, 1, if spp >= 3 { 2 } else { 1 })); // RGB or MinIsBlack
        entries.push((277, 3, 1, spp as u32));
        entries.push((284, 3, 1, 1)); // PlanarConfig = Chunky
        entries.push((322, 4, 1, tw));
        entries.push((323, 4, 1, th));
        if let Some(off) = off_arr {
            entries.push((324, 4, offsets.len() as u32, off));
            entries.push((325, 4, counts.len() as u32, cnt_arr.unwrap()));
        } else {
            entries.push((324, 4, 1, offsets[0]));
            entries.push((325, 4, 1, counts[0]));
        }
        if let Some(off) = sf_off {
            entries.push((339, 3, spp as u32, off));
        } else {
            entries.push((339, 3, 1, 1));
        }
        entries.push((33550, 12, 3, scale_off));
        entries.push((33922, 12, 6, tie_off));
        entries.push((34735, 3, gk_vals.len() as u32, gk_off));
        if let Some((off, len)) = nodata_meta {
            entries.push((42113, 2, len, off)); // GDAL_NODATA
        }
        entries.sort_by_key(|e| e.0);

        // Align IFD to 2 bytes
        if buf.len() % 2 == 1 {
            buf.push(0);
        }
        let ifd_offset = buf.len() as u32;
        buf.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        for (tag, typ, cnt, val) in entries {
            buf.extend_from_slice(&tag.to_le_bytes());
            buf.extend_from_slice(&typ.to_le_bytes());
            buf.extend_from_slice(&cnt.to_le_bytes());
            buf.extend_from_slice(&val.to_le_bytes());
        }
        *next_ifd_ptr_pos = Some(buf.len());
        buf.extend_from_slice(&0u32.to_le_bytes());
        ifd_offset
    };

    let mut next0 = None;
    let ifd0_off = write_ifd(
        &mut buf,
        width,
        height,
        tile_w,
        tile_h,
        spp,
        base_tiles,
        false,
        nodata_str,
        &mut next0,
    );
    buf[4..8].copy_from_slice(&ifd0_off.to_le_bytes());

    if let Some((ow, oh, otw, oth, otiles)) = ovr_tiles {
        let mut next1 = None;
        let ifd1_off = write_ifd(&mut buf, ow, oh, otw, oth, spp, otiles, true, nodata_str, &mut next1);
        let p0 = next0.unwrap();
        buf[p0..p0 + 4].copy_from_slice(&ifd1_off.to_le_bytes());
    }

    std::fs::write(path, &buf).unwrap();
}

fn u16_tile_bytes(tw: u32, th: u32, spp: u16, f: impl Fn(u32, u32, u16) -> u16) -> Vec<u8> {
    let mut out = Vec::with_capacity((tw * th * spp as u32 * 2) as usize);
    for y in 0..th {
        for x in 0..tw {
            for b in 0..spp {
                out.extend_from_slice(&f(x, y, b).to_le_bytes());
            }
        }
    }
    out
}

fn decode_png_rgba(png: &[u8]) -> (u32, u32, Vec<u8>) {
    assert_eq!(&png[0..8], b"\x89PNG\r\n\x1a\n");
    let mut pos = 8usize;
    let mut w = 0u32;
    let mut h = 0u32;
    let mut color_type = 0u8;
    let mut idat = Vec::new();
    while pos + 8 <= png.len() {
        let len = u32::from_be_bytes([png[pos], png[pos + 1], png[pos + 2], png[pos + 3]]) as usize;
        let kind = &png[pos + 4..pos + 8];
        let payload = &png[pos + 8..pos + 8 + len];
        if kind == b"IHDR" {
            w = u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]);
            h = u32::from_be_bytes([payload[4], payload[5], payload[6], payload[7]]);
            color_type = payload[9];
        } else if kind == b"IDAT" {
            idat.extend_from_slice(payload);
        } else if kind == b"IEND" {
            break;
        }
        pos += 12 + len;
    }
    let channels = match color_type {
        0 => 1usize,
        2 => 3usize,
        4 => 2usize,
        6 => 4usize,
        other => panic!("unexpected PNG color_type {other}"),
    };
    let stride = (w as usize) * channels;
    let mut raw = vec![0u8; (h as usize) * (1 + stride)];
    let n = libdeflater::Decompressor::new()
        .zlib_decompress(&idat, &mut raw)
        .expect("zlib decompress PNG");
    assert_eq!(n, raw.len());
    let mut unfilt = vec![0u8; (h as usize) * stride];
    for y in 0..h as usize {
        let row = &raw[y * (stride + 1)..(y + 1) * (stride + 1)];
        let f = row[0];
        let src = &row[1..];
        for x in 0..stride {
            let left = if x >= channels { unfilt[y * stride + x - channels] } else { 0 };
            let up = if y > 0 { unfilt[(y - 1) * stride + x] } else { 0 };
            let up_left = if x >= channels && y > 0 {
                unfilt[(y - 1) * stride + x - channels]
            } else {
                0
            };
            let recon = match f {
                0 => src[x],
                1 => src[x].wrapping_add(left),
                2 => src[x].wrapping_add(up),
                3 => src[x].wrapping_add((((left as u16) + (up as u16)) / 2) as u8),
                4 => {
                    let p = left as i32 + up as i32 - up_left as i32;
                    let pa = (p - left as i32).abs();
                    let pb = (p - up as i32).abs();
                    let pc = (p - up_left as i32).abs();
                    let pr = if pa <= pb && pa <= pc {
                        left
                    } else if pb <= pc {
                        up
                    } else {
                        up_left
                    };
                    src[x].wrapping_add(pr)
                }
                other => panic!("unexpected PNG filter {other}"),
            };
            unfilt[y * stride + x] = recon;
        }
    }
    let mut rgba = Vec::with_capacity((w as usize) * (h as usize) * 4);
    match color_type {
        0 => {
            for &g in &unfilt {
                rgba.extend_from_slice(&[g, g, g, 255]);
            }
        }
        2 => {
            for px in unfilt.chunks_exact(3) {
                rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
            }
        }
        4 => {
            for px in unfilt.chunks_exact(2) {
                rgba.extend_from_slice(&[px[0], px[0], px[0], px[1]]);
            }
        }
        6 => rgba = unfilt,
        _ => unreachable!(),
    }
    (w, h, rgba)
}

async fn get_bytes(engine: &Arc<TileEngine>, uri: &str) -> (StatusCode, Option<String>, Bytes) {
    let req = Request::builder()
        .method("GET")
        .uri(uri)
        .body(Full::new(Bytes::new()))
        .unwrap();
    let resp = handle_request(Arc::clone(engine), req).await.unwrap();
    let status = resp.status();
    let etag = resp
        .headers()
        .get("etag")
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    (status, etag, body)
}

#[tokio::test]
async fn rescale_auto_per_band_rgb_matches_explicit_percentiles_and_inverts() {
    let dir = temp_dir("rgb");
    let tif = dir.join("rgb_u16_ovr.tif");
    // 3 bands with vastly different dynamic ranges:
    //   b1: 100..200, b2: 1000..2000, b3: 10000..20000
    // Single rescale=auto MUST stretch each band independently [p2_b, p98_b]!
    let ovr_tile = u16_tile_bytes(32, 32, 3, |x, _y, b| {
        let t = (x as u16) * 3; // 0..93
        match b {
            0 => 100 + t,
            1 => 1000 + t * 10,
            _ => 10_000 + t * 100,
        }
    });
    let base_tile = u16_tile_bytes(64, 64, 3, |x, _y, b| {
        let t = ((x / 2) as u16) * 3;
        match b {
            0 => 100 + t,
            1 => 1000 + t * 10,
            _ => 10_000 + t * 100,
        }
    });
    write_tiled_geotiff_u16(
        &tif,
        64,
        64,
        64,
        64,
        3,
        &[base_tile],
        Some((32, 32, 32, 32, &[ovr_tile])),
        None,
    );

    let engine = Arc::new(TileEngine::new(64 * 1024 * 1024));
    let u = tif.to_string_lossy();

    let (st_auto, _, body_auto) = get_bytes(
        &engine,
        &format!("/cog/preview/32x32.png?url={u}&rescale=auto&resampling=nearest"),
    )
    .await;
    assert_eq!(st_auto, StatusCode::OK);

    let (st_p, _, body_p) = get_bytes(
        &engine,
        &format!("/cog/preview/32x32.png?url={u}&rescale=p2,p98&resampling=nearest"),
    )
    .await;
    assert_eq!(st_p, StatusCode::OK);
    assert_eq!(body_auto, body_p, "rescale=auto must equal rescale=p2,p98");

    // Verify independent per-band stretch (left column near 0, right column near 255 in ALL 3 channels).
    let (w, h, rgba) = decode_png_rgba(&body_auto);
    assert_eq!((w, h), (32, 32));
    let left = &rgba[0..4];
    let right = &rgba[31 * 4..31 * 4 + 4];
    assert!(left[0] <= 10 && left[1] <= 10 && left[2] <= 10, "left={left:?}");
    assert!(
        right[0] >= 245 && right[1] >= 245 && right[2] >= 245,
        "right={right:?} (R/G must not collapse when B spans 10000..20000)"
    );

    // Inverted p98,p2 swaps bright and dark ends cleanly.
    let (st_inv, _, body_inv) = get_bytes(
        &engine,
        &format!("/cog/preview/32x32.png?url={u}&rescale=p98,p2&resampling=nearest"),
    )
    .await;
    assert_eq!(st_inv, StatusCode::OK);
    let (_, _, rgba_inv) = decode_png_rgba(&body_inv);
    assert!(rgba_inv[0] >= 245 && rgba_inv[31 * 4] <= 10);

    // .npy with rescale=auto stretches float pixels into |u1 bytes!
    let (st_npy, _, body_npy) = get_bytes(
        &engine,
        &format!("/cog/preview/32x32.npy?url={u}&rescale=auto&resampling=nearest&return_mask=false"),
    )
    .await;
    assert_eq!(st_npy, StatusCode::OK);
    let nl = body_npy.iter().position(|&b| b == b'\n').unwrap() + 1;
    let hdr = std::str::from_utf8(&body_npy[10..nl]).unwrap();
    assert!(hdr.contains("|u1"), "expected uint8 .npy for rescaled output, got {hdr}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn rescale_auto_all_nodata_and_unscale_and_error_guards() {
    let dir = temp_dir("edge");

    // 1. All-nodata raster falls back gracefully (200 transparent PNG, never 400/500).
    let tif_nd = dir.join("all_nodata.tif");
    let nd_tile = u16_tile_bytes(16, 16, 1, |_, _, _| 65535);
    write_tiled_geotiff_u16(&tif_nd, 16, 16, 16, 16, 1, &[nd_tile], None, Some("65535"));

    let engine = Arc::new(TileEngine::new(64 * 1024 * 1024));
    let (st, _, body) = get_bytes(
        &engine,
        &format!("/cog/preview/16x16.png?url={}&rescale=auto", tif_nd.display()),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let (_, _, rgba) = decode_png_rgba(&body);
    assert!(rgba.chunks_exact(4).all(|px| px[3] == 0), "all-nodata must remain transparent");

    // 2. Overview-less 8x8=64-tile TIFF uses strided sampling (<= 16 blocks), NOT all 64 blocks!
    let tif_no_ovr = dir.join("no_ovr_64tiles.tif");
    let mut tiles64 = Vec::new();
    for ty in 0..8u32 {
        for tx in 0..8u32 {
            let base = ((ty * 8 + tx) * 100) as u16;
            tiles64.push(u16_tile_bytes(16, 16, 1, |x, _, _| base + x as u16 * 5));
        }
    }
    write_tiled_geotiff_u16(&tif_no_ovr, 128, 128, 16, 16, 1, &tiles64, None, None);
    let opened = engine.store.open_uri(&tif_no_ovr.to_string_lossy()).await.unwrap();
    let sample = engine
        .store
        .sample_coarse_blocks(&opened, &[1], 16, true)
        .await
        .unwrap();
    assert!(sample.tile_coords.len() <= 16, "sampled {} blocks (> 16)", sample.tile_coords.len());
    let (st_no, _, body_no) = get_bytes(
        &engine,
        &format!("/cog/preview/32x32.png?url={}&rescale=auto", tif_no_ovr.display()),
    )
    .await;
    assert_eq!(st_no, StatusCode::OK);
    assert!(!body_no.is_empty());

    // 3. Reject 400 Bad Request on DEM algorithms, invalid percentiles, and multi-scene mosaics.
    let (st_dem, _, _) = get_bytes(
        &engine,
        &format!("/cog/preview/16x16.png?url={}&algorithm=hillshade&rescale=auto", tif_no_ovr.display()),
    )
    .await;
    assert_eq!(st_dem, StatusCode::BAD_REQUEST);

    let (st_bad_pct, _, _) = get_bytes(
        &engine,
        &format!("/cog/preview/16x16.png?url={}&rescale=p2,p105", tif_no_ovr.display()),
    )
    .await;
    assert_eq!(st_bad_pct, StatusCode::UNPROCESSABLE_ENTITY);

    let (st_mosaic, _, _) = get_bytes(
        &engine,
        "/mosaicjson/tiles/WebMercatorQuad/0/0/0.png?url=/nonexistent.json&rescale=auto",
    )
    .await;
    assert_eq!(st_mosaic, StatusCode::BAD_REQUEST);

    // 4. Landing page exposes Auto-stretch (rescale=auto) toggle.
    let (st_root, _, body_root) = get_bytes(&engine, "/").await;
    assert_eq!(st_root, StatusCode::OK);
    let html = std::str::from_utf8(&body_root).unwrap();
    assert!(html.contains("id=\"custom-auto\"") && html.contains("rescale=auto"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn singleflight_warm_cache_zero_rtt_and_etag_invalidation_on_remote_http() {
    let dir = temp_dir("http_sf");
    let tif = dir.join("remote_ovr.tif");
    let ovr = u16_tile_bytes(32, 32, 1, |x, _, _| (x as u16) * 200);
    let base = u16_tile_bytes(64, 64, 1, |x, _, _| ((x / 2) as u16) * 200);
    write_tiled_geotiff_u16(
        &tif,
        64,
        64,
        64,
        64,
        1,
        &[base],
        Some((32, 32, 32, 32, &[ovr])),
        None,
    );
    let payload_v1 = Arc::new(std::sync::RwLock::new(std::fs::read(&tif).unwrap()));
    let etag_v = Arc::new(std::sync::RwLock::new("\"v1\"".to_string()));
    let range_gets = Arc::new(AtomicUsize::new(0));

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let p_srv = Arc::clone(&payload_v1);
    let e_srv = Arc::clone(&etag_v);
    let cnt_srv = Arc::clone(&range_gets);

    tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = listener.accept().await else {
                break;
            };
            let p = Arc::clone(&p_srv);
            let e = Arc::clone(&e_srv);
            let cnt = Arc::clone(&cnt_srv);
            tokio::spawn(async move {
                let mut buf = [0u8; 4096];
                loop {
                    let n = match sock.read(&mut buf).await {
                        Ok(0) | Err(_) => break,
                        Ok(n) => n,
                    };
                    let req_s = String::from_utf8_lossy(&buf[..n]);
                    let first_line = req_s.lines().next().unwrap_or("");
                    let method = first_line.split_whitespace().next().unwrap_or("GET");
                    let range_hdr = req_s
                        .lines()
                        .find(|l| l.to_ascii_lowercase().starts_with("range:"))
                        .and_then(|l| l.split_once(':'))
                        .map(|(_, v)| v.trim().to_string());
                    let inm_hdr = req_s
                        .lines()
                        .find(|l| l.to_ascii_lowercase().starts_with("if-none-match:"))
                        .and_then(|l| l.split_once(':'))
                        .map(|(_, v)| v.trim().to_string());
                    let data = p.read().unwrap().clone();
                    let cur_etag = e.read().unwrap().clone();
                    if method == "HEAD" || inm_hdr.as_deref() == Some(cur_etag.as_str()) {
                        let status = if inm_hdr.as_deref() == Some(cur_etag.as_str()) {
                            "304 Not Modified"
                        } else {
                            "200 OK"
                        };
                        let hdr = format!(
                            "HTTP/1.1 {status}\r\nContent-Length: {}\r\nETag: {cur_etag}\r\nAccept-Ranges: bytes\r\n\r\n",
                            if status.starts_with("200") { data.len() } else { 0 }
                        );
                        let _ = sock.write_all(hdr.as_bytes()).await;
                        continue;
                    }
                    cnt.fetch_add(1, Ordering::SeqCst);
                    if let Some(r) = range_hdr.as_deref().and_then(|s| s.strip_prefix("bytes=")) {
                        let (a, b) = r.split_once('-').unwrap();
                        let total = data.len();
                        let (start, end) = if a.is_empty() {
                            let suf: usize = b.parse().unwrap();
                            (total.saturating_sub(suf), total.saturating_sub(1))
                        } else {
                            let s: usize = a.parse().unwrap();
                            let e_idx: usize = b.parse().unwrap_or(total - 1).min(total - 1);
                            (s, e_idx)
                        };
                        let slice = &data[start..=end];
                        let hdr = format!(
                            "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {start}-{end}/{total}\r\nETag: {cur_etag}\r\nAccept-Ranges: bytes\r\n\r\n",
                            slice.len()
                        );
                        let _ = sock.write_all(hdr.as_bytes()).await;
                        let _ = sock.write_all(slice).await;
                    } else {
                        let hdr = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nETag: {cur_etag}\r\nAccept-Ranges: bytes\r\n\r\n",
                            data.len()
                        );
                        let _ = sock.write_all(hdr.as_bytes()).await;
                        let _ = sock.write_all(&data).await;
                    }
                }
            });
        }
    });

    // Enable TileCache cleanly via Config or EngineBootConfig, and test 16-way concurrency!
    let _ = Config::global();
    let engine = Arc::new(TileEngine::with_store_and_tile_cache(
        Arc::new(cogzilla_io::CogStore::new(64 * 1024 * 1024)),
        16 * 1024 * 1024,
    ));
    let url = format!("http://{addr}/remote_ovr.tif");

    // Note: use z=10, x=512, y=511 (just NE of 0,0 inside [0, 0, 1, 1] degrees!)
    let mut handles = Vec::new();
    for _ in 0..16 {
        let eng = Arc::clone(&engine);
        let u = url.clone();
        handles.push(tokio::spawn(async move {
            get_bytes(
                &eng,
                &format!("/cog/tiles/WebMercatorQuad/10/512/511.png?url={u}&rescale=auto"),
            )
            .await
        }));
    }
    let mut first_etag = None;
    for h in handles {
        let (st, etag, body) = h.await.unwrap();
        assert_eq!(st, StatusCode::OK);
        assert!(!body.is_empty());
        assert!(etag.is_some());
        if first_etag.is_none() {
            first_etag = etag;
        } else {
            assert_eq!(etag, first_etag);
        }
    }

    // Warm tile cache hit + If-None-Match 304 must issue 0 Range GETs (inside TTL window)!
    let gets_after_cold = range_gets.load(Ordering::SeqCst);
    let req_warm = Request::builder()
        .method("GET")
        .uri(format!("/cog/tiles/WebMercatorQuad/10/512/511.png?url={url}&rescale=auto"))
        .header("if-none-match", first_etag.as_ref().unwrap().as_str())
        .body(Full::new(Bytes::new()))
        .unwrap();
    let resp_warm = handle_request(Arc::clone(&engine), req_warm).await.unwrap();
    assert_eq!(resp_warm.status(), StatusCode::NOT_MODIFIED);
    assert_eq!(
        range_gets.load(Ordering::SeqCst),
        gets_after_cold,
        "warm TileCache hit must incur ZERO upstream range requests"
    );

    // Replace upstream raster with doubled dynamic range + new ETag; flush caches cleanly -> new ETag!
    let ovr2 = u16_tile_bytes(32, 32, 1, |x, _, _| (x as u16) * 500 + 1000);
    let base2 = u16_tile_bytes(64, 64, 1, |x, _, _| ((x / 2) as u16) * 500 + 1000);
    let tif2 = dir.join("remote_ovr_v2.tif");
    write_tiled_geotiff_u16(&tif2, 64, 64, 64, 64, 1, &[base2], Some((32, 32, 32, 32, &[ovr2])), None);
    *payload_v1.write().unwrap() = std::fs::read(&tif2).unwrap();
    *etag_v.write().unwrap() = "\"v2\"".to_string();
    let _ = handle_request(
        Arc::clone(&engine),
        Request::builder().method("POST").uri("/admin/clear-cache").body(Full::new(Bytes::new())).unwrap(),
    )
    .await
    .unwrap();

    let (st_v2, etag_v2, _) = get_bytes(
        &engine,
        &format!("/cog/tiles/WebMercatorQuad/10/512/511.png?url={url}&rescale=auto"),
    )
    .await;
    assert_eq!(st_v2, StatusCode::OK);
    assert_ne!(etag_v2, first_etag, "ETag must change when resolved quantile range / validator changes");

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn rescale_auto_landsat_stac_and_zarr_end_to_end() {
    let engine = Arc::new(TileEngine::new(64 * 1024 * 1024));

    // Real Landsat uint16 COG + STAC item if fixtures are present.
    let lsat_b4 = fixture("landsat_c2_B4.tif");
    if lsat_b4.exists() {
        let u = lsat_b4.canonicalize().unwrap().to_string_lossy().to_string();
        let (st, _, png) = get_bytes(&engine, &format!("/cog/preview/64x64.png?url={u}&rescale=auto")).await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(&png[0..8], b"\x89PNG\r\n\x1a\n");

        // Unscale=true on Landsat C2 (scale/offset folded into rescale bounds)
        let (st_u, _, png_u) = get_bytes(
            &engine,
            &format!("/cog/preview/64x64.png?url={u}&rescale=auto&unscale=true"),
        )
        .await;
        assert_eq!(st_u, StatusCode::OK);
        assert_eq!(&png_u[0..8], b"\x89PNG\r\n\x1a\n");
    }

    let stac_item = fixture("landsat_c2_stac.json");
    if stac_item.exists() {
        let u = stac_item.canonicalize().unwrap().to_string_lossy().to_string();
        let (st, _, png) = get_bytes(
            &engine,
            &format!("/stac/preview/64x64.png?url={u}&assets=red&assets=green&assets=blue&rescale=auto"),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(&png[0..8], b"\x89PNG\r\n\x1a\n");

        let (st_ex, _, png_ex) = get_bytes(
            &engine,
            &format!("/stac/preview/64x64.png?url={u}&assets=red&assets=green&expression=(red-green)/(red%2Bgreen)&rescale=auto&colormap_name=rdylgn"),
        )
        .await;
        assert_eq!(st_ex, StatusCode::OK);
        assert_eq!(&png_ex[0..8], b"\x89PNG\r\n\x1a\n");
    }

    // Overview-less struct_512tiles_no_ovr.tif if present.
    let no_ovr = fixture("oracle_extra/struct_512tiles_no_ovr.tif");
    if no_ovr.exists() {
        let u = no_ovr.canonicalize().unwrap().to_string_lossy().to_string();
        let (st, _, png) = get_bytes(&engine, &format!("/cog/preview/64x64.png?url={u}&rescale=auto")).await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(&png[0..8], b"\x89PNG\r\n\x1a\n");
    }

    // Zarr multiscale-less v2 store with 64 chunks (> 16) -> strided sample + 400 DEM guard.
    let zarr_dir = temp_dir("zarr").join("flat.zarr");
    std::fs::create_dir_all(zarr_dir.join("temp")).unwrap();
    std::fs::create_dir_all(zarr_dir.join("y")).unwrap();
    std::fs::create_dir_all(zarr_dir.join("x")).unwrap();
    std::fs::write(
        zarr_dir.join(".zgroup"),
        r#"{"zarr_format":2}"#,
    )
    .unwrap();
    std::fs::write(
        zarr_dir.join("temp/.zarray"),
        r#"{"chunks":[8,8],"compressor":null,"dtype":"<f4","fill_value":"NaN","filters":null,"order":"C","shape":[64,64],"zarr_format":2}"#,
    )
    .unwrap();
    std::fs::write(
        zarr_dir.join("temp/.zattrs"),
        r#"{"_ARRAY_DIMENSIONS":["y","x"]}"#,
    )
    .unwrap();
    std::fs::write(
        zarr_dir.join("y/.zarray"),
        r#"{"chunks":[64],"compressor":null,"dtype":"<f8","fill_value":0.0,"filters":null,"order":"C","shape":[64],"zarr_format":2}"#,
    )
    .unwrap();
    std::fs::write(zarr_dir.join("y/.zattrs"), r#"{"_ARRAY_DIMENSIONS":["y"]}"#).unwrap();
    let y_bytes: Vec<u8> = (0..64)
        .flat_map(|i| (1.0 - (i as f64 + 0.5) / 64.0).to_le_bytes())
        .collect();
    std::fs::write(zarr_dir.join("y/0"), &y_bytes).unwrap();
    std::fs::write(
        zarr_dir.join("x/.zarray"),
        r#"{"chunks":[64],"compressor":null,"dtype":"<f8","fill_value":0.0,"filters":null,"order":"C","shape":[64],"zarr_format":2}"#,
    )
    .unwrap();
    std::fs::write(zarr_dir.join("x/.zattrs"), r#"{"_ARRAY_DIMENSIONS":["x"]}"#).unwrap();
    let x_bytes: Vec<u8> = (0..64)
        .flat_map(|i| ((i as f64 + 0.5) / 64.0).to_le_bytes())
        .collect();
    std::fs::write(zarr_dir.join("x/0"), &x_bytes).unwrap();
    for cy in 0..8 {
        for cx in 0..8 {
            let chunk: Vec<u8> = (0..64)
                .flat_map(|idx| (250.0f32 + ((cy * 8 + cx) as f32) + (idx as f32) * 0.25).to_le_bytes())
                .collect();
            std::fs::write(zarr_dir.join(format!("temp/{cy}.{cx}")), &chunk).unwrap();
        }
    }
    let zu = zarr_dir.to_string_lossy();
    let (st_z, etag_z, png_z) = get_bytes(
        &engine,
        &format!("/zarr/preview/32x32.png?url={zu}&variable=temp&rescale=auto&colormap_name=viridis"),
    )
    .await;
    assert_eq!(st_z, StatusCode::OK);
    assert_eq!(&png_z[0..8], b"\x89PNG\r\n\x1a\n");
    assert!(etag_z.is_some());

    let (st_z_dem, _, _) = get_bytes(
        &engine,
        &format!("/zarr/preview/32x32.png?url={zu}&variable=temp&algorithm=hillshade&rescale=auto"),
    )
    .await;
    assert_eq!(st_z_dem, StatusCode::BAD_REQUEST);

    let _ = std::fs::remove_dir_all(zarr_dir.parent().unwrap());
}
