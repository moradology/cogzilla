//! Integration & specification tests for #730 (`rescale=auto` & `rescale=p<lo>,p<hi>`).

use crate::common;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use common::{
    GeoTiffBuilder, TempDir, decode_png_rgba, get, get_hdrs, send, test_engine,
    write_stac_item_json,
};

use cogzilla_server::TileEngine;
use cogzilla_server::config::Config;
use hyper::StatusCode;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

type OverviewTilesSpec<'a> = (u32, u32, u32, u32, &'a [Vec<u8>]);

struct TiledU16Spec<'a> {
    width: u32,
    height: u32,
    tile_w: u32,
    tile_h: u32,
    spp: u16,
    base_tiles: &'a [Vec<u8>],
    ovr_tiles: Option<OverviewTilesSpec<'a>>,
    nodata_str: Option<&'a str>,
}

/// Write a minimal valid uncompressed tiled BigTIFF/Classic GeoTIFF with optional 2x overview IFD,
/// WGS84 EPSG:4326 tags covering `[0, 0, 1, 1]`, optional `GDAL_NODATA` / `GDAL_METADATA` scale.
fn write_tiled_geotiff_u16(path: &Path, spec: &TiledU16Spec<'_>) {
    let TiledU16Spec {
        width,
        height,
        tile_w,
        tile_h,
        spp,
        base_tiles,
        ovr_tiles,
        nodata_str,
    } = *spec;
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

#[tokio::test]
async fn rescale_auto_per_band_rgb_matches_explicit_percentiles_and_inverts() {
    let dir = TempDir::new("730_rgb");
    let tif = dir.join("rgb_u16_ovr.tif");
    // 3 bands with vastly different dynamic ranges: b1: 100..200, b2: 1000..2000, b3: 10000..20000
    let band_val = |t: u16, b: u16| match b { 0 => 100 + t, 1 => 1000 + t * 10, _ => 10_000 + t * 100 };
    let ovr_tile = u16_tile_bytes(32, 32, 3, |x, _y, b| band_val((x as u16) * 3, b));
    let base_tile = u16_tile_bytes(64, 64, 3, |x, _y, b| band_val(((x / 2) as u16) * 3, b));
    write_tiled_geotiff_u16(&tif, &TiledU16Spec { width: 64, height: 64, tile_w: 64, tile_h: 64, spp: 3, base_tiles: &[base_tile], ovr_tiles: Some((32, 32, 32, 32, &[ovr_tile])), nodata_str: None });

    let engine = test_engine();
    let u = tif.to_string_lossy();

    let r_auto = get(&engine, &format!("/cog/preview/32x32.png?url={u}&rescale=auto&resampling=nearest")).await;
    let r_p = get(&engine, &format!("/cog/preview/32x32.png?url={u}&rescale=p2,p98&resampling=nearest")).await;
    assert_eq!((r_auto.status, r_p.status), (StatusCode::OK, StatusCode::OK));
    assert_eq!(r_auto.body, r_p.body, "rescale=auto must equal rescale=p2,p98");

    // Verify independent per-band stretch (left column near 0, right column near 255 in ALL 3 channels).
    let (w, h, rgba) = decode_png_rgba(&r_auto.body);
    assert_eq!((w, h), (32, 32));
    let (left, right) = (&rgba[0..4], &rgba[31 * 4..31 * 4 + 4]);
    assert!(left[0] <= 10 && left[1] <= 10 && left[2] <= 10, "left={left:?}");
    assert!(right[0] >= 245 && right[1] >= 245 && right[2] >= 245, "right={right:?}");

    // Inverted p98,p2 swaps bright and dark ends cleanly.
    let r_inv = get(&engine, &format!("/cog/preview/32x32.png?url={u}&rescale=p98,p2&resampling=nearest")).await;
    assert_eq!(r_inv.status, StatusCode::OK);
    let (_, _, rgba_inv) = decode_png_rgba(&r_inv.body);
    assert!(rgba_inv[0] >= 245 && rgba_inv[31 * 4] <= 10);

    // .npy with rescale=auto stretches float pixels into |u1 bytes!
    let r_npy = get(&engine, &format!("/cog/preview/32x32.npy?url={u}&rescale=auto&resampling=nearest&return_mask=false")).await;
    assert_eq!(r_npy.status, StatusCode::OK);
    let nl = r_npy.body.iter().position(|&b| b == b'\n').unwrap() + 1;
    let hdr = std::str::from_utf8(&r_npy.body[10..nl]).unwrap();
    assert!(hdr.contains("|u1"), "expected uint8 .npy for rescaled output, got {hdr}");
}

#[tokio::test]
async fn rescale_auto_all_nodata_and_unscale_and_error_guards() {
    let dir = TempDir::new("730_edge");

    // 1. All-nodata raster falls back gracefully (200 transparent PNG, never 400/500).
    let tif_nd = dir.join("all_nodata.tif");
    write_tiled_geotiff_u16(&tif_nd, &TiledU16Spec { width: 16, height: 16, tile_w: 16, tile_h: 16, spp: 1, base_tiles: &[u16_tile_bytes(16, 16, 1, |_, _, _| 65535)], ovr_tiles: None, nodata_str: Some("65535") });

    let engine = test_engine();
    let r = get(&engine, &format!("/cog/preview/16x16.png?url={}&rescale=auto", tif_nd.display())).await;
    assert_eq!(r.status, StatusCode::OK);
    let (_, _, rgba) = decode_png_rgba(&r.body);
    assert!(rgba.chunks_exact(4).all(|px| px[3] == 0), "all-nodata must remain transparent");

    // 2. Overview-less 8x8=64-tile TIFF uses strided sampling (<= 16 blocks), NOT all 64 blocks!
    let tif_no_ovr = dir.join("no_ovr_64tiles.tif");
    let tiles64: Vec<Vec<u8>> = (0..8u32)
        .flat_map(|ty| (0..8u32).map(move |tx| u16_tile_bytes(16, 16, 1, |x, _, _| ((ty * 8 + tx) * 100) as u16 + x as u16 * 5)))
        .collect();
    write_tiled_geotiff_u16(&tif_no_ovr, &TiledU16Spec { width: 128, height: 128, tile_w: 16, tile_h: 16, spp: 1, base_tiles: &tiles64, ovr_tiles: None, nodata_str: None });
    let opened = engine.store.open_uri(&tif_no_ovr.to_string_lossy()).await.unwrap();
    let sample = engine.store.sample_coarse_blocks(&opened, &[1], 16, true).await.unwrap();
    assert!(sample.tile_coords.len() <= 16, "sampled {} blocks (> 16)", sample.tile_coords.len());
    let r_no = get(&engine, &format!("/cog/preview/32x32.png?url={}&rescale=auto", tif_no_ovr.display())).await;
    assert_eq!(r_no.status, StatusCode::OK);
    assert!(!r_no.body.is_empty());

    // 3. Reject 400/422 on DEM algorithms, invalid percentiles, and multi-scene mosaics.
    assert_eq!(get(&engine, &format!("/cog/preview/16x16.png?url={}&algorithm=hillshade&rescale=auto", tif_no_ovr.display())).await.status, StatusCode::BAD_REQUEST);
    assert_eq!(get(&engine, &format!("/cog/preview/16x16.png?url={}&rescale=p2,p105", tif_no_ovr.display())).await.status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(get(&engine, "/mosaicjson/tiles/WebMercatorQuad/0/0/0.png?url=/nonexistent.json&rescale=auto").await.status, StatusCode::BAD_REQUEST);

    // 4. Landing page exposes Auto-stretch (rescale=auto) toggle.
    let r_root = get(&engine, "/").await;
    assert_eq!(r_root.status, StatusCode::OK);
    let html = std::str::from_utf8(&r_root.body).unwrap();
    assert!(html.contains("id=\"custom-auto\"") && html.contains("rescale=auto"));
}

#[tokio::test]
async fn singleflight_warm_cache_zero_rtt_and_etag_invalidation_on_remote_http() {
    let dir = TempDir::new("730_http_sf");
    let tif = dir.join("remote_ovr.tif");
    let ovr = u16_tile_bytes(32, 32, 1, |x, _, _| (x as u16) * 200);
    let base = u16_tile_bytes(64, 64, 1, |x, _, _| ((x / 2) as u16) * 200);
    write_tiled_geotiff_u16(&tif, &TiledU16Spec { width: 64, height: 64, tile_w: 64, tile_h: 64, spp: 1, base_tiles: &[base], ovr_tiles: Some((32, 32, 32, 32, &[ovr])), nodata_str: None });
    let payload_v1 = Arc::new(std::sync::RwLock::new(std::fs::read(&tif).unwrap()));
    let etag_v = Arc::new(std::sync::RwLock::new("\"v1\"".to_string()));
    let range_gets = Arc::new(AtomicUsize::new(0));

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (p_srv, e_srv, cnt_srv) = (Arc::clone(&payload_v1), Arc::clone(&etag_v), Arc::clone(&range_gets));

    tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = listener.accept().await else { break };
            let (p, e, cnt) = (Arc::clone(&p_srv), Arc::clone(&e_srv), Arc::clone(&cnt_srv));
            tokio::spawn(async move {
                let mut buf = [0u8; 4096];
                while let Ok(n) = sock.read(&mut buf).await {
                    if n == 0 { break; }
                    let req_s = String::from_utf8_lossy(&buf[..n]);
                    let method = req_s.lines().next().unwrap_or("").split_whitespace().next().unwrap_or("GET");
                    let hdr_val = |key: &str| {
                        req_s.lines().find(|l| l.to_ascii_lowercase().starts_with(key))
                            .and_then(|l| l.split_once(':')).map(|(_, v)| v.trim().to_string())
                    };
                    let (range_hdr, inm_hdr) = (hdr_val("range:"), hdr_val("if-none-match:"));
                    let data = p.read().unwrap().clone();
                    let cur_etag = e.read().unwrap().clone();
                    if method == "HEAD" || inm_hdr.as_deref() == Some(cur_etag.as_str()) {
                        let is_304 = inm_hdr.as_deref() == Some(cur_etag.as_str());
                        let (status, clen) = if is_304 { ("304 Not Modified", 0) } else { ("200 OK", data.len()) };
                        let hdr = format!("HTTP/1.1 {status}\r\nContent-Length: {clen}\r\nETag: {cur_etag}\r\nAccept-Ranges: bytes\r\n\r\n");
                        let _ = sock.write_all(hdr.as_bytes()).await;
                        continue;
                    }
                    cnt.fetch_add(1, Ordering::SeqCst);
                    if let Some(r) = range_hdr.as_deref().and_then(|s| s.strip_prefix("bytes=")) {
                        let (a, b) = r.split_once('-').unwrap();
                        let total = data.len();
                        let (start, end) = if a.is_empty() {
                            (total.saturating_sub(b.parse::<usize>().unwrap()), total.saturating_sub(1))
                        } else {
                            (a.parse().unwrap(), b.parse().unwrap_or(total - 1).min(total - 1))
                        };
                        let slice = &data[start..=end];
                        let hdr = format!("HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {start}-{end}/{total}\r\nETag: {cur_etag}\r\nAccept-Ranges: bytes\r\n\r\n", slice.len());
                        let _ = sock.write_all(hdr.as_bytes()).await;
                        let _ = sock.write_all(slice).await;
                    } else {
                        let hdr = format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nETag: {cur_etag}\r\nAccept-Ranges: bytes\r\n\r\n", data.len());
                        let _ = sock.write_all(hdr.as_bytes()).await;
                        let _ = sock.write_all(&data).await;
                    }
                }
            });
        }
    });

    let _ = Config::global();
    let engine = Arc::new(TileEngine::with_store_and_tile_cache(
        Arc::new(cogzilla_io::CogStore::new(64 * 1024 * 1024)),
        16 * 1024 * 1024,
    ));
    let url = format!("http://{addr}/remote_ovr.tif");
    let tile_uri = format!("/cog/tiles/WebMercatorQuad/10/512/511.png?url={url}&rescale=auto");

    let handles: Vec<_> = (0..16)
        .map(|_| {
            let (eng, uri) = (Arc::clone(&engine), tile_uri.clone());
            tokio::spawn(async move { get(&eng, &uri).await })
        })
        .collect();
    let mut first_etag: Option<String> = None;
    for h in handles {
        let r = h.await.unwrap();
        assert_eq!(r.status, StatusCode::OK);
        assert!(!r.body.is_empty());
        let et = r.etag().map(str::to_string);
        assert!(et.is_some());
        if first_etag.is_none() {
            first_etag = et;
        } else {
            assert_eq!(et, first_etag);
        }
    }

    // Warm tile cache hit + If-None-Match 304 must issue 0 Range GETs (inside TTL window)!
    let gets_after_cold = range_gets.load(Ordering::SeqCst);
    let r_warm = get_hdrs(&engine, &tile_uri, &[("if-none-match", first_etag.as_deref().unwrap())]).await;
    assert_eq!(r_warm.status, StatusCode::NOT_MODIFIED);
    assert_eq!(range_gets.load(Ordering::SeqCst), gets_after_cold, "warm TileCache hit must incur ZERO upstream range requests");

    // Replace upstream raster with doubled dynamic range + new ETag; flush caches cleanly -> new ETag!
    let ovr2 = u16_tile_bytes(32, 32, 1, |x, _, _| (x as u16) * 500 + 1000);
    let base2 = u16_tile_bytes(64, 64, 1, |x, _, _| ((x / 2) as u16) * 500 + 1000);
    let tif2 = dir.join("remote_ovr_v2.tif");
    write_tiled_geotiff_u16(&tif2, &TiledU16Spec { width: 64, height: 64, tile_w: 64, tile_h: 64, spp: 1, base_tiles: &[base2], ovr_tiles: Some((32, 32, 32, 32, &[ovr2])), nodata_str: None });
    *payload_v1.write().unwrap() = std::fs::read(&tif2).unwrap();
    *etag_v.write().unwrap() = "\"v2\"".to_string();
    let _ = send(&engine, "POST", "/admin/clear-cache", &[], None).await;

    let r_v2 = get(&engine, &tile_uri).await;
    assert_eq!(r_v2.status, StatusCode::OK);
    assert_ne!(r_v2.etag().map(str::to_string), first_etag, "ETag must change when resolved quantile range / validator changes");
}

#[tokio::test]
async fn rescale_auto_landsat_stac_and_zarr_end_to_end() {
    let engine = test_engine();
    let tmp = TempDir::new("730_e2e");
    let assert_png_ok = |r: common::TestResp| {
        assert_eq!(r.status, StatusCode::OK);
        assert_eq!(&r.body[0..8], b"\x89PNG\r\n\x1a\n");
    };

    // 1. Single-band uint16 COG with GDAL scale/offset metadata (rescale=auto & unscale=true)
    let lsat_b4 = tmp.join("synth_b4.tif");
    let b4_px: Vec<u16> = (0..64 * 64).map(|i| 7000 + ((i % 64) * 150 + (i / 64) * 40) as u16).collect();
    GeoTiffBuilder::new(64, 64)
        .geo_4326_bbox([0.0, 0.0, 1.0, 1.0])
        .gdal_metadata(r#"<GDALMetadata><Item name="SCALE" sample="0" role="scale">0.0001</Item><Item name="OFFSET" sample="0" role="offset">-0.1</Item></GDALMetadata>"#)
        .pixels_u16(&b4_px)
        .write(&lsat_b4);
    let u = lsat_b4.to_string_lossy().to_string();
    assert_png_ok(get(&engine, &format!("/cog/preview/64x64.png?url={u}&rescale=auto")).await);
    assert_png_ok(get(&engine, &format!("/cog/preview/64x64.png?url={u}&rescale=auto&unscale=true")).await);

    // 2. Multi-asset STAC item (RGB + normalized difference expression with rescale=auto)
    let (r_tif, g_tif, b_tif) = (tmp.join("stac_r.tif"), tmp.join("stac_g.tif"), tmp.join("stac_b.tif"));
    let mk_band = |p: &Path, base: u16, step: u16| {
        let px: Vec<u16> = (0..64 * 64).map(|i| base + ((i % 64) as u16) * step).collect();
        GeoTiffBuilder::new(64, 64).geo_4326_bbox([0.0, 0.0, 1.0, 1.0]).pixels_u16(&px).write(p);
    };
    mk_band(&r_tif, 8000, 120);
    mk_band(&g_tif, 6000, 90);
    mk_band(&b_tif, 5000, 70);
    let stac_item = tmp.join("synth_stac.json");
    write_stac_item_json(&stac_item, "synth-730", [0.0, 0.0, 1.0, 1.0], &[("red", &r_tif), ("green", &g_tif), ("blue", &b_tif)]);
    let u = stac_item.to_string_lossy().to_string();
    assert_png_ok(get(&engine, &format!("/stac/preview/64x64.png?url={u}&assets=red&assets=green&assets=blue&rescale=auto")).await);
    assert_png_ok(get(&engine, &format!("/stac/preview/64x64.png?url={u}&assets=red&assets=green&expression=(red-green)/(red%2Bgreen)&rescale=auto&colormap_name=rdylgn")).await);

    // 3. Overview-less multi-tile COG (16x16 = 256 tiles, no overview IFD)
    let no_ovr = tmp.join("struct_no_ovr.tif");
    let tiles256: Vec<Vec<u8>> = (0..16u32)
        .flat_map(|ty| (0..16u32).map(move |tx| u16_tile_bytes(16, 16, 1, |x, _, _| ((ty * 16 + tx) * 40 + x * 5) as u16)))
        .collect();
    write_tiled_geotiff_u16(&no_ovr, &TiledU16Spec { width: 256, height: 256, tile_w: 16, tile_h: 16, spp: 1, base_tiles: &tiles256, ovr_tiles: None, nodata_str: None });
    let u = no_ovr.to_string_lossy().to_string();
    assert_png_ok(get(&engine, &format!("/cog/preview/64x64.png?url={u}&rescale=auto")).await);

    // Zarr multiscale-less v2 store with 64 chunks (> 16) -> strided sample + 400 DEM guard.
    let zarr_dir = tmp.join("flat.zarr");
    for sub in ["temp", "y", "x"] {
        std::fs::create_dir_all(zarr_dir.join(sub)).unwrap();
    }
    std::fs::write(zarr_dir.join(".zgroup"), r#"{"zarr_format":2}"#).unwrap();
    std::fs::write(zarr_dir.join("temp/.zarray"), r#"{"chunks":[8,8],"compressor":null,"dtype":"<f4","fill_value":"NaN","filters":null,"order":"C","shape":[64,64],"zarr_format":2}"#).unwrap();
    std::fs::write(zarr_dir.join("temp/.zattrs"), r#"{"_ARRAY_DIMENSIONS":["y","x"]}"#).unwrap();
    for (ax, bytes) in [
        ("y", (0..64).flat_map(|i| (1.0 - (i as f64 + 0.5) / 64.0).to_le_bytes()).collect::<Vec<u8>>()),
        ("x", (0..64).flat_map(|i| ((i as f64 + 0.5) / 64.0).to_le_bytes()).collect::<Vec<u8>>()),
    ] {
        std::fs::write(zarr_dir.join(format!("{ax}/.zarray")), r#"{"chunks":[64],"compressor":null,"dtype":"<f8","fill_value":0.0,"filters":null,"order":"C","shape":[64],"zarr_format":2}"#).unwrap();
        std::fs::write(zarr_dir.join(format!("{ax}/.zattrs")), format!(r#"{{"_ARRAY_DIMENSIONS":["{ax}"]}}"#)).unwrap();
        std::fs::write(zarr_dir.join(format!("{ax}/0")), &bytes).unwrap();
    }
    for cy in 0..8 {
        for cx in 0..8 {
            let chunk: Vec<u8> = (0..64).flat_map(|idx| (250.0f32 + ((cy * 8 + cx) as f32) + (idx as f32) * 0.25).to_le_bytes()).collect();
            std::fs::write(zarr_dir.join(format!("temp/{cy}.{cx}")), &chunk).unwrap();
        }
    }
    let zu = zarr_dir.to_string_lossy();
    let r_z = get(&engine, &format!("/zarr/preview/32x32.png?url={zu}&variable=temp&rescale=auto&colormap_name=viridis")).await;
    assert!(r_z.etag().is_some());
    assert_png_ok(r_z);
    assert_eq!(get(&engine, &format!("/zarr/preview/32x32.png?url={zu}&variable=temp&algorithm=hillshade&rescale=auto")).await.status, StatusCode::BAD_REQUEST);
}
