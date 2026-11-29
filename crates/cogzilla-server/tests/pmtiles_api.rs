//! Integration tests for `/pmtiles/*` cloud-native Raster & Terrain PMTiles v3 routes (#718).

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bytes::Bytes;
use cogzilla_codec::{
    AlignedF32Slab, BandData, BlockStats, DecodedBand, ImageFormatHint, TerrainEncoding,
    decode_image, decode_terrain_tile,
};
use cogzilla_kernel::jpeg_fast::encode_jpeg_rgba;
use cogzilla_kernel::png_fast::encode_filtered_png;
use cogzilla_kernel::webp_fast::encode_webp_rgba;
use cogzilla_kernel::{
    BandSource, ColormapName, OutputFormat, ResampleMode, SingleBandStyle, encode_terrain_rgb,
    encode_terrarium_rgb, render_dem_algorithm, render_terrain_tile,
};
use cogzilla_pmtiles::{Compression, PmTilesBuilder, TileType};
use cogzilla_proj::{CoordPlan, TileCoord, tile_bounds_3857};
use cogzilla_raster::DemAlgorithm;
use cogzilla_server::engine::TileEngine;
use cogzilla_server::http::handle_request;
use http_body_util::{BodyExt, Full};
use hyper::{Request, Response, StatusCode};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::sync::RwLock;

/// Serializes any test calling `POST /admin/clear-cache` against parallel tests that
/// measure warm/cold HTTP request counts.
static CACHE_GUARD: tokio::sync::RwLock<()> = tokio::sync::RwLock::const_new(());

#[derive(Clone)]
struct MockFile {
    data: Vec<u8>,
    etag: String,
}

#[derive(Default)]
struct MockRangeStats {
    get_requests: AtomicU64,
    head_requests: AtomicU64,
    bytes_sent: AtomicU64,
    requests: tokio::sync::Mutex<Vec<(String, String, Option<(u64, u64)>)>>,
}

impl MockRangeStats {
    async fn reset(&self) {
        self.get_requests.store(0, Ordering::SeqCst);
        self.head_requests.store(0, Ordering::SeqCst);
        self.bytes_sent.store(0, Ordering::SeqCst);
        self.requests.lock().await.clear();
    }
}

struct MockHttpRangeServer {
    base_url: String,
    files: Arc<RwLock<HashMap<String, MockFile>>>,
    stats: Arc<MockRangeStats>,
}

impl MockHttpRangeServer {
    async fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let files: Arc<RwLock<HashMap<String, MockFile>>> = Arc::new(RwLock::new(HashMap::new()));
        let stats = Arc::new(MockRangeStats::default());

        let f_clone = Arc::clone(&files);
        let s_clone = Arc::clone(&stats);
        tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let files = Arc::clone(&f_clone);
                let stats = Arc::clone(&s_clone);
                tokio::spawn(async move {
                    let mut pending = Vec::new();
                    loop {
                        let end = loop {
                            if let Some(at) = pending.windows(4).position(|w| w == b"\r\n\r\n") {
                                break at + 4;
                            }
                            let mut chunk = [0u8; 4096];
                            match stream.read(&mut chunk).await {
                                Ok(n) if n > 0 => pending.extend_from_slice(&chunk[..n]),
                                _ => return,
                            }
                        };
                        let head = String::from_utf8_lossy(&pending[..end]).into_owned();
                        pending.drain(..end);

                        let mut lines = head.lines();
                        let req_line = lines.next().unwrap_or("");
                        let mut parts = req_line.split_whitespace();
                        let method = parts.next().unwrap_or("GET").to_string();
                        let raw_path = parts.next().unwrap_or("/");
                        let path = raw_path.split('?').next().unwrap_or("/").to_string();

                        let mut range_hdr: Option<String> = None;
                        let mut if_range_hdr: Option<String> = None;
                        let mut if_none_match_hdr: Option<String> = None;
                        for line in lines {
                            if let Some((k, v)) = line.split_once(':') {
                                let kl = k.trim().to_ascii_lowercase();
                                let vt = v.trim().to_string();
                                match kl.as_str() {
                                    "range" => range_hdr = Some(vt),
                                    "if-range" => if_range_hdr = Some(vt),
                                    "if-none-match" => if_none_match_hdr = Some(vt),
                                    _ => {}
                                }
                            }
                        }

                        if method == "HEAD" {
                            stats.head_requests.fetch_add(1, Ordering::SeqCst);
                        } else {
                            stats.get_requests.fetch_add(1, Ordering::SeqCst);
                        }

                        let guard = files.read().await;
                        let Some(entry) = guard.get(&path).cloned() else {
                            stats.requests.lock().await.push((method, path, None));
                            let resp = b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: keep-alive\r\n\r\n";
                            if stream.write_all(resp).await.is_err() {
                                return;
                            }
                            continue;
                        };
                        drop(guard);

                        if method == "GET"
                            && let Some(ref inm) = if_none_match_hdr
                            && inm.trim() == entry.etag
                        {
                            stats.requests.lock().await.push((method, path, None));
                            let hdr = format!(
                                "HTTP/1.1 304 Not Modified\r\nETag: {}\r\nContent-Length: 0\r\nConnection: keep-alive\r\n\r\n",
                                entry.etag
                            );
                            if stream.write_all(hdr.as_bytes()).await.is_err() {
                                return;
                            }
                            continue;
                        }

                        let total = entry.data.len() as u64;
                        let parsed_range = range_hdr.as_deref().and_then(|r| {
                            let spec = r.strip_prefix("bytes=")?;
                            let (a, b) = spec.split_once('-')?;
                            let start = a.parse::<u64>().ok()?;
                            let end = if b.is_empty() {
                                total.saturating_sub(1)
                            } else {
                                b.parse::<u64>().ok()?.min(total.saturating_sub(1))
                            };
                            (start <= end && start < total).then_some((start, end))
                        });

                        let if_range_mismatch = if_range_hdr
                            .as_deref()
                            .is_some_and(|ir| ir.trim() != entry.etag);

                        if method == "HEAD" {
                            stats.requests.lock().await.push((method, path, None));
                            let hdr = format!(
                                "HTTP/1.1 200 OK\r\nContent-Length: {total}\r\nAccept-Ranges: bytes\r\nETag: {}\r\nConnection: keep-alive\r\n\r\n",
                                entry.etag
                            );
                            if stream.write_all(hdr.as_bytes()).await.is_err() {
                                return;
                            }
                            continue;
                        }

                        if let Some((start, end)) = parsed_range
                            && !if_range_mismatch
                        {
                            stats
                                .requests
                                .lock()
                                .await
                                .push((method, path, Some((start, end))));
                            let slice = &entry.data[start as usize..=end as usize];
                            stats
                                .bytes_sent
                                .fetch_add(slice.len() as u64, Ordering::SeqCst);
                            let hdr = format!(
                                "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {start}-{end}/{total}\r\nContent-Length: {}\r\nAccept-Ranges: bytes\r\nETag: {}\r\nConnection: keep-alive\r\n\r\n",
                                slice.len(),
                                entry.etag
                            );
                            if stream.write_all(hdr.as_bytes()).await.is_err()
                                || stream.write_all(slice).await.is_err()
                            {
                                return;
                            }
                        } else if range_hdr.is_some() && !if_range_mismatch && total > 0 {
                            stats.requests.lock().await.push((method, path, None));
                            let hdr = format!(
                                "HTTP/1.1 416 Range Not Satisfiable\r\nContent-Range: bytes */{total}\r\nContent-Length: 0\r\nETag: {}\r\nConnection: keep-alive\r\n\r\n",
                                entry.etag
                            );
                            if stream.write_all(hdr.as_bytes()).await.is_err() {
                                return;
                            }
                        } else {
                            stats.requests.lock().await.push((method, path, None));
                            stats.bytes_sent.fetch_add(total, Ordering::SeqCst);
                            let hdr = format!(
                                "HTTP/1.1 200 OK\r\nContent-Length: {total}\r\nAccept-Ranges: bytes\r\nETag: {}\r\nConnection: keep-alive\r\n\r\n",
                                entry.etag
                            );
                            if stream.write_all(hdr.as_bytes()).await.is_err()
                                || stream.write_all(&entry.data).await.is_err()
                            {
                                return;
                            }
                        }
                    }
                });
            }
        });

        Self {
            base_url: format!("http://{addr}"),
            files,
            stats,
        }
    }

    async fn put(&self, path: &str, data: Vec<u8>, etag: &str) {
        self.files.write().await.insert(
            path.to_string(),
            MockFile {
                data,
                etag: etag.to_string(),
            },
        );
    }

    fn url(&self, path: &str) -> String {
        format!("{}{}", self.base_url, path)
    }
}

fn test_engine() -> Arc<TileEngine> {
    Arc::new(TileEngine::with_store_and_tile_cache(
        Arc::new(cogzilla_io::CogStore::new(64 * 1024 * 1024)),
        32 * 1024 * 1024,
    ))
}

async fn send_req_hdrs(
    engine: &Arc<TileEngine>,
    method: &str,
    uri: &str,
    headers: &[(&str, &str)],
) -> Response<Bytes> {
    let mut b = Request::builder().method(method).uri(uri);
    for &(k, v) in headers {
        b = b.header(k, v);
    }
    let req = b.body(Full::new(Bytes::new())).unwrap();
    let resp = handle_request(Arc::clone(engine), req).await.unwrap();
    let (parts, body) = resp.into_parts();
    let bytes = body.collect().await.unwrap().to_bytes();
    Response::from_parts(parts, bytes)
}

async fn send_req(
    engine: &Arc<TileEngine>,
    method: &str,
    uri: &str,
    if_none_match: Option<&str>,
) -> Response<Bytes> {
    match if_none_match {
        Some(inm) => send_req_hdrs(engine, method, uri, &[("If-None-Match", inm)]).await,
        None => send_req_hdrs(engine, method, uri, &[]).await,
    }
}

async fn get_json(engine: &Arc<TileEngine>, uri: &str) -> (StatusCode, Value) {
    let resp = send_req(engine, "GET", uri, None).await;
    let status = resp.status();
    let val = serde_json::from_slice(resp.body()).unwrap_or(Value::Null);
    (status, val)
}

fn make_png_rgb<F: Fn(u32, u32) -> [u8; 3]>(w: u32, h: u32, f: F) -> Vec<u8> {
    let stride = 1 + (w as usize) * 3;
    let mut raw = vec![0u8; (h as usize) * stride];
    for y in 0..h {
        let row = &mut raw[(y as usize) * stride..((y + 1) as usize) * stride];
        row[0] = 0;
        for x in 0..w {
            let rgb = f(x, y);
            let off = 1 + (x as usize) * 3;
            row[off..off + 3].copy_from_slice(&rgb);
        }
    }
    encode_filtered_png(w, h, 2, &raw).to_vec()
}

fn make_png_rgba<F: Fn(u32, u32) -> [u8; 4]>(w: u32, h: u32, f: F) -> Vec<u8> {
    let stride = 1 + (w as usize) * 4;
    let mut raw = vec![0u8; (h as usize) * stride];
    for y in 0..h {
        let row = &mut raw[(y as usize) * stride..((y + 1) as usize) * stride];
        row[0] = 0;
        for x in 0..w {
            let rgba = f(x, y);
            let off = 1 + (x as usize) * 4;
            row[off..off + 4].copy_from_slice(&rgba);
        }
    }
    encode_filtered_png(w, h, 6, &raw).to_vec()
}

fn to_rgba(img: &cogzilla_codec::DecodedImage) -> Vec<u8> {
    let n = (img.width as usize) * (img.height as usize);
    let mut out = vec![0u8; n * 4];
    match img.channels {
        1 => {
            for i in 0..n {
                let v = img.pixels[i];
                out[i * 4..i * 4 + 4].copy_from_slice(&[v, v, v, 255]);
            }
        }
        2 => {
            for i in 0..n {
                let v = img.pixels[i * 2];
                let a = img.pixels[i * 2 + 1];
                out[i * 4..i * 4 + 4].copy_from_slice(&[v, v, v, a]);
            }
        }
        3 => {
            for i in 0..n {
                out[i * 4..i * 4 + 3].copy_from_slice(&img.pixels[i * 3..i * 3 + 3]);
                out[i * 4 + 3] = 255;
            }
        }
        _ => out.copy_from_slice(&img.pixels),
    }
    out
}

fn make_rgba_buf<F: Fn(u32, u32) -> [u8; 4]>(w: u32, h: u32, f: F) -> Vec<u8> {
    let mut rgba = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let px = f(x, y);
            let i = ((y * w + x) * 4) as usize;
            rgba[i..i + 4].copy_from_slice(&px);
        }
    }
    rgba
}

fn make_terrain_png<F: Fn(u32, u32) -> f32>(
    w: u32,
    h: u32,
    enc: TerrainEncoding,
    elev_fn: F,
) -> Vec<u8> {
    make_png_rgb(w, h, |x, y| {
        let elev = elev_fn(x, y);
        match enc {
            TerrainEncoding::Terrarium => encode_terrarium_rgb(elev),
            TerrainEncoding::TerrainRgb => encode_terrain_rgb(elev),
        }
    })
}

fn pixel_center_lonlat(z: u8, tx: u32, ty: u32, tw: u32, th: u32, px: u32, py: u32) -> (f64, f64) {
    let (min_x, min_y, max_x, max_y) = tile_bounds_3857(TileCoord { z, x: tx, y: ty });
    let mx = min_x + ((px as f64) + 0.5) / (tw as f64) * (max_x - min_x);
    let my = max_y - ((py as f64) + 0.5) / (th as f64) * (max_y - min_y);
    cogzilla_proj::mercator_to_lonlat_deg(mx, my)
}

#[tokio::test]
async fn pmtiles_speculative_open_zero_decode_passthrough_and_reencode() {
    let _g = CACHE_GUARD.read().await;
    let srv = MockHttpRangeServer::start().await;
    let engine = test_engine();

    // Build <16 KiB PNG, JPEG, WebP archives at z=2 containing (1,1) and (2,1) (leaving holes elsewhere in bbox).
    let png_tile = make_png_rgb(64, 64, |x, y| [(x * 3) as u8, (y * 3) as u8, 200]);
    let png_tile_2 = make_png_rgb(64, 64, |x, y| [20, (x * 2) as u8, (y * 2) as u8]);
    let mut b_png = PmTilesBuilder::new(TileType::Png).with_metadata(json!({
        "name": "small-png-demo",
        "attribution": "cogzilla test"
    }));
    b_png.add_tile(2, 1, 1, png_tile.clone()).unwrap();
    b_png.add_tile(2, 3, 1, png_tile_2).unwrap();
    let png_archive = b_png.build().unwrap();
    assert!(
        png_archive.len() < 16_384,
        "expected small archive < 16 KiB, got {}",
        png_archive.len()
    );
    srv.put("/small_png.pmtiles", png_archive, "\"v1-png\"").await;

    let rgba_src = make_rgba_buf(64, 64, |x, y| [(x * 4) as u8, (y * 4) as u8, 128, 255]);
    let jpg_tile = encode_jpeg_rgba(64, 64, &rgba_src, 92).to_vec();
    let mut b_jpg = PmTilesBuilder::new(TileType::Jpeg);
    b_jpg.add_tile(2, 1, 1, jpg_tile.clone()).unwrap();
    srv.put("/small_jpg.pmtiles", b_jpg.build().unwrap(), "\"v1-jpg\"").await;

    let webp_tile = encode_webp_rgba(64, 64, &rgba_src, Some(92.0)).to_vec();
    let mut b_webp = PmTilesBuilder::new(TileType::Webp);
    b_webp.add_tile(2, 1, 1, webp_tile.clone()).unwrap();
    srv.put("/small_webp.pmtiles", b_webp.build().unwrap(), "\"v1-webp\"").await;

    // 1. Cold open `/pmtiles/info` issues strictly 1 HTTP GET (speculative 0..16383)!
    srv.stats.reset().await;
    let png_url = srv.url("/small_png.pmtiles");
    let (st, info) = get_json(&engine, &format!("/pmtiles/info?url={png_url}")).await;
    assert_eq!(st, StatusCode::OK, "info failed: {info}");
    assert_eq!(info["tile_type"], "png");
    assert_eq!(info["minzoom"], 2);
    assert_eq!(info["maxzoom"], 2);
    assert_eq!(info["metadata"]["name"], "small-png-demo");
    assert_eq!(srv.stats.get_requests.load(Ordering::SeqCst), 1);
    assert_eq!(srv.stats.head_requests.load(Ordering::SeqCst), 0);

    // 2. Warm zero-decode pass-through PNG takes strictly 1 GET and returns exact bytes!
    srv.stats.reset().await;
    let r1 = send_req(&engine, "GET", &format!("/pmtiles/tiles/2/1/1.png?url={png_url}"), None).await;
    assert_eq!(r1.status(), StatusCode::OK);
    assert_eq!(r1.headers()["content-type"], "image/png");
    let etag1 = r1.headers()["etag"].to_str().unwrap().to_string();
    assert!(etag1.starts_with("W/\"cgz-"), "expected W/\"cgz-...\" ETag, got {etag1}");
    assert_eq!(r1.body().as_ref(), png_tile.as_slice(), "PNG pass-through must be byte-identical");
    assert_eq!(srv.stats.get_requests.load(Ordering::SeqCst), 1);

    // 3. ETag If-None-Match -> 304 Not Modified with empty body & zero upstream reads
    srv.stats.reset().await;
    let r_304 = send_req(
        &engine,
        "GET",
        &format!("/pmtiles/tiles/2/1/1.png?url={png_url}"),
        Some(&etag1),
    )
    .await;
    assert_eq!(r_304.status(), StatusCode::NOT_MODIFIED);
    assert!(r_304.body().is_empty());
    assert_eq!(srv.stats.get_requests.load(Ordering::SeqCst), 0);

    // 4. Explicit WebMercatorQuad + auto extension serves identical PNG
    let r_tms = send_req(
        &engine,
        "GET",
        &format!("/pmtiles/tiles/WebMercatorQuad/2/1/1?url={png_url}"),
        None,
    )
    .await;
    assert_eq!(r_tms.status(), StatusCode::OK);
    assert_eq!(r_tms.body().as_ref(), png_tile.as_slice());

    // 5. Sparse missing interior tile -> 204 No Content; outside zoom/bounds -> 404 Not Found
    let r_hole = send_req(&engine, "GET", &format!("/pmtiles/tiles/2/2/1.png?url={png_url}"), None).await;
    assert_eq!(r_hole.status(), StatusCode::NO_CONTENT);
    let r_zoom_oob = send_req(&engine, "GET", &format!("/pmtiles/tiles/1/0/0.png?url={png_url}"), None).await;
    assert_eq!(r_zoom_oob.status(), StatusCode::NOT_FOUND);
    let r_bounds_oob = send_req(&engine, "GET", &format!("/pmtiles/tiles/2/0/3.png?url={png_url}"), None).await;
    assert_eq!(r_bounds_oob.status(), StatusCode::NOT_FOUND);

    // 6. Format conversion `.webp` & `@2x` (64px * 2 = 128px) from TileType::Png
    let r_webp_conv = send_req(
        &engine,
        "GET",
        &format!("/pmtiles/tiles/2/1/1.webp?url={png_url}"),
        None,
    )
    .await;
    assert_eq!(r_webp_conv.status(), StatusCode::OK);
    assert_eq!(r_webp_conv.headers()["content-type"], "image/webp");
    assert_eq!(&r_webp_conv.body()[..4], b"RIFF");

    let r_2x = send_req(
        &engine,
        "GET",
        &format!("/pmtiles/tiles/2/1/1@2x.png?url={png_url}"),
        None,
    )
    .await;
    assert_eq!(r_2x.status(), StatusCode::OK);
    let dec_2x = decode_image(r_2x.body(), ImageFormatHint::Png).unwrap();
    assert_eq!((dec_2x.width, dec_2x.height), (128, 128));

    // 7. Byte-identical JPEG and WebP zero-decode pass-through
    let jpg_url = srv.url("/small_jpg.pmtiles");
    let r_j = send_req(&engine, "GET", &format!("/pmtiles/tiles/2/1/1?url={jpg_url}"), None).await;
    assert_eq!(r_j.status(), StatusCode::OK);
    assert_eq!(r_j.headers()["content-type"], "image/jpeg");
    assert_eq!(r_j.body().as_ref(), jpg_tile.as_slice());

    let webp_url = srv.url("/small_webp.pmtiles");
    let r_w = send_req(&engine, "GET", &format!("/pmtiles/tiles/2/1/1?url={webp_url}"), None).await;
    assert_eq!(r_w.status(), StatusCode::OK);
    assert_eq!(r_w.headers()["content-type"], "image/webp");
    assert_eq!(r_w.body().as_ref(), webp_tile.as_slice());

    // 8. Continuous semi-transparent alpha PNG is preserved non-binary when re-encoded (`@2x` / `.webp`)
    let semi_png = make_png_rgba(64, 64, |x, _| [200, 100, 50, ((x * 4) & 0xff) as u8]);
    let mut b_alpha = PmTilesBuilder::new(TileType::Png);
    b_alpha.add_tile(2, 1, 1, semi_png).unwrap();
    srv.put("/alpha.pmtiles", b_alpha.build().unwrap(), "\"v1-alpha\"").await;
    let alpha_url = srv.url("/alpha.pmtiles");
    let r_alpha = send_req(
        &engine,
        "GET",
        &format!("/pmtiles/tiles/2/1/1.png?url={alpha_url}&tilesize=128"),
        None,
    )
    .await;
    assert_eq!(r_alpha.status(), StatusCode::OK);
    let dec_a = decode_image(r_alpha.body(), ImageFormatHint::Png).unwrap();
    assert_eq!((dec_a.width, dec_a.height, dec_a.channels), (128, 128, 4));
    let mut mid_alphas = 0usize;
    for y in 0..dec_a.height {
        for x in 0..dec_a.width {
            let a = dec_a.pixels[((y * dec_a.width + x) * 4 + 3) as usize];
            if a > 0 && a < 255 {
                mid_alphas += 1;
            }
        }
    }
    assert!(
        mid_alphas > 100,
        "expected preserved continuous semi-transparent alpha pixels, got {mid_alphas}"
    );
}

#[tokio::test]
async fn pmtiles_leaf_directories_and_all_compressions() {
    let _g = CACHE_GUARD.read().await;
    let srv = MockHttpRangeServer::start().await;
    let engine = test_engine();

    for (name, internal, tile_comp) in [
        ("gzip", Compression::Gzip, Compression::Gzip),
        ("brotli", Compression::Brotli, Compression::Brotli),
        ("zstd", Compression::Zstd, Compression::Zstd),
    ] {
        let mut builder = PmTilesBuilder::new(TileType::Png)
            .with_internal_compression(internal)
            .with_tile_compression(tile_comp)
            .with_max_root_bytes(64)
            .with_deduplicate(false);

        let mut expected_a = Vec::new();
        let mut expected_b = Vec::new();
        // 220 distinct tiles at z=5 across x=4..=19, y=4..=18 forcing leaf directories.
        let mut count = 0u32;
        for ty in 4..19u32 {
            for tx in 4..19u32 {
                if count >= 220 {
                    break;
                }
                let png = make_png_rgb(16, 16, |px, py| {
                    [(tx * 11 + px) as u8, (ty * 13 + py) as u8, (count & 0xff) as u8]
                });
                if count == 10 {
                    expected_a = png.clone();
                } else if count == 11 {
                    expected_b = png.clone();
                }
                builder.add_tile(5, tx, ty, png).unwrap();
                count += 1;
            }
        }
        let archive = builder.build().unwrap();
        let path = format!("/leaf_{name}.pmtiles");
        srv.put(&path, archive, &format!("\"v1-{name}\"")).await;
        let url = srv.url(&path);

        srv.stats.reset().await;
        let (st, info) = get_json(&engine, &format!("/pmtiles/info?url={url}")).await;
        assert_eq!(st, StatusCode::OK, "leaf info failed ({name}): {info}");
        let open_gets = srv.stats.get_requests.load(Ordering::SeqCst);
        assert!(
            open_gets <= 2,
            "cold open on {name} leaf archive took {open_gets} GETs (expected <= 2)"
        );

        // Lookup tile #10 in leaf directory: at most 1 leaf dir GET + 1 tile GET.
        srv.stats.reset().await;
        let r1 = send_req(&engine, "GET", &format!("/pmtiles/tiles/5/14/4.png?url={url}"), None).await;
        assert_eq!(r1.status(), StatusCode::OK);
        assert_eq!(r1.body().as_ref(), expected_a.as_slice());
        let cold_tile_gets = srv.stats.get_requests.load(Ordering::SeqCst);
        assert!(
            cold_tile_gets <= 2,
            "cold leaf tile GET count {cold_tile_gets} exceeded 2 for {name}"
        );

        // Adjacent tile #11 in the same leaf directory takes only 1 GET (leaf dir is cached)!
        srv.stats.reset().await;
        let r2 = send_req(&engine, "GET", &format!("/pmtiles/tiles/5/15/4.png?url={url}"), None).await;
        assert_eq!(r2.status(), StatusCode::OK);
        assert_eq!(r2.body().as_ref(), expected_b.as_slice());
        assert_eq!(
            srv.stats.get_requests.load(Ordering::SeqCst),
            1,
            "warm leaf dir lookup for {name} should take strictly 1 tile GET"
        );
    }
}

#[tokio::test]
async fn pmtiles_mvt_serving_compression_tilejson_and_error_status_table() {
    let _g = CACHE_GUARD.read().await;
    let srv = MockHttpRangeServer::start().await;
    let engine = test_engine();

    // Build a realistic MVT 2.1 payload (>= 500 bytes so gzip/brotli HTTP negotiation triggers!)
    let mut layer = cogzilla_raster::MvtLayer::new("roads", 4096);
    for i in 0..40 {
        let y = 100.0 + (i as f64) * 90.0;
        layer.add_lines_clipped(
            Some((i + 1) as u64),
            &[vec![[50.0, y], [1200.0, y + 30.0], [3500.0, y + 10.0]]],
            64,
            &[
                ("class", cogzilla_raster::MvtValue::String("primary".into())),
                ("lanes", cogzilla_raster::MvtValue::Int(2 + (i % 3))),
            ],
        );
    }
    let mvt_payload = cogzilla_raster::encode_mvt_tile(&[layer]);
    assert!(mvt_payload.len() >= 500);

    let vector_layers = json!([
        {
            "id": "roads",
            "fields": { "class": "String", "lanes": "Number" },
            "minzoom": 0,
            "maxzoom": 2
        }
    ]);

    for (idx, comp) in [
        Compression::None,
        Compression::Gzip,
        Compression::Brotli,
        Compression::Zstd,
    ]
    .into_iter()
    .enumerate()
    {
        let mut b_mvt = PmTilesBuilder::new(TileType::Mvt)
            .with_tile_compression(comp)
            .with_metadata(json!({
                "name": format!("vec-{idx}"),
                "format": "pbf",
                "vector_layers": vector_layers,
            }));
        b_mvt.add_tile(1, 0, 0, mvt_payload.clone()).unwrap();
        b_mvt.add_tile(1, 1, 1, mvt_payload.clone()).unwrap();
        let path = format!("/vector_{idx}.pmtiles");
        srv.put(&path, b_mvt.build().unwrap(), &format!("\"mvt-{idx}\"")).await;
        let mvt_url = srv.url(&path);

        // 1. /pmtiles/info + /pmtiles/info.geojson + /pmtiles/bounds + /pmtiles/tilejson.json
        let (st_info, info) = get_json(&engine, &format!("/pmtiles/info?url={mvt_url}")).await;
        assert_eq!(st_info, StatusCode::OK);
        assert_eq!(info["tile_type"], "mvt");
        assert_eq!(info["vector_layers"], vector_layers);

        let (st_gj, gj) = get_json(&engine, &format!("/pmtiles/info.geojson?url={mvt_url}")).await;
        assert_eq!(st_gj, StatusCode::OK);
        assert_eq!(gj["properties"]["vector_layers"], vector_layers);

        let (st_tj, tj) = get_json(&engine, &format!("/pmtiles/tilejson.json?url={mvt_url}")).await;
        assert_eq!(st_tj, StatusCode::OK);
        assert_eq!(tj["vector_layers"], vector_layers);
        let tmpl = tj["tiles"][0].as_str().unwrap();
        assert!(
            tmpl.contains("/pmtiles/tiles/WebMercatorQuad/{z}/{x}/{y}.mvt"),
            "unexpected MVT TileJSON tile URL: {tmpl}"
        );

        // 2. Zero-decode tile serving under .mvt, .pbf, and bare URL + Accept-Encoding parity (NO double-gzip!)
        for tile_path in [
            format!("/pmtiles/tiles/1/0/0.mvt?url={mvt_url}"),
            format!("/pmtiles/tiles/1/0/0.pbf?url={mvt_url}"),
            format!("/pmtiles/tiles/WebMercatorQuad/1/0/0.mvt?url={mvt_url}"),
            format!("/pmtiles/tiles/1/0/0?url={mvt_url}"),
        ] {
            let r_id = send_req_hdrs(&engine, "GET", &tile_path, &[("Accept-Encoding", "identity")]).await;
            assert_eq!(r_id.status(), StatusCode::OK, "{tile_path} ({comp:?})");
            assert_eq!(
                r_id.headers().get("content-type").and_then(|v| v.to_str().ok()),
                Some("application/vnd.mapbox-vector-tile")
            );
            assert!(r_id.headers().get("content-encoding").is_none());
            assert_eq!(r_id.body().as_ref(), mvt_payload.as_slice());

            let r_gz = send_req_hdrs(&engine, "GET", &tile_path, &[("Accept-Encoding", "gzip")]).await;
            assert_eq!(r_gz.status(), StatusCode::OK);
            assert_eq!(
                r_gz.headers().get("content-encoding").and_then(|v| v.to_str().ok()),
                Some("gzip")
            );
            let dec_gz = cogzilla_codec::decompress_gzip_limited(r_gz.body(), 1024 * 1024).unwrap();
            assert_eq!(dec_gz, mvt_payload, "must not double-gzip on {comp:?}");

            let r_br = send_req_hdrs(&engine, "GET", &tile_path, &[("Accept-Encoding", "br")]).await;
            assert_eq!(r_br.status(), StatusCode::OK);
            assert_eq!(
                r_br.headers().get("content-encoding").and_then(|v| v.to_str().ok()),
                Some("br")
            );
            let dec_br = cogzilla_codec::decompress_brotli_limited(r_br.body(), 1024 * 1024).unwrap();
            assert_eq!(dec_br, mvt_payload, "must cleanly brotli-encode on {comp:?}");
        }

        // 3. ETag / 304 + 204 sparse holes + 404 out of zoom
        let r_ok = send_req(&engine, "GET", &format!("/pmtiles/tiles/1/0/0.mvt?url={mvt_url}"), None).await;
        let etag = r_ok.headers().get("etag").unwrap().to_str().unwrap().to_string();
        let r_304 = send_req(&engine, "GET", &format!("/pmtiles/tiles/1/0/0.mvt?url={mvt_url}"), Some(&etag)).await;
        assert_eq!(r_304.status(), StatusCode::NOT_MODIFIED);

        let r_hole = send_req(&engine, "GET", &format!("/pmtiles/tiles/1/1/0.mvt?url={mvt_url}"), None).await;
        assert_eq!(r_hole.status(), StatusCode::NO_CONTENT);

        let r_oob = send_req(&engine, "GET", &format!("/pmtiles/tiles/5/0/0.mvt?url={mvt_url}"), None).await;
        assert_eq!(r_oob.status(), StatusCode::NOT_FOUND);

        // 4. MVT-incompatible raster / point operations MUST return 400 Bad Request
        for bad_route in [
            format!("/pmtiles/point/0,0?url={mvt_url}"),
            format!("/pmtiles/tiles/1/0/0.mvt?url={mvt_url}&algorithm=hillshade"),
            format!("/pmtiles/tiles/1/0/0.png?url={mvt_url}"),
            format!("/pmtiles/tiles/1/0/0.mvt?url={mvt_url}&rescale=0,100"),
            format!("/pmtiles/tiles/1/0/0.mvt?url={mvt_url}&tilesize=512"),
        ] {
            let r_bad = send_req(&engine, "GET", &bad_route, None).await;
            assert_eq!(r_bad.status(), StatusCode::BAD_REQUEST, "expected 400 for {bad_route}");
        }
    }

    // Non-terrain raster PNG PMTiles errors
    let png = make_png_rgb(16, 16, |_, _| [10, 20, 30]);
    let mut b_png = PmTilesBuilder::new(TileType::Png);
    b_png.add_tile(1, 0, 0, png).unwrap();
    srv.put("/non_terrain.pmtiles", b_png.build().unwrap(), "\"nt1\"").await;
    let nt_url = srv.url("/non_terrain.pmtiles");

    assert_eq!(send_req(&engine, "GET", "/pmtiles/info", None).await.status(), StatusCode::BAD_REQUEST);
    assert_eq!(
        send_req(&engine, "GET", &format!("/pmtiles/info?url={nt_url}&terrain_encoding=bogus"), None)
            .await
            .status(),
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        send_req(
            &engine,
            "GET",
            &format!("/pmtiles/tiles/1/0/0.png?url={nt_url}&algorithm=hillshade"),
            None
        )
        .await
        .status(),
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        send_req(&engine, "GET", &format!("/pmtiles/point/-45,45?url={nt_url}"), None)
            .await
            .status(),
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        send_req(&engine, "POST", &format!("/pmtiles/info?url={nt_url}"), None)
            .await
            .status(),
        StatusCode::METHOD_NOT_ALLOWED
    );
    assert_eq!(
        send_req(
            &engine,
            "GET",
            &format!("/pmtiles/WorldCRS84Quad/tilejson.json?url={nt_url}"),
            None
        )
        .await
        .status(),
        StatusCode::BAD_REQUEST
    );
}

#[tokio::test]
async fn pmtiles_terrain_3x3_halo_seamless_algorithms_and_point_query() {
    let _g = CACHE_GUARD.read().await;
    let srv = MockHttpRangeServer::start().await;
    let engine = test_engine();

    // Smooth analytic synthetic mountain across a 2×2 tile patch at z=10: tx=163..=164, ty=395..=396.
    let z = 10u8;
    let base_tx = 163u32;
    let base_ty = 395u32;
    let tw = 256u32;
    let elev_at = |gx: u32, gy: u32| -> f32 {
        let dx = (gx as f64) - 256.0;
        let dy = (gy as f64) - 256.0;
        let peak = 3200.0 * (-(dx * dx + dy * dy) / (2.0 * 95.0 * 95.0)).exp();
        let ridge = 450.0 * ((gx as f64) * 0.035).sin() * ((gy as f64) * 0.025).cos();
        (800.0 + peak + ridge) as f32
    };

    for (name, enc, enc_meta) in [
        ("terrarium", TerrainEncoding::Terrarium, "terrarium"),
        ("terrainrgb", TerrainEncoding::TerrainRgb, "terrainrgb"),
    ] {
        let mut builder = PmTilesBuilder::new(TileType::Png).with_metadata(json!({
            "name": format!("synthetic-dem-{name}"),
            "encoding": enc_meta
        }));

        // Build full 512×512 decoded elevation reference from the exact quantized tile values
        // so both single-grid reference and 2×2 PMTiles share identical quantized source elevations.
        let mut mono = vec![0.0f32; 512 * 512];
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;

        for qy in 0..2u32 {
            for qx in 0..2u32 {
                let png = make_terrain_png(tw, tw, enc, |lx, ly| {
                    elev_at(qx * tw + lx, qy * tw + ly)
                });
                let (_, _, dec_band) = decode_terrain_tile(&png, ImageFormatHint::Png, enc).unwrap();
                for ly in 0..tw {
                    for lx in 0..tw {
                        let v = dec_band.data.get_f32((ly * tw + lx) as usize);
                        min_v = min_v.min(v);
                        max_v = max_v.max(v);
                        mono[((qy * tw + ly) * 512 + (qx * tw + lx)) as usize] = v;
                    }
                }
                builder.add_tile(z, base_tx + qx, base_ty + qy, png).unwrap();
            }
        }

        let path = format!("/dem_{name}.pmtiles");
        srv.put(&path, builder.build().unwrap(), &format!("\"dem-{name}\"")).await;
        let url = srv.url(&path);

        let mut slab = AlignedF32Slab::new_uninit(512 * 512);
        slab.as_mut_slice().copy_from_slice(&mono);
        let mono_band = DecodedBand {
            width: 512,
            height: 512,
            data: BandData::F32(slab),
            stats: BlockStats {
                all_nodata: false,
                no_nodata: true,
                min: min_v,
                max: max_v,
            },
        };
        let mono_refs = [Some(&mono_band)];
        let mono_src = BandSource::new(512, 512, 512, 512, 0, 0, 1, 1, &mono_refs);

        // Compute exact pixel ground size for z=10 tile as engine.rs / pmtiles.rs does.
        let (min_x, _, max_x, _) = tile_bounds_3857(TileCoord { z, x: base_tx, y: base_ty });
        let pixel_size_m = ((max_x - min_x) / 256.0) as f32;

        // Verify tile (z, 163, 395) (right edge x=255 touches (164, 395)) and (z, 164, 396)
        // match the monolithic 512×512 reference bit-for-bit across hillshade, slope, aspect, contours!
        for (qx, qy) in [(0u32, 0u32), (1u32, 1u32)] {
            let tx = base_tx + qx;
            let ty = base_ty + qy;

            let mut u = Box::new([0.0f32; 256]);
            let mut v = Box::new([0.0f32; 256]);
            for i in 0..256 {
                u[i] = (qx * 256 + i as u32) as f32;
                v[i] = (qy * 256 + i as u32) as f32;
            }
            let plan = CoordPlan::<256>::Separable1D {
                u,
                v,
                src_min_col: (qx * 256) as i32,
                src_max_col: (qx * 256 + 255) as i32,
                src_min_row: (qy * 256) as i32,
                src_max_row: (qy * 256 + 255) as i32,
                all_in_bounds: true,
            };

            let cases: Vec<(&str, DemAlgorithm, (f32, f32), ColormapName)> = vec![
                (
                    "algorithm=hillshade&azimuth=315&altitude=45&z_factor=1.5",
                    DemAlgorithm::Hillshade {
                        azimuth_deg: 315.0,
                        altitude_deg: 45.0,
                        z_factor: 1.5,
                    },
                    (0.0, 255.0),
                    ColormapName::Grayscale,
                ),
                (
                    "algorithm=slope&z_factor=1.2&rescale=0,60&colormap_name=inferno",
                    DemAlgorithm::Slope { z_factor: 1.2 },
                    (0.0, 60.0),
                    ColormapName::Inferno,
                ),
                (
                    "algorithm=aspect&colormap_name=viridis",
                    DemAlgorithm::Aspect,
                    (0.0, 360.0),
                    ColormapName::Viridis,
                ),
                (
                    "algorithm=contours&algorithm_params=%7B%22increment%22%3A100%2C%22thickness%22%3A2%2C%22minz%22%3A500%2C%22maxz%22%3A4500%7D",
                    DemAlgorithm::Contours {
                        increment: 100.0,
                        thickness: 2,
                        minz: 500.0,
                        maxz: 4500.0,
                    },
                    (0.0, 255.0),
                    ColormapName::Grayscale,
                ),
            ];

            for (qs, alg, (r0, r1), cmap) in cases {
                let uri = format!("/pmtiles/tiles/{z}/{tx}/{ty}.png?url={url}&{qs}");
                let resp = send_req(&engine, "GET", &uri, None).await;
                assert_eq!(resp.status(), StatusCode::OK, "failed {uri}");
                let got = decode_image(resp.body(), ImageFormatHint::Png).unwrap();

                let style = SingleBandStyle {
                    rescale_min: r0,
                    rescale_max: r1,
                    colormap: cmap,
                    resample: ResampleMode::Nearest,
                    format: OutputFormat::Png,
                };
                let ref_bytes = if matches!(alg, DemAlgorithm::Contours { .. }) {
                    render_terrain_tile::<256>(
                        &plan,
                        &mono_src,
                        alg,
                        ResampleMode::Nearest,
                        OutputFormat::Png,
                    )
                } else {
                    render_dem_algorithm::<256>(&plan, &mono_src, alg, pixel_size_m, &style)
                };
                let expected = decode_image(&ref_bytes, ImageFormatHint::Png).unwrap();

                let got_rgba = to_rgba(&got);
                let exp_rgba = to_rgba(&expected);
                let mut diff_count = 0usize;
                let mut max_abs = 0i32;
                let mut first_diff = None;
                for (idx, (&g, &e)) in got_rgba.iter().zip(exp_rgba.iter()).enumerate() {
                    let d = (i32::from(g) - i32::from(e)).abs();
                    if d > 0 {
                        diff_count += 1;
                        max_abs = max_abs.max(d);
                        if first_diff.is_none() {
                            let px = (idx / 4) % got.width as usize;
                            let py = (idx / 4) / got.width as usize;
                            let ch = idx % 4;
                            first_diff = Some((px, py, ch, g, e));
                        }
                    }
                }
                assert!(
                    max_abs <= 1,
                    "DEM border/halo parity mismatch for {name} {qs} tile ({qx},{qy}): diff_count={diff_count} max_abs={max_abs} first_diff={first_diff:?}"
                );
            }

            // Horizon algorithms (`svf`, `shadows`) set dem_margin: None yet must trigger
            // `needs_dem_halo` and fetch 3x3 neighbor tiles even under default resampling=nearest.
            for h_qs in [
                "algorithm=svf&radius=16&directions=8&resampling=nearest",
                "algorithm=shadows&azimuth=315&altitude=25&radius=16&resampling=nearest",
                "algorithm=shaded_relief&cast_shadows=true&ambient_svf=0.4&shadow_radius=16&resampling=nearest",
            ] {
                let h_uri = format!("/pmtiles/tiles/{z}/{tx}/{ty}.png?url={url}&{h_qs}");
                let h_resp = send_req(&engine, "GET", &h_uri, None).await;
                assert_eq!(h_resp.status(), StatusCode::OK, "failed {h_uri}");
                assert_eq!(&h_resp.body()[0..4], b"\x89PNG");
            }
        }

        // Verify `/pmtiles/point/{lon},{lat}` at pixel (255, 255) of (163, 395) near the mountain peak!
        let (pt_lon, pt_lat) = pixel_center_lonlat(z, base_tx, base_ty, tw, tw, 255, 255);
        let expected_peak = elev_at(255, 255);
        let (pt_st, pt_json) = get_json(
            &engine,
            &format!("/pmtiles/point/{pt_lon:.6},{pt_lat:.6}?url={url}"),
        )
        .await;
        assert_eq!(pt_st, StatusCode::OK, "point query failed: {pt_json}");
        let got_elev = pt_json["values"][0].as_f64().unwrap() as f32;
        assert!(
            (got_elev - expected_peak).abs() < 0.25,
            "{name} point elev {got_elev} vs expected {expected_peak}"
        );

        // Verify GeoTIFF (.tif) and NumPy (.npy) scientific elevation export
        let r_tif = send_req(
            &engine,
            "GET",
            &format!("/pmtiles/tiles/{z}/{base_tx}/{base_ty}.tif?url={url}"),
            None,
        )
        .await;
        assert_eq!(r_tif.status(), StatusCode::OK);
        assert_eq!(&r_tif.body()[..4], b"II\x2a\x00");

        let r_npy = send_req(
            &engine,
            "GET",
            &format!("/pmtiles/tiles/{z}/{base_tx}/{base_ty}.npy?url={url}"),
            None,
        )
        .await;
        assert_eq!(r_npy.status(), StatusCode::OK);
        assert_eq!(&r_npy.body()[..6], b"\x93NUMPY");
    }

    // Also test runtime `?terrain_encoding=terrarium` override on an unannotated PMTiles archive!
    let mut b_unann = PmTilesBuilder::new(TileType::Png).with_metadata(json!({"name": "no-enc-tag"}));
    let t = make_terrain_png(256, 256, TerrainEncoding::Terrarium, |x, y| 500.0 + (x + y) as f32);
    b_unann.add_tile(10, 163, 395, t).unwrap();
    srv.put("/unannotated.pmtiles", b_unann.build().unwrap(), "\"unann1\"").await;
    let u_url = srv.url("/unannotated.pmtiles");
    let (lp_lon, lp_lat) = pixel_center_lonlat(10, 163, 395, 256, 256, 10, 20);
    let (st_ov, pt_ov) = get_json(
        &engine,
        &format!("/pmtiles/point/{lp_lon:.6},{lp_lat:.6}?url={u_url}&terrain_encoding=terrarium"),
    )
    .await;
    assert_eq!(st_ov, StatusCode::OK);
    let ev = pt_ov["values"][0].as_f64().unwrap() as f32;
    assert!((ev - 530.0).abs() < 0.05, "override elev={ev}");
}

#[tokio::test]
async fn pmtiles_metadata_wmts_tilejson_map_html_and_validator_swap() {
    let _g = CACHE_GUARD.read().await;
    let srv = MockHttpRangeServer::start().await;
    let engine = test_engine();

    let v1_png = make_png_rgb(64, 64, |_, _| [10, 20, 30]);
    let mut b1 = PmTilesBuilder::new(TileType::Png).with_metadata(json!({
        "name": "meta-test",
        "encoding": "terrarium"
    }));
    b1.add_tile(4, 3, 5, v1_png.clone()).unwrap();
    b1.add_tile(4, 3, 7, v1_png.clone()).unwrap();
    srv.put("/swap.pmtiles", b1.build().unwrap(), "\"v1-swap\"").await;
    let url = srv.url("/swap.pmtiles");

    // 1. Metadata family endpoints
    let (st, gj) = get_json(&engine, &format!("/pmtiles/info.geojson?url={url}")).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(gj["type"], "Feature");

    let (st, bnd) = get_json(&engine, &format!("/pmtiles/bounds?url={url}")).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(bnd["bounds"].as_array().unwrap().len(), 4);

    let (st, tj) = get_json(
        &engine,
        &format!("/pmtiles/tilejson.json?url={url}&algorithm=hillshade&azimuth=300"),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let tmpl = tj["tiles"][0].as_str().unwrap();
    assert!(tmpl.contains("/pmtiles/tiles/WebMercatorQuad/{z}/{x}/{y}"));
    assert!(tmpl.contains("algorithm=hillshade"));
    assert!(tmpl.contains("azimuth=300"));

    let wmts = send_req(
        &engine,
        "GET",
        &format!("/pmtiles/WebMercatorQuad/WMTSCapabilities.xml?url={url}"),
        None,
    )
    .await;
    assert_eq!(wmts.status(), StatusCode::OK);
    assert!(String::from_utf8_lossy(wmts.body()).contains("<Capabilities"));

    let map = send_req(&engine, "GET", &format!("/pmtiles/map.html?url={url}"), None).await;
    assert_eq!(map.status(), StatusCode::OK);
    assert!(String::from_utf8_lossy(map.body()).contains("<!DOCTYPE html"));

    // 2. Fetch v1 tile (primes opened-archive cache with ETag "v1-swap")
    let r_v1 = send_req(&engine, "GET", &format!("/pmtiles/tiles/4/3/5.png?url={url}"), None).await;
    assert_eq!(r_v1.status(), StatusCode::OK);
    assert_eq!(r_v1.body().as_ref(), v1_png.as_slice());

    // 3. Mutate upstream archive ETag & payload mid-flight, then request a different path/algorithm
    // or wait-free tile fetch: `If-Range: "v1-swap"` mismatches `"v2-swap"` -> 200 full body triggers
    // `SourceChanged`, invalidates cached archive, reloads `"v2-swap"`, and serves new bytes!
    let v2_png = make_png_rgb(64, 64, |_, _| [200, 150, 100]);
    let mut b2 = PmTilesBuilder::new(TileType::Png).with_metadata(json!({
        "name": "meta-test-v2",
        "encoding": "terrarium"
    }));
    b2.add_tile(4, 3, 5, v2_png.clone()).unwrap();
    b2.add_tile(4, 3, 6, v2_png.clone()).unwrap();
    b2.add_tile(4, 3, 7, v2_png.clone()).unwrap();
    srv.put("/swap.pmtiles", b2.build().unwrap(), "\"v2-swap\"").await;

    let r_v2 = send_req(&engine, "GET", &format!("/pmtiles/tiles/4/3/7.png?url={url}"), None).await;
    assert_eq!(r_v2.status(), StatusCode::OK);
    assert_eq!(r_v2.body().as_ref(), v2_png.as_slice());

    let r_v1_again = send_req(&engine, "GET", &format!("/pmtiles/tiles/4/3/5.png?url={url}"), None).await;
    assert_eq!(r_v1_again.status(), StatusCode::OK);
    assert_eq!(
        r_v1_again.body().as_ref(),
        v2_png.as_slice(),
        "tile ETag cache key must fold validator so updated archive returns fresh v2 tile"
    );

    // Confirm /stats reports non-zero PMTiles counters
    let (st_stats, stats_json) = get_json(&engine, "/stats").await;
    assert_eq!(st_stats, StatusCode::OK);
    assert!(stats_json["pmtiles"]["archives_opened"].as_u64().unwrap() >= 1);
    assert!(stats_json["pmtiles"]["tiles_fetched"].as_u64().unwrap() >= 1);
}

#[tokio::test]
async fn pmtiles_admin_clear_cache_evicts_all_pmtiles_caches() {
    let _g = CACHE_GUARD.write().await;
    let srv = MockHttpRangeServer::start().await;
    let engine = test_engine();

    let png = make_png_rgb(32, 32, |_, _| [77, 88, 99]);
    let mut b = PmTilesBuilder::new(TileType::Png);
    b.add_tile(2, 1, 1, png.clone()).unwrap();
    srv.put("/clear_me.pmtiles", b.build().unwrap(), "\"c1\"").await;
    let url = srv.url("/clear_me.pmtiles");

    let r1 = send_req(&engine, "GET", &format!("/pmtiles/tiles/2/1/1.png?url={url}"), None).await;
    assert_eq!(r1.status(), StatusCode::OK);
    srv.stats.reset().await;

    let clear = send_req(&engine, "POST", "/admin/clear-cache", None).await;
    assert_eq!(clear.status(), StatusCode::OK);

    // Subsequent tile request must re-open archive and re-fetch tile over HTTP.
    let r2 = send_req(&engine, "GET", &format!("/pmtiles/tiles/2/1/1.png?url={url}"), None).await;
    assert_eq!(r2.status(), StatusCode::OK);
    assert_eq!(r2.body().as_ref(), png.as_slice());
    assert!(srv.stats.get_requests.load(Ordering::SeqCst) >= 2);
}

#[tokio::test]
async fn pmtiles_enforces_allowed_url_prefixes_403() {
    if std::env::var_os("COGZILLA_PMTILES_ALLOWLIST_CHILD").is_none() {
        let srv = MockHttpRangeServer::start().await;
        let png = make_png_rgb(32, 32, |_, _| [10, 20, 30]);
        let mut b = PmTilesBuilder::new(TileType::Png);
        b.add_tile(2, 1, 1, png).unwrap();
        let bytes = b.build().unwrap();
        srv.put("/allowed/ok.pmtiles", bytes.clone(), "\"a1\"").await;
        srv.put("/blocked/nope.pmtiles", bytes, "\"b1\"").await;

        let exe = std::env::current_exe().unwrap();
        let pfx = format!("{}/allowed/", srv.base_url);
        let allowed_u = srv.url("/allowed/ok.pmtiles");
        let blocked_u = srv.url("/blocked/nope.pmtiles");
        let out = tokio::task::spawn_blocking(move || {
            std::process::Command::new(exe)
                .arg("--exact")
                .arg("pmtiles_enforces_allowed_url_prefixes_403")
                .arg("--nocapture")
                .env("COGZILLA_PMTILES_ALLOWLIST_CHILD", "1")
                .env("COGZILLA_ALLOWED_URL_PREFIXES", pfx)
                .env("COGZILLA_PMTILES_ALLOWED_URL", allowed_u)
                .env("COGZILLA_PMTILES_BLOCKED_URL", blocked_u)
                .output()
        })
        .await
        .unwrap()
        .unwrap();
        assert!(
            out.status.success(),
            "allowlist child failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        return;
    }

    let engine = test_engine();
    let allowed_url = std::env::var("COGZILLA_PMTILES_ALLOWED_URL").unwrap();
    let blocked_url = std::env::var("COGZILLA_PMTILES_BLOCKED_URL").unwrap();

    for forbidden in [
        "https://evil.example.invalid/secret.pmtiles",
        "/etc/passwd",
        blocked_url.as_str(),
    ] {
        let r_403 = send_req(&engine, "GET", &format!("/pmtiles/info?url={forbidden}"), None).await;
        assert_eq!(r_403.status(), StatusCode::FORBIDDEN, "expected 403 for {forbidden}");
    }

    let r_ok = send_req(&engine, "GET", &format!("/pmtiles/info?url={allowed_url}"), None).await;
    assert_eq!(r_ok.status(), StatusCode::OK);
}

#[tokio::test]
async fn pmtiles_ttl_zero_revalidation_invalidates_changed_remote_archive() {
    if std::env::var_os("COGZILLA_PMTILES_TTL_CHILD").is_none() {
        let exe = std::env::current_exe().unwrap();
        let out = std::process::Command::new(exe)
            .arg("--exact")
            .arg("pmtiles_ttl_zero_revalidation_invalidates_changed_remote_archive")
            .arg("--nocapture")
            .env("COGZILLA_PMTILES_TTL_CHILD", "1")
            .env("COGZILLA_CACHE_TTL_SECS", "0")
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "ttl child failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        return;
    }

    let srv = MockHttpRangeServer::start().await;
    let engine = test_engine();

    let v1 = make_png_rgb(32, 32, |_, _| [1, 2, 3]);
    let mut b1 = PmTilesBuilder::new(TileType::Png);
    b1.add_tile(2, 1, 1, v1.clone()).unwrap();
    srv.put("/ttl.pmtiles", b1.build().unwrap(), "\"t1\"").await;
    let url = srv.url("/ttl.pmtiles");

    let r1 = send_req(&engine, "GET", &format!("/pmtiles/tiles/2/1/1.png?url={url}"), None).await;
    assert_eq!(r1.status(), StatusCode::OK);
    assert_eq!(r1.body().as_ref(), v1.as_slice());

    srv.stats.reset().await;
    let v2 = make_png_rgb(32, 32, |_, _| [200, 210, 220]);
    let mut b2 = PmTilesBuilder::new(TileType::Png);
    b2.add_tile(2, 1, 1, v2.clone()).unwrap();
    srv.put("/ttl.pmtiles", b2.build().unwrap(), "\"t2\"").await;

    let r2 = send_req(&engine, "GET", &format!("/pmtiles/tiles/2/1/1.png?url={url}"), None).await;
    assert_eq!(r2.status(), StatusCode::OK);
    assert_eq!(r2.body().as_ref(), v2.as_slice());
    let reqs = srv.stats.requests.lock().await;
    assert!(
        reqs.iter().any(|(m, _, r)| m == "GET" && *r == Some((0, 0))),
        "TTL=0 must send a conditional Range: bytes=0-0 GET to revalidate remote archive, got {reqs:?}"
    );
}
