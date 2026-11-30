//! Shared helpers for `cogzilla-server` integration tests.
#![allow(dead_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use bytes::Bytes;
use cogzilla_server::engine::TileEngine;
use cogzilla_server::http::handle_request;
use http_body_util::{BodyExt, Full};
use hyper::header::CONTENT_LENGTH;
use hyper::service::service_fn;
use hyper::{HeaderMap, Method, Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use hyper_util::server::conn::auto::Builder as ConnBuilder;
use serde_json::{Value, json};
use tokio::net::TcpListener;

/// Path to a fixture in `benches/fixtures/<name>`.
pub fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../benches/fixtures")
        .join(name)
}

pub fn fixture_str(name: &str) -> String {
    fixture(name).to_string_lossy().into_owned()
}

pub fn zarr_fixtures_dir() -> Option<PathBuf> {
    let dir = fixture("zarr");
    dir.is_dir().then_some(dir)
}

/// RAII temporary directory deleted on drop.
pub struct TempDir(PathBuf);

impl TempDir {
    pub fn new(tag: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "cogzilla_itest_{tag}_{}_{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        Self(p)
    }

    pub fn path(&self) -> &Path {
        &self.0
    }

    pub fn join(&self, rel: impl AsRef<Path>) -> PathBuf {
        self.0.join(rel)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub fn test_engine() -> Arc<TileEngine> {
    Arc::new(TileEngine::new(64 * 1024 * 1024))
}

pub struct TestResp {
    pub status: StatusCode,
    pub headers: HeaderMap,
    pub body: Bytes,
}

impl TestResp {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.get(name).and_then(|v| v.to_str().ok())
    }

    pub fn content_type(&self) -> Option<&str> {
        self.header("content-type")
    }

    pub fn etag(&self) -> Option<&str> {
        self.header("etag")
    }

    pub fn allow(&self) -> Option<&str> {
        self.header("allow")
    }

    pub fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap_or(Value::Null)
    }
}

pub async fn send(
    engine: &Arc<TileEngine>,
    method: &str,
    uri: &str,
    headers: &[(&str, &str)],
    body: Option<Bytes>,
) -> TestResp {
    let mut b = Request::builder().method(method).uri(uri);
    for &(k, v) in headers {
        b = b.header(k, v);
    }
    let req = b.body(Full::new(body.unwrap_or_default())).unwrap();
    let resp = handle_request(Arc::clone(engine), req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    TestResp { status, headers, body }
}

pub async fn get(engine: &Arc<TileEngine>, uri: &str) -> TestResp {
    send(engine, "GET", uri, &[], None).await
}

pub async fn get_hdrs(engine: &Arc<TileEngine>, uri: &str, headers: &[(&str, &str)]) -> TestResp {
    send(engine, "GET", uri, headers, None).await
}

pub async fn get_json(engine: &Arc<TileEngine>, uri: &str) -> (StatusCode, Value) {
    let r = get(engine, uri).await;
    (r.status, r.json())
}

pub async fn get_ok_json(engine: &Arc<TileEngine>, uri: &str) -> Value {
    let r = get(engine, uri).await;
    assert_eq!(r.status, StatusCode::OK, "GET {uri} failed: {}", String::from_utf8_lossy(&r.body));
    r.json()
}

pub async fn post_json(engine: &Arc<TileEngine>, uri: &str, body: &Value) -> (StatusCode, Value) {
    let bytes = Bytes::from(serde_json::to_vec(body).unwrap());
    let r = send(engine, "POST", uri, &[("content-type", "application/json")], Some(bytes)).await;
    (r.status, r.json())
}

pub async fn post_json_raw(engine: &Arc<TileEngine>, uri: &str, body: &Value) -> TestResp {
    let bytes = Bytes::from(serde_json::to_vec(body).unwrap());
    send(engine, "POST", uri, &[("content-type", "application/json")], Some(bytes)).await
}

pub async fn spawn_http_server(engine: Arc<TileEngine>) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = cogzilla_server::serve_listener(engine, listener).await;
    });
    format!("http://{addr}")
}

/// Statistics and fault injection controls for [`spawn_range_server`].
pub struct RangeMockStats {
    pub requests: AtomicUsize,
    pub bytes_sent: AtomicU64,
    pub fail_after_nth_range: AtomicUsize,
    pub return_403: AtomicBool,
    pub slow_delay_ms: AtomicU64,
    pub ranges_requested: Mutex<Vec<(usize, usize)>>,
}

impl RangeMockStats {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            requests: AtomicUsize::new(0),
            bytes_sent: AtomicU64::new(0),
            fail_after_nth_range: AtomicUsize::new(0),
            return_403: AtomicBool::new(false),
            slow_delay_ms: AtomicU64::new(0),
            ranges_requested: Mutex::new(Vec::new()),
        })
    }

    pub fn bytes_overlapping(&self, span: (u64, u64)) -> u64 {
        let mut total = 0u64;
        for &(s, e_inc) in self.ranges_requested.lock().unwrap().iter() {
            let ov_s = (s as u64).max(span.0);
            let ov_e = ((e_inc as u64) + 1).min(span.1);
            if ov_e > ov_s {
                total += ov_e - ov_s;
            }
        }
        total
    }
}

/// Spawn a local HTTP/1.1 byte-range mock server serving `data` under any path.
pub async fn spawn_range_server(data: Vec<u8>, etag: &'static str) -> (String, Arc<RangeMockStats>) {
    let stats = RangeMockStats::new();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let data = Arc::new(data);
    let stats_c = Arc::clone(&stats);

    tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            let data = Arc::clone(&data);
            let stats = Arc::clone(&stats_c);
            tokio::spawn(async move {
                let svc = service_fn(move |req: Request<hyper::body::Incoming>| {
                    let data = Arc::clone(&data);
                    let stats = Arc::clone(&stats);
                    async move {
                        if stats.return_403.load(Ordering::Relaxed) {
                            return Ok::<_, std::convert::Infallible>(
                                Response::builder()
                                    .status(StatusCode::FORBIDDEN)
                                    .body(Full::new(Bytes::from_static(b"forbidden")))
                                    .unwrap(),
                            );
                        }
                        let req_n = stats.requests.fetch_add(1, Ordering::Relaxed) + 1;
                        let fail_after = stats.fail_after_nth_range.load(Ordering::Relaxed);
                        if fail_after > 0 && req_n > fail_after {
                            return Ok(Response::builder()
                                .status(StatusCode::INTERNAL_SERVER_ERROR)
                                .body(Full::new(Bytes::from_static(b"injected range failure")))
                                .unwrap());
                        }
                        let delay = stats.slow_delay_ms.load(Ordering::Relaxed);
                        if delay > 0 && req_n > 2 {
                            tokio::time::sleep(std::time::Duration::from_millis(delay)).await;
                        }
                        let total = data.len();
                        if req.method() == Method::HEAD {
                            return Ok(Response::builder()
                                .status(StatusCode::OK)
                                .header(CONTENT_LENGTH, total.to_string())
                                .header("accept-ranges", "bytes")
                                .header("etag", etag)
                                .body(Full::new(Bytes::new()))
                                .unwrap());
                        }
                        if let Some(rng) = req.headers().get("range").and_then(|v| v.to_str().ok())
                            && let Some(spec) = rng.strip_prefix("bytes=")
                        {
                            let parsed = if let Some(suffix_s) = spec.strip_prefix('-') {
                                let slen = suffix_s.parse::<usize>().unwrap_or(0).min(total);
                                (slen > 0).then(|| (total.saturating_sub(slen), total.saturating_sub(1)))
                            } else if let Some((s, e)) = spec.split_once('-') {
                                let start = s.parse::<usize>().unwrap_or(0);
                                let end_inc = e
                                    .parse::<usize>()
                                    .ok()
                                    .unwrap_or_else(|| total.saturating_sub(1))
                                    .min(total.saturating_sub(1));
                                (start <= end_inc && start < total).then_some((start, end_inc))
                            } else {
                                None
                            };
                            if let Some((start, end_inc)) = parsed {
                                stats.ranges_requested.lock().unwrap().push((start, end_inc));
                                let slice = Bytes::copy_from_slice(&data[start..=end_inc]);
                                stats.bytes_sent.fetch_add(slice.len() as u64, Ordering::Relaxed);
                                return Ok(Response::builder()
                                    .status(StatusCode::PARTIAL_CONTENT)
                                    .header("content-range", format!("bytes {start}-{end_inc}/{total}"))
                                    .header(CONTENT_LENGTH, slice.len().to_string())
                                    .header("etag", etag)
                                    .body(Full::new(slice))
                                    .unwrap());
                            }
                        }
                        let all = Bytes::copy_from_slice(&data);
                        stats.bytes_sent.fetch_add(all.len() as u64, Ordering::Relaxed);
                        Ok(Response::builder()
                            .status(StatusCode::OK)
                            .header(CONTENT_LENGTH, all.len().to_string())
                            .header("etag", etag)
                            .body(Full::new(all))
                            .unwrap())
                    }
                });
                let _ = ConnBuilder::new(hyper_util::rt::TokioExecutor::new())
                    .serve_connection(TokioIo::new(stream), svc)
                    .await;
            });
        }
    });

    (format!("http://{addr}"), stats)
}

/// Decode an 8-bit non-interlaced PNG (grayscale, RGB, palette+tRNS, gray+alpha, RGBA) to `(w, h, rgba)`.
pub fn decode_png_rgba(png: &[u8]) -> (u32, u32, Vec<u8>) {
    assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
    let (mut at, mut header, mut palette, mut clear, mut packed) =
        (8, Vec::new(), Vec::new(), Vec::new(), Vec::new());
    while at + 8 <= png.len() {
        let length = u32::from_be_bytes(png[at..at + 4].try_into().unwrap()) as usize;
        let body = &png[at + 8..at + 8 + length];
        match &png[at + 4..at + 8] {
            b"IHDR" => header = body.to_vec(),
            b"PLTE" => palette = body.to_vec(),
            b"tRNS" => clear = body.to_vec(),
            b"IDAT" => packed.extend_from_slice(body),
            b"IEND" => break,
            _ => {}
        }
        at += 12 + length;
    }
    let width = u32::from_be_bytes(header[0..4].try_into().unwrap()) as usize;
    let height = u32::from_be_bytes(header[4..8].try_into().unwrap()) as usize;
    assert_eq!((header[8], header[12]), (8, 0), "8-bit non-interlaced PNG expected");
    let kind = header[9];
    let samples = match kind {
        0 | 3 => 1,
        2 => 3,
        4 => 2,
        6 => 4,
        other => panic!("unexpected PNG colour type {other}"),
    };
    let stride = width * samples;
    let mut lines = vec![0u8; height * (stride + 1)];
    let wrote = libdeflater::Decompressor::new()
        .zlib_decompress(&packed, &mut lines)
        .expect("zlib decompress PNG");
    assert_eq!(wrote, lines.len());
    let mut flat = vec![0u8; height * stride];
    for row in 0..height {
        let filter = lines[row * (stride + 1)];
        for i in 0..stride {
            let left = if i >= samples { flat[row * stride + i - samples] as i32 } else { 0 };
            let up = if row > 0 { flat[(row - 1) * stride + i] as i32 } else { 0 };
            let corner = if row > 0 && i >= samples {
                flat[(row - 1) * stride + i - samples] as i32
            } else {
                0
            };
            let predicted = match filter {
                0 => 0,
                1 => left,
                2 => up,
                3 => (left + up) / 2,
                4 => {
                    let p = left + up - corner;
                    let (a, b, c) = ((p - left).abs(), (p - up).abs(), (p - corner).abs());
                    if a <= b && a <= c {
                        left
                    } else if b <= c {
                        up
                    } else {
                        corner
                    }
                }
                other => panic!("unexpected PNG filter {other}"),
            };
            flat[row * stride + i] = lines[row * (stride + 1) + 1 + i].wrapping_add(predicted as u8);
        }
    }
    let rgba: Vec<u8> = if kind == 6 {
        flat
    } else {
        flat.chunks_exact(samples)
            .flat_map(|px| match kind {
                0 => [px[0], px[0], px[0], 255],
                2 => [px[0], px[1], px[2], 255],
                3 => {
                    let i = px[0] as usize;
                    [
                        palette[i * 3],
                        palette[i * 3 + 1],
                        palette[i * 3 + 2],
                        clear.get(i).copied().unwrap_or(255),
                    ]
                }
                4 => [px[0], px[0], px[0], px[1]],
                _ => unreachable!(),
            })
            .collect()
    };
    (width as u32, height as u32, rgba)
}

/// Decode a float32 NumPy `.npy` (v1 or v2) payload into a flat `Vec<f32>`.
pub fn decode_npy_f32(bytes: &[u8]) -> Vec<f32> {
    assert!(bytes.starts_with(b"\x93NUMPY"), "expected NPY magic header");
    let (hdr_len, start) = if bytes[6] == 1 {
        let n = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        (n, 10 + n)
    } else {
        let n = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        (n, 12 + n)
    };
    let hdr = std::str::from_utf8(&bytes[start - hdr_len..start]).unwrap();
    assert!(
        hdr.contains("'<f4'") || hdr.contains("'float32'"),
        "expected float32 NPY header, got {hdr}"
    );
    bytes[start..]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn push_tiff_tag(buf: &mut Vec<u8>, tag: u16, ty: u16, count: u32, val: u32) {
    buf.extend_from_slice(&tag.to_le_bytes());
    buf.extend_from_slice(&ty.to_le_bytes());
    buf.extend_from_slice(&count.to_le_bytes());
    buf.extend_from_slice(&val.to_le_bytes());
}

fn epsg_geokeys(epsg: u16) -> [u16; 16] {
    if epsg == 4326 {
        [1, 1, 0, 3, 1024, 0, 1, 2, 1025, 0, 1, 1, 2048, 0, 1, 4326]
    } else {
        [1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, epsg]
    }
}

/// Write an uncompressed single-strip Classic GeoTIFF (1 band, any EPSG, arbitrary dtype bytes).
#[allow(clippy::too_many_arguments)]
pub fn write_stripped_geotiff(
    path: &Path,
    width: u32,
    height: u32,
    bbox: [f64; 4],
    epsg: u16,
    bits_per_sample: u16,
    sample_format: u16,
    pixels: &[u8],
) {
    let mut buf = Vec::with_capacity(256 + pixels.len());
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
    push_tiff_tag(&mut buf, 256, 4, 1, width);
    push_tiff_tag(&mut buf, 257, 4, 1, height);
    push_tiff_tag(&mut buf, 258, 3, 1, u32::from(bits_per_sample));
    push_tiff_tag(&mut buf, 259, 3, 1, 1);
    push_tiff_tag(&mut buf, 262, 3, 1, 1);
    push_tiff_tag(&mut buf, 273, 4, 1, data_off);
    push_tiff_tag(&mut buf, 277, 3, 1, 1);
    push_tiff_tag(&mut buf, 278, 4, 1, height);
    push_tiff_tag(&mut buf, 279, 4, 1, pixels.len() as u32);
    push_tiff_tag(&mut buf, 284, 3, 1, 1);
    push_tiff_tag(&mut buf, 339, 3, 1, u32::from(sample_format));
    push_tiff_tag(&mut buf, 33550, 12, 3, scale_off);
    push_tiff_tag(&mut buf, 33922, 12, 6, tie_off);
    push_tiff_tag(&mut buf, 34735, 3, 16, geokey_off);
    buf.extend_from_slice(&0u32.to_le_bytes());

    let sx = (bbox[2] - bbox[0]) / f64::from(width);
    let sy = (bbox[3] - bbox[1]) / f64::from(height);
    for v in [sx, sy, 0.0f64] {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    for v in [0.0f64, 0.0, 0.0, bbox[0], bbox[3], 0.0] {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    for g in epsg_geokeys(epsg) {
        buf.extend_from_slice(&g.to_le_bytes());
    }
    buf.extend_from_slice(pixels);
    fs::write(path, buf).unwrap();
}

/// Write an uncompressed single-strip Float32 Classic GeoTIFF covering `bbox` in `epsg`.
pub fn write_stripped_f32_geotiff(
    path: &Path,
    width: u32,
    height: u32,
    bbox: [f64; 4],
    epsg: u16,
    pixels: &[f32],
) {
    assert_eq!(pixels.len(), (width as usize) * (height as usize));
    let raw: Vec<u8> = pixels.iter().flat_map(|p| p.to_le_bytes()).collect();
    write_stripped_geotiff(path, width, height, bbox, epsg, 32, 3, &raw);
}

/// Write an uncompressed tiled Float32 EPSG:4326 GeoTIFF with optional constant-value overview IFD.
#[allow(clippy::too_many_arguments)]
pub fn write_tiled_f32_cog(
    path: &Path,
    width: u32,
    height: u32,
    tile_w: u32,
    tile_h: u32,
    origin_lon: f64,
    origin_lat: f64,
    px_w: f64,
    px_h: f64,
    val_at: impl Fn(u32, u32) -> f32,
    ovr: Option<(u32, u32, f32)>,
) {
    let mut out = Vec::new();
    out.extend_from_slice(b"II");
    out.extend_from_slice(&42u16.to_le_bytes());
    out.extend_from_slice(&8u32.to_le_bytes());

    let append_ifd = |out: &mut Vec<u8>,
                      w: u32,
                      h: u32,
                      tw: u32,
                      th: u32,
                      sx: f64,
                      sy: f64,
                      is_ovr: bool,
                      fill_fn: &dyn Fn(u32, u32) -> f32,
                      patch_pos: Option<usize>| {
        if let Some(pos) = patch_pos {
            let cur = out.len() as u32;
            out[pos..pos + 4].copy_from_slice(&cur.to_le_bytes());
        }
        let ntx = w.div_ceil(tw);
        let nty = h.div_ceil(th);
        let num_tiles = (ntx * nty) as usize;
        let tile_bytes = (tw * th * 4) as usize;
        let ifd_start = out.len() as u32;
        let num_tags: u16 = if is_ovr { 13 } else { 15 };
        let extra_start = ifd_start + 2 + u32::from(num_tags) * 12 + 4;
        let offsets_off = extra_start;
        let counts_off = offsets_off + (num_tiles as u32) * 4;
        let (scale_off, tie_off, geokey_off, data_start) = if is_ovr {
            (0u32, 0u32, 0u32, counts_off + (num_tiles as u32) * 4)
        } else {
            let s = counts_off + (num_tiles as u32) * 4;
            let t = s + 24;
            let g = t + 48;
            (s, t, g, g + 32)
        };

        out.extend_from_slice(&num_tags.to_le_bytes());
        if is_ovr {
            push_tiff_tag(out, 254, 4, 1, 1);
        }
        push_tiff_tag(out, 256, 4, 1, w);
        push_tiff_tag(out, 257, 4, 1, h);
        push_tiff_tag(out, 258, 3, 1, 32);
        push_tiff_tag(out, 259, 3, 1, 1);
        push_tiff_tag(out, 262, 3, 1, 1);
        push_tiff_tag(out, 277, 3, 1, 1);
        push_tiff_tag(out, 284, 3, 1, 1);
        push_tiff_tag(out, 322, 4, 1, tw);
        push_tiff_tag(out, 323, 4, 1, th);
        push_tiff_tag(out, 324, 4, num_tiles as u32, offsets_off);
        push_tiff_tag(out, 325, 4, num_tiles as u32, counts_off);
        push_tiff_tag(out, 339, 3, 1, 3);
        if !is_ovr {
            push_tiff_tag(out, 33550, 12, 3, scale_off);
            push_tiff_tag(out, 33922, 12, 6, tie_off);
            push_tiff_tag(out, 34735, 3, 16, geokey_off);
        }
        let next_ifd_pos = out.len();
        out.extend_from_slice(&0u32.to_le_bytes());

        let mut cur_off = data_start;
        let mut tile_offsets = Vec::with_capacity(num_tiles);
        let mut tile_counts = Vec::with_capacity(num_tiles);
        let mut payloads = Vec::with_capacity(num_tiles * tile_bytes);
        for ty in 0..nty {
            for tx in 0..ntx {
                tile_offsets.push(cur_off);
                tile_counts.push(tile_bytes as u32);
                cur_off += tile_bytes as u32;
                for py in 0..th {
                    for px in 0..tw {
                        let gx = tx * tw + px;
                        let gy = ty * th + py;
                        let v = if gx < w && gy < h { fill_fn(gx, gy) } else { f32::NAN };
                        payloads.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
        }
        for o in tile_offsets {
            out.extend_from_slice(&o.to_le_bytes());
        }
        for c in tile_counts {
            out.extend_from_slice(&c.to_le_bytes());
        }
        if !is_ovr {
            for v in [sx, sy, 0.0_f64] {
                out.extend_from_slice(&v.to_le_bytes());
            }
            for v in [0.0, 0.0, 0.0, origin_lon, origin_lat, 0.0_f64] {
                out.extend_from_slice(&v.to_le_bytes());
            }
            for g in epsg_geokeys(4326) {
                out.extend_from_slice(&g.to_le_bytes());
            }
        }
        out.extend_from_slice(&payloads);
        next_ifd_pos
    };

    let next_patch = append_ifd(
        &mut out, width, height, tile_w, tile_h, px_w, px_h, false, &val_at, None,
    );
    if let Some((ow, oh, ovr_val)) = ovr {
        let _ = append_ifd(
            &mut out,
            ow,
            oh,
            (ow / 2).clamp(16, tile_w),
            (oh / 2).clamp(16, tile_h),
            px_w * (width as f64 / ow as f64),
            px_h * (height as f64 / oh as f64),
            true,
            &|_, _| ovr_val,
            Some(next_patch),
        );
    }
    fs::write(path, out).unwrap();
}

/// Write a Zarr v3 group `zarr.json`.
pub fn write_zarr_v3_group(dir: &Path, attrs: Value) {
    fs::create_dir_all(dir).unwrap();
    let meta = json!({ "zarr_format": 3, "node_type": "group", "attributes": attrs });
    fs::write(dir.join("zarr.json"), serde_json::to_vec(&meta).unwrap()).unwrap();
}

/// Write a 1D float64 Zarr v3 coordinate array (`c/0`).
pub fn write_zarr_v3_coord_f64(dir: &Path, name: &str, axis: &str, values: &[f64], unit: Option<&str>) {
    let ax_dir = dir.join(name);
    fs::create_dir_all(ax_dir.join("c")).unwrap();
    let mut attrs = json!({ "_ARRAY_DIMENSIONS": [axis] });
    if let Some(u) = unit {
        attrs["units"] = json!(u);
    }
    let meta = json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [values.len()],
        "data_type": "float64",
        "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [values.len()] } },
        "chunk_key_encoding": { "name": "default", "configuration": { "separator": "/" } },
        "fill_value": "NaN",
        "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
        "dimension_names": [axis],
        "attributes": attrs
    });
    fs::write(ax_dir.join("zarr.json"), serde_json::to_vec(&meta).unwrap()).unwrap();
    let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    fs::write(ax_dir.join("c/0"), raw).unwrap();
}

/// Write a single-chunk Zarr v3 array (`c/0/.../0`) from raw little-endian bytes.
#[allow(clippy::too_many_arguments)]
pub fn write_zarr_v3_array_raw(
    dir: &Path,
    name: &str,
    shape: &[usize],
    dtype: &str,
    dims: &[&str],
    fill: Value,
    extra_attrs: Option<Value>,
    raw: &[u8],
) {
    let var_dir = dir.join(name);
    let zeros: Vec<&str> = vec!["0"; shape.len()];
    let chunk_path = var_dir.join(format!("c/{}", zeros.join("/")));
    fs::create_dir_all(chunk_path.parent().unwrap()).unwrap();
    let mut attrs = json!({ "_ARRAY_DIMENSIONS": dims });
    if let Some(Value::Object(map)) = extra_attrs {
        let obj = attrs.as_object_mut().unwrap();
        for (k, v) in map {
            obj.insert(k, v);
        }
    }
    let meta = json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": shape,
        "data_type": dtype,
        "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": shape } },
        "chunk_key_encoding": { "name": "default", "configuration": { "separator": "/" } },
        "fill_value": fill,
        "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
        "dimension_names": dims,
        "attributes": attrs
    });
    fs::write(var_dir.join("zarr.json"), serde_json::to_vec(&meta).unwrap()).unwrap();
    fs::write(chunk_path, raw).unwrap();
}

/// Write a 2D chunked Float32 EPSG:4326 Zarr v3 store with 1D `x`/`y` coordinates.
#[allow(clippy::too_many_arguments)]
pub fn write_zarr_v3_f32_4326(
    dir: &Path,
    var: &str,
    width: u32,
    height: u32,
    chunk_w: u32,
    chunk_h: u32,
    origin_lon: f64,
    origin_lat: f64,
    px_w: f64,
    px_h: f64,
    val_at: impl Fn(u32, u32) -> f32,
) {
    write_zarr_v3_group(dir, json!({}));
    let arr_dir = dir.join(var);
    fs::create_dir_all(&arr_dir).unwrap();
    let arr_meta = json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [height, width],
        "data_type": "float32",
        "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [chunk_h, chunk_w] } },
        "chunk_key_encoding": { "name": "default" },
        "fill_value": "NaN",
        "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
        "attributes": {
            "_ARRAY_DIMENSIONS": ["y", "x"],
            "crs": "EPSG:4326",
            "transform": [px_w, 0.0, origin_lon, 0.0, -px_h, origin_lat]
        }
    });
    fs::write(arr_dir.join("zarr.json"), serde_json::to_vec(&arr_meta).unwrap()).unwrap();

    let xs: Vec<f64> = (0..width).map(|i| origin_lon + (i as f64 + 0.5) * px_w).collect();
    let ys: Vec<f64> = (0..height).map(|i| origin_lat - (i as f64 + 0.5) * px_h).collect();
    write_zarr_v3_coord_f64(dir, "x", "x", &xs, Some("degrees_east"));
    write_zarr_v3_coord_f64(dir, "y", "y", &ys, Some("degrees_north"));

    let ntx = width.div_ceil(chunk_w);
    let nty = height.div_ceil(chunk_h);
    for ty in 0..nty {
        for tx in 0..ntx {
            let chunk_path = arr_dir.join("c").join(ty.to_string()).join(tx.to_string());
            fs::create_dir_all(chunk_path.parent().unwrap()).unwrap();
            let mut raw = Vec::with_capacity((chunk_w * chunk_h * 4) as usize);
            for py in 0..chunk_h {
                for px in 0..chunk_w {
                    let gx = tx * chunk_w + px;
                    let gy = ty * chunk_h + py;
                    let v = if gx < width && gy < height { val_at(gx, gy) } else { f32::NAN };
                    raw.extend_from_slice(&v.to_le_bytes());
                }
            }
            fs::write(chunk_path, raw).unwrap();
        }
    }
}
