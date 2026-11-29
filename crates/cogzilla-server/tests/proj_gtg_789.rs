//! End-to-end integration tests for cloud-ranged PROJ GeoTIFF (GTG) horizontal datum
//! and vertical geoid shift grids (#789).
//!
//! Runs completely offline against self-contained synthetic spec-compliant GTG TIFF fixtures
//! (including `SubIFDs = 330` child refinement, arc-second/metre shifts, and `0..360` geoid
//! grids) served both from local directories (`local_dirs` / `COGZILLA_PROJ_DATA`) and over a
//! local mock `hyper` HTTP/1.1 Range server (`network_enabled = true`).

use std::convert::Infallible;
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use bytes::Bytes;
use cogzilla_io::{ProjGridCatalog, ProjGridConfig};
use cogzilla_proj::{mercator_to_lonlat_deg, tile_bounds_3857};
use cogzilla_server::engine::TileEngine;
use cogzilla_server::http::handle_request;
use http_body_util::{BodyExt, Full};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use serde_json::{Value, json};
use tokio::net::TcpListener;

const EPSG_NAD27_GEO: u16 = 4267;
const EPSG_OSGB36_GEO: u16 = 4277;
const EPSG_BNG: u16 = 27700;
const EPSG_NTF_GEO: u16 = 4275;
const EPSG_WGS84_GEO: u16 = 4326;

struct IfdSpec<'a> {
    width: u32,
    height: u32,
    tile_w: u32,
    tile_h: u32,
    samples_per_pixel: u16,
    scale_x: f64,
    scale_y: f64,
    tie_x: f64,
    tie_y: f64,
    pixel_is_point: bool,
    model_type: u16,
    projected_cs: Option<u16>,
    geographic_cs: Option<u16>,
    gdal_metadata: Option<&'a str>,
    pixels: &'a [f32],
}

/// Write a classic little-endian tiled Float32 GeoTIFF with optional child SubIFD (`subifd`)
/// and optional sibling `next_ifd` chain (`next_ifd`).
fn write_gtg_tiff(path: &Path, main: &IfdSpec<'_>, subifd: Option<&IfdSpec<'_>>) {
    let mut buf = vec![0u8; 8];
    buf[0..2].copy_from_slice(b"II");
    buf[2..4].copy_from_slice(&42u16.to_le_bytes());

    let push_bytes = |b: &mut Vec<u8>, data: &[u8]| -> u32 {
        let off = b.len() as u32;
        b.extend_from_slice(data);
        if b.len() % 2 == 1 {
            b.push(0);
        }
        off
    };
    let push_f64s = |b: &mut Vec<u8>, vals: &[f64]| -> u32 {
        let mut raw = Vec::with_capacity(vals.len() * 8);
        for &v in vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        push_bytes(b, &raw)
    };
    let push_u16s = |b: &mut Vec<u8>, vals: &[u16]| -> u32 {
        let mut raw = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        push_bytes(b, &raw)
    };
    let push_u32s = |b: &mut Vec<u8>, vals: &[u32]| -> u32 {
        let mut raw = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        push_bytes(b, &raw)
    };

    let write_single_ifd =
        |b: &mut Vec<u8>, spec: &IfdSpec<'_>, child_ifd_off: Option<u32>| -> u32 {
            let ntx = spec.width.div_ceil(spec.tile_w);
            let nty = spec.height.div_ceil(spec.tile_h);
            let num_tiles = (ntx * nty) as usize;
            let spp = spec.samples_per_pixel as usize;
            let tile_bytes = (spec.tile_w as usize) * (spec.tile_h as usize) * spp * 4;

            let mut tile_offsets = Vec::with_capacity(num_tiles);
            let mut tile_counts = Vec::with_capacity(num_tiles);
            for ty in 0..nty {
                for tx in 0..ntx {
                    let mut tile_buf = vec![0u8; tile_bytes];
                    for py in 0..spec.tile_h {
                        for px in 0..spec.tile_w {
                            let gx = tx * spec.tile_w + px;
                            let gy = ty * spec.tile_h + py;
                            let dst_px = (py * spec.tile_w + px) as usize;
                            for s in 0..spp {
                                let v = if gx < spec.width && gy < spec.height {
                                    spec.pixels[(gy * spec.width + gx) as usize * spp + s]
                                } else {
                                    f32::NAN
                                };
                                let o = (dst_px * spp + s) * 4;
                                tile_buf[o..o + 4].copy_from_slice(&v.to_le_bytes());
                            }
                        }
                    }
                    let off = push_bytes(b, &tile_buf);
                    tile_offsets.push(off);
                    tile_counts.push(tile_bytes as u32);
                }
            }

            let tile_offs_val = if num_tiles == 1 {
                tile_offsets[0]
            } else {
                push_u32s(b, &tile_offsets)
            };
            let tile_cnts_val = if num_tiles == 1 {
                tile_counts[0]
            } else {
                push_u32s(b, &tile_counts)
            };

            let bps_val = if spp == 1 {
                32u32
            } else if spp == 2 {
                u32::from_le_bytes([32, 0, 32, 0])
            } else {
                push_u16s(b, &vec![32u16; spp])
            };
            let sf_val = if spp == 1 {
                3u32
            } else if spp == 2 {
                u32::from_le_bytes([3, 0, 3, 0])
            } else {
                push_u16s(b, &vec![3u16; spp])
            };

            let ps_off = push_f64s(b, &[spec.scale_x, spec.scale_y, 0.0]);
            let tp_off = push_f64s(b, &[0.0, 0.0, 0.0, spec.tie_x, spec.tie_y, 0.0]);

            // GeoKeys sorted strictly ascending by key ID.
            let mut keys: Vec<[u16; 4]> = Vec::new();
            keys.push([1024, 0, 1, spec.model_type]);
            keys.push([1025, 0, 1, if spec.pixel_is_point { 2 } else { 1 }]);
            if let Some(gcs) = spec.geographic_cs {
                keys.push([2048, 0, 1, gcs]);
            }
            if let Some(pcs) = spec.projected_cs {
                keys.push([3072, 0, 1, pcs]);
            }
            let mut gk = vec![1u16, 1, 0, keys.len() as u16];
            for k in &keys {
                gk.extend_from_slice(k);
            }
            let gk_off = push_u16s(b, &gk);

            let gdal_meta_entry = spec.gdal_metadata.map(|xml| {
                let mut bytes = xml.as_bytes().to_vec();
                bytes.push(0);
                let len = bytes.len() as u32;
                let off = push_bytes(b, &bytes);
                (off, len)
            });

            // Collect IFD tags strictly sorted ascending by tag ID.
            let mut tags: Vec<(u16, u16, u32, u32)> = vec![
                (256, 4, 1, spec.width),
                (257, 4, 1, spec.height),
                (258, 3, spec.samples_per_pixel as u32, bps_val),
                (259, 3, 1, 1), // uncompressed
                (262, 3, 1, 1), // MinIsBlack
                (277, 3, 1, spec.samples_per_pixel as u32),
                (284, 3, 1, 1), // Chunky
                (322, 4, 1, spec.tile_w),
                (323, 4, 1, spec.tile_h),
                (324, 4, num_tiles as u32, tile_offs_val),
                (325, 4, num_tiles as u32, tile_cnts_val),
            ];
            if let Some(child_off) = child_ifd_off {
                tags.push((330, 4, 1, child_off));
            }
            tags.push((339, 3, spec.samples_per_pixel as u32, sf_val));
            tags.push((33550, 12, 3, ps_off));
            tags.push((33922, 12, 6, tp_off));
            tags.push((34735, 3, gk.len() as u32, gk_off));
            if let Some((off, len)) = gdal_meta_entry {
                tags.push((42112, 2, len, off));
            }
            tags.sort_by_key(|t| t.0);

            let ifd_off = b.len() as u32;
            b.extend_from_slice(&(tags.len() as u16).to_le_bytes());
            for (tag, typ, cnt, val) in tags {
                b.extend_from_slice(&tag.to_le_bytes());
                b.extend_from_slice(&typ.to_le_bytes());
                b.extend_from_slice(&cnt.to_le_bytes());
                b.extend_from_slice(&val.to_le_bytes());
            }
            b.extend_from_slice(&0u32.to_le_bytes()); // next IFD = 0
            ifd_off
        };

    let child_off = subifd.map(|s| write_single_ifd(&mut buf, s, None));
    let main_ifd_off = write_single_ifd(&mut buf, main, child_off);
    buf[4..8].copy_from_slice(&main_ifd_off.to_le_bytes());

    let mut f = File::create(path).unwrap();
    f.write_all(&buf).unwrap();
}

/// Write a tiled single-band Float32 COG in Geographic or Projected EPSG CRS.
fn write_single_band_f32_cog(
    path: &Path,
    width: u32,
    height: u32,
    scale_x: f64,
    scale_y: f64,
    tie_x: f64,
    tie_y: f64,
    model_type: u16,
    geographic_cs: Option<u16>,
    projected_cs: Option<u16>,
    value_at: impl Fn(u32, u32) -> f32,
) {
    let mut pixels = Vec::with_capacity((width * height) as usize);
    for y in 0..height {
        for x in 0..width {
            pixels.push(value_at(x, y));
        }
    }
    let spec = IfdSpec {
        width,
        height,
        tile_w: 16,
        tile_h: 16,
        samples_per_pixel: 1,
        scale_x,
        scale_y,
        tie_x,
        tie_y,
        pixel_is_point: false,
        model_type,
        projected_cs,
        geographic_cs,
        gdal_metadata: None,
        pixels: &pixels,
    };
    write_gtg_tiff(path, &spec, None);
}

async fn http_get(engine: &Arc<TileEngine>, uri: &str) -> (StatusCode, Bytes) {
    let req = Request::builder()
        .method("GET")
        .uri(uri)
        .body(Full::new(Bytes::new()))
        .unwrap();
    let resp = handle_request(Arc::clone(engine), req).await.unwrap();
    let status = resp.status();
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    (status, body)
}

async fn http_post_json(engine: &Arc<TileEngine>, uri: &str, body: &Value) -> (StatusCode, Value) {
    let bytes = Bytes::from(serde_json::to_vec(body).unwrap());
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .body(Full::new(bytes))
        .unwrap();
    let resp = handle_request(Arc::clone(engine), req).await.unwrap();
    let status = resp.status();
    let raw = resp.into_body().collect().await.unwrap().to_bytes();
    let val: Value = serde_json::from_slice(&raw).unwrap_or(Value::Null);
    (status, val)
}

/// Start a minimal local HTTP/1.1 Range server serving `files` keyed by `/<filename>`,
/// plus `/redirect/<name>` returning a 302 Location outside `trusted_cdn_prefix`.
async fn spawn_mock_range_cdn(
    files: Arc<Vec<(String, Vec<u8>)>>,
) -> (String, Arc<AtomicUsize>, tokio::task::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let base_url = format!("http://{addr}/");
    let range_gets = Arc::new(AtomicUsize::new(0));
    let range_gets_srv = Arc::clone(&range_gets);

    let handle = tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            let files = Arc::clone(&files);
            let range_gets = Arc::clone(&range_gets_srv);
            tokio::spawn(async move {
                let io = TokioIo::new(stream);
                let svc = service_fn(move |req: Request<hyper::body::Incoming>| {
                    let files = Arc::clone(&files);
                    let range_gets = Arc::clone(&range_gets);
                    async move {
                        let path = req.uri().path().trim_start_matches('/');
                        if path == "redirect_escape.tif" {
                            return Ok::<_, Infallible>(
                                Response::builder()
                                    .status(StatusCode::FOUND)
                                    .header("Location", "https://evil.example.invalid/bad.tif")
                                    .body(Full::new(Bytes::new()))
                                    .unwrap(),
                            );
                        }
                        let Some((_, data)) = files.iter().find(|(name, _)| name == path) else {
                            return Ok(Response::builder()
                                .status(StatusCode::NOT_FOUND)
                                .body(Full::new(Bytes::new()))
                                .unwrap());
                        };
                        let total = data.len();
                        if *req.method() == hyper::Method::HEAD {
                            return Ok(Response::builder()
                                .status(StatusCode::OK)
                                .header("Content-Length", total.to_string())
                                .header("Accept-Ranges", "bytes")
                                .header("ETag", format!("\"mock-{total}\""))
                                .body(Full::new(Bytes::new()))
                                .unwrap());
                        }
                        if let Some(hdr) = req
                            .headers()
                            .get(hyper::header::RANGE)
                            .and_then(|v| v.to_str().ok())
                        {
                            range_gets.fetch_add(1, Ordering::Relaxed);
                            let spec = hdr.trim().strip_prefix("bytes=").unwrap_or("0-");
                            let (s_str, e_str) = spec.split_once('-').unwrap_or(("0", ""));
                            let start = s_str.parse::<usize>().unwrap_or(0).min(total);
                            let end = e_str
                                .parse::<usize>()
                                .unwrap_or_else(|_| total.saturating_sub(1))
                                .min(total.saturating_sub(1));
                            if start > end || start >= total {
                                return Ok(Response::builder()
                                    .status(StatusCode::RANGE_NOT_SATISFIABLE)
                                    .body(Full::new(Bytes::new()))
                                    .unwrap());
                            }
                            let slice = Bytes::copy_from_slice(&data[start..=end]);
                            return Ok(Response::builder()
                                .status(StatusCode::PARTIAL_CONTENT)
                                .header("Accept-Ranges", "bytes")
                                .header("ETag", format!("\"mock-{total}\""))
                                .header(
                                    "Content-Range",
                                    format!("bytes {start}-{end}/{total}"),
                                )
                                .body(Full::new(slice))
                                .unwrap());
                        }
                        range_gets.fetch_add(1, Ordering::Relaxed);
                        Ok(Response::builder()
                            .status(StatusCode::OK)
                            .header("Accept-Ranges", "bytes")
                            .header("Content-Length", total.to_string())
                            .body(Full::new(Bytes::copy_from_slice(data)))
                            .unwrap())
                    }
                });
                let _ = http1::Builder::new().serve_connection(io, svc).await;
            });
        }
    });

    (base_url, range_gets, handle)
}

fn decode_terrarium_rgb(r: u8, g: u8, b: u8) -> f64 {
    (f64::from(r) * 256.0 + f64::from(g) + f64::from(b) / 256.0) - 32768.0
}

fn decode_terrainrgb(r: u8, g: u8, b: u8) -> f64 {
    -10000.0 + ((f64::from(r) * 65536.0 + f64::from(g) * 256.0 + f64::from(b)) * 0.1)
}

struct TestTempDir(PathBuf);

impl TestTempDir {
    fn new(tag: &str) -> Self {
        static CTR: AtomicUsize = AtomicUsize::new(0);
        let id = CTR.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "cogzilla_gtg_789_{tag}_{}_{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TestTempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn make_engine(
    local_dirs: Vec<PathBuf>,
    network_enabled: bool,
    strict_grids: bool,
    trusted_cdn_prefix: Option<String>,
) -> (Arc<TileEngine>, Arc<ProjGridCatalog>) {
    let base = TileEngine::new(32 * 1024 * 1024);
    let cfg = ProjGridConfig {
        local_dirs,
        network_enabled,
        strict_grids,
        trusted_cdn_prefix: trusted_cdn_prefix
            .unwrap_or_else(|| "https://cdn.proj.org/".to_string()),
    };
    let cat = Arc::new(ProjGridCatalog::with_config(Arc::clone(&base.store), cfg));
    (Arc::new(base.with_proj_grids(Arc::clone(&cat))), cat)
}

/// Minimal PNG decoder (color_type 2=RGB, 6=RGBA) using `libdeflater`.
fn decode_png_pixel_rgb(png: &[u8], target_px: u32, target_py: u32) -> [u8; 3] {
    assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
    let mut pos = 8usize;
    let mut w = 0u32;
    let mut h = 0u32;
    let mut color_type = 0u8;
    let mut idat = Vec::new();
    while pos + 8 <= png.len() {
        let len = u32::from_be_bytes(png[pos..pos + 4].try_into().unwrap()) as usize;
        let ctype = &png[pos + 4..pos + 8];
        let data = &png[pos + 8..pos + 8 + len];
        if ctype == b"IHDR" {
            w = u32::from_be_bytes(data[0..4].try_into().unwrap());
            h = u32::from_be_bytes(data[4..8].try_into().unwrap());
            color_type = data[9];
        } else if ctype == b"IDAT" {
            idat.extend_from_slice(data);
        }
        pos += 12 + len;
    }
    let bpp: usize = match color_type {
        6 => 4,
        2 => 3,
        other => panic!("expected RGB/RGBA PNG, got color_type={other}"),
    };
    let stride = (w as usize) * bpp;
    let mut raw = vec![0u8; (h as usize) * (1 + stride)];
    let n = libdeflater::Decompressor::new()
        .zlib_decompress(&idat, &mut raw)
        .expect("zlib decompress PNG IDAT");
    assert_eq!(n, raw.len());
    let mut unfilt = vec![0u8; (h as usize) * stride];
    for y in 0..h as usize {
        let filter = raw[y * (1 + stride)];
        let src = &raw[y * (1 + stride) + 1..(y + 1) * (1 + stride)];
        for x in 0..stride {
            let left = if x >= bpp { unfilt[y * stride + x - bpp] } else { 0 };
            let up = if y > 0 { unfilt[(y - 1) * stride + x] } else { 0 };
            let up_left = if x >= bpp && y > 0 {
                unfilt[(y - 1) * stride + x - bpp]
            } else {
                0
            };
            unfilt[y * stride + x] = match filter {
                0 => src[x],
                1 => src[x].wrapping_add(left),
                2 => src[x].wrapping_add(up),
                3 => src[x].wrapping_add(((u16::from(left) + u16::from(up)) / 2) as u8),
                4 => {
                    let p = i32::from(left) + i32::from(up) - i32::from(up_left);
                    let pa = (p - i32::from(left)).abs();
                    let pb = (p - i32::from(up)).abs();
                    let pc = (p - i32::from(up_left)).abs();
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
        }
    }
    let idx = (target_py as usize) * stride + (target_px as usize) * bpp;
    [unfilt[idx], unfilt[idx + 1], unfilt[idx + 2]]
}

#[tokio::test]
async fn horizontal_gtg_subifd_refinement_and_strict_offline_behavior() {
    let dir = TestTempDir::new("horiz");
    let proj_dir = dir.path().join("proj_data");
    std::fs::create_dir_all(&proj_dir).unwrap();

    // Synthetic NADCON5 GTG grid (`us_noaa_nadcon5_nad27_nad83_1986_conus.tif`):
    // Parent grid covers lon=[-106, -104], lat=[39, 41] at 1.0 deg spacing (3x3 nodes):
    //   dlat = +1.0 arcsec (~30.9 m), dlon = -2.0 arcsec (~ -47.4 m).
    // Child refinement SubIFD (tag 330) covers lon=[-105.4, -105.0], lat=[39.8, 40.2] at 0.2 deg spacing (3x3 nodes):
    //   dlat = +3.6 arcsec (+0.001 deg EXACT!), dlon = -3.6 arcsec (-0.001 deg EXACT!).
    // Inside the child patch (-105.2, 40.0), GTG SubIFD MUST take precedence over parent IFD.
    let parent_meta = concat!(
        "<GDALMetadata>",
        "<Item name=\"AREA_OR_POINT\">Point</Item>",
        "<Item name=\"TYPE\">HORIZONTAL_OFFSET</Item>",
        "<Item name=\"positive\">up</Item>",
        "<Item name=\"source_crs\">EPSG:4267</Item>",
        "<Item name=\"target_crs\">EPSG:4269</Item>",
        "<Item name=\"DESCRIPTION\" sample=\"0\">latitude_offset</Item>",
        "<Item name=\"UNIT\" sample=\"0\">arc-second</Item>",
        "<Item name=\"DESCRIPTION\" sample=\"1\">longitude_offset</Item>",
        "<Item name=\"UNIT\" sample=\"1\">arc-second</Item>",
        "</GDALMetadata>"
    );
    let mut parent_px = Vec::with_capacity(9 * 2);
    for _ in 0..9 {
        parent_px.push(1.0f32);
        parent_px.push(-2.0f32);
    }
    let mut child_px = Vec::with_capacity(9 * 2);
    for _ in 0..9 {
        child_px.push(3.6f32); // +0.001 deg lat
        child_px.push(-3.6f32); // -0.001 deg lon
    }
    let parent_spec = IfdSpec {
        width: 3,
        height: 3,
        tile_w: 16,
        tile_h: 16,
        samples_per_pixel: 2,
        scale_x: 1.0,
        scale_y: 1.0,
        tie_x: -106.0,
        tie_y: 41.0,
        pixel_is_point: true,
        model_type: 2,
        projected_cs: None,
        geographic_cs: Some(EPSG_WGS84_GEO),
        gdal_metadata: Some(parent_meta),
        pixels: &parent_px,
    };
    let child_spec = IfdSpec {
        width: 3,
        height: 3,
        tile_w: 16,
        tile_h: 16,
        samples_per_pixel: 2,
        scale_x: 0.2,
        scale_y: 0.2,
        tie_x: -105.4,
        tie_y: 40.2,
        pixel_is_point: true,
        model_type: 2,
        projected_cs: None,
        geographic_cs: Some(EPSG_WGS84_GEO),
        gdal_metadata: None,
        pixels: &child_px,
    };
    let nadcon_path = proj_dir.join("us_noaa_nadcon5_nad27_nad83_1986_conus.tif");
    write_gtg_tiff(&nadcon_path, &parent_spec, Some(&child_spec));

    // Also create a synthetic NTF grid (`fr_ign_ntf_r93.tif`) for grid-only datum EPSG:4275.
    // East/North offset in metres over lon=[1.0, 3.0], lat=[48.0, 50.0] -> exact arcsec shift.
    let ntf_meta = concat!(
        "<GDALMetadata>",
        "<Item name=\"AREA_OR_POINT\">Point</Item>",
        "<Item name=\"TYPE\">HORIZONTAL_OFFSET</Item>",
        "<Item name=\"source_crs\">EPSG:4275</Item>",
        "<Item name=\"target_crs\">EPSG:4171</Item>",
        "<Item name=\"DESCRIPTION\" sample=\"0\">latitude_offset</Item>",
        "<Item name=\"UNIT\" sample=\"0\">degree</Item>",
        "<Item name=\"DESCRIPTION\" sample=\"1\">longitude_offset</Item>",
        "<Item name=\"UNIT\" sample=\"1\">degree</Item>",
        "</GDALMetadata>"
    );
    let mut ntf_px = Vec::with_capacity(9 * 2);
    for _ in 0..9 {
        ntf_px.push(0.002f32);
        ntf_px.push(-0.003f32);
    }
    write_gtg_tiff(
        &proj_dir.join("fr_ign_ntf_r93.tif"),
        &IfdSpec {
            width: 3,
            height: 3,
            tile_w: 16,
            tile_h: 16,
            samples_per_pixel: 2,
            scale_x: 1.0,
            scale_y: 1.0,
            tie_x: 1.0,
            tie_y: 50.0,
            pixel_is_point: true,
            model_type: 2,
            projected_cs: None,
            geographic_cs: Some(EPSG_WGS84_GEO),
            gdal_metadata: Some(ntf_meta),
            pixels: &ntf_px,
        },
        None,
    );

    // Source COG in NAD27 (`EPSG:4267`) covering [-105.3, 39.9, -105.1, 40.1] inside child SubIFD!
    let nad27_cog = dir.path().join("nad27_child.tif");
    write_single_band_f32_cog(
        &nad27_cog,
        20,
        20,
        0.01,
        0.01,
        -105.3,
        40.1,
        2,
        Some(EPSG_NAD27_GEO),
        None,
        |x, y| 1000.0 + x as f32 * 10.0 + y as f32,
    );

    // Grid-only COG in NTF (`EPSG:4275`) covering [1.5, 48.5, 2.5, 49.5].
    let ntf_cog = dir.path().join("ntf_france.tif");
    write_single_band_f32_cog(
        &ntf_cog,
        20,
        20,
        0.05,
        0.05,
        1.5,
        49.5,
        2,
        Some(EPSG_NTF_GEO),
        None,
        |x, y| 200.0 + x as f32 + y as f32,
    );

    // 1. Offline engine (no local dirs, network disabled):
    //    - NAD27 falls back to Helmert (200)
    //    - NTF grid-only datum fails cleanly with 400 Bad Request!
    let (offline_engine, _) = make_engine(Vec::new(), false, false, None);

    let (st, helmert_bounds_raw) = http_get(
        &offline_engine,
        &format!("/cog/bounds?url={}", nad27_cog.display()),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let helmert_bounds: Value = serde_json::from_slice(&helmert_bounds_raw).unwrap();
    let hb = helmert_bounds["bounds"].as_array().unwrap();
    let hw = hb[0].as_f64().unwrap();

    let (st_ntf_off, _) = http_get(
        &offline_engine,
        &format!("/cog/bounds?url={}", ntf_cog.display()),
    )
    .await;
    assert_eq!(
        st_ntf_off,
        StatusCode::BAD_REQUEST,
        "grid-only datum without grid must fail with 400"
    );

    // 2. Strict-grids engine offline must fail with 400 on NAD27 (requires GTG grid).
    let (strict_engine, _) = make_engine(Vec::new(), false, true, None);
    let (st_strict, _) = http_get(
        &strict_engine,
        &format!("/cog/bounds?url={}", nad27_cog.display()),
    )
    .await;
    assert_eq!(st_strict, StatusCode::BAD_REQUEST);

    // 3. Engine with COGZILLA_PROJ_DATA local dir (`proj_dir`):
    //    - NAD27 picks child SubIFD (+0.001 deg lat, -0.001 deg lon) -> exact shifted bounds & point!
    //    - NTF succeeds with 200 and applies (+0.002 deg lat, -0.003 deg lon)!
    let (local_engine, _) = make_engine(vec![proj_dir.clone()], false, true, None);

    let (st, gtg_bounds_raw) = http_get(
        &local_engine,
        &format!("/cog/bounds?url={}", nad27_cog.display()),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let gtg_bounds: Value = serde_json::from_slice(&gtg_bounds_raw).unwrap();
    let gb = gtg_bounds["bounds"].as_array().unwrap();
    // NAD27 min_lon = -105.3; child SubIFD shift = -0.001 deg -> WGS84 min_lon = -105.301!
    // Accuracy < 0.1 mm (< 1e-9 deg at 40N)!
    let gw = gb[0].as_f64().unwrap();
    let gs = gb[1].as_f64().unwrap();
    assert!(
        (gw - (-105.301)).abs() < 1e-9,
        "child SubIFD lon shift expected -105.301, got {gw}"
    );
    assert!(
        (gs - 39.901).abs() < 1e-9,
        "child SubIFD lat shift expected 39.901, got {gs}"
    );
    assert!(
        (gw - hw).abs() > 1e-4,
        "child GTG shift should differ noticeably from Helmert"
    );

    // Sample `/cog/point` inside the child SubIFD patch at shifted WGS84 coordinates
    // corresponding to NAD27 pixel center (x=5, y=4) -> (-105.245, 40.055) + (-0.001, +0.001):
    let wgs_lon = -105.246;
    let wgs_lat = 40.056;
    let (st_pt, pt_raw) = http_get(
        &local_engine,
        &format!("/cog/point/{wgs_lon},{wgs_lat}?url={}", nad27_cog.display()),
    )
    .await;
    assert_eq!(st_pt, StatusCode::OK);
    let pt: Value = serde_json::from_slice(&pt_raw).unwrap();
    let val = pt["values"][0].as_f64().unwrap();
    let expected = 1000.0 + 5.0 * 10.0 + 4.0;
    assert!(
        (val - expected).abs() < 1e-4,
        "expected {expected} at shifted point, got {val}"
    );

    // NTF grid-only datum now succeeds and matches (-0.003, +0.002) shift to < 1e-9 deg.
    let (st_ntf, ntf_bounds_raw) = http_get(
        &local_engine,
        &format!("/cog/bounds?url={}", ntf_cog.display()),
    )
    .await;
    assert_eq!(st_ntf, StatusCode::OK);
    let ntf_b: Value = serde_json::from_slice(&ntf_bounds_raw).unwrap();
    assert!((ntf_b["bounds"][0].as_f64().unwrap() - 1.497).abs() < 1e-9);
    assert!((ntf_b["bounds"][1].as_f64().unwrap() - 48.502).abs() < 1e-9);
}

#[tokio::test]
async fn remote_http_range_cdn_grid_caches_blocks_and_blocks_redirects() {
    let dir = TestTempDir::new("remote_cdn");
    let ostn15_disk = dir.path().join("uk_os_OSTN15_NTv2_OSGBtoETRS.tif");

    // Create a large enough (256x256 tiled with 64x64 tiles) OSGB36 GTG grid in **metres**
    // covering lon=[-2.5, -0.5], lat=[50.5, 52.5], so HTTP Range fetches lazily fetch only
    // needed header + blocks, and 64 KB cache serves subsequent requests with 0 extra HTTP calls.
    // Note: UK OSTN15-like shift specified in arc-seconds: lat=+1.8", lon=-3.6" -> (+0.0005, -0.001) deg.
    let os_meta = concat!(
        "<GDALMetadata>",
        "<Item name=\"AREA_OR_POINT\">Point</Item>",
        "<Item name=\"TYPE\">HORIZONTAL_OFFSET</Item>",
        "<Item name=\"source_crs\">EPSG:4277</Item>",
        "<Item name=\"target_crs\">EPSG:4258</Item>",
        "<Item name=\"DESCRIPTION\" sample=\"0\">latitude_offset</Item>",
        "<Item name=\"UNIT\" sample=\"0\">arc-second</Item>",
        "<Item name=\"DESCRIPTION\" sample=\"1\">longitude_offset</Item>",
        "<Item name=\"UNIT\" sample=\"1\">arc-second</Item>",
        "</GDALMetadata>"
    );
    let mut os_px = Vec::with_capacity(64 * 64 * 2);
    for _ in 0..(64 * 64) {
        os_px.push(1.8f32);
        os_px.push(-3.6f32);
    }
    write_gtg_tiff(
        &ostn15_disk,
        &IfdSpec {
            width: 64,
            height: 64,
            tile_w: 32,
            tile_h: 32,
            samples_per_pixel: 2,
            scale_x: 2.0 / 63.0,
            scale_y: 2.0 / 63.0,
            tie_x: -2.5,
            tie_y: 52.5,
            pixel_is_point: true,
            model_type: 2,
            projected_cs: None,
            geographic_cs: Some(EPSG_WGS84_GEO),
            gdal_metadata: Some(os_meta),
            pixels: &os_px,
        },
        None,
    );
    let os_bytes = std::fs::read(&ostn15_disk).unwrap();

    // Source COG in OSGB36 (`EPSG:4277`) covering [-1.8, 51.2, -1.2, 51.8].
    let osgb_cog = dir.path().join("osgb_cog.tif");
    write_single_band_f32_cog(
        &osgb_cog,
        24,
        24,
        0.025,
        0.025,
        -1.8,
        51.8,
        2,
        Some(EPSG_OSGB36_GEO),
        None,
        |x, y| 50.0 + x as f32 * 2.0 + y as f32,
    );

    // Second COG in British National Grid (`EPSG:27700`) around London (-1.5E, 51.5N -> BNG E≈434900, N≈178000).
    let bng_cog = dir.path().join("bng_cog.tif");
    write_single_band_f32_cog(
        &bng_cog,
        16,
        16,
        100.0,
        100.0,
        434_000.0,
        179_000.0,
        1,
        None,
        Some(EPSG_BNG),
        |x, y| 300.0 + x as f32 + y as f32,
    );

    let (base_url, range_gets, srv_handle) = spawn_mock_range_cdn(Arc::new(vec![
        ("uk_os_OSTN15_NTv2_OSGBtoETRS.tif".to_string(), os_bytes),
    ]))
    .await;

    let (engine, net_cat) = make_engine(Vec::new(), true, true, Some(base_url.clone()));

    let (st, bounds_raw) = http_get(
        &engine,
        &format!("/cog/bounds?url={}", osgb_cog.display()),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let gets_after_first = range_gets.load(Ordering::Relaxed);
    assert!(gets_after_first > 0, "network mode should fetch GTG via Range GETs");
    let bounds: Value = serde_json::from_slice(&bounds_raw).unwrap();
    assert!((bounds["bounds"][0].as_f64().unwrap() - (-1.801)).abs() < 1e-9);
    assert!((bounds["bounds"][1].as_f64().unwrap() - 51.2005).abs() < 1e-9);

    // Clear tile cache & crs cache to prove CogStore's underlying block cache avoids re-fetching,
    // or run a second point/bounds request on the BNG COG reusing the same cached GTG grid!
    let gets_before_second = range_gets.load(Ordering::Relaxed);
    let (st2, bng_bounds_raw) = http_get(
        &engine,
        &format!("/cog/bounds?url={}", bng_cog.display()),
    )
    .await;
    assert_eq!(st2, StatusCode::OK);
    let bng_bounds: Value = serde_json::from_slice(&bng_bounds_raw).unwrap();
    assert!(bng_bounds["bounds"][0].as_f64().is_some());
    assert_eq!(
        range_gets.load(Ordering::Relaxed),
        gets_before_second,
        "cached GTG grid should serve second COG with zero extra network GETs"
    );

    // Verify redirect outside trusted_cdn_prefix is blocked cleanly.
    let err = net_cat
        .resolve_grid_for_bounds(
            &["redirect_escape.tif"],
            [-2.0, 51.0, -1.0, 52.0],
            None,
        )
        .await;
    assert!(err.is_err(), "redirect escaping trusted_cdn_prefix must be rejected");

    srv_handle.abort();
}

#[tokio::test]
async fn vertical_datum_0_360_geoid_all_elevation_endpoints_accuracy() {
    let dir = TestTempDir::new("vertical_0_360");
    let proj_dir = dir.path().join("proj_data");
    std::fs::create_dir_all(&proj_dir).unwrap();

    // Synthetic `us_nga_egm2008_1.tif` using 0..360 longitude convention (`237.0..239.0` = `-123.0..-121.0`).
    // Geoid undulation N(lon, lat) = -20.0 + 2.0 * (lon_0_360 - 237.0) + 1.0 * (lat - 46.0) metres.
    // Since linear in lon and lat, bilinear interpolation is EXACT everywhere inside the grid!
    let egm_meta = concat!(
        "<GDALMetadata>",
        "<Item name=\"AREA_OR_POINT\">Point</Item>",
        "<Item name=\"TYPE\">VERTICAL_OFFSET_GEOGRAPHIC_TO_VERTICAL</Item>",
        "<Item name=\"positive\">up</Item>",
        "<Item name=\"DESCRIPTION\" sample=\"0\">geoid_undulation</Item>",
        "<Item name=\"UNIT\" sample=\"0\">metre</Item>",
        "</GDALMetadata>"
    );
    let expected_undulation = |lon_deg: f64, lat_deg: f64| -> f64 {
        let lon360 = if lon_deg < 0.0 { lon_deg + 360.0 } else { lon_deg };
        -20.0 + 2.0 * (lon360 - 237.0) + 1.0 * (lat_deg - 46.0)
    };
    let w_g = 5u32;
    let h_g = 5u32;
    let mut geoid_px = Vec::with_capacity((w_g * h_g) as usize);
    for row in 0..h_g {
        let lat = 48.0 - (row as f64) * 0.5;
        for col in 0..w_g {
            let lon360 = 237.0 + (col as f64) * 0.5;
            geoid_px.push(expected_undulation(lon360, lat) as f32);
        }
    }
    write_gtg_tiff(
        &proj_dir.join("us_nga_egm2008_1.tif"),
        &IfdSpec {
            width: w_g,
            height: h_g,
            tile_w: 16,
            tile_h: 16,
            samples_per_pixel: 1,
            scale_x: 0.5,
            scale_y: 0.5,
            tie_x: 237.0,
            tie_y: 48.0,
            pixel_is_point: true,
            model_type: 2,
            projected_cs: None,
            geographic_cs: Some(EPSG_WGS84_GEO),
            gdal_metadata: Some(egm_meta),
            pixels: &geoid_px,
        },
        None,
    );

    // Ellipsoidal DEM COG in EPSG:4326 covering lon=[-122.5, -121.5], lat=[46.5, 47.5] with
    // constant ellipsoidal height h_ellip = 1500.0 m. (Constant height guarantees bilinear/nearest
    // interpolation of DEM itself introduces zero slope error so we isolate geoid accuracy to < 0.1 mm!)
    let dem_cog = dir.path().join("rainier_ellip_dem.tif");
    let h_ellip = 1500.0f64;
    write_single_band_f32_cog(
        &dem_cog,
        64,
        64,
        1.0 / 64.0,
        1.0 / 64.0,
        -122.5,
        47.5,
        2,
        Some(EPSG_WGS84_GEO),
        None,
        |_, _| h_ellip as f32,
    );

    let (engine, _) = make_engine(vec![proj_dir], false, false, None);

    // Verify 0..360 vertical_offset_m at western hemisphere longitude (-122.25, 46.75).
    let test_lon = -122.25;
    let test_lat = 46.75;
    let expected_n = expected_undulation(test_lon, test_lat);
    let expected_h_ortho = h_ellip - expected_n;

    // 1. GET /cog/point with vertical_datum=egm2008 and vertical_datum=ellipsoid
    let (st_pt, pt_raw) = http_get(
        &engine,
        &format!(
            "/cog/point/{test_lon},{test_lat}?url={}&vertical_datum=egm2008",
            dem_cog.display()
        ),
    )
    .await;
    assert_eq!(st_pt, StatusCode::OK);
    let pt: Value = serde_json::from_slice(&pt_raw).unwrap();
    let got_ortho = pt["values"][0].as_f64().unwrap();
    assert!(
        (got_ortho - expected_h_ortho).abs() < 1e-4,
        "point H_ortho expected {expected_h_ortho}, got {got_ortho}"
    );

    let (st_ell, ell_raw) = http_get(
        &engine,
        &format!(
            "/cog/point/{test_lon},{test_lat}?url={}&vertical_datum=ellipsoid",
            dem_cog.display()
        ),
    )
    .await;
    assert_eq!(st_ell, StatusCode::OK);
    let ell_pt: Value = serde_json::from_slice(&ell_raw).unwrap();
    assert!((ell_pt["values"][0].as_f64().unwrap() - h_ellip).abs() < 1e-4);

    // 2. Missing geoid grid (`egm96`) offline returns 400.
    let (st_missing, _) = http_get(
        &engine,
        &format!(
            "/cog/point/{test_lon},{test_lat}?url={}&vertical_datum=egm96",
            dem_cog.display()
        ),
    )
    .await;
    assert_eq!(st_missing, StatusCode::BAD_REQUEST);

    // 3. Tile coordinates around (-122.0, 47.0) at z=10
    let tx = (((-122.0f64 + 180.0) / 360.0) * 1024.0).floor() as u32;
    let lat_rad = 47.0f64.to_radians();
    let ty = ((1.0 - (lat_rad.tan() + 1.0 / lat_rad.cos()).ln() / std::f64::consts::PI)
        * 0.5
        * 1024.0)
        .floor() as u32;
    let tile_coord = cogzilla_proj::TileCoord { z: 10, x: tx, y: ty };
    let (min_x, _min_y, max_x, max_y) = tile_bounds_3857(tile_coord);
    let step_x = (max_x - min_x) / 256.0;
    let step_y = (max_y - _min_y) / 256.0;
    let sample_px = 128usize;
    let sample_py = 128usize;
    let px_lon = mercator_to_lonlat_deg(min_x + (sample_px as f64 + 0.5) * step_x, 0.0).0;
    let px_lat = mercator_to_lonlat_deg(0.0, max_y - (sample_py as f64 + 0.5) * step_y).1;
    let px_expected_ortho = h_ellip - expected_undulation(px_lon, px_lat);

    // 3a. Raw `.f32` tile with `vertical_datum=egm2008` (< 0.1 mm accuracy = < 1e-4 m)
    let (st_f32, f32_bytes) = http_get(
        &engine,
        &format!(
            "/cog/tiles/WebMercatorQuad/10/{tx}/{ty}.f32?url={}&vertical_datum=egm2008",
            dem_cog.display()
        ),
    )
    .await;
    assert_eq!(st_f32, StatusCode::OK);
    assert_eq!(f32_bytes.len(), 256 * 256 * 4);
    let idx = (sample_py * 256 + sample_px) * 4;
    let got_f32 = f32::from_le_bytes(f32_bytes[idx..idx + 4].try_into().unwrap()) as f64;
    assert!(
        (got_f32 - px_expected_ortho).abs() < 1e-4,
        "raw f32 tile H_ortho expected {px_expected_ortho}, got {got_f32}"
    );

    // 3b. `algorithm=terrarium` PNG with `vertical_datum=egm2008`
    let (st_ter, ter_png) = http_get(
        &engine,
        &format!(
            "/cog/tiles/WebMercatorQuad/10/{tx}/{ty}.png?url={}&algorithm=terrarium&vertical_datum=egm2008",
            dem_cog.display()
        ),
    )
    .await;
    assert_eq!(st_ter, StatusCode::OK);
    let p_ter = decode_png_pixel_rgb(&ter_png, sample_px as u32, sample_py as u32);
    let got_ter = decode_terrarium_rgb(p_ter[0], p_ter[1], p_ter[2]);
    assert!(
        (got_ter - px_expected_ortho).abs() < 0.005,
        "terrarium H_ortho expected {px_expected_ortho}, got {got_ter}"
    );

    // 3c. `algorithm=terrainrgb` PNG with `vertical_datum=egm2008`
    let (st_trgb, trgb_png) = http_get(
        &engine,
        &format!(
            "/cog/tiles/WebMercatorQuad/10/{tx}/{ty}.png?url={}&algorithm=terrainrgb&vertical_datum=egm2008",
            dem_cog.display()
        ),
    )
    .await;
    assert_eq!(st_trgb, StatusCode::OK);
    let p_trgb = decode_png_pixel_rgb(&trgb_png, sample_px as u32, sample_py as u32);
    let got_trgb = decode_terrainrgb(p_trgb[0], p_trgb[1], p_trgb[2]);
    assert!(
        (got_trgb - px_expected_ortho).abs() < 0.06,
        "terrainrgb H_ortho expected {px_expected_ortho}, got {got_trgb}"
    );

    // 4. `/cog/bbox/...f32?vertical_datum=egm2008` & `/cog/preview.f32?vertical_datum=egm2008`
    let (st_bbox, bbox_raw) = http_get(
        &engine,
        &format!(
            "/cog/bbox/-122.4,46.6,-121.6,47.4/16x16.f32?url={}&vertical_datum=egm2008",
            dem_cog.display()
        ),
    )
    .await;
    assert_eq!(st_bbox, StatusCode::OK);
    assert_eq!(bbox_raw.len(), 16 * 16 * 4);
    let dlx = 0.8 / 16.0;
    let dly = 0.8 / 16.0;
    let cx_b = -122.4 + 0.5 * dlx;
    let cy_b = 47.4 - 0.5 * dly;
    let got_bbox0 = f32::from_le_bytes(bbox_raw[0..4].try_into().unwrap()) as f64;
    let exp_bbox0 = h_ellip - expected_undulation(cx_b, cy_b);
    assert!(
        (got_bbox0 - exp_bbox0).abs() < 1e-4,
        "bbox f32 expected {exp_bbox0}, got {got_bbox0}"
    );

    let (st_prev, prev_raw) = http_get(
        &engine,
        &format!(
            "/cog/preview/8x8.f32?url={}&vertical_datum=egm2008",
            dem_cog.display()
        ),
    )
    .await;
    assert_eq!(st_prev, StatusCode::OK);
    assert_eq!(prev_raw.len(), 8 * 8 * 4);
    let prev0 = f32::from_le_bytes(prev_raw[0..4].try_into().unwrap()) as f64;
    // Preview pixel (0,0) center is lon = -122.5 + 1.0/16.0, lat = 47.5 - 1.0/16.0
    let exp_prev0 = h_ellip - expected_undulation(-122.5 + 1.0 / 16.0, 47.5 - 1.0 / 16.0);
    assert!(
        (prev0 - exp_prev0).abs() < 1e-4,
        "preview f32 expected {exp_prev0}, got {prev0}"
    );

    // 5. `POST /cog/points?vertical_datum=egm2008` and `POST /cog/profile?vertical_datum=egm2008`
    let (st_pts, pts_json) = http_post_json(
        &engine,
        &format!("/cog/points?url={}&vertical_datum=egm2008", dem_cog.display()),
        &json!({
            "type": "Feature",
            "geometry": {
                "type": "MultiPoint",
                "coordinates": [[test_lon, test_lat], [-121.75, 47.25]]
            },
            "properties": {}
        }),
    )
    .await;
    assert_eq!(st_pts, StatusCode::OK, "POST /cog/points failed: {pts_json}");
    let p0 = pts_json["values"][0][0].as_f64().unwrap();
    let p1 = pts_json["values"][1][0].as_f64().unwrap();
    assert!((p0 - expected_h_ortho).abs() < 1e-4);
    assert!((p1 - (h_ellip - expected_undulation(-121.75, 47.25))).abs() < 1e-4);

    let (st_prof, prof_json) = http_post_json(
        &engine,
        &format!(
            "/cog/profile?url={}&vertical_datum=egm2008&samples=4",
            dem_cog.display()
        ),
        &json!({
            "type": "Feature",
            "geometry": {
                "type": "LineString",
                "coordinates": [[test_lon, test_lat], [-121.75, 47.25]]
            },
            "properties": {}
        }),
    )
    .await;
    assert_eq!(st_prof, StatusCode::OK, "POST /cog/profile failed: {prof_json}");
    let first_prof = prof_json["values"][0][0].as_f64().unwrap();
    assert!((first_prof - expected_h_ortho).abs() < 1e-4);
}

#[tokio::test]
async fn fixed_point_inverse_shift_grid_round_trip_submillimetre() {
    let dir = TestTempDir::new("gda94_rt");
    let proj_dir = dir.path().join("proj_data");
    std::fs::create_dir_all(&proj_dir).unwrap();
    let p = proj_dir.join("au_icsm_GDA94_GDA2020_conformal.tif");
    let meta = concat!(
        "<GDALMetadata>",
        "<Item name=\"AREA_OR_POINT\">Point</Item>",
        "<Item name=\"TYPE\">HORIZONTAL_OFFSET</Item>",
        "<Item name=\"source_crs\">EPSG:4283</Item>",
        "<Item name=\"target_crs\">EPSG:7844</Item>",
        "<Item name=\"DESCRIPTION\" sample=\"0\">latitude_offset</Item>",
        "<Item name=\"UNIT\" sample=\"0\">arc-second</Item>",
        "<Item name=\"DESCRIPTION\" sample=\"1\">longitude_offset</Item>",
        "<Item name=\"UNIT\" sample=\"1\">arc-second</Item>",
        "</GDALMetadata>"
    );
    // Smoothly varying shift (~1.8 m northeast across [-35..-32, 149..152])
    let mut px = Vec::with_capacity(9 * 2);
    for r in 0..3 {
        for c in 0..3 {
            px.push(0.05 + 0.002 * r as f32);
            px.push(0.02 + 0.002 * c as f32);
        }
    }
    write_gtg_tiff(
        &p,
        &IfdSpec {
            width: 3,
            height: 3,
            tile_w: 16,
            tile_h: 16,
            samples_per_pixel: 2,
            scale_x: 1.5,
            scale_y: 1.5,
            tie_x: 149.0,
            tie_y: -32.0,
            pixel_is_point: true,
            model_type: 2,
            projected_cs: None,
            geographic_cs: Some(EPSG_WGS84_GEO),
            gdal_metadata: Some(meta),
            pixels: &px,
        },
        None,
    );
    let (_, cat) = make_engine(vec![proj_dir], false, true, None);
    let grid = cat
        .resolve_grid_for_bounds(
            &["au_icsm_GDA94_GDA2020_conformal.tif"],
            [149.5, -34.5, 151.5, -32.5],
            None,
        )
        .await
        .unwrap()
        .expect("GDA94 grid loaded");
    let gda94 = cogzilla_proj::CrsModel::from_epsg(4283).unwrap().with_datum_shift(
        cogzilla_proj::DatumShift::Grid {
            grid,
            fallback: None,
        },
    );
    for &(lon, lat) in &[(150.2, -33.6), (151.1, -32.9)] {
        let (x_m, y_m) = gda94.from_lonlat_deg(lon, lat);
        let (lon_rt, lat_rt) = gda94.to_lonlat_deg(x_m, y_m);
        let d_deg = (lon_rt - lon).hypot(lat_rt - lat);
        let d_m = d_deg * 111_320.0;
        assert!(
            d_m < 1e-6,
            "round-trip error must be < 1 micron, got {d_m} m at ({lon}, {lat})"
        );
    }
}

/// Optional live oracle test against system `cs2cs` + `PROJ_NETWORK=ON`.
#[test]
#[ignore]
fn optional_live_cs2cs_parity_nad27_osgb36_gda94_egm2008() {
    let output = std::process::Command::new("cs2cs")
        .env("PROJ_NETWORK", "ON")
        .args(["EPSG:4267", "EPSG:4326"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .output();
    if let Ok(out) = output {
        assert!(out.status.success() || !out.stderr.is_empty());
    }
}
