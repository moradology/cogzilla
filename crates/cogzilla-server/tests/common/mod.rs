//! Shared helpers for `cogzilla-server` integration tests.
#![allow(dead_code)]

mod mock_http;
mod tiff;
#[allow(unused_imports)]
pub use mock_http::*;
#[allow(unused_imports)]
pub use tiff::*;

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bytes::Bytes;
use cogzilla_server::engine::TileEngine;
use cogzilla_server::http::handle_request;
use http_body_util::{BodyExt, Full};
use hyper::{HeaderMap, Request, StatusCode};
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

/// RAII temporary directory deleted on drop.
pub struct TempDir(PathBuf);

impl TempDir {
    pub fn new(tag: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let p =
            std::env::temp_dir().join(format!("cogzilla_itest_{tag}_{}_{id}", std::process::id()));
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

    /// Write `contents` to `name` inside the directory and return its path.
    pub fn write(&self, name: &str, contents: impl AsRef<[u8]>) -> PathBuf {
        let p = self.0.join(name);
        fs::write(&p, contents).unwrap();
        p
    }

    pub fn write_json(&self, name: &str, val: &Value) -> PathBuf {
        self.write(name, serde_json::to_vec(val).unwrap())
    }
}

impl std::ops::Deref for TempDir {
    type Target = Path;
    fn deref(&self) -> &Path {
        &self.0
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
    TestResp {
        status,
        headers,
        body,
    }
}

pub async fn get(engine: &Arc<TileEngine>, uri: &str) -> TestResp {
    send(engine, "GET", uri, &[], None).await
}

/// Body of a `GET` that must answer 200.
pub async fn get_ok_bytes(engine: &Arc<TileEngine>, uri: &str) -> Bytes {
    let r = get(engine, uri).await;
    assert_eq!(
        r.status,
        StatusCode::OK,
        "GET {uri} failed ({}): {}",
        r.status,
        String::from_utf8_lossy(&r.body)
    );
    r.body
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
    assert_eq!(
        r.status,
        StatusCode::OK,
        "GET {uri} failed: {}",
        String::from_utf8_lossy(&r.body)
    );
    r.json()
}

pub async fn post_json(engine: &Arc<TileEngine>, uri: &str, body: &Value) -> (StatusCode, Value) {
    let bytes = Bytes::from(serde_json::to_vec(body).unwrap());
    let r = send(
        engine,
        "POST",
        uri,
        &[("content-type", "application/json")],
        Some(bytes),
    )
    .await;
    (r.status, r.json())
}

/// JSON body of a `POST` that must answer 200.
pub async fn post_ok_json(engine: &Arc<TileEngine>, uri: &str, body: &Value) -> Value {
    let (st, v) = post_json(engine, uri, body).await;
    assert_eq!(st, StatusCode::OK, "POST {uri} failed: {v}");
    v
}

pub async fn post_json_raw(engine: &Arc<TileEngine>, uri: &str, body: &Value) -> TestResp {
    let bytes = Bytes::from(serde_json::to_vec(body).unwrap());
    send(
        engine,
        "POST",
        uri,
        &[("content-type", "application/json")],
        Some(bytes),
    )
    .await
}

pub async fn spawn_http_server(engine: Arc<TileEngine>) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = cogzilla_server::serve_listener(engine, listener).await;
    });
    format!("http://{addr}")
}

/// Decode an 8-bit non-interlaced PNG (grayscale, RGB, palette+tRNS, gray+alpha, RGBA) to `(w, h, rgba)`.
pub fn decode_png_rgba(png: &[u8]) -> (u32, u32, Vec<u8>) {
    cogzilla_codec::decode_png_rgba(png).expect("decode PNG")
}

/// Parsed NumPy `.npy` (v1 or v2) payload.
pub struct ParsedNpy<'a> {
    pub header: std::borrow::Cow<'a, str>,
    pub descr: String,
    pub shape: Vec<usize>,
    pub body: std::borrow::Cow<'a, [u8]>,
}

impl ParsedNpy<'_> {
    /// Detach from the input buffer.
    pub fn into_owned(self) -> ParsedNpy<'static> {
        ParsedNpy {
            header: self.header.into_owned().into(),
            descr: self.descr,
            shape: self.shape,
            body: self.body.into_owned().into(),
        }
    }

    /// All samples widened to `f64`, for any supported dtype.
    pub fn to_f64_lossy(&self) -> Vec<f64> {
        let step = npy_elem_bytes(&self.descr);
        self.body
            .chunks_exact(step)
            .map(|c| read_npy_elem_as_f64(&self.descr, c))
            .collect()
    }

    /// All samples narrowed to `f32`, for any supported dtype.
    pub fn to_f32_lossy(&self) -> Vec<f32> {
        self.to_f64_lossy().into_iter().map(|v| v as f32).collect()
    }

    pub fn as_f32(&self) -> Vec<f32> {
        assert!(
            self.descr == "<f4" || self.descr == "float32",
            "expected float32 NPY header, got {}",
            self.header
        );
        self.body
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    pub fn as_f64(&self) -> Vec<f64> {
        assert!(
            self.descr == "<f8" || self.descr == "float64",
            "expected float64 NPY header, got {}",
            self.header
        );
        self.body
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    pub fn as_i32(&self) -> Vec<i32> {
        assert_eq!(
            self.descr, "<i4",
            "expected int32 NPY header, got {}",
            self.header
        );
        self.body
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    pub fn as_u32(&self) -> Vec<u32> {
        assert_eq!(
            self.descr, "<u4",
            "expected uint32 NPY header, got {}",
            self.header
        );
        self.body
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }
}

/// Parse a NumPy `.npy` (v1 or v2) payload into its header, dtype descriptor, shape, and raw body.
pub fn parse_npy(bytes: &[u8]) -> ParsedNpy<'_> {
    assert!(
        bytes.len() >= 10 && &bytes[..6] == b"\x93NUMPY",
        "response must start with \\x93NUMPY header (len={}, first16={:?})",
        bytes.len(),
        &bytes[..bytes.len().min(16)]
    );
    let (hdr_len, start) = if bytes[6] == 1 {
        let n = usize::from(u16::from_le_bytes([bytes[8], bytes[9]]));
        (n, 10 + n)
    } else {
        let n = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        (n, 12 + n)
    };
    let header = std::str::from_utf8(&bytes[start - hdr_len..start]).expect("utf8 npy header");

    let descr_key = "'descr': '";
    let d_start = header.find(descr_key).expect("descr in npy header") + descr_key.len();
    let d_end = d_start
        + header[d_start..]
            .find('\'')
            .expect("closing quote for descr");
    let descr = header[d_start..d_end].to_string();

    let shape_key = "'shape': (";
    let s_start = header.find(shape_key).expect("shape in npy header") + shape_key.len();
    let s_end = s_start
        + header[s_start..]
            .find(')')
            .expect("closing paren for shape");
    let shape: Vec<usize> = header[s_start..s_end]
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<usize>().expect("shape dim"))
        .collect();

    ParsedNpy {
        header: header.into(),
        descr,
        shape,
        body: bytes[start..].into(),
    }
}

/// Decode a float32 NumPy `.npy` (v1 or v2) payload into a flat `Vec<f32>`.
pub fn decode_npy_f32(bytes: &[u8]) -> Vec<f32> {
    parse_npy(bytes).as_f32()
}

/// Decode a `(2, H, W)` `<f4` `.npy` payload into `(band0, mask)`.
pub fn decode_npy_f32_2band(
    bytes: &[u8],
    expected_h: usize,
    expected_w: usize,
) -> (Vec<f32>, Vec<f32>) {
    let npy = parse_npy(bytes);
    assert_eq!(
        npy.shape,
        [2, expected_h, expected_w],
        "unexpected NPY shape in header: {}",
        npy.header
    );
    let plane_len = expected_h * expected_w;
    assert_eq!(npy.body.len(), 2 * plane_len * size_of::<f32>());
    let vals = npy.as_f32();
    (vals[..plane_len].to_vec(), vals[plane_len..].to_vec())
}

/// Decode band 0 of a 2-plane `|u1` `.npy` payload (`shape = (2, H, W)`).
pub fn parse_u8_npy_band0(npy: &[u8]) -> Vec<u8> {
    let parsed = parse_npy(npy);
    assert_eq!(
        parsed.descr, "|u1",
        "expected |u1 .npy response, got header: {}",
        parsed.header
    );
    assert_eq!(
        parsed.body.len() % 2,
        0,
        "expected (2, H, W) band+mask body"
    );
    parsed.body[..parsed.body.len() / 2].to_vec()
}

/// Element byte width for common `.npy` dtype descriptors.
pub fn npy_elem_bytes(descr: &str) -> usize {
    match descr {
        "|u1" | "|i1" => 1,
        "<u2" | "<i2" => 2,
        "<i4" | "<u4" | "<f4" => 4,
        "<i8" | "<u8" | "<f8" => 8,
        other => panic!("unexpected npy descr: {other}"),
    }
}

/// Decode a single little-endian `.npy` element as `f64`.
pub fn read_npy_elem_as_f64(descr: &str, chunk: &[u8]) -> f64 {
    match descr {
        "|u1" => f64::from(chunk[0]),
        "|i1" => f64::from(chunk[0] as i8),
        "<u2" => f64::from(u16::from_le_bytes(chunk.try_into().unwrap())),
        "<i2" => f64::from(i16::from_le_bytes(chunk.try_into().unwrap())),
        "<i4" => f64::from(i32::from_le_bytes(chunk.try_into().unwrap())),
        "<u4" => f64::from(u32::from_le_bytes(chunk.try_into().unwrap())),
        "<f4" => f64::from(f32::from_le_bytes(chunk.try_into().unwrap())),
        "<f8" => f64::from_le_bytes(chunk.try_into().unwrap()),
        "<i8" => i64::from_le_bytes(chunk.try_into().unwrap()) as f64,
        "<u8" => u64::from_le_bytes(chunk.try_into().unwrap()) as f64,
        other => panic!("unexpected npy descr: {other}"),
    }
}

/// Write a 2D chunked Float32 EPSG:4326 Zarr v3 store with 1D `x`/`y` coordinates.
pub fn write_zarr_v3_f32_4326(
    dir: &Path,
    var: &str,
    grid: Grid4326,
    chunk_size: (u32, u32),
    val_at: impl Fn(u32, u32) -> f32,
) {
    let Grid4326 {
        width,
        height,
        origin_lon,
        origin_lat,
        px_w,
        px_h,
    } = grid;
    let (chunk_w, chunk_h) = chunk_size;
    let xs: Vec<f64> = (0..width)
        .map(|i| origin_lon + (i as f64 + 0.5) * px_w)
        .collect();
    let ys: Vec<f64> = (0..height)
        .map(|i| origin_lat - (i as f64 + 0.5) * px_h)
        .collect();
    let mut b = cogzilla_zarr::fixture::ZarrFixtureBuilder::v3()
        .coord_f64(
            "x",
            &xs,
            json!({"standard_name": "longitude", "units": "degrees_east"}),
        )
        .coord_f64(
            "y",
            &ys,
            json!({"standard_name": "latitude", "units": "degrees_north"}),
        )
        .array_meta(
            var,
            &[u64::from(height), u64::from(width)],
            &[u64::from(chunk_h), u64::from(chunk_w)],
            "float32",
            &["y", "x"],
            json!("NaN"),
            json!({
                "_ARRAY_DIMENSIONS": ["y", "x"],
                "crs": "EPSG:4326",
                "transform": [px_w, 0.0, origin_lon, 0.0, -px_h, origin_lat]
            }),
        );
    for ty in 0..height.div_ceil(chunk_h) {
        for tx in 0..width.div_ceil(chunk_w) {
            let mut raw = Vec::with_capacity((chunk_w * chunk_h * 4) as usize);
            for py in 0..chunk_h {
                for px in 0..chunk_w {
                    let (gx, gy) = (tx * chunk_w + px, ty * chunk_h + py);
                    let v = if gx < width && gy < height {
                        val_at(gx, gy)
                    } else {
                        f32::NAN
                    };
                    raw.extend_from_slice(&v.to_le_bytes());
                }
            }
            b = b.chunk(var, &[ty as usize, tx as usize], raw);
        }
    }
    b.write_to_dir(dir);
}

/// Write a minimal valid STAC Item JSON file referencing local GeoTIFF assets.
pub fn write_stac_item_json(path: &Path, id: &str, bbox: [f64; 4], assets: &[(&str, &Path)]) {
    let mut assets_map = serde_json::Map::new();
    for (name, asset_path) in assets {
        assets_map.insert(
            (*name).to_string(),
            json!({
                "href": asset_path.to_string_lossy(),
                "type": "image/tiff; application=geotiff",
                "roles": ["data"]
            }),
        );
    }
    let item = json!({
        "type": "Feature",
        "stac_version": "1.0.0",
        "id": id,
        "bbox": bbox,
        "geometry": {
            "type": "Polygon",
            "coordinates": [[
                [bbox[0], bbox[1]],
                [bbox[2], bbox[1]],
                [bbox[2], bbox[3]],
                [bbox[0], bbox[3]],
                [bbox[0], bbox[1]]
            ]]
        },
        "properties": { "datetime": "2024-01-01T00:00:00Z" },
        "assets": assets_map
    });
    fs::write(path, serde_json::to_vec(&item).unwrap()).unwrap();
}

/// Run an async test body on an 8 MiB-stack thread with a current-thread runtime.
pub fn run_with_stack<F, Fut>(f: F)
where
    F: FnOnce() -> Fut + Send + 'static,
    Fut: std::future::Future<Output = ()>,
{
    std::thread::Builder::new()
        .stack_size(8 * 1024 * 1024)
        .spawn(move || {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("tokio rt")
                .block_on(f());
        })
        .expect("spawn test thread")
        .join()
        .unwrap();
}

/// Like [`run_with_stack`] but takes an already-built future.
pub fn run_on_large_stack<Fut>(fut: Fut)
where
    Fut: std::future::Future<Output = ()> + Send + 'static,
{
    run_with_stack(move || fut);
}

/// MosaicJSON quadkey for `t` (one base-4 digit per zoom level).
pub fn quadkey(t: cogzilla_proj::TileCoord) -> String {
    (0..t.z)
        .rev()
        .map(|i| char::from(b'0' + u8::from(t.x >> i & 1 == 1) + 2 * u8::from(t.y >> i & 1 == 1)))
        .collect()
}

/// MosaicJSON 0.0.3 document listing `scenes` for the single quadkey of `tile`.
pub fn mosaicjson_doc(tile: cogzilla_proj::TileCoord, scenes: &[&Path]) -> Value {
    let scenes: Vec<_> = scenes.iter().map(|p| p.to_string_lossy()).collect();
    json!({
        "mosaicjson": "0.0.3",
        "minzoom": tile.z,
        "maxzoom": tile.z,
        "quadkey_zoom": tile.z,
        "bounds": [-180.0, -85.0511287798066, 180.0, 85.0511287798066],
        "tiles": { quadkey(tile): scenes }
    })
}

pub fn single_scene_mosaicjson_doc(tile: cogzilla_proj::TileCoord, cog_path: &Path) -> Value {
    mosaicjson_doc(tile, &[cog_path])
}

pub fn two_scene_mosaicjson_doc(tile: cogzilla_proj::TileCoord, s1: &Path, s2: &Path) -> Value {
    mosaicjson_doc(tile, &[s1, s2])
}

/// Single-band Float32 EPSG:4326 GeoTIFF filled with a constant `val`.
pub fn mk_single_band_tif(bbox: [f64; 4], w: u32, h: u32, val: f32) -> Vec<u8> {
    GeoTiffBuilder::new(w, h)
        .geo_4326_bbox(bbox)
        .pixels_f32(&vec![val; (w as usize) * (h as usize)])
        .build()
}

/// Center pixel of a 256x256 little-endian f32 raw tile body.
pub fn center_f32_pixel(body: &[u8]) -> f32 {
    assert!(
        body.len() >= 256 * 256 * 4,
        "expected at least 256x256 f32 pixels, got {} bytes",
        body.len()
    );
    let idx = (128 * 256 + 128) * 4;
    f32::from_le_bytes([body[idx], body[idx + 1], body[idx + 2], body[idx + 3]])
}
