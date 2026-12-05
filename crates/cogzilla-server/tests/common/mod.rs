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

/// Parsed NumPy `.npy` (v1 or v2) payload.
pub struct ParsedNpy<'a> {
    pub header: &'a str,
    pub descr: String,
    pub shape: Vec<usize>,
    pub body: &'a [u8],
}

impl ParsedNpy<'_> {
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
    let d_end = d_start + header[d_start..].find('\'').expect("closing quote for descr");
    let descr = header[d_start..d_end].to_string();

    let shape_key = "'shape': (";
    let s_start = header.find(shape_key).expect("shape in npy header") + shape_key.len();
    let s_end = s_start + header[s_start..].find(')').expect("closing paren for shape");
    let shape: Vec<usize> = header[s_start..s_end]
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<usize>().expect("shape dim"))
        .collect();

    ParsedNpy {
        header,
        descr,
        shape,
        body: &bytes[start..],
    }
}

/// Decode a float32 NumPy `.npy` (v1 or v2) payload into a flat `Vec<f32>`.
pub fn decode_npy_f32(bytes: &[u8]) -> Vec<f32> {
    parse_npy(bytes).as_f32()
}

/// Decode a `(2, H, W)` `<f4` `.npy` payload into `(band0, mask)`.
pub fn decode_npy_f32_2band(bytes: &[u8], expected_h: usize, expected_w: usize) -> (Vec<f32>, Vec<f32>) {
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
    assert_eq!(parsed.body.len() % 2, 0, "expected (2, H, W) band+mask body");
    parsed.body[..parsed.body.len() / 2].to_vec()
}

/// Element byte width for common `.npy` dtype descriptors.
pub fn npy_elem_bytes(descr: &str) -> usize {
    match descr {
        "<i4" | "<u4" | "<f4" => 4,
        "<i8" | "<u8" | "<f8" => 8,
        other => panic!("unexpected npy descr: {other}"),
    }
}

/// Decode a single little-endian `.npy` element as `f64`.
pub fn read_npy_elem_as_f64(descr: &str, chunk: &[u8]) -> f64 {
    match descr {
        "<i4" => f64::from(i32::from_le_bytes(chunk.try_into().unwrap())),
        "<u4" => f64::from(u32::from_le_bytes(chunk.try_into().unwrap())),
        "<f8" => f64::from_le_bytes(chunk.try_into().unwrap()),
        "<i8" => i64::from_le_bytes(chunk.try_into().unwrap()) as f64,
        "<u8" => u64::from_le_bytes(chunk.try_into().unwrap()) as f64,
        other => panic!("unexpected npy descr: {other}"),
    }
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

/// Parameters for [`write_zarr_v3_array_raw`].
pub struct ZarrV3ArraySpec<'a> {
    pub name: &'a str,
    pub shape: &'a [usize],
    pub dtype: &'a str,
    pub dims: &'a [&'a str],
    pub fill: Value,
    pub extra_attrs: Option<Value>,
}

/// Write a single-chunk Zarr v3 array (`c/0/.../0`) from raw little-endian bytes.
pub fn write_zarr_v3_array_raw(dir: &Path, spec: &ZarrV3ArraySpec<'_>, raw: &[u8]) {
    let ZarrV3ArraySpec {
        name,
        shape,
        dtype,
        dims,
        ref fill,
        ref extra_attrs,
    } = *spec;
    let var_dir = dir.join(name);
    let zeros: Vec<&str> = vec!["0"; shape.len()];
    let chunk_path = var_dir.join(format!("c/{}", zeros.join("/")));
    fs::create_dir_all(chunk_path.parent().unwrap()).unwrap();
    let mut attrs = json!({ "_ARRAY_DIMENSIONS": dims });
    if let Some(Value::Object(map)) = extra_attrs {
        let obj = attrs.as_object_mut().unwrap();
        for (k, v) in map {
            obj.insert(k.clone(), v.clone());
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
