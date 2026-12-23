//! Shared RAII temp-file / synthetic GeoTIFF fixtures and HTTP router test helpers for `http::*`.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bytes::Bytes;
use cogzilla_tiff::geotiff::{GeoTiffGridSpec, write_geotiff_typed_f64};
use cogzilla_tiler::SampleType;
use hyper::{HeaderMap, Method, Request, Response, StatusCode};

use crate::engine::TileEngine;
use crate::http::handle_bytes_request;

static NEXT_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

pub(crate) struct TempTestFile {
    pub(crate) path: PathBuf,
}

impl TempTestFile {
    pub(crate) fn write_bytes(tag: &str, ext: &str, bytes: &[u8]) -> Self {
        let id = NEXT_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "cogzilla_http_{tag}_{}_{id}.{ext}",
            std::process::id()
        ));
        std::fs::write(&path, bytes).expect("write temp test file");
        Self { path }
    }

    pub(crate) fn write_json(tag: &str, value: &serde_json::Value) -> Self {
        Self::write_bytes(
            tag,
            "json",
            &serde_json::to_vec(value).expect("serialize test json"),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn write_geotiff(
        tag: &str,
        epsg: u16,
        bounds: [f64; 4],
        bands: usize,
        sample_type: SampleType,
        values: &[f64],
        w: u32,
        h: u32,
    ) -> Self {
        let tif = write_geotiff_typed_f64(
            values,
            bands,
            sample_type,
            GeoTiffGridSpec::uncompressed(w, h, bounds, epsg, false),
        );
        Self::write_bytes(tag, "tif", tif.as_ref())
    }

    /// Reserve a unique path (nothing written yet); the file, if created, is removed on drop.
    pub(crate) fn reserve(tag: &str, ext: &str) -> Self {
        let id = NEXT_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "cogzilla_http_{tag}_{}_{id}.{ext}",
            std::process::id()
        ));
        Self { path }
    }

    pub(crate) fn url(&self) -> String {
        self.path.to_string_lossy().into_owned()
    }

    pub(crate) fn path_str(&self) -> String {
        self.url()
    }
}

impl std::ops::Deref for TempTestFile {
    type Target = Path;
    fn deref(&self) -> &Path {
        &self.path
    }
}

impl AsRef<Path> for TempTestFile {
    fn as_ref(&self) -> &Path {
        &self.path
    }
}

/// Full-world EPSG:3857 bounds used by most synthetic single-band f32 fixtures.
pub(crate) const WORLD_3857: f64 = 20_037_508.342_789_244_f64;

/// Write a single-band f32 (`raw` = LE bytes) full-world EPSG:3857 GeoTIFF at `path`.
pub(crate) fn write_f32_3857(path: impl AsRef<Path>, w: u32, h: u32, raw: &[u8]) {
    let bbox = [-WORLD_3857, -WORLD_3857, WORLD_3857, WORLD_3857];
    std::fs::write(
        path,
        cogzilla_tiff::geotiff::encode_geotiff_f32(w, h, raw, bbox, 3857, false),
    )
    .expect("write f32 test geotiff");
}

impl Drop for TempTestFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

pub(crate) async fn send(
    engine: &Arc<TileEngine>,
    method: Method,
    uri: &str,
    headers: &[(&str, &str)],
    body: impl Into<Bytes>,
) -> Response<Bytes> {
    let mut rb = Request::builder().method(method).uri(uri);
    for &(k, v) in headers {
        rb = rb.header(k, v);
    }
    let req = rb.body(body.into()).expect("build test request");
    handle_bytes_request(Arc::clone(engine), req).await
}

pub(crate) async fn send_req(
    engine: &Arc<TileEngine>,
    method: Method,
    uri: &str,
    headers: &[(&str, &str)],
    body: impl Into<Bytes>,
) -> (StatusCode, HeaderMap, Bytes) {
    let (parts, body) = send(engine, method, uri, headers, body).await.into_parts();
    (parts.status, parts.headers, body)
}

pub(crate) async fn get(engine: &Arc<TileEngine>, uri: &str) -> (StatusCode, HeaderMap, Bytes) {
    send_req(engine, Method::GET, uri, &[], Bytes::new()).await
}

#[cfg(feature = "pgstac")]
pub(crate) fn pairs(items: &[(&str, &str)]) -> Vec<(String, String)> {
    items
        .iter()
        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
        .collect()
}
