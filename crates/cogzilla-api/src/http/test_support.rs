//! Shared RAII temp-file / synthetic GeoTIFF fixtures and HTTP router test helpers for `http::*`.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bytes::Bytes;
use cogzilla_tiff::geotiff::{GeoTiffGridSpec, write_geotiff_typed_f64};
use cogzilla_tiler::SampleType;
use hyper::{HeaderMap, Method, Request, StatusCode};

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

    pub(crate) fn url(&self) -> String {
        self.path.to_string_lossy().into_owned()
    }

    pub(crate) fn path_str(&self) -> String {
        self.url()
    }
}

impl Drop for TempTestFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

pub(crate) async fn send_req(
    engine: &Arc<TileEngine>,
    method: Method,
    uri: &str,
    headers: &[(&str, &str)],
    body: impl Into<Bytes>,
) -> (StatusCode, HeaderMap, Bytes) {
    let mut rb = Request::builder().method(method).uri(uri);
    for &(k, v) in headers {
        rb = rb.header(k, v);
    }
    let req = rb.body(body.into()).expect("build test request");
    let resp = handle_bytes_request(Arc::clone(engine), req).await;
    let (status, hdrs) = (resp.status(), resp.headers().clone());
    (status, hdrs, resp.into_body())
}
