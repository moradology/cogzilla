//! Unified local HTTP/1.1 byte-range mock server for `cogzilla-server` integration tests.
#![allow(dead_code)]

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use bytes::Bytes;
use http_body_util::Full;
use hyper::header::CONTENT_LENGTH;
use hyper::service::service_fn;
use hyper::{Method, Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use hyper_util::server::conn::auto::Builder as ConnBuilder;
use tokio::net::TcpListener;
use tokio::sync::RwLock;

#[derive(Clone)]
struct MockFile {
    data: Vec<u8>,
    etag: String,
}

enum MockBackend {
    Single(MockFile),
    Routes(Arc<RwLock<HashMap<String, MockFile>>>),
    Dir { root: PathBuf, strip_run_prefix: bool },
}

/// Recorded HTTP request entry: `(method, path, optional_byte_range)`.
pub type MockRequestLogEntry = (String, String, Option<(u64, u64)>);

/// Statistics and fault injection controls for [`MockHttpRangeServer`] and [`spawn_range_server`].
pub struct RangeMockStats {
    pub requests: AtomicUsize,
    pub get_requests: AtomicU64,
    pub head_requests: AtomicU64,
    pub bytes_sent: AtomicU64,
    pub fail_after_nth_range: AtomicUsize,
    pub return_403: AtomicBool,
    pub slow_delay_ms: AtomicU64,
    pub ranges_requested: Mutex<Vec<(usize, usize)>>,
    pub request_log: Mutex<Vec<MockRequestLogEntry>>,
}

impl RangeMockStats {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            requests: AtomicUsize::new(0),
            get_requests: AtomicU64::new(0),
            head_requests: AtomicU64::new(0),
            bytes_sent: AtomicU64::new(0),
            fail_after_nth_range: AtomicUsize::new(0),
            return_403: AtomicBool::new(false),
            slow_delay_ms: AtomicU64::new(0),
            ranges_requested: Mutex::new(Vec::new()),
            request_log: Mutex::new(Vec::new()),
        })
    }

    pub fn reset(&self) {
        self.requests.store(0, Ordering::SeqCst);
        self.get_requests.store(0, Ordering::SeqCst);
        self.head_requests.store(0, Ordering::SeqCst);
        self.bytes_sent.store(0, Ordering::SeqCst);
        self.ranges_requested.lock().unwrap().clear();
        self.request_log.lock().unwrap().clear();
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

    pub fn count_path_hits(&self, path: &str) -> u64 {
        self.request_log
            .lock()
            .unwrap()
            .iter()
            .filter(|(_, p, _)| p == path)
            .count() as u64
    }

    pub fn count_path_contains(&self, substr: &str) -> usize {
        self.request_log
            .lock()
            .unwrap()
            .iter()
            .filter(|(_, p, _)| p.contains(substr))
            .count()
    }

    pub fn count_range_overlaps(
        &self,
        path: &str,
        span: (usize, usize),
        max_start: Option<usize>,
    ) -> u64 {
        self.request_log
            .lock()
            .unwrap()
            .iter()
            .filter(|(_, p, rng)| {
                if p != path {
                    return false;
                }
                let Some((s, e)) = *rng else { return false };
                let (s, e) = (s as usize, e as usize);
                if let Some(limit) = max_start
                    && s >= limit
                {
                    return false;
                }
                s < span.1 && e >= span.0
            })
            .count() as u64
    }
}

/// Local HTTP/1.1 mock server supporting byte-range requests, ETags, `If-None-Match`,
/// `If-Range`, fault injection, and per-request telemetry.
pub struct MockHttpRangeServer {
    pub base_url: String,
    pub stats: Arc<RangeMockStats>,
    files: Option<Arc<RwLock<HashMap<String, MockFile>>>>,
    handle: tokio::task::JoinHandle<()>,
}

impl MockHttpRangeServer {
    /// Start a multi-route in-memory range server. Add files via [`Self::put`].
    pub async fn start() -> Self {
        let files = Arc::new(RwLock::new(HashMap::new()));
        let (base_url, stats, handle) =
            spawn_server(MockBackend::Routes(Arc::clone(&files))).await;
        Self { base_url, stats, files: Some(files), handle }
    }

    /// Start a directory-backed HTTP server (optionally stripping a leading `run_*/` prefix).
    pub async fn start_dir(root: PathBuf, strip_run_prefix: bool) -> Self {
        let (base_url, stats, handle) =
            spawn_server(MockBackend::Dir { root, strip_run_prefix }).await;
        Self { base_url, stats, files: None, handle }
    }

    /// Insert or replace a file served at `path` (e.g. `"/catalog.parquet"`).
    pub async fn put(&self, path: &str, data: Vec<u8>, etag: &str) -> String {
        let files = self.files.as_ref().expect("put() requires a Routes-backed MockHttpRangeServer");
        files
            .write()
            .await
            .insert(path.into(), MockFile { data, etag: etag.into() });
        format!("{}{path}", self.base_url)
    }

    /// Stop the background accept loop.
    pub fn abort(&self) {
        self.handle.abort();
    }
}

/// Spawn a local HTTP/1.1 byte-range mock server serving `data` under any path.
pub async fn spawn_range_server(data: Vec<u8>, etag: &'static str) -> (String, Arc<RangeMockStats>) {
    let (base_url, stats, _handle) =
        spawn_server(MockBackend::Single(MockFile { data, etag: etag.into() })).await;
    (base_url, stats)
}

async fn spawn_server(
    backend: MockBackend,
) -> (String, Arc<RangeMockStats>, tokio::task::JoinHandle<()>) {
    let stats = RangeMockStats::new();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let backend = Arc::new(backend);
    let stats_c = Arc::clone(&stats);

    let handle = tokio::spawn(async move {
        while let Ok((stream, _)) = listener.accept().await {
            let backend = Arc::clone(&backend);
            let stats = Arc::clone(&stats_c);
            tokio::spawn(async move {
                let svc = service_fn(move |req: Request<hyper::body::Incoming>| {
                    let backend = Arc::clone(&backend);
                    let stats = Arc::clone(&stats);
                    async move { Ok::<_, std::convert::Infallible>(handle_mock_request(req, &backend, &stats).await) }
                });
                let _ = ConnBuilder::new(hyper_util::rt::TokioExecutor::new())
                    .serve_connection(TokioIo::new(stream), svc)
                    .await;
            });
        }
    });

    (format!("http://{addr}"), stats, handle)
}

async fn handle_mock_request(
    req: Request<hyper::body::Incoming>,
    backend: &MockBackend,
    stats: &RangeMockStats,
) -> Response<Full<Bytes>> {
    if stats.return_403.load(Ordering::Relaxed) {
        return Response::builder()
            .status(StatusCode::FORBIDDEN)
            .body(Full::new(Bytes::from_static(b"forbidden")))
            .unwrap();
    }
    let req_n = stats.requests.fetch_add(1, Ordering::Relaxed) + 1;
    let fail_after = stats.fail_after_nth_range.load(Ordering::Relaxed);
    if fail_after > 0 && req_n > fail_after {
        return Response::builder()
            .status(StatusCode::INTERNAL_SERVER_ERROR)
            .body(Full::new(Bytes::from_static(b"injected range failure")))
            .unwrap();
    }
    let delay = stats.slow_delay_ms.load(Ordering::Relaxed);
    if delay > 0 && req_n > 2 {
        tokio::time::sleep(std::time::Duration::from_millis(delay)).await;
    }

    let method = req.method().as_str().to_string();
    let path = req.uri().path().to_string();
    let hdr = |k: &str| {
        req.headers()
            .get(k)
            .and_then(|v| v.to_str().ok())
            .map(str::to_string)
    };
    let (range_h, if_range_h, inm_h, im_h) = (
        hdr("range"),
        hdr("if-range"),
        hdr("if-none-match"),
        hdr("if-match"),
    );
    if req.method() == Method::HEAD {
        stats.head_requests.fetch_add(1, Ordering::SeqCst);
    } else {
        stats.get_requests.fetch_add(1, Ordering::SeqCst);
    }

    let entry = match backend {
        MockBackend::Single(f) => Some(f.clone()),
        MockBackend::Routes(map) => map.read().await.get(&path).cloned(),
        MockBackend::Dir { root, strip_run_prefix } => {
            let trimmed = path.trim_start_matches('/');
            let rel = if *strip_run_prefix {
                match trimmed.split_once('/') {
                    Some((_, rest)) if trimmed.starts_with("run_") => rest,
                    _ => trimmed,
                }
            } else {
                trimmed
            };
            std::fs::read(root.join(rel))
                .ok()
                .map(|data| MockFile { data, etag: "\"dir\"".into() })
        }
    };

    let Some(entry) = entry else {
        stats.request_log.lock().unwrap().push((method, path, None));
        return Response::builder()
            .status(StatusCode::NOT_FOUND)
            .body(Full::new(Bytes::new()))
            .unwrap();
    };

    let has_etag = !entry.etag.is_empty();
    let total = entry.data.len();
    if req.method() == Method::GET
        && has_etag
        && im_h.as_deref().is_some_and(|v| v.trim() != "*" && v.trim() != entry.etag)
    {
        stats.request_log.lock().unwrap().push((method, path, None));
        return Response::builder()
            .status(StatusCode::PRECONDITION_FAILED)
            .header("etag", &entry.etag)
            .body(Full::new(Bytes::new()))
            .unwrap();
    }
    if req.method() == Method::GET
        && has_etag
        && inm_h.as_deref().is_some_and(|v| v.trim() == entry.etag)
    {
        stats.request_log.lock().unwrap().push((method, path, None));
        return Response::builder()
            .status(StatusCode::NOT_MODIFIED)
            .header("etag", &entry.etag)
            .body(Full::new(Bytes::new()))
            .unwrap();
    }

    if req.method() == Method::HEAD {
        stats.request_log.lock().unwrap().push((method, path, None));
        let mut b = Response::builder()
            .status(StatusCode::OK)
            .header(CONTENT_LENGTH, total.to_string())
            .header("accept-ranges", "bytes");
        if has_etag {
            b = b.header("etag", &entry.etag);
        }
        return b.body(Full::new(Bytes::new())).unwrap();
    }

    let parsed_range = range_h.as_deref().and_then(|rng| {
        let spec = rng.strip_prefix("bytes=")?;
        if let Some(suffix_s) = spec.strip_prefix('-') {
            let slen = suffix_s.parse::<usize>().ok()?.min(total);
            (slen > 0).then(|| (total.saturating_sub(slen), total.saturating_sub(1)))
        } else if let Some((s, e)) = spec.split_once('-') {
            let start = s.parse::<usize>().ok()?;
            let end_inc = if e.is_empty() {
                total.saturating_sub(1)
            } else {
                e.parse::<usize>().ok()?.min(total.saturating_sub(1))
            };
            (start <= end_inc && start < total).then_some((start, end_inc))
        } else {
            None
        }
    });
    let mismatch = if_range_h
        .as_deref()
        .is_some_and(|ir| ir.trim() != entry.etag);

    if let Some((start, end_inc)) = parsed_range
        && !mismatch
    {
        stats.ranges_requested.lock().unwrap().push((start, end_inc));
        stats
            .request_log
            .lock()
            .unwrap()
            .push((method, path, Some((start as u64, end_inc as u64))));
        let slice = Bytes::copy_from_slice(&entry.data[start..=end_inc]);
        stats.bytes_sent.fetch_add(slice.len() as u64, Ordering::SeqCst);
        let mut b = Response::builder()
            .status(StatusCode::PARTIAL_CONTENT)
            .header("content-range", format!("bytes {start}-{end_inc}/{total}"))
            .header(CONTENT_LENGTH, slice.len().to_string())
            .header("accept-ranges", "bytes");
        if has_etag {
            b = b.header("etag", &entry.etag);
        }
        return b.body(Full::new(slice)).unwrap();
    }

    stats.request_log.lock().unwrap().push((method, path, None));
    if range_h.is_some() && !mismatch && total > 0 {
        let mut b = Response::builder()
            .status(StatusCode::RANGE_NOT_SATISFIABLE)
            .header("content-range", format!("bytes */{total}"));
        if has_etag {
            b = b.header("etag", &entry.etag);
        }
        return b.body(Full::new(Bytes::new())).unwrap();
    }

    let all = Bytes::from(entry.data);
    stats.bytes_sent.fetch_add(all.len() as u64, Ordering::SeqCst);
    let mut b = Response::builder()
        .status(StatusCode::OK)
        .header(CONTENT_LENGTH, all.len().to_string())
        .header("accept-ranges", "bytes");
    if has_etag {
        b = b.header("etag", &entry.etag);
    }
    b.body(Full::new(all)).unwrap()
}
