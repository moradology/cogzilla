//! Unified local HTTP/1.1 byte-range mock server for `cogzilla-server` integration tests.
#![allow(dead_code)]

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use cogzilla_io::test_http::{MockHttpServer, MockRequest, MockResponse};
use tokio::sync::RwLock;

#[derive(Clone)]
struct MockFile {
    data: Vec<u8>,
    etag: String,
}

enum MockBackend {
    Single(MockFile),
    Routes(Arc<RwLock<HashMap<String, MockFile>>>),
    Dir {
        root: PathBuf,
        strip_run_prefix: bool,
    },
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
        self.ranges_requested
            .lock()
            .unwrap()
            .iter()
            .map(|&(s, e_inc)| {
                ((e_inc as u64 + 1).min(span.1)).saturating_sub((s as u64).max(span.0))
            })
            .sum()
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
                max_start.is_none_or(|limit| s < limit) && s < span.1 && e >= span.0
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
    server: MockHttpServer,
}

impl MockHttpRangeServer {
    /// Start a multi-route in-memory range server. Add files via [`Self::put`].
    pub async fn start() -> Self {
        let files = Arc::new(RwLock::new(HashMap::new()));
        let (server, stats) = spawn_server(MockBackend::Routes(Arc::clone(&files))).await;
        Self {
            base_url: server.url(),
            stats,
            files: Some(files),
            server,
        }
    }

    /// Start a directory-backed HTTP server (optionally stripping a leading `run_*/` prefix).
    pub async fn start_dir(root: PathBuf, strip_run_prefix: bool) -> Self {
        let (server, stats) = spawn_server(MockBackend::Dir {
            root,
            strip_run_prefix,
        })
        .await;
        Self {
            base_url: server.url(),
            stats,
            files: None,
            server,
        }
    }

    /// Insert or replace a file served at `path` (e.g. `"/catalog.parquet"`).
    pub async fn put(&self, path: &str, data: Vec<u8>, etag: &str) -> String {
        let files = self
            .files
            .as_ref()
            .expect("put() requires a Routes-backed MockHttpRangeServer");
        files.write().await.insert(
            path.into(),
            MockFile {
                data,
                etag: etag.into(),
            },
        );
        format!("{}{path}", self.base_url)
    }

    /// Stop the background accept loop.
    pub fn abort(&self) {
        self.server.abort();
    }
}

/// Spawn a local HTTP/1.1 byte-range mock server serving `data` under any path.
pub async fn spawn_range_server(
    data: Vec<u8>,
    etag: &'static str,
) -> (String, Arc<RangeMockStats>) {
    let (server, stats) = spawn_server(MockBackend::Single(MockFile {
        data,
        etag: etag.into(),
    }))
    .await;
    let base_url = server.url();
    std::mem::forget(server);
    (base_url, stats)
}

async fn spawn_server(backend: MockBackend) -> (MockHttpServer, Arc<RangeMockStats>) {
    let stats = RangeMockStats::new();
    let backend = Arc::new(backend);
    let stats_c = Arc::clone(&stats);
    let server = MockHttpServer::spawn_async(move |req| {
        let backend = Arc::clone(&backend);
        let stats = Arc::clone(&stats_c);
        async move { handle_mock_request(&req, &backend, &stats).await }
    })
    .await;
    (server, stats)
}

async fn handle_mock_request(
    req: &MockRequest,
    backend: &MockBackend,
    stats: &RangeMockStats,
) -> MockResponse {
    if stats.return_403.load(Ordering::Relaxed) {
        return MockResponse::status(403, b"forbidden");
    }
    let req_n = stats.requests.fetch_add(1, Ordering::Relaxed) + 1;
    let fail_after = stats.fail_after_nth_range.load(Ordering::Relaxed);
    if fail_after > 0 && req_n > fail_after {
        return MockResponse::status(500, b"injected range failure");
    }
    let delay = stats.slow_delay_ms.load(Ordering::Relaxed);
    if delay > 0 && req_n > 2 {
        tokio::time::sleep(std::time::Duration::from_millis(delay)).await;
    }

    let is_head = req.method == "HEAD";
    let is_get = req.method == "GET";
    if is_head {
        stats.head_requests.fetch_add(1, Ordering::SeqCst);
    } else {
        stats.get_requests.fetch_add(1, Ordering::SeqCst);
    }

    let entry = match backend {
        MockBackend::Single(f) => Some(f.clone()),
        MockBackend::Routes(map) => map.read().await.get(&req.path).cloned(),
        MockBackend::Dir {
            root,
            strip_run_prefix,
        } => {
            let trimmed = req.path.trim_start_matches('/');
            let rel = if *strip_run_prefix {
                match trimmed.split_once('/') {
                    Some((_, rest)) if trimmed.starts_with("run_") => rest,
                    _ => trimmed,
                }
            } else {
                trimmed
            };
            std::fs::read(root.join(rel)).ok().map(|data| MockFile {
                data,
                etag: "\"dir\"".into(),
            })
        }
    };

    let log_req = |rng: Option<(u64, u64)>| {
        stats
            .request_log
            .lock()
            .unwrap()
            .push((req.method.clone(), req.path.clone(), rng));
    };

    let Some(entry) = entry else {
        log_req(None);
        return MockResponse::status(404, []);
    };

    let with_etag = |resp: MockResponse| {
        if entry.etag.is_empty() {
            resp
        } else {
            resp.header("etag", &entry.etag)
        }
    };

    let has_etag = !entry.etag.is_empty();
    let total = entry.data.len();
    if is_get
        && has_etag
        && req
            .header("if-match")
            .is_some_and(|v| v.trim() != "*" && v.trim() != entry.etag)
    {
        log_req(None);
        return with_etag(MockResponse::status(412, []));
    }
    if is_get
        && has_etag
        && req
            .header("if-none-match")
            .is_some_and(|v| v.trim() == entry.etag)
    {
        log_req(None);
        return with_etag(MockResponse::status(304, []));
    }
    if is_head {
        log_req(None);
        return with_etag(
            MockResponse::ok([])
                .header("content-length", total.to_string())
                .header("accept-ranges", "bytes"),
        );
    }

    let mismatch = req
        .header("if-range")
        .is_some_and(|ir| ir.trim() != entry.etag);
    if let Some((start, end_inc)) = req.range_span(total)
        && !mismatch
    {
        stats
            .ranges_requested
            .lock()
            .unwrap()
            .push((start, end_inc));
        log_req(Some((start as u64, end_inc as u64)));
        let slice = &entry.data[start..=end_inc];
        stats
            .bytes_sent
            .fetch_add(slice.len() as u64, Ordering::SeqCst);
        return with_etag(
            MockResponse::partial(slice, start, end_inc, total).header("accept-ranges", "bytes"),
        );
    }

    log_req(None);
    if req.header("range").is_some() && !mismatch && total > 0 {
        return with_etag(
            MockResponse::status(416, []).header("content-range", format!("bytes */{total}")),
        );
    }

    stats.bytes_sent.fetch_add(total as u64, Ordering::SeqCst);
    with_etag(MockResponse::ok(entry.data).header("accept-ranges", "bytes"))
}
