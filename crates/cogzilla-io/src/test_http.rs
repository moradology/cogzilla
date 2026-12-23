//! Local HTTP/1.1 mock server for unit and integration tests (`test-util` feature).
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::VecDeque;
use std::future::Future;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

/// Parsed incoming HTTP/1.1 request passed to a [`MockHttpServer`] handler.
#[derive(Debug, Clone)]
pub struct MockRequest {
    /// Request method (e.g. `"GET"`, `"POST"`, `"HEAD"`).
    pub method: String,
    /// Request target path (without query string).
    pub path: String,
    /// Query string (without leading `?`), or empty if none.
    pub query: String,
    /// Raw request line + headers + body decoded as UTF-8 (lossy).
    pub raw: String,
    /// Parsed header `(name, value)` pairs.
    pub headers: Vec<(String, String)>,
}

impl MockRequest {
    /// Reconstruct the raw request target (`path` or `path?query`).
    #[must_use]
    pub fn target(&self) -> String {
        if self.query.is_empty() {
            self.path.clone()
        } else {
            format!("{}?{}", self.path, self.query)
        }
    }

    /// Look up the first header matching `name` (ASCII case-insensitive).
    #[must_use]
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    /// Parse an HTTP `Range: bytes=start-end` or suffix `bytes=-N` header clamped to `total`.
    #[must_use]
    pub fn range_span(&self, total: usize) -> Option<(usize, usize)> {
        if total == 0 {
            return None;
        }
        let val = self.header("range")?.strip_prefix("bytes=")?;
        if let Some(suffix) = val.strip_prefix('-') {
            let n = suffix.parse::<usize>().ok()?;
            if n == 0 {
                return None;
            }
            let start = total.saturating_sub(n);
            return Some((start, total - 1));
        }
        let (a, b) = val.split_once('-')?;
        let start = a.parse::<usize>().ok()?;
        let end = if b.is_empty() {
            total - 1
        } else {
            b.parse::<usize>().ok()?.min(total - 1)
        };
        (start <= end).then_some((start, end))
    }
}

/// HTTP/1.1 response returned by a [`MockHttpServer`] handler.
#[derive(Debug, Clone)]
pub struct MockResponse {
    /// HTTP status code (e.g. `200`, `206`, `403`, `416`, `503`).
    pub status: u16,
    /// Additional response headers.
    pub headers: Vec<(String, String)>,
    /// Response body bytes.
    pub body: Vec<u8>,
}

impl MockResponse {
    /// Create a response with the given status code and body.
    #[must_use]
    pub fn status(status: u16, body: impl Into<Vec<u8>>) -> Self {
        Self {
            status,
            headers: Vec::new(),
            body: body.into(),
        }
    }

    /// Create a `200 OK` response with the given body.
    #[must_use]
    pub fn ok(body: impl Into<Vec<u8>>) -> Self {
        Self::status(200, body)
    }

    /// Create a `206 Partial Content` response with `Content-Range: bytes {start}-{end_inc}/{total}`.
    #[must_use]
    pub fn partial(slice: impl Into<Vec<u8>>, start: usize, end_inc: usize, total: usize) -> Self {
        Self::status(206, slice).header("Content-Range", format!("bytes {start}-{end_inc}/{total}"))
    }

    /// Serve `data` honoring an optional HTTP `Range` header (`206`, `416`, or `200`).
    #[must_use]
    pub fn range_bytes(req: &MockRequest, data: &[u8]) -> Self {
        if req.header("range").is_some() {
            match req.range_span(data.len()) {
                Some((s, e)) => Self::partial(&data[s..=e], s, e, data.len()),
                None => Self::status(416, []),
            }
        } else {
            Self::ok(data)
        }
        .header("Accept-Ranges", "bytes")
    }

    /// Append a response header.
    #[must_use]
    pub fn header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.push((name.into(), value.into()));
        self
    }

    fn reason_phrase(status: u16) -> &'static str {
        match status {
            200 => "OK",
            206 => "Partial Content",
            301 => "Moved Permanently",
            302 => "Found",
            304 => "Not Modified",
            307 => "Temporary Redirect",
            400 => "Bad Request",
            401 => "Unauthorized",
            403 => "Forbidden",
            404 => "Not Found",
            412 => "Precondition Failed",
            416 => "Range Not Satisfiable",
            429 => "Too Many Requests",
            500 => "Internal Server Error",
            502 => "Bad Gateway",
            503 => "Service Unavailable",
            _ => "Status",
        }
    }
}

/// Ephemeral local HTTP/1.1 mock server bound to `127.0.0.1:0`.
#[derive(Debug)]
pub struct MockHttpServer {
    addr: SocketAddr,
    hits: Arc<AtomicUsize>,
    handle: tokio::task::JoinHandle<()>,
}

impl MockHttpServer {
    /// Spawn a mock HTTP/1.1 server that invokes `handler` for every incoming request.
    pub async fn spawn<F>(handler: F) -> Self
    where
        F: Fn(MockRequest) -> MockResponse + Send + Sync + 'static,
    {
        Self::spawn_with_addr(|_| handler).await
    }

    /// Spawn a mock HTTP/1.1 server whose handler is constructed from the bound loopback address.
    pub async fn spawn_with_addr<B, F>(make_handler: B) -> Self
    where
        B: FnOnce(SocketAddr) -> F,
        F: Fn(MockRequest) -> MockResponse + Send + Sync + 'static,
    {
        Self::spawn_async_with_addr(|addr| {
            let f = make_handler(addr);
            move |req| {
                let resp = f(req);
                async move { resp }
            }
        })
        .await
    }

    /// Spawn a mock HTTP/1.1 server that invokes an async `handler` for every incoming request.
    pub async fn spawn_async<F, Fut>(handler: F) -> Self
    where
        F: Fn(MockRequest) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = MockResponse> + Send + 'static,
    {
        Self::spawn_async_with_addr(|_| handler).await
    }

    /// Spawn a mock HTTP/1.1 server whose async handler is constructed from the bound address.
    pub async fn spawn_async_with_addr<B, F, Fut>(make_handler: B) -> Self
    where
        B: FnOnce(SocketAddr) -> F,
        F: Fn(MockRequest) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = MockResponse> + Send + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_srv = Arc::clone(&hits);
        let handler = Arc::new(make_handler(addr));

        let handle = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let hits_c = Arc::clone(&hits_srv);
                let handler_c = Arc::clone(&handler);
                tokio::spawn(async move {
                    let mut buf = Vec::with_capacity(4096);
                    let mut tmp = [0u8; 4096];
                    let mut expected_len: Option<usize> = None;
                    loop {
                        let Ok(n) = sock.read(&mut tmp).await else {
                            return;
                        };
                        if n == 0 {
                            break;
                        }
                        buf.extend_from_slice(&tmp[..n]);
                        if expected_len.is_none()
                            && let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n")
                        {
                            let body_start = pos + 4;
                            let cl = std::str::from_utf8(&buf[..pos])
                                .ok()
                                .and_then(|hdr| {
                                    hdr.lines().find_map(|l| {
                                        let (k, v) = l.split_once(':')?;
                                        k.trim()
                                            .eq_ignore_ascii_case("content-length")
                                            .then(|| v.trim().parse::<usize>().ok())
                                            .flatten()
                                    })
                                })
                                .unwrap_or(0);
                            expected_len = Some(body_start + cl);
                        }
                        if let Some(total) = expected_len
                            && buf.len() >= total
                        {
                            break;
                        }
                    }
                    if buf.is_empty() {
                        return;
                    }
                    hits_c.fetch_add(1, Ordering::SeqCst);
                    let req = parse_request(&buf);
                    let is_head = req.method == "HEAD";
                    let resp = handler_c(req).await;
                    let has_cl = resp
                        .headers
                        .iter()
                        .any(|(k, _)| k.eq_ignore_ascii_case("content-length"));
                    let mut out = format!(
                        "HTTP/1.1 {} {}\r\nConnection: close\r\n",
                        resp.status,
                        MockResponse::reason_phrase(resp.status),
                    );
                    if !has_cl {
                        use std::fmt::Write as _;
                        let _ = write!(out, "Content-Length: {}\r\n", resp.body.len());
                    }
                    for (k, v) in &resp.headers {
                        out.push_str(k);
                        out.push_str(": ");
                        out.push_str(v);
                        out.push_str("\r\n");
                    }
                    out.push_str("\r\n");
                    let _ = sock.write_all(out.as_bytes()).await;
                    if !is_head && !resp.body.is_empty() {
                        let _ = sock.write_all(&resp.body).await;
                    }
                    let _ = sock.flush().await;
                });
            }
        });

        Self { addr, hits, handle }
    }

    /// Spawn a mock HTTP/1.1 server that replays `responses` in order (returning `500` once exhausted).
    pub async fn spawn_seq(responses: impl IntoIterator<Item = MockResponse>) -> Self {
        let queue = Arc::new(Mutex::new(responses.into_iter().collect::<VecDeque<_>>()));
        Self::spawn(move |_| {
            queue
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or_else(|| MockResponse::status(500, b"mock sequence exhausted"))
        })
        .await
    }

    /// Bound loopback socket address (`127.0.0.1:<port>`).
    #[must_use]
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// Base HTTP URL (`http://127.0.0.1:<port>`).
    #[must_use]
    pub fn url(&self) -> String {
        format!("http://{}", self.addr)
    }

    /// Total number of requests received so far.
    #[must_use]
    pub fn hits(&self) -> usize {
        self.hits.load(Ordering::SeqCst)
    }

    /// Reset the request counter to zero.
    pub fn reset_hits(&self) {
        self.hits.store(0, Ordering::SeqCst);
    }

    /// Abort the background listener task explicitly (also aborted automatically on drop).
    pub fn abort(&self) {
        self.handle.abort();
    }
}

impl Drop for MockHttpServer {
    fn drop(&mut self) {
        self.handle.abort();
    }
}

fn parse_request(bytes: &[u8]) -> MockRequest {
    let raw = String::from_utf8_lossy(bytes).into_owned();
    let header_block = raw.split("\r\n\r\n").next().unwrap_or(&raw);
    let mut lines = header_block.lines();
    let mut parts = lines.next().unwrap_or("").split_whitespace();
    let method = parts.next().unwrap_or("GET").to_string();
    let target = parts.next().unwrap_or("/");
    let (path, query) = match target.split_once('?') {
        Some((p, q)) => (p.to_string(), q.to_string()),
        None => (target.to_string(), String::new()),
    };
    let headers = lines
        .filter_map(|line| {
            let (k, v) = line.split_once(':')?;
            Some((k.trim().to_string(), v.trim().to_string()))
        })
        .collect();
    MockRequest {
        method,
        path,
        query,
        raw,
        headers,
    }
}

/// Serve one `206` whose headers match ETag `"v1"` and whose 1-byte body never arrives, keeping
/// the listener and socket alive until the returned task is aborted. The [`tokio::sync::Notify`]
/// fires once the headers are sent.
#[cfg(test)]
pub(crate) async fn spawn_stalled_206() -> (
    SocketAddr,
    Arc<tokio::sync::Notify>,
    tokio::task::JoinHandle<()>,
) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let headers_sent = Arc::new(tokio::sync::Notify::new());
    let notify = Arc::clone(&headers_sent);
    let task = tokio::spawn(async move {
        let _keep_listener = &listener;
        if let Ok((mut sock, _)) = listener.accept().await {
            let mut buf = [0u8; 2048];
            let _ = sock.read(&mut buf).await;
            let hdr = "HTTP/1.1 206 Partial Content\r\nETag: \"v1\"\r\nContent-Range: bytes 0-0/10\r\nContent-Length: 1\r\n\r\n";
            let _ = sock.write_all(hdr.as_bytes()).await;
            let _ = sock.flush().await;
            notify.notify_one();
            std::future::pending::<()>().await;
        }
    });
    (addr, headers_sent, task)
}

/// Assert that `revalidation`, sent to a [`spawn_stalled_206`] server, holds its origin permit
/// while the body drain is stalled and releases it as soon as it is dropped.
#[cfg(test)]
pub(crate) async fn assert_stalled_revalidation_holds_permit<F: Future>(
    label: &str,
    mut revalidation: std::pin::Pin<Box<F>>,
    headers_sent: &tokio::sync::Notify,
    limiter: &crate::limiter::AimdLimiter,
) {
    tokio::select! {
        _ = &mut revalidation => panic!("{label} revalidation should remain stalled on 1-byte body"),
        _ = headers_sent.notified() => {}
    }
    // Give reqwest a tick to receive headers and enter the body drain.
    tokio::select! {
        _ = &mut revalidation => panic!("{label} revalidation should remain stalled on 1-byte body"),
        _ = tokio::time::sleep(std::time::Duration::from_millis(30)) => {}
    }
    assert_eq!(
        limiter.in_flight(),
        1,
        "origin AimdPermit must stay held while {label} 206 body drain is stalled"
    );

    drop(revalidation);
    assert_eq!(
        limiter.in_flight(),
        0,
        "dropping stalled {label} revalidation must release origin AimdPermit immediately"
    );
}
