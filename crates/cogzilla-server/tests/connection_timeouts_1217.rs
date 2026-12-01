//! Regression tests for Issue #1217:
//! - Silent TCP connections (0 bytes sent) are closed within the header deadline.
//! - HTTP/2 preface-only (and partial-preface) connections are closed within the deadline.
//! - HTTP/2 preface + empty SETTINGS frame (idle, never replying to PING) is closed within the deadline.
//! - Concurrent connection cap rejects excess sockets without exhausting descriptors and
//!   recovers to serve `/healthz` once permits free up.

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use cogzilla_server::TileEngine;
use cogzilla_server::http_server::{ServerLimits, serve_listener_with_limits_and_shutdown};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::oneshot;

const H2_PREFACE: &[u8] = b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n";
/// Empty HTTP/2 SETTINGS frame: length=0 (3 bytes), type=0x04, flags=0x00, stream_id=0 (4 bytes).
const H2_EMPTY_SETTINGS_FRAME: &[u8] = &[0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00];

struct TestServer {
    addr: SocketAddr,
    shutdown_tx: Option<oneshot::Sender<()>>,
    handle: Option<tokio::task::JoinHandle<()>>,
}

impl TestServer {
    async fn start(limits: ServerLimits) -> Self {
        let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (tx, rx) = oneshot::channel::<()>();
        let handle = tokio::spawn(async move {
            serve_listener_with_limits_and_shutdown(engine, listener, limits, async move {
                let _ = rx.await;
            })
            .await
            .unwrap();
        });
        Self {
            addr,
            shutdown_tx: Some(tx),
            handle: Some(handle),
        }
    }

    async fn shutdown(mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        if let Some(handle) = self.handle.take() {
            tokio::time::timeout(Duration::from_secs(5), handle)
                .await
                .expect("test server should drain")
                .unwrap();
        }
    }
}

/// Drain any bytes written by the server (e.g. HTTP/2 SETTINGS/PING frames) until the server
/// closes the TCP connection (EOF or ConnectionReset) within `max_wait`.
async fn assert_closed_within(stream: &mut TcpStream, max_wait: Duration, label: &str) {
    let mut buf = [0u8; 256];
    let closed = tokio::time::timeout(max_wait, async {
        loop {
            match stream.read(&mut buf).await {
                Ok(0) => return true,
                Ok(_) => continue,
                Err(e)
                    if matches!(
                        e.kind(),
                        std::io::ErrorKind::ConnectionReset
                            | std::io::ErrorKind::BrokenPipe
                            | std::io::ErrorKind::ConnectionAborted
                    ) =>
                {
                    return true;
                }
                Err(e) => panic!("{label}: unexpected read error: {e}"),
            }
        }
    })
    .await;
    assert!(
        matches!(closed, Ok(true)),
        "{label}: expected server to close connection within {max_wait:?}"
    );
}

#[tokio::test]
async fn idle_tcp_and_h2_connections_are_closed_within_deadline() {
    let limits = ServerLimits {
        header_read_timeout: Duration::from_millis(200),
        h2_keep_alive_interval: Duration::from_millis(150),
        h2_keep_alive_timeout: Duration::from_millis(150),
        h2_max_concurrent_streams: 256,
        max_connections: 64,
    };
    let server = TestServer::start(limits).await;
    let max_wait = Duration::from_millis(1500);

    // 1. Silent TCP connection (0 bytes sent)
    let mut silent = TcpStream::connect(server.addr).await.unwrap();

    // 2. Partial HTTP/2 preface (sends a few bytes matching H2_PREFACE, then goes silent)
    let mut partial_h2 = TcpStream::connect(server.addr).await.unwrap();
    partial_h2.write_all(b"PRI * HTTP/2.0").await.unwrap();

    // 3. Full HTTP/2 preface only (no SETTINGS frame)
    let mut h2_preface_only = TcpStream::connect(server.addr).await.unwrap();
    h2_preface_only.write_all(H2_PREFACE).await.unwrap();

    // 4. Full HTTP/2 preface + empty SETTINGS frame, then idle (never sends request or PING ACK)
    let mut h2_preface_settings = TcpStream::connect(server.addr).await.unwrap();
    h2_preface_settings.write_all(H2_PREFACE).await.unwrap();
    h2_preface_settings
        .write_all(H2_EMPTY_SETTINGS_FRAME)
        .await
        .unwrap();

    tokio::join!(
        assert_closed_within(&mut silent, max_wait, "silent TCP"),
        assert_closed_within(&mut partial_h2, max_wait, "partial H2 preface"),
        assert_closed_within(&mut h2_preface_only, max_wait, "H2 preface only"),
        assert_closed_within(
            &mut h2_preface_settings,
            max_wait,
            "H2 preface + empty SETTINGS"
        ),
    );

    // Sanity check: valid HTTP/2 prior-knowledge requests still succeed.
    let h2_client = reqwest::Client::builder()
        .http2_prior_knowledge()
        .timeout(Duration::from_secs(2))
        .build()
        .unwrap();
    let resp = h2_client
        .get(format!("http://{}/healthz", server.addr))
        .send()
        .await
        .expect("HTTP/2 /healthz should succeed");
    assert_eq!(resp.status().as_u16(), 200);

    server.shutdown().await;
}

#[tokio::test]
async fn connection_cap_rejects_excess_and_recovers_for_healthz() {
    let limits = ServerLimits {
        header_read_timeout: Duration::from_secs(5),
        h2_keep_alive_interval: Duration::from_secs(5),
        h2_keep_alive_timeout: Duration::from_secs(5),
        h2_max_concurrent_streams: 256,
        max_connections: 2,
    };
    let server = TestServer::start(limits).await;

    // Hold both available connection permits with silent sockets.
    let c1 = TcpStream::connect(server.addr).await.unwrap();
    let c2 = TcpStream::connect(server.addr).await.unwrap();
    // Give the accept loop a moment to accept both sockets and acquire permits.
    tokio::time::sleep(Duration::from_millis(50)).await;

    // A 3rd connection exceeds max_connections=2 and must be closed immediately
    // (well before the 5s header_read_timeout).
    let mut excess = TcpStream::connect(server.addr).await.unwrap();
    assert_closed_within(
        &mut excess,
        Duration::from_millis(500),
        "excess connection beyond cap",
    )
    .await;

    // Release one permit; /healthz must now succeed with 200 OK.
    drop(c1);
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(2))
        .build()
        .unwrap();
    let resp = client
        .get(format!("http://{}/healthz", server.addr))
        .send()
        .await
        .expect("/healthz should succeed once a permit frees up");
    assert_eq!(resp.status().as_u16(), 200);

    drop(c2);
    server.shutdown().await;
}
