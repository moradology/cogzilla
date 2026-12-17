use super::*;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::Semaphore;

#[tokio::test]
async fn serve_listener_with_shutdown_serves_readyz_and_drains() {
    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (tx, rx) = tokio::sync::oneshot::channel::<()>();
    let srv = tokio::spawn(async move {
        serve_listener_with_shutdown(engine, listener, async move {
            let _ = rx.await;
        })
        .await
        .unwrap();
    });
    let r = reqwest::Client::new()
        .get(format!("http://{addr}/readyz"))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status().as_u16(), 200);
    assert_eq!(r.text().await.unwrap(), "ok");
    let _ = tx.send(());
    tokio::time::timeout(std::time::Duration::from_secs(5), srv)
        .await
        .expect("server should drain")
        .unwrap();
}

#[test]
fn server_limits_parses_max_connections_env() {
    let default = ServerLimits::from_lookup(&|_| None);
    assert_eq!(default.max_connections, DEFAULT_MAX_CONNECTIONS);

    let custom =
        ServerLimits::from_lookup(&|k| (k == MAX_CONNECTIONS_ENV).then(|| "512".to_string()));
    assert_eq!(custom.max_connections, 512);

    let zero = ServerLimits::from_lookup(&|k| (k == MAX_CONNECTIONS_ENV).then(|| "0".to_string()));
    assert_eq!(zero.max_connections, DEFAULT_MAX_CONNECTIONS);

    let invalid = ServerLimits::from_lookup(&|k| {
        (k == MAX_CONNECTIONS_ENV).then(|| "not-a-number".to_string())
    });
    assert_eq!(invalid.max_connections, DEFAULT_MAX_CONNECTIONS);
}

#[test]
fn response_write_timeout_accepts_positive_seconds() {
    for (raw, expected) in [
        (" 2 ", Duration::from_secs(2)),
        ("0", DEFAULT_RESPONSE_WRITE_TIMEOUT),
        ("invalid", DEFAULT_RESPONSE_WRITE_TIMEOUT),
    ] {
        let limits =
            ServerLimits::from_lookup(&|k| (k == RESPONSE_WRITE_TIMEOUT_ENV).then(|| raw.into()));
        assert_eq!(limits.response_write_timeout, expected);
    }
}

#[test]
fn server_limits_default_matches_constants() {
    let limits = ServerLimits::default();
    assert_eq!(limits.header_read_timeout, DEFAULT_HEADER_READ_TIMEOUT);
    assert_eq!(
        limits.h2_keep_alive_interval,
        DEFAULT_H2_KEEP_ALIVE_INTERVAL
    );
    assert_eq!(limits.h2_keep_alive_timeout, DEFAULT_H2_KEEP_ALIVE_TIMEOUT);
    assert_eq!(
        limits.h2_max_concurrent_streams,
        DEFAULT_H2_MAX_CONCURRENT_STREAMS
    );
    assert_eq!(limits.max_connections, DEFAULT_MAX_CONNECTIONS);
}

#[test]
fn server_limits_from_lookup_trims_whitespace_and_rejects_edge_cases() {
    let trimmed =
        ServerLimits::from_lookup(&|k| (k == MAX_CONNECTIONS_ENV).then(|| "  256 \n".to_string()));
    assert_eq!(trimmed.max_connections, 256);

    let one = ServerLimits::from_lookup(&|k| (k == MAX_CONNECTIONS_ENV).then(|| "1".to_string()));
    assert_eq!(one.max_connections, 1);

    for bad in ["", "   ", "-5", "12.5", "99999999999999999999999999999"] {
        let parsed =
            ServerLimits::from_lookup(&|k| (k == MAX_CONNECTIONS_ENV).then(|| bad.to_string()));
        assert_eq!(
            parsed.max_connections, DEFAULT_MAX_CONNECTIONS,
            "input: {bad:?}"
        );
    }

    let unrelated =
        ServerLimits::from_lookup(&|k| (k == "COGZILLA_OTHER_SETTING").then(|| "99".to_string()));
    assert_eq!(unrelated, ServerLimits::default());
}

#[tokio::test]
async fn serve_returns_error_when_address_already_in_use() {
    let occupied = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = occupied.local_addr().unwrap();
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));

    let err = serve(engine, addr).await.unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::AddrInUse);
    drop(occupied);
}

#[tokio::test]
async fn serve_listener_immediate_shutdown_closes_socket() {
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    serve_listener_with_limits_and_shutdown(
        engine,
        listener,
        ServerLimits::default(),
        std::future::ready(()),
    )
    .await
    .unwrap();

    let err = TcpStream::connect(addr).await.unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::ConnectionRefused);
}

#[tokio::test]
async fn serve_listener_with_limits_clamps_zero_max_connections_to_one() {
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (tx, rx) = tokio::sync::oneshot::channel::<()>();
    let limits = ServerLimits {
        max_connections: 0,
        ..ServerLimits::default()
    };

    let srv = tokio::spawn(async move {
        serve_listener_with_limits_and_shutdown(engine, listener, limits, async move {
            let _ = rx.await;
        })
        .await
        .unwrap();
    });

    let resp = reqwest::Client::new()
        .get(format!("http://{addr}/readyz"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status().as_u16(), 200);
    assert_eq!(resp.text().await.unwrap(), "ok");

    let _ = tx.send(());
    tokio::time::timeout(Duration::from_secs(5), srv)
        .await
        .expect("server should drain")
        .unwrap();
}

#[tokio::test]
async fn serve_listener_drops_silent_connection_after_header_read_timeout() {
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (tx, rx) = tokio::sync::oneshot::channel::<()>();
    let limits = ServerLimits {
        header_read_timeout: Duration::from_millis(80),
        ..ServerLimits::default()
    };

    let srv = tokio::spawn(async move {
        serve_listener_with_limits_and_shutdown(engine, listener, limits, async move {
            let _ = rx.await;
        })
        .await
        .unwrap();
    });

    // Open a TCP connection and send zero bytes; server should close it after header_read_timeout.
    let mut silent = TcpStream::connect(addr).await.unwrap();
    let mut buf = [0u8; 16];
    let read_res = tokio::time::timeout(Duration::from_secs(2), silent.read(&mut buf))
        .await
        .expect("silent connection should be closed promptly");
    assert!(
        matches!(read_res, Ok(0) | Err(_)),
        "unexpected read: {read_res:?}"
    );

    // Server remains healthy for normal requests.
    let resp = reqwest::Client::new()
        .get(format!("http://{addr}/readyz"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status().as_u16(), 200);

    let _ = tx.send(());
    tokio::time::timeout(Duration::from_secs(5), srv)
        .await
        .expect("server should drain")
        .unwrap();
}

#[tokio::test]
async fn serve_listener_wakes_silent_connection_on_shutdown() {
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (tx, rx) = tokio::sync::oneshot::channel::<()>();
    let limits = ServerLimits {
        header_read_timeout: Duration::from_secs(30),
        ..ServerLimits::default()
    };

    let srv = tokio::spawn(async move {
        serve_listener_with_limits_and_shutdown(engine, listener, limits, async move {
            let _ = rx.await;
        })
        .await
        .unwrap();
    });

    let mut silent = TcpStream::connect(addr).await.unwrap();
    tokio::time::sleep(Duration::from_millis(25)).await;

    // Trigger shutdown while the silent connection is parked on stream.peek().
    let _ = tx.send(());
    tokio::time::timeout(Duration::from_secs(2), srv)
        .await
        .expect("shutdown should wake parked silent connections immediately")
        .unwrap();

    let mut buf = [0u8; 16];
    let read_res = tokio::time::timeout(Duration::from_secs(2), silent.read(&mut buf))
        .await
        .expect("silent peer should observe EOF after shutdown");
    assert!(
        matches!(read_res, Ok(0) | Err(_)),
        "unexpected read: {read_res:?}"
    );
}

#[tokio::test]
async fn serve_listener_drops_incomplete_http1_headers_after_timeout() {
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (tx, rx) = tokio::sync::oneshot::channel::<()>();
    let limits = ServerLimits {
        header_read_timeout: Duration::from_millis(80),
        ..ServerLimits::default()
    };

    let srv = tokio::spawn(async move {
        serve_listener_with_limits_and_shutdown(engine, listener, limits, async move {
            let _ = rx.await;
        })
        .await
        .unwrap();
    });

    let mut partial = TcpStream::connect(addr).await.unwrap();
    partial
        .write_all(b"GET /readyz HTTP/1.1\r\nHost: localhost\r\n")
        .await
        .unwrap();
    let mut buf = [0u8; 64];
    let read_res = tokio::time::timeout(Duration::from_secs(2), partial.read(&mut buf))
        .await
        .expect("incomplete HTTP/1.1 headers should time out and close");
    assert!(
        matches!(read_res, Ok(0) | Err(_)),
        "expected connection close, got {read_res:?}"
    );

    let _ = tx.send(());
    tokio::time::timeout(Duration::from_secs(5), srv)
        .await
        .expect("server should drain")
        .unwrap();
}

#[tokio::test]
async fn serve_listener_enforces_max_connections_cap() {
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (tx, rx) = tokio::sync::oneshot::channel::<()>();
    let limits = ServerLimits {
        header_read_timeout: Duration::from_secs(5),
        max_connections: 1,
        ..ServerLimits::default()
    };

    let srv = tokio::spawn(async move {
        serve_listener_with_limits_and_shutdown(engine, listener, limits, async move {
            let _ = rx.await;
        })
        .await
        .unwrap();
    });

    // Hold the sole connection permit with a silent socket.
    let held = TcpStream::connect(addr).await.unwrap();
    tokio::time::sleep(Duration::from_millis(30)).await;

    // Second concurrent connection exceeds max_connections=1 and is dropped immediately.
    let mut rejected = TcpStream::connect(addr).await.unwrap();
    let mut buf = [0u8; 16];
    let read_res = tokio::time::timeout(Duration::from_secs(2), rejected.read(&mut buf))
        .await
        .expect("over-limit connection should be closed immediately");
    assert!(
        matches!(read_res, Ok(0) | Err(_)),
        "expected rejected connection close, got {read_res:?}"
    );

    // Releasing the first connection frees the permit for subsequent requests.
    drop(held);
    tokio::time::sleep(Duration::from_millis(30)).await;

    let resp = reqwest::Client::new()
        .get(format!("http://{addr}/readyz"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status().as_u16(), 200);
    assert_eq!(resp.text().await.unwrap(), "ok");

    let _ = tx.send(());
    tokio::time::timeout(Duration::from_secs(5), srv)
        .await
        .expect("server should drain")
        .unwrap();
}

#[tokio::test]
async fn serve_listener_serves_http2_prior_knowledge_requests() {
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (tx, rx) = tokio::sync::oneshot::channel::<()>();

    let srv = tokio::spawn(async move {
        serve_listener_with_limits_and_shutdown(
            engine,
            listener,
            ServerLimits::default(),
            async move {
                let _ = rx.await;
            },
        )
        .await
        .unwrap();
    });

    let client = reqwest::Client::builder()
        .http2_prior_knowledge()
        .build()
        .unwrap();
    let resp = client
        .get(format!("http://{addr}/readyz"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.version(), reqwest::Version::HTTP_2);
    assert_eq!(resp.status().as_u16(), 200);
    assert_eq!(resp.text().await.unwrap(), "ok");

    let _ = tx.send(());
    tokio::time::timeout(Duration::from_secs(5), srv)
        .await
        .expect("server should drain")
        .unwrap();
}

#[tokio::test]
async fn serve_listener_reuses_http1_keep_alive_connection() {
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (tx, rx) = tokio::sync::oneshot::channel::<()>();

    let srv = tokio::spawn(async move {
        serve_listener_with_limits_and_shutdown(
            engine,
            listener,
            ServerLimits::default(),
            async move {
                let _ = rx.await;
            },
        )
        .await
        .unwrap();
    });

    let client = reqwest::Client::builder().http1_only().build().unwrap();
    for _ in 0..3 {
        let resp = client
            .get(format!("http://{addr}/readyz"))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.version(), reqwest::Version::HTTP_11);
        assert_eq!(resp.status().as_u16(), 200);
        assert_eq!(resp.text().await.unwrap(), "ok");
    }

    let _ = tx.send(());
    tokio::time::timeout(Duration::from_secs(5), srv)
        .await
        .expect("server should drain")
        .unwrap();
}

#[tokio::test]
async fn stalled_response_drops_connection_and_releases_permit() {
    use std::error::Error;

    use bytes::Bytes;
    use http_body_util::Full;

    let (server, mut client) = tokio::io::duplex(256);
    let slots = Arc::new(Semaphore::new(1));
    let permit = slots.clone().try_acquire_owned().unwrap();
    let task = tokio::spawn(async move {
        let _permit = permit;
        let io = WriteTimeout::new(server, Duration::from_millis(75));
        hyper::server::conn::http1::Builder::new()
            .serve_connection(
                TokioIo::new(io),
                service_fn(|_| async {
                    Ok::<_, std::convert::Infallible>(hyper::Response::new(Full::new(
                        Bytes::from_static(&[42; 4096]),
                    )))
                }),
            )
            .await
    });
    client
        .write_all(b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n")
        .await
        .unwrap();
    let err = tokio::time::timeout(Duration::from_secs(2), task)
        .await
        .unwrap()
        .unwrap()
        .unwrap_err();
    assert_eq!(
        err.source()
            .and_then(|e| e.downcast_ref::<std::io::Error>())
            .map(std::io::Error::kind),
        Some(std::io::ErrorKind::TimedOut)
    );
    assert_eq!(slots.available_permits(), 1);
}

#[tokio::test]
async fn h2_watchdog_closes_stalled_connections_and_allows_progress() {
    use http_body_util::{BodyExt, Empty};
    use hyper::body::Bytes;

    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    let graceful = hyper_util::server::graceful::GracefulShutdown::new();
    let limits = ServerLimits {
        header_read_timeout: Duration::from_millis(500),
        response_write_timeout: Duration::from_secs(1),
        h2_keep_alive_interval: Duration::from_millis(100),
        ..ServerLimits::default()
    };
    let connect = || {
        let (client, server) = tokio::io::duplex(64 * 1024);
        tokio::spawn(serve_connection(
            server,
            engine.clone(),
            graceful.watcher(),
            limits,
            tokio::time::Instant::now() + limits.header_read_timeout,
        ));
        TokioIo::new(client)
    };
    let request = || {
        hyper::Request::get("http://localhost/openapi.json")
            .body(Empty::<Bytes>::new())
            .unwrap()
    };
    let expected = crate::handle_bytes_request(engine.clone(), request().map(|_| Bytes::new()))
        .await
        .into_body();
    assert!(expected.len() > 16 * 1024);

    let h2 = async |window: u32| {
        let (mut sender, conn) = hyper::client::conn::http2::Builder::new(TokioExecutor::new())
            .initial_stream_window_size(window)
            .handshake(connect())
            .await
            .unwrap();
        let driver = tokio::spawn(conn);
        let response = sender.send_request(request()).await.unwrap();
        assert_eq!(response.status(), 200);
        (response.into_body(), sender, driver)
    };
    let stalled = async |window| {
        // Keep ACKing PINGs without releasing stream capacity.
        let (body, sender, driver) = h2(window).await;
        let start = tokio::time::Instant::now();
        let _ = tokio::time::timeout(Duration::from_secs(2), driver)
            .await
            .expect("stalled connection stayed open")
            .unwrap();
        assert!(start.elapsed() >= Duration::from_millis(900));
        drop((body, sender));
    };
    tokio::join!(stalled(0), stalled(1));

    let (mut body, _sender, _driver) = h2(16 * 1024).await;
    let mut received = Vec::new();
    while let Some(frame) = body.frame().await {
        received.extend_from_slice(&frame.unwrap().into_data().unwrap());
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(received == expected);

    let (mut sender, conn) = hyper::client::conn::http1::handshake(connect())
        .await
        .unwrap();
    tokio::spawn(conn);
    let response = sender.send_request(request()).await.unwrap();
    assert!(response.collect().await.unwrap().to_bytes() == expected);
}

const FLOW_TIMEOUT: Duration = Duration::from_millis(150);

async fn watched_h2<B>(
    window: u32,
    body: impl Fn(&str) -> B + Send + Sync + 'static,
) -> (
    hyper::client::conn::http2::SendRequest<http_body_util::Empty<bytes::Bytes>>,
    tokio::task::JoinHandle<()>,
)
where
    B: hyper::body::Body<Data = bytes::Bytes, Error = std::convert::Infallible> + Send + 'static,
{
    let (client, server) = tokio::io::duplex(64 * 1024);
    let flows = FlowWatch::default();
    let watch = flows.clone();
    let svc = service_fn(move |req: hyper::Request<_>| {
        let response = FlowWatchedBody::new(body(req.uri().path()), Some(watch.clone()));
        std::future::ready(Ok::<_, std::convert::Infallible>(hyper::Response::new(
            response,
        )))
    });
    let watchdog = tokio::spawn(async move {
        let conn = hyper::server::conn::http2::Builder::new(TokioExecutor::new())
            .serve_connection(TokioIo::new(server), svc);
        tokio::select! {
            result = conn => panic!("connection ended before watchdog: {result:?}"),
            _ = flows.stalled(FLOW_TIMEOUT) => {}
        }
    });
    let (sender, conn) = hyper::client::conn::http2::Builder::new(TokioExecutor::new())
        .initial_stream_window_size(window)
        .handshake(TokioIo::new(client))
        .await
        .unwrap();
    tokio::spawn(conn);
    (sender, watchdog)
}

#[tokio::test]
async fn h2_single_frame_stalls_with_one_byte_of_capacity() {
    let (mut sender, watchdog) = watched_h2(1, |_| {
        http_body_util::Full::new(bytes::Bytes::from_static(&[42; 10 * 1024]))
    })
    .await;
    let response = sender
        .send_request(
            hyper::Request::get("http://localhost/")
                .body(http_body_util::Empty::new())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.headers()["content-length"], "10240");
    // Leave the response unread so the client never replenishes the window.
    tokio::time::timeout(FLOW_TIMEOUT * 4, watchdog)
        .await
        .expect("final frame escaped the watchdog")
        .unwrap();
    drop(response);
}

#[tokio::test]
async fn h2_pending_producer_keeps_sibling_stream_healthy() {
    use bytes::Bytes;
    use http_body_util::{BodyExt, Empty, Full};

    let (mut sender, watchdog) = watched_h2(65535, |path| {
        let slow = path == "/slow";
        Full::new(Bytes::from_static(b"ok")).with_trailers(async move {
            if slow {
                tokio::time::sleep(FLOW_TIMEOUT * 4).await;
            }
            None
        })
    })
    .await;
    let request = |url: &'static str| hyper::Request::get(url).body(Empty::new()).unwrap();
    let mut slow = sender
        .send_request(request("http://localhost/slow"))
        .await
        .unwrap()
        .into_body();
    let first = slow.frame().await.unwrap().unwrap().into_data().unwrap();
    tokio::time::sleep(FLOW_TIMEOUT * 2).await;
    let sibling = sender
        .send_request(request("http://localhost/fast"))
        .await
        .unwrap();
    assert_eq!(sibling.collect().await.unwrap().to_bytes(), "ok");
    let rest = slow.collect().await.unwrap().to_bytes();
    assert_eq!([&first[..], &rest[..]].concat(), b"ok");
    watchdog.abort();
}

#[tokio::test]
async fn graceful_shutdown_drains_production_server_in_flight_and_compression() {
    use tokio::sync::Notify;

    #[derive(Clone)]
    struct BarrierStore {
        entered: Arc<Notify>,
        released: Arc<AtomicBool>,
        release: Arc<Notify>,
    }

    impl BarrierStore {
        async fn wait_barrier(&self) {
            self.entered.notify_waiters();
            while !self.released.load(Ordering::Acquire) {
                let fut = self.release.notified();
                if self.released.load(Ordering::Acquire) {
                    break;
                }
                fut.await;
            }
        }
    }

    impl cogzilla_tiler::ByteStore for BarrierStore {
        fn store_id(&self) -> u64 {
            999_888
        }

        async fn get_range(
            &self,
            _uri: &str,
            _offset: u64,
            _len: u64,
        ) -> Result<cogzilla_tiler::RangeResponse, cogzilla_tiler::IoError> {
            self.wait_barrier().await;
            Err(cogzilla_tiler::IoError::HttpStatus {
                status: 404,
                url: "slow://test/scene.tif".into(),
            })
        }

        async fn get_suffix(
            &self,
            _uri: &str,
            _suffix_len: u64,
        ) -> Result<Option<cogzilla_tiler::RangeResponse>, cogzilla_tiler::IoError> {
            Ok(None)
        }

        async fn get_size(&self, _uri: &str) -> Result<Option<u64>, cogzilla_tiler::IoError> {
            Ok(None)
        }

        async fn get_bytes_capped(
            &self,
            _uri: &str,
            _max_bytes: usize,
        ) -> Result<bytes::Bytes, cogzilla_tiler::IoError> {
            self.wait_barrier().await;
            Err(cogzilla_tiler::IoError::HttpStatus {
                status: 404,
                url: "slow://test/scene.tif".into(),
            })
        }
    }

    let entered = Arc::new(Notify::new());
    let released = Arc::new(AtomicBool::new(false));
    let release = Arc::new(Notify::new());
    let store = cogzilla_tiler::CogStore::builder()
        .cache_mb(4)
        .register_scheme_store(
            "slow",
            BarrierStore {
                entered: Arc::clone(&entered),
                released: Arc::clone(&released),
                release: Arc::clone(&release),
            },
        )
        .expect("register slow scheme")
        .build();
    let engine = Arc::new(TileEngine::with_store(Arc::new(store)));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();

    let srv = tokio::spawn(async move {
        serve_listener_with_shutdown(engine, listener, async move {
            let _ = shutdown_rx.await;
        })
        .await
        .unwrap();
    });

    // 1. Verify blocking gzip compression produces valid gzip bytes on the production server.
    let client = reqwest::Client::builder().no_gzip().build().unwrap();
    let comp_resp = client
        .get(format!("http://{addr}/openapi.json"))
        .header("accept-encoding", "gzip")
        .send()
        .await
        .unwrap();
    assert_eq!(comp_resp.status().as_u16(), 200);
    assert_eq!(
        comp_resp
            .headers()
            .get("content-encoding")
            .and_then(|v| v.to_str().ok()),
        Some("gzip")
    );
    let comp_bytes = comp_resp.bytes().await.unwrap();
    assert!(
        comp_bytes.len() > 2 && comp_bytes[0] == 0x1f && comp_bytes[1] == 0x8b,
        "expected valid gzip payload from blocking compression"
    );

    // 2. Start a deterministically blocked request on the production server.
    let inflight_client = client.clone();
    let mut inflight_req = tokio::spawn(async move {
        inflight_client
            .get(format!("http://{addr}/cog/info?url=slow://test/scene.tif"))
            .send()
            .await
            .unwrap()
    });
    tokio::select! {
        _ = tokio::time::timeout(Duration::from_secs(5), entered.notified()) => {}
        res = &mut inflight_req => panic!("in-flight request returned before reaching barrier: {res:?}"),
    }

    // 3. Trigger graceful shutdown while the request is in flight: listener must close immediately
    //    so new TCP connections fail with ConnectionRefused while the in-flight request drains.
    let _ = shutdown_tx.send(());
    let refused = tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            match tokio::net::TcpStream::connect(addr).await {
                Err(e) if e.kind() == std::io::ErrorKind::ConnectionRefused => return true,
                _ => tokio::time::sleep(Duration::from_millis(5)).await,
            }
        }
    })
    .await
    .expect("listener must close with ConnectionRefused during graceful drain");
    assert!(refused);

    // 4. Release the blocked in-flight request; it must complete with its 404 body and drain.
    released.store(true, Ordering::Release);
    release.notify_waiters();
    let resp = tokio::time::timeout(Duration::from_secs(5), inflight_req)
        .await
        .expect("in-flight request must finish after barrier release")
        .unwrap();
    assert_eq!(resp.status().as_u16(), 404);
    assert!(!resp.bytes().await.unwrap().is_empty());
    tokio::time::timeout(Duration::from_secs(5), srv)
        .await
        .expect("production server must finish draining cleanly")
        .unwrap();
}
