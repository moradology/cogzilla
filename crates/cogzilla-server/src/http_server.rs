//! HTTP/1.1 + HTTP/2 TCP listener lifecycle and graceful connection draining.

use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use hyper::service::service_fn;
use hyper_util::rt::{TokioExecutor, TokioIo, TokioTimer};
use hyper_util::server::conn::auto::Builder as ServerBuilder;
use tokio::net::TcpListener;
use tokio::sync::{Semaphore, watch};

use cogzilla_api::config::Config;
use cogzilla_api::engine::TileEngine;
use cogzilla_api::handle_request;

/// Environment variable overriding the maximum number of concurrent TCP connections.
pub const MAX_CONNECTIONS_ENV: &str = "COGZILLA_MAX_CONNECTIONS";

/// Default deadline for receiving a complete request head (or initial protocol bytes).
pub const DEFAULT_HEADER_READ_TIMEOUT: Duration = Duration::from_secs(15);

/// Default interval between HTTP/2 keep-alive `PING` frames on idle connections.
pub const DEFAULT_H2_KEEP_ALIVE_INTERVAL: Duration = Duration::from_secs(15);

/// Default timeout waiting for an HTTP/2 keep-alive `PING` acknowledgement.
pub const DEFAULT_H2_KEEP_ALIVE_TIMEOUT: Duration = Duration::from_secs(15);

/// Default cap on concurrent HTTP/2 streams per connection.
pub const DEFAULT_H2_MAX_CONCURRENT_STREAMS: u32 = 256;

/// Default maximum number of concurrent TCP connections accepted by the listener.
pub const DEFAULT_MAX_CONNECTIONS: usize = 4096;

/// Connection timeouts and concurrency limits applied by the HTTP listener.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ServerLimits {
    /// Maximum time a newly accepted connection may spend before sending a complete
    /// HTTP/1.1 or HTTP/2 request head (also applied as the HTTP/1.1 `header_read_timeout`).
    pub header_read_timeout: Duration,
    /// Interval between HTTP/2 `PING` keep-alive frames on idle connections.
    pub h2_keep_alive_interval: Duration,
    /// Timeout waiting for an HTTP/2 `PING` acknowledgement before closing the connection.
    pub h2_keep_alive_timeout: Duration,
    /// Maximum concurrent HTTP/2 streams allowed on a single connection.
    pub h2_max_concurrent_streams: u32,
    /// Maximum number of concurrent TCP connections allowed at once.
    pub max_connections: usize,
}

impl Default for ServerLimits {
    fn default() -> Self {
        Self {
            header_read_timeout: DEFAULT_HEADER_READ_TIMEOUT,
            h2_keep_alive_interval: DEFAULT_H2_KEEP_ALIVE_INTERVAL,
            h2_keep_alive_timeout: DEFAULT_H2_KEEP_ALIVE_TIMEOUT,
            h2_max_concurrent_streams: DEFAULT_H2_MAX_CONCURRENT_STREAMS,
            max_connections: DEFAULT_MAX_CONNECTIONS,
        }
    }
}

impl ServerLimits {
    /// Load listener limits from defaults, applying `COGZILLA_MAX_CONNECTIONS` if set.
    pub fn from_env() -> Self {
        Self::from_lookup(&|k| std::env::var(k).ok())
    }

    fn from_lookup(lookup: &dyn Fn(&str) -> Option<String>) -> Self {
        let mut limits = Self::default();
        if let Some(raw) = lookup(MAX_CONNECTIONS_ENV) {
            let trimmed = raw.trim();
            match trimmed.parse::<usize>() {
                Ok(n) if n > 0 => limits.max_connections = n,
                _ => {
                    tracing::warn!(
                        env = MAX_CONNECTIONS_ENV,
                        value = trimmed,
                        default = DEFAULT_MAX_CONNECTIONS,
                        "invalid max connections value; using default"
                    );
                }
            }
        }
        limits
    }
}

/// Bind and serve HTTP/1.1 + HTTP/2 requests until shutdown.
pub async fn serve(engine: Arc<TileEngine>, addr: SocketAddr) -> std::io::Result<()> {
    let listener = TcpListener::bind(addr).await?;
    serve_listener(engine, listener).await
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        } else {
            std::future::pending::<()>().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }
}

/// Serve HTTP/1.1 + HTTP/2 requests on an already-bound listener until `SIGINT`/`SIGTERM`.
pub async fn serve_listener(engine: Arc<TileEngine>, listener: TcpListener) -> std::io::Result<()> {
    serve_listener_with_shutdown(engine, listener, shutdown_signal()).await
}

/// Serve HTTP/1.1 + HTTP/2 requests on `listener` until `shutdown` resolves, then immediately
/// close the listening socket and drain in-flight connections up to
/// `COGZILLA_SHUTDOWN_TIMEOUT_SECS` (default 15 s).
pub async fn serve_listener_with_shutdown<F>(
    engine: Arc<TileEngine>,
    listener: TcpListener,
    shutdown: F,
) -> std::io::Result<()>
where
    F: std::future::Future<Output = ()>,
{
    serve_listener_with_limits_and_shutdown(engine, listener, ServerLimits::from_env(), shutdown)
        .await
}

/// Serve HTTP/1.1 + HTTP/2 requests on `listener` with explicit [`ServerLimits`] until `shutdown`
/// resolves, then close the listening socket and drain in-flight connections.
pub async fn serve_listener_with_limits_and_shutdown<F>(
    engine: Arc<TileEngine>,
    listener: TcpListener,
    limits: ServerLimits,
    shutdown: F,
) -> std::io::Result<()>
where
    F: std::future::Future<Output = ()>,
{
    let graceful = hyper_util::server::graceful::GracefulShutdown::new();
    let max_connections = limits.max_connections.max(1);
    let conn_sem = Arc::new(Semaphore::new(max_connections));
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let mut last_cap_warn: Option<tokio::time::Instant> = None;
    let mut dropped_since_warn: u64 = 0;

    tokio::pin!(shutdown);
    loop {
        let (stream, _) = tokio::select! {
            _ = &mut shutdown => {
                tracing::info!("shutdown signal received; draining in-flight connections");
                break;
            }
            accept_res = listener.accept() => match accept_res {
                Ok(pair) => pair,
                Err(e) => {
                    // Transient socket errors (EMFILE/ENFILE/ECONNABORTED) must never crash the server.
                    tracing::warn!(error = %e, "TCP accept error; backing off briefly");
                    tokio::time::sleep(Duration::from_millis(25)).await;
                    continue;
                }
            }
        };

        let Ok(permit) = conn_sem.clone().try_acquire_owned() else {
            drop(stream);
            dropped_since_warn += 1;
            let now = tokio::time::Instant::now();
            if last_cap_warn.is_none_or(|t| now.duration_since(t) >= Duration::from_secs(5)) {
                tracing::warn!(
                    max_connections,
                    dropped = dropped_since_warn,
                    "concurrent connection limit reached; dropping incoming TCP connection"
                );
                last_cap_warn = Some(now);
                dropped_since_warn = 0;
            }
            continue;
        };

        let _ = stream.set_nodelay(true);
        let eng = engine.clone();
        let watcher = graceful.watcher();
        let mut conn_shutdown = shutdown_rx.clone();

        tokio::spawn(async move {
            let _permit = permit;
            let first_req_deadline = tokio::time::Instant::now() + limits.header_read_timeout;

            // Reject completely silent TCP connections before allocating HTTP state.
            let mut first_byte = [0u8; 1];
            let peek_result = tokio::select! {
                res = tokio::time::timeout_at(first_req_deadline, stream.peek(&mut first_byte)) => res,
                _ = conn_shutdown.changed() => return,
            };
            match peek_result {
                Ok(Ok(n)) if n > 0 => {}
                _ => return,
            }

            let saw_request = Arc::new(AtomicBool::new(false));
            let saw_request_svc = saw_request.clone();
            let svc = service_fn(move |req| {
                saw_request_svc.store(true, Ordering::Release);
                handle_request(eng.clone(), req)
            });

            let mut builder = ServerBuilder::new(TokioExecutor::new());
            builder
                .http1()
                .timer(TokioTimer::new())
                .header_read_timeout(limits.header_read_timeout);
            builder
                .http2()
                .timer(TokioTimer::new())
                .keep_alive_interval(Some(limits.h2_keep_alive_interval))
                .keep_alive_timeout(limits.h2_keep_alive_timeout)
                .max_concurrent_streams(limits.h2_max_concurrent_streams);

            let io = TokioIo::new(stream);
            let conn = builder.serve_connection(io, svc).into_owned();
            let fut = watcher.watch(conn);
            tokio::pin!(fut);

            tokio::select! {
                _ = &mut fut => {}
                _ = tokio::time::sleep_until(first_req_deadline) => {
                    if !saw_request.load(Ordering::Acquire) {
                        // Connection never sent a complete request head (e.g. partial H2 preface,
                        // H2 preface without SETTINGS, or idle H2 handshake with zero requests).
                        return;
                    }
                    let _ = fut.await;
                }
            }
        });
    }

    // Wake any tasks still waiting on initial-byte peek so they exit immediately.
    let _ = shutdown_tx.send(true);

    // Close the listening socket immediately so load balancers get ECONNREFUSED instead of
    // queueing new handshakes in the kernel backlog while in-flight connections drain.
    drop(listener);
    let drain_secs = Config::global().shutdown_timeout_secs;
    match tokio::time::timeout(
        Duration::from_secs(drain_secs),
        graceful.shutdown(),
    )
    .await
    {
        Ok(()) => tracing::info!("all in-flight connections drained"),
        Err(_) => {
            tracing::warn!(timeout_secs = drain_secs, "graceful shutdown timed out; forcing exit");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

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

        let custom = ServerLimits::from_lookup(&|k| {
            (k == MAX_CONNECTIONS_ENV).then(|| "512".to_string())
        });
        assert_eq!(custom.max_connections, 512);

        let zero = ServerLimits::from_lookup(&|k| {
            (k == MAX_CONNECTIONS_ENV).then(|| "0".to_string())
        });
        assert_eq!(zero.max_connections, DEFAULT_MAX_CONNECTIONS);

        let invalid = ServerLimits::from_lookup(&|k| {
            (k == MAX_CONNECTIONS_ENV).then(|| "not-a-number".to_string())
        });
        assert_eq!(invalid.max_connections, DEFAULT_MAX_CONNECTIONS);
    }
}
