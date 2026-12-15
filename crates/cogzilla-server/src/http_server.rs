//! HTTP/1.1 + HTTP/2 TCP listener lifecycle and graceful connection draining.

mod flow_watch;
mod write_timeout;
use flow_watch::{FlowWatch, FlowWatchedBody};
use write_timeout::WriteTimeout;

use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use hyper::service::service_fn;
use hyper_util::rt::{TokioExecutor, TokioIo, TokioTimer};
use hyper_util::server::conn::auto::Builder as ServerBuilder;
use tokio::net::TcpListener;
use tokio::sync::watch;
use tokio::task::JoinSet;

use cogzilla_api::config::{Config, ConfigSource};
use cogzilla_api::engine::TileEngine;
use cogzilla_api::handle_request;

/// Environment variable overriding the maximum number of concurrent TCP connections.
pub const MAX_CONNECTIONS_ENV: &str = "COGZILLA_MAX_CONNECTIONS";

/// Environment variable overriding the maximum time a socket write may stall.
pub const RESPONSE_WRITE_TIMEOUT_ENV: &str = "COGZILLA_RESPONSE_WRITE_TIMEOUT_SECS";

/// Default idle timeout for writes on an accepted connection.
pub const DEFAULT_RESPONSE_WRITE_TIMEOUT: Duration = Duration::from_secs(30);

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
    /// Maximum time a transport write or HTTP/2 response body may stall.
    pub response_write_timeout: Duration,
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
            response_write_timeout: DEFAULT_RESPONSE_WRITE_TIMEOUT,
            h2_keep_alive_interval: DEFAULT_H2_KEEP_ALIVE_INTERVAL,
            h2_keep_alive_timeout: DEFAULT_H2_KEEP_ALIVE_TIMEOUT,
            h2_max_concurrent_streams: DEFAULT_H2_MAX_CONCURRENT_STREAMS,
            max_connections: DEFAULT_MAX_CONNECTIONS,
        }
    }
}

impl ServerLimits {
    /// Apply `COGZILLA_MAX_CONNECTIONS` and `COGZILLA_RESPONSE_WRITE_TIMEOUT_SECS` to the defaults.
    pub fn from_env() -> Self {
        Self::from_lookup(&|k| std::env::var(k).ok())
    }

    /// Resolve active HTTP listener [`ServerLimits`] env options from the process environment,
    /// formatted as `(ENV_VAR, effective_value, source)` triples for `--print-config`.
    pub fn entries_with_sources() -> Vec<(&'static str, String, ConfigSource)> {
        Self::entries_with_sources_from_lookup(&|k| std::env::var(k).ok())
    }

    /// Resolve active HTTP listener [`ServerLimits`] env options from an arbitrary lookup function,
    /// formatted as `(ENV_VAR, effective_value, source)` triples for `--print-config` and tests.
    pub fn entries_with_sources_from_lookup(
        lookup: &dyn Fn(&str) -> Option<String>,
    ) -> Vec<(&'static str, String, ConfigSource)> {
        let (limits, max_connections_source, response_write_timeout_source) =
            Self::resolve_with_sources(lookup);
        vec![
            (
                MAX_CONNECTIONS_ENV,
                limits.max_connections.to_string(),
                max_connections_source,
            ),
            (
                RESPONSE_WRITE_TIMEOUT_ENV,
                limits.response_write_timeout.as_secs().to_string(),
                response_write_timeout_source,
            ),
        ]
    }

    fn from_lookup(lookup: &dyn Fn(&str) -> Option<String>) -> Self {
        Self::resolve_with_sources(lookup).0
    }

    fn resolve_with_sources(
        lookup: &dyn Fn(&str) -> Option<String>,
    ) -> (Self, ConfigSource, ConfigSource) {
        let mut limits = Self::default();
        let mut max_connections_source = ConfigSource::Default;
        let mut response_write_timeout_source = ConfigSource::Default;
        if let Some(raw) = lookup(MAX_CONNECTIONS_ENV) {
            let trimmed = raw.trim();
            match trimmed.parse::<usize>() {
                Ok(n) if n > 0 => {
                    limits.max_connections = n;
                    max_connections_source = ConfigSource::Env;
                }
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
        if let Some(raw) = lookup(RESPONSE_WRITE_TIMEOUT_ENV) {
            match raw.trim().parse::<u64>() {
                Ok(secs) if secs > 0 => {
                    limits.response_write_timeout = Duration::from_secs(secs);
                    response_write_timeout_source = ConfigSource::Env;
                }
                _ => tracing::warn!(
                    env = RESPONSE_WRITE_TIMEOUT_ENV,
                    value = %raw,
                    "invalid write timeout; using default"
                ),
            }
        }
        (
            limits,
            max_connections_source,
            response_write_timeout_source,
        )
    }
}

/// Bind and serve HTTP/1.1 + HTTP/2 requests until shutdown.
pub async fn serve(engine: Arc<TileEngine>, addr: SocketAddr) -> std::io::Result<()> {
    let listener = TcpListener::bind(addr).await?;
    serve_listener(engine, listener).await
}

// Only an actual signal should win the shutdown select. Leave the other
// handler active if this one could not be installed.
async fn signal_received(name: &str, result: std::io::Result<()>) {
    if let Err(error) = result {
        tracing::error!(%error, signal = name, "shutdown signal handler failed");
        std::future::pending::<()>().await;
    }
}

async fn shutdown_signal() {
    let ctrl_c = async {
        signal_received("Ctrl-C", tokio::signal::ctrl_c().await).await;
    };
    #[cfg(unix)]
    let terminate = async {
        use tokio::signal::unix::{SignalKind, signal};
        let result = match signal(SignalKind::terminate()) {
            Ok(mut sig) => sig
                .recv()
                .await
                .ok_or_else(|| std::io::Error::other("signal stream closed")),
            Err(error) => Err(error),
        };
        signal_received("SIGTERM", result).await;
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
    let mut connections = JoinSet::new();
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let mut last_cap_warn: Option<tokio::time::Instant> = None;
    let mut dropped_since_warn: u64 = 0;

    tokio::pin!(shutdown);
    loop {
        let (stream, _) = tokio::select! {
            biased;
            _ = &mut shutdown => {
                tracing::info!("shutdown signal received; draining in-flight connections");
                break;
            }
            _ = connections.join_next(), if !connections.is_empty() => continue,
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

        if connections.len() >= max_connections {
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
        }

        let _ = stream.set_nodelay(true);
        let eng = engine.clone();
        let watcher = graceful.watcher();
        let mut conn_shutdown = shutdown_rx.clone();

        connections.spawn(async move {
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

            serve_connection(stream, eng, watcher, limits, first_req_deadline).await;
        });
    }

    // Wake any tasks still waiting on initial-byte peek so they exit immediately.
    let _ = shutdown_tx.send(true);

    // Close the listening socket immediately so load balancers get ECONNREFUSED instead of
    // queueing new handshakes in the kernel backlog while in-flight connections drain.
    drop(listener);
    let drain_secs = Config::global().shutdown_timeout_secs;
    let drain = async {
        graceful.shutdown().await;
        while connections.join_next().await.is_some() {}
    };
    if tokio::time::timeout(Duration::from_secs(drain_secs), drain)
        .await
        .is_err()
    {
        tracing::warn!(
            timeout_secs = drain_secs,
            "graceful shutdown timed out; aborting connections"
        );
        connections.shutdown().await;
    } else {
        tracing::info!("all in-flight connections drained");
    }
    Ok(())
}

async fn serve_connection(
    stream: impl tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin + Send + 'static,
    eng: Arc<TileEngine>,
    watcher: hyper_util::server::graceful::Watcher,
    limits: ServerLimits,
    first_req_deadline: tokio::time::Instant,
) {
    let saw_request = Arc::new(AtomicBool::new(false));
    let saw_request_svc = saw_request.clone();
    let flows = FlowWatch::default();
    let service_flows = flows.clone();
    let svc = service_fn(move |req: hyper::Request<_>| {
        saw_request_svc.store(true, Ordering::Release);
        let watch = (req.version() == hyper::Version::HTTP_2).then(|| service_flows.clone());
        let response = handle_request(eng.clone(), req);
        async move {
            response
                .await
                .map(|res| res.map(|body| FlowWatchedBody::new(body, watch)))
        }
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

    let io = TokioIo::new(WriteTimeout::new(stream, limits.response_write_timeout));
    let conn = builder.serve_connection(io, svc).into_owned();
    // Erase the router's deeply nested future at the connection boundary.
    let mut fut: std::pin::Pin<Box<dyn Future<Output = _> + Send>> = Box::pin(watcher.watch(conn));

    let timeout = limits.response_write_timeout;
    let stalled = flows.stalled(timeout);
    tokio::pin!(stalled);
    loop {
        tokio::select! {
            _ = &mut fut => return,
            _ = &mut stalled, if !timeout.is_zero() => {
                tracing::warn!(?timeout, "HTTP/2 response stalled; closing connection");
                return;
            }
            _ = tokio::time::sleep_until(first_req_deadline), if !saw_request.load(Ordering::Acquire) => {
                // A request may have arrived while polling the connection.
                if !saw_request.load(Ordering::Acquire) {
                    return;
                }
            }
        }
    }
}

#[cfg(test)]
#[tokio::test]
async fn failed_signal_registration_does_not_trigger_shutdown() {
    for name in ["Ctrl-C", "SIGTERM"] {
        tokio::select! {
            biased;
            _ = signal_received(name, Err(std::io::Error::other("unavailable"))) => panic!("spurious shutdown"),
            _ = signal_received("other", Ok(())) => {}
        }
    }
}

#[cfg(test)]
mod tests;
