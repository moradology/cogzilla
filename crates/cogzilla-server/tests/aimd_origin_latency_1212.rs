//! Regression test for GitHub issue #1212:
//! HTTP AIMD admission control must respond to local server saturation rather than
//! upstream origin latency, so a cold 4-vCPU server with default settings serves a
//! 16-tile viewport of uncached tiles from a 250 ms origin with zero HTTP 429s.

mod common;

use std::sync::Arc;
use std::time::Duration;

use cogzilla_api::{AimdLimiter, TileEngine};
use cogzilla_io::CogStore;
use cogzilla_proj::{TileCoord, tile_bounds_3857};
use common::{GeoTiffBuilder, get};
use http_body_util::Full;
use hyper::body::Bytes;
use hyper::header::CONTENT_LENGTH;
use hyper::service::service_fn;
use hyper::{Method, Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use hyper_util::server::conn::auto::Builder as ConnBuilder;
use tokio::net::TcpListener;

fn build_tiled_3857_cog(base_tile: TileCoord, dim: u32, tile_dim: u32, val: u8) -> Vec<u8> {
    let (min_x, min_y, max_x, max_y) = tile_bounds_3857(base_tile);
    let n_tiles = ((dim / tile_dim) * (dim / tile_dim)) as usize;
    let tile_px = (tile_dim * tile_dim) as usize;
    let blocks = vec![vec![val; tile_px]; n_tiles];
    GeoTiffBuilder::new(dim, dim)
        .geo_bbox(3857, [min_x, min_y, max_x, max_y])
        .tiled(tile_dim, tile_dim)
        .compression(1)
        .tiles_bytes(blocks)
        .build()
}

/// Spawn a minimal HTTP/1.1 byte-range origin that adds `latency` before answering every request.
async fn spawn_slow_range_origin(data: Vec<u8>, latency: Duration) -> (String, tokio::task::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let data = Arc::new(data);
    let handle = tokio::spawn(async move {
        while let Ok((stream, _)) = listener.accept().await {
            let data = Arc::clone(&data);
            tokio::spawn(async move {
                let svc = service_fn(move |req: Request<hyper::body::Incoming>| {
                    let data = Arc::clone(&data);
                    async move {
                        tokio::time::sleep(latency).await;
                        let total = data.len();
                        if req.method() == Method::HEAD {
                            return Ok::<_, std::convert::Infallible>(
                                Response::builder()
                                    .status(StatusCode::OK)
                                    .header(CONTENT_LENGTH, total.to_string())
                                    .header("accept-ranges", "bytes")
                                    .header("etag", "\"slow-v1\"")
                                    .body(Full::new(Bytes::new()))
                                    .unwrap(),
                            );
                        }
                        let range_hdr = req
                            .headers()
                            .get(hyper::header::RANGE)
                            .and_then(|v| v.to_str().ok());
                        if let Some(spec) = range_hdr.and_then(|r| r.strip_prefix("bytes="))
                            && let Some((s, e)) = spec.split_once('-')
                            && let Ok(start) = s.parse::<usize>()
                        {
                            let end_inc = if e.is_empty() {
                                total.saturating_sub(1)
                            } else {
                                e.parse::<usize>().unwrap_or(total - 1).min(total - 1)
                            };
                            let slice = Bytes::copy_from_slice(&data[start..=end_inc]);
                            return Ok(Response::builder()
                                .status(StatusCode::PARTIAL_CONTENT)
                                .header("content-range", format!("bytes {start}-{end_inc}/{total}"))
                                .header(CONTENT_LENGTH, slice.len().to_string())
                                .header("accept-ranges", "bytes")
                                .header("etag", "\"slow-v1\"")
                                .body(Full::new(slice))
                                .unwrap());
                        }
                        let all = Bytes::copy_from_slice(&data);
                        Ok(Response::builder()
                            .status(StatusCode::OK)
                            .header(CONTENT_LENGTH, all.len().to_string())
                            .header("accept-ranges", "bytes")
                            .header("etag", "\"slow-v1\"")
                            .body(Full::new(all))
                            .unwrap())
                    }
                });
                let _ = ConnBuilder::new(hyper_util::rt::TokioExecutor::new())
                    .serve_connection(TokioIo::new(stream), svc)
                    .await;
            });
        }
    });
    (format!("http://{addr}/slow.tif"), handle)
}

/// Issue #1212:
/// A 4-vCPU CPU-only default AIMD limiter (`initial = 16, min = 4, target = 150ms`) serving
/// consecutive viewports of 16 distinct uncached tiles from a 250ms origin must NOT shrink
/// `aimd.current_limit()` and must return zero HTTP 429 responses.
#[tokio::test]
async fn cold_16_tile_viewports_from_250ms_origin_never_429_1212() {
    let base = TileCoord { z: 10, x: 163, y: 395 };
    // 4x4 grid of 256x256 tiles (1024x1024) covering z12 tiles x=652..656, y=1580..1584.
    let cog = build_tiled_3857_cog(base, 1024, 256, 128);
    let (url, server_handle) = spawn_slow_range_origin(cog, Duration::from_millis(250)).await;

    let store = Arc::new(CogStore::builder().cache_mb(32).build());
    // Exact 4-vCPU CPU-only defaults: initial=16, min=4, max=4096, target=150ms.
    let engine = Arc::new(
        TileEngine::with_store_and_tile_cache(store, 32 * 1024 * 1024)
            .with_aimd(AimdLimiter::new(true, 16, 4, 4096, 150)),
    );

    // Viewport 1: 16 distinct uncached z12 tiles issued concurrently (cold open + cold blocks).
    let mut futs = Vec::with_capacity(16);
    for dy in 0..4u32 {
        for dx in 0..4u32 {
            let eng = Arc::clone(&engine);
            let path = format!(
                "/cog/tiles/WebMercatorQuad/12/{}/{}.npy?url={url}",
                652 + dx,
                1580 + dy
            );
            futs.push(tokio::spawn(async move { get(&eng, &path).await.status }));
        }
    }
    let mut rejected = 0usize;
    for h in futs {
        let status = h.await.unwrap();
        if status == StatusCode::TOO_MANY_REQUESTS {
            rejected += 1;
        }
        assert_eq!(status, StatusCode::OK, "expected 200 OK on cold viewport 1");
    }
    assert_eq!(rejected, 0, "cold 16-tile viewport from 250ms origin must produce 0 HTTP 429s");
    assert!(
        engine.aimd.current_limit() >= 16,
        "250ms origin latency must not shrink AIMD limit below initial 16 (got {})",
        engine.aimd.current_limit()
    );

    // Viewport 2: 16 distinct uncached z13 tiles (different TileCache keys, still served cleanly).
    let mut futs2 = Vec::with_capacity(16);
    for dy in 0..4u32 {
        for dx in 0..4u32 {
            let eng = Arc::clone(&engine);
            let path = format!(
                "/cog/tiles/WebMercatorQuad/13/{}/{}.npy?url={url}",
                1304 + dx,
                3160 + dy
            );
            futs2.push(tokio::spawn(async move { get(&eng, &path).await.status }));
        }
    }
    for h in futs2 {
        let status = h.await.unwrap();
        assert_eq!(status, StatusCode::OK, "expected 200 OK on viewport 2");
    }
    assert!(
        engine.aimd.current_limit() >= 16,
        "AIMD limit must remain >= 16 across viewports (got {})",
        engine.aimd.current_limit()
    );

    server_handle.abort();
}
