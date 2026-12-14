//! Regression test for #1143:
//! A standard COG tile request must not abort the debug `cogzilla-server`
//! binary with a Tokio worker stack overflow when `RUST_MIN_STACK` is unset.

use crate::common;
use std::net::TcpListener;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use common::{GeoTiffBuilder, TempDir};

struct ChildGuard(Child);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn free_ephemeral_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    listener.local_addr().expect("local addr").port()
}

#[tokio::test]
async fn debug_server_handles_cog_tile_request_without_rust_min_stack() {
    let tmp = TempDir::new("debug_stack_1143");
    let tif_path = tmp.join("rgb_f32.tif");

    // 3-band Float32 tiled GeoTIFF covering WebMercatorQuad tile 12/652/1583
    // (San Francisco Bay Area: lon [-122.695, -122.607], lat [37.718, 37.788]).
    let width = 64u32;
    let height = 64u32;
    let mut pixels = Vec::with_capacity((width * height * 3) as usize);
    for y in 0..height {
        for x in 0..width {
            pixels.push((x as f32 / width as f32) * 0.35);
            pixels.push((y as f32 / height as f32) * 0.35);
            pixels.push(0.15_f32);
        }
    }

    GeoTiffBuilder::new(width, height)
        .bands(3)
        .photometric(2)
        .tiled(64, 64)
        .geo_4326_bbox([-122.8, 37.5, -122.4, 37.9])
        .pixels_f32(&pixels)
        .write(&tif_path);

    let port = free_ephemeral_port();
    let bind_addr = format!("127.0.0.1:{port}");
    let bin = env!("CARGO_BIN_EXE_cogzilla-server");

    let child = Command::new(bin)
        .args(["--bind", &bind_addr])
        .env_remove("RUST_MIN_STACK")
        .env("COGZILLA_GPU_POLICY", "never")
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap_or_else(|e| panic!("failed to spawn {bin}: {e}"));
    let mut guard = ChildGuard(child);

    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(15))
        .build()
        .expect("build reqwest client");

    let health_url = format!("http://{bind_addr}/healthz");
    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        if let Some(status) = guard.0.try_wait().expect("poll child") {
            panic!("cogzilla-server exited prematurely during startup with {status}");
        }
        if let Ok(resp) = client.get(&health_url).send().await
            && resp.status() == reqwest::StatusCode::OK
        {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for {health_url} to return 200"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    let tile_url = format!(
        "http://{bind_addr}/cog/tiles/WebMercatorQuad/12/652/1583.png?url={}&bidx=1&bidx=2&bidx=3&rescale=0,0.35&reproject=bilinear",
        tif_path.to_string_lossy()
    );
    let resp = client
        .get(&tile_url)
        .send()
        .await
        .expect("tile request failed (server may have aborted on stack overflow)");

    assert_eq!(
        resp.status(),
        reqwest::StatusCode::OK,
        "expected HTTP 200 from {tile_url}"
    );
    let content_type = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    assert!(
        content_type.contains("image/png"),
        "expected image/png content-type, got '{content_type}'"
    );

    let body = resp.bytes().await.expect("read PNG body");
    assert!(
        body.len() > 8 && body.starts_with(b"\x89PNG\r\n\x1a\n"),
        "expected valid non-empty PNG bytes, got {} bytes",
        body.len()
    );

    assert!(
        guard
            .0
            .try_wait()
            .expect("poll child after request")
            .is_none(),
        "cogzilla-server should still be running after serving the tile"
    );
}
