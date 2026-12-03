//! End-to-end regression test for #1304:
//! A minimal TIFF tagged with JPEG XL compression (50002) containing a crafted stalling
//! codestream must fail fast with an HTTP error on `/cog/preview.png`, `/cog/statistics`,
//! and `/cog/bbox` instead of pinning a worker at 100% CPU forever.

use crate::common;
use std::time::{Duration, Instant};

use common::{GeoTiffBuilder, TempDir, get, test_engine};
use hyper::StatusCode;

/// Build a ~60-byte ISOBMFF JXL container whose trailing partial box header causes
/// `jxl-oxide`'s `feed_bytes` to consume 0 bytes while `try_init` returns `NeedMoreData`.
fn stalling_jxl_container_payload() -> Vec<u8> {
    let mut out = Vec::new();
    let push_box = |dst: &mut Vec<u8>, tag: &[u8; 4], payload: &[u8]| {
        let total = (8 + payload.len()) as u32;
        dst.extend_from_slice(&total.to_be_bytes());
        dst.extend_from_slice(tag);
        dst.extend_from_slice(payload);
    };
    push_box(&mut out, b"JXL ", b"\r\n\x87\n");
    push_box(&mut out, b"ftyp", b"jxl \0\0\0\0jxl ");
    // Truncated bare codestream inside jxlc box, followed by a 3-byte trailing box header fragment.
    push_box(&mut out, b"jxlc", &[0xFF, 0x0A, 0x00, 0x00]);
    out.extend_from_slice(&[0x00, 0x00, 0x00]);
    out
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn jxl_stalling_tile_fails_fast_on_preview_statistics_and_bbox() {
    let tmp = TempDir::new("1304_jxl_stall");
    let tif_path = tmp.join("stalling_jxl.tif");
    let payload = stalling_jxl_container_payload();
    assert!(
        payload.len() <= 64,
        "expected crafted JXL payload around 60 bytes, got {}",
        payload.len()
    );

    let tif_bytes = GeoTiffBuilder::new(16, 16)
        .tiled(16, 16)
        .compression(50002)
        .geo_4326_bbox([-10.0, -10.0, 10.0, 10.0])
        .pixels_bytes(payload)
        .build();
    std::fs::write(&tif_path, &tif_bytes).unwrap();

    let engine = test_engine();
    let url = tif_path.to_string_lossy();
    let deadline = Duration::from_secs(2);

    // `/cog/info` only reads TIFF metadata and succeeds quickly.
    let info = tokio::time::timeout(deadline, get(&engine, &format!("/cog/info?url={url}")))
        .await
        .expect("/cog/info timed out");
    assert_eq!(info.status, StatusCode::OK);

    // Decode-triggering routes must return a 502/4xx error quickly rather than hanging.
    let routes = [
        format!("/cog/preview.png?url={url}"),
        format!("/cog/statistics?url={url}"),
        format!("/cog/bbox/-10,-10,10,10.png?url={url}"),
    ];
    for route in routes {
        let start = Instant::now();
        let resp = tokio::time::timeout(deadline, get(&engine, &route))
            .await
            .unwrap_or_else(|_| panic!("{route} timed out (likely infinite JXL loop)"));
        let elapsed = start.elapsed();
        assert!(
            resp.status == StatusCode::BAD_GATEWAY || resp.status.is_client_error(),
            "{route} expected 502 or 4xx on corrupt JXL tile, got {} ({:?})",
            resp.status,
            String::from_utf8_lossy(&resp.body),
        );
        assert!(
            elapsed < Duration::from_secs(1),
            "{route} took {elapsed:?} to fail on corrupt JXL tile"
        );
    }
}
