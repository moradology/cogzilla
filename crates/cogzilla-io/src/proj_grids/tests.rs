use super::ProjGridStore;
use crate::test_http::{MockHttpServer, MockResponse};
use std::sync::{Arc, Mutex};

#[test]
fn accepts_only_bare_names_and_clean_bases() {
    let s = ProjGridStore::cdn().unwrap();
    assert_eq!(
        s.url_for("us_noaa_conus.tif").unwrap(),
        "https://cdn.proj.org/us_noaa_conus.tif"
    );
    for bad in ["", "../x.tif", ".hidden", "a/b.tif", "x.tif?y", "%2e%2e"] {
        assert!(s.url_for(bad).is_err(), "{bad}");
    }
    for bad in [
        "ftp://x/",
        "https://cdn.proj.org",
        "https://u@cdn.proj.org/",
        "https:///",
        "file:///tmp/",
    ] {
        assert!(ProjGridStore::with_base(bad).is_err(), "{bad}");
    }
}

#[tokio::test]
async fn range_reads_with_validator_and_refuses_cross_origin_redirects() {
    let data: Vec<u8> = (0..=255u8).collect();
    let other = MockHttpServer::spawn(|_| MockResponse::ok("evil")).await;
    let evil = format!("{}/g.tif", other.url());
    let srv = MockHttpServer::spawn(move |req| {
        if req.path == "/moved.tif" {
            MockResponse::status(302, []).header("Location", evil.clone())
        } else {
            MockResponse::range_bytes(&req, &data).header("ETag", "\"v1\"")
        }
    })
    .await;
    let s = ProjGridStore::with_base(&format!("{}/", srv.url())).unwrap();
    let r = s.get_range("g.tif", 10, 4).await.unwrap();
    assert_eq!(
        (&r.bytes[..], r.validator.as_deref()),
        (&[10, 11, 12, 13][..], Some("\"v1\""))
    );
    assert_eq!(
        &s.get_range("g.tif", 250, 100).await.unwrap().bytes[..],
        &[250, 251, 252, 253, 254, 255]
    );
    assert!(s.get_range("moved.tif", 0, 4).await.is_err());
    assert_eq!(s.request_count(), 3);
}

/// Runs in a child process with GDAL credential variables set (see the test below).
#[tokio::test]
async fn child_sends_no_gdal_credentials() {
    if std::env::var_os("CGZ_PROJ_GRID_CHILD").is_none() {
        return;
    }
    let seen: Arc<Mutex<Vec<String>>> = Arc::default();
    let log = Arc::clone(&seen);
    let srv = MockHttpServer::spawn(move |req| {
        log.lock().unwrap().push(req.raw.to_ascii_lowercase());
        MockResponse::range_bytes(&req, b"0123456789")
    })
    .await;
    let s = ProjGridStore::with_base(&format!("{}/", srv.url())).unwrap();
    s.get_range("g.tif", 0, 4).await.unwrap();
    let raw = seen.lock().unwrap().join("\n");
    assert!(raw.contains("range: bytes=0-3"), "{raw}");
    for leaked in ["authorization", "secret-token", "x-private", "user:pass"] {
        assert!(
            !raw.contains(leaked),
            "grid request carried {leaked}: {raw}"
        );
    }
}

#[test]
fn grid_requests_never_carry_gdal_credentials() {
    // Environment variables are process-wide, so the check runs in a child test process.
    let exe = std::env::current_exe().unwrap();
    let out = std::process::Command::new(exe)
        .args([
            "--exact",
            "proj_grids::tests::child_sends_no_gdal_credentials",
            "--nocapture",
        ])
        .env("CGZ_PROJ_GRID_CHILD", "1")
        .env("GDAL_HTTP_BEARER", "secret-token")
        .env("GDAL_HTTP_USERPWD", "user:pass")
        .env("GDAL_HTTP_HEADERS", "X-Private: secret-token")
        .env("COGZILLA_ALLOWED_URL_PREFIXES", "http://127.0.0.1")
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success() && text.contains("1 passed"),
        "{text}{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[tokio::test]
async fn get_range_guards_overflow_rejects_nonzero_200_and_validates_206_headers() {
    let srv =
        MockHttpServer::spawn(|req| match req.path.as_str() {
            "/ok200.tif" => MockResponse::ok("0123456789abcdef"),
            "/ok206_no_cr.tif" => MockResponse::status(206, b"abcd".to_vec()),
            "/ok206_star.tif" => {
                MockResponse::status(206, b"wxyz".to_vec()).header("Content-Range", "bytes 10-13/*")
            }
            "/bad_cr.tif" => {
                MockResponse::status(206, b"0123".to_vec()).header("Content-Range", "bytes 0-3/100")
            }
            "/plus_cr.tif" => MockResponse::status(206, b"0123".to_vec())
                .header("Content-Range", "bytes +10-+13/+100"),
            "/end_ge_total.tif" => MockResponse::status(206, b"0123".to_vec())
                .header("Content-Range", "bytes 10-13/13"),
            "/bad_total.tif" => MockResponse::status(206, b"0123".to_vec())
                .header("Content-Range", "bytes 10-13/abc"),
            "/non_ascii_cr.tif" => MockResponse::status(206, b"0123".to_vec())
                .header("Content-Range", "bytes 10-13/100\u{00ff}"),
            "/non_ascii_ct.tif" => MockResponse::status(206, b"0123".to_vec())
                .header("Content-Type", "application/octet-stream\u{00ff}")
                .header("Content-Range", "bytes 10-13/100"),
            "/multipart.tif" => MockResponse::status(206, b"--xyz\r\n".to_vec())
                .header("Content-Type", "multipart/byteranges; boundary=xyz")
                .header("Content-Range", "bytes 10-13/100"),
            "/dup_cr.tif" => MockResponse::status(206, b"0123".to_vec())
                .header("Content-Range", "bytes 10-13/100")
                .header("Content-Range", "bytes 0-3/100"),
            "/comma_cr.tif" => MockResponse::status(206, b"0123".to_vec())
                .header("Content-Range", "bytes 10-13/100, bytes 0-3/100"),
            "/garbage_cr.tif" => MockResponse::status(206, b"0123".to_vec())
                .header("Content-Range", "bytes 10-garbage"),
            "/reversed_cr.tif" => MockResponse::status(206, b"0123".to_vec())
                .header("Content-Range", "bytes 10-3/100"),
            "/comma_ct.tif" => MockResponse::status(206, b"0123".to_vec())
                .header(
                    "Content-Type",
                    "application/octet-stream, multipart/byteranges; boundary=xyz",
                )
                .header("Content-Range", "bytes 10-13/100"),
            "/dup_ct.tif" => MockResponse::status(206, b"0123".to_vec())
                .header("Content-Type", "application/octet-stream")
                .header("Content-Type", "multipart/byteranges; boundary=xyz")
                .header("Content-Range", "bytes 10-13/100"),
            _ => MockResponse::status(404, []),
        })
        .await;
    let s = ProjGridStore::with_base(&format!("{}/", srv.url())).unwrap();

    // 1. Range overflow fails before sending any HTTP request.
    assert!(matches!(
        s.get_range("ok200.tif", u64::MAX, 1).await,
        Err(crate::IoError::InvalidUri(_))
    ));
    assert!(matches!(
        s.get_range("ok200.tif", u64::MAX - 5, 10).await,
        Err(crate::IoError::InvalidUri(_))
    ));
    assert_eq!(s.request_count(), 0);

    // 2. 200 OK at offset 0 succeeds; 200 OK at offset > 0 is rejected with RangeNotSupported.
    let prefix = s.get_range("ok200.tif", 0, 4).await.unwrap();
    assert_eq!(&prefix.bytes[..], b"0123");
    assert!(matches!(
        s.get_range("ok200.tif", 4, 4).await,
        Err(crate::IoError::RangeNotSupported { .. })
    ));

    // 3. 206 with mismatched Content-Range, non-ASCII headers, or multipart/byteranges is rejected;
    // missing Content-Range follows validate_content_range_headers parity.
    assert_eq!(
        &s.get_range("ok206_no_cr.tif", 10, 4).await.unwrap().bytes[..],
        b"abcd"
    );
    assert_eq!(
        &s.get_range("ok206_star.tif", 10, 4).await.unwrap().bytes[..],
        b"wxyz"
    );
    for path in [
        "bad_cr.tif",
        "plus_cr.tif",
        "end_ge_total.tif",
        "bad_total.tif",
        "non_ascii_cr.tif",
        "non_ascii_ct.tif",
        "multipart.tif",
        "dup_cr.tif",
        "comma_cr.tif",
        "garbage_cr.tif",
        "reversed_cr.tif",
        "comma_ct.tif",
        "dup_ct.tif",
    ] {
        assert!(
            matches!(
                s.get_range(path, 10, 4).await,
                Err(crate::IoError::RangeNotSupported { .. })
            ),
            "expected RangeNotSupported for {path}"
        );
    }
}

#[tokio::test]
async fn grid_206_must_be_complete_or_clamped_at_eof_3086() {
    // (Content-Range, body) for a request of bytes 0-99.
    for (content_range, len) in [
        ("bytes 0-99/1000", 50),
        ("bytes 0-99/1000", 101),
        ("bytes 0-49/1000", 50),
        ("bytes 0-49/*", 50),
    ] {
        let srv = MockHttpServer::spawn(move |_| {
            MockResponse::status(206, vec![0u8; len]).header("Content-Range", content_range)
        })
        .await;
        let s = ProjGridStore::with_base(&format!("{}/", srv.url())).unwrap();
        let got = s.get_range("g.tif", 0, 100).await;
        assert!(got.is_err(), "{content_range} {len}: {got:?}");
    }

    let srv = MockHttpServer::spawn(|_| MockResponse::partial(vec![1u8; 50], 0, 49, 50)).await;
    let s = ProjGridStore::with_base(&format!("{}/", srv.url())).unwrap();
    let got = s.get_range("g.tif", 0, 100).await.unwrap();
    assert_eq!(&got.bytes[..], &[1u8; 50][..]);
}
