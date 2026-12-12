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
