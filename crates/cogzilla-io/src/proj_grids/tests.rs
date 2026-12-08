use super::ProjGridStore;
use crate::test_http::{MockHttpServer, MockResponse};

#[test]
fn accepts_only_bare_names_and_clean_bases() {
    let s = ProjGridStore::cdn();
    assert_eq!(s.url_for("us_noaa_conus.tif").unwrap(), "https://cdn.proj.org/us_noaa_conus.tif");
    for bad in ["", "../x.tif", ".hidden", "a/b.tif", "x.tif?y", "%2e%2e"] {
        assert!(s.url_for(bad).is_err(), "{bad}");
    }
    for bad in ["ftp://x/", "https://cdn.proj.org", "https://u@cdn.proj.org/", "https:///", "file:///tmp/"] {
        assert!(ProjGridStore::with_base(bad).is_err(), "{bad}");
    }
}

#[tokio::test]
async fn range_reads_and_refuses_cross_origin_redirects() {
    let data: Vec<u8> = (0..=255u8).collect();
    let other = MockHttpServer::spawn(|_| MockResponse::ok("evil")).await;
    let evil = format!("{}/g.tif", other.url());
    let srv = MockHttpServer::spawn(move |req| {
        if req.path == "/moved.tif" {
            MockResponse::status(302, []).header("Location", evil.clone())
        } else {
            MockResponse::range_bytes(&req, &data)
        }
    })
    .await;
    let s = ProjGridStore::with_base(&format!("{}/", srv.url())).unwrap();
    assert_eq!(&s.get_range("g.tif", 10, 4).await.unwrap()[..], &[10, 11, 12, 13]);
    assert!(s.get_range("moved.tif", 0, 4).await.is_err());
    assert_eq!(s.request_count(), 2);
}
