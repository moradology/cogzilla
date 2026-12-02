#![cfg(all(feature = "native-io", not(target_arch = "wasm32")))]

use std::convert::Infallible;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use bytes::Bytes;
use cogzilla_io::cloud::{
    AzureConfig, AzureTarget, GcsConfig, GcsRequestContext, list_azure_prefix, list_gcs_prefix,
};
use cogzilla_io::s3::{S3Config, fetch_web_identity_credentials_from, list_s3_prefix};
use cogzilla_io::{AimdLimiter, GcsTokenCache, IoError, IoMetrics};
use http_body_util::Full;
use hyper::body::Incoming;
use hyper::service::service_fn;
use hyper::{Request, Response, StatusCode, Uri};
use hyper_util::rt::TokioIo;

macro_rules! fixture {
    ($filename:literal) => {
        include_str!(concat!("fixtures/xml/", $filename, ".xml"))
    };
}

#[derive(Clone, Copy)]
enum Provider {
    S3,
    Gcs,
    Azure,
}

async fn serve(status: u16, body: Bytes) -> String {
    serve_with_request_target(status, body, |_| {}).await
}

async fn serve_with_request_target(
    status: u16,
    body: Bytes,
    record_target: impl Fn(&Uri) + Send + 'static,
) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let (socket, _) = listener.accept().await.unwrap();
        let handler = service_fn(move |request: Request<Incoming>| {
            record_target(request.uri());
            let response = Response::builder()
                .status(StatusCode::from_u16(status).unwrap())
                .header("content-type", "application/xml")
                .body(Full::new(body.clone()))
                .unwrap();
            async { Ok::<_, Infallible>(response) }
        });
        // The client can close the connection after rejecting an oversized Content-Length.
        let _ = hyper::server::conn::http1::Builder::new()
            .serve_connection(TokioIo::new(socket), handler)
            .await;
    });
    format!("http://{addr}")
}

async fn list(provider: Provider, status: u16, body: Bytes) -> Result<Vec<String>, IoError> {
    let endpoint = serve(status, body).await;
    list_at_endpoint(provider, endpoint).await
}

async fn list_at_endpoint(provider: Provider, endpoint: String) -> Result<Vec<String>, IoError> {
    list_with(provider, endpoint, "", 1000).await
}

async fn list_with(
    provider: Provider,
    endpoint: String,
    prefix: &str,
    max_keys: usize,
) -> Result<Vec<String>, IoError> {
    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let limiter = AimdLimiter::new(1, 1);
    let metrics = IoMetrics::default();
    match provider {
        Provider::S3 => {
            let config = S3Config {
                endpoint_url: Some(endpoint),
                no_sign_request: true,
                force_path_style: true,
                max_retries: 0,
                ..S3Config::default()
            };
            list_s3_prefix(
                &cogzilla_io::s3::S3RequestContext {
                    client: &client,
                    cfg: &config,
                    dynamic_creds: None,
                    limiter: None,
                    metrics: None,
                },
                "bucket",
                prefix,
                max_keys,
            )
            .await
        }
        Provider::Gcs => {
            let config = GcsConfig {
                endpoint,
                no_sign: true,
                max_retries: 0,
                ..GcsConfig::default()
            };
            list_gcs_prefix(
                &GcsRequestContext {
                    client: &client,
                    cfg: &config,
                    token_cache: &GcsTokenCache::default(),
                    metrics: &metrics,
                    limiter: &limiter,
                },
                "bucket",
                prefix,
                max_keys,
            )
            .await
        }
        Provider::Azure => {
            let config = AzureConfig {
                endpoint_override: Some(endpoint),
                no_sign: true,
                max_retries: 0,
                ..AzureConfig::default()
            };
            let target = AzureTarget {
                account: "account".into(),
                container: "bucket".into(),
                blob: prefix.to_string(),
            };
            list_azure_prefix(&client, &target, &config, max_keys, &metrics, &limiter).await
        }
    }
}

// Asks for exactly the keys on the page, so a fixture captured mid-listing (`IsTruncated`
// true) is read as one page.
async fn assert_keys(name: &str, provider: Provider, xml: &'static str, expected: &[&str]) {
    let endpoint = serve(200, Bytes::from_static(xml.as_bytes())).await;
    let keys = list_with(provider, endpoint, "", expected.len())
        .await
        .unwrap();
    println!("{name}: {keys:?}");
    assert_eq!(keys, expected, "{name}");
}

#[tokio::test]
async fn s3_listing_requests_url_encoding() {
    let request_target = Arc::new(OnceLock::new());
    let recorded_target = Arc::clone(&request_target);
    let endpoint = serve_with_request_target(
        200,
        Bytes::from_static(b"<ListBucketResult/>"),
        move |target| recorded_target.set(target.clone()).unwrap(),
    )
    .await;

    list_at_endpoint(Provider::S3, endpoint).await.unwrap();

    let query = request_target.get().unwrap().query().unwrap();
    assert!(
        query.starts_with("encoding-type=url&list-type=2&"),
        "{query}"
    );
}

#[tokio::test]
async fn s3_listing_store_ignores_encoding_type() {
    assert_keys(
        "S3 response without EncodingType",
        Provider::S3,
        "<ListBucketResult><Contents><Key>literal%20name.tif</Key></Contents></ListBucketResult>",
        &["literal%20name.tif"],
    )
    .await;
}

#[tokio::test]
async fn listing_responses() {
    use Provider::{Azure, Gcs, S3};
    assert_keys(
        "S3 entities",
        S3,
        fixture!("s3-special"),
        &[
            "tree/a&b.tif",
            "tree/café.tif",
            "tree/literal%20.tif",
            "tree/snow-雪-A.tif",
        ],
    )
    .await;
    assert_keys(
        "S3 URL encoding",
        S3,
        fixture!("s3-encoded"),
        &["tree/café a&b+.tif", "tree/literal%20.tif"],
    )
    .await;
    assert_keys("S3 truncated", S3, fixture!("s3-truncated"), &[
        "ABI-L1b-RadC/2024/001/00/OR_ABI-L1b-RadC-M6C01_G16_s20240010001173_e20240010003546_c20240010004005.nc",
        "ABI-L1b-RadC/2024/001/00/OR_ABI-L1b-RadC-M6C01_G16_s20240010006173_e20240010008546_c20240010008583.nc",
    ]).await;
    assert_keys("GCS listing", Gcs, fixture!("gcs"), &[
        "LC08/01/001/002/LC08_L1GT_001002_20160817_20170322_01_T2/LC08_L1GT_001002_20160817_20170322_01_T2_ANG.txt",
        "LC08/01/001/002/LC08_L1GT_001002_20160817_20170322_01_T2/LC08_L1GT_001002_20160817_20170322_01_T2_B1.TIF",
        "LC08/01/001/002/LC08_L1GT_001002_20160817_20170322_01_T2/LC08_L1GT_001002_20160817_20170322_01_T2_B10.TIF",
    ]).await;
    assert_keys("Azure listing", Azure, fixture!("azure"), &[
        "_$azuretmpfolder$/a223892d-5c6b-4f9b-913b-ee3f608c6841part-00073-tid-5849318790271418554-257afbeb-bf9a-4847-a978-d1bf53c44882-77473.c000.snappy.parquet",
        "_manifest",
    ]).await;
    assert_keys(
        "Azure scoped and encoded names",
        Azure,
        fixture!("azure-extra"),
        &["café&short.tif", "special\u{fffe}+%20"],
    )
    .await;
    assert_keys(
        "MinIO listing",
        S3,
        fixture!("minio"),
        &["a&b.tif", "café+.tif", "literal%20.tif"],
    )
    .await;
    assert_keys(
        "MinIO encoded listing",
        S3,
        fixture!("minio-encoded"),
        &["a&b.tif", "café+.tif"],
    )
    .await;
    assert_keys(
        "MinIO encoded control",
        S3,
        fixture!("minio-control-encoded"),
        &["control\u{1}.tif"],
    )
    .await;
    assert_keys(
        "R2 published example",
        S3,
        fixture!("r2"),
        &["cat.png", "todos.txt"],
    )
    .await;
    assert_keys(
        "Ceph listing",
        S3,
        fixture!("ceph"),
        &[
            "data.zarr/statistics/ww/c/9/0/0",
            "data.zarr/statistics/ww/c/9/1/0",
        ],
    )
    .await;
    assert_keys(
        "Qualified names, comment, and CDATA",
        S3,
        r#"<s:ListBucketResult xmlns:s="http://s3.amazonaws.com/doc/2006-03-01/">
            <!-- <Key>phantom.tif</Key> --><s:Contents>
            <s:Key> prefix<![CDATA[ <&> ]]>&amp;test.tif </s:Key>
            </s:Contents><s:Contents><s:Key>z.tif</s:Key></s:Contents>
            <s:Contents><s:Key>z.tif</s:Key></s:Contents>
        </s:ListBucketResult>"#,
        &[" prefix <&> &test.tif ", "z.tif"],
    )
    .await;
}

#[tokio::test]
async fn listing_http_errors_and_malformed_successes() {
    use Provider::{Azure, Gcs, S3};
    for (name, provider, status, xml) in [
        ("S3", S3, 400, fixture!("s3-error")),
        ("GCS", Gcs, 404, fixture!("gcs-error")),
        ("Azure", Azure, 404, fixture!("azure-error")),
        ("MinIO", S3, 404, fixture!("minio-error")),
        ("Ceph", S3, 404, fixture!("ceph-error")),
    ] {
        let body = Bytes::from_static(xml.as_bytes());
        let failure = list(provider, status, body.clone()).await;
        println!("{name} error document at HTTP {status}: {failure:?}");
        assert!(
            matches!(failure, Err(IoError::HttpStatus { status: received, .. }) if received == status)
        );
        let unexpected_success = list(provider, 200, body).await;
        println!("{name} error document at HTTP 200: {unexpected_success:?}");
        assert!(matches!(unexpected_success, Err(IoError::Transport(_))));
    }
    for (name, xml) in [
        (
            "Literal control character in a key",
            "<ListBucketResult><Contents><Key>a\u{1}b</Key></Contents></ListBucketResult>",
        ),
        (
            "Character reference to a surrogate",
            "<ListBucketResult><Contents><Key>a&#xD800;b</Key></Contents></ListBucketResult>",
        ),
        (
            "Character reference out of range",
            "<ListBucketResult><Contents><Key>a&#x110000;b</Key></Contents></ListBucketResult>",
        ),
        (
            "Character reference with a sign",
            "<ListBucketResult><Contents><Key>a&#+65;b</Key></Contents></ListBucketResult>",
        ),
        (
            "IsTruncated that is not a boolean",
            "<ListBucketResult><IsTruncated>maybe</IsTruncated></ListBucketResult>",
        ),
        (
            "Truncated page without a continuation token",
            "<ListBucketResult><IsTruncated>true</IsTruncated><Contents><Key>a</Key></Contents></ListBucketResult>",
        ),
        (
            "EOF before root ends",
            "<ListBucketResult><Contents><Key>valid</Key></Contents>",
        ),
        (
            "Mismatched end tag",
            "<ListBucketResult><Contents><Key>valid</Key></Wrong></ListBucketResult>",
        ),
        (
            "Undefined entity",
            "<ListBucketResult><Contents><Key>&custom;</Key></Contents></ListBucketResult>",
        ),
        (
            "DOCTYPE",
            "<!DOCTYPE ListBucketResult [<!ENTITY custom 'value'>]><ListBucketResult/>",
        ),
    ] {
        let result = list(S3, 200, Bytes::from_static(xml.as_bytes())).await;
        println!("{name}: {result:?}");
        assert!(matches!(result, Err(IoError::Transport(_))), "{name}");
    }
}

/// Serves `pages[n]` to the n-th request (the last page repeats) and records each request target.
async fn serve_pages(pages: Vec<String>) -> (String, Arc<Mutex<Vec<String>>>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let targets = Arc::new(Mutex::new(Vec::new()));
    let recorded = Arc::clone(&targets);
    let pages = Arc::new(pages);
    tokio::spawn(async move {
        loop {
            let (socket, _) = listener.accept().await.unwrap();
            let recorded = Arc::clone(&recorded);
            let pages = Arc::clone(&pages);
            tokio::spawn(async move {
                let handler = service_fn(move |request: Request<Incoming>| {
                    let mut seen = recorded.lock().unwrap();
                    let page = pages[seen.len().min(pages.len() - 1)].clone();
                    seen.push(request.uri().to_string());
                    async { Ok::<_, Infallible>(Response::new(Full::new(Bytes::from(page)))) }
                });
                let _ = hyper::server::conn::http1::Builder::new()
                    .serve_connection(TokioIo::new(socket), handler)
                    .await;
            });
        }
    });
    (format!("http://{addr}"), targets)
}

fn s3_page(keys: &[&str], next_token: Option<&str>) -> String {
    let mut xml = String::from("<ListBucketResult>");
    for key in keys {
        xml.push_str(&format!("<Contents><Key>{key}</Key></Contents>"));
    }
    match next_token {
        Some(token) => xml.push_str(&format!(
            "<IsTruncated>true</IsTruncated><NextContinuationToken>{token}</NextContinuationToken>"
        )),
        None => xml.push_str("<IsTruncated>false</IsTruncated>"),
    }
    xml + "</ListBucketResult>"
}

/// The first page is a response captured from AWS S3 with `max-keys=2`; its continuation token
/// contains `+`, `/` and `=`, which must be percent-encoded when sent back.
#[tokio::test]
async fn s3_listing_follows_continuation_tokens() {
    let (endpoint, targets) = serve_pages(vec![
        fixture!("s3-truncated").to_string(),
        s3_page(&["z/3.nc", "z/4.nc"], Some("second token")),
        s3_page(&["z/5.nc"], None),
    ])
    .await;
    let keys = list_with(Provider::S3, endpoint, "ABI-L1b-RadC/", 1000)
        .await
        .unwrap();
    assert_eq!(keys, [
        "ABI-L1b-RadC/2024/001/00/OR_ABI-L1b-RadC-M6C01_G16_s20240010001173_e20240010003546_c20240010004005.nc",
        "ABI-L1b-RadC/2024/001/00/OR_ABI-L1b-RadC-M6C01_G16_s20240010006173_e20240010008546_c20240010008583.nc",
        "z/3.nc",
        "z/4.nc",
        "z/5.nc",
    ]);
    let targets = targets.lock().unwrap();
    assert_eq!(
        *targets,
        [
            "/bucket/?encoding-type=url&list-type=2&max-keys=1000&prefix=ABI-L1b-RadC%2F".to_string(),
            concat!(
                "/bucket/?continuation-token=1P4ARABa9zSpxs%2FA2IOX7dGmh7PBXTSj6BTSLQVWhZoU79Oz21JwakI9",
                "Xi6SrSa07Wi0cduK0vcbTDwqCvAQo4TOc51Xd%2BX6y0Aru25mnVMvHr9tnwMZ6mZ7hlGHfidVIxnTzMKkNj",
                "eSuFbQAqJZuF32odqP8%2Bi1HOj3mNFztRSc%3D",
                "&encoding-type=url&list-type=2&max-keys=998&prefix=ABI-L1b-RadC%2F"
            )
            .to_string(),
            "/bucket/?continuation-token=second%20token&encoding-type=url&list-type=2&max-keys=996&prefix=ABI-L1b-RadC%2F".to_string(),
        ]
    );
}

#[tokio::test]
async fn listing_stops_at_max_keys_without_reading_further_pages() {
    let (endpoint, targets) =
        serve_pages(vec![s3_page(&["a", "b", "c"], Some("more"))]).await;
    let keys = list_with(Provider::S3, endpoint, "", 3).await.unwrap();
    assert_eq!(keys, ["a", "b", "c"]);
    assert_eq!(targets.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn more_than_one_service_page_can_be_requested() {
    let first: Vec<String> = (0..1000).map(|i| format!("k{i:04}")).collect();
    let first: Vec<&str> = first.iter().map(String::as_str).collect();
    let (endpoint, targets) = serve_pages(vec![
        s3_page(&first, Some("t")),
        s3_page(&["k1000", "k1001"], Some("t2")),
    ])
    .await;
    let keys = list_with(Provider::S3, endpoint, "", 1001).await.unwrap();
    assert_eq!(keys.len(), 1001);
    assert_eq!(keys[1000], "k1000");
    let targets = targets.lock().unwrap();
    assert_eq!(targets.len(), 2);
    assert!(targets[1].contains("&max-keys=1&"), "{}", targets[1]);
}

/// A directory-marker object named exactly like the prefix is not a listed entry and must not
/// take the place of one.
#[tokio::test]
async fn store_listing_does_not_count_the_directory_marker() {
    let (endpoint, targets) =
        serve_pages(vec![s3_page(&["dir/", "dir/a", "dir/b"], Some("more"))]).await;
    let mut store = cogzilla_io::CogStore::new(1 << 20);
    store.s3_cfg = Some(S3Config {
        endpoint_url: Some(endpoint),
        no_sign_request: true,
        force_path_style: true,
        max_retries: 0,
        ..S3Config::default()
    });
    let keys = store.list_uri_prefix("s3://bucket/dir/", 2).await.unwrap();
    assert_eq!(keys, ["a", "b"]);
    let targets = targets.lock().unwrap();
    assert_eq!(targets.len(), 1);
    assert!(targets[0].contains("&max-keys=3&"), "{}", targets[0]);
}

/// A store that keeps answering "truncated" with distinct cursors must end in an error at the
/// page cap, not a short list.
#[tokio::test]
async fn listing_that_never_completes_is_an_error() {
    let pages: Vec<String> = (0..260).map(|i| s3_page(&[], Some(&format!("p{i}")))).collect();
    let (endpoint, targets) = serve_pages(pages).await;
    let result = list_with(Provider::S3, endpoint, "", 1000).await;
    assert!(
        matches!(&result, Err(IoError::Transport(message)) if message.contains("256 pages")),
        "{result:?}"
    );
    assert_eq!(targets.lock().unwrap().len(), 256);
}

/// A store that repeats a continuation cursor (even on non-empty pages) must fail immediately on
/// the second page instead of spinning or silently deduplicating into a truncated `Ok`.
#[tokio::test]
async fn listing_with_repeated_cursor_fails_immediately() {
    let (endpoint, targets) = serve_pages(vec![s3_page(&["a.tif", "b.tif"], Some("stuck"))]).await;
    let result = list_with(Provider::S3, endpoint, "", 10).await;
    assert!(
        matches!(&result, Err(IoError::Transport(message)) if message.contains("repeated continuation cursor")),
        "{result:?}"
    );
    assert_eq!(targets.lock().unwrap().len(), 2);
}

/// The first page is a response captured from the GCS XML API (`ListObjects` version 1).
#[tokio::test]
async fn gcs_listing_follows_next_marker() {
    let last = "<ListBucketResult><IsTruncated>false</IsTruncated>\
        <Contents><Key>LC08/z last.TIF</Key></Contents></ListBucketResult>";
    // A version 1 page that is truncated but has no NextMarker continues after its last key.
    let no_marker = "<ListBucketResult><IsTruncated>true</IsTruncated>\
        <Contents><Key>LC08/y+1 &amp;.TIF</Key></Contents></ListBucketResult>";
    let (endpoint, targets) = serve_pages(vec![
        fixture!("gcs").to_string(),
        no_marker.to_string(),
        last.to_string(),
    ])
    .await;
    let keys = list_with(Provider::Gcs, endpoint, "LC08/", 1000)
        .await
        .unwrap();
    assert_eq!(keys.len(), 5);
    assert_eq!(keys[3..], ["LC08/y+1 &.TIF", "LC08/z last.TIF"]);
    let targets = targets.lock().unwrap();
    assert_eq!(
        *targets,
        [
            "/bucket?max-keys=1000&prefix=LC08%2F",
            "/bucket?marker=LC08%2F01%2F001%2F002%2FLC08_L1GT_001002_20160817_20170322_01_T2%2FLC08_L1GT_001002_20160817_20170322_01_T2_B10.TIF&max-keys=997&prefix=LC08%2F",
            "/bucket?marker=LC08%2Fy%2B1%20%26.TIF&max-keys=996&prefix=LC08%2F",
        ]
    );
}

/// The first page is a response captured from Azure Blob Storage with `maxresults=2`.
#[tokio::test]
async fn azure_listing_follows_next_marker() {
    let last = "<EnumerationResults><Blobs><Blob><Name>z.parquet</Name></Blob></Blobs>\
        <NextMarker /></EnumerationResults>";
    let (endpoint, targets) =
        serve_pages(vec![fixture!("azure").to_string(), last.to_string()]).await;
    let keys = list_with(Provider::Azure, endpoint, "", 1000).await.unwrap();
    assert_eq!(keys.len(), 3);
    assert_eq!(keys[2], "z.parquet");
    let targets = targets.lock().unwrap();
    assert_eq!(
        *targets,
        [
            "/bucket?comp=list&maxresults=1000&prefix=&restype=container",
            "/bucket?comp=list&marker=2%2192%21MDAwMDIzIV9tYW5pZmVzdC9tYW5pZmVzdC5qc29uITAwMDAyOCE5OTk5LTEyLTMxVDIzOjU5OjU5Ljk5OTk5OTlaIQ--&maxresults=998&prefix=&restype=container",
        ]
    );
}

/// S3 (without `encoding-type=url`) and MinIO name a character XML 1.0 cannot carry with a
/// numeric character reference. The entry is recovered rather than failing the page.
#[tokio::test]
async fn illegal_character_references_in_names_are_recovered() {
    use Provider::{Azure, Gcs, S3};
    // Captured from MinIO: `<Key>control&#x1;.tif</Key>`.
    assert_keys("MinIO", S3, fixture!("minio-control"), &["control\u{1}.tif"]).await;
    assert_keys("MinIO page on the GCS path", Gcs, fixture!("minio-control"), &["control\u{1}.tif"]).await;
    // Captured from AWS S3 without encoding-type: `<Prefix>a+b c%d*~eé&#x1;/f</Prefix>`.
    assert_keys("AWS prefix", S3, fixture!("s3-aws-prefix-control"), &[]).await;
    assert_keys(
        "Other references",
        S3,
        "<ListBucketResult><Contents><Key>a&#0;b&#x1F;c&#xFFFE;d&#127;e&#x96ea;.tif</Key></Contents>\
         <Contents><Key>ok.tif</Key></Contents></ListBucketResult>",
        &["a\0b\u{1f}c\u{fffe}d\u{7f}e雪.tif", "ok.tif"],
    )
    .await;
    assert_keys(
        "Azure",
        Azure,
        "<EnumerationResults><Blobs><Blob><Name>a&#x1;b</Name></Blob></Blobs></EnumerationResults>",
        &["a\u{1}b"],
    )
    .await;
}

/// Wire forms under `encoding-type=url`. The AWS rows are what S3 returned on 2026-12-01 for a
/// prefix made of these characters (fixture `s3-aws-prefix-encoded`) and for a real key with a
/// space (fixture `s3-aws-space`); the MinIO rows are from the captured MinIO fixtures.
#[tokio::test]
async fn url_encoded_keys_round_trip() {
    for (store, wire, key) in [
        ("AWS", "a%2Bb", "a+b"),
        ("AWS", "b+c", "b c"),
        ("AWS", "c%25d", "c%d"),
        ("AWS", "d*%7Ee", "d*~e"),
        ("AWS", "e%C3%A9", "eé"),
        ("AWS", "%01/f", "\u{1}/f"),
        ("AWS", "a%2Bb+c%25d*%7Ee%C3%A9%01/f", "a+b c%d*~eé\u{1}/f"),
        ("AWS", "literal%2520.tif", "literal%20.tif"),
        ("AWS", "plus%252B.tif", "plus%2B.tif"),
        ("MinIO", "a%26b.tif", "a&b.tif"),
        ("MinIO", "caf%C3%A9%2B.tif", "café+.tif"),
        ("MinIO", "control%01.tif", "control\u{1}.tif"),
        ("percent-encoded space", "x%20y", "x y"),
    ] {
        let echoed = format!(
            "<ListBucketResult><EncodingType>url</EncodingType><Contents><Key>{wire}</Key></Contents></ListBucketResult>"
        );
        let endpoint = serve(200, Bytes::from(echoed)).await;
        let keys = list_at_endpoint(Provider::S3, endpoint).await.unwrap();
        assert_eq!(keys, [key], "{store} {wire} with EncodingType");

        // A store that ignores the parameter returns the key itself; nothing is decoded.
        let literal = format!(
            "<ListBucketResult><Prefix></Prefix><Contents><Key>{wire}</Key></Contents></ListBucketResult>"
        );
        let endpoint = serve(200, Bytes::from(literal)).await;
        let keys = list_at_endpoint(Provider::S3, endpoint).await.unwrap();
        assert_eq!(keys, [wire], "{store} {wire} without EncodingType");
    }
    assert_keys(
        "AWS key with a space",
        Provider::S3,
        fixture!("s3-aws-space"),
        &["cpg0000-jump-pilot/source_4/images/2020_11_04_CPJUMP1/images/BR00116991__2020-11-05T19_51_35-Measurement1/FFC_Profile/FFC_Profile_Measurement 1.xml"],
    )
    .await;
    assert_keys("AWS encoded prefix", Provider::S3, fixture!("s3-aws-prefix-encoded"), &[]).await;
}

/// A store that URL-encodes the page as asked but leaves out `EncodingType` is recognised when
/// the prefix it echoes is the encoded form of the prefix that was sent.
#[tokio::test]
async fn url_encoding_without_encoding_type_is_detected_from_the_prefix() {
    let encoded = "<ListBucketResult><Prefix>tasks/ad+hoc/</Prefix>\
        <Contents><Key>tasks/ad+hoc/a%2Bb.tif</Key></Contents>\
        <Contents><Key>tasks/ad+hoc/scene+1.tif</Key></Contents></ListBucketResult>";
    let endpoint = serve(200, Bytes::from_static(encoded.as_bytes())).await;
    let keys = list_with(Provider::S3, endpoint, "tasks/ad hoc/", 1000)
        .await
        .unwrap();
    assert_eq!(keys, ["tasks/ad hoc/a+b.tif", "tasks/ad hoc/scene 1.tif"]);

    // The same keys from a store that echoes the prefix as sent are literal.
    let literal = "<ListBucketResult><Prefix>tasks/ad hoc/</Prefix>\
        <Contents><Key>tasks/ad hoc/a%2Bb.tif</Key></Contents>\
        <Contents><Key>tasks/ad hoc/scene+1.tif</Key></Contents></ListBucketResult>";
    let endpoint = serve(200, Bytes::from_static(literal.as_bytes())).await;
    let keys = list_with(Provider::S3, endpoint, "tasks/ad hoc/", 1000)
        .await
        .unwrap();
    assert_eq!(keys, ["tasks/ad hoc/a%2Bb.tif", "tasks/ad hoc/scene+1.tif"]);

    // GCS is not asked to encode, so its echoed prefix is never taken as evidence.
    let endpoint = serve(200, Bytes::from_static(encoded.as_bytes())).await;
    let keys = list_with(Provider::Gcs, endpoint, "tasks/ad hoc/", 1000)
        .await
        .unwrap();
    assert_eq!(keys, ["tasks/ad+hoc/a%2Bb.tif", "tasks/ad+hoc/scene+1.tif"]);
}

#[tokio::test]
async fn listing_size_caps_precede_parsing() {
    const CAP: usize = 4 * 1024 * 1024;
    let oversized = Bytes::from(vec![b'x'; CAP + 1]);
    for provider in [Provider::S3, Provider::Gcs, Provider::Azure] {
        let result = list(provider, 200, oversized.clone()).await;
        assert!(matches!(
            result,
            Err(IoError::ResponseTooLarge { limit: CAP, .. })
        ));
    }
}

#[tokio::test]
async fn sts_credential_responses() {
    let token_path =
        std::env::temp_dir().join(format!("cgz-xml-fixture-token-{}", std::process::id()));
    std::fs::write(&token_path, "synthetic-token").unwrap();
    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let fetch = |endpoint: String| {
        let client = &client;
        let token_path = &token_path;
        async move {
            fetch_web_identity_credentials_from(
                client,
                &endpoint,
                token_path.to_str().unwrap(),
                "arn:aws:iam::123456789012:role/fixture",
                "fixture-session",
            )
            .await
        }
    };

    let credentials = fetch(serve(200, Bytes::from_static(fixture!("sts").as_bytes())).await)
        .await
        .unwrap();
    let status_error =
        fetch(serve(400, Bytes::from_static(fixture!("sts-error").as_bytes())).await).await;
    let parse_error =
        fetch(serve(200, Bytes::from_static(fixture!("sts-error").as_bytes())).await).await;
    let oversized = fetch(serve(200, Bytes::from(vec![b'x'; 4 * 1024 * 1024 + 1])).await).await;
    std::fs::remove_file(token_path).unwrap();

    println!(
        "STS: {:?} {:?} {:?}, future expiration = {}",
        credentials.access_key,
        credentials.secret_key,
        credentials.session_token,
        credentials
            .expires_at
            .is_some_and(|expiry| expiry > Instant::now() + Duration::from_secs(86400))
    );
    println!("STS error document at HTTP 400: {status_error:?}");
    println!("STS error document at HTTP 200: {parse_error:?}");
    println!("STS oversize: {oversized:?}");
    assert_eq!(credentials.access_key, "SYNTHETIC-ACCESS-KEY");
    assert_eq!(credentials.secret_key, "synthetic&secret/");
    assert_eq!(credentials.session_token.as_deref(), Some("token+&tail="));
    assert!(
        credentials
            .expires_at
            .is_some_and(|expiry| expiry > Instant::now() + Duration::from_secs(86400))
    );
    assert_eq!(status_error.unwrap_err().stage, "status");
    assert_eq!(parse_error.unwrap_err().stage, "parse");
    assert_eq!(oversized.unwrap_err().stage, "body");
}
