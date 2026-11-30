#![cfg(all(feature = "native-io", not(target_arch = "wasm32")))]

use std::convert::Infallible;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use bytes::Bytes;
use cogzilla_io::cloud::{AzureConfig, AzureTarget, GcsConfig, list_azure_prefix, list_gcs_prefix};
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
            list_s3_prefix(&client, "bucket", "", &config, None, 1000, None, None).await
        }
        Provider::Gcs => {
            let config = GcsConfig {
                endpoint,
                no_sign: true,
                max_retries: 0,
                ..GcsConfig::default()
            };
            list_gcs_prefix(
                &client,
                "bucket",
                "",
                &config,
                &GcsTokenCache::default(),
                1000,
                &metrics,
                &limiter,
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
                blob: String::new(),
            };
            list_azure_prefix(&client, &target, &config, 1000, &metrics, &limiter).await
        }
    }
}

async fn assert_keys(name: &str, provider: Provider, xml: &'static str, expected: &[&str]) {
    let keys = list(provider, 200, Bytes::from_static(xml.as_bytes()))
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
            "MinIO illegal XML character reference",
            fixture!("minio-control"),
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
