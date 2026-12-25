use super::*;
use crate::test_http::{MockHttpServer, MockResponse};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

fn sign_azure_shared_key(
    account: &str,
    container: &str,
    blob: &str,
    range_hdr: &str,
    x_ms_date: &str,
    access_key_b64: &str,
) -> Option<String> {
    sign_azure_shared_key_with_conditionals(&AzureSharedKeySignRequest {
        account,
        path_prefix: "",
        container,
        blob,
        range_hdr,
        if_modified_since: "",
        if_match: "",
        if_none_match: "",
        x_ms_date,
        access_key_b64,
    })
}

#[test]
fn parses_gcs_and_azure_uris() {
    assert_eq!(
        parse_gcs_uri("gs://my-bkt/a/b.tif"),
        Some(("my-bkt", "a/b.tif"))
    );
    assert_eq!(
        parse_gcs_uri("/vsigs/my-bkt/a/b.tif"),
        Some(("my-bkt", "a/b.tif"))
    );
    assert_eq!(parse_gcs_uri("s3://my-bkt/a.tif"), None);

    let az1 = parse_azure_uri("az://cont/dir/cog.tif", Some("myacct")).unwrap();
    assert_eq!(az1.account, "myacct");
    assert_eq!(az1.container, "cont");
    assert_eq!(az1.blob, "dir/cog.tif");

    let az2 = parse_azure_uri(
        "abfss://sentinel2@pcdata.dfs.core.windows.net/tiles/TCI.tif",
        None,
    )
    .unwrap();
    assert_eq!(az2.account, "pcdata");
    assert_eq!(az2.container, "sentinel2");
    assert_eq!(az2.blob, "tiles/TCI.tif");

    // Verify base64 round-trip and SharedKey signing
    let key = STANDARD.encode(b"0123456789abcdef0123456789abcdef");
    let auth = sign_azure_shared_key(
        "myacct",
        "cont",
        "cog.tif",
        "bytes=0-15",
        "Thu, 01 Jan 1970 00:00:00 GMT",
        &key,
    )
    .unwrap();
    assert!(auth.starts_with("SharedKey myacct:"));
    // Non-canonical / malformed base64 keys must be rejected cleanly
    assert!(
        sign_azure_shared_key(
            "myacct",
            "cont",
            "cog.tif",
            "bytes=0-15",
            "Thu, 01 Jan 1970 00:00:00 GMT",
            "not*valid*base64!",
        )
        .is_none()
    );
    assert!(
        sign_azure_shared_key(
            "myacct",
            "cont",
            "cog.tif",
            "bytes=0-15",
            "Thu, 01 Jan 1970 00:00:00 GMT",
            "AAAAA",
        )
        .is_none()
    );
}

#[tokio::test]
async fn gcs_and_azure_range_fetches_retry_503_and_send_auth_headers() {
    let gcs_attempts = Arc::new(AtomicUsize::new(0));
    let gcs_att_srv = gcs_attempts.clone();
    let srv = MockHttpServer::spawn(move |req| {
        assert_eq!(req.header("range"), Some("bytes=0-7"));
        if req.path == "/gcs-bkt/scene.tif" {
            assert_eq!(req.header("authorization"), Some("Bearer gcs-secret-token"));
            assert_eq!(req.header("x-goog-user-project"), Some("my-gcp-proj"));
            if gcs_att_srv.fetch_add(1, Ordering::SeqCst) == 0 {
                return MockResponse::status(503, b"slow").header("Retry-After", "0");
            }
            return MockResponse::status(206, b"GCS_DATA");
        }
        if req.path == "/az-cont/scene.tif" {
            assert_eq!(req.query, "sv=2020-10-02&sig=test");
            assert_eq!(req.header("x-ms-version"), Some(AZURE_API_VERSION));
            return MockResponse::status(206, b"AZR_DATA");
        }
        MockResponse::status(404, "")
    })
    .await;
    let addr = srv.addr();

    let client = reqwest::Client::new();
    let metrics = IoMetrics::default();
    let limiter = AimdLimiter::new(16, 4);

    let gcs_cfg = GcsConfig {
        endpoint: format!("http://{addr}"),
        no_sign: false,
        bearer_token: Some("gcs-secret-token".into()),
        hmac_access_key: None,
        hmac_secret_key: None,
        user_project: Some("my-gcp-proj".into()),
        max_retries: 2,
    };
    let gcs_bytes = fetch_gcs(
        &GcsRequestContext {
            client: &client,
            cfg: &gcs_cfg,
            token_cache: &GcsTokenCache::default(),
            metrics: &metrics,
            limiter: &limiter,
        },
        "gcs-bkt",
        "scene.tif",
        Some((0, 8)),
        None,
        None,
        None,
        crate::retry::RangeCoverage::Complete,
    )
    .await
    .unwrap();
    assert_eq!(gcs_bytes.bytes.as_ref(), b"GCS_DATA");
    assert_eq!(gcs_attempts.load(Ordering::SeqCst), 2);
    assert_eq!(limiter.throttle_events(), 1);

    let az_cfg = AzureConfig {
        account: None,
        endpoint_override: Some(format!("http://{addr}")),
        no_sign: false,
        sas_token: Some("sv=2020-10-02&sig=test".into()),
        bearer_token: None,
        access_key: None,
        max_retries: 1,
    };
    let az_target = AzureTarget {
        account: "pcdata".into(),
        container: "az-cont".into(),
        blob: "scene.tif".into(),
    };
    let az_ctx = AzureRequestContext {
        client: &client,
        cfg: &az_cfg,
        token_cache: &AzureTokenCache::default(),
        metrics: &metrics,
        limiter: &limiter,
    };
    let az_bytes = fetch_azure(
        &az_ctx,
        &az_target,
        Some((0, 8)),
        None,
        None,
        None,
        crate::retry::RangeCoverage::Complete,
    )
    .await
    .unwrap();
    assert_eq!(az_bytes.bytes.as_ref(), b"AZR_DATA");
}

#[test]
fn parse_gcs_and_azure_uri_reject_ssrf_and_invalid_names() {
    assert_eq!(
        parse_gcs_uri("gs://gcp-public-data-landsat/a.tif"),
        Some(("gcp-public-data-landsat", "a.tif"))
    );
    for bad in [
        "gs://attacker.example?/k",
        "gs://bucket#frag/k",
        "gs://bad..bucket/k",
        "gs://UPPERCASE/k",
        "gs://ab/k",
    ] {
        assert!(
            parse_gcs_uri(bad).is_none(),
            "expected GCS rejection for {bad}"
        );
    }

    let ok = parse_azure_uri(
        "abfss://sentinel2@pcdata.dfs.core.windows.net/a/b.tif",
        None,
    )
    .unwrap();
    assert_eq!(ok.account, "pcdata");
    assert_eq!(ok.container, "sentinel2");
    assert_eq!(ok.blob, "a/b.tif");

    for bad in [
        "az://attacker.example?/c/b",
        "az://attacker.example#/c/b",
        "az://bad_acct/cont/b",
        "az://validacct/bad?cont/b",
        "abfss://cont@internal:8443?/b",
        "abfss://cont@attacker.example?/b",
        "abfss://bad..cont@pcdata.dfs.core.windows.net/b",
    ] {
        assert!(
            parse_azure_uri(bad, None).is_none(),
            "expected Azure rejection for {bad}"
        );
    }
}

#[test]
fn ss1_parse_azure_connection_string_extracts_all_fields() {
    let cs = parse_azure_connection_string(
        "DefaultEndpointsProtocol=https;AccountName=myacct;AccountKey=abc123==;EndpointSuffix=core.usgovcloudapi.net",
    );
    assert_eq!(cs.account_name.as_deref(), Some("myacct"));
    assert_eq!(cs.account_key.as_deref(), Some("abc123=="));
    assert_eq!(
        cs.resolved_endpoint().as_deref(),
        Some("https://myacct.blob.core.usgovcloudapi.net")
    );

    let cs_sas = parse_azure_connection_string(
        "BlobEndpoint=http://127.0.0.1:10000/devstoreaccount1/;SharedAccessSignature=?sv=2020-10-02&sig=xyz%3D",
    );
    assert_eq!(
        cs_sas.resolved_endpoint().as_deref(),
        Some("http://127.0.0.1:10000/devstoreaccount1")
    );
    assert_eq!(
        cs_sas.sas_token.as_deref(),
        Some("sv=2020-10-02&sig=xyz%3D")
    );

    // SAS-only connection string infers AccountName from BlobEndpoint host.
    let cs_sas_cloud = parse_azure_connection_string(
        "BlobEndpoint=https://myacct.blob.core.windows.net;SharedAccessSignature=sv=2020-10-02&sig=abc",
    );
    assert_eq!(
        cs_sas_cloud.inferred_account_name().as_deref(),
        Some("myacct")
    );

    // Non-epoch date string in expires_on must NOT parse as Unix epoch 2026 or 11.
    assert_eq!(
        extract_json_u64(r#"{"expires_on":"2026-11-27T02:00:00Z"}"#, "expires_on"),
        None
    );
    assert_eq!(
        extract_json_u64(
            r#"{"expires_on":"11/27/2026 02:00:00 +00:00"}"#,
            "expires_on"
        ),
        None
    );
    assert_eq!(
        extract_json_u64(r#"{"expires_on":"4102444800"}"#, "expires_on"),
        Some(4102444800)
    );
}

#[tokio::test]
async fn ss1_azure_imds_and_gcs_hmac_and_sa_jwt_work_end_to_end() {
    use crate::test_http::{MockHttpServer, MockResponse};

    // 1. Azure IMDS managed identity token fetch + quoted expires_on parsing
    let imds_srv = MockHttpServer::spawn(|req| {
        assert!(
            req.raw
                .contains("resource=https%3A%2F%2Fstorage.azure.com%2F"),
            "{}",
            req.raw
        );
        assert!(req.raw.contains("client_id=cid-123"), "{}", req.raw);
        assert_eq!(req.header("metadata"), Some("true"));
        MockResponse::ok(r#"{"access_token":"az-imds-tok","expires_on":"4102444800"}"#)
            .header("Content-Type", "application/json")
    })
    .await;
    let imds_addr = imds_srv.addr();
    let client = reqwest::Client::new();
    let (az_tok, az_ttl) = fetch_azure_imds_token_from(
        &client,
        &format!("http://{imds_addr}/metadata/identity/oauth2/token"),
        None,
        Some("cid-123"),
    )
    .await
    .expect("Azure IMDS token");
    assert_eq!(az_tok, "az-imds-tok");
    assert!(az_ttl > 3600);
    assert_eq!(imds_srv.hits(), 1);

    // 2. GCS HMAC keys (SigV4 signing against storage.googleapis.com / custom endpoint)
    let hmac_srv = MockHttpServer::spawn(|req| {
        assert!(
            req.raw.contains("AWS4-HMAC-SHA256 Credential=GOOG1ETEST/"),
            "{}",
            req.raw
        );
        assert!(req.raw.contains("/auto/s3/aws4_request"), "{}", req.raw);
        MockResponse::partial("HMACDATA", 0, 7, 8)
    })
    .await;
    let hmac_addr = hmac_srv.addr();
    let gcs_hmac_cfg = GcsConfig {
        endpoint: format!("http://{hmac_addr}"),
        no_sign: false,
        bearer_token: None,
        hmac_access_key: Some("GOOG1ETEST".into()),
        hmac_secret_key: Some("supersecretkey".into()),
        user_project: None,
        max_retries: 0,
    };
    let bytes = fetch_gcs(
        &GcsRequestContext {
            client: &client,
            cfg: &gcs_hmac_cfg,
            token_cache: &GcsTokenCache::default(),
            metrics: &IoMetrics::default(),
            limiter: &AimdLimiter::new(8, 4),
        },
        "my-gcs-bucket",
        "tile.tif",
        Some((0, 8)),
        None,
        None,
        None,
        crate::retry::RangeCoverage::Complete,
    )
    .await
    .unwrap();
    assert_eq!(bytes.bytes.as_ref(), b"HMACDATA");
    assert_eq!(hmac_srv.hits(), 1);

    // 3. GCS service-account JSON key -> RS256 JWT -> OAuth2 token exchange
    if let Ok(out) = std::process::Command::new("openssl")
        .args([
            "genpkey",
            "-algorithm",
            "RSA",
            "-pkeyopt",
            "rsa_keygen_bits:2048",
        ])
        .output()
        && out.status.success()
    {
        let pem = String::from_utf8(out.stdout).unwrap();
        let escaped_pem = pem.replace('\n', "\\n");
        let tok_srv = MockHttpServer::spawn(|req| {
            assert!(req.raw.starts_with("POST /token HTTP/1.1"), "{}", req.raw);
            assert!(
                req.raw.contains(
                    "grant_type=urn%3Aietf%3Aparams%3Aoauth%3Agrant-type%3Ajwt-bearer&assertion="
                ),
                "{}",
                req.raw
            );
            MockResponse::ok(r#"{"access_token":"sa-oauth2-tok","expires_in":3599}"#)
                .header("Content-Type", "application/json")
        })
        .await;
        let tok_addr = tok_srv.addr();
        let sa_json = format!(
            r#"{{"client_email":"sa@proj.iam.gserviceaccount.com","private_key_id":"kid1","private_key":"{escaped_pem}","token_uri":"http://{tok_addr}/token"}}"#
        );
        let sa = parse_gcs_service_account_json(&sa_json).expect("parse SA JSON");
        let (tok, ttl) = exchange_gcs_service_account_token(&client, &sa)
            .await
            .expect("SA OAuth2 token");
        assert_eq!(tok, "sa-oauth2-tok");
        assert_eq!(ttl, 3599);
        assert_eq!(tok_srv.hits(), 1);
    }
}

#[tokio::test]
async fn issue_939_cloud_token_errors_and_403_diagnostic_surfacing() {
    use crate::test_http::{MockHttpServer, MockResponse};

    let client = reqwest::Client::new();

    // 1. GCS service account with bad private key -> gcs-sa / jwt_sign (no PEM leaked)
    let bad_pem =
        "-----BEGIN PRIVATE KEY-----\nSECRET_PRIVATE_KEY_MATERIAL_939\n-----END PRIVATE KEY-----";
    let bad_sa = GcsServiceAccount {
        client_email: "sa@proj.iam.gserviceaccount.com".into(),
        private_key_pem: bad_pem.into(),
        private_key_id: None,
        token_uri: "http://127.0.0.1:1/token".into(),
    };
    let sa_err = exchange_gcs_service_account_token(&client, &bad_sa)
        .await
        .unwrap_err();
    assert_eq!(sa_err.provider, "gcs-sa");
    assert_eq!(sa_err.stage, "jwt_sign");
    assert!(
        !sa_err
            .to_string()
            .contains("SECRET_PRIVATE_KEY_MATERIAL_939")
    );

    // 2. Azure IMDS non-2xx and malformed JSON (never leaks secret header or body)
    let secret_hdr = "SUPER_SECRET_AZURE_IDENTITY_HDR_939";
    let secret_body = "SUPER_SECRET_AZURE_BODY_939";
    let srv = MockHttpServer::spawn_seq([
        // Req 1: 401 from IMDS
        MockResponse::status(401, secret_body),
        // Req 2: 200 with missing access_token
        MockResponse::ok(format!(r#"{{"error":"{secret_body}"}}"#)),
        // Req 3: Anonymous GCS 403
        MockResponse::status(403, ""),
        // Req 4: Anonymous Azure 401
        MockResponse::status(401, ""),
    ])
    .await;
    let addr = srv.addr();

    let az_status_err = fetch_azure_imds_token_from(
        &client,
        &format!("http://{addr}/token"),
        Some(("X-IDENTITY-HEADER", secret_hdr)),
        None,
    )
    .await
    .unwrap_err();
    assert_eq!(az_status_err.provider, "azure-imds");
    assert_eq!(az_status_err.stage, "status");
    assert!(az_status_err.detail.contains("401"), "{az_status_err}");
    assert!(!az_status_err.to_string().contains(secret_hdr));
    assert!(!az_status_err.to_string().contains(secret_body));

    let az_parse_err =
        fetch_azure_imds_token_from(&client, &format!("http://{addr}/token"), None, None)
            .await
            .unwrap_err();
    assert_eq!(az_parse_err.provider, "azure-imds");
    assert_eq!(az_parse_err.stage, "parse");
    assert!(!az_parse_err.to_string().contains(secret_body));

    // 3. Subsequent anonymous GCS 403 surfaces cached CredentialError
    let gcs_cache = GcsTokenCache::default();
    gcs_cache.0.set_unavailable(
        Instant::now() + Duration::from_secs(60),
        Some(sa_err.clone()),
    );
    let gcs_cfg = GcsConfig {
        endpoint: format!("http://{addr}"),
        no_sign: false,
        bearer_token: None,
        hmac_access_key: None,
        hmac_secret_key: None,
        user_project: None,
        max_retries: 0,
    };
    let gcs_err = fetch_gcs(
        &GcsRequestContext {
            client: &client,
            cfg: &gcs_cfg,
            token_cache: &gcs_cache,
            metrics: &IoMetrics::default(),
            limiter: &AimdLimiter::new(4, 2),
        },
        "priv-gcs",
        "scene.tif",
        Some((0, 8)),
        None,
        None,
        None,
        crate::retry::RangeCoverage::Complete,
    )
    .await
    .unwrap_err();
    match &gcs_err {
        IoError::HttpStatus { status, url } => {
            assert_eq!(*status, 403);
            assert!(url.contains("gcs-sa/jwt_sign"), "{url}");
        }
        other => panic!("expected HttpStatus 403, got {other:?}"),
    }

    // 4. Subsequent anonymous Azure 401 surfaces cached CredentialError
    let az_cache = AzureTokenCache::default();
    az_cache.0.set_unavailable(
        Instant::now() + Duration::from_secs(60),
        Some(az_status_err.clone()),
    );
    let az_cfg = AzureConfig {
        account: None,
        endpoint_override: Some(format!("http://{addr}")),
        no_sign: false,
        sas_token: None,
        bearer_token: None,
        access_key: None,
        max_retries: 0,
    };
    let az_target = AzureTarget {
        account: "myacct".into(),
        container: "priv-cont".into(),
        blob: "scene.tif".into(),
    };
    let metrics = IoMetrics::default();
    let limiter = AimdLimiter::new(4, 2);
    let az_err = fetch_azure(
        &AzureRequestContext {
            client: &client,
            cfg: &az_cfg,
            token_cache: &az_cache,
            metrics: &metrics,
            limiter: &limiter,
        },
        &az_target,
        Some((0, 8)),
        None,
        None,
        None,
        crate::retry::RangeCoverage::Complete,
    )
    .await
    .unwrap_err();
    match &az_err {
        IoError::HttpStatus { status, url } => {
            assert_eq!(*status, 401);
            assert!(url.contains("azure-imds/status"), "{url}");
        }
        other => panic!("expected HttpStatus 401, got {other:?}"),
    }

    assert_eq!(srv.hits(), 4);
}

#[tokio::test]
async fn cloud_auth_diagnostic_preserves_attempt_error_across_concurrent_cache_update_1631() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::sync::oneshot;

    async fn spawn_gated_status_server(
        status_line: &'static str,
    ) -> (
        std::net::SocketAddr,
        oneshot::Receiver<()>,
        oneshot::Sender<()>,
        tokio::task::JoinHandle<()>,
    ) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (in_flight_tx, in_flight_rx) = oneshot::channel::<()>();
        let (release_tx, release_rx) = oneshot::channel::<()>();
        let srv = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 2048];
            let _ = sock.read(&mut buf).await;
            let _ = in_flight_tx.send(());
            let _ = release_rx.await;
            let resp = format!("HTTP/1.1 {status_line}\r\nContent-Length: 0\r\n\r\n");
            let _ = sock.write_all(resp.as_bytes()).await;
        });
        (addr, in_flight_rx, release_tx, srv)
    }

    let client = reqwest::Client::new();

    // 1. GCS: mutate token_cache.last_error() while the 403 HTTP request is in flight.
    let (gcs_addr, gcs_in_flight, gcs_release, gcs_srv) =
        spawn_gated_status_server("403 Forbidden").await;
    let gcs_cache = std::sync::Arc::new(GcsTokenCache::default());
    let gcs_initial_err = CredentialError::new("gcs-sa", "jwt_sign", "attempt-1-key-error");
    let gcs_later_err = CredentialError::new("gcs-metadata", "status", "attempt-2-imds-error");
    gcs_cache.0.set_unavailable(
        Instant::now() + Duration::from_secs(60),
        Some(gcs_initial_err.clone()),
    );
    let gcs_cfg = GcsConfig {
        endpoint: format!("http://{gcs_addr}"),
        no_sign: false,
        bearer_token: None,
        hmac_access_key: None,
        hmac_secret_key: None,
        user_project: None,
        max_retries: 0,
    };
    let gcs_cache_bg = std::sync::Arc::clone(&gcs_cache);
    let gcs_later_bg = gcs_later_err.clone();
    let gcs_mutator = tokio::spawn(async move {
        gcs_in_flight.await.unwrap();
        gcs_cache_bg
            .0
            .set_unavailable(Instant::now() + Duration::from_secs(60), Some(gcs_later_bg));
        let _ = gcs_release.send(());
    });
    let gcs_err = tokio::time::timeout(Duration::from_secs(10), async {
        let err = fetch_gcs(
            &GcsRequestContext {
                client: &client,
                cfg: &gcs_cfg,
                token_cache: &gcs_cache,
                metrics: &IoMetrics::default(),
                limiter: &AimdLimiter::new(4, 2),
            },
            "priv-gcs",
            "scene.tif",
            Some((0, 8)),
            None,
            None,
            None,
            crate::retry::RangeCoverage::Complete,
        )
        .await
        .unwrap_err();
        gcs_mutator.await.unwrap();
        gcs_srv.await.unwrap();
        err
    })
    .await
    .expect("GCS concurrent auth-diagnostic race test timed out");
    assert_eq!(gcs_cache.last_error(), Some(gcs_later_err));
    match &gcs_err {
        IoError::HttpStatus { status, url } => {
            assert_eq!(*status, 403);
            assert!(
                url.contains("attempt-1-key-error"),
                "expected captured attempt-1 error, got: {url}"
            );
            assert!(
                !url.contains("attempt-2-imds-error"),
                "must not report overwritten attempt-2 error, got: {url}"
            );
        }
        other => panic!("expected HttpStatus 403, got {other:?}"),
    }

    // 2. Azure: mutate token_cache.last_error() while the 401 HTTP request is in flight.
    let (az_addr, az_in_flight, az_release, az_srv) =
        spawn_gated_status_server("401 Unauthorized").await;
    let az_cache = std::sync::Arc::new(AzureTokenCache::default());
    let az_initial_err = CredentialError::new("azure-msi", "status", "attempt-1-msi-error");
    let az_later_err = CredentialError::new("azure-imds", "request", "attempt-2-imds-error");
    az_cache.0.set_unavailable(
        Instant::now() + Duration::from_secs(60),
        Some(az_initial_err.clone()),
    );
    let az_cfg = AzureConfig {
        account: None,
        endpoint_override: Some(format!("http://{az_addr}")),
        no_sign: false,
        sas_token: None,
        bearer_token: None,
        access_key: None,
        max_retries: 0,
    };
    let az_target = AzureTarget {
        account: "myacct".into(),
        container: "priv-cont".into(),
        blob: "scene.tif".into(),
    };
    let az_cache_bg = std::sync::Arc::clone(&az_cache);
    let az_later_bg = az_later_err.clone();
    let az_mutator = tokio::spawn(async move {
        az_in_flight.await.unwrap();
        az_cache_bg
            .0
            .set_unavailable(Instant::now() + Duration::from_secs(60), Some(az_later_bg));
        let _ = az_release.send(());
    });
    let az_err = tokio::time::timeout(Duration::from_secs(10), async {
        let err = fetch_azure(
            &AzureRequestContext {
                client: &client,
                cfg: &az_cfg,
                token_cache: &az_cache,
                metrics: &IoMetrics::default(),
                limiter: &AimdLimiter::new(4, 2),
            },
            &az_target,
            Some((0, 8)),
            None,
            None,
            None,
            crate::retry::RangeCoverage::Complete,
        )
        .await
        .unwrap_err();
        az_mutator.await.unwrap();
        az_srv.await.unwrap();
        err
    })
    .await
    .expect("Azure concurrent auth-diagnostic race test timed out");
    assert_eq!(az_cache.last_error(), Some(az_later_err));
    match &az_err {
        IoError::HttpStatus { status, url } => {
            assert_eq!(*status, 401);
            assert!(
                url.contains("attempt-1-msi-error"),
                "expected captured attempt-1 error, got: {url}"
            );
            assert!(
                !url.contains("attempt-2-imds-error"),
                "must not report overwritten attempt-2 error, got: {url}"
            );
        }
        other => panic!("expected HttpStatus 401, got {other:?}"),
    }
}

/// A throwaway key pair generated with `openssl genpkey` for these tests only. It guards
/// nothing; see `tests/fixtures/credentials/README.md`.
const TEST_ONLY_PRIVATE_KEY_PEM: &str =
    include_str!("../../tests/fixtures/credentials/test-only-rsa-private-key.pem");
const TEST_ONLY_PUBLIC_KEY_PEM: &str =
    include_str!("../../tests/fixtures/credentials/test-only-rsa-public-key.pem");

fn service_account_json(client_email: &str, private_key_id: &str, token_uri: &str) -> String {
    // The file form: the PEM's newlines are written as `\n` escapes.
    let escape = |s: &str| {
        s.replace('\\', "\\\\")
            .replace('"', "\\\"")
            .replace('\n', "\\n")
            .replace('\u{1}', "\\u0001")
    };
    format!(
        "{{\n  \"type\": \"service_account\",\n  \"private_key_id\": \"{}\",\n  \"private_key\": \"{}\",\n  \"client_email\": \"{}\",\n  \"token_uri\": \"{}\"\n}}\n",
        escape(private_key_id),
        escape(TEST_ONLY_PRIVATE_KEY_PEM),
        escape(client_email),
        escape(token_uri),
    )
}

#[test]
fn service_account_private_key_newline_escapes_become_newlines() {
    let json = service_account_json("svc@example.com", "kid1", "https://example.com/token");
    assert!(
        json.contains("-----BEGIN PRIVATE KEY-----\\nMII"),
        "fixture is escaped"
    );
    assert!(!json.contains("-----BEGIN PRIVATE KEY-----\nMII"));
    let sa = parse_gcs_service_account_json(&json).unwrap();
    assert_eq!(sa.private_key_pem, TEST_ONLY_PRIVATE_KEY_PEM);
    assert_eq!(sa.private_key_pem.lines().count(), 28);
    assert!(sign_gcs_jwt_rs256(&sa, 1_700_000_000).is_some());
}

/// The JWT header and claims must be valid JSON whatever the key file's strings contain,
/// and the signature must verify with the public half of the key.
#[test]
fn gcs_jwt_escapes_its_fields_and_verifies() {
    let client_email = "svc \"quoted\" \\ back\u{1}slash é@example.com";
    let private_key_id = "kid\"with\\quote\nnewline 雪";
    let token_uri = "https://example.com/token?a=\"b\"";
    let json = service_account_json(client_email, private_key_id, token_uri);
    let sa = parse_gcs_service_account_json(&json).unwrap();
    assert_eq!(sa.client_email, client_email);
    assert_eq!(sa.private_key_id.as_deref(), Some(private_key_id));
    assert_eq!(sa.token_uri, token_uri);

    let now = 1_700_000_000;
    let jwt = sign_gcs_jwt_rs256(&sa, now).unwrap();
    let parts: Vec<&str> = jwt.split('.').collect();
    assert_eq!(parts.len(), 3);
    let decode_json = |part: &str| -> serde_json::Value {
        serde_json::from_slice(&URL_SAFE_NO_PAD.decode(part).unwrap()).unwrap()
    };
    assert_eq!(
        decode_json(parts[0]),
        serde_json::json!({"alg": "RS256", "typ": "JWT", "kid": private_key_id})
    );
    assert_eq!(
        decode_json(parts[1]),
        serde_json::json!({
            "iss": client_email,
            "scope": "https://www.googleapis.com/auth/devstorage.read_only",
            "aud": token_uri,
            "iat": now,
            "exp": now + 3600,
        })
    );

    let public_key_der = decode_pem_pkcs8_der(TEST_ONLY_PUBLIC_KEY_PEM).unwrap();
    let public_key = ring::signature::UnparsedPublicKey::new(
        &ring::signature::RSA_PKCS1_2048_8192_SHA256,
        public_key_der,
    );
    let signing_input = format!("{}.{}", parts[0], parts[1]);
    let signature = URL_SAFE_NO_PAD.decode(parts[2]).unwrap();
    assert_eq!(signature.len(), 256);
    public_key
        .verify(signing_input.as_bytes(), &signature)
        .expect("signature verifies with the public key");
    // The same signature over different claims must not verify.
    assert!(
        public_key
            .verify(format!("{}.{}", parts[0], parts[0]).as_bytes(), &signature)
            .is_err()
    );
}

/// A key file that is not strict JSON is refused, and the error names the file and the
/// position of the problem without quoting the file.
#[test]
fn unusable_service_account_file_is_reported_by_path_and_position() {
    let dir = std::env::temp_dir().join(format!("cogzilla-io-sa-file-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let secret = "SECRET_KEY_MATERIAL_1048";
    let report = |name: &str, contents: &str| -> CredentialError {
        let path = dir.join(name);
        std::fs::write(&path, contents).unwrap();
        let path = path.to_str().unwrap().to_string();
        let err = read_gcs_service_account_file(&path).unwrap_err();
        println!("{name}: {err}");
        assert_eq!(err.provider, "gcs-sa");
        assert!(err.detail.contains(&path), "{err}");
        assert!(!err.to_string().contains(secret), "{err}");
        assert!(!err.to_string().contains("svc@example.com"), "{err}");
        err
    };
    let body = format!("  \"client_email\": \"svc@example.com\",\n  \"private_key\": \"{secret}\"");

    let err = report("trailing-comma.json", &format!("{{\n{body},\n}}\n"));
    assert_eq!(err.stage, "parse");
    assert!(
        err.detail
            .ends_with("is not valid JSON: trailing comma at line 4 column 1"),
        "{err}"
    );

    let err = report("comment.json", &format!("{{\n  // my key\n{body}\n}}\n"));
    assert!(
        err.detail
            .ends_with("is not valid JSON: key must be a string at line 2 column 3"),
        "{err}"
    );

    let err = report(
        "single-quotes.json",
        &format!("{{\n{}\n}}\n", body.replace('"', "'")),
    );
    assert!(
        err.detail
            .ends_with("is not valid JSON: key must be a string at line 2 column 3"),
        "{err}"
    );

    let err = report("cut-short.json", &format!("{{\n{body}\n"));
    assert!(
        err.detail
            .ends_with("is not valid JSON: EOF while parsing an object at line 4 column 0"),
        "{err}"
    );

    let err = report(
        "page.html",
        &format!("<html><body>\"private_key\":\"{secret}\"</body></html>"),
    );
    assert!(
        err.detail
            .ends_with("is not valid JSON: expected value at line 1 column 1"),
        "{err}"
    );

    let err = report(
        "lone-surrogate.json",
        &format!("{{\n  \"note\": \"\\ud83d\",\n{body}\n}}\n"),
    );
    assert!(
        err.detail
            .ends_with("is not valid JSON: unexpected end of hex escape at line 2 column 18"),
        "{err}"
    );

    let err = report("empty.json", "");
    assert!(
        err.detail
            .ends_with("is not valid JSON: EOF while parsing a value at line 1 column 0"),
        "{err}"
    );

    let err = report("array.json", "[]");
    assert!(
        err.detail.ends_with("is valid JSON, but not a JSON object"),
        "{err}"
    );

    let err = report("no-key.json", "{\"client_email\": \"svc@example.com\"}");
    assert_eq!(err.stage, "parse");
    assert!(
        err.detail
            .ends_with("is valid JSON, but `private_key` is missing, empty or not a string"),
        "{err}"
    );

    let err = report(
        "no-email.json",
        &format!("{{\"client_email\": 7, \"private_key\": \"{secret}\"}}"),
    );
    assert!(
        err.detail
            .ends_with("is valid JSON, but `client_email` is missing, empty or not a string"),
        "{err}"
    );

    let missing = dir.join("absent.json");
    let err = read_gcs_service_account_file(missing.to_str().unwrap()).unwrap_err();
    assert_eq!(err.stage, "key_file");
    assert!(err.detail.contains(missing.to_str().unwrap()), "{err}");

    // A strict file is accepted, with or without a byte-order mark.
    let good = dir.join("good.json");
    for prefix in ["", "\u{feff}"] {
        std::fs::write(&good, format!("{prefix}{{\n{body}\n}}\n")).unwrap();
        let sa = read_gcs_service_account_file(good.to_str().unwrap()).unwrap();
        assert_eq!(sa.client_email, "svc@example.com");
        assert_eq!(sa.token_uri, "https://oauth2.googleapis.com/token");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

mod json_fields {
    use super::{extract_json_str, extract_json_u64};

    fn check_str(key: &str, input: &str, expected: Option<&str>) {
        let actual = extract_json_str(input, key);
        assert_eq!(actual.as_deref(), expected);
    }

    fn check_u64(key: &str, input: &str, expected: Option<u64>) {
        let actual = extract_json_u64(input, key);
        assert_eq!(actual, expected);
    }

    #[test]
    fn key_inside_earlier_string() {
        check_str(
            "access_token",
            r#"{"note":"the \"access_token\" is below","access_token":"T1"}"#,
            Some("T1"),
        );
    }

    #[test]
    fn nested_key_only() {
        check_str(
            "access_token",
            r#"{"error":{"access_token":"NESTED"}}"#,
            None,
        );
    }

    #[test]
    fn nested_before_top_level() {
        check_str(
            "access_token",
            r#"{"meta":{"access_token":"NESTED"},"access_token":"TOP"}"#,
            Some("TOP"),
        );
    }

    #[test]
    fn escaped_quote_and_backslash() {
        check_str(
            "private_key",
            r#"{"private_key":"a\"b\\c"}"#,
            Some("a\"b\\c"),
        );
    }

    #[test]
    fn client_email() {
        check_str(
            "client_email",
            r#"{"client_email":"svc@example.com"}"#,
            Some("svc@example.com"),
        );
    }

    #[test]
    fn emoji() {
        check_str("k", r#"{"k":"😀"}"#, Some("😀"));
    }

    #[test]
    fn unicode_escapes() {
        check_str(
            "k",
            r#"{"k":"caf\u00e9 \u0041\u005C\u0022"}"#,
            Some("café A\\\""),
        );
        // An escaped key name is the same key.
        check_str("k", r#"{"\u006b":"v"}"#, Some("v"));
    }

    #[test]
    fn surrogate_pair_escape() {
        check_str("k", r#"{"k":"\ud83d\ude00"}"#, Some("😀"));
        check_str("k", r#"{"k":"\uD83D\uDE00!"}"#, Some("😀!"));
    }

    /// serde_json refuses an unpaired surrogate (a `String` cannot hold one), so the whole
    /// document is invalid and no field is read from it.
    #[test]
    fn lone_surrogate_escapes_are_rejected() {
        for input in [
            r#"{"k":"\ud83d"}"#,
            r#"{"k":"\ud83dx"}"#,
            r#"{"k":"\ude00"}"#,
            r#"{"k":"\ud83d\u0041"}"#,
            r#"{"k":"\ud83d\ud83d"}"#,
            r#"{"other":"\ud83d","k":"v"}"#,
            r#"{"k":"\u12"}"#,
            r#"{"k":"\uzzzz"}"#,
        ] {
            check_str("k", input, None);
        }
    }

    #[test]
    fn every_simple_escape() {
        check_str(
            "private_key",
            r#"{"private_key":"q\" b\\ s\/ \b\f\n\r\t end"}"#,
            Some("q\" b\\ s/ \u{8}\u{c}\n\r\t end"),
        );
        // An unknown escape and a raw newline inside a string are not JSON.
        check_str("k", r#"{"k":"\x41"}"#, None);
        check_str("k", "{\"k\":\"a\nb\"}", None);
    }

    #[test]
    fn pem_newline_escapes() {
        check_str(
            "private_key",
            r#"{"private_key":"-----BEGIN PRIVATE KEY-----\nAAAA\n-----END PRIVATE KEY-----\n"}"#,
            Some("-----BEGIN PRIVATE KEY-----\nAAAA\n-----END PRIVATE KEY-----\n"),
        );
    }

    #[test]
    fn string_value_is_number() {
        check_str("access_token", r#"{"access_token":123}"#, None);
    }

    #[test]
    fn string_value_is_null() {
        check_str("access_token", r#"{"access_token":null}"#, None);
    }

    #[test]
    fn html_error_page() {
        check_str(
            "access_token",
            r#"<html><body>"access_token":"X"</body></html>"#,
            None,
        );
    }

    #[test]
    fn bom_is_ignored() {
        check_str(
            "access_token",
            "\u{feff}{\"access_token\":\"T\"}",
            Some("T"),
        );
    }

    #[test]
    fn bom_before_number() {
        assert_eq!(
            extract_json_u64("\u{feff}{\"expires_in\":7}", "expires_in"),
            Some(7)
        );
    }

    #[test]
    fn trailing_comma() {
        check_str("access_token", r#"{"access_token":"T",}"#, None);
    }

    #[test]
    fn duplicate_key() {
        check_str(
            "access_token",
            r#"{"access_token":"A","access_token":"B"}"#,
            Some("B"),
        );
    }

    #[test]
    fn whitespace_around_colon() {
        check_str(
            "access_token",
            "{\"access_token\" \t\n :\n\t \"T\"}",
            Some("T"),
        );
    }

    #[test]
    fn empty_string() {
        check_str("access_token", r#"{"access_token":""}"#, Some(""));
    }

    #[test]
    fn unsigned_integer() {
        check_u64("expires_in", r#"{"expires_in":3599}"#, Some(3599));
    }

    #[test]
    fn quoted_integer() {
        check_u64("expires_in", r#"{"expires_in":"3599"}"#, Some(3599));
    }

    #[test]
    fn float() {
        check_u64("expires_in", r#"{"expires_in":3599.0}"#, None);
    }

    #[test]
    fn negative_integer() {
        check_u64("expires_in", r#"{"expires_in":-1}"#, None);
    }

    #[test]
    fn iso8601_date() {
        check_u64(
            "expires_on",
            r#"{"expires_on":"2026-11-27T02:00:00Z"}"#,
            None,
        );
    }

    #[test]
    fn overflow_u64() {
        check_u64("expires_in", r#"{"expires_in":18446744073709551616}"#, None);
    }

    #[test]
    fn nested_integer_before_top_level() {
        check_u64(
            "expires_in",
            r#"{"nested":{"expires_in":5},"expires_in":7}"#,
            Some(7),
        );
    }

    #[test]
    fn leading_space_in_numeric_string() {
        check_u64("expires_in", r#"{"expires_in":" 3599"}"#, None);
    }
}

#[test]
fn azure_endpoint_override_rejects_other_account() {
    let cfg = AzureConfig {
        endpoint_override: Some("http://127.0.0.1:10000/devstoreaccount1".into()),
        account: Some("devstoreaccount1".into()),
        ..Default::default()
    };
    let mk = |account: &str| AzureTarget {
        account: account.into(),
        container: "c".into(),
        blob: "b.tif".into(),
    };
    let (clean, _) = build_azure_blob_urls(&cfg, &mk("devstoreaccount1")).unwrap();
    assert_eq!(clean, "http://127.0.0.1:10000/devstoreaccount1/c/b.tif");
    assert!(build_azure_blob_urls(&cfg, &mk("otheracct")).is_err());
    assert!(azure_base_url(&cfg, &mk("otheracct")).is_err());
    // No override: per-account default host regardless of configured account.
    let cfg = AzureConfig {
        account: Some("devstoreaccount1".into()),
        ..Default::default()
    };
    assert_eq!(
        azure_base_url(&cfg, &mk("otheracct")).unwrap(),
        "https://otheracct.blob.core.windows.net"
    );
}

#[test]
fn azure_shared_key_includes_endpoint_path_prefix() {
    let key = STANDARD.encode(b"secret-key");
    let sign = |prefix: &str| {
        sign_azure_shared_key_with_conditionals(&AzureSharedKeySignRequest {
            account: "devstoreaccount1",
            path_prefix: prefix,
            container: "c",
            blob: "b.tif",
            range_hdr: "bytes=0-9",
            if_modified_since: "",
            if_match: "",
            if_none_match: "",
            x_ms_date: "Mon, 01 Jan 2024 00:00:00 GMT",
            access_key_b64: &key,
        })
        .unwrap()
    };
    let expected = {
        let sts = format!(
            "GET\n\n\n\n\n\n\n\n\n\n\nbytes=0-9\nx-ms-date:Mon, 01 Jan 2024 00:00:00 GMT\nx-ms-version:{AZURE_API_VERSION}\n/devstoreaccount1/devstoreaccount1/c/b.tif"
        );
        let mut mac = HmacSha256::new_from_slice(b"secret-key").unwrap();
        mac.update(sts.as_bytes());
        format!(
            "SharedKey devstoreaccount1:{}",
            STANDARD.encode(mac.finalize().into_bytes())
        )
    };
    assert_eq!(sign("/devstoreaccount1"), expected);
    assert_ne!(sign(""), expected);
    let cfg = AzureConfig {
        endpoint_override: Some("http://127.0.0.1:10000/devstoreaccount1/".into()),
        ..Default::default()
    };
    assert_eq!(azure_endpoint_path_prefix(&cfg), "/devstoreaccount1");
    assert_eq!(azure_endpoint_path_prefix(&AzureConfig::default()), "");
}

#[derive(Clone)]
struct FakeClock {
    now: std::sync::Arc<parking_lot::Mutex<Instant>>,
}

impl FakeClock {
    fn new(start: Instant) -> Self {
        Self {
            now: std::sync::Arc::new(parking_lot::Mutex::new(start)),
        }
    }

    fn advance(&self, delta: Duration) {
        *self.now.lock() += delta;
    }
}

impl CacheClock for FakeClock {
    fn now(&self) -> Instant {
        *self.now.lock()
    }
}

/// #2953: deterministic fake-clock test proving early refresh failures preserve a still-valid
/// credential until hard expiry, respect early-refresh backoff, and force refresh at hard expiry.
#[tokio::test]
async fn singleflight_expiring_cache_fake_clock_state_machine_2953() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let t0 = Instant::now();
    let clock = FakeClock::new(t0);
    let cache: SingleflightExpiringCache<(String, Instant), FakeClock> =
        SingleflightExpiringCache::with_clock(clock.clone());

    let is_fresh =
        |(_, exp): &(String, Instant), now: Instant| now + Duration::from_secs(60) < *exp;
    let hard_exp = |(_, exp): &(String, Instant)| Some(*exp);
    let calls = AtomicUsize::new(0);

    // 1. Initial fetch caches tok-v1 expiring at t0 + 120s (fresh until t0 + 60s).
    let (tok, _) = cache
        .get_or_refresh("test", is_fresh, hard_exp, || async {
            calls.fetch_add(1, Ordering::SeqCst);
            Ok(Some(("tok-v1".to_string(), t0 + Duration::from_secs(120))))
        })
        .await
        .unwrap();
    assert_eq!(tok, "tok-v1");
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    // 2. At t0 + 30s (fresh): warm hit without fetching.
    clock.advance(Duration::from_secs(30));
    let (tok, _) = cache
        .get_or_refresh("test", is_fresh, hard_exp, || async {
            calls.fetch_add(1, Ordering::SeqCst);
            Ok(Some((
                "should-not-run".to_string(),
                t0 + Duration::from_secs(300),
            )))
        })
        .await
        .unwrap();
    assert_eq!(tok, "tok-v1");
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    // 3. At t0 + 70s (within 60s early-refresh window, before hard expiry at 120s):
    //    refresh fails with Err -> must preserve still-valid tok-v1!
    clock.advance(Duration::from_secs(40));
    let (tok, _) = cache
        .get_or_refresh("test", is_fresh, hard_exp, || async {
            calls.fetch_add(1, Ordering::SeqCst);
            Err(CredentialError::new("test", "imds", "timeout-blip"))
        })
        .await
        .unwrap();
    assert_eq!(tok, "tok-v1");
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    assert!(cache.last_error().is_none());

    // 4. At t0 + 73s (inside 5s early-refresh backoff): serves tok-v1 without refetching.
    clock.advance(Duration::from_secs(3));
    let (tok, _) = cache
        .get_or_refresh("test", is_fresh, hard_exp, || async {
            calls.fetch_add(1, Ordering::SeqCst);
            Ok(Some((
                "should-not-run".to_string(),
                t0 + Duration::from_secs(300),
            )))
        })
        .await
        .unwrap();
    assert_eq!(tok, "tok-v1");
    assert_eq!(calls.load(Ordering::SeqCst), 2);

    // 5. At t0 + 76s (past 5s backoff, still before hard expiry): retries and gets Ok(None)
    //    -> still preserves tok-v1!
    clock.advance(Duration::from_secs(3));
    let (tok, _) = cache
        .get_or_refresh("test", is_fresh, hard_exp, || async {
            calls.fetch_add(1, Ordering::SeqCst);
            Ok(None)
        })
        .await
        .unwrap();
    assert_eq!(tok, "tok-v1");
    assert_eq!(calls.load(Ordering::SeqCst), 3);

    // 6. At t0 + 118s (2s before hard expiry): early refresh fails again, setting
    //    EarlyRefreshBackoff until t0 + 123s, while still serving tok-v1.
    clock.advance(Duration::from_secs(42));
    let (tok, _) = cache
        .get_or_refresh("test", is_fresh, hard_exp, || async {
            calls.fetch_add(1, Ordering::SeqCst);
            Err(CredentialError::new("test", "imds", "late-blip"))
        })
        .await
        .unwrap();
    assert_eq!(tok, "tok-v1");
    assert_eq!(calls.load(Ordering::SeqCst), 4);

    // 7. At t0 + 120s (AT hard expiry, even though EarlyRefreshBackoff runs until t0 + 123s):
    //    hard expiry MUST force a refresh rather than returning expired tok-v1 or cached error!
    clock.advance(Duration::from_secs(2));
    let (tok, _) = cache
        .get_or_refresh("test", is_fresh, hard_exp, || async {
            calls.fetch_add(1, Ordering::SeqCst);
            Ok(Some(("tok-v2".to_string(), t0 + Duration::from_secs(240))))
        })
        .await
        .unwrap();
    assert_eq!(tok, "tok-v2");
    assert_eq!(calls.load(Ordering::SeqCst), 5);
    assert!(cache.last_error().is_none());

    // 8. At t0 + 240s (hard expiry of tok-v2) with failing refresh:
    //    must NOT serve expired tok-v2; enters UnavailableBackoff and surfaces error.
    clock.advance(Duration::from_secs(120));
    let err = cache
        .get_or_refresh("test", is_fresh, hard_exp, || async {
            calls.fetch_add(1, Ordering::SeqCst);
            Err(CredentialError::new("test", "imds", "hard-down"))
        })
        .await
        .unwrap_err()
        .expect("expected CredentialError");
    assert_eq!(err.detail, "hard-down");
    assert_eq!(calls.load(Ordering::SeqCst), 6);
    assert_eq!(
        cache.last_error().as_ref().map(|e| e.detail.as_str()),
        Some("hard-down")
    );

    // 9. At t0 + 242s (inside UnavailableBackoff): returns cached error without hammering.
    clock.advance(Duration::from_secs(2));
    let err2 = cache
        .get_or_refresh("test", is_fresh, hard_exp, || async {
            calls.fetch_add(1, Ordering::SeqCst);
            Ok(Some((
                "should-not-run".to_string(),
                t0 + Duration::from_secs(400),
            )))
        })
        .await
        .unwrap_err()
        .expect("expected cached CredentialError");
    assert_eq!(err2.detail, "hard-down");
    assert_eq!(calls.load(Ordering::SeqCst), 6);

    // 10. At t0 + 246s (past UnavailableBackoff): recovers cleanly with tok-v3!
    clock.advance(Duration::from_secs(4));
    let (tok, _) = cache
        .get_or_refresh("test", is_fresh, hard_exp, || async {
            calls.fetch_add(1, Ordering::SeqCst);
            Ok(Some(("tok-v3".to_string(), t0 + Duration::from_secs(360))))
        })
        .await
        .unwrap();
    assert_eq!(tok, "tok-v3");
    assert_eq!(calls.load(Ordering::SeqCst), 7);
    assert!(cache.last_error().is_none());

    // 11. At t0 + 310s (early refresh window for tok-v3): a refresh returning an already-expired
    //     token must NOT overwrite still-usable tok-v3.
    clock.advance(Duration::from_secs(64));
    let (tok, _) = cache
        .get_or_refresh("test", is_fresh, hard_exp, || async {
            calls.fetch_add(1, Ordering::SeqCst);
            Ok(Some((
                "already-expired".to_string(),
                t0 + Duration::from_secs(300),
            )))
        })
        .await
        .unwrap();
    assert_eq!(tok, "tok-v3");
    assert_eq!(calls.load(Ordering::SeqCst), 8);
}

#[tokio::test(start_paused = true)]
async fn resolve_with_deadline_cancels_refresh_owner_and_next_caller_succeeds() {
    let clock = FakeClock::new(Instant::now());
    let cache = SingleflightExpiringCache::<(String, Instant), _>::with_clock(clock.clone());
    let t0 = clock.now();
    let is_fresh = |v: &(String, Instant), now: Instant| now < v.1;
    let hard_exp = |v: &(String, Instant)| Some(v.1);

    // Caller 1 stalls inside credential refresh past overall_deadline.
    let deadline1 = tokio::time::Instant::now() + Duration::from_secs(2);
    let err = resolve_with_deadline(
        deadline1,
        Duration::from_secs(2),
        "https://storage.googleapis.com/b/k",
        cache.get_or_refresh("test", is_fresh, hard_exp, || async {
            tokio::time::sleep(Duration::from_secs(30)).await;
            Ok(Some(("never".to_string(), t0 + Duration::from_secs(60))))
        }),
    )
    .await
    .expect_err("stalled credential refresh must time out at overall_deadline");
    assert!(
        matches!(err.root(), IoError::UpstreamTimeout(_)),
        "expected UpstreamTimeout, got {err:?}"
    );

    // Caller 2 arrives immediately after caller 1's timeout cancellation: refresh owner must have
    // reset to Idle so caller 2 refreshes and succeeds cleanly.
    let deadline2 = tokio::time::Instant::now() + Duration::from_secs(2);
    let (tok, _) = resolve_with_deadline(
        deadline2,
        Duration::from_secs(2),
        "https://storage.googleapis.com/b/k",
        cache.get_or_refresh("test", is_fresh, hard_exp, || async {
            Ok(Some((
                "tok-recovered".to_string(),
                t0 + Duration::from_secs(60),
            )))
        }),
    )
    .await
    .expect("resolve_with_deadline must succeed for caller 2")
    .expect("cache refresh must return recovered token");
    assert_eq!(tok, "tok-recovered");
}

type FakeToken = (String, Instant);
type FakeRefresh = Result<Option<FakeToken>, CredentialError>;

/// Token cache on a fake clock for #3482, holding `tok-v1` (fresh for 60s, expired after 120s).
struct RefreshFixture {
    clock: FakeClock,
    cache: SingleflightExpiringCache<FakeToken, FakeClock>,
    fetches: AtomicUsize,
}

impl RefreshFixture {
    async fn new() -> Self {
        let clock = FakeClock::new(Instant::now());
        let fixture = Self {
            cache: SingleflightExpiringCache::with_clock(clock.clone()),
            clock,
            fetches: AtomicUsize::new(0),
        };
        let v1 = fixture.token("tok-v1", 120);
        assert_eq!(fixture.get(async { v1 }).await.unwrap(), "tok-v1");
        fixture
    }

    fn token(&self, name: &str, ttl_secs: u64) -> FakeRefresh {
        let expiry = self.clock.now() + Duration::from_secs(ttl_secs);
        Ok(Some((name.to_string(), expiry)))
    }

    /// Resolve the token, counting a fetch and awaiting `response` only if this caller refreshes.
    async fn get(
        &self,
        response: impl std::future::Future<Output = FakeRefresh>,
    ) -> Result<String, Option<CredentialError>> {
        self.cache
            .get_or_refresh(
                "test",
                |(_, exp), now| now + Duration::from_secs(60) < *exp,
                |(_, exp)| Some(*exp),
                || {
                    self.fetches.fetch_add(1, Ordering::SeqCst);
                    response
                },
            )
            .await
            .map(|(tok, _)| tok)
    }

    fn fetches(&self) -> usize {
        self.fetches.load(Ordering::SeqCst)
    }
}

async fn unexpected_fetch() -> FakeRefresh {
    panic!("only one caller may refresh");
}

/// #3482: callers get the still-usable token while another caller refreshes it early.
#[tokio::test]
async fn usable_token_is_served_while_another_caller_refreshes_3482() {
    use futures_util::FutureExt;

    let fx = RefreshFixture::new().await;
    fx.clock.advance(Duration::from_secs(70));

    let (respond, response) = tokio::sync::oneshot::channel();
    let mut refresher = Box::pin(fx.get(async { response.await.unwrap() }));
    assert!(refresher.as_mut().now_or_never().is_none());
    assert_eq!(fx.fetches(), 2);

    for _ in 0..3 {
        let served = fx
            .get(unexpected_fetch())
            .now_or_never()
            .expect("caller must not wait for the refresh while tok-v1 is usable");
        assert_eq!(served.unwrap(), "tok-v1");
    }

    respond.send(fx.token("tok-v2", 120)).unwrap();
    assert_eq!(refresher.await.unwrap(), "tok-v2");
    assert_eq!(fx.get(unexpected_fetch()).await.unwrap(), "tok-v2");
    assert_eq!(fx.fetches(), 2);
}

/// #3482: a caller that arrives after another took `refresh_lock`, but before that caller marked
/// the refresh `InFlight`, also gets the usable token.
#[tokio::test]
async fn usable_token_is_served_before_refresh_is_marked_in_flight_3482() {
    use futures_util::FutureExt;

    let fx = RefreshFixture::new().await;
    fx.clock.advance(Duration::from_secs(70));

    let _claimed = fx.cache.refresh_lock.try_lock().unwrap();
    assert_eq!(fx.cache.state.lock().refresh_state, RefreshState::Idle);
    let served = fx
        .get(unexpected_fetch())
        .now_or_never()
        .expect("caller must not wait for refresh_lock while tok-v1 is usable");
    assert_eq!(served.unwrap(), "tok-v1");
}

/// #3482: once the token expires, callers wait for the in-flight refresh and share its result.
#[tokio::test]
async fn expired_token_waits_for_in_flight_refresh_3482() {
    use futures_util::FutureExt;

    let fx = RefreshFixture::new().await;
    fx.clock.advance(Duration::from_secs(70));

    let (respond, response) = tokio::sync::oneshot::channel();
    let mut refresher = Box::pin(fx.get(async { response.await.unwrap() }));
    assert!(refresher.as_mut().now_or_never().is_none());

    // tok-v1 reaches its hard expiry while the refresh is still running.
    fx.clock.advance(Duration::from_secs(50));
    let mut waiter = Box::pin(fx.get(unexpected_fetch()));
    assert!(waiter.as_mut().now_or_never().is_none());

    respond.send(fx.token("tok-v2", 120)).unwrap();
    assert_eq!(refresher.await.unwrap(), "tok-v2");
    assert_eq!(waiter.await.unwrap(), "tok-v2");
    assert_eq!(fx.fetches(), 2);
}

/// #3482: dropping the refresher mid-fetch lets the next caller refresh, both for a new caller
/// with a usable token and for one already waiting with an expired token.
#[tokio::test]
async fn dropped_refresher_hands_over_to_next_caller_3482() {
    use futures_util::FutureExt;

    let fx = RefreshFixture::new().await;
    fx.clock.advance(Duration::from_secs(70));

    let mut dropped = Box::pin(fx.get(std::future::pending()));
    assert!(dropped.as_mut().now_or_never().is_none());
    assert_eq!(fx.cache.state.lock().refresh_state, RefreshState::InFlight);
    drop(dropped);
    assert_eq!(fx.cache.state.lock().refresh_state, RefreshState::Idle);
    let v2 = fx.token("tok-v2", 120);
    assert_eq!(fx.get(async { v2 }).await.unwrap(), "tok-v2");
    assert_eq!(fx.fetches(), 3);

    fx.clock.advance(Duration::from_secs(120));
    let mut dropped = Box::pin(fx.get(std::future::pending()));
    assert!(dropped.as_mut().now_or_never().is_none());
    let v3 = fx.token("tok-v3", 120);
    let mut waiter = Box::pin(fx.get(async { v3 }));
    assert!(waiter.as_mut().now_or_never().is_none());
    drop(dropped);
    assert_eq!(waiter.await.unwrap(), "tok-v3");
    assert_eq!(fx.fetches(), 5);
}

/// #3482: a failed early refresh still backs off, and a failure after hard expiry still reaches
/// waiting callers instead of the expired token.
#[tokio::test]
async fn failed_in_flight_refresh_keeps_backoff_and_error_3482() {
    use futures_util::FutureExt;

    let fx = RefreshFixture::new().await;
    let failure = || Err(CredentialError::new("test", "fetch", "unavailable"));

    fx.clock.advance(Duration::from_secs(70));
    assert_eq!(fx.get(async { failure() }).await.unwrap(), "tok-v1");
    assert_eq!(fx.get(unexpected_fetch()).await.unwrap(), "tok-v1");
    assert_eq!(fx.fetches(), 2);

    // The backoff has passed; tok-v1 expires during the next refresh, which also fails.
    fx.clock.advance(Duration::from_secs(10));
    let (respond, response) = tokio::sync::oneshot::channel();
    let mut refresher = Box::pin(fx.get(async { response.await.unwrap() }));
    assert!(refresher.as_mut().now_or_never().is_none());
    fx.clock.advance(Duration::from_secs(40));
    let mut waiter = Box::pin(fx.get(unexpected_fetch()));
    assert!(waiter.as_mut().now_or_never().is_none());

    respond.send(failure()).unwrap();
    assert!(refresher.await.unwrap_err().is_some());
    assert!(waiter.await.unwrap_err().is_some());
    assert_eq!(fx.fetches(), 3);
}
