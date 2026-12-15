use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};

#[test]
fn parse_s3_uri_rejects_ssrf_and_invalid_buckets() {
    assert_eq!(
        parse_s3_uri("s3://sentinel-cogs/path/to/tile.tif"),
        Some(("sentinel-cogs", "path/to/tile.tif"))
    );
    assert_eq!(
        parse_s3_uri("/vsis3/my.dotted.bucket/a.tif"),
        Some(("my.dotted.bucket", "a.tif"))
    );
    for bad in [
        "s3://attacker.example?/k",
        "s3://attacker.example#/k",
        "s3://attacker.example:8443/k",
        "s3://user@attacker.example/k",
        "s3://bad..bucket/k",
        "s3://-leading-dash/k",
        "s3://ab/k",
        "s3://valid-bucket/",
    ] {
        assert!(parse_s3_uri(bad).is_none(), "expected rejection for {bad}");
    }
}

#[test]
fn build_s3_endpoint_uses_path_style_for_dotted_aws_buckets() {
    let cfg = S3Config::default();
    let (url, host, canonical) =
        build_s3_endpoint("my.dotted.bucket", "a/b.tif", "us-west-2", &cfg);
    assert_eq!(host, "s3.us-west-2.amazonaws.com");
    assert_eq!(canonical, "/my.dotted.bucket/a/b.tif");
    assert_eq!(
        url,
        "https://s3.us-west-2.amazonaws.com/my.dotted.bucket/a/b.tif"
    );

    // Underscored/uppercase buckets also use path-style and custom endpoints normalize host/port
    let (_, host_u, _) = build_s3_endpoint("Legacy_Bucket", "a.tif", "us-east-1", &cfg);
    assert_eq!(host_u, "s3.us-east-1.amazonaws.com");
    let ep_cfg = S3Config {
        endpoint_url: Some("https://MinIO.Local:443".into()),
        force_path_style: true,
        ..Default::default()
    };
    let (ep_url, ep_host, _) = build_s3_endpoint("bkt", "a.tif", "us-east-1", &ep_cfg);
    assert_eq!(ep_host, "minio.local");
    assert_eq!(ep_url, "https://minio.local/bkt/a.tif");

    // Region header validation blocks SSRF payloads
    assert!(is_valid_aws_region("us-west-2"));
    assert!(is_valid_aws_region("eu-central-1"));
    for bad in [
        "attacker.example?",
        "us-east-1/x#",
        "US-EAST-1",
        "a--b",
        "ab",
        "",
    ] {
        assert!(
            !is_valid_aws_region(bad),
            "expected region rejection for {bad}"
        );
    }
}

#[test]
fn pp1_sts_endpoint_and_xml_parsing() {
    assert_eq!(
        sts_endpoint_url(None, Some("regional"), Some("us-west-2")),
        "https://sts.us-west-2.amazonaws.com"
    );
    assert_eq!(
        sts_endpoint_url(None, None, Some("eu-central-1")),
        "https://sts.eu-central-1.amazonaws.com"
    );
    assert_eq!(
        sts_endpoint_url(None, Some("legacy"), Some("us-west-2")),
        "https://sts.amazonaws.com"
    );
    assert_eq!(
        sts_endpoint_url(None, None, None),
        "https://sts.amazonaws.com"
    );
    assert_eq!(
        sts_endpoint_url(
            Some("http://127.0.0.1:9000"),
            Some("regional"),
            Some("us-west-2")
        ),
        "http://127.0.0.1:9000"
    );

    let xml = r#"<AssumeRoleWithWebIdentityResponse xmlns="https://sts.amazonaws.com/doc/2011-06-15/">
            <AssumeRoleWithWebIdentityResult>
                <Credentials>
                    <AccessKeyId>ASIATESTKEY123</AccessKeyId>
                    <SecretAccessKey>sec&amp;ret/key+1</SecretAccessKey>
                    <SessionToken>tok==abc</SessionToken>
                    <Expiration>2099-01-01T00:00:00Z</Expiration>
                </Credentials>
            </AssumeRoleWithWebIdentityResult>
        </AssumeRoleWithWebIdentityResponse>"#;
    let creds = parse_sts_xml_credentials(xml).expect("valid STS XML");
    assert_eq!(creds.access_key, "ASIATESTKEY123");
    assert_eq!(creds.secret_key, "sec&ret/key+1");
    assert_eq!(creds.session_token.as_deref(), Some("tok==abc"));
    assert!(!creds.is_expired_soon());

    // EKS Pod Identity: reads AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE when plain var is unset.
    let tok_path = std::env::temp_dir().join(format!("cgz_pod_id_tok_{}", std::process::id()));
    std::fs::write(&tok_path, "pod-identity-bearer-token\n").unwrap();
    assert_eq!(
        read_container_auth_token(None, tok_path.to_str())
            .unwrap()
            .as_deref(),
        Some("pod-identity-bearer-token")
    );
    assert_eq!(
        read_container_auth_token(Some("plain-token"), tok_path.to_str())
            .unwrap()
            .as_deref(),
        Some("plain-token")
    );
    let _ = std::fs::remove_file(&tok_path);
}

#[tokio::test]
async fn pp1_web_identity_exchange_posts_form_and_parses_temp_creds() {
    use crate::test_http::{MockHttpServer, MockResponse};
    let tmp = std::env::temp_dir().join(format!("cgz_irsa_{}", std::process::id()));
    std::fs::write(&tmp, "eyJhbGciOiJSUzI1NiJ9.payload+foo/bar=\n").unwrap();

    let srv = MockHttpServer::spawn(|req| {
        assert!(req.raw.starts_with("POST / HTTP/1.1"));
        assert!(req.raw.contains("Action=AssumeRoleWithWebIdentity"));
        assert!(req.raw.contains("RoleArn=arn%3Aaws%3Aiam%3A%3A123456789012%3Arole%2Fmy-role"));
        assert!(req.raw.contains("WebIdentityToken=eyJhbGciOiJSUzI1NiJ9.payload%2Bfoo%2Fbar%3D"));
        let xml = "<AssumeRoleWithWebIdentityResponse><AssumeRoleWithWebIdentityResult><Credentials><AccessKeyId>ASIAIRSA</AccessKeyId><SecretAccessKey>SECRETIRSA</SecretAccessKey><SessionToken>TOKIRSA</SessionToken><Expiration>2099-01-01T00:00:00Z</Expiration></Credentials></AssumeRoleWithWebIdentityResult></AssumeRoleWithWebIdentityResponse>";
        MockResponse::ok(xml).header("Content-Type", "text/xml")
    })
    .await;

    let client = reqwest::Client::new();
    let creds = fetch_web_identity_credentials_from(
        &client,
        &format!("{}/", srv.url()),
        tmp.to_str().unwrap(),
        "arn:aws:iam::123456789012:role/my-role",
        "test-sess",
    )
    .await
    .expect("IRSA creds");
    assert_eq!(creds.access_key, "ASIAIRSA");
    assert_eq!(creds.secret_key, "SECRETIRSA");
    assert_eq!(creds.session_token.as_deref(), Some("TOKIRSA"));
    assert_eq!(srv.hits(), 1);
    let _ = std::fs::remove_file(&tmp);
}

#[tokio::test]
async fn issue_939_credential_error_preserves_provider_stage_and_redacts_secrets() {
    use crate::test_http::{MockHttpServer, MockResponse};

    let client = reqwest::Client::new();

    // 1. Missing web-identity token file -> aws-sts / token_file
    let missing =
        std::env::temp_dir().join(format!("cgz_missing_irsa_token_{}", std::process::id()));
    let _ = std::fs::remove_file(&missing);
    let err = fetch_web_identity_credentials_from(
        &client,
        "http://127.0.0.1:1/",
        missing.to_str().unwrap(),
        "arn:aws:iam::123456789012:role/test",
        "sess",
    )
    .await
    .unwrap_err();
    assert_eq!(err.provider, "aws-sts");
    assert_eq!(err.stage, "token_file");
    assert!(
        err.detail.contains("NotFound") || err.detail.contains("not found"),
        "{err}"
    );

    // 2. Empty web-identity token file -> aws-sts / token_file
    let empty_tok =
        std::env::temp_dir().join(format!("cgz_empty_irsa_token_{}", std::process::id()));
    std::fs::write(&empty_tok, "   \n").unwrap();
    let err = fetch_web_identity_credentials_from(
        &client,
        "http://127.0.0.1:1/",
        empty_tok.to_str().unwrap(),
        "arn:aws:iam::123456789012:role/test",
        "sess",
    )
    .await
    .unwrap_err();
    assert_eq!(err.provider, "aws-sts");
    assert_eq!(err.stage, "token_file");
    assert!(err.detail.contains("empty"), "{err}");
    let _ = std::fs::remove_file(&empty_tok);

    // 3. STS non-2xx status -> aws-sts / status (never leaks token or echoed secret body)
    let secret_token = "SUPER_SECRET_OIDC_JWT_VALUE_939";
    let secret_body_leak = "SUPER_SECRET_BODY_ECHO_939";
    let tok_path = std::env::temp_dir().join(format!("cgz_irsa_err_tok_{}", std::process::id()));
    std::fs::write(&tok_path, secret_token).unwrap();

    let srv = MockHttpServer::spawn_seq([
        // Request 1: HTTP 403 from STS with secret in body
        MockResponse::status(
            403,
            format!("<Error><Message>{secret_body_leak}</Message></Error>"),
        ),
        // Request 2: HTTP 200 with malformed STS XML containing a secret
        MockResponse::ok(format!("<Broken>{secret_body_leak}</Broken>")),
        // Request 3: ECS metadata endpoint returns 500
        MockResponse::status(500, "fail"),
        // Request 4: ECS metadata endpoint returns 200 with malformed JSON
        MockResponse::ok("{}"),
    ])
    .await;
    let addr = srv.addr();

    let err_status = fetch_web_identity_credentials_from(
        &client,
        &format!("http://{addr}/sts"),
        tok_path.to_str().unwrap(),
        "arn:aws:iam::123456789012:role/test",
        "sess",
    )
    .await
    .unwrap_err();
    assert_eq!(err_status.provider, "aws-sts");
    assert_eq!(err_status.stage, "status");
    assert!(err_status.detail.contains("403"), "{err_status}");
    assert!(!err_status.to_string().contains(secret_token));
    assert!(!err_status.to_string().contains(secret_body_leak));

    let err_xml = fetch_web_identity_credentials_from(
        &client,
        &format!("http://{addr}/sts"),
        tok_path.to_str().unwrap(),
        "arn:aws:iam::123456789012:role/test",
        "sess",
    )
    .await
    .unwrap_err();
    assert_eq!(err_xml.provider, "aws-sts");
    assert_eq!(err_xml.stage, "parse");
    assert!(!err_xml.to_string().contains(secret_token));
    assert!(!err_xml.to_string().contains(secret_body_leak));

    let err_ecs_status = fetch_ecs_credentials(&client, &format!("http://{addr}/ecs"))
        .await
        .unwrap_err();
    assert_eq!(err_ecs_status.provider, "aws-ecs");
    assert_eq!(err_ecs_status.stage, "status");
    assert!(err_ecs_status.detail.contains("500"), "{err_ecs_status}");

    let err_ecs_parse = fetch_ecs_credentials(&client, &format!("http://{addr}/ecs"))
        .await
        .unwrap_err();
    assert_eq!(err_ecs_parse.provider, "aws-ecs");
    assert_eq!(err_ecs_parse.stage, "parse");

    assert_eq!(srv.hits(), 4);
    let _ = std::fs::remove_file(&tok_path);

    // 4. Subsequent anonymous S3 403 surfaces cached CredentialError in IoError::HttpStatus
    let s3_srv = MockHttpServer::spawn(|_| MockResponse::status(403, "")).await;
    let s3_addr = s3_srv.addr();

    let cache = Arc::new(DynamicCredsCache::default());
    cache.0.set_unavailable(
        Instant::now() + Duration::from_secs(60),
        Some(err_status.clone()),
    );
    assert_eq!(cache.last_error(), Some(err_status));

    let cfg = S3Config {
        endpoint_url: Some(format!("http://{s3_addr}")),
        force_path_style: true,
        max_retries: 0,
        ..Default::default()
    };
    let io_err = fetch_s3_object_capped(
        &S3RequestContext {
            client: &client,
            cfg: &cfg,
            dynamic_creds: Some(&cache),
            limiter: None,
            metrics: None,
        },
        "priv-bucket",
        "scene.tif",
        None,
        1024,
    )
    .await
    .unwrap_err();
    match &io_err {
        IoError::HttpStatus { status, url } => {
            assert_eq!(*status, 403);
            assert!(url.contains("aws-sts/status"), "{url}");
            assert!(url.contains("403"), "{url}");
        }
        other => panic!("expected HttpStatus 403, got {other:?}"),
    }
    assert_eq!(s3_srv.hits(), 1);
}

#[test]
fn resolve_aws_region_trims_and_falls_back_consistently() {
    assert_eq!(resolve_aws_region_from(&|_| None), None);
    assert_eq!(
        resolve_aws_region_from(&|k| (k == "AWS_REGION").then(|| "  us-west-2 \n".into())),
        Some("us-west-2".to_string())
    );
    assert_eq!(
        resolve_aws_region_from(&|k| match k {
            "AWS_REGION" => Some("   ".into()),
            "AWS_DEFAULT_REGION" => Some(" eu-central-1 ".into()),
            _ => None,
        }),
        Some("eu-central-1".to_string())
    );
}

#[test]
fn bucket_region_cache_enforces_lru_cap() {
    let cache = BucketRegionCache::new(MAX_BUCKET_REGION_CACHE_ENTRIES);
    for i in 0..MAX_BUCKET_REGION_CACHE_ENTRIES {
        cache.insert(format!("bucket-{i}"), format!("us-west-{}", i % 2 + 1));
    }
    assert_eq!(cache.len(), MAX_BUCKET_REGION_CACHE_ENTRIES);

    // Touch `bucket-0` so `bucket-1` becomes the least-recently-used entry.
    assert_eq!(cache.get("bucket-0").as_deref(), Some("us-west-1"));

    // Insert 100 more distinct buckets; cache must stay strictly capped at 1,024 entries.
    for i in MAX_BUCKET_REGION_CACHE_ENTRIES..(MAX_BUCKET_REGION_CACHE_ENTRIES + 100) {
        cache.insert(format!("bucket-{i}"), "eu-central-1".to_string());
    }
    assert_eq!(cache.len(), MAX_BUCKET_REGION_CACHE_ENTRIES);
    assert_eq!(
        cache.get("bucket-0").as_deref(),
        Some("us-west-1"),
        "recently accessed bucket must remain cached"
    );
    assert!(
        cache.get("bucket-1").is_none(),
        "least-recently-used bucket must be evicted"
    );
    assert_eq!(
        cache
            .get(&format!("bucket-{}", MAX_BUCKET_REGION_CACHE_ENTRIES + 99))
            .as_deref(),
        Some("eu-central-1"),
        "newest bucket must be cached"
    );
}

#[tokio::test]
async fn s3_auth_diagnostic_preserves_attempt_error_across_concurrent_cache_update_1631() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::sync::oneshot;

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
        let _ = sock
            .write_all(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n")
            .await;
    });

    let cache = std::sync::Arc::new(DynamicCredsCache::default());
    let initial_err = CredentialError::new("aws-ecs", "status", "attempt-1-ecs-error");
    let later_err = CredentialError::new("aws-imds", "request", "attempt-2-imds-error");
    cache
        .0
        .set_unavailable(Instant::now() + Duration::from_secs(60), Some(initial_err));

    let cache_bg = std::sync::Arc::clone(&cache);
    let later_bg = later_err.clone();
    let mutator = tokio::spawn(async move {
        in_flight_rx.await.unwrap();
        cache_bg
            .0
            .set_unavailable(Instant::now() + Duration::from_secs(60), Some(later_bg));
        let _ = release_tx.send(());
    });

    let client = reqwest::Client::new();
    let cfg = S3Config {
        region: "us-east-1".to_string(),
        access_key: String::new(),
        secret_key: String::new(),
        session_token: None,
        endpoint_url: Some(format!("http://{addr}")),
        requester_pays: false,
        no_sign_request: false,
        force_path_style: true,
        max_retries: 0,
    };
    let err = tokio::time::timeout(Duration::from_secs(10), async {
        let err = fetch_s3_range_with_meta(
            &S3RequestContext {
                client: &client,
                cfg: &cfg,
                dynamic_creds: Some(&cache),
                limiter: None,
                metrics: None,
            },
            "priv-bucket",
            "scene.tif",
            "bytes=0-7",
            8,
            None,
        )
        .await
        .unwrap_err();
        mutator.await.unwrap();
        srv.await.unwrap();
        err
    })
    .await
    .expect("S3 concurrent auth-diagnostic race test timed out");

    assert_eq!(cache.last_error(), Some(later_err));
    match err {
        IoError::HttpStatus { status, url } => {
            assert_eq!(status, 403);
            assert!(
                url.contains("attempt-1-ecs-error"),
                "expected captured attempt-1 error, got: {url}"
            );
            assert!(
                !url.contains("attempt-2-imds-error"),
                "must not report overwritten attempt-2 error, got: {url}"
            );
        }
        other => panic!("expected HttpStatus 403, got {other:?}"),
    }
}

#[tokio::test]
async fn s3_revalidate_206_holds_origin_permit_across_body_drain_and_drop_1666() {
    use crate::IoMetrics;
    use crate::error::RemoteValidator;
    use crate::limiter::AimdLimiter;
    use std::sync::Arc;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let headers_sent = Arc::new(tokio::sync::Notify::new());
    let headers_sent_srv = Arc::clone(&headers_sent);
    let srv = tokio::spawn(async move {
        let _keep_listener = &listener;
        if let Ok((mut sock, _)) = listener.accept().await {
            let mut buf = [0u8; 2048];
            let _ = sock.read(&mut buf).await;
            let hdr = "HTTP/1.1 206 Partial Content\r\nETag: \"v1\"\r\nContent-Range: bytes 0-0/10\r\nContent-Length: 1\r\n\r\n";
            let _ = sock.write_all(hdr.as_bytes()).await;
            let _ = sock.flush().await;
            headers_sent_srv.notify_one();
            // Intentionally withhold the 1-byte body to stall the drain while keeping the
            // listener and socket alive until the test aborts this task.
            std::future::pending::<()>().await;
        }
        let _ = _keep_listener;
    });

    let client = reqwest::Client::new();
    let cfg = S3Config {
        region: "us-east-1".to_string(),
        access_key: String::new(),
        secret_key: String::new(),
        session_token: None,
        endpoint_url: Some(format!("http://{addr}")),
        requester_pays: false,
        no_sign_request: true,
        force_path_style: true,
        max_retries: 0,
    };
    let limiter = Arc::new(AimdLimiter::new(1, 1));
    let metrics = Arc::new(IoMetrics::default());
    let validator = RemoteValidator {
        etag: Some("\"v1\"".into()),
        last_modified: None,
    };
    let ctx = S3RequestContext {
        client: &client,
        cfg: &cfg,
        dynamic_creds: None,
        limiter: Some(&limiter),
        metrics: Some(&metrics),
    };

    let mut reval_fut = Box::pin(revalidate_s3_object(
        &ctx,
        "test-bucket",
        "trickle.tif",
        &validator,
    ));

    tokio::select! {
        _ = &mut reval_fut => panic!("S3 revalidation should remain stalled on 1-byte body"),
        _ = headers_sent.notified() => {}
    }
    tokio::select! {
        _ = &mut reval_fut => panic!("S3 revalidation should remain stalled on 1-byte body"),
        _ = tokio::time::sleep(Duration::from_millis(30)) => {}
    }
    assert_eq!(
        limiter.in_flight(),
        1,
        "origin AimdPermit must stay held while S3 206 body drain is stalled"
    );

    drop(reval_fut);
    assert_eq!(
        limiter.in_flight(),
        0,
        "dropping stalled S3 revalidation must release origin AimdPermit immediately"
    );

    srv.abort();
}

#[tokio::test]
async fn s3_revalidate_206_drain_respects_overall_deadline_and_releases_permit_1666() {
    use crate::IoMetrics;
    use crate::error::RemoteValidator;
    use crate::limiter::AimdLimiter;
    use std::sync::Arc;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = tokio::spawn(async move {
        let _keep_listener = &listener;
        if let Ok((mut sock, _)) = listener.accept().await {
            let mut buf = [0u8; 2048];
            let _ = sock.read(&mut buf).await;
            let hdr = "HTTP/1.1 206 Partial Content\r\nETag: \"v1\"\r\nContent-Range: bytes 0-0/10\r\nContent-Length: 1\r\n\r\n";
            let _ = sock.write_all(hdr.as_bytes()).await;
            let _ = sock.flush().await;
            std::future::pending::<()>().await;
        }
        let _ = _keep_listener;
    });

    let client = reqwest::Client::new();
    let cfg = S3Config {
        region: "us-east-1".to_string(),
        access_key: String::new(),
        secret_key: String::new(),
        session_token: None,
        endpoint_url: Some(format!("http://{addr}")),
        requester_pays: false,
        no_sign_request: true,
        force_path_style: true,
        max_retries: 0,
    };
    let limiter = Arc::new(AimdLimiter::new(1, 1).with_fetch_deadline(Duration::from_millis(120)));
    let metrics = Arc::new(IoMetrics::default());
    let validator = RemoteValidator {
        etag: Some("\"v1\"".into()),
        last_modified: None,
    };
    let ctx = S3RequestContext {
        client: &client,
        cfg: &cfg,
        dynamic_creds: None,
        limiter: Some(&limiter),
        metrics: Some(&metrics),
    };

    let unchanged = tokio::time::timeout(
        Duration::from_secs(5),
        revalidate_s3_object(&ctx, "test-bucket", "deadline.tif", &validator),
    )
    .await
    .expect("S3 206 body drain must be bounded by overall_deadline")
    .expect("matching ETag 206 with timed-out drain should still return Ok(true)");

    assert!(unchanged);
    assert_eq!(
        limiter.in_flight(),
        0,
        "origin AimdPermit must be released after bounded S3 206 drain timeout"
    );

    srv.abort();
}

#[tokio::test]
async fn s3_503_stalled_error_body_drops_connection_and_releases_permit_before_retry_1666() {
    use crate::IoMetrics;
    use crate::limiter::AimdLimiter;
    use std::sync::Arc;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;
    use tokio::sync::oneshot;

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (first_conn_closed_tx, first_conn_closed_rx) = oneshot::channel::<()>();
    let srv = tokio::spawn(async move {
        let _keep_listener = &listener;

        // Attempt 1: send 503 with Retry-After and an unread stalled body; verify the client
        // drops the response (closing the connection) before releasing the permit & retrying.
        let (mut sock1, _) = listener.accept().await.unwrap();
        let mut buf = [0u8; 2048];
        let _ = sock1.read(&mut buf).await;
        let hdr503 =
            "HTTP/1.1 503 Service Unavailable\r\nRetry-After: 0\r\nContent-Length: 1024\r\n\r\n";
        let _ = sock1.write_all(hdr503.as_bytes()).await;
        let _ = sock1.flush().await;
        tokio::spawn(async move {
            let mut eof = [0u8; 16];
            if let Ok(0) | Err(_) = sock1.read(&mut eof).await {
                let _ = first_conn_closed_tx.send(());
            }
        });

        // Attempt 2: fresh connection returns 206 Partial Content.
        let (mut sock2, _) = listener.accept().await.unwrap();
        let _ = sock2.read(&mut buf).await;
        let resp206 = "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 0-3/4\r\nContent-Length: 4\r\n\r\nABCD";
        let _ = sock2.write_all(resp206.as_bytes()).await;
        let _ = sock2.flush().await;

        std::future::pending::<()>().await;
        #[allow(unreachable_code)]
        let _ = _keep_listener;
    });

    let client = reqwest::Client::new();
    let cfg = S3Config {
        region: "us-east-1".to_string(),
        access_key: String::new(),
        secret_key: String::new(),
        session_token: None,
        endpoint_url: Some(format!("http://{addr}")),
        requester_pays: false,
        no_sign_request: true,
        force_path_style: true,
        max_retries: 1,
    };
    let limiter = Arc::new(AimdLimiter::new(1, 1));
    let metrics = Arc::new(IoMetrics::default());
    let ctx = S3RequestContext {
        client: &client,
        cfg: &cfg,
        dynamic_creds: None,
        limiter: Some(&limiter),
        metrics: Some(&metrics),
    };

    let rr = tokio::time::timeout(
        Duration::from_secs(5),
        fetch_s3_range_with_meta(&ctx, "test-bucket", "retry.tif", "bytes=0-3", 4, None),
    )
    .await
    .expect("S3 503 retry test timed out")
    .expect("second attempt should succeed with 206");

    assert_eq!(rr.bytes.as_ref(), b"ABCD");
    assert_eq!(limiter.in_flight(), 0);
    assert_eq!(limiter.throttle_events(), 1);
    tokio::time::timeout(Duration::from_secs(2), first_conn_closed_rx)
        .await
        .expect("unread 503 response connection was not closed before retry")
        .expect("connection-closed notifier dropped unexpectedly");

    srv.abort();
}

#[tokio::test]
async fn s3_get_range_check_headers_redacts_url_in_source_changed_error() {
    use crate::test_http::{MockHttpServer, MockResponse};

    let srv = MockHttpServer::spawn(|_| {
        MockResponse::partial(b"ABCD", 0, 3, 100).header("ETag", "\"etag-new\"")
    })
    .await;
    let addr = srv.addr();

    let client = reqwest::Client::new();
    let cfg = S3Config {
        region: "us-east-1".to_string(),
        access_key: String::new(),
        secret_key: String::new(),
        session_token: None,
        endpoint_url: Some(format!("http://user:supersecret@{addr}")),
        requester_pays: false,
        no_sign_request: true,
        force_path_style: true,
        max_retries: 0,
    };
    let validator = crate::error::RemoteValidator {
        etag: Some("\"etag-old\"".to_string()),
        last_modified: None,
    };
    let err = tokio::time::timeout(Duration::from_secs(10), async {
        let err = fetch_s3_range_with_meta(
            &S3RequestContext {
                client: &client,
                cfg: &cfg,
                dynamic_creds: None,
                limiter: None,
                metrics: None,
            },
            "priv-bucket",
            "scene.tif",
            "bytes=0-3",
            4,
            Some(&validator),
        )
        .await
        .unwrap_err();
        assert_eq!(srv.hits(), 1);
        err
    })
    .await
    .expect("S3 validator redaction test timed out");

    match err {
        IoError::SourceChanged { url } => {
            assert!(
                !url.contains("supersecret") && !url.contains("user:"),
                "expected credentials/query to be redacted in SourceChanged url, got: {url}"
            );
            assert!(
                url.contains("/priv-bucket/scene.tif"),
                "expected bucket/key path preserved in redacted url, got: {url}"
            );
        }
        other => panic!("expected SourceChanged, got {other:?}"),
    }
}

#[tokio::test]
async fn s3_shrunk_validated_object_416_with_changed_etag_returns_source_changed_1901() {
    use crate::test_http::{MockHttpServer, MockResponse};

    let srv = MockHttpServer::spawn(|_| {
        MockResponse::status(416, "")
            .header("ETag", "\"v2\"")
            .header("Content-Range", "bytes */64")
    })
    .await;
    let addr = srv.addr();

    let cfg = S3Config {
        endpoint_url: Some(format!("http://{addr}")),
        region: "us-east-1".into(),
        force_path_style: true,
        no_sign_request: true,
        max_retries: 0,
        ..Default::default()
    };
    let client = reqwest::Client::new();
    let validator = crate::error::RemoteValidator {
        etag: Some("\"v1\"".into()),
        last_modified: None,
    };

    let err = fetch_s3_range_with_meta(
        &S3RequestContext {
            client: &client,
            cfg: &cfg,
            dynamic_creds: None,
            limiter: None,
            metrics: None,
        },
        "test-bucket",
        "shrunk.tif",
        "bytes=4096-8191",
        4096,
        Some(&validator),
    )
    .await
    .unwrap_err();
    assert_eq!(srv.hits(), 1);

    assert!(
        matches!(err, IoError::SourceChanged { .. }),
        "expected SourceChanged on S3 416 with changed ETag, got {err:?}"
    );
}

#[tokio::test]
async fn s3_bare_416_under_strong_etag_pin_returns_http_status_416_1901() {
    use crate::test_http::{MockHttpServer, MockResponse};

    let srv = MockHttpServer::spawn(|_| {
        MockResponse::status(416, "").header("Content-Range", "bytes */64")
    })
    .await;
    let addr = srv.addr();

    let cfg = S3Config {
        endpoint_url: Some(format!("http://{addr}")),
        region: "us-east-1".into(),
        force_path_style: true,
        no_sign_request: true,
        max_retries: 0,
        ..Default::default()
    };
    let client = reqwest::Client::new();
    let validator = crate::error::RemoteValidator {
        etag: Some("\"v1\"".into()),
        last_modified: None,
    };

    let err = fetch_s3_range_with_meta(
        &S3RequestContext {
            client: &client,
            cfg: &cfg,
            dynamic_creds: None,
            limiter: None,
            metrics: None,
        },
        "test-bucket",
        "truncated.tif",
        "bytes=4096-8191",
        4096,
        Some(&validator),
    )
    .await
    .unwrap_err();
    assert_eq!(srv.hits(), 1);

    assert!(
        matches!(err, IoError::HttpStatus { status: 416, .. }),
        "expected HttpStatus 416 on bare S3 416 under strong ETag pin, got {err:?}"
    );
}

#[tokio::test]
async fn s3_mixed_case_and_unparseable_range_headers_reject_200_1901() {
    use crate::test_http::{MockHttpServer, MockResponse};

    let srv = MockHttpServer::spawn(|_| MockResponse::ok("0123456789")).await;
    let addr = srv.addr();

    let cfg = S3Config {
        endpoint_url: Some(format!("http://{addr}")),
        region: "us-east-1".into(),
        force_path_style: true,
        no_sign_request: true,
        max_retries: 0,
        ..Default::default()
    };
    let client = reqwest::Client::new();
    let ctx = S3RequestContext {
        client: &client,
        cfg: &cfg,
        dynamic_creds: None,
        limiter: None,
        metrics: None,
    };

    for rng in ["Bytes=5-9", "items=0-9"] {
        let err = fetch_s3_object_capped(&ctx, "test-bucket", "obj.bin", Some(rng), 1024)
            .await
            .unwrap_err();
        assert!(
            matches!(err, IoError::RangeNotSupported { .. }),
            "expected RangeNotSupported for Range: {rng:?} on 200 OK, got {err:?}"
        );
    }

    assert_eq!(srv.hits(), 2);
}

#[test]
fn aws_china_regions_use_cn_dns_suffix() {
    assert_eq!(aws_dns_suffix("cn-north-1"), "amazonaws.com.cn");
    assert_eq!(aws_dns_suffix("cn-northwest-1"), "amazonaws.com.cn");
    assert_eq!(aws_dns_suffix("us-east-1"), "amazonaws.com");
    let cfg = S3Config::default();
    let (url, host, _) = build_s3_endpoint("bkt", "a.tif", "cn-north-1", &cfg);
    assert_eq!(host, "bkt.s3.cn-north-1.amazonaws.com.cn");
    assert_eq!(url, "https://bkt.s3.cn-north-1.amazonaws.com.cn/a.tif");
    let (_, host, _) = build_s3_endpoint("my.bkt", "a.tif", "cn-north-1", &cfg);
    assert_eq!(host, "s3.cn-north-1.amazonaws.com.cn");
    let (_, host, _) = build_s3_endpoint("bkt", "a.tif", "us-west-2", &cfg);
    assert_eq!(host, "bkt.s3.us-west-2.amazonaws.com");
    assert_eq!(
        sts_endpoint_url(None, Some("regional"), Some("cn-north-1")),
        "https://sts.cn-north-1.amazonaws.com.cn"
    );
}

#[tokio::test]
async fn failed_refresh_keeps_still_valid_credential() {
    let cache: crate::cloud::SingleflightExpiringCache<AwsCredentials> = Default::default();
    let creds = |ttl: u64| AwsCredentials {
        access_key: "AK".into(),
        secret_key: "SK".into(),
        session_token: None,
        expires_at: Some(Instant::now() + Duration::from_secs(ttl)),
    };
    let fresh = |c: &AwsCredentials, now: Instant| {
        c.expires_at
            .is_none_or(|exp| now + Duration::from_secs(60) < exp)
    };
    let hard_exp = |c: &AwsCredentials| c.expires_at;
    // Within 60s of expiry -> needs refresh, but still usable.
    let first = cache
        .get_or_refresh("t", fresh, hard_exp, || async { Ok(Some(creds(30))) })
        .await
        .unwrap();
    assert_eq!(first.access_key, "AK");
    // Failed refresh (Err) keeps the cached credential.
    let calls = AtomicUsize::new(0);
    let got = cache
        .get_or_refresh("t", fresh, hard_exp, || async {
            calls.fetch_add(1, Ordering::SeqCst);
            Err(CredentialError::new("t", "x", "boom"))
        })
        .await
        .unwrap();
    assert_eq!(got.access_key, "AK");
    // Retry is scheduled: a second call within backoff doesn't refetch.
    cache
        .get_or_refresh("t", fresh, hard_exp, || async {
            calls.fetch_add(1, Ordering::SeqCst);
            Ok(Some(creds(3600)))
        })
        .await
        .unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert!(cache.last_error().is_none());

    // Ok(None) also keeps it.
    let cache2: crate::cloud::SingleflightExpiringCache<AwsCredentials> = Default::default();
    cache2
        .get_or_refresh("t", fresh, hard_exp, || async { Ok(Some(creds(30))) })
        .await
        .unwrap();
    let got = cache2
        .get_or_refresh("t", fresh, hard_exp, || async { Ok(None) })
        .await
        .unwrap();
    assert_eq!(got.access_key, "AK");

    // Truly expired credential returned by fetch is rejected rather than cached/served.
    let cache3: crate::cloud::SingleflightExpiringCache<AwsCredentials> = Default::default();
    let res = cache3
        .get_or_refresh("t", fresh, hard_exp, || async {
            Ok(Some(AwsCredentials {
                expires_at: Some(Instant::now() - Duration::from_secs(1)),
                ..creds(0)
            }))
        })
        .await;
    assert!(res.is_err());
}
