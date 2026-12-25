use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use tokio::net::TcpListener;

use crate::backend::{CloudAuthCaches, CogSource, IoMetrics};
use crate::cloud::{
    AzureConfig, AzureRequestContext, AzureTarget, AzureTokenCache, GcsConfig, GcsRequestContext,
    GcsTokenCache, fetch_azure, fetch_gcs,
};
use crate::limiter::AimdLimiter;
use crate::s3::{S3Config, fetch_s3};
use crate::test_http::{MockHttpServer, MockResponse};

mod content_encoding {
    use super::super::{
        AttemptContext, AttemptError, IoError, IoMetrics, RangeResponse, ReadShape,
        finish_classified_get_response,
    };
    use cogzilla_codec::compress_gzip;
    use std::sync::atomic::Ordering;
    use std::time::Duration;

    // Exercise the same response classifier as HTTP and signed cloud requests without a socket.
    async fn fetch(
        shape: ReadShape,
        status: u16,
        encoding: Option<&str>,
        wire: &[u8],
        cap: usize,
    ) -> Result<RangeResponse, IoError> {
        let mut response = hyper::Response::builder()
            .status(status)
            .header("ETag", "\"object\"")
            .header("Content-Length", wire.len());
        if let Some(value) = encoding {
            response = response.header("Content-Encoding", value);
        }
        if status == 206 {
            let total = if shape == ReadShape::Whole {
                wire.len()
            } else {
                1024
            };
            let last = wire.len() - 1;
            response = response.header("Content-Range", format!("bytes 0-{last}/{total}"));
        }
        let metrics = IoMetrics::default();
        let timeout = Duration::from_secs(5);
        let result = finish_classified_get_response(
            response.body(wire.to_vec()).unwrap().into(),
            None,
            shape,
            None,
            Some(cap as u64),
            Some(cap),
            Some(wire.len() as u64),
            crate::retry::RangeCoverage::Complete,
            None,
            AttemptContext {
                attempt: 0,
                fetch_deadline: timeout,
                overall_deadline: tokio::time::Instant::now() + timeout,
                redacted_url: "test".into(),
                metrics: Some(&metrics),
            },
        )
        .await;
        match result {
            Ok(response) => {
                assert_eq!(
                    metrics.remote_bytes_fetched.load(Ordering::Relaxed),
                    wire.len() as u64
                );
                assert_eq!(response.etag.as_deref(), Some("\"object\""));
                Ok(response)
            }
            Err(AttemptError::Fail(error)) => Err(error),
            Err(AttemptError::Backoff(_, error)) => panic!("unexpected retry: {error}"),
        }
    }

    #[tokio::test]
    async fn whole_gzip_decodes_at_exact_limit_and_preserves_wire_metrics() {
        let data = [42; 512];
        let wire = compress_gzip(&data).unwrap();
        for encoding in ["gzip", "x-gzip", "  GZiP  ", "\tX-Gzip\t"] {
            let response = fetch(ReadShape::Whole, 200, Some(encoding), &wire, data.len())
                .await
                .unwrap();
            assert_eq!(response.total_size, Some(data.len() as u64));
            assert_eq!(response.bytes.as_ref(), data);
        }
    }

    #[tokio::test]
    async fn gzip_limit_applies_to_wire_and_cumulative_output() {
        let bomb = compress_gzip(&vec![0; 1024 * 1024]).unwrap();
        assert!(bomb.len() < 4096);
        let member = compress_gzip(&[0; 2049]).unwrap();
        for wire in [bomb, member.repeat(2)] {
            assert!(matches!(
                fetch(ReadShape::Whole, 200, Some("gzip"), &wire, 4096).await,
                Err(IoError::ResponseTooLarge {
                    limit: 4096,
                    actual: None
                })
            ));
        }
        let wire = compress_gzip(b"x").unwrap();
        assert!(matches!(
            fetch(ReadShape::Whole, 200, Some("gzip"), &wire, 1).await,
            Err(IoError::ResponseTooLarge { limit: 1, actual: Some(n) }) if n == wire.len() as u64
        ));
    }

    #[tokio::test]
    async fn corrupt_gzip_is_a_decode_error() {
        let mut wire = compress_gzip(b"object").unwrap();
        let crc = wire.len() - 8;
        wire[crc] ^= 1;
        for bytes in [b"not gzip".as_slice(), &wire[..crc], &wire] {
            assert!(matches!(
                fetch(ReadShape::Whole, 200, Some("gzip"), bytes, 512).await,
                Err(IoError::Codec(_))
            ));
        }
    }

    #[tokio::test]
    async fn other_encodings_and_raw_gzip_files_pass_through() {
        let wire = compress_gzip(b"raw file").unwrap();
        for encoding in [None, Some("identity"), Some("br"), Some("gzip, br")] {
            let response = fetch(ReadShape::Whole, 200, encoding, &wire, 512)
                .await
                .unwrap();
            assert_eq!(response.bytes, wire);
        }
    }

    #[tokio::test]
    async fn gzip_ranges_keep_encoded_offsets_even_when_range_is_ignored() {
        let wire = compress_gzip(&[0; 1024]).unwrap();
        for (shape, status) in [
            (ReadShape::From(0), 206),
            (ReadShape::Whole, 206),
            (ReadShape::From(0), 200),
            (ReadShape::Suffix, 200),
        ] {
            let response = fetch(shape, status, Some("gzip"), &wire, wire.len())
                .await
                .unwrap();
            assert_eq!(response.bytes, wire);
            assert_eq!(
                response.total_size,
                Some(if status == 206 && shape != ReadShape::Whole {
                    1024
                } else {
                    wire.len() as u64
                })
            );
        }
    }
}

#[test]
fn revalidation_requires_matching_strong_tags_on_both_sides() {
    let strong = crate::RemoteValidator {
        etag: Some("\"same\"".into()),
        last_modified: None,
    };
    let weak = crate::RemoteValidator {
        etag: Some("W/\"same\"".into()),
        last_modified: None,
    };
    assert!(super::confirms_byte_identity(
        &strong,
        strong.etag.as_deref()
    ));
    assert!(!super::confirms_byte_identity(
        &strong,
        weak.etag.as_deref()
    ));
    assert!(!super::confirms_byte_identity(&strong, None));
    assert!(!super::confirms_byte_identity(&strong, Some("\"other\"")));
    assert!(!super::confirms_byte_identity(&weak, weak.etag.as_deref()));
    let last_modified_only = crate::RemoteValidator {
        etag: None,
        last_modified: Some("Mon, 01 Jan 2024 00:00:00 GMT".into()),
    };
    assert!(!super::confirms_byte_identity(
        &last_modified_only,
        strong.etag.as_deref()
    ));
}

async fn spawn_flaky_server(
    fail_count: usize,
    body: &'static [u8],
) -> (MockHttpServer, Arc<AtomicUsize>) {
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_srv = Arc::clone(&hits);
    let srv = MockHttpServer::spawn(move |_| {
        let n = hits_srv.fetch_add(1, Ordering::SeqCst);
        if n < fail_count {
            MockResponse::status(503, b"busy").header("Retry-After", "0")
        } else {
            MockResponse::partial(body, 0, body.len() - 1, body.len())
        }
    })
    .await;
    (srv, hits)
}

/// Pin that `remote_range_requests` counts upstream attempts identically across
/// HTTP, S3, GCS, and Azure: 2× 503 + 1× 206 == 3 attempts and exact byte count (#429).
#[tokio::test]
async fn remote_range_requests_counts_attempts_uniformly_across_all_backends() {
    let client = reqwest::Client::new();
    let payload = b"01234567";

    // 1. RemoteHttp
    let (srv_http, _) = spawn_flaky_server(2, payload).await;
    let ep_http = srv_http.url();
    let m_http = Arc::new(IoMetrics::default());
    let lim_http = Arc::new(AimdLimiter::new(1, 8));
    let src_http = CogSource::open_remote_with_configs(
        &format!("{ep_http}/tile.tif"),
        client.clone(),
        None,
        None,
        Arc::clone(&m_http),
        Arc::clone(&lim_http),
        CloudAuthCaches::default(),
    )
    .unwrap();
    let b = src_http.fetch_range(0, 8).await.unwrap();
    assert_eq!(&b[..], payload);
    assert_eq!(m_http.remote_range_requests.load(Ordering::Relaxed), 3);
    assert_eq!(m_http.remote_bytes_fetched.load(Ordering::Relaxed), 8);

    // 2. S3
    let (srv_s3, _) = spawn_flaky_server(2, payload).await;
    let ep_s3 = srv_s3.url();
    let m_s3 = Arc::new(IoMetrics::default());
    let lim_s3 = Arc::new(AimdLimiter::new(1, 8));
    let mut s3_cfg = S3Config::from_env_full();
    s3_cfg.endpoint_url = Some(ep_s3);
    s3_cfg.force_path_style = true;
    s3_cfg.no_sign_request = true;
    s3_cfg.max_retries = 3;
    let b = fetch_s3(
        &crate::s3::S3RequestContext {
            client: &client,
            cfg: &s3_cfg,
            dynamic_creds: None,
            limiter: Some(&lim_s3),
            metrics: Some(&m_s3),
        },
        "bkt",
        "tile.tif",
        Some("bytes=0-7"),
        8,
        None,
        crate::retry::RangeCoverage::Complete,
    )
    .await
    .unwrap();
    assert_eq!(&b.bytes[..], payload);
    assert_eq!(m_s3.remote_range_requests.load(Ordering::Relaxed), 3);
    assert_eq!(m_s3.remote_bytes_fetched.load(Ordering::Relaxed), 8);

    // 3. GCS
    let (srv_gcs, _) = spawn_flaky_server(2, payload).await;
    let ep_gcs = srv_gcs.url();
    let m_gcs = Arc::new(IoMetrics::default());
    let lim_gcs = Arc::new(AimdLimiter::new(1, 8));
    let gcs_cfg = GcsConfig {
        endpoint: ep_gcs,
        no_sign: true,
        bearer_token: None,
        hmac_access_key: None,
        hmac_secret_key: None,
        user_project: None,
        max_retries: 3,
    };
    let tc = GcsTokenCache::default();
    let b = fetch_gcs(
        &GcsRequestContext {
            client: &client,
            cfg: &gcs_cfg,
            token_cache: &tc,
            metrics: &m_gcs,
            limiter: &lim_gcs,
        },
        "bkt",
        "tile.tif",
        Some((0, 8)),
        None,
        None,
        None,
        crate::retry::RangeCoverage::Complete,
    )
    .await
    .unwrap();
    assert_eq!(&b.bytes[..], payload);
    assert_eq!(m_gcs.remote_range_requests.load(Ordering::Relaxed), 3);
    assert_eq!(m_gcs.remote_bytes_fetched.load(Ordering::Relaxed), 8);

    // 4. Azure
    let (srv_az, _) = spawn_flaky_server(2, payload).await;
    let ep_az = srv_az.url();
    let m_az = Arc::new(IoMetrics::default());
    let lim_az = Arc::new(AimdLimiter::new(1, 8));
    let az_cfg = AzureConfig {
        account: None,
        endpoint_override: Some(ep_az),
        no_sign: true,
        sas_token: None,
        bearer_token: None,
        access_key: None,
        max_retries: 3,
    };
    let az_target = AzureTarget {
        account: "acct".into(),
        container: "cont".into(),
        blob: "tile.tif".into(),
    };
    let az_ctx = AzureRequestContext {
        client: &client,
        cfg: &az_cfg,
        token_cache: &AzureTokenCache::default(),
        metrics: &m_az,
        limiter: &lim_az,
    };
    let b = fetch_azure(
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
    assert_eq!(&b.bytes[..], payload);
    assert_eq!(m_az.remote_range_requests.load(Ordering::Relaxed), 3);
    assert_eq!(m_az.remote_bytes_fetched.load(Ordering::Relaxed), 8);
}

#[test]
fn retry_policy_from_lookup_unifies_primary_fallback_cap_and_invalid() {
    use super::{GDAL_HTTP_MAX_RETRY_ENV, MAX_RETRIES_CAP, RetryPolicy};
    assert_eq!(
        RetryPolicy::from_lookup_with_fallback(&|_| None, Some("AWS_MAX_ATTEMPTS"), 3).max_retries,
        3
    );
    for (attempts, retries) in [
        ("1", 0),
        ("3", 2),
        (" 5 ", 4),
        ("0", 3),
        ("bad", 3),
        ("99", MAX_RETRIES_CAP),
    ] {
        let policy = RetryPolicy::from_lookup_with_fallback(
            &|k| (k == "AWS_MAX_ATTEMPTS").then(|| attempts.into()),
            Some("AWS_MAX_ATTEMPTS"),
            3,
        );
        assert_eq!(policy.max_retries, retries, "AWS_MAX_ATTEMPTS={attempts}");
    }
    assert_eq!(
        RetryPolicy::from_lookup_with_fallback(
            &|k| match k {
                GDAL_HTTP_MAX_RETRY_ENV => Some("2".into()),
                "AWS_MAX_ATTEMPTS" => Some("7".into()),
                _ => None,
            },
            Some("AWS_MAX_ATTEMPTS"),
            3
        )
        .max_retries,
        2
    );
    assert_eq!(
        RetryPolicy::from_lookup_with_fallback(
            &|k| (k == GDAL_HTTP_MAX_RETRY_ENV).then(|| "99".into()),
            None,
            3
        )
        .max_retries,
        MAX_RETRIES_CAP
    );
    assert_eq!(
        RetryPolicy::from_lookup_with_fallback(
            &|k| (k == GDAL_HTTP_MAX_RETRY_ENV).then(|| "not-a-number".into()),
            None,
            3
        )
        .max_retries,
        3
    );
}

#[tokio::test]
async fn cloud_backends_capture_etag_enforce_if_match_and_revalidate() {
    use std::sync::Mutex;

    use crate::cloud::AzureTokenCache;
    use crate::error::{IoError, RemoteValidator};
    use crate::s3::DynamicCredsCache;

    #[derive(Clone)]
    struct ObjState {
        body: Vec<u8>,
        etag: String,
        missing: bool,
    }

    let state = Arc::new(Mutex::new(ObjState {
        body: b"0123456789abcdef".to_vec(),
        etag: "\"v1-cloud\"".into(),
        missing: false,
    }));
    let state_srv = Arc::clone(&state);

    let srv = MockHttpServer::spawn(move |req| {
        let cur = state_srv.lock().unwrap().clone();
        if cur.missing {
            return MockResponse::status(404, "");
        }
        if req.header("if-match").is_some_and(|v| v != cur.etag) {
            return MockResponse::status(412, "").header("ETag", &cur.etag);
        }
        if req.header("if-none-match").is_some_and(|v| v == cur.etag) {
            return MockResponse::status(304, "").header("ETag", &cur.etag);
        }
        let total = cur.body.len();
        let (s, e_inc) = req.range_span(total).unwrap_or((0, total - 1));
        MockResponse::partial(&cur.body[s..=e_inc], s, e_inc, total)
            .header("ETag", &cur.etag)
            .header("Last-Modified", "Wed, 21 Oct 2015 07:28:00 GMT")
    })
    .await;
    let ep = srv.url();
    let client = reqwest::Client::new();

    let s3_src = CogSource::RemoteS3 {
        bucket: "bkt".into(),
        key: "a.pmtiles".into(),
        client: client.clone(),
        s3_cfg: S3Config {
            access_key: String::new(),
            secret_key: String::new(),
            session_token: None,
            region: "us-east-1".into(),
            endpoint_url: Some(ep.clone()),
            no_sign_request: true,
            requester_pays: false,
            force_path_style: true,
            max_retries: 0,
        },
        dynamic_creds: Arc::new(DynamicCredsCache::default()),
        metrics: Arc::new(IoMetrics::default()),
        limiter: Arc::new(AimdLimiter::new(1, 8)),
    };
    let gcs_src = CogSource::RemoteGcs {
        bucket: "bkt".into(),
        key: "a.pmtiles".into(),
        client: client.clone(),
        cfg: GcsConfig {
            endpoint: ep.clone(),
            no_sign: true,
            bearer_token: None,
            hmac_access_key: None,
            hmac_secret_key: None,
            user_project: None,
            max_retries: 0,
        },
        token_cache: Arc::new(GcsTokenCache::default()),
        metrics: Arc::new(IoMetrics::default()),
        limiter: Arc::new(AimdLimiter::new(1, 8)),
    };
    let az_src = CogSource::RemoteAzure {
        target: AzureTarget {
            account: "acct".into(),
            container: "cont".into(),
            blob: "a.pmtiles".into(),
        },
        client: client.clone(),
        cfg: AzureConfig {
            account: None,
            endpoint_override: Some(ep.clone()),
            no_sign: true,
            sas_token: None,
            bearer_token: None,
            access_key: None,
            max_retries: 0,
        },
        token_cache: Arc::new(AzureTokenCache::default()),
        metrics: Arc::new(IoMetrics::default()),
        limiter: Arc::new(AimdLimiter::new(1, 8)),
    };

    for (label, src) in [("s3", &s3_src), ("gcs", &gcs_src), ("azure", &az_src)] {
        {
            let mut g = state.lock().unwrap();
            g.etag = "\"v1-cloud\"".into();
            g.missing = false;
        }
        // 1. Initial range fetch captures ETag, Last-Modified, and total_size.
        let rr = src.fetch_range_with_meta(0, 8, None).await.unwrap();
        assert_eq!(&rr.bytes[..], b"01234567", "{label}");
        assert_eq!(rr.etag.as_deref(), Some("\"v1-cloud\""), "{label}");
        assert_eq!(rr.total_size, Some(16), "{label}");

        let v1 = RemoteValidator {
            etag: rr.etag.clone(),
            last_modified: rr.last_modified.clone(),
        };

        // 2. Revalidate unchanged -> Ok(true) via 304 Not Modified.
        assert!(
            src.revalidate_remote(&v1).await.unwrap(),
            "{label} unchanged"
        );

        // 3. Mutate object ETag -> conditional range fetch returns SourceChanged (412),
        //    and revalidate_remote returns Ok(false).
        state.lock().unwrap().etag = "\"v2-cloud\"".into();
        let err = src
            .fetch_range_with_meta(8, 16, Some(&v1))
            .await
            .unwrap_err();
        assert!(
            matches!(err.root(), IoError::SourceChanged { .. }),
            "{label} expected SourceChanged on 412, got {err:?}"
        );
        assert!(
            !src.revalidate_remote(&v1).await.unwrap(),
            "{label} changed"
        );

        // 4. Deleted object -> revalidate_remote returns 404 error.
        state.lock().unwrap().missing = true;
        let del_err = src.revalidate_remote(&v1).await.unwrap_err();
        assert!(
            matches!(del_err.root(), IoError::HttpStatus { status: 404, .. }),
            "{label} expected 404 on delete, got {del_err:?}"
        );
    }
}

#[tokio::test]
async fn generic_5xx_retries_without_throttling_while_429_and_503_retry_after_shrink_limit() {
    use super::{FetchSpec, IoError, execute_get_with_retry};

    let srv = MockHttpServer::spawn(|req| match req.path.as_str() {
        "/bare-503" => MockResponse::status(503, "err"),
        "/bare-500" => MockResponse::status(500, "err"),
        "/bare-502" => MockResponse::status(502, "err"),
        "/throttled-503" => MockResponse::status(503, "err").header("Retry-After", "0"),
        "/throttled-429" => MockResponse::status(429, "err"),
        _ => MockResponse::ok("err"),
    })
    .await;
    let addr = srv.addr();

    let client = reqwest::Client::new();
    let metrics = IoMetrics::default();
    let limiter = AimdLimiter::new(4, 32);

    // Generic 503/500/502 without Retry-After must NOT shrink limit or increment throttles.
    for path in ["/bare-503", "/bare-500", "/bare-502"] {
        let url = format!("http://{addr}{path}");
        let err = execute_get_with_retry(
            || Ok((client.get(&url), url.clone())),
            FetchSpec {
                range: None,
                max_bytes: Some(1024),
                validator: None,
                max_retries: 1,
            },
            &limiter,
            &metrics,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, IoError::HttpStatus { .. }));
    }
    assert_eq!(
        limiter.current_limit(),
        32,
        "generic 5xx without Retry-After must not shrink AIMD limit"
    );
    assert_eq!(limiter.throttle_events(), 0);
    assert_eq!(limiter.in_flight(), 0);

    // 503 with Retry-After and 429 MUST shrink limit and record throttle events.
    for path in ["/throttled-503", "/throttled-429"] {
        let url = format!("http://{addr}{path}");
        let err = execute_get_with_retry(
            || Ok((client.get(&url), url.clone())),
            FetchSpec {
                range: None,
                max_bytes: Some(1024),
                validator: None,
                max_retries: 0,
            },
            &limiter,
            &metrics,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, IoError::HttpStatus { .. }));
    }
    assert_eq!(limiter.throttle_events(), 2);
    assert!(
        limiter.current_limit() < 32,
        "explicit throttling (429 / 503+Retry-After) must shrink AIMD limit"
    );
    assert_eq!(limiter.in_flight(), 0);
}

#[tokio::test]
async fn trickle_body_is_cut_off_by_total_fetch_deadline_and_releases_permit() {
    use super::{FetchSpec, IoError, execute_get_with_retry};
    use std::time::Duration;
    use tokio::io::AsyncWriteExt;

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            tokio::spawn(async move {
                let mut buf = [0u8; 1024];
                let _ = tokio::io::AsyncReadExt::read(&mut stream, &mut buf).await;
                let hdr = "HTTP/1.1 200 OK\r\nContent-Length: 10000\r\n\r\n";
                if stream.write_all(hdr.as_bytes()).await.is_err() {
                    return;
                }
                // Trickle 1 byte every 40ms (well below any per-read timeout).
                for _ in 0..200 {
                    if stream.write_all(b"x").await.is_err() {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(40)).await;
                }
            });
        }
    });

    let client = reqwest::Client::builder()
        .read_timeout(Duration::from_secs(30))
        .build()
        .unwrap();
    let metrics = IoMetrics::default();
    let limiter =
        AimdLimiter::with_deadlines(2, 8, Duration::from_secs(2), Duration::from_millis(220));
    let url = format!("http://{addr}/trickle");

    let start = std::time::Instant::now();
    let err = execute_get_with_retry(
        || Ok((client.get(&url), url.clone())),
        FetchSpec {
            range: None,
            max_bytes: Some(100_000),
            validator: None,
            max_retries: 2,
        },
        &limiter,
        &metrics,
    )
    .await
    .expect_err("trickle response must hit total fetch deadline");
    let elapsed = start.elapsed();

    assert!(
        matches!(err, IoError::UpstreamTimeout(_)),
        "expected UpstreamTimeout, got {err:?}"
    );
    assert!(
        elapsed < Duration::from_secs(2),
        "trickle fetch took too long ({elapsed:?})"
    );
    assert_eq!(limiter.in_flight(), 0, "permit must be released on timeout");
}

#[test]
fn status_classification_and_backoff_duration_bounds() {
    use super::{
        RetryPolicy, deadline_exceeded_error, is_retryable_status, is_throttle_response,
        retry_backoff_duration,
    };
    use crate::error::IoError;
    use std::time::Duration;

    for s in [429, 500, 502, 503, 504] {
        assert!(is_retryable_status(s), "status {s} must be retryable");
    }
    for s in [200, 206, 304, 400, 401, 403, 404, 408, 412, 416, 501, 505] {
        assert!(!is_retryable_status(s), "status {s} must not be retryable");
    }

    // Throttle classification: only 429 or 503+Retry-After
    assert!(is_throttle_response(429, false));
    assert!(is_throttle_response(429, true));
    assert!(is_throttle_response(503, true));
    assert!(!is_throttle_response(503, false));
    for s in [200, 500, 502, 504] {
        assert!(!is_throttle_response(s, false));
        assert!(!is_throttle_response(s, true));
    }

    // Retry-After overrides exponential backoff and caps at 10s
    assert_eq!(retry_backoff_duration(0, Some(0)), Duration::from_secs(0));
    assert_eq!(retry_backoff_duration(3, Some(5)), Duration::from_secs(5));
    assert_eq!(
        retry_backoff_duration(0, Some(999)),
        Duration::from_secs(10)
    );

    // Exponential backoff stays within [base, base + 49ms] and caps at 4000ms without overflow
    let d0 = retry_backoff_duration(0, None);
    assert!(
        d0 >= Duration::from_millis(100) && d0 <= Duration::from_millis(149),
        "{d0:?}"
    );
    let d1 = retry_backoff_duration(1, None);
    assert!(
        d1 >= Duration::from_millis(200) && d1 <= Duration::from_millis(249),
        "{d1:?}"
    );
    let d2 = retry_backoff_duration(2, None);
    assert!(
        d2 >= Duration::from_millis(400) && d2 <= Duration::from_millis(449),
        "{d2:?}"
    );
    let d_hi = retry_backoff_duration(100, None);
    assert!(
        d_hi >= Duration::from_millis(3200) && d_hi <= Duration::from_millis(4000),
        "{d_hi:?}"
    );

    // Deadline exceeded error format
    let err = deadline_exceeded_error(Duration::from_millis(2500), "https://example.com/a.tif");
    assert!(matches!(err, IoError::UpstreamTimeout(_)));
    assert!(err.to_string().contains("2.50s"));
    assert!(err.to_string().contains("https://example.com/a.tif"));

    // RetryPolicy edge cases: whitespace primary falls back, one total attempt disables retries, default clamped
    assert_eq!(
        RetryPolicy::from_lookup_with_fallback(
            &|k| match k {
                super::GDAL_HTTP_MAX_RETRY_ENV => Some("   ".into()),
                "AWS_MAX_ATTEMPTS" => Some("1".into()),
                _ => None,
            },
            Some("AWS_MAX_ATTEMPTS"),
            3
        )
        .max_retries,
        0
    );
    assert_eq!(
        RetryPolicy::from_lookup_with_fallback(&|_| None, None, 999).max_retries,
        super::MAX_RETRIES_CAP
    );
}

#[tokio::test]
async fn sleep_before_retry_returns_false_when_budget_exhausted() {
    use super::sleep_before_retry;
    use std::time::Duration;

    let past = tokio::time::Instant::now() - Duration::from_millis(10);
    assert!(!sleep_before_retry(Duration::from_millis(1), past).await);

    let tight = tokio::time::Instant::now() + Duration::from_millis(5);
    assert!(!sleep_before_retry(Duration::from_secs(1), tight).await);
}

#[tokio::test]
async fn execute_get_conditional_and_revalidate_handle_edge_cases() {
    use super::{
        FetchSpec, IoError, execute_conditional_get_with_retry, execute_get_with_retry,
        execute_revalidate_with_retry,
    };
    use crate::error::RemoteValidator;

    let srv = MockHttpServer::spawn(|req| match req.path.as_str() {
        "/not-found" => MockResponse::status(404, ""),
        "/full-200" => MockResponse::ok("0123456789")
            .header("ETag", "\"e1\"")
            .header("Last-Modified", "Mon, 01 Jan 2026 00:00:00 GMT"),
        "/bad-cr" => MockResponse::partial("0123", 0, 3, 10),
        "/changed-etag" => MockResponse::partial("0123", 0, 3, 10).header("ETag", "\"e2\""),
        "/not-modified" => MockResponse::status(304, ""),
        _ => MockResponse::ok("ok"),
    })
    .await;
    let addr = srv.addr();

    let client = reqwest::Client::new();
    let metrics = IoMetrics::default();
    let limiter = AimdLimiter::new(2, 8);

    // 1. 404 is non-retryable: fails after exactly 1 attempt even with max_retries = 3.
    srv.reset_hits();
    let url_404 = format!("http://{addr}/not-found");
    let err = execute_get_with_retry(
        || Ok((client.get(&url_404), url_404.clone())),
        FetchSpec {
            range: None,
            max_bytes: Some(1024),
            validator: None,
            max_retries: 3,
        },
        &limiter,
        &metrics,
    )
    .await
    .unwrap_err();
    assert!(matches!(err, IoError::HttpStatus { status: 404, .. }));
    assert_eq!(srv.hits(), 1);

    // 2. 200 OK when requesting a non-zero range start -> RangeNotSupported.
    let url_200 = format!("http://{addr}/full-200");
    let err = execute_get_with_retry(
        || Ok((client.get(&url_200), url_200.clone())),
        FetchSpec {
            range: Some((4, 8)),
            max_bytes: Some(1024),
            validator: None,
            max_retries: 0,
        },
        &limiter,
        &metrics,
    )
    .await
    .unwrap_err();
    assert!(matches!(err, IoError::RangeNotSupported { .. }));

    // 3. 206 with mismatched Content-Range start -> RangeNotSupported.
    let url_bad_cr = format!("http://{addr}/bad-cr");
    let err = execute_get_with_retry(
        || Ok((client.get(&url_bad_cr), url_bad_cr.clone())),
        FetchSpec {
            range: Some((4, 8)),
            max_bytes: Some(1024),
            validator: None,
            max_retries: 0,
        },
        &limiter,
        &metrics,
    )
    .await
    .unwrap_err();
    assert!(matches!(err, IoError::RangeNotSupported { .. }));

    // 4. 206 with changed ETag vs validator -> SourceChanged.
    let url_etag = format!("http://{addr}/changed-etag");
    let v1 = RemoteValidator {
        etag: Some("\"e1\"".into()),
        last_modified: None,
    };
    let err = execute_get_with_retry(
        || Ok((client.get(&url_etag), url_etag.clone())),
        FetchSpec {
            range: Some((0, 4)),
            max_bytes: Some(1024),
            validator: Some(&v1),
            max_retries: 0,
        },
        &limiter,
        &metrics,
    )
    .await
    .unwrap_err();
    assert!(matches!(err, IoError::SourceChanged { .. }));

    // 5. Response exceeding max_bytes cap -> ResponseTooLarge with actual Content-Length.
    let err = execute_get_with_retry(
        || Ok((client.get(&url_200), url_200.clone())),
        FetchSpec {
            range: None,
            max_bytes: Some(5),
            validator: None,
            max_retries: 0,
        },
        &limiter,
        &metrics,
    )
    .await
    .unwrap_err();
    assert!(matches!(
        err,
        IoError::ResponseTooLarge {
            limit: 5,
            actual: Some(10)
        }
    ));

    // 6. Conditional GET: 304 -> Ok(None), 200 -> Ok(Some(RangeResponse)), 404 -> Err.
    let url_304 = format!("http://{addr}/not-modified");
    let res_304 = execute_conditional_get_with_retry(
        || Ok((client.get(&url_304), url_304.clone())),
        1024,
        0,
        &limiter,
        &metrics,
    )
    .await
    .unwrap();
    assert!(res_304.is_none());

    let res_200 = execute_conditional_get_with_retry(
        || Ok((client.get(&url_200), url_200.clone())),
        1024,
        0,
        &limiter,
        &metrics,
    )
    .await
    .unwrap()
    .expect("200 should return Some(RangeResponse)");
    assert_eq!(res_200.bytes.as_ref(), b"0123456789");
    assert_eq!(res_200.etag.as_deref(), Some("\"e1\""));
    assert_eq!(res_200.total_size, Some(10));

    // 7. Revalidate with empty validator short-circuits to Ok(false) with 0 network calls.
    srv.reset_hits();
    let empty_v = RemoteValidator::default();
    let reval = execute_revalidate_with_retry(
        || Ok((client.get(&url_200), url_200.clone())),
        &empty_v,
        0,
        &limiter,
        &metrics,
    )
    .await
    .unwrap();
    assert!(!reval);
    assert_eq!(srv.hits(), 0);
}

#[tokio::test]
async fn revalidate_206_holds_origin_permit_across_body_drain_and_drop_1666() {
    use super::execute_revalidate_with_retry;
    use crate::backend::RemoteValidator;
    use crate::test_http::{assert_stalled_revalidation_holds_permit, spawn_stalled_206};

    let (addr, headers_sent, srv) = spawn_stalled_206().await;
    let client = reqwest::Client::new();
    let url = format!("http://{addr}/trickle.tif");
    let limiter = Arc::new(AimdLimiter::new(1, 1));
    let metrics = Arc::new(IoMetrics::default());
    let validator = RemoteValidator {
        etag: Some("\"v1\"".into()),
        last_modified: None,
    };

    let revalidation = Box::pin(execute_revalidate_with_retry(
        || Ok((client.get(&url).header("Range", "bytes=0-0"), url.clone())),
        &validator,
        0,
        &limiter,
        &metrics,
    ));
    assert_stalled_revalidation_holds_permit("HTTP", revalidation, &headers_sent, &limiter).await;

    srv.abort();
}

#[tokio::test]
async fn shrunk_validated_object_416_with_changed_etag_returns_source_changed_1901() {
    use super::{FetchSpec, execute_get_with_retry};
    use crate::error::{IoError, IoMetrics, RemoteValidator};
    use crate::limiter::AimdLimiter;

    let srv = MockHttpServer::spawn(|_| {
        MockResponse::status(416, "")
            .header("ETag", "\"v2\"")
            .header("Content-Range", "bytes */64")
    })
    .await;
    let addr = srv.addr();

    let client = reqwest::Client::new();
    let url = format!("http://{addr}/shrunk.tif");
    let limiter = AimdLimiter::new(4, 4);
    let metrics = IoMetrics::default();
    let pinned = RemoteValidator {
        etag: Some("\"v1\"".into()),
        last_modified: None,
    };

    // Pinned read receiving 416 with changed ETag must surface SourceChanged.
    let err = execute_get_with_retry(
        || {
            Ok((
                client.get(&url).header("Range", "bytes=4096-8191"),
                url.clone(),
            ))
        },
        FetchSpec {
            range: Some((4096, 8192)),
            max_bytes: Some(4096),
            validator: Some(&pinned),
            max_retries: 0,
        },
        &limiter,
        &metrics,
    )
    .await
    .unwrap_err();
    assert!(
        matches!(err, IoError::SourceChanged { .. }),
        "expected SourceChanged on 416 with changed ETag, got {err:?}"
    );

    // Unpinned read receiving 416 still returns HttpStatus { status: 416 }.
    let err_unpinned = execute_get_with_retry(
        || {
            Ok((
                client.get(&url).header("Range", "bytes=4096-8191"),
                url.clone(),
            ))
        },
        FetchSpec {
            range: Some((4096, 8192)),
            max_bytes: Some(4096),
            validator: None,
            max_retries: 0,
        },
        &limiter,
        &metrics,
    )
    .await
    .unwrap_err();
    assert!(
        matches!(err_unpinned, IoError::HttpStatus { status: 416, .. }),
        "expected HttpStatus 416 on unpinned 416, got {err_unpinned:?}"
    );

    assert_eq!(srv.hits(), 2);
}

#[tokio::test]
async fn chunked_oversized_200_on_ranged_get_returns_range_not_supported_1901() {
    use super::{FetchSpec, execute_get_with_retry};
    use crate::error::{IoError, IoMetrics};
    use crate::limiter::AimdLimiter;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = tokio::spawn(async move {
        let (mut sock, _) = listener.accept().await.unwrap();
        let mut buf = [0u8; 2048];
        let _ = sock.read(&mut buf).await;
        let payload = vec![b'A'; 64];
        let header = format!(
            "HTTP/1.1 200 OK\r\n\
                 Transfer-Encoding: chunked\r\n\
                 Connection: close\r\n\r\n\
                 {:x}\r\n",
            payload.len()
        );
        let _ = sock.write_all(header.as_bytes()).await;
        let _ = sock.write_all(&payload).await;
        let _ = sock.write_all(b"\r\n0\r\n\r\n").await;
        let _ = sock.flush().await;
    });

    let client = reqwest::Client::new();
    let url = format!("http://{addr}/chunked.tif");
    let limiter = AimdLimiter::new(4, 4);
    let metrics = IoMetrics::default();

    let err = execute_get_with_retry(
        || Ok((client.get(&url).header("Range", "bytes=0-15"), url.clone())),
        FetchSpec {
            range: Some((0, 16)),
            max_bytes: Some(16),
            validator: None,
            max_retries: 0,
        },
        &limiter,
        &metrics,
    )
    .await
    .unwrap_err();
    assert!(
        matches!(err, IoError::RangeNotSupported { .. }),
        "expected RangeNotSupported on chunked oversized 200, got {err:?}"
    );

    srv.await.unwrap();
}

fn http_source(url: &str) -> crate::backend::CogSource {
    crate::backend::CogSource::open_remote(url, reqwest::Client::new(), None, Default::default())
        .unwrap()
}

#[tokio::test]
async fn truncated_or_mismatched_206_is_rejected_on_single_range_reads_3086() {
    use crate::error::IoError;

    // (requested end, Content-Range, body)
    let rejected: [(u64, Option<&str>, &str); 8] = [
        (100, Some("bytes 0-2/*"), "abc"),
        (1, Some("bytes 0-0/200000"), ""),
        (2, Some("bytes 0-1/200000"), "a"),
        (2, Some("bytes 0-0/200000"), "a"),
        (8, Some("bytes 0-2/10"), "abc"),
        (4, Some("bytes 0-1/*"), "abc"),
        (2, Some("bytes 0-2/200000"), "abc"),
        (2, None, "a"),
    ];
    for (end, content_range, body) in rejected {
        let srv = MockHttpServer::spawn(move |_| {
            let resp = MockResponse::status(206, body);
            match content_range {
                Some(cr) => resp.header("Content-Range", cr),
                None => resp,
            }
        })
        .await;
        let got = http_source(&format!("{}/a.tif", srv.url()))
            .fetch_range_with_meta(0, end, None)
            .await;
        assert!(
            matches!(
                got,
                Err(IoError::Transport(_) | IoError::ResponseTooLarge { .. })
            ),
            "0..{end} {content_range:?} {body:?}: {got:?}"
        );
        // A clean-framed bad body is not retried, matching the streaming path.
        assert_eq!(srv.hits(), 1);
    }

    // Known-EOF clamping, complete unknown-total ranges, and exact-length replies without Content-Range stay valid.
    let accepted: [(u64, Option<&str>, &str); 4] = [
        (100, Some("bytes 0-2/3"), "abc"),
        (3, Some("bytes 0-2/*"), "abc"),
        (3, Some("bytes 0-2/10"), "abc"),
        (3, None, "abc"),
    ];
    for (end, content_range, body) in accepted {
        let srv = MockHttpServer::spawn(move |_| {
            let resp = MockResponse::status(206, body);
            match content_range {
                Some(cr) => resp.header("Content-Range", cr),
                None => resp,
            }
        })
        .await;
        let got = http_source(&format!("{}/a.tif", srv.url()))
            .fetch_range_with_meta(0, end, None)
            .await
            .unwrap();
        assert_eq!(&got.bytes[..], body.as_bytes());
    }
}

#[tokio::test]
async fn cleanly_framed_short_chunked_206_is_rejected_3086() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = tokio::spawn(async move {
        let (mut sock, _) = listener.accept().await.unwrap();
        let mut buf = [0u8; 2048];
        let _ = sock.read(&mut buf).await;
        sock.write_all(b"HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 0-3/10\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n2\r\nab\r\n0\r\n\r\n")
            .await
            .unwrap();
    });
    let got = http_source(&format!("http://{addr}/a.tif"))
        .fetch_range_with_meta(0, 4, None)
        .await;
    assert!(
        matches!(got, Err(crate::error::IoError::Transport(_))),
        "{got:?}"
    );
    srv.await.unwrap();
}

#[tokio::test]
async fn truncated_206_on_suffix_whole_and_s3_reads_is_rejected_3086() {
    use crate::error::{IoError, IoMetrics};
    use crate::limiter::AimdLimiter;
    use crate::s3::{S3Config, S3RequestContext, fetch_s3};

    // Suffix shorter than both the request and the object, and longer than its body.
    for (content_range, body) in [("bytes 8-9/10", "89"), ("bytes 6-9/10", "6")] {
        let srv = MockHttpServer::spawn(move |_| {
            MockResponse::status(206, body).header("Content-Range", content_range)
        })
        .await;
        let got = http_source(&format!("{}/a.zarr", srv.url()))
            .fetch_suffix_with_meta(4)
            .await;
        assert!(matches!(got, Err(IoError::Transport(_))), "{got:?}");
    }

    // Whole-object GET answered with a 206 whose body is short of its own Content-Range.
    let srv = MockHttpServer::spawn(|_| MockResponse::partial("abc", 0, 9, 10)).await;
    let got = http_source(&format!("{}/a.json", srv.url()))
        .fetch_object_capped(64)
        .await;
    assert!(matches!(got, Err(IoError::Transport(_))), "{got:?}");

    let srv = MockHttpServer::spawn(|_| {
        MockResponse::status(206, "").header("Content-Range", "bytes 0-0/200000")
    })
    .await;
    let client = reqwest::Client::new();
    let cfg = S3Config {
        endpoint_url: Some(srv.url()),
        region: "us-east-1".into(),
        force_path_style: true,
        no_sign_request: true,
        max_retries: 0,
        ..Default::default()
    };
    let limiter = std::sync::Arc::new(AimdLimiter::new(1, 1));
    let metrics = std::sync::Arc::new(IoMetrics::default());
    let ctx = S3RequestContext {
        client: &client,
        cfg: &cfg,
        dynamic_creds: None,
        limiter: Some(&limiter),
        metrics: Some(&metrics),
    };
    let got = fetch_s3(
        &ctx,
        "bkt",
        "a.tif",
        Some("bytes=0-0"),
        1,
        None,
        crate::retry::RangeCoverage::Complete,
    )
    .await;
    assert!(matches!(got, Err(IoError::Transport(_))), "{got:?}");
}

#[tokio::test]
async fn truncated_206_never_enters_the_range_cache_3086() {
    use crate::byte_store::ByteStore;

    let srv = MockHttpServer::spawn_seq([
        MockResponse::status(206, "a").header("Content-Range", "bytes 0-1/200000"),
        MockResponse::partial("ab", 0, 1, 200_000),
    ])
    .await;
    let store = crate::CachedStore::new(
        crate::CogStore::new(0).with_allowlist(crate::UrlAllowlist::allow_all()),
        1 << 20,
    );
    let url = format!("{}/a.tif", srv.url());
    assert!(store.get_range(&url, 0, 2).await.is_err());
    assert_eq!(&store.get_range(&url, 0, 2).await.unwrap().bytes[..], b"ab");
}

#[tokio::test]
async fn range_requests_ask_for_identity_encoding_3086() {
    let srv = MockHttpServer::spawn(|req| {
        assert_eq!(
            req.header("accept-encoding"),
            Some("identity"),
            "{}",
            req.raw
        );
        MockResponse::range_bytes(&req, b"0123456789").header("ETag", "\"v1\"")
    })
    .await;
    let src = http_source(&format!("{}/a.tif", srv.url()));
    src.fetch_range_with_meta(0, 4, None).await.unwrap();
    src.fetch_suffix_with_meta(4).await.unwrap().unwrap();
    src.revalidate_remote(&crate::error::RemoteValidator {
        etag: Some("\"v1\"".into()),
        last_modified: None,
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn whole_get_rejects_anything_but_a_complete_206_3086() {
    use crate::error::IoError;

    let rejected: [Option<&str>; 7] = [
        None,
        Some("bytes 4-6/10"),
        Some("bytes 0-2/10"),
        Some("bytes 0-2/*"),
        Some("items 0-2/3"),
        Some("bytes 0-2/10/3"),
        Some("bytes 0-2/10, bytes 0-2/3"),
    ];
    for content_range in rejected {
        let srv = MockHttpServer::spawn(move |_| {
            let resp = MockResponse::status(206, "abc");
            match content_range {
                Some(cr) => resp.header("Content-Range", cr),
                None => resp,
            }
        })
        .await;
        let got = http_source(&format!("{}/a.json", srv.url()))
            .fetch_object_capped(64)
            .await;
        assert!(
            matches!(got, Err(IoError::Transport(_))),
            "{content_range:?}: {got:?}"
        );
    }

    let srv = MockHttpServer::spawn(|_| MockResponse::partial("abc", 0, 2, 3)).await;
    let got = http_source(&format!("{}/a.json", srv.url()))
        .fetch_object_capped(64)
        .await;
    assert_eq!(&got.unwrap()[..], b"abc");
}

#[tokio::test]
async fn coalesced_cloud_read_serves_slices_covered_by_a_shorter_206_3086() {
    use crate::cloud::{GcsConfig, GcsTokenCache};
    use crate::coalescer::RemoteRangeCoalescer;
    use crate::error::IoMetrics;
    use crate::limiter::AimdLimiter;

    for (total, sent) in [("1000", 100), ("*", 100), ("1000", 50)] {
        let srv = MockHttpServer::spawn(move |req| {
            assert_eq!(req.header("range"), Some("bytes=0-199"));
            MockResponse::status(206, vec![7u8; sent])
                .header("Content-Range", format!("bytes 0-99/{total}"))
        })
        .await;
        let source = crate::backend::CogSource::RemoteGcs {
            bucket: "bkt".into(),
            key: "a.tif".into(),
            client: reqwest::Client::new(),
            cfg: GcsConfig {
                endpoint: srv.url(),
                no_sign: true,
                bearer_token: None,
                hmac_access_key: None,
                hmac_secret_key: None,
                user_project: None,
                max_retries: 0,
            },
            token_cache: std::sync::Arc::new(GcsTokenCache::default()),
            metrics: std::sync::Arc::new(IoMetrics::default()),
            limiter: std::sync::Arc::new(AimdLimiter::new(1, 8)),
        };
        let coalescer = RemoteRangeCoalescer::new(std::time::Duration::from_millis(5), 64, 1024);
        let got = coalescer
            .fetch_ranges(1, source, None, &[(0, 100), (100, 100)], None)
            .await;
        assert_eq!(srv.hits(), 1);
        if sent == 100 {
            assert_eq!(&got[0].as_ref().unwrap()[..], &[7u8; 100][..], "{total}");
        } else {
            assert!(got[0].is_err(), "truncated body served a slice");
        }
        assert!(got[1].is_err(), "uncovered slice served for total {total}");
    }
}
