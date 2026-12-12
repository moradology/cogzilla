use super::*;
use cogzilla_codec::CodecError;
use cogzilla_tiff::TiffError;

#[test]
fn io_error_kind_classifies_every_variant() {
    // Fs variants
    assert_eq!(
        IoError::Fs(std::io::Error::new(std::io::ErrorKind::NotFound, "missing")).kind(),
        ErrorKind::NotFound
    );
    assert_eq!(
        IoError::Fs(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "denied"
        ))
        .kind(),
        ErrorKind::Forbidden
    );
    assert_eq!(
        IoError::Fs(std::io::Error::new(std::io::ErrorKind::TimedOut, "slow")).kind(),
        ErrorKind::Timeout
    );
    assert_eq!(
        IoError::Fs(std::io::Error::other("disk io")).kind(),
        ErrorKind::Io
    );

    // Transport, timeout, HTTP status, range, source changed
    assert_eq!(
        IoError::Transport("reset".into()).kind(),
        ErrorKind::Upstream
    );
    assert_eq!(
        IoError::UpstreamTimeout("5s".into()).kind(),
        ErrorKind::Timeout
    );
    assert_eq!(
        IoError::HttpStatus {
            status: 401,
            url: "https://ex".into()
        }
        .kind(),
        ErrorKind::Forbidden
    );
    assert_eq!(
        IoError::HttpStatus {
            status: 403,
            url: "https://ex".into()
        }
        .kind(),
        ErrorKind::Forbidden
    );
    assert_eq!(
        IoError::HttpStatus {
            status: 404,
            url: "https://ex".into()
        }
        .kind(),
        ErrorKind::NotFound
    );
    assert_eq!(
        IoError::HttpStatus {
            status: 408,
            url: "https://ex".into()
        }
        .kind(),
        ErrorKind::Timeout
    );
    assert_eq!(
        IoError::HttpStatus {
            status: 504,
            url: "https://ex".into()
        }
        .kind(),
        ErrorKind::Timeout
    );
    assert_eq!(
        IoError::HttpStatus {
            status: 502,
            url: "https://ex".into()
        }
        .kind(),
        ErrorKind::Upstream
    );
    assert_eq!(
        IoError::RangeNotSupported {
            url: "https://ex".into()
        }
        .kind(),
        ErrorKind::Unsupported
    );
    assert_eq!(
        IoError::SourceChanged {
            url: "https://ex".into()
        }
        .kind(),
        ErrorKind::Upstream
    );

    // Limits
    assert_eq!(
        IoError::ResponseTooLarge {
            limit: 1024,
            actual: Some(2048)
        }
        .kind(),
        ErrorKind::LimitExceeded
    );
    let lim = IoError::LimitExceeded {
        what: "source blocks per operation",
        limit: 512,
        actual: 513,
    };
    assert_eq!(lim.kind(), ErrorKind::LimitExceeded);
    assert!(lim.to_string().contains("512 source blocks per operation"));
    assert!(lim.to_string().contains("513"));

    let lim_mib = IoError::LimitExceeded {
        what: "decoded blocks per operation",
        limit: 256 * 1024 * 1024,
        actual: 258 * 1024 * 1024,
    };
    assert_eq!(lim_mib.kind(), ErrorKind::LimitExceeded);
    assert!(lim_mib.to_string().contains("256 MiB"));

    // TIFF variants
    assert_eq!(
        IoError::Tiff(TiffError::Corrupt("bad ifd")).kind(),
        ErrorKind::Corrupt
    );
    assert_eq!(
        IoError::Tiff(TiffError::InvalidHeader).kind(),
        ErrorKind::Corrupt
    );
    assert_eq!(
        IoError::Tiff(TiffError::NeedMoreBytes {
            required: 100,
            available: 10
        })
        .kind(),
        ErrorKind::Corrupt
    );
    assert_eq!(
        IoError::Tiff(TiffError::NeedRange {
            offset: 0,
            end: 100
        })
        .kind(),
        ErrorKind::Corrupt
    );
    assert_eq!(
        IoError::Tiff(TiffError::UnsupportedCompression(99)).kind(),
        ErrorKind::Unsupported
    );
    assert_eq!(
        IoError::Tiff(TiffError::UnsupportedPredictor(99)).kind(),
        ErrorKind::Unsupported
    );
    assert_eq!(
        IoError::Tiff(TiffError::UnsupportedSampleFormat {
            format: 4,
            bits: 32
        })
        .kind(),
        ErrorKind::Unsupported
    );
    assert_eq!(
        IoError::Tiff(TiffError::UnsupportedPhotometric {
            code: 8,
            name: "CIELab"
        })
        .kind(),
        ErrorKind::Unsupported
    );
    assert_eq!(
        IoError::Tiff(TiffError::NotTiled).kind(),
        ErrorKind::Unsupported
    );
    assert_eq!(
        IoError::Tiff(TiffError::MissingGeoTransform).kind(),
        ErrorKind::Unsupported
    );
    assert_eq!(
        IoError::Tiff(TiffError::UnsupportedGcpGeoreferencing(4)).kind(),
        ErrorKind::Unsupported
    );
    assert_eq!(
        IoError::Tiff(TiffError::TileOutOfRange {
            tx: 10,
            ty: 0,
            band: 0,
            tiles_across: 4,
            tiles_down: 4,
            bands: 1,
        })
        .kind(),
        ErrorKind::OutOfBounds
    );
    assert_eq!(
        IoError::Tiff(TiffError::Codec(CodecError::OutputLimitExceeded {
            limit: 64
        }))
        .kind(),
        ErrorKind::LimitExceeded
    );
    assert_eq!(
        IoError::Tiff(TiffError::Codec(CodecError::Unsupported("j2k".into()))).kind(),
        ErrorKind::Unsupported
    );
    assert_eq!(
        IoError::Tiff(TiffError::Codec(CodecError::Webp)).kind(),
        ErrorKind::Corrupt
    );

    // Codec variants
    assert_eq!(
        IoError::Codec(CodecError::Unsupported("lerc".into())).kind(),
        ErrorKind::Unsupported
    );
    assert_eq!(
        IoError::Codec(CodecError::OutputLimitExceeded { limit: 128 }).kind(),
        ErrorKind::LimitExceeded
    );
    assert_eq!(
        IoError::Codec(CodecError::Deflate("bad stream".into())).kind(),
        ErrorKind::Corrupt
    );

    // Input / Forbidden / Unsupported / Shared
    assert_eq!(
        IoError::InvalidUri("ftp://x".into()).kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        IoError::InvalidZone("bad".into()).kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        IoError::Forbidden("https://evil".into()).kind(),
        ErrorKind::Forbidden
    );
    assert_eq!(
        IoError::Unsupported("feature".into()).kind(),
        ErrorKind::Unsupported
    );
    assert_eq!(
        IoError::Shared(Arc::new(IoError::LimitExceeded {
            what: "compressed tile bytes",
            limit: 64 * 1024 * 1024,
            actual: 65 * 1024 * 1024,
        }))
        .kind(),
        ErrorKind::LimitExceeded
    );
}

#[test]
fn root_and_is_fatal_unwrap_shared_and_distinguish_forbidden() {
    let leaf = IoError::Forbidden("https://denied.example/a.tif".into());
    let wrapped = IoError::Shared(Arc::new(IoError::Shared(Arc::new(leaf))));
    assert!(matches!(wrapped.root(), IoError::Forbidden(_)));
    assert!(wrapped.is_fatal());

    // Upstream 403 / filesystem PermissionDenied have ErrorKind::Forbidden but are NOT fatal
    // allowlist refusals.
    let http_403 = IoError::HttpStatus {
        status: 403,
        url: "https://example.com/private.tif".into(),
    };
    assert_eq!(http_403.kind(), ErrorKind::Forbidden);
    assert!(!http_403.is_fatal());

    let fs_denied = IoError::Fs(std::io::Error::new(
        std::io::ErrorKind::PermissionDenied,
        "eacces",
    ));
    assert_eq!(fs_denied.kind(), ErrorKind::Forbidden);
    assert!(!fs_denied.is_fatal());
}

#[test]
fn format_limit_exceeded_handles_zero_and_non_mib_boundaries() {
    let zero = IoError::LimitExceeded {
        what: "items",
        limit: 0,
        actual: 1,
    };
    assert_eq!(zero.to_string(), "limit exceeded: 1 > 0 items");

    let exact_mib = IoError::LimitExceeded {
        what: "bytes",
        limit: 1024 * 1024,
        actual: 2 * 1024 * 1024,
    };
    assert_eq!(
        exact_mib.to_string(),
        "limit exceeded: 2097152 > 1 MiB (1048576 bytes) bytes"
    );

    let non_mib = IoError::LimitExceeded {
        what: "bytes",
        limit: 1024 * 1024 + 1,
        actual: 2 * 1024 * 1024,
    };
    assert_eq!(
        non_mib.to_string(),
        "limit exceeded: 2097152 > 1048577 bytes"
    );
}

#[test]
fn format_error_chain_deduplicates_and_skips_empty_sources() {
    #[derive(Debug)]
    struct ChainErr {
        msg: &'static str,
        src: Option<Box<ChainErr>>,
    }
    impl std::fmt::Display for ChainErr {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str(self.msg)
        }
    }
    impl std::error::Error for ChainErr {
        fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
            self.src
                .as_deref()
                .map(|e| e as &(dyn std::error::Error + 'static))
        }
    }

    let err = ChainErr {
        msg: "outer: inner-sub",
        src: Some(Box::new(ChainErr {
            msg: "inner-sub", // already contained in prev -> skipped
            src: Some(Box::new(ChainErr {
                msg: "", // empty -> skipped
                src: Some(Box::new(ChainErr {
                    msg: "tls handshake failed",
                    src: Some(Box::new(ChainErr {
                        msg: "tls handshake failed", // exact duplicate -> skipped
                        src: Some(Box::new(ChainErr {
                            msg: "UnknownIssuer",
                            src: None,
                        })),
                    })),
                })),
            })),
        })),
    };
    assert_eq!(
        format_error_chain(&err),
        "outer: inner-sub: tls handshake failed: UnknownIssuer"
    );
}

#[test]
fn redact_http_url_handles_edge_cases() {
    assert_eq!(
        redact_http_url("https://user:p@ss@host.example.com:8443/a/b?k=v#h"),
        "https://host.example.com:8443/a/b"
    );
    assert_eq!(
        redact_http_url("https://user:pass@host.example.com"),
        "https://host.example.com"
    );
    assert_eq!(
        redact_http_url("https://host.example.com/path#only-frag"),
        "https://host.example.com/path"
    );
    assert_eq!(
        redact_http_url("/local/path/file.tif"),
        "/local/path/file.tif"
    );
}

#[test]
fn parse_content_range_total_and_validate_headers_edge_cases() {
    assert_eq!(parse_content_range_total_str("bytes 0-99/1000"), Some(1000));
    assert_eq!(
        parse_content_range_total_str("  BYTES 10-19/ 20  "),
        Some(20)
    );
    assert_eq!(parse_content_range_total_str("bytes 0-99/*"), None);
    assert_eq!(parse_content_range_total_str("bytes */1000"), Some(1000));
    assert_eq!(parse_content_range_total_str("items 0-9/10"), None);
    assert_eq!(parse_content_range_total_str("bytes 0-9"), None);
    assert_eq!(parse_content_range_total_str("bytes 0-9/notanumber"), None);
    assert_eq!(parse_content_range_total_str(""), None);

    // validate_content_range_headers edge cases
    assert!(validate_content_range_headers(
        None,
        Some("  bytes   128 - 255/1024 "),
        128
    ));
    assert!(!validate_content_range_headers(
        None,
        Some("bytes */1024"),
        0
    ));
    assert!(!validate_content_range_headers(
        None,
        Some("bytes abc-255/1024"),
        0
    ));
    assert!(!validate_content_range_headers(
        Some("  MULTIPART/BYTERANGES; boundary=xyz"),
        Some("bytes 0-10/100"),
        0
    ));
}

#[test]
fn remote_validator_check_response_fails_closed_when_validator_disappears() {
    let mk_resp = |etag: Option<&str>, lm: Option<&str>| RangeResponse {
        bytes: Bytes::new(),
        etag: etag.map(String::from),
        last_modified: lm.map(String::from),
        total_size: Some(100),
    };

    // ETag pinned -> missing ETag on follow-up fails closed with SourceChanged.
    let v_etag = RemoteValidator {
        etag: Some("\"v1\"".into()),
        last_modified: None,
    };
    assert!(
        v_etag
            .check_response("https://ex/a", &mk_resp(Some("\"v1\""), None))
            .is_ok()
    );
    assert!(matches!(
        v_etag.check_response("https://ex/a", &mk_resp(None, None)),
        Err(IoError::SourceChanged { .. })
    ));
    assert!(matches!(
        v_etag.check_response("https://ex/a", &mk_resp(Some("\"v2\""), None)),
        Err(IoError::SourceChanged { .. })
    ));

    // Last-Modified only pinned -> missing Last-Modified fails closed.
    let v_lm = RemoteValidator {
        etag: None,
        last_modified: Some("Mon, 01 Jan 2025 00:00:00 GMT".into()),
    };
    assert!(
        v_lm.check_response(
            "https://ex/a",
            &mk_resp(None, Some("Mon, 01 Jan 2025 00:00:00 GMT"))
        )
        .is_ok()
    );
    assert!(matches!(
        v_lm.check_response("https://ex/a", &mk_resp(None, None)),
        Err(IoError::SourceChanged { .. })
    ));

    // Both pinned -> matching ETag still passes even if Last-Modified omitted,
    // but missing ETag fails closed.
    let v_both = RemoteValidator {
        etag: Some("\"v1\"".into()),
        last_modified: Some("Mon, 01 Jan 2025 00:00:00 GMT".into()),
    };
    assert!(
        v_both
            .check_response("https://ex/a", &mk_resp(Some("\"v1\""), None))
            .is_ok()
    );
    assert!(matches!(
        v_both.check_response(
            "https://ex/a",
            &mk_resp(None, Some("Mon, 01 Jan 2025 00:00:00 GMT"))
        ),
        Err(IoError::SourceChanged { .. })
    ));

    // When If-Match was sent (strong ETag) and origin returned 206 without echoing ETag,
    // do not spuriously fail; an echoed mismatching ETag still fails.
    assert!(
        v_etag
            .check_response_with_if_match("https://ex/a", &mk_resp(None, None), true)
            .is_ok()
    );
    assert!(matches!(
        v_etag.check_response_with_if_match("https://ex/a", &mk_resp(Some("\"v2\""), None), true),
        Err(IoError::SourceChanged { .. })
    ));

    // Empty-body / 416 response with no validators and unknown total_size does not fail.
    let empty_416 = RangeResponse {
        bytes: Bytes::new(),
        etag: None,
        last_modified: None,
        total_size: None,
    };
    assert!(v_etag.check_response("https://ex/a", &empty_416).is_ok());
}

#[test]
fn redact_urls_in_text_handles_plain_single_multi_and_delimiters() {
    assert_eq!(
        redact_urls_in_text("plain error without urls"),
        "plain error without urls"
    );
    let raw = "failed reading \"https://ak:sk@cdn.example/a.zarr?sig=123#top\" and (s3+https://u:p@bucket.example/b.zarr?token=xyz), <http://host.example/c?k=v>";
    assert_eq!(
        redact_urls_in_text(raw),
        "failed reading \"https://cdn.example/a.zarr\" and (s3+https://bucket.example/b.zarr), <http://host.example/c>"
    );
}
