use super::*;

const URL: &str = "https://example.com/scene.tif";

fn strong_pin() -> RemoteValidator {
    RemoteValidator {
        etag: Some("\"v1\"".to_string()),
        last_modified: Some("Mon, 01 Jan 2024 00:00:00 GMT".to_string()),
    }
}

fn weak_pin() -> RemoteValidator {
    RemoteValidator {
        etag: Some("W/\"v1\"".to_string()),
        last_modified: None,
    }
}

fn lm_only_pin() -> RemoteValidator {
    RemoteValidator {
        etag: None,
        last_modified: Some("Mon, 01 Jan 2024 00:00:00 GMT".to_string()),
    }
}

#[test]
fn retryable_statuses_return_retryable() {
    for status in [429, 500, 502, 503, 504] {
        let spec = ReadSpec {
            url_redacted: URL,
            shape: ReadShape::From(0),
            pin: PinPolicy::IfMatchWhenStrong(None),
            max_full_response_len: Some(1024),
        };
        let head = ResponseHead {
            status,
            content_length: None,
            content_type: None,
            content_range: None,
            validators: ValidatorHeaders::default(),
        };
        assert_eq!(
            classify_read(&spec, &head).unwrap(),
            ReadDecision::Retryable
        );
    }
}

#[test]
fn status_412_depends_on_pin_presence() {
    let pin = strong_pin();
    let head = ResponseHead {
        status: 412,
        content_length: Some(0),
        content_type: None,
        content_range: None,
        validators: ValidatorHeaders::default(),
    };
    let pinned_spec = ReadSpec {
        url_redacted: URL,
        shape: ReadShape::From(0),
        pin: PinPolicy::IfMatchWhenStrong(Some(&pin)),
        max_full_response_len: None,
    };
    assert!(matches!(
        classify_read(&pinned_spec, &head),
        Err(IoError::SourceChanged { url }) if url == URL
    ));

    let unpinned_spec = ReadSpec {
        pin: PinPolicy::VerifyEcho(None),
        ..pinned_spec
    };
    assert!(matches!(
        classify_read(&unpinned_spec, &head),
        Err(IoError::HttpStatus { status: 412, url }) if url == URL
    ));
}

#[test]
fn status_416_unpinned_and_matching_pin_return_unsatisfiable() {
    let pin = strong_pin();
    let unpinned = ReadSpec {
        url_redacted: URL,
        shape: ReadShape::From(4096),
        pin: PinPolicy::IfMatchWhenStrong(None),
        max_full_response_len: None,
    };
    let bare_416 = ResponseHead {
        status: 416,
        content_length: Some(0),
        content_type: None,
        content_range: Some("bytes */1024"),
        validators: ValidatorHeaders::default(),
    };
    assert_eq!(
        classify_read(&unpinned, &bare_416).unwrap(),
        ReadDecision::Unsatisfiable
    );

    let matching_416 = ResponseHead {
        validators: ValidatorHeaders {
            etag: Some("\"v1\""),
            last_modified: Some("Mon, 01 Jan 2024 00:00:00 GMT"),
        },
        ..bare_416
    };
    for pin_policy in [
        PinPolicy::IfMatchWhenStrong(Some(&pin)),
        PinPolicy::VerifyEcho(Some(&pin)),
    ] {
        let spec = ReadSpec {
            pin: pin_policy,
            ..unpinned
        };
        assert_eq!(
            classify_read(&spec, &matching_416).unwrap(),
            ReadDecision::Unsatisfiable
        );
    }
}

#[test]
fn status_416_with_changed_or_missing_validator_surfaces_source_changed() {
    let pin = strong_pin();
    let weak = weak_pin();
    let lm_only = lm_only_pin();
    let changed_416 = ResponseHead {
        status: 416,
        content_length: Some(0),
        content_type: None,
        content_range: Some("bytes */128"),
        validators: ValidatorHeaders {
            etag: Some("\"v2\""),
            last_modified: Some("Mon, 01 Jan 2024 00:00:00 GMT"),
        },
    };
    let missing_416 = ResponseHead {
        validators: ValidatorHeaders::default(),
        ..changed_416
    };
    let base_spec = ReadSpec {
        url_redacted: URL,
        shape: ReadShape::From(4096),
        pin: PinPolicy::IfMatchWhenStrong(Some(&pin)),
        max_full_response_len: None,
    };

    // Changed ETag always surfaces SourceChanged regardless of pin policy.
    for pin_policy in [
        PinPolicy::IfMatchWhenStrong(Some(&pin)),
        PinPolicy::VerifyEcho(Some(&pin)),
    ] {
        let spec = ReadSpec {
            pin: pin_policy,
            ..base_spec
        };
        assert!(matches!(
            classify_read(&spec, &changed_416),
            Err(IoError::SourceChanged { .. })
        ));
    }

    // IfMatchWhenStrong with strong ETag sent If-Match: a bare 416 without echoed ETag
    // (e.g. S3 on a truncated object) returns Unsatisfiable instead of SourceChanged.
    assert_eq!(
        classify_read(&base_spec, &missing_416).unwrap(),
        ReadDecision::Unsatisfiable
    );

    // VerifyEcho (no If-Match sent) and weak/LM-only pins fail closed on a bare 416.
    for pin_policy in [
        PinPolicy::VerifyEcho(Some(&pin)),
        PinPolicy::IfMatchWhenStrong(Some(&weak)),
        PinPolicy::IfMatchWhenStrong(Some(&lm_only)),
    ] {
        let spec = ReadSpec {
            pin: pin_policy,
            ..base_spec
        };
        assert!(matches!(
            classify_read(&spec, &missing_416),
            Err(IoError::SourceChanged { .. })
        ));
    }
}

#[test]
fn pin_check_runs_before_shape_check_on_200_and_206() {
    let pin = strong_pin();
    // 200 OK on non-zero start WITH stale ETag -> SourceChanged (not RangeNotSupported).
    let spec = ReadSpec {
        url_redacted: URL,
        shape: ReadShape::From(4096),
        pin: PinPolicy::IfMatchWhenStrong(Some(&pin)),
        max_full_response_len: Some(1024),
    };
    let stale_200 = ResponseHead {
        status: 200,
        content_length: Some(8192),
        content_type: None,
        content_range: None,
        validators: ValidatorHeaders {
            etag: Some("\"v2\""),
            last_modified: None,
        },
    };
    assert!(matches!(
        classify_read(&spec, &stale_200),
        Err(IoError::SourceChanged { .. })
    ));

    // 206 with misaligned Content-Range AND stale ETag -> SourceChanged (not RangeNotSupported).
    let stale_206 = ResponseHead {
        status: 206,
        content_length: Some(1024),
        content_type: Some("multipart/byteranges; boundary=abc"),
        content_range: Some("bytes 0-1023/8192"),
        validators: ValidatorHeaders {
            etag: Some("\"v2\""),
            last_modified: None,
        },
    };
    assert!(matches!(
        classify_read(&spec, &stale_206),
        Err(IoError::SourceChanged { .. })
    ));
}

#[test]
fn pin_policies_handle_missing_echo_on_206_differently() {
    let strong = strong_pin();
    let weak = weak_pin();
    let lm_only = lm_only_pin();
    let no_echo_206 = ResponseHead {
        status: 206,
        content_length: Some(512),
        content_type: Some("image/tiff"),
        content_range: Some("bytes 0-511/4096"),
        validators: ValidatorHeaders::default(),
    };

    // IfMatchWhenStrong + strong ETag: If-Match was sent, so omitted echo is allowed.
    let spec_if_match = ReadSpec {
        url_redacted: URL,
        shape: ReadShape::From(0),
        pin: PinPolicy::IfMatchWhenStrong(Some(&strong)),
        max_full_response_len: None,
    };
    assert_eq!(
        classify_read(&spec_if_match, &no_echo_206).unwrap(),
        ReadDecision::Partial { total: Some(4096) }
    );

    // VerifyEcho + strong ETag: no If-Match sent -> missing echo fails closed.
    let spec_verify_echo = ReadSpec {
        pin: PinPolicy::VerifyEcho(Some(&strong)),
        ..spec_if_match
    };
    assert!(matches!(
        classify_read(&spec_verify_echo, &no_echo_206),
        Err(IoError::SourceChanged { .. })
    ));

    // IfMatchWhenStrong + weak ETag or LM-only: If-Match NOT sent -> missing echo fails closed.
    for pin in [&weak, &lm_only] {
        let spec = ReadSpec {
            pin: PinPolicy::IfMatchWhenStrong(Some(pin)),
            ..spec_if_match
        };
        assert!(matches!(
            classify_read(&spec, &no_echo_206),
            Err(IoError::SourceChanged { .. })
        ));
    }
}

#[test]
fn status_200_shape_and_length_rules() {
    // Whole allows any length (body cap is enforced by caller as ResponseTooLarge).
    let whole_spec = ReadSpec {
        url_redacted: URL,
        shape: ReadShape::Whole,
        pin: PinPolicy::IfMatchWhenStrong(None),
        max_full_response_len: Some(100),
    };
    let big_200 = ResponseHead {
        status: 200,
        content_length: Some(10_000),
        content_type: None,
        content_range: None,
        validators: ValidatorHeaders::default(),
    };
    assert_eq!(
        classify_read(&whole_spec, &big_200).unwrap(),
        ReadDecision::Full
    );

    // From(0) with CL <= limit -> Full; CL > limit -> RangeNotSupported.
    let from0_spec = ReadSpec {
        shape: ReadShape::From(0),
        max_full_response_len: Some(1024),
        ..whole_spec
    };
    let small_200 = ResponseHead {
        content_length: Some(1024),
        ..big_200
    };
    assert_eq!(
        classify_read(&from0_spec, &small_200).unwrap(),
        ReadDecision::Full
    );
    assert!(matches!(
        classify_read(&from0_spec, &big_200),
        Err(IoError::RangeNotSupported { .. })
    ));

    // From(1) -> always RangeNotSupported on 200.
    let from1_spec = ReadSpec {
        shape: ReadShape::From(1),
        ..from0_spec
    };
    assert!(matches!(
        classify_read(&from1_spec, &small_200),
        Err(IoError::RangeNotSupported { .. })
    ));

    // Suffix: CL <= limit -> Full; CL > limit -> RangeNotSupported.
    let suffix_spec = ReadSpec {
        shape: ReadShape::Suffix,
        max_full_response_len: Some(1024),
        ..whole_spec
    };
    assert_eq!(
        classify_read(&suffix_spec, &small_200).unwrap(),
        ReadDecision::Full
    );
    assert!(matches!(
        classify_read(&suffix_spec, &big_200),
        Err(IoError::RangeNotSupported { .. })
    ));
}

#[test]
fn status_206_validates_content_range_and_rejects_multipart() {
    let from_spec = ReadSpec {
        url_redacted: URL,
        shape: ReadShape::From(1024),
        pin: PinPolicy::VerifyEcho(None),
        max_full_response_len: None,
    };
    let ok_206 = ResponseHead {
        status: 206,
        content_length: Some(512),
        content_type: Some("application/octet-stream"),
        content_range: Some("bytes 1024-1535/8192"),
        validators: ValidatorHeaders::default(),
    };
    assert_eq!(
        classify_read(&from_spec, &ok_206).unwrap(),
        ReadDecision::Partial { total: Some(8192) }
    );

    let unknown_total_206 = ResponseHead {
        content_range: Some("bytes 1024-1535/*"),
        ..ok_206
    };
    assert_eq!(
        classify_read(&from_spec, &unknown_total_206).unwrap(),
        ReadDecision::Partial { total: None }
    );

    let wrong_start_206 = ResponseHead {
        content_range: Some("bytes 0-511/8192"),
        ..ok_206
    };
    assert!(matches!(
        classify_read(&from_spec, &wrong_start_206),
        Err(IoError::RangeNotSupported { .. })
    ));

    let multipart_206 = ResponseHead {
        content_type: Some("  MULTIPART/BYTERANGES; boundary=xyz"),
        ..ok_206
    };
    assert!(matches!(
        classify_read(&from_spec, &multipart_206),
        Err(IoError::RangeNotSupported { .. })
    ));

    let suffix_spec = ReadSpec {
        shape: ReadShape::Suffix,
        ..from_spec
    };
    let eof_206 = ResponseHead {
        content_range: Some("bytes 7680-8191/8192"),
        ..ok_206
    };
    assert_eq!(
        classify_read(&suffix_spec, &eof_206).unwrap(),
        ReadDecision::Partial { total: Some(8192) }
    );
    // Interior interval (end + 1 != total) must be rejected for suffix reads.
    assert!(matches!(
        classify_read(&suffix_spec, &ok_206),
        Err(IoError::RangeNotSupported { .. })
    ));
    assert!(matches!(
        classify_read(&suffix_spec, &multipart_206),
        Err(IoError::RangeNotSupported { .. })
    ));
}

#[test]
fn parse_range_header_shape_handles_mixed_case_and_unparseable_ranges() {
    assert_eq!(parse_range_header_shape(None), ReadShape::Whole);
    assert_eq!(
        parse_range_header_shape(Some("Bytes=5-9")),
        ReadShape::From(5)
    );
    assert_eq!(
        parse_range_header_shape(Some("  BYTES=-64  ")),
        ReadShape::Suffix
    );
    assert_eq!(
        parse_range_header_shape(Some("items=0-9")),
        ReadShape::UnsupportedRange
    );
    assert_eq!(
        parse_range_header_shape(Some("bytes=0-1, 2-3")),
        ReadShape::UnsupportedRange
    );
    assert_eq!(
        parse_range_header_shape(Some("bytes=abc-9")),
        ReadShape::UnsupportedRange
    );
    assert_eq!(
        parse_range_header_shape(Some("bytes=100-")),
        ReadShape::From(100)
    );
    assert_eq!(
        parse_range_header_shape(Some("bytes=0-1023")),
        ReadShape::From(0)
    );
    assert_eq!(
        parse_range_header_shape(Some("bytes=100")),
        ReadShape::UnsupportedRange
    );
    assert_eq!(
        parse_range_header_shape(Some("")),
        ReadShape::UnsupportedRange
    );

    let unsup_spec = ReadSpec {
        url_redacted: URL,
        shape: ReadShape::UnsupportedRange,
        pin: PinPolicy::IfMatchWhenStrong(None),
        max_full_response_len: Some(1024),
    };
    let head_200 = ResponseHead {
        status: 200,
        content_length: Some(16),
        content_type: None,
        content_range: None,
        validators: ValidatorHeaders::default(),
    };
    assert!(matches!(
        classify_read(&unsup_spec, &head_200),
        Err(IoError::RangeNotSupported { .. })
    ));
}

#[test]
fn zero_length_response_never_bypasses_verify_echo() {
    let pin = strong_pin();
    let zero_200 = ResponseHead {
        status: 200,
        content_length: Some(0),
        content_type: None,
        content_range: None,
        validators: ValidatorHeaders::default(),
    };
    let verify_spec = ReadSpec {
        url_redacted: URL,
        shape: ReadShape::From(0),
        pin: PinPolicy::VerifyEcho(Some(&pin)),
        max_full_response_len: Some(1024),
    };
    assert!(matches!(
        classify_read(&verify_spec, &zero_200),
        Err(IoError::SourceChanged { .. })
    ));

    // Under IfMatchWhenStrong with a strong ETag, If-Match was enforced by the server.
    let if_match_spec = ReadSpec {
        pin: PinPolicy::IfMatchWhenStrong(Some(&pin)),
        ..verify_spec
    };
    assert_eq!(
        classify_read(&if_match_spec, &zero_200).unwrap(),
        ReadDecision::Full
    );
}

#[test]
fn terminal_error_statuses_return_http_status() {
    let spec = ReadSpec {
        url_redacted: URL,
        shape: ReadShape::Whole,
        pin: PinPolicy::IfMatchWhenStrong(None),
        max_full_response_len: None,
    };
    for status in [400, 401, 403, 404, 405, 501] {
        let head = ResponseHead {
            status,
            content_length: None,
            content_type: None,
            content_range: None,
            validators: ValidatorHeaders::default(),
        };
        assert!(matches!(
            classify_read(&spec, &head),
            Err(IoError::HttpStatus { status: s, url }) if s == status && url == URL
        ));
    }
}

#[test]
fn matches_revalidation_matrix() {
    let both = strong_pin();
    let lm_only = lm_only_pin();
    let empty = RemoteValidator::default();

    // Matching ETag wins even if LM differs.
    assert!(matches_revalidation(
        &both,
        ValidatorHeaders {
            etag: Some(" \"v1\" "),
            last_modified: Some("Tue, 02 Jan 2024 00:00:00 GMT"),
        }
    ));
    // Disagreeing ETag fails even if LM matches (1-second LM granularity).
    assert!(!matches_revalidation(
        &both,
        ValidatorHeaders {
            etag: Some("\"v2\""),
            last_modified: Some("Mon, 01 Jan 2024 00:00:00 GMT"),
        }
    ));
    // Missing echoed ETag when pin has ETag must NOT fall back to 1-second Last-Modified.
    assert!(!matches_revalidation(
        &both,
        ValidatorHeaders {
            etag: Some("   "),
            last_modified: Some("Mon, 01 Jan 2024 00:00:00 GMT"),
        }
    ));
    assert!(!matches_revalidation(
        &both,
        ValidatorHeaders {
            etag: None,
            last_modified: Some("Mon, 01 Jan 2024 00:00:00 GMT"),
        }
    ));
    // LM-only matches exact LM, rejects changed/missing LM.
    assert!(matches_revalidation(
        &lm_only,
        ValidatorHeaders {
            etag: Some("\"v9\""),
            last_modified: Some("Mon, 01 Jan 2024 00:00:00 GMT"),
        }
    ));
    assert!(!matches_revalidation(
        &lm_only,
        ValidatorHeaders {
            etag: None,
            last_modified: Some("Tue, 02 Jan 2024 00:00:00 GMT"),
        }
    ));
    assert!(!matches_revalidation(&lm_only, ValidatorHeaders::default()));
    // Empty pin never matches.
    assert!(!matches_revalidation(
        &empty,
        ValidatorHeaders {
            etag: Some("\"v1\""),
            last_modified: Some("Mon, 01 Jan 2024 00:00:00 GMT"),
        }
    ));
}

#[test]
fn strong_etag_rejects_weak_wildcard_lists_and_malformed_3357() {
    let valid_cases = ["\"abc\"", "  \"v1-23\"  ", "\"\"", "\"a,b\""];
    for raw in valid_cases {
        let v = RemoteValidator {
            etag: Some(raw.to_string()),
            last_modified: None,
        };
        assert_eq!(v.strong_etag(), Some(raw.trim()), "expected strong: {raw}");
    }

    let invalid_cases = [
        "",
        "   ",
        "*",
        "abc123",
        "W/\"v1\"",
        "w/\"v1\"",
        "\"v1\", \"v2\"",
        "\"v1\",\"v2\"",
        "\"unterminated",
        "unopened\"",
        "\"inner\"quote\"",
        "\"has space\"",
        "\"ctrl\r\n\"",
    ];
    for raw in invalid_cases {
        let v = RemoteValidator {
            etag: Some(raw.to_string()),
            last_modified: None,
        };
        assert_eq!(
            v.strong_etag(),
            None,
            "expected non-strong ETag to be rejected: {raw:?}"
        );
    }
}

#[test]
fn span_protocol_206_unknown_total_short_eof_fails_tail_and_gates_terminal_slice_3357() {
    let head = ResponseHead {
        status: 206,
        content_length: None,
        content_type: Some("application/octet-stream"),
        content_range: Some("bytes 0-7/*"),
        validators: ValidatorHeaders::default(),
    };
    let spec = ReadSpec {
        url_redacted: URL,
        shape: ReadShape::From(0),
        pin: PinPolicy::IfMatchWhenStrong(None),
        max_full_response_len: Some(64),
    };
    let decision = classify_read(&spec, &head).unwrap();
    assert_eq!(decision, ReadDecision::Partial { total: None });

    let extent = resolve_span_extent(decision, &head, 0, 8, 64, URL).unwrap();
    assert_eq!(
        extent,
        SpanExtent::Partial {
            start: 0,
            end_exclusive: 8,
            total: None,
        }
    );

    // Case 1: 4-byte chunk ("abcd") then clean EOF -> [0,4) may publish early, [4,8) fails framing.
    let mut proto = SpanProtocol::new(0, None);
    proto.on_headers(extent);
    proto.on_chunk(4, URL).unwrap();
    assert!(proto.can_publish_slice(0, 4));
    assert!(!proto.can_publish_slice(4, 4));
    proto.mark_prefix_delivered();
    assert_eq!(proto.history(), PublishHistory::PrefixDelivered);
    let err = proto.on_eof(URL).unwrap_err();
    assert!(matches!(err, IoError::Transport(ref s) if s.contains("expected 8 bytes, received 4")));
    assert!(proto.is_closed());

    // Case 2: full 8-byte chunk ("abcdefgh") -> [0,4) publishes early, [4,8) waits for verified EOF!
    let mut proto_full = SpanProtocol::new(0, None);
    proto_full.on_headers(extent);
    proto_full.on_chunk(8, URL).unwrap();
    assert!(proto_full.can_publish_slice(0, 4));
    assert!(
        !proto_full.can_publish_slice(4, 4),
        "terminal slice must wait for verified EOF before delivery/caching"
    );
    let eof = proto_full.on_eof(URL).unwrap();
    assert_eq!(
        eof,
        EofOutcome {
            verified_end: 8,
            total_size: None,
            allow_short_eof: false,
        }
    );
}

#[test]
fn span_protocol_opaque_probe_and_bounded_200_3357() {
    // CORS-hidden 206 (no Content-Range, no Content-Length): waits for clean EOF, allows short EOF.
    let opaque_head = ResponseHead {
        status: 206,
        content_length: None,
        content_type: Some("application/octet-stream"),
        content_range: None,
        validators: ValidatorHeaders::default(),
    };
    let opaque_extent = resolve_span_extent(
        ReadDecision::Partial { total: None },
        &opaque_head,
        0,
        8,
        64,
        URL,
    )
    .unwrap();
    assert_eq!(
        opaque_extent,
        SpanExtent::OpaqueProbe {
            start: 0,
            limit: 8,
            content_length: None,
        }
    );
    let mut proto = SpanProtocol::new(0, None);
    proto.on_headers(opaque_extent);
    proto.on_chunk(4, URL).unwrap();
    assert!(!proto.can_publish_slice(0, 4));
    let eof = proto.on_eof(URL).unwrap();
    assert_eq!(
        eof,
        EofOutcome {
            verified_end: 4,
            total_size: None,
            allow_short_eof: true,
        }
    );

    // CORS-hidden 206 with visible Content-Length: 4 on an 8-byte probe -> valid EOF-clipped response.
    let opaque_cl_head = ResponseHead {
        status: 206,
        content_length: Some(4),
        content_type: Some("application/octet-stream"),
        content_range: None,
        validators: ValidatorHeaders::default(),
    };
    let opaque_cl_extent = resolve_span_extent(
        ReadDecision::Partial { total: None },
        &opaque_cl_head,
        0,
        8,
        64,
        URL,
    )
    .unwrap();
    let mut proto_cl = SpanProtocol::new(0, None);
    proto_cl.on_headers(opaque_cl_extent);
    proto_cl.on_chunk(4, URL).unwrap();
    assert_eq!(
        proto_cl.on_eof(URL).unwrap(),
        EofOutcome {
            verified_end: 4,
            total_size: None,
            allow_short_eof: true,
        }
    );

    // Valid bounded 200 OK at offset 0: consumed in 1 fetch, enforces limit.
    let ok_head = ResponseHead {
        status: 200,
        content_length: Some(8),
        content_type: Some("application/octet-stream"),
        content_range: None,
        validators: ValidatorHeaders::default(),
    };
    let full_extent = resolve_span_extent(ReadDecision::Full, &ok_head, 0, 8, 16, URL).unwrap();
    let mut proto200 = SpanProtocol::new(0, None);
    proto200.on_headers(full_extent);
    proto200.on_chunk(8, URL).unwrap();
    assert!(proto200.can_publish_slice(0, 4));
    assert!(!proto200.can_publish_slice(4, 4));
    let eof200 = proto200.on_eof(URL).unwrap();
    assert_eq!(
        eof200,
        EofOutcome {
            verified_end: 8,
            total_size: Some(8),
            allow_short_eof: true,
        }
    );
}

#[test]
fn span_protocol_sticky_publish_history_across_retries_3357() {
    let extent = SpanExtent::Partial {
        start: 0,
        end_exclusive: 16,
        total: Some(16),
    };

    // Unpinned / weak / list ETags refuse retry once a prefix was delivered.
    for val in [
        None,
        Some(RemoteValidator {
            etag: Some("W/\"v1\"".into()),
            last_modified: None,
        }),
        Some(RemoteValidator {
            etag: Some("\"v1\", \"v2\"".into()),
            last_modified: None,
        }),
    ] {
        let mut p = SpanProtocol::new(0, val.as_ref());
        p.on_headers(extent);
        assert!(p.begin_retry(), "unpublished retry should be allowed");
        p.on_headers(extent);
        p.on_chunk(4, URL).unwrap();
        p.mark_prefix_delivered();
        assert!(
            !p.begin_retry(),
            "post-publish retry without single strong ETag must be rejected"
        );
    }

    // Single strong ETag allows retry while keeping PublishHistory::PrefixDelivered sticky.
    let strong = strong_pin();
    let mut p = SpanProtocol::new(0, Some(&strong));
    p.on_headers(extent);
    p.on_chunk(4, URL).unwrap();
    p.mark_prefix_delivered();
    assert!(p.begin_retry());
    assert_eq!(
        p.phase(),
        SpanPhase::Retrying {
            history: PublishHistory::PrefixDelivered
        }
    );
    p.on_headers(extent);
    assert_eq!(p.history(), PublishHistory::PrefixDelivered);
}
