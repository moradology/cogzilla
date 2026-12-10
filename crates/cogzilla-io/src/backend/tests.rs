use super::{redact_http_url, validate_content_range_headers};

#[test]
fn redact_http_url_strips_credentials_query_and_fragment() {
    assert_eq!(
        redact_http_url("https://user:secret@example.com/a/b.tif?X-Amz-Signature=deadbeef#frag"),
        "https://example.com/a/b.tif"
    );
    assert_eq!(
        redact_http_url("https://example.com/cog.tif?sig=123"),
        "https://example.com/cog.tif"
    );
    assert_eq!(
        redact_http_url("https://example.com/cog.tif"),
        "https://example.com/cog.tif"
    );
}

#[test]
fn content_range_validation_rejects_mismatched_start_and_multipart() {
    assert!(validate_content_range_headers(
        None,
        Some("bytes 4096-8191/65536"),
        4096
    ));
    assert!(validate_content_range_headers(
        Some("image/tiff"),
        Some("BYTES 0-1023/*"),
        0
    ));
    assert!(validate_content_range_headers(
        Some("image/tiff"),
        None,
        4096
    ));
    assert!(!validate_content_range_headers(
        None,
        Some("bytes 0-4095/65536"),
        4096
    ));
    assert!(!validate_content_range_headers(
        None,
        Some("items 4096-8191/65536"),
        4096
    ));
    assert!(!validate_content_range_headers(
        Some("multipart/byteranges; boundary=abc"),
        None,
        4096
    ));
}

#[test]
fn io_error_is_fatal_identifies_forbidden_through_shared_wrappers() {
    use super::IoError;
    use std::sync::Arc;

    let direct = IoError::Forbidden("https://evil.example/a.tif".into());
    assert!(direct.is_fatal());
    let wrapped = IoError::Shared(Arc::new(IoError::Shared(Arc::new(direct))));
    assert!(wrapped.is_fatal());

    assert!(
        !IoError::HttpStatus {
            status: 404,
            url: "https://ok.example/missing.tif".into(),
        }
        .is_fatal()
    );
    assert!(!IoError::InvalidUri("ftp://example/a.tif".into()).is_fatal());
    assert!(!IoError::Fs(std::io::Error::new(std::io::ErrorKind::NotFound, "nope")).is_fatal());
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[tokio::test]
async fn fetch_suffix_with_size_handles_206_200_416_and_404() {
    use crate::test_http::{MockHttpServer, MockResponse};

    let server = MockHttpServer::spawn(|req| match req.path.as_str() {
        "/partial" => {
            assert_eq!(req.header("range"), Some("bytes=-4"));
            MockResponse::partial("6789", 6, 9, 10)
        }
        "/full200" => MockResponse::ok("ABCD"),
        "/unsatisfiable" => MockResponse::status(416, "").header("Content-Range", "bytes */10"),
        _ => MockResponse::status(404, ""),
    })
    .await;
    let addr = server.addr();

    let store = crate::CogStore::new(1024 * 1024);
    let (b206, sz206) = store
        .fetch_uri_suffix_with_size(&format!("http://{addr}/partial"), 4)
        .await
        .unwrap()
        .expect("206 suffix should return (bytes, total_size)");
    assert_eq!(&b206[..], b"6789");
    assert_eq!(sz206, 10);

    let (b200, sz200) = store
        .fetch_uri_suffix_with_size(&format!("http://{addr}/full200"), 4)
        .await
        .unwrap()
        .expect("200 within cap should return (bytes, total_size)");
    assert_eq!(&b200[..], b"ABCD");
    assert_eq!(sz200, 4);

    let r416 = store
        .fetch_uri_suffix_with_size(&format!("http://{addr}/unsatisfiable"), 4)
        .await
        .unwrap();
    assert!(r416.is_none(), "416 should signal transparent fallback");

    let r404 = store
        .fetch_uri_suffix_with_size(&format!("http://{addr}/missing"), 4)
        .await;
    assert!(matches!(
        r404,
        Err(super::IoError::HttpStatus { status: 404, .. })
    ));

    assert_eq!(server.hits(), 4);
}

#[test]
fn coalesce_ranges_handles_boundaries_overlaps_and_saturation() {
    use super::{TileByteReq, coalesce_ranges};

    assert!(coalesce_ranges(Vec::new(), 64, 1024).is_empty());

    // Unsorted input merges at exact gap_threshold and splits at gap_threshold + 1.
    let reqs = vec![
        TileByteReq {
            slot: 2,
            offset: 401,
            len: 50,
        }, // gap 101 > 100 -> splits
        TileByteReq {
            slot: 0,
            offset: 100,
            len: 50,
        }, // [100, 150)
        TileByteReq {
            slot: 1,
            offset: 250,
            len: 50,
        }, // gap 100 == 100 -> merges [100, 300)
    ];
    let spans = coalesce_ranges(reqs, 100, 500);
    assert_eq!(spans.len(), 2);
    assert_eq!((spans[0].start, spans[0].end), (100, 300));
    assert_eq!(
        spans[0].items.iter().map(|i| i.slot).collect::<Vec<_>>(),
        vec![0, 1]
    );
    assert_eq!((spans[1].start, spans[1].end), (401, 451));
    assert_eq!(
        spans[1].items.iter().map(|i| i.slot).collect::<Vec<_>>(),
        vec![2]
    );

    // max_span_bytes boundary: exact limit merges, +1 splits.
    let exact = coalesce_ranges(
        vec![
            TileByteReq {
                slot: 0,
                offset: 0,
                len: 100,
            },
            TileByteReq {
                slot: 1,
                offset: 150,
                len: 50,
            }, // total span = 200
        ],
        100,
        200,
    );
    assert_eq!(exact.len(), 1);
    assert_eq!((exact[0].start, exact[0].end), (0, 200));

    let over = coalesce_ranges(
        vec![
            TileByteReq {
                slot: 0,
                offset: 0,
                len: 100,
            },
            TileByteReq {
                slot: 1,
                offset: 150,
                len: 51,
            }, // total span = 201 > 200
        ],
        100,
        200,
    );
    assert_eq!(over.len(), 2);

    // Fully contained range merges even when parent span exceeds max_span_bytes.
    let contained = coalesce_ranges(
        vec![
            TileByteReq {
                slot: 0,
                offset: 0,
                len: 1000,
            },
            TileByteReq {
                slot: 1,
                offset: 200,
                len: 100,
            },
        ],
        0,
        500,
    );
    assert_eq!(contained.len(), 1);
    assert_eq!((contained[0].start, contained[0].end), (0, 1000));
    assert_eq!(contained[0].items.len(), 2);

    // Saturating arithmetic near u64::MAX must not panic.
    let near_max = coalesce_ranges(
        vec![
            TileByteReq {
                slot: 0,
                offset: u64::MAX - 10,
                len: 100,
            },
            TileByteReq {
                slot: 1,
                offset: u64::MAX - 5,
                len: 20,
            },
        ],
        64,
        1024,
    );
    assert_eq!(near_max.len(), 1);
    assert_eq!(near_max[0].end, u64::MAX);
}

#[test]
fn resolve_local_or_reject_scheme_validates_file_and_unknown_schemes() {
    use super::{IoError, resolve_local_or_reject_scheme};

    assert_eq!(
        resolve_local_or_reject_scheme("/data/a.tif").unwrap(),
        "/data/a.tif"
    );
    assert_eq!(
        resolve_local_or_reject_scheme("relative/a.tif").unwrap(),
        "relative/a.tif"
    );
    assert_eq!(
        resolve_local_or_reject_scheme("file:///data/a.tif").unwrap(),
        "/data/a.tif"
    );
    assert_eq!(
        resolve_local_or_reject_scheme("file://localhost/data/a.tif").unwrap(),
        "/data/a.tif"
    );
    assert_eq!(
        resolve_local_or_reject_scheme("file://localhost").unwrap(),
        "/"
    );

    // Non-local file:// host is rejected.
    assert!(matches!(
        resolve_local_or_reject_scheme("file://other-host/share/a.tif"),
        Err(IoError::InvalidUri(_))
    ));
    // Unsupported RFC 3986 schemes are rejected.
    for uri in [
        "ftp://example.com/a.tif",
        "custom+v1-2.3://host/a.tif",
        "s3://bucket/a.tif",
    ] {
        assert!(
            matches!(
                resolve_local_or_reject_scheme(uri),
                Err(IoError::InvalidUri(_))
            ),
            "expected InvalidUri for {uri}"
        );
    }
    // Paths containing `://` after non-scheme characters are treated as local paths.
    assert_eq!(
        resolve_local_or_reject_scheme("/tmp/dir://weird.tif").unwrap(),
        "/tmp/dir://weird.tif"
    );
    assert_eq!(
        resolve_local_or_reject_scheme("123://not-a-scheme").unwrap(),
        "123://not-a-scheme"
    );
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[test]
fn local_source_pread_exact_and_up_to_handle_eof_and_truncation() {
    use super::{CogSource, IoError};
    use cogzilla_tiff::TiffError;

    let path =
        std::env::temp_dir().join(format!("cogzilla_backend_pread_{}.bin", std::process::id()));
    let data = b"0123456789ABCDEF";
    std::fs::write(&path, data).unwrap();

    let src = CogSource::open_local(&path).unwrap();
    assert!(src.is_local());
    assert_eq!(src.read_local_exact(0, 4).unwrap().unwrap(), b"0123");
    assert_eq!(src.read_local_exact(12, 4).unwrap().unwrap(), b"CDEF");

    // Past EOF returns NeedMoreBytes with exact required/available counts.
    let err = src.read_local_exact(12, 8).unwrap_err();
    assert!(matches!(
        err,
        IoError::Tiff(TiffError::NeedMoreBytes {
            required: 20,
            available: 16
        })
    ));

    // read_local_up_to clamps to EOF and returns empty at/past EOF or zero max_len.
    assert_eq!(src.read_local_up_to(12, 100).unwrap().unwrap(), b"CDEF");
    assert!(src.read_local_up_to(16, 10).unwrap().unwrap().is_empty());
    assert!(src.read_local_up_to(100, 10).unwrap().unwrap().is_empty());
    assert!(src.read_local_up_to(0, 0).unwrap().unwrap().is_empty());

    let _ = std::fs::remove_file(&path);
    assert!(matches!(
        CogSource::open_local(&path),
        Err(IoError::Fs(e)) if e.kind() == std::io::ErrorKind::NotFound
    ));
}
