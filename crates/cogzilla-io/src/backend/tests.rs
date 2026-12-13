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

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[test]
fn local_read_exact_into_and_with_local_exact_reuse_scratch_without_zero_fill_or_pinning() {
    use super::{
        CogSource, IoError, IoMetrics, LOCAL_READ_SCRATCH, LOCAL_SCRATCH_MAX_RETAINED_BYTES,
        LocalScratch, local_scratch_snapshot,
    };
    use cogzilla_tiff::TiffError;
    use std::sync::Arc;

    // Run on a dedicated thread so TLS scratch starts empty and isolated from sibling tests.
    std::thread::spawn(|| {
        let path = std::env::temp_dir().join(format!(
            "cogzilla_backend_scratch_{}.bin",
            std::process::id()
        ));
        let total_len = LOCAL_SCRATCH_MAX_RETAINED_BYTES + 8192;
        let payload: Vec<u8> = (0..total_len)
            .map(|i| ((i * 31 + 7) & 0xFF) as u8)
            .collect();
        std::fs::write(&path, &payload).unwrap();

        let src = CogSource::open_local(&path).unwrap();

        // 1. `read_local_exact_into` fills caller buffer directly with exact EOF error parity.
        let mut dst = [0xAAu8; 16];
        assert!(src.read_local_exact_into(100, &mut dst).unwrap());
        assert_eq!(&dst, &payload[100..116]);
        assert!(
            src.read_local_exact_into(total_len as u64 + 99, &mut [])
                .unwrap()
        );
        let err = src
            .read_local_exact_into((total_len - 4) as u64, &mut dst)
            .unwrap_err();
        assert!(matches!(
            err,
            IoError::Tiff(TiffError::NeedMoreBytes { required, available })
                if required == (total_len + 12) as u64 && available == total_len as u64
        ));

        // Remote source returns Ok(false) / Ok(None) without touching buffer or invoking closure.
        let remote = CogSource::open_remote(
            "https://example.invalid/test.tif",
            reqwest::Client::new(),
            None,
            Arc::new(IoMetrics::default()),
        )
        .unwrap();
        let mut untouched = [0x55u8; 8];
        assert!(!remote.read_local_exact_into(0, &mut untouched).unwrap());
        assert_eq!(untouched, [0x55u8; 8]);
        let mut called = false;
        let remote_res: Result<Option<()>, IoError> = remote.with_local_exact(0, 8, |_| {
            called = true;
            Ok(())
        });
        assert!(remote_res.unwrap().is_none());
        assert!(!called);

        // 2. Warm TLS scratch to 64 KiB, then verify steady-state reuse (identical pointer,
        //    zero capacity growth) and zero redundant zero-fill on smaller reads.
        assert_eq!(local_scratch_snapshot().0, 0);
        let warm_len = 64 * 1024u32;
        let warm_ptr: usize = src
            .with_local_exact::<usize, IoError>(0, warm_len, |slice| {
                assert_eq!(slice, &payload[..warm_len as usize]);
                Ok(slice.as_ptr() as usize)
            })
            .unwrap()
            .unwrap();
        let (len_after_warm, cap_after_warm, snap_ptr) = local_scratch_snapshot();
        assert_eq!(len_after_warm, warm_len as usize);
        assert_eq!(cap_after_warm, warm_len as usize);
        assert_eq!(snap_ptr, warm_ptr);

        // Read 128 varying sizes <= 64 KiB; backing pointer and capacity must stay identical.
        for i in 0..128usize {
            let sz = 4096 + (i % 15) * 4096;
            let off = (i * 1024) as u64;
            let ptr: usize = src
                .with_local_exact::<usize, IoError>(off, sz as u32, |slice| {
                    assert_eq!(slice, &payload[off as usize..off as usize + sz]);
                    Ok(slice.as_ptr() as usize)
                })
                .unwrap()
                .unwrap();
            assert_eq!(
                ptr, warm_ptr,
                "scratch reallocated on steady-state read {i}"
            );
        }
        // High-water-mark `len` stayed 64 KiB and tail bytes beyond the last smaller read were
        // NOT cleared/zeroed, proving no redundant memset occurs before pread.
        let tail_sentinel = payload[60 * 1024];
        let small_ptr: usize = src
            .with_local_exact::<usize, IoError>(0, 4096, |slice| {
                assert_eq!(slice, &payload[..4096]);
                Ok(slice.as_ptr() as usize)
            })
            .unwrap()
            .unwrap();
        assert_eq!(small_ptr, warm_ptr);
        LOCAL_READ_SCRATCH.with(|cell| {
            let buf = cell.take();
            assert_eq!(buf.len(), warm_len as usize);
            assert_eq!(buf.capacity(), cap_after_warm);
            // Tail byte from the 64 KiB read is still present (not zero-filled).
            assert_ne!(buf[60 * 1024], 0);
            let _ = tail_sentinel;
            cell.set(buf);
        });

        // 3. Retention cap: exact cap reuses TLS; cap + 1 uses a transient buffer and never
        //    grows or disturbs the retained TLS buffer.
        let cap_len = LOCAL_SCRATCH_MAX_RETAINED_BYTES as u32;
        let cap_ptr1: usize = src
            .with_local_exact::<usize, IoError>(0, cap_len, |slice| {
                assert_eq!(slice, &payload[..cap_len as usize]);
                Ok(slice.as_ptr() as usize)
            })
            .unwrap()
            .unwrap();
        let cap_ptr2: usize = src
            .with_local_exact::<usize, IoError>(128, cap_len, |slice| {
                assert_eq!(slice, &payload[128..128 + cap_len as usize]);
                Ok(slice.as_ptr() as usize)
            })
            .unwrap()
            .unwrap();
        assert_eq!(cap_ptr1, cap_ptr2);
        let (len_at_cap, cap_at_cap, snap_at_cap) = local_scratch_snapshot();
        assert_eq!(len_at_cap, LOCAL_SCRATCH_MAX_RETAINED_BYTES);
        assert_eq!(cap_at_cap, LOCAL_SCRATCH_MAX_RETAINED_BYTES);
        assert_eq!(snap_at_cap, cap_ptr1);

        let over_len = (LOCAL_SCRATCH_MAX_RETAINED_BYTES + 4096) as u32;
        let over_ptr: usize = src
            .with_local_exact::<usize, IoError>(0, over_len, |slice| {
                assert_eq!(slice, &payload[..over_len as usize]);
                Ok(slice.as_ptr() as usize)
            })
            .unwrap()
            .unwrap();
        assert_ne!(
            over_ptr, cap_ptr1,
            "oversized read must use transient buffer"
        );
        assert_eq!(
            local_scratch_snapshot(),
            (len_at_cap, cap_at_cap, snap_at_cap),
            "oversized read must not grow or evict retained TLS scratch"
        );

        // 4. Re-entrancy, zero-length, and truncated EOF error parity.
        let nested_ok: bool = src
            .with_local_exact::<bool, IoError>(0, 1024, |outer| {
                assert_eq!(outer, &payload[..1024]);
                let inner_ptr: usize = src
                    .with_local_exact::<usize, IoError>(1024, 512, |inner| {
                        assert_eq!(inner, &payload[1024..1536]);
                        Ok(inner.as_ptr() as usize)
                    })?
                    .unwrap();
                assert_ne!(inner_ptr, outer.as_ptr() as usize);
                Ok(true)
            })
            .unwrap()
            .unwrap();
        assert!(nested_ok);

        let empty_ok: bool = src
            .with_local_exact::<bool, IoError>(total_len as u64 + 10, 0, |slice| {
                assert!(slice.is_empty());
                Ok(true)
            })
            .unwrap()
            .unwrap();
        assert!(empty_ok);

        let mut eof_cb_called = false;
        let eof_err = src
            .with_local_exact::<(), IoError>((total_len - 8) as u64, 32, |_| {
                eof_cb_called = true;
                Ok(())
            })
            .unwrap_err();
        assert!(!eof_cb_called, "closure must not run on truncated read");
        assert!(matches!(
            eof_err,
            IoError::Tiff(TiffError::NeedMoreBytes { required, available })
                if required == (total_len + 24) as u64 && available == total_len as u64
        ));

        // 5. Power-of-two capacity growth never exceeds `max_retained` for non-power-of-two caps.
        std::thread::spawn(|| {
            let custom_cap = 3000usize;
            {
                let scratch = LocalScratch::acquire(2500, custom_cap);
                assert_eq!(scratch.as_slice().len(), 2500);
            }
            let (len, cap, _) = local_scratch_snapshot();
            assert_eq!(len, 2500);
            assert!(
                cap <= custom_cap,
                "cap {cap} exceeded custom_cap {custom_cap}"
            );
        })
        .join()
        .unwrap();

        let _ = std::fs::remove_file(&path);
    })
    .join()
    .unwrap();
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[test]
fn cog_store_local_sync_and_async_block_reads_reuse_thread_scratch() {
    use super::local_scratch_snapshot;

    std::thread::spawn(|| {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let path = std::env::temp_dir().join(format!(
                "cogzilla_store_local_scratch_{}.tif",
                std::process::id()
            ));
            // 2x2 grid of 128x128 uint8 uncompressed tiles (16 KiB each).
            let tile_px = 128 * 128usize;
            let tiles: Vec<Vec<u8>> = (0..4u8).map(|t| vec![10 + t * 20; tile_px]).collect();
            let tiff = cogzilla_tiff::fixture::RawTiffBuilder::new(256, 256)
                .bps(8)
                .sample_format(1)
                .tiled(128, 128)
                .tiles_bytes(tiles)
                .build();
            std::fs::write(&path, tiff).unwrap();

            // Zero-capacity decoded cache forces every read to hit local pread + decode.
            let store = crate::CogStore::new(0);
            let cog = store.open_uri(&path.to_string_lossy()).await.unwrap();

            assert_eq!(local_scratch_snapshot().0, 0);

            // Single-block sync fast path populates TLS scratch to 16 KiB.
            let b0 = store
                .try_get_blocks_sync(&cog, 0, &[Some(0)])
                .unwrap()
                .expect("single local miss should satisfy sync fast path");
            let first_val = b0[0].as_ref().unwrap().bands[0].data.get_f32(0);
            assert_eq!(first_val, 10.0);
            let (len1, cap1, ptr1) = local_scratch_snapshot();
            assert_eq!(len1, tile_px);
            assert_eq!(cap1, tile_px);

            // Second single-block sync fast path reuses the exact same scratch buffer.
            let b1 = store
                .try_get_blocks_sync(&cog, 0, &[Some(1)])
                .unwrap()
                .expect("single local miss should satisfy sync fast path");
            assert_eq!(b1[0].as_ref().unwrap().bands[0].data.get_f32(0), 30.0);
            assert_eq!(local_scratch_snapshot(), (len1, cap1, ptr1));

            // Multi-block get_blocks on current-thread runtime runs inline and reuses the same scratch.
            let batch = store
                .get_blocks(&cog, 0, &[Some(0), Some(1), Some(2), Some(3)])
                .await
                .unwrap();
            for (i, expected) in [10.0f32, 30.0, 50.0, 70.0].into_iter().enumerate() {
                assert_eq!(
                    batch[i].as_ref().unwrap().bands[0].data.get_f32(0),
                    expected
                );
            }
            assert_eq!(local_scratch_snapshot(), (len1, cap1, ptr1));

            let _ = std::fs::remove_file(&path);
        });
    })
    .join()
    .unwrap();
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[test]
#[ignore = "manual release-mode benchmark; run with --release -- --ignored --nocapture"]
fn bench_local_block_read_throughput() {
    use super::{CogSource, IoError};
    use std::hint::black_box;
    use std::time::Instant;

    fn packbits_encode(src: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(src.len() / 2);
        let mut i = 0;
        while i < src.len() {
            let b = src[i];
            let mut run = 1usize;
            while i + run < src.len() && run < 128 && src[i + run] == b {
                run += 1;
            }
            if run >= 3 {
                out.push((257 - run) as u8);
                out.push(b);
                i += run;
            } else {
                let start = i;
                i += 1;
                while i < src.len() && (i - start) < 128 {
                    if i + 2 < src.len() && src[i] == src[i + 1] && src[i] == src[i + 2] {
                        break;
                    }
                    i += 1;
                }
                let lit_len = i - start;
                out.push((lit_len - 1) as u8);
                out.extend_from_slice(&src[start..i]);
            }
        }
        out
    }

    fn median_ns(mut samples: Vec<f64>) -> f64 {
        samples.sort_by(|a, b| a.total_cmp(b));
        samples[samples.len() / 2]
    }

    let pid = std::process::id();
    let raw_path = std::env::temp_dir().join(format!("cogzilla_bench_raw_{pid}.bin"));
    let file_size = 16 * 1024 * 1024usize;
    let payload: Vec<u8> = (0..file_size)
        .map(|i| ((i * 17 + 3) & 0xFF) as u8)
        .collect();
    std::fs::write(&raw_path, &payload).unwrap();
    let src = CogSource::open_local(&raw_path).unwrap();

    println!(
        "\n=== Part 1: CogSource local block read (read_local_exact vs with_local_exact vs read_local_exact_into) ==="
    );
    for &(label, size, iters) in &[
        ("4 KiB", 4 * 1024usize, 20_000usize),
        ("32 KiB", 32 * 1024, 10_000),
        ("256 KiB", 256 * 1024, 4_000),
        ("1 MiB", 1024 * 1024, 2_000),
    ] {
        let slots = file_size / size;
        let mut exact_samples = Vec::new();
        let mut scratch_samples = Vec::new();
        let mut into_samples = Vec::new();
        let mut reusable = vec![0u8; size];

        // Warmup page cache + TLS scratch
        for i in 0..slots.min(16) {
            let off = (i * size) as u64;
            let _ = src
                .with_local_exact::<u8, IoError>(off, size as u32, |b| Ok(b[0]))
                .unwrap();
        }

        for _ in 0..5 {
            let t0 = Instant::now();
            let mut acc = 0u64;
            for i in 0..iters {
                let off = ((i % slots) * size) as u64;
                let buf = src.read_local_exact(off, size as u32).unwrap().unwrap();
                acc = acc.wrapping_add(buf[0] as u64 + buf[size - 1] as u64);
            }
            black_box(acc);
            exact_samples.push(t0.elapsed().as_nanos() as f64 / iters as f64);

            let t1 = Instant::now();
            let mut acc = 0u64;
            for i in 0..iters {
                let off = ((i % slots) * size) as u64;
                let v: u64 = src
                    .with_local_exact::<u64, IoError>(off, size as u32, |buf| {
                        Ok(buf[0] as u64 + buf[size - 1] as u64)
                    })
                    .unwrap()
                    .unwrap();
                acc = acc.wrapping_add(v);
            }
            black_box(acc);
            scratch_samples.push(t1.elapsed().as_nanos() as f64 / iters as f64);

            let t2 = Instant::now();
            let mut acc = 0u64;
            for i in 0..iters {
                let off = ((i % slots) * size) as u64;
                src.read_local_exact_into(off, &mut reusable).unwrap();
                acc = acc.wrapping_add(reusable[0] as u64 + reusable[size - 1] as u64);
            }
            black_box(acc);
            into_samples.push(t2.elapsed().as_nanos() as f64 / iters as f64);
        }

        let exact_ns = median_ns(exact_samples);
        let scratch_ns = median_ns(scratch_samples);
        let into_ns = median_ns(into_samples);
        println!(
            "{label:>8}: read_local_exact={exact_ns:9.1} ns | with_local_exact={scratch_ns:9.1} ns ({:.2}x) | read_local_exact_into={into_ns:9.1} ns ({:.2}x)",
            exact_ns / scratch_ns,
            exact_ns / into_ns,
        );
    }
    let _ = std::fs::remove_file(&raw_path);

    println!("\n=== Part 2: CogStore cold local COG block decode (cache=0) ===");
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .enable_all()
        .build()
        .unwrap();

    rt.block_on(async {
        let store = crate::CogStore::new(0);

        // A) Small compressed tiles: 4x4 grid of 256x256 uint8 PackBits (~16 KiB/tile compressed)
        let pb_path = std::env::temp_dir().join(format!("cogzilla_bench_pb_{pid}.tif"));
        let pb_tiles: Vec<Vec<u8>> = (0..16u8)
            .map(|t| {
                let raw: Vec<u8> = (0..256 * 256)
                    .map(|i| {
                        if (i / 16) % 2 == 0 {
                            t.wrapping_mul(13)
                        } else {
                            ((i + t as usize) & 0xFF) as u8
                        }
                    })
                    .collect();
                packbits_encode(&raw)
            })
            .collect();
        let pb_avg_bytes = pb_tiles.iter().map(Vec::len).sum::<usize>() / pb_tiles.len();
        let pb_tiff = cogzilla_tiff::fixture::RawTiffBuilder::new(1024, 1024)
            .bps(8)
            .sample_format(1)
            .compression(32773)
            .tiled(256, 256)
            .tiles_bytes(pb_tiles)
            .build();
        std::fs::write(&pb_path, pb_tiff).unwrap();
        let pb_cog = store.open_uri(&pb_path.to_string_lossy()).await.unwrap();

        // B) Large uncompressed 256 KiB tiles: 4x4 grid of 512x512 uint8
        let u8_path = std::env::temp_dir().join(format!("cogzilla_bench_u8_{pid}.tif"));
        let u8_tiles: Vec<Vec<u8>> = (0..16u8).map(|t| vec![t.wrapping_add(1); 512 * 512]).collect();
        let u8_tiff = cogzilla_tiff::fixture::RawTiffBuilder::new(2048, 2048)
            .bps(8)
            .sample_format(1)
            .tiled(512, 512)
            .tiles_bytes(u8_tiles)
            .build();
        std::fs::write(&u8_path, u8_tiff).unwrap();
        let u8_cog = store.open_uri(&u8_path.to_string_lossy()).await.unwrap();

        // C) Large uncompressed 1 MiB tiles: 4x4 grid of 512x512 float32
        let f32_path = std::env::temp_dir().join(format!("cogzilla_bench_f32_{pid}.tif"));
        let f32_tiles: Vec<Vec<u8>> = (0..16u32)
            .map(|t| {
                let v = (t as f32 + 1.0).to_le_bytes();
                v.repeat(512 * 512)
            })
            .collect();
        let f32_tiff = cogzilla_tiff::fixture::RawTiffBuilder::new(2048, 2048)
            .bps(32)
            .sample_format(3)
            .tiled(512, 512)
            .tiles_bytes(f32_tiles)
            .build();
        std::fs::write(&f32_path, f32_tiff).unwrap();
        let f32_cog = store.open_uri(&f32_path.to_string_lossy()).await.unwrap();

        let all_16: Vec<Option<u32>> = (0..16u32).map(Some).collect();

        for &(label, cog, sync_iters, batch_iters) in &[
            (format!("PackBits ~{pb_avg_bytes}B (256x256 u8)").as_str(), &pb_cog, 2000usize, 150usize),
            ("Uncompressed 256 KiB (512x512 u8)", &u8_cog, 1000, 80),
            ("Uncompressed 1 MiB (512x512 f32)", &f32_cog, 400, 30),
        ] {
            let ifd = &cog.index.ifds[0];
            let cog_src = cog.source().unwrap();
            let nodata = cogzilla_codec::TileNodata {
                f64: cog.index.nodata_f64,
                i64: cog.index.nodata_i64,
                u64: cog.index.nodata_u64,
            };

            // Warmup
            for i in 0..16u32 {
                let _ = store.try_get_blocks_sync(cog, 0, &[Some(i)]).unwrap();
            }
            let _ = store.get_blocks(cog, 0, &all_16).await.unwrap();

            let mut base_decode_samples = Vec::new();
            let mut scratch_decode_samples = Vec::new();
            let mut sync_samples = Vec::new();
            let mut batch_samples = Vec::new();
            for _ in 0..5 {
                let t_base = Instant::now();
                for i in 0..sync_iters {
                    let tidx = i % 16;
                    let off = ifd.tile_offsets[tidx];
                    let cnt = ifd.tile_byte_counts[tidx];
                    let (nd, mode) = ifd.tile_decode_policy(Some(tidx), nodata, true);
                    let bytes = cog_src.read_local_exact(off, cnt).unwrap().unwrap();
                    let decoded = cogzilla_codec::decode_tile_rows_with_mode(
                        &bytes,
                        &ifd.layout,
                        nd,
                        ifd.tile_height as usize,
                        mode,
                    )
                    .unwrap();
                    black_box(decoded);
                }
                base_decode_samples.push(t_base.elapsed().as_nanos() as f64 / sync_iters as f64);

                let t_scr = Instant::now();
                for i in 0..sync_iters {
                    let tidx = i % 16;
                    let off = ifd.tile_offsets[tidx];
                    let cnt = ifd.tile_byte_counts[tidx];
                    let (nd, mode) = ifd.tile_decode_policy(Some(tidx), nodata, true);
                    let decoded = cog_src
                        .with_local_exact::<_, IoError>(off, cnt, |bytes| {
                            Ok(cogzilla_codec::decode_tile_rows_with_mode(
                                bytes,
                                &ifd.layout,
                                nd,
                                ifd.tile_height as usize,
                                mode,
                            )?)
                        })
                        .unwrap()
                        .unwrap();
                    black_box(decoded);
                }
                scratch_decode_samples.push(t_scr.elapsed().as_nanos() as f64 / sync_iters as f64);

                let t0 = Instant::now();
                for i in 0..sync_iters {
                    let b = store
                        .try_get_blocks_sync(cog, 0, &[Some((i % 16) as u32)])
                        .unwrap()
                        .unwrap();
                    black_box(b);
                }
                sync_samples.push(t0.elapsed().as_nanos() as f64 / sync_iters as f64);

                let t1 = Instant::now();
                for _ in 0..batch_iters {
                    let b = store.get_blocks(cog, 0, &all_16).await.unwrap();
                    black_box(b);
                }
                batch_samples.push(t1.elapsed().as_nanos() as f64 / (batch_iters * 16) as f64);
            }
            let base_ns = median_ns(base_decode_samples);
            let scr_ns = median_ns(scratch_decode_samples);
            println!(
                "{label:<36} | baseline_decode={base_ns:9.1} ns | scratch_decode={scr_ns:9.1} ns ({:.2}x) | sync={:9.1} ns | batch16={:9.1} ns",
                base_ns / scr_ns,
                median_ns(sync_samples),
                median_ns(batch_samples),
            );
        }

        let _ = std::fs::remove_file(&pb_path);
        let _ = std::fs::remove_file(&u8_path);
        let _ = std::fs::remove_file(&f32_path);
    });
}
