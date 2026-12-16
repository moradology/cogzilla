use super::*;
use cogzilla_io::{ConditionalBytes, MemoryByteStore};

#[tokio::test]
async fn get_ranges_rejects_range_exceeding_u32_max() {
    let store = MemoryByteStore::new();
    let data: Vec<u8> = (0u8..16).collect();
    store.insert("mem://bucket/shard.bin", data);

    let oversized_len = u64::from(u32::MAX) + 1;
    let err = fetch_ranges_validated(
        &store,
        "mem://bucket/shard.bin",
        &[(0, oversized_len)],
        None,
    )
    .await
    .expect_err("range > u32::MAX must return an error instead of truncating");

    match err {
        IoError::ResponseTooLarge { limit, actual } => {
            assert_eq!(limit, usize::try_from(u32::MAX).unwrap_or(usize::MAX));
            assert_eq!(actual, Some(oversized_len));
        }
        other => panic!("expected IoError::ResponseTooLarge, got {other:?}"),
    }
    assert_eq!(
        store.requests(),
        0,
        "oversized range must be rejected before issuing any ByteStore request"
    );
}

#[tokio::test]
async fn get_ranges_rejects_u64_offset_len_overflow() {
    let store = MemoryByteStore::new();
    store.insert("mem://bucket/shard.bin", vec![0u8; 8]);

    let err = fetch_ranges_validated(
        &store,
        "mem://bucket/shard.bin",
        &[(u64::MAX - 4, 10)],
        None,
    )
    .await
    .expect_err("offset + len overflow must return an error");

    assert!(
        matches!(err, IoError::InvalidUri(_)),
        "expected IoError::InvalidUri, got {err:?}"
    );
    assert_eq!(store.requests(), 0);
}

#[tokio::test]
async fn adapter_get_ranges_for_key_rejects_range_exceeding_u32_max() {
    let store = MemoryByteStore::new();
    let data: Vec<u8> = (0u8..16).collect();
    store.insert("mem://bucket/shard.bin", data);

    let caches = Arc::new(ZarrCaches::default());
    let adapter = ByteStoreZarrAdapter::from_url("mem://bucket", store.clone(), caches).unwrap();

    let oversized_len = u64::from(u32::MAX) + 1;
    let err = adapter
        .get_ranges_for_key("shard.bin", &[(0, oversized_len)])
        .await
        .expect_err("ZarrStore::get_ranges_for_key must reject ranges > u32::MAX");

    match err {
        ZarrError::CapExceeded {
            kind,
            computed,
            cap,
        } => {
            assert_eq!(kind, "remote_response_bytes");
            assert_eq!(cap, usize::try_from(u32::MAX).unwrap_or(usize::MAX));
            assert!(computed > cap);
        }
        other => panic!("expected ZarrError::CapExceeded, got {other:?}"),
    }
    assert_eq!(store.requests(), 0);

    // Sanity check: valid range still succeeds.
    let ok = adapter
        .get_ranges_for_key("shard.bin", &[(2, 4)])
        .await
        .unwrap();
    assert_eq!(ok, vec![Some(vec![2, 3, 4, 5])]);
}

#[tokio::test]
async fn signed_urls_are_redacted_in_zarr_errors_and_debug_output() {
    let signed = "https://user:secret@example.com/store.zarr?X-Amz-Signature=TOPSECRET#frag";
    let expected_clean = "https://example.com/store.zarr";

    let assert_redacted = |msg: &str, ctx: &str| {
        assert!(
            !msg.contains("TOPSECRET"),
            "{ctx}: leaked query signature in {msg:?}"
        );
        assert!(!msg.contains("secret"), "{ctx}: leaked password in {msg:?}");
        assert!(
            !msg.contains("X-Amz-Signature"),
            "{ctx}: leaked query key in {msg:?}"
        );
        assert!(
            msg.contains(expected_clean),
            "{ctx}: expected clean URL {expected_clean:?} in {msg:?}"
        );
    };

    // 1. map_io_err: 403 -> UpstreamRefused, Forbidden -> Forbidden, 500 -> UpstreamError.
    let refused = map_io_err::<()>(
        signed.to_string(),
        IoError::HttpStatus {
            status: 403,
            url: cogzilla_io::redact_http_url(signed),
        },
    )
    .unwrap_err();
    assert!(matches!(
        refused,
        ZarrError::UpstreamRefused { status: 403, .. }
    ));
    assert_redacted(&refused.to_string(), "map_io_err 403");

    let forbidden = map_io_err::<()>(
        signed.to_string(),
        IoError::Forbidden(cogzilla_io::redact_http_url(signed)),
    )
    .unwrap_err();
    assert!(matches!(forbidden, ZarrError::Forbidden(_)));
    assert_redacted(&forbidden.to_string(), "map_io_err Forbidden");

    let upstream = map_io_err::<()>(
        signed.to_string(),
        IoError::HttpStatus {
            status: 500,
            url: cogzilla_io::redact_http_url(signed),
        },
    )
    .unwrap_err();
    assert_redacted(&upstream.to_string(), "map_io_err 500");

    // 2. store_get_ranges overflow & fetch failure redact external URI.
    #[derive(Clone)]
    struct RefusingByteStore;

    impl ByteStore for RefusingByteStore {
        async fn get_range(
            &self,
            uri: &str,
            _offset: u64,
            _len: u64,
        ) -> Result<cogzilla_io::RangeResponse, IoError> {
            Err(IoError::HttpStatus {
                status: 403,
                url: cogzilla_io::redact_http_url(uri),
            })
        }

        async fn get_suffix(
            &self,
            uri: &str,
            _suffix_len: u64,
        ) -> Result<Option<cogzilla_io::RangeResponse>, IoError> {
            Err(IoError::HttpStatus {
                status: 403,
                url: cogzilla_io::redact_http_url(uri),
            })
        }

        async fn get_size(&self, uri: &str) -> Result<Option<u64>, IoError> {
            Err(IoError::HttpStatus {
                status: 403,
                url: cogzilla_io::redact_http_url(uri),
            })
        }

        async fn get_ranges(
            &self,
            uri: &str,
            _reqs: &[TileByteReq],
            _max_concurrency: usize,
        ) -> Result<Vec<Bytes>, IoError> {
            Err(IoError::HttpStatus {
                status: 403,
                url: cogzilla_io::redact_http_url(uri),
            })
        }

        async fn get_bytes_capped(&self, uri: &str, _max_bytes: usize) -> Result<Bytes, IoError> {
            Err(IoError::HttpStatus {
                status: 500,
                url: cogzilla_io::redact_http_url(uri),
            })
        }
    }

    let store = MemoryByteStore::new();
    let caches = Arc::new(ZarrCaches::default());
    let overflow_err =
        store_get_ranges(&store, &caches, signed, None, &[(u64::MAX - 2, 10)], false)
            .await
            .unwrap_err();
    assert_redacted(&overflow_err.to_string(), "store_get_ranges overflow");

    let fetch_err = store_get_ranges(&RefusingByteStore, &caches, signed, None, &[(0, 4)], false)
        .await
        .unwrap_err();
    assert_redacted(&fetch_err.to_string(), "store_get_ranges fetch failure");

    let obj_err = store_get_object(&RefusingByteStore, &caches, signed, None, 1024)
        .await
        .unwrap_err();
    assert_redacted(&obj_err.to_string(), "store_get_object fetch failure");

    // 3. get_ranges overflow redacts URI in IoError::InvalidUri.
    let io_overflow = fetch_ranges_validated(&store, signed, &[(u64::MAX - 2, 10)], None)
        .await
        .unwrap_err();
    assert_redacted(&io_overflow.to_string(), "fetch_ranges overflow");

    // 4. ByteStoreZarrAdapter Debug output redacts base_uri.
    let adapter = ByteStoreZarrAdapter::from_url(signed, store, caches).unwrap();
    let dbg = format!("{adapter:?}");
    assert_redacted(&dbg, "ByteStoreZarrAdapter Debug");

    // 5. check_external_uri refusal on non-remote URI from remote store redacts query/creds.
    let local_with_secret = "file://user:secret@localhost/etc/passwd?sig=TOPSECRET";
    let ext_err = adapter.check_external_uri(local_with_secret).unwrap_err();
    let ext_msg = ext_err.to_string();
    assert!(
        !ext_msg.contains("TOPSECRET"),
        "check_external_uri leaked query: {ext_msg:?}"
    );
    assert!(
        !ext_msg.contains("secret"),
        "check_external_uri leaked password: {ext_msg:?}"
    );

    // 6. zarr_err_to_tiler_err defense-in-depth redaction.
    for err in [
        ZarrError::Forbidden(signed.to_string()),
        ZarrError::UpstreamRefused {
            key: signed.to_string(),
            status: 403,
        },
        ZarrError::UpstreamError {
            key: signed.to_string(),
            detail: "truncated".into(),
        },
        ZarrError::UpstreamTimeout {
            key: signed.to_string(),
            detail: "timed out".into(),
        },
        ZarrError::NotFound {
            key: signed.to_string(),
        },
    ] {
        let tiler_err = zarr_err_to_tiler_err(err);
        assert_redacted(&tiler_err.to_string(), "zarr_err_to_tiler_err");
    }
}

#[test]
fn zarr_err_to_tiler_err_preserves_error_classes_and_fatality() {
    let forbidden = zarr_err_to_tiler_err(ZarrError::Forbidden("s3://blocked/store".into()));
    assert!(matches!(forbidden, TilerError::Io(IoError::Forbidden(_))));
    assert!(forbidden.is_fatal(), "Forbidden must remain fatal");

    let refused = zarr_err_to_tiler_err(ZarrError::UpstreamRefused {
        key: "s3://private/store".into(),
        status: 403,
    });
    assert!(matches!(refused, TilerError::Io(IoError::Forbidden(_))));
    assert!(refused.is_fatal(), "UpstreamRefused must remain fatal");

    let timeout = zarr_err_to_tiler_err(ZarrError::UpstreamTimeout {
        key: "https://example.com/c/0/0".into(),
        detail: "timed out".into(),
    });
    assert!(
        matches!(
            timeout,
            TilerError::Io(IoError::Fs(ref io_e)) if io_e.kind() == std::io::ErrorKind::TimedOut
        ),
        "UpstreamTimeout must map to Io(Fs(TimedOut)) -> 504, got {timeout:?}"
    );

    assert!(matches!(
        zarr_err_to_tiler_err(ZarrError::UnsupportedCodec {
            codec: "mystery".into(),
            chunk_key: "c/0/0".into(),
            supported: cogzilla_zarr::SUPPORTED_CODECS,
        }),
        TilerError::NotImplemented(_)
    ));
    assert!(matches!(
        zarr_err_to_tiler_err(ZarrError::UnsupportedOperation {
            detail: "branch lookup".into(),
        }),
        TilerError::NotImplemented(_)
    ));

    for err in [
        ZarrError::MissingChunk {
            chunk_key: "c/0/0".into(),
        },
        ZarrError::Io {
            key: "c/0/0".into(),
            message: "eof".into(),
        },
        ZarrError::UpstreamError {
            key: "c/0/0".into(),
            detail: "502".into(),
        },
    ] {
        let mapped = zarr_err_to_tiler_err(err);
        assert!(
            matches!(mapped, TilerError::Upstream(_)),
            "expected BadGateway, got {mapped:?}"
        );
    }

    assert!(matches!(
        zarr_err_to_tiler_err(ZarrError::NotFound {
            key: "missing.zarr".into(),
        }),
        TilerError::NotFound(_)
    ));

    for err in [
        ZarrError::Codec {
            codec: "zstd".into(),
            chunk_key: "c/0/0".into(),
            detail: "corrupt".into(),
        },
        ZarrError::CapExceeded {
            kind: "chunks",
            computed: 512,
            cap: 256,
        },
        ZarrError::ChunkTooLarge {
            chunk_key: "c/0/0".into(),
            bytes: 999,
            cap: 100,
        },
    ] {
        let kind = err.kind();
        let mapped = zarr_err_to_tiler_err(err);
        assert!(matches!(
            mapped,
            TilerError::Zarr(ZarrError::Codec { .. }) | TilerError::LimitExceeded(_)
        ));
        assert_eq!(mapped.kind(), kind);
    }

    for err in [
        ZarrError::GroupNotFound {
            path: "missing".into(),
        },
        ZarrError::VariableNotFound {
            requested: "nope".into(),
            available: vec!["temp".into()],
        },
        ZarrError::InvalidSelection {
            detail: "bad".into(),
        },
    ] {
        let mapped = zarr_err_to_tiler_err(err);
        assert!(
            matches!(mapped, TilerError::BadRequest(_)),
            "expected BadRequest, got {mapped:?}"
        );
    }
}

#[test]
fn map_io_err_preserves_upstream_timeouts() {
    for io_err in [
        IoError::HttpStatus {
            status: 504,
            url: "https://example.com/a".into(),
        },
        IoError::HttpStatus {
            status: 408,
            url: "https://example.com/a".into(),
        },
        IoError::Fs(std::io::Error::new(
            std::io::ErrorKind::TimedOut,
            "timed out",
        )),
    ] {
        let err = map_io_err::<()>("https://example.com/a".into(), io_err).unwrap_err();
        assert!(
            matches!(err, ZarrError::UpstreamTimeout { .. }),
            "expected UpstreamTimeout, got {err:?}"
        );
    }
}

#[tokio::test]
async fn icechunk_ref_keys_bypass_remote_chunk_cache_while_immutable_objects_stay_cached() {
    let store = MemoryByteStore::new();
    store.insert("mem://repo/repo", b"repo-v1".to_vec());
    store.insert("mem://repo/refs/branch.main/ref.json", b"ref-v1".to_vec());
    store.insert("mem://repo/snapshots/SNAP1", b"snap-v1".to_vec());
    store.insert("mem://repo/manifests/MAN1", b"man-v1".to_vec());
    store.insert("mem://repo/chunks/CHK1", b"chk-v1".to_vec());

    let caches = Arc::new(ZarrCaches::default());
    let adapter = ByteStoreZarrAdapter::from_url("mem://repo", store.clone(), Arc::clone(&caches))
        .expect("adapter");

    assert_eq!(
        adapter.get("repo").await.unwrap().as_deref(),
        Some(b"repo-v1".as_slice())
    );
    assert_eq!(
        adapter
            .get("refs/branch.main/ref.json")
            .await
            .unwrap()
            .as_deref(),
        Some(b"ref-v1".as_slice())
    );
    assert_eq!(
        adapter.get("snapshots/SNAP1").await.unwrap().as_deref(),
        Some(b"snap-v1".as_slice())
    );
    assert_eq!(
        adapter.get("manifests/MAN1").await.unwrap().as_deref(),
        Some(b"man-v1".as_slice())
    );
    assert_eq!(
        adapter.get("chunks/CHK1").await.unwrap().as_deref(),
        Some(b"chk-v1".as_slice())
    );

    // Mutate origin objects: mutable ref objects must bypass remote_chunks and see v2,
    // while content-addressed snapshot/manifest/chunk objects remain cached.
    store.insert("mem://repo/repo", b"repo-v2".to_vec());
    store.insert("mem://repo/refs/branch.main/ref.json", b"ref-v2".to_vec());
    store.insert("mem://repo/snapshots/SNAP1", b"snap-mutated".to_vec());
    store.insert("mem://repo/manifests/MAN1", b"man-mutated".to_vec());
    store.insert("mem://repo/chunks/CHK1", b"chk-mutated".to_vec());

    let reqs_before = store.requests();
    assert_eq!(
        adapter.get("repo").await.unwrap().as_deref(),
        Some(b"repo-v2".as_slice())
    );
    assert_eq!(
        adapter
            .get("refs/branch.main/ref.json")
            .await
            .unwrap()
            .as_deref(),
        Some(b"ref-v2".as_slice())
    );
    assert_eq!(
        store.requests(),
        reqs_before + 2,
        "mutable Icechunk ref reads must hit origin"
    );

    let reqs_before_imm = store.requests();
    assert_eq!(
        adapter.get("snapshots/SNAP1").await.unwrap().as_deref(),
        Some(b"snap-v1".as_slice())
    );
    assert_eq!(
        adapter.get("manifests/MAN1").await.unwrap().as_deref(),
        Some(b"man-v1".as_slice())
    );
    assert_eq!(
        adapter.get("chunks/CHK1").await.unwrap().as_deref(),
        Some(b"chk-v1".as_slice())
    );
    assert_eq!(
        store.requests(),
        reqs_before_imm,
        "immutable Icechunk snapshot/manifest/chunk objects must stay cached"
    );
}

#[tokio::test]
async fn ttl_expiry_keeps_unchanged_shard_bytes_and_notices_overwritten_ones() {
    let store = MemoryByteStore::new();
    store.insert("mem://zarr/c/0", b"payload1idx1".to_vec());
    let caches = Arc::new(ZarrCaches::default());
    let base = ByteStoreZarrAdapter::from_url("mem://zarr", store.clone(), caches).unwrap();
    let root = crate::zarr::cache::ZarrRootRevision::Remote {
        object: crate::zarr::cache::RootObject::ZarrJson,
        validator: Arc::from("\"root#mgen:999\""),
    };
    let read = async |generation| {
        let rev = ZarrSourceRevision::Mutable {
            root: root.clone(),
            data_generation: crate::zarr::cache::DataGeneration(generation),
        };
        let adapter = base.with_revision(&rev);
        let (index, _, etag) = adapter
            .get_suffix_with_size_and_validator("c/0", 4)
            .await
            .unwrap()
            .unwrap();
        let payload = adapter
            .get_range_validated("c/0", 0, 8, etag.as_deref())
            .await;
        (index, payload.unwrap().unwrap())
    };

    let first = read(1).await;
    let downloaded = store.bytes_read();
    assert_eq!(read(2).await, first);
    assert_eq!(
        store.bytes_read() - downloaded,
        4,
        "only the index is read again"
    );

    store.insert("mem://zarr/c/0", b"payload2idx2".to_vec());
    assert_eq!(read(3).await, (b"idx2".to_vec(), b"payload2".to_vec()));
}

#[tokio::test]
async fn cache_scope_isolates_cached_objects_ranges_sizes_and_shards_across_generations() {
    let store = MemoryByteStore::new();
    store.insert("mem://zarr/data/c/0/0", b"gen1-chunk".to_vec());
    store.insert("mem://zarr/shard/c/0", b"0123456789abcdef".to_vec());
    store.insert("mem://zarr/tailshard/c/0", b"0123456789abcdef".to_vec());

    let caches = Arc::new(ZarrCaches::default());
    let base = ByteStoreZarrAdapter::from_url("mem://zarr", store.clone(), Arc::clone(&caches))
        .expect("adapter");
    let rev1 = ZarrSourceRevision::Mutable {
        root: crate::zarr::cache::ZarrRootRevision::Remote {
            object: crate::zarr::cache::RootObject::ZarrJson,
            validator: Arc::from("\"etag-1#mgen:99\""),
        },
        data_generation: crate::zarr::cache::DataGeneration(1),
    };
    let rev2 = ZarrSourceRevision::Mutable {
        root: crate::zarr::cache::ZarrRootRevision::Remote {
            object: crate::zarr::cache::RootObject::ZarrJson,
            validator: Arc::from("\"etag-2\""),
        },
        data_generation: crate::zarr::cache::DataGeneration(1),
    };
    let gen1 = base.with_revision(&rev1);
    let gen2 = base.with_revision(&rev2);

    // Populate gen1 caches (object, single range, multi range, size, suffix/shard index,
    // and speculative shard index tail + whole_shard + #shard_size_hint).
    assert_eq!(
        gen1.get("data/c/0/0").await.unwrap().as_deref(),
        Some(b"gen1-chunk".as_slice())
    );
    assert_eq!(
        gen1.get_range("shard/c/0", 0, 4).await.unwrap().as_deref(),
        Some(b"0123".as_slice())
    );
    assert_eq!(
        gen1.get_ranges_for_key("shard/c/0", &[(4, 4)])
            .await
            .unwrap(),
        vec![Some(b"4567".to_vec())]
    );
    assert_eq!(gen1.size("shard/c/0").await.unwrap(), Some(16));
    assert_eq!(
        gen1.get_suffix_with_size("shard/c/0", 4).await.unwrap(),
        Some((b"cdef".to_vec(), 16))
    );
    let tail1 = gen1
        .get_shard_index_tail("tailshard/c/0", 4, 2, 4, 16)
        .await
        .unwrap()
        .expect("gen1 tail");
    assert_eq!(tail1.total_size, 16);
    assert!(tail1.raw.ends_with(b"cdef"));

    // Mutate underlying origin bytes.
    store.insert("mem://zarr/data/c/0/0", b"gen2-chunk-updated".to_vec());
    store.insert("mem://zarr/shard/c/0", b"ABCDEFGHIJKLMNOPQRST".to_vec());
    store.insert("mem://zarr/tailshard/c/0", b"ABCDEFGHIJKLMNOPQRST".to_vec());

    // Same generation still hits cache with 0 origin requests.
    let reqs_before_gen1 = store.requests();
    assert_eq!(
        gen1.get("data/c/0/0").await.unwrap().as_deref(),
        Some(b"gen1-chunk".as_slice())
    );
    assert_eq!(
        gen1.get_range("shard/c/0", 0, 4).await.unwrap().as_deref(),
        Some(b"0123".as_slice())
    );
    assert_eq!(
        gen1.get_ranges_for_key("shard/c/0", &[(4, 4)])
            .await
            .unwrap(),
        vec![Some(b"4567".to_vec())]
    );
    assert_eq!(gen1.size("shard/c/0").await.unwrap(), Some(16));
    assert_eq!(
        gen1.get_suffix_with_size("shard/c/0", 4).await.unwrap(),
        Some((b"cdef".to_vec(), 16))
    );
    let tail1_hit = gen1
        .get_shard_index_tail("tailshard/c/0", 4, 2, 4, 16)
        .await
        .unwrap()
        .expect("gen1 tail hit");
    assert_eq!(tail1_hit.total_size, 16);
    assert!(tail1_hit.raw.ends_with(b"cdef"));
    assert_eq!(
        store.requests(),
        reqs_before_gen1,
        "same generation must serve all cached reads without origin requests"
    );

    // New generation bypasses gen1 entries and fetches fresh bytes/sizes/suffixes/tails.
    assert_eq!(
        gen2.get("data/c/0/0").await.unwrap().as_deref(),
        Some(b"gen2-chunk-updated".as_slice())
    );
    assert_eq!(
        gen2.get_range("shard/c/0", 0, 4).await.unwrap().as_deref(),
        Some(b"ABCD".as_slice())
    );
    assert_eq!(
        gen2.get_ranges_for_key("shard/c/0", &[(4, 4)])
            .await
            .unwrap(),
        vec![Some(b"EFGH".to_vec())]
    );
    assert_eq!(gen2.size("shard/c/0").await.unwrap(), Some(20));
    assert_eq!(
        gen2.get_suffix_with_size("shard/c/0", 4).await.unwrap(),
        Some((b"QRST".to_vec(), 20))
    );
    let tail2 = gen2
        .get_shard_index_tail("tailshard/c/0", 4, 2, 4, 20)
        .await
        .unwrap()
        .expect("gen2 tail");
    assert_eq!(tail2.total_size, 20);
    assert!(tail2.raw.ends_with(b"QRST"));

    // Repeat gen2 reads stay cached with 0 additional origin requests.
    let reqs_before_gen2_hit = store.requests();
    assert_eq!(
        gen2.get("data/c/0/0").await.unwrap().as_deref(),
        Some(b"gen2-chunk-updated".as_slice())
    );
    assert_eq!(
        gen2.get_suffix_with_size("shard/c/0", 4).await.unwrap(),
        Some((b"QRST".to_vec(), 20))
    );
    let tail2_hit = gen2
        .get_shard_index_tail("tailshard/c/0", 4, 2, 4, 20)
        .await
        .unwrap()
        .expect("gen2 tail hit");
    assert_eq!(tail2_hit.total_size, 20);
    assert!(tail2_hit.raw.ends_with(b"QRST"));
    assert_eq!(
        store.requests(),
        reqs_before_gen2_hit,
        "repeat reads within gen2 must hit cache"
    );
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[tokio::test]
async fn store_get_ranges_does_not_pin_parent_span_allocation() {
    use std::sync::atomic::{AtomicBool, Ordering};

    struct TrackedBuf {
        data: Vec<u8>,
        dropped: Arc<AtomicBool>,
    }
    impl AsRef<[u8]> for TrackedBuf {
        fn as_ref(&self) -> &[u8] {
            &self.data
        }
    }
    impl Drop for TrackedBuf {
        fn drop(&mut self) {
            self.dropped.store(true, Ordering::SeqCst);
        }
    }

    #[derive(Clone)]
    struct SlicedSpanStore {
        dropped: Arc<AtomicBool>,
    }
    impl ByteStore for SlicedSpanStore {
        async fn get_range(
            &self,
            _uri: &str,
            _offset: u64,
            _len: u64,
        ) -> Result<cogzilla_io::RangeResponse, IoError> {
            unreachable!()
        }
        async fn get_suffix(
            &self,
            _uri: &str,
            _suffix_len: u64,
        ) -> Result<Option<cogzilla_io::RangeResponse>, IoError> {
            unreachable!()
        }
        async fn get_size(&self, _uri: &str) -> Result<Option<u64>, IoError> {
            unreachable!()
        }
        async fn get_ranges(
            &self,
            _uri: &str,
            reqs: &[TileByteReq],
            _max_concurrency: usize,
        ) -> Result<Vec<Bytes>, IoError> {
            // Simulate a 4 MiB coalesced HTTP response sliced into a 4 KiB child.
            let mut buf = vec![0x5Au8; 4 * 1024 * 1024];
            for (i, b) in buf[..4096].iter_mut().enumerate() {
                *b = (i & 0xFF) as u8;
            }
            let parent = Bytes::from_owner(TrackedBuf {
                data: buf,
                dropped: Arc::clone(&self.dropped),
            });
            Ok(reqs
                .iter()
                .map(|r| parent.slice(r.offset as usize..(r.offset as usize + r.len as usize)))
                .collect())
        }
        async fn get_bytes_capped(&self, _uri: &str, _max_bytes: usize) -> Result<Bytes, IoError> {
            unreachable!()
        }
    }

    let dropped = Arc::new(AtomicBool::new(false));
    let store = SlicedSpanStore {
        dropped: Arc::clone(&dropped),
    };
    let caches = ZarrCaches::new();
    let uri = "https://example.com/shard/c/0/0";
    let got = store_get_ranges(&store, &caches, uri, None, &[(0, 4096)], true)
        .await
        .expect("fetch");
    assert_eq!(got.len(), 1);
    assert_eq!(got[0].as_ref().unwrap().len(), 4096);
    drop(got);

    // Parent 4 MiB allocation MUST have been dropped while the 4 KiB child stays cached.
    assert!(
        dropped.load(Ordering::SeqCst),
        "4 MiB parent allocation was pinned by cached 4 KiB child slice"
    );
    let cached = caches
        .remote_chunks
        .get(&format!("{uri}#r:0-4096"))
        .expect("4 KiB child should remain cached");
    assert_eq!(cached.len(), 4096);
    assert_eq!(cached[42], 42);
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[tokio::test]
async fn store_get_ranges_singleflight_deduplicates_and_recovers_on_cancel() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::sync::Notify;

    #[derive(Clone)]
    struct GatedStore {
        calls: Arc<AtomicUsize>,
        entered: Arc<Notify>,
        release: Arc<Notify>,
    }
    impl ByteStore for GatedStore {
        async fn get_range(
            &self,
            _uri: &str,
            _offset: u64,
            _len: u64,
        ) -> Result<cogzilla_io::RangeResponse, IoError> {
            unreachable!()
        }
        async fn get_suffix(
            &self,
            _uri: &str,
            _suffix_len: u64,
        ) -> Result<Option<cogzilla_io::RangeResponse>, IoError> {
            unreachable!()
        }
        async fn get_size(&self, _uri: &str) -> Result<Option<u64>, IoError> {
            unreachable!()
        }
        async fn get_ranges(
            &self,
            _uri: &str,
            reqs: &[TileByteReq],
            _max_concurrency: usize,
        ) -> Result<Vec<Bytes>, IoError> {
            let n = self.calls.fetch_add(1, Ordering::SeqCst);
            self.entered.notify_waiters();
            if n == 0 {
                self.release.notified().await;
            }
            Ok(reqs
                .iter()
                .map(|r| Bytes::from(vec![(r.offset as u8).wrapping_add(1); r.len as usize]))
                .collect())
        }
        async fn get_bytes_capped(&self, _uri: &str, _max_bytes: usize) -> Result<Bytes, IoError> {
            unreachable!()
        }
    }

    // 1. Two concurrent identical 4-range callers -> exactly ONE get_ranges call.
    let store = GatedStore {
        calls: Arc::new(AtomicUsize::new(0)),
        entered: Arc::new(Notify::new()),
        release: Arc::new(Notify::new()),
    };
    let caches = Arc::new(ZarrCaches::new());
    let uri = "https://example.com/shard/c/0/0";
    let ranges = vec![(0, 16), (16, 16), (32, 16), (48, 16)];

    let t1 = {
        let s = store.clone();
        let c = Arc::clone(&caches);
        let r = ranges.clone();
        tokio::spawn(async move { store_get_ranges(&s, &c, uri, None, &r, true).await })
    };
    store.entered.notified().await;
    let t2 = {
        let s = store.clone();
        let c = Arc::clone(&caches);
        let r = ranges.clone();
        tokio::spawn(async move { store_get_ranges(&s, &c, uri, None, &r, true).await })
    };
    tokio::task::yield_now().await;
    store.release.notify_waiters();

    let (r1, r2) = tokio::join!(t1, t2);
    assert_eq!(r1.unwrap().unwrap(), r2.unwrap().unwrap());
    assert_eq!(
        store.calls.load(Ordering::SeqCst),
        1,
        "overlapping identical batches must coalesce into 1 upstream fetch"
    );

    // 2. Owner cancelled mid-flight -> follower wakes up, re-claims, and succeeds.
    let store2 = GatedStore {
        calls: Arc::new(AtomicUsize::new(0)),
        entered: Arc::new(Notify::new()),
        release: Arc::new(Notify::new()),
    };
    let caches2 = Arc::new(ZarrCaches::new());
    let owner = {
        let s = store2.clone();
        let c = Arc::clone(&caches2);
        let r = ranges.clone();
        tokio::spawn(async move { store_get_ranges(&s, &c, uri, None, &r, true).await })
    };
    store2.entered.notified().await;
    let follower = {
        let s = store2.clone();
        let c = Arc::clone(&caches2);
        let r = ranges.clone();
        tokio::spawn(async move { store_get_ranges(&s, &c, uri, None, &r, true).await })
    };
    tokio::task::yield_now().await;
    owner.abort();
    let res = follower
        .await
        .unwrap()
        .expect("follower must recover after owner abort");
    assert_eq!(res.len(), 4);
    assert_eq!(store2.calls.load(Ordering::SeqCst), 2);
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[tokio::test]
async fn range_flight_owner_cancellation_is_not_published_to_live_followers() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::sync::Notify;

    #[derive(Clone)]
    struct CancelFirstStore {
        calls: Arc<AtomicUsize>,
        entered: Arc<Notify>,
        release: Arc<Notify>,
    }
    impl ByteStore for CancelFirstStore {
        async fn get_range(
            &self,
            _uri: &str,
            _offset: u64,
            _len: u64,
        ) -> Result<cogzilla_io::RangeResponse, IoError> {
            unreachable!()
        }
        async fn get_suffix(
            &self,
            _uri: &str,
            _suffix_len: u64,
        ) -> Result<Option<cogzilla_io::RangeResponse>, IoError> {
            unreachable!()
        }
        async fn get_size(&self, _uri: &str) -> Result<Option<u64>, IoError> {
            unreachable!()
        }
        async fn get_ranges(
            &self,
            _uri: &str,
            reqs: &[TileByteReq],
            _max_concurrency: usize,
        ) -> Result<Vec<Bytes>, IoError> {
            let n = self.calls.fetch_add(1, Ordering::SeqCst);
            self.entered.notify_waiters();
            if n == 0 {
                self.release.notified().await;
                return Err(IoError::Work(cogzilla_rt::WorkError::Cancelled));
            }
            Ok(reqs
                .iter()
                .map(|r| Bytes::from(vec![7u8; r.len as usize]))
                .collect())
        }
        async fn get_bytes_capped(&self, _uri: &str, _max_bytes: usize) -> Result<Bytes, IoError> {
            unreachable!()
        }
    }

    let store = CancelFirstStore {
        calls: Arc::new(AtomicUsize::new(0)),
        entered: Arc::new(Notify::new()),
        release: Arc::new(Notify::new()),
    };
    let caches = Arc::new(ZarrCaches::new());
    let uri = "https://example.com/shard/c/0/0";
    let ranges = vec![(0u64, 16u64), (16, 16)];

    let owner = {
        let (s, c, r) = (store.clone(), Arc::clone(&caches), ranges.clone());
        tokio::spawn(async move { store_get_ranges(&s, &c, uri, None, &r, true).await })
    };
    store.entered.notified().await;
    let follower = {
        let (s, c, r) = (store.clone(), Arc::clone(&caches), ranges.clone());
        tokio::spawn(async move { store_get_ranges(&s, &c, uri, None, &r, true).await })
    };
    tokio::task::yield_now().await;
    store.release.notify_waiters();

    let owner_err = owner.await.unwrap().unwrap_err();
    assert!(
        matches!(
            owner_err,
            ZarrError::Work(cogzilla_rt::WorkError::Cancelled)
        ),
        "{owner_err:?}"
    );
    let res = follower
        .await
        .unwrap()
        .expect("live follower must retry instead of inheriting the owner's cancellation");
    assert_eq!(res.len(), 2);
    assert_eq!(store.calls.load(Ordering::SeqCst), 2);
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[tokio::test]
async fn speculative_tail_clear_epoch_does_not_pair_stale_tail_with_fresh_validator_1703() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::sync::Notify;

    #[derive(Clone)]
    struct TwoRevTailStore {
        calls: Arc<AtomicUsize>,
        entered_a: Arc<Notify>,
        release_a: Arc<Notify>,
    }
    impl ByteStore for TwoRevTailStore {
        async fn get_range(
            &self,
            _uri: &str,
            _offset: u64,
            _len: u64,
        ) -> Result<cogzilla_io::RangeResponse, IoError> {
            unreachable!()
        }
        async fn get_suffix(
            &self,
            _uri: &str,
            _suffix_len: u64,
        ) -> Result<Option<cogzilla_io::RangeResponse>, IoError> {
            let n = self.calls.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                // Revision A (equal size 16 bytes, distinct payload & validator).
                self.entered_a.notify_one();
                self.release_a.notified().await;
                Ok(Some(cogzilla_io::RangeResponse {
                    bytes: Bytes::from_static(b"AAAA_PAYLOAD_IDX"),
                    total_size: Some(16),
                    etag: Some("\"rev-A\"".to_string()),
                    last_modified: None,
                }))
            } else {
                // Revision B (equal size 16 bytes, distinct payload & validator).
                Ok(Some(cogzilla_io::RangeResponse {
                    bytes: Bytes::from_static(b"BBBB_PAYLOAD_IDX"),
                    total_size: Some(16),
                    etag: Some("\"rev-B\"".to_string()),
                    last_modified: None,
                }))
            }
        }
        async fn get_size(&self, _uri: &str) -> Result<Option<u64>, IoError> {
            Ok(Some(16))
        }
        async fn get_ranges(
            &self,
            _uri: &str,
            _reqs: &[TileByteReq],
            _max_concurrency: usize,
        ) -> Result<Vec<Bytes>, IoError> {
            unreachable!()
        }
        async fn get_bytes_capped(&self, _uri: &str, _max_bytes: usize) -> Result<Bytes, IoError> {
            unreachable!()
        }
    }

    let store = TwoRevTailStore {
        calls: Arc::new(AtomicUsize::new(0)),
        entered_a: Arc::new(Notify::new()),
        release_a: Arc::new(Notify::new()),
    };
    let caches = Arc::new(ZarrCaches::new());
    let adapter = ByteStoreZarrAdapter::from_url(
        "https://example.com/sharded",
        store.clone(),
        Arc::clone(&caches),
    )
    .unwrap();

    // Start flight A and pause before it returns.
    let a_adapter = adapter.clone();
    let task_a = tokio::spawn(async move {
        a_adapter
            .get_shard_index_tail("c/0", 4, 2, 4, 16)
            .await
            .unwrap()
            .expect("tail A")
    });
    store.entered_a.notified().await;

    // Clear caches while A is in flight, then run B to completion FIRST.
    caches.clear();
    let tail_b = adapter
        .get_shard_index_tail("c/0", 4, 2, 4, 16)
        .await
        .unwrap()
        .expect("tail B");
    assert_eq!(tail_b.raw, b"BBBB_PAYLOAD_IDX");
    assert_eq!(tail_b.validator.as_deref(), Some("e:\"rev-B\""));

    // Now let stale equal-sized flight A finish LAST.
    store.release_a.notify_one();
    let tail_a = task_a.await.unwrap();
    assert_eq!(tail_a.raw, b"AAAA_PAYLOAD_IDX");

    // Subsequent reader MUST see B's payload + B's validator, NEVER A's tail paired with B's validator!
    let calls_before = store.calls.load(Ordering::SeqCst);
    let warm = adapter
        .get_shard_index_tail("c/0", 4, 2, 4, 16)
        .await
        .unwrap()
        .expect("warm tail");
    assert_eq!(store.calls.load(Ordering::SeqCst), calls_before);
    assert_eq!(warm.raw, b"BBBB_PAYLOAD_IDX");
    assert_eq!(warm.validator.as_deref(), Some("e:\"rev-B\""));
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[tokio::test]
async fn clear_epoch_gates_full_object_get_size_and_decoded_writes_1703() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::sync::Notify;

    #[derive(Clone)]
    struct PausedFullObjStore {
        calls: Arc<AtomicUsize>,
        entered_a: Arc<Notify>,
        release_a: Arc<Notify>,
    }
    impl ByteStore for PausedFullObjStore {
        async fn get_range(
            &self,
            _uri: &str,
            _offset: u64,
            _len: u64,
        ) -> Result<cogzilla_io::RangeResponse, IoError> {
            unreachable!()
        }
        async fn get_suffix(
            &self,
            _uri: &str,
            _suffix_len: u64,
        ) -> Result<Option<cogzilla_io::RangeResponse>, IoError> {
            Ok(None)
        }
        async fn get_size(&self, _uri: &str) -> Result<Option<u64>, IoError> {
            Ok(Some(8))
        }
        async fn get_ranges(
            &self,
            _uri: &str,
            _reqs: &[TileByteReq],
            _max_concurrency: usize,
        ) -> Result<Vec<Bytes>, IoError> {
            unreachable!()
        }
        async fn get_bytes_capped(&self, _uri: &str, _max_bytes: usize) -> Result<Bytes, IoError> {
            let n = self.calls.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                self.entered_a.notify_one();
                self.release_a.notified().await;
                Ok(Bytes::from_static(b"OLD_FULL"))
            } else {
                Ok(Bytes::from_static(b"NEW_FULL"))
            }
        }
    }

    let store = PausedFullObjStore {
        calls: Arc::new(AtomicUsize::new(0)),
        entered_a: Arc::new(Notify::new()),
        release_a: Arc::new(Notify::new()),
    };
    let caches = Arc::new(ZarrCaches::new());
    let adapter = ByteStoreZarrAdapter::from_url(
        "https://example.com/unsharded",
        store.clone(),
        Arc::clone(&caches),
    )
    .unwrap();

    let pre_clear_decoded_tok = adapter.decoded_chunk_token();

    // Pause loader A inside ZarrStore::get across caches.clear().
    let a_adapter = adapter.clone();
    let task_a = tokio::spawn(async move { a_adapter.get("c/0/0").await.unwrap() });
    store.entered_a.notified().await;

    caches.clear();

    // Loader B runs after clear() without waiting on detached A and populates NEW_FULL.
    let got_b = adapter.get("c/0/0").await.unwrap();
    assert_eq!(got_b.as_deref(), Some(b"NEW_FULL".as_slice()));

    // Release stale loader A; it must NOT overwrite NEW_FULL in remote_chunks.
    store.release_a.notify_one();
    let got_a = task_a.await.unwrap();
    assert_eq!(got_a.as_deref(), Some(b"OLD_FULL".as_slice()));

    let calls_before = store.calls.load(Ordering::SeqCst);
    let warm = adapter.get("c/0/0").await.unwrap();
    assert_eq!(store.calls.load(Ordering::SeqCst), calls_before);
    assert_eq!(warm.as_deref(), Some(b"NEW_FULL".as_slice()));

    // Pre-clear decoded write on ZarrStoreAdapter must be dropped after clear().
    adapter.put_decoded_chunk_at(
        "c/0/0",
        pre_clear_decoded_tok,
        Arc::new(ValidatedChunkEntry::unvalidated(b"STALE_DECODED".to_vec())),
    );
    assert!(adapter.get_decoded_chunk("c/0/0").is_none());
    let post_clear_tok = adapter.decoded_chunk_token();
    assert_ne!(pre_clear_decoded_tok, post_clear_tok);
    adapter.put_decoded_chunk_at(
        "c/0/0",
        post_clear_tok,
        Arc::new(ValidatedChunkEntry::unvalidated(b"FRESH_DECODED".to_vec())),
    );
    assert_eq!(
        adapter
            .get_decoded_chunk_at("c/0/0", post_clear_tok)
            .as_deref()
            .map(|e| e.payload.as_slice()),
        Some(b"FRESH_DECODED".as_slice())
    );
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[tokio::test]
async fn size_plus_range_fallback_retries_on_total_size_or_length_disagreement_1703() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Clone)]
    struct FallbackResizeStore {
        size_calls: Arc<AtomicUsize>,
        range_calls: Arc<AtomicUsize>,
    }
    impl ByteStore for FallbackResizeStore {
        async fn get_range(
            &self,
            _uri: &str,
            _offset: u64,
            _len: u64,
        ) -> Result<cogzilla_io::RangeResponse, IoError> {
            let n = self.range_calls.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                // First attempt: total_size disagrees (20 != 16 from get_size).
                Ok(cogzilla_io::RangeResponse {
                    bytes: Bytes::from_static(b"BAD1"),
                    total_size: Some(20),
                    etag: Some("\"v1\"".to_string()),
                    last_modified: None,
                })
            } else {
                // Retry attempt: total_size agrees (20 == 20) and length matches (4).
                Ok(cogzilla_io::RangeResponse {
                    bytes: Bytes::from_static(b"OK20"),
                    total_size: Some(20),
                    etag: Some("\"v2\"".to_string()),
                    last_modified: None,
                })
            }
        }
        async fn get_suffix(
            &self,
            _uri: &str,
            _suffix_len: u64,
        ) -> Result<Option<cogzilla_io::RangeResponse>, IoError> {
            // Simulate origin without suffix-range support.
            Ok(None)
        }
        async fn get_size(&self, _uri: &str) -> Result<Option<u64>, IoError> {
            let n = self.size_calls.fetch_add(1, Ordering::SeqCst);
            Ok(Some(if n == 0 { 16 } else { 20 }))
        }
        async fn get_ranges(
            &self,
            _uri: &str,
            _reqs: &[TileByteReq],
            _max_concurrency: usize,
        ) -> Result<Vec<Bytes>, IoError> {
            unreachable!()
        }
        async fn get_bytes_capped(&self, _uri: &str, _max_bytes: usize) -> Result<Bytes, IoError> {
            unreachable!()
        }
    }

    let store = FallbackResizeStore {
        size_calls: Arc::new(AtomicUsize::new(0)),
        range_calls: Arc::new(AtomicUsize::new(0)),
    };
    let caches = Arc::new(ZarrCaches::new());
    let adapter = ByteStoreZarrAdapter::from_url(
        "https://example.com/fallback",
        store.clone(),
        Arc::clone(&caches),
    )
    .unwrap();

    let tail = adapter
        .get_shard_index_tail("c/0", 4, 1, 4, 20)
        .await
        .expect("retry should succeed on consistent second attempt")
        .expect("tail present");
    assert_eq!(store.size_calls.load(Ordering::SeqCst), 2);
    assert_eq!(store.range_calls.load(Ordering::SeqCst), 2);
    assert_eq!(tail.total_size, 20);
    assert_eq!(tail.raw, b"OK20");
    assert_eq!(tail.validator.as_deref(), Some("e:\"v2\""));
}

#[tokio::test]
async fn virtual_adapter_forwards_get_resolved_store_key_without_double_resolution() {
    use cogzilla_zarr::MemoryStore;
    use cogzilla_zarr::virtual_store::{
        ChunkLocation, VirtualChunkResolver, VirtualZarrStore, fetch_chunk_payloads,
    };

    struct AliasResolver;
    impl VirtualChunkResolver for AliasResolver {
        fn resolve_chunk<'a>(
            &'a self,
            key: &'a str,
        ) -> BoxFuture<'a, Result<Option<ChunkLocation>, ZarrError>> {
            let loc = match key {
                "A" => Some(ChunkLocation::StoreKey("B".into())),
                "B" => Some(ChunkLocation::Inline(b"inline-decoy-at-B".to_vec())),
                _ => None,
            };
            Box::pin(async move { Ok(loc) })
        }
    }

    let mut mem = MemoryStore::new();
    mem.insert("B", b"backing-bytes-at-B".to_vec());
    let vstore: Arc<dyn ZarrStore> = Arc::new(VirtualZarrStore::new(mem, AliasResolver, false));
    let adapter: ByteStoreZarrAdapter<cogzilla_io::MemoryByteStore> =
        ByteStoreZarrAdapter::Virtual(vstore);

    assert_eq!(
        adapter
            .get_resolved_store_key("B")
            .await
            .unwrap()
            .as_deref(),
        Some(b"backing-bytes-at-B".as_slice())
    );
    assert_eq!(
        adapter.get("B").await.unwrap().as_deref(),
        Some(b"inline-decoy-at-B".as_slice())
    );
    let fetched = fetch_chunk_payloads(&adapter, &["A".to_string()], false, 1)
        .await
        .unwrap();
    assert_eq!(
        fetched[0].as_deref(),
        Some(b"backing-bytes-at-B".as_slice())
    );
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[tokio::test]
async fn wait_for_publication_distinguishes_published_outcomes_from_aborted_owner() {
    use crate::zarr::cache::TailFlightOutcome;
    use tokio::sync::watch;

    // Already-published value is returned immediately without awaiting `changed()`.
    let (tx, rx) = watch::channel::<Option<TailFlightOutcome>>(Some(Ok(None)));
    drop(tx);
    assert!(matches!(wait_for_publication(rx).await, Some(Ok(None))));

    // Published Err completes the call rather than restarting election.
    let (tx, rx) = watch::channel::<Option<TailFlightOutcome>>(None);
    let err = Arc::new(IoError::InvalidUri("boom".into()));
    tx.send_replace(Some(Err(Arc::clone(&err))));
    drop(tx);
    assert!(matches!(wait_for_publication(rx).await, Some(Err(_))));

    // Channel closed without publication returns None so follower restarts election.
    let (tx, rx) = watch::channel::<Option<TailFlightOutcome>>(None);
    drop(tx);
    assert!(wait_for_publication(rx).await.is_none());
}

#[tokio::test]
async fn mutable_generation_advance_reuses_strong_etag_and_rejects_weak_lm_or_absent_1986() {
    use crate::zarr::cache::{DataGeneration, RootObject, ZarrRootRevision};
    use std::collections::HashMap;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Clone)]
    struct ObjEntry {
        bytes: Vec<u8>,
        etag: Option<String>,
        last_modified: Option<String>,
    }

    #[derive(Clone, Default)]
    struct CountingValidatorStore {
        objs: Arc<Mutex<HashMap<String, ObjEntry>>>,
        payload_gets: Arc<AtomicUsize>,
        not_modified_304s: Arc<AtomicUsize>,
        unchanged_checks: Arc<AtomicUsize>,
    }

    impl CountingValidatorStore {
        fn put(&self, uri: &str, bytes: &[u8], etag: Option<&str>, lm: Option<&str>) {
            self.objs.lock().unwrap().insert(
                uri.to_string(),
                ObjEntry {
                    bytes: bytes.to_vec(),
                    etag: etag.map(str::to_string),
                    last_modified: lm.map(str::to_string),
                },
            );
        }
    }

    impl ByteStore for CountingValidatorStore {
        async fn get_range(
            &self,
            uri: &str,
            offset: u64,
            len: u64,
        ) -> Result<cogzilla_io::RangeResponse, IoError> {
            self.payload_gets.fetch_add(1, Ordering::SeqCst);
            let map = self.objs.lock().unwrap();
            let entry = map.get(uri).ok_or_else(|| IoError::HttpStatus {
                url: uri.to_string(),
                status: 404,
            })?;
            let s = offset as usize;
            let e = (offset + len).min(entry.bytes.len() as u64) as usize;
            Ok(cogzilla_io::RangeResponse {
                bytes: Bytes::copy_from_slice(&entry.bytes[s..e]),
                total_size: Some(entry.bytes.len() as u64),
                etag: entry.etag.clone(),
                last_modified: entry.last_modified.clone(),
            })
        }

        async fn get_suffix(
            &self,
            uri: &str,
            suffix_len: u64,
        ) -> Result<Option<cogzilla_io::RangeResponse>, IoError> {
            self.payload_gets.fetch_add(1, Ordering::SeqCst);
            let map = self.objs.lock().unwrap();
            let Some(entry) = map.get(uri) else {
                return Ok(None);
            };
            let total = entry.bytes.len() as u64;
            let keep = suffix_len.min(total) as usize;
            Ok(Some(cogzilla_io::RangeResponse {
                bytes: Bytes::copy_from_slice(&entry.bytes[entry.bytes.len() - keep..]),
                total_size: Some(total),
                etag: entry.etag.clone(),
                last_modified: entry.last_modified.clone(),
            }))
        }

        async fn get_size(&self, uri: &str) -> Result<Option<u64>, IoError> {
            Ok(self
                .objs
                .lock()
                .unwrap()
                .get(uri)
                .map(|e| e.bytes.len() as u64))
        }

        async fn get_ranges(
            &self,
            uri: &str,
            reqs: &[TileByteReq],
            _max_concurrency: usize,
        ) -> Result<Vec<Bytes>, IoError> {
            self.payload_gets.fetch_add(1, Ordering::SeqCst);
            let map = self.objs.lock().unwrap();
            let entry = map.get(uri).ok_or_else(|| IoError::HttpStatus {
                url: uri.to_string(),
                status: 404,
            })?;
            Ok(reqs
                .iter()
                .map(|r| {
                    let s = r.offset as usize;
                    let e = (r.offset + u64::from(r.len)).min(entry.bytes.len() as u64) as usize;
                    Bytes::copy_from_slice(&entry.bytes[s..e])
                })
                .collect())
        }

        async fn get_bytes_capped(&self, uri: &str, _max_bytes: usize) -> Result<Bytes, IoError> {
            self.payload_gets.fetch_add(1, Ordering::SeqCst);
            self.objs
                .lock()
                .unwrap()
                .get(uri)
                .map(|e| Bytes::from(e.bytes.clone()))
                .ok_or_else(|| IoError::HttpStatus {
                    url: uri.to_string(),
                    status: 404,
                })
        }

        async fn get_object_conditional(
            &self,
            uri: &str,
            _max_bytes: usize,
            if_none_match: Option<&RemoteValidator>,
        ) -> Result<ConditionalBytes, IoError> {
            let map = self.objs.lock().unwrap();
            let entry = map.get(uri).ok_or_else(|| IoError::HttpStatus {
                url: uri.to_string(),
                status: 404,
            })?;
            if let Some(known) = if_none_match
                && let Some(req_etag) = known.strong_etag()
                && entry.etag.as_deref() == Some(req_etag)
            {
                self.not_modified_304s.fetch_add(1, Ordering::SeqCst);
                return Ok(ConditionalBytes::NotModified);
            }
            self.payload_gets.fetch_add(1, Ordering::SeqCst);
            let rv = RemoteValidator {
                etag: entry.etag.clone(),
                last_modified: entry.last_modified.clone(),
            };
            Ok(ConditionalBytes::Modified {
                bytes: Bytes::from(entry.bytes.clone()),
                validator: rv.is_present().then_some(rv),
            })
        }

        async fn is_unchanged(&self, uri: &str, known: &RemoteValidator) -> bool {
            self.unchanged_checks.fetch_add(1, Ordering::SeqCst);
            let Some(req_etag) = known.strong_etag() else {
                return false;
            };
            self.objs
                .lock()
                .unwrap()
                .get(uri)
                .and_then(|e| e.etag.as_deref())
                == Some(req_etag)
        }
    }

    let store = CountingValidatorStore::default();
    let caches = Arc::new(ZarrCaches::default());
    let base = ByteStoreZarrAdapter::from_url(
        "https://example.test/zarr",
        store.clone(),
        Arc::clone(&caches),
    )
    .unwrap();
    let fixed_root = ZarrRootRevision::Remote {
        object: RootObject::ZarrJson,
        validator: Arc::from("\"root#mgen:7\""),
    };
    let rev = |g: u64| ZarrSourceRevision::Mutable {
        root: fixed_root.clone(),
        data_generation: DataGeneration(g),
    };

    // 1. Unsharded + sharded with STRONG ETag: cold -> warm -> gen advance (unchanged) -> changed.
    store.put(
        "https://example.test/zarr/u/0",
        b"UNSHARD_A",
        Some("\"s-a\""),
        None,
    );
    store.put(
        "https://example.test/zarr/s/0",
        b"SHARD__AidxA",
        Some("\"sh-a\""),
        None,
    );

    let a1 = base.with_revision(&rev(1));
    assert_eq!(
        a1.get("u/0").await.unwrap().as_deref(),
        Some(b"UNSHARD_A".as_slice())
    );
    let (idx1, _, val1) = a1
        .get_suffix_with_size_and_validator("s/0", 4)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(idx1, b"idxA");
    assert_eq!(
        a1.get_range_validated("s/0", 0, 8, val1.as_deref())
            .await
            .unwrap()
            .as_deref(),
        Some(b"SHARD__A".as_slice())
    );
    let gets_after_cold = store.payload_gets.load(Ordering::SeqCst);
    assert_eq!(gets_after_cold, 3);

    // Warm same generation: 0 additional origin requests.
    assert_eq!(
        a1.get("u/0").await.unwrap().as_deref(),
        Some(b"UNSHARD_A".as_slice())
    );
    let (_, _, val1_warm) = a1
        .get_suffix_with_size_and_validator("s/0", 4)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        a1.get_range_validated("s/0", 0, 8, val1_warm.as_deref())
            .await
            .unwrap()
            .as_deref(),
        Some(b"SHARD__A".as_slice())
    );
    assert_eq!(store.payload_gets.load(Ordering::SeqCst), gets_after_cold);

    // Advance generation with unchanged strong ETag: revalidates with 0 extra payload GETs!
    let a2 = base.with_revision(&rev(2));
    assert_eq!(
        a2.get("u/0").await.unwrap().as_deref(),
        Some(b"UNSHARD_A".as_slice())
    );
    let (idx2, _, val2) = a2
        .get_suffix_with_size_and_validator("s/0", 4)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(idx2, b"idxA");
    assert_eq!(
        a2.get_range_validated("s/0", 0, 8, val2.as_deref())
            .await
            .unwrap()
            .as_deref(),
        Some(b"SHARD__A".as_slice())
    );
    assert_eq!(
        store.payload_gets.load(Ordering::SeqCst),
        gets_after_cold,
        "unchanged strong ETag must reuse payload bytes across generation advance"
    );
    assert_eq!(store.not_modified_304s.load(Ordering::SeqCst), 1);
    assert_eq!(store.unchanged_checks.load(Ordering::SeqCst), 1);

    // Changed strong ETag across generation advance: fetches fresh B bytes.
    store.put(
        "https://example.test/zarr/u/0",
        b"UNSHARD_B",
        Some("\"s-b\""),
        None,
    );
    store.put(
        "https://example.test/zarr/s/0",
        b"SHARD__BidxB",
        Some("\"sh-b\""),
        None,
    );
    let a3 = base.with_revision(&rev(3));
    assert_eq!(
        a3.get("u/0").await.unwrap().as_deref(),
        Some(b"UNSHARD_B".as_slice())
    );
    let (idx3, _, val3) = a3
        .get_suffix_with_size_and_validator("s/0", 4)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(idx3, b"idxB");
    assert_eq!(
        a3.get_range_validated("s/0", 0, 8, val3.as_deref())
            .await
            .unwrap()
            .as_deref(),
        Some(b"SHARD__B".as_slice())
    );
    assert_eq!(
        store.payload_gets.load(Ordering::SeqCst),
        gets_after_cold + 3
    );

    // 2. Weak ETag, Last-Modified-only, and absent validator must NEVER authorize reuse across generation advance.
    for (idx, (tag, lm)) in [
        (Some("W/\"weak-same\""), None),
        (None, Some("Wed, 21 Oct 2015 07:28:00 GMT")),
        (None, None),
    ]
    .into_iter()
    .enumerate()
    {
        let u_key = format!("weak_u/{idx}");
        let s_key = format!("weak_s/{idx}");
        let u_uri = format!("https://example.test/zarr/{u_key}");
        let s_uri = format!("https://example.test/zarr/{s_key}");
        store.put(&u_uri, b"EQUAL_A!", tag, lm);
        store.put(&s_uri, b"PAYL_AAAidx1", tag, lm);

        let g_a = base.with_revision(&rev(10 + idx as u64 * 2));
        assert_eq!(
            g_a.get(&u_key).await.unwrap().as_deref(),
            Some(b"EQUAL_A!".as_slice())
        );
        assert_eq!(
            g_a.get_with_validator(&u_key).await.unwrap().unwrap().1,
            encode_remote_validator(tag, lm)
        );
        let external = g_a
            .get_external_with_validator(
                &u_uri,
                cogzilla_zarr::store::ExternalRead::Whole { max_bytes: 8 },
            )
            .await
            .unwrap()
            .unwrap();
        assert_eq!(external.validator.as_deref(), tag.or(lm));
        assert_eq!(external.last_modified_secs, lm.map(|_| 1_445_412_480));
        let (_, _, sv_a) = g_a
            .get_suffix_with_size_and_validator(&s_key, 4)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            g_a.get_range_validated(&s_key, 0, 8, sv_a.as_deref())
                .await
                .unwrap()
                .as_deref(),
            Some(b"PAYL_AAA".as_slice())
        );

        // Replace with equal-length B keeping the exact same weak/LM/absent headers.
        store.put(&u_uri, b"EQUAL_B!", tag, lm);
        store.put(&s_uri, b"PAYL_BBBidx1", tag, lm);

        // A bypass must retain metadata from the same fresh read.
        assert_eq!(
            g_a.uncached()
                .get_with_validator(&u_key)
                .await
                .unwrap()
                .unwrap(),
            (b"EQUAL_B!".to_vec(), encode_remote_validator(tag, lm))
        );
        let gets_before = store.payload_gets.load(Ordering::SeqCst);
        let g_b = base.with_revision(&rev(11 + idx as u64 * 2));
        assert_eq!(
            g_b.get(&u_key).await.unwrap().as_deref(),
            Some(b"EQUAL_B!".as_slice())
        );
        let (_, _, sv_b) = g_b
            .get_suffix_with_size_and_validator(&s_key, 4)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            g_b.get_range_validated(&s_key, 0, 8, sv_b.as_deref())
                .await
                .unwrap()
                .as_deref(),
            Some(b"PAYL_BBB".as_slice())
        );
        assert_eq!(
            store.payload_gets.load(Ordering::SeqCst),
            gets_before + 3,
            "weak/LM/absent validator case {idx} must re-fetch unsharded + shard index + shard payload"
        );
    }
}

#[tokio::test]
async fn decoded_chunk_publication_rejects_stale_clear_epoch_and_stale_source_revision_1986() {
    use crate::zarr::cache::{DataGeneration, RootObject, ZarrRootRevision};

    let store = MemoryByteStore::new();
    let caches = Arc::new(ZarrCaches::default());
    let base =
        ByteStoreZarrAdapter::from_url("https://example.test/zarr", store, Arc::clone(&caches))
            .unwrap();
    let root = ZarrRootRevision::Remote {
        object: RootObject::ZarrJson,
        validator: Arc::from("\"etag-fixed\""),
    };
    let rev1 = ZarrSourceRevision::Mutable {
        root: root.clone(),
        data_generation: DataGeneration(1),
    };
    let rev2 = ZarrSourceRevision::Mutable {
        root,
        data_generation: DataGeneration(2),
    };
    let a1 = base.with_revision(&rev1);
    let a2 = base.with_revision(&rev2);

    // 1. Clear-only race (same source revision): barrier-held decode must not refill cleared cache.
    let tok_before_clear = a1.decoded_chunk_token();
    let entered = Arc::new(tokio::sync::Notify::new());
    let release = Arc::new(tokio::sync::Notify::new());
    let a1_task = a1.clone();
    let entered_t = Arc::clone(&entered);
    let release_t = Arc::clone(&release);
    let worker = tokio::spawn(async move {
        entered_t.notify_one();
        release_t.notified().await;
        a1_task.put_decoded_chunk_at(
            "c/0/0",
            tok_before_clear,
            Arc::new(ValidatedChunkEntry::unvalidated(b"OLD_EPOCH".to_vec())),
        );
    });
    entered.notified().await;
    caches.decoded_chunks.clear();
    release.notify_one();
    worker.await.unwrap();
    assert!(
        a1.get_decoded_chunk("c/0/0").is_none(),
        "stale clear-epoch write must not refill cleared cache even on identical revision"
    );

    // 2. Source-revision advance without cache clear: old revision completion cannot populate new revision.
    let epoch_before = caches.decoded_chunks.clear_epoch();
    let tok_r1 = a1.decoded_chunk_token();
    let tok_r2 = a2.decoded_chunk_token();
    assert_eq!(tok_r1.clear_epoch, tok_r2.clear_epoch);
    a1.put_decoded_chunk_at(
        "c/0/0",
        tok_r1,
        Arc::new(ValidatedChunkEntry::unvalidated(b"REV1_BYTES".to_vec())),
    );
    assert_eq!(caches.decoded_chunks.clear_epoch(), epoch_before);
    assert!(
        a2.get_decoded_chunk_at("c/0/0", tok_r2).is_none(),
        "rev1 decoded publication must not become visible in rev2"
    );
}

#[tokio::test]
async fn parquet_inner_adapter_forwards_range_validator_and_virtual_preflight_delegates() {
    struct PolicyValidatedStore;
    impl ZarrStore for PolicyValidatedStore {
        fn get<'a>(&'a self, _key: &'a str) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
            Box::pin(async { Ok(None) })
        }
        fn get_range_with_validator<'a>(
            &'a self,
            _key: &'a str,
            start: u64,
            end: u64,
        ) -> BoxFuture<'a, Result<Option<cogzilla_zarr::store::RangeWithValidator>, ZarrError>>
        {
            let slice = b"0123456789"[start as usize..end as usize].to_vec();
            Box::pin(async move { Ok(Some((slice, Some("etag-v1".into())))) })
        }
        fn check_external_uri(&self, uri: &str) -> Result<(), ZarrError> {
            if uri.starts_with("https://allowed.example/") {
                Ok(())
            } else {
                Err(ZarrError::Forbidden(uri.to_string()))
            }
        }
    }

    let virtual_adapter: ByteStoreZarrAdapter<MemoryByteStore> =
        ByteStoreZarrAdapter::Virtual(Arc::new(PolicyValidatedStore));
    assert!(
        virtual_adapter
            .check_external_uri("https://allowed.example/a.nc")
            .is_ok()
    );
    assert!(matches!(
        virtual_adapter.check_external_uri("https://blocked.example/a.nc"),
        Err(ZarrError::Forbidden(_))
    ));

    let parq_inner = virtual_adapter.uncached_ranges();
    let (bytes, validator) = parq_inner
        .get_range_with_validator("c/0/0", 2, 6)
        .await
        .unwrap()
        .expect("range bytes");
    assert_eq!(bytes, b"2345");
    assert_eq!(validator.as_deref(), Some("etag-v1"));
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[tokio::test]
async fn waiting_range_reader_receives_error_and_can_retry() {
    use super::super::cache::RangeClaim;
    use futures_util::FutureExt;

    let store = MemoryByteStore::new();
    let caches = ZarrCaches::new();
    let uri = "mem://bucket/shard";
    store.insert(uri, Bytes::from_static(b"data"));
    let key = Arc::from(scoped_range_cache_key(uri, None, 0, 4));
    let Some(RangeClaim::Owner(owner)) = caches.remote_chunks.claim_many(uri, &[key]).pop() else {
        panic!("expected cold range owner");
    };
    let read = || store_get_ranges(&store, &caches, uri, None, &[(0, 4)], false);
    let mut follower = Box::pin(read());
    assert!(follower.as_mut().now_or_never().is_none());
    owner.finish_err(Arc::new(IoError::HttpStatus {
        url: uri.into(),
        status: 503,
    }));
    let err = follower
        .now_or_never()
        .expect("follower still waiting")
        .unwrap_err();
    assert!(matches!(err, ZarrError::UpstreamError { detail, .. } if detail.contains("503")));
    assert_eq!(store.requests(), 0);
    assert_eq!(caches.remote_chunks.inflight_len(), 0);
    assert_eq!(read().await.unwrap(), vec![Some(b"data".to_vec())]);
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[tokio::test]
async fn speculative_budget_bounds_suffix_reads_and_releases_credit() {
    use futures_util::FutureExt;

    #[derive(Clone)]
    struct SuffixStore;

    impl ByteStore for SuffixStore {
        async fn get_suffix(
            &self,
            uri: &str,
            len: u64,
        ) -> Result<Option<cogzilla_io::RangeResponse>, IoError> {
            if uri.ends_with("/held") {
                assert_eq!(len, SPECULATIVE_MAX_BYTES + 4);
                return std::future::pending().await;
            }
            if uri.ends_with("/error") {
                assert_eq!(len, SPECULATIVE_MAX_BYTES + 4);
                return Err(IoError::HttpStatus {
                    url: uri.into(),
                    status: 503,
                });
            }
            if uri.ends_with("/success") {
                assert_eq!(len, SPECULATIVE_MAX_BYTES + 4);
            } else {
                assert_eq!(len, 4);
            }
            Ok(Some(cogzilla_io::RangeResponse {
                bytes: if len == 4 {
                    Bytes::from_static(b"tail")
                } else {
                    Bytes::from_static(b"bodytail")
                },
                total_size: Some(8),
                etag: None,
                last_modified: None,
            }))
        }

        async fn get_range(
            &self,
            _: &str,
            _: u64,
            _: u64,
        ) -> Result<cogzilla_io::RangeResponse, IoError> {
            unreachable!()
        }

        async fn get_size(&self, _: &str) -> Result<Option<u64>, IoError> {
            unreachable!()
        }

        async fn get_bytes_capped(&self, _: &str, _: usize) -> Result<Bytes, IoError> {
            unreachable!()
        }
    }

    let caches = Arc::new(ZarrCaches::new());
    let adapter =
        ByteStoreZarrAdapter::from_url("mem://bucket", SuffixStore, Arc::clone(&caches)).unwrap();
    let reserve = |bytes| {
        caches
            .shard_indexes
            .try_reserve_speculative(bytes, SPECULATIVE_INFLIGHT_BUDGET)
    };
    let other_probes = reserve(SPECULATIVE_INFLIGHT_BUDGET - SPECULATIVE_MAX_BYTES).unwrap();
    let mut held = adapter.get_shard_index_tail("a/held", 4, 1, 4, 64);
    assert!(held.as_mut().now_or_never().is_none());
    assert!(reserve(1).is_none());

    let footer = adapter
        .get_shard_index_tail("b/bounded", 4, 1, 4, 64)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        (footer.start, footer.raw.as_slice()),
        (4, b"tail".as_slice())
    );
    assert_eq!(
        adapter.get_suffix_with_size("b/normal", 4).await.unwrap(),
        Some((b"tail".to_vec(), 8))
    );
    drop(held);
    drop(other_probes);
    assert!(reserve(SPECULATIVE_INFLIGHT_BUDGET).is_some());

    adapter
        .get_shard_index_tail("d/success", 4, 1, 4, 64)
        .await
        .unwrap()
        .unwrap();
    assert!(reserve(SPECULATIVE_INFLIGHT_BUDGET).is_some());

    assert!(
        adapter
            .get_shard_index_tail("c/error", 4, 1, 4, 64)
            .await
            .is_err()
    );
    assert!(reserve(SPECULATIVE_INFLIGHT_BUDGET).is_some());
}

#[tokio::test]
async fn external_icechunk_reads_capture_the_target_etag() {
    use cogzilla_zarr::store::ExternalRead;
    let origin = MemoryByteStore::new();
    let uri = "https://assets.example/chunk";
    origin.insert(uri, vec![0, 1, 2, 3]);
    let adapter = ByteStoreZarrAdapter::from_url(
        "https://repo.example/snapshot",
        origin.clone(),
        Arc::new(ZarrCaches::default()),
    )
    .unwrap();
    for data in [[0, 1, 2, 3], [4, 5, 6, 7]] {
        origin.insert(uri, data.to_vec());
        let etag = origin.get_range(uri, 0, 1).await.unwrap().etag.unwrap();
        for request in [
            ExternalRead::Range { offset: 2, len: 2 },
            ExternalRead::Suffix(2),
        ] {
            let result = adapter
                .get_external_with_validator(uri, request)
                .await
                .unwrap()
                .unwrap();
            assert_eq!(result.validator.as_ref(), Some(&etag));
            assert_eq!(result.bytes, data[2..]);
            assert_eq!(result.total_size, Some(4));
        }
    }
}

#[tokio::test]
async fn external_suffix_uses_absolute_uri_and_supports_size_probes() {
    let store = MemoryByteStore::new();
    let uri = "https://data.example/shard";
    store.insert(uri, b"external".to_vec());
    store.insert(format!("mem://repo/{uri}"), b"wrong".to_vec());
    let adapter =
        ByteStoreZarrAdapter::from_url("mem://repo", store, Arc::new(ZarrCaches::default()))
            .unwrap();
    for (n, expected) in [(0, ""), (3, "nal"), (30, "external")] {
        assert_eq!(
            adapter.get_external_suffix_with_size(uri, n).await.unwrap(),
            Some((expected.as_bytes().to_vec(), 8))
        );
    }
}

#[tokio::test]
async fn shard_prefix_uses_response_bounds_and_validator_over_cached_size_3262() {
    let store = MemoryByteStore::new();
    let caches = Arc::new(ZarrCaches::new());
    let adapter =
        ByteStoreZarrAdapter::from_url("https://example.org/a", store.clone(), caches).unwrap();
    let uri = "https://example.org/a/c/0";
    store.insert(uri, b"old".as_slice());
    assert_eq!(adapter.size("c/0").await.unwrap(), Some(3));
    let (_, _, old) = adapter
        .get_shard_index_prefix("c/0", 2)
        .await
        .unwrap()
        .unwrap();
    assert!(adapter.shard_prefix_matches("c/0", old.as_deref()));

    store.insert(uri, b"new version".as_slice());
    store.reset_counters();
    let (index, size, new) = adapter
        .get_shard_index_prefix("c/0", 2)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(index, b"ne");
    assert_eq!(size, Some(11));
    assert_eq!(store.requests(), 1);
    assert_eq!(store.bytes_read(), 2);
    assert!(new.is_some());
    assert_ne!(new, old);
    assert!(!adapter.shard_prefix_matches("c/0", old.as_deref()));
    assert!(adapter.shard_prefix_matches("c/0", new.as_deref()));
    assert!(matches!(
        adapter
            .get_range_validated("c/0", 2, 5, old.as_deref())
            .await,
        Err(ZarrError::SourceChanged { .. })
    ));
}

#[tokio::test]
async fn start_index_decoded_hits_without_raw_cache_3262() {
    let meta = cogzilla_zarr::ArrayMeta::from_v3_value(&serde_json::json!({
        "zarr_format": 3, "node_type": "array", "data_type": "uint8",
        "shape": [1, 1], "dimension_names": ["y", "x"], "fill_value": 0,
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1, 1]}},
        "codecs": [{"name": "sharding_indexed", "configuration": {
            "index_location": "start", "chunk_shape": [1, 1], "codecs": ["bytes"],
            "index_codecs": [{"name": "bytes", "configuration": {"endian": "little"}}]
        }}]
    }))
    .unwrap();
    let request = cogzilla_zarr::ChunkWindowRequest::new("", &meta, 0, 0, 1, 1);
    let store = MemoryByteStore::new();
    let mut shard: Vec<_> = [16u64, 1].into_iter().flat_map(u64::to_le_bytes).collect();
    shard.push(73);
    store.insert("https://example.org/a/c/0/0", shard);
    let caches = Arc::new(ZarrCaches::with_split_budgets(0, 4096, 0));
    let adapter =
        ByteStoreZarrAdapter::from_url("https://example.org/a", store.clone(), caches.clone())
            .unwrap();

    for (policy, adapter) in [
        ("full", adapter.clone()),
        ("bypass object GET", adapter.uncached()),
        ("bypass range and index", adapter.uncached_ranges()),
    ] {
        caches.clear();
        store.reset_counters();
        for expected_requests in [2, 0] {
            let window = request.read_chunk_window(&adapter).await.unwrap();
            let band = window.blocks[0].as_ref().unwrap();
            assert_eq!(band.data.as_u8_slice().unwrap(), &[73]);
            assert!(caches.remote_chunks.is_empty());
            assert_eq!(caches.decoded_chunks.len(), 1);
            assert_eq!(store.requests(), expected_requests, "{policy}");
            store.reset_counters();
        }
    }
}

#[tokio::test]
async fn ignored_range_shard_uses_bounded_whole_response_3262() {
    #[derive(Clone)]
    struct WholeOnly;
    impl ByteStore for WholeOnly {
        async fn get_range(
            &self,
            uri: &str,
            offset: u64,
            len: u64,
        ) -> Result<cogzilla_io::RangeResponse, IoError> {
            assert_eq!((offset, len), (0, 16));
            Err(IoError::RangeNotSupported { url: uri.into() })
        }
        async fn get_size(&self, _: &str) -> Result<Option<u64>, IoError> {
            panic!("unexpected HEAD")
        }
        async fn get_suffix(
            &self,
            _: &str,
            _: u64,
        ) -> Result<Option<cogzilla_io::RangeResponse>, IoError> {
            unreachable!()
        }
        async fn get_bytes_capped(&self, _: &str, cap: usize) -> Result<Bytes, IoError> {
            assert_eq!(cap, cogzilla_zarr::MAX_DECODED_CHUNK_BYTES);
            let mut shard: Vec<_> = [16u64, 1].into_iter().flat_map(u64::to_le_bytes).collect();
            shard.push(73);
            Ok(shard.into())
        }
    }
    let adapter = ByteStoreZarrAdapter::from_url(
        "https://example.org/a",
        WholeOnly,
        Arc::new(ZarrCaches::new()),
    )
    .unwrap();
    let meta = cogzilla_zarr::ArrayMeta::from_v3_value(&serde_json::json!({
        "zarr_format":3,"node_type":"array","data_type":"uint8","shape":[1],
        "chunk_grid":{"name":"regular","configuration":{"chunk_shape":[1]}},
        "fill_value":0,
        "codecs":[{"name":"sharding_indexed","configuration":{
            "index_location":"start","chunk_shape":[1],"codecs":["bytes"],"index_codecs":[{"name":"bytes","configuration":{"endian":"little"}}]
        }}]
    })).unwrap();
    let cfg = cogzilla_zarr::ShardingConfig::from_meta(&meta)
        .unwrap()
        .unwrap();
    let cache = cogzilla_zarr::ShardIndexCache::new();
    for _ in 0..2 {
        let value = cogzilla_zarr::sharding::read_sharded_inner_chunk(
            &adapter,
            "",
            &meta,
            &cfg,
            &cache,
            &[0],
        )
        .await
        .unwrap();
        assert_eq!(value, Some(vec![73]));
    }
}
