use super::*;
use crate::cache::{RawBlockCache, SingleflightBlockCache};
use crate::store::{CogStore, fetch_cog_blocks_with_store, open_cog_with_store};

/// Build a minimal uncompressed tiled TIFF in memory.
///
/// Supports:
/// - `ifd_offset_override`: place the IFD past 128 KiB to test lazy sparse `NeedRange` fetch.
/// - `planar_rgba`: 4-band planar RGBA (`ExtraSamples = 2`, unassociated alpha) where tile 0
///   has known color + alpha values (half transparent, half opaque).
/// - `with_mask_ifd`: 1-band uint8 TIFF + internal 1-bit transparency `mask_ifd` (subfile type 4).
fn build_test_tiff(
    ifd_offset_override: Option<usize>,
    planar_rgba: bool,
    with_mask_ifd: bool,
) -> Vec<u8> {
    use cogzilla_tiff::fixture::RawTiffBuilder;
    let (tw, th, px) = (16u32, 16u32, 256usize);
    if planar_rgba {
        let mut tile_a = vec![255u8; px];
        tile_a[..px / 2].fill(0);
        let mut b = RawTiffBuilder::new(tw, th)
            .bands(4)
            .photometric(2)
            .planar(2)
            .extra_samples(2)
            .sample_format(1)
            .tiled(tw, th)
            .tiles_bytes(vec![
                vec![100u8; px],
                vec![150u8; px],
                vec![200u8; px],
                tile_a,
            ]);
        if let Some(off) = ifd_offset_override {
            b = b.ifd_at_tail(off);
        }
        return b.build();
    }
    let mut b = RawTiffBuilder::new(tw, th)
        .tiled(tw, th)
        .pixels_bytes(vec![77u8; px]);
    if let Some(off) = ifd_offset_override {
        b = b.ifd_at_tail(off);
    }
    if with_mask_ifd {
        let mut mask_data = vec![0xFFu8; px / 8];
        mask_data[..px / 16].fill(0x00);
        b = b.page(
            RawTiffBuilder::new(tw, th)
                .new_subfile_type(4)
                .bps(1)
                .photometric(4)
                .tiled(tw, th)
                .pixels_bytes(mask_data),
        );
    }
    b.build()
}

#[tokio::test]
async fn memory_byte_store_suffix_size_capped_and_coalesced_ranges() {
    let store = Arc::new(MemoryByteStore::new());
    let data: Vec<u8> = (0..200_000u32).map(|i| (i & 0xFF) as u8).collect();
    store.insert("mem://blob.bin", data.clone());
    store.insert("mem://tiny.bin", vec![1u8, 2, 3, 4, 5]);

    // 1. get_suffix when object > suffix_len
    let suf = store
        .get_suffix("mem://blob.bin", 1024)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(suf.total_size, Some(200_000));
    assert_eq!(suf.bytes.as_ref(), &data[200_000 - 1024..]);

    // 2. get_suffix when object < suffix_len
    let suf_tiny = store
        .get_suffix("mem://tiny.bin", 1024)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(suf_tiny.total_size, Some(5));
    assert_eq!(suf_tiny.bytes.as_ref(), &[1u8, 2, 3, 4, 5]);

    // 3. get_size present & missing
    assert_eq!(
        store.get_size("mem://blob.bin").await.unwrap(),
        Some(200_000)
    );
    assert_eq!(store.get_size("mem://missing.bin").await.unwrap(), None);

    // 4. get_bytes_capped enforces limit
    assert_eq!(
        store
            .get_bytes_capped("mem://tiny.bin", 5)
            .await
            .unwrap()
            .as_ref(),
        &[1u8, 2, 3, 4, 5]
    );
    assert!(matches!(
        store.get_bytes_capped("mem://tiny.bin", 4).await,
        Err(IoError::ResponseTooLarge {
            limit: 4,
            actual: Some(5)
        })
    ));

    // 5. Coalesced get_ranges merges nearby ranges (gap <= 64 KiB) and keeps distant ones separate
    store.reset_counters();
    let reqs = vec![
        TileByteReq {
            slot: 10,
            offset: 100,
            len: 50,
        },
        TileByteReq {
            slot: 20,
            offset: 200,
            len: 50,
        }, // 50 B gap -> coalesced with first
        TileByteReq {
            slot: 30,
            offset: 150_000,
            len: 64,
        }, // > 64 KiB gap -> separate span
    ];
    let out = store.get_ranges("mem://blob.bin", &reqs, 4).await.unwrap();
    assert_eq!(out.len(), 3);
    assert_eq!(out[0].as_ref(), &data[100..150]);
    assert_eq!(out[1].as_ref(), &data[200..250]);
    assert_eq!(out[2].as_ref(), &data[150_000..150_064]);
    // Only 2 underlying range requests for 3 tiles, and bounded byte amplification!
    assert_eq!(store.requests(), 2);
    assert_eq!(store.bytes_read(), (250 - 100) + 64);
}

#[tokio::test]
async fn open_cog_with_store_one_rtt_and_sparse_trailing_ifd() {
    let store = MemoryByteStore::new();

    // 1. Standard COG (IFD at offset 8): opens in exactly 1 RTT
    let cog_bytes = build_test_tiff(None, false, false);
    store.insert("mem://cog.tif", cog_bytes);
    let opened = open_cog_with_store(&store, "mem://cog.tif", 1)
        .await
        .unwrap();
    assert_eq!(store.requests(), 1);
    assert_eq!(opened.index.ifds[0].width, 16);
    assert_eq!(opened.index.ifds[0].height, 16);

    // 2. Non-COG TIFF with IFD past 128 KiB: 1st speculative 128 KiB read + 1 lazy NeedRange seek = 2 RTTs
    store.reset_counters();
    let trailing_bytes = build_test_tiff(Some(200 * 1024), false, false);
    store.insert("mem://trailing.tif", trailing_bytes);
    let opened_trailing = open_cog_with_store(&store, "mem://trailing.tif", 2)
        .await
        .unwrap();
    assert_eq!(store.requests(), 2);
    assert_eq!(opened_trailing.index.ifds[0].width, 16);
}

#[tokio::test]
async fn masked_and_planar_alpha_decode_parity_with_cog_store() {
    let mem_store = MemoryByteStore::new();
    let cog_store = CogStore::new(4 * 1024 * 1024);
    let cache = Arc::new(SingleflightBlockCache::new(4 * 1024 * 1024));
    let raw_cache = Arc::new(RawBlockCache::new(2 * 1024 * 1024));

    // A. Internal 1-bit mask_ifd parity
    let masked_bytes = build_test_tiff(None, false, true);
    let masked_path = std::env::temp_dir().join(format!(
        "byte_store_masked_parity_{}.tif",
        std::process::id()
    ));
    std::fs::write(&masked_path, &masked_bytes).unwrap();
    mem_store.insert("mem://masked.tif", masked_bytes);

    let cog_local = cog_store
        .open_uri(masked_path.to_str().unwrap())
        .await
        .unwrap();
    let cog_mem = open_cog_with_store(&mem_store, "mem://masked.tif", 10)
        .await
        .unwrap();

    let local_tiles = cog_store
        .get_blocks(&cog_local, 0, &[Some(0)])
        .await
        .unwrap();
    let mem_tiles = fetch_cog_blocks_with_store::<_, true>(
        &mem_store,
        &cache,
        Some(&raw_cache),
        &cog_mem,
        0,
        &[0],
        4,
    )
    .await
    .unwrap();

    let lb = local_tiles[0].as_ref().unwrap().bands[0]
        .data
        .as_f32_slice()
        .unwrap();
    let mb = mem_tiles[0].as_ref().unwrap().bands[0]
        .data
        .as_f32_slice()
        .unwrap();
    assert_eq!(lb.len(), mb.len());
    // Top half NaN (masked), bottom half 77.0 (valid)
    for i in 0..128 {
        assert!(
            lb[i].is_nan() && mb[i].is_nan(),
            "pixel {i} should be masked"
        );
    }
    for i in 128..256 {
        assert_eq!(lb[i], 77.0);
        assert_eq!(mb[i], 77.0);
    }
    let _ = std::fs::remove_file(&masked_path);

    // B. Planar RGBA alpha-plane parity
    let planar_bytes = build_test_tiff(None, true, false);
    let planar_path = std::env::temp_dir().join(format!(
        "byte_store_planar_parity_{}.tif",
        std::process::id()
    ));
    std::fs::write(&planar_path, &planar_bytes).unwrap();
    mem_store.insert("mem://planar.tif", planar_bytes);

    let cog_local_p = cog_store
        .open_uri(planar_path.to_str().unwrap())
        .await
        .unwrap();
    let cog_mem_p = open_cog_with_store(&mem_store, "mem://planar.tif", 11)
        .await
        .unwrap();

    let local_p = cog_store
        .get_blocks(&cog_local_p, 0, &[Some(0)])
        .await
        .unwrap();
    let mem_p = fetch_cog_blocks_with_store::<_, true>(
        &mem_store,
        &cache,
        Some(&raw_cache),
        &cog_mem_p,
        0,
        &[0],
        4,
    )
    .await
    .unwrap();

    let lbp = local_p[0].as_ref().unwrap().bands[0]
        .data
        .as_f32_slice()
        .unwrap();
    let mbp = mem_p[0].as_ref().unwrap().bands[0]
        .data
        .as_f32_slice()
        .unwrap();
    assert_eq!(lbp.len(), mbp.len());
    for i in 0..128 {
        assert!(
            lbp[i].is_nan() && mbp[i].is_nan(),
            "planar pixel {i} should be masked by alpha=0"
        );
    }
    for i in 128..256 {
        assert_eq!(lbp[i], 100.0);
        assert_eq!(mbp[i], 100.0);
    }
    let _ = std::fs::remove_file(&planar_path);
}

fn is_not_found_error(err: &IoError) -> bool {
    match err.root() {
        IoError::HttpStatus { status: 404, .. } => true,
        IoError::Fs(io_err) => io_err.kind() == std::io::ErrorKind::NotFound,
        _ => false,
    }
}

fn is_too_large_error(err: &IoError) -> bool {
    matches!(err.root(), IoError::ResponseTooLarge { .. })
}

/// Reusable `ByteStore` contract conformance suite (#1021).
///
/// Exercises size/head, range reads (start, middle, end, clamped past EOF, zero-length),
/// suffix reads, capped full reads, coalesced multi-range reads, missing-URI handling,
/// and `store_id()` invariants against any `ByteStore` implementation.
async fn assert_byte_store_conformance<S: ByteStore>(
    store: &S,
    uri: &str,
    expected: &[u8],
    missing_uri: &str,
) {
    assert!(
        expected.len() >= 64,
        "conformance fixture must be at least 64 bytes"
    );
    let total = expected.len() as u64;

    // 1. store_id() is non-zero and preserved across Clone
    let id = store.store_id();
    assert_ne!(id, 0, "ByteStore::store_id() must be non-zero");
    assert_eq!(
        store.clone().store_id(),
        id,
        "ByteStore::store_id() must be preserved across Clone"
    );

    // 2. get_size / head matches expected length
    assert_eq!(
        store.get_size(uri).await.unwrap(),
        Some(total),
        "get_size() must match expected payload length"
    );

    // 3. get_range: start, middle, end, clamped past EOF, past-EOF empty, zero-length
    let start = store.get_range(uri, 0, 16).await.unwrap();
    assert_eq!(start.bytes.as_ref(), &expected[..16]);

    let mid_off = (expected.len() / 2) as u64;
    let mid = store.get_range(uri, mid_off, 32).await.unwrap();
    assert_eq!(
        mid.bytes.as_ref(),
        &expected[mid_off as usize..mid_off as usize + 32]
    );

    let end_off = total - 16;
    let end = store.get_range(uri, end_off, 16).await.unwrap();
    assert_eq!(end.bytes.as_ref(), &expected[expected.len() - 16..]);

    let clamped_off = total - 8;
    let clamped = store.get_range(uri, clamped_off, 64).await.unwrap();
    assert_eq!(clamped.bytes.as_ref(), &expected[expected.len() - 8..]);

    let past_eof = store.get_range(uri, total + 128, 16).await.unwrap();
    assert!(
        past_eof.bytes.is_empty(),
        "get_range starting past EOF must return empty bytes"
    );

    let zero_len = store.get_range(uri, 10, 0).await.unwrap();
    assert!(
        zero_len.bytes.is_empty(),
        "zero-length get_range must return empty bytes"
    );

    assert!(matches!(
        store.get_range(uri, u64::MAX, 1).await,
        Err(IoError::InvalidUri(_))
    ));
    assert!(matches!(
        store.get_range_validated(uri, u64::MAX - 1, 2, None).await,
        Err(IoError::InvalidUri(_))
    ));
    let overflow = TileByteReq {
        slot: 0,
        offset: u64::MAX,
        len: 1,
    };
    assert!(matches!(
        store.get_ranges(uri, &[overflow], 1).await,
        Err(IoError::InvalidUri(_))
    ));

    // 4. get_suffix (when supported by backend)
    if let Some(suf) = store.get_suffix(uri, 24).await.unwrap() {
        assert_eq!(suf.total_size, Some(total));
        assert_eq!(suf.bytes.as_ref(), &expected[expected.len() - 24..]);
    }
    if let Some(suf_all) = store.get_suffix(uri, total + 64).await.unwrap() {
        assert_eq!(suf_all.total_size, Some(total));
        assert_eq!(suf_all.bytes.as_ref(), expected);
    }

    // 5. get_bytes_capped full read + cap enforcement
    let full = store.get_bytes_capped(uri, expected.len()).await.unwrap();
    assert_eq!(full.as_ref(), expected);
    let too_small = store.get_bytes_capped(uri, expected.len() - 1).await;
    assert!(
        too_small.as_ref().is_err_and(is_too_large_error),
        "expected ResponseTooLarge/limit error when max_bytes < payload length, got {too_small:?}"
    );

    // 6. get_ranges preserves input order and slices accurately
    let reqs = [
        TileByteReq {
            slot: 0,
            offset: total - 12,
            len: 12,
        },
        TileByteReq {
            slot: 1,
            offset: 0,
            len: 10,
        },
        TileByteReq {
            slot: 2,
            offset: mid_off,
            len: 18,
        },
    ];
    let batch = store.get_ranges(uri, &reqs, 2).await.unwrap();
    assert_eq!(batch.len(), 3);
    assert_eq!(batch[0].as_ref(), &expected[expected.len() - 12..]);
    assert_eq!(batch[1].as_ref(), &expected[..10]);
    assert_eq!(
        batch[2].as_ref(),
        &expected[mid_off as usize..mid_off as usize + 18]
    );

    // 7. Missing URI returns NotFound (404 or fs::ErrorKind::NotFound)
    let missing_range = store.get_range(missing_uri, 0, 16).await;
    assert!(
        missing_range.as_ref().is_err_and(is_not_found_error),
        "expected NotFound for missing URI get_range, got {missing_range:?}"
    );
    let missing_full = store.get_bytes_capped(missing_uri, 1024).await;
    assert!(
        missing_full.as_ref().is_err_and(is_not_found_error),
        "expected NotFound for missing URI get_bytes_capped, got {missing_full:?}"
    );
    assert_eq!(
        store.get_size(missing_uri).await.unwrap(),
        None,
        "get_size(missing) must return Ok(None) across all ByteStore backends"
    );
}

#[tokio::test]
async fn byte_store_conformance_memory_byte_store() {
    let store1 = MemoryByteStore::new();
    let store2 = MemoryByteStore::new();
    assert_ne!(
        store1.store_id(),
        store2.store_id(),
        "distinct MemoryByteStore instances must have distinct store_id()"
    );

    let payload: Vec<u8> = (0..4096u32).map(|i| ((i * 31 + 7) & 0xFF) as u8).collect();
    store1.insert("mem://conformance/blob.bin", payload.clone());

    assert_byte_store_conformance(
        &store1,
        "mem://conformance/blob.bin",
        &payload,
        "mem://conformance/does_not_exist.bin",
    )
    .await;
}

#[tokio::test]
async fn byte_store_conformance_cog_store_local_file() {
    let store1 = CogStore::new(4 * 1024 * 1024);
    let store2 = CogStore::new(4 * 1024 * 1024);
    assert_ne!(
        store1.store_id(),
        store2.store_id(),
        "distinct CogStore instances must have distinct store_id()"
    );
    let mem = MemoryByteStore::new();
    assert_ne!(
        store1.store_id(),
        mem.store_id(),
        "CogStore and MemoryByteStore store_id() spaces must be disjoint"
    );

    let payload: Vec<u8> = (0..4096u32).map(|i| ((i * 17 + 3) & 0xFF) as u8).collect();
    let tmp_path = std::env::temp_dir().join(format!(
        "cogzilla_byte_store_conformance_{}.bin",
        std::process::id()
    ));
    let missing_path = std::env::temp_dir().join(format!(
        "cogzilla_byte_store_conformance_missing_{}.bin",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&missing_path);
    std::fs::write(&tmp_path, &payload).unwrap();

    let src = crate::backend::CogSource::open_local(&tmp_path).unwrap();
    assert!(src.get_range("", u64::MAX, 1).await.is_err());
    assert!(
        src.get_range_validated("", u64::MAX, 1, None)
            .await
            .is_err()
    );
    assert!(
        src.get_range("", u64::MAX - 1, 1)
            .await
            .unwrap()
            .bytes
            .is_empty()
    );
    assert_byte_store_conformance(
        &store1,
        tmp_path.to_str().unwrap(),
        &payload,
        missing_path.to_str().unwrap(),
    )
    .await;

    let _ = std::fs::remove_file(&tmp_path);
}

#[test]
fn explicit_suffix_range_and_validator_matching_1401() {
    assert_eq!(explicit_suffix_range(0, 64), None);
    assert_eq!(explicit_suffix_range(1000, 0), None);
    assert_eq!(explicit_suffix_range(1000, 64), Some((936, 999)));
    assert_eq!(explicit_suffix_range(32, 64), Some((0, 31)));

    let known = KnownObjectSize {
        size: 1000,
        etag: Some("\"v1\"".into()),
        last_modified: Some("Mon, 01 Jan 2026 00:00:00 GMT".into()),
    };
    // Exact match with exposed Content-Range and matching ETag.
    assert!(known_size_response_matches(
        &known,
        64,
        64,
        Some(1000),
        Some("\"v1\""),
        None
    ));
    // CORS-hidden Content-Range (None) still accepted when length + validator match.
    assert!(known_size_response_matches(
        &known, 64, 64, None, None, None
    ));
    // Mismatched byte length, resized Content-Range, or changed ETag/Last-Modified triggers fallback.
    assert!(!known_size_response_matches(
        &known,
        64,
        63,
        Some(1000),
        Some("\"v1\""),
        None
    ));
    assert!(!known_size_response_matches(
        &known,
        64,
        64,
        Some(2000),
        Some("\"v1\""),
        None
    ));
    assert!(!known_size_response_matches(
        &known,
        64,
        64,
        Some(1000),
        Some("\"v2\""),
        None
    ));
    assert!(!known_size_response_matches(
        &known,
        64,
        64,
        Some(1000),
        None,
        Some("Tue, 02 Jan 2026 00:00:00 GMT")
    ));
}

#[test]
fn ignored_range_200_cap_bounds_small_and_large_requests_1383() {
    assert_eq!(
        ignored_range_200_cap(0),
        DEFAULT_MAX_IGNORED_RANGE_200_BYTES
    );
    assert_eq!(
        ignored_range_200_cap(128 * 1024),
        DEFAULT_MAX_IGNORED_RANGE_200_BYTES
    );
    assert_eq!(ignored_range_200_cap(8 * 1024 * 1024), 8 * 1024 * 1024);
    assert_eq!(
        ignored_range_200_cap(u64::MAX),
        HARD_MAX_IGNORED_RANGE_200_BYTES
    );
}

#[derive(Clone)]
struct MockRangeStore {
    resp: RangeResponse,
}

impl ByteStore for MockRangeStore {
    async fn get_range(
        &self,
        _uri: &str,
        _offset: u64,
        _len: u64,
    ) -> Result<RangeResponse, IoError> {
        Ok(self.resp.clone())
    }

    async fn get_suffix(
        &self,
        _uri: &str,
        _suffix_len: u64,
    ) -> Result<Option<RangeResponse>, IoError> {
        Ok(None)
    }

    async fn get_size(&self, _uri: &str) -> Result<Option<u64>, IoError> {
        Ok(self.resp.total_size)
    }

    async fn get_bytes_capped(&self, _uri: &str, _max_bytes: usize) -> Result<Bytes, IoError> {
        Ok(self.resp.bytes.clone())
    }
}

#[tokio::test]
async fn get_ranges_rejects_known_total_truncation_and_honors_eof_1685() {
    let val = RemoteValidator {
        etag: Some("\"v1\"".into()),
        last_modified: None,
    };
    let reqs = [
        TileByteReq {
            slot: 0,
            offset: 4,
            len: 4,
        },
        TileByteReq {
            slot: 1,
            offset: 10,
            len: 4,
        }, // overlaps EOF at 12 (expects 2)
        TileByteReq {
            slot: 2,
            offset: 16,
            len: 4,
        }, // wholly past EOF (expects 0)
    ];

    // 1. Known total_size=12, full span 4..12 (8 bytes) returned -> exact slices + EOF clip + empty.
    let ok_store = MockRangeStore {
        resp: RangeResponse {
            bytes: Bytes::from_static(b"456789ab"),
            etag: Some("\"v1\"".into()),
            last_modified: None,
            total_size: Some(12),
        },
    };
    for out in [
        ok_store.get_ranges("https://ex/a", &reqs, 2).await.unwrap(),
        ok_store
            .get_ranges_validated("https://ex/a", &reqs, 2, Some(&val))
            .await
            .unwrap(),
    ] {
        assert_eq!(out[0].as_ref(), b"4567");
        assert_eq!(out[1].as_ref(), b"ab");
        assert!(out[2].is_empty());
    }

    // 2. Known total_size=12, truncated to 2 bytes -> retryable Transport error on both paths.
    let trunc_store = MockRangeStore {
        resp: RangeResponse {
            bytes: Bytes::from_static(b"45"),
            etag: Some("\"v1\"".into()),
            last_modified: None,
            total_size: Some(12),
        },
    };
    let err = trunc_store
        .get_ranges("https://user:pass@ex/a?sig=secret", &reqs[..1], 2)
        .await
        .unwrap_err();
    assert!(matches!(err, IoError::Transport(_)));
    assert!(
        !err.to_string().contains("secret") && !err.to_string().contains("pass"),
        "truncation error must redact credentials/query: {err}"
    );
    assert!(matches!(
        trunc_store
            .get_ranges_validated("https://ex/a", &reqs[..1], 2, Some(&val))
            .await,
        Err(IoError::Transport(_))
    ));

    // 3. Unknown total_size=None with full coverage -> exact slices on both paths (#1677).
    let unknown_full_reqs = [
        TileByteReq {
            slot: 0,
            offset: 4,
            len: 4,
        },
        TileByteReq {
            slot: 1,
            offset: 10,
            len: 4,
        },
    ];
    let unknown_ok_store = MockRangeStore {
        resp: RangeResponse {
            bytes: Bytes::from_static(b"456789abcd"),
            etag: Some("\"v1\"".into()),
            last_modified: None,
            total_size: None,
        },
    };
    for out in [
        unknown_ok_store
            .get_ranges("https://ex/a", &unknown_full_reqs, 2)
            .await
            .unwrap(),
        unknown_ok_store
            .get_ranges_validated("https://ex/a", &unknown_full_reqs, 2, Some(&val))
            .await
            .unwrap(),
    ] {
        assert_eq!(out[0].as_ref(), b"4567");
        assert_eq!(out[1].as_ref(), b"abcd");
    }

    // 4. Unknown total_size=None with short/truncated span -> retryable Transport error on
    //    both paths instead of leniently returning truncated or empty bytes (#1677).
    let unknown_short_store = MockRangeStore {
        resp: RangeResponse {
            bytes: Bytes::from_static(b"45"),
            etag: Some("\"v1\"".into()),
            last_modified: None,
            total_size: None,
        },
    };
    let err = unknown_short_store
        .get_ranges("https://user:pass@ex/a?sig=secret", &reqs[..1], 2)
        .await
        .unwrap_err();
    assert!(matches!(err, IoError::Transport(_)));
    assert!(
        !err.to_string().contains("secret") && !err.to_string().contains("pass"),
        "unknown-total truncation error must redact credentials/query: {err}"
    );
    assert!(matches!(
        unknown_short_store
            .get_ranges_validated("https://ex/a", &reqs[..1], 2, Some(&val))
            .await,
        Err(IoError::Transport(_))
    ));
    // Second item completely past the returned span also fails with Transport (not empty Ok).
    let unknown_partial_span_store = MockRangeStore {
        resp: RangeResponse {
            bytes: Bytes::from_static(b"4567"),
            etag: Some("\"v1\"".into()),
            last_modified: None,
            total_size: None,
        },
    };
    assert!(matches!(
        unknown_partial_span_store
            .get_ranges("https://ex/a", &unknown_full_reqs, 2)
            .await,
        Err(IoError::Transport(_))
    ));
    assert!(matches!(
        unknown_partial_span_store
            .get_ranges_validated("https://ex/a", &unknown_full_reqs, 2, Some(&val))
            .await,
        Err(IoError::Transport(_))
    ));
}

#[tokio::test]
async fn pinned_tail_reader_open_handles_not_found_and_min_file_size_on_suffix_fast_path() {
    #[derive(Clone)]
    enum SuffixOutcome {
        Ok(RangeResponse),
        Http404,
        FsNotFound,
        Http500,
    }

    #[derive(Clone)]
    struct SuffixMockStore {
        outcome: SuffixOutcome,
    }

    impl ByteStore for SuffixMockStore {
        async fn get_range(
            &self,
            _uri: &str,
            _offset: u64,
            _len: u64,
        ) -> Result<RangeResponse, IoError> {
            unreachable!("suffix fast path should not fall back to get_range")
        }

        async fn get_size(&self, _uri: &str) -> Result<Option<u64>, IoError> {
            unreachable!("suffix fast path should not fall back to get_size")
        }

        async fn get_bytes_capped(&self, _uri: &str, _max_bytes: usize) -> Result<Bytes, IoError> {
            unreachable!("suffix fast path should not call get_bytes_capped")
        }

        async fn get_suffix(
            &self,
            uri: &str,
            _suffix_len: u64,
        ) -> Result<Option<RangeResponse>, IoError> {
            match &self.outcome {
                SuffixOutcome::Ok(rr) => Ok(Some(rr.clone())),
                SuffixOutcome::Http404 => Err(IoError::HttpStatus {
                    status: 404,
                    url: uri.to_string(),
                }),
                SuffixOutcome::FsNotFound => Err(IoError::Fs(std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    "missing",
                ))),
                SuffixOutcome::Http500 => Err(IoError::HttpStatus {
                    status: 500,
                    url: uri.to_string(),
                }),
            }
        }
    }

    // 404 and Fs(NotFound) on get_suffix return Ok(None).
    for outcome in [SuffixOutcome::Http404, SuffixOutcome::FsNotFound] {
        let store = SuffixMockStore { outcome };
        let opened =
            PinnedTailReader::open(&store, "https://ex/missing.parquet", 64, 12, None, None)
                .await
                .expect("NotFound should map to Ok(None)");
        assert!(opened.is_none());
    }

    // Non-404 errors still propagate.
    let store_500 = SuffixMockStore {
        outcome: SuffixOutcome::Http500,
    };
    assert!(matches!(
        PinnedTailReader::open(&store_500, "https://ex/err.parquet", 64, 12, None, None).await,
        Err(IoError::HttpStatus { status: 500, .. })
    ));

    // Too-small object on get_suffix fast path returns InvalidZone instead of Ok(Some(...)),
    // and charges ReadBudget for the fetched bytes.
    let small_store = SuffixMockStore {
        outcome: SuffixOutcome::Ok(RangeResponse {
            bytes: Bytes::from_static(b"ab"),
            etag: Some("\"v1\"".into()),
            last_modified: None,
            total_size: Some(2),
        }),
    };
    let mut budget = ReadBudget {
        max_bytes: 1024,
        ..Default::default()
    };
    let err = PinnedTailReader::open(
        &small_store,
        "https://ex/small.parquet",
        64,
        12,
        None,
        Some(&mut budget),
    )
    .await
    .unwrap_err();
    assert!(
        matches!(err, IoError::InvalidZone(_)),
        "expected InvalidZone, got {err:?}"
    );
    assert_eq!(budget.remaining(), 1022);

    // Valid object >= min_file_size opens via suffix fast path.
    let ok_store = SuffixMockStore {
        outcome: SuffixOutcome::Ok(RangeResponse {
            bytes: Bytes::from_static(b"0123456789abcdefghij"),
            etag: Some("\"v1\"".into()),
            last_modified: None,
            total_size: Some(20),
        }),
    };
    let reader = PinnedTailReader::open(&ok_store, "https://ex/ok.parquet", 64, 12, None, None)
        .await
        .unwrap()
        .expect("valid object should open");
    assert_eq!(reader.file_size, 20);
}
