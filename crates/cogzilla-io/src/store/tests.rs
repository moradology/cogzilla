use super::*;

/// Unique scratch directory removed on drop (even when the test panics).
struct TmpDir(std::path::PathBuf);

impl TmpDir {
    fn new(tag: &str) -> Self {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("{tag}-{}-{id}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl std::ops::Deref for TmpDir {
    type Target = std::path::Path;
    fn deref(&self) -> &std::path::Path {
        &self.0
    }
}

impl AsRef<std::path::Path> for TmpDir {
    fn as_ref(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for TmpDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Build a minimal sparse 1-tile tiled TIFF in memory with the given tile size, bit depth,
/// and TIFF SampleFormat (1=uint, 2=int, 3=float). `TileByteCounts` is 0 so the buffer is
/// ~200 bytes regardless of tile dimensions.
fn build_sparse_tiled_tiff(tile_dim: u32, bits_per_sample: u16, sample_format: u16) -> Vec<u8> {
    cogzilla_tiff::fixture::RawTiffBuilder::new(tile_dim, tile_dim)
        .bps(bits_per_sample)
        .sample_format(sample_format)
        .tiled(tile_dim, tile_dim)
        .tiles_bytes(vec![Vec::new()])
        .build()
}

fn write_sparse_tiled_tiff(
    path: &std::path::Path,
    tile_dim: u32,
    bits_per_sample: u16,
    sample_format: u16,
) {
    std::fs::write(
        path,
        build_sparse_tiled_tiff(tile_dim, bits_per_sample, sample_format),
    )
    .unwrap();
}

#[tokio::test]
async fn decoded_bytes_cap_uses_exact_bytes_per_sample_for_f64_and_i8() {
    let dir = TmpDir::new("cogzilla-io-cap-475");

    // Float64 (8 bytes/sample), 512x512 tiles => 2 MiB per block.
    // 129 blocks = 258 MiB > 256 MiB cap => must be refused (previously under-counted as 129 MiB).
    let f64_path = dir.join("sparse_f64.tif");
    write_sparse_tiled_tiff(&f64_path, 512, 64, 3);
    let store = CogStore::new(4 * 1024 * 1024);
    let f64_cog = store.open_uri(&f64_path.to_string_lossy()).await.unwrap();
    assert_eq!(
        f64_cog.index.ifds[0].sample_type,
        cogzilla_raster::SampleType::Float64
    );
    let over_cap = vec![Some(0u32); 129];
    let err = store
        .get_blocks(&f64_cog, 0, &over_cap)
        .await
        .expect_err("expected 256 MiB decoded-bytes cap error for 129 Float64 blocks");
    assert!(
        err.to_string().contains("256 MiB"),
        "expected 256 MiB decoded-bytes cap error for 129 Float64 blocks, got: {err}"
    );
    // 128 blocks = exactly 256 MiB => must succeed.
    let at_cap = vec![Some(0u32); 128];
    assert!(store.get_blocks(&f64_cog, 0, &at_cap).await.is_ok());

    // Int8 decodes into BandData::F32 (4 bytes/sample), 512x512 tiles => 1 MiB per block.
    // 257 blocks = 257 MiB > 256 MiB cap => must be refused; 256 blocks = 256 MiB => ok.
    let i8_path = dir.join("sparse_i8.tif");
    write_sparse_tiled_tiff(&i8_path, 512, 8, 2);
    let i8_cog = store.open_uri(&i8_path.to_string_lossy()).await.unwrap();
    assert_eq!(
        i8_cog.index.ifds[0].sample_type,
        cogzilla_raster::SampleType::Int8
    );
    let i8_over = vec![Some(0u32); 257];
    assert!(
        store.get_blocks(&i8_cog, 0, &i8_over).await.is_err(),
        "257 Int8 blocks decode to 257 MiB of BandData::F32 and must exceed the 256 MiB cap"
    );
    let i8_at = vec![Some(0u32); 256];
    assert!(store.get_blocks(&i8_cog, 0, &i8_at).await.is_ok());

    // Uint8 decodes into compact BandData::U8 (1 byte/sample), 512x512 tiles => 256 KiB/block.
    // 300 blocks = 75 MiB <= 256 MiB cap => must succeed.
    let u8_path = dir.join("sparse_u8.tif");
    write_sparse_tiled_tiff(&u8_path, 512, 8, 1);
    let u8_cog = store.open_uri(&u8_path.to_string_lossy()).await.unwrap();
    assert_eq!(
        u8_cog.index.ifds[0].sample_type,
        cogzilla_raster::SampleType::Uint8
    );
    let u8_blocks = vec![Some(0u32); 300];
    assert!(store.get_blocks(&u8_cog, 0, &u8_blocks).await.is_ok());

    // Int32 decodes into BandData::F64 (8 bytes/sample), 512x512 tiles => 2 MiB/block.
    // 129 blocks = 258 MiB > 256 MiB cap => must be refused.
    let i32_path = dir.join("sparse_i32.tif");
    write_sparse_tiled_tiff(&i32_path, 512, 32, 2);
    let i32_cog = store.open_uri(&i32_path.to_string_lossy()).await.unwrap();
    assert_eq!(
        i32_cog.index.ifds[0].sample_type,
        cogzilla_raster::SampleType::Int32
    );
    assert!(
        store.get_blocks(&i32_cog, 0, &over_cap).await.is_err(),
        "129 Int32 blocks decode to 258 MiB of BandData::F64 and must exceed the 256 MiB cap"
    );
}

#[tokio::test]
async fn generic_pipeline_enforces_block_count_and_decoded_bytes_caps() {
    let store = crate::byte_store::MemoryByteStore::new();
    store.insert("mem://u8.tif", build_sparse_tiled_tiff(256, 8, 1));
    store.insert("mem://f64.tif", build_sparse_tiled_tiff(512, 64, 3));

    let cache = Arc::new(SingleflightBlockCache::new(4 * 1024 * 1024));
    let u8_cog = open_cog_with_store(&store, "mem://u8.tif", 1)
        .await
        .unwrap();
    let f64_cog = open_cog_with_store(&store, "mem://f64.tif", 2)
        .await
        .unwrap();

    // Exceeding MAX_BLOCKS_PER_REQUEST (512) must be rejected before any I/O.
    let over_blocks = vec![0u32; MAX_BLOCKS_PER_REQUEST + 1];
    let err =
        fetch_cog_blocks_with_store::<_, true>(&store, &cache, None, &u8_cog, 0, &over_blocks, 4)
            .await
            .expect_err("expected 512 source block cap error");
    assert!(
        matches!(
            err.root(),
            IoError::LimitExceeded {
                limit: 512,
                actual: 513,
                ..
            }
        ),
        "expected IoError::LimitExceeded for >512 blocks, got {err:?}"
    );
    assert_eq!(err.kind(), crate::ErrorKind::LimitExceeded);
    assert!(
        err.to_string().contains("512 source blocks"),
        "unexpected error for >512 blocks: {err}"
    );

    // Exactly MAX_BLOCKS_PER_REQUEST (512) Uint8 256x256 blocks (32 MiB) must succeed.
    let at_blocks = vec![0u32; MAX_BLOCKS_PER_REQUEST];
    assert!(
        fetch_cog_blocks_with_store::<_, true>(&store, &cache, None, &u8_cog, 0, &at_blocks, 4)
            .await
            .is_ok()
    );

    // 129 Float64 512x512 blocks = 258 MiB > 256 MiB decoded-bytes cap must be rejected.
    let over_decoded = vec![0u32; 129];
    let err =
        fetch_cog_blocks_with_store::<_, true>(&store, &cache, None, &f64_cog, 0, &over_decoded, 4)
            .await
            .expect_err("expected 256 MiB decoded-bytes cap error");
    assert!(
        matches!(err.root(), IoError::LimitExceeded { .. }),
        "expected IoError::LimitExceeded for >256 MiB decoded bytes, got {err:?}"
    );
    assert_eq!(err.kind(), crate::ErrorKind::LimitExceeded);
    assert!(
        err.to_string().contains("256 MiB"),
        "unexpected error for >256 MiB decoded bytes: {err}"
    );

    // 128 Float64 512x512 blocks = exactly 256 MiB must succeed.
    let at_decoded = vec![0u32; 128];
    assert!(
        fetch_cog_blocks_with_store::<_, true>(&store, &cache, None, &f64_cog, 0, &at_decoded, 4,)
            .await
            .is_ok()
    );
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[test]
fn cog_store_instances_have_distinct_ids_and_isolated_credential_caches() {
    let store_a = CogStore::new(1024 * 1024);
    let store_b = CogStore::new(1024 * 1024);
    let store_a_clone = store_a.clone();

    assert_ne!(store_a.store_id(), store_b.store_id());
    assert_eq!(store_a.store_id(), store_a_clone.store_id());

    assert!(!Arc::ptr_eq(
        store_a.dynamic_creds_cache(),
        store_b.dynamic_creds_cache()
    ));
    assert!(!Arc::ptr_eq(
        store_a.gcs_token_cache(),
        store_b.gcs_token_cache()
    ));
    assert!(!Arc::ptr_eq(
        store_a.azure_token_cache(),
        store_b.azure_token_cache()
    ));
    assert!(Arc::ptr_eq(
        store_a.dynamic_creds_cache(),
        store_a_clone.dynamic_creds_cache()
    ));
    assert!(Arc::ptr_eq(
        store_a.gcs_token_cache(),
        store_a_clone.gcs_token_cache()
    ));
    assert!(Arc::ptr_eq(
        store_a.azure_token_cache(),
        store_a_clone.azure_token_cache()
    ));

    let s3_a = store_a.open_source("s3://bucket-a/key.tif").expect("s3 a");
    let s3_b = store_b.open_source("s3://bucket-a/key.tif").expect("s3 b");
    match (&s3_a, &s3_b) {
        (
            CogSource::RemoteS3 {
                dynamic_creds: dc_a,
                ..
            },
            CogSource::RemoteS3 {
                dynamic_creds: dc_b,
                ..
            },
        ) => {
            assert!(Arc::ptr_eq(dc_a, store_a.dynamic_creds_cache()));
            assert!(Arc::ptr_eq(dc_b, store_b.dynamic_creds_cache()));
            assert!(!Arc::ptr_eq(dc_a, dc_b));
        }
        _ => panic!("expected RemoteS3 sources"),
    }

    let gs_a = store_a.open_source("gs://bucket-a/key.tif").expect("gs a");
    let gs_b = store_b.open_source("gs://bucket-a/key.tif").expect("gs b");
    match (&gs_a, &gs_b) {
        (
            CogSource::RemoteGcs {
                token_cache: tc_a, ..
            },
            CogSource::RemoteGcs {
                token_cache: tc_b, ..
            },
        ) => {
            assert!(Arc::ptr_eq(tc_a, store_a.gcs_token_cache()));
            assert!(Arc::ptr_eq(tc_b, store_b.gcs_token_cache()));
            assert!(!Arc::ptr_eq(tc_a, tc_b));
        }
        _ => panic!("expected RemoteGcs sources"),
    }

    let az_a = store_a
        .open_source("az://acct/container/key.tif")
        .expect("az a");
    let az_b = store_b
        .open_source("az://acct/container/key.tif")
        .expect("az b");
    match (&az_a, &az_b) {
        (
            CogSource::RemoteAzure {
                token_cache: tc_a, ..
            },
            CogSource::RemoteAzure {
                token_cache: tc_b, ..
            },
        ) => {
            assert!(Arc::ptr_eq(tc_a, store_a.azure_token_cache()));
            assert!(Arc::ptr_eq(tc_b, store_b.azure_token_cache()));
            assert!(!Arc::ptr_eq(tc_a, tc_b));
        }
        _ => panic!("expected RemoteAzure sources"),
    }
}

#[test]
fn cog_store_and_cloud_configs_debug_and_default() {
    let store = CogStore::new(1024 * 1024);
    let dbg = format!("{store:?}");
    assert!(dbg.contains("CogStore"));
    assert!(dbg.contains("invalidation_epoch"));

    let gcs = crate::cloud::GcsConfig {
        bearer_token: Some("super-secret-gcs-token".into()),
        ..Default::default()
    };
    let gcs_dbg = format!("{gcs:?}");
    assert!(gcs_dbg.contains("GcsConfig"));
    assert!(gcs_dbg.contains("has_bearer_token: true"));
    assert!(!gcs_dbg.contains("super-secret-gcs-token"));

    let az = crate::cloud::AzureConfig {
        access_key: Some("super-secret-az-key".into()),
        ..Default::default()
    };
    let az_dbg = format!("{az:?}");
    assert!(az_dbg.contains("AzureConfig"));
    assert!(az_dbg.contains("has_access_key: true"));
    assert!(!az_dbg.contains("super-secret-az-key"));
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[tokio::test]
async fn clear_open_uris_during_inflight_open_does_not_poison_cache() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    let tiff_bytes = Arc::new(build_sparse_tiled_tiff(256, 8, 1));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    let first_started = Arc::new(tokio::sync::Notify::new());
    let first_proceed = Arc::new(tokio::sync::Notify::new());
    let hits = Arc::new(std::sync::atomic::AtomicUsize::new(0));

    let srv_started = Arc::clone(&first_started);
    let srv_proceed = Arc::clone(&first_proceed);
    let srv_hits = Arc::clone(&hits);
    let srv_bytes = Arc::clone(&tiff_bytes);

    let server = tokio::spawn(async move {
        for req_idx in 0..2usize {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut req_buf = [0u8; 2048];
            let _ = sock.read(&mut req_buf).await.unwrap();
            let hit = srv_hits.fetch_add(1, Ordering::SeqCst);
            if req_idx == 0 {
                srv_started.notify_one();
                srv_proceed.notified().await;
            }
            let etag = if hit == 0 { "\"v1\"" } else { "\"v2\"" };
            let total = srv_bytes.len();
            let header = format!(
                "HTTP/1.1 206 Partial Content\r\n\
                     Content-Type: image/tiff\r\n\
                     ETag: {etag}\r\n\
                     Content-Range: bytes 0-{}/{total}\r\n\
                     Content-Length: {total}\r\n\
                     Connection: close\r\n\r\n",
                total - 1
            );
            sock.write_all(header.as_bytes()).await.unwrap();
            sock.write_all(&srv_bytes).await.unwrap();
            let _ = sock.shutdown().await;
        }
    });

    let store = Arc::new(CogStore::new(1024 * 1024));
    let uri = format!("http://{addr}/scene.tif");

    let s1 = Arc::clone(&store);
    let u1 = uri.clone();
    let h1 = tokio::spawn(async move { s1.open_uri(&u1).await.unwrap() });

    first_started.notified().await;
    // Clear open URIs while the first open is still in flight.
    store.clear_open_uris();
    first_proceed.notify_one();

    let cog_v1 = h1.await.unwrap();
    assert_eq!(
        cog_v1.validator.as_ref().and_then(|v| v.etag.as_deref()),
        Some("\"v1\"")
    );

    // Next open MUST miss the cache and re-fetch v2 rather than returning stale v1.
    let cog_v2 = store.open_uri(&uri).await.unwrap();
    assert_eq!(
        cog_v2.validator.as_ref().and_then(|v| v.etag.as_deref()),
        Some("\"v2\"")
    );
    assert_ne!(cog_v1.id, cog_v2.id);
    assert_eq!(hits.load(Ordering::SeqCst), 2);

    server.await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn run_heavy_cpu_holds_permit_until_blocking_closure_finishes_after_cancel() {
    let store = Arc::new(CogStore::new(1024 * 1024));
    let initial_permits = store.heavy_cpu_sem.available_permits();
    assert!(initial_permits >= 1);

    let (started_tx, started_rx) = tokio::sync::oneshot::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();

    let store_c = Arc::clone(&store);
    let handle = tokio::spawn(async move {
        store_c
            .run_heavy_cpu(move || {
                let _ = started_tx.send(());
                let _ = release_rx.recv();
            })
            .await
    });

    // Wait until the blocking closure is actively running on Tokio's blocking pool.
    started_rx.await.unwrap();
    assert_eq!(
        store.heavy_cpu_sem.available_permits(),
        initial_permits - 1,
        "permit must be acquired while blocking closure runs"
    );

    // Cancel and drop the outer async task while the blocking closure is still blocked.
    handle.abort();
    let _ = handle.await;

    // Permit MUST remain held until the blocking closure actually exits!
    assert_eq!(
        store.heavy_cpu_sem.available_permits(),
        initial_permits - 1,
        "permit must stay held after outer future cancellation while blocking work continues"
    );

    // Unblock the closure and verify the permit is released once the blocking work finishes.
    release_tx.send(()).unwrap();
    let deadline = std::time::Instant::now() + Duration::from_secs(2);
    while store.heavy_cpu_sem.available_permits() != initial_permits {
        assert!(
            std::time::Instant::now() < deadline,
            "permit was not released after blocking closure completed"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(store.heavy_cpu_sem.available_permits(), initial_permits);
}

#[test]
fn range_gap_threshold_from_lookup_parses_clamps_and_falls_back() {
    assert_eq!(
        range_gap_threshold_bytes_from_lookup(&|_| None),
        DEFAULT_RANGE_GAP_KB * 1024
    );
    assert_eq!(
        range_gap_threshold_bytes_from_lookup(&|k| {
            (k == RANGE_GAP_KB_ENV).then(|| " 64 ".into())
        }),
        64 * 1024
    );
    assert_eq!(
        range_gap_threshold_bytes_from_lookup(&|k| { (k == RANGE_GAP_KB_ENV).then(|| "0".into()) }),
        0
    );
    assert_eq!(
        range_gap_threshold_bytes_from_lookup(&|k| {
            (k == RANGE_GAP_KB_ENV).then(|| "4096".into())
        }),
        MAX_RANGE_GAP_KB * 1024
    );
    assert_eq!(
        range_gap_threshold_bytes_from_lookup(&|k| {
            (k == RANGE_GAP_KB_ENV).then(|| "bogus".into())
        }),
        DEFAULT_RANGE_GAP_KB * 1024
    );
}

#[test]
fn block_indices_for_window_covers_tiled_planar_and_stripped_layouts() {
    let base_bytes = build_sparse_tiled_tiff(256, 8, 1);

    // 1. Tiled chunky: 1000x800 with 256x256 tiles -> 4 across x 4 down.
    let mut chunky_idx = parse_cog(&base_bytes).unwrap();
    let mut ifd = chunky_idx.ifds[0].clone();
    ifd.width = 1000;
    ifd.height = 800;
    ifd.tile_width = 256;
    ifd.tile_height = 256;
    ifd.tiles_across = 4;
    ifd.tiles_down = 4;
    ifd.planar_config = cogzilla_tiff::PlanarConfig::Chunky;
    ifd.samples_per_pixel = 3;
    ifd.is_stripped = false;
    chunky_idx.ifds = Arc::from([ifd]);
    let chunky = OpenedCog::from_index(1, "mem://chunky.tif", chunky_idx);

    // Single interior tile (tx=1, ty=1 -> idx 5).
    assert_eq!(
        chunky.block_indices_for_window(0, 256, 256, 512, 512),
        vec![5]
    );
    // Straddling 2x2 tiles (tx=0..=1, ty=1..=2 -> row 1: 4, 5; row 2: 8, 9).
    assert_eq!(
        chunky.block_indices_for_window(0, 200, 300, 400, 600),
        vec![4, 5, 8, 9]
    );
    // Window exceeding image bounds clamps cleanly to right/bottom edge.
    assert_eq!(
        chunky.block_indices_for_window(0, 900, 700, 5000, 5000),
        vec![11, 15]
    );
    // Empty, inverted, out-of-bounds, and invalid IFD windows return empty.
    assert!(
        chunky
            .block_indices_for_window(0, 100, 100, 100, 200)
            .is_empty()
    );
    assert!(
        chunky
            .block_indices_for_window(0, 300, 100, 200, 200)
            .is_empty()
    );
    assert!(
        chunky
            .block_indices_for_window(0, 1000, 0, 1200, 100)
            .is_empty()
    );
    assert!(
        chunky
            .block_indices_for_window(99, 0, 0, 100, 100)
            .is_empty()
    );

    // 2. Tiled planar: 512x512 with 256x256 tiles (2x2 = 4 per plane), 3 bands.
    let mut planar_idx = parse_cog(&base_bytes).unwrap();
    let mut ifd = planar_idx.ifds[0].clone();
    ifd.width = 512;
    ifd.height = 512;
    ifd.tile_width = 256;
    ifd.tile_height = 256;
    ifd.tiles_across = 2;
    ifd.tiles_down = 2;
    ifd.planar_config = cogzilla_tiff::PlanarConfig::Planar;
    ifd.layout.planar_config = cogzilla_tiff::PlanarConfig::Planar;
    ifd.samples_per_pixel = 3;
    ifd.layout.samples_per_pixel = 3;
    ifd.is_stripped = false;
    ifd.layout.is_stripped = false;
    planar_idx.ifds = Arc::from([ifd]);
    let planar = OpenedCog::from_index(2, "mem://planar.tif", planar_idx);
    // Bottom-right tile (tx=1, ty=1 -> xy=3) across 3 planes: 3, 7, 11.
    assert_eq!(
        planar.block_indices_for_window(0, 256, 256, 512, 512),
        vec![3, 7, 11]
    );

    // 3. Stripped chunky: 500x100 with 32 rows per strip -> 1 across x 4 strips.
    let mut stripped_idx = parse_cog(&base_bytes).unwrap();
    let mut ifd = stripped_idx.ifds[0].clone();
    ifd.width = 500;
    ifd.height = 100;
    ifd.tile_width = 500;
    ifd.tile_height = 32;
    ifd.tiles_across = 1;
    ifd.tiles_down = 4;
    ifd.planar_config = cogzilla_tiff::PlanarConfig::Chunky;
    ifd.samples_per_pixel = 1;
    ifd.is_stripped = true;
    stripped_idx.ifds = Arc::from([ifd]);
    let stripped = OpenedCog::from_index(3, "mem://stripped.tif", stripped_idx);
    // Rows 30..70 touch strips 0 (0..32), 1 (32..64), and 2 (64..96).
    assert_eq!(
        stripped.block_indices_for_window(0, 10, 30, 200, 70),
        vec![0, 1, 2]
    );
}

#[test]
fn cog_store_builder_configures_caches_allowlist_and_coalescing() {
    let allowlist =
        crate::allowlist::UrlAllowlist::new(vec!["https://example.com/public/".to_string()], false);
    let store = CogStore::builder()
        .cache_mb(32)
        .raw_cache_mb(8)
        .allowlist(allowlist)
        .range_coalescing(false)
        .build();

    assert_eq!(store.cache.current_bytes(), 0);
    assert_eq!(store.raw_cache.current_bytes(), 0);
    assert!(store.disk_cache.is_none());
    assert!(
        store
            .allowlist()
            .check_url("https://example.com/public/a.tif")
            .is_ok()
    );
    assert!(
        store
            .allowlist()
            .check_url("https://evil.example/a.tif")
            .is_err()
    );
}

#[tokio::test]
async fn byte_store_validated_ranges_use_configured_gap_and_span() {
    use crate::byte_store::ByteStore;
    use crate::test_http::{MockHttpServer, MockResponse};

    let server = MockHttpServer::spawn(|req| {
        assert_eq!(req.header("if-match"), Some("\"v1\""));
        MockResponse::range_bytes(&req, b"0123456789").header("ETag", "\"v1\"")
    })
    .await;
    let mut store = CogStore::new(1024);
    store.range_coalescer = Arc::new(crate::coalescer::RemoteRangeCoalescer::new(
        Duration::ZERO,
        1,
        4,
    ));
    let reqs = [7, 4, 2, 0].map(|offset| TileByteReq {
        slot: 0,
        offset,
        len: 1,
    });
    let validator = crate::RemoteValidator {
        etag: Some("\"v1\"".into()),
        last_modified: None,
    };
    let bytes = store
        .get_ranges_validated(&server.url(), &reqs, 4, Some(&validator))
        .await
        .unwrap();
    assert_eq!(bytes.concat(), b"7420");
    // The span cap splits at offset 4 and the gap threshold splits at offset 7.
    assert_eq!(server.hits(), 3);
}

#[tokio::test]
async fn byte_store_batch_read_observes_atomic_replace_while_opened_cog_stays_pinned() {
    use crate::byte_store::ByteStore;

    let dir = TmpDir::new("cogzilla-io-pinned-batch");
    let path = dir.join("pinned.tif");
    let replacement = dir.join("pinned.tif.new");
    let original = build_sparse_tiled_tiff(16, 8, 1);
    std::fs::write(&path, &original).unwrap();

    let store = CogStore::new(1024 * 1024);
    let uri = path.to_string_lossy().to_string();
    let cog = store.open_uri(&uri).await.unwrap();

    let replaced = b"REPLACED_LOCAL_FILE_BYTES";
    std::fs::write(&replacement, replaced).unwrap();
    std::fs::rename(&replacement, &path).unwrap();

    // Fresh URI-addressed ByteStore reads observe the replaced local path (#3400),
    // while the already-opened COG handle continues to read from its own pinned fd.
    let scalar = store
        .get_range_validated(&uri, 0, 16, None)
        .await
        .unwrap()
        .bytes;
    let batch = store
        .get_ranges_validated(
            &uri,
            &[TileByteReq {
                slot: 0,
                offset: 0,
                len: 16,
            }],
            1,
            None,
        )
        .await
        .unwrap();
    assert_eq!(scalar.as_ref(), &replaced[..16]);
    assert_eq!(batch[0].as_ref(), scalar.as_ref());
    let blocks = store.get_blocks(&cog, 0, &[Some(0)]).await.unwrap();
    assert!(blocks[0].is_some());
}

#[tokio::test]
async fn byte_store_coalesced_singleton_range_tracks_upstream_wait() {
    use crate::byte_store::ByteStore;
    use crate::test_http::{MockHttpServer, MockResponse};
    use crate::upstream_wait::{UpstreamWaitTracker, scope_upstream_wait};

    let server = MockHttpServer::spawn_async(|req| async move {
        tokio::time::sleep(Duration::from_millis(40)).await;
        MockResponse::range_bytes(&req, b"0123456789")
    })
    .await;
    let store = CogStore::new(1024).with_range_coalesce_window(Duration::from_millis(5));
    let tracker = Arc::new(UpstreamWaitTracker::new());
    let reqs = [TileByteReq {
        slot: 0,
        offset: 2,
        len: 4,
    }];
    let bytes = scope_upstream_wait(
        Arc::clone(&tracker),
        store.get_ranges_validated(&server.url(), &reqs, 1, None),
    )
    .await
    .unwrap();
    assert_eq!(bytes[0].as_ref(), b"2345");
    assert!(
        tracker.elapsed() >= Duration::from_millis(25),
        "expected coalesced singleton range to record upstream wait, got {:?}",
        tracker.elapsed()
    );
}

#[tokio::test]
async fn byte_range_conversions_with_memory_byte_store_and_cog_store() {
    use crate::ByteRange;
    use crate::byte_store::{ByteStore, MemoryByteStore};
    use crate::test_store::tile_reqs;

    let payload = b"0123456789abcdefghijklmnopqrstuvwxyz";
    let r1 = ByteRange::from_start_end(4, 10).unwrap();
    let r2 = ByteRange::from_offset_len(10, 6).unwrap();
    let r_empty = ByteRange::from_start_end(12, 12).unwrap();
    let r3 = ByteRange::from_start_end(30, 36).unwrap();

    // 1. MemoryByteStore (offset, len) via ByteRange::to_offset_len and ByteStore::get_byte_range*
    let mem = MemoryByteStore::new();
    mem.insert("mem://blob.bin", payload.as_slice());
    for range in [r1, r2, r_empty, r3] {
        let (offset, len) = range.to_offset_len();
        let resp = mem.get_range("mem://blob.bin", offset, len).await.unwrap();
        let typed = mem.get_byte_range("mem://blob.bin", range).await.unwrap();
        let validated = mem
            .get_byte_range_validated("mem://blob.bin", range, None)
            .await
            .unwrap();
        let expected = &payload[range.start as usize..range.end as usize];
        assert_eq!(&resp.bytes[..], expected);
        assert_eq!(&typed.bytes[..], expected);
        assert_eq!(&validated.bytes[..], expected);
    }
    // Reversed ByteRange (constructed via pub fields) is rejected consistently with ZarrStore
    let reversed = ByteRange { start: 8, end: 4 };
    assert!(matches!(
        mem.get_byte_range("mem://blob.bin", reversed).await,
        Err(IoError::InvalidUri(ref msg)) if msg.contains("reversed")
    ));
    assert!(matches!(
        mem.get_byte_range_validated("mem://blob.bin", reversed, None).await,
        Err(IoError::InvalidUri(ref msg)) if msg.contains("reversed")
    ));

    // 2. CogStore get_byte_range & get_ranges on a local file
    let tmp_path =
        std::env::temp_dir().join(format!("cogzilla-io-byte-range-{}.bin", std::process::id()));
    std::fs::write(&tmp_path, payload).unwrap();
    let uri = tmp_path.to_str().unwrap();

    let store = CogStore::builder().range_coalescing(false).build();

    let single = store.get_byte_range(uri, r1).await.unwrap();
    assert_eq!(&single.bytes[..], b"456789");

    // Empty slice returns empty vec
    assert!(store.get_ranges(uri, &[], 8).await.unwrap().is_empty());

    // Multi-range preserves caller order + empty ranges
    let reqs = tile_reqs(&[r3, r_empty, r1, r2].map(|r| (r.start, (r.end - r.start) as u32)));
    let batch = store.get_ranges(uri, &reqs, 8).await.unwrap();
    assert_eq!(&batch[0][..], b"uvwxyz");
    assert!(batch[1].is_empty());
    assert_eq!(&batch[2][..], b"456789");
    assert_eq!(&batch[3][..], b"abcdef");

    let _ = std::fs::remove_file(&tmp_path);
}

fn build_non_sparse_tiled_u8_tiff(tile_dim: u32) -> Vec<u8> {
    let tile_bytes = (tile_dim * tile_dim) as usize;
    cogzilla_tiff::fixture::RawTiffBuilder::new(tile_dim, tile_dim)
        .sample_format(1)
        .tiled(tile_dim, tile_dim)
        .pixels_bytes((0..tile_bytes).map(|i| (i % 251) as u8).collect())
        .build()
}

#[tokio::test]
async fn blocks_for_window_decodes_only_intersecting_tiles_in_order() {
    let bytes = cogzilla_tiff::fixture::RawTiffBuilder::new(32, 32)
        .tiled(16, 16)
        .tiles_bytes((1..=4).map(|n| vec![n; 256]).collect())
        .build();
    let path = std::env::temp_dir().join(format!("cogzilla-window-{}.tif", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let store = CogStore::builder().build();
    let cog = store.open_uri(path.to_str().unwrap()).await.unwrap();
    let window = crate::PixelWindow::new(16..100, 15..17).unwrap();
    let blocks = store
        .blocks_for_window(&cog, 0, window.clone())
        .await
        .unwrap();
    let values: Vec<_> = blocks
        .iter()
        .map(|b| b.as_ref().unwrap().bands[0].data.get_f32(0))
        .collect();
    assert_eq!(values, [2.0, 4.0]);
    assert!(
        store
            .blocks_for_window(&cog, 1, window)
            .await
            .unwrap()
            .is_empty()
    );
    std::fs::remove_file(path).unwrap();
}

fn sample_valid_rpc(lat_off: f64) -> cogzilla_tiff::RpcCoeffs {
    let mut line_num = [0.0f64; 20];
    line_num[2] = -1.0;
    let mut line_den = [0.0f64; 20];
    line_den[0] = 1.0;
    let mut samp_num = [0.0f64; 20];
    samp_num[1] = 1.0;
    let mut samp_den = [0.0f64; 20];
    samp_den[0] = 1.0;
    cogzilla_tiff::RpcCoeffs {
        err_bias: 1.0,
        err_rand: 0.5,
        line_off: 8.0,
        samp_off: 8.0,
        lat_off,
        long_off: -122.25,
        height_off: 100.0,
        line_scale: 8.0,
        samp_scale: 8.0,
        lat_scale: 0.05,
        long_scale: 0.05,
        height_scale: 500.0,
        line_num_coeff: line_num,
        line_den_coeff: line_den,
        samp_num_coeff: samp_num,
        samp_den_coeff: samp_den,
        pixel_is_area: false,
    }
}

#[tokio::test]
async fn with_rpc_memoizes_view_id_hits_block_cache_and_clears_on_invalidation() {
    let dir = TmpDir::new("cogzilla-io-rpc-views-1225");
    let path_a = dir.join("a.tif");
    let path_b = dir.join("b.tif");
    std::fs::write(&path_a, build_non_sparse_tiled_u8_tiff(16)).unwrap();
    std::fs::write(&path_b, build_non_sparse_tiled_u8_tiff(16)).unwrap();

    let store = CogStore::new(4 * 1024 * 1024);
    let uri_a = path_a.to_string_lossy().to_string();
    let uri_b = path_b.to_string_lossy().to_string();
    let cog_a = store.open_uri(&uri_a).await.unwrap();
    let cog_b = store.open_uri(&uri_b).await.unwrap();

    let rpc1 = sample_valid_rpc(37.75);
    let view1 = store.with_rpc(&cog_a, rpc1.clone());
    let view2 = store.with_rpc(&cog_a, rpc1.clone());
    assert_ne!(view1.id, cog_a.id);
    assert_eq!(
        view1.id, view2.id,
        "repeat with_rpc must reuse the same view id"
    );
    assert!(
        Arc::ptr_eq(&view1, &view2),
        "repeat with_rpc must return the same Arc"
    );

    // Canonicalization: -0.0 and +0.0 must map to the same memoized view.
    let mut rpc1_neg_zero = rpc1.clone();
    rpc1_neg_zero.line_num_coeff[0] = -0.0;
    let view_neg_zero = store.with_rpc(&cog_a, rpc1_neg_zero);
    assert!(Arc::ptr_eq(&view1, &view_neg_zero));

    // Distinct RpcCoeffs gets a distinct view id.
    let rpc2 = sample_valid_rpc(38.25);
    let view_other_rpc = store.with_rpc(&cog_a, rpc2);
    assert_ne!(view_other_rpc.id, view1.id);

    // Chained with_nodata also hits its cache because view1.id is stable.
    let nd1 = store.with_nodata(&view1, Some(0.0));
    let nd2 = store.with_nodata(&view2, Some(0.0));
    assert!(Arc::ptr_eq(&nd1, &nd2));

    // First block fetch populates the decoded block cache; repeat calls with freshly
    // obtained with_rpc views must hit the cache and NOT grow cache bytes.
    let blocks1 = store.get_blocks(&view1, 0, &[Some(0)]).await.unwrap();
    let first_tile = blocks1[0].as_ref().expect("decoded tile 0");
    let bytes_after_first = store.cache.current_bytes();
    assert!(bytes_after_first > 0);

    for _ in 0..4 {
        let v = store.with_rpc(&cog_a, rpc1.clone());
        assert_eq!(v.id, view1.id);
        let cached = store
            .cache
            .try_get_fast(&BlockKey {
                dataset_id: v.id,
                ifd_idx: 0,
                tile_idx: 0,
            })
            .expect("repeat with_rpc view must hit decoded block cache");
        assert!(Arc::ptr_eq(&cached, first_tile));
        let blocks = store.get_blocks(&v, 0, &[Some(0)]).await.unwrap();
        assert!(Arc::ptr_eq(blocks[0].as_ref().unwrap(), first_tile));
    }
    assert_eq!(
        store.cache.current_bytes(),
        bytes_after_first,
        "block cache bytes must not grow across repeat with_rpc requests"
    );

    // Also attach an RPC view on cog_b so we can verify selective invalidation.
    let view_b = store.with_rpc(&cog_b, rpc1.clone());
    assert!(store.inner.rpc_views.len() >= 3);

    // invalidate_uri(uri_a) prunes cog_a's rpc_views and chained nodata_views,
    // while keeping cog_b's rpc_view intact.
    store.invalidate_uri(&uri_a, Some(cog_a.id));
    assert_eq!(store.inner.rpc_views.len(), 1);
    assert_eq!(store.inner.nodata_views.len(), 0);
    assert!(Arc::ptr_eq(&store.with_rpc(&cog_b, rpc1.clone()), &view_b));

    // clear_open_uris clears remaining rpc_views cleanly.
    store.clear_open_uris();
    assert!(store.inner.rpc_views.is_empty());
}

#[tokio::test]
async fn with_nodata_evicts_lru_without_clearing_warm_views() {
    let dir = TmpDir::new("cogzilla-io-nodata-lru-1022");
    let path = dir.join("a.tif");
    std::fs::write(&path, build_non_sparse_tiled_u8_tiff(16)).unwrap();

    let store = CogStore::new(4 * 1024 * 1024);
    let cog = store.open_uri(&path.to_string_lossy()).await.unwrap();

    let mut views = Vec::with_capacity(MAX_NODATA_VIEWS);
    for i in 0..MAX_NODATA_VIEWS {
        views.push(store.with_nodata(&cog, Some((i + 1) as f64)));
    }
    assert_eq!(store.inner.nodata_views.len(), MAX_NODATA_VIEWS);

    // Touch view 0 so view 1 becomes the coldest entry.
    let hot0 = store.with_nodata(&cog, Some(1.0));
    assert!(Arc::ptr_eq(&hot0, &views[0]));

    // Inserting the (N+1)th distinct nodata override must evict cold entries under ByteBudget
    // hysteresis without clearing all warm entries, keeping hot view 0 and the new entry intact.
    let extra = store.with_nodata(&cog, Some((MAX_NODATA_VIEWS + 1) as f64));
    let len_after = store.inner.nodata_views.len();
    assert!(
        (MAX_NODATA_VIEWS * 3 / 4..=MAX_NODATA_VIEWS).contains(&len_after),
        "nodata_views must stay bounded without clearing warm entries, got {len_after}"
    );
    assert!(
        Arc::ptr_eq(&store.with_nodata(&cog, Some(1.0)), &views[0]),
        "hot entry 0 must remain cached after (N+1)th insert"
    );
    assert!(
        Arc::ptr_eq(
            &store.with_nodata(&cog, Some((MAX_NODATA_VIEWS + 1) as f64)),
            &extra
        ),
        "newly inserted entry must be cached"
    );
    assert!(
        (1..MAX_NODATA_VIEWS).any(|i| store
            .inner
            .nodata_views
            .get(&(cog.id, ((i + 1) as f64).to_bits(), None, None))
            .is_none()),
        "at least one cold entry must have been evicted"
    );
}

#[tokio::test]
async fn with_rpc_evicts_lru_without_clearing_warm_views() {
    let dir = TmpDir::new("cogzilla-io-rpc-lru-1022");
    let path = dir.join("a.tif");
    std::fs::write(&path, build_non_sparse_tiled_u8_tiff(16)).unwrap();

    let store = CogStore::new(4 * 1024 * 1024);
    let cog = store.open_uri(&path.to_string_lossy()).await.unwrap();

    let mut views = Vec::with_capacity(MAX_RPC_VIEWS);
    for i in 0..MAX_RPC_VIEWS {
        let rpc = sample_valid_rpc(30.0 + (i as f64) * 0.01);
        views.push(store.with_rpc(&cog, rpc));
    }
    assert_eq!(store.inner.rpc_views.len(), MAX_RPC_VIEWS);

    // Touch view 0 so view 1 becomes the coldest entry.
    let hot0 = store.with_rpc(&cog, sample_valid_rpc(30.0));
    assert!(Arc::ptr_eq(&hot0, &views[0]));

    // Inserting the (N+1)th distinct RPC must evict cold entries under ByteBudget hysteresis
    // without clearing warm entries, keeping hot view 0 and the new entry intact.
    let extra_rpc = sample_valid_rpc(30.0 + (MAX_RPC_VIEWS as f64) * 0.01);
    let extra = store.with_rpc(&cog, extra_rpc.clone());
    let len_after = store.inner.rpc_views.len();
    assert!(
        (MAX_RPC_VIEWS * 3 / 4..=MAX_RPC_VIEWS).contains(&len_after),
        "rpc_views must stay bounded without clearing warm entries, got {len_after}"
    );
    assert!(
        Arc::ptr_eq(&store.with_rpc(&cog, sample_valid_rpc(30.0)), &views[0]),
        "hot entry 0 must remain cached after (N+1)th insert"
    );
    assert!(
        Arc::ptr_eq(&store.with_rpc(&cog, extra_rpc), &extra),
        "newly inserted RPC view must be cached"
    );
    assert!(
        (1..MAX_RPC_VIEWS).any(|i| {
            let k = RpcViewKey::new(cog.id, false, &sample_valid_rpc(30.0 + (i as f64) * 0.01));
            store.inner.rpc_views.get(&k).is_none()
        }),
        "at least one cold RPC entry must have been evicted"
    );
}

const TEST_CA_PEM_1: &str = "\
-----BEGIN CERTIFICATE-----
MIICHjCCAcQCCQDL3eB7rhbr0DAKBggqhkjOPQQDAjAdMRswGQYDVQQDDBJDb2d6
aWxsYSBUZXN0IENBIDEwHhcNMjYxMjAxMjE1NjAyWhcNMzYxMTI4MjE1NjAyWjAd
MRswGQYDVQQDDBJDb2d6aWxsYSBUZXN0IENBIDEwggFLMIIBAwYHKoZIzj0CATCB
9wIBATAsBgcqhkjOPQEBAiEA/////wAAAAEAAAAAAAAAAAAAAAD/////////////
//8wWwQg/////wAAAAEAAAAAAAAAAAAAAAD///////////////wEIFrGNdiqOpPn
s+u9VXaYhrxlHQawzFOw9jvOPD4n0mBLAxUAxJ02CIbnBJNqZnjhE50mt4GffpAE
QQRrF9Hy4SxCR/i85uVjpEDydwN9gS3rM6D0oTlF2JjClk/jQuL+Gn+bjufrSnwP
nhYrzjNXazFezsu2QGg3v1H1AiEA/////wAAAAD//////////7zm+q2nF56E87nK
wvxjJVECAQEDQgAEj42JHMwkvPXKkMLathHd4oIOEBhsZ7kISfGDUKmA/xZT6UhV
AbWuxM0sI01u+VyQu95JNFkbkSwHXeVjbOQPJDAKBggqhkjOPQQDAgNIADBFAiBz
nMhQU90tkyUsYI7cz3AZUB446XqERrxqPBJBJ/U09QIhALhUu3eVf9ycC6sRXRbx
fcI25uHCmd8RUy+eiWLTN0ju
-----END CERTIFICATE-----
";

const TEST_CA_PEM_2: &str = "\
-----BEGIN CERTIFICATE-----
MIICHzCCAcQCCQCXAD1YteuC6zAKBggqhkjOPQQDAjAdMRswGQYDVQQDDBJDb2d6
aWxsYSBUZXN0IENBIDIwHhcNMjYxMjAxMjE1NjAyWhcNMzYxMTI4MjE1NjAyWjAd
MRswGQYDVQQDDBJDb2d6aWxsYSBUZXN0IENBIDIwggFLMIIBAwYHKoZIzj0CATCB
9wIBATAsBgcqhkjOPQEBAiEA/////wAAAAEAAAAAAAAAAAAAAAD/////////////
//8wWwQg/////wAAAAEAAAAAAAAAAAAAAAD///////////////wEIFrGNdiqOpPn
s+u9VXaYhrxlHQawzFOw9jvOPD4n0mBLAxUAxJ02CIbnBJNqZnjhE50mt4GffpAE
QQRrF9Hy4SxCR/i85uVjpEDydwN9gS3rM6D0oTlF2JjClk/jQuL+Gn+bjufrSnwP
nhYrzjNXazFezsu2QGg3v1H1AiEA/////wAAAAD//////////7zm+q2nF56E87nK
wvxjJVECAQEDQgAEFxRSH0KCK++sVIBPyBMclm3POYfgVQnpH7VKNrC+14KMdc8h
k8NUMGwGLN4mHSwNsJLtuBEXaYHwt8wCr5131zAKBggqhkjOPQQDAgNJADBGAiEA
4CALWi0AoBHKks6Ds16sNStjKpKX5B7uSBAp9iGJvFoCIQDA1/eouoWnkagqXb//
XMoRBOr1UxTegx7x9Finp1A31Q==
-----END CERTIFICATE-----
";

#[test]
fn custom_ca_bundle_parses_single_and_multi_cert_pem_and_attaches_to_reqwest_builder() {
    let single = parse_pem_ca_certs(TEST_CA_PEM_1.as_bytes()).expect("valid single PEM cert");
    assert_eq!(single.len(), 1);

    let bundle_pem = format!("{TEST_CA_PEM_1}\n{TEST_CA_PEM_2}");
    let bundle = parse_pem_ca_certs(bundle_pem.as_bytes()).expect("valid multi-cert PEM bundle");
    assert_eq!(bundle.len(), 2);

    // Attaching parsed CA certs to reqwest::Client::builder() succeeds cleanly.
    let _client = apply_custom_ca_certs(reqwest::Client::builder(), &bundle)
        .build()
        .expect("reqwest client with custom CA bundle");

    // Programmatic CogStoreBuilder::custom_ca_pem and CogStore::with_extra_ca_pem
    // attach certs cleanly and survive with_allowlist client rebuilds.
    let store = CogStore::builder()
        .cache_mb(4)
        .custom_ca_pem(bundle_pem.as_bytes().to_vec())
        .build();
    assert!(store.custom_ca_certs.len() >= 2);
    let before = store.custom_ca_certs.len();
    let store = store.with_allowlist(crate::allowlist::UrlAllowlist::new(
        vec!["https://private-s3.internal/".into()],
        false,
    ));
    assert_eq!(
        store.custom_ca_certs.len(),
        before,
        "with_allowlist must preserve custom CA certs"
    );
}

#[test]
fn custom_ca_bundle_env_var_priority_and_deduplication() {
    let paths = custom_ca_bundle_paths_from(|var| match var {
        "SSL_CERT_FILE" => Some("  /etc/ssl/corp-ca.pem  ".to_string()),
        "AWS_CA_BUNDLE" => Some("/etc/ssl/corp-ca.pem".to_string()),
        "CURL_CA_BUNDLE" => Some("   ".to_string()),
        "REQUESTS_CA_BUNDLE" => Some("/etc/ssl/extra-ca.pem".to_string()),
        _ => None,
    });
    assert_eq!(
        paths,
        vec![
            ("SSL_CERT_FILE", "/etc/ssl/corp-ca.pem".to_string()),
            ("REQUESTS_CA_BUNDLE", "/etc/ssl/extra-ca.pem".to_string()),
        ]
    );
}

#[test]
fn custom_ca_bundle_missing_and_invalid_files_emit_warnings_without_panicking() {
    let dir = TmpDir::new("cogzilla_ca_bundle_test");
    let valid_path = dir.join("valid-ca.pem");
    let invalid_path = dir.join("invalid-ca.pem");
    let missing_path = dir.join("does-not-exist.pem");
    std::fs::write(&valid_path, TEST_CA_PEM_1).unwrap();
    std::fs::write(&invalid_path, b"not a valid PEM certificate").unwrap();

    let paths = vec![
        ("SSL_CERT_FILE", missing_path.to_string_lossy().to_string()),
        ("AWS_CA_BUNDLE", invalid_path.to_string_lossy().to_string()),
        ("CURL_CA_BUNDLE", valid_path.to_string_lossy().to_string()),
    ];
    let (certs, warnings) = load_custom_ca_certs_from_paths(&paths);
    assert_eq!(certs.len(), 1, "valid bundle must still be loaded");
    assert_eq!(warnings.len(), 2, "missing and invalid bundles must warn");
    assert!(
        warnings[0].contains("SSL_CERT_FILE") && warnings[0].contains("failed to read"),
        "unexpected missing-file warning: {}",
        warnings[0]
    );
    assert!(
        warnings[1].contains("AWS_CA_BUNDLE") && warnings[1].contains("failed to parse"),
        "unexpected invalid-PEM warning: {}",
        warnings[1]
    );

    let err = CogStore::new(4 * 1024 * 1024)
        .with_extra_ca_pem(b"not a pem")
        .unwrap_err();
    assert!(
        err.to_string()
            .contains("failed to parse PEM CA certificates"),
        "unexpected error: {err}"
    );
}

#[test]
fn format_error_chain_surfaces_nested_tls_cause_and_deduplicates() {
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
                .map(|s| s as &(dyn std::error::Error + 'static))
        }
    }

    let err = ChainErr {
        msg: "error sending request",
        src: Some(Box::new(ChainErr {
            msg: "client error (Connect)",
            src: Some(Box::new(ChainErr {
                msg: "invalid peer certificate: UnknownIssuer",
                src: Some(Box::new(ChainErr {
                    msg: "invalid peer certificate: UnknownIssuer",
                    src: None,
                })),
            })),
        })),
    };
    let formatted = crate::error::format_error_chain(&err);
    assert_eq!(
        formatted,
        "error sending request: client error (Connect): invalid peer certificate: UnknownIssuer"
    );
}

#[tokio::test]
async fn format_reqwest_error_surfaces_real_tls_handshake_source() {
    use tokio::io::AsyncWriteExt;

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        if let Ok((mut stream, _)) = listener.accept().await {
            let _ = stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n")
                .await;
            let _ = stream.shutdown().await;
        }
    });

    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(5))
        .read_timeout(Duration::from_secs(5))
        .build()
        .unwrap();
    let req_err = client
        .get(format!("https://{addr}/test.tif"))
        .send()
        .await
        .expect_err("TLS handshake against plaintext HTTP listener must fail");

    let io_err = crate::error::io_error_from_reqwest(req_err);
    if let IoError::Http(inner) = &io_err {
        assert_eq!(inner.to_string(), "error sending request");
        let formatted = crate::error::format_reqwest_error(inner);
        assert!(
            formatted.starts_with("error sending request: ")
                && formatted.len() > "error sending request: ".len(),
            "format_reqwest_error must include underlying TLS/connect cause, got: {formatted:?}"
        );
    } else {
        panic!("expected IoError::Http, got: {io_err:?}");
    }
    let displayed = io_err.to_string();
    assert!(
        displayed.starts_with("HTTP error: error sending request: ")
            && displayed.len() > "HTTP error: error sending request: ".len(),
        "IoError::Http Display must include underlying TLS/connect cause, got: {displayed:?}"
    );

    let _ = server.await;
}

fn build_two_tile_u8_tiff(tile_dim: u32, fill: u8) -> Vec<u8> {
    let tile = vec![fill; (tile_dim * tile_dim) as usize];
    cogzilla_tiff::fixture::RawTiffBuilder::new(tile_dim * 2, tile_dim)
        .sample_format(1)
        .tiled(tile_dim, tile_dim)
        .tiles_bytes(vec![tile.clone(), tile])
        .build()
}

#[tokio::test]
async fn weak_validators_reopen_on_ttl_expiry_and_isolate_disk_blocks() {
    let mem = crate::MemoryByteStore::new();
    for name in ["weak", "date"] {
        mem.insert(
            format!("mem://test/{name}.tif"),
            build_two_tile_u8_tiff(16, 10),
        );
    }
    let origin = crate::test_store::HookByteStore::new(mem)
        .unchanged(true) // Model a 304 from an origin using weak comparison.
        .tweak(|uri, r| {
            r.etag = uri.ends_with("weak.tif").then(|| "W/\"same\"".into());
            r.last_modified = Some("Wed, 21 Oct 2015 07:28:00 GMT".into());
        });
    let mut store = CogStore::builder()
        .register_scheme_store("mem", origin)
        .unwrap()
        .build();
    store.remote_cache_ttl = Duration::ZERO;
    for (uri, tag) in [
        ("mem://test/weak.tif", Some("W/\"same\"")),
        ("mem://test/date.tif", None),
    ] {
        let first = store.open_uri(uri).await.unwrap();
        let validator = first.remote_validator().unwrap();
        assert_eq!(validator.etag.as_deref(), tag);
        assert!(validator.last_modified.is_some());
        assert!(!store.revalidate_uri(uri, validator).await.unwrap());
        let second = store.open_uri(uri).await.unwrap();
        assert_ne!(first.id, second.id);
        assert_ne!(
            first.disk_cache_uri().unwrap(),
            second.disk_cache_uri().unwrap()
        );
    }
}

#[tokio::test]
async fn s3_cog_revalidates_on_ttl_if_match_412_and_validator_scopes_disk_cache() {
    use crate::test_http::{MockHttpServer, MockResponse};

    let state = Arc::new(std::sync::Mutex::new((
        "\"s3-v1\"".to_string(),
        build_two_tile_u8_tiff(16, 10),
    )));
    let state_srv = Arc::clone(&state);
    let server = MockHttpServer::spawn(move |req| {
        let (etag, data) = state_srv.lock().unwrap().clone();
        if req.header("if-match").is_some_and(|im| im != etag) {
            return MockResponse::status(412, "").header("ETag", &etag);
        }
        if req.header("if-none-match") == Some(etag.as_str()) {
            return MockResponse::status(304, "").header("ETag", &etag);
        }
        let total = data.len();
        let (s, e) = req.range_span(total).unwrap_or((0, total - 1));
        MockResponse::partial(&data[s..=e], s, e, total).header("ETag", &etag)
    })
    .await;
    let addr = server.addr();

    let disk_dir = TmpDir::new("cogzilla_s3_reval_dc");
    let make_store = |ttl: Duration, dc_dir: &std::path::Path| {
        let mut s = CogStore::builder()
            .cache_mb(4)
            .disk_cache(crate::disk_cache::DiskBlockCache::open(dc_dir, 4 * 1024 * 1024).unwrap())
            .build();
        s.remote_cache_ttl = ttl;
        s.s3_cfg = Some(crate::s3::S3Config {
            access_key: String::new(),
            secret_key: String::new(),
            session_token: None,
            region: "us-east-1".into(),
            endpoint_url: Some(format!("http://{addr}")),
            no_sign_request: true,
            requester_pays: false,
            force_path_style: true,
            max_retries: 0,
        });
        s
    };

    let uri = "s3://test-bucket/live.tif";
    let store = make_store(Duration::from_secs(300), &disk_dir);
    let cog1 = store.open_uri(uri).await.unwrap();
    assert_eq!(
        cog1.remote_validator().and_then(|v| v.etag.as_deref()),
        Some("\"s3-v1\"")
    );
    assert_eq!(
        cog1.disk_cache_uri().as_deref(),
        Some("s3://test-bucket/live.tif#v=\"s3-v1\"")
    );

    let b0 = store.get_blocks(&cog1, 0, &[Some(0)]).await.unwrap();
    let cogzilla_codec::BandData::U8 { data: ref px0, .. } = b0[0].as_ref().unwrap().bands[0].data
    else {
        panic!("expected u8 band");
    };
    assert!(px0.iter().all(|&p| p == 10));
    if let Some(dc) = &store.disk_cache {
        dc.flush();
    }

    // Mid-TTL overwrite: unseen tile 1 must send If-Match -> 412 -> SourceChanged + epoch bump.
    let ep_before = store.invalidation_epoch.load(Ordering::Acquire);
    *state.lock().unwrap() = ("\"s3-v2\"".to_string(), build_two_tile_u8_tiff(16, 200));
    let err = store.get_blocks(&cog1, 0, &[Some(1)]).await.unwrap_err();
    assert!(
        matches!(err.root(), IoError::SourceChanged { .. }),
        "expected SourceChanged on mid-TTL 412, got {err:?}"
    );
    assert!(
        store.invalidation_epoch.load(Ordering::Acquire) > ep_before,
        "SourceChanged must bump invalidation_epoch"
    );

    // Reopen gets v2 with updated validator and disk_cache_uri.
    let cog2 = store.open_uri(uri).await.unwrap();
    assert_ne!(cog2.id, cog1.id);
    assert_eq!(
        cog2.disk_cache_uri().as_deref(),
        Some("s3://test-bucket/live.tif#v=\"s3-v2\"")
    );
    let b_both = store
        .get_blocks(&cog2, 0, &[Some(0), Some(1)])
        .await
        .unwrap();
    for tile in &b_both {
        let cogzilla_codec::BandData::U8 { data: ref px, .. } =
            tile.as_ref().unwrap().bands[0].data
        else {
            panic!("expected u8 band");
        };
        assert!(px.iter().all(|&p| p == 200));
    }

    // TTL=0 revalidates on every open_uri: 304 keeps same id, ETag change reopens.
    let store_zero = make_store(Duration::ZERO, &disk_dir);
    let z1 = store_zero.open_uri(uri).await.unwrap();
    let z1_again = store_zero.open_uri(uri).await.unwrap();
    assert_eq!(
        z1.id, z1_again.id,
        "304 Not Modified must keep cached OpenedCog"
    );

    let ep_z = store_zero.invalidation_epoch.load(Ordering::Acquire);
    *state.lock().unwrap() = ("\"s3-v3\"".to_string(), build_two_tile_u8_tiff(16, 77));
    let z2 = store_zero.open_uri(uri).await.unwrap();
    assert_ne!(z2.id, z1.id, "TTL=0 must reopen after S3 overwrite");
    assert!(store_zero.invalidation_epoch.load(Ordering::Acquire) > ep_z);

    // Fresh CogStore sharing the same DiskBlockCache dir must never serve stale v1/v2 blocks.
    let b_z2 = store_zero.get_blocks(&z2, 0, &[Some(0)]).await.unwrap();
    let cogzilla_codec::BandData::U8 {
        data: ref px_z2, ..
    } = b_z2[0].as_ref().unwrap().bands[0].data
    else {
        panic!("expected u8 band");
    };
    assert!(px_z2.iter().all(|&p| p == 77));

    drop(server);
}

#[tokio::test]
async fn local_cog_truncated_after_open_returns_error_without_sigbus() {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!(
        "cogzilla-truncate-1226-{}-{nanos}.tif",
        std::process::id()
    ));
    // Two 64x64 u8 tiles (4096 bytes each) so tile 1 starts well past byte 4096.
    let tiff_bytes = build_two_tile_u8_tiff(64, 42);
    assert!(tiff_bytes.len() > 8192);
    std::fs::write(&path, &tiff_bytes).unwrap();

    let src = CogSource::open_local(&path).unwrap();
    let store = CogStore::new(1024 * 1024);
    let cog = store.register_local("trunc", &path).unwrap();

    // Warm tile 0 before truncating.
    let b0 = store.get_blocks(&cog, 0, &[Some(0)]).await.unwrap();
    let cogzilla_codec::BandData::U8 { data: ref px0, .. } = b0[0].as_ref().unwrap().bands[0].data
    else {
        panic!("expected u8 band");
    };
    assert!(px0.iter().all(|&p| p == 42));

    // Truncate the file in place to 4096 bytes while handles are still open.
    let f = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
    f.set_len(4096).unwrap();
    drop(f);

    // 1. Direct CogSource::fetch_range past the new EOF returns Err cleanly (no SIGBUS).
    let range_err = src.fetch_range(4096, 8192).await.unwrap_err();
    assert!(
        matches!(range_err, IoError::Fs(ref io) if io.kind() == std::io::ErrorKind::UnexpectedEof),
        "expected UnexpectedEof from truncated local fetch_range, got {range_err:?}"
    );

    // 2. Reading an uncached tile from the already-opened OpenedCog (mid-request truncate)
    //    returns Err cleanly instead of killing the process with SIGBUS.
    let block_err = store.get_blocks(&cog, 0, &[Some(1)]).await.unwrap_err();
    assert!(
        matches!(
            block_err.root(),
            IoError::Tiff(TiffError::NeedMoreBytes { .. })
        ),
        "expected NeedMoreBytes from truncated local block read, got {block_err:?}"
    );

    let _ = std::fs::remove_file(&path);
}

#[tokio::test]
async fn registered_local_stat_freshness_reopens_on_inplace_rewrite() {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!(
        "cogzilla-reg-rewrite-1226-{}-{nanos}.tif",
        std::process::id()
    ));
    let v1 = build_two_tile_u8_tiff(16, 10);
    let v2 = build_two_tile_u8_tiff(16, 200);
    assert_eq!(
        v1.len(),
        v2.len(),
        "test requires same-size in-place rewrite"
    );
    std::fs::write(&path, &v1).unwrap();

    let store = CogStore::new(1024 * 1024);
    let cog1 = store.register_local("reg", &path).unwrap();

    // Warm tile 0 of v1.
    let b0 = store.get_blocks(&cog1, 0, &[Some(0)]).await.unwrap();
    let cogzilla_codec::BandData::U8 { data: ref px0, .. } = b0[0].as_ref().unwrap().bands[0].data
    else {
        panic!("expected u8 band");
    };
    assert!(px0.iter().all(|&p| p == 10));

    // Unchanged file keeps the same OpenedCog id and epoch.
    let ep_before = store.invalidation_epoch.load(Ordering::Acquire);
    let same = store.get_registered_fresh("reg").unwrap().unwrap();
    assert_eq!(same.id, cog1.id);
    assert_eq!(store.invalidation_epoch.load(Ordering::Acquire), ep_before);

    // Overwrite in place (no rename, same size) and advance mtime deterministically.
    {
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        f.write_all(&v2).unwrap();
        f.sync_data().unwrap();
        let future = std::time::SystemTime::now() + std::time::Duration::from_secs(2);
        f.set_modified(future).unwrap();
    }

    // Freshness check must notice the rewrite, reopen with a new id, and bump invalidation_epoch.
    let cog2 = store.get_registered_fresh("reg").unwrap().unwrap();
    assert_ne!(
        cog2.id, cog1.id,
        "in-place rewrite must reopen registered dataset"
    );
    assert!(
        store.invalidation_epoch.load(Ordering::Acquire) > ep_before,
        "in-place rewrite must advance invalidation_epoch"
    );

    // Reading both previously-warmed tile 0 and unseen tile 1 must return v2 only (never mixed).
    let both = store
        .get_blocks(&cog2, 0, &[Some(0), Some(1)])
        .await
        .unwrap();
    for tile in &both {
        let cogzilla_codec::BandData::U8 { data: ref px, .. } =
            tile.as_ref().unwrap().bands[0].data
        else {
            panic!("expected u8 band");
        };
        assert!(px.iter().all(|&p| p == 200));
    }

    let _ = std::fs::remove_file(&path);
}

#[test]
fn stash_gap_blocks_indexed_handles_64k_monotone_and_shuffled_with_admission_check() {
    let n = 65_536usize;
    let stride = 8_192u64;
    let len = 4_096u32;
    let decoded_bytes = 65_536usize;

    // 1. Monotone layout (65,536 blocks — previously skipped by 16,384 cutoff).
    let offsets_mono: Vec<u64> = (0..n).map(|i| 1024 + (i as u64) * stride).collect();
    let counts_mono = vec![len; n];
    let idx_mono = PhysicalBlockIndex::build(&offsets_mono, &counts_mono);
    assert!(matches!(idx_mono, PhysicalBlockIndex::Monotone));

    let span_start = offsets_mono[1000];
    let span_end = offsets_mono[1004] + len as u64;
    let span = crate::backend::CoalescedSpan {
        start: span_start,
        end: span_end,
        items: vec![
            TileByteReq {
                slot: 0,
                offset: offsets_mono[1000],
                len,
            },
            TileByteReq {
                slot: 1,
                offset: offsets_mono[1004],
                len,
            },
        ],
    };
    let payload = bytes::Bytes::from(vec![0xABu8; (span_end - span_start) as usize]);

    // Disabled cache -> 0 stashed, zero copies.
    let disabled = crate::cache::RawBlockCache::new(0);
    let ctx_disabled = GapStashContext {
        raw_cache: &disabled,
        raw_fetch: &disabled.begin_fetch(1),
        dataset_id: 1,
        ifd_idx: 0,
        decoded_block_bytes: decoded_bytes,
        tile_offsets: &offsets_mono,
        tile_byte_counts: &counts_mono,
        phys_index: &idx_mono,
    };
    assert_eq!(stash_gap_blocks_indexed(&ctx_disabled, &span, &payload), 0);

    // Enabled cache -> stashes exactly 1001, 1002, 1003 (not requested 1000 or 1004).
    let raw = crate::cache::RawBlockCache::new(4 * 1024 * 1024);
    let ctx_mono = GapStashContext {
        raw_cache: &raw,
        raw_fetch: &raw.begin_fetch(1),
        dataset_id: 1,
        ifd_idx: 0,
        decoded_block_bytes: decoded_bytes,
        tile_offsets: &offsets_mono,
        tile_byte_counts: &counts_mono,
        phys_index: &idx_mono,
    };
    assert_eq!(stash_gap_blocks_indexed(&ctx_mono, &span, &payload), 3);
    assert!(
        raw.get(&BlockKey {
            dataset_id: 1,
            ifd_idx: 0,
            tile_idx: 1000
        })
        .is_none()
    );
    assert!(
        raw.get(&BlockKey {
            dataset_id: 1,
            ifd_idx: 0,
            tile_idx: 1001
        })
        .is_some()
    );
    assert!(
        raw.get(&BlockKey {
            dataset_id: 1,
            ifd_idx: 0,
            tile_idx: 1002
        })
        .is_some()
    );
    assert!(
        raw.get(&BlockKey {
            dataset_id: 1,
            ifd_idx: 0,
            tile_idx: 1003
        })
        .is_some()
    );
    assert!(
        raw.get(&BlockKey {
            dataset_id: 1,
            ifd_idx: 0,
            tile_idx: 1004
        })
        .is_none()
    );
    // Second pass skips already-cached blocks via non-touching `would_admit`.
    assert_eq!(stash_gap_blocks_indexed(&ctx_mono, &span, &payload), 0);

    // 2. Shuffled layout (reversed physical offsets -> `PhysicalBlockIndex::Sorted`).
    let mut offsets_shuf = offsets_mono.clone();
    offsets_shuf.reverse();
    let idx_shuf = PhysicalBlockIndex::build(&offsets_shuf, &counts_mono);
    assert!(matches!(idx_shuf, PhysicalBlockIndex::Sorted(_)));
    let raw2 = crate::cache::RawBlockCache::new(4 * 1024 * 1024);
    let ctx_shuf = GapStashContext {
        raw_cache: &raw2,
        raw_fetch: &raw2.begin_fetch(2),
        dataset_id: 2,
        ifd_idx: 0,
        decoded_block_bytes: decoded_bytes,
        tile_offsets: &offsets_shuf,
        tile_byte_counts: &counts_mono,
        phys_index: &idx_shuf,
    };
    assert_eq!(stash_gap_blocks_indexed(&ctx_shuf, &span, &payload), 3);
    for orig in 1001..=1003 {
        let rev = (n - 1 - orig) as u32;
        assert!(
            raw2.get(&BlockKey {
                dataset_id: 2,
                ifd_idx: 0,
                tile_idx: rev
            })
            .is_some()
        );
    }
}

#[tokio::test]
async fn byte_store_get_ranges_validated_rejects_switched_validator_1626() {
    use crate::byte_store::ByteStore;
    use crate::test_store::HookByteStore;

    let etag = Arc::new(std::sync::Mutex::new("\"v1\"".to_string()));
    let mem = crate::MemoryByteStore::new();
    mem.insert("https://ex/a.tif", vec![0u8; 1024]);
    let store = HookByteStore::new(mem).tweak({
        let etag = Arc::clone(&etag);
        move |_, r| r.etag = Some(etag.lock().unwrap().clone())
    });
    let pinned = crate::RemoteValidator {
        etag: Some("\"v1\"".to_string()),
        last_modified: None,
    };
    let reqs = [
        crate::TileByteReq {
            slot: 0,
            offset: 10,
            len: 4,
        },
        crate::TileByteReq {
            slot: 1,
            offset: 20,
            len: 4,
        },
    ];

    // Matching validator succeeds.
    let ok = store
        .get_ranges_validated("https://ex/a.tif", &reqs, 2, Some(&pinned))
        .await
        .unwrap();
    assert_eq!(ok.len(), 2);

    // Origin switches to v2: default `get_ranges_validated` rejects with SourceChanged!
    *etag.lock().unwrap() = "\"v2\"".to_string();
    let err = store
        .get_ranges_validated("https://ex/a.tif", &reqs, 2, Some(&pinned))
        .await
        .unwrap_err();
    assert!(matches!(err, IoError::SourceChanged { .. }), "got {err:?}");
}

#[tokio::test]
async fn ensure_uris_fresh_distinguishes_unknown_fresh_and_changed_1626() {
    let store = CogStore::new(1024 * 1024);
    // Uncached URI must report Unknown, not Fresh.
    let status = store
        .ensure_uris_fresh(&["/nonexistent/cold.tif".to_string()])
        .await
        .unwrap();
    assert_eq!(status, crate::UriFreshness::Unknown);
}

#[tokio::test]
async fn small_remote_strip_reuses_header_bytes_for_its_source_generation() {
    use crate::test_http::{MockHttpServer, MockResponse};
    use cogzilla_raster::SampleType;
    use cogzilla_tiff::geotiff::{GeoTiffGridSpec, write_geotiff_typed_f64_with_options};
    use std::sync::atomic::AtomicU8;

    let make_strip = |size: u32, value| {
        write_geotiff_typed_f64_with_options(
            &vec![value; (size * size) as usize],
            1,
            SampleType::Uint8,
            GeoTiffGridSpec::uncompressed(size, size, [0.0, 0.0, 1.0, 1.0], 4326, false),
        )
    };
    let strips = [
        make_strip(32, 7.0),
        make_strip(32, 19.0),
        make_strip(512, 31.0),
    ];
    let version = Arc::new(AtomicU8::new(0));
    let server = MockHttpServer::spawn({
        let version = Arc::clone(&version);
        move |req| {
            let current = version.load(Ordering::Relaxed);
            MockResponse::range_bytes(&req, &strips[current as usize])
                .header("ETag", format!("\"strip-{current}\""))
        }
    })
    .await;
    let uri = format!("{}/strip.tif", server.url());
    let store = CogStore::new(4 * 1024 * 1024);
    let mut previous = None;
    for (revision, value, gets) in [(0, 7, 1), (1, 19, 1), (2, 31, 2)] {
        version.store(revision, Ordering::Relaxed);
        if let Some(id) = previous {
            store.invalidate_uri(&uri, Some(id));
        }
        let before = server.hits();
        let cog = store.open_uri(&uri).await.unwrap();
        assert_ne!(Some(cog.source_id), previous);
        let blocks = store.get_blocks(&cog, 0, &[Some(0)]).await.unwrap();
        let cogzilla_codec::BandData::U8 { data, .. } = &blocks[0].as_ref().unwrap().bands[0].data
        else {
            panic!("expected an unsigned byte strip");
        };
        assert!(data.iter().all(|&sample| sample == value));
        assert_eq!(server.hits() - before, gets, "revision {revision}");
        previous = Some(cog.source_id);
    }
}

#[tokio::test]
async fn cog_reads_distinguish_a_reopened_uri_from_its_original_generation() {
    let bytes = build_sparse_tiled_tiff(16, 8, 1);
    let server = crate::test_http::MockHttpServer::spawn(move |request| {
        crate::test_http::MockResponse::range_bytes(&request, &bytes).header("ETag", r#""test""#)
    })
    .await;
    let a = format!("{}/a.tif", server.url());
    let b = format!("{}/b.tif", server.url());
    let base = CogStore::new(1024 * 1024);
    let store = CogStore::with_limits(1024 * 1024, 1, Arc::clone(&base.upstream_limiter));

    let (old_id, sources) = store
        .capture_cog_reads(async {
            let first = store.open_uri(&a).await.unwrap();
            let again = store.open_uri(&a).await.unwrap();
            assert_eq!(first.source_id, again.source_id);
            first.source_id
        })
        .await;
    let sources = sources.unwrap();
    assert_eq!(
        sources,
        [CogSourceVersion {
            uri: a.clone(),
            source_id: old_id
        }]
    );
    assert!(store.revalidate_cog_sources(&sources).await);

    store.open_uri(&b).await.unwrap();
    assert!(!store.revalidate_cog_sources(&sources).await);
    let reopened = store.open_uri(&a).await.unwrap();
    assert_ne!(reopened.source_id, old_id);
    assert_eq!(
        store
            .ensure_uris_fresh(std::slice::from_ref(&a))
            .await
            .unwrap(),
        crate::UriFreshness::Fresh
    );
    assert!(!store.revalidate_cog_sources(&sources).await);

    let (_, mixed) = store
        .capture_cog_reads(async {
            store.open_uri(&a).await.unwrap();
            store.open_uri(&b).await.unwrap();
            store.open_uri(&a).await.unwrap();
        })
        .await;
    assert!(mixed.is_none());
}

#[test]
fn validator_free_disk_cache_uri_isolates_distinct_stores_1626() {
    let s1 = CogStore::new(1024 * 1024);
    let s2 = CogStore::new(1024 * 1024);
    assert_ne!(s1.store_id(), s2.store_id());

    let dummy_idx = Arc::new(parse_cog(&build_sparse_tiled_tiff(16, 8, 1)).unwrap());
    let mk_cog = |store_id: u64| OpenedCog {
        id: 1,
        source_id: 1,
        sparse_fill: None,
        sparse_fill_scalar: None,
        physical_fill: None,
        nodata_overridden: false,
        uri: "https://example.com/no-validator.tif".to_string(),
        index: Arc::clone(&dummy_idx),
        validator: None,
        wgs84_bounds: std::sync::OnceLock::new(),
        physical_indices: Arc::from([]),
        source: None,
        freshness: Some(SourceFreshness::Remote {
            store_id,
            mount_id: None,
            validator: crate::backend::RemoteValidator::default(),
            opened_at: std::time::Instant::now(),
            last_checked_ms: AtomicU64::new(0),
            revalidate_seq: AtomicU64::new(0),
            revalidate_lock: Default::default(),
        }),
    };

    let c1 = mk_cog(s1.store_id());
    let c2 = mk_cog(s2.store_id());
    assert_ne!(
        c1.disk_cache_uri().unwrap(),
        c2.disk_cache_uri().unwrap(),
        "two stores sharing a disk cache must not collide on validator-free first-open IDs"
    );
}

#[test]
fn local_source_metadata_reads_open_fd_across_atomic_rename_1626() {
    let pid = std::process::id();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!("cogzilla_fd_fp_1626_{pid}_{nanos}.bin"));
    let tmp = std::env::temp_dir().join(format!("cogzilla_fd_fp_1626_{pid}_{nanos}.tmp"));

    // Write file A (128 bytes) and open its file descriptor.
    std::fs::write(&path, vec![0xAAu8; 128]).unwrap();
    let meta_a = std::fs::metadata(&path).unwrap();
    let source = CogSource::open_local(&path).unwrap();

    // Atomically replace path with file B (256 bytes, new inode).
    std::fs::write(&tmp, vec![0xBBu8; 256]).unwrap();
    std::fs::rename(&tmp, &path).unwrap();
    let meta_b = std::fs::metadata(&path).unwrap();

    // local_metadata() must fstat the open FD (file A), not stat(path) (file B).
    let fd_meta = source
        .local_metadata()
        .unwrap()
        .expect("local source has fd metadata");
    let _ = std::fs::remove_file(&path);
    assert_eq!(fd_meta.len(), meta_a.len());
    assert_ne!(fd_meta.len(), meta_b.len());
    #[cfg(unix)]
    {
        assert_eq!(file_inode(&fd_meta), file_inode(&meta_a));
        assert_ne!(file_inode(&fd_meta), file_inode(&meta_b));
    }
}

#[test]
fn select_validity_sidecar_prefers_internal_mask_exclusively_over_planar_alpha_1628() {
    let mut idx = parse_cog(&build_sparse_tiled_tiff(16, 8, 1)).unwrap();
    let mut ifd = idx.ifds[0].clone();
    ifd.planar_config = PlanarConfig::Planar;
    ifd.samples_per_pixel = 4;
    ifd.extra_samples = vec![2];
    ifd.layout.planar_config = PlanarConfig::Planar;
    ifd.layout.samples_per_pixel = 4;
    ifd.layout.extra_samples = vec![2];
    // No mask IFD -> selects PlanarAlpha when apply_mask=true, None when apply_mask=false.
    assert!(matches!(
        ifd.validity_sidecar(true, Default::default()),
        ValiditySidecar::PlanarAlpha(3)
    ));
    assert!(matches!(
        ifd.validity_sidecar(false, Default::default()),
        ValiditySidecar::None
    ));

    // Attach matching internal mask IFD -> exclusively selects Mask even when planar alpha is present.
    ifd.mask_ifd = Some(Box::new(cogzilla_tiff::MaskIfdMeta {
        width: ifd.width,
        height: ifd.height,
        tile_width: ifd.tile_width,
        tile_height: ifd.tile_height,
        tiles_across: ifd.tiles_across,
        tiles_down: ifd.tiles_down,
        bits_per_sample: 8,
        compression: cogzilla_tiff::Compression::None,
        predictor: cogzilla_tiff::Predictor::None,
        is_stripped: false,
        tile_offsets: vec![0].into_boxed_slice(),
        tile_byte_counts: vec![0].into_boxed_slice(),
        layout: cogzilla_codec::MaskBlockLayout {
            tile_width: ifd.tile_width,
            tile_height: ifd.tile_height,
            bits_per_sample: 8,
            compression: cogzilla_tiff::Compression::None,
            predictor: cogzilla_tiff::Predictor::None,
        },
    }));
    assert!(matches!(
        ifd.validity_sidecar(true, Default::default()),
        ValiditySidecar::Mask(_)
    ));
    // APPLY_MASK=false disables both mask and planar alpha.
    assert!(matches!(
        ifd.validity_sidecar(false, Default::default()),
        ValiditySidecar::None
    ));
    // Clear to avoid unused mut warning on `idx`.
    let _ = &mut idx;
}

#[test]
fn shared_single_strip_mask_counted_once_against_compressed_cap() {
    // 8192x8192 image with 256x256 tiles (32x32 = 1024 tiles) and a single 1.9 MB 1-bit mask
    // strip shared across all tiles. Requesting 144 tiles must count the 1.9 MB mask strip
    // once, not 144 * 1.9 MB = 273 MB (> 256 MiB cap).
    let idx = parse_cog(&build_sparse_tiled_tiff(16, 8, 1)).unwrap();
    let mut ifd = idx.ifds[0].clone();
    ifd.width = 8192;
    ifd.height = 8192;
    ifd.tile_width = 256;
    ifd.tile_height = 256;
    ifd.tiles_across = 32;
    ifd.tiles_down = 32;
    ifd.tile_offsets = vec![1024u64; 1024].into_boxed_slice();
    ifd.tile_byte_counts = vec![1024u32; 1024].into_boxed_slice();
    ifd.mask_ifd = Some(Box::new(cogzilla_tiff::MaskIfdMeta {
        width: 8192,
        height: 8192,
        tile_width: 8192,
        tile_height: 8192,
        tiles_across: 1,
        tiles_down: 1,
        bits_per_sample: 1,
        compression: cogzilla_tiff::Compression::None,
        predictor: cogzilla_tiff::Predictor::None,
        is_stripped: true,
        tile_offsets: vec![4096].into_boxed_slice(),
        tile_byte_counts: vec![1_900_000].into_boxed_slice(),
        layout: cogzilla_codec::MaskBlockLayout {
            tile_width: 8192,
            tile_height: 8192,
            bits_per_sample: 1,
            compression: cogzilla_tiff::Compression::None,
            predictor: cogzilla_tiff::Predictor::None,
        },
    }));
    validate_block_request_caps(&ifd, Default::default(), 0u32..144)
        .expect("shared 1.9 MB single-strip mask must be counted once across 144 tiles");
}

#[tokio::test]
async fn planar_gray_alpha_tiff_block_and_cog_store_agree_with_and_without_mask_ifd_1698() {
    use cogzilla_raster::{BandIndex, Sample, SampleValue};
    use cogzilla_tiff::fixture::RawTiffBuilder;

    fn build_planar_ga(gray: [u8; 2], alpha: [u8; 2], mask: Option<[u8; 2]>) -> Vec<u8> {
        let mut b = RawTiffBuilder::new(2, 1)
            .new_subfile_type(0)
            .bands(2)
            .sample_format(1)
            .planar(2)
            .extra_samples(2)
            .rows_per_strip(1)
            .tiles_bytes(vec![gray.to_vec(), alpha.to_vec()]);
        if let Some(mask_bytes) = mask {
            b = b.page(
                RawTiffBuilder::new(2, 1)
                    .new_subfile_type(4)
                    .photometric(4)
                    .rows_per_strip(1)
                    .pixels_u8(&mask_bytes),
            );
        }
        b.build()
    }

    let dir = TmpDir::new("cogzilla_1698_planar_ga");
    let store = CogStore::new(1024 * 1024);

    // Case 1: Planar Gray+Alpha, no mask IFD -> [valid(7), invalid(7)].
    let bytes_no_mask = build_planar_ga([7, 7], [255, 0], None);
    let idx1 = parse_cog(&bytes_no_mask).unwrap();
    let tb1 = idx1
        .block(0, (0, 0), BandIndex::new(1).unwrap())
        .unwrap()
        .unwrap()
        .decode_from_slice(&bytes_no_mask)
        .unwrap();
    assert_eq!(
        tb1.sample(0),
        Some(Sample {
            value: SampleValue::U8(7),
            valid: true
        })
    );
    assert_eq!(
        tb1.sample(1),
        Some(Sample {
            value: SampleValue::U8(7),
            valid: false
        })
    );

    let p1 = dir.join("planar_ga_no_mask.tif");
    std::fs::write(&p1, &bytes_no_mask).unwrap();
    let cog1 = store.open_uri(p1.to_str().unwrap()).await.unwrap();
    let tiles1 = store.get_blocks(&cog1, 0, &[Some(0)]).await.unwrap();
    let b1 = &tiles1[0].as_ref().unwrap().bands[0];
    assert_eq!(b1.data.get_f32(0), 7.0);
    assert!(b1.data.get_f32(1).is_nan());

    // Case 2: Planar Gray+Alpha WITH conflicting mask IFD ([0, 255] vs alpha=[255, 0]) -> [invalid, valid(7)].
    let bytes_mask = build_planar_ga([7, 7], [255, 0], Some([0, 255]));
    let idx2 = parse_cog(&bytes_mask).unwrap();
    let tb2 = idx2
        .block(0, (0, 0), BandIndex::new(1).unwrap())
        .unwrap()
        .unwrap()
        .decode_from_slice(&bytes_mask)
        .unwrap();
    assert_eq!(
        tb2.sample(0),
        Some(Sample {
            value: SampleValue::U8(7),
            valid: false
        })
    );
    assert_eq!(
        tb2.sample(1),
        Some(Sample {
            value: SampleValue::U8(7),
            valid: true
        })
    );

    let p2 = dir.join("planar_ga_with_mask.tif");
    std::fs::write(&p2, &bytes_mask).unwrap();
    let cog2 = store.open_uri(p2.to_str().unwrap()).await.unwrap();
    let tiles2 = store.get_blocks(&cog2, 0, &[Some(0)]).await.unwrap();
    let b2 = &tiles2[0].as_ref().unwrap().bands[0];
    assert!(
        b2.data.get_f32(0).is_nan(),
        "mask=0 must invalidate pixel 0 in CogStore"
    );
    assert_eq!(
        b2.data.get_f32(1),
        7.0,
        "mask=255 must keep pixel 1 valid in CogStore"
    );
}

#[tokio::test]
async fn local_single_block_sync_preserves_internal_mask_over_chunky_alpha_and_caches_valid_1698() {
    use cogzilla_tiff::fixture::RawTiffBuilder;

    // Chunky Gray+Alpha (1x1): color=7, alpha=0, internal mask=255.
    // Internal mask must take exclusive precedence over alpha=0 on BOTH the cold
    // single-block `try_get_blocks_sync` miss AND the subsequent cache hit.
    let buf = RawTiffBuilder::new(1, 1)
        .new_subfile_type(0)
        .bands(2)
        .sample_format(1)
        .extra_samples(2)
        .rows_per_strip(1)
        .pixels_u8(&[7, 0])
        .page(
            RawTiffBuilder::new(1, 1)
                .new_subfile_type(4)
                .photometric(4)
                .rows_per_strip(1)
                .pixels_u8(&[255]),
        )
        .build();

    let dir = TmpDir::new("cogzilla_1698_sync_mask");
    let path = dir.join("chunky_ga_mask255.tif");
    std::fs::write(&path, &buf).unwrap();

    let store = CogStore::new(1024 * 1024);
    let cog = store.open_uri(path.to_str().unwrap()).await.unwrap();

    // Cold single-block sync path must preserve color=7 as valid.
    let cold = store
        .try_get_blocks_sync(&cog, 0, &[Some(0)])
        .unwrap()
        .expect("single local block must resolve synchronously");
    assert_eq!(
        cold[0].as_ref().unwrap().bands[0].data.get_f32(0),
        7.0,
        "cold try_get_blocks_sync must preserve color=7 when internal mask=255 overrides alpha=0"
    );

    // Subsequent cache hit must also return valid 7.
    let warm = store
        .try_get_blocks_sync(&cog, 0, &[Some(0)])
        .unwrap()
        .expect("cached block must resolve synchronously");
    assert_eq!(
        warm[0].as_ref().unwrap().bands[0].data.get_f32(0),
        7.0,
        "cached hit after try_get_blocks_sync must still preserve color=7 as valid"
    );
}

#[tokio::test]
async fn planar_alpha_direct_band_read_ignores_gdal_nodata_255_in_tiff_block_and_cog_store_1698() {
    use cogzilla_raster::{BandIndex, Sample, SampleValue};
    use cogzilla_tiff::fixture::RawTiffBuilder;

    // Planar Gray+Alpha (2x1) with GDAL_NODATA="255":
    //   gray  = [7, 255]
    //   alpha = [255, 0]
    // Reading the planar alpha band (plane 1 / BandIndex 2) directly must keep 255 valid
    // through BOTH TiffBlock and CogStore.
    let buf = RawTiffBuilder::new(2, 1)
        .new_subfile_type(0)
        .bands(2)
        .sample_format(1)
        .planar(2)
        .extra_samples(2)
        .nodata("255")
        .rows_per_strip(1)
        .tiles_bytes(vec![vec![7, 255], vec![255, 0]])
        .build();

    // 1. TiffBlock direct read of planar alpha band (BandIndex 2).
    let idx = parse_cog(&buf).unwrap();
    let alpha_tb = idx
        .block(0, (0, 0), BandIndex::new(2).unwrap())
        .unwrap()
        .unwrap()
        .decode_from_slice(&buf)
        .unwrap();
    assert_eq!(
        alpha_tb.sample(0),
        Some(Sample {
            value: SampleValue::U8(255),
            valid: true
        })
    );
    assert_eq!(
        alpha_tb.sample(1),
        Some(Sample {
            value: SampleValue::U8(0),
            valid: true
        })
    );

    // 2. CogStore direct read of planar alpha tile (tile_idx = 1) via both local & ByteStore paths.
    let dir = TmpDir::new("cogzilla_1698_planar_alpha_nd");
    let path = dir.join("planar_ga_nd255.tif");
    std::fs::write(&path, &buf).unwrap();

    let store = CogStore::new(1024 * 1024);
    let cog = store.open_uri(path.to_str().unwrap()).await.unwrap();
    let tiles = store.get_blocks(&cog, 0, &[Some(1)]).await.unwrap();
    let alpha_band = &tiles[0].as_ref().unwrap().bands[0];
    assert_eq!(
        alpha_band.data.get_f32(0),
        255.0,
        "CogStore direct planar alpha read must keep alpha=255 valid even with GDAL_NODATA=255"
    );
    assert_eq!(alpha_band.data.get_f32(1), 0.0);
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[tokio::test]
async fn probe_block_cache_missing_tile_offset_leaves_zero_inflight_1662() {
    let store = CogStore::new(1024 * 1024);
    let mut idx = parse_cog(&build_sparse_tiled_tiff(16, 8, 1)).unwrap();
    // Mismatched tables: nonzero byte count at index 0, but empty tile_offsets.
    let mut ifd = idx.ifds[0].clone();
    ifd.tile_byte_counts = vec![16].into_boxed_slice();
    ifd.tile_offsets = vec![].into_boxed_slice();
    idx.ifds = Arc::from([ifd]);
    let cog = OpenedCog::from_index(42, "mem://corrupt-1662.tif", idx);

    // Both calls must fail immediately with bounds error and leave in_flight_count() == 0.
    for attempt in 0..2 {
        let res = tokio::time::timeout(
            std::time::Duration::from_millis(200),
            store.get_blocks_unmasked(&cog, 0, &[Some(0)]),
        )
        .await
        .unwrap_or_else(|_| panic!("attempt {attempt} must not hang on abandoned InFlight slot"));
        assert!(res.is_err(), "attempt {attempt} must return bounds error");
        assert_eq!(store.cache.in_flight_count(), 0);
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[tokio::test]
async fn fetch_cog_blocks_with_store_rechecks_take_outcome_on_cache_none_1662() {
    use crate::test_store::{HookByteStore, Op};

    let tiff = build_non_sparse_tiled_u8_tiff(16);
    let idx = parse_cog(&tiff).unwrap();
    let mem = crate::MemoryByteStore::new();
    mem.insert("mem://take-outcome-1662.tif", tiff);
    let store = HookByteStore::new(mem);
    let cog = Arc::new(OpenedCog::from_index(
        1662,
        "mem://take-outcome-1662.tif",
        idx,
    ));
    let cache = Arc::new(SingleflightBlockCache::new(1024 * 1024));
    let key = BlockKey {
        dataset_id: cog.id,
        ifd_idx: 0,
        tile_idx: 0,
    };

    // 1. Leader fails while waiter is parked: peek_state == None, take_outcome == Some(Err).
    //    Waiter must propagate the shared 503 error without issuing a store retry.
    let LookupResult::Owner(f_err) = cache.acquire(key) else {
        panic!("expected Owner");
    };
    let guard_err = cache.guard(key, f_err);
    let waiter_err = {
        let store = store.clone();
        let cache = cache.clone();
        let cog = cog.clone();
        tokio::spawn(async move {
            fetch_cog_blocks_with_store::<_, true>(&store, &cache, None, &cog, 0, &[0], 1).await
        })
    };
    tokio::task::yield_now().await;
    guard_err.fail(Arc::new(IoError::HttpStatus {
        status: 503,
        url: "mem://take-outcome-1662.tif".into(),
    }));
    assert!(cache.peek_state(&key).is_none());
    let err = waiter_err
        .await
        .unwrap()
        .expect_err("waiter must observe leader's shared 503 error");
    assert!(matches!(
        err.root(),
        IoError::HttpStatus { status: 503, .. }
    ));
    assert_eq!(
        store.count(Op::Range),
        0,
        "failed leader must not trigger retry"
    );

    // 2. Leader completes and entry is immediately cleared so peek_state == None while
    //    take_outcome == Some(Ok(tile)): waiter must return that exact tile with 0 retries.
    let expected_tile = Arc::new(DecodedTile {
        bands: vec![cogzilla_codec::DecodedBand {
            data: cogzilla_codec::AlignedF32Slab::filled(16 * 16, 42.0).into(),
            width: 16,
            height: 16,
            stats: cogzilla_codec::BlockStats {
                all_nodata: false,
                no_nodata: true,
                min: 42.0,
                max: 42.0,
            },
        }],
    });
    let LookupResult::Owner(f_ok) = cache.acquire(key) else {
        panic!("expected Owner");
    };
    let guard_ok = cache.guard(key, f_ok);
    let waiter_ok = {
        let store = store.clone();
        let cache = cache.clone();
        let cog = cog.clone();
        tokio::spawn(async move {
            fetch_cog_blocks_with_store::<_, true>(&store, &cache, None, &cog, 0, &[0], 1).await
        })
    };
    tokio::task::yield_now().await;
    guard_ok.complete(expected_tile.clone());
    cache.clear();
    assert!(cache.peek_state(&key).is_none());
    let tiles = waiter_ok
        .await
        .unwrap()
        .expect("waiter must recover completed tile via take_outcome even after clear");
    let got = tiles[0].as_ref().expect("expected decoded tile");
    assert!(Arc::ptr_eq(got, &expected_tile));
    assert_eq!(
        store.count(Op::Range),
        0,
        "completed+cleared leader must not trigger retry"
    );

    // 3. Leader is cancelled (guard dropped without outcome): peek_state == None and
    //    take_outcome == None, so waiter must take over and fetch from store once.
    let LookupResult::Owner(f_cancel) = cache.acquire(key) else {
        panic!("expected Owner");
    };
    let guard_cancel = cache.guard(key, f_cancel);
    let waiter_cancel = {
        let store = store.clone();
        let cache = cache.clone();
        let cog = cog.clone();
        tokio::spawn(async move {
            fetch_cog_blocks_with_store::<_, true>(&store, &cache, None, &cog, 0, &[0], 1).await
        })
    };
    tokio::task::yield_now().await;
    drop(guard_cancel);
    let tiles = waiter_cancel
        .await
        .unwrap()
        .expect("waiter must take over after leader cancellation");
    assert!(tiles[0].is_some());
    assert_eq!(
        store.count(Op::Range),
        1,
        "cancelled leader must trigger exactly 1 retry"
    );
}

#[test]
fn heavy_lane_permits_matches_expected_core_counts() {
    assert_eq!(heavy_lane_permits(0), 1);
    assert_eq!(heavy_lane_permits(1), 1);
    assert_eq!(heavy_lane_permits(2), 2);
    assert_eq!(heavy_lane_permits(3), 2);
    assert_eq!(heavy_lane_permits(4), 3);
    assert_eq!(heavy_lane_permits(8), 6);
    assert_eq!(heavy_lane_permits(48), 36);
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[tokio::test]
async fn gcs_limiter_for_uri_matches_fetch_uri_bytes_origin_key_1631() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::sync::oneshot;

    // 1. Default/ambient endpoint: `limiter_for_uri` populates the exact canonical OriginKey
    //    for both `gs://` and `/vsigs/` URIs, sharing one limiter.
    let store = CogStore::new(1024 * 1024);
    let gs_uri = "gs://bucket-1631/dir/file.tif";
    let vsigs_uri = "/vsigs/bucket-1631/other/file.tif";
    let lim_gs = store.limiter_for_uri(gs_uri);
    let lim_vsigs = store.limiter_for_uri(vsigs_uri);
    assert!(
        Arc::ptr_eq(&lim_gs, &lim_vsigs),
        "gs:// and /vsigs/ for the same bucket must share one limiter"
    );
    let ambient_ep = crate::cloud::GcsConfig::from_env().endpoint;
    let expected_key = upstream_origin_key(gs_uri, None, Some(&ambient_ep), None);
    let lim_expected = store
        .upstream_limiter
        .get_origin(&expected_key)
        .expect("limiter_for_uri must populate the canonical GCS OriginKey");
    assert!(Arc::ptr_eq(&lim_gs, &lim_expected));
    assert_eq!(store.upstream_limiter.origin_count(), 1);

    // 2. Real `fetch_uri_bytes` end-to-end against a gated local loopback listener:
    //    proves `fetch_uri_bytes` acquires its permit from the exact `Arc<AimdLimiter>`
    //    returned by `limiter_for_uri` and never creates a second limiter in the pool.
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
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello")
            .await;
    });

    let mut custom_store = CogStore::new(1024 * 1024);
    custom_store.gcs_cfg = Some(crate::cloud::GcsConfig {
        endpoint: format!("http://{addr}"),
        no_sign: true,
        bearer_token: None,
        hmac_access_key: None,
        hmac_secret_key: None,
        user_project: None,
        max_retries: 0,
    });

    let custom_uri = "gs://custom-bkt-1631/doc.json";
    let lim = custom_store.limiter_for_uri(custom_uri);
    assert_eq!(custom_store.upstream_limiter.origin_count(), 1);
    assert_eq!(lim.in_flight(), 0);

    let lim_check = Arc::clone(&lim);
    let pool_check = Arc::clone(&custom_store.upstream_limiter);
    let observer = tokio::spawn(async move {
        in_flight_rx.await.unwrap();
        assert_eq!(
            lim_check.in_flight(),
            1,
            "fetch_uri_bytes must hold an in-flight permit on the limiter returned by limiter_for_uri"
        );
        assert_eq!(
            pool_check.origin_count(),
            1,
            "fetch_uri_bytes must not create a second limiter in OriginLimiterPool"
        );
        let _ = release_tx.send(());
    });

    let body = tokio::time::timeout(Duration::from_secs(10), async {
        let res = custom_store
            .fetch_uri_bytes(custom_uri, 1024)
            .await
            .unwrap();
        observer.await.unwrap();
        srv.await.unwrap();
        res
    })
    .await
    .expect("GCS fetch_uri_bytes origin-key test timed out");

    assert_eq!(&body[..], b"hello");
    assert_eq!(lim.in_flight(), 0);
    assert_eq!(custom_store.upstream_limiter.origin_count(), 1);
}

#[tokio::test]
async fn coalescer_sparse_uri_bypass_rejects_mid_file_truncation() {
    use crate::byte_store::ByteStore;
    use crate::test_http::{MockHttpServer, MockResponse};
    use crate::test_store::tile_reqs;

    let srv = MockHttpServer::spawn(|req| {
        let (start, end) = req.range_span(1000).unwrap();
        let end = end.min(149);
        MockResponse::partial(vec![0; end - start + 1], start, end, 1000)
    })
    .await;
    let mut store = CogStore::new(1024 * 1024);
    store.range_coalescer = Arc::new(crate::coalescer::RemoteRangeCoalescer::new_adaptive(
        Duration::from_millis(3),
        Duration::from_millis(10),
        0,
        1024,
    ));
    let url = format!("http://{}/sparse", srv.addr());
    let first = store.get_ranges(&url, &tile_reqs(&[(0, 1)]), 8).await;
    assert_eq!(first.unwrap()[0].len(), 1);
    tokio::time::sleep(Duration::from_millis(25)).await;
    // Batched errors are wrapped in Shared. A direct Transport error proves bypass ran.
    let err = store
        .get_ranges(&url, &tile_reqs(&[(100, 100)]), 8)
        .await
        .unwrap_err();
    assert!(
        matches!(err, IoError::Transport(ref msg) if msg.contains("expected 100 bytes")
        && msg.contains("Content-Range covers 50")),
        "{err:?}"
    );
}

#[tokio::test]
async fn get_ranges_rejects_u64_overflow_without_upstream_request_1665() {
    use crate::byte_store::ByteStore;
    use crate::test_http::{MockHttpServer, MockResponse};
    use crate::test_store::tile_reqs;

    // 1. Local file path: overflowing ranges return explicit InvalidUri error instead of wrapping.
    let tmp = std::env::temp_dir().join(format!("cgz_overflow_1665_{}.bin", std::process::id()));
    std::fs::write(&tmp, b"0123456789abcdef").unwrap();
    let store = CogStore::new(1024 * 1024);
    let path_str = tmp.to_str().unwrap();

    for bad in [(u64::MAX, 1), (u64::MAX - 10, 11)] {
        let err = store
            .get_ranges(path_str, &tile_reqs(&[bad]), 8)
            .await
            .unwrap_err();
        assert!(
            matches!(err, IoError::InvalidUri(ref msg) if msg.contains("overflows u64")),
            "expected InvalidUri overflow error for {bad:?}, got {err:?}"
        );
    }
    let _ = std::fs::remove_file(&tmp);

    // 2. Remote HTTP URI with range coalescing enabled: single-range overflow must bypass
    //    the coalescer fast path and fail before opening any upstream connection.
    let srv = MockHttpServer::spawn(|_| MockResponse::ok("")).await;
    let addr = srv.addr();

    let mut coalesced_store = CogStore::new(1024 * 1024);
    coalesced_store.range_coalescer = Arc::new(crate::coalescer::RemoteRangeCoalescer::new(
        Duration::from_millis(5),
        32 * 1024,
        1024 * 1024,
    ));
    let url = format!("http://{addr}/overflow.tif");
    let err = coalesced_store
        .get_ranges(&url, &tile_reqs(&[(u64::MAX, 1)]), 8)
        .await
        .unwrap_err();
    assert!(
        matches!(err, IoError::InvalidUri(ref msg) if msg.contains("overflows u64")),
        "expected InvalidUri overflow error for remote single range, got {err:?}"
    );
    assert_eq!(
        srv.hits(),
        0,
        "overflowing range must be rejected before issuing any upstream request"
    );
}

#[tokio::test]
async fn cloud_conditional_probe_403_propagates_without_second_get_1901() {
    use crate::test_http::{MockHttpServer, MockResponse};

    let srv = MockHttpServer::spawn(|_| MockResponse::status(403, "")).await;
    let addr = srv.addr();

    let cfg = crate::s3::S3Config {
        endpoint_url: Some(format!("http://{addr}")),
        region: "us-east-1".into(),
        force_path_style: true,
        no_sign_request: true,
        max_retries: 0,
        ..Default::default()
    };
    let mut store = CogStore::builder()
        .allowlist(crate::UrlAllowlist::allow_all())
        .build();
    store.s3_cfg = Some(cfg);
    let pinned = crate::RemoteValidator {
        etag: Some("\"v1\"".into()),
        last_modified: None,
    };

    let err = store
        .fetch_uri_bytes_conditional("s3://test-bucket/meta.json", 1024, Some(&pinned))
        .await
        .unwrap_err();
    assert!(
        matches!(err, IoError::HttpStatus { status: 403, .. }),
        "expected HttpStatus 403 from cloud conditional probe, got {err:?}"
    );
    assert_eq!(
        srv.hits(),
        1,
        "403 from revalidate_remote must propagate without issuing a second GET"
    );
}

#[test]
fn open_publication_checks_only_its_uri_and_full_flushes() {
    let store = CogStore::new(1024);
    let epoch = store.invalidation_epoch.load(Ordering::Acquire);
    store.invalidate_uri("a", None);
    assert!(store.uri_invalidated_since(epoch, "a"));
    assert!(!store.uri_invalidated_since(epoch, "b"));
    store.clear_open_uris();
    assert!(store.uri_invalidated_since(epoch, "b"));
}

#[tokio::test]
async fn concurrent_multi_range_uri_reads_preserve_order_empty_ranges_and_eof() {
    use crate::byte_store::ByteStore;
    use crate::test_http::{MockHttpServer, MockResponse};
    use crate::test_store::tile_reqs;
    let server = MockHttpServer::spawn(|req| {
        assert_eq!(req.header("if-match"), Some("\"v1\""));
        MockResponse::range_bytes(&req, b"0123456789").header("ETag", "\"v1\"")
    })
    .await;
    let store = CogStore::new(1024).with_range_coalesce_window(Duration::from_millis(8));
    let uri = server.url();
    let validator = crate::RemoteValidator {
        etag: Some("\"v1\"".into()),
        last_modified: None,
    };
    let (a_reqs, b_reqs) = (
        tile_reqs(&[(8, 8), (4, 0), (1, 2)]),
        tile_reqs(&[(5, 2), (0, 1)]),
    );
    let (a, b) = tokio::join!(
        store.get_ranges_validated(&uri, &a_reqs, 8, Some(&validator)),
        store.get_ranges_validated(&uri, &b_reqs, 8, Some(&validator)),
    );
    assert_eq!(
        a.unwrap().iter().map(AsRef::as_ref).collect::<Vec<_>>(),
        [b"89".as_slice(), b"", b"12"]
    );
    assert_eq!(b.unwrap().concat(), b"560");
    assert_eq!(server.hits(), 1);
}

#[tokio::test]
async fn coalesces_remote_masked_tiles_across_block_requests() {
    use crate::test_http::{MockHttpServer, MockResponse};
    use cogzilla_tiff::fixture::RawTiffBuilder;
    // Primary blocks larger than the speculative header force remote block misses.
    let data = RawTiffBuilder::new(1024, 512)
        .tiled(512, 512)
        .tiles_bytes(vec![vec![7; 512 * 512], vec![8; 512 * 512]])
        .page(
            RawTiffBuilder::new(1024, 512)
                .new_subfile_type(4)
                .photometric(4)
                .tiled(512, 512)
                .tiles_bytes(vec![vec![0; 512 * 512], vec![255; 512 * 512]]),
        )
        .build();
    let server = MockHttpServer::spawn(move |req| MockResponse::range_bytes(&req, &data)).await;
    let store = CogStore::new(8 << 20).with_range_coalesce_window(Duration::from_millis(10));
    let cog = store.open_uri(&server.url()).await.unwrap();
    assert!(cog.index.ifds[0].mask_ifd.is_some());
    let before = server.hits();
    let (left, right) = tokio::join!(
        store.get_blocks(&cog, 0, &[Some(0)]),
        store.get_blocks(&cog, 0, &[Some(1)]),
    );
    assert!(
        left.unwrap()[0].as_ref().unwrap().bands[0]
            .data
            .get_f32(0)
            .is_nan()
    );
    assert_eq!(
        right.unwrap()[0].as_ref().unwrap().bands[0].data.get_f32(0),
        8.
    );
    assert_eq!(server.hits() - before, 1);
}

impl CogStore {
    pub(crate) fn coalescer_for_test(&self) -> &crate::coalescer::RemoteRangeCoalescer {
        &self.range_coalescer
    }
}

#[test]
fn builder_env_defaults_and_warnings() {
    // Keep environment changes isolated from concurrently running tests.
    if std::env::var_os("COGZILLA_TEST_BUILDER_ENV").is_some() {
        assert!(!CogStore::builder().build().range_coalescer.is_enabled());
        assert_eq!(
            crate::limiter::positive_env::<usize>("COGZILLA_MAX_UPSTREAM_ORIGINS"),
            Some(42)
        );
        return;
    }
    let result = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["builder_env_defaults_and_warnings", "--nocapture"])
        .env("COGZILLA_TEST_BUILDER_ENV", "1")
        .env_remove("COGZILLA_RANGE_COALESCE_MS")
        .env("GDAL_HTTP_TIMEOUT", "30s")
        .env("GDAL_HTTP_CONNECTTIMEOUT", "0")
        .env("COGZILLA_MAX_UPSTREAM_FETCHES", "0")
        .env("COGZILLA_MAX_UPSTREAM_ORIGINS", " 42 ")
        .env("COGZILLA_UPSTREAM_PERMIT_TIMEOUT_SECS", "bad")
        .env("COGZILLA_UPSTREAM_FETCH_DEADLINE_SECS", "-1")
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(result.status.success(), "{stderr}");
    for name in [
        "GDAL_HTTP_TIMEOUT",
        "GDAL_HTTP_CONNECTTIMEOUT",
        "COGZILLA_MAX_UPSTREAM_FETCHES",
        "COGZILLA_UPSTREAM_PERMIT_TIMEOUT_SECS",
        "COGZILLA_UPSTREAM_FETCH_DEADLINE_SECS",
    ] {
        assert!(stderr.contains(&format!("warning: {name}=")), "{stderr}");
    }
    assert!(!stderr.contains("warning: COGZILLA_MAX_UPSTREAM_ORIGINS="));
}

#[tokio::test]
async fn metadata_lru_turnover_and_scheme_remount_invalidate_cleanly_3358() {
    // 1. Metadata capacity 1: opening B evicts A and MUST record a scoped invalidation for A
    //    so downstream TileCache flushes stale encoded tiles / false 304s (zero concurrency).
    let mem_a = crate::MemoryByteStore::new();
    let tiff_a = build_two_tile_u8_tiff(16, 10);
    let tiff_b = build_two_tile_u8_tiff(16, 20);
    mem_a.insert("mem://a.tif", tiff_a);
    mem_a.insert("mem://b.tif", tiff_b);

    let store = CogStore::with_limits(
        1024 * 1024,
        1,
        Arc::new(crate::limiter::OriginLimiterPool::from_env()),
    );
    store.register_scheme_store("mem", mem_a).unwrap();

    let _cog_a = store.open_uri("mem://a.tif").await.unwrap();
    let epoch_before = store.invalidation_epoch.load(Ordering::Acquire);
    let _cog_b = store.open_uri("mem://b.tif").await.unwrap();
    let epoch_after = store.invalidation_epoch.load(Ordering::Acquire);
    assert!(
        epoch_after > epoch_before,
        "LRU metadata eviction of A must advance invalidation_epoch"
    );

    // 2. Scheme remount A -> B: evicts old handles, advances epoch, and namespaces disk_cache_uri.
    let cog_b_mount1 = store.open_uri("mem://b.tif").await.unwrap();
    let dc_uri_mount1 = cog_b_mount1.disk_cache_uri().unwrap().into_owned();
    let ep_pre_remount = store.invalidation_epoch.load(Ordering::Acquire);

    let mem_b = crate::MemoryByteStore::new();
    let tiff_b_v2 = build_two_tile_u8_tiff(16, 99);
    mem_b.insert("mem://b.tif", tiff_b_v2);
    store.register_scheme_store("mem", mem_b).unwrap();

    assert!(store.invalidation_epoch.load(Ordering::Acquire) > ep_pre_remount);
    let cog_b_mount2 = store.open_uri("mem://b.tif").await.unwrap();
    assert_ne!(cog_b_mount1.id, cog_b_mount2.id);
    assert_ne!(
        dc_uri_mount1,
        cog_b_mount2.disk_cache_uri().unwrap().as_ref(),
        "scheme remount must namespace disk_cache_uri by mount_id"
    );
    let blocks = store
        .get_blocks(&cog_b_mount2, 0, &[Some(0)])
        .await
        .unwrap();
    assert_eq!(blocks[0].as_ref().unwrap().bands[0].data.get_f32(0), 99.0);
}

#[test]
fn nodata_view_preserves_immutable_physical_fill_and_exact_u64_sparse_tile_3353() {
    use cogzilla_raster::SampleType;
    use cogzilla_tiff::fixture::{CogIndexBuilder, IfdMetaBuilder};

    // 1. Nested views 7 -> 10 -> 12 and direct 7 -> 12 must agree on physical fill 7
    // regardless of cache warm order, and rpc_view must preserve immutable physical_fill.
    let ifd_u16 = IfdMetaBuilder::new(16, 16)
        .tile_size(16, 16)
        .bands(1)
        .sample_type(SampleType::Uint16)
        .offsets_and_counts(vec![0], vec![0])
        .build();
    let idx7 = CogIndexBuilder::from_ifd(ifd_u16).nodata(7.0).build();
    let base = OpenedCog::from_index(100, "mem://nested_fill.tif", idx7);
    let v10 = base.nodata_view(10.0, Some(10), Some(10)).unwrap();
    let v12_nested = v10.nodata_view(12.0, Some(12), Some(12)).unwrap();
    let v12_direct = base.nodata_view(12.0, Some(12), Some(12)).unwrap();
    assert_eq!(v12_nested.sparse_fill, Some(7.0));
    assert_eq!(v12_direct.sparse_fill, Some(7.0));
    assert_eq!(v12_nested.sparse_fill_scalar, v12_direct.sparse_fill_scalar);

    // Warm in both orders (nested-first and direct-first) and confirm both return 7.
    for (first, second) in [(&v12_nested, &v12_direct), (&v12_direct, &v12_nested)] {
        let cache = crate::cache::SingleflightBlockCache::new(1024 * 1024);
        let t1 = super::opened::sparse_tile_for_cog(&cache, first, 0).expect("first sparse tile");
        let t2 = super::opened::sparse_tile_for_cog(&cache, second, 0).expect("second sparse tile");
        for t in [&t1, &t2] {
            match &t.bands[0].data {
                cogzilla_codec::BandData::F32(slab) => {
                    assert!(
                        slab.as_slice().iter().all(|&v| v == 7.0),
                        "got {:?}",
                        &slab.as_slice()[..4]
                    );
                }
                other => panic!("expected BandData::F32, got {other:?}"),
            }
        }
    }

    // rpc_view must preserve source_id, physical_fill, and sparse_fill_scalar across 7 -> 10 -> rpc -> 12.
    let v10_rpc = v10
        .rpc_view(sample_valid_rpc(37.5))
        .expect("valid rpc view");
    assert_eq!(v10_rpc.source_id, base.source_id);
    assert_eq!(v10_rpc.sparse_fill_scalar, v10.sparse_fill_scalar);
    let v12_via_rpc = v10_rpc.nodata_view(12.0, Some(12), Some(12)).unwrap();
    assert_eq!(v12_via_rpc.sparse_fill, Some(7.0));
    assert_eq!(
        v12_via_rpc.sparse_fill_scalar,
        v12_direct.sparse_fill_scalar
    );

    // 2. Unmasked sparse UInt64 tile with original nodata 9007199254740993 (> 2^53) and override 0
    // must materialize exact 9007199254740993u64, never rounded to 9007199254740992u64.
    const EXACT_U64: u64 = 9_007_199_254_740_993;
    let ifd_u64 = IfdMetaBuilder::new(4, 4)
        .tile_size(4, 4)
        .bands(1)
        .sample_type(SampleType::Uint64)
        .offsets_and_counts(vec![0], vec![0])
        .build();
    let mut idx_u64 = CogIndexBuilder::from_ifd(ifd_u64)
        .nodata(EXACT_U64 as f64)
        .build();
    idx_u64.nodata_u64 = Some(EXACT_U64);
    let base_u64 = OpenedCog::from_index(101, "mem://sparse_u64.tif", idx_u64);
    let view_0 = base_u64.nodata_view(0.0, Some(0), Some(0)).unwrap();
    let cache = crate::cache::SingleflightBlockCache::new(1024 * 1024);
    let tile = super::opened::sparse_tile_for_cog(&cache, &view_0, 0).expect("sparse u64 tile");
    match &tile.bands[0].data {
        cogzilla_codec::BandData::U64 { data, .. } => {
            assert!(data.iter().all(|&v| v == EXACT_U64), "got {:?}", &data[..4]);
        }
        other => panic!("expected BandData::U64, got {other:?}"),
    }

    // 3. Restoring an exact signed Int64 sentinel > 2^53 with only exact_i64 supplied must
    // NOT round through f64 into exact_u64 (9007199254740992) and leak a sparse tile.
    const EXACT_I64: i64 = 9_007_199_254_740_993;
    let ifd_i64 = IfdMetaBuilder::new(4, 4)
        .tile_size(4, 4)
        .bands(1)
        .sample_type(SampleType::Int64)
        .offsets_and_counts(vec![0], vec![0])
        .build();
    let mut idx_i64 = CogIndexBuilder::from_ifd(ifd_i64)
        .nodata(EXACT_I64 as f64)
        .build();
    idx_i64.nodata_i64 = Some(EXACT_I64);
    let base_i64 = OpenedCog::from_index(102, "mem://sparse_i64.tif", idx_i64);
    let view_i64_0 = base_i64.nodata_view(0.0, Some(0), None).unwrap();
    assert!(view_i64_0.sparse_fill_scalar.is_some());
    let restored = view_i64_0
        .nodata_view(EXACT_I64 as f64, Some(EXACT_I64), None)
        .unwrap();
    assert_eq!(
        restored.sparse_fill_scalar, None,
        "restoring exact signed sentinel must keep unwritten sparse tiles masked"
    );
}

#[test]
fn merge_remote_fetch_error_source_changed_and_cancelled_precedence_3357() {
    use super::block_fetch::merge_remote_fetch_error;

    let transient = || IoError::HttpStatus {
        status: 503,
        url: "https://example.test/a.tif".into(),
    };
    let changed = || IoError::SourceChanged {
        url: "https://example.test/a.tif".into(),
    };
    let cancelled = || IoError::Work(cogzilla_rt::WorkError::Cancelled);

    // Order 1: transient first, then SourceChanged -> SourceChanged wins.
    let mut slot = None;
    merge_remote_fetch_error(&mut slot, transient());
    merge_remote_fetch_error(&mut slot, changed());
    assert!(matches!(
        slot.as_ref().map(IoError::root),
        Some(IoError::SourceChanged { .. })
    ));

    // Order 2: SourceChanged first, then transient -> SourceChanged stays.
    let mut slot = None;
    merge_remote_fetch_error(&mut slot, changed());
    merge_remote_fetch_error(&mut slot, transient());
    assert!(matches!(
        slot.as_ref().map(IoError::root),
        Some(IoError::SourceChanged { .. })
    ));

    // Shared-wrapped SourceChanged also takes precedence over transient.
    let mut slot = None;
    merge_remote_fetch_error(&mut slot, transient());
    merge_remote_fetch_error(&mut slot, IoError::Shared(Arc::new(changed())));
    assert!(matches!(
        slot.as_ref().map(IoError::root),
        Some(IoError::SourceChanged { .. })
    ));

    // Cancellation is always terminal in both orders.
    let mut slot = None;
    merge_remote_fetch_error(&mut slot, changed());
    merge_remote_fetch_error(&mut slot, cancelled());
    assert_eq!(
        slot.as_ref().map(IoError::kind),
        Some(crate::error::ErrorKind::Cancelled)
    );

    let mut slot = None;
    merge_remote_fetch_error(&mut slot, cancelled());
    merge_remote_fetch_error(&mut slot, changed());
    assert_eq!(
        slot.as_ref().map(IoError::kind),
        Some(crate::error::ErrorKind::Cancelled)
    );
}

#[tokio::test]
async fn fallback_providers_isolate_shared_disk_cache_with_equal_strong_etags_3400() {
    let dir = TmpDir::new("cogzilla-fallback-disk-3400");
    let disk = Arc::new(
        crate::disk_cache::DiskBlockCache::open(&dir, 4 * 1024 * 1024).expect("open disk cache"),
    );

    let mem_a = crate::MemoryByteStore::new();
    mem_a.insert("mem://shared.tif", build_two_tile_u8_tiff(16, 11));
    let mem_b = crate::MemoryByteStore::new();
    mem_b.insert("mem://shared.tif", build_two_tile_u8_tiff(16, 77));

    let store_a = CogStore::builder()
        .raw_cache_mb(0)
        .disk_cache(Arc::clone(&disk))
        .fallback_store(mem_a)
        .build();
    let store_b = CogStore::builder()
        .raw_cache_mb(0)
        .disk_cache(Arc::clone(&disk))
        .fallback_store(mem_b)
        .build();

    let cog_a = store_a.open_uri("mem://shared.tif").await.unwrap();
    let cog_b = store_b.open_uri("mem://shared.tif").await.unwrap();
    assert_ne!(
        cog_a.disk_cache_uri().as_deref(),
        cog_b.disk_cache_uri().as_deref(),
        "independent fallback providers must get distinct disk_cache_uri namespaces even with equal strong ETags"
    );

    let blocks_a = store_a.get_blocks(&cog_a, 0, &[Some(0)]).await.unwrap();
    assert_eq!(blocks_a[0].as_ref().unwrap().bands[0].data.get_f32(0), 11.0);
    disk.flush();

    let blocks_b = store_b.get_blocks(&cog_b, 0, &[Some(0)]).await.unwrap();
    assert_eq!(
        blocks_b[0].as_ref().unwrap().bands[0].data.get_f32(0),
        77.0,
        "provider B must read B's pixels rather than colliding with provider A's disk entry"
    );
}

#[tokio::test]
async fn fresh_uri_reads_observe_local_atomic_rename_and_deletion_3400() {
    use crate::byte_store::ByteStore;

    let dir = TmpDir::new("cogzilla-local-rename-3400");
    let path = dir.join("sample.tif");
    let tmp_eq = dir.join("sample.tmp1");
    let tmp_big = dir.join("sample.tmp2");

    let tiff_a = build_two_tile_u8_tiff(16, 10);
    let tiff_b = build_two_tile_u8_tiff(16, 55);
    assert_eq!(tiff_a.len(), tiff_b.len());
    std::fs::write(&path, &tiff_a).unwrap();

    let store = CogStore::new(1024 * 1024);
    let uri = path.to_str().unwrap();
    let opened_a = store.open_uri(uri).await.unwrap();
    assert_eq!(
        store.get_size(uri).await.unwrap(),
        Some(tiff_a.len() as u64)
    );

    // Equal-length atomic rename: fresh ByteStore URI reads must see B while opened_a stays pinned.
    std::fs::write(&tmp_eq, &tiff_b).unwrap();
    std::fs::rename(&tmp_eq, &path).unwrap();
    let fresh_b = store
        .get_range_validated(uri, 0, tiff_b.len() as u64, None)
        .await
        .unwrap();
    assert_eq!(fresh_b.bytes.as_ref(), tiff_b.as_slice());

    // Changed-length atomic rename: get_size and get_range_validated observe new length.
    let mut tiff_big = tiff_b.clone();
    tiff_big.extend_from_slice(&[0u8; 64]);
    std::fs::write(&tmp_big, &tiff_big).unwrap();
    std::fs::rename(&tmp_big, &path).unwrap();
    assert_eq!(
        store.get_size(uri).await.unwrap(),
        Some(tiff_big.len() as u64)
    );

    // Deletion: get_size returns Ok(None) rather than reading the stale pinned FD.
    std::fs::remove_file(&path).unwrap();
    assert_eq!(store.get_size(uri).await.unwrap(), None);
    // Explicitly opened handle remains pinned to its original FD.
    let pinned = store.get_blocks(&opened_a, 0, &[Some(0)]).await.unwrap();
    assert_eq!(pinned[0].as_ref().unwrap().bands[0].data.get_f32(0), 10.0);
}

/// HTTP origin whose revalidation status can be forced (`0` = healthy), counting conditional
/// probes and unconditional reads.
async fn forced_status_origin(
    status: Arc<std::sync::atomic::AtomicU16>,
) -> (crate::test_http::MockHttpServer, Arc<[AtomicU64; 2]>) {
    use crate::test_http::{MockHttpServer, MockResponse};

    let tiff = build_two_tile_u8_tiff(16, 10);
    let hits: Arc<[AtomicU64; 2]> = Arc::default();
    let counted = Arc::clone(&hits);
    let server = MockHttpServer::spawn(move |req| {
        let conditional = req.header("if-none-match").is_some();
        counted[usize::from(!conditional)].fetch_add(1, Ordering::SeqCst);
        match status.load(Ordering::SeqCst) {
            0 if conditional => MockResponse::status(304, ""),
            0 => MockResponse::range_bytes(&req, &tiff),
            code => MockResponse::status(code, ""),
        }
        .header("ETag", "\"v1\"")
    })
    .await;
    (server, hits)
}

#[tokio::test]
async fn failed_freshness_check_retires_only_changed_or_gone_sources_3481() {
    let ttl = Duration::from_millis(200);
    for (code, gone) in [
        (503, false),
        (403, false),
        (404, true),
        (410, true),
        (416, true),
    ] {
        let status = Arc::new(std::sync::atomic::AtomicU16::new(0));
        let (server, hits) = forced_status_origin(Arc::clone(&status)).await;
        let mut store = CogStore::new(1024 * 1024);
        store.remote_cache_ttl = ttl;
        let url = server.url();
        let cog = store.open_uri(&url).await.unwrap();
        store.get_blocks(&cog, 0, &[Some(0)]).await.unwrap();
        let epoch = store.invalidation_epoch.load(Ordering::Acquire);

        tokio::time::sleep(ttl * 2).await;
        status.store(code, Ordering::SeqCst);
        // A failed check must not restart the TTL: the second request probes again.
        for _ in 0..2 {
            let probes = hits[0].load(Ordering::SeqCst);
            let reads = hits[1].load(Ordering::SeqCst);
            assert!(store.open_uri(&url).await.is_err(), "{code}");
            assert_eq!(
                store.invalidation_epoch.load(Ordering::Acquire) > epoch,
                gone,
                "{code}: wrong invalidation"
            );
            assert!(
                gone || hits[0].load(Ordering::SeqCst) > probes,
                "{code}: no revalidation"
            );
            assert!(
                gone || hits[1].load(Ordering::SeqCst) == reads,
                "{code}: refetched"
            );
        }

        status.store(0, Ordering::SeqCst);
        let reads = hits[1].load(Ordering::SeqCst);
        let again = store.open_uri(&url).await.unwrap();
        store.get_blocks(&again, 0, &[Some(0)]).await.unwrap();
        assert_eq!(again.id != cog.id, gone, "{code}: wrong handle");
        assert_eq!(
            hits[1].load(Ordering::SeqCst) > reads,
            gone,
            "{code}: header/block reuse"
        );
    }
}

#[tokio::test]
async fn waiters_share_a_failed_freshness_check_3481() {
    let status = Arc::new(std::sync::atomic::AtomicU16::new(0));
    let (server, hits) = forced_status_origin(Arc::clone(&status)).await;
    let mut store = CogStore::new(1024 * 1024);
    store.remote_cache_ttl = Duration::ZERO;
    let url = server.url();
    store.open_uri(&url).await.unwrap();

    status.store(403, Ordering::SeqCst);
    let probes = hits[0].load(Ordering::SeqCst);
    for result in futures_util::future::join_all((0..8).map(|_| store.open_uri(&url))).await {
        assert!(matches!(
            result.unwrap_err().root(),
            IoError::HttpStatus { status: 403, .. }
        ));
    }
    assert_eq!(
        hits[0].load(Ordering::SeqCst) - probes,
        1,
        "queued waiters must not probe a failing origin one after another"
    );
}

/// Two 64x64 u8 tiles, PackBits-compressed (64 bytes each) so the raw cache admits them.
fn build_two_tile_packbits_tiff(val: u8) -> Vec<u8> {
    cogzilla_tiff::fixture::RawTiffBuilder::new(128, 64)
        .tiled(64, 64)
        .compression(32773)
        .tiles_bytes(vec![[0x81, val].repeat(32), [0x81, val + 1].repeat(32)])
        .build()
}

/// Issue #3480: the raw cache fences publications per source. Evicting B must not discard the
/// block of A already on the wire, while evicting A, or clearing, still must.
#[tokio::test]
async fn raw_cache_invalidation_only_fences_in_flight_blocks_of_that_source_3480() {
    use crate::test_http::{MockHttpServer, MockResponse};
    use std::sync::atomic::AtomicUsize;
    use tokio::sync::Semaphore;

    #[derive(Debug, Clone, Copy)]
    enum Retire {
        SourceB,
        SourceA,
        Everything,
    }

    for retire in [Retire::SourceB, Retire::SourceA, Retire::Everything] {
        let block_gets = Arc::new(AtomicUsize::new(0));
        let (entered, release) = (Arc::new(Semaphore::new(0)), Arc::new(Semaphore::new(0)));
        let server = MockHttpServer::spawn_async({
            let (block_gets, entered, release) =
                (block_gets.clone(), entered.clone(), release.clone());
            move |req| {
                let (block_gets, entered, release) =
                    (block_gets.clone(), entered.clone(), release.clone());
                async move {
                    let data = build_two_tile_packbits_tiff(10);
                    // The header read starts at byte 0; only block reads start later.
                    if req
                        .range_span(data.len())
                        .is_some_and(|(start, _)| start > 0)
                    {
                        block_gets.fetch_add(1, Ordering::SeqCst);
                        entered.add_permits(1);
                        release.acquire().await.unwrap().forget();
                    }
                    MockResponse::range_bytes(&req, &data).header("ETag", "\"v1\"")
                }
            }
        })
        .await;
        let (url_a, url_b) = (
            format!("{}/a.tif", server.url()),
            format!("{}/b.tif", server.url()),
        );
        let store = Arc::new(CogStore::builder().cache_mb(4).build());
        let cog_a = store.open_uri(&url_a).await.unwrap();
        store.open_uri(&url_b).await.unwrap();

        let in_flight = tokio::spawn({
            let (store, cog) = (store.clone(), cog_a.clone());
            async move { store.get_blocks(&cog, 0, &[Some(0)]).await }
        });
        tokio::time::timeout(Duration::from_secs(5), entered.acquire())
            .await
            .expect("block read reached the origin")
            .unwrap()
            .forget();
        match retire {
            Retire::SourceB => store.invalidate_uri(&url_b, None),
            Retire::SourceA => store.invalidate_uri(&url_a, None),
            Retire::Everything => store.raw_cache.clear(),
        }
        // Enough permits for the paused read and any re-read below.
        release.add_permits(2);
        assert!(in_flight.await.unwrap().unwrap()[0].is_some());

        // Drop the decoded block so the re-read can only be served by the raw cache.
        store.cache.clear();
        assert!(store.get_blocks(&cog_a, 0, &[Some(0)]).await.unwrap()[0].is_some());
        let expected = if matches!(retire, Retire::SourceB) {
            1
        } else {
            2
        };
        assert_eq!(
            block_gets.load(Ordering::SeqCst),
            expected,
            "block GETs of A after retiring {retire:?}"
        );
    }
}

#[tokio::test]
async fn invalidate_uri_reaches_mounted_scheme_store_3512() {
    use crate::{ByteStore, ByteStoreExt};

    let mem = crate::MemoryByteStore::new();
    let coalesced = mem
        .clone()
        .with_coalescing(crate::CoalesceConfig::default())
        .with_cache(1 << 20);
    let store = CogStore::builder()
        .cache_mb(4)
        .register_scheme_store("mem", mem.clone().with_cache(1 << 20))
        .unwrap()
        .register_scheme_store("coalesced", coalesced)
        .unwrap()
        .build();
    let read = async |uri: &str| store.get_range(uri, 0, 4).await.unwrap().bytes;

    // Scheme lookup is case-insensitive, while the object key stays exact.
    for (uri, other) in [
        ("mem://a", "mem://b"),
        ("MEM://a", "MEM://b"),
        ("coalesced://a", "coalesced://b"),
    ] {
        mem.insert(uri, b"old!".as_slice());
        mem.insert(other, b"old!".as_slice());
        assert_eq!(&read(uri).await[..], b"old!");
        assert_eq!(&read(other).await[..], b"old!");

        mem.insert(uri, b"new!".as_slice());
        store.invalidate_uri(uri, None);
        assert_eq!(&read(uri).await[..], b"new!", "{uri}");

        let requests = mem.requests();
        assert_eq!(&read(other).await[..], b"old!");
        assert_eq!(mem.requests(), requests, "{other} must stay cached");
    }
}

#[tokio::test]
async fn clear_open_uris_reaches_every_mounted_store_3512() {
    use crate::{ByteStore, ByteStoreExt};

    let mem = crate::MemoryByteStore::new();
    let store = CogStore::builder()
        .cache_mb(4)
        .register_scheme_store("mem", mem.clone().with_cache(1 << 20))
        .unwrap()
        .register_scheme_store("other", mem.clone().with_cache(1 << 20))
        .unwrap()
        .fallback_store(mem.clone().with_cache(1 << 20))
        .build();
    let uris = ["mem://a", "mem://b", "other://a", "fallback://a"];
    for uri in uris {
        mem.insert(uri, b"old!".as_slice());
        let bytes = store.get_range(uri, 0, 4).await.unwrap().bytes;
        assert_eq!(&bytes[..], b"old!");
        mem.insert(uri, b"new!".as_slice());
    }

    store.clear_open_uris();

    for uri in uris {
        let bytes = store.get_range(uri, 0, 4).await.unwrap().bytes;
        assert_eq!(&bytes[..], b"new!", "{uri}");
    }
}

#[test]
fn invalidation_terminates_on_mutually_mounted_stores_3512() {
    let (a, b) = (CogStore::new(1 << 20), CogStore::new(1 << 20));
    a.register_scheme_store("b", b.clone()).unwrap();
    b.register_scheme_store("a", a.clone()).unwrap();
    a.register_scheme_store("own", a.clone()).unwrap();
    let (epoch_a, epoch_b) = (
        a.invalidation_epoch.load(Ordering::Acquire),
        b.invalidation_epoch.load(Ordering::Acquire),
    );

    a.clear_open_uris();
    a.invalidate_uri("own://x", None);

    assert!(a.invalidation_epoch.load(Ordering::Acquire) > epoch_a);
    assert!(b.invalidation_epoch.load(Ordering::Acquire) > epoch_b);
}

/// A mounted store's failed `is_unchanged` must reach the `CogStore` through every wrapper: only a
/// confirmed change or absence retires the cached COG.
#[tokio::test]
async fn mounted_store_probe_failure_is_not_a_change_3515() {
    use crate::test_store::{HookByteStore, Op};
    use crate::{ByteStoreExt, DynByteStore};

    let uri = "mem://test/a.tif";
    fn status_error(status: u16) -> IoError {
        IoError::HttpStatus {
            status,
            url: "mem://test/a.tif".into(),
        }
    }
    let failures: [(fn() -> IoError, bool); 6] = [
        (|| IoError::Transport("reset".into()), false),
        (|| IoError::UpstreamTimeout("permit".into()), false),
        (|| status_error(503), false),
        (|| status_error(429), false),
        (|| status_error(404), true),
        (|| IoError::Fs(std::io::ErrorKind::NotFound.into()), true),
    ];
    type Wrap = fn(HookByteStore) -> DynByteStore;
    let wrappers: [(&str, Wrap); 6] = [
        ("bare", |s| DynByteStore::new(s)),
        ("cached", |s| DynByteStore::new(s.with_cache(1 << 20))),
        ("coalesced", |s| {
            DynByteStore::new(s.with_coalescing(crate::CoalesceConfig::default()))
        }),
        ("limited", |s| {
            DynByteStore::new(s.with_limiter(crate::OriginLimiterPool::new(4, 4)))
        }),
        ("allowlist", |s| {
            DynByteStore::new(s.with_allowlist(crate::UrlAllowlist::allow_all()))
        }),
        ("cog store", |s| {
            let inner = CogStore::builder().register_scheme_store("mem", s);
            DynByteStore::new(inner.unwrap().build())
        }),
    ];
    for (wrapper, wrap) in wrappers {
        for (error, gone) in failures {
            let case = format!("{wrapper}: {}", error());
            let failing = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let mem = crate::MemoryByteStore::new();
            mem.insert(uri, build_two_tile_u8_tiff(16, 10));
            let origin = HookByteStore::new(mem).unchanged(true).on(Op::Unchanged, {
                let failing = Arc::clone(&failing);
                move |_| {
                    let failed = failing.load(Ordering::SeqCst);
                    async move { if failed { Err(error()) } else { Ok(()) } }
                }
            });
            let mut store = CogStore::builder()
                .register_scheme_store("mem", wrap(origin.clone()))
                .unwrap()
                .build();
            store.remote_cache_ttl = Duration::ZERO;
            let cog = store.open_uri(uri).await.unwrap();
            assert_eq!(store.open_uri(uri).await.unwrap().id, cog.id, "{case}");
            let (epoch, reads) = (
                store.invalidation_epoch.load(Ordering::Acquire),
                origin.count(Op::Range),
            );

            failing.store(true, Ordering::SeqCst);
            let err = store.open_uri(uri).await.expect_err(&case);
            assert_eq!(err.root().to_string(), error().to_string(), "{case}");
            let retired = store.invalidation_epoch.load(Ordering::Acquire) > epoch;
            assert_eq!(retired, gone, "{case}: wrong invalidation");

            failing.store(false, Ordering::SeqCst);
            let again = store.open_uri(uri).await.unwrap();
            assert_eq!(again.id != cog.id, gone, "{case}: wrong handle");
            if !gone {
                assert_eq!(origin.count(Op::Range), reads, "{case}: refetched");
            }
        }
    }
}

/// `Ok(false)` is a confirmed change: the COG is reopened without an error.
#[tokio::test]
async fn mounted_store_confirmed_change_reopens_3515() {
    let uri = "mem://test/a.tif";
    let mem = crate::MemoryByteStore::new();
    mem.insert(uri, build_two_tile_u8_tiff(16, 10));
    let mut store = CogStore::builder()
        .register_scheme_store("mem", crate::test_store::HookByteStore::new(mem))
        .unwrap()
        .build();
    store.remote_cache_ttl = Duration::ZERO;
    let first = store.open_uri(uri).await.unwrap();
    assert_ne!(store.open_uri(uri).await.unwrap().id, first.id);
}

/// On an untagged floating-point RGBA COG, a `NaN` nodata override changes alpha precedence
/// (`GMF_NODATA` replaces `GMF_ALPHA`), so `nodata_view` must return a distinct view (#3330).
#[tokio::test]
async fn float_rgba_nan_nodata_override_creates_distinct_view_3330() {
    let px: Vec<u8> = [7.0f32, 8.0, 9.0, 0.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let bytes = cogzilla_tiff::fixture::RawTiffBuilder::new(1, 1)
        .bands(4)
        .bps(32)
        .sample_format(3)
        .photometric(2)
        .extra_samples(2)
        .geo_4326(0.0, 1.0, 1.0)
        .pixels_bytes(px)
        .build();
    let mem = crate::MemoryByteStore::new();
    mem.insert("mem://float-rgba.tif", bytes);
    let store = CogStore::builder()
        .register_scheme_store("mem", mem)
        .unwrap()
        .build();
    let cog = store.open_uri("mem://float-rgba.tif").await.unwrap();
    // Without nodata, zero alpha masks RGB to NaN.
    let masked = store.get_blocks(&cog, 0, &[Some(0)]).await.unwrap();
    assert!(
        masked[0].as_ref().unwrap().bands[0]
            .data
            .get_f32(0)
            .is_nan()
    );

    // With NaN override, nodata replaces alpha and recovers [7, 8, 9].
    let view = store.with_nodata(&cog, Some(f64::NAN));
    assert_ne!(view.id, cog.id);
    let unmasked = store.get_blocks(&view, 0, &[Some(0)]).await.unwrap();
    let bands = &unmasked[0].as_ref().unwrap().bands;
    assert_eq!(
        [
            bands[0].data.get_f32(0),
            bands[1].data.get_f32(0),
            bands[2].data.get_f32(0),
        ],
        [7.0, 8.0, 9.0]
    );
}

/// Caching an RPC view on an original COG must not strip `has_nodata_override()` from a matching
/// exact 64-bit override view (or vice versa) even though they share decoded-block `id` (#3330).
#[tokio::test]
async fn rpc_view_cache_preserves_exact_nodata_override_provenance_both_orders_3330() {
    let v_mask: u64 = 9_007_199_254_740_993;
    let px: Vec<u8> = [9_007_199_254_740_992u64, v_mask]
        .into_iter()
        .flat_map(u64::to_le_bytes)
        .collect();
    let bytes = cogzilla_tiff::fixture::RawTiffBuilder::new(2, 1)
        .bands(1)
        .bps(64)
        .sample_format(1)
        .photometric(1)
        .nodata(v_mask.to_string())
        .geo_4326(0.0, 1.0, 1.0)
        .pixels_bytes(px)
        .build();
    let rpc = cogzilla_tiff::RpcCoeffs {
        err_bias: 0.0,
        err_rand: 0.0,
        line_off: 1.0,
        samp_off: 1.0,
        lat_off: 0.5,
        long_off: 0.5,
        height_off: 0.0,
        line_scale: 1.0,
        samp_scale: 1.0,
        lat_scale: 1.0,
        long_scale: 1.0,
        height_scale: 1.0,
        line_num_coeff: {
            let mut a = [0.0; 20];
            a[0] = 1.0;
            a
        },
        line_den_coeff: {
            let mut a = [0.0; 20];
            a[0] = 1.0;
            a
        },
        samp_num_coeff: {
            let mut a = [0.0; 20];
            a[0] = 1.0;
            a
        },
        samp_den_coeff: {
            let mut a = [0.0; 20];
            a[0] = 1.0;
            a
        },
        pixel_is_area: true,
    };

    for override_first in [false, true] {
        let mem = crate::MemoryByteStore::new();
        mem.insert("mem://u64-rpc.tif", bytes.clone());
        let store = CogStore::builder()
            .register_scheme_store("mem", mem)
            .unwrap()
            .build();
        let orig = store.open_uri("mem://u64-rpc.tif").await.unwrap();
        let exact = store.with_nodata_exact(&orig, Some(v_mask as f64), None, Some(v_mask));
        assert_eq!(orig.id, exact.id);
        assert!(!orig.has_nodata_override());
        assert!(exact.has_nodata_override());

        let (rpc_orig, rpc_exact) = if override_first {
            let re = store.with_rpc(&exact, rpc.clone());
            let ro = store.with_rpc(&orig, rpc.clone());
            (ro, re)
        } else {
            let ro = store.with_rpc(&orig, rpc.clone());
            let re = store.with_rpc(&exact, rpc.clone());
            (ro, re)
        };
        assert!(
            !rpc_orig.has_nodata_override(),
            "override_first={override_first}: original RPC view must stay unoverridden"
        );
        assert!(
            rpc_exact.has_nodata_override(),
            "override_first={override_first}: exact-override RPC view must retain provenance"
        );
    }
}
