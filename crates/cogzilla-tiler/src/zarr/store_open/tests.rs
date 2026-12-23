use super::*;

#[cfg(not(feature = "parquet"))]
#[tokio::test]
async fn parquet_refs_require_parquet_feature() {
    let store = cogzilla_io::MemoryByteStore::new();
    let base = "mem://refs.zarr";
    store.insert(
        format!("{base}/.zmetadata"),
        &br#"{"zarr_consolidated_format":1,"record_size":1000,"metadata":{".zgroup":{"zarr_format":2}}}"#[..],
    );
    let result = open_store_and_hierarchy_url(&store, &Arc::new(ZarrCaches::new()), base).await;
    assert!(matches!(
        result,
        Err(ZarrError::UnsupportedOperation { .. })
    ));
}

struct TempFileGuard(std::path::PathBuf);

impl TempFileGuard {
    fn new(name: &str, contents: &[u8]) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "cogzilla_store_open_{name}_{}_{id}.bin",
            std::process::id()
        ));
        std::fs::write(&path, contents).expect("write temp file");
        Self(path)
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

struct CountingReader<R> {
    inner: R,
    bytes_read: usize,
}

impl<R: std::io::Read> std::io::Read for CountingReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.bytes_read += n;
        Ok(n)
    }
}

#[test]
fn read_local_file_capped_enforces_exact_cap_plus_one() {
    let cap = 64;
    let exact_payload = vec![b'a'; cap];
    let exact_file = TempFileGuard::new("exact", &exact_payload);
    let got = read_local_file_capped(&exact_file.0, "exact", cap).expect("exact cap allowed");
    assert_eq!(got, exact_payload);

    let over_payload = vec![b'b'; cap + 1];
    let over_file = TempFileGuard::new("over", &over_payload);
    let err =
        read_local_file_capped(&over_file.0, "over", cap).expect_err("cap + 1 must be rejected");
    assert!(
        matches!(
            err,
            ZarrError::CapExceeded {
                kind: "kerchunk_manifest_bytes",
                computed,
                cap: c,
            } if computed == cap + 1 && c == cap
        ),
        "unexpected error: {err:?}"
    );
}

#[test]
fn read_capped_stops_infinite_stream_at_cap_plus_one() {
    let cap = 64;
    let mut reader = CountingReader {
        inner: std::io::repeat(0u8),
        bytes_read: 0,
    };
    let err = read_capped(&mut reader, "infinite", cap, 0)
        .expect_err("infinite stream must hit cap without OOM");
    assert_eq!(reader.bytes_read, cap + 1);
    assert!(
        matches!(
            err,
            ZarrError::CapExceeded {
                kind: "kerchunk_manifest_bytes",
                computed,
                cap: c,
            } if computed == cap + 1 && c == cap
        ),
        "unexpected error: {err:?}"
    );
}

#[test]
fn read_capped_allows_under_and_exact_cap_with_zero_hint() {
    let cap = 32;
    let exact = vec![42u8; cap];
    let got = read_capped(std::io::Cursor::new(&exact), "cursor_exact", cap, 0)
        .expect("exact cap should succeed");
    assert_eq!(got, exact);

    let over = vec![42u8; cap + 1];
    let err = read_capped(std::io::Cursor::new(&over), "cursor_over", cap, 0)
        .expect_err("cap + 1 should fail even when hint is 0");
    assert!(
        matches!(
            err,
            ZarrError::CapExceeded {
                kind: "kerchunk_manifest_bytes",
                computed,
                cap: c,
            } if computed == cap + 1 && c == cap
        ),
        "unexpected error: {err:?}"
    );
}

#[cfg(target_os = "linux")]
#[test]
fn read_local_file_capped_rejects_procfs_pseudo_files_without_oom() {
    // Use cap = 63 so `cap + 1 = 64` is 8-byte aligned (required by `/proc/self/pagemap`
    // reads on Linux; an unaligned read returns EINVAL before reaching the cap).
    let cap = 63;
    let mut tested = 0usize;
    for proc_path in ["/proc/self/maps", "/proc/self/pagemap"] {
        let path = std::path::Path::new(proc_path);
        if std::fs::File::open(path).is_err() {
            continue;
        }
        tested += 1;
        let meta = std::fs::metadata(path).expect("stat procfs file");
        assert_eq!(meta.len(), 0, "{proc_path} should report 0-byte st_size");
        let err = read_local_file_capped(path, proc_path, cap)
            .expect_err("procfs pseudo-file must be rejected by bounded read");
        assert!(
            matches!(
                err,
                ZarrError::CapExceeded {
                    kind: "kerchunk_manifest_bytes",
                    computed,
                    cap: c,
                } if computed == cap + 1 && c == cap
            ),
            "unexpected error for {proc_path}: {err:?}"
        );
    }
    assert!(
        tested > 0,
        "expected at least one /proc/self file to be readable"
    );
}

pub(in crate::zarr) struct TempDirGuard(pub(in crate::zarr) std::path::PathBuf);

impl TempDirGuard {
    pub(in crate::zarr) fn new(name: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "cogzilla_store_open_dir_{name}_{}_{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self(path)
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[tokio::test]
async fn local_store_validator_tracks_unconsolidated_v2_and_v3_per_array_meta() {
    // 1. Unconsolidated v2: editing v/.zarray or v/.zattrs invalidates without touching .zgroup,
    //    while editing a chunk file inside v/ does not change the metadata validator.
    let v2 = TempDirGuard::new("v2_uncons");
    std::fs::write(v2.0.join(".zgroup"), br#"{"zarr_format":2}"#).unwrap();
    std::fs::create_dir_all(v2.0.join("v")).unwrap();
    std::fs::write(
        v2.0.join("v/.zarray"),
        br#"{"zarr_format":2,"shape":[2,4],"chunks":[1,4],"dtype":"<f4","fill_value":"NaN","order":"C","filters":null,"compressor":null}"#,
    )
    .unwrap();
    std::fs::write(
        v2.0.join("v/.zattrs"),
        br#"{"_ARRAY_DIMENSIONS":["t","x"]}"#,
    )
    .unwrap();
    std::fs::write(v2.0.join("v/0.0"), vec![0u8; 16]).unwrap();

    let fs_v2 = cogzilla_zarr::FsStore::new(&v2.0);
    let h_v2 = ZarrHierarchy::open(&fs_v2).await.unwrap();
    assert_eq!(h_v2.open_mode, cogzilla_zarr::OpenMode::V2Walked);
    let val1 = local_store_validator(&v2.0, &h_v2);
    assert!(
        val1.starts_with("fs:v2walk:"),
        "unexpected validator: {val1}"
    );

    // Chunk-only write inside array dir must not change metadata validator.
    std::fs::write(v2.0.join("v/0.0"), vec![1u8; 16]).unwrap();
    assert_eq!(local_store_validator(&v2.0, &h_v2), val1);

    // Per-array .zarray resize must change metadata validator without touching .zgroup.
    std::fs::write(
        v2.0.join("v/.zarray"),
        br#"{"zarr_format":2,"shape":[3,4],"chunks":[1,4],"dtype":"<f4","fill_value":"NaN","order":"C","filters":null,"compressor":null,"extra":1}"#,
    )
    .unwrap();
    let val2 = local_store_validator(&v2.0, &h_v2);
    assert_ne!(
        val2, val1,
        "v/.zarray edit must invalidate v2walk validator"
    );

    // Per-array .zattrs edit must also change metadata validator.
    std::fs::write(
        v2.0.join("v/.zattrs"),
        br#"{"_ARRAY_DIMENSIONS":["t","x"],"units":"K"}"#,
    )
    .unwrap();
    let val3 = local_store_validator(&v2.0, &h_v2);
    assert_ne!(
        val3, val2,
        "v/.zattrs edit must invalidate v2walk validator"
    );

    // 2. Unconsolidated v3: editing v/zarr.json invalidates without touching root zarr.json,
    //    while editing a chunk file inside v/c/ does not descend into chunks.
    let v3 = TempDirGuard::new("v3_uncons");
    std::fs::write(
        v3.0.join("zarr.json"),
        br#"{"zarr_format":3,"node_type":"group","attributes":{}}"#,
    )
    .unwrap();
    std::fs::create_dir_all(v3.0.join("v/c/0")).unwrap();
    std::fs::write(
        v3.0.join("v/zarr.json"),
        br#"{"zarr_format":3,"node_type":"array","shape":[2,4],"data_type":"float32","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[1,4]}},"chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},"fill_value":"NaN","codecs":[{"name":"bytes","configuration":{"endian":"little"}}],"dimension_names":["t","x"],"attributes":{}}"#,
    )
    .unwrap();
    std::fs::write(v3.0.join("v/c/0/0"), vec![0u8; 16]).unwrap();

    let fs_v3 = cogzilla_zarr::FsStore::new(&v3.0);
    let h_v3 = ZarrHierarchy::open(&fs_v3).await.unwrap();
    assert_eq!(h_v3.open_mode, cogzilla_zarr::OpenMode::V3Walked);
    let v3_val1 = local_store_validator(&v3.0, &h_v3);
    assert!(
        v3_val1.starts_with("fs:v3walk:"),
        "unexpected validator: {v3_val1}"
    );

    std::fs::write(v3.0.join("v/c/0/0"), vec![9u8; 16]).unwrap();
    assert_eq!(local_store_validator(&v3.0, &h_v3), v3_val1);

    std::fs::write(
        v3.0.join("v/zarr.json"),
        br#"{"zarr_format":3,"node_type":"array","shape":[3,4],"data_type":"float32","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[1,4]}},"chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},"fill_value":"NaN","codecs":[{"name":"bytes","configuration":{"endian":"little"}}],"dimension_names":["t","x"],"attributes":{"units":"K"}}"#,
    )
    .unwrap();
    let v3_val2 = local_store_validator(&v3.0, &h_v3);
    assert_ne!(
        v3_val2, v3_val1,
        "v/zarr.json edit must invalidate v3walk validator"
    );
}

#[tokio::test]
async fn http_shard_replacement_with_fixed_root_metadata_detects_etag_mismatch_and_returns_consistent_chunk_1703()
 {
    use std::sync::Mutex;
    use std::sync::atomic::AtomicUsize;

    use cogzilla_io::CogStore;
    use cogzilla_zarr::{ShardIndexCache, ShardingConfig};

    let build_shard = |c0: &[u8], c1: &[u8], swapped: bool| -> Vec<u8> {
        let mut buf = Vec::with_capacity(48);
        if !swapped {
            buf.extend_from_slice(c0);
            buf.extend_from_slice(c1);
            buf.extend_from_slice(&0u64.to_le_bytes());
            buf.extend_from_slice(&8u64.to_le_bytes());
            buf.extend_from_slice(&8u64.to_le_bytes());
            buf.extend_from_slice(&8u64.to_le_bytes());
        } else {
            buf.extend_from_slice(c1);
            buf.extend_from_slice(c0);
            buf.extend_from_slice(&8u64.to_le_bytes());
            buf.extend_from_slice(&8u64.to_le_bytes());
            buf.extend_from_slice(&0u64.to_le_bytes());
            buf.extend_from_slice(&8u64.to_le_bytes());
        }
        buf
    };

    let zarr_json = br#"{
            "zarr_format": 3,
            "node_type": "array",
            "shape": [1, 4],
            "data_type": "float32",
            "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [1, 4] } },
            "chunk_key_encoding": { "name": "default", "configuration": { "separator": "/" } },
            "fill_value": "NaN",
            "codecs": [{
                "name": "sharding_indexed",
                "configuration": {
                    "chunk_shape": [1, 2],
                    "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
                    "index_codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
                    "index_location": "end"
                }
            }],
            "dimension_names": ["y", "x"]
        }"#
    .to_vec();

    let v1_c0: Vec<u8> = [1.0f32, 2.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let v1_c1: Vec<u8> = [3.0f32, 4.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let v2_c0: Vec<u8> = [100.0f32, 200.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let v2_c1: Vec<u8> = [300.0f32, 400.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();

    let shard_v1 = build_shard(&v1_c0, &v1_c1, false);
    let shard_v2 = build_shard(&v2_c0, &v2_c1, true);
    assert_eq!(shard_v1.len(), shard_v2.len());

    let shard_state = Arc::new(Mutex::new(("\"shard-v1\"".to_string(), shard_v1)));
    let shard_v2_arc = Arc::new(shard_v2);
    let swapped_once = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let precondition_failed_count = Arc::new(AtomicUsize::new(0));

    let zj = zarr_json.clone();
    let ss = Arc::clone(&shard_state);
    let sv2 = Arc::clone(&shard_v2_arc);
    let sw = Arc::clone(&swapped_once);
    let pf = Arc::clone(&precondition_failed_count);
    let srv = cogzilla_io::test_http::MockHttpServer::spawn(move |req| {
        use cogzilla_io::test_http::MockResponse;
        if req.path == "/store/zarr.json" {
            return MockResponse::ok(zj.clone()).header("ETag", "\"root-fixed\"");
        }
        if req.path == "/store/c/0/0" {
            // Gate shard replacement between index suffix read (`bytes=-N`) and
            // inner-chunk payload range read (`bytes=start-end`).
            let is_suffix = req
                .header("range")
                .is_some_and(|r| r.starts_with("bytes=-"));
            if !is_suffix && !sw.swap(true, Ordering::SeqCst) {
                *ss.lock().unwrap() = ("\"shard-v2\"".to_string(), (*sv2).clone());
            }
            let (etag, data) = ss.lock().unwrap().clone();
            if req.header("if-match").is_some_and(|cond| cond != etag) {
                pf.fetch_add(1, Ordering::SeqCst);
                return MockResponse::status(412, "").header("ETag", &etag);
            }
            if let Some((s, e_incl)) = req.range_span(data.len()) {
                return MockResponse::partial(&data[s..=e_incl], s, e_incl, data.len())
                    .header("ETag", &etag);
            }
            return MockResponse::ok(data).header("ETag", &etag);
        }
        MockResponse::status(404, "")
    })
    .await;
    let addr = srv.addr();

    let mut cog_store = CogStore::new(1024 * 1024);
    cog_store.remote_cache_ttl = Duration::ZERO;
    let caches = Arc::new(ZarrCaches::default());
    let url = format!("http://{addr}/store");

    let (adapter, hierarchy, val1) = open_store_and_hierarchy_url(&cog_store, &caches, &url)
        .await
        .expect("open sharded remote Zarr store");
    let meta = hierarchy.array("").expect("root array");
    let cfg = ShardingConfig::from_meta(meta)
        .unwrap()
        .expect("sharding config");
    let index_cache = ShardIndexCache::new();
    // Warm the shard index at v1 so the subsequent inner-chunk payload read issues an
    // `If-Match: "shard-v1"` range request rather than satisfying the tiny shard in 1 RTT
    // from `get_shard_index_tail`'s speculative tail buffer.
    let _ = index_cache
        .get_or_fetch(&adapter, "c/0/0", &cfg)
        .await
        .expect("warm v1 shard index");

    // Reading inner chunk [0, 0] uses the cached v1 index (ETag "shard-v1"), then payload read
    // triggers shard swap to v2 -> server returns 412 -> adapter evicts stale shard index ->
    // sharding retries once -> returns consistent v2_c0!
    let got = cogzilla_zarr::sharding::read_sharded_inner_chunk(
        &adapter,
        "",
        meta,
        &cfg,
        &index_cache,
        &[0, 0],
    )
    .await
    .expect("sharded read should detect 412 and recover with consistent v2 chunk")
    .expect("chunk present");
    assert_eq!(precondition_failed_count.load(Ordering::SeqCst), 1);
    assert_eq!(got, v2_c0);

    // Also verify mutable Zarr store revalidation (ttl == 0) reuses hierarchy while advancing
    // chunk scope even though root `zarr.json` ETag stayed `"root-fixed"`.
    let (_adapter2, _h2, val2) = open_store_and_hierarchy_url(&cog_store, &caches, &url)
        .await
        .expect("reopen mutable Zarr store");
    assert_ne!(
        val1, val2,
        "mutable Zarr store must not treat fixed root metadata ETag as freezing chunks"
    );
    assert_eq!(
        caches.metrics.stores_opened.load(Ordering::Relaxed),
        1,
        "unchanged root metadata ETag should still reuse cached hierarchy"
    );

    srv.abort();
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
/// Consolidated v2 store of a 2x2 `temp` over 1-D `lat` / `lon`.
fn temp_lat_lon_zmetadata() -> Vec<u8> {
    let zmeta = serde_json::json!({
        "zarr_consolidated_format": 1,
        "metadata": {
            ".zgroup": { "zarr_format": 2 },
            "lat/.zarray": {
                "zarr_format": 2, "shape": [2], "chunks": [2],
                "dtype": "<f8", "compressor": null, "fill_value": "NaN", "order": "C", "filters": null
            },
            "lat/.zattrs": { "_ARRAY_DIMENSIONS": ["lat"], "standard_name": "latitude" },
            "lon/.zarray": {
                "zarr_format": 2, "shape": [2], "chunks": [2],
                "dtype": "<f8", "compressor": null, "fill_value": "NaN", "order": "C", "filters": null
            },
            "lon/.zattrs": { "_ARRAY_DIMENSIONS": ["lon"], "standard_name": "longitude" },
            "temp/.zarray": {
                "zarr_format": 2, "shape": [2, 2], "chunks": [2, 2],
                "dtype": "<f4", "compressor": null, "fill_value": "NaN", "order": "C", "filters": null
            },
            "temp/.zattrs": { "_ARRAY_DIMENSIONS": ["lat", "lon"] }
        }
    });
    serde_json::to_vec(&zmeta).unwrap()
}

async fn resolve_temp_geo<S: cogzilla_zarr::ZarrStore>(
    caches: &ZarrCaches,
    url: &str,
    adapter: &S,
    h: &ZarrHierarchy,
    revision: &ZarrSourceRevision,
) -> Arc<cogzilla_zarr::ZarrGeo> {
    let group = h.group(None).unwrap();
    let meta = h.array("temp").unwrap();
    caches
        .resolve_geo_cached(&crate::zarr::cache::ZarrGeoResolveParams {
            url: Some(url),
            revision,
            store: adapter,
            group: &group,
            group_path: None,
            variable: "temp",
            meta,
        })
        .await
        .expect("resolve_geo_cached")
}

#[tokio::test]
async fn mutable_zarr_rotates_data_gen_and_geo_cache_on_cold_open_and_ttl_renewal_1703() {
    use std::sync::Mutex;

    let zmeta_bytes = temp_lat_lon_zmetadata();
    let lon_bytes: Vec<u8> = [0.0f64, 1.0].iter().flat_map(|v| v.to_le_bytes()).collect();
    let lat_v1: Vec<u8> = [10.0f64, 20.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let lat_v2: Vec<u8> = [50.0f64, 60.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let lat_state = Arc::new(Mutex::new(lat_v1));

    let lat_srv = Arc::clone(&lat_state);
    let zmeta_srv = zmeta_bytes.clone();
    let lon_srv = lon_bytes.clone();
    let srv = cogzilla_io::test_http::MockHttpServer::spawn(move |req| {
        use cogzilla_io::test_http::MockResponse;
        match req.path.as_str() {
            "/store/.zmetadata" => {
                MockResponse::ok(zmeta_srv.clone()).header("ETag", "\"fixed-zmeta\"")
            }
            "/store/lat/0" => {
                MockResponse::ok(lat_srv.lock().unwrap().clone()).header("ETag", "\"lat-tag\"")
            }
            "/store/lon/0" => MockResponse::ok(lon_srv.clone()).header("ETag", "\"lon-tag\""),
            _ => MockResponse::status(404, ""),
        }
    })
    .await;
    let addr = srv.addr();

    let mut cog_store = cogzilla_io::CogStore::new(1024 * 1024);
    cog_store.remote_cache_ttl = Duration::ZERO;
    let caches = Arc::new(ZarrCaches::default());
    let url = format!("http://{addr}/store");

    // 1. Cold open gets a fresh mutable data generation and resolves lat=[10, 20].
    let (adapter1, h1, rev1) = open_store_and_hierarchy_url(&cog_store, &caches, &url)
        .await
        .expect("cold open");
    assert!(
        rev1.data_generation().is_some(),
        "cold open must allocate mutable data generation: {rev1:?}"
    );
    let geo1 = resolve_temp_geo(&caches, &url, &adapter1, &h1, &rev1).await;
    assert!(
        (geo1.bounds[1] - 5.0).abs() < 1e-6 && (geo1.bounds[3] - 25.0).abs() < 1e-6,
        "expected v1 lat bounds [5, 25], got {:?}",
        geo1.bounds
    );

    // 2. Rewrite lat chunk in place while keeping `.zmetadata` ETag fixed.
    *lat_state.lock().unwrap() = lat_v2;

    // 3. TTL renewal advances data generation AND rotates geo_cache so new lat=[50, 60] is read!
    let (adapter2, h2, rev2) = open_store_and_hierarchy_url(&cog_store, &caches, &url)
        .await
        .expect("ttl renewal open");
    assert_ne!(rev1, rev2);
    assert_eq!(rev1.root(), rev2.root());
    assert_ne!(rev1.data_generation(), rev2.data_generation());
    assert!(
        Arc::ptr_eq(&h1, &h2),
        "parsed hierarchy should be reused across TTL renewal"
    );
    let geo2 = resolve_temp_geo(&caches, &url, &adapter2, &h2, &rev2).await;
    assert!(
        (geo2.bounds[1] - 45.0).abs() < 1e-6 && (geo2.bounds[3] - 65.0).abs() < 1e-6,
        "coordinate cache must rotate on mutable Zarr TTL renewal; expected [45, 65], got {:?}",
        geo2.bounds
    );

    srv.abort();
}

#[tokio::test]
async fn local_coordinate_chunk_rewrite_updates_geo_without_metadata_change_3472() {
    let f64s = |v: [f64; 2]| v.map(f64::to_le_bytes).concat();
    let dir = TempDirGuard::new("coord_rewrite");
    for sub in ["lat", "lon"] {
        std::fs::create_dir_all(dir.0.join(sub)).unwrap();
    }
    std::fs::write(dir.0.join(".zmetadata"), temp_lat_lon_zmetadata()).unwrap();
    std::fs::write(dir.0.join("lon/0"), f64s([0.0, 1.0])).unwrap();

    let store = cogzilla_io::CogStore::new(1024 * 1024);
    let caches = Arc::new(ZarrCaches::default());
    let url = dir.0.to_str().unwrap();
    let mut revisions = Vec::new();
    for (lat, south, north) in [([10.0, 20.0], 5.0, 25.0), ([50.0, 60.0], 45.0, 65.0)] {
        std::fs::write(dir.0.join("lat/0"), f64s(lat)).unwrap();
        let (adapter, h, rev) = open_store_and_hierarchy_url(&store, &caches, url)
            .await
            .unwrap();
        let geo = resolve_temp_geo(&caches, url, &adapter, &h, &rev).await;
        assert_eq!((geo.bounds[1], geo.bounds[3]), (south, north));
        revisions.push(rev);
    }
    assert_eq!(revisions[0], revisions[1], "metadata must not have changed");
}

#[tokio::test]
async fn local_kerchunk_rewrite_rereads_external_targets_at_the_same_offsets_3472() {
    use cogzilla_io::test_http::{MockHttpServer, MockResponse};
    use cogzilla_zarr::reader::read_chunk_window;
    use std::sync::Mutex;

    let object = |v: f32| [v; 4].map(f32::to_le_bytes).concat();
    let target = Arc::new(Mutex::new(object(1.0)));
    let served = Arc::clone(&target);
    let srv = MockHttpServer::spawn(move |req| {
        MockResponse::range_bytes(&req, &served.lock().unwrap().clone())
    })
    .await;
    let uri = format!("{}/target.bin", srv.url());
    let manifest = serde_json::json!({
        "version": 1,
        "refs": {
            ".zgroup": r#"{"zarr_format":2}"#,
            "v/.zarray": r#"{"zarr_format":2,"shape":[2,2],"chunks":[1,2],"dtype":"<f4","compressor":null,"fill_value":0,"order":"C","filters":null}"#,
            "v/0.0": [uri, 0, 8],
            "v/1.0": [uri, 8, 8],
        }
    })
    .to_string();
    let file = TempFileGuard::new("kerchunk_rewrite", manifest.as_bytes());

    let store = cogzilla_io::CogStore::new(1024 * 1024);
    let caches = Arc::new(ZarrCaches::default());
    let read = || async {
        let url = file.0.to_str().unwrap();
        let (adapter, h, _) = open_store_and_hierarchy_url(&store, &caches, url)
            .await
            .unwrap();
        let window = read_chunk_window(&adapter, "v", h.array("v").unwrap(), 0, 0, 2, 2)
            .await
            .unwrap();
        [0, 1].map(|i| window.blocks[i].as_ref().unwrap().data.get_f32(0))
    };

    assert_eq!(read().await, [1.0; 2]);
    let hits = srv.hits();
    assert_eq!(read().await, [1.0; 2]);
    assert_eq!(srv.hits(), hits, "unchanged manifest must hit the cache");

    *target.lock().unwrap() = object(2.0);
    std::fs::write(&file.0, format!("{manifest}\n")).unwrap();
    assert_eq!(read().await, [2.0; 2]);
}
