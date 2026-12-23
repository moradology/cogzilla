use super::*;
use cogzilla_io::test_store::HookByteStore;
use cogzilla_pmtiles::PMTILES_HEADER_LEN;

macro_rules! delegate_byte_store_tail {
    ($field:tt) => {
        fn get_size(
            &self,
            uri: &str,
        ) -> impl Future<Output = Result<Option<u64>, IoError>> + cogzilla_io::MaybeSend {
            self.$field.get_size(uri)
        }
        fn get_bytes_capped(
            &self,
            uri: &str,
            max_bytes: usize,
        ) -> impl Future<Output = Result<Bytes, IoError>> + cogzilla_io::MaybeSend {
            self.$field.get_bytes_capped(uri, max_bytes)
        }
        fn store_id(&self) -> u64 {
            self.$field.store_id()
        }
    };
}

/// Store that swaps `uri` from `bytes_a` to `bytes_b` right before the first
/// validated fetch, deterministically triggering `IoError::SourceChanged`.
#[derive(Clone)]
struct SwapOnValidatedFetchStore {
    inner: cogzilla_io::MemoryByteStore,
    uri: String,
    bytes_b: Bytes,
    swapped: Arc<std::sync::atomic::AtomicBool>,
    initial_max_len: Option<u64>,
}

impl SwapOnValidatedFetchStore {
    fn new(uri: &str, bytes_a: Vec<u8>, bytes_b: Vec<u8>) -> Self {
        let inner = cogzilla_io::MemoryByteStore::new();
        inner.insert(uri, bytes_a);
        Self {
            inner,
            uri: uri.to_string(),
            bytes_b: Bytes::from(bytes_b),
            swapped: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            initial_max_len: None,
        }
    }

    fn with_initial_max_len(mut self, max_len: u64) -> Self {
        self.initial_max_len = Some(max_len);
        self
    }
}

impl ByteStore for SwapOnValidatedFetchStore {
    fn get_range(
        &self,
        uri: &str,
        offset: u64,
        len: u64,
    ) -> impl Future<Output = Result<RangeResponse, IoError>> + cogzilla_io::MaybeSend {
        self.inner.get_range(uri, offset, len)
    }
    fn get_range_validated(
        &self,
        uri: &str,
        offset: u64,
        len: u64,
        validator: Option<&RemoteValidator>,
    ) -> impl Future<Output = Result<RangeResponse, IoError>> + cogzilla_io::MaybeSend {
        if validator.is_some() && !self.swapped.swap(true, Ordering::SeqCst) {
            self.inner.insert(self.uri.clone(), self.bytes_b.clone());
        }
        let req_len = if validator.is_none()
            && offset == 0
            && !self.swapped.load(Ordering::SeqCst)
            && let Some(cap) = self.initial_max_len
        {
            len.min(cap)
        } else {
            len
        };
        self.inner
            .get_range_validated(uri, offset, req_len, validator)
    }
    fn get_suffix(
        &self,
        uri: &str,
        suffix_len: u64,
    ) -> impl Future<Output = Result<Option<RangeResponse>, IoError>> + cogzilla_io::MaybeSend {
        self.inner.get_suffix(uri, suffix_len)
    }
    delegate_byte_store_tail!(inner);
}
impl CogBlockStore for SwapOnValidatedFetchStore {}
impl CogBlockStore for HookByteStore {}

#[tokio::test]
async fn pmtiles_open_isolates_distinct_cog_stores() {
    let mut builder = cogzilla_pmtiles::PmTilesBuilder::new(TileType::Png)
        .with_internal_compression(Compression::None)
        .with_tile_compression(Compression::None);
    builder
        .add_tile(0, 0, 0, vec![0x89, 0x50, 0x4e, 0x47])
        .unwrap();
    let bytes = builder.build().unwrap();

    let tmp = std::env::temp_dir().join(format!(
        "cogzilla_pmtiles_iso_{}_{}.pmtiles",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::write(&tmp, &bytes).expect("write temp pmtiles");
    let path_str = tmp.to_string_lossy().into_owned();

    let store_a = cogzilla_io::CogStore::new(1024 * 1024);
    let store_b = cogzilla_io::CogStore::new(1024 * 1024);
    let pmtiles_shared = PmTilesState::new();
    assert_ne!(store_a.store_id(), store_b.store_id());

    let arch_a1 = open_pmtiles(&store_a, &pmtiles_shared, &path_str)
        .await
        .expect("open archive with store_a");
    let arch_a2 = open_pmtiles(&store_a, &pmtiles_shared, &path_str)
        .await
        .expect("re-open archive with store_a");
    let arch_b = open_pmtiles(&store_b, &pmtiles_shared, &path_str)
        .await
        .expect("open archive with store_b");

    assert_eq!(arch_a1.store_id, store_a.store_id());
    assert_eq!(arch_b.store_id, store_b.store_id());
    assert!(
        Arc::ptr_eq(&arch_a1, &arch_a2),
        "same CogStore should reuse its cached OpenedPmTiles"
    );
    assert!(
        !Arc::ptr_eq(&arch_a1, &arch_b),
        "distinct CogStore instances must not share cached OpenedPmTiles"
    );
    assert_eq!(
        pmtiles_shared
            .metrics
            .archives_opened
            .load(Ordering::Relaxed),
        2
    );

    // Two distinct PmTilesState instances (as owned by two TilerContexts) have completely
    // independent caches and metrics even when using the same CogStore.
    let pmtiles_other = PmTilesState::new();
    assert_eq!(pmtiles_other.archive_cache.len(), 0);
    assert_eq!(
        pmtiles_other
            .metrics
            .archives_opened
            .load(Ordering::Relaxed),
        0
    );
    let arch_other = open_pmtiles(&store_a, &pmtiles_other, &path_str)
        .await
        .expect("open archive with independent PmTilesState");
    assert!(!Arc::ptr_eq(&arch_a1, &arch_other));
    assert_eq!(pmtiles_other.archive_cache.len(), 1);
    assert_eq!(
        pmtiles_other
            .metrics
            .archives_opened
            .load(Ordering::Relaxed),
        1
    );
    assert_eq!(
        pmtiles_shared
            .metrics
            .archives_opened
            .load(Ordering::Relaxed),
        2
    );

    let _ = std::fs::remove_file(&tmp);
}

#[tokio::test]
async fn pmtiles_open_and_tile_read_over_memory_byte_store() {
    use cogzilla_io::MemoryByteStore;
    use cogzilla_pmtiles::PmTilesBuilder;

    let payload_z0 = b"fake-png-tile-z0-x0-y0".to_vec();
    let payload_z1 = b"fake-png-tile-z1-x1-y0".to_vec();
    let mut writer = PmTilesBuilder::new(TileType::Png)
        .with_internal_compression(Compression::None)
        .with_tile_compression(Compression::None)
        .with_metadata(serde_json::json!({
            "name": "memory-test-archive",
            "attribution": "cogzilla"
        }));
    writer
        .add_tile(0, 0, 0, payload_z0.clone())
        .expect("add z0 tile");
    writer
        .add_tile(1, 1, 0, payload_z1.clone())
        .expect("add z1 tile");
    let archive_bytes = writer.build().expect("build pmtiles");

    let store_a = MemoryByteStore::new();
    let store_b = MemoryByteStore::new();
    assert_ne!(store_a.store_id(), store_b.store_id());
    store_a.insert("mem://tiles/sample.pmtiles", archive_bytes.clone());
    store_b.insert("mem://tiles/sample.pmtiles", archive_bytes);

    let pmtiles = PmTilesState::new();
    let arch_a1 = open_pmtiles(&store_a, &pmtiles, "mem://tiles/sample.pmtiles")
        .await
        .expect("open pmtiles from MemoryByteStore");
    let arch_a2 = open_pmtiles(&store_a, &pmtiles, "mem://tiles/sample.pmtiles")
        .await
        .expect("reopen cached pmtiles from same MemoryByteStore");
    let arch_b = open_pmtiles(&store_b, &pmtiles, "mem://tiles/sample.pmtiles")
        .await
        .expect("open pmtiles from distinct MemoryByteStore");

    assert!(
        Arc::ptr_eq(&arch_a1, &arch_a2),
        "same MemoryByteStore should reuse cached OpenedPmTiles"
    );
    assert!(
        !Arc::ptr_eq(&arch_a1, &arch_b),
        "distinct MemoryByteStore instances must not share cached OpenedPmTiles"
    );
    assert_eq!(arch_a1.header.tile_type, TileType::Png);
    assert_eq!(arch_a1.header.min_zoom, 0);
    assert_eq!(arch_a1.header.max_zoom, 1);

    let meta = arch_a1.metadata(&pmtiles).await.expect("read metadata");
    assert_eq!(meta.name.as_deref(), Some("memory-test-archive"));

    // Read tiles via lookup + passthrough fetch with zero sockets or files.
    let got_z0 = fetch_passthrough_tile(&pmtiles, &arch_a1, 0, 0, 0)
        .await
        .expect("fetch z0 tile");
    assert_eq!(got_z0.as_ref(), payload_z0.as_slice());

    let got_z1 = fetch_passthrough_tile(&pmtiles, &arch_a1, 1, 1, 0)
        .await
        .expect("fetch z1 tile");
    assert_eq!(got_z1.as_ref(), payload_z1.as_slice());

    // Missing tile returns NoContent.
    let missing = fetch_passthrough_tile(&pmtiles, &arch_a1, 1, 0, 1).await;
    assert!(matches!(missing, Err(TilerError::Empty)));

    assert!(store_a.requests() > 0);
    assert!(store_a.bytes_read() > 0);
}

#[tokio::test]
async fn local_pmtiles_fd_identity_survives_atomic_rename_race() {
    use cogzilla_pmtiles::PmTilesBuilder;
    use std::sync::atomic::AtomicBool;

    let build_archive = |payload: &[u8]| -> Vec<u8> {
        let mut b = PmTilesBuilder::new(TileType::Png)
            .with_internal_compression(Compression::None)
            .with_tile_compression(Compression::None);
        b.add_tile(0, 0, 0, payload.to_vec()).unwrap();
        b.build().unwrap()
    };

    let bytes_a = build_archive(b"AAAA-EQUAL-SIZE-TILE");
    let bytes_b = build_archive(b"BBBB-EQUAL-SIZE-TILE");
    assert_eq!(bytes_a.len(), bytes_b.len(), "archives must be equal-sized");

    let uniq = format!(
        "{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let path_a = std::env::temp_dir().join(format!("cogzilla_pmtiles_fd_a_{uniq}.pmtiles"));
    let path_b = std::env::temp_dir().join(format!("cogzilla_pmtiles_fd_b_{uniq}.pmtiles"));
    std::fs::write(&path_a, &bytes_a).unwrap();
    std::fs::write(&path_b, &bytes_b).unwrap();

    let meta_a = std::fs::metadata(&path_a).unwrap();
    let meta_b = std::fs::metadata(&path_b).unwrap();
    let inode_a = file_inode(&meta_a);
    let inode_b = file_inode(&meta_b);

    /// Store wrapper that opens `path_a`'s FD and immediately atomically renames `path_b`
    /// over `path_a` before `open_pmtiles` captures FD metadata — reproducing the TOCTOU
    /// window deterministically.
    #[derive(Clone)]
    struct RenameAfterOpenStore {
        inner: cogzilla_io::CogStore,
        src_b: PathBuf,
        dst_a: PathBuf,
        renamed: Arc<AtomicBool>,
    }

    impl ByteStore for RenameAfterOpenStore {
        fn get_range(
            &self,
            uri: &str,
            offset: u64,
            len: u64,
        ) -> impl Future<Output = Result<RangeResponse, IoError>> + cogzilla_io::MaybeSend {
            self.inner.get_range(uri, offset, len)
        }
        fn get_suffix(
            &self,
            uri: &str,
            suffix_len: u64,
        ) -> impl Future<Output = Result<Option<RangeResponse>, IoError>> + cogzilla_io::MaybeSend
        {
            self.inner.get_suffix(uri, suffix_len)
        }
        delegate_byte_store_tail!(inner);
    }

    impl CogBlockStore for RenameAfterOpenStore {
        fn try_open_native_source(&self, uri: &str) -> Result<Option<CogSource>, IoError> {
            let src = self.inner.try_open_native_source(uri)?;
            if !self.renamed.swap(true, Ordering::SeqCst) {
                std::fs::rename(&self.src_b, &self.dst_a).map_err(IoError::Fs)?;
            }
            Ok(src)
        }
    }

    let store = RenameAfterOpenStore {
        inner: cogzilla_io::CogStore::new(1024 * 1024),
        src_b: path_b.clone(),
        dst_a: path_a.clone(),
        renamed: Arc::new(AtomicBool::new(false)),
    };
    let pmtiles = PmTilesState::new();
    let path_str = path_a.to_string_lossy().into_owned();

    // First open holds A's FD while path_a already points to B on disk.
    let arch_a = open_pmtiles(&store, &pmtiles, &path_str)
        .await
        .expect("open archive A during rename race");
    let got_a = fetch_passthrough_tile(&pmtiles, &arch_a, 0, 0, 0)
        .await
        .expect("read tile from A");
    assert_eq!(got_a.as_ref(), b"AAAA-EQUAL-SIZE-TILE");
    assert!(
        arch_a.validator.ends_with(&format!(":{inode_a}")),
        "validator '{}' must match opened FD inode {inode_a}, not renamed inode {inode_b}",
        arch_a.validator
    );

    // Next open must detect that path_a now points to B and open B.
    let arch_b = open_pmtiles(&store, &pmtiles, &path_str)
        .await
        .expect("reopen sees replaced archive B");
    assert!(!Arc::ptr_eq(&arch_a, &arch_b));
    assert!(
        arch_b.validator.ends_with(&format!(":{inode_b}")),
        "validator '{}' must match B's inode {inode_b}",
        arch_b.validator
    );
    let got_b = fetch_passthrough_tile(&pmtiles, &arch_b, 0, 0, 0)
        .await
        .expect("read tile from B");
    assert_eq!(got_b.as_ref(), b"BBBB-EQUAL-SIZE-TILE");

    let _ = std::fs::remove_file(&path_a);
    let _ = std::fs::remove_file(&path_b);
}

#[tokio::test]
async fn memory_byte_store_and_unversioned_store_detect_replacement_with_ttl_zero() {
    use cogzilla_io::MemoryByteStore;
    use cogzilla_pmtiles::PmTilesBuilder;

    let mut builder_a = PmTilesBuilder::new(TileType::Png)
        .with_internal_compression(Compression::None)
        .with_tile_compression(Compression::None);
    builder_a.add_tile(0, 0, 0, b"tile-a-z0".to_vec()).unwrap();
    let bytes_a = builder_a.build().unwrap();

    let mut builder_b = PmTilesBuilder::new(TileType::Png)
        .with_internal_compression(Compression::None)
        .with_tile_compression(Compression::None);
    builder_b.add_tile(0, 0, 0, b"tile-b-z0".to_vec()).unwrap();
    builder_b.add_tile(1, 0, 0, b"tile-b-z1".to_vec()).unwrap();
    let bytes_b = builder_b.build().unwrap();

    // 1. Revalidatable MemoryByteStore (default TTL 0):
    let store = MemoryByteStore::new();
    let uri = "mem://replace/archive.pmtiles";
    store.insert(uri, bytes_a.clone());
    let pmtiles = PmTilesState::new();

    let arch_a = open_pmtiles(&store, &pmtiles, uri).await.expect("open A");
    assert!(matches!(
        arch_a.freshness,
        PmTilesFreshness::Revalidatable { .. }
    ));
    assert_eq!(arch_a.header.max_zoom, 0);
    assert!(
        lookup_tile_byte_range(&pmtiles, &arch_a, 1, 0, 0)
            .await
            .unwrap()
            .is_none(),
        "tile 1/0/0 must be missing in A"
    );

    // Replace same URI with B containing formerly missing tile 1/0/0.
    store.insert(uri, bytes_b.clone());
    let arch_b = open_pmtiles(&store, &pmtiles, uri)
        .await
        .expect("reopen B with TTL 0");
    assert!(!Arc::ptr_eq(&arch_a, &arch_b));
    assert_eq!(arch_b.header.max_zoom, 1);
    let got_b_z1 = fetch_passthrough_tile(&pmtiles, &arch_b, 1, 0, 0)
        .await
        .expect("read formerly missing tile 1/0/0 from B");
    assert_eq!(got_b_z1.as_ref(), b"tile-b-z1");

    // 2. Truly unversioned generic ByteStore (no etag / last_modified, TTL 0):
    let unv_inner = MemoryByteStore::new();
    unv_inner.insert(uri, bytes_a);
    let unv = HookByteStore::new(unv_inner.clone()).tweak(|_, r| {
        r.etag = None;
        r.last_modified = None;
    });
    let pmtiles_unv = PmTilesState::new();

    let u_a = open_pmtiles(&unv, &pmtiles_unv, uri).await.unwrap();
    assert!(matches!(
        u_a.freshness,
        PmTilesFreshness::Unversioned { .. }
    ));
    assert_eq!(u_a.header.max_zoom, 0);

    unv_inner.insert(uri, bytes_b);
    let u_b = open_pmtiles(&unv, &pmtiles_unv, uri).await.unwrap();
    assert!(!Arc::ptr_eq(&u_a, &u_b));
    assert_eq!(u_b.header.max_zoom, 1);
    let got_u_z1 = fetch_passthrough_tile(&pmtiles_unv, &u_b, 1, 0, 0)
        .await
        .unwrap();
    assert_eq!(got_u_z1.as_ref(), b"tile-b-z1");
}

#[tokio::test]
async fn depth_four_leaf_directory_succeeds_and_depth_five_fails_without_extra_fetch() {
    use cogzilla_io::MemoryByteStore;
    use cogzilla_pmtiles::encode_directory;

    /// Build a valid PMTiles archive whose tile (0,0,0) sits behind `leaf_depth` nested leaf
    /// directories (`root -> leaf_1 -> ... -> leaf_{leaf_depth} -> tile`).
    fn build_nested_leaf_archive(leaf_depth: usize, payload: &[u8]) -> Vec<u8> {
        assert!(leaf_depth >= 1);
        // Build directories bottom-up so each parent knows its child's exact offset & length.
        let mut leaf_blobs: Vec<Vec<u8>> = Vec::with_capacity(leaf_depth);
        let bottom = encode_directory(
            &[DirEntry {
                tile_id: 0,
                offset: 0,
                length: payload.len() as u64,
                run_length: 1,
            }],
            Compression::None,
        )
        .unwrap();
        leaf_blobs.push(bottom);

        // Lay out leaves sequentially in leaf_dirs section: leaf_1, leaf_2, ..., leaf_{N}.
        // Build from leaf_{N} back to leaf_1, then compute final offsets.
        // Each intermediate leaf has a single entry pointing to the next leaf.
        // Because varint length depends on offset magnitude (all tiny < 128 here), two passes
        // stabilize offsets cleanly.
        let mut offsets = vec![0u64; leaf_depth];
        let mut lengths = vec![0u64; leaf_depth];
        lengths[leaf_depth - 1] = leaf_blobs[0].len() as u64;
        // Iterative fixed-point for tiny directories (< 128 bytes total).
        let mut dirs: Vec<Vec<u8>> = vec![Vec::new(); leaf_depth];
        dirs[leaf_depth - 1] = leaf_blobs.pop().unwrap();
        for _ in 0..4 {
            for i in (0..leaf_depth - 1).rev() {
                let next_off = offsets[i + 1];
                let next_len = lengths[i + 1];
                let encoded = encode_directory(
                    &[DirEntry {
                        tile_id: 0,
                        offset: next_off,
                        length: next_len,
                        run_length: 0,
                    }],
                    Compression::None,
                )
                .unwrap();
                lengths[i] = encoded.len() as u64;
                dirs[i] = encoded;
            }
            let mut cur = 0u64;
            for i in 0..leaf_depth {
                offsets[i] = cur;
                cur += lengths[i];
            }
        }
        let leaf_section: Vec<u8> = dirs.into_iter().flatten().collect();
        let root_dir = encode_directory(
            &[DirEntry {
                tile_id: 0,
                offset: offsets[0],
                length: lengths[0],
                run_length: 0,
            }],
            Compression::None,
        )
        .unwrap();

        let root_dir_offset = PMTILES_HEADER_LEN as u64;
        let leaf_dirs_offset = root_dir_offset + root_dir.len() as u64;
        let tile_data_offset = leaf_dirs_offset + leaf_section.len() as u64;
        let header = PmTilesHeader {
            root_dir_offset,
            root_dir_bytes: root_dir.len() as u64,
            json_metadata_offset: 0,
            json_metadata_bytes: 0,
            leaf_dirs_offset,
            leaf_dirs_bytes: leaf_section.len() as u64,
            tile_data_offset,
            tile_data_bytes: payload.len() as u64,
            addressed_tiles_count: 1,
            tile_entries_count: 1,
            tile_contents_count: 1,
            clustered: true,
            internal_compression: Compression::None,
            tile_compression: Compression::None,
            tile_type: TileType::Png,
            min_zoom: 0,
            max_zoom: 0,
            min_lon_e7: -180_0000000,
            min_lat_e7: -85_0000000,
            max_lon_e7: 180_0000000,
            max_lat_e7: 85_0000000,
            center_zoom: 0,
            center_lon_e7: 0,
            center_lat_e7: 0,
        };
        let mut out = header.encode().to_vec();
        out.extend_from_slice(&root_dir);
        out.extend_from_slice(&leaf_section);
        out.extend_from_slice(payload);
        out
    }

    let store = MemoryByteStore::new();
    let pmtiles = PmTilesState::new();

    // Depth 4 (== MAX_LEAF_DEPTH) must succeed in tiler and match cogzilla-pmtiles.
    let depth4_bytes = build_nested_leaf_archive(MAX_LEAF_DEPTH, b"depth4-tile-ok");
    store.insert("mem://leaf/depth4.pmtiles", depth4_bytes);
    let arch4 = open_pmtiles(&store, &pmtiles, "mem://leaf/depth4.pmtiles")
        .await
        .expect("open depth-4 archive");
    let got4 = fetch_passthrough_tile(&pmtiles, &arch4, 0, 0, 0)
        .await
        .expect("depth-4 leaf lookup must succeed");
    assert_eq!(got4.as_ref(), b"depth4-tile-ok");
    assert_eq!(
        pmtiles.metrics.leaf_dir_fetches.load(Ordering::Relaxed),
        MAX_LEAF_DEPTH as u64
    );

    // Depth 5 (> MAX_LEAF_DEPTH) must fail after exactly MAX_LEAF_DEPTH leaf fetches
    // without wasting a 5th fetch.
    let pmtiles5 = PmTilesState::new();
    let depth5_bytes = build_nested_leaf_archive(MAX_LEAF_DEPTH + 1, b"depth5-too-deep");
    store.insert("mem://leaf/depth5.pmtiles", depth5_bytes);
    let arch5 = open_pmtiles(&store, &pmtiles5, "mem://leaf/depth5.pmtiles")
        .await
        .expect("open depth-5 archive");
    let err5 = lookup_tile_byte_range(&pmtiles5, &arch5, 0, 0, 0)
        .await
        .unwrap_err();
    assert!(matches!(err5, TilerError::BadRequest(_)));
    assert_eq!(
        pmtiles5.metrics.leaf_dir_fetches.load(Ordering::Relaxed),
        MAX_LEAF_DEPTH as u64,
        "depth-5 rejection must not waste a 5th leaf directory fetch"
    );
}

#[tokio::test]
async fn point_query_source_changed_retry_recomputes_zoom_and_encoding_from_b() {
    use cogzilla_kernel::OutputFormat;
    use cogzilla_pmtiles::PmTilesBuilder;

    // Also verify is_source_changed unwraps TilerError::Shared.
    let shared_sc = TilerError::Shared(Arc::new(TilerError::Io(IoError::SourceChanged {
        url: "mem://shared".into(),
    })));
    assert!(is_source_changed(&shared_sc));

    let make_terrarium_png = |elev_m: f64| -> Vec<u8> {
        let v = elev_m + 32_768.0;
        let r = (v / 256.0).floor().clamp(0.0, 255.0) as u8;
        let rem = v - f64::from(r) * 256.0;
        let g = rem.floor().clamp(0.0, 255.0) as u8;
        let b = ((rem - f64::from(g)) * 256.0).round().clamp(0.0, 255.0) as u8;
        let mut px = Vec::with_capacity(4 * 4 * 4);
        for _ in 0..16 {
            px.extend_from_slice(&[r, g, b, 255]);
        }
        crate::encode_rgba_output(4, 4, &px, OutputFormat::Png, true).to_vec()
    };

    let make_terrainrgb_png = |elev_m: f64| -> Vec<u8> {
        // TerrainRGB: elev = -10000 + (R*65536 + G*256 + B) * 0.1
        let units = ((elev_m + 10_000.0) * 10.0)
            .round()
            .clamp(0.0, 16_777_215.0) as u32;
        let r = ((units >> 16) & 0xFF) as u8;
        let g = ((units >> 8) & 0xFF) as u8;
        let b = (units & 0xFF) as u8;
        let mut px = Vec::with_capacity(4 * 4 * 4);
        for _ in 0..16 {
            px.extend_from_slice(&[r, g, b, 255]);
        }
        crate::encode_rgba_output(4, 4, &px, OutputFormat::Png, true).to_vec()
    };

    // Archive A: max_zoom = 0, Terrarium encoding, 100 m.
    let mut ba = PmTilesBuilder::new(TileType::Png)
        .with_internal_compression(Compression::None)
        .with_tile_compression(Compression::None)
        .with_metadata(serde_json::json!({ "encoding": "terrarium" }));
    ba.add_tile(0, 0, 0, make_terrarium_png(100.0)).unwrap();
    let bytes_a = ba.build().unwrap();

    // Archive B: max_zoom = 1, TerrainRGB encoding, 450 m on all z=1 tiles.
    let mut bb = PmTilesBuilder::new(TileType::Png)
        .with_internal_compression(Compression::None)
        .with_tile_compression(Compression::None)
        .with_metadata(serde_json::json!({ "encoding": "terrainrgb" }));
    let tile_b = make_terrainrgb_png(450.0);
    for x in 0..2 {
        for y in 0..2 {
            bb.add_tile(1, x, y, tile_b.clone()).unwrap();
        }
    }
    let bytes_b = bb.build().unwrap();
    let uri = "mem://terrain/swap.pmtiles";
    let store = SwapOnValidatedFetchStore::new(uri, bytes_a, bytes_b);
    let pmtiles = PmTilesState::new();

    let sample = sample_pmtiles_point(
        &store, &pmtiles, uri, 10.0, 10.0, 10.0, 10.0, None, None, None,
    )
    .await
    .expect("point query should retry on SourceChanged and recompute zoom & encoding from B");
    assert_eq!(
        sample.zoom, 1,
        "retry must recompute max_zoom from archive B"
    );
    assert!(
        matches!(sample.values, PmTilesPointValues::Elevation(e) if (e - 450.0).abs() < 0.25),
        "retry must decode with B's terrainrgb encoding (~450 m), got {:?}",
        sample.values
    );
}

#[tokio::test]
async fn open_pmtiles_root_dir_source_changed_retries_in_point_query_and_preserves_b() {
    use cogzilla_kernel::OutputFormat;
    use cogzilla_pmtiles::PmTilesBuilder;

    let make_terrainrgb_png = |elev_m: f64| -> Vec<u8> {
        let units = ((elev_m + 10_000.0) * 10.0)
            .round()
            .clamp(0.0, 16_777_215.0) as u32;
        let r = ((units >> 16) & 0xFF) as u8;
        let g = ((units >> 8) & 0xFF) as u8;
        let b = (units & 0xFF) as u8;
        let mut px = Vec::with_capacity(4 * 4 * 4);
        for _ in 0..16 {
            px.extend_from_slice(&[r, g, b, 255]);
        }
        crate::encode_rgba_output(4, 4, &px, OutputFormat::Png, true).to_vec()
    };

    // Archive A: valid archive whose initial speculative GET is capped to the 127-byte header,
    // forcing `open_pmtiles` to issue a second validated fetch for the root directory.
    let mut ba = PmTilesBuilder::new(TileType::Png)
        .with_internal_compression(Compression::None)
        .with_tile_compression(Compression::None)
        .with_metadata(serde_json::json!({ "encoding": "terrainrgb" }));
    ba.add_tile(0, 0, 0, make_terrainrgb_png(100.0)).unwrap();
    let bytes_a = ba.build().unwrap();

    // Archive B: normal archive with 625 m elevation.
    let mut bb = PmTilesBuilder::new(TileType::Png)
        .with_internal_compression(Compression::None)
        .with_tile_compression(Compression::None)
        .with_metadata(serde_json::json!({ "encoding": "terrainrgb" }));
    bb.add_tile(0, 0, 0, make_terrainrgb_png(625.0)).unwrap();
    let bytes_b = bb.build().unwrap();
    let uri = "mem://terrain/root-dir-swap.pmtiles";
    let store = SwapOnValidatedFetchStore::new(uri, bytes_a, bytes_b)
        .with_initial_max_len(PMTILES_HEADER_LEN as u64);
    let pmtiles = PmTilesState::new();

    // Point query must catch SourceChanged raised inside open_pmtiles (root dir fetch),
    // retry once, and succeed with archive B.
    let sample = sample_pmtiles_point(&store, &pmtiles, uri, 0.0, 0.0, 0.0, 0.0, None, None, None)
        .await
        .expect("point query should retry SourceChanged from open_pmtiles root dir fetch");
    assert!(
        matches!(sample.values, PmTilesPointValues::Elevation(e) if (e - 625.0).abs() < 0.25),
        "expected ~625 m from archive B, got {:?}",
        sample.values
    );
    assert!(store.swapped.load(Ordering::SeqCst));
}

#[tokio::test]
async fn open_archive_drop_mid_fetch_prunes_inflight_1661() {
    use std::future::Future;
    use std::task::{Context, Poll, Waker};
    use tokio::net::TcpListener;

    // Local TCP server that accepts a connection and stalls without replying.
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let accepted = Arc::new(tokio::sync::Notify::new());
    let accepted_srv = accepted.clone();
    let srv = tokio::spawn(async move {
        if let Ok((_sock, _)) = listener.accept().await {
            accepted_srv.notify_one();
            std::future::pending::<()>().await;
        }
    });

    let store = cogzilla_io::CogStore::new(1024 * 1024);
    let pmtiles = PmTilesState::new();
    let url = format!("http://{addr}/hung.pmtiles");
    let mut cx = Context::from_waker(Waker::noop());

    let mut fut = Box::pin(open_pmtiles(&store, &pmtiles, &url));
    assert!(matches!(fut.as_mut().poll(&mut cx), Poll::Pending));
    assert_eq!(pmtiles.archive_cache.inflight_len(), 1);
    drop(fut);
    assert_eq!(
        pmtiles.archive_cache.inflight_len(),
        0,
        "dropping open_pmtiles mid-fetch must prune archive_cache.inflight"
    );
    srv.abort();
}

#[tokio::test]
async fn sample_pmtiles_point_rgb_rgba_terrain_and_mvt() {
    use cogzilla_io::MemoryByteStore;
    use cogzilla_kernel::OutputFormat;
    use cogzilla_pmtiles::PmTilesBuilder;

    // 1. Ordinary 3-channel RGB PNG at 1/1/0 with pixel [100, 150, 200] (exact #1875 repro).
    let mut rgb_px = Vec::with_capacity(4 * 4 * 4);
    for _ in 0..16 {
        rgb_px.extend_from_slice(&[100, 150, 200, 255]);
    }
    let rgb_png = crate::encode_rgba_output(4, 4, &rgb_px, OutputFormat::Png, false).to_vec();
    let mut rgb_builder = PmTilesBuilder::new(TileType::Png)
        .with_internal_compression(Compression::None)
        .with_tile_compression(Compression::None);
    rgb_builder.add_tile(1, 1, 0, rgb_png).unwrap();
    let rgb_bytes = rgb_builder.build().unwrap();

    let store = MemoryByteStore::new();
    let rgb_uri = "mem://pmtiles/rgb.pmtiles";
    store.insert(rgb_uri, rgb_bytes);
    let pmtiles = PmTilesState::new();

    // Point (45, 30) falls inside 1/1/0.
    let sample = sample_pmtiles_point(
        &store, &pmtiles, rgb_uri, 45.0, 30.0, 45.0, 30.0, None, None, None,
    )
    .await
    .expect("RGB point sample should succeed");
    assert_eq!(sample.zoom, 1);
    assert_eq!(
        sample.values,
        PmTilesPointValues::Raster(vec![100.0, 150.0, 200.0])
    );

    // Nodata masks matching channel value to NaN.
    let sample_nd = sample_pmtiles_point(
        &store,
        &pmtiles,
        rgb_uri,
        45.0,
        30.0,
        45.0,
        30.0,
        None,
        None,
        Some(150.0),
    )
    .await
    .expect("RGB point sample with nodata should succeed");
    match sample_nd.values {
        PmTilesPointValues::Raster(v) => {
            assert_eq!(v.len(), 3);
            assert_eq!(v[0], 100.0);
            assert!(v[1].is_nan(), "expected G=150 masked to NaN, got {}", v[1]);
            assert_eq!(v[2], 200.0);
        }
        other => panic!("expected Raster values, got {other:?}"),
    }

    // Explicit terrain_encoding override on the same archive decodes elevation.
    let sample_terr = sample_pmtiles_point(
        &store,
        &pmtiles,
        rgb_uri,
        45.0,
        30.0,
        45.0,
        30.0,
        None,
        Some(TerrainEncoding::Terrarium),
        None,
    )
    .await
    .expect("terrarium override should decode elevation");
    match sample_terr.values {
        PmTilesPointValues::Elevation(elev) => {
            let expected = 100.0 * 256.0 + 150.0 + 200.0 / 256.0 - 32_768.0;
            assert!(
                (elev - expected).abs() < 1e-3,
                "expected {expected}, got {elev}"
            );
        }
        other => panic!("expected Elevation, got {other:?}"),
    }

    // Point outside single-tile archive bounds -> NotFound.
    let oob_err = sample_pmtiles_point(
        &store, &pmtiles, rgb_uri, -90.0, 45.0, -90.0, 45.0, None, None, None,
    )
    .await
    .unwrap_err();
    assert!(matches!(oob_err, TilerError::OutOfBounds(_)));

    // Interior sparse hole (1/0/0 absent inside bounds spanning 1/1/0 and 1/0/1) -> NoContent.
    let mut sparse_builder = PmTilesBuilder::new(TileType::Png)
        .with_internal_compression(Compression::None)
        .with_tile_compression(Compression::None);
    let tile_png = crate::encode_rgba_output(4, 4, &rgb_px, OutputFormat::Png, false).to_vec();
    sparse_builder.add_tile(1, 1, 0, tile_png.clone()).unwrap();
    sparse_builder.add_tile(1, 0, 1, tile_png).unwrap();
    let sparse_uri = "mem://pmtiles/rgb-sparse.pmtiles";
    store.insert(sparse_uri, sparse_builder.build().unwrap());
    let hole_err = sample_pmtiles_point(
        &store, &pmtiles, sparse_uri, -90.0, 45.0, -90.0, 45.0, None, None, None,
    )
    .await
    .unwrap_err();
    assert!(matches!(hole_err, TilerError::Empty));

    // 2. 4-channel RGBA PNG at 0/0/0: left half opaque [10, 20, 30, 255], right half transparent [10, 20, 30, 0].
    let mut rgba_px = Vec::with_capacity(4 * 4 * 4);
    for _y in 0..4 {
        for x in 0..4 {
            if x < 2 {
                rgba_px.extend_from_slice(&[10, 20, 30, 255]);
            } else {
                rgba_px.extend_from_slice(&[10, 20, 30, 0]);
            }
        }
    }
    let rgba_png = crate::encode_rgba_output(4, 4, &rgba_px, OutputFormat::Png, true).to_vec();
    let mut rgba_builder = PmTilesBuilder::new(TileType::Png)
        .with_internal_compression(Compression::None)
        .with_tile_compression(Compression::None);
    rgba_builder.add_tile(0, 0, 0, rgba_png).unwrap();
    let rgba_uri = "mem://pmtiles/rgba.pmtiles";
    store.insert(rgba_uri, rgba_builder.build().unwrap());

    // Left half (lon=-90) -> opaque pixel [10, 20, 30].
    let opaque = sample_pmtiles_point(
        &store, &pmtiles, rgba_uri, -90.0, 0.0, -90.0, 0.0, None, None, None,
    )
    .await
    .expect("RGBA opaque sample");
    assert_eq!(
        opaque.values,
        PmTilesPointValues::Raster(vec![10.0, 20.0, 30.0])
    );

    // Right half (lon=90) -> transparent pixel [NaN, NaN, NaN].
    let transparent = sample_pmtiles_point(
        &store, &pmtiles, rgba_uri, 90.0, 0.0, 90.0, 0.0, None, None, None,
    )
    .await
    .expect("RGBA transparent sample");
    match transparent.values {
        PmTilesPointValues::Raster(v) => {
            assert_eq!(v.len(), 3);
            assert!(v.iter().all(|x| x.is_nan()), "expected all NaN, got {v:?}");
        }
        other => panic!("expected Raster values, got {other:?}"),
    }

    // 3. MVT vector archive -> BadRequest.
    let mut mvt_builder = PmTilesBuilder::new(TileType::Mvt)
        .with_internal_compression(Compression::None)
        .with_tile_compression(Compression::None)
        .with_metadata(serde_json::json!({"vector_layers": [{"id": "test", "fields": {}}]}));
    mvt_builder.add_tile(0, 0, 0, vec![0x1a, 0x00]).unwrap();
    let mvt_uri = "mem://pmtiles/vec.pmtiles";
    store.insert(mvt_uri, mvt_builder.build().unwrap());
    let mvt_err = sample_pmtiles_point(
        &store, &pmtiles, mvt_uri, 0.0, 0.0, 0.0, 0.0, None, None, None,
    )
    .await
    .unwrap_err();
    assert!(matches!(mvt_err, TilerError::BadRequest(_)));
}

/// #3475: mounted archives are cached under a mount-qualified key, so `SourceChanged`
/// eviction must use that key or the reopen returns the same stale archive.
#[tokio::test]
async fn pmtiles_source_changed_evicts_mounted_archives() {
    let uri = "mem://swap.pmtiles";
    let archive_bytes = |tile: &[u8]| {
        let mut builder = cogzilla_pmtiles::PmTilesBuilder::new(TileType::Png)
            .with_internal_compression(Compression::None)
            .with_tile_compression(Compression::None);
        builder.add_tile(0, 0, 0, tile.to_vec()).unwrap();
        builder.build().unwrap()
    };
    let swap =
        || SwapOnValidatedFetchStore::new(uri, archive_bytes(b"old"), archive_bytes(b"newer"));

    let registered = cogzilla_io::CogStore::new(1024 * 1024);
    registered.register_scheme_store("mem", swap()).unwrap();
    let fallback = cogzilla_io::CogStore::builder()
        .fallback_store(swap())
        .build();

    for (mount, io) in [("registered", registered), ("fallback", fallback)] {
        let pmtiles = PmTilesState::new();
        let stale = open_pmtiles(&io, &pmtiles, uri).await.unwrap();
        let err = fetch_passthrough_tile(&pmtiles, &stale, 0, 0, 0)
            .await
            .unwrap_err();
        assert!(is_source_changed(&err), "{mount}: {err}");

        let fresh = open_pmtiles(&io, &pmtiles, uri).await.unwrap();
        assert!(
            !Arc::ptr_eq(&stale, &fresh),
            "{mount}: stale archive reused"
        );
        let tile = fetch_passthrough_tile(&pmtiles, &fresh, 0, 0, 0)
            .await
            .unwrap();
        assert_eq!(tile.as_ref(), b"newer", "{mount}");
    }
}

fn single_tile_archive(tile: &[u8]) -> Vec<u8> {
    let mut builder = cogzilla_pmtiles::PmTilesBuilder::new(TileType::Png)
        .with_internal_compression(Compression::None)
        .with_tile_compression(Compression::None);
    builder.add_tile(0, 0, 0, tile.to_vec()).unwrap();
    builder.build().unwrap()
}

fn last_checked_ms(archive: &OpenedPmTiles) -> u64 {
    match &archive.freshness {
        PmTilesFreshness::Revalidatable {
            last_checked_ms, ..
        } => last_checked_ms.load(Ordering::Relaxed),
        other => panic!("expected a revalidatable archive, got {other:?}"),
    }
}

/// Only a changed or missing object may retire the archive; a failed probe keeps it, surfaces the
/// error, and leaves the TTL expired.
#[tokio::test]
async fn failed_revalidation_retires_only_changed_or_gone_archives_3515() {
    use cogzilla_io::test_http::{MockHttpServer, MockResponse};
    use std::sync::atomic::{AtomicU16, AtomicUsize};

    for (code, gone) in [
        (503, false),
        (429, false),
        (403, false),
        (404, true),
        (410, true),
        (416, true),
    ] {
        let status = Arc::new(AtomicU16::new(0));
        let hits: Arc<[AtomicUsize; 2]> = Arc::default();
        let server = MockHttpServer::spawn({
            let (status, hits) = (Arc::clone(&status), Arc::clone(&hits));
            let archive = single_tile_archive(b"tile");
            move |req| {
                let probe = req.header("if-none-match").is_some();
                hits[usize::from(!probe)].fetch_add(1, Ordering::SeqCst);
                match status.load(Ordering::SeqCst) {
                    0 if probe => MockResponse::status(304, ""),
                    0 => MockResponse::range_bytes(&req, &archive),
                    code => MockResponse::status(code, ""),
                }
                .header("ETag", "\"v1\"")
            }
        })
        .await;
        let mut store = cogzilla_io::CogStore::new(1024 * 1024);
        store.remote_cache_ttl = std::time::Duration::ZERO;
        let pmtiles = PmTilesState::new();
        let url = format!("{}/a.pmtiles", server.url());
        let archive = open_pmtiles(&store, &pmtiles, &url).await.unwrap();
        let reads = hits[1].load(Ordering::SeqCst);
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;

        status.store(code, Ordering::SeqCst);
        let probes = hits[0].load(Ordering::SeqCst);
        let err = open_pmtiles(&store, &pmtiles, &url).await.unwrap_err();
        assert!(
            matches!(&err, TilerError::Io(e)
                if matches!(e.root(), IoError::HttpStatus { status, .. } if *status == code)),
            "{code}: {err:?}"
        );
        assert!(hits[0].load(Ordering::SeqCst) > probes, "{code}: no probe");
        assert_eq!(pmtiles.archive_cache.is_empty(), gone, "{code}: eviction");
        assert_eq!(last_checked_ms(&archive), 0, "{code}: TTL refreshed");

        status.store(0, Ordering::SeqCst);
        let again = open_pmtiles(&store, &pmtiles, &url).await.unwrap();
        assert_eq!(!Arc::ptr_eq(&again, &archive), gone, "{code}: reuse");
        assert_eq!(hits[1].load(Ordering::SeqCst) > reads, gone, "{code}: GETs");
        assert!(gone || last_checked_ms(&archive) > 0, "{code}: stale TTL");
    }
}

/// Requests queued behind a failed probe share its error, and the next one probes again.
#[tokio::test]
async fn waiters_share_a_failed_archive_revalidation_3515() {
    use cogzilla_io::test_store::Op;
    use std::sync::atomic::AtomicBool;

    let uri = "mem://waiters/a.pmtiles";
    let mem = cogzilla_io::MemoryByteStore::new();
    mem.insert(uri, single_tile_archive(b"tile-a"));
    let failing = Arc::new(AtomicBool::new(false));
    // `MemoryByteStore` has a zero TTL, so every open revalidates.
    let store = HookByteStore::new(mem.clone()).on(Op::Range, {
        let failing = Arc::clone(&failing);
        move |url| {
            let failed = failing.load(Ordering::SeqCst);
            async move {
                // Let every other caller queue behind this probe.
                tokio::task::yield_now().await;
                if failed {
                    Err(IoError::HttpStatus { status: 503, url })
                } else {
                    Ok(())
                }
            }
        }
    });
    let pmtiles = PmTilesState::new();
    let archive = open_pmtiles(&store, &pmtiles, uri).await.unwrap();

    failing.store(true, Ordering::SeqCst);
    for round in 1..=2 {
        let probes = store.count(Op::Range);
        let results =
            futures_util::future::join_all((0..8).map(|_| open_pmtiles(&store, &pmtiles, uri)))
                .await;
        for result in results {
            assert!(matches!(
                result.unwrap_err(),
                TilerError::Io(e) if matches!(e.root(), IoError::HttpStatus { status: 503, .. })
            ));
        }
        assert_eq!(store.count(Op::Range) - probes, 1, "round {round}");
    }

    failing.store(false, Ordering::SeqCst);
    let again = open_pmtiles(&store, &pmtiles, uri).await.unwrap();
    assert!(Arc::ptr_eq(&again, &archive));

    // A changed ETag still reopens the archive.
    mem.insert(uri, single_tile_archive(b"tile-b"));
    let reopened = open_pmtiles(&store, &pmtiles, uri).await.unwrap();
    assert!(!Arc::ptr_eq(&reopened, &archive));
    let tile = fetch_passthrough_tile(&pmtiles, &reopened, 0, 0, 0).await;
    assert_eq!(tile.unwrap().as_ref(), b"tile-b");
}
