use super::*;
use cogzilla_tiff::fixture::GeoTiffBuilder;
use cogzilla_tiff::geotiff::{
    GeoTiffLayout, GeoTiffPhotometric, GeoTiffSample, GeoTiffWriteOptions,
};

#[allow(clippy::too_many_arguments)]
fn make_u8_cog(
    width: u32,
    height: u32,
    bands: u16,
    layout: GeoTiffLayout,
    extra_samples: &[u16],
    nodata: Option<&str>,
    tile_size: Option<u32>,
    pixels: &[u8],
) -> Bytes {
    let mut b = GeoTiffBuilder::new(width, height)
        .bounds([0.0, 0.0, 10.0, 10.0])
        .photometric(GeoTiffPhotometric::MinIsBlack)
        .extra_samples(extra_samples)
        .options(GeoTiffWriteOptions {
            tile_size,
            ..GeoTiffWriteOptions::default()
        });
    if let Some(nd) = nodata {
        b = b.nodata_str(nd);
    }
    Bytes::from(b.build_raw(bands, GeoTiffSample::U8, layout, |buf| {
        buf.extend_from_slice(pixels)
    }))
}

fn valid_rpc() -> cogzilla_tiff::RpcCoeffs {
    let mut line_num_coeff = [0.0; 20];
    let mut line_den_coeff = [0.0; 20];
    let mut samp_num_coeff = [0.0; 20];
    let mut samp_den_coeff = [0.0; 20];
    line_den_coeff[0] = 1.0;
    samp_den_coeff[0] = 1.0;
    line_num_coeff[2] = -1.0; // lat -> -line
    samp_num_coeff[1] = 1.0; // lon -> +samp
    cogzilla_tiff::RpcCoeffs {
        err_bias: 0.0,
        err_rand: 0.0,
        line_off: 16.0,
        samp_off: 16.0,
        lat_off: 5.0,
        long_off: 5.0,
        height_off: 100.0,
        line_scale: 16.0,
        samp_scale: 16.0,
        lat_scale: 5.0,
        long_scale: 5.0,
        height_scale: 500.0,
        line_num_coeff,
        line_den_coeff,
        samp_num_coeff,
        samp_den_coeff,
        pixel_is_area: true,
    }
}

#[test]
fn next_block_store_cog_id_is_monotonic_and_shares_the_process_counter() {
    let a = next_block_store_cog_id();
    let b = cogzilla_io::internal::next_dataset_id();
    let c = next_block_store_cog_id();
    assert!(b > a);
    assert!(c > b);
}

#[tokio::test]
async fn memory_store_defaults_and_arc_forwarding() {
    let store = MemoryByteStore::new();
    let arc_store = Arc::new(store.clone());

    assert!(!store.caches_opened_cogs());
    assert!(!arc_store.caches_opened_cogs());
    assert_eq!(store.remote_cache_ttl(), std::time::Duration::ZERO);
    assert_eq!(arc_store.remote_cache_ttl(), std::time::Duration::ZERO);
    assert_eq!(store.max_open_uris(), 1024);
    assert_eq!(arc_store.max_open_uris(), 1024);

    #[cfg(feature = "native-io")]
    {
        assert!(
            store
                .try_open_native_source("mem://any.tif")
                .unwrap()
                .is_none()
        );
        assert!(
            arc_store
                .try_open_native_source("mem://any.tif")
                .unwrap()
                .is_none()
        );
    }

    store
        .ensure_uris_fresh(&["mem://a.tif".into()])
        .await
        .unwrap();
    arc_store
        .ensure_uris_fresh(&["mem://a.tif".into()])
        .await
        .unwrap();

    let err = store
        .post_json_capped("https://example.invalid/search", "{}", 1024)
        .await
        .unwrap_err();
    assert!(matches!(err, IoError::Unsupported(_)));
    let err_arc = arc_store
        .post_json_capped("https://example.invalid/search", "{}", 1024)
        .await
        .unwrap_err();
    assert!(matches!(err_arc, IoError::Unsupported(_)));

    assert_eq!(store.run_heavy_cpu(|| 21 * 2).await.unwrap(), 42);
    assert_eq!(arc_store.run_heavy_cpu(|| "ok").await.unwrap(), "ok");
}

#[tokio::test]
async fn get_blocks_preserves_none_slots_and_get_raw_block_caches_hits() {
    let store = MemoryByteStore::new();
    let pixels: Vec<u8> = (0u8..=255).cycle().take(32 * 32).collect();
    let tif = make_u8_cog(
        32,
        32,
        1,
        GeoTiffLayout::Chunky,
        &[],
        None,
        Some(16),
        &pixels,
    );
    store.insert("mem://tiled.tif", tif);

    let cache = Arc::new(SingleflightBlockCache::new(1024 * 1024));
    let raw_cache = Arc::new(RawBlockCache::new(1024 * 1024));
    let cog = store.open_cog("mem://tiled.tif", 100).await.unwrap();

    // Sync fast path returns Ok(None) on generic MemoryByteStore.
    assert!(
        store
            .try_get_blocks_sync(&cache, &cog, 0, &[Some(0)])
            .unwrap()
            .is_none()
    );

    // All-None indices short-circuit cleanly without fetching.
    let empty = store
        .get_blocks(&cache, &raw_cache, &cog, 0, &[None, None])
        .await
        .unwrap();
    assert_eq!(empty.len(), 2);
    assert!(empty.iter().all(|t| t.is_none()));

    // Mixed Some/None indices preserve exact slot positions.
    let mixed = store
        .get_blocks(&cache, &raw_cache, &cog, 0, &[None, Some(0), None, Some(3)])
        .await
        .unwrap();
    assert_eq!(mixed.len(), 4);
    assert!(mixed[0].is_none());
    assert!(mixed[1].is_some());
    assert!(mixed[2].is_none());
    assert!(mixed[3].is_some());

    // Raw block fetch reads exact tile bytes on miss and serves pre-cached hits without I/O.
    let ifd = &cog.index.ifds[0];
    let offset = ifd.tile_offsets[1];
    let byte_len = ifd.tile_byte_counts[1] as u32;
    let fresh_raw_cache = Arc::new(RawBlockCache::new(1024 * 1024));
    let first = store
        .get_raw_block(&fresh_raw_cache, &cog, 0, 1, offset, byte_len)
        .await
        .unwrap();
    assert_eq!(first.len(), byte_len as usize);

    // Pre-populate RawBlockCache with a compressed-ratio entry, then remove backing object:
    // get_raw_block must serve directly from RawBlockCache without hitting the store.
    let key = BlockKey {
        dataset_id: cog.id,
        ifd_idx: 0,
        tile_idx: 1,
    };
    fresh_raw_cache.put(key, first.clone(), first.len() * 4);
    store.remove("mem://tiled.tif");
    let cached = Arc::new(store)
        .get_raw_block(&fresh_raw_cache, &cog, 0, 1, offset, byte_len)
        .await
        .unwrap();
    assert_eq!(cached, first);
}

#[tokio::test]
async fn get_blocks_vs_unmasked_respects_alpha_channel() {
    let store = MemoryByteStore::new();
    // 16x16, 2 bands: band 0 = data (100), band 1 = unassociated alpha (0 on first pixel, 255 elsewhere).
    let mut pixels = vec![0u8; 16 * 16 * 2];
    for i in 0..(16 * 16) {
        pixels[i * 2] = 100;
        pixels[i * 2 + 1] = if i == 0 { 0 } else { 255 };
    }
    let tif = make_u8_cog(
        16,
        16,
        2,
        GeoTiffLayout::Chunky,
        &[2],
        None,
        Some(16),
        &pixels,
    );
    store.insert("mem://alpha.tif", tif);

    let cache = Arc::new(SingleflightBlockCache::new(1024 * 1024));
    let raw_cache = Arc::new(RawBlockCache::new(1024 * 1024));
    let cog = store.open_cog("mem://alpha.tif", 101).await.unwrap();

    let masked = store
        .get_blocks(&cache, &raw_cache, &cog, 0, &[Some(0)])
        .await
        .unwrap();
    let masked_tile = masked[0].as_ref().unwrap();
    assert!(masked_tile.bands[0].data.get_f64(0).is_nan());
    assert_eq!(masked_tile.bands[0].data.get_f64(1), 100.0);

    let unmasked = store
        .get_blocks_unmasked(&cache, &raw_cache, &cog, 0, &[Some(0)])
        .await
        .unwrap();
    let unmasked_tile = unmasked[0].as_ref().unwrap();
    assert_eq!(unmasked_tile.bands[0].data.get_f64(0), 100.0);
    assert_eq!(unmasked_tile.bands[0].data.get_f64(1), 100.0);
}

#[tokio::test]
async fn sample_coarse_blocks_handles_chunky_planar_and_empty_bands() {
    let store = MemoryByteStore::new();
    let pixels_chunky = vec![42u8; 16 * 16 * 3];
    let chunky_tif = make_u8_cog(
        16,
        16,
        3,
        GeoTiffLayout::Chunky,
        &[0, 0],
        None,
        Some(16),
        &pixels_chunky,
    );
    store.insert("mem://chunky.tif", chunky_tif);

    let pixels_planar = vec![7u8; 16 * 16 * 3];
    let planar_tif = make_u8_cog(
        16,
        16,
        3,
        GeoTiffLayout::Planar,
        &[0, 0],
        None,
        Some(16),
        &pixels_planar,
    );
    store.insert("mem://planar.tif", planar_tif);

    let cache = Arc::new(SingleflightBlockCache::new(1024 * 1024));
    let raw_cache = Arc::new(RawBlockCache::new(1024 * 1024));

    let chunky_cog = store.open_cog("mem://chunky.tif", 201).await.unwrap();
    let empty_sample = store
        .sample_coarse_blocks(&cache, &raw_cache, &chunky_cog, &[], 4, true)
        .await
        .unwrap();
    assert!(empty_sample.tiles.is_empty());
    assert!(empty_sample.planes.is_empty());

    let chunky_sample = store
        .sample_coarse_blocks(&cache, &raw_cache, &chunky_cog, &[1, 3], 4, true)
        .await
        .unwrap();
    assert!(!chunky_sample.planar);
    assert_eq!(chunky_sample.planes, vec![0]);
    assert_eq!(chunky_sample.tiles.len(), 1);
    assert!(chunky_sample.tiles[0].is_some());

    let planar_cog = store.open_cog("mem://planar.tif", 202).await.unwrap();
    // Includes duplicate band (3, 3) and out-of-range bands (0, 99) -> deduplicated to planes [0, 2].
    let planar_sample = store
        .sample_coarse_blocks(&cache, &raw_cache, &planar_cog, &[3, 0, 1, 3, 99], 4, false)
        .await
        .unwrap();
    assert!(planar_sample.planar);
    assert_eq!(planar_sample.planes, vec![0, 2]);
    assert_eq!(planar_sample.tiles.len(), 2);
    assert!(planar_sample.tiles.iter().all(|t| t.is_some()));
}

#[tokio::test]
async fn with_nodata_and_with_rpc_reuse_or_clone_views_correctly() {
    let store = MemoryByteStore::new();
    let tif_no_nd = make_u8_cog(
        16,
        16,
        1,
        GeoTiffLayout::Chunky,
        &[],
        None,
        Some(16),
        &vec![1u8; 256],
    );
    let tif_with_nd = make_u8_cog(
        16,
        16,
        1,
        GeoTiffLayout::Chunky,
        &[],
        Some("0"),
        Some(16),
        &vec![1u8; 256],
    );
    let tif_alpha = make_u8_cog(
        16,
        16,
        2,
        GeoTiffLayout::Chunky,
        &[2],
        Some("0"),
        Some(16),
        &vec![255u8; 512],
    );
    store.insert("mem://no_nd.tif", tif_no_nd);
    store.insert("mem://with_nd.tif", tif_with_nd);
    store.insert("mem://alpha_nd.tif", tif_alpha);

    let cog_no_nd = store.open_cog("mem://no_nd.tif", 301).await.unwrap();
    let cog_with_nd = store.open_cog("mem://with_nd.tif", 302).await.unwrap();
    let cog_alpha = store.open_cog("mem://alpha_nd.tif", 303).await.unwrap();

    // None or NaN on a file without nodata returns the same Arc.
    assert!(Arc::ptr_eq(
        &cog_no_nd,
        &store.with_nodata(&cog_no_nd, None)
    ));
    assert!(Arc::ptr_eq(
        &cog_no_nd,
        &store.with_nodata(&cog_no_nd, Some(f64::NAN))
    ));

    // Matching finite nodata returns the same Arc.
    assert!(Arc::ptr_eq(
        &cog_with_nd,
        &store.with_nodata(&cog_with_nd, Some(0.0))
    ));

    // Different nodata on unmasked COG allocates a new view with sparse_fill set to prior fill.
    let view = store.with_nodata(&cog_with_nd, Some(255.0));
    assert!(!Arc::ptr_eq(&cog_with_nd, &view));
    assert_ne!(view.id, cog_with_nd.id);
    assert_eq!(view.source_id, cog_with_nd.source_id);
    assert_eq!(view.index.nodata_f64, Some(255.0));
    assert_eq!(view.index.nodata_i64, Some(255));
    assert_eq!(view.index.nodata_u64, Some(255));
    assert_eq!(view.sparse_fill, Some(0.0));

    // Different nodata on alpha-masked COG leaves sparse_fill as None.
    let alpha_view = store.with_nodata(&cog_alpha, Some(255.0));
    assert_eq!(alpha_view.sparse_fill, None);

    // Invalid RPC returns the same Arc unchanged.
    let mut bad_rpc = valid_rpc();
    bad_rpc.line_scale = 0.0;
    assert!(Arc::ptr_eq(
        &cog_no_nd,
        &store.with_rpc(&cog_no_nd, bad_rpc)
    ));

    // Valid RPC attaches and allocates a new id; re-attaching identical RPC reuses the Arc.
    let rpc = valid_rpc();
    let with_rpc = store.with_rpc(&cog_no_nd, rpc.clone());
    assert!(!Arc::ptr_eq(&cog_no_nd, &with_rpc));
    assert_ne!(with_rpc.id, cog_no_nd.id);
    assert!(with_rpc.index.rpc.is_some());
    let same_rpc = store.with_rpc(&with_rpc, rpc);
    assert!(Arc::ptr_eq(&with_rpc, &same_rpc));
}

#[tokio::test]
async fn context_memoizes_nodata_and_rpc_views_on_generic_store() {
    let store = MemoryByteStore::new();
    store.insert(
        "mem://nd.tif",
        make_u8_cog(
            16,
            16,
            1,
            GeoTiffLayout::Chunky,
            &[],
            Some("0"),
            Some(16),
            &vec![1u8; 256],
        ),
    );
    let ctx = crate::context::TilerContext::new(store, 1024 * 1024);
    let cog = ctx.open_cog("mem://nd.tif").await.unwrap();

    // The raw trait default mints a fresh id per call (the bug this memo avoids).
    assert_ne!(
        ctx.store.with_nodata(&cog, Some(255.0)).id,
        ctx.store.with_nodata(&cog, Some(255.0)).id
    );

    let a = ctx.with_nodata(&cog, Some(255.0));
    let b = ctx.with_nodata(&cog, Some(255.0));
    assert_eq!(a.id, b.id);
    assert!(Arc::ptr_eq(&a, &b));
    assert_ne!(a.id, cog.id);
    let c = ctx.with_nodata(&cog, Some(7.0));
    assert_ne!(c.id, a.id);
    assert_ne!(c.id, cog.id);
    // Identity overrides stay the parent.
    assert!(Arc::ptr_eq(&cog, &ctx.with_nodata(&cog, Some(0.0))));
    assert!(Arc::ptr_eq(&cog, &ctx.with_nodata(&cog, None)));

    let r1 = ctx.with_rpc(&cog, valid_rpc());
    let r2 = ctx.with_rpc(&cog, valid_rpc());
    assert_eq!(r1.id, r2.id);
    assert_ne!(r1.id, cog.id);

    // Evicting the parent drops its views: the next call mints a new id.
    assert!(ctx.evict_cog_by_uri("mem://nd.tif"));
    assert_ne!(ctx.with_nodata(&cog, Some(255.0)).id, a.id);
}

#[cfg(feature = "native-io")]
#[test]
fn cog_store_trait_metadata_overrides() {
    let store = cogzilla_io::CogStore::new(1024 * 1024);
    assert!(CogBlockStore::caches_opened_cogs(&store));
    let (decoded, raw) = store.block_caches(128);
    assert!(Arc::ptr_eq(&decoded, &store.cache));
    assert!(Arc::ptr_eq(&raw, &store.raw_cache));

    // TilerContext::with_caches / new_decoded_only over native CogStore must resolve the store's
    // authoritative cache pair instead of installing shadow caches (#3358).
    let shadow_dec = Arc::new(SingleflightBlockCache::new(64 * 1024));
    let shadow_raw = Arc::new(RawBlockCache::new(64 * 1024));
    let ctx = crate::TilerContext::with_caches(store.clone(), shadow_dec, shadow_raw);
    assert!(Arc::ptr_eq(&ctx.block_cache, &store.cache));
    assert!(Arc::ptr_eq(&ctx.raw_block_cache, &store.raw_cache));

    let ctx_dec = crate::TilerContext::new_decoded_only(store.clone(), 64 * 1024);
    assert!(Arc::ptr_eq(&ctx_dec.block_cache, &store.cache));
    assert!(Arc::ptr_eq(&ctx_dec.raw_block_cache, &store.raw_cache));
}

#[tokio::test]
async fn generic_get_raw_block_seeds_raw_cache_on_compressible_miss_3358() {
    let store = MemoryByteStore::new();
    // Create a tiled 256x256 uint8 TIFF (decoded = 65536 B) with deflate compression (< 1 KiB).
    let pixels = vec![42u8; 256 * 256];
    let tiff_bytes = Bytes::from(
        GeoTiffBuilder::new(256, 256)
            .bounds([0.0, 0.0, 10.0, 10.0])
            .photometric(GeoTiffPhotometric::MinIsBlack)
            .options(GeoTiffWriteOptions {
                tile_size: Some(256),
                compression: cogzilla_tiff::Compression::Deflate,
                ..GeoTiffWriteOptions::default()
            })
            .build_raw(1, GeoTiffSample::U8, GeoTiffLayout::Chunky, |buf| {
                buf.extend_from_slice(&pixels)
            }),
    );
    store.insert("mem://comp.tif", tiff_bytes);
    let raw_cache = Arc::new(RawBlockCache::new(1024 * 1024));
    let cog = CogBlockStore::open_cog(&store, "mem://comp.tif", 1)
        .await
        .unwrap();
    let ifd = &cog.index.ifds[0];
    let offset = ifd.tile_offsets[0];
    let byte_len = ifd.tile_byte_counts[0];
    let bytes = CogBlockStore::get_raw_block(&store, &raw_cache, &cog, 0, 0, offset, byte_len)
        .await
        .unwrap();
    assert_eq!(bytes.len(), byte_len as usize);
    let key = BlockKey {
        dataset_id: cog.id,
        ifd_idx: 0,
        tile_idx: 0,
    };
    assert!(
        raw_cache.get(&key).is_some(),
        "generic get_raw_block must pass decoded block weight so compressible misses seed RawBlockCache"
    );
}

#[test]
fn byte_store_block_adapter_delegates_handles_custom_uri() {
    #[derive(Clone)]
    struct CustomUriStore(MemoryByteStore);

    impl ByteStore for CustomUriStore {
        fn store_id(&self) -> u64 {
            self.0.store_id()
        }

        fn handles_custom_uri(&self, uri: &str) -> bool {
            uri.starts_with("custom-scheme://")
        }

        fn get_range(
            &self,
            uri: &str,
            offset: u64,
            length: u64,
        ) -> impl std::future::Future<Output = Result<cogzilla_io::RangeResponse, IoError>>
        + cogzilla_io::MaybeSend {
            self.0.get_range(uri, offset, length)
        }

        fn get_suffix(
            &self,
            uri: &str,
            length: u64,
        ) -> impl std::future::Future<
            Output = Result<Option<cogzilla_io::RangeResponse>, IoError>,
        > + cogzilla_io::MaybeSend {
            self.0.get_suffix(uri, length)
        }

        fn get_size(
            &self,
            uri: &str,
        ) -> impl std::future::Future<Output = Result<Option<u64>, IoError>> + cogzilla_io::MaybeSend
        {
            self.0.get_size(uri)
        }

        fn get_bytes_capped(
            &self,
            uri: &str,
            max_bytes: usize,
        ) -> impl std::future::Future<Output = Result<Bytes, IoError>> + cogzilla_io::MaybeSend
        {
            self.0.get_bytes_capped(uri, max_bytes)
        }
    }

    let adapter = ByteStoreBlockAdapter(CustomUriStore(MemoryByteStore::new()));
    assert!(adapter.handles_custom_uri("custom-scheme://bucket/key.tif"));
    assert!(!adapter.handles_custom_uri("https://example.com/key.tif"));
}

#[tokio::test]
async fn byte_store_block_adapter_and_arc_delegate_typed_byte_ranges() {
    #[derive(Clone)]
    struct SentinelRangeStore(MemoryByteStore);

    impl ByteStore for SentinelRangeStore {
        fn store_id(&self) -> u64 {
            self.0.store_id()
        }

        async fn get_range(
            &self,
            _uri: &str,
            _offset: u64,
            _length: u64,
        ) -> Result<cogzilla_io::RangeResponse, IoError> {
            panic!("get_range must not be called when get_byte_range is overridden")
        }

        async fn get_byte_range(
            &self,
            _uri: &str,
            _range: cogzilla_io::ByteRange,
        ) -> Result<cogzilla_io::RangeResponse, IoError> {
            Ok(cogzilla_io::RangeResponse {
                bytes: Bytes::from_static(b"sentinel-range"),
                total_size: Some(14),
                etag: None,
                last_modified: None,
            })
        }

        async fn get_byte_range_validated(
            &self,
            _uri: &str,
            _range: cogzilla_io::ByteRange,
            _validator: Option<&cogzilla_io::RemoteValidator>,
        ) -> Result<cogzilla_io::RangeResponse, IoError> {
            Ok(cogzilla_io::RangeResponse {
                bytes: Bytes::from_static(b"sentinel-validated"),
                total_size: Some(18),
                etag: None,
                last_modified: None,
            })
        }

        fn get_suffix(
            &self,
            uri: &str,
            length: u64,
        ) -> impl std::future::Future<
            Output = Result<Option<cogzilla_io::RangeResponse>, IoError>,
        > + cogzilla_io::MaybeSend {
            self.0.get_suffix(uri, length)
        }

        fn get_size(
            &self,
            uri: &str,
        ) -> impl std::future::Future<Output = Result<Option<u64>, IoError>> + cogzilla_io::MaybeSend
        {
            self.0.get_size(uri)
        }

        fn get_bytes_capped(
            &self,
            uri: &str,
            max_bytes: usize,
        ) -> impl std::future::Future<Output = Result<Bytes, IoError>> + cogzilla_io::MaybeSend
        {
            self.0.get_bytes_capped(uri, max_bytes)
        }
    }

    let range = cogzilla_io::ByteRange::from_start_end(0, 4).unwrap();
    let adapter = ByteStoreBlockAdapter(SentinelRangeStore(MemoryByteStore::new()));
    let r1 = adapter.get_byte_range("mem://a", range).await.unwrap();
    assert_eq!(&r1.bytes[..], b"sentinel-range");
    let r2 = adapter
        .get_byte_range_validated("mem://a", range, None)
        .await
        .unwrap();
    assert_eq!(&r2.bytes[..], b"sentinel-validated");

    let arc_store = Arc::new(SentinelRangeStore(MemoryByteStore::new()));
    let r3 = arc_store.get_byte_range("mem://a", range).await.unwrap();
    assert_eq!(&r3.bytes[..], b"sentinel-range");
    let r4 = arc_store
        .get_byte_range_validated("mem://a", range, None)
        .await
        .unwrap();
    assert_eq!(&r4.bytes[..], b"sentinel-validated");
}
