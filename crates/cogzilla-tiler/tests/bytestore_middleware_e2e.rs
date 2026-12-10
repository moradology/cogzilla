//! End-to-end integration test proving that a user-defined custom `ByteStore` (which does NOT
//! implement `CogBlockStore`) composed with `ByteStore` middleware plugs directly into
//! `TilerContext` and `CogReader`.

#![cfg(feature = "native-io")]

use std::future::Future;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use bytes::Bytes;
use cogzilla_io::{
    ByteStore, ByteStoreExt, CoalesceConfig, DiskBlockCache, IoError, MaybeSend, MemoryByteStore,
    OriginLimiterPool, RangeResponse, UrlAllowlist,
};
use cogzilla_proj::CrsModel;
use cogzilla_tiler::{CogReader, DatasetReader, PointOpts, ReadOpts, TilerContext};
use cogzilla_tms::GeoBox;

static NEXT_TMP_ID: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let id = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("cogzilla_tiler_mw_{prefix}_{pid}_{id}"));
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// Minimal custom `ByteStore` implementing ONLY the 4 required `ByteStore` methods
/// (and NOT implementing `CogBlockStore`).
#[derive(Debug, Clone)]
struct CustomUserStore {
    backing: MemoryByteStore,
}

impl CustomUserStore {
    fn new() -> Self {
        Self {
            backing: MemoryByteStore::new(),
        }
    }

    fn insert(&self, uri: impl Into<String>, bytes: impl Into<Bytes>) {
        self.backing.insert(uri, bytes);
    }

    fn requests(&self) -> u64 {
        self.backing.requests()
    }
}

impl ByteStore for CustomUserStore {
    fn get_range(
        &self,
        uri: &str,
        offset: u64,
        len: u64,
    ) -> impl Future<Output = Result<RangeResponse, IoError>> + MaybeSend {
        self.backing.get_range(uri, offset, len)
    }

    fn get_suffix(
        &self,
        uri: &str,
        suffix_len: u64,
    ) -> impl Future<Output = Result<Option<RangeResponse>, IoError>> + MaybeSend {
        self.backing.get_suffix(uri, suffix_len)
    }

    fn get_size(
        &self,
        uri: &str,
    ) -> impl Future<Output = Result<Option<u64>, IoError>> + MaybeSend {
        self.backing.get_size(uri)
    }

    fn get_bytes_capped(
        &self,
        uri: &str,
        max_bytes: usize,
    ) -> impl Future<Output = Result<Bytes, IoError>> + MaybeSend {
        self.backing.get_bytes_capped(uri, max_bytes)
    }
}

#[tokio::test]
async fn cog_reader_runs_over_composed_custom_bytestore_without_cogblockstore_impl() {
    let bounds = [-10.0, 40.0, -9.0, 41.0];
    let cog_bytes = cogzilla_tiff::fixture::GeoTiffBuilder::new(64, 64)
        .bounds(bounds)
        .build_f32_fn(1, |_b, x, y| (x as f32) * 1.0 + (y as f32) * 2.0 + 10.0);

    let custom = CustomUserStore::new();
    let allowed_uri = "custom://my-bucket/cogs/gradient.tif";
    let forbidden_uri = "custom://other-bucket/secret.tif";
    custom.insert(allowed_uri, cog_bytes.clone());
    custom.insert(forbidden_uri, cog_bytes);

    let disk_dir = TempDir::new("e2e");
    let disk_cache =
        DiskBlockCache::open(&disk_dir.path, 8 * 1024 * 1024).expect("open disk cache");

    let stacked = custom
        .clone()
        .with_limiter(OriginLimiterPool::new(2, 8))
        .with_coalescing(CoalesceConfig::fixed(Duration::from_millis(2)))
        .with_disk_cache(disk_cache)
        .with_cache(16 * 1024 * 1024)
        .with_allowlist(UrlAllowlist::new(
            vec!["custom://my-bucket/cogs/".into()],
            false,
        ));

    let ctx = Arc::new(TilerContext::new(stacked, 4 * 1024 * 1024));

    // 1. Forbidden URI is rejected before hitting the custom store.
    let err = CogReader::open(Arc::clone(&ctx), forbidden_uri)
        .await
        .expect_err("forbidden URI must be rejected by AllowlistStore");
    assert!(
        format!("{err}").contains("allowlist") || format!("{err:?}").contains("Forbidden"),
        "expected Forbidden error, got {err:?}"
    );
    assert_eq!(custom.requests(), 0, "forbidden open must not hit custom store");

    // 2. Allowed URI opens and reads cleanly through CogReader + DatasetReader.
    let reader = CogReader::open(Arc::clone(&ctx), allowed_uri)
        .await
        .expect("CogReader::open over composed custom ByteStore");
    let info = reader.info();
    assert_eq!(info.width, 64);
    assert_eq!(info.height, 64);
    assert_eq!(info.band_count, 1);

    let geobox = GeoBox::from_bbox(info.bounds_wgs84, CrsModel::Geographic, 32, 32)
        .expect("valid GeoBox");
    let raster = reader
        .read(&geobox, &ReadOpts::default())
        .await
        .expect("CogReader::read");
    assert_eq!(raster.width(), 32);
    assert_eq!(raster.height(), 32);
    let plane1 = raster.band_to_f32(0).expect("band 0");
    assert!(plane1.iter().any(|&v| v > 10.0));

    let pt = reader
        .point(-9.5, 40.5, &PointOpts::default())
        .await
        .expect("CogReader::point");
    assert_eq!(pt.values.len(), 1);
    assert!(pt.values[0].is_some_and(|v| v > 10.0));

    let reqs_after_first = custom.requests();
    assert!(reqs_after_first > 0);

    // 3. Re-opening and re-reading via a fresh TilerContext sharing the SAME middleware stack
    //    hits CachedStore with 0 additional requests to the underlying CustomUserStore!
    let fresh_ctx = Arc::new(TilerContext::new(ctx.store.clone(), 4 * 1024 * 1024));
    let reader2 = CogReader::open(Arc::clone(&fresh_ctx), allowed_uri)
        .await
        .expect("second open");
    let raster2 = reader2
        .read(&geobox, &ReadOpts::default())
        .await
        .expect("second read");
    let plane2 = raster2.band_to_f32(0).expect("band 0");
    assert_eq!(plane2, plane1);
    assert_eq!(
        custom.requests(),
        reqs_after_first,
        "warm CachedStore must serve repeated open+read with 0 additional inner requests"
    );
}
