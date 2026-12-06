use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use bytes::Bytes;
use cogzilla_io::{ByteStore, IoError, MemoryByteStore, RangeResponse};

use super::*;

#[derive(Clone)]
struct CountingStore {
    inner: MemoryByteStore,
    get_bytes_calls: Arc<AtomicUsize>,
}

impl ByteStore for CountingStore {
    async fn get_range(
        &self,
        uri: &str,
        offset: u64,
        length: u64,
    ) -> Result<RangeResponse, IoError> {
        self.inner.get_range(uri, offset, length).await
    }

    async fn get_suffix(
        &self,
        uri: &str,
        suffix_len: u64,
    ) -> Result<Option<RangeResponse>, IoError> {
        self.inner.get_suffix(uri, suffix_len).await
    }

    async fn get_size(&self, uri: &str) -> Result<Option<u64>, IoError> {
        self.inner.get_size(uri).await
    }

    async fn get_bytes_capped(&self, uri: &str, max_bytes: usize) -> Result<Bytes, IoError> {
        self.get_bytes_calls.fetch_add(1, Ordering::Relaxed);
        self.inner.get_bytes_capped(uri, max_bytes).await
    }
}

impl CogBlockStore for CountingStore {}

const SAMPLE_RPB: &str = r#"
satId = "WV02";
SpecId = "RPC00B";
BEGIN_GROUP = IMAGE
    errBias = 1.2;
    errRand = 0.4;
    lineOffset = 500.0;
    sampOffset = 500.0;
    latOffset = 37.75;
    longOffset = -122.25;
    heightOffset = 100.0;
    lineScale = 500.0;
    sampScale = 500.0;
    latScale = 0.05;
    longScale = 0.05;
    heightScale = 500.0;
    lineNumCoef = (0, 0, -1, 0.02, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    lineDenCoef = (1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    sampNumCoef = (0, 1, 0, 0.05, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    sampDenCoef = (1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
END_GROUP = IMAGE
END;
"#;

#[tokio::test]
async fn rpb_sidecar_cache_avoids_repeat_fetches_and_clears_cleanly() {
    let calls = Arc::new(AtomicUsize::new(0));
    let inner = MemoryByteStore::new();
    let href = "mem://scene/item.RPB";
    inner.insert(href, SAMPLE_RPB.as_bytes());
    let store = CountingStore {
        inner,
        get_bytes_calls: Arc::clone(&calls),
    };
    let ctx = TilerContext::new(store, 1024 * 1024);

    let first = load_rpb_sidecar_cached(&ctx, href)
        .await
        .expect("valid RPB sidecar");
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    assert_eq!(ctx.catalog_caches.rpb_cache.len(), 1);

    // Repeat requests hit rpb_cache with zero additional store fetches.
    for _ in 0..5 {
        let hit = load_rpb_sidecar_cached(&ctx, href)
            .await
            .expect("cached RPB sidecar");
        assert!(Arc::ptr_eq(&first, &hit));
    }
    assert_eq!(calls.load(Ordering::Relaxed), 1);

    // Clearing catalog_caches evicts the cached RPB and forces a fresh fetch.
    ctx.catalog_caches.clear();
    assert!(ctx.catalog_caches.rpb_cache.is_empty());

    let reloaded = load_rpb_sidecar_cached(&ctx, href)
        .await
        .expect("reloaded RPB sidecar");
    assert_eq!(calls.load(Ordering::Relaxed), 2);
    assert_eq!(*first, *reloaded);
}
