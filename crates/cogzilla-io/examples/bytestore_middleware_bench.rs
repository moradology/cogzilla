//! Reproducible benchmark measuring inner request-count reduction, zero-copy slicing, and
//! wall-clock throughput on a custom `ByteStore` wrapped in composable middleware.
//!
//! Run with:
//! `cargo run --release -p cogzilla-io --example bytestore_middleware_bench`

use std::future::Future;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use bytes::Bytes;
use cogzilla_io::{
    ByteStore, ByteStoreExt, CoalesceConfig, DiskBlockCache, IoError, MaybeSend, MemoryByteStore,
    OriginLimiterPool, RangeResponse, UrlAllowlist,
};

/// Custom `ByteStore` simulating a remote object store with configurable per-request RTT.
#[derive(Clone)]
struct LatencyByteStore {
    inner: MemoryByteStore,
    rtt: Duration,
    requests: Arc<AtomicU64>,
    bytes_read: Arc<AtomicU64>,
}

impl LatencyByteStore {
    fn new(rtt: Duration) -> Self {
        Self {
            inner: MemoryByteStore::new(),
            rtt,
            requests: Arc::new(AtomicU64::new(0)),
            bytes_read: Arc::new(AtomicU64::new(0)),
        }
    }

    fn insert(&self, uri: &str, data: Bytes) {
        self.inner.insert(uri, data);
    }

    fn requests(&self) -> u64 {
        self.requests.load(Ordering::Relaxed)
    }

    fn bytes_read(&self) -> u64 {
        self.bytes_read.load(Ordering::Relaxed)
    }

    fn reset(&self) {
        self.requests.store(0, Ordering::Relaxed);
        self.bytes_read.store(0, Ordering::Relaxed);
    }
}

impl ByteStore for LatencyByteStore {
    fn get_range(
        &self,
        uri: &str,
        offset: u64,
        len: u64,
    ) -> impl Future<Output = Result<RangeResponse, IoError>> + MaybeSend {
        let this = self.clone();
        let uri_owned = uri.to_string();
        async move {
            this.requests.fetch_add(1, Ordering::Relaxed);
            if !this.rtt.is_zero() {
                tokio::time::sleep(this.rtt).await;
            }
            let resp = this.inner.get_range(&uri_owned, offset, len).await?;
            this.bytes_read
                .fetch_add(resp.bytes.len() as u64, Ordering::Relaxed);
            Ok(resp)
        }
    }

    fn get_suffix(
        &self,
        uri: &str,
        suffix_len: u64,
    ) -> impl Future<Output = Result<Option<RangeResponse>, IoError>> + MaybeSend {
        self.inner.get_suffix(uri, suffix_len)
    }

    fn get_size(
        &self,
        uri: &str,
    ) -> impl Future<Output = Result<Option<u64>, IoError>> + MaybeSend {
        self.inner.get_size(uri)
    }

    fn get_bytes_capped(
        &self,
        uri: &str,
        max_bytes: usize,
    ) -> impl Future<Output = Result<Bytes, IoError>> + MaybeSend {
        self.inner.get_bytes_capped(uri, max_bytes)
    }
}

async fn run_burst<S: ByteStore>(
    store: &S,
    uri: &str,
    tile_count: usize,
    tile_bytes: u64,
    gap_bytes: u64,
) -> (Duration, usize, bool) {
    let t0 = Instant::now();
    let mut handles = Vec::with_capacity(tile_count);
    for i in 0..tile_count {
        let s = store.clone();
        let u = uri.to_string();
        let offset = (i as u64) * (tile_bytes + gap_bytes);
        handles.push(tokio::spawn(async move {
            (offset, s.get_range(&u, offset, tile_bytes).await.unwrap())
        }));
    }
    let mut results = Vec::with_capacity(tile_count);
    let mut total_bytes = 0usize;
    for h in handles {
        let (off, resp) = h.await.unwrap();
        total_bytes += resp.bytes.len();
        results.push((off, resp.bytes));
    }
    let elapsed = t0.elapsed();
    results.sort_by_key(|(off, _)| *off);
    let base = results[0].1.as_ptr() as usize;
    let zero_copy_span = results
        .iter()
        .all(|(off, b)| b.as_ptr() as usize == base + *off as usize);
    (elapsed, total_bytes, zero_copy_span)
}

#[tokio::main]
async fn main() {
    let uri = "https://tiles.example.com/scene.tif";
    let tile_count = 32usize;
    let tile_bytes = 16 * 1024u64; // 16 KiB per tile
    let gap_bytes = 2 * 1024u64; // 2 KiB gap between tiles (well within 64 KiB threshold)
    let total_obj_bytes = (tile_count as u64) * (tile_bytes + gap_bytes) + 4096;
    let payload = Bytes::from(vec![0x42u8; total_obj_bytes as usize]);

    // Simulated 5ms RTT, capped to 8 concurrent connections (realistic browser/origin pool)
    let rtt = Duration::from_millis(5);
    let base = LatencyByteStore::new(rtt);
    base.insert(uri, payload);

    println!(
        "=== ByteStore Middleware Benchmark ({tile_count} concurrent {} KiB tiles, {} KiB gap, {}ms RTT) ===",
        tile_bytes / 1024,
        gap_bytes / 1024,
        rtt.as_millis()
    );

    // 1. Bare custom store (limited to 8 concurrent connections to simulate origin pool)
    let bare_limited = base.clone().with_limiter(OriginLimiterPool::new(4, 8));
    base.reset();
    let (d_bare, bytes_bare, _) =
        run_burst(&bare_limited, uri, tile_count, tile_bytes, gap_bytes).await;
    let reqs_bare = base.requests();
    let wire_bare = base.bytes_read();
    println!(
        "1. Bare + Limiter(8):           {:>3} inner reqs | {:>6.1} KiB wire | {:>7.2} ms | {:>8.1} MB/s",
        reqs_bare,
        wire_bare as f64 / 1024.0,
        d_bare.as_secs_f64() * 1000.0,
        (bytes_bare as f64 / (1024.0 * 1024.0)) / d_bare.as_secs_f64(),
    );

    // 2. CoalescedStore + LimitedStore
    let coalesced = base
        .clone()
        .with_limiter(OriginLimiterPool::new(4, 8))
        .with_coalescing(CoalesceConfig::fixed(Duration::from_millis(2)));
    base.reset();
    let (d_coal, bytes_coal, zero_copy) =
        run_burst(&coalesced, uri, tile_count, tile_bytes, gap_bytes).await;
    let reqs_coal = base.requests();
    let wire_coal = base.bytes_read();
    let reduction = 100.0 * (1.0 - (reqs_coal as f64 / reqs_bare as f64));
    println!(
        "2. Coalesced + Limiter(8):      {:>3} inner reqs ({:>5.1}% fewer) | {:>6.1} KiB wire | {:>7.2} ms | {:>8.1} MB/s | zero_copy={zero_copy}",
        reqs_coal,
        reduction,
        wire_coal as f64 / 1024.0,
        d_coal.as_secs_f64() * 1000.0,
        (bytes_coal as f64 / (1024.0 * 1024.0)) / d_coal.as_secs_f64(),
    );

    // 3. Full stack: Allowlist -> Cached -> DiskCached -> Coalesced -> Limited -> Custom
    let tmp_dir = std::env::temp_dir().join(format!("cogzilla_mw_bench_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    let disk_cache = DiskBlockCache::open(&tmp_dir, 32 * 1024 * 1024).unwrap();
    let full = base
        .clone()
        .with_limiter(OriginLimiterPool::new(4, 8))
        .with_coalescing(CoalesceConfig::fixed(Duration::from_millis(2)))
        .with_disk_cache(disk_cache)
        .with_cache(32 * 1024 * 1024)
        .with_allowlist(UrlAllowlist::new(
            vec!["https://tiles.example.com/".into()],
            false,
        ));

    // Cold wave
    base.reset();
    let (d_cold, bytes_cold, zc_cold) =
        run_burst(&full, uri, tile_count, tile_bytes, gap_bytes).await;
    let reqs_cold = base.requests();
    println!(
        "3a. Full Stack (cold):          {:>3} inner reqs ({:>5.1}% fewer) | {:>6.1} KiB wire | {:>7.2} ms | {:>8.1} MB/s | zero_copy={zc_cold}",
        reqs_cold,
        100.0 * (1.0 - (reqs_cold as f64 / reqs_bare as f64)),
        base.bytes_read() as f64 / 1024.0,
        d_cold.as_secs_f64() * 1000.0,
        (bytes_cold as f64 / (1024.0 * 1024.0)) / d_cold.as_secs_f64(),
    );

    // Warm wave (RAM cache hit)
    base.reset();
    let (d_warm, bytes_warm, _) = run_burst(&full, uri, tile_count, tile_bytes, gap_bytes).await;
    let reqs_warm = base.requests();
    println!(
        "3b. Full Stack (warm RAM hit):  {:>3} inner reqs (100.0% fewer) | {:>6.1} KiB wire | {:>7.2} ms | {:>8.1} MB/s",
        reqs_warm,
        base.bytes_read() as f64 / 1024.0,
        d_warm.as_secs_f64() * 1000.0,
        (bytes_warm as f64 / (1024.0 * 1024.0)) / d_warm.as_secs_f64(),
    );

    // Disk wave (flush disk, clear RAM, re-read)
    full.inner().inner().flush();
    full.inner().clear();
    base.reset();
    let (d_disk, bytes_disk, _) = run_burst(&full, uri, tile_count, tile_bytes, gap_bytes).await;
    let reqs_disk = base.requests();
    println!(
        "3c. Full Stack (warm disk hit): {:>3} inner reqs (100.0% fewer) | {:>6.1} KiB wire | {:>7.2} ms | {:>8.1} MB/s",
        reqs_disk,
        base.bytes_read() as f64 / 1024.0,
        d_disk.as_secs_f64() * 1000.0,
        (bytes_disk as f64 / (1024.0 * 1024.0)) / d_disk.as_secs_f64(),
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
