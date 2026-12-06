use std::collections::HashSet;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::UNIX_EPOCH;

use bytes::Bytes;
use dashmap::DashMap;
use parking_lot::Mutex;
use sha2::{Digest, Sha256};

use crate::budget::{ByteBudget, EvictTarget};

const MAGIC: [u8; 4] = *b"CGZ1";
const HEADER_LEN: usize = 8;
const WRITE_QUEUE_CAP: usize = 256;
const KEY_LOCK_STRIPES: usize = 64;

static GLOBAL_TMP_SEQ: AtomicU64 = AtomicU64::new(1);
static INSTANCE_ID_SEQ: AtomicU64 = AtomicU64::new(1);

fn live_instances() -> &'static Mutex<HashSet<u64>> {
    static LIVE: OnceLock<Mutex<HashSet<u64>>> = OnceLock::new();
    LIVE.get_or_init(|| Mutex::new(HashSet::new()))
}

struct TempFileGuard {
    path: PathBuf,
    committed: bool,
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if !self.committed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

/// Returns `true` when `fname` is a `.tmp.<pid>.<inst>.<seq>` temp belonging to a currently
/// live [`DiskBlockCache`] instance in this process (so a sibling `open()` must not unlink it).
fn is_live_sibling_temp(fname: &str) -> bool {
    let Some((_, tail)) = fname.split_once(".tmp.") else {
        return false;
    };
    let mut parts = tail.split('.');
    let Some(pid) = parts.next().and_then(|s| s.parse::<u32>().ok()) else {
        return false;
    };
    if pid != std::process::id() {
        return false;
    }
    let Some(inst) = parts.next().and_then(|s| s.parse::<u64>().ok()) else {
        return false;
    };
    // Require the third `<seq>` component so legacy `.tmp.<pid>.<seq>` crash files are still swept.
    if parts.next().and_then(|s| s.parse::<u64>().ok()).is_none() {
        return false;
    }
    live_instances().lock().contains(&inst)
}

struct DiskEntry {
    bytes: u32,
    generation: u32,
    last_used: AtomicU64,
}

struct WriteJob {
    key: [u8; 16],
    data: Bytes,
    epoch: u64,
}

enum WriterMsg {
    Write(WriteJob),
    Flush(std::sync::mpsc::SyncSender<()>),
}

/// Snapshot of tier-2 disk cache counters for `/stats` observability.
#[derive(Debug, Clone, Copy, Default)]
pub struct DiskCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub bytes_used: u64,
    pub max_bytes: u64,
    pub evictions: u64,
    pub write_errors: u64,
    pub read_errors: u64,
}

/// Persistent, crash-safe, fail-open tier-2 cache storing raw compressed COG blocks on local disk.
///
/// - Keyed by deterministic `SHA-256(uri, ifd_idx, tile_idx)` so cached blocks survive restarts.
/// - Files are written atomically (`tmp` + `rename`) with an 8-byte `[CGZ1 | crc32]` header by a
///   bounded background writer thread so tile responses never wait on disk I/O.
/// - Corrupted or unreadable entries are deleted and treated as misses (fail-open).
/// - LRU eviction enforces `max_bytes`.
pub struct DiskBlockCache {
    dir: PathBuf,
    instance_id: u64,
    entries: DashMap<[u8; 16], DiskEntry, ahash::RandomState>,
    /// Striped same-key write/remove lock serializing `rename + index insert` against
    /// `index remove + unlink` without touching the warm `lookup_path` read path (#1667).
    key_locks: Box<[Mutex<()>; KEY_LOCK_STRIPES]>,
    /// Serializes `clear()` (write lock) against `write_sync` publication (read lock) so a
    /// pre-clear write can never publish after `clear()` returns (#1667). Zero cost on warm reads.
    publish_lock: parking_lot::RwLock<()>,
    entry_gen_seq: AtomicU64,
    budget: ByteBudget,
    clear_epoch: AtomicU64,
    tx: std::sync::mpsc::SyncSender<WriterMsg>,
    pub hits: AtomicU64,
    pub misses: AtomicU64,
    pub evictions: AtomicU64,
    pub write_errors: AtomicU64,
    pub read_errors: AtomicU64,
}

impl Drop for DiskBlockCache {
    fn drop(&mut self) {
        live_instances().lock().remove(&self.instance_id);
    }
}

impl std::fmt::Debug for DiskBlockCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DiskBlockCache")
            .field("dir", &self.dir)
            .field("entries", &self.entries.len())
            .field("current_bytes", &self.budget.current_bytes())
            .field("max_bytes", &self.budget.max_bytes())
            .field("hits", &self.hits.load(Ordering::Relaxed))
            .field("misses", &self.misses.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

impl DiskBlockCache {
    /// Open (or create) a persistent compressed-block cache in `dir` capped at `max_bytes`.
    /// Scans existing `*.cgz` files so restarts immediately reuse previously cached blocks.
    ///
    /// **Single-owner invariant:** `dir` must be owned by one live `DiskBlockCache` instance at a
    /// time (share the returned `Arc<DiskBlockCache>` across tasks/threads rather than opening
    /// multiple independent handles or processes against the same directory).
    pub fn open(dir: impl AsRef<Path>, max_bytes: u64) -> std::io::Result<Arc<Self>> {
        let dir = dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir)?;

        let (tx, rx) = std::sync::mpsc::sync_channel::<WriterMsg>(WRITE_QUEUE_CAP);
        let instance_id = INSTANCE_ID_SEQ.fetch_add(1, Ordering::Relaxed);
        live_instances().lock().insert(instance_id);
        let key_locks: Box<[Mutex<()>; KEY_LOCK_STRIPES]> =
            Box::new(std::array::from_fn(|_| Mutex::new(())));
        let cache = Arc::new(Self {
            dir: dir.clone(),
            instance_id,
            entries: DashMap::with_hasher(ahash::RandomState::new()),
            key_locks,
            publish_lock: parking_lot::RwLock::new(()),
            entry_gen_seq: AtomicU64::new(1),
            budget: ByteBudget::new(max_bytes.max(1)),
            clear_epoch: AtomicU64::new(0),
            tx,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
            write_errors: AtomicU64::new(0),
            read_errors: AtomicU64::new(0),
        });

        cache.scan_existing();
        cache.budget.evict_to_budget(&*cache);

        // Dedicated background writer thread so disk flushes never block Tokio workers or responses.
        let writer_cache = Arc::downgrade(&cache);
        std::thread::Builder::new()
            .name("cogzilla-disk-cache".into())
            .spawn(move || {
                while let Ok(msg) = rx.recv() {
                    match msg {
                        WriterMsg::Write(job) => {
                            let Some(c) = writer_cache.upgrade() else {
                                break;
                            };
                            if job.epoch != c.clear_epoch.load(Ordering::Acquire) {
                                continue;
                            }
                            c.write_sync(job.key, &job.data, Some(job.epoch));
                        }
                        WriterMsg::Flush(ack) => {
                            let _ = ack.send(());
                        }
                    }
                }
            })?;

        Ok(cache)
    }

    #[inline]
    pub fn key_bytes(uri: &str, ifd_idx: u16, tile_idx: u32) -> [u8; 16] {
        let mut h = Sha256::new();
        h.update(uri.as_bytes());
        h.update(b"\0");
        h.update(ifd_idx.to_le_bytes());
        h.update(tile_idx.to_le_bytes());
        let digest = h.finalize();
        let mut out = [0u8; 16];
        out.copy_from_slice(&digest[..16]);
        out
    }

    pub fn key_hex(uri: &str, ifd_idx: u16, tile_idx: u32) -> String {
        hex::encode(Self::key_bytes(uri, ifd_idx, tile_idx))
    }

    fn entry_path(&self, key: [u8; 16]) -> PathBuf {
        let key_hex = hex::encode(key);
        self.dir.join(&key_hex[..2]).join(format!("{key_hex}.cgz"))
    }

    #[inline(always)]
    fn key_lock(&self, key: &[u8; 16]) -> parking_lot::MutexGuard<'_, ()> {
        self.key_locks[(key[0] as usize) & (KEY_LOCK_STRIPES - 1)].lock()
    }

    #[inline(always)]
    fn tick(&self) -> u64 {
        self.budget.touch()
    }

    fn scan_existing(&self) {
        let Ok(top) = fs::read_dir(&self.dir) else {
            return;
        };
        let mut found: Vec<(u64, [u8; 16], u32)> = Vec::new();
        for sub in top.flatten() {
            let sub_path = sub.path();
            if !sub_path.is_dir() {
                continue;
            }
            let Ok(files) = fs::read_dir(&sub_path) else {
                continue;
            };
            for entry in files.flatten() {
                let p = entry.path();
                let Some(fname) = p.file_name().and_then(|s| s.to_str()) else {
                    continue;
                };
                if fname.contains(".tmp.") {
                    if !is_live_sibling_temp(fname) {
                        let _ = fs::remove_file(&p);
                    }
                    continue;
                }
                let Some(key_hex) = fname.strip_suffix(".cgz") else {
                    continue;
                };
                if key_hex.len() != 32 {
                    continue;
                }
                let mut key = [0u8; 16];
                if hex::decode_to_slice(key_hex, &mut key).is_err() {
                    continue;
                }
                if let Ok(meta) = entry.metadata() {
                    let sz = meta.len();
                    let Ok(sz_u32) = u32::try_from(sz) else {
                        let _ = fs::remove_file(&p);
                        continue;
                    };
                    let mtime = meta
                        .modified()
                        .ok()
                        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                        .map(|d| d.as_secs())
                        .unwrap_or(0);
                    found.push((mtime, key, sz_u32));
                }
            }
        }
        // Assign monotonically increasing logical stamps in mtime order so LRU survives restart
        found.sort_unstable_by_key(|(mtime, _, _)| *mtime);
        let mut total = 0u64;
        for (_, key, sz_u32) in found {
            let stamp = self.tick();
            let generation = (self.entry_gen_seq.fetch_add(1, Ordering::Relaxed) as u32).max(1);
            self.entries.insert(
                key,
                DiskEntry {
                    bytes: sz_u32,
                    generation,
                    last_used: AtomicU64::new(stamp),
                },
            );
            total = total.saturating_add(u64::from(sz_u32));
        }
        self.budget.add(total);
    }

    /// Fast synchronous in-memory index check. Returns `Some((key, path))` if the block is
    /// present in the disk cache index, or increments `misses` and returns `None` immediately
    /// without touching the filesystem or Tokio's blocking pool.
    #[inline]
    pub fn lookup_path(&self, uri: &str, ifd_idx: u16, tile_idx: u32) -> Option<([u8; 16], PathBuf)> {
        let key = Self::key_bytes(uri, ifd_idx, tile_idx);
        let Some(entry) = self.entries.get(&key) else {
            self.misses.fetch_add(1, Ordering::Relaxed);
            return None;
        };
        self.budget.touch_hit(&entry.last_used);
        Some((key, self.entry_path(key)))
    }

    /// Synchronous read + CRC32 verification for a pre-looked-up disk entry (call from
    /// `spawn_blocking` on async paths). Zero-copy slice into the read `Vec<u8>`.
    pub fn read_verified_sync(&self, key: [u8; 16], path: &Path) -> Option<Bytes> {
        self.read_verified_with_gen(key, path).map(|(bytes, _)| bytes)
    }

    pub(crate) fn read_verified_with_gen(&self, key: [u8; 16], path: &Path) -> Option<(Bytes, u32)> {
        let Some(generation) = self.entries.get(&key).map(|e| e.generation) else {
            self.misses.fetch_add(1, Ordering::Relaxed);
            return None;
        };
        let raw = match fs::read(path) {
            Ok(b) => b,
            Err(e) => {
                if e.kind() != std::io::ErrorKind::NotFound {
                    self.read_errors.fetch_add(1, Ordering::Relaxed);
                }
                // Conditionally prune only if the entry generation still matches what we observed,
                // so a stale read can never unlink a freshly repaired replacement (#1667).
                self.remove_entry_if_gen(key, generation);
                self.misses.fetch_add(1, Ordering::Relaxed);
                return None;
            }
        };

        if raw.len() < HEADER_LEN || raw[..4] != MAGIC {
            self.read_errors.fetch_add(1, Ordering::Relaxed);
            self.remove_entry_if_gen(key, generation);
            self.misses.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let expected_crc = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
        if crc32fast::hash(&raw[HEADER_LEN..]) != expected_crc {
            self.read_errors.fetch_add(1, Ordering::Relaxed);
            self.remove_entry_if_gen(key, generation);
            self.misses.fetch_add(1, Ordering::Relaxed);
            return None;
        }

        self.hits.fetch_add(1, Ordering::Relaxed);
        Some((Bytes::from(raw).slice(HEADER_LEN..), generation))
    }

    /// Remove all cached block files on disk and clear the in-memory index.
    pub fn clear(&self) {
        // Hold `publish_lock.write()` while bumping `clear_epoch` and removing indexed entries so
        // no pre-clear `write_sync` can pass `stale()` and publish after `clear()` returns (#1667).
        let _pub_guard = self.publish_lock.write();
        self.clear_epoch.fetch_add(1, Ordering::AcqRel);
        let keys: Vec<[u8; 16]> = self.entries.iter().map(|e| *e.key()).collect();
        for key in keys {
            self.remove_entry(key);
        }
    }

    /// Synchronous read + CRC32 verification (call from `spawn_blocking` on async paths).
    /// Returns `Some(compressed_bytes)` on a valid hit, or `None` on miss/corruption.
    pub fn get_sync(&self, uri: &str, ifd_idx: u16, tile_idx: u32) -> Option<Bytes> {
        let (key, path) = self.lookup_path(uri, ifd_idx, tile_idx)?;
        self.read_verified_sync(key, &path)
    }

    /// Async wrapper: checks the in-memory index synchronously first (zero blocking-pool hops on
    /// misses), and only dispatches to `spawn_blocking` when a cached file actually exists.
    pub async fn get(self: &Arc<Self>, uri: &str, ifd_idx: u16, tile_idx: u32) -> Option<Bytes> {
        self.get_with_gen(uri, ifd_idx, tile_idx).await.map(|(bytes, _)| bytes)
    }

    pub(crate) async fn get_with_gen(
        self: &Arc<Self>, uri: &str, ifd_idx: u16, tile_idx: u32,
    ) -> Option<(Bytes, u32)> {
        let (key, path) = self.lookup_path(uri, ifd_idx, tile_idx)?;
        let c = self.clone();
        tokio::task::spawn_blocking(move || c.read_verified_with_gen(key, &path))
            .await
            .ok()
            .flatten()
    }

    /// Remove a stale or undecodable entry from the in-memory index and on-disk directory
    /// so a subsequent remote refetch can overwrite it cleanly.
    pub fn invalidate(&self, key: [u8; 16]) {
        self.remove_entry(key);
    }

    /// Queue a non-blocking background write of raw compressed block bytes.
    /// Never blocks or fails the caller; drops and increments `write_errors` if queue is full.
    pub fn put_async(&self, uri: &str, ifd_idx: u16, tile_idx: u32, data: Bytes) {
        if (data.len() + HEADER_LEN) as u64 > self.budget.max_bytes()
            || data.len() + HEADER_LEN > u32::MAX as usize
        {
            return;
        }
        let key = Self::key_bytes(uri, ifd_idx, tile_idx);
        if self.entries.contains_key(&key) {
            return;
        }
        let epoch = self.clear_epoch.load(Ordering::Acquire);
        if self.tx.try_send(WriterMsg::Write(WriteJob { key, data, epoch })).is_err() {
            self.write_errors.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Block until all previously queued [`Self::put_async`] writes have been flushed to disk.
    ///
    /// Embedders should call this during graceful shutdown so recently cached blocks are
    /// persisted cleanly before process exit. Returns immediately if the writer thread has exited.
    pub fn flush(&self) {
        let (ack_tx, ack_rx) = std::sync::mpsc::sync_channel::<()>(1);
        if self.tx.send(WriterMsg::Flush(ack_tx)).is_ok() {
            let _ = ack_rx.recv();
        }
    }

    /// Synchronous atomic write (also used directly in unit tests).
    pub fn put_sync(&self, uri: &str, ifd_idx: u16, tile_idx: u32, data: &[u8]) {
        if (data.len() + HEADER_LEN) as u64 > self.budget.max_bytes()
            || data.len() + HEADER_LEN > u32::MAX as usize
        {
            return;
        }
        let key = Self::key_bytes(uri, ifd_idx, tile_idx);
        self.write_sync(key, data, None);
    }

    fn write_sync(&self, key: [u8; 16], data: &[u8], expected_epoch: Option<u64>) {
        let stale = || expected_epoch.is_some_and(|e| e != self.clear_epoch.load(Ordering::Acquire));
        if stale() {
            return;
        }
        let path = self.entry_path(key);
        if let Some(parent) = path.parent()
            && fs::create_dir_all(parent).is_err() {
                self.write_errors.fetch_add(1, Ordering::Relaxed);
                return;
            }
        // Exclusive creation: arm `TempFileGuard` ONLY *after* `create_new(true)` succeeds so an
        // `AlreadyExists` error can never unlink a pre-existing file (#1667).
        let (mut f, tmp_path) = {
            let mut created = None;
            for _ in 0..8 {
                let seq = GLOBAL_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
                let cand = path.with_extension(format!(
                    "cgz.tmp.{}.{}.{seq}",
                    std::process::id(),
                    self.instance_id
                ));
                match fs::OpenOptions::new().write(true).create_new(true).open(&cand) {
                    Ok(file) => {
                        created = Some((file, cand));
                        break;
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                    Err(_) => break,
                }
            }
            let Some(pair) = created else {
                self.write_errors.fetch_add(1, Ordering::Relaxed);
                return;
            };
            pair
        };
        let mut tmp_guard = TempFileGuard {
            path: tmp_path.clone(),
            committed: false,
        };

        let crc = crc32fast::hash(data);
        let write_body_res = (|| -> std::io::Result<()> {
            f.write_all(&MAGIC)?;
            f.write_all(&crc.to_le_bytes())?;
            f.write_all(data)?;
            f.flush()?;
            Ok(())
        })();
        drop(f);

        if write_body_res.is_err() {
            self.write_errors.fetch_add(1, Ordering::Relaxed);
            return;
        }

        // Lock order: `publish_lock.read()` -> `key_lock(&key)` -> `entries` (matches `clear()`).
        // Serializes same-key rename + index publication against both `clear()` and `remove_entry`.
        let now_after_publish = {
            let _pub_guard = self.publish_lock.read();
            let _kguard = self.key_lock(&key);
            if stale() {
                return;
            }
            if fs::rename(&tmp_path, &path).is_err() {
                self.write_errors.fetch_add(1, Ordering::Relaxed);
                return;
            }
            tmp_guard.committed = true;

            let Ok(new_sz_u32) = u32::try_from(HEADER_LEN + data.len()) else {
                return;
            };
            let new_sz = u64::from(new_sz_u32);
            let generation = (self.entry_gen_seq.fetch_add(1, Ordering::Relaxed) as u32).max(1);
            let mut now = self.budget.add(new_sz);
            let old_sz = self
                .entries
                .insert(
                    key,
                    DiskEntry {
                        bytes: new_sz_u32,
                        generation,
                        last_used: AtomicU64::new(self.tick()),
                    },
                )
                .map(|e| u64::from(e.bytes))
                .unwrap_or(0);
            if old_sz > 0 {
                now = self.budget.sub(old_sz);
            }
            now
        };

        if now_after_publish > self.budget.max_bytes() {
            self.budget.evict_to_budget(self);
        }
    }

    fn remove_entry(&self, key: [u8; 16]) {
        let _kguard = self.key_lock(&key);
        if let Some((_, entry)) = self.entries.remove(&key) {
            let _ = fs::remove_file(self.entry_path(key));
            self.budget.sub(u64::from(entry.bytes));
        }
    }

    pub(crate) fn remove_entry_if_gen(&self, key: [u8; 16], expected_gen: u32) {
        let _kguard = self.key_lock(&key);
        if let Some((_, entry)) = self
            .entries
            .remove_if(&key, |_, e| e.generation == expected_gen)
        {
            let _ = fs::remove_file(self.entry_path(key));
            self.budget.sub(u64::from(entry.bytes));
        }
    }

    /// Number of entries currently indexed in the disk cache.
    pub fn entry_count(&self) -> usize {
        self.entries.len()
    }

    pub fn stats(&self) -> DiskCacheStats {
        DiskCacheStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            bytes_used: self.budget.current_bytes(),
            max_bytes: self.budget.max_bytes(),
            evictions: self.evictions.load(Ordering::Relaxed),
            write_errors: self.write_errors.load(Ordering::Relaxed),
            read_errors: self.read_errors.load(Ordering::Relaxed),
        }
    }
}

impl EvictTarget for DiskBlockCache {
    type Key = [u8; 16];

    fn candidates(&self) -> Vec<(u64, [u8; 16])> {
        self.entries
            .iter()
            .map(|e| (e.value().last_used.load(Ordering::Relaxed), *e.key()))
            .collect()
    }

    fn remove_if_cold(&self, key: &[u8; 16], expected_stamp: u64) -> Option<u64> {
        let _kguard = self.key_lock(key);
        let (_, entry) = self
            .entries
            .remove_if(key, |_, e| e.last_used.load(Ordering::Relaxed) == expected_stamp)?;
        let _ = fs::remove_file(self.entry_path(*key));
        self.evictions.fetch_add(1, Ordering::Relaxed);
        Some(u64::from(entry.bytes))
    }

    fn remove_now(&self, key: &[u8; 16]) -> Option<u64> {
        let _kguard = self.key_lock(key);
        let (_, entry) = self.entries.remove(key)?;
        let _ = fs::remove_file(self.entry_path(*key));
        self.evictions.fetch_add(1, Ordering::Relaxed);
        Some(u64::from(entry.bytes))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disk_entry_is_compact_without_heap_pathbuf() {
        assert_eq!(std::mem::size_of::<DiskEntry>(), 16);
    }

    fn temp_dir(name: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "cogzilla_disk_cache_{name}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&p);
        p
    }

    #[test]
    fn persists_across_restart_and_detects_corruption() {
        let dir = temp_dir("persist");
        {
            let c = DiskBlockCache::open(&dir, 64 * 1024).unwrap();
            c.put_sync("s3://bucket/a.tif", 0, 7, b"compressed-tile-payload");
            assert_eq!(
                c.get_sync("s3://bucket/a.tif", 0, 7).unwrap().as_ref(),
                b"compressed-tile-payload"
            );
        }
        // Reopen from disk: must hit immediately!
        let c2 = DiskBlockCache::open(&dir, 64 * 1024).unwrap();
        assert_eq!(
            c2.get_sync("s3://bucket/a.tif", 0, 7).unwrap().as_ref(),
            b"compressed-tile-payload"
        );
        assert_eq!(c2.stats().hits, 1);

        // Corrupt a byte on disk: must detect CRC mismatch, delete entry, and fail-open as miss!
        let key = DiskBlockCache::key_bytes("s3://bucket/a.tif", 0, 7);
        let p = c2.entry_path(key);
        let mut raw = fs::read(&p).unwrap();
        raw[HEADER_LEN] ^= 0xFF;
        fs::write(&p, raw).unwrap();

        assert!(c2.get_sync("s3://bucket/a.tif", 0, 7).is_none());
        assert_eq!(c2.stats().read_errors, 1);
        assert!(!p.exists(), "corrupted file should have been deleted");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn lru_eviction_enforces_byte_cap() {
        let dir = temp_dir("evict");
        // Each entry is 8 + 100 = 108 bytes; cap = 450 bytes (~4 entries)
        let c = DiskBlockCache::open(&dir, 450).unwrap();
        let payload = vec![7u8; 100];
        for i in 0..10u32 {
            c.put_sync("s3://bucket/b.tif", 0, i, &payload);
        }
        let st = c.stats();
        assert!(st.bytes_used <= 450, "bytes_used={} > 450", st.bytes_used);
        assert!(st.evictions >= 6, "expected >= 6 evictions, got {}", st.evictions);
        // Most recent entries must survive
        assert!(c.get_sync("s3://bucket/b.tif", 0, 9).is_some());
        // Audit #66 #8: clear() removes all disk files and resets bytes_used
        c.clear();
        assert_eq!(c.stats().bytes_used, 0);
        assert!(c.get_sync("s3://bucket/b.tif", 0, 9).is_none());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn clear_epoch_drops_stale_queued_writes_and_keeps_accounting_consistent() {
        let dir = temp_dir("clear_epoch");
        let c = DiskBlockCache::open(&dir, 64 * 1024).unwrap();
        let payload = Bytes::from(vec![42u8; 256]);
        for i in 0..32u32 {
            c.put_async("s3://bucket/stale.tif", 0, i, payload.clone());
        }
        c.clear();
        // Give the background writer thread time to drain any queued pre-clear jobs.
        std::thread::sleep(std::time::Duration::from_millis(50));
        // A post-clear write must still be accounted for accurately.
        c.put_sync("s3://bucket/fresh.tif", 0, 0, b"fresh-v2");
        assert_eq!(
            c.get_sync("s3://bucket/fresh.tif", 0, 0).unwrap().as_ref(),
            b"fresh-v2"
        );
        assert_eq!(c.stats().bytes_used, (HEADER_LEN + 8) as u64);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn flush_drains_queued_async_writes_to_disk() {
        let dir = temp_dir("flush");
        let c = DiskBlockCache::open(&dir, 256 * 1024).unwrap();
        for i in 0..16u32 {
            let payload = Bytes::from(format!("block-payload-{i:02}").into_bytes());
            c.put_async("s3://bucket/flushed.tif", 0, i, payload);
        }
        c.flush();

        for i in 0..16u32 {
            let key = DiskBlockCache::key_bytes("s3://bucket/flushed.tif", 0, i);
            let path = c.entry_path(key);
            assert!(path.exists(), "expected flushed file for tile {i} at {path:?}");
            let expected = format!("block-payload-{i:02}");
            assert_eq!(
                c.get_sync("s3://bucket/flushed.tif", 0, i).unwrap().as_ref(),
                expected.as_bytes()
            );
        }

        // Reopen from disk to confirm every flushed block persists cleanly across restart.
        let c2 = DiskBlockCache::open(&dir, 256 * 1024).unwrap();
        for i in 0..16u32 {
            let expected = format!("block-payload-{i:02}");
            assert_eq!(
                c2.get_sync("s3://bucket/flushed.tif", 0, i).unwrap().as_ref(),
                expected.as_bytes()
            );
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn key_generation_oversized_skip_overwrite_and_invalidate() {
        let k1 = DiskBlockCache::key_bytes("s3://b/a.tif", 0, 1);
        let k2 = DiskBlockCache::key_bytes("s3://b/a.tif", 1, 1);
        let k3 = DiskBlockCache::key_bytes("s3://b/a.tif", 0, 2);
        assert_ne!(k1, k2);
        assert_ne!(k1, k3);
        let hex = DiskBlockCache::key_hex("s3://b/a.tif", 0, 1);
        assert_eq!(hex.len(), 32);
        assert_eq!(hex, hex::encode(k1));

        let dir = temp_dir("oversized_invalidate");
        let c = DiskBlockCache::open(&dir, 64).unwrap();

        // Payload + 8-byte header > 64 is silently ignored by both put_sync and put_async.
        let big = vec![9u8; 60];
        c.put_sync("s3://b/a.tif", 0, 1, &big);
        c.put_async("s3://b/a.tif", 0, 2, Bytes::from(big));
        c.flush();
        assert_eq!(c.entry_count(), 0);
        assert_eq!(c.stats().bytes_used, 0);

        // Overwriting an existing key updates bytes_used accurately.
        c.put_sync("s3://b/a.tif", 0, 1, b"short");
        assert_eq!(c.stats().bytes_used, (HEADER_LEN + 5) as u64);
        c.put_sync("s3://b/a.tif", 0, 1, b"much-longer-payload");
        assert_eq!(c.stats().bytes_used, (HEADER_LEN + 19) as u64);
        assert_eq!(
            c.get_sync("s3://b/a.tif", 0, 1).unwrap().as_ref(),
            b"much-longer-payload"
        );

        // invalidate() removes index + file and decrements bytes_used.
        let path = c.entry_path(k1);
        assert!(path.exists());
        c.invalidate(k1);
        assert!(!path.exists());
        assert_eq!(c.entry_count(), 0);
        assert_eq!(c.stats().bytes_used, 0);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn corrupt_headers_external_deletion_and_scan_existing_cleanup() {
        let dir = temp_dir("corrupt_scan");
        let c = DiskBlockCache::open(&dir, 64 * 1024).unwrap();

        // 1. Truncated file (< HEADER_LEN) fails open, increments read_errors, and deletes file.
        c.put_sync("s3://b/c.tif", 0, 1, b"payload-1");
        let k1 = DiskBlockCache::key_bytes("s3://b/c.tif", 0, 1);
        let p1 = c.entry_path(k1);
        fs::write(&p1, b"CGZ").unwrap();
        assert!(c.get_sync("s3://b/c.tif", 0, 1).is_none());
        assert_eq!(c.stats().read_errors, 1);
        assert!(!p1.exists());
        assert_eq!(c.stats().bytes_used, 0);

        // 2. Bad magic bytes fails open, increments read_errors, and deletes file.
        c.put_sync("s3://b/c.tif", 0, 2, b"payload-2");
        let k2 = DiskBlockCache::key_bytes("s3://b/c.tif", 0, 2);
        let p2 = c.entry_path(k2);
        fs::write(&p2, b"XXXX1234payload-2").unwrap();
        assert!(c.get_sync("s3://b/c.tif", 0, 2).is_none());
        assert_eq!(c.stats().read_errors, 2);
        assert!(!p2.exists());
        assert_eq!(c.stats().bytes_used, 0);

        // 3. Externally deleted file prunes ghost key without incrementing read_errors.
        c.put_sync("s3://b/c.tif", 0, 3, b"payload-3");
        let k3 = DiskBlockCache::key_bytes("s3://b/c.tif", 0, 3);
        let p3 = c.entry_path(k3);
        fs::remove_file(&p3).unwrap();
        assert!(c.get_sync("s3://b/c.tif", 0, 3).is_none());
        assert_eq!(c.stats().read_errors, 2, "NotFound must not increment read_errors");
        assert_eq!(c.entry_count(), 0);
        assert_eq!(c.stats().bytes_used, 0);

        // 4. scan_existing removes leftover .tmp.* files, ignores junk files, and enforces smaller cap.
        c.put_sync("s3://b/c.tif", 0, 10, &[1u8; 40]);
        c.put_sync("s3://b/c.tif", 0, 11, &[2u8; 40]);
        let sub = dir.join("00");
        fs::create_dir_all(&sub).unwrap();
        let tmp_file = sub.join("deadbeef.cgz.tmp.123.0");
        let junk_file = sub.join("not_a_key.cgz");
        let non_hex = sub.join("zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz.cgz");
        fs::write(&tmp_file, b"partial").unwrap();
        fs::write(&junk_file, b"junk").unwrap();
        fs::write(&non_hex, b"junk").unwrap();
        drop(c);

        // Reopen with cap=60 bytes (each entry is 48 bytes -> must evict at least 1).
        let c2 = DiskBlockCache::open(&dir, 60).unwrap();
        assert!(!tmp_file.exists(), "stale .tmp.* file must be cleaned on open");
        assert!(junk_file.exists(), "unrelated files must not be deleted");
        assert_eq!(c2.entry_count(), 1);
        assert!(c2.stats().bytes_used <= 60);

        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn async_get_hits_and_misses_cleanly() {
        let dir = temp_dir("async_get");
        let c = DiskBlockCache::open(&dir, 64 * 1024).unwrap();
        assert!(c.get("s3://b/a.tif", 0, 0).await.is_none());
        assert_eq!(c.stats().misses, 1);

        c.put_sync("s3://b/a.tif", 0, 0, b"async-tile-bytes");
        let got = c.get("s3://b/a.tif", 0, 0).await.unwrap();
        assert_eq!(got.as_ref(), b"async-tile-bytes");
        assert_eq!(c.stats().hits, 1);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn sibling_open_preserves_live_temp_and_publish_remove_race_keeps_budget_exact_1667() {
        let dir = temp_dir("race_1667");
        let c1 = DiskBlockCache::open(&dir, 64 * 1024).unwrap();

        // 1. A live sibling handle's `.tmp.<pid>.<inst>.<seq>` must NOT be unlinked by a second `open()`,
        //    whereas a dead-instance temp file IS swept.
        let sub = dir.join("ab");
        fs::create_dir_all(&sub).unwrap();
        let live_tmp = sub.join(format!(
            "abcdef0123456789abcdef0123456789.cgz.tmp.{}.{}.999999",
            std::process::id(),
            c1.instance_id
        ));
        let stale_tmp = sub.join(format!(
            "abcdef0123456789abcdef0123456789.cgz.tmp.{}.999999999.1",
            std::process::id()
        ));
        fs::write(&live_tmp, b"in-progress").unwrap();
        fs::write(&stale_tmp, b"abandoned").unwrap();

        let c2 = DiskBlockCache::open(&dir, 64 * 1024).unwrap();
        assert!(live_tmp.exists(), "live sibling temp file must not be unlinked on open");
        assert!(!stale_tmp.exists(), "dead-instance temp file must be swept on open");
        let _ = fs::remove_file(&live_tmp);
        drop(c2);

        // 2. Hammer concurrent same-key publish and invalidate/clear; when settled, every indexed
        //    entry must exist on disk and `bytes_used` must equal the exact sum of on-disk `.cgz`
        //    sizes BEFORE any read can repair discrepancies.
        let key = DiskBlockCache::key_bytes("s3://b/race.tif", 0, 7);
        let writer = {
            let c = Arc::clone(&c1);
            std::thread::spawn(move || {
                for i in 0..100u8 {
                    let payload = vec![i; 32 + (i as usize % 17)];
                    c.put_sync("s3://b/race.tif", 0, 7, &payload);
                }
            })
        };
        let remover = {
            let c = Arc::clone(&c1);
            std::thread::spawn(move || {
                for i in 0..100u8 {
                    if i % 3 == 0 {
                        c.clear();
                    } else {
                        c.invalidate(key);
                    }
                }
            })
        };
        writer.join().unwrap();
        remover.join().unwrap();

        let path = c1.entry_path(key);
        let stats = c1.stats();
        if c1.entry_count() == 1 {
            let disk_len = fs::metadata(&path)
                .expect("indexed entry must exist on disk without read repair")
                .len();
            assert_eq!(stats.bytes_used, disk_len);
        } else {
            assert_eq!(c1.entry_count(), 0);
            assert_eq!(stats.bytes_used, 0);
            assert!(!path.exists(), "unindexed entry must not linger on disk");
        }

        drop(c1);
        let _ = fs::remove_dir_all(&dir);
    }
}
