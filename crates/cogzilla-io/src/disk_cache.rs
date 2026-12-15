use std::collections::HashSet;
use std::fs;
use std::io::{self, Read, Write};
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
        let instance_id = INSTANCE_ID_SEQ.fetch_add(1, Ordering::Relaxed);
        Self::open_with_id(dir.as_ref(), max_bytes, instance_id)
    }

    fn open_with_id(dir: &Path, max_bytes: u64, instance_id: u64) -> io::Result<Arc<Self>> {
        let dir = dir.to_path_buf();
        fs::create_dir_all(&dir)?;

        let (tx, rx) = std::sync::mpsc::sync_channel::<WriterMsg>(WRITE_QUEUE_CAP);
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

        // A restarted container can reuse both the PID and instance ID. No temp
        // file can belong to this instance until its writer starts.
        cache.scan_existing();
        live_instances().lock().insert(instance_id);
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
                            c.write_sync(job.key, &job.data, job.epoch);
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
    pub fn key_bytes(uri: &str, ifd_idx: usize, tile_idx: u32) -> [u8; 16] {
        let mut h = Sha256::new();
        h.update(uri.as_bytes());
        h.update(b"\0");
        // Use a fixed width on disk across 32- and 64-bit hosts. Old u16 keys
        // could contain blocks from a truncated index and must miss.
        h.update((ifd_idx as u64).to_le_bytes());
        h.update(tile_idx.to_le_bytes());
        let digest = h.finalize();
        let mut out = [0u8; 16];
        out.copy_from_slice(&digest[..16]);
        out
    }

    /// Compute a deterministic 128-bit disk cache key for an arbitrary byte range `(uri, offset, len)`.
    ///
    /// Uses a domain-separated prefix so generic `ByteStore` range entries never collide with
    /// indexed COG block entries `(uri, ifd_idx, tile_idx)`.
    #[inline]
    pub fn range_key_bytes(uri: &str, offset: u64, len: u64) -> [u8; 16] {
        let mut h = Sha256::new();
        h.update(b"range\0");
        h.update(uri.as_bytes());
        h.update(b"\0");
        h.update(offset.to_le_bytes());
        h.update(len.to_le_bytes());
        let digest = h.finalize();
        let mut out = [0u8; 16];
        out.copy_from_slice(&digest[..16]);
        out
    }

    pub fn key_hex(uri: &str, ifd_idx: usize, tile_idx: u32) -> String {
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
    pub fn lookup_path(
        &self,
        uri: &str,
        ifd_idx: usize,
        tile_idx: u32,
    ) -> Option<([u8; 16], PathBuf)> {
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
        self.read_verified_with_gen(key, path)
            .map(|(bytes, _)| bytes)
    }

    pub(crate) fn read_verified_with_gen(
        &self,
        key: [u8; 16],
        path: &Path,
    ) -> Option<(Bytes, u32)> {
        let (generation, file) = {
            let _guard = self.key_lock(&key);
            let Some(generation) = self.entries.get(&key).map(|entry| entry.generation) else {
                self.misses.fetch_add(1, Ordering::Relaxed);
                return None;
            };
            (generation, fs::File::open(path))
        };
        let verified = file.and_then(|mut file| {
            let mut raw = Vec::new();
            file.read_to_end(&mut raw)?;
            if raw.len() < HEADER_LEN
                || raw[..4] != MAGIC
                || raw[4..HEADER_LEN] != crc32fast::hash(&raw[HEADER_LEN..]).to_le_bytes()
            {
                return Err(io::ErrorKind::InvalidData.into());
            }
            Ok(Bytes::from(raw).slice(HEADER_LEN..))
        });
        match verified {
            Ok(bytes) => {
                self.hits.fetch_add(1, Ordering::Relaxed);
                Some((bytes, generation))
            }
            Err(err) => {
                if err.kind() != io::ErrorKind::NotFound {
                    self.read_errors.fetch_add(1, Ordering::Relaxed);
                }
                self.invalidate_if_gen(key, generation);
                self.misses.fetch_add(1, Ordering::Relaxed);
                None
            }
        }
    }

    /// Remove all cached block files on disk and clear the in-memory index.
    pub fn clear(&self) {
        // Hold `publish_lock.write()` while bumping `clear_epoch` and removing indexed entries so
        // no pre-clear `write_sync` can pass `stale()` and publish after `clear()` returns (#1667).
        let _pub_guard = self.publish_lock.write();
        self.clear_epoch.fetch_add(1, Ordering::AcqRel);
        let keys: Vec<[u8; 16]> = self.entries.iter().map(|e| *e.key()).collect();
        for key in keys {
            self.invalidate(key);
        }
    }

    /// Synchronous read + CRC32 verification (call from `spawn_blocking` on async paths).
    /// Returns `Some(compressed_bytes)` on a valid hit, or `None` on miss/corruption.
    pub fn get_sync(&self, uri: &str, ifd_idx: usize, tile_idx: u32) -> Option<Bytes> {
        let (key, path) = self.lookup_path(uri, ifd_idx, tile_idx)?;
        self.read_verified_sync(key, &path)
    }

    /// Async wrapper: checks the in-memory index synchronously first (zero blocking-pool hops on
    /// misses), and only dispatches to `spawn_blocking` when a cached file actually exists.
    pub async fn get(self: &Arc<Self>, uri: &str, ifd_idx: usize, tile_idx: u32) -> Option<Bytes> {
        self.get_with_gen(uri, ifd_idx, tile_idx)
            .await
            .map(|(bytes, _)| bytes)
    }

    /// Async lookup by precomputed 128-bit key (e.g. [`Self::range_key_bytes`]).
    /// Checks the in-memory index synchronously first so misses avoid blocking-pool hops.
    pub async fn get_by_key(self: &Arc<Self>, key: [u8; 16]) -> Option<Bytes> {
        self.get_by_key_with_gen(key).await.map(|(bytes, _)| bytes)
    }

    pub(crate) async fn get_by_key_with_gen(
        self: &Arc<Self>,
        key: [u8; 16],
    ) -> Option<(Bytes, u32)> {
        let path = self.lookup_path_by_key(key)?;
        let c = self.clone();
        tokio::task::spawn_blocking(move || c.read_verified_with_gen(key, &path))
            .await
            .ok()
            .flatten()
    }

    fn lookup_path_by_key(&self, key: [u8; 16]) -> Option<PathBuf> {
        let entry = match self.entries.get(&key) {
            Some(e) => e,
            None => {
                self.misses.fetch_add(1, Ordering::Relaxed);
                return None;
            }
        };
        self.budget.touch_hit(&entry.last_used);
        drop(entry);
        Some(self.entry_path(key))
    }

    pub(crate) async fn get_with_gen(
        self: &Arc<Self>,
        uri: &str,
        ifd_idx: usize,
        tile_idx: u32,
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
        if let Some(bytes) = self.remove_matching(key, |_| true) {
            self.budget.sub(bytes);
        }
    }

    /// Queue a non-blocking background write of raw compressed block bytes.
    /// Never blocks or fails the caller; drops and increments `write_errors` if queue is full.
    pub fn put_async(&self, uri: &str, ifd_idx: usize, tile_idx: u32, data: Bytes) {
        self.put_async_by_key(Self::key_bytes(uri, ifd_idx, tile_idx), data);
    }

    /// Queue a non-blocking background write keyed by a precomputed 128-bit key
    /// (e.g. [`Self::range_key_bytes`]).
    pub fn put_async_by_key(&self, key: [u8; 16], data: Bytes) {
        if (data.len() + HEADER_LEN) as u64 > self.budget.max_bytes()
            || data.len() + HEADER_LEN > u32::MAX as usize
        {
            return;
        }
        if self.entries.contains_key(&key) {
            return;
        }
        let epoch = self.clear_epoch.load(Ordering::Acquire);
        if self
            .tx
            .try_send(WriterMsg::Write(WriteJob { key, data, epoch }))
            .is_err()
        {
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
    pub fn put_sync(&self, uri: &str, ifd_idx: usize, tile_idx: u32, data: &[u8]) {
        let epoch = self.clear_epoch.load(Ordering::Acquire);
        if (data.len() + HEADER_LEN) as u64 > self.budget.max_bytes()
            || data.len() + HEADER_LEN > u32::MAX as usize
        {
            return;
        }
        let key = Self::key_bytes(uri, ifd_idx, tile_idx);
        self.write_sync(key, data, epoch);
    }

    fn write_sync(&self, key: [u8; 16], data: &[u8], expected_epoch: u64) {
        let stale = || expected_epoch != self.clear_epoch.load(Ordering::Acquire);
        if stale() {
            return;
        }
        let path = self.entry_path(key);
        if let Some(parent) = path.parent()
            && fs::create_dir_all(parent).is_err()
        {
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
                match fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&cand)
                {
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
        // Serializes same-key rename + index publication against both `clear()` and removal.
        let (now_after_publish, stamp) = {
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
            let reservation = self.budget.reserve(new_sz);
            let stamp = reservation.stamp();
            let old_sz = self
                .entries
                .insert(
                    key,
                    DiskEntry {
                        bytes: new_sz_u32,
                        generation,
                        last_used: AtomicU64::new(stamp),
                    },
                )
                .map(|e| u64::from(e.bytes))
                .unwrap_or(0);
            (reservation.commit(old_sz), stamp)
        };

        if now_after_publish > self.budget.max_bytes() {
            self.budget
                .evict_after_insert(self, || self.budget.max_bytes(), stamp);
        }
    }

    fn remove_matching(
        &self,
        key: [u8; 16],
        predicate: impl FnOnce(&DiskEntry) -> bool,
    ) -> Option<u64> {
        let _guard = self.key_lock(&key);
        let (_, entry) = self.entries.remove_if(&key, |_, entry| predicate(entry))?;
        if let Err(err) = fs::remove_file(self.entry_path(key))
            && err.kind() != io::ErrorKind::NotFound
        {
            self.write_errors.fetch_add(1, Ordering::Relaxed);
        }
        Some(u64::from(entry.bytes))
    }

    pub(crate) fn invalidate_if_gen(&self, key: [u8; 16], generation: u32) {
        if let Some(bytes) = self.remove_matching(key, |e| e.generation == generation) {
            self.budget.sub(bytes);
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
        let bytes = self.remove_matching(*key, |e| {
            e.last_used.load(Ordering::Relaxed) == expected_stamp
        })?;
        self.evictions.fetch_add(1, Ordering::Relaxed);
        Some(bytes)
    }

    fn remove_now(&self, key: &[u8; 16]) -> Option<u64> {
        let bytes = self.remove_matching(*key, |_| true)?;
        self.evictions.fetch_add(1, Ordering::Relaxed);
        Some(bytes)
    }
}

#[cfg(test)]
mod tests;
