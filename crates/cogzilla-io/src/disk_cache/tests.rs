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
    assert!(
        st.evictions >= 6,
        "expected >= 6 evictions, got {}",
        st.evictions
    );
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
        assert!(
            path.exists(),
            "expected flushed file for tile {i} at {path:?}"
        );
        let expected = format!("block-payload-{i:02}");
        assert_eq!(
            c.get_sync("s3://bucket/flushed.tif", 0, i)
                .unwrap()
                .as_ref(),
            expected.as_bytes()
        );
    }

    // Reopen from disk to confirm every flushed block persists cleanly across restart.
    let c2 = DiskBlockCache::open(&dir, 256 * 1024).unwrap();
    for i in 0..16u32 {
        let expected = format!("block-payload-{i:02}");
        assert_eq!(
            c2.get_sync("s3://bucket/flushed.tif", 0, i)
                .unwrap()
                .as_ref(),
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
    assert_ne!(k1, DiskBlockCache::key_bytes("s3://b/a.tif", 1 << 16, 1));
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
    assert_eq!(
        c.stats().read_errors,
        2,
        "NotFound must not increment read_errors"
    );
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
    assert!(
        !tmp_file.exists(),
        "stale .tmp.* file must be cleaned on open"
    );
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
fn restart_sweeps_reused_pid_and_instance_but_preserves_live_sibling() {
    let dir = temp_dir("reused_id");
    let sibling = DiskBlockCache::open(&dir, 65536).unwrap();
    // Reserve exactly the ID open() would allocate, even under parallel tests.
    let next = INSTANCE_ID_SEQ.fetch_add(1, Ordering::Relaxed);
    let sub = dir.join("ab");
    fs::create_dir_all(&sub).unwrap();
    let temp = |id| sub.join(format!("a.cgz.tmp.{}.{id}.1", std::process::id()));
    fs::write(temp(next), b"abandoned").unwrap();
    fs::write(temp(sibling.instance_id), b"live").unwrap();

    let _reopened = DiskBlockCache::open_with_id(&dir, 65536, next).unwrap();
    assert!(!temp(next).exists());
    assert!(temp(sibling.instance_id).exists());
    fs::remove_dir_all(dir).unwrap();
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
    assert!(
        live_tmp.exists(),
        "live sibling temp file must not be unlinked on open"
    );
    assert!(
        !stale_tmp.exists(),
        "dead-instance temp file must be swept on open"
    );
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
