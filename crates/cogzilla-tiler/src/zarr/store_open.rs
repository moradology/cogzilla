//! Opening, caching, and freshness validation for Zarr / Kerchunk / Icechunk stores.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use cogzilla_zarr::{IcechunkRef, IcechunkStore, ZarrError, ZarrHierarchy, ZarrStore};

use crate::zarr::cache::{CachedZarrStore, StoreFreshness, Timestamp, ZarrCaches, ZarrGeoCache};

use super::kerchunk_parquet::ParquetRefsRevalidator;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use super::store_adapter::local_path_stamp;
use super::store_adapter::{
    ByteStoreZarrAdapter, ParquetRefInnerAdapter, ZarrByteStore, data_generation_scope, map_io_err,
};

type OpenedHierarchy = (
    Arc<ZarrHierarchy>,
    Option<Arc<dyn ZarrStore>>,
    Option<Arc<dyn ParquetRefsRevalidator>>,
);

static STORE_GENERATION_SEQ: AtomicU64 = AtomicU64::new(1);

fn effective_validator(base: &str, reval: Option<&Arc<dyn ParquetRefsRevalidator>>) -> String {
    match reval {
        Some(r) => format!("{base}#parq:{}", r.refs_generation()),
        None => base.to_string(),
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
const MAX_LOCAL_ZARR_META_DEPTH: usize = 16;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
const MAX_LOCAL_ZARR_META_DIRS: usize = 4_096;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
const MAX_LOCAL_ZARR_META_ENTRIES: usize = 8_192;

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
static LOCAL_ZARR_UNBOUNDED_GEN: AtomicU64 = AtomicU64::new(0);

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
fn local_zarr_stale_validator() -> String {
    let seq = LOCAL_ZARR_UNBOUNDED_GEN.fetch_add(1, Ordering::Relaxed);
    format!("fs:stale:{seq}")
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
fn local_zarr_meta_hash(entries: &[(String, String)]) -> u64 {
    let hasher = ahash::RandomState::with_seeds(
        0x243f_6a88_85a3_08d3,
        0x1319_8a2e_0370_7344,
        0xa409_3822_299f_31d0,
        0x082e_fa98_ec4e_6c89,
    );
    hasher.hash_one(entries)
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
fn has_local_zarr_root_meta(root: &std::path::Path) -> bool {
    ["zarr.json", ".zmetadata", ".zgroup", ".zarray"]
        .iter()
        .any(|rel| local_path_stamp(&root.join(rel)).is_some())
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
fn local_file_validator(path: &std::path::Path) -> String {
    match local_path_stamp(path) {
        Some(stamp) => format!("fs:file:{stamp}"),
        None => "fs:none".to_string(),
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
fn local_store_validator(root: &std::path::Path, hierarchy: &ZarrHierarchy) -> String {
    use cogzilla_zarr::{OpenMode, ZarrNode};

    match hierarchy.open_mode {
        OpenMode::V3Consolidated | OpenMode::V3RootArray => {
            match local_path_stamp(&root.join("zarr.json")) {
                Some(stamp) => format!("fs:zarr.json:{stamp}"),
                None => "fs:none".to_string(),
            }
        }
        OpenMode::V2Consolidated => {
            if local_path_stamp(&root.join("zarr.json")).is_some() {
                return local_zarr_stale_validator();
            }
            match local_path_stamp(&root.join(".zmetadata")) {
                Some(stamp) => format!("fs:.zmetadata:{stamp}"),
                None => "fs:none".to_string(),
            }
        }
        OpenMode::V2RootArray => {
            if local_path_stamp(&root.join("zarr.json")).is_some()
                || local_path_stamp(&root.join(".zmetadata")).is_some()
                || local_path_stamp(&root.join(".zgroup")).is_some()
            {
                return local_zarr_stale_validator();
            }
            let Some(za) = local_path_stamp(&root.join(".zarray")) else {
                return "fs:none".to_string();
            };
            match local_path_stamp(&root.join(".zattrs")) {
                Some(attrs) => format!("fs:.zarray:{za}:.zattrs:{attrs}"),
                None => format!("fs:.zarray:{za}"),
            }
        }
        OpenMode::V2Walked => {
            if local_path_stamp(&root.join("zarr.json")).is_some()
                || local_path_stamp(&root.join(".zmetadata")).is_some()
            {
                return local_zarr_stale_validator();
            }
            let Some(root_stamp) = local_path_stamp(&root.join(".zgroup")) else {
                return "fs:none".to_string();
            };
            let mut entries = Vec::new();
            entries.push((".zgroup".to_string(), root_stamp));
            if let Some(attrs) = local_path_stamp(&root.join(".zattrs")) {
                entries.push((".zattrs".to_string(), attrs));
            }
            let mut stack: Vec<(std::path::PathBuf, String, usize)> =
                vec![(root.to_path_buf(), String::new(), 0)];
            let mut visited_dirs: usize = 0;

            while let Some((dir, rel, depth)) = stack.pop() {
                visited_dirs += 1;
                if visited_dirs > MAX_LOCAL_ZARR_META_DIRS {
                    return local_zarr_stale_validator();
                }
                let Ok(rd) = std::fs::read_dir(&dir) else {
                    return local_zarr_stale_validator();
                };
                for entry in rd.flatten() {
                    if !entry.file_type().map(|t| t.is_dir()).unwrap_or(false) {
                        continue;
                    }
                    let Some(name) = entry.file_name().to_str().map(str::to_string) else {
                        continue;
                    };
                    let path = entry.path();
                    let child_rel = if rel.is_empty() {
                        name
                    } else {
                        format!("{rel}/{name}")
                    };
                    if let Some(za) = local_path_stamp(&path.join(".zarray")) {
                        entries.push((format!("{child_rel}/.zarray"), za));
                        if let Some(attrs) = local_path_stamp(&path.join(".zattrs")) {
                            entries.push((format!("{child_rel}/.zattrs"), attrs));
                        }
                    } else if let Some(zg) = local_path_stamp(&path.join(".zgroup")) {
                        entries.push((format!("{child_rel}/.zgroup"), zg));
                        if let Some(attrs) = local_path_stamp(&path.join(".zattrs")) {
                            entries.push((format!("{child_rel}/.zattrs"), attrs));
                        }
                        if depth >= MAX_LOCAL_ZARR_META_DEPTH {
                            return local_zarr_stale_validator();
                        }
                        stack.push((path, child_rel, depth + 1));
                    }
                    if entries.len() > MAX_LOCAL_ZARR_META_ENTRIES {
                        return local_zarr_stale_validator();
                    }
                }
            }
            entries.sort_unstable_by(|a, b| a.0.cmp(&b.0));
            let hash = local_zarr_meta_hash(&entries);
            format!("fs:v2walk:{hash:016x}:{}", entries.len())
        }
        OpenMode::V2Unlistable | OpenMode::V3Unlistable => local_zarr_stale_validator(),
        OpenMode::V3Walked => {
            let Some(root_stamp) = local_path_stamp(&root.join("zarr.json")) else {
                return "fs:none".to_string();
            };
            let mut entries = Vec::new();
            entries.push(("zarr.json".to_string(), root_stamp));
            let mut stack: Vec<(std::path::PathBuf, String, usize)> =
                vec![(root.to_path_buf(), String::new(), 0)];
            let mut visited_dirs: usize = 0;

            while let Some((dir, rel, depth)) = stack.pop() {
                visited_dirs += 1;
                if visited_dirs > MAX_LOCAL_ZARR_META_DIRS {
                    return local_zarr_stale_validator();
                }
                let Ok(rd) = std::fs::read_dir(&dir) else {
                    return local_zarr_stale_validator();
                };
                for entry in rd.flatten() {
                    if !entry.file_type().map(|t| t.is_dir()).unwrap_or(false) {
                        continue;
                    }
                    let Some(name) = entry.file_name().to_str().map(str::to_string) else {
                        continue;
                    };
                    let path = entry.path();
                    let child_rel = if rel.is_empty() {
                        name
                    } else {
                        format!("{rel}/{name}")
                    };
                    if let Some(zj) = local_path_stamp(&path.join("zarr.json")) {
                        entries.push((format!("{child_rel}/zarr.json"), zj));
                        if entries.len() > MAX_LOCAL_ZARR_META_ENTRIES {
                            return local_zarr_stale_validator();
                        }
                        if matches!(hierarchy.nodes.get(&child_rel), Some(ZarrNode::Group(_))) {
                            if depth >= MAX_LOCAL_ZARR_META_DEPTH {
                                return local_zarr_stale_validator();
                            }
                            stack.push((path, child_rel, depth + 1));
                        }
                    }
                }
            }
            entries.sort_unstable_by(|a, b| a.0.cmp(&b.0));
            let hash = local_zarr_meta_hash(&entries);
            format!("fs:v3walk:{hash:016x}:{}", entries.len())
        }
    }
}

/// Read at most `cap` bytes from `reader`, returning [`ZarrError::CapExceeded`] if more than
/// `cap` bytes are available.
///
/// Uses [`std::io::Read::take`] with `cap + 1` so pseudo-files (such as Linux `/proc/self/pagemap`,
/// which report `metadata().len() == 0`) and files that grow after `stat` cannot cause an
/// unbounded allocation.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
fn read_capped<R: std::io::Read>(
    reader: R,
    key: &str,
    cap: usize,
    initial_hint: usize,
) -> Result<Vec<u8>, ZarrError> {
    use std::io::Read as _;

    let limit = (cap as u64).saturating_add(1);
    let mut buf = Vec::with_capacity(initial_hint.min(cap));
    reader
        .take(limit)
        .read_to_end(&mut buf)
        .map_err(|e| ZarrError::Io {
            key: key.to_string(),
            message: e.to_string(),
        })?;
    if buf.len() > cap {
        return Err(ZarrError::CapExceeded {
            kind: "kerchunk_manifest_bytes",
            computed: buf.len(),
            cap,
        });
    }
    Ok(buf)
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
fn read_local_file_capped(
    path: &std::path::Path,
    key: &str,
    cap: usize,
) -> Result<Vec<u8>, ZarrError> {
    let file = std::fs::File::open(path).map_err(|e| ZarrError::Io {
        key: key.to_string(),
        message: e.to_string(),
    })?;
    let reported_len = file.metadata().ok().map(|m| m.len()).unwrap_or(0);
    if reported_len > cap as u64 {
        return Err(ZarrError::CapExceeded {
            kind: "kerchunk_manifest_bytes",
            computed: usize::try_from(reported_len).unwrap_or(usize::MAX),
            cap,
        });
    }
    let hint = usize::try_from(reported_len).unwrap_or(0);
    read_capped(file, key, cap, hint)
}

async fn maybe_upgrade_kerchunk_parquet<S: ZarrByteStore>(
    store: &ByteStoreZarrAdapter<S>,
    manifest_uri: &str,
    hierarchy: Arc<ZarrHierarchy>,
) -> Result<OpenedHierarchy, ZarrError> {
    if hierarchy.open_mode == cogzilla_zarr::OpenMode::V2Consolidated
        && let Some(zmeta_bytes) = store.get(".zmetadata").await?
        && super::kerchunk_parquet::is_kerchunk_parquet_store(manifest_uri, &zmeta_bytes)
    {
        let inner = ParquetRefInnerAdapter(store.clone());
        let validator: Arc<dyn super::kerchunk_parquet::ParquetKeyValidator> =
            Arc::new(inner.clone());
        let pstore = Arc::new(
            super::kerchunk_parquet::ParquetRefStore::from_zmetadata_bytes(
                inner,
                manifest_uri,
                &zmeta_bytes,
            )?
            .with_key_validator(validator),
        );
        let h = Arc::new(pstore.hierarchy().clone());
        let vs: Arc<dyn ZarrStore> = Arc::clone(&pstore) as Arc<dyn ZarrStore>;
        let reval: Arc<dyn ParquetRefsRevalidator> = pstore;
        return Ok((h, Some(vs), Some(reval)));
    }
    Ok((hierarchy, None, None))
}

async fn open_byte_store_hierarchy<S: ZarrByteStore>(
    adapter: &ByteStoreZarrAdapter<S>,
    base_uri: &str,
    store: &S,
) -> Result<OpenedHierarchy, ZarrError> {
    if cogzilla_zarr::is_kerchunk_json_path(base_uri) {
        let bytes = match store
            .get_bytes_capped(base_uri, cogzilla_zarr::MAX_KERCHUNK_MANIFEST_BYTES)
            .await
        {
            Ok(b) => b,
            Err(err) => {
                let redacted = cogzilla_io::redact_http_url(base_uri);
                let _ = map_io_err::<()>(redacted.clone(), err)?;
                return Err(ZarrError::NotFound { key: redacted });
            }
        };
        let kstore =
            cogzilla_zarr::KerchunkStore::from_json_bytes(adapter.clone(), base_uri, &bytes)?;
        let hierarchy = Arc::new(kstore.open_hierarchy().await?);
        let vs: Arc<dyn ZarrStore> = Arc::new(kstore);
        return Ok((hierarchy, Some(vs), None));
    }
    let hierarchy = Arc::new(ZarrHierarchy::open(adapter).await?);
    maybe_upgrade_kerchunk_parquet(adapter, base_uri, hierarchy).await
}

/// Fetch an Icechunk repository's mutable `config.yaml` bytes (uncached) and derive its
/// deterministic fingerprint from those exact bytes so policy parsing and cache keys stay atomic.
async fn fetch_icechunk_config_bytes_and_validator<S: ZarrByteStore>(
    backing: &ByteStoreZarrAdapter<S>,
) -> Result<(Option<Vec<u8>>, String), ZarrError> {
    let bytes = backing.uncached().get("config.yaml").await?;
    let fp = IcechunkStore::config_yaml_fingerprint(bytes.as_deref());
    Ok((bytes, fp))
}

/// Open an Icechunk repository at `ice_ref`, caching both ref resolution (`ZarrRefCache`) and
/// snapshot hierarchies (`ZarrHierarchyCache`).
pub async fn open_icechunk_store<S: ZarrByteStore>(
    store: &S,
    caches: &Arc<ZarrCaches>,
    url: &str,
    backing: ByteStoreZarrAdapter<S>,
    ice_ref: &IcechunkRef,
) -> Result<(ByteStoreZarrAdapter<S>, Arc<ZarrHierarchy>, String), ZarrError> {
    let ttl = store.zarr_remote_cache_ttl();

    let snapshot_id = match ice_ref {
        IcechunkRef::Snapshot(s) => s.clone(),
        _ => {
            let rkey = format!("{url}#ref:{}", ice_ref.cache_key_suffix());
            if let Some(sid) = caches.refs.get_fresh(&rkey, backing.is_remote_store(), ttl) {
                sid
            } else {
                let ref_epoch = caches.refs.clear_epoch();
                let uncached = backing.uncached();
                let sid = cogzilla_zarr::icechunk::resolve_snapshot_id(&uncached, ice_ref).await?;
                caches.refs.insert_if_epoch(
                    ref_epoch,
                    rkey,
                    sid.clone(),
                    ice_ref.is_immutable(),
                );
                sid
            }
        }
    };

    let hkey = format!("{url}#snap:{snapshot_id}");
    // Within a positive remote TTL window, reuse the cached snapshot store without re-probing
    // `config.yaml`. Otherwise (local stores, MemoryByteStore, or expired/zero remote TTL),
    // validate mutable `config.yaml` before reusing a cached snapshot so config changes are
    // observed even when reopening the exact same `snapshot_id` (#1703).
    if backing.is_remote_store()
        && ttl > Duration::ZERO
        && let Some(hit) = caches.hierarchies.get_if(&hkey, |entry| {
            if entry.fetched_at.elapsed() >= ttl {
                return None;
            }
            let vs = entry.virtual_store.as_ref()?;
            caches.hierarchies.touch(entry);
            Some((
                ByteStoreZarrAdapter::Virtual(Arc::clone(vs)),
                Arc::clone(&entry.hierarchy),
                entry.validator.clone(),
            ))
        })
    {
        return Ok(hit);
    }

    let (cfg_bytes, cfg_validator) = fetch_icechunk_config_bytes_and_validator(&backing).await?;
    let expected_validator = format!("icechunk:{snapshot_id}|{cfg_validator}");
    if let Some(hit) = caches.hierarchies.get_mut_if(&hkey, |entry| {
        if entry.base_validator != expected_validator {
            return None;
        }
        let vs = entry.virtual_store.as_ref()?;
        entry.fetched_at = Timestamp::now();
        caches.hierarchies.touch(entry);
        Some((
            ByteStoreZarrAdapter::Virtual(Arc::clone(vs)),
            Arc::clone(&entry.hierarchy),
            entry.validator.clone(),
        ))
    }) {
        return Ok(hit);
    }

    let _guard = caches.hierarchies.lock_inflight(&hkey).await;
    if let Some(hit) = caches.hierarchies.get_mut_if(&hkey, |entry| {
        if entry.base_validator != expected_validator {
            return None;
        }
        let vs = entry.virtual_store.as_ref()?;
        entry.fetched_at = Timestamp::now();
        caches.hierarchies.touch(entry);
        Some((
            ByteStoreZarrAdapter::Virtual(Arc::clone(vs)),
            Arc::clone(&entry.hierarchy),
            entry.validator.clone(),
        ))
    }) {
        return Ok(hit);
    }
    let start_epoch = caches.hierarchies.clear_epoch();

    let backing_arc: Arc<dyn ZarrStore> = Arc::new(backing);
    let ice = IcechunkStore::open_snapshot_with_config_bytes(
        backing_arc,
        &snapshot_id,
        cfg_bytes.as_deref(),
    )
    .await?;
    let hierarchy = ice.hierarchy();
    let vstore: Arc<dyn ZarrStore> = ice;
    let validator = expected_validator;
    caches.metrics.stores_opened.fetch_add(1, Ordering::Relaxed);
    let stamp = caches.hierarchies.next_stamp();
    caches.hierarchies.insert_if_epoch(
        start_epoch,
        hkey.clone(),
        CachedZarrStore {
            hierarchy: Arc::clone(&hierarchy),
            virtual_store: Some(Arc::clone(&vstore)),
            parquet_revalidator: None,
            base_validator: validator.clone(),
            validator: validator.clone(),
            freshness: StoreFreshness::ImmutableSnapshot,
            #[cfg_attr(target_arch = "wasm32", allow(clippy::arc_with_non_send_sync))]
            geo_cache: Arc::new(ZarrGeoCache::default()),
            fetched_at: Timestamp::now(),
            last_used: AtomicU64::new(stamp),
        },
        store.zarr_max_open_uris(),
    );
    Ok((ByteStoreZarrAdapter::Virtual(vstore), hierarchy, validator))
}

/// Open a Zarr store, its [`ZarrHierarchy`], and its freshness validator string using `caches`.
pub async fn open_store_and_hierarchy_url<S: ZarrByteStore>(
    store: &S,
    caches: &Arc<ZarrCaches>,
    url: &str,
) -> Result<(ByteStoreZarrAdapter<S>, Arc<ZarrHierarchy>, String), ZarrError> {
    open_store_and_hierarchy_with_ref(store, caches, url, &IcechunkRef::Default).await
}

/// Open a Zarr store with an optional [`IcechunkRef`], caching hierarchies & virtual manifests.
pub async fn open_store_and_hierarchy_with_ref<S: ZarrByteStore>(
    store: &S,
    caches: &Arc<ZarrCaches>,
    url: &str,
    ice_ref: &IcechunkRef,
) -> Result<(ByteStoreZarrAdapter<S>, Arc<ZarrHierarchy>, String), ZarrError> {
    let adapter = ByteStoreZarrAdapter::from_url(url, store.clone(), Arc::clone(caches))?;
    if *ice_ref != IcechunkRef::Default {
        return Box::pin(open_icechunk_store(store, caches, url, adapter, ice_ref)).await;
    }

    match &adapter {
        ByteStoreZarrAdapter::Virtual(vs) => {
            let hierarchy = Arc::new(ZarrHierarchy::open(vs.as_ref()).await?);
            Ok((adapter, hierarchy, "virtual".into()))
        }
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        ByteStoreZarrAdapter::Local {
            fs, single_file, ..
        } => {
            if single_file.is_none()
                && !has_local_zarr_root_meta(fs.root())
                && cogzilla_zarr::icechunk::looks_like_icechunk(&adapter, ice_ref).await
            {
                return Box::pin(open_icechunk_store(store, caches, url, adapter, ice_ref)).await;
            }
            let matched_validator = match single_file {
                Some(file_path) => Some(local_file_validator(file_path)),
                None => {
                    let cached_check = caches.hierarchies.get_if(url, |entry| {
                        Some((Arc::clone(&entry.hierarchy), entry.base_validator.clone()))
                    });
                    cached_check.and_then(|(cached_h, expected)| {
                        let cur = local_store_validator(fs.root(), &cached_h);
                        (cur == expected).then_some(cur)
                    })
                }
            };
            if let Some(ref cur_validator) = matched_validator {
                let cached_hit = caches.hierarchies.get_if(url, |entry| {
                    if entry.base_validator != *cur_validator {
                        return None;
                    }
                    if let Some(reval) = &entry.parquet_revalidator {
                        return Some(Err(Arc::clone(reval)));
                    }
                    caches.hierarchies.touch(entry);
                    let out_store = match &entry.virtual_store {
                        Some(vs) => ByteStoreZarrAdapter::Virtual(Arc::clone(vs)),
                        None => adapter.clone(),
                    };
                    Some(Ok((
                        out_store,
                        Arc::clone(&entry.hierarchy),
                        entry.validator.clone(),
                    )))
                });
                match cached_hit {
                    Some(Ok(hit)) => return Ok(hit),
                    Some(Err(reval)) => {
                        reval.revalidate_refs().await;
                        let validator = effective_validator(cur_validator, Some(&reval));
                        if let Some(hit) = caches.hierarchies.get_mut_if(url, |entry| {
                            if entry.base_validator != *cur_validator
                                || !entry
                                    .parquet_revalidator
                                    .as_ref()
                                    .is_some_and(|cur| Arc::ptr_eq(cur, &reval))
                            {
                                return None;
                            }
                            if entry.validator != validator {
                                entry.validator = validator.clone();
                                entry.geo_cache = Arc::new(ZarrGeoCache::default());
                            }
                            caches.hierarchies.touch(entry);
                            let out_store = match &entry.virtual_store {
                                Some(vs) => ByteStoreZarrAdapter::Virtual(Arc::clone(vs)),
                                None => adapter.clone(),
                            };
                            Some((out_store, Arc::clone(&entry.hierarchy), validator.clone()))
                        }) {
                            return Ok(hit);
                        }
                    }
                    None => {}
                }
            }
            let start_epoch = caches.hierarchies.clear_epoch();
            let (out_store, hierarchy, virtual_store, parquet_revalidator, base_validator) =
                if let Some(file_path) = single_file {
                    let base_validator = matched_validator
                        .unwrap_or_else(|| local_file_validator(file_path));
                    let path_owned = file_path.to_path_buf();
                    let url_owned = url.to_string();
                    let bytes =
                        tokio::task::spawn_blocking(move || -> Result<Vec<u8>, ZarrError> {
                            read_local_file_capped(
                                &path_owned,
                                &url_owned,
                                cogzilla_zarr::MAX_KERCHUNK_MANIFEST_BYTES,
                            )
                        })
                        .await
                        .map_err(|e| ZarrError::Io {
                            key: url.to_string(),
                            message: e.to_string(),
                        })??;
                    let kstore = cogzilla_zarr::KerchunkStore::from_json_bytes(
                        adapter.clone(),
                        url,
                        &bytes,
                    )?;
                    let h = Arc::new(kstore.open_hierarchy().await?);
                    let vs: Arc<dyn ZarrStore> = Arc::new(kstore);
                    (
                        ByteStoreZarrAdapter::Virtual(Arc::clone(&vs)),
                        h,
                        Some(vs),
                        None,
                        base_validator,
                    )
                } else {
                    let root = fs.root().to_path_buf();
                    let h = Arc::new(ZarrHierarchy::open(&adapter).await?);
                    let base_validator = local_store_validator(&root, &h);
                    let (h, vs_opt, reval_opt) =
                        maybe_upgrade_kerchunk_parquet(&adapter, url, h).await?;
                    let out_s = match &vs_opt {
                        Some(vs) => ByteStoreZarrAdapter::Virtual(Arc::clone(vs)),
                        None => adapter,
                    };
                    (out_s, h, vs_opt, reval_opt, base_validator)
                };
            let validator = effective_validator(&base_validator, parquet_revalidator.as_ref());
            caches.metrics.stores_opened.fetch_add(1, Ordering::Relaxed);
            let stamp = caches.hierarchies.next_stamp();
            caches.hierarchies.insert_if_epoch(
                start_epoch,
                url.to_string(),
                CachedZarrStore {
                    hierarchy: Arc::clone(&hierarchy),
                    virtual_store,
                    parquet_revalidator,
                    base_validator,
                    validator: validator.clone(),
                    freshness: StoreFreshness::MutableStore,
                    #[cfg_attr(target_arch = "wasm32", allow(clippy::arc_with_non_send_sync))]
                    geo_cache: Arc::new(ZarrGeoCache::default()),
                    fetched_at: Timestamp::now(),
                    last_used: AtomicU64::new(stamp),
                },
                store.zarr_max_open_uris(),
            );
            Ok((out_store, hierarchy, validator))
        }
        ByteStoreZarrAdapter::ByteStore {
            base_uri,
            store: inner_store,
            is_remote,
            ..
        } => {
            let ttl = inner_store.zarr_remote_cache_ttl();
            let default_rkey = format!("{url}#ref:{}", ice_ref.cache_key_suffix());
            if caches.refs.get_fresh(&default_rkey, *is_remote, ttl).is_some() {
                return Box::pin(open_icechunk_store(store, caches, url, adapter, ice_ref)).await;
            }
            if (!*is_remote || ttl > Duration::ZERO)
                && let Some(hit) = caches.hierarchies.get_if(url, |entry| {
                    if *is_remote && entry.fetched_at.elapsed() >= ttl {
                        return None;
                    }
                    caches.hierarchies.touch(entry);
                    let out_store = match &entry.virtual_store {
                        Some(vs) => ByteStoreZarrAdapter::Virtual(Arc::clone(vs)),
                        None => adapter.with_cache_scope(&entry.validator),
                    };
                    Some((
                        out_store,
                        Arc::clone(&entry.hierarchy),
                        entry.validator.clone(),
                    ))
                })
            {
                return Ok(hit);
            }

            let _guard = caches.hierarchies.lock_inflight(url).await;

            if (!*is_remote || ttl > Duration::ZERO)
                && let Some(hit) = caches.hierarchies.get_if(url, |entry| {
                    if *is_remote && entry.fetched_at.elapsed() >= ttl {
                        return None;
                    }
                    caches.hierarchies.touch(entry);
                    let out_store = match &entry.virtual_store {
                        Some(vs) => ByteStoreZarrAdapter::Virtual(Arc::clone(vs)),
                        None => adapter.with_cache_scope(&entry.validator),
                    };
                    Some((
                        out_store,
                        Arc::clone(&entry.hierarchy),
                        entry.validator.clone(),
                    ))
                })
            {
                return Ok(hit);
            }
            let start_epoch = caches.hierarchies.clear_epoch();

            let mut remote_validator = String::new();
            if *is_remote {
                if cogzilla_zarr::is_kerchunk_json_path(base_uri) {
                    if let Some(v) = inner_store.zarr_head_validator(base_uri).await {
                        remote_validator = format!("kerchunk:{v}");
                    }
                } else {
                    for meta_name in ["zarr.json", ".zmetadata"] {
                        if let Some(v) = inner_store
                            .zarr_head_validator(&format!("{base_uri}/{meta_name}"))
                            .await
                        {
                            remote_validator = format!("{meta_name}:{v}");
                            break;
                        }
                    }
                }
            }

            if !remote_validator.is_empty() {
                let parq_reval = caches.hierarchies.get_if(url, |entry| {
                    if entry.base_validator != remote_validator {
                        return None;
                    }
                    entry.parquet_revalidator.clone()
                });
                if let Some(reval) = parq_reval {
                    reval.revalidate_refs().await;
                    let validator = effective_validator(&remote_validator, Some(&reval));
                    if let Some(hit) = caches.hierarchies.get_mut_if(url, |entry| {
                        if entry.base_validator != remote_validator
                            || !entry
                                .parquet_revalidator
                                .as_ref()
                                .is_some_and(|cur| Arc::ptr_eq(cur, &reval))
                        {
                            return None;
                        }
                        if entry.validator != validator {
                            entry.validator = validator.clone();
                            #[cfg_attr(
                                target_arch = "wasm32",
                                allow(clippy::arc_with_non_send_sync)
                            )]
                            {
                                entry.geo_cache = Arc::new(ZarrGeoCache::default());
                            }
                        }
                        entry.fetched_at = Timestamp::now();
                        caches.hierarchies.touch(entry);
                        let out_store = match &entry.virtual_store {
                            Some(vs) => ByteStoreZarrAdapter::Virtual(Arc::clone(vs)),
                            None => adapter.with_cache_scope(&entry.base_validator),
                        };
                        Some((out_store, Arc::clone(&entry.hierarchy), validator.clone()))
                    }) {
                        return Ok(hit);
                    }
                } else if let Some(hit) = caches.hierarchies.get_mut_if(url, |entry| {
                    if entry.base_validator != remote_validator {
                        return None;
                    }
                    entry.fetched_at = Timestamp::now();
                    caches.hierarchies.touch(entry);
                    // On ordinary mutable Zarr stores, root metadata ETag validates the
                    // hierarchy but does NOT freeze individual chunks, shards, or coordinate
                    // arrays (#1703). Advance a fresh data generation AND rotate the coordinate
                    // cache after TTL expiry while still reusing the parsed hierarchy. The adapter
                    // keeps an object's cached bytes once the origin confirms its `ETag`.
                    if entry.virtual_store.is_none()
                        && entry.freshness == StoreFreshness::MutableStore
                    {
                        let seq = STORE_GENERATION_SEQ.fetch_add(1, Ordering::Relaxed);
                        entry.validator = data_generation_scope(&remote_validator, seq);
                        #[cfg_attr(
                            target_arch = "wasm32",
                            allow(clippy::arc_with_non_send_sync)
                        )]
                        {
                            entry.geo_cache = Arc::new(ZarrGeoCache::default());
                        }
                    }
                    let out_store = match &entry.virtual_store {
                        Some(vs) => ByteStoreZarrAdapter::Virtual(Arc::clone(vs)),
                        None => adapter.with_cache_scope(&entry.validator),
                    };
                    Some((
                        out_store,
                        Arc::clone(&entry.hierarchy),
                        entry.validator.clone(),
                    ))
                }) {
                    return Ok(hit);
                }
            }

            let base_validator = if !remote_validator.is_empty() {
                remote_validator
            } else if *is_remote {
                let seq = STORE_GENERATION_SEQ.fetch_add(1, Ordering::Relaxed);
                format!("http:gen:{seq}")
            } else {
                let seq = STORE_GENERATION_SEQ.fetch_add(1, Ordering::Relaxed);
                format!("mem:gen:{seq}")
            };
            let cold_mgen = STORE_GENERATION_SEQ.fetch_add(1, Ordering::Relaxed);
            let mutable_data_validator = data_generation_scope(&base_validator, cold_mgen);
            let scoped_adapter = adapter.with_cache_scope(&mutable_data_validator);
            let open_res =
                Box::pin(open_byte_store_hierarchy(&scoped_adapter, base_uri, inner_store)).await;
            let (hierarchy, virtual_store, parquet_revalidator) = match open_res {
                Ok(triple) => triple,
                Err(ZarrError::NotAZarrStore { .. })
                    if cogzilla_zarr::icechunk::looks_like_icechunk(&adapter.uncached(), ice_ref)
                        .await =>
                {
                    let backing_clone = adapter.clone();
                    drop(_guard);
                    return Box::pin(open_icechunk_store(
                        store,
                        caches,
                        url,
                        backing_clone,
                        ice_ref,
                    ))
                    .await;
                }
                Err(e) => {
                    return Err(e);
                }
            };
            caches.metrics.stores_opened.fetch_add(1, Ordering::Relaxed);
            let validator = if virtual_store.is_none() {
                mutable_data_validator
            } else {
                effective_validator(&base_validator, parquet_revalidator.as_ref())
            };
            let max_open = inner_store.zarr_max_open_uris();
            let out_store = match &virtual_store {
                Some(vs) => ByteStoreZarrAdapter::Virtual(Arc::clone(vs)),
                None => scoped_adapter,
            };
            let stamp = caches.hierarchies.next_stamp();
            caches.hierarchies.insert_if_epoch(
                start_epoch,
                url.to_string(),
                CachedZarrStore {
                    hierarchy: Arc::clone(&hierarchy),
                    virtual_store,
                    parquet_revalidator,
                    base_validator,
                    validator: validator.clone(),
                    freshness: StoreFreshness::MutableStore,
                    #[cfg_attr(target_arch = "wasm32", allow(clippy::arc_with_non_send_sync))]
                    geo_cache: Arc::new(ZarrGeoCache::default()),
                    fetched_at: Timestamp::now(),
                    last_used: AtomicU64::new(stamp),
                },
                max_open,
            );
            Ok((out_store, hierarchy, validator))
        }
    }
}

/// Collect current freshness validators (`mtime_ns:size` or ETag) for cached/live Zarr store URIs.
pub async fn zarr_validators_hash<S: ZarrByteStore>(
    store: &S,
    caches: &Arc<ZarrCaches>,
    urls: &[String],
) -> Option<String> {
    if urls.is_empty() {
        return None;
    }
    let mut parts = Vec::with_capacity(urls.len());
    for u in urls {
        if let Ok((_, _, validator)) = open_store_and_hierarchy_url(store, caches, u).await {
            parts.push(validator);
        }
    }
    (!parts.is_empty()).then(|| parts.join(","))
}

#[cfg(all(test, feature = "native-io", not(target_arch = "wasm32")))]
mod tests {
    use super::*;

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
        let err = read_local_file_capped(&over_file.0, "over", cap)
            .expect_err("cap + 1 must be rejected");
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

    struct TempDirGuard(std::path::PathBuf);

    impl TempDirGuard {
        fn new(name: &str) -> Self {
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
        std::fs::write(v2.0.join("v/.zattrs"), br#"{"_ARRAY_DIMENSIONS":["t","x"]}"#).unwrap();
        std::fs::write(v2.0.join("v/0.0"), vec![0u8; 16]).unwrap();

        let fs_v2 = cogzilla_zarr::FsStore::new(&v2.0);
        let h_v2 = ZarrHierarchy::open(&fs_v2).await.unwrap();
        assert_eq!(h_v2.open_mode, cogzilla_zarr::OpenMode::V2Walked);
        let val1 = local_store_validator(&v2.0, &h_v2);
        assert!(val1.starts_with("fs:v2walk:"), "unexpected validator: {val1}");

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
        assert_ne!(val2, val1, "v/.zarray edit must invalidate v2walk validator");

        // Per-array .zattrs edit must also change metadata validator.
        std::fs::write(
            v2.0.join("v/.zattrs"),
            br#"{"_ARRAY_DIMENSIONS":["t","x"],"units":"K"}"#,
        )
        .unwrap();
        let val3 = local_store_validator(&v2.0, &h_v2);
        assert_ne!(val3, val2, "v/.zattrs edit must invalidate v2walk validator");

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
        assert!(v3_val1.starts_with("fs:v3walk:"), "unexpected validator: {v3_val1}");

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
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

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

        let v1_c0: Vec<u8> = [1.0f32, 2.0].into_iter().flat_map(f32::to_le_bytes).collect();
        let v1_c1: Vec<u8> = [3.0f32, 4.0].into_iter().flat_map(f32::to_le_bytes).collect();
        let v2_c0: Vec<u8> = [100.0f32, 200.0].into_iter().flat_map(f32::to_le_bytes).collect();
        let v2_c1: Vec<u8> = [300.0f32, 400.0].into_iter().flat_map(f32::to_le_bytes).collect();

        let shard_v1 = build_shard(&v1_c0, &v1_c1, false);
        let shard_v2 = build_shard(&v2_c0, &v2_c1, true);
        assert_eq!(shard_v1.len(), shard_v2.len());

        let shard_state = Arc::new(Mutex::new(("\"shard-v1\"".to_string(), shard_v1)));
        let shard_v2_arc = Arc::new(shard_v2);
        let swapped_once = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let precondition_failed_count = Arc::new(AtomicUsize::new(0));

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let zj = zarr_json.clone();
        let ss = Arc::clone(&shard_state);
        let sv2 = Arc::clone(&shard_v2_arc);
        let sw = Arc::clone(&swapped_once);
        let pf = Arc::clone(&precondition_failed_count);
        let srv = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let zj = zj.clone();
                let ss = Arc::clone(&ss);
                let sv2 = Arc::clone(&sv2);
                let sw = Arc::clone(&sw);
                let pf = Arc::clone(&pf);
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 4096];
                    let n = match sock.read(&mut buf).await {
                        Ok(n) if n > 0 => n,
                        _ => return,
                    };
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let first_line = req.lines().next().unwrap_or("");
                    let mut parts = first_line.split_whitespace();
                    let method = parts.next().unwrap_or("GET");
                    let path = parts.next().unwrap_or("/");
                    let mut range_hdr: Option<String> = None;
                    let mut if_match: Option<String> = None;
                    for line in req.lines().skip(1) {
                        if let Some((k, v)) = line.split_once(':') {
                            if k.eq_ignore_ascii_case("range") {
                                range_hdr = Some(v.trim().to_string());
                            } else if k.eq_ignore_ascii_case("if-match") {
                                if_match = Some(v.trim().to_string());
                            }
                        }
                    }

                    if path == "/store/zarr.json" {
                        let body = if method == "HEAD" { Vec::new() } else { zj };
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nETag: \"root-fixed\"\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        );
                        let _ = sock.write_all(resp.as_bytes()).await;
                        let _ = sock.write_all(&body).await;
                        return;
                    }

                    if path == "/store/c/0/0" {
                        // Gate shard replacement between index suffix read (`bytes=-N`) and
                        // inner-chunk payload range read (`bytes=start-end`).
                        let is_suffix = range_hdr
                            .as_deref()
                            .is_some_and(|r| r.starts_with("bytes=-"));
                        if !is_suffix && !sw.swap(true, Ordering::SeqCst) {
                            *ss.lock().unwrap() = ("\"shard-v2\"".to_string(), (*sv2).clone());
                        }
                        let (etag, data) = ss.lock().unwrap().clone();
                        if let Some(ref cond) = if_match
                            && cond != &etag
                        {
                            pf.fetch_add(1, Ordering::SeqCst);
                            let resp = format!(
                                "HTTP/1.1 412 Precondition Failed\r\nETag: {etag}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                            );
                            let _ = sock.write_all(resp.as_bytes()).await;
                            return;
                        }
                        if let Some(ref rh) = range_hdr
                            && let Some(spec) = rh.strip_prefix("bytes=")
                        {
                            let total = data.len();
                            let (s, e_incl) = if let Some(suf) = spec.strip_prefix('-') {
                                let n: usize = suf.parse().unwrap_or(0);
                                let start = total.saturating_sub(n);
                                (start, total - 1)
                            } else {
                                let (a, b) = spec.split_once('-').unwrap();
                                (a.parse::<usize>().unwrap(), b.parse::<usize>().unwrap())
                            };
                            let slice = &data[s..=e_incl];
                            let resp = format!(
                                "HTTP/1.1 206 Partial Content\r\nETag: {etag}\r\nContent-Range: bytes {s}-{e_incl}/{total}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                slice.len()
                            );
                            let _ = sock.write_all(resp.as_bytes()).await;
                            let _ = sock.write_all(slice).await;
                            return;
                        }
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nETag: {etag}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            data.len()
                        );
                        let _ = sock.write_all(resp.as_bytes()).await;
                        let _ = sock.write_all(&data).await;
                        return;
                    }

                    let _ = sock
                        .write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                        .await;
                });
            }
        });

        let mut cog_store = CogStore::new(1024 * 1024);
        cog_store.remote_cache_ttl = Duration::ZERO;
        let caches = Arc::new(ZarrCaches::default());
        let url = format!("http://{addr}/store");

        let (adapter, hierarchy, val1) =
            open_store_and_hierarchy_url(&cog_store, &caches, &url)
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
    #[tokio::test]
    async fn mutable_zarr_rotates_data_gen_and_geo_cache_on_cold_open_and_ttl_renewal_1703() {
        use std::sync::Mutex;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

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
        let zmeta_bytes = serde_json::to_vec(&zmeta).unwrap();
        let lon_bytes: Vec<u8> = [0.0f64, 1.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let lat_v1: Vec<u8> = [10.0f64, 20.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let lat_v2: Vec<u8> = [50.0f64, 60.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let lat_state = Arc::new(Mutex::new(lat_v1));

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let lat_srv = Arc::clone(&lat_state);
        let zmeta_srv = zmeta_bytes.clone();
        let lon_srv = lon_bytes.clone();
        let srv = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let lat_c = Arc::clone(&lat_srv);
                let zmeta_c = zmeta_srv.clone();
                let lon_c = lon_srv.clone();
                tokio::spawn(async move {
                    let mut buf = [0u8; 4096];
                    let n = sock.read(&mut buf).await.unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let first = req.lines().next().unwrap_or("");
                    let mut parts = first.split_whitespace();
                    let method = parts.next().unwrap_or("GET");
                    let path = parts.next().unwrap_or("/");

                    let reply: Option<(Vec<u8>, &str)> = match path {
                        "/store/.zmetadata" => Some((zmeta_c, "\"fixed-zmeta\"")),
                        "/store/lat/0" => Some((lat_c.lock().unwrap().clone(), "\"lat-tag\"")),
                        "/store/lon/0" => Some((lon_c, "\"lon-tag\"")),
                        _ => None,
                    };
                    if let Some((body, etag)) = reply {
                        let send_body = if method == "HEAD" { &[][..] } else { &body[..] };
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nETag: {etag}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        );
                        let _ = sock.write_all(resp.as_bytes()).await;
                        let _ = sock.write_all(send_body).await;
                        return;
                    }
                    let _ = sock
                        .write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                        .await;
                });
            }
        });

        let mut cog_store = cogzilla_io::CogStore::new(1024 * 1024);
        cog_store.remote_cache_ttl = Duration::ZERO;
        let caches = Arc::new(ZarrCaches::default());
        let url = format!("http://{addr}/store");

        // 1. Cold open gets a fresh `#mgen:` data generation and resolves lat=[10, 20].
        let (adapter1, h1, val1) = open_store_and_hierarchy_url(&cog_store, &caches, &url)
            .await
            .expect("cold open");
        assert!(val1.contains("#mgen:"), "cold open must allocate data gen: {val1}");
        let g1 = h1.group(None).unwrap();
        let meta1 = h1.array("temp").unwrap();
        let geo1 = caches
            .resolve_geo_cached(&crate::zarr::cache::ZarrGeoResolveParams {
                url: Some(&url),
                validator: &val1,
                store: &adapter1,
                group: &g1,
                group_path: None,
                variable: "temp",
                meta: meta1,
            })
            .await
            .expect("geo1");
        assert!(
            (geo1.bounds[1] - 5.0).abs() < 1e-6 && (geo1.bounds[3] - 25.0).abs() < 1e-6,
            "expected v1 lat bounds [5, 25], got {:?}",
            geo1.bounds
        );

        // 2. Rewrite lat chunk in place while keeping `.zmetadata` ETag fixed.
        *lat_state.lock().unwrap() = lat_v2;

        // 3. TTL renewal advances data generation AND rotates geo_cache so new lat=[50, 60] is read!
        let (adapter2, h2, val2) = open_store_and_hierarchy_url(&cog_store, &caches, &url)
            .await
            .expect("ttl renewal open");
        assert_ne!(val1, val2);
        let g2 = h2.group(None).unwrap();
        let meta2 = h2.array("temp").unwrap();
        let geo2 = caches
            .resolve_geo_cached(&crate::zarr::cache::ZarrGeoResolveParams {
                url: Some(&url),
                validator: &val2,
                store: &adapter2,
                group: &g2,
                group_path: None,
                variable: "temp",
                meta: meta2,
            })
            .await
            .expect("geo2");
        assert!(
            (geo2.bounds[1] - 45.0).abs() < 1e-6 && (geo2.bounds[3] - 65.0).abs() < 1e-6,
            "coordinate cache must rotate on mutable Zarr TTL renewal; expected [45, 65], got {:?}",
            geo2.bounds
        );

        srv.abort();
    }

    /// HTTP origin whose objects can be overwritten, with `ETag`s if `etags` is set.
    #[derive(Clone)]
    struct MutableOrigin {
        objects: Arc<std::sync::Mutex<std::collections::HashMap<String, Vec<u8>>>>,
        /// Path, status and body size of every `GET`.
        gets: Arc<std::sync::Mutex<Vec<(String, u16, usize)>>>,
        etags: bool,
    }

    impl MutableOrigin {
        async fn start(etags: bool) -> (Self, String) {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("http://{}/store", listener.local_addr().unwrap());
            let origin = Self {
                objects: Arc::default(),
                gets: Arc::default(),
                etags,
            };
            let served = origin.clone();
            tokio::spawn(async move {
                while let Ok((mut sock, _)) = listener.accept().await {
                    let served = served.clone();
                    tokio::spawn(async move {
                        use tokio::io::{AsyncReadExt, AsyncWriteExt};
                        let mut buf = vec![0u8; 4096];
                        let n = sock.read(&mut buf).await.unwrap_or(0);
                        let resp = served.respond(&String::from_utf8_lossy(&buf[..n]));
                        let _ = sock.write_all(&resp).await;
                    });
                }
            });
            (origin, url)
        }

        fn put(&self, key: &str, bytes: &[u8]) {
            let path = format!("/store/{key}");
            self.objects.lock().unwrap().insert(path, bytes.to_vec());
        }

        fn respond(&self, req: &str) -> Vec<u8> {
            let mut request_line = req.split_whitespace();
            let method = request_line.next().unwrap_or("");
            let path = request_line.next().unwrap_or("").to_string();
            let header = |name: &str| {
                req.lines()
                    .filter_map(|l| l.split_once(':'))
                    .find(|(k, _)| k.eq_ignore_ascii_case(name))
                    .map(|(_, v)| v.trim().to_string())
            };
            let object = self.objects.lock().unwrap().get(&path).cloned();
            let mut headers = String::new();
            let (status, mut body) = match object {
                None => (404, Vec::new()),
                Some(data) => {
                    let sum = data.iter().fold(7u64, |h, &b| h * 31 % 1_000_003 + u64::from(b));
                    let etag = format!("\"{sum}\"");
                    if self.etags {
                        headers = format!("ETag: {etag}\r\n");
                    }
                    if header("if-none-match").is_some_and(|v| v == etag) {
                        (304, Vec::new())
                    } else if header("if-match").is_some_and(|v| v != etag) {
                        (412, Vec::new())
                    } else if let Some(range) = header("range") {
                        let (a, b) = range["bytes=".len()..].split_once('-').unwrap();
                        let (start, end) = match a.parse::<usize>() {
                            Ok(a) => (a, (b.parse::<usize>().unwrap() + 1).min(data.len())),
                            Err(_) => {
                                let suffix: usize = b.parse().unwrap();
                                (data.len().saturating_sub(suffix), data.len())
                            }
                        };
                        headers += &format!(
                            "Content-Range: bytes {start}-{}/{}\r\n",
                            end - 1,
                            data.len()
                        );
                        (206, data[start..end].to_vec())
                    } else {
                        (200, data)
                    }
                }
            };
            let len = body.len();
            if method == "HEAD" {
                body.clear();
            } else {
                self.gets.lock().unwrap().push((path, status, len));
            }
            let head =
                format!("HTTP/1.1 {status} X\r\n{headers}Content-Length: {len}\r\nConnection: close\r\n\r\n");
            [head.into_bytes(), body].concat()
        }

        fn take_gets(&self) -> Vec<(String, u16, usize)> {
            std::mem::take(&mut *self.gets.lock().unwrap())
        }
    }

    const PLAIN_ZARR_JSON: &[u8] = br#"{"zarr_format":3,"node_type":"array","shape":[4],"data_type":"uint8","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[4]}},"chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},"fill_value":0,"codecs":[{"name":"bytes"}],"dimension_names":["x"]}"#;

    /// Everything a store read can keep: a whole object, a shard index with its payload range, and
    /// a small shard fetched in one speculative read. The store is reopened with a TTL of zero, so
    /// each call is the first read after a TTL expiry.
    async fn read_after_ttl_expiry(
        store: &cogzilla_io::CogStore,
        caches: &Arc<ZarrCaches>,
        url: &str,
    ) -> [Vec<u8>; 4] {
        let (adapter, _, _) = open_store_and_hierarchy_url(store, caches, url)
            .await
            .unwrap();
        let chunk = adapter.get("c/0").await.unwrap().unwrap();
        let (index, _, validator) = adapter
            .get_suffix_with_size_and_validator("shard", 4)
            .await
            .unwrap()
            .unwrap();
        let payload = adapter
            .get_range_validated("shard", 0, 8, validator.as_deref())
            .await
            .unwrap()
            .unwrap();
        let small = adapter
            .get_shard_index_tail("small", 4, 1, 1, 16)
            .await
            .unwrap()
            .unwrap();
        [chunk, index, payload, small.raw]
    }

    #[tokio::test]
    async fn unchanged_objects_survive_ttl_expiry_and_overwritten_ones_do_not() {
        let (origin, url) = MutableOrigin::start(true).await;
        origin.put("zarr.json", PLAIN_ZARR_JSON);
        origin.put("c/0", b"aaaa");
        origin.put("shard", b"payload1idx1");
        origin.put("small", b"whole1idx1");
        let mut store = cogzilla_io::CogStore::new(1024 * 1024);
        store.remote_cache_ttl = Duration::ZERO;
        let caches = Arc::new(ZarrCaches::default());

        let first = read_after_ttl_expiry(&store, &caches, &url).await;
        assert_eq!(first, [&b"aaaa"[..], b"idx1", b"payload1", b"whole1idx1"]);
        origin.take_gets();

        // Nothing changed: one 304 per object, no bytes.
        for _ in 0..2 {
            assert_eq!(read_after_ttl_expiry(&store, &caches, &url).await, first);
            let revalidated = ["c/0", "shard", "small"].map(|k| (format!("/store/{k}"), 304, 0));
            assert_eq!(origin.take_gets(), revalidated);
        }

        // Same sizes and the same `zarr.json`: only the objects' own `ETag`s tell.
        origin.put("c/0", b"bbbb");
        origin.put("shard", b"payload2idx2");
        origin.put("small", b"whole2idx2");
        let second = read_after_ttl_expiry(&store, &caches, &url).await;
        assert_eq!(second, [&b"bbbb"[..], b"idx2", b"payload2", b"whole2idx2"]);
        origin.take_gets();
        assert_eq!(read_after_ttl_expiry(&store, &caches, &url).await, second);
        assert!(origin.take_gets().iter().all(|g| g.1 == 304));
    }

    #[tokio::test]
    async fn objects_without_validators_are_read_again_after_ttl_expiry() {
        let (origin, url) = MutableOrigin::start(false).await;
        origin.put("zarr.json", PLAIN_ZARR_JSON);
        origin.put("c/0", b"aaaa");
        origin.put("shard", b"payload1idx1");
        origin.put("small", b"whole1idx1");
        let mut store = cogzilla_io::CogStore::new(1024 * 1024);
        store.remote_cache_ttl = Duration::ZERO;
        let caches = Arc::new(ZarrCaches::default());

        read_after_ttl_expiry(&store, &caches, &url).await;
        origin.put("c/0", b"bbbb");
        origin.put("shard", b"payload2idx2");
        origin.put("small", b"whole2idx2");
        assert_eq!(
            read_after_ttl_expiry(&store, &caches, &url).await,
            [&b"bbbb"[..], b"idx2", b"payload2", b"whole2idx2"]
        );
    }
}
