//! Opening, caching, and freshness validation for Zarr / Kerchunk / Icechunk stores.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use cogzilla_zarr::{IcechunkRef, IcechunkStore, ZarrError, ZarrHierarchy, ZarrStore};

use crate::zarr::cache::{CachedZarrStore, Timestamp, ZarrCaches, ZarrGeoCache};

use super::store_adapter::{ByteStoreZarrAdapter, ZarrByteStore, map_io_err};

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
fn local_file_validator(path: &std::path::Path) -> String {
    match std::fs::metadata(path) {
        Ok(m) => {
            let ns = m
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            format!("fs:file:{ns}:{}", m.len())
        }
        Err(_) => "fs:none".to_string(),
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
fn local_store_validator(root: &std::path::Path) -> String {
    for rel in ["zarr.json", ".zmetadata", ".zgroup", ".zarray"] {
        if let Ok(m) = std::fs::metadata(root.join(rel)) {
            let ns = m
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            return format!("fs:{rel}:{ns}:{}", m.len());
        }
    }
    "fs:none".to_string()
}

async fn maybe_upgrade_kerchunk_parquet<S: ZarrByteStore>(
    store: &ByteStoreZarrAdapter<S>,
    manifest_uri: &str,
    hierarchy: Arc<ZarrHierarchy>,
) -> Result<(Arc<ZarrHierarchy>, Option<Arc<dyn ZarrStore>>), ZarrError> {
    if hierarchy.open_mode == cogzilla_zarr::OpenMode::V2Consolidated
        && let Some(zmeta_bytes) = store.get(".zmetadata").await?
        && super::kerchunk_parquet::is_kerchunk_parquet_store(manifest_uri, &zmeta_bytes)
    {
        let pstore = super::kerchunk_parquet::ParquetRefStore::from_zmetadata_bytes(
            store.clone(),
            manifest_uri,
            &zmeta_bytes,
        )?;
        let h = Arc::new(pstore.hierarchy().clone());
        let vs: Arc<dyn ZarrStore> = Arc::new(pstore);
        return Ok((h, Some(vs)));
    }
    Ok((hierarchy, None))
}

async fn open_byte_store_hierarchy<S: ZarrByteStore>(
    adapter: &ByteStoreZarrAdapter<S>,
    base_uri: &str,
    store: &S,
) -> Result<(Arc<ZarrHierarchy>, Option<Arc<dyn ZarrStore>>), ZarrError> {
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
        return Ok((hierarchy, Some(vs)));
    }
    let hierarchy = Arc::new(ZarrHierarchy::open(adapter).await?);
    maybe_upgrade_kerchunk_parquet(adapter, base_uri, hierarchy).await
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
                let sid = cogzilla_zarr::icechunk::resolve_snapshot_id(&backing, ice_ref).await?;
                caches
                    .refs
                    .insert(rkey, sid.clone(), ice_ref.is_immutable());
                sid
            }
        }
    };

    let hkey = format!("{url}#snap:{snapshot_id}");
    if let Some(hit) = caches.hierarchies.get_if(&hkey, |entry| {
        let vs = entry.virtual_store.as_ref()?;
        caches.hierarchies.touch(entry);
        Some((
            ByteStoreZarrAdapter::Virtual(Arc::clone(vs)),
            Arc::clone(&entry.hierarchy),
            entry.validator.clone(),
        ))
    }) {
        return Ok(hit);
    }

    let open_lock = caches.hierarchies.acquire_lock(&hkey);
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    let _guard = open_lock.lock().await;
    if let Some(hit) = caches.hierarchies.get_if(&hkey, |entry| {
        let vs = entry.virtual_store.as_ref()?;
        caches.hierarchies.touch(entry);
        Some((
            ByteStoreZarrAdapter::Virtual(Arc::clone(vs)),
            Arc::clone(&entry.hierarchy),
            entry.validator.clone(),
        ))
    }) {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        drop(_guard);
        caches.hierarchies.release_lock(&hkey, &open_lock);
        return Ok(hit);
    }

    let backing_arc: Arc<dyn ZarrStore> = Arc::new(backing);
    let ice = match IcechunkStore::open_snapshot(backing_arc, &snapshot_id).await {
        Ok(i) => i,
        Err(e) => {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            drop(_guard);
            caches.hierarchies.release_lock(&hkey, &open_lock);
            return Err(e);
        }
    };
    let hierarchy = ice.hierarchy();
    let vstore: Arc<dyn ZarrStore> = ice;
    let validator = format!("icechunk:{snapshot_id}");
    caches.metrics.stores_opened.fetch_add(1, Ordering::Relaxed);
    let stamp = caches.hierarchies.next_stamp();
    caches.hierarchies.insert_and_evict(
        hkey.clone(),
        CachedZarrStore {
            hierarchy: Arc::clone(&hierarchy),
            virtual_store: Some(Arc::clone(&vstore)),
            validator: validator.clone(),
            geo_cache: Arc::new(ZarrGeoCache::default()),
            fetched_at: Timestamp::now(),
            last_used: AtomicU64::new(stamp),
        },
        store.zarr_max_open_uris(),
    );
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    drop(_guard);
    caches.hierarchies.release_lock(&hkey, &open_lock);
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
            let validator = match single_file {
                Some(file_path) => local_file_validator(file_path),
                None => local_store_validator(fs.root()),
            };
            if single_file.is_none()
                && validator == "fs:none"
                && cogzilla_zarr::icechunk::looks_like_icechunk(&adapter, ice_ref).await
            {
                return Box::pin(open_icechunk_store(store, caches, url, adapter, ice_ref)).await;
            }
            if let Some(hit) = caches.hierarchies.get_if(url, |entry| {
                if entry.validator != validator {
                    return None;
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
            let (out_store, hierarchy, virtual_store) = if let Some(file_path) = single_file {
                let path_owned = file_path.to_path_buf();
                let url_owned = url.to_string();
                let bytes = tokio::task::spawn_blocking(move || -> Result<Vec<u8>, ZarrError> {
                    let meta = std::fs::metadata(&path_owned).map_err(|e| ZarrError::Io {
                        key: url_owned.clone(),
                        message: e.to_string(),
                    })?;
                    if meta.len() > cogzilla_zarr::MAX_KERCHUNK_MANIFEST_BYTES as u64 {
                        return Err(ZarrError::CapExceeded {
                            kind: "kerchunk_manifest_bytes",
                            computed: usize::try_from(meta.len()).unwrap_or(usize::MAX),
                            cap: cogzilla_zarr::MAX_KERCHUNK_MANIFEST_BYTES,
                        });
                    }
                    std::fs::read(&path_owned).map_err(|e| ZarrError::Io {
                        key: url_owned,
                        message: e.to_string(),
                    })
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
                (ByteStoreZarrAdapter::Virtual(Arc::clone(&vs)), h, Some(vs))
            } else {
                let h = Arc::new(ZarrHierarchy::open(&adapter).await?);
                let (h, vs_opt) = maybe_upgrade_kerchunk_parquet(&adapter, url, h).await?;
                let out_s = match &vs_opt {
                    Some(vs) => ByteStoreZarrAdapter::Virtual(Arc::clone(vs)),
                    None => adapter,
                };
                (out_s, h, vs_opt)
            };
            caches.metrics.stores_opened.fetch_add(1, Ordering::Relaxed);
            let stamp = caches.hierarchies.next_stamp();
            caches.hierarchies.insert_and_evict(
                url.to_string(),
                CachedZarrStore {
                    hierarchy: Arc::clone(&hierarchy),
                    virtual_store,
                    validator: validator.clone(),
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
            if (!*is_remote || ttl > Duration::ZERO)
                && let Some(hit) = caches.hierarchies.get_if(url, |entry| {
                    if *is_remote && entry.fetched_at.elapsed() >= ttl {
                        return None;
                    }
                    caches.hierarchies.touch(entry);
                    let out_store = match &entry.virtual_store {
                        Some(vs) => ByteStoreZarrAdapter::Virtual(Arc::clone(vs)),
                        None => adapter.clone(),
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

            let open_lock = caches.hierarchies.acquire_lock(url);
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            let _guard = open_lock.lock().await;

            if (!*is_remote || ttl > Duration::ZERO)
                && let Some(hit) = caches.hierarchies.get_if(url, |entry| {
                    if *is_remote && entry.fetched_at.elapsed() >= ttl {
                        return None;
                    }
                    caches.hierarchies.touch(entry);
                    let out_store = match &entry.virtual_store {
                        Some(vs) => ByteStoreZarrAdapter::Virtual(Arc::clone(vs)),
                        None => adapter.clone(),
                    };
                    Some((
                        out_store,
                        Arc::clone(&entry.hierarchy),
                        entry.validator.clone(),
                    ))
                })
            {
                #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
                drop(_guard);
                caches.hierarchies.release_lock(url, &open_lock);
                return Ok(hit);
            }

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

            if !remote_validator.is_empty()
                && let Some(hit) = caches.hierarchies.get_mut_if(url, |entry| {
                    if entry.validator != remote_validator {
                        return None;
                    }
                    entry.fetched_at = Timestamp::now();
                    caches.hierarchies.touch(entry);
                    let out_store = match &entry.virtual_store {
                        Some(vs) => ByteStoreZarrAdapter::Virtual(Arc::clone(vs)),
                        None => adapter.clone(),
                    };
                    Some((
                        out_store,
                        Arc::clone(&entry.hierarchy),
                        remote_validator.clone(),
                    ))
                })
            {
                #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
                drop(_guard);
                caches.hierarchies.release_lock(url, &open_lock);
                return Ok(hit);
            }

            let open_res = Box::pin(open_byte_store_hierarchy(&adapter, base_uri, inner_store)).await;
            let (hierarchy, virtual_store) = match open_res {
                Ok(pair) => pair,
                Err(ZarrError::NotAZarrStore { .. })
                    if cogzilla_zarr::icechunk::looks_like_icechunk(&adapter, ice_ref).await =>
                {
                    let backing_clone = adapter.clone();
                    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
                    drop(_guard);
                    caches.hierarchies.release_lock(url, &open_lock);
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
                    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
                    drop(_guard);
                    caches.hierarchies.release_lock(url, &open_lock);
                    return Err(e);
                }
            };
            caches.metrics.stores_opened.fetch_add(1, Ordering::Relaxed);
            let validator = if !remote_validator.is_empty() {
                remote_validator
            } else if *is_remote {
                format!(
                    "http:gen:{}",
                    caches.metrics.stores_opened.load(Ordering::Relaxed)
                )
            } else {
                format!(
                    "mem:gen:{}",
                    caches.metrics.stores_opened.load(Ordering::Relaxed)
                )
            };
            let max_open = inner_store.zarr_max_open_uris();
            let out_store = match &virtual_store {
                Some(vs) => ByteStoreZarrAdapter::Virtual(Arc::clone(vs)),
                None => adapter,
            };
            let stamp = caches.hierarchies.next_stamp();
            caches.hierarchies.insert_and_evict(
                url.to_string(),
                CachedZarrStore {
                    hierarchy: Arc::clone(&hierarchy),
                    virtual_store,
                    validator: validator.clone(),
                    geo_cache: Arc::new(ZarrGeoCache::default()),
                    fetched_at: Timestamp::now(),
                    last_used: AtomicU64::new(stamp),
                },
                max_open,
            );
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            drop(_guard);
            caches.hierarchies.release_lock(url, &open_lock);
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
