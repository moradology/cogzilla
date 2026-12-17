//! Opening, caching, and freshness validation for Zarr / Kerchunk / Icechunk stores.

use std::sync::Arc;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::time::Duration;

use cogzilla_io::ByteStore;

use cogzilla_zarr::{IcechunkRef, IcechunkStore, ZarrError, ZarrHierarchy, ZarrStore};

use crate::zarr::cache::{
    CachedSource, CachedZarrStore, DataGeneration, OpenId, RootObject, Timestamp, ZarrCaches,
    ZarrRootRevision, ZarrSourceRevision, next_store_generation,
};

use super::cache::ParquetRefsRevalidator;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use super::store_adapter::local_path_stamp;
use super::store_adapter::{ByteStoreZarrAdapter, map_io_err};

type OpenedHierarchy = (
    Arc<ZarrHierarchy>,
    Option<Arc<dyn ZarrStore>>,
    Option<Arc<dyn ParquetRefsRevalidator>>,
);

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
            let mut entries = vec![(".zgroup".to_string(), root_stamp)];
            if let Some(attrs) = local_path_stamp(&root.join(".zattrs")) {
                entries.push((".zattrs".to_string(), attrs));
            }
            walk_local_zarr_meta(root, "v2walk", entries, |path, child_rel, entries| {
                if let Some(za) = local_path_stamp(&path.join(".zarray")) {
                    entries.push((format!("{child_rel}/.zarray"), za));
                    if let Some(attrs) = local_path_stamp(&path.join(".zattrs")) {
                        entries.push((format!("{child_rel}/.zattrs"), attrs));
                    }
                    false
                } else if let Some(zg) = local_path_stamp(&path.join(".zgroup")) {
                    entries.push((format!("{child_rel}/.zgroup"), zg));
                    if let Some(attrs) = local_path_stamp(&path.join(".zattrs")) {
                        entries.push((format!("{child_rel}/.zattrs"), attrs));
                    }
                    true
                } else {
                    false
                }
            })
        }
        OpenMode::V2Unlistable | OpenMode::V3Unlistable => local_zarr_stale_validator(),
        OpenMode::V3Walked => {
            let Some(root_stamp) = local_path_stamp(&root.join("zarr.json")) else {
                return "fs:none".to_string();
            };
            walk_local_zarr_meta(
                root,
                "v3walk",
                vec![("zarr.json".to_string(), root_stamp)],
                |path, child_rel, entries| {
                    if let Some(zj) = local_path_stamp(&path.join("zarr.json")) {
                        entries.push((format!("{child_rel}/zarr.json"), zj));
                        matches!(hierarchy.nodes.get(child_rel), Some(ZarrNode::Group(_)))
                    } else {
                        false
                    }
                },
            )
        }
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
fn walk_local_zarr_meta(
    root: &std::path::Path,
    tag: &str,
    mut entries: Vec<(String, String)>,
    mut visit_dir: impl FnMut(&std::path::Path, &str, &mut Vec<(String, String)>) -> bool,
) -> String {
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
            let recurse = visit_dir(&path, &child_rel, &mut entries);
            if entries.len() > MAX_LOCAL_ZARR_META_ENTRIES {
                return local_zarr_stale_validator();
            }
            if recurse {
                if depth >= MAX_LOCAL_ZARR_META_DEPTH {
                    return local_zarr_stale_validator();
                }
                stack.push((path, child_rel, depth + 1));
            }
        }
    }
    entries.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    let hash = local_zarr_meta_hash(&entries);
    format!("fs:{tag}:{hash:016x}:{}", entries.len())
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

/// Returns `true` when `.zmetadata` (either `"record_size"` key or `.parq`/`.parquet` store path)
/// represents a Kerchunk Parquet store rather than a plain object-per-chunk Zarr v2 store.
pub fn is_kerchunk_parquet_store(store_uri: &str, zmetadata_bytes: &[u8]) -> bool {
    let base = store_uri
        .split(['?', '#'])
        .next()
        .unwrap_or(store_uri)
        .trim_end_matches('/')
        .to_ascii_lowercase();
    if base.ends_with(".parq") || base.ends_with(".parquet") {
        return true;
    }
    if let Ok(val) = serde_json::from_slice::<serde_json::Value>(zmetadata_bytes) {
        return val.get("record_size").is_some();
    }
    false
}

async fn maybe_upgrade_kerchunk_parquet<S: ByteStore>(
    store: &ByteStoreZarrAdapter<S>,
    manifest_uri: &str,
    hierarchy: Arc<ZarrHierarchy>,
) -> Result<OpenedHierarchy, ZarrError> {
    if hierarchy.open_mode == cogzilla_zarr::OpenMode::V2Consolidated
        && let Some(zmeta_bytes) = store.get(".zmetadata").await?
    {
        return maybe_upgrade_kerchunk_parquet_from_bytes(
            store,
            manifest_uri,
            hierarchy,
            &zmeta_bytes,
        );
    }
    Ok((hierarchy, None, None))
}

fn maybe_upgrade_kerchunk_parquet_from_bytes<S: ByteStore>(
    store: &ByteStoreZarrAdapter<S>,
    manifest_uri: &str,
    hierarchy: Arc<ZarrHierarchy>,
    zmeta_bytes: &[u8],
) -> Result<OpenedHierarchy, ZarrError> {
    #[cfg(not(feature = "parquet"))]
    let _ = store;
    if hierarchy.open_mode == cogzilla_zarr::OpenMode::V2Consolidated
        && is_kerchunk_parquet_store(manifest_uri, zmeta_bytes)
    {
        #[cfg(not(feature = "parquet"))]
        return Err(ZarrError::UnsupportedOperation {
            detail: "Kerchunk Parquet reference stores require the parquet feature".into(),
        });
        #[cfg(feature = "parquet")]
        {
            let inner = store.uncached_ranges();
            let validator: Arc<dyn super::kerchunk_parquet::ParquetKeyValidator> =
                Arc::new(inner.clone());
            let mut pstore = super::kerchunk_parquet::ParquetRefStore::from_zmetadata_bytes(
                inner,
                manifest_uri,
                zmeta_bytes,
            )?
            .with_key_validator(validator);
            pstore.working_mem = match store {
                #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
                ByteStoreZarrAdapter::Local { caches, .. } => Some(caches.working_mem.clone()),
                ByteStoreZarrAdapter::ByteStore { caches, .. } => Some(caches.working_mem.clone()),
                ByteStoreZarrAdapter::Virtual(_) => None,
            };
            let pstore = Arc::new(pstore);
            let h = Arc::new(pstore.hierarchy().clone());
            let vs: Arc<dyn ZarrStore> = Arc::clone(&pstore) as Arc<dyn ZarrStore>;
            let reval: Arc<dyn ParquetRefsRevalidator> = pstore;
            return Ok((h, Some(vs), Some(reval)));
        }
    }
    Ok((hierarchy, None, None))
}

fn format_conditional_root_validator(
    uri: &str,
    validator: Option<&cogzilla_io::RemoteValidator>,
    byte_len: usize,
) -> Option<String> {
    let v = validator.filter(|v| v.is_present())?;
    let http_uri = uri.strip_prefix("/vsicurl/").unwrap_or(uri);
    let scheme = if http_uri.starts_with("http://") || http_uri.starts_with("https://") {
        "http"
    } else {
        "cloud"
    };
    let et = v.etag.as_deref().unwrap_or("");
    let lm = v.last_modified.as_deref().unwrap_or("");
    Some(format!("{scheme}:{et}:{lm}:{byte_len}"))
}

async fn fetch_cold_root_meta<S: ByteStore>(
    store: &S,
    uri: &str,
    key: &str,
) -> Result<Option<(bytes::Bytes, Option<cogzilla_io::RemoteValidator>)>, ZarrError> {
    match store
        .get_object_conditional(uri, cogzilla_zarr::MAX_DECODED_CHUNK_BYTES, None)
        .await
    {
        Ok(cogzilla_io::ConditionalBytes::Modified { bytes, validator }) => {
            Ok(Some((bytes, validator)))
        }
        Ok(cogzilla_io::ConditionalBytes::NotModified) => Err(ZarrError::UpstreamError {
            key: cogzilla_io::redact_http_url(uri),
            detail: "304 Not Modified for an unconditional read".into(),
        }),
        Err(err) => map_io_err(key.to_string(), err),
    }
}

async fn open_byte_store_hierarchy<S: ByteStore>(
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
/// deterministic digest from those exact bytes so policy parsing and cache keys stay atomic.
async fn fetch_icechunk_config_bytes_and_digest<S: ByteStore>(
    backing: &ByteStoreZarrAdapter<S>,
) -> Result<(Option<Vec<u8>>, Option<Arc<str>>), ZarrError> {
    let bytes = backing.uncached().get("config.yaml").await?;
    let digest = bytes
        .as_deref()
        .map(|b| Arc::from(IcechunkStore::config_yaml_fingerprint(Some(b))));
    Ok((bytes, digest))
}

/// Open an Icechunk repository at `ice_ref`, caching both ref resolution (`ZarrRefCache`) and
/// snapshot hierarchies (`ZarrHierarchyCache`).
pub async fn open_icechunk_store<S: ByteStore>(
    store: &S,
    caches: &Arc<ZarrCaches>,
    url: &str,
    backing: ByteStoreZarrAdapter<S>,
    ice_ref: &IcechunkRef,
) -> Result<
    (
        ByteStoreZarrAdapter<S>,
        Arc<ZarrHierarchy>,
        ZarrSourceRevision,
    ),
    ZarrError,
> {
    let ttl = store.remote_cache_ttl();
    let mount_id = store.provider_mount_id(url);

    let snapshot_id = match ice_ref {
        IcechunkRef::Snapshot(s) => s.clone(),
        _ => {
            let rkey = match mount_id {
                Some(mid) => format!("{url}\0m={mid}#ref:{}", ice_ref.cache_key_suffix()),
                None => format!("{url}#ref:{}", ice_ref.cache_key_suffix()),
            };
            caches
                .refs
                .get_or_try_resolve(
                    &rkey,
                    backing.is_remote_store(),
                    ttl,
                    ice_ref.is_immutable(),
                    || async {
                        let uncached = backing.uncached();
                        cogzilla_zarr::icechunk::resolve_snapshot_id(&uncached, ice_ref).await
                    },
                )
                .await?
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
            if entry.mount_id != mount_id || entry.fetched_at.elapsed() >= ttl {
                return None;
            }
            entry.source().virtual_store()?;
            caches.hierarchies.touch(entry);
            Some(entry.hit(&backing))
        })
    {
        return Ok(hit);
    }

    // Serialize `config.yaml` probing with hierarchy publication under `lock_inflight(&hkey)` so
    // an older concurrent `config.yaml` fetch cannot overwrite a newer config after acquiring the
    // lock. Restart if a clear lands while probing `config.yaml`.
    let (cfg_bytes, expected_revision, guard) = loop {
        let guard = caches.hierarchies.lock_inflight(&hkey).await;
        let (cfg_bytes, cfg_digest) = fetch_icechunk_config_bytes_and_digest(&backing).await?;
        let expected_revision = ZarrSourceRevision::Icechunk {
            snapshot_id: Arc::from(snapshot_id.as_str()),
            config_digest: cfg_digest,
        };
        if let Some(hit) = caches.hierarchies.get_mut_if(&hkey, |entry| {
            if !entry.source().revision_eq(&expected_revision) {
                return None;
            }
            entry.source().virtual_store()?;
            entry.fetched_at = Timestamp::now();
            caches.hierarchies.touch(entry);
            Some(entry.hit(&backing))
        }) {
            return Ok(hit);
        }
        if caches.hierarchies.clear_epoch() == guard.epoch() {
            break (cfg_bytes, expected_revision, guard);
        }
    };

    let backing_arc: Arc<dyn ZarrStore> = Arc::new(backing);
    let ice = IcechunkStore::open_snapshot_with_config_bytes(
        backing_arc,
        &snapshot_id,
        cfg_bytes.as_deref(),
    )
    .await?;
    let hierarchy = ice.hierarchy();
    let vstore: Arc<dyn ZarrStore> = ice;
    let ZarrSourceRevision::Icechunk {
        snapshot_id,
        config_digest,
    } = expected_revision.clone()
    else {
        unreachable!("expected_revision is constructed as Icechunk above")
    };
    let revision = expected_revision;
    caches.metrics.stores_opened.fetch_add(1, Ordering::Relaxed);
    let stamp = caches.hierarchies.next_stamp();
    caches.hierarchies.insert_if_epoch(
        guard.epoch(),
        hkey.clone(),
        CachedZarrStore::new(
            Arc::clone(&hierarchy),
            CachedSource::Icechunk {
                store: Arc::clone(&vstore),
                snapshot_id,
                config_digest,
            },
            stamp,
        )
        .with_mount_id(mount_id),
        store.max_open_uris(),
    );
    Ok((ByteStoreZarrAdapter::Virtual(vstore), hierarchy, revision))
}

/// Open a Zarr store, its [`ZarrHierarchy`], and its typed [`ZarrSourceRevision`] using `caches`.
pub async fn open_store_and_hierarchy_url<S: ByteStore>(
    store: &S,
    caches: &Arc<ZarrCaches>,
    url: &str,
) -> Result<
    (
        ByteStoreZarrAdapter<S>,
        Arc<ZarrHierarchy>,
        ZarrSourceRevision,
    ),
    ZarrError,
> {
    open_store_and_hierarchy_with_ref(store, caches, url, &IcechunkRef::Default).await
}

/// Open a Zarr store with an optional [`IcechunkRef`], caching hierarchies & virtual manifests.
pub async fn open_store_and_hierarchy_with_ref<S: ByteStore>(
    store: &S,
    caches: &Arc<ZarrCaches>,
    url: &str,
    ice_ref: &IcechunkRef,
) -> Result<
    (
        ByteStoreZarrAdapter<S>,
        Arc<ZarrHierarchy>,
        ZarrSourceRevision,
    ),
    ZarrError,
> {
    let adapter = ByteStoreZarrAdapter::from_url(url, store.clone(), Arc::clone(caches))?;
    if *ice_ref != IcechunkRef::Default {
        return Box::pin(open_icechunk_store(store, caches, url, adapter, ice_ref)).await;
    }

    match &adapter {
        ByteStoreZarrAdapter::Virtual(vs) => {
            let hierarchy = Arc::new(ZarrHierarchy::open(vs.as_ref()).await?);
            Ok((adapter, hierarchy, ZarrSourceRevision::Virtual))
        }
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        ByteStoreZarrAdapter::Local {
            fs, single_file, ..
        } => {
            let matched_root = match single_file {
                Some(file_path) => Some(ZarrRootRevision::Local {
                    validator: Arc::from(local_file_validator(file_path)),
                }),
                None => {
                    let cached_check = caches.hierarchies.get_if(url, |entry| {
                        Some((Arc::clone(&entry.hierarchy), entry.root()?.clone()))
                    });
                    cached_check.and_then(|(cached_h, expected)| {
                        let validator = local_store_validator(fs.root(), &cached_h);
                        if validator == "fs:none" {
                            return None;
                        }
                        let cur = ZarrRootRevision::Local {
                            validator: Arc::from(validator),
                        };
                        (cur == expected).then_some(cur)
                    })
                }
            };
            if let Some(ref cur_root) = matched_root {
                let cached_hit = caches.hierarchies.get_if(url, |entry| {
                    if entry.root() != Some(cur_root) {
                        return None;
                    }
                    if let Some(reval) = entry.parquet_revalidator() {
                        return Some(Err(Arc::clone(reval)));
                    }
                    caches.hierarchies.touch(entry);
                    Some(Ok(entry.hit(&adapter)))
                });
                match cached_hit {
                    Some(Ok(hit)) => return Ok(hit),
                    Some(Err(reval)) => {
                        reval.revalidate_refs().await;
                        if let Some(hit) = caches.hierarchies.commit_revalidated_refs(
                            url,
                            cur_root,
                            &reval,
                            |entry| entry.hit(&adapter),
                        ) {
                            return Ok(hit);
                        }
                    }
                    None => {}
                }
            }
            if single_file.is_none()
                && !has_local_zarr_root_meta(fs.root())
                && cogzilla_zarr::icechunk::looks_like_icechunk(&adapter, ice_ref).await
            {
                return Box::pin(open_icechunk_store(store, caches, url, adapter, ice_ref)).await;
            }
            let start_epoch = caches.hierarchies.clear_epoch();
            let (hierarchy, source) = if let Some(file_path) = single_file {
                let base_root = matched_root.unwrap_or_else(|| ZarrRootRevision::Local {
                    validator: Arc::from(local_file_validator(file_path)),
                });
                let path_owned = file_path.to_path_buf();
                let url_owned = url.to_string();
                let bytes = tokio::task::spawn_blocking(move || -> Result<Vec<u8>, ZarrError> {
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
                let kstore =
                    cogzilla_zarr::KerchunkStore::from_json_bytes(adapter.clone(), url, &bytes)?;
                let h = Arc::new(kstore.open_hierarchy().await?);
                let vs: Arc<dyn ZarrStore> = Arc::new(kstore);
                (
                    h,
                    CachedSource::KerchunkJson {
                        store: vs,
                        root: base_root,
                    },
                )
            } else {
                let root = fs.root().to_path_buf();
                let h = Arc::new(ZarrHierarchy::open(&adapter).await?);
                let base_root = ZarrRootRevision::Local {
                    validator: Arc::from(local_store_validator(&root, &h)),
                };
                let (h, vs_opt, reval_opt) =
                    maybe_upgrade_kerchunk_parquet(&adapter, url, h).await?;
                let source = match vs_opt {
                    Some(vs) => CachedSource::virtual_over_root(vs, reval_opt, base_root),
                    None => CachedSource::LocalRoot(base_root),
                };
                (h, source)
            };
            caches.metrics.stores_opened.fetch_add(1, Ordering::Relaxed);
            let entry = CachedZarrStore::new(hierarchy, source, caches.hierarchies.next_stamp());
            let hit = entry.hit(&adapter);
            caches.hierarchies.insert_if_epoch(
                start_epoch,
                url.to_string(),
                entry,
                store.max_open_uris(),
            );
            Ok(hit)
        }
        ByteStoreZarrAdapter::ByteStore {
            base_uri,
            store: inner_store,
            is_remote,
            ..
        } => {
            let ttl = inner_store.remote_cache_ttl();
            let mount_id = inner_store.provider_mount_id(base_uri);
            let scope_validator = |v: String| -> Arc<str> {
                match mount_id {
                    Some(mid) => Arc::from(format!("m={mid}:{v}")),
                    None => Arc::from(v),
                }
            };
            let default_rkey = match mount_id {
                Some(mid) => format!("{url}\0m={mid}#ref:{}", ice_ref.cache_key_suffix()),
                None => format!("{url}#ref:{}", ice_ref.cache_key_suffix()),
            };
            if caches
                .refs
                .get_fresh(&default_rkey, *is_remote, ttl)
                .is_some()
            {
                return Box::pin(open_icechunk_store(store, caches, url, adapter, ice_ref)).await;
            }
            let lookup_cached = || {
                if *is_remote && ttl == Duration::ZERO {
                    return None;
                }
                caches.hierarchies.get_if(url, |entry| {
                    if entry.mount_id != mount_id
                        || (*is_remote && entry.fetched_at.elapsed() >= ttl)
                    {
                        return None;
                    }
                    caches.hierarchies.touch(entry);
                    Some(entry.hit(&adapter))
                })
            };
            if let Some(hit) = lookup_cached() {
                return Ok(hit);
            }
            let guard = caches.hierarchies.lock_inflight(url).await;
            if let Some(hit) = lookup_cached() {
                return Ok(hit);
            }

            let mut remote_root: Option<ZarrRootRevision> = None;
            let mut prefetched_root: Option<(RootObject, bytes::Bytes)> = None;
            let has_cached_entry = caches
                .hierarchies
                .get_if(url, |e| (e.mount_id == mount_id).then_some(()))
                .is_some();
            if *is_remote {
                if cogzilla_zarr::is_kerchunk_json_path(base_uri) {
                    if let Some(v) = inner_store.head_validator(base_uri).await {
                        remote_root = Some(ZarrRootRevision::Remote {
                            object: RootObject::KerchunkManifest,
                            validator: scope_validator(v),
                        });
                    }
                } else if has_cached_entry {
                    let zarr_uri = format!("{base_uri}/zarr.json");
                    let zmeta_uri = format!("{base_uri}/.zmetadata");
                    let is_auth_head_err = |e: &cogzilla_io::IoError| {
                        matches!(
                            e.root(),
                            cogzilla_io::IoError::HttpStatus {
                                status: 401 | 403,
                                ..
                            }
                        )
                    };
                    // Only short-circuit with a single HEAD when the cached root is already v3
                    // (`zarr.json`, highest precedence). For cached v2 stores, require confirmed
                    // `HeadProbe::Absent` (404/410) or auth fallthrough (401/403) on `zarr.json`
                    // before renewing v2 — never renew on `5xx`, timeout, or `HeadProbe::Unsupported`
                    // (`405`/`501`/headerless HEAD) (#3400).
                    let cached_is_v3 = caches.hierarchies.cached_remote_root_object(url)
                        == Some(RootObject::ZarrJson);
                    let mut warm_probe_ambiguous = false;
                    if cached_is_v3 {
                        match inner_store.head_validator_probe(&zarr_uri).await {
                            Ok(cogzilla_io::HeadProbe::Found(v)) => {
                                remote_root = Some(ZarrRootRevision::Remote {
                                    object: RootObject::ZarrJson,
                                    validator: scope_validator(v),
                                });
                            }
                            Ok(cogzilla_io::HeadProbe::Absent) => {
                                if let Ok(cogzilla_io::HeadProbe::Found(v)) =
                                    inner_store.head_validator_probe(&zmeta_uri).await
                                {
                                    remote_root = Some(ZarrRootRevision::Remote {
                                        object: RootObject::ConsolidatedMetadata,
                                        validator: scope_validator(v),
                                    });
                                } else {
                                    warm_probe_ambiguous = true;
                                }
                            }
                            Ok(cogzilla_io::HeadProbe::Unsupported) | Err(_) => {
                                warm_probe_ambiguous = true;
                            }
                        }
                    } else {
                        let (p_zarr, p_zmeta) = Box::pin(futures_util::future::join(
                            inner_store.head_validator_probe(&zarr_uri),
                            inner_store.head_validator_probe(&zmeta_uri),
                        ))
                        .await;
                        match (p_zarr, p_zmeta) {
                            (Ok(cogzilla_io::HeadProbe::Found(v)), _) => {
                                remote_root = Some(ZarrRootRevision::Remote {
                                    object: RootObject::ZarrJson,
                                    validator: scope_validator(v),
                                });
                            }
                            (
                                Ok(cogzilla_io::HeadProbe::Absent),
                                Ok(cogzilla_io::HeadProbe::Found(v)),
                            ) => {
                                remote_root = Some(ZarrRootRevision::Remote {
                                    object: RootObject::ConsolidatedMetadata,
                                    validator: scope_validator(v),
                                });
                            }
                            (Err(e), Ok(cogzilla_io::HeadProbe::Found(v)))
                                if is_auth_head_err(&e) =>
                            {
                                remote_root = Some(ZarrRootRevision::Remote {
                                    object: RootObject::ConsolidatedMetadata,
                                    validator: scope_validator(v),
                                });
                            }
                            _ => {
                                warm_probe_ambiguous = true;
                            }
                        }
                    }
                    // If the warm HEAD matched the cached entry, renew it immediately; otherwise
                    // clear the uncoupled HEAD validator and fall through to the response-bound
                    // cold GET path so `bytes` and `validator` always come from one response (#3400).
                    if !warm_probe_ambiguous && let Some(ref rr) = remote_root {
                        let parq_reval = caches.hierarchies.get_if(url, |entry| {
                            if entry.mount_id != mount_id || entry.root() != Some(rr) {
                                return None;
                            }
                            entry.parquet_revalidator().cloned()
                        });
                        if let Some(reval) = parq_reval {
                            reval.revalidate_refs().await;
                            if let Some(hit) = caches.hierarchies.commit_revalidated_refs(
                                url,
                                rr,
                                &reval,
                                |entry| {
                                    entry.fetched_at = Timestamp::now();
                                    entry.hit(&adapter)
                                },
                            ) {
                                return Ok(hit);
                            }
                        } else if let Some(hit) = caches.hierarchies.get_mut_if(url, |entry| {
                            if entry.mount_id != mount_id || entry.root() != Some(rr) {
                                return None;
                            }
                            caches.hierarchies.touch(entry);
                            entry.on_ttl_expiry();
                            Some(entry.hit(&adapter))
                        }) {
                            return Ok(hit);
                        }
                    }
                    remote_root = None;
                }
                if remote_root.is_none() && !cogzilla_zarr::is_kerchunk_json_path(base_uri) {
                    // Cold remote open: race GET zarr.json + GET .zmetadata in a single RTT,
                    // extracting the root validator from GET headers. Fall through from a
                    // `zarr.json` error to `.zmetadata` only on auth/forbidden (e.g. S3 v2 store
                    // without ListBucket returning 403 for missing keys), never on 5xx/timeout.
                    let zarr_uri = format!("{base_uri}/zarr.json");
                    let zmeta_uri = format!("{base_uri}/.zmetadata");
                    let (r_zarr, r_zmeta) = Box::pin(futures_util::future::join(
                        fetch_cold_root_meta(inner_store, &zarr_uri, "zarr.json"),
                        fetch_cold_root_meta(inner_store, &zmeta_uri, ".zmetadata"),
                    ))
                    .await;
                    let is_auth_fallthrough = |e: &ZarrError| {
                        matches!(
                            e,
                            ZarrError::UpstreamRefused {
                                status: 401 | 403,
                                ..
                            } | ZarrError::Forbidden(_)
                        )
                    };
                    let winner = match (r_zarr, r_zmeta) {
                        (Ok(Some(hit)), _) => Some((RootObject::ZarrJson, zarr_uri.as_str(), hit)),
                        (Ok(None), Ok(Some(hit))) => {
                            Some((RootObject::ConsolidatedMetadata, zmeta_uri.as_str(), hit))
                        }
                        (Err(e), Ok(Some(hit))) if is_auth_fallthrough(&e) => {
                            Some((RootObject::ConsolidatedMetadata, zmeta_uri.as_str(), hit))
                        }
                        (Err(e), _) | (Ok(None), Err(e)) => return Err(e),
                        (Ok(None), Ok(None)) => None,
                    };
                    if let Some((object, meta_uri, (bytes, val))) = winner {
                        // Only attach a validator obtained from the same GET response as `bytes`
                        // so a concurrent mutation between GET and a separate HEAD cannot pair
                        // old metadata with a new validator.
                        if let Some(v) =
                            format_conditional_root_validator(meta_uri, val.as_ref(), bytes.len())
                        {
                            remote_root = Some(ZarrRootRevision::Remote {
                                object,
                                validator: scope_validator(v),
                            });
                        }
                        prefetched_root = Some((object, bytes));
                    }
                }
            }

            if let Some(ref remote_root) = remote_root {
                let parq_reval = caches.hierarchies.get_if(url, |entry| {
                    if entry.mount_id != mount_id || entry.root() != Some(remote_root) {
                        return None;
                    }
                    entry.parquet_revalidator().cloned()
                });
                if let Some(reval) = parq_reval {
                    reval.revalidate_refs().await;
                    if let Some(hit) = caches.hierarchies.commit_revalidated_refs(
                        url,
                        remote_root,
                        &reval,
                        |entry| {
                            entry.fetched_at = Timestamp::now();
                            entry.hit(&adapter)
                        },
                    ) {
                        return Ok(hit);
                    }
                } else if let Some(hit) = caches.hierarchies.get_mut_if(url, |entry| {
                    if entry.mount_id != mount_id || entry.root() != Some(remote_root) {
                        return None;
                    }
                    caches.hierarchies.touch(entry);
                    // On ordinary mutable Zarr stores, root metadata ETag validates the
                    // hierarchy but does NOT freeze individual chunks, shards, or coordinate
                    // arrays (#1703): advance the data generation and rotate the coordinate
                    // cache while still reusing the parsed hierarchy. The adapter keeps an
                    // object's cached bytes once the origin confirms its `ETag`.
                    entry.on_ttl_expiry();
                    Some(entry.hit(&adapter))
                }) {
                    return Ok(hit);
                }
            }

            let base_root = if let Some(rr) = remote_root {
                rr
            } else {
                let id = OpenId(next_store_generation());
                if *is_remote {
                    ZarrRootRevision::RemoteUnvalidated(id)
                } else {
                    ZarrRootRevision::Memory(id)
                }
            };
            let cold_mgen = DataGeneration(next_store_generation());
            let mutable_revision = ZarrSourceRevision::Mutable {
                root: base_root.clone(),
                data_generation: cold_mgen,
            };
            let scoped_adapter = adapter.with_revision(&mutable_revision);
            let open_res = match prefetched_root {
                Some((RootObject::ZarrJson, bytes)) => {
                    Box::pin(ZarrHierarchy::open_v3_from_bytes(&scoped_adapter, &bytes))
                        .await
                        .map(|h| (Arc::new(h), None, None))
                }
                Some((RootObject::ConsolidatedMetadata, bytes)) => {
                    match ZarrHierarchy::open_v2_consolidated_from_bytes(&bytes) {
                        Ok(h) => maybe_upgrade_kerchunk_parquet_from_bytes(
                            &scoped_adapter,
                            base_uri,
                            Arc::new(h),
                            &bytes,
                        ),
                        Err(e) => Err(e),
                    }
                }
                _ => {
                    Box::pin(open_byte_store_hierarchy(
                        &scoped_adapter,
                        base_uri,
                        inner_store,
                    ))
                    .await
                }
            };
            let (hierarchy, virtual_store, parquet_revalidator) = match open_res {
                Ok(triple) => triple,
                Err(ZarrError::NotAZarrStore { .. } | ZarrError::NotFound { .. })
                    if !cogzilla_zarr::is_kerchunk_json_path(base_uri)
                        && cogzilla_zarr::icechunk::looks_like_icechunk(
                            &adapter.uncached(),
                            ice_ref,
                        )
                        .await =>
                {
                    let backing_clone = adapter.clone();
                    drop(guard);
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
            let source = match virtual_store {
                None => CachedSource::Mutable {
                    root: base_root,
                    data_generation: cold_mgen,
                },
                Some(vs) => CachedSource::virtual_over_root(vs, parquet_revalidator, base_root),
            };
            let max_open = inner_store.max_open_uris();
            let entry = CachedZarrStore::new(hierarchy, source, caches.hierarchies.next_stamp())
                .with_mount_id(mount_id);
            // `scoped_adapter` already carries `mutable_revision`, which equals the entry's.
            let hit = match entry.source() {
                CachedSource::Mutable { .. } => (
                    scoped_adapter,
                    Arc::clone(&entry.hierarchy),
                    mutable_revision,
                ),
                _ => entry.hit(&adapter),
            };
            caches
                .hierarchies
                .insert_if_epoch(guard.epoch(), url.to_string(), entry, max_open);
            Ok(hit)
        }
    }
}

/// Collect current freshness revision keys for cached/live Zarr store URIs, paired with whether
/// any resolved store is local-mutable (so Tier-0 tile caches can bypass retention without parsing
/// serialized keys).
pub async fn zarr_validators_hash<S: ByteStore>(
    store: &S,
    caches: &Arc<ZarrCaches>,
    urls: &[String],
) -> Option<(String, bool)> {
    let mut out = String::new();
    let mut any_local_mutable = false;
    for u in urls {
        if let Ok((_, _, revision)) = open_store_and_hierarchy_url(store, caches, u).await {
            use std::fmt::Write as _;
            any_local_mutable |= revision.is_local_mutable();
            let key = revision.cache_scope_key();
            let _ = write!(out, "{}:{key};", key.len());
        }
    }
    (!out.is_empty()).then_some((out, any_local_mutable))
}

#[cfg(all(test, feature = "native-io", not(target_arch = "wasm32")))]
mod tests;
