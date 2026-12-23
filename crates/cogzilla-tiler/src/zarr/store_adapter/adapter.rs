use super::*;

/// Cache bypass policy for [`ByteStoreZarrAdapter::ByteStore`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdapterCachePolicy {
    /// Full `remote_chunks` + `shard_indexes` + `decoded_chunks` caching (default).
    Full,
    /// Bypass `remote_chunks` on [`ZarrStore::get`] for mutable Icechunk ref probing.
    BypassObjectGet,
    /// Bypass `remote_chunks`/`shard_indexes` on range, size, and suffix reads for mutable
    /// Kerchunk Parquet partition files while keeping external virtual-chunk reads cached.
    BypassRangeAndIndex,
}

/// Unified [`ZarrStore`] adapter over any `S: ByteStore` (`Local`, `Remote`/`ByteStore`, and
/// layered `Virtual` Kerchunk/Icechunk stores).
pub enum ByteStoreZarrAdapter<S: ByteStore> {
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    Local {
        fs: FsStore,
        store: S,
        caches: Arc<ZarrCaches>,
        single_file: Option<PathBuf>,
        /// Scopes cached reads of remote targets named by a local manifest.
        revision: Option<Arc<ZarrSourceRevision>>,
        refs_generation: Option<Arc<AtomicU64>>,
    },
    ByteStore {
        base_uri: String,
        store: S,
        caches: Arc<ZarrCaches>,
        is_remote: bool,
        revision: Option<Arc<ZarrSourceRevision>>,
        cache_policy: AdapterCachePolicy,
        /// Live generation of the Kerchunk Parquet partitions that name external targets.
        refs_generation: Option<Arc<AtomicU64>>,
    },
    Virtual(Arc<dyn ZarrStore>),
}

impl<S: ByteStore> std::fmt::Debug for ByteStoreZarrAdapter<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            Self::Local {
                fs, single_file, ..
            } => f
                .debug_struct("Local")
                .field("root", &fs.root())
                .field("single_file", single_file)
                .finish_non_exhaustive(),
            Self::ByteStore {
                base_uri,
                is_remote,
                revision,
                ..
            } => f
                .debug_struct("ByteStore")
                .field("base_uri", &cogzilla_io::redact_http_url(base_uri))
                .field("is_remote", is_remote)
                .field("revision", revision)
                .finish_non_exhaustive(),
            Self::Virtual(_) => f.debug_tuple("Virtual").field(&"..").finish(),
        }
    }
}

impl<S: ByteStore> Clone for ByteStoreZarrAdapter<S> {
    fn clone(&self) -> Self {
        match self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            Self::Local {
                fs,
                store,
                caches,
                single_file,
                revision,
                refs_generation,
            } => Self::Local {
                fs: FsStore::new(fs.root()),
                store: store.clone(),
                caches: Arc::clone(caches),
                single_file: single_file.clone(),
                revision: revision.clone(),
                refs_generation: refs_generation.clone(),
            },
            Self::ByteStore {
                base_uri,
                store,
                caches,
                is_remote,
                revision,
                cache_policy,
                refs_generation,
            } => Self::ByteStore {
                base_uri: base_uri.clone(),
                store: store.clone(),
                caches: Arc::clone(caches),
                is_remote: *is_remote,
                revision: revision.clone(),
                cache_policy: *cache_policy,
                refs_generation: refs_generation.clone(),
            },
            Self::Virtual(vs) => Self::Virtual(Arc::clone(vs)),
        }
    }
}

/// Returns `true` when `uri` uses an explicit remote/VSI protocol scheme.
pub fn is_remote_zarr_uri(uri: &str) -> bool {
    uri.starts_with("http://")
        || uri.starts_with("https://")
        || uri.starts_with("s3://")
        || uri.starts_with("gs://")
        || uri.starts_with("az://")
        || uri.starts_with("abfs://")
        || uri.starts_with("abfss://")
        || uri.starts_with("/vsicurl/")
        || uri.starts_with("/vsis3/")
        || uri.starts_with("/vsigs/")
        || uri.starts_with("/vsiaz/")
}
impl<S: ByteStore> ByteStoreZarrAdapter<S> {
    /// Construct a [`ByteStoreZarrAdapter`] from a store URL/path, `ByteStore`, and [`ZarrCaches`].
    ///
    /// Enforces `COGZILLA_ALLOWED_URL_PREFIXES` via [`cogzilla_io::check_uri_allowed`] on native
    /// targets when the `native-io` feature is enabled (without `native-io`, the allowlist check
    /// is a no-op), routes local filesystem paths through `FsStore` when `store.is_local_fs()`
    /// is true, and routes all other URIs (`http://`, `s3://`, `gs://`, `az://`, `mem://`, etc.)
    /// through `ByteStore`.
    pub fn from_url(raw_url: &str, store: S, caches: Arc<ZarrCaches>) -> Result<Self, ZarrError> {
        let trimmed = raw_url.trim();
        if trimmed.is_empty() {
            return Err(ZarrError::InvalidSelection {
                detail: "missing required 'url' parameter".into(),
            });
        }
        if cogzilla_io::check_uri_allowed(trimmed).is_err() {
            return Err(ZarrError::Forbidden(cogzilla_io::redact_http_url(trimmed)));
        }
        if is_remote_zarr_uri(trimmed) || store.handles_custom_uri(trimmed) {
            return Ok(Self::ByteStore {
                base_uri: trimmed.trim_end_matches('/').to_string(),
                store,
                caches,
                is_remote: true,
                revision: None,
                cache_policy: AdapterCachePolicy::Full,
                refs_generation: None,
            });
        }
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        if store.is_local_fs() {
            if let Some(scheme_pos) = trimmed.find("://") {
                let scheme = &trimmed[..scheme_pos];
                if scheme != "file" {
                    return Err(ZarrError::InvalidSelection {
                        detail: format!("unsupported Zarr URL scheme '{scheme}://'"),
                    });
                }
            }
            let local_path = match cogzilla_io::strip_file_uri_prefix(trimmed) {
                Ok(Some(p)) => p,
                Ok(None) => trimmed,
                Err(_) => {
                    return Err(ZarrError::InvalidSelection {
                        detail: format!(
                            "invalid file:// URI {:?}",
                            cogzilla_io::redact_http_url(trimmed)
                        ),
                    });
                }
            };
            let p = PathBuf::from(local_path);
            if !p.exists() {
                return Err(ZarrError::NotFound {
                    key: cogzilla_io::redact_http_url(trimmed),
                });
            }
            if p.is_file() {
                let root = p
                    .parent()
                    .filter(|parent| !parent.as_os_str().is_empty())
                    .unwrap_or_else(|| std::path::Path::new("."));
                return Ok(Self::Local {
                    fs: FsStore::new(root),
                    store,
                    caches,
                    single_file: Some(p),
                    revision: None,
                    refs_generation: None,
                });
            }
            return Ok(Self::Local {
                fs: FsStore::new(p),
                store,
                caches,
                single_file: None,
                revision: None,
                refs_generation: None,
            });
        }
        // Generic ByteStore (e.g. MemoryByteStore `mem://...`, FetchByteStore, etc.)
        Ok(Self::ByteStore {
            base_uri: trimmed.trim_end_matches('/').to_string(),
            store,
            caches,
            is_remote: false,
            revision: None,
            cache_policy: AdapterCachePolicy::Full,
            refs_generation: None,
        })
    }
}

/// Icechunk mutable repository objects (`repo` in spec v2, `refs/...` in spec v1, and
/// `config.yaml` virtual-chunk-container configuration) must never be cached in the unscoped
/// URL-keyed `remote_chunks` cache so ref advances and config updates are always observed (#1703).
/// Snapshots, manifests, and chunks are content-addressed and remain cached in `remote_chunks`.
pub(crate) fn is_mutable_icechunk_ref_key(key: &str) -> bool {
    let trimmed = key.trim_start_matches('/');
    trimmed == "repo" || trimmed == "config.yaml" || trimmed.starts_with("refs/")
}

impl<S: ByteStore> ByteStoreZarrAdapter<S> {
    fn with_cache_policy(&self, policy: AdapterCachePolicy) -> Self {
        let mut cloned = self.clone();
        if let Self::ByteStore { cache_policy, .. } = &mut cloned {
            *cache_policy = policy;
        }
        cloned
    }

    /// Return a clone whose [`ZarrStore::get`] bypasses `remote_chunks` so mutable Icechunk ref
    /// resolution and probing always read fresh bytes from origin.
    pub(crate) fn uncached(&self) -> Self {
        self.with_cache_policy(AdapterCachePolicy::BypassObjectGet)
    }

    /// Return a clone whose range, size, and suffix reads bypass `remote_chunks` and
    /// `shard_indexes` for mutable Kerchunk Parquet partition files while keeping external
    /// virtual-chunk targets cached.
    #[cfg(any(feature = "parquet", test))]
    pub(crate) fn uncached_ranges(&self) -> Self {
        self.with_cache_policy(AdapterCachePolicy::BypassRangeAndIndex)
    }

    /// Return a clone of this adapter whose `remote_chunks`, `shard_indexes`, and `decoded_chunks`
    /// cache keys are scoped to `rev`. A local adapter caches only external targets.
    ///
    /// Carrying the typed [`ZarrSourceRevision`] keeps root metadata identity, mutable data
    /// generations, and immutable snapshots distinct without string-encoding or parsing suffixes.
    pub(crate) fn with_revision(&self, rev: &ZarrSourceRevision) -> Self {
        let mut cloned = self.clone();
        match &mut cloned {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            Self::Local { revision, .. } => *revision = Some(Arc::new(rev.clone())),
            Self::ByteStore { revision, .. } => *revision = Some(Arc::new(rev.clone())),
            Self::Virtual(_) => {}
        }
        cloned
    }

    /// Scope external reads to `generation` as well as the root revision, because rewriting a
    /// `refs.<N>.parq` partition leaves the root unchanged.
    #[cfg(feature = "parquet")]
    pub(crate) fn track_refs_generation(&mut self, generation: Arc<AtomicU64>) {
        match self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            Self::Local {
                refs_generation, ..
            } => *refs_generation = Some(generation),
            Self::ByteStore {
                refs_generation, ..
            } => *refs_generation = Some(generation),
            Self::Virtual(_) => {}
        }
    }

    /// Revision of the manifest that names external targets, which scopes their cached bytes.
    pub(super) fn external_revision(&self) -> Option<Arc<ZarrSourceRevision>> {
        let (revision, refs_generation) = match self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            Self::Local {
                revision,
                refs_generation,
                ..
            } => (revision, refs_generation),
            Self::ByteStore {
                revision,
                refs_generation,
                ..
            } => (revision, refs_generation),
            Self::Virtual(_) => return None,
        };
        let revision = revision.as_ref()?;
        match (refs_generation, revision.root()) {
            (Some(generation), Some(root)) => Some(Arc::new(ZarrSourceRevision::ParquetRefs {
                root: root.clone(),
                refs_generation: cogzilla_zarr::RefsGeneration(generation.load(Ordering::Acquire)),
            })),
            _ => Some(Arc::clone(revision)),
        }
    }
}

/// Compute a local filesystem freshness stamp (`mtime_ns`, `len`, and Unix `ino`) for `path`.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub(crate) fn local_path_stamp(path: &std::path::Path) -> Option<String> {
    let m = std::fs::metadata(path).ok()?;
    Some(cogzilla_rt::LocalFileIdentity::from_metadata(&m).to_zarr_validator())
}
