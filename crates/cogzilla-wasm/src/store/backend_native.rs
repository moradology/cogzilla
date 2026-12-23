use super::*;
use cogzilla_tiler::MemoryByteStore;

#[derive(Clone, Default)]
pub(super) struct Backend {
    pub(super) inner: MemoryByteStore,
    coalescer_config: SharedCell<CoalescerConfig>,
    custom_fetch: SharedCell<Option<FetchFn>>,
    #[cfg(test)]
    pub(super) response_headers: SharedCell<FxHashMap<String, (String, bool)>>,
    pub(super) reload_uris: SharedCell<Vec<String>>,
}

impl Backend {
    pub(super) fn with_cache_reload(&self) -> Self {
        self.clone()
    }

    #[cfg(feature = "zarr")]
    pub(super) fn on_mark_prefix_reload(&self, _base_url: &str) {}

    pub(super) fn coalescer_config(&self) -> CoalescerConfig {
        self.coalescer_config.read(|c| *c)
    }

    pub(super) fn set_coalescer_config(&self, cfg: CoalescerConfig) {
        self.coalescer_config.write(|c| *c = cfg);
    }

    pub(super) fn compressed_range_cache_bytes(&self) -> usize {
        crate::range_cache::DEFAULT_COMPRESSED_RANGE_CACHE_BYTES
    }

    pub(super) fn compressed_range_cache_stats(&self) -> CompressedRangeCacheStats {
        CompressedRangeCacheStats {
            used_bytes: 0,
            max_bytes: crate::range_cache::DEFAULT_COMPRESSED_RANGE_CACHE_BYTES,
            hits: 0,
        }
    }

    pub(super) fn set_fetch(&self, fetch_fn: Option<FetchFn>) {
        self.custom_fetch.write(|slot| *slot = fetch_fn);
    }

    pub(super) fn custom_fetch(&self) -> Option<FetchFn> {
        self.custom_fetch.read(|slot| *slot)
    }

    pub(super) fn set_compressed_range_cache_bytes(&self, _max_bytes: usize) {}

    pub(super) fn clear_compressed_range_cache(&self) {}

    pub(super) fn invalidate_uri(&self, _uri: &str) {}

    pub(super) fn invalidate_all(&self) {}

    pub(super) fn remove_local_blob(&self, _uri: &str) {}

    pub(super) fn clear_local_blobs(&self) {}
}

impl WasmByteStore {
    /// URIs fetched through a `with_cache_reload()` handle (host test helper).
    pub fn reload_uris(&self) -> Vec<String> {
        self.backend.reload_uris.read(Clone::clone)
    }

    #[cfg(test)]
    pub(crate) fn set_remote_headers(
        &self,
        uri: &str,
        cache_control: &str,
        expose_validator: bool,
    ) {
        self.backend.response_headers.write(|headers| {
            headers.insert(uri.into(), (cache_control.into(), expose_validator));
        });
    }

    /// Clear recorded `reload_uris` (host test helper).
    pub fn clear_reload_uris(&self) {
        self.backend.reload_uris.write(Vec::clear);
    }

    /// Seed a simulated remote object for native host tests.
    pub fn insert_remote(&self, uri: impl Into<String>, bytes: impl Into<Bytes>) {
        self.backend.inner.insert(uri, bytes);
    }

    async fn run_host_fetch<T, Fut>(
        &self,
        uri: &str,
        reval_key: &str,
        fetch: Fut,
        bytes_and_reval: impl FnOnce(&T) -> (u64, bool),
    ) -> Result<T, IoError>
    where
        Fut: Future<Output = Result<T, IoError>>,
    {
        let trigger = self.reload_trigger(uri, reval_key);
        if trigger.is_some() {
            self.backend.reload_uris.write(|v| v.push(uri.to_string()));
        }
        self.telemetry.write(|t| t.cache_misses += 1);
        let val = fetch.await?;
        let (n, _should_reval) = bytes_and_reval(&val);
        if n > 0 {
            self.telemetry.write(|t| t.remote_bytes_fetched += n);
        }
        #[cfg(feature = "zarr")]
        if _should_reval && let Some(ReloadTrigger::PrefixOnce(ref ticket)) = trigger {
            self.mark_revalidated(reval_key, ticket);
        }
        Ok(val)
    }
}

impl ByteStore for WasmByteStore {
    fn invalidate_source(&self, uri: &str) {
        self.invalidate_uri(uri);
    }

    fn invalidate_all_sources(&self) {
        self.invalidate_all();
    }

    fn get_range(
        &self,
        uri: &str,
        offset: u64,
        len: u64,
    ) -> impl Future<Output = Result<RangeResponse, IoError>> + MaybeSend {
        self.get_range_validated(uri, offset, len, None)
    }

    fn get_range_validated(
        &self,
        uri: &str,
        offset: u64,
        len: u64,
        validator: Option<&cogzilla_tiler::RemoteValidator>,
    ) -> impl Future<Output = Result<RangeResponse, IoError>> + MaybeSend {
        let store = self.clone();
        let uri_owned = uri.to_string();
        let val_owned = validator.cloned();
        async move {
            checked_range_end(offset, len)?;
            if let Some(local) = store.lookup_local(&uri_owned) {
                return Ok(slice_local_range(&local, offset, len));
            }
            let reval_key = format!("{uri_owned}\0r:{offset}:{len}");
            let fut = store.backend.inner.get_range_validated(
                &uri_owned,
                offset,
                len,
                val_owned.as_ref(),
            );
            store
                .run_host_fetch(&uri_owned, &reval_key, fut, |rr| {
                    (rr.bytes.len() as u64, true)
                })
                .await
        }
    }

    fn get_suffix(
        &self,
        uri: &str,
        suffix_len: u64,
    ) -> impl Future<Output = Result<Option<RangeResponse>, IoError>> + MaybeSend {
        let store = self.clone();
        let uri_owned = uri.to_string();
        async move {
            if let Some(local) = store.lookup_local(&uri_owned) {
                return Ok(Some(slice_local_suffix(&local, suffix_len)));
            }
            let reval_key = format!("{uri_owned}\0s:{suffix_len}");
            let fut = store.backend.inner.get_suffix(&uri_owned, suffix_len);
            store
                .run_host_fetch(&uri_owned, &reval_key, fut, |res| {
                    (
                        res.as_ref().map_or(0, |rr| rr.bytes.len() as u64),
                        res.is_some(),
                    )
                })
                .await
        }
    }

    fn get_size(
        &self,
        uri: &str,
    ) -> impl Future<Output = Result<Option<u64>, IoError>> + MaybeSend {
        let store = self.clone();
        let uri_owned = uri.to_string();
        async move {
            if let Some(local) = store.lookup_local(&uri_owned) {
                return Ok(Some(local.len() as u64));
            }
            let reval_key = format!("{uri_owned}\0size");
            let fut = store.backend.inner.get_size(&uri_owned);
            store
                .run_host_fetch(&uri_owned, &reval_key, fut, |_| (0, true))
                .await
        }
    }

    fn get_bytes_capped(
        &self,
        uri: &str,
        max_bytes: usize,
    ) -> impl Future<Output = Result<Bytes, IoError>> + MaybeSend {
        let store = self.clone();
        let uri_owned = uri.to_string();
        async move {
            if let Some(local) = store.lookup_local(&uri_owned) {
                return check_bytes_capped(local, max_bytes);
            }
            let fut = store.backend.inner.get_bytes_capped(&uri_owned, max_bytes);
            store
                .run_host_fetch(&uri_owned, &uri_owned, fut, |b| (b.len() as u64, true))
                .await
        }
    }
}
