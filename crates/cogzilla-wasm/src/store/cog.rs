use super::*;

fn is_http_uri(uri: &str) -> bool {
    uri.starts_with("https://") || uri.starts_with("http://")
}

impl WasmByteStore {
    async fn cog_header(
        &self,
        uri: &str,
        len: u64,
    ) -> Result<(RangeResponse, Option<String>), IoError> {
        #[cfg(target_arch = "wasm32")]
        return self
            .backend
            .inner
            .get_range_with_cache_control(uri, len)
            .await;

        #[cfg(not(target_arch = "wasm32"))]
        {
            if matches!(
                self.reload_policy,
                ReloadPolicy::AlwaysReload | ReloadPolicy::ReloadEvictedCog
            ) {
                self.backend
                    .reload_uris
                    .write(|uris| uris.push(uri.to_owned()));
            }
            let response = self.backend.inner.get_range(uri, 0, len).await?;
            #[cfg(test)]
            if let Some((header, expose)) =
                self.backend.response_headers.read(|h| h.get(uri).cloned())
            {
                let mut response = response;
                if !expose {
                    response.etag = None;
                    response.last_modified = None;
                }
                return Ok((response, Some(header)));
            }
            Ok((response, None))
        }
    }
}

impl CogBlockStore for WasmByteStore {
    async fn cached_cog_is_current(
        &self,
        cog: &cogzilla_tiler::OpenedCog,
    ) -> Result<bool, IoError> {
        let Some(entry) = self
            .cog_entries
            .read(|entries| entries.get(&cog.id).map(|e| e.freshness.clone()))
        else {
            return Ok(true);
        };
        let mut record = if let Some(record) = entry.try_lock() {
            record
        } else {
            // Concurrent callers share the probe even when the response forbids reuse.
            let record = entry.lock().await;
            if let Some(current) = record.current {
                return Ok(current);
            }
            record
        };
        if record.current == Some(false) {
            return Ok(false);
        }
        if record.checked.elapsed() < self.cog_latest_ttl().min(record.max_age) {
            return Ok(true);
        }
        record.current = None;
        let (probe, policy) = self.with_cache_reload().cog_header(&cog.uri, 1).await?;
        self.telemetry
            .write(|t| t.remote_bytes_fetched += probe.bytes.len() as u64);
        let current = cogzilla_tiler::RemoteValidator::from_response(&probe) == cog.validator
            && record
                .total_size
                .zip(probe.total_size)
                .is_none_or(|(old, new)| old == new);
        record.total_size = probe.total_size.or(record.total_size);
        record.checked = FreshnessClock::now();
        record.max_age = response_max_age(policy.as_deref());
        record.current = Some(current);
        Ok(current)
    }

    async fn reopen_stale_cog(
        &self,
        uri: &str,
        id: u64,
    ) -> Result<Arc<cogzilla_tiler::OpenedCog>, IoError> {
        self.invalidate_uri(uri);
        let mut store = self.with_cache_reload();
        store.reload_policy = ReloadPolicy::ReloadEvictedCog;
        store.open_cog(uri, id).await
    }

    async fn open_cog(
        &self,
        uri: &str,
        id: u64,
    ) -> Result<Arc<cogzilla_tiler::OpenedCog>, IoError> {
        let remote = is_http_uri(uri) && self.lookup_local(uri).is_none();
        #[cfg(target_arch = "wasm32")]
        let remote = remote && self.lookup_local_blob(uri).is_none();
        if !remote {
            return Ok(Arc::new(
                cogzilla_tiler::open_cog_with_store(self, uri, id).await?,
            ));
        }
        let (header, policy) = self
            .cog_header(uri, cogzilla_tiler::INITIAL_HEADER_FETCH_BYTES)
            .await?;
        self.telemetry.write(|t| {
            t.cache_misses += 1;
            t.remote_bytes_fetched += header.bytes.len() as u64;
        });
        let total_size = header.total_size;
        let cog = Arc::new(cogzilla_tiler::open_cog_from_header(self, uri, id, header).await?);
        self.cog_entries.write(|entries| {
            entries.retain(|_, e| e.handle.strong_count() > 0);
            entries.insert(
                id,
                CogEntry {
                    handle: Arc::downgrade(&cog),
                    freshness: Arc::new(futures_util::lock::Mutex::new(CogFreshness {
                        checked: FreshnessClock::now(),
                        max_age: response_max_age(policy.as_deref()),
                        total_size,
                        current: None,
                    })),
                },
            );
        });
        Ok(cog)
    }
}
