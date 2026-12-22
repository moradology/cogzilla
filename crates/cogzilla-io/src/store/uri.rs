#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use super::CogStore;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use crate::backend::IoError;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use crate::byte_store::ByteStore;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use std::sync::Arc;

/// Result of a conditional full-object fetch (see `CogStore::fetch_uri_bytes_conditional`).
#[derive(Debug, Clone)]
pub enum ConditionalBytes {
    /// Origin confirmed the cached validator is still current (`304 Not Modified`).
    NotModified,
    /// Object bytes fetched (initial fetch, modified content, or unconditional fetch).
    Modified {
        bytes: bytes::Bytes,
        validator: Option<crate::error::RemoteValidator>,
    },
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
fn range_error(error: IoError, uri: &str) -> IoError {
    match error {
        IoError::SourceChanged { url } if url == "local-file" => IoError::SourceChanged {
            url: crate::error::redact_http_url(uri),
        },
        other => other,
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl ByteStore for CogStore {
    fn decode_working_memory(&self) -> Option<&Arc<cogzilla_rt::WorkingMemoryBudget>> {
        (self.working_mem_configured || !self.working_mem.is_unlimited())
            .then_some(&self.working_mem)
    }

    fn get_range(
        &self,
        uri: &str,
        offset: u64,
        len: u64,
    ) -> impl std::future::Future<Output = Result<crate::backend::RangeResponse, IoError>>
    + crate::byte_store::MaybeSend {
        self.get_range_validated(uri, offset, len, None)
    }

    fn get_range_validated(
        &self,
        uri: &str,
        offset: u64,
        len: u64,
        validator: Option<&crate::backend::RemoteValidator>,
    ) -> impl std::future::Future<Output = Result<crate::backend::RangeResponse, IoError>>
    + crate::byte_store::MaybeSend {
        let store = self.clone();
        let uri_owned = uri.to_string();
        let val = validator.cloned();
        async move {
            let end = crate::byte_store::checked_range_end(offset, len)?;
            let src = store.cached_or_open_source(&uri_owned)?;
            src.fetch_range_with_meta(offset, end, val.as_ref())
                .await
                .map_err(|e| range_error(e, &uri_owned))
        }
    }

    async fn get_ranges(
        &self,
        uri: &str,
        reqs: &[crate::backend::TileByteReq],
        max_concurrency: usize,
    ) -> Result<Vec<bytes::Bytes>, IoError> {
        self.get_ranges_validated(uri, reqs, max_concurrency, None)
            .await
    }

    async fn get_ranges_validated(
        &self,
        uri: &str,
        reqs: &[crate::backend::TileByteReq],
        max_concurrency: usize,
        validator: Option<&crate::backend::RemoteValidator>,
    ) -> Result<Vec<bytes::Bytes>, IoError> {
        self.fetch_uri_ranges_with(uri, reqs, Some(max_concurrency), validator, |r| {
            (r.offset, u64::from(r.len))
        })
        .await
        .map_err(|e| range_error(e, uri))
    }

    fn get_suffix(
        &self,
        uri: &str,
        suffix_len: u64,
    ) -> impl std::future::Future<Output = Result<Option<crate::backend::RangeResponse>, IoError>>
    + crate::byte_store::MaybeSend {
        let store = self.clone();
        let uri_owned = uri.to_string();
        async move {
            let src = store.cached_or_open_source(&uri_owned)?;
            src.fetch_suffix_with_meta(suffix_len)
                .await
                .map_err(|e| range_error(e, &uri_owned))
        }
    }

    fn get_size(
        &self,
        uri: &str,
    ) -> impl std::future::Future<Output = Result<Option<u64>, IoError>> + crate::byte_store::MaybeSend
    {
        let store = self.clone();
        let uri_owned = uri.to_string();
        async move {
            let src = match store.cached_or_open_source(&uri_owned) {
                Ok(src) => src,
                Err(ref e)
                    if matches!(
                        e.root(),
                        IoError::Fs(io_err) if io_err.kind() == std::io::ErrorKind::NotFound
                    ) =>
                {
                    return Ok(None);
                }
                Err(e) => return Err(e),
            };
            src.fetch_size().await
        }
    }

    fn get_bytes_capped(
        &self,
        uri: &str,
        max_bytes: usize,
    ) -> impl std::future::Future<Output = Result<bytes::Bytes, IoError>> + crate::byte_store::MaybeSend
    {
        let store = self.clone();
        let uri_owned = uri.to_string();
        async move { store.fetch_uri_bytes(&uri_owned, max_bytes).await }
    }

    fn list_prefix(
        &self,
        uri_prefix: &str,
        max_keys: usize,
    ) -> impl std::future::Future<Output = Result<Vec<String>, IoError>> + crate::byte_store::MaybeSend
    {
        let store = self.clone();
        let prefix = uri_prefix.to_string();
        async move { store.list_uri_prefix(&prefix, max_keys).await }
    }

    fn head_validator(
        &self,
        uri: &str,
    ) -> impl std::future::Future<Output = Option<String>> + crate::byte_store::MaybeSend {
        let (store, uri) = (self.clone(), uri.to_string());
        async move { store.head_uri_validator(&uri).await }
    }

    fn head_validator_probe(
        &self,
        uri: &str,
    ) -> impl std::future::Future<Output = Result<crate::HeadProbe, IoError>>
    + crate::byte_store::MaybeSend {
        let (store, uri) = (self.clone(), uri.to_string());
        async move { store.head_uri_validator_probe(&uri).await }
    }

    fn provider_mount_id(&self, uri: &str) -> Option<u64> {
        self.custom_scheme_mount_id(uri)
    }

    fn get_object_conditional(
        &self,
        uri: &str,
        max_bytes: usize,
        validator: Option<&crate::backend::RemoteValidator>,
    ) -> impl std::future::Future<Output = Result<ConditionalBytes, IoError>>
    + crate::byte_store::MaybeSend {
        let (store, uri, val) = (self.clone(), uri.to_string(), validator.cloned());
        async move {
            store
                .fetch_uri_bytes_conditional(&uri, max_bytes, val.as_ref())
                .await
        }
    }

    fn is_unchanged(
        &self,
        uri: &str,
        validator: &crate::backend::RemoteValidator,
    ) -> impl std::future::Future<Output = bool> + crate::byte_store::MaybeSend {
        let (store, uri, val) = (self.clone(), uri.to_string(), validator.clone());
        async move { store.revalidate_uri(&uri, &val).await.unwrap_or(false) }
    }

    fn remote_cache_ttl(&self) -> std::time::Duration {
        CogStore::remote_cache_ttl(self)
    }

    fn max_open_uris(&self) -> usize {
        CogStore::max_open_uris(self)
    }

    fn is_local_fs(&self) -> bool {
        true
    }

    fn handles_custom_uri(&self, uri: &str) -> bool {
        self.custom_scheme_store(uri).is_some()
    }

    fn invalidate_source(&self, uri: &str) {
        self.invalidate_uri(uri, None);
    }

    fn invalidate_all_sources(&self) {
        self.clear_open_uris_in_memory();
    }

    fn store_id(&self) -> u64 {
        self.inner.store_id
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl CogStore {
    /// Fetch a full metadata object (STAC Item JSON, MosaicJSON, etc.) from any supported URI
    /// (`s3://`, `/vsis3/`, `gs://`, `/vsigs/`, `az://`, `abfs(s)://`, `/vsiaz/`, `http(s)://`,
    /// `file://`, or local path) with allowlist checks, dynamic cloud auth (IAM/IRSA/ECS/IMDSv2,
    /// GCS ADC/GCE metadata, Azure SharedKey/SAS/Bearer), AIMD concurrency limiting, transient
    /// retries, and a hard streaming byte cap (`max_bytes`) to prevent OOM.
    pub async fn fetch_uri_bytes(
        &self,
        uri: &str,
        max_bytes: usize,
    ) -> Result<bytes::Bytes, IoError> {
        self.allowlist.check_url(uri)?;
        self.open_source_unchecked(uri)?
            .fetch_object_capped(max_bytes)
            .await
    }

    /// Fetch a full metadata object like [`Self::fetch_uri_bytes`], optionally revalidating
    /// against `validator` (`If-None-Match` / `If-Modified-Since` for HTTP(S), or conditional
    /// revalidation for cloud object stores).
    ///
    /// Returns [`ConditionalBytes::NotModified`] when the origin confirms the cached copy is
    /// still current (`304 Not Modified`), or [`ConditionalBytes::Modified`] with the fetched
    /// bytes and any `ETag` / `Last-Modified` validator returned by the origin.
    pub async fn fetch_uri_bytes_conditional(
        &self,
        uri: &str,
        max_bytes: usize,
        validator: Option<&crate::backend::RemoteValidator>,
    ) -> Result<ConditionalBytes, IoError> {
        self.allowlist.check_url(uri)?;
        self.open_source_unchecked(uri)?
            .fetch_object_capped_conditional(max_bytes, validator)
            .await
    }

    /// Fetch an exclusive half-open byte range `[start, end)` from any URI supported by
    /// `cogzilla-io` (`s3://`, `gs://`, `az://`, `abfs://`, `abfss://`, `http://`, `https://`,
    /// `/vsi*`, `file://`, or local path), reusing the shared client pool, cloud credential chain,
    /// allowlist, AIMD concurrency limiter, and `IoMetrics`.
    ///
    /// Legacy scalar form. Takes half-open `[start, end)` bounds (matching `CogSource::fetch_range`), unlike
    /// [`Self::fetch_uri_ranges`] and [`ByteStore::get_range`], which take `(offset, len)`.
    /// Prefer [`Self::fetch_uri_byte_range`] with [`crate::ByteRange`] to avoid mixing up the
    /// two conventions.
    pub async fn fetch_uri_range(
        &self,
        uri: &str,
        start: u64,
        end: u64,
    ) -> Result<bytes::Bytes, IoError> {
        self.allowlist.check_url(uri)?;
        let source = self.open_source_unchecked(uri)?;
        let len = end.saturating_sub(start);
        if !source.is_local()
            && self.range_coalescer.is_enabled()
            && len > 0
            && len <= u32::MAX as u64
        {
            match self.range_coalescer.try_bypass_sparse(
                &source,
                None,
                std::iter::once((start, len as u32)),
            ) {
                Ok(bypass) => {
                    let resp = source.fetch_range_with_meta(start, end, None).await?;
                    let item = crate::backend::TileByteReq {
                        slot: 0,
                        offset: start,
                        len: len as u32,
                    };
                    let bytes =
                        crate::byte_store::slice_coalesced_span_item(uri, start, end, item, &resp)?;
                    bypass.finish_ok();
                    return Ok(bytes);
                }
                Err(origin) => {
                    let mut results = self
                        .range_coalescer
                        .fetch_uri_ranges(source, None, &[(start, len as u32)], None, origin)
                        .await
                        .map_err(IoError::Shared)?;
                    return Ok(results.pop().unwrap_or_default());
                }
            }
        }
        source.fetch_range(start, end).await
    }

    /// Fetch a typed [`crate::ByteRange`] (`[range.start, range.end)`) from `uri`.
    ///
    /// Zero-overhead wrapper around [`Self::fetch_uri_range`] that eliminates ambiguity between
    /// half-open `[start, end)` bounds and `(offset, len)` pairs.
    #[inline]
    pub async fn fetch_uri_byte_range(
        &self,
        uri: &str,
        range: crate::ByteRange,
    ) -> Result<bytes::Bytes, IoError> {
        self.fetch_uri_range(uri, range.start, range.end).await
    }

    /// Fetch multiple `(offset, len)` byte ranges from `uri` in caller order, coalescing
    /// nearby ranges into fewer upstream `Range` GETs via [`crate::backend::coalesce_ranges`]
    /// even when cross-request batching is disabled (the library default).
    ///
    /// Legacy tuple form. Each element of `ranges` is `(offset, len)` (byte offset + byte length, matching
    /// [`ByteStore::get_range`]), NOT half-open `[start, end)` like [`Self::fetch_uri_range`].
    /// Prefer [`Self::fetch_uri_byte_ranges`] with [`crate::ByteRange`] to avoid mixing up the
    /// two conventions. Ranges with `len > u32::MAX` are fetched directly via
    /// `CogSource::fetch_range` without truncating to `u32`.
    pub async fn fetch_uri_ranges(
        &self,
        uri: &str,
        ranges: &[(u64, u64)],
    ) -> Result<Vec<bytes::Bytes>, IoError> {
        self.fetch_uri_ranges_with(uri, ranges, None, None, |&r| r)
            .await
    }

    /// Validator-aware variant of [`Self::fetch_uri_ranges`].
    ///
    /// When `validator` is present, each coalesced span is fetched with `If-Match` / response
    /// validator verification via `CogSource::fetch_range_with_meta`, returning
    /// [`IoError::SourceChanged`] if the upstream object revision changed.
    pub async fn fetch_uri_ranges_validated(
        &self,
        uri: &str,
        ranges: &[(u64, u64)],
        validator: Option<&crate::backend::RemoteValidator>,
    ) -> Result<Vec<bytes::Bytes>, IoError> {
        self.fetch_uri_ranges_with(uri, ranges, None, validator, |&r| r)
            .await
    }

    /// Fetch multiple typed [`crate::ByteRange`]s from `uri` in caller order, coalescing
    /// nearby ranges into fewer upstream `Range` GETs.
    ///
    /// Zero-overhead wrapper around the same coalesced batch path as [`Self::fetch_uri_ranges`]
    /// that eliminates ambiguity between half-open `[start, end)` bounds and `(offset, len)` pairs.
    pub async fn fetch_uri_byte_ranges(
        &self,
        uri: &str,
        ranges: &[crate::ByteRange],
    ) -> Result<Vec<bytes::Bytes>, IoError> {
        self.fetch_uri_ranges_with(uri, ranges, None, None, |r| r.to_offset_len())
            .await
    }

    async fn fetch_uri_ranges_with<T>(
        &self,
        uri: &str,
        ranges: &[T],
        max_concurrency: Option<usize>,
        validator: Option<&crate::backend::RemoteValidator>,
        to_offset_len: fn(&T) -> (u64, u64),
    ) -> Result<Vec<bytes::Bytes>, IoError> {
        use crate::backend::{TileByteReq, coalesce_ranges};

        let validator = validator.filter(|v| v.is_present());
        self.allowlist.check_url(uri)?;
        if ranges.is_empty() {
            return Ok(Vec::new());
        }

        let source = self.cached_or_open_source(uri)?;

        let mut reqs = Vec::with_capacity(ranges.len());
        let mut oversized = Vec::new();
        for (slot, item) in ranges.iter().enumerate() {
            let (offset, len) = to_offset_len(item);
            if len == 0 {
                continue;
            }
            crate::byte_store::checked_range_end(offset, len)?;
            if let Ok(len32) = u32::try_from(len) {
                reqs.push(TileByteReq {
                    slot,
                    offset,
                    len: len32,
                });
            } else {
                oversized.push((slot, offset, len));
            }
        }

        let mut out = vec![bytes::Bytes::new(); ranges.len()];
        let mut sparse_bypass = None;
        if !source.is_local() && !reqs.is_empty() && self.range_coalescer.is_enabled() {
            let bypass = if reqs.len() == 1 {
                self.range_coalescer.try_bypass_sparse(
                    &source,
                    validator,
                    reqs.iter().map(|r| (r.offset, r.len)),
                )
            } else {
                Err(None)
            };
            match bypass {
                Ok(guard) => sparse_bypass = Some(guard),
                Err(origin) => {
                    let offsets = reqs.iter().map(|r| (r.offset, r.len)).collect::<Vec<_>>();
                    let slices = self
                        .range_coalescer
                        .fetch_uri_ranges(
                            source.clone(),
                            validator.cloned(),
                            &offsets,
                            max_concurrency,
                            origin,
                        )
                        .await
                        .map_err(IoError::Shared)?;
                    for (req, slice) in reqs.drain(..).zip(slices) {
                        out[req.slot] = slice;
                    }
                }
            }
        }
        let spans = coalesce_ranges(
            reqs,
            self.range_coalescer.gap_threshold(),
            self.range_coalescer.max_span_bytes(),
        );
        let mut fetched_spans = Vec::with_capacity(spans.len());
        if spans.len() <= 1 {
            for span in spans {
                let resp = source
                    .fetch_range_with_meta(span.start, span.end, validator)
                    .await?;
                fetched_spans.push((span, resp));
            }
        } else {
            let concurrency = max_concurrency.unwrap_or(8).clamp(1, spans.len());
            let sem = Arc::new(tokio::sync::Semaphore::new(concurrency));
            let mut join_set = tokio::task::JoinSet::new();
            for span in spans {
                let src = source.clone();
                let sem_cloned = std::sync::Arc::clone(&sem);
                let val_cloned = validator.cloned();
                join_set.spawn(async move {
                    let _permit = sem_cloned.acquire_owned().await.map_err(|_| {
                        IoError::Fs(std::io::Error::other("range batch semaphore closed"))
                    })?;
                    let resp = src
                        .fetch_range_with_meta(span.start, span.end, val_cloned.as_ref())
                        .await?;
                    Ok::<_, IoError>((span, resp))
                });
            }
            loop {
                let next = {
                    let _upstream_wait =
                        (!source.is_local()).then(crate::upstream_wait::track_upstream_wait);
                    join_set.join_next().await
                };
                let Some(res) = next else {
                    break;
                };
                let item = res.map_err(|e| {
                    IoError::Fs(std::io::Error::other(format!("range task failed: {e}")))
                })??;
                fetched_spans.push(item);
            }
        }

        for (span, resp) in fetched_spans {
            crate::byte_store::slice_coalesced_span_items(uri, span, &resp, &mut out)?;
        }

        for (slot, offset, len) in oversized {
            out[slot] = if let Some(val) = validator {
                source
                    .fetch_range_with_meta(offset, offset + len, Some(val))
                    .await?
                    .bytes
            } else {
                source.fetch_range(offset, offset + len).await?
            };
        }

        if let Some(bypass) = sparse_bypass {
            bypass.finish_ok();
        }
        Ok(out)
    }

    /// Fetch the last `suffix_bytes` of a URI AND its total byte size in a single round-trip
    /// using HTTP `Range: bytes=-{suffix_bytes}` + `Content-Range` (eliminating a separate `HEAD`
    /// RTT for Zarr v3 `sharding_indexed` footers on HTTP(S) and S3).
    ///
    /// Returns `Ok(None)` when the backend/origin does not support suffix ranges or omits the
    /// total size in `Content-Range`, allowing callers to fall back to `fetch_uri_size` +
    /// `fetch_uri_range`.
    pub async fn fetch_uri_suffix_with_size(
        &self,
        uri: &str,
        suffix_bytes: u64,
    ) -> Result<Option<(bytes::Bytes, u64)>, IoError> {
        self.allowlist.check_url(uri)?;
        let source = self.open_source_unchecked(uri)?;
        source.fetch_suffix_with_size(suffix_bytes).await
    }

    /// Fetch the last `suffix_bytes` of a URI along with total size and response validators
    /// (`ETag` / `Last-Modified`).
    pub async fn fetch_uri_suffix_with_meta(
        &self,
        uri: &str,
        suffix_bytes: u64,
    ) -> Result<Option<crate::backend::RangeResponse>, IoError> {
        self.allowlist.check_url(uri)?;
        let source = self.open_source_unchecked(uri)?;
        source.fetch_suffix_with_meta(suffix_bytes).await
    }

    /// Whether a remote object still matches `validator`, at the cost of one conditional 1-byte GET.
    pub async fn revalidate_uri(
        &self,
        uri: &str,
        validator: &crate::backend::RemoteValidator,
    ) -> Result<bool, IoError> {
        self.allowlist.check_url(uri)?;
        self.open_source_unchecked(uri)?
            .revalidate_remote(validator)
            .await
    }

    /// Cheaply probe an HTTP(S) or cloud (`s3://`, `gs://`, `az://`/`abfs://`) URI to extract a
    /// freshness validator (`ETag` / `Last-Modified` / `Content-Length`). Returns `None` for
    /// local paths, if the origin does not support the probe, or if no validator headers are
    /// returned.
    pub async fn head_uri_validator(&self, uri: &str) -> Option<String> {
        match self.head_uri_validator_probe(uri).await {
            Ok(crate::HeadProbe::Found(v)) => Some(v),
            _ => None,
        }
    }

    /// Typed variant of [`Self::head_uri_validator`] that distinguishes confirmed absence
    /// (`404`/`410`), unsupported `HEAD` (`405`/`501` or `2xx` without validator headers), and
    /// transient HTTP/transport failures (`5xx`, timeout, `401`/`403`) so callers like Zarr warm
    /// validation never mistake a `503` or `405` for a missing `zarr.json` (#3400).
    pub async fn head_uri_validator_probe(&self, uri: &str) -> Result<crate::HeadProbe, IoError> {
        self.allowlist.check_url(uri)?;
        if let Some(store) = self.custom_scheme_store(uri) {
            return store.head_validator_probe(uri).await;
        }
        let http_uri = uri.strip_prefix("/vsicurl/").unwrap_or(uri);
        if http_uri.starts_with("http://") || http_uri.starts_with("https://") {
            let limiter = self.limiter_for_uri(http_uri);
            let permit = limiter.acquire().await;
            let resp = {
                let _upstream_wait = crate::upstream_wait::track_upstream_wait();
                self.client
                    .head(http_uri)
                    .send()
                    .await
                    .map_err(|e| IoError::Transport(e.to_string()))?
            };
            let status = resp.status().as_u16();
            if status == 429 || status == 503 {
                permit.on_throttle();
            } else {
                permit.on_success();
            }
            if status == 404 || status == 410 {
                return Ok(crate::HeadProbe::Absent);
            }
            if status == 405 || status == 501 {
                return Ok(crate::HeadProbe::Unsupported);
            }
            if !resp.status().is_success() {
                return Err(IoError::HttpStatus {
                    status,
                    url: crate::backend::redact_http_url(http_uri),
                });
            }
            let et = resp
                .headers()
                .get(reqwest::header::ETAG)
                .and_then(|v| v.to_str().ok())
                .unwrap_or("");
            let lm = resp
                .headers()
                .get(reqwest::header::LAST_MODIFIED)
                .and_then(|v| v.to_str().ok())
                .unwrap_or("");
            let cl = resp
                .headers()
                .get(reqwest::header::CONTENT_LENGTH)
                .and_then(|v| v.to_str().ok())
                .unwrap_or("");
            if et.is_empty() && lm.is_empty() && cl.is_empty() {
                return Ok(crate::HeadProbe::Unsupported);
            }
            return Ok(crate::HeadProbe::Found(format!("http:{et}:{lm}:{cl}")));
        }
        if is_cloud_scheme(uri) {
            let source = self.open_source_unchecked(uri)?;
            let rr = match source.fetch_range_with_meta(0, 1, None).await {
                Ok(rr) => rr,
                Err(e)
                    if matches!(
                        e.root(),
                        IoError::HttpStatus {
                            status: 404 | 410,
                            ..
                        }
                    ) =>
                {
                    return Ok(crate::HeadProbe::Absent);
                }
                Err(e) => return Err(e),
            };
            let et = rr.etag.as_deref().unwrap_or("");
            let lm = rr.last_modified.as_deref().unwrap_or("");
            let cl = rr.total_size.map(|n| n.to_string()).unwrap_or_default();
            if et.is_empty() && lm.is_empty() && cl.is_empty() {
                return Ok(crate::HeadProbe::Unsupported);
            }
            return Ok(crate::HeadProbe::Found(format!("cloud:{et}:{lm}:{cl}")));
        }
        Ok(crate::HeadProbe::Unsupported)
    }

    /// Return the total byte size of a URI using the shared pooled client (`HEAD` for HTTP(S),
    /// `metadata` for local files), or `Ok(None)` on `404`.
    pub async fn fetch_uri_size(&self, uri: &str) -> Result<Option<u64>, IoError> {
        self.allowlist.check_url(uri)?;
        if let Some(store) = self.custom_scheme_store(uri) {
            return store.get_size(uri).await;
        }
        let http_uri = uri.strip_prefix("/vsicurl/").unwrap_or(uri);
        if http_uri.starts_with("http://") || http_uri.starts_with("https://") {
            let limiter = self.limiter_for_uri(http_uri);
            let fetch_deadline = limiter.fetch_deadline();
            let overall_deadline = tokio::time::Instant::now() + fetch_deadline;
            let permit = limiter.acquire_until(overall_deadline).await?;
            let resp =
                match tokio::time::timeout_at(overall_deadline, self.client.head(http_uri).send())
                    .await
                {
                    Ok(Ok(r)) => r,
                    Ok(Err(e)) => {
                        if e.is_timeout() {
                            permit.on_throttle();
                        }
                        return Err(crate::backend::io_error_from_reqwest(e));
                    }
                    Err(_) => {
                        permit.on_throttle();
                        return Err(crate::retry::deadline_exceeded_error(
                            fetch_deadline,
                            &crate::backend::redact_http_url(http_uri),
                        ));
                    }
                };
            let status = resp.status().as_u16();
            if status == 404 {
                permit.on_success();
                return Ok(None);
            }
            if !resp.status().is_success() {
                let has_retry_after = resp.headers().contains_key(reqwest::header::RETRY_AFTER);
                if crate::retry::is_throttle_response(status, has_retry_after) {
                    permit.on_throttle();
                }
                return Err(IoError::HttpStatus {
                    status,
                    url: crate::backend::redact_http_url(http_uri),
                });
            }
            permit.on_success();
            let len = resp
                .headers()
                .get(reqwest::header::CONTENT_LENGTH)
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.parse::<u64>().ok())
                .ok_or_else(|| IoError::HttpStatus {
                    status: 502,
                    url: crate::backend::redact_http_url(http_uri),
                })?;
            return Ok(Some(len));
        }
        if is_cloud_scheme(uri) {
            let source = self.open_source_unchecked(uri)?;
            return source.fetch_size().await;
        }
        let local = crate::backend::resolve_local_or_reject_scheme(uri)?;
        match std::fs::metadata(local) {
            Ok(meta) => Ok(Some(meta.len())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(IoError::Fs(e)),
        }
    }

    /// List object keys (relative to `uri_prefix`, sorted lexicographically, capped at
    /// `max_keys`) across local directories, `s3://`, `gs://`, and `az://`/`abfs://`.
    ///
    /// The result is the first `max_keys` keys (at most 100,000): cloud listings are read page
    /// by page until that many are collected. A caller that needs every key asks for one more
    /// than it accepts and treats a full result as too many.
    ///
    /// Plain `http://`/`https://` origins return [`IoError::Unsupported`] (`501`) because
    /// static HTTP has no standard object-listing API.
    pub async fn list_uri_prefix(
        &self,
        uri_prefix: &str,
        max_keys: usize,
    ) -> Result<Vec<String>, IoError> {
        self.allowlist.check_url(uri_prefix)?;
        let capped = max_keys.clamp(1, crate::xml::MAX_LIST_KEYS);
        if let Some(store) = self.custom_scheme_store(uri_prefix) {
            return store.list_prefix(uri_prefix, capped).await;
        }
        if crate::backend::parse_http_uri(uri_prefix)?.is_some() {
            return Err(IoError::Unsupported(
                "prefix listing is unavailable on plain HTTP(S) origins (use s3://, gs://, az://, local filesystem, or specify an explicit snapshot or tag)".into(),
            ));
        }

        let ends_slash = uri_prefix.ends_with('/');
        // A directory-marker object named exactly like the prefix is dropped below; ask for
        // one more key so it does not take the place of a real one.
        let backend_keys = capped + usize::from(ends_slash);
        if is_cloud_scheme(uri_prefix) {
            let probe = if ends_slash {
                format!("{uri_prefix}__probe__")
            } else {
                uri_prefix.to_string()
            };
            let source = self.open_source_unchecked(&probe).map_err(|e| match e {
                IoError::InvalidUri(_) => IoError::InvalidUri(uri_prefix.to_string()),
                other => other,
            })?;
            let (prefix, keys) = source
                .list_cloud_prefix(
                    |k| {
                        if ends_slash {
                            k.strip_suffix("__probe__").unwrap_or(k).to_string()
                        } else {
                            k.to_string()
                        }
                    },
                    backend_keys,
                )
                .await?;
            let mut rel: Vec<String> = keys
                .into_iter()
                .filter_map(|k| {
                    let s = k
                        .strip_prefix(&prefix)
                        .unwrap_or(&k)
                        .trim_start_matches('/');
                    (!s.is_empty()).then(|| s.to_string())
                })
                .collect();
            rel.sort();
            rel.dedup();
            rel.truncate(capped);
            return Ok(rel);
        }

        let local_raw = crate::backend::resolve_local_or_reject_scheme(uri_prefix)?;
        let path = std::path::Path::new(local_raw);
        let (dir, name_prefix) = if ends_slash || path.is_dir() {
            (path, "")
        } else {
            let parent = path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| std::path::Path::new("."));
            let stem = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
            (parent, stem)
        };
        let rd = match std::fs::read_dir(dir) {
            Ok(r) => r,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(IoError::Fs(e)),
        };
        let mut names = Vec::new();
        for entry in rd {
            let entry = entry?;
            let fname = entry.file_name();
            let s = fname.to_string_lossy();
            if name_prefix.is_empty() || s.starts_with(name_prefix) {
                let rel = s.strip_prefix(name_prefix).unwrap_or(&s).to_string();
                if !rel.is_empty() {
                    names.push(rel);
                }
            }
        }
        names.sort();
        names.dedup();
        names.truncate(capped);
        Ok(names)
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub(super) fn is_cloud_scheme(uri: &str) -> bool {
    uri.starts_with("s3://")
        || uri.starts_with("/vsis3/")
        || uri.starts_with("gs://")
        || uri.starts_with("/vsigs/")
        || uri.starts_with("az://")
        || uri.starts_with("abfs://")
        || uri.starts_with("abfss://")
        || uri.starts_with("/vsiaz/")
}
