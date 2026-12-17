use super::heavy_lane_permits;
use super::ranges::MAX_COALESCED_SPAN;
use super::registry::{BoundedViewCache, CogStoreInner, MAX_NODATA_VIEWS, MAX_RPC_VIEWS};
use super::{CogStore, range_gap_threshold_bytes};
use crate::backend::IoError;
use crate::backend::IoMetrics;
use crate::cache::SingleflightBlockCache;
use crate::disk_cache::DiskBlockCache;
use crate::limiter::{AimdLimiter, OriginLimiterPool, upstream_origin_key};
use crate::s3::S3Config;
use dashmap::DashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

const DEFAULT_MAX_OPEN_URIS: usize = 4096;
/// Default remote cache revalidation TTL in seconds.
const DEFAULT_REMOTE_CACHE_TTL_SECS: u64 = 5;

static NEXT_STORE_ID: AtomicU64 = AtomicU64::new(1);

/// Standard environment variables specifying additional PEM root CA bundle files
/// for outbound HTTPS requests, checked in priority order and deduplicated by path.
const CUSTOM_CA_BUNDLE_ENV_VARS: &[&str] = &[
    "SSL_CERT_FILE",
    "AWS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
    "REQUESTS_CA_BUNDLE",
];

pub(super) fn custom_ca_bundle_paths_from<F>(lookup: F) -> Vec<(&'static str, String)>
where
    F: Fn(&str) -> Option<String>,
{
    let mut paths: Vec<(&'static str, String)> = Vec::new();
    for &var in CUSTOM_CA_BUNDLE_ENV_VARS {
        let Some(raw) = lookup(var) else {
            continue;
        };
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        if !paths.iter().any(|(_, existing)| existing == trimmed) {
            paths.push((var, trimmed.to_string()));
        }
    }
    paths
}

pub(super) fn parse_pem_ca_certs(pem_bytes: &[u8]) -> Result<Vec<reqwest::Certificate>, String> {
    match reqwest::Certificate::from_pem_bundle(pem_bytes) {
        Ok(certs) if !certs.is_empty() => Ok(certs),
        Ok(_) => Err("no PEM CERTIFICATE blocks found".to_string()),
        Err(e) => Err(e.to_string()),
    }
}

pub(super) fn load_custom_ca_certs_from_paths(
    paths: &[(&str, String)],
) -> (Vec<reqwest::Certificate>, Vec<String>) {
    let mut certs = Vec::new();
    let mut warnings = Vec::new();
    for (var, path) in paths {
        let pem_bytes = match std::fs::read(path) {
            Ok(bytes) => bytes,
            Err(e) => {
                warnings.push(format!("{var}={path:?}: failed to read CA bundle: {e}"));
                continue;
            }
        };
        match parse_pem_ca_certs(&pem_bytes) {
            Ok(parsed) => certs.extend(parsed),
            Err(e) => {
                warnings.push(format!(
                    "{var}={path:?}: failed to parse PEM CA certificates: {e}"
                ));
            }
        }
    }
    (certs, warnings)
}

pub(crate) fn load_custom_ca_certs_from_env() -> Vec<reqwest::Certificate> {
    let paths = custom_ca_bundle_paths_from(|var| std::env::var(var).ok());
    let (certs, warnings) = load_custom_ca_certs_from_paths(&paths);
    for warning in warnings {
        eprintln!("cogzilla-io: warning: {warning}");
    }
    certs
}

pub(crate) fn apply_custom_ca_certs(
    mut builder: reqwest::ClientBuilder,
    certs: &[reqwest::Certificate],
) -> reqwest::ClientBuilder {
    for cert in certs {
        builder = builder.add_root_certificate(cert.clone());
    }
    builder
}

/// Build default outbound HTTP headers from standard GDAL environment variables:
/// `GDAL_HTTP_BEARER`, `GDAL_HTTP_USERPWD`, `GDAL_HTTP_HEADERS`, and `GDAL_HTTP_HEADER_FILE`.
/// Only attached when an explicit prefix allowlist is configured so credentials can
/// never be exfiltrated to arbitrary attacker-controlled origins via SSRF.
fn build_gdal_http_headers(
    allowlist: &crate::allowlist::UrlAllowlist,
) -> reqwest::header::HeaderMap {
    use reqwest::header::{AUTHORIZATION, HeaderMap, HeaderName, HeaderValue};

    let mut headers = HeaderMap::new();
    if !allowlist.is_enabled() {
        return headers;
    }
    let mut push_line = |line: &str| {
        if let Some((k, v)) = line.split_once(':')
            && let (Ok(name), Ok(mut val)) = (
                HeaderName::from_bytes(k.trim().as_bytes()),
                HeaderValue::from_str(v.trim()),
            )
        {
            val.set_sensitive(true);
            headers.insert(name, val);
        }
    };

    if let Ok(path) = std::env::var("GDAL_HTTP_HEADER_FILE")
        && !path.trim().is_empty()
        && let Ok(contents) = std::fs::read_to_string(path.trim())
    {
        for line in contents.lines() {
            push_line(line);
        }
    }
    if let Ok(raw) = std::env::var("GDAL_HTTP_HEADERS") {
        for part in raw.split(['\n', '\r']) {
            push_line(part);
        }
    }
    if let Some(bearer) = std::env::var("GDAL_HTTP_BEARER")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
    {
        if let Ok(mut val) = HeaderValue::from_str(&format!("Bearer {bearer}")) {
            val.set_sensitive(true);
            headers.insert(AUTHORIZATION, val);
        }
    } else if let Some(userpwd) = std::env::var("GDAL_HTTP_USERPWD")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
    {
        use base64::Engine as _;
        let b64 = base64::engine::general_purpose::STANDARD.encode(userpwd.as_bytes());
        if let Ok(mut val) = HeaderValue::from_str(&format!("Basic {b64}")) {
            val.set_sensitive(true);
            headers.insert(AUTHORIZATION, val);
        }
    }
    headers
}

/// Default decoded block-cache capacity used by [`CogStoreBuilder::new`] (256 MiB).
const DEFAULT_BUILDER_CACHE_MB: usize = 256;

/// Ergonomic builder for constructing a [`CogStore`] with named options.
///
/// Start via [`CogStore::builder()`] or [`CogStoreBuilder::new()`]. All options have sensible
/// defaults:
/// - `cache_mb`: `256` MiB decoded L1 block cache
/// - `raw_cache_mb`: half of `cache_mb` (compressed L1 raw-block cache)
/// - `disk_cache`: disabled (`None`)
/// - `allowlist`: loaded by [`crate::UrlAllowlist::from_env`]
/// - `range_coalescing`: defer to `COGZILLA_RANGE_COALESCE_MS` (default 0 ms, off)
pub struct CogStoreBuilder {
    cache_bytes: usize,
    raw_cache_bytes: Option<usize>,
    disk_cache: Option<Arc<DiskBlockCache>>,
    allowlist: Option<crate::allowlist::UrlAllowlist>,
    range_coalescing: Option<(Duration, Duration)>,
    custom_ca_pems: Vec<Vec<u8>>,
    upstream_limiter: Option<Arc<OriginLimiterPool>>,
    working_mem: Option<Arc<cogzilla_rt::WorkingMemoryBudget>>,
    scheme_stores: Vec<(String, Arc<dyn crate::erased::ErasedByteStore>)>,
    fallback_store: Option<Arc<dyn crate::erased::ErasedByteStore>>,
}

impl std::fmt::Debug for CogStoreBuilder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CogStoreBuilder")
            .field("cache_bytes", &self.cache_bytes)
            .field("raw_cache_bytes", &self.raw_cache_bytes)
            .field("disk_cache", &self.disk_cache.is_some())
            .field("allowlist", &self.allowlist)
            .field("range_coalescing", &self.range_coalescing)
            .field("custom_ca_pems", &self.custom_ca_pems.len())
            .field("upstream_limiter", &self.upstream_limiter.is_some())
            .field("working_mem", &self.working_mem.is_some())
            .field(
                "scheme_stores",
                &self
                    .scheme_stores
                    .iter()
                    .map(|(s, _)| s.as_str())
                    .collect::<Vec<_>>(),
            )
            .field("fallback_store", &self.fallback_store.is_some())
            .finish()
    }
}

impl Clone for CogStoreBuilder {
    fn clone(&self) -> Self {
        Self {
            cache_bytes: self.cache_bytes,
            raw_cache_bytes: self.raw_cache_bytes,
            disk_cache: self.disk_cache.clone(),
            allowlist: self.allowlist.clone(),
            range_coalescing: self.range_coalescing,
            custom_ca_pems: self.custom_ca_pems.clone(),
            upstream_limiter: self.upstream_limiter.clone(),
            working_mem: self.working_mem.clone(),
            scheme_stores: self.scheme_stores.clone(),
            fallback_store: self.fallback_store.clone(),
        }
    }
}

impl Default for CogStoreBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl CogStoreBuilder {
    /// Start a new builder with default settings (256 MiB decoded cache, environment-controlled coalescing).
    pub fn new() -> Self {
        Self {
            cache_bytes: DEFAULT_BUILDER_CACHE_MB * 1024 * 1024,
            raw_cache_bytes: None,
            disk_cache: None,
            allowlist: None,
            range_coalescing: None,
            custom_ca_pems: Vec::new(),
            upstream_limiter: None,
            working_mem: None,
            scheme_stores: Vec::new(),
            fallback_store: None,
        }
    }

    /// Set the decoded block cache budget in MiB.
    pub fn cache_mb(mut self, mb: usize) -> Self {
        self.cache_bytes = mb.saturating_mul(1024 * 1024);
        self
    }

    /// Set the compressed raw-block cache budget in MiB.
    ///
    /// When omitted, defaults to half of the decoded block cache budget.
    pub fn raw_cache_mb(mut self, mb: usize) -> Self {
        self.raw_cache_bytes = Some(mb.saturating_mul(1024 * 1024));
        self
    }

    /// Attach a persistent tier-2 compressed-block disk cache for remote sources.
    pub fn disk_cache(mut self, disk_cache: Arc<DiskBlockCache>) -> Self {
        self.disk_cache = Some(disk_cache);
        self
    }

    /// Configure an explicit URL/path allowlist (also enforced on HTTP redirects).
    pub fn allowlist(mut self, allowlist: crate::allowlist::UrlAllowlist) -> Self {
        self.allowlist = Some(allowlist);
        self
    }

    /// Override the environment for cross-request remote range coalescing. `true`
    /// selects the server's adaptive 3 ms window (10 ms maximum), `false` disables it.
    /// Without an override, `COGZILLA_RANGE_COALESCE_MS` defaults to 0 ms (off).
    /// The last coalescing setter wins.
    pub fn range_coalescing(mut self, enabled: bool) -> Self {
        use crate::coalescer::{DEFAULT_SERVER_COALESCE_MAX_MS, DEFAULT_SERVER_COALESCE_MS};
        self.range_coalescing = Some(if enabled {
            (
                Duration::from_millis(DEFAULT_SERVER_COALESCE_MS),
                Duration::from_millis(DEFAULT_SERVER_COALESCE_MAX_MS),
            )
        } else {
            (Duration::ZERO, Duration::ZERO)
        });
        self
    }

    /// Override both adaptive window limits in milliseconds (capped at 60 seconds).
    /// Zero disables coalescing. Sparse or low-latency origins can still bypass the wait.
    /// Takes precedence over the environment and any earlier coalescing setter.
    pub fn range_coalescing_ms(mut self, ms: u64) -> Self {
        let window = Duration::from_millis(ms);
        self.range_coalescing = Some((window, window));
        self
    }

    /// Add one or more PEM-encoded root CA certificates to trust in addition to
    /// the compiled-in web roots and any CA bundle configured via environment
    /// variables (`SSL_CERT_FILE`, `AWS_CA_BUNDLE`, `CURL_CA_BUNDLE`, `REQUESTS_CA_BUNDLE`).
    pub fn custom_ca_pem(mut self, pem: impl Into<Vec<u8>>) -> Self {
        self.custom_ca_pems.push(pem.into());
        self
    }

    /// Override the per-origin upstream concurrency limiter pool (and its permit/fetch deadlines).
    pub fn upstream_limiter(mut self, pool: Arc<OriginLimiterPool>) -> Self {
        self.upstream_limiter = Some(pool);
        self
    }

    /// Attach a shared transient [`cogzilla_rt::WorkingMemoryBudget`] (#1746).
    pub fn working_mem(mut self, budget: Arc<cogzilla_rt::WorkingMemoryBudget>) -> Self {
        self.working_mem = Some(budget);
        self
    }

    /// Register a custom [`crate::ByteStore`] for a URI scheme (e.g. `"mem"` or `"mycorp"`).
    ///
    /// URIs matching `<scheme>://...` are routed through `store` while inheriting this
    /// `CogStore`'s allowlist, singleflight L1 decoded/raw block cache, coalescer, and disk cache.
    /// Invalid scheme names are rejected with [`IoError::InvalidUri`].
    pub fn register_scheme_store<S: crate::byte_store::ByteStore>(
        self,
        scheme: &str,
        store: S,
    ) -> Result<Self, IoError> {
        self.register_erased_scheme_store(scheme, Arc::new(store))
    }

    /// Register an already-erased [`crate::ErasedByteStore`] for a URI scheme.
    pub fn register_erased_scheme_store(
        mut self,
        scheme: &str,
        store: Arc<dyn crate::erased::ErasedByteStore>,
    ) -> Result<Self, IoError> {
        let normalized = super::registry::normalize_custom_scheme(scheme)?;
        self.scheme_stores.push((normalized, store));
        Ok(self)
    }

    /// Route all URIs not matched by a registered scheme store through `store` while still
    /// enforcing this [`CogStore`]'s [`crate::UrlAllowlist`], L1 decoded/raw block caches,
    /// coalescer, and optional disk cache.
    pub fn fallback_store<S: crate::byte_store::ByteStore>(mut self, store: S) -> Self {
        self.fallback_store = Some(Arc::new(store));
        self
    }

    /// Construct the [`CogStore`] with the configured options.
    pub fn build(self) -> CogStore {
        let mut store = if let Some(pool) = self.upstream_limiter {
            CogStore::with_limits(self.cache_bytes, DEFAULT_MAX_OPEN_URIS, pool)
        } else {
            CogStore::new(self.cache_bytes)
        };
        if let Some(raw_bytes) = self.raw_cache_bytes {
            (store.cache, store.raw_cache) =
                SingleflightBlockCache::linked_pair_with_raw(self.cache_bytes, raw_bytes);
        }
        if let Some(disk_cache) = self.disk_cache {
            store = store.with_disk_cache(disk_cache);
        }
        if let Some(allowlist) = self.allowlist {
            store = store.with_allowlist(allowlist);
        }
        if let Some(budget) = self.working_mem {
            store = store.with_working_mem(budget);
        }
        if let Some((window, max_window)) = self.range_coalescing {
            store = store.with_adaptive_range_coalescing(window, max_window);
        }
        for pem in self.custom_ca_pems {
            match store.clone().with_extra_ca_pem(&pem) {
                Ok(updated) => store = updated,
                Err(e) => {
                    eprintln!("cogzilla-io: warning: custom_ca_pem ignored: {e}");
                }
            }
        }
        if let Some(fb) = self.fallback_store
            && let Some(inner) = Arc::get_mut(&mut store.inner)
        {
            inner.fallback_store = Some((super::registry::next_scheme_mount_id(), fb));
        }
        for (scheme, scheme_store) in self.scheme_stores {
            let _ = store.register_erased_scheme_store(&scheme, scheme_store);
        }
        store
    }
}

impl CogStore {
    /// Return a [`CogStoreBuilder`] for configuring a store with named options.
    pub fn builder() -> CogStoreBuilder {
        CogStoreBuilder::new()
    }

    /// Convenience one-liner wrapping any [`crate::ByteStore`] (e.g. [`crate::MemoryByteStore`]
    /// or a `#2721` middleware stack) as this store's catch-all backend with `cache_max_bytes`
    /// of L1 decoded block cache while preserving [`crate::UrlAllowlist::from_env`].
    pub fn from_byte_store<S: crate::byte_store::ByteStore>(
        store: S,
        cache_max_bytes: usize,
    ) -> Self {
        let mut builder = CogStoreBuilder::new().fallback_store(store);
        builder.cache_bytes = cache_max_bytes;
        builder.build()
    }
}

impl CogStore {
    pub fn new(cache_max_bytes: usize) -> Self {
        let max_open_uris =
            crate::limiter::positive_env("COGZILLA_MAX_OPEN_URIS").unwrap_or(DEFAULT_MAX_OPEN_URIS);
        Self::with_limits(
            cache_max_bytes,
            max_open_uris,
            Arc::new(OriginLimiterPool::from_env()),
        )
    }

    pub(super) fn gcs_cfg_override(&self) -> Option<crate::cloud::GcsConfig> {
        #[cfg(test)]
        if let Some(cfg) = &self.gcs_cfg {
            return Some(cfg.clone());
        }
        None
    }

    fn resolve_gcs_config(&self) -> crate::cloud::GcsConfig {
        self.gcs_cfg_override()
            .unwrap_or_else(crate::cloud::GcsConfig::from_env)
    }

    /// Return the per-origin [`AimdLimiter`] for `uri`, using each backend's canonical
    /// endpoint key so open, range, full read, and list always share one limiter (#1631).
    pub fn limiter_for_uri(&self, uri: &str) -> Arc<AimdLimiter> {
        let s3_ep = self.s3_cfg.as_ref().and_then(|c| c.endpoint_url.as_deref());
        let gcs_ep = if crate::cloud::parse_gcs_uri(uri).is_some() {
            Some(self.resolve_gcs_config().endpoint)
        } else {
            None
        };
        let az_ep = if crate::cloud::parse_azure_uri(uri, None).is_some() {
            crate::cloud::AzureConfig::from_env().endpoint_override
        } else {
            None
        };
        let origin = upstream_origin_key(uri, s3_ep, gcs_ep.as_deref(), az_ep.as_deref());
        self.upstream_limiter.for_origin(&origin)
    }

    /// Process-unique monotonic identifier for this store instance (preserved across `Clone`).
    ///
    /// Downstream caches can key entries by `store_id()` so distinct `CogStore` instances
    /// never share HTTP clients, credentials, limiters, or cached private payloads.
    pub fn store_id(&self) -> u64 {
        self.inner.store_id
    }

    /// Store-scoped AWS dynamic credential cache (ECS / web identity / IMDSv2).
    pub fn dynamic_creds_cache(&self) -> &Arc<crate::s3::DynamicCredsCache> {
        &self.inner.dynamic_creds
    }

    /// Store-scoped GCS OAuth2 bearer token cache.
    pub fn gcs_token_cache(&self) -> &Arc<crate::cloud::GcsTokenCache> {
        &self.inner.gcs_token_cache
    }

    /// Store-scoped Azure Managed Identity bearer token cache.
    pub fn azure_token_cache(&self) -> &Arc<crate::cloud::AzureTokenCache> {
        &self.inner.azure_token_cache
    }

    /// Configured maximum number of cached open URIs (default 4096).
    pub fn max_open_uris(&self) -> usize {
        self.inner.uri_budget.limit() as usize
    }

    /// Configured remote cache revalidation TTL (default 5s).
    pub fn remote_cache_ttl(&self) -> Duration {
        self.remote_cache_ttl
    }

    pub fn with_limits(
        cache_max_bytes: usize,
        max_open_uris: usize,
        upstream_limiter: Arc<OriginLimiterPool>,
    ) -> Self {
        // Without these a stalled S3 response would hang the tile request forever. The read timeout
        // is per read, not per response, so large range bodies are fine as long as bytes keep flowing.
        let env_secs =
            |key: &str, default: u64| crate::limiter::positive_env(key).unwrap_or(default);
        let connect_timeout = Duration::from_secs(env_secs("GDAL_HTTP_CONNECTTIMEOUT", 10));
        let read_timeout = Duration::from_secs(env_secs("GDAL_HTTP_TIMEOUT", 30));
        let allowlist = Arc::new(crate::allowlist::UrlAllowlist::from_env());
        let custom_ca_certs = load_custom_ca_certs_from_env();
        let client =
            Self::build_http_client(&allowlist, connect_timeout, read_timeout, &custom_ca_certs);
        let cloud_client =
            Self::build_cloud_http_client(connect_timeout, read_timeout, &custom_ca_certs);
        // Cap heavy background CPU work (large block decodes, full-dataset statistics, bbox
        // crops, pgSTAC warps) at 75% of available cores (keeping 2 permits on 2-core hosts so
        // an interactive decode isn't serialized behind a single stats/bbox job) (#1625).
        let cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let heavy_permits = heavy_lane_permits(cores);
        let remote_cache_ttl = match std::env::var("COGZILLA_CACHE_TTL_SECS") {
            Ok(raw) if !raw.trim().is_empty() => match raw.trim().parse::<u64>() {
                Ok(secs) => Duration::from_secs(secs),
                Err(_) => {
                    eprintln!(
                        "cogzilla-io: warning: COGZILLA_CACHE_TTL_SECS={raw:?} ignored (expected non-negative integer; using default {DEFAULT_REMOTE_CACHE_TTL_SECS})"
                    );
                    Duration::from_secs(DEFAULT_REMOTE_CACHE_TTL_SECS)
                }
            },
            _ => Duration::from_secs(DEFAULT_REMOTE_CACHE_TTL_SECS),
        };
        let (cache, raw_cache) = SingleflightBlockCache::linked_pair(cache_max_bytes);
        let invalidation_epoch = Arc::new(AtomicU64::new(0));
        Self {
            inner: Arc::new(CogStoreInner {
                store_id: NEXT_STORE_ID.fetch_add(1, Ordering::Relaxed),
                datasets_by_name: DashMap::with_hasher(ahash::RandomState::new()),
                datasets_by_uri: crate::sync_map::SyncMap::new(),
                uri_flights: Arc::new(crate::cache::BroadcastFlight::new()),
                nodata_views: BoundedViewCache::new(MAX_NODATA_VIEWS),
                rpc_views: BoundedViewCache::new(MAX_RPC_VIEWS),
                uri_budget: crate::budget::EntryBudget::new(max_open_uris.max(1) as u64),
                dynamic_creds: Arc::new(crate::s3::DynamicCredsCache::default()),
                gcs_token_cache: Arc::new(crate::cloud::GcsTokenCache::default()),
                azure_token_cache: Arc::new(crate::cloud::AzureTokenCache::default()),
                scheme_stores: DashMap::with_hasher(ahash::RandomState::new()),
                fallback_store: None,
            }),
            cache,
            raw_cache,
            disk_cache: None,
            range_coalescer: Arc::new(
                crate::coalescer::RemoteRangeCoalescer::from_env(
                    range_gap_threshold_bytes(),
                    MAX_COALESCED_SPAN,
                )
                .with_invalidation_epoch(invalidation_epoch.clone()),
            ),
            upstream_limiter,
            heavy_cpu_sem: Arc::new(tokio::sync::Semaphore::new(heavy_permits)),
            working_mem: Arc::new(cogzilla_rt::WorkingMemoryBudget::unlimited()),
            working_mem_configured: false,
            client,
            cloud_client,
            allowlist,
            custom_ca_certs,
            http_connect_timeout: connect_timeout,
            http_read_timeout: read_timeout,
            s3_cfg: Some(S3Config::from_env_full()),
            #[cfg(test)]
            gcs_cfg: None,
            metrics: Arc::new(IoMetrics::default()),
            remote_cache_ttl,
            invalidation_epoch,
            invalidation_log: Arc::new(std::sync::Mutex::new(std::collections::VecDeque::new())),
        }
    }

    fn build_http_client(
        allowlist: &Arc<crate::allowlist::UrlAllowlist>,
        connect_timeout: Duration,
        read_timeout: Duration,
        custom_ca_certs: &[reqwest::Certificate],
    ) -> reqwest::Client {
        let gdal_headers = build_gdal_http_headers(allowlist);
        let redirect_allowlist = Arc::clone(allowlist);
        let mut client_builder = apply_custom_ca_certs(
            reqwest::Client::builder()
                .pool_max_idle_per_host(64)
                .tcp_nodelay(true)
                .connect_timeout(connect_timeout)
                .read_timeout(read_timeout)
                .redirect(reqwest::redirect::Policy::custom(move |attempt| {
                    if attempt.previous().len() >= 10 {
                        return attempt.error("too many HTTP redirects");
                    }
                    if let Err(e) = redirect_allowlist.check_url(attempt.url().as_str()) {
                        return attempt.error(e);
                    }
                    attempt.follow()
                })),
            custom_ca_certs,
        );
        if !gdal_headers.is_empty() {
            client_builder = client_builder.default_headers(gdal_headers);
        }
        #[allow(clippy::expect_used)]
        client_builder
            .build()
            .expect("invariant: reqwest HTTP client builder with static TLS config")
    }

    fn build_cloud_http_client(
        connect_timeout: Duration,
        read_timeout: Duration,
        custom_ca_certs: &[reqwest::Certificate],
    ) -> reqwest::Client {
        let client_builder = apply_custom_ca_certs(
            reqwest::Client::builder()
                .pool_max_idle_per_host(64)
                .tcp_nodelay(true)
                .connect_timeout(connect_timeout)
                .read_timeout(read_timeout)
                .redirect(reqwest::redirect::Policy::none()),
            custom_ca_certs,
        );
        #[allow(clippy::expect_used)]
        client_builder
            .build()
            .expect("invariant: reqwest cloud HTTP client builder with static TLS config")
    }

    /// Add one or more PEM-encoded root CA certificates to both the public HTTP
    /// client and the S3/cloud HTTP client, rebuilding both clients so outbound
    /// HTTPS requests trust the supplied CA(s) alongside the compiled-in web roots.
    pub fn with_extra_ca_pem(mut self, pem: &[u8]) -> Result<Self, IoError> {
        let parsed = parse_pem_ca_certs(pem)
            .map_err(|e| IoError::Transport(format!("failed to parse PEM CA certificates: {e}")))?;
        self.custom_ca_certs.extend(parsed);
        self.client = Self::build_http_client(
            &self.allowlist,
            self.http_connect_timeout,
            self.http_read_timeout,
            &self.custom_ca_certs,
        );
        self.cloud_client = Self::build_cloud_http_client(
            self.http_connect_timeout,
            self.http_read_timeout,
            &self.custom_ca_certs,
        );
        Ok(self)
    }

    /// Replace this store's URL/path allowlist and rebuild the outbound HTTP client's
    /// redirect-policy hook so redirects enforce the new policy as well.
    pub fn with_allowlist(mut self, allowlist: crate::allowlist::UrlAllowlist) -> Self {
        let allowlist = Arc::new(allowlist);
        self.client = Self::build_http_client(
            &allowlist,
            self.http_connect_timeout,
            self.http_read_timeout,
            &self.custom_ca_certs,
        );
        self.allowlist = allowlist;
        self
    }

    /// This store's configured URL/path allowlist.
    pub fn allowlist(&self) -> &crate::allowlist::UrlAllowlist {
        &self.allowlist
    }

    /// Disable cross-request remote range coalescing (useful in tests that assert exact per-block
    /// upstream request counts against `AimdLimiter`).
    pub fn without_range_coalescing(self) -> Self {
        self.with_adaptive_range_coalescing(Duration::ZERO, Duration::ZERO)
    }

    /// Configure adaptive cross-request remote range coalescing (`Duration::ZERO` disables cleanly).
    pub fn with_adaptive_range_coalescing(
        mut self,
        window: Duration,
        max_window: Duration,
    ) -> Self {
        self.range_coalescer = Arc::new(
            crate::coalescer::RemoteRangeCoalescer::new_adaptive(
                window,
                max_window,
                range_gap_threshold_bytes(),
                MAX_COALESCED_SPAN,
            )
            .with_invalidation_epoch(self.invalidation_epoch.clone()),
        );
        self
    }

    #[cfg(test)]
    pub(crate) fn with_range_coalesce_window(mut self, window: Duration) -> Self {
        self.range_coalescer = Arc::new(
            crate::coalescer::RemoteRangeCoalescer::new(
                window,
                range_gap_threshold_bytes(),
                MAX_COALESCED_SPAN,
            )
            .with_invalidation_epoch(self.invalidation_epoch.clone()),
        );
        self
    }

    /// Attach a shared transient [`cogzilla_rt::WorkingMemoryBudget`] to this store (#1746).
    pub fn with_working_mem(mut self, budget: Arc<cogzilla_rt::WorkingMemoryBudget>) -> Self {
        self.working_mem_configured = true;
        self.working_mem = budget;
        self
    }

    /// Run a heavy synchronous CPU closure on Tokio's blocking pool gated by `heavy_cpu_sem`
    /// (`num_cpus` permits) so large blocks, full-dataset statistics, and large bbox crops never stall
    /// Tokio's async I/O reactor threads or oversubscribe the blocking pool.
    pub async fn run_heavy_cpu<F, R>(&self, f: F) -> Result<R, IoError>
    where
        F: FnOnce() -> R + Send + 'static,
        R: Send + 'static,
    {
        run_heavy_cpu_with_sem(self.heavy_cpu_sem.clone(), "heavy CPU task failed", f).await
    }

    /// Attach a persistent tier-2 compressed-block disk cache for remote S3/HTTP sources.
    pub fn with_disk_cache(mut self, disk_cache: Arc<DiskBlockCache>) -> Self {
        self.disk_cache = Some(disk_cache);
        self
    }
}

pub(super) async fn run_heavy_cpu_with_sem<F, R>(
    sem: Arc<tokio::sync::Semaphore>,
    task_name: &'static str,
    f: F,
) -> Result<R, IoError>
where
    F: FnOnce() -> R + Send + 'static,
    R: Send + 'static,
{
    let permit = sem.acquire_owned().await.map_err(|e| {
        IoError::Fs(std::io::Error::other(format!(
            "heavy CPU semaphore closed: {e}"
        )))
    })?;
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        f()
    })
    .await
    .map_err(|e| IoError::Fs(std::io::Error::other(format!("{task_name}: {e}"))))
}
