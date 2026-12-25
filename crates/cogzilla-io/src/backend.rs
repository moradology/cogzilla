#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use std::fs::File;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use std::path::Path;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use std::sync::Arc;

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use bytes::Bytes;

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use crate::cloud::{
    AzureConfig, AzureTarget, AzureTokenCache, GcsConfig, GcsTokenCache, parse_azure_uri,
    parse_gcs_uri,
};
pub use crate::error::{
    ErrorKind, IoError, IoMetrics, RangeResponse, RemoteValidator, redact_http_url,
    validate_content_range_headers,
};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use crate::limiter::AimdLimiter;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use crate::s3::{DynamicCredsCache, S3Config, parse_s3_uri};

/// Shared credential and OAuth token caches for S3, GCS, and Azure backends.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[derive(Debug, Clone, Default)]
pub struct CloudAuthCaches {
    /// Cached AWS STS / IMDS / SSO credentials.
    pub dynamic_creds: Arc<DynamicCredsCache>,
    /// Cached GCS OAuth2 access tokens.
    pub gcs_token_cache: Arc<GcsTokenCache>,
    /// Cached Azure OAuth2 access tokens.
    pub azure_token_cache: Arc<AzureTokenCache>,
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[derive(Clone)]
pub enum CogSource {
    LocalFile {
        file: Arc<File>,
        initial_len: u64,
    },
    RemoteS3 {
        bucket: String,
        key: String,
        client: reqwest::Client,
        s3_cfg: S3Config,
        dynamic_creds: Arc<DynamicCredsCache>,
        metrics: Arc<IoMetrics>,
        limiter: Arc<AimdLimiter>,
    },
    RemoteHttp {
        url: String,
        client: reqwest::Client,
        max_retries: u32,
        metrics: Arc<IoMetrics>,
        limiter: Arc<AimdLimiter>,
    },
    RemoteGcs {
        bucket: String,
        key: String,
        client: reqwest::Client,
        cfg: GcsConfig,
        token_cache: Arc<GcsTokenCache>,
        metrics: Arc<IoMetrics>,
        limiter: Arc<AimdLimiter>,
    },
    RemoteAzure {
        target: AzureTarget,
        client: reqwest::Client,
        cfg: AzureConfig,
        token_cache: Arc<AzureTokenCache>,
        metrics: Arc<IoMetrics>,
        limiter: Arc<AimdLimiter>,
    },
    /// User-registered custom [`crate::ByteStore`] backend bound to a URI scheme
    /// (via `CogStoreBuilder::register_scheme_store` or `CogStore::register_scheme_store`).
    Custom {
        uri: String,
        store: Arc<dyn crate::erased::ErasedByteStore>,
    },
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl std::fmt::Debug for CogSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::LocalFile { file, .. } => f
                .debug_struct("CogSource::LocalFile")
                .field("len", &file.metadata().ok().map(|m| m.len()))
                .finish_non_exhaustive(),
            Self::RemoteS3 { bucket, key, .. } => f
                .debug_struct("CogSource::RemoteS3")
                .field("bucket", bucket)
                .field("key", key)
                .finish_non_exhaustive(),
            Self::RemoteHttp {
                url, max_retries, ..
            } => f
                .debug_struct("CogSource::RemoteHttp")
                .field("url", url)
                .field("max_retries", max_retries)
                .finish_non_exhaustive(),
            Self::RemoteGcs { bucket, key, .. } => f
                .debug_struct("CogSource::RemoteGcs")
                .field("bucket", bucket)
                .field("key", key)
                .finish_non_exhaustive(),
            Self::RemoteAzure { target, .. } => f
                .debug_struct("CogSource::RemoteAzure")
                .field("target", target)
                .finish_non_exhaustive(),
            Self::Custom { uri, store } => f
                .debug_struct("CogSource::Custom")
                .field("uri", &redact_http_url(uri))
                .field("store_id", &store.store_id())
                .finish(),
        }
    }
}

/// Strip `file://` / `file://localhost` for local paths, or reject any unrecognized `<scheme>://`
/// URI with [`IoError::InvalidUri`] naming the unsupported scheme and the supported ones.
#[doc(hidden)]
pub fn resolve_local_or_reject_scheme(uri: &str) -> Result<&str, IoError> {
    match crate::allowlist::strip_file_uri_prefix(uri) {
        Ok(Some(local)) => return Ok(local),
        Ok(None) => {}
        Err(_) => {
            return Err(IoError::InvalidUri(format!(
                "non-local host in file:// URI '{uri}' (expected file:///path or file://localhost/path)"
            )));
        }
    }
    if let Some(idx) = uri.find("://") {
        let scheme = &uri[..idx];
        let is_valid_scheme = !scheme.is_empty()
            && scheme.as_bytes()[0].is_ascii_alphabetic()
            && scheme
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'));
        if is_valid_scheme {
            return Err(IoError::InvalidUri(format!(
                "unsupported URI scheme '{scheme}://' (supported: http, https, s3, gs, az, abfs, abfss, file, or local path)"
            )));
        }
    }
    Ok(uri)
}

/// A requested tile byte range `(slot_idx, file_offset, byte_len)` using `(offset, len)`
/// semantics.
///
/// `len` is `u32` because this struct is designed for TIFF tile/strip byte counts (`<= 4 GiB`).
/// Generic callers with `u64` lengths must validate `u32::try_from(len)` (returning an error or
/// issuing a direct `u64` range fetch) rather than clamping to `u32::MAX`.
#[derive(Debug, Clone, Copy)]
pub struct TileByteReq {
    pub slot: usize,
    pub offset: u64,
    pub len: u32,
}

/// A coalesced contiguous HTTP byte range `[start, end)` covering one or more `TileByteReq`s.
#[derive(Debug, Clone)]
pub struct CoalescedSpan {
    pub start: u64,
    pub end: u64,
    pub items: Vec<TileByteReq>,
}

/// Coalesce nearby byte ranges separated by `<= gap_threshold` bytes (up to `max_span_bytes`)
/// to minimize HTTP/S3 round trips.
#[doc(hidden)]
pub fn coalesce_ranges(
    mut reqs: Vec<TileByteReq>,
    gap_threshold: u64,
    max_span_bytes: u64,
) -> Vec<CoalescedSpan> {
    if reqs.is_empty() {
        return Vec::new();
    }
    reqs.sort_unstable_by_key(|r| r.offset);

    let mut spans: Vec<CoalescedSpan> = Vec::with_capacity(reqs.len());
    for r in reqs {
        let r_end = r.offset.saturating_add(r.len as u64);
        if let Some(last) = spans.last_mut() {
            let new_end = last.end.max(r_end);
            let contained = r.offset >= last.start && r_end <= last.end;
            if contained
                || (r.offset <= last.end.saturating_add(gap_threshold)
                    && new_end.saturating_sub(last.start) <= max_span_bytes)
            {
                last.end = new_end;
                last.items.push(r);
                continue;
            }
        }
        spans.push(CoalescedSpan {
            start: r.offset,
            end: r_end,
            items: vec![r],
        });
    }
    spans
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32"), unix))]
fn read_file_at(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<usize> {
    use std::os::unix::fs::FileExt;
    file.read_at(buf, offset)
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32"), windows))]
fn read_file_at(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<usize> {
    use std::os::windows::fs::FileExt;
    file.seek_read(buf, offset)
}

/// Positioned read (`pread` on Unix, `seek_read` on Windows) of up to `buf.len()` bytes starting
/// at `offset`. Stops cleanly at EOF without risking `SIGBUS` if the file is truncated in place.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
fn pread_up_to(file: &File, mut buf: &mut [u8], mut offset: u64) -> std::io::Result<usize> {
    let mut total = 0usize;
    while !buf.is_empty() {
        match read_file_at(file, buf, offset) {
            Ok(0) => break,
            Ok(n) => {
                total += n;
                offset = offset.saturating_add(n as u64);
                buf = &mut buf[n..];
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(total)
}

/// Maximum byte capacity retained per thread by [`CogSource::with_local_exact`].
///
/// Blocks up to this size reuse the thread's scratch buffer with zero heap allocations and zero
/// redundant zero-fills once warmed to the high-water mark. Larger blocks use a transient buffer
/// that is dropped immediately after the callback returns so a single huge strip/tile cannot pin
/// megabytes per worker thread indefinitely.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub(crate) const LOCAL_SCRATCH_MAX_RETAINED_BYTES: usize = 2 * 1024 * 1024;

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
thread_local! {
    static LOCAL_READ_SCRATCH: std::cell::Cell<Vec<u8>> = const { std::cell::Cell::new(Vec::new()) };
}

/// RAII guard borrowing the thread-local local-read scratch buffer (or a transient buffer when
/// `len > max_retained`).
///
/// Uses `Cell::take` / `Cell::set` so there is no `RefCell` borrow flag, no closure duplication,
/// and nested/re-entrant calls automatically get a fresh transient buffer without panicking.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
struct LocalScratch {
    buf: Vec<u8>,
    len: usize,
    retain: bool,
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl LocalScratch {
    #[inline]
    fn acquire(len: usize, max_retained: usize) -> Self {
        if len == 0 {
            return Self {
                buf: Vec::new(),
                len: 0,
                retain: false,
            };
        }
        if len > max_retained {
            return Self {
                buf: vec![0u8; len],
                len,
                retain: false,
            };
        }
        let mut buf = LOCAL_READ_SCRATCH
            .try_with(std::cell::Cell::take)
            .unwrap_or_default();
        let cur_len = buf.len();
        if cur_len < len {
            if buf.capacity() < len {
                let target_cap = len
                    .checked_next_power_of_two()
                    .unwrap_or(max_retained)
                    .min(max_retained);
                buf.reserve_exact(target_cap.saturating_sub(cur_len));
            }
            buf.resize(len, 0);
        }
        Self {
            buf,
            len,
            retain: true,
        }
    }

    #[inline(always)]
    fn as_slice(&self) -> &[u8] {
        &self.buf[..self.len]
    }

    #[inline(always)]
    fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.buf[..self.len]
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl Drop for LocalScratch {
    #[inline]
    fn drop(&mut self) {
        if self.retain {
            let buf = std::mem::take(&mut self.buf);
            let _ = LOCAL_READ_SCRATCH.try_with(|cell| {
                let existing = cell.take();
                if existing.capacity() > buf.capacity() {
                    cell.set(existing);
                } else {
                    cell.set(buf);
                }
            });
        }
    }
}

#[cfg(all(test, feature = "native-io", not(target_arch = "wasm32")))]
pub(crate) fn local_scratch_snapshot() -> (usize, usize, usize) {
    LOCAL_READ_SCRATCH.with(|cell| {
        let buf = cell.take();
        let snap = (buf.len(), buf.capacity(), buf.as_ptr() as usize);
        cell.set(buf);
        snap
    })
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use cogzilla_rt::LocalFileIdentity;

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
enum CloudTarget<'a> {
    S3 {
        ctx: crate::s3::S3RequestContext<'a>,
        bucket: &'a str,
        key: &'a str,
    },
    Gcs {
        ctx: crate::cloud::GcsRequestContext<'a>,
        bucket: &'a str,
        key: &'a str,
    },
    Azure {
        ctx: crate::cloud::AzureRequestContext<'a>,
        target: &'a AzureTarget,
    },
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
fn local_read_len(n: u64, what: &str) -> Result<usize, IoError> {
    usize::try_from(n).map_err(|_| {
        IoError::Fs(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("{what} exceeds addressable memory"),
        ))
    })
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
fn normalize_suffix_response(
    res: Result<RangeResponse, IoError>,
    suffix_bytes: u64,
) -> Result<Option<RangeResponse>, IoError> {
    match res {
        Ok(mut rr) => {
            if rr.total_size.is_none() {
                return Ok(None);
            }
            if rr.bytes.len() as u64 > suffix_bytes {
                rr.bytes = rr.bytes.slice((rr.bytes.len() - suffix_bytes as usize)..);
            }
            Ok(Some(rr))
        }
        Err(IoError::HttpStatus { status: 416, .. })
        | Err(IoError::RangeNotSupported { .. })
        | Err(IoError::ResponseTooLarge { .. }) => Ok(None),
        Err(e) => Err(e),
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
fn map_size_status(res: Result<Option<u64>, IoError>) -> Result<Option<u64>, IoError> {
    match res {
        Ok(tot) => Ok(tot),
        Err(IoError::HttpStatus { status: 404, .. }) => Ok(None),
        Err(IoError::HttpStatus { status: 416, .. }) => Ok(Some(0)),
        Err(e) => Err(e),
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
fn fetch_local_range(
    file: &File,
    initial_len: u64,
    start: u64,
    end: u64,
    validator: Option<&RemoteValidator>,
    want_etag: bool,
) -> Result<RangeResponse, IoError> {
    let meta_before = file.metadata()?;
    let id_before = LocalFileIdentity::from_metadata(&meta_before);
    let total_size = id_before.len();
    let mut formatted_etag: Option<String> = None;
    if let Some(v) = validator {
        let etag = id_before.to_etag();
        v.check_headers("local-file", Some(etag.as_str()), None, false)?;
        formatted_etag = Some(etag);
    }
    if total_size < initial_len && end > total_size {
        return Err(IoError::Fs(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            format!(
                "local file truncated from {initial_len} to {total_size} bytes while reading [{start}, {end})"
            ),
        )));
    }
    let resolve_etag = || want_etag.then(|| formatted_etag.unwrap_or_else(|| id_before.to_etag()));
    if start >= total_size {
        return Ok(RangeResponse {
            bytes: Bytes::new(),
            etag: resolve_etag(),
            last_modified: None,
            total_size: Some(total_size),
        });
    }
    let clamped_end = end.min(total_size);
    let len = local_read_len(clamped_end - start, "local range length")?;
    let mut buf = vec![0u8; len];
    let got = pread_up_to(file, &mut buf, start)?;
    if got < len {
        return Err(IoError::Fs(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            format!(
                "local file truncated mid-read at offset {} while reading [{start}, {end})",
                start.saturating_add(got as u64)
            ),
        )));
    }
    if validator.is_some() {
        let meta_after = file.metadata()?;
        let id_after = LocalFileIdentity::from_metadata(&meta_after);
        if id_after != id_before {
            return Err(IoError::SourceChanged {
                url: "local-file".to_string(),
            });
        }
    }
    Ok(RangeResponse {
        bytes: Bytes::from(buf),
        etag: resolve_etag(),
        last_modified: None,
        total_size: Some(total_size),
    })
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub(crate) fn parse_http_uri(uri: &str) -> Result<Option<&str>, IoError> {
    if let Some(rest) = uri.strip_prefix("/vsicurl/") {
        if rest.starts_with("http://") || rest.starts_with("https://") {
            Ok(Some(rest))
        } else {
            Err(IoError::InvalidUri(uri.to_string()))
        }
    } else if uri.starts_with("http://") || uri.starts_with("https://") {
        Ok(Some(uri))
    } else {
        Ok(None)
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl CogSource {
    pub fn open_local(path: impl AsRef<Path>) -> Result<Self, IoError> {
        let file = File::open(path)?;
        let initial_len = file.metadata()?.len();
        Ok(Self::LocalFile {
            file: Arc::new(file),
            initial_len,
        })
    }

    /// Return `fstat` metadata from the open local file descriptor, or `Ok(None)` for remote
    /// sources. Capturing freshness metadata from the opened FD eliminates the `stat`/`open`
    /// TOCTOU window when a local file is atomically replaced via rename.
    pub fn local_metadata(&self) -> Result<Option<std::fs::Metadata>, IoError> {
        match self {
            Self::LocalFile { file, .. } => Ok(Some(file.metadata()?)),
            _ => Ok(None),
        }
    }

    pub fn open_remote(
        uri: &str,
        client: reqwest::Client,
        s3_cfg: Option<S3Config>,
        metrics: Arc<IoMetrics>,
    ) -> Result<Self, IoError> {
        Self::open_remote_with_configs(
            uri,
            client,
            s3_cfg,
            None,
            metrics,
            Arc::new(AimdLimiter::from_env()),
            CloudAuthCaches::default(),
        )
    }

    pub(crate) fn open_remote_with_configs(
        uri: &str,
        client: reqwest::Client,
        s3_cfg: Option<S3Config>,
        gcs_cfg: Option<GcsConfig>,
        metrics: Arc<IoMetrics>,
        limiter: Arc<AimdLimiter>,
        caches: CloudAuthCaches,
    ) -> Result<Self, IoError> {
        let CloudAuthCaches {
            dynamic_creds,
            gcs_token_cache,
            azure_token_cache,
        } = caches;
        if let Some((bucket, key)) = parse_s3_uri(uri) {
            let cfg = s3_cfg.unwrap_or_else(S3Config::from_env_full);
            Ok(Self::RemoteS3 {
                bucket: bucket.to_string(),
                key: key.to_string(),
                client,
                s3_cfg: cfg,
                dynamic_creds,
                metrics,
                limiter,
            })
        } else if uri.starts_with("s3://") || uri.starts_with("/vsis3/") {
            Err(IoError::InvalidUri(uri.to_string()))
        } else if let Some((bucket, key)) = parse_gcs_uri(uri) {
            Ok(Self::RemoteGcs {
                bucket: bucket.to_string(),
                key: key.to_string(),
                client,
                cfg: gcs_cfg.unwrap_or_else(GcsConfig::from_env),
                token_cache: gcs_token_cache,
                metrics,
                limiter,
            })
        } else if uri.starts_with("gs://") || uri.starts_with("/vsigs/") {
            Err(IoError::InvalidUri(uri.to_string()))
        } else if let Some(target) = parse_azure_uri(uri, None) {
            Ok(Self::RemoteAzure {
                target,
                client,
                cfg: AzureConfig::from_env(),
                token_cache: azure_token_cache,
                metrics,
                limiter,
            })
        } else if uri.starts_with("az://")
            || uri.starts_with("abfs://")
            || uri.starts_with("abfss://")
            || uri.starts_with("/vsiaz/")
        {
            Err(IoError::InvalidUri(uri.to_string()))
        } else if let Some(http_url) = parse_http_uri(uri)? {
            let max_retries = crate::retry::RetryPolicy::from_env().max_retries;
            Ok(Self::RemoteHttp {
                url: http_url.to_string(),
                client,
                max_retries,
                metrics,
                limiter,
            })
        } else {
            let local_path = resolve_local_or_reject_scheme(uri)?;
            Self::open_local(local_path)
        }
    }

    /// Fetch a byte range `[start, end)` (exclusive end) from a remote source.
    pub async fn fetch_range(&self, start: u64, end: u64) -> Result<Bytes, IoError> {
        if start >= end {
            return Ok(Bytes::new());
        }
        if let Self::LocalFile { file, initial_len } = self {
            return Ok(fetch_local_range(file, *initial_len, start, end, None, false)?.bytes);
        }
        Ok(self.fetch_range_with_meta(start, end, None).await?.bytes)
    }

    fn cloud_target(&self) -> Option<CloudTarget<'_>> {
        match self {
            Self::RemoteS3 {
                bucket,
                key,
                client,
                s3_cfg,
                dynamic_creds,
                metrics,
                limiter,
            } => Some(CloudTarget::S3 {
                ctx: crate::s3::S3RequestContext {
                    client,
                    cfg: s3_cfg,
                    dynamic_creds: Some(dynamic_creds),
                    limiter: Some(limiter),
                    metrics: Some(metrics),
                },
                bucket,
                key,
            }),
            Self::RemoteGcs {
                bucket,
                key,
                client,
                cfg,
                token_cache,
                metrics,
                limiter,
            } => Some(CloudTarget::Gcs {
                ctx: crate::cloud::GcsRequestContext {
                    client,
                    cfg,
                    token_cache,
                    metrics,
                    limiter,
                },
                bucket,
                key,
            }),
            Self::RemoteAzure {
                target,
                client,
                cfg,
                token_cache,
                metrics,
                limiter,
            } => Some(CloudTarget::Azure {
                ctx: crate::cloud::AzureRequestContext {
                    client,
                    cfg,
                    token_cache,
                    metrics,
                    limiter,
                },
                target,
            }),
            Self::LocalFile { .. } | Self::RemoteHttp { .. } | Self::Custom { .. } => None,
        }
    }

    /// Fetch a byte range `[start, end)` (exclusive end), optionally sending `If-Match` and
    /// verifying that the response's `ETag` / `Last-Modified` match `validator` so a single read
    /// can never mix bytes from two versions of a replaced remote file.
    pub async fn fetch_range_with_meta(
        &self,
        start: u64,
        end: u64,
        validator: Option<&RemoteValidator>,
    ) -> Result<RangeResponse, IoError> {
        self.fetch_range_observed(start, end, validator, None).await
    }

    pub(crate) async fn fetch_range_observed(
        &self,
        start: u64,
        end: u64,
        validator: Option<&RemoteValidator>,
        flight: Option<&dyn crate::retry::PartialBody>,
    ) -> Result<RangeResponse, IoError> {
        if start >= end {
            return Ok(RangeResponse {
                bytes: Bytes::new(),
                etag: None,
                last_modified: None,
                total_size: None,
            });
        }
        if let Some(cloud) = self.cloud_target() {
            // These backends buffer the body; a flight still slices and checks it per waiter.
            let coverage = if flight.is_some() {
                crate::retry::RangeCoverage::PerWaiter
            } else {
                crate::retry::RangeCoverage::Complete
            };
            return match cloud {
                CloudTarget::S3 { ctx, bucket, key } => {
                    let range_hdr = format!("bytes={start}-{}", end.saturating_sub(1));
                    let expected_len = end.saturating_sub(start).min(64 * 1024 * 1024) as usize;
                    crate::s3::fetch_s3(
                        &ctx,
                        bucket,
                        key,
                        Some(&range_hdr),
                        expected_len,
                        validator,
                        coverage,
                    )
                    .await
                }
                CloudTarget::Gcs { ctx, bucket, key } => {
                    let range = Some((start, end));
                    crate::cloud::fetch_gcs(
                        &ctx, bucket, key, range, None, None, validator, coverage,
                    )
                    .await
                }
                CloudTarget::Azure { ctx, target } => {
                    let range = Some((start, end));
                    crate::cloud::fetch_azure(&ctx, target, range, None, None, validator, coverage)
                        .await
                }
            };
        }
        match self {
            Self::LocalFile { file, initial_len } => {
                fetch_local_range(file, *initial_len, start, end, validator, true)
            }
            Self::RemoteHttp {
                url,
                client,
                max_retries,
                metrics,
                limiter,
            } => {
                let range_hdr = format!("bytes={start}-{}", end.saturating_sub(1));
                let strong_etag = validator.and_then(RemoteValidator::strong_etag);
                let redacted = redact_http_url(url);
                crate::retry::execute_get_with_shape_and_retry(
                    || {
                        let mut req = client
                            .get(url)
                            .header("Range", &range_hdr)
                            .header("Accept-Encoding", "identity");
                        if let Some(etag) = strong_etag {
                            req = req.header("If-Match", etag);
                        }
                        Ok((req, redacted.clone()))
                    },
                    crate::retry::FetchSpec {
                        range: Some((start, end)),
                        max_bytes: None,
                        validator,
                        max_retries: *max_retries,
                    },
                    None,
                    flight,
                    limiter,
                    metrics,
                )
                .await
            }
            Self::Custom { uri, store } => {
                let len = end.saturating_sub(start);
                store.get_range_validated(uri, start, len, validator).await
            }
            _ => unreachable!("cloud variants handled above"),
        }
    }

    /// Fetch up to the last `suffix_bytes` of this source in a single round-trip and return
    /// a [`RangeResponse`] (preserving `etag`, `last_modified`, and `total_size`) when the
    /// backend supports suffix ranges and returns the total object size.
    pub async fn fetch_suffix_with_meta(
        &self,
        suffix_bytes: u64,
    ) -> Result<Option<RangeResponse>, IoError> {
        if suffix_bytes == 0 || suffix_bytes > 64 * 1024 * 1024 {
            return Ok(None);
        }
        if let Some(cloud) = self.cloud_target() {
            let range_hdr = format!("bytes=-{suffix_bytes}");
            let (hdr, cap) = (Some(range_hdr.as_str()), suffix_bytes as usize);
            let res = match cloud {
                CloudTarget::S3 { ctx, bucket, key } => {
                    crate::s3::fetch_s3(
                        &ctx,
                        bucket,
                        key,
                        hdr,
                        cap,
                        None,
                        crate::retry::RangeCoverage::Complete,
                    )
                    .await
                }
                CloudTarget::Gcs { ctx, bucket, key } => {
                    crate::cloud::fetch_gcs(
                        &ctx,
                        bucket,
                        key,
                        None,
                        hdr,
                        Some(cap),
                        None,
                        crate::retry::RangeCoverage::Complete,
                    )
                    .await
                }
                CloudTarget::Azure { ctx, target } => {
                    crate::cloud::fetch_azure(
                        &ctx,
                        target,
                        None,
                        hdr,
                        Some(cap),
                        None,
                        crate::retry::RangeCoverage::Complete,
                    )
                    .await
                }
            };
            return normalize_suffix_response(res, suffix_bytes);
        }
        match self {
            Self::LocalFile { file, .. } => {
                let meta_before = file.metadata()?;
                let id_before = LocalFileIdentity::from_metadata(&meta_before);
                let total = id_before.len();
                let n = suffix_bytes.min(total);
                let start = total - n;
                let len = local_read_len(n, "suffix length")?;
                let mut buf = vec![0u8; len];
                let got = pread_up_to(file, &mut buf, start)?;
                buf.truncate(got);
                let meta_after = file.metadata()?;
                let id_after = LocalFileIdentity::from_metadata(&meta_after);
                if id_after != id_before {
                    return Err(IoError::SourceChanged {
                        url: "local-file".to_string(),
                    });
                }
                Ok(Some(RangeResponse {
                    bytes: Bytes::from(buf),
                    etag: Some(id_after.to_etag()),
                    last_modified: None,
                    total_size: Some(total),
                }))
            }
            Self::RemoteHttp {
                url,
                client,
                max_retries,
                metrics,
                limiter,
            } => {
                let range_hdr = format!("bytes=-{suffix_bytes}");
                let redacted = redact_http_url(url);
                let res = crate::retry::execute_get_with_shape_and_retry(
                    || {
                        Ok((
                            client
                                .get(url)
                                .header("Range", &range_hdr)
                                .header("Accept-Encoding", "identity"),
                            redacted.clone(),
                        ))
                    },
                    crate::retry::FetchSpec {
                        range: None,
                        max_bytes: Some(suffix_bytes as usize),
                        validator: None,
                        max_retries: *max_retries,
                    },
                    Some(crate::range_classify::ReadShape::Suffix),
                    None,
                    limiter,
                    metrics,
                )
                .await;
                normalize_suffix_response(res, suffix_bytes)
            }
            Self::Custom { uri, store } => store.get_suffix(uri, suffix_bytes).await,
            _ => unreachable!("cloud variants handled above"),
        }
    }

    /// Return the total byte length of this source (`Ok(None)` on `404`), using a 1-byte
    /// `Range: bytes=0-0` GET on S3/GCS/Azure/HTTP when total size is needed.
    pub async fn fetch_size(&self) -> Result<Option<u64>, IoError> {
        if let Some(cloud) = self.cloud_target() {
            let res = match cloud {
                CloudTarget::S3 { ctx, bucket, key } => {
                    crate::s3::fetch_s3(
                        &ctx,
                        bucket,
                        key,
                        Some("bytes=0-0"),
                        1,
                        None,
                        crate::retry::RangeCoverage::Complete,
                    )
                    .await
                }
                CloudTarget::Gcs { ctx, bucket, key } => {
                    let range = Some((0, 1));
                    crate::cloud::fetch_gcs(
                        &ctx,
                        bucket,
                        key,
                        range,
                        None,
                        Some(1),
                        None,
                        crate::retry::RangeCoverage::Complete,
                    )
                    .await
                }
                CloudTarget::Azure { ctx, target } => {
                    let range = Some((0, 1));
                    crate::cloud::fetch_azure(
                        &ctx,
                        target,
                        range,
                        None,
                        Some(1),
                        None,
                        crate::retry::RangeCoverage::Complete,
                    )
                    .await
                }
            };
            return map_size_status(res.map(|rr| rr.total_size));
        }
        match self {
            Self::LocalFile { file, .. } => Ok(Some(file.metadata()?.len())),
            Self::RemoteHttp { .. } => map_size_status(
                self.fetch_range_with_meta(0, 1, None)
                    .await
                    .map(|rr| rr.total_size),
            ),
            Self::Custom { uri, store } => store.get_size(uri).await,
            _ => unreachable!("cloud variants handled above"),
        }
    }

    /// Confirm byte identity with a conditional one-byte GET. Weak tags and
    /// Last-Modified alone cannot establish that cached offsets are still valid.
    pub async fn revalidate_remote(&self, validator: &RemoteValidator) -> Result<bool, IoError> {
        let Some(etag) = validator.strong_etag() else {
            return Ok(false);
        };
        if let Some(cloud) = self.cloud_target() {
            return match cloud {
                CloudTarget::S3 { ctx, bucket, key } => {
                    crate::s3::revalidate_s3_object(&ctx, bucket, key, validator).await
                }
                CloudTarget::Gcs { ctx, bucket, key } => {
                    crate::cloud::revalidate_gcs_object(&ctx, bucket, key, validator).await
                }
                CloudTarget::Azure { ctx, target } => {
                    crate::cloud::revalidate_azure_object(&ctx, target, validator).await
                }
            };
        }
        match self {
            Self::LocalFile { .. } => Ok(false),
            Self::RemoteHttp {
                url,
                client,
                metrics,
                limiter,
                max_retries,
            } => {
                let redacted = redact_http_url(url);
                crate::retry::execute_revalidate_with_retry(
                    || {
                        let req = client
                            .get(url)
                            .header("Range", "bytes=0-0")
                            .header("Accept-Encoding", "identity")
                            .header("If-None-Match", etag);
                        Ok((req, redacted.clone()))
                    },
                    validator,
                    *max_retries,
                    limiter,
                    metrics,
                )
                .await
            }
            Self::Custom { uri, store } => store.is_unchanged(uri, validator).await,
            _ => unreachable!("cloud variants handled above"),
        }
    }

    /// Fetch a whole object (cloud, HTTP(S), or local file) up to `max_bytes`.
    pub(crate) async fn fetch_object_capped(&self, max_bytes: usize) -> Result<Bytes, IoError> {
        if self.cloud_target().is_some() {
            return Ok(self.fetch_object_capped_with_meta(max_bytes).await?.bytes);
        }
        match self {
            Self::RemoteHttp {
                url,
                client,
                max_retries,
                metrics,
                limiter,
            } => {
                let redacted = redact_http_url(url);
                crate::retry::execute_get_bytes_with_retry(
                    || Ok((client.get(url), redacted.clone())),
                    crate::retry::FetchSpec {
                        range: None,
                        max_bytes: Some(max_bytes),
                        validator: None,
                        max_retries: *max_retries,
                    },
                    limiter,
                    metrics,
                )
                .await
            }
            Self::LocalFile { file, .. } => {
                let meta = file.metadata()?;
                if !meta.is_file() {
                    return Err(IoError::Fs(std::io::Error::other(
                        "local path is not a regular file",
                    )));
                }
                if meta.len() > max_bytes as u64 {
                    return Err(IoError::ResponseTooLarge {
                        limit: max_bytes,
                        actual: Some(meta.len()),
                    });
                }
                let len = (meta.len() as usize).min(max_bytes);
                let mut buf = vec![0u8; len];
                let got = pread_up_to(file, &mut buf, 0)?;
                buf.truncate(got);
                if got == max_bytes {
                    let mut extra = [0u8; 1];
                    if pread_up_to(file, &mut extra, got as u64)? > 0 {
                        return Err(IoError::ResponseTooLarge {
                            limit: max_bytes,
                            actual: None,
                        });
                    }
                }
                Ok(Bytes::from(buf))
            }
            Self::Custom { uri, store } => store.get_bytes_capped(uri, max_bytes).await,
            _ => unreachable!("cloud variants handled above"),
        }
    }

    /// Fetch a whole object up to `max_bytes`, conditionally revalidating against `validator`
    /// on HTTP(S) and cloud origins.
    pub(crate) async fn fetch_object_capped_conditional(
        &self,
        max_bytes: usize,
        validator: Option<&RemoteValidator>,
    ) -> Result<crate::store::ConditionalBytes, IoError> {
        if let Some(target) = self.cloud_target() {
            let fetch_deadline = match &target {
                CloudTarget::S3 { ctx, .. } => {
                    ctx.limiter.map(|l| l.fetch_deadline()).unwrap_or_else(|| {
                        std::time::Duration::from_secs(
                            crate::limiter::DEFAULT_UPSTREAM_FETCH_DEADLINE_SECS,
                        )
                    })
                }
                CloudTarget::Gcs { ctx, .. } => ctx.limiter.fetch_deadline(),
                CloudTarget::Azure { ctx, .. } => ctx.limiter.fetch_deadline(),
            };
            let overall_deadline = tokio::time::Instant::now() + fetch_deadline;
            return tokio::time::timeout_at(overall_deadline, async {
                if let Some(v) = validator
                    && v.is_present()
                {
                    match self.revalidate_remote(v).await {
                        Ok(true) => return Ok(crate::store::ConditionalBytes::NotModified),
                        // `416` is how cloud stores answer the 1-byte probe on an empty object.
                        Ok(false) | Err(IoError::HttpStatus { status: 416, .. }) => {}
                        Err(e) => return Err(e),
                    }
                }
                let resp = self.fetch_object_capped_with_meta(max_bytes).await?;
                let next_validator = RemoteValidator::from_response(&resp);
                Ok(crate::store::ConditionalBytes::Modified {
                    bytes: resp.bytes,
                    validator: next_validator,
                })
            })
            .await
            .map_err(|_| {
                IoError::UpstreamTimeout(format!(
                    "conditional cloud fetch exceeded total deadline of {:.2}s",
                    fetch_deadline.as_secs_f64()
                ))
            })?;
        }
        match self {
            Self::RemoteHttp {
                url,
                client,
                max_retries,
                metrics,
                limiter,
            } => {
                let redacted = redact_http_url(url);
                let res = crate::retry::execute_conditional_get_with_retry(
                    || {
                        let mut req = client.get(url);
                        if let Some(v) = validator {
                            if let Some(ref etag) = v.etag {
                                req = req.header("If-None-Match", etag);
                            } else if let Some(ref lm) = v.last_modified {
                                req = req.header("If-Modified-Since", lm);
                            }
                        }
                        Ok((req, redacted.clone()))
                    },
                    max_bytes,
                    *max_retries,
                    limiter,
                    metrics,
                )
                .await?;
                Ok(match res {
                    None => crate::store::ConditionalBytes::NotModified,
                    Some(resp) => {
                        let next_validator = RemoteValidator::from_response(&resp);
                        crate::store::ConditionalBytes::Modified {
                            bytes: resp.bytes,
                            validator: next_validator,
                        }
                    }
                })
            }
            Self::LocalFile { .. } => Ok(crate::store::ConditionalBytes::Modified {
                bytes: self.fetch_object_capped(max_bytes).await?,
                validator: None,
            }),
            Self::Custom { uri, store } => {
                store
                    .get_object_conditional(uri, max_bytes, validator)
                    .await
            }
            _ => unreachable!("cloud variants handled above"),
        }
    }

    /// List cloud object keys under this source's prefix (after applying `strip_probe` to the
    /// key/blob), returning `(resolved_prefix, raw_keys)`.
    pub(crate) async fn list_cloud_prefix(
        &self,
        strip_probe: impl Fn(&str) -> String,
        max_keys: usize,
    ) -> Result<(String, Vec<String>), IoError> {
        match self.cloud_target() {
            Some(CloudTarget::S3 { ctx, bucket, key }) => {
                let prefix = strip_probe(key);
                let keys = crate::s3::list_s3_prefix(&ctx, bucket, &prefix, max_keys).await?;
                Ok((prefix, keys))
            }
            Some(CloudTarget::Gcs { ctx, bucket, key }) => {
                let prefix = strip_probe(key);
                let keys = crate::cloud::list_gcs_prefix(&ctx, bucket, &prefix, max_keys).await?;
                Ok((prefix, keys))
            }
            Some(CloudTarget::Azure { ctx, target }) => {
                let prefix = strip_probe(&target.blob);
                let mut target = target.clone();
                target.blob = prefix.clone();
                let keys =
                    crate::cloud::list_azure_prefix_with_cache(&ctx, &target, max_keys).await?;
                Ok((prefix, keys))
            }
            None => Err(IoError::Unsupported(
                "list_cloud_prefix is only supported for cloud sources".into(),
            )),
        }
    }

    /// Fetch a whole cloud object up to `max_bytes` while preserving response `ETag` /
    /// `Last-Modified` validators (used by `CogStore::fetch_uri_bytes_conditional`).
    pub(crate) async fn fetch_object_capped_with_meta(
        &self,
        max_bytes: usize,
    ) -> Result<RangeResponse, IoError> {
        match self.cloud_target() {
            Some(CloudTarget::S3 { ctx, bucket, key }) => {
                crate::s3::fetch_s3(
                    &ctx,
                    bucket,
                    key,
                    None,
                    max_bytes,
                    None,
                    crate::retry::RangeCoverage::Complete,
                )
                .await
            }
            Some(CloudTarget::Gcs { ctx, bucket, key }) => {
                let cap = Some(max_bytes);
                crate::cloud::fetch_gcs(
                    &ctx,
                    bucket,
                    key,
                    None,
                    None,
                    cap,
                    None,
                    crate::retry::RangeCoverage::Complete,
                )
                .await
            }
            Some(CloudTarget::Azure { ctx, target }) => {
                crate::cloud::fetch_azure(
                    &ctx,
                    target,
                    None,
                    None,
                    Some(max_bytes),
                    None,
                    crate::retry::RangeCoverage::Complete,
                )
                .await
            }
            None => Err(IoError::Unsupported(
                "fetch_object_capped_with_meta is only supported for cloud sources".into(),
            )),
        }
    }

    /// Whether this source reads from a local file via positioned `pread` / `seek_read`.
    #[inline(always)]
    pub fn is_local(&self) -> bool {
        matches!(self, Self::LocalFile { .. })
    }

    /// Read exactly `buf.len()` bytes at `offset` from a local file into `buf` via `pread`
    /// (`seek_read` on Windows), avoiding any heap allocation.
    ///
    /// Returns `Ok(true)` on a local file once `buf` has been completely filled, `Ok(false)` for
    /// remote sources (leaving `buf` untouched), and `Err(IoError::Tiff(NeedMoreBytes))` if EOF
    /// is reached before `buf.len()` bytes are read (never raising `SIGBUS`).
    pub fn read_local_exact_into(&self, offset: u64, buf: &mut [u8]) -> Result<bool, IoError> {
        match self {
            Self::LocalFile { file, .. } => {
                if buf.is_empty() {
                    return Ok(true);
                }
                let got = pread_up_to(file, buf, offset)?;
                if got < buf.len() {
                    return Err(IoError::Tiff(cogzilla_tiff::TiffError::NeedMoreBytes {
                        required: offset.saturating_add(buf.len() as u64),
                        available: offset.saturating_add(got as u64),
                    }));
                }
                Ok(true)
            }
            Self::RemoteS3 { .. }
            | Self::RemoteHttp { .. }
            | Self::RemoteGcs { .. }
            | Self::RemoteAzure { .. }
            | Self::Custom { .. } => Ok(false),
        }
    }

    /// Read exactly `len` bytes at `offset` from a local file into a bounded, reusable
    /// thread-local scratch buffer via `pread` (`seek_read` on Windows) and pass the initialized
    /// slice to `f`.
    ///
    /// Once the thread's scratch reaches the working block size (up to 2 MiB), steady-state reads
    /// perform zero heap allocations and zero redundant zero-fills before `pread`. Larger blocks
    /// use a transient buffer that is dropped immediately after `f` returns so one huge block
    /// cannot pin memory per thread.
    ///
    /// Returns `Ok(None)` for remote sources (without invoking `f`) and
    /// `Err(E::from(IoError::Tiff(NeedMoreBytes)))` if the file was truncated before
    /// `offset + len` (never raising `SIGBUS`).
    #[inline]
    pub fn with_local_exact<T, E>(
        &self,
        offset: u64,
        len: u32,
        f: impl FnOnce(&[u8]) -> Result<T, E>,
    ) -> Result<Option<T>, E>
    where
        E: From<IoError>,
    {
        if !self.is_local() {
            return Ok(None);
        }
        let mut scratch = LocalScratch::acquire(len as usize, LOCAL_SCRATCH_MAX_RETAINED_BYTES);
        let _ = self
            .read_local_exact_into(offset, scratch.as_mut_slice())
            .map_err(E::from)?;
        f(scratch.as_slice()).map(Some)
    }

    /// Read exactly `len` bytes at `offset` from a local file via `pread` (`seek_read` on
    /// Windows). Returns `Ok(None)` for remote sources and `Err(IoError::Tiff(NeedMoreBytes))`
    /// if the file was truncated before `offset + len` (never raising `SIGBUS`).
    pub fn read_local_exact(&self, offset: u64, len: u32) -> Result<Option<Vec<u8>>, IoError> {
        if !self.is_local() {
            return Ok(None);
        }
        let mut buf = vec![0u8; len as usize];
        let _ = self.read_local_exact_into(offset, &mut buf)?;
        Ok(Some(buf))
    }

    /// Read up to `max_len` bytes starting at `offset` from a local file via `pread`.
    /// Returns `Ok(None)` for remote sources and an empty `Vec` if `offset` is at or past EOF.
    pub fn read_local_up_to(&self, offset: u64, max_len: u64) -> Result<Option<Vec<u8>>, IoError> {
        match self {
            Self::LocalFile { file, .. } => {
                let total = file.metadata()?.len();
                if offset >= total || max_len == 0 {
                    return Ok(Some(Vec::new()));
                }
                let to_read = max_len.min(total - offset);
                let len = local_read_len(to_read, "local read length")?;
                let mut buf = vec![0u8; len];
                let got = pread_up_to(file, &mut buf, offset)?;
                buf.truncate(got);
                Ok(Some(buf))
            }
            Self::RemoteS3 { .. }
            | Self::RemoteHttp { .. }
            | Self::RemoteGcs { .. }
            | Self::RemoteAzure { .. }
            | Self::Custom { .. } => Ok(None),
        }
    }
}

#[cfg(test)]
mod tests;
