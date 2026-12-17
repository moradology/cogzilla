use std::time::{Duration, Instant};

use base64::Engine as _;
use base64::engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD};
use bytes::Bytes;
use cogzilla_rt::text::{
    percent_encode_component as encode_query_value, percent_encode_path as encode_path,
};
use hmac::{Hmac, Mac};
use parking_lot::Mutex;
use sha2::Sha256;

use crate::error::{IoError, IoMetrics};
use crate::limiter::AimdLimiter;
#[doc(hidden)]
pub use crate::retry::read_response_capped;
use crate::s3::{
    CREDENTIAL_FETCH_STAGES, CredentialError, attach_credential_diagnostic, fetch_credential_text,
};

type HmacSha256 = Hmac<Sha256>;

const AZURE_API_VERSION: &str = "2020-10-02";

/// Validate a GCS bucket name (3..=63 chars, `[a-z0-9._-]`, alphanumeric ends, no `..`).
fn is_valid_gcs_bucket(bucket: &str) -> bool {
    let bytes = bucket.as_bytes();
    (3..=63).contains(&bytes.len())
        && bytes[0].is_ascii_alphanumeric()
        && bytes[bytes.len() - 1].is_ascii_alphanumeric()
        && bytes.iter().all(|&b| {
            b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'.' | b'-' | b'_')
        })
        && !bucket.contains("..")
}

/// Validate an Azure storage account name (3..=24 lowercase ASCII alphanumeric chars).
fn is_valid_azure_account(account: &str) -> bool {
    let bytes = account.as_bytes();
    (3..=24).contains(&bytes.len())
        && bytes
            .iter()
            .all(|&b| b.is_ascii_lowercase() || b.is_ascii_digit())
}

/// Validate an Azure blob container name (3..=63 `[a-z0-9-]`, alphanumeric ends, no `--`,
/// plus standard system containers `$web`, `$logs`, `$root`).
fn is_valid_azure_container(container: &str) -> bool {
    if matches!(container, "$web" | "$logs" | "$root") {
        return true;
    }
    let bytes = container.as_bytes();
    (3..=63).contains(&bytes.len())
        && (bytes[0].is_ascii_lowercase() || bytes[0].is_ascii_digit())
        && (bytes[bytes.len() - 1].is_ascii_lowercase() || bytes[bytes.len() - 1].is_ascii_digit())
        && bytes
            .iter()
            .all(|&b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
        && !container.contains("--")
}

/// Parse `gs://bucket/key` or `/vsigs/bucket/key` into `(bucket, key)`.
pub fn parse_gcs_uri(uri: &str) -> Option<(&str, &str)> {
    let rest = uri
        .strip_prefix("gs://")
        .or_else(|| uri.strip_prefix("/vsigs/"))?;
    let (bucket, key) = rest.split_once('/')?;
    if !is_valid_gcs_bucket(bucket)
        || key.is_empty()
        || key.split(['/', '\\']).any(|seg| seg == "..")
    {
        return None;
    }
    Some((bucket, key))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AzureTarget {
    pub account: String,
    pub container: String,
    pub blob: String,
}

/// Parse `az://container/blob`, `/vsiaz/container/blob`, or
/// `abfs[s]://container@account.dfs.core.windows.net/blob` into an `AzureTarget`.
///
/// For `az://` and `/vsiaz/`, `account` is resolved from `account_override` or
/// `AZURE_STORAGE_ACCOUNT` (or `az://account/container/blob` if `AZURE_STORAGE_ACCOUNT` is unset
/// and 3 segments are present).
pub fn parse_azure_uri(uri: &str, account_override: Option<&str>) -> Option<AzureTarget> {
    if let Some(rest) = uri
        .strip_prefix("abfss://")
        .or_else(|| uri.strip_prefix("abfs://"))
    {
        let (auth, blob) = rest.split_once('/')?;
        let (container, host) = auth.split_once('@')?;
        if !host
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'-')
        {
            return None;
        }
        let account = host.split('.').next()?;
        if !is_valid_azure_account(account)
            || !is_valid_azure_container(container)
            || blob.is_empty()
            || blob.split(['/', '\\']).any(|seg| seg == "..")
        {
            return None;
        }
        return Some(AzureTarget {
            account: account.to_string(),
            container: container.to_string(),
            blob: blob.to_string(),
        });
    }

    let rest = uri
        .strip_prefix("az://")
        .or_else(|| uri.strip_prefix("/vsiaz/"))?;
    let (first, tail) = rest.split_once('/')?;
    if first.is_empty() || tail.is_empty() || tail.split(['/', '\\']).any(|seg| seg == "..") {
        return None;
    }
    if let Some(acct) = account_override.filter(|s| !s.is_empty()) {
        if !is_valid_azure_account(acct) || !is_valid_azure_container(first) {
            return None;
        }
        return Some(AzureTarget {
            account: acct.to_string(),
            container: first.to_string(),
            blob: tail.to_string(),
        });
    }
    if let Ok(acct) = std::env::var("AZURE_STORAGE_ACCOUNT") {
        let acct = acct.trim();
        if !acct.is_empty() {
            if !is_valid_azure_account(acct) || !is_valid_azure_container(first) {
                return None;
            }
            return Some(AzureTarget {
                account: acct.to_string(),
                container: first.to_string(),
                blob: tail.to_string(),
            });
        }
    }
    if let Ok(conn) = std::env::var("AZURE_STORAGE_CONNECTION_STRING") {
        let parsed = parse_azure_connection_string(&conn);
        if let Some(acct) = parsed.inferred_account_name() {
            if !is_valid_azure_account(&acct) || !is_valid_azure_container(first) {
                return None;
            }
            return Some(AzureTarget {
                account: acct,
                container: first.to_string(),
                blob: tail.to_string(),
            });
        }
    }
    // Fallback: az://account/container/blob
    let (container, blob) = tail.split_once('/')?;
    if !is_valid_azure_account(first) || !is_valid_azure_container(container) || blob.is_empty() {
        return None;
    }
    Some(AzureTarget {
        account: first.to_string(),
        container: container.to_string(),
        blob: blob.to_string(),
    })
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct AzureConnectionString {
    pub account_name: Option<String>,
    pub account_key: Option<String>,
    pub sas_token: Option<String>,
    pub blob_endpoint: Option<String>,
    pub endpoint_suffix: Option<String>,
    pub protocol: Option<String>,
}

/// Parse an Azure Storage connection string
/// (`DefaultEndpointsProtocol=...;AccountName=...;AccountKey=...;SharedAccessSignature=...;BlobEndpoint=...;EndpointSuffix=...`).
pub fn parse_azure_connection_string(raw: &str) -> AzureConnectionString {
    let mut out = AzureConnectionString::default();
    for part in raw.split(';') {
        let part = part.trim();
        let Some((k, v)) = part.split_once('=') else {
            continue;
        };
        let k = k.trim();
        let v = v.trim();
        if v.is_empty() {
            continue;
        }
        if k.eq_ignore_ascii_case("AccountName") {
            out.account_name = Some(v.to_string());
        } else if k.eq_ignore_ascii_case("AccountKey") {
            out.account_key = Some(v.to_string());
        } else if k.eq_ignore_ascii_case("SharedAccessSignature") {
            out.sas_token = Some(v.trim_start_matches('?').to_string());
        } else if k.eq_ignore_ascii_case("BlobEndpoint") {
            out.blob_endpoint = Some(v.trim_end_matches('/').to_string());
        } else if k.eq_ignore_ascii_case("EndpointSuffix") {
            out.endpoint_suffix = Some(v.to_string());
        } else if k.eq_ignore_ascii_case("DefaultEndpointsProtocol") {
            out.protocol = Some(v.to_ascii_lowercase());
        }
    }
    out
}

impl AzureConnectionString {
    pub fn inferred_account_name(&self) -> Option<String> {
        if let Some(acct) = &self.account_name {
            return Some(acct.clone());
        }
        let ep = self.blob_endpoint.as_deref()?;
        let after_scheme = ep.split_once("://").map(|(_, r)| r).unwrap_or(ep);
        let host = after_scheme.split('/').next()?;
        let host_no_port = host.split(':').next()?;
        let first_label = host_no_port.split('.').next()?;
        if is_valid_azure_account(first_label) {
            Some(first_label.to_string())
        } else {
            None
        }
    }

    pub fn resolved_endpoint(&self) -> Option<String> {
        if let Some(ep) = &self.blob_endpoint {
            return Some(ep.clone());
        }
        let acct = self.account_name.as_deref()?;
        let proto = self.protocol.as_deref().unwrap_or("https");
        let suffix = self
            .endpoint_suffix
            .as_deref()
            .unwrap_or("core.windows.net");
        if proto != "https" || !suffix.eq_ignore_ascii_case("core.windows.net") {
            Some(format!("{proto}://{acct}.blob.{suffix}"))
        } else {
            None
        }
    }
}

#[derive(Debug, Clone)]
pub struct GcsServiceAccount {
    pub client_email: String,
    pub private_key_pem: String,
    pub private_key_id: Option<String>,
    pub token_uri: String,
}

/// Parse a Google Cloud service-account JSON key file (`GOOGLE_APPLICATION_CREDENTIALS`).
pub fn parse_gcs_service_account_json(json: &str) -> Option<GcsServiceAccount> {
    gcs_service_account_from_json(json).ok()
}

/// Parse a service-account key. The error says what is wrong and where, and never quotes the
/// document: a key file is strict JSON, so a hand-edited file with a trailing comma or a
/// comment is refused, and the line and column are what make that findable.
fn gcs_service_account_from_json(json: &str) -> Result<GcsServiceAccount, CredentialError> {
    let parse_err = |detail: String| CredentialError::new("gcs-sa", "parse", detail);
    let json = json.strip_prefix('\u{feff}').unwrap_or(json);
    let value = serde_json::from_str::<serde_json::Value>(json).map_err(|e| {
        use serde_json::error::Category;
        // Syntax and EOF messages are fixed text; anything else is reported by position only.
        let reason = match e.classify() {
            Category::Syntax | Category::Eof => format!("not valid JSON: {e}"),
            _ => format!("not valid JSON at line {} column {}", e.line(), e.column()),
        };
        parse_err(reason)
    })?;
    let object = value
        .as_object()
        .ok_or_else(|| parse_err("valid JSON, but not a JSON object".into()))?;
    let field = |key: &str| {
        object
            .get(key)
            .and_then(serde_json::Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
    };
    Ok(GcsServiceAccount {
        client_email: field("client_email").ok_or_else(|| {
            parse_err("valid JSON, but `client_email` is missing, empty or not a string".into())
        })?,
        private_key_pem: field("private_key").ok_or_else(|| {
            parse_err("valid JSON, but `private_key` is missing, empty or not a string".into())
        })?,
        private_key_id: field("private_key_id"),
        token_uri: field("token_uri")
            .unwrap_or_else(|| "https://oauth2.googleapis.com/token".to_string()),
    })
}

/// Bounded concurrency cap on blocking credential-file reads so a permanently hung mount cannot
/// exhaust Tokio's shared blocking thread pool across repeated timed-out refreshes.
static CRED_FILE_READ_SEM: std::sync::LazyLock<std::sync::Arc<tokio::sync::Semaphore>> =
    std::sync::LazyLock::new(|| std::sync::Arc::new(tokio::sync::Semaphore::new(4)));

/// Read the service-account key file named by `GOOGLE_APPLICATION_CREDENTIALS` on a bounded
/// blocking task so a stalled credential mount does not stall Tokio async workers.
async fn read_gcs_service_account_file_async(
    path: &str,
) -> Result<GcsServiceAccount, CredentialError> {
    let permit = std::sync::Arc::clone(&*CRED_FILE_READ_SEM)
        .acquire_owned()
        .await
        .map_err(|_| {
            CredentialError::new(
                "gcs-sa",
                "key_file",
                "credential file reader semaphore closed",
            )
        })?;
    let path_owned = path.to_string();
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        read_gcs_service_account_file(&path_owned)
    })
    .await
    .map_err(|e| {
        CredentialError::new(
            "gcs-sa",
            "key_file",
            format!("credential file reader task failed for {path}: {e}"),
        )
    })?
}

/// Read the service-account key file named by `GOOGLE_APPLICATION_CREDENTIALS`. A failure names
/// the file and the reason, never the contents.
fn read_gcs_service_account_file(path: &str) -> Result<GcsServiceAccount, CredentialError> {
    let raw = std::fs::read_to_string(path).map_err(|e| {
        CredentialError::new(
            "gcs-sa",
            "key_file",
            format!(
                "failed to read GOOGLE_APPLICATION_CREDENTIALS file {path}: {}",
                e.kind()
            ),
        )
    })?;
    gcs_service_account_from_json(&raw).map_err(|err| {
        CredentialError::new(
            err.provider,
            err.stage,
            format!(
                "GOOGLE_APPLICATION_CREDENTIALS file {path} is {}",
                err.detail
            ),
        )
    })
}

fn decode_pem_pkcs8_der(pem: &str) -> Option<Vec<u8>> {
    let b64: String = pem
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with("-----"))
        .collect();
    if b64.is_empty() {
        return None;
    }
    STANDARD.decode(&b64).ok()
}

/// Sign an RS256 OAuth2 JWT assertion for a Google Cloud service account.
pub fn sign_gcs_jwt_rs256(sa: &GcsServiceAccount, now_secs: u64) -> Option<String> {
    let der = decode_pem_pkcs8_der(&sa.private_key_pem)?;
    let key_pair = ring::signature::RsaKeyPair::from_pkcs8(&der).ok()?;
    let header = match &sa.private_key_id {
        Some(kid) => serde_json::json!({"alg": "RS256", "typ": "JWT", "kid": kid}),
        None => serde_json::json!({"alg": "RS256", "typ": "JWT"}),
    };
    let header_json = serde_json::to_string(&header).ok()?;
    let exp = now_secs + 3600;
    let claims = serde_json::json!({
        "iss": sa.client_email,
        "scope": "https://www.googleapis.com/auth/devstorage.read_only",
        "aud": sa.token_uri,
        "iat": now_secs,
        "exp": exp,
    });
    let claims_json = serde_json::to_string(&claims).ok()?;
    let signing_input = format!(
        "{}.{}",
        URL_SAFE_NO_PAD.encode(header_json.as_bytes()),
        URL_SAFE_NO_PAD.encode(claims_json.as_bytes())
    );
    let rng = ring::rand::SystemRandom::new();
    let mut sig = vec![0u8; key_pair.public().modulus_len()];
    key_pair
        .sign(
            &ring::signature::RSA_PKCS1_SHA256,
            &rng,
            signing_input.as_bytes(),
            &mut sig,
        )
        .ok()?;
    Some(format!("{signing_input}.{}", URL_SAFE_NO_PAD.encode(&sig)))
}

/// Exchange a Google Cloud service-account JSON key for an OAuth2 bearer token + TTL seconds.
pub async fn exchange_gcs_service_account_token(
    client: &reqwest::Client,
    sa: &GcsServiceAccount,
) -> Result<(String, u64), CredentialError> {
    let now_secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|_| CredentialError::new("gcs-sa", "clock", "system clock before UNIX_EPOCH"))?
        .as_secs();
    let jwt = sign_gcs_jwt_rs256(sa, now_secs).ok_or_else(|| {
        CredentialError::new(
            "gcs-sa",
            "jwt_sign",
            "failed to parse PKCS#8 private key or sign RS256 JWT",
        )
    })?;
    let body =
        format!("grant_type=urn%3Aietf%3Aparams%3Aoauth%3Agrant-type%3Ajwt-bearer&assertion={jwt}");
    let text = fetch_credential_text(
        client
            .post(&sa.token_uri)
            .header("Content-Type", "application/x-www-form-urlencoded")
            .timeout(Duration::from_secs(5))
            .body(body),
        "gcs-sa",
        CREDENTIAL_FETCH_STAGES,
        "OAuth2 token endpoint",
    )
    .await?;
    let tok = require_access_token(
        &text,
        "gcs-sa",
        "malformed OAuth2 JSON response (missing access_token)",
    )?;
    let ttl = extract_json_u64(&text, "expires_in").unwrap_or(3600);
    token_with_ttl("gcs-sa", tok, ttl)
}

/// Short per-store backoff after a failed cloud metadata/credential lookup so transient timeouts
/// recover quickly without hammering metadata endpoints in a tight burst loop.
const CREDENTIAL_UNAVAILABLE_BACKOFF: Duration = Duration::from_secs(5);

/// Clock abstraction for [`SingleflightExpiringCache`] so state transitions can be tested
/// deterministically without wall-clock sleeps.
pub(crate) trait CacheClock: Send + Sync {
    fn now(&self) -> Instant;
}

/// Production monotonic clock backed by [`Instant::now`].
#[derive(Default)]
pub(crate) struct SystemClock;

impl CacheClock for SystemClock {
    #[inline]
    fn now(&self) -> Instant {
        Instant::now()
    }
}

struct CachedValue<T> {
    value: T,
    /// Hard expiry after which `value` must never be served. `None` means no expiry.
    hard_expiry: Option<Instant>,
}

impl<T> CachedValue<T> {
    #[inline]
    fn is_usable_at(&self, now: Instant) -> bool {
        self.hard_expiry.is_none_or(|exp| now < exp)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RefreshState {
    Idle,
    InFlight,
    /// Suppresses proactive early-refresh retries until `retry_after` while a still-usable
    /// `current_value` is being served. Once `current_value` reaches hard expiry, a refresh
    /// is forced immediately rather than serving a negative-cache error.
    EarlyRefreshBackoff {
        retry_after: Instant,
    },
    /// Negative-cache backoff when no usable `current_value` exists.
    UnavailableBackoff {
        retry_after: Instant,
    },
}

struct ExpiringCacheState<T> {
    /// Last known credential and its hard expiry. Never discarded by an early refresh failure
    /// while still before `hard_expiry` (#2953).
    current_value: Option<CachedValue<T>>,
    refresh_state: RefreshState,
    last_error: Option<CredentialError>,
}

impl<T> Default for ExpiringCacheState<T> {
    fn default() -> Self {
        Self {
            current_value: None,
            refresh_state: RefreshState::Idle,
            last_error: None,
        }
    }
}

enum TokenResolution {
    Token(String),
    Anonymous(Option<CredentialError>),
}

/// Generic singleflight expiring credential/token cache with separated value, refresh, and
/// failure state so an early refresh error never discards a still-valid credential (#2953).
pub(crate) struct SingleflightExpiringCache<T, C = SystemClock> {
    state: Mutex<ExpiringCacheState<T>>,
    refresh_lock: tokio::sync::Mutex<()>,
    clock: C,
}

impl<T, C: Default> Default for SingleflightExpiringCache<T, C> {
    fn default() -> Self {
        Self {
            state: Mutex::new(ExpiringCacheState::default()),
            refresh_lock: tokio::sync::Mutex::new(()),
            clock: C::default(),
        }
    }
}

impl<T: Clone, C: CacheClock> SingleflightExpiringCache<T, C> {
    #[cfg(test)]
    pub(crate) fn with_clock(clock: C) -> Self {
        Self {
            state: Mutex::new(ExpiringCacheState::default()),
            refresh_lock: tokio::sync::Mutex::new(()),
            clock,
        }
    }

    pub(crate) fn last_error(&self) -> Option<CredentialError> {
        let lock = self.state.lock();
        let now = self.clock.now();
        if lock
            .current_value
            .as_ref()
            .is_some_and(|cv| cv.is_usable_at(now))
        {
            return None;
        }
        lock.last_error.clone()
    }

    #[cfg(test)]
    pub(crate) fn set_unavailable(
        &self,
        retry_after: Instant,
        last_error: Option<CredentialError>,
    ) {
        let mut lock = self.state.lock();
        lock.current_value = None;
        lock.refresh_state = RefreshState::UnavailableBackoff { retry_after };
        lock.last_error = last_error;
    }

    fn check_cached(
        &self,
        is_fresh: &impl Fn(&T, Instant) -> bool,
    ) -> Option<Result<T, Option<CredentialError>>> {
        let lock = self.state.lock();
        let now = self.clock.now();
        if let Some(cv) = lock.current_value.as_ref()
            && cv.is_usable_at(now)
        {
            if is_fresh(&cv.value, now) {
                return Some(Ok(cv.value.clone()));
            }
            if let RefreshState::EarlyRefreshBackoff { retry_after } = lock.refresh_state
                && now < retry_after
            {
                return Some(Ok(cv.value.clone()));
            }
            return None;
        }
        if let RefreshState::UnavailableBackoff { retry_after } = lock.refresh_state
            && now < retry_after
        {
            return Some(Err(lock.last_error.clone()));
        }
        None
    }

    pub(crate) async fn get_or_refresh<F, Fut>(
        &self,
        provider_label: &str,
        is_fresh: impl Fn(&T, Instant) -> bool,
        hard_expiry: impl Fn(&T) -> Option<Instant>,
        fetch: F,
    ) -> Result<T, Option<CredentialError>>
    where
        F: FnOnce() -> Fut,
        Fut: std::future::Future<Output = Result<Option<T>, CredentialError>>,
    {
        if let Some(hit) = self.check_cached(&is_fresh) {
            return hit;
        }
        let _refresh_guard = self.refresh_lock.lock().await;
        if let Some(hit) = self.check_cached(&is_fresh) {
            return hit;
        }

        // Mark refresh in-flight with a cancellation guard so dropping the future mid-fetch
        // returns `refresh_state` to `Idle` without touching `current_value`.
        struct InFlightReset<'a, T> {
            state: &'a Mutex<ExpiringCacheState<T>>,
            armed: bool,
        }
        impl<T> Drop for InFlightReset<'_, T> {
            fn drop(&mut self) {
                if self.armed {
                    let mut lock = self.state.lock();
                    if lock.refresh_state == RefreshState::InFlight {
                        lock.refresh_state = RefreshState::Idle;
                    }
                }
            }
        }
        self.state.lock().refresh_state = RefreshState::InFlight;
        let mut reset_guard = InFlightReset {
            state: &self.state,
            armed: true,
        };

        let result = fetch().await;
        if let Err(ref err) = result {
            eprintln!(
                "cogzilla-io: warning: {provider_label} lookup failed ({err}); backing off for {}s",
                CREDENTIAL_UNAVAILABLE_BACKOFF.as_secs()
            );
        }

        let mut lock = self.state.lock();
        let now = self.clock.now();
        reset_guard.armed = false;

        let last_error = match result {
            Ok(Some(val)) => {
                let exp = hard_expiry(&val);
                if exp.is_none_or(|e| now < e) {
                    lock.current_value = Some(CachedValue {
                        value: val.clone(),
                        hard_expiry: exp,
                    });
                    lock.refresh_state = RefreshState::Idle;
                    lock.last_error = None;
                    return Ok(val);
                }
                // Treat an already expired credential like a missing one.
                None
            }
            Ok(None) => None,
            Err(err) => Some(err),
        };
        lock.last_error = last_error.clone();
        let retry_after = now + CREDENTIAL_UNAVAILABLE_BACKOFF;
        if let Some(cv) = lock
            .current_value
            .as_ref()
            .filter(|cv| cv.is_usable_at(now))
        {
            let existing = cv.value.clone();
            lock.refresh_state = RefreshState::EarlyRefreshBackoff { retry_after };
            return Ok(existing);
        }
        lock.current_value = None;
        lock.refresh_state = RefreshState::UnavailableBackoff { retry_after };
        Err(last_error)
    }
}

fn token_with_ttl(
    provider: &'static str,
    token: String,
    ttl: u64,
) -> Result<(String, u64), CredentialError> {
    if ttl == 0 {
        return Err(CredentialError::new(
            provider,
            "expiration",
            "token has expired",
        ));
    }
    Ok((token, ttl))
}

type SingleflightTokenCache = SingleflightExpiringCache<(String, Instant)>;

impl SingleflightTokenCache {
    async fn get_or_refresh_ttl<F, Fut>(&self, provider_label: &str, fetch: F) -> TokenResolution
    where
        F: FnOnce() -> Fut,
        Fut: std::future::Future<Output = Result<Option<(String, u64)>, CredentialError>>,
    {
        match self
            .get_or_refresh(
                provider_label,
                |(_, exp), now| now + Duration::from_secs(60) < *exp,
                |(_, exp)| Some(*exp),
                || async {
                    Ok(fetch()
                        .await?
                        .map(|(tok, ttl)| (tok, self.clock.now() + Duration::from_secs(ttl))))
                },
            )
            .await
        {
            Ok((tok, _)) => TokenResolution::Token(tok),
            Err(err) => TokenResolution::Anonymous(err),
        }
    }
}

async fn fetch_gcs_metadata_token(
    client: &reqwest::Client,
) -> Result<(String, u64), CredentialError> {
    let text = fetch_credential_text(
        client
            .get("http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token")
            .header("Metadata-Flavor", "Google")
            .timeout(Duration::from_secs(2)),
        "gcs-metadata",
        CREDENTIAL_FETCH_STAGES,
        "GCE metadata server",
    )
    .await?;
    let tok = require_access_token(
        &text,
        "gcs-metadata",
        "malformed GCE metadata JSON response (missing access_token)",
    )?;
    let ttl = extract_json_u64(&text, "expires_in").unwrap_or(300);
    token_with_ttl("gcs-metadata", tok, ttl)
}

/// Cached GCS OAuth2 bearer token (service-account JSON exchange or GCE/GKE/Cloud Run metadata)
/// with singleflighted refresh.
#[derive(Default)]
pub struct GcsTokenCache(SingleflightTokenCache);

impl std::fmt::Debug for GcsTokenCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GcsTokenCache").finish_non_exhaustive()
    }
}

impl GcsTokenCache {
    /// Return the most recent GCS token fetch error recorded during negative caching, if any.
    pub fn last_error(&self) -> Option<CredentialError> {
        self.0.last_error()
    }

    async fn resolve_bearer(&self, client: &reqwest::Client) -> TokenResolution {
        if let Ok(tok) = std::env::var("GS_OAUTH2_ACCESS_TOKEN")
            .or_else(|_| std::env::var("GOOGLE_OAUTH_ACCESS_TOKEN"))
        {
            let t = tok.trim();
            if !t.is_empty() {
                return TokenResolution::Token(t.to_string());
            }
        }
        self.0
            .get_or_refresh_ttl("GCS bearer token", || async {
                let mut last_error: Option<CredentialError> = None;

                // 1. GOOGLE_APPLICATION_CREDENTIALS service-account JSON key exchange
                if let Ok(path) = std::env::var("GOOGLE_APPLICATION_CREDENTIALS")
                    && !path.trim().is_empty()
                {
                    match read_gcs_service_account_file_async(path.trim()).await {
                        Ok(sa) => match exchange_gcs_service_account_token(client, &sa).await {
                            Ok(res) => return Ok(Some(res)),
                            Err(err) => last_error = Some(err),
                        },
                        Err(err) => last_error = Some(err),
                    }
                }

                // 2. GCE / GKE / Cloud Run metadata server
                if !crate::env_parse::env_truthy("GCE_METADATA_DISABLED") {
                    match fetch_gcs_metadata_token(client).await {
                        Ok(res) => {
                            // The configured key was not used; say so rather than switch
                            // identity without a trace.
                            if let Some(err) = &last_error {
                                eprintln!(
                                    "cogzilla-io: warning: {err}; using the metadata server identity instead"
                                );
                            }
                            return Ok(Some(res));
                        }
                        Err(err) => {
                            if last_error.is_none() {
                                last_error = Some(err);
                            }
                        }
                    }
                }

                match last_error {
                    Some(err) => Err(err),
                    None => Ok(None),
                }
            })
            .await
    }
}

/// Cached Azure Managed Identity (IMDS / MSI_ENDPOINT / IDENTITY_ENDPOINT) OAuth2 token
/// for `https://storage.azure.com/` with singleflighted refresh.
#[derive(Default)]
pub struct AzureTokenCache(SingleflightTokenCache);

impl std::fmt::Debug for AzureTokenCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AzureTokenCache").finish_non_exhaustive()
    }
}

struct AzureTokenParams<'a> {
    provider: &'static str,
    endpoint: &'a str,
    api_version: &'a str,
    client_id_param: &'a str,
    secret_header: Option<(&'a str, &'a str)>,
    client_id: Option<&'a str>,
    timeout: Duration,
}

pub async fn fetch_azure_imds_token_from(
    client: &reqwest::Client,
    endpoint: &str,
    secret_header: Option<(&str, &str)>,
    client_id: Option<&str>,
) -> Result<(String, u64), CredentialError> {
    fetch_azure_token_with_params(
        client,
        &AzureTokenParams {
            provider: "azure-imds",
            endpoint,
            api_version: "2018-02-01",
            client_id_param: "client_id",
            secret_header,
            client_id,
            timeout: Duration::from_millis(500),
        },
    )
    .await
}

async fn fetch_azure_token_with_params(
    client: &reqwest::Client,
    params: &AzureTokenParams<'_>,
) -> Result<(String, u64), CredentialError> {
    let AzureTokenParams {
        provider,
        endpoint,
        api_version,
        client_id_param,
        secret_header,
        client_id,
        timeout,
    } = *params;
    let sep = if endpoint.contains('?') { '&' } else { '?' };
    let mut url = format!(
        "{endpoint}{sep}api-version={api_version}&resource=https%3A%2F%2Fstorage.azure.com%2F"
    );
    if let Some(cid) = client_id.map(str::trim).filter(|s| !s.is_empty()) {
        url.push('&');
        url.push_str(client_id_param);
        url.push('=');
        url.push_str(&encode_query_value(cid));
    }
    let mut req = client.get(&url).timeout(timeout);
    if let Some((hk, hv)) = secret_header {
        req = req.header(hk, hv);
    } else {
        req = req.header("Metadata", "true");
    }
    let text = fetch_credential_text(
        req,
        provider,
        CREDENTIAL_FETCH_STAGES,
        "Azure token endpoint",
    )
    .await?;
    let tok = require_access_token(
        &text,
        provider,
        "malformed Azure token JSON response (missing access_token)",
    )?;
    let ttl = extract_json_u64(&text, "expires_on")
        .or_else(|| {
            extract_json_str(&text, "expires_on")
                .and_then(|s| crate::s3::parse_iso8601_utc_epoch(&s))
        })
        .and_then(|exp_epoch| {
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .ok()?
                .as_secs();
            Some(exp_epoch.saturating_sub(now))
        })
        .or_else(|| extract_json_u64(&text, "expires_in"))
        .unwrap_or(300);
    token_with_ttl(provider, tok, ttl)
}

impl AzureTokenCache {
    /// Return the most recent Azure Managed Identity token fetch error recorded during
    /// negative caching, if any.
    pub fn last_error(&self) -> Option<CredentialError> {
        self.0.last_error()
    }

    pub async fn get_bearer(&self, client: &reqwest::Client) -> Option<String> {
        match self.resolve_bearer(client).await {
            TokenResolution::Token(tok) => Some(tok),
            TokenResolution::Anonymous(_) => None,
        }
    }

    async fn resolve_bearer(&self, client: &reqwest::Client) -> TokenResolution {
        if crate::env_parse::env_truthy("AZURE_IMDS_DISABLED") {
            return TokenResolution::Anonymous(None);
        }
        self.0
            .get_or_refresh_ttl("Azure Managed Identity token", || async {
                let client_id = std::env::var("AZURE_CLIENT_ID").ok();
                if let (Ok(ep), Ok(hdr)) = (
                    std::env::var("IDENTITY_ENDPOINT"),
                    std::env::var("IDENTITY_HEADER"),
                ) && !ep.trim().is_empty()
                    && !hdr.trim().is_empty()
                {
                    fetch_azure_token_with_params(
                        client,
                        &AzureTokenParams {
                            provider: "azure-identity",
                            endpoint: ep.trim(),
                            api_version: "2019-08-01",
                            client_id_param: "client_id",
                            secret_header: Some(("X-IDENTITY-HEADER", hdr.trim())),
                            client_id: client_id.as_deref(),
                            timeout: Duration::from_secs(5),
                        },
                    )
                    .await
                    .map(Some)
                } else if let (Ok(ep), Ok(sec)) =
                    (std::env::var("MSI_ENDPOINT"), std::env::var("MSI_SECRET"))
                    && !ep.trim().is_empty()
                    && !sec.trim().is_empty()
                {
                    fetch_azure_token_with_params(
                        client,
                        &AzureTokenParams {
                            provider: "azure-msi",
                            endpoint: ep.trim(),
                            api_version: "2017-09-01",
                            client_id_param: "clientid",
                            secret_header: Some(("Secret", sec.trim())),
                            client_id: client_id.as_deref(),
                            timeout: Duration::from_secs(5),
                        },
                    )
                    .await
                    .map(Some)
                } else {
                    let imds_ep = std::env::var("AZURE_IMDS_ENDPOINT")
                        .ok()
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty())
                        .unwrap_or_else(|| {
                            "http://169.254.169.254/metadata/identity/oauth2/token".to_string()
                        });
                    fetch_azure_imds_token_from(client, &imds_ep, None, client_id.as_deref())
                        .await
                        .map(Some)
                }
            })
            .await
    }
}

#[derive(Clone)]
pub struct GcsConfig {
    pub endpoint: String,
    pub no_sign: bool,
    pub bearer_token: Option<String>,
    pub hmac_access_key: Option<String>,
    pub hmac_secret_key: Option<String>,
    pub user_project: Option<String>,
    pub max_retries: u32,
}

impl Default for GcsConfig {
    fn default() -> Self {
        Self {
            endpoint: "https://storage.googleapis.com".to_string(),
            no_sign: false,
            bearer_token: None,
            hmac_access_key: None,
            hmac_secret_key: None,
            user_project: None,
            max_retries: 3,
        }
    }
}

impl std::fmt::Debug for GcsConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GcsConfig")
            .field("endpoint", &self.endpoint)
            .field("no_sign", &self.no_sign)
            .field("has_bearer_token", &self.bearer_token.is_some())
            .field(
                "has_hmac_creds",
                &(self.hmac_access_key.is_some() && self.hmac_secret_key.is_some()),
            )
            .field("user_project", &self.user_project)
            .field("max_retries", &self.max_retries)
            .finish_non_exhaustive()
    }
}

impl GcsConfig {
    pub fn from_env() -> Self {
        let endpoint = std::env::var("GS_ENDPOINT_URL")
            .or_else(|_| std::env::var("STORAGE_EMULATOR_HOST"))
            .ok()
            .map(|s| s.trim().trim_end_matches('/').to_string())
            .filter(|s| !s.is_empty())
            .map(|s| {
                if s.starts_with("http://") || s.starts_with("https://") {
                    s
                } else {
                    format!("http://{s}")
                }
            })
            .unwrap_or_else(|| "https://storage.googleapis.com".to_string());
        let no_sign = crate::env_parse::env_truthy("GS_NO_SIGN_REQUEST");
        let bearer_token = std::env::var("GS_OAUTH2_ACCESS_TOKEN")
            .or_else(|_| std::env::var("GOOGLE_OAUTH_ACCESS_TOKEN"))
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let hmac_access_key = std::env::var("GS_ACCESS_KEY_ID")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let hmac_secret_key = std::env::var("GS_SECRET_ACCESS_KEY")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let user_project = std::env::var("GS_USER_PROJECT")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let max_retries = crate::retry::RetryPolicy::from_env().max_retries;
        Self {
            endpoint,
            no_sign,
            bearer_token,
            hmac_access_key,
            hmac_secret_key,
            user_project,
            max_retries,
        }
    }
}

#[derive(Clone)]
pub struct AzureConfig {
    pub endpoint_override: Option<String>,
    /// Storage account the endpoint override (and its credentials) belong to
    /// (`AZURE_STORAGE_ACCOUNT` or the connection string `AccountName`). When set, the override
    /// is only used for targets naming this account; other accounts are rejected.
    pub account: Option<String>,
    pub no_sign: bool,
    pub sas_token: Option<String>,
    pub bearer_token: Option<String>,
    pub access_key: Option<String>,
    pub max_retries: u32,
}

impl Default for AzureConfig {
    fn default() -> Self {
        Self {
            endpoint_override: None,
            account: None,
            no_sign: false,
            sas_token: None,
            bearer_token: None,
            access_key: None,
            max_retries: 3,
        }
    }
}

impl std::fmt::Debug for AzureConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AzureConfig")
            .field("endpoint_override", &self.endpoint_override)
            .field("no_sign", &self.no_sign)
            .field("has_sas_token", &self.sas_token.is_some())
            .field("has_bearer_token", &self.bearer_token.is_some())
            .field("has_access_key", &self.access_key.is_some())
            .field("max_retries", &self.max_retries)
            .finish_non_exhaustive()
    }
}

impl AzureConfig {
    pub fn from_env() -> Self {
        let conn = std::env::var("AZURE_STORAGE_CONNECTION_STRING")
            .ok()
            .map(|s| parse_azure_connection_string(&s))
            .unwrap_or_default();
        let endpoint_override = std::env::var("AZURE_STORAGE_ENDPOINT")
            .ok()
            .map(|s| s.trim_end_matches('/').to_string())
            .filter(|s| !s.is_empty())
            .or_else(|| conn.resolved_endpoint());
        let account = std::env::var("AZURE_STORAGE_ACCOUNT")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .or_else(|| conn.account_name.clone());
        let no_sign = crate::env_parse::env_truthy("AZURE_NO_SIGN_REQUEST");
        let sas_token = std::env::var("AZURE_STORAGE_SAS_TOKEN")
            .ok()
            .map(|s| s.trim().trim_start_matches('?').to_string())
            .filter(|s| !s.is_empty())
            .or(conn.sas_token);
        let bearer_token = std::env::var("AZURE_STORAGE_ACCESS_TOKEN")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let access_key = std::env::var("AZURE_STORAGE_ACCESS_KEY")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .or(conn.account_key);
        let max_retries = crate::retry::RetryPolicy::from_env().max_retries;
        Self {
            endpoint_override,
            account,
            no_sign,
            sas_token,
            bearer_token,
            access_key,
            max_retries,
        }
    }
}

/// Shared suffix-range fetch + tail-truncation helper used by both GCS and Azure,
/// preserving `etag`, `last_modified`, and `total_size`.
async fn fetch_suffix_with_meta<F, Fut>(
    suffix_bytes: u64,
    fetch: F,
) -> Result<crate::error::RangeResponse, IoError>
where
    F: FnOnce(String, Option<usize>) -> Fut,
    Fut: std::future::Future<Output = Result<crate::error::RangeResponse, IoError>>,
{
    let range_hdr = format!("bytes=-{suffix_bytes}");
    let max_bytes = Some(usize::try_from(suffix_bytes).unwrap_or(usize::MAX));
    let mut resp = fetch(range_hdr, max_bytes).await?;
    if resp.bytes.len() as u64 > suffix_bytes {
        resp.bytes = resp
            .bytes
            .slice((resp.bytes.len() - suffix_bytes as usize)..);
    }
    Ok(resp)
}

fn map_size_probe(
    res: Result<crate::error::RangeResponse, IoError>,
) -> Result<Option<u64>, IoError> {
    match res {
        Ok(resp) => Ok(resp.total_size),
        Err(IoError::HttpStatus { status: 404, .. }) => Ok(None),
        Err(IoError::HttpStatus { status: 416, .. }) => Ok(Some(0)),
        Err(e) => Err(e),
    }
}

fn normalize_gcs_hmac_endpoint(endpoint: &str, canonical_uri: &str) -> (String, String) {
    let (scheme, after_scheme) = endpoint.split_once("://").unwrap_or(("https", endpoint));
    let (raw_host, ep_path) = match after_scheme.find('/') {
        Some(i) => (&after_scheme[..i], after_scheme[i..].trim_end_matches('/')),
        None => (after_scheme, ""),
    };
    let host_lower = raw_host.to_ascii_lowercase();
    let norm_host = if (scheme.eq_ignore_ascii_case("https") && host_lower.ends_with(":443"))
        || (scheme.eq_ignore_ascii_case("http") && host_lower.ends_with(":80"))
    {
        host_lower
            .rsplit_once(':')
            .map(|(h, _)| h)
            .unwrap_or(&host_lower)
            .to_string()
    } else {
        host_lower
    };
    (norm_host, format!("{ep_path}{canonical_uri}"))
}

struct ResolvedGcsAuth<'a> {
    bearer: Option<String>,
    hmac_pair: Option<(&'a str, &'a str)>,
    fallback_error: Option<CredentialError>,
}

async fn resolve_gcs_auth<'a>(
    client: &reqwest::Client,
    cfg: &'a GcsConfig,
    token_cache: &GcsTokenCache,
) -> ResolvedGcsAuth<'a> {
    let hmac_pair = (!cfg.no_sign)
        .then(|| {
            cfg.hmac_access_key
                .as_deref()
                .zip(cfg.hmac_secret_key.as_deref())
        })
        .flatten();
    let (bearer, fallback_error) = if cfg.no_sign || hmac_pair.is_some() {
        (None, None)
    } else if let Some(t) = &cfg.bearer_token {
        (Some(t.clone()), None)
    } else {
        match token_cache.resolve_bearer(client).await {
            TokenResolution::Token(tok) => (Some(tok), None),
            TokenResolution::Anonymous(err) => (None, err),
        }
    };
    ResolvedGcsAuth {
        bearer,
        hmac_pair,
        fallback_error,
    }
}

async fn resolve_azure_managed_bearer(
    client: &reqwest::Client,
    cfg: &AzureConfig,
    token_cache: &AzureTokenCache,
) -> (Option<String>, Option<CredentialError>) {
    let needs_managed = !cfg.no_sign
        && cfg.sas_token.is_none()
        && cfg.bearer_token.is_none()
        && cfg.access_key.is_none();
    if !needs_managed {
        return (None, None);
    }
    match token_cache.resolve_bearer(client).await {
        TokenResolution::Token(tok) => (Some(tok), None),
        TokenResolution::Anonymous(err) => (None, err),
    }
}

/// Borrowed client, configuration, token cache, metrics, and rate-limiter for Google Cloud Storage requests.
#[derive(Debug, Clone, Copy)]
#[doc(hidden)]
pub struct GcsRequestContext<'a> {
    /// Shared HTTP client.
    pub client: &'a reqwest::Client,
    /// Google Cloud Storage configuration and credentials.
    pub cfg: &'a GcsConfig,
    /// Shared OAuth2 bearer token cache.
    pub token_cache: &'a GcsTokenCache,
    /// I/O metrics collector.
    pub metrics: &'a IoMetrics,
    /// Adaptive concurrency limiter.
    pub limiter: &'a AimdLimiter,
}

/// Borrowed client, configuration, token cache, metrics, and rate-limiter for Azure Blob requests.
#[derive(Debug, Clone, Copy)]
pub struct AzureRequestContext<'a> {
    /// Shared HTTP client.
    pub client: &'a reqwest::Client,
    /// Azure Blob Storage configuration and credentials.
    pub cfg: &'a AzureConfig,
    /// Shared Managed Identity OAuth2 token cache.
    pub token_cache: &'a AzureTokenCache,
    /// I/O metrics collector.
    pub metrics: &'a IoMetrics,
    /// Adaptive concurrency limiter.
    pub limiter: &'a AimdLimiter,
}

/// List object keys under `prefix` in a Google Cloud Storage bucket with AIMD concurrency control and retry.
pub async fn list_gcs_prefix(
    ctx: &GcsRequestContext<'_>,
    bucket: &str,
    prefix: &str,
    max_keys: usize,
) -> Result<Vec<String>, IoError> {
    crate::xml::collect_listing(max_keys, |marker, page_keys| async move {
        list_gcs_page(ctx, bucket, prefix, marker.as_deref(), page_keys).await
    })
    .await
}

fn apply_gcs_auth_headers(
    mut req: reqwest::RequestBuilder,
    cfg: &GcsConfig,
    canonical_uri: &str,
    canonical_query: &str,
    range_header: Option<&str>,
    bearer: Option<&str>,
    hmac_pair: Option<(&str, &str)>,
) -> reqwest::RequestBuilder {
    if let Some(tok) = bearer {
        req = req.header("Authorization", format!("Bearer {tok}"));
    } else if let Some((ak, sk)) = hmac_pair {
        let (norm_host, full_canonical) = normalize_gcs_hmac_endpoint(&cfg.endpoint, canonical_uri);
        for (k, v) in crate::s3::sign_s3_get_with_query(&crate::s3::S3SignRequest {
            access_key: ak,
            secret_key: sk,
            session_token: None,
            region: "auto",
            host: &norm_host,
            canonical_uri: &full_canonical,
            canonical_query,
            range_header,
            requester_pays: false,
        }) {
            req = req.header(k, v);
        }
    }
    // GCS XML API forbids mixing `x-amz-*` (HMAC SigV4) with `x-goog-*` headers.
    if hmac_pair.is_none()
        && let Some(proj) = &cfg.user_project
    {
        req = req.header("x-goog-user-project", proj);
    }
    req
}

async fn list_gcs_page(
    ctx: &GcsRequestContext<'_>,
    bucket: &str,
    prefix: &str,
    marker: Option<&str>,
    page_keys: usize,
) -> Result<crate::xml::ListingPage, IoError> {
    let GcsRequestContext {
        client,
        cfg,
        token_cache,
        metrics,
        limiter,
    } = *ctx;
    let canonical_uri = format!("/{bucket}");
    // Parameters stay in SigV4 canonical (byte) order for HMAC signing.
    let marker = marker
        .map(|marker| format!("marker={}&", encode_query_value(marker)))
        .unwrap_or_default();
    let query = format!(
        "{marker}max-keys={page_keys}&prefix={}",
        encode_query_value(prefix)
    );
    let url = format!("{}{canonical_uri}?{query}", cfg.endpoint);
    let redacted = crate::error::redact_http_url(&url);
    let fetch_deadline = limiter.fetch_deadline();
    let overall_deadline = tokio::time::Instant::now() + fetch_deadline;
    let ResolvedGcsAuth {
        bearer,
        hmac_pair,
        fallback_error,
    } = resolve_with_deadline(
        overall_deadline,
        fetch_deadline,
        &redacted,
        resolve_gcs_auth(client, cfg, token_cache),
    )
    .await?;
    let body = crate::retry::execute_get_bytes_with_retry_until(
        || {
            let req = apply_gcs_auth_headers(
                client.get(&url),
                cfg,
                &canonical_uri,
                &query,
                None,
                bearer.as_deref(),
                hmac_pair,
            );
            Ok((req, redacted.clone()))
        },
        crate::retry::FetchSpec {
            range: None,
            max_bytes: Some(crate::xml::RESPONSE_CAP),
            validator: None,
            max_retries: cfg.max_retries,
        },
        limiter,
        metrics,
        overall_deadline,
    )
    .await
    .map_err(|err| attach_credential_diagnostic(err, fallback_error))?;
    crate::xml::bucket_listing_page(&body, crate::xml::BucketListApi::V1, None)
}

pub async fn list_azure_prefix(
    client: &reqwest::Client,
    target: &AzureTarget,
    cfg: &AzureConfig,
    max_keys: usize,
    metrics: &IoMetrics,
    limiter: &AimdLimiter,
) -> Result<Vec<String>, IoError> {
    let token_cache = AzureTokenCache::default();
    list_azure_prefix_with_cache(
        client,
        target,
        cfg,
        &token_cache,
        max_keys,
        metrics,
        limiter,
    )
    .await
}

pub async fn list_azure_prefix_with_cache(
    client: &reqwest::Client,
    target: &AzureTarget,
    cfg: &AzureConfig,
    token_cache: &AzureTokenCache,
    max_keys: usize,
    metrics: &IoMetrics,
    limiter: &AimdLimiter,
) -> Result<Vec<String>, IoError> {
    let ctx = AzureRequestContext {
        client,
        cfg,
        token_cache,
        metrics,
        limiter,
    };
    crate::xml::collect_listing(max_keys, |marker, page_keys| async move {
        list_azure_page(&ctx, target, marker.as_deref(), page_keys).await
    })
    .await
}

async fn list_azure_page(
    ctx: &AzureRequestContext<'_>,
    target: &AzureTarget,
    marker: Option<&str>,
    capped: usize,
) -> Result<crate::xml::ListingPage, IoError> {
    let AzureRequestContext {
        client,
        cfg,
        token_cache,
        metrics,
        limiter,
    } = *ctx;
    let base = azure_base_url(cfg, target)?;
    let path_prefix = azure_endpoint_path_prefix(cfg);
    let clean_url = format!("{base}/{}", target.container);
    let marker_query = marker
        .map(|marker| format!("&marker={}", encode_query_value(marker)))
        .unwrap_or_default();
    // Shared Key canonical resource: decoded values, parameter names in byte order.
    let marker_resource = marker
        .map(|marker| format!("\nmarker:{marker}"))
        .unwrap_or_default();
    let mut url = format!(
        "{clean_url}?comp=list{marker_query}&maxresults={capped}&prefix={}&restype=container",
        encode_query_value(&target.blob)
    );
    if !cfg.no_sign
        && let Some(sas) = &cfg.sas_token
    {
        url.push('&');
        url.push_str(sas);
    }
    let fetch_deadline = limiter.fetch_deadline();
    let overall_deadline = tokio::time::Instant::now() + fetch_deadline;
    let (managed_bearer, fallback_error) = resolve_with_deadline(
        overall_deadline,
        fetch_deadline,
        &clean_url,
        resolve_azure_managed_bearer(client, cfg, token_cache),
    )
    .await?;
    let body = crate::retry::execute_get_bytes_with_retry_until(
        || {
            let mut req = client.get(&url).header("x-ms-version", AZURE_API_VERSION);
            if !cfg.no_sign && cfg.sas_token.is_none() {
                if let Some(tok) = cfg.bearer_token.as_deref().or(managed_bearer.as_deref()) {
                    req = req.header("Authorization", format!("Bearer {tok}"));
                } else if let Some(key) = &cfg.access_key {
                    let date_hdr = format_rfc1123_now();
                    req = req.header("x-ms-date", &date_hdr);
                    let key_bytes = STANDARD.decode(key.trim()).ok().ok_or_else(|| {
                        IoError::InvalidUri("invalid base64 AZURE_STORAGE_ACCESS_KEY".to_string())
                    })?;
                    let canon_hdrs = format!("x-ms-date:{date_hdr}\nx-ms-version:{AZURE_API_VERSION}\n");
                    let canon_res = format!(
                        "/{}{path_prefix}/{}\ncomp:list{marker_resource}\nmaxresults:{capped}\nprefix:{}\nrestype:container",
                        target.account, target.container, target.blob
                    );
                    let sts = format!("GET\n\n\n\n\n\n\n\n\n\n\n\n{canon_hdrs}{canon_res}");
                    let mut mac = HmacSha256::new_from_slice(&key_bytes).map_err(|_| {
                        IoError::InvalidUri("invalid AZURE_STORAGE_ACCESS_KEY".to_string())
                    })?;
                    mac.update(sts.as_bytes());
                    let sig = STANDARD.encode(mac.finalize().into_bytes());
                    req = req.header("Authorization", format!("SharedKey {}:{sig}", target.account));
                }
            }
            Ok((req, clean_url.clone()))
        },
        crate::retry::FetchSpec {
            range: None,
            max_bytes: Some(crate::xml::RESPONSE_CAP),
            validator: None,
            max_retries: cfg.max_retries,
        },
        limiter,
        metrics,
        overall_deadline,
    )
    .await
    .map_err(|err| attach_credential_diagnostic(err, fallback_error))?;
    crate::xml::azure_listing_page(&body)
}

/// Fetch a byte range `[start, end)` from Google Cloud Storage with AIMD concurrency control and retry.
#[doc(hidden)]
pub async fn fetch_gcs_range(
    ctx: &GcsRequestContext<'_>,
    bucket: &str,
    key: &str,
    start: u64,
    end: u64,
) -> Result<Bytes, IoError> {
    fetch_gcs_inner(ctx, bucket, key, Some((start, end)), None).await
}

/// Fetch a byte range `[start, end)` from Google Cloud Storage returning full
/// [`crate::error::RangeResponse`] metadata and enforcing optional `If-Match` / validator checks.
pub(crate) async fn fetch_gcs_range_with_meta(
    ctx: &GcsRequestContext<'_>,
    bucket: &str,
    key: &str,
    start: u64,
    end: u64,
    validator: Option<&crate::error::RemoteValidator>,
) -> Result<crate::error::RangeResponse, IoError> {
    fetch_gcs_inner_with_header(ctx, bucket, key, Some((start, end)), None, None, validator).await
}

async fn resolve_with_deadline<T>(
    overall_deadline: tokio::time::Instant,
    fetch_deadline: Duration,
    redacted_url: &str,
    fut: impl std::future::Future<Output = T>,
) -> Result<T, IoError> {
    let _upstream_wait = crate::upstream_wait::track_upstream_wait();
    tokio::time::timeout_at(overall_deadline, fut)
        .await
        .map_err(|_| {
            IoError::UpstreamTimeout(format!(
                "credential refresh for {redacted_url} exceeded total deadline of {:.2}s",
                fetch_deadline.as_secs_f64()
            ))
        })
}

#[allow(clippy::too_many_arguments)]
async fn execute_cloud_get<F>(
    client: &reqwest::Client,
    url: &str,
    redacted_url: &str,
    range: Option<(u64, u64)>,
    range_hdr_override: Option<&str>,
    max_bytes: Option<usize>,
    validator: Option<&crate::error::RemoteValidator>,
    max_retries: u32,
    limiter: &AimdLimiter,
    metrics: &IoMetrics,
    overall_deadline: tokio::time::Instant,
    fallback_error: Option<CredentialError>,
    sign: F,
) -> Result<crate::error::RangeResponse, IoError>
where
    F: Fn(
        reqwest::RequestBuilder,
        Option<&str>,
        Option<&str>,
    ) -> Result<reqwest::RequestBuilder, IoError>,
{
    let range_hdr = range_hdr_override
        .map(str::to_string)
        .or_else(|| range.map(|(start, end)| format!("bytes={start}-{}", end.saturating_sub(1))));
    let strong_etag = validator.and_then(crate::error::RemoteValidator::strong_etag);
    let shape_override =
        range_hdr_override.map(|r| crate::range_classify::parse_range_header_shape(Some(r)));
    crate::retry::execute_get_with_shape_and_retry_until(
        || {
            let mut req = client.get(url);
            if let Some(rh) = &range_hdr {
                req = req.header("Range", rh);
            }
            if let Some(etag) = strong_etag {
                req = req.header("If-Match", etag);
            }
            let req = sign(req, range_hdr.as_deref(), strong_etag)?;
            Ok((req, redacted_url.to_string()))
        },
        crate::retry::FetchSpec {
            range,
            max_bytes,
            validator,
            max_retries,
        },
        shape_override,
        None,
        limiter,
        metrics,
        overall_deadline,
    )
    .await
    .map_err(|err| attach_credential_diagnostic(err, fallback_error))
}

#[allow(clippy::too_many_arguments)]
async fn execute_cloud_revalidate<F>(
    client: &reqwest::Client,
    url: &str,
    redacted_url: &str,
    validator: &crate::error::RemoteValidator,
    max_retries: u32,
    limiter: &AimdLimiter,
    metrics: &IoMetrics,
    overall_deadline: tokio::time::Instant,
    fallback_error: Option<CredentialError>,
    sign: F,
) -> Result<bool, IoError>
where
    F: Fn(reqwest::RequestBuilder, &str, &str) -> Result<reqwest::RequestBuilder, IoError>,
{
    if validator.etag.is_none() && validator.last_modified.is_none() {
        return Ok(false);
    }
    let (if_none_match, if_modified_since) = if let Some(ref etag) = validator.etag {
        (etag.as_str(), "")
    } else if let Some(ref lm) = validator.last_modified {
        ("", lm.as_str())
    } else {
        ("", "")
    };
    crate::retry::execute_revalidate_with_retry_until(
        || {
            let mut req = client.get(url).header("Range", "bytes=0-0");
            if !if_none_match.is_empty() {
                req = req.header("If-None-Match", if_none_match);
            } else if !if_modified_since.is_empty() {
                req = req.header("If-Modified-Since", if_modified_since);
            }
            let req = sign(req, if_none_match, if_modified_since)?;
            Ok((req, redacted_url.to_string()))
        },
        validator,
        max_retries,
        limiter,
        metrics,
        overall_deadline,
    )
    .await
    .map_err(|err| attach_credential_diagnostic(err, fallback_error))
}

/// Revalidate a cached Google Cloud Storage object via a 1-byte `Range: bytes=0-0` conditional
/// GET (`If-None-Match` or `If-Modified-Since`).
pub(crate) async fn revalidate_gcs_object(
    ctx: &GcsRequestContext<'_>,
    bucket: &str,
    key: &str,
    validator: &crate::error::RemoteValidator,
) -> Result<bool, IoError> {
    if validator.etag.is_none() && validator.last_modified.is_none() {
        return Ok(false);
    }
    let canonical_uri = format!("/{}/{}", bucket, encode_path(key));
    let url = format!("{}{}", ctx.cfg.endpoint, canonical_uri);
    let redacted_url = crate::error::redact_http_url(&url);
    let fetch_deadline = ctx.limiter.fetch_deadline();
    let overall_deadline = tokio::time::Instant::now() + fetch_deadline;
    let auth = resolve_with_deadline(
        overall_deadline,
        fetch_deadline,
        &redacted_url,
        resolve_gcs_auth(ctx.client, ctx.cfg, ctx.token_cache),
    )
    .await?;
    execute_cloud_revalidate(
        ctx.client,
        &url,
        &redacted_url,
        validator,
        ctx.cfg.max_retries,
        ctx.limiter,
        ctx.metrics,
        overall_deadline,
        auth.fallback_error,
        |req, _, _| {
            Ok(apply_gcs_auth_headers(
                req,
                ctx.cfg,
                &canonical_uri,
                "",
                Some("bytes=0-0"),
                auth.bearer.as_deref(),
                auth.hmac_pair,
            ))
        },
    )
    .await
}

/// Fetch a suffix byte range (`Range: bytes=-{suffix_bytes}`) from Google Cloud Storage and return
/// the [`crate::RangeResponse`] (including `etag`, `last_modified`, and `total_size`).
pub async fn fetch_gcs_suffix_with_meta(
    ctx: &GcsRequestContext<'_>,
    bucket: &str,
    key: &str,
    suffix_bytes: u64,
) -> Result<crate::error::RangeResponse, IoError> {
    fetch_suffix_with_meta(suffix_bytes, |range_hdr, max_bytes| async move {
        fetch_gcs_inner_with_header(ctx, bucket, key, None, Some(&range_hdr), max_bytes, None).await
    })
    .await
}

/// Fetch `[0, 1)` from Google Cloud Storage to obtain the total object size from `Content-Range`.
pub async fn fetch_gcs_size(
    ctx: &GcsRequestContext<'_>,
    bucket: &str,
    key: &str,
) -> Result<Option<u64>, IoError> {
    map_size_probe(
        fetch_gcs_inner_with_header(ctx, bucket, key, Some((0, 1)), None, Some(1), None).await,
    )
}

/// Fetch a full object from Google Cloud Storage with AIMD concurrency control, retry, and a hard byte cap.
pub(crate) async fn fetch_gcs_object_capped(
    ctx: &GcsRequestContext<'_>,
    bucket: &str,
    key: &str,
    max_bytes: usize,
) -> Result<Bytes, IoError> {
    fetch_gcs_inner(ctx, bucket, key, None, Some(max_bytes)).await
}

async fn fetch_gcs_inner(
    ctx: &GcsRequestContext<'_>,
    bucket: &str,
    key: &str,
    range: Option<(u64, u64)>,
    max_bytes: Option<usize>,
) -> Result<Bytes, IoError> {
    Ok(
        fetch_gcs_inner_with_header(ctx, bucket, key, range, None, max_bytes, None)
            .await?
            .bytes,
    )
}

async fn fetch_gcs_inner_with_header(
    ctx: &GcsRequestContext<'_>,
    bucket: &str,
    key: &str,
    range: Option<(u64, u64)>,
    range_hdr_override: Option<&str>,
    max_bytes: Option<usize>,
    validator: Option<&crate::error::RemoteValidator>,
) -> Result<crate::error::RangeResponse, IoError> {
    let canonical_uri = format!("/{}/{}", bucket, encode_path(key));
    let url = format!("{}{}", ctx.cfg.endpoint, canonical_uri);
    let redacted_url = crate::error::redact_http_url(&url);
    let fetch_deadline = ctx.limiter.fetch_deadline();
    let overall_deadline = tokio::time::Instant::now() + fetch_deadline;
    let auth = resolve_with_deadline(
        overall_deadline,
        fetch_deadline,
        &redacted_url,
        resolve_gcs_auth(ctx.client, ctx.cfg, ctx.token_cache),
    )
    .await?;
    execute_cloud_get(
        ctx.client,
        &url,
        &redacted_url,
        range,
        range_hdr_override,
        max_bytes,
        validator,
        ctx.cfg.max_retries,
        ctx.limiter,
        ctx.metrics,
        overall_deadline,
        auth.fallback_error,
        |req, range_hdr, _| {
            Ok(apply_gcs_auth_headers(
                req,
                ctx.cfg,
                &canonical_uri,
                "",
                range_hdr,
                auth.bearer.as_deref(),
                auth.hmac_pair,
            ))
        },
    )
    .await
}

pub(crate) async fn fetch_gcs_object_capped_with_meta(
    ctx: &GcsRequestContext<'_>,
    bucket: &str,
    key: &str,
    max_bytes: usize,
) -> Result<crate::error::RangeResponse, IoError> {
    fetch_gcs_inner_with_header(ctx, bucket, key, None, None, Some(max_bytes), None).await
}

struct AzureSharedKeySignRequest<'a> {
    account: &'a str,
    /// Path prefix of a path-style endpoint (`/devstoreaccount1`), or `""`.
    path_prefix: &'a str,
    container: &'a str,
    blob: &'a str,
    range_hdr: &'a str,
    if_modified_since: &'a str,
    if_match: &'a str,
    if_none_match: &'a str,
    x_ms_date: &'a str,
    access_key_b64: &'a str,
}

/// Compute Azure Blob SharedKey `Authorization` header (`SharedKey {account}:{b64_hmac_sha256}`).
pub fn sign_azure_shared_key(
    account: &str,
    container: &str,
    blob: &str,
    range_hdr: &str,
    x_ms_date: &str,
    access_key_b64: &str,
) -> Option<String> {
    sign_azure_shared_key_with_conditionals(&AzureSharedKeySignRequest {
        account,
        path_prefix: "",
        container,
        blob,
        range_hdr,
        if_modified_since: "",
        if_match: "",
        if_none_match: "",
        x_ms_date,
        access_key_b64,
    })
}

fn sign_azure_shared_key_with_conditionals(req: &AzureSharedKeySignRequest<'_>) -> Option<String> {
    let AzureSharedKeySignRequest {
        account,
        path_prefix,
        container,
        blob,
        range_hdr,
        if_modified_since,
        if_match,
        if_none_match,
        x_ms_date,
        access_key_b64,
    } = *req;
    let key_bytes = STANDARD.decode(access_key_b64.trim()).ok()?;
    // CanonicalizedHeaders (sorted lowercase) + CanonicalizedResource
    let canonical_headers = format!("x-ms-date:{x_ms_date}\nx-ms-version:{AZURE_API_VERSION}\n");
    let canonical_resource = format!("/{account}{path_prefix}/{container}/{}", encode_path(blob));
    // Azure Blob SharedKey StringToSign (GET, empty Content-Length, conditional headers in slots 7..=9, Range in slot 11):
    // VERB\nContent-Encoding\nContent-Language\nContent-Length\nContent-MD5\nContent-Type\nDate\nIf-Modified-Since\nIf-Match\nIf-None-Match\nIf-Unmodified-Since\nRange\nCanonicalizedHeaders + CanonicalizedResource
    let string_to_sign = format!(
        "GET\n\n\n\n\n\n\n{if_modified_since}\n{if_match}\n{if_none_match}\n\n{range_hdr}\n{canonical_headers}{canonical_resource}"
    );
    let mut mac = HmacSha256::new_from_slice(&key_bytes).ok()?;
    mac.update(string_to_sign.as_bytes());
    let sig = STANDARD.encode(mac.finalize().into_bytes());
    Some(format!("SharedKey {account}:{sig}"))
}

/// Fetch a byte range `[start, end)` from Azure Blob Storage with AIMD concurrency control and retry.
#[doc(hidden)]
pub async fn fetch_azure_range(
    client: &reqwest::Client,
    target: &AzureTarget,
    cfg: &AzureConfig,
    start: u64,
    end: u64,
    metrics: &IoMetrics,
    limiter: &AimdLimiter,
) -> Result<Bytes, IoError> {
    let token_cache = AzureTokenCache::default();
    let ctx = AzureRequestContext {
        client,
        cfg,
        token_cache: &token_cache,
        metrics,
        limiter,
    };
    fetch_azure_range_with_cache(&ctx, target, start, end).await
}

/// Fetch a byte range `[start, end)` from Azure Blob Storage using a shared [`AzureRequestContext`].
pub async fn fetch_azure_range_with_cache(
    ctx: &AzureRequestContext<'_>,
    target: &AzureTarget,
    start: u64,
    end: u64,
) -> Result<Bytes, IoError> {
    fetch_azure_inner(ctx, target, Some((start, end)), None).await
}

/// Fetch a byte range `[start, end)` from Azure Blob Storage returning full
/// [`crate::error::RangeResponse`] metadata and enforcing optional `If-Match` / validator checks.
pub(crate) async fn fetch_azure_range_with_meta(
    ctx: &AzureRequestContext<'_>,
    target: &AzureTarget,
    start: u64,
    end: u64,
    validator: Option<&crate::error::RemoteValidator>,
) -> Result<crate::error::RangeResponse, IoError> {
    fetch_azure_inner_with_header(ctx, target, Some((start, end)), None, None, validator).await
}

/// Resolve the service base URL for `target`. The endpoint override (and the credentials that go
/// with it) is only valid for the configured account; a different account is an error rather than
/// silently reading the configured account's data.
fn azure_base_url(cfg: &AzureConfig, target: &AzureTarget) -> Result<String, IoError> {
    match &cfg.endpoint_override {
        Some(ep) => {
            if let Some(acct) = cfg.account.as_deref()
                && acct != target.account
            {
                return Err(IoError::InvalidUri(format!(
                    "Azure endpoint override is configured for account '{acct}' but the URI names account '{}'",
                    target.account
                )));
            }
            Ok(ep.clone())
        }
        None => Ok(format!("https://{}.blob.core.windows.net", target.account)),
    }
}

/// Path prefix of a path-style endpoint (e.g. `/devstoreaccount1` for Azurite), or `""`.
fn azure_endpoint_path_prefix(cfg: &AzureConfig) -> String {
    cfg.endpoint_override
        .as_deref()
        .and_then(|ep| reqwest::Url::parse(ep).ok())
        .map(|u| u.path().trim_end_matches('/').to_string())
        .unwrap_or_default()
}

fn build_azure_blob_urls(
    cfg: &AzureConfig,
    target: &AzureTarget,
) -> Result<(String, String), IoError> {
    let base = azure_base_url(cfg, target)?;
    let clean_url = format!(
        "{}/{}/{}",
        base,
        target.container,
        encode_path(&target.blob)
    );
    let mut url = clean_url.clone();
    if !cfg.no_sign
        && let Some(sas) = &cfg.sas_token
    {
        url.push('?');
        url.push_str(sas);
    }
    Ok((clean_url, url))
}

fn apply_azure_blob_auth_headers(
    mut req: reqwest::RequestBuilder,
    cfg: &AzureConfig,
    target: &AzureTarget,
    managed_bearer: Option<&str>,
    range_hdr: &str,
    (if_modified_since, if_match, if_none_match): (&str, &str, &str),
) -> Result<reqwest::RequestBuilder, IoError> {
    if !cfg.no_sign && cfg.sas_token.is_none() {
        if let Some(tok) = cfg.bearer_token.as_deref().or(managed_bearer) {
            req = req.header("Authorization", format!("Bearer {tok}"));
        } else if let Some(key) = &cfg.access_key {
            let date_hdr = format_rfc1123_now();
            req = req.header("x-ms-date", &date_hdr);
            let Some(auth) = sign_azure_shared_key_with_conditionals(&AzureSharedKeySignRequest {
                account: &target.account,
                path_prefix: &azure_endpoint_path_prefix(cfg),
                container: &target.container,
                blob: &target.blob,
                range_hdr,
                if_modified_since,
                if_match,
                if_none_match,
                x_ms_date: &date_hdr,
                access_key_b64: key,
            }) else {
                return Err(IoError::InvalidUri(
                    "invalid base64 AZURE_STORAGE_ACCESS_KEY".to_string(),
                ));
            };
            req = req.header("Authorization", auth);
        }
    }
    Ok(req)
}

/// Revalidate a cached Azure Blob Storage object via a 1-byte `Range: bytes=0-0` conditional
/// GET (`If-None-Match` or `If-Modified-Since`).
pub(crate) async fn revalidate_azure_object(
    ctx: &AzureRequestContext<'_>,
    target: &AzureTarget,
    validator: &crate::error::RemoteValidator,
) -> Result<bool, IoError> {
    if validator.etag.is_none() && validator.last_modified.is_none() {
        return Ok(false);
    }
    let (clean_url, url) = build_azure_blob_urls(ctx.cfg, target)?;
    let fetch_deadline = ctx.limiter.fetch_deadline();
    let overall_deadline = tokio::time::Instant::now() + fetch_deadline;
    let (managed_bearer, fallback_error) = resolve_with_deadline(
        overall_deadline,
        fetch_deadline,
        &clean_url,
        resolve_azure_managed_bearer(ctx.client, ctx.cfg, ctx.token_cache),
    )
    .await?;
    execute_cloud_revalidate(
        ctx.client,
        &url,
        &clean_url,
        validator,
        ctx.cfg.max_retries,
        ctx.limiter,
        ctx.metrics,
        overall_deadline,
        fallback_error,
        |req, if_none_match, if_modified_since| {
            apply_azure_blob_auth_headers(
                req.header("x-ms-version", AZURE_API_VERSION),
                ctx.cfg,
                target,
                managed_bearer.as_deref(),
                "bytes=0-0",
                (if_modified_since, "", if_none_match),
            )
        },
    )
    .await
}

/// Fetch a suffix byte range (`Range: bytes=-{suffix_bytes}`) from Azure Blob Storage and return
/// `(tail_bytes, total_size)` when `Content-Range` includes the blob length.
pub async fn fetch_azure_suffix_with_size(
    client: &reqwest::Client,
    target: &AzureTarget,
    cfg: &AzureConfig,
    suffix_bytes: u64,
    metrics: &IoMetrics,
    limiter: &AimdLimiter,
) -> Result<(Bytes, Option<u64>), IoError> {
    let token_cache = AzureTokenCache::default();
    fetch_azure_suffix_with_size_with_cache(
        client,
        target,
        cfg,
        &token_cache,
        suffix_bytes,
        metrics,
        limiter,
    )
    .await
}

pub(crate) async fn fetch_azure_suffix_with_meta(
    ctx: &AzureRequestContext<'_>,
    target: &AzureTarget,
    suffix_bytes: u64,
) -> Result<crate::error::RangeResponse, IoError> {
    fetch_suffix_with_meta(suffix_bytes, |range_hdr, max_bytes| async move {
        fetch_azure_inner_with_header(ctx, target, None, Some(&range_hdr), max_bytes, None).await
    })
    .await
}

pub async fn fetch_azure_suffix_with_meta_with_cache(
    client: &reqwest::Client,
    target: &AzureTarget,
    cfg: &AzureConfig,
    token_cache: &AzureTokenCache,
    suffix_bytes: u64,
    metrics: &IoMetrics,
    limiter: &AimdLimiter,
) -> Result<crate::error::RangeResponse, IoError> {
    let ctx = AzureRequestContext {
        client,
        cfg,
        token_cache,
        metrics,
        limiter,
    };
    fetch_azure_suffix_with_meta(&ctx, target, suffix_bytes).await
}

pub async fn fetch_azure_suffix_with_size_with_cache(
    client: &reqwest::Client,
    target: &AzureTarget,
    cfg: &AzureConfig,
    token_cache: &AzureTokenCache,
    suffix_bytes: u64,
    metrics: &IoMetrics,
    limiter: &AimdLimiter,
) -> Result<(Bytes, Option<u64>), IoError> {
    let rr = fetch_azure_suffix_with_meta_with_cache(
        client,
        target,
        cfg,
        token_cache,
        suffix_bytes,
        metrics,
        limiter,
    )
    .await?;
    Ok((rr.bytes, rr.total_size))
}

/// Fetch `[0, 1)` from Azure Blob Storage to obtain total blob size from `Content-Range`.
pub async fn fetch_azure_size(
    client: &reqwest::Client,
    target: &AzureTarget,
    cfg: &AzureConfig,
    metrics: &IoMetrics,
    limiter: &AimdLimiter,
) -> Result<Option<u64>, IoError> {
    let token_cache = AzureTokenCache::default();
    fetch_azure_size_with_cache(client, target, cfg, &token_cache, metrics, limiter).await
}

pub(crate) async fn fetch_azure_size_ctx(
    ctx: &AzureRequestContext<'_>,
    target: &AzureTarget,
) -> Result<Option<u64>, IoError> {
    map_size_probe(
        fetch_azure_inner_with_header(ctx, target, Some((0, 1)), None, Some(1), None).await,
    )
}

pub async fn fetch_azure_size_with_cache(
    client: &reqwest::Client,
    target: &AzureTarget,
    cfg: &AzureConfig,
    token_cache: &AzureTokenCache,
    metrics: &IoMetrics,
    limiter: &AimdLimiter,
) -> Result<Option<u64>, IoError> {
    let ctx = AzureRequestContext {
        client,
        cfg,
        token_cache,
        metrics,
        limiter,
    };
    fetch_azure_size_ctx(&ctx, target).await
}

/// Fetch a full object from Azure Blob Storage with AIMD concurrency control, retry, and a hard byte cap.
#[doc(hidden)]
pub async fn fetch_azure_object_capped(
    client: &reqwest::Client,
    target: &AzureTarget,
    cfg: &AzureConfig,
    max_bytes: usize,
    metrics: &IoMetrics,
    limiter: &AimdLimiter,
) -> Result<Bytes, IoError> {
    let token_cache = AzureTokenCache::default();
    fetch_azure_object_capped_with_cache(
        client,
        target,
        cfg,
        &token_cache,
        max_bytes,
        metrics,
        limiter,
    )
    .await
}

pub async fn fetch_azure_object_capped_with_cache(
    client: &reqwest::Client,
    target: &AzureTarget,
    cfg: &AzureConfig,
    token_cache: &AzureTokenCache,
    max_bytes: usize,
    metrics: &IoMetrics,
    limiter: &AimdLimiter,
) -> Result<Bytes, IoError> {
    let ctx = AzureRequestContext {
        client,
        cfg,
        token_cache,
        metrics,
        limiter,
    };
    fetch_azure_inner(&ctx, target, None, Some(max_bytes)).await
}

async fn fetch_azure_inner(
    ctx: &AzureRequestContext<'_>,
    target: &AzureTarget,
    range: Option<(u64, u64)>,
    max_bytes: Option<usize>,
) -> Result<Bytes, IoError> {
    Ok(
        fetch_azure_inner_with_header(ctx, target, range, None, max_bytes, None)
            .await?
            .bytes,
    )
}

pub(crate) async fn fetch_azure_object_capped_with_meta(
    ctx: &AzureRequestContext<'_>,
    target: &AzureTarget,
    max_bytes: usize,
) -> Result<crate::error::RangeResponse, IoError> {
    fetch_azure_inner_with_header(ctx, target, None, None, Some(max_bytes), None).await
}

async fn fetch_azure_inner_with_header(
    ctx: &AzureRequestContext<'_>,
    target: &AzureTarget,
    range: Option<(u64, u64)>,
    range_hdr_override: Option<&str>,
    max_bytes: Option<usize>,
    validator: Option<&crate::error::RemoteValidator>,
) -> Result<crate::error::RangeResponse, IoError> {
    let (clean_url, url) = build_azure_blob_urls(ctx.cfg, target)?;
    let fetch_deadline = ctx.limiter.fetch_deadline();
    let overall_deadline = tokio::time::Instant::now() + fetch_deadline;
    let (managed_bearer, fallback_error) = resolve_with_deadline(
        overall_deadline,
        fetch_deadline,
        &clean_url,
        resolve_azure_managed_bearer(ctx.client, ctx.cfg, ctx.token_cache),
    )
    .await?;
    execute_cloud_get(
        ctx.client,
        &url,
        &clean_url,
        range,
        range_hdr_override,
        max_bytes,
        validator,
        ctx.cfg.max_retries,
        ctx.limiter,
        ctx.metrics,
        overall_deadline,
        fallback_error,
        |req, range_hdr, strong_etag| {
            apply_azure_blob_auth_headers(
                req.header("x-ms-version", AZURE_API_VERSION),
                ctx.cfg,
                target,
                managed_bearer.as_deref(),
                range_hdr.unwrap_or(""),
                ("", strong_etag.unwrap_or(""), ""),
            )
        },
    )
    .await
}

fn format_rfc1123_now() -> String {
    let now = time::OffsetDateTime::now_utc();
    let fmt = time::format_description::well_known::Rfc2822;
    // RFC2822 ends with "+0000"; Azure x-ms-date prefers "GMT".
    now.format(&fmt)
        .unwrap_or_else(|_| "Thu, 01 Jan 1970 00:00:00 GMT".to_string())
        .replace("+0000", "GMT")
}

/// Non-empty `access_token` from a token-endpoint JSON body, else a `parse`-stage error.
fn require_access_token(
    text: &str,
    provider: &'static str,
    detail: &'static str,
) -> Result<String, CredentialError> {
    extract_json_str(text, "access_token")
        .filter(|s| !s.is_empty())
        .ok_or_else(|| CredentialError::new(provider, "parse", detail))
}

/// Top-level keys only. Accepts string values only. Ignores a leading BOM. Invalid JSON returns `None`.
fn extract_json_str(json: &str, key: &str) -> Option<String> {
    let json = json.strip_prefix('\u{feff}').unwrap_or(json);
    let value = serde_json::from_str::<serde_json::Value>(json).ok()?;
    value.as_object()?.get(key)?.as_str().map(str::to_owned)
}

/// Top-level keys only. Accepts unsigned integers or all-digit strings. Ignores a leading BOM. Invalid JSON returns `None`.
fn extract_json_u64(json: &str, key: &str) -> Option<u64> {
    let json = json.strip_prefix('\u{feff}').unwrap_or(json);
    let value = serde_json::from_str::<serde_json::Value>(json).ok()?;
    match value.as_object()?.get(key)? {
        serde_json::Value::Number(number) => number.as_u64(),
        serde_json::Value::String(digits) if digits.bytes().all(|byte| byte.is_ascii_digit()) => {
            digits.parse().ok()
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests;
