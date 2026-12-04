use std::time::{Duration, Instant};

use base64::Engine as _;
use base64::engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD};
use bytes::Bytes;
use cogzilla_raster::text::{
    percent_encode_component as encode_query_value, percent_encode_path as encode_path,
};
use hmac::{Hmac, Mac};
use parking_lot::Mutex;
use sha2::Sha256;

use crate::error::{IoError, IoMetrics};
pub use crate::retry::read_response_capped;
use crate::limiter::AimdLimiter;
use crate::s3::{CredentialError, attach_credential_diagnostic, format_reqwest_error};

type HmacSha256 = Hmac<Sha256>;

const AZURE_API_VERSION: &str = "2020-10-02";

/// Validate a GCS bucket name (3..=63 chars, `[a-z0-9._-]`, alphanumeric ends, no `..`).
fn is_valid_gcs_bucket(bucket: &str) -> bool {
    let bytes = bucket.as_bytes();
    (3..=63).contains(&bytes.len())
        && bytes[0].is_ascii_alphanumeric()
        && bytes[bytes.len() - 1].is_ascii_alphanumeric()
        && bytes
            .iter()
            .all(|&b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'.' | b'-' | b'_'))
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
    if !is_valid_azure_account(first)
        || !is_valid_azure_container(container)
        || blob.is_empty()
    {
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
        let suffix = self.endpoint_suffix.as_deref().unwrap_or("core.windows.net");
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
            format!("GOOGLE_APPLICATION_CREDENTIALS file {path} is {}", err.detail),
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
    let body = format!(
        "grant_type=urn%3Aietf%3Aparams%3Aoauth%3Agrant-type%3Ajwt-bearer&assertion={jwt}"
    );
    let resp = client
        .post(&sa.token_uri)
        .header("Content-Type", "application/x-www-form-urlencoded")
        .timeout(Duration::from_secs(5))
        .body(body)
        .send()
        .await
        .map_err(|e| CredentialError::new("gcs-sa", "request", format_reqwest_error(e)))?;
    if !resp.status().is_success() {
        return Err(CredentialError::new(
            "gcs-sa",
            "status",
            format!("OAuth2 token endpoint returned HTTP {}", resp.status().as_u16()),
        ));
    }
    let text = resp
        .text()
        .await
        .map_err(|e| CredentialError::new("gcs-sa", "body", format_reqwest_error(e)))?;
    let tok = extract_json_str(&text, "access_token")
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            CredentialError::new(
                "gcs-sa",
                "parse",
                "malformed OAuth2 JSON response (missing access_token)",
            )
        })?;
    let ttl = extract_json_u64(&text, "expires_in").unwrap_or(3600);
    Ok((tok, ttl))
}

/// Short per-store backoff after a failed cloud metadata/credential lookup so transient timeouts
/// recover quickly without hammering metadata endpoints in a tight burst loop.
const CREDENTIAL_UNAVAILABLE_BACKOFF: Duration = Duration::from_secs(5);

enum CachedToken {
    Token(String, Instant),
    /// Negative-cache failed metadata/SA probes so non-cloud hosts don't serialize
    /// every public range request behind a metadata timeout.
    Unavailable {
        retry_after: Instant,
        last_error: Option<CredentialError>,
    },
}

enum TokenResolution {
    Token(String),
    Anonymous(Option<CredentialError>),
}

#[derive(Default)]
struct SingleflightTokenCache {
    cached: Mutex<Option<CachedToken>>,
    refresh_lock: tokio::sync::Mutex<()>,
}

impl SingleflightTokenCache {
    fn last_error(&self) -> Option<CredentialError> {
        let lock = self.cached.lock();
        match lock.as_ref() {
            Some(CachedToken::Unavailable { last_error, .. }) => last_error.clone(),
            _ => None,
        }
    }

    fn check_cached(&self) -> Option<TokenResolution> {
        let lock = self.cached.lock();
        match lock.as_ref() {
            Some(CachedToken::Token(tok, exp))
                if Instant::now() + Duration::from_secs(60) < *exp =>
            {
                Some(TokenResolution::Token(tok.clone()))
            }
            Some(CachedToken::Unavailable {
                retry_after,
                last_error,
            }) if Instant::now() < *retry_after => {
                Some(TokenResolution::Anonymous(last_error.clone()))
            }
            _ => None,
        }
    }

    async fn get_or_refresh<F, Fut>(&self, provider_label: &str, fetch: F) -> TokenResolution
    where
        F: FnOnce() -> Fut,
        Fut: std::future::Future<Output = Result<Option<(String, u64)>, CredentialError>>,
    {
        if let Some(hit) = self.check_cached() {
            return hit;
        }
        let _refresh_guard = self.refresh_lock.lock().await;
        if let Some(hit) = self.check_cached() {
            return hit;
        }
        match fetch().await {
            Ok(Some((tok, ttl))) => {
                let exp = Instant::now() + Duration::from_secs(ttl);
                *self.cached.lock() = Some(CachedToken::Token(tok.clone(), exp));
                TokenResolution::Token(tok)
            }
            Ok(None) => {
                *self.cached.lock() = Some(CachedToken::Unavailable {
                    retry_after: Instant::now() + CREDENTIAL_UNAVAILABLE_BACKOFF,
                    last_error: None,
                });
                TokenResolution::Anonymous(None)
            }
            Err(err) => {
                eprintln!(
                    "cogzilla-io: warning: {provider_label} token lookup failed ({err}); backing off for {}s",
                    CREDENTIAL_UNAVAILABLE_BACKOFF.as_secs()
                );
                *self.cached.lock() = Some(CachedToken::Unavailable {
                    retry_after: Instant::now() + CREDENTIAL_UNAVAILABLE_BACKOFF,
                    last_error: Some(err.clone()),
                });
                TokenResolution::Anonymous(Some(err))
            }
        }
    }
}

async fn fetch_gcs_metadata_token(client: &reqwest::Client) -> Result<(String, u64), CredentialError> {
    let resp = client
        .get("http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token")
        .header("Metadata-Flavor", "Google")
        .timeout(Duration::from_secs(2))
        .send()
        .await
        .map_err(|e| CredentialError::new("gcs-metadata", "request", format_reqwest_error(e)))?;
    if !resp.status().is_success() {
        return Err(CredentialError::new(
            "gcs-metadata",
            "status",
            format!("GCE metadata server returned HTTP {}", resp.status().as_u16()),
        ));
    }
    let text = resp
        .text()
        .await
        .map_err(|e| CredentialError::new("gcs-metadata", "body", format_reqwest_error(e)))?;
    let tok = extract_json_str(&text, "access_token")
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            CredentialError::new(
                "gcs-metadata",
                "parse",
                "malformed GCE metadata JSON response (missing access_token)",
            )
        })?;
    let ttl = extract_json_u64(&text, "expires_in").unwrap_or(300);
    Ok((tok, ttl))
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
            .get_or_refresh("GCS bearer", || async {
                let mut last_error: Option<CredentialError> = None;

                // 1. GOOGLE_APPLICATION_CREDENTIALS service-account JSON key exchange
                if let Ok(path) = std::env::var("GOOGLE_APPLICATION_CREDENTIALS")
                    && !path.trim().is_empty()
                {
                    match read_gcs_service_account_file(path.trim()) {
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
    let resp = req
        .send()
        .await
        .map_err(|e| CredentialError::new(provider, "request", format_reqwest_error(e)))?;
    if !resp.status().is_success() {
        return Err(CredentialError::new(
            provider,
            "status",
            format!("Azure token endpoint returned HTTP {}", resp.status().as_u16()),
        ));
    }
    let text = resp
        .text()
        .await
        .map_err(|e| CredentialError::new(provider, "body", format_reqwest_error(e)))?;
    let tok = extract_json_str(&text, "access_token")
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            CredentialError::new(
                provider,
                "parse",
                "malformed Azure token JSON response (missing access_token)",
            )
        })?;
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
    Ok((tok, ttl))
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
            .get_or_refresh("Azure Managed Identity", || async {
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
                } else if let (Ok(ep), Ok(sec)) = (
                    std::env::var("MSI_ENDPOINT"),
                    std::env::var("MSI_SECRET"),
                ) && !ep.trim().is_empty()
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
            .field("has_hmac_creds", &(self.hmac_access_key.is_some() && self.hmac_secret_key.is_some()))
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
    let (scheme, after_scheme) = endpoint
        .split_once("://")
        .unwrap_or(("https", endpoint));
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
    let ResolvedGcsAuth {
        bearer,
        hmac_pair,
        fallback_error,
    } = resolve_gcs_auth(client, cfg, token_cache).await;
    let redacted = crate::error::redact_http_url(&url);
    let body = crate::retry::execute_get_bytes_with_retry(
        || {
            let mut req = client.get(&url);
            if let Some(tok) = &bearer {
                req = req.header("Authorization", format!("Bearer {tok}"));
            } else if let Some((ak, sk)) = hmac_pair {
                let (norm_host, full_canonical) =
                    normalize_gcs_hmac_endpoint(&cfg.endpoint, &canonical_uri);
                for (k, v) in crate::s3::sign_s3_get_with_query(&crate::s3::S3SignRequest {
                    access_key: ak,
                    secret_key: sk,
                    session_token: None,
                    region: "auto",
                    host: &norm_host,
                    canonical_uri: &full_canonical,
                    canonical_query: &query,
                    range_header: None,
                    requester_pays: false,
                }) {
                    req = req.header(k, v);
                }
            }
            if hmac_pair.is_none()
                && let Some(proj) = &cfg.user_project
            {
                req = req.header("x-goog-user-project", proj);
            }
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
    list_azure_prefix_with_cache(client, target, cfg, &token_cache, max_keys, metrics, limiter)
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
    let base = cfg
        .endpoint_override
        .clone()
        .unwrap_or_else(|| format!("https://{}.blob.core.windows.net", target.account));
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
    let (managed_bearer, fallback_error) =
        resolve_azure_managed_bearer(client, cfg, token_cache).await;
    let body = crate::retry::execute_get_bytes_with_retry(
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
                        "/{}/{}\ncomp:list{marker_resource}\nmaxresults:{capped}\nprefix:{}\nrestype:container",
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
    )
    .await
    .map_err(|err| attach_credential_diagnostic(err, fallback_error))?;
    crate::xml::azure_listing_page(&body)
}

/// Fetch a byte range `[start, end)` from Google Cloud Storage with AIMD concurrency control and retry.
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

/// Revalidate a cached Google Cloud Storage object via a 1-byte `Range: bytes=0-0` conditional
/// GET (`If-None-Match` or `If-Modified-Since`).
pub(crate) async fn revalidate_gcs_object(
    ctx: &GcsRequestContext<'_>,
    bucket: &str,
    key: &str,
    validator: &crate::error::RemoteValidator,
) -> Result<bool, IoError> {
    let GcsRequestContext {
        client,
        cfg,
        token_cache,
        metrics,
        limiter,
    } = *ctx;
    if validator.etag.is_none() && validator.last_modified.is_none() {
        return Ok(false);
    }
    let canonical_uri = format!("/{}/{}", bucket, encode_path(key));
    let url = format!("{}{}", cfg.endpoint, canonical_uri);
    let ResolvedGcsAuth {
        bearer,
        hmac_pair,
        fallback_error,
    } = resolve_gcs_auth(client, cfg, token_cache).await;
    let redacted_url = crate::error::redact_http_url(&url);

    crate::retry::execute_revalidate_with_retry(
        || {
            let mut req = client.get(&url).header("Range", "bytes=0-0");
            if let Some(ref etag) = validator.etag {
                req = req.header("If-None-Match", etag);
            } else if let Some(ref lm) = validator.last_modified {
                req = req.header("If-Modified-Since", lm);
            }
            if let Some(tok) = &bearer {
                req = req.header("Authorization", format!("Bearer {tok}"));
            } else if let Some((ak, sk)) = hmac_pair {
                let (norm_host, full_canonical) =
                    normalize_gcs_hmac_endpoint(&cfg.endpoint, &canonical_uri);
                let sig_headers = crate::s3::sign_s3_get(&crate::s3::S3SignRequest {
                    access_key: ak,
                    secret_key: sk,
                    session_token: None,
                    region: "auto",
                    host: &norm_host,
                    canonical_uri: &full_canonical,
                    canonical_query: "",
                    range_header: Some("bytes=0-0"),
                    requester_pays: false,
                });
                for (k, v) in sig_headers {
                    req = req.header(k, v);
                }
            }
            if hmac_pair.is_none()
                && let Some(proj) = &cfg.user_project
            {
                req = req.header("x-goog-user-project", proj);
            }
            Ok((req, redacted_url.clone()))
        },
        validator,
        cfg.max_retries,
        limiter,
        metrics,
    )
    .await
    .map_err(|err| attach_credential_diagnostic(err, fallback_error))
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
pub async fn fetch_gcs_object_capped(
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
    let GcsRequestContext {
        client,
        cfg,
        token_cache,
        metrics,
        limiter,
    } = *ctx;
    let canonical_uri = format!("/{}/{}", bucket, encode_path(key));
    let url = format!("{}{}", cfg.endpoint, canonical_uri);
    let range_hdr = range_hdr_override
        .map(str::to_string)
        .or_else(|| range.map(|(start, end)| format!("bytes={start}-{}", end.saturating_sub(1))));
    let strong_etag = validator
        .and_then(|v| v.etag.as_deref())
        .filter(|e| !e.trim_start().starts_with("W/"));
    let ResolvedGcsAuth {
        bearer,
        hmac_pair,
        fallback_error,
    } = resolve_gcs_auth(client, cfg, token_cache).await;

    let redacted_url = crate::error::redact_http_url(&url);
    let shape_override = range_hdr_override
        .map(|r| crate::range_classify::parse_range_header_shape(Some(r)));
    crate::retry::execute_get_with_shape_and_retry(
        || {
            let mut req = client.get(&url);
            if let Some(rh) = &range_hdr {
                req = req.header("Range", rh);
            }
            if let Some(etag) = strong_etag {
                req = req.header("If-Match", etag);
            }
            if let Some(tok) = &bearer {
                req = req.header("Authorization", format!("Bearer {tok}"));
            } else if let Some((ak, sk)) = hmac_pair {
                let (norm_host, full_canonical) =
                    normalize_gcs_hmac_endpoint(&cfg.endpoint, &canonical_uri);
                let sig_headers = crate::s3::sign_s3_get(&crate::s3::S3SignRequest {
                    access_key: ak,
                    secret_key: sk,
                    session_token: None,
                    region: "auto",
                    host: &norm_host,
                    canonical_uri: &full_canonical,
                    canonical_query: "",
                    range_header: range_hdr.as_deref(),
                    requester_pays: false,
                });
                for (k, v) in sig_headers {
                    req = req.header(k, v);
                }
            }
            // GCS XML API forbids mixing `x-amz-*` (HMAC SigV4) with `x-goog-*` headers.
            if hmac_pair.is_none()
                && let Some(proj) = &cfg.user_project
            {
                req = req.header("x-goog-user-project", proj);
            }
            Ok((req, redacted_url.clone()))
        },
        crate::retry::FetchSpec {
            range,
            max_bytes,
            validator,
            max_retries: cfg.max_retries,
        },
        shape_override,
        limiter,
        metrics,
    )
    .await
    .map_err(|err| attach_credential_diagnostic(err, fallback_error))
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
    let canonical_resource = format!("/{account}/{container}/{}", encode_path(blob));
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
    let AzureRequestContext {
        client,
        cfg,
        token_cache,
        metrics,
        limiter,
    } = *ctx;
    let base = cfg
        .endpoint_override
        .clone()
        .unwrap_or_else(|| format!("https://{}.blob.core.windows.net", target.account));
    let clean_url = format!("{}/{}/{}", base, target.container, encode_path(&target.blob));
    let mut url = clean_url.clone();
    if !cfg.no_sign
        && let Some(sas) = &cfg.sas_token
    {
        url.push('?');
        url.push_str(sas);
    }
    let (managed_bearer, fallback_error) =
        resolve_azure_managed_bearer(client, cfg, token_cache).await;
    let (if_none_match, if_modified_since) = if let Some(ref etag) = validator.etag {
        (etag.as_str(), "")
    } else if let Some(ref lm) = validator.last_modified {
        ("", lm.as_str())
    } else {
        ("", "")
    };

    crate::retry::execute_revalidate_with_retry(
        || {
            let mut req = client
                .get(&url)
                .header("x-ms-version", AZURE_API_VERSION)
                .header("Range", "bytes=0-0");
            if !if_none_match.is_empty() {
                req = req.header("If-None-Match", if_none_match);
            } else if !if_modified_since.is_empty() {
                req = req.header("If-Modified-Since", if_modified_since);
            }

            if !cfg.no_sign && cfg.sas_token.is_none() {
                if let Some(tok) = cfg.bearer_token.as_deref().or(managed_bearer.as_deref()) {
                    req = req.header("Authorization", format!("Bearer {tok}"));
                } else if let Some(key) = &cfg.access_key {
                    let date_hdr = format_rfc1123_now();
                    req = req.header("x-ms-date", &date_hdr);
                    let Some(auth) =
                        sign_azure_shared_key_with_conditionals(&AzureSharedKeySignRequest {
                            account: &target.account,
                            container: &target.container,
                            blob: &target.blob,
                            range_hdr: "bytes=0-0",
                            if_modified_since,
                            if_match: "",
                            if_none_match,
                            x_ms_date: &date_hdr,
                            access_key_b64: key,
                        })
                    else {
                        return Err(IoError::InvalidUri(
                            "invalid base64 AZURE_STORAGE_ACCESS_KEY".to_string(),
                        ));
                    };
                    req = req.header("Authorization", auth);
                }
            }
            Ok((req, clean_url.clone()))
        },
        validator,
        cfg.max_retries,
        limiter,
        metrics,
    )
    .await
    .map_err(|err| attach_credential_diagnostic(err, fallback_error))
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
    fetch_suffix_with_meta(suffix_bytes, |range_hdr, max_bytes| async move {
        fetch_azure_inner_with_header(&ctx, target, None, Some(&range_hdr), max_bytes, None).await
    })
    .await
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
    map_size_probe(
        fetch_azure_inner_with_header(&ctx, target, Some((0, 1)), None, Some(1), None).await,
    )
}

/// Fetch a full object from Azure Blob Storage with AIMD concurrency control, retry, and a hard byte cap.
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
    let AzureRequestContext {
        client,
        cfg,
        token_cache,
        metrics,
        limiter,
    } = *ctx;
    let base = cfg
        .endpoint_override
        .clone()
        .unwrap_or_else(|| format!("https://{}.blob.core.windows.net", target.account));
    let clean_url = format!("{}/{}/{}", base, target.container, encode_path(&target.blob));
    let mut url = clean_url.clone();
    if !cfg.no_sign
        && let Some(sas) = &cfg.sas_token {
            url.push('?');
            url.push_str(sas);
        }
    let range_hdr = range_hdr_override
        .map(str::to_string)
        .or_else(|| range.map(|(start, end)| format!("bytes={start}-{}", end.saturating_sub(1))));
    let strong_etag = validator
        .and_then(|v| v.etag.as_deref())
        .filter(|e| !e.trim_start().starts_with("W/"));
    let (managed_bearer, fallback_error) =
        resolve_azure_managed_bearer(client, cfg, token_cache).await;

    let shape_override = range_hdr_override
        .map(|r| crate::range_classify::parse_range_header_shape(Some(r)));
    crate::retry::execute_get_with_shape_and_retry(
        || {
            let mut req = client.get(&url).header("x-ms-version", AZURE_API_VERSION);
            if let Some(rh) = &range_hdr {
                req = req.header("Range", rh);
            }
            if let Some(etag) = strong_etag {
                req = req.header("If-Match", etag);
            }

            if !cfg.no_sign && cfg.sas_token.is_none() {
                if let Some(tok) = cfg.bearer_token.as_deref().or(managed_bearer.as_deref()) {
                    req = req.header("Authorization", format!("Bearer {tok}"));
                } else if let Some(key) = &cfg.access_key {
                    let date_hdr = format_rfc1123_now();
                    req = req.header("x-ms-date", &date_hdr);
                    let Some(auth) =
                        sign_azure_shared_key_with_conditionals(&AzureSharedKeySignRequest {
                            account: &target.account,
                            container: &target.container,
                            blob: &target.blob,
                            range_hdr: range_hdr.as_deref().unwrap_or(""),
                            if_modified_since: "",
                            if_match: strong_etag.unwrap_or(""),
                            if_none_match: "",
                            x_ms_date: &date_hdr,
                            access_key_b64: key,
                        })
                    else {
                        return Err(IoError::InvalidUri(
                            "invalid base64 AZURE_STORAGE_ACCESS_KEY".to_string(),
                        ));
                    };
                    req = req.header("Authorization", auth);
                }
            }
            Ok((req, clean_url.clone()))
        },
        crate::retry::FetchSpec {
            range,
            max_bytes,
            validator,
            max_retries: cfg.max_retries,
        },
        shape_override,
        limiter,
        metrics,
    )
    .await
    .map_err(|err| attach_credential_diagnostic(err, fallback_error))
}

fn format_rfc1123_now() -> String {
    let now = time::OffsetDateTime::now_utc();
    let fmt = time::format_description::well_known::Rfc2822;
    // RFC2822 ends with "+0000"; Azure x-ms-date prefers "GMT".
    now.format(&fmt)
        .unwrap_or_else(|_| "Thu, 01 Jan 1970 00:00:00 GMT".to_string())
        .replace("+0000", "GMT")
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
mod tests {
    use super::*;
    use std::sync::atomic::Ordering;
    use http_body_util::Full;
    use hyper::service::service_fn;
    use hyper::{Request, Response, StatusCode};
    use hyper_util::rt::{TokioExecutor, TokioIo};
    use hyper_util::server::conn::auto::Builder as ServerBuilder;
    use std::convert::Infallible;
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;
    use tokio::net::TcpListener;

    #[test]
    fn parses_gcs_and_azure_uris() {
        assert_eq!(parse_gcs_uri("gs://my-bkt/a/b.tif"), Some(("my-bkt", "a/b.tif")));
        assert_eq!(parse_gcs_uri("/vsigs/my-bkt/a/b.tif"), Some(("my-bkt", "a/b.tif")));
        assert_eq!(parse_gcs_uri("s3://my-bkt/a.tif"), None);

        let az1 = parse_azure_uri("az://cont/dir/cog.tif", Some("myacct")).unwrap();
        assert_eq!(az1.account, "myacct");
        assert_eq!(az1.container, "cont");
        assert_eq!(az1.blob, "dir/cog.tif");

        let az2 = parse_azure_uri(
            "abfss://sentinel2@pcdata.dfs.core.windows.net/tiles/TCI.tif",
            None,
        )
        .unwrap();
        assert_eq!(az2.account, "pcdata");
        assert_eq!(az2.container, "sentinel2");
        assert_eq!(az2.blob, "tiles/TCI.tif");

        // Verify base64 round-trip and SharedKey signing
        let key = STANDARD.encode(b"0123456789abcdef0123456789abcdef");
        let auth = sign_azure_shared_key(
            "myacct",
            "cont",
            "cog.tif",
            "bytes=0-15",
            "Thu, 01 Jan 1970 00:00:00 GMT",
            &key,
        )
        .unwrap();
        assert!(auth.starts_with("SharedKey myacct:"));
        // Non-canonical / malformed base64 keys must be rejected cleanly
        assert!(sign_azure_shared_key(
            "myacct",
            "cont",
            "cog.tif",
            "bytes=0-15",
            "Thu, 01 Jan 1970 00:00:00 GMT",
            "not*valid*base64!",
        )
        .is_none());
        assert!(sign_azure_shared_key(
            "myacct",
            "cont",
            "cog.tif",
            "bytes=0-15",
            "Thu, 01 Jan 1970 00:00:00 GMT",
            "AAAAA",
        )
        .is_none());
    }

    #[tokio::test]
    async fn gcs_and_azure_range_fetches_retry_503_and_send_auth_headers() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let gcs_attempts = Arc::new(AtomicUsize::new(0));
        let gcs_att_srv = gcs_attempts.clone();

        tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
                let io = TokioIo::new(stream);
                let att = gcs_att_srv.clone();
                tokio::spawn(async move {
                    let svc = service_fn(move |req: Request<hyper::body::Incoming>| {
                        let att = att.clone();
                        async move {
                            let path = req.uri().path().to_string();
                            let query = req.uri().query().unwrap_or("").to_string();
                            let range = req
                                .headers()
                                .get("range")
                                .and_then(|v| v.to_str().ok())
                                .unwrap_or("");
                            assert_eq!(range, "bytes=0-7");

                            if path == "/gcs-bkt/scene.tif" {
                                let auth = req
                                    .headers()
                                    .get("authorization")
                                    .and_then(|v| v.to_str().ok())
                                    .unwrap_or("");
                                assert_eq!(auth, "Bearer gcs-secret-token");
                                let proj = req
                                    .headers()
                                    .get("x-goog-user-project")
                                    .and_then(|v| v.to_str().ok())
                                    .unwrap_or("");
                                assert_eq!(proj, "my-gcp-proj");
                                if att.fetch_add(1, Ordering::SeqCst) == 0 {
                                    let mut r = Response::new(Full::new(Bytes::from_static(b"slow")));
                                    *r.status_mut() = StatusCode::SERVICE_UNAVAILABLE;
                                    r.headers_mut().insert(
                                        hyper::header::RETRY_AFTER,
                                        hyper::header::HeaderValue::from_static("0"),
                                    );
                                    return Ok::<_, Infallible>(r);
                                }
                                let mut r = Response::new(Full::new(Bytes::from_static(b"GCS_DATA")));
                                *r.status_mut() = StatusCode::PARTIAL_CONTENT;
                                return Ok(r);
                            }

                            if path == "/az-cont/scene.tif" {
                                assert_eq!(query, "sv=2020-10-02&sig=test");
                                assert_eq!(
                                    req.headers()
                                        .get("x-ms-version")
                                        .and_then(|v| v.to_str().ok()),
                                    Some(AZURE_API_VERSION)
                                );
                                let mut r = Response::new(Full::new(Bytes::from_static(b"AZR_DATA")));
                                *r.status_mut() = StatusCode::PARTIAL_CONTENT;
                                return Ok(r);
                            }

                            let mut r = Response::new(Full::new(Bytes::new()));
                            *r.status_mut() = StatusCode::NOT_FOUND;
                            Ok(r)
                        }
                    });
                    let _ = ServerBuilder::new(TokioExecutor::new())
                        .serve_connection(io, svc)
                        .await;
                });
            }
        });

        let client = reqwest::Client::new();
        let metrics = IoMetrics::default();
        let limiter = AimdLimiter::new(16, 4);

        let gcs_cfg = GcsConfig {
            endpoint: format!("http://{addr}"),
            no_sign: false,
            bearer_token: Some("gcs-secret-token".into()),
            hmac_access_key: None,
            hmac_secret_key: None,
            user_project: Some("my-gcp-proj".into()),
            max_retries: 2,
        };
        let gcs_bytes = fetch_gcs_range(
            &GcsRequestContext {
                client: &client,
                cfg: &gcs_cfg,
                token_cache: &GcsTokenCache::default(),
                metrics: &metrics,
                limiter: &limiter,
            },
            "gcs-bkt",
            "scene.tif",
            0,
            8,
        )
        .await
        .unwrap();
        assert_eq!(gcs_bytes.as_ref(), b"GCS_DATA");
        assert_eq!(gcs_attempts.load(Ordering::SeqCst), 2);
        assert_eq!(limiter.throttle_events(), 1);

        let az_cfg = AzureConfig {
            endpoint_override: Some(format!("http://{addr}")),
            no_sign: false,
            sas_token: Some("sv=2020-10-02&sig=test".into()),
            bearer_token: None,
            access_key: None,
            max_retries: 1,
        };
        let az_target = AzureTarget {
            account: "pcdata".into(),
            container: "az-cont".into(),
            blob: "scene.tif".into(),
        };
        let az_bytes = fetch_azure_range(&client, &az_target, &az_cfg, 0, 8, &metrics, &limiter)
            .await
            .unwrap();
        assert_eq!(az_bytes.as_ref(), b"AZR_DATA");
    }

    #[test]
    fn parse_gcs_and_azure_uri_reject_ssrf_and_invalid_names() {
        assert_eq!(parse_gcs_uri("gs://gcp-public-data-landsat/a.tif"), Some(("gcp-public-data-landsat", "a.tif")));
        for bad in [
            "gs://attacker.example?/k",
            "gs://bucket#frag/k",
            "gs://bad..bucket/k",
            "gs://UPPERCASE/k",
            "gs://ab/k",
        ] {
            assert!(parse_gcs_uri(bad).is_none(), "expected GCS rejection for {bad}");
        }

        let ok = parse_azure_uri("abfss://sentinel2@pcdata.dfs.core.windows.net/a/b.tif", None).unwrap();
        assert_eq!(ok.account, "pcdata");
        assert_eq!(ok.container, "sentinel2");
        assert_eq!(ok.blob, "a/b.tif");

        for bad in [
            "az://attacker.example?/c/b",
            "az://attacker.example#/c/b",
            "az://bad_acct/cont/b",
            "az://validacct/bad?cont/b",
            "abfss://cont@internal:8443?/b",
            "abfss://cont@attacker.example?/b",
            "abfss://bad..cont@pcdata.dfs.core.windows.net/b",
        ] {
            assert!(parse_azure_uri(bad, None).is_none(), "expected Azure rejection for {bad}");
        }
    }

    #[test]
    fn ss1_parse_azure_connection_string_extracts_all_fields() {
        let cs = parse_azure_connection_string(
            "DefaultEndpointsProtocol=https;AccountName=myacct;AccountKey=abc123==;EndpointSuffix=core.usgovcloudapi.net",
        );
        assert_eq!(cs.account_name.as_deref(), Some("myacct"));
        assert_eq!(cs.account_key.as_deref(), Some("abc123=="));
        assert_eq!(
            cs.resolved_endpoint().as_deref(),
            Some("https://myacct.blob.core.usgovcloudapi.net")
        );

        let cs_sas = parse_azure_connection_string(
            "BlobEndpoint=http://127.0.0.1:10000/devstoreaccount1/;SharedAccessSignature=?sv=2020-10-02&sig=xyz%3D",
        );
        assert_eq!(
            cs_sas.resolved_endpoint().as_deref(),
            Some("http://127.0.0.1:10000/devstoreaccount1")
        );
        assert_eq!(cs_sas.sas_token.as_deref(), Some("sv=2020-10-02&sig=xyz%3D"));

        // SAS-only connection string infers AccountName from BlobEndpoint host.
        let cs_sas_cloud = parse_azure_connection_string(
            "BlobEndpoint=https://myacct.blob.core.windows.net;SharedAccessSignature=sv=2020-10-02&sig=abc",
        );
        assert_eq!(cs_sas_cloud.inferred_account_name().as_deref(), Some("myacct"));

        // Non-epoch date string in expires_on must NOT parse as Unix epoch 2026 or 11.
        assert_eq!(extract_json_u64(r#"{"expires_on":"2026-11-27T02:00:00Z"}"#, "expires_on"), None);
        assert_eq!(extract_json_u64(r#"{"expires_on":"11/27/2026 02:00:00 +00:00"}"#, "expires_on"), None);
        assert_eq!(extract_json_u64(r#"{"expires_on":"4102444800"}"#, "expires_on"), Some(4102444800));
    }

    #[tokio::test]
    async fn ss1_azure_imds_and_gcs_hmac_and_sa_jwt_work_end_to_end() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        // 1. Azure IMDS managed identity token fetch + quoted expires_on parsing
        let imds_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let imds_addr = imds_listener.local_addr().unwrap();
        let imds_srv = tokio::spawn(async move {
            let (mut sock, _) = imds_listener.accept().await.unwrap();
            let mut buf = vec![0u8; 4096];
            let n = sock.read(&mut buf).await.unwrap();
            let req = String::from_utf8_lossy(&buf[..n]);
            assert!(req.contains("resource=https%3A%2F%2Fstorage.azure.com%2F"), "{req}");
            assert!(req.contains("client_id=cid-123"), "{req}");
            assert!(req.to_ascii_lowercase().contains("metadata: true"), "{req}");
            let body = r#"{"access_token":"az-imds-tok","expires_on":"4102444800"}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            sock.write_all(resp.as_bytes()).await.unwrap();
        });
        let client = reqwest::Client::new();
        let (az_tok, az_ttl) = fetch_azure_imds_token_from(
            &client,
            &format!("http://{imds_addr}/metadata/identity/oauth2/token"),
            None,
            Some("cid-123"),
        )
        .await
        .expect("Azure IMDS token");
        assert_eq!(az_tok, "az-imds-tok");
        assert!(az_ttl > 3600);
        imds_srv.await.unwrap();

        // 2. GCS HMAC keys (SigV4 signing against storage.googleapis.com / custom endpoint)
        let hmac_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let hmac_addr = hmac_listener.local_addr().unwrap();
        let hmac_srv = tokio::spawn(async move {
            let (mut sock, _) = hmac_listener.accept().await.unwrap();
            let mut buf = vec![0u8; 4096];
            let n = sock.read(&mut buf).await.unwrap();
            let req = String::from_utf8_lossy(&buf[..n]);
            assert!(req.contains("AWS4-HMAC-SHA256 Credential=GOOG1ETEST/"), "{req}");
            assert!(req.contains("/auto/s3/aws4_request"), "{req}");
            let resp = "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 0-7/8\r\nContent-Length: 8\r\nConnection: close\r\n\r\nHMACDATA";
            sock.write_all(resp.as_bytes()).await.unwrap();
        });
        let gcs_hmac_cfg = GcsConfig {
            endpoint: format!("http://{hmac_addr}"),
            no_sign: false,
            bearer_token: None,
            hmac_access_key: Some("GOOG1ETEST".into()),
            hmac_secret_key: Some("supersecretkey".into()),
            user_project: None,
            max_retries: 0,
        };
        let bytes = fetch_gcs_range(
            &GcsRequestContext {
                client: &client,
                cfg: &gcs_hmac_cfg,
                token_cache: &GcsTokenCache::default(),
                metrics: &IoMetrics::default(),
                limiter: &AimdLimiter::new(8, 4),
            },
            "my-gcs-bucket",
            "tile.tif",
            0,
            8,
        )
        .await
        .unwrap();
        assert_eq!(bytes.as_ref(), b"HMACDATA");
        hmac_srv.await.unwrap();

        // 3. GCS service-account JSON key -> RS256 JWT -> OAuth2 token exchange
        if let Ok(out) = std::process::Command::new("openssl")
            .args(["genpkey", "-algorithm", "RSA", "-pkeyopt", "rsa_keygen_bits:2048"])
            .output()
            && out.status.success()
        {
            let pem = String::from_utf8(out.stdout).unwrap();
            let escaped_pem = pem.replace('\n', "\\n");
            let tok_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let tok_addr = tok_listener.local_addr().unwrap();
            let tok_srv = tokio::spawn(async move {
                let (mut sock, _) = tok_listener.accept().await.unwrap();
                let mut buf = vec![0u8; 8192];
                let n = sock.read(&mut buf).await.unwrap();
                let req = String::from_utf8_lossy(&buf[..n]);
                assert!(req.starts_with("POST /token HTTP/1.1"), "{req}");
                assert!(req.contains("grant_type=urn%3Aietf%3Aparams%3Aoauth%3Agrant-type%3Ajwt-bearer&assertion="), "{req}");
                let body = r#"{"access_token":"sa-oauth2-tok","expires_in":3599}"#;
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                sock.write_all(resp.as_bytes()).await.unwrap();
            });
            let sa_json = format!(
                r#"{{"client_email":"sa@proj.iam.gserviceaccount.com","private_key_id":"kid1","private_key":"{escaped_pem}","token_uri":"http://{tok_addr}/token"}}"#
            );
            let sa = parse_gcs_service_account_json(&sa_json).expect("parse SA JSON");
            let (tok, ttl) = exchange_gcs_service_account_token(&client, &sa)
                .await
                .expect("SA OAuth2 token");
            assert_eq!(tok, "sa-oauth2-tok");
            assert_eq!(ttl, 3599);
            tok_srv.await.unwrap();
        }
    }

    #[tokio::test]
    async fn issue_939_cloud_token_errors_and_403_diagnostic_surfacing() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let client = reqwest::Client::new();

        // 1. GCS service account with bad private key -> gcs-sa / jwt_sign (no PEM leaked)
        let bad_pem = "-----BEGIN PRIVATE KEY-----\nSECRET_PRIVATE_KEY_MATERIAL_939\n-----END PRIVATE KEY-----";
        let bad_sa = GcsServiceAccount {
            client_email: "sa@proj.iam.gserviceaccount.com".into(),
            private_key_pem: bad_pem.into(),
            private_key_id: None,
            token_uri: "http://127.0.0.1:1/token".into(),
        };
        let sa_err = exchange_gcs_service_account_token(&client, &bad_sa)
            .await
            .unwrap_err();
        assert_eq!(sa_err.provider, "gcs-sa");
        assert_eq!(sa_err.stage, "jwt_sign");
        assert!(!sa_err.to_string().contains("SECRET_PRIVATE_KEY_MATERIAL_939"));

        // 2. Azure IMDS non-2xx and malformed JSON (never leaks secret header or body)
        let secret_hdr = "SUPER_SECRET_AZURE_IDENTITY_HDR_939";
        let secret_body = "SUPER_SECRET_AZURE_BODY_939";
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            // Req 1: 401 from IMDS
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 4096];
            let _ = sock.read(&mut buf).await.unwrap();
            let resp = format!(
                "HTTP/1.1 401 Unauthorized\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                secret_body.len(),
                secret_body
            );
            sock.write_all(resp.as_bytes()).await.unwrap();

            // Req 2: 200 with missing access_token
            let (mut sock, _) = listener.accept().await.unwrap();
            let _ = sock.read(&mut buf).await.unwrap();
            let body = format!(r#"{{"error":"{secret_body}"}}"#);
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            sock.write_all(resp.as_bytes()).await.unwrap();

            // Req 3: Anonymous GCS 403
            let (mut sock, _) = listener.accept().await.unwrap();
            let _ = sock.read(&mut buf).await.unwrap();
            let resp = "HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
            sock.write_all(resp.as_bytes()).await.unwrap();

            // Req 4: Anonymous Azure 401
            let (mut sock, _) = listener.accept().await.unwrap();
            let _ = sock.read(&mut buf).await.unwrap();
            let resp = "HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
            sock.write_all(resp.as_bytes()).await.unwrap();
        });

        let az_status_err = fetch_azure_imds_token_from(
            &client,
            &format!("http://{addr}/token"),
            Some(("X-IDENTITY-HEADER", secret_hdr)),
            None,
        )
        .await
        .unwrap_err();
        assert_eq!(az_status_err.provider, "azure-imds");
        assert_eq!(az_status_err.stage, "status");
        assert!(az_status_err.detail.contains("401"), "{az_status_err}");
        assert!(!az_status_err.to_string().contains(secret_hdr));
        assert!(!az_status_err.to_string().contains(secret_body));

        let az_parse_err = fetch_azure_imds_token_from(
            &client,
            &format!("http://{addr}/token"),
            None,
            None,
        )
        .await
        .unwrap_err();
        assert_eq!(az_parse_err.provider, "azure-imds");
        assert_eq!(az_parse_err.stage, "parse");
        assert!(!az_parse_err.to_string().contains(secret_body));

        // 3. Subsequent anonymous GCS 403 surfaces cached CredentialError
        let gcs_cache = GcsTokenCache::default();
        *gcs_cache.0.cached.lock() = Some(CachedToken::Unavailable {
            retry_after: Instant::now() + Duration::from_secs(60),
            last_error: Some(sa_err.clone()),
        });
        let gcs_cfg = GcsConfig {
            endpoint: format!("http://{addr}"),
            no_sign: false,
            bearer_token: None,
            hmac_access_key: None,
            hmac_secret_key: None,
            user_project: None,
            max_retries: 0,
        };
        let gcs_err = fetch_gcs_range(
            &GcsRequestContext {
                client: &client,
                cfg: &gcs_cfg,
                token_cache: &gcs_cache,
                metrics: &IoMetrics::default(),
                limiter: &AimdLimiter::new(4, 2),
            },
            "priv-gcs",
            "scene.tif",
            0,
            8,
        )
        .await
        .unwrap_err();
        match &gcs_err {
            IoError::HttpStatus { status, url } => {
                assert_eq!(*status, 403);
                assert!(url.contains("gcs-sa/jwt_sign"), "{url}");
            }
            other => panic!("expected HttpStatus 403, got {other:?}"),
        }

        // 4. Subsequent anonymous Azure 401 surfaces cached CredentialError
        let az_cache = AzureTokenCache::default();
        *az_cache.0.cached.lock() = Some(CachedToken::Unavailable {
            retry_after: Instant::now() + Duration::from_secs(60),
            last_error: Some(az_status_err.clone()),
        });
        let az_cfg = AzureConfig {
            endpoint_override: Some(format!("http://{addr}")),
            no_sign: false,
            sas_token: None,
            bearer_token: None,
            access_key: None,
            max_retries: 0,
        };
        let az_target = AzureTarget {
            account: "myacct".into(),
            container: "priv-cont".into(),
            blob: "scene.tif".into(),
        };
        let metrics = IoMetrics::default();
        let limiter = AimdLimiter::new(4, 2);
        let az_err = fetch_azure_range_with_cache(
            &AzureRequestContext {
                client: &client,
                cfg: &az_cfg,
                token_cache: &az_cache,
                metrics: &metrics,
                limiter: &limiter,
            },
            &az_target,
            0,
            8,
        )
        .await
        .unwrap_err();
        match &az_err {
            IoError::HttpStatus { status, url } => {
                assert_eq!(*status, 401);
                assert!(url.contains("azure-imds/status"), "{url}");
            }
            other => panic!("expected HttpStatus 401, got {other:?}"),
        }

        srv.await.unwrap();
    }

    #[tokio::test]
    async fn cloud_auth_diagnostic_preserves_attempt_error_across_concurrent_cache_update_1631() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::sync::oneshot;

        async fn spawn_gated_status_server(
            status_line: &'static str,
        ) -> (
            std::net::SocketAddr,
            oneshot::Receiver<()>,
            oneshot::Sender<()>,
            tokio::task::JoinHandle<()>,
        ) {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let (in_flight_tx, in_flight_rx) = oneshot::channel::<()>();
            let (release_tx, release_rx) = oneshot::channel::<()>();
            let srv = tokio::spawn(async move {
                let (mut sock, _) = listener.accept().await.unwrap();
                let mut buf = [0u8; 2048];
                let _ = sock.read(&mut buf).await;
                let _ = in_flight_tx.send(());
                let _ = release_rx.await;
                let resp = format!("HTTP/1.1 {status_line}\r\nContent-Length: 0\r\n\r\n");
                let _ = sock.write_all(resp.as_bytes()).await;
            });
            (addr, in_flight_rx, release_tx, srv)
        }

        let client = reqwest::Client::new();

        // 1. GCS: mutate token_cache.last_error() while the 403 HTTP request is in flight.
        let (gcs_addr, gcs_in_flight, gcs_release, gcs_srv) =
            spawn_gated_status_server("403 Forbidden").await;
        let gcs_cache = std::sync::Arc::new(GcsTokenCache::default());
        let gcs_initial_err = CredentialError::new("gcs-sa", "jwt_sign", "attempt-1-key-error");
        let gcs_later_err = CredentialError::new("gcs-metadata", "status", "attempt-2-imds-error");
        *gcs_cache.0.cached.lock() = Some(CachedToken::Unavailable {
            retry_after: Instant::now() + Duration::from_secs(60),
            last_error: Some(gcs_initial_err.clone()),
        });
        let gcs_cfg = GcsConfig {
            endpoint: format!("http://{gcs_addr}"),
            no_sign: false,
            bearer_token: None,
            hmac_access_key: None,
            hmac_secret_key: None,
            user_project: None,
            max_retries: 0,
        };
        let gcs_cache_bg = std::sync::Arc::clone(&gcs_cache);
        let gcs_later_bg = gcs_later_err.clone();
        let gcs_mutator = tokio::spawn(async move {
            gcs_in_flight.await.unwrap();
            *gcs_cache_bg.0.cached.lock() = Some(CachedToken::Unavailable {
                retry_after: Instant::now() + Duration::from_secs(60),
                last_error: Some(gcs_later_bg),
            });
            let _ = gcs_release.send(());
        });
        let gcs_err = tokio::time::timeout(Duration::from_secs(10), async {
            let err = fetch_gcs_range(
                &GcsRequestContext {
                    client: &client,
                    cfg: &gcs_cfg,
                    token_cache: &gcs_cache,
                    metrics: &IoMetrics::default(),
                    limiter: &AimdLimiter::new(4, 2),
                },
                "priv-gcs",
                "scene.tif",
                0,
                8,
            )
            .await
            .unwrap_err();
            gcs_mutator.await.unwrap();
            gcs_srv.await.unwrap();
            err
        })
        .await
        .expect("GCS concurrent auth-diagnostic race test timed out");
        assert_eq!(gcs_cache.last_error(), Some(gcs_later_err));
        match &gcs_err {
            IoError::HttpStatus { status, url } => {
                assert_eq!(*status, 403);
                assert!(
                    url.contains("attempt-1-key-error"),
                    "expected captured attempt-1 error, got: {url}"
                );
                assert!(
                    !url.contains("attempt-2-imds-error"),
                    "must not report overwritten attempt-2 error, got: {url}"
                );
            }
            other => panic!("expected HttpStatus 403, got {other:?}"),
        }

        // 2. Azure: mutate token_cache.last_error() while the 401 HTTP request is in flight.
        let (az_addr, az_in_flight, az_release, az_srv) =
            spawn_gated_status_server("401 Unauthorized").await;
        let az_cache = std::sync::Arc::new(AzureTokenCache::default());
        let az_initial_err = CredentialError::new("azure-msi", "status", "attempt-1-msi-error");
        let az_later_err = CredentialError::new("azure-imds", "request", "attempt-2-imds-error");
        *az_cache.0.cached.lock() = Some(CachedToken::Unavailable {
            retry_after: Instant::now() + Duration::from_secs(60),
            last_error: Some(az_initial_err.clone()),
        });
        let az_cfg = AzureConfig {
            endpoint_override: Some(format!("http://{az_addr}")),
            no_sign: false,
            sas_token: None,
            bearer_token: None,
            access_key: None,
            max_retries: 0,
        };
        let az_target = AzureTarget {
            account: "myacct".into(),
            container: "priv-cont".into(),
            blob: "scene.tif".into(),
        };
        let az_cache_bg = std::sync::Arc::clone(&az_cache);
        let az_later_bg = az_later_err.clone();
        let az_mutator = tokio::spawn(async move {
            az_in_flight.await.unwrap();
            *az_cache_bg.0.cached.lock() = Some(CachedToken::Unavailable {
                retry_after: Instant::now() + Duration::from_secs(60),
                last_error: Some(az_later_bg),
            });
            let _ = az_release.send(());
        });
        let az_err = tokio::time::timeout(Duration::from_secs(10), async {
            let err = fetch_azure_range_with_cache(
                &AzureRequestContext {
                    client: &client,
                    cfg: &az_cfg,
                    token_cache: &az_cache,
                    metrics: &IoMetrics::default(),
                    limiter: &AimdLimiter::new(4, 2),
                },
                &az_target,
                0,
                8,
            )
            .await
            .unwrap_err();
            az_mutator.await.unwrap();
            az_srv.await.unwrap();
            err
        })
        .await
        .expect("Azure concurrent auth-diagnostic race test timed out");
        assert_eq!(az_cache.last_error(), Some(az_later_err));
        match &az_err {
            IoError::HttpStatus { status, url } => {
                assert_eq!(*status, 401);
                assert!(
                    url.contains("attempt-1-msi-error"),
                    "expected captured attempt-1 error, got: {url}"
                );
                assert!(
                    !url.contains("attempt-2-imds-error"),
                    "must not report overwritten attempt-2 error, got: {url}"
                );
            }
            other => panic!("expected HttpStatus 401, got {other:?}"),
        }
    }

    /// A throwaway key pair generated with `openssl genpkey` for these tests only. It guards
    /// nothing; see `tests/fixtures/credentials/README.md`.
    const TEST_ONLY_PRIVATE_KEY_PEM: &str =
        include_str!("../tests/fixtures/credentials/test-only-rsa-private-key.pem");
    const TEST_ONLY_PUBLIC_KEY_PEM: &str =
        include_str!("../tests/fixtures/credentials/test-only-rsa-public-key.pem");

    fn service_account_json(client_email: &str, private_key_id: &str, token_uri: &str) -> String {
        // The file form: the PEM's newlines are written as `\n` escapes.
        let escape = |s: &str| {
            s.replace('\\', "\\\\")
                .replace('"', "\\\"")
                .replace('\n', "\\n")
                .replace('\u{1}', "\\u0001")
        };
        format!(
            "{{\n  \"type\": \"service_account\",\n  \"private_key_id\": \"{}\",\n  \"private_key\": \"{}\",\n  \"client_email\": \"{}\",\n  \"token_uri\": \"{}\"\n}}\n",
            escape(private_key_id),
            escape(TEST_ONLY_PRIVATE_KEY_PEM),
            escape(client_email),
            escape(token_uri),
        )
    }

    #[test]
    fn service_account_private_key_newline_escapes_become_newlines() {
        let json = service_account_json("svc@example.com", "kid1", "https://example.com/token");
        assert!(json.contains("-----BEGIN PRIVATE KEY-----\\nMII"), "fixture is escaped");
        assert!(!json.contains("-----BEGIN PRIVATE KEY-----\nMII"));
        let sa = parse_gcs_service_account_json(&json).unwrap();
        assert_eq!(sa.private_key_pem, TEST_ONLY_PRIVATE_KEY_PEM);
        assert_eq!(sa.private_key_pem.lines().count(), 28);
        assert!(sign_gcs_jwt_rs256(&sa, 1_700_000_000).is_some());
    }

    /// The JWT header and claims must be valid JSON whatever the key file's strings contain,
    /// and the signature must verify with the public half of the key.
    #[test]
    fn gcs_jwt_escapes_its_fields_and_verifies() {
        let client_email = "svc \"quoted\" \\ back\u{1}slash é@example.com";
        let private_key_id = "kid\"with\\quote\nnewline 雪";
        let token_uri = "https://example.com/token?a=\"b\"";
        let json = service_account_json(client_email, private_key_id, token_uri);
        let sa = parse_gcs_service_account_json(&json).unwrap();
        assert_eq!(sa.client_email, client_email);
        assert_eq!(sa.private_key_id.as_deref(), Some(private_key_id));
        assert_eq!(sa.token_uri, token_uri);

        let now = 1_700_000_000;
        let jwt = sign_gcs_jwt_rs256(&sa, now).unwrap();
        let parts: Vec<&str> = jwt.split('.').collect();
        assert_eq!(parts.len(), 3);
        let decode_json = |part: &str| -> serde_json::Value {
            serde_json::from_slice(&URL_SAFE_NO_PAD.decode(part).unwrap()).unwrap()
        };
        assert_eq!(
            decode_json(parts[0]),
            serde_json::json!({"alg": "RS256", "typ": "JWT", "kid": private_key_id})
        );
        assert_eq!(
            decode_json(parts[1]),
            serde_json::json!({
                "iss": client_email,
                "scope": "https://www.googleapis.com/auth/devstorage.read_only",
                "aud": token_uri,
                "iat": now,
                "exp": now + 3600,
            })
        );

        let public_key_der = decode_pem_pkcs8_der(TEST_ONLY_PUBLIC_KEY_PEM).unwrap();
        let public_key = ring::signature::UnparsedPublicKey::new(
            &ring::signature::RSA_PKCS1_2048_8192_SHA256,
            public_key_der,
        );
        let signing_input = format!("{}.{}", parts[0], parts[1]);
        let signature = URL_SAFE_NO_PAD.decode(parts[2]).unwrap();
        assert_eq!(signature.len(), 256);
        public_key
            .verify(signing_input.as_bytes(), &signature)
            .expect("signature verifies with the public key");
        // The same signature over different claims must not verify.
        assert!(
            public_key
                .verify(format!("{}.{}", parts[0], parts[0]).as_bytes(), &signature)
                .is_err()
        );
    }

    /// A key file that is not strict JSON is refused, and the error names the file and the
    /// position of the problem without quoting the file.
    #[test]
    fn unusable_service_account_file_is_reported_by_path_and_position() {
        let dir = std::env::temp_dir().join(format!("cogzilla-io-sa-file-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let secret = "SECRET_KEY_MATERIAL_1048";
        let report = |name: &str, contents: &str| -> CredentialError {
            let path = dir.join(name);
            std::fs::write(&path, contents).unwrap();
            let path = path.to_str().unwrap().to_string();
            let err = read_gcs_service_account_file(&path).unwrap_err();
            println!("{name}: {err}");
            assert_eq!(err.provider, "gcs-sa");
            assert!(err.detail.contains(&path), "{err}");
            assert!(!err.to_string().contains(secret), "{err}");
            assert!(!err.to_string().contains("svc@example.com"), "{err}");
            err
        };
        let body = format!("  \"client_email\": \"svc@example.com\",\n  \"private_key\": \"{secret}\"");

        let err = report("trailing-comma.json", &format!("{{\n{body},\n}}\n"));
        assert_eq!(err.stage, "parse");
        assert!(err.detail.ends_with("is not valid JSON: trailing comma at line 4 column 1"), "{err}");

        let err = report("comment.json", &format!("{{\n  // my key\n{body}\n}}\n"));
        assert!(err.detail.ends_with("is not valid JSON: key must be a string at line 2 column 3"), "{err}");

        let err = report("single-quotes.json", &format!("{{\n{}\n}}\n", body.replace('"', "'")));
        assert!(err.detail.ends_with("is not valid JSON: key must be a string at line 2 column 3"), "{err}");

        let err = report("cut-short.json", &format!("{{\n{body}\n"));
        assert!(err.detail.ends_with("is not valid JSON: EOF while parsing an object at line 4 column 0"), "{err}");

        let err = report("page.html", &format!("<html><body>\"private_key\":\"{secret}\"</body></html>"));
        assert!(err.detail.ends_with("is not valid JSON: expected value at line 1 column 1"), "{err}");

        let err = report("lone-surrogate.json", &format!("{{\n  \"note\": \"\\ud83d\",\n{body}\n}}\n"));
        assert!(err.detail.ends_with("is not valid JSON: unexpected end of hex escape at line 2 column 18"), "{err}");

        let err = report("empty.json", "");
        assert!(err.detail.ends_with("is not valid JSON: EOF while parsing a value at line 1 column 0"), "{err}");

        let err = report("array.json", "[]");
        assert!(err.detail.ends_with("is valid JSON, but not a JSON object"), "{err}");

        let err = report("no-key.json", "{\"client_email\": \"svc@example.com\"}");
        assert_eq!(err.stage, "parse");
        assert!(err.detail.ends_with("is valid JSON, but `private_key` is missing, empty or not a string"), "{err}");

        let err = report("no-email.json", &format!("{{\"client_email\": 7, \"private_key\": \"{secret}\"}}"));
        assert!(err.detail.ends_with("is valid JSON, but `client_email` is missing, empty or not a string"), "{err}");

        let missing = dir.join("absent.json");
        let err = read_gcs_service_account_file(missing.to_str().unwrap()).unwrap_err();
        assert_eq!(err.stage, "key_file");
        assert!(err.detail.contains(missing.to_str().unwrap()), "{err}");

        // A strict file is accepted, with or without a byte-order mark.
        let good = dir.join("good.json");
        for prefix in ["", "\u{feff}"] {
            std::fs::write(&good, format!("{prefix}{{\n{body}\n}}\n")).unwrap();
            let sa = read_gcs_service_account_file(good.to_str().unwrap()).unwrap();
            assert_eq!(sa.client_email, "svc@example.com");
            assert_eq!(sa.token_uri, "https://oauth2.googleapis.com/token");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    mod json_fields {
        use super::{extract_json_str, extract_json_u64};

        fn check_str(key: &str, input: &str, expected: Option<&str>) {
            let actual = extract_json_str(input, key);
            assert_eq!(actual.as_deref(), expected);
        }

        fn check_u64(key: &str, input: &str, expected: Option<u64>) {
            let actual = extract_json_u64(input, key);
            assert_eq!(actual, expected);
        }

        #[test]
        fn key_inside_earlier_string() {
            check_str(
                "access_token",
                r#"{"note":"the \"access_token\" is below","access_token":"T1"}"#,
                Some("T1"),
            );
        }

        #[test]
        fn nested_key_only() {
            check_str(
                "access_token",
                r#"{"error":{"access_token":"NESTED"}}"#,
                None,
            );
        }

        #[test]
        fn nested_before_top_level() {
            check_str(
                "access_token",
                r#"{"meta":{"access_token":"NESTED"},"access_token":"TOP"}"#,
                Some("TOP"),
            );
        }

        #[test]
        fn escaped_quote_and_backslash() {
            check_str(
                "private_key",
                r#"{"private_key":"a\"b\\c"}"#,
                Some("a\"b\\c"),
            );
        }

        #[test]
        fn client_email() {
            check_str(
                "client_email",
                r#"{"client_email":"svc@example.com"}"#,
                Some("svc@example.com"),
            );
        }

        #[test]
        fn emoji() {
            check_str("k", r#"{"k":"😀"}"#, Some("😀"));
        }

        #[test]
        fn unicode_escapes() {
            check_str("k", r#"{"k":"caf\u00e9 \u0041\u005C\u0022"}"#, Some("café A\\\""));
            // An escaped key name is the same key.
            check_str("k", r#"{"\u006b":"v"}"#, Some("v"));
        }

        #[test]
        fn surrogate_pair_escape() {
            check_str("k", r#"{"k":"\ud83d\ude00"}"#, Some("😀"));
            check_str("k", r#"{"k":"\uD83D\uDE00!"}"#, Some("😀!"));
        }

        /// serde_json refuses an unpaired surrogate (a `String` cannot hold one), so the whole
        /// document is invalid and no field is read from it.
        #[test]
        fn lone_surrogate_escapes_are_rejected() {
            for input in [
                r#"{"k":"\ud83d"}"#,
                r#"{"k":"\ud83dx"}"#,
                r#"{"k":"\ude00"}"#,
                r#"{"k":"\ud83d\u0041"}"#,
                r#"{"k":"\ud83d\ud83d"}"#,
                r#"{"other":"\ud83d","k":"v"}"#,
                r#"{"k":"\u12"}"#,
                r#"{"k":"\uzzzz"}"#,
            ] {
                check_str("k", input, None);
            }
        }

        #[test]
        fn every_simple_escape() {
            check_str(
                "private_key",
                r#"{"private_key":"q\" b\\ s\/ \b\f\n\r\t end"}"#,
                Some("q\" b\\ s/ \u{8}\u{c}\n\r\t end"),
            );
            // An unknown escape and a raw newline inside a string are not JSON.
            check_str("k", r#"{"k":"\x41"}"#, None);
            check_str("k", "{\"k\":\"a\nb\"}", None);
        }

        #[test]
        fn pem_newline_escapes() {
            check_str(
                "private_key",
                r#"{"private_key":"-----BEGIN PRIVATE KEY-----\nAAAA\n-----END PRIVATE KEY-----\n"}"#,
                Some("-----BEGIN PRIVATE KEY-----\nAAAA\n-----END PRIVATE KEY-----\n"),
            );
        }

        #[test]
        fn string_value_is_number() {
            check_str(
                "access_token",
                r#"{"access_token":123}"#,
                None,
            );
        }

        #[test]
        fn string_value_is_null() {
            check_str(
                "access_token",
                r#"{"access_token":null}"#,
                None,
            );
        }

        #[test]
        fn html_error_page() {
            check_str(
                "access_token",
                r#"<html><body>"access_token":"X"</body></html>"#,
                None,
            );
        }

        #[test]
        fn bom_is_ignored() {
            check_str(
                "access_token",
                "\u{feff}{\"access_token\":\"T\"}",
                Some("T"),
            );
        }

        #[test]
        fn bom_before_number() {
            assert_eq!(
                extract_json_u64("\u{feff}{\"expires_in\":7}", "expires_in"),
                Some(7)
            );
        }

        #[test]
        fn trailing_comma() {
            check_str(
                "access_token",
                r#"{"access_token":"T",}"#,
                None,
            );
        }

        #[test]
        fn duplicate_key() {
            check_str(
                "access_token",
                r#"{"access_token":"A","access_token":"B"}"#,
                Some("B"),
            );
        }

        #[test]
        fn whitespace_around_colon() {
            check_str(
                "access_token",
                "{\"access_token\" \t\n :\n\t \"T\"}",
                Some("T"),
            );
        }

        #[test]
        fn empty_string() {
            check_str(
                "access_token",
                r#"{"access_token":""}"#,
                Some(""),
            );
        }

        #[test]
        fn unsigned_integer() {
            check_u64(
                "expires_in",
                r#"{"expires_in":3599}"#,
                Some(3599),
            );
        }

        #[test]
        fn quoted_integer() {
            check_u64(
                "expires_in",
                r#"{"expires_in":"3599"}"#,
                Some(3599),
            );
        }

        #[test]
        fn float() {
            check_u64("expires_in", r#"{"expires_in":3599.0}"#, None);
        }

        #[test]
        fn negative_integer() {
            check_u64(
                "expires_in",
                r#"{"expires_in":-1}"#,
                None,
            );
        }

        #[test]
        fn iso8601_date() {
            check_u64(
                "expires_on",
                r#"{"expires_on":"2026-11-27T02:00:00Z"}"#,
                None,
            );
        }

        #[test]
        fn overflow_u64() {
            check_u64(
                "expires_in",
                r#"{"expires_in":18446744073709551616}"#,
                None,
            );
        }

        #[test]
        fn nested_integer_before_top_level() {
            check_u64(
                "expires_in",
                r#"{"nested":{"expires_in":5},"expires_in":7}"#,
                Some(7),
            );
        }

        #[test]
        fn leading_space_in_numeric_string() {
            check_u64(
                "expires_in",
                r#"{"expires_in":" 3599"}"#,
                None,
            );
        }
    }
}
