use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use dashmap::DashMap;
use hmac::{Hmac, Mac};
use parking_lot::RwLock;
use sha2::{Digest, Sha256};

use crate::env_parse::{env_falsy, env_truthy};
use crate::error::IoError;
pub use crate::retry::{
    is_retryable_status, is_retryable_transport_error, retry_backoff_duration,
};

/// Structured diagnostic for a failed cloud credential or metadata token lookup.
///
/// Never embeds raw secret values, tokens, or unredacted URLs in [`detail`](Self::detail).
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("credential fetch failed ({provider}/{stage}): {detail}")]
pub struct CredentialError {
    pub provider: &'static str,
    pub stage: &'static str,
    pub detail: String,
}

impl CredentialError {
    pub fn new(provider: &'static str, stage: &'static str, detail: impl Into<String>) -> Self {
        Self {
            provider,
            stage,
            detail: detail.into(),
        }
    }
}

/// Format a `reqwest::Error` without its URL so query strings, SAS tokens, or credentials
/// never leak into credential diagnostics.
pub(crate) fn format_reqwest_error(e: reqwest::Error) -> String {
    let clean = e.without_url();
    if clean.is_timeout() {
        format!("request timed out: {clean}")
    } else if clean.is_connect() {
        format!("connection failed: {clean}")
    } else {
        clean.to_string()
    }
}

/// Attach a prior dynamic credential lookup error to an anonymous 401/403 `IoError::HttpStatus`
/// so callers see why credential acquisition fell back to anonymous access.
pub(crate) fn attach_credential_diagnostic(
    err: IoError,
    cred_err: Option<CredentialError>,
) -> IoError {
    match (err, cred_err) {
        (IoError::HttpStatus { status, url }, Some(ce)) if status == 401 || status == 403 => {
            IoError::HttpStatus {
                status,
                url: format!("{url} ({ce})"),
            }
        }
        (err, _) => err,
    }
}

/// Resolved AWS credentials (static or temporary STS/IAM role).
#[derive(Debug, Clone)]
pub struct AwsCredentials {
    pub access_key: String,
    pub secret_key: String,
    pub session_token: Option<String>,
    pub expires_at: Option<Instant>,
}

impl AwsCredentials {
    pub fn is_expired_soon(&self) -> bool {
        match self.expires_at {
            Some(exp) => Instant::now() + Duration::from_secs(60) >= exp,
            None => false,
        }
    }
}

/// Complete S3 runtime configuration matching GDAL/VSIS3/TiTiler environment conventions.
#[derive(Debug, Clone)]
pub struct S3Config {
    pub access_key: String,
    pub secret_key: String,
    pub session_token: Option<String>,
    pub region: String,
    pub endpoint_url: Option<String>,
    /// When `true` (`AWS_NO_SIGN_REQUEST=YES`), requests are sent unsigned even if credentials exist.
    pub no_sign_request: bool,
    /// When `true` (`AWS_REQUEST_PAYER=requester`), sends & signs `x-amz-request-payer: requester`
    /// (required for Landsat C2 `usgs-landsat`, Sentinel-2 L1C, etc.).
    pub requester_pays: bool,
    /// When `true` (`AWS_VIRTUAL_HOSTING=FALSE` or custom endpoint), uses path-style `/bucket/key`.
    pub force_path_style: bool,
    /// Max transient retries on `429`/`500`/`502`/`503`/`504` (default: 3, matching `GDAL_HTTP_MAX_RETRY`).
    pub max_retries: u32,
}

impl Default for S3Config {
    fn default() -> Self {
        Self {
            access_key: String::new(),
            secret_key: String::new(),
            session_token: None,
            region: "us-east-1".to_string(),
            endpoint_url: None,
            no_sign_request: false,
            requester_pays: false,
            force_path_style: false,
            max_retries: 3,
        }
    }
}

/// Default AWS region used when neither `AWS_REGION` nor `AWS_DEFAULT_REGION` is set.
pub const DEFAULT_AWS_REGION: &str = "us-east-1";

fn resolve_aws_region_from(get: &dyn Fn(&str) -> Option<String>) -> Option<String> {
    get("AWS_REGION")
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            get("AWS_DEFAULT_REGION")
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        })
}

fn resolve_aws_region() -> Option<String> {
    resolve_aws_region_from(&|k| std::env::var(k).ok())
}

impl S3Config {
    /// Load S3 configuration from standard AWS & GDAL (`VSIS3`) environment variables
    /// plus `~/.aws/credentials` fallback.
    ///
    /// Always returns a valid `S3Config` (even for anonymous public buckets with custom endpoints,
    /// regions, or `AWS_NO_SIGN_REQUEST=YES`).
    pub fn from_env_full() -> Self {
        let no_sign_request = env_truthy("AWS_NO_SIGN_REQUEST");
        let requester_pays = std::env::var("AWS_REQUEST_PAYER")
            .map(|v| v.trim().eq_ignore_ascii_case("requester"))
            .unwrap_or(false);
        let region = resolve_aws_region().unwrap_or_else(|| DEFAULT_AWS_REGION.to_string());

        // Support both standard AWS_ENDPOINT_URL and GDAL's AWS_S3_ENDPOINT
        let endpoint_url = std::env::var("AWS_ENDPOINT_URL")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .or_else(|| {
                std::env::var("AWS_S3_ENDPOINT")
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
            })
            .map(|ep| {
                if ep.starts_with("http://") || ep.starts_with("https://") {
                    ep
                } else if env_falsy("AWS_HTTPS") {
                    format!("http://{ep}")
                } else {
                    format!("https://{ep}")
                }
            });

        let force_path_style = if env_truthy("AWS_VIRTUAL_HOSTING") {
            false
        } else {
            env_falsy("AWS_VIRTUAL_HOSTING") || endpoint_url.is_some()
        };

        let max_retries = crate::retry::RetryPolicy::from_env_s3().max_retries;

        let (access_key, secret_key, session_token) = if no_sign_request {
            (String::new(), String::new(), None)
        } else if let (Ok(ak), Ok(sk)) = (
            std::env::var("AWS_ACCESS_KEY_ID"),
            std::env::var("AWS_SECRET_ACCESS_KEY"),
        ) {
            (
                ak,
                sk,
                std::env::var("AWS_SESSION_TOKEN")
                    .ok()
                    .filter(|s| !s.is_empty()),
            )
        } else if let Some(creds) = load_shared_credentials_file(None, None) {
            (creds.access_key, creds.secret_key, creds.session_token)
        } else {
            (String::new(), String::new(), None)
        };

        Self {
            access_key,
            secret_key,
            session_token,
            region,
            endpoint_url,
            no_sign_request,
            requester_pays,
            force_path_style,
            max_retries,
        }
    }

    /// Backwards-compatible constructor returning `Some(S3Config)` only when static env credentials exist.
    pub fn from_env() -> Option<Self> {
        let cfg = Self::from_env_full();
        if cfg.has_credentials() || cfg.endpoint_url.is_some() || cfg.requester_pays || cfg.no_sign_request {
            Some(cfg)
        } else {
            None
        }
    }

    #[inline]
    pub fn has_credentials(&self) -> bool {
        !self.no_sign_request && !self.access_key.is_empty() && !self.secret_key.is_empty()
    }
}

/// Parse `~/.aws/credentials` (or `AWS_SHARED_CREDENTIALS_FILE`) for the active `AWS_PROFILE` (default: `default`).
pub fn load_shared_credentials_file(
    explicit_path: Option<&std::path::Path>,
    explicit_profile: Option<&str>,
) -> Option<AwsCredentials> {
    let path: PathBuf = match explicit_path {
        Some(p) => p.to_path_buf(),
        None => {
            if let Ok(p) = std::env::var("AWS_SHARED_CREDENTIALS_FILE") {
                PathBuf::from(p)
            } else {
                let home = std::env::var("HOME").ok()?;
                PathBuf::from(home).join(".aws").join("credentials")
            }
        }
    };
    let profile = explicit_profile
        .map(|s| s.to_string())
        .or_else(|| std::env::var("AWS_PROFILE").ok())
        .or_else(|| std::env::var("AWS_DEFAULT_PROFILE").ok())
        .unwrap_or_else(|| "default".to_string());

    let text = std::fs::read_to_string(path).ok()?;
    parse_aws_credentials_ini(&text, &profile)
}

/// Parse INI-formatted AWS credentials text for `profile`.
pub fn parse_aws_credentials_ini(text: &str, profile: &str) -> Option<AwsCredentials> {
    let mut in_section = false;
    let mut ak: Option<String> = None;
    let mut sk: Option<String> = None;
    let mut tok: Option<String> = None;

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            let sec = line[1..line.len() - 1].trim();
            let sec_clean = sec.strip_prefix("profile ").unwrap_or(sec).trim();
            in_section = sec_clean == profile;
            continue;
        }
        if !in_section {
            continue;
        }
        if let Some((k, v)) = line.split_once('=') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim();
            if val.is_empty() {
                continue;
            }
            match key.as_str() {
                "aws_access_key_id" => ak = Some(val.to_string()),
                "aws_secret_access_key" => sk = Some(val.to_string()),
                "aws_session_token" => tok = Some(val.to_string()),
                _ => {}
            }
        }
    }

    Some(AwsCredentials {
        access_key: ak?,
        secret_key: sk?,
        session_token: tok,
        expires_at: None,
    })
}

enum CachedDynamicCreds {
    Creds(AwsCredentials),
    /// Negative-cache failed ECS/IMDSv2 probes so non-EC2 hosts reading public `s3://` buckets
    /// don't serialize every range fetch behind a 500ms timeout.
    Unavailable {
        retry_after: Instant,
        last_error: Option<CredentialError>,
    },
}

/// Dynamic credential cache supporting ECS container metadata (`AWS_CONTAINER_CREDENTIALS_*`)
/// and EC2 IMDSv2 (`169.254.169.254`), with singleflighted TTL refresh.
pub struct DynamicCredsCache {
    cached: RwLock<Option<CachedDynamicCreds>>,
    refresh_lock: tokio::sync::Mutex<()>,
}

impl std::fmt::Debug for DynamicCredsCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DynamicCredsCache").finish_non_exhaustive()
    }
}

impl Default for DynamicCredsCache {
    fn default() -> Self {
        Self {
            cached: RwLock::new(None),
            refresh_lock: tokio::sync::Mutex::new(()),
        }
    }
}

impl DynamicCredsCache {
    /// Return the most recent dynamic credential fetch error recorded during negative caching,
    /// if any.
    pub fn last_error(&self) -> Option<CredentialError> {
        let guard = self.cached.read();
        match guard.as_ref() {
            Some(CachedDynamicCreds::Unavailable { last_error, .. }) => last_error.clone(),
            _ => None,
        }
    }

    /// Resolve active credentials: returns cached temporary creds if still fresh, otherwise
    /// singleflights an ECS container credentials or EC2 IMDSv2 refresh.
    pub async fn resolve_dynamic(&self, client: &reqwest::Client) -> Option<AwsCredentials> {
        self.resolve_dynamic_with_error(client).await.ok()
    }

    /// Resolve active credentials, returning the exact per-attempt fallback `CredentialError`
    /// when unavailable so callers do not race on `last_error()` after the HTTP request.
    async fn resolve_dynamic_with_error(
        &self,
        client: &reqwest::Client,
    ) -> Result<AwsCredentials, Option<CredentialError>> {
        {
            let guard = self.cached.read();
            match guard.as_ref() {
                Some(CachedDynamicCreds::Creds(c)) if !c.is_expired_soon() => {
                    return Ok(c.clone());
                }
                Some(CachedDynamicCreds::Unavailable {
                    retry_after,
                    last_error,
                }) if Instant::now() < *retry_after => {
                    return Err(last_error.clone());
                }
                _ => {}
            }
        }

        // Singleflight metadata refresh so a burst of concurrent requests never hammers IMDSv2.
        let _refresh_guard = self.refresh_lock.lock().await;
        {
            let guard = self.cached.read();
            match guard.as_ref() {
                Some(CachedDynamicCreds::Creds(c)) if !c.is_expired_soon() => {
                    return Ok(c.clone());
                }
                Some(CachedDynamicCreds::Unavailable {
                    retry_after,
                    last_error,
                }) if Instant::now() < *retry_after => {
                    return Err(last_error.clone());
                }
                _ => {}
            }
        }

        let mut last_error: Option<CredentialError> = None;

        // 1. ECS Task Role / EKS Pod Identity (AWS_CONTAINER_CREDENTIALS_RELATIVE_URI or FULL_URI)
        let ecs_url = match std::env::var("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI") {
            Ok(rel) if !rel.trim().is_empty() => Some(format!("http://169.254.170.2{}", rel.trim())),
            _ => std::env::var("AWS_CONTAINER_CREDENTIALS_FULL_URI")
                .ok()
                .filter(|s| !s.trim().is_empty()),
        };

        if let Some(url) = ecs_url {
            match fetch_ecs_credentials(client, &url).await {
                Ok(creds) => {
                    *self.cached.write() = Some(CachedDynamicCreds::Creds(creds.clone()));
                    return Ok(creds);
                }
                Err(err) => {
                    last_error = Some(err);
                }
            }
        }

        // 2. Web Identity Token / EKS IRSA (AWS_WEB_IDENTITY_TOKEN_FILE + AWS_ROLE_ARN)
        match fetch_web_identity_credentials(client).await {
            Ok(Some(creds)) => {
                *self.cached.write() = Some(CachedDynamicCreds::Creds(creds.clone()));
                return Ok(creds);
            }
            Ok(None) => {}
            Err(err) => {
                last_error = Some(err);
            }
        }

        // 3. EC2 IMDSv2 (only when not explicitly disabled via AWS_EC2_METADATA_DISABLED=true)
        if !env_truthy("AWS_EC2_METADATA_DISABLED") {
            match fetch_imds_v2_credentials(client).await {
                Ok(creds) => {
                    *self.cached.write() = Some(CachedDynamicCreds::Creds(creds.clone()));
                    return Ok(creds);
                }
                Err(err) => {
                    if last_error.is_none() {
                        last_error = Some(err);
                    }
                }
            }
        }

        const CREDENTIAL_UNAVAILABLE_BACKOFF: Duration = Duration::from_secs(5);
        if let Some(ref err) = last_error {
            eprintln!(
                "cogzilla-io: warning: AWS dynamic credential lookup failed ({err}); backing off for {}s",
                CREDENTIAL_UNAVAILABLE_BACKOFF.as_secs()
            );
        } else {
            eprintln!(
                "cogzilla-io: warning: AWS dynamic credential lookup unavailable (no dynamic provider configured); backing off for {}s",
                CREDENTIAL_UNAVAILABLE_BACKOFF.as_secs()
            );
        }
        *self.cached.write() = Some(CachedDynamicCreds::Unavailable {
            retry_after: Instant::now() + CREDENTIAL_UNAVAILABLE_BACKOFF,
            last_error: last_error.clone(),
        });
        Err(last_error)
    }
}

fn read_container_auth_token(
    token_env: Option<&str>,
    token_file_env: Option<&str>,
) -> Result<Option<String>, CredentialError> {
    if let Some(tok) = token_env.map(str::trim).filter(|s| !s.is_empty()) {
        return Ok(Some(tok.to_string()));
    }
    let Some(path) = token_file_env.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    let raw = std::fs::read_to_string(path).map_err(|e| {
        CredentialError::new(
            "aws-ecs",
            "token_file",
            format!("failed to read container authorization token file: {}", e.kind()),
        )
    })?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(CredentialError::new(
            "aws-ecs",
            "token_file",
            "container authorization token file is empty",
        ));
    }
    Ok(Some(trimmed.to_string()))
}

pub async fn fetch_ecs_credentials(
    client: &reqwest::Client,
    url: &str,
) -> Result<AwsCredentials, CredentialError> {
    let mut req = client.get(url).timeout(Duration::from_secs(2));
    let tok_env = std::env::var("AWS_CONTAINER_AUTHORIZATION_TOKEN").ok();
    let tok_file = std::env::var("AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE").ok();
    if let Some(tok) = read_container_auth_token(tok_env.as_deref(), tok_file.as_deref())? {
        req = req.header("Authorization", tok);
    }
    let resp = req
        .send()
        .await
        .map_err(|e| CredentialError::new("aws-ecs", "request", format_reqwest_error(e)))?;
    if !resp.status().is_success() {
        return Err(CredentialError::new(
            "aws-ecs",
            "status",
            format!("ECS metadata endpoint returned HTTP {}", resp.status().as_u16()),
        ));
    }
    let body = resp
        .text()
        .await
        .map_err(|e| CredentialError::new("aws-ecs", "body", format_reqwest_error(e)))?;
    parse_aws_json_credentials(&body).ok_or_else(|| {
        CredentialError::new(
            "aws-ecs",
            "parse",
            "malformed ECS JSON response (missing AccessKeyId or SecretAccessKey)",
        )
    })
}

/// Resolve the AWS STS endpoint URL for `AssumeRoleWithWebIdentity`, honouring
/// `AWS_ENDPOINT_URL_STS` and `AWS_STS_REGIONAL_ENDPOINTS` (`regional` vs `legacy`).
fn sts_endpoint_url(
    endpoint_override: Option<&str>,
    regional_endpoints: Option<&str>,
    region: Option<&str>,
) -> String {
    if let Some(ep) = endpoint_override.map(str::trim).filter(|s| !s.is_empty()) {
        return ep.to_string();
    }
    let is_legacy = regional_endpoints
        .map(str::trim)
        .is_some_and(|s| s.eq_ignore_ascii_case("legacy"));
    if !is_legacy
        && let Some(r) = region.map(str::trim).filter(|s| !s.is_empty())
    {
        return format!("https://sts.{r}.amazonaws.com");
    }
    "https://sts.amazonaws.com".to_string()
}

use cogzilla_raster::text::{percent_encode_component, percent_encode_path};

/// Exchange an OIDC web identity token file (`AWS_WEB_IDENTITY_TOKEN_FILE`) + IAM role ARN
/// (`AWS_ROLE_ARN`) for temporary AWS credentials via STS `AssumeRoleWithWebIdentity` (EKS IRSA).
///
/// Returns `Ok(None)` when neither `AWS_WEB_IDENTITY_TOKEN_FILE` nor `AWS_ROLE_ARN` is configured,
/// `Ok(Some(creds))` on success, and `Err(CredentialError)` when configured but the exchange fails.
pub async fn fetch_web_identity_credentials(
    client: &reqwest::Client,
) -> Result<Option<AwsCredentials>, CredentialError> {
    let token_file = std::env::var("AWS_WEB_IDENTITY_TOKEN_FILE")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let role_arn = std::env::var("AWS_ROLE_ARN")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let (token_file, role_arn) = match (token_file, role_arn) {
        (None, None) => return Ok(None),
        (Some(_), None) => {
            return Err(CredentialError::new(
                "aws-sts",
                "config",
                "AWS_WEB_IDENTITY_TOKEN_FILE is set but AWS_ROLE_ARN is missing",
            ));
        }
        (None, Some(_)) => {
            return Err(CredentialError::new(
                "aws-sts",
                "config",
                "AWS_ROLE_ARN is set but AWS_WEB_IDENTITY_TOKEN_FILE is missing",
            ));
        }
        (Some(tf), Some(ra)) => (tf, ra),
    };
    let session_name = std::env::var("AWS_ROLE_SESSION_NAME")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "cogzilla-session".to_string());
    let endpoint_override = std::env::var("AWS_ENDPOINT_URL_STS").ok();
    let regional_endpoints = std::env::var("AWS_STS_REGIONAL_ENDPOINTS").ok();
    let region = resolve_aws_region();
    let endpoint = sts_endpoint_url(
        endpoint_override.as_deref(),
        regional_endpoints.as_deref(),
        region.as_deref(),
    );
    fetch_web_identity_credentials_from(client, &endpoint, &token_file, &role_arn, &session_name)
        .await
        .map(Some)
}

pub async fn fetch_web_identity_credentials_from(
    client: &reqwest::Client,
    sts_endpoint: &str,
    token_file: &str,
    role_arn: &str,
    session_name: &str,
) -> Result<AwsCredentials, CredentialError> {
    let token = std::fs::read_to_string(token_file).map_err(|e| {
        CredentialError::new(
            "aws-sts",
            "token_file",
            format!("failed to read web identity token file: {}", e.kind()),
        )
    })?;
    let token = token.trim();
    if token.is_empty() {
        return Err(CredentialError::new(
            "aws-sts",
            "token_file",
            "web identity token file is empty",
        ));
    }
    let body = format!(
        "Action=AssumeRoleWithWebIdentity&Version=2011-06-15&RoleArn={}&RoleSessionName={}&WebIdentityToken={}",
        percent_encode_component(role_arn),
        percent_encode_component(session_name),
        percent_encode_component(token),
    );
    let resp = client
        .post(sts_endpoint)
        .header("Content-Type", "application/x-www-form-urlencoded")
        .header("Accept", "text/xml")
        .timeout(Duration::from_secs(5))
        .body(body)
        .send()
        .await
        .map_err(|e| CredentialError::new("aws-sts", "request", format_reqwest_error(e)))?;
    if !resp.status().is_success() {
        return Err(CredentialError::new(
            "aws-sts",
            "status",
            format!("STS returned HTTP {}", resp.status().as_u16()),
        ));
    }
    let body = crate::read_response_capped(resp, crate::xml::RESPONSE_CAP)
        .await
        .map_err(|e| CredentialError::new("aws-sts", "body", e.to_string()))?;
    std::str::from_utf8(&body)
        .ok()
        .and_then(parse_sts_xml_credentials)
        .ok_or_else(|| CredentialError::new("aws-sts", "parse", "invalid STS credentials XML"))
}

/// Parse the credentials in an AWS STS `AssumeRoleWithWebIdentityResponse`.
pub fn parse_sts_xml_credentials(xml: &str) -> Option<AwsCredentials> {
    let fields = crate::xml::sts_fields(xml)?;
    let access_key = fields.access_key.filter(|s| !s.is_empty())?;
    let secret_key = fields.secret_key.filter(|s| !s.is_empty())?;
    let session_token = fields.session_token.filter(|s| !s.is_empty());
    let ttl_secs = fields
        .expiration
        .as_deref()
        .and_then(parse_iso8601_utc_epoch)
        .and_then(|exp_epoch| {
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .ok()?
                .as_secs();
            Some(exp_epoch.saturating_sub(now))
        })
        .unwrap_or(900);

    Some(AwsCredentials {
        access_key,
        secret_key,
        session_token,
        expires_at: Some(Instant::now() + Duration::from_secs(ttl_secs)),
    })
}

async fn fetch_imds_v2_credentials(
    client: &reqwest::Client,
) -> Result<AwsCredentials, CredentialError> {
    let token_resp = client
        .put("http://169.254.169.254/latest/api/token")
        .header("X-aws-ec2-metadata-token-ttl-seconds", "21600")
        .timeout(Duration::from_millis(500))
        .send()
        .await
        .map_err(|e| {
            CredentialError::new("aws-imds", "imds_token_request", format_reqwest_error(e))
        })?;
    if !token_resp.status().is_success() {
        return Err(CredentialError::new(
            "aws-imds",
            "imds_token_status",
            format!("IMDSv2 token endpoint returned HTTP {}", token_resp.status().as_u16()),
        ));
    }
    let imds_token = token_resp.text().await.map_err(|e| {
        CredentialError::new("aws-imds", "imds_token_body", format_reqwest_error(e))
    })?;

    let role_resp = client
        .get("http://169.254.169.254/latest/meta-data/iam/security-credentials/")
        .header("X-aws-ec2-metadata-token", &imds_token)
        .timeout(Duration::from_millis(500))
        .send()
        .await
        .map_err(|e| {
            CredentialError::new("aws-imds", "imds_role_request", format_reqwest_error(e))
        })?;
    if !role_resp.status().is_success() {
        return Err(CredentialError::new(
            "aws-imds",
            "imds_role_status",
            format!("IMDSv2 role endpoint returned HTTP {}", role_resp.status().as_u16()),
        ));
    }
    let role_text = role_resp.text().await.map_err(|e| {
        CredentialError::new("aws-imds", "imds_role_body", format_reqwest_error(e))
    })?;
    let role = role_text
        .lines()
        .next()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            CredentialError::new("aws-imds", "imds_role_parse", "empty IAM role name from IMDSv2")
        })?;

    let creds_resp = client
        .get(format!(
            "http://169.254.169.254/latest/meta-data/iam/security-credentials/{role}"
        ))
        .header("X-aws-ec2-metadata-token", &imds_token)
        .timeout(Duration::from_millis(500))
        .send()
        .await
        .map_err(|e| {
            CredentialError::new("aws-imds", "imds_creds_request", format_reqwest_error(e))
        })?;
    if !creds_resp.status().is_success() {
        return Err(CredentialError::new(
            "aws-imds",
            "imds_creds_status",
            format!("IMDSv2 credentials endpoint returned HTTP {}", creds_resp.status().as_u16()),
        ));
    }
    let body = creds_resp.text().await.map_err(|e| {
        CredentialError::new("aws-imds", "imds_creds_body", format_reqwest_error(e))
    })?;
    parse_aws_json_credentials(&body).ok_or_else(|| {
        CredentialError::new(
            "aws-imds",
            "parse",
            "malformed IMDSv2 JSON response (missing AccessKeyId or SecretAccessKey)",
        )
    })
}

/// Minimal dependency-free JSON parser for AWS ECS / IMDSv2 credential responses
/// (`AccessKeyId`, `SecretAccessKey`, `Token`, `Expiration`).
pub fn parse_aws_json_credentials(body: &str) -> Option<AwsCredentials> {
    fn extract_str(json: &str, key: &str) -> Option<String> {
        let needle = format!("\"{key}\"");
        let idx = json.find(&needle)?;
        let rest = &json[idx + needle.len()..];
        let colon = rest.find(':')?;
        let after = rest[colon + 1..].trim_start();
        if !after.starts_with('"') {
            return None;
        }
        let inner = &after[1..];
        let mut out = String::new();
        let mut chars = inner.chars();
        while let Some(c) = chars.next() {
            if c == '\\' {
                if let Some(esc) = chars.next() {
                    out.push(esc);
                }
            } else if c == '"' {
                return Some(out);
            } else {
                out.push(c);
            }
        }
        None
    }

    let access_key = extract_str(body, "AccessKeyId")?;
    let secret_key = extract_str(body, "SecretAccessKey")?;
    let session_token = extract_str(body, "Token").filter(|s| !s.is_empty());
    let ttl_secs = extract_str(body, "Expiration")
        .and_then(|s| parse_iso8601_utc_epoch(&s))
        .and_then(|exp_epoch| {
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .ok()?
                .as_secs();
            Some(exp_epoch.saturating_sub(now))
        })
        .unwrap_or(900)
        .min(21_600);
    let expires_at = Some(Instant::now() + Duration::from_secs(ttl_secs));
    Some(AwsCredentials {
        access_key,
        secret_key,
        session_token,
        expires_at,
    })
}

/// Minimal ISO-8601 UTC timestamp parser (`YYYY-MM-DDTHH:MM:SSZ`) returning Unix epoch seconds.
pub(crate) fn parse_iso8601_utc_epoch(s: &str) -> Option<u64> {
    let s = s.trim();
    let bytes = s.as_bytes();
    if bytes.len() < 19
        || !bytes[..19].is_ascii()
        || bytes[4] != b'-'
        || bytes[7] != b'-'
        || bytes[13] != b':'
        || bytes[16] != b':'
    {
        return None;
    }
    let year: i64 = s[0..4].parse().ok()?;
    let month: i64 = s[5..7].parse().ok()?;
    let day: i64 = s[8..10].parse().ok()?;
    let hour: u64 = s[11..13].parse().ok()?;
    let min: u64 = s[14..16].parse().ok()?;
    let sec: u64 = s[17..19].parse().ok()?;
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) || hour > 23 || min > 59 || sec > 60 {
        return None;
    }
    // Howard Hinnant's civil-from-days inverse (days since 1970-01-01)
    let y = year - if month <= 2 { 1 } else { 0 };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let m_adj = if month > 2 { month - 3 } else { month + 9 };
    let doy = (153 * m_adj + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    if days < 0 {
        return None;
    }
    Some((days as u64) * 86_400 + hour * 3600 + min * 60 + sec)
}

/// Maximum number of `(endpoint, bucket) -> region` entries retained in [`BucketRegionCache`].
const MAX_BUCKET_REGION_CACHE_ENTRIES: usize = 1024;

struct CachedBucketRegion {
    region: String,
    stamp: AtomicU64,
}

/// Bounded concurrent LRU cache mapping `(endpoint, bucket) -> discovered AWS region`.
pub struct BucketRegionCache {
    map: DashMap<String, CachedBucketRegion, ahash::RandomState>,
    clock: AtomicU64,
    cap: usize,
}

impl std::fmt::Debug for BucketRegionCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BucketRegionCache")
            .field("len", &self.map.len())
            .field("cap", &self.cap)
            .finish()
    }
}

impl BucketRegionCache {
    pub fn new(cap: usize) -> Self {
        Self {
            map: DashMap::with_hasher(ahash::RandomState::new()),
            clock: AtomicU64::new(0),
            cap: cap.max(1),
        }
    }

    #[inline]
    pub fn get(&self, key: &str) -> Option<String> {
        self.map.get(key).map(|entry| {
            let ts = self.clock.fetch_add(1, Ordering::Relaxed) + 1;
            entry.value().stamp.store(ts, Ordering::Relaxed);
            entry.value().region.clone()
        })
    }

    pub fn insert(&self, key: String, region: String) {
        while self.map.len() >= self.cap && !self.map.contains_key(&key) {
            let mut oldest: Option<(String, u64)> = None;
            for entry in self.map.iter() {
                let s = entry.value().stamp.load(Ordering::Relaxed);
                if oldest.as_ref().is_none_or(|(_, best)| s < *best) {
                    oldest = Some((entry.key().clone(), s));
                }
            }
            match oldest {
                Some((evict_key, _)) => {
                    self.map.remove(&evict_key);
                }
                None => break,
            }
        }
        let ts = self.clock.fetch_add(1, Ordering::Relaxed) + 1;
        self.map.insert(
            key,
            CachedBucketRegion {
                region,
                stamp: AtomicU64::new(ts),
            },
        );
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.map.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    pub fn clear(&self) {
        self.map.clear();
    }

    #[cfg(all(test, unix))]
    pub(crate) fn with_shard_write_lock_for_test(&self, key: &str, f: impl FnOnce()) {
        #[allow(clippy::expect_used)]
        let _guard = self
            .map
            .get_mut(key)
            .expect("inserted test bucket entry must exist");
        f();
    }
}

/// Global bounded LRU cache mapping `(endpoint, bucket) -> discovered AWS region` (populated
/// automatically whenever S3 returns `301`/`307`/`400`/`403` with `x-amz-bucket-region`).
///
/// Fork-safe: checks the owning process ID atomically before touching any internal `DashMap`
/// shard lock. After `fork()`, a child process swaps in a fresh cache and intentionally leaks
/// the inherited pre-fork cache without locking or dropping it.
pub fn bucket_region_cache() -> &'static BucketRegionCache {
    static ACTIVE_CACHE: crate::fork_safe::ForkSafeStatic<BucketRegionCache> =
        crate::fork_safe::ForkSafeStatic::new();
    ACTIVE_CACHE.get_or_init(|| BucketRegionCache::new(MAX_BUCKET_REGION_CACHE_ENTRIES))
}

fn bucket_region_cache_key(cfg: &S3Config, bucket: &str) -> String {
    match cfg.endpoint_url.as_deref() {
        Some(ep) => format!("{ep}\0{bucket}"),
        None => bucket.to_string(),
    }
}

/// RFC 3986 URI-encode an S3 path for SigV4 `canonical_uri` (preserving `/`, encoding spaces,
/// `+`, `:`, `=`, `(`, `)`, `%`, etc. as uppercase `%XX`).
pub fn encode_s3_canonical_uri(path: &str) -> String {
    let encoded = percent_encode_path(path);
    if encoded.starts_with('/') {
        encoded
    } else {
        format!("/{encoded}")
    }
}

/// Validate an S3 bucket name to prevent SSRF host/query injection (`?`, `#`, `@`, `:`, `%`, `..`).
fn is_valid_s3_bucket(bucket: &str) -> bool {
    let bytes = bucket.as_bytes();
    (3..=63).contains(&bytes.len())
        && bytes[0].is_ascii_alphanumeric()
        && bytes[bytes.len() - 1].is_ascii_alphanumeric()
        && bytes
            .iter()
            .all(|&b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
        && !bucket.contains("..")
}

/// Parse `s3://bucket/key` or `/vsis3/bucket/key` into `(bucket, key)`.
pub fn parse_s3_uri(uri: &str) -> Option<(&str, &str)> {
    let rest = uri
        .strip_prefix("s3://")
        .or_else(|| uri.strip_prefix("/vsis3/"))?;
    let (bucket, key) = rest.split_once('/')?;
    if !is_valid_s3_bucket(bucket)
        || key.is_empty()
        || key.split(['/', '\\']).any(|seg| seg == "..")
    {
        return None;
    }
    Some((bucket, key))
}

/// Validate an AWS region identifier (e.g. `us-west-2`, `eu-central-1`) to block SSRF
/// via spoofed `x-amz-bucket-region` response headers.
fn is_valid_aws_region(region: &str) -> bool {
    let bytes = region.as_bytes();
    (3..=32).contains(&bytes.len())
        && (bytes[0].is_ascii_lowercase() || bytes[0].is_ascii_digit())
        && (bytes[bytes.len() - 1].is_ascii_lowercase() || bytes[bytes.len() - 1].is_ascii_digit())
        && bytes
            .iter()
            .all(|&b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
        && !region.contains("--")
}

/// Normalize a host[:port] for SigV4 signing (lowercase + strip default `:443` / `:80`).
fn normalize_sigv4_host(scheme: &str, host_str: &str) -> String {
    let lower = host_str.to_ascii_lowercase();
    if scheme.eq_ignore_ascii_case("https") {
        lower.strip_suffix(":443").unwrap_or(&lower).to_string()
    } else if scheme.eq_ignore_ascii_case("http") {
        lower.strip_suffix(":80").unwrap_or(&lower).to_string()
    } else {
        lower
    }
}

/// Build `(url, host, canonical_uri)` for an S3 bucket/key given `region` and `S3Config`.
pub fn build_s3_endpoint(
    bucket: &str,
    key: &str,
    region: &str,
    cfg: &S3Config,
) -> (String, String, String) {
    let encoded_key = encode_s3_canonical_uri(key);
    let bucket_needs_path_style = bucket
        .bytes()
        .any(|b| b == b'.' || b == b'_' || b.is_ascii_uppercase());
    if let Some(ep) = cfg.endpoint_url.as_deref() {
        let ep_clean = ep.trim_end_matches('/');
        let scheme = ep_clean.split("://").next().unwrap_or("https");
        let after_scheme = ep_clean.split("://").nth(1).unwrap_or(ep_clean);
        let (host_str, ep_path) = match after_scheme.find('/') {
            Some(idx) => (&after_scheme[..idx], &after_scheme[idx..]),
            None => (after_scheme, ""),
        };
        let host = normalize_sigv4_host(scheme, host_str);
        if cfg.force_path_style || bucket_needs_path_style {
            let bucket_key = format!("/{bucket}{encoded_key}");
            let canonical_uri = format!("{ep_path}{bucket_key}");
            (format!("{scheme}://{host}{canonical_uri}"), host, canonical_uri)
        } else {
            let vhost = format!("{bucket}.{host}");
            let canonical_uri = format!("{ep_path}{encoded_key}");
            (
                format!("{scheme}://{vhost}{canonical_uri}"),
                vhost,
                canonical_uri,
            )
        }
    } else if cfg.force_path_style || bucket_needs_path_style {
        // Dotted, underscored, or uppercase AWS bucket names fail wildcard TLS validation or
        // SigV4 host normalization under virtual-hosted addressing, so automatically use path-style.
        let host = format!("s3.{region}.amazonaws.com");
        let canonical_uri = format!("/{bucket}{encoded_key}");
        (format!("https://{host}{canonical_uri}"), host, canonical_uri)
    } else {
        let host = format!("{bucket}.s3.{region}.amazonaws.com");
        (format!("https://{host}{encoded_key}"), host, encoded_key)
    }
}

fn sha256_hex(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    hex::encode(h.finalize())
}

fn hmac_sha256(key: &[u8], data: &[u8]) -> Vec<u8> {
    #[allow(clippy::expect_used)]
    let mut mac =
        Hmac::<Sha256>::new_from_slice(key).expect("invariant: HMAC accepts keys of any length");
    mac.update(data);
    mac.finalize().into_bytes().to_vec()
}

/// Borrowed parameters for SigV4-signing an S3 `GET` request.
#[derive(Debug, Clone, Copy)]
pub struct S3SignRequest<'a> {
    /// AWS access key ID.
    pub access_key: &'a str,
    /// AWS secret access key.
    pub secret_key: &'a str,
    /// Optional AWS session token for temporary credentials.
    pub session_token: Option<&'a str>,
    /// AWS signing region (e.g. `"us-east-1"` or `"auto"`).
    pub region: &'a str,
    /// Host header value (without scheme).
    pub host: &'a str,
    /// Percent-encoded canonical URI path.
    pub canonical_uri: &'a str,
    /// Canonicalized query string (empty if none).
    pub canonical_query: &'a str,
    /// Optional HTTP `Range` header value.
    pub range_header: Option<&'a str>,
    /// Whether to include `x-amz-request-payer: requester`.
    pub requester_pays: bool,
}

/// Borrowed client, configuration, credentials, rate-limiter, and metrics for S3 requests.
#[derive(Debug, Clone, Copy)]
pub struct S3RequestContext<'a> {
    /// Shared HTTP client.
    pub client: &'a reqwest::Client,
    /// S3 endpoint, region, retry, and static credential configuration.
    pub cfg: &'a S3Config,
    /// Optional dynamic credential cache (IMDSv2 / ECS / Web Identity / SSO).
    pub dynamic_creds: Option<&'a Arc<DynamicCredsCache>>,
    /// Optional adaptive concurrency limiter.
    pub limiter: Option<&'a Arc<crate::limiter::AimdLimiter>>,
    /// Optional I/O metrics collector.
    pub metrics: Option<&'a crate::error::IoMetrics>,
}

/// Sign an S3 `GET` request using AWS Signature Version 4.
///
/// Properly sorts and signs ALL required headers including `x-amz-security-token` (for STS/IAM roles)
/// and `x-amz-request-payer` (for Requester Pays buckets like Landsat Collection 2), plus optional `Range`.
pub fn sign_s3_get(req: &S3SignRequest<'_>) -> Vec<(&'static str, String)> {
    sign_s3_get_with_query(req)
}

/// Sign an S3 `GET` request with an optional canonicalized query string (`list-type=2&...`).
pub fn sign_s3_get_with_query(req: &S3SignRequest<'_>) -> Vec<(&'static str, String)> {
    let S3SignRequest {
        access_key,
        secret_key,
        session_token,
        region,
        host,
        canonical_uri,
        canonical_query,
        range_header,
        requester_pays,
    } = *req;
    let now = time::OffsetDateTime::now_utc();
    let date_stamp = format!("{:04}{:02}{:02}", now.year(), now.month() as u8, now.day());
    let amz_date = format!(
        "{date_stamp}T{:02}{:02}{:02}Z",
        now.hour(),
        now.minute(),
        now.second()
    );
    let empty_hash = sha256_hex(b"");

    // BTreeMap guarantees strict lexicographical sorting by lowercase header name (required by SigV4!)
    let mut canon = BTreeMap::<&'static str, String>::new();
    canon.insert("host", host.to_string());
    if let Some(rng) = range_header {
        canon.insert("range", rng.to_string());
    }
    canon.insert("x-amz-content-sha256", empty_hash.clone());
    canon.insert("x-amz-date", amz_date.clone());
    if requester_pays {
        canon.insert("x-amz-request-payer", "requester".to_string());
    }
    if let Some(tok) = session_token {
        canon.insert("x-amz-security-token", tok.to_string());
    }

    let mut canonical_headers = String::with_capacity(256);
    let mut signed_headers = String::with_capacity(128);
    for (i, (k, v)) in canon.iter().enumerate() {
        canonical_headers.push_str(k);
        canonical_headers.push(':');
        canonical_headers.push_str(v.trim());
        canonical_headers.push('\n');
        if i > 0 {
            signed_headers.push(';');
        }
        signed_headers.push_str(k);
    }

    let canonical_request = format!(
        "GET\n{canonical_uri}\n{canonical_query}\n{canonical_headers}\n{signed_headers}\n{empty_hash}"
    );
    let scope = format!("{date_stamp}/{region}/s3/aws4_request");
    let string_to_sign = format!(
        "AWS4-HMAC-SHA256\n{amz_date}\n{scope}\n{}",
        sha256_hex(canonical_request.as_bytes())
    );

    let k_date = hmac_sha256(format!("AWS4{secret_key}").as_bytes(), date_stamp.as_bytes());
    let k_region = hmac_sha256(&k_date, region.as_bytes());
    let k_service = hmac_sha256(&k_region, b"s3");
    let k_signing = hmac_sha256(&k_service, b"aws4_request");
    let signature = hex::encode(hmac_sha256(&k_signing, string_to_sign.as_bytes()));

    let auth = format!(
        "AWS4-HMAC-SHA256 Credential={access_key}/{scope}, SignedHeaders={signed_headers}, Signature={signature}"
    );

    let mut out = Vec::with_capacity(6);
    out.push(("Authorization", auth));
    out.push(("x-amz-date", amz_date));
    out.push(("x-amz-content-sha256", empty_hash));
    if requester_pays {
        out.push(("x-amz-request-payer", "requester".to_string()));
    }
    if let Some(tok) = session_token {
        out.push(("x-amz-security-token", tok.to_string()));
    }
    out
}

/// Execute a robust GET request against an S3 object (optional `Range` header), gated per-attempt
/// by an optional [`crate::limiter::AimdLimiter`], with a hard streaming byte cap (`max_bytes`)
/// to prevent OOM and unified [`crate::error::IoMetrics`] accounting (counting each upstream
/// attempt uniformly with HTTP, GCS, and Azure).
pub async fn fetch_s3_object_capped(
    ctx: &S3RequestContext<'_>,
    bucket: &str,
    key: &str,
    range_header: Option<&str>,
    max_bytes: usize,
) -> Result<bytes::Bytes, IoError> {
    Ok(
        fetch_s3_object_capped_with_meta(ctx, bucket, key, range_header, max_bytes)
            .await?
            .bytes,
    )
}

pub(crate) async fn fetch_s3_object_capped_with_meta(
    ctx: &S3RequestContext<'_>,
    bucket: &str,
    key: &str,
    range_header: Option<&str>,
    max_bytes: usize,
) -> Result<crate::error::RangeResponse, IoError> {
    fetch_s3_inner(ctx, bucket, key, range_header, Some(max_bytes), None).await
}

/// Execute a ranged S3 `GET` returning full [`crate::error::RangeResponse`] metadata (`ETag`,
/// `Last-Modified`, total object size) and enforcing optional conditional `If-Match` / validator
/// freshness checks (`412 Precondition Failed` or ETag/Last-Modified mismatch ->
/// [`IoError::SourceChanged`]).
pub(crate) async fn fetch_s3_range_with_meta(
    ctx: &S3RequestContext<'_>,
    bucket: &str,
    key: &str,
    range_header: &str,
    max_bytes: usize,
    validator: Option<&crate::error::RemoteValidator>,
) -> Result<crate::error::RangeResponse, IoError> {
    fetch_s3_inner(ctx, bucket, key, Some(range_header), Some(max_bytes), validator).await
}

/// Fetch a suffix byte range (`Range: bytes=-N`) from S3 and return the full [`crate::RangeResponse`]
/// (including `etag`, `last_modified`, and `total_size`).
pub(crate) async fn fetch_s3_suffix_with_meta(
    ctx: &S3RequestContext<'_>,
    bucket: &str,
    key: &str,
    range_header: &str,
    max_bytes: usize,
) -> Result<crate::error::RangeResponse, IoError> {
    fetch_s3_inner(ctx, bucket, key, Some(range_header), Some(max_bytes), None).await
}

/// Fetch a suffix byte range (`Range: bytes=-N`) from S3 and return `(bytes, total_size)` where
/// `total_size` is parsed from `Content-Range` (on `206`) or the body length (on `200`).
pub(crate) async fn fetch_s3_suffix_with_size(
    ctx: &S3RequestContext<'_>,
    bucket: &str,
    key: &str,
    range_header: &str,
    max_bytes: usize,
) -> Result<(bytes::Bytes, Option<u64>), IoError> {
    let rr = fetch_s3_suffix_with_meta(ctx, bucket, key, range_header, max_bytes).await?;
    Ok((rr.bytes, rr.total_size))
}

/// Extract a validated S3 bucket region redirect header (`x-amz-bucket-region`) on `301`/`307`/
/// `400`/`403` when this request has not already followed a region redirect.
fn discover_s3_region_redirect(
    status: u16,
    headers: &reqwest::header::HeaderMap,
    current_region: &str,
    region_redirected: bool,
) -> Option<String> {
    if region_redirected || !matches!(status, 301 | 307 | 400 | 403) {
        return None;
    }
    headers
        .get("x-amz-bucket-region")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.trim().to_string())
        .filter(|s| is_valid_aws_region(s) && s != current_region)
}

/// Revalidate a cached S3 object using a 1-byte `Range: bytes=0-0` conditional GET
/// (`If-None-Match` or `If-Modified-Since`). Returns `Ok(true)` if unchanged (`304` or matching
/// `ETag`/`Last-Modified`), `Ok(false)` if modified, or `Err` on HTTP/transport failure.
pub(crate) async fn revalidate_s3_object(
    ctx: &S3RequestContext<'_>,
    bucket: &str,
    key: &str,
    validator: &crate::error::RemoteValidator,
) -> Result<bool, IoError> {
    if validator.etag.is_none() && validator.last_modified.is_none() {
        return Ok(false);
    }
    let S3RequestContext {
        client,
        cfg,
        dynamic_creds,
        limiter,
        metrics,
    } = *ctx;
    let _upstream_wait = crate::upstream_wait::track_upstream_wait();
    let region_key = bucket_region_cache_key(cfg, bucket);
    let mut region = bucket_region_cache()
        .get(&region_key)
        .unwrap_or_else(|| cfg.region.clone());

    let fetch_deadline = limiter
        .map(|l| l.fetch_deadline())
        .unwrap_or_else(|| Duration::from_secs(crate::limiter::DEFAULT_UPSTREAM_FETCH_DEADLINE_SECS));
    let overall_deadline = tokio::time::Instant::now() + fetch_deadline;
    let mut region_redirected = false;
    let mut attempt = 0u32;

    loop {
        let (resolved_dynamic, fallback_error) = if !cfg.no_sign_request && !cfg.has_credentials() {
            match dynamic_creds {
                Some(dc) => match dc.resolve_dynamic_with_error(client).await {
                    Ok(creds) => (Some(creds), None),
                    Err(err) => (None, err),
                },
                None => (None, None),
            }
        } else {
            (None, None)
        };

        let permit = match limiter {
            Some(l) => Some(l.acquire_until(overall_deadline).await?),
            None => None,
        };
        if let Some(m) = metrics {
            m.remote_range_requests
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }

        let (url, host, canonical_uri) = build_s3_endpoint(bucket, key, &region, cfg);
        let range_header = Some("bytes=0-0");
        let mut req = client.get(&url).header("Range", "bytes=0-0");
        if let Some(ref etag) = validator.etag {
            req = req.header("If-None-Match", etag);
        } else if let Some(ref lm) = validator.last_modified {
            req = req.header("If-Modified-Since", lm);
        }

        if !cfg.no_sign_request {
            if cfg.has_credentials() {
                for (k, v) in sign_s3_get(&S3SignRequest {
                    access_key: &cfg.access_key,
                    secret_key: &cfg.secret_key,
                    session_token: cfg.session_token.as_deref(),
                    region: &region,
                    host: &host,
                    canonical_uri: &canonical_uri,
                    canonical_query: "",
                    range_header,
                    requester_pays: cfg.requester_pays,
                }) {
                    req = req.header(k, v);
                }
            } else if let Some(ref creds) = resolved_dynamic {
                for (k, v) in sign_s3_get(&S3SignRequest {
                    access_key: &creds.access_key,
                    secret_key: &creds.secret_key,
                    session_token: creds.session_token.as_deref(),
                    region: &region,
                    host: &host,
                    canonical_uri: &canonical_uri,
                    canonical_query: "",
                    range_header,
                    requester_pays: cfg.requester_pays,
                }) {
                    req = req.header(k, v);
                }
            } else if cfg.requester_pays {
                req = req.header("x-amz-request-payer", "requester");
            }
        } else if cfg.requester_pays {
            req = req.header("x-amz-request-payer", "requester");
        }

        let resp = match tokio::time::timeout_at(overall_deadline, req.send()).await {
            Ok(Ok(r)) => r,
            Ok(Err(e)) => {
                if let Some(p) = permit {
                    if e.is_timeout() {
                        p.on_throttle();
                    } else {
                        drop(p);
                    }
                }
                if attempt < cfg.max_retries
                    && is_retryable_transport_error(&e)
                    && crate::retry::sleep_before_retry(
                        retry_backoff_duration(attempt, None),
                        overall_deadline,
                    )
                    .await
                {
                    attempt += 1;
                    continue;
                }
                return Err(crate::error::io_error_from_reqwest(e));
            }
            Err(_) => {
                if let Some(p) = permit {
                    p.on_throttle();
                }
                return Err(crate::retry::deadline_exceeded_error(
                    fetch_deadline,
                    &crate::error::redact_http_url(&url),
                ));
            }
        };

        let status = resp.status().as_u16();
        if status == 304 {
            if let Some(p) = permit {
                p.on_success();
            }
            if region_redirected {
                bucket_region_cache().insert(region_key.clone(), region.clone());
            }
            return Ok(true);
        }
        if status == 200 || status == 206 {
            let (resp_etag, resp_lm) = crate::retry::extract_reqwest_validators(&resp);
            if region_redirected {
                bucket_region_cache().insert(region_key.clone(), region.clone());
            }
            let unchanged = crate::range_classify::matches_revalidation(
                validator,
                crate::range_classify::ValidatorHeaders {
                    etag: resp_etag.as_deref(),
                    last_modified: resp_lm.as_deref(),
                },
            );
            // Keep the origin `AimdPermit` across the bounded 206 body drain so a stalled body
            // or cancelled caller never overshoots origin concurrency (#1666).
            let drained_ok = if status == 206 && resp.content_length().is_some_and(|n| n <= 64) {
                matches!(
                    tokio::time::timeout_at(overall_deadline, resp.bytes()).await,
                    Ok(Ok(_))
                )
            } else {
                drop(resp);
                true
            };
            if let Some(p) = permit {
                if drained_ok {
                    p.on_success();
                } else {
                    drop(p);
                }
            }
            return Ok(unchanged);
        }

        if let Some(discovered) =
            discover_s3_region_redirect(status, resp.headers(), &region, region_redirected)
        {
            region = discovered;
            region_redirected = true;
            drop(permit);
            continue;
        }

        if is_retryable_status(status) {
            let has_retry_after = resp.headers().contains_key(reqwest::header::RETRY_AFTER);
            let retry_after = resp
                .headers()
                .get(reqwest::header::RETRY_AFTER)
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.trim().parse::<u64>().ok());
            // Drop the unread error response *before* releasing the origin permit and sleeping
            // so a stalled 429/503 body never holds a connection past permit release (#1666).
            drop(resp);
            if let Some(p) = permit {
                if crate::retry::is_throttle_response(status, has_retry_after) {
                    p.on_throttle();
                } else {
                    drop(p);
                }
            }
            if attempt < cfg.max_retries
                && crate::retry::sleep_before_retry(
                    retry_backoff_duration(attempt, retry_after),
                    overall_deadline,
                )
                .await
            {
                attempt += 1;
                continue;
            }
        }
        return Err(attach_credential_diagnostic(
            IoError::HttpStatus {
                status,
                url: crate::error::redact_http_url(&url),
            },
            fallback_error,
        ));
    }
}

/// List object keys matching `prefix` on S3 (`ListObjectsV2`): the first `max_keys` keys, at
/// most 100,000. Continuation tokens are followed until that many keys are read or the listing
/// is complete.
pub async fn list_s3_prefix(
    ctx: &S3RequestContext<'_>,
    bucket: &str,
    prefix: &str,
    max_keys: usize,
) -> Result<Vec<String>, IoError> {
    crate::xml::collect_listing(max_keys, |token, page_keys| async move {
        list_s3_page(ctx, bucket, prefix, token.as_deref(), page_keys).await
    })
    .await
}

async fn list_s3_page(
    ctx: &S3RequestContext<'_>,
    bucket: &str,
    prefix: &str,
    continuation_token: Option<&str>,
    page_keys: usize,
) -> Result<crate::xml::ListingPage, IoError> {
    let S3RequestContext {
        client,
        cfg,
        dynamic_creds,
        limiter,
        metrics,
    } = *ctx;
    let _upstream_wait = crate::upstream_wait::track_upstream_wait();
    let region_key = bucket_region_cache_key(cfg, bucket);
    let mut region = bucket_region_cache()
        .get(&region_key)
        .unwrap_or_else(|| cfg.region.clone());
    // Parameters stay in SigV4 canonical (byte) order.
    let continuation = continuation_token
        .map(|token| format!("continuation-token={}&", percent_encode_component(token)))
        .unwrap_or_default();
    let canonical_query = format!(
        "{continuation}encoding-type=url&list-type=2&max-keys={page_keys}&prefix={}",
        percent_encode_component(prefix)
    );

    let (resolved_dynamic, fallback_error) = if !cfg.no_sign_request && !cfg.has_credentials() {
        match dynamic_creds {
            Some(dc) => match dc.resolve_dynamic_with_error(client).await {
                Ok(creds) => (Some(creds), None),
                Err(err) => (None, err),
            },
            None => (None, None),
        }
    } else {
        (None, None)
    };

    let fetch_deadline = limiter
        .map(|l| l.fetch_deadline())
        .unwrap_or_else(|| Duration::from_secs(crate::limiter::DEFAULT_UPSTREAM_FETCH_DEADLINE_SECS));
    let overall_deadline = tokio::time::Instant::now() + fetch_deadline;

    let mut attempt = 0u32;
    let mut region_redirected = false;
    loop {
        let permit = match limiter {
            Some(l) => Some(l.acquire_until(overall_deadline).await?),
            None => None,
        };
        if let Some(m) = metrics {
            m.remote_range_requests
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let (base_url, host, canonical_uri) = build_s3_endpoint(bucket, "", &region, cfg);
        let url = format!("{base_url}?{canonical_query}");
        let mut req = client.get(&url);
        if !cfg.no_sign_request {
            if cfg.has_credentials() {
                for (k, v) in sign_s3_get_with_query(&S3SignRequest {
                    access_key: &cfg.access_key,
                    secret_key: &cfg.secret_key,
                    session_token: cfg.session_token.as_deref(),
                    region: &region,
                    host: &host,
                    canonical_uri: &canonical_uri,
                    canonical_query: &canonical_query,
                    range_header: None,
                    requester_pays: cfg.requester_pays,
                }) {
                    req = req.header(k, v);
                }
            } else if let Some(ref creds) = resolved_dynamic {
                for (k, v) in sign_s3_get_with_query(&S3SignRequest {
                    access_key: &creds.access_key,
                    secret_key: &creds.secret_key,
                    session_token: creds.session_token.as_deref(),
                    region: &region,
                    host: &host,
                    canonical_uri: &canonical_uri,
                    canonical_query: &canonical_query,
                    range_header: None,
                    requester_pays: cfg.requester_pays,
                }) {
                    req = req.header(k, v);
                }
            }
        }
        let resp = match tokio::time::timeout_at(overall_deadline, req.send()).await {
            Ok(Ok(r)) => r,
            Ok(Err(e)) => {
                if let Some(p) = permit {
                    if e.is_timeout() {
                        p.on_throttle();
                    } else {
                        drop(p);
                    }
                }
                if is_retryable_transport_error(&e)
                    && attempt < cfg.max_retries
                    && crate::retry::sleep_before_retry(
                        retry_backoff_duration(attempt, None),
                        overall_deadline,
                    )
                    .await
                {
                    attempt += 1;
                    continue;
                }
                return Err(crate::error::io_error_from_reqwest(e));
            }
            Err(_) => {
                if let Some(p) = permit {
                    p.on_throttle();
                }
                return Err(crate::retry::deadline_exceeded_error(
                    fetch_deadline,
                    &crate::error::redact_http_url(&url),
                ));
            }
        };
        let status = resp.status().as_u16();
        if let Some(new_region) =
            discover_s3_region_redirect(status, resp.headers(), &region, region_redirected)
        {
            region = new_region;
            region_redirected = true;
            drop(permit);
            continue;
        }
        if !resp.status().is_success() {
            let has_retry_after = resp.headers().contains_key(reqwest::header::RETRY_AFTER);
            let retry_after = resp
                .headers()
                .get(reqwest::header::RETRY_AFTER)
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.trim().parse::<u64>().ok());
            if let Some(p) = permit {
                if crate::retry::is_throttle_response(status, has_retry_after) {
                    p.on_throttle();
                } else {
                    drop(p);
                }
            }
            if is_retryable_status(status)
                && attempt < cfg.max_retries
                && crate::retry::sleep_before_retry(
                    retry_backoff_duration(attempt, retry_after),
                    overall_deadline,
                )
                .await
            {
                attempt += 1;
                continue;
            }
            return Err(attach_credential_diagnostic(
                IoError::HttpStatus {
                    status,
                    url: crate::error::redact_http_url(&url),
                },
                fallback_error,
            ));
        }
        let body = match tokio::time::timeout_at(
            overall_deadline,
            crate::read_response_capped(resp, crate::xml::RESPONSE_CAP),
        )
        .await
        {
            Ok(Ok(b)) => b,
            Ok(Err(e)) => return Err(e),
            Err(_) => {
                if let Some(p) = permit {
                    p.on_throttle();
                }
                return Err(crate::retry::deadline_exceeded_error(
                    fetch_deadline,
                    &crate::error::redact_http_url(&url),
                ));
            }
        };
        if let Some(p) = permit {
            p.on_success();
        }
        let page = crate::xml::bucket_listing_page(&body, crate::xml::BucketListApi::V2, Some(prefix))?;
        if region_redirected {
            bucket_region_cache().insert(region_key.clone(), region.clone());
        }
        return Ok(page);
    }
}

async fn fetch_s3_inner(
    ctx: &S3RequestContext<'_>,
    bucket: &str,
    key: &str,
    range_header: Option<&str>,
    max_bytes: Option<usize>,
    validator: Option<&crate::error::RemoteValidator>,
) -> Result<crate::error::RangeResponse, IoError> {
    let S3RequestContext {
        client,
        cfg,
        dynamic_creds,
        limiter,
        metrics,
    } = *ctx;
    let _upstream_wait = crate::upstream_wait::track_upstream_wait();
    let region_key = bucket_region_cache_key(cfg, bucket);
    let mut region = bucket_region_cache()
        .get(&region_key)
        .unwrap_or_else(|| cfg.region.clone());

    let strong_etag = validator
        .and_then(|v| v.etag.as_deref())
        .filter(|e| !e.trim_start().starts_with("W/"));

    let fetch_deadline = limiter
        .map(|l| l.fetch_deadline())
        .unwrap_or_else(|| Duration::from_secs(crate::limiter::DEFAULT_UPSTREAM_FETCH_DEADLINE_SECS));
    let overall_deadline = tokio::time::Instant::now() + fetch_deadline;
    let mut region_redirected = false;
    let mut attempt = 0u32;

    loop {
        // Resolve dynamic credentials BEFORE acquiring an AimdLimiter permit so IMDSv2/ECS
        // metadata hops never consume upstream S3 concurrency slots.
        let (resolved_dynamic, fallback_error) = if !cfg.no_sign_request && !cfg.has_credentials() {
            match dynamic_creds {
                Some(dc) => match dc.resolve_dynamic_with_error(client).await {
                    Ok(creds) => (Some(creds), None),
                    Err(err) => (None, err),
                },
                None => (None, None),
            }
        } else {
            (None, None)
        };

        let permit = match limiter {
            Some(l) => Some(l.acquire_until(overall_deadline).await?),
            None => None,
        };
        if let Some(m) = metrics {
            m.remote_range_requests
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }

        let (url, host, canonical_uri) = build_s3_endpoint(bucket, key, &region, cfg);
        let mut req = client.get(&url);
        if let Some(rng) = range_header {
            req = req.header("Range", rng);
        }
        if let Some(etag) = strong_etag {
            req = req.header("If-Match", etag);
        }

        // Sign request using static config or pre-resolved dynamic ECS/IMDSv2 creds
        if !cfg.no_sign_request {
            if cfg.has_credentials() {
                for (k, v) in sign_s3_get(&S3SignRequest {
                    access_key: &cfg.access_key,
                    secret_key: &cfg.secret_key,
                    session_token: cfg.session_token.as_deref(),
                    region: &region,
                    host: &host,
                    canonical_uri: &canonical_uri,
                    canonical_query: "",
                    range_header,
                    requester_pays: cfg.requester_pays,
                }) {
                    req = req.header(k, v);
                }
            } else if let Some(ref creds) = resolved_dynamic {
                for (k, v) in sign_s3_get(&S3SignRequest {
                    access_key: &creds.access_key,
                    secret_key: &creds.secret_key,
                    session_token: creds.session_token.as_deref(),
                    region: &region,
                    host: &host,
                    canonical_uri: &canonical_uri,
                    canonical_query: "",
                    range_header,
                    requester_pays: cfg.requester_pays,
                }) {
                    req = req.header(k, v);
                }
            } else if cfg.requester_pays {
                req = req.header("x-amz-request-payer", "requester");
            }
        } else if cfg.requester_pays {
            req = req.header("x-amz-request-payer", "requester");
        }

        let resp = match tokio::time::timeout_at(overall_deadline, req.send()).await {
            Ok(Ok(r)) => r,
            Ok(Err(e)) => {
                if let Some(p) = permit {
                    if e.is_timeout() {
                        p.on_throttle();
                    } else {
                        drop(p);
                    }
                }
                if attempt < cfg.max_retries
                    && is_retryable_transport_error(&e)
                    && crate::retry::sleep_before_retry(
                        retry_backoff_duration(attempt, None),
                        overall_deadline,
                    )
                    .await
                {
                    attempt += 1;
                    continue;
                }
                return Err(IoError::Http(e.without_url()));
            }
            Err(_) => {
                if let Some(p) = permit {
                    p.on_throttle();
                }
                return Err(crate::retry::deadline_exceeded_error(
                    fetch_deadline,
                    &crate::error::redact_http_url(&url),
                ));
            }
        };

        let status = resp.status().as_u16();
        // Automatic S3 bucket region discovery on 301 / 307 / 400 / 403 with `x-amz-bucket-region`.
        // Strictly validate region syntax to prevent SSRF/credential exfiltration via spoofed headers.
        // Must run BEFORE terminal classification so wrong-region responses redirect once.
        if let Some(discovered) =
            discover_s3_region_redirect(status, resp.headers(), &region, region_redirected)
        {
            region = discovered;
            region_redirected = true;
            drop(permit);
            continue;
        }

        let redacted_url = crate::error::redact_http_url(&url);
        let (resp_etag, resp_lm) = crate::retry::extract_reqwest_validators(&resp);
        let shape = crate::range_classify::parse_range_header_shape(range_header);
        let read_spec = crate::range_classify::ReadSpec {
            url_redacted: &redacted_url,
            shape,
            pin: crate::range_classify::PinPolicy::IfMatchWhenStrong(validator),
            max_full_response_len: max_bytes.map(|cap| cap as u64),
        };
        let head =
            crate::retry::reqwest_response_head(&resp, resp_etag.as_deref(), resp_lm.as_deref());
        let decision = match crate::range_classify::classify_read(&read_spec, &head) {
            Ok(d) => d,
            Err(err) => return Err(attach_credential_diagnostic(err, fallback_error)),
        };

        let (is_partial, content_range_total) = match decision {
            crate::range_classify::ReadDecision::Partial { total } => (true, total),
            crate::range_classify::ReadDecision::Full => (false, None),
            crate::range_classify::ReadDecision::Retryable => {
                // Transient S3 retry (429 SlowDown, 500, 502, 503 ServiceUnavailable, 504).
                // Only explicit throttling (429 or 503 with Retry-After) shrinks the per-origin AIMD limit.
                let has_retry_after = resp.headers().contains_key(reqwest::header::RETRY_AFTER);
                let retry_after = resp
                    .headers()
                    .get(reqwest::header::RETRY_AFTER)
                    .and_then(|v| v.to_str().ok())
                    .and_then(|s| s.trim().parse::<u64>().ok());
                // Drop the unread error response *before* releasing the origin permit and sleeping
                // so a stalled 429/503 body never holds a connection past permit release (#1666).
                drop(resp);
                if let Some(p) = permit {
                    if crate::retry::is_throttle_response(status, has_retry_after) {
                        p.on_throttle();
                    } else {
                        drop(p);
                    }
                }
                if attempt < cfg.max_retries
                    && crate::retry::sleep_before_retry(
                        retry_backoff_duration(attempt, retry_after),
                        overall_deadline,
                    )
                    .await
                {
                    attempt += 1;
                    continue;
                }
                return Err(attach_credential_diagnostic(
                    IoError::HttpStatus {
                        status,
                        url: redacted_url,
                    },
                    fallback_error,
                ));
            }
            crate::range_classify::ReadDecision::Unsatisfiable => {
                return Err(attach_credential_diagnostic(
                    IoError::HttpStatus {
                        status: 416,
                        url: redacted_url,
                    },
                    fallback_error,
                ));
            }
        };

        // The body can still fail after a good status line (connection reset mid-transfer)
        // or trickle past the total fetch deadline.
        let body_future = async {
            if let Some(cap) = max_bytes {
                crate::retry::read_response_capped(resp, cap).await
            } else {
                resp.bytes().await.map_err(IoError::Http)
            }
        };
        match tokio::time::timeout_at(overall_deadline, body_future).await {
            Ok(Ok(body)) => {
                if let Some(p) = permit {
                    p.on_success();
                }
                if region_redirected {
                    bucket_region_cache().insert(region_key.clone(), region.clone());
                }
                if let Some(m) = metrics {
                    m.remote_bytes_fetched
                        .fetch_add(body.len() as u64, std::sync::atomic::Ordering::Relaxed);
                }
                let total_size = if is_partial {
                    content_range_total
                } else {
                    Some(body.len() as u64)
                };
                return Ok(crate::error::RangeResponse {
                    bytes: body,
                    etag: resp_etag,
                    last_modified: resp_lm,
                    total_size,
                });
            }
            Ok(Err(IoError::ResponseTooLarge { .. }))
                if !is_partial && range_header.is_some() =>
            {
                return Err(IoError::RangeNotSupported { url: redacted_url });
            }
            Ok(Err(IoError::Http(e))) => {
                if let Some(p) = permit {
                    if e.is_timeout() {
                        p.on_throttle();
                    } else {
                        drop(p);
                    }
                }
                if attempt < cfg.max_retries
                    && is_retryable_transport_error(&e)
                    && crate::retry::sleep_before_retry(
                        retry_backoff_duration(attempt, None),
                        overall_deadline,
                    )
                    .await
                {
                    attempt += 1;
                    continue;
                }
                return Err(IoError::Http(e.without_url()));
            }
            Ok(Err(e)) => return Err(e),
            Err(_) => {
                if let Some(p) = permit {
                    p.on_throttle();
                }
                return Err(crate::retry::deadline_exceeded_error(
                    fetch_deadline,
                    &redacted_url,
                ));
            }
        }
    }
}

#[cfg(test)]
mod uri_tests {
    use super::*;

    #[test]
    fn parse_s3_uri_rejects_ssrf_and_invalid_buckets() {
        assert_eq!(parse_s3_uri("s3://sentinel-cogs/path/to/tile.tif"), Some(("sentinel-cogs", "path/to/tile.tif")));
        assert_eq!(parse_s3_uri("/vsis3/my.dotted.bucket/a.tif"), Some(("my.dotted.bucket", "a.tif")));
        for bad in [
            "s3://attacker.example?/k",
            "s3://attacker.example#/k",
            "s3://attacker.example:8443/k",
            "s3://user@attacker.example/k",
            "s3://bad..bucket/k",
            "s3://-leading-dash/k",
            "s3://ab/k",
            "s3://valid-bucket/",
        ] {
            assert!(parse_s3_uri(bad).is_none(), "expected rejection for {bad}");
        }
    }

    #[test]
    fn build_s3_endpoint_uses_path_style_for_dotted_aws_buckets() {
        let cfg = S3Config::default();
        let (url, host, canonical) = build_s3_endpoint("my.dotted.bucket", "a/b.tif", "us-west-2", &cfg);
        assert_eq!(host, "s3.us-west-2.amazonaws.com");
        assert_eq!(canonical, "/my.dotted.bucket/a/b.tif");
        assert_eq!(url, "https://s3.us-west-2.amazonaws.com/my.dotted.bucket/a/b.tif");

        // Underscored/uppercase buckets also use path-style and custom endpoints normalize host/port
        let (_, host_u, _) = build_s3_endpoint("Legacy_Bucket", "a.tif", "us-east-1", &cfg);
        assert_eq!(host_u, "s3.us-east-1.amazonaws.com");
        let ep_cfg = S3Config {
            endpoint_url: Some("https://MinIO.Local:443".into()),
            force_path_style: true,
            ..Default::default()
        };
        let (ep_url, ep_host, _) = build_s3_endpoint("bkt", "a.tif", "us-east-1", &ep_cfg);
        assert_eq!(ep_host, "minio.local");
        assert_eq!(ep_url, "https://minio.local/bkt/a.tif");

        // Region header validation blocks SSRF payloads
        assert!(is_valid_aws_region("us-west-2"));
        assert!(is_valid_aws_region("eu-central-1"));
        for bad in ["attacker.example?", "us-east-1/x#", "US-EAST-1", "a--b", "ab", ""] {
            assert!(!is_valid_aws_region(bad), "expected region rejection for {bad}");
        }
    }

    #[test]
    fn pp1_sts_endpoint_and_xml_parsing() {
        assert_eq!(
            sts_endpoint_url(None, Some("regional"), Some("us-west-2")),
            "https://sts.us-west-2.amazonaws.com"
        );
        assert_eq!(
            sts_endpoint_url(None, None, Some("eu-central-1")),
            "https://sts.eu-central-1.amazonaws.com"
        );
        assert_eq!(
            sts_endpoint_url(None, Some("legacy"), Some("us-west-2")),
            "https://sts.amazonaws.com"
        );
        assert_eq!(
            sts_endpoint_url(None, None, None),
            "https://sts.amazonaws.com"
        );
        assert_eq!(
            sts_endpoint_url(Some("http://127.0.0.1:9000"), Some("regional"), Some("us-west-2")),
            "http://127.0.0.1:9000"
        );

        let xml = r#"<AssumeRoleWithWebIdentityResponse xmlns="https://sts.amazonaws.com/doc/2011-06-15/">
            <AssumeRoleWithWebIdentityResult>
                <Credentials>
                    <AccessKeyId>ASIATESTKEY123</AccessKeyId>
                    <SecretAccessKey>sec&amp;ret/key+1</SecretAccessKey>
                    <SessionToken>tok==abc</SessionToken>
                    <Expiration>2099-01-01T00:00:00Z</Expiration>
                </Credentials>
            </AssumeRoleWithWebIdentityResult>
        </AssumeRoleWithWebIdentityResponse>"#;
        let creds = parse_sts_xml_credentials(xml).expect("valid STS XML");
        assert_eq!(creds.access_key, "ASIATESTKEY123");
        assert_eq!(creds.secret_key, "sec&ret/key+1");
        assert_eq!(creds.session_token.as_deref(), Some("tok==abc"));
        assert!(!creds.is_expired_soon());

        // EKS Pod Identity: reads AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE when plain var is unset.
        let tok_path = std::env::temp_dir().join(format!("cgz_pod_id_tok_{}", std::process::id()));
        std::fs::write(&tok_path, "pod-identity-bearer-token\n").unwrap();
        assert_eq!(
            read_container_auth_token(None, tok_path.to_str())
                .unwrap()
                .as_deref(),
            Some("pod-identity-bearer-token")
        );
        assert_eq!(
            read_container_auth_token(Some("plain-token"), tok_path.to_str())
                .unwrap()
                .as_deref(),
            Some("plain-token")
        );
        let _ = std::fs::remove_file(&tok_path);
    }

    #[tokio::test]
    async fn pp1_web_identity_exchange_posts_form_and_parses_temp_creds() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let tmp = std::env::temp_dir().join(format!("cgz_irsa_{}", std::process::id()));
        std::fs::write(&tmp, "eyJhbGciOiJSUzI1NiJ9.payload+foo/bar=\n").unwrap();

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 4096];
            let n = sock.read(&mut buf).await.unwrap();
            let req = String::from_utf8_lossy(&buf[..n]).to_string();
            assert!(req.starts_with("POST / HTTP/1.1"));
            assert!(req.contains("Action=AssumeRoleWithWebIdentity"));
            assert!(req.contains("RoleArn=arn%3Aaws%3Aiam%3A%3A123456789012%3Arole%2Fmy-role"));
            assert!(req.contains("WebIdentityToken=eyJhbGciOiJSUzI1NiJ9.payload%2Bfoo%2Fbar%3D"));
            let xml = "<AssumeRoleWithWebIdentityResponse><AssumeRoleWithWebIdentityResult><Credentials><AccessKeyId>ASIAIRSA</AccessKeyId><SecretAccessKey>SECRETIRSA</SecretAccessKey><SessionToken>TOKIRSA</SessionToken><Expiration>2099-01-01T00:00:00Z</Expiration></Credentials></AssumeRoleWithWebIdentityResult></AssumeRoleWithWebIdentityResponse>";
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/xml\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                xml.len(),
                xml
            );
            sock.write_all(resp.as_bytes()).await.unwrap();
        });

        let client = reqwest::Client::new();
        let creds = fetch_web_identity_credentials_from(
            &client,
            &format!("http://{addr}/"),
            tmp.to_str().unwrap(),
            "arn:aws:iam::123456789012:role/my-role",
            "test-sess",
        )
        .await
        .expect("IRSA creds");
        assert_eq!(creds.access_key, "ASIAIRSA");
        assert_eq!(creds.secret_key, "SECRETIRSA");
        assert_eq!(creds.session_token.as_deref(), Some("TOKIRSA"));
        srv.await.unwrap();
        let _ = std::fs::remove_file(&tmp);
    }

    #[tokio::test]
    async fn issue_939_credential_error_preserves_provider_stage_and_redacts_secrets() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let client = reqwest::Client::new();

        // 1. Missing web-identity token file -> aws-sts / token_file
        let missing = std::env::temp_dir().join(format!(
            "cgz_missing_irsa_token_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&missing);
        let err = fetch_web_identity_credentials_from(
            &client,
            "http://127.0.0.1:1/",
            missing.to_str().unwrap(),
            "arn:aws:iam::123456789012:role/test",
            "sess",
        )
        .await
        .unwrap_err();
        assert_eq!(err.provider, "aws-sts");
        assert_eq!(err.stage, "token_file");
        assert!(err.detail.contains("NotFound") || err.detail.contains("not found"), "{err}");

        // 2. Empty web-identity token file -> aws-sts / token_file
        let empty_tok = std::env::temp_dir().join(format!(
            "cgz_empty_irsa_token_{}",
            std::process::id()
        ));
        std::fs::write(&empty_tok, "   \n").unwrap();
        let err = fetch_web_identity_credentials_from(
            &client,
            "http://127.0.0.1:1/",
            empty_tok.to_str().unwrap(),
            "arn:aws:iam::123456789012:role/test",
            "sess",
        )
        .await
        .unwrap_err();
        assert_eq!(err.provider, "aws-sts");
        assert_eq!(err.stage, "token_file");
        assert!(err.detail.contains("empty"), "{err}");
        let _ = std::fs::remove_file(&empty_tok);

        // 3. STS non-2xx status -> aws-sts / status (never leaks token or echoed secret body)
        let secret_token = "SUPER_SECRET_OIDC_JWT_VALUE_939";
        let secret_body_leak = "SUPER_SECRET_BODY_ECHO_939";
        let tok_path = std::env::temp_dir().join(format!(
            "cgz_irsa_err_tok_{}",
            std::process::id()
        ));
        std::fs::write(&tok_path, secret_token).unwrap();

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            // Request 1: HTTP 403 from STS with secret in body
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 4096];
            let _ = sock.read(&mut buf).await.unwrap();
            let body = format!("<Error><Message>{secret_body_leak}</Message></Error>");
            let resp = format!(
                "HTTP/1.1 403 Forbidden\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            sock.write_all(resp.as_bytes()).await.unwrap();

            // Request 2: HTTP 200 with malformed STS XML containing a secret
            let (mut sock, _) = listener.accept().await.unwrap();
            let _ = sock.read(&mut buf).await.unwrap();
            let bad_xml = format!("<Broken>{secret_body_leak}</Broken>");
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                bad_xml.len(),
                bad_xml
            );
            sock.write_all(resp.as_bytes()).await.unwrap();

            // Request 3: ECS metadata endpoint returns 500
            let (mut sock, _) = listener.accept().await.unwrap();
            let _ = sock.read(&mut buf).await.unwrap();
            let resp = "HTTP/1.1 500 Internal Server Error\r\nContent-Length: 4\r\nConnection: close\r\n\r\nfail";
            sock.write_all(resp.as_bytes()).await.unwrap();

            // Request 4: ECS metadata endpoint returns 200 with malformed JSON
            let (mut sock, _) = listener.accept().await.unwrap();
            let _ = sock.read(&mut buf).await.unwrap();
            let resp = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}";
            sock.write_all(resp.as_bytes()).await.unwrap();
        });

        let err_status = fetch_web_identity_credentials_from(
            &client,
            &format!("http://{addr}/sts"),
            tok_path.to_str().unwrap(),
            "arn:aws:iam::123456789012:role/test",
            "sess",
        )
        .await
        .unwrap_err();
        assert_eq!(err_status.provider, "aws-sts");
        assert_eq!(err_status.stage, "status");
        assert!(err_status.detail.contains("403"), "{err_status}");
        assert!(!err_status.to_string().contains(secret_token));
        assert!(!err_status.to_string().contains(secret_body_leak));

        let err_xml = fetch_web_identity_credentials_from(
            &client,
            &format!("http://{addr}/sts"),
            tok_path.to_str().unwrap(),
            "arn:aws:iam::123456789012:role/test",
            "sess",
        )
        .await
        .unwrap_err();
        assert_eq!(err_xml.provider, "aws-sts");
        assert_eq!(err_xml.stage, "parse");
        assert!(!err_xml.to_string().contains(secret_token));
        assert!(!err_xml.to_string().contains(secret_body_leak));

        let err_ecs_status = fetch_ecs_credentials(&client, &format!("http://{addr}/ecs"))
            .await
            .unwrap_err();
        assert_eq!(err_ecs_status.provider, "aws-ecs");
        assert_eq!(err_ecs_status.stage, "status");
        assert!(err_ecs_status.detail.contains("500"), "{err_ecs_status}");

        let err_ecs_parse = fetch_ecs_credentials(&client, &format!("http://{addr}/ecs"))
            .await
            .unwrap_err();
        assert_eq!(err_ecs_parse.provider, "aws-ecs");
        assert_eq!(err_ecs_parse.stage, "parse");

        srv.await.unwrap();
        let _ = std::fs::remove_file(&tok_path);

        // 4. Subsequent anonymous S3 403 surfaces cached CredentialError in IoError::HttpStatus
        let s3_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let s3_addr = s3_listener.local_addr().unwrap();
        let s3_srv = tokio::spawn(async move {
            let (mut sock, _) = s3_listener.accept().await.unwrap();
            let mut buf = vec![0u8; 4096];
            let _ = sock.read(&mut buf).await.unwrap();
            let resp = "HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
            sock.write_all(resp.as_bytes()).await.unwrap();
        });

        let cache = Arc::new(DynamicCredsCache::default());
        *cache.cached.write() = Some(CachedDynamicCreds::Unavailable {
            retry_after: Instant::now() + Duration::from_secs(60),
            last_error: Some(err_status.clone()),
        });
        assert_eq!(cache.last_error(), Some(err_status));

        let cfg = S3Config {
            endpoint_url: Some(format!("http://{s3_addr}")),
            force_path_style: true,
            max_retries: 0,
            ..Default::default()
        };
        let io_err = fetch_s3_object_capped(
            &S3RequestContext {
                client: &client,
                cfg: &cfg,
                dynamic_creds: Some(&cache),
                limiter: None,
                metrics: None,
            },
            "priv-bucket",
            "scene.tif",
            None,
            1024,
        )
        .await
        .unwrap_err();
        match &io_err {
            IoError::HttpStatus { status, url } => {
                assert_eq!(*status, 403);
                assert!(url.contains("aws-sts/status"), "{url}");
                assert!(url.contains("403"), "{url}");
            }
            other => panic!("expected HttpStatus 403, got {other:?}"),
        }
        s3_srv.await.unwrap();
    }

    #[test]
    fn resolve_aws_region_trims_and_falls_back_consistently() {
        assert_eq!(resolve_aws_region_from(&|_| None), None);
        assert_eq!(
            resolve_aws_region_from(&|k| (k == "AWS_REGION").then(|| "  us-west-2 \n".into())),
            Some("us-west-2".to_string())
        );
        assert_eq!(
            resolve_aws_region_from(&|k| match k {
                "AWS_REGION" => Some("   ".into()),
                "AWS_DEFAULT_REGION" => Some(" eu-central-1 ".into()),
                _ => None,
            }),
            Some("eu-central-1".to_string())
        );
    }

    #[test]
    fn bucket_region_cache_enforces_lru_cap() {
        let cache = BucketRegionCache::new(MAX_BUCKET_REGION_CACHE_ENTRIES);
        for i in 0..MAX_BUCKET_REGION_CACHE_ENTRIES {
            cache.insert(format!("bucket-{i}"), format!("us-west-{}", i % 2 + 1));
        }
        assert_eq!(cache.len(), MAX_BUCKET_REGION_CACHE_ENTRIES);

        // Touch `bucket-0` so `bucket-1` becomes the least-recently-used entry.
        assert_eq!(cache.get("bucket-0").as_deref(), Some("us-west-1"));

        // Insert 100 more distinct buckets; cache must stay strictly capped at 1,024 entries.
        for i in MAX_BUCKET_REGION_CACHE_ENTRIES..(MAX_BUCKET_REGION_CACHE_ENTRIES + 100) {
            cache.insert(format!("bucket-{i}"), "eu-central-1".to_string());
        }
        assert_eq!(cache.len(), MAX_BUCKET_REGION_CACHE_ENTRIES);
        assert_eq!(
            cache.get("bucket-0").as_deref(),
            Some("us-west-1"),
            "recently accessed bucket must remain cached"
        );
        assert!(
            cache.get("bucket-1").is_none(),
            "least-recently-used bucket must be evicted"
        );
        assert_eq!(
            cache.get(&format!("bucket-{}", MAX_BUCKET_REGION_CACHE_ENTRIES + 99)).as_deref(),
            Some("eu-central-1"),
            "newest bucket must be cached"
        );
    }

    #[tokio::test]
    async fn s3_auth_diagnostic_preserves_attempt_error_across_concurrent_cache_update_1631() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::sync::oneshot;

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
            let _ = sock
                .write_all(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n")
                .await;
        });

        let cache = std::sync::Arc::new(DynamicCredsCache::default());
        let initial_err = CredentialError::new("aws-ecs", "status", "attempt-1-ecs-error");
        let later_err = CredentialError::new("aws-imds", "request", "attempt-2-imds-error");
        *cache.cached.write() = Some(CachedDynamicCreds::Unavailable {
            retry_after: Instant::now() + Duration::from_secs(60),
            last_error: Some(initial_err),
        });

        let cache_bg = std::sync::Arc::clone(&cache);
        let later_bg = later_err.clone();
        let mutator = tokio::spawn(async move {
            in_flight_rx.await.unwrap();
            *cache_bg.cached.write() = Some(CachedDynamicCreds::Unavailable {
                retry_after: Instant::now() + Duration::from_secs(60),
                last_error: Some(later_bg),
            });
            let _ = release_tx.send(());
        });

        let client = reqwest::Client::new();
        let cfg = S3Config {
            region: "us-east-1".to_string(),
            access_key: String::new(),
            secret_key: String::new(),
            session_token: None,
            endpoint_url: Some(format!("http://{addr}")),
            requester_pays: false,
            no_sign_request: false,
            force_path_style: true,
            max_retries: 0,
        };
        let err = tokio::time::timeout(Duration::from_secs(10), async {
            let err = fetch_s3_range_with_meta(
                &S3RequestContext {
                    client: &client,
                    cfg: &cfg,
                    dynamic_creds: Some(&cache),
                    limiter: None,
                    metrics: None,
                },
                "priv-bucket",
                "scene.tif",
                "bytes=0-7",
                8,
                None,
            )
            .await
            .unwrap_err();
            mutator.await.unwrap();
            srv.await.unwrap();
            err
        })
        .await
        .expect("S3 concurrent auth-diagnostic race test timed out");

        assert_eq!(cache.last_error(), Some(later_err));
        match err {
            IoError::HttpStatus { status, url } => {
                assert_eq!(status, 403);
                assert!(
                    url.contains("attempt-1-ecs-error"),
                    "expected captured attempt-1 error, got: {url}"
                );
                assert!(
                    !url.contains("attempt-2-imds-error"),
                    "must not report overwritten attempt-2 error, got: {url}"
                );
            }
            other => panic!("expected HttpStatus 403, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn s3_revalidate_206_holds_origin_permit_across_body_drain_and_drop_1666() {
        use std::sync::Arc;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;
        use crate::error::RemoteValidator;
        use crate::limiter::AimdLimiter;
        use crate::IoMetrics;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let headers_sent = Arc::new(tokio::sync::Notify::new());
        let headers_sent_srv = Arc::clone(&headers_sent);
        let srv = tokio::spawn(async move {
            let _keep_listener = &listener;
            if let Ok((mut sock, _)) = listener.accept().await {
                let mut buf = [0u8; 2048];
                let _ = sock.read(&mut buf).await;
                let hdr = "HTTP/1.1 206 Partial Content\r\nETag: \"v1\"\r\nContent-Range: bytes 0-0/10\r\nContent-Length: 1\r\n\r\n";
                let _ = sock.write_all(hdr.as_bytes()).await;
                let _ = sock.flush().await;
                headers_sent_srv.notify_one();
                // Intentionally withhold the 1-byte body to stall the drain while keeping the
                // listener and socket alive until the test aborts this task.
                std::future::pending::<()>().await;
            }
            let _ = _keep_listener;
        });

        let client = reqwest::Client::new();
        let cfg = S3Config {
            region: "us-east-1".to_string(),
            access_key: String::new(),
            secret_key: String::new(),
            session_token: None,
            endpoint_url: Some(format!("http://{addr}")),
            requester_pays: false,
            no_sign_request: true,
            force_path_style: true,
            max_retries: 0,
        };
        let limiter = Arc::new(AimdLimiter::new(1, 1));
        let metrics = Arc::new(IoMetrics::default());
        let validator = RemoteValidator {
            etag: Some("\"v1\"".into()),
            last_modified: None,
        };
        let ctx = S3RequestContext {
            client: &client,
            cfg: &cfg,
            dynamic_creds: None,
            limiter: Some(&limiter),
            metrics: Some(&metrics),
        };

        let mut reval_fut = Box::pin(revalidate_s3_object(
            &ctx,
            "test-bucket",
            "trickle.tif",
            &validator,
        ));

        tokio::select! {
            _ = &mut reval_fut => panic!("S3 revalidation should remain stalled on 1-byte body"),
            _ = headers_sent.notified() => {}
        }
        tokio::select! {
            _ = &mut reval_fut => panic!("S3 revalidation should remain stalled on 1-byte body"),
            _ = tokio::time::sleep(Duration::from_millis(30)) => {}
        }
        assert_eq!(
            limiter.in_flight(),
            1,
            "origin AimdPermit must stay held while S3 206 body drain is stalled"
        );

        drop(reval_fut);
        assert_eq!(
            limiter.in_flight(),
            0,
            "dropping stalled S3 revalidation must release origin AimdPermit immediately"
        );

        srv.abort();
    }

    #[tokio::test]
    async fn s3_revalidate_206_drain_respects_overall_deadline_and_releases_permit_1666() {
        use std::sync::Arc;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;
        use crate::error::RemoteValidator;
        use crate::limiter::AimdLimiter;
        use crate::IoMetrics;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _keep_listener = &listener;
            if let Ok((mut sock, _)) = listener.accept().await {
                let mut buf = [0u8; 2048];
                let _ = sock.read(&mut buf).await;
                let hdr = "HTTP/1.1 206 Partial Content\r\nETag: \"v1\"\r\nContent-Range: bytes 0-0/10\r\nContent-Length: 1\r\n\r\n";
                let _ = sock.write_all(hdr.as_bytes()).await;
                let _ = sock.flush().await;
                std::future::pending::<()>().await;
            }
            let _ = _keep_listener;
        });

        let client = reqwest::Client::new();
        let cfg = S3Config {
            region: "us-east-1".to_string(),
            access_key: String::new(),
            secret_key: String::new(),
            session_token: None,
            endpoint_url: Some(format!("http://{addr}")),
            requester_pays: false,
            no_sign_request: true,
            force_path_style: true,
            max_retries: 0,
        };
        let limiter = Arc::new(AimdLimiter::new(1, 1).with_fetch_deadline(Duration::from_millis(120)));
        let metrics = Arc::new(IoMetrics::default());
        let validator = RemoteValidator {
            etag: Some("\"v1\"".into()),
            last_modified: None,
        };
        let ctx = S3RequestContext {
            client: &client,
            cfg: &cfg,
            dynamic_creds: None,
            limiter: Some(&limiter),
            metrics: Some(&metrics),
        };

        let unchanged = tokio::time::timeout(
            Duration::from_secs(5),
            revalidate_s3_object(&ctx, "test-bucket", "deadline.tif", &validator),
        )
        .await
        .expect("S3 206 body drain must be bounded by overall_deadline")
        .expect("matching ETag 206 with timed-out drain should still return Ok(true)");

        assert!(unchanged);
        assert_eq!(
            limiter.in_flight(),
            0,
            "origin AimdPermit must be released after bounded S3 206 drain timeout"
        );

        srv.abort();
    }

    #[tokio::test]
    async fn s3_503_stalled_error_body_drops_connection_and_releases_permit_before_retry_1666() {
        use std::sync::Arc;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;
        use tokio::sync::oneshot;
        use crate::IoMetrics;
        use crate::limiter::AimdLimiter;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (first_conn_closed_tx, first_conn_closed_rx) = oneshot::channel::<()>();
        let srv = tokio::spawn(async move {
            let _keep_listener = &listener;

            // Attempt 1: send 503 with Retry-After and an unread stalled body; verify the client
            // drops the response (closing the connection) before releasing the permit & retrying.
            let (mut sock1, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 2048];
            let _ = sock1.read(&mut buf).await;
            let hdr503 = "HTTP/1.1 503 Service Unavailable\r\nRetry-After: 0\r\nContent-Length: 1024\r\n\r\n";
            let _ = sock1.write_all(hdr503.as_bytes()).await;
            let _ = sock1.flush().await;
            tokio::spawn(async move {
                let mut eof = [0u8; 16];
                if let Ok(0) | Err(_) = sock1.read(&mut eof).await {
                    let _ = first_conn_closed_tx.send(());
                }
            });

            // Attempt 2: fresh connection returns 206 Partial Content.
            let (mut sock2, _) = listener.accept().await.unwrap();
            let _ = sock2.read(&mut buf).await;
            let resp206 = "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 0-3/4\r\nContent-Length: 4\r\n\r\nABCD";
            let _ = sock2.write_all(resp206.as_bytes()).await;
            let _ = sock2.flush().await;

            std::future::pending::<()>().await;
            #[allow(unreachable_code)]
            let _ = _keep_listener;
        });

        let client = reqwest::Client::new();
        let cfg = S3Config {
            region: "us-east-1".to_string(),
            access_key: String::new(),
            secret_key: String::new(),
            session_token: None,
            endpoint_url: Some(format!("http://{addr}")),
            requester_pays: false,
            no_sign_request: true,
            force_path_style: true,
            max_retries: 1,
        };
        let limiter = Arc::new(AimdLimiter::new(1, 1));
        let metrics = Arc::new(IoMetrics::default());
        let ctx = S3RequestContext {
            client: &client,
            cfg: &cfg,
            dynamic_creds: None,
            limiter: Some(&limiter),
            metrics: Some(&metrics),
        };

        let rr = tokio::time::timeout(
            Duration::from_secs(5),
            fetch_s3_range_with_meta(&ctx, "test-bucket", "retry.tif", "bytes=0-3", 4, None),
        )
        .await
        .expect("S3 503 retry test timed out")
        .expect("second attempt should succeed with 206");

        assert_eq!(rr.bytes.as_ref(), b"ABCD");
        assert_eq!(limiter.in_flight(), 0);
        assert_eq!(limiter.throttle_events(), 1);
        tokio::time::timeout(Duration::from_secs(2), first_conn_closed_rx)
            .await
            .expect("unread 503 response connection was not closed before retry")
            .expect("connection-closed notifier dropped unexpectedly");

        srv.abort();
    }

    #[tokio::test]
    async fn s3_get_range_check_headers_redacts_url_in_source_changed_error() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 2048];
            let _ = sock.read(&mut buf).await;
            let resp = concat!(
                "HTTP/1.1 206 Partial Content\r\n",
                "ETag: \"etag-new\"\r\n",
                "Content-Range: bytes 0-3/100\r\n",
                "Content-Length: 4\r\n",
                "\r\n",
                "ABCD",
            );
            let _ = sock.write_all(resp.as_bytes()).await;
        });

        let client = reqwest::Client::new();
        let cfg = S3Config {
            region: "us-east-1".to_string(),
            access_key: String::new(),
            secret_key: String::new(),
            session_token: None,
            endpoint_url: Some(format!("http://user:supersecret@{addr}")),
            requester_pays: false,
            no_sign_request: true,
            force_path_style: true,
            max_retries: 0,
        };
        let validator = crate::error::RemoteValidator {
            etag: Some("\"etag-old\"".to_string()),
            last_modified: None,
        };
        let err = tokio::time::timeout(Duration::from_secs(10), async {
            let err = fetch_s3_range_with_meta(
                &S3RequestContext {
                    client: &client,
                    cfg: &cfg,
                    dynamic_creds: None,
                    limiter: None,
                    metrics: None,
                },
                "priv-bucket",
                "scene.tif",
                "bytes=0-3",
                4,
                Some(&validator),
            )
            .await
            .unwrap_err();
            srv.await.unwrap();
            err
        })
        .await
        .expect("S3 validator redaction test timed out");

        match err {
            IoError::SourceChanged { url } => {
                assert!(
                    !url.contains("supersecret") && !url.contains("user:"),
                    "expected credentials/query to be redacted in SourceChanged url, got: {url}"
                );
                assert!(
                    url.contains("/priv-bucket/scene.tif"),
                    "expected bucket/key path preserved in redacted url, got: {url}"
                );
            }
            other => panic!("expected SourceChanged, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn s3_shrunk_validated_object_416_with_changed_etag_returns_source_changed_1901() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 2048];
            let _ = sock.read(&mut buf).await;
            let resp = "HTTP/1.1 416 Range Not Satisfiable\r\n\
                ETag: \"v2\"\r\n\
                Content-Range: bytes */64\r\n\
                Content-Length: 0\r\n\
                Connection: close\r\n\r\n";
            let _ = sock.write_all(resp.as_bytes()).await;
            let _ = sock.flush().await;
        });

        let cfg = S3Config {
            endpoint_url: Some(format!("http://{addr}")),
            region: "us-east-1".into(),
            force_path_style: true,
            no_sign_request: true,
            max_retries: 0,
            ..Default::default()
        };
        let client = reqwest::Client::new();
        let validator = crate::error::RemoteValidator {
            etag: Some("\"v1\"".into()),
            last_modified: None,
        };

        let err = fetch_s3_range_with_meta(
            &S3RequestContext {
                client: &client,
                cfg: &cfg,
                dynamic_creds: None,
                limiter: None,
                metrics: None,
            },
            "test-bucket",
            "shrunk.tif",
            "bytes=4096-8191",
            4096,
            Some(&validator),
        )
        .await
        .unwrap_err();
        srv.await.unwrap();

        assert!(
            matches!(err, IoError::SourceChanged { .. }),
            "expected SourceChanged on S3 416 with changed ETag, got {err:?}"
        );
    }

    #[tokio::test]
    async fn s3_bare_416_under_strong_etag_pin_returns_http_status_416_1901() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 2048];
            let _ = sock.read(&mut buf).await;
            let resp = "HTTP/1.1 416 Range Not Satisfiable\r\n\
                Content-Range: bytes */64\r\n\
                Content-Length: 0\r\n\
                Connection: close\r\n\r\n";
            let _ = sock.write_all(resp.as_bytes()).await;
            let _ = sock.flush().await;
        });

        let cfg = S3Config {
            endpoint_url: Some(format!("http://{addr}")),
            region: "us-east-1".into(),
            force_path_style: true,
            no_sign_request: true,
            max_retries: 0,
            ..Default::default()
        };
        let client = reqwest::Client::new();
        let validator = crate::error::RemoteValidator {
            etag: Some("\"v1\"".into()),
            last_modified: None,
        };

        let err = fetch_s3_range_with_meta(
            &S3RequestContext {
                client: &client,
                cfg: &cfg,
                dynamic_creds: None,
                limiter: None,
                metrics: None,
            },
            "test-bucket",
            "truncated.tif",
            "bytes=4096-8191",
            4096,
            Some(&validator),
        )
        .await
        .unwrap_err();
        srv.await.unwrap();

        assert!(
            matches!(err, IoError::HttpStatus { status: 416, .. }),
            "expected HttpStatus 416 on bare S3 416 under strong ETag pin, got {err:?}"
        );
    }

    #[tokio::test]
    async fn s3_mixed_case_and_unparseable_range_headers_reject_200_1901() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            for _ in 0..2 {
                let (mut sock, _) = listener.accept().await.unwrap();
                let mut buf = [0u8; 2048];
                let _ = sock.read(&mut buf).await;
                let resp = "HTTP/1.1 200 OK\r\n\
                    Content-Length: 10\r\n\
                    Connection: close\r\n\r\n\
                    0123456789";
                let _ = sock.write_all(resp.as_bytes()).await;
                let _ = sock.flush().await;
            }
        });

        let cfg = S3Config {
            endpoint_url: Some(format!("http://{addr}")),
            region: "us-east-1".into(),
            force_path_style: true,
            no_sign_request: true,
            max_retries: 0,
            ..Default::default()
        };
        let client = reqwest::Client::new();
        let ctx = S3RequestContext {
            client: &client,
            cfg: &cfg,
            dynamic_creds: None,
            limiter: None,
            metrics: None,
        };

        for rng in ["Bytes=5-9", "items=0-9"] {
            let err = fetch_s3_object_capped(&ctx, "test-bucket", "obj.bin", Some(rng), 1024)
                .await
                .unwrap_err();
            assert!(
                matches!(err, IoError::RangeNotSupported { .. }),
                "expected RangeNotSupported for Range: {rng:?} on 200 OK, got {err:?}"
            );
        }

        srv.await.unwrap();
    }
}
