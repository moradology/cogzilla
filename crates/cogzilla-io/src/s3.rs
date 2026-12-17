use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use hmac::{Hmac, Mac};
use parking_lot::Mutex;
use sha2::{Digest, Sha256};

use crate::env_parse::{env_falsy, env_truthy};
use crate::error::IoError;
pub use crate::retry::{is_retryable_status, is_retryable_transport_error, retry_backoff_duration};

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

/// `[request, status, body]` stage names for [`fetch_credential_text`].
pub(crate) const CREDENTIAL_FETCH_STAGES: [&str; 3] = ["request", "status", "body"];

/// Send a credential-endpoint request and return its body text, mapping send failures, non-2xx
/// status (`"{endpoint} returned HTTP {code}"`), and body-read failures to `CredentialError`s
/// tagged with `provider` and the matching entry of `stages` (`[request, status, body]`).
pub(crate) async fn fetch_credential_text(
    req: reqwest::RequestBuilder,
    provider: &'static str,
    stages: [&'static str; 3],
    endpoint: &str,
) -> Result<String, CredentialError> {
    let [request_stage, status_stage, body_stage] = stages;
    let resp = req
        .send()
        .await
        .map_err(|e| CredentialError::new(provider, request_stage, format_reqwest_error(e)))?;
    if !resp.status().is_success() {
        return Err(CredentialError::new(
            provider,
            status_stage,
            format!("{endpoint} returned HTTP {}", resp.status().as_u16()),
        ));
    }
    resp.text()
        .await
        .map_err(|e| CredentialError::new(provider, body_stage, format_reqwest_error(e)))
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
    fn ensure_valid(self, provider: &'static str) -> Result<Self, CredentialError> {
        if self.expires_at.is_some_and(|exp| exp <= Instant::now()) {
            return Err(CredentialError::new(
                provider,
                "expiration",
                "credentials have expired",
            ));
        }
        Ok(self)
    }

    /// True once the credential has actually expired (no refresh margin).
    pub fn is_expired(&self) -> bool {
        self.expires_at.is_some_and(|exp| exp <= Instant::now())
    }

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
        if cfg.has_credentials()
            || cfg.endpoint_url.is_some()
            || cfg.requester_pays
            || cfg.no_sign_request
        {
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

/// Dynamic credential cache supporting ECS container metadata (`AWS_CONTAINER_CREDENTIALS_*`)
/// and EC2 IMDSv2 (`169.254.169.254`), with singleflighted TTL refresh.
#[derive(Default)]
pub struct DynamicCredsCache(crate::cloud::SingleflightExpiringCache<AwsCredentials>);

impl std::fmt::Debug for DynamicCredsCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DynamicCredsCache").finish_non_exhaustive()
    }
}

impl DynamicCredsCache {
    /// Return the most recent dynamic credential fetch error recorded during negative caching,
    /// if any.
    pub fn last_error(&self) -> Option<CredentialError> {
        self.0.last_error()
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
        self.0
            .get_or_refresh(
                "AWS dynamic credential",
                |c, now| {
                    c.expires_at
                        .is_none_or(|exp| now + Duration::from_secs(60) < exp)
                },
                |c| c.expires_at,
                || async {
                    let mut last_error: Option<CredentialError> = None;

                    // 1. ECS Task Role / EKS Pod Identity (AWS_CONTAINER_CREDENTIALS_RELATIVE_URI or FULL_URI)
                    let ecs_url = match std::env::var("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI") {
                        Ok(rel) if !rel.trim().is_empty() => {
                            Some(format!("http://169.254.170.2{}", rel.trim()))
                        }
                        _ => std::env::var("AWS_CONTAINER_CREDENTIALS_FULL_URI")
                            .ok()
                            .filter(|s| !s.trim().is_empty()),
                    };
                    if let Some(url) = ecs_url {
                        match fetch_ecs_credentials(client, &url).await {
                            Ok(creds) => return Ok(Some(creds)),
                            Err(err) => last_error = Some(err),
                        }
                    }

                    // 2. Web Identity Token / EKS IRSA (AWS_WEB_IDENTITY_TOKEN_FILE + AWS_ROLE_ARN)
                    match fetch_web_identity_credentials(client).await {
                        Ok(Some(creds)) => return Ok(Some(creds)),
                        Ok(None) => {}
                        Err(err) => last_error = Some(err),
                    }

                    // 3. EC2 IMDSv2 (only when not explicitly disabled via AWS_EC2_METADATA_DISABLED=true)
                    if !env_truthy("AWS_EC2_METADATA_DISABLED") {
                        match fetch_imds_v2_credentials(client).await {
                            Ok(creds) => return Ok(Some(creds)),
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
                },
            )
            .await
    }
}

static S3_CRED_FILE_READ_SEM: std::sync::LazyLock<Arc<tokio::sync::Semaphore>> =
    std::sync::LazyLock::new(|| Arc::new(tokio::sync::Semaphore::new(4)));

async fn read_container_auth_token_async(
    token_env: Option<&str>,
    token_file_env: Option<&str>,
) -> Result<Option<String>, CredentialError> {
    if let Some(tok) = token_env.map(str::trim).filter(|s| !s.is_empty()) {
        return Ok(Some(tok.to_string()));
    }
    let Some(path) = token_file_env.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    let permit = Arc::clone(&*S3_CRED_FILE_READ_SEM)
        .acquire_owned()
        .await
        .map_err(|_| {
            CredentialError::new(
                "aws-ecs",
                "token_file",
                "credential file reader semaphore closed",
            )
        })?;
    let path_owned = path.to_string();
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        read_container_auth_token(None, Some(&path_owned))
    })
    .await
    .map_err(|e| {
        CredentialError::new(
            "aws-ecs",
            "token_file",
            format!("container authorization token reader task failed: {e}"),
        )
    })?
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
            format!(
                "failed to read container authorization token file: {}",
                e.kind()
            ),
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
    if let Some(tok) =
        read_container_auth_token_async(tok_env.as_deref(), tok_file.as_deref()).await?
    {
        req = req.header("Authorization", tok);
    }
    let body = fetch_credential_text(
        req,
        "aws-ecs",
        CREDENTIAL_FETCH_STAGES,
        "ECS metadata endpoint",
    )
    .await?;
    parse_aws_json_credentials(&body)
        .ok_or_else(|| {
            CredentialError::new(
                "aws-ecs",
                "parse",
                "malformed ECS JSON response (missing AccessKeyId or SecretAccessKey)",
            )
        })?
        .ensure_valid("aws-ecs")
}

/// AWS DNS suffix for a region: China regions (`cn-*`) use `amazonaws.com.cn`.
pub(crate) fn aws_dns_suffix(region: &str) -> &'static str {
    if region.starts_with("cn-") {
        "amazonaws.com.cn"
    } else {
        "amazonaws.com"
    }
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
    if !is_legacy && let Some(r) = region.map(str::trim).filter(|s| !s.is_empty()) {
        return format!("https://sts.{r}.{}", aws_dns_suffix(r));
    }
    "https://sts.amazonaws.com".to_string()
}

use cogzilla_rt::text::{percent_encode_component, percent_encode_path};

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
    let permit = Arc::clone(&*S3_CRED_FILE_READ_SEM)
        .acquire_owned()
        .await
        .map_err(|_| {
            CredentialError::new(
                "aws-sts",
                "token_file",
                "credential file reader semaphore closed",
            )
        })?;
    let token_file_owned = token_file.to_string();
    let token = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        std::fs::read_to_string(&token_file_owned)
    })
    .await
    .map_err(|e| {
        CredentialError::new(
            "aws-sts",
            "token_file",
            format!("web identity token reader task failed: {e}"),
        )
    })?
    .map_err(|e| {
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
    let body = crate::cloud::read_response_capped(resp, crate::xml::RESPONSE_CAP)
        .await
        .map_err(|e| CredentialError::new("aws-sts", "body", e.to_string()))?;
    std::str::from_utf8(&body)
        .ok()
        .and_then(parse_sts_xml_credentials)
        .ok_or_else(|| CredentialError::new("aws-sts", "parse", "invalid STS credentials XML"))?
        .ensure_valid("aws-sts")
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
    let imds_token = fetch_credential_text(
        client
            .put("http://169.254.169.254/latest/api/token")
            .header("X-aws-ec2-metadata-token-ttl-seconds", "21600")
            .timeout(Duration::from_millis(500)),
        "aws-imds",
        ["imds_token_request", "imds_token_status", "imds_token_body"],
        "IMDSv2 token endpoint",
    )
    .await?;

    let role_text = fetch_credential_text(
        client
            .get("http://169.254.169.254/latest/meta-data/iam/security-credentials/")
            .header("X-aws-ec2-metadata-token", &imds_token)
            .timeout(Duration::from_millis(500)),
        "aws-imds",
        ["imds_role_request", "imds_role_status", "imds_role_body"],
        "IMDSv2 role endpoint",
    )
    .await?;
    let role = role_text
        .lines()
        .next()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            CredentialError::new(
                "aws-imds",
                "imds_role_parse",
                "empty IAM role name from IMDSv2",
            )
        })?;

    let body = fetch_credential_text(
        client
            .get(format!(
                "http://169.254.169.254/latest/meta-data/iam/security-credentials/{role}"
            ))
            .header("X-aws-ec2-metadata-token", &imds_token)
            .timeout(Duration::from_millis(500)),
        "aws-imds",
        ["imds_creds_request", "imds_creds_status", "imds_creds_body"],
        "IMDSv2 credentials endpoint",
    )
    .await?;
    parse_aws_json_credentials(&body)
        .ok_or_else(|| {
            CredentialError::new(
                "aws-imds",
                "parse",
                "malformed IMDSv2 JSON response (missing AccessKeyId or SecretAccessKey)",
            )
        })?
        .ensure_valid("aws-imds")
}

/// Parse AWS ECS / IMDSv2 / credential-process JSON responses
/// (`AccessKeyId`, `SecretAccessKey`, `Token`/`SessionToken`, `Expiration`).
pub fn parse_aws_json_credentials(body: &str) -> Option<AwsCredentials> {
    let body = body.strip_prefix('\u{feff}').unwrap_or(body);
    let value: serde_json::Value = serde_json::from_str(body).ok()?;
    let object = value.as_object()?;
    let get_str = |key: &str| object.get(key).and_then(serde_json::Value::as_str);

    let access_key = get_str("AccessKeyId")?.to_owned();
    let secret_key = get_str("SecretAccessKey")?.to_owned();
    let session_token = get_str("Token")
        .filter(|s| !s.is_empty())
        .or_else(|| get_str("SessionToken").filter(|s| !s.is_empty()))
        .map(str::to_owned);
    let ttl_secs = get_str("Expiration")
        .and_then(parse_iso8601_utc_epoch)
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
    let (ns, date_only) = cogzilla_raster::datetime::parse_rfc3339_to_utc_ns(s)?;
    if date_only || ns < 0 {
        return None;
    }
    u64::try_from(ns / cogzilla_raster::datetime::NS_PER_SEC).ok()
}

/// Maximum number of `(endpoint, bucket) -> region` entries retained in [`BucketRegionCache`].
const MAX_BUCKET_REGION_CACHE_ENTRIES: usize = 1024;

/// Bounded LRU cache mapping `(endpoint, bucket) -> discovered AWS region`, newest first.
#[derive(Default)]
struct BucketRegionLru {
    entries: std::collections::HashMap<String, (String, u64)>,
    clock: u64,
}

pub struct BucketRegionCache {
    state: Mutex<BucketRegionLru>,
    cap: usize,
}

impl std::fmt::Debug for BucketRegionCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BucketRegionCache")
            .field("len", &self.len())
            .field("cap", &self.cap)
            .finish()
    }
}

impl BucketRegionCache {
    pub fn new(cap: usize) -> Self {
        Self {
            state: Mutex::default(),
            cap: cap.max(1),
        }
    }

    pub fn get(&self, key: &str) -> Option<String> {
        let mut state = self.state.lock();
        state.clock = state.clock.wrapping_add(1);
        let tick = state.clock;
        let entry = state.entries.get_mut(key)?;
        entry.1 = tick;
        Some(entry.0.clone())
    }

    pub fn insert(&self, key: String, region: String) {
        let mut state = self.state.lock();
        state.clock = state.clock.wrapping_add(1);
        let tick = state.clock;
        if let Some(entry) = state.entries.get_mut(&key) {
            entry.0 = region;
            entry.1 = tick;
            return;
        }
        if state.entries.len() >= self.cap
            && let Some(victim) = state
                .entries
                .iter()
                .min_by_key(|(_, (_, ts))| *ts)
                .map(|(k, _)| k.clone())
        {
            state.entries.remove(&victim);
        }
        state.entries.insert(key, (region, tick));
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.state.lock().entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.state.lock().entries.is_empty()
    }

    pub fn clear(&self) {
        let mut state = self.state.lock();
        state.entries.clear();
        state.clock = 0;
    }

    #[cfg(all(test, unix))]
    pub(crate) fn with_shard_write_lock_for_test(&self, _key: &str, f: impl FnOnce()) {
        let _guard = self.state.lock();
        f();
    }
}

/// Global bounded LRU cache mapping `(endpoint, bucket) -> discovered AWS region` (populated
/// automatically whenever S3 returns `301`/`307`/`400`/`403` with `x-amz-bucket-region`).
///
/// Fork-safe: checks the owning process ID atomically before touching any cache
/// lock. After `fork()`, a child process swaps in a fresh cache and intentionally leaks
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
            (
                format!("{scheme}://{host}{canonical_uri}"),
                host,
                canonical_uri,
            )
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
        let host = format!("s3.{region}.{}", aws_dns_suffix(region));
        let canonical_uri = format!("/{bucket}{encoded_key}");
        (
            format!("https://{host}{canonical_uri}"),
            host,
            canonical_uri,
        )
    } else {
        let host = format!("{bucket}.s3.{region}.{}", aws_dns_suffix(region));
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

    let k_date = hmac_sha256(
        format!("AWS4{secret_key}").as_bytes(),
        date_stamp.as_bytes(),
    );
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
    fetch_s3_inner(
        ctx,
        bucket,
        key,
        Some(range_header),
        Some(max_bytes),
        validator,
    )
    .await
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

async fn resolve_s3_dynamic_creds(
    cfg: &S3Config,
    dynamic_creds: Option<&Arc<DynamicCredsCache>>,
    client: &reqwest::Client,
) -> (Option<AwsCredentials>, Option<CredentialError>) {
    if !cfg.no_sign_request
        && !cfg.has_credentials()
        && let Some(dc) = dynamic_creds
    {
        return match dc.resolve_dynamic_with_error(client).await {
            Ok(creds) => (Some(creds), None),
            Err(err) => (None, err),
        };
    }
    (None, None)
}

fn s3_fetch_deadline(
    limiter: Option<&Arc<crate::limiter::AimdLimiter>>,
) -> (Duration, tokio::time::Instant) {
    let fetch_deadline = limiter.map(|l| l.fetch_deadline()).unwrap_or_else(|| {
        Duration::from_secs(crate::limiter::DEFAULT_UPSTREAM_FETCH_DEADLINE_SECS)
    });
    (fetch_deadline, tokio::time::Instant::now() + fetch_deadline)
}

#[allow(clippy::too_many_arguments)]
fn apply_s3_auth_headers(
    mut req: reqwest::RequestBuilder,
    cfg: &S3Config,
    resolved_dynamic: Option<&AwsCredentials>,
    region: &str,
    host: &str,
    canonical_uri: &str,
    canonical_query: &str,
    range_header: Option<&str>,
    unsigned_requester_pays: bool,
) -> reqwest::RequestBuilder {
    let creds = if cfg.no_sign_request {
        None
    } else if cfg.has_credentials() {
        Some((
            cfg.access_key.as_str(),
            cfg.secret_key.as_str(),
            cfg.session_token.as_deref(),
        ))
    } else {
        resolved_dynamic.map(|c| {
            (
                c.access_key.as_str(),
                c.secret_key.as_str(),
                c.session_token.as_deref(),
            )
        })
    };
    if let Some((access_key, secret_key, session_token)) = creds {
        for (k, v) in sign_s3_get_with_query(&S3SignRequest {
            access_key,
            secret_key,
            session_token,
            region,
            host,
            canonical_uri,
            canonical_query,
            range_header,
            requester_pays: cfg.requester_pays,
        }) {
            req = req.header(k, v);
        }
    } else if unsigned_requester_pays && cfg.requester_pays {
        req = req.header("x-amz-request-payer", "requester");
    }
    req
}

struct S3AttemptState {
    region_key: String,
    region: String,
    region_redirected: bool,
    fetch_deadline: Duration,
    overall_deadline: tokio::time::Instant,
    attempt: u32,
}

struct S3AttemptResponse<'a> {
    resp: reqwest::Response,
    permit: Option<crate::limiter::AimdPermit<'a>>,
    redacted_url: String,
    fallback_error: Option<CredentialError>,
}

impl S3AttemptState {
    fn new(ctx: &S3RequestContext<'_>, bucket: &str) -> Self {
        let region_key = bucket_region_cache_key(ctx.cfg, bucket);
        let region = bucket_region_cache()
            .get(&region_key)
            .unwrap_or_else(|| ctx.cfg.region.clone());
        let (fetch_deadline, overall_deadline) = s3_fetch_deadline(ctx.limiter);
        Self {
            region_key,
            region,
            region_redirected: false,
            fetch_deadline,
            overall_deadline,
            attempt: 0,
        }
    }

    fn record_region_if_redirected(&self) {
        if self.region_redirected {
            bucket_region_cache().insert(self.region_key.clone(), self.region.clone());
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn send_once<'a>(
        &mut self,
        ctx: &S3RequestContext<'a>,
        bucket: &str,
        key: &str,
        canonical_query: &str,
        range_header: Option<&str>,
        sign_range: bool,
        add_headers: impl Fn(reqwest::RequestBuilder) -> reqwest::RequestBuilder,
    ) -> Result<S3AttemptResponse<'a>, IoError> {
        loop {
            let (resolved_dynamic, fallback_error) = tokio::time::timeout_at(
                self.overall_deadline,
                resolve_s3_dynamic_creds(ctx.cfg, ctx.dynamic_creds, ctx.client),
            )
            .await
            .map_err(|_| {
                IoError::UpstreamTimeout(format!(
                    "S3 credential refresh for s3://{bucket}/{key} exceeded total deadline of {:.2}s",
                    self.fetch_deadline.as_secs_f64()
                ))
            })?;
            let permit = match ctx.limiter {
                Some(l) => Some(l.acquire_until(self.overall_deadline).await?),
                None => None,
            };
            if let Some(m) = ctx.metrics {
                m.remote_range_requests
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            let (base_url, host, canonical_uri) =
                build_s3_endpoint(bucket, key, &self.region, ctx.cfg);
            let url = if canonical_query.is_empty() {
                base_url
            } else {
                format!("{base_url}?{canonical_query}")
            };
            let redacted_url = crate::error::redact_http_url(&url);
            let req = add_headers(ctx.client.get(&url));
            let req = apply_s3_auth_headers(
                req,
                ctx.cfg,
                resolved_dynamic.as_ref(),
                &self.region,
                &host,
                &canonical_uri,
                canonical_query,
                range_header,
                sign_range,
            );
            let attempt_ctx = self.attempt_ctx(redacted_url, ctx.metrics);
            let (resp, permit) =
                match crate::retry::send_with_deadline(req, permit, &attempt_ctx).await {
                    Ok(response) => response,
                    Err(error) => {
                        self.retry(error, ctx.cfg.max_retries).await?;
                        continue;
                    }
                };
            let status = resp.status().as_u16();
            if let Some(discovered) = discover_s3_region_redirect(
                status,
                resp.headers(),
                &self.region,
                self.region_redirected,
            ) {
                self.region = discovered;
                self.region_redirected = true;
                drop(permit);
                continue;
            }
            return Ok(S3AttemptResponse {
                resp,
                permit,
                redacted_url: attempt_ctx.redacted_url,
                fallback_error,
            });
        }
    }

    async fn retry(
        &mut self,
        error: crate::retry::AttemptError,
        max_retries: u32,
    ) -> Result<(), IoError> {
        error
            .retry(self.attempt, max_retries, self.overall_deadline)
            .await?;
        self.attempt += 1;
        Ok(())
    }

    fn attempt_ctx<'a>(
        &self,
        redacted_url: String,
        metrics: Option<&'a crate::error::IoMetrics>,
    ) -> crate::retry::AttemptContext<'a> {
        crate::retry::AttemptContext {
            attempt: self.attempt,
            fetch_deadline: self.fetch_deadline,
            overall_deadline: self.overall_deadline,
            redacted_url,
            metrics,
        }
    }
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
    let _upstream_wait = crate::upstream_wait::track_upstream_wait();
    let mut state = S3AttemptState::new(ctx, bucket);
    loop {
        let S3AttemptResponse {
            resp,
            permit,
            redacted_url,
            fallback_error,
        } = state
            .send_once(ctx, bucket, key, "", Some("bytes=0-0"), true, |req| {
                let req = req.header("Range", "bytes=0-0");
                if let Some(ref etag) = validator.etag {
                    req.header("If-None-Match", etag)
                } else if let Some(ref lm) = validator.last_modified {
                    req.header("If-Modified-Since", lm)
                } else {
                    req
                }
            })
            .await?;

        let attempt_ctx = state.attempt_ctx(redacted_url, None);
        match crate::retry::finish_revalidation_response(resp, permit, validator, attempt_ctx).await
        {
            Ok(unchanged) => {
                state.record_region_if_redirected();
                return Ok(unchanged);
            }
            Err(error) => state
                .retry(error, ctx.cfg.max_retries)
                .await
                .map_err(|e| attach_credential_diagnostic(e, fallback_error))?,
        }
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
    // Parameters stay in SigV4 canonical (byte) order.
    let continuation = continuation_token
        .map(|token| format!("continuation-token={}&", percent_encode_component(token)))
        .unwrap_or_default();
    let canonical_query = format!(
        "{continuation}encoding-type=url&list-type=2&max-keys={page_keys}&prefix={}",
        percent_encode_component(prefix)
    );
    let body = fetch_s3_query_inner(
        ctx,
        bucket,
        "",
        &canonical_query,
        None,
        false,
        Some(crate::xml::RESPONSE_CAP),
        None,
    )
    .await?
    .bytes;
    crate::xml::bucket_listing_page(&body, crate::xml::BucketListApi::V2, Some(prefix))
}

async fn fetch_s3_inner(
    ctx: &S3RequestContext<'_>,
    bucket: &str,
    key: &str,
    range_header: Option<&str>,
    max_bytes: Option<usize>,
    validator: Option<&crate::error::RemoteValidator>,
) -> Result<crate::error::RangeResponse, IoError> {
    fetch_s3_query_inner(
        ctx,
        bucket,
        key,
        "",
        range_header,
        true,
        max_bytes,
        validator,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn fetch_s3_query_inner(
    ctx: &S3RequestContext<'_>,
    bucket: &str,
    key: &str,
    canonical_query: &str,
    range_header: Option<&str>,
    sign_range: bool,
    max_bytes: Option<usize>,
    validator: Option<&crate::error::RemoteValidator>,
) -> Result<crate::error::RangeResponse, IoError> {
    let _upstream_wait = crate::upstream_wait::track_upstream_wait();
    let strong_etag = validator.and_then(crate::error::RemoteValidator::strong_etag);
    let shape = crate::range_classify::parse_range_header_shape(range_header);
    let mut state = S3AttemptState::new(ctx, bucket);
    loop {
        let S3AttemptResponse {
            resp,
            permit,
            redacted_url,
            fallback_error,
        } = state
            .send_once(
                ctx,
                bucket,
                key,
                canonical_query,
                range_header,
                sign_range,
                |mut req| {
                    if let Some(rng) = range_header {
                        req = req.header("Range", rng);
                    }
                    if let Some(etag) = strong_etag {
                        req = req.header("If-Match", etag);
                    }
                    req
                },
            )
            .await?;

        let attempt_ctx = state.attempt_ctx(redacted_url, ctx.metrics);
        match crate::retry::finish_classified_get_response(
            resp,
            permit,
            shape,
            validator,
            max_bytes.map(|cap| cap as u64),
            max_bytes,
            None,
            attempt_ctx,
        )
        .await
        {
            Ok(rr) => {
                state.record_region_if_redirected();
                return Ok(rr);
            }
            Err(error) => state
                .retry(error, ctx.cfg.max_retries)
                .await
                .map_err(|e| attach_credential_diagnostic(e, fallback_error))?,
        }
    }
}

#[cfg(test)]
mod uri_tests;
