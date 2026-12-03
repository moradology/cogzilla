//! Single server configuration parsed once from environment variables.
//!
//! Every `COGZILLA_*` server setting has one named default constant and one reader here.
//! Unparseable values are reported as [`ConfigWarning`]s rather than silently swallowed.

use std::fmt;
use std::sync::OnceLock;

use hyper::header::HeaderValue;

pub const CACHE_CONTROL_MAX_AGE_ENV: &str = "COGZILLA_CACHE_CONTROL_MAX_AGE";
pub const ZARR_CACHE_CONTROL_MAX_AGE_ENV: &str = "COGZILLA_CACHE_CONTROL_MAX_AGE_ZARR";
pub const MAX_STATISTICS_FEATURES_ENV: &str = "COGZILLA_MAX_STATISTICS_FEATURES";
pub const MAX_ZONES_BYTES_ENV: &str = "COGZILLA_MAX_ZONES_BYTES";
pub const MAX_BATCH_POINTS_ENV: &str = "COGZILLA_MAX_BATCH_POINTS";
pub const MAX_BATCH_BLOCKS_ENV: &str = "COGZILLA_MAX_BATCH_BLOCKS";
pub const BODY_TIMEOUT_SECS_ENV: &str = "COGZILLA_BODY_TIMEOUT_SECS";
pub const SHUTDOWN_TIMEOUT_SECS_ENV: &str = "COGZILLA_SHUTDOWN_TIMEOUT_SECS";
pub const AIMD_ENV: &str = "COGZILLA_AIMD";
pub const AIMD_TARGET_MS_ENV: &str = "COGZILLA_AIMD_TARGET_MS";
pub const AIMD_MIN_LIMIT_ENV: &str = "COGZILLA_AIMD_MIN_LIMIT";
pub const AIMD_MAX_LIMIT_ENV: &str = "COGZILLA_AIMD_MAX_LIMIT";
pub const MAX_TILESIZE_ENV: &str = "COGZILLA_MAX_TILESIZE";
pub const CACHE_MB_ENV: &str = "COGZILLA_CACHE_MB";
pub const TILE_CACHE_MB_ENV: &str = "COGZILLA_TILE_CACHE_MB";
pub const DISK_CACHE_MB_ENV: &str = "COGZILLA_DISK_CACHE_MB";
pub const DISK_CACHE_DIR_ENV: &str = "COGZILLA_DISK_CACHE_DIR";
/// Process-wide transient working-memory budget in MiB (`0` = unlimited; unset = auto-sized from
/// container cgroup / Lambda / host RAM minus cache budgets and runtime headroom) (#1746).
pub const MAX_WORKING_MEM_MB_ENV: &str = "COGZILLA_MAX_WORKING_MEM_MB";
pub const MOSAIC_ENV: &str = "COGZILLA_MOSAIC";
/// Optional bearer / `X-Admin-Token` secret protecting `POST /admin/clear-cache`.
///
/// Security model:
/// - When set (non-empty after trimming), `POST /admin/clear-cache` requires either
///   `Authorization: Bearer <token>` or `X-Admin-Token: <token>` (compared in constant time)
///   and returns `401 Unauthorized` otherwise.
/// - When unset or empty, `POST /admin/clear-cache` stays open so local development and
///   differential oracle suites (`W103`) work without extra setup; production deployments
///   exposed to untrusted networks should set `COGZILLA_ADMIN_TOKEN` or restrict `/admin/*`
///   at the reverse proxy.
pub const ADMIN_TOKEN_ENV: &str = "COGZILLA_ADMIN_TOKEN";
/// Whether to honor `X-Forwarded-Host`, `X-Forwarded-Proto`, and `X-Forwarded-Prefix`
/// when constructing absolute URLs in TileJSON, WMTS, WMS, OGC API, and HTML responses.
///
/// Default is `false` so untrusted clients cannot poison shared proxy caches by forging
/// `X-Forwarded-*` headers. Enable only behind a trusted reverse proxy that strips or
/// overwrites client-supplied `X-Forwarded-*` headers.
pub const TRUST_PROXY_HEADERS_ENV: &str = "COGZILLA_TRUST_PROXY_HEADERS";
/// Optional fixed public base URL (e.g. `https://tiles.example.com` or
/// `https://tiles.example.com/prefix`) overriding `Host` and `X-Forwarded-*` headers
/// in TileJSON, WMTS, WMS, OGC API, and HTML responses.
pub const PUBLIC_URL_ENV: &str = "COGZILLA_PUBLIC_URL";
/// Disable all HTML UI pages (`/`, `/index.html`, `/docs`, `/api.html`, `*/map.html`,
/// `*/viewer`, and `f=html` representations), returning `404 Not Found` while keeping
/// `/openapi.json`, `/healthz`, and all raster/API endpoints active (default `false`).
pub const DISABLE_HTML_UI_ENV: &str = "COGZILLA_DISABLE_HTML_UI";

/// Default decoded block cache size in MiB (tier 1, RAM).
pub const DEFAULT_CACHE_MB: usize = 256;
/// Default encoded-tile micro-cache size in MiB (`0` = singleflight dedup only).
pub const DEFAULT_TILE_CACHE_MB: usize = 0;
/// Default compressed-block disk cache size in MiB (`0` = tier-2 disk cache disabled).
pub const DEFAULT_DISK_CACHE_MB: u64 = 0;
/// Default for [`TRUST_PROXY_HEADERS_ENV`] (`false` — safe by default).
pub const DEFAULT_TRUST_PROXY_HEADERS: bool = false;
/// Default for [`DISABLE_HTML_UI_ENV`] (`false`).
pub const DEFAULT_DISABLE_HTML_UI: bool = false;

/// Default `Cache-Control: public, max-age=<N>` seconds on raster & pgSTAC responses.
pub const DEFAULT_CACHE_CONTROL_MAX_AGE_SECS: u64 = 3600;
/// Default cap on features in a `POST /*/statistics` `FeatureCollection` (`0` = unlimited).
pub const DEFAULT_MAX_STATISTICS_FEATURES: usize = 10_000;
/// Default byte budget for reading remote/local cloud-native `zones_url=` FlatGeobuf files (`0` = unlimited).
pub const DEFAULT_MAX_ZONES_BYTES: usize = 128 * 1024 * 1024;
/// Default cap on coordinates per `POST /*/points` request (`0` = unlimited).
pub const DEFAULT_MAX_BATCH_POINTS: usize = 100_000;
/// Default cap on distinct raster blocks / chunks touched per batch analytics request (`0` = unlimited).
pub const DEFAULT_MAX_BATCH_BLOCKS: usize = 512;
/// Default timeout in seconds for reading a `POST` request body (`0` = unlimited).
pub const DEFAULT_BODY_TIMEOUT_SECS: u64 = 30;
/// Default graceful shutdown drain timeout in seconds on `SIGINT`/`SIGTERM`.
pub const DEFAULT_SHUTDOWN_TIMEOUT_SECS: u64 = 15;
/// Default AIMD target RTT in milliseconds.
pub const DEFAULT_AIMD_TARGET_MS: u64 = 150;
/// Default AIMD maximum concurrency ceiling.
pub const DEFAULT_AIMD_MAX_LIMIT: usize = 4096;
/// Default maximum `?tilesize=` / `?tile_size=` dimension in pixels (override via `COGZILLA_MAX_TILESIZE`, up to 4096).
pub const DEFAULT_MAX_TILESIZE: u32 = 2048;
/// Hard ceiling on `COGZILLA_MAX_TILESIZE` matching the bbox renderer's 4096 px cap.
pub const HARD_MAX_TILESIZE: u32 = 4096;

/// Warning emitted when a `COGZILLA_*` environment variable is set to an unparseable value
/// and falls back to its default.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConfigWarning {
    pub var: &'static str,
    pub raw: String,
    pub reason: String,
}

impl fmt::Display for ConfigWarning {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}={:?} ignored ({})", self.var, self.raw, self.reason)
    }
}

/// Where an effective configuration value originated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConfigSource {
    Default,
    Env,
    Flag,
}

impl ConfigSource {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Env => "env",
            Self::Flag => "flag",
        }
    }
}

impl fmt::Display for ConfigSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Optional CLI flag overrides applied on top of environment/default configuration.
///
/// Precedence is strictly: CLI flag > environment variable > default constant.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CliOverrides {
    pub cache_mb: Option<usize>,
    pub tile_cache_mb: Option<usize>,
    pub disk_cache_mb: Option<u64>,
    pub disk_cache_dir: Option<std::path::PathBuf>,
    pub mosaics: Vec<String>,
    pub trust_proxy_headers: Option<bool>,
    pub public_url: Option<String>,
    pub disable_html_ui: Option<bool>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ConfigSources {
    cache_control_max_age: ConfigSource,
    zarr_cache_control_max_age: ConfigSource,
    max_statistics_features: ConfigSource,
    max_zones_bytes: ConfigSource,
    max_batch_points: ConfigSource,
    max_batch_blocks: ConfigSource,
    body_timeout_secs: ConfigSource,
    shutdown_timeout_secs: ConfigSource,
    aimd_enabled: ConfigSource,
    aimd_target_ms: ConfigSource,
    aimd_min_limit: ConfigSource,
    aimd_max_limit: ConfigSource,
    max_tilesize: ConfigSource,
    cache_mb: ConfigSource,
    tile_cache_mb: ConfigSource,
    disk_cache_mb: ConfigSource,
    disk_cache_dir: ConfigSource,
    max_working_mem_mb: ConfigSource,
    mosaics: ConfigSource,
    admin_token: ConfigSource,
    trust_proxy_headers: ConfigSource,
    public_url: ConfigSource,
    disable_html_ui: ConfigSource,
}

/// Effective server configuration, parsed once at startup.
#[derive(Clone)]
pub struct Config {
    pub cache_control_max_age_secs: u64,
    pub zarr_cache_control_max_age_secs: u64,
    pub max_statistics_features: usize,
    pub max_zones_bytes: usize,
    pub max_batch_points: usize,
    pub max_batch_blocks: usize,
    pub body_timeout_secs: u64,
    pub shutdown_timeout_secs: u64,
    pub aimd_enabled: bool,
    pub aimd_target_ms: u64,
    pub aimd_min_limit: Option<usize>,
    pub aimd_max_limit: usize,
    pub max_tilesize: u32,
    pub cache_mb: usize,
    pub tile_cache_mb: usize,
    pub disk_cache_mb: u64,
    pub disk_cache_dir: Option<std::path::PathBuf>,
    /// Optional explicit working-memory budget in MiB (`Some(0)` = unlimited, `None` = auto-sized).
    pub max_working_mem_mb: Option<usize>,
    pub mosaics: Vec<String>,
    /// Optional secret token protecting `POST /admin/clear-cache` (from `COGZILLA_ADMIN_TOKEN`).
    pub admin_token: Option<String>,
    /// Whether to honor `X-Forwarded-Host`, `X-Forwarded-Proto`, and `X-Forwarded-Prefix`
    /// (from `COGZILLA_TRUST_PROXY_HEADERS`, default `false`).
    pub trust_proxy_headers: bool,
    /// Optional fixed public base URL overriding request `Host` / `X-Forwarded-*` headers
    /// (from `COGZILLA_PUBLIC_URL`).
    pub public_url: Option<String>,
    /// Whether HTML UI pages (`/`, `/docs`, `*/map.html`, `*/viewer`, etc.) are disabled
    /// (from `COGZILLA_DISABLE_HTML_UI`, default `false`).
    pub disable_html_ui: bool,
    cache_control: HeaderValue,
    zarr_cache_control: HeaderValue,
    sources: ConfigSources,
}

impl fmt::Debug for Config {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Config")
            .field("cache_control_max_age_secs", &self.cache_control_max_age_secs)
            .field("zarr_cache_control_max_age_secs", &self.zarr_cache_control_max_age_secs)
            .field("max_statistics_features", &self.max_statistics_features)
            .field("max_zones_bytes", &self.max_zones_bytes)
            .field("max_batch_points", &self.max_batch_points)
            .field("max_batch_blocks", &self.max_batch_blocks)
            .field("body_timeout_secs", &self.body_timeout_secs)
            .field("shutdown_timeout_secs", &self.shutdown_timeout_secs)
            .field("aimd_enabled", &self.aimd_enabled)
            .field("aimd_target_ms", &self.aimd_target_ms)
            .field("aimd_min_limit", &self.aimd_min_limit)
            .field("aimd_max_limit", &self.aimd_max_limit)
            .field("max_tilesize", &self.max_tilesize)
            .field("cache_mb", &self.cache_mb)
            .field("tile_cache_mb", &self.tile_cache_mb)
            .field("disk_cache_mb", &self.disk_cache_mb)
            .field("disk_cache_dir", &self.disk_cache_dir)
            .field("max_working_mem_mb", &self.max_working_mem_mb)
            .field("mosaics", &self.mosaics)
            .field("admin_token", &self.admin_token.as_ref().map(|_| "<redacted>"))
            .field("trust_proxy_headers", &self.trust_proxy_headers)
            .field("public_url", &self.public_url)
            .field("disable_html_ui", &self.disable_html_ui)
            .field("cache_control", &self.cache_control)
            .field("zarr_cache_control", &self.zarr_cache_control)
            .field("sources", &self.sources)
            .finish()
    }
}

/// Validate and normalize a configured `COGZILLA_PUBLIC_URL` base URL (e.g.
/// `https://tiles.example.com` or `https://tiles.example.com/prefix`).
///
/// Strips trailing slashes and lowercases the scheme. Rejects non-HTTP(S) schemes,
/// embedded userinfo (`@`), query strings, fragments, and unsafe path segments (`//`, `..`).
pub fn normalize_public_url(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("URL is empty".into());
    }
    if trimmed.contains('?') || trimmed.contains('#') {
        return Err("must not contain query string or fragment".into());
    }
    let uri: hyper::Uri = trimmed
        .parse()
        .map_err(|_| "invalid URI syntax".to_string())?;
    let scheme = match uri.scheme_str() {
        Some(s) if s.eq_ignore_ascii_case("https") => "https",
        Some(s) if s.eq_ignore_ascii_case("http") => "http",
        _ => return Err("expected http:// or https:// scheme".into()),
    };
    let authority = uri
        .authority()
        .map(|a| a.as_str())
        .filter(|a| !a.is_empty())
        .ok_or_else(|| "missing host authority".to_string())?;
    if authority.contains('@') {
        return Err("must not contain userinfo (@)".into());
    }
    let path = uri.path().trim_end_matches('/');
    if !path.is_empty()
        && (!path.starts_with('/')
            || path.contains("//")
            || path.contains("..")
            || !path.bytes().all(|b| {
                b.is_ascii_alphanumeric() || matches!(b, b'/' | b'-' | b'_' | b'.' | b'~')
            }))
    {
        return Err("invalid base path".into());
    }
    Ok(format!("{scheme}://{authority}{path}"))
}

/// Split a valid `public_url` into `(origin_with_prefix, prefix)` for URL builders.
pub(crate) fn split_public_url(raw: &str) -> Option<(String, String)> {
    let normalized = normalize_public_url(raw).ok()?;
    let uri: hyper::Uri = normalized.parse().ok()?;
    let prefix = uri.path().trim_end_matches('/').to_string();
    Some((normalized, prefix))
}

fn format_cache_control(secs: u64) -> HeaderValue {
    if secs == 0 {
        HeaderValue::from_static("no-cache")
    } else {
        HeaderValue::from_str(&format!("public, max-age={secs}"))
            .unwrap_or_else(|_| HeaderValue::from_static("public, max-age=3600"))
    }
}

fn parse_u64(
    get: &dyn Fn(&str) -> Option<String>,
    var: &'static str,
    default: u64,
    warnings: &mut Vec<ConfigWarning>,
) -> (u64, ConfigSource) {
    let Some(raw) = get(var) else {
        return (default, ConfigSource::Default);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return (default, ConfigSource::Default);
    }
    match trimmed.parse::<u64>() {
        Ok(v) => (v, ConfigSource::Env),
        Err(_) => {
            warnings.push(ConfigWarning {
                var,
                raw,
                reason: format!("expected non-negative integer; using default {default}"),
            });
            (default, ConfigSource::Default)
        }
    }
}

fn parse_usize(
    get: &dyn Fn(&str) -> Option<String>,
    var: &'static str,
    default: usize,
    warnings: &mut Vec<ConfigWarning>,
) -> (usize, ConfigSource) {
    let Some(raw) = get(var) else {
        return (default, ConfigSource::Default);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return (default, ConfigSource::Default);
    }
    match trimmed.parse::<usize>() {
        Ok(v) => (v, ConfigSource::Env),
        Err(_) => {
            warnings.push(ConfigWarning {
                var,
                raw,
                reason: format!("expected non-negative integer; using default {default}"),
            });
            (default, ConfigSource::Default)
        }
    }
}

fn parse_optional_usize(
    get: &dyn Fn(&str) -> Option<String>,
    var: &'static str,
    warnings: &mut Vec<ConfigWarning>,
) -> (Option<usize>, ConfigSource) {
    let Some(raw) = get(var) else {
        return (None, ConfigSource::Default);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return (None, ConfigSource::Default);
    }
    match trimmed.parse::<usize>() {
        Ok(v) => (Some(v), ConfigSource::Env),
        Err(_) => {
            warnings.push(ConfigWarning {
                var,
                raw,
                reason: "expected non-negative integer; using dynamic default".into(),
            });
            (None, ConfigSource::Default)
        }
    }
}

fn parse_bool_enabled(
    get: &dyn Fn(&str) -> Option<String>,
    var: &'static str,
    default: bool,
    warnings: &mut Vec<ConfigWarning>,
) -> (bool, ConfigSource) {
    let Some(raw) = get(var) else {
        return (default, ConfigSource::Default);
    };
    let s = raw.trim().to_ascii_lowercase();
    if s.is_empty() {
        return (default, ConfigSource::Default);
    }
    if let Some(b) = cogzilla_tiler::deps::io::env_parse::parse_bool_str(&s) {
        return (b, ConfigSource::Env);
    }
    match s.as_str() {
        "enabled" => (true, ConfigSource::Env),
        "disabled" | "none" => (false, ConfigSource::Env),
        _ => {
            warnings.push(ConfigWarning {
                var,
                raw,
                reason: format!("expected on/off or true/false; using default {default}"),
            });
            (default, ConfigSource::Default)
        }
    }
}

impl Config {
    /// Parse server configuration from the process environment, returning any warnings for
    /// unparseable variable values.
    pub fn from_env() -> (Self, Vec<ConfigWarning>) {
        Self::from_lookup(&|k| std::env::var(k).ok())
    }

    /// Parse server configuration from an arbitrary key lookup (used by unit tests).
    pub fn from_lookup(get: &dyn Fn(&str) -> Option<String>) -> (Self, Vec<ConfigWarning>) {
        let mut warnings = Vec::new();
        let (cache_control_max_age_secs, cache_control_max_age_src) = parse_u64(
            get,
            CACHE_CONTROL_MAX_AGE_ENV,
            DEFAULT_CACHE_CONTROL_MAX_AGE_SECS,
            &mut warnings,
        );
        // Optional per-family override for `/zarr/*`, falling back to deprecated
        // `COGZILLA_ZARR_CACHE_CONTROL_MAX_AGE` (with a warning) and then `COGZILLA_CACHE_CONTROL_MAX_AGE`.
        const LEGACY_ZARR_CACHE_CONTROL_MAX_AGE_ENV: &str = "COGZILLA_ZARR_CACHE_CONTROL_MAX_AGE";
        let has_new_zarr = get(ZARR_CACHE_CONTROL_MAX_AGE_ENV).is_some_and(|v| !v.trim().is_empty());
        let has_legacy_zarr = get(LEGACY_ZARR_CACHE_CONTROL_MAX_AGE_ENV).is_some_and(|v| !v.trim().is_empty());
        let (zarr_cache_control_max_age_secs, zarr_cache_control_max_age_src) = if has_new_zarr {
            if has_legacy_zarr {
                warnings.push(ConfigWarning {
                    var: LEGACY_ZARR_CACHE_CONTROL_MAX_AGE_ENV,
                    raw: get(LEGACY_ZARR_CACHE_CONTROL_MAX_AGE_ENV).unwrap_or_default(),
                    reason: "deprecated; ignored because COGZILLA_CACHE_CONTROL_MAX_AGE_ZARR is set".to_string(),
                });
            }
            parse_u64(
                get,
                ZARR_CACHE_CONTROL_MAX_AGE_ENV,
                cache_control_max_age_secs,
                &mut warnings,
            )
        } else if has_legacy_zarr {
            let (val, src) = parse_u64(
                get,
                LEGACY_ZARR_CACHE_CONTROL_MAX_AGE_ENV,
                cache_control_max_age_secs,
                &mut warnings,
            );
            warnings.push(ConfigWarning {
                var: LEGACY_ZARR_CACHE_CONTROL_MAX_AGE_ENV,
                raw: get(LEGACY_ZARR_CACHE_CONTROL_MAX_AGE_ENV).unwrap_or_default(),
                reason: format!("deprecated; migrate to COGZILLA_CACHE_CONTROL_MAX_AGE_ZARR (using {val})"),
            });
            (val, src)
        } else {
            (cache_control_max_age_secs, ConfigSource::Default)
        };
        let (max_statistics_features, max_statistics_features_src) = parse_usize(
            get,
            MAX_STATISTICS_FEATURES_ENV,
            DEFAULT_MAX_STATISTICS_FEATURES,
            &mut warnings,
        );
        let (max_zones_bytes, max_zones_bytes_src) = parse_usize(
            get,
            MAX_ZONES_BYTES_ENV,
            DEFAULT_MAX_ZONES_BYTES,
            &mut warnings,
        );
        let (max_batch_points, max_batch_points_src) = parse_usize(
            get,
            MAX_BATCH_POINTS_ENV,
            DEFAULT_MAX_BATCH_POINTS,
            &mut warnings,
        );
        let (max_batch_blocks, max_batch_blocks_src) = parse_usize(
            get,
            MAX_BATCH_BLOCKS_ENV,
            DEFAULT_MAX_BATCH_BLOCKS,
            &mut warnings,
        );
        let (body_timeout_secs, body_timeout_secs_src) = parse_u64(
            get,
            BODY_TIMEOUT_SECS_ENV,
            DEFAULT_BODY_TIMEOUT_SECS,
            &mut warnings,
        );
        let (shutdown_timeout_secs, shutdown_timeout_secs_src) = parse_u64(
            get,
            SHUTDOWN_TIMEOUT_SECS_ENV,
            DEFAULT_SHUTDOWN_TIMEOUT_SECS,
            &mut warnings,
        );
        let (aimd_enabled, aimd_enabled_src) = parse_bool_enabled(get, AIMD_ENV, true, &mut warnings);
        let (raw_aimd_target_ms, aimd_target_ms_src) = parse_u64(
            get,
            AIMD_TARGET_MS_ENV,
            DEFAULT_AIMD_TARGET_MS,
            &mut warnings,
        );
        let aimd_target_ms = raw_aimd_target_ms.max(10);
        let (raw_aimd_min_limit, aimd_min_limit_src) =
            parse_optional_usize(get, AIMD_MIN_LIMIT_ENV, &mut warnings);
        let aimd_min_limit = raw_aimd_min_limit.map(|v| v.max(1));
        let (raw_aimd_max_limit, aimd_max_limit_src) = parse_usize(
            get,
            AIMD_MAX_LIMIT_ENV,
            DEFAULT_AIMD_MAX_LIMIT,
            &mut warnings,
        );
        let aimd_max_limit = raw_aimd_max_limit.max(aimd_min_limit.unwrap_or(1));
        let (raw_max_tilesize, max_tilesize_src) = parse_usize(
            get,
            MAX_TILESIZE_ENV,
            DEFAULT_MAX_TILESIZE as usize,
            &mut warnings,
        );
        let max_tilesize = if (64..=HARD_MAX_TILESIZE as usize).contains(&raw_max_tilesize) {
            raw_max_tilesize as u32
        } else {
            let clamped = raw_max_tilesize.clamp(64, HARD_MAX_TILESIZE as usize) as u32;
            if let Some(raw) = get(MAX_TILESIZE_ENV) {
                warnings.push(ConfigWarning {
                    var: MAX_TILESIZE_ENV,
                    raw,
                    reason: format!("clamped to allowed range 64..={HARD_MAX_TILESIZE} (using {clamped})"),
                });
            }
            clamped
        };

        let (cache_mb, cache_mb_src) = parse_usize(get, CACHE_MB_ENV, DEFAULT_CACHE_MB, &mut warnings);
        let (tile_cache_mb, tile_cache_mb_src) =
            parse_usize(get, TILE_CACHE_MB_ENV, DEFAULT_TILE_CACHE_MB, &mut warnings);
        let (disk_cache_mb, disk_cache_mb_src) =
            parse_u64(get, DISK_CACHE_MB_ENV, DEFAULT_DISK_CACHE_MB, &mut warnings);
        let disk_cache_dir = get(DISK_CACHE_DIR_ENV)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .map(std::path::PathBuf::from);
        let disk_cache_dir_src = if disk_cache_dir.is_some() {
            ConfigSource::Env
        } else {
            ConfigSource::Default
        };
        let (max_working_mem_mb, max_working_mem_mb_src) = match get(MAX_WORKING_MEM_MB_ENV) {
            Some(raw) if !raw.trim().is_empty() => match raw.trim().parse::<usize>() {
                Ok(n) => (Some(n), ConfigSource::Env),
                Err(_) => {
                    warnings.push(ConfigWarning {
                        var: MAX_WORKING_MEM_MB_ENV,
                        raw,
                        reason: "expected non-negative integer MiB (using auto-sized default)"
                            .into(),
                    });
                    (None, ConfigSource::Default)
                }
            },
            _ => (None, ConfigSource::Default),
        };
        let mosaics: Vec<String> = get(MOSAIC_ENV)
            .map(|s| {
                s.split(',')
                    .map(str::trim)
                    .filter(|p| !p.is_empty())
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();
        let mosaics_src = if mosaics.is_empty() {
            ConfigSource::Default
        } else {
            ConfigSource::Env
        };
        let admin_token = get(ADMIN_TOKEN_ENV)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let admin_token_src = if admin_token.is_some() {
            ConfigSource::Env
        } else {
            ConfigSource::Default
        };
        let (trust_proxy_headers, trust_proxy_headers_src) = parse_bool_enabled(
            get,
            TRUST_PROXY_HEADERS_ENV,
            DEFAULT_TRUST_PROXY_HEADERS,
            &mut warnings,
        );
        let (public_url, public_url_src) = match get(PUBLIC_URL_ENV) {
            Some(raw) if !raw.trim().is_empty() => match normalize_public_url(&raw) {
                Ok(norm) => (Some(norm), ConfigSource::Env),
                Err(reason) => {
                    warnings.push(ConfigWarning {
                        var: PUBLIC_URL_ENV,
                        raw,
                        reason: format!("{reason}; ignoring {PUBLIC_URL_ENV}"),
                    });
                    (None, ConfigSource::Default)
                }
            },
            _ => (None, ConfigSource::Default),
        };
        let (disable_html_ui, disable_html_ui_src) = parse_bool_enabled(
            get,
            DISABLE_HTML_UI_ENV,
            DEFAULT_DISABLE_HTML_UI,
            &mut warnings,
        );

        let cfg = Self {
            cache_control_max_age_secs,
            zarr_cache_control_max_age_secs,
            max_statistics_features,
            max_zones_bytes,
            max_batch_points,
            max_batch_blocks,
            body_timeout_secs,
            shutdown_timeout_secs,
            aimd_enabled,
            aimd_target_ms,
            aimd_min_limit,
            aimd_max_limit,
            max_tilesize,
            cache_mb,
            tile_cache_mb,
            disk_cache_mb,
            disk_cache_dir,
            max_working_mem_mb,
            mosaics,
            admin_token,
            trust_proxy_headers,
            public_url,
            disable_html_ui,
            cache_control: format_cache_control(cache_control_max_age_secs),
            zarr_cache_control: format_cache_control(zarr_cache_control_max_age_secs),
            sources: ConfigSources {
                cache_control_max_age: cache_control_max_age_src,
                zarr_cache_control_max_age: zarr_cache_control_max_age_src,
                max_statistics_features: max_statistics_features_src,
                max_zones_bytes: max_zones_bytes_src,
                max_batch_points: max_batch_points_src,
                max_batch_blocks: max_batch_blocks_src,
                body_timeout_secs: body_timeout_secs_src,
                shutdown_timeout_secs: shutdown_timeout_secs_src,
                aimd_enabled: aimd_enabled_src,
                aimd_target_ms: aimd_target_ms_src,
                aimd_min_limit: aimd_min_limit_src,
                aimd_max_limit: aimd_max_limit_src,
                max_tilesize: max_tilesize_src,
                cache_mb: cache_mb_src,
                tile_cache_mb: tile_cache_mb_src,
                disk_cache_mb: disk_cache_mb_src,
                disk_cache_dir: disk_cache_dir_src,
                max_working_mem_mb: max_working_mem_mb_src,
                mosaics: mosaics_src,
                admin_token: admin_token_src,
                trust_proxy_headers: trust_proxy_headers_src,
                public_url: public_url_src,
                disable_html_ui: disable_html_ui_src,
            },
        };
        (cfg, warnings)
    }

    /// Return a new [`Config`] with any explicitly provided CLI flags applied on top of
    /// environment/default values, updating each overridden field's [`ConfigSource`] to `Flag`.
    pub fn with_cli_overrides(&self, overrides: &CliOverrides) -> Self {
        let mut cfg = self.clone();
        if let Some(cache_mb) = overrides.cache_mb {
            cfg.cache_mb = cache_mb;
            cfg.sources.cache_mb = ConfigSource::Flag;
        }
        if let Some(tile_cache_mb) = overrides.tile_cache_mb {
            cfg.tile_cache_mb = tile_cache_mb;
            cfg.sources.tile_cache_mb = ConfigSource::Flag;
        }
        if let Some(disk_cache_mb) = overrides.disk_cache_mb {
            cfg.disk_cache_mb = disk_cache_mb;
            cfg.sources.disk_cache_mb = ConfigSource::Flag;
        }
        if let Some(ref disk_cache_dir) = overrides.disk_cache_dir {
            cfg.disk_cache_dir = Some(disk_cache_dir.clone());
            cfg.sources.disk_cache_dir = ConfigSource::Flag;
        }
        if !overrides.mosaics.is_empty() {
            cfg.mosaics = overrides.mosaics.clone();
            cfg.sources.mosaics = ConfigSource::Flag;
        }
        if let Some(trust) = overrides.trust_proxy_headers {
            cfg.trust_proxy_headers = trust;
            cfg.sources.trust_proxy_headers = ConfigSource::Flag;
        }
        if let Some(ref url) = overrides.public_url
            && let Ok(norm) = normalize_public_url(url)
        {
            cfg.public_url = Some(norm);
            cfg.sources.public_url = ConfigSource::Flag;
        }
        if let Some(disable) = overrides.disable_html_ui {
            cfg.disable_html_ui = disable;
            cfg.sources.disable_html_ui = ConfigSource::Flag;
        }
        cfg
    }

    /// Returns a human-readable warning if a disk cache directory is configured while
    /// `disk_cache_mb == 0` (which leaves tier-2 disk caching disabled).
    pub fn disk_cache_noop_warning(&self) -> Option<String> {
        if self.disk_cache_mb == 0
            && let Some(ref dir) = self.disk_cache_dir
        {
            Some(format!(
                "disk cache directory '{}' is set, but disk cache size is 0 MiB \
                 (tier-2 disk cache is disabled; set --disk-cache-mb or {DISK_CACHE_MB_ENV} > 0 to enable)",
                dir.display()
            ))
        } else {
            None
        }
    }

    /// Process-wide configuration parsed once from the environment, logging any [`ConfigWarning`]s.
    pub fn global() -> &'static Self {
        static CFG: OnceLock<Config> = OnceLock::new();
        CFG.get_or_init(|| {
            let (cfg, warnings) = Self::from_env();
            for w in &warnings {
                tracing::warn!(var = w.var, raw = %w.raw, reason = %w.reason, "invalid environment variable");
            }
            cfg
        })
    }

    /// Pre-formatted `Cache-Control` header for COG/STAC/pgSTAC raster responses.
    pub fn cache_control_header(&self) -> &HeaderValue {
        &self.cache_control
    }

    /// Pre-formatted `Cache-Control` header for `/zarr/*` raster responses.
    pub fn zarr_cache_control_header(&self) -> &HeaderValue {
        &self.zarr_cache_control
    }

    /// Build an [`crate::EngineBootConfig`] from this configuration's cache and HTTP origin settings.
    pub fn engine_boot_config(&self) -> crate::EngineBootConfig {
        crate::EngineBootConfig {
            cache_mb: self.cache_mb,
            tile_cache_mb: self.tile_cache_mb,
            disk_cache_mb: self.disk_cache_mb,
            disk_cache_dir: self.disk_cache_dir.clone(),
            max_working_mem_mb: self.max_working_mem_mb,
            trust_proxy_headers: self.trust_proxy_headers,
            public_url: self.public_url.clone(),
            disable_html_ui: self.disable_html_ui,
        }
    }

    /// Enumerable list of `(ENV_VAR, effective_value)` pairs for diagnostics.
    pub fn effective_entries(&self) -> Vec<(&'static str, String)> {
        self.effective_entries_with_sources()
            .into_iter()
            .map(|(k, v, _)| (k, v))
            .collect()
    }

    /// Enumerable list of `(ENV_VAR, effective_value, source)` triples for `--print-config`
    /// and diagnostics.
    pub fn effective_entries_with_sources(&self) -> Vec<(&'static str, String, ConfigSource)> {
        vec![
            (
                CACHE_CONTROL_MAX_AGE_ENV,
                self.cache_control_max_age_secs.to_string(),
                self.sources.cache_control_max_age,
            ),
            (
                ZARR_CACHE_CONTROL_MAX_AGE_ENV,
                self.zarr_cache_control_max_age_secs.to_string(),
                self.sources.zarr_cache_control_max_age,
            ),
            (
                MAX_STATISTICS_FEATURES_ENV,
                self.max_statistics_features.to_string(),
                self.sources.max_statistics_features,
            ),
            (
                MAX_ZONES_BYTES_ENV,
                self.max_zones_bytes.to_string(),
                self.sources.max_zones_bytes,
            ),
            (
                MAX_BATCH_POINTS_ENV,
                self.max_batch_points.to_string(),
                self.sources.max_batch_points,
            ),
            (
                MAX_BATCH_BLOCKS_ENV,
                self.max_batch_blocks.to_string(),
                self.sources.max_batch_blocks,
            ),
            (
                BODY_TIMEOUT_SECS_ENV,
                self.body_timeout_secs.to_string(),
                self.sources.body_timeout_secs,
            ),
            (
                SHUTDOWN_TIMEOUT_SECS_ENV,
                self.shutdown_timeout_secs.to_string(),
                self.sources.shutdown_timeout_secs,
            ),
            (AIMD_ENV, self.aimd_enabled.to_string(), self.sources.aimd_enabled),
            (
                AIMD_TARGET_MS_ENV,
                self.aimd_target_ms.to_string(),
                self.sources.aimd_target_ms,
            ),
            (
                AIMD_MIN_LIMIT_ENV,
                self.aimd_min_limit
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "auto".into()),
                self.sources.aimd_min_limit,
            ),
            (
                AIMD_MAX_LIMIT_ENV,
                self.aimd_max_limit.to_string(),
                self.sources.aimd_max_limit,
            ),
            (
                MAX_TILESIZE_ENV,
                self.max_tilesize.to_string(),
                self.sources.max_tilesize,
            ),
            (CACHE_MB_ENV, self.cache_mb.to_string(), self.sources.cache_mb),
            (
                TILE_CACHE_MB_ENV,
                self.tile_cache_mb.to_string(),
                self.sources.tile_cache_mb,
            ),
            (
                DISK_CACHE_MB_ENV,
                self.disk_cache_mb.to_string(),
                self.sources.disk_cache_mb,
            ),
            (
                DISK_CACHE_DIR_ENV,
                self.disk_cache_dir
                    .as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|| "none".into()),
                self.sources.disk_cache_dir,
            ),
            (
                MAX_WORKING_MEM_MB_ENV,
                self.max_working_mem_mb.map_or_else(
                    || {
                        let auto_mb = resolve_working_mem_bytes(
                            None,
                            self.cache_mb,
                            self.tile_cache_mb,
                        ) / (1024 * 1024);
                        format!("auto ({auto_mb} MiB)")
                    },
                    |mb| mb.to_string(),
                ),
                self.sources.max_working_mem_mb,
            ),
            (
                MOSAIC_ENV,
                if self.mosaics.is_empty() {
                    "none".into()
                } else {
                    self.mosaics.join(",")
                },
                self.sources.mosaics,
            ),
            (
                ADMIN_TOKEN_ENV,
                if self.admin_token.is_some() {
                    "<redacted>".into()
                } else {
                    "none".into()
                },
                self.sources.admin_token,
            ),
            (
                TRUST_PROXY_HEADERS_ENV,
                self.trust_proxy_headers.to_string(),
                self.sources.trust_proxy_headers,
            ),
            (
                PUBLIC_URL_ENV,
                self.public_url
                    .clone()
                    .unwrap_or_else(|| "none".into()),
                self.sources.public_url,
            ),
            (
                DISABLE_HTML_UI_ENV,
                self.disable_html_ui.to_string(),
                self.sources.disable_html_ui,
            ),
        ]
    }
}

/// Fallback transient working-memory budget when effective host/container RAM cannot be probed
/// (`2 GiB`).
const DEFAULT_FALLBACK_WORKING_MEM_BYTES: u64 = 2 * 1024 * 1024 * 1024;
/// Upper clamp for auto-sized working-memory budgets (`16 GiB`).
const MAX_AUTO_WORKING_MEM_BYTES: u64 = 16 * 1024 * 1024 * 1024;
/// Minimum floor for auto-sized working-memory budgets on tiny containers (`64 MiB`).
const MIN_AUTO_WORKING_MEM_BYTES: u64 = 64 * 1024 * 1024;
/// Nominal floor on `>= 1 GiB` hosts (`256 MiB`).
const NORMAL_FLOOR_WORKING_MEM_BYTES: u64 = 256 * 1024 * 1024;
/// Overhead allowance for auxiliary resident caches (raw block cache, Zarr/PMTiles/metadata).
const AUX_RESIDENT_CACHE_RESERVE_MB: u64 = 128;

/// Compute the auto-sized working-memory budget from an optional effective RAM reading (bytes)
/// and configured resident cache sizes (`cache_mb`, `tile_cache_mb`).
pub fn compute_auto_working_mem_bytes(
    effective_ram_bytes: Option<u64>,
    cache_mb: usize,
    tile_cache_mb: usize,
) -> u64 {
    let Some(ram) = effective_ram_bytes.filter(|&r| r > 0) else {
        return DEFAULT_FALLBACK_WORKING_MEM_BYTES;
    };
    let resident_reserve = (cache_mb as u64)
        .saturating_add(tile_cache_mb as u64)
        .saturating_add(AUX_RESIDENT_CACHE_RESERVE_MB)
        .saturating_mul(1024 * 1024);
    let headroom = ram.saturating_sub(resident_reserve);
    // Cap the floor by available headroom so a tight container with a large cache never over-commits.
    let floor = (ram / 4)
        .clamp(MIN_AUTO_WORKING_MEM_BYTES, NORMAL_FLOOR_WORKING_MEM_BYTES)
        .min(headroom.max(32 * 1024 * 1024));
    (headroom / 2).clamp(floor, MAX_AUTO_WORKING_MEM_BYTES)
}

#[cfg(target_os = "linux")]
fn parse_cgroup_limit_file(path: &std::path::Path) -> Option<u64> {
    let raw = std::fs::read_to_string(path).ok()?;
    let trimmed = raw.trim();
    if trimmed == "max" {
        return None;
    }
    let bytes = trimmed.parse::<u64>().ok()?;
    (bytes > 0 && bytes < (1u64 << 60)).then_some(bytes)
}

#[cfg(target_os = "linux")]
fn detect_linux_cgroup_mem_limit() -> Option<u64> {
    fn record(tightest: &mut Option<u64>, v: u64) {
        *tightest = Some(tightest.map_or(v, |cur| cur.min(v)));
    }
    let mut tightest: Option<u64> = None;
    if let Ok(cg) = std::fs::read_to_string("/proc/self/cgroup") {
        for line in cg.lines() {
            let mut parts = line.splitn(3, ':');
            let _hier = parts.next();
            let controllers = parts.next().unwrap_or("");
            let rel = parts.next().unwrap_or("").trim_start_matches('/');
            if controllers.is_empty() {
                // cgroup v2 unified hierarchy: walk from process cgroup up to mount root.
                let base = std::path::Path::new("/sys/fs/cgroup");
                let mut cur = if rel.is_empty() {
                    base.to_path_buf()
                } else {
                    base.join(rel)
                };
                loop {
                    if let Some(v) = parse_cgroup_limit_file(&cur.join("memory.max")) {
                        record(&mut tightest, v);
                    }
                    if cur == base || !cur.pop() {
                        break;
                    }
                }
            } else if controllers.split(',').any(|c| c == "memory") {
                // cgroup v1 memory controller: walk from process cgroup up to mount root.
                let base = std::path::Path::new("/sys/fs/cgroup/memory");
                let mut cur = if rel.is_empty() {
                    base.to_path_buf()
                } else {
                    base.join(rel)
                };
                loop {
                    if let Some(v) = parse_cgroup_limit_file(&cur.join("memory.limit_in_bytes")) {
                        record(&mut tightest, v);
                    }
                    if cur == base || !cur.pop() {
                        break;
                    }
                }
            }
        }
    }
    if tightest.is_none() {
        if let Some(v) = parse_cgroup_limit_file(std::path::Path::new("/sys/fs/cgroup/memory.max")) {
            record(&mut tightest, v);
        }
        if let Some(v) = parse_cgroup_limit_file(std::path::Path::new(
            "/sys/fs/cgroup/memory/memory.limit_in_bytes",
        )) {
            record(&mut tightest, v);
        }
    }
    tightest
}

/// Probe effective container / Lambda / host RAM in bytes without external crates or `unsafe`.
///
/// Checks `AWS_LAMBDA_FUNCTION_MEMORY_SIZE`, then on Linux walks `/proc/self/cgroup` ancestors
/// up to `/sys/fs/cgroup` (taking the minimum finite `memory.max` / `memory.limit_in_bytes`),
/// falling back to `/proc/meminfo`. On non-Linux hosts (macOS / Windows) without
/// `AWS_LAMBDA_FUNCTION_MEMORY_SIZE`, returns `None` so [`compute_auto_working_mem_bytes`]
/// applies the documented 2 GiB host-RAM fallback unless `COGZILLA_MAX_WORKING_MEM_MB` is set.
pub fn detect_effective_ram_bytes() -> Option<u64> {
    // 1. AWS Lambda explicitly advertises its memory ceiling in MiB.
    if let Ok(raw) = std::env::var("AWS_LAMBDA_FUNCTION_MEMORY_SIZE")
        && let Ok(mb) = raw.trim().parse::<u64>()
        && mb > 0
    {
        return Some(mb.saturating_mul(1024 * 1024));
    }
    // 2. Linux cgroup v2/v1 (process-scoped ancestor walk), then `/proc/meminfo`.
    #[cfg(target_os = "linux")]
    {
        if let Some(cg_limit) = detect_linux_cgroup_mem_limit() {
            return Some(cg_limit);
        }
        if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
            for line in meminfo.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:") {
                    let kb_str = rest.split_whitespace().next().unwrap_or("");
                    if let Ok(kb) = kb_str.parse::<u64>()
                        && kb > 0
                    {
                        return Some(kb.saturating_mul(1024));
                    }
                }
            }
        }
    }
    None
}

/// Resolve the process-wide working-memory budget in bytes from an optional explicit MiB override
/// (`Some(0)` -> unlimited `u64::MAX`, `None` -> auto-sized from effective RAM).
pub fn resolve_working_mem_bytes(
    max_working_mem_mb: Option<usize>,
    cache_mb: usize,
    tile_cache_mb: usize,
) -> u64 {
    match max_working_mem_mb {
        Some(0) => u64::MAX,
        Some(mb) => (mb as u64).saturating_mul(1024 * 1024),
        None => compute_auto_working_mem_bytes(detect_effective_ram_bytes(), cache_mb, tile_cache_mb),
    }
}

fn positive_usize_env_source(get: &dyn Fn(&str) -> Option<String>, var: &str) -> ConfigSource {
    match get(var).and_then(|raw| raw.trim().parse::<usize>().ok()) {
        Some(v) if v > 0 => ConfigSource::Env,
        _ => ConfigSource::Default,
    }
}

fn u64_env_source(get: &dyn Fn(&str) -> Option<String>, var: &str) -> ConfigSource {
    match get(var).and_then(|raw| raw.trim().parse::<u64>().ok()) {
        Some(_) => ConfigSource::Env,
        None => ConfigSource::Default,
    }
}

#[cfg(feature = "gpu")]
fn gpu_policy_env_source(get: &dyn Fn(&str) -> Option<String>, var: &str) -> ConfigSource {
    match get(var)
        .map(|raw| raw.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("auto" | "always" | "force" | "gpu" | "never" | "cpu" | "off") => ConfigSource::Env,
        _ => ConfigSource::Default,
    }
}

/// Enumerable list of `(ENV_VAR, effective_value, source)` triples for library-crate runtime
/// options (`ZarrCaps`, `range_gap_threshold_bytes`, and `PolicyOverride`) parsed from an
/// arbitrary lookup function, for `--print-config` and unit tests.
pub fn library_entries_with_sources_from_lookup(
    get: &dyn Fn(&str) -> Option<String>,
) -> Vec<(&'static str, String, ConfigSource)> {
    let caps = cogzilla_tiler::deps::zarr::ZarrCaps::from_lookup(get);
    let range_gap_kb = cogzilla_tiler::deps::io::store::range_gap_threshold_bytes_from_lookup(get) / 1024;
    let entries = vec![
        (
            cogzilla_tiler::deps::zarr::ZARR_MAX_CHUNKS_PER_REQUEST_ENV,
            caps.max_chunks_per_request.to_string(),
            positive_usize_env_source(get, cogzilla_tiler::deps::zarr::ZARR_MAX_CHUNKS_PER_REQUEST_ENV),
        ),
        (
            cogzilla_tiler::deps::zarr::ZARR_MAX_DECODED_WINDOW_BYTES_ENV,
            caps.max_decoded_window_bytes.to_string(),
            positive_usize_env_source(get, cogzilla_tiler::deps::zarr::ZARR_MAX_DECODED_WINDOW_BYTES_ENV),
        ),
        (
            cogzilla_tiler::deps::zarr::ZARR_MAX_COORD_BYTES_ENV,
            caps.max_curvilinear_coord_bytes.to_string(),
            positive_usize_env_source(get, cogzilla_tiler::deps::zarr::ZARR_MAX_COORD_BYTES_ENV),
        ),
        (
            cogzilla_tiler::deps::zarr::ZARR_MAX_TIMESERIES_CHUNKS_ENV,
            caps.max_timeseries_chunks.to_string(),
            positive_usize_env_source(get, cogzilla_tiler::deps::zarr::ZARR_MAX_TIMESERIES_CHUNKS_ENV),
        ),
        (
            cogzilla_tiler::deps::io::store::RANGE_GAP_KB_ENV,
            range_gap_kb.to_string(),
            u64_env_source(get, cogzilla_tiler::deps::io::store::RANGE_GAP_KB_ENV),
        ),
    ];
    #[cfg(feature = "gpu")]
    let entries = {
        let mut entries = entries;
        let policy = cogzilla_tiler::deps::gpu::PolicyOverride::from_lookup(get);
        entries.push((
            cogzilla_tiler::deps::gpu::GPU_POLICY_ENV,
            policy.as_str().to_string(),
            gpu_policy_env_source(get, cogzilla_tiler::deps::gpu::GPU_POLICY_ENV),
        ));
        entries
    };
    entries
}

/// Active library-crate runtime options parsed from the process environment for `--print-config`.
pub fn library_entries_with_sources() -> Vec<(&'static str, String, ConfigSource)> {
    library_entries_with_sources_from_lookup(&|k| std::env::var(k).ok())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::path::{Path, PathBuf};

    fn lookup(pairs: &[(&str, &str)]) -> (Config, Vec<ConfigWarning>) {
        let map: HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect();
        Config::from_lookup(&|k| map.get(k).cloned())
    }

    #[test]
    fn defaults_and_zarr_cache_control_fallback() {
        let (cfg, warnings) = lookup(&[]);
        assert!(warnings.is_empty());
        assert_eq!(cfg.cache_control_max_age_secs, DEFAULT_CACHE_CONTROL_MAX_AGE_SECS);
        assert_eq!(cfg.zarr_cache_control_max_age_secs, DEFAULT_CACHE_CONTROL_MAX_AGE_SECS);
        assert_eq!(cfg.cache_control_header(), "public, max-age=3600");
        assert_eq!(cfg.zarr_cache_control_header(), "public, max-age=3600");
        assert_eq!(cfg.max_statistics_features, DEFAULT_MAX_STATISTICS_FEATURES);
        assert_eq!(cfg.max_zones_bytes, DEFAULT_MAX_ZONES_BYTES);
        assert_eq!(cfg.max_batch_points, DEFAULT_MAX_BATCH_POINTS);
        assert_eq!(cfg.max_batch_blocks, DEFAULT_MAX_BATCH_BLOCKS);
        assert_eq!(cfg.body_timeout_secs, DEFAULT_BODY_TIMEOUT_SECS);
        assert_eq!(cfg.shutdown_timeout_secs, DEFAULT_SHUTDOWN_TIMEOUT_SECS);
        assert!(cfg.aimd_enabled);
        assert_eq!(cfg.aimd_target_ms, DEFAULT_AIMD_TARGET_MS);
        assert_eq!(cfg.aimd_min_limit, None);
        assert_eq!(cfg.aimd_max_limit, DEFAULT_AIMD_MAX_LIMIT);
        assert_eq!(cfg.cache_mb, DEFAULT_CACHE_MB);
        assert_eq!(cfg.tile_cache_mb, 0);
        assert_eq!(cfg.disk_cache_mb, 0);
        assert_eq!(cfg.disk_cache_dir, None);
        assert!(cfg.mosaics.is_empty());
        assert_eq!(cfg.admin_token, None);
        assert!(!cfg.trust_proxy_headers);
        assert_eq!(cfg.public_url, None);
        assert!(!cfg.disable_html_ui);
        assert_eq!(cfg.effective_entries().len(), 23);
    }

    #[test]
    fn admin_token_is_trimmed_and_redacted_in_diagnostics() {
        let (cfg, warnings) = lookup(&[(ADMIN_TOKEN_ENV, "  super-secret-token  ")]);
        assert!(warnings.is_empty());
        assert_eq!(cfg.admin_token.as_deref(), Some("super-secret-token"));
        let dbg = format!("{cfg:?}");
        assert!(!dbg.contains("super-secret-token"), "Debug output must redact admin_token");
        let entry = cfg
            .effective_entries_with_sources()
            .into_iter()
            .find(|(k, _, _)| *k == ADMIN_TOKEN_ENV)
            .unwrap();
        assert_eq!(entry.1, "<redacted>");
        assert_eq!(entry.2, ConfigSource::Env);

        let (blank, w2) = lookup(&[(ADMIN_TOKEN_ENV, "   ")]);
        assert!(w2.is_empty());
        assert_eq!(blank.admin_token, None);
    }

    #[test]
    fn trimmed_parsing_override_and_zero_no_cache() {
        let (cfg, warnings) = lookup(&[
            (CACHE_CONTROL_MAX_AGE_ENV, " 86400 "),
            (MAX_STATISTICS_FEATURES_ENV, " 250 "),
            (BODY_TIMEOUT_SECS_ENV, " 45 "),
            (SHUTDOWN_TIMEOUT_SECS_ENV, " 20 "),
            (AIMD_ENV, " OFF "),
            (AIMD_TARGET_MS_ENV, " 5 "),
            (AIMD_MIN_LIMIT_ENV, " 8 "),
            (AIMD_MAX_LIMIT_ENV, " 512 "),
        ]);
        assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");
        assert_eq!(cfg.cache_control_max_age_secs, 86400);
        // Unset Zarr override inherits COGZILLA_CACHE_CONTROL_MAX_AGE.
        assert_eq!(cfg.zarr_cache_control_max_age_secs, 86400);
        assert_eq!(cfg.cache_control_header(), "public, max-age=86400");
        assert_eq!(cfg.zarr_cache_control_header(), "public, max-age=86400");
        assert_eq!(cfg.max_statistics_features, 250);
        assert_eq!(cfg.body_timeout_secs, 45);
        assert_eq!(cfg.shutdown_timeout_secs, 20);
        assert!(!cfg.aimd_enabled);
        assert_eq!(cfg.aimd_target_ms, 10); // clamped floor
        assert_eq!(cfg.aimd_min_limit, Some(8));
        assert_eq!(cfg.aimd_max_limit, 512);

        // Explicit Zarr override to 0 emits `no-cache` without affecting the general header.
        let (cfg2, warnings2) = lookup(&[
            (CACHE_CONTROL_MAX_AGE_ENV, "3600"),
            (ZARR_CACHE_CONTROL_MAX_AGE_ENV, "0"),
        ]);
        assert!(warnings2.is_empty());
        assert_eq!(cfg2.cache_control_header(), "public, max-age=3600");
        assert_eq!(cfg2.zarr_cache_control_header(), "no-cache");
    }

    #[test]
    fn unparseable_values_emit_named_warnings_and_use_defaults() {
        let (cfg, warnings) = lookup(&[
            (CACHE_CONTROL_MAX_AGE_ENV, "1OO"),
            (ZARR_CACHE_CONTROL_MAX_AGE_ENV, "nope"),
            (MAX_STATISTICS_FEATURES_ENV, "-5"),
            (BODY_TIMEOUT_SECS_ENV, "abc"),
            (SHUTDOWN_TIMEOUT_SECS_ENV, "3.5"),
            (AIMD_ENV, "maybe"),
            (AIMD_TARGET_MS_ENV, "fast"),
            (AIMD_MIN_LIMIT_ENV, "low"),
            (AIMD_MAX_LIMIT_ENV, "high"),
        ]);
        let warned_vars: Vec<&str> = warnings.iter().map(|w| w.var).collect();
        assert_eq!(
            warned_vars,
            vec![
                CACHE_CONTROL_MAX_AGE_ENV,
                ZARR_CACHE_CONTROL_MAX_AGE_ENV,
                MAX_STATISTICS_FEATURES_ENV,
                BODY_TIMEOUT_SECS_ENV,
                SHUTDOWN_TIMEOUT_SECS_ENV,
                AIMD_ENV,
                AIMD_TARGET_MS_ENV,
                AIMD_MIN_LIMIT_ENV,
                AIMD_MAX_LIMIT_ENV,
            ]
        );
        assert_eq!(cfg.cache_control_max_age_secs, DEFAULT_CACHE_CONTROL_MAX_AGE_SECS);
        assert_eq!(cfg.zarr_cache_control_max_age_secs, DEFAULT_CACHE_CONTROL_MAX_AGE_SECS);
        assert_eq!(cfg.max_statistics_features, DEFAULT_MAX_STATISTICS_FEATURES);
        assert!(cfg.aimd_enabled);
    }

    /// Recursively collect all `.rs` files under `dir`.
    fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
        let Ok(entries) = std::fs::read_dir(dir) else { return };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                collect_rs_files(&p, out);
            } else if p.extension().and_then(|e| e.to_str()) == Some("rs") {
                out.push(p);
            }
        }
    }

    /// Guard against re-introducing duplicate `COGZILLA_*` environment readers across workspace crates.
    #[test]
    fn no_duplicate_cogzilla_env_var_readers_in_workspace() {
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let workspace_crates = manifest_dir.parent().expect("parent directory");
        let in_workspace = workspace_crates.file_name().and_then(|n| n.to_str()) == Some("crates")
            && workspace_crates
                .parent()
                .is_some_and(|root| root.join("Cargo.toml").is_file());
        let scan_root = if in_workspace {
            workspace_crates
        } else {
            manifest_dir
        };
        let mut files = Vec::new();
        if in_workspace {
            for entry in std::fs::read_dir(workspace_crates).unwrap().flatten() {
                let src = entry.path().join("src");
                if src.is_dir() {
                    collect_rs_files(&src, &mut files);
                }
            }
        } else {
            collect_rs_files(&manifest_dir.join("src"), &mut files);
        }
        assert!(!files.is_empty());

        let mut readers: HashMap<String, Vec<String>> = HashMap::new();
        // Seed every variable owned by `Config::from_lookup` (declared via `pub const *_ENV`
        // rather than inline `env::var("COGZILLA_...")`) so duplicates elsewhere are caught.
        for (var, _) in Config::from_lookup(&|_| None).0.effective_entries() {
            readers
                .entry(var.to_string())
                .or_default()
                .push("cogzilla-api/src/config.rs".to_string());
        }
        readers
            .entry("COGZILLA_ZARR_CACHE_CONTROL_MAX_AGE".to_string())
            .or_default()
            .push("cogzilla-api/src/config.rs".to_string());
        for file in files {
            let content = std::fs::read_to_string(&file).unwrap();
            // Stop before `#[cfg(test)]` modules so test fixtures don't count as production readers.
            let prod = content.split("#[cfg(test)]").next().unwrap_or(&content);
            let rel = file
                .strip_prefix(scan_root)
                .unwrap_or(&file)
                .display()
                .to_string();
            for (idx, line) in prod.lines().enumerate() {
                let code = line.split("//").next().unwrap_or("");
                if !code.contains("env::var(") && !code.contains("env_usize(") {
                    continue;
                }
                let mut rest = code;
                while let Some(pos) = rest.find("\"COGZILLA_") {
                    let after = &rest[pos + 1..];
                    if let Some(end) = after.find('"') {
                        let var = &after[..end];
                        readers
                            .entry(var.to_string())
                            .or_default()
                            .push(format!("{rel}:{}", idx + 1));
                        rest = &after[end + 1..];
                    } else {
                        break;
                    }
                }
            }
        }

        // Every COGZILLA_* var must have at most one production reader across all workspace crates.
        let mut duplicates: Vec<String> = readers
            .into_iter()
            .filter(|(_, locs)| locs.len() > 1)
            .map(|(var, locs)| format!("{var}: {}", locs.join(", ")))
            .collect();
        duplicates.sort();
        assert!(
            duplicates.is_empty(),
            "duplicate COGZILLA_* env var readers found:\n{}",
            duplicates.join("\n")
        );
    }

    #[test]
    fn legacy_zarr_cache_control_var_falls_back_with_warning_and_aimd_max_clamps() {
        let (cfg, warnings) = Config::from_lookup(&|k| match k {
            "COGZILLA_ZARR_CACHE_CONTROL_MAX_AGE" => Some("60".to_string()),
            "COGZILLA_AIMD_MIN_LIMIT" => Some("100".to_string()),
            "COGZILLA_AIMD_MAX_LIMIT" => Some("50".to_string()),
            _ => None,
        });
        assert_eq!(cfg.zarr_cache_control_max_age_secs, 60);
        assert_eq!(cfg.zarr_cache_control.to_str().unwrap(), "public, max-age=60");
        assert!(warnings.iter().any(|w| w.var == "COGZILLA_ZARR_CACHE_CONTROL_MAX_AGE"));
        assert_eq!(cfg.aimd_min_limit, Some(100));
        assert_eq!(cfg.aimd_max_limit, 100);
    }

    #[test]
    fn max_tilesize_defaults_overrides_and_clamps_to_hard_bounds() {
        let (def, w0) = Config::from_lookup(&|_| None);
        assert_eq!(def.max_tilesize, DEFAULT_MAX_TILESIZE);
        assert!(w0.is_empty());

        let (cfg4k, w1) = Config::from_lookup(&|k| (k == MAX_TILESIZE_ENV).then(|| "4096".into()));
        assert_eq!(cfg4k.max_tilesize, 4096);
        assert!(w1.is_empty());

        let (def_z, w2) = Config::from_lookup(&|_| None);
        assert_eq!(def_z.max_zones_bytes, DEFAULT_MAX_ZONES_BYTES);
        assert!(w2.is_empty());
        let (cfg_z, w3) = Config::from_lookup(&|k| (k == MAX_ZONES_BYTES_ENV).then(|| "1048576".into()));
        assert_eq!(cfg_z.max_zones_bytes, 1_048_576);
        assert!(w3.is_empty());

        let (cfg_hi, w2) = Config::from_lookup(&|k| (k == MAX_TILESIZE_ENV).then(|| "8192".into()));
        assert_eq!(cfg_hi.max_tilesize, HARD_MAX_TILESIZE);
        assert!(w2.iter().any(|w| w.var == MAX_TILESIZE_ENV));

        let (cfg_lo, w3) = Config::from_lookup(&|k| (k == MAX_TILESIZE_ENV).then(|| "16".into()));
        assert_eq!(cfg_lo.max_tilesize, 64);
        assert!(w3.iter().any(|w| w.var == MAX_TILESIZE_ENV));
    }

    #[test]
    fn cli_overrides_precedence_sources_and_disk_cache_warning() {
        let (env_cfg, warnings) = lookup(&[
            (CACHE_MB_ENV, "512"),
            (TILE_CACHE_MB_ENV, "64"),
            (DISK_CACHE_DIR_ENV, "/var/cache/cogzilla"),
            (MOSAIC_ENV, "a=/a.json,b=/b.json"),
        ]);
        assert!(warnings.is_empty());

        let env_map: HashMap<&str, (String, ConfigSource)> = env_cfg
            .effective_entries_with_sources()
            .into_iter()
            .map(|(k, v, s)| (k, (v, s)))
            .collect();
        assert_eq!(env_map[CACHE_MB_ENV], ("512".into(), ConfigSource::Env));
        assert_eq!(env_map[TILE_CACHE_MB_ENV], ("64".into(), ConfigSource::Env));
        assert_eq!(env_map[DISK_CACHE_MB_ENV], ("0".into(), ConfigSource::Default));
        assert_eq!(
            env_map[DISK_CACHE_DIR_ENV],
            ("/var/cache/cogzilla".into(), ConfigSource::Env)
        );
        assert_eq!(
            env_map[MOSAIC_ENV],
            ("a=/a.json,b=/b.json".into(), ConfigSource::Env)
        );
        assert!(
            env_cfg.disk_cache_noop_warning().is_some(),
            "disk_cache_dir without disk_cache_mb > 0 must warn"
        );

        let effective = env_cfg.with_cli_overrides(&CliOverrides {
            cache_mb: Some(1024),
            tile_cache_mb: None,
            disk_cache_mb: Some(256),
            disk_cache_dir: None,
            mosaics: vec!["c=/c.json".into()],
            trust_proxy_headers: None,
            public_url: None,
            disable_html_ui: None,
        });
        let eff_map: HashMap<&str, (String, ConfigSource)> = effective
            .effective_entries_with_sources()
            .into_iter()
            .map(|(k, v, s)| (k, (v, s)))
            .collect();
        assert_eq!(eff_map[CACHE_MB_ENV], ("1024".into(), ConfigSource::Flag));
        assert_eq!(eff_map[TILE_CACHE_MB_ENV], ("64".into(), ConfigSource::Env));
        assert_eq!(eff_map[DISK_CACHE_MB_ENV], ("256".into(), ConfigSource::Flag));
        assert_eq!(
            eff_map[DISK_CACHE_DIR_ENV],
            ("/var/cache/cogzilla".into(), ConfigSource::Env)
        );
        assert_eq!(eff_map[MOSAIC_ENV], ("c=/c.json".into(), ConfigSource::Flag));
        assert!(
            effective.disk_cache_noop_warning().is_none(),
            "disk_cache_mb > 0 clears the no-op warning"
        );

        // Unparseable env var falls back to default and reports ConfigSource::Default.
        let (bad_cfg, bad_warnings) = lookup(&[(CACHE_MB_ENV, "not_a_number")]);
        assert_eq!(bad_warnings.len(), 1);
        let bad_entry = bad_cfg
            .effective_entries_with_sources()
            .into_iter()
            .find(|(k, _, _)| *k == CACHE_MB_ENV)
            .unwrap();
        assert_eq!(bad_entry.1, DEFAULT_CACHE_MB.to_string());
        assert_eq!(bad_entry.2, ConfigSource::Default);
    }

    #[test]
    fn trust_proxy_headers_and_public_url_parsing() {
        // Safe defaults: trust_proxy_headers is false and public_url is None.
        let (def, w0) = lookup(&[]);
        assert!(!def.trust_proxy_headers);
        assert_eq!(def.public_url, None);
        assert!(w0.is_empty());

        // Valid env vars normalize trailing slashes and scheme casing.
        let (cfg, w1) = lookup(&[
            (TRUST_PROXY_HEADERS_ENV, "true"),
            (PUBLIC_URL_ENV, "HTTPS://cdn.example.com/tiles/"),
        ]);
        assert!(w1.is_empty(), "unexpected warnings: {w1:?}");
        assert!(cfg.trust_proxy_headers);
        assert_eq!(cfg.public_url.as_deref(), Some("https://cdn.example.com/tiles"));
        assert_eq!(
            split_public_url(cfg.public_url.as_deref().unwrap()),
            Some(("https://cdn.example.com/tiles".into(), "/tiles".into()))
        );

        // Root public_url has empty prefix.
        let (root_cfg, w2) = lookup(&[(PUBLIC_URL_ENV, "https://tiles.example.com/")]);
        assert!(w2.is_empty());
        assert_eq!(root_cfg.public_url.as_deref(), Some("https://tiles.example.com"));
        assert_eq!(
            split_public_url(root_cfg.public_url.as_deref().unwrap()),
            Some(("https://tiles.example.com".into(), String::new()))
        );

        // Invalid public URLs emit warnings and fall back to None.
        for bad in [
            "ftp://example.com",
            "https://user:pass@example.com",
            "https://example.com/tiles?a=1",
            "https://example.com/tiles#frag",
            "https://example.com//evil",
            "https://example.com/../evil",
            "not a url",
        ] {
            let (c, w) = lookup(&[(PUBLIC_URL_ENV, bad)]);
            assert_eq!(c.public_url, None, "should reject {bad:?}");
            assert!(
                w.iter().any(|w| w.var == PUBLIC_URL_ENV),
                "expected warning for {bad:?}"
            );
        }
    }

    #[test]
    fn disable_html_ui_parsing_and_override() {
        let (def, w0) = lookup(&[]);
        assert!(!def.disable_html_ui);
        assert!(w0.is_empty());

        let (env_cfg, w1) = lookup(&[(DISABLE_HTML_UI_ENV, "true")]);
        assert!(w1.is_empty());
        assert!(env_cfg.disable_html_ui);
        assert!(env_cfg.engine_boot_config().disable_html_ui);

        let cli_off = env_cfg.with_cli_overrides(&CliOverrides {
            disable_html_ui: Some(false),
            ..CliOverrides::default()
        });
        assert!(!cli_off.disable_html_ui);
        let entry = cli_off
            .effective_entries_with_sources()
            .into_iter()
            .find(|(k, _, _)| *k == DISABLE_HTML_UI_ENV)
            .unwrap();
        assert_eq!((entry.1.as_str(), entry.2), ("false", ConfigSource::Flag));
    }

    #[test]
    fn working_memory_budget_env_and_auto_sizing_tiers_1755() {
        let mib = 1024 * 1024;
        // 512 MiB Lambda with 64 MiB cache -> (512 - 192)/2 = 160 MiB (>= 128 MiB floor).
        assert_eq!(
            compute_auto_working_mem_bytes(Some(512 * mib), 64, 0),
            160 * mib
        );
        // 4 GiB container with 256 MiB cache -> (4096 - 384)/2 = 1856 MiB.
        assert_eq!(
            compute_auto_working_mem_bytes(Some(4096 * mib), 256, 0),
            1856 * mib
        );
        // 128 GiB host clamps to 16 GiB ceiling.
        assert_eq!(
            compute_auto_working_mem_bytes(Some(128 * 1024 * mib), 256, 0),
            16 * 1024 * mib
        );
        // Unknown RAM falls back to 2 GiB.
        assert_eq!(
            compute_auto_working_mem_bytes(None, 256, 0),
            2048 * mib
        );
        // Explicit override & 0 (unlimited).
        assert_eq!(resolve_working_mem_bytes(Some(2048), 256, 0), 2048 * mib);
        assert_eq!(resolve_working_mem_bytes(Some(0), 256, 0), u64::MAX);

        let (cfg, warnings) = lookup(&[(MAX_WORKING_MEM_MB_ENV, "2048")]);
        assert!(warnings.is_empty());
        assert_eq!(cfg.max_working_mem_mb, Some(2048));
        assert_eq!(cfg.engine_boot_config().max_working_mem_mb, Some(2048));
    }
}
