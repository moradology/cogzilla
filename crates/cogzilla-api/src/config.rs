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
pub const MAX_COMPRESS_BYTES_ENV: &str = "COGZILLA_MAX_COMPRESS_BYTES";
pub const MAX_BULK_COMPRESS_ENV: &str = "COGZILLA_MAX_BULK_COMPRESS";
pub const DEFAULT_MAX_COMPRESS_BYTES: usize = 16 * 1024 * 1024;
pub const DEFAULT_MAX_BULK_COMPRESS: usize = 2;
pub const MAX_TILESIZE_ENV: &str = "COGZILLA_MAX_TILESIZE";
pub const CACHE_MB_ENV: &str = "COGZILLA_CACHE_MB";
pub const TILE_CACHE_MB_ENV: &str = "COGZILLA_TILE_CACHE_MB";
/// Total Zarr byte-cache budget in MiB (shard index + raw + decoded chunks; `0` disables).
pub const ZARR_CACHE_MB_ENV: &str = "COGZILLA_ZARR_CACHE_MB";
/// Total PMTiles byte-cache budget in MiB (leaf directories + decoded tiles; `0` disables).
pub const PMTILES_CACHE_MB_ENV: &str = "COGZILLA_PMTILES_CACHE_MB";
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
/// Negotiate the image format of extensionless tile requests from the `Accept` header
/// (`image/avif` > `image/jxl` > `image/webp` > PNG, only when explicitly accepted; default `false`).
pub const ACCEPT_NEGOTIATION_ENV: &str = "COGZILLA_ACCEPT_NEGOTIATION";
/// Directory that relative [`DATUM_GRIDS_ENV`] files resolve against (#789).
pub const PROJ_DATA_ENV: &str = "COGZILLA_PROJ_DATA";
/// Comma-separated `EPSG=file` PROJ GeoTIFF horizontal shift grids, e.g.
/// `4267=us_noaa_conus.tif,4283=au_icsm_GDA94_GDA2020_conformal.tif` (#789).
pub const DATUM_GRIDS_ENV: &str = "COGZILLA_DATUM_GRIDS";
/// Range-read PROJ grids missing from `COGZILLA_PROJ_DATA` from `cdn.proj.org` (default
/// `false`: no outbound grid requests at all) (#789).
pub const PROJ_NETWORK_ENV: &str = "COGZILLA_PROJ_NETWORK";
/// Override the trusted PROJ grid base URL (e.g. a local mirror); only used when
/// [`PROJ_NETWORK_ENV`] is on, and independent of `COGZILLA_ALLOWED_URL_PREFIXES` (#789).
pub const PROJ_NETWORK_URL_ENV: &str = "COGZILLA_PROJ_NETWORK_URL";
/// Refuse Helmert fallbacks (`400`) when a datum's shift grid is unavailable (default `false`) (#789).
pub const PROJ_STRICT_GRIDS_ENV: &str = "COGZILLA_PROJ_STRICT_GRIDS";
/// Base cross-request remote range coalescing idle window in milliseconds (`0` disables; server
/// default `3`, clamped to `0..=25`).
pub const RANGE_COALESCE_MS_ENV: &str = cogzilla_tiler::RANGE_COALESCE_MS_ENV;
/// Maximum adaptive cross-request remote range coalescing hold window in milliseconds (server
/// default `10`, clamped to `range_coalesce_ms..=50`; `0` when coalescing is disabled).
pub const RANGE_COALESCE_MAX_MS_ENV: &str = cogzilla_tiler::RANGE_COALESCE_MAX_MS_ENV;

/// Default decoded block cache size in MiB (tier 1, RAM).
pub const DEFAULT_CACHE_MB: usize = 256;
/// Default encoded-tile micro-cache size in MiB (`0` = singleflight dedup only).
pub const DEFAULT_TILE_CACHE_MB: usize = 0;
/// Default Zarr byte-cache budget in MiB (16 shard index + 64 raw + 64 decoded chunks).
pub const DEFAULT_ZARR_CACHE_MB: usize = 144;
/// Default PMTiles byte-cache budget in MiB (16 leaf directories + 64 decoded tiles).
pub const DEFAULT_PMTILES_CACHE_MB: usize = 80;
/// Default compressed-block disk cache size in MiB (`0` = tier-2 disk cache disabled).
pub const DEFAULT_DISK_CACHE_MB: u64 = 0;
/// Default for [`TRUST_PROXY_HEADERS_ENV`] (`false` — safe by default).
pub const DEFAULT_TRUST_PROXY_HEADERS: bool = false;
/// Default for [`DISABLE_HTML_UI_ENV`] (`false`).
pub const DEFAULT_DISABLE_HTML_UI: bool = false;
/// Default for [`ACCEPT_NEGOTIATION_ENV`] (`false`).
pub const DEFAULT_ACCEPT_NEGOTIATION: bool = false;
/// Default server-side adaptive range coalescing idle window in milliseconds (`3 ms`).
pub const DEFAULT_RANGE_COALESCE_MS: u64 = cogzilla_tiler::DEFAULT_SERVER_COALESCE_MS;
/// Default server-side adaptive range coalescing maximum hold window in milliseconds (`10 ms`).
pub const DEFAULT_RANGE_COALESCE_MAX_MS: u64 = cogzilla_tiler::DEFAULT_SERVER_COALESCE_MAX_MS;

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
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ConfigSource {
    #[default]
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
    pub zarr_cache_mb: Option<usize>,
    pub pmtiles_cache_mb: Option<usize>,
    pub disk_cache_mb: Option<u64>,
    pub disk_cache_dir: Option<std::path::PathBuf>,
    pub mosaics: Vec<String>,
    pub trust_proxy_headers: Option<bool>,
    pub public_url: Option<String>,
    pub disable_html_ui: Option<bool>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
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
    max_compress_bytes: ConfigSource,
    max_bulk_compress: ConfigSource,
    max_tilesize: ConfigSource,
    cache_mb: ConfigSource,
    tile_cache_mb: ConfigSource,
    zarr_cache_mb: ConfigSource,
    pmtiles_cache_mb: ConfigSource,
    disk_cache_mb: ConfigSource,
    disk_cache_dir: ConfigSource,
    max_working_mem_mb: ConfigSource,
    mosaics: ConfigSource,
    admin_token: ConfigSource,
    trust_proxy_headers: ConfigSource,
    public_url: ConfigSource,
    disable_html_ui: ConfigSource,
    accept_negotiation: ConfigSource,
    range_coalesce_ms: ConfigSource,
    range_coalesce_max_ms: ConfigSource,
    proj_data_dir: ConfigSource,
    datum_grids: ConfigSource,
    proj_network: ConfigSource,
    proj_network_url: ConfigSource,
    proj_strict_grids: ConfigSource,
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
    /// Total Zarr byte-cache budget in MiB (from `COGZILLA_ZARR_CACHE_MB`, `0` disables).
    pub zarr_cache_mb: usize,
    /// Total PMTiles byte-cache budget in MiB (from `COGZILLA_PMTILES_CACHE_MB`, `0` disables).
    pub pmtiles_cache_mb: usize,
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
    /// Largest binary body eligible for in-memory compression, in bytes. Zero disables the cap.
    pub max_compress_bytes: usize,
    /// Concurrent large-body compression slots.
    pub max_bulk_compress: usize,
    /// Whether extensionless tile requests negotiate AVIF/WebP from `Accept`
    /// (from `COGZILLA_ACCEPT_NEGOTIATION`, default `false`).
    pub accept_negotiation: bool,
    /// Base cross-request remote range coalescing idle window in ms (`0` disables; server default `3`).
    pub range_coalesce_ms: u64,
    /// Maximum adaptive cross-request remote range coalescing hold window in ms (server default `10`).
    pub range_coalesce_max_ms: u64,
    /// Directory for relative datum grid files (from `COGZILLA_PROJ_DATA`).
    pub proj_data_dir: Option<std::path::PathBuf>,
    /// `(source EPSG, grid file)` horizontal shift grids (from `COGZILLA_DATUM_GRIDS`).
    pub datum_grids: Vec<(u16, String)>,
    /// Range-read missing grids from the PROJ CDN (from `COGZILLA_PROJ_NETWORK`).
    pub proj_network: bool,
    /// Trusted grid base URL override (from `COGZILLA_PROJ_NETWORK_URL`).
    pub proj_network_url: Option<String>,
    /// No Helmert fallback without a grid (from `COGZILLA_PROJ_STRICT_GRIDS`).
    pub proj_strict_grids: bool,
    cache_control: HeaderValue,
    zarr_cache_control: HeaderValue,
    sources: ConfigSources,
}

impl fmt::Debug for Config {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Config")
            .field(
                "cache_control_max_age_secs",
                &self.cache_control_max_age_secs,
            )
            .field(
                "zarr_cache_control_max_age_secs",
                &self.zarr_cache_control_max_age_secs,
            )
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
            .field("zarr_cache_mb", &self.zarr_cache_mb)
            .field("pmtiles_cache_mb", &self.pmtiles_cache_mb)
            .field("disk_cache_mb", &self.disk_cache_mb)
            .field("disk_cache_dir", &self.disk_cache_dir)
            .field("max_working_mem_mb", &self.max_working_mem_mb)
            .field("mosaics", &self.mosaics)
            .field(
                "admin_token",
                &self.admin_token.as_ref().map(|_| "<redacted>"),
            )
            .field("trust_proxy_headers", &self.trust_proxy_headers)
            .field("public_url", &self.public_url)
            .field("disable_html_ui", &self.disable_html_ui)
            .field("max_compress_bytes", &self.max_compress_bytes)
            .field("max_bulk_compress", &self.max_bulk_compress)
            .field("accept_negotiation", &self.accept_negotiation)
            .field("range_coalesce_ms", &self.range_coalesce_ms)
            .field("range_coalesce_max_ms", &self.range_coalesce_max_ms)
            .field("proj_data_dir", &self.proj_data_dir)
            .field("datum_grids", &self.datum_grids)
            .field("proj_network", &self.proj_network)
            .field("proj_network_url", &self.proj_network_url)
            .field("proj_strict_grids", &self.proj_strict_grids)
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

struct EnvReader<'a> {
    get: &'a dyn Fn(&str) -> Option<String>,
    warnings: Vec<ConfigWarning>,
}

impl<'a> EnvReader<'a> {
    fn new(get: &'a dyn Fn(&str) -> Option<String>) -> Self {
        Self {
            get,
            warnings: Vec::new(),
        }
    }

    fn parse<T>(
        &mut self,
        var: &'static str,
        default: T,
        src: &mut ConfigSource,
        parse: impl FnOnce(&str) -> Result<T, String>,
    ) -> T {
        let Some(raw) = (self.get)(var) else {
            return default;
        };
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return default;
        }
        match parse(trimmed) {
            Ok(v) => {
                *src = ConfigSource::Env;
                v
            }
            Err(reason) => {
                self.warnings.push(ConfigWarning { var, raw, reason });
                default
            }
        }
    }

    fn uint<T: std::str::FromStr + fmt::Display>(
        &mut self,
        var: &'static str,
        default: T,
        src: &mut ConfigSource,
    ) -> T {
        let msg = format!("expected non-negative integer; using default {default}");
        self.parse(var, default, src, |s| s.parse::<T>().map_err(|_| msg))
    }

    fn usize_at_least(
        &mut self,
        var: &'static str,
        minimum: usize,
        default: usize,
        src: &mut ConfigSource,
    ) -> usize {
        let Some(raw) = (self.get)(var) else {
            return default;
        };
        match raw.trim().parse::<usize>() {
            Ok(value) if value >= minimum => {
                *src = ConfigSource::Env;
                value
            }
            _ => {
                self.warnings.push(ConfigWarning {
                    var,
                    raw,
                    reason: format!("expected an integer >= {minimum}, using default {default}"),
                });
                default
            }
        }
    }

    fn opt_usize(
        &mut self,
        var: &'static str,
        err_reason: &'static str,
        src: &mut ConfigSource,
    ) -> Option<usize> {
        self.parse(var, None, src, |s| {
            s.parse::<usize>().map(Some).map_err(|_| err_reason.into())
        })
    }

    fn bool_enabled(&mut self, var: &'static str, default: bool, src: &mut ConfigSource) -> bool {
        self.parse(var, default, src, |s| {
            let lower = s.to_ascii_lowercase();
            if let Some(b) = cogzilla_tiler::parse_bool_str(&lower) {
                return Ok(b);
            }
            match lower.as_str() {
                "enabled" => Ok(true),
                "disabled" | "none" => Ok(false),
                _ => Err(format!(
                    "expected on/off or true/false; using default {default}"
                )),
            }
        })
    }

    fn nonempty(&self, var: &'static str, src: &mut ConfigSource) -> Option<String> {
        let val = (self.get)(var)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        if val.is_some() {
            *src = ConfigSource::Env;
        }
        val
    }
}

/// Parse `COGZILLA_DATUM_GRIDS` (`EPSG=file[,EPSG=file...]`).
fn parse_datum_grids(raw: &str) -> Result<Vec<(u16, String)>, String> {
    raw.split(',')
        .map(str::trim)
        .filter(|e| !e.is_empty())
        .map(|entry| {
            let (code, file) = entry
                .split_once('=')
                .ok_or_else(|| format!("expected EPSG=file, got '{entry}'; ignoring all grids"))?;
            let code = code
                .trim()
                .trim_start_matches("EPSG:")
                .parse::<u16>()
                .ok()
                .filter(|c| *c != 0);
            match (code, file.trim()) {
                (Some(c), f) if !f.is_empty() => Ok((c, f.to_string())),
                _ => Err(format!("invalid entry '{entry}'; ignoring all grids")),
            }
        })
        .collect()
}

fn apply_override<T>(dst: &mut T, src: &mut ConfigSource, val: Option<T>) {
    if let Some(v) = val {
        *dst = v;
        *src = ConfigSource::Flag;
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
        let mut r = EnvReader::new(get);
        let mut sources = ConfigSources::default();

        let cache_control_max_age_secs = r.uint(
            CACHE_CONTROL_MAX_AGE_ENV,
            DEFAULT_CACHE_CONTROL_MAX_AGE_SECS,
            &mut sources.cache_control_max_age,
        );
        // Optional per-family override for `/zarr/*`, falling back to deprecated
        // `COGZILLA_ZARR_CACHE_CONTROL_MAX_AGE` (with a warning) and then `COGZILLA_CACHE_CONTROL_MAX_AGE`.
        const LEGACY_ZARR_CACHE_CONTROL_MAX_AGE_ENV: &str = "COGZILLA_ZARR_CACHE_CONTROL_MAX_AGE";
        let has_new_zarr =
            get(ZARR_CACHE_CONTROL_MAX_AGE_ENV).is_some_and(|v| !v.trim().is_empty());
        let has_legacy_zarr =
            get(LEGACY_ZARR_CACHE_CONTROL_MAX_AGE_ENV).is_some_and(|v| !v.trim().is_empty());
        let zarr_cache_control_max_age_secs = if has_new_zarr {
            if has_legacy_zarr {
                r.warnings.push(ConfigWarning {
                    var: LEGACY_ZARR_CACHE_CONTROL_MAX_AGE_ENV,
                    raw: get(LEGACY_ZARR_CACHE_CONTROL_MAX_AGE_ENV).unwrap_or_default(),
                    reason:
                        "deprecated; ignored because COGZILLA_CACHE_CONTROL_MAX_AGE_ZARR is set"
                            .into(),
                });
            }
            r.uint(
                ZARR_CACHE_CONTROL_MAX_AGE_ENV,
                cache_control_max_age_secs,
                &mut sources.zarr_cache_control_max_age,
            )
        } else if has_legacy_zarr {
            let val = r.uint(
                LEGACY_ZARR_CACHE_CONTROL_MAX_AGE_ENV,
                cache_control_max_age_secs,
                &mut sources.zarr_cache_control_max_age,
            );
            r.warnings.push(ConfigWarning {
                var: LEGACY_ZARR_CACHE_CONTROL_MAX_AGE_ENV,
                raw: get(LEGACY_ZARR_CACHE_CONTROL_MAX_AGE_ENV).unwrap_or_default(),
                reason: format!(
                    "deprecated; migrate to COGZILLA_CACHE_CONTROL_MAX_AGE_ZARR (using {val})"
                ),
            });
            val
        } else {
            cache_control_max_age_secs
        };

        let max_statistics_features = r.uint(
            MAX_STATISTICS_FEATURES_ENV,
            DEFAULT_MAX_STATISTICS_FEATURES,
            &mut sources.max_statistics_features,
        );
        let max_zones_bytes = r.uint(
            MAX_ZONES_BYTES_ENV,
            DEFAULT_MAX_ZONES_BYTES,
            &mut sources.max_zones_bytes,
        );
        let max_batch_points = r.uint(
            MAX_BATCH_POINTS_ENV,
            DEFAULT_MAX_BATCH_POINTS,
            &mut sources.max_batch_points,
        );
        let max_batch_blocks = r.uint(
            MAX_BATCH_BLOCKS_ENV,
            DEFAULT_MAX_BATCH_BLOCKS,
            &mut sources.max_batch_blocks,
        );
        let body_timeout_secs = r.uint(
            BODY_TIMEOUT_SECS_ENV,
            DEFAULT_BODY_TIMEOUT_SECS,
            &mut sources.body_timeout_secs,
        );
        let shutdown_timeout_secs = r.uint(
            SHUTDOWN_TIMEOUT_SECS_ENV,
            DEFAULT_SHUTDOWN_TIMEOUT_SECS,
            &mut sources.shutdown_timeout_secs,
        );
        let aimd_enabled = r.bool_enabled(AIMD_ENV, true, &mut sources.aimd_enabled);
        let aimd_target_ms = r
            .uint(
                AIMD_TARGET_MS_ENV,
                DEFAULT_AIMD_TARGET_MS,
                &mut sources.aimd_target_ms,
            )
            .max(10);
        let aimd_min_limit = r
            .opt_usize(
                AIMD_MIN_LIMIT_ENV,
                "expected non-negative integer; using dynamic default",
                &mut sources.aimd_min_limit,
            )
            .map(|v| v.max(1));
        let aimd_max_limit = r
            .uint(
                AIMD_MAX_LIMIT_ENV,
                DEFAULT_AIMD_MAX_LIMIT,
                &mut sources.aimd_max_limit,
            )
            .max(aimd_min_limit.unwrap_or(1));
        let raw_max_tilesize = r.uint(
            MAX_TILESIZE_ENV,
            DEFAULT_MAX_TILESIZE as usize,
            &mut sources.max_tilesize,
        );
        let max_tilesize = if (64..=HARD_MAX_TILESIZE as usize).contains(&raw_max_tilesize) {
            raw_max_tilesize as u32
        } else {
            let clamped = raw_max_tilesize.clamp(64, HARD_MAX_TILESIZE as usize) as u32;
            if let Some(raw) = get(MAX_TILESIZE_ENV) {
                r.warnings.push(ConfigWarning {
                    var: MAX_TILESIZE_ENV,
                    raw,
                    reason: format!(
                        "clamped to allowed range 64..={HARD_MAX_TILESIZE} (using {clamped})"
                    ),
                });
            }
            clamped
        };
        let cache_mb = r.uint(CACHE_MB_ENV, DEFAULT_CACHE_MB, &mut sources.cache_mb);
        let tile_cache_mb = r.uint(
            TILE_CACHE_MB_ENV,
            DEFAULT_TILE_CACHE_MB,
            &mut sources.tile_cache_mb,
        );
        let zarr_cache_mb = r.uint(
            ZARR_CACHE_MB_ENV,
            DEFAULT_ZARR_CACHE_MB,
            &mut sources.zarr_cache_mb,
        );
        let pmtiles_cache_mb = r.uint(
            PMTILES_CACHE_MB_ENV,
            DEFAULT_PMTILES_CACHE_MB,
            &mut sources.pmtiles_cache_mb,
        );
        let disk_cache_mb = r.uint(
            DISK_CACHE_MB_ENV,
            DEFAULT_DISK_CACHE_MB,
            &mut sources.disk_cache_mb,
        );
        let disk_cache_dir = r
            .nonempty(DISK_CACHE_DIR_ENV, &mut sources.disk_cache_dir)
            .map(std::path::PathBuf::from);
        let proj_data_dir = r
            .nonempty(PROJ_DATA_ENV, &mut sources.proj_data_dir)
            .map(std::path::PathBuf::from);
        let datum_grids = r.parse(
            DATUM_GRIDS_ENV,
            Vec::new(),
            &mut sources.datum_grids,
            parse_datum_grids,
        );
        let proj_network = r.bool_enabled(PROJ_NETWORK_ENV, false, &mut sources.proj_network);
        let proj_network_url = r.nonempty(PROJ_NETWORK_URL_ENV, &mut sources.proj_network_url);
        let proj_strict_grids =
            r.bool_enabled(PROJ_STRICT_GRIDS_ENV, false, &mut sources.proj_strict_grids);
        let max_working_mem_mb = r.opt_usize(
            MAX_WORKING_MEM_MB_ENV,
            "expected non-negative integer MiB (using auto-sized default)",
            &mut sources.max_working_mem_mb,
        );
        let mosaics: Vec<String> = get(MOSAIC_ENV)
            .map(|s| {
                s.split(',')
                    .map(str::trim)
                    .filter(|p| !p.is_empty())
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();
        if !mosaics.is_empty() {
            sources.mosaics = ConfigSource::Env;
        }
        let admin_token = r.nonempty(ADMIN_TOKEN_ENV, &mut sources.admin_token);
        let trust_proxy_headers = r.bool_enabled(
            TRUST_PROXY_HEADERS_ENV,
            DEFAULT_TRUST_PROXY_HEADERS,
            &mut sources.trust_proxy_headers,
        );
        let max_compress_bytes = r.usize_at_least(
            MAX_COMPRESS_BYTES_ENV,
            0,
            DEFAULT_MAX_COMPRESS_BYTES,
            &mut sources.max_compress_bytes,
        );
        let max_bulk_compress = r
            .usize_at_least(
                MAX_BULK_COMPRESS_ENV,
                1,
                DEFAULT_MAX_BULK_COMPRESS,
                &mut sources.max_bulk_compress,
            )
            .min(tokio::sync::Semaphore::MAX_PERMITS);
        let public_url = r.parse(PUBLIC_URL_ENV, None, &mut sources.public_url, |s| {
            normalize_public_url(s)
                .map(Some)
                .map_err(|reason| format!("{reason}; ignoring {PUBLIC_URL_ENV}"))
        });
        let disable_html_ui = r.bool_enabled(
            DISABLE_HTML_UI_ENV,
            DEFAULT_DISABLE_HTML_UI,
            &mut sources.disable_html_ui,
        );
        let accept_negotiation = r.bool_enabled(
            ACCEPT_NEGOTIATION_ENV,
            DEFAULT_ACCEPT_NEGOTIATION,
            &mut sources.accept_negotiation,
        );
        let range_coalesce_ms = r
            .uint(
                RANGE_COALESCE_MS_ENV,
                DEFAULT_RANGE_COALESCE_MS,
                &mut sources.range_coalesce_ms,
            )
            .min(cogzilla_tiler::MAX_COALESCE_MS);
        let raw_coalesce_max_ms = r.uint(
            RANGE_COALESCE_MAX_MS_ENV,
            DEFAULT_RANGE_COALESCE_MAX_MS,
            &mut sources.range_coalesce_max_ms,
        );
        let range_coalesce_max_ms = if range_coalesce_ms == 0 {
            0
        } else {
            raw_coalesce_max_ms.clamp(range_coalesce_ms, cogzilla_tiler::MAX_COALESCE_MAX_MS)
        };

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
            zarr_cache_mb,
            pmtiles_cache_mb,
            disk_cache_mb,
            disk_cache_dir,
            max_working_mem_mb,
            mosaics,
            admin_token,
            trust_proxy_headers,
            public_url,
            disable_html_ui,
            max_compress_bytes,
            max_bulk_compress,
            accept_negotiation,
            range_coalesce_ms,
            range_coalesce_max_ms,
            proj_data_dir,
            datum_grids,
            proj_network,
            proj_network_url,
            proj_strict_grids,
            cache_control: format_cache_control(cache_control_max_age_secs),
            zarr_cache_control: format_cache_control(zarr_cache_control_max_age_secs),
            sources,
        };
        (cfg, r.warnings)
    }

    /// Return a new [`Config`] with any explicitly provided CLI flags applied on top of
    /// environment/default values, updating each overridden field's [`ConfigSource`] to `Flag`.
    /// Invalid public URLs are ignored, preserving the configured URL. Use
    /// [`Self::try_with_cli_overrides`] to reject invalid overrides.
    pub fn with_cli_overrides(&self, overrides: &CliOverrides) -> Self {
        let url = overrides
            .public_url
            .as_deref()
            .and_then(|u| normalize_public_url(u).ok());
        self.apply_cli_overrides(overrides, url)
    }

    /// Apply CLI overrides, reporting a [`normalize_public_url`] error for an invalid URL.
    pub fn try_with_cli_overrides(&self, overrides: &CliOverrides) -> Result<Self, String> {
        let url = overrides
            .public_url
            .as_deref()
            .map(normalize_public_url)
            .transpose()?;
        Ok(self.apply_cli_overrides(overrides, url))
    }

    fn apply_cli_overrides(&self, overrides: &CliOverrides, public_url: Option<String>) -> Self {
        let mut cfg = self.clone();
        apply_override(
            &mut cfg.cache_mb,
            &mut cfg.sources.cache_mb,
            overrides.cache_mb,
        );
        apply_override(
            &mut cfg.tile_cache_mb,
            &mut cfg.sources.tile_cache_mb,
            overrides.tile_cache_mb,
        );
        apply_override(
            &mut cfg.zarr_cache_mb,
            &mut cfg.sources.zarr_cache_mb,
            overrides.zarr_cache_mb,
        );
        apply_override(
            &mut cfg.pmtiles_cache_mb,
            &mut cfg.sources.pmtiles_cache_mb,
            overrides.pmtiles_cache_mb,
        );
        apply_override(
            &mut cfg.disk_cache_mb,
            &mut cfg.sources.disk_cache_mb,
            overrides.disk_cache_mb,
        );
        apply_override(
            &mut cfg.disk_cache_dir,
            &mut cfg.sources.disk_cache_dir,
            overrides.disk_cache_dir.clone().map(Some),
        );
        apply_override(
            &mut cfg.mosaics,
            &mut cfg.sources.mosaics,
            (!overrides.mosaics.is_empty()).then(|| overrides.mosaics.clone()),
        );
        apply_override(
            &mut cfg.trust_proxy_headers,
            &mut cfg.sources.trust_proxy_headers,
            overrides.trust_proxy_headers,
        );
        apply_override(
            &mut cfg.public_url,
            &mut cfg.sources.public_url,
            public_url.map(Some),
        );
        apply_override(
            &mut cfg.disable_html_ui,
            &mut cfg.sources.disable_html_ui,
            overrides.disable_html_ui,
        );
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
            zarr_cache_mb: self.zarr_cache_mb,
            pmtiles_cache_mb: self.pmtiles_cache_mb,
            disk_cache_mb: self.disk_cache_mb,
            disk_cache_dir: self.disk_cache_dir.clone(),
            max_working_mem_mb: self.max_working_mem_mb,
            trust_proxy_headers: self.trust_proxy_headers,
            public_url: self.public_url.clone(),
            disable_html_ui: self.disable_html_ui,
            accept_negotiation: self.accept_negotiation,
            range_coalesce_ms: self.range_coalesce_ms,
            range_coalesce_max_ms: self.range_coalesce_max_ms,
            proj_data_dir: self.proj_data_dir.clone(),
            datum_grids: self.datum_grids.clone(),
            proj_network: self.proj_network,
            proj_network_url: self.proj_network_url.clone(),
            proj_strict_grids: self.proj_strict_grids,
        }
    }

    pub(crate) fn within_binary_compression_cap(&self, bytes: usize) -> bool {
        self.max_compress_bytes == 0 || bytes <= self.max_compress_bytes
    }

    /// HTTP compression limits for `--print-config`, including their sources.
    pub fn compression_entries_with_sources(&self) -> [(&'static str, String, ConfigSource); 2] {
        [
            (
                MAX_COMPRESS_BYTES_ENV,
                self.max_compress_bytes.to_string(),
                self.sources.max_compress_bytes,
            ),
            (
                MAX_BULK_COMPRESS_ENV,
                self.max_bulk_compress.to_string(),
                self.sources.max_bulk_compress,
            ),
        ]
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
        let s = &self.sources;
        let auto_working_mem = || {
            let auto_mb = resolve_working_mem_bytes(
                None,
                self.cache_mb,
                self.tile_cache_mb,
                self.zarr_cache_mb,
                self.pmtiles_cache_mb,
            ) / (1024 * 1024);
            format!("auto ({auto_mb} MiB)")
        };
        vec![
            (
                CACHE_CONTROL_MAX_AGE_ENV,
                self.cache_control_max_age_secs.to_string(),
                s.cache_control_max_age,
            ),
            (
                ZARR_CACHE_CONTROL_MAX_AGE_ENV,
                self.zarr_cache_control_max_age_secs.to_string(),
                s.zarr_cache_control_max_age,
            ),
            (
                MAX_STATISTICS_FEATURES_ENV,
                self.max_statistics_features.to_string(),
                s.max_statistics_features,
            ),
            (
                MAX_ZONES_BYTES_ENV,
                self.max_zones_bytes.to_string(),
                s.max_zones_bytes,
            ),
            (
                MAX_BATCH_POINTS_ENV,
                self.max_batch_points.to_string(),
                s.max_batch_points,
            ),
            (
                MAX_BATCH_BLOCKS_ENV,
                self.max_batch_blocks.to_string(),
                s.max_batch_blocks,
            ),
            (
                BODY_TIMEOUT_SECS_ENV,
                self.body_timeout_secs.to_string(),
                s.body_timeout_secs,
            ),
            (
                SHUTDOWN_TIMEOUT_SECS_ENV,
                self.shutdown_timeout_secs.to_string(),
                s.shutdown_timeout_secs,
            ),
            (AIMD_ENV, self.aimd_enabled.to_string(), s.aimd_enabled),
            (
                AIMD_TARGET_MS_ENV,
                self.aimd_target_ms.to_string(),
                s.aimd_target_ms,
            ),
            (
                AIMD_MIN_LIMIT_ENV,
                self.aimd_min_limit
                    .map_or_else(|| "auto".into(), |v| v.to_string()),
                s.aimd_min_limit,
            ),
            (
                AIMD_MAX_LIMIT_ENV,
                self.aimd_max_limit.to_string(),
                s.aimd_max_limit,
            ),
            (
                MAX_TILESIZE_ENV,
                self.max_tilesize.to_string(),
                s.max_tilesize,
            ),
            (CACHE_MB_ENV, self.cache_mb.to_string(), s.cache_mb),
            (
                TILE_CACHE_MB_ENV,
                self.tile_cache_mb.to_string(),
                s.tile_cache_mb,
            ),
            (
                ZARR_CACHE_MB_ENV,
                self.zarr_cache_mb.to_string(),
                s.zarr_cache_mb,
            ),
            (
                PMTILES_CACHE_MB_ENV,
                self.pmtiles_cache_mb.to_string(),
                s.pmtiles_cache_mb,
            ),
            (
                DISK_CACHE_MB_ENV,
                self.disk_cache_mb.to_string(),
                s.disk_cache_mb,
            ),
            (
                DISK_CACHE_DIR_ENV,
                self.disk_cache_dir
                    .as_ref()
                    .map_or_else(|| "none".into(), |p| p.display().to_string()),
                s.disk_cache_dir,
            ),
            (
                MAX_WORKING_MEM_MB_ENV,
                self.max_working_mem_mb
                    .map_or_else(auto_working_mem, |mb| mb.to_string()),
                s.max_working_mem_mb,
            ),
            (
                MOSAIC_ENV,
                if self.mosaics.is_empty() {
                    "none".into()
                } else {
                    self.mosaics.join(",")
                },
                s.mosaics,
            ),
            (
                ADMIN_TOKEN_ENV,
                if self.admin_token.is_some() {
                    "<redacted>"
                } else {
                    "none"
                }
                .into(),
                s.admin_token,
            ),
            (
                TRUST_PROXY_HEADERS_ENV,
                self.trust_proxy_headers.to_string(),
                s.trust_proxy_headers,
            ),
            (
                PUBLIC_URL_ENV,
                self.public_url.clone().unwrap_or_else(|| "none".into()),
                s.public_url,
            ),
            (
                DISABLE_HTML_UI_ENV,
                self.disable_html_ui.to_string(),
                s.disable_html_ui,
            ),
            (
                ACCEPT_NEGOTIATION_ENV,
                self.accept_negotiation.to_string(),
                s.accept_negotiation,
            ),
            (
                RANGE_COALESCE_MS_ENV,
                self.range_coalesce_ms.to_string(),
                s.range_coalesce_ms,
            ),
            (
                RANGE_COALESCE_MAX_MS_ENV,
                self.range_coalesce_max_ms.to_string(),
                s.range_coalesce_max_ms,
            ),
            (
                PROJ_DATA_ENV,
                self.proj_data_dir
                    .as_ref()
                    .map_or_else(|| "none".into(), |p| p.display().to_string()),
                s.proj_data_dir,
            ),
            (
                DATUM_GRIDS_ENV,
                if self.datum_grids.is_empty() {
                    "none".into()
                } else {
                    self.datum_grids
                        .iter()
                        .map(|(c, f)| format!("{c}={f}"))
                        .collect::<Vec<_>>()
                        .join(",")
                },
                s.datum_grids,
            ),
            (
                PROJ_NETWORK_ENV,
                self.proj_network.to_string(),
                s.proj_network,
            ),
            (
                PROJ_NETWORK_URL_ENV,
                self.proj_network_url
                    .clone()
                    .unwrap_or_else(|| "none".into()),
                s.proj_network_url,
            ),
            (
                PROJ_STRICT_GRIDS_ENV,
                self.proj_strict_grids.to_string(),
                s.proj_strict_grids,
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

/// Compute the auto-sized working-memory budget from an optional effective RAM reading (bytes)
/// and configured resident cache sizes (`cache_mb`, `tile_cache_mb`, `zarr_cache_mb`,
/// `pmtiles_cache_mb`), plus [`crate::engine::DEFAULT_MOSAICJSON_CACHE_BYTES`].
///
/// Tier 1.5 `RawBlockCache` (`cache_mb / 2`) is deliberately uncounted here; it shares the
/// remaining half of `headroom` alongside OS and allocator overhead.
pub fn compute_auto_working_mem_bytes(
    effective_ram_bytes: Option<u64>,
    cache_mb: usize,
    tile_cache_mb: usize,
    zarr_cache_mb: usize,
    pmtiles_cache_mb: usize,
) -> u64 {
    let Some(ram) = effective_ram_bytes.filter(|&r| r > 0) else {
        return DEFAULT_FALLBACK_WORKING_MEM_BYTES;
    };
    let resident_reserve = (cache_mb as u64)
        .saturating_add(tile_cache_mb as u64)
        .saturating_add(zarr_cache_mb as u64)
        .saturating_add(pmtiles_cache_mb as u64)
        .saturating_mul(1024 * 1024)
        .saturating_add(crate::engine::DEFAULT_MOSAICJSON_CACHE_BYTES);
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
        if let Some(v) = parse_cgroup_limit_file(std::path::Path::new("/sys/fs/cgroup/memory.max"))
        {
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
    zarr_cache_mb: usize,
    pmtiles_cache_mb: usize,
) -> u64 {
    match max_working_mem_mb {
        Some(0) => u64::MAX,
        Some(mb) => (mb as u64).saturating_mul(1024 * 1024),
        None => compute_auto_working_mem_bytes(
            detect_effective_ram_bytes(),
            cache_mb,
            tile_cache_mb,
            zarr_cache_mb,
            pmtiles_cache_mb,
        ),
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
    let caps = cogzilla_tiler::ZarrCaps::from_lookup(get);
    let range_gap_kb = cogzilla_tiler::range_gap_threshold_bytes_from_lookup(get) / 1024;
    let entries = vec![
        (
            cogzilla_tiler::ZARR_MAX_CHUNKS_PER_REQUEST_ENV,
            caps.max_chunks_per_request.to_string(),
            positive_usize_env_source(get, cogzilla_tiler::ZARR_MAX_CHUNKS_PER_REQUEST_ENV),
        ),
        (
            cogzilla_tiler::ZARR_MAX_DECODED_WINDOW_BYTES_ENV,
            caps.max_decoded_window_bytes.to_string(),
            positive_usize_env_source(get, cogzilla_tiler::ZARR_MAX_DECODED_WINDOW_BYTES_ENV),
        ),
        (
            cogzilla_tiler::ZARR_MAX_COORD_BYTES_ENV,
            caps.max_curvilinear_coord_bytes.to_string(),
            positive_usize_env_source(get, cogzilla_tiler::ZARR_MAX_COORD_BYTES_ENV),
        ),
        (
            cogzilla_tiler::ZARR_MAX_TIMESERIES_CHUNKS_ENV,
            caps.max_timeseries_chunks.to_string(),
            positive_usize_env_source(get, cogzilla_tiler::ZARR_MAX_TIMESERIES_CHUNKS_ENV),
        ),
        (
            cogzilla_tiler::RANGE_GAP_KB_ENV,
            range_gap_kb.to_string(),
            u64_env_source(get, cogzilla_tiler::RANGE_GAP_KB_ENV),
        ),
    ];
    #[cfg(feature = "gpu")]
    let entries = {
        let mut entries = entries;
        let policy = cogzilla_tiler::gpu::PolicyOverride::from_lookup(get);
        entries.push((
            cogzilla_tiler::gpu::GPU_POLICY_ENV,
            policy.as_str().to_string(),
            gpu_policy_env_source(get, cogzilla_tiler::gpu::GPU_POLICY_ENV),
        ));
        entries
    };
    entries
}

/// Active library-crate runtime options parsed from the process environment for `--print-config`.
pub fn library_entries_with_sources() -> Vec<(&'static str, String, ConfigSource)> {
    library_entries_with_sources_from_lookup(&|k| std::env::var(k).ok())
}

#[test]
fn zero_disables_only_the_binary_compression_cap() {
    let (cfg, warnings) = Config::from_lookup(&|key| {
        matches!(key, MAX_COMPRESS_BYTES_ENV | MAX_BULK_COMPRESS_ENV).then(|| "0".into())
    });
    assert_eq!(warnings.len(), 1);
    assert_eq!(warnings[0].var, MAX_BULK_COMPRESS_ENV);
    assert!(cfg.within_binary_compression_cap(usize::MAX));
    assert_eq!(
        cfg.compression_entries_with_sources(),
        [
            (MAX_COMPRESS_BYTES_ENV, "0".into(), ConfigSource::Env),
            (
                MAX_BULK_COMPRESS_ENV,
                DEFAULT_MAX_BULK_COMPRESS.to_string(),
                ConfigSource::Default
            ),
        ]
    );
}

#[test]
fn compression_limits_warn_and_report_effective_sources() {
    for bad in ["-1", "bad", " ", "18446744073709551616"] {
        let (cfg, warnings) = Config::from_lookup(&|key| {
            matches!(key, MAX_COMPRESS_BYTES_ENV | MAX_BULK_COMPRESS_ENV).then(|| bad.into())
        });
        assert_eq!(
            warnings.iter().map(|w| w.var).collect::<Vec<_>>(),
            [MAX_COMPRESS_BYTES_ENV, MAX_BULK_COMPRESS_ENV]
        );
        assert_eq!(cfg.max_compress_bytes, DEFAULT_MAX_COMPRESS_BYTES);
        assert!(cfg.within_binary_compression_cap(DEFAULT_MAX_COMPRESS_BYTES));
        assert!(!cfg.within_binary_compression_cap(DEFAULT_MAX_COMPRESS_BYTES + 1));
        assert_eq!(cfg.max_bulk_compress, 2);
        assert!(
            cfg.compression_entries_with_sources()
                .iter()
                .all(|entry| entry.2 == ConfigSource::Default)
        );
    }
    let (cfg, warnings) = Config::from_lookup(&|key| match key {
        MAX_COMPRESS_BYTES_ENV => Some(" 4096 ".into()),
        MAX_BULK_COMPRESS_ENV => Some(usize::MAX.to_string()),
        _ => None,
    });
    assert!(warnings.is_empty());
    assert_eq!(
        cfg.compression_entries_with_sources(),
        [
            (MAX_COMPRESS_BYTES_ENV, "4096".into(), ConfigSource::Env),
            (
                MAX_BULK_COMPRESS_ENV,
                tokio::sync::Semaphore::MAX_PERMITS.to_string(),
                ConfigSource::Env
            ),
        ]
    );
}

#[test]
fn public_url_overrides_validate_before_application() {
    let (cfg, _) =
        Config::from_lookup(&|key| (key == PUBLIC_URL_ENV).then(|| "https://base.test".into()));
    let mut flags = CliOverrides {
        public_url: Some("bad".into()),
        ..Default::default()
    };
    assert!(cfg.try_with_cli_overrides(&flags).is_err());
    assert_eq!(cfg.with_cli_overrides(&flags).public_url, cfg.public_url);
    flags.public_url = Some("https://new.test/path/".into());
    let updated = cfg.try_with_cli_overrides(&flags).unwrap();
    assert_eq!(updated.public_url.as_deref(), Some("https://new.test/path"));
    assert_eq!(updated.sources.public_url, ConfigSource::Flag);
}

#[cfg(test)]
mod tests;
