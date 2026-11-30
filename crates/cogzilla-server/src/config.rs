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
pub const MOSAIC_ENV: &str = "COGZILLA_MOSAIC";

/// Default decoded block cache size in MiB when booting from environment variables.
pub const DEFAULT_CACHE_MB: usize = 256;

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

/// Effective server configuration, parsed once at startup.
#[derive(Clone, Debug)]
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
    pub mosaics: Vec<String>,
    cache_control: HeaderValue,
    zarr_cache_control: HeaderValue,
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
) -> u64 {
    let Some(raw) = get(var) else {
        return default;
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return default;
    }
    match trimmed.parse::<u64>() {
        Ok(v) => v,
        Err(_) => {
            warnings.push(ConfigWarning {
                var,
                raw,
                reason: format!("expected non-negative integer; using default {default}"),
            });
            default
        }
    }
}

fn parse_usize(
    get: &dyn Fn(&str) -> Option<String>,
    var: &'static str,
    default: usize,
    warnings: &mut Vec<ConfigWarning>,
) -> usize {
    let Some(raw) = get(var) else {
        return default;
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return default;
    }
    match trimmed.parse::<usize>() {
        Ok(v) => v,
        Err(_) => {
            warnings.push(ConfigWarning {
                var,
                raw,
                reason: format!("expected non-negative integer; using default {default}"),
            });
            default
        }
    }
}

fn parse_optional_usize(
    get: &dyn Fn(&str) -> Option<String>,
    var: &'static str,
    warnings: &mut Vec<ConfigWarning>,
) -> Option<usize> {
    let raw = get(var)?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    match trimmed.parse::<usize>() {
        Ok(v) => Some(v),
        Err(_) => {
            warnings.push(ConfigWarning {
                var,
                raw,
                reason: "expected non-negative integer; using dynamic default".into(),
            });
            None
        }
    }
}

fn parse_bool_enabled(
    get: &dyn Fn(&str) -> Option<String>,
    var: &'static str,
    default: bool,
    warnings: &mut Vec<ConfigWarning>,
) -> bool {
    let Some(raw) = get(var) else {
        return default;
    };
    let s = raw.trim().to_ascii_lowercase();
    if s.is_empty() {
        return default;
    }
    match s.as_str() {
        "1" | "on" | "true" | "yes" | "enabled" => true,
        "0" | "off" | "false" | "no" | "disabled" | "none" => false,
        _ => {
            warnings.push(ConfigWarning {
                var,
                raw,
                reason: format!("expected on/off or true/false; using default {default}"),
            });
            default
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
        let cache_control_max_age_secs = parse_u64(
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
        let zarr_cache_control_max_age_secs = if has_new_zarr {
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
            let val = parse_u64(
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
            val
        } else {
            cache_control_max_age_secs
        };
        let max_statistics_features = parse_usize(
            get,
            MAX_STATISTICS_FEATURES_ENV,
            DEFAULT_MAX_STATISTICS_FEATURES,
            &mut warnings,
        );
        let max_zones_bytes = parse_usize(
            get,
            MAX_ZONES_BYTES_ENV,
            DEFAULT_MAX_ZONES_BYTES,
            &mut warnings,
        );
        let max_batch_points = parse_usize(
            get,
            MAX_BATCH_POINTS_ENV,
            DEFAULT_MAX_BATCH_POINTS,
            &mut warnings,
        );
        let max_batch_blocks = parse_usize(
            get,
            MAX_BATCH_BLOCKS_ENV,
            DEFAULT_MAX_BATCH_BLOCKS,
            &mut warnings,
        );
        let body_timeout_secs = parse_u64(
            get,
            BODY_TIMEOUT_SECS_ENV,
            DEFAULT_BODY_TIMEOUT_SECS,
            &mut warnings,
        );
        let shutdown_timeout_secs = parse_u64(
            get,
            SHUTDOWN_TIMEOUT_SECS_ENV,
            DEFAULT_SHUTDOWN_TIMEOUT_SECS,
            &mut warnings,
        );
        let aimd_enabled = parse_bool_enabled(get, AIMD_ENV, true, &mut warnings);
        let aimd_target_ms = parse_u64(
            get,
            AIMD_TARGET_MS_ENV,
            DEFAULT_AIMD_TARGET_MS,
            &mut warnings,
        )
        .max(10);
        let aimd_min_limit =
            parse_optional_usize(get, AIMD_MIN_LIMIT_ENV, &mut warnings).map(|v| v.max(1));
        let aimd_max_limit = parse_usize(
            get,
            AIMD_MAX_LIMIT_ENV,
            DEFAULT_AIMD_MAX_LIMIT,
            &mut warnings,
        )
        .max(aimd_min_limit.unwrap_or(1));
        let raw_max_tilesize = parse_usize(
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

        let cache_mb = parse_usize(get, CACHE_MB_ENV, DEFAULT_CACHE_MB, &mut warnings);
        let tile_cache_mb = parse_usize(get, TILE_CACHE_MB_ENV, 0, &mut warnings);
        let disk_cache_mb = parse_u64(get, DISK_CACHE_MB_ENV, 0, &mut warnings);
        let disk_cache_dir = get(DISK_CACHE_DIR_ENV)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .map(std::path::PathBuf::from);
        let mosaics = get(MOSAIC_ENV)
            .map(|s| {
                s.split(',')
                    .map(str::trim)
                    .filter(|p| !p.is_empty())
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();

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
            mosaics,
            cache_control: format_cache_control(cache_control_max_age_secs),
            zarr_cache_control: format_cache_control(zarr_cache_control_max_age_secs),
        };
        (cfg, warnings)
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

    /// Build an [`crate::EngineBootConfig`] from this configuration's cache settings.
    pub fn engine_boot_config(&self) -> crate::EngineBootConfig {
        crate::EngineBootConfig {
            cache_mb: self.cache_mb,
            tile_cache_mb: self.tile_cache_mb,
            disk_cache_mb: self.disk_cache_mb,
            disk_cache_dir: self.disk_cache_dir.clone(),
        }
    }

    /// Enumerable list of `(ENV_VAR, effective_value)` pairs for `--print-config` and diagnostics.
    pub fn effective_entries(&self) -> Vec<(&'static str, String)> {
        vec![
            (CACHE_CONTROL_MAX_AGE_ENV, self.cache_control_max_age_secs.to_string()),
            (ZARR_CACHE_CONTROL_MAX_AGE_ENV, self.zarr_cache_control_max_age_secs.to_string()),
            (MAX_STATISTICS_FEATURES_ENV, self.max_statistics_features.to_string()),
            (MAX_ZONES_BYTES_ENV, self.max_zones_bytes.to_string()),
            (MAX_BATCH_POINTS_ENV, self.max_batch_points.to_string()),
            (MAX_BATCH_BLOCKS_ENV, self.max_batch_blocks.to_string()),
            (BODY_TIMEOUT_SECS_ENV, self.body_timeout_secs.to_string()),
            (SHUTDOWN_TIMEOUT_SECS_ENV, self.shutdown_timeout_secs.to_string()),
            (AIMD_ENV, self.aimd_enabled.to_string()),
            (AIMD_TARGET_MS_ENV, self.aimd_target_ms.to_string()),
            (
                AIMD_MIN_LIMIT_ENV,
                self.aimd_min_limit
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "auto".into()),
            ),
            (AIMD_MAX_LIMIT_ENV, self.aimd_max_limit.to_string()),
            (MAX_TILESIZE_ENV, self.max_tilesize.to_string()),
            (CACHE_MB_ENV, self.cache_mb.to_string()),
            (TILE_CACHE_MB_ENV, self.tile_cache_mb.to_string()),
            (DISK_CACHE_MB_ENV, self.disk_cache_mb.to_string()),
            (
                DISK_CACHE_DIR_ENV,
                self.disk_cache_dir
                    .as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|| "none".into()),
            ),
            (
                MOSAIC_ENV,
                if self.mosaics.is_empty() {
                    "none".into()
                } else {
                    self.mosaics.join(",")
                },
            ),
        ]
    }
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
        assert_eq!(cfg.effective_entries().len(), 18);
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
        let workspace_crates = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("crates/ directory");
        let mut files = Vec::new();
        for entry in std::fs::read_dir(workspace_crates).unwrap().flatten() {
            let src = entry.path().join("src");
            if src.is_dir() {
                collect_rs_files(&src, &mut files);
            }
        }
        assert!(!files.is_empty());

        let mut readers: HashMap<String, Vec<String>> = HashMap::new();
        // Seed every variable owned by `Config::from_lookup` (declared via `pub const *_ENV`
        // rather than inline `env::var("COGZILLA_...")`) so duplicates elsewhere are caught.
        for (var, _) in Config::from_lookup(&|_| None).0.effective_entries() {
            readers
                .entry(var.to_string())
                .or_default()
                .push("cogzilla-server/src/config.rs".to_string());
        }
        readers
            .entry("COGZILLA_ZARR_CACHE_CONTROL_MAX_AGE".to_string())
            .or_default()
            .push("cogzilla-server/src/config.rs".to_string());
        for file in files {
            let content = std::fs::read_to_string(&file).unwrap();
            // Stop before `#[cfg(test)]` modules so test fixtures don't count as production readers.
            let prod = content.split("#[cfg(test)]").next().unwrap_or(&content);
            let rel = file
                .strip_prefix(workspace_crates)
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
}
