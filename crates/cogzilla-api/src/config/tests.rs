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
    assert_eq!(
        cfg.cache_control_max_age_secs,
        DEFAULT_CACHE_CONTROL_MAX_AGE_SECS
    );
    assert_eq!(
        cfg.zarr_cache_control_max_age_secs,
        DEFAULT_CACHE_CONTROL_MAX_AGE_SECS
    );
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
    assert_eq!(cfg.range_coalesce_ms, DEFAULT_RANGE_COALESCE_MS);
    assert_eq!(cfg.range_coalesce_max_ms, DEFAULT_RANGE_COALESCE_MAX_MS);
    assert!(!cfg.proj_network && !cfg.proj_strict_grids && cfg.proj_network_url.is_none());
    assert_eq!(cfg.effective_entries_with_sources().len(), 33);
}

#[test]
fn admin_token_is_trimmed_and_redacted_in_diagnostics() {
    let (cfg, warnings) = lookup(&[(ADMIN_TOKEN_ENV, "  super-secret-token  ")]);
    assert!(warnings.is_empty());
    assert_eq!(cfg.admin_token.as_deref(), Some("super-secret-token"));
    let dbg = format!("{cfg:?}");
    assert!(
        !dbg.contains("super-secret-token"),
        "Debug output must redact admin_token"
    );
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
    assert_eq!(
        cfg.cache_control_max_age_secs,
        DEFAULT_CACHE_CONTROL_MAX_AGE_SECS
    );
    assert_eq!(
        cfg.zarr_cache_control_max_age_secs,
        DEFAULT_CACHE_CONTROL_MAX_AGE_SECS
    );
    assert_eq!(cfg.max_statistics_features, DEFAULT_MAX_STATISTICS_FEATURES);
    assert!(cfg.aimd_enabled);
}

/// Recursively collect all `.rs` files under `dir`.
fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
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
    for (var, _, _) in Config::from_lookup(&|_| None)
        .0
        .effective_entries_with_sources()
    {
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
    assert_eq!(
        cfg.zarr_cache_control.to_str().unwrap(),
        "public, max-age=60"
    );
    assert!(
        warnings
            .iter()
            .any(|w| w.var == "COGZILLA_ZARR_CACHE_CONTROL_MAX_AGE")
    );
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
    let (cfg_z, w3) =
        Config::from_lookup(&|k| (k == MAX_ZONES_BYTES_ENV).then(|| "1048576".into()));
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
    assert_eq!(
        env_map[DISK_CACHE_MB_ENV],
        ("0".into(), ConfigSource::Default)
    );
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
        zarr_cache_mb: None,
        pmtiles_cache_mb: None,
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
    assert_eq!(
        eff_map[DISK_CACHE_MB_ENV],
        ("256".into(), ConfigSource::Flag)
    );
    assert_eq!(
        eff_map[DISK_CACHE_DIR_ENV],
        ("/var/cache/cogzilla".into(), ConfigSource::Env)
    );
    assert_eq!(
        eff_map[MOSAIC_ENV],
        ("c=/c.json".into(), ConfigSource::Flag)
    );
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
    assert_eq!(
        cfg.public_url.as_deref(),
        Some("https://cdn.example.com/tiles")
    );
    assert_eq!(
        split_public_url(cfg.public_url.as_deref().unwrap()),
        Some(("https://cdn.example.com/tiles".into(), "/tiles".into()))
    );

    // Root public_url has empty prefix.
    let (root_cfg, w2) = lookup(&[(PUBLIC_URL_ENV, "https://tiles.example.com/")]);
    assert!(w2.is_empty());
    assert_eq!(
        root_cfg.public_url.as_deref(),
        Some("https://tiles.example.com")
    );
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
fn accept_negotiation_env_defaults_off() {
    let (def, _) = lookup(&[]);
    assert!(!def.accept_negotiation && !def.engine_boot_config().accept_negotiation);
    let (on, w) = lookup(&[(ACCEPT_NEGOTIATION_ENV, "true")]);
    assert!(w.is_empty() && on.engine_boot_config().accept_negotiation);
    let entry = on
        .effective_entries_with_sources()
        .into_iter()
        .find(|(k, _, _)| *k == ACCEPT_NEGOTIATION_ENV)
        .unwrap();
    assert_eq!((entry.1.as_str(), entry.2), ("true", ConfigSource::Env));
}

#[test]
fn working_memory_budget_env_and_auto_sizing_tiers_1755() {
    let mib = 1024 * 1024;
    // 512 MiB Lambda with 64 MiB cache + 224 MiB Zarr/PMTiles + 32 MiB reserve:
    // (512 - 320)/2 = 96 MiB, raised to the 128 MiB floor.
    assert_eq!(
        compute_auto_working_mem_bytes(Some(512 * mib), 64, 0, 144, 80),
        128 * mib
    );
    // 4 GiB container with 256 MiB cache -> (4096 - 512)/2 = 1792 MiB.
    assert_eq!(
        compute_auto_working_mem_bytes(Some(4096 * mib), 256, 0, 144, 80),
        1792 * mib
    );
    // Disabling the Zarr/PMTiles caches returns their 224 MiB to the working-memory headroom.
    assert_eq!(
        compute_auto_working_mem_bytes(Some(4096 * mib), 256, 0, 0, 0),
        1904 * mib
    );
    // Larger custom budgets shrink it.
    assert_eq!(
        compute_auto_working_mem_bytes(Some(4096 * mib), 256, 0, 512, 256),
        1520 * mib
    );
    // 128 GiB host clamps to 16 GiB ceiling.
    assert_eq!(
        compute_auto_working_mem_bytes(Some(128 * 1024 * mib), 256, 0, 144, 80),
        16 * 1024 * mib
    );
    // Unknown RAM falls back to 2 GiB.
    assert_eq!(
        compute_auto_working_mem_bytes(None, 256, 0, 144, 80),
        2048 * mib
    );
    // Explicit override & 0 (unlimited).
    assert_eq!(
        resolve_working_mem_bytes(Some(2048), 256, 0, 144, 80),
        2048 * mib
    );
    assert_eq!(
        resolve_working_mem_bytes(Some(0), 256, 0, 144, 80),
        u64::MAX
    );

    let (cfg, warnings) = lookup(&[(MAX_WORKING_MEM_MB_ENV, "2048")]);
    assert!(warnings.is_empty());
    assert_eq!(cfg.max_working_mem_mb, Some(2048));
    assert_eq!(cfg.engine_boot_config().max_working_mem_mb, Some(2048));
}

#[test]
fn range_coalesce_defaults_disable_and_clamping() {
    let (def, w0) = lookup(&[]);
    assert!(w0.is_empty());
    assert_eq!(def.range_coalesce_ms, 3);
    assert_eq!(def.range_coalesce_max_ms, 10);
    assert_eq!(def.engine_boot_config().range_coalesce_ms, 3);
    assert_eq!(def.engine_boot_config().range_coalesce_max_ms, 10);

    // Explicit 0 disables cleanly.
    let (off, w1) = lookup(&[(RANGE_COALESCE_MS_ENV, "0")]);
    assert!(w1.is_empty());
    assert_eq!(off.range_coalesce_ms, 0);
    assert_eq!(off.range_coalesce_max_ms, 0);

    // Max window clamps to [window, 50]; base window clamps to <= 25.
    let (clamped, w2) = lookup(&[
        (RANGE_COALESCE_MS_ENV, "99"),
        (RANGE_COALESCE_MAX_MS_ENV, "5"),
    ]);
    assert!(w2.is_empty());
    assert_eq!(clamped.range_coalesce_ms, 25);
    assert_eq!(clamped.range_coalesce_max_ms, 25);

    let (bad, w3) = lookup(&[(RANGE_COALESCE_MS_ENV, "nope")]);
    assert_eq!(w3.len(), 1);
    assert_eq!(w3[0].var, RANGE_COALESCE_MS_ENV);
    assert_eq!(bad.range_coalesce_ms, 3);
}

#[test]
fn zarr_and_pmtiles_cache_budgets_env_and_flag_1022() {
    let (cfg, warnings) = lookup(&[]);
    assert!(warnings.is_empty());
    assert_eq!((cfg.zarr_cache_mb, cfg.pmtiles_cache_mb), (144, 80));

    let (cfg, warnings) = lookup(&[(ZARR_CACHE_MB_ENV, "0"), (PMTILES_CACHE_MB_ENV, "32")]);
    assert!(warnings.is_empty());
    assert_eq!((cfg.zarr_cache_mb, cfg.pmtiles_cache_mb), (0, 32));
    let boot = cfg.engine_boot_config();
    assert_eq!((boot.zarr_cache_mb, boot.pmtiles_cache_mb), (0, 32));

    let cfg = cfg.with_cli_overrides(&CliOverrides {
        zarr_cache_mb: Some(288),
        ..CliOverrides::default()
    });
    assert_eq!((cfg.zarr_cache_mb, cfg.pmtiles_cache_mb), (288, 32));
    let entries = cfg.effective_entries_with_sources();
    let find = |k| entries.iter().find(|e| e.0 == k).unwrap();
    assert_eq!(
        (
            find(ZARR_CACHE_MB_ENV).1.as_str(),
            find(ZARR_CACHE_MB_ENV).2
        ),
        ("288", ConfigSource::Flag)
    );
    assert_eq!(find(PMTILES_CACHE_MB_ENV).2, ConfigSource::Env);
}

#[test]
fn zarr_and_pmtiles_budgets_reach_tiler_context_1022() {
    let mib = 1024 * 1024u64;
    let (cfg, _) = lookup(&[
        (CACHE_MB_ENV, "0"),
        (ZARR_CACHE_MB_ENV, "72"),
        (PMTILES_CACHE_MB_ENV, "40"),
    ]);
    let engine = crate::TileEngine::boot(cfg.engine_boot_config());
    assert_eq!(engine.tiler.zarr_caches.remote_chunks.max_bytes(), 32 * mib);
    assert_eq!(
        engine.tiler.zarr_caches.decoded_chunks.max_bytes(),
        32 * mib
    );
    assert_eq!(engine.tiler.zarr_caches.shard_indexes.max_bytes(), 8 * mib);
    assert_eq!(engine.tiler.pmtiles.leaf_dir_cache.max_bytes(), 8 * mib);
    assert_eq!(
        engine.tiler.pmtiles.decoded_tile_cache.max_bytes(),
        32 * mib
    );

    let (cfg, _) = lookup(&[
        (CACHE_MB_ENV, "0"),
        (ZARR_CACHE_MB_ENV, "0"),
        (PMTILES_CACHE_MB_ENV, "0"),
    ]);
    let engine = crate::TileEngine::boot(cfg.engine_boot_config());
    assert_eq!(engine.tiler.zarr_caches.remote_chunks.max_bytes(), 0);
    assert_eq!(engine.tiler.zarr_caches.decoded_chunks.max_bytes(), 0);
    assert_eq!(engine.tiler.zarr_caches.shard_indexes.max_bytes(), 0);
    assert_eq!(engine.tiler.pmtiles.leaf_dir_cache.max_bytes(), 0);
    assert_eq!(engine.tiler.pmtiles.decoded_tile_cache.max_bytes(), 0);
}

#[test]
fn proj_data_and_datum_grids() {
    let (cfg, warnings) = lookup(&[]);
    assert!(warnings.is_empty());
    assert_eq!((cfg.proj_data_dir, cfg.datum_grids), (None, Vec::new()));

    let (cfg, warnings) = lookup(&[
        (PROJ_DATA_ENV, " /opt/proj "),
        (
            DATUM_GRIDS_ENV,
            "4267=us_noaa_conus.tif, EPSG:4283 = au_icsm_GDA94_GDA2020_conformal.tif,",
        ),
    ]);
    assert!(warnings.is_empty());
    assert_eq!(cfg.proj_data_dir, Some(PathBuf::from("/opt/proj")));
    assert_eq!(
        cfg.datum_grids,
        vec![
            (4267, "us_noaa_conus.tif".into()),
            (4283, "au_icsm_GDA94_GDA2020_conformal.tif".into())
        ]
    );
    assert_eq!(cfg.engine_boot_config().datum_grids, cfg.datum_grids);

    for bad in ["4267", "abc=x.tif", "4267="] {
        let (cfg, warnings) = lookup(&[(DATUM_GRIDS_ENV, bad)]);
        assert!(cfg.datum_grids.is_empty());
        assert_eq!(warnings[0].var, DATUM_GRIDS_ENV, "{bad}");
    }
}
