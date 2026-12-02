#![deny(unsafe_code)]

mod alloc_tune;

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use std::net::SocketAddr;
use std::path::PathBuf;

use clap::Parser;
use cogzilla_server::{CliOverrides, Config, ConfigWarning, boot_engine, serve};

#[derive(Parser, Debug)]
#[command(
    name = "cogzilla-server",
    version,
    about = "Ultra-fast COG & STAC tile server"
)]
struct Args {
    /// Address to bind HTTP server
    #[arg(long, default_value = "127.0.0.1:8080")]
    bind: SocketAddr,

    /// Decoded block cache size in MiB (tier 1, RAM; overrides COGZILLA_CACHE_MB, default 256)
    #[arg(long)]
    cache_mb: Option<usize>,

    /// Optional encoded-tile micro-cache size in MiB (overrides COGZILLA_TILE_CACHE_MB, default 0)
    #[arg(long)]
    tile_cache_mb: Option<usize>,

    /// Optional directory for persistent compressed-block cache (tier 2, local disk/NVMe; overrides COGZILLA_DISK_CACHE_DIR)
    #[arg(long)]
    disk_cache_dir: Option<PathBuf>,

    /// Maximum disk cache size in MiB (overrides COGZILLA_DISK_CACHE_MB, default 0 = tier 2 disabled)
    #[arg(long)]
    disk_cache_mb: Option<u64>,

    /// Pre-registered local COG datasets as `name=/path/to/file.tif` (repeatable)
    #[arg(long = "dataset")]
    datasets: Vec<String>,

    /// Pre-registered multi-COG scenes as `name=band1.tif,band2.tif[,band3.tif]` (Landsat RGB / SAR VV+VH)
    #[arg(long = "scene")]
    scenes: Vec<String>,

    /// Pre-registered spatial mosaic catalogs as `name=/path/to/catalog.json` (repeatable; overrides COGZILLA_MOSAIC)
    #[arg(long = "mosaic")]
    mosaics: Vec<String>,

    /// Honor X-Forwarded-Host, X-Forwarded-Proto, and X-Forwarded-Prefix headers (overrides COGZILLA_TRUST_PROXY_HEADERS, default false)
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    trust_proxy_headers: Option<bool>,

    /// Fixed public base URL (e.g. https://tiles.example.com or https://tiles.example.com/prefix; overrides COGZILLA_PUBLIC_URL)
    #[arg(long)]
    public_url: Option<String>,

    /// Disable HTML UI pages (/, /docs, */map.html, */viewer, etc.; overrides COGZILLA_DISABLE_HTML_UI, default false)
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    disable_html_ui: Option<bool>,

    /// Print effective configuration (after applying CLI flags over env vars and defaults) and exit
    #[arg(long)]
    print_config: bool,
}

impl Args {
    fn cli_overrides(&self) -> CliOverrides {
        CliOverrides {
            cache_mb: self.cache_mb,
            tile_cache_mb: self.tile_cache_mb,
            disk_cache_mb: self.disk_cache_mb,
            disk_cache_dir: self.disk_cache_dir.clone(),
            mosaics: self.mosaics.clone(),
            trust_proxy_headers: self.trust_proxy_headers,
            public_url: self.public_url.clone(),
            disable_html_ui: self.disable_html_ui,
        }
    }
}

fn parse_dataset_spec(spec: &str) -> Result<(&str, &str), String> {
    spec.split_once('=')
        .ok_or_else(|| format!("Invalid --dataset '{spec}', expected name=/path/to/file.tif"))
}

fn parse_scene_spec(spec: &str) -> Result<(&str, Vec<&str>), String> {
    let (name, paths_str) = spec
        .split_once('=')
        .ok_or_else(|| format!("Invalid --scene '{spec}', expected name=b1.tif,b2.tif[,b3.tif]"))?;
    Ok((name, paths_str.split(',').collect()))
}

fn format_open_url(bind: SocketAddr) -> String {
    // A wildcard bind is not an address a browser can open; inside a container
    // the published port may also differ, but this is right for the default.
    let open_host = if bind.ip().is_unspecified() {
        "localhost".to_string()
    } else if bind.is_ipv6() {
        format!("[{}]", bind.ip())
    } else {
        bind.ip().to_string()
    };
    format!("http://{open_host}:{}/", bind.port())
}

fn format_print_config(
    cfg: &Config,
    warnings: &[ConfigWarning],
    library_entries: &[(&'static str, String, cogzilla_server::config::ConfigSource)],
) -> (String, Vec<String>) {
    use std::fmt::Write;

    let mut out = String::new();
    for (var, val, source) in cfg.effective_entries_with_sources() {
        let _ = writeln!(out, "{var}={val} ({source})");
    }
    for (var, val, source) in library_entries {
        let _ = writeln!(out, "{var}={val} ({source})");
    }
    let mut stderr_warnings: Vec<String> = warnings
        .iter()
        .map(|w| format!("warning: {w}"))
        .collect();
    if let Some(noop) = cfg.disk_cache_noop_warning() {
        stderr_warnings.push(format!("warning: {noop}"));
    }
    (out, stderr_warnings)
}

/// Stack size for Tokio runtime worker and blocking threads (16 MiB).
///
/// Tokio defaults to 2 MiB (and macOS secondary threads default to 512 KiB) when
/// `RUST_MIN_STACK` is unset, which overflows on standard COG tile requests in
/// unoptimized debug builds. Reserving 16 MiB of virtual address space on 64-bit
/// platforms incurs zero physical RSS until pages are actually faulted in.
const WORKER_THREAD_STACK_BYTES: usize = 16 * 1024 * 1024;

fn main() {
    alloc_tune::configure_mimalloc_defaults();
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(cores)
        .max_blocking_threads(cores + 4)
        .thread_stack_size(WORKER_THREAD_STACK_BYTES)
        .thread_keep_alive(std::time::Duration::from_secs(60))
        .enable_all()
        .build()
        .expect("failed to build Tokio runtime");
    rt.block_on(async_main());
}

async fn async_main() {
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let args = Args::parse();
    if let Some(ref raw_url) = args.public_url
        && let Err(reason) = cogzilla_server::config::normalize_public_url(raw_url)
    {
        eprintln!("Invalid --public-url '{raw_url}': {reason}");
        std::process::exit(2);
    }
    let overrides = args.cli_overrides();
    if args.print_config {
        let (env_cfg, warnings) = Config::from_env();
        let effective_cfg = env_cfg.with_cli_overrides(&overrides);
        let library_entries = cogzilla_server::config::library_entries_with_sources();
        let (stdout, stderr_warnings) =
            format_print_config(&effective_cfg, &warnings, &library_entries);
        print!("{stdout}");
        for w in &stderr_warnings {
            eprintln!("{w}");
        }
        return;
    }
    let effective_cfg = Config::global().with_cli_overrides(&overrides);
    let engine = match boot_engine(
        Some(effective_cfg.engine_boot_config()),
        &args.mosaics,
        true,
    )
    .await
    {
        Ok(engine) => engine,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    };

    for spec in &args.datasets {
        let (name, path) = match parse_dataset_spec(spec) {
            Ok(pair) => pair,
            Err(msg) => {
                eprintln!("{msg}");
                std::process::exit(1);
            }
        };
        match engine.store.register_local(name, path) {
            Ok(cog) => {
                let ifd = cog.index.full_res();
                tracing::info!(
                    dataset = name,
                    width = ifd.width,
                    height = ifd.height,
                    bands = ifd.samples_per_pixel,
                    overviews = cog.index.ifds.len().saturating_sub(1),
                    "registered local COG"
                );
            }
            Err(e) => {
                eprintln!("Failed to open dataset '{name}' ({path}): {e}");
                std::process::exit(1);
            }
        }
    }

    for spec in &args.scenes {
        let (name, paths) = match parse_scene_spec(spec) {
            Ok(pair) => pair,
            Err(msg) => {
                eprintln!("{msg}");
                std::process::exit(1);
            }
        };
        match engine.register_local_scene(name, &paths) {
            Ok(cogs) => {
                tracing::info!(scene = name, assets = cogs.len(), "registered multi-COG scene");
            }
            Err(e) => {
                eprintln!("Failed to open scene '{name}': {e}");
                std::process::exit(1);
            }
        }
    }

    tracing::info!(bind = %args.bind, cache_mb = effective_cfg.cache_mb, "cogzilla-server listening");
    let open_url = format_open_url(args.bind);
    eprintln!("\n  Open {open_url} for a map with live demos.\n");
    if let Err(e) = serve(engine, args.bind).await {
        eprintln!("server error: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::error::ErrorKind;
    use cogzilla_server::config::{
        CACHE_MB_ENV, DEFAULT_CACHE_MB, DEFAULT_DISABLE_HTML_UI, DEFAULT_DISK_CACHE_MB,
        DEFAULT_TILE_CACHE_MB, DEFAULT_TRUST_PROXY_HEADERS, DISABLE_HTML_UI_ENV,
        DISK_CACHE_DIR_ENV, DISK_CACHE_MB_ENV, MOSAIC_ENV, PUBLIC_URL_ENV, TILE_CACHE_MB_ENV,
        TRUST_PROXY_HEADERS_ENV, normalize_public_url,
    };

    #[test]
    fn version_flag_reports_package_version() {
        let err = Args::try_parse_from(["cogzilla-server", "--version"]).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::DisplayVersion);
        let msg = err.to_string();
        assert!(
            msg.contains(env!("CARGO_PKG_VERSION")),
            "expected version {} in '{msg}'",
            env!("CARGO_PKG_VERSION")
        );
    }

    #[test]
    fn cli_flag_overrides_env_and_env_overrides_default() {
        let (env_cfg, warnings) = Config::from_lookup(&|k| match k {
            CACHE_MB_ENV => Some("128".into()),
            TILE_CACHE_MB_ENV => Some("32".into()),
            DISK_CACHE_MB_ENV => Some("64".into()),
            DISK_CACHE_DIR_ENV => Some("/env/disk".into()),
            MOSAIC_ENV => Some("env_m=/env/m.json".into()),
            _ => None,
        });
        assert!(warnings.is_empty());

        // No CLI flags: env wins over default.
        let args_none = Args::try_parse_from(["cogzilla-server"]).unwrap();
        let eff_env = env_cfg.with_cli_overrides(&args_none.cli_overrides());
        assert_eq!(eff_env.cache_mb, 128);
        assert_eq!(eff_env.tile_cache_mb, 32);
        assert_eq!(eff_env.disk_cache_mb, 64);
        assert_eq!(eff_env.disk_cache_dir, Some(PathBuf::from("/env/disk")));
        assert_eq!(eff_env.mosaics, vec!["env_m=/env/m.json"]);

        // CLI flags override env.
        let args_flags = Args::try_parse_from([
            "cogzilla-server",
            "--cache-mb",
            "1024",
            "--tile-cache-mb",
            "16",
            "--disk-cache-mb",
            "256",
            "--disk-cache-dir",
            "/flag/disk",
            "--mosaic",
            "flag_m=/flag/m.json",
        ])
        .unwrap();
        let eff_flag = env_cfg.with_cli_overrides(&args_flags.cli_overrides());
        assert_eq!(eff_flag.cache_mb, 1024);
        assert_eq!(eff_flag.tile_cache_mb, 16);
        assert_eq!(eff_flag.disk_cache_mb, 256);
        assert_eq!(eff_flag.disk_cache_dir, Some(PathBuf::from("/flag/disk")));
        assert_eq!(eff_flag.mosaics, vec!["flag_m=/flag/m.json"]);

        // Neither CLI flag nor env: shared default constant wins.
        let (default_cfg, _) = Config::from_lookup(&|_| None);
        let eff_default = default_cfg.with_cli_overrides(&args_none.cli_overrides());
        assert_eq!(eff_default.cache_mb, DEFAULT_CACHE_MB);
        assert_eq!(eff_default.tile_cache_mb, DEFAULT_TILE_CACHE_MB);
        assert_eq!(eff_default.disk_cache_mb, DEFAULT_DISK_CACHE_MB);
        assert_eq!(eff_default.disk_cache_dir, None);
        assert!(eff_default.mosaics.is_empty());
    }

    #[test]
    fn print_config_reflects_cli_overrides_and_sources() {
        let lookup = |k: &str| match k {
            CACHE_MB_ENV => Some("128".into()),
            TILE_CACHE_MB_ENV => Some("32".into()),
            "COGZILLA_ZARR_MAX_CHUNKS_PER_REQUEST" => Some("512".into()),
            "COGZILLA_RANGE_GAP_KB" => Some("64".into()),
            "COGZILLA_GPU_POLICY" => Some("never".into()),
            _ => None,
        };
        let (env_cfg, warnings) = Config::from_lookup(&lookup);
        let library_entries =
            cogzilla_server::config::library_entries_with_sources_from_lookup(&lookup);
        let args = Args::try_parse_from([
            "cogzilla-server",
            "--print-config",
            "--cache-mb",
            "768",
            "--disk-cache-dir",
            "/tmp/cogzilla-cache",
        ])
        .unwrap();
        assert!(args.print_config);
        let effective = env_cfg.with_cli_overrides(&args.cli_overrides());
        let (stdout, stderr_warnings) =
            format_print_config(&effective, &warnings, &library_entries);

        assert!(stdout.contains("COGZILLA_CACHE_MB=768 (flag)\n"), "{stdout}");
        assert!(stdout.contains("COGZILLA_TILE_CACHE_MB=32 (env)\n"), "{stdout}");
        assert!(stdout.contains("COGZILLA_DISK_CACHE_MB=0 (default)\n"), "{stdout}");
        assert!(
            stdout.contains("COGZILLA_DISK_CACHE_DIR=/tmp/cogzilla-cache (flag)\n"),
            "{stdout}"
        );
        assert!(
            stdout.contains("COGZILLA_ZARR_MAX_CHUNKS_PER_REQUEST=512 (env)\n"),
            "{stdout}"
        );
        assert!(
            stdout.contains("COGZILLA_ZARR_MAX_TIMESERIES_CHUNKS=4096 (default)\n"),
            "{stdout}"
        );
        assert!(
            stdout.contains("COGZILLA_RANGE_GAP_KB=64 (env)\n"),
            "{stdout}"
        );
        #[cfg(feature = "gpu")]
        assert!(
            stdout.contains("COGZILLA_GPU_POLICY=never (env)\n"),
            "{stdout}"
        );
        // --disk-cache-dir without non-zero disk cache size emits a clear warning.
        assert_eq!(stderr_warnings.len(), 1, "warnings: {stderr_warnings:?}");
        assert!(stderr_warnings[0].contains("/tmp/cogzilla-cache"));
        assert!(stderr_warnings[0].contains("0 MiB"));
    }

    #[test]
    fn default_args_have_expected_values() {
        let args = Args::try_parse_from(["cogzilla-server"]).unwrap();
        assert_eq!(args.bind, "127.0.0.1:8080".parse::<SocketAddr>().unwrap());
        assert_eq!(args.cache_mb, None);
        assert_eq!(args.tile_cache_mb, None);
        assert_eq!(args.disk_cache_dir, None);
        assert_eq!(args.disk_cache_mb, None);
        assert!(args.datasets.is_empty());
        assert!(args.scenes.is_empty());
        assert!(args.mosaics.is_empty());
        assert_eq!(args.trust_proxy_headers, None);
        assert_eq!(args.public_url, None);
        assert_eq!(args.disable_html_ui, None);
        assert!(!args.print_config);
    }

    #[test]
    fn help_flag_displays_usage() {
        let err = Args::try_parse_from(["cogzilla-server", "--help"]).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::DisplayHelp);
        let msg = err.to_string();
        assert!(msg.contains("--bind"), "{msg}");
        assert!(msg.contains("--print-config"), "{msg}");
    }

    #[test]
    fn bind_flag_parses_ipv4_ipv6_and_rejects_invalid() {
        let v4 = Args::try_parse_from(["cogzilla-server", "--bind", "0.0.0.0:9090"]).unwrap();
        assert_eq!(v4.bind, "0.0.0.0:9090".parse::<SocketAddr>().unwrap());

        let v6 = Args::try_parse_from(["cogzilla-server", "--bind", "[::1]:8443"]).unwrap();
        assert_eq!(v6.bind, "[::1]:8443".parse::<SocketAddr>().unwrap());

        for bad in ["localhost:8080", "127.0.0.1", "127.0.0.1:99999", "not-an-addr"] {
            let err = Args::try_parse_from(["cogzilla-server", "--bind", bad]).unwrap_err();
            assert_eq!(err.kind(), ErrorKind::ValueValidation, "input: {bad}");
        }
    }

    #[test]
    fn boolean_option_flags_support_bare_and_explicit_values() {
        let bare = Args::try_parse_from([
            "cogzilla-server",
            "--trust-proxy-headers",
            "--disable-html-ui",
        ])
        .unwrap();
        assert_eq!(bare.trust_proxy_headers, Some(true));
        assert_eq!(bare.disable_html_ui, Some(true));

        let explicit_false = Args::try_parse_from([
            "cogzilla-server",
            "--trust-proxy-headers=false",
            "--disable-html-ui=false",
        ])
        .unwrap();
        assert_eq!(explicit_false.trust_proxy_headers, Some(false));
        assert_eq!(explicit_false.disable_html_ui, Some(false));

        let explicit_true = Args::try_parse_from([
            "cogzilla-server",
            "--trust-proxy-headers",
            "true",
            "--disable-html-ui",
            "true",
        ])
        .unwrap();
        assert_eq!(explicit_true.trust_proxy_headers, Some(true));
        assert_eq!(explicit_true.disable_html_ui, Some(true));

        let invalid =
            Args::try_parse_from(["cogzilla-server", "--trust-proxy-headers=maybe"]).unwrap_err();
        assert_eq!(invalid.kind(), ErrorKind::InvalidValue);
    }

    #[test]
    fn repeatable_dataset_scene_and_mosaic_flags_preserve_order() {
        let args = Args::try_parse_from([
            "cogzilla-server",
            "--dataset",
            "a=/tmp/a.tif",
            "--dataset",
            "b=/tmp/b.tif",
            "--scene",
            "rgb=/tmp/r.tif,/tmp/g.tif,/tmp/b.tif",
            "--scene",
            "sar=/tmp/vv.tif,/tmp/vh.tif",
            "--mosaic",
            "m1=/tmp/m1.json",
            "--mosaic",
            "m2=/tmp/m2.json",
        ])
        .unwrap();
        assert_eq!(args.datasets, vec!["a=/tmp/a.tif", "b=/tmp/b.tif"]);
        assert_eq!(
            args.scenes,
            vec![
                "rgb=/tmp/r.tif,/tmp/g.tif,/tmp/b.tif",
                "sar=/tmp/vv.tif,/tmp/vh.tif"
            ]
        );
        assert_eq!(args.mosaics, vec!["m1=/tmp/m1.json", "m2=/tmp/m2.json"]);
    }

    #[test]
    fn invalid_numeric_and_unknown_flags_are_rejected() {
        for flag in ["--cache-mb", "--tile-cache-mb", "--disk-cache-mb"] {
            let err = Args::try_parse_from(["cogzilla-server", flag, "abc"]).unwrap_err();
            assert_eq!(err.kind(), ErrorKind::ValueValidation, "flag: {flag}");

            let neg = Args::try_parse_from(["cogzilla-server", flag, "-1"]).unwrap_err();
            assert!(
                matches!(
                    neg.kind(),
                    ErrorKind::ValueValidation | ErrorKind::UnknownArgument
                ),
                "flag: {flag}, kind: {:?}",
                neg.kind()
            );
        }

        let unknown = Args::try_parse_from(["cogzilla-server", "--no-such-flag"]).unwrap_err();
        assert_eq!(unknown.kind(), ErrorKind::UnknownArgument);
    }

    #[test]
    fn cli_overrides_maps_all_fields_from_args() {
        let args = Args::try_parse_from([
            "cogzilla-server",
            "--cache-mb",
            "512",
            "--tile-cache-mb",
            "64",
            "--disk-cache-mb",
            "1024",
            "--disk-cache-dir",
            "/var/cache/cogzilla",
            "--mosaic",
            "m=/data/m.json",
            "--trust-proxy-headers=true",
            "--public-url",
            "https://tiles.example.com/v1",
            "--disable-html-ui=true",
        ])
        .unwrap();

        let overrides = args.cli_overrides();
        assert_eq!(
            overrides,
            CliOverrides {
                cache_mb: Some(512),
                tile_cache_mb: Some(64),
                disk_cache_mb: Some(1024),
                disk_cache_dir: Some(PathBuf::from("/var/cache/cogzilla")),
                mosaics: vec!["m=/data/m.json".to_string()],
                trust_proxy_headers: Some(true),
                public_url: Some("https://tiles.example.com/v1".to_string()),
                disable_html_ui: Some(true),
            }
        );
    }

    #[test]
    fn proxy_html_ui_and_public_url_precedence_cli_over_env_over_default() {
        let (env_cfg, warnings) = Config::from_lookup(&|k| match k {
            TRUST_PROXY_HEADERS_ENV => Some("true".into()),
            DISABLE_HTML_UI_ENV => Some("true".into()),
            PUBLIC_URL_ENV => Some("https://env.example.com/base/".into()),
            _ => None,
        });
        assert!(warnings.is_empty());

        // No CLI flags: env wins over default.
        let args_none = Args::try_parse_from(["cogzilla-server"]).unwrap();
        let eff_env = env_cfg.with_cli_overrides(&args_none.cli_overrides());
        assert!(eff_env.trust_proxy_headers);
        assert!(eff_env.disable_html_ui);
        assert_eq!(
            eff_env.public_url.as_deref(),
            Some("https://env.example.com/base")
        );

        // CLI flags explicitly disable env booleans and replace public_url.
        let args_override = Args::try_parse_from([
            "cogzilla-server",
            "--trust-proxy-headers=false",
            "--disable-html-ui=false",
            "--public-url",
            "https://flag.example.com/prefix/",
        ])
        .unwrap();
        let eff_flag = env_cfg.with_cli_overrides(&args_override.cli_overrides());
        assert!(!eff_flag.trust_proxy_headers);
        assert!(!eff_flag.disable_html_ui);
        assert_eq!(
            eff_flag.public_url.as_deref(),
            Some("https://flag.example.com/prefix")
        );

        // Neither CLI flag nor env: defaults win.
        let (default_cfg, _) = Config::from_lookup(&|_| None);
        let eff_default = default_cfg.with_cli_overrides(&args_none.cli_overrides());
        assert_eq!(eff_default.trust_proxy_headers, DEFAULT_TRUST_PROXY_HEADERS);
        assert_eq!(eff_default.disable_html_ui, DEFAULT_DISABLE_HTML_UI);
        assert_eq!(eff_default.public_url, None);
    }

    #[test]
    fn public_url_validation_accepts_valid_and_rejects_invalid() {
        assert_eq!(
            normalize_public_url("HTTPS://tiles.example.com/prefix/").unwrap(),
            "https://tiles.example.com/prefix"
        );
        assert_eq!(
            normalize_public_url("http://127.0.0.1:8080/").unwrap(),
            "http://127.0.0.1:8080"
        );

        for invalid in [
            "",
            "   ",
            "ftp://tiles.example.com",
            "https://user:pass@tiles.example.com",
            "https://tiles.example.com?foo=bar",
            "https://tiles.example.com#frag",
            "https://tiles.example.com/../secret",
            "https://tiles.example.com//double",
        ] {
            assert!(
                normalize_public_url(invalid).is_err(),
                "expected error for '{invalid}'"
            );
        }
    }

    #[test]
    fn format_print_config_surfaces_env_warnings_and_clears_disk_noop_when_enabled() {
        let lookup = |k: &str| match k {
            CACHE_MB_ENV => Some("not-a-number".into()),
            DISK_CACHE_DIR_ENV => Some("/var/tmp/cogzilla".into()),
            DISK_CACHE_MB_ENV => Some("128".into()),
            _ => None,
        };
        let (env_cfg, warnings) = Config::from_lookup(&lookup);
        assert_eq!(warnings.len(), 1);

        let args = Args::try_parse_from(["cogzilla-server", "--print-config"]).unwrap();
        let effective = env_cfg.with_cli_overrides(&args.cli_overrides());
        let (stdout, stderr_warnings) = format_print_config(&effective, &warnings, &[]);

        assert!(
            stdout.contains(&format!("COGZILLA_CACHE_MB={DEFAULT_CACHE_MB} (default)\n")),
            "{stdout}"
        );
        assert!(
            stdout.contains("COGZILLA_DISK_CACHE_MB=128 (env)\n"),
            "{stdout}"
        );
        assert_eq!(stderr_warnings.len(), 1, "warnings: {stderr_warnings:?}");
        assert!(stderr_warnings[0].starts_with("warning: "));
        assert!(stderr_warnings[0].contains(CACHE_MB_ENV));
    }

    #[test]
    fn format_open_url_handles_unspecified_ipv4_and_ipv6() {
        assert_eq!(
            format_open_url("0.0.0.0:8080".parse().unwrap()),
            "http://localhost:8080/"
        );
        assert_eq!(
            format_open_url("[::]:8080".parse().unwrap()),
            "http://localhost:8080/"
        );
        assert_eq!(
            format_open_url("127.0.0.1:9000".parse().unwrap()),
            "http://127.0.0.1:9000/"
        );
        assert_eq!(
            format_open_url("192.168.1.10:80".parse().unwrap()),
            "http://192.168.1.10:80/"
        );
        assert_eq!(
            format_open_url("[::1]:8443".parse().unwrap()),
            "http://[::1]:8443/"
        );
        assert_eq!(
            format_open_url("[2001:db8::1]:443".parse().unwrap()),
            "http://[2001:db8::1]:443/"
        );
    }

    #[test]
    fn parse_dataset_spec_splits_first_equals_and_rejects_missing() {
        assert_eq!(
            parse_dataset_spec("dem=/data/dem.tif").unwrap(),
            ("dem", "/data/dem.tif")
        );
        assert_eq!(
            parse_dataset_spec("weird=/data/a=b.tif").unwrap(),
            ("weird", "/data/a=b.tif")
        );
        let err = parse_dataset_spec("missing_equals").unwrap_err();
        assert!(err.contains("Invalid --dataset 'missing_equals'"), "{err}");
    }

    #[test]
    fn parse_scene_spec_splits_comma_paths_and_rejects_missing() {
        assert_eq!(
            parse_scene_spec("rgb=/a.tif,/b.tif,/c.tif").unwrap(),
            ("rgb", vec!["/a.tif", "/b.tif", "/c.tif"])
        );
        assert_eq!(
            parse_scene_spec("single=/only.tif").unwrap(),
            ("single", vec!["/only.tif"])
        );
        let err = parse_scene_spec("no_equals").unwrap_err();
        assert!(err.contains("Invalid --scene 'no_equals'"), "{err}");
    }

    #[test]
    fn worker_thread_stack_size_is_16_mib() {
        assert_eq!(WORKER_THREAD_STACK_BYTES, 16 * 1024 * 1024);
    }
}
