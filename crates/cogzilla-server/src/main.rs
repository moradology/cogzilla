#![deny(unsafe_code)]

mod alloc_tune;

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::Duration;

use clap::{Parser, Subcommand, ValueEnum};
use cogzilla_server::{
    BakeRequest, CliOverrides, Config, ConfigWarning, bake_cog_pmtiles, boot_engine, serve_listener,
};
use tokio::net::TcpListener;

#[derive(Parser, Debug)]
#[command(
    name = "cogzilla-server",
    version,
    about = "Ultra-fast COG & STAC tile server",
    args_conflicts_with_subcommands = true
)]
struct Args {
    #[command(subcommand)]
    command: Option<Commands>,

    /// Address to bind HTTP server
    #[arg(long, default_value = "127.0.0.1:8080")]
    bind: SocketAddr,

    /// Decoded block cache size in MiB (tier 1, RAM; overrides COGZILLA_CACHE_MB, default 256)
    #[arg(long)]
    cache_mb: Option<usize>,

    /// Optional encoded-tile micro-cache size in MiB (overrides COGZILLA_TILE_CACHE_MB, default 0)
    #[arg(long)]
    tile_cache_mb: Option<usize>,

    /// Total Zarr byte-cache size in MiB (overrides COGZILLA_ZARR_CACHE_MB, default 144; 0 disables)
    #[arg(long)]
    zarr_cache_mb: Option<usize>,

    /// Total PMTiles byte-cache size in MiB (overrides COGZILLA_PMTILES_CACHE_MB, default 80; 0 disables)
    #[arg(long)]
    pmtiles_cache_mb: Option<usize>,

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

#[derive(Subcommand, Debug)]
enum Commands {
    /// Bake a COG into a static PMTiles v3 archive (WebMercatorQuad)
    Bake(BakeArgs),
}

#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
enum BakeFormat {
    Png,
    Webp,
    Jpeg,
}

#[derive(clap::Args, Debug)]
struct BakeArgs {
    /// Input COG path or URL
    input: String,
    /// Output `.pmtiles` path (written atomically)
    #[arg(long, short)]
    output: PathBuf,
    #[arg(long, default_value_t = 0)]
    min_zoom: u8,
    #[arg(long)]
    max_zoom: u8,
    #[arg(long, value_enum, default_value_t = BakeFormat::Png)]
    format: BakeFormat,
    /// Tiles rendered concurrently (default: available CPU cores)
    #[arg(long)]
    concurrency: Option<usize>,
    /// `/cog/tiles` query string for render options, e.g. "bidx=1&rescale=0,3000&colormap_name=viridis"
    #[arg(long)]
    query: Option<String>,
}

impl BakeArgs {
    fn into_request(self, cores: usize) -> BakeRequest {
        BakeRequest {
            input: self.input,
            output: self.output,
            min_zoom: self.min_zoom,
            max_zoom: self.max_zoom,
            format: format!("{:?}", self.format).to_ascii_lowercase(),
            concurrency: self.concurrency.unwrap_or(cores).max(1),
            query: self.query,
        }
    }
}

async fn run_bake(args: BakeArgs) {
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let req = args.into_request(cores);
    let engine = cogzilla_server::TileEngine::boot(Config::global().engine_boot_config());
    match bake_cog_pmtiles(&engine, &req).await {
        Ok(s) => eprintln!(
            "baked {} of {} tiles into {} ({} bytes)",
            s.tiles_written,
            s.tiles_rendered,
            req.output.display(),
            s.archive_bytes
        ),
        Err(e) => {
            eprintln!("bake failed: {e}");
            std::process::exit(1);
        }
    }
}

impl Args {
    fn cli_overrides(&self) -> CliOverrides {
        CliOverrides {
            cache_mb: self.cache_mb,
            tile_cache_mb: self.tile_cache_mb,
            zarr_cache_mb: self.zarr_cache_mb,
            pmtiles_cache_mb: self.pmtiles_cache_mb,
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

async fn bind_listener(addr: SocketAddr) -> std::io::Result<(TcpListener, SocketAddr)> {
    let listener = TcpListener::bind(addr).await?;
    let bound = listener.local_addr()?;
    Ok((listener, bound))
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
    for (var, val, source) in cfg
        .effective_entries_with_sources()
        .into_iter()
        .chain(cfg.compression_entries_with_sources())
    {
        let _ = writeln!(out, "{var}={val} ({source})");
    }
    for (var, val, source) in library_entries {
        let _ = writeln!(out, "{var}={val} ({source})");
    }
    let mut stderr_warnings: Vec<String> =
        warnings.iter().map(|w| format!("warning: {w}")).collect();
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

const BLOCKING_SHUTDOWN_GRACE: Duration = Duration::from_secs(5);

fn shutdown_runtime(rt: tokio::runtime::Runtime) {
    // Blocking work already in progress cannot be aborted by Tokio.
    rt.shutdown_timeout(BLOCKING_SHUTDOWN_GRACE);
}

async fn force_exit_on_second_signal(mut next_signal: impl AsyncFnMut(), exit: impl FnOnce(i32)) {
    next_signal().await;
    next_signal().await;
    exit(130);
}

fn install_force_exit() {
    // The server runtime stops driving signals while shutdown_timeout waits
    // for blocking work. Keep a separate signal driver alive until exit.
    let signals = tokio::runtime::Builder::new_current_thread()
        .enable_io()
        .build()
        .expect("failed to build signal runtime");
    #[cfg(unix)]
    let next_signal = {
        use tokio::signal::unix::{SignalKind, signal};
        let _guard = signals.enter();
        let (Ok(mut interrupt), Ok(mut terminate)) = (
            signal(SignalKind::interrupt()),
            signal(SignalKind::terminate()),
        ) else {
            tracing::warn!("could not install second-signal handler");
            return;
        };
        async move || {
            tokio::select! {
                Some(()) = interrupt.recv() => {},
                Some(()) = terminate.recv() => {},
            }
        }
    };
    #[cfg(not(unix))]
    let next_signal = async || {
        if tokio::signal::ctrl_c().await.is_err() {
            std::future::pending::<()>().await;
        }
    };
    std::thread::spawn(move || {
        signals.block_on(force_exit_on_second_signal(next_signal, |code| {
            std::process::exit(code)
        }));
    });
}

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
    shutdown_runtime(rt);
}

async fn async_main() {
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let mut args = Args::parse();
    if let Some(Commands::Bake(bake)) = args.command.take() {
        return run_bake(bake).await;
    }
    let overrides = args.cli_overrides();
    let effective = |cfg: &Config| {
        cfg.try_with_cli_overrides(&overrides)
            .unwrap_or_else(|reason| {
                eprintln!("Invalid --public-url: {reason}");
                std::process::exit(2);
            })
    };
    if args.print_config {
        let (env_cfg, warnings) = Config::from_env();
        let effective_cfg = effective(&env_cfg);
        let mut extra_entries = cogzilla_server::config::library_entries_with_sources();
        extra_entries.extend(cogzilla_server::http_server::ServerLimits::entries_with_sources());
        let (stdout, stderr_warnings) =
            format_print_config(&effective_cfg, &warnings, &extra_entries);
        print!("{stdout}");
        for w in &stderr_warnings {
            eprintln!("{w}");
        }
        return;
    }
    let effective_cfg = effective(Config::global());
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
                tracing::info!(
                    scene = name,
                    assets = cogs.len(),
                    "registered multi-COG scene"
                );
            }
            Err(e) => {
                eprintln!("Failed to open scene '{name}': {e}");
                std::process::exit(1);
            }
        }
    }

    let (listener, bound) = bind_listener(args.bind).await.unwrap_or_else(|e| {
        eprintln!("Failed to bind {}: {e}", args.bind);
        std::process::exit(1);
    });
    let open_url = format_open_url(bound);
    tracing::info!(
        bind = %bound,
        url = %open_url,
        cache_mb = effective_cfg.cache_mb,
        "cogzilla-server listening"
    );
    if !effective_cfg.disable_html_ui {
        eprintln!("\n  Open {open_url} for a map with live demos.\n");
    }
    install_force_exit();
    if let Err(e) = serve_listener(engine, listener).await {
        eprintln!("server error: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
#[tokio::test]
async fn startup_uses_bound_port_and_rejects_an_occupied_address() {
    let (listener, addr) = bind_listener("127.0.0.1:0".parse().unwrap())
        .await
        .unwrap();
    assert_ne!(addr.port(), 0);
    assert_eq!(listener.local_addr().unwrap(), addr);
    assert_eq!(format_open_url(addr), format!("http://{addr}/"));
    assert!(bind_listener(addr).await.is_err());
}

#[test]
fn print_config_includes_compression_limits_and_warnings() {
    let (cfg, warnings) = Config::from_lookup(&|var| match var {
        "COGZILLA_MAX_COMPRESS_BYTES" => Some("12345".into()),
        "COGZILLA_MAX_BULK_COMPRESS" => Some("0".into()),
        _ => None,
    });
    let (out, errors) = format_print_config(&cfg, &warnings, &[]);
    assert!(out.contains("COGZILLA_MAX_COMPRESS_BYTES=12345 (env)"));
    assert!(out.contains("COGZILLA_MAX_BULK_COMPRESS=2 (default)"));
    assert!(
        errors
            .iter()
            .any(|w| w.contains("COGZILLA_MAX_BULK_COMPRESS"))
    );
}

#[cfg(test)]
#[path = "main/tests.rs"]
mod tests;
