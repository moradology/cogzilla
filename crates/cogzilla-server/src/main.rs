#![forbid(unsafe_code)]

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use clap::Parser;
use cogzilla_server::geoparquet_catalog::{GeoparquetCatalog, GeoparquetOptions, is_geoparquet_path};
use cogzilla_server::{
    EngineBootConfig, SceneCatalog, TileEngine, load_catalog_json_file, serve, serve_peer_listener,
};

#[derive(Parser, Debug)]
#[command(name = "cogzilla-server", about = "Ultra-fast COG & STAC tile server")]
struct Args {
    /// Address to bind HTTP server
    #[arg(long, default_value = "127.0.0.1:8080")]
    bind: SocketAddr,

    /// Decoded block cache size in MiB (tier 1, RAM)
    #[arg(long, default_value_t = 512)]
    cache_mb: usize,

    /// Optional encoded-tile micro-cache size in MiB (0 = singleflight dedup only)
    #[arg(long, default_value_t = 0)]
    tile_cache_mb: usize,

    /// Optional directory for persistent compressed-block cache (tier 2, local disk/NVMe)
    #[arg(long)]
    disk_cache_dir: Option<PathBuf>,

    /// Maximum disk cache size in MiB (0 disables tier 2 even if --disk-cache-dir is set)
    #[arg(long, default_value_t = 0)]
    disk_cache_mb: u64,

    /// Pre-registered local COG datasets as `name=/path/to/file.tif` (repeatable)
    #[arg(long = "dataset")]
    datasets: Vec<String>,

    /// Pre-registered multi-COG scenes as `name=band1.tif,band2.tif[,band3.tif]` (Landsat RGB / SAR VV+VH)
    #[arg(long = "scene")]
    scenes: Vec<String>,

    /// Pre-registered spatial mosaic catalogs as `name=/path/to/catalog.json` (STAC FeatureCollection or JSON array)
    #[arg(long = "mosaic")]
    mosaics: Vec<String>,

    /// Print effective environment configuration (and any parse warnings) and exit
    #[arg(long)]
    print_config: bool,
}

fn main() {
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(cores)
        .max_blocking_threads(cores + 4)
        .thread_keep_alive(std::time::Duration::from_secs(60))
        .enable_all()
        .build()
        .expect("failed to build Tokio runtime");
    rt.block_on(async_main());
}

async fn async_main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let args = Args::parse();
    if args.print_config {
        let (cfg, warnings) = cogzilla_server::Config::from_env();
        for (var, val) in cfg.effective_entries() {
            println!("{var}={val}");
        }
        for w in &warnings {
            eprintln!("warning: {w}");
        }
        return;
    }
    // Parse and validate environment configuration once at startup so invalid values log early.
    let global_cfg = cogzilla_server::Config::global();
    let cluster_cfg = match global_cfg.build_cluster_config() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("Invalid cluster configuration: {e}");
            std::process::exit(1);
        }
    };
    let peer_bind_addr = global_cfg.cluster_bind;
    let has_cluster = cluster_cfg.is_some();
    let engine = TileEngine::boot(EngineBootConfig {
        cache_mb: args.cache_mb,
        tile_cache_mb: args.tile_cache_mb,
        disk_cache_mb: args.disk_cache_mb,
        disk_cache_dir: args.disk_cache_dir.clone(),
        cluster: cluster_cfg,
    });

    match engine.attach_pgstac_from_env() {
        Ok(true) => tracing::info!("pgSTAC database configured; serving /searches"),
        Ok(false) => {}
        Err(e) => {
            eprintln!("Invalid pgSTAC database settings: {e}");
            std::process::exit(1);
        }
    }

    for spec in &args.datasets {
        let Some((name, path)) = spec.split_once('=') else {
            eprintln!("Invalid --dataset '{spec}', expected name=/path/to/file.tif");
            std::process::exit(1);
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
        let Some((name, paths_str)) = spec.split_once('=') else {
            eprintln!("Invalid --scene '{spec}', expected name=b1.tif,b2.tif[,b3.tif]");
            std::process::exit(1);
        };
        let paths: Vec<&str> = paths_str.split(',').collect();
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

    for spec in &args.mosaics {
        let Some((name, path)) = spec.split_once('=') else {
            eprintln!("Invalid --mosaic '{spec}', expected name=/path/to/catalog.json");
            std::process::exit(1);
        };
        if is_geoparquet_path(path) {
            match GeoparquetCatalog::open(Arc::clone(&engine.store), path, GeoparquetOptions::default()).await {
                Ok(cat) => {
                    let count = cat.len();
                    engine.register_catalog(name, cat);
                    tracing::info!(mosaic = name, scenes = count, "registered STAC-GeoParquet mosaic catalog");
                }
                Err(e) => {
                    eprintln!("Failed to load GeoParquet mosaic catalog '{name}' ({path}): {e}");
                    std::process::exit(1);
                }
            }
        } else {
            match load_catalog_json_file(path) {
                Ok(cat) => {
                    let count = cat.len();
                    engine.register_catalog(name, cat);
                    tracing::info!(mosaic = name, scenes = count, "registered spatial mosaic catalog");
                }
                Err(e) => {
                    eprintln!("Failed to load mosaic catalog '{name}' ({path}): {e}");
                    std::process::exit(1);
                }
            }
        }
    }

    if has_cluster {
        if let Some(peer_addr) = peer_bind_addr {
            let peer_listener = match tokio::net::TcpListener::bind(peer_addr).await {
                Ok(l) => l,
                Err(e) => {
                    eprintln!("failed to bind internal cluster peer listener {peer_addr}: {e}");
                    std::process::exit(1);
                }
            };
            tracing::info!(peer_bind = %peer_addr, "internal cluster peer listener listening");
            let peer_engine = engine.clone();
            tokio::spawn(async move {
                if let Err(e) = serve_peer_listener(peer_engine, peer_listener).await {
                    tracing::error!(error = %e, "internal cluster peer listener exited");
                }
            });
        } else {
            tracing::warn!(
                "COGZILLA_CLUSTER_PEERS is set without COGZILLA_CLUSTER_BIND; inbound /_internal/cache listener is disabled"
            );
        }
    }
    tracing::info!(bind = %args.bind, cache_mb = args.cache_mb, "cogzilla-server listening");
    // A wildcard bind is not an address a browser can open; inside a container
    // the published port may also differ, but this is right for the default.
    let open_host = if args.bind.ip().is_unspecified() {
        "localhost".to_string()
    } else if args.bind.is_ipv6() {
        format!("[{}]", args.bind.ip())
    } else {
        args.bind.ip().to_string()
    };
    eprintln!("\n  Open http://{open_host}:{}/ for a map with live demos.\n", args.bind.port());
    if let Err(e) = serve(engine, args.bind).await {
        eprintln!("server error: {e}");
        std::process::exit(1);
    }
}
