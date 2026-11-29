#![forbid(unsafe_code)]

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use clap::{Parser, Subcommand};
use cogzilla_server::bake::{BakeArgs, run_bake};
use cogzilla_server::geoparquet_catalog::{GeoparquetCatalog, GeoparquetOptions, is_geoparquet_path};
use cogzilla_server::{EngineBootConfig, SceneCatalog, TileEngine, load_catalog_json_file, serve};

#[derive(Parser, Debug)]
#[command(
    name = "cogzilla-server",
    about = "Ultra-fast COG & STAC tile server",
    args_conflicts_with_subcommands = true
)]
struct Args {
    #[command(subcommand)]
    command: Option<Commands>,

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

#[derive(Subcommand, Debug)]
enum Commands {
    /// Bake a COG, STAC Item, Mosaic/STAC-GeoParquet catalog, or Zarr store into a static PMTiles v3 archive
    Bake(BakeArgs),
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
    if let Some(Commands::Bake(bake_args)) = args.command {
        match run_bake(bake_args).await {
            Ok(report) => {
                if !report.dry_run
                    && report.writer_stats.addressed_tiles_count > 0
                    && let Some(ref out) = report.output_path
                {
                    eprintln!(
                        "Baked {} tiles ({} unique payloads, {} skipped empty) -> {} in {:.2}s",
                        report.rendered_tiles,
                        report.writer_stats.tile_contents_count,
                        report.skipped_empty_tiles,
                        out.display(),
                        report.elapsed.as_secs_f64()
                    );
                }
                return;
            }
            Err(e) => {
                eprintln!("bake error: {e}");
                std::process::exit(1);
            }
        }
    }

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
    let _ = cogzilla_server::Config::global();
    let engine = TileEngine::boot(EngineBootConfig {
        cache_mb: args.cache_mb,
        tile_cache_mb: args.tile_cache_mb,
        disk_cache_mb: args.disk_cache_mb,
        disk_cache_dir: args.disk_cache_dir.clone(),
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

#[cfg(test)]
mod tests {
    use super::*;
    use clap::error::ErrorKind;

    #[test]
    fn cli_backward_compat_docker_bind_help_succeeds() {
        // Matches `.github/workflows/ci.yml`:
        // ENTRYPOINT ["cogzilla-server", "--bind", "0.0.0.0:8080"] + `--help`
        let err = Args::try_parse_from(["cogzilla-server", "--bind", "0.0.0.0:8080", "--help"])
            .unwrap_err();
        assert_eq!(err.kind(), ErrorKind::DisplayHelp);
    }

    #[test]
    fn cli_backward_compat_legacy_serve_flags_succeed() {
        let args = Args::try_parse_from([
            "cogzilla-server",
            "--bind",
            "0.0.0.0:8080",
            "--cache-mb",
            "256",
            "--mosaic",
            "landsat=/data/landsat.parquet",
            "--dataset",
            "dem=/data/dem.tif",
        ])
        .unwrap();
        assert!(args.command.is_none());
        assert_eq!(args.bind, "0.0.0.0:8080".parse::<SocketAddr>().unwrap());
        assert_eq!(args.cache_mb, 256);
        assert_eq!(args.mosaics, vec!["landsat=/data/landsat.parquet"]);
        assert_eq!(args.datasets, vec!["dem=/data/dem.tif"]);
    }

    #[test]
    fn cli_bake_subcommand_parses_all_options() {
        let args = Args::try_parse_from([
            "cogzilla-server",
            "bake",
            "--url",
            "/tmp/dem.tif",
            "--output",
            "/tmp/out.pmtiles",
            "--zooms",
            "0..12",
            "--bbox",
            "-122.5,37.5,-122.0,38.0",
            "--tile-size",
            "512",
            "--format",
            "webp",
            "--quality",
            "85",
            "--algorithm",
            "shaded_relief",
            "--colormap-name",
            "terrain",
            "--rescale",
            "auto",
            "--tile-compression",
            "none",
            "--concurrency",
            "48",
            "--dry-run",
        ])
        .unwrap();
        let Some(Commands::Bake(bake)) = args.command else {
            panic!("expected Commands::Bake");
        };
        assert_eq!(bake.urls, vec!["/tmp/dem.tif"]);
        assert_eq!(bake.output.as_deref(), Some(std::path::Path::new("/tmp/out.pmtiles")));
        assert_eq!(bake.zooms.as_deref(), Some("0..12"));
        assert_eq!(bake.bbox.as_deref(), Some("-122.5,37.5,-122.0,38.0"));
        assert_eq!(bake.tile_size, 512);
        assert_eq!(bake.format, "webp");
        assert_eq!(bake.quality, Some(85));
        assert_eq!(bake.algorithm.as_deref(), Some("shaded_relief"));
        assert_eq!(bake.colormap.as_deref(), Some("terrain"));
        assert_eq!(bake.rescale, vec!["auto"]);
        assert_eq!(bake.concurrency, Some(48));
        assert!(bake.dry_run);
    }
}
