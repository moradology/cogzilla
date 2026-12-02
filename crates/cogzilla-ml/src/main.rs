#![forbid(unsafe_code)]
//! `cogzilla-ml` standalone GeoAI CLI entrypoint.

use std::io::BufWriter;
use std::path::PathBuf;

use clap::{Parser, Subcommand, ValueEnum};
use cogzilla_tiler::CogStore;
use cogzilla_ml::MlError;
use cogzilla_ml::chip::{ChipConfig, ChipFormat, run_chip_with_store, run_pipe_with_store};
use cogzilla_ml::inspect::{InspectOptions, format_inspect_human, inspect_uri_with_store};
use cogzilla_ml::manifest::load_manifest;
use cogzilla_ml::recipe::{DatasetRecipe, LabelSpec, ModalityKind, ModalitySpec, load_recipe};
use cogzilla_ml::sample::{SampleConfig, sample_patches_with_store};
use cogzilla_ml::stats::{StatsConfig, run_stats_with_store};
use cogzilla_ml::stitch::{
    BlendMode, StitchConfig, StitchOutputFormat, load_stitch_patches, stitch_patches,
};

#[derive(Debug, Parser)]
#[command(
    name = "cogzilla-ml",
    version,
    about = "Standalone pure-Rust GeoAI CLI for cloud-native satellite ML pipelines"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Inspect remote or local COG, Zarr, STAC Item, or STAC-GeoParquet datasets
    Inspect {
        /// Dataset URI (local path, s3://, gs://, az://, https://)
        uri: String,
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
        /// Optional Zarr variable name
        #[arg(long)]
        variable: Option<String>,
        /// Optional Zarr group path
        #[arg(long)]
        group: Option<String>,
    },
    /// Generate a Morton-ordered GeoBox patch manifest (GeoParquet v1.1 or JSONL)
    Sample {
        /// STAC-GeoParquet catalog URI or direct COG URI
        #[arg(long)]
        catalog: String,
        /// Optional AOI vector file (GeoParquet, FlatGeobuf, GeoJSON)
        #[arg(long)]
        aoi: Option<String>,
        /// Optional WGS84 bbox: minx,miny,maxx,maxy
        #[arg(long)]
        bbox: Option<String>,
        /// Optional CQL2 filter expression
        #[arg(long)]
        filter: Option<String>,
        /// Patch width/height in pixels
        #[arg(long, default_value_t = 256)]
        patch_size: u32,
        /// Target pixel resolution in CRS units (meters for UTM)
        #[arg(long, default_value_t = 10.0)]
        resolution: f64,
        /// Stride in pixels between adjacent patches (defaults to --patch-size)
        #[arg(long)]
        stride: Option<u32>,
        /// Target CRS ("auto-utm" or "EPSG:XXXX")
        #[arg(long, default_value = "auto-utm")]
        crs: String,
        /// Optional vector labels URI for positive-fraction filtering
        #[arg(long)]
        labels: Option<String>,
        /// Minimum positive label fraction in [0.0, 1.0]
        #[arg(long)]
        min_positive_fraction: Option<f64>,
        /// Optional cap on emitted patches
        #[arg(long)]
        max_patches: Option<usize>,
        /// Deterministic SplitMix64 PRNG seed
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Output manifest path (.parquet or .jsonl)
        #[arg(long)]
        out: PathBuf,
    },
    /// Extract aligned multi-modal ML chips to WebDataset .tar, SafeTensors, or GeoTIFF
    Chip {
        /// Patch manifest (.parquet or .jsonl)
        #[arg(long)]
        manifest: PathBuf,
        /// Declarative multi-modal recipe (.toml or .json)
        #[arg(long)]
        recipe: Option<PathBuf>,
        /// Single-modality input URI (shortcut when not using --recipe)
        #[arg(long)]
        input: Option<String>,
        /// Optional vector labels URI (shortcut when not using --recipe)
        #[arg(long)]
        labels: Option<String>,
        /// Output directory
        #[arg(long)]
        out: PathBuf,
        /// Output format: tar, safetensors, tif
        #[arg(long, value_enum, default_value_t = CliChipFormat::Tar)]
        format: CliChipFormat,
        /// Patches per WebDataset tar shard
        #[arg(long, default_value_t = 256)]
        shard_size: usize,
        /// Minimum valid pixel fraction [0.0, 1.0]
        #[arg(long, default_value_t = 0.0)]
        min_valid: f64,
        /// Deterministic PRNG seed
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Shuffle patch order deterministically before chipping
        #[arg(long)]
        shuffle: bool,
        /// DDP shard slice: RANK/WORLD_SIZE (e.g. 0/4)
        #[arg(long)]
        shard: Option<String>,
        /// Skip already-completed shards/patches atomically
        #[arg(long)]
        resume: bool,
        /// Continue chipping remaining patches if a patch fails, reporting failures at the end
        #[arg(long)]
        continue_on_error: bool,
        /// Concurrent patch evaluations
        #[arg(long, default_value_t = 16)]
        concurrency: usize,
    },
    /// Stream zero-disk WebDataset .tar chips straight to stdout
    Pipe {
        /// Patch manifest (.parquet or .jsonl)
        #[arg(long)]
        manifest: PathBuf,
        /// Declarative multi-modal recipe (.toml or .json)
        #[arg(long)]
        recipe: Option<PathBuf>,
        /// Single-modality input URI (shortcut when not using --recipe)
        #[arg(long)]
        input: Option<String>,
        /// Optional vector labels URI
        #[arg(long)]
        labels: Option<String>,
        /// Minimum valid pixel fraction [0.0, 1.0]
        #[arg(long, default_value_t = 0.0)]
        min_valid: f64,
        /// Deterministic PRNG seed
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Shuffle patch order deterministically
        #[arg(long)]
        shuffle: bool,
        /// DDP shard slice: RANK/WORLD_SIZE (e.g. 0/4)
        #[arg(long)]
        shard: Option<String>,
        /// Concurrent async fetches
        #[arg(long, default_value_t = 64)]
        concurrency: usize,
        /// Bounded lookahead prefetch queue depth
        #[arg(long, default_value_t = 32)]
        prefetch: usize,
    },
    /// Compute streaming Welford per-channel normalization stats and label class weights
    Stats {
        /// Patch manifest (.parquet or .jsonl)
        #[arg(long)]
        manifest: PathBuf,
        /// Declarative multi-modal recipe (.toml or .json)
        #[arg(long)]
        recipe: Option<PathBuf>,
        /// Single-modality input URI
        #[arg(long)]
        input: Option<String>,
        /// Optional vector labels URI
        #[arg(long)]
        labels: Option<String>,
        /// Optional maximum number of patches to sample
        #[arg(long)]
        max_patches: Option<usize>,
        /// Deterministic PRNG seed
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Concurrent patch evaluations
        #[arg(long, default_value_t = 16)]
        concurrency: usize,
        /// Output stats.json path (prints to stdout if omitted)
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Stitch overlapping prediction patches into a COG or vectorized GeoParquet/GeoJSON
    Stitch {
        /// Input directory of .safetensors/.tar shards or single .tar file
        #[arg(long)]
        input: PathBuf,
        /// Output file (.tif, .parquet, .geojsonl, .geojson)
        #[arg(long)]
        out: PathBuf,
        /// Blending mode: hann or center-crop
        #[arg(long, value_enum, default_value_t = CliBlendMode::Hann)]
        blend: CliBlendMode,
        /// Optional tensor key inside SafeTensors (defaults to data/pred/label)
        #[arg(long)]
        tensor: Option<String>,
        /// Optional modality suffix filter for multi-modal WebDataset tar inputs (e.g. "image")
        #[arg(long)]
        modality: Option<String>,
        /// Output COG tile size
        #[arg(long, default_value_t = 256)]
        tile_size: u32,
        /// Optional explicit nodata fill value
        #[arg(long)]
        nodata: Option<f32>,
        /// Optional isoband increment (uses march_isobands for vector output)
        #[arg(long)]
        isobands: Option<f32>,
        /// Optional discrete class ID to omit when polygonizing (e.g. 0)
        #[arg(long)]
        ignore_class: Option<i64>,
    },
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliChipFormat {
    Tar,
    Safetensors,
    Tif,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliBlendMode {
    Hann,
    CenterCrop,
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .init();

    let cli = Cli::parse();
    if let Err(e) = run(cli).await {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

async fn run(cli: Cli) -> Result<(), MlError> {
    let store = CogStore::new(128 * 1024 * 1024);
    match cli.command {
        Commands::Inspect {
            uri,
            json,
            variable,
            group,
        } => {
            let val = inspect_uri_with_store(
                store,
                &uri,
                &InspectOptions { variable, group },
            )
            .await?;
            if json {
                println!("{}", serde_json::to_string_pretty(&val)?);
            } else {
                print!("{}", format_inspect_human(&val));
            }
        }
        Commands::Sample {
            catalog,
            aoi,
            bbox,
            filter,
            patch_size,
            resolution,
            stride,
            crs,
            labels,
            min_positive_fraction,
            max_patches,
            seed,
            out,
        } => {
            let parsed_bbox = bbox.as_deref().map(parse_bbox_arg).transpose()?;
            let cfg = SampleConfig {
                catalog,
                aoi,
                bbox: parsed_bbox,
                filter,
                patch_size,
                resolution,
                stride: stride.unwrap_or(patch_size),
                crs,
                labels,
                min_positive_fraction,
                max_patches,
                seed,
                out: Some(out.clone()),
            };
            let patches = sample_patches_with_store(store, &cfg).await?;
            eprintln!("sampled {} patches -> {}", patches.len(), out.display());
        }
        Commands::Chip {
            manifest,
            recipe,
            input,
            labels,
            out,
            format,
            shard_size,
            min_valid,
            seed,
            shuffle,
            shard,
            resume,
            continue_on_error,
            concurrency,
        } => {
            let patches = load_manifest(&manifest)?;
            let rec = resolve_recipe(recipe.as_deref(), input.as_deref(), labels.as_deref())?;
            let cfg = ChipConfig {
                recipe: rec,
                format: match format {
                    CliChipFormat::Tar => ChipFormat::WebDatasetTar,
                    CliChipFormat::Safetensors => ChipFormat::SafeTensorsDir,
                    CliChipFormat::Tif => ChipFormat::GeoTiffDir,
                },
                out_dir: out,
                shard_size,
                min_valid,
                seed,
                shuffle,
                shard,
                resume,
                continue_on_error,
                concurrency,
                prefetch: concurrency.saturating_mul(2),
            };
            let summary = run_chip_with_store(store, &patches, &cfg).await?;
            if summary.patches_failed > 0 {
                eprintln!(
                    "chipped {} emitted ({} skipped valid, {} skipped resume, {} failed, {} shards)",
                    summary.patches_emitted,
                    summary.patches_skipped_valid,
                    summary.patches_skipped_resume,
                    summary.patches_failed,
                    summary.shards_written
                );
                for fp in &summary.failed_patches {
                    eprintln!("  failed patch {}: {}", fp.patch_id, fp.error);
                }
            } else {
                eprintln!(
                    "chipped {} emitted ({} skipped valid, {} skipped resume, {} shards)",
                    summary.patches_emitted,
                    summary.patches_skipped_valid,
                    summary.patches_skipped_resume,
                    summary.shards_written
                );
            }
        }
        Commands::Pipe {
            manifest,
            recipe,
            input,
            labels,
            min_valid,
            seed,
            shuffle,
            shard,
            concurrency,
            prefetch,
        } => {
            let patches = load_manifest(&manifest)?;
            let rec = resolve_recipe(recipe.as_deref(), input.as_deref(), labels.as_deref())?;
            let cfg = ChipConfig {
                recipe: rec,
                min_valid,
                seed,
                shuffle,
                shard,
                concurrency,
                prefetch,
                ..Default::default()
            };
            let writer = BufWriter::new(std::io::stdout());
            let summary = run_pipe_with_store(store, &patches, &cfg, writer).await?;
            eprintln!(
                "piped {} patches ({} skipped valid)",
                summary.patches_emitted, summary.patches_skipped_valid
            );
        }
        Commands::Stats {
            manifest,
            recipe,
            input,
            labels,
            max_patches,
            seed,
            concurrency,
            out,
        } => {
            let patches = load_manifest(&manifest)?;
            let rec = resolve_recipe(recipe.as_deref(), input.as_deref(), labels.as_deref())?;
            let cfg = StatsConfig {
                recipe: rec,
                max_patches,
                seed,
                concurrency,
                out: out.clone(),
            };
            let report = run_stats_with_store(store, &patches, &cfg).await?;
            if out.is_none() {
                println!("{}", serde_json::to_string_pretty(&report)?);
            }
        }
        Commands::Stitch {
            input,
            out,
            blend,
            tensor,
            modality,
            tile_size,
            nodata,
            isobands,
            ignore_class,
        } => {
            let patches = load_stitch_patches(&input, tensor.as_deref(), modality.as_deref())?;
            let format = infer_stitch_format(&out);
            let cfg = StitchConfig {
                blend: match blend {
                    CliBlendMode::Hann => BlendMode::Hann,
                    CliBlendMode::CenterCrop => BlendMode::CenterCrop,
                },
                format,
                tile_size,
                nodata,
                isoband_increment: isobands,
                ignore_class,
                out: out.clone(),
            };
            let summary = stitch_patches(&patches, &cfg)?;
            eprintln!(
                "stitched {} patches -> {} ({}x{}x{}, EPSG:{})",
                summary.patches_stitched,
                out.display(),
                summary.channels,
                summary.height,
                summary.width,
                summary.epsg
            );
        }
    }
    Ok(())
}

fn resolve_recipe(
    recipe_path: Option<&std::path::Path>,
    input_uri: Option<&str>,
    labels_uri: Option<&str>,
) -> Result<DatasetRecipe, MlError> {
    if let Some(p) = recipe_path {
        return load_recipe(p);
    }
    let Some(uri) = input_uri else {
        return Err(MlError::InvalidArgument(
            "must provide either --recipe <file> or --input <uri>".into(),
        ));
    };
    Ok(DatasetRecipe {
        version: Some(1),
        modalities: vec![ModalitySpec {
            name: "image".into(),
            kind: ModalityKind::Cog,
            uri: uri.to_string(),
            bands: Vec::new(),
            assets: Vec::new(),
            variable: None,
            expression: None,
            sar_filter: None,
            resample: "bilinear".into(),
            nodata: None,
            unscale: false,
        }],
        labels: labels_uri.map(|u| LabelSpec {
            uri: u.to_string(),
            mode: "constant".into(),
            attribute: None,
            class_map: None,
            num_classes: 1,
            background: 0,
            fill_value: 1,
            all_touched: false,
        }),
    })
}

fn parse_bbox_arg(s: &str) -> Result<[f64; 4], MlError> {
    let parts: Vec<f64> = s
        .split(',')
        .map(|p| {
            p.trim()
                .parse::<f64>()
                .map_err(|_| MlError::InvalidArgument(format!("invalid bbox coordinate {p:?}")))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if parts.len() != 4 {
        return Err(MlError::InvalidArgument(
            "bbox must have 4 comma-separated floats: minx,miny,maxx,maxy".into(),
        ));
    }
    Ok([parts[0], parts[1], parts[2], parts[3]])
}

fn infer_stitch_format(path: &std::path::Path) -> StitchOutputFormat {
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("parquet" | "geoparquet" | "parq") => StitchOutputFormat::GeoParquet,
        Some("geojsonl" | "ndjson") => StitchOutputFormat::GeoJsonSeq,
        Some("geojson" | "json") => StitchOutputFormat::GeoJson,
        _ => StitchOutputFormat::Cog,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::error::ErrorKind;

    #[test]
    fn version_flag_reports_package_version() {
        let err = Cli::try_parse_from(["cogzilla-ml", "--version"]).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::DisplayVersion);
        let msg = err.to_string();
        assert!(
            msg.contains(env!("CARGO_PKG_VERSION")),
            "expected version {} in '{msg}'",
            env!("CARGO_PKG_VERSION")
        );
    }

    #[test]
    fn help_lists_all_advertised_subcommands() {
        let err = Cli::try_parse_from(["cogzilla-ml", "--help"]).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::DisplayHelp);
        let help = err.to_string();
        for sub in ["inspect", "sample", "chip", "pipe", "stats", "stitch"] {
            assert!(help.contains(sub), "expected subcommand '{sub}' in:\n{help}");
        }
    }

    #[test]
    fn inspect_subcommand_parses_json_flag() {
        let cli = Cli::try_parse_from(["cogzilla-ml", "inspect", "scene.tif", "--json"]).unwrap();
        match cli.command {
            Commands::Inspect { uri, json, .. } => {
                assert_eq!(uri, "scene.tif");
                assert!(json);
            }
            other => panic!("expected Inspect command, got {other:?}"),
        }
    }

    #[test]
    fn parse_bbox_arg_valid_and_invalid() {
        assert_eq!(
            parse_bbox_arg("-122.5, 37.7, -122.4, 37.8").unwrap(),
            [-122.5, 37.7, -122.4, 37.8]
        );
        for bad in ["", "1,2,3", "1,2,3,4,5", "a,2,3,4"] {
            assert!(parse_bbox_arg(bad).is_err(), "expected error for {bad:?}");
        }
    }

    #[test]
    fn infer_stitch_format_maps_all_extensions() {
        assert_eq!(infer_stitch_format(std::path::Path::new("a.parquet")), StitchOutputFormat::GeoParquet);
        assert_eq!(infer_stitch_format(std::path::Path::new("a.GEOPARQUET")), StitchOutputFormat::GeoParquet);
        assert_eq!(infer_stitch_format(std::path::Path::new("a.parq")), StitchOutputFormat::GeoParquet);
        assert_eq!(infer_stitch_format(std::path::Path::new("a.geojsonl")), StitchOutputFormat::GeoJsonSeq);
        assert_eq!(infer_stitch_format(std::path::Path::new("a.ndjson")), StitchOutputFormat::GeoJsonSeq);
        assert_eq!(infer_stitch_format(std::path::Path::new("a.geojson")), StitchOutputFormat::GeoJson);
        assert_eq!(infer_stitch_format(std::path::Path::new("a.json")), StitchOutputFormat::GeoJson);
        assert_eq!(infer_stitch_format(std::path::Path::new("a.tif")), StitchOutputFormat::Cog);
        assert_eq!(infer_stitch_format(std::path::Path::new("no_ext")), StitchOutputFormat::Cog);
    }

    #[test]
    fn resolve_recipe_handles_input_labels_and_missing_both() {
        let rec = resolve_recipe(None, Some("s3://b/a.tif"), Some("s3://b/l.parquet")).unwrap();
        assert_eq!(rec.version, Some(1));
        assert_eq!(rec.modalities.len(), 1);
        assert_eq!(rec.modalities[0].name, "image");
        assert_eq!(rec.modalities[0].uri, "s3://b/a.tif");
        assert_eq!(rec.labels.as_ref().unwrap().uri, "s3://b/l.parquet");

        let rec_no_lbl = resolve_recipe(None, Some("s3://b/a.tif"), None).unwrap();
        assert!(rec_no_lbl.labels.is_none());

        assert!(resolve_recipe(None, None, None).is_err());
    }

    #[test]
    fn cli_parses_sample_chip_pipe_stats_stitch_subcommands() {
        let s = Cli::try_parse_from([
            "cogzilla-ml",
            "sample",
            "--catalog",
            "cat.parquet",
            "--patch-size",
            "128",
            "--stride",
            "64",
            "--out",
            "m.parquet",
        ])
        .unwrap();
        assert!(matches!(
            s.command,
            Commands::Sample {
                patch_size: 128,
                stride: Some(64),
                ..
            }
        ));

        let c = Cli::try_parse_from([
            "cogzilla-ml",
            "chip",
            "--manifest",
            "m.parquet",
            "--input",
            "s.tif",
            "--out",
            "out_dir",
            "--format",
            "safetensors",
            "--resume",
            "--continue-on-error",
        ])
        .unwrap();
        assert!(matches!(
            c.command,
            Commands::Chip {
                format: CliChipFormat::Safetensors,
                resume: true,
                continue_on_error: true,
                ..
            }
        ));

        let st = Cli::try_parse_from([
            "cogzilla-ml",
            "stitch",
            "--input",
            "preds",
            "--out",
            "mosaic.tif",
            "--blend",
            "center-crop",
            "--ignore-class",
            "0",
        ])
        .unwrap();
        assert!(matches!(
            st.command,
            Commands::Stitch {
                blend: CliBlendMode::CenterCrop,
                ignore_class: Some(0),
                ..
            }
        ));
    }
}
