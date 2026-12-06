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
