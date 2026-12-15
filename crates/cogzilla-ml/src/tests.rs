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
        assert!(
            help.contains(sub),
            "expected subcommand '{sub}' in:\n{help}"
        );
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
    assert_eq!(
        infer_stitch_format(std::path::Path::new("a.parquet")).unwrap(),
        StitchOutputFormat::GeoParquet
    );
    assert_eq!(
        infer_stitch_format(std::path::Path::new("a.GEOPARQUET")).unwrap(),
        StitchOutputFormat::GeoParquet
    );
    assert_eq!(
        infer_stitch_format(std::path::Path::new("a.parq")).unwrap(),
        StitchOutputFormat::GeoParquet
    );
    assert_eq!(
        infer_stitch_format(std::path::Path::new("a.geojsonl")).unwrap(),
        StitchOutputFormat::GeoJsonSeq
    );
    assert_eq!(
        infer_stitch_format(std::path::Path::new("a.ndjson")).unwrap(),
        StitchOutputFormat::GeoJsonSeq
    );
    assert_eq!(
        infer_stitch_format(std::path::Path::new("a.geojson")).unwrap(),
        StitchOutputFormat::GeoJson
    );
    assert_eq!(
        infer_stitch_format(std::path::Path::new("a.json")).unwrap(),
        StitchOutputFormat::GeoJson
    );
    assert_eq!(
        infer_stitch_format(std::path::Path::new("a.tif")).unwrap(),
        StitchOutputFormat::Cog
    );
    assert_eq!(
        infer_stitch_format(std::path::Path::new("a.cog")).unwrap(),
        StitchOutputFormat::Cog
    );
    assert_eq!(
        infer_stitch_format(std::path::Path::new("a.TIFF")).unwrap(),
        StitchOutputFormat::Cog
    );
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

#[test]
fn ml_cli_canonical_option_names_table_parity_973() {
    use cogzilla_tiler::CANONICAL_OPTION_NAMES;

    for spec in CANONICAL_OPTION_NAMES {
        match spec.concept {
            "scan_limit" => {
                let canonical_flag = format!("--{}", spec.canonical.replace('_', "-"));
                for flag in [canonical_flag.as_str(), "--max-patches"] {
                    let s = Cli::try_parse_from([
                        "cogzilla-ml",
                        "sample",
                        "--catalog",
                        "cat.parquet",
                        flag,
                        "25",
                        "--out",
                        "m.parquet",
                    ])
                    .unwrap_or_else(|e| panic!("sample {flag} failed: {e}"));
                    assert!(matches!(
                        s.command,
                        Commands::Sample {
                            max_patches: Some(25),
                            ..
                        }
                    ));

                    let st = Cli::try_parse_from([
                        "cogzilla-ml",
                        "stats",
                        "--manifest",
                        "m.parquet",
                        "--input",
                        "s.tif",
                        flag,
                        "12",
                    ])
                    .unwrap_or_else(|e| panic!("stats {flag} failed: {e}"));
                    assert!(matches!(
                        st.command,
                        Commands::Stats {
                            max_patches: Some(12),
                            ..
                        }
                    ));
                }
            }
            "nodata" => {
                let flag = format!("--{}", spec.canonical);
                let st = Cli::try_parse_from([
                    "cogzilla-ml",
                    "stitch",
                    "--input",
                    "preds",
                    "--out",
                    "mosaic.tif",
                    &flag,
                    "-9999",
                ])
                .unwrap();
                assert!(matches!(
                    st.command,
                    Commands::Stitch {
                        nodata: Some(v),
                        ..
                    } if v == "-9999"
                ));
            }
            "bands" | "resampling" | "colormap" | "rescale" | "return_mask" => {
                // Not top-level CLI flags (`bands` and `resampling` live in ML recipes).
            }
            other => panic!("unhandled concept '{other}' in ML CLI parity test"),
        }
    }

    // Also verify legacy vs canonical CLI aliases called out in #973 (`--tile-size`/`--patch-size`,
    // `--increment`/`--interval`/`--isobands`).
    for flag in ["--tile-size", "--patch-size"] {
        let s = Cli::try_parse_from([
            "cogzilla-ml",
            "sample",
            "--catalog",
            "cat.parquet",
            flag,
            "128",
            "--out",
            "m.parquet",
        ])
        .unwrap();
        assert!(matches!(
            s.command,
            Commands::Sample {
                patch_size: 128,
                ..
            }
        ));
    }
    for flag in ["--increment", "--interval", "--isobands"] {
        let st = Cli::try_parse_from([
            "cogzilla-ml",
            "stitch",
            "--input",
            "preds",
            "--out",
            "contours.geojson",
            flag,
            "10.5",
        ])
        .unwrap();
        assert!(matches!(
            st.command,
            Commands::Stitch {
                isobands: Some(v),
                ..
            } if (v - 10.5).abs() < 1e-4
        ));
    }
}

#[test]
fn explicit_nodata_cli_preserves_tokens() {
    for token in [
        "16777217",
        "2147483647",
        "-2147483648",
        "4294967295",
        "NaN",
        "-9999.5",
    ] {
        let args = Cli::try_parse_from([
            "cogzilla-ml",
            "stitch",
            "--input",
            "preds",
            "--out",
            "out.tif",
            "--nodata",
            token,
        ])
        .unwrap();
        let Commands::Stitch {
            nodata: Some(value),
            ..
        } = args.command
        else {
            panic!("missing nodata")
        };
        assert_eq!(value, token);
    }
}

#[test]
fn stitch_rejects_unknown_and_missing_extensions() {
    for bad in ["no_ext", "a.png", "a.gpkg", "a.shp"] {
        let err = infer_stitch_format(std::path::Path::new(bad))
            .unwrap_err()
            .to_string();
        assert!(err.contains(bad) && err.contains(".tif") && err.contains(".geojson"));
    }
}

#[test]
fn recipe_conflicts_with_each_shortcut() {
    for command in ["chip", "pipe", "stats"] {
        for flag in ["--input", "--labels"] {
            let mut args = vec![
                "cogzilla-ml",
                command,
                "--manifest",
                "patches.jsonl",
                "--recipe",
                "recipe.toml",
                flag,
                "shortcut",
            ];
            if command == "chip" {
                args.extend(["--out", "chips"]);
            }
            let err = Cli::try_parse_from(args).unwrap_err();
            assert_eq!(err.kind(), ErrorKind::ArgumentConflict);
            let message = err.to_string();
            assert!(
                message.contains("--recipe") && message.contains(flag),
                "{message}"
            );
        }
    }
}

#[test]
fn aliases_appear_in_help() {
    for (cmd, alias) in [
        ("sample", "tile-size"),
        ("sample", "scan-limit"),
        ("stats", "scan-limit"),
        ("stitch", "increment"),
        ("stitch", "interval"),
    ] {
        let help = Cli::try_parse_from(["cogzilla-ml", cmd, "--help"]).unwrap_err();
        assert_eq!(help.kind(), ErrorKind::DisplayHelp);
        assert!(help.to_string().contains(alias), "{help}");
    }
}

#[test]
fn log_filter_defaults_to_warn_but_respects_directives() {
    assert_eq!(log_filter().parse_lossy("").to_string(), "warn");
    assert_eq!(log_filter().parse_lossy("error").to_string(), "error");
}
