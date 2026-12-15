use super::*;

#[test]
fn accepts_valid_version_and_all_modality_kinds() {
    let toml = r#"
            version = 1

            [[modalities]]
            name = "rgb"
            kind = "cog"
            uri = "mem://rgb.tif"

            [[modalities]]
            name = "era5"
            kind = "zarr"
            uri = "mem://era5.zarr"
            variable = "t2m"

            [[modalities]]
            name = "s2"
            kind = "stac"
            uri = "mem://item.json"
            assets = ["B04", "B08"]

            [[modalities]]
            name = "composite"
            kind = "mosaic"
            uri = "mem://catalog.json"

            [[modalities]]
            name = "default_kind"
            uri = "mem://default.tif"
        "#;
    let rec = parse_simple_toml_recipe(toml).unwrap();
    assert_eq!(rec.version, Some(1));
    assert_eq!(rec.modalities.len(), 5);
    assert_eq!(rec.modalities[0].kind, ModalityKind::Cog);
    assert_eq!(rec.modalities[1].kind, ModalityKind::Zarr);
    assert_eq!(rec.modalities[2].kind, ModalityKind::Stac);
    assert_eq!(rec.modalities[3].kind, ModalityKind::Mosaic);
    assert_eq!(rec.modalities[4].kind, ModalityKind::Cog);
}

#[test]
fn rejects_unknown_root_key_with_line_number() {
    let toml = "version = 1\nunknown_root = \"oops\"\n\n[[modalities]]\nname = \"rgb\"\nuri = \"mem://rgb.tif\"\n";
    let err = parse_simple_toml_recipe(toml).unwrap_err().to_string();
    assert!(
        err.contains("unknown_root"),
        "error should mention key: {err}"
    );
    assert!(
        err.contains("line 2"),
        "error should mention line number: {err}"
    );
}

#[test]
fn rejects_unknown_section_with_line_number() {
    let toml = "[output]\nformat = \"tar\"\n";
    let err = parse_simple_toml_recipe(toml).unwrap_err().to_string();
    assert!(
        err.contains("[output]"),
        "error should mention section: {err}"
    );
    assert!(
        err.contains("line 1"),
        "error should mention line number: {err}"
    );
}

#[test]
fn rejects_unknown_modality_key_typo_with_line_number() {
    let toml = "[[modalities]]\nname = \"rgb\"\nuri = \"mem://rgb.tif\"\nband = [1]\n";
    let err = parse_simple_toml_recipe(toml).unwrap_err().to_string();
    assert!(err.contains("band"), "error should mention typo key: {err}");
    assert!(
        err.contains("line 4"),
        "error should mention line number: {err}"
    );
}

#[test]
fn rejects_unknown_label_key_with_line_number() {
    let toml = "[labels]\nuri = \"mem://l.parquet\"\nburn_mode = \"constant\"\n";
    let err = parse_simple_toml_recipe(toml).unwrap_err().to_string();
    assert!(err.contains("burn_mode"), "error should mention key: {err}");
    assert!(
        err.contains("line 3"),
        "error should mention line number: {err}"
    );
}

#[test]
fn rejects_unsupported_version() {
    let toml = "version = 99\n\n[[modalities]]\nname = \"rgb\"\nuri = \"mem://rgb.tif\"\n";
    let err = parse_simple_toml_recipe(toml).unwrap_err().to_string();
    assert!(
        err.contains("99"),
        "error should mention unsupported version: {err}"
    );
    assert!(
        err.contains("line 1"),
        "error should mention line number: {err}"
    );

    // Also rejected when loaded via JSON.
    let tmp = std::env::temp_dir().join(format!("cogzilla_ml_bad_ver_{}.json", std::process::id()));
    std::fs::write(&tmp, r#"{"version": 99, "modalities": []}"#).unwrap();
    let json_err = load_recipe(&tmp).unwrap_err().to_string();
    let _ = std::fs::remove_file(&tmp);
    assert!(
        json_err.contains("99"),
        "JSON error should mention version: {json_err}"
    );
}

#[test]
fn rejects_unknown_modality_kind() {
    let toml = "[[modalities]]\nname = \"rgb\"\nkind = \"coog\"\nuri = \"mem://rgb.tif\"\n";
    let err = parse_simple_toml_recipe(toml).unwrap_err().to_string();
    assert!(err.contains("coog"), "error should mention bad kind: {err}");
    assert!(
        err.contains("line 3"),
        "error should mention line number: {err}"
    );

    // Also rejected when loaded via JSON.
    let json = r#"{"modalities": [{"name": "rgb", "kind": "coog", "uri": "mem://rgb.tif"}]}"#;
    let json_err = serde_json::from_str::<DatasetRecipe>(json)
        .unwrap_err()
        .to_string();
    assert!(
        json_err.contains("coog"),
        "JSON error should mention bad kind: {json_err}"
    );
}

#[test]
fn rejects_unknown_keys_in_json_recipe() {
    let json = r#"{"modalities": [{"name": "rgb", "uri": "mem://rgb.tif", "band": [1]}]}"#;
    let err = serde_json::from_str::<DatasetRecipe>(json)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("band"),
        "JSON error should mention unknown key: {err}"
    );
}

#[test]
fn parse_resample_mode_covers_all_canonical_names() {
    let canonical = [
        ("nearest", ResampleMode::Nearest),
        ("bilinear", ResampleMode::Bilinear),
        ("cubic", ResampleMode::Cubic),
        ("cubic_spline", ResampleMode::CubicSpline),
        ("lanczos", ResampleMode::Lanczos),
        ("average", ResampleMode::Average),
        ("mode", ResampleMode::Mode),
        ("gauss", ResampleMode::Gauss),
        ("rms", ResampleMode::Rms),
        ("min", ResampleMode::Min),
        ("max", ResampleMode::Max),
        ("med", ResampleMode::Med),
        ("q1", ResampleMode::Q1),
        ("q3", ResampleMode::Q3),
        ("sum", ResampleMode::Sum),
    ];
    for (name, expected) in canonical {
        assert_eq!(expected.as_str(), name);
        assert_eq!(parse_resample_mode(name).unwrap(), expected, "name={name}");
    }
}

#[test]
fn parse_resample_mode_covers_backwards_compatible_aliases_and_case_insensitivity() {
    let cases = [
        ("near", ResampleMode::Nearest),
        ("NEAR", ResampleMode::Nearest),
        ("  Nearest  ", ResampleMode::Nearest),
        ("linear", ResampleMode::Bilinear),
        (" linear ", ResampleMode::Bilinear),
        ("BiLinear", ResampleMode::Bilinear),
        ("CUBIC", ResampleMode::Cubic),
        ("cubicspline", ResampleMode::CubicSpline),
        ("CubicSpline", ResampleMode::CubicSpline),
        ("  CUBIC_SPLINE ", ResampleMode::CubicSpline),
        ("LaNcZoS", ResampleMode::Lanczos),
        ("avg", ResampleMode::Average),
        (" AVG ", ResampleMode::Average),
        ("Average", ResampleMode::Average),
        ("MODE", ResampleMode::Mode),
        ("GAUSS", ResampleMode::Gauss),
        ("  RMS  ", ResampleMode::Rms),
        ("MIN", ResampleMode::Min),
        ("MAX", ResampleMode::Max),
        ("median", ResampleMode::Med),
        ("Median", ResampleMode::Med),
        ("Q1", ResampleMode::Q1),
        ("q3", ResampleMode::Q3),
        ("  SuM ", ResampleMode::Sum),
    ];
    for (input, expected) in cases {
        assert_eq!(
            parse_resample_mode(input).unwrap(),
            expected,
            "input={input}"
        );
    }
}

#[test]
fn parse_resample_mode_rejects_invalid_names_with_descriptive_error() {
    for invalid in ["bicubic_typo", "", "   ", "q2", "average2"] {
        let err = parse_resample_mode(invalid).unwrap_err();
        assert!(
            matches!(err, MlError::InvalidArgument(_)),
            "expected InvalidArgument for {invalid:?}, got {err:?}"
        );
        let msg = err.to_string();
        assert!(
            msg.contains(invalid),
            "error for {invalid:?} should echo input: {msg}"
        );
        assert!(
            msg.contains("nearest")
                && msg.contains("rms")
                && msg.contains("q1")
                && msg.contains("sum"),
            "error for {invalid:?} should list canonical modes: {msg}"
        );
    }
}

#[test]
fn recipe_validation_accepts_canonical_resample_and_rejects_unknown() {
    let toml_ok = r#"
            [[modalities]]
            name = "dem"
            uri = "mem://dem.tif"
            resample = "rms"

            [[modalities]]
            name = "precip"
            uri = "mem://precip.tif"
            resample = "sum"

            [[modalities]]
            name = "q1_band"
            uri = "mem://q1.tif"
            resample = "q1"
        "#;
    let rec = parse_simple_toml_recipe(toml_ok).unwrap();
    assert_eq!(rec.modalities[0].resample, "rms");
    assert_eq!(rec.modalities[1].resample, "sum");
    assert_eq!(rec.modalities[2].resample, "q1");

    let toml_bad =
        "[[modalities]]\nname = \"rgb\"\nuri = \"mem://rgb.tif\"\nresample = \"bicubic_typo\"\n";
    let err = parse_simple_toml_recipe(toml_bad).unwrap_err().to_string();
    assert!(
        err.contains("bicubic_typo"),
        "error should mention bad resample: {err}"
    );
    assert!(
        err.contains("line 4"),
        "error should mention line number: {err}"
    );

    let json_bad =
        r#"{"modalities": [{"name": "rgb", "uri": "mem://rgb.tif", "resample": "bicubic_typo"}]}"#;
    let rec_bad: DatasetRecipe = serde_json::from_str(json_bad).unwrap();
    let json_err = validate_recipe(&rec_bad).unwrap_err().to_string();
    assert!(
        json_err.contains("bicubic_typo"),
        "validate_recipe error should mention bad resample: {json_err}"
    );
}

#[test]
fn modality_kind_display_and_from_str_roundtrip() {
    for kind in [
        ModalityKind::Cog,
        ModalityKind::Zarr,
        ModalityKind::Stac,
        ModalityKind::Mosaic,
    ] {
        let s = kind.to_string();
        assert_eq!(s, kind.as_str());
        assert_eq!(
            ModalityKind::from_str(&s.to_ascii_uppercase()).unwrap(),
            kind
        );
        assert_eq!(ModalityKind::from_str(&format!("  {s}  ")).unwrap(), kind);
    }
    assert!(ModalityKind::from_str("netcdf").is_err());
}

#[test]
fn parse_simple_toml_recipe_handles_comments_quotes_and_labels_and_file_load() {
    let toml = r#"
            # Leading comment
            version = 1 # inline comment

            [[modalities]]
            name = "rgb"
            uri = "s3://bucket/path#not_a_comment.tif" # trailing comment
            bands = [1, 2, 3]
            resample = "cubic"
            nodata = -9999.5
            unscale = true

            [labels]
            uri = "mem://labels.geojson"
            mode = "class_id"
            attribute = "landcover"
            class_map = {"forest": 1, "water": 2}
            num_classes = 3
            background = -1
            fill_value = 7
            all_touched = true
        "#;
    let rec = parse_simple_toml_recipe(toml).unwrap();
    assert_eq!(rec.version, Some(1));
    assert_eq!(rec.modalities.len(), 1);
    let m = &rec.modalities[0];
    assert_eq!(m.uri, "s3://bucket/path#not_a_comment.tif");
    assert_eq!(m.bands, vec![1, 2, 3]);
    assert_eq!(m.resample, "cubic");
    assert_eq!(m.nodata, Some(-9999.5));
    assert!(m.unscale);

    let lbl = rec.labels.as_ref().expect("labels parsed");
    assert_eq!(lbl.mode, "class_id");
    assert_eq!(lbl.attribute.as_deref(), Some("landcover"));
    assert_eq!(lbl.class_map.as_ref().unwrap().get("water"), Some(&2));
    assert_eq!(lbl.num_classes, 3);
    assert_eq!(lbl.background, -1);
    assert_eq!(lbl.fill_value, 7);
    assert!(lbl.all_touched);

    // Round-trip through load_recipe on both .toml and .json files.
    let pid = std::process::id();
    let toml_path = std::env::temp_dir().join(format!("cogzilla_ml_rec_test_{pid}.toml"));
    let json_path = std::env::temp_dir().join(format!("cogzilla_ml_rec_test_{pid}.json"));
    std::fs::write(&toml_path, toml).unwrap();
    std::fs::write(&json_path, serde_json::to_string_pretty(&rec).unwrap()).unwrap();
    let loaded_toml = load_recipe(&toml_path).unwrap();
    let loaded_json = load_recipe(&json_path).unwrap();
    let _ = std::fs::remove_file(&toml_path);
    let _ = std::fs::remove_file(&json_path);
    assert_eq!(loaded_toml.modalities[0].uri, loaded_json.modalities[0].uri);
    assert_eq!(
        loaded_toml.labels.as_ref().unwrap().background,
        loaded_json.labels.as_ref().unwrap().background
    );
}

#[test]
fn parse_simple_toml_recipe_rejects_malformed_syntax_and_values() {
    // Missing '='
    let err = parse_simple_toml_recipe("[[modalities]]\njust_a_token\n")
        .unwrap_err()
        .to_string();
    assert!(err.contains("line 2"), "got: {err}");

    // Non-integer version
    let err = parse_simple_toml_recipe("version = \"1\"\n")
        .unwrap_err()
        .to_string();
    assert!(err.contains("line 1"), "got: {err}");

    // Non-string modality kind
    let err = parse_simple_toml_recipe("[[modalities]]\nname = \"a\"\nkind = 123\nuri = \"x\"\n")
        .unwrap_err()
        .to_string();
    assert!(err.contains("line 3"), "got: {err}");

    // Bare unquoted string value
    let err = parse_simple_toml_recipe("[[modalities]]\nname = bare_word\n")
        .unwrap_err()
        .to_string();
    assert!(err.contains("line 2"), "got: {err}");
}

#[test]
fn validate_recipe_rejects_stac_sar_filter() {
    let toml = r#"
version = 1
[[modalities]]
name = "s1"
kind = "stac"
uri = "https://example.com/item.json"
assets = ["vv"]
sar_filter = "lee"
"#;
    let err = parse_simple_toml_recipe(toml).unwrap_err();
    assert!(
        matches!(err, MlError::InvalidArgument(ref msg) if msg.contains("sar_filter")),
        "expected InvalidArgument mentioning sar_filter, got {err:?}"
    );
}

#[test]
fn ml_recipe_canonical_option_names_table_parity_973() {
    use cogzilla_tiler::CANONICAL_OPTION_NAMES;

    for spec in CANONICAL_OPTION_NAMES {
        match spec.concept {
            "bands" => {
                assert_eq!(spec.canonical, "bidx");
                for key in [spec.canonical, "bands"] {
                    let toml = format!(
                        "version = 1\n[[modalities]]\nname = \"img\"\nuri = \"a.tif\"\n{key} = [3, 2, 1]\n"
                    );
                    let rec = parse_simple_toml_recipe(&toml).unwrap();
                    assert_eq!(rec.modalities[0].bands, vec![3, 2, 1], "TOML key {key}");

                    let json = format!(
                        r#"{{"version":1,"modalities":[{{"name":"img","uri":"a.tif","{key}":[3,2,1]}}]}}"#
                    );
                    let jrec: DatasetRecipe = serde_json::from_str(&json).unwrap();
                    validate_recipe(&jrec).unwrap();
                    assert_eq!(jrec.modalities[0].bands, vec![3, 2, 1], "JSON key {key}");
                }
            }
            "resampling" => {
                assert_eq!(spec.canonical, "resampling");
                for key in [spec.canonical, "resample", "reproject"] {
                    let toml = format!(
                        "version = 1\n[[modalities]]\nname = \"img\"\nuri = \"a.tif\"\n{key} = \"cubic\"\n"
                    );
                    let rec = parse_simple_toml_recipe(&toml).unwrap();
                    assert_eq!(rec.modalities[0].resample, "cubic", "TOML key {key}");

                    let json = format!(
                        r#"{{"version":1,"modalities":[{{"name":"img","uri":"a.tif","{key}":"cubic"}}]}}"#
                    );
                    let jrec: DatasetRecipe = serde_json::from_str(&json).unwrap();
                    validate_recipe(&jrec).unwrap();
                    assert_eq!(jrec.modalities[0].resample, "cubic", "JSON key {key}");
                }
            }
            "nodata" => {
                assert_eq!(spec.canonical, "nodata");
                let toml = format!(
                    "version = 1\n[[modalities]]\nname = \"img\"\nuri = \"a.tif\"\n{} = -9999.5\n",
                    spec.canonical
                );
                let rec = parse_simple_toml_recipe(&toml).unwrap();
                assert_eq!(rec.modalities[0].nodata, Some(-9999.5));

                let json = format!(
                    r#"{{"version":1,"modalities":[{{"name":"img","uri":"a.tif","{}":-9999.5}}]}}"#,
                    spec.canonical
                );
                let jrec: DatasetRecipe = serde_json::from_str(&json).unwrap();
                validate_recipe(&jrec).unwrap();
                assert_eq!(jrec.modalities[0].nodata, Some(-9999.5));
            }
            "colormap" | "rescale" | "return_mask" | "scan_limit" => {
                // Not raster-modality recipe fields (`scan_limit` is checked on CLI flags).
            }
            other => panic!("unhandled concept '{other}' in ML recipe parity test"),
        }
    }
}

#[test]
fn parse_simple_toml_recipe_parses_toml_inline_tables_and_literal_strings() {
    let toml = r#"
version = 1

[[modalities]]
name = 'rgb'
uri = 's3://bucket/path#not_comment.tif' # trailing comment
bands = [1, 2, 3,]

[labels]
uri = "mem://labels.parquet"
mode = "class_id"
attribute = "landcover"
class_map = { forest = 1, "open water" = 2, 'urban-1' = 3, bare_soil = 4 }
"#;
    let rec = parse_simple_toml_recipe(toml).unwrap();
    assert_eq!(rec.modalities[0].name, "rgb");
    assert_eq!(rec.modalities[0].uri, "s3://bucket/path#not_comment.tif");
    assert_eq!(rec.modalities[0].bands, vec![1, 2, 3]);
    let cmap = rec.labels.as_ref().unwrap().class_map.as_ref().unwrap();
    assert_eq!(cmap.get("forest"), Some(&1));
    assert_eq!(cmap.get("open water"), Some(&2));
    assert_eq!(cmap.get("urban-1"), Some(&3));
    assert_eq!(cmap.get("bare_soil"), Some(&4));

    // Empty inline table is valid.
    let empty_tbl = "[labels]\nuri = \"l.parquet\"\nclass_map = {}\n";
    let rec_empty = parse_simple_toml_recipe(empty_tbl).unwrap();
    assert!(
        rec_empty
            .labels
            .as_ref()
            .unwrap()
            .class_map
            .as_ref()
            .unwrap()
            .is_empty()
    );

    // Duplicate key in inline table is rejected with line number.
    let dup = "[labels]\nuri = \"l.parquet\"\nclass_map = { water = 1, water = 2 }\n";
    let err = parse_simple_toml_recipe(dup).unwrap_err().to_string();
    assert!(err.contains("line 3"), "got: {err}");
    assert!(err.contains("duplicate"), "got: {err}");

    // Bare key with ':' instead of '=' is rejected.
    let bad_sep = "[labels]\nuri = \"l.parquet\"\nclass_map = { water: 1 }\n";
    let err = parse_simple_toml_recipe(bad_sep).unwrap_err().to_string();
    assert!(err.contains("line 3"), "got: {err}");
}

#[test]
fn validate_recipe_reserves_mask_and_rejects_duplicate_modality_names() {
    let recipe = |names: &[&str], labels: bool| {
        let mut toml = String::from("version = 1\n");
        for n in names {
            toml.push_str(&format!(
                "[[modalities]]\nname = \"{n}\"\nkind = \"cog\"\nuri = \"mem://{n}.tif\"\n"
            ));
        }
        if labels {
            toml.push_str("[labels]\nuri = \"mem://labels.geojson\"\n");
        }
        parse_simple_toml_recipe(&toml)
    };
    for labels in [false, true] {
        for names in [
            &["mask"][..],
            &["image", "mask"],
            &["image", "Mask"],
            &["s2", "s2"],
            &["image", "dem", "dem"],
            &["dem", "DEM"],
        ] {
            let err = recipe(names, labels).unwrap_err();
            assert!(
                matches!(err, MlError::InvalidArgument(ref m) if m.contains("reserved") || m.contains("duplicate")),
                "{names:?} labels={labels}: {err:?}"
            );
        }
        recipe(&["image", "dem", "masks"], labels).unwrap();
    }
}

#[test]
fn toml_unicode_escape_mid_utf8_char_is_a_parse_error_not_a_panic() {
    for src in [
        "uri = \"\\u123é\"\n",
        "uri = \"\\U1234567é\"\n",
        "uri = \"\\u12é4\"\n",
    ] {
        assert!(parse_simple_toml_recipe(src).is_err(), "src: {src}");
    }
}

#[test]
fn validate_recipe_checks_label_mode_before_burning() {
    let mut recipe: DatasetRecipe = serde_json::from_str(
        r#"{
        "modalities": [{"name": "rgb", "uri": "mem://rgb.tif"}],
        "labels": {"uri": "mem://zones.geojson", "mode": "clas"}
    }"#,
    )
    .unwrap();
    let err = validate_recipe(&recipe).unwrap_err().to_string();
    assert!(
        err.contains("unsupported label burn mode \"clas\""),
        "{err}"
    );

    for mode in [
        "constant",
        "binary",
        "class_id",
        " Class ",
        "instance_id",
        "instance",
        "fractional",
        "exact_fractional",
    ] {
        recipe.labels.as_mut().unwrap().mode = mode.into();
        validate_recipe(&recipe).unwrap();
    }
}
