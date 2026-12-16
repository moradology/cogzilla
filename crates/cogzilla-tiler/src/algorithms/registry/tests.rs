use std::collections::HashSet;

use cogzilla_raster::SampleType;
use serde_json::{Map, Value, json};

use super::*;
use crate::algorithms::{
    get_algorithm_json, is_supported_algorithm, lookup_algorithm, params,
    supported_algorithms_display,
};
use crate::error::TilerError;

const ALL_ALGORITHM_IDS: &[AlgorithmId] = &[
    AlgorithmId::Hillshade,
    AlgorithmId::MultidirectionalHillshade,
    AlgorithmId::ShadedRelief,
    AlgorithmId::Slope,
    AlgorithmId::Aspect,
    AlgorithmId::Curvature,
    AlgorithmId::Tri,
    AlgorithmId::Roughness,
    AlgorithmId::Tpi,
    AlgorithmId::Svf,
    AlgorithmId::Openness,
    AlgorithmId::Shadows,
    AlgorithmId::Terrarium,
    AlgorithmId::TerrainRgb,
    AlgorithmId::NormalizedIndex,
    AlgorithmId::Cast,
    AlgorithmId::Ceil,
    AlgorithmId::Floor,
    AlgorithmId::Min,
    AlgorithmId::Max,
    AlgorithmId::Median,
    AlgorithmId::Mean,
    AlgorithmId::Std,
    AlgorithmId::Var,
    AlgorithmId::Sum,
    AlgorithmId::Grayscale,
    AlgorithmId::Bitonal,
    AlgorithmId::Contours,
    AlgorithmId::Isobands,
    AlgorithmId::Polygonize,
    AlgorithmId::Lee,
    AlgorithmId::GammaMap,
    AlgorithmId::RefinedLee,
    AlgorithmId::LuptonRgb,
    AlgorithmId::Pansharpen,
    AlgorithmId::Divergence,
    AlgorithmId::Vorticity,
    AlgorithmId::ShearStrain,
    AlgorithmId::WindPng,
    AlgorithmId::WindBarbs,
    AlgorithmId::Quiver,
];

fn assert_exhaustive_id_match(id: AlgorithmId) {
    match id {
        AlgorithmId::Hillshade
        | AlgorithmId::MultidirectionalHillshade
        | AlgorithmId::ShadedRelief
        | AlgorithmId::Slope
        | AlgorithmId::Aspect
        | AlgorithmId::Curvature
        | AlgorithmId::Tri
        | AlgorithmId::Roughness
        | AlgorithmId::Tpi
        | AlgorithmId::Svf
        | AlgorithmId::Openness
        | AlgorithmId::Shadows
        | AlgorithmId::Terrarium
        | AlgorithmId::TerrainRgb
        | AlgorithmId::NormalizedIndex
        | AlgorithmId::Cast
        | AlgorithmId::Ceil
        | AlgorithmId::Floor
        | AlgorithmId::Min
        | AlgorithmId::Max
        | AlgorithmId::Median
        | AlgorithmId::Mean
        | AlgorithmId::Std
        | AlgorithmId::Var
        | AlgorithmId::Sum
        | AlgorithmId::Grayscale
        | AlgorithmId::Bitonal
        | AlgorithmId::Contours
        | AlgorithmId::Isobands
        | AlgorithmId::Polygonize
        | AlgorithmId::Lee
        | AlgorithmId::GammaMap
        | AlgorithmId::RefinedLee
        | AlgorithmId::LuptonRgb
        | AlgorithmId::Pansharpen
        | AlgorithmId::Divergence
        | AlgorithmId::Vorticity
        | AlgorithmId::ShearStrain
        | AlgorithmId::WindPng
        | AlgorithmId::WindBarbs
        | AlgorithmId::Quiver => {}
    }
}

fn check_json(name: &str, body: Value) -> Result<(), String> {
    params::check(name, body.as_object().expect("JSON object"))
}

#[test]
fn registry_covers_all_algorithm_ids_uniquely_and_matches_supported_list() {
    assert_eq!(SUPPORTED_ALGORITHMS.len(), ALGORITHMS.len());
    assert_eq!(ALL_ALGORITHM_IDS.len(), ALGORITHMS.len());

    let mut seen_ids = HashSet::new();
    for (idx, def) in ALGORITHMS.iter().enumerate() {
        assert_exhaustive_id_match(def.id);
        assert!(
            seen_ids.insert(def.id),
            "duplicate AlgorithmId {:?} in ALGORITHMS",
            def.id
        );
        assert_eq!(SUPPORTED_ALGORITHMS[idx], def.name);
        assert_eq!(def.id.as_str(), def.name);
        assert_eq!(def.id.to_string(), def.name);
        assert_eq!(def.name.parse::<AlgorithmId>().unwrap(), def.id);
    }

    for &id in ALL_ALGORITHM_IDS {
        assert!(
            seen_ids.contains(&id),
            "AlgorithmId::{id:?} missing from ALGORITHMS"
        );
    }

    assert_eq!(
        supported_algorithms_display(),
        SUPPORTED_ALGORITHMS.join(", ")
    );
}

#[test]
fn canonical_names_and_aliases_are_globally_unique_and_case_insensitive() {
    let mut seen_names = HashSet::new();
    for def in ALGORITHMS {
        assert!(!def.name.is_empty());
        assert_eq!(
            def.name,
            def.name.trim(),
            "canonical name '{}' has leading/trailing whitespace",
            def.name
        );
        assert!(
            seen_names.insert(def.name.to_ascii_lowercase()),
            "duplicate canonical/alias name '{}'",
            def.name
        );

        let canonical_json = get_algorithm_json(def.name).unwrap();
        let upper = def.name.to_ascii_uppercase();
        assert!(def.matches_name(&upper));
        assert!(is_supported_algorithm(&upper));
        assert_eq!(lookup_algorithm(&upper).map(|d| d.id), Some(def.id));
        assert_eq!(get_algorithm_json(&upper).unwrap(), canonical_json);
        assert_eq!(
            format!("  {upper}  ").parse::<AlgorithmId>().unwrap(),
            def.id
        );

        for &alias in def.aliases {
            assert!(!alias.is_empty());
            assert_eq!(
                alias,
                alias.trim(),
                "alias '{alias}' has leading/trailing whitespace"
            );
            assert!(
                seen_names.insert(alias.to_ascii_lowercase()),
                "duplicate alias '{alias}' on '{}'",
                def.name
            );
            assert!(def.matches_name(alias));
            assert!(is_supported_algorithm(alias));
            assert_eq!(lookup_algorithm(alias).map(|d| d.id), Some(def.id));
            assert_eq!(get_algorithm_json(alias).unwrap(), canonical_json);
            assert_eq!(alias.parse::<AlgorithmId>().unwrap(), def.id);

            let upper_alias = alias.to_ascii_uppercase();
            assert!(def.matches_name(&upper_alias));
            assert_eq!(lookup_algorithm(&upper_alias).map(|d| d.id), Some(def.id));
            assert_eq!(get_algorithm_json(&upper_alias).unwrap(), canonical_json);
            assert_eq!(upper_alias.parse::<AlgorithmId>().unwrap(), def.id);
        }
    }

    // Spot-check key documented aliases and mixed-case variants.
    let alias_cases = [
        ("terrain-rgb", AlgorithmId::TerrainRgb),
        ("TERRAIN-RGB", AlgorithmId::TerrainRgb),
        ("MapBox", AlgorithmId::TerrainRgb),
        ("gammamap", AlgorithmId::GammaMap),
        ("Gamma-Map", AlgorithmId::GammaMap),
        ("refinedlee", AlgorithmId::RefinedLee),
        ("Refined-Lee", AlgorithmId::RefinedLee),
        ("lupton", AlgorithmId::LuptonRgb),
        ("asinh_rgb", AlgorithmId::LuptonRgb),
        ("ASINH", AlgorithmId::LuptonRgb),
        ("pan_sharpen", AlgorithmId::Pansharpen),
        ("sky_view_factor", AlgorithmId::Svf),
        ("topographic_openness", AlgorithmId::Openness),
        ("cast_shadows", AlgorithmId::Shadows),
        ("normalizedindex", AlgorithmId::NormalizedIndex),
        ("NormalizedIndex", AlgorithmId::NormalizedIndex),
    ];
    for (query, expected) in alias_cases {
        assert_eq!(
            lookup_algorithm(query).map(|d| d.id),
            Some(expected),
            "lookup failed for '{query}'"
        );
        assert_eq!(query.parse::<AlgorithmId>().unwrap(), expected);
    }
}

#[test]
fn unknown_algorithm_handling() {
    for bad in [
        "",
        "   ",
        "unknown",
        "ndvi",
        "hill_shade",
        "terrain_rgb",
        "hillshade ",
        " hillshade",
    ] {
        assert!(lookup_algorithm(bad).is_none(), "expected None for '{bad}'");
        assert!(!is_supported_algorithm(bad), "expected false for '{bad}'");
        match get_algorithm_json(bad) {
            Err(TilerError::NotFound(msg)) => {
                assert!(
                    msg.contains(&format!("unknown algorithm '{bad}'")),
                    "unexpected msg: {msg}"
                );
                assert!(
                    msg.contains("hillshade"),
                    "error should list supported algorithms: {msg}"
                );
            }
            other => panic!("expected TilerError::NotFound for '{bad}', got {other:?}"),
        }
    }

    // FromStr trims whitespace, so padded valid names succeed while padded unknown names fail.
    assert_eq!(
        "  hillshade \t".parse::<AlgorithmId>().unwrap(),
        AlgorithmId::Hillshade
    );
    let err = "bogus_algo".parse::<AlgorithmId>().unwrap_err().to_string();
    assert!(
        err.contains("unknown algorithm 'bogus_algo'"),
        "unexpected FromStr error: {err}"
    );
    assert!(
        err.contains(&supported_algorithms_display()),
        "FromStr error should list supported algorithms"
    );
}

#[test]
fn metadata_schema_descriptions_and_io_contracts_for_all_algorithms() {
    let mut color_byte_ids = Vec::new();
    let mut visual_only_ids = Vec::new();
    let mut speckle_ids = Vec::new();

    for def in ALGORITHMS {
        assert!(!def.title.is_empty(), "empty title for {}", def.name);
        assert!(
            !def.description.is_empty(),
            "empty description for {}",
            def.name
        );

        if let (Some(lo), Some(hi)) = (def.out_min, def.out_max) {
            assert!(
                lo < hi,
                "invalid output range ({lo}, {hi}) for {}",
                def.name
            );
        }
        if let Some(margin) = def.dem_margin {
            assert!(
                margin > 0.0 && margin.is_finite(),
                "invalid dem_margin {margin} for {}",
                def.name
            );
        }

        let meta = def.to_metadata_json();
        assert_eq!(meta["title"], def.title);
        assert_eq!(meta["description"], def.description);
        assert_eq!(meta["inputs"]["nbands"], json!(def.input_bands));
        assert_eq!(meta["outputs"]["nbands"], json!(def.out_bands));
        assert_eq!(meta["outputs"]["dtype"], json!(def.out_dtype.schema_name()));
        assert_eq!(
            meta["outputs"]["min"],
            def.out_min.map(|v| json!([v])).unwrap_or(Value::Null)
        );
        assert_eq!(
            meta["outputs"]["max"],
            def.out_max.map(|v| json!([v])).unwrap_or(Value::Null)
        );

        let params_obj = meta["parameters"]
            .as_object()
            .expect("parameters must be JSON object");
        assert_eq!(
            params_obj.len(),
            def.params.len(),
            "param count mismatch for {}",
            def.name
        );

        if def.emits_color_bytes() {
            color_byte_ids.push(def.id);
        }
        if def.is_visual_only() {
            visual_only_ids.push(def.id);
        }
        if def.id.to_speckle_algorithm(7, 1.0, false).is_some() {
            assert_eq!(def.kind, AlgorithmKind::Windowed);
            speckle_ids.push(def.id);
        } else {
            assert_ne!(def.kind, AlgorithmKind::Windowed);
        }
    }

    assert_eq!(
        color_byte_ids,
        vec![
            AlgorithmId::ShadedRelief,
            AlgorithmId::Terrarium,
            AlgorithmId::TerrainRgb,
            AlgorithmId::Contours,
            AlgorithmId::LuptonRgb,
            AlgorithmId::WindPng,
        ]
    );
    assert_eq!(
        visual_only_ids,
        vec![
            AlgorithmId::ShadedRelief,
            AlgorithmId::WindBarbs,
            AlgorithmId::Quiver
        ]
    );
    assert_eq!(
        speckle_ids,
        vec![
            AlgorithmId::Lee,
            AlgorithmId::GammaMap,
            AlgorithmId::RefinedLee
        ]
    );
}

#[test]
fn parameter_definitions_invariants_and_schema_serialization() {
    for def in ALGORITHMS {
        if !def.params.is_empty() {
            assert!(
                def.pydantic_name.is_some(),
                "algorithm '{}' has params but no pydantic_name for validation",
                def.name
            );
        }

        let meta = def.to_metadata_json();
        let params_obj = meta["parameters"].as_object().unwrap();
        let mut seen_params = HashSet::new();

        for p in def.params {
            assert!(!p.name.is_empty(), "empty param name on {}", def.name);
            assert!(
                !p.title.is_empty(),
                "empty param title on {}.{}",
                def.name,
                p.name
            );
            assert!(
                seen_params.insert(p.name),
                "duplicate param '{}' on {}",
                p.name,
                def.name
            );

            let schema = &params_obj[p.name];
            assert_eq!(schema["title"], p.title);

            match p.kind {
                ParamKind::Int | ParamKind::OddInt | ParamKind::FloatSchemaInt => {
                    assert!(p.min.is_finite() && p.max.is_finite() && p.min < p.max);
                    let ParamDefault::Int(d) = p.default else {
                        panic!(
                            "{}.{} expected Int default, got {:?}",
                            def.name, p.name, p.default
                        );
                    };
                    assert!(
                        (d as f64) >= p.min && (d as f64) <= p.max,
                        "{}.{} default {d} outside [{}, {}]",
                        def.name,
                        p.name,
                        p.min,
                        p.max
                    );
                    if matches!(p.kind, ParamKind::OddInt) {
                        assert_ne!(
                            d % 2,
                            0,
                            "{}.{} OddInt default {d} must be odd",
                            def.name,
                            p.name
                        );
                    }
                    assert_eq!(schema["type"], "integer");
                    assert_eq!(schema["default"], json!(d));
                    assert_eq!(schema["minimum"], json!(p.min as i64));
                    assert_eq!(schema["maximum"], json!(p.max as i64));
                }
                ParamKind::Float | ParamKind::FloatOrFloat3 => {
                    assert!(p.min.is_finite() && p.max.is_finite() && p.min < p.max);
                    let ParamDefault::Float(d) = p.default else {
                        panic!(
                            "{}.{} expected Float default, got {:?}",
                            def.name, p.name, p.default
                        );
                    };
                    assert!(
                        d.is_finite() && d >= p.min && d <= p.max,
                        "{}.{} default {d} outside [{}, {}]",
                        def.name,
                        p.name,
                        p.min,
                        p.max
                    );
                    assert_eq!(schema["type"], "number");
                    assert_eq!(schema["default"], json!(d));
                    assert_eq!(schema["minimum"], json!(p.min));
                    assert_eq!(schema["maximum"], json!(p.max));
                }
                ParamKind::Bool => {
                    let ParamDefault::Bool(d) = p.default else {
                        panic!(
                            "{}.{} expected Bool default, got {:?}",
                            def.name, p.name, p.default
                        );
                    };
                    assert_eq!(schema["type"], "boolean");
                    assert_eq!(schema["default"], json!(d));
                }
                ParamKind::OptionalFloat => {
                    assert!(p.min.is_finite() && p.max.is_finite() && p.min < p.max);
                    assert_eq!(p.default, ParamDefault::Null);
                    assert_eq!(schema["default"], Value::Null);
                    assert_eq!(
                        schema["anyOf"],
                        json!([{ "maximum": p.max, "minimum": p.min, "type": "number" }, { "type": "null" }])
                    );
                }
                ParamKind::Enum(variants) | ParamKind::StringEnum(variants) => {
                    assert!(
                        !variants.is_empty(),
                        "{}.{} has empty enum variants",
                        def.name,
                        p.name
                    );
                    let unique: HashSet<&str> = variants.iter().copied().collect();
                    assert_eq!(
                        unique.len(),
                        variants.len(),
                        "{}.{} has duplicate enum variants",
                        def.name,
                        p.name
                    );
                    let ParamDefault::Str(d) = p.default else {
                        panic!(
                            "{}.{} expected Str default, got {:?}",
                            def.name, p.name, p.default
                        );
                    };
                    assert!(
                        variants.contains(&d),
                        "{}.{} default '{d}' not in {:?}",
                        def.name,
                        p.name,
                        variants
                    );
                    assert_eq!(schema["type"], "string");
                    assert_eq!(schema["default"], json!(d));
                    assert_eq!(schema["enum"], json!(variants));
                }
                ParamKind::FloatList => {
                    assert!(p.min.is_finite() && p.max.is_finite() && p.min < p.max);
                    assert_eq!(p.default, ParamDefault::Null);
                    assert_eq!(schema["type"], "array");
                    assert_eq!(schema["default"], Value::Null);
                    assert_eq!(
                        schema["items"],
                        json!({ "type": "number", "minimum": p.min, "maximum": p.max })
                    );
                }
            }

            if !matches!(p.kind, ParamKind::OptionalFloat) {
                match p.description {
                    Some(desc) => {
                        assert!(!desc.is_empty());
                        assert_eq!(schema["description"], desc);
                    }
                    None => assert!(schema.get("description").is_none()),
                }
            }
        }
    }
}

#[test]
fn all_registry_defaults_pass_validation_and_bounds_are_enforced() {
    let empty = Map::new();
    for def in ALGORITHMS {
        assert!(
            params::check(def.name, &empty).is_ok(),
            "empty params failed for {}",
            def.name
        );

        let meta = def.to_metadata_json();
        let mut defaults_map = Map::new();
        for (k, v) in meta["parameters"].as_object().unwrap() {
            defaults_map.insert(k.clone(), v["default"].clone());
        }
        assert!(
            params::check(def.name, &defaults_map).is_ok(),
            "advertised defaults failed validation for {}: {:?}",
            def.name,
            params::check(def.name, &defaults_map)
        );
        for &alias in def.aliases {
            assert!(
                params::check(alias, &defaults_map).is_ok(),
                "advertised defaults failed validation via alias '{alias}'"
            );
        }
    }

    // Unknown algorithm is a no-op for params::check.
    assert!(check_json("nonexistent", json!({"azimuth": 9999})).is_ok());

    // Int bounds (hillshade.azimuth: 0..=360)
    assert!(
        check_json(
            "hillshade",
            json!({"azimuth": 0, "angle_altitude": -90, "buffer": 0})
        )
        .is_ok()
    );
    assert!(
        check_json(
            "hillshade",
            json!({"azimuth": 360, "angle_altitude": 90, "buffer": 99})
        )
        .is_ok()
    );
    assert!(check_json("hillshade", json!({"azimuth": -1})).is_err());
    assert!(check_json("hillshade", json!({"buffer": 100})).is_err());

    // OddInt bounds (lee / gamma_map / refined_lee window: odd 3..=15)
    for name in ["lee", "gamma-map", "refinedlee"] {
        assert!(check_json(name, json!({"window": 3, "looks": 0.25, "to_db": false})).is_ok());
        assert!(check_json(name, json!({"window": 15, "looks": 256.0, "to_db": true})).is_ok());
        assert!(
            check_json(name, json!({"window": 4}))
                .unwrap_err()
                .contains("odd_int")
        );
        assert!(
            check_json(name, json!({"window": 1}))
                .unwrap_err()
                .contains("greater_than_equal")
        );
        assert!(
            check_json(name, json!({"window": 17}))
                .unwrap_err()
                .contains("less_than_equal")
        );
        assert!(
            check_json(name, json!({"looks": 0.1}))
                .unwrap_err()
                .contains("greater_than_equal")
        );
    }

    // FloatOrFloat3 + param aliases ("Q" -> "q", "min" -> "minimum") on lupton_rgb
    assert!(check_json("lupton", json!({"Q": 0.01, "stretch": 1e-4, "min": 0.0})).is_ok());
    assert!(
        check_json(
            "asinh_rgb",
            json!({"q": 1000.0, "stretch": 1e6, "minimum": [0.0, 0.1, 0.2]})
        )
        .is_ok()
    );
    assert!(
        check_json("lupton_rgb", json!({"Q": 0.0}))
            .unwrap_err()
            .contains("greater_than_equal")
    );
    assert!(
        check_json("lupton_rgb", json!({"minimum": [0.0, 0.1]}))
            .unwrap_err()
            .contains("list_type")
    );
    assert!(
        check_json("lupton_rgb", json!({"minimum": [0.0, 2e6, 0.0]}))
            .unwrap_err()
            .contains("less_than_equal")
    );

    // StringEnum + FloatList + OptionalFloat on pansharpen
    for method in ["brovey", "ihs", "weighted", "vey", "hpm", "HPM"] {
        assert!(check_json("pan_sharpen", json!({"method": method})).is_ok());
    }
    assert!(
        check_json("pansharpen", json!({"method": "gram_schmidt"}))
            .unwrap_err()
            .contains("enum")
    );
    assert!(
        check_json("pansharpen", json!({"method": 42}))
            .unwrap_err()
            .contains("string_type")
    );
    assert!(check_json("pansharpen", json!({"weights": null})).is_ok());
    assert!(check_json("pansharpen", json!({"weights": [0.3, 0.5, 0.2]})).is_ok());
    assert!(check_json("pansharpen", json!({"weights": [0.25, 0.25, 0.25, 0.25]})).is_ok());
    assert!(
        check_json("pansharpen", json!({"weights": [0.5, 0.5]}))
            .unwrap_err()
            .contains("too_short")
    );
    assert!(
        check_json("pansharpen", json!({"weights": [0.0, 0.0, 0.0]}))
            .unwrap_err()
            .contains("value_error")
    );
    assert!(
        check_json("pansharpen", json!({"weights": "bad"}))
            .unwrap_err()
            .contains("list_type")
    );
    assert!(check_json("pansharpen", json!({"ratio": 4.0, "sigma": 0.5})).is_ok());
    assert!(
        check_json("pansharpen", json!({"ratio": 0.5}))
            .unwrap_err()
            .contains("greater_than_equal")
    );
    assert!(
        check_json("pansharpen", json!({"sigma": 20.0}))
            .unwrap_err()
            .contains("less_than_equal")
    );

    // OptionalFloat + Bool on tpi / tri / roughness
    assert!(
        check_json(
            "tpi",
            json!({"radius": 1, "radius_m": null, "normalize": true})
        )
        .is_ok()
    );
    assert!(
        check_json(
            "tpi",
            json!({"radius": 32, "radius_m": 100000.0, "normalize": "off"})
        )
        .is_ok()
    );
    assert!(
        check_json("tpi", json!({"radius": 0}))
            .unwrap_err()
            .contains("greater_than_equal")
    );
    assert!(
        check_json("tpi", json!({"radius_m": 0.5}))
            .unwrap_err()
            .contains("greater_than_equal")
    );
    assert!(check_json("tri", json!({"normalize": "yes"})).is_ok());
    assert!(
        check_json("roughness", json!({"normalize": "invalid"}))
            .unwrap_err()
            .contains("bool_parsing")
    );

    // Enum (case-sensitive literal) on curvature and openness
    for kind in CURVATURE_KINDS {
        assert!(check_json("curvature", json!({"kind": kind})).is_ok());
    }
    assert!(
        check_json("curvature", json!({"kind": "MEAN"}))
            .unwrap_err()
            .contains("literal_error")
    );
    for kind in OPENNESS_KINDS {
        assert!(check_json("topographic_openness", json!({"kind": kind})).is_ok());
    }
    assert!(
        check_json("openness", json!({"kind": "both"}))
            .unwrap_err()
            .contains("literal_error")
    );

    // Multidirectional hillshade altitude + alias angle_altitude
    assert!(check_json("multidirectional_hillshade", json!({"altitude": 0.0})).is_ok());
    assert!(
        check_json(
            "multidirectional_hillshade",
            json!({"angle_altitude": 90.0})
        )
        .is_ok()
    );
    assert!(
        check_json(
            "multidirectional_hillshade",
            json!({"angle_altitude": -5.0})
        )
        .unwrap_err()
        .contains("greater_than_equal")
    );

    // Vector algorithm with CONTOURS_PARAMS (isobands)
    assert!(
        check_json(
            "isobands",
            json!({"increment": 0.5, "thickness": 2, "minz": -500, "maxz": 3000})
        )
        .is_ok()
    );
    assert!(
        check_json("isobands", json!({"increment": 1000}))
            .unwrap_err()
            .contains("less_than_equal")
    );
}

#[test]
fn output_dtype_schema_names_and_resolution() {
    assert_eq!(
        OutputDtype::Fixed(SampleType::Uint8).schema_name(),
        Some("uint8")
    );
    assert_eq!(
        OutputDtype::Fixed(SampleType::Float32).schema_name(),
        Some("float32")
    );
    assert_eq!(
        OutputDtype::Fixed(SampleType::Float64).schema_name(),
        Some("float64")
    );
    assert_eq!(OutputDtype::Fixed(SampleType::Int16).schema_name(), None);
    assert_eq!(OutputDtype::CastParam.schema_name(), Some("uint8"));
    assert_eq!(OutputDtype::AspectNative.schema_name(), Some("float32"));
    assert_eq!(OutputDtype::MedianWiden.schema_name(), Some("float64"));
    assert_eq!(OutputDtype::SameAsInput.schema_name(), None);
    assert_eq!(OutputDtype::SumWiden.schema_name(), None);

    assert!(OutputDtype::Fixed(SampleType::Uint8).is_uint8());
    assert!(!OutputDtype::Fixed(SampleType::Float32).is_uint8());
    assert!(!OutputDtype::CastParam.is_uint8());

    assert_eq!(
        OutputDtype::CastParam.resolve(Some(SampleType::Int16), SampleType::Float32),
        Some(SampleType::Int16)
    );
    assert_eq!(
        OutputDtype::CastParam.resolve(None, SampleType::Float32),
        None
    );
    assert_eq!(
        OutputDtype::Fixed(SampleType::Uint8).resolve(None, SampleType::Float32),
        Some(SampleType::Uint8)
    );
    assert_eq!(
        OutputDtype::SameAsInput.resolve(None, SampleType::Uint16),
        Some(SampleType::Uint16)
    );
    assert_eq!(
        OutputDtype::SumWiden.resolve(None, SampleType::Uint8),
        Some(SampleType::Uint64)
    );
    assert_eq!(
        OutputDtype::SumWiden.resolve(None, SampleType::Int16),
        Some(SampleType::Int64)
    );
    assert_eq!(
        OutputDtype::SumWiden.resolve(None, SampleType::Float16),
        Some(SampleType::Float32)
    );
    assert_eq!(
        OutputDtype::SumWiden.resolve(None, SampleType::Float32),
        Some(SampleType::Float32)
    );
    assert_eq!(
        OutputDtype::SumWiden.resolve(None, SampleType::Float64),
        Some(SampleType::Float64)
    );
    assert_eq!(
        OutputDtype::MedianWiden.resolve(None, SampleType::Float32),
        Some(SampleType::Float32)
    );
    assert_eq!(
        OutputDtype::MedianWiden.resolve(None, SampleType::Uint8),
        Some(SampleType::Float64)
    );
    assert_eq!(
        OutputDtype::AspectNative.resolve(None, SampleType::Float32),
        Some(SampleType::Float32)
    );
}

#[test]
fn algorithm_kind_classification_and_key_entries() {
    let count_kind = |kind: AlgorithmKind| ALGORITHMS.iter().filter(|d| d.kind == kind).count();
    assert_eq!(count_kind(AlgorithmKind::Dem), 15);
    assert_eq!(count_kind(AlgorithmKind::Windowed), 3);
    assert_eq!(count_kind(AlgorithmKind::BandMath), 15);
    assert_eq!(count_kind(AlgorithmKind::Vector), 2);
    assert_eq!(count_kind(AlgorithmKind::VectorField), 6);
    assert_eq!(
        count_kind(AlgorithmKind::Dem)
            + count_kind(AlgorithmKind::Windowed)
            + count_kind(AlgorithmKind::BandMath)
            + count_kind(AlgorithmKind::Vector)
            + count_kind(AlgorithmKind::VectorField),
        ALGORITHMS.len()
    );

    let sr = lookup_algorithm("shaded_relief").unwrap();
    assert_eq!(sr.params.len(), 12);
    assert_eq!((sr.input_bands, sr.out_bands), (Some(1), Some(3)));
    assert_eq!(sr.dem_margin, Some(3.0));

    let isobands = lookup_algorithm("isobands").unwrap();
    assert_eq!(isobands.kind, AlgorithmKind::Vector);
    assert_eq!((isobands.input_bands, isobands.out_bands), (Some(1), None));

    let polygonize = lookup_algorithm("polygonize").unwrap();
    assert_eq!(polygonize.kind, AlgorithmKind::Vector);
    assert!(polygonize.params.is_empty());

    let pansharpen = lookup_algorithm("pansharpen").unwrap();
    assert_eq!(pansharpen.out_dtype, OutputDtype::SameAsInput);
    assert_eq!(
        (pansharpen.input_bands, pansharpen.out_bands),
        (None, Some(3))
    );

    let ni = lookup_algorithm("normalizedIndex").unwrap();
    assert_eq!((ni.input_bands, ni.out_bands), (Some(2), Some(1)));
    assert_eq!((ni.out_min, ni.out_max), (Some(-1.0), Some(1.0)));
}
