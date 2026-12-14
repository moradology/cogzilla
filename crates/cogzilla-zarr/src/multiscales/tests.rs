use super::*;
use crate::fixture::ZarrFixtureBuilder;

#[tokio::test]
async fn subgroup_levels_must_share_the_requested_or_inferred_variable() {
    use serde_json::json;
    let mut fixture = ZarrFixtureBuilder::v3()
        .consolidated(true)
        .group_attrs(json!({"multiscales": {"layout": [{"asset": "0"}, {"asset": "1"}]}}));
    for (level, name, size) in [("0", "temperature", 8), ("1", "precipitation", 4)] {
        fixture = fixture.group(level, json!({})).array_meta(
            &format!("{level}/{name}"),
            &[size, size],
            &[4, 4],
            "float32",
            &["y", "x"],
            json!("NaN"),
            json!({}),
        );
    }
    let store = fixture.build_memory();
    let h = ZarrHierarchy::open(&store).await.unwrap();
    let group = h.group(None).unwrap();
    for variable in [Some("temperature"), None] {
        assert!(
            MultiscalePyramid::discover(&h, &group, variable)
                .unwrap()
                .is_none()
        );
    }
}

#[tokio::test]
async fn discovers_geozarr_layout_and_selects_by_ground_resolution() {
    let store = ZarrFixtureBuilder::v3()
        .consolidated(true)
        .group_attrs(serde_json::json!({
            "multiscales": {"layout": [{"asset": "0"}, {"asset": "1"}, {"asset": "2"}]}
        }))
        .group("0", serde_json::json!({}))
        .array_meta(
            "0/band",
            &[512, 512],
            &[256, 256],
            "float32",
            &["y", "x"],
            serde_json::json!("NaN"),
            serde_json::json!({}),
        )
        .group("1", serde_json::json!({}))
        .array_meta(
            "1/band",
            &[256, 256],
            &[256, 256],
            "float32",
            &["y", "x"],
            serde_json::json!("NaN"),
            serde_json::json!({}),
        )
        .group("2", serde_json::json!({}))
        .array_meta(
            "2/band",
            &[128, 128],
            &[128, 128],
            "float32",
            &["y", "x"],
            serde_json::json!("NaN"),
            serde_json::json!({}),
        )
        .build_memory();
    let h = ZarrHierarchy::open(&store).await.unwrap();
    let g = h.group(None).unwrap();
    let pyr = MultiscalePyramid::discover(&h, &g, None).unwrap().unwrap();
    assert_eq!(pyr.levels.len(), 3);
    assert_eq!(pyr.select_for_downsample(0.5).group_path, "0");
    assert_eq!(pyr.select_for_downsample(1.0).group_path, "0");
    assert_eq!(pyr.select_for_downsample(2.0).group_path, "1");
    assert_eq!(pyr.select_for_downsample(4.5).group_path, "2");
    assert_eq!(pyr.max_downsample_factor(), 4.0);
}

#[tokio::test]
async fn discovery_preserves_large_shapes_and_selects_anisotropic_factors() {
    use serde_json::json;
    async fn discover(shapes: &[[u64; 2]]) -> MultiscalePyramid {
        let paths: Vec<_> = (0..shapes.len())
            .map(|i| json!({"path": i.to_string()}))
            .collect();
        let mut fixture = ZarrFixtureBuilder::v3()
            .consolidated(true)
            .group_attrs(json!({"multiscales":[{"datasets":paths}]}));
        for (i, shape) in shapes.iter().enumerate() {
            fixture = fixture.array_meta(
                &i.to_string(),
                shape,
                &[1, 1],
                "uint8",
                &["y", "x"],
                json!(0),
                json!({}),
            );
        }
        let store = fixture.build_memory();
        let h = ZarrHierarchy::open(&store).await.unwrap();
        MultiscalePyramid::discover(&h, &h.group(None).unwrap(), None)
            .unwrap()
            .unwrap()
    }
    let large = discover(&[[1, 1024], [2, 4_294_967_297]]).await;
    assert_eq!(large.levels[0].width, 4_294_967_297);
    let p = discover(&[[64, 64], [8, 64], [16, 16]]).await;
    assert_eq!(p.select_for_downsample(8.0).downsample_factor, 8.0);
    assert_eq!(p.max_downsample_factor(), 8.0);
}

#[test]
fn extract_dataset_paths_supports_ome_ngff_and_geozarr_forms() {
    // OME-Zarr / NGFF array of objects with datasets[].path
    let ome = serde_json::json!([
        {
            "name": "image",
            "datasets": [
                {"path": "/0/"},
                {"path": "1"},
                {"path": ""},
                {"path": "/"},
                {"asset": "2"}
            ]
        }
    ]);
    assert_eq!(extract_dataset_paths(&ome), vec!["0", "1", "2"]);

    // GeoZarr object with layout[].asset and fallback layout[].path
    let geozarr = serde_json::json!({
        "layout": [
            {"asset": "level_0"},
            {"path": "/level_1/"},
            {"other": "ignored"}
        ]
    });
    assert_eq!(extract_dataset_paths(&geozarr), vec!["level_0", "level_1"]);

    // GeoZarr object with datasets directly
    let obj_ds = serde_json::json!({
        "datasets": [{"path": "a"}, {"path": "b"}]
    });
    assert_eq!(extract_dataset_paths(&obj_ds), vec!["a", "b"]);

    // Empty / invalid inputs
    assert!(extract_dataset_paths(&serde_json::json!([])).is_empty());
    assert!(extract_dataset_paths(&serde_json::json!({})).is_empty());
    assert!(extract_dataset_paths(&serde_json::json!("invalid")).is_empty());
}

#[tokio::test]
async fn discovers_ome_zarr_sorts_finest_first_and_honors_requested_variable() {
    // Intentionally list coarsest level first, and include a missing level + multi-variable groups
    let store = ZarrFixtureBuilder::v3()
        .consolidated(true)
        .group(
            "pyr",
            serde_json::json!({
                "multiscales": [{
                    "datasets": [{"path": "coarse"}, {"path": "missing_level"}, {"path": "fine"}]
                }]
            }),
        )
        .group("pyr/coarse", serde_json::json!({}))
        .array_meta(
            "pyr/coarse/red",
            &[100, 50],
            &[100, 50],
            "float32",
            &["y", "x"],
            serde_json::json!("NaN"),
            serde_json::json!({}),
        )
        .array_meta(
            "pyr/coarse/nir",
            &[100, 50],
            &[100, 50],
            "float32",
            &["y", "x"],
            serde_json::json!("NaN"),
            serde_json::json!({}),
        )
        .group("pyr/fine", serde_json::json!({}))
        .array_meta(
            "pyr/fine/red",
            &[200, 200],
            &[200, 200],
            "float32",
            &["y", "x"],
            serde_json::json!("NaN"),
            serde_json::json!({}),
        )
        .array_meta(
            "pyr/fine/nir",
            &[200, 200],
            &[200, 200],
            "float32",
            &["y", "x"],
            serde_json::json!("NaN"),
            serde_json::json!({}),
        )
        .build_memory();
    let h = ZarrHierarchy::open(&store).await.unwrap();
    let g = h.group(Some("pyr")).unwrap();

    // Without requested_variable, multi-variable levels are ambiguous -> None
    assert!(MultiscalePyramid::discover(&h, &g, None).unwrap().is_none());

    // With requested_variable, discovers both levels, sorts finest first, uses max(fx, fy)
    let pyr = MultiscalePyramid::discover(&h, &g, Some("nir"))
        .unwrap()
        .unwrap();
    assert_eq!(pyr.levels.len(), 2);
    assert_eq!(pyr.levels[0].group_path, "pyr/fine");
    assert_eq!(pyr.levels[0].variable, "nir");
    assert_eq!(pyr.levels[0].store_prefix, "pyr/fine/nir");
    assert_eq!((pyr.levels[0].width, pyr.levels[0].height), (200, 200));
    assert_eq!(pyr.levels[0].downsample_factor, 1.0);

    assert_eq!(pyr.levels[1].group_path, "pyr/coarse");
    assert_eq!(pyr.levels[1].store_prefix, "pyr/coarse/nir");
    assert_eq!((pyr.levels[1].width, pyr.levels[1].height), (50, 100));
    // fx = 200/50 = 4.0, fy = 200/100 = 2.0 -> max = 4.0
    assert_eq!(pyr.levels[1].downsample_factor, 4.0);
    assert_eq!(pyr.max_downsample_factor(), 4.0);
}

#[tokio::test]
async fn discover_returns_none_when_no_multiscales_or_fewer_than_two_levels() {
    let store = ZarrFixtureBuilder::v3()
        .consolidated(true)
        .group("plain", serde_json::json!({}))
        .group(
            "single",
            serde_json::json!({"multiscales": {"layout": [{"asset": "0"}]}}),
        )
        .group("single/0", serde_json::json!({}))
        .array_meta(
            "single/0/b",
            &[64, 64],
            &[64, 64],
            "float32",
            &["y", "x"],
            serde_json::json!("NaN"),
            serde_json::json!({}),
        )
        .build_memory();
    let h = ZarrHierarchy::open(&store).await.unwrap();

    assert!(
        MultiscalePyramid::discover(&h, &h.group(Some("plain")).unwrap(), None)
            .unwrap()
            .is_none()
    );
    assert!(
        MultiscalePyramid::discover(&h, &h.group(Some("single")).unwrap(), None)
            .unwrap()
            .is_none()
    );
}

#[test]
fn select_for_downsample_handles_tolerance_and_non_finite_inputs() {
    let mk = |path: &str, f: f64| MultiscaleLevel {
        group_path: path.into(),
        variable: "b".into(),
        store_prefix: format!("{path}/b"),
        width: (512.0 / f) as u64,
        height: (512.0 / f) as u64,
        downsample_factor: f,
        transform: None,
    };
    let pyr = MultiscalePyramid {
        levels: vec![mk("0", 1.0), mk("1", 2.0), mk("2", 4.0)],
    };

    // Non-finite or <= 1.0 always picks finest level 0
    for req in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -2.0, 0.0, 1.0] {
        assert_eq!(pyr.select_for_downsample(req).group_path, "0", "req={req}");
    }

    // 5% tolerance around 2.0: 1.90 * 1.05 = 1.995 < 2.0 -> "0"; 1.91 * 1.05 = 2.0055 >= 2.0 -> "1"
    assert_eq!(pyr.select_for_downsample(1.90).group_path, "0");
    assert_eq!(pyr.select_for_downsample(1.91).group_path, "1");
    assert_eq!(pyr.select_for_downsample(3.80).group_path, "1");
    assert_eq!(pyr.select_for_downsample(3.81).group_path, "2");
    assert_eq!(pyr.select_for_downsample(100.0).group_path, "2");

    let empty = MultiscalePyramid { levels: Vec::new() };
    assert_eq!(empty.max_downsample_factor(), 1.0);
}

#[tokio::test]
async fn discovers_ome_ngff_04_v2_direct_arrays_and_transforms() {
    // Exact reproducer from #1881: OME-NGFF 0.4 / Zarr v2 with direct 0 (4x4) and 1 (2x2) arrays.
    let store = ZarrFixtureBuilder::v2()
        .group_attrs(serde_json::json!({
            "multiscales": [{
                "version": "0.4",
                "axes": [{"name": "y", "type": "space"}, {"name": "x", "type": "space"}],
                "datasets": [
                    {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1, 1]}]},
                    {"path": "1", "coordinateTransformations": [
                        {"type": "scale", "scale": [2, 2]},
                        {"type": "translation", "translation": [0.5, 0.5]}
                    ]}
                ]
            }]
        }))
        .array_meta("0", &[4, 4], &[4, 4], "<u2", &["y", "x"], serde_json::json!(0), serde_json::json!({}))
        .array_meta("1", &[2, 2], &[2, 2], "<u2", &["y", "x"], serde_json::json!(0), serde_json::json!({}))
        .build_memory();

    let h = ZarrHierarchy::open(&store).await.unwrap();
    let g = h.group(None).unwrap();
    assert_eq!(g.data_variables(), vec!["0", "1"]);

    let pyr = MultiscalePyramid::discover(&h, &g, None)
        .unwrap()
        .expect("OME-NGFF 0.4 direct arrays must be discovered");
    assert_eq!(pyr.levels.len(), 2);

    assert_eq!(pyr.levels[0].group_path, "");
    assert_eq!(pyr.levels[0].variable, "0");
    assert_eq!(pyr.levels[0].store_prefix, "0");
    assert_eq!((pyr.levels[0].width, pyr.levels[0].height), (4, 4));
    assert_eq!(pyr.levels[0].downsample_factor, 1.0);
    assert_eq!(
        pyr.levels[0].transform,
        Some(MultiscaleTransform {
            scale: Some(vec![1.0, 1.0]),
            translation: None,
        })
    );

    assert_eq!(pyr.levels[1].group_path, "");
    assert_eq!(pyr.levels[1].variable, "1");
    assert_eq!(pyr.levels[1].store_prefix, "1");
    assert_eq!((pyr.levels[1].width, pyr.levels[1].height), (2, 2));
    assert_eq!(pyr.levels[1].downsample_factor, 2.0);
    assert_eq!(
        pyr.levels[1].transform,
        Some(MultiscaleTransform {
            scale: Some(vec![2.0, 2.0]),
            translation: Some(vec![0.5, 0.5]),
        })
    );

    assert_eq!(pyr.select_for_downsample(1.0).store_prefix, "0");
    assert_eq!(pyr.select_for_downsample(2.0).store_prefix, "1");
    assert_eq!(pyr.max_downsample_factor(), 2.0);

    // Requesting one of the pyramid's arrays succeeds; requesting an unrelated variable returns None.
    assert!(
        MultiscalePyramid::discover(&h, &g, Some("0"))
            .unwrap()
            .is_some()
    );
    assert!(
        MultiscalePyramid::discover(&h, &g, Some("other"))
            .unwrap()
            .is_none()
    );
}

#[tokio::test]
async fn discovers_ome_ngff_05_v3_direct_arrays_and_transforms() {
    // Exact reproducer from #1881: OME-NGFF 0.5 / Zarr v3 with `attributes.ome.multiscales`
    // and direct 0 (4x4) and 1 (2x2) arrays.
    let store = ZarrFixtureBuilder::v3()
        .group_attrs(serde_json::json!({
            "ome": {
                "version": "0.5",
                "multiscales": [{
                    "axes": [{"name": "y", "type": "space"}, {"name": "x", "type": "space"}],
                    "datasets": [
                        {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1, 1]}]},
                        {"path": "1", "coordinateTransformations": [{"type": "scale", "scale": [2, 2]}]}
                    ]
                }]
            }
        }))
        .array_meta("0", &[4, 4], &[4, 4], "uint16", &["y", "x"], serde_json::json!(0), serde_json::json!({}))
        .array_meta("1", &[2, 2], &[2, 2], "uint16", &["y", "x"], serde_json::json!(0), serde_json::json!({}))
        .build_memory();

    let h = ZarrHierarchy::open(&store).await.unwrap();
    let g = h.group(None).unwrap();
    assert_eq!(g.data_variables(), vec!["0", "1"]);

    let pyr = MultiscalePyramid::discover(&h, &g, None)
        .unwrap()
        .expect("OME-NGFF 0.5 direct arrays must be discovered");
    assert_eq!(pyr.levels.len(), 2);

    assert_eq!(pyr.levels[0].group_path, "");
    assert_eq!(pyr.levels[0].variable, "0");
    assert_eq!(pyr.levels[0].store_prefix, "0");
    assert_eq!((pyr.levels[0].width, pyr.levels[0].height), (4, 4));
    assert_eq!(pyr.levels[0].downsample_factor, 1.0);
    assert_eq!(
        pyr.levels[0].transform,
        Some(MultiscaleTransform {
            scale: Some(vec![1.0, 1.0]),
            translation: None,
        })
    );

    assert_eq!(pyr.levels[1].group_path, "");
    assert_eq!(pyr.levels[1].variable, "1");
    assert_eq!(pyr.levels[1].store_prefix, "1");
    assert_eq!((pyr.levels[1].width, pyr.levels[1].height), (2, 2));
    assert_eq!(pyr.levels[1].downsample_factor, 2.0);
    assert_eq!(
        pyr.levels[1].transform,
        Some(MultiscaleTransform {
            scale: Some(vec![2.0, 2.0]),
            translation: None,
        })
    );

    assert_eq!(pyr.select_for_downsample(1.0).store_prefix, "0");
    assert_eq!(pyr.select_for_downsample(2.0).store_prefix, "1");
    assert_eq!(pyr.max_downsample_factor(), 2.0);
}

#[tokio::test]
async fn rejects_wrong_rank_and_negative_scales_and_composes_multiscale_transforms() {
    // 1. Wrong-rank ([8, 8, 99] on 2D) and negative ([-8, -8]) scales must be ignored so
    //    downsample_factor falls back cleanly to shape ratio (4/2 = 2.0, 4/1 = 4.0).
    let store = ZarrFixtureBuilder::v3()
        .group_attrs(serde_json::json!({
            "ome": {
                "version": "0.5",
                "multiscales": [{
                    "datasets": [
                        {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1, 1]}]},
                        {"path": "1", "coordinateTransformations": [{"type": "scale", "scale": [8, 8, 99]}]},
                        {"path": "2", "coordinateTransformations": [{"type": "scale", "scale": [-8, -8]}]}
                    ]
                }]
            }
        }))
        .array_meta("0", &[4, 4], &[4, 4], "uint16", &["y", "x"], serde_json::json!(0), serde_json::json!({}))
        .array_meta("1", &[2, 2], &[2, 2], "uint16", &["y", "x"], serde_json::json!(0), serde_json::json!({}))
        .array_meta("2", &[1, 1], &[1, 1], "uint16", &["y", "x"], serde_json::json!(0), serde_json::json!({}))
        .build_memory();

    let h = ZarrHierarchy::open(&store).await.unwrap();
    let g = h.group(None).unwrap();
    let pyr = MultiscalePyramid::discover(&h, &g, None).unwrap().unwrap();
    assert_eq!(pyr.levels.len(), 3);
    assert_eq!(pyr.levels[1].store_prefix, "1");
    assert!(pyr.levels[1].transform.is_none());
    assert_eq!(pyr.levels[1].downsample_factor, 2.0);
    assert_eq!(pyr.levels[2].store_prefix, "2");
    assert!(pyr.levels[2].transform.is_none());
    assert_eq!(pyr.levels[2].downsample_factor, 4.0);

    // 2. Top-level multiscale coordinateTransformations compose after dataset transforms.
    let comp_store = ZarrFixtureBuilder::v3()
        .group_attrs(serde_json::json!({
            "ome": {
                "version": "0.5",
                "multiscales": [{
                    "coordinateTransformations": [
                        {"type": "scale", "scale": [10, 10]},
                        {"type": "translation", "translation": [5, 5]}
                    ],
                    "datasets": [
                        {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1, 1]}]},
                        {"path": "1", "coordinateTransformations": [
                            {"type": "scale", "scale": [2, 2]},
                            {"type": "translation", "translation": [1, 1]}
                        ]}
                    ]
                }]
            }
        }))
        .array_meta("0", &[4, 4], &[4, 4], "uint16", &["y", "x"], serde_json::json!(0), serde_json::json!({}))
        .array_meta("1", &[2, 2], &[2, 2], "uint16", &["y", "x"], serde_json::json!(0), serde_json::json!({}))
        .build_memory();

    let ch = ZarrHierarchy::open(&comp_store).await.unwrap();
    let cg = ch.group(None).unwrap();
    let cpyr = MultiscalePyramid::discover(&ch, &cg, None)
        .unwrap()
        .unwrap();
    assert_eq!(
        cpyr.levels[0].transform,
        Some(MultiscaleTransform {
            scale: Some(vec![10.0, 10.0]),
            translation: Some(vec![5.0, 5.0]),
        })
    );
    assert_eq!(
        cpyr.levels[1].transform,
        Some(MultiscaleTransform {
            scale: Some(vec![20.0, 20.0]),
            translation: Some(vec![15.0, 15.0]),
        })
    );
    assert_eq!(cpyr.levels[1].downsample_factor, 2.0);
}

fn extract_dataset_paths(ms_val: &Value) -> Vec<String> {
    extract_dataset_entries(ms_val)
        .0
        .into_iter()
        .map(|e| e.path)
        .collect()
}
