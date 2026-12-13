use super::*;
use crate::MemoryStore;

fn array_json(shape: &[u64], dims: &[&str], extra_attrs: serde_json::Value) -> serde_json::Value {
    let mut attrs = extra_attrs.as_object().cloned().unwrap_or_default();
    let _ = &mut attrs;
    serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": shape,
        "data_type": "float32",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": shape}},
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "fill_value": "NaN",
        "dimension_names": dims,
        "attributes": attrs,
    })
}

#[tokio::test]
async fn selects_variables_refuses_ranks_and_extracts_valid_range() {
    let store = crate::fixture::ZarrFixtureBuilder::v3()
        .consolidated(true)
        .array_meta(
            "y",
            &[8],
            &[8],
            "float32",
            &["y"],
            serde_json::json!("NaN"),
            serde_json::json!({}),
        )
        .array_meta(
            "x",
            &[8],
            &[8],
            "float32",
            &["x"],
            serde_json::json!("NaN"),
            serde_json::json!({}),
        )
        .array_meta(
            "a2d",
            &[8, 8],
            &[8, 8],
            "float32",
            &["y", "x"],
            serde_json::json!("NaN"),
            serde_json::json!({"valid_range": [0.0, 100.0]}),
        )
        .array_meta(
            "b3d",
            &[8, 8, 3],
            &[8, 8, 3],
            "float32",
            &["y", "x", "band"],
            serde_json::json!("NaN"),
            serde_json::json!({}),
        )
        .array_meta(
            "c4d",
            &[2, 2, 8, 8],
            &[2, 2, 8, 8],
            "float32",
            &["e", "t", "y", "x"],
            serde_json::json!("NaN"),
            serde_json::json!({}),
        )
        .build_memory();
    let h = ZarrHierarchy::open(&store).await.unwrap();

    // Ambiguous when omitted and >1 data variable exists
    let amb = select_variable(&h, None, None).unwrap_err();
    assert!(matches!(&amb, ZarrError::AmbiguousVariable { available } if available.len() == 3));

    // Missing variable lists available ones
    let miss = select_variable(&h, None, Some("nope")).unwrap_err();
    assert!(
        matches!(&miss, ZarrError::VariableNotFound { requested, available } if requested == "nope" && available.contains(&"a2d".to_string()))
    );

    // 2-D variable carries valid_min/valid_max out of valid_range
    let s2 = select_variable(&h, None, Some("a2d")).unwrap();
    assert!(s2.dims.is_canonical());
    assert_eq!((s2.valid_min, s2.valid_max), (Some(0.0), Some(100.0)));

    // 3-D variable with (y, x, band) identifies extra_axis = 2
    let s3 = select_variable(&h, None, Some("b3d")).unwrap();
    assert!(!s3.dims.is_canonical());
    assert_eq!(s3.dims.y_axis, 0);
    assert_eq!(s3.dims.x_axis, 1);
    assert_eq!(s3.dims.extra_axis(), Some(2));
    assert_eq!(s3.dims.extra_name(), Some("band"));

    // 4-D variable [e, t, y, x] succeeds and preserves both non-spatial axes in order
    let s4 = select_variable(&h, None, Some("c4d")).unwrap();
    assert!(s4.dims.is_canonical());
    assert_eq!((s4.dims.y_axis, s4.dims.x_axis), (2, 3));
    assert_eq!(s4.dims.extra_axis(), None);
    assert_eq!(s4.dims.non_spatial.len(), 2);
    assert_eq!(s4.dims.non_spatial[0].name.as_deref(), Some("e"));
    assert_eq!(s4.dims.non_spatial[1].name.as_deref(), Some("t"));

    // 1-D coordinate array explicitly requested as data variable fails with UnsupportedRank(1)
    let err1 = select_variable(&h, None, Some("y")).unwrap_err();
    assert!(matches!(err1, ZarrError::UnsupportedRank(1)));
}

#[tokio::test]
async fn arrange_dims_recognizes_aliases_transposed_and_unnamed_axes() {
    let mut store = MemoryStore::new();
    let root = serde_json::json!({
        "zarr_format": 3,
        "node_type": "group",
        "attributes": {},
        "consolidated_metadata": {
            "kind": "inline",
            "metadata": {
                "transposed": array_json(&[10, 20], &["longitude", "latitude"], serde_json::json!({})),
                "upper": array_json(&[3, 12, 16], &["time", "LAT", "LON"], serde_json::json!({})),
                "unnamed": {
                    "zarr_format": 3,
                    "node_type": "array",
                    "shape": [4, 8, 12],
                    "data_type": "float32",
                    "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4, 8, 12]}},
                    "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                    "fill_value": "NaN",
                    "attributes": {}
                },
                "partial_named": array_json(&[4, 8, 12], &["y", "a", "b"], serde_json::json!({})),
                "scalar0d": {
                    "zarr_format": 3,
                    "node_type": "array",
                    "shape": [],
                    "data_type": "float32",
                    "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": []}},
                    "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                    "fill_value": 0.0,
                    "attributes": {}
                }
            }
        }
    });
    store.insert("zarr.json", serde_json::to_vec(&root).unwrap());
    let h = ZarrHierarchy::open(&store).await.unwrap();
    let g = h.group(None).unwrap();

    // Transposed (longitude, latitude) -> y_axis = 1, x_axis = 0
    let tr = arrange_dims(g.array("transposed").unwrap()).unwrap();
    assert!(!tr.is_canonical());
    assert_eq!((tr.y_axis, tr.x_axis), (1, 0));
    assert_eq!(tr.y_name.as_deref(), Some("latitude"));
    assert_eq!(tr.x_name.as_deref(), Some("longitude"));
    assert!(tr.non_spatial.is_empty());
    assert_eq!(tr.extra_axis(), None);
    assert_eq!(tr.extra_name(), None);

    // Uppercase LAT/LON in canonical position
    let up = arrange_dims(g.array("upper").unwrap()).unwrap();
    assert!(up.is_canonical());
    assert_eq!((up.y_axis, up.x_axis), (1, 2));
    assert_eq!(up.extra_axis(), Some(0));
    assert_eq!(up.extra_name(), Some("time"));

    // Unnamed falls back to (rank - 2, rank - 1)
    let un = arrange_dims(g.array("unnamed").unwrap()).unwrap();
    assert!(un.is_canonical());
    assert_eq!((un.y_axis, un.x_axis), (1, 2));
    assert_eq!(un.extra_axis(), Some(0));
    assert_eq!(un.extra_name(), None);

    // Only y named (no x) falls back to (rank - 2, rank - 1)
    let pn = arrange_dims(g.array("partial_named").unwrap()).unwrap();
    assert!(pn.is_canonical());
    assert_eq!((pn.y_axis, pn.x_axis), (1, 2));

    // 0-D scalar refused with UnsupportedRank(0)
    assert!(matches!(
        arrange_dims(g.array("scalar0d").unwrap()),
        Err(ZarrError::UnsupportedRank(0))
    ));
}

#[tokio::test]
async fn select_variable_handles_root_array_auto_select_and_multi_variable() {
    // 1. Bare root array
    let mut root_store = MemoryStore::new();
    root_store.insert(
        "zarr.json",
        serde_json::to_vec(&array_json(&[4, 6], &["y", "x"], serde_json::json!({}))).unwrap(),
    );
    let h_root = ZarrHierarchy::open(&root_store).await.unwrap();
    let sel = select_variable(&h_root, None, None).unwrap();
    assert_eq!(sel.name, "");
    assert_eq!(sel.store_prefix, "");
    assert_eq!(sel.meta.shape, vec![4, 6]);

    let sel_empty = select_variable(&h_root, Some("/"), Some("")).unwrap();
    assert_eq!(sel_empty.name, "");

    let err_named = select_variable(&h_root, None, Some("other")).unwrap_err();
    assert!(
        matches!(err_named, ZarrError::VariableNotFound { ref requested, .. } if requested == "other")
    );

    // 2. Single-variable auto-select and multi-variable select_variables in a subgroup
    let group_store = crate::fixture::ZarrFixtureBuilder::v3()
        .consolidated(true)
        .group("solo", serde_json::json!({}))
        .array_meta(
            "solo/y",
            &[4],
            &[4],
            "float32",
            &["y"],
            serde_json::json!("NaN"),
            serde_json::json!({}),
        )
        .array_meta(
            "solo/x",
            &[4],
            &[4],
            "float32",
            &["x"],
            serde_json::json!("NaN"),
            serde_json::json!({}),
        )
        .array_meta(
            "solo/temp",
            &[4, 4],
            &[4, 4],
            "float32",
            &["y", "x"],
            serde_json::json!("NaN"),
            serde_json::json!({}),
        )
        .group("multi", serde_json::json!({}))
        .array_meta(
            "multi/r",
            &[4, 4],
            &[4, 4],
            "float32",
            &["y", "x"],
            serde_json::json!("NaN"),
            serde_json::json!({}),
        )
        .array_meta(
            "multi/g",
            &[4, 4],
            &[4, 4],
            "float32",
            &["y", "x"],
            serde_json::json!("NaN"),
            serde_json::json!({}),
        )
        .build_memory();
    let h = ZarrHierarchy::open(&group_store).await.unwrap();

    let auto = select_variable(&h, Some("solo"), None).unwrap();
    assert_eq!(auto.name, "temp");
    assert_eq!(auto.store_prefix, "solo/temp");

    // Whitespace-trimmed variable name
    let trimmed = select_variable(&h, Some("/solo/"), Some("  temp  ")).unwrap();
    assert_eq!(trimmed.name, "temp");

    // select_variables preserves requested order and rejects empty or unknown
    let multi = select_variables(&h, Some("multi"), &["g".into(), "r".into()]).unwrap();
    assert_eq!(multi.len(), 2);
    assert_eq!(multi[0].name, "g");
    assert_eq!(multi[0].store_prefix, "multi/g");
    assert_eq!(multi[1].name, "r");

    assert!(matches!(
        select_variables(&h, Some("multi"), &[]),
        Err(ZarrError::AmbiguousVariable { .. })
    ));
    assert!(matches!(
        select_variables(&h, Some("multi"), &["r".into(), "missing".into()]),
        Err(ZarrError::VariableNotFound { ref requested, .. }) if requested == "missing"
    ));
}

#[tokio::test]
async fn valid_min_max_precedence_and_partial_fallback() {
    let store = crate::fixture::ZarrFixtureBuilder::v3()
        .consolidated(true)
        .array_meta(
            "explicit",
            &[4, 4],
            &[4, 4],
            "float32",
            &["y", "x"],
            serde_json::json!("NaN"),
            serde_json::json!({"valid_min": -10.0, "valid_max": 50.0, "valid_range": [0.0, 100.0]}),
        )
        .array_meta(
            "min_plus_range",
            &[4, 4],
            &[4, 4],
            "float32",
            &["y", "x"],
            serde_json::json!("NaN"),
            serde_json::json!({"valid_min": 5.0, "valid_range": [0.0, 99.0]}),
        )
        .array_meta(
            "max_plus_range",
            &[4, 4],
            &[4, 4],
            "float32",
            &["y", "x"],
            serde_json::json!("NaN"),
            serde_json::json!({"valid_max": 42.0, "valid_range": [-5.0, 99.0]}),
        )
        .array_meta(
            "bad_range",
            &[4, 4],
            &[4, 4],
            "float32",
            &["y", "x"],
            serde_json::json!("NaN"),
            serde_json::json!({"valid_range": [1.0, 2.0, 3.0]}),
        )
        .array_meta(
            "none",
            &[4, 4],
            &[4, 4],
            "float32",
            &["y", "x"],
            serde_json::json!("NaN"),
            serde_json::json!({}),
        )
        .build_memory();
    let h = ZarrHierarchy::open(&store).await.unwrap();
    let g = h.group(None).unwrap();

    assert_eq!(
        valid_min_max(g.array("explicit").unwrap()),
        (Some(-10.0), Some(50.0))
    );
    assert_eq!(
        valid_min_max(g.array("min_plus_range").unwrap()),
        (Some(5.0), Some(99.0))
    );
    assert_eq!(
        valid_min_max(g.array("max_plus_range").unwrap()),
        (Some(-5.0), Some(42.0))
    );
    assert_eq!(valid_min_max(g.array("bad_range").unwrap()), (None, None));
    assert_eq!(valid_min_max(g.array("none").unwrap()), (None, None));
}
