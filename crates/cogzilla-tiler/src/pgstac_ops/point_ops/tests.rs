use super::*;

fn spec(name: &str, indexes: Option<Vec<u16>>, expression: Option<&str>) -> AssetSpec {
    AssetSpec {
        name: name.into(),
        indexes,
        expression: expression.map(str::to_string),
    }
}

#[test]
fn point_expression_evaluates_arithmetic_multi_output_nulls_and_errors() {
    let descs = vec!["red_b1".to_string(), "nir_b1".to_string()];

    // Single expression (NDVI)
    let (vals, names, out_descs) =
        point_expression("(b2-b1)/(b2+b1)", &[json!(10.0), json!(30.0)], &descs).unwrap();
    assert_eq!(names, vec!["b1"]);
    assert_eq!(out_descs.len(), 1);
    assert!((vals[0].as_f64().unwrap() - 0.5).abs() < 1e-9);

    // Multi-output expression
    let (vals, names, out_descs) =
        point_expression("b1*2;b2+5", &[json!(10.0), json!(30.0)], &descs).unwrap();
    assert_eq!(names, vec!["b1", "b2"]);
    assert_eq!(out_descs.len(), 2);
    assert!((vals[0].as_f64().unwrap() - 20.0).abs() < 1e-9);
    assert!((vals[1].as_f64().unwrap() - 35.0).abs() < 1e-9);

    // Null input propagates to Value::Null
    let (vals, _, _) = point_expression("b1+b2", &[Value::Null, json!(30.0)], &descs).unwrap();
    assert_eq!(vals, vec![Value::Null]);

    let (vals, _, _) = point_expression("b1;b2", &[Value::Null, json!(30.)], &descs).unwrap();
    assert_eq!(vals, vec![Value::Null, Value::Null]);
    let (vals, _, _) = point_expression("b2;B2", &[Value::Null, json!(30.)], &descs).unwrap();
    assert_eq!(vals, vec![json!(30.), json!(30.)]);
    // Invalid expression returns BadRequest
    let err = point_expression("b1 +* b2", &[json!(1.0), json!(2.0)], &descs).unwrap_err();
    assert!(matches!(err, TilerError::BadRequest(_)));
}

#[test]
fn apply_point_asset_math_handles_noop_errors_and_per_asset_expressions() {
    // No expressions -> leaves doc completely untouched.
    let mut doc = json!({
        "values": [1.0, 2.0],
        "band_names": ["b1", "b2"],
        "band_descriptions": ["red_b1", "nir_b1"],
    });
    let before = doc.clone();
    apply_point_asset_math(
        &mut doc,
        &[spec("red", None, None), spec("nir", None, None)],
        vec![None, None],
        false,
    )
    .unwrap();
    assert_eq!(doc, before);

    // Mismatched lengths -> early Ok(()) no-op.
    let mut mismatch_doc = json!({
        "values": [1.0],
        "band_descriptions": ["red_b1", "red_b2"],
    });
    let mismatch_before = mismatch_doc.clone();
    apply_point_asset_math(
        &mut mismatch_doc,
        &[spec("red", None, Some("b1*2"))],
        vec![None],
        false,
    )
    .expect_err("point response shape mismatch");
    assert_eq!(mismatch_doc, mismatch_before);

    // ":all:" with per-asset expression is rejected.
    let mut all_doc = json!({
        "values": [1.0],
        "band_descriptions": ["red_b1"],
    });
    let err = apply_point_asset_math(
        &mut all_doc,
        &[spec(":all:", None, Some("b1*2"))],
        vec![None],
        false,
    )
    .unwrap_err();
    assert!(matches!(err, TilerError::BadRequest(_)));

    // Unmatched asset name -> BadRequest.
    let mut missing_doc = json!({
        "values": [1.0],
        "band_descriptions": ["other_b1"],
    });
    let err = apply_point_asset_math(
        &mut missing_doc,
        &[spec("red", None, Some("b1*2"))],
        vec![None],
        false,
    )
    .unwrap_err();
    assert!(matches!(err, TilerError::BadRequest(_)));

    // Trailing unmatched bands -> BadRequest.
    let mut extra_doc = json!({
        "values": [1.0, 2.0],
        "band_descriptions": ["red_b1", "extra_b1"],
    });
    let err = apply_point_asset_math(
        &mut extra_doc,
        &[spec("red", None, Some("b1*2"))],
        vec![None],
        false,
    )
    .unwrap_err();
    assert!(matches!(err, TilerError::BadRequest(_)));

    // Happy path: asset 1 has expression (also test NaN/null -> null), asset 2 uses chosen index.
    let mut ok_doc = json!({
        "values": [4.0, Value::Null, 10.0, 20.0],
        "band_names": ["b1", "b2", "b3", "b4"],
        "band_descriptions": ["a_b1", "a_b2", "b_b1", "b_b2"],
    });
    apply_point_asset_math(
        &mut ok_doc,
        &[spec("a", None, Some("b1*3;b1+b2")), spec("b", None, None)],
        vec![None, Some(vec![2])],
        false,
    )
    .unwrap();
    // Both outputs of asset a use its shared mask. Asset b is independent.
    assert_eq!(ok_doc["values"], json!([null, null, 20.0]));
    assert_eq!(ok_doc["band_names"], json!(["b1", "b2", "b3"]));
    assert_eq!(ok_doc["band_descriptions"].as_array().unwrap().len(), 3);
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[tokio::test]
async fn sample_mosaic_points_preserves_order_filters_misses_and_applies_math() {
    use cogzilla_io::MemoryByteStore;
    use cogzilla_tiff::fixture::GeoTiffBuilder;

    let make_cog = |bbox: [f64; 4], fill: f32| -> Vec<u8> {
        GeoTiffBuilder::new(4, 4)
            .bounds(bbox)
            .build_f32_const(&[fill])
    };

    let store = MemoryByteStore::new();
    let u_red = "mem://point_ops_item0_red.tif";
    let u_nir = "mem://point_ops_item0_nir.tif";
    let u_miss = "mem://point_ops_item1_miss.tif";
    let u_nd = "mem://point_ops_item2_nd.tif";
    store.insert(u_red, make_cog([0.0, 0.0, 4.0, 4.0], 5.0));
    store.insert(u_nir, make_cog([0.0, 0.0, 4.0, 4.0], 30.0));
    store.insert(u_miss, make_cog([20.0, 20.0, 24.0, 24.0], 99.0));
    store.insert(u_nd, make_cog([0.0, 0.0, 4.0, 4.0], 7.0));

    let tiler = Arc::new(crate::cog::TilerContext::new(store, 4 * 1024 * 1024));

    // Non-finite longitude short-circuits to empty vec.
    let empty = sample_mosaic_points(
        Arc::clone(&tiler),
        vec![(
            "item0".into(),
            vec![(spec("red", None, None), u_red.into())],
        )],
        f64::NAN,
        2.0,
        false,
        None,
        false,
        None,
        2,
    )
    .await
    .unwrap();
    assert!(empty.is_empty());

    // Multi-item concurrent sampling with per-asset expression + request expression.
    // Item 0: red=5 -> red|b1*2 = 10, nir=30 -> (30-10)/(30+10) = 0.5
    // Item 1: outside bbox -> filtered out
    // Item 2: red=7, nir=7 -> with nodata=Some(7.0), both become Null -> Null
    let jobs = vec![
        (
            "item0".into(),
            vec![
                (spec("red", None, Some("b1*2")), u_red.into()),
                (spec("nir", None, None), u_nir.into()),
            ],
        ),
        (
            "item1_outside".into(),
            vec![(spec("red", None, None), u_miss.into())],
        ),
        (
            "item2_nodata".into(),
            vec![
                (spec("red", None, None), u_nd.into()),
                (spec("nir", None, None), u_nd.into()),
            ],
        ),
    ];
    let results = sample_mosaic_points(
        Arc::clone(&tiler),
        jobs,
        2.0,
        2.0,
        false,
        Some("(b2-b1)/(b2+b1)".into()),
        false,
        Some(7.0),
        2,
    )
    .await
    .unwrap();

    assert_eq!(results.len(), 2);
    assert_eq!(results[0]["name"], json!("item0"));
    assert_eq!(results[0]["band_names"], json!(["b1"]));
    assert!((results[0]["values"][0].as_f64().unwrap() - 0.5).abs() < 1e-6);

    assert_eq!(results[1]["name"], json!("item2_nodata"));
    assert_eq!(results[1]["values"], json!([Value::Null]));
}
