use super::*;
use serde_json::json;

#[test]
fn mosaic_item_assets_to_catalog_scene_resolves_relative_hrefs() {
    let assets: std::collections::BTreeMap<String, Value> = [
        ("red".into(), json!({"href": "B04.tif"})),
        ("nir".into(), json!({"href": "https://example.com/B08.tif"})),
    ]
    .into_iter()
    .collect();
    let scene = mosaic_item_assets_to_catalog_scene(
        "item-1",
        Some("sentinel-2"),
        Some([-122.5, 37.7, -122.3, 37.8]),
        &assets,
        Some("https://stac.example.com/items/scene/item.json"),
    );
    assert_eq!(scene.id.as_deref(), Some("item-1"));
    assert_eq!(scene.collection.as_deref(), Some("sentinel-2"));
    assert_eq!(
        scene.assets.get("red").map(String::as_str),
        Some("https://stac.example.com/items/scene/B04.tif")
    );
    assert_eq!(
        scene.assets.get("nir").map(String::as_str),
        Some("https://example.com/B08.tif")
    );
}

#[test]
fn parse_pixel_selection_with_quality_accepts_canonical_names_and_aliases() {
    assert_eq!(parse_pixel_selection_with_quality(None, None), Ok(None));
    assert_eq!(
        parse_pixel_selection_with_quality(Some("first"), None),
        Ok(None)
    );
    assert_eq!(
        parse_pixel_selection_with_quality(Some("  FIRST  "), None),
        Ok(None)
    );

    let cases = [
        ("highest", Selection::Highest),
        ("lowest", Selection::Lowest),
        ("mean", Selection::Mean),
        ("median", Selection::Median),
        ("stdev", Selection::Stdev),
        ("std", Selection::Stdev),
        ("count", Selection::Count),
        ("lastbandlow", Selection::LastBandLow),
        ("lastbandhigh", Selection::LastBandHigh),
        ("iqr", Selection::Iqr),
        ("medoid", Selection::Medoid),
        ("p1", Selection::Percentile(1)),
        ("p25", Selection::Percentile(25)),
        ("p50", Selection::Median),
        ("p99", Selection::Percentile(99)),
        ("percentile_1", Selection::Percentile(1)),
        ("percentile_25", Selection::Percentile(25)),
        ("percentile_50", Selection::Median),
        ("percentile_99", Selection::Percentile(99)),
        ("  MEAN  ", Selection::Mean),
        ("\tStd\n", Selection::Stdev),
        (" P75 ", Selection::Percentile(75)),
        (" Percentile_10 ", Selection::Percentile(10)),
        ("LASTBANDHIGH", Selection::LastBandHigh),
    ];
    for (raw, expected) in cases {
        assert_eq!(
            parse_pixel_selection_with_quality(Some(raw), None),
            Ok(Some(expected)),
            "input: {raw:?}"
        );
    }
}

#[test]
fn parse_pixel_selection_with_quality_enforces_quality_expr_pairing() {
    for (raw, expected) in [
        ("quality_high", Selection::QualityHigh),
        ("qualityhigh", Selection::QualityHigh),
        ("  QualityHigh  ", Selection::QualityHigh),
        ("quality_low", Selection::QualityLow),
        ("qualitylow", Selection::QualityLow),
        ("  QUALITY_LOW ", Selection::QualityLow),
    ] {
        assert_eq!(
            parse_pixel_selection_with_quality(Some(raw), Some("b1")),
            Ok(Some(expected)),
            "with quality_expr for {raw:?}"
        );
        assert_eq!(
            parse_pixel_selection_with_quality(Some(raw), None),
            Err(PixelSelectionParamError::IncompatibleQualityExpr(format!(
                "pixel_selection={} requires 'quality_expr'",
                expected.name()
            ))),
            "without quality_expr for {raw:?}"
        );
    }

    for (raw, got) in [
        (None, "first"),
        (Some("first"), "first"),
        (Some("MEAN"), "mean"),
    ] {
        assert_eq!(
            parse_pixel_selection_with_quality(raw, Some("b1")),
            Err(PixelSelectionParamError::IncompatibleQualityExpr(format!(
                "quality_expr requires pixel_selection=quality_high or quality_low (got {got})"
            ))),
            "quality_expr rejected for {raw:?}"
        );
    }
}

#[test]
fn parse_pixel_selection_with_quality_rejects_invalid_values() {
    for invalid in [
        "",
        "   ",
        "bogus",
        "p0",
        "p100",
        "p-5",
        "percentile_",
        "percentile_0",
        "percentile_100",
    ] {
        let expected_err = invalid.parse::<Selection>().unwrap_err().to_string();
        assert_eq!(
            parse_pixel_selection_with_quality(Some(invalid), None),
            Err(PixelSelectionParamError::InvalidSelection(expected_err)),
            "invalid input: {invalid:?}"
        );
    }
}
