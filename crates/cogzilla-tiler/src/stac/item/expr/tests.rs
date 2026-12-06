use super::*;
use crate::stac::item::stac_item_from_json;

#[test]
fn single_epoch_rewrite_is_case_insensitive() {
    let names = vec!["red".to_string(), "nir".to_string()];
    assert_eq!(
        rewrite_stac_expr("(NIR - Red) / (nir + RED)", &names).unwrap(),
        "(b2 - b1) / (b2 + b1)"
    );
    assert_eq!(
        rewrite_stac_expr("RED_B1 + Red_b1 + red_B1", &names).unwrap(),
        "b1 + b1 + b1"
    );
    // Single multi-band asset supports `_bK` and `_BK` case-insensitively.
    let single = vec!["visual".to_string()];
    assert_eq!(
        rewrite_stac_expr("VISUAL_B1;Visual_b2;visual_B3", &single).unwrap(),
        "b1;b2;b3"
    );
}

#[test]
fn select_stac_asset_names_is_case_insensitive_and_deduplicates() {
    let item = stac_item_from_json(
        &serde_json::json!({
            "type": "Feature",
            "id": "test-item",
            "bbox": [0.0, 0.0, 1.0, 1.0],
            "assets": {
                "red": { "href": "https://example.com/red.tif", "type": "image/tiff; application=geotiff" },
                "nir": { "href": "https://example.com/nir.tif", "type": "image/tiff; application=geotiff" },
                "max": { "href": "https://example.com/max.tif", "type": "image/tiff; application=geotiff" }
            }
        }),
        "https://example.com/item.json",
    );

    let selected =
        select_stac_asset_names(&item, &[], Some("max(NIR, Red) - RED + nir_B1")).unwrap();
    // `max(...)` is a function call, not the `max` asset; `Red`/`RED` and `NIR`/`nir_B1`
    // deduplicate to canonical asset keys.
    assert_eq!(selected, vec!["nir".to_string(), "red".to_string()]);
}

#[test]
fn exact_case_match_wins_when_both_cases_exist() {
    let names = vec!["red".to_string(), "RED".to_string()];
    assert_eq!(rewrite_stac_expr("RED - red", &names).unwrap(), "b2 - b1");
}
