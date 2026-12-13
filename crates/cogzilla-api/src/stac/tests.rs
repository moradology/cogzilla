use super::*;
use crate::http::query::AssetEntry;

fn sample_stac_item(id: &str) -> Arc<StacItem> {
    let json = serde_json::json!({
        "type": "Feature",
        "stac_version": "1.0.0",
        "id": id,
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]]]
        },
        "bbox": [0.0, 0.0, 1.0, 1.0],
        "properties": { "datetime": "2024-06-01T00:00:00Z" },
        "links": [],
        "assets": {
            "red": { "href": "https://example.com/red.tif", "type": "image/tiff; application=geotiff; profile=cloud-optimized" },
            "nir": { "href": "https://example.com/nir.tif", "type": "image/tiff; application=geotiff; profile=cloud-optimized" }
        }
    });
    Arc::new(stac_item_from_json(&json, "https://example.com/item.json"))
}

#[test]
fn stac_source_from_urls_enforces_max_epochs_and_accessors() {
    let empty = StacSource::from_urls(vec![]).unwrap();
    assert!(empty.urls().is_empty());
    assert!(!empty.is_multi_epoch());

    let single = StacSource::from_urls(vec!["https://example.com/1.json".into()]).unwrap();
    assert_eq!(single.urls(), &["https://example.com/1.json"]);
    assert!(!single.is_multi_epoch());

    let multi = StacSource::from_urls(vec![
        "https://example.com/1.json".into(),
        "https://example.com/2.json".into(),
    ])
    .unwrap();
    assert!(multi.is_multi_epoch());
    assert_eq!(multi.urls().len(), 2);

    let at_cap: Vec<String> = (0..MAX_STAC_EPOCHS)
        .map(|i| format!("https://example.com/{i}.json"))
        .collect();
    assert!(StacSource::from_urls(at_cap).is_ok());

    let over_cap: Vec<String> = (0..=MAX_STAC_EPOCHS)
        .map(|i| format!("https://example.com/{i}.json"))
        .collect();
    let err = StacSource::from_urls(over_cap).unwrap_err();
    assert!(matches!(err, TilerError::BadRequest(ref s) if s.contains("too many STAC ?url=")));

    let item_src = StacSource::Item(sample_stac_item("item-1"));
    assert!(item_src.urls().is_empty());
    assert!(!item_src.is_multi_epoch());
}

#[tokio::test]
async fn stac_source_load_and_load_epochs_handle_in_memory_and_error_cases() {
    let engine = TileEngine::new(1024 * 1024);

    let item = sample_stac_item("in-mem-1");
    let loaded = StacSource::Item(Arc::clone(&item))
        .load(&engine)
        .await
        .unwrap();
    assert_eq!(loaded.id, "in-mem-1");

    let epochs = StacSource::Item(Arc::clone(&item))
        .load_epochs(&engine)
        .await
        .unwrap();
    assert_eq!(epochs.len(), 1);
    assert_eq!(epochs[0].id, "in-mem-1");

    let err_empty = StacSource::Urls(vec![]).load(&engine).await.unwrap_err();
    assert!(matches!(err_empty, TilerError::BadRequest(ref s) if s.contains("missing ?url=")));

    let err_multi = StacSource::Urls(vec!["a.json".into(), "b.json".into()])
        .load(&engine)
        .await
        .unwrap_err();
    assert!(
        matches!(err_multi, TilerError::BadRequest(ref s) if s.contains("requires a single STAC ?url="))
    );
}

#[test]
fn stac_zarr_open_opts_defaults() {
    let opts = StacZarrOpenOpts::default();
    assert!(opts.top_variable.is_none());
    assert!(opts.top_group.is_none());
    assert!(opts.top_sel.is_empty());
    assert!(opts.decode_times);
    assert!(opts.nodata.is_none());
    assert!(!opts.require_pinned);
}

#[test]
fn plan_multi_epoch_stac_builds_plan_for_two_epochs() {
    let items = vec![sample_stac_item("epoch-1"), sample_stac_item("epoch-2")];
    let entries = vec![AssetEntry {
        name: "red".into(),
        ..Default::default()
    }];
    let plan = plan_multi_epoch_stac(&items, &entries, &[], Some("t2_red - t1_red"), &[]).unwrap();
    assert_eq!(plan.selections.len(), 2);

    // Unqualified asset name in multi-epoch expression must fail.
    let err = plan_multi_epoch_stac(&items, &entries, &[], Some("red - nir"), &[]).unwrap_err();
    assert!(matches!(err, TilerError::BadRequest(ref s) if s.contains("epoch prefix")));
}

#[test]
fn list_and_get_tms_json_expose_web_mercator_and_reject_unknown() {
    let list = list_tms_json("https://tiles.example.com");
    let sets = list["tileMatrixSets"]
        .as_array()
        .expect("tileMatrixSets array");
    assert!(sets.iter().any(|s| s["id"] == "WebMercatorQuad"));

    let wmq = get_tms_json("WebMercatorQuad").unwrap();
    assert_eq!(wmq["id"], "WebMercatorQuad");

    assert!(get_tms_json("NonExistentTmsId").is_err());
}
