use super::{collection_compiled_search_key, collection_search, collection_search_cache_key};
use serde_json::json;

fn pairs(items: &[(&str, &str)]) -> Vec<(String, String)> {
    items
        .iter()
        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
        .collect()
}

#[test]
fn issue_1196_percent_decoded_delimiters_cannot_collide() {
    let separate = collection_search_cache_key("c", &pairs(&[("ids", "a"), ("bbox", "0,0,1,1")]));
    let smuggled = collection_search_cache_key("c", &pairs(&[("ids", "a&bbox=0,0,1,1")]));
    assert_ne!(separate, smuggled);

    let forged_len_prefix =
        collection_search_cache_key("c", &pairs(&[("ids", "a;4:bbox=7:0,0,1,1;")]));
    assert_ne!(separate, forged_len_prefix);
}

#[test]
fn collection_id_delimiters_and_null_bytes_cannot_collide() {
    let with_params = collection_search_cache_key("c", &pairs(&[("ids", "a")]));
    let pipe_in_id = collection_search_cache_key("c|ids=a", &[]);
    let forged_in_id = collection_search_cache_key("c;3:ids=1:a;", &[]);
    assert_ne!(with_params, pipe_in_id);
    assert_ne!(with_params, forged_in_id);

    let null_in_id = collection_search_cache_key("c\0ids=a", &[]);
    let null_in_param = collection_search_cache_key("c", &pairs(&[("ids", "\0a")]));
    assert_ne!(with_params, null_in_id);
    assert_ne!(null_in_id, null_in_param);
}

#[test]
fn equal_decoded_params_produce_identical_cache_keys() {
    let a = collection_search_cache_key(
        "sentinel-2",
        &pairs(&[("ids", "item-1"), ("bbox", "0,0,1,1"), ("assets", "visual")]),
    );
    let b = collection_search_cache_key(
        "sentinel-2",
        &pairs(&[("bbox", "0,0,1,1"), ("ids", "item-1"), ("bidx", "1")]),
    );
    assert_eq!(a, b);

    // Duplicate narrowing params use last-value-wins, matching `query_value`.
    let dup = collection_search_cache_key(
        "sentinel-2",
        &pairs(&[("ids", "ignored"), ("ids", "item-1"), ("bbox", "0,0,1,1")]),
    );
    assert_eq!(a, dup);

    // Empty value is distinct from an omitted narrowing param.
    let omitted = collection_search_cache_key("sentinel-2", &[]);
    let empty = collection_search_cache_key("sentinel-2", &pairs(&[("ids", "")]));
    assert_ne!(omitted, empty);
}

#[test]
fn issue_1704_compiled_collection_identity_changes_on_bounds_assets_or_render_defaults() {
    let base_col = json!({
        "id": "sentinel-2",
        "extent": { "spatial": { "bbox": [[-10.0, -10.0, 10.0, 10.0]] } },
        "item_assets": { "visual": { "type": "image/tiff" } },
        "renders": {
            "rgb": { "assets": ["visual"], "rescale": [[0, 255]] }
        }
    });
    let changed_bounds = json!({
        "id": "sentinel-2",
        "extent": { "spatial": { "bbox": [[-20.0, -10.0, 20.0, 10.0]] } },
        "item_assets": { "visual": { "type": "image/tiff" } },
        "renders": {
            "rgb": { "assets": ["visual"], "rescale": [[0, 255]] }
        }
    });
    let changed_renders = json!({
        "id": "sentinel-2",
        "extent": { "spatial": { "bbox": [[-10.0, -10.0, 10.0, 10.0]] } },
        "item_assets": { "visual": { "type": "image/tiff" } },
        "renders": {
            "rgb": { "assets": ["visual"], "rescale": [[0, 1000]] }
        }
    });
    let changed_assets = json!({
        "id": "sentinel-2",
        "extent": { "spatial": { "bbox": [[-10.0, -10.0, 10.0, 10.0]] } },
        "item_assets": {
            "visual": { "type": "image/tiff" },
            "nir": { "type": "image/tiff" }
        },
        "renders": {
            "rgb": { "assets": ["visual"], "rescale": [[0, 255]] }
        }
    });

    let p: Vec<(String, String)> = Vec::new();
    let (s_base, m_base) = collection_search("sentinel-2", &base_col, &p).unwrap();
    let (s_bounds, m_bounds) = collection_search("sentinel-2", &changed_bounds, &p).unwrap();
    let (s_renders, m_renders) = collection_search("sentinel-2", &changed_renders, &p).unwrap();
    let (s_assets, m_assets) = collection_search("sentinel-2", &changed_assets, &p).unwrap();

    let k_base = collection_compiled_search_key("sentinel-2", &p, &s_base, &m_base);
    let k_bounds = collection_compiled_search_key("sentinel-2", &p, &s_bounds, &m_bounds);
    let k_renders = collection_compiled_search_key("sentinel-2", &p, &s_renders, &m_renders);
    let k_assets = collection_compiled_search_key("sentinel-2", &p, &s_assets, &m_assets);

    assert_ne!(
        k_base, k_bounds,
        "changing only collection bounds must yield a new compiled key"
    );
    assert_ne!(
        k_base, k_renders,
        "changing only render defaults must yield a new compiled key"
    );
    assert_ne!(
        k_base, k_assets,
        "changing only item_assets must yield a new compiled key"
    );
    assert_ne!(k_bounds, k_renders);
}
