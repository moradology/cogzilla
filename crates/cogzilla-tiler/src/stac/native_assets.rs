//! Bounded STAC item caching ([`BoundedStacCache`]) and native `Arc<S>` type aliases
//! for [`StacRasterAsset`] and [`ResolvedAssets`].

use std::sync::Arc;

use cogzilla_io::ByteStore;

use crate::error::TilerError;
pub use crate::stac::assets::AssetCrsAndBounds;
use crate::stac::assets::{ResolvedAssets, StacRasterAsset};
use crate::stac::item::{BoundedStacCache, StacItem, load_stac_item_with_cache};

/// Format-polymorphic raster handle (`Cog` or `Zarr`) shared across `/stac/*` routes.
pub type NativeStacAsset<S = cogzilla_io::CogStore> = StacRasterAsset<Arc<S>>;

/// Result of opening requested STAC assets: pure-COG preserves the zero-overhead fast path,
/// while Zarr or mixed COG+Zarr items share the format-polymorphic plane/sampling pipeline.
pub type NativeResolvedAssets<S = cogzilla_io::CogStore> = ResolvedAssets<Arc<S>>;

/// Load (or fetch from bounded LRU cache) a STAC Item JSON from local disk, HTTP(S), S3, GCS, or Azure,
/// revalidating local files on `stat` change and remote items after the 60 s catalog TTL.
pub async fn load_stac_item_cached<S: ByteStore>(
    cache: &BoundedStacCache,
    store: &S,
    uri: &str,
) -> Result<Arc<StacItem>, TilerError> {
    load_stac_item_with_cache(cache, store, uri).await
}


#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn load_stac_item_cached_evicts_lru_without_clearing_warm_entries() {
        let cache = BoundedStacCache::new(4);
        let store = cogzilla_io::MemoryByteStore::new();
        for i in 0..5 {
            let uri = format!("https://example.com/native/{i}.json");
            let doc = serde_json::json!({ "type": "Feature", "id": format!("native-{i}"), "assets": {} });
            store.insert(&uri, doc.to_string().into_bytes());
        }

        for i in 0..4 {
            let uri = format!("https://example.com/native/{i}.json");
            let item = load_stac_item_cached(&cache, &store, &uri).await.unwrap();
            assert_eq!(item.id, format!("native-{i}"));
        }
        assert_eq!(cache.len(), 4);

        // Refresh entry 0 so entry 1 becomes LRU.
        let hit0 = load_stac_item_cached(&cache, &store, "https://example.com/native/0.json")
            .await
            .unwrap();
        assert_eq!(hit0.id, "native-0");

        // Loading the 5th entry must evict only entry 1.
        let item4 = load_stac_item_cached(&cache, &store, "https://example.com/native/4.json")
            .await
            .unwrap();
        assert_eq!(item4.id, "native-4");
        assert_eq!(cache.len(), 4);
        assert!(cache.contains_key("https://example.com/native/0.json"));
        assert!(!cache.contains_key("https://example.com/native/1.json"));
        assert!(cache.contains_key("https://example.com/native/2.json"));
        assert!(cache.contains_key("https://example.com/native/3.json"));
        assert!(cache.contains_key("https://example.com/native/4.json"));
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[tokio::test]
    async fn load_stac_item_cached_revalidates_local_file_on_inplace_modification() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "cogzilla-stac-native-reval-{}-{nanos}.json",
            std::process::id()
        ));
        let uri = path.to_str().unwrap();

        let v1 = serde_json::json!({
            "type": "Feature",
            "id": "native-v1",
            "assets": {
                "visual": { "href": "old.tif", "type": "image/tiff; application=geotiff" }
            }
        });
        std::fs::write(&path, v1.to_string()).unwrap();

        let cache = BoundedStacCache::new(16);
        let store = cogzilla_io::CogStore::new(1024 * 1024);

        let item1 = load_stac_item_cached(&cache, &store, uri).await.unwrap();
        assert_eq!(item1.id, "native-v1");
        assert!(item1.asset_href("visual").unwrap().ends_with("old.tif"));
        assert!(cache.has_validator(uri), "cached STAC item must retain a freshness validator");

        let v2 = serde_json::json!({
            "type": "Feature",
            "id": "native-v2-edited",
            "assets": {
                "visual": { "href": "new_updated.tif", "type": "image/tiff; application=geotiff" }
            }
        });
        std::fs::write(&path, v2.to_string()).unwrap();

        let item2 = load_stac_item_cached(&cache, &store, uri).await.unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(item2.id, "native-v2-edited");
        assert!(item2.asset_href("visual").unwrap().ends_with("new_updated.tif"));
    }
}
