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
mod tests;
