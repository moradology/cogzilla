//! Native `Arc<S>` type aliases for [`StacRasterAsset`] and [`ResolvedAssets`].

use std::sync::Arc;

pub use crate::stac::assets::AssetCrsAndBounds;
use crate::stac::assets::{ResolvedAssets, StacRasterAsset};

/// Format-polymorphic raster handle (`Cog` or `Zarr`) shared across `/stac/*` routes.
pub type NativeStacAsset<S = cogzilla_io::CogStore> = StacRasterAsset<Arc<S>>;

/// Result of opening requested STAC assets: pure-COG preserves the zero-overhead fast path,
/// while Zarr or mixed COG+Zarr items share the format-polymorphic plane/sampling pipeline.
pub type NativeResolvedAssets<S = cogzilla_io::CogStore> = ResolvedAssets<Arc<S>>;
