//! Single-item ([`StacReader`]) and 2..=4-epoch ([`StacMultiEpochReader`]) STAC dataset
//! readers with format-polymorphic COG + Zarr asset composition (#856).

#[cfg(feature = "zarr")]
pub use crate::zarr::ZarrByteStore;

#[cfg(not(feature = "zarr"))]
pub trait ZarrByteStore: cogzilla_io::ByteStore {}

#[cfg(not(feature = "zarr"))]
impl<T: cogzilla_io::ByteStore + ?Sized> ZarrByteStore for T {}

#[cfg(all(feature = "server-compat", feature = "native-io", not(target_arch = "wasm32")))]
#[doc(hidden)]
pub mod statistics;

pub mod assets;
pub mod item;
pub mod multi_asset;
pub mod reader;

#[cfg(feature = "server-compat")]
#[doc(hidden)]
pub mod colormaps;
#[cfg(not(feature = "server-compat"))]
#[allow(unused_imports, dead_code, unreachable_pub)]
pub(crate) mod colormaps;

#[cfg(all(feature = "server-compat", feature = "native-io", not(target_arch = "wasm32")))]
#[doc(hidden)]
pub mod native_assets;
#[cfg(all(not(feature = "server-compat"), feature = "native-io", not(target_arch = "wasm32")))]
#[allow(unused_imports, dead_code, unreachable_pub)]
pub(crate) mod native_assets;

#[cfg(all(feature = "server-compat", feature = "native-io", not(target_arch = "wasm32")))]
#[doc(hidden)]
pub mod route_ops;
#[cfg(all(not(feature = "server-compat"), feature = "native-io", not(target_arch = "wasm32")))]
#[allow(unused_imports, dead_code, unreachable_pub)]
pub(crate) mod route_ops;

#[cfg(feature = "server-compat")]
#[doc(hidden)]
pub mod server_helpers;
#[cfg(not(feature = "server-compat"))]
#[allow(unused_imports, dead_code, unreachable_pub)]
pub(crate) mod server_helpers;

#[cfg(all(feature = "server-compat", feature = "native-io", not(target_arch = "wasm32")))]
#[doc(hidden)]
pub mod server_ops;
#[cfg(all(not(feature = "server-compat"), feature = "native-io", not(target_arch = "wasm32")))]
#[allow(unused_imports, dead_code, unreachable_pub)]
pub(crate) mod server_ops;

#[cfg(feature = "server-compat")]
#[doc(hidden)]
pub mod server_render;
#[cfg(not(feature = "server-compat"))]
#[allow(unused_imports, dead_code, unreachable_pub)]
pub(crate) mod server_render;

#[cfg(feature = "server-compat")]
#[doc(hidden)]
pub mod tile_helpers;
#[cfg(not(feature = "server-compat"))]
#[allow(unused_imports, dead_code, unreachable_pub)]
pub(crate) mod tile_helpers;

pub use assets::{
    OpenStacAssetsOpts, ResolvedAssets, StacRasterAsset, finalize_multi_epoch_expr,
    multi_epoch_slot_epochs, open_multi_epoch_assets, open_multi_epoch_assets_with_store,
    open_stac_assets, open_stac_assets_with_store,
};
#[cfg(feature = "server-compat")]
#[doc(hidden)]
pub use colormaps::{
    AVAILABLE_COLORMAPS, get_colormap_image, get_colormap_json, get_colormap_png,
};
pub use item::{
    AssetFormat, AssetSpec, BoundedStacCache, EpochAssetSelection, EpochFootprintMode,
    MAX_STAC_CACHE_ENTRIES, MAX_STAC_EPOCHS, MAX_STAC_EXPR_SLOTS, MAX_STAC_JSON_BYTES,
    MultiEpochPlan, StacAssetMeta, StacItem, StacZarrSlotOpts,
    classify_footprint_mode_and_validate, inspect_temporal_window_expr, load_stac_epochs,
    load_stac_item, plan_multi_epoch_stac, resolve_href, rewrite_stac_expr, rewrite_stac_expr_to,
    rewrite_stac_expr_with, rewrite_temporal_window_expr, select_stac_asset_names,
    stac_item_from_json, validate_stac_item_hrefs,
};
pub use multi_asset::{
    SlotPlaneParams, eval_expr_on_planes, read_mixed_raster_geobox,
    render_mixed_grid_bbox_with_ortho, render_mixed_raster_bbox_with_ortho,
    render_multi_asset_bbox_with_ortho, sample_slot_plane, sample_slot_plane_mode,
};
pub use reader::{StacMultiEpochOpenOpts, StacMultiEpochReader, StacReader};
