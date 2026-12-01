//! Single-item ([`StacReader`]) and 2..=4-epoch ([`StacMultiEpochReader`]) STAC dataset
//! readers with format-polymorphic COG + Zarr asset composition (#856).

#[cfg(feature = "zarr")]
pub(crate) use crate::zarr::ZarrByteStore;

#[cfg(not(feature = "zarr"))]
pub trait ZarrByteStore: cogzilla_io::ByteStore {}

#[cfg(not(feature = "zarr"))]
impl<T: cogzilla_io::ByteStore + ?Sized> ZarrByteStore for T {}

pub mod assets;
pub mod colormaps;
pub mod item;
pub mod multi_asset;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub mod native_assets;
pub mod reader;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub mod route_ops;
pub mod server_helpers;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub mod server_ops;
pub mod server_render;
pub mod tile_helpers;

pub use assets::{
    OpenStacAssetsOpts, ResolvedAssets, StacRasterAsset, finalize_multi_epoch_expr,
    multi_epoch_slot_epochs, open_multi_epoch_assets, open_stac_assets,
};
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
    SlotFootprintGrid, SlotFootprintParams, SlotPlaneParams, eval_expr_on_planes,
    read_mixed_raster_geobox, render_mixed_grid_bbox_with_ortho,
    render_mixed_raster_bbox_with_ortho, render_multi_asset_bbox_with_ortho,
    resolve_expr_footprint_mask, resolve_expr_footprint_mask_with_mode, sample_slot_footprint,
    sample_slot_plane, sample_slot_plane_mode,
};
pub use reader::{
    StacMultiEpochOpenOpts, StacMultiEpochReader, StacReader, sample_asset_to_buffer,
};
