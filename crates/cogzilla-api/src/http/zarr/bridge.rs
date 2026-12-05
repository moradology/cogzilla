//! STAC format-polymorphic Zarr bridge (#715, #855) delegating all engine logic to `cogzilla_tiler::zarr`.

pub(crate) use cogzilla_tiler::zarr::{build_zarr_asset_info_value, zarr_zoom_range};
