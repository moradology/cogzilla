//! STAC format-polymorphic Zarr bridge (#715, #855) delegating all engine logic to `cogzilla_tiler::zarr`.

use std::sync::Arc;

use serde_json::Value;

use crate::engine::EngineError;

use super::server_zarr_caches;

pub(crate) type OpenedZarrAsset =
    cogzilla_tiler::zarr::OpenedZarrAsset<Arc<cogzilla_io::CogStore>>;

#[allow(clippy::too_many_arguments)]
pub(crate) async fn open_zarr_asset(
    io: &Arc<cogzilla_io::CogStore>,
    href: &str,
    variable_hint: Option<&str>,
    group_hint: Option<&str>,
    sel: &[String],
    bidx_0based: Option<u64>,
    decode_times: bool,
    cube_vars_hint: Option<&[String]>,
    require_pinned: bool,
) -> Result<Arc<OpenedZarrAsset>, EngineError> {
    Box::pin(cogzilla_tiler::zarr::open_zarr_asset(
        io, server_zarr_caches(), href, variable_hint, group_hint, sel, bidx_0based,
        decode_times, cube_vars_hint, require_pinned,
    ))
    .await
    .map_err(Into::into)
}

pub(crate) fn build_zarr_asset_info_value(z: &OpenedZarrAsset) -> Value {
    cogzilla_tiler::zarr::build_zarr_asset_info_value(z)
}

pub(crate) fn zarr_zoom_range(tms: &cogzilla_tms::TmsDef, z: &OpenedZarrAsset) -> (u8, u8) {
    cogzilla_tiler::zarr::zarr_zoom_range(tms, z)
}
