//! STAC format-polymorphic Zarr bridge (#715, #855) delegating all engine logic to `cogzilla_tiler::zarr`.

use std::sync::Arc;

use crate::engine::EngineError;

use super::server_zarr_caches;

pub(crate) type OpenedZarrAsset =
    cogzilla_tiler::zarr::OpenedZarrAsset<Arc<cogzilla_tiler::deps::io::CogStore>>;

#[allow(clippy::too_many_arguments)]
pub(crate) async fn open_zarr_asset(
    io: &Arc<cogzilla_tiler::deps::io::CogStore>,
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
}

pub(crate) use cogzilla_tiler::zarr::{build_zarr_asset_info_value, zarr_zoom_range};
