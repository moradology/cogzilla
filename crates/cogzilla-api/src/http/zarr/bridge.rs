//! STAC format-polymorphic Zarr bridge (#715, #855) delegating all engine logic to `cogzilla_tiler::zarr`.

use std::sync::Arc;

use cogzilla_tiler::zarr::{OpenedZarrAsset, ZarrByteStore};

use crate::engine::EngineError;

use super::zarr_caches_for_store;

pub(crate) type ZarrOpenOpts<'a> = cogzilla_tiler::zarr::ZarrAssetOpenOpts<'a>;

pub(crate) async fn open_zarr_asset<S: ZarrByteStore>(
    io: &S,
    href: &str,
    opts: &ZarrOpenOpts<'_>,
) -> Result<Arc<OpenedZarrAsset<S>>, EngineError> {
    let caches = zarr_caches_for_store(io);
    Box::pin(cogzilla_tiler::zarr::open_zarr_asset(
        io, &caches, href, opts,
    ))
    .await
}

pub(crate) use cogzilla_tiler::zarr::{build_zarr_asset_info_value, zarr_zoom_range};
