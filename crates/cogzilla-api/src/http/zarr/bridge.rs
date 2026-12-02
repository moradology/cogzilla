//! STAC format-polymorphic Zarr bridge (#715, #855) delegating all engine logic to `cogzilla_tiler::zarr`.

use std::sync::Arc;

use crate::engine::EngineError;

use super::zarr_caches_for_store;

pub(crate) type OpenedZarrAsset =
    cogzilla_tiler::zarr::OpenedZarrAsset<Arc<cogzilla_tiler::deps::io::CogStore>>;

pub(crate) type ZarrOpenOpts<'a> = cogzilla_tiler::zarr::ZarrAssetOpenOpts<'a>;

pub(crate) async fn open_zarr_asset(
    io: &Arc<cogzilla_tiler::deps::io::CogStore>,
    href: &str,
    opts: &ZarrOpenOpts<'_>,
) -> Result<Arc<OpenedZarrAsset>, EngineError> {
    let caches = zarr_caches_for_store(io);
    let fut: std::pin::Pin<
        Box<
            dyn std::future::Future<Output = Result<Arc<OpenedZarrAsset>, EngineError>>
                + Send
                + '_,
        >,
    > = Box::pin(cogzilla_tiler::zarr::open_zarr_asset(
        io, &caches, href, opts,
    ));
    fut.await
}

pub(crate) use cogzilla_tiler::zarr::{build_zarr_asset_info_value, zarr_zoom_range};
