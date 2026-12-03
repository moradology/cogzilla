//! STAC format-polymorphic Zarr bridge (#715, #855) delegating all engine logic to `cogzilla_tiler::zarr`.

use std::sync::Arc;

use cogzilla_tiler::zarr::{OpenedZarrAsset, ZarrByteStore};

use crate::engine::EngineError;

use super::zarr_caches_for_store;

pub(crate) type ZarrOpenOpts<'a> = cogzilla_tiler::zarr::ZarrAssetOpenOpts<'a>;

#[cfg(not(target_arch = "wasm32"))]
type OpenZarrAssetFuture<'a, S> = std::pin::Pin<
    Box<dyn std::future::Future<Output = Result<Arc<OpenedZarrAsset<S>>, EngineError>> + Send + 'a>,
>;

#[cfg(target_arch = "wasm32")]
type OpenZarrAssetFuture<'a, S> = std::pin::Pin<
    Box<dyn std::future::Future<Output = Result<Arc<OpenedZarrAsset<S>>, EngineError>> + 'a>,
>;

pub(crate) fn open_zarr_asset<'a, S: ZarrByteStore>(
    io: &'a S,
    href: &'a str,
    opts: &'a ZarrOpenOpts<'a>,
) -> OpenZarrAssetFuture<'a, S> {
    Box::pin(async move {
        let caches = zarr_caches_for_store(io);
        cogzilla_tiler::zarr::open_zarr_asset(io, &caches, href, opts).await
    })
}

pub(crate) use cogzilla_tiler::zarr::{build_zarr_asset_info_value, zarr_zoom_range};
