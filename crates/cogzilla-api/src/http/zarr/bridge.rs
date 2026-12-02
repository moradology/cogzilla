//! STAC format-polymorphic Zarr bridge (#715, #855) delegating all engine logic to `cogzilla_tiler::zarr`.

use std::sync::Arc;

use crate::engine::EngineError;

use super::zarr_caches_for_store;

pub(crate) type OpenedZarrAsset =
    cogzilla_tiler::zarr::OpenedZarrAsset<Arc<cogzilla_tiler::deps::io::CogStore>>;

#[derive(Debug, Clone, Copy)]
pub(crate) struct ZarrOpenOpts<'a> {
    pub(crate) variable_hint: Option<&'a str>,
    pub(crate) group_hint: Option<&'a str>,
    pub(crate) sel: &'a [String],
    pub(crate) bidx_0based: Option<u64>,
    pub(crate) decode_times: bool,
    pub(crate) cube_vars_hint: Option<&'a [String]>,
    pub(crate) require_pinned: bool,
}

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
        io, &caches, href, opts.variable_hint, opts.group_hint, opts.sel, opts.bidx_0based,
        opts.decode_times, opts.cube_vars_hint, opts.require_pinned,
    ));
    fut.await
}

pub(crate) use cogzilla_tiler::zarr::{build_zarr_asset_info_value, zarr_zoom_range};
