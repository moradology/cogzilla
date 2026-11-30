//! Thin server-side STAC facade delegating to [`cogzilla_tiler::stac`] and [`cogzilla_tiler::zarr`].

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_io::OpenedCog;
use cogzilla_tiler::stac::native_assets::{
    finalize_multi_epoch_expr_native, load_stac_item_cached, open_multi_epoch_assets_with_zarr,
    resolve_stac_assets_with_zarr,
};
use cogzilla_tiler::zarr::ZarrReaderOpener;
use cogzilla_tiler::zarr_seam::ZarrAssetOpener;
use dashmap::DashMap;

pub(crate) use cogzilla_tiler::stac::native_assets::{
    NativeResolvedAssets as ResolvedAssets, NativeStacAsset as StacRasterAsset,
};
pub use cogzilla_tiler::stac::{
    AVAILABLE_COLORMAPS, AssetFormat, AssetSpec, EpochAssetSelection, EpochFootprintMode,
    MAX_STAC_EPOCHS, MAX_STAC_EXPR_SLOTS, MAX_STAC_JSON_BYTES, MultiEpochPlan, StacAssetMeta,
    StacItem, StacZarrSlotOpts, list_colormaps_json, resolve_href, stac_item_from_json,
};

use crate::engine::{EngineError, TileEngine};

// Retain references to `http::zarr::bridge` forwarding helpers owned by another module.
#[allow(dead_code)]
fn _retain_zarr_bridge_shims() {
    let _ = (
        crate::http::zarr::zarr_asset_covers_bbox,
        crate::http::zarr::sample_zarr_plane,
        crate::http::zarr::sample_zarr_footprint,
        crate::http::zarr::query_zarr_point_value,
        crate::http::zarr::compute_zarr_asset_stats,
        crate::http::zarr::compute_zarr_polygon_stats,
    );
}

pub(crate) fn ensure_zarr_opener(engine: &TileEngine) {
    if engine.tiler.zarr_opener().is_none() {
        let opener: Arc<dyn ZarrAssetOpener<cogzilla_io::CogStore>> = Arc::new(
            ZarrReaderOpener::new(Arc::clone(&engine.tiler.zarr_caches), engine.tiler.gpu.clone(), Some(Arc::clone(&engine.tiler.stats))),
        );
        let _ = engine.tiler.set_zarr_opener(opener);
    }
}

#[derive(Clone)]
pub enum StacSource {
    Urls(Vec<String>),
    Item(Arc<StacItem>),
}

impl StacSource {
    pub fn from_urls(urls: Vec<String>) -> Result<Self, EngineError> {
        if urls.len() > MAX_STAC_EPOCHS {
            return Err(EngineError::BadRequest(format!("too many STAC ?url= items ({}; max {MAX_STAC_EPOCHS})", urls.len())));
        }
        Ok(Self::Urls(urls))
    }

    #[inline]
    pub fn urls(&self) -> &[String] {
        match self { Self::Urls(u) => u.as_slice(), Self::Item(_) => &[] }
    }

    #[inline]
    pub fn is_multi_epoch(&self) -> bool {
        matches!(self, Self::Urls(u) if u.len() > 1)
    }

    pub async fn load(self, engine: &TileEngine) -> Result<Arc<StacItem>, EngineError> {
        match self {
            StacSource::Item(item) => Ok(item),
            StacSource::Urls(mut urls) => match urls.len() {
                0 => Err(EngineError::BadRequest("missing ?url=".into())),
                1 => load_stac_item(&engine.stac_cache, &engine.store, &urls.pop().unwrap()).await,
                n => Err(EngineError::BadRequest(format!("this endpoint requires a single STAC ?url= (got {n})"))),
            },
        }
    }

    pub async fn load_epochs(&self, engine: &TileEngine) -> Result<Vec<Arc<StacItem>>, EngineError> {
        match self {
            StacSource::Item(item) => Ok(vec![item.clone()]),
            StacSource::Urls(urls) => {
                if urls.is_empty() { return Err(EngineError::BadRequest("missing ?url=".into())); }
                if urls.len() > MAX_STAC_EPOCHS {
                    return Err(EngineError::BadRequest(format!("too many STAC ?url= items ({}; max {MAX_STAC_EPOCHS})", urls.len())));
                }
                futures_util::future::try_join_all(urls.iter().map(|u| load_stac_item(&engine.stac_cache, &engine.store, u))).await
            }
        }
    }
}

pub async fn load_stac_item(
    cache: &DashMap<String, Arc<StacItem>, ahash::RandomState>,
    store: &cogzilla_io::CogStore,
    uri: &str,
) -> Result<Arc<StacItem>, EngineError> {
    load_stac_item_cached(cache, store, uri).await.map_err(Into::into)
}

pub fn select_stac_asset_names(item: &StacItem, requested_assets: &[String], expr_raw: Option<&str>) -> Result<Vec<String>, EngineError> {
    cogzilla_tiler::stac::select_stac_asset_names(item, requested_assets, expr_raw).map_err(Into::into)
}

pub(crate) fn rewrite_stac_expr(expr: &str, names: &[String]) -> Result<String, EngineError> {
    cogzilla_tiler::stac::rewrite_stac_expr(expr, names).map_err(Into::into)
}

pub(crate) fn rewrite_stac_expr_to(
    expr: &str,
    names: &[String],
    target: impl Fn(usize, &str, Option<usize>) -> Result<usize, EngineError>,
) -> Result<String, EngineError> {
    cogzilla_tiler::stac::rewrite_stac_expr_to(expr, names, |a, n, b| target(a, n, b).map_err(engine_err_to_tiler)).map_err(Into::into)
}

pub(crate) fn rewrite_stac_expr_with(
    expr: &str,
    names: &[String],
    target: impl Fn(usize, &str, Option<usize>) -> Result<usize, EngineError>,
    mut positional: impl FnMut(usize) -> Result<Option<usize>, EngineError>,
) -> Result<String, EngineError> {
    cogzilla_tiler::stac::rewrite_stac_expr_with(
        expr, names,
        |a, n, b| target(a, n, b).map_err(engine_err_to_tiler),
        |p| positional(p).map_err(engine_err_to_tiler),
    ).map_err(Into::into)
}

pub(crate) fn engine_err_to_tiler(err: EngineError) -> cogzilla_tiler::TilerError {
    match err {
        EngineError::Io(e) => cogzilla_tiler::TilerError::Io(e),
        EngineError::Proj(e) => cogzilla_tiler::TilerError::Proj(e),
        EngineError::BadRequest(m) => cogzilla_tiler::TilerError::BadRequest(m),
        EngineError::PayloadTooLarge(m) => cogzilla_tiler::TilerError::PayloadTooLarge(m),
        EngineError::RequestTimeout(m) => cogzilla_tiler::TilerError::RequestTimeout(m),
        EngineError::NotFound(m) => cogzilla_tiler::TilerError::NotFound(m),
        EngineError::NotImplemented(m) => cogzilla_tiler::TilerError::NotImplemented(m),
        EngineError::BadGateway(m) => cogzilla_tiler::TilerError::BadGateway(m),
        EngineError::NoContent => cogzilla_tiler::TilerError::NoContent,
        EngineError::MethodNotAllowed(m) => cogzilla_tiler::TilerError::MethodNotAllowed(m),
        EngineError::Shared(inner) => cogzilla_tiler::TilerError::BadGateway(inner.to_string()),
    }
}

#[allow(clippy::too_many_arguments)]
async fn open_server_zarr(
    store: Arc<cogzilla_io::CogStore>,
    href: String,
    v: Option<String>,
    g: Option<String>,
    sel: Vec<String>,
    bidx: Option<u64>,
    decode_times: bool,
    cube_hint: Option<Vec<String>>,
    require_pinned: bool,
) -> Result<Arc<cogzilla_tiler::stac::native_assets::NativeOpenedZarrAsset>, cogzilla_tiler::TilerError> {
    crate::http::zarr::open_zarr_asset(
        &store, &href, v.as_deref(), g.as_deref(), &sel, bidx, decode_times, cube_hint.as_deref(), require_pinned,
    ).await.map_err(engine_err_to_tiler)
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn resolve_stac_assets_poly(
    engine: &TileEngine,
    item: &StacItem,
    requested_assets: &[String],
    slot_zarr_opts: &[StacZarrSlotOpts],
    top_variable: Option<&str>,
    top_group: Option<&str>,
    top_sel: &[String],
    decode_times: bool,
    expr_raw: Option<&str>,
    nodata: Option<f32>,
    require_pinned: bool,
) -> Result<(Vec<String>, ResolvedAssets, Option<String>), EngineError> {
    ensure_zarr_opener(engine);
    resolve_stac_assets_with_zarr(
        &engine.store, item, requested_assets, slot_zarr_opts, top_variable, top_group, top_sel,
        decode_times, expr_raw, nodata, require_pinned, open_server_zarr,
    ).await.map_err(Into::into)
}

pub async fn resolve_stac_assets(
    engine: &TileEngine,
    item: &StacItem,
    requested_assets: &[String],
    expr_raw: Option<&str>,
    nodata: Option<f32>,
) -> Result<(Vec<String>, Vec<Arc<OpenedCog>>, Option<String>), EngineError> {
    let (names, resolved, rewritten_expr) = resolve_stac_assets_poly(
        engine, item, requested_assets, &[], None, None, &[], true, expr_raw, nodata, false,
    ).await?;
    match resolved {
        ResolvedAssets::AllCog(cogs) => Ok((names, cogs, rewritten_expr)),
        ResolvedAssets::Mixed(_) => Err(EngineError::BadRequest("this operation requires COG/GeoTIFF assets; found a Zarr asset".into())),
    }
}

pub(crate) fn plan_multi_epoch_stac(
    items: &[Arc<StacItem>],
    asset_entries: &[crate::http::query::AssetEntry],
    asset_bidx_by_name: &[(String, Vec<u16>)],
    expr_raw: Option<&str>,
    top_bidx: &[u16],
) -> Result<MultiEpochPlan, EngineError> {
    let specs: Vec<AssetSpec> = asset_entries.iter().map(|e| AssetSpec {
        name: e.name.clone(), bands: e.bands.clone(), expression: e.expression.clone(),
        variable: e.variable.clone(), group: e.group.clone(), sel: e.sel.clone(),
    }).collect();
    cogzilla_tiler::stac::plan_multi_epoch_stac(items, &specs, asset_bidx_by_name, expr_raw, top_bidx).map_err(Into::into)
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn open_multi_epoch_assets(
    engine: &TileEngine,
    items: &[Arc<StacItem>],
    plan: &MultiEpochPlan,
    top_variable: Option<&str>,
    top_group: Option<&str>,
    top_sel: &[String],
    decode_times: bool,
    nodata: Option<f32>,
    require_pinned: bool,
) -> Result<ResolvedAssets, EngineError> {
    ensure_zarr_opener(engine);
    open_multi_epoch_assets_with_zarr(
        &engine.store, items, plan, top_variable, top_group, top_sel, decode_times, nodata, require_pinned, open_server_zarr,
    ).await.map_err(Into::into)
}

pub(crate) fn multi_epoch_slot_epochs(plan: &MultiEpochPlan, pre_expansion_assets: &[StacRasterAsset], asset_as_band: bool) -> Vec<usize> {
    let tiler_assets: Vec<_> = pre_expansion_assets.iter().map(StacRasterAsset::to_tiler_asset).collect();
    cogzilla_tiler::stac::multi_epoch_slot_epochs(plan, &tiler_assets, asset_as_band)
}

pub(crate) fn finalize_multi_epoch_expr(
    items: &[Arc<StacItem>],
    plan: &MultiEpochPlan,
    assets: Vec<StacRasterAsset>,
    expr_raw: Option<&str>,
    asset_as_band: bool,
) -> Result<(Vec<StacRasterAsset>, Option<Vec<u16>>, Option<String>, Vec<String>), EngineError> {
    finalize_multi_epoch_expr_native(items, plan, assets, expr_raw, asset_as_band).map_err(Into::into)
}

pub(crate) fn inspect_temporal_window_expr(expr: &str, n_epochs: usize) -> Result<(EpochFootprintMode, Vec<usize>), EngineError> {
    cogzilla_tiler::stac::inspect_temporal_window_expr(expr, n_epochs).map_err(Into::into)
}

pub(crate) fn rewrite_temporal_window_expr(
    expr: &str,
    window_bands: &[usize],
    asset_names: Option<&[String]>,
) -> Result<(String, EpochFootprintMode, Vec<usize>), EngineError> {
    cogzilla_tiler::stac::rewrite_temporal_window_expr(expr, window_bands, asset_names).map_err(Into::into)
}

pub fn get_colormap_json(id: &str) -> Result<serde_json::Value, EngineError> {
    cogzilla_tiler::stac::get_colormap_json(id).map_err(Into::into)
}

pub fn get_colormap_png(id: &str, vertical: bool, width: Option<u32>, height: Option<u32>) -> Result<Bytes, EngineError> {
    cogzilla_tiler::stac::get_colormap_png(id, vertical, width, height).map_err(Into::into)
}

pub fn get_colormap_image(id: &str, format: cogzilla_kernel::OutputFormat, vertical: bool, width: Option<u32>, height: Option<u32>) -> Result<Bytes, EngineError> {
    cogzilla_tiler::stac::get_colormap_image(id, format, vertical, width, height).map_err(Into::into)
}

pub fn list_tms_json(host: &str) -> serde_json::Value { cogzilla_tms::list_all_tms_json(host) }
pub fn get_tms_json(id: &str) -> Result<serde_json::Value, EngineError> { Ok(cogzilla_tms::get_tms_def_json(id)?) }
