//! Thin server-side STAC facade delegating to [`cogzilla_tiler::stac`] and [`cogzilla_tiler::zarr`].

use std::sync::Arc;

use cogzilla_tiler::OpenedCog;
use cogzilla_tiler::stac::{
    OpenStacAssetsOpts, open_multi_epoch_assets_with_store as tiler_open_multi_epoch_assets,
    open_stac_assets_with_store as tiler_open_stac_assets,
};

pub(crate) use cogzilla_tiler::stac::native_assets::{
    NativeResolvedAssets as ResolvedAssets, NativeStacAsset as StacRasterAsset,
};

#[derive(Debug, Clone, Copy)]
pub(crate) struct StacZarrOpenOpts<'a> {
    pub(crate) top_variable: Option<&'a str>,
    pub(crate) top_group: Option<&'a str>,
    pub(crate) top_sel: &'a [String],
    pub(crate) decode_times: bool,
    pub(crate) nodata: Option<f64>,
    pub(crate) require_pinned: bool,
}

impl Default for StacZarrOpenOpts<'_> {
    fn default() -> Self {
        Self {
            top_variable: None,
            top_group: None,
            top_sel: &[],
            decode_times: true,
            nodata: None,
            require_pinned: false,
        }
    }
}

impl<'a> StacZarrOpenOpts<'a> {
    pub(crate) fn to_tiler_opts(
        self,
        slot_zarr_opts: &'a [StacZarrSlotOpts],
        expr_raw: Option<&'a str>,
    ) -> OpenStacAssetsOpts<'a> {
        OpenStacAssetsOpts {
            slot_zarr_opts,
            top_variable: self.top_variable,
            top_group: self.top_group,
            top_sel: self.top_sel,
            decode_times: self.decode_times,
            require_pinned: self.require_pinned,
            expr_raw,
            nodata: self.nodata,
        }
    }
}
pub use crate::api::list_colormaps_json;
pub(crate) use cogzilla_tiler::stac::finalize_multi_epoch_expr;
pub use cogzilla_tiler::stac::native_assets::load_stac_item_cached as load_stac_item;
pub use cogzilla_tiler::stac::{
    AVAILABLE_COLORMAPS, AssetFormat, AssetSpec, EpochAssetSelection, EpochFootprintMode,
    MAX_STAC_EPOCHS, MAX_STAC_EXPR_SLOTS, MAX_STAC_JSON_BYTES, MultiEpochPlan, StacAssetMeta,
    StacItem, StacZarrSlotOpts, resolve_href, stac_item_from_json,
};

use crate::engine::TileEngine;
use cogzilla_tiler::TilerError;

#[derive(Clone, Debug)]
pub enum StacSource {
    Urls(Vec<String>),
    Item(Arc<StacItem>),
}

impl StacSource {
    pub fn from_urls(urls: Vec<String>) -> Result<Self, TilerError> {
        if urls.len() > MAX_STAC_EPOCHS {
            return Err(TilerError::BadRequest(format!(
                "too many STAC ?url= items ({}; max {MAX_STAC_EPOCHS})",
                urls.len()
            )));
        }
        Ok(Self::Urls(urls))
    }
    #[inline]
    pub fn urls(&self) -> &[String] {
        match self {
            Self::Urls(u) => u.as_slice(),
            Self::Item(_) => &[],
        }
    }
    #[inline]
    pub fn is_multi_epoch(&self) -> bool {
        matches!(self, Self::Urls(u) if u.len() > 1)
    }

    pub async fn load(self, engine: &TileEngine) -> Result<Arc<StacItem>, TilerError> {
        match self {
            StacSource::Item(item) => Ok(item),
            StacSource::Urls(urls) => match urls.as_slice() {
                [] => Err(TilerError::BadRequest("missing ?url=".into())),
                [url] => load_stac_item(&engine.stac_cache, &engine.store, url).await,
                _ => Err(TilerError::BadRequest(format!(
                    "this endpoint requires a single STAC ?url= (got {})",
                    urls.len()
                ))),
            },
        }
    }

    pub async fn load_epochs(&self, engine: &TileEngine) -> Result<Vec<Arc<StacItem>>, TilerError> {
        match self {
            StacSource::Item(item) => Ok(vec![item.clone()]),
            StacSource::Urls(urls) => {
                cogzilla_tiler::stac::route_ops::load_stac_urls_cached(
                    &engine.stac_cache,
                    &engine.store,
                    urls,
                )
                .await
            }
        }
    }
}

pub(crate) use cogzilla_tiler::stac::rewrite_stac_expr;
pub use cogzilla_tiler::stac::{
    get_colormap_image, get_colormap_json, get_colormap_png, select_stac_asset_names,
};

pub(crate) async fn resolve_stac_assets_poly(
    engine: &TileEngine,
    item: &StacItem,
    requested_assets: &[String],
    slot_zarr_opts: &[StacZarrSlotOpts],
    expr_raw: Option<&str>,
    opts: &StacZarrOpenOpts<'_>,
) -> Result<(Vec<String>, ResolvedAssets, Option<String>), TilerError> {
    tiler_open_stac_assets(
        &engine.tiler,
        &engine.store,
        item,
        requested_assets,
        &opts.to_tiler_opts(slot_zarr_opts, expr_raw),
    )
    .await
}

pub async fn resolve_stac_assets(
    engine: &TileEngine,
    item: &StacItem,
    requested_assets: &[String],
    expr_raw: Option<&str>,
    nodata: Option<f64>,
) -> Result<(Vec<String>, Vec<Arc<OpenedCog>>, Option<String>), TilerError> {
    let (names, resolved, rewritten_expr) = resolve_stac_assets_poly(
        engine,
        item,
        requested_assets,
        &[],
        expr_raw,
        &StacZarrOpenOpts {
            nodata,
            ..Default::default()
        },
    )
    .await?;
    match resolved {
        ResolvedAssets::AllCog(cogs) => Ok((names, cogs, rewritten_expr)),
        ResolvedAssets::Mixed(_) => Err(TilerError::BadRequest(
            "this operation requires COG/GeoTIFF assets; found a Zarr asset".into(),
        )),
    }
}

pub(crate) fn asset_specs(asset_entries: &[crate::http::query::AssetEntry]) -> Vec<AssetSpec> {
    asset_entries
        .iter()
        .map(|e| AssetSpec {
            name: e.name.clone(),
            bands: e.bands.clone(),
            band_names: e.band_names.clone(),
            expression: e.expression.clone(),
            variable: e.variable.clone(),
            group: e.group.clone(),
            sel: e.sel.clone(),
        })
        .collect()
}

pub(crate) fn plan_multi_epoch_stac(
    items: &[Arc<StacItem>],
    asset_entries: &[crate::http::query::AssetEntry],
    asset_bidx_by_name: &[(String, Vec<u16>)],
    expr_raw: Option<&str>,
    top_bidx: &[u16],
) -> Result<MultiEpochPlan, TilerError> {
    let specs = asset_specs(asset_entries);
    cogzilla_tiler::stac::plan_multi_epoch_stac(
        items,
        &specs,
        asset_bidx_by_name,
        expr_raw,
        top_bidx,
    )
}

pub(crate) async fn open_multi_epoch_assets(
    engine: &TileEngine,
    items: &[Arc<StacItem>],
    plan: &MultiEpochPlan,
    opts: &StacZarrOpenOpts<'_>,
) -> Result<ResolvedAssets, TilerError> {
    tiler_open_multi_epoch_assets(
        &engine.tiler,
        &engine.store,
        items,
        plan,
        &opts.to_tiler_opts(&[], None),
    )
    .await
}

pub fn list_tms_json(host: &str) -> serde_json::Value {
    crate::api::list_all_tms_json(host)
}
pub fn get_tms_json(id: &str) -> Result<serde_json::Value, TilerError> {
    Ok(cogzilla_tiler::get_tms_def_json(id)?)
}

#[cfg(test)]
mod tests;
