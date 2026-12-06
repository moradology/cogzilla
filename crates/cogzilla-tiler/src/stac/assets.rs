//! Format-polymorphic STAC raster asset handles (`Cog(Arc<OpenedCog>) | Zarr(Arc<OpenedZarrAsset<S>>)`)
//! and concurrent multi-asset / multi-epoch opening over any [`CogBlockStore`] + [`ZarrByteStore`].

use std::sync::Arc;

use cogzilla_io::{ByteStore, OpenedCog};
use cogzilla_raster::SampleType;
use futures_util::future::try_join_all;

use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::error::{TilerError, asset_fetch_error};
use crate::ortho::{OrthoOptions, cog_tms_zoom_range_with_ortho, cog_wgs84_bounds_with_ortho};
use crate::stac::item::{
    AssetFormat, EpochAssetSelection, EpochToken, MAX_STAC_EXPR_SLOTS, MultiEpochPlan,
    StacAssetMeta, StacItem, StacZarrSlotOpts, rewrite_stac_expr,
    scan_and_rewrite_multi_epoch_expr, select_stac_asset_names,
};
use crate::stac::ZarrByteStore;
#[cfg(feature = "zarr")]
use crate::zarr::{OpenedZarrAsset, ZarrAssetOpenOpts, open_zarr_asset, zarr_zoom_range};

/// Asset CRS, dimensions, WGS84 bounds, overview factor, optional EPSG, and optional native bounds.
pub type AssetCrsAndBounds =
    (cogzilla_proj::CrsModel, u32, u32, [f64; 4], f64, Option<u16>, Option<[f64; 4]>);

/// Format-polymorphic raster handle resolved for STAC items (#715, #856).
#[derive(Clone)]
pub enum StacRasterAsset<S: ByteStore> {
    Cog(Arc<OpenedCog>),
    #[cfg(feature = "zarr")]
    Zarr(Arc<OpenedZarrAsset<S>>),
    #[cfg(not(feature = "zarr"))]
    #[doc(hidden)]
    _Phantom(std::marker::PhantomData<S>, std::convert::Infallible),
}

impl<S: ByteStore> std::fmt::Debug for StacRasterAsset<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cog(cog) => f.debug_tuple("Cog").field(&cog.uri).finish(),
            #[cfg(feature = "zarr")]
            Self::Zarr(z) => f
                .debug_struct("Zarr")
                .field("store_url", &z.store_url)
                .field("variable", &z.variable)
                .finish_non_exhaustive(),
            #[cfg(not(feature = "zarr"))]
            Self::_Phantom(_, never) => match *never {},
        }
    }
}

impl<S: ByteStore> StacRasterAsset<S> {
    pub fn band_count(&self) -> u16 {
        match self {
            Self::Cog(cog) => {
                let ifd = cog.index.full_res();
                if cogzilla_codec::alpha_channel_index(
                    ifd.samples_per_pixel as usize,
                    &ifd.extra_samples,
                )
                .is_some()
                {
                    ifd.samples_per_pixel.saturating_sub(1).max(1)
                } else {
                    ifd.samples_per_pixel
                }
            }
            #[cfg(feature = "zarr")]
            Self::Zarr(_) => 1,
            #[cfg(not(feature = "zarr"))]
            Self::_Phantom(_, never) => match *never {},
        }
    }

    pub fn sample_type(&self) -> SampleType {
        match self {
            Self::Cog(cog) => cog.index.full_res().sample_type,
            #[cfg(feature = "zarr")]
            Self::Zarr(z) => z.dtype,
            #[cfg(not(feature = "zarr"))]
            Self::_Phantom(_, never) => match *never {},
        }
    }

    pub fn as_cog(&self) -> Option<&Arc<OpenedCog>> {
        match self {
            Self::Cog(c) => Some(c),
            #[cfg(feature = "zarr")]
            Self::Zarr(_) => None,
            #[cfg(not(feature = "zarr"))]
            Self::_Phantom(_, never) => match *never {},
        }
    }

    #[cfg(feature = "zarr")]
    pub fn as_zarr(&self) -> Option<&Arc<OpenedZarrAsset<S>>> {
        match self {
            Self::Zarr(z) => Some(z),
            Self::Cog(_) => None,
        }
    }

    pub fn wgs84_bounds_with_ortho<C: CogBlockStore>(
        &self,
        ctx: &TilerContext<C>,
        ortho: &OrthoOptions,
    ) -> Result<[f64; 4], TilerError> {
        match self {
            Self::Cog(cog) => cog_wgs84_bounds_with_ortho(ctx, cog, ortho),
            #[cfg(feature = "zarr")]
            Self::Zarr(z) => Ok(z.wgs84_bounds),
            #[cfg(not(feature = "zarr"))]
            Self::_Phantom(_, never) => match *never {},
        }
    }

    pub fn crs_and_bounds_with_ortho<C: CogBlockStore>(
        &self,
        ctx: &TilerContext<C>,
        ortho: &OrthoOptions,
    ) -> Result<AssetCrsAndBounds, TilerError> {
        match self {
            Self::Cog(cog) => {
                let crs = ctx.get_or_build_crs(cog)?;
                let full = cog.index.full_res();
                let wgs84 = cog_wgs84_bounds_with_ortho(ctx, cog, ortho)?;
                let coarsest = cog.index.ifds.last().unwrap_or(full);
                let ov_factor = (full.width as f64 / coarsest.width.max(1) as f64)
                    .max(full.height as f64 / coarsest.height.max(1) as f64);
                let (x0, y0) = full.pixel_to_crs.forward(0.0, 0.0);
                let (x1, y1) = full.pixel_to_crs.forward(full.width as f64, full.height as f64);
                let (x2, y2) = full.pixel_to_crs.forward(full.width as f64, 0.0);
                let (x3, y3) = full.pixel_to_crs.forward(0.0, full.height as f64);
                let nat_bbox = [
                    x0.min(x1).min(x2).min(x3),
                    y0.min(y1).min(y2).min(y3),
                    x0.max(x1).max(x2).max(x3),
                    y0.max(y1).max(y2).max(y3),
                ];
                let gk = &cog.index.geo_keys;
                let nat_epsg = if let Some(epsg) = gk.projected_cs_type.filter(|&c| c > 0 && c != 32767) {
                    Some(epsg)
                } else if gk.model_type == Some(1)
                    || gk.projected_cs_type == Some(32767)
                    || gk.proj_coord_trans.is_some()
                {
                    None
                } else {
                    Some(gk.geographic_type.filter(|&c| c > 0 && c != 32767).unwrap_or(4326))
                };
                Ok((crs, full.width, full.height, wgs84, ov_factor, nat_epsg, Some(nat_bbox)))
            }
            #[cfg(feature = "zarr")]
            Self::Zarr(z) => {
                let w = z.meta.shape[z.dims.x_axis] as u32;
                let h = z.meta.shape[z.dims.y_axis] as u32;
                Ok((z.geo.crs.model.clone(), w, h, z.wgs84_bounds, 1.0, z.geo.crs.epsg, Some(z.geo.bounds)))
            }
            #[cfg(not(feature = "zarr"))]
            Self::_Phantom(_, never) => match *never {},
        }
    }

    pub fn zoom_range<C: CogBlockStore>(
        &self,
        ctx: &TilerContext<C>,
        tms: &cogzilla_tms::TmsDef,
        ortho: &OrthoOptions,
    ) -> Result<(u8, u8), TilerError> {
        match self {
            Self::Cog(cog) => cog_tms_zoom_range_with_ortho(ctx, cog, tms.id, ortho),
            #[cfg(feature = "zarr")]
            Self::Zarr(z) => Ok(zarr_zoom_range(tms, z)),
            #[cfg(not(feature = "zarr"))]
            Self::_Phantom(_, never) => match *never {},
        }
    }
}

/// Result of opening requested STAC assets: pure-COG preserves the zero-overhead fast path,
/// while Zarr or mixed COG+Zarr items share the format-polymorphic plane/sampling pipeline.
#[derive(Clone)]
pub enum ResolvedAssets<S: ByteStore> {
    AllCog(Vec<Arc<OpenedCog>>),
    Mixed(Vec<StacRasterAsset<S>>),
}

impl<S: ByteStore> std::fmt::Debug for ResolvedAssets<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::AllCog(cogs) => f.debug_tuple("AllCog").field(&cogs.len()).finish(),
            Self::Mixed(assets) => f.debug_tuple("Mixed").field(assets).finish(),
        }
    }
}

impl<S: ByteStore> ResolvedAssets<S> {
    pub fn from_vec(vec: Vec<StacRasterAsset<S>>) -> Self {
        if vec.iter().all(|a| matches!(a, StacRasterAsset::Cog(_))) {
            Self::AllCog(
                vec.into_iter()
                    .filter_map(|a| match a {
                        StacRasterAsset::Cog(c) => Some(c),
                        #[cfg(feature = "zarr")]
                        StacRasterAsset::Zarr(_) => None,
                        #[cfg(not(feature = "zarr"))]
                        StacRasterAsset::_Phantom(_, never) => match never {},
                    })
                    .collect(),
            )
        } else {
            Self::Mixed(vec)
        }
    }

    pub fn as_polymorphic(&self) -> Vec<StacRasterAsset<S>> {
        match self {
            Self::AllCog(v) => v.iter().cloned().map(StacRasterAsset::Cog).collect(),
            Self::Mixed(v) => v.clone(),
        }
    }

    pub fn into_raster_assets(self) -> Vec<StacRasterAsset<S>> {
        match self {
            Self::AllCog(v) => v.into_iter().map(StacRasterAsset::Cog).collect(),
            Self::Mixed(v) => v,
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::AllCog(v) => v.len(),
            Self::Mixed(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

async fn load_rpb_sidecar_cached<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    rpb_href: &str,
) -> Option<Arc<cogzilla_tiff::RpcCoeffs>> {
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(hit) = ctx.catalog_caches.rpb_cache.get_fresh(rpb_href, rpb_href) {
        return Some(hit);
    }
    #[cfg(target_arch = "wasm32")]
    if let Some(hit) = ctx.catalog_caches.rpb_cache.get(rpb_href) {
        return Some(hit);
    }
    #[cfg(not(target_arch = "wasm32"))]
    let pre_stamp = crate::context::local_file_stamp(rpb_href);
    let bytes = ctx.store.get_bytes_capped(rpb_href, 256 * 1024).await.ok()?;
    let rpc = cogzilla_tiff::rpc::parse_rpc_rpb(&String::from_utf8_lossy(&bytes))?;
    let rpc = Arc::new(rpc);
    #[cfg(not(target_arch = "wasm32"))]
    {
        let validator = crate::context::CacheValidator::from_pre_stamp(pre_stamp);
        ctx.catalog_caches
            .rpb_cache
            .insert_with_validator(rpb_href.to_string(), Arc::clone(&rpc), validator);
    }
    #[cfg(target_arch = "wasm32")]
    ctx.catalog_caches
        .rpb_cache
        .insert(rpb_href.to_string(), Arc::clone(&rpc));
    Some(rpc)
}

async fn apply_cog_nodata_and_rpc<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    cog: Arc<OpenedCog>,
    meta_rpc: Option<cogzilla_tiff::RpcCoeffs>,
    item_rpc: Option<cogzilla_tiff::RpcCoeffs>,
    sidecar_href: Option<&str>,
    nodata: Option<f64>,
) -> Arc<OpenedCog> {
    let mut cog = cog;
    if cog.index.rpc.is_none() {
        if let Some(rpc) = meta_rpc.or(item_rpc) {
            cog = ctx.store.with_rpc(&cog, rpc);
        } else if let Some(rpb_href) = sidecar_href
            && let Some(rpc) = load_rpb_sidecar_cached(ctx, rpb_href).await
        {
            cog = ctx.store.with_rpc(&cog, (*rpc).clone());
        }
    }
    ctx.store.with_nodata(&cog, nodata)
}

#[derive(Debug, Clone)]
struct OpenOneAssetOpts<'a> {
    slot_opt: &'a StacZarrSlotOpts,
    top_variable: Option<&'a str>,
    top_group: Option<&'a str>,
    top_sel: &'a [String],
    decode_times: bool,
    require_pinned: bool,
    cube_hint: Option<&'a [String]>,
    item_rpc: Option<cogzilla_tiff::RpcCoeffs>,
    sidecar_href: Option<&'a str>,
    nodata: Option<f64>,
}

async fn open_one_asset_for<S: CogBlockStore, B: ZarrByteStore>(
    ctx: &TilerContext<S>,
    zarr_store: &B,
    meta: &StacAssetMeta,
    opts: OpenOneAssetOpts<'_>,
) -> Result<StacRasterAsset<B>, TilerError> {
    let OpenOneAssetOpts {
        slot_opt,
        top_variable,
        top_group,
        top_sel,
        decode_times,
        require_pinned,
        cube_hint,
        item_rpc,
        sidecar_href,
        nodata,
    } = opts;
    match meta.format {
        AssetFormat::Cog => {
            let cog = ctx.open_cog(&meta.href).await.map_err(|e| match e {
                TilerError::Io(io) => asset_fetch_error(&meta.href, io),
                other => other,
            })?;
            let cog =
                apply_cog_nodata_and_rpc(ctx, cog, meta.rpc.clone(), item_rpc, sidecar_href, nodata)
                    .await;
            Ok(StacRasterAsset::Cog(cog))
        }
        AssetFormat::Zarr => {
            #[cfg(feature = "zarr")]
            {
                let kw_str = |key: &str| {
                    meta.open_kwargs
                        .as_ref()
                        .and_then(|kw| kw.get(key))
                        .and_then(|v| v.as_str())
                };
                let var_hint =
                    slot_opt.variable.as_deref().or_else(|| kw_str("variable")).or(top_variable);
                let grp_hint =
                    slot_opt.group.as_deref().or_else(|| kw_str("group")).or(top_group);
                let sel = if slot_opt.sel.is_empty() { top_sel } else { slot_opt.sel.as_slice() };
                let effective_cube_hint = if !meta.cube_data_variables.is_empty() {
                    Some(meta.cube_data_variables.as_slice())
                } else {
                    cube_hint
                };
                let opened = open_zarr_asset(
                    zarr_store,
                    &ctx.zarr_caches,
                    &meta.href,
                    &ZarrAssetOpenOpts {
                        variable_hint: var_hint,
                        group_hint: grp_hint,
                        sel,
                        bidx_0based: slot_opt.bidx_0based,
                        decode_times,
                        cube_vars_hint: effective_cube_hint,
                        require_pinned,
                    },
                )
                .await?;
                Ok(StacRasterAsset::Zarr(opened))
            }
            #[cfg(not(feature = "zarr"))]
            {
                let _ = (zarr_store, slot_opt, top_variable, top_group, top_sel, decode_times, require_pinned, cube_hint);
                Err(TilerError::NotImplemented(
                    "Zarr STAC assets require the `zarr` feature".into(),
                ))
            }
        }
    }
}

/// Options for [`open_stac_assets`] and [`open_multi_epoch_assets_with_store`].
#[derive(Debug, Clone, Copy)]
pub struct OpenStacAssetsOpts<'a> {
    /// Per-slot Zarr variable/group/selection options.
    pub slot_zarr_opts: &'a [StacZarrSlotOpts],
    /// Top-level Zarr variable hint.
    pub top_variable: Option<&'a str>,
    /// Top-level Zarr group hint.
    pub top_group: Option<&'a str>,
    /// Top-level Zarr `sel` fallback when a slot has no explicit `sel`.
    pub top_sel: &'a [String],
    /// Whether to decode CF time coordinates when opening Zarr assets.
    pub decode_times: bool,
    /// Require Zarr selectors to pin extra dimensions on open.
    pub require_pinned: bool,
    /// Optional raw expression string (used for asset selection and rewriting).
    pub expr_raw: Option<&'a str>,
    /// Optional nodata override.
    pub nodata: Option<f64>,
}

impl Default for OpenStacAssetsOpts<'_> {
    fn default() -> Self {
        Self {
            slot_zarr_opts: &[],
            top_variable: None,
            top_group: None,
            top_sel: &[],
            decode_times: true,
            require_pinned: true,
            expr_raw: None,
            nodata: None,
        }
    }
}

/// Resolve requested STAC asset names and open all referenced COG and Zarr assets concurrently
/// via `try_join_all` (works identically on native and `wasm32`).
pub async fn open_stac_assets<S: CogBlockStore + ZarrByteStore>(
    ctx: &TilerContext<S>,
    item: &StacItem,
    requested_assets: &[String],
    opts: &OpenStacAssetsOpts<'_>,
) -> Result<(Vec<String>, ResolvedAssets<S>, Option<String>), TilerError> {
    open_stac_assets_with_store(ctx, &ctx.store, item, requested_assets, opts).await
}

/// Like [`open_stac_assets`], binding opened Zarr assets to an explicit `zarr_store` (e.g. `Arc<S>`).
pub async fn open_stac_assets_with_store<S: CogBlockStore, B: ZarrByteStore>(
    ctx: &TilerContext<S>,
    zarr_store: &B,
    item: &StacItem,
    requested_assets: &[String],
    opts: &OpenStacAssetsOpts<'_>,
) -> Result<(Vec<String>, ResolvedAssets<B>, Option<String>), TilerError> {
    let OpenStacAssetsOpts {
        slot_zarr_opts,
        top_variable,
        top_group,
        top_sel,
        decode_times,
        require_pinned,
        expr_raw,
        nodata,
    } = *opts;
    let names = select_stac_asset_names(item, requested_assets, expr_raw)?;
    let cube_hint = (!item.cube_data_variables.is_empty()).then_some(item.cube_data_variables.as_slice());
    let default_slot = StacZarrSlotOpts::default();
    let mut metas = Vec::with_capacity(names.len());
    for (idx, name) in names.iter().enumerate() {
        let meta = item.assets.get(name).ok_or_else(|| {
            TilerError::NotFound(format!(
                "STAC asset '{name}' not found (available: {:?})",
                item.assets.keys().collect::<Vec<_>>()
            ))
        })?;
        metas.push((meta, slot_zarr_opts.get(idx).unwrap_or(&default_slot)));
    }
    let resolved_vec = try_join_all(metas.into_iter().map(|(meta, slot_opt)| {
        open_one_asset_for(
            ctx,
            zarr_store,
            meta,
            OpenOneAssetOpts {
                slot_opt,
                top_variable,
                top_group,
                top_sel,
                decode_times,
                require_pinned,
                cube_hint,
                item_rpc: item.item_rpc.clone(),
                sidecar_href: item.rpc_sidecar_href.as_deref(),
                nodata,
            },
        )
    }))
    .await?;
    let rewritten_expr = expr_raw.map(|expr| rewrite_stac_expr(expr, &names)).transpose()?;
    Ok((names, ResolvedAssets::from_vec(resolved_vec), rewritten_expr))
}

/// Concurrently open all selected COG/Zarr assets across `1..=4` epochs via `try_join_all`.
pub async fn open_multi_epoch_assets<S: CogBlockStore + ZarrByteStore>(
    ctx: &TilerContext<S>,
    items: &[Arc<StacItem>],
    plan: &MultiEpochPlan,
    top_variable: Option<&str>,
    top_group: Option<&str>,
    nodata: Option<f64>,
) -> Result<ResolvedAssets<S>, TilerError> {
    open_multi_epoch_assets_with_store(
        ctx,
        &ctx.store,
        items,
        plan,
        &OpenStacAssetsOpts {
            top_variable,
            top_group,
            nodata,
            ..Default::default()
        },
    )
    .await
}

/// Concurrently open all selected COG/Zarr assets across `1..=4` epochs using full [`OpenStacAssetsOpts`]
/// and an explicit `zarr_store` (e.g. `Arc<S>`).
pub async fn open_multi_epoch_assets_with_store<S: CogBlockStore, B: ZarrByteStore>(
    ctx: &TilerContext<S>,
    zarr_store: &B,
    items: &[Arc<StacItem>],
    plan: &MultiEpochPlan,
    opts: &OpenStacAssetsOpts<'_>,
) -> Result<ResolvedAssets<B>, TilerError> {
    let mut metas = Vec::with_capacity(plan.selections.len());
    for sel in &plan.selections {
        let item = &items[sel.epoch_1based - 1];
        let meta = item.assets.get(&sel.asset_name).ok_or_else(|| {
            TilerError::NotFound(format!(
                "STAC asset '{}' not found in epoch t{}",
                sel.asset_name, sel.epoch_1based
            ))
        })?;
        let cube_hint = (!item.cube_data_variables.is_empty()).then_some(item.cube_data_variables.as_slice());
        metas.push((
            meta,
            &sel.zarr_opts,
            cube_hint,
            item.item_rpc.clone(),
            item.rpc_sidecar_href.as_deref(),
        ));
    }
    let resolved_vec = try_join_all(metas.into_iter().map(
        |(meta, slot_opt, cube_hint, item_rpc, sidecar_href)| {
            open_one_asset_for(
                ctx,
                zarr_store,
                meta,
                OpenOneAssetOpts {
                    slot_opt,
                    top_variable: opts.top_variable,
                    top_group: opts.top_group,
                    top_sel: opts.top_sel,
                    decode_times: opts.decode_times,
                    require_pinned: opts.require_pinned,
                    cube_hint,
                    item_rpc,
                    sidecar_href,
                    nodata: opts.nodata,
                },
            )
        },
    ))
    .await?;
    Ok(ResolvedAssets::from_vec(resolved_vec))
}

#[inline]
pub(crate) fn selection_slot_count(
    sel: &EpochAssetSelection,
    band_count: u16,
    asset_as_band: bool,
) -> usize {
    match &sel.explicit_bidx {
        Some(b) => b.len(),
        None if asset_as_band => 1,
        None => band_count.max(1) as usize,
    }
}

/// Compute the 1-based epoch index of each post-expansion slot returned by [`finalize_multi_epoch_expr`].
pub fn multi_epoch_slot_epochs<S: ByteStore>(
    plan: &MultiEpochPlan,
    pre_expansion_assets: &[StacRasterAsset<S>],
    asset_as_band: bool,
) -> Vec<usize> {
    let mut out = Vec::with_capacity(plan.selections.len());
    for (sel, asset) in plan.selections.iter().zip(pre_expansion_assets) {
        let count = selection_slot_count(sel, asset.band_count(), asset_as_band);
        out.extend(std::iter::repeat_n(sel.epoch_1based, count));
    }
    out
}

/// Finalized multi-epoch expression assets, optional expanded slot bands, rewritten expression,
/// and per-slot descriptions.
pub type FinalizedMultiEpochExpr<S> =
    (Vec<StacRasterAsset<S>>, Option<Vec<u16>>, Option<String>, Vec<String>);

/// Finalize slot expansion and exact `b1..bN` expression rewriting once all multi-epoch
/// assets have been opened and their actual band counts are known.
pub fn finalize_multi_epoch_expr<S: ByteStore>(
    items: &[Arc<StacItem>],
    plan: &MultiEpochPlan,
    assets: Vec<StacRasterAsset<S>>,
    expr_raw: Option<&str>,
    asset_as_band: bool,
) -> Result<FinalizedMultiEpochExpr<S>, TilerError> {
    if assets.len() != plan.selections.len() {
        return Err(TilerError::BadRequest("multi-epoch asset count mismatch".into()));
    }
    let mut picked: Vec<Vec<u16>> = Vec::with_capacity(assets.len());
    for (sel, asset) in plan.selections.iter().zip(&assets) {
        let nb = asset.band_count();
        let bands = match &sel.explicit_bidx {
            Some(b) => {
                if let Some(&bad_b) = b.iter().find(|&&v| v == 0 || v > nb) {
                    return Err(TilerError::BadRequest(format!(
                        "band {bad_b} out of range for 't{}:{}' (dataset has {nb} bands)",
                        sel.epoch_1based, sel.asset_name
                    )));
                }
                b.clone()
            }
            None if asset_as_band => {
                if nb != 1 {
                    return Err(TilerError::BadRequest(format!(
                        "Can't use `asset_as_band` for multibands asset ('t{}:{}' gives {nb} bands)",
                        sel.epoch_1based, sel.asset_name
                    )));
                }
                vec![1]
            }
            None => (1..=nb).collect(),
        };
        picked.push(bands);
    }

    let total_slots: usize = picked.iter().map(Vec::len).sum();
    if total_slots > MAX_STAC_EXPR_SLOTS {
        return Err(TilerError::BadRequest(format!(
            "{total_slots} bands across STAC epochs exceed maximum {MAX_STAC_EXPR_SLOTS} slots; select fewer assets or use |bidx="
        )));
    }
    if expr_raw.is_none() && total_slots > 15 {
        return Err(TilerError::BadRequest(format!(
            "{total_slots} bands across STAC epochs exceed the 15 output bands allowed without 'expression'"
        )));
    }

    let mut at = 0usize;
    let offsets: Vec<usize> = picked
        .iter()
        .map(|b| {
            let off = at;
            at += b.len();
            off
        })
        .collect();

    let mut slot_descriptions = Vec::with_capacity(total_slots);
    for (sel, bands) in plan.selections.iter().zip(&picked) {
        for &b in bands {
            if asset_as_band {
                slot_descriptions.push(format!("t{}:{}", sel.epoch_1based, sel.asset_name));
            } else {
                slot_descriptions.push(format!("t{}:{}_b{b}", sel.epoch_1based, sel.asset_name));
            }
        }
    }

    let rewritten_expr = if let Some(expr) = expr_raw {
        let (rw, _) = scan_and_rewrite_multi_epoch_expr(expr, items, |tok| match tok {
            EpochToken::Asset { epoch, asset, band } => {
                let idx = plan
                    .selections
                    .iter()
                    .position(|s| s.epoch_1based == *epoch && s.asset_name == *asset)
                    .ok_or_else(|| {
                        TilerError::BadRequest(format!("asset 't{epoch}_{asset}' not in selections"))
                    })?;
                let k = band.unwrap_or(1);
                let pos = picked[idx]
                    .iter()
                    .position(|&b| usize::from(b) == k)
                    .ok_or_else(|| {
                        TilerError::BadRequest(format!(
                            "band {k} of 't{epoch}:{asset}' is out of range or not read"
                        ))
                    })?;
                Ok(offsets[idx] + pos + 1)
            }
            EpochToken::Positional { epoch, band } => {
                let mut epoch_slots = Vec::new();
                for (idx, s) in plan.selections.iter().enumerate() {
                    if s.epoch_1based == *epoch {
                        for pos in 0..picked[idx].len() {
                            epoch_slots.push(offsets[idx] + pos + 1);
                        }
                    }
                }
                epoch_slots.get(band - 1).copied().ok_or_else(|| {
                    TilerError::BadRequest(format!(
                        "band t{epoch}_b{band} out of range (epoch t{epoch} has {} bands)",
                        epoch_slots.len()
                    ))
                })
            }
        })?;
        Some(rw)
    } else {
        None
    };

    if picked.iter().all(|b| b.as_slice() == [1]) {
        return Ok((assets, None, rewritten_expr, slot_descriptions));
    }
    let mut expanded_assets = Vec::with_capacity(total_slots);
    let mut slot_bands = Vec::with_capacity(total_slots);
    for (asset, bands) in assets.into_iter().zip(picked) {
        for b in bands {
            expanded_assets.push(asset.clone());
            slot_bands.push(b);
        }
    }
    Ok((expanded_assets, Some(slot_bands), rewritten_expr, slot_descriptions))
}

#[cfg(test)]
mod rpb_cache_tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use bytes::Bytes;
    use cogzilla_io::{ByteStore, IoError, MemoryByteStore, RangeResponse};

    use super::*;

    #[derive(Clone)]
    struct CountingStore {
        inner: MemoryByteStore,
        get_bytes_calls: Arc<AtomicUsize>,
    }

    impl ByteStore for CountingStore {
        async fn get_range(
            &self,
            uri: &str,
            offset: u64,
            length: u64,
        ) -> Result<RangeResponse, IoError> {
            self.inner.get_range(uri, offset, length).await
        }

        async fn get_suffix(
            &self,
            uri: &str,
            suffix_len: u64,
        ) -> Result<Option<RangeResponse>, IoError> {
            self.inner.get_suffix(uri, suffix_len).await
        }

        async fn get_size(&self, uri: &str) -> Result<Option<u64>, IoError> {
            self.inner.get_size(uri).await
        }

        async fn get_bytes_capped(&self, uri: &str, max_bytes: usize) -> Result<Bytes, IoError> {
            self.get_bytes_calls.fetch_add(1, Ordering::Relaxed);
            self.inner.get_bytes_capped(uri, max_bytes).await
        }
    }

    impl CogBlockStore for CountingStore {}

    const SAMPLE_RPB: &str = r#"
satId = "WV02";
SpecId = "RPC00B";
BEGIN_GROUP = IMAGE
    errBias = 1.2;
    errRand = 0.4;
    lineOffset = 500.0;
    sampOffset = 500.0;
    latOffset = 37.75;
    longOffset = -122.25;
    heightOffset = 100.0;
    lineScale = 500.0;
    sampScale = 500.0;
    latScale = 0.05;
    longScale = 0.05;
    heightScale = 500.0;
    lineNumCoef = (0, 0, -1, 0.02, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    lineDenCoef = (1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    sampNumCoef = (0, 1, 0, 0.05, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    sampDenCoef = (1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
END_GROUP = IMAGE
END;
"#;

    #[tokio::test]
    async fn rpb_sidecar_cache_avoids_repeat_fetches_and_clears_cleanly() {
        let calls = Arc::new(AtomicUsize::new(0));
        let inner = MemoryByteStore::new();
        let href = "mem://scene/item.RPB";
        inner.insert(href, SAMPLE_RPB.as_bytes());
        let store = CountingStore {
            inner,
            get_bytes_calls: Arc::clone(&calls),
        };
        let ctx = TilerContext::new(store, 1024 * 1024);

        let first = load_rpb_sidecar_cached(&ctx, href)
            .await
            .expect("valid RPB sidecar");
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert_eq!(ctx.catalog_caches.rpb_cache.len(), 1);

        // Repeat requests hit rpb_cache with zero additional store fetches.
        for _ in 0..5 {
            let hit = load_rpb_sidecar_cached(&ctx, href)
                .await
                .expect("cached RPB sidecar");
            assert!(Arc::ptr_eq(&first, &hit));
        }
        assert_eq!(calls.load(Ordering::Relaxed), 1);

        // Clearing catalog_caches evicts the cached RPB and forces a fresh fetch.
        ctx.catalog_caches.clear();
        assert!(ctx.catalog_caches.rpb_cache.is_empty());

        let reloaded = load_rpb_sidecar_cached(&ctx, href)
            .await
            .expect("reloaded RPB sidecar");
        assert_eq!(calls.load(Ordering::Relaxed), 2);
        assert_eq!(*first, *reloaded);
    }
}
