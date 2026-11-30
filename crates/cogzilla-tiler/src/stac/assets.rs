//! Format-polymorphic STAC raster asset handles (`Cog(Arc<OpenedCog>) | Zarr(Arc<dyn ZarrAssetHandle>)`)
//! and concurrent multi-asset / multi-epoch opening over any [`CogBlockStore`].

use std::sync::Arc;

use cogzilla_io::OpenedCog;
use cogzilla_raster::SampleType;
use futures_util::future::try_join_all;

use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::error::{TilerError, asset_fetch_error};
use crate::ortho::{OrthoOptions, cog_wgs84_bounds_with_ortho};
use crate::stac::item::{
    AssetFormat, EpochAssetSelection, EpochToken, MAX_STAC_EXPR_SLOTS, MultiEpochPlan,
    StacAssetMeta, StacItem, StacZarrSlotOpts, rewrite_stac_expr,
    scan_and_rewrite_multi_epoch_expr, select_stac_asset_names,
};
use crate::zarr_seam::ZarrAssetHandle;

/// Format-polymorphic raster handle resolved for STAC items (#715, #856).
#[derive(Clone)]
pub enum StacRasterAsset {
    Cog(Arc<OpenedCog>),
    Zarr(Arc<dyn ZarrAssetHandle>),
}

impl StacRasterAsset {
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
            Self::Zarr(z) => z.info().band_count.max(1),
        }
    }

    pub fn sample_type(&self) -> SampleType {
        match self {
            Self::Cog(cog) => cog.index.full_res().sample_type,
            Self::Zarr(z) => z.info().sample_type,
        }
    }

    pub fn as_cog(&self) -> Option<&Arc<OpenedCog>> {
        match self {
            Self::Cog(c) => Some(c),
            Self::Zarr(_) => None,
        }
    }

    pub fn as_zarr(&self) -> Option<&Arc<dyn ZarrAssetHandle>> {
        match self {
            Self::Zarr(z) => Some(z),
            Self::Cog(_) => None,
        }
    }

    pub fn wgs84_bounds_with_ortho<S: CogBlockStore>(
        &self,
        ctx: &TilerContext<S>,
        ortho: &OrthoOptions,
    ) -> Result<[f64; 4], TilerError> {
        match self {
            Self::Cog(cog) => cog_wgs84_bounds_with_ortho(ctx, cog, ortho),
            Self::Zarr(z) => Ok(z.info().bounds_wgs84),
        }
    }
}

/// Result of opening requested STAC assets: pure-COG preserves the zero-overhead fast path,
/// while Zarr or mixed COG+Zarr items share the format-polymorphic plane/sampling pipeline.
#[derive(Clone)]
pub enum ResolvedAssets {
    AllCog(Vec<Arc<OpenedCog>>),
    Mixed(Vec<StacRasterAsset>),
}

impl ResolvedAssets {
    pub(crate) fn from_vec(vec: Vec<StacRasterAsset>) -> Self {
        if vec.iter().all(|a| matches!(a, StacRasterAsset::Cog(_))) {
            Self::AllCog(
                vec.into_iter()
                    .filter_map(|a| match a {
                        StacRasterAsset::Cog(c) => Some(c),
                        StacRasterAsset::Zarr(_) => None,
                    })
                    .collect(),
            )
        } else {
            Self::Mixed(vec)
        }
    }

    pub fn as_polymorphic(&self) -> Vec<StacRasterAsset> {
        match self {
            Self::AllCog(v) => v.iter().cloned().map(StacRasterAsset::Cog).collect(),
            Self::Mixed(v) => v.clone(),
        }
    }

    pub fn into_raster_assets(self) -> Vec<StacRasterAsset> {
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

async fn open_one_asset<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    meta: &StacAssetMeta,
    slot_opt: &StacZarrSlotOpts,
    top_variable: Option<&str>,
    top_group: Option<&str>,
) -> Result<StacRasterAsset, TilerError> {
    match meta.format {
        AssetFormat::Cog => {
            let cog = ctx.open_cog(&meta.href).await.map_err(|e| match e {
                TilerError::Io(io) => asset_fetch_error(&meta.href, io),
                other => other,
            })?;
            Ok(StacRasterAsset::Cog(cog))
        }
        AssetFormat::Zarr => {
            let opener = ctx.zarr_opener().ok_or_else(|| {
                TilerError::NotImplemented(
                    "Zarr STAC asset encountered, but no ZarrAssetOpener is registered on TilerContext"
                        .into(),
                )
            })?;
            let kw_str = |key: &str| {
                meta.open_kwargs
                    .as_ref()
                    .and_then(|kw| kw.get(key))
                    .and_then(|v| v.as_str())
            };
            let var_hint = slot_opt.variable.as_deref().or_else(|| kw_str("variable")).or(top_variable);
            let grp_hint = slot_opt.group.as_deref().or_else(|| kw_str("group")).or(top_group);
            let handle = opener
                .open_zarr_asset(&ctx.store, &meta.href, var_hint, grp_hint)
                .await?;
            Ok(StacRasterAsset::Zarr(handle))
        }
    }
}

/// Resolve requested STAC asset names and open all referenced COG and Zarr assets concurrently
/// via `try_join_all` (works identically on native and `wasm32`).
#[allow(clippy::too_many_arguments)]
pub async fn open_stac_assets<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    item: &StacItem,
    requested_assets: &[String],
    slot_zarr_opts: &[StacZarrSlotOpts],
    top_variable: Option<&str>,
    top_group: Option<&str>,
    expr_raw: Option<&str>,
    _nodata: Option<f32>,
) -> Result<(Vec<String>, ResolvedAssets, Option<String>), TilerError> {
    let names = select_stac_asset_names(item, requested_assets, expr_raw)?;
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
    let resolved_vec = try_join_all(
        metas
            .into_iter()
            .map(|(meta, slot_opt)| open_one_asset(ctx, meta, slot_opt, top_variable, top_group)),
    )
    .await?;
    let rewritten_expr = expr_raw.map(|expr| rewrite_stac_expr(expr, &names)).transpose()?;
    Ok((names, ResolvedAssets::from_vec(resolved_vec), rewritten_expr))
}

/// Concurrently open all selected COG/Zarr assets across `1..=4` epochs via `try_join_all`.
pub async fn open_multi_epoch_assets<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    items: &[Arc<StacItem>],
    plan: &MultiEpochPlan,
    top_variable: Option<&str>,
    top_group: Option<&str>,
    _nodata: Option<f32>,
) -> Result<ResolvedAssets, TilerError> {
    let mut metas = Vec::with_capacity(plan.selections.len());
    for sel in &plan.selections {
        let item = &items[sel.epoch_1based - 1];
        let meta = item.assets.get(&sel.asset_name).ok_or_else(|| {
            TilerError::NotFound(format!(
                "STAC asset '{}' not found in epoch t{}",
                sel.asset_name, sel.epoch_1based
            ))
        })?;
        metas.push((meta, &sel.zarr_opts));
    }
    let resolved_vec = try_join_all(
        metas
            .into_iter()
            .map(|(meta, slot_opt)| open_one_asset(ctx, meta, slot_opt, top_variable, top_group)),
    )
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
pub fn multi_epoch_slot_epochs(
    plan: &MultiEpochPlan,
    pre_expansion_assets: &[StacRasterAsset],
    asset_as_band: bool,
) -> Vec<usize> {
    let mut out = Vec::with_capacity(plan.selections.len());
    for (sel, asset) in plan.selections.iter().zip(pre_expansion_assets) {
        let count = selection_slot_count(sel, asset.band_count(), asset_as_band);
        out.extend(std::iter::repeat_n(sel.epoch_1based, count));
    }
    out
}

/// Finalize slot expansion and exact `b1..bN` expression rewriting once all multi-epoch
/// assets have been opened and their actual band counts are known.
pub fn finalize_multi_epoch_expr(
    items: &[Arc<StacItem>],
    plan: &MultiEpochPlan,
    assets: Vec<StacRasterAsset>,
    expr_raw: Option<&str>,
    asset_as_band: bool,
) -> Result<(Vec<StacRasterAsset>, Option<Vec<u16>>, Option<String>, Vec<String>), TilerError> {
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
            "{total_slots} bands across STAC epochs exceed the 15 output bands allowed without ?expression="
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
