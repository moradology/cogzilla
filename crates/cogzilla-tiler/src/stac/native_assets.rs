//! Bounded STAC item caching ([`BoundedStacCache`]), [`NativeStacAsset`] handle,
//! and COG/Zarr asset opening helpers generic over [`CogBlockStore`].

use std::sync::Arc;

use cogzilla_io::{ByteStore, OpenedCog};
use cogzilla_raster::SampleType;

use crate::block_store::{CogBlockStore, next_block_store_cog_id};
use crate::cog::TilerContext;
use crate::error::{TilerError, asset_fetch_error};
use crate::ortho::{OrthoOptions, cog_tms_zoom_range_with_ortho, cog_wgs84_bounds_with_ortho};
use crate::stac::assets::selection_slot_count;
use crate::stac::item::{
    AssetFormat, BoundedStacCache, StacAssetMeta, StacItem, StacZarrSlotOpts,
    load_stac_item_with_cache,
};
#[cfg(feature = "zarr")]
use crate::zarr::{OpenedZarrAsset, zarr_zoom_range};

/// Asset CRS, dimensions, WGS84 bounds, overview factor, optional EPSG, and optional native bounds.
pub type AssetCrsAndBounds =
    (cogzilla_proj::CrsModel, u32, u32, [f64; 4], f64, Option<u16>, Option<[f64; 4]>);

/// Format-polymorphic raster handle (`Cog` or `Zarr`) shared across `/stac/*` routes.
#[derive(Debug, Clone)]
pub enum NativeStacAsset<S: ByteStore = cogzilla_io::CogStore> {
    Cog(Arc<OpenedCog>),
    #[cfg(feature = "zarr")]
    Zarr(Arc<OpenedZarrAsset<Arc<S>>>),
    #[cfg(not(feature = "zarr"))]
    #[doc(hidden)]
    _Phantom(std::marker::PhantomData<S>, std::convert::Infallible),
}

impl<S: ByteStore> NativeStacAsset<S> {
    pub fn band_count(&self) -> u16 {
        match self {
            Self::Cog(cog) => {
                crate::stac::StacRasterAsset::<Arc<S>>::Cog(Arc::clone(cog)).band_count()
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

    pub fn wgs84_bounds_with_ortho<T: CogBlockStore>(
        &self,
        ctx: &TilerContext<T>,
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

    pub fn to_tiler_asset(&self) -> crate::stac::StacRasterAsset<Arc<S>> {
        match self {
            Self::Cog(cog) => crate::stac::StacRasterAsset::Cog(Arc::clone(cog)),
            #[cfg(feature = "zarr")]
            Self::Zarr(z) => crate::stac::StacRasterAsset::Zarr(Arc::clone(z)),
            #[cfg(not(feature = "zarr"))]
            Self::_Phantom(_, never) => match *never {},
        }
    }

    pub fn crs_and_bounds_with_ortho<T: CogBlockStore>(
        &self,
        ctx: &TilerContext<T>,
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

    pub fn zoom_range<T: CogBlockStore>(
        &self,
        ctx: &TilerContext<T>,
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
#[derive(Debug, Clone)]
pub enum NativeResolvedAssets<S: ByteStore = cogzilla_io::CogStore> {
    AllCog(Vec<Arc<OpenedCog>>),
    Mixed(Vec<NativeStacAsset<S>>),
}

impl<S: ByteStore> NativeResolvedAssets<S> {
    pub fn from_vec(vec: Vec<NativeStacAsset<S>>) -> Self {
        if vec.iter().all(|a| matches!(a, NativeStacAsset::Cog(_))) {
            Self::AllCog(
                vec.into_iter()
                    .filter_map(|a| match a {
                        NativeStacAsset::Cog(c) => Some(c),
                        #[cfg(feature = "zarr")]
                        NativeStacAsset::Zarr(_) => None,
                        #[cfg(not(feature = "zarr"))]
                        NativeStacAsset::_Phantom(_, never) => match never {},
                    })
                    .collect(),
            )
        } else {
            Self::Mixed(vec)
        }
    }

    pub fn as_polymorphic(&self) -> Vec<NativeStacAsset<S>> {
        match self {
            Self::AllCog(v) => v.iter().cloned().map(NativeStacAsset::Cog).collect(),
            Self::Mixed(v) => v.clone(),
        }
    }

    pub fn into_raster_assets(self) -> Vec<NativeStacAsset<S>> {
        match self {
            Self::AllCog(v) => v.into_iter().map(NativeStacAsset::Cog).collect(),
            Self::Mixed(v) => v,
        }
    }
}

/// Load (or fetch from bounded LRU cache) a STAC Item JSON from local disk, HTTP(S), S3, GCS, or Azure,
/// revalidating local files on `stat` change and remote items after the 60 s catalog TTL.
pub async fn load_stac_item_cached<S: ByteStore>(
    cache: &BoundedStacCache,
    store: &S,
    uri: &str,
) -> Result<Arc<StacItem>, TilerError> {
    load_stac_item_with_cache(cache, store, uri).await
}

/// Open a single STAC COG asset with optional RPC metadata / `.rpb` sidecar and nodata override.
pub async fn open_stac_cog_asset<S: CogBlockStore>(
    store: &S,
    meta: &StacAssetMeta,
    item_rpc: Option<cogzilla_tiff::RpcCoeffs>,
    sidecar_href: Option<&str>,
    nodata: Option<f64>,
) -> Result<Arc<OpenedCog>, TilerError> {
    let mut cog = store
        .open_cog(&meta.href, next_block_store_cog_id())
        .await
        .map_err(|e| asset_fetch_error(&meta.href, e))?;
    if cog.index.rpc.is_none() {
        if let Some(rpc) = meta.rpc.clone().or(item_rpc) {
            cog = store.with_rpc(&cog, rpc);
        } else if let Some(rpb_href) = sidecar_href
            && let Ok(bytes) = store.get_bytes_capped(rpb_href, 256 * 1024).await
            && let Some(rpc) = cogzilla_tiff::rpc::parse_rpc_rpb(&String::from_utf8_lossy(&bytes))
        {
            cog = store.with_rpc(&cog, rpc);
        }
    }
    Ok(store.with_nodata(&cog, nodata))
}

/// Resolved STAC Zarr open parameters: `(variable, group, sel, bidx_0based, cube_hint)`.
pub type ResolvedStacZarrOpenParams =
    (Option<String>, Option<String>, Vec<String>, Option<u64>, Option<Vec<String>>);

/// Resolve effective Zarr open arguments (`variable`, `group`, `sel`, `cube_hint`) from STAC
/// asset metadata, per-slot overrides, and top-level query defaults.
pub fn resolve_stac_zarr_open_params(
    meta: &StacAssetMeta,
    slot_opt: StacZarrSlotOpts,
    top_variable: Option<String>,
    top_group: Option<String>,
    top_sel: Vec<String>,
    cube_hint: Option<Vec<String>>,
) -> ResolvedStacZarrOpenParams {
    let kw_str = |key: &str| {
        meta.open_kwargs
            .as_ref()
            .and_then(|kw| kw.get(key))
            .and_then(|v| v.as_str())
            .map(str::to_string)
    };
    let var_hint = slot_opt.variable.or_else(|| kw_str("variable")).or(top_variable);
    let grp_hint = slot_opt.group.or_else(|| kw_str("group")).or(top_group);
    let sel = if slot_opt.sel.is_empty() { top_sel } else { slot_opt.sel };
    let effective_cube_hint = if !meta.cube_data_variables.is_empty() {
        Some(meta.cube_data_variables.clone())
    } else {
        cube_hint
    };
    (var_hint, grp_hint, sel, slot_opt.bidx_0based, effective_cube_hint)
}

struct NativeOpenSlot {
    meta: StacAssetMeta,
    slot_opt: StacZarrSlotOpts,
    cube_hint: Option<Vec<String>>,
    item_rpc: Option<cogzilla_tiff::RpcCoeffs>,
    sidecar: Option<String>,
}

#[cfg(feature = "zarr")]
#[derive(Debug, Clone, Copy)]
struct NativeZarrOpenOpts<'a> {
    top_variable: Option<&'a str>,
    top_group: Option<&'a str>,
    top_sel: &'a [String],
    decode_times: bool,
    nodata: Option<f64>,
    require_pinned: bool,
}

#[cfg(feature = "zarr")]
async fn open_native_slots_with_zarr<S: CogBlockStore, F, Fut>(
    store: &Arc<S>,
    slots: Vec<NativeOpenSlot>,
    opts: NativeZarrOpenOpts<'_>,
    open_zarr: F,
) -> Result<NativeResolvedAssets<S>, TilerError>
where
    F: Fn(
            Arc<S>,
            String,
            Option<String>,
            Option<String>,
            Vec<String>,
            Option<u64>,
            bool,
            Option<Vec<String>>,
            bool,
        ) -> Fut
        + Clone,
    Fut: std::future::Future<Output = Result<Arc<OpenedZarrAsset<Arc<S>>>, TilerError>>,
{
    let NativeZarrOpenOpts {
        top_variable,
        top_group,
        top_sel,
        decode_times,
        nodata,
        require_pinned,
    } = opts;
    let futs = slots.into_iter().map(|slot| {
        let store_c = Arc::clone(store);
        let top_var = top_variable.map(str::to_string);
        let top_grp = top_group.map(str::to_string);
        let top_s = top_sel.to_vec();
        let open_z = open_zarr.clone();
        Box::pin(async move {
            match slot.meta.format {
                AssetFormat::Cog => open_stac_cog_asset(
                    store_c.as_ref(), &slot.meta, slot.item_rpc, slot.sidecar.as_deref(), nodata,
                )
                .await
                .map(NativeStacAsset::Cog),
                AssetFormat::Zarr => {
                    let (v, g, s, bidx, ch) = resolve_stac_zarr_open_params(
                        &slot.meta, slot.slot_opt, top_var, top_grp, top_s, slot.cube_hint,
                    );
                    open_z(store_c, slot.meta.href, v, g, s, bidx, decode_times, ch, require_pinned)
                        .await
                        .map(NativeStacAsset::Zarr)
                }
            }
        })
    });
    Ok(NativeResolvedAssets::from_vec(
        Box::pin(futures_util::future::try_join_all(futs)).await?,
    ))
}

/// Open and resolve STAC assets for a single item using `open_zarr` for Zarr assets.
#[cfg(feature = "zarr")]
#[allow(clippy::too_many_arguments)]
pub async fn resolve_stac_assets_with_zarr<S: CogBlockStore, F, Fut>(
    store: &Arc<S>,
    item: &StacItem,
    requested_assets: &[String],
    slot_zarr_opts: &[StacZarrSlotOpts],
    top_variable: Option<&str>,
    top_group: Option<&str>,
    top_sel: &[String],
    decode_times: bool,
    expr_raw: Option<&str>,
    nodata: Option<f64>,
    require_pinned: bool,
    open_zarr: F,
) -> Result<(Vec<String>, NativeResolvedAssets<S>, Option<String>), TilerError>
where
    F: Fn(
            Arc<S>,
            String,
            Option<String>,
            Option<String>,
            Vec<String>,
            Option<u64>,
            bool,
            Option<Vec<String>>,
            bool,
        ) -> Fut
        + Clone,
    Fut: std::future::Future<Output = Result<Arc<OpenedZarrAsset<Arc<S>>>, TilerError>>,
{
    let names = crate::stac::item::select_stac_asset_names(item, requested_assets, expr_raw)?;
    let cube_hint = (!item.cube_data_variables.is_empty()).then(|| item.cube_data_variables.clone());
    let mut slots = Vec::with_capacity(names.len());
    for (idx, name) in names.iter().enumerate() {
        let meta = item
            .assets
            .get(name)
            .ok_or_else(|| {
                TilerError::NotFound(format!(
                    "STAC asset '{name}' not found (available: {:?})",
                    item.assets.keys().collect::<Vec<_>>()
                ))
            })?
            .clone();
        slots.push(NativeOpenSlot {
            meta,
            slot_opt: slot_zarr_opts.get(idx).cloned().unwrap_or_default(),
            cube_hint: cube_hint.clone(),
            item_rpc: item.item_rpc.clone(),
            sidecar: item.rpc_sidecar_href.clone(),
        });
    }
    let resolved = open_native_slots_with_zarr(
        store,
        slots,
        NativeZarrOpenOpts {
            top_variable,
            top_group,
            top_sel,
            decode_times,
            nodata,
            require_pinned,
        },
        open_zarr,
    )
    .await?;
    let rewritten_expr = expr_raw.map(|e| crate::stac::item::rewrite_stac_expr(e, &names)).transpose()?;
    Ok((names, resolved, rewritten_expr))
}

/// Open multi-epoch STAC assets for a [`crate::stac::MultiEpochPlan`] using `open_zarr` for Zarr assets.
#[cfg(feature = "zarr")]
#[allow(clippy::too_many_arguments)]
pub async fn open_multi_epoch_assets_with_zarr<S: CogBlockStore, F, Fut>(
    store: &Arc<S>,
    items: &[Arc<StacItem>],
    plan: &crate::stac::MultiEpochPlan,
    top_variable: Option<&str>,
    top_group: Option<&str>,
    top_sel: &[String],
    decode_times: bool,
    nodata: Option<f64>,
    require_pinned: bool,
    open_zarr: F,
) -> Result<NativeResolvedAssets<S>, TilerError>
where
    F: Fn(
            Arc<S>,
            String,
            Option<String>,
            Option<String>,
            Vec<String>,
            Option<u64>,
            bool,
            Option<Vec<String>>,
            bool,
        ) -> Fut
        + Clone,
    Fut: std::future::Future<Output = Result<Arc<OpenedZarrAsset<Arc<S>>>, TilerError>>,
{
    let mut slots = Vec::with_capacity(plan.selections.len());
    for sel in &plan.selections {
        let item = &items[sel.epoch_1based - 1];
        let meta = item
            .assets
            .get(&sel.asset_name)
            .ok_or_else(|| {
                TilerError::NotFound(format!(
                    "STAC asset '{}' not found in epoch t{}",
                    sel.asset_name, sel.epoch_1based
                ))
            })?
            .clone();
        slots.push(NativeOpenSlot {
            meta,
            slot_opt: sel.zarr_opts.clone(),
            cube_hint: (!item.cube_data_variables.is_empty()).then(|| item.cube_data_variables.clone()),
            item_rpc: item.item_rpc.clone(),
            sidecar: item.rpc_sidecar_href.clone(),
        });
    }
    open_native_slots_with_zarr(
        store,
        slots,
        NativeZarrOpenOpts {
            top_variable,
            top_group,
            top_sel,
            decode_times,
            nodata,
            require_pinned,
        },
        open_zarr,
    )
    .await
}

/// Finalized native multi-epoch assets, optional expanded slot bands, rewritten expression,
/// and per-slot descriptions.
pub type FinalizedNativeMultiEpochExpr =
    (Vec<NativeStacAsset>, Option<Vec<u16>>, Option<String>, Vec<String>);

/// Finalize a multi-epoch expression and expand [`NativeStacAsset`] slots when band expansion applies.
pub fn finalize_multi_epoch_expr_native(
    items: &[Arc<StacItem>],
    plan: &crate::stac::MultiEpochPlan,
    assets: Vec<NativeStacAsset>,
    expr_raw: Option<&str>,
    asset_as_band: bool,
) -> Result<FinalizedNativeMultiEpochExpr, TilerError> {
    if assets.len() != plan.selections.len() {
        return Err(TilerError::BadRequest("multi-epoch asset count mismatch".into()));
    }
    let tiler_assets: Vec<_> = assets.iter().map(NativeStacAsset::to_tiler_asset).collect();
    let (_, slot_bands, rw, descs) = crate::stac::finalize_multi_epoch_expr(
        items, plan, tiler_assets, expr_raw, asset_as_band,
    )?;
    if slot_bands.is_none() {
        return Ok((assets, None, rw, descs));
    }
    let mut expanded = Vec::with_capacity(descs.len());
    for (sel, asset) in plan.selections.iter().zip(assets) {
        let count = selection_slot_count(sel, asset.band_count(), asset_as_band);
        expanded.extend(std::iter::repeat_n(asset, count));
    }
    Ok((expanded, slot_bands, rw, descs))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn load_stac_item_cached_evicts_lru_without_clearing_warm_entries() {
        let cache = BoundedStacCache::new(4);
        let store = cogzilla_io::MemoryByteStore::new();
        for i in 0..5 {
            let uri = format!("https://example.com/native/{i}.json");
            let doc = serde_json::json!({ "type": "Feature", "id": format!("native-{i}"), "assets": {} });
            store.insert(&uri, doc.to_string().into_bytes());
        }

        for i in 0..4 {
            let uri = format!("https://example.com/native/{i}.json");
            let item = load_stac_item_cached(&cache, &store, &uri).await.unwrap();
            assert_eq!(item.id, format!("native-{i}"));
        }
        assert_eq!(cache.len(), 4);

        // Refresh entry 0 so entry 1 becomes LRU.
        let hit0 = load_stac_item_cached(&cache, &store, "https://example.com/native/0.json")
            .await
            .unwrap();
        assert_eq!(hit0.id, "native-0");

        // Loading the 5th entry must evict only entry 1.
        let item4 = load_stac_item_cached(&cache, &store, "https://example.com/native/4.json")
            .await
            .unwrap();
        assert_eq!(item4.id, "native-4");
        assert_eq!(cache.len(), 4);
        assert!(cache.contains_key("https://example.com/native/0.json"));
        assert!(!cache.contains_key("https://example.com/native/1.json"));
        assert!(cache.contains_key("https://example.com/native/2.json"));
        assert!(cache.contains_key("https://example.com/native/3.json"));
        assert!(cache.contains_key("https://example.com/native/4.json"));
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[tokio::test]
    async fn load_stac_item_cached_revalidates_local_file_on_inplace_modification() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "cogzilla-stac-native-reval-{}-{nanos}.json",
            std::process::id()
        ));
        let uri = path.to_str().unwrap();

        let v1 = serde_json::json!({
            "type": "Feature",
            "id": "native-v1",
            "assets": {
                "visual": { "href": "old.tif", "type": "image/tiff; application=geotiff" }
            }
        });
        std::fs::write(&path, v1.to_string()).unwrap();

        let cache = BoundedStacCache::new(16);
        let store = cogzilla_io::CogStore::new(1024 * 1024);

        let item1 = load_stac_item_cached(&cache, &store, uri).await.unwrap();
        assert_eq!(item1.id, "native-v1");
        assert!(item1.asset_href("visual").unwrap().ends_with("old.tif"));
        assert!(cache.has_validator(uri), "cached STAC item must retain a freshness validator");

        let v2 = serde_json::json!({
            "type": "Feature",
            "id": "native-v2-edited",
            "assets": {
                "visual": { "href": "new_updated.tif", "type": "image/tiff; application=geotiff" }
            }
        });
        std::fs::write(&path, v2.to_string()).unwrap();

        let item2 = load_stac_item_cached(&cache, &store, uri).await.unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(item2.id, "native-v2-edited");
        assert!(item2.asset_href("visual").unwrap().ends_with("new_updated.tif"));
    }
}
