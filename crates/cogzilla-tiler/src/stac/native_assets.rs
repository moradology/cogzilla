//! Native (`CogStore` + `DashMap`) STAC item caching, `NativeStacAsset` handle,
//! `ZarrAssetHandle` adapter over [`OpenedZarrAsset`], and COG/Zarr asset opening helpers.

use std::sync::Arc;

use cogzilla_io::OpenedCog;
use cogzilla_raster::SampleType;
use dashmap::DashMap;

use crate::cog::TilerContext;
use crate::error::{TilerError, asset_fetch_error};
use crate::ortho::{OrthoOptions, cog_tms_zoom_range_with_ortho, cog_wgs84_bounds_with_ortho};
use crate::stac::item::{
    MAX_STAC_JSON_BYTES, StacAssetMeta, StacItem, StacZarrSlotOpts, stac_item_from_json,
};
use crate::zarr::{
    OpenedZarrAsset, ZarrByteStore, compute_zarr_asset_stats_typed, query_zarr_point_value,
    sample_zarr_footprint, sample_zarr_plane, zarr_zoom_range,
};
use crate::zarr_seam::{BoxZarrFuture, ZarrAssetHandle};

pub type NativeOpenedZarrAsset = OpenedZarrAsset<Arc<cogzilla_io::CogStore>>;

/// Format-polymorphic native raster handle (`Cog` or `Zarr`) shared across `/stac/*` routes.
#[derive(Clone)]
pub enum NativeStacAsset {
    Cog(Arc<OpenedCog>),
    Zarr(Arc<NativeOpenedZarrAsset>),
}

impl NativeStacAsset {
    pub fn band_count(&self) -> u16 {
        match self {
            Self::Cog(cog) => crate::stac::StacRasterAsset::Cog(Arc::clone(cog)).band_count(),
            Self::Zarr(_) => 1,
        }
    }

    pub fn sample_type(&self) -> SampleType {
        match self {
            Self::Cog(cog) => cog.index.full_res().sample_type,
            Self::Zarr(z) => z.dtype,
        }
    }

    pub fn as_cog(&self) -> Option<&Arc<OpenedCog>> {
        match self {
            Self::Cog(c) => Some(c),
            Self::Zarr(_) => None,
        }
    }

    pub fn wgs84_bounds_with_ortho(
        &self,
        ctx: &TilerContext<cogzilla_io::CogStore>,
        ortho: &OrthoOptions,
    ) -> Result<[f64; 4], TilerError> {
        match self {
            Self::Cog(cog) => cog_wgs84_bounds_with_ortho(ctx, cog, ortho),
            Self::Zarr(z) => Ok(z.wgs84_bounds),
        }
    }

    pub fn to_tiler_asset(&self) -> crate::stac::StacRasterAsset {
        match self {
            Self::Cog(cog) => crate::stac::StacRasterAsset::Cog(Arc::clone(cog)),
            Self::Zarr(z) => {
                crate::stac::StacRasterAsset::Zarr(OpenedZarrHandle::into_arc(Arc::clone(z)))
            }
        }
    }

    pub fn crs_and_bounds_with_ortho(
        &self,
        ctx: &TilerContext<cogzilla_io::CogStore>,
        ortho: &OrthoOptions,
    ) -> Result<(cogzilla_proj::CrsModel, u32, u32, [f64; 4], f64, Option<u16>, Option<[f64; 4]>), TilerError> {
        match self {
            Self::Cog(cog) => {
                let crs = ctx.get_or_build_crs(cog)?;
                let full = cog.index.full_res();
                let wgs84 = cog_wgs84_bounds_with_ortho(ctx, cog, ortho)?;
                let coarsest = cog.index.ifds.last().unwrap();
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
            Self::Zarr(z) => {
                let w = z.meta.shape[z.dims.x_axis] as u32;
                let h = z.meta.shape[z.dims.y_axis] as u32;
                Ok((
                    z.geo.crs.model.clone(),
                    w,
                    h,
                    z.wgs84_bounds,
                    1.0,
                    z.geo.crs.epsg,
                    Some(z.geo.bounds),
                ))
            }
        }
    }

    pub fn zoom_range(
        &self,
        ctx: &TilerContext<cogzilla_io::CogStore>,
        tms: &cogzilla_tms::TmsDef,
        ortho: &OrthoOptions,
    ) -> Result<(u8, u8), TilerError> {
        match self {
            Self::Cog(cog) => cog_tms_zoom_range_with_ortho(ctx, cog, tms.id, ortho),
            Self::Zarr(z) => Ok(zarr_zoom_range(tms, z)),
        }
    }
}

/// Result of opening requested STAC assets: pure-COG preserves the zero-overhead fast path,
/// while Zarr or mixed COG+Zarr items share the format-polymorphic plane/sampling pipeline.
#[derive(Clone)]
pub enum NativeResolvedAssets {
    AllCog(Vec<Arc<OpenedCog>>),
    Mixed(Vec<NativeStacAsset>),
}

impl NativeResolvedAssets {
    pub fn from_vec(vec: Vec<NativeStacAsset>) -> Self {
        if vec.iter().all(|a| matches!(a, NativeStacAsset::Cog(_))) {
            Self::AllCog(
                vec.into_iter()
                    .filter_map(|a| match a {
                        NativeStacAsset::Cog(c) => Some(c),
                        NativeStacAsset::Zarr(_) => None,
                    })
                    .collect(),
            )
        } else {
            Self::Mixed(vec)
        }
    }

    pub fn as_polymorphic(&self) -> Vec<NativeStacAsset> {
        match self {
            Self::AllCog(v) => v.iter().cloned().map(NativeStacAsset::Cog).collect(),
            Self::Mixed(v) => v.clone(),
        }
    }

    pub fn into_raster_assets(self) -> Vec<NativeStacAsset> {
        match self {
            Self::AllCog(v) => v.into_iter().map(NativeStacAsset::Cog).collect(),
            Self::Mixed(v) => v,
        }
    }
}

/// Thin [`ZarrAssetHandle`] adapter over [`OpenedZarrAsset`] forwarding directly to
/// `cogzilla_tiler::zarr` primitives.
pub struct OpenedZarrHandle<S: ZarrByteStore>(pub Arc<OpenedZarrAsset<S>>);

impl<S: ZarrByteStore + 'static> OpenedZarrHandle<S> {
    pub fn into_arc(z: Arc<OpenedZarrAsset<S>>) -> Arc<dyn ZarrAssetHandle> {
        Arc::new(Self(z))
    }

    fn read_plane<'a>(
        &'a self,
        geobox: &'a cogzilla_tms::GeoBox,
        opts: &'a crate::ReadOpts,
        native_preview: bool,
    ) -> BoxZarrFuture<'a, Result<crate::RasterBuffer, TilerError>> {
        let z = Arc::clone(&self.0);
        let geobox = geobox.clone();
        let opts = opts.clone();
        Box::pin(async move {
            let plane = sample_zarr_plane(
                &z,
                geobox.bounds(),
                &geobox.crs,
                geobox.width,
                geobox.height,
                None,
                opts.resample,
                opts.nodata_override.map(|v| v as f32),
                opts.unscale,
                native_preview,
            )
            .await?;
            let mut alpha = vec![255u8; plane.len()];
            let mut all_valid = true;
            for (a, &v) in alpha.iter_mut().zip(plane.iter()) {
                if !v.is_finite() {
                    *a = 0;
                    all_valid = false;
                }
            }
            Ok(crate::RasterBuffer {
                geobox,
                storage: crate::RasterStorage::ContiguousChw {
                    bands: 1,
                    data: crate::RasterPlanes::from_f32_planes(&[plane.as_slice()]),
                },
                mask: if all_valid {
                    crate::RasterMask::AllValid
                } else {
                    crate::RasterMask::AlphaU8(alpha)
                },
                band_meta: vec![crate::BandMeta {
                    name: z.variable.clone(),
                    source_sample_type: z.dtype,
                    nodata: z.meta.fill_value,
                    ..Default::default()
                }],
            })
        })
    }
}

impl<S: ZarrByteStore + 'static> ZarrAssetHandle for OpenedZarrHandle<S> {
    fn info(&self) -> crate::DatasetInfo {
        crate::DatasetInfo {
            bounds_wgs84: self.0.wgs84_bounds,
            minzoom: 0,
            maxzoom: 18,
            width: self.0.geo.width,
            height: self.0.geo.height,
            band_count: 1,
            sample_type: self.0.dtype,
            nodata: self.0.meta.fill_value,
            band_descriptions: vec![self.0.variable.clone()],
        }
    }

    fn read<'a>(
        &'a self,
        geobox: &'a cogzilla_tms::GeoBox,
        opts: &'a crate::ReadOpts,
    ) -> BoxZarrFuture<'a, Result<crate::RasterBuffer, TilerError>> {
        self.read_plane(geobox, opts, false)
    }

    fn render<'a>(
        &'a self,
        geobox: &'a cogzilla_tms::GeoBox,
        plan: &'a crate::RenderPlan,
    ) -> BoxZarrFuture<'a, Result<crate::EncodedOutput, TilerError>> {
        let geobox = geobox.clone();
        let plan = plan.clone();
        Box::pin(async move {
            let buf = self.read_plane(&geobox, &crate::ReadOpts::default(), false).await?;
            crate::encode_raster_buffer(&buf, &plan)
        })
    }

    fn point<'a>(
        &'a self,
        lon: f64,
        lat: f64,
        opts: &'a crate::PointOpts,
    ) -> BoxZarrFuture<'a, Result<crate::PointResult, TilerError>> {
        let z = Arc::clone(&self.0);
        let unscale = opts.unscale;
        let nodata = opts.nodata_override;
        Box::pin(async move { query_zarr_point_value(&z, lon, lat, lon, lat, unscale, nodata).await })
    }

    fn statistics<'a>(
        &'a self,
        opts: &'a crate::DatasetStatsOpts,
    ) -> BoxZarrFuture<'a, Result<crate::DatasetStatistics, TilerError>> {
        let z = Arc::clone(&self.0);
        let opts = opts.clone();
        Box::pin(async move { compute_zarr_asset_stats_typed(None, None, &z, &opts).await })
    }

    fn native_grid(&self) -> Option<([f64; 4], cogzilla_proj::CrsModel)> {
        Some((self.0.geo.bounds, self.0.geo.crs.model.clone()))
    }

    fn footprint(
        &self,
        bbox: [f64; 4],
        crs: &cogzilla_proj::CrsModel,
        w: u32,
        h: u32,
        poly_mask: Option<&cogzilla_zonal::PolygonMask>,
    ) -> Option<Vec<bool>> {
        Some(sample_zarr_footprint(&self.0, bbox, crs, w, h, poly_mask))
    }

    fn read_native_preview<'a>(
        &'a self,
        geobox: &'a cogzilla_tms::GeoBox,
        opts: &'a crate::ReadOpts,
    ) -> BoxZarrFuture<'a, Result<crate::RasterBuffer, TilerError>> {
        self.read_plane(geobox, opts, true)
    }
}

/// Load (or fetch from lock-free cache) a STAC Item JSON from local disk, HTTP(S), S3, GCS, or Azure.
pub async fn load_stac_item_cached(
    cache: &DashMap<String, Arc<StacItem>, ahash::RandomState>,
    store: &cogzilla_io::CogStore,
    uri: &str,
) -> Result<Arc<StacItem>, TilerError> {
    cogzilla_io::check_uri_allowed(uri)?;
    if let Some(hit) = cache.get(uri) {
        return Ok(hit.clone());
    }
    let raw_bytes = store.fetch_uri_bytes(uri, MAX_STAC_JSON_BYTES).await?;
    let val: serde_json::Value = serde_json::from_slice(&raw_bytes)
        .map_err(|e| TilerError::BadRequest(format!("invalid STAC JSON: {e}")))?;
    let item = Arc::new(stac_item_from_json(&val, uri));
    if cache.len() >= 1024 {
        cache.clear();
    }
    cache.insert(uri.to_string(), item.clone());
    Ok(item)
}

/// Open a single STAC COG asset with optional RPC metadata / `.rpb` sidecar and nodata override.
pub async fn open_stac_cog_asset(
    store: &cogzilla_io::CogStore,
    meta: &StacAssetMeta,
    item_rpc: Option<cogzilla_tiff::RpcCoeffs>,
    sidecar_href: Option<&str>,
    nodata: Option<f32>,
) -> Result<Arc<OpenedCog>, TilerError> {
    let mut cog = store
        .open_uri(&meta.href)
        .await
        .map_err(|e| asset_fetch_error(&meta.href, e))?;
    if cog.index.rpc.is_none() {
        if let Some(rpc) = meta.rpc.clone().or(item_rpc) {
            cog = store.with_rpc(&cog, rpc);
        } else if let Some(rpb_href) = sidecar_href
            && let Ok(bytes) = store.fetch_uri_bytes(rpb_href, 256 * 1024).await
            && let Some(rpc) = cogzilla_tiff::RpcCoeffs::from_rpb(&String::from_utf8_lossy(&bytes))
        {
            cog = store.with_rpc(&cog, rpc);
        }
    }
    Ok(store.with_nodata(&cog, nodata))
}

/// Resolve effective Zarr open arguments (`variable`, `group`, `sel`, `cube_hint`) from STAC
/// asset metadata, per-slot overrides, and top-level query defaults.
pub fn resolve_stac_zarr_open_params(
    meta: &StacAssetMeta,
    slot_opt: StacZarrSlotOpts,
    top_variable: Option<String>,
    top_group: Option<String>,
    top_sel: Vec<String>,
    cube_hint: Option<Vec<String>>,
) -> (Option<String>, Option<String>, Vec<String>, Option<u64>, Option<Vec<String>>) {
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

/// Open and resolve STAC assets for a single item using `open_zarr` for Zarr assets.
#[allow(clippy::too_many_arguments)]
pub async fn resolve_stac_assets_with_zarr<F, Fut>(
    store: &Arc<cogzilla_io::CogStore>,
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
    open_zarr: F,
) -> Result<(Vec<String>, NativeResolvedAssets, Option<String>), TilerError>
where
    F: Fn(
            Arc<cogzilla_io::CogStore>,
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
    Fut: std::future::Future<Output = Result<Arc<NativeOpenedZarrAsset>, TilerError>>,
{
    let names = crate::stac::item::select_stac_asset_names(item, requested_assets, expr_raw)?;
    let cube_hint = (!item.cube_data_variables.is_empty()).then(|| item.cube_data_variables.clone());
    let mut futs = Vec::with_capacity(names.len());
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
        let store_c = Arc::clone(store);
        let slot_opt = slot_zarr_opts.get(idx).cloned().unwrap_or_default();
        let top_var = top_variable.map(str::to_string);
        let top_grp = top_group.map(str::to_string);
        let top_s = top_sel.to_vec();
        let cube_h = cube_hint.clone();
        let item_rpc = item.item_rpc.clone();
        let sidecar = item.rpc_sidecar_href.clone();
        let open_z = open_zarr.clone();
        futs.push(Box::pin(async move {
            match meta.format {
                crate::stac::item::AssetFormat::Cog => {
                    open_stac_cog_asset(&store_c, &meta, item_rpc, sidecar.as_deref(), nodata)
                        .await
                        .map(NativeStacAsset::Cog)
                }
                crate::stac::item::AssetFormat::Zarr => {
                    let (v, g, s, bidx, ch) =
                        resolve_stac_zarr_open_params(&meta, slot_opt, top_var, top_grp, top_s, cube_h);
                    open_z(store_c, meta.href, v, g, s, bidx, decode_times, ch, require_pinned)
                        .await
                        .map(NativeStacAsset::Zarr)
                }
            }
        }));
    }
    let resolved =
        NativeResolvedAssets::from_vec(Box::pin(futures_util::future::try_join_all(futs)).await?);
    let rewritten_expr = expr_raw
        .map(|e| crate::stac::item::rewrite_stac_expr(e, &names))
        .transpose()?;
    Ok((names, resolved, rewritten_expr))
}

/// Open multi-epoch STAC assets for a [`crate::stac::MultiEpochPlan`] using `open_zarr` for Zarr assets.
#[allow(clippy::too_many_arguments)]
pub async fn open_multi_epoch_assets_with_zarr<F, Fut>(
    store: &Arc<cogzilla_io::CogStore>,
    items: &[Arc<StacItem>],
    plan: &crate::stac::MultiEpochPlan,
    top_variable: Option<&str>,
    top_group: Option<&str>,
    top_sel: &[String],
    decode_times: bool,
    nodata: Option<f32>,
    require_pinned: bool,
    open_zarr: F,
) -> Result<NativeResolvedAssets, TilerError>
where
    F: Fn(
            Arc<cogzilla_io::CogStore>,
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
    Fut: std::future::Future<Output = Result<Arc<NativeOpenedZarrAsset>, TilerError>>,
{
    let mut futs = Vec::with_capacity(plan.selections.len());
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
        let cube_hint = (!item.cube_data_variables.is_empty()).then(|| item.cube_data_variables.clone());
        let store_c = Arc::clone(store);
        let slot_opt = sel.zarr_opts.clone();
        let top_var = top_variable.map(str::to_string);
        let top_grp = top_group.map(str::to_string);
        let top_s = top_sel.to_vec();
        let open_z = open_zarr.clone();
        futs.push(Box::pin(async move {
            match meta.format {
                crate::stac::item::AssetFormat::Cog => {
                    open_stac_cog_asset(&store_c, &meta, None, None, nodata)
                        .await
                        .map(NativeStacAsset::Cog)
                }
                crate::stac::item::AssetFormat::Zarr => {
                    let (v, g, s, bidx, ch) =
                        resolve_stac_zarr_open_params(&meta, slot_opt, top_var, top_grp, top_s, cube_hint);
                    open_z(store_c, meta.href, v, g, s, bidx, decode_times, ch, require_pinned)
                        .await
                        .map(NativeStacAsset::Zarr)
                }
            }
        }));
    }
    Ok(NativeResolvedAssets::from_vec(
        Box::pin(futures_util::future::try_join_all(futs)).await?,
    ))
}

/// Finalize a multi-epoch expression and expand [`NativeStacAsset`] slots when band expansion applies.
pub fn finalize_multi_epoch_expr_native(
    items: &[Arc<StacItem>],
    plan: &crate::stac::MultiEpochPlan,
    assets: Vec<NativeStacAsset>,
    expr_raw: Option<&str>,
    asset_as_band: bool,
) -> Result<(Vec<NativeStacAsset>, Option<Vec<u16>>, Option<String>, Vec<String>), TilerError> {
    if assets.len() != plan.selections.len() {
        return Err(TilerError::BadRequest("multi-epoch asset count mismatch".into()));
    }
    let tiler_assets: Vec<_> = assets.iter().map(NativeStacAsset::to_tiler_asset).collect();
    let (_, slot_bands, rw, descs) = crate::stac::finalize_multi_epoch_expr(
        items,
        plan,
        tiler_assets,
        expr_raw,
        asset_as_band,
    )?;
    if slot_bands.is_none() {
        return Ok((assets, None, rw, descs));
    }
    let mut expanded = Vec::with_capacity(descs.len());
    for (sel, asset) in plan.selections.iter().zip(assets) {
        let count = match &sel.explicit_bidx {
            Some(b) => b.len(),
            None if asset_as_band => 1,
            None => asset.band_count().max(1) as usize,
        };
        expanded.extend(std::iter::repeat_n(asset, count));
    }
    Ok((expanded, slot_bands, rw, descs))
}
