//! Thin server-side STAC facade delegating parsing, asset indexing, Zarr opening, and
//! single/multi-epoch planning & expression rewriting to [`cogzilla_tiler::stac`] and
//! [`cogzilla_tiler::zarr`].

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::ColormapName;
use cogzilla_kernel::png_fast::{encode_filtered_png, filter_sub_rgb_row};
use cogzilla_raster::SampleType;
use cogzilla_tiler::zarr::{
    OpenedZarrAsset as TilerOpenedZarrAsset, ZarrReaderOpener, compute_zarr_asset_stats_typed,
    query_zarr_point_value,
};
use cogzilla_tiler::zarr_seam::{BoxZarrFuture, ZarrAssetHandle, ZarrAssetOpener};
use dashmap::DashMap;

pub use cogzilla_tiler::stac::{
    AssetFormat, AssetSpec, EpochAssetSelection, EpochFootprintMode, MAX_STAC_EPOCHS,
    MAX_STAC_EXPR_SLOTS, MAX_STAC_JSON_BYTES, MultiEpochPlan, StacAssetMeta, StacItem,
    StacZarrSlotOpts, resolve_href, stac_item_from_json,
};

use crate::engine::{EngineError, TileEngine};

pub(crate) type OpenedZarrAsset = TilerOpenedZarrAsset<Arc<cogzilla_io::CogStore>>;

/// Ensure `engine.tiler` has a [`ZarrReaderOpener`] registered so `StacReader` and
/// `StacMultiEpochReader` can open Zarr STAC assets via [`cogzilla_tiler::zarr_seam`].
pub(crate) fn ensure_zarr_opener(engine: &TileEngine) {
    if engine.tiler.zarr_opener().is_none() {
        let opener: Arc<dyn ZarrAssetOpener<cogzilla_io::CogStore>> =
            Arc::new(ZarrReaderOpener::new(
                Arc::clone(&engine.tiler.zarr_caches),
                engine.tiler.gpu.clone(),
                Some(Arc::clone(&engine.tiler.stats)),
            ));
        let _ = engine.tiler.set_zarr_opener(opener);
    }
}

/// Format-polymorphic raster handle resolved for `/stac/*` routes (#715).
#[derive(Clone)]
pub(crate) enum StacRasterAsset {
    Cog(Arc<OpenedCog>),
    Zarr(Arc<OpenedZarrAsset>),
}

impl StacRasterAsset {
    pub(crate) fn band_count(&self) -> u16 {
        match self {
            StacRasterAsset::Cog(cog) => {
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
            StacRasterAsset::Zarr(_) => 1,
        }
    }

    pub(crate) fn sample_type(&self) -> SampleType {
        match self {
            StacRasterAsset::Cog(cog) => cog.index.full_res().sample_type,
            StacRasterAsset::Zarr(z) => z.dtype,
        }
    }

    pub(crate) fn as_cog(&self) -> Option<&Arc<OpenedCog>> {
        match self {
            StacRasterAsset::Cog(c) => Some(c),
            StacRasterAsset::Zarr(_) => None,
        }
    }

    pub(crate) fn wgs84_bounds_with_ortho(
        &self,
        engine: &TileEngine,
        ortho: &cogzilla_tiler::ortho::OrthoOptions,
    ) -> Result<[f64; 4], EngineError> {
        match self {
            StacRasterAsset::Cog(cog) => {
                cogzilla_tiler::ortho::cog_wgs84_bounds_with_ortho(&engine.tiler, cog, ortho)
                    .map_err(Into::into)
            }
            StacRasterAsset::Zarr(z) => Ok(z.wgs84_bounds),
        }
    }

    pub(crate) fn to_tiler_asset(&self) -> cogzilla_tiler::stac::StacRasterAsset {
        match self {
            StacRasterAsset::Cog(cog) => cogzilla_tiler::stac::StacRasterAsset::Cog(Arc::clone(cog)),
            StacRasterAsset::Zarr(z) => {
                cogzilla_tiler::stac::StacRasterAsset::Zarr(Arc::new(OpenedZarrHandle(Arc::clone(z))))
            }
        }
    }
}

/// Thin [`ZarrAssetHandle`] adapter over [`cogzilla_tiler::zarr::OpenedZarrAsset`] forwarding
/// directly to `cogzilla_tiler::zarr` primitives.
struct OpenedZarrHandle(Arc<OpenedZarrAsset>);

impl OpenedZarrHandle {
    fn read_plane<'a>(
        &'a self,
        geobox: &'a cogzilla_tms::GeoBox,
        opts: &'a cogzilla_tiler::ReadOpts,
        native_preview: bool,
    ) -> BoxZarrFuture<'a, Result<cogzilla_tiler::RasterBuffer, cogzilla_tiler::TilerError>> {
        let z = Arc::clone(&self.0);
        let geobox = geobox.clone();
        let opts = opts.clone();
        Box::pin(async move {
            let plane = crate::http::zarr::sample_zarr_plane(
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
            .await
            .map_err(engine_err_to_tiler)?;
            let mut alpha = vec![255u8; plane.len()];
            let mut all_valid = true;
            for (a, &v) in alpha.iter_mut().zip(plane.iter()) {
                if !v.is_finite() {
                    *a = 0;
                    all_valid = false;
                }
            }
            Ok(cogzilla_tiler::RasterBuffer {
                geobox,
                storage: cogzilla_tiler::RasterStorage::ContiguousChw {
                    bands: 1,
                    data: cogzilla_tiler::RasterPlanes::from_f32_planes(&[plane.as_slice()]),
                },
                mask: if all_valid {
                    cogzilla_tiler::RasterMask::AllValid
                } else {
                    cogzilla_tiler::RasterMask::AlphaU8(alpha)
                },
                band_meta: vec![cogzilla_tiler::BandMeta {
                    name: z.variable.clone(),
                    source_sample_type: z.dtype,
                    nodata: z.meta.fill_value,
                    ..Default::default()
                }],
            })
        })
    }
}

impl ZarrAssetHandle for OpenedZarrHandle {
    fn info(&self) -> cogzilla_tiler::DatasetInfo {
        cogzilla_tiler::DatasetInfo {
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
        opts: &'a cogzilla_tiler::ReadOpts,
    ) -> BoxZarrFuture<'a, Result<cogzilla_tiler::RasterBuffer, cogzilla_tiler::TilerError>> {
        self.read_plane(geobox, opts, false)
    }

    fn render<'a>(
        &'a self,
        geobox: &'a cogzilla_tms::GeoBox,
        plan: &'a cogzilla_tiler::RenderPlan,
    ) -> BoxZarrFuture<'a, Result<cogzilla_tiler::EncodedOutput, cogzilla_tiler::TilerError>> {
        let geobox = geobox.clone();
        let plan = plan.clone();
        Box::pin(async move {
            let buf = self
                .read_plane(&geobox, &cogzilla_tiler::ReadOpts::default(), false)
                .await?;
            cogzilla_tiler::encode_raster_buffer(&buf, &plan)
        })
    }

    fn point<'a>(
        &'a self,
        lon: f64,
        lat: f64,
        opts: &'a cogzilla_tiler::PointOpts,
    ) -> BoxZarrFuture<'a, Result<cogzilla_tiler::PointResult, cogzilla_tiler::TilerError>> {
        let z = Arc::clone(&self.0);
        let unscale = opts.unscale;
        let nodata = opts.nodata_override;
        Box::pin(async move { query_zarr_point_value(&z, lon, lat, lon, lat, unscale, nodata).await })
    }

    fn statistics<'a>(
        &'a self,
        opts: &'a cogzilla_tiler::DatasetStatsOpts,
    ) -> BoxZarrFuture<'a, Result<cogzilla_tiler::DatasetStatistics, cogzilla_tiler::TilerError>> {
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
        Some(crate::http::zarr::sample_zarr_footprint(&self.0, bbox, crs, w, h, poly_mask))
    }

    fn read_native_preview<'a>(
        &'a self,
        geobox: &'a cogzilla_tms::GeoBox,
        opts: &'a cogzilla_tiler::ReadOpts,
    ) -> BoxZarrFuture<'a, Result<cogzilla_tiler::RasterBuffer, cogzilla_tiler::TilerError>> {
        self.read_plane(geobox, opts, true)
    }
}

/// Result of opening requested STAC assets: pure-COG preserves the zero-overhead fast path,
/// while Zarr or mixed COG+Zarr items share the format-polymorphic plane/sampling pipeline.
#[derive(Clone)]
pub(crate) enum ResolvedAssets {
    AllCog(Vec<Arc<OpenedCog>>),
    Mixed(Vec<StacRasterAsset>),
}

impl ResolvedAssets {
    fn from_vec(vec: Vec<StacRasterAsset>) -> Self {
        if vec.iter().all(|a| matches!(a, StacRasterAsset::Cog(_))) {
            Self::AllCog(
                vec.into_iter()
                    .map(|a| match a {
                        StacRasterAsset::Cog(c) => c,
                        StacRasterAsset::Zarr(_) => unreachable!(),
                    })
                    .collect(),
            )
        } else {
            Self::Mixed(vec)
        }
    }

    pub(crate) fn as_polymorphic(&self) -> Vec<StacRasterAsset> {
        match self {
            ResolvedAssets::AllCog(v) => v.iter().cloned().map(StacRasterAsset::Cog).collect(),
            ResolvedAssets::Mixed(v) => v.clone(),
        }
    }

    pub(crate) fn into_raster_assets(self) -> Vec<StacRasterAsset> {
        match self {
            ResolvedAssets::AllCog(v) => v.into_iter().map(StacRasterAsset::Cog).collect(),
            ResolvedAssets::Mixed(v) => v,
        }
    }
}

/// Where a `/stac`-style request gets its item(s): repeatable `?url=` parameters (`1..=4` epochs)
/// or an item the caller already holds (one read from pgSTAC).
#[derive(Clone)]
pub enum StacSource {
    Urls(Vec<String>),
    Item(Arc<StacItem>),
}

impl StacSource {
    pub fn from_urls(urls: Vec<String>) -> Result<Self, EngineError> {
        if urls.len() > MAX_STAC_EPOCHS {
            return Err(EngineError::BadRequest(format!(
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

    pub async fn load(self, engine: &TileEngine) -> Result<Arc<StacItem>, EngineError> {
        match self {
            StacSource::Item(item) => Ok(item),
            StacSource::Urls(mut urls) => match urls.len() {
                0 => Err(EngineError::BadRequest("missing ?url=".into())),
                1 => load_stac_item(&engine.stac_cache, &engine.store, &urls.pop().unwrap()).await,
                n => Err(EngineError::BadRequest(format!(
                    "this endpoint requires a single STAC ?url= (got {n})"
                ))),
            },
        }
    }

    pub async fn load_epochs(&self, engine: &TileEngine) -> Result<Vec<Arc<StacItem>>, EngineError> {
        match self {
            StacSource::Item(item) => Ok(vec![item.clone()]),
            StacSource::Urls(urls) => {
                if urls.is_empty() {
                    return Err(EngineError::BadRequest("missing ?url=".into()));
                }
                if urls.len() > MAX_STAC_EPOCHS {
                    return Err(EngineError::BadRequest(format!(
                        "too many STAC ?url= items ({}; max {MAX_STAC_EPOCHS})",
                        urls.len()
                    )));
                }
                let futs = urls
                    .iter()
                    .map(|u| load_stac_item(&engine.stac_cache, &engine.store, u));
                futures_util::future::try_join_all(futs).await
            }
        }
    }
}

/// Load (or fetch from lock-free cache) a STAC Item JSON from local disk, HTTP(S), S3, GCS, or Azure.
pub async fn load_stac_item(
    cache: &DashMap<String, Arc<StacItem>, ahash::RandomState>,
    store: &cogzilla_io::CogStore,
    uri: &str,
) -> Result<Arc<StacItem>, EngineError> {
    cogzilla_io::check_uri_allowed(uri)?;
    if let Some(hit) = cache.get(uri) {
        return Ok(hit.clone());
    }
    let raw_bytes = store.fetch_uri_bytes(uri, MAX_STAC_JSON_BYTES).await?;
    let val: serde_json::Value = serde_json::from_slice(&raw_bytes)
        .map_err(|e| EngineError::BadRequest(format!("invalid STAC JSON: {e}")))?;
    let item = Arc::new(stac_item_from_json(&val, uri));
    if cache.len() >= 1024 {
        cache.clear();
    }
    cache.insert(uri.to_string(), item.clone());
    Ok(item)
}

pub fn select_stac_asset_names(
    item: &StacItem,
    requested_assets: &[String],
    expr_raw: Option<&str>,
) -> Result<Vec<String>, EngineError> {
    cogzilla_tiler::stac::select_stac_asset_names(item, requested_assets, expr_raw)
        .map_err(Into::into)
}

pub(crate) fn rewrite_stac_expr(expr: &str, names: &[String]) -> Result<String, EngineError> {
    cogzilla_tiler::stac::rewrite_stac_expr(expr, names).map_err(Into::into)
}

pub(crate) fn rewrite_stac_expr_to(
    expr: &str,
    names: &[String],
    target: impl Fn(usize, &str, Option<usize>) -> Result<usize, EngineError>,
) -> Result<String, EngineError> {
    cogzilla_tiler::stac::rewrite_stac_expr_to(expr, names, |a, n, b| {
        target(a, n, b).map_err(engine_err_to_tiler)
    })
    .map_err(Into::into)
}

pub(crate) fn rewrite_stac_expr_with(
    expr: &str,
    names: &[String],
    target: impl Fn(usize, &str, Option<usize>) -> Result<usize, EngineError>,
    mut positional: impl FnMut(usize) -> Result<Option<usize>, EngineError>,
) -> Result<String, EngineError> {
    cogzilla_tiler::stac::rewrite_stac_expr_with(
        expr,
        names,
        |a, n, b| target(a, n, b).map_err(engine_err_to_tiler),
        |p| positional(p).map_err(engine_err_to_tiler),
    )
    .map_err(Into::into)
}

fn engine_err_to_tiler(err: EngineError) -> cogzilla_tiler::TilerError {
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
async fn open_single_stac_asset(
    store: Arc<cogzilla_io::CogStore>,
    meta: StacAssetMeta,
    slot_opt: StacZarrSlotOpts,
    top_variable: Option<String>,
    top_group: Option<String>,
    top_sel: Vec<String>,
    decode_times: bool,
    cube_hint: Option<Vec<String>>,
    item_rpc: Option<cogzilla_tiff::RpcCoeffs>,
    sidecar_href: Option<String>,
    nodata: Option<f32>,
    require_pinned: bool,
) -> Result<StacRasterAsset, EngineError> {
    match meta.format {
        AssetFormat::Cog => {
            let mut cog = store
                .open_uri(&meta.href)
                .await
                .map_err(|e| crate::engine::asset_fetch_error(&meta.href, e))?;
            if cog.index.rpc.is_none() {
                if let Some(rpc) = meta.rpc.clone().or(item_rpc) {
                    cog = store.with_rpc(&cog, rpc);
                } else if let Some(ref rpb_href) = sidecar_href
                    && let Ok(bytes) = store.fetch_uri_bytes(rpb_href, 256 * 1024).await
                    && let Some(rpc) = cogzilla_tiff::RpcCoeffs::from_rpb(&String::from_utf8_lossy(&bytes))
                {
                    cog = store.with_rpc(&cog, rpc);
                }
            }
            Ok(StacRasterAsset::Cog(store.with_nodata(&cog, nodata)))
        }
        AssetFormat::Zarr => {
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
                Some(meta.cube_data_variables.as_slice())
            } else {
                cube_hint.as_deref()
            };
            let zarr = crate::http::zarr::open_zarr_asset(
                &store,
                &meta.href,
                var_hint.as_deref(),
                grp_hint.as_deref(),
                &sel,
                slot_opt.bidx_0based,
                decode_times,
                effective_cube_hint,
                require_pinned,
            )
            .await?;
            Ok(StacRasterAsset::Zarr(zarr))
        }
    }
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
    let names = select_stac_asset_names(item, requested_assets, expr_raw)?;
    let cube_hint = (!item.cube_data_variables.is_empty()).then(|| item.cube_data_variables.clone());
    let mut futs = Vec::with_capacity(names.len());
    for (idx, name) in names.iter().enumerate() {
        let meta = item
            .assets
            .get(name)
            .ok_or_else(|| {
                EngineError::NotFound(format!(
                    "STAC asset '{name}' not found (available: {:?})",
                    item.assets.keys().collect::<Vec<_>>()
                ))
            })?
            .clone();
        futs.push(Box::pin(open_single_stac_asset(
            Arc::clone(&engine.store),
            meta,
            slot_zarr_opts.get(idx).cloned().unwrap_or_default(),
            top_variable.map(str::to_string),
            top_group.map(str::to_string),
            top_sel.to_vec(),
            decode_times,
            cube_hint.clone(),
            item.item_rpc.clone(),
            item.rpc_sidecar_href.clone(),
            nodata,
            require_pinned,
        )));
    }
    let resolved = ResolvedAssets::from_vec(Box::pin(futures_util::future::try_join_all(futs)).await?);
    let rewritten_expr = expr_raw.map(|e| rewrite_stac_expr(e, &names)).transpose()?;
    Ok((names, resolved, rewritten_expr))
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
    )
    .await?;
    match resolved {
        ResolvedAssets::AllCog(cogs) => Ok((names, cogs, rewritten_expr)),
        ResolvedAssets::Mixed(_) => Err(EngineError::BadRequest(
            "this operation requires COG/GeoTIFF assets; found a Zarr asset".into(),
        )),
    }
}

pub(crate) fn plan_multi_epoch_stac(
    items: &[Arc<StacItem>],
    asset_entries: &[crate::http::query::AssetEntry],
    asset_bidx_by_name: &[(String, Vec<u16>)],
    expr_raw: Option<&str>,
    top_bidx: &[u16],
) -> Result<MultiEpochPlan, EngineError> {
    let specs: Vec<AssetSpec> = asset_entries
        .iter()
        .map(|e| AssetSpec {
            name: e.name.clone(),
            bands: e.bands.clone(),
            expression: e.expression.clone(),
            variable: e.variable.clone(),
            group: e.group.clone(),
            sel: e.sel.clone(),
        })
        .collect();
    cogzilla_tiler::stac::plan_multi_epoch_stac(items, &specs, asset_bidx_by_name, expr_raw, top_bidx)
        .map_err(Into::into)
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
    let mut futs = Vec::with_capacity(plan.selections.len());
    for sel in &plan.selections {
        let item = &items[sel.epoch_1based - 1];
        let meta = item
            .assets
            .get(&sel.asset_name)
            .ok_or_else(|| {
                EngineError::NotFound(format!(
                    "STAC asset '{}' not found in epoch t{}",
                    sel.asset_name, sel.epoch_1based
                ))
            })?
            .clone();
        let cube_hint =
            (!item.cube_data_variables.is_empty()).then(|| item.cube_data_variables.clone());
        futs.push(Box::pin(open_single_stac_asset(
            Arc::clone(&engine.store),
            meta,
            sel.zarr_opts.clone(),
            top_variable.map(str::to_string),
            top_group.map(str::to_string),
            top_sel.to_vec(),
            decode_times,
            cube_hint,
            None,
            None,
            nodata,
            require_pinned,
        )));
    }
    Ok(ResolvedAssets::from_vec(
        Box::pin(futures_util::future::try_join_all(futs)).await?,
    ))
}

pub(crate) fn multi_epoch_slot_epochs(
    plan: &MultiEpochPlan,
    pre_expansion_assets: &[StacRasterAsset],
    asset_as_band: bool,
) -> Vec<usize> {
    let tiler_assets: Vec<cogzilla_tiler::stac::StacRasterAsset> = pre_expansion_assets
        .iter()
        .map(StacRasterAsset::to_tiler_asset)
        .collect();
    cogzilla_tiler::stac::multi_epoch_slot_epochs(plan, &tiler_assets, asset_as_band)
}

pub(crate) fn finalize_multi_epoch_expr(
    items: &[Arc<StacItem>],
    plan: &MultiEpochPlan,
    assets: Vec<StacRasterAsset>,
    expr_raw: Option<&str>,
    asset_as_band: bool,
) -> Result<(Vec<StacRasterAsset>, Option<Vec<u16>>, Option<String>, Vec<String>), EngineError> {
    if assets.len() != plan.selections.len() {
        return Err(EngineError::BadRequest("multi-epoch asset count mismatch".into()));
    }
    let tiler_assets: Vec<cogzilla_tiler::stac::StacRasterAsset> =
        assets.iter().map(StacRasterAsset::to_tiler_asset).collect();
    let (_, slot_bands, rw, descs) = cogzilla_tiler::stac::finalize_multi_epoch_expr(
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
        for _ in 0..count {
            expanded.push(asset.clone());
        }
    }
    Ok((expanded, slot_bands, rw, descs))
}

pub(crate) fn inspect_temporal_window_expr(
    expr: &str,
    n_epochs: usize,
) -> Result<(EpochFootprintMode, Vec<usize>), EngineError> {
    cogzilla_tiler::stac::inspect_temporal_window_expr(expr, n_epochs).map_err(Into::into)
}

pub(crate) fn rewrite_temporal_window_expr(
    expr: &str,
    window_bands: &[usize],
    asset_names: Option<&[String]>,
) -> Result<(String, EpochFootprintMode, Vec<usize>), EngineError> {
    cogzilla_tiler::stac::rewrite_temporal_window_expr(expr, window_bands, asset_names)
        .map_err(Into::into)
}

// ============================================================================
// /colorMaps & /colorMaps/{colorMapId} & /tileMatrixSets
// ============================================================================

pub const AVAILABLE_COLORMAPS: &[&str] = &[
    "gray", "viridis", "magma", "plasma", "inferno", "turbo", "terrain", "coolwarm", "rdylgn",
    "ndvi",
];

pub fn list_colormaps_json(host: &str) -> serde_json::Value {
    let origin = if host.starts_with("http://") || host.starts_with("https://") {
        host.to_string()
    } else {
        format!("http://{host}")
    };
    let items: Vec<serde_json::Value> = cogzilla_kernel::colormap_catalog::COLORMAP_CATALOG_NAMES
        .iter()
        .map(|id| {
            serde_json::json!({
                "id": id,
                "links": [{
                    "href": format!("{origin}/colorMaps/{id}"),
                    "rel": "item",
                    "type": "application/json",
                    "title": format!("Definition of {id} ColorMap")
                }]
            })
        })
        .collect();
    serde_json::json!({ "colormaps": items })
}

pub fn get_colormap_json(id: &str) -> Result<serde_json::Value, EngineError> {
    let cm = ColormapName::from_str_opt(id)
        .ok_or_else(|| EngineError::NotFound(format!("unknown colormap '{id}'")))?;
    let lut = cm.lut();
    let mut map = serde_json::Map::with_capacity(256);
    for i in 0..256 {
        let [r, g, b, a] = lut.rgba_u32[i].to_le_bytes();
        map.insert(i.to_string(), serde_json::json!([r, g, b, a]));
    }
    Ok(serde_json::Value::Object(map))
}

pub fn get_colormap_png(
    id: &str,
    vertical: bool,
    width: Option<u32>,
    height: Option<u32>,
) -> Result<Bytes, EngineError> {
    let cm = ColormapName::from_str_opt(id)
        .ok_or_else(|| EngineError::NotFound(format!("unknown colormap '{id}'")))?;
    let lut = cm.lut();
    let (def_w, def_h) = if vertical { (20u32, 256u32) } else { (256u32, 20u32) };
    let w = width.unwrap_or(def_w).clamp(1, 4096) as usize;
    let h = height.unwrap_or(def_h).clamp(1, 4096) as usize;
    let stride = 1 + w * 3;
    let mut filtered = vec![0u8; h * stride];
    let mut row = vec![0u8; w * 3];
    if vertical {
        let denom = (h.saturating_sub(1)).max(1);
        for y in 0..h {
            let c = lut.rgb[((y * 255 + denom / 2) / denom).min(255)];
            for x in 0..w {
                row[x * 3..x * 3 + 3].copy_from_slice(&c);
            }
            filter_sub_rgb_row(&row, &mut filtered[y * stride..(y + 1) * stride]);
        }
    } else {
        let denom = (w.saturating_sub(1)).max(1);
        for x in 0..w {
            let c = lut.rgb[((x * 255 + denom / 2) / denom).min(255)];
            row[x * 3..x * 3 + 3].copy_from_slice(&c);
        }
        for y in 0..h {
            filter_sub_rgb_row(&row, &mut filtered[y * stride..(y + 1) * stride]);
        }
    }
    Ok(encode_filtered_png(w as u32, h as u32, 2, &filtered))
}

pub fn get_colormap_image(
    id: &str,
    format: cogzilla_kernel::OutputFormat,
    vertical: bool,
    width: Option<u32>,
    height: Option<u32>,
) -> Result<Bytes, EngineError> {
    if matches!(format, cogzilla_kernel::OutputFormat::Png) {
        return get_colormap_png(id, vertical, width, height);
    }
    let cm = ColormapName::from_str_opt(id)
        .ok_or_else(|| EngineError::NotFound(format!("unknown colormap '{id}'")))?;
    let lut = cm.lut();
    let (def_w, def_h) = if vertical { (20u32, 256u32) } else { (256u32, 20u32) };
    let w = width.unwrap_or(def_w).clamp(1, 4096) as usize;
    let h = height.unwrap_or(def_h).clamp(1, 4096) as usize;
    let denom = if vertical { h } else { w }.saturating_sub(1).max(1);
    if matches!(format, cogzilla_kernel::OutputFormat::Npy) {
        let mut dict = format!("{{'descr': '|u1', 'fortran_order': False, 'shape': (4, {h}, {w}), }}");
        while (10 + dict.len() + 1) % 64 != 0 {
            dict.push(' ');
        }
        dict.push('\n');
        let hlen = dict.len() as u16;
        let mut out = Vec::with_capacity(10 + dict.len() + 4 * w * h);
        out.extend_from_slice(b"\x93NUMPY\x01\x00");
        out.extend_from_slice(&hlen.to_le_bytes());
        out.extend_from_slice(dict.as_bytes());
        for ch in 0..4usize {
            for y in 0..h {
                for x in 0..w {
                    let pos = if vertical { y } else { x };
                    let idx = ((pos * 255 + denom / 2) / denom).min(255);
                    out.push(lut.rgba_u32[idx].to_le_bytes()[ch]);
                }
            }
        }
        return Ok(Bytes::from(out));
    }
    let mut rgba = vec![0u8; w * h * 4];
    for y in 0..h {
        let row_off = y * w * 4;
        for x in 0..w {
            let pos = if vertical { y } else { x };
            let idx = ((pos * 255 + denom / 2) / denom).min(255);
            rgba[row_off + x * 4..row_off + x * 4 + 4]
                .copy_from_slice(&lut.rgba_u32[idx].to_le_bytes());
        }
    }
    Ok(crate::stats::encode_rgba_output(w, h, &rgba, format, false))
}

pub fn list_tms_json(host: &str) -> serde_json::Value {
    cogzilla_tms::list_all_tms_json(host)
}

pub fn get_tms_json(id: &str) -> Result<serde_json::Value, EngineError> {
    cogzilla_tms::get_tms_def_json(id).map_err(Into::into)
}
