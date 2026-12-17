//! Native STAC route orchestration helpers (preview planning, tile bounds/fast-path rendering,
//! and POST zonal statistics dispatch).

use std::sync::Arc;

use crate::ExprProgram;
use cogzilla_io::{ByteStore, OpenedCog};
use cogzilla_kernel::ResampleMode;
use cogzilla_proj::{CrsModel, TileCoord};
use cogzilla_tms::GeoBox;
use cogzilla_zonal::{PolygonMask, StatsOptions};
use serde_json::Value;

use crate::bbox::grid::cogs_share_base_grid;
use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::encode::GEOTIFF_CONTENT_TYPE;
use crate::error::TilerError;
use crate::ortho::{OrthoOptions, resolve_cog_rpc};
use crate::plan::RenderStyle;
use crate::stac::item::EpochFootprintMode;
use crate::stac::native_assets::NativeStacAsset;
use crate::stac::server_helpers::{
    expression_parts, merge_per_asset_stats, reproject_wgs84_bounds, substitute_band_tokens,
};
use crate::stac::server_ops::{
    check_epochs_intersect_tile_native, eval_post_dem_polygon_stats_native,
    eval_post_expr_polygon_stats_native, fanout_per_asset_stats_native,
};
use crate::stac::server_render::preview_scaled_dims;

/// A stack of regular rasters in one CRS can be sampled directly on its native
/// footprint. Leave RPC, irregular and mixed-CRS grids to the existing warp planner.
pub fn shared_native_grid<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    assets: &[NativeStacAsset<S>],
    mode: EpochFootprintMode,
    ortho: &OrthoOptions,
) -> Option<GeoBox> {
    let grids = assets.iter().map(|asset| match asset {
        NativeStacAsset::Cog(cog) => {
            let f = cog.index.full_res();
            let a = f.pixel_to_crs;
            if !a.is_axis_aligned()
                || a.a <= 0.
                || a.e >= 0.
                || f.gcp_poly.is_some()
                || resolve_cog_rpc(cog, ortho).ok()?.is_some()
            {
                return None;
            }
            GeoBox::new(tiler.get_or_build_crs(cog).ok()?, a, f.width, f.height).ok()
        }
        #[cfg(feature = "zarr")]
        NativeStacAsset::Zarr(z) => {
            let info = z.dataset_info();
            GeoBox::new(info.crs?, info.native_affine?, info.width, info.height).ok()
        }
        #[cfg(not(feature = "zarr"))]
        NativeStacAsset::_Phantom(_, never) => match *never {},
    });
    super::reader::combined_grid(grids, mode)
}

pub use super::server_render::shared_grid_window_dims;

pub(super) fn all_same_cog_grid<S: CogBlockStore>(assets: &[NativeStacAsset<S>]) -> bool {
    assets
        .iter()
        .map(|a| a.as_cog().cloned())
        .collect::<Option<Vec<_>>>()
        .is_some_and(|cogs| cogs_share_base_grid(&cogs))
}

/// Resolved rendering target for `/stac/preview`.
#[derive(Debug)]
pub struct StacPreviewPlan {
    pub render_bbox: [f64; 4],
    pub out_bbox: [f64; 4],
    pub dst_crs: CrsModel,
    pub out_epsg: u16,
    pub native_preview: bool,
    pub out_w: u32,
    pub out_h: u32,
    pub use_primary_resample: bool,
    pub use_default_ortho: bool,
}

/// Choose the CRS, bounding boxes, dimensions, and native-preview mode for `/stac/preview`.
#[allow(clippy::too_many_arguments)]
pub fn choose_stac_preview_plan<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    assets: &[NativeStacAsset<S>],
    grid_asset: &NativeStacAsset<S>,
    bbox: [f64; 4],
    multi_epoch: bool,
    footprint_mode: EpochFootprintMode,
    dst_crs_opt: Option<&(CrsModel, u16)>,
    explicit_dims: Option<(u32, u32)>,
    max_size: u32,
    req_w: Option<u32>,
    req_h: Option<u32>,
    style_ct: &str,
    ortho: &OrthoOptions,
    resolve_dst_dims: impl FnOnce(&CrsModel, [f64; 4]) -> (u32, u32),
) -> Result<StacPreviewPlan, TilerError> {
    let first_cog = grid_asset.as_cog().map(|c| c.as_ref());
    let (crs, full_w, full_h, source, _, nat_epsg, nat_bbox_opt) =
        grid_asset.crs_and_bounds_with_ortho(tiler, ortho)?;
    let rpc_active = first_cog
        .map(|c| resolve_cog_rpc(c, ortho))
        .transpose()?
        .flatten()
        .is_some();
    let nat_bbox = nat_bbox_opt.unwrap_or(bbox);
    // The native-preview renderer takes its extent from one asset. For a
    // composite footprint pass the actual target grid through the bbox path.
    let composite =
        !all_same_cog_grid(assets) || (multi_epoch && footprint_mode == EpochFootprintMode::Union);
    if (multi_epoch || assets.len() > 1)
        && (composite || dst_crs_opt.is_some())
        && (style_ct != GEOTIFF_CONTENT_TYPE || nat_epsg.is_some() || dst_crs_opt.is_some())
        && let Some(native) = shared_native_grid(tiler, assets, footprint_mode, ortho)
    {
        let (width, height) = explicit_dims.map_or((req_w, req_h), |(w, h)| (Some(w), Some(h)));
        let grid = super::server_render::scaled_preview_grid(
            native,
            dst_crs_opt.map(|(crs, _)| crs),
            max_size,
            width,
            height,
        )?;
        let bounds = grid.bounds();
        return Ok(StacPreviewPlan {
            render_bbox: bounds,
            out_bbox: bounds,
            dst_crs: grid.crs,
            out_epsg: dst_crs_opt
                .map(|(_, epsg)| *epsg)
                .or(nat_epsg)
                .unwrap_or(4326),
            native_preview: false,
            out_w: grid.width,
            out_h: grid.height,
            use_primary_resample: true,
            use_default_ortho: multi_epoch && dst_crs_opt.is_none(),
        });
    }
    if let Some((dst_crs, dst_epsg)) = dst_crs_opt {
        let dst_bbox = reproject_wgs84_bounds(bbox, dst_crs)?;
        let (out_w, out_h) = explicit_dims.unwrap_or_else(|| resolve_dst_dims(dst_crs, dst_bbox));
        return Ok(StacPreviewPlan {
            render_bbox: dst_bbox,
            out_bbox: dst_bbox,
            dst_crs: dst_crs.clone(),
            out_epsg: *dst_epsg,
            native_preview: false,
            out_w,
            out_h,
            use_primary_resample: true,
            use_default_ortho: false,
        });
    }
    if multi_epoch && composite {
        let (eval_crs, eval_epsg) = if nat_epsg.is_some() && !matches!(crs, CrsModel::WGS84) {
            (crs, nat_epsg.unwrap_or(4326))
        } else {
            (CrsModel::WGS84, 4326)
        };
        let eval_bbox = reproject_wgs84_bounds(bbox, &eval_crs)?;
        let (out_w, out_h) = explicit_dims.unwrap_or_else(|| {
            if req_w.is_none()
                && req_h.is_none()
                && crate::MaxSize::from_raw(max_size) == crate::MaxSize::Native
            {
                crate::plan::dims::native_window_dims(bbox, source, full_w, full_h)
            } else {
                crate::plan::dims::bbox_aspect_dims(eval_bbox, max_size, req_w, req_h)
            }
        });
        return Ok(StacPreviewPlan {
            render_bbox: eval_bbox,
            out_bbox: eval_bbox,
            dst_crs: eval_crs,
            out_epsg: eval_epsg,
            native_preview: false,
            out_w,
            out_h,
            use_primary_resample: true,
            use_default_ortho: true,
        });
    }

    let (out_w, out_h) = explicit_dims
        .unwrap_or_else(|| preview_scaled_dims(full_w, full_h, max_size, req_w, req_h));
    let north_up_aligned = first_cog.is_none_or(|c| {
        let f = c.index.full_res();
        f.pixel_to_crs.is_axis_aligned() && f.pixel_to_crs.a > 0.0 && f.pixel_to_crs.e < 0.0
    }) && match grid_asset {
        NativeStacAsset::Cog(_) => true,
        #[cfg(feature = "zarr")]
        NativeStacAsset::Zarr(z) => z.geo.is_regular(),
        #[cfg(not(feature = "zarr"))]
        NativeStacAsset::_Phantom(_, never) => match *never {},
    };
    if (style_ct == GEOTIFF_CONTENT_TYPE && (nat_epsg.is_none() || rpc_active))
        || (rpc_active && ortho.is_explicitly_requested())
    {
        Ok(StacPreviewPlan {
            render_bbox: bbox,
            out_bbox: bbox,
            dst_crs: CrsModel::WGS84,
            out_epsg: 4326,
            native_preview: false,
            out_w,
            out_h,
            use_primary_resample: true,
            use_default_ortho: false,
        })
    } else if style_ct == GEOTIFF_CONTENT_TYPE && !north_up_aligned {
        Ok(StacPreviewPlan {
            render_bbox: nat_bbox,
            out_bbox: nat_bbox,
            dst_crs: crs,
            out_epsg: nat_epsg.unwrap_or(4326),
            native_preview: false,
            out_w,
            out_h,
            use_primary_resample: false,
            use_default_ortho: false,
        })
    } else {
        Ok(StacPreviewPlan {
            render_bbox: bbox,
            out_bbox: nat_bbox,
            dst_crs: CrsModel::WGS84,
            out_epsg: nat_epsg.unwrap_or(4326),
            native_preview: true,
            out_w,
            out_h,
            use_primary_resample: false,
            use_default_ortho: false,
        })
    }
}

/// Validate that a STAC tile intersects the resolved epoch footprints, returning `404 NotFound`
/// if it does not.
#[allow(clippy::too_many_arguments)]
pub fn check_stac_tile_bounds_native<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    assets: &[NativeStacAsset<S>],
    all_cog: bool,
    slot_epochs: &[usize],
    referenced_epochs: &[usize],
    footprint_mode: EpochFootprintMode,
    tms: &str,
    coord: TileCoord,
    buffer: f32,
    tile_size: u32,
    ortho: &OrthoOptions,
) -> Result<(), TilerError> {
    let tms_def = cogzilla_tms::lookup_tms(tms);
    let tile_bbox_chk = if !all_cog {
        let td =
            tms_def.ok_or_else(|| TilerError::BadRequest(format!("unsupported TMS '{tms}'")))?;
        td.tile_bounds(coord.z, coord.x, coord.y, buffer, tile_size)
            .ok_or_else(|| {
                TilerError::OutOfBounds(format!(
                    "Tile {}/{}/{} is outside {tms} matrix",
                    coord.z, coord.x, coord.y
                ))
            })?
    } else {
        tms_def
            .and_then(|d| d.tile_bounds(coord.z, coord.x, coord.y, buffer, tile_size))
            .unwrap_or([0.0; 4])
    };
    let tile_crs_chk = tms_def
        .and_then(|d| d.crs_model().ok())
        .unwrap_or(CrsModel::WEB_MERCATOR);
    if !check_epochs_intersect_tile_native(
        tiler,
        assets,
        slot_epochs,
        referenced_epochs,
        footprint_mode,
        &crate::stac::server_ops::StacTileCheck {
            dst_crs: &tile_crs_chk,
            tile_bbox: tile_bbox_chk,
            ortho,
        },
    )? {
        let b = assets[0]
            .wgs84_bounds_with_ortho(tiler, ortho)
            .unwrap_or([-180.0, -90.0, 180.0, 90.0]);
        return Err(TilerError::OutOfBounds(format!(
            "Tile {tms}/{}/{}/{} is outside dataset bounds [{:.6}, {:.6}, {:.6}, {:.6}]",
            coord.z, coord.x, coord.y, b[0], b[1], b[2], b[3]
        )));
    }
    Ok(())
}

/// Fast-path multi-COG tile render with optional color-formula / `return_mask=false` RGBA pass.
/// Dispatch POST `/stac/statistics` per-polygon evaluation (DEM alg, compiled expressions, or
/// per-asset fanout + merge).
#[allow(clippy::too_many_arguments)]
pub async fn eval_stac_post_polygon_stats_native<S: CogBlockStore>(
    tiler: &Arc<TilerContext<S>>,
    assets: &[NativeStacAsset<S>],
    cogs_opt: Option<&[Arc<OpenedCog>]>,
    names: &[String],
    entry_opts: &[(Option<String>, Option<Vec<u16>>)],
    post_slots: Option<&[u16]>,
    dem_slots: Option<&[u16]>,
    expr_progs: Option<Vec<(String, ExprProgram)>>,
    dem_bands: Option<&RenderStyle>,
    alg_name: &str,
    mask: Arc<PolygonMask>,
    poly_bbox: [f64; 4],
    dst_crs: Option<&CrsModel>,
    coord_crs: Option<&CrsModel>,
    max_size: u32,
    width: Option<u32>,
    height: Option<u32>,
    resample: ResampleMode,
    nodata: Option<f64>,
    unscale: bool,
    area_weighted: bool,
    asset_as_band: bool,
    bidx: &[u16],
    stats_opts: &StatsOptions,
    ortho: &OrthoOptions,
    apply_unscale: impl Fn(&mut RenderStyle),
) -> Result<Value, TilerError> {
    let stats_opts = &StatsOptions {
        dst_crs: dst_crs.cloned(),
        width,
        height,
        resample,
        ..stats_opts.clone()
    };
    if let Some(bands) = dem_bands {
        return eval_post_dem_polygon_stats_native(
            tiler,
            assets,
            &crate::stac::server_ops::PostDemPolygonStatsParams {
                cogs_opt,
                dem_slots,
                bands,
                alg_name,
                mask: &mask,
                poly_bbox,
                max_size,
                width,
                height,
                resample,
                nodata,
                unscale,
                stats_opts,
                ortho,
            },
        )
        .await;
    }
    if let Some(compiled) = expr_progs {
        return eval_post_expr_polygon_stats_native(
            tiler,
            assets,
            compiled,
            &crate::stac::server_ops::PostExprPolygonStatsParams {
                cogs_opt,
                slots: post_slots,
                mask: &mask,
                poly_bbox,
                dst_crs,
                coord_crs,
                max_size,
                width,
                height,
                resample,
                nodata,
                unscale,
                stats_opts,
                ortho,
            },
            apply_unscale,
        )
        .await;
    }
    let ordered = fanout_per_asset_stats_native(
        tiler,
        assets.to_vec(),
        None,
        entry_opts,
        stats_opts,
        max_size,
        Some(mask),
        area_weighted,
        unscale,
        nodata,
        Some(ortho),
        true,
    )
    .await?;
    Ok(merge_per_asset_stats(
        names,
        ordered,
        entry_opts,
        asset_as_band,
        bidx,
    ))
}

/// Assemble the `/stac/asset_statistics` JSON object from per-asset fanout results.
pub fn assemble_asset_statistics_map<'a>(
    names: Vec<String>,
    ordered: Vec<Option<(usize, Value)>>,
    entry_opts: &[(Option<String>, Option<Vec<u16>>)],
    fallback_sel: impl Fn(&str) -> Option<&'a [u16]>,
) -> Value {
    let mut map = serde_json::Map::new();
    for ((name, slot), (_, sel_opt)) in names.into_iter().zip(ordered).zip(entry_opts) {
        if let Some((_, mut st)) = slot {
            if let Some(sel) = sel_opt.as_deref().or_else(|| fallback_sel(&name)) {
                st = crate::stac::server_helpers::filter_asset_stats_bands(st, sel);
            }
            map.insert(name, st);
        }
    }
    Value::Object(map)
}

/// Build `(description, expr_part)` pairs for a rewritten multi-epoch expression using
/// `slot_descriptions`.
pub fn describe_multi_epoch_expr_parts(
    rewritten_expr: &str,
    stack_names: &[String],
) -> Vec<(String, String)> {
    expression_parts(rewritten_expr)
        .map(|part| {
            (
                substitute_band_tokens(part, |k| stack_names.get(k.wrapping_sub(1)).cloned()),
                part.to_string(),
            )
        })
        .collect()
}

/// Resolved multi-epoch STAC items, opened assets, and their validated plan.
#[derive(Debug)]
pub struct ResolvedMultiEpoch<S: ByteStore = cogzilla_io::CogStore> {
    pub items: Vec<Arc<crate::stac::StacItem>>,
    pub resolved: crate::stac::native_assets::NativeResolvedAssets<S>,
    pub plan: crate::stac::MultiEpochPlan,
}

impl<S: ByteStore> ResolvedMultiEpoch<S> {
    pub fn slot_epochs(&self) -> Vec<usize> {
        self.plan
            .selections
            .iter()
            .map(|s| s.epoch_1based)
            .collect()
    }

    pub fn selection_opts(&self) -> Vec<(Option<String>, Option<Vec<u16>>)> {
        self.plan
            .selections
            .iter()
            .map(|s| (s.own_expr.clone(), s.explicit_bidx.clone()))
            .collect()
    }
}

/// Resolved raw STAC items and opened assets before band/slot expansion.
#[derive(Debug)]
pub enum ResolvedStacRaw<S: ByteStore = cogzilla_io::CogStore> {
    Single {
        item: Arc<crate::stac::StacItem>,
        names: Vec<String>,
        resolved: crate::stac::native_assets::NativeResolvedAssets<S>,
        rewritten_expr: Option<String>,
    },
    Multi(ResolvedMultiEpoch<S>),
}

/// Open selected assets for one item or a planned stack of epochs.
#[allow(clippy::too_many_arguments)]
pub async fn resolve_epoch_assets<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    store: &Arc<S>,
    items: Vec<Arc<crate::stac::StacItem>>,
    names: &[String],
    open: crate::stac::OpenStacAssetsOpts<'_>,
    slot_options: impl FnOnce(&[String]) -> Vec<crate::stac::StacZarrSlotOpts>,
    specs: impl FnOnce() -> Vec<crate::stac::AssetSpec>,
    named_bands: &[(String, Vec<u16>)],
    bands: &[u16],
) -> Result<ResolvedStacRaw<S>, TilerError> {
    match <[_; 1]>::try_from(items) {
        Ok([item]) => {
            let selected = crate::stac::select_stac_asset_names(&item, names, open.expr_raw)?;
            let slots = slot_options(&selected);
            let opts = crate::stac::OpenStacAssetsOpts {
                slot_zarr_opts: &slots,
                ..open
            };
            let (names, resolved, rewritten_expr) =
                crate::stac::open_stac_assets_with_store(ctx, store, &item, names, &opts).await?;
            Ok(ResolvedStacRaw::Single {
                item,
                names,
                resolved,
                rewritten_expr,
            })
        }
        Err(items) => {
            let plan = crate::stac::plan_multi_epoch_stac(
                &items,
                &specs(),
                named_bands,
                open.expr_raw,
                bands,
            )?;
            let opts = crate::stac::OpenStacAssetsOpts {
                expr_raw: None,
                ..open
            };
            let resolved =
                crate::stac::open_multi_epoch_assets_with_store(ctx, store, &items, &plan, &opts)
                    .await?;
            Ok(ResolvedStacRaw::Multi(ResolvedMultiEpoch {
                items,
                resolved,
                plan,
            }))
        }
    }
}

impl<S: ByteStore> ResolvedStacRaw<S> {
    pub fn items(&self) -> &[Arc<crate::stac::StacItem>] {
        match self {
            Self::Single { item, .. } => std::slice::from_ref(item),
            Self::Multi(m) => &m.items,
        }
    }

    pub fn names(&self) -> &[String] {
        match self {
            Self::Single { names, .. } => names,
            Self::Multi(m) => &m.plan.qualified_names,
        }
    }

    pub fn resolved(&self) -> &crate::stac::native_assets::NativeResolvedAssets<S> {
        match self {
            Self::Single { resolved, .. } => resolved,
            Self::Multi(m) => &m.resolved,
        }
    }

    pub fn slot_epochs(&self) -> Vec<usize> {
        match self {
            Self::Single { names, .. } => vec![1usize; names.len()],
            Self::Multi(m) => m.slot_epochs(),
        }
    }

    pub fn referenced_epochs(&self) -> &[usize] {
        match self {
            Self::Single { .. } => &[1],
            Self::Multi(m) => &m.plan.referenced_epochs,
        }
    }

    pub fn footprint_mode(&self) -> EpochFootprintMode {
        match self {
            Self::Single { .. } => EpochFootprintMode::Union,
            Self::Multi(m) => m.plan.footprint_mode,
        }
    }
}

/// Resolved and band-expanded STAC assets ready for rendering or statistics.
#[derive(Debug)]
pub struct ResolvedStacExpanded<S: ByteStore = cogzilla_io::CogStore> {
    pub items: Vec<Arc<crate::stac::StacItem>>,
    pub names: Vec<String>,
    pub assets: Vec<NativeStacAsset<S>>,
    pub slot_bands: Option<Vec<u16>>,
    pub slot_epochs: Vec<usize>,
    pub referenced_epochs: Vec<usize>,
    pub footprint_mode: EpochFootprintMode,
    pub slot_descriptions: Option<Vec<String>>,
    pub selection_opts: Vec<(Option<String>, Option<Vec<u16>>)>,
    /// Pre-expansion asset sample types aligned 1-to-1 with `names` and `selection_opts` (#3402).
    pub staged_sample_types: Vec<cogzilla_raster::SampleType>,
    pub rewritten_expr: Option<String>,
}

impl<S: ByteStore> ResolvedStacExpanded<S> {
    /// Whether global `bidx` selectors were superseded by a rewritten expression or per-asset
    /// `bidx` selections during expansion.
    pub fn clears_global_bidx(&self) -> bool {
        self.rewritten_expr.is_some() || self.selection_opts.iter().any(|(_, bidx)| bidx.is_some())
    }
}

/// Resolve `X-Assets` header names for a `/stac/*` response from cached STAC items.
#[allow(clippy::too_many_arguments)]
pub fn resolve_stac_header_assets(
    stac_cache: &crate::stac::BoundedStacCache,
    pgstac_item: Option<&Arc<crate::stac::StacItem>>,
    urls: &[String],
    req_assets: &[String],
    req_specs: &[crate::stac::AssetSpec],
    req_bidx_by_name: &[(String, Vec<u16>)],
    req_bidx: &[u16],
    req_expr: Option<&str>,
) -> Option<Vec<String>> {
    if let Some(item) = pgstac_item {
        return crate::stac::select_stac_asset_names(item, req_assets, req_expr).ok();
    }
    let items = urls
        .iter()
        .map(|u| stac_cache.get(u))
        .collect::<Option<Vec<_>>>()?;
    if urls.len() > 1 {
        return crate::stac::plan_multi_epoch_stac(
            &items,
            req_specs,
            req_bidx_by_name,
            req_expr,
            req_bidx,
        )
        .ok()
        .map(|p| p.qualified_names);
    }
    items
        .first()
        .and_then(|item| crate::stac::select_stac_asset_names(item, req_assets, req_expr).ok())
}

/// Compute `(tms_id, minzoom, maxzoom)` entries for all registered TMS definitions.
pub fn stac_all_tms_zoom_entries<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    asset: &NativeStacAsset<S>,
    ortho: &OrthoOptions,
    req_minzoom: Option<u8>,
    req_maxzoom: Option<u8>,
) -> Result<Vec<(&'static str, u8, u8)>, TilerError> {
    cogzilla_tms::ALL_TMS
        .iter()
        .map(|t| {
            let (dmin, dmax) = asset.zoom_range(tiler, t, ortho)?;
            let z0 = req_minzoom.unwrap_or(dmin);
            Ok((t.id, z0, req_maxzoom.unwrap_or(dmax).max(z0)))
        })
        .collect()
}

/// Load 1..=MAX_STAC_EPOCHS STAC items concurrently from `stac_cache` / `store`.
pub async fn load_stac_urls_cached<S: ByteStore>(
    cache: &crate::stac::BoundedStacCache,
    store: &S,
    urls: &[String],
) -> Result<Vec<Arc<crate::stac::StacItem>>, TilerError> {
    if urls.is_empty() {
        return Err(TilerError::BadRequest(
            "missing required 'url' parameter".into(),
        ));
    }
    if urls.len() > crate::stac::MAX_STAC_EPOCHS {
        return Err(TilerError::BadRequest(format!(
            "too many STAC items ({}; max {})",
            urls.len(),
            crate::stac::MAX_STAC_EPOCHS
        )));
    }
    futures_util::future::try_join_all(
        urls.iter()
            .map(|u| crate::stac::native_assets::load_stac_item_cached(cache, store, u)),
    )
    .await
}

/// Convert a WebMercator EPSG:3857 bounding box to WGS84 `[min_lon, min_lat, max_lon, max_lat]`.
pub fn mercator_bbox_to_wgs84(buf_bbox: [f64; 4]) -> [f64; 4] {
    let (lo0, la0) = cogzilla_proj::mercator_to_lonlat_deg(buf_bbox[0], buf_bbox[1]);
    let (lo1, la1) = cogzilla_proj::mercator_to_lonlat_deg(buf_bbox[2], buf_bbox[3]);
    [lo0.min(lo1), la0.min(la1), lo0.max(lo1), la0.max(la1)]
}

/// Parse 2..=4 temporal window specifications into [`crate::plan::TemporalWindow`].
#[cfg(feature = "mosaic")]
pub fn parse_temporal_windows_native(
    has_percentile_rescale: bool,
    has_expr: bool,
    windows: Vec<(String, Option<cogzilla_kernel::pixel_selection::Selection>)>,
    default_selection: cogzilla_kernel::pixel_selection::Selection,
) -> Result<Vec<crate::plan::TemporalWindow>, TilerError> {
    if has_percentile_rescale {
        return Err(TilerError::BadRequest(
            "rescale=auto / percentile rescale is not supported on dual-window mosaic differencing; supply numeric min,max".into(),
        ));
    }
    if !has_expr {
        return Err(TilerError::BadRequest(
            "dual-window mosaic differencing requires 'expression' (e.g. t2_b1-t1_b1)".into(),
        ));
    }
    windows
        .into_iter()
        .map(|(dt, sel)| {
            let range = cogzilla_catalog::catalog::DatetimeRange::parse(&dt)?;
            Ok(crate::plan::TemporalWindow {
                datetime: dt,
                range,
                selection: sel.unwrap_or(default_selection),
            })
        })
        .collect()
}

/// Build `/stac/info.geojson` Feature JSON for single- or multi-epoch STAC items.
pub fn build_stac_info_geojson(
    items: &[Arc<crate::stac::StacItem>],
    props: serde_json::Map<String, Value>,
    multi_epoch_bounds: Option<[f64; 4]>,
) -> Value {
    let fallback = |b: Option<[f64; 4]>| {
        crate::stac::server_helpers::bounds_polygon(b.unwrap_or([-180.0, -90.0, 180.0, 90.0]))
    };
    let geom = if items.len() == 1 {
        items[0]
            .geometry
            .clone()
            .unwrap_or_else(|| fallback(items[0].bbox))
    } else {
        fallback(multi_epoch_bounds)
    };
    serde_json::json!({ "type": "Feature", "geometry": geom, "properties": props })
}

/// Finalize a [`ResolvedMultiEpoch`] into a [`ResolvedStacExpanded`].
pub fn finalize_multi_epoch_render(
    raw: ResolvedMultiEpoch,
    expr_orig: Option<&str>,
    asset_as_band: bool,
) -> Result<ResolvedStacExpanded, TilerError> {
    let selection_opts = raw.selection_opts();
    let pre_assets = raw.resolved.as_polymorphic();
    let staged_sample_types = pre_assets
        .iter()
        .map(crate::output::select::StacAssetLike::asset_sample_type)
        .collect();
    let slot_epochs = crate::stac::multi_epoch_slot_epochs(&raw.plan, &pre_assets, asset_as_band);
    let (assets, slot_bands, rewritten_expr, slot_descriptions) =
        crate::stac::finalize_multi_epoch_expr(
            &raw.items,
            &raw.plan,
            pre_assets,
            expr_orig,
            asset_as_band,
        )?;
    Ok(ResolvedStacExpanded {
        items: raw.items,
        names: raw.plan.qualified_names,
        assets,
        slot_bands,
        slot_epochs,
        referenced_epochs: raw.plan.referenced_epochs,
        footprint_mode: raw.plan.footprint_mode,
        slot_descriptions: Some(slot_descriptions),
        selection_opts,
        staged_sample_types,
        rewritten_expr,
    })
}

#[cfg(test)]
mod tests;
