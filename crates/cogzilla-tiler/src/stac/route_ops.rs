//! Native STAC route orchestration helpers (preview planning, tile bounds/fast-path rendering,
//! and POST zonal statistics dispatch).

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_io::{CogStore, OpenedCog};
use cogzilla_kernel::{ColorFormula, OutputFormat, ResampleMode, expr_vm::ExprProgram};
use cogzilla_proj::{CrsModel, TileCoord};
use cogzilla_zonal::{PolygonMask, StatsOptions};
use serde_json::Value;

use crate::cog::{BandRequest, TileRequest, TilerContext};
use crate::encode::{encode_auto_image, encode_rgba_output};
use crate::error::TilerError;
use crate::geo::web_mercator_buffered_3857_bbox;
use crate::multi_cog::cogs_share_base_grid;
use crate::ortho::{OrthoOptions, resolve_cog_rpc};
use crate::stac::item::EpochFootprintMode;
use crate::stac::native_assets::NativeStacAsset;
use crate::stac::server_helpers::{
    aspect_preserving_dims, merge_per_asset_stats, reproject_wgs84_bounds, resolve_query_dims,
};
use crate::stac::server_ops::{
    check_epochs_intersect_tile_native, eval_post_dem_polygon_stats_native,
    eval_post_expr_polygon_stats_native, fanout_per_asset_stats_native,
};
use crate::stac::server_render::preview_scaled_dims;

const GEOTIFF_CONTENT_TYPE: &str = "image/tiff; application=geotiff";

/// Resolved rendering target for `/stac/preview`.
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
pub fn choose_stac_preview_plan(
    tiler: &TilerContext<CogStore>,
    assets: &[NativeStacAsset],
    grid_asset: &NativeStacAsset,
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
    let (crs, full_w, full_h, _, _, nat_epsg, nat_bbox_opt) =
        grid_asset.crs_and_bounds_with_ortho(tiler, ortho)?;
    let rpc_active = first_cog
        .map(|c| resolve_cog_rpc(c, ortho))
        .transpose()?
        .flatten()
        .is_some();
    let nat_bbox = nat_bbox_opt.unwrap_or(bbox);
    let all_same_cog_grid = assets.iter().all(|a| matches!(a, NativeStacAsset::Cog(_))) && {
        let cogs: Vec<_> = assets.iter().filter_map(|a| a.as_cog().cloned()).collect();
        cogs_share_base_grid(&cogs)
    };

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
    if multi_epoch && (!all_same_cog_grid || footprint_mode == EpochFootprintMode::Union) {
        let (eval_crs, eval_epsg) =
            if nat_epsg.is_some() && !matches!(crs, CrsModel::Geographic) {
                (crs, nat_epsg.unwrap_or(4326))
            } else {
                (CrsModel::Geographic, 4326)
            };
        let eval_bbox = reproject_wgs84_bounds(bbox, &eval_crs)?;
        let (out_w, out_h) = explicit_dims.unwrap_or_else(|| {
            let (dw, dh) = aspect_preserving_dims(eval_bbox, max_size);
            resolve_query_dims(dw, dh, req_w, req_h)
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

    let (out_w, out_h) =
        explicit_dims.unwrap_or_else(|| preview_scaled_dims(full_w, full_h, max_size, req_w, req_h));
    let north_up_aligned = first_cog.is_none_or(|c| {
        let f = c.index.full_res();
        f.pixel_to_crs.is_axis_aligned() && f.pixel_to_crs.a > 0.0 && f.pixel_to_crs.e < 0.0
    }) && match grid_asset {
        NativeStacAsset::Cog(_) => true,
        NativeStacAsset::Zarr(z) => z.geo.is_regular(),
    };
    if (style_ct == GEOTIFF_CONTENT_TYPE && (nat_epsg.is_none() || rpc_active))
        || (rpc_active && ortho.is_explicitly_requested())
    {
        Ok(StacPreviewPlan {
            render_bbox: bbox,
            out_bbox: bbox,
            dst_crs: CrsModel::Geographic,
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
            dst_crs: CrsModel::Geographic,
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
pub fn check_stac_tile_bounds_native(
    tiler: &TilerContext<CogStore>,
    assets: &[NativeStacAsset],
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
        let td = tms_def
            .ok_or_else(|| TilerError::BadRequest(format!("unsupported TMS '{tms}'")))?;
        td.tile_bounds(coord.z, coord.x, coord.y, buffer, tile_size)
            .ok_or_else(|| {
                TilerError::NotFound(format!(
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
        .unwrap_or(CrsModel::Epsg3857);
    if !check_epochs_intersect_tile_native(
        tiler,
        assets,
        slot_epochs,
        referenced_epochs,
        footprint_mode,
        tms,
        coord,
        buffer,
        tile_size,
        &tile_crs_chk,
        tile_bbox_chk,
        ortho,
    )? {
        let b = assets[0]
            .wgs84_bounds_with_ortho(tiler, ortho)
            .unwrap_or([-180.0, -90.0, 180.0, 90.0]);
        return Err(TilerError::NotFound(format!(
            "Tile {tms}/{}/{}/{} is outside dataset bounds [{:.6}, {:.6}, {:.6}, {:.6}]",
            coord.z, coord.x, coord.y, b[0], b[1], b[2], b[3]
        )));
    }
    Ok(())
}

/// Fast-path multi-COG tile render with optional color-formula / `return_mask=false` RGBA pass.
/// Returns `Ok(Some((bytes, content_type)))` if already encoded as auto-image, or
/// `Ok(None)`-style raw bytes + bbox + `needs_finalize` flag.
#[allow(clippy::too_many_arguments)]
pub async fn render_fast_stac_tile_native(
    tiler: &TilerContext<CogStore>,
    cogs: &[Arc<OpenedCog>],
    mut treq: TileRequest,
    ortho: &OrthoOptions,
    cf: Option<&ColorFormula>,
    return_mask: bool,
    auto_fmt: bool,
    jpeg_quality: u8,
) -> Result<(Bytes, [f64; 4], OutputFormat, Option<&'static str>), TilerError> {
    let bbox = web_mercator_buffered_3857_bbox(treq.tile.z, treq.tile.x, treq.tile.y, 0.0, treq.tile_size);
    if (cf.is_some() || !return_mask)
        && !matches!(
            treq.format,
            OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64
        )
    {
        let (orig_format, dim) = (treq.format, treq.tile_size as usize);
        treq.format = OutputFormat::RawRgba;
        let raw = tiler.render_multi_cog_tile_with_ortho(cogs, &treq, ortho).await?;
        let buf = match cf {
            Some(cf) => {
                let mut b = raw.to_vec();
                cf.apply_buffer_in_place(&mut b, 4);
                Bytes::from(b)
            }
            None => raw,
        };
        if auto_fmt {
            let (out_bytes, out_ct) = encode_auto_image(dim, dim, &buf, jpeg_quality, return_mask);
            return Ok((out_bytes, bbox, orig_format, Some(out_ct)));
        }
        let data = encode_rgba_output(dim, dim, &buf, orig_format, return_mask);
        return Ok((data, bbox, orig_format, None));
    }
    let orig_format = treq.format;
    let data = tiler.render_multi_cog_tile_with_ortho(cogs, &treq, ortho).await?;
    Ok((data, bbox, orig_format, None))
}

/// Dispatch POST `/stac/statistics` per-polygon evaluation (DEM alg, compiled expressions, or
/// per-asset fanout + merge).
#[allow(clippy::too_many_arguments)]
pub async fn eval_stac_post_polygon_stats_native(
    tiler: &Arc<TilerContext<CogStore>>,
    assets: &[NativeStacAsset],
    cogs_opt: Option<&[Arc<OpenedCog>]>,
    names: &[String],
    entry_opts: &[(Option<String>, Option<Vec<u16>>)],
    post_slots: Option<&[u16]>,
    dem_slots: Option<&[u16]>,
    expr_progs: Option<Vec<(String, ExprProgram)>>,
    dem_bands: Option<&BandRequest>,
    alg_name: &str,
    mask: Arc<PolygonMask>,
    poly_bbox: [f64; 4],
    dst_crs: Option<&CrsModel>,
    coord_crs: Option<&CrsModel>,
    max_size: u32,
    width: Option<u32>,
    height: Option<u32>,
    resample: ResampleMode,
    nodata: Option<f32>,
    unscale: bool,
    area_weighted: bool,
    asset_as_band: bool,
    bidx: &[u16],
    stats_opts: &StatsOptions,
    ortho: &OrthoOptions,
    apply_unscale: impl Fn(&mut BandRequest),
) -> Result<Value, TilerError> {
    if let Some(bands) = dem_bands {
        return eval_post_dem_polygon_stats_native(
            tiler, assets, cogs_opt, dem_slots, bands, alg_name, &mask, poly_bbox, max_size,
            width, height, resample, nodata, unscale, stats_opts, ortho,
        )
        .await;
    }
    if let Some(compiled) = expr_progs {
        return eval_post_expr_polygon_stats_native(
            tiler, assets, cogs_opt, post_slots, compiled, &mask, poly_bbox, dst_crs, coord_crs,
            max_size, width, height, resample, nodata, unscale, stats_opts, ortho, apply_unscale,
        )
        .await;
    }
    let ordered = fanout_per_asset_stats_native(
        tiler, assets.to_vec(), entry_opts, stats_opts, max_size, Some(mask), area_weighted,
        unscale, nodata, Some(ortho), true,
    )
    .await?;
    Ok(merge_per_asset_stats(names, ordered, entry_opts, asset_as_band, bidx))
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
    crate::stac::tile_helpers::expression_parts(rewritten_expr)
        .map(|part| {
            (
                crate::stac::tile_helpers::substitute_band_tokens(part, |k| {
                    stack_names.get(k.wrapping_sub(1)).cloned()
                }),
                part.to_string(),
            )
        })
        .collect()
}

/// Resolved raw STAC items, assets, and optional multi-epoch plan before band/slot expansion.
pub struct ResolvedStacRaw {
    pub items: Vec<Arc<crate::stac::StacItem>>,
    pub names: Vec<String>,
    pub resolved: crate::stac::native_assets::NativeResolvedAssets,
    pub rewritten_expr: Option<String>,
    pub plan: Option<crate::stac::MultiEpochPlan>,
    pub slot_epochs: Vec<usize>,
    pub referenced_epochs: Vec<usize>,
    pub footprint_mode: EpochFootprintMode,
}

/// Resolved and band-expanded STAC assets ready for rendering or statistics.
pub struct ResolvedStacExpanded {
    pub items: Vec<Arc<crate::stac::StacItem>>,
    pub names: Vec<String>,
    pub assets: Vec<NativeStacAsset>,
    pub slot_bands: Option<Vec<u16>>,
    pub slot_epochs: Vec<usize>,
    pub referenced_epochs: Vec<usize>,
    pub footprint_mode: EpochFootprintMode,
    pub slot_descriptions: Option<Vec<String>>,
    pub selection_opts: Vec<(Option<String>, Option<Vec<u16>>)>,
    pub rewritten_expr: Option<String>,
}

/// Resolve `X-Assets` header names for a `/stac/*` response from cached STAC items.
pub fn resolve_stac_header_assets(
    stac_cache: &dashmap::DashMap<String, Arc<crate::stac::StacItem>, ahash::RandomState>,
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
    if urls.len() > 1 {
        let items: Vec<_> = urls
            .iter()
            .filter_map(|u| stac_cache.get(u).map(|it| it.value().clone()))
            .collect();
        if items.len() == urls.len() {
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
        return None;
    }
    urls.first()
        .and_then(|u| stac_cache.get(u).map(|it| it.value().clone()))
        .and_then(|item| crate::stac::select_stac_asset_names(&item, req_assets, req_expr).ok())
}

/// Compute `(tms_id, minzoom, maxzoom)` entries for all registered TMS definitions.
pub fn stac_all_tms_zoom_entries(
    tiler: &TilerContext<CogStore>,
    asset: &NativeStacAsset,
    ortho: &OrthoOptions,
    req_minzoom: Option<u8>,
    req_maxzoom: Option<u8>,
) -> Result<Vec<(&'static str, u8, u8)>, TilerError> {
    let mut entries = Vec::with_capacity(cogzilla_tms::ALL_TMS.len());
    for t in cogzilla_tms::ALL_TMS {
        let (dmin, dmax) = asset.zoom_range(tiler, t, ortho)?;
        let z0 = req_minzoom.unwrap_or(dmin);
        let z1 = req_maxzoom.unwrap_or(dmax).max(z0);
        entries.push((t.id, z0, z1));
    }
    Ok(entries)
}

/// Collect cached Zarr URLs and all asset URLs for STAC tile cache invalidation/freshness.
pub fn collect_cached_stac_urls(
    stac_cache: &dashmap::DashMap<String, Arc<crate::stac::StacItem>, ahash::RandomState>,
    item: Option<&crate::stac::StacItem>,
    urls: &[String],
) -> (Vec<String>, Vec<String>) {
    if let Some(it) = item {
        let zarr = crate::stac::server_render::collect_zarr_asset_urls(std::iter::once(it));
        return (zarr, Vec::new());
    }
    let items: Vec<_> = urls
        .iter()
        .filter_map(|u| stac_cache.get(u).map(|it| it.value().clone()))
        .collect();
    let zarr = crate::stac::server_render::collect_zarr_asset_urls(items.iter().map(|i| i.as_ref()));
    let all = items
        .iter()
        .flat_map(|i| i.assets.values().map(|a| a.href.clone()))
        .collect();
    (zarr, all)
}

/// Load 1..=MAX_STAC_EPOCHS STAC items concurrently from `stac_cache` / `store`.
pub async fn load_stac_urls_cached(
    cache: &dashmap::DashMap<String, Arc<crate::stac::StacItem>, ahash::RandomState>,
    store: &CogStore,
    urls: &[String],
) -> Result<Vec<Arc<crate::stac::StacItem>>, TilerError> {
    if urls.is_empty() {
        return Err(TilerError::BadRequest("missing ?url=".into()));
    }
    if urls.len() > crate::stac::MAX_STAC_EPOCHS {
        return Err(TilerError::BadRequest(format!(
            "too many STAC ?url= items ({}; max {})",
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

/// Parse 2..=4 temporal window specifications into [`crate::mosaic::bitemporal::TemporalWindow`].
pub fn parse_temporal_windows_native(
    has_percentile_rescale: bool,
    has_expr: bool,
    windows: Vec<(String, Option<cogzilla_catalog::pixel_selection::Selection>)>,
    default_selection: cogzilla_catalog::pixel_selection::Selection,
) -> Result<Vec<crate::mosaic::bitemporal::TemporalWindow>, TilerError> {
    if has_percentile_rescale {
        return Err(TilerError::BadRequest(
            "rescale=auto / percentile rescale is not supported on dual-window mosaic differencing; supply numeric min,max".into(),
        ));
    }
    if !has_expr {
        return Err(TilerError::BadRequest(
            "dual-window mosaic differencing requires ?expression= (e.g. t2_b1-t1_b1)".into(),
        ));
    }
    windows
        .into_iter()
        .map(|(dt, sel)| {
            Ok(crate::mosaic::bitemporal::TemporalWindow {
                range: cogzilla_catalog::catalog::DatetimeRange::parse(&dt)
                    .map_err(TilerError::BadRequest)?,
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
    let geom = if items.len() == 1 {
        items[0].geometry.clone().unwrap_or_else(|| {
            crate::stac::server_helpers::bounds_polygon(
                items[0].bbox.unwrap_or([-180.0, -90.0, 180.0, 90.0]),
            )
        })
    } else {
        crate::stac::server_helpers::bounds_polygon(
            multi_epoch_bounds.unwrap_or([-180.0, -90.0, 180.0, 90.0]),
        )
    };
    serde_json::json!({ "type": "Feature", "geometry": geom, "properties": props })
}

/// Finalize a multi-epoch [`ResolvedStacRaw`] into a [`ResolvedStacExpanded`] and return whether
/// `pq.bidx` should be cleared.
pub fn finalize_multi_epoch_render(
    raw: ResolvedStacRaw,
    expr_orig: Option<&str>,
    asset_as_band: bool,
) -> Result<(ResolvedStacExpanded, bool), TilerError> {
    let plan = raw.plan.expect("multi-epoch plan present");
    let selection_opts = plan
        .selections
        .iter()
        .map(|s| (s.own_expr.clone(), s.explicit_bidx.clone()))
        .collect();
    let pre_assets = raw.resolved.as_polymorphic();
    let tiler_assets: Vec<_> = pre_assets.iter().map(NativeStacAsset::to_tiler_asset).collect();
    let slot_epochs = crate::stac::multi_epoch_slot_epochs(&plan, &tiler_assets, asset_as_band);
    let (assets, slot_bands, rewritten_expr, slot_descriptions) =
        crate::stac::native_assets::finalize_multi_epoch_expr_native(
            &raw.items,
            &plan,
            pre_assets,
            expr_orig,
            asset_as_band,
        )?;
    let clear_bidx = rewritten_expr.is_some()
        || plan.selections.iter().any(|s| s.explicit_bidx.is_some());
    Ok((
        ResolvedStacExpanded {
            items: raw.items,
            names: raw.names,
            assets,
            slot_bands,
            slot_epochs,
            referenced_epochs: raw.referenced_epochs,
            footprint_mode: raw.footprint_mode,
            slot_descriptions: Some(slot_descriptions),
            selection_opts,
            rewritten_expr,
        },
        clear_bidx,
    ))
}
