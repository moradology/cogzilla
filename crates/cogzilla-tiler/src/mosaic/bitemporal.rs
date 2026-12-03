//! Multi-window temporal mosaic composite differencing (`datetime_a`..`datetime_d`)
//! raster compositing and statistics over [`TilerContext`] and [`SceneCatalog`].

use std::sync::Arc;

use cogzilla_catalog::catalog::{SceneCatalog, wgs84_bbox_to_3857};
use cogzilla_kernel::pixel_selection::{Fold, Selected, Selection};
use cogzilla_io::OpenedCog;
use cogzilla_kernel::expr_vm::ExprProgram;
use cogzilla_kernel::{OutputFormat, ResampleMode};
use cogzilla_proj::CrsModel;
use cogzilla_raster::SampleType;
use cogzilla_catalog::coverage::SampleGrid;
use cogzilla_zonal::{PolygonMask, StatsOptions};
use serde_json::{Map, Value};

use crate::band_stats::compute_f32_band_stats_with_context;
use crate::bbox::render_crs_bbox_style_with_ortho;
use crate::block_store::CogBlockStore;
use crate::ortho::OrthoOptions;
use crate::cog::TilerContext;
use crate::plan::RenderStyle;
use crate::error::{TilerError, asset_fetch_error};
use crate::stac::item::{
    EpochFootprintMode, inspect_temporal_window_expr, rewrite_temporal_window_expr,
};
use crate::stac::multi_asset::eval_expr_on_planes;
use crate::stac::server_helpers::{aspect_preserving_dims, expression_parts, resolve_query_dims};

pub use crate::plan::TemporalWindow;

/// Result of compositing 2..=4 temporal windows and evaluating a cross-window expression.
#[derive(Debug)]
pub struct TemporalComposite {
    pub selected: Selected,
    pub used_assets: Vec<String>,
    pub expr_descs: Vec<String>,
}

/// Request options for temporal window raster compositing.
#[derive(Debug, Clone)]
pub struct TemporalRasterOpts<'a> {
    pub expr_raw: &'a str,
    pub bidx: &'a [u16],
    pub unscale: bool,
    pub nodata: Option<f64>,
    pub quality_expr: Option<&'a str>,
    pub max_median_buffer_bytes: usize,
}

pub fn cache_key_for_windows(
    base_key: &str,
    windows: &[TemporalWindow],
    window_urls: &[Vec<String>],
) -> String {
    let win_part: Vec<String> = windows
        .iter()
        .zip(window_urls)
        .enumerate()
        .map(|(i, (w, urls))| {
            let cap = urls.len().min(64);
            format!(
                "t{}:dt={}:ps={}:u=[{}]",
                i + 1,
                w.range.normalized_key(),
                w.selection.name(),
                urls[..cap].join(",")
            )
        })
        .collect();
    format!("{base_key}|twin=[{}]", win_part.join(";"))
}

pub async fn query_catalog_windows(
    catalog: &dyn SceneCatalog,
    windows: &[TemporalWindow],
    bbox_3857: [f64; 4],
    grid: Option<SampleGrid>,
) -> Result<Vec<Vec<String>>, TilerError> {
    query_catalog_windows_with_assets(catalog, windows, &[], bbox_3857, grid, &[]).await
}

pub async fn query_catalog_windows_with_assets(
    catalog: &dyn SceneCatalog,
    windows: &[TemporalWindow],
    window_datetimes: &[String],
    bbox_3857: [f64; 4],
    grid: Option<SampleGrid>,
    assets: &[String],
) -> Result<Vec<Vec<String>>, TilerError> {
    let mut out = Vec::with_capacity(windows.len());
    for (idx, w) in windows.iter().enumerate() {
        let win_grid = (w.selection == Selection::First).then_some(grid).flatten();
        let urls = if assets.is_empty() || idx >= window_datetimes.len() {
            catalog
                .query_bbox_3857_in_datetime_async(
                    bbox_3857[0],
                    bbox_3857[1],
                    bbox_3857[2],
                    bbox_3857[3],
                    &w.range,
                    win_grid,
                )
                .await
                .map_err(crate::mosaic::engine::catalog_err_to_tiler)?
        } else {
            let q = cogzilla_catalog::CatalogQuery {
                bbox_3857,
                grid: win_grid,
                datetime: Some(window_datetimes[idx].clone()),
                assets: assets.to_vec(),
                allow_coverage_pruning: win_grid.is_some(),
                ..Default::default()
            };
            let scenes = catalog
                .query_scenes_3857_async(&q)
                .await
                .map_err(crate::mosaic::engine::catalog_err_to_tiler)?;
            scenes
                .into_iter()
                .filter_map(|s| s.resolve_hrefs(assets, true)?.into_iter().next())
                .collect()
        };
        out.push(urls);
    }
    Ok(out)
}

pub fn check_windows_availability(
    window_urls: &[Vec<String>],
    referenced_epochs: &[usize],
    mode: EpochFootprintMode,
    empty_err: fn() -> TilerError,
) -> Result<(), TilerError> {
    let empty = match mode {
        EpochFootprintMode::Intersection => referenced_epochs
            .iter()
            .any(|&ep| window_urls.get(ep - 1).is_none_or(Vec::is_empty)),
        EpochFootprintMode::Union => referenced_epochs
            .iter()
            .all(|&ep| window_urls.get(ep - 1).is_none_or(Vec::is_empty)),
    };
    if empty {
        return Err(empty_err());
    }
    Ok(())
}

fn data_band_count(full: &cogzilla_tiff::IfdMeta) -> u16 {
    if cogzilla_codec::alpha_channel_index(full.samples_per_pixel as usize, &full.extra_samples)
        .is_some()
    {
        full.samples_per_pixel.saturating_sub(1).max(1)
    } else {
        full.samples_per_pixel.max(1)
    }
}

fn reads_whole_numbers(unscale: bool, bands: &RenderStyle, st: SampleType) -> bool {
    !unscale
        && matches!(bands, RenderStyle::MultiBand { .. })
        && matches!(
            st,
            SampleType::Uint8
                | SampleType::Int8
                | SampleType::Uint16
                | SampleType::Int16
                | SampleType::Uint32
                | SampleType::Int32
        )
}

#[allow(clippy::too_many_arguments)]
pub async fn composite_temporal_windows_raster<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    opts: &TemporalRasterOpts<'_>,
    windows: &[TemporalWindow],
    window_urls: &[Vec<String>],
    bbox: [f64; 4],
    dst_crs: &CrsModel,
    out_w: u32,
    out_h: u32,
    poly_mask: Option<&PolygonMask>,
    empty_err: fn() -> TilerError,
    resolve_resample_for_cog: impl Fn(&OpenedCog) -> ResampleMode,
    apply_unscale_for_cog: impl Fn(&mut RenderStyle, &[Arc<OpenedCog>]),
) -> Result<TemporalComposite, TilerError> {
    let (mode, referenced_epochs) = inspect_temporal_window_expr(opts.expr_raw, windows.len())?;
    check_windows_availability(window_urls, &referenced_epochs, mode, empty_err)?;
    if opts.quality_expr.is_some() && !windows.iter().any(|w| w.selection.accepts_quality_expr()) {
        return Err(TilerError::BadRequest(
            "quality_expr is only valid with pixel_selection=quality_high or quality_low".into(),
        ));
    }

    let out_w = out_w.clamp(1, 4096);
    let out_h = out_h.clamp(1, 4096);
    let total_px = (out_w as usize).saturating_mul(out_h as usize);
    let n_epochs = windows.len().max(1);
    let per_window_budget = opts.max_median_buffer_bytes / n_epochs;

    let mut per_window: Vec<Option<Selected>> = Vec::with_capacity(n_epochs);
    let mut used_assets = Vec::new();
    let mut ref_bands: Option<usize> = None;

    for (w_idx, win) in windows.iter().enumerate() {
        let method = win.selection;
        let urls = &window_urls[w_idx][..window_urls[w_idx].len().min(64)];
        if urls.is_empty() {
            per_window.push(None);
            continue;
        }
        let mut fold: Option<Fold> = None;
        let mut taken = 0usize;
        let mut any_ok = false;
        let mut last_err: Option<TilerError> = None;

        for (scene_i, u) in urls.iter().enumerate() {
            if scene_i > 0 {
                tokio::task::consume_budget().await;
            }
            let cog = match ctx
                .open_cog(u)
                .await
                .map(|c| ctx.store.with_nodata(&c, opts.nodata))
            {
                Ok(c) => c,
                Err(e) if e.is_fatal() => return Err(e),
                Err(TilerError::Io(e)) => {
                    last_err = Some(asset_fetch_error(u, e));
                    continue;
                }
                Err(e) => {
                    last_err = Some(e);
                    continue;
                }
            };
            let cogs = [cog];
            let full = cogs[0].index.full_res();
            let db = data_band_count(full).max(1);
            let mut scene_bands = if opts.bidx.is_empty() {
                RenderStyle::MultiBand {
                    bands_1based: (1..=db).collect(),
                }
            } else {
                for &b in opts.bidx {
                    if b == 0 || b > full.samples_per_pixel {
                        return Err(TilerError::BadRequest(format!(
                            "band index b{b} out of range (dataset has {} bands)",
                            full.samples_per_pixel
                        )));
                    }
                }
                RenderStyle::MultiBand {
                    bands_1based: opts.bidx.to_vec(),
                }
            };
            if opts.unscale {
                apply_unscale_for_cog(&mut scene_bands, &cogs);
            }
            let resample = resolve_resample_for_cog(&cogs[0]);
            let raw = match render_crs_bbox_style_with_ortho(
                ctx,
                &cogs,
                bbox,
                dst_crs,
                out_w,
                out_h,
                poly_mask,
                &scene_bands,
                resample,
                OutputFormat::RawF32,
                opts.nodata,
                None,
                None,
                true,
                opts.unscale,
                &OrthoOptions::default(),
            )
            .await
            {
                Ok(b) => b,
                Err(TilerError::NotFound(_)) => continue,
                Err(e) => return Err(e),
            };
            any_ok = true;
            if total_px == 0 || raw.len() % (total_px * 4) != 0 {
                continue;
            }
            let nb = raw.len() / (total_px * 4);
            if nb == 0 {
                continue;
            }
            let fold_ref = match &mut fold {
                Some(f) => f,
                None => {
                    if method.by_last_band() && nb < 2 {
                        return Err(TilerError::BadRequest(
                            "pixel_selection by the last band needs at least two bands".into(),
                        ));
                    }
                    Fold::<f32>::check_working_limit(
                        method,
                        nb,
                        total_px,
                        per_window_budget,
                        "temporal window tile_size, width, height, or band count",
                    )
                    .map_err(crate::mosaic::engine::catalog_err_to_tiler)?;
                    let integer = reads_whole_numbers(opts.unscale, &scene_bands, full.sample_type);
                    let absent = opts.nodata.map(|v| v as f32).or(cogs[0].index.nodata).unwrap_or(0.0);
                    fold.insert(
                        Fold::try_new(
                            method,
                            nb,
                            total_px,
                            integer,
                            method.accepts_quality_expr().then_some(opts.quality_expr).flatten(),
                        )
                        .map_err(crate::mosaic::engine::catalog_err_to_tiler)?
                        .absent_as(absent),
                    )
                }
            };
            if fold_ref.bands() != nb {
                continue;
            }
            taken += 1;
            Fold::<f32>::check_held_limit(
                method,
                taken,
                nb,
                total_px,
                per_window_budget,
                "temporal window scene count, tile_size, or band count",
            )
            .map_err(crate::mosaic::engine::catalog_err_to_tiler)?;
            fold_ref.add_le_bytes(&raw);
            used_assets.push(format!("t{}:{u}", w_idx + 1));
            if fold_ref.is_done() {
                break;
            }
        }

        if !any_ok
            && let Some(err) = last_err
        {
            return Err(err);
        }
        let finished = fold.and_then(Fold::finish);
        if let Some(ref sel) = finished {
            ref_bands.get_or_insert(sel.bands);
        }
        per_window.push(finished);
    }

    if per_window.iter().all(Option::is_none) {
        return Err(empty_err());
    }

    let fallback_nb = ref_bands
        .unwrap_or(if opts.bidx.is_empty() { 1 } else { opts.bidx.len() })
        .max(1);
    let mut window_bands = Vec::with_capacity(n_epochs);
    let mut all_planes: Vec<Vec<f32>> = Vec::new();
    for sel_opt in per_window {
        match sel_opt {
            Some(sel) => {
                window_bands.push(sel.bands);
                for b in 0..sel.bands {
                    all_planes.push(sel.values[b * total_px..(b + 1) * total_px].to_vec());
                }
            }
            None => {
                window_bands.push(fallback_nb);
                for _ in 0..fallback_nb {
                    all_planes.push(vec![f32::NAN; total_px]);
                }
            }
        }
    }

    let (rewritten, _, _) = rewrite_temporal_window_expr(opts.expr_raw, &window_bands, None)?;
    let orig_parts: Vec<&str> = expression_parts(opts.expr_raw).collect();
    let rw_parts: Vec<&str> = expression_parts(&rewritten).collect();
    let mut out_vals = Vec::with_capacity(rw_parts.len().max(1) * total_px);
    for part in &rw_parts {
        let prog = ExprProgram::compile_with_limit(part, 1024).map_err(|e| {
            TilerError::BadRequest(format!("invalid temporal window expression '{part}': {e}"))
        })?;
        let plane = eval_expr_on_planes(&prog, &all_planes, total_px)?;
        out_vals.extend_from_slice(&plane);
    }

    Ok(TemporalComposite {
        selected: Selected {
            bands: rw_parts.len().max(1),
            values: out_vals,
        },
        used_assets,
        expr_descs: orig_parts.into_iter().map(str::to_string).collect(),
    })
}

/// Compute polygon zonal statistics for a multi-window temporal mosaic.
#[allow(clippy::too_many_arguments)]
pub async fn compute_temporal_mask_stats_native<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    catalog: &dyn SceneCatalog,
    windows: &[TemporalWindow],
    opts: &TemporalRasterOpts<'_>,
    mask: &PolygonMask,
    mut bbox: [f64; 4],
    max_size: u32,
    width: Option<u32>,
    height: Option<u32>,
    stats_opts: &StatsOptions,
    resolve_resample_for_cog: impl Fn(&OpenedCog) -> ResampleMode,
    apply_unscale_for_cog: impl Fn(&mut RenderStyle, &[Arc<OpenedCog>]),
) -> Result<(Value, Vec<String>), TilerError> {
    if mask.is_empty() {
        return Ok((
            crate::zonal_native::empty_single_band_stats_json("b1", stats_opts),
            Vec::new(),
        ));
    }
    crate::geo::pad_degenerate_wgs84_bbox(&mut bbox);
    let bbox_3857 = wgs84_bbox_to_3857(bbox);
    let window_urls = query_catalog_windows(catalog, windows, bbox_3857, None).await?;
    let (def_w, def_h) = aspect_preserving_dims(bbox, max_size);
    let (out_w, out_h) = resolve_query_dims(def_w, def_h, width, height);
    let comp = composite_temporal_windows_raster(
        ctx,
        opts,
        windows,
        &window_urls,
        bbox,
        &CrsModel::Geographic,
        out_w,
        out_h,
        None,
        || TilerError::NotFound("no matching scenes in temporal windows".into()),
        resolve_resample_for_cog,
        apply_unscale_for_cog,
    )
    .await?;
    let stats = compute_temporal_feature_stats(
        &comp.selected,
        &comp.expr_descs,
        out_w,
        out_h,
        bbox,
        mask,
        stats_opts,
    );
    Ok((stats, comp.used_assets))
}

/// Compute global statistics for a multi-window temporal mosaic over `wgs_bbox`.
#[allow(clippy::too_many_arguments)]
pub async fn compute_temporal_global_stats_native<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    catalog: &dyn SceneCatalog,
    windows: &[TemporalWindow],
    opts: &TemporalRasterOpts<'_>,
    wgs_bbox: [f64; 4],
    max_size: u32,
    width: Option<u32>,
    height: Option<u32>,
    stats_opts: &StatsOptions,
    resolve_resample_for_cog: impl Fn(&OpenedCog) -> ResampleMode,
    apply_unscale_for_cog: impl Fn(&mut RenderStyle, &[Arc<OpenedCog>]),
) -> Result<(Value, Vec<String>), TilerError> {
    let bbox_3857 = wgs84_bbox_to_3857(wgs_bbox);
    let window_urls = query_catalog_windows(catalog, windows, bbox_3857, None).await?;
    let (def_w, def_h) = aspect_preserving_dims(wgs_bbox, max_size);
    let (out_w, out_h) = resolve_query_dims(def_w, def_h, width, height);
    let comp = composite_temporal_windows_raster(
        ctx,
        opts,
        windows,
        &window_urls,
        wgs_bbox,
        &CrsModel::Geographic,
        out_w,
        out_h,
        None,
        || TilerError::NotFound("no matching scenes in temporal windows".into()),
        resolve_resample_for_cog,
        apply_unscale_for_cog,
    )
    .await?;
    let n_px = (out_w as usize).saturating_mul(out_h as usize);
    let mut map = Map::new();
    for b in 0..comp.selected.bands {
        let desc = comp
            .expr_descs
            .get(b)
            .cloned()
            .unwrap_or_else(|| format!("b{}", b + 1));
        map.insert(
            format!("b{}", b + 1),
            compute_f32_band_stats_with_context(
                ctx,
                &comp.selected.values[b * n_px..(b + 1) * n_px],
                &desc,
                stats_opts,
            ),
        );
    }
    Ok((Value::Object(map), comp.used_assets))
}

/// Compute exact zonal polygon statistics over a temporal composite [`Selected`] buffer.
pub fn compute_temporal_feature_stats(
    selected: &Selected,
    expr_descs: &[String],
    out_w: u32,
    out_h: u32,
    wgs_b: [f64; 4],
    mask: &PolygonMask,
    stats_opts: &StatsOptions,
) -> Value {
    let n_px = (out_w as usize).saturating_mul(out_h as usize);
    let keys: Vec<String> = (0..selected.bands).map(|b| format!("b{}", b + 1)).collect();
    let plane_refs: Vec<(&str, &str, &[f32])> = (0..selected.bands)
        .map(|b| {
            let desc = expr_descs
                .get(b)
                .map(String::as_str)
                .unwrap_or(keys[b].as_str());
            (keys[b].as_str(), desc, &selected.values[b * n_px..(b + 1) * n_px])
        })
        .collect();
    cogzilla_zonal::compute_exact_grid_polygon_stats_in_crs(
        &plane_refs,
        wgs_b,
        &CrsModel::Geographic,
        out_w as usize,
        out_h as usize,
        mask,
        stats_opts,
    )
}

/// Encode raw f32 / NPY output bytes from a temporal [`Selected`] composite.
pub fn encode_temporal_raw_f32_or_npy(
    selected: &Selected,
    out_w: u32,
    out_h: u32,
    is_npy: bool,
    return_mask: bool,
) -> bytes::Bytes {
    crate::encode::encode_raw_f32_or_npy(
        &selected.values,
        selected.bands,
        out_w,
        out_h,
        is_npy,
        return_mask,
    )
}

/// Resolved TMS geometry and per-window scene URLs for a temporal mosaic tile request.
#[derive(Debug)]
pub struct TemporalTilePlan {
    pub buf_bbox: [f64; 4],
    pub dst_crs: CrsModel,
    pub dst_epsg: u16,
    pub out_dim: u32,
    pub window_urls: Vec<Vec<String>>,
    pub all_urls: Vec<String>,
}

/// Resolve TMS bounds, CRS, output size, and intersecting per-window URLs for a temporal tile.
#[allow(clippy::too_many_arguments)]
pub async fn prepare_temporal_tile_plan(
    catalog: &dyn SceneCatalog,
    windows: &[TemporalWindow],
    tms: &str,
    z: u8,
    x: u32,
    y: u32,
    sc: Option<u32>,
    tile_size: u32,
    buffer: f32,
) -> Result<TemporalTilePlan, TilerError> {
    if z > 30 {
        return Err(TilerError::BadRequest(format!(
            "invalid zoom level z={z} (expected 0..=30)"
        )));
    }
    let tms_def = cogzilla_tms::lookup_tms(tms)
        .ok_or_else(|| TilerError::NotFound(format!("unknown TileMatrixSet '{tms}'")))?;
    let query_ts = match sc {
        Some(s) if (1..=4).contains(&s) => s * 256,
        _ => tile_size,
    };
    let buf_bbox = tms_def
        .tile_bounds(z, x, y, buffer, query_ts)
        .ok_or_else(|| {
            TilerError::NotFound(format!("tile coordinate ({tms}/{z}/{x}/{y}) out of range"))
        })?;
    let dst_crs = tms_def.crs_model()?;
    let out_dim = (query_ts as f32 + 2.0 * buffer).round() as u32;
    let bbox_3857 = if tms_def.epsg == 3857 {
        buf_bbox
    } else {
        wgs84_bbox_to_3857(crate::geo::bbox_to_wgs84(buf_bbox, Some(&dst_crs))?)
    };
    let grid = SampleGrid::for_image(out_dim, out_dim, tms_def.epsg == 3857);
    let window_urls = query_catalog_windows(catalog, windows, bbox_3857, grid).await?;
    let all_urls = window_urls.iter().flatten().cloned().collect();
    Ok(TemporalTilePlan {
        buf_bbox,
        dst_crs,
        dst_epsg: tms_def.epsg,
        out_dim,
        window_urls,
        all_urls,
    })
}

/// Build fallback `t{k}:{url}` asset labels when a cached temporal tile hit did not populate
/// per-render `used_assets`.
pub fn format_window_asset_labels(window_urls: &[Vec<String>]) -> Vec<String> {
    let mut out = Vec::new();
    for (i, ulist) in window_urls.iter().enumerate() {
        for u in ulist {
            out.push(format!("t{}:{u}", i + 1));
        }
    }
    out
}
