//! Thin `/stac/*` asset-resolution, bounds, and multi-epoch planning glue over [`cogzilla_tiler::stac`].

use crate::stac::{EpochFootprintMode, ResolvedAssets, StacRasterAsset, select_stac_asset_names};
use bytes::Bytes;
use cogzilla_tiler::deps::kernel::ResampleMode;
use cogzilla_tiler::RenderStyle;
use cogzilla_tiler::metadata::build_cog_info_with_ortho;
use crate::engine::{EngineError, TileEngine};
use crate::http::band_request::{BboxDimsQuery, aspect_preserving_dims, resolve_bbox_query_dims_with_ortho, resolve_resample};
use crate::http::geo::dataset_native_crs_and_bounds_with_ortho;
use crate::http::ogc::{OutputStyleSpec, build_resolved_style_for_output, build_style_for_output};
use crate::http::parsing::{apply_info_bounds_crs_with_native, resolve_query_dims};
use crate::http::query::ParsedQuery;
use crate::http::stac_helpers::{expand_stac_asset_bidx, stac_entry_options, stac_zarr_slot_opts};
use crate::stac::{StacItem, StacSource};
use std::sync::Arc;
use cogzilla_tiler::stac::route_ops::{ResolvedStacExpanded, ResolvedStacRaw};
use cogzilla_tiler::stac::server_helpers::check_epoch_bounds_overlap;
use cogzilla_tiler::stac::server_ops::compute_epochs_wgs84_bounds_native;
use cogzilla_tiler::stac::server_render::target_grid_asset_index;
use cogzilla_tiler::{CogReader, DatasetReader, RenderPath, RenderPlan, StacReader};
use cogzilla_tiler::deps::tms::GeoBox;

use crate::stac::resolve_stac_assets_poly;

type NativeStacReader = StacReader<cogzilla_tiler::deps::io::CogStore, Arc<cogzilla_tiler::deps::io::CogStore>>;

pub(super) fn stac_reader_from_assets(
    engine: &TileEngine,
    item: &Arc<StacItem>,
    names: Vec<String>,
    assets: &[StacRasterAsset],
    slot_bands: Option<Vec<u16>>,
    rewritten_expr: Option<String>,
) -> NativeStacReader {
    let resolved = if assets.iter().all(|a| matches!(a, StacRasterAsset::Cog(_))) {
        cogzilla_tiler::stac::ResolvedAssets::AllCog(
            assets.iter().filter_map(|a| a.as_cog().cloned()).collect(),
        )
    } else {
        cogzilla_tiler::stac::ResolvedAssets::Mixed(
            assets.iter().map(StacRasterAsset::to_tiler_asset).collect(),
        )
    };
    NativeStacReader::from_opened(
        Arc::clone(&engine.tiler),
        Arc::clone(item),
        names,
        resolved,
        slot_bands,
        rewritten_expr,
    )
}

pub(super) async fn render_stac_with_plan(
    engine: &TileEngine,
    item: &Arc<StacItem>,
    names: Vec<String>,
    assets: &[StacRasterAsset],
    slot_bands: Option<Vec<u16>>,
    geobox: &GeoBox,
    plan: &RenderPlan,
) -> Result<Bytes, EngineError> {
    let reader = stac_reader_from_assets(engine, item, names, assets, slot_bands, None);
    let out = reader.render(geobox, plan).await?;
    debug_assert_ne!(out.path, RenderPath::Generic);
    Ok(out.bytes)
}

pub(super) async fn resolve_stac_poly(
    engine: &TileEngine, item: &StacItem, pq: &ParsedQuery, expr_raw: Option<&str>, nodata: Option<f64>, require_pinned: bool,
) -> Result<(Vec<String>, ResolvedAssets, Option<String>), EngineError> {
    let names = select_stac_asset_names(item, &pq.assets, expr_raw)?;
    let slot_opts = stac_zarr_slot_opts(pq, &names);
    resolve_stac_assets_poly(
        engine,
        item,
        &pq.assets,
        &slot_opts,
        expr_raw,
        &crate::stac::StacZarrOpenOpts {
            top_variable: pq.zarr_variable.as_deref(),
            top_group: pq.zarr_group.as_deref(),
            top_sel: &pq.zarr_sel,
            decode_times: pq.zarr_decode_times,
            nodata,
            require_pinned,
        },
    ).await
}

pub(super) fn primary_query_dims_with_ortho(
    engine: &TileEngine,
    asset: &StacRasterAsset,
    query: &BboxDimsQuery<'_>,
) -> (u32, u32) {
    match asset {
        StacRasterAsset::Cog(cog) => resolve_bbox_query_dims_with_ortho(engine, cog, query),
        StacRasterAsset::Zarr(_) => {
            let (dw, dh) = aspect_preserving_dims(query.dst_bbox, query.max_dim);
            resolve_query_dims(dw, dh, query.q_w, query.q_h)
        }
    }
}

pub(super) fn primary_resample(engine: &TileEngine, pq: &ParsedQuery, asset: &StacRasterAsset, dst_epsg: u16) -> ResampleMode {
    match asset { StacRasterAsset::Cog(cog) => resolve_resample(Some(engine), pq, Some(cog), dst_epsg), StacRasterAsset::Zarr(_) => pq.resample }
}

pub(super) fn target_grid_asset<'a>(assets: &'a [StacRasterAsset], style: &RenderStyle) -> &'a StacRasterAsset {
    &assets[target_grid_asset_index(assets.len(), style)]
}

pub(super) async fn build_resolved_style_for_assets(
    engine: &TileEngine,
    pq: &mut ParsedQuery,
    assets: &[StacRasterAsset],
    spec: &OutputStyleSpec<'_>,
) -> Result<RenderStyle, EngineError> {
    if assets.iter().all(|a| matches!(a, StacRasterAsset::Cog(_))) {
        let cogs: Vec<_> = assets.iter().filter_map(|a| a.as_cog().cloned()).collect();
        build_resolved_style_for_output(engine, pq, &cogs, spec).await
    } else {
        build_style_for_output(pq, spec.default_bands, spec.sample_type, spec.fmt, spec.ct)
    }
}

pub(super) fn asset_info_json(
    engine: &TileEngine, asset: &StacRasterAsset, bounds_crs: Option<&(cogzilla_tiler::deps::proj::CrsModel, u16)>, ortho: &cogzilla_tiler::ortho::OrthoOptions,
) -> Result<serde_json::Value, EngineError> {
    let (mut info, wgs84, native) = match asset {
        StacRasterAsset::Cog(cog) => {
            let native = if bounds_crs.is_some() && cog.index.full_res().gcp_poly.is_none() {
                Some(dataset_native_crs_and_bounds_with_ortho(engine, cog, ortho)?)
            } else {
                None
            };
            (
                build_cog_info_with_ortho(&engine.tiler, cog, ortho)?,
                CogReader::from_opened(Arc::clone(&engine.tiler), Arc::clone(cog)).info_with_ortho(ortho)?.bounds_wgs84,
                native,
            )
        }
        StacRasterAsset::Zarr(z) => (crate::http::zarr::build_zarr_asset_info_value(z), z.wgs84_bounds, None),
    };
    if bounds_crs.is_some() {
        let native_ref = native.as_ref().map(|(c, e, b)| (c, *e, *b));
        apply_info_bounds_crs_with_native(&mut info, wgs84, native_ref, bounds_crs)?;
    }
    Ok(info)
}

pub(super) async fn compute_epochs_wgs84_bounds(
    engine: &TileEngine, items: &[Arc<StacItem>],
    pre_resolved: Option<(&[StacRasterAsset], &[usize], &[usize], EpochFootprintMode)>, pq: &ParsedQuery,
) -> Result<[f64; 4], EngineError> {
    let ortho = pq.ortho_options();
    let specs: Vec<crate::stac::AssetSpec> = pq.asset_entries.iter().map(|e| crate::stac::AssetSpec {
        name: e.name.clone(), bands: e.bands.clone(), expression: e.expression.clone(),
        variable: e.variable.clone(), group: e.group.clone(), sel: e.sel.clone(),
    }).collect();
    compute_epochs_wgs84_bounds_native(
        &engine.tiler, items, pre_resolved, &pq.assets, &specs, &pq.asset_bidx_by_name,
        pq.expr_raw.as_deref(), &pq.bidx, &ortho,
        |item, names| async move {
            let slot_opts = stac_zarr_slot_opts(pq, &names);
            let (_, resolved, _) = resolve_stac_assets_poly(
                engine,
                &item,
                &names,
                &slot_opts,
                None,
                &crate::stac::StacZarrOpenOpts {
                    top_variable: pq.zarr_variable.as_deref(),
                    top_group: pq.zarr_group.as_deref(),
                    top_sel: &pq.zarr_sel,
                    decode_times: pq.zarr_decode_times,
                    nodata: None,
                    require_pinned: false,
                },
            ).await?;
            Ok(resolved.as_polymorphic())
        },
    ).await
}

pub(super) fn check_epochs_intersect_wgs84(
    engine: &TileEngine, items: &[Arc<StacItem>], assets: &[StacRasterAsset],
    slot_epochs: &[usize], referenced_epochs: &[usize], footprint_mode: EpochFootprintMode, query_wgs: [f64; 4],
) -> Result<(), EngineError> {
    if items.len() <= 1 { return Ok(()); }
    let ortho = cogzilla_tiler::ortho::OrthoOptions::default();
    let bounds: Vec<_> = assets.iter().map(|a| a.wgs84_bounds_with_ortho(&engine.tiler, &ortho).ok()).collect();
    check_epoch_bounds_overlap(&bounds, slot_epochs, referenced_epochs, footprint_mode, query_wgs)
}

pub(super) async fn resolve_stac_epochs_raw(
    engine: &TileEngine, stac_source: &StacSource, pq: &ParsedQuery,
    expr_raw: Option<&str>, nodata: Option<f64>, require_pinned: bool,
) -> Result<ResolvedStacRaw, EngineError> {
    let items = stac_source.load_epochs(engine).await?;
    if items.len() == 1 {
        let (names, resolved, rewritten_expr) = resolve_stac_poly(engine, &items[0], pq, expr_raw, nodata, require_pinned).await?;
        let slot_epochs = vec![1usize; names.len()];
        return Ok(ResolvedStacRaw {
            items, names, resolved, rewritten_expr, plan: None, slot_epochs,
            referenced_epochs: vec![1], footprint_mode: EpochFootprintMode::Union,
        });
    }
    let plan = crate::stac::plan_multi_epoch_stac(&items, &pq.asset_entries, &pq.asset_bidx_by_name, expr_raw, &pq.bidx)?;
    let resolved = crate::stac::open_multi_epoch_assets(
        engine,
        &items,
        &plan,
        &crate::stac::StacZarrOpenOpts {
            top_variable: pq.zarr_variable.as_deref(),
            top_group: pq.zarr_group.as_deref(),
            top_sel: &pq.zarr_sel,
            decode_times: pq.zarr_decode_times,
            nodata,
            require_pinned,
        },
    ).await?;
    Ok(ResolvedStacRaw {
        slot_epochs: plan.selections.iter().map(|s| s.epoch_1based).collect(),
        names: plan.qualified_names.clone(), rewritten_expr: plan.rewritten_expr.clone(),
        referenced_epochs: plan.referenced_epochs.clone(), footprint_mode: plan.footprint_mode,
        items, resolved, plan: Some(plan),
    })
}

pub(super) struct SelectedStacTilePlan {
    pub(super) items: Vec<Arc<StacItem>>,
    pub(super) names: Vec<String>,
    pub(super) multi_epoch_plan: Option<crate::stac::MultiEpochPlan>,
    pub(super) zarr_urls: Vec<String>,
    pub(super) cog_urls: Vec<String>,
}

fn push_unique_url(out: &mut Vec<String>, url: &str) {
    if !out.iter().any(|existing| existing == url) {
        out.push(url.to_string());
    }
}

/// Metadata-only STAC tile asset selection: loads item documents (from cache or store) and
/// resolves ONLY the selected asset names and hrefs (plus any auxiliary DEM dependency) without
/// opening any raster/pixel files.
pub(super) async fn plan_stac_tile_assets(
    engine: &TileEngine,
    stac_source: &StacSource,
    pq: &ParsedQuery,
) -> Result<SelectedStacTilePlan, EngineError> {
    let items = stac_source.load_epochs(engine).await?;
    let mut zarr_urls = Vec::new();
    let mut cog_urls = Vec::new();

    let (names, multi_epoch_plan) = if items.len() == 1 {
        let item = &items[0];
        let names = select_stac_asset_names(item, &pq.assets, pq.expr_raw.as_deref())?;
        for name in &names {
            if let Some(meta) = item.assets.get(name) {
                if meta.format == crate::stac::AssetFormat::Zarr {
                    push_unique_url(&mut zarr_urls, &meta.href);
                } else {
                    push_unique_url(&mut cog_urls, &meta.href);
                }
            }
        }
        (names, None)
    } else {
        let plan = crate::stac::plan_multi_epoch_stac(
            &items,
            &pq.asset_entries,
            &pq.asset_bidx_by_name,
            pq.expr_raw.as_deref(),
            &pq.bidx,
        )?;
        let names = plan.qualified_names.clone();
        for sel in &plan.selections {
            if let Some(item) = items.get(sel.epoch_1based.saturating_sub(1))
                && let Some(meta) = item.assets.get(&sel.asset_name)
            {
                if meta.format == crate::stac::AssetFormat::Zarr {
                    push_unique_url(&mut zarr_urls, &meta.href);
                } else {
                    push_unique_url(&mut cog_urls, &meta.href);
                }
            }
        }
        (names, Some(plan))
    };

    if let Some(dem_url) = pq.dem_url.as_deref() {
        push_unique_url(&mut cog_urls, dem_url);
    }

    Ok(SelectedStacTilePlan {
        items,
        names,
        multi_epoch_plan,
        zarr_urls,
        cog_urls,
    })
}

/// Open the raster/Zarr assets for a pre-selected [`SelectedStacTilePlan`] (invoked only by the
/// singleflight leader on cache miss).
pub(super) async fn open_stac_tile_plan_for_render(
    engine: &TileEngine,
    plan: SelectedStacTilePlan,
    pq: &mut ParsedQuery,
    stac_prefix: &str,
    require_pinned: bool,
) -> Result<ResolvedStacExpanded, EngineError> {
    if plan.items.len() == 1 {
        let slot_opts = stac_zarr_slot_opts(pq, &plan.names);
        let (names, resolved, rewritten_expr) = resolve_stac_assets_poly(
            engine,
            &plan.items[0],
            &pq.assets,
            &slot_opts,
            pq.expr_raw.as_deref(),
            &crate::stac::StacZarrOpenOpts {
                top_variable: pq.zarr_variable.as_deref(),
                top_group: pq.zarr_group.as_deref(),
                top_sel: &pq.zarr_sel,
                decode_times: pq.zarr_decode_times,
                nodata: pq.nodata,
                require_pinned,
            },
        )
        .await?;
        let rewritten_expr = if stac_prefix != "stac" { pq.expr_raw.clone() } else { rewritten_expr };
        let selection_opts = stac_entry_options(pq, &names);
        let (assets, slot_bands) = expand_stac_asset_bidx(
            pq,
            &names,
            resolved.as_polymorphic(),
            rewritten_expr,
            stac_prefix == "stac",
        )?;
        let slot_epochs = vec![1usize; assets.len()];
        return Ok(ResolvedStacExpanded {
            items: plan.items,
            names,
            assets,
            slot_bands,
            slot_epochs,
            referenced_epochs: vec![1],
            footprint_mode: EpochFootprintMode::Union,
            slot_descriptions: None,
            selection_opts,
            rewritten_expr: pq.expr_raw.clone(),
        });
    }
    let Some(multi_plan) = plan.multi_epoch_plan else {
        return Err(EngineError::BadRequest("internal error: multi-epoch plan missing".into()));
    };
    let resolved = crate::stac::open_multi_epoch_assets(
        engine,
        &plan.items,
        &multi_plan,
        &crate::stac::StacZarrOpenOpts {
            top_variable: pq.zarr_variable.as_deref(),
            top_group: pq.zarr_group.as_deref(),
            top_sel: &pq.zarr_sel,
            decode_times: pq.zarr_decode_times,
            nodata: pq.nodata,
            require_pinned,
        },
    )
    .await?;
    let raw = ResolvedStacRaw {
        slot_epochs: multi_plan.selections.iter().map(|s| s.epoch_1based).collect(),
        names: multi_plan.qualified_names.clone(),
        rewritten_expr: multi_plan.rewritten_expr.clone(),
        referenced_epochs: multi_plan.referenced_epochs.clone(),
        footprint_mode: multi_plan.footprint_mode,
        items: plan.items,
        resolved,
        plan: Some(multi_plan),
    };
    let expr_orig = pq.expr_raw.take();
    let (expanded, clear_bidx) = cogzilla_tiler::stac::route_ops::finalize_multi_epoch_render(
        raw,
        expr_orig.as_deref(),
        pq.asset_as_band,
    )?;
    pq.expr_raw = expanded.rewritten_expr.clone();
    pq.asset_exprs.clear();
    pq.asset_bidx.clear();
    if clear_bidx {
        pq.bidx.clear();
    }
    Ok(expanded)
}

pub(super) async fn resolve_stac_epochs_for_render(
    engine: &TileEngine, stac_source: &StacSource, pq: &mut ParsedQuery, stac_prefix: &str, require_pinned: bool,
) -> Result<ResolvedStacExpanded, EngineError> {
    let raw = resolve_stac_epochs_raw(engine, stac_source, pq, pq.expr_raw.as_deref(), pq.nodata, require_pinned).await?;
    if raw.items.len() == 1 {
        let rewritten_expr = if stac_prefix != "stac" { pq.expr_raw.clone() } else { raw.rewritten_expr };
        let selection_opts = stac_entry_options(pq, &raw.names);
        let (assets, slot_bands) = expand_stac_asset_bidx(pq, &raw.names, raw.resolved.as_polymorphic(), rewritten_expr, stac_prefix == "stac")?;
        let slot_epochs = vec![1usize; assets.len()];
        return Ok(ResolvedStacExpanded {
            items: raw.items, names: raw.names, assets, slot_bands, slot_epochs,
            referenced_epochs: vec![1], footprint_mode: EpochFootprintMode::Union,
            slot_descriptions: None, selection_opts, rewritten_expr: pq.expr_raw.clone(),
        });
    }
    let expr_orig = pq.expr_raw.take();
    let (expanded, clear_bidx) = cogzilla_tiler::stac::route_ops::finalize_multi_epoch_render(raw, expr_orig.as_deref(), pq.asset_as_band)?;
    pq.expr_raw = expanded.rewritten_expr.clone();
    pq.asset_exprs.clear();
    pq.asset_bidx.clear();
    if clear_bidx { pq.bidx.clear(); }
    Ok(expanded)
}
