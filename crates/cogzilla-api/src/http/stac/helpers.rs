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

pub(super) type PreResolvedStacEpochAssets<'a> =
    (&'a [StacRasterAsset], &'a [usize], &'a [usize], EpochFootprintMode);

pub(super) async fn compute_epochs_wgs84_bounds(
    engine: &TileEngine, items: &[Arc<StacItem>],
    pre_resolved: Option<PreResolvedStacEpochAssets<'_>>, pq: &ParsedQuery,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http::query::parse_query as parse_query_opt;
    use crate::stac::stac_item_from_json;
    use cogzilla_tiler::deps::proj::CrsModel;
    use cogzilla_tiler::deps::raster::SampleType;
    use cogzilla_tiler::deps::tiff::geotiff::{GeoTiffGridSpec, write_geotiff_typed_f64};
    use std::path::PathBuf;

    fn parse_query(raw: &str) -> ParsedQuery {
        parse_query_opt((!raw.is_empty()).then_some(raw))
    }

    struct TempFile(PathBuf);
    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn write_tiny_cog(tag: &str, bounds: [f64; 4], fill: f64) -> TempFile {
        let path = std::env::temp_dir().join(format!(
            "cogzilla_stac_helpers_{tag}_{}.tif",
            std::process::id()
        ));
        let tif = write_geotiff_typed_f64(
            &[fill; 16],
            1,
            SampleType::Uint8,
            GeoTiffGridSpec::uncompressed(4, 4, bounds, 4326, false),
        );
        std::fs::write(&path, tif.as_ref()).expect("write synthetic cog");
        TempFile(path)
    }

    fn item_json_with_assets(
        id: &str,
        bbox: [f64; 4],
        red_href: &str,
        nir_href: &str,
        zarr_href: Option<&str>,
    ) -> serde_json::Value {
        let mut assets = serde_json::json!({
            "red": {
                "href": red_href,
                "type": "image/tiff; application=geotiff; profile=cloud-optimized"
            },
            "red_dup": {
                "href": red_href,
                "type": "image/tiff; application=geotiff; profile=cloud-optimized"
            },
            "nir": {
                "href": nir_href,
                "type": "image/tiff; application=geotiff; profile=cloud-optimized"
            }
        });
        if let Some(zh) = zarr_href {
            assets["temp"] = serde_json::json!({
                "href": zh,
                "type": "application/vnd+zarr"
            });
        }
        serde_json::json!({
            "type": "Feature",
            "stac_version": "1.0.0",
            "id": id,
            "geometry": {
                "type": "Polygon",
                "coordinates": [[
                    [bbox[0], bbox[1]], [bbox[2], bbox[1]],
                    [bbox[2], bbox[3]], [bbox[0], bbox[3]], [bbox[0], bbox[1]]
                ]]
            },
            "bbox": bbox,
            "properties": { "datetime": "2025-06-01T00:00:00Z" },
            "links": [],
            "assets": assets
        })
    }

    fn item_with_assets(
        id: &str,
        bbox: [f64; 4],
        red_href: &str,
        nir_href: &str,
        zarr_href: Option<&str>,
    ) -> Arc<StacItem> {
        let json = item_json_with_assets(id, bbox, red_href, nir_href, zarr_href);
        let base = std::env::temp_dir().join("cogzilla_stac_base_item.json");
        Arc::new(stac_item_from_json(&json, &base.to_string_lossy()))
    }

    fn write_item_json(tag: &str, json: &serde_json::Value) -> TempFile {
        let path = std::env::temp_dir().join(format!(
            "cogzilla_stac_helpers_{tag}_{}.json",
            std::process::id()
        ));
        std::fs::write(&path, serde_json::to_vec(json).unwrap()).expect("write synthetic stac item");
        TempFile(path)
    }

    #[test]
    fn push_unique_url_deduplicates_preserving_order() {
        let mut urls = Vec::new();
        push_unique_url(&mut urls, "https://a.example/1.tif");
        push_unique_url(&mut urls, "https://a.example/2.tif");
        push_unique_url(&mut urls, "https://a.example/1.tif");
        push_unique_url(&mut urls, "https://a.example/3.tif");
        assert_eq!(
            urls,
            vec![
                "https://a.example/1.tif".to_string(),
                "https://a.example/2.tif".to_string(),
                "https://a.example/3.tif".to_string(),
            ]
        );
    }

    #[tokio::test]
    async fn plan_stac_tile_assets_single_epoch_handles_cogs_zarr_dedup_expr_and_errors() {
        let engine = TileEngine::new(1024 * 1024);
        let item = item_with_assets(
            "single-1",
            [0.0, 0.0, 1.0, 1.0],
            "https://example.com/red.tif",
            "https://example.com/nir.tif",
            Some("https://example.com/temp.zarr"),
        );
        let src = StacSource::Item(Arc::clone(&item));

        // Duplicate href across red + red_dup is deduplicated in cog_urls
        let pq_dup = parse_query("assets=red&assets=red_dup");
        let plan_dup = plan_stac_tile_assets(&engine, &src, &pq_dup).await.unwrap();
        assert_eq!(plan_dup.names, vec!["red", "red_dup"]);
        assert!(plan_dup.multi_epoch_plan.is_none());
        assert_eq!(plan_dup.cog_urls, vec!["https://example.com/red.tif"]);
        assert!(plan_dup.zarr_urls.is_empty());

        // Zarr asset goes to zarr_urls
        let pq_zarr = parse_query("assets=temp");
        let plan_zarr = plan_stac_tile_assets(&engine, &src, &pq_zarr).await.unwrap();
        assert_eq!(plan_zarr.zarr_urls, vec!["https://example.com/temp.zarr"]);
        assert!(plan_zarr.cog_urls.is_empty());

        // Expression resolves referenced assets without explicit assets=
        let pq_expr = parse_query("expression=(nir-red)/(nir+red)");
        let plan_expr = plan_stac_tile_assets(&engine, &src, &pq_expr).await.unwrap();
        assert_eq!(plan_expr.cog_urls.len(), 2);
        assert!(plan_expr.cog_urls.contains(&"https://example.com/red.tif".to_string()));
        assert!(plan_expr.cog_urls.contains(&"https://example.com/nir.tif".to_string()));

        // Unknown asset name leaves cog_urls/zarr_urls empty; item with no assets errors when none requested
        let pq_missing = parse_query("assets=does_not_exist");
        let plan_missing = plan_stac_tile_assets(&engine, &src, &pq_missing).await.unwrap();
        assert!(plan_missing.cog_urls.is_empty() && plan_missing.zarr_urls.is_empty());

        let empty_json = serde_json::json!({
            "type": "Feature",
            "stac_version": "1.0.0",
            "id": "empty",
            "geometry": null,
            "properties": {},
            "links": [],
            "assets": {}
        });
        let empty_item = Arc::new(stac_item_from_json(&empty_json, "/tmp/empty.json"));
        let pq_empty = parse_query("");
        assert!(plan_stac_tile_assets(&engine, &StacSource::Item(empty_item), &pq_empty).await.is_err());
    }

    #[tokio::test]
    async fn plan_stac_tile_assets_multi_epoch_loads_local_items_offline() {
        let engine = TileEngine::new(1024 * 1024);
        let j1 = item_json_with_assets(
            "ep-1",
            [0.0, 0.0, 1.0, 1.0],
            "https://example.com/e1_red.tif",
            "https://example.com/e1_nir.tif",
            Some("https://example.com/e1_temp.zarr"),
        );
        let j2 = item_json_with_assets(
            "ep-2",
            [0.5, 0.5, 1.5, 1.5],
            "https://example.com/e2_red.tif",
            "https://example.com/e2_nir.tif",
            Some("https://example.com/e2_temp.zarr"),
        );
        let f1 = write_item_json("multi_plan_1", &j1);
        let f2 = write_item_json("multi_plan_2", &j2);

        let src = StacSource::Urls(vec![
            f1.0.to_string_lossy().into_owned(),
            f2.0.to_string_lossy().into_owned(),
        ]);
        let pq = parse_query("assets=red&assets=temp");
        let plan = plan_stac_tile_assets(&engine, &src, &pq).await.unwrap();
        assert_eq!(plan.items.len(), 2);
        assert!(plan.multi_epoch_plan.is_some());
        assert_eq!(plan.cog_urls.len(), 2);
        assert_eq!(plan.zarr_urls.len(), 2);
    }

    #[tokio::test]
    async fn open_stac_tile_plan_for_render_errors_when_multi_epoch_plan_missing() {
        let engine = TileEngine::new(1024 * 1024);
        let item1 = item_with_assets("e1", [0.0, 0.0, 1.0, 1.0], "a.tif", "b.tif", None);
        let item2 = item_with_assets("e2", [0.0, 0.0, 1.0, 1.0], "c.tif", "d.tif", None);
        let plan = SelectedStacTilePlan {
            items: vec![item1, item2],
            names: vec!["1:red".into(), "2:red".into()],
            multi_epoch_plan: None,
            zarr_urls: vec![],
            cog_urls: vec![],
        };
        let mut pq = parse_query("assets=red");
        let err = open_stac_tile_plan_for_render(&engine, plan, &mut pq, "stac", false)
            .await
            .expect_err("missing multi-epoch plan should error");
        assert!(matches!(err, EngineError::BadRequest(ref s) if s.contains("multi-epoch plan missing")));
    }

    #[tokio::test]
    async fn single_and_multi_epoch_cog_helpers_work_offline_with_synthetic_tiffs() {
        let engine = TileEngine::new(8 * 1024 * 1024);
        let cog1 = write_tiny_cog("ep1_red", [0.0, 0.0, 2.0, 2.0], 10.0);
        let cog2 = write_tiny_cog("ep2_red", [1.0, 1.0, 3.0, 3.0], 20.0);
        let href1 = cog1.0.to_string_lossy().into_owned();
        let href2 = cog2.0.to_string_lossy().into_owned();

        let item1 = item_with_assets("synth-1", [0.0, 0.0, 2.0, 2.0], &href1, &href1, None);

        // Single-epoch resolve + plan + open + metadata/style/dims/resample helpers
        let src1 = StacSource::Item(Arc::clone(&item1));
        let mut pq1 = parse_query("assets=red&resampling=bilinear");
        let expanded1 = resolve_stac_epochs_for_render(&engine, &src1, &mut pq1, "stac", false)
            .await
            .expect("single-epoch resolve");
        assert_eq!(expanded1.assets.len(), 1);
        assert_eq!(expanded1.slot_epochs, vec![1]);

        let asset0 = &expanded1.assets[0];
        let ortho = cogzilla_tiler::ortho::OrthoOptions::default();

        // primary_resample & primary_query_dims_with_ortho
        assert_eq!(primary_resample(&engine, &pq1, asset0, 4326), ResampleMode::Bilinear);
        let dims = primary_query_dims_with_ortho(
            &engine,
            asset0,
            &BboxDimsQuery {
                wgs_bbox: [0.0, 0.0, 2.0, 2.0],
                dst_bbox: [0.0, 0.0, 2.0, 2.0],
                dst_crs: &CrsModel::Geographic,
                q_w: Some(64),
                q_h: Some(32),
                max_dim: 256,
                ortho: &ortho,
            },
        );
        assert_eq!(dims, (64, 32));

        // asset_info_json (default WGS84 + explicit EPSG:3857 bounds_crs)
        let info_wgs = asset_info_json(&engine, asset0, None, &ortho).unwrap();
        assert!(info_wgs.get("bounds").is_some());
        let info_3857 = asset_info_json(&engine, asset0, Some(&(CrsModel::Epsg3857, 3857)), &ortho).unwrap();
        assert!(info_3857.get("bounds").is_some());

        // build_resolved_style_for_assets & target_grid_asset & stac_reader_from_assets
        let spec = OutputStyleSpec {
            default_bands: 1,
            sample_type: SampleType::Uint8,
            fmt: cogzilla_tiler::OutputFormat::Png,
            ct: "image/png",
            slot_bands: None,
        };
        let style = build_resolved_style_for_assets(&engine, &mut pq1, &expanded1.assets, &spec)
            .await
            .unwrap();
        let grid_asset = target_grid_asset(&expanded1.assets, &style);
        assert!(matches!(grid_asset, StacRasterAsset::Cog(_)));
        let _reader = stac_reader_from_assets(
            &engine,
            &item1,
            expanded1.names.clone(),
            &expanded1.assets,
            expanded1.slot_bands.clone(),
            None,
        );

        // check_epochs_intersect_wgs84 short-circuits for <= 1 item
        assert!(
            check_epochs_intersect_wgs84(
                &engine,
                &[Arc::clone(&item1)],
                &[],
                &[],
                &[1],
                EpochFootprintMode::Union,
                [100.0, 50.0, 101.0, 51.0],
            )
            .is_ok()
        );

        // Multi-epoch via local JSON files: plan -> open -> bounds -> overlap check
        let j1 = item_json_with_assets("synth-1", [0.0, 0.0, 2.0, 2.0], &href1, &href1, None);
        let j2 = item_json_with_assets("synth-2", [1.0, 1.0, 3.0, 3.0], &href2, &href2, None);
        let f1 = write_item_json("synth_item_1", &j1);
        let f2 = write_item_json("synth_item_2", &j2);
        let src2 = StacSource::Urls(vec![
            f1.0.to_string_lossy().into_owned(),
            f2.0.to_string_lossy().into_owned(),
        ]);

        let mut pq2 = parse_query("assets=red");
        let plan2 = plan_stac_tile_assets(&engine, &src2, &pq2).await.unwrap();
        let expanded2 = open_stac_tile_plan_for_render(&engine, plan2, &mut pq2, "stac", false)
            .await
            .expect("multi-epoch open");
        assert_eq!(expanded2.items.len(), 2);
        assert_eq!(expanded2.assets.len(), 2);

        let epoch_bounds = compute_epochs_wgs84_bounds(
            &engine,
            &expanded2.items,
            Some((
                &expanded2.assets,
                &expanded2.slot_epochs,
                &expanded2.referenced_epochs,
                expanded2.footprint_mode,
            )),
            &pq2,
        )
        .await
        .unwrap();
        let expected_bounds = match expanded2.footprint_mode {
            EpochFootprintMode::Intersection => [1.0, 1.0, 2.0, 2.0],
            EpochFootprintMode::Union => [0.0, 0.0, 3.0, 3.0],
        };
        for (got, want) in epoch_bounds.iter().zip(expected_bounds.iter()) {
            assert!((got - want).abs() < 1e-6, "got {epoch_bounds:?}, want {expected_bounds:?}");
        }

        // Overlapping query succeeds; disjoint query fails
        assert!(
            check_epochs_intersect_wgs84(
                &engine,
                &expanded2.items,
                &expanded2.assets,
                &expanded2.slot_epochs,
                &expanded2.referenced_epochs,
                expanded2.footprint_mode,
                [0.5, 0.5, 1.5, 1.5],
            )
            .is_ok()
        );
        assert!(
            check_epochs_intersect_wgs84(
                &engine,
                &expanded2.items,
                &expanded2.assets,
                &expanded2.slot_epochs,
                &expanded2.referenced_epochs,
                expanded2.footprint_mode,
                [50.0, 50.0, 51.0, 51.0],
            )
            .is_err()
        );
    }
}
