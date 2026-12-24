//! Statistics planning and execution for resolved native STAC assets.
use std::sync::Arc;

use crate::ExprProgram;
use cogzilla_io::{CogStore, OpenedCog};
use cogzilla_proj::CrsModel;
use cogzilla_tms::GeoBox;
use cogzilla_zonal::{PolygonMask, StatsOptions};
use serde_json::Value;

use super::native_assets::{NativeResolvedAssets, NativeStacAsset as Asset};
use super::route_ops::{
    ResolvedStacExpanded, ResolvedStacRaw, all_same_cog_grid, assemble_asset_statistics_map,
    describe_multi_epoch_expr_parts, eval_stac_post_polygon_stats_native,
    finalize_multi_epoch_render, shared_native_grid,
};
use super::server_helpers::{
    StacRouteMode, check_stats_algorithm, merge_per_asset_stats, raw_f32_planes_to_stats_map,
};
use super::server_ops::{
    PostPolygonStatsParams, eval_compiled_expr_stats_native, fanout_per_asset_stats_native,
    raw_f32_stats_render_req,
};
use super::server_render::{
    preview_scaled_dims, scaled_preview_grid, select_multi_epoch_stats_grid,
    target_grid_asset_index,
};
use super::tile_helpers::{
    eval_single_epoch_spatial_alg_stats_native, expression_parts,
    render_stac_raster_bbox_opt_with_ortho, union_assets_wgs84_bounds,
};
use super::{EpochFootprintMode, StacItem};
use crate::block_store::CogBlockStore;
use crate::ortho::OrthoOptions;
use crate::output::select::{
    DefaultBands, StacAssetLike, default_bands, item_stack_names, reads_type, widest_sample_type,
};
use crate::plan::dims::apply_unscale_cogs;
use crate::statistics::options::{
    CompiledStatsParts, StatsInputs, build_stats_options_with_bands, compile_stats_parts,
};
use crate::style::resolve::{StyleInputs, build_render_style};
use crate::{RenderStyle, TilerContext, TilerError};

type Context = TilerContext<CogStore>;
type Entry = (Option<String>, Option<Vec<u16>>);
type BandMath<A> = (Vec<A>, Option<Vec<u16>>, Option<CompiledStatsParts>);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StatsRoute {
    Asset,
    Summary,
    Polygon,
}

#[derive(Debug)]
pub struct StatsSettings<'a> {
    pub stats: StatsInputs<'a>,
    pub style: StyleInputs<'a>,
    pub ortho: OrthoOptions,
    pub nodata: Option<f64>,
    pub max_size: u32,
    pub asset_as_band: bool,
    pub dst_crs: Option<&'a CrsModel>,
    pub coord_crs: Option<&'a CrsModel>,
    pub has_asset_expr: bool,
    pub multiple_entries: bool,
}

/// Query adapters share asset expansion and selection with the other STAC operations.
pub trait StatsQuery: Clone {
    fn settings(&self) -> StatsSettings<'_>;
    fn expand<A: StacAssetLike>(
        &mut self,
        names: &[String],
        assets: Vec<A>,
        expr: Option<String>,
        read_names: bool,
    ) -> Result<(Vec<A>, Option<Vec<u16>>), TilerError>;
    fn band_math<A: StacAssetLike>(
        &self,
        names: &[String],
        cogs: Vec<A>,
        rewritten_expr: Option<String>,
        on_stac: bool,
    ) -> Result<BandMath<A>, TilerError> {
        let options = self.entry_options(names);
        if rewritten_expr.is_none() && options.iter().all(|(own, _)| own.is_none()) {
            return Ok((cogs, None, None));
        }
        let bands: Vec<_> = cogs
            .iter()
            .map(StacAssetLike::asset_default_bands)
            .collect();
        let stack_names = item_stack_names(names, &bands, &options, self.settings().asset_as_band);
        let one_band_each = bands.iter().all(|b| b.count() == 1)
            && options
                .iter()
                .all(|(own, sel)| own.is_none() && sel.is_none());
        let (mut slot_bands, mut expanded) = (None, None);
        let (cogs, expr) = if one_band_each {
            (cogs, rewritten_expr.unwrap_or_default())
        } else {
            let mut stacked = self.clone();
            let (cogs, slots) = stacked.expand(names, cogs, rewritten_expr, on_stac)?;
            slot_bands = slots;
            let expr = stacked
                .settings()
                .stats
                .expr_raw
                .unwrap_or_default()
                .to_owned();
            expanded = Some(stacked);
            (cogs, expr)
        };
        let described = super::tile_helpers::describe_stac_stats_expr_parts(
            names,
            stack_names,
            self.settings().stats.expr_raw,
            &expr,
            on_stac,
        )?;
        let compiled = compile_stats_parts(
            &expanded.as_ref().unwrap_or(self).settings().stats,
            described,
            Some(reads_type(&cogs)),
            stacked_bands(&cogs, slot_bands.as_deref()),
        )?;
        Ok((cogs, slot_bands, Some(compiled)))
    }
    fn apply_epoch_selection(&mut self, expanded: &ResolvedStacExpanded);
    fn set_expression(&mut self, expr: String);
    fn entry_options(&self, names: &[String]) -> Vec<Entry>;
    fn selected_bands(&self, name: &str) -> Option<&[u16]>;
}

/// Bands an expression over `assets` reads: one for each chosen slot, else the assets' own.
fn stacked_bands<A: StacAssetLike>(assets: &[A], slots: Option<&[u16]>) -> DefaultBands {
    slots.map_or_else(|| default_bands(assets), |s| (s.len() as u16).into())
}

/// Resolves missing epoch footprints using the caller's asset store.
pub trait EpochBounds<Q> {
    fn epoch_bounds(
        &self,
        query: &Q,
        items: &[Arc<StacItem>],
        assets: &[Asset],
        slots: &[usize],
        epochs: &[usize],
        footprint: EpochFootprintMode,
    ) -> impl Future<Output = Result<[f64; 4], TilerError>> + Send;
}

/// Prepared selection and execution options shared by whole-dataset and polygon statistics.
#[derive(Debug)]
pub struct ResolvedStatsInput<Q> {
    query: Q,
    route: StatsRoute,
    cogs: Option<Vec<Arc<OpenedCog>>>,
    names: Vec<String>,
    assets: Vec<Asset>,
    entries: Vec<Entry>,
    slots: Option<Vec<u16>>,
    expressions: Option<Vec<(String, ExprProgram)>>,
    options: StatsOptions,
    spatial: bool,
    all_cog: bool,
    multi: bool,
    grid: Option<GeoBox>,
    pub bounds: Option<[f64; 4]>,
}

/// An aligned single-item COG stack can use the native preview statistics renderer.
pub(super) fn summary_native_grid<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    assets: &[Asset<S>],
    multi: bool,
    footprint: EpochFootprintMode,
    dst_crs: Option<&CrsModel>,
    ortho: &OrthoOptions,
) -> Option<GeoBox> {
    if !multi && (assets.len() <= 1 || (dst_crs.is_none() && all_same_cog_grid(assets))) {
        return None;
    }
    shared_native_grid(ctx, assets, footprint, ortho)
}

impl<Q: StatsQuery> ResolvedStatsInput<Q> {
    pub async fn resolve(
        ctx: &Context,
        raw: ResolvedStacRaw,
        mut query: Q,
        mode: StacRouteMode<'_>,
        route: StatsRoute,
        resolver: &impl EpochBounds<Q>,
    ) -> Result<Self, TilerError> {
        let settings = query.settings();
        let q = &settings.stats;
        let mut spatial = false;
        let mut math = None;
        let footprint = raw.footprint_mode();
        let polygon = route == StatsRoute::Polygon;
        let needs_stack = q.expr_raw.is_some() || q.algorithm.is_some() || settings.has_asset_expr;
        let (names, assets, entries, slots, multi, all_cog, bounds) = match raw {
            ResolvedStacRaw::Multi(m) if route == StatsRoute::Asset || !needs_stack => {
                let entries = m.selection_opts();
                let assets = m.resolved.as_polymorphic();
                let bounds = if polygon {
                    resolver
                        .epoch_bounds(
                            &query,
                            &m.items,
                            &assets,
                            &m.slot_epochs(),
                            &m.plan.referenced_epochs,
                            m.plan.footprint_mode,
                        )
                        .await
                        .ok()
                } else {
                    None
                };
                (
                    m.plan.qualified_names,
                    assets,
                    entries,
                    None,
                    true,
                    false,
                    bounds,
                )
            }
            ResolvedStacRaw::Multi(m) => {
                let r = finalize_multi_epoch_render(m, q.expr_raw, settings.asset_as_band)?;
                query.apply_epoch_selection(&r);
                let settings = query.settings();
                let q = &settings.stats;
                let bounds = resolver
                    .epoch_bounds(
                        &query,
                        &r.items,
                        &r.assets,
                        &r.slot_epochs,
                        &r.referenced_epochs,
                        r.footprint_mode,
                    )
                    .await;
                let bounds = if polygon { bounds.ok() } else { Some(bounds?) };
                spatial = check_stats_algorithm(q.algorithm, !polygon)?.1;
                if let Some(expr) = &r.rewritten_expr
                    && (polygon || !spatial)
                {
                    let parts = describe_multi_epoch_expr_parts(
                        expr,
                        r.slot_descriptions.as_deref().unwrap_or_default(),
                    );
                    math = Some(compile_stats_parts(
                        q,
                        parts,
                        Some(reads_type(&r.assets)),
                        stacked_bands(&r.assets, r.slot_bands.as_deref()),
                    )?);
                }
                (
                    r.names,
                    r.assets,
                    r.selection_opts,
                    r.slot_bands,
                    true,
                    false,
                    bounds,
                )
            }
            ResolvedStacRaw::Single {
                names,
                item,
                resolved,
                rewritten_expr,
            } => {
                let all_cog = matches!(resolved, NativeResolvedAssets::AllCog(_));
                let mut assets = resolved.as_polymorphic();
                let mut slots = None;
                if route != StatsRoute::Asset {
                    let (dem, spatial_alg) = check_stats_algorithm(q.algorithm, !polygon)?;
                    spatial = if polygon || all_cog { spatial_alg } else { dem };
                    let named = !mode.is_pgstac_item();
                    if spatial {
                        if polygon && let Some(expr) = &rewritten_expr {
                            let parts = expression_parts(expr)
                                .map(|p| (p.to_owned(), p.to_owned()))
                                .collect();
                            math = Some(compile_stats_parts(
                                q,
                                parts,
                                Some(reads_type(&assets)),
                                default_bands(&assets),
                            )?);
                        }
                        let has_expr = q.expr_raw.is_some() || settings.has_asset_expr;
                        if (polygon && has_expr) || (!polygon && (!all_cog || dem && has_expr)) {
                            (assets, slots) =
                                query.expand(&names, assets, rewritten_expr, named)?;
                        } else if !polygon && let Some(expr) = rewritten_expr {
                            query.set_expression(expr);
                        }
                    } else {
                        (assets, slots, math) =
                            query.band_math(&names, assets, rewritten_expr, named)?;
                    }
                }
                let bounds = if polygon {
                    item.bbox
                        .or_else(|| union_assets_wgs84_bounds(ctx, &assets))
                } else {
                    None
                };
                let entries = query.entry_options(&names);
                (names, assets, entries, slots, false, all_cog, bounds)
            }
        };
        let settings = query.settings();
        let q = &settings.stats;
        let multi_stack = multi && needs_stack && !polygon;
        let (expressions, hist) = if let Some((compiled, hist)) = math {
            (Some(compiled), hist)
        } else if route != StatsRoute::Asset && !spatial && (q.algorithm.is_some() || multi_stack) {
            let opts = build_stats_options_with_bands(
                q,
                true,
                default_bands(&assets),
                Some(reads_type(&assets)),
            )?;
            let wrapped = opts
                .expressions
                .as_deref()
                .map(crate::ExprProgram::wrap_all);
            if multi_stack {
                (Some(wrapped.unwrap_or_default()), opts.hist_dtype)
            } else {
                (wrapped, None)
            }
        } else {
            (None, None)
        };
        let mut options = build_stats_options_with_bands(q, false, 0, None)?;
        if hist.is_some() {
            options.hist_dtype = hist;
        }
        let cogs = if polygon {
            assets.iter().map(|a| a.as_cog().cloned()).collect()
        } else {
            None
        };
        let pan = q
            .algorithm
            .and_then(crate::algorithms::lookup_algorithm)
            .is_some_and(|alg| alg.id == crate::algorithms::AlgorithmId::Pansharpen);
        let mut grid = None;
        if route == StatsRoute::Summary
            && !pan
            && let Some(native) = summary_native_grid(
                ctx,
                &assets,
                multi,
                footprint,
                settings.dst_crs,
                &settings.ortho,
            )
        {
            // Plain statistics can sample the full grid beyond the preview render limit.
            let keep_native = !spatial
                && expressions.is_none()
                && settings.max_size == 0
                && q.width.is_none()
                && q.height.is_none()
                && settings.dst_crs.is_none_or(|dst| *dst == native.crs);
            grid = Some(if keep_native {
                native
            } else {
                scaled_preview_grid(
                    native,
                    settings.dst_crs,
                    settings.max_size,
                    q.width,
                    q.height,
                )?
            });
        }
        if grid.is_none()
            && multi_stack
            && let Some(bounds) = bounds
        {
            let (crs, w, h, source, epsg, _) =
                assets[0].crs_and_bounds_with_ortho(ctx, &OrthoOptions::default())?;
            let (width, height) =
                if crate::MaxSize::from_raw(settings.max_size) == crate::MaxSize::Native {
                    let (w, h) = crate::plan::dims::native_window_dims(bounds, source, w, h);
                    let (w, h) = crate::plan::dims::resolve_query_dims(w, h, q.width, q.height);
                    (Some(w), Some(h))
                } else {
                    (q.width, q.height)
                };
            let (crs, bbox, w, h) = select_multi_epoch_stats_grid(
                bounds,
                settings.dst_crs,
                crs,
                epsg,
                settings.max_size,
                width,
                height,
            )?;
            grid = Some(GeoBox::from_bbox(bbox, crs, w, h)?);
        }
        Ok(Self {
            query,
            route,
            cogs,
            names,
            assets,
            entries,
            slots,
            expressions,
            options,
            spatial,
            all_cog,
            multi,
            bounds,
            grid,
        })
    }

    pub async fn summary(self, ctx: &Arc<Context>) -> Result<Value, TilerError> {
        let asset_map = self.route == StatsRoute::Asset;
        let s = self.query.settings();
        let q = &s.stats;
        if !self.spatial && self.expressions.is_none() {
            let ordered = fanout_per_asset_stats_native(
                ctx,
                self.assets,
                self.grid.as_ref(),
                &self.entries,
                &self.options,
                s.max_size,
                None,
                false,
                q.unscale,
                s.nodata,
                None,
                asset_map || self.all_cog,
            )
            .await?;
            return Ok(if asset_map {
                assemble_asset_statistics_map(self.names, ordered, &self.entries, |name| {
                    self.query.selected_bands(name)
                })
            } else {
                let fallback = if !self.multi || s.multiple_entries {
                    q.bidx
                } else {
                    &[]
                };
                merge_per_asset_stats(
                    &self.names,
                    ordered,
                    &self.entries,
                    s.asset_as_band,
                    fallback,
                )
            });
        }
        let slots = self.slots.as_deref();
        let ortho = OrthoOptions::default();
        let style = if self.spatial {
            Some(spatial_style(&s, &self.assets, slots, false)?)
        } else {
            None
        };
        let native_preview = self.grid.is_none();
        let (crs, bbox, w, h) = match self.grid {
            Some(grid) => (grid.crs.clone(), grid.bounds(), grid.width, grid.height),
            None => {
                let i = style
                    .as_ref()
                    .map_or(0, |b| target_grid_asset_index(self.assets.len(), b));
                let (_, w, h, bbox, _, _) =
                    self.assets[i].crs_and_bounds_with_ortho(ctx, &ortho)?;
                let (w, h) = preview_scaled_dims(w, h, s.max_size, q.width, q.height);
                (CrsModel::WGS84, bbox, w, h)
            }
        };
        let alg = q.algorithm.unwrap_or("algorithm");
        if let Some(style) = style {
            if native_preview {
                return eval_single_epoch_spatial_alg_stats_native(
                    ctx,
                    &self.assets,
                    self.all_cog,
                    slots,
                    &style,
                    bbox,
                    w,
                    h,
                    q.resample,
                    s.nodata,
                    q.unscale,
                    alg,
                    &self.options,
                )
                .await;
            }
            let req = raw_f32_stats_render_req(
                bbox,
                &crs,
                false,
                (w, h),
                None,
                &style,
                q.resample,
                s.nodata,
                q.unscale,
                &ortho,
            );
            let raw =
                render_stac_raster_bbox_opt_with_ortho(ctx, &self.assets, slots, &req).await?;
            return Ok(raw_f32_planes_to_stats_map(
                ctx,
                &raw,
                w as usize * h as usize,
                alg,
                &self.options,
            ));
        }
        eval_compiled_expr_stats_native(
            ctx,
            &self.assets,
            slots,
            self.expressions.unwrap_or_default(),
            bbox,
            &crs,
            native_preview,
            w,
            h,
            q.resample,
            s.nodata,
            q.unscale,
            &self.options,
            |b| apply_unscale_cogs(b, &self.assets, slots),
        )
        .await
    }

    pub fn query(&self) -> &Q {
        &self.query
    }
}

fn spatial_style(
    s: &StatsSettings<'_>,
    assets: &[Asset],
    slots: Option<&[u16]>,
    polygon: bool,
) -> Result<RenderStyle, TilerError> {
    let ty = if polygon {
        assets[0].sample_type()
    } else {
        widest_sample_type(assets)
    };
    let mut bands = build_render_style(&s.style, default_bands(assets), ty)?;
    if s.stats.unscale {
        apply_unscale_cogs(&mut bands, assets, slots);
    }
    Ok(bands)
}

impl<Q: StatsQuery> ResolvedStatsInput<Q> {
    pub async fn evaluate(
        &self,
        ctx: &Arc<Context>,
        mask: Arc<PolygonMask>,
        bbox: [f64; 4],
    ) -> Result<Value, TilerError> {
        let s = self.query.settings();
        let q = &s.stats;
        let slots = self.slots.as_deref();
        let style = if self.spatial {
            Some(spatial_style(&s, &self.assets, slots, true)?)
        } else {
            None
        };
        eval_stac_post_polygon_stats_native(
            ctx,
            &self.assets,
            &self.names,
            &self.entries,
            style
                .as_ref()
                .map(|style| (style, q.algorithm.unwrap_or("algorithm"))),
            self.expressions.clone(),
            q.area_weighted,
            s.asset_as_band,
            q.bidx,
            &PostPolygonStatsParams {
                cogs_opt: self.cogs.as_deref(),
                slots,
                mask: &mask,
                poly_bbox: bbox,
                dst_crs: s.dst_crs,
                coord_crs: s.coord_crs,
                max_size: s.max_size,
                width: q.width,
                height: q.height,
                resample: q.resample,
                nodata: s.nodata,
                unscale: q.unscale,
                stats_opts: &self.options,
                ortho: &s.ortho,
            },
            |b| apply_unscale_cogs(b, &self.assets, slots),
        )
        .await
    }
}
