//! [`MosaicReader<S, C>`] and 2..=4-window [`MosaicDiffReader<S, C>`] implementing [`DatasetReader`].

use std::sync::Arc;

use cogzilla_catalog::{CatalogQuery, SceneCatalog, wgs84_bbox_to_3857};
#[cfg(not(target_arch = "wasm32"))]
use cogzilla_tiff::geotiff::write_geotiff_typed_f32_chw_with_options;
use cogzilla_kernel::pixel_selection::{Fold, Selected, Selection};
use cogzilla_kernel::{ExprProgram, OutputFormat};
use cogzilla_proj::CrsModel;
use cogzilla_raster::SampleType;
use cogzilla_tms::GeoBox;
use futures_util::future::try_join_all;

use crate::array_type::{DtypeRule, SceneRounding};
use crate::bbox::render_crs_bbox_style_with_ortho;
use crate::block_store::CogBlockStore;
use crate::buffer::{BandMeta, RasterBuffer, RasterMask, RasterPlanes, RasterStorage};
use crate::cog::{TileDispatch, TilerContext, block_in_place_if_multithread};
use crate::cog_reader::{CogReader, raster_buffer_to_statistics};
use crate::encode::{encode_mosaic_rgba_format, raster_content_type};
use crate::error::TilerError;
use crate::mosaic::engine::{
    MOSAIC_SCENES_AHEAD, catalog_err_to_tiler, is_skippable_scene_error, on_one_grid,
};
use crate::mosaic::fold::{
    FirstAccumulator, FoldStep, OpenFold, SceneErrorTracker, initial_mosaic_ahead,
    ramp_mosaic_ahead,
};
use crate::mosaic::gpu::FoldGpuExt;
use crate::mosaic::loader::OrderedLoads;
use crate::plan::{
    BandSelection, DatasetInfo, DatasetStatistics, DatasetStatsOpts, EncodedOutput, PointOpts,
    PointResult, ReadOpts, RenderPath, RenderPlan, RenderStyle, TilerOutputFormat,
};
#[cfg(not(target_arch = "wasm32"))]
use crate::reader::geobox_geotiff_epsg;
use crate::reader::{DatasetReader, render_via_read};
use crate::stac::item::{
    EpochFootprintMode, MAX_STAC_EPOCHS, inspect_temporal_window_expr, rewrite_temporal_window_expr,
};
use crate::stac::multi_asset::{eval_expr_on_planes, render_mixed_grid_bbox_with_ortho};

/// Query & compositing configuration for [`MosaicReader`].
#[derive(Debug, Clone)]
pub struct MosaicQuery {
    /// Optional CQL2 filter expression forwarded to the scene catalog (default: `None`).
    pub cql2_filter: Option<String>,
    /// Optional CQL2 filter encoding language, e.g. `"cql2-text"` or `"cql2-json"`
    /// (default: `None`).
    pub cql2_filter_lang: Option<String>,
    /// Optional RFC 3339 timestamp or `"start/end"` interval filter (default: `None`).
    pub datetime: Option<String>,
    /// STAC collection IDs to restrict scene queries to; empty queries all collections
    /// (default: empty).
    pub collections: Vec<String>,
    /// Ordered STAC asset keys to stack per scene; empty uses each scene's primary asset
    /// (default: empty).
    pub assets: Vec<String>,
    /// Per-pixel compositing reducer across overlapping scenes (default: [`Selection::First`]).
    pub pixel_selection: Selection,
    /// Optional band-math quality scoring expression used by `Selection::QualityHigh` and
    /// `Selection::QualityLow` (default: `None`).
    pub quality_expr: Option<String>,
    /// Optional upper bound on catalog items scanned per spatial query (default: `None`).
    pub scan_limit: Option<usize>,
    /// Optional override for catalog datetime ordering: `Some(true)` sorts newest-first,
    /// `Some(false)` disables datetime sorting, and `None` uses the catalog default
    /// (default: `None`).
    pub sort_by_datetime: Option<bool>,
    /// Maximum number of resolved scenes evaluated per tile or bounding-box request
    /// (default: `64`).
    pub max_scenes: usize,
    /// When `true`, skip non-fatal per-asset I/O or decode errors and continue compositing
    /// remaining scenes (default: `true`).
    pub tolerate_asset_failure: bool,
    /// Memory ceiling in bytes for pixel-selection fold buffers
    /// (default: `256 * 1024 * 1024`, i.e. 256 MiB).
    pub max_fold_bytes: usize,
}

impl Default for MosaicQuery {
    fn default() -> Self {
        Self {
            cql2_filter: None,
            cql2_filter_lang: None,
            datetime: None,
            collections: Vec::new(),
            assets: Vec::new(),
            pixel_selection: Selection::First,
            quality_expr: None,
            scan_limit: None,
            sort_by_datetime: None,
            max_scenes: crate::mosaic::engine::MAX_MOSAIC_SCENES_PER_TILE,
            tolerate_asset_failure: true,
            max_fold_bytes: 256 * 1024 * 1024,
        }
    }
}

/// Result of a fast-path [`MosaicReader::try_render_fast_scenes`] call, including any failed
/// asset URLs skipped during compositing.
#[derive(Debug, Clone)]
pub struct MosaicRenderReport {
    /// Encoded tile payload, MIME content type, and execution path.
    pub output: EncodedOutput,
    /// Asset URLs that encountered non-fatal errors and were skipped during compositing.
    pub failed_assets: Vec<String>,
}

/// Per-scene point sample returned by [`MosaicReader::point_assets`].
#[derive(Debug, Clone)]
pub struct MosaicAssetPoint {
    /// Scene identifier (STAC item ID, or joined asset href when ID is absent).
    pub name: String,
    /// Sampled value per band in 1-based band order; `None` indicates nodata or masked pixels.
    pub values: Vec<Option<f64>>,
    /// Band names aligned 1-to-1 with `values` (e.g. `"b1"`, `"b2"`).
    pub band_names: Vec<String>,
    /// Band or asset descriptions aligned 1-to-1 with `values`.
    pub band_descriptions: Vec<String>,
}

/// Spatial mosaic reader combining a [`TilerContext<S>`], a pluggable [`SceneCatalog`], and a
/// [`MosaicQuery`], supporting `MOSAIC_SCENES_AHEAD` short-circuiting, full `Fold` stack reducers
/// (`First`, `Highest`, `Lowest`, `Mean`, `Median`, `Stdev`, `Percentile`, `Medoid`, `Iqr`,
/// `Count`, `LastBand*`, `QualityHigh`/`QualityLow`), and GPU compositing via [`FoldGpuExt`].
pub struct MosaicReader<S: CogBlockStore, C: SceneCatalog + ?Sized = dyn SceneCatalog> {
    /// Shared tiler context providing block store, caches, and optional GPU backend.
    pub ctx: Arc<TilerContext<S>>,
    /// Spatial scene catalog queried for intersecting assets.
    pub catalog: Arc<C>,
    /// Filtering, asset selection, and pixel-compositing parameters.
    pub query: MosaicQuery,
    /// Optional explicit WGS84 `[min_lon, min_lat, max_lon, max_lat]` bounds overriding
    /// catalog-derived bounds.
    pub bounds_wgs84: Option<[f64; 4]>,
    /// Minimum WebMercator XYZ tile zoom level reported by [`DatasetReader::info`].
    pub minzoom: u8,
    /// Maximum WebMercator XYZ tile zoom level reported by [`DatasetReader::info`].
    pub maxzoom: u8,
}

impl<S: CogBlockStore, C: SceneCatalog + ?Sized> std::fmt::Debug for MosaicReader<S, C> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MosaicReader")
            .field("query", &self.query)
            .field("bounds_wgs84", &self.bounds_wgs84)
            .field("minzoom", &self.minzoom)
            .field("maxzoom", &self.maxzoom)
            .finish_non_exhaustive()
    }
}

impl<S: CogBlockStore, C: SceneCatalog + ?Sized> MosaicReader<S, C> {
    /// Create a [`MosaicReader`] deriving its initial zoom range from `catalog`.
    pub fn new(ctx: Arc<TilerContext<S>>, catalog: Arc<C>, query: MosaicQuery) -> Self {
        let minzoom = catalog.minzoom();
        let maxzoom = catalog.maxzoom();
        Self {
            ctx,
            catalog,
            query,
            bounds_wgs84: None,
            minzoom,
            maxzoom,
        }
    }

    /// Override the WGS84 `[min_lon, min_lat, max_lon, max_lat]` bounds reported by
    /// [`DatasetReader::info`].
    pub fn with_bounds_wgs84(mut self, bounds: [f64; 4]) -> Self {
        self.bounds_wgs84 = Some(bounds);
        self
    }

    /// Override the `[minzoom, maxzoom]` WebMercator XYZ zoom range reported by
    /// [`DatasetReader::info`].
    pub fn with_zoom_range(mut self, minzoom: u8, maxzoom: u8) -> Self {
        self.minzoom = minzoom;
        self.maxzoom = maxzoom;
        self
    }

    async fn read_scene_planes(
        ctx: &Arc<TilerContext<S>>,
        hrefs: &[String],
        geobox: &GeoBox,
        base_opts: &ReadOpts,
    ) -> Result<(cogzilla_raster::AlignedF32Slab, usize, SampleType, DtypeRule, Option<f64>), TilerError>
    {
        let w = geobox.width as usize;
        let h = geobox.height as usize;
        let n = w * h;

        if hrefs.len() == 1 {
            let reader = CogReader::open(Arc::clone(ctx), &hrefs[0])
                .await
                .map_err(|e| open_error(&hrefs[0], e))?;
            let info = reader.info();
            let st = info.sample_type;
            let rule = DtypeRule::of(st);
            let source_nodata = info.nodata;
            let buf = reader.read(geobox, base_opts).await?;
            let nb = buf.bands().max(1);
            let is_direct_f32 = matches!(
                &buf.storage,
                RasterStorage::ContiguousChw {
                    bands,
                    data: RasterPlanes::F32(slab),
                } if *bands == nb && slab.len() == nb * n
            );
            if is_direct_f32 {
                let RasterBuffer { storage, mask, .. } = buf;
                let RasterStorage::ContiguousChw {
                    data: RasterPlanes::F32(mut slab),
                    ..
                } = storage
                else {
                    unreachable!();
                };
                if !matches!(mask, RasterMask::AllValid) {
                    let alpha = mask.to_alpha_vec(n);
                    let dst = slab.as_mut_slice();
                    for b in 0..nb {
                        let plane = &mut dst[b * n..(b + 1) * n];
                        for (v, &a) in plane.iter_mut().zip(alpha.iter()) {
                            if a == 0 {
                                *v = f32::NAN;
                            }
                        }
                    }
                }
                return Ok((slab, nb, st, rule, source_nodata));
            }
            let alpha = buf.mask.to_alpha_vec(n);
            let mut slab = cogzilla_raster::AlignedF32Slab::new_uninit(nb * n);
            let dst = slab.as_mut_slice();
            for b in 0..nb {
                let p = buf.band_to_f32(b).unwrap_or_else(|| vec![f32::NAN; n]);
                let out = &mut dst[b * n..(b + 1) * n];
                out.copy_from_slice(&p);
                for (v, &a) in out.iter_mut().zip(alpha.iter()) {
                    if a == 0 {
                        *v = f32::NAN;
                    }
                }
            }
            return Ok((slab, nb, st, rule, source_nodata));
        }

        // Multi-asset scene: open each asset concurrently and stack band 1 of each.
        let single_opts = ReadOpts {
            bands: BandSelection::Indices(vec![1]),
            ..base_opts.clone()
        };
        let futs = hrefs.iter().map(|uri| {
            let ctx = Arc::clone(ctx);
            let opts = single_opts.clone();
            async move {
                let reader = CogReader::open(ctx, uri).await.map_err(|e| open_error(uri, e))?;
                let info = reader.info();
                let st = info.sample_type;
                let source_nodata = info.nodata;
                // Out of bounds is held back, so a sibling's failed open (an error) wins over it.
                match reader.read(geobox, &opts).await {
                    Ok(buf) => Ok::<_, TilerError>(Ok((buf, st, source_nodata))),
                    Err(e @ TilerError::NotFound(_)) => Ok(Err(e)),
                    Err(e) => Err(e),
                }
            }
        });
        let bufs = try_join_all(futs).await?.into_iter().collect::<Result<Vec<_>, _>>()?;
        let nb = bufs.len();
        let st = bufs
            .first()
            .map(|(_, s, _)| *s)
            .unwrap_or(SampleType::Float32);
        let rule: DtypeRule = bufs.iter().map(|(_, s, _)| *s).collect();
        // `LastBand*` compares the last stacked band, so take declared nodata from the last asset
        // (identical to `first()` for single-asset scenes).
        let source_nodata = bufs.last().and_then(|(_, _, nd)| *nd);
        let mut slab = cogzilla_raster::AlignedF32Slab::new_uninit(nb * n);
        let dst = slab.as_mut_slice();
        for (b, (buf, _, _)) in bufs.into_iter().enumerate() {
            let out = &mut dst[b * n..(b + 1) * n];
            let alpha = (!matches!(buf.mask, RasterMask::AllValid)).then(|| buf.mask.to_alpha_vec(n));
            if let RasterStorage::ContiguousChw {
                data: RasterPlanes::F32(ref src),
                ..
            } = buf.storage
                && src.len() >= n
            {
                out.copy_from_slice(&src.as_slice()[..n]);
            } else {
                let p = buf.band_to_f32(0).unwrap_or_else(|| vec![f32::NAN; n]);
                out.copy_from_slice(&p);
            }
            if let Some(alpha) = alpha {
                for (v, &a) in out.iter_mut().zip(alpha.iter()) {
                    if a == 0 {
                        *v = f32::NAN;
                    }
                }
            }
        }
        Ok((slab, nb, st, rule, source_nodata))
    }

    async fn catalog_scene_hrefs(
        &self,
        geobox: &GeoBox,
        allow_coverage_pruning: bool,
    ) -> Result<(Vec<Vec<String>>, bool), TilerError> {
        let wgs = geobox.bounds_wgs84();
        let [w, s, e, n] = wgs;
        let (s_min, n_max) = (s.min(n), s.max(n));
        let is_dateline_split = e > 180.0 || w > e || w < -180.0;
        let mercator_rows = matches!(geobox.crs, CrsModel::Epsg3857);
        let grid_crs_supported = matches!(geobox.crs, CrsModel::Epsg3857 | CrsModel::Geographic);
        let grid = if allow_coverage_pruning
            && self.query.pixel_selection == Selection::First
            && grid_crs_supported
            && !is_dateline_split
        {
            cogzilla_catalog::coverage::SampleGrid::for_image(
                geobox.width,
                geobox.height,
                mercator_rows,
            )
        } else {
            None
        };
        let used_coverage_pruning = grid.is_some();
        let make_query = |sub_wgs: [f64; 4]| CatalogQuery {
            bbox_3857: wgs84_bbox_to_3857(sub_wgs),
            wgs84_bbox: Some(sub_wgs),
            grid,
            assets: self.query.assets.clone(),
            datetime: self.query.datetime.clone(),
            collections: self.query.collections.clone(),
            filter: self.query.cql2_filter.clone(),
            filter_lang: self.query.cql2_filter_lang.clone(),
            scan_limit: self.query.scan_limit,
            sort_by_datetime: self.query.sort_by_datetime,
            allow_coverage_pruning: used_coverage_pruning,
        };
        let scenes = if is_dateline_split {
            let (w1, e2) = if e > 180.0 || w > e {
                let e_wrapped = if e > 180.0 { e - 360.0 } else { e };
                (w.clamp(-180.0, 180.0), e_wrapped.clamp(-180.0, 180.0))
            } else {
                ((w + 360.0).clamp(-180.0, 180.0), e.clamp(-180.0, 180.0))
            };
            let q1 = make_query([w1, s_min, 180.0, n_max]);
            let mut out = self
                .catalog
                .query_scenes_3857_async(&q1)
                .await
                .map_err(catalog_err_to_tiler)?;
            let q2 = make_query([-180.0, s_min, e2, n_max]);
            for sc in self
                .catalog
                .query_scenes_3857_async(&q2)
                .await
                .map_err(catalog_err_to_tiler)?
            {
                if !out.contains(&sc) {
                    out.push(sc);
                }
            }
            out
        } else {
            let cq = make_query([w.min(e), s_min, w.max(e), n_max]);
            self.catalog
                .query_scenes_3857_async(&cq)
                .await
                .map_err(catalog_err_to_tiler)?
        };

        let hrefs = scenes
            .iter()
            .filter_map(|s| s.resolve_hrefs(&self.query.assets, true))
            .take(self.query.max_scenes.max(1))
            .collect();
        Ok((hrefs, used_coverage_pruning))
    }

    async fn unpruned_remainder(
        &self,
        geobox: &GeoBox,
        tried: Vec<Vec<String>>,
    ) -> Result<Vec<Vec<String>>, TilerError> {
        let remaining = self.query.max_scenes.max(1).saturating_sub(tried.len());
        if tried.is_empty() || remaining == 0 {
            return Ok(Vec::new());
        }
        let seen: std::collections::HashSet<Vec<String>> = tried.into_iter().collect();
        let (unpruned, _) = self.catalog_scene_hrefs(geobox, false).await?;
        Ok(unpruned
            .into_iter()
            .filter(|hrefs| !seen.contains(hrefs))
            .take(remaining)
            .collect())
    }

    async fn composite_geobox(
        &self,
        geobox: &GeoBox,
        opts: &ReadOpts,
    ) -> Result<(RasterBuffer, usize, bool), TilerError> {
        let w = geobox.width as usize;
        let h = geobox.height as usize;
        let n_px = w * h;
        let (mut scene_hrefs, mut can_retry_unpruned) =
            self.catalog_scene_hrefs(geobox, true).await?;

        // Separate expression post-processing from per-scene band reading.
        let (scene_read_opts, post_exprs): (ReadOpts, Option<Vec<ExprProgram>>) = match &opts.bands
        {
            BandSelection::Expr(prog) => (
                ReadOpts {
                    bands: BandSelection::All,
                    ..opts.clone()
                },
                Some(vec![prog.clone()]),
            ),
            BandSelection::ExprMulti(progs) => (
                ReadOpts {
                    bands: BandSelection::All,
                    ..opts.clone()
                },
                Some(progs.clone()),
            ),
            _ => (opts.clone(), None),
        };

        let mut fold_step: Option<FoldStep<f32>> = None;
        let mut taken = 0usize;
        let mut scenes_evaluated = 0usize;
        let method = self.query.pixel_selection;
        let max_bytes = self.query.max_fold_bytes;

        // Stream scenes in batches of `MOSAIC_SCENES_AHEAD` (starting with 1 for `First` so a
        // single covering scene opens zero extra scenes, and for bulk windows to bound memory).
        let is_bulk = geobox.width.saturating_mul(geobox.height)
            > crate::context::BULK_EXPORT_PIXEL_THRESHOLD;
        let _mosaic_bulk_permit = if is_bulk {
            Some(self.ctx.try_acquire_bulk_export_permit(0)?)
        } else {
            None
        };
        let tolerate = self.query.tolerate_asset_failure;
        let mut tracker = SceneErrorTracker::default();
        let mut batch_size =
            initial_mosaic_ahead(method, !is_bulk && method != Selection::First, MOSAIC_SCENES_AHEAD);
        let scene_read_opts_ref = &scene_read_opts;
        loop {
            {
                let pass_hrefs: &[Vec<String>] = &scene_hrefs;
                let mut idx = 0usize;
                let batches = std::iter::from_fn(|| {
                    if idx >= pass_hrefs.len() {
                        return None;
                    }
                    let end = (idx + batch_size).min(pass_hrefs.len());
                    let slice = &pass_hrefs[idx..end];
                    idx = end;
                    batch_size = ramp_mosaic_ahead(batch_size, MOSAIC_SCENES_AHEAD);
                    Some(async move {
                        let futs = slice.iter().map(|hrefs| {
                            let ctx = Arc::clone(&self.ctx);
                            let opts = scene_read_opts_ref.clone();
                            async move {
                                // Fail the batch early only on errors the tracker would return anyway.
                                match Self::read_scene_planes(&ctx, hrefs, geobox, &opts).await {
                                    Err(e)
                                        if !matches!(e, TilerError::NotFound(_))
                                            && !(tolerate && is_skippable_scene_error(&e)) =>
                                    {
                                        Err(e)
                                    }
                                    res => Ok(res),
                                }
                            }
                        });
                        let batch_results =
                            TilerContext::<S>::scope_bulk_export(try_join_all(futs)).await?;
                        Ok::<_, TilerError>((slice, batch_results))
                    })
                });
                let mut reading = OrderedLoads::new(batches);
                while !fold_step.as_ref().is_some_and(FoldStep::is_done) {
                    let Some(batch) = reading.next(1).await else {
                        break;
                    };
                    let (slice, batch_results) = batch?;
                    for (hrefs, res) in slice.iter().zip(batch_results) {
                        let Some(item) = tracker.observe_render(res, hrefs, tolerate)? else {
                            continue;
                        };
                        let (mut flat_raw, raw_nb, mut st, mut scene_rule, source_nodata) = item;
                        let mut nb = raw_nb;
                        scenes_evaluated += 1;
                        // Each scene's values round as read (SceneRounding::of), the bands it reads
                        // as they are; an expression's output does not.
                        let plain_round = |rule: DtypeRule| {
                            let whole = !opts.unscale && rule.is_all_integer();
                            rule.resolve().and_then(|kind| SceneRounding::of(whole, kind, opts.resample))
                        };
                        let expr_flat: Option<Vec<f32>> = if let Some(ref progs) = post_exprs {
                            if flat_raw.len() != raw_nb * n_px {
                                continue;
                            }
                            let src_slices: Vec<&[f32]> = (0..raw_nb)
                                .map(|b| &flat_raw.as_slice()[b * n_px..(b + 1) * n_px])
                                .collect();
                            let mut out_flat = Vec::with_capacity(progs.len() * n_px);
                            for prog in progs {
                                out_flat.extend(eval_expr_on_planes(prog, &src_slices, n_px)?);
                            }
                            // Leave expression outputs NaN wherever the scene had no valid input band
                            // (mirrors `pgstac_ops::warp_math::band_math`), so NaN-aware `where(...)`
                            // cannot turn a scene's nodata pixel into a valid value that wins the fold.
                            // The bands as read then score the scene, rounded as read.
                            let score_round = plain_round(scene_rule).filter(|_| method.accepts_quality_expr());
                            let mut any_valid = vec![false; n_px];
                            for plane in flat_raw.as_mut_slice().chunks_exact_mut(n_px) {
                                for (v, valid) in plane.iter_mut().zip(&mut any_valid) {
                                    *valid |= v.is_finite();
                                    if let Some(r) = score_round {
                                        *v = r.apply_to(*v);
                                    }
                                }
                            }
                            for p in out_flat.chunks_exact_mut(n_px) {
                                for (dst, &valid) in p.iter_mut().zip(&any_valid) {
                                    if !valid {
                                        *dst = f32::NAN;
                                    }
                                }
                            }
                            nb = progs.len();
                            st = SampleType::Float32;
                            scene_rule = DtypeRule::of(SampleType::Float32);
                            Some(out_flat)
                        } else {
                            None
                        };
                        let plain = matches!(scene_read_opts.bands, BandSelection::All | BandSelection::Indices(_));
                        if let Some(r) = plain_round(scene_rule).filter(|_| plain && expr_flat.is_none()) {
                            // A pass of its own vectorises; inside the fold's loop it cost about 3%.
                            for v in flat_raw.as_mut_slice() {
                                *v = r.apply_to(*v);
                            }
                        }
                        let flat_slice: &[f32] = expr_flat.as_deref().unwrap_or(flat_raw.as_slice());
                        let integer =
                            expr_flat.is_none() && !opts.unscale && scene_rule.is_all_integer();
                        let open = match fold_step.take() {
                            Some(FoldStep::Continue(open)) => open,
                            Some(done @ FoldStep::Done(_)) => {
                                fold_step = Some(done);
                                break;
                            }
                            None => {
                                Fold::<f32>::check_working_limit(
                                    method,
                                    nb,
                                    n_px,
                                    max_bytes,
                                    "mosaic width/height or band count",
                                )
                                .map_err(catalog_err_to_tiler)?;
                                let f = if expr_flat.is_some() && method.accepts_quality_expr() {
                                    Fold::<f32>::try_new_with_score_bands(
                                        method,
                                        nb,
                                        raw_nb,
                                        n_px,
                                        self.query.quality_expr.as_deref(),
                                    )
                                } else {
                                    Fold::<f32>::try_new(
                                        method,
                                        nb,
                                        n_px,
                                        self.query.quality_expr.as_deref(),
                                    )
                                }
                                .map_err(catalog_err_to_tiler)?;
                                let absent = opts
                                    .nodata_override
                                    .or(source_nodata)
                                    .unwrap_or(0.0) as f32;
                                OpenFold::new(f.absent_as(absent), st, scene_rule)
                            }
                        };
                        if flat_slice.len() != open.bands() * n_px
                            || (expr_flat.is_some()
                                && method.accepts_quality_expr()
                                && flat_raw.len() != open.score_bands() * n_px)
                        {
                            fold_step = Some(FoldStep::Continue(open));
                            continue;
                        }
                        taken += 1;
                        Fold::<f32>::check_held_limit(
                            method,
                            taken,
                            open.bands(),
                            n_px,
                            max_bytes,
                            "mosaic max_scenes or tile size",
                        )
                        .map_err(catalog_err_to_tiler)?;
                        let step = if expr_flat.is_some() && method.accepts_quality_expr() {
                            open.push_scene_with_score_planes(
                                flat_slice.iter().copied(),
                                flat_raw.as_slice(),
                                scene_rule,
                                integer,
                            )
                        } else {
                            open.push_scene(flat_slice.iter().copied(), scene_rule, integer)
                        };
                        let done = step.is_done();
                        fold_step = Some(step);
                        if done {
                            break;
                        }
                    }
                }
            }
            // If footprint coverage pruning stopped the catalog query early but the evaluated
            // front scenes left unfilled nodata holes, fall back to an unpruned catalog query
            // and continue folding the remaining rear scenes into the same fold.
            if fold_step.as_ref().is_some_and(FoldStep::is_done)
                || n_px == 0
                || !std::mem::take(&mut can_retry_unpruned)
            {
                break;
            }
            scene_hrefs = self.unpruned_remainder(geobox, scene_hrefs).await?;
            if scene_hrefs.is_empty() {
                break;
            }
        }

        if !tracker.any_ok()
            && let Some(err) = tracker.last_err.take()
        {
            return Err(err);
        }

        let closed = fold_step.map(FoldStep::into_closed);
        let (selected, sample_type, gpu_used): (Option<Selected<f32>>, SampleType, bool) =
            match closed {
                Some(c) => {
                    let (f, _first_st, widest_st) = c.into_parts();
                    if let Some(gpu_sel) =
                        f.try_gpu_composite(&self.ctx, geobox.width, geobox.height)
                    {
                        (Some(gpu_sel), widest_st, true)
                    } else {
                        (
                            block_in_place_if_multithread(n_px >= 65_536, move || f.finish()),
                            widest_st,
                            false,
                        )
                    }
                }
                None => (None, SampleType::Float32, false),
            };

        let (bands, flat_values, metas): (usize, Vec<f32>, Vec<BandMeta>) = match selected {
            Some(Selected { bands, values }) => {
                let metas = if method == Selection::Count {
                    (0..bands)
                        .map(|_| BandMeta {
                            name: "count".to_string(),
                            source_sample_type: sample_type,
                            ..Default::default()
                        })
                        .collect()
                } else if post_exprs.is_some() {
                    (0..bands)
                        .map(|ei| BandMeta {
                            name: format!("expr{}", ei + 1),
                            source_sample_type: SampleType::Float32,
                            ..Default::default()
                        })
                        .collect()
                } else {
                    (0..bands)
                        .map(|b| BandMeta {
                            name: format!("b{}", b + 1),
                            source_sample_type: sample_type,
                            ..Default::default()
                        })
                        .collect()
                };
                (bands, values, metas)
            }
            None => {
                let nb = if method == Selection::Count {
                    1
                } else if let Some(ref progs) = post_exprs {
                    let raw = progs.len();
                    if method.by_last_band() {
                        raw.saturating_sub(1).max(1)
                    } else {
                        raw.max(1)
                    }
                } else {
                    1
                };
                let metas = if method == Selection::Count {
                    vec![BandMeta {
                        name: "count".to_string(),
                        source_sample_type: SampleType::Float32,
                        ..Default::default()
                    }]
                } else if post_exprs.is_some() {
                    (0..nb)
                        .map(|ei| BandMeta {
                            name: format!("expr{}", ei + 1),
                            source_sample_type: SampleType::Float32,
                            ..Default::default()
                        })
                        .collect()
                } else {
                    (0..nb)
                        .map(|i| BandMeta {
                            name: format!("b{}", i + 1),
                            source_sample_type: SampleType::Float32,
                            ..Default::default()
                        })
                        .collect()
                };
                (nb, vec![f32::NAN; nb * n_px], metas)
            }
        };

        let mut alpha = vec![255u8; n_px];
        let mut all_valid = true;
        if bands > 0 {
            for (i, a) in alpha.iter_mut().enumerate() {
                if (0..bands).all(|b| !flat_values[b * n_px + i].is_finite()) {
                    *a = 0;
                    all_valid = false;
                }
            }
        }
        let mut slab = cogzilla_raster::AlignedF32Slab::new_uninit(flat_values.len());
        slab.as_mut_slice().copy_from_slice(&flat_values);
        Ok((
            RasterBuffer {
                geobox: geobox.clone(),
                storage: RasterStorage::ContiguousChw {
                    bands,
                    data: RasterPlanes::F32(slab),
                },
                mask: if all_valid {
                    RasterMask::AllValid
                } else {
                    RasterMask::AlphaU8(alpha)
                },
                band_meta: metas,
            },
            scenes_evaluated,
            gpu_used,
        ))
    }

    /// Read a [`RasterBuffer`] aligned to `geobox` and also return how many scenes were evaluated
    /// (useful for verifying `Selection::First` short-circuiting).
    pub async fn read_with_scene_count(
        &self,
        geobox: &GeoBox,
        opts: &ReadOpts,
    ) -> Result<(RasterBuffer, usize), TilerError> {
        let (buf, count, _) = self.composite_geobox(geobox, opts).await?;
        Ok((buf, count))
    }

    /// Shared WebMercator XYZ fast-path eligibility check for [`Self::try_render_fast_scenes`]
    /// and [`DatasetReader::render`]. `npy` admits `Npy`, which has the same samples as `RawF32`;
    /// the HTTP tile route leaves it to the bbox renderer.
    fn xyz_fast_path_tile(
        &self,
        geobox: &GeoBox,
        plan: &RenderPlan,
        npy: bool,
    ) -> Option<(cogzilla_proj::TileCoord, OutputFormat)> {
        if self.query.pixel_selection != Selection::First
            || self.query.quality_expr.is_some()
            || plan.ortho.is_explicitly_requested()
            || matches!(plan.style, RenderStyle::MultiBand { .. })
            || (plan.color_formula.is_some() && matches!(plan.style, RenderStyle::Terrain { .. }))
        {
            return None;
        }
        let fmt = match plan.format {
            TilerOutputFormat::Raster(f) => f,
            TilerOutputFormat::Auto => OutputFormat::Png,
            _ => return None,
        };
        let fast_check = crate::plan::XyzFastPathCheck::from_plan(
            plan,
            if npy && fmt == OutputFormat::Npy { OutputFormat::RawF32 } else { fmt },
            geobox.width,
            plan.nodata_override.is_some(),
            true,
        );
        if !fast_check.can_use_fast_path() {
            return None;
        }
        let tile = crate::cog_reader::match_webmercator_xyz_tile(geobox)?;
        Some((tile, fmt))
    }

    async fn render_fast_xyz_scenes(
        &self,
        scenes: &[Vec<String>],
        tile: cogzilla_proj::TileCoord,
        tile_size: u32,
        fmt: OutputFormat,
        plan: &RenderPlan,
        with_report: bool,
    ) -> Result<MosaicRenderReport, TilerError> {
        if scenes.is_empty() {
            return Ok(MosaicRenderReport {
                output: EncodedOutput {
                    bytes: crate::encode::empty_tile_for_style(tile_size, fmt, &plan.style),
                    content_type: raster_content_type(fmt),
                    path: RenderPath::FusedCpu,
                },
                failed_assets: Vec::new(),
            });
        }

        let is_float = matches!(
            fmt,
            OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64
        );
        let needs_rgba_post = !is_float && (plan.color_formula.is_some() || !plan.return_mask);
        let dispatch = TileDispatch {
            tile,
            tile_size,
            style: &plan.style,
            resample: plan.resample,
            format: if needs_rgba_post { OutputFormat::RawRgba } else { fmt },
            unscale: plan.unscale,
        };
        let (raw, failed_assets, path) = if with_report {
            self.ctx
                .render_mosaic_scenes_style_with_report_and_path(
                    scenes,
                    dispatch,
                    self.query.tolerate_asset_failure,
                )
                .await?
        } else {
            let (raw, path) = self
                .ctx
                .render_mosaic_scenes_style_with_path(
                    scenes,
                    dispatch,
                    self.query.tolerate_asset_failure,
                )
                .await?;
            (raw, Vec::new(), path)
        };
        let output = if !needs_rgba_post {
            EncodedOutput { bytes: raw, content_type: raster_content_type(fmt), path }
        } else {
            let dim = tile_size as usize;
            let mut buf = Vec::new();
            let rgba = match plan.color_formula.as_ref() {
                Some(cf) => {
                    buf.extend_from_slice(&raw);
                    cf.apply_buffer_in_place(&mut buf, 4);
                    &buf[..]
                }
                None => &raw[..],
            };
            let bytes = crate::encode::encode_rgba_output(dim, dim, rgba, fmt, plan.return_mask);
            EncodedOutput { bytes, content_type: raster_content_type(fmt), path }
        };
        Ok(MosaicRenderReport { output, failed_assets })
    }

    /// Fast-path front-to-back WebMercator XYZ tile render over pre-resolved `scenes`.
    /// Returns `Ok(None)` when the request requires the general pixel-selection / bbox renderer.
    pub async fn try_render_fast_scenes(
        &self,
        scenes: &[Vec<String>],
        geobox: &GeoBox,
        plan: &RenderPlan,
    ) -> Result<Option<MosaicRenderReport>, TilerError> {
        if scenes.len() > crate::mosaic::engine::MAX_MOSAIC_SCENES_PER_TILE
            || (plan.color_formula.is_some() && scenes.iter().any(|s| s.len() > 1))
        {
            return Ok(None);
        }
        let Some((tile, fmt)) = self.xyz_fast_path_tile(geobox, plan, false) else {
            return Ok(None);
        };
        // Classify after the deferrals above: `LastBand*` folds drop the quality band, so a 2- or
        // 4-band selection is a legal image on the general path.
        crate::output::product::ValidatedProduct::classify(&plan.style, &plan.format)?;
        if (scenes.len() > 1 || scenes.first().is_some_and(|s| s.len() > 1))
            && let Some(report) = self
                .try_render_integer_selection(Some(scenes), geobox, plan)
                .await?
        {
            return Ok(Some(report));
        }
        Ok(Some(
            self.render_fast_xyz_scenes(scenes, tile, geobox.width, fmt, plan, true)
                .await?,
        ))
    }

    /// Sample each intersecting scene at `(lon, lat)` (with pre-computed WebMercator `(mx, my)`),
    /// returning per-scene point values via [`CogReader::point`].
    pub async fn point_assets(
        &self,
        lon: f64,
        lat: f64,
        mx: f64,
        my: f64,
        opts: &PointOpts,
    ) -> Result<Vec<MosaicAssetPoint>, TilerError> {
        let cq = CatalogQuery {
            bbox_3857: [mx, my, mx, my],
            wgs84_bbox: Some([lon, lat, lon, lat]),
            grid: None,
            assets: self.query.assets.clone(),
            datetime: self.query.datetime.clone(),
            collections: self.query.collections.clone(),
            filter: self.query.cql2_filter.clone(),
            filter_lang: self.query.cql2_filter_lang.clone(),
            scan_limit: self.query.scan_limit,
            sort_by_datetime: self.query.sort_by_datetime,
            allow_coverage_pruning: false,
        };
        let scenes = self
            .catalog
            .query_scenes_3857_async(&cq)
            .await
            .map_err(catalog_err_to_tiler)?;

        let mut out = Vec::new();
        let mut last_asset_err: Option<TilerError> = None;
        let tolerate = self.query.tolerate_asset_failure;

        for scene_meta in scenes.into_iter().take(self.query.max_scenes.clamp(1, 16)) {
            let Some(hrefs) = scene_meta.resolve_hrefs(&self.query.assets, true) else {
                continue;
            };
            if hrefs.is_empty() {
                continue;
            }
            if hrefs.len() == 1 {
                let reader = match CogReader::open(Arc::clone(&self.ctx), &hrefs[0]).await {
                    Ok(r) => r,
                    Err(e) if tolerate && is_skippable_scene_error(&e) => {
                        last_asset_err = Some(open_error(&hrefs[0], e));
                        continue;
                    }
                    Err(e) => return Err(open_error(&hrefs[0], e)),
                };
                match reader.point(lon, lat, opts).await {
                    Ok(pt) => {
                        let band_descriptions = pt.band_names.clone();
                        out.push(MosaicAssetPoint {
                            name: scene_meta.id.unwrap_or_else(|| hrefs[0].clone()),
                            values: pt.values,
                            band_names: pt.band_names,
                            band_descriptions,
                        });
                    }
                    Err(TilerError::NotFound(_)) => {
                        continue;
                    }
                    Err(e) if tolerate && is_skippable_scene_error(&e) => {
                        last_asset_err = Some(open_error(&hrefs[0], e));
                        continue;
                    }
                    Err(e) => return Err(open_error(&hrefs[0], e)),
                }
            } else {
                let mut combined_vals = Vec::with_capacity(hrefs.len());
                let mut combined_names = Vec::with_capacity(hrefs.len());
                let mut combined_descs = Vec::with_capacity(hrefs.len());
                let mut skip_scene = false;
                for (bi, href) in hrefs.iter().enumerate() {
                    let reader = match CogReader::open(Arc::clone(&self.ctx), href).await {
                        Ok(r) => r,
                        Err(e) if tolerate && is_skippable_scene_error(&e) => {
                            last_asset_err = Some(open_error(href, e));
                            skip_scene = true;
                            break;
                        }
                        Err(e) => return Err(open_error(href, e)),
                    };
                    match reader.point(lon, lat, opts).await {
                        Ok(pt) => {
                            combined_vals.push(pt.values.first().copied().flatten());
                            combined_names.push(format!("b{}", bi + 1));
                            let desc = self
                                .query
                                .assets
                                .get(bi)
                                .cloned()
                                .unwrap_or_else(|| format!("b{}", bi + 1));
                            combined_descs.push(desc);
                        }
                        Err(TilerError::NotFound(_)) => {
                            skip_scene = true;
                            break;
                        }
                        Err(e) if tolerate && is_skippable_scene_error(&e) => {
                            last_asset_err = Some(open_error(href, e));
                            skip_scene = true;
                            break;
                        }
                        Err(e) => return Err(open_error(href, e)),
                    }
                }
                if skip_scene {
                    continue;
                }
                out.push(MosaicAssetPoint {
                    name: scene_meta.id.unwrap_or_else(|| hrefs.join(",")),
                    values: combined_vals,
                    band_names: combined_names,
                    band_descriptions: combined_descs,
                });
            }
        }
        if out.is_empty() {
            if let Some(err) = last_asset_err {
                return Err(err);
            }
            return Err(TilerError::NoContent);
        }
        Ok(out)
    }

    async fn try_render_integer_selection(
        &self,
        scenes: Option<&[Vec<String>]>,
        grid: &GeoBox,
        plan: &RenderPlan,
    ) -> Result<Option<MosaicRenderReport>, TilerError> {
        use crate::exact_f64::{
            ExactF64RenderRequest, exact_output_kind, sample_exact_array, sample_exact_stack,
        };
        use crate::mosaic::fold::IntegerFold;

        let method = self.query.pixel_selection;
        if !matches!(plan.format, TilerOutputFormat::Raster(OutputFormat::NpyF64))
            || plan.unscale
            || plan.color_formula.is_some()
            || !matches!(
                method,
                Selection::First
                    | Selection::Highest
                    | Selection::Lowest
                    | Selection::LastBandHigh
                    | Selection::LastBandLow
                    | Selection::Medoid
                    | Selection::QualityHigh
                    | Selection::QualityLow
            )
            || !crate::plan::grid::ValidatedGrid::try_new(grid)?.is_north_up()
            || grid.width.max(grid.height) > 4096
        {
            return Ok(None);
        }
        let Some(bands) = plan.style.direct_band_indices() else {
            return Ok(None);
        };
        if bands.is_empty() || (method.by_last_band() && bands.len() < 2) {
            return Ok(None);
        }
        let mut req = ExactF64RenderRequest {
            bbox: grid.bounds(),
            dst_crs: &grid.crs,
            native_preview: false,
            width: grid.width,
            height: grid.height,
            poly_mask: None,
            bands_1based: bands,
            resample: plan.resample,
            nodata_override: plan.nodata_override,
            unscale: false,
            out_kind: SampleType::Int64,
            return_mask: plan.return_mask,
            as_raw_f64: false,
            allow_empty: false,
            ortho: &plan.ortho,
        };
        if !req.integer_planes() {
            return Ok(None);
        }

        let queried;
        let scenes = match scenes {
            Some(scenes) => scenes,
            None => {
                (queried, _) = self.catalog_scene_hrefs(grid, false).await?;
                &queried
            }
        };
        // Preserve per-scene transparency masks when compositing multiple scenes even if the
        // final NPY output omits the mask band; restore `plan.return_mask` before encoding.
        req.return_mask = plan.return_mask || scenes.len() > 1;
        let pixels = grid.width as usize * grid.height as usize;
        let mut fold = None;
        let mut first_index = None;
        let mut tracker = SceneErrorTracker::default();
        let mut taken = 0;
        let mut bulk = None;
        let mut lease = self
            .ctx
            .working_mem
            .try_acquire_at(cogzilla_raster::WorkingMemorySite::BboxRender, 0)?;
        for hrefs in scenes {
            let cogs = match try_join_all(hrefs.iter().map(|uri| async {
                let cog = self.ctx.open_cog(uri).await?;
                Ok(self.ctx.store.with_nodata(&cog, plan.nodata_override))
            }))
            .await
            {
                Ok(cogs) if cogs.is_empty() => continue,
                Ok(cogs) => cogs,
                Err(err) => {
                    tracker.record_open_error(hrefs, err, self.query.tolerate_asset_failure, false)?;
                    continue;
                }
            };
            let kind = exact_output_kind(&cogs, bands);
            if !matches!(kind, SampleType::Int64 | SampleType::Uint64)
                || (fold.is_some() && kind != req.out_kind)
            {
                return Ok(None);
            }
            req.out_kind = kind;
            let limit = self.query.max_fold_bytes;
            type WideFold = Fold<Option<i64>>;
            WideFold::check_working_limit(method, bands.len(), pixels, limit, "mosaic dimensions")?;
            WideFold::check_held_limit(method, taken + 1, bands.len(), pixels, limit, "mosaic scenes")?;
            // The coordinate maps, sampled planes and fold coexist while reading a scene.
            let bytes = pixels
                .saturating_mul(16 + bands.len() * size_of::<Option<i64>>())
                .saturating_add(WideFold::working_bytes(method, bands.len(), pixels))
                .saturating_add(WideFold::held_bytes(method, taken + 1, bands.len(), pixels))
                as u64;
            if bulk.is_none() && pixels > crate::context::BULK_EXPORT_PIXEL_THRESHOLD as usize {
                bulk = Some(self.ctx.try_acquire_bulk_export_permit(bytes)?);
            }
            if bytes > crate::context::WORKING_MEM_RESERVE_THRESHOLD {
                lease.try_grow_to(bytes)?;
            }
            let res = if cogs.len() == 1 {
                sample_exact_array(&self.ctx, &cogs[0], &req).await
            } else {
                let slots = bands
                    .iter()
                    .map(|&band| {
                        crate::plan::stack::Band0::from_1based_slot(band, cogs.len() as u16)
                            .map(|slot| (slot.as_usize(), 1))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                sample_exact_stack(&self.ctx, &cogs, &slots, req, false).await
            };
            let Some(scene) = tracker.observe_render(res, hrefs, self.query.tolerate_asset_failure)? else {
                continue;
            };
            taken += 1;
            let _ = first_index.get_or_insert_with(|| Arc::clone(&cogs[0].index));
            let active = if let Some(ref mut active) = fold {
                active
            } else {
                let last_index = if cogs.len() > 1 {
                    bands
                        .last()
                        .and_then(|&b| cogs.get(usize::from(b.saturating_sub(1))))
                        .map_or(&cogs[0].index, |c| &c.index)
                } else {
                    &cogs[0].index
                };
                let quality = self.query.quality_expr.as_deref();
                fold.insert(match kind {
                    SampleType::Int64 => IntegerFold::Signed(
                        Fold::try_new(method, bands.len(), pixels, quality)?.absent_as(Some(
                            last_index
                                .nodata_i64
                                .or_else(|| {
                                    last_index.nodata_f64.and_then(cogzilla_raster::exact_i64_from_f64)
                                })
                                .unwrap_or(0),
                        )),
                    ),
                    _ => IntegerFold::Unsigned(
                        Fold::try_new(method, bands.len(), pixels, quality)?.absent_as(Some(
                            last_index
                                .nodata_u64
                                .or_else(|| {
                                    last_index.nodata_f64.and_then(cogzilla_raster::exact_u64_from_f64)
                                })
                                .unwrap_or(0),
                        )),
                    ),
                })
            };
            if active.push(scene) {
                break;
            }
        }
        let Some((samples, nb)) = fold.and_then(IntegerFold::finish) else {
            return Ok(None);
        };
        req.return_mask = plan.return_mask;
        Ok(Some(MosaicRenderReport {
            failed_assets: tracker.failed_assets,
            output: EncodedOutput {
                bytes: samples.encode(&req, first_index.as_deref(), nb),
                content_type: raster_content_type(OutputFormat::NpyF64),
                path: RenderPath::FusedCpu,
            },
        }))
    }

    async fn render_first_selection_bbox(
        &self,
        target_geobox: &GeoBox,
        plan: &RenderPlan,
    ) -> Result<EncodedOutput, TilerError> {
        crate::plan::grid::ValidatedGrid::try_new(target_geobox)?
            .require_north_up("MosaicReader First render")?;
        let w = target_geobox.width as usize;
        let h = target_geobox.height as usize;
        let n_px = w.saturating_mul(h);
        let is_f64_out = matches!(
            plan.format,
            TilerOutputFormat::Raster(OutputFormat::RawF64 | OutputFormat::NpyF64)
        );
        let is_f32_out = is_f64_out
            || matches!(
                plan.format,
                TilerOutputFormat::GeoTiff(_)
                    | TilerOutputFormat::Raster(OutputFormat::RawF32 | OutputFormat::Npy)
            );
        let scene_fmt = if is_f64_out {
            OutputFormat::RawF64
        } else if is_f32_out {
            OutputFormat::RawF32
        } else {
            OutputFormat::RawRgba
        };
        let (mut scene_hrefs, mut can_retry_unpruned) =
            self.catalog_scene_hrefs(target_geobox, true).await?;

        let mut acc = if is_f64_out {
            FirstAccumulator::f64(n_px, None)
        } else if is_f32_out {
            FirstAccumulator::f32(n_px, None)
        } else {
            FirstAccumulator::rgba(n_px)
        };
        let mut tracker = SceneErrorTracker::default();
        let mut first_nodata: Option<f64> = None;
        let scene_style = plan.style.for_mosaic_scene();

        loop {
            {
                let pass_hrefs: &[Vec<String>] = &scene_hrefs;
                let mut opens = OrderedLoads::new((0..pass_hrefs.len()).map(|i| {
                    let hrefs = &pass_hrefs[i];
                    async move {
                        let open_res = try_join_all(hrefs.iter().map(|uri| async {
                            self.ctx
                                .open_cog(uri)
                                .await
                                .map(|c| self.ctx.store.with_nodata(&c, plan.nodata_override))
                        }))
                        .await;
                        (hrefs, open_res)
                    }
                }));
                while !acc.is_complete() {
                    let Some((hrefs, open_res)) = opens.next(1).await else {
                        break;
                    };
                    let cogs = match open_res {
                        Ok(c) if !c.is_empty() => c,
                        Ok(_) => continue,
                        Err(e) => {
                            tracker.record_open_error(
                                hrefs,
                                e,
                                self.query.tolerate_asset_failure,
                                false,
                            )?;
                            continue;
                        }
                    };
                    if first_nodata.is_none() {
                        first_nodata = cogs[0]
                            .index
                            .nodata_f64
                            .or_else(|| cogs[0].index.nodata.map(f64::from));
                    }
                    let mut scene_round = None;
                    if is_f64_out {
                        let scene_rule: DtypeRule = cogs
                            .iter()
                            .map(|c| c.index.full_res().sample_type)
                            .collect();
                        acc.merge_dtype(scene_rule);
                        scene_round = scene_rule.resolve().and_then(|kind| {
                            let whole = crate::plan::dims::reads_whole_numbers(plan.unscale, &scene_style, kind);
                            SceneRounding::of(whole, kind, plan.resample)
                        });
                    }
                    let folded_scene = (plan.unscale && !scene_style.needs_source_unscale(scene_fmt))
                        .then(|| {
                            let mut s = Box::new(scene_style.as_ref().clone());
                            crate::plan::dims::apply_unscale_cogs(&mut s, &cogs, None);
                            s
                        });
                    let eff_scene_style: &RenderStyle = folded_scene.as_deref().unwrap_or(scene_style.as_ref());
                    let render_res = if cogs.len() == 1 || on_one_grid(&cogs) {
                        render_crs_bbox_style_with_ortho(
                            &self.ctx,
                            &cogs,
                            target_geobox.bounds(),
                            &target_geobox.crs,
                            target_geobox.width,
                            target_geobox.height,
                            None,
                            eff_scene_style,
                            plan.resample,
                            scene_fmt,
                            None,
                            if is_f32_out {
                                None
                            } else {
                                plan.custom_colormap.as_ref()
                            },
                            if is_f32_out {
                                None
                            } else {
                                plan.color_formula.as_ref()
                            },
                            true,
                            plan.unscale,
                            &plan.ortho,
                        )
                        .await
                    } else {
                        render_mixed_grid_bbox_with_ortho(
                            &self.ctx,
                            &cogs,
                            &crate::bbox::BboxRenderRequest {
                                bbox: target_geobox.bounds(),
                                dst_crs: &target_geobox.crs,
                                native_preview: false,
                                width: w as u32,
                                height: h as u32,
                                poly_mask: None,
                                style: &scene_style,
                                resample: plan.resample,
                                format: scene_fmt,
                                nodata_override: None,
                                custom_lut: if is_f32_out {
                                    None
                                } else {
                                    plan.custom_colormap.as_ref()
                                },
                                color_formula: if is_f32_out {
                                    None
                                } else {
                                    plan.color_formula.as_ref()
                                },
                                return_mask: true,
                                unscale: plan.unscale,
                                ortho: &plan.ortho,
                            },
                            None,
                        )
                        .await
                    };
                    let Some(scene_bytes) = tracker.observe_render(
                        render_res,
                        hrefs,
                        self.query.tolerate_asset_failure,
                    )? else {
                        continue;
                    };

                    if is_f64_out {
                        let expected_nb = scene_style.output_bands().max(1);
                        acc.push_f64_bytes_exact(&scene_bytes, expected_nb, h, w, scene_round)?;
                    } else if is_f32_out {
                        acc.push_f32_bytes(&scene_bytes, true);
                    } else {
                        acc.push_rgba(&scene_bytes);
                    }
                }
            }
            if acc.is_complete()
                || n_px == 0
                || !std::mem::take(&mut can_retry_unpruned)
            {
                break;
            }
            scene_hrefs = self.unpruned_remainder(target_geobox, scene_hrefs).await?;
            if scene_hrefs.is_empty() {
                break;
            }
        }

        if !tracker.any_ok()
            && let Some(err) = tracker.last_err.take()
        {
            return Err(err);
        }

        let default_nb = plan.style.output_bands().max(1);
        if is_f64_out {
            let (nb, vals, _, _, out_kind_f64) = acc.into_f64(default_nb);
            return match &plan.format {
                TilerOutputFormat::Raster(OutputFormat::NpyF64) => Ok(EncodedOutput {
                    bytes: cogzilla_kernel::encode_npy_typed_f64(
                        &vals,
                        nb,
                        h,
                        w,
                        if plan.unscale {
                            SampleType::Float64
                        } else {
                            out_kind_f64.unwrap_or(SampleType::Float64)
                        },
                        None,
                        plan.return_mask,
                    ),
                    content_type: raster_content_type(OutputFormat::NpyF64),
                    path: RenderPath::FusedCpu,
                }),
                _ => {
                    Ok(EncodedOutput {
                        bytes: crate::encode::f64_slice_to_le_bytes(&vals),
                        content_type: raster_content_type(OutputFormat::RawF64),
                        path: RenderPath::FusedCpu,
                    })
                }
            };
        }

        if is_f32_out {
            let (nb, vals, _, _) = acc.into_f32(default_nb);
            return match &plan.format {
                #[cfg(target_arch = "wasm32")]
                TilerOutputFormat::GeoTiff(_) => Err(TilerError::NotImplemented(
                    "GeoTIFF output encoding is not enabled on wasm32".into(),
                )),
                #[cfg(not(target_arch = "wasm32"))]
                TilerOutputFormat::GeoTiff(gt_opts) => {
                    let epsg = geobox_geotiff_epsg(target_geobox)?;
                    let raw = crate::encode::f32_slice_to_le_bytes(&vals);
                    let tif_bytes = write_geotiff_typed_f32_chw_with_options(
                        &raw,
                        SampleType::Float32,
                        None,
                        first_nodata,
                        |v| v,
                        cogzilla_tiff::geotiff::GeoTiffGridSpec {
                            width: target_geobox.width,
                            height: target_geobox.height,
                            bbox: target_geobox.bounds(),
                            epsg,
                            return_mask: plan.return_mask,
                            options: *gt_opts,
                        },
                    );
                    Ok(EncodedOutput {
                        bytes: tif_bytes,
                        content_type: "image/tiff; application=geotiff",
                        path: RenderPath::FusedCpu,
                    })
                }
                TilerOutputFormat::Raster(OutputFormat::Npy) => Ok(EncodedOutput {
                    bytes: crate::encode::encode_raw_f32_or_npy(
                        &vals,
                        nb,
                        w as u32,
                        h as u32,
                        true,
                        plan.return_mask,
                    ),
                    content_type: raster_content_type(OutputFormat::Npy),
                    path: RenderPath::FusedCpu,
                }),
                _ => {
                    let mut raw = Vec::with_capacity(vals.len() * 4);
                    for &v in &vals {
                        raw.extend_from_slice(&v.to_le_bytes());
                    }
                    Ok(EncodedOutput {
                        bytes: bytes::Bytes::from(raw),
                        content_type: raster_content_type(OutputFormat::RawF32),
                        path: RenderPath::FusedCpu,
                    })
                }
            };
        }

        let (acc_rgba, _, _) = acc.into_rgba();
        let (bytes, content_type) =
            encode_mosaic_rgba_format(&plan.style, w, h, &acc_rgba, &plan.format, plan.return_mask);
        Ok(EncodedOutput {
            bytes,
            content_type,
            path: RenderPath::FusedCpu,
        })
    }
}

impl<S: CogBlockStore, C: SceneCatalog + ?Sized> DatasetReader for MosaicReader<S, C> {
    fn working_mem(&self) -> Option<&Arc<cogzilla_raster::WorkingMemoryBudget>> {
        Some(&self.ctx.working_mem)
    }

    fn info(&self) -> DatasetInfo {
        DatasetInfo {
            bounds_wgs84: self
                .bounds_wgs84
                .or_else(|| self.catalog.bounds_wgs84())
                .unwrap_or([
                    -180.0,
                    -cogzilla_proj::WEB_MERCATOR_MAX_LAT,
                    180.0,
                    cogzilla_proj::WEB_MERCATOR_MAX_LAT,
                ]),
            minzoom: self.minzoom,
            maxzoom: self.maxzoom,
            width: 0,
            height: 0,
            band_count: 1,
            sample_type: SampleType::Float32,
            nodata: None,
            band_descriptions: Vec::new(),
            crs: None,
        }
    }

    fn try_info(&self) -> Result<DatasetInfo, TilerError> {
        let Some(bounds_wgs84) = self.bounds_wgs84.or_else(|| self.catalog.bounds_wgs84()) else {
            return Err(TilerError::BadRequest(
                "mosaic catalog has no declared bounds; WGS84 bounds are unavailable".into(),
            ));
        };
        if !bounds_wgs84.iter().all(|v| v.is_finite()) || bounds_wgs84[1] >= bounds_wgs84[3] {
            return Err(TilerError::BadRequest(
                "mosaic catalog has non-finite or empty WGS84 bounds".into(),
            ));
        }
        Ok(DatasetInfo {
            bounds_wgs84,
            ..self.info()
        })
    }

    fn read(
        &self,
        geobox: &GeoBox,
        opts: &ReadOpts,
    ) -> impl std::future::Future<Output = Result<RasterBuffer, TilerError>> + cogzilla_io::MaybeSend
    {
        let geobox = geobox.clone();
        let opts = opts.clone();
        async move { Ok(self.composite_geobox(&geobox, &opts).await?.0) }
    }

    fn render(
        &self,
        geobox: &GeoBox,
        plan: &RenderPlan,
    ) -> impl std::future::Future<Output = Result<EncodedOutput, TilerError>> + cogzilla_io::MaybeSend
    {
        let geobox = geobox.clone();
        let plan = plan.clone();
        async move {
            use crate::output::product::ValidatedProduct;

            let (product, target_geobox) =
                crate::reader::prepare_render_target(&geobox, &plan)?;

            if matches!(
                product,
                ValidatedProduct::VectorMvt | ValidatedProduct::VectorGeoJson
            ) {
                #[cfg(target_arch = "wasm32")]
                return Err(TilerError::NotImplemented(
                    "vector tile extraction is not enabled on wasm32".into(),
                ));
                #[cfg(not(target_arch = "wasm32"))]
                {
                    let (sample_geobox, read_opts) =
                        crate::reader::prepare_vector_read(&target_geobox, &plan)?;
                    let (buf, _, _) = self.composite_geobox(&sample_geobox, &read_opts).await?;
                    return crate::reader::encode_vector_from_buffer(
                        &buf,
                        &target_geobox,
                        geobox.bounds(),
                        &sample_geobox,
                        &plan,
                    );
                }
            }

            if let Some(out) = self
                .try_render_integer_selection(None, &target_geobox, &plan)
                .await?
            {
                return Ok(out.output);
            }

            // Fast front-to-back mosaic tile path (`Selection::First` on WebMercator XYZ tiles):
            // composites scenes directly in styled RGBA/f32/f64 and preserves 1-scene zero-decode
            // JPEG/WebP passthrough and GPU/SIMD per-scene tile rendering.
            if plan.color_formula.is_none()
                && let Some((tile, fmt)) = self.xyz_fast_path_tile(&target_geobox, &plan, true)
            {
                // Query unpruned candidates here: `render_mosaic_scenes_style_with_path`
                // streams scenes lazily (`ahead = 1`) and stops as soon as all pixels are
                // filled, so opaque front scenes still never open rear TIFFs while front
                // scenes with nodata holes can fall through to rear scenes.
                let (scene_hrefs, _) = self.catalog_scene_hrefs(&target_geobox, false).await?;
                return Ok(self
                    .render_fast_xyz_scenes(
                        &scene_hrefs,
                        tile,
                        target_geobox.width,
                        fmt,
                        &plan,
                        false,
                    )
                    .await?
                    .output);
            }

            // Full `Selection::First` bbox renderer supporting every `RenderStyle`,
            // `custom_colormap`, `color_formula`, JPEG quality, `GeoTiff`, `ortho`, and arbitrary CRS.
            if self.query.pixel_selection == Selection::First
                && self.query.quality_expr.is_none()
            {
                #[cfg(not(target_arch = "wasm32"))]
                if matches!(product, ValidatedProduct::GeoTiff(_)) {
                    crate::reader::check_geotiff_render_dims(&target_geobox)?;
                }
                return self.render_first_selection_bbox(&target_geobox, &plan).await;
            }

            // General pixel-selection / arbitrary-CRS mosaic fallback (uses GPU fold when active).
            let bands = match &plan.style {
                RenderStyle::SingleBand { band_1based, .. } => {
                    BandSelection::Indices(vec![*band_1based])
                }
                RenderStyle::Rgb { bands_1based, .. }
                | RenderStyle::LuptonRgb { bands_1based, .. } => {
                    BandSelection::Indices(bands_1based.to_vec())
                }
                RenderStyle::SarRgb { bands_1based, .. } => {
                    BandSelection::Indices(bands_1based.to_vec())
                }
                RenderStyle::Spectral {
                    expr, bands_1based, ..
                } => BandSelection::Indices(bands_1based[..expr.required_bands()].to_vec()),
                RenderStyle::Terrain {
                    band_1based, math, ..
                } => match math {
                    Some(prog) => BandSelection::Expr(prog.clone()),
                    None => BandSelection::Indices(vec![*band_1based]),
                },
                RenderStyle::MultiBand { bands_1based } => {
                    BandSelection::Indices(bands_1based.clone())
                }
                RenderStyle::ExprVm { prog, .. } => BandSelection::Expr(prog.clone()),
                RenderStyle::ExprRgb { progs, .. } => BandSelection::ExprMulti(progs.to_vec()),
                RenderStyle::ExprMulti { progs } => BandSelection::ExprMulti(progs.clone()),
                other => {
                    return Err(TilerError::NotImplemented(format!(
                        "MosaicReader with pixel_selection {:?} does not support style {}",
                        self.query.pixel_selection,
                        other.variant_name()
                    )));
                }
            };
            let read_opts = ReadOpts {
                bands,
                resample: plan.resample,
                unscale: plan.unscale,
                nodata_override: plan.nodata_override,
                return_mask: true,
                ortho: plan.ortho.clone(),
            };
            let (buf, _, gpu_used) = self.composite_geobox(&target_geobox, &read_opts).await?;
            let mut out = encode_mosaic_composited_buffer(&buf, &plan, product)?;
            if gpu_used {
                out.path = RenderPath::Gpu;
            }
            Ok(out)
        }
    }

    fn point(
        &self,
        lon: f64,
        lat: f64,
        opts: &PointOpts,
    ) -> impl std::future::Future<Output = Result<PointResult, TilerError>> + cogzilla_io::MaybeSend
    {
        let opts = opts.clone();
        async move {
            let eps = 1e-4;
            let geobox = GeoBox::from_bbox(
                [lon - eps, lat - eps, lon + eps, lat + eps],
                CrsModel::Geographic,
                1,
                1,
            )?;
            let read_opts = ReadOpts {
                bands: BandSelection::All,
                resample: cogzilla_kernel::ResampleMode::Nearest,
                unscale: opts.unscale,
                nodata_override: opts.nodata_override,
                return_mask: true,
                ortho: opts.ortho.clone(),
            };
            let (buf, _, _) = self.composite_geobox(&geobox, &read_opts).await?;
            let alpha = buf.mask.to_alpha_vec(1);
            let mut values = Vec::with_capacity(buf.bands());
            let mut band_names = Vec::with_capacity(buf.bands());
            for b in 0..buf.bands() {
                let v = if alpha[0] != 0 {
                    buf.band_to_f32(b)
                        .and_then(|p| p.first().copied())
                        .filter(|x| x.is_finite())
                        .map(f64::from)
                } else {
                    None
                };
                values.push(v);
                band_names.push(
                    buf.band_meta
                        .get(b)
                        .map(|m| m.name.clone())
                        .unwrap_or_else(|| format!("b{}", b + 1)),
                );
            }
            Ok(PointResult {
                coordinates: [lon, lat],
                values,
                band_names,
            })
        }
    }

    fn statistics(
        &self,
        opts: &DatasetStatsOpts,
    ) -> impl std::future::Future<Output = Result<DatasetStatistics, TilerError>> + cogzilla_io::MaybeSend
    {
        let bounds = self.info().bounds_wgs84;
        let opts = opts.clone();
        async move {
            let dim = opts.max_size.clamp(16, 1024);
            let geobox = GeoBox::from_bbox(bounds, CrsModel::Geographic, dim, dim)?;
            let read_opts = ReadOpts {
                bands: BandSelection::All,
                unscale: opts.unscale,
                nodata_override: opts.nodata_override,
                ortho: opts.ortho.clone(),
                ..Default::default()
            };
            let (buf, _, _) = self.composite_geobox(&geobox, &read_opts).await?;
            Ok(raster_buffer_to_statistics(&buf, &opts.stats))
        }
    }
}

/// One temporal window specification for [`MosaicDiffReader`].
#[derive(Debug, Clone)]
pub struct MosaicWindowSpec {
    /// RFC 3339 timestamp or `"start/end"` interval for this temporal window.
    pub datetime: String,
    /// Per-pixel compositing reducer applied to scenes within this temporal window.
    pub pixel_selection: Selection,
    /// Optional band-math quality scoring expression for quality-based pixel selection.
    pub quality_expr: Option<String>,
}

impl MosaicWindowSpec {
    /// Construct a [`MosaicWindowSpec`] for `datetime` and `pixel_selection` with no quality expression.
    pub fn new(datetime: impl Into<String>, pixel_selection: Selection) -> Self {
        Self {
            datetime: datetime.into(),
            pixel_selection,
            quality_expr: None,
        }
    }
}

/// Multi-window (`2..=4` ordered temporal windows) mosaic change-detection reader
/// supporting `t1_`..`t4_` `ExprVM` change expressions (`dNBR`, `dNDVI`, `where(...)` `Union` mode)
/// over any [`SceneCatalog`] (including `cogzilla_catalog::GeoparquetCatalog`).
pub struct MosaicDiffReader<S: CogBlockStore, C: SceneCatalog + ?Sized = dyn SceneCatalog> {
    /// Shared tiler context providing block store, caches, and optional GPU backend.
    pub ctx: Arc<TilerContext<S>>,
    /// Spatial scene catalog queried for each temporal window.
    pub catalog: Arc<C>,
    /// Shared base query template cloned per window (each window overrides `datetime`,
    /// `pixel_selection`, and `quality_expr`).
    pub base_query: MosaicQuery,
    /// Ordered list of `2..=4` temporal window specifications (`t1` through `t4`).
    pub windows: Vec<MosaicWindowSpec>,
    /// Semicolon-separated multi-epoch `ExprVM` expression(s) referencing `t1_*`..`t4_*` bands.
    pub expression: String,
    /// Footprint combination mode (`Intersection` or `Union`) inferred from `expression`.
    pub footprint_mode: EpochFootprintMode,
    /// 0-based indices into `windows` for every temporal epoch referenced by `expression`.
    pub referenced_epochs: Vec<usize>,
    /// Optional explicit WGS84 `[min_lon, min_lat, max_lon, max_lat]` bounds overriding
    /// catalog-derived bounds.
    pub bounds_wgs84: Option<[f64; 4]>,
}

impl<S: CogBlockStore, C: SceneCatalog + ?Sized> std::fmt::Debug for MosaicDiffReader<S, C> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MosaicDiffReader")
            .field("base_query", &self.base_query)
            .field("windows", &self.windows)
            .field("expression", &self.expression)
            .field("footprint_mode", &self.footprint_mode)
            .field("referenced_epochs", &self.referenced_epochs)
            .field("bounds_wgs84", &self.bounds_wgs84)
            .finish_non_exhaustive()
    }
}

impl<S: CogBlockStore, C: SceneCatalog + ?Sized> MosaicDiffReader<S, C> {
    /// Validate `2..=4` temporal windows and `expression` (`t1_b1`, `t2_b1`, ...), classifying
    /// `EpochFootprintMode::Intersection` vs `Union` (`Op::Where`).
    pub fn new(
        ctx: Arc<TilerContext<S>>,
        catalog: Arc<C>,
        base_query: MosaicQuery,
        windows: Vec<MosaicWindowSpec>,
        expression: impl Into<String>,
    ) -> Result<Self, TilerError> {
        if windows.len() < 2 || windows.len() > MAX_STAC_EPOCHS {
            return Err(TilerError::BadRequest(format!(
                "MosaicDiffReader requires 2..={MAX_STAC_EPOCHS} temporal windows (got {})",
                windows.len()
            )));
        }
        let expr = expression.into();
        let (footprint_mode, referenced_epochs) = inspect_temporal_window_expr(&expr, windows.len())?;
        Ok(Self {
            ctx,
            catalog,
            base_query,
            windows,
            expression: expr,
            footprint_mode,
            referenced_epochs,
            bounds_wgs84: None,
        })
    }

    /// Override the WGS84 `[min_lon, min_lat, max_lon, max_lat]` bounds reported by
    /// [`DatasetReader::info`].
    pub fn with_bounds_wgs84(mut self, bounds: [f64; 4]) -> Self {
        self.bounds_wgs84 = Some(bounds);
        self
    }

    /// Return the [`EpochFootprintMode`] inferred from the change-detection expression.
    pub fn footprint_mode(&self) -> EpochFootprintMode {
        self.footprint_mode
    }
}

impl<S: CogBlockStore, C: SceneCatalog + ?Sized> DatasetReader for MosaicDiffReader<S, C> {
    fn working_mem(&self) -> Option<&Arc<cogzilla_raster::WorkingMemoryBudget>> {
        Some(&self.ctx.working_mem)
    }

    fn info(&self) -> DatasetInfo {
        DatasetInfo {
            bounds_wgs84: self
                .bounds_wgs84
                .or_else(|| self.catalog.bounds_wgs84())
                .unwrap_or([
                    -180.0,
                    -cogzilla_proj::WEB_MERCATOR_MAX_LAT,
                    180.0,
                    cogzilla_proj::WEB_MERCATOR_MAX_LAT,
                ]),
            minzoom: self.catalog.minzoom(),
            maxzoom: self.catalog.maxzoom(),
            width: 0,
            height: 0,
            band_count: self
                .expression
                .split(';')
                .filter(|s| !s.trim().is_empty())
                .count()
                .max(1) as u16,
            sample_type: SampleType::Float32,
            nodata: None,
            band_descriptions: Vec::new(),
            crs: None,
        }
    }

    fn try_info(&self) -> Result<DatasetInfo, TilerError> {
        let Some(bounds_wgs84) = self.bounds_wgs84.or_else(|| self.catalog.bounds_wgs84()) else {
            return Err(TilerError::BadRequest(
                "mosaic catalog has no declared bounds; WGS84 bounds are unavailable".into(),
            ));
        };
        if !bounds_wgs84.iter().all(|v| v.is_finite()) || bounds_wgs84[1] >= bounds_wgs84[3] {
            return Err(TilerError::BadRequest(
                "mosaic catalog has non-finite or empty WGS84 bounds".into(),
            ));
        }
        Ok(DatasetInfo {
            bounds_wgs84,
            ..self.info()
        })
    }

    fn read(
        &self,
        geobox: &GeoBox,
        opts: &ReadOpts,
    ) -> impl std::future::Future<Output = Result<RasterBuffer, TilerError>> + cogzilla_io::MaybeSend
    {
        let geobox = geobox.clone();
        let opts = opts.clone();
        async move {
            let n_px = (geobox.width as usize) * (geobox.height as usize);
            let window_read_opts = ReadOpts {
                bands: BandSelection::All,
                ..opts.clone()
            };

            // Acquire one outer bulk-export permit for the entire multi-window diff so concurrent
            // windows inherit it via `scope_bulk_export` rather than self-contending.
            let _diff_bulk_permit = if geobox.width.saturating_mul(geobox.height)
                > crate::context::BULK_EXPORT_PIXEL_THRESHOLD
            {
                Some(self.ctx.try_acquire_bulk_export_permit(0)?)
            } else {
                None
            };

            // Evaluate all windows concurrently over `geobox`.
            let futs = self.windows.iter().map(|win| {
                let mut q = self.base_query.clone();
                q.datetime = Some(win.datetime.clone());
                q.pixel_selection = win.pixel_selection;
                q.quality_expr = win.quality_expr.clone();
                let reader =
                    MosaicReader::new(Arc::clone(&self.ctx), Arc::clone(&self.catalog), q);
                let gb = geobox.clone();
                let ro = window_read_opts.clone();
                async move { reader.read(&gb, &ro).await }
            });
            let window_bufs = TilerContext::<S>::scope_bulk_export(try_join_all(futs)).await?;

            let mut window_bands: Vec<usize> = Vec::with_capacity(window_bufs.len());
            let mut all_planes: Vec<Vec<f32>> = Vec::new();
            for buf in &window_bufs {
                let nb = buf.bands().max(1);
                window_bands.push(nb);
                let alpha = buf.mask.to_alpha_vec(n_px);
                for b in 0..nb {
                    let mut p = buf.band_to_f32(b).unwrap_or_else(|| vec![f32::NAN; n_px]);
                    for (v, &a) in p.iter_mut().zip(alpha.iter()) {
                        if a == 0 {
                            *v = f32::NAN;
                        }
                    }
                    all_planes.push(p);
                }
            }

            let asset_names =
                (!self.base_query.assets.is_empty()).then_some(self.base_query.assets.as_slice());
            let (rewritten, _mode, _refs) =
                rewrite_temporal_window_expr(&self.expression, &window_bands, asset_names)?;

            let mut out_planes = Vec::new();
            let mut metas = Vec::new();
            let all_slices: Vec<&[f32]> = all_planes.iter().map(Vec::as_slice).collect();
            for (ei, part) in rewritten
                .split(';')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .enumerate()
            {
                let prog = ExprProgram::compile(part).map_err(TilerError::BadRequest)?;
                let p = eval_expr_on_planes(&prog, &all_slices, n_px)?;
                out_planes.push(p);
                metas.push(BandMeta {
                    name: format!("diff{}", ei + 1),
                    source_sample_type: SampleType::Float32,
                    ..Default::default()
                });
            }

            let mut alpha = vec![255u8; n_px];
            let mut all_valid = true;
            for (i, a) in alpha.iter_mut().enumerate() {
                if !out_planes.is_empty() && out_planes.iter().all(|p| !p[i].is_finite()) {
                    *a = 0;
                    all_valid = false;
                }
            }
            let refs: Vec<&[f32]> = out_planes.iter().map(Vec::as_slice).collect();
            Ok(RasterBuffer {
                geobox,
                storage: RasterStorage::ContiguousChw {
                    bands: out_planes.len(),
                    data: RasterPlanes::from_f32_planes(&refs),
                },
                mask: if all_valid {
                    RasterMask::AllValid
                } else {
                    RasterMask::AlphaU8(alpha)
                },
                band_meta: metas,
            })
        }
    }

    fn render(
        &self,
        geobox: &GeoBox,
        plan: &RenderPlan,
    ) -> impl std::future::Future<Output = Result<EncodedOutput, TilerError>> + cogzilla_io::MaybeSend
    {
        // Multi-window (`2..=4` temporal windows) mosaic change detection evaluates `t1_`..`t4_`
        // ExprVM expressions over per-window composited `f32` planes before encoding, so
        // rendering delegates through `read` -> `encode_raster_buffer` (`RenderPath::Generic`).
        let geobox = geobox.clone();
        let plan = plan.clone();
        async move { render_via_read(self, &geobox, &plan).await }
    }

    fn point(
        &self,
        lon: f64,
        lat: f64,
        opts: &PointOpts,
    ) -> impl std::future::Future<Output = Result<PointResult, TilerError>> + cogzilla_io::MaybeSend
    {
        let opts = opts.clone();
        async move {
            let eps = 1e-4;
            let geobox = GeoBox::from_bbox(
                [lon - eps, lat - eps, lon + eps, lat + eps],
                CrsModel::Geographic,
                1,
                1,
            )?;
            let read_opts = ReadOpts {
                bands: BandSelection::All,
                resample: cogzilla_kernel::ResampleMode::Nearest,
                unscale: opts.unscale,
                nodata_override: opts.nodata_override,
                return_mask: true,
                ortho: opts.ortho.clone(),
            };
            let buf = self.read(&geobox, &read_opts).await?;
            let alpha = buf.mask.to_alpha_vec(1);
            let mut values = Vec::with_capacity(buf.bands());
            let mut band_names = Vec::with_capacity(buf.bands());
            for b in 0..buf.bands() {
                let v = if alpha[0] != 0 {
                    buf.band_to_f32(b)
                        .and_then(|p| p.first().copied())
                        .filter(|x| x.is_finite())
                        .map(f64::from)
                } else {
                    None
                };
                values.push(v);
                band_names.push(format!("b{}", b + 1));
            }
            Ok(PointResult {
                coordinates: [lon, lat],
                values,
                band_names,
            })
        }
    }

    fn statistics(
        &self,
        opts: &DatasetStatsOpts,
    ) -> impl std::future::Future<Output = Result<DatasetStatistics, TilerError>> + cogzilla_io::MaybeSend
    {
        let bounds = self.info().bounds_wgs84;
        let opts = opts.clone();
        async move {
            let dim = opts.max_size.clamp(16, 1024);
            let geobox = GeoBox::from_bbox(bounds, CrsModel::Geographic, dim, dim)?;
            let read_opts = ReadOpts {
                bands: BandSelection::All,
                unscale: opts.unscale,
                nodata_override: opts.nodata_override,
                ortho: opts.ortho.clone(),
                ..Default::default()
            };
            let buf = self.read(&geobox, &read_opts).await?;
            Ok(raster_buffer_to_statistics(&buf, &opts.stats))
        }
    }
}

/// Encode a composited [`RasterBuffer`] (from non-`First` pixel-selection folds) honoring
/// `SingleBand`, `ExprVm`, `Rgb`, `ExprRgb`, `Spectral`, `SarRgb`, `LuptonRgb`, `Terrain`,
/// `MultiBand`/`ExprMulti` (raw/npy/GeoTIFF only), `custom_colormap`, `color_formula`, and
/// JPEG quality.
/// Report a failed asset open as the asset's fetch error, as the other mosaic paths do.
fn open_error(href: &str, err: TilerError) -> TilerError {
    match err {
        TilerError::Io(io) => crate::error::asset_fetch_error(href, io),
        other => other,
    }
}

fn encode_mosaic_composited_buffer(
    buf: &RasterBuffer,
    plan: &RenderPlan,
    product: crate::output::product::ValidatedProduct,
) -> Result<EncodedOutput, TilerError> {
    let w = buf.width();
    let h = buf.height();
    let n = buf.pixels();
    let c = buf.bands().max(1);
    let owned_planes: Vec<Vec<f32>>;
    let plane_slices: Vec<&[f32]> = if let RasterStorage::ContiguousChw {
        bands,
        data: RasterPlanes::F32(slab),
    } = &buf.storage
        && *bands >= c
        && slab.len() >= c * n
    {
        let s = slab.as_slice();
        (0..c).map(|b| &s[b * n..(b + 1) * n]).collect()
    } else {
        let mut ps = Vec::with_capacity(c);
        for b in 0..c {
            let p = buf
                .band_to_f32(b)
                .ok_or_else(|| TilerError::BadRequest(format!("missing band plane {b}")))?;
            ps.push(p);
        }
        owned_planes = ps;
        owned_planes.iter().map(Vec::as_slice).collect()
    };
    let planes = &plane_slices;
    let owned_alpha: Vec<u8>;
    let alpha_slice: Option<&[u8]> = match &buf.mask {
        RasterMask::AllValid => None,
        RasterMask::AlphaU8(a) if a.len() == n => Some(a.as_slice()),
        _ => {
            owned_alpha = buf.mask.to_alpha_vec(n);
            Some(owned_alpha.as_slice())
        }
    };
    let alpha_at = |i: usize| alpha_slice.map_or(255u8, |a| a[i]);

    // Derive styled f32 output planes for `Spectral`, `SarRgb`, `LuptonRgb`, `Terrain` when
    // writing raw/npy/GeoTIFF outputs or styled RGBA outputs that consume them.
    let derived_raw_planes: Option<Vec<Vec<f32>>> = match &plan.style {
        RenderStyle::Spectral { expr, .. } => {
            let nb = expr.required_bands().min(planes.len());
            let mut out = vec![f32::NAN; n];
            let mut vals = [0.0f32; 4];
            for i in 0..n {
                if alpha_at(i) == 0 {
                    continue;
                }
                let mut ok = true;
                for j in 0..nb {
                    let v = planes[j][i];
                    if !v.is_finite() {
                        ok = false;
                        break;
                    }
                    vals[j] = v;
                }
                if ok {
                    out[i] = expr.eval_slice(&vals[..nb]);
                }
            }
            Some(vec![out])
        }
        RenderStyle::SarRgb { .. } if planes.len() >= 2 => {
            let mut r = vec![f32::NAN; n];
            let mut g = vec![f32::NAN; n];
            let mut b = vec![f32::NAN; n];
            for i in 0..n {
                if alpha_at(i) == 0 {
                    continue;
                }
                let vv = cogzilla_kernel::fast_db_from_power(planes[0][i]);
                let vh = cogzilla_kernel::fast_db_from_power(planes[1][i]);
                if vv.is_finite() && vh.is_finite() {
                    r[i] = vv;
                    g[i] = vh;
                    b[i] = vv - vh;
                }
            }
            Some(vec![r, g, b])
        }
        RenderStyle::LuptonRgb { params, .. } if planes.len() >= 3 => {
            let mut r = vec![f32::NAN; n];
            let mut g = vec![f32::NAN; n];
            let mut b = vec![f32::NAN; n];
            for i in 0..n {
                if alpha_at(i) == 0 {
                    continue;
                }
                let (rv, gv, bv) = (planes[0][i], planes[1][i], planes[2][i]);
                if rv.is_finite() || gv.is_finite() || bv.is_finite() {
                    let [ro, go, bo] = cogzilla_kernel::lupton_rgb_f32(
                        if rv.is_finite() { rv } else { 0.0 },
                        if gv.is_finite() { gv } else { 0.0 },
                        if bv.is_finite() { bv } else { 0.0 },
                        params,
                    );
                    r[i] = ro;
                    g[i] = go;
                    b[i] = bo;
                }
            }
            Some(vec![r, g, b])
        }
        RenderStyle::Terrain { algorithm, .. }
            if matches!(
                product,
                crate::output::product::ValidatedProduct::GeoTiff(_)
                    | crate::output::product::ValidatedProduct::Numeric(_)
            ) =>
        {
            let missing = cogzilla_kernel::terrain_missing_planes(*algorithm);
            let mut r = Vec::with_capacity(n);
            let mut g = Vec::with_capacity(n);
            let mut b = Vec::with_capacity(n);
            for (i, &v) in planes[0].iter().enumerate() {
                let [rv, gv, bv] =
                    cogzilla_kernel::terrain_sample_f32(*algorithm, v, alpha_at(i), missing);
                r.push(rv);
                g.push(gv);
                b.push(bv);
            }
            Some(vec![r, g, b])
        }
        _ => None,
    };
    let raw_planes: Vec<&[f32]> = match derived_raw_planes.as_ref() {
        Some(v) => v.iter().map(Vec::as_slice).collect(),
        None => planes.clone(),
    };

    use crate::output::product::ValidatedProduct;
    match product {
        #[cfg(target_arch = "wasm32")]
        ValidatedProduct::GeoTiff(_) => {
            return Err(TilerError::NotImplemented(
                "GeoTIFF output encoding is not enabled on wasm32".into(),
            ));
        }
        #[cfg(not(target_arch = "wasm32"))]
        ValidatedProduct::GeoTiff(gt_opts) => {
            let epsg = geobox_geotiff_epsg(&buf.geobox)?;
            let nodata_str = buf
                .band_meta
                .first()
                .and_then(|m| m.nodata)
                .map(|nd| if nd.is_nan() { "nan".to_string() } else { nd.to_string() });
            let data_bands = u16::try_from(raw_planes.len()).map_err(|_| {
                TilerError::BadRequest(format!("too many bands for GeoTIFF: {}", raw_planes.len()))
            })?;
            let total_bands = data_bands
                .checked_add(u16::from(plan.return_mask))
                .ok_or_else(|| {
                    TilerError::BadRequest(format!(
                        "too many bands for GeoTIFF: {}",
                        raw_planes.len()
                    ))
                })?;
            let extra: Vec<u16> = (1..total_bands)
                .map(|b| if plan.return_mask && b + 1 == total_bands { 2 } else { 0 })
                .collect();
            let a = buf.geobox.affine;
            let affine = [a.a, a.b, a.c, a.d, a.e, a.f];
            let spec = cogzilla_tiff::geotiff::GeoTiffSpec {
                width: w as u32,
                height: h as u32,
                bands: total_bands,
                sample: cogzilla_tiff::geotiff::GeoTiffSample::F32,
                sample_format_tag: true,
                layout: cogzilla_tiff::geotiff::GeoTiffLayout::Planar,
                photometric: cogzilla_tiff::geotiff::GeoTiffPhotometric::MinIsBlack,
                extra_samples: &extra,
                nodata: nodata_str.as_deref(),
                bbox: buf.geobox.bounds(),
                epsg,
            };
            let bytes = cogzilla_tiff::geotiff::try_write_geotiff_affine_with_options(
                &spec,
                affine,
                gt_opts,
                |out| {
                    for p in &raw_planes {
                        for &v in p.iter().take(n) {
                            out.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                    if plan.return_mask {
                        for i in 0..n {
                            let m: f32 = if alpha_at(i) != 0 { 255.0 } else { 0.0 };
                            out.extend_from_slice(&m.to_le_bytes());
                        }
                    }
                },
            )
            .map_err(|e| TilerError::BadRequest(e.to_string()))?;
            return Ok(EncodedOutput {
                bytes,
                content_type: "image/tiff; application=geotiff",
                path: RenderPath::Generic,
            });
        }
        ValidatedProduct::Numeric(fmt) => {
            let bytes = match fmt {
                OutputFormat::Npy => {
                    let mut vals = Vec::with_capacity(raw_planes.len() * n);
                    for p in &raw_planes {
                        vals.extend_from_slice(p);
                    }
                    crate::encode::encode_raw_f32_or_npy(
                        &vals,
                        raw_planes.len(),
                        w as u32,
                        h as u32,
                        true,
                        plan.return_mask,
                    )
                }
                OutputFormat::NpyF64 => {
                    let mut vals = Vec::with_capacity(raw_planes.len() * n);
                    for p in &raw_planes {
                        vals.extend(p.iter().map(|&v| f64::from(v)));
                    }
                    cogzilla_kernel::encode_npy_typed_f64(
                        &vals,
                        raw_planes.len(),
                        h,
                        w,
                        SampleType::Float64,
                        None,
                        plan.return_mask,
                    )
                }
                OutputFormat::RawF32 => {
                    let mut out = Vec::with_capacity(raw_planes.len() * n * 4);
                    for p in &raw_planes {
                        for &v in *p {
                            out.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                    bytes::Bytes::from(out)
                }
                OutputFormat::RawF64 => {
                    let mut out = Vec::with_capacity(raw_planes.len() * n * 8);
                    for p in &raw_planes {
                        for &v in *p {
                            out.extend_from_slice(&f64::from(v).to_le_bytes());
                        }
                    }
                    bytes::Bytes::from(out)
                }
                _ => unreachable!("ValidatedProduct::Numeric only wraps RawF32/RawF64/Npy/NpyF64"),
            };
            return Ok(EncodedOutput {
                bytes,
                content_type: raster_content_type(fmt),
                path: RenderPath::Generic,
            });
        }
        ValidatedProduct::VectorGeoJson | ValidatedProduct::VectorMvt => unreachable!(),
        ValidatedProduct::AutoVisual | ValidatedProduct::Visual(_) => {}
    }

    let mut rgba = vec![0u8; n * 4];
    let mut apply_rgba_color_formula = false;
    match &plan.style {
        RenderStyle::SingleBand { rescale, colormap, .. }
        | RenderStyle::ExprVm { rescale, colormap, .. }
        | RenderStyle::Spectral { rescale, colormap, .. } => {
            let plane = if matches!(plan.style, RenderStyle::Spectral { .. }) {
                raw_planes[0]
            } else {
                planes[0]
            };
            let colorizer = cogzilla_kernel::ScalarColorizer::new(
                *rescale,
                *colormap,
                plan.custom_colormap.as_ref(),
                plan.color_formula.as_ref(),
            );
            for (i, dst) in rgba.chunks_exact_mut(4).enumerate() {
                let a = alpha_at(i);
                let v = plane[i];
                if a != 0 && v.is_finite() {
                    let mut px = colorizer.rgba(v);
                    px[3] = ((u16::from(px[3]) * u16::from(a)) / 255) as u8;
                    dst.copy_from_slice(&px);
                }
            }
        }
        RenderStyle::Rgb {
            rescale_min,
            rescale_max,
            ..
        }
        | RenderStyle::ExprRgb {
            rescale_min,
            rescale_max,
            ..
        } if planes.len() >= 3 => {
            apply_rgba_color_formula = true;
            let inv = [
                255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[0], rescale_max[0]),
                255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[1], rescale_max[1]),
                255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[2], rescale_max[2]),
            ];
            let (p0, p1, p2) = (planes[0], planes[1], planes[2]);
            let (r0, g0, b0) = (rescale_min[0], rescale_min[1], rescale_min[2]);
            let (ir, ig, ib) = (inv[0], inv[1], inv[2]);
            for i in 0..n {
                let a = alpha_at(i);
                if a == 0 {
                    continue;
                }
                let (vr, vg, vb) = (p0[i], p1[i], p2[i]);
                let dst = &mut rgba[i * 4..i * 4 + 4];
                dst[0] = if vr.is_finite() { ((vr - r0) * ir).clamp(0.0, 255.0) as u8 } else { 0 };
                dst[1] = if vg.is_finite() { ((vg - g0) * ig).clamp(0.0, 255.0) as u8 } else { 0 };
                dst[2] = if vb.is_finite() { ((vb - b0) * ib).clamp(0.0, 255.0) as u8 } else { 0 };
                dst[3] = a;
            }
        }
        RenderStyle::SarRgb {
            rescale_min,
            rescale_max,
            ..
        } if raw_planes.len() >= 3 => {
            apply_rgba_color_formula = true;
            let inv = [
                255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[0], rescale_max[0]),
                255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[1], rescale_max[1]),
                255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[2], rescale_max[2]),
            ];
            for i in 0..n {
                let a = alpha_at(i);
                if a == 0 {
                    continue;
                }
                let (vv, vh, diff) = (raw_planes[0][i], raw_planes[1][i], raw_planes[2][i]);
                if vv.is_finite() && vh.is_finite() {
                    rgba[i * 4] = ((vv - rescale_min[0]) * inv[0]).clamp(0.0, 255.0) as u8;
                    rgba[i * 4 + 1] = ((vh - rescale_min[1]) * inv[1]).clamp(0.0, 255.0) as u8;
                    rgba[i * 4 + 2] = ((diff - rescale_min[2]) * inv[2]).clamp(0.0, 255.0) as u8;
                    rgba[i * 4 + 3] = a;
                }
            }
        }
        RenderStyle::LuptonRgb { params, .. } if planes.len() >= 3 => {
            apply_rgba_color_formula = true;
            for i in 0..n {
                let a = alpha_at(i);
                if a == 0 {
                    continue;
                }
                let (r, g, b) = (planes[0][i], planes[1][i], planes[2][i]);
                if r.is_finite() || g.is_finite() || b.is_finite() {
                    let [ru, gu, bu] = cogzilla_kernel::lupton_rgb_u8(
                        if r.is_finite() { r } else { 0.0 },
                        if g.is_finite() { g } else { 0.0 },
                        if b.is_finite() { b } else { 0.0 },
                        params,
                    );
                    rgba[i * 4..i * 4 + 4].copy_from_slice(&[ru, gu, bu, a]);
                }
            }
        }
        RenderStyle::Terrain { algorithm, .. } => {
            apply_rgba_color_formula = true;
            // Pass `[0; 4]` as missing so `color_formula` runs before `encode_mosaic_rgba_format`
            // fills clear pixels with `terrain_nodata_fill` (avoiding formula mutation of packed
            // nodata heights).
            cogzilla_kernel::write_terrain_plane_rgba(
                &mut rgba,
                planes[0],
                alpha_slice,
                *algorithm,
                [0; 4],
            );
        }
        RenderStyle::MultiBand { .. } | RenderStyle::ExprMulti { .. } => {
            return Err(TilerError::BadRequest(
                "multi-band output is only supported for GeoTIFF, Npy, or RawF32 formats".into(),
            ));
        }
        other => {
            return Err(TilerError::NotImplemented(format!(
                "MosaicReader composited render does not support style {}",
                other.variant_name()
            )));
        }
    }

    if apply_rgba_color_formula && let Some(cf) = plan.color_formula.as_ref() {
        cf.apply_buffer_in_place(&mut rgba, 4);
    }

    let (bytes, content_type) =
        encode_mosaic_rgba_format(&plan.style, w, h, &rgba, &plan.format, plan.return_mask);
    Ok(EncodedOutput {
        bytes,
        content_type,
        path: RenderPath::Generic,
    })
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use cogzilla_catalog::{InMemoryCatalog, MosaicJsonCatalog, SceneEntry};
    use cogzilla_io::MemoryByteStore;
    use cogzilla_kernel::ColormapName;
    use cogzilla_tiff::fixture::GeoTiffBuilder;
    use cogzilla_tiff::geotiff::{GeoTiffLayout, GeoTiffSample};

    #[test]
    fn mosaic_reader_info_derives_bounds_and_zoom_from_catalog() {
        let store = MemoryByteStore::new();
        let ctx = Arc::new(TilerContext::new(store, 8 * 1024 * 1024));

        // 1. InMemoryCatalog exposes union WGS84 bounds — MosaicReader::info() must use them.
        let cat = Arc::new(InMemoryCatalog::new(vec![SceneEntry {
            uri: "mem://a.tif".into(),
            bbox_3857: wgs84_bbox_to_3857([-122.5, 37.5, -122.0, 38.0]),
            priority: 1,
        }]));
        let reader = MosaicReader::new(Arc::clone(&ctx), Arc::clone(&cat), MosaicQuery::default());
        let info = reader.info();
        assert!((info.bounds_wgs84[0] - (-122.5)).abs() < 1e-5);
        assert!((info.bounds_wgs84[1] - 37.5).abs() < 1e-5);
        assert!((info.bounds_wgs84[2] - (-122.0)).abs() < 1e-5);
        assert!((info.bounds_wgs84[3] - 38.0).abs() < 1e-5);

        // 2. Explicit with_bounds_wgs84 still overrides catalog bounds.
        let overridden = reader.with_bounds_wgs84([-10.0, 10.0, 10.0, 20.0]);
        assert_eq!(overridden.info().bounds_wgs84, [-10.0, 10.0, 10.0, 20.0]);

        // 3. MosaicJsonCatalog propagates bounds and zoom range.
        let mj = Arc::new(
            MosaicJsonCatalog::from_json_str(
                r#"{"mosaicjson":"0.0.3","minzoom":8,"maxzoom":14,"bounds":[-123.0,37.0,-122.0,38.0],"tiles":{"02301020":["mem://a.tif"]}}"#,
            )
            .unwrap(),
        );
        let mj_reader = MosaicReader::new(Arc::clone(&ctx), mj, MosaicQuery::default());
        let mj_info = mj_reader.info();
        assert_eq!(mj_info.bounds_wgs84, [-123.0, 37.0, -122.0, 38.0]);
        assert_eq!(mj_info.minzoom, 8);
        assert_eq!(mj_info.maxzoom, 14);

        // 4. Empty catalog with no bounds falls back to WebMercator world bounds in `info()`,
        //    but `try_info()` returns an explicit error instead of fabricating world bounds.
        let empty = Arc::new(InMemoryCatalog::new(vec![]));
        let empty_reader = MosaicReader::new(ctx, empty, MosaicQuery::default());
        let empty_info = empty_reader.info();
        assert_eq!(empty_info.bounds_wgs84[0], -180.0);
        assert_eq!(empty_info.bounds_wgs84[2], 180.0);
        assert!(
            matches!(empty_reader.try_info(), Err(TilerError::BadRequest(_))),
            "expected BadRequest when mosaic catalog has no declared bounds"
        );
        let bounded_empty = empty_reader.with_bounds_wgs84([-10.0, 10.0, 10.0, 20.0]);
        assert_eq!(
            bounded_empty.try_info().expect("explicit bounds").bounds_wgs84,
            [-10.0, 10.0, 10.0, 20.0]
        );
    }

    fn make_nodata_wgs84_cog_bytes(
        w: u32,
        h: u32,
        bands: u16,
        bounds: [f64; 4],
        nodata: f32,
    ) -> Vec<u8> {
        GeoTiffBuilder::new(w, h)
            .bounds(bounds)
            .nodata(Some(f64::from(nodata)))
            .build_raw(bands, GeoTiffSample::F32, GeoTiffLayout::Chunky, |buf| {
                for y in 0..h {
                    for x in 0..w {
                        for b in 0..bands {
                            // Top-left quadrant is nodata (25% of pixels).
                            let v = if x < w / 2 && y < h / 2 {
                                nodata
                            } else {
                                (x as f32) * 2.0 + (y as f32) * 3.0 + (b as f32) * 10.0 + 20.0
                            };
                            buf.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                }
            })
    }

    #[tokio::test]
    async fn reader_parity_statistics_nodata_percentiles_and_render_styles() {
        use cogzilla_kernel::{CustomColormap, DemAlgorithm, ResampleMode};
        use cogzilla_zonal::StatCount;

        use crate::plan::{ContourExtractSpec, VectorExtractMode};
        use crate::stac::StacReader;

        let bounds = [-10.0, 40.0, -9.0, 41.0];
        let bbox_3857 = wgs84_bbox_to_3857(bounds);
        let store = MemoryByteStore::new();
        let cog_1b = make_nodata_wgs84_cog_bytes(32, 32, 1, bounds, -9999.0);
        let cog_3b = make_nodata_wgs84_cog_bytes(16, 16, 3, bounds, -9999.0);
        store.insert("mem://parity/b1.tif", cog_1b);
        store.insert("mem://parity/rgb.tif", cog_3b);
        store.insert(
            "mem://parity/item.json",
            serde_json::json!({
                "type": "Feature",
                "id": "parity-item",
                "bbox": bounds,
                "assets": {
                    "data": { "href": "./b1.tif", "type": "image/tiff; application=geotiff" },
                    "visual": { "href": "./rgb.tif", "type": "image/tiff; application=geotiff" }
                }
            })
            .to_string()
            .into_bytes(),
        );

        let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
        let cog_reader = CogReader::open(Arc::clone(&ctx), "mem://parity/b1.tif")
            .await
            .unwrap();
        let stac_reader = StacReader::open(
            Arc::clone(&ctx),
            "mem://parity/item.json",
            &["data".into()],
            None,
            None,
        )
        .await
        .unwrap();
        let catalog = Arc::new(InMemoryCatalog::new(vec![SceneEntry {
            uri: "mem://parity/b1.tif".into(),
            bbox_3857,
            priority: 1,
        }]));
        let mosaic_first = MosaicReader::new(
            Arc::clone(&ctx),
            Arc::clone(&catalog),
            MosaicQuery::default(),
        );
        let mosaic_median = MosaicReader::new(
            Arc::clone(&ctx),
            Arc::clone(&catalog),
            MosaicQuery {
                pixel_selection: Selection::Median,
                ..Default::default()
            },
        );

        // 1. Statistics parity: valid_percent < 100.0, masked_pixels > 0, non-empty percentiles.
        let stats_opts = DatasetStatsOpts::default();
        let cog_stats = cog_reader.statistics(&stats_opts).await.unwrap();
        let stac_stats = stac_reader.statistics(&stats_opts).await.unwrap();
        let mosaic_stats = mosaic_first.statistics(&stats_opts).await.unwrap();

        let cb = cog_stats.bands.get("b1").unwrap();
        let sb = stac_stats.bands.get("data").unwrap();
        let mb = mosaic_stats.bands.get("b1").unwrap();

        for (label, b) in [("CogReader", cb), ("StacReader", sb), ("MosaicReader", mb)] {
            assert!(
                b.valid_percent > 60.0 && b.valid_percent < 85.0,
                "{label}: expected ~75% valid_percent, got {}",
                b.valid_percent
            );
            let StatCount::Int(masked) = b.masked_pixels else {
                panic!("{label}: expected integer masked_pixels");
            };
            assert!(masked > 0, "{label}: expected masked_pixels > 0, got 0");
            assert!(
                !b.percentiles.is_empty(),
                "{label}: expected non-empty percentiles"
            );
        }
        assert!(
            (cb.valid_percent - sb.valid_percent).abs() < 1e-6,
            "StacReader valid_percent should match CogReader"
        );
        assert!(
            (cb.valid_percent - mb.valid_percent).abs() < 2.0,
            "MosaicReader valid_percent ({}) should closely match CogReader ({})",
            mb.valid_percent,
            cb.valid_percent
        );

        // 2. StacReader::statistics must not drop bands > 1 of multi-band assets.
        let stac_3b = StacReader::open(
            Arc::clone(&ctx),
            "mem://parity/item.json",
            &["visual".into()],
            None,
            None,
        )
        .await
        .unwrap();
        let stac_3b_stats = stac_3b.statistics(&stats_opts).await.unwrap();
        assert_eq!(
            stac_3b_stats.bands.len(),
            3,
            "StacReader::statistics must preserve all 3 bands of multi-band asset"
        );
        assert!(stac_3b_stats.bands.contains_key("visual_b1"));
        assert!(stac_3b_stats.bands.contains_key("visual_b2"));
        assert!(stac_3b_stats.bands.contains_key("visual_b3"));

        // 3. StacReader::open(..., Some(nodata)) must apply the nodata override.
        // Value at (x=16, y=0) is 16*2 + 0*3 + 20 = 52.0; overriding nodata to 52.0
        // makes the original -9999.0 pixels valid data and masks pixels equal to 52.0.
        let stac_nd = StacReader::open(
            Arc::clone(&ctx),
            "mem://parity/item.json",
            &["data".into()],
            None,
            Some(52.0),
        )
        .await
        .unwrap();
        let stac_nd_stats = stac_nd.statistics(&stats_opts).await.unwrap();
        let nd_b = stac_nd_stats.bands.get("data").unwrap();
        assert!(
            nd_b.valid_percent > 90.0 && nd_b.valid_percent < 100.0,
            "nodata override 52.0 should unmask -9999 and mask 52.0 pixels, got valid_percent={}",
            nd_b.valid_percent
        );

        // 4. Render parity with custom_colormap (must NOT fall back to greyscale!).
        let geobox = GeoBox::from_bbox(bounds, CrsModel::Geographic, 16, 16).unwrap();
        let mut lut = [[0u8; 4]; 256];
        for (i, px) in lut.iter_mut().enumerate() {
            *px = [240, 10, (255 - i) as u8, 255];
        }
        let custom_cmap = CustomColormap::from_rgba_palette(&lut);
        let mut cmap_plan = RenderPlan::new(
            RenderStyle::SingleBand {
                band_1based: 1,
                rescale: (0.0, 200.0),
                colormap: ColormapName::Grayscale,
            },
            TilerOutputFormat::Raster(OutputFormat::RawRgba),
        );
        cmap_plan.resample = ResampleMode::Nearest;
        cmap_plan.custom_colormap = Some(custom_cmap);

        let cog_rgba = cog_reader.render(&geobox, &cmap_plan).await.unwrap();
        let stac_rgba = stac_reader.render(&geobox, &cmap_plan).await.unwrap();
        let mos_first_rgba = mosaic_first.render(&geobox, &cmap_plan).await.unwrap();
        let mos_med_rgba = mosaic_median.render(&geobox, &cmap_plan).await.unwrap();

        for (label, out) in [
            ("CogReader", &cog_rgba),
            ("StacReader", &stac_rgba),
            ("MosaicReader(First)", &mos_first_rgba),
            ("MosaicReader(Median)", &mos_med_rgba),
        ] {
            // Bottom-right pixel (15, 15) is valid data -> must have R=240, G=10 (not greyscale!).
            let off = (15 * 16 + 15) * 4;
            assert_eq!(out.bytes[off], 240, "{label}: custom_colormap R channel ignored");
            assert_eq!(out.bytes[off + 1], 10, "{label}: custom_colormap G channel ignored");
            assert_eq!(out.bytes[off + 3], 255, "{label}: valid pixel alpha should be 255");
            // Top-left pixel (0, 0) is nodata -> alpha must be 0.
            assert_eq!(out.bytes[3], 0, "{label}: nodata pixel alpha should be 0");
        }
        assert_eq!(cog_rgba.bytes, stac_rgba.bytes);
        assert_eq!(cog_rgba.bytes, mos_first_rgba.bytes);

        // 5. Non-greyscale styles (Dem, Terrain) work on MosaicReader(First), and unsupported
        //    styles on MosaicReader(Median) return NotImplemented instead of silent greyscale.
        let dem_plan = RenderPlan::new(
            RenderStyle::Dem {
                band_1based: 1,
                algorithm: DemAlgorithm::Hillshade {
                    azimuth_deg: 315.0,
                    altitude_deg: 45.0,
                    z_factor: 1.0,
                },
                rescale: (0.0, 255.0),
                colormap: ColormapName::Grayscale,
                math: None,
            },
            TilerOutputFormat::Raster(OutputFormat::Png),
        );
        let mos_dem = mosaic_first.render(&geobox, &dem_plan).await.unwrap();
        assert_eq!(&mos_dem.bytes[..4], b"\x89PNG");
        let med_dem_err = mosaic_median.render(&geobox, &dem_plan).await;
        assert!(
            matches!(med_dem_err, Err(TilerError::NotImplemented(_))),
            "MosaicReader(Median) must return NotImplemented for Dem, got {med_dem_err:?}"
        );

        let terrain_plan = RenderPlan::new(
            RenderStyle::Terrain {
                band_1based: 1,
                algorithm: DemAlgorithm::Terrarium { nodata_height: None },
                math: None,
            },
            TilerOutputFormat::Raster(OutputFormat::RawRgba),
        );
        let cog_terr = cog_reader.render(&geobox, &terrain_plan).await.unwrap();
        let mos_terr = mosaic_first.render(&geobox, &terrain_plan).await.unwrap();
        assert_eq!(cog_terr.bytes, mos_terr.bytes);

        // 6. Vector extraction with corner_lattice=true succeeds across all 3 readers.
        let vec_plan = RenderPlan::new(
            RenderStyle::Vector {
                band_1based: 1,
                math: None,
                mode: VectorExtractMode::Contours,
                spec: ContourExtractSpec {
                    increment: 20.0,
                    minz: Some(20.0),
                    maxz: Some(140.0),
                    max_levels: 16,
                },
                mvt_extent: 4096,
                mvt_buffer: 64,
                corner_lattice: true,
            },
            TilerOutputFormat::GeoJson,
        );
        let cog_vec = cog_reader.render(&geobox, &vec_plan).await.unwrap();
        let stac_vec = stac_reader.render(&geobox, &vec_plan).await.unwrap();
        let mos_vec = mosaic_first.render(&geobox, &vec_plan).await.unwrap();
        assert!(!cog_vec.bytes.is_empty());
        assert_eq!(cog_vec.bytes, stac_vec.bytes);
        assert_eq!(cog_vec.bytes, mos_vec.bytes);
    }

    #[tokio::test]
    async fn mosaic_point_assets_obeys_tolerate_asset_failure_and_distinguishes_out_of_footprint_1701()
    {
        let bounds = [-10.0, 40.0, -9.0, 41.0];
        let bbox_3857 = wgs84_bbox_to_3857(bounds);
        let store = MemoryByteStore::new();
        let good_cog = make_nodata_wgs84_cog_bytes(16, 16, 1, bounds, -9999.0);
        store.insert("mem://pt_policy/good.tif", good_cog);
        // Overlapping scene with a non-existent/unreadable asset URI ("mem://pt_policy/missing.tif")
        // ranked ahead of the valid scene.
        let cat_with_bad = Arc::new(InMemoryCatalog::new(vec![
            SceneEntry {
                uri: "mem://pt_policy/missing.tif".into(),
                bbox_3857,
                priority: 2,
            },
            SceneEntry {
                uri: "mem://pt_policy/good.tif".into(),
                bbox_3857,
                priority: 1,
            },
        ]));

        let ctx = Arc::new(TilerContext::new(store.clone(), 8 * 1024 * 1024));
        let (lon, lat) = (-9.25, 40.25);
        let [mx, my, _, _] = wgs84_bbox_to_3857([lon, lat, lon, lat]);

        // Strict mode (`tolerate_asset_failure = false`): unreadable overlapping asset must error.
        let strict_reader = MosaicReader::new(
            Arc::clone(&ctx),
            Arc::clone(&cat_with_bad),
            MosaicQuery {
                tolerate_asset_failure: false,
                ..Default::default()
            },
        );
        let strict_err = strict_reader
            .point_assets(lon, lat, mx, my, &PointOpts::default())
            .await
            .expect_err("strict point_assets must surface unreadable overlapping asset error");
        assert!(
            matches!(strict_err, TilerError::BadGateway(_) | TilerError::Io(_)),
            "expected asset fetch error, got {strict_err:?}"
        );

        // Tolerant mode (`tolerate_asset_failure = true`): skips unreadable asset and returns good scene.
        let tolerant_reader = MosaicReader::new(
            Arc::clone(&ctx),
            Arc::clone(&cat_with_bad),
            MosaicQuery {
                tolerate_asset_failure: true,
                ..Default::default()
            },
        );
        let pts = tolerant_reader
            .point_assets(lon, lat, mx, my, &PointOpts::default())
            .await
            .expect("tolerant point_assets must succeed with the valid scene");
        assert_eq!(pts.len(), 1);
        assert_eq!(pts[0].name, "mem://pt_policy/good.tif");
        assert!(pts[0].values[0].is_some());

        // Ordinary out-of-footprint remains distinct from open/read failure:
        // Scene 1's catalog bbox overlaps the query point, but its actual COG raster footprint
        // is offset to [-12, 40, -11, 41]. Even in strict mode, out-of-footprint must NOT fail
        // and must fall through to the covering scene.
        let offset_cog = make_nodata_wgs84_cog_bytes(16, 16, 1, [-12.0, 40.0, -11.0, 41.0], -9999.0);
        store.insert("mem://pt_policy/offset.tif", offset_cog);
        let cat_with_oof = Arc::new(InMemoryCatalog::new(vec![
            SceneEntry {
                uri: "mem://pt_policy/offset.tif".into(),
                bbox_3857,
                priority: 2,
            },
            SceneEntry {
                uri: "mem://pt_policy/good.tif".into(),
                bbox_3857,
                priority: 1,
            },
        ]));
        let strict_oof_reader = MosaicReader::new(
            Arc::clone(&ctx),
            cat_with_oof,
            MosaicQuery {
                tolerate_asset_failure: false,
                ..Default::default()
            },
        );
        let oof_pts = strict_oof_reader
            .point_assets(lon, lat, mx, my, &PointOpts::default())
            .await
            .expect("ordinary out-of-footprint must not fail strict point_assets");
        assert_eq!(oof_pts.len(), 1);
        assert_eq!(oof_pts[0].name, "mem://pt_policy/good.tif");

        // When no scene produces a value and a candidate failed, surface the remembered failure
        // even if another candidate was out-of-footprint — in BOTH scene orders.
        for (label, scenes) in [
            (
                "failing-first + out-of-footprint-second",
                vec![
                    SceneEntry {
                        uri: "mem://pt_policy/missing.tif".into(),
                        bbox_3857,
                        priority: 2,
                    },
                    SceneEntry {
                        uri: "mem://pt_policy/offset.tif".into(),
                        bbox_3857,
                        priority: 1,
                    },
                ],
            ),
            (
                "out-of-footprint-first + failing-second",
                vec![
                    SceneEntry {
                        uri: "mem://pt_policy/offset.tif".into(),
                        bbox_3857,
                        priority: 2,
                    },
                    SceneEntry {
                        uri: "mem://pt_policy/missing.tif".into(),
                        bbox_3857,
                        priority: 1,
                    },
                ],
            ),
        ] {
            let cat = Arc::new(InMemoryCatalog::new(scenes));
            let reader = MosaicReader::new(
                Arc::clone(&ctx),
                cat,
                MosaicQuery {
                    tolerate_asset_failure: true,
                    ..Default::default()
                },
            );
            let err = reader
                .point_assets(lon, lat, mx, my, &PointOpts::default())
                .await
                .expect_err("failing + out-of-footprint must return asset error, not Ok");
            assert!(
                matches!(err, TilerError::BadGateway(_) | TilerError::Io(_)),
                "{label}: expected remembered asset error instead of NoContent, got {err:?}"
            );
        }

        // Pure out-of-footprint with no failing candidate still returns NoContent.
        let cat_only_oof = Arc::new(InMemoryCatalog::new(vec![SceneEntry {
            uri: "mem://pt_policy/offset.tif".into(),
            bbox_3857,
            priority: 1,
        }]));
        let only_oof_reader = MosaicReader::new(
            Arc::clone(&ctx),
            cat_only_oof,
            MosaicQuery {
                tolerate_asset_failure: true,
                ..Default::default()
            },
        );
        let only_oof_err = only_oof_reader
            .point_assets(lon, lat, mx, my, &PointOpts::default())
            .await
            .expect_err("pure out-of-footprint must return NoContent");
        assert!(
            matches!(only_oof_err, TilerError::NoContent),
            "expected NoContent, got {only_oof_err:?}"
        );

        // `render` agrees across methods when no scene draws (#2048): out-of-bounds is an empty
        // image, and a missing asset is an error even when tolerated.
        let wide = wgs84_bbox_to_3857([-10.0, 40.0, -7.0, 41.0]);
        let outside = GeoBox::from_bbox([-8.0, 40.2, -7.8, 40.4], CrsModel::Geographic, 8, 8).unwrap();
        let plan = RenderPlan {
            style: RenderStyle::SingleBand { band_1based: 1, rescale: (0.0, 255.0), colormap: ColormapName::Grayscale },
            format: TilerOutputFormat::Raster(OutputFormat::Png),
            return_mask: true,
            ..Default::default()
        };
        for uri in ["mem://pt_policy/good.tif", "mem://pt_policy/missing.tif"] {
            for tolerate in [false, true] {
                for method in [Selection::First, Selection::Mean, Selection::Median] {
                    let cat = Arc::new(InMemoryCatalog::new(vec![SceneEntry { uri: uri.into(), bbox_3857: wide, priority: 1 }]));
                    let query = MosaicQuery { pixel_selection: method, tolerate_asset_failure: tolerate, ..Default::default() };
                    let res = MosaicReader::new(Arc::clone(&ctx), cat, query).render(&outside, &plan).await;
                    match res {
                        Ok(_) => assert!(uri.ends_with("good.tif"), "{uri} {method:?} tolerate={tolerate}"),
                        Err(e) => assert!(
                            uri.ends_with("missing.tif") && matches!(e, TilerError::BadGateway(_)),
                            "{uri} {method:?} tolerate={tolerate}: {e:?}"
                        ),
                    }
                }
            }
        }
    }

    #[tokio::test]
    async fn mosaic_reader_mixed_int_float_scene_order_does_not_truncate() {
        let bounds = [-10.0, 40.0, -9.0, 41.0];
        let bbox_3857 = wgs84_bbox_to_3857(bounds);
        let store = MemoryByteStore::new();

        // Scene A: UInt16 constant value 1
        let u16_cog = GeoTiffBuilder::new(8, 8)
            .bounds(bounds)
            .build_raw(1, GeoTiffSample::U16, GeoTiffLayout::Chunky, |buf| {
                for _ in 0..64 {
                    buf.extend_from_slice(&1u16.to_le_bytes());
                }
            });

        // Scene B: Float32 constant value 2.5
        let f32_cog = GeoTiffBuilder::new(8, 8)
            .bounds(bounds)
            .build_f32_const(&[2.5]);

        store.insert("mem://mixed/int.tif", u16_cog);
        store.insert("mem://mixed/float.tif", f32_cog);
        let ctx = Arc::new(TilerContext::new(store, 0));
        let geobox = GeoBox::from_bbox(bounds, CrsModel::Geographic, 8, 8).unwrap();

        let int_first = Arc::new(InMemoryCatalog::new(vec![
            SceneEntry { uri: "mem://mixed/int.tif".into(), bbox_3857, priority: 2 },
            SceneEntry { uri: "mem://mixed/float.tif".into(), bbox_3857, priority: 1 },
        ]));
        let float_first = Arc::new(InMemoryCatalog::new(vec![
            SceneEntry { uri: "mem://mixed/float.tif".into(), bbox_3857, priority: 2 },
            SceneEntry { uri: "mem://mixed/int.tif".into(), bbox_3857, priority: 1 },
        ]));

        let query = MosaicQuery {
            pixel_selection: Selection::Mean,
            ..Default::default()
        };
        let buf_int_first = MosaicReader::new(Arc::clone(&ctx), int_first, query.clone())
            .read(&geobox, &ReadOpts::default())
            .await
            .expect("int-first read");
        let buf_float_first = MosaicReader::new(Arc::clone(&ctx), float_first, query)
            .read(&geobox, &ReadOpts::default())
            .await
            .expect("float-first read");

        let vals_int_first = buf_int_first.band_to_f32(0).expect("band 0");
        let vals_float_first = buf_float_first.band_to_f32(0).expect("band 0");
        assert_eq!(vals_int_first.len(), 64);
        for (&a, &b) in vals_int_first.iter().zip(vals_float_first.iter()) {
            assert!(
                (a - 1.75).abs() < 1e-5,
                "int-first mean must not truncate to integer: got {a}, expected 1.75"
            );
            assert!(
                (a - b).abs() < 1e-5,
                "scene order changed mean output: int-first={a} vs float-first={b}"
            );
        }
    }

    #[tokio::test]
    async fn rectangular_two_band_mosaic_raw_f64_returns_exact_96_bytes_and_chw_values() {
        let store = MemoryByteStore::new();
        let bounds = [0.0, 0.0, 3.0, 2.0];
        let bbox_3857 = wgs84_bbox_to_3857(bounds);

        // 2 bands × 2 rows × 3 cols = 12 samples = 96 bytes as RawF64.
        let band1: [f64; 6] = [10.0, 11.0, 12.0, 13.0, 14.0, 15.0];
        let band2: [f64; 6] = [20.5, 21.5, 22.5, 23.5, 24.5, 25.5];
        let cog_bytes = GeoTiffBuilder::new(3, 2)
            .bounds(bounds)
            .build_f64_planes(&[band1.to_vec(), band2.to_vec()]);

        store.insert("mem://rect/two_band.tif", cog_bytes);
        let ctx = Arc::new(TilerContext::new(store, 0));
        let catalog = Arc::new(InMemoryCatalog::new(vec![SceneEntry {
            uri: "mem://rect/two_band.tif".into(),
            bbox_3857,
            priority: 1,
        }]));
        let mosaic = MosaicReader::new(ctx, catalog, MosaicQuery::default());
        let geobox = GeoBox::from_bbox(bounds, CrsModel::Geographic, 3, 2).unwrap();
        let plan = RenderPlan::new(
            RenderStyle::MultiBand {
                bands_1based: vec![1, 2],
            },
            TilerOutputFormat::Raster(OutputFormat::RawF64),
        );
        let out = mosaic.render(&geobox, &plan).await.expect("mosaic raw_f64");
        assert_eq!(out.bytes.len(), 96, "expected 2*2*3*8 = 96 bytes");
        let decoded: Vec<f64> = out
            .bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| f64::from_le_bytes(c))
            .collect();
        let expected: Vec<f64> = band1.into_iter().chain(band2).collect();
        assert_eq!(decoded, expected);
    }

    #[tokio::test]
    async fn per_scene_where_isnan_does_not_turn_scene_nodata_into_valid_value() {
        let bounds = [-10.0, 40.0, -9.0, 41.0];
        let bbox_3857 = wgs84_bbox_to_3857(bounds);
        let store = MemoryByteStore::new();
        let make_1b = |fill: &dyn Fn(usize, usize) -> f32| {
            GeoTiffBuilder::new(8, 8)
                .bounds(bounds)
                .nodata(Some(-9999.0))
                .build_f32_fn(1, |_, x, y| fill(x as usize, y as usize))
        };
        // Scene 1: top-left 4x4 quadrant is nodata (-9999), rest is 100.
        let s1 = make_1b(&|x, y| if x < 4 && y < 4 { -9999.0 } else { 100.0 });
        // Scene 2: fully valid at 500.
        let s2 = make_1b(&|_, _| 500.0);
        store.insert("mem://nan_expr/s1.tif", s1);
        store.insert("mem://nan_expr/s2.tif", s2);

        let ctx = Arc::new(TilerContext::new(store, 0));
        let catalog = Arc::new(InMemoryCatalog::new(vec![
            SceneEntry { uri: "mem://nan_expr/s1.tif".into(), bbox_3857, priority: 2 },
            SceneEntry { uri: "mem://nan_expr/s2.tif".into(), bbox_3857, priority: 1 },
        ]));
        let geobox = GeoBox::from_bbox(bounds, CrsModel::Geographic, 8, 8).unwrap();
        let prog = cogzilla_kernel::ExprProgram::compile("where(isnan(b1), 0, b1)").unwrap();
        let opts = ReadOpts {
            bands: BandSelection::Expr(prog),
            resample: cogzilla_kernel::ResampleMode::Nearest,
            ..Default::default()
        };

        // First: top-left pixel must come from scene 2 (500), NOT scene 1's `0` fill.
        let first_reader = MosaicReader::new(
            Arc::clone(&ctx),
            Arc::clone(&catalog),
            MosaicQuery { pixel_selection: Selection::First, ..Default::default() },
        );
        let first_buf = first_reader.read(&geobox, &opts).await.unwrap();
        let first_p = first_buf.band_to_f32(0).unwrap();
        assert_eq!(first_p[0], 500.0, "First must fall through to scene 2 where scene 1 is nodata");
        assert_eq!(first_p[7 * 8 + 7], 100.0, "First keeps scene 1 where scene 1 is valid");

        // Mean: top-left pixel has only scene 2 valid -> 500 (not 250).
        let mean_reader = MosaicReader::new(
            ctx,
            catalog,
            MosaicQuery { pixel_selection: Selection::Mean, ..Default::default() },
        );
        let mean_buf = mean_reader.read(&geobox, &opts).await.unwrap();
        let mean_p = mean_buf.band_to_f32(0).unwrap();
        assert_eq!(mean_p[0], 500.0, "Mean must average only valid scenes (500, not 250)");
        assert_eq!(mean_p[7 * 8 + 7], 300.0, "Mean averages (100 + 500) / 2 = 300");

        // 2-band partial nodata: pixel (0,0) has both b1 and b2 nodata (must fall through to
        // scene 2), while pixel (1,0) has b1=nodata and b2=77 (scene 1 IS valid there, so
        // `where(isnan(b1), b2, b1)` must recover 77.0 without over-masking).
        let make_2b = |fill: &dyn Fn(usize, usize) -> (f32, f32)| {
            GeoTiffBuilder::new(8, 8)
                .bounds(bounds)
                .nodata(Some(-9999.0))
                .build_f32_fn(2, |b, x, y| {
                    let (v1, v2) = fill(x as usize, y as usize);
                    if b == 0 { v1 } else { v2 }
                })
        };
        let store2 = MemoryByteStore::new();
        store2.insert(
            "mem://nan_expr2/s1.tif",
            make_2b(&|x, y| {
                if x == 0 && y == 0 {
                    (-9999.0, -9999.0)
                } else if x == 1 && y == 0 {
                    (-9999.0, 77.0)
                } else {
                    (100.0, 200.0)
                }
            }),
        );
        store2.insert("mem://nan_expr2/s2.tif", make_2b(&|_, _| (500.0, 600.0)));
        let ctx2 = Arc::new(TilerContext::new(store2, 0));
        let cat2 = Arc::new(InMemoryCatalog::new(vec![
            SceneEntry { uri: "mem://nan_expr2/s1.tif".into(), bbox_3857, priority: 2 },
            SceneEntry { uri: "mem://nan_expr2/s2.tif".into(), bbox_3857, priority: 1 },
        ]));
        let prog2 = cogzilla_kernel::ExprProgram::compile("where(isnan(b1), b2, b1)").unwrap();
        let opts2 = ReadOpts {
            bands: BandSelection::Expr(prog2),
            resample: cogzilla_kernel::ResampleMode::Nearest,
            ..Default::default()
        };
        let r2 = MosaicReader::new(ctx2, cat2, MosaicQuery { pixel_selection: Selection::First, ..Default::default() });
        let buf2 = r2.read(&geobox, &opts2).await.unwrap();
        let p2 = buf2.band_to_f32(0).unwrap();
        assert_eq!(p2[0], 500.0, "all-nodata pixel in scene 1 must still fall through to scene 2");
        assert_eq!(p2[1], 77.0, "partial-nodata pixel with valid b2 must recover b2=77 from scene 1");
        assert_eq!(p2[2], 100.0, "fully valid pixel keeps b1=100 from scene 1");
    }

    #[tokio::test]
    async fn quality_expr_scores_raw_scene_bands_when_expression_narrows_outputs() {
        let bounds = [-10.0, 40.0, -9.0, 41.0];
        let bbox_3857 = wgs84_bbox_to_3857(bounds);
        let store = MemoryByteStore::new();
        let make_2b = |b1: f32, b2: f32| GeoTiffBuilder::new(4, 4).bounds(bounds).build_f32_const(&[b1, b2]);
        store.insert("mem://qexpr/s1.tif", make_2b(10.0, 1.0));
        store.insert("mem://qexpr/s2.tif", make_2b(20.0, 9.0));

        let ctx = Arc::new(TilerContext::new(store, 0));
        let catalog = Arc::new(InMemoryCatalog::new(vec![
            SceneEntry { uri: "mem://qexpr/s1.tif".into(), bbox_3857, priority: 1 },
            SceneEntry { uri: "mem://qexpr/s2.tif".into(), bbox_3857, priority: 2 },
        ]));
        let mosaic = MosaicReader::new(
            ctx,
            catalog,
            MosaicQuery {
                pixel_selection: Selection::QualityHigh,
                quality_expr: Some("b2".into()),
                ..Default::default()
            },
        );
        let geobox = GeoBox::from_bbox(bounds, CrsModel::Geographic, 4, 4).unwrap();
        let prog = cogzilla_kernel::ExprProgram::compile("b1").unwrap();
        let opts = ReadOpts {
            bands: BandSelection::Expr(prog),
            resample: cogzilla_kernel::ResampleMode::Nearest,
            ..Default::default()
        };
        let buf = mosaic.read(&geobox, &opts).await.expect("quality_expr=b2 with expr=b1");
        let p = buf.band_to_f32(0).unwrap();
        assert_eq!(p[0], 20.0, "scene 2 has higher raw b2 (9 > 1), so output b1 must be 20");

        // Matching-band-count case: quality_expr=b1 with expression="100 - b1".
        // Scoring raw b1 picks scene 2 (raw 20 > 10) -> output 100 - 20 = 80.
        // Scoring post-expression would wrongly pick scene 1 (90 > 80) -> output 90.
        let mosaic_inv = MosaicReader::new(
            Arc::clone(&mosaic.ctx),
            Arc::clone(&mosaic.catalog),
            MosaicQuery {
                pixel_selection: Selection::QualityHigh,
                quality_expr: Some("b1".into()),
                ..Default::default()
            },
        );
        let inv_prog = cogzilla_kernel::ExprProgram::compile("100 - b1").unwrap();
        let inv_opts = ReadOpts {
            bands: BandSelection::Expr(inv_prog),
            resample: cogzilla_kernel::ResampleMode::Nearest,
            ..Default::default()
        };
        let inv_buf = mosaic_inv.read(&geobox, &inv_opts).await.expect("quality_expr=b1 with expr=100-b1");
        let inv_p = inv_buf.band_to_f32(0).unwrap();
        assert_eq!(
            inv_p[0], 80.0,
            "quality_expr=b1 must score raw b1 (20 > 10 -> 100-20=80), not post-expression (90 > 80)"
        );
    }

    #[tokio::test]
    async fn mean_of_square_expression_evaluates_per_scene_through_mosaic_reader_read() {
        let bounds = [-10.0, 40.0, -9.0, 41.0];
        let bbox_3857 = wgs84_bbox_to_3857(bounds);
        let store = MemoryByteStore::new();
        let make_const = |v: f32| GeoTiffBuilder::new(4, 4).bounds(bounds).build_f32_const(&[v]);
        store.insert("mem://sq/s1.tif", make_const(2.0));
        store.insert("mem://sq/s2.tif", make_const(4.0));

        let ctx = Arc::new(TilerContext::new(store, 0));
        let catalog = Arc::new(InMemoryCatalog::new(vec![
            SceneEntry { uri: "mem://sq/s1.tif".into(), bbox_3857, priority: 1 },
            SceneEntry { uri: "mem://sq/s2.tif".into(), bbox_3857, priority: 2 },
        ]));
        let mosaic = MosaicReader::new(
            ctx,
            catalog,
            MosaicQuery { pixel_selection: Selection::Mean, ..Default::default() },
        );
        let geobox = GeoBox::from_bbox(bounds, CrsModel::Geographic, 4, 4).unwrap();
        let prog = cogzilla_kernel::ExprProgram::compile("b1 * b1").unwrap();
        let opts = ReadOpts {
            bands: BandSelection::Expr(prog),
            resample: cogzilla_kernel::ResampleMode::Nearest,
            ..Default::default()
        };
        let buf = mosaic.read(&geobox, &opts).await.unwrap();
        let p = buf.band_to_f32(0).unwrap();
        assert!((p[0] - 10.0).abs() < 1e-5, "Mean(b1*b1) of [2, 4] must be 10.0, got {}", p[0]);
    }

    #[tokio::test]
    async fn south_up_mean_mosaic_geotiff_preserves_affine_and_first_rejects_south_up() {
        let bounds = [-10.0, 40.0, -9.0, 41.0];
        let bbox_3857 = wgs84_bbox_to_3857(bounds);
        let store = MemoryByteStore::new();
        let ramp = GeoTiffBuilder::new(8, 8)
            .bounds(bounds)
            .build_f32_fn(1, |_, col, row| (row * 10 + col) as f32);
        store.insert("mem://south_up/ramp.tif", ramp);

        let ctx = Arc::new(TilerContext::new(store.clone(), 0));
        let catalog = Arc::new(InMemoryCatalog::new(vec![SceneEntry {
            uri: "mem://south_up/ramp.tif".into(),
            bbox_3857,
            priority: 1,
        }]));
        // South-up GeoBox (e > 0): row 0 is at y = 40.0 (south), row 7 at y = 41.0 (north).
        let south_up = GeoBox::new(
            CrsModel::Geographic,
            cogzilla_raster::Affine2D::from_gdal([-10.0, 1.0 / 8.0, 0.0, 40.0, 0.0, 1.0 / 8.0]),
            8,
            8,
        )
        .unwrap();
        let north_up = GeoBox::from_bbox(bounds, CrsModel::Geographic, 8, 8).unwrap();

        let plan = RenderPlan::new(
            RenderStyle::SingleBand {
                band_1based: 1,
                rescale: (0.0, 100.0),
                colormap: cogzilla_kernel::ColormapName::Grayscale,
            },
            TilerOutputFormat::GeoTiff(cogzilla_tiff::geotiff::GeoTiffWriteOptions::default()),
        );

        // Mean mosaic to GeoTIFF on south-up GeoBox must preserve its affine so reading back
        // on a north-up grid yields NW=0, SW=70 (not flipped!).
        let mean_mosaic = MosaicReader::new(
            Arc::clone(&ctx),
            Arc::clone(&catalog),
            MosaicQuery { pixel_selection: Selection::Mean, ..Default::default() },
        );
        let out = mean_mosaic.render(&south_up, &plan).await.unwrap();
        store.insert("mem://south_up/out.tif", out.bytes.to_vec());
        let roundtrip_ctx = Arc::new(TilerContext::new(store, 0));
        let reader = CogReader::open(roundtrip_ctx, "mem://south_up/out.tif").await.unwrap();
        let rt = reader
            .read(
                &north_up,
                &ReadOpts {
                    resample: cogzilla_kernel::ResampleMode::Nearest,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        let p = rt.band_to_f32(0).unwrap();
        assert!((p[0] - 0.0).abs() < 1e-4, "NW pixel must be 0, got {}", p[0]);
        assert!((p[7 * 8] - 70.0).abs() < 1e-4, "SW pixel must be 70, got {}", p[7 * 8]);

        // First render path is envelope-only and must reject south-up GeoBox explicitly.
        let first_mosaic = MosaicReader::new(
            Arc::clone(&ctx),
            catalog,
            MosaicQuery { pixel_selection: Selection::First, ..Default::default() },
        );
        let err = first_mosaic.render(&south_up, &plan).await.unwrap_err();
        assert!(
            matches!(err, TilerError::NotImplemented(_)),
            "expected NotImplemented for south-up First render, got {err:?}"
        );

        // MultiCogReader read and render paths preserve south-up GeoBox affine & pixel orientation (#1903).
        let opened = ctx.open_cog("mem://south_up/ramp.tif").await.unwrap();
        let multi = crate::multi_cog::MultiCogReader::new(ctx, vec![opened]);
        let mbuf = multi.read(&south_up, &ReadOpts::default()).await.unwrap();
        assert_eq!(mbuf.geobox.affine, south_up.affine);
        let mp = mbuf.band_to_f32(0).unwrap();
        assert!((mp[0] - 70.0).abs() < 1e-4 && (mp[7 * 8] - 0.0).abs() < 1e-4);
        assert!(multi.render(&south_up, &plan).await.is_ok());
    }

    #[tokio::test]
    async fn mosaic_reader_quality_expr_mixed_mean_and_last_band_negative_nodata() {
        use cogzilla_catalog::{InMemoryCatalog, SceneEntry};

        let bbox = [0.0, 0.0, 1.0, 1.0];
        let bbox_3857 = wgs84_bbox_to_3857(bbox);
        let geobox = GeoBox::from_bbox(bbox, CrsModel::Geographic, 4, 4).unwrap();

        let make_cog = |bands: usize, kind: SampleType, nodata: Option<f64>, vals: &[f64]| -> Vec<u8> {
            let mut data = Vec::with_capacity(bands * 16);
            for &v in vals {
                data.extend(std::iter::repeat_n(v, 16));
            }
            GeoTiffBuilder::new(4, 4)
                .bounds(bbox)
                .nodata(nodata)
                .build_typed_f64(kind, bands, &data)
        };

        let store = cogzilla_io::MemoryByteStore::new();
        store.insert("mem://mr_qe_a.tif", make_cog(2, SampleType::Float32, None, &[20.0, 90.0]));
        store.insert("mem://mr_qe_b.tif", make_cog(2, SampleType::Float32, None, &[80.0, 10.0]));
        store.insert("mem://mr_u16.tif", make_cog(1, SampleType::Uint16, None, &[2.0]));
        store.insert("mem://mr_f32.tif", make_cog(1, SampleType::Float32, None, &[1.5]));
        store.insert(
            "mem://mr_lb_s1.tif",
            make_cog(2, SampleType::Float32, Some(-9999.0), &[10.0, -9999.0]),
        );
        store.insert(
            "mem://mr_lb_s2.tif",
            make_cog(2, SampleType::Float32, Some(-9999.0), &[20.0, -5.0]),
        );
        let ctx = Arc::new(TilerContext::new(store, 4 * 1024 * 1024));

        let make_catalog = |uris: &[&str]| -> Arc<InMemoryCatalog> {
            Arc::new(InMemoryCatalog::new(
                uris.iter()
                    .enumerate()
                    .map(|(i, u)| SceneEntry {
                        uri: (*u).to_string(),
                        bbox_3857,
                        priority: i as i64 + 1,
                    })
                    .collect(),
            ))
        };

        // 1. quality_expr="b2" + expression="b1" -> QualityHigh=20.0, QualityLow=80.0
        let qe_cat = make_catalog(&["mem://mr_qe_a.tif", "mem://mr_qe_b.tif"]);
        let prog = ExprProgram::compile("b1").unwrap();
        for (sel, expected) in [
            (Selection::QualityHigh, 20.0f32),
            (Selection::QualityLow, 80.0f32),
        ] {
            let reader = MosaicReader::new(
                Arc::clone(&ctx),
                Arc::clone(&qe_cat),
                MosaicQuery {
                    pixel_selection: sel,
                    quality_expr: Some("b2".into()),
                    ..Default::default()
                },
            );
            let buf = reader
                .read(
                    &geobox,
                    &ReadOpts {
                        bands: BandSelection::Expr(prog.clone()),
                        resample: cogzilla_kernel::ResampleMode::Nearest,
                        ..Default::default()
                    },
                )
                .await
                .unwrap();
            let p = buf.band_to_f32(0).unwrap();
            assert!(
                p.iter().all(|&v| (v - expected).abs() < 1e-4),
                "selection={sel:?}: expected {expected}, got {:?}",
                &p[..4]
            );
        }

        // 2. Order-independent mixed-type Mean ([Uint16, Float32] and [Float32, Uint16]) -> 1.75 + Float32
        for uris in [
            ["mem://mr_u16.tif", "mem://mr_f32.tif"],
            ["mem://mr_f32.tif", "mem://mr_u16.tif"],
        ] {
            let cat = make_catalog(&uris);
            let reader = MosaicReader::new(
                Arc::clone(&ctx),
                cat,
                MosaicQuery {
                    pixel_selection: Selection::Mean,
                    ..Default::default()
                },
            );
            let buf = reader
                .read(
                    &geobox,
                    &ReadOpts {
                        resample: cogzilla_kernel::ResampleMode::Nearest,
                        ..Default::default()
                    },
                )
                .await
                .unwrap();
            assert_eq!(buf.band_meta[0].source_sample_type, SampleType::Float32);
            let p = buf.band_to_f32(0).unwrap();
            assert!(
                p.iter().all(|&v| (v - 1.75).abs() < 1e-4),
                "uris={uris:?}: expected 1.75, got {:?}",
                &p[..4]
            );
        }

        // 3. Negative-sentinel LastBandHigh absent_as uses declared source nodata (-9999.0)
        let lb_cat = make_catalog(&["mem://mr_lb_s1.tif", "mem://mr_lb_s2.tif"]);
        let lb_reader = MosaicReader::new(
            Arc::clone(&ctx),
            lb_cat,
            MosaicQuery {
                pixel_selection: Selection::LastBandHigh,
                ..Default::default()
            },
        );
        let lb_buf = lb_reader
            .read(
                &geobox,
                &ReadOpts {
                    resample: cogzilla_kernel::ResampleMode::Nearest,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        let lb_p = lb_buf.band_to_f32(0).unwrap();
        assert!(
            lb_p.iter().all(|&v| (v - 20.0).abs() < 1e-4),
            "LastBandHigh negative sentinel: expected 20.0, got {:?}",
            &lb_p[..4]
        );
    }

    #[tokio::test]
    async fn issue_1885_pruning_fallback_fills_nodata_holes_and_short_circuits_opaque_front() {
        use cogzilla_catalog::CatalogScene;
        use std::collections::BTreeMap;
        use std::sync::atomic::{AtomicUsize, Ordering};

        /// Mock catalog mimicking GeoParquet footprint coverage pruning:
        /// when `allow_coverage_pruning` is true, returns only the front scene whose footprint
        /// covers the requested grid; when false, returns the full ordered scene list.
        struct MockPruningCatalog {
            scenes: Vec<CatalogScene>,
            bounds: [f64; 4],
            pruned_queries: AtomicUsize,
            unpruned_queries: AtomicUsize,
        }

        impl MockPruningCatalog {
            fn new(uris: &[&str], bounds: [f64; 4]) -> Self {
                let scenes = uris
                    .iter()
                    .enumerate()
                    .map(|(i, uri)| {
                        let mut assets = BTreeMap::new();
                        assets.insert("visual".to_string(), (*uri).to_string());
                        CatalogScene {
                            id: Some(format!("scene-{i}")),
                            collection: None,
                            bbox_wgs84: Some(bounds),
                            assets,
                        }
                    })
                    .collect();
                Self {
                    scenes,
                    bounds,
                    pruned_queries: AtomicUsize::new(0),
                    unpruned_queries: AtomicUsize::new(0),
                }
            }

            fn reset_counts(&self) {
                self.pruned_queries.store(0, Ordering::SeqCst);
                self.unpruned_queries.store(0, Ordering::SeqCst);
            }
        }

        impl SceneCatalog for MockPruningCatalog {
            fn len(&self) -> usize {
                self.scenes.len()
            }

            fn query_bbox_3857(
                &self,
                _min_x: f64,
                _min_y: f64,
                _max_x: f64,
                _max_y: f64,
            ) -> Vec<String> {
                self.scenes
                    .iter()
                    .filter_map(|s| s.assets.get("visual").cloned())
                    .collect()
            }

            fn query_scenes_3857_async<'a>(
                &'a self,
                q: &'a CatalogQuery,
            ) -> std::pin::Pin<
                Box<
                    dyn std::future::Future<
                            Output = Result<Vec<CatalogScene>, cogzilla_catalog::CatalogError>,
                        > + Send
                        + 'a,
                >,
            > {
                let out = if q.allow_coverage_pruning {
                    self.pruned_queries.fetch_add(1, Ordering::SeqCst);
                    self.scenes.iter().take(1).cloned().collect()
                } else {
                    self.unpruned_queries.fetch_add(1, Ordering::SeqCst);
                    self.scenes.clone()
                };
                Box::pin(async move { Ok(out) })
            }

            fn bounds_wgs84(&self) -> Option<[f64; 4]> {
                Some(self.bounds)
            }
        }

        let bounds = [-2.0, -2.0, 48.0, 44.0];
        let make_u32_tif = |top_val: u32, bottom_val: u32| -> bytes::Bytes {
            GeoTiffBuilder::new(256, 256)
                .bounds(bounds)
                .nodata(Some(0.0))
                .build_raw(1, GeoTiffSample::U32, GeoTiffLayout::Chunky, |buf| {
                    for y in 0..256u32 {
                        let v = if y < 128 { top_val } else { bottom_val };
                        for _x in 0..256u32 {
                            buf.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                })
                .into()
        };

        let store = MemoryByteStore::new();
        // Front scene A: 17 in top half, nodata (0) in bottom half.
        store.insert("mem://issue1885_a.tif", make_u32_tif(17, 0));
        // Rear scene B: 93 everywhere.
        store.insert("mem://issue1885_b.tif", make_u32_tif(93, 93));
        // Opaque front scene: 17 everywhere (no nodata holes).
        store.insert("mem://issue1885_opaque.tif", make_u32_tif(17, 17));
        // Note: `mem://issue1885_missing_rear.tif` is intentionally NOT inserted into `store`
        // so any attempt to open it with `tolerate_asset_failure: false` immediately fails.
        let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));

        let tms = cogzilla_tms::lookup_tms("WebMercatorQuad").unwrap();
        let geobox = GeoBox::from_tms_tile(tms, 3, 4, 3, Some(256)).unwrap();
        let read_opts = ReadOpts {
            resample: cogzilla_kernel::ResampleMode::Nearest,
            return_mask: true,
            ..Default::default()
        };

        // 1. Selection::First read with pruned catalog falls back to unpruned rear scene B.
        let cat = Arc::new(MockPruningCatalog::new(
            &["mem://issue1885_a.tif", "mem://issue1885_b.tif"],
            bounds,
        ));
        let first_reader = MosaicReader::new(
            Arc::clone(&ctx),
            Arc::clone(&cat),
            MosaicQuery {
                assets: vec!["visual".into()],
                pixel_selection: Selection::First,
                tolerate_asset_failure: false,
                ..Default::default()
            },
        );
        let (buf, scenes_eval) = first_reader
            .read_with_scene_count(&geobox, &read_opts)
            .await
            .unwrap();
        assert_eq!(scenes_eval, 2);
        assert_eq!(cat.pruned_queries.load(Ordering::SeqCst), 1);
        assert_eq!(cat.unpruned_queries.load(Ordering::SeqCst), 1);
        let plane = buf.band_to_f32(0).unwrap();
        let alpha = buf.mask.to_alpha_vec(256 * 256);
        assert!(
            alpha.iter().all(|&a| a == 255),
            "expected all 65,536 pixels valid after rear-scene fallback"
        );
        let count_17 = plane.iter().filter(|&&v| (v - 17.0).abs() < 1e-4).count();
        let count_93 = plane.iter().filter(|&&v| (v - 93.0).abs() < 1e-4).count();
        assert_eq!(count_17, 34_304);
        assert_eq!(count_93, 31_232);
        assert_eq!(count_17 + count_93, 65_536);

        // 2. Selection::Highest control confirms all 65,536 pixels are 93.
        cat.reset_counts();
        let highest_reader = MosaicReader::new(
            Arc::clone(&ctx),
            Arc::clone(&cat),
            MosaicQuery {
                assets: vec!["visual".into()],
                pixel_selection: Selection::Highest,
                tolerate_asset_failure: false,
                ..Default::default()
            },
        );
        let high_buf = highest_reader.read(&geobox, &read_opts).await.unwrap();
        let high_plane = high_buf.band_to_f32(0).unwrap();
        assert_eq!(
            high_plane.iter().filter(|&&v| (v - 93.0).abs() < 1e-4).count(),
            65_536
        );
        assert_eq!(cat.pruned_queries.load(Ordering::SeqCst), 0);
        assert_eq!(cat.unpruned_queries.load(Ordering::SeqCst), 1);

        // 3. Styled XYZ tile fast path (MosaicReader::render on WebMercatorQuad 3/4/3).
        cat.reset_counts();
        let xyz_plan = RenderPlan {
            style: RenderStyle::SingleBand {
                band_1based: 1,
                rescale: (0.0, 255.0),
                colormap: ColormapName::Grayscale,
            },
            resample: cogzilla_kernel::ResampleMode::Nearest,
            format: TilerOutputFormat::Raster(OutputFormat::RawRgba),
            return_mask: true,
            ..Default::default()
        };
        let xyz_out = first_reader.render(&geobox, &xyz_plan).await.unwrap();
        assert_eq!(xyz_out.bytes.len(), 256 * 256 * 4);
        let mut xyz_17 = 0usize;
        let mut xyz_93 = 0usize;
        for px in xyz_out.bytes.chunks_exact(4) {
            assert_eq!(px[3], 255, "styled XYZ tile must have no transparent holes");
            if px[0] == 17 {
                xyz_17 += 1;
            } else if px[0] == 93 {
                xyz_93 += 1;
            }
        }
        assert_eq!(xyz_17, 34_304);
        assert_eq!(xyz_93, 31_232);

        // 4. Selection::First bbox path (render_first_selection_bbox via nodata_override).
        cat.reset_counts();
        let bbox_plan = RenderPlan {
            style: RenderStyle::SingleBand {
                band_1based: 1,
                rescale: (0.0, 255.0),
                colormap: ColormapName::Grayscale,
            },
            resample: cogzilla_kernel::ResampleMode::Nearest,
            format: TilerOutputFormat::Raster(OutputFormat::RawF32),
            nodata_override: Some(0.0),
            return_mask: true,
            ..Default::default()
        };
        let bbox_out = first_reader.render(&geobox, &bbox_plan).await.unwrap();
        assert_eq!(cat.pruned_queries.load(Ordering::SeqCst), 1);
        assert_eq!(cat.unpruned_queries.load(Ordering::SeqCst), 1);
        assert_eq!(bbox_out.bytes.len(), 256 * 256 * 4);
        let bbox_vals: Vec<f32> = bbox_out
            .bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(
            bbox_vals.iter().filter(|&&v| (v - 17.0).abs() < 1e-4).count(),
            34_304
        );
        assert_eq!(
            bbox_vals.iter().filter(|&&v| (v - 93.0).abs() < 1e-4).count(),
            31_232
        );

        // 5. Opaque front-scene control: stops after front scene, never queries unpruned
        //    (for read & bbox) and NEVER opens the missing rear TIFF across all three paths.
        let opaque_cat = Arc::new(MockPruningCatalog::new(
            &[
                "mem://issue1885_opaque.tif",
                "mem://issue1885_missing_rear.tif",
            ],
            bounds,
        ));
        let opaque_reader = MosaicReader::new(
            Arc::clone(&ctx),
            Arc::clone(&opaque_cat),
            MosaicQuery {
                assets: vec!["visual".into()],
                pixel_selection: Selection::First,
                tolerate_asset_failure: false,
                ..Default::default()
            },
        );
        let (op_buf, op_scenes) = opaque_reader
            .read_with_scene_count(&geobox, &read_opts)
            .await
            .unwrap();
        assert_eq!(op_scenes, 1);
        assert_eq!(opaque_cat.pruned_queries.load(Ordering::SeqCst), 1);
        assert_eq!(opaque_cat.unpruned_queries.load(Ordering::SeqCst), 0);
        assert!(
            op_buf
                .band_to_f32(0)
                .unwrap()
                .iter()
                .all(|&v| (v - 17.0).abs() < 1e-4)
        );

        // Styled XYZ tile fast path also never opens the rear TIFF when front is opaque.
        let op_xyz = opaque_reader.render(&geobox, &xyz_plan).await.unwrap();
        assert!(op_xyz.bytes.chunks_exact(4).all(|px| px[0] == 17 && px[3] == 255));

        // Bbox First path also stops after opaque front scene without unpruned query or rear open.
        opaque_cat.reset_counts();
        let op_bbox = opaque_reader.render(&geobox, &bbox_plan).await.unwrap();
        assert_eq!(opaque_cat.pruned_queries.load(Ordering::SeqCst), 1);
        assert_eq!(opaque_cat.unpruned_queries.load(Ordering::SeqCst), 0);
        assert!(
            op_bbox
                .bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .all(|v| (v - 17.0).abs() < 1e-4)
        );

        // 6. `max_scenes = 1` is respected: does not fall back to a second scene.
        let capped_cat = Arc::new(MockPruningCatalog::new(
            &[
                "mem://issue1885_a.tif",
                "mem://issue1885_missing_rear.tif",
            ],
            bounds,
        ));
        let capped_reader = MosaicReader::new(
            Arc::clone(&ctx),
            Arc::clone(&capped_cat),
            MosaicQuery {
                assets: vec!["visual".into()],
                pixel_selection: Selection::First,
                max_scenes: 1,
                tolerate_asset_failure: false,
                ..Default::default()
            },
        );
        let (cap_buf, cap_scenes) = capped_reader
            .read_with_scene_count(&geobox, &read_opts)
            .await
            .unwrap();
        assert_eq!(cap_scenes, 1);
        assert_eq!(capped_cat.pruned_queries.load(Ordering::SeqCst), 1);
        assert_eq!(capped_cat.unpruned_queries.load(Ordering::SeqCst), 0);
        let cap_alpha = cap_buf.mask.to_alpha_vec(256 * 256);
        assert_eq!(cap_alpha.iter().filter(|&&a| a == 255).count(), 34_304);
        assert_eq!(cap_alpha.iter().filter(|&&a| a == 0).count(), 31_232);
    }

    #[tokio::test]
    async fn expr_multi_count_and_last_band_high_match_band_meta_count() {
        let store = MemoryByteStore::new();
        let bounds = [-10.0, 40.0, -9.0, 41.0];
        let bbox_3857 = wgs84_bbox_to_3857(bounds);
        store.insert(
            "mem://expr_meta_a.tif",
            make_nodata_wgs84_cog_bytes(4, 4, 2, bounds, -9999.0),
        );
        store.insert(
            "mem://expr_meta_b.tif",
            make_nodata_wgs84_cog_bytes(4, 4, 2, bounds, -9999.0),
        );
        let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
        let cat = Arc::new(InMemoryCatalog::new(vec![
            SceneEntry { uri: "mem://expr_meta_a.tif".into(), bbox_3857, priority: 1 },
            SceneEntry { uri: "mem://expr_meta_b.tif".into(), bbox_3857, priority: 2 },
        ]));
        let geobox = GeoBox::from_bbox(bounds, CrsModel::Geographic, 4, 4).unwrap();
        let exprs = vec![
            cogzilla_kernel::ExprProgram::compile("b1").unwrap(),
            cogzilla_kernel::ExprProgram::compile("b2").unwrap(),
        ];
        let read_opts = ReadOpts {
            bands: BandSelection::ExprMulti(exprs),
            ..Default::default()
        };

        for (selection, expected_name) in [
            (Selection::Count, "count"),
            (Selection::LastBandHigh, "expr1"),
        ] {
            let reader = MosaicReader::new(
                Arc::clone(&ctx),
                Arc::clone(&cat),
                MosaicQuery {
                    pixel_selection: selection,
                    ..Default::default()
                },
            );
            let buf = reader.read(&geobox, &read_opts).await.unwrap();
            buf.validate().expect("band_meta count must match output planes");
            assert_eq!(buf.band_meta.len(), 1);
            assert_eq!(buf.band_meta[0].name, expected_name);
        }
    }

    #[tokio::test]
    async fn integer_npy_mosaic_matches_cog_reader_2097() {
        let bbox = [0.0, 0.0, 5.0, 1.0];
        let grid = GeoBox::from_bbox(bbox, CrsModel::Epsg3857, 5, 1).unwrap();
        let base = 1_u64 << 53;
        for (sample, max, fourth) in [
            (GeoTiffSample::I64, i64::MAX as u64, (i64::MIN + 1) as u64),
            (GeoTiffSample::U64, u64::MAX, u64::MAX - 1),
        ] {
            let store = MemoryByteStore::new();
            let full = [base + 1, base + 2, max, fourth, 0];
            for (name, values) in [
                ("full", full),
                ("lower", [base, base + 1, max - 1, fourth, 0]),
                ("front", [base + 1, 0, 0, fourth, 0]),
                ("rear", [0, base + 2, max, 0, 0]),
            ] {
                let tif = GeoTiffBuilder::new(5, 1)
                    .bounds(bbox)
                    .epsg(3857)
                    .nodata(Some(0.0))
                    .build_raw(1, sample, GeoTiffLayout::Chunky, |buf| {
                        for v in values {
                            buf.extend_from_slice(&v.to_le_bytes());
                        }
                    });
                store.insert(format!("mem://{name}.tif"), tif);
            }
            let ctx = Arc::new(TilerContext::new(store, 0));
            let cog = CogReader::open(Arc::clone(&ctx), "mem://full.tif").await.unwrap();
            for return_mask in [false, true] {
                let mut plan = RenderPlan::new(
                    RenderStyle::default(),
                    TilerOutputFormat::Raster(OutputFormat::NpyF64),
                );
                plan.resample = cogzilla_kernel::ResampleMode::Nearest;
                plan.return_mask = return_mask;
                let want = cog.render(&grid, &plan).await.unwrap().bytes;
                let body = 10 + usize::from(u16::from_le_bytes([want[8], want[9]]));
                for (&value, word) in full.iter().zip(want[body..].chunks_exact(8)) {
                    assert_eq!(word, value.to_le_bytes());
                }
                for (method, names) in [
                    (Selection::First, &["full"][..]),
                    (Selection::First, &["front", "rear"]),
                    (Selection::Highest, &["lower", "full"]),
                    (Selection::LastBandHigh, &["lower", "full"]),
                    (Selection::LastBandLow, &["front", "rear"]),
                    (Selection::Lowest, &["front", "rear"]),
                    (Selection::Medoid, &["front", "rear"]),
                    (Selection::QualityHigh, &["front", "rear"]),
                ] {
                    let scenes = names
                        .iter()
                        .enumerate()
                        .map(|(i, name)| SceneEntry {
                            uri: format!("mem://{name}.tif"),
                            bbox_3857: bbox,
                            priority: 2 - i as i64,
                        })
                        .collect();
                    let mosaic = MosaicReader::new(
                        Arc::clone(&ctx),
                        Arc::new(InMemoryCatalog::new(scenes)),
                        MosaicQuery {
                            pixel_selection: method,
                            quality_expr: method.accepts_quality_expr().then(|| "b1".to_string()),
                            ..Default::default()
                        },
                    );
                    let mut plan = plan.clone();
                    if method.by_last_band() {
                        plan.style = RenderStyle::MultiBand {
                            bands_1based: vec![1, 1],
                        };
                    }
                    let got = mosaic.render(&grid, &plan).await.unwrap().bytes;
                    assert_eq!(got, want, "{sample:?} {method:?} {names:?} mask={return_mask}");
                }
            }
        }
    }

    /// #2059: TiTiler reads each scene into its own integer type (GDAL rounds a resampled value
    /// to the nearest) before the pixel selection, and casts the selection's result back.
    #[tokio::test]
    async fn resampled_uint8_two_scene_npy_f64_matches_cog_reader_2059() {
        let (min_x, min_y, max_x, max_y) =
            cogzilla_proj::tile_bounds_3857(cogzilla_proj::TileCoord { z: 4, x: 8, y: 5 });
        let bbox_3857 = [min_x, min_y, max_x, max_y];
        let store = MemoryByteStore::new();
        type Pixel = fn(u32, u32) -> u32;
        let rasters: [(&str, Pixel); 5] = [
            ("u8", |x, y| (x * 7 + y * 3) % 251),
            ("18_20", |x, _| 18 + 2 * (x % 2)),
            ("20_22", |x, _| 20 + 2 * (x % 2)),
            ("19", |_, _| 19),
            ("20", |_, _| 20),
        ];
        for (name, value) in rasters {
            let cog = GeoTiffBuilder::new(256, 256)
                .bounds(bbox_3857)
                .epsg(3857)
                .build_raw(1, GeoTiffSample::U8, GeoTiffLayout::Chunky, |buf| {
                    for y in 0u32..256 {
                        for x in 0u32..256 {
                            buf.extend_from_slice(&[value(x, y) as u8]);
                        }
                    }
                });
            store.insert(format!("mem://r2059/{name}.tif"), cog);
        }
        let ctx = Arc::new(TilerContext::new(store, 0));
        let mosaic = |selection, names: [&str; 2]| {
            let scenes = names.iter().zip([2, 1]).map(|(name, priority)| SceneEntry {
                uri: format!("mem://r2059/{name}.tif"),
                bbox_3857,
                priority,
            });
            MosaicReader::new(
                Arc::clone(&ctx),
                Arc::new(InMemoryCatalog::new(scenes.collect())),
                MosaicQuery { pixel_selection: selection, ..Default::default() },
            )
        };
        // The first band plane of an `.npy`, whatever its dtype.
        let band = |npy: &[u8], n: usize| -> Vec<f64> {
            let body = 10 + usize::from(u16::from_le_bytes([npy[8], npy[9]]));
            let header = std::str::from_utf8(&npy[10..body]).unwrap();
            let body = &npy[body..];
            if header.contains("'|u1'") {
                body[..n].iter().map(|&v| f64::from(v)).collect()
            } else if header.contains("'<f4'") {
                body.as_chunks::<4>().0[..n].iter().map(|&c| f64::from(f32::from_le_bytes(c))).collect()
            } else {
                assert!(header.contains("'<f8'"), "{header}");
                body.as_chunks::<8>().0[..n].iter().map(|&c| f64::from_le_bytes(c)).collect()
            }
        };
        let plan = |format, return_mask| {
            let mut plan = RenderPlan::new(RenderStyle::default(), TilerOutputFormat::Raster(format));
            plan.return_mask = return_mask;
            plan
        };

        // On the grid, bilinear lands a hair below whole numbers (18.999999999999996).
        let geobox = GeoBox::from_bbox(bbox_3857, CrsModel::Epsg3857, 256, 256).unwrap();
        let cog_reader = CogReader::open(Arc::clone(&ctx), "mem://r2059/u8.tif").await.unwrap();
        for selection in [Selection::First, Selection::Mean] {
            let mosaic = mosaic(selection, ["u8", "u8"]);
            for return_mask in [false, true] {
                let plan = plan(OutputFormat::NpyF64, return_mask);
                let want = band(&cog_reader.render(&geobox, &plan).await.unwrap().bytes, 256 * 256);
                let got = band(&mosaic.render(&geobox, &plan).await.unwrap().bytes, 256 * 256);
                let off = want.iter().zip(&got).filter(|(a, b)| a != b).count();
                assert_eq!(off, 0, "{selection:?} return_mask={return_mask}: samples off CogReader");
            }
        }

        // 0.3 of a pixel off the grid, columns of 18 and 20 read as 18.6 and 19.4, and of 20 and
        // 22 as 20.6 and 21.4: each scene rounds to 19 and 21, so the mean is 20 (not 19 from
        // 19.6). Whole scenes of 19 and 20 average 19.5, cast back to 19 (not rounded to 20).
        let res = (max_x - min_x) / 256.0;
        let off_grid = [min_x + 64.3 * res, min_y + 64.0 * res, min_x + 128.3 * res, min_y + 128.0 * res];
        let geobox = GeoBox::from_bbox(off_grid, CrsModel::Epsg3857, 64, 64).unwrap();
        for (names, want) in [(["18_20", "20_22"], 20.0), (["19", "20"], 19.0)] {
            let mosaic = mosaic(Selection::Mean, names);
            for format in [OutputFormat::NpyF64, OutputFormat::Npy] {
                let got = band(&mosaic.render(&geobox, &plan(format, false)).await.unwrap().bytes, 64 * 64);
                let off = got.iter().filter(|&&v| v != want).count();
                assert_eq!(off, 0, "{names:?} {format:?}: {:?}", &got[..4]);
            }
        }
    }

    #[test]
    fn mosaic_terrain_color_formula_runs_before_nodata_height_fill() {
        let geobox = GeoBox::from_bbox([0.0, 0.0, 2.0, 1.0], CrsModel::Epsg3857, 2, 1).unwrap();
        let buf = RasterBuffer::try_new(
            geobox,
            RasterStorage::ContiguousChw {
                bands: 1,
                data: RasterPlanes::F32(cogzilla_kernel::AlignedF32Slab::filled(2, 0.0)),
            },
            RasterMask::AlphaU8(vec![255, 0]),
            vec![crate::buffer::BandMeta::default()],
        )
        .unwrap();

        let alg = cogzilla_kernel::DemAlgorithm::TerrainRgb {
            nodata_height: Some(-9999.0),
        };
        let mut plan = RenderPlan::new(
            RenderStyle::Terrain {
                band_1based: 1,
                algorithm: alg,
                math: None,
            },
            TilerOutputFormat::Raster(OutputFormat::RawRgba),
        );
        plan.color_formula = Some(cogzilla_kernel::ColorFormula::parse("Gamma RGB 2.0").unwrap());

        let out = encode_mosaic_composited_buffer(
            &buf,
            &plan,
            crate::output::product::ValidatedProduct::Visual(OutputFormat::RawRgba),
        )
        .unwrap();
        assert_eq!(out.bytes.len(), 8);
        assert_ne!(&out.bytes[0..4], &[1, 134, 160, 255], "gamma should modify valid pixel");
        assert_eq!(out.bytes[3], 255);
        assert_eq!(
            &out.bytes[4..8],
            &[0, 0, 10, 255],
            "masked pixel must keep exact packed nodata_height (-9999m) unmutated by color_formula"
        );
    }

    #[tokio::test]
    async fn issue_1983_catalog_order_retry_tolerate_and_cancellation() {
        use crate::mosaic::loader::gated_store::{GateMode, GatedStore};
        use cogzilla_catalog::CatalogScene;
        use std::collections::BTreeMap;
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct RecordingCatalog {
            pruned: Vec<CatalogScene>,
            unpruned: Vec<CatalogScene>,
            bounds: [f64; 4],
            unpruned_calls: AtomicUsize,
        }

        impl RecordingCatalog {
            fn scene(id: &str, uri: &str, bounds: [f64; 4]) -> CatalogScene {
                let mut assets = BTreeMap::new();
                assets.insert("data".to_string(), uri.to_string());
                CatalogScene {
                    id: Some(id.to_string()),
                    collection: None,
                    bbox_wgs84: Some(bounds),
                    assets,
                }
            }
        }

        impl SceneCatalog for RecordingCatalog {
            fn len(&self) -> usize {
                self.unpruned.len()
            }
            fn query_bbox_3857(&self, _: f64, _: f64, _: f64, _: f64) -> Vec<String> {
                self.unpruned
                    .iter()
                    .filter_map(|s| s.assets.get("data").cloned())
                    .collect()
            }
            fn query_scenes_3857_async<'a>(
                &'a self,
                q: &'a CatalogQuery,
            ) -> std::pin::Pin<
                Box<
                    dyn std::future::Future<
                            Output = Result<Vec<CatalogScene>, cogzilla_catalog::CatalogError>,
                        > + Send
                        + 'a,
                >,
            > {
                let out = if q.allow_coverage_pruning {
                    self.pruned.clone()
                } else {
                    self.unpruned_calls.fetch_add(1, Ordering::SeqCst);
                    self.unpruned.clone()
                };
                Box::pin(async move { Ok(out) })
            }
            fn bounds_wgs84(&self) -> Option<[f64; 4]> {
                Some(self.bounds)
            }
        }

        let bounds = [0.0, 0.0, 1.0, 1.0];
        let geobox = GeoBox::from_bbox(bounds, CrsModel::Geographic, 4, 4).unwrap();
        let make_cog = |top: f32, bot: f32| -> bytes::Bytes {
            GeoTiffBuilder::new(4, 4)
                .bounds(bounds)
                .epsg(4326)
                .nodata(Some(-9999.0))
                .build_f32_fn(1, |_, _, y| if y < 2 { top } else { bot })
                .into()
        };

        let make_mem = || {
            let mem = MemoryByteStore::new();
            mem.insert("mem://1983/front_full.tif", make_cog(11.0, 11.0));
            mem.insert("mem://1983/front_hole.tif", make_cog(17.0, -9999.0));
            mem.insert("mem://1983/rear_partial.tif", make_cog(93.0, -9999.0));
            mem.insert("mem://1983/rear_good.tif", make_cog(93.0, 93.0));
            mem.insert("mem://1983/rear_extra.tif", make_cog(55.0, 55.0));
            mem
        };

        // 1. Fully covered first scene opens zero rear scenes.
        let store = GatedStore::new(make_mem(), GateMode::Disabled, None);
        let ctx = Arc::new(TilerContext::new(store.clone(), 0));
        let full_cat = Arc::new(RecordingCatalog {
            pruned: vec![
                RecordingCatalog::scene("s0", "mem://1983/front_full.tif", bounds),
                RecordingCatalog::scene("s1", "mem://1983/rear_good.tif", bounds),
            ],
            unpruned: vec![
                RecordingCatalog::scene("s0", "mem://1983/front_full.tif", bounds),
                RecordingCatalog::scene("s1", "mem://1983/rear_good.tif", bounds),
            ],
            bounds,
            unpruned_calls: AtomicUsize::new(0),
        });
        let reader = MosaicReader::new(
            Arc::clone(&ctx),
            Arc::clone(&full_cat),
            MosaicQuery {
                assets: vec!["data".into()],
                pixel_selection: Selection::First,
                ..Default::default()
            },
        );
        let (buf, count) = reader.read_with_scene_count(&geobox, &ReadOpts::default()).await.unwrap();
        assert_eq!(count, 1);
        assert_eq!(full_cat.unpruned_calls.load(Ordering::SeqCst), 0);
        assert!(buf.band_to_f32(0).unwrap().iter().all(|&v| v == 11.0));
        assert!(
            store.opened.lock().unwrap().iter().all(|u| u == "mem://1983/front_full.tif"),
            "fully covered front scene must not open rear scenes"
        );

        // 2. Pruned front hole -> one unpruned retry, deduplicating front, tolerating missing,
        //    and enforcing the cross-pass max_scenes=3 ceiling even while holes remain.
        for use_render in [false, true] {
            let store = GatedStore::new(make_mem(), GateMode::Disabled, None);
            let ctx = Arc::new(TilerContext::new(store.clone(), 0));
            // `pruned` tries 1 scene (`front_hole`), leaving `remaining = 2` for `unpruned`.
            // `unpruned` returns 3 new scenes without repeating `front_hole`, and `rear_partial`
            // still leaves holes — so `.take(remaining)` must stop before `rear_extra`.
            let cat = Arc::new(RecordingCatalog {
                pruned: vec![RecordingCatalog::scene("s0", "mem://1983/front_hole.tif", bounds)],
                unpruned: vec![
                    RecordingCatalog::scene("s1", "mem://1983/missing.tif", bounds),
                    RecordingCatalog::scene("s2", "mem://1983/rear_partial.tif", bounds),
                    RecordingCatalog::scene("s3", "mem://1983/rear_extra.tif", bounds),
                ],
                bounds,
                unpruned_calls: AtomicUsize::new(0),
            });
            let reader = MosaicReader::new(
                ctx,
                Arc::clone(&cat),
                MosaicQuery {
                    assets: vec!["data".into()],
                    pixel_selection: Selection::First,
                    max_scenes: 3,
                    tolerate_asset_failure: true,
                    ..Default::default()
                },
            );
            if !use_render {
                let buf = reader.read(&geobox, &ReadOpts::default()).await.unwrap();
                let vals = buf.band_to_f32(0).unwrap();
                assert!(vals[..8].iter().all(|&v| v == 17.0));
                assert!(vals[8..].iter().all(|&v| v.is_nan()));
            } else {
                let plan = RenderPlan::new(
                    RenderStyle::MultiBand { bands_1based: vec![1] },
                    TilerOutputFormat::Raster(OutputFormat::RawF32),
                );
                let out = reader.render(&geobox, &plan).await.unwrap();
                let vals: Vec<f32> = out
                    .bytes
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                assert!(vals[..8].iter().all(|&v| v == 17.0));
                assert!(vals[8..].iter().all(|&v| v.is_nan()));
            }
            assert_eq!(cat.unpruned_calls.load(Ordering::SeqCst), 1);
            let seen = store.opened.lock().unwrap();
            assert!(seen.iter().any(|u| u == "mem://1983/missing.tif"));
            assert!(seen.iter().any(|u| u == "mem://1983/rear_partial.tif"));
            assert!(seen.iter().all(|u| u != "mem://1983/rear_extra.tif"));
        }

        // 3. Delayed front scene vs fast rear scene in multi-scene batch preserves catalog tie-breaking
        //    (LastBandHigh with tied quality band=10.0: scene 0's band1=11.0 must beat scene 1's 93.0).
        let tie_mem = MemoryByteStore::new();
        let make_tie_cog = |v: f32| -> bytes::Bytes {
            GeoTiffBuilder::new(4, 4)
                .bounds(bounds)
                .epsg(4326)
                .build_f32_fn(2, |b, _, _| if b == 0 { v } else { 10.0 })
                .into()
        };
        tie_mem.insert("mem://1983/tie_s0.tif", make_tie_cog(11.0));
        tie_mem.insert("mem://1983/tie_s1.tif", make_tie_cog(93.0));
        let store = GatedStore::new(
            tie_mem,
            GateMode::Exact("mem://1983/tie_s0.tif".to_string()),
            Some("mem://1983/tie_s1.tif"),
        );
        let ctx = Arc::new(TilerContext::new(store.clone(), 0));
        let tie_cat = Arc::new(RecordingCatalog {
            pruned: vec![],
            unpruned: vec![
                RecordingCatalog::scene("s0", "mem://1983/tie_s0.tif", bounds),
                RecordingCatalog::scene("s1", "mem://1983/tie_s1.tif", bounds),
            ],
            bounds,
            unpruned_calls: AtomicUsize::new(0),
        });
        let reader = MosaicReader::new(
            ctx,
            tie_cat,
            MosaicQuery {
                assets: vec!["data".into()],
                pixel_selection: Selection::LastBandHigh,
                ..Default::default()
            },
        );
        // Release scene 0 ONLY after scene 1 has completed a store read concurrently.
        let release = store.spawn_release_after_signal(
            "rear scene must progress while head scene is gated",
        );
        let buf = reader.read(&geobox, &ReadOpts::default()).await.unwrap();
        release.await.unwrap();
        assert!(buf.band_to_f32(0).unwrap().iter().all(|&v| v == 11.0));

        // 4. Cancellation drops in-flight reads and never opens rear scenes.
        let store = GatedStore::new(
            make_mem(),
            GateMode::Exact("mem://1983/front_full.tif".to_string()),
            None,
        );
        let ctx = Arc::new(TilerContext::new(store.clone(), 0));
        let reader = MosaicReader::new(
            ctx,
            full_cat,
            MosaicQuery {
                assets: vec!["data".into()],
                pixel_selection: Selection::First,
                ..Default::default()
            },
        );
        let read_opts = ReadOpts::default();
        {
            let fut = reader.read(&geobox, &read_opts);
            tokio::pin!(fut);
            tokio::select! {
                _ = &mut fut => panic!("gated read should not complete before release"),
                _ = store.entered.notified() => {}
            }
            assert_eq!(store.active.load(Ordering::SeqCst), 1);
        }
        assert_eq!(store.active.load(Ordering::SeqCst), 0);
        assert!(store.opened.lock().unwrap().iter().all(|u| u == "mem://1983/front_full.tif"));
    }
}
