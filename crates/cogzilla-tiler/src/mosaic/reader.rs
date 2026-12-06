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
mod tests;
