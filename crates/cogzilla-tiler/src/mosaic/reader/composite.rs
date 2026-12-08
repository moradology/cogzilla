use super::*;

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
                    let owned_alpha;
                    let alpha: &[u8] = match &mask {
                        RasterMask::AlphaU8(a) if a.len() == n => a.as_slice(),
                        _ => {
                            owned_alpha = mask.to_alpha_vec(n);
                            owned_alpha.as_slice()
                        }
                    };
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

    pub(super) async fn catalog_scene_hrefs(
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
                .await?;
            let q2 = make_query([-180.0, s_min, e2, n_max]);
            for sc in self
                .catalog
                .query_scenes_3857_async(&q2)
                .await?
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
                .await?
        };

        let hrefs = scenes
            .iter()
            .filter_map(|s| s.resolve_hrefs(&self.query.assets, true))
            .take(self.query.max_scenes.max(1))
            .collect();
        Ok((hrefs, used_coverage_pruning))
    }

    pub(super) async fn unpruned_remainder(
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

    pub(super) async fn composite_geobox(
        &self,
        geobox: &GeoBox,
        opts: &ReadOpts,
    ) -> Result<(RasterBuffer, usize, bool), TilerError> {
        let (planes, scenes_evaluated, gpu_used) =
            self.composite_geobox_planes(geobox, opts).await?;
        let mut slab = cogzilla_raster::AlignedF32Slab::new_uninit(planes.values.len());
        slab.as_mut_slice().copy_from_slice(&planes.values);
        Ok((
            RasterBuffer {
                geobox: geobox.clone(),
                storage: RasterStorage::ContiguousChw {
                    bands: planes.bands,
                    data: RasterPlanes::F32(slab),
                },
                mask: planes.mask,
                band_meta: planes.band_meta,
            },
            scenes_evaluated,
            gpu_used,
        ))
    }

    pub(super) async fn composite_geobox_planes(
        &self,
        geobox: &GeoBox,
        opts: &ReadOpts,
    ) -> Result<(super::encoding::CompositedPlanes, usize, bool), TilerError> {
        let probe = crate::work::current_cancel_probe();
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
        #[cfg(target_arch = "wasm32")]
        let max_ahead = if scene_hrefs
            .iter()
            .all(|h| h.iter().all(|u| u.starts_with("local://")))
        {
            // In-memory `local://` scenes have zero network RTT to overlap; streaming 1 scene at a
            // time recycles a single pooled `AlignedF32Slab` across all scenes without expanding
            // WASM linear memory.
            1
        } else {
            MOSAIC_SCENES_AHEAD.min(2)
        };
        #[cfg(not(target_arch = "wasm32"))]
        let max_ahead = MOSAIC_SCENES_AHEAD;
        let mut ahead =
            initial_mosaic_ahead(method, !is_bulk && method != Selection::First, max_ahead);
        let xyz_tile = crate::cog_reader::match_webmercator_xyz_tile(geobox);
        let can_reuse_xyz_vec = max_ahead == 1
            && post_exprs.is_none()
            && scene_read_opts.return_mask
            && scene_read_opts.nodata_override.is_none()
            && scene_read_opts.ortho == crate::ortho::OrthoOptions::default()
            && xyz_tile.is_some();
        let mut reused_scene_vec: Vec<f32> = Vec::new();
        let scene_read_opts_ref = &scene_read_opts;
        loop {
            if can_reuse_xyz_vec && scene_hrefs.iter().all(|h| h.len() == 1) {
                let Some(tile) = xyz_tile else { unreachable!() };
                for hrefs in &scene_hrefs {
                    if fold_step.as_ref().is_some_and(FoldStep::is_done) {
                        break;
                    }
                    probe.check()?;
                    let uri = &hrefs[0];
                    let res: Result<(usize, SampleType, DtypeRule, Option<f64>), TilerError> = async {
                        let reader = CogReader::open(Arc::clone(&self.ctx), uri)
                            .await
                            .map_err(|e| open_error(uri, e))?;
                        let full = reader.cog.index.full_res();
                        let has_extra_alpha = cogzilla_codec::alpha_channel_index(
                            full.samples_per_pixel as usize,
                            &full.extra_samples,
                        )
                        .is_some();
                        let (style, out_bands, _) = crate::reader::resolve_band_selection(
                            &scene_read_opts_ref.bands,
                            full.samples_per_pixel.max(1),
                            |_| Vec::new(),
                        )?;
                        let info = reader.info();
                        let st = info.sample_type;
                        let rule = DtypeRule::of(st);
                        let source_nodata = info.nodata;
                        if !has_extra_alpha
                            && let Some(bands_1based) = style.direct_band_indices()
                            && self
                                .ctx
                                .read_xyz_bands_into_vec(
                                    &reader.cog,
                                    tile,
                                    geobox.width,
                                    bands_1based,
                                    scene_read_opts_ref.resample,
                                    scene_read_opts_ref.unscale,
                                    &mut reused_scene_vec,
                                )
                                .await?
                        {
                            // Match `derive_slab_finite_mask`: any pixel where all bands are
                            // non-finite (including ±Inf on float sources) becomes NaN across all bands.
                            if matches!(st, SampleType::Float32 | SampleType::Float64)
                                && reused_scene_vec.iter().any(|v| v.is_infinite())
                            {
                                for px in 0..n_px {
                                    if (0..out_bands)
                                        .all(|b| !reused_scene_vec[b * n_px + px].is_finite())
                                    {
                                        for b in 0..out_bands {
                                            reused_scene_vec[b * n_px + px] = f32::NAN;
                                        }
                                    }
                                }
                            }
                            return Ok((out_bands, st, rule, source_nodata));
                        }
                        let (slab, nb, st, rule, source_nodata) =
                            Self::read_scene_planes(&self.ctx, hrefs, geobox, scene_read_opts_ref)
                                .await?;
                        reused_scene_vec.clear();
                        reused_scene_vec.extend_from_slice(slab.as_slice());
                        Ok((nb, st, rule, source_nodata))
                    }
                    .await;
                    let Some((mut nb, st, scene_rule, source_nodata)) =
                        tracker.observe_render(res, hrefs, tolerate)?
                    else {
                        continue;
                    };
                    scenes_evaluated += 1;
                    let whole = !opts.unscale && scene_rule.is_all_integer();
                    if let Some(r) = scene_rule
                        .resolve()
                        .and_then(|kind| SceneRounding::of(whole, kind, opts.resample))
                        .filter(|_| {
                            matches!(
                                scene_read_opts.bands,
                                BandSelection::All | BandSelection::Indices(_)
                            )
                        })
                    {
                        for v in &mut reused_scene_vec {
                            *v = r.apply_to(*v);
                        }
                    }
                    let flat_slice: &[f32] = if method == Selection::Count && reused_scene_vec.len() >= n_px {
                        nb = 1;
                        &reused_scene_vec[..n_px]
                    } else {
                        reused_scene_vec.as_slice()
                    };
                    let integer = !opts.unscale && scene_rule.is_all_integer();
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
                            )?;
                            let f = Fold::<f32>::try_new(
                                method,
                                nb,
                                n_px,
                                self.query.quality_expr.as_deref(),
                            )?;
                            OpenFold::new(f, st, scene_rule)
                        }
                    };
                    if method.by_last_band() && nb != open.bands() {
                        return Err(crate::mosaic::fold::inconsistent_last_band_layout(
                            method,
                            open.bands(),
                            nb,
                        ));
                    }
                    if flat_slice.len() != open.bands() * n_px {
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
                    )?;
                    let step = if method.by_last_band() {
                        let absent = opts.nodata_override.or(source_nodata).unwrap_or(0.0) as f32;
                        open.push_last_band_scene(
                            flat_slice.iter().copied(),
                            scene_rule,
                            integer,
                            absent,
                            None,
                        )
                    } else {
                        open.push_f32_scene_slice(flat_slice, scene_rule, integer)
                    };
                    let done = step.is_done();
                    fold_step = Some(step);
                    if done {
                        break;
                    }
                }
            } else {
                let pass_hrefs: &[Vec<String>] = &scene_hrefs;
                let mut idx = 0usize;
                let scenes = std::iter::from_fn(|| {
                    let hrefs = pass_hrefs.get(idx)?;
                    idx += 1;
                    let ctx = Arc::clone(&self.ctx);
                    let opts = scene_read_opts_ref.clone();
                    Some(async move {
                        let res =
                            TilerContext::<S>::scope_bulk_export(Self::read_scene_planes(
                                &ctx, hrefs, geobox, &opts,
                            ))
                            .await;
                        (hrefs, res)
                    })
                });
                let mut reading = OrderedLoads::new(scenes);
                while !fold_step.as_ref().is_some_and(FoldStep::is_done) {
                    probe.check()?;
                    let Some((hrefs, res)) = reading.next(ahead).await else {
                        break;
                    };
                    ahead = ramp_mosaic_ahead(ahead, max_ahead);
                    {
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
                        let (nb, flat_slice) = if method == Selection::Count && flat_slice.len() >= n_px {
                            (1, &flat_slice[..n_px])
                        } else {
                            (nb, flat_slice)
                        };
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
                                )?;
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
                                }?;
                                OpenFold::new(f, st, scene_rule)
                            }
                        };
                        if method.by_last_band() && nb != open.bands() {
                            return Err(crate::mosaic::fold::inconsistent_last_band_layout(method, open.bands(), nb));
                        }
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
                        )?;
                        let step = if method.by_last_band() {
                            let absent = opts.nodata_override.or(source_nodata).unwrap_or(0.0) as f32;
                            open.push_last_band_scene(flat_slice.iter().copied(), scene_rule, integer, absent, None)
                        } else if expr_flat.is_some() && method.accepts_quality_expr() {
                            open.push_scene_with_score_planes(
                                flat_slice.iter().copied(),
                                flat_raw.as_slice(),
                                scene_rule,
                                integer,
                            )
                        } else {
                            open.push_f32_scene_slice(flat_slice, scene_rule, integer)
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
        drop(reused_scene_vec);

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
                let metas =
                    build_composite_band_metas(method, post_exprs.is_some(), bands, sample_type);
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
                let metas = build_composite_band_metas(
                    method,
                    post_exprs.is_some(),
                    nb,
                    SampleType::Float32,
                );
                (nb, vec![f32::NAN; nb * n_px], metas)
            }
        };

        let mask = build_finite_alpha_mask(n_px, bands, |b, i| flat_values[b * n_px + i]);
        Ok((
            super::encoding::CompositedPlanes {
                bands,
                values: flat_values,
                mask,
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
}
