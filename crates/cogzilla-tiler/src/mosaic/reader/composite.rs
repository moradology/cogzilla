use super::*;
use crate::stac::multi_asset::{eval_window_expr, push_checked_slots};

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
    /// Whether any output pixel remained unfilled (nodata/masked) before output encoding.
    pub has_unfilled_pixels: bool,
}

/// Per-scene point sample returned by [`MosaicReader::point_assets`].
#[derive(Debug, Clone)]
pub struct MosaicAssetPoint {
    /// Scene identifier (STAC item ID, or joined asset href when ID is absent).
    pub name: String,
    /// Sampled value per band in 1-based band order; `None` indicates nodata or masked pixels.
    pub values: Vec<Option<f64>>,
    /// Raw 64-bit integer samples, aligned with `values` when present.
    pub exact_values: Vec<Option<serde_json::Number>>,
    /// Band names aligned 1-to-1 with `values` (e.g. `"b1"`, `"b2"`).
    pub band_names: Vec<String>,
    /// Band or asset descriptions aligned 1-to-1 with `values`.
    pub band_descriptions: Vec<String>,
}

impl MosaicAssetPoint {
    /// Point values with integer precision retained for JSON output.
    pub fn json_values(&self) -> Vec<Option<serde_json::Number>> {
        crate::plan::point_numbers(&self.values, &self.exact_values)
    }
}

/// Spatial mosaic reader combining a [`TilerContext<S>`], a pluggable [`SceneCatalog`], and a
/// [`MosaicQuery`], supporting `MOSAIC_SCENES_AHEAD` short-circuiting, full `Fold` stack reducers
/// (`First`, `Highest`, `Lowest`, `Mean`, `Median`, `Stdev`, `Percentile`, `Medoid`, `Iqr`,
/// `Count`, `LastBand*`, `QualityHigh`/`QualityLow`), and GPU compositing via `FoldGpuExt`.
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

    async fn read_scene_planes<U: AsRef<str>>(
        ctx: &Arc<TilerContext<S>>,
        hrefs: &[U],
        geobox: &GeoBox,
        base_opts: &ReadOpts,
        want_exact_last_band: bool,
    ) -> Result<
        (
            cogzilla_raster::AlignedF32Slab,
            usize,
            SampleType,
            DtypeRule,
            Option<f64>,
            Option<crate::mosaic::fold::SampledLastBand>,
        ),
        TilerError,
    > {
        let w = geobox.width as usize;
        let h = geobox.height as usize;
        let n = w * h;
        let north_up =
            crate::plan::grid::ValidatedGrid::try_new(geobox).is_ok_and(|g| g.is_north_up());

        if hrefs.len() == 1 {
            let only_href = hrefs[0].as_ref();
            let reader = CogReader::open(Arc::clone(ctx), only_href)
                .await
                .map_err(|e| open_error(only_href, e))?;
            let info = reader.info();
            let st = info.sample_type;
            let rule = DtypeRule::of(st);
            let source_nodata = info.nodata;
            // When `LastBandHigh`/`LastBandLow` compares a wide-dtype (e.g. UInt32/Int32/F64/U64/I64),
            // unscaled, or resampled score band, sample at source precision so `MosaicReader::read`
            // selects the exact same winning pixels as HTTP `mosaic/render_ops.rs` (#3354).
            let needs_exact_score = want_exact_last_band
                && (st.needs_f64()
                    || base_opts.unscale
                    || base_opts.resample != cogzilla_kernel::ResampleMode::Nearest);
            if needs_exact_score {
                if !north_up {
                    return Err(TilerError::BadRequest(
                        "exact LastBand* pixel selection requires a north-up grid for wide, unscaled, or resampled inputs".into(),
                    ));
                }
                if geobox.width > 4096 || geobox.height > 4096 {
                    return Err(TilerError::BadRequest(
                        "last-band score grid exceeds the sampler dimensions".into(),
                    ));
                }
                let bands_1based: Option<Vec<u16>> = match &base_opts.bands {
                    BandSelection::All => Some(crate::cog_reader::select_default_bands(
                        reader.cog.index.full_res(),
                        None,
                    )),
                    BandSelection::Indices(v) if !v.is_empty() => Some(v.clone()),
                    _ => None,
                };
                if let Some(bands_1based) = bands_1based {
                    let nb = bands_1based.len();
                    let working_bytes = n.saturating_mul(
                        2 * size_of::<f64>()
                            + nb.saturating_mul(size_of::<Option<u64>>() + size_of::<f64>())
                            + size_of::<Option<cogzilla_kernel::pixel_selection::LastBandScore>>(),
                    ) as u64;
                    let _bulk = (n > crate::context::BULK_EXPORT_PIXEL_THRESHOLD as usize)
                        .then(|| ctx.try_acquire_bulk_export_permit(working_bytes))
                        .transpose()?;
                    let _lease = (working_bytes > crate::context::WORKING_MEM_RESERVE_THRESHOLD)
                        .then(|| {
                            ctx.working_mem.try_acquire_at(
                                cogzilla_rt::WorkingMemorySite::BboxRender,
                                working_bytes,
                            )
                        })
                        .transpose()?;
                    let cog = ctx.with_nodata(&reader.cog, base_opts.nodata_override);
                    let req = crate::exact_f64::ExactF64RenderRequest {
                        bbox: geobox.bounds(),
                        dst_crs: &geobox.crs,
                        native_preview: false,
                        width: geobox.width,
                        height: geobox.height,
                        poly_mask: None,
                        bands_1based: &bands_1based,
                        resample: base_opts.resample,
                        nodata_override: None,
                        unscale: base_opts.unscale,
                        out_kind: st,
                        return_mask: true,
                        as_raw_f64: false,
                        allow_empty: false,
                        ortho: &base_opts.ortho,
                    };
                    let samples = crate::exact_f64::sample_exact_array(ctx, &cog, &req).await?;
                    let (slab, scores) = crate::mosaic::fold::SampledLastBand::from_exact_samples(
                        samples,
                        nb,
                        n,
                        st,
                        &cog.index,
                        None,
                        base_opts.unscale,
                        base_opts.resample,
                        true,
                    );
                    if let Some(slab) = slab {
                        return Ok((slab, nb, st, rule, source_nodata, Some(scores)));
                    }
                }
            }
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
                return Ok((slab, nb, st, rule, source_nodata, None));
            }
            let alpha = buf.mask.as_alpha_slice();
            let mut slab = cogzilla_raster::AlignedF32Slab::new_uninit(nb * n);
            let dst = slab.as_mut_slice();
            for b in 0..nb {
                let out = &mut dst[b * n..(b + 1) * n];
                if let Some(p) = buf.band_as_f32(b) {
                    out.copy_from_slice(&p);
                } else {
                    out.fill(f32::NAN);
                }
                if let Some(alpha) = alpha {
                    for (v, &a) in out.iter_mut().zip(alpha.iter()) {
                        if a == 0 {
                            *v = f32::NAN;
                        }
                    }
                }
            }
            return Ok((slab, nb, st, rule, source_nodata, None));
        }

        // Multi-asset scene: open each asset concurrently and stack band 1 of each.
        let single_opts = ReadOpts {
            bands: BandSelection::Indices(vec![1]),
            ..base_opts.clone()
        };
        let mut slots = Vec::new();
        if let BandSelection::Indices(indices) = &base_opts.bands {
            if indices.is_empty() {
                return Err(TilerError::BadRequest("empty mosaic band selection".into()));
            }
            push_checked_slots(&mut slots, indices, hrefs.len(), false, "band index")?;
        } else {
            slots.extend(0..hrefs.len());
        }
        let last_pos = slots.len().saturating_sub(1);
        let futs = slots.into_iter().enumerate().map(|(pos, slot)| {
            let uri = &hrefs[slot];
            let ctx = Arc::clone(ctx);
            let opts = single_opts.clone();
            let uri = uri.as_ref();
            let is_score_asset = want_exact_last_band && pos == last_pos;
            async move {
                let reader = CogReader::open(Arc::clone(&ctx), uri)
                    .await
                    .map_err(|e| open_error(uri, e))?;
                let info = reader.info();
                let st = info.sample_type;
                let source_nodata = info.nodata;
                let needs_exact_score = is_score_asset
                    && (st.needs_f64()
                        || opts.unscale
                        || opts.resample != cogzilla_kernel::ResampleMode::Nearest);
                if needs_exact_score {
                    if !north_up {
                        return Err(TilerError::BadRequest(
                            "exact LastBand* pixel selection requires a north-up grid for wide, unscaled, or resampled inputs".into(),
                        ));
                    }
                    if geobox.width > 4096 || geobox.height > 4096 {
                        return Err(TilerError::BadRequest(
                            "last-band score grid exceeds the sampler dimensions".into(),
                        ));
                    }
                    let working_bytes = n.saturating_mul(
                        2 * size_of::<f64>()
                            + (size_of::<Option<u64>>() + size_of::<f64>())
                            + size_of::<Option<cogzilla_kernel::pixel_selection::LastBandScore>>(),
                    ) as u64;
                    let _bulk = (n > crate::context::BULK_EXPORT_PIXEL_THRESHOLD as usize)
                        .then(|| ctx.try_acquire_bulk_export_permit(working_bytes))
                        .transpose()?;
                    let _lease = (working_bytes > crate::context::WORKING_MEM_RESERVE_THRESHOLD)
                        .then(|| {
                            ctx.working_mem.try_acquire_at(
                                cogzilla_rt::WorkingMemorySite::BboxRender,
                                working_bytes,
                            )
                        })
                        .transpose()?;
                    let cog = ctx.with_nodata(&reader.cog, opts.nodata_override);
                    let req = crate::exact_f64::ExactF64RenderRequest {
                        bbox: geobox.bounds(),
                        dst_crs: &geobox.crs,
                        native_preview: false,
                        width: geobox.width,
                        height: geobox.height,
                        poly_mask: None,
                        bands_1based: &[1],
                        resample: opts.resample,
                        nodata_override: None,
                        unscale: opts.unscale,
                        out_kind: st,
                        return_mask: true,
                        as_raw_f64: false,
                        allow_empty: false,
                        ortho: &opts.ortho,
                    };
                    return match crate::exact_f64::sample_exact_array(&ctx, &cog, &req).await {
                        Ok(samples) => {
                            let (slab, scores) =
                                crate::mosaic::fold::SampledLastBand::from_exact_samples(
                                    samples,
                                    1,
                                    n,
                                    st,
                                    &cog.index,
                                    None,
                                    opts.unscale,
                                    opts.resample,
                                    true,
                                );
                            let buf = RasterBuffer {
                                geobox: geobox.clone(),
                                storage: RasterStorage::ContiguousChw {
                                    bands: 1,
                                    data: RasterPlanes::F32(
                                        slab.unwrap_or_else(|| {
                                            cogzilla_raster::AlignedF32Slab::new_uninit(0)
                                        }),
                                    ),
                                },
                                mask: RasterMask::AllValid,
                                band_meta: vec![BandMeta::default()],
                            };
                            Ok(Ok((buf, st, source_nodata, Some(scores))))
                        }
                        Err(e @ (TilerError::NotFound(_) | TilerError::OutOfBounds(_))) => {
                            Ok(Err(e))
                        }
                        Err(e) => Err(e),
                    };
                }
                // Out of bounds is held back, so a sibling's failed open (an error) wins over it.
                match reader.read(geobox, &opts).await {
                    Ok(buf) => Ok::<_, TilerError>(Ok((buf, st, source_nodata, None))),
                    Err(e @ (TilerError::NotFound(_) | TilerError::OutOfBounds(_))) => Ok(Err(e)),
                    Err(e) => Err(e),
                }
            }
        });
        let mut bufs = try_join_all(futs)
            .await?
            .into_iter()
            .collect::<Result<Vec<_>, _>>()?;
        let nb = bufs.len();
        let st = bufs
            .first()
            .map(|(_, s, _, _)| *s)
            .unwrap_or(SampleType::Float32);
        let rule: DtypeRule = bufs.iter().map(|(_, s, _, _)| *s).collect();
        // `LastBand*` compares the last stacked band, so take declared nodata from the last asset
        // (identical to `first()` for single-asset scenes).
        let source_nodata = bufs.last().and_then(|(_, _, nd, _)| *nd);
        let exact_scores = bufs.last_mut().and_then(|(_, _, _, sc)| sc.take());
        let mut slab = cogzilla_raster::AlignedF32Slab::new_uninit(nb * n);
        let dst = slab.as_mut_slice();
        for (b, (buf, _, _, _)) in bufs.into_iter().enumerate() {
            let out = &mut dst[b * n..(b + 1) * n];
            let alpha = buf.mask.as_alpha_slice();
            if let Some(p) = buf.band_as_f32(0)
                && p.len() >= n
            {
                out.copy_from_slice(&p[..n]);
            } else {
                out.fill(f32::NAN);
            }
            if let Some(alpha) = alpha {
                for (v, &a) in out.iter_mut().zip(alpha.iter()) {
                    if a == 0 {
                        *v = f32::NAN;
                    }
                }
            }
        }
        Ok((slab, nb, st, rule, source_nodata, exact_scores))
    }

    pub(super) async fn catalog_scene_hrefs(
        &self,
        geobox: &GeoBox,
        allow_coverage_pruning: bool,
    ) -> Result<(Vec<SceneUris>, bool), TilerError> {
        let wgs = geobox.bounds_wgs84();
        let [w, _, e, _] = wgs;
        let is_dateline_split = e > 180.0 || w > e || w < -180.0;
        let mercator_rows = matches!(geobox.crs, CrsModel::WEB_MERCATOR);
        let grid_crs_supported = matches!(geobox.crs, CrsModel::WEB_MERCATOR | CrsModel::WGS84);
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
        let hrefs = self.lookup_scenes(wgs, grid, self.query.scan_limit).await?;
        Ok((hrefs, grid.is_some()))
    }

    async fn lookup_scenes(
        &self,
        wgs: [f64; 4],
        grid: Option<cogzilla_catalog::coverage::SampleGrid>,
        scan_limit: Option<usize>,
    ) -> Result<Vec<SceneUris>, TilerError> {
        let make_query = |sub_wgs: [f64; 4]| CatalogQuery {
            bbox_3857: wgs84_bbox_to_3857(sub_wgs),
            wgs84_bbox: Some(sub_wgs),
            grid,
            assets: self.query.assets.clone(),
            datetime: self.query.datetime.clone(),
            collections: self.query.collections.clone(),
            filter: self.query.cql2_filter.clone(),
            filter_lang: self.query.cql2_filter_lang.clone(),
            scan_limit,
            sort_by_datetime: self.query.sort_by_datetime,
            allow_coverage_pruning: grid.is_some(),
        };
        let mut hrefs = crate::mosaic::lookup_wgs84(
            wgs,
            self.catalog.supports_wrapped_bbox(),
            scan_limit,
            |bbox| {
                let query = make_query(bbox);
                async move { self.catalog.lookup_scene_uris_3857(&query).await }
            },
        )
        .await?;

        hrefs.truncate(self.query.max_scenes.max(1));
        Ok(hrefs)
    }

    pub(super) async fn unpruned_remainder(
        &self,
        geobox: &GeoBox,
        tried: Vec<SceneUris>,
    ) -> Result<Vec<SceneUris>, TilerError> {
        let remaining = self.query.max_scenes.max(1).saturating_sub(tried.len());
        if tried.is_empty() || remaining == 0 {
            return Ok(Vec::new());
        }
        let seen: std::collections::HashSet<SceneUris> = tried.into_iter().collect();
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
            self.composite_geobox_planes(geobox, opts, false).await?;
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

    // An intersecting catalog tile may miss the actual TIFF. Reuse that scene's
    // header, or probe the catalog extent on a tile miss. Never decode pixels.
    async fn default_band_count(&self, bounds: Option<[f64; 4]>) -> Result<usize, TilerError> {
        let info = self.info();
        let limit = self
            .query
            .max_scenes
            .max(1)
            .min(self.query.scan_limit.unwrap_or(usize::MAX));
        let scenes = self
            .lookup_scenes(bounds.unwrap_or(info.bounds_wgs84), None, Some(limit))
            .await?;
        for uri in scenes.iter().filter_map(SceneUris::first_str) {
            match self.ctx.open_cog(uri).await {
                Ok(cog) => {
                    return Ok(usize::from(crate::output::data_band_count(
                        cog.index.full_res(),
                    )));
                }
                Err(e) if self.query.tolerate_asset_failure && is_skippable_scene_error(&e) => {
                    continue;
                }
                Err(e) => return Err(e),
            }
        }
        Ok(usize::from(info.band_count))
    }

    // No scene supplied a plane count. Preserve the requested output schema,
    // including reducers that consume the final score band.
    pub(super) async fn empty_band_metas(
        &self,
        bands: &BandSelection,
        bounds: Option<[f64; 4]>,
    ) -> Result<Vec<BandMeta>, TilerError> {
        let method = self.query.pixel_selection;
        let raw = match bands {
            _ if method == Selection::Count => 1,
            BandSelection::Indices(indices) => indices.len(),
            BandSelection::ExprMulti(progs) => progs.len(),
            BandSelection::All if self.query.assets.is_empty() => {
                self.default_band_count(bounds).await?
            }
            BandSelection::All => self.query.assets.len(),
            _ => 1,
        };
        let nb = if method.by_last_band() {
            raw.saturating_sub(1).max(1)
        } else {
            raw.max(1)
        };
        let expr = matches!(bands, BandSelection::Expr(_) | BandSelection::ExprMulti(_));
        Ok(build_composite_band_metas(
            method,
            expr,
            nb,
            SampleType::Float32,
        ))
    }

    pub(super) async fn composite_geobox_planes(
        &self,
        geobox: &GeoBox,
        opts: &ReadOpts,
        require_all_valid: bool,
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

        let halo = if post_exprs.is_some() {
            opts.bands.halo_pixels()
        } else {
            0
        };
        let padded = (halo > 0)
            .then(|| geobox.pad_pixels(halo as u32))
            .transpose()?;
        let scene_grid = padded.as_ref().unwrap_or(geobox);
        let scene_pixels = scene_grid.width as usize * scene_grid.height as usize;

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
        let max_ahead = MOSAIC_SCENES_AHEAD;
        let mut ahead =
            initial_mosaic_ahead(method, !is_bulk && method != Selection::First, max_ahead);
        let scene_read_opts_ref = &scene_read_opts;
        let want_exact_last_band = method.by_last_band() && post_exprs.is_none();
        loop {
            {
                let pass_hrefs: &[SceneUris] = &scene_hrefs;
                let mut idx = 0usize;
                let scenes = std::iter::from_fn(|| {
                    let hrefs = pass_hrefs.get(idx)?.as_slice();
                    idx += 1;
                    let ctx = Arc::clone(&self.ctx);
                    let opts = scene_read_opts_ref.clone();
                    Some(async move {
                        let res = TilerContext::<S>::scope_bulk_export(Self::read_scene_planes(
                            &ctx,
                            hrefs,
                            scene_grid,
                            &opts,
                            want_exact_last_band,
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
                        let (mut slab, raw_nb, mut st, mut scene_rule, source_nodata, exact_scores) =
                            item;
                        let mut flat_raw = slab.as_mut_slice();
                        if require_all_valid {
                            crate::bbox::mask_expression_outputs(flat_raw, n_px);
                        }
                        let mut nb = raw_nb;
                        scenes_evaluated += 1;
                        // Each scene's values round as read (SceneRounding::of), the bands it reads
                        // as they are; an expression's output does not.
                        let plain_round = |rule: DtypeRule| {
                            let whole = !opts.unscale && rule.is_all_integer();
                            rule.resolve()
                                .and_then(|kind| SceneRounding::of(whole, kind, opts.resample))
                        };
                        let expr_flat: Option<Vec<f32>> = if let Some(ref progs) = post_exprs {
                            let src_slices: Vec<_> = flat_raw.chunks_exact(scene_pixels).collect();
                            let mut out_flat = Vec::with_capacity(progs.len() * n_px);
                            for prog in progs {
                                out_flat.extend(eval_window_expr(prog, &src_slices, w, h, halo)?);
                            }
                            // Compact raw bands in place for validity and quality scoring.
                            // Each destination row precedes its padded source row.
                            if halo > 0 {
                                let stride = scene_grid.width as usize;
                                for b in 0..raw_nb {
                                    for y in 0..h {
                                        let start = b * scene_pixels + (y + halo) * stride + halo;
                                        flat_raw.copy_within(start..start + w, b * n_px + y * w);
                                    }
                                }
                                flat_raw = &mut flat_raw[..raw_nb * n_px];
                            }
                            // Leave expression outputs NaN wherever the scene had no valid input band
                            // (mirrors `pgstac_ops::warp_math::band_math`), so NaN-aware `where(...)`
                            // cannot turn a scene's nodata pixel into a valid value that wins the fold.
                            // The bands as read then score the scene, rounded as read.
                            let score_round =
                                plain_round(scene_rule).filter(|_| method.accepts_quality_expr());
                            let mut any_valid = vec![false; n_px];
                            for plane in flat_raw.chunks_exact_mut(n_px) {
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
                            crate::bbox::mask_expression_outputs(&mut out_flat, n_px);
                            nb = progs.len();
                            st = SampleType::Float32;
                            scene_rule = DtypeRule::of(SampleType::Float32);
                            Some(out_flat)
                        } else {
                            None
                        };
                        let plain = matches!(
                            scene_read_opts.bands,
                            BandSelection::All | BandSelection::Indices(_)
                        );
                        if let Some(r) =
                            plain_round(scene_rule).filter(|_| plain && expr_flat.is_none())
                        {
                            // A pass of its own vectorises; inside the fold's loop it cost about 3%.
                            for v in flat_raw.iter_mut() {
                                *v = r.apply_to(*v);
                            }
                        }
                        let flat_slice: &[f32] = expr_flat.as_deref().unwrap_or(flat_raw);
                        let (nb, flat_slice) =
                            if method == Selection::Count && flat_slice.len() >= n_px {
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
                            return Err(crate::mosaic::fold::inconsistent_last_band_layout(
                                method,
                                open.bands(),
                                nb,
                            ));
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
                            let absent =
                                opts.nodata_override.or(source_nodata).unwrap_or(0.0) as f32;
                            open.push_last_band_scene(
                                flat_slice.iter().copied(),
                                scene_rule,
                                integer,
                                absent,
                                exact_scores
                                    .as_ref()
                                    .map(crate::mosaic::fold::SampledLastBand::borrowed),
                            )
                        } else if expr_flat.is_some() && method.accepts_quality_expr() {
                            open.push_scene_with_score_planes(
                                flat_slice.iter().copied(),
                                flat_raw,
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

        if !tracker.any_ok()
            && let Some(err) = tracker.last_err.take()
        {
            return Err(err);
        }

        let closed = fold_step.map(FoldStep::into_closed);
        let (selected, sample_type, gpu_used): (Option<Selected<f32>>, SampleType, bool) =
            match closed {
                Some(c) => {
                    let (sel, _first_st, widest_st, gpu_used) = c.finish_with_backend(
                        &self.ctx,
                        geobox.width,
                        geobox.height,
                        n_px >= 65_536,
                    );
                    (sel, widest_st, gpu_used)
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
                let metas = self.empty_band_metas(&opts.bands, None).await?;
                let nb = metas.len();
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
