use super::*;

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
        let (footprint_mode, referenced_epochs) =
            inspect_temporal_window_expr(&expr, windows.len())?;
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
    fn working_mem(&self) -> Option<&Arc<cogzilla_rt::WorkingMemoryBudget>> {
        Some(&self.ctx.working_mem)
    }

    fn info(&self) -> DatasetInfo {
        let band_count = self
            .expression
            .split(';')
            .filter(|s| !s.trim().is_empty())
            .count()
            .max(1) as u16;
        mosaic_dataset_info(
            self.bounds_wgs84.or_else(|| self.catalog.bounds_wgs84()),
            self.catalog.minzoom(),
            self.catalog.maxzoom(),
            band_count,
        )
    }

    fn try_info(&self) -> Result<DatasetInfo, TilerError> {
        mosaic_try_info(
            self.bounds_wgs84.or_else(|| self.catalog.bounds_wgs84()),
            self.info(),
        )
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
                let reader = MosaicReader::new(Arc::clone(&self.ctx), Arc::clone(&self.catalog), q);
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

            let mask = build_finite_alpha_mask(n_px, out_planes.len(), |b, i| out_planes[b][i]);
            let refs: Vec<&[f32]> = out_planes.iter().map(Vec::as_slice).collect();
            Ok(RasterBuffer {
                geobox,
                storage: RasterStorage::ContiguousChw {
                    bands: out_planes.len(),
                    data: RasterPlanes::from_f32_planes(&refs),
                },
                mask,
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
            let (geobox, read_opts) = point_query_geobox_and_opts(lon, lat, &opts)?;
            let buf = self.read(&geobox, &read_opts).await?;
            Ok(raster_buffer_to_point_result(&buf, lon, lat, false))
        }
    }

    #[cfg(feature = "zonal")]
    fn statistics(
        &self,
        opts: &DatasetStatsOpts,
    ) -> impl std::future::Future<Output = Result<DatasetStatistics, TilerError>> + cogzilla_io::MaybeSend
    {
        let bounds = self.info().bounds_wgs84;
        let opts = opts.clone();
        async move {
            let mut query = self.base_query.clone();
            if let Some(first) = self.windows.first() {
                query.datetime = Some(first.datetime.clone());
            }
            let reference = MosaicReader::new(self.ctx.clone(), self.catalog.clone(), query);
            let (geobox, read_opts) =
                stats_query_geobox_and_opts(&reference, bounds, &opts).await?;
            let buf = self.read(&geobox, &read_opts).await?;
            Ok(raster_buffer_to_statistics(&buf, &opts.stats))
        }
    }
}
