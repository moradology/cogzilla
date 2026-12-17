use super::*;

#[cfg(feature = "polygon-stats")]
impl<S: CogBlockStore, C: SceneCatalog + ?Sized> MosaicReader<S, C> {
    async fn polygon_scenes(&self, bounds: [f64; 4]) -> Result<Vec<SceneUris>, TilerError> {
        let probe = GeoBox::from_bbox(bounds, CrsModel::WGS84, 1, 1)?;
        Ok(self.catalog_scene_hrefs(&probe, false).await?.0)
    }
}

// A projected envelope is conservative for curved edges. Test all four
// corners in pixel space so the same check also works on rotated grids.
#[cfg(feature = "polygon-stats")]
fn covers_zone(info: &DatasetInfo, bounds: [f64; 4]) -> bool {
    let (Some(crs), Some(inverse)) = (&info.crs, info.native_affine.and_then(|a| a.invert()))
    else {
        return false;
    };
    let Some([w, s, e, n]) = crate::geo::project_wgs84_bounds(bounds, crs) else {
        return false;
    };
    [(w, s), (w, n), (e, s), (e, n)].into_iter().all(|(x, y)| {
        let (c, r) = inverse.forward(x, y);
        (0.0..=f64::from(info.width)).contains(&c) && (0.0..=f64::from(info.height)).contains(&r)
    })
}

impl<S: CogBlockStore, C: SceneCatalog + ?Sized> DatasetReader for MosaicReader<S, C> {
    fn working_mem(&self) -> Option<&Arc<cogzilla_rt::WorkingMemoryBudget>> {
        Some(&self.ctx.working_mem)
    }

    fn info(&self) -> DatasetInfo {
        mosaic_dataset_info(
            self.bounds_wgs84.or_else(|| self.catalog.bounds_wgs84()),
            self.minzoom,
            self.maxzoom,
            1,
        )
    }

    fn try_info(&self) -> Result<DatasetInfo, TilerError> {
        mosaic_try_info(
            self.bounds_wgs84.or_else(|| self.catalog.bounds_wgs84()),
            self.info(),
        )
    }

    #[cfg(feature = "polygon-stats")]
    async fn stats_band_names(
        &self,
        bounds: [f64; 4],
        opts: &ReadOpts,
    ) -> Result<Vec<String>, TilerError> {
        Ok(self
            .empty_band_metas(&opts.bands, Some(bounds))
            .await?
            .into_iter()
            .map(|m| m.name)
            .collect())
    }

    #[cfg(feature = "polygon-stats")]
    async fn stats_reference_grid(
        &self,
        bounds: [f64; 4],
        ortho: &crate::ortho::OrthoOptions,
    ) -> Result<Option<GeoBox>, TilerError> {
        let scenes = self.polygon_scenes(bounds).await?;
        if scenes.is_empty() {
            // One masked cell is enough to obtain the empty composite's band schema.
            return Ok(Some(GeoBox::from_bbox(bounds, CrsModel::WGS84, 1, 1)?));
        }
        // The first scene defines a lattice, but its footprint may exclude neighbors.
        // Keep lazy opening when the first grid already contains the entire request.
        let mut infos = Vec::new();
        for uri in scenes.iter().flat_map(|scene| scene.as_slice()) {
            let cog = match self.ctx.open_cog(uri.as_ref()).await {
                Err(e) if self.query.tolerate_asset_failure && is_skippable_scene_error(&e) => {
                    continue;
                }
                result => result?,
            };
            let info = CogReader::from_opened(self.ctx.clone(), cog).info_with_ortho(ortho)?;
            if infos.is_empty() && covers_zone(&info, bounds) {
                return crate::polygon_stats::reference_grid(info);
            }
            infos.push(info);
        }
        let Some(first) = infos.first().cloned() else {
            return Err(TilerError::NotFound("no mosaic reference scene".into()));
        };
        let combined =
            crate::stac::reader::combine_asset_infos(infos, &[], None, EpochFootprintMode::Union);
        if combined.native_affine.is_some() && combined.crs.is_some() {
            return crate::polygon_stats::reference_grid(combined);
        }
        crate::polygon_stats::union_reference_grid(
            crate::polygon_stats::reference_grid(first)?,
            combined.bounds_wgs84,
        )
    }

    #[cfg(feature = "polygon-stats")]
    async fn native_stats_dims(
        &self,
        bounds: [f64; 4],
        width: Option<u32>,
        height: Option<u32>,
        ortho: &crate::ortho::OrthoOptions,
    ) -> Result<(u32, u32), TilerError> {
        let scenes = self.polygon_scenes(bounds).await?;
        if scenes.is_empty() {
            // An empty mosaic has no native scale. One masked cell suffices unless sized explicitly.
            return Ok(crate::plan::dims::bbox_aspect_dims(
                bounds, 1, width, height,
            ));
        }
        let cog = crate::mosaic::engine::stats_reference_cog(
            &self.ctx,
            scenes
                .iter()
                .filter_map(|scene| scene.first().map(|uri| uri.as_ref())),
            self.query.tolerate_asset_failure,
        )
        .await?;
        Ok(crate::plan::dims::resolve_bbox_query_dims_with_ortho(
            &self.ctx,
            &cog,
            &CrsModel::WGS84,
            bounds,
            bounds,
            0,
            width,
            height,
            ortho,
        ))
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
            if plan.custom_algorithm.is_some() {
                return crate::reader::render_via_read(self, &geobox, &plan).await;
            }
            use crate::output::product::ValidatedProduct;

            let (product, target_geobox) = crate::reader::prepare_render_target(&geobox, &plan)?;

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
                        false,
                    )
                    .await?
                    .output);
            }

            // Full `Selection::First` bbox renderer supporting every `RenderStyle`,
            // `custom_colormap`, `color_formula`, JPEG quality, `GeoTiff`, `ortho`, and arbitrary CRS.
            if self.query.pixel_selection == Selection::First && self.query.quality_expr.is_none() {
                #[cfg(not(target_arch = "wasm32"))]
                if matches!(product, ValidatedProduct::GeoTiff(_)) {
                    crate::reader::check_geotiff_render_dims(&target_geobox)?;
                }
                return self
                    .render_first_selection_bbox(&target_geobox, &plan)
                    .await;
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
            // Validate post-selection band arity before rendering pixels (#3395):
            // `Count` collapses the composite to 1 scalar band; `LastBandHigh`/`LastBandLow`
            // strip 1 score band unless a separate `quality_expr` supplies the score.
            let requested_bands = match &bands {
                BandSelection::Indices(v) => Some(v.len()),
                BandSelection::Expr(_) => Some(1),
                BandSelection::ExprMulti(v) => Some(v.len()),
                _ => None,
            };
            let post_bands = if self.query.pixel_selection == Selection::Count {
                Some(1)
            } else if self.query.pixel_selection.by_last_band()
                && self.query.quality_expr.is_none()
            {
                requested_bands.map(|n| n.saturating_sub(1))
            } else {
                requested_bands
            };
            if let Some(avail) = post_bands {
                let required = match &plan.style {
                    RenderStyle::Spectral { expr, .. } => expr.required_bands(),
                    RenderStyle::SarRgb { .. } => 2,
                    RenderStyle::Rgb { .. }
                    | RenderStyle::LuptonRgb { .. }
                    | RenderStyle::ExprRgb { .. } => 3,
                    RenderStyle::SingleBand { .. }
                    | RenderStyle::Terrain { .. }
                    | RenderStyle::ExprVm { .. } => 1,
                    _ => 0,
                };
                if avail < required {
                    return Err(TilerError::BadRequest(format!(
                        "pixel_selection={} produces {avail} band(s), but style {} requires {required}",
                        self.query.pixel_selection.name(),
                        plan.style.variant_name(),
                    )));
                }
            }
            let read_opts = ReadOpts {
                bands,
                resample: plan.resample,
                unscale: plan.unscale,
                nodata_override: plan.nodata_override,
                return_mask: true,
                ortho: plan.ortho.clone(),
            };
            let (composited, _, gpu_used) = self
                .composite_geobox_planes(
                    &target_geobox,
                    &read_opts,
                    plan.style.requires_all_rgb_valid(),
                )
                .await?;
            let mut out =
                encode_mosaic_composited_planes(&target_geobox, &composited, &plan, product)?;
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
            let (geobox, read_opts) = point_query_geobox_and_opts(lon, lat, &opts)?;
            let (buf, _, _) = self.composite_geobox(&geobox, &read_opts).await?;
            Ok(raster_buffer_to_point_result(&buf, lon, lat, true))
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
            let (geobox, read_opts) = stats_query_geobox_and_opts(self, bounds, &opts).await?;
            let (buf, _, _) = self.composite_geobox(&geobox, &read_opts).await?;
            Ok(raster_buffer_to_statistics(&buf, &opts.stats))
        }
    }
}
