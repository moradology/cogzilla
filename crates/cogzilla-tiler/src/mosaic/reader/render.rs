use super::*;

impl<S: CogBlockStore, C: SceneCatalog + ?Sized> MosaicReader<S, C> {
    /// Shared WebMercator XYZ fast-path eligibility check for [`Self::try_render_fast_scenes`]
    /// and [`DatasetReader::render`]. `npy` admits `Npy`, which has the same samples as `RawF32`;
    /// the HTTP tile route leaves it to the bbox renderer.
    pub(super) fn xyz_fast_path_tile(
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
            if npy && fmt == OutputFormat::Npy {
                OutputFormat::RawF32
            } else {
                fmt
            },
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

    #[allow(clippy::too_many_arguments)]
    pub(super) async fn render_fast_xyz_scenes<H, U>(
        &self,
        scenes: &[H],
        tile: cogzilla_proj::TileCoord,
        tile_size: u32,
        fmt: OutputFormat,
        plan: &RenderPlan,
        with_report: bool,
        probe_unfilled: bool,
    ) -> Result<MosaicRenderReport, TilerError>
    where
        H: AsRef<[U]>,
        U: AsRef<str>,
    {
        if scenes.is_empty() {
            return Ok(MosaicRenderReport {
                output: EncodedOutput {
                    bytes: crate::encode::empty_tile_for_style(tile_size, fmt, &plan.style),
                    content_type: raster_content_type(fmt),
                    path: RenderPath::FusedCpu,
                },
                failed_assets: Vec::new(),
                has_unfilled_pixels: true,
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
            format: if needs_rgba_post {
                OutputFormat::RawRgba
            } else {
                fmt
            },
            unscale: plan.unscale,
        };
        let (raw, failed_assets, path, has_unfilled_pixels) = if with_report {
            self.ctx
                .render_mosaic_scenes_style_with_coverage(
                    scenes,
                    dispatch,
                    self.query.tolerate_asset_failure,
                    probe_unfilled,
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
            (raw, Vec::new(), path, false)
        };
        let output = if !needs_rgba_post {
            EncodedOutput {
                bytes: raw,
                content_type: raster_content_type(fmt),
                path,
            }
        } else {
            let dim = tile_size as usize;
            let mut buf = Vec::new();
            let rgba = match plan.color_formula.as_ref() {
                Some(cf) => {
                    buf.extend_from_slice(&raw);
                    cf.apply_rgba(
                        buf.as_chunks_mut::<4>().0,
                        cogzilla_kernel::color_formula::Transparent::Skip,
                    );
                    &buf[..]
                }
                None => &raw[..],
            };
            let bytes = crate::encode::encode_rgba_output(dim, dim, rgba, fmt, plan.return_mask);
            EncodedOutput {
                bytes,
                content_type: raster_content_type(fmt),
                path,
            }
        };
        Ok(MosaicRenderReport {
            output,
            failed_assets,
            has_unfilled_pixels,
        })
    }

    /// Fast-path front-to-back WebMercator XYZ tile render over pre-resolved `scenes`.
    /// Returns `Ok(None)` when the request requires the general pixel-selection / bbox renderer.
    pub async fn try_render_fast_scenes(
        &self,
        scenes: &[Vec<String>],
        geobox: &GeoBox,
        plan: &RenderPlan,
    ) -> Result<Option<MosaicRenderReport>, TilerError> {
        self.try_render_fast_scenes_with_coverage(scenes, geobox, plan, false)
            .await
    }

    /// Like [`Self::try_render_fast_scenes`], tracking exact pre-encoding pixel coverage when
    /// `probe_unfilled` is `true` so callers can retry unpruned catalog scenes without decoding
    /// encoded tile bytes (#3354).
    pub async fn try_render_fast_scenes_with_coverage(
        &self,
        scenes: &[Vec<String>],
        geobox: &GeoBox,
        plan: &RenderPlan,
        probe_unfilled: bool,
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
        if (probe_unfilled || scenes.len() > 1 || scenes.first().is_some_and(|s| s.len() > 1))
            && let Some(report) = self
                .try_render_integer_selection(Some(scenes), geobox, plan)
                .await?
        {
            return Ok(Some(report));
        }
        Ok(Some(
            self.render_fast_xyz_scenes(
                scenes,
                tile,
                geobox.width,
                fmt,
                plan,
                true,
                probe_unfilled,
            )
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
        let probe = crate::work::current_cancel_probe();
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
        let scenes = self.catalog.lookup_scenes_3857(&cq).await?;

        let mut out = Vec::new();
        let mut last_asset_err: Option<TilerError> = None;
        let tolerate = self.query.tolerate_asset_failure;

        for scene_meta in scenes.into_iter().take(self.query.max_scenes.clamp(1, 16)) {
            probe.check()?;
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
                            exact_values: pt.exact_values,
                            band_names: pt.band_names,
                            band_descriptions,
                        });
                    }
                    Err(e) if e.is_outside_coverage() => {
                        continue;
                    }
                    Err(e) if tolerate && is_skippable_scene_error(&e) => {
                        last_asset_err = Some(open_error(&hrefs[0], e));
                        continue;
                    }
                    Err(e) => return Err(open_error(&hrefs[0], e)),
                }
            } else {
                let mut combined_exact = Vec::with_capacity(hrefs.len());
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
                            combined_exact.push(pt.exact_values.first().cloned().flatten());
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
                        Err(e) if e.is_outside_coverage() => {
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
                    exact_values: combined_exact,
                    band_names: combined_names,
                    band_descriptions: combined_descs,
                });
            }
        }
        if out.is_empty() {
            if let Some(err) = last_asset_err {
                return Err(err);
            }
            return Err(TilerError::Empty);
        }
        Ok(out)
    }

    pub(super) async fn try_render_integer_selection(
        &self,
        scenes: Option<&[Vec<String>]>,
        grid: &GeoBox,
        plan: &RenderPlan,
    ) -> Result<Option<MosaicRenderReport>, TilerError> {
        // Check both paths here so ineligible requests skip the catalog query.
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
        match scenes {
            Some(scenes) => {
                self.try_render_integer_selection_inner(scenes, grid, plan)
                    .await
            }
            None => {
                let (queried, _) = self.catalog_scene_hrefs(grid, false).await?;
                self.try_render_integer_selection_inner(&queried, grid, plan)
                    .await
            }
        }
    }

    async fn try_render_integer_selection_inner<H, U>(
        &self,
        scenes: &[H],
        grid: &GeoBox,
        plan: &RenderPlan,
    ) -> Result<Option<MosaicRenderReport>, TilerError>
    where
        H: AsRef<[U]>,
        U: AsRef<str>,
    {
        let probe = crate::work::current_cancel_probe();
        use crate::exact_f64::{
            ExactF64RenderRequest, exact_output_kind, sample_exact_array, sample_exact_stack,
        };
        use crate::mosaic::fold::IntegerFold;

        let method = self.query.pixel_selection;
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
            .try_acquire_at(cogzilla_rt::WorkingMemorySite::BboxRender, 0)?;
        for scene_entry in scenes {
            let hrefs = scene_entry.as_ref();
            probe.check()?;
            let cogs = match try_join_all(hrefs.iter().map(|uri| async {
                let cog = self.ctx.open_cog(uri.as_ref()).await?;
                Ok(self.ctx.with_nodata(&cog, plan.nodata_override))
            }))
            .await
            {
                Ok(cogs) if cogs.is_empty() => continue,
                Ok(cogs) => cogs,
                Err(err) => {
                    tracker.record_open_error(
                        hrefs,
                        err,
                        self.query.tolerate_asset_failure,
                        false,
                    )?;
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
            WideFold::check_held_limit(
                method,
                taken + 1,
                bands.len(),
                pixels,
                limit,
                "mosaic scenes",
            )?;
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
            let Some(mut scene) =
                tracker.observe_render(res, hrefs, self.query.tolerate_asset_failure)?
            else {
                continue;
            };
            if plan.style.requires_all_rgb_valid() {
                scene.mask_partial_rgb();
            }
            taken += 1;
            let _ = first_index.get_or_insert_with(|| Arc::clone(&cogs[0].index));
            let active = if let Some(ref mut active) = fold {
                active
            } else {
                let quality = self.query.quality_expr.as_deref();
                fold.insert(match kind {
                    SampleType::Int64 => {
                        IntegerFold::Signed(Fold::try_new(method, bands.len(), pixels, quality)?)
                    }
                    _ => {
                        IntegerFold::Unsigned(Fold::try_new(method, bands.len(), pixels, quality)?)
                    }
                })
            };
            let last_index = if cogs.len() > 1 {
                bands
                    .last()
                    .and_then(|&b| cogs.get(usize::from(b.saturating_sub(1))))
                    .map_or(&cogs[0].index, |c| &c.index)
            } else {
                &cogs[0].index
            };
            if active.push(scene, last_index, plan.nodata_override) {
                break;
            }
        }
        let Some((samples, nb)) = fold.and_then(IntegerFold::finish) else {
            return Ok(None);
        };
        let has_unfilled_pixels = match &samples {
            crate::exact_f64::ExactSamples::Signed(v) => v.iter().any(Option::is_none),
            crate::exact_f64::ExactSamples::Unsigned(v) => v.iter().any(Option::is_none),
            crate::exact_f64::ExactSamples::Float(v) => v.iter().any(|x| x.is_nan()),
        };
        req.return_mask = plan.return_mask;
        Ok(Some(MosaicRenderReport {
            failed_assets: tracker.failed_assets,
            has_unfilled_pixels,
            output: EncodedOutput {
                bytes: samples.encode(&req, first_index.as_deref(), nb),
                content_type: raster_content_type(OutputFormat::NpyF64),
                path: RenderPath::FusedCpu,
            },
        }))
    }

    pub(super) async fn render_first_selection_bbox(
        &self,
        target_geobox: &GeoBox,
        plan: &RenderPlan,
    ) -> Result<EncodedOutput, TilerError> {
        let probe = crate::work::current_cancel_probe();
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
            FirstCanvas::f64(n_px, None)
        } else if is_f32_out {
            FirstCanvas::f32(n_px, None)
        } else {
            FirstCanvas::rgba(n_px)
        };
        let mut tracker = SceneErrorTracker::default();
        // Never forward packed source nodata into unscaled or derived (spectral/expression/DEM)
        // Float32 GeoTIFFs where a valid physical/derived value (e.g. 0) can collide with it (#3353),
        // and require concordance across all successful scenes so slot 0 cannot poison valid rear
        // pixels that carry a different nodata sentinel (#3394).
        let forward_source_nodata = !plan.unscale
            && matches!(
                plan.style,
                RenderStyle::SingleBand { .. }
                    | RenderStyle::Rgb { .. }
                    | RenderStyle::MultiBand { .. }
            );
        let common_nodata = crate::mosaic::render_ops::CommonNodata::default();
        let scene_style = plan.style.for_mosaic_scene();

        loop {
            {
                let pass_hrefs: &[SceneUris] = &scene_hrefs;
                let mut opens = OrderedLoads::new((0..pass_hrefs.len()).map(|i| {
                    let hrefs = pass_hrefs[i].as_slice();
                    async move {
                        let open_res = try_join_all(hrefs.iter().map(|uri| async {
                            self.ctx
                                .open_cog(uri.as_ref())
                                .await
                                .map(|c| self.ctx.with_nodata(&c, plan.nodata_override))
                        }))
                        .await;
                        (hrefs, open_res)
                    }
                }));
                while !acc.is_complete() {
                    probe.check()?;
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
                    let mut scene_rule = None;
                    let mut scene_round = None;
                    if forward_source_nodata {
                        common_nodata.observe(&cogs);
                    }
                    if is_f64_out {
                        let rule: DtypeRule = cogs
                            .iter()
                            .map(|c| c.index.full_res().sample_type)
                            .collect();
                        scene_rule = Some(rule);
                        scene_round = rule.resolve().and_then(|kind| {
                            let whole = crate::plan::dims::reads_whole_numbers(
                                plan.unscale,
                                &scene_style,
                                kind,
                            );
                            SceneRounding::of(whole, kind, plan.resample)
                        });
                    }
                    let folded_scene =
                        (plan.unscale && !scene_style.needs_source_unscale(scene_fmt)).then(|| {
                            let mut s = Box::new(scene_style.as_ref().clone());
                            crate::plan::dims::apply_unscale_cogs(&mut s, &cogs, None);
                            s
                        });
                    let eff_scene_style: &RenderStyle =
                        folded_scene.as_deref().unwrap_or(scene_style.as_ref());
                    let render_res = if cogs.len() == 1 || on_one_grid(&cogs) {
                        render_bbox_with_request(
                            &self.ctx,
                            &cogs,
                            &BboxRenderRequest::new(
                                target_geobox.bounds(),
                                target_geobox.width,
                                target_geobox.height,
                                eff_scene_style,
                                scene_fmt,
                            )
                            .dst_crs(&target_geobox.crs)
                            .resample(plan.resample)
                            .styling(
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
                            )
                            .return_mask(true)
                            .unscale(plan.unscale)
                            .ortho(&plan.ortho),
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
                    )?
                    else {
                        continue;
                    };

                    if forward_source_nodata {
                        common_nodata.observe(&cogs);
                    }
                    if is_f64_out {
                        let expected_nb = scene_style.output_bands().max(1);
                        if acc.push_f64_bytes_exact(&scene_bytes, expected_nb, h, w, scene_round)?
                            && let Some(rule) = scene_rule
                        {
                            acc.merge_dtype(rule);
                        }
                    } else if is_f32_out {
                        acc.push_f32_bytes(&scene_bytes)?;
                    } else {
                        acc.push_rgba(&scene_bytes);
                    }
                }
            }
            if acc.is_complete() || n_px == 0 || !std::mem::take(&mut can_retry_unpruned) {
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
                _ => Ok(EncodedOutput {
                    bytes: crate::encode::f64_slice_to_le_bytes(&vals),
                    content_type: raster_content_type(OutputFormat::RawF64),
                    path: RenderPath::FusedCpu,
                }),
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
                        common_nodata.shared_fill(),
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
