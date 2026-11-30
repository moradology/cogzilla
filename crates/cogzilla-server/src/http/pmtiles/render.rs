use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) async fn render_pmtiles_decoded(
    engine: &Arc<TileEngine>,
    archive: &Arc<OpenedPmTiles>,
    z: u8,
    x: u32,
    y: u32,
    scale_opt: Option<u32>,
    has_explicit_ts: bool,
    max_ts: u32,
    pq: &ParsedQuery,
    terrain_encoding: Option<TerrainEncoding>,
    use_terrain_decode: bool,
    base_fmt: OutputFormat,
    content_type: &'static str,
    color_formula: Option<&ColorFormula>,
    custom_cmap: Option<&CustomColormap>,
) -> Result<(Bytes, &'static str), PmTilesRouteError> {
    let n_tiles = 1u32 << (z as u32);
    let needs_dem_halo = pq.algorithm.as_deref().is_some_and(|a| {
        cogzilla_tiler::algorithms::lookup_algorithm(a).is_some_and(|d| {
            d.dem_margin.is_some()
                || (d.kind == cogzilla_tiler::algorithms::AlgorithmKind::Dem
                    && !matches!(
                        d.id,
                        cogzilla_tiler::algorithms::AlgorithmId::Terrarium
                            | cogzilla_tiler::algorithms::AlgorithmId::TerrainRgb
                            | cogzilla_tiler::algorithms::AlgorithmId::Contours
                    ))
        })
    });
    let needs_expr_halo = pq.expr_raw.as_deref().is_some_and(|raw| {
        raw.split(';')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .any(|part| ExprProgram::compile(part).is_ok_and(|p| p.halo_pixels() > 0))
    });
    let needs_neighbors =
        needs_dem_halo || needs_expr_halo || pq.resample != ResampleMode::Nearest || pq.buffer > 0.0;

    if use_terrain_decode {
        let encoding = terrain_encoding.expect("terrain encoding checked");
        let Some(center_band) = fetch_and_decode_elevation(archive, z, x, y, encoding).await? else {
            PMTILES_METRICS.tile_holes.fetch_add(1, Ordering::Relaxed);
            return Err(PmTilesRouteError::NoContent);
        };
        let tile_px = center_band.width.max(1);
        if center_band.height != tile_px {
            return Err(PmTilesRouteError::BadRequest(format!(
                "PMTiles tile dimensions {}x{} are not square",
                center_band.width, center_band.height
            )));
        }

        let tile_size = resolve_pmtiles_tile_size(tile_px, scale_opt, has_explicit_ts, pq, max_ts)?;
        let out_dim = (tile_size as f32 + 2.0 * pq.buffer).round() as u32;
        if out_dim == 0 || out_dim > 4096 {
            return Err(PmTilesRouteError::BadRequest(format!(
                "buffered tile size {out_dim} out of allowed range 1..=4096"
            )));
        }

        let (tx0, tx1, ty0, ty1) = if needs_neighbors {
            (
                x.saturating_sub(1),
                (x + 1).min(n_tiles - 1),
                y.saturating_sub(1),
                (y + 1).min(n_tiles - 1),
            )
        } else {
            (x, x, y, y)
        };
        let grid_w = tx1 - tx0 + 1;
        let grid_h = ty1 - ty0 + 1;
        let gx_center = x - tx0;
        let gy_center = y - ty0;

        let mut grid_bands: Vec<Option<Arc<DecodedBand>>> = vec![None; (grid_w * grid_h) as usize];
        let mut futs = Vec::new();
        for ny in ty0..=ty1 {
            for nx in tx0..=tx1 {
                let slot = ((ny - ty0) * grid_w + (nx - tx0)) as usize;
                if nx == x && ny == y {
                    grid_bands[slot] = Some(Arc::clone(&center_band));
                } else {
                    let arch = Arc::clone(archive);
                    futs.push(async move {
                        let res = fetch_and_decode_elevation(&arch, z, nx, ny, encoding).await;
                        (slot, res)
                    });
                }
            }
        }
        for (slot, res) in join_all(futs).await {
            if let Some(b) = res?
                && b.width == tile_px
                && b.height == tile_px
            {
                grid_bands[slot] = Some(b);
            }
        }

        let bands = build_band_request(pq, 1, SampleType::Float32)?;
        let eff_fmt = geotiff_render_format(
            base_fmt,
            content_type,
            pq,
            None,
            &bands,
            SampleType::Float32,
            false,
        );

        // Optional elevation expression passed into a DEM/terrain algorithm.
        let transformed_bands: Option<Vec<Option<DecodedBand>>> = match &bands {
            BandRequest::Dem { math: Some(prog), .. }
            | BandRequest::Terrain { math: Some(prog), .. } => Some(
                grid_bands
                    .iter()
                    .map(|opt| opt.as_ref().map(|b| apply_expr_to_band(b, prog)))
                    .collect(),
            ),
            _ => None,
        };
        let block_refs: Vec<Option<&DecodedBand>> = if let Some(ref tb) = transformed_bands {
            tb.iter().map(|opt| opt.as_ref()).collect()
        } else {
            grid_bands.iter().map(|opt| opt.as_deref()).collect()
        };
        let mut src = cogzilla_kernel::BandSource::new(
            grid_w * tile_px,
            grid_h * tile_px,
            tile_px,
            tile_px,
            0,
            0,
            grid_w,
            grid_h,
            &block_refs,
        );
        if let Some(nd) = pq.nodata {
            src = src.with_nodata_override(Some(nd));
        }

        let (bx0, by0, bx1, by1) = tile_bounds_3857(TileCoord { z, x, y });
        let raw_pixel_size_m = (bx1 - bx0) / (tile_size as f64);
        let uses_ground = matches!(
            &bands,
            BandRequest::Dem { algorithm, .. }
                if algorithm.resolve_for_pixel_size(raw_pixel_size_m).uses_ground_meters()
        );
        let pixel_size_m = if uses_ground {
            (raw_pixel_size_m * cogzilla_proj::mercator_cos_lat(0.5 * (by0 + by1))) as f32
        } else {
            raw_pixel_size_m as f32
        };
        let bbox_3857 = super::super::web_mercator_buffered_3857_bbox(z, x, y, pq.buffer, tile_size);

        let needs_post_rgba = color_formula.is_some()
            || custom_cmap.is_some()
            || !pq.return_mask
            || (out_dim != 256 && out_dim != 512);

        let raw_bytes = if !needs_post_rgba && (out_dim == 256 || out_dim == 512) {
            if out_dim == 256 {
                dispatch_terrain_n::<256>(
                    engine,
                    &src,
                    &bands,
                    tile_px,
                    tile_size,
                    pq.buffer,
                    gx_center * tile_px,
                    gy_center * tile_px,
                    grid_w,
                    grid_h,
                    pixel_size_m,
                    pq.resample,
                    eff_fmt,
                )
                .await?
            } else {
                dispatch_terrain_n::<512>(
                    engine,
                    &src,
                    &bands,
                    tile_px,
                    tile_size,
                    pq.buffer,
                    gx_center * tile_px,
                    gy_center * tile_px,
                    grid_w,
                    grid_h,
                    pixel_size_m,
                    pq.resample,
                    eff_fmt,
                )
                .await?
            }
        } else {
            render_pmtiles_general_terrain(
                &src,
                &bands,
                tile_px,
                tile_size,
                out_dim,
                pq.buffer,
                gx_center * tile_px,
                gy_center * tile_px,
                pixel_size_m,
                pq,
                eff_fmt,
                color_formula,
                custom_cmap,
            )?
        };

        let final_bytes = finalize_pmtiles_output(
            raw_bytes,
            content_type,
            eff_fmt,
            out_dim,
            bbox_3857,
            pq.return_mask,
            pq.geotiff_write_options(),
        );
        return Ok((final_bytes, content_type));
    }

    // Plain RGB / RGBA / Grayscale raster PMTiles decode path
    let Some(center_tile) = fetch_and_decode_raster(archive, z, x, y, pq.return_mask).await? else {
        PMTILES_METRICS.tile_holes.fetch_add(1, Ordering::Relaxed);
        return Err(PmTilesRouteError::NoContent);
    };
    let n_channels = center_tile.bands.len();
    if n_channels == 0 {
        return Err(PmTilesRouteError::BadGateway(
            "decoded raster tile has 0 bands".into(),
        ));
    }
    let tile_px = center_tile.bands[0].width.max(1);
    if center_tile.bands[0].height != tile_px {
        return Err(PmTilesRouteError::BadRequest(format!(
            "PMTiles tile dimensions {}x{} are not square",
            center_tile.bands[0].width, center_tile.bands[0].height
        )));
    }
    let tile_size = resolve_pmtiles_tile_size(tile_px, scale_opt, has_explicit_ts, pq, max_ts)?;
    let out_dim = (tile_size as f32 + 2.0 * pq.buffer).round() as u32;
    if out_dim == 0 || out_dim > 4096 {
        return Err(PmTilesRouteError::BadRequest(format!(
            "buffered tile size {out_dim} out of allowed range 1..=4096"
        )));
    }

    let (tx0, tx1, ty0, ty1) = if needs_neighbors {
        (
            x.saturating_sub(1),
            (x + 1).min(n_tiles - 1),
            y.saturating_sub(1),
            (y + 1).min(n_tiles - 1),
        )
    } else {
        (x, x, y, y)
    };
    let grid_w = tx1 - tx0 + 1;
    let grid_h = ty1 - ty0 + 1;
    let gx_center = x - tx0;
    let gy_center = y - ty0;

    let mut grid_tiles: Vec<Option<Arc<DecodedTile>>> = vec![None; (grid_w * grid_h) as usize];
    let mut futs = Vec::new();
    for ny in ty0..=ty1 {
        for nx in tx0..=tx1 {
            let slot = ((ny - ty0) * grid_w + (nx - tx0)) as usize;
            if nx == x && ny == y {
                grid_tiles[slot] = Some(Arc::clone(&center_tile));
            } else {
                let arch = Arc::clone(archive);
                let rm = pq.return_mask;
                futs.push(async move {
                    let res = fetch_and_decode_raster(&arch, z, nx, ny, rm).await;
                    (slot, res)
                });
            }
        }
    }
    for (slot, res) in join_all(futs).await {
        if let Some(t) = res?
            && t.bands.len() == n_channels
            && t.bands[0].width == tile_px
            && t.bands[0].height == tile_px
        {
            grid_tiles[slot] = Some(t);
        }
    }

    let data_bands: u16 = if n_channels == 4 { 3 } else { n_channels as u16 };
    let bands = build_band_request(pq, data_bands, SampleType::Uint8)?;
    let eff_fmt = geotiff_render_format(
        base_fmt,
        content_type,
        pq,
        None,
        &bands,
        SampleType::Uint8,
        false,
    );
    let bbox_3857 = super::super::web_mercator_buffered_3857_bbox(z, x, y, pq.buffer, tile_size);

    let has_alpha_band = n_channels == 4 && pq.return_mask;
    let alpha_refs: Vec<Option<&DecodedBand>> = if has_alpha_band {
        grid_tiles
            .iter()
            .map(|opt| opt.as_ref().and_then(|t| t.bands.get(3)))
            .collect()
    } else {
        Vec::new()
    };
    let alpha_src = has_alpha_band.then(|| {
        cogzilla_kernel::BandSource::new(
            grid_w * tile_px,
            grid_h * tile_px,
            tile_px,
            tile_px,
            0,
            0,
            grid_w,
            grid_h,
            &alpha_refs,
        )
    });
    let continuous_alpha = alpha_src
        .as_ref()
        .is_some_and(|a| has_intermediate_alpha(a, 255.0));

    let needs_post_rgba = (color_formula.is_some() || !pq.return_mask || continuous_alpha)
        && !matches!(eff_fmt, OutputFormat::RawF32 | OutputFormat::Npy);
    let can_fast_n = custom_cmap.is_none()
        && (out_dim == 256 || out_dim == 512)
        && !matches!(
            bands,
            BandRequest::MultiBand { .. } | BandRequest::CustomExprMulti { .. }
        );

    let raw_bytes = if can_fast_n {
        let target_fmt = if needs_post_rgba {
            OutputFormat::RawRgba
        } else {
            eff_fmt
        };
        let rendered = if out_dim == 256 {
            dispatch_raster_n::<256>(
                &grid_tiles,
                n_channels,
                &bands,
                tile_px,
                tile_size,
                pq.buffer,
                gx_center * tile_px,
                gy_center * tile_px,
                grid_w,
                grid_h,
                pq.resample,
                pq.nodata,
                target_fmt,
            )
            .await?
        } else {
            dispatch_raster_n::<512>(
                &grid_tiles,
                n_channels,
                &bands,
                tile_px,
                tile_size,
                pq.buffer,
                gx_center * tile_px,
                gy_center * tile_px,
                grid_w,
                grid_h,
                pq.resample,
                pq.nodata,
                target_fmt,
            )
            .await?
        };
        if needs_post_rgba {
            let mut rgba = rendered.to_vec();
            if continuous_alpha
                && let Some(ref a_src) = alpha_src
            {
                let a_plane = if out_dim == 256 {
                    let plan = build_pmtiles_coord_plan::<256>(
                        tile_px,
                        tile_size,
                        pq.buffer,
                        gx_center * tile_px,
                        gy_center * tile_px,
                        grid_w,
                        grid_h,
                    );
                    let st = SingleBandStyle {
                        rescale_min: 0.0,
                        rescale_max: 255.0,
                        colormap: ColormapName::Grayscale,
                        resample: pq.resample,
                        format: OutputFormat::RawF32,
                    };
                    render_single_band::<256>(&plan, a_src, &st)
                } else {
                    let plan = build_pmtiles_coord_plan::<512>(
                        tile_px,
                        tile_size,
                        pq.buffer,
                        gx_center * tile_px,
                        gy_center * tile_px,
                        grid_w,
                        grid_h,
                    );
                    let st = SingleBandStyle {
                        rescale_min: 0.0,
                        rescale_max: 255.0,
                        colormap: ColormapName::Grayscale,
                        resample: pq.resample,
                        format: OutputFormat::RawF32,
                    };
                    render_single_band::<512>(&plan, a_src, &st)
                };
                let alpha_f32: Vec<f32> = a_plane
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                apply_continuous_alpha_to_rgba(&mut rgba, &alpha_f32);
            }
            if let Some(cf) = color_formula {
                cf.apply_buffer_in_place(&mut rgba, 4);
            }
            encode_rgba_output(out_dim as usize, out_dim as usize, &rgba, eff_fmt, pq.return_mask)
        } else {
            rendered
        }
    } else {
        render_pmtiles_general_raster(
            &grid_tiles,
            grid_w,
            grid_h,
            n_channels,
            alpha_src.as_ref(),
            continuous_alpha,
            &bands,
            tile_px,
            tile_size,
            out_dim,
            pq.buffer,
            gx_center * tile_px,
            gy_center * tile_px,
            pq,
            eff_fmt,
            color_formula,
            custom_cmap,
        )?
    };

    let final_bytes = finalize_pmtiles_output(
        raw_bytes,
        content_type,
        eff_fmt,
        out_dim,
        bbox_3857,
        pq.return_mask,
        pq.geotiff_write_options(),
    );
    Ok((final_bytes, content_type))
}

pub(super) fn finalize_pmtiles_output(
    raw_bytes: Bytes,
    content_type: &'static str,
    eff_fmt: OutputFormat,
    out_dim: u32,
    bbox_3857: [f64; 4],
    return_mask: bool,
    tiff_options: cogzilla_kernel::geotiff::GeoTiffWriteOptions,
) -> Bytes {
    if content_type != GEOTIFF_CONTENT_TYPE
        && matches!(eff_fmt, OutputFormat::Npy)
        && !raw_bytes.starts_with(b"\x93NUMPY")
    {
        let n_px = (out_dim as usize).saturating_mul(out_dim as usize).max(1);
        let bands = (raw_bytes.len() / (n_px * 4)).max(1);
        return wrap_raw_f32_as_npy_with_mask(raw_bytes, bands, out_dim, out_dim, return_mask);
    }
    wrap_geotiff_fmt(
        raw_bytes,
        content_type,
        eff_fmt,
        out_dim,
        out_dim,
        bbox_3857,
        3857,
        return_mask,
        tiff_options,
    )
}

pub(super) fn resolve_pmtiles_tile_size(
    tile_px: u32,
    scale_opt: Option<u32>,
    has_explicit_ts: bool,
    pq: &ParsedQuery,
    max_ts: u32,
) -> Result<u32, PmTilesRouteError> {
    let ts = match scale_opt {
        Some(sc) => tile_px.saturating_mul(sc),
        None if has_explicit_ts => pq.tile_size,
        None => tile_px,
    };
    if ts == 0 || ts > max_ts {
        return Err(PmTilesRouteError::BadRequest(format!(
            "tile_size {ts} out of allowed range 1..={max_ts}"
        )));
    }
    Ok(ts)
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn dispatch_terrain_n<const N: usize>(
    engine: &Arc<TileEngine>,
    src: &cogzilla_kernel::BandSource<'_>,
    bands: &BandRequest,
    tile_px: u32,
    tile_size: u32,
    buffer: f32,
    ox: u32,
    oy: u32,
    grid_w: u32,
    grid_h: u32,
    pixel_size_m: f32,
    resample: ResampleMode,
    format: OutputFormat,
) -> Result<Bytes, PmTilesRouteError> {
    let plan = build_pmtiles_coord_plan::<N>(tile_px, tile_size, buffer, ox, oy, grid_w, grid_h);
    match bands {
        BandRequest::Dem {
            algorithm,
            rescale,
            colormap,
            ..
        } => {
            let style = SingleBandStyle {
                rescale_min: rescale.0,
                rescale_max: rescale.1,
                colormap: *colormap,
                resample,
                format,
            };
            if let Some(gpu) = engine.gpu.as_ref()
                && let Some(bytes) = gpu
                    .try_render_dem::<N>(None, 0, 0, &plan, src, *algorithm, pixel_size_m, &style)
                    .await
            {
                engine.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                return Ok(bytes);
            }
            Ok(run_cpu_render(N, resample, || {
                render_dem_algorithm::<N>(&plan, src, *algorithm, pixel_size_m, &style)
            })
            .await)
        }
        BandRequest::Terrain { algorithm, .. } => {
            if let Some(gpu) = engine.gpu.as_ref()
                && let Some(bytes) = gpu
                    .try_render_terrain::<N>(None, 0, 0, &plan, src, *algorithm, resample, format)
                    .await
            {
                engine.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                return Ok(bytes);
            }
            Ok(run_cpu_render(N, resample, || {
                render_terrain_tile::<N>(&plan, src, *algorithm, resample, format)
            })
            .await)
        }
        BandRequest::Single {
            rescale,
            colormap,
            ..
        } => {
            let style = SingleBandStyle {
                rescale_min: rescale.0,
                rescale_max: rescale.1,
                colormap: *colormap,
                resample,
                format,
            };
            Ok(run_cpu_render(N, resample, || render_single_band::<N>(&plan, src, &style)).await)
        }
        BandRequest::CustomExpr {
            prog,
            rescale,
            colormap,
        } => {
            for &b in &prog.used_bands {
                if b > 1 {
                    return Err(PmTilesRouteError::BadRequest(format!(
                        "expression references band b{b}, but terrain PMTiles has 1 elevation band"
                    )));
                }
            }
            let style = SingleBandStyle {
                rescale_min: rescale.0,
                rescale_max: rescale.1,
                colormap: *colormap,
                resample,
                format,
            };
            let ifd_dims = (grid_w * tile_px, grid_h * tile_px);
            Ok(run_cpu_render(N, resample, || {
                render_expr_vm::<N>(&plan, std::slice::from_ref(src), prog, &style, ifd_dims)
            })
            .await)
        }
        _ => Err(PmTilesRouteError::BadRequest(
            "requested multi-band operation is not supported on 1-band terrain PMTiles".into(),
        )),
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn dispatch_raster_n<const N: usize>(
    grid_tiles: &[Option<Arc<DecodedTile>>],
    n_channels: usize,
    bands: &BandRequest,
    tile_px: u32,
    tile_size: u32,
    buffer: f32,
    ox: u32,
    oy: u32,
    grid_w: u32,
    grid_h: u32,
    resample: ResampleMode,
    nodata_override: Option<f32>,
    format: OutputFormat,
) -> Result<Bytes, PmTilesRouteError> {
    let plan = build_pmtiles_coord_plan::<N>(tile_px, tile_size, buffer, ox, oy, grid_w, grid_h);
    let make_src = |b0: usize| -> Result<Vec<Option<&DecodedBand>>, PmTilesRouteError> {
        if b0 >= n_channels {
            return Err(PmTilesRouteError::BadRequest(format!(
                "band {} out of range (PMTiles tile has {n_channels} channels)",
                b0 + 1
            )));
        }
        Ok(grid_tiles
            .iter()
            .map(|opt| opt.as_ref().and_then(|t| t.bands.get(b0)))
            .collect())
    };
    fn wrap_src<'a>(
        refs: &'a [Option<&'a DecodedBand>],
        grid_w: u32,
        grid_h: u32,
        tile_px: u32,
        nodata_override: Option<f32>,
    ) -> cogzilla_kernel::BandSource<'a> {
        cogzilla_kernel::BandSource::new(
            grid_w * tile_px,
            grid_h * tile_px,
            tile_px,
            tile_px,
            0,
            0,
            grid_w,
            grid_h,
            refs,
        )
        .with_nodata_override(nodata_override)
    }
    macro_rules! band_src {
        ($refs:expr) => {
            wrap_src($refs, grid_w, grid_h, tile_px, nodata_override)
        };
    }

    match bands {
        BandRequest::Single {
            band_1based,
            rescale,
            colormap,
        } => {
            let refs = make_src(band_1based.saturating_sub(1) as usize)?;
            let src = band_src!(&refs);
            let style = SingleBandStyle {
                rescale_min: rescale.0,
                rescale_max: rescale.1,
                colormap: *colormap,
                resample,
                format,
            };
            Ok(run_cpu_render(N, resample, || render_single_band::<N>(&plan, &src, &style)).await)
        }
        BandRequest::Rgb {
            bands_1based,
            rescale_min,
            rescale_max,
        } => {
            let r_refs = make_src(bands_1based[0].saturating_sub(1) as usize)?;
            let g_refs = make_src(bands_1based[1].saturating_sub(1) as usize)?;
            let b_refs = make_src(bands_1based[2].saturating_sub(1) as usize)?;
            let srcs = [band_src!(&r_refs), band_src!(&g_refs), band_src!(&b_refs)];
            let style = RgbStyle {
                rescale_min: *rescale_min,
                rescale_max: *rescale_max,
                resample,
                format,
            };
            Ok(run_cpu_render(N, resample, || render_rgb_bands::<N>(&plan, &srcs, &style)).await)
        }
        BandRequest::Spectral {
            expr,
            bands_1based,
            rescale,
            colormap,
        } => {
            let style = SingleBandStyle {
                rescale_min: rescale.0,
                rescale_max: rescale.1,
                colormap: *colormap,
                resample,
                format,
            };
            match expr.required_bands() {
                1 => {
                    let refs = make_src(bands_1based[0].saturating_sub(1) as usize)?;
                    let src = band_src!(&refs);
                    Ok(run_cpu_render(N, resample, || {
                        render_bandmath1::<N>(&plan, &src, *expr, &style)
                    })
                    .await)
                }
                2 => {
                    let a_refs = make_src(bands_1based[0].saturating_sub(1) as usize)?;
                    let b_refs = make_src(bands_1based[1].saturating_sub(1) as usize)?;
                    let srcs = [band_src!(&a_refs), band_src!(&b_refs)];
                    Ok(run_cpu_render(N, resample, || {
                        render_bandmath2::<N>(&plan, &srcs, *expr, &style)
                    })
                    .await)
                }
                _ => {
                    let a_refs = make_src(bands_1based[0].saturating_sub(1) as usize)?;
                    let b_refs = make_src(bands_1based[1].saturating_sub(1) as usize)?;
                    let c_refs = make_src(bands_1based[2].saturating_sub(1) as usize)?;
                    let srcs = [band_src!(&a_refs), band_src!(&b_refs), band_src!(&c_refs)];
                    Ok(run_cpu_render(N, resample, || {
                        render_bandmath3::<N>(&plan, &srcs, *expr, &style)
                    })
                    .await)
                }
            }
        }
        BandRequest::SarRgb {
            bands_1based,
            rescale_min,
            rescale_max,
        } => {
            let a_refs = make_src(bands_1based[0].saturating_sub(1) as usize)?;
            let b_refs = make_src(bands_1based[1].saturating_sub(1) as usize)?;
            let srcs = [band_src!(&a_refs), band_src!(&b_refs)];
            let style = RgbStyle {
                rescale_min: *rescale_min,
                rescale_max: *rescale_max,
                resample,
                format,
            };
            Ok(run_cpu_render(N, resample, || render_sar_rgb::<N>(&plan, &srcs, &style)).await)
        }
        BandRequest::CustomExpr {
            prog,
            rescale,
            colormap,
        } => {
            let mut ref_vecs = Vec::with_capacity(prog.used_bands.len());
            for &b in &prog.used_bands {
                ref_vecs.push(make_src(b.saturating_sub(1) as usize)?);
            }
            let srcs: Vec<_> = ref_vecs.iter().map(|r| band_src!(r)).collect();
            let style = SingleBandStyle {
                rescale_min: rescale.0,
                rescale_max: rescale.1,
                colormap: *colormap,
                resample,
                format,
            };
            let ifd_dims = (grid_w * tile_px, grid_h * tile_px);
            Ok(run_cpu_render(N, resample, || {
                render_expr_vm::<N>(&plan, &srcs, prog, &style, ifd_dims)
            })
            .await)
        }
        BandRequest::CustomExprRgb {
            progs,
            rescale_min,
            rescale_max,
        } => {
            let mut max_b = 1usize;
            for p in progs {
                for &b in &p.used_bands {
                    max_b = max_b.max(b as usize);
                }
            }
            let mut ref_vecs = Vec::with_capacity(max_b);
            for b0 in 0..max_b {
                ref_vecs.push(make_src(b0)?);
            }
            let srcs: Vec<_> = ref_vecs.iter().map(|r| band_src!(r)).collect();
            let ifd_dims = (grid_w * tile_px, grid_h * tile_px);
            let mut raw = Vec::with_capacity(N * N * 12);
            for ch in 0..3 {
                let st = SingleBandStyle {
                    rescale_min: rescale_min[ch],
                    rescale_max: rescale_max[ch],
                    colormap: ColormapName::Grayscale,
                    resample,
                    format: OutputFormat::RawF32,
                };
                let b_bytes = render_expr_vm::<N>(&plan, &srcs, &progs[ch], &st, ifd_dims);
                raw.extend_from_slice(&b_bytes);
            }
            let mut rgba = vec![0u8; N * N * 4];
            let n_px = N * N;
            for i in 0..n_px {
                let mut valid = true;
                for ch in 0..3 {
                    let off = (ch * n_px + i) * 4;
                    let v = f32::from_le_bytes(raw[off..off + 4].try_into().unwrap());
                    if v.is_nan() {
                        valid = false;
                        break;
                    }
                    let denom = cogzilla_kernel::safe_rescale_denom(rescale_min[ch], rescale_max[ch]);
                    rgba[i * 4 + ch] = (((v - rescale_min[ch]) / denom) * 255.0)
                        .round()
                        .clamp(0.0, 255.0) as u8;
                }
                rgba[i * 4 + 3] = if valid { 255 } else { 0 };
            }
            Ok(encode_rgba_output(N, N, &rgba, format, true))
        }
        _ => Err(PmTilesRouteError::BadRequest(
            "unsupported band request on PMTiles tile".into(),
        )),
    }
}

