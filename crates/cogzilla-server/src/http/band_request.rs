use super::*;

/// Fold GDAL `scale`/`offset` into rescale bounds when `?unscale=true` (zero per-pixel cost!).
/// Supports both single multi-band COGs and multi-asset STAC/multi-COG composites.
/// `slot_bands`: the band each of several `cogs` is read for, when not its first
/// ([`expand_stac_asset_bidx`]), whose scale and offset are then that band's.
pub(super) fn apply_unscale_cogs<A: StacAssetLike>(bands: &mut BandRequest, cogs: &[A], slot_bands: Option<&[u16]>) {
    if cogs.is_empty() {
        return;
    }
    let adj = |b1: u16, mn: f32, mx: f32| -> (f32, f32) {
        let i = b1.saturating_sub(1) as usize;
        let (sc, off) = if cogs.len() > 1 {
            let slot = i.min(cogs.len() - 1);
            let c = &cogs[slot];
            let band = slot_bands.and_then(|s| s.get(slot)).map_or(0, |b| usize::from(b.saturating_sub(1)));
            c.asset_scale_offset(band)
        } else {
            cogs[0].asset_scale_offset(i)
        };
        if (sc - 1.0).abs() < 1e-9 && off.abs() < 1e-9 || sc.abs() < 1e-12 {
            (mn, mx)
        } else {
            ((mn - off) / sc, (mx - off) / sc)
        }
    };
    match bands {
        BandRequest::Single {
            band_1based,
            rescale,
            ..
        } => {
            *rescale = adj(*band_1based, rescale.0, rescale.1);
        }
        BandRequest::Rgb {
            bands_1based,
            rescale_min,
            rescale_max,
        } => {
            for k in 0..3 {
                let (mn, mx) = adj(bands_1based[k], rescale_min[k], rescale_max[k]);
                rescale_min[k] = mn;
                rescale_max[k] = mx;
            }
        }
        _ => {}
    }
}

/// Compute aspect-preserving `(width, height)` inside `max_dim` for format-only `/bbox` and
/// `POST /feature` routes (matching TiTiler instead of stretching into a fixed square).
pub(super) fn aspect_preserving_dims(bbox: [f64; 4], max_dim: u32) -> (u32, u32) {
    let max_d = max_dim.clamp(1, 4096) as f64;
    let dx = (bbox[2] - bbox[0]).abs();
    let dy = (bbox[3] - bbox[1]).abs();
    if !dx.is_finite() || !dy.is_finite() || dx <= 0.0 || dy <= 0.0 {
        let d = max_dim.clamp(1, 4096);
        return (d, d);
    }
    if dx >= dy {
        let w = max_d.round() as u32;
        let h = ((max_d * (dy / dx)).round() as u32).clamp(1, max_dim.clamp(1, 4096));
        (w.max(1), h)
    } else {
        let h = max_d.round() as u32;
        let w = ((max_d * (dx / dy)).round() as u32).clamp(1, max_dim.clamp(1, 4096));
        (w, h.max(1))
    }
}

/// Compute native-resolution `(width, height)` for `dst_bbox` capped at `max_dim`,
/// matching TiTiler / GDAL `WarpedVRT` without upsampling past native pixel resolution.
pub(super) fn capped_native_bbox_dims(
    engine: &TileEngine,
    cog: &cogzilla_io::OpenedCog,
    dst_crs: &cogzilla_proj::CrsModel,
    wgs_bbox: [f64; 4],
    dst_bbox: [f64; 4],
    max_dim: u32,
) -> (u32, u32) {
    let cap = max_dim.clamp(1, 4096);
    let Ok(crs) = engine.get_or_build_crs(cog) else {
        return aspect_preserving_dims(dst_bbox, cap);
    };
    let (nat_w, nat_h) = native_bbox_dims_in_crs(cog.index.full_res(), &crs, dst_crs, wgs_bbox, dst_bbox);
    if nat_w.max(nat_h) <= cap {
        (nat_w.max(1), nat_h.max(1))
    } else if nat_w >= nat_h {
        let h = ((nat_h as f64 / nat_w as f64) * cap as f64)
            .ceil()
            .clamp(1.0, cap as f64) as u32;
        (cap, h)
    } else {
        let w = ((nat_w as f64 / nat_h as f64) * cap as f64)
            .ceil()
            .clamp(1.0, cap as f64) as u32;
        (w, cap)
    }
}

/// Resolve output `(width, height)` for a `/bbox`, `/feature`, or `/preview?dst_crs=` request:
/// when a single axis (`width` or `height`) is given, derives the other from the unrounded float
/// native aspect ratio (matching `rio-tiler::reader.part` / `output_size` without integer-rounding
/// distortion); otherwise applies `capped_native_bbox_dims`.
#[allow(clippy::too_many_arguments)]
pub(super) fn resolve_bbox_query_dims(
    engine: &TileEngine,
    cog: &cogzilla_io::OpenedCog,
    dst_crs: &cogzilla_proj::CrsModel,
    wgs_bbox: [f64; 4],
    dst_bbox: [f64; 4],
    max_dim: u32,
    q_w: Option<u32>,
    q_h: Option<u32>,
) -> (u32, u32) {
    resolve_bbox_query_dims_with_ortho(
        engine,
        cog,
        dst_crs,
        wgs_bbox,
        dst_bbox,
        max_dim,
        q_w,
        q_h,
        &cogzilla_tiler::ortho::OrthoOptions::default(),
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn resolve_bbox_query_dims_with_ortho(
    engine: &TileEngine,
    cog: &cogzilla_io::OpenedCog,
    dst_crs: &cogzilla_proj::CrsModel,
    wgs_bbox: [f64; 4],
    dst_bbox: [f64; 4],
    max_dim: u32,
    q_w: Option<u32>,
    q_h: Option<u32>,
    ortho: &cogzilla_tiler::ortho::OrthoOptions,
) -> (u32, u32) {
    if let Ok(Some(resolved)) = cogzilla_tiler::ortho::resolve_cog_rpc(cog, ortho) {
        let cap = max_dim.clamp(1, 4096);
        let (rx0, ry0) = resolved.model.nominal_deg_per_px();
        let [w, s, mut e, n] = wgs_bbox;
        if e < w {
            e += 360.0;
        }
        let nat_w_f = ((e - w).abs() / rx0.max(1e-12)).max(1.0);
        let nat_h_f = ((n - s).abs() / ry0.max(1e-12)).max(1.0);
        return match (q_w, q_h) {
            (Some(w), Some(h)) => (w.clamp(1, 4096), h.clamp(1, 4096)),
            (None, None) => {
                let max_d = nat_w_f.max(nat_h_f);
                if max_d <= cap as f64 {
                    (nat_w_f.round().clamp(1.0, cap as f64) as u32, nat_h_f.round().clamp(1.0, cap as f64) as u32)
                } else if nat_w_f >= nat_h_f {
                    (cap, ((nat_h_f / nat_w_f) * cap as f64).ceil().clamp(1.0, cap as f64) as u32)
                } else {
                    (((nat_w_f / nat_h_f) * cap as f64).ceil().clamp(1.0, cap as f64) as u32, cap)
                }
            }
            _ => resolve_query_dims_f64(nat_w_f, nat_h_f, q_w, q_h),
        };
    }
    match (q_w, q_h) {
        (Some(w), Some(h)) => (w.clamp(1, 4096), h.clamp(1, 4096)),
        (None, None) => capped_native_bbox_dims(engine, cog, dst_crs, wgs_bbox, dst_bbox, max_dim),
        (q_w, q_h) => {
            if let Ok(crs) = engine.get_or_build_crs(cog) {
                let (nat_w, nat_h) = native_bbox_dims_in_crs_f64(
                    cog.index.full_res(),
                    &crs,
                    dst_crs,
                    wgs_bbox,
                    dst_bbox,
                );
                if nat_w.is_finite() && nat_h.is_finite() && nat_w > 0.0 && nat_h > 0.0 {
                    return resolve_query_dims_f64(nat_w, nat_h, q_w, q_h);
                }
            }
            let (def_w, def_h) = capped_native_bbox_dims(engine, cog, dst_crs, wgs_bbox, dst_bbox, max_dim);
            resolve_query_dims(def_w, def_h, q_w, q_h)
        }
    }
}

/// Default rescale range matching TiTiler's `dtype_ranges` when `?rescale=` is omitted.
pub(crate) use cogzilla_tiler::helpers::default_rescale_for_dtype;

/// The band math of a request whose `algorithm` works over its `expression`'s outputs
/// ([`algorithm_math::over_results`]), with the algorithm's own default range for a picture
/// when none was asked; `None` when there is no such pair.
pub(crate) fn algorithm_over_expression(pq: &ParsedQuery, read: Option<cogzilla_raster::SampleType>) -> Result<Option<ParsedQuery>, EngineError> {
    let (Some(alg), Some(expr)) = (pq.algorithm.as_deref(), pq.expr_raw.as_deref()) else {
        return Ok(None);
    };
    if SpectralExpr::from_str_opt(expr).is_some() {
        return Ok(None);
    }
    let parts: Vec<(String, String)> = expression_parts(expr).map(|p| (p.to_string(), p.to_string())).collect();
    let typed = band_math_output_type(pq, &parts, read);
    let Some(composed_math) = algorithm_math::over_results(alg, typed, pq.cast_dtype.as_deref(), pq.threshold, &parts)? else {
        return Ok(None);
    };
    // The range a picture of the algorithm spans when none is asked, as without band math,
    // from the type of the band math's outputs.
    let lower = alg.to_ascii_lowercase();
    let source = default_rescale_for_dtype(typed.unwrap_or(cogzilla_raster::SampleType::Float32), true);
    let range = match lower.as_str() {
        // A cast to a float has no integer range: the values keep the band math's own.
        "cast" | "ceil" | "floor" => algorithm_math::integer_band(&lower, 1, None, pq.cast_dtype.as_deref()).1.or(Some(source)),
        "normalizedindex" => Some((-1.0, 1.0)),
        "bitonal" => Some((0.0, 255.0)),
        "sum" => Some((source.0, source.1 * parts.len() as f32)),
        _ => Some(source),
    };
    let mut composed = pq.clone();
    composed.expr_raw = Some(composed_math.outputs.into_iter().map(|(_, text)| text).collect::<Vec<_>>().join(";"));
    composed.expr_op_budget = composed_math.max_ops;
    composed.algorithm = None;
    if composed.rescale.is_empty()
        && let Some(range) = range
    {
        composed.rescale = vec![RescaleSpec::Numeric(range.0, range.1)];
    }
    Ok(Some(composed))
}

/// The type of band math's outputs as numpy types them: as folded from the assets' own band
/// math (`ParsedQuery::band_math_type`), or the expression over bands read as `read`.
pub(super) fn band_math_output_type(
    pq: &ParsedQuery,
    parts: &[(String, String)],
    read: Option<cogzilla_raster::SampleType>,
) -> Option<cogzilla_raster::SampleType> {
    pq.band_math_type.or_else(|| {
        array_type::ArrayRule::Math { unscale: pq.unscale }
            .kind_with_exprs(&[read?], Some(parts.iter().map(|(_, text)| text)))
    })
}

pub(super) fn build_band_request(
    pq: &ParsedQuery,
    default_bands: u16,
    sample_type: cogzilla_raster::SampleType,
) -> Result<BandRequest, EngineError> {
    if let Some(ref err) = pq.complex_mode_error {
        return Err(EngineError::BadRequest(err.clone()));
    }
    if let Some(composed) = algorithm_over_expression(pq, Some(sample_type))? {
        return build_band_request(&composed, default_bands, sample_type);
    }
    let rescale_vals = pq.numeric_rescales()?;
    if let Some(def) = pq.algorithm.as_deref().and_then(cogzilla_tiler::algorithms::lookup_algorithm) {
        use cogzilla_tiler::algorithms::AlgorithmId;
        let band_1based = pq.bidx.first().copied().unwrap_or(1);
        // A terrain algorithm over band math reads the expression's first output, as rio-tiler
        // gives the algorithm the expression's results.
        let dem_math = match pq
            .expr_raw
            .as_deref()
            .filter(|_| def.kind == cogzilla_tiler::algorithms::AlgorithmKind::Dem)
            // A spectral preset (`ndvi`) is left to the algorithm's own band, as the band
            // math algorithms leave it (`algorithm_over_expression`).
            .filter(|expr| SpectralExpr::from_str_opt(expr).is_none())
            .and_then(|expr| expression_parts(expr).next())
        {
            Some(first) => {
                let prog = ExprProgram::compile(first).map_err(EngineError::BadRequest)?;
                // The elevations are read where the bands are: an expression that reads
                // none has no raster to read them over.
                if prog.used_bands.is_empty() {
                    return Err(EngineError::BadRequest(format!(
                        "a terrain algorithm's expression must read a band: '{first}'"
                    )));
                }
                if prog.halo_pixels() > 0 {
                    return Err(EngineError::BadRequest(format!(
                        "spatial operator '{}' in expression cannot be combined with terrain/DEM algorithm '{}'",
                        prog.first_spatial_op_name().unwrap_or("focal"),
                        def.name
                    )));
                }
                Some(prog)
            }
            None => None,
        };
        let dem_params = cogzilla_tiler::algorithms::DemParams {
            azimuth: pq.azimuth,
            azimuth_param: pq.azimuth_param,
            altitude: pq.altitude,
            z_factor: pq.z_factor,
            blend_intensity: pq.blend_intensity,
            multidirectional: pq.multidirectional,
            cast_shadows: pq.cast_shadows,
            ambient_svf: pq.ambient_svf,
            shadow_radius: pq.shadow_radius,
            penumbra_deg: pq.penumbra_deg,
            curvature_kind: pq.curvature_kind,
            dem_normalize: pq.dem_normalize,
            radius: pq.radius,
            tpi_radius_m: pq.tpi_radius_m,
            directions: pq.directions,
            openness_kind: pq.openness_kind,
            minz_opt: pq.minz_opt,
            maxz_opt: pq.maxz_opt,
            contour_increment: pq.contour_increment,
            contour_thickness: pq.contour_thickness,
            contour_minz: pq.contour_minz,
            contour_maxz: pq.contour_maxz,
        };
        if let Some((algorithm, defaults)) = cogzilla_tiler::algorithms::resolve_dem_spec(def.id, &dem_params)
        {
            if defaults.is_direct_terrain {
                return Ok(BandRequest::Terrain {
                    band_1based,
                    algorithm,
                    math: dem_math,
                });
            }
            let rescale = rescale_vals.first().copied().unwrap_or(defaults.rescale);
            let colormap = if pq.colormap_explicit {
                pq.colormap
            } else {
                defaults.colormap.unwrap_or(pq.colormap)
            };
            return Ok(BandRequest::Dem {
                band_1based,
                algorithm,
                rescale,
                colormap,
                math: dem_math,
            });
        }
        match def.id {
            AlgorithmId::Hillshade
            | AlgorithmId::MultidirectionalHillshade
            | AlgorithmId::ShadedRelief
            | AlgorithmId::Slope
            | AlgorithmId::Aspect
            | AlgorithmId::Curvature
            | AlgorithmId::Tri
            | AlgorithmId::Roughness
            | AlgorithmId::Tpi
            | AlgorithmId::Svf
            | AlgorithmId::Openness
            | AlgorithmId::Shadows
            | AlgorithmId::Terrarium
            | AlgorithmId::TerrainRgb
            | AlgorithmId::Contours => {
                unreachable!("all DEM/terrain algorithms are resolved by resolve_dem_spec above")
            }
            AlgorithmId::Isobands | AlgorithmId::Polygonize => {
                return Err(EngineError::BadRequest(format!(
                    "algorithm '{}' is only supported on vector outputs (.mvt, .pbf, .geojson, or /contours)",
                    def.name
                )));
            }
            AlgorithmId::Lee | AlgorithmId::GammaMap | AlgorithmId::RefinedLee => {
                let algorithm = def
                    .id
                    .to_speckle_algorithm(pq.speckle_window, pq.speckle_looks, pq.speckle_to_db)
                    .expect("speckle AlgorithmId");
                let post = match pq.expr_raw.as_deref() {
                    Some(raw) => {
                        let Some(preset) = SpectralExpr::from_str_opt(raw) else {
                            return Err(EngineError::BadRequest(format!(
                                "algorithm '{}' composes with spectral presets (db, sar_rgb, ...), got '{raw}'",
                                def.name
                            )));
                        };
                        Some(preset)
                    }
                    None => None,
                };
                let bands_1based: Vec<u16> = match post {
                    Some(SpectralExpr::Db) => vec![pq.bidx.first().copied().unwrap_or(1)],
                    Some(SpectralExpr::SarRgb) => {
                        if pq.bidx.len() >= 2 {
                            vec![pq.bidx[0], pq.bidx[1]]
                        } else {
                            vec![1, 2]
                        }
                    }
                    Some(other) => {
                        let need = other.required_bands();
                        if pq.bidx.len() >= need {
                            pq.bidx[..need].to_vec()
                        } else {
                            (1..=need as u16).collect()
                        }
                    }
                    None => {
                        if !pq.bidx.is_empty() {
                            pq.bidx.clone()
                        } else {
                            vec![1]
                        }
                    }
                };
                let (rescale_min, rescale_max) = if matches!(post, Some(SpectralExpr::SarRgb)) {
                    match rescale_vals.len() {
                        0 => ([-20.0, -25.0, 0.0], [0.0, -5.0, 15.0]),
                        1 => ([rescale_vals[0].0; 3], [rescale_vals[0].1; 3]),
                        3 => (
                            [rescale_vals[0].0, rescale_vals[1].0, rescale_vals[2].0],
                            [rescale_vals[0].1, rescale_vals[1].1, rescale_vals[2].1],
                        ),
                        n => {
                            return Err(EngineError::BadRequest(format!(
                                "expected 1 or 3 rescale pairs for 3-band SAR RGB output, got {n}"
                            )));
                        }
                    }
                } else if matches!(post, Some(SpectralExpr::Db)) || pq.speckle_to_db {
                    let r = rescale_vals.first().copied().unwrap_or((-25.0, 0.0));
                    ([r.0; 3], [r.1; 3])
                } else if matches!(post, Some(SpectralExpr::Evi)) {
                    let r = rescale_vals.first().copied().unwrap_or((-0.2, 0.8));
                    ([r.0; 3], [r.1; 3])
                } else if post.is_some() {
                    let r = rescale_vals.first().copied().unwrap_or((-1.0, 1.0));
                    ([r.0; 3], [r.1; 3])
                } else if bands_1based.len() == 3 {
                    let dr = default_rescale_for_dtype(sample_type, true);
                    match rescale_vals.len() {
                        0 => ([dr.0; 3], [dr.1; 3]),
                        1 => ([rescale_vals[0].0; 3], [rescale_vals[0].1; 3]),
                        3 => (
                            [rescale_vals[0].0, rescale_vals[1].0, rescale_vals[2].0],
                            [rescale_vals[0].1, rescale_vals[1].1, rescale_vals[2].1],
                        ),
                        _ => ([dr.0; 3], [dr.1; 3]),
                    }
                } else {
                    let r = rescale_vals.first().copied().unwrap_or((0.0, 0.5));
                    ([r.0; 3], [r.1; 3])
                };
                return Ok(BandRequest::Speckle {
                    bands_1based,
                    algorithm,
                    post,
                    rescale_min,
                    rescale_max,
                    colormap: pq.colormap,
                });
            }
            AlgorithmId::LuptonRgb => {
                let bands: [u16; 3] = if pq.bidx.is_empty() {
                    if default_bands < 3 {
                        return Err(EngineError::BadRequest(format!(
                            "lupton_rgb requires 3 bands (dataset provides {default_bands})"
                        )));
                    }
                    [1, 2, 3]
                } else if pq.bidx.len() < 3 {
                    return Err(EngineError::BadRequest(format!(
                        "lupton_rgb requires 3 bands, got {}",
                        pq.bidx.len()
                    )));
                } else {
                    [pq.bidx[0], pq.bidx[1], pq.bidx[2]]
                };
                let empty_map = serde_json::Map::new();
                let params_map = pq.algorithm_params.as_ref().unwrap_or(&empty_map);
                let q = self::algorithm_params::number(params_map, "q")
                    .or_else(|| self::algorithm_params::number(params_map, "Q"))
                    .unwrap_or(8.0) as f32;
                let stretch =
                    self::algorithm_params::number(params_map, "stretch").unwrap_or(0.5) as f32;
                let minimum = self::algorithm_params::float3(params_map, "minimum")
                    .or_else(|| self::algorithm_params::float3(params_map, "min"))
                    .unwrap_or([0.0; 3]);
                return Ok(BandRequest::LuptonRgb {
                    bands_1based: bands,
                    params: cogzilla_kernel::LuptonParams {
                        q,
                        stretch,
                        minimum,
                    },
                });
            }
            AlgorithmId::Pansharpen => {
                let bands: Vec<u16> = if !pq.bidx.is_empty() {
                    pq.bidx.clone()
                } else {
                    (1..=default_bands).collect()
                };
                if bands.len() != 4 && bands.len() != 5 {
                    return Err(EngineError::BadRequest(format!(
                        "algorithm 'pansharpen' requires 4 ([R, G, B, PAN]) or 5 ([R, G, B, NIR, PAN]) bands (got {})",
                        bands.len()
                    )));
                }
                let has_nir = bands.len() == 5;
                let mut bands_1based = [0u16; 5];
                bands_1based[..bands.len()].copy_from_slice(&bands);
                let empty_params = serde_json::Map::new();
                let params_map = pq.algorithm_params.as_ref().unwrap_or(&empty_params);
                let method_str = self::algorithm_params::string(params_map, "method").unwrap_or("brovey");
                let method = cogzilla_kernel::PansharpenMethod::from_str_opt(method_str).ok_or_else(|| {
                    EngineError::BadRequest(format!(
                        "unknown pansharpen method '{method_str}' (expected 'brovey', 'ihs', 'weighted', or 'hpm')"
                    ))
                })?;
                let weights = self::algorithm_params::float_list(params_map, "weights");
                let mut params = cogzilla_kernel::PansharpenParams::from_weights(method, weights.as_deref(), has_nir)
                    .map_err(EngineError::BadRequest)?;
                if let Some(ratio) = self::algorithm_params::number(params_map, "ratio") {
                    params = params.with_hpm_ratio(ratio as f32);
                } else if let Some(sigma) = self::algorithm_params::number(params_map, "sigma") {
                    params = params.with_hpm_sigma(sigma as f32);
                }
                let ms_resample = if pq.keys.iter().any(|k| k == "resampling" || k == "reproject") {
                    pq.resample
                } else {
                    ResampleMode::Bilinear
                };
                let (rmin, rmax) = match rescale_vals.len() {
                    0 => {
                        let (lo, hi) = default_rescale_for_dtype(sample_type, false);
                        ([lo; 3], [hi; 3])
                    }
                    1 => ([rescale_vals[0].0; 3], [rescale_vals[0].1; 3]),
                    3 => (
                        [rescale_vals[0].0, rescale_vals[1].0, rescale_vals[2].0],
                        [rescale_vals[0].1, rescale_vals[1].1, rescale_vals[2].1],
                    ),
                    n => {
                        return Err(EngineError::BadRequest(format!(
                            "rescale count ({n}) does not match output band count (3); expected 1 or 3 rescale ranges"
                        )));
                    }
                };
                return Ok(BandRequest::Pansharpen {
                    bands_1based,
                    band_count: bands.len() as u8,
                    params,
                    ms_resample,
                    rescale_min: rmin,
                    rescale_max: rmax,
                });
            }
            AlgorithmId::NormalizedIndex
            | AlgorithmId::Cast
            | AlgorithmId::Ceil
            | AlgorithmId::Floor
            | AlgorithmId::Min
            | AlgorithmId::Max
            | AlgorithmId::Median
            | AlgorithmId::Mean
            | AlgorithmId::Std
            | AlgorithmId::Var
            | AlgorithmId::Sum
            | AlgorithmId::Grayscale
            | AlgorithmId::Bitonal => {
                let alg_lower = def.name.to_ascii_lowercase();
                let alg = alg_lower.as_str();
                let bands: Vec<u16> = if !pq.bidx.is_empty() {
                    pq.bidx.clone()
                } else {
                    (1..=default_bands.clamp(1, 16)).collect()
                };
                let whole = algorithm_math::whole_numbers(sample_type, pq.unscale);
                let source_range = default_rescale_for_dtype(sample_type, true);
                if matches!(def.id, AlgorithmId::Cast | AlgorithmId::Ceil | AlgorithmId::Floor) && bands.len() >= 3 {
                    // Each of the first three bands, as an RGB picture.
                    let one = |b: u16| -> Result<(ExprProgram, (f32, f32)), EngineError> {
                        let (expr, range) = algorithm_math::integer_band(alg, b, whole, pq.cast_dtype.as_deref());
                        Ok((ExprProgram::compile(&expr).map_err(EngineError::BadRequest)?, range.unwrap_or(source_range)))
                    };
                    let ((p0, dr), (p1, _), (p2, _)) = (one(bands[0])?, one(bands[1])?, one(bands[2])?);
                    let r0 = rescale_vals.first().copied().unwrap_or(dr);
                    let r1 = rescale_vals.get(1).copied().unwrap_or(r0);
                    let r2 = rescale_vals.get(2).copied().unwrap_or(r0);
                    return Ok(BandRequest::CustomExprRgb {
                        progs: [p0, p1, p2],
                        rescale_min: [r0.0, r1.0, r2.0],
                        rescale_max: [r0.1, r1.1, r2.1],
                    });
                }
                let expr_str = algorithm_math::band_math(alg, &bands, whole, pq.cast_dtype.as_deref(), pq.threshold)
                    .map_err(EngineError::BadRequest)?;
                let default_rescale = match def.id {
                    AlgorithmId::NormalizedIndex => (-1.0, 1.0),
                    AlgorithmId::Cast | AlgorithmId::Ceil | AlgorithmId::Floor => {
                        algorithm_math::integer_band(alg, bands[0], whole, pq.cast_dtype.as_deref()).1.unwrap_or(source_range)
                    }
                    AlgorithmId::Bitonal => (0.0, 255.0),
                    AlgorithmId::Sum => (source_range.0, source_range.1 * bands.len() as f32),
                    _ => source_range,
                };
                let prog = ExprProgram::compile(&expr_str).map_err(EngineError::BadRequest)?;
                let rescale = rescale_vals.first().copied().unwrap_or(default_rescale);
                return Ok(BandRequest::CustomExpr {
                    prog,
                    rescale,
                    colormap: pq.colormap,
                });
            }
        }
    }
    if let Some(raw_expr) = &pq.expr_raw {
        if let Some(preset) = SpectralExpr::from_str_opt(raw_expr) {
            if preset == SpectralExpr::SarRgb {
                let bs = if pq.bidx.len() >= 2 {
                    [pq.bidx[0], pq.bidx[1]]
                } else {
                    [1, 2]
                };
                let (rmin, rmax) = match rescale_vals.len() {
                    0 => ([-20.0, -25.0, 0.0], [0.0, -5.0, 15.0]),
                    1 => ([rescale_vals[0].0; 3], [rescale_vals[0].1; 3]),
                    3 => (
                        [rescale_vals[0].0, rescale_vals[1].0, rescale_vals[2].0],
                        [rescale_vals[0].1, rescale_vals[1].1, rescale_vals[2].1],
                    ),
                    n => {
                        return Err(EngineError::BadRequest(format!(
                            "expected 1 or 3 rescale pairs for 3-band SAR RGB output, got {n}"
                        )));
                    }
                };
                return Ok(BandRequest::SarRgb {
                    bands_1based: bs,
                    rescale_min: rmin,
                    rescale_max: rmax,
                });
            }
            let n = preset.required_bands();
            if (!pq.bidx.is_empty() && pq.bidx.len() < n)
                || (pq.bidx.is_empty() && (default_bands as usize) < n)
            {
                let have = if pq.bidx.is_empty() {
                    default_bands as usize
                } else {
                    pq.bidx.len()
                };
                return Err(EngineError::BadRequest(format!(
                    "spectral expression '{raw_expr}' requires {n} bands, got {have}"
                )));
            }
            let mut bs = [1u16; 4];
            for (i, slot) in bs.iter_mut().take(n).enumerate() {
                *slot = pq.bidx.get(i).copied().unwrap_or((i + 1) as u16);
            }
            let rescale = rescale_vals
                .first()
                .copied()
                .unwrap_or_else(|| preset.default_rescale());
            return Ok(BandRequest::Spectral {
                expr: preset,
                bands_1based: bs,
                rescale,
                colormap: pq.colormap,
            });
        }
        // Arbitrary TiTiler expression -> compile to bytecode VM!
        // Supports single expressions (`(b1-b2)/(b1+b2)`) and `;`-separated 3-band RGB
        // expressions (`b3*2;b2*2;b1*2`).
        let parts: Vec<&str> = raw_expr
            .split(';')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if parts.is_empty() {
            return Err(EngineError::BadRequest("empty expression".into()));
        }
        if parts.len() == 3 {
            if pq.colormap_explicit || pq.custom_colormap_json.is_some() {
                return Err(EngineError::BadRequest(
                    "colormap cannot be applied to 3-band RGB output".into(),
                ));
            }
            let compile = |p: &str| ExprProgram::compile_with_limit(p, pq.expr_op_budget).map_err(EngineError::BadRequest);
            let (p0, p1, p2) = (compile(parts[0])?, compile(parts[1])?, compile(parts[2])?);
            let (rmin, rmax) = match rescale_vals.len() {
                0 => {
                    let (lo, hi) = default_rescale_for_dtype(sample_type, false);
                    ([lo; 3], [hi; 3])
                }
                1 => ([rescale_vals[0].0; 3], [rescale_vals[0].1; 3]),
                3 => (
                    [rescale_vals[0].0, rescale_vals[1].0, rescale_vals[2].0],
                    [rescale_vals[0].1, rescale_vals[1].1, rescale_vals[2].1],
                ),
                n => {
                    return Err(EngineError::BadRequest(format!(
                        "rescale count ({n}) does not match band count (3); expected 1 or 3 rescale ranges"
                    )));
                }
            };
            return Ok(BandRequest::CustomExprRgb {
                progs: [p0, p1, p2],
                rescale_min: rmin,
                rescale_max: rmax,
            });
        } else if parts.len() != 1 {
            if parts.len() > 15 {
                return Err(EngineError::BadRequest(format!(
                    "multi-band tile expression count ({}) exceeds maximum of 15",
                    parts.len()
                )));
            }
            if pq.colormap_explicit || pq.custom_colormap_json.is_some() {
                return Err(EngineError::BadRequest(
                    "colormap cannot be applied to multi-band expression output".into(),
                ));
            }
            let mut progs = Vec::with_capacity(parts.len());
            for p in &parts {
                progs.push(ExprProgram::compile_with_limit(p, pq.expr_op_budget).map_err(EngineError::BadRequest)?);
            }
            return Ok(BandRequest::CustomExprMulti { progs });
        }
        if rescale_vals.len() > 1 {
            return Err(EngineError::BadRequest(format!(
                "rescale count ({}) does not match band count (1); expected 1 rescale range",
                rescale_vals.len()
            )));
        }
        let prog = ExprProgram::compile_with_limit(parts[0], pq.expr_op_budget).map_err(EngineError::BadRequest)?;
        let rescale = rescale_vals.first().copied().unwrap_or((-1.0, 1.0));
        return Ok(BandRequest::CustomExpr {
            prog,
            rescale,
            colormap: pq.colormap,
        });
    }

    if sample_type.is_complex() {
        let mode = pq
            .complex_mode
            .unwrap_or(cogzilla_raster::ComplexMode::Amplitude);
        if mode == cogzilla_raster::ComplexMode::Coherence {
            let bs = if pq.bidx.len() == 2 {
                [pq.bidx[0], pq.bidx[1]]
            } else if pq.bidx.is_empty() && default_bands >= 2 {
                [1, 2]
            } else {
                return Err(EngineError::BadRequest(format!(
                    "complex_mode=coherence requires exactly 2 complex bands (pass ?bidx=1,2; got {} bands)",
                    if pq.bidx.is_empty() { default_bands as usize } else { pq.bidx.len() }
                )));
            };
            if rescale_vals.len() > 1 {
                return Err(EngineError::BadRequest(format!(
                    "expected 1 rescale pair for complex coherence output, got {}",
                    rescale_vals.len()
                )));
            }
            let rescale = rescale_vals.first().copied().unwrap_or((0.0, 1.0));
            return Ok(BandRequest::ComplexCoherence {
                bands_1based: bs,
                window: pq.speckle_window,
                rescale,
                colormap: pq.colormap,
            });
        }
        if pq.bidx.len() <= 1 {
            if rescale_vals.len() > 1 {
                return Err(EngineError::BadRequest(format!(
                    "expected 1 rescale pair for complex-band output, got {}",
                    rescale_vals.len()
                )));
            }
            let band_1based = pq.bidx.first().copied().unwrap_or(1);
            let rescale = rescale_vals
                .first()
                .copied()
                .unwrap_or_else(|| mode.default_rescale());
            let colormap = if mode == cogzilla_raster::ComplexMode::Phase
                && !pq.colormap_explicit
                && !pq.colormap_name_set
                && pq.custom_colormap_json.is_none()
            {
                ColormapName::from_str_opt("twilight").unwrap_or(ColormapName::Viridis)
            } else {
                pq.colormap
            };
            return Ok(BandRequest::Complex {
                band_1based,
                mode,
                rescale,
                colormap,
            });
        }
    } else if pq.complex_mode.is_some() {
        return Err(EngineError::BadRequest(format!(
            "complex_mode is only supported on complex-valued rasters (got {sample_type:?})"
        )));
    }

    if !pq.bidx.is_empty() && pq.bidx.len() != 1 && pq.bidx.len() != 3 {
        if pq.bidx.len() > 15 {
            return Err(EngineError::BadRequest(format!(
                "bidx count {} exceeds maximum of 15 bands",
                pq.bidx.len()
            )));
        }
        return Ok(BandRequest::MultiBand {
            bands_1based: pq.bidx.clone(),
        });
    }

    if pq.bidx.len() == 3 || (pq.bidx.is_empty() && default_bands >= 3) {
        if pq.colormap_explicit || pq.custom_colormap_json.is_some() {
            return Err(EngineError::BadRequest(
                "colormap cannot be applied to 3-band RGB output".into(),
            ));
        }
        let bs = if pq.bidx.len() == 3 {
            [pq.bidx[0], pq.bidx[1], pq.bidx[2]]
        } else {
            [1, 2, 3]
        };
        let (rmin, rmax) = match rescale_vals.len() {
            0 => {
                let (lo, hi) = default_rescale_for_dtype(sample_type, false);
                ([lo; 3], [hi; 3])
            }
            1 => ([rescale_vals[0].0; 3], [rescale_vals[0].1; 3]),
            3 => (
                [rescale_vals[0].0, rescale_vals[1].0, rescale_vals[2].0],
                [rescale_vals[0].1, rescale_vals[1].1, rescale_vals[2].1],
            ),
            n => {
                return Err(EngineError::BadRequest(format!(
                    "rescale count ({n}) does not match band count (3); expected 1 or 3 rescale ranges"
                )));
            }
        };
        Ok(BandRequest::Rgb {
            bands_1based: bs,
            rescale_min: rmin,
            rescale_max: rmax,
        })
    } else {
        if rescale_vals.len() > 1 {
            return Err(EngineError::BadRequest(format!(
                "expected 1 rescale pair for single-band output, got {}",
                rescale_vals.len()
            )));
        }
        let b = pq.bidx.first().copied().unwrap_or(1);
        let default_range = default_rescale_for_dtype(sample_type, true);
        let rescale = rescale_vals.first().copied().unwrap_or(default_range);
        Ok(BandRequest::Single {
            band_1based: b,
            rescale,
            colormap: pq.colormap,
        })
    }
}

/// Match TiTiler / rio-tiler resampling semantics: when the source CRS matches the target CRS,
/// `resampling` applies; when reprojecting across CRSes, `reproject` applies (both default to
/// `Nearest`). Uses `engine.get_or_build_crs` (cached) to avoid rebuilding `CrsModel` per tile.
pub(super) fn resolve_resample(
    engine: Option<&TileEngine>,
    pq: &ParsedQuery,
    source_cog: Option<&cogzilla_io::OpenedCog>,
    target_epsg: u16,
) -> ResampleMode {
    let Some(cog) = source_cog else {
        return pq.resample;
    };
    let gk = &cog.index.geo_keys;
    let is_projected = gk.model_type == Some(1)
        || gk.projected_cs_type.is_some()
        || gk.proj_coord_trans.is_some();
    if (target_epsg != 32767 && gk.projected_cs_type == Some(target_epsg))
        || (!is_projected && gk.geographic_type == Some(target_epsg))
    {
        return pq.resample;
    }
    let crs_res = if let Some(eng) = engine {
        eng.get_or_build_crs(cog).ok()
    } else {
        cogzilla_proj::CrsModel::from_geo_keys(gk).ok()
    };
    let same_crs = match crs_res {
        Some(cogzilla_proj::CrsModel::Epsg3857) => target_epsg == 3857,
        Some(ref c) if c.is_wgs84_degrees() => cogzilla_proj::CrsModel::from_epsg(target_epsg)
            .is_ok_and(|t| t.is_wgs84_degrees()),
        _ => false,
    };
    if same_crs { pq.resample } else { pq.reproject }
}

