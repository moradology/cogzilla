//! Shared HTTP vector handlers across `/cog`, `/stac`, and `/zarr` (#734, #788):
//! - `GET /{cog,stac}/contours` (`algorithm=contours|isobands|polygonize`, default `dst_crs=EPSG:4326`)
//! - `GET /{cog,stac}/tiles/{tms}/{z}/{x}/{y}[@scale].{geojson,mvt,pbf}?algorithm=contours|isobands|polygonize`
//! - Shared `VectorTilePlan` + `encode_vector_tile_bytes` reused by `/zarr` vector tiles and `/zarr/contours`

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::{OutputFormat, ResampleMode};
use cogzilla_proj::{CrsModel, TileCoord};
use cogzilla_raster::{ContourGrid, DEFAULT_MVT_BUFFER, DEFAULT_MVT_EXTENT};

use crate::engine::{BandRequest, EngineError, TileEngine};
use cogzilla_tiler::vector::{
    ContourExtractSpec, DEFAULT_CONTOUR_MAX_SIZE, VectorExtractMode, VectorTileFormat,
    expanded_corner_bbox, extract_vector_geojson, extract_vector_mvt,
    sample_cog_scalar_grid_with_ortho,
};
use cogzilla_tms::TmsDef;

use super::{
    ParsedQuery, apply_unscale_cogs, bbox_to_wgs84, build_band_request_for_output,
    data_band_count, expand_stac_asset_bidx, normalize_render_bbox, open_query_urls,
    render_stac_bbox_opt_with_ortho, reproject_wgs84_bounds, resolve_bbox_query_dims_with_ortho,
    resolve_input_bbox, tile_intersects_cog_with_ortho, widest_sample_type,
};

pub(super) fn contour_spec_from_query(pq: &ParsedQuery) -> Result<ContourExtractSpec, EngineError> {
    if let Some(msg) = pq.algorithm_error.as_deref() {
        return Err(EngineError::BadRequest(msg.to_string()));
    }
    ContourExtractSpec::from_opts(
        pq.contour_increment_f64,
        pq.contour_minz_f64,
        pq.contour_maxz_f64,
    )
    .map_err(Into::into)
}

pub(super) fn vector_resample(pq: &ParsedQuery, mode: VectorExtractMode) -> ResampleMode {
    if pq
        .keys
        .iter()
        .any(|k| matches!(k.as_str(), "resample" | "resampling"))
    {
        pq.resample
    } else if mode == VectorExtractMode::Polygonize {
        ResampleMode::Nearest
    } else {
        ResampleMode::Bilinear
    }
}

fn contour_max_size(pq: &ParsedQuery) -> u32 {
    if pq.max_size_zero {
        4096
    } else if pq.keys.iter().any(|k| k == "max_size") {
        pq.max_size.clamp(2, 4096)
    } else {
        DEFAULT_CONTOUR_MAX_SIZE
    }
}

fn validate_contour_dims(
    pq: &ParsedQuery,
    w: u32,
    h: u32,
) -> Result<(u32, u32), EngineError> {
    if pq.width.is_some_and(|x| x < 2) || pq.height.is_some_and(|y| y < 2) {
        return Err(EngineError::BadRequest(
            "contour grid width and height must be >= 2".into(),
        ));
    }
    Ok((w.clamp(2, 4096), h.clamp(2, 4096)))
}

fn resolve_contours_route_format(format_param: Option<&str>) -> Result<VectorTileFormat, EngineError> {
    match format_param.map(str::trim) {
        None | Some("") => Ok(VectorTileFormat::GeoJson),
        Some(ext) => VectorTileFormat::from_ext(ext).ok_or_else(|| {
            EngineError::BadRequest(format!(
                "unsupported /contours format '{ext}' (use geojson, mvt, or pbf)"
            ))
        }),
    }
}

/// Shared tile-sampling geometry plan for `.mvt`, `.pbf`, and `.geojson` vector tiles.
///
/// For `.mvt`/`.pbf`, `unbuffered_tb` maps strictly to `[0, 4096] × [0, 4096]` while `sampled_tb`
/// expands symmetrically by integer grid cells covering the requested clip buffer (`DEFAULT_MVT_BUFFER = 64`
/// extent units when `?buffer=` is omitted) so adjacent tiles share identical boundary crossings.
pub(super) struct VectorTilePlan {
    pub mode: VectorExtractMode,
    pub spec: ContourExtractSpec,
    pub resample: ResampleMode,
    pub base_ts: u32,
    pub intersection_buffer: f32,
    pub unbuffered_tb: [f64; 4],
    pub sampled_tb: [f64; 4],
    pub render_bbox: [f64; 4],
    pub sample_w: u32,
    pub sample_h: u32,
    pub mvt_buffer: i32,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_vector_tile_plan(
    tms_def: &TmsDef,
    tms_name: &str,
    coord: TileCoord,
    base_ts: u32,
    algorithm: Option<&str>,
    spec: ContourExtractSpec,
    resample: ResampleMode,
    has_explicit_buffer: bool,
    raw_buffer: f32,
    fmt: VectorTileFormat,
) -> Result<VectorTilePlan, EngineError> {
    let mode = VectorExtractMode::from_tile_algorithm(algorithm)?;
    let n_cells = base_ts.clamp(16, 256);
    let Some(unbuffered_tb) = tms_def.tile_bounds(coord.z, coord.x, coord.y, 0.0, base_ts) else {
        return Err(EngineError::NotFound(format!(
            "tile {}/{}/{} out of range for {tms_name}",
            coord.z, coord.x, coord.y
        )));
    };

    let (sampled_tb, mvt_buffer, total_cells, intersection_buffer) = match fmt {
        VectorTileFormat::Mvt => {
            let mvt_buf = if has_explicit_buffer {
                ((f64::from(raw_buffer)) * (f64::from(DEFAULT_MVT_EXTENT) / f64::from(base_ts)))
                    .round() as i32
            } else {
                DEFAULT_MVT_BUFFER
            }
            .max(0);
            let cell_mvt = f64::from(DEFAULT_MVT_EXTENT) / f64::from(n_cells);
            let pad_cells = if mvt_buf > 0 {
                (f64::from(mvt_buf) / cell_mvt).ceil() as u32
            } else {
                0
            };
            let actual_px_buf =
                (f64::from(pad_cells) * f64::from(base_ts) / f64::from(n_cells)) as f32;
            let stb = tms_def
                .tile_bounds(coord.z, coord.x, coord.y, actual_px_buf, base_ts)
                .unwrap_or(unbuffered_tb);
            (
                stb,
                mvt_buf,
                n_cells.saturating_add(2 * pad_cells),
                actual_px_buf,
            )
        }
        VectorTileFormat::GeoJson => {
            let stb = tms_def
                .tile_bounds(coord.z, coord.x, coord.y, raw_buffer, base_ts)
                .unwrap_or(unbuffered_tb);
            (stb, 0, n_cells, raw_buffer)
        }
    };

    let (render_bbox, sample_w, sample_h) = match mode {
        VectorExtractMode::Contours | VectorExtractMode::Isobands => {
            let (expanded, n_plus_1) = expanded_corner_bbox(sampled_tb, total_cells);
            (expanded, n_plus_1, n_plus_1)
        }
        VectorExtractMode::Polygonize => (sampled_tb, total_cells, total_cells),
    };

    Ok(VectorTilePlan {
        mode,
        spec,
        resample,
        base_ts,
        intersection_buffer,
        unbuffered_tb,
        sampled_tb,
        render_bbox,
        sample_w,
        sample_h,
        mvt_buffer,
    })
}

pub(super) fn encode_vector_tile_bytes(
    plan: &VectorTilePlan,
    values: Vec<f64>,
    grid_crs: &CrsModel,
    dst_crs: &CrsModel,
    fmt: VectorTileFormat,
) -> Result<(Bytes, &'static str), EngineError> {
    let grid = match plan.mode {
        VectorExtractMode::Contours | VectorExtractMode::Isobands => {
            ContourGrid::from_vertex_corners(
                plan.sampled_tb,
                plan.sample_w as usize,
                plan.sample_h as usize,
                values,
            )
        }
        VectorExtractMode::Polygonize => ContourGrid::from_pixel_centers(
            plan.sampled_tb,
            plan.sample_w as usize,
            plan.sample_h as usize,
            values,
        ),
    }
    .map_err(EngineError::BadRequest)?;

    let bytes = match fmt {
        VectorTileFormat::GeoJson => {
            extract_vector_geojson(&grid, grid_crs, dst_crs, plan.mode, &plan.spec)?
        }
        VectorTileFormat::Mvt => extract_vector_mvt(
            &grid,
            plan.unbuffered_tb,
            plan.mode,
            &plan.spec,
            plan.mvt_buffer,
        )?,
    };
    Ok((Bytes::from(bytes), fmt.content_type()))
}

fn resolve_contour_bbox_dims(
    engine: &TileEngine,
    primary_cog: &OpenedCog,
    pq: &ParsedQuery,
) -> Result<([f64; 4], CrsModel, CrsModel, u32, u32), EngineError> {
    let ortho = pq.ortho_options();
    let crs = engine.get_or_build_crs(primary_cog)?;
    let ds_wgs = cogzilla_tiler::ortho::cog_wgs84_bounds_with_ortho(&engine.tiler, primary_cog, &ortho)?;
    let (dst_crs, dst_epsg) = pq
        .dst_crs
        .clone()
        .or_else(|| pq.bounds_crs.clone())
        .unwrap_or((CrsModel::Geographic, 4326));
    let max_dim = contour_max_size(pq);

    let (wgs_bbox, dst_bbox) = if let Some(raw_bbox) = pq.bbox_param {
        let in_crs_pair = pq
            .bbox_crs
            .as_ref()
            .map(|(c, e)| (c, *e))
            .or_else(|| pq.coord_crs.as_ref().zip(pq.coord_crs_epsg));
        let raw_bbox = resolve_input_bbox(raw_bbox, in_crs_pair.map(|(c, _)| c))?;
        let (in_crs, in_epsg) = match in_crs_pair {
            Some((c, e)) => (c, e),
            None => (&CrsModel::Geographic, 4326),
        };
        let wgs = if in_epsg == 4326 {
            raw_bbox
        } else {
            bbox_to_wgs84(raw_bbox, Some(in_crs))?
        };
        let dst_b = if in_epsg == dst_epsg {
            normalize_render_bbox(raw_bbox, &dst_crs)?
        } else {
            reproject_wgs84_bounds(wgs, &dst_crs)?
        };
        (wgs, dst_b)
    } else {
        let dst_b = if dst_epsg == 4326 {
            normalize_render_bbox(ds_wgs, &dst_crs)?
        } else {
            reproject_wgs84_bounds(ds_wgs, &dst_crs)?
        };
        (ds_wgs, dst_b)
    };

    let (raw_w, raw_h) = resolve_bbox_query_dims_with_ortho(
        engine,
        primary_cog,
        &dst_crs,
        wgs_bbox,
        dst_bbox,
        max_dim,
        pq.width,
        pq.height,
        &ortho,
    );
    let (out_w, out_h) = validate_contour_dims(pq, raw_w, raw_h)?;
    Ok((dst_bbox, dst_crs, crs, out_w, out_h))
}

fn scalar_band_request_for_contours(
    pq: &ParsedQuery,
    db: u16,
    st: cogzilla_raster::SampleType,
    cogs: &[Arc<OpenedCog>],
    slot_bands: Option<&[u16]>,
) -> Result<BandRequest, EngineError> {
    // Strip `algorithm=contours|isobands|polygonize` so `render_crs_bbox` samples raw scalar
    // values instead of pre-rasterizing RGB contours before vector extraction!
    let mut pq_scalar = pq.clone();
    pq_scalar.algorithm = None;
    let mut bands = build_band_request_for_output(
        &pq_scalar,
        db,
        st,
        OutputFormat::RawF32,
        "application/octet-stream",
    )?;
    if pq.unscale {
        apply_unscale_cogs(&mut bands, cogs, slot_bands);
    }
    match &bands {
        BandRequest::Single { .. }
        | BandRequest::Complex { .. }
        | BandRequest::ComplexCoherence { .. }
        | BandRequest::Spectral { .. }
        | BandRequest::CustomExpr { .. } => Ok(bands),
        other => Err(EngineError::BadRequest(format!(
            "vector extraction requires a single elevation/class band or scalar expression (got {other:?}; pass ?bidx=1 or ?expression=)"
        ))),
    }
}

/// `GET /cog/contours`
pub(super) async fn handle_cog_contours(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
) -> Result<(Bytes, &'static str), EngineError> {
    let mode = VectorExtractMode::from_contours_route_algorithm(pq.algorithm.as_deref())?;
    let fmt = resolve_contours_route_format(pq.format_param.as_deref())?;
    let spec = contour_spec_from_query(pq)?;
    let cogs = open_query_urls(engine, &pq.urls, pq.nodata).await?;
    let (dst_bbox, dst_crs, _src_crs, out_w, out_h) =
        resolve_contour_bbox_dims(engine, &cogs[0], pq)?;

    let full = cogs[0].index.full_res();
    let db = if cogs.len() > 1 {
        cogs.len() as u16
    } else {
        data_band_count(full)
    };
    let st = widest_sample_type(&cogs);
    let bands = scalar_band_request_for_contours(pq, db, st, &cogs, None)?;
    let rs = vector_resample(pq, mode);

    let values = sample_cog_scalar_grid_with_ortho(&engine.tiler,
        &cogs,
        dst_bbox,
        &dst_crs,
        out_w,
        out_h,
        &bands,
        rs,
        pq.nodata,
        pq.unscale,
        &pq.ortho_options(),
    )
    .await?;
    let grid = ContourGrid::from_pixel_centers(dst_bbox, out_w as usize, out_h as usize, values)
        .map_err(EngineError::BadRequest)?;
    let bytes = match fmt {
        VectorTileFormat::GeoJson => extract_vector_geojson(&grid, &dst_crs, &dst_crs, mode, &spec)?,
        VectorTileFormat::Mvt => extract_vector_mvt(&grid, dst_bbox, mode, &spec, 0)?,
    };
    Ok((Bytes::from(bytes), fmt.content_type()))
}

async fn resolve_stac_contour_cogs(
    engine: &TileEngine,
    stac_source: &crate::stac::StacSource,
    pq: &ParsedQuery,
) -> Result<
    (
        Vec<Arc<OpenedCog>>,
        Option<Vec<u16>>,
        ParsedQuery,
        Vec<usize>,
        Vec<usize>,
        crate::stac::EpochFootprintMode,
    ),
    EngineError,
> {
    let items = stac_source.load_epochs(engine).await?;
    let mut pq_stac = pq.clone();
    if items.len() == 1 {
        let (names, cogs, rewritten_expr) = crate::stac::resolve_stac_assets(
            engine,
            &items[0],
            &pq.assets,
            pq.expr_raw.as_deref(),
            pq.nodata,
        )
        .await?;
        let n = cogs.len();
        let (cogs, slot_bands) =
            expand_stac_asset_bidx(&mut pq_stac, &names, cogs, rewritten_expr, true)?;
        let slot_epochs = vec![1usize; cogs.len().max(n)];
        return Ok((
            cogs,
            slot_bands,
            pq_stac,
            slot_epochs,
            vec![1],
            crate::stac::EpochFootprintMode::Union,
        ));
    }
    let plan = crate::stac::plan_multi_epoch_stac(
        &items,
        &pq.asset_entries,
        &pq.asset_bidx_by_name,
        pq.expr_raw.as_deref(),
        &pq.bidx,
    )?;
    let resolved = crate::stac::open_multi_epoch_assets(
        engine,
        &items,
        &plan,
        pq.zarr_variable.as_deref(),
        pq.zarr_group.as_deref(),
        &pq.zarr_sel,
        pq.zarr_decode_times,
        pq.nodata,
        true,
    )
    .await?;
    let pre_assets = resolved.as_polymorphic();
    let slot_epochs = crate::stac::multi_epoch_slot_epochs(&plan, &pre_assets, pq.asset_as_band);
    let (exp_assets, slot_bands, rewritten_expr, _) = crate::stac::finalize_multi_epoch_expr(
        &items,
        &plan,
        pre_assets,
        pq.expr_raw.as_deref(),
        pq.asset_as_band,
    )?;
    let mut cogs = Vec::with_capacity(exp_assets.len());
    for a in exp_assets {
        match a {
            crate::stac::StacRasterAsset::Cog(c) => cogs.push(c),
            crate::stac::StacRasterAsset::Zarr(_) => {
                return Err(EngineError::BadRequest(
                    "this operation requires COG/GeoTIFF assets; found a Zarr asset".into(),
                ));
            }
        }
    }
    pq_stac.expr_raw = rewritten_expr;
    pq_stac.asset_exprs.clear();
    pq_stac.asset_bidx.clear();
    pq_stac.bidx.clear();
    Ok((
        cogs,
        slot_bands,
        pq_stac,
        slot_epochs,
        plan.referenced_epochs,
        plan.footprint_mode,
    ))
}

/// `GET /stac/contours`
pub(super) async fn handle_stac_contours(
    engine: &Arc<TileEngine>,
    stac_source: crate::stac::StacSource,
    pq: &ParsedQuery,
) -> Result<(Bytes, &'static str), EngineError> {
    let mode = VectorExtractMode::from_contours_route_algorithm(pq.algorithm.as_deref())?;
    let fmt = resolve_contours_route_format(pq.format_param.as_deref())?;
    let spec = contour_spec_from_query(pq)?;
    let (cogs, slot_bands, pq_stac, _, _, _) =
        resolve_stac_contour_cogs(engine, &stac_source, pq).await?;
    let (dst_bbox, dst_crs, _src_crs, out_w, out_h) =
        resolve_contour_bbox_dims(engine, &cogs[0], &pq_stac)?;

    let full = cogs[0].index.full_res();
    let db = if cogs.len() > 1 {
        cogs.len() as u16
    } else {
        data_band_count(full)
    };
    let st = widest_sample_type(&cogs);
    let bands =
        scalar_band_request_for_contours(&pq_stac, db, st, &cogs, slot_bands.as_deref())?;
    let rs = vector_resample(&pq_stac, mode);

    let ortho = pq_stac.ortho_options();
    let raw = render_stac_bbox_opt_with_ortho(
        engine,
        &cogs,
        slot_bands.as_deref(),
        dst_bbox,
        &dst_crs,
        false,
        out_w,
        out_h,
        None,
        &bands,
        rs,
        OutputFormat::RawF32,
        pq_stac.nodata,
        None,
        None,
        true,
        pq_stac.unscale,
        &ortho,
    )
    .await?;

    let expected = (out_w as usize) * (out_h as usize);
    if raw.len() != expected * 4 {
        return Err(EngineError::BadRequest(format!(
            "unexpected STAC scalar contour byte length {}",
            raw.len()
        )));
    }
    let values: Vec<f64> = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64)
        .collect();
    let grid = ContourGrid::from_pixel_centers(dst_bbox, out_w as usize, out_h as usize, values)
        .map_err(EngineError::BadRequest)?;
    let bytes = match fmt {
        VectorTileFormat::GeoJson => extract_vector_geojson(&grid, &dst_crs, &dst_crs, mode, &spec)?,
        VectorTileFormat::Mvt => extract_vector_mvt(&grid, dst_bbox, mode, &spec, 0)?,
    };
    Ok((Bytes::from(bytes), fmt.content_type()))
}

/// `GET /cog/tiles/{tms}/{z}/{x}/{y}.{geojson,mvt,pbf}?algorithm=contours|isobands|polygonize`
pub(super) async fn handle_cog_vector_tile(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    tms: &str,
    coord: TileCoord,
    scale_opt: Option<u32>,
    fmt: VectorTileFormat,
) -> Result<(Bytes, &'static str), EngineError> {
    let mode = VectorExtractMode::from_tile_algorithm(pq.algorithm.as_deref())?;
    let spec = contour_spec_from_query(pq)?;
    let tms_def = cogzilla_tms::lookup_tms(tms)
        .ok_or_else(|| EngineError::NotFound(format!("unknown TileMatrixSet '{tms}'")))?;
    let base_ts = if pq.keys.iter().any(|k| matches!(k.as_str(), "tilesize" | "tile_size")) {
        pq.tile_size
    } else {
        256 * scale_opt.unwrap_or(1).clamp(1, 4)
    };
    let has_buf = pq.keys.iter().any(|k| k == "buffer");
    let plan = build_vector_tile_plan(
        tms_def,
        tms,
        coord,
        base_ts,
        pq.algorithm.as_deref(),
        spec,
        vector_resample(pq, mode),
        has_buf,
        pq.buffer,
        fmt,
    )?;

    let tms_crs = tms_def.crs_model()?;
    let dst_crs = pq
        .dst_crs
        .as_ref()
        .map(|(c, _)| c.clone())
        .unwrap_or(CrsModel::Geographic);

    let ortho = pq.ortho_options();
    let cogs = open_query_urls(engine, &pq.urls, pq.nodata).await?;
    let mut any_intersects = false;
    for c in &cogs {
        if tile_intersects_cog_with_ortho(
            engine,
            c,
            tms,
            coord,
            plan.intersection_buffer,
            plan.base_ts,
            &ortho,
        )? {
            any_intersects = true;
            break;
        }
    }
    if !any_intersects {
        return Err(EngineError::NotFound("tile is outside COG bounds".into()));
    }

    let full = cogs[0].index.full_res();
    let db = if cogs.len() > 1 {
        cogs.len() as u16
    } else {
        data_band_count(full)
    };
    let st = widest_sample_type(&cogs);
    let bands = scalar_band_request_for_contours(pq, db, st, &cogs, None)?;

    let values = sample_cog_scalar_grid_with_ortho(&engine.tiler,
        &cogs,
        plan.render_bbox,
        &tms_crs,
        plan.sample_w,
        plan.sample_h,
        &bands,
        plan.resample,
        pq.nodata,
        pq.unscale,
        &ortho,
    )
    .await?;
    encode_vector_tile_bytes(&plan, values, &tms_crs, &dst_crs, fmt)
}

/// `GET /stac/tiles/{tms}/{z}/{x}/{y}.{geojson,mvt,pbf}?algorithm=contours|isobands|polygonize`
pub(super) async fn handle_stac_vector_tile(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    stac_source: crate::stac::StacSource,
    tms: &str,
    coord: TileCoord,
    scale_opt: Option<u32>,
    fmt: VectorTileFormat,
) -> Result<(Bytes, &'static str), EngineError> {
    let mode = VectorExtractMode::from_tile_algorithm(pq.algorithm.as_deref())?;
    let spec = contour_spec_from_query(pq)?;
    let tms_def = cogzilla_tms::lookup_tms(tms)
        .ok_or_else(|| EngineError::NotFound(format!("unknown TileMatrixSet '{tms}'")))?;
    let base_ts = if pq.keys.iter().any(|k| matches!(k.as_str(), "tilesize" | "tile_size")) {
        pq.tile_size
    } else {
        256 * scale_opt.unwrap_or(1).clamp(1, 4)
    };
    let has_buf = pq.keys.iter().any(|k| k == "buffer");
    let plan = build_vector_tile_plan(
        tms_def,
        tms,
        coord,
        base_ts,
        pq.algorithm.as_deref(),
        spec,
        vector_resample(pq, mode),
        has_buf,
        pq.buffer,
        fmt,
    )?;

    let tms_crs = tms_def.crs_model()?;
    let dst_crs = pq
        .dst_crs
        .as_ref()
        .map(|(c, _)| c.clone())
        .unwrap_or(CrsModel::Geographic);

    let (cogs, slot_bands, pq_stac, slot_epochs, referenced_epochs, footprint_mode) =
        resolve_stac_contour_cogs(engine, &stac_source, pq).await?;

    let ortho = pq.ortho_options();
    let mut epoch_hit = vec![false; referenced_epochs.len()];
    let mut any_intersects = false;
    for (idx, c) in cogs.iter().enumerate() {
        if tile_intersects_cog_with_ortho(
            engine,
            c,
            tms,
            coord,
            plan.intersection_buffer,
            plan.base_ts,
            &ortho,
        )? {
            any_intersects = true;
            let ep = slot_epochs.get(idx).copied().unwrap_or(1);
            if let Some(pos) = referenced_epochs.iter().position(|&e| e == ep) {
                epoch_hit[pos] = true;
            }
        }
    }
    let passes = match footprint_mode {
        crate::stac::EpochFootprintMode::Intersection => !epoch_hit.is_empty() && epoch_hit.iter().all(|&h| h),
        crate::stac::EpochFootprintMode::Union => any_intersects,
    };
    if !passes {
        return Err(EngineError::NotFound("tile is outside STAC asset bounds".into()));
    }

    let full = cogs[0].index.full_res();
    let db = if cogs.len() > 1 {
        cogs.len() as u16
    } else {
        data_band_count(full)
    };
    let st = widest_sample_type(&cogs);
    let bands =
        scalar_band_request_for_contours(&pq_stac, db, st, &cogs, slot_bands.as_deref())?;

    let raw = render_stac_bbox_opt_with_ortho(
        engine,
        &cogs,
        slot_bands.as_deref(),
        plan.render_bbox,
        &tms_crs,
        false,
        plan.sample_w,
        plan.sample_h,
        None,
        &bands,
        plan.resample,
        OutputFormat::RawF32,
        pq_stac.nodata,
        None,
        None,
        true,
        pq_stac.unscale,
        &ortho,
    )
    .await?;

    let expected = (plan.sample_w as usize) * (plan.sample_h as usize);
    if raw.len() != expected * 4 {
        return Err(EngineError::BadRequest(format!(
            "unexpected STAC scalar vector tile byte length {}",
            raw.len()
        )));
    }
    let values: Vec<f64> = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64)
        .collect();
    encode_vector_tile_bytes(&plan, values, &tms_crs, &dst_crs, fmt)
}
