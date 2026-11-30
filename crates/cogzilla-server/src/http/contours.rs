//! Thin HTTP vector handlers across `/cog`, `/stac`, and `/zarr` (#734, #788),
//! delegating planning and extraction to [`cogzilla_tiler::contours`].

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::{OutputFormat, ResampleMode};
use cogzilla_proj::{CrsModel, TileCoord};
use cogzilla_tiler::contours::{
    self as tiler_contours, decode_scalar_f32_bytes, encode_pixel_center_contours,
    extract_cog_contours, extract_cog_vector_tile, resolve_contour_wgs_and_dst_bbox,
    resolve_contours_route_format,
};

use crate::engine::{BandRequest, EngineError, TileEngine};
use cogzilla_tiler::vector::{
    ContourExtractSpec, DEFAULT_CONTOUR_MAX_SIZE, VectorExtractMode, VectorTileFormat,
};
use cogzilla_tms::TmsDef;

use super::{
    ParsedQuery, apply_unscale_cogs, build_band_request_for_output, data_band_count,
    expand_stac_asset_bidx, open_query_urls, render_stac_bbox_opt_with_ortho,
    resolve_bbox_query_dims_with_ortho, resolve_input_bbox, tile_intersects_cog_with_ortho,
    widest_sample_type,
};

pub(super) use cogzilla_tiler::contours::VectorTilePlan;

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
    if pq.keys.iter().any(|k| matches!(k.as_str(), "resample" | "resampling")) {
        pq.resample
    } else if mode == VectorExtractMode::Polygonize {
        ResampleMode::Nearest
    } else {
        ResampleMode::Bilinear
    }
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
    tiler_contours::build_vector_tile_plan(
        tms_def,
        tms_name,
        coord,
        base_ts,
        algorithm,
        spec,
        resample,
        has_explicit_buffer,
        raw_buffer,
        fmt,
    )
    .map_err(Into::into)
}

pub(super) fn encode_vector_tile_bytes(
    plan: &VectorTilePlan,
    values: Vec<f64>,
    grid_crs: &CrsModel,
    dst_crs: &CrsModel,
    fmt: VectorTileFormat,
) -> Result<(Bytes, &'static str), EngineError> {
    tiler_contours::encode_vector_tile_bytes(plan, values, grid_crs, dst_crs, fmt)
        .map_err(Into::into)
}

fn resolve_contour_bbox_dims(
    engine: &TileEngine,
    primary_cog: &OpenedCog,
    pq: &ParsedQuery,
) -> Result<([f64; 4], CrsModel, u32, u32), EngineError> {
    let ortho = pq.ortho_options();
    let ds_wgs =
        cogzilla_tiler::ortho::cog_wgs84_bounds_with_ortho(&engine.tiler, primary_cog, &ortho)?;
    let (dst_crs, dst_epsg) = pq
        .dst_crs
        .clone()
        .or_else(|| pq.bounds_crs.clone())
        .unwrap_or((CrsModel::Geographic, 4326));
    let max_dim = if pq.max_size_zero {
        4096
    } else if pq.keys.iter().any(|k| k == "max_size") {
        pq.max_size.clamp(2, 4096)
    } else {
        DEFAULT_CONTOUR_MAX_SIZE
    };
    let in_crs_pair = pq
        .bbox_crs
        .as_ref()
        .map(|(c, e)| (c, *e))
        .or_else(|| pq.coord_crs.as_ref().zip(pq.coord_crs_epsg));
    let resolved_raw = match pq.bbox_param {
        Some(raw) => Some(resolve_input_bbox(raw, in_crs_pair.map(|(c, _)| c))?),
        None => None,
    };
    let (wgs_bbox, dst_bbox) =
        resolve_contour_wgs_and_dst_bbox(ds_wgs, resolved_raw, in_crs_pair, &dst_crs, dst_epsg)?;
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
    if pq.width.is_some_and(|x| x < 2) || pq.height.is_some_and(|y| y < 2) {
        return Err(EngineError::BadRequest(
            "contour grid width and height must be >= 2".into(),
        ));
    }
    Ok((dst_bbox, dst_crs, raw_w.clamp(2, 4096), raw_h.clamp(2, 4096)))
}

fn scalar_band_request_for_contours(
    pq: &ParsedQuery,
    cogs: &[Arc<OpenedCog>],
    slot_bands: Option<&[u16]>,
) -> Result<BandRequest, EngineError> {
    let db = if cogs.len() > 1 { cogs.len() as u16 } else { data_band_count(cogs[0].index.full_res()) };
    let st = widest_sample_type(cogs);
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

fn plan_vector_tile_from_query(
    pq: &ParsedQuery,
    tms: &str,
    coord: TileCoord,
    scale_opt: Option<u32>,
    fmt: VectorTileFormat,
) -> Result<(VectorTilePlan, CrsModel, CrsModel), EngineError> {
    let mode = VectorExtractMode::from_tile_algorithm(pq.algorithm.as_deref())?;
    let spec = contour_spec_from_query(pq)?;
    let tms_def = cogzilla_tms::lookup_tms(tms)
        .ok_or_else(|| EngineError::NotFound(format!("unknown TileMatrixSet '{tms}'")))?;
    let base_ts = if pq.keys.iter().any(|k| matches!(k.as_str(), "tilesize" | "tile_size")) {
        pq.tile_size
    } else {
        256 * scale_opt.unwrap_or(1).clamp(1, 4)
    };
    let plan = build_vector_tile_plan(
        tms_def,
        tms,
        coord,
        base_ts,
        pq.algorithm.as_deref(),
        spec,
        vector_resample(pq, mode),
        pq.keys.iter().any(|k| k == "buffer"),
        pq.buffer,
        fmt,
    )?;
    let tms_crs = tms_def.crs_model()?;
    let dst_crs = pq.dst_crs.as_ref().map(|(c, _)| c.clone()).unwrap_or(CrsModel::Geographic);
    Ok((plan, tms_crs, dst_crs))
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
    let (dst_bbox, dst_crs, out_w, out_h) = resolve_contour_bbox_dims(engine, &cogs[0], pq)?;
    let bands = scalar_band_request_for_contours(pq, &cogs, None)?;
    extract_cog_contours(
        &engine.tiler,
        &cogs,
        dst_bbox,
        &dst_crs,
        out_w,
        out_h,
        &bands,
        vector_resample(pq, mode),
        pq.nodata,
        pq.unscale,
        &pq.ortho_options(),
        mode,
        &spec,
        fmt,
    )
    .await
    .map_err(Into::into)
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
        return Ok((
            cogs,
            slot_bands,
            pq_stac,
            vec![1usize; n],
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
    Ok((cogs, slot_bands, pq_stac, slot_epochs, plan.referenced_epochs, plan.footprint_mode))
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
    let (dst_bbox, dst_crs, out_w, out_h) = resolve_contour_bbox_dims(engine, &cogs[0], &pq_stac)?;
    let bands = scalar_band_request_for_contours(&pq_stac, &cogs, slot_bands.as_deref())?;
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
        vector_resample(&pq_stac, mode),
        OutputFormat::RawF32,
        pq_stac.nodata,
        None,
        None,
        true,
        pq_stac.unscale,
        &pq_stac.ortho_options(),
    )
    .await?;
    let values = decode_scalar_f32_bytes(&raw, out_w, out_h, "STAC scalar contour")?;
    encode_pixel_center_contours(dst_bbox, &dst_crs, out_w, out_h, values, mode, &spec, fmt)
        .map_err(Into::into)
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
    let (plan, tms_crs, dst_crs) = plan_vector_tile_from_query(pq, tms, coord, scale_opt, fmt)?;
    let cogs = open_query_urls(engine, &pq.urls, pq.nodata).await?;
    let bands = scalar_band_request_for_contours(pq, &cogs, None)?;
    extract_cog_vector_tile(
        &engine.tiler,
        &cogs,
        tms,
        coord,
        &plan,
        &tms_crs,
        &dst_crs,
        &bands,
        pq.nodata,
        pq.unscale,
        &pq.ortho_options(),
        fmt,
    )
    .await
    .map_err(Into::into)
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
    let (plan, tms_crs, dst_crs) = plan_vector_tile_from_query(pq, tms, coord, scale_opt, fmt)?;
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
        crate::stac::EpochFootprintMode::Intersection => {
            !epoch_hit.is_empty() && epoch_hit.iter().all(|&h| h)
        }
        crate::stac::EpochFootprintMode::Union => any_intersects,
    };
    if !passes {
        return Err(EngineError::NotFound("tile is outside STAC asset bounds".into()));
    }
    let bands = scalar_band_request_for_contours(&pq_stac, &cogs, slot_bands.as_deref())?;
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
    let values = decode_scalar_f32_bytes(&raw, plan.sample_w, plan.sample_h, "STAC scalar vector tile")?;
    encode_vector_tile_bytes(&plan, values, &tms_crs, &dst_crs, fmt)
}
