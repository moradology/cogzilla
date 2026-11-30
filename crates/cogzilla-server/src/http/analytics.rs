//! Thin HTTP batch analytics handlers across `/cog`, `/stac`, `/mosaicjson`, and `/zarr`,
//! delegating parsing and sampling to [`cogzilla_tiler::analytics`].

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_catalog::catalog::SceneCatalog;
use cogzilla_kernel::ResampleMode;
use cogzilla_proj::CrsModel;
use cogzilla_tiler::analytics::{
    self as tiler_analytics, MosaicSampleOpts, StacSampleOpts, discretize_cog_profile,
    finish_zarr_profile_json, sample_cog_matrix, sample_mosaic_matrix, sample_stac_matrix,
    sample_zarr_points_json,
};
use cogzilla_tiler::profile::{
    DiscretizedProfile, MAX_PROFILE_OUTPUT_SAMPLES, ProfileSampling, discretize_geodesic_profile,
    normalize_profile_parts, parse_profile_body, parse_profile_params, select_cog_profile_ifd,
};
use cogzilla_zarr::{ArrayMeta, ZarrGeo, ZarrStore};

use crate::engine::{EngineError, TileEngine};
use crate::stats::point_batch::{
    SampledPointMatrix, normalize_batch_coords, sample_cog_points_at_ifd,
};

use super::mosaicjson::catalog_query_from_pq;
use super::{ParsedQuery, open_query_urls, prepare_mosaic_pq, stac_entry_options};

pub(super) use cogzilla_tiler::analytics::build_points_response_json;

pub(super) fn parse_points_body(
    body_bytes: &[u8],
) -> Result<(Vec<[f64; 2]>, Option<CrsModel>), EngineError> {
    let cap = crate::config::Config::global().max_batch_points;
    tiler_analytics::parse_points_body(body_bytes, cap).map_err(Into::into)
}

pub(super) fn apply_batch_expression(
    matrix: SampledPointMatrix,
    expr_raw: Option<&str>,
) -> Result<SampledPointMatrix, EngineError> {
    tiler_analytics::apply_batch_expression(matrix, expr_raw).map_err(Into::into)
}

pub(super) fn build_profile_response_json(
    prof: &DiscretizedProfile,
    matrix: &SampledPointMatrix,
) -> Result<serde_json::Value, EngineError> {
    tiler_analytics::build_profile_response_json(prof, matrix).map_err(Into::into)
}

/// `POST /cog/points`
pub(super) async fn handle_cog_points(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    body_bytes: &[u8],
) -> Result<(Bytes, &'static str), EngineError> {
    let cfg = crate::config::Config::global();
    let (raw_coords, body_crs) = parse_points_body(body_bytes)?;
    let eff_crs = pq.coord_crs.as_ref().or(body_crs.as_ref());
    let lonlat_pts = normalize_batch_coords(&raw_coords, eff_crs, cfg.max_batch_points)?;
    let cogs = open_query_urls(engine, &pq.urls, pq.nodata).await?;
    let matrix = sample_cog_matrix(
        &engine.tiler,
        cogs,
        &lonlat_pts,
        &pq.bidx,
        pq.expr_raw.as_deref(),
        pq.resample,
        pq.unscale,
        pq.nodata,
        cfg.max_batch_blocks,
        &pq.ortho_options(),
        None,
    )
    .await?;
    let body = build_points_response_json(&raw_coords, &matrix);
    Ok((Bytes::from(body.to_string()), "application/json"))
}

/// `POST /cog/profile`
pub(super) async fn handle_cog_profile(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    raw_query: &str,
    body_bytes: &[u8],
) -> Result<(Bytes, &'static str), EngineError> {
    let cfg = crate::config::Config::global();
    let resample_explicit =
        pq.keys.iter().any(|k| matches!(k.as_str(), "resample" | "resampling"));
    let params = parse_profile_params(raw_query, pq.resample, resample_explicit)?;
    let (raw_parts, is_multi, body_crs) = parse_profile_body(body_bytes)?;
    let norm_parts = normalize_profile_parts(&raw_parts, pq.coord_crs.as_ref().or(body_crs.as_ref()))?;

    let cogs = open_query_urls(engine, &pq.urls, pq.nodata).await?;
    let (prof, ds_m) =
        discretize_cog_profile(&engine.tiler, &cogs[0], &norm_parts, is_multi, &params.sampling)?;
    let matrix = sample_cog_matrix(
        &engine.tiler,
        cogs,
        &prof.lonlat_pts,
        &pq.bidx,
        pq.expr_raw.as_deref(),
        params.resample,
        pq.unscale,
        pq.nodata,
        cfg.max_batch_blocks,
        &pq.ortho_options(),
        ds_m,
    )
    .await?;
    let body = build_profile_response_json(&prof, &matrix)?;
    Ok((Bytes::from(body.to_string()), "application/json"))
}

/// Multi-epoch STAC matrix sampler for `POST /stac/points` and `POST /stac/profile`.
async fn sample_multi_epoch_stac_matrix(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    items: &[Arc<crate::stac::StacItem>],
    lonlat_pts: Arc<Vec<(f64, f64)>>,
    resample: ResampleMode,
    ds_m: Option<f64>,
) -> Result<SampledPointMatrix, EngineError> {
    let cfg = crate::config::Config::global();
    let plan = crate::stac::plan_multi_epoch_stac(
        items,
        &pq.asset_entries,
        &pq.asset_bidx_by_name,
        pq.expr_raw.as_deref(),
        &pq.bidx,
    )?;
    let resolved = crate::stac::open_multi_epoch_assets(
        engine,
        items,
        &plan,
        pq.zarr_variable.as_deref(),
        pq.zarr_group.as_deref(),
        &pq.zarr_sel,
        pq.zarr_decode_times,
        pq.nodata,
        false,
    )
    .await?;
    let cogs = match resolved {
        crate::stac::ResolvedAssets::AllCog(cogs) => cogs,
        crate::stac::ResolvedAssets::Mixed(_) => {
            return Err(EngineError::BadRequest(
                "this operation requires COG/GeoTIFF assets; found a Zarr asset".into(),
            ));
        }
    };

    let n_sels = cogs.len();
    let mut set = tokio::task::JoinSet::new();
    for (idx, (cog, sel)) in cogs.iter().zip(&plan.selections).enumerate() {
        let eng = Arc::clone(engine);
        let cog_c = Arc::clone(cog);
        let pts = Arc::clone(&lonlat_pts);
        let unscale = pq.unscale;
        let nodata = pq.nodata;
        let max_blocks = cfg.max_batch_blocks;
        let bidx_sel = sel.explicit_bidx.clone();
        set.spawn(async move {
            let ifd_idx = match ds_m {
                Some(d) if d > 0.0 => {
                    let crs = eng.get_or_build_crs(&cog_c)?;
                    select_cog_profile_ifd(&cog_c, &crs, d)
                }
                _ => 0,
            };
            let mat = sample_cog_points_at_ifd(
                &eng,
                &cog_c,
                ifd_idx,
                &pts,
                bidx_sel.as_deref(),
                resample,
                unscale,
                nodata,
                max_blocks,
            )
            .await?;
            Ok::<_, EngineError>((idx, mat))
        });
    }
    let mut ordered: Vec<Option<SampledPointMatrix>> = vec![None; n_sels];
    while let Some(res) = set.join_next().await {
        let (idx, mat) =
            res.map_err(|e| EngineError::BadRequest(format!("STAC point worker failed: {e}")))??;
        ordered[idx] = Some(mat);
    }

    let poly_assets: Vec<crate::stac::StacRasterAsset> =
        cogs.into_iter().map(crate::stac::StacRasterAsset::Cog).collect();
    let (_expanded, _slot_bands, rewritten_expr, slot_descriptions) =
        crate::stac::finalize_multi_epoch_expr(
            items,
            &plan,
            poly_assets,
            pq.expr_raw.as_deref(),
            pq.asset_as_band,
        )?;

    let n_pts = lonlat_pts.len();
    let mut stack_rows: Vec<Vec<f64>> = vec![Vec::new(); n_pts];
    let mut total_blocks = 0usize;
    let mut per_point_valid_epochs: Vec<Vec<usize>> = vec![Vec::new(); n_pts];

    for (sel, mat_opt) in plan.selections.iter().zip(ordered) {
        let mat = mat_opt.expect("selection matrix populated");
        total_blocks += mat.blocks_fetched;
        for (pt_i, row) in mat.rows.iter().enumerate() {
            if row.iter().any(|v| v.is_finite())
                && !per_point_valid_epochs[pt_i].contains(&sel.epoch_1based)
            {
                per_point_valid_epochs[pt_i].push(sel.epoch_1based);
            }
            stack_rows[pt_i].extend_from_slice(row);
        }
    }

    let in_bounds_points = per_point_valid_epochs
        .iter()
        .filter(|valid| match plan.footprint_mode {
            crate::stac::EpochFootprintMode::Intersection => {
                plan.referenced_epochs.iter().all(|e| valid.contains(e))
            }
            crate::stac::EpochFootprintMode::Union => !valid.is_empty(),
        })
        .count();

    let band_names: Vec<String> = (1..=slot_descriptions.len()).map(|i| format!("b{i}")).collect();
    let mut matrix = SampledPointMatrix {
        band_names,
        band_descriptions: slot_descriptions,
        rows: stack_rows,
        blocks_fetched: total_blocks,
        in_bounds_points,
    };
    if let Some(ref expr_str) = rewritten_expr {
        matrix = apply_batch_expression(matrix, Some(expr_str))?;
    }
    Ok(matrix)
}

fn stac_sample_opts<'a>(
    stac_prefix: &'a str,
    pq: &'a ParsedQuery,
    names: &[String],
) -> StacSampleOpts<'a> {
    StacSampleOpts {
        stac_prefix,
        entry_opts: stac_entry_options(pq, names),
        expr_raw: pq.expr_raw.as_deref(),
        bidx: &pq.bidx,
        asset_as_band: pq.asset_as_band,
        unscale: pq.unscale,
        nodata: pq.nodata,
        max_batch_blocks: crate::config::Config::global().max_batch_blocks,
        ortho: pq.ortho_options(),
    }
}

/// `POST /stac/points`
pub(super) async fn handle_stac_points(
    engine: &Arc<TileEngine>,
    stac_source: crate::stac::StacSource,
    stac_prefix: &str,
    pq: &ParsedQuery,
    body_bytes: &[u8],
) -> Result<(Bytes, &'static str), EngineError> {
    let cfg = crate::config::Config::global();
    let (raw_coords, body_crs) = parse_points_body(body_bytes)?;
    let eff_crs = pq.coord_crs.as_ref().or(body_crs.as_ref());
    let lonlat_pts = Arc::new(normalize_batch_coords(&raw_coords, eff_crs, cfg.max_batch_points)?);

    let items = stac_source.load_epochs(engine).await?;
    let matrix = if items.len() > 1 {
        sample_multi_epoch_stac_matrix(engine, pq, &items, lonlat_pts, pq.resample, None).await?
    } else {
        let item = items.into_iter().next().unwrap();
        let (names, cogs, rewritten_expr) = crate::stac::resolve_stac_assets(
            engine,
            &item,
            &pq.assets,
            pq.expr_raw.as_deref(),
            pq.nodata,
        )
        .await?;
        let opts = stac_sample_opts(stac_prefix, pq, &names);
        sample_stac_matrix(
            &engine.tiler,
            opts,
            names,
            cogs,
            rewritten_expr,
            &lonlat_pts,
            pq.resample,
            None,
        )
        .await?
    };
    let body = build_points_response_json(&raw_coords, &matrix);
    Ok((Bytes::from(body.to_string()), "application/json"))
}

/// `POST /stac/profile`
pub(super) async fn handle_stac_profile(
    engine: &Arc<TileEngine>,
    stac_source: crate::stac::StacSource,
    stac_prefix: &str,
    pq: &ParsedQuery,
    raw_query: &str,
    body_bytes: &[u8],
) -> Result<(Bytes, &'static str), EngineError> {
    let resample_explicit =
        pq.keys.iter().any(|k| matches!(k.as_str(), "resample" | "resampling"));
    let params = parse_profile_params(raw_query, pq.resample, resample_explicit)?;
    let (raw_parts, is_multi, body_crs) = parse_profile_body(body_bytes)?;
    let norm_parts =
        normalize_profile_parts(&raw_parts, pq.coord_crs.as_ref().or(body_crs.as_ref()))?;

    let items = stac_source.load_epochs(engine).await?;
    if items.len() > 1 {
        let (prof, ds_m) = match params.sampling {
            ProfileSampling::NativeGrid => {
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
                    false,
                )
                .await?;
                let ref_cog = match &resolved {
                    crate::stac::ResolvedAssets::AllCog(cogs) => cogs.first().cloned(),
                    crate::stac::ResolvedAssets::Mixed(_) => None,
                }
                .ok_or_else(|| {
                    EngineError::NotFound("no matching STAC COG assets resolved for profile".into())
                })?;
                discretize_cog_profile(
                    &engine.tiler,
                    &ref_cog,
                    &norm_parts,
                    is_multi,
                    &ProfileSampling::NativeGrid,
                )?
            }
            sampling => {
                let p = discretize_geodesic_profile(
                    &norm_parts,
                    is_multi,
                    &sampling,
                    MAX_PROFILE_OUTPUT_SAMPLES,
                )?;
                let step = p.avg_step_m();
                (p, Some(step))
            }
        };
        let pts = Arc::new(prof.lonlat_pts.clone());
        let matrix =
            sample_multi_epoch_stac_matrix(engine, pq, &items, pts, params.resample, ds_m).await?;
        let body = build_profile_response_json(&prof, &matrix)?;
        return Ok((Bytes::from(body.to_string()), "application/json"));
    }

    let item = items.into_iter().next().unwrap();
    let (names, cogs, rewritten_expr) = crate::stac::resolve_stac_assets(
        engine,
        &item,
        &pq.assets,
        pq.expr_raw.as_deref(),
        pq.nodata,
    )
    .await?;
    let ref_cog = cogs
        .first()
        .ok_or_else(|| EngineError::NotFound("no matching STAC assets resolved for profile".into()))?;
    let (prof, ds_m) =
        discretize_cog_profile(&engine.tiler, ref_cog, &norm_parts, is_multi, &params.sampling)?;
    let opts = stac_sample_opts(stac_prefix, pq, &names);
    let matrix = sample_stac_matrix(
        &engine.tiler,
        opts,
        names,
        cogs,
        rewritten_expr,
        &prof.lonlat_pts,
        params.resample,
        ds_m,
    )
    .await?;
    let body = build_profile_response_json(&prof, &matrix)?;
    Ok((Bytes::from(body.to_string()), "application/json"))
}

fn mosaic_sample_opts(pq: &ParsedQuery) -> MosaicSampleOpts<'_> {
    MosaicSampleOpts {
        assets: &pq.assets,
        bidx: &pq.bidx,
        expr_raw: pq.expr_raw.as_deref(),
        pixel_selection: pq.pixel_selection,
        coord_crs_3857: pq.coord_crs_3857,
        unscale: pq.unscale,
        nodata: pq.nodata,
        max_batch_blocks: crate::config::Config::global().max_batch_blocks,
        ortho: pq.ortho_options(),
    }
}

/// `POST /mosaicjson/points` and `POST /mosaic/{name}/points`
pub(super) async fn handle_mosaic_catalog_points(
    engine: &Arc<TileEngine>,
    catalog: &dyn SceneCatalog,
    pq: &ParsedQuery,
    body_bytes: &[u8],
) -> Result<(Bytes, &'static str), EngineError> {
    let cfg = crate::config::Config::global();
    let (raw_coords, body_crs) = parse_points_body(body_bytes)?;
    let eff_crs = pq.coord_crs.as_ref().or(body_crs.as_ref());
    let lonlat_pts = normalize_batch_coords(&raw_coords, eff_crs, cfg.max_batch_points)?;
    let eff_pq = prepare_mosaic_pq(pq)?;
    let matrix = sample_mosaic_matrix(
        &engine.tiler,
        mosaic_sample_opts(&eff_pq),
        catalog,
        |bbox| catalog_query_from_pq(&eff_pq, bbox, None),
        |c, nd| engine.store.with_nodata(c, nd),
        &lonlat_pts,
        Some(&raw_coords),
        eff_pq.resample,
        None,
    )
    .await?;
    let body = build_points_response_json(&raw_coords, &matrix);
    Ok((Bytes::from(body.to_string()), "application/json"))
}

/// `POST /mosaicjson/profile` and `POST /mosaic/{name}/profile`
pub(super) async fn handle_mosaic_catalog_profile(
    engine: &Arc<TileEngine>,
    catalog: &dyn SceneCatalog,
    pq: &ParsedQuery,
    raw_query: &str,
    body_bytes: &[u8],
) -> Result<(Bytes, &'static str), EngineError> {
    let resample_explicit =
        pq.keys.iter().any(|k| matches!(k.as_str(), "resample" | "resampling"));
    let params = parse_profile_params(raw_query, pq.resample, resample_explicit)?;
    let (raw_parts, is_multi, body_crs) = parse_profile_body(body_bytes)?;
    let norm_parts =
        normalize_profile_parts(&raw_parts, pq.coord_crs.as_ref().or(body_crs.as_ref()))?;

    let (prof, ds_m) = match params.sampling {
        ProfileSampling::NativeGrid => {
            let (mut mx_min, mut my_min, mut mx_max, mut my_max) =
                (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
            for part in &norm_parts {
                for &(lon, lat) in part {
                    let (mx, my) = cogzilla_proj::mercator::lonlat_deg_to_mercator(lon, lat);
                    if mx.is_finite() && my.is_finite() {
                        mx_min = mx_min.min(mx);
                        my_min = my_min.min(my);
                        mx_max = mx_max.max(mx);
                        my_max = my_max.max(my);
                    }
                }
            }
            let allow_flat_fallback = !catalog.supports_named_assets();
            let first_url = if mx_min.is_finite() {
                let q = catalog_query_from_pq(pq, [mx_min, my_min, mx_max, my_max], None);
                catalog
                    .query_scenes_3857_async(&q)
                    .await?
                    .into_iter()
                    .find_map(|s| s.resolve_hrefs(&pq.assets, allow_flat_fallback))
                    .and_then(|v| v.into_iter().next())
            } else {
                None
            }
            .ok_or_else(|| {
                EngineError::NotFound("profile transect is completely outside mosaic bounds".into())
            })?;
            let cog = engine
                .store
                .open_uri(&first_url)
                .await
                .map_err(|e| crate::engine::asset_fetch_error(&first_url, e))?;
            discretize_cog_profile(
                &engine.tiler,
                &cog,
                &norm_parts,
                is_multi,
                &ProfileSampling::NativeGrid,
            )?
        }
        sampling => {
            let p = discretize_geodesic_profile(
                &norm_parts,
                is_multi,
                &sampling,
                MAX_PROFILE_OUTPUT_SAMPLES,
            )?;
            let step = p.avg_step_m();
            (p, Some(step))
        }
    };

    let eff_pq = prepare_mosaic_pq(pq)?;
    let matrix = sample_mosaic_matrix(
        &engine.tiler,
        mosaic_sample_opts(&eff_pq),
        catalog,
        |bbox| catalog_query_from_pq(&eff_pq, bbox, None),
        |c, nd| engine.store.with_nodata(c, nd),
        &prof.lonlat_pts,
        None,
        params.resample,
        ds_m,
    )
    .await?;
    let body = build_profile_response_json(&prof, &matrix)?;
    Ok((Bytes::from(body.to_string()), "application/json"))
}

fn zarr_err_to_tiler_err(err: cogzilla_zarr::ZarrError) -> cogzilla_tiler::TilerError {
    match super::zarr::zarr_err_to_engine_err(err) {
        EngineError::Io(e) => cogzilla_tiler::TilerError::Io(e),
        EngineError::NotFound(m) => cogzilla_tiler::TilerError::NotFound(m),
        EngineError::NotImplemented(m) => cogzilla_tiler::TilerError::NotImplemented(m),
        EngineError::BadGateway(m) => cogzilla_tiler::TilerError::BadGateway(m),
        other => cogzilla_tiler::TilerError::BadRequest(other.to_string()),
    }
}

/// Shared Zarr batch point sampler invoked from `zarr::stats` (`POST /zarr/points`).
#[allow(clippy::too_many_arguments)]
pub(super) async fn handle_zarr_points_from_parts(
    store: &dyn ZarrStore,
    array_prefix: &str,
    meta: &ArrayMeta,
    x_axis: usize,
    y_axis: usize,
    geo: &ZarrGeo,
    band_idx: Option<u64>,
    coord_crs: Option<&CrsModel>,
    resample: ResampleMode,
    unscale: bool,
    nodata: Option<f32>,
    expression: Option<&str>,
    body_bytes: &[u8],
) -> Result<serde_json::Value, EngineError> {
    let cfg = crate::config::Config::global();
    sample_zarr_points_json(
        store,
        array_prefix,
        meta,
        x_axis,
        y_axis,
        geo,
        band_idx,
        coord_crs,
        resample,
        unscale,
        nodata,
        expression,
        body_bytes,
        cfg.max_batch_points,
        cfg.max_batch_blocks,
        zarr_err_to_tiler_err,
    )
    .await
    .map_err(Into::into)
}

/// Discretize Zarr profile query + body and optionally pick multiscale resolution via `avg_step_m`.
#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_zarr_profile(
    raw_query: &str,
    parsed_resample: ResampleMode,
    resample_explicit: bool,
    coord_crs: Option<&CrsModel>,
    base_geo: &ZarrGeo,
    base_w: u32,
    base_h: u32,
    body_bytes: &[u8],
) -> Result<(DiscretizedProfile, ResampleMode, Option<f64>), EngineError> {
    tiler_analytics::prepare_zarr_profile(
        raw_query,
        parsed_resample,
        resample_explicit,
        coord_crs,
        base_geo,
        base_w,
        base_h,
        body_bytes,
    )
    .map_err(Into::into)
}

/// Complete Zarr profile sampling after `zarr::stats` resolves any multiscale array level.
#[allow(clippy::too_many_arguments)]
pub(super) async fn finish_zarr_profile(
    store: &dyn ZarrStore,
    array_prefix: &str,
    meta: &ArrayMeta,
    x_axis: usize,
    y_axis: usize,
    geo: &ZarrGeo,
    band_idx: Option<u64>,
    prof: &DiscretizedProfile,
    resample: ResampleMode,
    unscale: bool,
    nodata: Option<f32>,
    expression: Option<&str>,
) -> Result<serde_json::Value, EngineError> {
    let cfg = crate::config::Config::global();
    finish_zarr_profile_json(
        store,
        array_prefix,
        meta,
        x_axis,
        y_axis,
        geo,
        band_idx,
        prof,
        resample,
        unscale,
        nodata,
        expression,
        cfg.max_batch_blocks,
        zarr_err_to_tiler_err,
    )
    .await
    .map_err(Into::into)
}
