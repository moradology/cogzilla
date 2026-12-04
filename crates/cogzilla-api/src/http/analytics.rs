//! Thin HTTP batch analytics handlers across `/cog`, `/stac`, `/mosaicjson`, and `/zarr`,
//! delegating parsing and sampling to [`cogzilla_tiler::analytics`].

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_tiler::deps::catalog::catalog::SceneCatalog;
use cogzilla_tiler::deps::kernel::ResampleMode;
use cogzilla_tiler::deps::proj::CrsModel;
use cogzilla_tiler::analytics::{
    MosaicSampleOpts, StacSampleOpts, discretize_cog_profile,
    finish_zarr_profile_bands_json, sample_cog_matrix, sample_mosaic_matrix, sample_stac_matrix,
    sample_zarr_points_bands_json,
};
use cogzilla_tiler::point_batch::{
    SampledPointMatrix, normalize_batch_coords, sample_cog_points_at_ifd,
};
use crate::api::parsing::{parse_profile_body, parse_profile_params};
use cogzilla_tiler::profile::{
    DiscretizedProfile, MAX_PROFILE_OUTPUT_SAMPLES, ProfileParams, ProfileSampling,
    discretize_geodesic_profile, discretize_native_profile_zarr, normalize_profile_parts,
    select_cog_profile_ifd,
};
use cogzilla_tiler::deps::zarr::{ArrayMeta, ZarrGeo, ZarrStore};

use crate::engine::{EngineError, TileEngine};

use super::mosaic_render::catalog_query_from_pq;
use super::responses::json_payload_ok as json_ok;
use crate::http::mosaic_render::prepare_mosaic_pq;
use crate::http::query::ParsedQuery;
use crate::http::request_helpers::open_query_urls;
use crate::http::stac_helpers::stac_entry_options;

pub(super) use cogzilla_tiler::analytics::{
    apply_batch_expression, build_points_response_json, build_profile_response_json,
};

pub(super) fn parse_points_body(body_bytes: &[u8]) -> Result<(Vec<[f64; 2]>, Option<CrsModel>), EngineError> {
    crate::api::parsing::parse_points_body(body_bytes, crate::config::Config::global().max_batch_points)
}

type NormalizedPoints = (Vec<[f64; 2]>, Vec<(f64, f64)>);
type NormalizedProfile = (ProfileParams, Vec<Vec<(f64, f64)>>, bool);

fn parse_normalized_points(pq: &ParsedQuery, body_bytes: &[u8]) -> Result<NormalizedPoints, EngineError> {
    let (raw_coords, body_crs) = parse_points_body(body_bytes)?;
    let eff_crs = pq.coord_crs.as_ref().or(body_crs.as_ref());
    let lonlat_pts = normalize_batch_coords(&raw_coords, eff_crs, crate::config::Config::global().max_batch_points)?;
    Ok((raw_coords, lonlat_pts))
}

fn parse_normalized_profile(
    pq: &ParsedQuery,
    raw_query: &str,
    body_bytes: &[u8],
) -> Result<NormalizedProfile, EngineError> {
    let resample_explicit = pq.keys.iter().any(|k| matches!(k.as_str(), "resample" | "resampling"));
    let params = parse_profile_params(raw_query, pq.resample, resample_explicit)?;
    let (raw_parts, is_multi, body_crs) = parse_profile_body(body_bytes)?;
    let norm_parts = normalize_profile_parts(&raw_parts, pq.coord_crs.as_ref().or(body_crs.as_ref()))?;
    Ok((params, norm_parts, is_multi))
}

fn discretize_non_native(
    norm_parts: &[Vec<(f64, f64)>],
    is_multi: bool,
    sampling: &ProfileSampling,
) -> Result<(DiscretizedProfile, Option<f64>), EngineError> {
    let p = discretize_geodesic_profile(norm_parts, is_multi, sampling, MAX_PROFILE_OUTPUT_SAMPLES)?;
    let step = p.avg_step_m();
    Ok((p, Some(step)))
}

/// `POST /cog/points`
pub(super) async fn handle_cog_points(engine: &Arc<TileEngine>, pq: &ParsedQuery, body_bytes: &[u8]) -> Result<(Bytes, &'static str), EngineError> {
    let (raw_coords, lonlat_pts) = parse_normalized_points(pq, body_bytes)?;
    let cogs = open_query_urls(engine, &pq.urls, pq.nodata).await?;
    let matrix = sample_cog_matrix(
        &engine.tiler, cogs, &lonlat_pts, &pq.bidx, pq.expr_raw.as_deref(),
        pq.resample, pq.unscale, None, crate::config::Config::global().max_batch_blocks,
        &pq.ortho_options(), None,
    ).await?;
    json_ok(build_points_response_json(&raw_coords, &matrix))
}

/// `POST /cog/profile`
pub(super) async fn handle_cog_profile(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    raw_query: &str,
    body_bytes: &[u8],
) -> Result<(Bytes, &'static str), EngineError> {
    let (params, norm_parts, is_multi) = parse_normalized_profile(pq, raw_query, body_bytes)?;
    let cogs = open_query_urls(engine, &pq.urls, pq.nodata).await?;
    let (prof, ds_m) = discretize_cog_profile(&engine.tiler, &cogs[0], &norm_parts, is_multi, &params.sampling)?;
    let matrix = sample_cog_matrix(
        &engine.tiler, cogs, &prof.lonlat_pts, &pq.bidx, pq.expr_raw.as_deref(),
        params.resample, pq.unscale, None, crate::config::Config::global().max_batch_blocks,
        &pq.ortho_options(), ds_m,
    ).await?;
    json_ok(build_profile_response_json(&prof, &matrix)?)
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
    let max_blocks = crate::config::Config::global().max_batch_blocks;
    let plan = crate::stac::plan_multi_epoch_stac(items, &pq.asset_entries, &pq.asset_bidx_by_name, pq.expr_raw.as_deref(), &pq.bidx)?;
    let resolved = crate::stac::open_multi_epoch_assets(
        engine,
        items,
        &plan,
        &crate::stac::StacZarrOpenOpts {
            top_variable: pq.zarr_variable.as_deref(),
            top_group: pq.zarr_group.as_deref(),
            top_sel: &pq.zarr_sel,
            decode_times: pq.zarr_decode_times,
            nodata: pq.nodata,
            require_pinned: false,
        },
    ).await?;
    let cogs = match resolved {
        crate::stac::ResolvedAssets::AllCog(cogs) => cogs,
        crate::stac::ResolvedAssets::Mixed(_) => {
            return Err(EngineError::BadRequest("this operation requires COG/GeoTIFF assets; found a Zarr asset".into()));
        }
    };

    let mut set = tokio::task::JoinSet::new();
    for (idx, (cog, sel)) in cogs.iter().zip(&plan.selections).enumerate() {
        let (eng, cog_c, pts, bidx_sel) = (Arc::clone(engine), Arc::clone(cog), Arc::clone(&lonlat_pts), sel.explicit_bidx.clone());
        let unscale = pq.unscale;
        set.spawn(async move {
            let ifd_idx = match ds_m {
                Some(d) if d > 0.0 => select_cog_profile_ifd(&cog_c, &eng.get_or_build_crs(&cog_c)?, d),
                _ => 0,
            };
            let mat = sample_cog_points_at_ifd(&eng.tiler, &cog_c, ifd_idx, &pts, bidx_sel.as_deref(), resample, unscale, None, max_blocks).await?;
            Ok::<_, EngineError>((idx, mat))
        });
    }
    let mut ordered: Vec<Option<SampledPointMatrix>> = vec![None; cogs.len()];
    while let Some(res) = set.join_next().await {
        let (idx, mat) = res.map_err(|e| EngineError::BadRequest(format!("STAC point worker failed: {e}")))??;
        ordered[idx] = Some(mat);
    }

    let poly_assets = cogs.into_iter().map(crate::stac::StacRasterAsset::Cog).collect();
    let (_, _, rewritten_expr, slot_descriptions) = crate::stac::finalize_multi_epoch_expr(items, &plan, poly_assets, pq.expr_raw.as_deref(), pq.asset_as_band)?;
    let n_pts = lonlat_pts.len();
    let (mut stack_rows, mut per_point_valid_epochs, mut total_blocks) = (vec![Vec::new(); n_pts], vec![Vec::new(); n_pts], 0usize);
    for (sel, mat_opt) in plan.selections.iter().zip(ordered) {
        let mat = mat_opt.ok_or_else(|| {
            EngineError::Io(cogzilla_tiler::deps::io::IoError::Fs(std::io::Error::other("selection matrix missing")))
        })?;
        total_blocks += mat.blocks_fetched;
        for (pt_i, row) in mat.rows.iter().enumerate() {
            if row.iter().any(|v| v.is_finite()) && !per_point_valid_epochs[pt_i].contains(&sel.epoch_1based) {
                per_point_valid_epochs[pt_i].push(sel.epoch_1based);
            }
            stack_rows[pt_i].extend_from_slice(row);
        }
    }
    let in_bounds_points = per_point_valid_epochs.iter().filter(|valid| match plan.footprint_mode {
        crate::stac::EpochFootprintMode::Intersection => plan.referenced_epochs.iter().all(|e| valid.contains(e)),
        crate::stac::EpochFootprintMode::Union => !valid.is_empty(),
    }).count();

    let mut matrix = SampledPointMatrix {
        band_names: (1..=slot_descriptions.len()).map(|i| format!("b{i}")).collect(),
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

fn stac_sample_opts<'a>(stac_prefix: &'a str, pq: &'a ParsedQuery, names: &[String]) -> StacSampleOpts<'a> {
    StacSampleOpts {
        stac_prefix, entry_opts: stac_entry_options(pq, names), expr_raw: pq.expr_raw.as_deref(),
        bidx: &pq.bidx, asset_as_band: pq.asset_as_band, unscale: pq.unscale, nodata: None,
        max_batch_blocks: crate::config::Config::global().max_batch_blocks, ortho: pq.ortho_options(),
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
    let (raw_coords, lonlat_pts) = parse_normalized_points(pq, body_bytes)?;
    let items = stac_source.load_epochs(engine).await?;
    let matrix = if items.len() > 1 {
        sample_multi_epoch_stac_matrix(engine, pq, &items, Arc::new(lonlat_pts), pq.resample, None).await?
    } else {
        let item = items
            .into_iter()
            .next()
            .ok_or_else(|| EngineError::BadRequest("missing ?url=".into()))?;
        let (names, cogs, rw) = crate::stac::resolve_stac_assets(engine, &item, &pq.assets, pq.expr_raw.as_deref(), pq.nodata).await?;
        let opts = stac_sample_opts(stac_prefix, pq, &names);
        sample_stac_matrix(&engine.tiler, opts, names, cogs, rw, &lonlat_pts, pq.resample, None).await?
    };
    json_ok(build_points_response_json(&raw_coords, &matrix))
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
    let (params, norm_parts, is_multi) = parse_normalized_profile(pq, raw_query, body_bytes)?;
    let items = stac_source.load_epochs(engine).await?;
    if items.len() > 1 {
        let (prof, ds_m) = match params.sampling {
            ProfileSampling::NativeGrid => {
                let plan = crate::stac::plan_multi_epoch_stac(&items, &pq.asset_entries, &pq.asset_bidx_by_name, pq.expr_raw.as_deref(), &pq.bidx)?;
                let resolved = crate::stac::open_multi_epoch_assets(
                    engine,
                    &items,
                    &plan,
                    &crate::stac::StacZarrOpenOpts {
                        top_variable: pq.zarr_variable.as_deref(),
                        top_group: pq.zarr_group.as_deref(),
                        top_sel: &pq.zarr_sel,
                        decode_times: pq.zarr_decode_times,
                        nodata: pq.nodata,
                        require_pinned: false,
                    },
                ).await?;
                let ref_cog = match &resolved {
                    crate::stac::ResolvedAssets::AllCog(cogs) => cogs.first().cloned(),
                    crate::stac::ResolvedAssets::Mixed(_) => None,
                }.ok_or_else(|| EngineError::NotFound("no matching STAC COG assets resolved for profile".into()))?;
                discretize_cog_profile(&engine.tiler, &ref_cog, &norm_parts, is_multi, &ProfileSampling::NativeGrid)?
            }
            ref sampling => discretize_non_native(&norm_parts, is_multi, sampling)?,
        };
        let matrix = sample_multi_epoch_stac_matrix(engine, pq, &items, Arc::new(prof.lonlat_pts.clone()), params.resample, ds_m).await?;
        return json_ok(build_profile_response_json(&prof, &matrix)?);
    }

    let item = items
        .into_iter()
        .next()
        .ok_or_else(|| EngineError::BadRequest("missing ?url=".into()))?;
    let (names, cogs, rw) = crate::stac::resolve_stac_assets(engine, &item, &pq.assets, pq.expr_raw.as_deref(), pq.nodata).await?;
    let ref_cog = cogs.first().ok_or_else(|| EngineError::NotFound("no matching STAC assets resolved for profile".into()))?;
    let (prof, ds_m) = discretize_cog_profile(&engine.tiler, ref_cog, &norm_parts, is_multi, &params.sampling)?;
    let opts = stac_sample_opts(stac_prefix, pq, &names);
    let matrix = sample_stac_matrix(&engine.tiler, opts, names, cogs, rw, &prof.lonlat_pts, params.resample, ds_m).await?;
    json_ok(build_profile_response_json(&prof, &matrix)?)
}

fn mosaic_sample_opts(pq: &ParsedQuery) -> MosaicSampleOpts<'_> {
    MosaicSampleOpts {
        assets: &pq.assets, bidx: &pq.bidx, expr_raw: pq.expr_raw.as_deref(),
        pixel_selection: pq.pixel_selection, quality_expr: pq.quality_expr.as_deref(),
        coord_crs_3857: pq.coord_crs_3857, unscale: pq.unscale, nodata: pq.nodata,
        max_batch_blocks: crate::config::Config::global().max_batch_blocks, ortho: pq.ortho_options(),
    }
}

/// `POST /mosaicjson/points` and `POST /mosaic/{name}/points`
pub(super) async fn handle_mosaic_catalog_points(
    engine: &Arc<TileEngine>,
    catalog: &dyn SceneCatalog,
    pq: &ParsedQuery,
    body_bytes: &[u8],
) -> Result<(Bytes, &'static str), EngineError> {
    let (raw_coords, lonlat_pts) = parse_normalized_points(pq, body_bytes)?;
    let eff_pq = prepare_mosaic_pq(pq)?;
    let matrix = sample_mosaic_matrix(
        &engine.tiler, mosaic_sample_opts(&eff_pq), catalog,
        |bbox| catalog_query_from_pq(&eff_pq, bbox, None),
        |c, nd| engine.store.with_nodata(c, nd),
        &lonlat_pts, Some(&raw_coords), eff_pq.resample, None,
    ).await?;
    json_ok(build_points_response_json(&raw_coords, &matrix))
}

/// `POST /mosaicjson/profile` and `POST /mosaic/{name}/profile`
pub(super) async fn handle_mosaic_catalog_profile(
    engine: &Arc<TileEngine>,
    catalog: &dyn SceneCatalog,
    pq: &ParsedQuery,
    raw_query: &str,
    body_bytes: &[u8],
) -> Result<(Bytes, &'static str), EngineError> {
    let (params, norm_parts, is_multi) = parse_normalized_profile(pq, raw_query, body_bytes)?;
    let (prof, ds_m) = match params.sampling {
        ProfileSampling::NativeGrid => {
            let (mut mx_min, mut my_min, mut mx_max, mut my_max) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
            let (mut lon_min, mut lat_min, mut lon_max, mut lat_max) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
            for &(lon, lat) in norm_parts.iter().flatten() {
                if lon.is_finite() && lat.is_finite() {
                    lon_min = lon_min.min(lon); lat_min = lat_min.min(lat);
                    lon_max = lon_max.max(lon); lat_max = lat_max.max(lat);
                }
                let (mx, my) = cogzilla_tiler::deps::proj::mercator::lonlat_deg_to_mercator(lon, lat);
                if mx.is_finite() && my.is_finite() {
                    mx_min = mx_min.min(mx); my_min = my_min.min(my);
                    mx_max = mx_max.max(mx); my_max = my_max.max(my);
                }
            }
            let allow_flat_fallback = !catalog.supports_named_assets();
            let first_url = if mx_min.is_finite() {
                let mut q = catalog_query_from_pq(pq, [mx_min, my_min, mx_max, my_max], None);
                if lon_min.is_finite() && lat_min.is_finite() {
                    q.wgs84_bbox = Some([lon_min, lat_min, lon_max, lat_max]);
                }
                catalog.query_scenes_3857_async(&q).await?.into_iter()
                    .find_map(|s| s.resolve_hrefs(&pq.assets, allow_flat_fallback))
                    .and_then(|v| v.into_iter().next())
            } else { None }
            .ok_or_else(|| EngineError::NotFound("profile transect is completely outside mosaic bounds".into()))?;
            let cog = engine.store.open_uri(&first_url).await.map_err(|e| crate::engine::asset_fetch_error(&first_url, e))?;
            discretize_cog_profile(&engine.tiler, &cog, &norm_parts, is_multi, &ProfileSampling::NativeGrid)?
        }
        ref sampling => discretize_non_native(&norm_parts, is_multi, sampling)?,
    };

    let eff_pq = prepare_mosaic_pq(pq)?;
    let matrix = sample_mosaic_matrix(
        &engine.tiler, mosaic_sample_opts(&eff_pq), catalog,
        |bbox| catalog_query_from_pq(&eff_pq, bbox, None),
        |c, nd| engine.store.with_nodata(c, nd),
        &prof.lonlat_pts, None, params.resample, ds_m,
    ).await?;
    json_ok(build_profile_response_json(&prof, &matrix)?)
}

pub(super) struct ZarrSampleSource<'a> {
    pub(super) store: &'a dyn ZarrStore,
    pub(super) array_prefix: &'a str,
    pub(super) meta: &'a ArrayMeta,
    pub(super) x_axis: usize,
    pub(super) y_axis: usize,
    pub(super) geo: &'a ZarrGeo,
    pub(super) bands: &'a [(String, Option<u64>)],
}

/// Shared Zarr batch point sampler invoked from `zarr::stats` (`POST /zarr/points`).
pub(super) async fn handle_zarr_points_from_parts(
    src: &ZarrSampleSource<'_>,
    coord_crs: Option<&CrsModel>,
    resample: ResampleMode,
    unscale: bool,
    nodata: Option<f64>,
    expression: Option<&str>,
    body_bytes: &[u8],
) -> Result<serde_json::Value, EngineError> {
    let cfg = crate::config::Config::global();
    let (raw_coords, body_crs) = parse_points_body(body_bytes)?;
    let eff_crs = coord_crs.or(body_crs.as_ref());
    sample_zarr_points_bands_json(
        src.store, src.array_prefix, src.meta, src.x_axis, src.y_axis, src.geo, src.bands,
        &raw_coords, eff_crs, resample, unscale, nodata, expression,
        cfg.max_batch_points, cfg.max_batch_blocks, EngineError::from,
    ).await
}

/// Discretize Zarr profile params + HTTP body and optionally pick multiscale resolution via `avg_step_m`.
pub(super) fn prepare_zarr_profile(
    params: ProfileParams,
    coord_crs: Option<&CrsModel>,
    base_geo: &ZarrGeo,
    base_w: u32,
    base_h: u32,
    body_bytes: &[u8],
) -> Result<(DiscretizedProfile, ResampleMode, Option<f64>), EngineError> {
    let (raw_parts, is_multi, body_crs) = parse_profile_body(body_bytes)?;
    let eff_crs = coord_crs.or(body_crs.as_ref());
    let norm_parts = normalize_profile_parts(&raw_parts, eff_crs)?;

    match params.sampling {
        ProfileSampling::NativeGrid => {
            let prof = discretize_native_profile_zarr(
                &norm_parts,
                is_multi,
                base_geo,
                base_w,
                base_h,
                MAX_PROFILE_OUTPUT_SAMPLES,
            )?;
            Ok((prof, params.resample, None))
        }
        sampling => {
            let prof = discretize_geodesic_profile(
                &norm_parts,
                is_multi,
                &sampling,
                MAX_PROFILE_OUTPUT_SAMPLES,
            )?;
            let ds_m = prof.avg_step_m();
            Ok((prof, params.resample, Some(ds_m)))
        }
    }
}

/// Complete Zarr profile sampling after `zarr::stats` resolves any multiscale array level.
pub(super) async fn finish_zarr_profile(
    src: &ZarrSampleSource<'_>,
    prof: &DiscretizedProfile,
    resample: ResampleMode,
    unscale: bool,
    nodata: Option<f64>,
    expression: Option<&str>,
) -> Result<serde_json::Value, EngineError> {
    finish_zarr_profile_bands_json(
        src.store, src.array_prefix, src.meta, src.x_axis, src.y_axis, src.geo, src.bands,
        prof, resample, unscale, nodata, expression,
        crate::config::Config::global().max_batch_blocks, EngineError::from,
    ).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use cogzilla_tiler::deps::catalog::catalog::{InMemoryCatalog, SceneEntry, wgs84_bbox_to_3857};
    use cogzilla_tiler::deps::kernel::pixel_selection::Selection;
    use cogzilla_tiler::deps::proj::Affine2D;
    use cogzilla_tiler::deps::raster::SampleType;
    use cogzilla_tiler::deps::tiff::geotiff::{GeoTiffGridSpec, write_geotiff_typed_f64};
    use cogzilla_tiler::deps::zarr::{MemoryStore, ZarrCrs, ZarrGrid};

    use crate::http::query::parse_query;
    use crate::stac::{StacSource, stac_item_from_json};

    static NEXT_TMP_ID: AtomicUsize = AtomicUsize::new(1);

    struct TempFile {
        path: PathBuf,
    }

    impl TempFile {
        fn new_geotiff(bounds: [f64; 4], values: &[f64], bands: usize, w: u32, h: u32) -> Self {
            let id = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "cogzilla_analytics_test_{}_{id}.tif",
                std::process::id()
            ));
            let tif = write_geotiff_typed_f64(
                values,
                bands,
                SampleType::Float32,
                GeoTiffGridSpec::uncompressed(w, h, bounds, 4326, false),
            );
            std::fs::write(&path, tif.as_ref()).unwrap();
            Self { path }
        }

        fn new_json(value: &serde_json::Value) -> Self {
            let id = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "cogzilla_analytics_stac_{}_{id}.json",
                std::process::id()
            ));
            std::fs::write(&path, serde_json::to_vec(value).unwrap()).unwrap();
            Self { path }
        }

        fn url(&self) -> String {
            self.path.to_string_lossy().to_string()
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.path);
        }
    }

    fn stac_item_json(id: &str, red_href: &str, nir_href: &str, datetime: &str) -> serde_json::Value {
        serde_json::json!({
            "type": "Feature",
            "stac_version": "1.0.0",
            "id": id,
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[-10.0, -10.0], [10.0, -10.0], [10.0, 10.0], [-10.0, 10.0], [-10.0, -10.0]]]
            },
            "bbox": [-10.0, -10.0, 10.0, 10.0],
            "properties": { "datetime": datetime },
            "links": [],
            "assets": {
                "red": { "href": red_href, "type": "image/tiff; application=geotiff; profile=cloud-optimized" },
                "nir": { "href": nir_href, "type": "image/tiff; application=geotiff; profile=cloud-optimized" }
            }
        })
    }

    fn build_memory_zarr_fixture() -> (MemoryStore, ArrayMeta, ZarrGeo) {
        let mut store = MemoryStore::new();
        let meta_json = serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [4, 4],
            "data_type": "float32",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4, 4]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "fill_value": "NaN",
            "dimension_names": ["y", "x"],
            "attributes": {}
        });
        let meta_bytes = serde_json::to_vec(&meta_json).unwrap();
        let meta = ArrayMeta::from_v3(&meta_bytes).unwrap();
        store.insert("temp/zarr.json", meta_bytes);

        // 4x4 grid over [-10, -10, 10, 10] with pixel size 5.0 deg; value = row * 10 + col + 1.
        let mut chunk_bytes = Vec::with_capacity(16 * 4);
        for r in 0..4 {
            for c in 0..4 {
                let v = (r * 10 + c + 1) as f32;
                chunk_bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        store.insert("temp/c/0/0", chunk_bytes);

        // North-up affine: x = -10 + col * 5, y = 10 - row * 5.
        let affine = Affine2D { a: 5.0, b: 0.0, c: -10.0, d: 0.0, e: -5.0, f: 10.0 };
        let geo = ZarrGeo {
            crs: ZarrCrs {
                model: CrsModel::Geographic,
                epsg: Some(4326),
                description: "EPSG:4326".to_string(),
            },
            grid: ZarrGrid::Regular(affine),
            width: 4,
            height: 4,
            bounds: [-10.0, -10.0, 10.0, 10.0],
            x_dim: "x".to_string(),
            y_dim: "y".to_string(),
            lon_0_360: false,
            lon_wrap_shift: 0,
        };
        (store, meta, geo)
    }

    #[test]
    fn parse_points_and_normalized_points_handle_crs_and_errors() {
        let pq_default = parse_query(None);
        let mp_body = serde_json::to_vec(&serde_json::json!({
            "type": "MultiPoint",
            "coordinates": [[1.0, 2.0], [3.0, 4.0]]
        }))
        .unwrap();
        let (raw, lonlat) = parse_normalized_points(&pq_default, &mp_body).unwrap();
        assert_eq!(raw, vec![[1.0, 2.0], [3.0, 4.0]]);
        assert_eq!(lonlat, vec![(1.0, 2.0), (3.0, 4.0)]);

        // Explicit coord_crs=EPSG:3857 reprojects coordinates into WGS84 lon/lat.
        let (mx, my) = cogzilla_tiler::deps::proj::mercator::lonlat_deg_to_mercator(2.5, -3.5);
        let pq_3857 = parse_query(Some("coord_crs=EPSG:3857"));
        let merc_body = serde_json::to_vec(&serde_json::json!({
            "type": "MultiPoint",
            "coordinates": [[mx, my]]
        }))
        .unwrap();
        let (raw_m, lonlat_m) = parse_normalized_points(&pq_3857, &merc_body).unwrap();
        assert_eq!(raw_m.len(), 1);
        assert!((lonlat_m[0].0 - 2.5).abs() < 1e-5);
        assert!((lonlat_m[0].1 - (-3.5)).abs() < 1e-5);

        // Malformed JSON and empty body are rejected with BadRequest.
        assert!(matches!(parse_points_body(b"not-json"), Err(EngineError::BadRequest(_))));
        assert!(matches!(parse_points_body(b"{}"), Err(EngineError::BadRequest(_))));
    }

    #[test]
    fn parse_normalized_profile_and_discretize_non_native_cover_resampling_and_multi() {
        let line_body = serde_json::to_vec(&serde_json::json!({
            "type": "LineString",
            "coordinates": [[-5.0, 0.0], [5.0, 0.0]]
        }))
        .unwrap();

        // Explicit resample=bilinear is preserved.
        let q_explicit = "samples=5&resample=bilinear";
        let pq_explicit = parse_query(Some(q_explicit));
        let (params, parts, is_multi) =
            parse_normalized_profile(&pq_explicit, q_explicit, &line_body).unwrap();
        assert_eq!(params.resample, ResampleMode::Bilinear);
        assert!(!is_multi);
        assert_eq!(parts.len(), 1);

        let (prof, step_m) = discretize_non_native(&parts, is_multi, &params.sampling).unwrap();
        assert_eq!(prof.lonlat_pts.len(), 5);
        assert!(step_m.is_some_and(|s| s > 0.0));

        // MultiLineString sets is_multi=true.
        let mline_body = serde_json::to_vec(&serde_json::json!({
            "type": "MultiLineString",
            "coordinates": [[[-5.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [5.0, 0.0]]]
        }))
        .unwrap();
        let pq_multi = parse_query(Some("samples=6&resampling=cubic"));
        let (p_multi, parts_multi, multi_flag) =
            parse_normalized_profile(&pq_multi, "samples=6&resampling=cubic", &mline_body).unwrap();
        assert!(multi_flag);
        assert_eq!(parts_multi.len(), 2);
        assert_eq!(p_multi.resample, ResampleMode::Cubic);

        // Malformed profile body returns BadRequest.
        assert!(matches!(
            parse_normalized_profile(&pq_explicit, q_explicit, b"invalid"),
            Err(EngineError::BadRequest(_))
        ));
    }

    #[test]
    fn stac_and_mosaic_sample_opts_wire_parsed_query_fields() {
        let pq = parse_query(Some(
            "assets=red,nir&bidx=1,2&expression=b2-b1&asset_as_band=true&unscale=true&nodata=-9999&pixel_selection=median&coord_crs=EPSG:3857",
        ));
        let names = vec!["red".to_string(), "nir".to_string()];
        let stac_opts = stac_sample_opts("/stac", &pq, &names);
        assert_eq!(stac_opts.stac_prefix, "/stac");
        assert_eq!(stac_opts.expr_raw, Some("b2-b1"));
        assert_eq!(stac_opts.bidx, &[1, 2]);
        assert!(stac_opts.asset_as_band);
        assert!(stac_opts.unscale);

        let mosaic_opts = mosaic_sample_opts(&pq);
        assert_eq!(mosaic_opts.assets, &["red", "nir"]);
        assert_eq!(mosaic_opts.bidx, &[1, 2]);
        assert_eq!(mosaic_opts.expr_raw, Some("b2-b1"));
        assert_eq!(mosaic_opts.pixel_selection, Selection::Median);
        assert!(mosaic_opts.coord_crs_3857);
        assert!(mosaic_opts.unscale);
        assert_eq!(mosaic_opts.nodata, Some(-9999.0));
    }

    #[tokio::test]
    async fn handle_cog_points_and_profile_sample_synthetic_geotiff_offline() {
        let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
        // 2-band 4x4 Float32 GeoTIFF over [-10, -10, 10, 10]: band1 = 10.0, band2 = 30.0.
        let mut vals = Vec::with_capacity(32);
        vals.extend(std::iter::repeat_n(10.0_f64, 16));
        vals.extend(std::iter::repeat_n(30.0_f64, 16));
        let tif = TempFile::new_geotiff([-10.0, -10.0, 10.0, 10.0], &vals, 2, 4, 4);
        let url = tif.url();

        // 1. Multi-band POST /cog/points with bidx and expression.
        let pts_body = serde_json::to_vec(&serde_json::json!({
            "type": "MultiPoint",
            "coordinates": [[0.0, 0.0], [-5.0, 5.0]]
        }))
        .unwrap();
        let pq_expr = parse_query(Some(&format!("url={url}&expression=b2-b1")));
        let (bytes, ct) = handle_cog_points(&engine, &pq_expr, &pts_body).await.unwrap();
        assert_eq!(ct, "application/json");
        let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        let rows = json["values"].as_array().unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0][0].as_f64(), Some(20.0));
        assert_eq!(rows[1][0].as_f64(), Some(20.0));

        // 2. POST /cog/points with coord_crs=EPSG:3857 echoes raw coords and samples correctly.
        let (mx, my) = cogzilla_tiler::deps::proj::mercator::lonlat_deg_to_mercator(0.0, 0.0);
        let merc_body = serde_json::to_vec(&serde_json::json!({
            "type": "MultiPoint",
            "coordinates": [[mx, my]]
        }))
        .unwrap();
        let pq_3857 = parse_query(Some(&format!("url={url}&bidx=2&coord_crs=EPSG:3857")));
        let (bytes_m, _) = handle_cog_points(&engine, &pq_3857, &merc_body).await.unwrap();
        let json_m: serde_json::Value = serde_json::from_slice(&bytes_m).unwrap();
        assert_eq!(json_m["values"][0][0].as_f64(), Some(30.0));

        // 3. POST /cog/profile with explicit samples=4 and NativeGrid.
        let line_body = serde_json::to_vec(&serde_json::json!({
            "type": "LineString",
            "coordinates": [[-5.0, 0.0], [5.0, 0.0]]
        }))
        .unwrap();
        let q_samples = format!("url={url}&bidx=1&samples=4&resample=bilinear");
        let pq_samples = parse_query(Some(&q_samples));
        let (prof_bytes, prof_ct) =
            handle_cog_profile(&engine, &pq_samples, &q_samples, &line_body).await.unwrap();
        assert_eq!(prof_ct, "application/json");
        let prof_json: serde_json::Value = serde_json::from_slice(&prof_bytes).unwrap();
        assert_eq!(prof_json["values"].as_array().map(Vec::len), Some(4));
        assert_eq!(prof_json["values"][0][0].as_f64(), Some(10.0));

        let q_native = format!("url={url}&bidx=2&mode=native");
        let pq_native = parse_query(Some(&q_native));
        let (nat_bytes, _) =
            handle_cog_profile(&engine, &pq_native, &q_native, &line_body).await.unwrap();
        let nat_json: serde_json::Value = serde_json::from_slice(&nat_bytes).unwrap();
        assert!(nat_json["values"].as_array().is_some_and(|v| !v.is_empty()));
        assert_eq!(nat_json["values"][0][0].as_f64(), Some(30.0));

        // 4. Validation error on missing ?url= and malformed body.
        let pq_no_url = parse_query(None);
        assert!(handle_cog_points(&engine, &pq_no_url, &pts_body).await.is_err());
        assert!(matches!(
            handle_cog_points(&engine, &pq_expr, b"not-json").await,
            Err(EngineError::BadRequest(_))
        ));
    }

    #[tokio::test]
    async fn handle_stac_points_and_profile_cover_single_and_multi_epoch() {
        let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
        let red_e1 = TempFile::new_geotiff([-10.0, -10.0, 10.0, 10.0], &[10.0; 16], 1, 4, 4);
        let nir_e1 = TempFile::new_geotiff([-10.0, -10.0, 10.0, 10.0], &[30.0; 16], 1, 4, 4);
        let red_e2 = TempFile::new_geotiff([-10.0, -10.0, 10.0, 10.0], &[25.0; 16], 1, 4, 4);
        let nir_e2 = TempFile::new_geotiff([-10.0, -10.0, 10.0, 10.0], &[55.0; 16], 1, 4, 4);

        let pts_body = serde_json::to_vec(&serde_json::json!({
            "type": "MultiPoint",
            "coordinates": [[0.0, 0.0]]
        }))
        .unwrap();
        let line_body = serde_json::to_vec(&serde_json::json!({
            "type": "LineString",
            "coordinates": [[-5.0, 0.0], [5.0, 0.0]]
        }))
        .unwrap();

        // Empty StacSource::Urls returns error.
        let pq_empty = parse_query(Some("assets=red"));
        assert!(handle_stac_points(&engine, StacSource::Urls(vec![]), "/stac", &pq_empty, &pts_body).await.is_err());

        // Single-epoch in-memory STAC item with NDVI expression.
        let item1_val = stac_item_json("epoch-1", &red_e1.url(), &nir_e1.url(), "2024-06-01T00:00:00Z");
        let item1 = Arc::new(stac_item_from_json(&item1_val, "local://epoch-1.json"));
        let pq_ndvi = parse_query(Some("assets=red,nir&expression=(nir-red)/(nir%2Bred)"));
        let (bytes, ct) = handle_stac_points(
            &engine,
            StacSource::Item(Arc::clone(&item1)),
            "/stac",
            &pq_ndvi,
            &pts_body,
        )
        .await
        .unwrap();
        assert_eq!(ct, "application/json");
        let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert!((json["values"][0][0].as_f64().unwrap() - 0.5).abs() < 1e-5);

        // Single-epoch STAC profile.
        let q_stac_prof = "assets=red&samples=4";
        let pq_stac_prof = parse_query(Some(q_stac_prof));
        let (sp_bytes, _) = handle_stac_profile(
            &engine,
            StacSource::Item(item1),
            "/stac",
            &pq_stac_prof,
            q_stac_prof,
            &line_body,
        )
        .await
        .unwrap();
        let sp_json: serde_json::Value = serde_json::from_slice(&sp_bytes).unwrap();
        assert_eq!(sp_json["values"].as_array().map(Vec::len), Some(4));
        assert_eq!(sp_json["values"][0][0].as_f64(), Some(10.0));

        // Multi-epoch STAC via two local JSON item files: points + non-native & native profiles.
        let item1_file = TempFile::new_json(&item1_val);
        let item2_val = stac_item_json("epoch-2", &red_e2.url(), &nir_e2.url(), "2024-07-01T00:00:00Z");
        let item2_file = TempFile::new_json(&item2_val);
        let multi_urls = vec![item1_file.url(), item2_file.url()];

        // Unqualified multi-epoch expression is rejected with BadRequest.
        let pq_me_unqual = parse_query(Some("assets=red&expression=b2-b1"));
        assert!(matches!(
            handle_stac_points(&engine, StacSource::Urls(multi_urls.clone()), "/stac", &pq_me_unqual, &pts_body).await,
            Err(EngineError::BadRequest(ref m)) if m.contains("epoch prefix")
        ));

        // Epoch-qualified multi-epoch expression succeeds and computes epoch2 - epoch1 = 25 - 10 = 15.
        let pq_me = parse_query(Some("assets=red&expression=t2_b1-t1_b1"));
        let (me_bytes, _) = handle_stac_points(
            &engine,
            StacSource::Urls(multi_urls.clone()),
            "/stac",
            &pq_me,
            &pts_body,
        )
        .await
        .unwrap();
        let me_json: serde_json::Value = serde_json::from_slice(&me_bytes).unwrap();
        assert_eq!(me_json["values"][0][0].as_f64(), Some(15.0));

        // Multi-epoch non-native profile (samples=4).
        let q_me_samples = "assets=red&samples=4";
        let pq_me_samples = parse_query(Some(q_me_samples));
        let (mep_bytes, _) = handle_stac_profile(
            &engine,
            StacSource::Urls(multi_urls.clone()),
            "/stac",
            &pq_me_samples,
            q_me_samples,
            &line_body,
        )
        .await
        .unwrap();
        let mep_json: serde_json::Value = serde_json::from_slice(&mep_bytes).unwrap();
        assert_eq!(mep_json["values"].as_array().map(Vec::len), Some(4));
        assert_eq!(mep_json["values"][0][0].as_f64(), Some(10.0));
        assert_eq!(mep_json["values"][0][1].as_f64(), Some(25.0));

        // Multi-epoch NativeGrid profile.
        let q_me_native = "assets=red&mode=native";
        let pq_me_native = parse_query(Some(q_me_native));
        let (men_bytes, _) = handle_stac_profile(
            &engine,
            StacSource::Urls(multi_urls),
            "/stac",
            &pq_me_native,
            q_me_native,
            &line_body,
        )
        .await
        .unwrap();
        let men_json: serde_json::Value = serde_json::from_slice(&men_bytes).unwrap();
        assert!(men_json["values"].as_array().is_some_and(|v| !v.is_empty()));
        assert_eq!(men_json["values"][0][0].as_f64(), Some(10.0));
        assert_eq!(men_json["values"][0][1].as_f64(), Some(25.0));
    }

    #[tokio::test]
    async fn handle_mosaic_catalog_points_and_profile_cover_in_and_out_of_bounds() {
        let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
        let tif = TempFile::new_geotiff([-10.0, -10.0, 10.0, 10.0], &[42.0; 16], 1, 4, 4);
        let catalog = InMemoryCatalog::new(vec![SceneEntry {
            uri: tif.url(),
            bbox_3857: wgs84_bbox_to_3857([-10.0, -10.0, 10.0, 10.0]),
            priority: 1,
        }]);

        let pts_body = serde_json::to_vec(&serde_json::json!({
            "type": "MultiPoint",
            "coordinates": [[0.0, 0.0]]
        }))
        .unwrap();
        let pq = parse_query(None);
        let (bytes, ct) = handle_mosaic_catalog_points(&engine, &catalog, &pq, &pts_body).await.unwrap();
        assert_eq!(ct, "application/json");
        let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(json["values"][0][0].as_f64(), Some(42.0));

        // Non-native profile (samples=4).
        let line_in = serde_json::to_vec(&serde_json::json!({
            "type": "LineString",
            "coordinates": [[-5.0, 0.0], [5.0, 0.0]]
        }))
        .unwrap();
        let pq_samples = parse_query(Some("samples=4"));
        let (p_bytes, _) = handle_mosaic_catalog_profile(
            &engine,
            &catalog,
            &pq_samples,
            "samples=4",
            &line_in,
        )
        .await
        .unwrap();
        let p_json: serde_json::Value = serde_json::from_slice(&p_bytes).unwrap();
        assert_eq!(p_json["values"].as_array().map(Vec::len), Some(4));
        assert_eq!(p_json["values"][0][0].as_f64(), Some(42.0));

        // NativeGrid profile inside mosaic bounds.
        let pq_native = parse_query(Some("mode=native"));
        let (nat_bytes, _) = handle_mosaic_catalog_profile(&engine, &catalog, &pq_native, "mode=native", &line_in)
            .await
            .unwrap();
        let nat_json: serde_json::Value = serde_json::from_slice(&nat_bytes).unwrap();
        assert!(nat_json["values"].as_array().is_some_and(|v| !v.is_empty()));
        assert_eq!(nat_json["values"][0][0].as_f64(), Some(42.0));

        // NativeGrid profile outside mosaic bounds returns NotFound.
        let line_out = serde_json::to_vec(&serde_json::json!({
            "type": "LineString",
            "coordinates": [[50.0, 50.0], [55.0, 55.0]]
        }))
        .unwrap();
        let err = handle_mosaic_catalog_profile(&engine, &catalog, &pq_native, "mode=native", &line_out)
            .await
            .unwrap_err();
        assert!(
            matches!(err, EngineError::NotFound(ref msg) if msg.contains("completely outside mosaic bounds")),
            "expected NotFound outside mosaic bounds, got {err:?}"
        );

        // Empty catalog also hits the mosaic-bounds NotFound branch directly.
        let empty_catalog = InMemoryCatalog::new(vec![]);
        let empty_err = handle_mosaic_catalog_profile(&engine, &empty_catalog, &pq_native, "mode=native", &line_in)
            .await
            .unwrap_err();
        assert!(
            matches!(empty_err, EngineError::NotFound(ref msg) if msg.contains("completely outside mosaic bounds")),
            "expected NotFound outside mosaic bounds, got {empty_err:?}"
        );
    }

    #[tokio::test]
    async fn zarr_points_and_profile_helpers_sample_memory_store_end_to_end() {
        let (store, meta, geo) = build_memory_zarr_fixture();
        let bands = vec![("temp".to_string(), None)];
        let src = ZarrSampleSource {
            store: &store,
            array_prefix: "temp",
            meta: &meta,
            x_axis: 1,
            y_axis: 0,
            geo: &geo,
            bands: &bands,
        };

        // Top-left pixel center is (-7.5, 7.5) -> row=0, col=0 -> value = 1.0.
        // Second row, third col center is (2.5, 2.5) -> row=1, col=2 -> value = 13.0.
        let pts_body = serde_json::to_vec(&serde_json::json!({
            "type": "MultiPoint",
            "coordinates": [[-7.5, 7.5], [2.5, 2.5]]
        }))
        .unwrap();
        let doc = handle_zarr_points_from_parts(
            &src,
            None,
            ResampleMode::Nearest,
            false,
            None,
            Some("b1*2"),
            &pts_body,
        )
        .await
        .unwrap();
        assert_eq!(doc["values"][0][0].as_f64(), Some(2.0));
        assert_eq!(doc["values"][1][0].as_f64(), Some(26.0));

        // Invalid body fails before store access.
        assert!(matches!(
            handle_zarr_points_from_parts(&src, None, ResampleMode::Nearest, false, None, None, b"bad").await,
            Err(EngineError::BadRequest(_))
        ));

        // prepare_zarr_profile + finish_zarr_profile: both NativeGrid and Count(4).
        let line_body = serde_json::to_vec(&serde_json::json!({
            "type": "LineString",
            "coordinates": [[-7.5, 7.5], [7.5, 7.5]]
        }))
        .unwrap();
        let (prof_native, rs_native, ds_native) = prepare_zarr_profile(
            ProfileParams { sampling: ProfileSampling::NativeGrid, resample: ResampleMode::Nearest },
            None,
            &geo,
            4,
            4,
            &line_body,
        )
        .unwrap();
        assert_eq!(rs_native, ResampleMode::Nearest);
        assert!(ds_native.is_none());
        let res_native =
            finish_zarr_profile(&src, &prof_native, rs_native, false, None, None).await.unwrap();
        assert!(res_native["values"].as_array().is_some_and(|v| !v.is_empty()));

        let (prof_geo, rs_geo, ds_geo) = prepare_zarr_profile(
            ProfileParams { sampling: ProfileSampling::FixedSamples(4), resample: ResampleMode::Nearest },
            None,
            &geo,
            4,
            4,
            &line_body,
        )
        .unwrap();
        assert!(ds_geo.is_some_and(|d| d > 0.0));
        let res_geo = finish_zarr_profile(&src, &prof_geo, rs_geo, false, None, None).await.unwrap();
        assert_eq!(res_geo["values"].as_array().map(Vec::len), Some(4));
        assert_eq!(res_geo["values"][0][0].as_f64(), Some(1.0));
    }
}
