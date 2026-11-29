//! Zarr `/zarr/statistics` (GET/POST) and `/zarr/feature` (POST) handlers.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use bytes::Bytes;
use cogzilla_kernel::ResampleMode;
use cogzilla_proj::CrsModel;
use cogzilla_zarr::{
    ArrayMeta, ArrangedDims, SelectedVariable, ZarrCaps, ZarrError, ZarrGeo, resolve_geo,
    select_variable,
};
use http_body_util::Full;
use hyper::header::{ACCESS_CONTROL_ALLOW_ORIGIN, CONTENT_TYPE, HeaderValue};
use hyper::{Method, Response, StatusCode};
use serde_json::{Value, json};

use crate::engine::{EngineError, TileEngine};
use crate::stats::{
    HistDtype, PolygonMask, compute_f32_band_stats, compute_f32_band_stats_with_engine,
    compute_f64_band_stats, gpu_band_stats_to_json,
};
use crate::zonal::{
    COV_EPS, PIXEL_SET_EPS, PixelAreaModel, ZonalGeomKind, compute_weighted_band_stats_with_geom,
    compute_weighted_f64_band_stats_with_geom, densify_ring_lonlat_to_pixel, polygon_total_area_px,
    rasterize_exact_coverage, try_gpu_weighted_polygon_bands,
};

use super::{
    ServerZarrStore, ZarrBandSelection, ZarrQuery, configure_band_source, make_zarr_slab_key,
    open_store_and_hierarchy, parse_output_format, read_zarr_window_for_query,
    render_zarr_coords_to_bytes, resolve_zarr_selection, zarr_err_to_engine_err,
};

#[derive(Clone)]
struct OwnedSelectedVariable {
    name: String,
    store_prefix: String,
    meta: ArrayMeta,
    dims: ArrangedDims,
    valid_min: Option<f64>,
    valid_max: Option<f64>,
}

impl OwnedSelectedVariable {
    fn from_selected(v: &SelectedVariable<'_>) -> Self {
        Self {
            name: v.name.clone(),
            store_prefix: v.store_prefix.clone(),
            meta: v.meta.clone(),
            dims: v.dims.clone(),
            valid_min: v.valid_min,
            valid_max: v.valid_max,
        }
    }

    fn as_selected(&self) -> SelectedVariable<'_> {
        SelectedVariable {
            name: self.name.clone(),
            store_prefix: self.store_prefix.clone(),
            meta: &self.meta,
            dims: self.dims.clone(),
            valid_min: self.valid_min,
            valid_max: self.valid_max,
        }
    }
}

pub(super) fn resolve_eff_group(hierarchy: &cogzilla_zarr::ZarrHierarchy, q: &ZarrQuery) -> Option<String> {
    if q.group.is_none()
        && let Ok(root_g) = hierarchy.group(None)
        && let Ok(Some(pyr)) =
            cogzilla_zarr::MultiscalePyramid::discover(hierarchy, &root_g, q.variable.as_deref())
    {
        Some(pyr.levels[0].group_path.clone())
    } else {
        q.group.clone()
    }
}

pub(super) async fn handle_statistics(
    engine: &Arc<TileEngine>,
    method: &Method,
    q: &ZarrQuery,
    accept_hdr: Option<&str>,
    body_bytes: Bytes,
) -> Result<super::super::Resp, EngineError> {
    let ndjson = super::super::statistics::wants_ndjson(accept_hdr, q.format.as_deref());
    super::super::statistics::reject_zones_url_with_body(q.zones_url.as_deref(), &body_bytes)?;

    let (store, hierarchy, validator) = open_store_and_hierarchy(&engine.store, q)
        .await
        .map_err(zarr_err_to_engine_err)?;
    let eff_group = resolve_eff_group(&hierarchy, q);
    let sel_var = select_variable(&hierarchy, eff_group.as_deref(), q.variable.as_deref())
        .map_err(zarr_err_to_engine_err)?;
    let group = hierarchy
        .group(eff_group.as_deref())
        .map_err(zarr_err_to_engine_err)?;
    let selection = Arc::new(
        resolve_zarr_selection(&store, &hierarchy, &group, &sel_var, q)
            .await
            .map_err(zarr_err_to_engine_err)?,
    );
    let _opts = q
        .stats_opts
        .as_ref()
        .map_err(|detail| EngineError::BadRequest(detail.clone()))?;

    let ifd_w = sel_var.meta.shape[sel_var.dims.x_axis] as u32;
    let ifd_h = sel_var.meta.shape[sel_var.dims.y_axis] as u32;

    if let Some(zones_url) = q.zones_url.as_deref() {
        let geo = resolve_geo(&store, &group, sel_var.meta)
            .await
            .map_err(zarr_err_to_engine_err)?;
        let ds_bounds = super::metadata::wgs84_bounds_for_geo(&geo, ifd_w, ifd_h);
        let coord_crs_model = match q.coord_crs {
            Some(code) => Some(CrsModel::from_epsg(code).map_err(|e| {
                EngineError::BadRequest(format!("unsupported coord_crs EPSG:{code}: {e}"))
            })?),
            None => None,
        };
        let store = Arc::new(store);
        let owned_var = Arc::new(OwnedSelectedVariable::from_selected(&sel_var));
        let sel_c = Arc::clone(&selection);
        let q_owned = q.clone();
        let engine_c = Arc::clone(engine);
        return super::super::statistics::execute_zones_statistics(
            engine,
            zones_url,
            q.id_field.as_deref(),
            q.columns.as_deref(),
            q.return_geometry,
            coord_crs_model.as_ref(),
            Some(ds_bounds),
            q.bbox_param,
            q.bbox_crs.as_ref().map(|(c, _)| c),
            ndjson,
            move |mask, _| {
                let engine_i = Arc::clone(&engine_c);
                let store_c = Arc::clone(&store);
                let var_c = Arc::clone(&owned_var);
                let geo_c = geo.clone();
                let sel_i = Arc::clone(&sel_c);
                let q_c = q_owned.clone();
                async move {
                    let sv = var_c.as_selected();
                    let st = compute_zarr_mask_stats(
                        &engine_i,
                        &store_c,
                        &sv,
                        &geo_c,
                        &sel_i,
                        &mask,
                        &q_c,
                        true,
                        engine_i.gpu.as_deref().and_then(|g| g.temporal_cube_gpu()),
                    )
                    .await
                    .map_err(zarr_err_to_engine_err)?;
                    Ok((st, Vec::new()))
                }
            },
        )
        .await;
    }

    if *method == Method::GET || body_bytes.is_empty() {
        let caps = ZarrCaps::from_env();
        let wb = read_zarr_window_for_query(
            &store,
            &sel_var,
            &selection,
            0,
            0,
            ifd_w,
            ifd_h,
            16,
            &caps,
            q,
            engine.gpu.as_deref().and_then(|g| g.temporal_cube_gpu()),
        )
        .await
        .map_err(zarr_err_to_engine_err)?;
        let refs = wb.block_refs();
        let src = configure_band_source(&wb, &refs, sel_var.meta.dtype, q, &selection);

        let opts = q.stats_opts.as_ref().unwrap();
        let is_wide_f64 = sel_var.meta.dtype.needs_f64() && !selection.is_temporal();
        let b1 = if is_wide_f64 {
            let mut pixels = Vec::with_capacity((ifd_w as usize) * (ifd_h as usize));
            for r in 0..ifd_h as i32 {
                for c in 0..ifd_w as i32 {
                    pixels.push(src.sample_f64_checked(c, r));
                }
            }
            compute_f64_band_stats(&pixels, &sel_var.name, opts)
        } else {
            let gpu_b1 = if !opts.categorical
                && opts.histogram_edges.is_none()
                && let Some(ref gpu) = engine.gpu
                && ifd_w > 0
                && ifd_h > 0
            {
                let u_cols: Vec<f32> = (0..ifd_w).map(|c| c as f32).collect();
                let v_rows: Vec<f32> = (0..ifd_h).map(|r| r as f32).collect();
                let coords = crate::gpu_backend::BboxCoordSource::Separable {
                    u: &u_cols,
                    v: &v_rows,
                };
                let store_url = q.url.as_deref().unwrap_or("");
                let cache_key = make_zarr_slab_key(
                    store_url,
                    &validator,
                    &sel_var.store_prefix,
                    &selection,
                    false,
                    &src,
                );
                let hist_bins = opts.histogram_bins.clamp(1, 1000);
                gpu.try_render_bbox(
                    coords,
                    &crate::gpu_backend::GpuBboxBands::Single {
                        cache_key,
                        src: &src,
                    },
                    &crate::gpu_backend::GpuBboxOutput::Stats {
                        resample: ResampleMode::Nearest,
                        num_bins: hist_bins,
                        hist_range: opts.histogram_range,
                        percentiles: &opts.percentiles,
                    },
                )
                .and_then(crate::gpu_backend::GpuBboxResult::into_stats)
                .map(|gs| {
                    engine.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                    let dtype = if selection.is_temporal() {
                        HistDtype::Float64
                    } else {
                        HistDtype::for_sample_type(
                            sel_var.meta.dtype,
                            q.unscale && src.scale_offset.is_some(),
                        )
                    };
                    let total_pixels = (ifd_w as usize) * (ifd_h as usize);
                    gpu_band_stats_to_json(&gs, total_pixels, &sel_var.name, opts, dtype, None)
                })
            } else {
                None
            };
            if let Some(val) = gpu_b1 {
                val
            } else {
                let mut pixels = Vec::with_capacity((ifd_w as usize) * (ifd_h as usize));
                for r in 0..ifd_h as i32 {
                    for c in 0..ifd_w as i32 {
                        pixels.push(src.sample_checked(c, r));
                    }
                }
                compute_f32_band_stats_with_engine(engine, &pixels, &sel_var.name, opts)
            }
        };
        return Ok(super::super::plain_resp(
            StatusCode::OK,
            Bytes::from(json!({ "b1": b1 }).to_string()),
            "application/json",
        ));
    }

    let geo = resolve_geo(&store, &group, sel_var.meta)
        .await
        .map_err(zarr_err_to_engine_err)?;
    let mut geojson: Value = serde_json::from_slice(&body_bytes)
        .map_err(|e| EngineError::BadRequest(format!("invalid GeoJSON: {e}")))?;
    let coord_crs_model = match q.coord_crs {
        Some(code) => Some(CrsModel::from_epsg(code).map_err(|e| {
            EngineError::BadRequest(format!("unsupported coord_crs EPSG:{code}: {e}"))
        })?),
        None => None,
    };

    if geojson.get("type").and_then(Value::as_str) == Some("FeatureCollection") {
        let store = Arc::new(store);
        let owned_var = Arc::new(OwnedSelectedVariable::from_selected(&sel_var));
        let sel_c = Arc::clone(&selection);
        let q_owned = q.clone();
        let engine_c = Arc::clone(engine);
        super::super::run_feature_collection_stats(
            &mut geojson,
            coord_crs_model.as_ref(),
            move |mask, _| {
                let engine_i = Arc::clone(&engine_c);
                let store_c = Arc::clone(&store);
                let var_c = Arc::clone(&owned_var);
                let geo_c = geo.clone();
                let sel_i = Arc::clone(&sel_c);
                let q_c = q_owned.clone();
                async move {
                    let sv = var_c.as_selected();
                    let st = compute_zarr_mask_stats(
                        &engine_i,
                        &store_c,
                        &sv,
                        &geo_c,
                        &sel_i,
                        &mask,
                        &q_c,
                        true,
                        engine_i.gpu.as_deref().and_then(|g| g.temporal_cube_gpu()),
                    )
                    .await
                    .map_err(zarr_err_to_engine_err)?;
                    Ok((st, ()))
                }
            },
        )
        .await?;
        return Ok(super::super::statistics::format_statistics_response(
            geojson,
            q.return_geometry,
            ndjson,
            None,
        ));
    }

    let (mask, _bbox) = PolygonMask::from_geojson_in_crs(&geojson, coord_crs_model.as_ref())?;
    let stats = compute_zarr_mask_stats(
        engine,
        &store,
        &sel_var,
        &geo,
        &selection,
        &mask,
        q,
        false,
        engine.gpu.as_deref().and_then(|g| g.temporal_cube_gpu()),
    )
    .await
    .map_err(zarr_err_to_engine_err)?;

    let out = if geojson.get("type").and_then(Value::as_str) == Some("Feature") {
        if !geojson.get("properties").is_some_and(Value::is_object) {
            geojson["properties"] = json!({});
        }
        geojson["properties"]["statistics"] = stats;
        geojson
    } else {
        json!({
            "type": "Feature",
            "geometry": geojson,
            "properties": { "statistics": stats },
        })
    };
    Ok(super::super::statistics::format_statistics_response(
        out,
        q.return_geometry,
        ndjson,
        None,
    ))
}

pub(super) async fn handle_post_points(
    io: &Arc<cogzilla_io::CogStore>,
    q: &ZarrQuery,
    body: Bytes,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let (store, hierarchy, _validator) = open_store_and_hierarchy(io, q).await?;
    let eff_group = resolve_eff_group(&hierarchy, q);
    let sel_var = select_variable(&hierarchy, eff_group.as_deref(), q.variable.as_deref())?;
    let group = hierarchy.group(eff_group.as_deref())?;
    let geo = resolve_geo(&store, &group, sel_var.meta).await?;
    let band_idx = match resolve_zarr_selection(&store, &hierarchy, &group, &sel_var, q).await? {
        sel @ ZarrBandSelection::Single(_) => sel.single_band_idx(),
        ZarrBandSelection::Temporal(_) => {
            return Err(ZarrError::InvalidSelection {
                detail: "temporal reducers are not supported on POST /zarr/points".into(),
            });
        }
    };
    let coord_crs_model = match q.coord_crs {
        Some(code) => Some(CrsModel::from_epsg(code).map_err(|e| ZarrError::UnsupportedCrs {
            crs: format!("EPSG:{code}"),
            detail: e.to_string(),
        })?),
        None => None,
    };
    let doc = super::super::analytics::handle_zarr_points_from_parts(
        &store,
        &sel_var.store_prefix,
        sel_var.meta,
        sel_var.dims.x_axis,
        sel_var.dims.y_axis,
        &geo,
        band_idx,
        coord_crs_model.as_ref(),
        q.resample,
        q.unscale,
        q.nodata,
        q.expression.as_deref(),
        &body,
    )
    .await
    .map_err(|e| match e {
        crate::engine::EngineError::NotFound(k) => ZarrError::NotFound { key: k },
        other => ZarrError::InvalidSelection {
            detail: other.to_string(),
        },
    })?;
    Ok(super::json_ok(&doc, "application/json"))
}

pub(super) async fn handle_post_profile(
    io: &Arc<cogzilla_io::CogStore>,
    q: &ZarrQuery,
    raw_query: &str,
    body: Bytes,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let (store, hierarchy, _validator) = open_store_and_hierarchy(io, q).await?;
    let eff_group = resolve_eff_group(&hierarchy, q);
    let sel_var = select_variable(&hierarchy, eff_group.as_deref(), q.variable.as_deref())?;
    let group = hierarchy.group(eff_group.as_deref())?;
    let geo = resolve_geo(&store, &group, sel_var.meta).await?;
    let band_idx = match resolve_zarr_selection(&store, &hierarchy, &group, &sel_var, q).await? {
        sel @ ZarrBandSelection::Single(_) => sel.single_band_idx(),
        ZarrBandSelection::Temporal(_) => {
            return Err(ZarrError::InvalidSelection {
                detail: "temporal reducers are not supported on POST /zarr/profile".into(),
            });
        }
    };
    let coord_crs_model = match q.coord_crs {
        Some(code) => Some(CrsModel::from_epsg(code).map_err(|e| ZarrError::UnsupportedCrs {
            crs: format!("EPSG:{code}"),
            detail: e.to_string(),
        })?),
        None => None,
    };
    let base_w = sel_var.meta.shape[sel_var.dims.x_axis].min(u32::MAX as u64) as u32;
    let base_h = sel_var.meta.shape[sel_var.dims.y_axis].min(u32::MAX as u64) as u32;

    let map_engine_err = |e: crate::engine::EngineError| match e {
        crate::engine::EngineError::NotFound(k) => ZarrError::NotFound { key: k },
        other => ZarrError::InvalidSelection {
            detail: other.to_string(),
        },
    };

    let (prof, resample, ds_m) = super::super::analytics::prepare_zarr_profile(
        raw_query,
        q.resample,
        q.resample_explicit,
        coord_crs_model.as_ref(),
        &geo,
        base_w,
        base_h,
        &body,
    )
    .map_err(map_engine_err)?;

    let mut eff_prefix = sel_var.store_prefix.clone();
    let mut eff_meta = sel_var.meta;
    let mut eff_x_axis = sel_var.dims.x_axis;
    let mut eff_y_axis = sel_var.dims.y_axis;
    let mut eff_geo = geo;
    let mut eff_band = band_idx;

    if let Some(d) = ds_m
        && d > 0.0
        && let Some(lvl) = crate::stats::profile::select_zarr_profile_level(
            &hierarchy,
            q.group.as_deref(),
            Some(&sel_var.name),
            &sel_var.store_prefix,
            &eff_geo,
            base_w,
            base_h,
            d,
        )
        && let Ok(lvl_var) =
            select_variable(&hierarchy, Some(&lvl.group_path), Some(&lvl.variable))
        && let Ok(lvl_group) = hierarchy.group(Some(&lvl.group_path))
        && let Ok(lvl_geo) = resolve_geo(&store, &lvl_group, lvl_var.meta).await
    {
        eff_prefix = lvl_var.store_prefix.clone();
        eff_meta = lvl_var.meta;
        eff_x_axis = lvl_var.dims.x_axis;
        eff_y_axis = lvl_var.dims.y_axis;
        eff_geo = lvl_geo;
        if let Ok(sel @ ZarrBandSelection::Single(_)) =
            resolve_zarr_selection(&store, &hierarchy, &lvl_group, &lvl_var, q).await
        {
            eff_band = sel.single_band_idx();
        }
    }

    let doc = super::super::analytics::finish_zarr_profile(
        &store,
        &eff_prefix,
        eff_meta,
        eff_x_axis,
        eff_y_axis,
        &eff_geo,
        eff_band,
        &prof,
        resample,
        q.unscale,
        q.nodata,
        q.expression.as_deref(),
    )
    .await
    .map_err(map_engine_err)?;

    Ok(super::json_ok(&doc, "application/json"))
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn compute_zarr_mask_stats_for_asset(
    engine: &TileEngine,
    store: &ServerZarrStore,
    store_prefix: &str,
    var_name: &str,
    meta: &ArrayMeta,
    dims: &ArrangedDims,
    geo: &ZarrGeo,
    pinned: &[(usize, u64)],
    mask: &PolygonMask,
    area_weighted: bool,
    unscale: bool,
    nodata: Option<f32>,
    opts: &crate::stats::StatsOptions,
) -> Result<Value, ZarrError> {
    let sel_var = SelectedVariable {
        name: var_name.to_string(),
        store_prefix: store_prefix.to_string(),
        meta,
        dims: dims.clone(),
        valid_min: None,
        valid_max: None,
    };
    let selection = ZarrBandSelection::Single(pinned.to_vec());
    let mut q = ZarrQuery::from_parts(super::super::query::parse_query(None), Default::default());
    q.area_weighted = area_weighted;
    q.unscale = unscale;
    q.nodata = nodata;
    q.stats_opts = Ok(opts.clone());
    compute_zarr_mask_stats(
        engine,
        store,
        &sel_var,
        geo,
        &selection,
        mask,
        &q,
        false,
        engine.gpu.as_deref().and_then(|g| g.temporal_cube_gpu()),
    )
    .await
}

#[derive(Clone, Copy)]
pub(super) struct ZoneChunkPixel {
    pub(super) lx: usize,
    pub(super) ly: usize,
    pub(super) cov: f64,
    pub(super) weight: f64,
    pub(super) area_m2: f64,
    pub(super) in_pixel_set: bool,
}

pub(super) struct ZoneChunkSlot {
    pub(super) tx: u32,
    pub(super) ty: u32,
    pub(super) pixels: Vec<ZoneChunkPixel>,
    pub(super) all_count: usize,
    pub(super) in_set_count: usize,
}

/// Pre-rasterized exact analytical coverage & ellipsoidal area model for a Zarr zonal query,
/// shared between single-slice `POST /zarr/statistics` and chunk-amortized `POST /zarr/timeseries` (#797).
pub(super) struct PreparedZarrZone {
    pub(super) c0: usize,
    pub(super) r0: usize,
    pub(super) win_w: usize,
    pub(super) win_h: usize,
    pub(super) cov: Vec<f64>,
    pub(super) area_model: PixelAreaModel,
    pub(super) geom_kind: ZonalGeomKind,
    pub(super) total_poly_area_px: Option<f64>,
}

impl PreparedZarrZone {
    pub(super) fn prepare(
        var_meta: &ArrayMeta,
        dims: &ArrangedDims,
        geo: &ZarrGeo,
        mask: &PolygonMask,
        empty_if_outside: bool,
    ) -> Result<Option<Self>, ZarrError> {
        if mask.is_empty() {
            return Ok(None);
        }
        let ifd_w = var_meta.shape[dims.x_axis] as usize;
        let ifd_h = var_meta.shape[dims.y_axis] as usize;
        let crs_to_pixel = geo.affine.invert().ok_or_else(|| ZarrError::IrregularGrid {
            dim: geo.x_dim.clone(),
            index: 0,
            detail: "singular affine transform".into(),
        })?;

        // Densify polygon rings and project lines/points into Zarr native pixel space.
        let is_geo = geo.crs.model.is_geographic();
        let mut px_polys: Vec<Vec<Vec<(f64, f64)>>> = Vec::new();
        let mut px_lines: Vec<Vec<(f64, f64)>> = Vec::new();
        let mut px_points: Vec<(f64, f64)> = Vec::new();
        let mut min_c = f64::INFINITY;
        let mut max_c = f64::NEG_INFINITY;
        let mut min_r = f64::INFINITY;
        let mut max_r = f64::NEG_INFINITY;
        let mut win_max_c = f64::NEG_INFINITY;
        let mut win_max_r = f64::NEG_INFINITY;
        let mut include_pt = |c: f64, r: f64, pad_cell: bool| {
            if c.is_finite() && r.is_finite() {
                min_c = min_c.min(c);
                max_c = max_c.max(c);
                min_r = min_r.min(r);
                max_r = max_r.max(r);
                win_max_c = win_max_c.max(if pad_cell { c.floor() + 1.0 } else { c });
                win_max_r = win_max_r.max(if pad_cell { r.floor() + 1.0 } else { r });
            }
        };
        for poly in &mask.polygons {
            let mut rings = Vec::with_capacity(poly.len());
            for ring in poly {
                let densified = densify_ring_lonlat_to_pixel(
                    ring,
                    &geo.crs.model,
                    &crs_to_pixel,
                    None,
                    is_geo,
                    !is_geo,
                    0.0,
                    ring.len(),
                );
                for &(c, r) in &densified {
                    include_pt(c, r, false);
                }
                rings.push(densified);
            }
            px_polys.push(rings);
        }
        for line in &mask.lines {
            let densified = densify_ring_lonlat_to_pixel(
                line,
                &geo.crs.model,
                &crs_to_pixel,
                None,
                is_geo,
                !is_geo,
                0.0,
                line.len(),
            );
            for &(c, r) in &densified {
                include_pt(c, r, true);
            }
            if !densified.is_empty() {
                px_lines.push(densified);
            }
        }
        for &(lon, lat) in &mask.points {
            let (sx, sy) = geo.crs.model.from_lonlat_deg(lon, lat);
            let (c, r) = crs_to_pixel.forward(sx, sy);
            include_pt(c, r, true);
            px_points.push((c, r));
        }

        if !min_c.is_finite()
            || max_c < 0.0
            || max_r < 0.0
            || min_c >= ifd_w as f64
            || min_r >= ifd_h as f64
        {
            if empty_if_outside {
                return Ok(None);
            }
            return Err(ZarrError::NotFound {
                key: "GeoJSON feature does not intersect Zarr dataset bounds".into(),
            });
        }

        let c0 = (min_c.floor().max(0.0) as usize).min(ifd_w.saturating_sub(1));
        let r0 = (min_r.floor().max(0.0) as usize).min(ifd_h.saturating_sub(1));
        let c1 = (win_max_c.ceil().max(0.0) as usize).min(ifd_w);
        let r1 = (win_max_r.ceil().max(0.0) as usize).min(ifd_h);
        let win_w = c1.saturating_sub(c0).max(1);
        let win_h = r1.saturating_sub(r0).max(1);

        let cov = rasterize_exact_coverage(&px_polys, &px_lines, &px_points, c0, r0, win_w, win_h);
        let geom_kind = if !px_polys.is_empty() {
            ZonalGeomKind::Polygon
        } else if !px_lines.is_empty() {
            ZonalGeomKind::Line
        } else {
            ZonalGeomKind::Point
        };
        let area_model = PixelAreaModel::build(&geo.crs.model, &geo.affine, c0, r0, win_w, win_h);
        let total_poly_area_px =
            (geom_kind == ZonalGeomKind::Polygon).then(|| polygon_total_area_px(&px_polys));
        Ok(Some(Self {
            c0,
            r0,
            win_w,
            win_h,
            cov,
            area_model,
            geom_kind,
            total_poly_area_px,
        }))
    }

    /// Group covered pixels (`cov > COV_EPS`) by `(tx, ty)` spatial chunk, pruning all
    /// zero-coverage spatial chunks before issuing any chunk fetches.
    pub(super) fn active_chunk_slots(
        &self,
        tile_w: usize,
        tile_h: usize,
        area_weighted: bool,
    ) -> Vec<ZoneChunkSlot> {
        let use_area_w = self.geom_kind == ZonalGeomKind::Polygon
            && area_weighted
            && !self.area_model.is_constant();
        let mut by_chunk: BTreeMap<(u32, u32), Vec<ZoneChunkPixel>> = BTreeMap::new();
        for dy in 0..self.win_h {
            let gy = self.r0 + dy;
            let ty = (gy / tile_h) as u32;
            let ly = gy % tile_h;
            let row_off = dy * self.win_w;
            for dx in 0..self.win_w {
                let c = self.cov[row_off + dx];
                if c <= COV_EPS {
                    continue;
                }
                let gx = self.c0 + dx;
                let tx = (gx / tile_w) as u32;
                let lx = gx % tile_w;
                let area_m2 = if self.geom_kind == ZonalGeomKind::Polygon {
                    c * self.area_model.area_at(dx, dy)
                } else {
                    0.0
                };
                let weight = if use_area_w { area_m2 } else { c };
                let in_pixel_set = c > PIXEL_SET_EPS;
                by_chunk
                    .entry((ty, tx))
                    .or_default()
                    .push(ZoneChunkPixel {
                        lx,
                        ly,
                        cov: c,
                        weight,
                        area_m2,
                        in_pixel_set,
                    });
            }
        }
        by_chunk
            .into_iter()
            .map(|((ty, tx), pixels)| {
                let all_count = pixels.len();
                let in_set_count = pixels.iter().filter(|p| p.in_pixel_set).count();
                ZoneChunkSlot {
                    tx,
                    ty,
                    pixels,
                    all_count,
                    in_set_count,
                }
            })
            .collect()
    }
}

#[allow(clippy::too_many_arguments)]
async fn compute_zarr_mask_stats(
    engine: &TileEngine,
    store: &ServerZarrStore,
    sel_var: &SelectedVariable<'_>,
    geo: &ZarrGeo,
    selection: &ZarrBandSelection,
    mask: &PolygonMask,
    q: &ZarrQuery,
    empty_if_outside: bool,
    gpu: Option<&dyn cogzilla_zarr::TemporalCubeGpu>,
) -> Result<Value, ZarrError> {
    let var_name = sel_var.name.as_str();
    let var_meta = sel_var.meta;
    let opts = q.stats_opts.as_ref().map_err(|detail| ZarrError::InvalidSelection {
        detail: detail.clone(),
    })?;
    let null_stats = || {
        let mut empty = compute_f32_band_stats(&[], var_name, opts);
        if let Some(o) = empty.as_object_mut() {
            o.insert("area".into(), Value::Null);
        }
        json!({ "b1": empty })
    };
    let Some(zone) =
        PreparedZarrZone::prepare(var_meta, &sel_var.dims, geo, mask, empty_if_outside)?
    else {
        return Ok(null_stats());
    };

    let caps = ZarrCaps::from_env();
    let wb = read_zarr_window_for_query(
        store,
        sel_var,
        selection,
        zone.c0 as u32,
        zone.r0 as u32,
        (zone.c0 + zone.win_w) as u32,
        (zone.r0 + zone.win_h) as u32,
        16,
        &caps,
        q,
        gpu,
    )
    .await?;

    let refs = wb.block_refs();
    let src = configure_band_source(&wb, &refs, var_meta.dtype, q, selection);

    let b1 = if var_meta.dtype.needs_f64() && !selection.is_temporal() {
        let mut pixels = Vec::with_capacity(zone.win_w * zone.win_h);
        for r in zone.r0..zone.r0 + zone.win_h {
            for c in zone.c0..zone.c0 + zone.win_w {
                pixels.push(src.sample_f64_checked(c as i32, r as i32));
            }
        }
        compute_weighted_f64_band_stats_with_geom(
            &pixels,
            &zone.cov,
            zone.win_w,
            zone.win_h,
            &zone.area_model,
            q.area_weighted,
            zone.geom_kind,
            None,
            zone.total_poly_area_px,
            var_name,
            opts,
        )
    } else {
        let mut pixels = Vec::with_capacity(zone.win_w * zone.win_h);
        for r in zone.r0..zone.r0 + zone.win_h {
            for c in zone.c0..zone.c0 + zone.win_w {
                pixels.push(src.sample_checked(c as i32, r as i32));
            }
        }
        if zone.geom_kind == ZonalGeomKind::Polygon
            && let Some(ref gpu) = engine.gpu
        {
            let mut opts_eff = opts.clone();
            opts_eff.area_weighted = q.area_weighted;
            opts_eff.hist_dtype = opts_eff.hist_dtype.or_else(|| {
                Some(if selection.is_temporal() {
                    HistDtype::Float64
                } else {
                    HistDtype::for_sample_type(
                        var_meta.dtype,
                        q.unscale && src.scale_offset.is_some(),
                    )
                })
            });
            if let Some(mut vals) = try_gpu_weighted_polygon_bands(
                gpu,
                &[(var_name, &pixels)],
                &zone.cov,
                zone.win_w,
                zone.win_h,
                &zone.area_model,
                zone.total_poly_area_px,
                &opts_eff,
            ) && vals.len() == 1
            {
                engine.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                return Ok(json!({ "b1": vals.remove(0) }));
            }
        }
        compute_weighted_band_stats_with_geom(
            &pixels,
            &zone.cov,
            zone.win_w,
            zone.win_h,
            &zone.area_model,
            q.area_weighted,
            zone.geom_kind,
            None,
            zone.total_poly_area_px,
            var_name,
            opts,
        )
    };
    Ok(json!({ "b1": b1 }))
}

pub(super) async fn handle_post_feature(
    engine: &Arc<crate::engine::TileEngine>,
    q: &ZarrQuery,
    dims: Option<(u32, u32)>,
    ext: Option<&str>,
    body: Bytes,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let geojson: Value = serde_json::from_slice(&body)?;
    let coord_crs_model = match q.coord_crs {
        Some(code) => Some(CrsModel::from_epsg(code).map_err(|e| ZarrError::UnsupportedCrs {
            crs: format!("EPSG:{code}"),
            detail: e.to_string(),
        })?),
        None => None,
    };
    let (mask, wgs_bbox) =
        PolygonMask::from_geojson_in_crs(&geojson, coord_crs_model.as_ref()).map_err(|e| {
            ZarrError::InvalidSelection {
                detail: e.to_string(),
            }
        })?;

    let _spec = super::ZarrRenderSpec::from_query(q)?;
    let (store, hierarchy, validator) = open_store_and_hierarchy(&engine.store, q).await?;
    let sel_var = select_variable(&hierarchy, q.group.as_deref(), q.variable.as_deref())?;
    let group = hierarchy.group(q.group.as_deref())?;
    let geo = resolve_geo(&store, &group, sel_var.meta).await?;
    let selection = resolve_zarr_selection(&store, &hierarchy, &group, &sel_var, q).await?;
    let mut q_res = q.clone();
    let _ = match &selection {
        ZarrBandSelection::Single(_) => {
            crate::stats::auto_rescale::resolve_zarr_rescale(
                engine,
                &store,
                &hierarchy,
                &sel_var,
                q.group.as_deref(),
                q.variable.as_deref(),
                selection.single_band_idx(),
                &mut q_res.rescale,
                q.expression.as_deref(),
                q.algorithm.as_deref(),
                q.threshold,
                q.unscale,
                q.nodata,
                &validator,
            )
            .await?
        }
        ZarrBandSelection::Temporal(_) => {
            if q.rescale.as_ref().is_some_and(|r| r.is_percentile()) {
                return Err(ZarrError::InvalidSelection {
                    detail: "rescale=auto / percentile rescale is not supported with temporal_op".into(),
                });
            }
            None
        }
    };
    let q = &q_res;

    let (out_w, out_h) = dims.unwrap_or((256, 256));
    let dst_epsg = q.dst_crs.or(q.coord_crs).unwrap_or(4326);
    let dst_crs = CrsModel::from_epsg(dst_epsg).map_err(|e| ZarrError::UnsupportedCrs {
        crs: format!("EPSG:{dst_epsg}"),
        detail: e.to_string(),
    })?;
    let dst_bounds = if q.coord_crs == Some(dst_epsg) {
        mask.raw_bbox
    } else if dst_crs.is_wgs84_degrees() {
        wgs_bbox
    } else if let Some(b) = mask.bbox_in_crs(&dst_crs) {
        b
    } else {
        super::super::geo::reproject_wgs84_bounds(wgs_bbox, &dst_crs).map_err(|e| {
            ZarrError::InvalidSelection {
                detail: e.to_string(),
            }
        })?
    };
    let (fmt, content_type) = parse_output_format(ext, q.format.as_deref());
    let encoded = render_zarr_coords_to_bytes(
        engine,
        q.url.as_deref().unwrap_or(""),
        &validator,
        &store,
        &sel_var,
        &geo,
        &selection,
        &dst_crs,
        dst_bounds,
        dst_epsg,
        out_w,
        out_h,
        q.shape_mask.then_some(&mask),
        q,
        fmt,
    )
    .await?;
    let mut resp = Response::builder()
        .status(StatusCode::OK)
        .header(CONTENT_TYPE, HeaderValue::from_static(content_type))
        .header(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"))
        .body(Full::new(encoded))
        .unwrap();
    super::super::attach_geo_headers(&mut resp, dst_bounds, Some(dst_epsg), false);
    Ok(resp)
}
