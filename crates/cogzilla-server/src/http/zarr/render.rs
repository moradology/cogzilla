//! Thin HTTP handlers for Zarr tiles, vector tiles, contours, point, preview, and bbox routes.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use bytes::Bytes;
use cogzilla_kernel::{OutputFormat, ResampleMode};
use cogzilla_proj::{CrsModel, TileCoord};
use cogzilla_tiler::zarr::{ZarrAlg, ZarrBandSelection, ZarrRenderSpec};
use cogzilla_zarr::{TemporalCubeGpu, ZarrError, ZarrGeo, ZarrHierarchy, select_variable};
use http_body_util::Full;
use hyper::Response;

use crate::engine::TileEngine;

use super::super::{parse_u8_like, parse_u32_like, parse_y_scale_ext};
use super::metadata::require_tms;
use super::query::{
    ZarrQuery, open_store_and_hierarchy, parse_output_format, resolve_zarr_selection,
    zarr_contour_spec, zarr_render_spec_from_query,
};
use super::routes::{binary_ok_from_cached_tile, binary_ok_with_etag, json_ok};
use super::{ServerZarrStore, resolve_geo_cached, server_zarr_caches, zarr_err_to_engine_err};

/// Resolve `rescale=auto` / percentile rescale for single-band Zarr selections, rejecting
/// percentile rescale on temporal reductions.
#[allow(clippy::too_many_arguments)]
pub(super) async fn resolve_zarr_auto_rescale(
    engine: &TileEngine,
    store: &ServerZarrStore,
    hierarchy: &ZarrHierarchy,
    sel_var: &cogzilla_zarr::SelectedVariable<'_>,
    selection: &ZarrBandSelection,
    q: &ZarrQuery,
    validator: &str,
) -> Result<(ZarrQuery, Option<String>), ZarrError> {
    let mut q_res = q.clone();
    let auto_etag = match selection {
        ZarrBandSelection::Single(_) => {
            crate::stats::auto_rescale::resolve_zarr_rescale(
                engine,
                store,
                hierarchy,
                sel_var,
                q.group.as_deref(),
                q.variable.as_deref(),
                selection.single_band_idx(),
                &mut q_res.rescale,
                q.expression.as_deref(),
                q.algorithm.as_deref(),
                q.threshold,
                q.unscale,
                q.nodata,
                validator,
            )
            .await?
        }
        ZarrBandSelection::Temporal(_) => {
            if q.rescale.as_ref().is_some_and(|r| r.is_percentile()) {
                return Err(ZarrError::InvalidSelection {
                    detail: "rescale=auto / percentile rescale is not supported with temporal_op"
                        .into(),
                });
            }
            None
        }
    };
    Ok((q_res, auto_etag))
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn render_zarr_rect_scalar_plane(
    store: &ServerZarrStore,
    sel_var: &cogzilla_zarr::SelectedVariable<'_>,
    geo: &ZarrGeo,
    selection: &ZarrBandSelection,
    dst_crs: &CrsModel,
    dst_bounds: [f64; 4],
    out_w: u32,
    out_h: u32,
    q: &ZarrQuery,
    mode_override: Option<ResampleMode>,
    gpu: Option<&dyn TemporalCubeGpu>,
) -> Result<(Vec<f32>, ZarrRenderSpec, usize), ZarrError> {
    let spec = zarr_render_spec_from_query(q)?;
    cogzilla_tiler::zarr::render_zarr_rect_scalar_plane(
        store,
        server_zarr_caches(),
        sel_var,
        geo,
        selection,
        dst_crs,
        dst_bounds,
        out_w,
        out_h,
        &q.to_render_opts(),
        spec,
        mode_override,
        gpu,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn render_zarr_coords_to_bytes(
    engine: &TileEngine,
    store_url: &str,
    validator: &str,
    store: &ServerZarrStore,
    sel_var: &cogzilla_zarr::SelectedVariable<'_>,
    geo: &ZarrGeo,
    selection: &ZarrBandSelection,
    dst_crs: &CrsModel,
    dst_bounds: [f64; 4],
    dst_epsg: u16,
    out_w: u32,
    out_h: u32,
    poly_mask: Option<&crate::stats::PolygonMask>,
    q: &ZarrQuery,
    fmt: OutputFormat,
) -> Result<Bytes, ZarrError> {
    let spec = zarr_render_spec_from_query(q)?;
    cogzilla_tiler::zarr::render_zarr_coords_to_bytes(
        engine.gpu.as_deref(),
        Some(&engine.stats),
        server_zarr_caches(),
        store_url,
        validator,
        store,
        sel_var,
        geo,
        selection,
        dst_crs,
        dst_bounds,
        dst_epsg,
        out_w,
        out_h,
        poly_mask,
        &q.to_render_opts(),
        &spec,
        fmt,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn render_zarr_rect(
    engine: &TileEngine,
    store_url: &str,
    validator: &str,
    store: &ServerZarrStore,
    sel_var: &cogzilla_zarr::SelectedVariable<'_>,
    geo: &ZarrGeo,
    selection: &ZarrBandSelection,
    dst_crs: &CrsModel,
    dst_bounds: [f64; 4],
    dst_epsg: u16,
    out_w: u32,
    out_h: u32,
    q: &ZarrQuery,
    fmt: OutputFormat,
    content_type: &'static str,
    etag_key: &str,
    if_none_match: Option<&str>,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let body = render_zarr_coords_to_bytes(
        engine,
        store_url,
        validator,
        store,
        sel_var,
        geo,
        selection,
        dst_crs,
        dst_bounds,
        dst_epsg,
        out_w,
        out_h,
        None,
        q,
        fmt,
    )
    .await?;
    let mut resp = binary_ok_with_etag(body, content_type, etag_key, if_none_match);
    super::super::attach_geo_headers(&mut resp, dst_bounds, Some(dst_epsg), false);
    Ok(resp)
}

#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub(super) fn encode_zarr_plane(
    plane: &[f32],
    out_w: u32,
    out_h: u32,
    dst_bounds: [f64; 4],
    dst_epsg: u16,
    q: &ZarrQuery,
    spec: &ZarrRenderSpec,
    fmt: OutputFormat,
) -> Bytes {
    cogzilla_tiler::zarr::encode_zarr_plane_typed(
        plane,
        out_w,
        out_h,
        dst_bounds,
        dst_epsg,
        &q.to_render_opts(),
        spec,
        fmt,
        cogzilla_raster::SampleType::Float32,
        false,
    )
}

pub(super) fn reproject_bbox_between_crs(
    bbox: [f64; 4],
    src_crs: &CrsModel,
    dst_crs: &CrsModel,
) -> Result<[f64; 4], ZarrError> {
    let wgs_bbox = super::super::geo::bbox_to_wgs84(bbox, Some(src_crs)).map_err(|e| {
        ZarrError::InvalidSelection {
            detail: e.to_string(),
        }
    })?;
    super::super::geo::reproject_wgs84_bounds(wgs_bbox, dst_crs).map_err(|e| {
        ZarrError::InvalidSelection {
            detail: e.to_string(),
        }
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn handle_tile(
    engine: &Arc<TileEngine>,
    q: &ZarrQuery,
    path: &str,
    tms_id: &str,
    zs: &str,
    xs: &str,
    ys: &str,
    raw_query: &str,
    if_none_match: Option<&str>,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let tms = require_tms(tms_id)?;
    let (Some(z), Some(x), Some((y, scale_opt, ext_opt))) =
        (parse_u8_like(zs), parse_u32_like(xs), parse_y_scale_ext(ys))
    else {
        return Err(ZarrError::InvalidSelection {
            detail: format!("invalid tile coordinate z={zs} x={xs} y={ys}"),
        });
    };

    let tile_size = q
        .tilesize
        .unwrap_or_else(|| 256 * scale_opt.unwrap_or(1).clamp(1, 4));
    let max_ts = crate::config::Config::global().max_tilesize;
    if tile_size == 0 || tile_size > max_ts {
        return Err(ZarrError::InvalidSelection {
            detail: format!("tilesize {tile_size} out of allowed range 1..={max_ts}"),
        });
    }

    let _spec = zarr_render_spec_from_query(q)?;
    let out_dim = (tile_size as f32 + 2.0 * q.buffer).round() as u32;
    let Some(tile_bounds) = tms.tile_bounds(z, x, y, q.buffer, tile_size) else {
        return Err(ZarrError::NotFound {
            key: format!("tile {z}/{x}/{y} is out of matrix bounds for {tms_id}"),
        });
    };
    let dst_crs = tms.crs_model().map_err(|e| ZarrError::UnsupportedCrs {
        crs: tms_id.to_string(),
        detail: e.to_string(),
    })?;

    let (store, hierarchy, validator) = open_store_and_hierarchy(&engine.store, q).await?;
    let effective_group = cogzilla_tiler::zarr::resolve_multiscale_group_for_tile(
        server_zarr_caches(),
        q.url.as_deref(),
        &validator,
        &store,
        &hierarchy,
        q.group.as_deref(),
        q.variable.as_deref(),
        &dst_crs,
        tile_bounds,
        out_dim,
    )
    .await;
    let sel_var = select_variable(&hierarchy, effective_group.as_deref(), q.variable.as_deref())?;
    let group = hierarchy.group(effective_group.as_deref())?;
    let geo = resolve_geo_cached(
        q.url.as_deref(),
        &validator,
        &store,
        &group,
        effective_group.as_deref(),
        &sel_var.name,
        sel_var.meta,
    )
    .await?;
    let selection = resolve_zarr_selection(&store, &hierarchy, &group, &sel_var, q).await?;

    if let Some(vfmt) = ext_opt.and_then(cogzilla_tiler::vector::VectorTileFormat::from_ext) {
        let spec = zarr_contour_spec(q)?;
        let mode = cogzilla_tiler::vector::VectorExtractMode::from_tile_algorithm(
            q.algorithm.as_deref(),
        )
        .map_err(|e| ZarrError::InvalidSelection {
            detail: e.to_string(),
        })?;
        let out_epsg = q.dst_crs.unwrap_or(4326);
        let out_crs = CrsModel::from_epsg(out_epsg).map_err(|e| ZarrError::UnsupportedCrs {
            crs: format!("EPSG:{out_epsg}"),
            detail: e.to_string(),
        })?;
        let mode_rs = if q.resample_explicit {
            q.resample_mode()
        } else if mode == cogzilla_tiler::vector::VectorExtractMode::Polygonize {
            ResampleMode::Nearest
        } else {
            ResampleMode::Bilinear
        };
        let plan = super::super::contours::build_vector_tile_plan(
            tms,
            tms_id,
            TileCoord { z, x, y },
            tile_size,
            q.algorithm.as_deref(),
            spec,
            mode_rs,
            q.buffer_explicit,
            q.buffer,
            vfmt,
        )
        .map_err(|e| ZarrError::InvalidSelection {
            detail: e.to_string(),
        })?;
        let cache_key = format!("{path}?{raw_query}#{validator}");
        let gpu = engine.gpu.as_deref().and_then(|g| g.temporal_cube_gpu());
        let rendered = engine
            .tile_cache
            .get_or_render(cache_key, || async {
                let (plane, render_spec, _halo) = render_zarr_rect_scalar_plane(
                    &store,
                    &sel_var,
                    &geo,
                    &selection,
                    &dst_crs,
                    plan.render_bbox,
                    plan.sample_w,
                    plan.sample_h,
                    q,
                    Some(plan.resample),
                    gpu,
                )
                .await
                .map_err(zarr_err_to_engine_err)?;
                let vals: Vec<f64> = if let Some(prog) = render_spec.expr.as_ref() {
                    plane
                        .into_iter()
                        .map(|v| {
                            if v.is_finite() {
                                prog.eval(&[v]) as f64
                            } else {
                                f64::NAN
                            }
                        })
                        .collect()
                } else {
                    plane.into_iter().map(f64::from).collect()
                };
                super::super::contours::encode_vector_tile_bytes(
                    &plan, vals, &dst_crs, &out_crs, vfmt,
                )
            })
            .await;
        engine.stats.tiles_served.fetch_add(1, Ordering::Relaxed);
        return match rendered {
            Ok(cached) => Ok(binary_ok_from_cached_tile(cached, if_none_match)),
            Err(e) => Ok(super::super::error_to_full_http_response(&e)),
        };
    }

    let (fmt, content_type) = parse_output_format(ext_opt, q.format.as_deref());
    let cache_key = format!("{path}?{raw_query}#{validator}");

    let rendered = engine
        .tile_cache
        .get_or_render_with_etag(cache_key, || async {
            let (q_res, auto_etag) = resolve_zarr_auto_rescale(
                engine,
                &store,
                &hierarchy,
                &sel_var,
                &selection,
                q,
                &validator,
            )
            .await
            .map_err(zarr_err_to_engine_err)?;
            let q = &q_res;
            let opts = q.to_render_opts();
            let use_wide_f64 =
                cogzilla_tiler::zarr::zarr_wide_f64_dtype(sel_var.meta, &opts, &selection)
                    .is_some()
                    && matches!(fmt, OutputFormat::Npy | OutputFormat::RawF32);
            let styled_tif = fmt == OutputFormat::RawF32
                && (q.rescale.is_some()
                    || q.colormap_explicit
                    || q.custom_colormap_json.is_some()
                    || q.color_formula.is_some());
            let body = if !use_wide_f64
                && tile_size == 256
                && !q.needs_general_render()
                && !styled_tif
            {
                cogzilla_tiler::zarr::render_zarr_tile_fast_256(
                    engine.gpu.as_deref(),
                    Some(&engine.stats),
                    server_zarr_caches(),
                    q.url.as_deref().unwrap_or(""),
                    &validator,
                    &store,
                    &sel_var,
                    &geo,
                    &selection,
                    tms_id,
                    tms.epsg,
                    TileCoord { z, x, y },
                    &dst_crs,
                    tile_bounds,
                    &opts,
                    fmt,
                )
                .await
                .map_err(zarr_err_to_engine_err)?
            } else {
                render_zarr_coords_to_bytes(
                    engine,
                    q.url.as_deref().unwrap_or(""),
                    &validator,
                    &store,
                    &sel_var,
                    &geo,
                    &selection,
                    &dst_crs,
                    tile_bounds,
                    tms.epsg,
                    out_dim,
                    out_dim,
                    None,
                    q,
                    fmt,
                )
                .await
                .map_err(zarr_err_to_engine_err)?
            };
            Ok((body, content_type, auto_etag))
        })
        .await;

    engine.stats.tiles_served.fetch_add(1, Ordering::Relaxed);
    match rendered {
        Ok(mut cached) => {
            if validator.starts_with("icechunk:") {
                cached.etag = Some(crate::tile_cache::compute_tile_etag(
                    Some(&validator),
                    &cached.bytes,
                ));
            }
            let mut resp = binary_ok_from_cached_tile(cached, if_none_match);
            let is_crs84 = tms_id == "WorldCRS84Quad";
            super::super::attach_geo_headers(&mut resp, tile_bounds, Some(tms.epsg), is_crs84);
            Ok(resp)
        }
        Err(e) => Ok(super::super::error_to_full_http_response(&e)),
    }
}

pub(super) async fn handle_get_contours(
    engine: &Arc<TileEngine>,
    q: &ZarrQuery,
    raw_query: &str,
    if_none_match: Option<&str>,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let mode_extract = cogzilla_tiler::vector::VectorExtractMode::from_contours_route_algorithm(
        q.algorithm.as_deref(),
    )
    .map_err(|e| ZarrError::InvalidSelection {
        detail: e.to_string(),
    })?;
    let vfmt = match q.format.as_deref().map(str::trim) {
        None | Some("") => cogzilla_tiler::vector::VectorTileFormat::GeoJson,
        Some(ext) => {
            cogzilla_tiler::vector::VectorTileFormat::from_ext(ext).ok_or_else(|| {
                ZarrError::InvalidSelection {
                    detail: format!(
                        "unsupported /contours format '{ext}' (use geojson, mvt, or pbf)"
                    ),
                }
            })?
        }
    };
    let spec = zarr_contour_spec(q)?;
    let (store, hierarchy, validator) = open_store_and_hierarchy(&engine.store, q).await?;
    let eff_group = cogzilla_tiler::zarr::resolve_default_multiscale_group(
        &hierarchy,
        q.group.as_deref(),
        q.variable.as_deref(),
    );
    let sel_var = select_variable(&hierarchy, eff_group.as_deref(), q.variable.as_deref())?;
    let group = hierarchy.group(eff_group.as_deref())?;
    let geo = resolve_geo_cached(
        q.url.as_deref(),
        &validator,
        &store,
        &group,
        eff_group.as_deref(),
        &sel_var.name,
        sel_var.meta,
    )
    .await?;
    let selection = resolve_zarr_selection(&store, &hierarchy, &group, &sel_var, q).await?;

    let dst_epsg = q.dst_crs.unwrap_or(4326);
    let dst_crs = CrsModel::from_epsg(dst_epsg).map_err(|e| ZarrError::UnsupportedCrs {
        crs: format!("EPSG:{dst_epsg}"),
        detail: e.to_string(),
    })?;

    let dst_bounds = if let Some(raw_bbox) = q.bbox_param {
        let (in_crs, in_epsg) = match q.bbox_crs.as_ref() {
            Some((c, e)) => (c.clone(), *e),
            None => match q.coord_crs {
                Some(code) => (
                    CrsModel::from_epsg(code).map_err(|e| ZarrError::UnsupportedCrs {
                        crs: format!("EPSG:{code}"),
                        detail: e.to_string(),
                    })?,
                    code,
                ),
                None => (CrsModel::Geographic, 4326),
            },
        };
        let norm_bbox = super::super::resolve_input_bbox(raw_bbox, Some(&in_crs))
            .map_err(|e| ZarrError::InvalidSelection {
                detail: e.to_string(),
            })?;
        if in_epsg == dst_epsg {
            norm_bbox
        } else {
            reproject_bbox_between_crs(norm_bbox, &in_crs, &dst_crs)?
        }
    } else if dst_epsg == geo.crs.epsg.unwrap_or(4326)
        && ((dst_crs.is_wgs84_degrees() && geo.crs.model.is_wgs84_degrees())
            || (dst_crs.is_web_mercator() && geo.crs.model.is_web_mercator()))
    {
        geo.bounds
    } else {
        reproject_bbox_between_crs(geo.bounds, &geo.crs.model, &dst_crs)?
    };

    let ifd_w = sel_var.meta.shape[sel_var.dims.x_axis] as u32;
    let ifd_h = sel_var.meta.shape[sel_var.dims.y_axis] as u32;
    let (out_w, out_h) = cogzilla_tiler::zarr::compute_contour_grid_dims(
        ifd_w,
        ifd_h,
        dst_bounds,
        q.width,
        q.height,
        q.max_size,
    )?;

    let mode = if q.resample_explicit {
        q.resample_mode()
    } else if mode_extract == cogzilla_tiler::vector::VectorExtractMode::Polygonize {
        ResampleMode::Nearest
    } else {
        ResampleMode::Bilinear
    };
    let render_spec = zarr_render_spec_from_query(q)?;
    let bytes = cogzilla_tiler::zarr::extract_zarr_contours_bytes(
        engine.gpu.as_deref(),
        server_zarr_caches(),
        &store,
        &sel_var,
        &geo,
        &selection,
        &dst_crs,
        dst_bounds,
        out_w,
        out_h,
        &q.to_render_opts(),
        render_spec,
        mode,
        mode_extract,
        vfmt,
        &spec,
    )
    .await?;

    let etag_key = format!("zarr:contours:{out_w}x{out_h}?{raw_query}#{validator}");
    let mut resp =
        binary_ok_with_etag(Bytes::from(bytes), vfmt.content_type(), &etag_key, if_none_match);
    super::super::attach_geo_headers(&mut resp, dst_bounds, Some(dst_epsg), false);
    Ok(resp)
}

pub(super) async fn handle_point(
    io: &Arc<cogzilla_io::CogStore>,
    q: &ZarrQuery,
    coords: &str,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    if q.expression.is_some() {
        let spec = zarr_render_spec_from_query(q)?;
        if let Some(ZarrAlg::Vector(name)) = spec.alg {
            return Err(ZarrError::InvalidSelection {
                detail: format!(
                    "algorithm '{name}' is only supported on vector outputs (.mvt, .pbf, .geojson, or /contours)"
                ),
            });
        }
        if let Some(ref prog) = spec.expr
            && prog.halo_pixels() > 0
        {
            return Err(ZarrError::InvalidSelection {
                detail: format!(
                    "spatial operator '{}' requires a 2D neighborhood and cannot be evaluated on point queries",
                    prog.first_spatial_op_name().unwrap_or("focal")
                ),
            });
        }
    }
    let Some((xs, ys)) = coords.split_once(',') else {
        return Err(ZarrError::InvalidSelection {
            detail: format!("expected /zarr/point/{{lon}},{{lat}}, got {coords:?}"),
        });
    };
    let (Ok(px), Ok(py)) = (xs.trim().parse::<f64>(), ys.trim().parse::<f64>()) else {
        return Err(ZarrError::InvalidSelection {
            detail: format!("invalid coordinates {coords:?}"),
        });
    };
    let (store, hierarchy, validator) = open_store_and_hierarchy(io, q).await?;
    let sel_var = select_variable(&hierarchy, q.group.as_deref(), q.variable.as_deref())?;
    let group = hierarchy.group(q.group.as_deref())?;
    let geo = resolve_geo_cached(
        q.url.as_deref(),
        &validator,
        &store,
        &group,
        q.group.as_deref(),
        &sel_var.name,
        sel_var.meta,
    )
    .await?;
    let selection = resolve_zarr_selection(&store, &hierarchy, &group, &sel_var, q).await?;
    let body = cogzilla_tiler::zarr::query_zarr_point_single(
        server_zarr_caches(),
        &store,
        &sel_var,
        &geo,
        &selection,
        px,
        py,
        q.coord_crs,
        q.unscale,
        q.nodata,
        q.complex_mode,
    )
    .await?;
    Ok(json_ok(&body, "application/json"))
}

pub(super) async fn handle_preview(
    engine: &Arc<TileEngine>,
    q: &ZarrQuery,
    dims: Option<(u32, u32)>,
    ext: Option<&str>,
    raw_query: &str,
    if_none_match: Option<&str>,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let _spec = zarr_render_spec_from_query(q)?;
    let (store, hierarchy, validator) = open_store_and_hierarchy(&engine.store, q).await?;
    let sel_var = select_variable(&hierarchy, q.group.as_deref(), q.variable.as_deref())?;
    let group = hierarchy.group(q.group.as_deref())?;
    let geo = resolve_geo_cached(
        q.url.as_deref(),
        &validator,
        &store,
        &group,
        q.group.as_deref(),
        &sel_var.name,
        sel_var.meta,
    )
    .await?;
    let selection = resolve_zarr_selection(&store, &hierarchy, &group, &sel_var, q).await?;
    let (q_res, auto_etag) =
        resolve_zarr_auto_rescale(engine, &store, &hierarchy, &sel_var, &selection, q, &validator)
            .await?;
    let q = &q_res;

    let ifd_w = sel_var.meta.shape[sel_var.dims.x_axis] as u32;
    let ifd_h = sel_var.meta.shape[sel_var.dims.y_axis] as u32;
    let (out_w, out_h) = cogzilla_tiler::zarr::compute_preview_dims(ifd_w, ifd_h, dims, q.max_size);

    let (fmt, content_type) = parse_output_format(ext, q.format.as_deref());
    let etag_key = match auto_etag {
        Some(tag) => format!("zarr:preview:{out_w}x{out_h}?{raw_query}#{validator}|{tag}"),
        None => format!("zarr:preview:{out_w}x{out_h}?{raw_query}#{validator}"),
    };
    render_zarr_rect(
        engine,
        q.url.as_deref().unwrap_or(""),
        &validator,
        &store,
        &sel_var,
        &geo,
        &selection,
        &geo.crs.model,
        geo.bounds,
        geo.crs.epsg.unwrap_or(4326),
        out_w,
        out_h,
        q,
        fmt,
        content_type,
        &etag_key,
        if_none_match,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn handle_bbox(
    engine: &Arc<TileEngine>,
    q: &ZarrQuery,
    bbox_str: &str,
    dims: Option<(u32, u32)>,
    ext: Option<&str>,
    raw_query: &str,
    if_none_match: Option<&str>,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let _spec = zarr_render_spec_from_query(q)?;
    let parts: Vec<f64> = bbox_str
        .split(',')
        .filter_map(|s| s.trim().parse::<f64>().ok())
        .collect();
    if parts.len() != 4 || parts.iter().any(|v| !v.is_finite()) {
        return Err(ZarrError::InvalidSelection {
            detail: format!("invalid bbox {bbox_str:?} (expected minx,miny,maxx,maxy)"),
        });
    }
    let (minx, miny, mut maxx, maxy) = (parts[0], parts[1], parts[2], parts[3]);
    let coord_epsg = q.coord_crs.unwrap_or(4326);
    let coord_crs = CrsModel::from_epsg(coord_epsg).map_err(|e| ZarrError::UnsupportedCrs {
        crs: format!("EPSG:{coord_epsg}"),
        detail: e.to_string(),
    })?;
    if coord_crs.is_geographic() && minx > maxx {
        maxx += 360.0;
    }
    if minx >= maxx || miny >= maxy {
        return Err(ZarrError::InvalidSelection {
            detail: format!("invalid bbox ordering ({minx},{miny},{maxx},{maxy})"),
        });
    }

    let dst_epsg = q.dst_crs.unwrap_or(coord_epsg);
    let dst_crs = if dst_epsg == coord_epsg {
        coord_crs.clone()
    } else {
        CrsModel::from_epsg(dst_epsg).map_err(|e| ZarrError::UnsupportedCrs {
            crs: format!("EPSG:{dst_epsg}"),
            detail: e.to_string(),
        })?
    };
    let dst_bounds = if dst_epsg == coord_epsg {
        [minx, miny, maxx, maxy]
    } else {
        reproject_bbox_between_crs([minx, miny, maxx, maxy], &coord_crs, &dst_crs)?
    };

    let (store, hierarchy, validator) = open_store_and_hierarchy(&engine.store, q).await?;
    let sel_var = select_variable(&hierarchy, q.group.as_deref(), q.variable.as_deref())?;
    let group = hierarchy.group(q.group.as_deref())?;
    let geo = resolve_geo_cached(
        q.url.as_deref(),
        &validator,
        &store,
        &group,
        q.group.as_deref(),
        &sel_var.name,
        sel_var.meta,
    )
    .await?;
    let selection = resolve_zarr_selection(&store, &hierarchy, &group, &sel_var, q).await?;
    let (q_res, auto_etag) =
        resolve_zarr_auto_rescale(engine, &store, &hierarchy, &sel_var, &selection, q, &validator)
            .await?;
    let q = &q_res;

    let (out_w, out_h) = dims.unwrap_or((256, 256));
    let (fmt, content_type) = parse_output_format(ext, q.format.as_deref());
    let etag_key = match auto_etag {
        Some(tag) => format!("zarr:bbox:{bbox_str}:{out_w}x{out_h}?{raw_query}#{validator}|{tag}"),
        None => format!("zarr:bbox:{bbox_str}:{out_w}x{out_h}?{raw_query}#{validator}"),
    };
    render_zarr_rect(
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
        q,
        fmt,
        content_type,
        &etag_key,
        if_none_match,
    )
    .await
}
