//! Thin HTTP handlers for Zarr tiles, vector tiles, contours, point, preview, and bbox routes,
//! backed by [`ZarrReader`](cogzilla_tiler::ZarrReader) (`DatasetReader`).

use std::sync::Arc;
use std::sync::atomic::Ordering;

use bytes::Bytes;
#[cfg(test)]
use cogzilla_tiler::ColormapName;
#[cfg(test)]
use cogzilla_tiler::ComplexMode;
use cogzilla_tiler::GeoBox;
use cogzilla_tiler::ZarrError;
use cogzilla_tiler::plan::dims::tms_is_crs84;
use cogzilla_tiler::stac::server_render::shared_grid_window_dims;
#[cfg(test)]
pub(super) use cogzilla_tiler::zarr::reproject_bbox_between_crs;
use cogzilla_tiler::zarr::{
    ZarrBandSelection, ZarrRenderOpts, ZarrRenderSpec, compile_zarr_pointwise_expressions,
    compute_contour_grid_dims, parse_lon_lat_pair, resolve_zarr_bbox_request,
    resolve_zarr_contours_bounds,
};
use cogzilla_tiler::{CrsModel, TileCoord};
use cogzilla_tiler::{DatasetReader, RenderPath, RenderPlan, RenderStyle, TilerOutputFormat};
use cogzilla_tiler::{OutputFormat, ResampleMode};
use http_body_util::Full;
use hyper::{Response, header::HeaderValue};

use crate::engine::TileEngine;
use crate::tile_cache::TileKey;
use cogzilla_tiler::TilerError;

use super::ServerZarrReader;
use super::metadata::require_tms;
use super::query::{
    ZarrQuery, open_zarr_reader, open_zarr_reader_for_tile, parse_output_format,
    resolve_zarr_band_selections, zarr_contour_spec, zarr_render_spec_from_query,
};
use super::vector_field::invalid;
use crate::http::parsing::parse_tile_path;
use crate::http::responses::{cached_binary_response, json_full_ok as json_ok};

pub(super) async fn resolve_zarr_auto_rescale(
    engine: &TileEngine,
    reader: &ServerZarrReader,
    q: &ZarrQuery,
    spec: &ZarrRenderSpec,
) -> Result<(ZarrRenderOpts, Option<String>), TilerError> {
    let mut rescale = q.rescale;
    let sel_var = reader.asset.selected_variable();
    let auto_etag = match &reader.selection {
        ZarrBandSelection::Single(_) => {
            crate::stats::auto_rescale::resolve_zarr_rescale(
                engine,
                &reader.asset.store,
                &reader.hierarchy,
                &sel_var,
                &mut rescale,
                &crate::stats::auto_rescale::ZarrRescaleRequest {
                    group_path: q.zp.group.as_deref(),
                    variable: q.zp.variable.as_deref(),
                    band_idx: reader.selection.single_band_idx(),
                    expression: q.common.expr_raw.as_deref(),
                    spec,
                    unscale: q.common.unscale,
                    nodata: q.common.nodata_scalar(),
                    complex_mode: q.common.complex_mode,
                    revision: &reader.asset.revision,
                },
            )
            .await?
        }
        ZarrBandSelection::Temporal(_) => {
            if q.rescale.as_ref().is_some_and(|r| r.is_percentile()) {
                return Err(ZarrError::InvalidSelection {
                    detail: "rescale=auto / percentile rescale is not supported with temporal_op"
                        .into(),
                }
                .into());
            }
            None
        }
    };
    let mut opts = q.to_render_opts();
    opts.rescale = rescale.and_then(|r| r.as_numeric());
    Ok((opts, auto_etag))
}

#[derive(Debug, Clone, Copy)]
pub(super) struct ZarrRenderGrid<'a> {
    pub(super) dst_crs: &'a CrsModel,
    pub(super) dst_bounds: [f64; 4],
    pub(super) dst_epsg: u16,
    pub(super) out_w: u32,
    pub(super) out_h: u32,
}

pub(super) fn resolve_zarr_tile_size(
    q: &ZarrQuery,
    tms_id: &str,
    base_tile_size: u32,
    scale_opt: Option<u32>,
) -> Result<u32, ZarrError> {
    if let Some(err) = q
        .common
        .errors
        .iter()
        .find(|e| e.is_invalid_param_in(&["tile_size", "tilesize", "size", "scale"]))
    {
        return Err(ZarrError::InvalidSelection {
            detail: err.message.clone(),
        });
    }
    let max_ts = crate::config::Config::global().max_tilesize;
    cogzilla_tiler::plan::tile::resolve_scaled_tile_size(
        base_tile_size,
        scale_opt,
        q.common
            .has_explicit_tile_size()
            .then_some(q.common.tile_size),
        max_ts,
        tms_id,
    )
    .map_err(|e| invalid(e.to_string()))
}

/// Side of a tile of `tile_size` with `buffer` pixels on each side, refused past `max_buffered`.
pub(super) fn buffered_tile_dim(
    tile_size: u32,
    buffer: f32,
    max_buffered: u32,
    tms_id: &str,
) -> Result<u32, ZarrError> {
    let margin = cogzilla_tiler::HalfPixels::from_f64(buffer.into()).map_err(invalid)?;
    let out_dim = tile_size.saturating_add(u32::from(margin.units()));
    if out_dim == 0 || out_dim > max_buffered {
        return Err(ZarrError::InvalidSelection {
            detail: format!(
                "buffered tile size {out_dim} (tile_size={tile_size}, buffer={buffer}) exceeds maximum ({max_buffered}) for {tms_id}"
            ),
        });
    }
    Ok(out_dim)
}

fn zarr_binary_ok(
    body: Bytes,
    content_type: &'static str,
    etag: Option<HeaderValue>,
    etag_key: Option<&str>,
    if_none_match: Option<&str>,
) -> Response<Full<Bytes>> {
    cached_binary_response(
        body,
        content_type,
        etag,
        etag_key,
        crate::config::Config::global()
            .zarr_cache_control_header()
            .clone(),
        if_none_match,
    )
}

fn try_zarr_plan(
    reader: &ServerZarrReader,
    opts: &cogzilla_tiler::zarr::ZarrRenderOpts,
    spec: &ZarrRenderSpec,
    fmt: OutputFormat,
    dst_epsg: u16,
) -> Option<RenderPlan> {
    let is_complex = reader.asset.dtype.is_complex() && !reader.selection.is_temporal();
    cogzilla_tiler::zarr::try_build_zarr_render_plan(opts, spec, is_complex, fmt, dst_epsg)
}

fn build_zarr_custom_alg_plan(
    opts: &cogzilla_tiler::zarr::ZarrRenderOpts,
    spec: &ZarrRenderSpec,
    fmt: OutputFormat,
    content_type: &str,
    custom_algorithm: cogzilla_tiler::CustomAlgorithmInvocation,
) -> RenderPlan {
    let style = match &spec.expr {
        Some(prog) => RenderStyle::ExprVm {
            prog: prog.clone(),
            rescale: opts.rescale.unwrap_or((0.0, 1.0)),
            colormap: opts.colormap,
        },
        None => RenderStyle::SingleBand {
            band_1based: 1,
            rescale: opts.rescale.unwrap_or((0.0, 255.0)),
            colormap: opts.colormap,
        },
    };
    let format = if content_type == crate::http::format::GEOTIFF_CONTENT_TYPE {
        TilerOutputFormat::GeoTiff(cogzilla_tiler::GeoTiffWriteOptions::default())
    } else {
        TilerOutputFormat::Raster(fmt)
    };
    RenderPlan {
        style,
        format,
        resample: opts.resample,
        unscale: opts.unscale,
        nodata_override: opts.nodata,
        return_mask: opts.return_mask,
        buffer_px: 0,
        custom_colormap: spec.custom_cmap.clone(),
        custom_algorithm: Some(custom_algorithm),
        color_formula: spec.color_formula.clone(),
        ortho: Default::default(),
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn render_zarr_via_reader(
    reader: &ServerZarrReader,
    grid: &ZarrRenderGrid<'_>,
    poly_mask: Option<&crate::stats::PolygonMask>,
    opts: &ZarrRenderOpts,
    spec: ZarrRenderSpec,
    fmt: OutputFormat,
    content_type: &'static str,
    custom_algorithm: Option<cogzilla_tiler::CustomAlgorithmInvocation>,
) -> Result<Bytes, TilerError> {
    let ZarrRenderGrid {
        dst_crs,
        dst_bounds,
        dst_epsg,
        out_w,
        out_h,
    } = *grid;
    if let Some(inv) = custom_algorithm
        && poly_mask.is_none()
    {
        let plan = build_zarr_custom_alg_plan(opts, &spec, fmt, content_type, inv);
        let geobox = GeoBox::from_bbox(dst_bounds, dst_crs.clone(), out_w, out_h)
            .map_err(|e| invalid(e.to_string()))?;
        return Ok(reader.render(&geobox, &plan).await?.bytes);
    }
    if fmt == OutputFormat::RawF32 && content_type == "application/octet-stream" {
        return Ok(reader
            .render_raw_f32(
                dst_crs, dst_bounds, dst_epsg, out_w, out_h, poly_mask, opts, spec,
            )
            .await?);
    }
    let out = if poly_mask.is_none()
        && let Some(plan) = try_zarr_plan(reader, opts, &spec, fmt, dst_epsg)
    {
        let geobox = GeoBox::from_bbox(dst_bounds, dst_crs.clone(), out_w, out_h)
            .map_err(|e| invalid(e.to_string()))?;
        reader.render(&geobox, &plan).await?
    } else {
        reader
            .render_rect(
                dst_crs,
                dst_bounds,
                dst_epsg,
                out_w,
                out_h,
                poly_mask,
                opts,
                &spec,
                fmt,
                content_type,
            )
            .await?
    };
    debug_assert_ne!(out.path, RenderPath::Generic);
    Ok(out.bytes)
}

#[cfg(test)]
pub(super) fn encode_zarr_plane(
    plane: &[f32],
    dims: (u32, u32),
    dst_bounds: [f64; 4],
    dst_epsg: u16,
    q: &ZarrQuery,
    spec: &ZarrRenderSpec,
    fmt: OutputFormat,
) -> Bytes {
    cogzilla_tiler::zarr::encode_zarr_plane_typed(
        plane,
        dims.0,
        dims.1,
        dst_bounds,
        dst_epsg,
        &q.to_render_opts(),
        spec,
        fmt,
        cogzilla_tiler::SampleType::Float32,
        false,
    )
    .expect("test Zarr plane encodes")
}

#[derive(Debug, Clone, Copy)]
pub(super) struct ZarrTileReq<'a> {
    pub(super) path: &'a str,
    pub(super) tms_id: &'a str,
    pub(super) zs: &'a str,
    pub(super) xs: &'a str,
    pub(super) ys: &'a str,
    pub(super) raw_query: &'a str,
    pub(super) if_none_match: Option<&'a str>,
}

pub(super) async fn handle_tile(
    engine: &Arc<TileEngine>,
    q: &ZarrQuery,
    req: &ZarrTileReq<'_>,
) -> Result<Response<Full<Bytes>>, TilerError> {
    let ZarrTileReq {
        path,
        tms_id,
        zs,
        xs,
        ys,
        raw_query,
        if_none_match,
    } = *req;
    let tms = require_tms(tms_id)?;
    let Some((z, x, y, scale_opt, ext_opt)) = parse_tile_path(zs, xs, ys) else {
        return Err(ZarrError::InvalidSelection {
            detail: format!("invalid tile coordinate z={zs} x={xs} y={ys}"),
        }
        .into());
    };

    let Some(matrix) = tms.matrix(z) else {
        return Err(ZarrError::NotFound {
            key: format!("tile {z}/{x}/{y} is out of matrix bounds for {tms_id}"),
        }
        .into());
    };

    let tile_size = resolve_zarr_tile_size(q, tms_id, matrix.tile_width, scale_opt)?;
    // Before any dispatch: every raster path (vector fields included) renders `out_dim` pixels.
    let out_dim = buffered_tile_dim(
        tile_size,
        q.common.buffer,
        crate::config::Config::global().max_tilesize.max(4096),
        tms_id,
    )?;
    if let Some((alg, vars)) = super::vector_field::vector_request(q)? {
        let Some(tile_bounds) = tms.tile_bounds(z, x, y, q.common.buffer, tile_size) else {
            return Err(ZarrError::NotFound {
                key: format!("tile {z}/{x}/{y} is out of matrix bounds for {tms_id}"),
            }
            .into());
        };
        let dst_crs = tms.crs_model().map_err(|e| ZarrError::UnsupportedCrs {
            crs: tms_id.to_string(),
            detail: e.to_string(),
        })?;
        let (body, ct, token) = super::vector_field::render_vector_rect(
            engine,
            q,
            alg,
            &vars,
            &dst_crs,
            tms_is_crs84(tms_id),
            tile_bounds,
            (out_dim, out_dim),
            ext_opt,
        )
        .await?;
        engine.stats.tiles_served.fetch_add(1, Ordering::Relaxed);
        let etag_key = format!("zarr:vector:{path}?{raw_query}#{token}");
        let mut resp = zarr_binary_ok(body, ct, None, Some(&etag_key), if_none_match);
        crate::http::responses::attach_geo_headers(
            &mut resp,
            tile_bounds,
            u16::try_from(tms.epsg).ok(),
            tms_id == "WorldCRS84Quad",
        );
        return Ok(resp);
    }

    q.validate_single_band_bidx()?;
    let render_spec = zarr_render_spec_from_query(q)?;
    let vector_fmt = ext_opt.and_then(cogzilla_tiler::vector::VectorTileFormat::from_ext);
    let raster_fmt = if vector_fmt.is_none() {
        Some(parse_output_format(ext_opt, q)?)
    } else {
        None
    };

    let Some(tile_bounds) = tms.tile_bounds(z, x, y, q.common.buffer, tile_size) else {
        return Err(ZarrError::NotFound {
            key: format!("tile {z}/{x}/{y} is out of matrix bounds for {tms_id}"),
        }
        .into());
    };
    let dst_crs = tms.crs_model().map_err(|e| ZarrError::UnsupportedCrs {
        crs: tms_id.to_string(),
        detail: e.to_string(),
    })?;

    let reader = open_zarr_reader_for_tile(engine, q, &dst_crs, tile_bounds, out_dim).await?;
    let (resample, resample_named) =
        q.resample_for(&reader.asset.geo.crs.model, &dst_crs, tms_is_crs84(tms_id));
    let revision = reader.asset.revision.clone();
    // Bypass Tier-0 encoded-tile retention for local filesystem Zarr stores so in-place
    // chunk-only writes (`to_zarr(region=...)`) take effect immediately without stale ETags.
    let cache_ready = !revision.is_local_mutable();
    let rev_key = revision.cache_scope_key();
    let cache_key = format!("{path}?{raw_query}#{rev_key}");
    // Only an ordinary store holds all of its chunks. Reference and virtual stores, which have
    // no data generation, read files this route cannot name.
    let cache_key = if revision.data_generation().is_some() {
        TileKey::scoped(cache_key, q.common.urls.last())
    } else {
        cache_key.into()
    };

    if let Some(vfmt) = vector_fmt {
        let spec = zarr_contour_spec(q)?;
        let mode = cogzilla_tiler::vector::VectorExtractMode::from_tile_algorithm(
            q.common.algorithm.as_deref(),
        )
        .map_err(|e| invalid(e.to_string()))?;
        let out_epsg = q.dst_crs.unwrap_or(4326);
        let out_crs =
            CrsModel::from_epsg(u32::from(out_epsg)).map_err(|e| ZarrError::UnsupportedCrs {
                crs: format!("EPSG:{out_epsg}"),
                detail: e.to_string(),
            })?;
        let mode_rs = if resample_named {
            resample
        } else if mode == cogzilla_tiler::vector::VectorExtractMode::Polygonize {
            ResampleMode::Nearest
        } else {
            ResampleMode::Bilinear
        };
        let plan = super::super::contours::build_vector_tile_plan(
            tms,
            tms_id,
            TileCoord::new(z, x, y),
            tile_size,
            q.common.algorithm.as_deref(),
            spec,
            mode_rs,
            q.buffer_explicit(),
            q.common.buffer,
            vfmt,
        )
        .map_err(|e| invalid(e.to_string()))?;
        let cache_policy = crate::tile_cache::CachePolicy::from_cache_ready(cache_ready);
        let rendered = engine
            .tile_cache
            .get_or_render_keyed(cache_key, cache_policy, || async {
                let vals = reader
                    .render_scalar_values(
                        &dst_crs,
                        plan.render_bbox,
                        plan.sample_w,
                        plan.sample_h,
                        &q.to_render_opts(),
                        render_spec,
                        Some(plan.resample),
                    )
                    .await?;
                super::super::contours::encode_vector_tile_bytes(
                    &plan, vals, &dst_crs, &out_crs, vfmt,
                )
            })
            .await;
        engine.stats.tiles_served.fetch_add(1, Ordering::Relaxed);
        return Ok(match rendered {
            Ok(cached) => zarr_binary_ok(
                cached.bytes,
                cached.content_type,
                cached.etag,
                None,
                if_none_match,
            ),
            Err(e) => crate::http::responses::error_to_full_http_response(&e),
        });
    }

    let (fmt, content_type) = match raster_fmt {
        Some(pair) => pair,
        None => parse_output_format(ext_opt, q)?,
    };
    let cache_policy = crate::tile_cache::CachePolicy::from_cache_ready(cache_ready);
    let rendered = engine
        .tile_cache
        .get_or_render_keyed(cache_key, cache_policy, || async {
            let (mut opts, auto_etag) =
                resolve_zarr_auto_rescale(engine, &reader, q, &render_spec).await?;
            opts.resample = resample;
            let bytes = if let Some(inv) = q.common.custom_algorithm_invocation() {
                let plan = build_zarr_custom_alg_plan(&opts, &render_spec, fmt, content_type, inv);
                let geobox = GeoBox::from_bbox(tile_bounds, dst_crs.clone(), out_dim, out_dim)
                    .map_err(|e| invalid(e.to_string()))?;
                reader.render(&geobox, &plan).await?.bytes
            } else if fmt == OutputFormat::RawF32 && content_type == "application/octet-stream" {
                reader
                    .render_raw_f32(
                        &dst_crs,
                        tile_bounds,
                        u16::try_from(tms.epsg).unwrap_or(0),
                        out_dim,
                        out_dim,
                        None,
                        &opts,
                        render_spec,
                    )
                    .await?
            } else {
                let out = if tile_size != 256
                    && let Some(plan) = try_zarr_plan(
                        &reader,
                        &opts,
                        &render_spec,
                        fmt,
                        u16::try_from(tms.epsg).unwrap_or(0),
                    ) {
                    let geobox = GeoBox::from_bbox(tile_bounds, dst_crs.clone(), out_dim, out_dim)
                        .map_err(|e| invalid(e.to_string()))?;
                    reader.render(&geobox, &plan).await?
                } else {
                    reader
                        .render_tile_raster(
                            tms_id,
                            u16::try_from(tms.epsg).unwrap_or(0),
                            TileCoord::new(z, x, y),
                            &dst_crs,
                            tile_bounds,
                            tile_size,
                            out_dim,
                            q.common.buffer,
                            &opts,
                            &render_spec,
                            fmt,
                            content_type,
                        )
                        .await?
                };
                debug_assert_ne!(out.path, RenderPath::Generic);
                out.bytes
            };
            Ok((bytes, content_type, auto_etag))
        })
        .await;

    engine.stats.tiles_served.fetch_add(1, Ordering::Relaxed);
    let mut cached = rendered?;
    if revision.is_chunk_immutable() {
        cached.etag = Some(crate::tile_cache::compute_tile_etag(
            Some(&rev_key),
            &cached.bytes,
        ));
    }
    let mut resp = zarr_binary_ok(
        cached.bytes,
        cached.content_type,
        cached.etag,
        None,
        if_none_match,
    );
    crate::http::responses::attach_geo_headers(
        &mut resp,
        tile_bounds,
        u16::try_from(tms.epsg).ok(),
        tms_id == "WorldCRS84Quad",
    );
    Ok(resp)
}

pub(super) async fn handle_get_contours(
    engine: &Arc<TileEngine>,
    q: &ZarrQuery,
    raw_query: &str,
    if_none_match: Option<&str>,
) -> Result<Response<Full<Bytes>>, TilerError> {
    q.validate_single_band_bidx()?;
    let contour_spec = zarr_contour_spec(q)?;
    let reader = open_zarr_reader(engine, q, true, true).await?;
    let render_spec = zarr_render_spec_from_query(q)?;

    let mode_extract = cogzilla_tiler::vector::VectorExtractMode::from_contours_route_algorithm(
        q.common.algorithm.as_deref(),
    )
    .map_err(|e| invalid(e.to_string()))?;
    let vfmt = match q.common.format_param.as_deref().map(str::trim) {
        None | Some("") => cogzilla_tiler::vector::VectorTileFormat::GeoJson,
        Some(ext) => cogzilla_tiler::vector::VectorTileFormat::from_ext(ext).ok_or_else(|| {
            ZarrError::InvalidSelection {
                detail: format!("unsupported /contours format '{ext}' (use geojson, mvt, or pbf)"),
            }
        })?,
    };
    let (dst_crs, dst_epsg, dst_bounds) = resolve_zarr_contours_bounds(
        &reader.asset.geo,
        q.common.bbox_param,
        q.common.bbox_crs.as_ref(),
        q.coord_crs,
        q.dst_crs,
    )?;
    let info = reader.info();
    let (out_w, out_h) = compute_contour_grid_dims(
        info.width,
        info.height,
        dst_bounds,
        q.common.width,
        q.common.height,
        q.max_size(),
    )?;
    let (resample, resample_named) = q.resample_for(&reader.asset.geo.crs.model, &dst_crs, false);
    let resample = if resample_named {
        resample
    } else if mode_extract == cogzilla_tiler::vector::VectorExtractMode::Polygonize {
        ResampleMode::Nearest
    } else {
        ResampleMode::Bilinear
    };
    let plan_fmt = match vfmt {
        cogzilla_tiler::vector::VectorTileFormat::GeoJson => TilerOutputFormat::GeoJson,
        cogzilla_tiler::vector::VectorTileFormat::Mvt => TilerOutputFormat::Mvt,
    };
    let geobox =
        GeoBox::from_bbox(dst_bounds, dst_crs, out_w, out_h).map_err(|e| invalid(e.to_string()))?;
    let plan = RenderPlan {
        style: RenderStyle::Vector {
            band_1based: 1,
            math: render_spec.expr,
            mode: mode_extract,
            spec: contour_spec,
            mvt_extent: 4096,
            mvt_buffer: 0,
            corner_lattice: false,
        },
        format: plan_fmt,
        resample,
        unscale: q.common.unscale,
        nodata_override: q.common.nodata,
        return_mask: q.common.return_mask,
        buffer_px: 0,
        custom_colormap: None,
        custom_algorithm: None,
        color_formula: None,
        ortho: Default::default(),
    };
    let out = reader
        .render_vector_in_crs(&geobox, &plan, &geobox.crs)
        .await?;
    debug_assert_ne!(out.path, RenderPath::Generic);

    let etag_key = format!(
        "zarr:contours:{out_w}x{out_h}?{raw_query}#{}",
        reader.asset.revision.stable_etag_token()
    );
    let mut resp = zarr_binary_ok(
        out.bytes,
        vfmt.content_type(),
        None,
        Some(&etag_key),
        if_none_match,
    );
    crate::http::responses::attach_geo_headers(&mut resp, dst_bounds, Some(dst_epsg), false);
    Ok(resp)
}

pub(super) async fn handle_point(
    engine: &Arc<TileEngine>,
    q: &ZarrQuery,
    coords: &str,
) -> Result<Response<Full<Bytes>>, TilerError> {
    if let Some(ref alg) = q.common.algorithm {
        return Err(invalid(format!("algorithm '{alg}' is not supported on /zarr/point")).into());
    }
    if let Some(ref msg) = q.common.complex_mode_error {
        return Err(invalid(msg.clone()).into());
    }
    if let Some(raw_expr) = q.common.expr_raw.as_deref() {
        // Validate syntax and reject spatial operators before opening the store.
        let _ = compile_zarr_pointwise_expressions(raw_expr, usize::MAX)?;
    }
    let (px, py) = parse_lon_lat_pair(coords, "/zarr/point/{lon},{lat}")?;
    let reader = open_zarr_reader(engine, q, true, false).await?;
    let bands = resolve_zarr_band_selections(&reader, q)?;
    let pt = reader
        .point_zarr_bands_scalar(
            px,
            py,
            q.coord_crs,
            q.common.unscale,
            q.common.nodata_scalar(),
            q.common.complex_mode,
            &bands,
            q.common.expr_raw.as_deref(),
        )
        .await?;
    Ok(json_ok(&pt, "application/json"))
}

#[derive(Debug, Clone, Copy)]
struct RectReqMeta<'a> {
    ext: Option<&'a str>,
    raw_query: &'a str,
    if_none_match: Option<&'a str>,
    etag_prefix: &'a str,
}

async fn handle_rect_common(
    engine: &Arc<TileEngine>,
    q: &ZarrQuery,
    meta: &RectReqMeta<'_>,
    target: Option<(CrsModel, u16, [f64; 4])>,
    dims: Option<(u32, u32)>,
) -> Result<Response<Full<Bytes>>, TilerError> {
    let RectReqMeta {
        ext,
        raw_query,
        if_none_match,
        etag_prefix,
    } = *meta;
    if let Some((alg, vars)) = super::vector_field::vector_request(q)? {
        let Some((crs, epsg, bounds)) = target else {
            return Err(ZarrError::InvalidSelection {
                detail: format!("algorithm '{alg}' renders on /zarr/tiles and /zarr/bbox"),
            }
            .into());
        };
        let (w, h) = match dims {
            Some(dims) => dims,
            None => {
                // The pair is on one grid, so either variable sizes the window.
                let mut first = q.clone();
                first.common.algorithm = None;
                first.zp.variables.clear();
                first.zp.variable = Some(vars[0].clone());
                let reader = open_zarr_reader(engine, &first, true, false).await?;
                window_dims(q, &reader, &crs, bounds)?
            }
        };
        let (body, ct, token) = super::vector_field::render_vector_rect(
            engine,
            q,
            alg,
            &vars,
            &crs,
            false,
            bounds,
            (w, h),
            ext,
        )
        .await?;
        let etag_key = format!("{etag_prefix}:{w}x{h}?{raw_query}#{token}");
        let mut resp = zarr_binary_ok(body, ct, None, Some(&etag_key), if_none_match);
        crate::http::responses::attach_geo_headers(
            &mut resp,
            bounds,
            (epsg != 0).then_some(epsg),
            false,
        );
        return Ok(resp);
    }
    q.validate_single_band_bidx()?;
    let render_spec = zarr_render_spec_from_query(q)?;
    let (fmt, content_type) = parse_output_format(ext, q)?;
    let reader = open_zarr_reader(engine, q, true, false).await?;
    let (mut opts, auto_etag) = resolve_zarr_auto_rescale(engine, &reader, q, &render_spec).await?;
    let (dst_crs, dst_epsg, dst_bounds, (out_w, out_h)) = match target {
        Some((crs, epsg, bounds)) => {
            let wh = match dims {
                Some(dims) => dims,
                None => window_dims(q, &reader, &crs, bounds)?,
            };
            (crs, epsg, bounds, wh)
        }
        None => {
            let info = reader.info();
            let wh = if dims.is_none() && (q.common.width.is_some() || q.common.height.is_some()) {
                cogzilla_tiler::plan::dims::resolve_query_dims(
                    info.width,
                    info.height,
                    q.common.width,
                    q.common.height,
                )
            } else {
                cogzilla_tiler::zarr::compute_preview_dims(
                    info.width,
                    info.height,
                    dims,
                    q.max_size(),
                )
            };
            let crs = &reader.asset.geo.crs;
            let dst_epsg = crs
                .epsg
                .unwrap_or_else(|| if crs.model.is_geographic() { 4326 } else { 0 });
            (
                crs.model.clone(),
                u16::try_from(dst_epsg).unwrap_or(0),
                reader.asset.geo.bounds,
                wh,
            )
        }
    };
    opts.resample = q
        .resample_for(&reader.asset.geo.crs.model, &dst_crs, false)
        .0;
    let stable_val = reader.asset.revision.stable_etag_token();
    let etag_key = match auto_etag {
        Some(tag) => {
            format!("{etag_prefix}:{out_w}x{out_h}?{raw_query}#{stable_val}|{tag}")
        }
        None => format!("{etag_prefix}:{out_w}x{out_h}?{raw_query}#{stable_val}"),
    };
    let body = render_zarr_via_reader(
        &reader,
        &ZarrRenderGrid {
            dst_crs: &dst_crs,
            dst_bounds,
            dst_epsg,
            out_w,
            out_h,
        },
        None,
        &opts,
        render_spec,
        fmt,
        content_type,
        q.common.custom_algorithm_invocation(),
    )
    .await?;
    let mut resp = zarr_binary_ok(body, content_type, None, Some(&etag_key), if_none_match);
    crate::http::responses::attach_geo_headers(
        &mut resp,
        dst_bounds,
        (dst_epsg != 0).then_some(dst_epsg),
        false,
    );
    Ok(resp)
}

/// Output size of a `/zarr/bbox` or `/zarr/feature` request without `{width}x{height}` in its
/// path: the `/cog` rule on the array's native grid (the mean spacing of an irregular one).
pub(super) fn window_dims(
    q: &ZarrQuery,
    reader: &ServerZarrReader,
    dst_crs: &CrsModel,
    dst_bounds: [f64; 4],
) -> Result<(u32, u32), TilerError> {
    let (w, h) = (q.common.width, q.common.height);
    if let (Some(w), Some(h)) = (w, h) {
        return Ok((w.clamp(1, 4096), h.clamp(1, 4096)));
    }
    let geo = &reader.asset.geo;
    let grid = match geo.regular_affine() {
        Some(&affine) => GeoBox::new(geo.crs.model.clone(), affine, geo.width, geo.height),
        None => GeoBox::from_bbox(geo.bounds, geo.crs.model.clone(), geo.width, geo.height),
    }
    .map_err(|e| invalid(e.to_string()))?;
    Ok(shared_grid_window_dims(
        &grid,
        dst_crs,
        cogzilla_tiler::geo::bbox_to_wgs84(dst_bounds, Some(dst_crs))?,
        dst_bounds,
        q.max_size().unwrap_or(0),
        w,
        h,
    ))
}

pub(super) async fn handle_preview(
    engine: &Arc<TileEngine>,
    q: &ZarrQuery,
    dims: Option<(u32, u32)>,
    ext: Option<&str>,
    raw_query: &str,
    if_none_match: Option<&str>,
) -> Result<Response<Full<Bytes>>, TilerError> {
    handle_rect_common(
        engine,
        q,
        &RectReqMeta {
            ext,
            raw_query,
            if_none_match,
            etag_prefix: "zarr:preview",
        },
        None,
        dims,
    )
    .await
}

pub(super) async fn handle_bbox(
    engine: &Arc<TileEngine>,
    q: &ZarrQuery,
    bbox_str: &str,
    dims: Option<(u32, u32)>,
    ext: Option<&str>,
    raw_query: &str,
    if_none_match: Option<&str>,
) -> Result<Response<Full<Bytes>>, TilerError> {
    let target = resolve_zarr_bbox_request(bbox_str, q.coord_crs, q.dst_crs)?;
    let prefix = format!("zarr:bbox:{bbox_str}");
    handle_rect_common(
        engine,
        q,
        &RectReqMeta {
            ext,
            raw_query,
            if_none_match,
            etag_prefix: &prefix,
        },
        Some(target),
        dims,
    )
    .await
}

#[cfg(test)]
mod tests;
