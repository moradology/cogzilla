//! Thin HTTP handlers for Zarr tiles, vector tiles, contours, point, preview, and bbox routes,
//! backed by [`ZarrReader`](cogzilla_tiler::ZarrReader) (`DatasetReader`).

use std::sync::Arc;
use std::sync::atomic::Ordering;

use bytes::Bytes;
use cogzilla_tiler::deps::kernel::{ColormapName, OutputFormat, ResampleMode};
use cogzilla_tiler::deps::proj::{CrsModel, TileCoord};
use cogzilla_tiler::deps::raster::ComplexMode;
use cogzilla_tiler::zarr::{
    ZarrAlg, ZarrBandSelection, ZarrRenderSpec, compile_zarr_pointwise_expressions,
    compute_contour_grid_dims, eval_scalar_plane_expr_f64, parse_lon_lat_pair,
    resolve_zarr_bbox_request, resolve_zarr_contours_bounds,
};
#[cfg(test)]
pub(super) use cogzilla_tiler::zarr::reproject_bbox_between_crs;
use cogzilla_tiler::{
    DatasetReader, RenderPath, RenderPlan, RenderStyle, TilerError, TilerOutputFormat,
};
use cogzilla_tiler::deps::tms::GeoBox;
use cogzilla_tiler::deps::zarr::ZarrError;
use http_body_util::Full;
use hyper::Response;

use crate::engine::TileEngine;

use crate::http::parsing::{parse_u32_like, parse_u8_like, parse_y_scale_ext};
use super::metadata::require_tms;
use super::query::{
    ZarrQuery, open_zarr_reader, open_zarr_reader_for_tile, parse_output_format,
    resolve_zarr_band_selections, zarr_contour_spec, zarr_render_spec_from_query,
};
use crate::http::responses::json_full_ok as json_ok;
use super::routes::{binary_ok_from_cached_tile, binary_ok_with_etag};
use super::ServerZarrReader;

fn io_err_to_zarr_err(io_e: &cogzilla_tiler::deps::io::IoError) -> ZarrError {
    let msg = io_e.to_string();
    match crate::http::responses::classify_io_error(io_e) {
        crate::http::HttpErrorClass::NotFound => ZarrError::NotFound { key: msg },
        crate::http::HttpErrorClass::Forbidden => match io_e.root() {
            cogzilla_tiler::deps::io::IoError::HttpStatus { status, .. } => {
                ZarrError::UpstreamRefused {
                    key: msg,
                    status: *status,
                }
            }
            _ => ZarrError::Forbidden(msg),
        },
        crate::http::HttpErrorClass::UpstreamTimeout => ZarrError::UpstreamTimeout {
            key: String::new(),
            detail: msg,
        },
        crate::http::HttpErrorClass::NotImplemented => {
            ZarrError::UnsupportedOperation { detail: msg }
        }
        crate::http::HttpErrorClass::UpstreamFault | crate::http::HttpErrorClass::Internal => {
            ZarrError::UpstreamError {
                key: String::new(),
                detail: msg,
            }
        }
        crate::http::HttpErrorClass::ClientFault
        | crate::http::HttpErrorClass::PayloadTooLarge => ZarrError::InvalidSelection { detail: msg },
    }
}

fn tiler_err_to_zarr_err_ref(err: &TilerError) -> ZarrError {
    match err {
        TilerError::Shared(inner) => tiler_err_to_zarr_err_ref(inner),
        TilerError::Zarr(z) => match crate::http::zarr::classify_zarr_error(z) {
            crate::http::HttpErrorClass::NotFound => ZarrError::NotFound { key: z.to_string() },
            crate::http::HttpErrorClass::Forbidden => match z {
                ZarrError::UpstreamRefused { key, status } => ZarrError::UpstreamRefused {
                    key: key.clone(),
                    status: *status,
                },
                _ => ZarrError::Forbidden(z.to_string()),
            },
            crate::http::HttpErrorClass::UpstreamTimeout => ZarrError::UpstreamTimeout {
                key: String::new(),
                detail: z.to_string(),
            },
            crate::http::HttpErrorClass::NotImplemented => ZarrError::UnsupportedOperation {
                detail: z.to_string(),
            },
            crate::http::HttpErrorClass::UpstreamFault | crate::http::HttpErrorClass::Internal => {
                ZarrError::UpstreamError {
                    key: String::new(),
                    detail: z.to_string(),
                }
            }
            crate::http::HttpErrorClass::ClientFault
            | crate::http::HttpErrorClass::PayloadTooLarge => ZarrError::InvalidSelection {
                detail: z.to_string(),
            },
        },
        TilerError::NotFound(key) => ZarrError::NotFound { key: key.clone() },
        TilerError::NotImplemented(detail) => ZarrError::UnsupportedOperation {
            detail: detail.clone(),
        },
        TilerError::BadGateway(detail) => ZarrError::UpstreamError {
            key: String::new(),
            detail: detail.clone(),
        },
        TilerError::RequestTimeout(detail) => ZarrError::UpstreamTimeout {
            key: String::new(),
            detail: detail.clone(),
        },
        TilerError::Io(io_e) => io_err_to_zarr_err(io_e),
        TilerError::BadRequest(detail) | TilerError::PayloadTooLarge(detail) => {
            ZarrError::InvalidSelection {
                detail: detail.clone(),
            }
        }
        TilerError::Proj(e) => ZarrError::UnsupportedCrs {
            crs: String::new(),
            detail: e.to_string(),
        },
        TilerError::Tms(e @ cogzilla_tiler::deps::tms::TmsError::UnknownTileMatrixSet(_)) => ZarrError::NotFound {
            key: e.to_string(),
        },
        TilerError::Tms(e) => ZarrError::InvalidSelection {
            detail: e.to_string(),
        },
        other => ZarrError::InvalidSelection {
            detail: other.to_string(),
        },
    }
}

pub(super) fn tiler_err_to_zarr_err(err: TilerError) -> ZarrError {
    match err {
        TilerError::Zarr(z) => z,
        TilerError::Shared(inner) => match Arc::try_unwrap(inner) {
            Ok(owned) => tiler_err_to_zarr_err(owned),
            Err(shared) => tiler_err_to_zarr_err_ref(&shared),
        },
        other => tiler_err_to_zarr_err_ref(&other),
    }
}

pub(super) async fn resolve_zarr_auto_rescale(
    engine: &TileEngine,
    reader: &ServerZarrReader,
    q: &ZarrQuery,
) -> Result<(ZarrQuery, Option<String>), ZarrError> {
    let mut q_res = q.clone();
    let sel_var = reader.asset.selected_variable();
    let auto_etag = match &reader.selection {
        ZarrBandSelection::Single(_) => {
            crate::stats::auto_rescale::resolve_zarr_rescale(
                engine,
                &reader.asset.store,
                &reader.hierarchy,
                &sel_var,
                &mut q_res.rescale,
                &crate::stats::auto_rescale::ZarrRescaleRequest {
                    group_path: q.zp.group.as_deref(),
                    variable: q.zp.variable.as_deref(),
                    band_idx: reader.selection.single_band_idx(),
                    expression: q.common.expr_raw.as_deref(),
                    algorithm: q.common.algorithm.as_deref(),
                    threshold: q.common.threshold,
                    unscale: q.common.unscale,
                    nodata: q.common.nodata,
                    validator: &reader.asset.validator,
                },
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

fn try_build_zarr_render_plan(
    reader: &ServerZarrReader,
    q: &ZarrQuery,
    spec: &ZarrRenderSpec,
    fmt: OutputFormat,
    dst_epsg: u16,
) -> Option<RenderPlan> {
    if !matches!(
        fmt,
        OutputFormat::Png
            | OutputFormat::Webp { .. }
            | OutputFormat::Jpeg { .. }
            | OutputFormat::RawRgba
    ) || !matches!(dst_epsg, 3857 | 4326)
    {
        return None;
    }

    let style = match (&spec.alg, &spec.expr) {
        (
            Some(ZarrAlg::DemStencil {
                alg,
                default_rescale,
                default_cmap,
            }),
            math,
        ) => {
            let rescale = q.rescale.and_then(|r| r.as_numeric()).unwrap_or(*default_rescale);
            let colormap = if q.common.colormap_explicit {
                q.common.colormap
            } else {
                default_cmap.unwrap_or(q.common.colormap)
            };
            RenderStyle::Dem {
                band_1based: 1,
                algorithm: *alg,
                rescale,
                colormap,
                math: math.clone(),
            }
        }
        (
            Some(ZarrAlg::ShadedRelief {
                alg,
                default_rescale,
            }),
            math,
        ) => {
            let rescale = q.rescale.and_then(|r| r.as_numeric()).unwrap_or(*default_rescale);
            let colormap = if q.common.colormap_explicit {
                q.common.colormap
            } else {
                ColormapName::from_str_opt("terrain").unwrap_or(ColormapName::Viridis)
            };
            RenderStyle::Dem {
                band_1based: 1,
                algorithm: *alg,
                rescale,
                colormap,
                math: math.clone(),
            }
        }
        (Some(ZarrAlg::TerrainRgb(alg)), math) => RenderStyle::Terrain {
            band_1based: 1,
            algorithm: *alg,
            math: math.clone(),
        },
        (Some(ZarrAlg::Speckle(alg)), None) => {
            let def_r = if alg.to_db() { (-25.0, 0.0) } else { (0.0, 0.5) };
            let r = q.rescale.and_then(|r| r.as_numeric()).unwrap_or(def_r);
            RenderStyle::Speckle {
                bands_1based: vec![1],
                algorithm: *alg,
                post: None,
                rescale_min: [r.0; 3],
                rescale_max: [r.1; 3],
                colormap: q.common.colormap,
            }
        }
        (Some(_), _) => return None,
        (None, Some(prog)) => RenderStyle::ExprVm {
            prog: prog.clone(),
            rescale: q.rescale.and_then(|r| r.as_numeric()).unwrap_or((0.0, 255.0)),
            colormap: q.common.colormap,
        },
        (None, None)
            if (reader.asset.dtype.is_complex() && !reader.selection.is_temporal())
                || q.common.complex_mode.is_some() =>
        {
            let mode = q.common.complex_mode.unwrap_or(ComplexMode::Amplitude);
            let rescale = q
                .rescale
                .and_then(|r| r.as_numeric())
                .unwrap_or_else(|| mode.default_rescale());
            let colormap = if !q.common.colormap_explicit && mode == ComplexMode::Phase {
                ColormapName::from_str_opt("twilight").unwrap_or(ColormapName::Viridis)
            } else {
                q.common.colormap
            };
            RenderStyle::Complex {
                band_1based: 1,
                mode,
                rescale,
                colormap,
            }
        }
        (None, None) => RenderStyle::SingleBand {
            band_1based: 1,
            rescale: q.rescale.and_then(|r| r.as_numeric()).unwrap_or((0.0, 255.0)),
            colormap: q.common.colormap,
        },
    };

    Some(RenderPlan {
        style,
        format: TilerOutputFormat::Raster(fmt),
        resample: q.zp.resample,
        unscale: q.common.unscale,
        nodata_override: q.common.nodata,
        return_mask: q.common.return_mask,
        buffer_px: 0,
        custom_colormap: spec.custom_cmap.clone(),
        color_formula: spec.color_formula.clone(),
        ortho: Default::default(),
    })
}

#[inline]
fn is_raw_f32_output(fmt: OutputFormat, content_type: &str) -> bool {
    fmt == OutputFormat::RawF32 && content_type == "application/octet-stream"
}

#[derive(Debug, Clone, Copy)]
pub(super) struct ZarrRenderGrid<'a> {
    pub(super) dst_crs: &'a CrsModel,
    pub(super) dst_bounds: [f64; 4],
    pub(super) dst_epsg: u16,
    pub(super) out_w: u32,
    pub(super) out_h: u32,
}

async fn render_zarr_raw_f32(
    reader: &ServerZarrReader,
    grid: &ZarrRenderGrid<'_>,
    poly_mask: Option<&crate::stats::PolygonMask>,
    q: &ZarrQuery,
    spec: &ZarrRenderSpec,
) -> Result<Bytes, ZarrError> {
    let ZarrRenderGrid { dst_crs, dst_bounds, dst_epsg, out_w, out_h } = *grid;
    if let Some(ZarrAlg::Vector(name)) = spec.alg {
        return Err(ZarrError::InvalidSelection {
            detail: format!(
                "algorithm '{name}' is only supported on vector outputs (.mvt, .pbf, .geojson, or /contours)"
            ),
        });
    }
    let opts = q.to_render_opts();
    let (mut plane, rem_spec, halo) = reader
        .render_scalar_plane(dst_crs, dst_bounds, out_w, out_h, &opts, spec.clone(), None)
        .await?;
    let w = out_w as usize;
    let h = out_h as usize;
    let rw = w + 2 * halo;
    if let Some(mask) = poly_mask {
        let dx = (dst_bounds[2] - dst_bounds[0]) / (out_w.max(1) as f64);
        let dy = (dst_bounds[3] - dst_bounds[1]) / (out_h.max(1) as f64);
        for row in 0..h {
            let y = dst_bounds[3] - (row as f64 + 0.5) * dy;
            for col in 0..w {
                let x = dst_bounds[0] + (col as f64 + 0.5) * dx;
                let (lon, lat) = dst_crs.to_lonlat_deg(x, y);
                if !mask.contains(lon, lat) {
                    plane[(row + halo) * rw + (col + halo)] = f32::NAN;
                }
            }
        }
    }
    if rem_spec.alg.is_none() {
        let final_plane: Vec<f32> = if let Some(prog) = rem_spec.expr.as_ref() {
            plane
                .iter()
                .map(|&v| if v.is_finite() { prog.eval(&[v]) } else { f32::NAN })
                .collect()
        } else {
            plane
        };
        return Ok(Bytes::from(cogzilla_tiler::zarr::f32_plane_to_le_bytes(
            &final_plane,
        )));
    }
    let mut npy_opts = opts;
    npy_opts.return_mask = false;
    let npy = cogzilla_tiler::zarr::encode_zarr_plane_with_halo_typed(
        &plane,
        out_w,
        out_h,
        halo,
        dst_bounds,
        dst_epsg,
        &npy_opts,
        &rem_spec,
        OutputFormat::Npy,
        reader.asset.dtype,
        reader.selection.is_temporal(),
    );
    let data_start = npy.iter().position(|&b| b == b'\n').map_or(0, |p| p + 1);
    let hdr = std::str::from_utf8(&npy[..data_start]).unwrap_or("");
    if hdr.contains("'|u1'") {
        let floats: Vec<f32> = npy[data_start..].iter().map(|&b| f32::from(b)).collect();
        Ok(Bytes::from(cogzilla_tiler::zarr::f32_plane_to_le_bytes(
            &floats,
        )))
    } else {
        Ok(npy.slice(data_start..))
    }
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
    let tile_size = match scale_opt {
        Some(sc) if (1..=4).contains(&sc) => {
            let sz = sc.saturating_mul(base_tile_size);
            if sz > max_ts {
                return Err(ZarrError::InvalidSelection {
                    detail: format!(
                        "scaled tile size {sz} exceeds maximum ({max_ts}) for {tms_id}"
                    ),
                });
            }
            sz
        }
        Some(other) => {
            return Err(ZarrError::InvalidSelection {
                detail: format!("invalid tile scale @{other}x (expected 1..=4)"),
            });
        }
        None => {
            if q.common.has_explicit_tile_size() {
                q.zp.tilesize.unwrap_or(q.common.tile_size)
            } else {
                base_tile_size
            }
        }
    };
    if tile_size == 0 || tile_size > max_ts {
        return Err(ZarrError::InvalidSelection {
            detail: format!("tilesize {tile_size} out of allowed range 1..={max_ts}"),
        });
    }
    Ok(tile_size)
}

pub(super) async fn render_zarr_via_reader(
    reader: &ServerZarrReader,
    grid: &ZarrRenderGrid<'_>,
    poly_mask: Option<&crate::stats::PolygonMask>,
    q: &ZarrQuery,
    fmt: OutputFormat,
    content_type: &'static str,
) -> Result<Bytes, ZarrError> {
    let ZarrRenderGrid { dst_crs, dst_bounds, dst_epsg, out_w, out_h } = *grid;
    let spec = zarr_render_spec_from_query(q)?;
    if is_raw_f32_output(fmt, content_type) {
        return render_zarr_raw_f32(reader, grid, poly_mask, q, &spec).await;
    }
    let out = if poly_mask.is_none()
        && let Some(plan) = try_build_zarr_render_plan(reader, q, &spec, fmt, dst_epsg)
    {
        let geobox = GeoBox::from_bbox(dst_bounds, dst_crs.clone(), out_w, out_h)
            .map_err(|e| ZarrError::InvalidSelection { detail: e.to_string() })?;
        reader
            .render(&geobox, &plan)
            .await
            .map_err(tiler_err_to_zarr_err)?
    } else {
        reader
            .render_rect(
                dst_crs,
                dst_bounds,
                dst_epsg,
                out_w,
                out_h,
                poly_mask,
                &q.to_render_opts(),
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
        plane, dims.0, dims.1, dst_bounds, dst_epsg, &q.to_render_opts(), spec, fmt,
        cogzilla_tiler::deps::raster::SampleType::Float32, false,
    )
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
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let ZarrTileReq { path, tms_id, zs, xs, ys, raw_query, if_none_match } = *req;
    let tms = require_tms(tms_id)?;
    let (Some(z), Some(x), Some((y, scale_opt, ext_opt))) =
        (parse_u8_like(zs), parse_u32_like(xs), parse_y_scale_ext(ys))
    else {
        return Err(ZarrError::InvalidSelection {
            detail: format!("invalid tile coordinate z={zs} x={xs} y={ys}"),
        });
    };

    let Some(matrix) = tms.matrix(z) else {
        return Err(ZarrError::NotFound {
            key: format!("tile {z}/{x}/{y} is out of matrix bounds for {tms_id}"),
        });
    };

    let tile_size = resolve_zarr_tile_size(q, tms_id, matrix.tile_width, scale_opt)?;

    q.validate_single_band_bidx()?;
    let _spec = zarr_render_spec_from_query(q)?;
    let vector_fmt = ext_opt.and_then(cogzilla_tiler::vector::VectorTileFormat::from_ext);
    let raster_fmt = if vector_fmt.is_none() {
        Some(parse_output_format(ext_opt, q)?)
    } else {
        None
    };

    let out_dim = (tile_size as f32 + 2.0 * q.common.buffer).round() as u32;
    let max_buffered = crate::config::Config::global().max_tilesize.max(4096);
    if out_dim == 0 || out_dim > max_buffered {
        return Err(ZarrError::InvalidSelection {
            detail: format!(
                "buffered tile size {out_dim} (tile_size={tile_size}, buffer={}) exceeds maximum ({max_buffered}) for {tms_id}",
                q.common.buffer
            ),
        });
    }
    let Some(tile_bounds) = tms.tile_bounds(z, x, y, q.common.buffer, tile_size) else {
        return Err(ZarrError::NotFound {
            key: format!("tile {z}/{x}/{y} is out of matrix bounds for {tms_id}"),
        });
    };
    let dst_crs = tms.crs_model().map_err(|e| ZarrError::UnsupportedCrs {
        crs: tms_id.to_string(),
        detail: e.to_string(),
    })?;

    let reader = open_zarr_reader_for_tile(engine, q, &dst_crs, tile_bounds, out_dim).await?;
    let validator = reader.asset.validator.clone();
    // Bypass Tier-0 encoded-tile retention for local filesystem Zarr stores so in-place
    // chunk-only writes (`to_zarr(region=...)`) take effect immediately without stale ETags.
    let cache_ready = !validator.starts_with("fs:");
    let cache_key = format!("{path}?{raw_query}#{validator}");

    if let Some(vfmt) = vector_fmt {
        let spec = zarr_contour_spec(q)?;
        let mode = cogzilla_tiler::vector::VectorExtractMode::from_tile_algorithm(
            q.common.algorithm.as_deref(),
        )
        .map_err(|e| ZarrError::InvalidSelection { detail: e.to_string() })?;
        let out_epsg = q.dst_crs.unwrap_or(4326);
        let out_crs = CrsModel::from_epsg(out_epsg).map_err(|e| ZarrError::UnsupportedCrs {
            crs: format!("EPSG:{out_epsg}"),
            detail: e.to_string(),
        })?;
        let mode_rs = if q.resample_explicit() {
            q.zp.resample
        } else if mode == cogzilla_tiler::vector::VectorExtractMode::Polygonize {
            ResampleMode::Nearest
        } else {
            ResampleMode::Bilinear
        };
        let plan = super::super::contours::build_vector_tile_plan(
            tms, tms_id, TileCoord { z, x, y }, tile_size, q.common.algorithm.as_deref(), spec,
            mode_rs, q.buffer_explicit(), q.common.buffer, vfmt,
        )
        .map_err(|e| ZarrError::InvalidSelection { detail: e.to_string() })?;
        let cache_policy = if cache_ready {
            crate::tile_cache::CachePolicy::CacheAndCoalesce
        } else {
            crate::tile_cache::CachePolicy::CoalesceOnly
        };
        let rendered = engine
            .tile_cache
            .get_or_render_with_policy(cache_key, cache_policy, || async {
                let render_spec = zarr_render_spec_from_query(q)?;
                let (plane, render_spec, _) = reader
                    .render_scalar_plane(
                        &dst_crs,
                        plan.render_bbox,
                        plan.sample_w,
                        plan.sample_h,
                        &q.to_render_opts(),
                        render_spec,
                        Some(plan.resample),
                    )
                    .await?;
                let vals = eval_scalar_plane_expr_f64(plane, &render_spec);
                super::super::contours::encode_vector_tile_bytes(&plan, vals, &dst_crs, &out_crs, vfmt)
            })
            .await;
        engine.stats.tiles_served.fetch_add(1, Ordering::Relaxed);
        return Ok(match rendered {
            Ok(cached) => binary_ok_from_cached_tile(cached, if_none_match),
            Err(e) => crate::http::responses::error_to_full_http_response(&e),
        });
    }

    let (fmt, content_type) = match raster_fmt {
        Some(pair) => pair,
        None => parse_output_format(ext_opt, q)?,
    };
    let cache_policy = if cache_ready {
        crate::tile_cache::CachePolicy::CacheAndCoalesce
    } else {
        crate::tile_cache::CachePolicy::CoalesceOnly
    };
    let rendered = engine
        .tile_cache
        .get_or_render_with_etag_policy(cache_key, cache_policy, || async {
            let (q_res, auto_etag) = resolve_zarr_auto_rescale(engine, &reader, q).await?;
            let opts = q_res.to_render_opts();
            let spec = zarr_render_spec_from_query(&q_res)?;
            if is_raw_f32_output(fmt, content_type) {
                let bytes = render_zarr_raw_f32(
                    &reader,
                    &ZarrRenderGrid { dst_crs: &dst_crs, dst_bounds: tile_bounds, dst_epsg: tms.epsg, out_w: out_dim, out_h: out_dim },
                    None,
                    &q_res,
                    &spec,
                )
                .await?;
                return Ok((bytes, content_type, auto_etag));
            }
            let out = if tile_size != 256
                && let Some(plan) =
                    try_build_zarr_render_plan(&reader, &q_res, &spec, fmt, tms.epsg)
            {
                let geobox = GeoBox::from_bbox(tile_bounds, dst_crs.clone(), out_dim, out_dim)
                    .map_err(|e| ZarrError::InvalidSelection { detail: e.to_string() })?;
                reader
                    .render(&geobox, &plan)
                    .await
                    .map_err(tiler_err_to_zarr_err)?
            } else {
                reader
                    .render_tile_raster(
                        tms_id,
                        tms.epsg,
                        TileCoord { z, x, y },
                        &dst_crs,
                        tile_bounds,
                        tile_size,
                        out_dim,
                        q_res.common.buffer,
                        &opts,
                        &spec,
                        fmt,
                        content_type,
                    )
                    .await?
            };
            debug_assert_ne!(out.path, RenderPath::Generic);
            Ok((out.bytes, content_type, auto_etag))
        })
        .await;

    engine.stats.tiles_served.fetch_add(1, Ordering::Relaxed);
    match rendered {
        Ok(mut cached) => {
            if validator.starts_with("icechunk:") {
                cached.etag = Some(crate::tile_cache::compute_tile_etag(Some(&validator), &cached.bytes));
            }
            let mut resp = binary_ok_from_cached_tile(cached, if_none_match);
            crate::http::responses::attach_geo_headers(&mut resp, tile_bounds, Some(tms.epsg), tms_id == "WorldCRS84Quad");
            Ok(resp)
        }
        Err(e) => Ok(crate::http::responses::error_to_full_http_response(&e)),
    }
}

/// Strip any internal mutable-store `#mgen:<seq>` cache-namespace suffix when building HTTP
/// response ETags so an unchanged mutable Zarr store keeps a stable ETag across TTL renewals
/// (while `compute_tile_etag` still hashes the rendered response bytes, so any chunk/pixel change
/// immediately produces a new ETag).
#[inline]
fn stable_etag_validator(validator: &str) -> &str {
    validator.split("#mgen:").next().unwrap_or(validator)
}

pub(super) async fn handle_get_contours(
    engine: &Arc<TileEngine>,
    q: &ZarrQuery,
    raw_query: &str,
    if_none_match: Option<&str>,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    q.validate_single_band_bidx()?;
    let contour_spec = zarr_contour_spec(q)?;
    let reader = open_zarr_reader(engine, q, true, true).await?;
    let render_spec = zarr_render_spec_from_query(q)?;

    let mode_extract = cogzilla_tiler::vector::VectorExtractMode::from_contours_route_algorithm(
        q.common.algorithm.as_deref(),
    )
    .map_err(|e| ZarrError::InvalidSelection { detail: e.to_string() })?;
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
    let resample = if q.resample_explicit() {
        q.zp.resample
    } else if mode_extract == cogzilla_tiler::vector::VectorExtractMode::Polygonize {
        ResampleMode::Nearest
    } else {
        ResampleMode::Bilinear
    };
    let plan_mode = match mode_extract {
        cogzilla_tiler::vector::VectorExtractMode::Contours => {
            cogzilla_tiler::VectorExtractMode::Contours
        }
        cogzilla_tiler::vector::VectorExtractMode::Isobands => {
            cogzilla_tiler::VectorExtractMode::Isobands
        }
        cogzilla_tiler::vector::VectorExtractMode::Polygonize => {
            cogzilla_tiler::VectorExtractMode::Polygonize
        }
    };
    let plan_fmt = match vfmt {
        cogzilla_tiler::vector::VectorTileFormat::GeoJson => TilerOutputFormat::GeoJson,
        cogzilla_tiler::vector::VectorTileFormat::Mvt => TilerOutputFormat::Mvt,
    };
    let geobox = GeoBox::from_bbox(dst_bounds, dst_crs, out_w, out_h)
        .map_err(|e| ZarrError::InvalidSelection { detail: e.to_string() })?;
    let plan = RenderPlan {
        style: RenderStyle::Vector {
            band_1based: 1,
            math: render_spec.expr,
            mode: plan_mode,
            spec: cogzilla_tiler::ContourExtractSpec {
                increment: contour_spec.increment as f32,
                minz: contour_spec.minz.map(|v| v as f32),
                maxz: contour_spec.maxz.map(|v| v as f32),
                max_levels: cogzilla_tiler::MAX_CONTOUR_LEVELS,
            },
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
        color_formula: None,
        ortho: Default::default(),
    };
    let out = reader
        .render(&geobox, &plan)
        .await
        .map_err(tiler_err_to_zarr_err)?;
    debug_assert_ne!(out.path, RenderPath::Generic);

    let etag_key = format!(
        "zarr:contours:{out_w}x{out_h}?{raw_query}#{}",
        stable_etag_validator(&reader.asset.validator)
    );
    let mut resp = binary_ok_with_etag(out.bytes, vfmt.content_type(), &etag_key, if_none_match);
    crate::http::responses::attach_geo_headers(&mut resp, dst_bounds, Some(dst_epsg), false);
    Ok(resp)
}

pub(super) async fn handle_point(
    engine: &Arc<TileEngine>,
    q: &ZarrQuery,
    coords: &str,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    if let Some(ref alg) = q.common.algorithm {
        return Err(ZarrError::InvalidSelection {
            detail: format!("algorithm '{alg}' is not supported on /zarr/point"),
        });
    }
    if let Some(ref msg) = q.common.complex_mode_error {
        return Err(ZarrError::InvalidSelection {
            detail: msg.clone(),
        });
    }
    if let Some(raw_expr) = q.common.expr_raw.as_deref() {
        // Validate syntax and reject spatial operators before opening the store.
        let _ = compile_zarr_pointwise_expressions(raw_expr, usize::MAX)?;
    }
    let (px, py) = parse_lon_lat_pair(coords, "/zarr/point/{lon},{lat}")?;
    let reader = open_zarr_reader(engine, q, true, false).await?;
    let bands = resolve_zarr_band_selections(&reader, q)?;
    let pt = reader
        .point_zarr_bands(
            px,
            py,
            q.coord_crs,
            q.common.unscale,
            q.common.nodata,
            q.common.complex_mode,
            &bands,
            q.common.expr_raw.as_deref(),
        )
        .await?;
    Ok(json_ok(&serde_json::json!(pt), "application/json"))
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
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let RectReqMeta { ext, raw_query, if_none_match, etag_prefix } = *meta;
    q.validate_single_band_bidx()?;
    let _spec = zarr_render_spec_from_query(q)?;
    let (fmt, content_type) = parse_output_format(ext, q)?;
    let reader = open_zarr_reader(engine, q, true, false).await?;
    let (q_res, auto_etag) = resolve_zarr_auto_rescale(engine, &reader, q).await?;
    let (dst_crs, dst_epsg, dst_bounds, (out_w, out_h)) = match target {
        Some((crs, epsg, bounds)) => {
            let wh = dims.unwrap_or_else(|| {
                let (dw, dh) = if let Some(ms) = q_res.max_size().filter(|&m| m > 0) {
                    crate::http::band_request::aspect_preserving_dims(bounds, ms)
                } else if q_res.common.width.is_some() || q_res.common.height.is_some() {
                    crate::http::band_request::aspect_preserving_dims(bounds, 256)
                } else {
                    (256, 256)
                };
                cogzilla_tiler::plan::dims::resolve_query_dims(
                    dw,
                    dh,
                    q_res.common.width,
                    q_res.common.height,
                )
            });
            (crs, epsg, bounds, wh)
        }
        None => {
            let info = reader.info();
            let base = cogzilla_tiler::zarr::compute_preview_dims(
                info.width,
                info.height,
                dims,
                q_res.max_size(),
            );
            let wh = if dims.is_some() {
                base
            } else {
                cogzilla_tiler::plan::dims::resolve_query_dims(
                    base.0,
                    base.1,
                    q_res.common.width,
                    q_res.common.height,
                )
            };
            (
                reader.asset.geo.crs.model.clone(),
                reader.asset.geo.crs.epsg.unwrap_or(4326),
                reader.asset.geo.bounds,
                wh,
            )
        }
    };
    let stable_val = stable_etag_validator(&reader.asset.validator);
    let etag_key = match auto_etag {
        Some(tag) => {
            format!("{etag_prefix}:{out_w}x{out_h}?{raw_query}#{stable_val}|{tag}")
        }
        None => format!("{etag_prefix}:{out_w}x{out_h}?{raw_query}#{stable_val}"),
    };
    let body = render_zarr_via_reader(
        &reader,
        &ZarrRenderGrid { dst_crs: &dst_crs, dst_bounds, dst_epsg, out_w, out_h },
        None, &q_res, fmt, content_type,
    )
    .await?;
    let mut resp = binary_ok_with_etag(body, content_type, &etag_key, if_none_match);
    crate::http::responses::attach_geo_headers(&mut resp, dst_bounds, Some(dst_epsg), false);
    Ok(resp)
}

pub(super) async fn handle_preview(
    engine: &Arc<TileEngine>,
    q: &ZarrQuery,
    dims: Option<(u32, u32)>,
    ext: Option<&str>,
    raw_query: &str,
    if_none_match: Option<&str>,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    handle_rect_common(engine, q, &RectReqMeta { ext, raw_query, if_none_match, etag_prefix: "zarr:preview" }, None, dims).await
}

pub(super) async fn handle_bbox(
    engine: &Arc<TileEngine>,
    q: &ZarrQuery,
    bbox_str: &str,
    dims: Option<(u32, u32)>,
    ext: Option<&str>,
    raw_query: &str,
    if_none_match: Option<&str>,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let target = resolve_zarr_bbox_request(bbox_str, q.coord_crs, q.dst_crs)?;
    let prefix = format!("zarr:bbox:{bbox_str}");
    handle_rect_common(engine, q, &RectReqMeta { ext, raw_query, if_none_match, etag_prefix: &prefix }, Some(target), dims).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_tiler::deps::io::IoError;
    use cogzilla_tiler::deps::proj::ProjError;
    use cogzilla_tiler::deps::tms::TmsError;
    use http_body_util::BodyExt;
    use hyper::StatusCode;
    use serde_json::json;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

    struct TempDirGuard(PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn make_temp_dir(tag: &str) -> TempDirGuard {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let id = NEXT_ID.fetch_add(1, AtomicOrdering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "cogzilla_zarr_render_test_{}_{}_{}",
            std::process::id(),
            tag,
            id
        ));
        std::fs::create_dir_all(&dir).unwrap();
        TempDirGuard(dir)
    }

    /// Write a minimal 4×4 geographic (EPSG:4326) Zarr v3 store covering lon [0, 4], lat [0, 4].
    fn write_geo_zarr_v3(dir: &std::path::Path, vals: &[f32; 16]) -> String {
        std::fs::create_dir_all(dir.join("x/c")).unwrap();
        std::fs::create_dir_all(dir.join("y/c")).unwrap();
        std::fs::create_dir_all(dir.join("band/c/0")).unwrap();
        let xs: [f64; 4] = [0.5, 1.5, 2.5, 3.5];
        let ys: [f64; 4] = [3.5, 2.5, 1.5, 0.5];
        let root = json!({
            "zarr_format": 3,
            "node_type": "group",
            "attributes": {"crs": "EPSG:4326"},
            "consolidated_metadata": {
                "kind": "inline",
                "metadata": {
                    "x": {
                        "zarr_format": 3, "node_type": "array", "shape": [4],
                        "data_type": "float64",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4]}},
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                        "fill_value": "NaN",
                        "dimension_names": ["x"],
                        "attributes": {}
                    },
                    "y": {
                        "zarr_format": 3, "node_type": "array", "shape": [4],
                        "data_type": "float64",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4]}},
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                        "fill_value": "NaN",
                        "dimension_names": ["y"],
                        "attributes": {}
                    },
                    "band": {
                        "zarr_format": 3, "node_type": "array", "shape": [4, 4],
                        "data_type": "float32",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4, 4]}},
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                        "fill_value": "NaN",
                        "dimension_names": ["y", "x"],
                        "attributes": {}
                    }
                }
            }
        });
        std::fs::write(dir.join("zarr.json"), serde_json::to_vec(&root).unwrap()).unwrap();
        let f64_bytes: Vec<u8> = xs.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(dir.join("x/c/0"), f64_bytes).unwrap();
        let f64_bytes_y: Vec<u8> = ys.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(dir.join("y/c/0"), f64_bytes_y).unwrap();
        let f32_bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(dir.join("band/c/0/0"), f32_bytes).unwrap();
        dir.to_string_lossy().to_string()
    }

    fn parse_zarr_q(qs: &str) -> ZarrQuery {
        let parsed = crate::http::query::parse_zarr_request(qs);
        let crate::http::query::FamilyParams::Zarr(zp) = parsed.family else {
            unreachable!()
        };
        ZarrQuery::from_parts(parsed.common, *zp)
    }

    #[test]
    fn io_err_to_zarr_err_maps_every_http_class() {
        assert!(matches!(
            io_err_to_zarr_err(&IoError::HttpStatus {
                url: "https://example.invalid/missing".into(),
                status: 404,
            }),
            ZarrError::NotFound { .. }
        ));
        assert!(matches!(
            io_err_to_zarr_err(&IoError::HttpStatus {
                url: "https://example.invalid/a".into(),
                status: 403,
            }),
            ZarrError::UpstreamRefused { status: 403, .. }
        ));
        assert!(matches!(
            io_err_to_zarr_err(&IoError::Forbidden("blocked host".into())),
            ZarrError::Forbidden(_)
        ));
        assert!(matches!(
            io_err_to_zarr_err(&IoError::HttpStatus {
                url: "https://example.invalid/a".into(),
                status: 504,
            }),
            ZarrError::UpstreamTimeout { .. }
        ));
        assert!(matches!(
            io_err_to_zarr_err(&IoError::Unsupported("not implemented".into())),
            ZarrError::UnsupportedOperation { .. }
        ));
        assert!(matches!(
            io_err_to_zarr_err(&IoError::HttpStatus {
                url: "https://example.invalid/a".into(),
                status: 502,
            }),
            ZarrError::UpstreamError { .. }
        ));
        assert!(matches!(
            io_err_to_zarr_err(&IoError::InvalidUri("bad://url".into())),
            ZarrError::InvalidSelection { .. }
        ));
    }

    #[test]
    fn tiler_err_to_zarr_err_covers_owned_shared_and_variant_mappings() {
        // Direct owned ZarrError passes through unchanged.
        let direct = tiler_err_to_zarr_err(TilerError::Zarr(ZarrError::UnsupportedRank(1)));
        assert!(matches!(direct, ZarrError::UnsupportedRank(1)));

        // Single-owner Shared unwraps to the exact inner ZarrError.
        let single_shared = tiler_err_to_zarr_err(TilerError::Shared(Arc::new(
            TilerError::Zarr(ZarrError::UnsupportedRank(5)),
        )));
        assert!(matches!(single_shared, ZarrError::UnsupportedRank(5)));

        // Multi-owner Shared takes tiler_err_to_zarr_err_ref and reclassifies ZarrError variants.
        type ZarrPred = fn(&ZarrError) -> bool;
        let zarr_cases: Vec<(ZarrError, ZarrPred)> = vec![
            (
                ZarrError::NotFound { key: "k".into() },
                |e| matches!(e, ZarrError::NotFound { .. }),
            ),
            (
                ZarrError::UpstreamRefused { key: "k".into(), status: 401 },
                |e| matches!(e, ZarrError::UpstreamRefused { status: 401, .. }),
            ),
            (
                ZarrError::Forbidden("no".into()),
                |e| matches!(e, ZarrError::Forbidden(_)),
            ),
            (
                ZarrError::UpstreamTimeout { key: "k".into(), detail: "t".into() },
                |e| matches!(e, ZarrError::UpstreamTimeout { .. }),
            ),
            (
                ZarrError::UnsupportedOperation { detail: "u".into() },
                |e| matches!(e, ZarrError::UnsupportedOperation { .. }),
            ),
            (
                ZarrError::MissingChunk { chunk_key: "c/0".into() },
                |e| matches!(e, ZarrError::UpstreamError { .. }),
            ),
            (
                ZarrError::InvalidSelection { detail: "bad".into() },
                |e| matches!(e, ZarrError::InvalidSelection { .. }),
            ),
        ];
        for (ze, pred) in zarr_cases {
            let shared = Arc::new(TilerError::Zarr(ze));
            let _keep_alive = Arc::clone(&shared);
            let mapped = tiler_err_to_zarr_err(TilerError::Shared(shared));
            assert!(pred(&mapped), "unexpected mapped error: {mapped:?}");
        }

        // Non-Zarr TilerError variants.
        assert!(matches!(
            tiler_err_to_zarr_err(TilerError::NotFound("tile".into())),
            ZarrError::NotFound { .. }
        ));
        assert!(matches!(
            tiler_err_to_zarr_err(TilerError::NotImplemented("op".into())),
            ZarrError::UnsupportedOperation { .. }
        ));
        assert!(matches!(
            tiler_err_to_zarr_err(TilerError::BadGateway("gw".into())),
            ZarrError::UpstreamError { .. }
        ));
        assert!(matches!(
            tiler_err_to_zarr_err(TilerError::RequestTimeout("to".into())),
            ZarrError::UpstreamTimeout { .. }
        ));
        assert!(matches!(
            tiler_err_to_zarr_err(TilerError::BadRequest("br".into())),
            ZarrError::InvalidSelection { .. }
        ));
        assert!(matches!(
            tiler_err_to_zarr_err(TilerError::PayloadTooLarge("big".into())),
            ZarrError::InvalidSelection { .. }
        ));
        assert!(matches!(
            tiler_err_to_zarr_err(TilerError::Proj(ProjError::UnsupportedCrs {
                reason: "unknown".into(),
                projected: Some(9999),
                geographic: None,
                coord_trans: None,
            })),
            ZarrError::UnsupportedCrs { .. }
        ));
        assert!(matches!(
            tiler_err_to_zarr_err(TilerError::Tms(TmsError::UnknownTileMatrixSet("Bogus".into()))),
            ZarrError::NotFound { .. }
        ));
        assert!(matches!(
            tiler_err_to_zarr_err(TilerError::Io(IoError::HttpStatus {
                url: "https://example.invalid/missing".into(),
                status: 404,
            })),
            ZarrError::NotFound { .. }
        ));
    }

    #[test]
    fn is_raw_f32_output_only_matches_raw_octet_stream() {
        assert!(is_raw_f32_output(OutputFormat::RawF32, "application/octet-stream"));
        assert!(!is_raw_f32_output(OutputFormat::RawF32, "image/tiff; application=geotiff"));
        assert!(!is_raw_f32_output(OutputFormat::Png, "application/octet-stream"));
        assert!(!is_raw_f32_output(OutputFormat::Npy, "application/x-binary"));
    }

    #[test]
    fn resolve_zarr_tile_size_handles_scale_explicit_default_and_bounds() {
        let q_default = parse_zarr_q("url=file:///tmp/x.zarr");
        assert_eq!(resolve_zarr_tile_size(&q_default, "WebMercatorQuad", 256, None).unwrap(), 256);
        assert_eq!(resolve_zarr_tile_size(&q_default, "WebMercatorQuad", 256, Some(1)).unwrap(), 256);
        assert_eq!(resolve_zarr_tile_size(&q_default, "WebMercatorQuad", 256, Some(2)).unwrap(), 512);
        assert_eq!(resolve_zarr_tile_size(&q_default, "WebMercatorQuad", 256, Some(4)).unwrap(), 1024);

        // Out-of-range scales rejected.
        for bad_scale in [0, 5, 99] {
            let err = resolve_zarr_tile_size(&q_default, "WebMercatorQuad", 256, Some(bad_scale)).unwrap_err();
            assert!(matches!(err, ZarrError::InvalidSelection { .. }), "scale {bad_scale}");
            assert!(err.to_string().contains("expected 1..=4"));
        }

        // Scaled size exceeding max_tilesize rejected.
        let max_ts = crate::config::Config::global().max_tilesize;
        let err_overflow = resolve_zarr_tile_size(&q_default, "WebMercatorQuad", max_ts, Some(2)).unwrap_err();
        assert!(matches!(err_overflow, ZarrError::InvalidSelection { .. }));
        assert!(err_overflow.to_string().contains("exceeds maximum"));

        // Zero base tile size rejected.
        let err_zero = resolve_zarr_tile_size(&q_default, "WebMercatorQuad", 0, None).unwrap_err();
        assert!(matches!(err_zero, ZarrError::InvalidSelection { .. }));

        // Explicit tilesize parameter overrides base_tile_size when scale is None.
        let q_explicit = parse_zarr_q("url=file:///tmp/x.zarr&tilesize=512");
        assert_eq!(resolve_zarr_tile_size(&q_explicit, "WebMercatorQuad", 256, None).unwrap(), 512);

        // Invalid tilesize query parameter surfaces as InvalidSelection.
        let q_bad = parse_zarr_q("url=file:///tmp/x.zarr&tilesize=notanumber");
        let err_bad = resolve_zarr_tile_size(&q_bad, "WebMercatorQuad", 256, None).unwrap_err();
        assert!(matches!(err_bad, ZarrError::InvalidSelection { .. }));
    }

    #[tokio::test]
    async fn try_build_zarr_render_plan_selects_expected_styles_and_filters_formats_and_epsg() {
        let tmp = make_temp_dir("render_plan");
        let vals: [f32; 16] = std::array::from_fn(|i| 10.0 + i as f32);
        let url = write_geo_zarr_v3(&tmp.0, &vals);
        let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
        let base_q = parse_zarr_q(&format!("url={url}&variable=band"));
        let reader = open_zarr_reader(&engine, &base_q, true, false).await.unwrap();
        let base_spec = zarr_render_spec_from_query(&base_q).unwrap();

        // Unsupported formats & EPSGs return None.
        assert!(try_build_zarr_render_plan(&reader, &base_q, &base_spec, OutputFormat::Npy, 3857).is_none());
        assert!(try_build_zarr_render_plan(&reader, &base_q, &base_spec, OutputFormat::RawF32, 3857).is_none());
        assert!(try_build_zarr_render_plan(&reader, &base_q, &base_spec, OutputFormat::Png, 32610).is_none());

        // SingleBand default on EPSG:3857 and EPSG:4326.
        for epsg in [3857u16, 4326] {
            let plan = try_build_zarr_render_plan(&reader, &base_q, &base_spec, OutputFormat::Png, epsg).unwrap();
            assert!(matches!(
                plan.style,
                RenderStyle::SingleBand { band_1based: 1, rescale: (0.0, 255.0), .. }
            ));
        }

        // Expression -> ExprVm.
        let q_expr = parse_zarr_q(&format!("url={url}&variable=band&expression=b1*2&rescale=0,100"));
        let spec_expr = zarr_render_spec_from_query(&q_expr).unwrap();
        let plan_expr = try_build_zarr_render_plan(&reader, &q_expr, &spec_expr, OutputFormat::RawRgba, 4326).unwrap();
        assert!(matches!(plan_expr.style, RenderStyle::ExprVm { rescale: (0.0, 100.0), .. }));

        // DEM stencil (hillshade) -> Dem with default rescale.
        let q_hs = parse_zarr_q(&format!("url={url}&variable=band&algorithm=hillshade"));
        let spec_hs = zarr_render_spec_from_query(&q_hs).unwrap();
        let plan_hs = try_build_zarr_render_plan(&reader, &q_hs, &spec_hs, OutputFormat::Png, 3857).unwrap();
        assert!(matches!(plan_hs.style, RenderStyle::Dem { band_1based: 1, .. }));

        // Shaded relief -> Dem defaulting colormap to terrain unless explicit.
        let q_sr = parse_zarr_q(&format!("url={url}&variable=band&algorithm=shaded_relief"));
        let spec_sr = zarr_render_spec_from_query(&q_sr).unwrap();
        let plan_sr = try_build_zarr_render_plan(&reader, &q_sr, &spec_sr, OutputFormat::Png, 3857).unwrap();
        match plan_sr.style {
            RenderStyle::Dem { colormap, .. } => {
                assert_eq!(colormap, ColormapName::from_str_opt("terrain").unwrap_or(ColormapName::Viridis));
            }
            other => panic!("expected Dem style for shaded_relief, got {other:?}"),
        }

        // TerrainRGB -> Terrain.
        let q_trgb = parse_zarr_q(&format!("url={url}&variable=band&algorithm=terrainrgb"));
        let spec_trgb = zarr_render_spec_from_query(&q_trgb).unwrap();
        let plan_trgb = try_build_zarr_render_plan(&reader, &q_trgb, &spec_trgb, OutputFormat::Png, 3857).unwrap();
        assert!(matches!(plan_trgb.style, RenderStyle::Terrain { band_1based: 1, .. }));

        // Speckle (lee) without expression -> Speckle; with expression -> None.
        let q_lee = parse_zarr_q(&format!("url={url}&variable=band&algorithm=lee"));
        let spec_lee = zarr_render_spec_from_query(&q_lee).unwrap();
        let plan_lee = try_build_zarr_render_plan(&reader, &q_lee, &spec_lee, OutputFormat::Png, 3857).unwrap();
        assert!(matches!(plan_lee.style, RenderStyle::Speckle { .. }));

        let q_lee_expr = parse_zarr_q(&format!("url={url}&variable=band&algorithm=lee&expression=b1*2"));
        let spec_lee_expr = zarr_render_spec_from_query(&q_lee_expr).unwrap();
        assert!(try_build_zarr_render_plan(&reader, &q_lee_expr, &spec_lee_expr, OutputFormat::Png, 3857).is_none());

        // Vector algorithm (isobands) -> None (not a raster RenderPlan).
        let q_vec = parse_zarr_q(&format!("url={url}&variable=band&algorithm=isobands"));
        let spec_vec = zarr_render_spec_from_query(&q_vec).unwrap();
        assert!(try_build_zarr_render_plan(&reader, &q_vec, &spec_vec, OutputFormat::Png, 3857).is_none());

        // Complex phase mode defaults colormap to twilight unless explicitly overridden.
        let q_phase = parse_zarr_q(&format!("url={url}&variable=band&complex_mode=phase"));
        let spec_phase = zarr_render_spec_from_query(&q_phase).unwrap();
        let plan_phase = try_build_zarr_render_plan(&reader, &q_phase, &spec_phase, OutputFormat::Png, 4326).unwrap();
        match plan_phase.style {
            RenderStyle::Complex { mode, colormap, .. } => {
                assert_eq!(mode, ComplexMode::Phase);
                assert_eq!(colormap, ColormapName::from_str_opt("twilight").unwrap_or(ColormapName::Viridis));
            }
            other => panic!("expected Complex style, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn handle_point_and_tile_and_bbox_validate_inputs_before_opening_store() {
        let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));

        // handle_point rejects algorithms, invalid complex_mode, invalid expressions, and bad coords.
        let q_alg = parse_zarr_q("url=file:///nonexistent.zarr&algorithm=hillshade");
        let err = handle_point(&engine, &q_alg, "1.0,2.0").await.unwrap_err();
        assert!(matches!(err, ZarrError::InvalidSelection { .. }));
        assert!(err.to_string().contains("not supported on /zarr/point"));

        let q_cx = parse_zarr_q("url=file:///nonexistent.zarr&complex_mode=bogus");
        let err = handle_point(&engine, &q_cx, "1.0,2.0").await.unwrap_err();
        assert!(matches!(err, ZarrError::InvalidSelection { .. }));

        let q_expr = parse_zarr_q("url=file:///nonexistent.zarr&expression=b1+");
        assert!(handle_point(&engine, &q_expr, "1.0,2.0").await.is_err());

        let q_ok = parse_zarr_q("url=file:///nonexistent.zarr");
        assert!(handle_point(&engine, &q_ok, "not_a_pair").await.is_err());

        // handle_tile rejects unknown TMS, invalid z/x/y, out-of-range zoom, and multiple bidx.
        let err_tms = handle_tile(
            &engine,
            &q_ok,
            &ZarrTileReq {
                path: "/zarr/tiles/NoSuchTMS/0/0/0.png",
                tms_id: "NoSuchTMS",
                zs: "0",
                xs: "0",
                ys: "0.png",
                raw_query: "",
                if_none_match: None,
            },
        )
        .await
        .unwrap_err();
        assert!(matches!(err_tms, ZarrError::InvalidSelection { .. }));

        let err_coord = handle_tile(
            &engine,
            &q_ok,
            &ZarrTileReq {
                path: "/zarr/tiles/WebMercatorQuad/abc/0/0.png",
                tms_id: "WebMercatorQuad",
                zs: "abc",
                xs: "0",
                ys: "0.png",
                raw_query: "",
                if_none_match: None,
            },
        )
        .await
        .unwrap_err();
        assert!(matches!(err_coord, ZarrError::InvalidSelection { .. }));

        let err_zoom = handle_tile(
            &engine,
            &q_ok,
            &ZarrTileReq {
                path: "/zarr/tiles/WebMercatorQuad/99/0/0.png",
                tms_id: "WebMercatorQuad",
                zs: "99",
                xs: "0",
                ys: "0.png",
                raw_query: "",
                if_none_match: None,
            },
        )
        .await
        .unwrap_err();
        assert!(matches!(err_zoom, ZarrError::NotFound { .. }));

        let q_multi_bidx = parse_zarr_q("url=file:///nonexistent.zarr&bidx=1&bidx=2");
        let err_bidx = handle_tile(
            &engine,
            &q_multi_bidx,
            &ZarrTileReq {
                path: "/zarr/tiles/WebMercatorQuad/0/0/0.png",
                tms_id: "WebMercatorQuad",
                zs: "0",
                xs: "0",
                ys: "0.png",
                raw_query: "",
                if_none_match: None,
            },
        )
        .await
        .unwrap_err();
        assert!(matches!(err_bidx, ZarrError::InvalidSelection { .. }));

        // handle_bbox rejects malformed bbox string before opening store.
        let err_bbox = handle_bbox(&engine, &q_ok, "1,2,3", None, Some("png"), "", None)
            .await
            .unwrap_err();
        assert!(matches!(err_bbox, ZarrError::InvalidSelection { .. }));
    }

    #[tokio::test]
    async fn render_zarr_raw_f32_and_handlers_work_end_to_end_on_local_store() {
        let tmp = make_temp_dir("e2e");
        let vals: [f32; 16] = std::array::from_fn(|i| 10.0 + (i as f32) * 5.0);
        let url = write_geo_zarr_v3(&tmp.0, &vals);
        let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));

        // 1. handle_point returns expected sampled value at pixel center (0.5, 3.5) -> vals[0] = 10.0.
        let q_pt = parse_zarr_q(&format!("url={url}&variable=band"));
        let resp = handle_point(&engine, &q_pt, "0.5,3.5").await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        let doc: serde_json::Value = serde_json::from_slice(&body).unwrap();
        let sampled = doc["values"][0].as_f64().unwrap();
        assert!((sampled - 10.0).abs() < 1e-4, "expected ~10.0, got {sampled}");

        // 2. handle_preview returns 200 PNG with geo headers and ETag; matching If-None-Match returns 304.
        let raw_q = format!("url={url}&variable=band&rescale=0,100");
        let q_prev = parse_zarr_q(&raw_q);
        let resp_prev = handle_preview(&engine, &q_prev, Some((8, 8)), Some("png"), &raw_q, None)
            .await
            .unwrap();
        assert_eq!(resp_prev.status(), StatusCode::OK);
        assert!(resp_prev.headers().contains_key("content-bbox"));
        let etag = resp_prev.headers().get("etag").unwrap().to_str().unwrap().to_string();
        let bytes_prev = resp_prev.into_body().collect().await.unwrap().to_bytes();
        assert!(bytes_prev.starts_with(b"\x89PNG"));

        let resp_304 = handle_preview(&engine, &q_prev, Some((8, 8)), Some("png"), &raw_q, Some(&etag))
            .await
            .unwrap();
        assert_eq!(resp_304.status(), StatusCode::NOT_MODIFIED);

        // 3. handle_bbox with raw f32 + expression evaluates pointwise expression into little-endian f32 bytes.
        let raw_q_f32 = format!("url={url}&variable=band&expression=b1*2");
        let q_f32 = parse_zarr_q(&raw_q_f32);
        let resp_f32 = handle_bbox(&engine, &q_f32, "0,0,4,4", Some((4, 4)), Some("f32"), &raw_q_f32, None)
            .await
            .unwrap();
        assert_eq!(resp_f32.status(), StatusCode::OK);
        let f32_bytes = resp_f32.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(f32_bytes.len(), 16 * 4);
        let first_val = f32::from_le_bytes(f32_bytes[0..4].try_into().unwrap());
        assert!((first_val - 20.0).abs() < 1e-3, "expected ~20.0, got {first_val}");

        // 4. render_zarr_raw_f32 rejects vector algorithms with InvalidSelection.
        let q_vec = parse_zarr_q(&format!("url={url}&variable=band&algorithm=isobands"));
        let reader = open_zarr_reader(&engine, &q_vec, true, false).await.unwrap();
        let spec_vec = zarr_render_spec_from_query(&q_vec).unwrap();
        let err_vec = render_zarr_raw_f32(
            &reader,
            &ZarrRenderGrid {
                dst_crs: &CrsModel::Geographic,
                dst_bounds: [0.0, 0.0, 4.0, 4.0],
                dst_epsg: 4326,
                out_w: 4,
                out_h: 4,
            },
            None,
            &q_vec,
            &spec_vec,
        )
        .await
        .unwrap_err();
        assert!(matches!(err_vec, ZarrError::InvalidSelection { .. }));

        // 5. handle_get_contours returns valid GeoJSON FeatureCollection.
        let raw_q_cnt = format!("url={url}&variable=band&increment=20");
        let q_cnt = parse_zarr_q(&raw_q_cnt);
        let resp_cnt = handle_get_contours(&engine, &q_cnt, &raw_q_cnt, None).await.unwrap();
        assert_eq!(resp_cnt.status(), StatusCode::OK);
        let cnt_bytes = resp_cnt.into_body().collect().await.unwrap().to_bytes();
        let cnt_doc: serde_json::Value = serde_json::from_slice(&cnt_bytes).unwrap();
        assert_eq!(cnt_doc["type"], "FeatureCollection");
    }
}
