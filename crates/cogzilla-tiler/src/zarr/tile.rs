//! Zarr tile fast-path rendering, single-point sampling, preview/contour dimension planning,
//! vector contour extraction, and whole-array statistics helpers.

use std::sync::atomic::Ordering;

use bytes::Bytes;
use cogzilla_kernel::{
    ColormapName, OutputFormat, ResampleMode, SingleBandStyle, render_complex_tile,
    render_single_band,
};
use cogzilla_proj::{CoordPlan, CrsModel, TileCoord, normalize_geographic_lon};
use cogzilla_raster::ComplexMode;
use cogzilla_zarr::{SelectedVariable, ZarrCaps, ZarrError, ZarrGeo, ZarrStore};
use cogzilla_zonal::histogram::HistDtype;
use cogzilla_zonal::{StatsOptions, compute_f64_band_stats};
use serde_json::Value;

use crate::band_stats::{compute_f32_band_stats_with_gpu, gpu_band_stats_to_json};
use crate::engine_stats::EngineStats;
use crate::gpu::{BboxCoordSource, GpuBackend, GpuBboxBands, GpuBboxOutput, GpuBboxResult};
use crate::plan::{PointResult, RenderPath};
use crate::point_batch::ZarrPointProjection;
use crate::vector::DEFAULT_CONTOUR_MAX_SIZE;
use crate::zarr::cache::ZarrCaches;
use crate::zarr::grid_plan::build_zarr_tile_plan;
use crate::zarr::render::{
    ZarrBandSelection, ZarrCoordsRenderParams, ZarrRenderOpts, ZarrRenderSpec,
    ZarrWindowReadParams, configure_band_source, encode_zarr_npy, encode_zarr_raw_tif,
    make_zarr_slab_key, read_zarr_window,
    resolve_zarr_tif_dtype, zarr_wide_f64_dtype,
};

/// Parameters for [`render_zarr_tile_raster_bytes_with_path`].
pub struct ZarrTileRenderParams<'a, Z: ZarrStore> {
    pub gpu: Option<&'a GpuBackend>,
    pub stats: Option<&'a EngineStats>,
    pub caches: &'a ZarrCaches,
    pub store_url: &'a str,
    pub validator: &'a str,
    pub store: &'a Z,
    pub sel_var: &'a SelectedVariable<'a>,
    pub geo: &'a ZarrGeo,
    pub selection: &'a ZarrBandSelection,
    pub tms_id: &'a str,
    pub tms_epsg: u16,
    pub coord: TileCoord,
    pub dst_crs: &'a CrsModel,
    pub tile_bounds: [f64; 4],
    pub tile_size: u32,
    pub out_dim: u32,
    pub buffer: f32,
    pub opts: &'a ZarrRenderOpts,
    pub spec: &'a ZarrRenderSpec,
    pub fmt: OutputFormat,
}

impl<Z: ZarrStore> std::fmt::Debug for ZarrTileRenderParams<'_, Z> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ZarrTileRenderParams")
            .field("store_url", &self.store_url)
            .field("tms_id", &self.tms_id)
            .field("coord", &self.coord)
            .finish_non_exhaustive()
    }
}

/// Parameters for `render_zarr_tile_fast_256_with_path`.
pub struct ZarrTileFast256Params<'a, Z: ZarrStore> {
    pub gpu: Option<&'a GpuBackend>,
    pub stats: Option<&'a EngineStats>,
    pub caches: &'a ZarrCaches,
    pub store_url: &'a str,
    pub validator: &'a str,
    pub store: &'a Z,
    pub sel_var: &'a SelectedVariable<'a>,
    pub geo: &'a ZarrGeo,
    pub selection: &'a ZarrBandSelection,
    pub tms_id: &'a str,
    pub tms_epsg: u16,
    pub coord: TileCoord,
    pub dst_crs: &'a CrsModel,
    pub tile_bounds: [f64; 4],
    pub opts: &'a ZarrRenderOpts,
    pub fmt: OutputFormat,
}

impl<Z: ZarrStore> std::fmt::Debug for ZarrTileFast256Params<'_, Z> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ZarrTileFast256Params")
            .field("store_url", &self.store_url)
            .field("tms_id", &self.tms_id)
            .field("coord", &self.coord)
            .finish_non_exhaustive()
    }
}

/// Render a Zarr raster tile, automatically choosing the fast 256×256 path when applicable
/// and falling back to general rendering otherwise, returning both encoded bytes and [`RenderPath`].
pub async fn render_zarr_tile_raster_bytes_with_path<Z: ZarrStore>(
    params: &ZarrTileRenderParams<'_, Z>,
) -> Result<(Bytes, RenderPath), ZarrError> {
    let caps = ZarrCaps::from_env();
    render_zarr_tile_raster_bytes_with_path_and_caps(params, &caps).await
}

pub(crate) async fn render_zarr_tile_raster_bytes_with_path_and_caps<Z: ZarrStore>(
    params: &ZarrTileRenderParams<'_, Z>,
    caps: &ZarrCaps,
) -> Result<(Bytes, RenderPath), ZarrError> {
    let ZarrTileRenderParams {
        gpu,
        stats,
        caches,
        store_url,
        validator,
        store,
        sel_var,
        geo,
        selection,
        tms_id,
        tms_epsg,
        coord,
        dst_crs,
        tile_bounds,
        tile_size,
        out_dim,
        buffer,
        opts,
        spec,
        fmt,
    } = *params;
    let use_wide_f64 = zarr_wide_f64_dtype(sel_var.meta, opts, spec, selection).is_some()
        && matches!(fmt, OutputFormat::Npy | OutputFormat::RawF32);
    let styled_array = matches!(fmt, OutputFormat::RawF32 | OutputFormat::Npy)
        && (opts.rescale.is_some()
            || opts.colormap_explicit
            || spec.custom_cmap.is_some()
            || spec.color_formula.is_some());
    let needs_general = spec.alg.is_some()
        || spec.expr.is_some()
        || spec.color_formula.is_some()
        || spec.custom_cmap.is_some()
        || buffer > 0.0
        || !opts.return_mask;

    if !use_wide_f64 && tile_size == 256 && out_dim == 256 && !needs_general && !styled_array {
        render_zarr_tile_fast_256_with_path(
            &ZarrTileFast256Params {
                gpu,
                stats,
                caches,
                store_url,
                validator,
                store,
                sel_var,
                geo,
                selection,
                tms_id,
                tms_epsg,
                coord,
                dst_crs,
                tile_bounds,
                opts,
                fmt,
            },
            caps,
        )
        .await
    } else {
        crate::zarr::render::render_zarr_coords_to_bytes_with_path_and_caps(
            &ZarrCoordsRenderParams {
                gpu,
                stats,
                caches,
                store_url,
                validator,
                store,
                sel_var,
                geo,
                selection,
                dst_crs,
                dst_bounds: tile_bounds,
                dst_epsg: tms_epsg,
                out_w: out_dim,
                out_h: out_dim,
                poly_mask: None,
                opts,
                spec,
                fmt,
            },
            caps,
        )
        .await
    }
}

async fn render_zarr_tile_fast_256_with_path<Z: ZarrStore>(
    params: &ZarrTileFast256Params<'_, Z>,
    caps: &ZarrCaps,
) -> Result<(Bytes, RenderPath), ZarrError> {
    let ZarrTileFast256Params {
        gpu,
        stats,
        caches,
        store_url,
        validator,
        store,
        sel_var,
        geo,
        selection,
        tms_id,
        tms_epsg,
        coord,
        dst_crs,
        tile_bounds,
        opts,
        fmt,
    } = *params;
    let ifd_w = sel_var.meta.shape[sel_var.dims.x_axis] as u32;
    let ifd_h = sel_var.meta.shape[sel_var.dims.y_axis] as u32;
    let (rmin, rmax) = opts.rescale.unwrap_or((0.0, 255.0));
    let style = SingleBandStyle {
        rescale_min: rmin,
        rescale_max: rmax,
        colormap: opts.colormap,
        resample: opts.resample,
        format: fmt,
    };

    let plan = build_zarr_tile_plan::<256>(tms_id, coord, dst_crs, tile_bounds, geo);
    let Some(plan) = plan else {
        return Err(ZarrError::NotFound {
            key: format!(
                "tile {tms_id}/{}/{}/{} outside Zarr dataset bounds",
                coord.z, coord.x, coord.y
            ),
        });
    };
    let (c0, c1, r0, r1) = plan.src_pixel_bounds();
    let (sx, sy) = cogzilla_kernel::coord_plan_scale(&plan);
    let (pad_x, pad_y) = crate::zarr::grid_coords::zarr_resample_pad(opts.resample, sx, sy);
    let wx0 = (c0.max(0) as u32).saturating_sub(pad_x);
    let wy0 = (r0.max(0) as u32).saturating_sub(pad_y);
    let wx1 = ((c1.max(0) as u32) + 1 + pad_x).min(ifd_w);
    let wy1 = ((r1.max(0) as u32) + 1 + pad_y).min(ifd_h);

    let temporal_gpu = gpu.and_then(|g| g.temporal_cube_gpu());
    let wb = read_zarr_window(&ZarrWindowReadParams {
        store,
        caches,
        sel_var,
        selection,
        x0: wx0,
        y0: wy0,
        x1: wx1,
        y1: wy1,
        max_concurrency: 16,
        caps,
        nodata: opts.nodata,
        unscale: opts.unscale,
        gpu: temporal_gpu,
    })
    .await?;
    let refs = wb.block_refs();
    let src = configure_band_source(
        &wb,
        &refs,
        sel_var.meta.dtype,
        opts.unscale,
        opts.nodata,
        selection,
    );
    let lon_wrap_shift = geo.lon_0_360;
    let cache_key = gpu.and_then(|_| {
        make_zarr_slab_key(
            store_url,
            validator,
            &sel_var.store_prefix,
            selection,
            opts.unscale,
            lon_wrap_shift,
            opts.nodata,
            &src,
        )
    });
    let render_256 = |p: &CoordPlan<256>,
                      s: &cogzilla_kernel::BandSource<'_>,
                      st: &SingleBandStyle|
     -> Bytes {
        if s.is_complex() {
            let cm = opts.complex_mode.unwrap_or(ComplexMode::Amplitude);
            let mut eff = *st;
            if opts.rescale.is_none() {
                let (r0, r1) = cm.default_rescale();
                eff.rescale_min = r0;
                eff.rescale_max = r1;
            }
            if !opts.colormap_explicit && cm == ComplexMode::Phase {
                eff.colormap = ColormapName::from_str_opt("twilight").unwrap_or(ColormapName::Viridis);
            }
            render_complex_tile::<256>(p, s, &eff, cm)
        } else {
            render_single_band::<256>(p, s, st)
        }
    };

    let mut path = RenderPath::FusedCpu;
    let bytes = match fmt {
        OutputFormat::RawF32 => {
            let raw = if !src.is_complex()
                && let Some(gpu) = gpu
                && let Some(gpu_raw) = gpu
                    .try_render_single_band_f32_with_key(cache_key, &plan, &src, style.resample)
                    .await
            {
                if let Some(st) = stats {
                    st.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                }
                path = RenderPath::Gpu;
                gpu_raw
            } else {
                render_256(
                    &plan,
                    &src,
                    &SingleBandStyle {
                        format: OutputFormat::RawF32,
                        ..style
                    },
                )
            };
            let kind = resolve_zarr_tif_dtype(
                sel_var.meta.dtype,
                opts,
                None,
                matches!(selection, ZarrBandSelection::Temporal(_)),
            );
            encode_zarr_raw_tif(&raw, 256, 256, tile_bounds, tms_epsg, opts, kind)
        }
        OutputFormat::Npy => {
            let raw = if !src.is_complex()
                && let Some(gpu) = gpu
                && let Some(gpu_raw) = gpu
                    .try_render_single_band_f32_with_key(cache_key, &plan, &src, style.resample)
                    .await
            {
                if let Some(st) = stats {
                    st.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                }
                path = RenderPath::Gpu;
                gpu_raw
            } else {
                render_256(
                    &plan,
                    &src,
                    &SingleBandStyle {
                        format: OutputFormat::RawF32,
                        ..style
                    },
                )
            };
            let plane: Vec<f32> = raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            encode_zarr_npy(&plane, 256, 256, opts.return_mask)
        }
        _ => {
            if !src.is_complex()
                && let Some(gpu) = gpu
                && let Some(gpu_bytes) = gpu
                    .try_render_single_band_with_key(cache_key, &plan, &src, &style)
                    .await
            {
                if let Some(st) = stats {
                    st.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                }
                path = RenderPath::Gpu;
                gpu_bytes
            } else {
                render_256(&plan, &src, &style)
            }
        }
    };
    Ok((bytes, path))
}

/// Sample a single `(px, py)` coordinate (in `coord_crs` or WGS84) against a Zarr variable,
/// Parameters for [`query_zarr_point_result`].
pub struct ZarrPointQueryParams<'a, Z: ZarrStore> {
    pub caches: &'a ZarrCaches,
    pub store: &'a Z,
    pub sel_var: &'a SelectedVariable<'a>,
    pub geo: &'a ZarrGeo,
    pub selection: &'a ZarrBandSelection,
    pub px: f64,
    pub py: f64,
    pub coord_crs: Option<u16>,
    pub unscale: bool,
    pub nodata: Option<f64>,
    pub complex_mode: Option<ComplexMode>,
}

impl<Z: ZarrStore> std::fmt::Debug for ZarrPointQueryParams<'_, Z> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ZarrPointQueryParams")
            .field("px", &self.px)
            .field("py", &self.py)
            .finish_non_exhaustive()
    }
}

/// Sample a single `(px, py)` coordinate across one or more `(band_name, selection)` slices
/// and optionally evaluate a pointwise expression, returning a typed [`PointResult`].
pub async fn query_zarr_point_bands_result<Z: ZarrStore>(
    params: &ZarrPointQueryParams<'_, Z>,
    bands: &[(String, ZarrBandSelection)],
    expression: Option<&str>,
) -> Result<PointResult, ZarrError> {
    let ZarrPointQueryParams {
        caches,
        store,
        sel_var,
        geo,
        px,
        py,
        coord_crs,
        unscale,
        nodata,
        complex_mode,
        ..
    } = *params;
    let compiled_exprs = match expression {
        Some(raw) => Some(crate::zarr::ops::compile_zarr_pointwise_expressions(
            raw,
            bands.len(),
        )?),
        None => None,
    };
    let (lon, lat) = if let Some(epsg) = coord_crs {
        let src_crs = CrsModel::from_epsg(epsg).map_err(|e| ZarrError::UnsupportedCrs {
            crs: format!("EPSG:{epsg}"),
            detail: e.to_string(),
        })?;
        let (lon, lat) = src_crs.to_lonlat_deg(px, py);
        let norm = normalize_geographic_lon(lon).ok_or_else(|| ZarrError::NotFound {
            key: format!("longitude {px} out of range"),
        })?;
        (norm, lat)
    } else {
        let lon = normalize_geographic_lon(px).ok_or_else(|| ZarrError::NotFound {
            key: format!("longitude {px} out of range"),
        })?;
        (lon, py)
    };

    let proj =
        ZarrPointProjection::new(sel_var.meta, sel_var.dims.x_axis, sel_var.dims.y_axis, geo)?;
    let Some((col_f, row_f)) = proj.project_lonlat(lon, lat) else {
        return Err(ZarrError::NotFound {
            key: format!("point ({px}, {py}) outside Zarr dataset bounds"),
        });
    };
    let col = col_f.floor() as i32;
    let row = row_f.floor() as i32;
    if col < 0 || row < 0 || (col as i64) >= proj.ifd_w || (row as i64) >= proj.ifd_h {
        return Err(ZarrError::NotFound {
            key: format!("point ({px}, {py}) outside Zarr dataset bounds"),
        });
    }

    let caps = ZarrCaps::from_env();
    let mut values = Vec::with_capacity(bands.len());
    let mut band_names = Vec::with_capacity(bands.len());
    for (label, selection) in bands {
        let wb = read_zarr_window(&ZarrWindowReadParams {
            store,
            caches,
            sel_var,
            selection,
            x0: col as u32,
            y0: row as u32,
            x1: (col as u32) + 1,
            y1: (row as u32) + 1,
            max_concurrency: 1,
            caps: &caps,
            nodata,
            unscale,
            gpu: None,
        })
        .await?;
        let refs = wb.block_refs();
        let src = configure_band_source(&wb, &refs, sel_var.meta.dtype, unscale, nodata, selection);

        let val = if sel_var.meta.dtype.is_complex() && !selection.is_temporal() {
            let cm = complex_mode.unwrap_or(ComplexMode::Amplitude);
            let (re, im) = src.sample_complex_checked(col, row);
            let v = cogzilla_kernel::project_complex(re, im, cm);
            v.is_finite().then_some(f64::from(v))
        } else if sel_var.meta.dtype.needs_f64()
            || selection.is_temporal()
            || (unscale && sel_var.meta.scale_offset_f64().is_some())
        {
            let v = src.sample_f64_checked(col, row);
            (!v.is_nan()).then_some(v)
        } else {
            let v = src.sample_checked(col, row);
            (!v.is_nan()).then_some(f64::from(v))
        };
        values.push(val);
        band_names.push(label.clone());
    }

    if let Some(exprs) = compiled_exprs {
        let mut out_vals = Vec::with_capacity(exprs.len());
        let mut out_names = Vec::with_capacity(exprs.len());
        for (i, (_, prog)) in exprs.iter().enumerate() {
            let val = if prog.used_bands.is_empty() {
                if values.iter().all(Option::is_none) {
                    None
                } else {
                    let r = prog.eval(&[]);
                    r.is_finite().then_some(f64::from(r))
                }
            } else {
                let mut slot_vals = Vec::with_capacity(prog.used_bands.len());
                let mut any_fin = false;
                for &b in &prog.used_bands {
                    match values[usize::from(b - 1)] {
                        Some(v) if v.is_finite() => {
                            any_fin = true;
                            slot_vals.push(v as f32);
                        }
                        _ => slot_vals.push(f32::NAN),
                    }
                }
                if !any_fin {
                    None
                } else {
                    let r = prog.eval(&slot_vals);
                    r.is_finite().then_some(f64::from(r))
                }
            };
            out_vals.push(val);
            out_names.push(format!("b{}", i + 1));
        }
        return Ok(PointResult {
            coordinates: [px, py],
            values: out_vals,
            band_names: out_names,
        });
    }

    Ok(PointResult {
        coordinates: [px, py],
        values,
        band_names,
    })
}

/// returning a typed [`PointResult`].
pub async fn query_zarr_point_result<Z: ZarrStore>(
    params: &ZarrPointQueryParams<'_, Z>,
) -> Result<PointResult, ZarrError> {
    let single = [("b1".to_string(), params.selection.clone())];
    query_zarr_point_bands_result(params, &single, None).await
}

/// Compute output preview dimensions from native `(ifd_w, ifd_h)`, optional explicit `dims`,
/// and optional `max_size` (defaulting to 1024; `0` means full native capped at 2048).
pub fn compute_preview_dims(
    ifd_w: u32,
    ifd_h: u32,
    dims: Option<(u32, u32)>,
    max_size: Option<u32>,
) -> (u32, u32) {
    match dims {
        Some((w, h)) => (w, h),
        None => {
            let max_s = max_size.unwrap_or(1024);
            if max_s == 0 || (ifd_w <= max_s && ifd_h <= max_s) {
                (ifd_w.min(2048), ifd_h.min(2048))
            } else {
                let scale = (max_s as f64) / (ifd_w.max(ifd_h) as f64);
                (
                    ((ifd_w as f64 * scale).round() as u32).max(1),
                    ((ifd_h as f64 * scale).round() as u32).max(1),
                )
            }
        }
    }
}

/// Compute contour extraction grid dimensions `(out_w, out_h)` clamped to `2..=4096`.
pub fn compute_contour_grid_dims(
    ifd_w: u32,
    ifd_h: u32,
    dst_bounds: [f64; 4],
    width: Option<u32>,
    height: Option<u32>,
    max_size: Option<u32>,
) -> Result<(u32, u32), ZarrError> {
    if width.is_some_and(|w| w < 2) || height.is_some_and(|h| h < 2) {
        return Err(ZarrError::InvalidSelection {
            detail: "contour grid width and height must be >= 2".into(),
        });
    }
    let ifd_w = ifd_w.max(2);
    let ifd_h = ifd_h.max(2);
    let max_dim = match max_size {
        Some(0) => 4096,
        Some(m) => m.clamp(2, 4096),
        None => DEFAULT_CONTOUR_MAX_SIZE,
    };
    let dims = match (width, height) {
        (Some(w), Some(h)) => (w.clamp(2, 4096), h.clamp(2, 4096)),
        (w_opt, h_opt) => {
            let aspect = ((dst_bounds[2] - dst_bounds[0]).abs()
                / (dst_bounds[3] - dst_bounds[1]).abs().max(1e-12))
            .clamp(0.05, 20.0);
            match (w_opt, h_opt) {
                (Some(w), None) => (
                    w.clamp(2, 4096),
                    (((w as f64) / aspect).round() as u32).clamp(2, 4096),
                ),
                (None, Some(h)) => (
                    (((h as f64) * aspect).round() as u32).clamp(2, 4096),
                    h.clamp(2, 4096),
                ),
                _ => {
                    let nat_max = ifd_w.max(ifd_h).max(2);
                    let scale = (max_dim as f64 / nat_max as f64).min(1.0);
                    let w = ((ifd_w as f64 * scale).round() as u32).clamp(2, 4096);
                    let h = ((ifd_h as f64 * scale).round() as u32).clamp(2, 4096);
                    (w, h)
                }
            }
        }
    };
    Ok(dims)
}

/// Parameters for [`compute_zarr_whole_stats_json`].
pub struct ZarrWholeStatsParams<'a, Z: ZarrStore> {
    pub gpu: Option<&'a GpuBackend>,
    pub stats: Option<&'a EngineStats>,
    pub caches: &'a ZarrCaches,
    pub store_url: &'a str,
    pub validator: &'a str,
    pub store: &'a Z,
    pub sel_var: &'a SelectedVariable<'a>,
    pub selection: &'a ZarrBandSelection,
    pub unscale: bool,
    pub nodata: Option<f64>,
    pub opts: &'a StatsOptions,
}

impl<Z: ZarrStore> std::fmt::Debug for ZarrWholeStatsParams<'_, Z> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ZarrWholeStatsParams")
            .field("store_url", &self.store_url)
            .field("unscale", &self.unscale)
            .finish_non_exhaustive()
    }
}

/// Compute whole-array TiTiler band statistics JSON (`{ "b1": ... }`) for one or more Zarr
/// band selections, optionally applying a pointwise `expression`.
pub async fn compute_zarr_whole_stats_bands_json<Z: ZarrStore>(
    params: &ZarrWholeStatsParams<'_, Z>,
    bands: &[(String, ZarrBandSelection)],
    expression: Option<&str>,
) -> Result<Value, ZarrError> {
    let ZarrWholeStatsParams {
        gpu,
        stats,
        caches,
        store_url,
        validator,
        store,
        sel_var,
        unscale,
        nodata,
        opts,
        ..
    } = *params;
    let compiled_exprs = match expression {
        Some(raw) => Some(crate::zarr::ops::compile_zarr_pointwise_expressions(
            raw,
            bands.len(),
        )?),
        None => None,
    };
    let ifd_w = sel_var.meta.shape[sel_var.dims.x_axis] as u32;
    let ifd_h = sel_var.meta.shape[sel_var.dims.y_axis] as u32;
    let n_pix = (ifd_w as usize).saturating_mul(ifd_h as usize);
    let caps = ZarrCaps::from_env();

    if let Some(exprs) = compiled_exprs {
        let mut band_planes: Vec<Vec<f32>> = Vec::with_capacity(bands.len());
        for (_, selection) in bands {
            let wb = read_zarr_window(&ZarrWindowReadParams {
                store,
                caches,
                sel_var,
                selection,
                x0: 0,
                y0: 0,
                x1: ifd_w,
                y1: ifd_h,
                max_concurrency: 16,
                caps: &caps,
                nodata,
                unscale,
                gpu: gpu.and_then(|g| g.temporal_cube_gpu()),
            })
            .await?;
            let refs = wb.block_refs();
            let src = configure_band_source(&wb, &refs, sel_var.meta.dtype, unscale, nodata, selection);
            let mut pixels = Vec::with_capacity(n_pix);
            for r in 0..ifd_h as i32 {
                for c in 0..ifd_w as i32 {
                    pixels.push(src.sample_checked(c, r));
                }
            }
            band_planes.push(pixels);
        }
        let mut out = serde_json::Map::with_capacity(exprs.len());
        let mut expr_opts = opts.clone();
        expr_opts.hist_dtype = Some(HistDtype::Float32);
        for (idx, (expr_name, prog)) in exprs.iter().enumerate() {
            let eval_pixels = crate::zarr::ops::eval_zarr_expr_plane(prog, &band_planes, n_pix);
            let stat = compute_f32_band_stats_with_gpu(gpu, &eval_pixels, expr_name, &expr_opts);
            out.insert(format!("b{}", idx + 1), stat);
        }
        return Ok(Value::Object(out));
    }

    let mut out = serde_json::Map::with_capacity(bands.len());
    let is_wide_f64 = sel_var.meta.dtype.needs_f64()
        || (unscale
            && !sel_var.meta.dtype.is_complex()
            && sel_var.meta.scale_offset_f64().is_some());
    for (label, selection) in bands {
        let wb = read_zarr_window(&ZarrWindowReadParams {
            store,
            caches,
            sel_var,
            selection,
            x0: 0,
            y0: 0,
            x1: ifd_w,
            y1: ifd_h,
            max_concurrency: 16,
            caps: &caps,
            nodata,
            unscale,
            gpu: (!is_wide_f64)
                .then(|| gpu.and_then(|g| g.temporal_cube_gpu()))
                .flatten(),
        })
        .await?;
        let refs = wb.block_refs();
        let src = configure_band_source(&wb, &refs, sel_var.meta.dtype, unscale, nodata, selection);

        let band_stat = if is_wide_f64 {
            let mut pixels = Vec::with_capacity(n_pix);
            for r in 0..ifd_h as i32 {
                for c in 0..ifd_w as i32 {
                    pixels.push(src.sample_f64_checked(c, r));
                }
            }
            let mut f64_opts = opts.clone();
            if f64_opts.hist_dtype.is_none() {
                f64_opts.hist_dtype = Some(HistDtype::Float64);
            }
            compute_f64_band_stats(&pixels, &sel_var.name, &f64_opts)
        } else {
            let gpu_b1 = if !opts.categorical
                && opts.histogram_edges.is_none()
                && let Some(gpu) = gpu
                && ifd_w > 0
                && ifd_h > 0
            {
                let u_cols: Vec<f32> = (0..ifd_w).map(|c| c as f32).collect();
                let v_rows: Vec<f32> = (0..ifd_h).map(|r| r as f32).collect();
                let coords = BboxCoordSource::Separable {
                    u: &u_cols,
                    v: &v_rows,
                };
                let cache_key = make_zarr_slab_key(
                    store_url,
                    validator,
                    &sel_var.store_prefix,
                    selection,
                    unscale,
                    false,
                    nodata,
                    &src,
                );
                let hist_bins = opts.histogram_bins.clamp(1, 1000);
                gpu.try_render_bbox(
                    coords,
                    &GpuBboxBands::Single {
                        cache_key,
                        src: &src,
                    },
                    &GpuBboxOutput::Stats {
                        resample: ResampleMode::Nearest,
                        num_bins: hist_bins,
                        hist_range: opts.histogram_range,
                        percentiles: &opts.percentiles,
                    },
                )
                .and_then(GpuBboxResult::into_stats)
                .map(|gs| {
                    if let Some(st) = stats {
                        st.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                    }
                    let dtype = if selection.is_temporal() {
                        HistDtype::Float64
                    } else {
                        HistDtype::for_sample_type(
                            sel_var.meta.dtype,
                            unscale && src.scale_offset().is_some(),
                        )
                    };
                    gpu_band_stats_to_json(&gs, n_pix, &sel_var.name, opts, dtype, None)
                })
            } else {
                None
            };
            if let Some(val) = gpu_b1 {
                val
            } else {
                let mut pixels = Vec::with_capacity(n_pix);
                for r in 0..ifd_h as i32 {
                    for c in 0..ifd_w as i32 {
                        pixels.push(src.sample_checked(c, r));
                    }
                }
                compute_f32_band_stats_with_gpu(gpu, &pixels, &sel_var.name, opts)
            }
        };
        out.insert(label.clone(), band_stat);
    }
    Ok(Value::Object(out))
}

/// Compute whole-array TiTiler band statistics JSON (`{ "b1": ... }`) for a Zarr variable,
/// using the GPU reducer when available and beneficial.
pub async fn compute_zarr_whole_stats_json<Z: ZarrStore>(
    params: &ZarrWholeStatsParams<'_, Z>,
) -> Result<Value, ZarrError> {
    let single = [("b1".to_string(), params.selection.clone())];
    compute_zarr_whole_stats_bands_json(params, &single, None).await
}

/// Parse a `"{W}x{H}[.{ext}]"` path segment into `((width, height), ext)` within `1..=2048`.
pub fn parse_dims_ext(seg: &str) -> Result<((u32, u32), Option<&str>), ZarrError> {
    let (dims_part, ext) = seg
        .rfind('.')
        .map_or((seg, None), |p| (&seg[..p], Some(&seg[p + 1..])));
    let Some((ws, hs)) = dims_part.split_once('x').or_else(|| dims_part.split_once('X')) else {
        return Err(ZarrError::InvalidSelection {
            detail: format!("invalid dimensions segment {seg:?} (expected WxH)"),
        });
    };
    let (Ok(w), Ok(h)) = (ws.parse::<u32>(), hs.parse::<u32>()) else {
        return Err(ZarrError::InvalidSelection {
            detail: format!("invalid width/height in {seg:?}"),
        });
    };
    if w == 0 || h == 0 || w > 2048 || h > 2048 {
        return Err(ZarrError::InvalidSelection {
            detail: format!("dimensions {w}x{h} out of allowed range 1..=2048"),
        });
    }
    Ok(((w, h), ext))
}

/// Split an optional alphabetic format extension from a `"{minx},{miny},{maxx},{maxy}[.{ext}]"` segment.
pub fn split_bbox_ext(seg: &str) -> (String, Option<String>) {
    if let Some(pos) = seg.rfind('.') {
        let after = &seg[pos + 1..];
        if !after.is_empty() && after.bytes().all(|b| b.is_ascii_alphabetic()) {
            return (seg[..pos].to_string(), Some(after.to_string()));
        }
    }
    (seg.to_string(), None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_dims_ext_valid_and_invalid_cases() {
        assert_eq!(parse_dims_ext("256x128").unwrap(), ((256, 128), None));
        assert_eq!(
            parse_dims_ext("512X256.png").unwrap(),
            ((512, 256), Some("png"))
        );
        assert_eq!(parse_dims_ext("1x1").unwrap(), ((1, 1), None));
        assert_eq!(
            parse_dims_ext("2048x2048.tif").unwrap(),
            ((2048, 2048), Some("tif"))
        );

        for bad in ["256", "axb", "0x10", "10x0", "2049x10", "10x2049", ""] {
            assert!(
                matches!(parse_dims_ext(bad), Err(ZarrError::InvalidSelection { .. })),
                "expected InvalidSelection for {bad:?}"
            );
        }
    }

    #[test]
    fn split_bbox_ext_handles_decimals_extensions_and_edge_cases() {
        assert_eq!(
            split_bbox_ext("-10,40,-9,41.png"),
            ("-10,40,-9,41".into(), Some("png".into()))
        );
        assert_eq!(
            split_bbox_ext("-10.5,40.25,-9.5,41.75"),
            ("-10.5,40.25,-9.5,41.75".into(), None)
        );
        assert_eq!(
            split_bbox_ext("-10.5,40.25,-9.5,41.75.tif"),
            ("-10.5,40.25,-9.5,41.75".into(), Some("tif".into()))
        );
        assert_eq!(split_bbox_ext("0,0,1,1."), ("0,0,1,1.".into(), None));
        assert_eq!(split_bbox_ext("0,0,1,1.v2"), ("0,0,1,1.v2".into(), None));
    }

    #[test]
    fn compute_preview_dims_respects_explicit_max_size_and_caps() {
        assert_eq!(compute_preview_dims(4000, 2000, Some((320, 240)), Some(100)), (320, 240));
        assert_eq!(compute_preview_dims(100, 50, None, None), (100, 50));
        assert_eq!(compute_preview_dims(4000, 2000, None, None), (1024, 512));
        assert_eq!(compute_preview_dims(1000, 4000, None, None), (256, 1024));
        assert_eq!(compute_preview_dims(3000, 1500, None, Some(0)), (2048, 1500));
        assert_eq!(compute_preview_dims(500, 300, None, Some(0)), (500, 300));
        assert_eq!(compute_preview_dims(10_000, 1, None, Some(100)), (100, 1));
    }

    #[test]
    fn compute_contour_grid_dims_validates_and_scales_properly() {
        let bounds_2_to_1 = [0.0, 0.0, 20.0, 10.0];

        // width or height < 2 returns InvalidSelection.
        assert!(matches!(
            compute_contour_grid_dims(64, 64, bounds_2_to_1, Some(1), None, None),
            Err(ZarrError::InvalidSelection { .. })
        ));
        assert!(matches!(
            compute_contour_grid_dims(64, 64, bounds_2_to_1, None, Some(0), None),
            Err(ZarrError::InvalidSelection { .. })
        ));

        // Explicit width + height clamped to 2..=4096.
        assert_eq!(
            compute_contour_grid_dims(64, 64, bounds_2_to_1, Some(5000), Some(100), None).unwrap(),
            (4096, 100)
        );

        // Single explicit dimension derives the other from dst_bounds aspect ratio.
        assert_eq!(
            compute_contour_grid_dims(64, 64, bounds_2_to_1, Some(200), None, None).unwrap(),
            (200, 100)
        );
        assert_eq!(
            compute_contour_grid_dims(64, 64, bounds_2_to_1, None, Some(100), None).unwrap(),
            (200, 100)
        );

        // Neither specified: downscales native to max_size, never upscales, clamps >= 2.
        assert_eq!(
            compute_contour_grid_dims(1000, 500, bounds_2_to_1, None, None, Some(200)).unwrap(),
            (200, 100)
        );
        assert_eq!(
            compute_contour_grid_dims(64, 32, bounds_2_to_1, None, None, Some(512)).unwrap(),
            (64, 32)
        );
        assert_eq!(
            compute_contour_grid_dims(1, 1, bounds_2_to_1, None, None, None).unwrap(),
            (2, 2)
        );
        assert_eq!(
            compute_contour_grid_dims(8000, 4000, bounds_2_to_1, None, None, Some(0)).unwrap(),
            (4096, 2048)
        );

        // Degenerate zero-height bounds clamp aspect to 20.0.
        assert_eq!(
            compute_contour_grid_dims(64, 64, [0.0, 5.0, 10.0, 5.0], Some(200), None, None).unwrap(),
            (200, 10)
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    mod async_tests {
        use super::*;
        use crate::zarr::{OpenedZarrAsset, ZarrAssetOpenOpts, open_zarr_asset};
        use cogzilla_io::MemoryByteStore;
        use serde_json::json;
        use std::sync::Arc;

        fn f32_bytes(vals: &[f32]) -> Vec<u8> {
            vals.iter().flat_map(|v| v.to_le_bytes()).collect()
        }

        fn f64_bytes(vals: &[f64]) -> Vec<u8> {
            vals.iter().flat_map(|v| v.to_le_bytes()).collect()
        }

        fn insert_v2_2d_f32_store(
            mem: &MemoryByteStore,
            base: &str,
            scaled: bool,
        ) {
            let mut temp_attrs = json!({ "_ARRAY_DIMENSIONS": ["y", "x"] });
            if scaled {
                temp_attrs["scale_factor"] = json!(0.5);
                temp_attrs["add_offset"] = json!(100.0);
            }
            let zmeta = json!({
                "zarr_consolidated_format": 1,
                "metadata": {
                    ".zgroup": { "zarr_format": 2 },
                    ".zattrs": {},
                    "x/.zarray": {
                        "zarr_format": 2, "shape": [4], "chunks": [4],
                        "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
                    },
                    "x/.zattrs": { "_ARRAY_DIMENSIONS": ["x"], "standard_name": "longitude" },
                    "y/.zarray": {
                        "zarr_format": 2, "shape": [4], "chunks": [4],
                        "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
                    },
                    "y/.zattrs": { "_ARRAY_DIMENSIONS": ["y"], "standard_name": "latitude" },
                    "temp/.zarray": {
                        "zarr_format": 2, "shape": [4, 4], "chunks": [4, 4],
                        "dtype": "<f4", "compressor": null, "fill_value": "NaN", "order": "C", "filters": null
                    },
                    "temp/.zattrs": temp_attrs
                }
            });
            mem.insert(format!("{base}/.zmetadata"), zmeta.to_string().into_bytes());
            mem.insert(format!("{base}/x/0"), f64_bytes(&[0.5, 1.5, 2.5, 3.5]));
            mem.insert(format!("{base}/y/0"), f64_bytes(&[3.5, 2.5, 1.5, 0.5]));
            let grid: Vec<f32> = (0..16).map(|i| 10.0 + (i as f32) * 10.0).collect();
            mem.insert(format!("{base}/temp/0.0"), f32_bytes(&grid));
        }

        fn insert_v2_2d_f64_store(mem: &MemoryByteStore, base: &str) {
            let zmeta = json!({
                "zarr_consolidated_format": 1,
                "metadata": {
                    ".zgroup": { "zarr_format": 2 },
                    ".zattrs": {},
                    "x/.zarray": {
                        "zarr_format": 2, "shape": [4], "chunks": [4],
                        "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
                    },
                    "x/.zattrs": { "_ARRAY_DIMENSIONS": ["x"], "standard_name": "longitude" },
                    "y/.zarray": {
                        "zarr_format": 2, "shape": [4], "chunks": [4],
                        "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
                    },
                    "y/.zattrs": { "_ARRAY_DIMENSIONS": ["y"], "standard_name": "latitude" },
                    "elev/.zarray": {
                        "zarr_format": 2, "shape": [4, 4], "chunks": [4, 4],
                        "dtype": "<f8", "compressor": null, "fill_value": "NaN", "order": "C", "filters": null
                    },
                    "elev/.zattrs": { "_ARRAY_DIMENSIONS": ["y", "x"] }
                }
            });
            mem.insert(format!("{base}/.zmetadata"), zmeta.to_string().into_bytes());
            mem.insert(format!("{base}/x/0"), f64_bytes(&[0.5, 1.5, 2.5, 3.5]));
            mem.insert(format!("{base}/y/0"), f64_bytes(&[3.5, 2.5, 1.5, 0.5]));
            let grid: Vec<f64> = (0..16).map(|i| 1_000_000.0 + (i as f64) * 0.25).collect();
            mem.insert(format!("{base}/elev/0.0"), f64_bytes(&grid));
        }

        fn insert_v2_2d_complex64_store(mem: &MemoryByteStore, base: &str) {
            let zmeta = json!({
                "zarr_consolidated_format": 1,
                "metadata": {
                    ".zgroup": { "zarr_format": 2 },
                    ".zattrs": {},
                    "x/.zarray": {
                        "zarr_format": 2, "shape": [4], "chunks": [4],
                        "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
                    },
                    "x/.zattrs": { "_ARRAY_DIMENSIONS": ["x"], "standard_name": "longitude" },
                    "y/.zarray": {
                        "zarr_format": 2, "shape": [4], "chunks": [4],
                        "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
                    },
                    "y/.zattrs": { "_ARRAY_DIMENSIONS": ["y"], "standard_name": "latitude" },
                    "slc/.zarray": {
                        "zarr_format": 2, "shape": [4, 4], "chunks": [4, 4],
                        "dtype": "<c8", "compressor": null, "fill_value": null, "order": "C", "filters": null
                    },
                    "slc/.zattrs": { "_ARRAY_DIMENSIONS": ["y", "x"] }
                }
            });
            mem.insert(format!("{base}/.zmetadata"), zmeta.to_string().into_bytes());
            mem.insert(format!("{base}/x/0"), f64_bytes(&[0.5, 1.5, 2.5, 3.5]));
            mem.insert(format!("{base}/y/0"), f64_bytes(&[3.5, 2.5, 1.5, 0.5]));
            // Constant complex value (3.0, 4.0) => amplitude = 5.0, phase = atan2(4, 3).
            let mut raw = Vec::with_capacity(16 * 8);
            for _ in 0..16 {
                raw.extend_from_slice(&3.0f32.to_le_bytes());
                raw.extend_from_slice(&4.0f32.to_le_bytes());
            }
            mem.insert(format!("{base}/slc/0.0"), raw);
        }

        fn insert_v2_3d_time_store(mem: &MemoryByteStore, base: &str) {
            let zmeta = json!({
                "zarr_consolidated_format": 1,
                "metadata": {
                    ".zgroup": { "zarr_format": 2 },
                    ".zattrs": {},
                    "time/.zarray": {
                        "zarr_format": 2, "shape": [2], "chunks": [2],
                        "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
                    },
                    "time/.zattrs": { "_ARRAY_DIMENSIONS": ["time"] },
                    "x/.zarray": {
                        "zarr_format": 2, "shape": [4], "chunks": [4],
                        "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
                    },
                    "x/.zattrs": { "_ARRAY_DIMENSIONS": ["x"], "standard_name": "longitude" },
                    "y/.zarray": {
                        "zarr_format": 2, "shape": [4], "chunks": [4],
                        "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
                    },
                    "y/.zattrs": { "_ARRAY_DIMENSIONS": ["y"], "standard_name": "latitude" },
                    "temp/.zarray": {
                        "zarr_format": 2, "shape": [2, 4, 4], "chunks": [2, 4, 4],
                        "dtype": "<f4", "compressor": null, "fill_value": "NaN", "order": "C", "filters": null
                    },
                    "temp/.zattrs": { "_ARRAY_DIMENSIONS": ["time", "y", "x"] }
                }
            });
            mem.insert(format!("{base}/.zmetadata"), zmeta.to_string().into_bytes());
            mem.insert(format!("{base}/time/0"), f64_bytes(&[0.0, 1.0]));
            mem.insert(format!("{base}/x/0"), f64_bytes(&[0.5, 1.5, 2.5, 3.5]));
            mem.insert(format!("{base}/y/0"), f64_bytes(&[3.5, 2.5, 1.5, 0.5]));
            let mut data = Vec::with_capacity(32);
            // t=0: all 10.0, t=1: all 30.0
            data.extend(std::iter::repeat_n(10.0f32, 16));
            data.extend(std::iter::repeat_n(30.0f32, 16));
            mem.insert(format!("{base}/temp/0.0.0"), f32_bytes(&data));
        }

        async fn open_test_asset(
            mem: &MemoryByteStore,
            uri: &str,
            var: &str,
        ) -> Arc<OpenedZarrAsset<MemoryByteStore>> {
            let caches = Arc::new(ZarrCaches::new());
            open_zarr_asset(
                mem,
                &caches,
                uri,
                &ZarrAssetOpenOpts {
                    variable_hint: Some(var),
                    require_pinned: true,
                    ..Default::default()
                },
            )
            .await
            .expect("open_zarr_asset")
        }

        #[tokio::test]
        async fn render_zarr_tile_fast_256_png_rawf32_npy_fallback_and_oob() {
            let mem = MemoryByteStore::new();
            let uri = "mem://zarr-tile-test/render-2d.zarr";
            insert_v2_2d_f32_store(&mem, uri, false);
            let asset = open_test_asset(&mem, uri, "temp").await;
            let sel_var = asset.selected_variable();
            let selection = ZarrBandSelection::Single(asset.pinned.clone());
            let opts = ZarrRenderOpts {
                rescale: Some((0.0, 200.0)),
                colormap: ColormapName::Viridis,
                resample: ResampleMode::Nearest,
                ..Default::default()
            };
            let spec = ZarrRenderSpec::default();
            let caps = ZarrCaps::default();

            let base_params = ZarrTileRenderParams {
                gpu: None,
                stats: None,
                caches: &asset.caches,
                store_url: &asset.store_url,
                validator: &asset.validator,
                store: &asset.store,
                sel_var: &sel_var,
                geo: &asset.geo,
                selection: &selection,
                tms_id: "WorldCRS84Quad",
                tms_epsg: 4326,
                coord: TileCoord { z: 2, x: 4, y: 1 },
                dst_crs: &CrsModel::Geographic,
                tile_bounds: [0.0, 0.0, 4.0, 4.0],
                tile_size: 256,
                out_dim: 256,
                buffer: 0.0,
                opts: &opts,
                spec: &spec,
                fmt: OutputFormat::Png,
            };
            assert!(format!("{base_params:?}").contains("WorldCRS84Quad"));

            // 1. Fast 256x256 PNG
            let (png, path) =
                render_zarr_tile_raster_bytes_with_path_and_caps(&base_params, &caps)
                    .await
                    .unwrap();
            assert!(png.starts_with(b"\x89PNG"));
            assert!(matches!(path, RenderPath::FusedCpu | RenderPath::Gpu));

            // 2. Fast 256x256 RawF32 -> GeoTIFF (unset rescale/colormap so styled_array is false)
            let raw_opts = ZarrRenderOpts {
                resample: ResampleMode::Nearest,
                ..Default::default()
            };
            let raw_params = ZarrTileRenderParams {
                opts: &raw_opts,
                fmt: OutputFormat::RawF32,
                ..base_params
            };
            let (tif, _) =
                render_zarr_tile_raster_bytes_with_path_and_caps(&raw_params, &caps)
                    .await
                    .unwrap();
            assert!(tif.starts_with(b"II*\0") || tif.starts_with(b"MM\0*"));

            // 3. Fast 256x256 Npy -> NumPy array
            let npy_params = ZarrTileRenderParams {
                opts: &raw_opts,
                fmt: OutputFormat::Npy,
                ..base_params
            };
            let (npy, _) =
                render_zarr_tile_raster_bytes_with_path_and_caps(&npy_params, &caps)
                    .await
                    .unwrap();
            assert!(npy.starts_with(b"\x93NUMPY"));

            // 4. General fallback path (non-256 dimensions)
            let general_params = ZarrTileRenderParams {
                tile_size: 64,
                out_dim: 64,
                ..base_params
            };
            let (small_png, _) =
                render_zarr_tile_raster_bytes_with_path_and_caps(&general_params, &caps)
                    .await
                    .unwrap();
            assert!(small_png.starts_with(b"\x89PNG"));

            // 5. Tile outside dataset bounds returns NotFound
            let oob_params = ZarrTileRenderParams {
                tile_bounds: [50.0, 50.0, 54.0, 54.0],
                ..base_params
            };
            let oob_err =
                render_zarr_tile_raster_bytes_with_path_and_caps(&oob_params, &caps)
                    .await
                    .unwrap_err();
            assert!(matches!(oob_err, ZarrError::NotFound { .. }));
        }

        #[tokio::test]
        async fn render_zarr_tile_fast_256_complex64_amplitude_and_phase() {
            let mem = MemoryByteStore::new();
            let uri = "mem://zarr-tile-test/render-c64.zarr";
            insert_v2_2d_complex64_store(&mem, uri);
            let asset = open_test_asset(&mem, uri, "slc").await;
            let sel_var = asset.selected_variable();
            let selection = ZarrBandSelection::Single(asset.pinned.clone());
            let spec = ZarrRenderSpec::default();
            let caps = ZarrCaps::default();

            for mode in [None, Some(ComplexMode::Phase)] {
                let opts = ZarrRenderOpts {
                    complex_mode: mode,
                    resample: ResampleMode::Nearest,
                    ..Default::default()
                };
                let params = ZarrTileRenderParams {
                    gpu: None,
                    stats: None,
                    caches: &asset.caches,
                    store_url: &asset.store_url,
                    validator: &asset.validator,
                    store: &asset.store,
                    sel_var: &sel_var,
                    geo: &asset.geo,
                    selection: &selection,
                    tms_id: "WorldCRS84Quad",
                    tms_epsg: 4326,
                    coord: TileCoord { z: 2, x: 4, y: 1 },
                    dst_crs: &CrsModel::Geographic,
                    tile_bounds: [0.0, 0.0, 4.0, 4.0],
                    tile_size: 256,
                    out_dim: 256,
                    buffer: 0.0,
                    opts: &opts,
                    spec: &spec,
                    fmt: OutputFormat::Png,
                };
                let (png, _) =
                    render_zarr_tile_raster_bytes_with_path_and_caps(&params, &caps)
                        .await
                        .unwrap();
                assert!(png.starts_with(b"\x89PNG"));
            }
        }

        #[tokio::test]
        async fn query_zarr_point_wgs84_reprojected_scaled_complex_and_errors() {
            let mem = MemoryByteStore::new();
            let uri = "mem://zarr-tile-test/point-scaled.zarr";
            insert_v2_2d_f32_store(&mem, uri, true);
            let asset = open_test_asset(&mem, uri, "temp").await;
            let sel_var = asset.selected_variable();
            let selection = ZarrBandSelection::Single(asset.pinned.clone());

            // 1. Raw WGS84 point at top-left cell (0.5, 3.5) => value 10.0.
            let params = ZarrPointQueryParams {
                caches: &asset.caches,
                store: &asset.store,
                sel_var: &sel_var,
                geo: &asset.geo,
                selection: &selection,
                px: 0.5,
                py: 3.5,
                coord_crs: None,
                unscale: false,
                nodata: None,
                complex_mode: None,
            };
            assert!(format!("{params:?}").contains("ZarrPointQueryParams"));
            let pt = query_zarr_point_result(&params).await.unwrap();
            assert_eq!(pt.band_names, vec!["b1"]);
            assert!((pt.values[0].unwrap() - 10.0).abs() < 1e-4);

            // 2. Unscaled point: 10.0 * 0.5 + 100.0 = 105.0.
            let scaled_pt = query_zarr_point_result(&ZarrPointQueryParams {
                unscale: true,
                ..params
            })
            .await
            .unwrap();
            assert!((scaled_pt.values[0].unwrap() - 105.0).abs() < 1e-4);

            // 3. Reprojected point from EPSG:3857 corresponding to (0.5, 3.5) deg.
            let (mx, my) = CrsModel::from_epsg(3857)
                .unwrap()
                .from_lonlat_deg(0.5, 3.5);
            let proj_pt = query_zarr_point_result(&ZarrPointQueryParams {
                px: mx,
                py: my,
                coord_crs: Some(3857),
                ..params
            })
            .await
            .unwrap();
            assert!((proj_pt.values[0].unwrap() - 10.0).abs() < 1e-4);

            // 4. Unsupported coord_crs returns UnsupportedCrs.
            let bad_crs = query_zarr_point_result(&ZarrPointQueryParams {
                coord_crs: Some(9999),
                ..params
            })
            .await
            .unwrap_err();
            assert!(matches!(bad_crs, ZarrError::UnsupportedCrs { .. }));

            // 5. Out-of-bounds point and non-finite longitude return NotFound.
            let oob = query_zarr_point_result(&ZarrPointQueryParams {
                px: 50.0,
                py: 50.0,
                ..params
            })
            .await
            .unwrap_err();
            assert!(matches!(oob, ZarrError::NotFound { .. }));

            let bad_lon = query_zarr_point_result(&ZarrPointQueryParams {
                px: f64::NAN,
                py: 3.5,
                ..params
            })
            .await
            .unwrap_err();
            assert!(matches!(bad_lon, ZarrError::NotFound { .. }));

            // 6. Complex64 point query (3 + 4i => amplitude 5.0, phase atan2(4, 3)).
            let c_uri = "mem://zarr-tile-test/point-c64.zarr";
            insert_v2_2d_complex64_store(&mem, c_uri);
            let c_asset = open_test_asset(&mem, c_uri, "slc").await;
            let c_var = c_asset.selected_variable();
            let c_sel = ZarrBandSelection::Single(c_asset.pinned.clone());
            let amp = query_zarr_point_result(&ZarrPointQueryParams {
                caches: &c_asset.caches,
                store: &c_asset.store,
                sel_var: &c_var,
                geo: &c_asset.geo,
                selection: &c_sel,
                px: 0.5,
                py: 3.5,
                coord_crs: None,
                unscale: false,
                nodata: None,
                complex_mode: Some(ComplexMode::Amplitude),
            })
            .await
            .unwrap();
            assert!((amp.values[0].unwrap() - 5.0).abs() < 1e-4);

            let phase = query_zarr_point_result(&ZarrPointQueryParams {
                caches: &c_asset.caches,
                store: &c_asset.store,
                sel_var: &c_var,
                geo: &c_asset.geo,
                selection: &c_sel,
                px: 0.5,
                py: 3.5,
                coord_crs: None,
                unscale: false,
                nodata: None,
                complex_mode: Some(ComplexMode::Phase),
            })
            .await
            .unwrap();
            assert!((phase.values[0].unwrap() - 4.0f64.atan2(3.0)).abs() < 1e-4);
        }

        #[tokio::test]
        async fn query_zarr_point_bands_and_whole_stats_with_expressions_and_f64() {
            let mem = MemoryByteStore::new();
            let uri_3d = "mem://zarr-tile-test/bands-3d.zarr";
            insert_v2_3d_time_store(&mem, uri_3d);
            let asset_3d = open_test_asset(&mem, uri_3d, "temp").await;
            let sel_var_3d = asset_3d.selected_variable();
            let bands = vec![
                ("t0".to_string(), ZarrBandSelection::Single(vec![(0, 0)])),
                ("t1".to_string(), ZarrBandSelection::Single(vec![(0, 1)])),
            ];

            // 1. Multi-band point query with expressions (including constant expression).
            let pt_params = ZarrPointQueryParams {
                caches: &asset_3d.caches,
                store: &asset_3d.store,
                sel_var: &sel_var_3d,
                geo: &asset_3d.geo,
                selection: &bands[0].1,
                px: 0.5,
                py: 3.5,
                coord_crs: None,
                unscale: false,
                nodata: None,
                complex_mode: None,
            };
            let pt_raw = query_zarr_point_bands_result(&pt_params, &bands, None)
                .await
                .unwrap();
            assert_eq!(pt_raw.band_names, vec!["t0", "t1"]);
            assert!((pt_raw.values[0].unwrap() - 10.0).abs() < 1e-4);
            assert!((pt_raw.values[1].unwrap() - 30.0).abs() < 1e-4);

            let pt_expr = query_zarr_point_bands_result(&pt_params, &bands, Some("b2 - b1; 42"))
                .await
                .unwrap();
            assert_eq!(pt_expr.band_names, vec!["b1", "b2"]);
            assert!((pt_expr.values[0].unwrap() - 20.0).abs() < 1e-4);
            assert!((pt_expr.values[1].unwrap() - 42.0).abs() < 1e-4);

            // 2. Whole-array stats on multi-band with expression.
            let stats_opts = StatsOptions::default();
            let stats_params = ZarrWholeStatsParams {
                gpu: None,
                stats: None,
                caches: &asset_3d.caches,
                store_url: &asset_3d.store_url,
                validator: &asset_3d.validator,
                store: &asset_3d.store,
                sel_var: &sel_var_3d,
                selection: &bands[0].1,
                unscale: false,
                nodata: None,
                opts: &stats_opts,
            };
            assert!(format!("{stats_params:?}").contains("ZarrWholeStatsParams"));

            let expr_stats =
                compute_zarr_whole_stats_bands_json(&stats_params, &bands, Some("b2 - b1; b1 + b2"))
                    .await
                    .unwrap();
            assert!((expr_stats["b1"]["mean"].as_f64().unwrap() - 20.0).abs() < 1e-3);
            assert!((expr_stats["b2"]["mean"].as_f64().unwrap() - 40.0).abs() < 1e-3);

            // 3. Single-band f32 whole stats.
            let single_stats = compute_zarr_whole_stats_json(&stats_params).await.unwrap();
            assert!((single_stats["b1"]["mean"].as_f64().unwrap() - 10.0).abs() < 1e-3);
            assert_eq!(single_stats["b1"]["valid_pixels"].as_u64(), Some(16));

            // 4. Wide Float64 whole stats (exercises `is_wide_f64` -> `compute_f64_band_stats`).
            let uri_f64 = "mem://zarr-tile-test/stats-f64.zarr";
            insert_v2_2d_f64_store(&mem, uri_f64);
            let asset_f64 = open_test_asset(&mem, uri_f64, "elev").await;
            let sel_var_f64 = asset_f64.selected_variable();
            let sel_f64 = ZarrBandSelection::Single(asset_f64.pinned.clone());
            let f64_stats = compute_zarr_whole_stats_json(&ZarrWholeStatsParams {
                gpu: None,
                stats: None,
                caches: &asset_f64.caches,
                store_url: &asset_f64.store_url,
                validator: &asset_f64.validator,
                store: &asset_f64.store,
                sel_var: &sel_var_f64,
                selection: &sel_f64,
                unscale: false,
                nodata: None,
                opts: &stats_opts,
            })
            .await
            .unwrap();
            // Values: 1_000_000.0 + 0.25 * i for i in 0..16 => min=1_000_000.0, max=1_000_003.75, mean=1_000_001.875
            assert!((f64_stats["b1"]["min"].as_f64().unwrap() - 1_000_000.0).abs() < 1e-6);
            assert!((f64_stats["b1"]["max"].as_f64().unwrap() - 1_000_003.75).abs() < 1e-6);
            assert!((f64_stats["b1"]["mean"].as_f64().unwrap() - 1_000_001.875).abs() < 1e-6);
        }

        fn insert_v3_3d_f64_temporal_store(
            mem: &MemoryByteStore,
            base: &str,
            slice0_val: f64,
            slice1_val: f64,
        ) {
            let root = json!({
                "zarr_format": 3,
                "node_type": "group",
                "attributes": {},
                "consolidated_metadata": {
                    "kind": "inline",
                    "must_understand": false,
                    "metadata": {
                        "time": {
                            "zarr_format": 3,
                            "node_type": "array",
                            "shape": [2],
                            "data_type": "int64",
                            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2]}},
                            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                            "fill_value": 0,
                            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                            "dimension_names": ["time"],
                            "attributes": {}
                        },
                        "x": {
                            "zarr_format": 3,
                            "node_type": "array",
                            "shape": [4],
                            "data_type": "float64",
                            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4]}},
                            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                            "fill_value": "NaN",
                            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                            "dimension_names": ["x"],
                            "attributes": {"standard_name": "longitude", "units": "degrees_east"}
                        },
                        "y": {
                            "zarr_format": 3,
                            "node_type": "array",
                            "shape": [2],
                            "data_type": "float64",
                            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2]}},
                            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                            "fill_value": "NaN",
                            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                            "dimension_names": ["y"],
                            "attributes": {"standard_name": "latitude", "units": "degrees_north"}
                        },
                        "elev": {
                            "zarr_format": 3,
                            "node_type": "array",
                            "shape": [2, 2, 4],
                            "data_type": "float64",
                            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1, 2, 4]}},
                            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                            "fill_value": "NaN",
                            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                            "dimension_names": ["time", "y", "x"],
                            "attributes": {}
                        }
                    }
                }
            });
            mem.insert(format!("{base}/zarr.json"), root.to_string().into_bytes());
            mem.insert(
                format!("{base}/time/c/0"),
                [0i64, 1i64]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>(),
            );
            mem.insert(
                format!("{base}/x/c/0"),
                f64_bytes(&[-1.5, -0.5, 0.5, 1.5]),
            );
            mem.insert(format!("{base}/y/c/0"), f64_bytes(&[0.5, -0.5]));
            mem.insert(format!("{base}/elev/c/0/0/0"), f64_bytes(&[slice0_val; 8]));
            mem.insert(format!("{base}/elev/c/1/0/0"), f64_bytes(&[slice1_val; 8]));
        }

        #[tokio::test]
        async fn temporal_f64_whole_and_polygon_stats_preserve_precision_and_large_values() {
            use crate::zarr::selection::TemporalPlan;
            use crate::zarr::zonal::{ZarrMaskStatsParams, compute_zarr_mask_stats};
            use cogzilla_raster::TemporalOp;
            use cogzilla_zarr::{TemporalParams, TemporalSlice};
            use cogzilla_zonal::PolygonMask;

            let mem = MemoryByteStore::new();
            let poly_gj = json!({
                "type": "Feature",
                "properties": {},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[-2.0, -1.0], [2.0, -1.0], [2.0, 1.0], [-2.0, 1.0], [-2.0, -1.0]]]
                }
            });
            let (mask, _) = PolygonMask::from_geojson_in_crs(&poly_gj, None).unwrap();
            let stats_opts = StatsOptions::default();

            let assert_f64_close = |actual: Option<f64>, expected: f64, ctx: &str| {
                let v = actual.unwrap_or_else(|| panic!("{ctx}: expected {expected}, got None"));
                assert!(
                    (v - expected).abs() <= expected.abs() * 1e-12,
                    "{ctx}: expected {expected}, got {v}"
                );
            };

            for (label, s0, s1, expected) in [
                ("precise", 1.00000001_f64, 1.00000003_f64, 1.00000002_f64),
                ("large", 0.5e40_f64, 1.5e40_f64, 1e40_f64),
            ] {
                let uri = format!("mem://zarr-tile-test/temporal-f64-{label}.zarr");
                insert_v3_3d_f64_temporal_store(&mem, &uri, s0, s1);
                let asset = open_test_asset(&mem, &uri, "elev").await;
                let sel_var = asset.selected_variable();
                let temporal_sel = ZarrBandSelection::Temporal(TemporalPlan {
                    op: TemporalOp::Mean,
                    params: TemporalParams::default(),
                    time_axis: 0,
                    pinned: Vec::new(),
                    slices: vec![
                        TemporalSlice {
                            slice_idx: 0,
                            t_val: 0.0,
                            is_last: false,
                        },
                        TemporalSlice {
                            slice_idx: 1,
                            t_val: 1.0,
                            is_last: true,
                        },
                    ],
                });

                // 1. Whole-array temporal statistics (#1880).
                let whole = compute_zarr_whole_stats_json(&ZarrWholeStatsParams {
                    gpu: None,
                    stats: None,
                    caches: &asset.caches,
                    store_url: &asset.store_url,
                    validator: &asset.validator,
                    store: &asset.store,
                    sel_var: &sel_var,
                    selection: &temporal_sel,
                    unscale: false,
                    nodata: None,
                    opts: &stats_opts,
                })
                .await
                .unwrap();
                let whole_b1 = &whole["b1"];
                assert_eq!(whole_b1["valid_pixels"].as_u64(), Some(8), "{label} whole valid_pixels");
                assert_eq!(whole_b1["masked_pixels"].as_u64(), Some(0), "{label} whole masked_pixels");
                assert_f64_close(whole_b1["min"].as_f64(), expected, &format!("{label} whole min"));
                assert_f64_close(whole_b1["max"].as_f64(), expected, &format!("{label} whole max"));
                assert_f64_close(whole_b1["mean"].as_f64(), expected, &format!("{label} whole mean"));
                let whole_hist_sum: f64 = whole_b1["histogram"][0]
                    .as_array()
                    .expect("whole histogram counts")
                    .iter()
                    .map(|v| v.as_f64().unwrap())
                    .sum();
                assert_eq!(whole_hist_sum, 8.0, "{label} whole histogram count sum");

                // 2. Polygon temporal statistics with area_weighted = false (#1880).
                let poly = compute_zarr_mask_stats(&ZarrMaskStatsParams {
                    gpu_backend: None,
                    stats: None,
                    caches: &asset.caches,
                    store: &asset.store,
                    sel_var: &sel_var,
                    geo: &asset.geo,
                    selection: &temporal_sel,
                    mask: &mask,
                    area_weighted: false,
                    unscale: false,
                    nodata: None,
                    opts: &stats_opts,
                    empty_if_outside: false,
                    temporal_gpu: None,
                })
                .await
                .unwrap();
                let poly_b1 = &poly["b1"];
                assert_eq!(poly_b1["valid_pixels"].as_f64(), Some(8.0), "{label} poly valid_pixels");
                assert_eq!(poly_b1["masked_pixels"].as_f64(), Some(0.0), "{label} poly masked_pixels");
                assert_f64_close(poly_b1["min"].as_f64(), expected, &format!("{label} poly min"));
                assert_f64_close(poly_b1["max"].as_f64(), expected, &format!("{label} poly max"));
                assert_f64_close(poly_b1["mean"].as_f64(), expected, &format!("{label} poly mean"));
                let poly_hist_sum: f64 = poly_b1["histogram"][0]
                    .as_array()
                    .expect("poly histogram counts")
                    .iter()
                    .map(|v| v.as_f64().unwrap())
                    .sum();
                assert_eq!(poly_hist_sum, 8.0, "{label} poly histogram count sum");
            }
        }
    }
}

