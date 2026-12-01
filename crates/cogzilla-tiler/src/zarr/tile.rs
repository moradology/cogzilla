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
use serde_json::{Value, json};

use crate::band_stats::{compute_f32_band_stats_with_gpu, gpu_band_stats_to_json};
use crate::engine_stats::EngineStats;
use crate::gpu::{BboxCoordSource, GpuBackend, GpuBboxBands, GpuBboxOutput, GpuBboxResult};
use crate::plan::{PointResult, RenderPath};
use crate::point_batch::ZarrPointProjection;
use crate::vector::{
    ContourExtractSpec, DEFAULT_CONTOUR_MAX_SIZE, VectorExtractMode, VectorTileFormat,
    extract_vector_geojson, extract_vector_mvt,
};
use crate::zarr::cache::ZarrCaches;
use crate::zarr::grid_plan::build_zarr_tile_plan;
use crate::zarr::render::{
    ZarrBandSelection, ZarrCoordsRenderParams, ZarrRectScalarParams, ZarrRenderOpts,
    ZarrRenderSpec, ZarrWindowReadParams, configure_band_source, encode_zarr_npy,
    encode_zarr_raw_tif, make_zarr_slab_key, read_zarr_window,
    render_zarr_coords_to_bytes_with_path, render_zarr_rect_scalar_plane, resolve_zarr_tif_dtype,
    zarr_wide_f64_dtype,
};

/// Parameters for [`render_zarr_tile_raster_bytes`] and [`render_zarr_tile_raster_bytes_with_path`].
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

/// Parameters for [`render_zarr_tile_fast_256`].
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
    let use_wide_f64 = zarr_wide_f64_dtype(sel_var.meta, opts, selection).is_some()
        && matches!(fmt, OutputFormat::Npy | OutputFormat::RawF32);
    let styled_tif = fmt == OutputFormat::RawF32
        && (opts.rescale.is_some()
            || opts.colormap_explicit
            || opts.has_colormap_override
            || opts.has_color_formula);
    let needs_general = opts.has_algorithm
        || opts.has_expression
        || opts.has_color_formula
        || opts.has_colormap_override
        || buffer > 0.0
        || !opts.return_mask;

    if !use_wide_f64 && tile_size == 256 && !needs_general && !styled_tif {
        render_zarr_tile_fast_256_with_path(&ZarrTileFast256Params {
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
        })
        .await
    } else {
        render_zarr_coords_to_bytes_with_path(&ZarrCoordsRenderParams {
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
        })
        .await
    }
}

/// Render a Zarr raster tile, automatically choosing the fast 256×256 path when applicable
/// and falling back to general rendering otherwise.
pub async fn render_zarr_tile_raster_bytes<Z: ZarrStore>(
    params: &ZarrTileRenderParams<'_, Z>,
) -> Result<Bytes, ZarrError> {
    render_zarr_tile_raster_bytes_with_path(params)
        .await
        .map(|(b, _)| b)
}

/// Fast-path 256×256 Zarr tile renderer (CPU + optional GPU slab cache), returning encoded bytes
/// for PNG/WebP/JPEG, GeoTIFF (`OutputFormat::RawF32`), or NumPy (`OutputFormat::Npy`).
pub async fn render_zarr_tile_fast_256<Z: ZarrStore>(
    params: &ZarrTileFast256Params<'_, Z>,
) -> Result<Bytes, ZarrError> {
    render_zarr_tile_fast_256_with_path(params)
        .await
        .map(|(b, _)| b)
}

async fn render_zarr_tile_fast_256_with_path<Z: ZarrStore>(
    params: &ZarrTileFast256Params<'_, Z>,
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
    let pad = 2u32;
    let wx0 = (c0.max(0) as u32).saturating_sub(pad);
    let wy0 = (r0.max(0) as u32).saturating_sub(pad);
    let wx1 = ((c1.max(0) as u32) + 1 + pad).min(ifd_w);
    let wy1 = ((r1.max(0) as u32) + 1 + pad).min(ifd_h);

    let caps = ZarrCaps::from_env();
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
        caps: &caps,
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
            lon_wrap_shift,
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
/// Parameters for [`query_zarr_point_result`] and [`query_zarr_point_single`].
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

/// returning a typed [`PointResult`].
pub async fn query_zarr_point_result<Z: ZarrStore>(
    params: &ZarrPointQueryParams<'_, Z>,
) -> Result<PointResult, ZarrError> {
    let ZarrPointQueryParams {
        caches,
        store,
        sel_var,
        geo,
        selection,
        px,
        py,
        coord_crs,
        unscale,
        nodata,
        complex_mode,
    } = *params;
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
    } else if sel_var.meta.dtype.needs_f64() || selection.is_temporal() {
        let v = src.sample_f64_checked(col, row);
        (!v.is_nan()).then_some(v)
    } else {
        let v = src.sample_checked(col, row);
        (!v.is_nan()).then_some(f64::from(v))
    };

    Ok(PointResult {
        coordinates: [px, py],
        values: vec![val],
        band_names: vec!["b1".into()],
    })
}

/// Sample a single `(px, py)` coordinate (in `coord_crs` or WGS84) against a Zarr variable,
/// returning `{ "coordinates": [px, py], "values": [val], "band_names": ["b1"] }`.
pub async fn query_zarr_point_single<Z: ZarrStore>(
    params: &ZarrPointQueryParams<'_, Z>,
) -> Result<Value, ZarrError> {
    let pt = query_zarr_point_result(params).await?;
    Ok(json!(pt))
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

/// Parameters for [`extract_zarr_contours_bytes`].
pub struct ZarrContourExtractParams<'a, Z: ZarrStore> {
    pub gpu: Option<&'a GpuBackend>,
    pub caches: &'a ZarrCaches,
    pub store: &'a Z,
    pub sel_var: &'a SelectedVariable<'a>,
    pub geo: &'a ZarrGeo,
    pub selection: &'a ZarrBandSelection,
    pub dst_crs: &'a CrsModel,
    pub dst_bounds: [f64; 4],
    pub out_w: u32,
    pub out_h: u32,
    pub opts: &'a ZarrRenderOpts,
    pub render_spec: ZarrRenderSpec,
    pub mode: ResampleMode,
    pub mode_extract: VectorExtractMode,
    pub vfmt: VectorTileFormat,
    pub contour_spec: &'a ContourExtractSpec,
}

impl<Z: ZarrStore> std::fmt::Debug for ZarrContourExtractParams<'_, Z> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ZarrContourExtractParams")
            .field("out_w", &self.out_w)
            .field("out_h", &self.out_h)
            .finish_non_exhaustive()
    }
}

/// Extract vector contours / isolines / polygonized features from a Zarr variable over `dst_bounds`,
/// returning encoded GeoJSON or MVT bytes.
pub async fn extract_zarr_contours_bytes<Z: ZarrStore>(
    params: ZarrContourExtractParams<'_, Z>,
) -> Result<Vec<u8>, ZarrError> {
    let ZarrContourExtractParams {
        gpu,
        caches,
        store,
        sel_var,
        geo,
        selection,
        dst_crs,
        dst_bounds,
        out_w,
        out_h,
        opts,
        render_spec,
        mode,
        mode_extract,
        vfmt,
        contour_spec,
    } = params;
    let (plane, render_spec, _halo) = render_zarr_rect_scalar_plane(ZarrRectScalarParams {
        store,
        caches,
        sel_var,
        geo,
        selection,
        dst_crs,
        dst_bounds,
        out_w,
        out_h,
        opts,
        spec: render_spec,
        mode_override: Some(mode),
        gpu: gpu.and_then(|g| g.temporal_cube_gpu()),
    })
    .await?;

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

    let grid = cogzilla_kernel::vector::ContourGrid::from_pixel_centers(
        dst_bounds,
        out_w as usize,
        out_h as usize,
        vals,
    )
    .map_err(|e| ZarrError::InvalidSelection { detail: e })?;
    match vfmt {
        VectorTileFormat::GeoJson => {
            extract_vector_geojson(&grid, dst_crs, dst_crs, mode_extract, contour_spec)
        }
        VectorTileFormat::Mvt => {
            extract_vector_mvt(&grid, dst_bounds, mode_extract, contour_spec, 0)
        }
    }
    .map_err(|e| ZarrError::InvalidSelection {
        detail: e.to_string(),
    })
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

/// Compute whole-array TiTiler band statistics JSON (`{ "b1": ... }`) for a Zarr variable,
/// using the GPU reducer when available and beneficial.
pub async fn compute_zarr_whole_stats_json<Z: ZarrStore>(
    params: &ZarrWholeStatsParams<'_, Z>,
) -> Result<Value, ZarrError> {
    let ZarrWholeStatsParams {
        gpu,
        stats,
        caches,
        store_url,
        validator,
        store,
        sel_var,
        selection,
        unscale,
        nodata,
        opts,
    } = *params;
    let ifd_w = sel_var.meta.shape[sel_var.dims.x_axis] as u32;
    let ifd_h = sel_var.meta.shape[sel_var.dims.y_axis] as u32;
    let caps = ZarrCaps::from_env();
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
                false,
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
            compute_f32_band_stats_with_gpu(gpu, &pixels, &sel_var.name, opts)
        }
    };
    Ok(json!({ "b1": b1 }))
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

/// Parameters for [`render_zarr_contours_full`].
pub struct ZarrContoursFullParams<'a, Z: ZarrStore> {
    pub gpu: Option<&'a GpuBackend>,
    pub caches: &'a ZarrCaches,
    pub store: &'a Z,
    pub sel_var: &'a SelectedVariable<'a>,
    pub geo: &'a ZarrGeo,
    pub selection: &'a ZarrBandSelection,
    pub algorithm: Option<&'a str>,
    pub format_param: Option<&'a str>,
    pub contour_spec: &'a ContourExtractSpec,
    pub bbox_param: Option<[f64; 4]>,
    pub bbox_crs: Option<&'a (CrsModel, u16)>,
    pub coord_crs: Option<u16>,
    pub dst_crs_epsg: Option<u16>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub max_size: Option<u32>,
    pub resample_explicit: bool,
    pub resample_mode: ResampleMode,
    pub opts: &'a ZarrRenderOpts,
    pub render_spec: ZarrRenderSpec,
}

impl<Z: ZarrStore> std::fmt::Debug for ZarrContoursFullParams<'_, Z> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ZarrContoursFullParams")
            .field("algorithm", &self.algorithm)
            .field("format_param", &self.format_param)
            .finish_non_exhaustive()
    }
}

/// Parse `/zarr/contours` extraction mode and output format, resolve bounds and grid dimensions,
/// and extract encoded GeoJSON/MVT bytes along with `(dst_bounds, dst_epsg, out_w, out_h, content_type)`.
pub async fn render_zarr_contours_full<Z: ZarrStore>(
    params: ZarrContoursFullParams<'_, Z>,
) -> Result<(Vec<u8>, [f64; 4], u16, u32, u32, &'static str), ZarrError> {
    let ZarrContoursFullParams {
        gpu,
        caches,
        store,
        sel_var,
        geo,
        selection,
        algorithm,
        format_param,
        contour_spec,
        bbox_param,
        bbox_crs,
        coord_crs,
        dst_crs_epsg,
        width,
        height,
        max_size,
        resample_explicit,
        resample_mode,
        opts,
        render_spec,
    } = params;
    let mode_extract = VectorExtractMode::from_contours_route_algorithm(algorithm).map_err(|e| {
        ZarrError::InvalidSelection {
            detail: e.to_string(),
        }
    })?;
    let vfmt = match format_param.map(str::trim) {
        None | Some("") => VectorTileFormat::GeoJson,
        Some(ext) => VectorTileFormat::from_ext(ext).ok_or_else(|| ZarrError::InvalidSelection {
            detail: format!("unsupported /contours format '{ext}' (use geojson, mvt, or pbf)"),
        })?,
    };
    let (dst_crs, dst_epsg, dst_bounds) = crate::zarr::ops::resolve_zarr_contours_bounds(
        geo,
        bbox_param,
        bbox_crs,
        coord_crs,
        dst_crs_epsg,
    )?;
    let (out_w, out_h) = compute_contour_grid_dims(
        sel_var.meta.shape[sel_var.dims.x_axis] as u32,
        sel_var.meta.shape[sel_var.dims.y_axis] as u32,
        dst_bounds,
        width,
        height,
        max_size,
    )?;
    let mode = if resample_explicit {
        resample_mode
    } else if mode_extract == VectorExtractMode::Polygonize {
        ResampleMode::Nearest
    } else {
        ResampleMode::Bilinear
    };
    let bytes = extract_zarr_contours_bytes(ZarrContourExtractParams {
        gpu,
        caches,
        store,
        sel_var,
        geo,
        selection,
        dst_crs: &dst_crs,
        dst_bounds,
        out_w,
        out_h,
        opts,
        render_spec,
        mode,
        mode_extract,
        vfmt,
        contour_spec,
    })
    .await?;
    Ok((bytes, dst_bounds, dst_epsg, out_w, out_h, vfmt.content_type()))
}
