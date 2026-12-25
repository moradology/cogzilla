//! Zarr tile fast-path rendering, single-point sampling, preview/contour dimension planning,
//! vector contour extraction, and whole-array statistics helpers.

use bytes::Bytes;
use cogzilla_kernel::{
    ColormapName, OutputFormat, SingleBandStyle, render_complex_tile, render_single_band,
};
use cogzilla_proj::{CoordPlan, CrsModel, TileCoord, normalize_geographic_lon};
use cogzilla_raster::ComplexMode;
use cogzilla_zarr::{ZarrCaps, ZarrError, ZarrGeo, ZarrStore};
#[cfg(feature = "zonal")]
use cogzilla_zonal::histogram::HistDtype;
#[cfg(feature = "zonal")]
use cogzilla_zonal::{StatsOptions, compute_f64_band_stats};
#[cfg(any(test, feature = "zonal"))]
use serde_json::Value;

#[cfg(feature = "zonal")]
use crate::band_stats::compute_f32_band_stats_with_gpu;
use crate::plan::{PointResult, RenderPath};
use crate::point_batch::ZarrPointProjection;
use crate::shims::DEFAULT_CONTOUR_MAX_SIZE;
use crate::zarr::ctx::{ZarrExecCtx, ZarrVarCtx};
use crate::zarr::grid_plan::build_zarr_tile_plan;
use crate::zarr::render::{
    ZarrBandSelection, ZarrCoordsTarget, ZarrRenderOpts, ZarrRenderSpec, configure_band_source,
    encode_zarr_npy, encode_zarr_raw_tif, make_zarr_slab_key_scalar, render_zarr_coords_with_ctx,
    resolve_zarr_tif_dtype, zarr_scientific_jxl_kind, zarr_wide_f64_dtype,
};
#[cfg(feature = "zonal")]
use crate::zarr::render_encode::{sample_window, zarr_meta_needs_f64};

pub(crate) struct ZarrTileTarget<'a> {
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

pub(crate) async fn render_zarr_tile_with_ctx<Z: ZarrStore>(
    ctx: ZarrExecCtx<'_, Z>,
    target: &ZarrTileTarget<'_>,
    caps: &ZarrCaps,
) -> Result<(Bytes, RenderPath), ZarrError> {
    let ZarrTileTarget {
        geo,
        selection,
        tms_epsg,
        dst_crs,
        tile_bounds,
        tile_size,
        out_dim,
        buffer,
        opts,
        spec,
        fmt,
        ..
    } = *target;
    let scientific_jxl = zarr_scientific_jxl_kind(
        ctx.var.sel_var.meta.dtype,
        opts,
        spec,
        fmt,
        selection.is_temporal(),
    )?
    .is_some();
    let use_wide_f64 = zarr_wide_f64_dtype(ctx.var.sel_var.meta, opts, spec, selection).is_some()
        && matches!(fmt, OutputFormat::Npy | OutputFormat::RawF32);
    let styled_array = matches!(fmt, OutputFormat::RawF32 | OutputFormat::Npy)
        && (opts.rescale.is_some()
            || opts.colormap_explicit
            || spec.custom_cmap.is_some()
            || spec.color_formula.is_some());
    // The fast CoordPlan and GPU paths assume bounded horizontal stencils.
    let needs_general = geo.x_topology().unique_samples().is_some()
        || (matches!(geo.grid, cogzilla_zarr::ZarrGrid::Rectilinear1D(_))
            && opts.resample.is_footprint())
        || spec.alg.is_some()
        || spec.expr.is_some()
        || spec.color_formula.is_some()
        || spec.custom_cmap.is_some()
        || buffer > 0.0
        || !opts.return_mask
        || scientific_jxl;

    if !use_wide_f64 && tile_size == 256 && out_dim == 256 && !needs_general && !styled_array {
        render_zarr_tile_fast_256_with_ctx(ctx, target, caps).await
    } else {
        render_zarr_coords_with_ctx(
            ctx,
            &ZarrCoordsTarget {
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

async fn render_zarr_tile_fast_256_with_ctx<Z: ZarrStore>(
    ctx: ZarrExecCtx<'_, Z>,
    target: &ZarrTileTarget<'_>,
    caps: &ZarrCaps,
) -> Result<(Bytes, RenderPath), ZarrError> {
    let sel_var = ctx.var.sel_var;
    let ZarrTileTarget {
        geo,
        selection,
        tms_id,
        tms_epsg,
        coord,
        dst_crs,
        tile_bounds,
        opts,
        fmt,
        ..
    } = *target;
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
        return Err(ZarrError::OutOfBounds {
            detail: format!(
                "tile {tms_id}/{}/{}/{} outside Zarr dataset bounds",
                coord.z, coord.x, coord.y
            ),
        });
    };
    let (c0, c1, r0, r1) = plan.src_pixel_bounds();
    let (sx, sy) = cogzilla_kernel::plan_fetch_scale(&plan, opts.resample);
    let (pad_x, pad_y) = crate::zarr::grid_coords::zarr_resample_pad(opts.resample, sx, sy);
    let wx0 = (c0.max(0) as u32).saturating_sub(pad_x);
    let wy0 = (r0.max(0) as u32).saturating_sub(pad_y);
    let wx1 = ((c1.max(0) as u32) + 1 + pad_x).min(ifd_w);
    let wy1 = ((r1.max(0) as u32) + 1 + pad_y).min(ifd_h);

    let wb = ctx
        .read_window_scalar(
            selection,
            (wx0, wy0, wx1, wy1),
            16,
            caps,
            opts.effective_nodata_scalar(),
            opts.unscale,
        )
        .await?;
    let refs = wb.block_refs();
    let src = configure_band_source(
        &wb,
        &refs,
        sel_var.meta.dtype,
        opts.unscale,
        opts.nodata,
        selection,
    )
    .with_origin(plan.origin());
    let lon_wrap_shift = geo.lon_0_360;
    let cache_key = ctx.gpu.and_then(|_| {
        make_zarr_slab_key_scalar(
            ctx.store_url,
            ctx.revision,
            &sel_var.store_prefix,
            selection,
            opts.unscale,
            lon_wrap_shift,
            opts.effective_nodata_scalar(),
            &src,
        )
    });
    let render_256 =
        |p: &CoordPlan<256>, s: &cogzilla_kernel::BandSource<'_>, st: &SingleBandStyle| -> Bytes {
            if s.is_complex() {
                let cm = opts.complex_mode.unwrap_or(ComplexMode::Amplitude);
                let mut eff = *st;
                if opts.rescale.is_none() {
                    let (r0, r1) = cm.default_rescale();
                    eff.rescale_min = r0;
                    eff.rescale_max = r1;
                }
                if !opts.colormap_explicit && cm == ComplexMode::Phase {
                    eff.colormap = cogzilla_kernel::parse_catalog_name("twilight")
                        .unwrap_or(ColormapName::Viridis);
                }
                render_complex_tile::<256>(p, s, &eff, cm)
            } else {
                render_single_band::<256>(p, s, st)
            }
        };

    match fmt {
        OutputFormat::RawF32 | OutputFormat::Npy => {
            let (raw, path) = if !src.is_complex()
                && let Some(gpu) = ctx.gpu
                && let Some(gpu_raw) = gpu
                    .try_render_single_band_f32_with_key(cache_key, &plan, &src, style.resample)
                    .await
            {
                ctx.record_gpu_dispatch();
                (gpu_raw, RenderPath::Gpu)
            } else {
                (
                    render_256(
                        &plan,
                        &src,
                        &SingleBandStyle {
                            format: OutputFormat::RawF32,
                            ..style
                        },
                    ),
                    RenderPath::FusedCpu,
                )
            };
            let bytes = if matches!(fmt, OutputFormat::RawF32) {
                let kind = resolve_zarr_tif_dtype(
                    sel_var.meta.dtype,
                    opts,
                    None,
                    matches!(selection, ZarrBandSelection::Temporal(_)),
                );
                encode_zarr_raw_tif(&raw, 256, 256, tile_bounds, tms_epsg, opts, kind)
            } else {
                let plane: Vec<f32> = raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                encode_zarr_npy(&plane, 256, 256, opts.return_mask)
            };
            Ok((bytes, path))
        }
        _ => {
            if !src.is_complex()
                && let Some(gpu) = ctx.gpu
                && let Some(gpu_bytes) = gpu
                    .try_render_single_band_with_key(cache_key, &plan, &src, &style)
                    .await
            {
                ctx.record_gpu_dispatch();
                Ok((gpu_bytes, RenderPath::Gpu))
            } else {
                Ok((render_256(&plan, &src, &style), RenderPath::FusedCpu))
            }
        }
    }
}

pub(crate) struct ZarrPointTarget {
    pub px: f64,
    pub py: f64,
    pub coord_crs: Option<u16>,
    pub unscale: bool,
    pub nodata: Option<cogzilla_raster::ScalarValue>,
    pub complex_mode: Option<ComplexMode>,
}

pub(crate) async fn query_zarr_point_bands_with_ctx<Z: ZarrStore>(
    ctx: ZarrVarCtx<'_, Z>,
    geo: &ZarrGeo,
    target: &ZarrPointTarget,
    caps: &ZarrCaps,
    bands: &[(String, ZarrBandSelection)],
    expression: Option<&str>,
) -> Result<PointResult, ZarrError> {
    let sel_var = ctx.sel_var;
    let ZarrPointTarget {
        px,
        py,
        coord_crs,
        unscale,
        nodata,
        complex_mode,
    } = *target;
    let compiled_exprs = match expression {
        Some(raw) => Some(crate::zarr::ops::compile_zarr_pointwise_expressions(
            raw,
            bands.len(),
        )?),
        None => None,
    };
    let (lon, lat) = if let Some(epsg) = coord_crs {
        let src_crs =
            CrsModel::from_epsg(u32::from(epsg)).map_err(|e| ZarrError::UnsupportedCrs {
                crs: format!("EPSG:{epsg}"),
                detail: e.to_string(),
            })?;
        let (lon, lat) = src_crs.to_lonlat_deg_raw(px, py);
        let norm = normalize_geographic_lon(lon).ok_or_else(|| ZarrError::OutOfBounds {
            detail: format!("longitude {px} out of range"),
        })?;
        (norm, lat)
    } else {
        let lon = normalize_geographic_lon(px).ok_or_else(|| ZarrError::OutOfBounds {
            detail: format!("longitude {px} out of range"),
        })?;
        (lon, py)
    };

    let proj =
        ZarrPointProjection::new(sel_var.meta, sel_var.dims.x_axis, sel_var.dims.y_axis, geo)?;
    let Some((col_f, row_f)) = proj.project_lonlat(lon, lat) else {
        return Err(ZarrError::OutOfBounds {
            detail: format!("point ({px}, {py}) outside Zarr dataset bounds"),
        });
    };
    let (Some(col), Some(row)) = (
        crate::point_batch::nearest_point_cell(col_f, proj.ifd_w),
        crate::point_batch::nearest_point_cell(row_f, proj.ifd_h),
    ) else {
        return Err(ZarrError::OutOfBounds {
            detail: format!("point ({px}, {py}) outside Zarr dataset bounds"),
        });
    };
    let (col, row) = (col as i32, row as i32);

    let mut exact_values = Vec::with_capacity(bands.len());
    let mut values = Vec::with_capacity(bands.len());
    let mut band_names = Vec::with_capacity(bands.len());
    for (label, selection) in bands {
        if !unscale
            && compiled_exprs.is_none()
            && matches!(
                sel_var.meta.dtype,
                crate::SampleType::Int64 | crate::SampleType::Uint64
            )
            && let ZarrBandSelection::Single(pinned) = selection
        {
            let n = ctx
                .read_integer_point_scalar(pinned, col, row, caps, nodata)
                .await?;
            values.push(n.as_ref().and_then(serde_json::Number::as_f64));
            exact_values.push(n);
            band_names.push(label.clone());
            continue;
        }
        let wb = ctx
            .read_window_scalar(
                selection,
                (col as u32, row as u32, (col as u32) + 1, (row as u32) + 1),
                1,
                caps,
                nodata,
                unscale,
                None,
            )
            .await?;
        let refs = wb.block_refs();
        let src = configure_band_source(
            &wb,
            &refs,
            sel_var.meta.dtype,
            unscale,
            nodata.map(cogzilla_raster::ScalarValue::as_f64),
            selection,
        );

        let val = if sel_var.meta.dtype.is_complex() && !selection.is_temporal() {
            let cm = complex_mode.unwrap_or(ComplexMode::Amplitude);
            let (re, im) = src.sample_complex_f64_checked(col, row);
            let v = cogzilla_kernel::project_complex_f64(re, im, cm);
            v.is_finite().then_some(v)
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
        exact_values.push(None);
        values.push(val);
        band_names.push(label.clone());
    }

    if let Some(exprs) = compiled_exprs {
        let mut out_vals = Vec::with_capacity(exprs.len());
        let mut out_names = Vec::with_capacity(exprs.len());
        for (i, (_, prog)) in exprs.iter().enumerate() {
            // Projected complex values need not fit `f32`.
            let val = if sel_var.meta.dtype.is_complex() {
                let slots: Vec<f64> = prog
                    .used_bands
                    .iter()
                    .map(|&b| values[usize::from(b - 1)].unwrap_or(f64::NAN))
                    .collect();
                let present = if slots.is_empty() {
                    values.iter().any(Option::is_some)
                } else {
                    slots.iter().any(|v| v.is_finite())
                };
                present
                    .then(|| prog.eval_f64(&slots))
                    .filter(|r| r.is_finite())
            } else if prog.used_bands.is_empty() {
                if !values.iter().flatten().any(|v| v.is_finite()) {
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
            exact_values: vec![],
            coordinates: [px, py],
            values: out_vals,
            band_names: out_names,
        });
    }

    Ok(PointResult {
        exact_values,
        coordinates: [px, py],
        values,
        band_names,
    })
}

/// Compute output preview dimensions from native `(ifd_w, ifd_h)`, optional explicit `dims`,
/// and optional `max_size` (defaulting to 1024; `0` means full native capped at 2048 while
/// preserving aspect ratio via [`crate::plan::dims::max_size_dims`]).
pub fn compute_preview_dims(
    ifd_w: u32,
    ifd_h: u32,
    dims: Option<(u32, u32)>,
    max_size: Option<u32>,
) -> (u32, u32) {
    match dims {
        Some((w, h)) => (w, h),
        None => {
            let cap = match max_size {
                Some(0) => 2048,
                Some(m) => m.min(4096),
                None => 1024,
            };
            crate::plan::dims::max_size_dims(ifd_w, ifd_h, cap)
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

#[cfg(all(test, feature = "zonal"))]
#[allow(clippy::too_many_arguments)]
pub(crate) async fn compute_zarr_whole_stats_bands_with_ctx<Z: ZarrStore>(
    ctx: ZarrExecCtx<'_, Z>,
    unscale: bool,
    nodata: Option<f64>,
    opts: &StatsOptions,
    caps: &ZarrCaps,
    bands: &[(String, ZarrBandSelection)],
    expression: Option<&str>,
    max_size: Option<u32>,
) -> Result<Value, ZarrError> {
    compute_zarr_whole_stats_bands_projected(
        ctx,
        unscale,
        nodata.map(cogzilla_raster::ScalarValue::F64),
        opts,
        caps,
        bands,
        expression,
        max_size,
        None,
    )
    .await
}

/// [`compute_zarr_whole_stats_bands_with_ctx`], projecting complex samples in `f64` by
/// `complex_mode` before expressions and statistics.
#[cfg(feature = "zonal")]
#[allow(clippy::too_many_arguments)]
pub(crate) async fn compute_zarr_whole_stats_bands_projected<Z: ZarrStore>(
    ctx: ZarrExecCtx<'_, Z>,
    unscale: bool,
    nodata: Option<cogzilla_raster::ScalarValue>,
    opts: &StatsOptions,
    caps: &ZarrCaps,
    bands: &[(String, ZarrBandSelection)],
    expression: Option<&str>,
    max_size: Option<u32>,
    complex_mode: Option<ComplexMode>,
) -> Result<Value, ZarrError> {
    let sel_var = ctx.var.sel_var;
    let compiled_exprs = match expression {
        Some(raw) => Some(crate::zarr::ops::compile_zarr_pointwise_expressions(
            raw,
            bands.len(),
        )?),
        None => None,
    };
    let ifd_w = sel_var.meta.shape[sel_var.dims.x_axis] as u32;
    let ifd_h = sel_var.meta.shape[sel_var.dims.y_axis] as u32;
    let (w, h) = crate::plan::dims::max_size_dims(ifd_w, ifd_h, max_size.unwrap_or(0));
    let native = (w, h) == (ifd_w, ifd_h);
    let scale = (ifd_w as f32 / w as f32, ifd_h as f32 / h as f32);
    // Build the pixel-center grid once, after the source read passes its caps.
    // A single output row or column needs the explicit footprint scale.
    let coords = std::sync::LazyLock::new(|| {
        let axis = |src: u32, dst: u32| {
            (0..dst)
                .map(|i| {
                    super::grid::compact_center(
                        (f64::from(i) + 0.5) * f64::from(src) / f64::from(dst),
                    )
                })
                .collect()
        };
        super::ZarrRectCoords::Separable {
            u_cols: axis(ifd_w, w),
            v_rows: axis(ifd_h, h),
        }
    });
    let (w, h) = (w as usize, h as usize);
    let mut out = serde_json::Map::with_capacity(bands.len());
    let mut band_planes = Vec::new();
    // Projected complex values need not fit `f32`, nor do expressions over them.
    let mut wide_planes = Vec::new();
    let needs_f64 = zarr_meta_needs_f64(sel_var.meta, unscale);
    let dtype = sel_var.meta.dtype;
    let integer_range = dtype
        .storable_range()
        .filter(|_| !native && opts.resample != cogzilla_kernel::ResampleMode::Nearest);
    for (label, selection) in bands {
        if compiled_exprs.is_none()
            && (native || opts.resample == cogzilla_kernel::ResampleMode::Nearest)
            && let Some(pinned) = exact_int64_slices(sel_var.meta, unscale, selection)
        {
            let data = read_exact_int64_band(
                ctx.var,
                pinned,
                &coords,
                (0, 0, ifd_w, ifd_h),
                (w, h),
                caps,
                nodata,
            )
            .await?;
            out.insert(
                label.clone(),
                exact_int64_stats(dtype, &data, (w, h), &sel_var.name, opts)?,
            );
            continue;
        }
        let projection = (dtype.is_complex() && !selection.is_temporal())
            .then(|| complex_mode.unwrap_or(ComplexMode::Amplitude));
        let is_wide_f64 = if compiled_exprs.is_some() {
            dtype.is_complex()
        } else {
            needs_f64 || projection.is_some()
        };
        let wb = ctx
            .var
            .read_window_scalar(
                selection,
                (0, 0, ifd_w, ifd_h),
                16,
                caps,
                nodata,
                unscale,
                (!is_wide_f64).then(|| ctx.temporal_gpu()).flatten(),
            )
            .await?;
        let refs = wb.block_refs();
        // Like COG statistics, round resampled integers before applying CF
        // scale/offset or expressions. Temporal reducers already produce floats.
        let range = integer_range.filter(|_| !selection.is_temporal());
        let src = configure_band_source(
            &wb,
            &refs,
            dtype,
            unscale && range.is_none(),
            nodata.map(cogzilla_raster::ScalarValue::as_f64),
            selection,
        );
        let finish = |value: f64| {
            let Some((lo, hi)) = range else { return value };
            let raw = value.round().clamp(lo, hi);
            if nodata.map(cogzilla_raster::ScalarValue::as_f64) == Some(raw) {
                return f64::NAN;
            }
            if unscale && let Some((factor, offset)) = wb.scale_offset {
                return raw * factor + offset;
            }
            raw
        };

        let footprint = || {
            (0..w * h).map(|i| {
                cogzilla_kernel::render::sample_native_footprint(
                    &src,
                    i,
                    w,
                    h,
                    opts.resample,
                    range.is_some(),
                )
            })
        };
        let projected = projection.map(|cm| {
            if native {
                sample_window((0, 0), (w, h), |c, r| project_complex_at(&src, c, r, cm))
            } else {
                coords.sample_scaled_f64(&src, w, h, scale, |u, v, sx, sy| {
                    cogzilla_kernel::sample_complex_f64_general_scaled(
                        &src,
                        u,
                        v,
                        sx,
                        sy,
                        opts.resample,
                        cm,
                    )
                })
            }
        });
        let band_stat = if is_wide_f64 {
            let mut pixels = if let Some(pixels) = projected {
                pixels
            } else if native {
                sample_window((0, 0), (w, h), |c, r| src.sample_f64_checked(c, r))
            } else if opts.resample.is_footprint() {
                footprint().collect()
            } else {
                coords.sample_plane_cpu_f64_with_fallback(&src, w, h, opts.resample, scale)
            };
            if range.is_some() {
                pixels.iter_mut().for_each(|v| *v = finish(*v));
            }
            if compiled_exprs.is_some() {
                wide_planes.push(pixels);
                continue;
            }
            let mut f64_opts = opts.clone();
            if f64_opts.hist_dtype.is_none() {
                f64_opts.hist_dtype = Some(HistDtype::Float64);
            }
            compute_f64_band_stats(&pixels, &sel_var.name, &f64_opts)
        } else {
            let mut pixels = if native {
                sample_window((0, 0), (w, h), |c, r| src.sample_checked(c, r))
            } else if opts.resample.is_footprint() {
                super::grid_coords::native_footprint_plane(
                    &src,
                    w,
                    h,
                    opts.resample,
                    range.is_some(),
                )
            } else {
                coords.sample_plane_cpu_with_fallback(&src, w, h, opts.resample, None, scale)
            };
            if range.is_some() {
                pixels
                    .iter_mut()
                    .for_each(|v| *v = finish(f64::from(*v)) as f32);
            }
            if compiled_exprs.is_some() {
                band_planes.push(pixels);
                continue;
            }
            compute_f32_band_stats_with_gpu(ctx.gpu, &pixels, &sel_var.name, opts)
        };
        out.insert(label.clone(), band_stat);
    }
    if let Some(exprs) = compiled_exprs {
        let mut expr_opts = opts.clone();
        expr_opts.hist_dtype = Some(if dtype.is_complex() {
            HistDtype::Float64
        } else {
            HistDtype::Float32
        });
        for (idx, (expr_name, prog)) in exprs.iter().enumerate() {
            let stat = if dtype.is_complex() {
                let pixels = crate::zarr::ops::eval_zarr_expr_plane_f64(prog, &wide_planes, w * h);
                compute_f64_band_stats(&pixels, expr_name, &expr_opts)
            } else {
                let pixels = crate::zarr::ops::eval_zarr_expr_plane(prog, &band_planes, w * h);
                compute_f32_band_stats_with_gpu(ctx.gpu, &pixels, expr_name, &expr_opts)
            };
            out.insert(format!("b{}", idx + 1), stat);
        }
    }
    Ok(Value::Object(out))
}

/// The pinned slices of a band whose statistics must read `int64`/`uint64` samples exactly:
/// values above `2^53` collapse in `f64`. CF scaling and temporal reducers produce floats.
#[cfg(feature = "zonal")]
pub(super) fn exact_int64_slices<'a>(
    meta: &cogzilla_zarr::ArrayMeta,
    unscale: bool,
    selection: &'a ZarrBandSelection,
) -> Option<&'a [(usize, u64)]> {
    let exact = matches!(
        meta.dtype,
        crate::SampleType::Int64 | crate::SampleType::Uint64
    ) && !(unscale && meta.scale_offset_f64().is_some());
    match selection {
        ZarrBandSelection::Single(pinned) if exact => Some(pinned),
        _ => None,
    }
}

/// Read `rect` and sample it at `coords` (nearest) into an exact 64-bit integer band.
#[cfg(feature = "zonal")]
pub(super) async fn read_exact_int64_band<Z: ZarrStore>(
    ctx: ZarrVarCtx<'_, Z>,
    pinned: &[(usize, u64)],
    coords: &super::ZarrRectCoords,
    (x0, y0, x1, y1): (u32, u32, u32, u32),
    (w, h): (usize, usize),
    caps: &ZarrCaps,
    nodata: Option<cogzilla_raster::ScalarValue>,
) -> Result<cogzilla_codec::BandData, ZarrError> {
    use super::grid_coords::ZarrExactInt64Plane;
    let var = ctx.sel_var;
    cogzilla_zarr::ChunkWindow::from_pixel_window_dims(var.meta, &var.dims, x0, y0, x1, y1)?
        .check_caps(var.meta, caps)?;
    let budget = &ctx.caches.working_mem;
    // The decoded window, the sampled plane and its validity.
    let bytes = cogzilla_rt::checked_working_bytes(&[(x1 - x0) as usize, (y1 - y0) as usize, 8])
        .and_then(|b| b.checked_add(cogzilla_rt::checked_working_bytes(&[w, h, 10])?))
        .ok_or_else(|| budget.reject_too_large(u64::MAX))?;
    let _lease = budget.try_acquire(bytes)?;
    let win = cogzilla_zarr::ChunkWindowRequest::new(&var.store_prefix, var.meta, x0, y0, x1, y1)
        .with_slices(&var.dims, pinned)
        .with_concurrency(16)
        .with_caps(*caps)
        .with_nodata_scalar(nodata)
        .read_chunk_window_exact_int64_with_probe(
            ctx.store,
            None,
            &crate::work::current_cancel_probe(),
        )
        .await?;
    ctx.caches.record_exact_int64_window_metrics(&win);
    let bits = |valid: Vec<bool>| Some(valid.into_iter().map(u8::from).collect());
    Ok(match coords.sample_plane_cpu_exact_int64(&win, w, h) {
        ZarrExactInt64Plane::I64 { vals, valid } => cogzilla_codec::BandData::I64 {
            data: vals.into_boxed_slice(),
            nodata: None,
            valid: bits(valid),
        },
        ZarrExactInt64Plane::U64 { vals, valid } => cogzilla_codec::BandData::U64 {
            data: vals.into_boxed_slice(),
            nodata: None,
            valid: bits(valid),
        },
    })
}

/// Dense statistics of an exact 64-bit integer band, as COG statistics accumulate them.
#[cfg(feature = "zonal")]
pub(super) fn exact_int64_stats(
    dtype: crate::SampleType,
    data: &cogzilla_codec::BandData,
    (w, h): (usize, usize),
    description: &str,
    opts: &StatsOptions,
) -> Result<Value, ZarrError> {
    let mut acc = cogzilla_zonal::band_stats_acc_for(dtype, w * h);
    acc.push_tile_unmasked(
        &cogzilla_zonal::band_data(data),
        w,
        w,
        h,
        cogzilla_zonal::TileTransformParams {
            unscale: false,
            scale: 1.0,
            offset: 0.0,
            nodata_override: None,
        },
    )
    .map_err(super::zonal::zonal_err)?;
    let mut stats = acc.finalize(&cogzilla_zonal::BandStatsFinalize {
        denom_pixels: w * h,
        description,
        opts,
        dtype: opts.hist_dtype.or(Some(HistDtype::Float64)),
        unscale: false,
        scale: 1.0,
        offset: 0.0,
        nodata_override: None,
    });
    exact_int64_moments(&mut stats, data, &|_| (1.0, 1.0));
    Ok(stats)
}

/// Replace the engine's `f64` moments of an exact integer band, over the covered and valid
/// samples only. `cover(i)` is `(coverage, weight)` of sample `i`.
///
/// The engine takes deviations from an `f64` mean, which loses a spread of a few units above
/// `2^53`, so `std` is taken on offsets from the covered minimum. At unit coverage `sum` (and, at
/// unit weight, `mean`) come from the exact integer sum.
#[cfg(feature = "zonal")]
pub(super) fn exact_int64_moments(
    stats: &mut Value,
    data: &cogzilla_codec::BandData,
    cover: &dyn Fn(usize) -> (f64, f64),
) {
    let samples = || {
        (0..data.len()).filter_map(|i| {
            let v = data
                .get_i64(i)
                .map(i128::from)
                .or_else(|| data.get_u64(i).map(i128::from))?;
            let (coverage, weight) = cover(i);
            (coverage > cogzilla_zonal::COV_EPS).then_some((v, coverage, weight))
        })
    };
    let Some(base) = samples().map(|s| s.0).min() else {
        return;
    };
    let (mut total, mut offsets, mut sum) = (0.0f64, 0.0f64, 0i128);
    let (mut unit_coverage, mut unit_weight) = (true, true);
    for (v, coverage, weight) in samples() {
        total += weight;
        offsets += weight * (v - base) as f64;
        sum += v;
        unit_coverage &= coverage == 1.0;
        unit_weight &= weight == 1.0;
    }
    if total <= 0.0 {
        return;
    }
    let mean = offsets / total;
    let squares: f64 = samples()
        .map(|(v, _, weight)| weight * ((v - base) as f64 - mean).powi(2))
        .sum();
    stats["std"] = (squares / total).sqrt().into();
    if unit_coverage {
        stats["sum"] = (sum as f64).into();
        if unit_weight {
            stats["mean"] = (sum as f64 / total).into();
        }
    }
}

#[cfg(feature = "zonal")]
pub(super) fn project_complex_at(
    src: &cogzilla_kernel::BandSource<'_>,
    col: i32,
    row: i32,
    mode: ComplexMode,
) -> f64 {
    let (re, im) = src.sample_complex_f64_checked(col, row);
    cogzilla_kernel::project_complex_f64(re, im, mode)
}

/// Parse a `"{W}x{H}[.{ext}]"` path segment into `((width, height), ext)` within `1..=4096`.
pub fn parse_dims_ext(seg: &str) -> Result<((u32, u32), Option<&str>), ZarrError> {
    let (dims_part, ext) = seg
        .rfind('.')
        .map_or((seg, None), |p| (&seg[..p], Some(&seg[p + 1..])));
    let Some((ws, hs)) = dims_part
        .split_once('x')
        .or_else(|| dims_part.split_once('X'))
    else {
        return Err(ZarrError::InvalidSelection {
            detail: format!("invalid dimensions segment {seg:?} (expected WxH)"),
        });
    };
    let (Ok(w), Ok(h)) = (ws.parse::<u32>(), hs.parse::<u32>()) else {
        return Err(ZarrError::InvalidSelection {
            detail: format!("invalid width/height in {seg:?}"),
        });
    };
    if w == 0 || h == 0 || w > 4096 || h > 4096 {
        return Err(ZarrError::InvalidSelection {
            detail: format!("dimensions {w}x{h} out of allowed range 1..=4096"),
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
mod tests;
