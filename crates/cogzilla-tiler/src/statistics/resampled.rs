//! Resampled preview statistics and polygon window sizing.

use std::sync::Arc;

use cogzilla_io::OpenedCog;
use cogzilla_kernel::OutputFormat;
use cogzilla_rt::{WorkingMemorySite, checked_working_bytes};
use cogzilla_zonal::{HistDtype, StatsOptions};

use crate::band_stats::{BandStatsAcc, BandStatsFinalize};
use crate::bbox::{BboxRenderRequest, render_bbox_with_request};
use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::error::TilerError;
use crate::plan::RenderStyle;
use crate::work::{Admitted, resize_lease_checked};

pub(super) struct ResampledStatsParams<'a> {
    pub(super) cog: &'a Arc<OpenedCog>,
    pub(super) crs: &'a cogzilla_proj::CrsModel,
    pub(super) out_w: usize,
    pub(super) out_h: usize,
    pub(super) unscale: bool,
    pub(super) nodata_override: Option<f64>,
    pub(super) opts: &'a StatsOptions,
}

/// A whole raster's statistics read at `out_w`×`out_h` with a resampling other than nearest,
/// as rio-tiler takes them: from its preview, which GDAL reads with that resampling. The read
/// is the one `/preview` draws (GDAL's kernels, widened when shrinking); a resampled value
/// is put into an integer band's type as GDAL puts it, rounded to the nearest and held to
/// the type's range, and one that lands on the nodata value is masked, as rio-tiler masks
/// it (a cubic kernel's undershoot beside nodata 0); then scales and offsets (`unscale`) and
/// band math are applied to those values, as rio-tiler applies them after the read.
pub(super) async fn compute_resampled_statistics<S: CogBlockStore>(
    engine: &TilerContext<S>,
    p: &ResampledStatsParams<'_>,
) -> Result<serde_json::Value, TilerError> {
    compute_on_target(engine, p, None).await
}

#[cfg(all(feature = "stac", feature = "native-io", not(target_arch = "wasm32")))]
pub(crate) async fn compute_cog_grid_statistics<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cog: &Arc<OpenedCog>,
    grid: &cogzilla_tms::GeoBox,
    unscale: bool,
    nodata_override: Option<f64>,
    opts: &StatsOptions,
) -> Result<serde_json::Value, TilerError> {
    compute_on_target(
        engine,
        &ResampledStatsParams {
            cog,
            crs: &grid.crs,
            out_w: grid.width as usize,
            out_h: grid.height as usize,
            unscale,
            nodata_override,
            opts,
        },
        Some(grid),
    )
    .await
}

async fn compute_on_target<S: CogBlockStore>(
    engine: &TilerContext<S>,
    p: &ResampledStatsParams<'_>,
    grid: Option<&cogzilla_tms::GeoBox>,
) -> Result<serde_json::Value, TilerError> {
    let ResampledStatsParams {
        cog,
        crs,
        out_w,
        out_h,
        unscale,
        nodata_override,
        opts,
    } = *p;
    let full = cog.index.full_res();
    let read_bands: Vec<u16> = if let Some(exprs) = &opts.expressions {
        let mut used: Vec<u16> = exprs
            .iter()
            .flat_map(|(_, prog)| crate::ExprProgram::used_bands_of(prog))
            .collect();
        used.sort_unstable();
        used.dedup();
        used
    } else {
        crate::zonal_native::select_default_bands(full, opts.bidx.as_deref())
    };
    if read_bands.is_empty() {
        return Ok(serde_json::Value::Object(serde_json::Map::new()));
    }
    let bbox = grid
        .map(|g| g.bounds())
        .unwrap_or_else(|| crate::geo::ifd_wgs84_bounds(crs, full));
    let request = RenderStyle::MultiBand {
        bands_1based: read_bands.clone(),
    };
    let wide_source = full.sample_type.needs_f64();
    let sample_bytes = if wide_source { 8 } else { 4 };
    let format = if wide_source {
        OutputFormat::RawF64
    } else {
        OutputFormat::RawF32
    };
    let req = BboxRenderRequest::new(bbox, out_w as u32, out_h as u32, &request, format)
        .resample(opts.resample)
        .nodata(nodata_override);
    let req = BboxRenderRequest {
        fractional_average: opts.expressions.is_some(),
        ..req
    };
    let req = if grid.is_some() {
        req.dst_crs(crs)
    } else {
        req.native_preview()
    };
    // The level the render below reads, whose mask decides whether nodata applies.
    let rpc = if grid.is_some() {
        crate::ortho::resolve_cog_rpc(cog, req.ortho)?
    } else {
        None
    };
    let (_, ifd_idx, ..) = crate::bbox::select_ifd_for_bbox_with_affine(
        engine,
        cog,
        bbox,
        None,
        req.dst_crs,
        opts.resample,
        req.native_preview,
        out_w,
        out_h,
        rpc.as_ref(),
    )?;
    let level = &cog.index.ifds[ifd_idx];
    let n_px = out_w * out_h;
    let mut work_lease = cogzilla_rt::WorkingMemoryLease::inert();
    let raw = if let Some(grid) = grid
        && grid.width.max(grid.height) > crate::reader::MAX_GEOTIFF_RENDER_DIM
    {
        resize_lease_checked(
            &engine.working_mem,
            &mut work_lease,
            WorkingMemorySite::StatisticsPolygonPlanes,
            checked_working_bytes(&[n_px, sample_bytes, read_bands.len()]),
        )?;
        read_grid_windows(engine, cog, grid, req, read_bands.len(), sample_bytes).await?
    } else {
        render_bbox_with_request(engine, std::slice::from_ref(cog), &req).await?
    };
    if raw.len() < n_px * sample_bytes * read_bands.len() {
        return Err(TilerError::BadRequest(
            "statistics read returned fewer bands than asked".into(),
        ));
    }
    // An integer band's range, as GDAL holds a resampled value to it.
    let whole = crate::array_type::array_type_range(full.sample_type);
    let nodata = nodata_override.or_else(|| cog.ifd_sample_nodata(level));
    let opts = opts.clone();
    let sample_type = full.sample_type;
    let scales: Vec<(f64, f64)> = read_bands
        .iter()
        .map(|&b| {
            let i = (b - 1) as usize;
            (cog.index.band_scale_f64(i), cog.index.band_offset_f64(i))
        })
        .collect();
    let wide_unscale = unscale
        && scales
            .iter()
            .any(|&(sc, off)| super::scale_offset_needs_f64(sc, off));
    let wide = opts.expressions.is_none() && (wide_source || wide_unscale);
    let worker_est = if wide {
        checked_working_bytes(&[n_px, 16])
    } else {
        let extra = if opts.categorical { 4 } else { 2 };
        checked_working_bytes(&[n_px, read_bands.len().saturating_add(extra), 4])
    }
    .and_then(|b| (raw.len() as u64).checked_add(b));
    resize_lease_checked(
        &engine.working_mem,
        &mut work_lease,
        WorkingMemorySite::StatisticsPolygonPlanes,
        worker_est,
    )?;
    let admitted_raw = Admitted::with_lease(raw, work_lease);
    let compute = move |probe: &cogzilla_rt::work::CancelProbe| -> Result<_, TilerError> {
        let (raw, _work_lease) = admitted_raw.into_parts();
        // Each band as read: GDAL rounds a resampled value into an integer type; NaN is masked.
        let value = |c: &[u8], (scale, offset): (f64, f64)| -> f64 {
            let v = if wide_source {
                f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])
            } else {
                f64::from(f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            };
            let v = match whole {
                Some((lo, hi)) if v.is_finite() => {
                    let r = v.round().clamp(lo, hi);
                    if nodata == Some(r) { f64::NAN } else { r }
                }
                _ => v,
            };
            if unscale && v.is_finite() {
                v * scale + offset
            } else {
                v
            }
        };
        let planes: Vec<Vec<f32>> = if wide {
            Vec::new()
        } else {
            raw.chunks_exact(n_px * sample_bytes)
                .take(read_bands.len())
                .zip(&scales)
                .map(|(plane, &so)| {
                    plane
                        .chunks_exact(sample_bytes)
                        .map(|c| value(c, so) as f32)
                        .collect()
                })
                .collect()
        };
        let band_dtype = super::band_hist_dtype(sample_type, unscale, wide_unscale);
        let finish = |acc: BandStatsAcc, desc: &str, dtype: HistDtype| {
            acc.finalize(&BandStatsFinalize {
                denom_pixels: n_px,
                unscale: false,
                scale: 1.0,
                offset: 0.0,
                nodata_override: None,
                description: desc,
                opts: &opts,
                dtype: Some(opts.hist_dtype.unwrap_or(dtype)),
            })
        };
        let floats = |values: Vec<f32>| {
            BandStatsAcc::from_f32_values(values.into_iter().filter(|v| v.is_finite()).collect())
        };
        let mut out = serde_json::Map::new();
        if let Some(exprs) = &opts.expressions {
            // read_bands is the deduplicated union of expression inputs.
            let valid = (exprs.len() > 1).then(|| {
                (0..n_px)
                    .map(|p| planes.iter().all(|band| band[p].is_finite()))
                    .collect::<Vec<_>>()
            });
            let slot = |b: u16| read_bands.iter().position(|&r| r == b);
            for (i, (expr_str, prog)) in exprs.iter().enumerate() {
                probe.check()?;
                let prog = &crate::ExprProgram::from(prog.clone());
                let width = prog.used_bands.iter().copied().max().unwrap_or(1) as usize;
                let mut px = vec![f32::NAN; width];
                let allow_nan = prog.contains_where();
                let values: Vec<f32> = (0..n_px)
                    .map(|p| {
                        if valid.as_ref().is_some_and(|mask| !mask[p]) {
                            return f32::NAN;
                        }
                        for &b in &prog.used_bands {
                            px[(b - 1) as usize] = slot(b).map_or(f32::NAN, |s| planes[s][p]);
                        }
                        if !allow_nan
                            && prog
                                .used_bands
                                .iter()
                                .any(|&b| px[(b - 1) as usize].is_nan())
                        {
                            f32::NAN
                        } else {
                            prog.eval_by_band(&px)
                        }
                    })
                    .collect();
                let dtype = crate::statistics::expression_hist_dtype(expr_str, band_dtype);
                out.insert(
                    format!("b{}", i + 1),
                    finish(floats(values), expr_str, dtype),
                );
            }
        } else if wide {
            for ((plane, &so), &b) in raw
                .chunks_exact(n_px * sample_bytes)
                .zip(&scales)
                .zip(&read_bands)
            {
                probe.check()?;
                let name = format!("b{b}");
                let vals = plane
                    .chunks_exact(sample_bytes)
                    .map(|c| value(c, so))
                    .filter(|v| v.is_finite());
                let val = finish(
                    BandStatsAcc::from_f64_values(vals.collect()),
                    &name,
                    band_dtype,
                );
                out.insert(name, val);
            }
        } else {
            for (plane, &b) in planes.into_iter().zip(&read_bands) {
                probe.check()?;
                let name = format!("b{b}");
                let val = finish(floats(plane), &name, band_dtype);
                out.insert(name, val);
            }
        }
        Ok(serde_json::Value::Object(out))
    };
    if n_px > 256 * 256 {
        engine.run_heavy_cpu_owned(compute).await
    } else {
        compute(&crate::work::current_cancel_probe())
    }
}

/// The bbox renderer caps each read at 4096. For native-size composite statistics
/// read bounded windows and keep the same pixel ordering across all band planes.
async fn read_grid_windows<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cog: &Arc<OpenedCog>,
    grid: &cogzilla_tms::GeoBox,
    req: BboxRenderRequest<'_>,
    bands: usize,
    sample_bytes: usize,
) -> Result<bytes::Bytes, TilerError> {
    use crate::reader::MAX_GEOTIFF_RENDER_DIM as SIDE;
    let stride = grid.width as usize * sample_bytes;
    let plane = stride * grid.height as usize;
    // All-one bytes are NaN in both float formats for windows outside the asset.
    let mut raw = vec![0xff; plane * bands];
    for y in (0..grid.height).step_by(SIDE as usize) {
        let height = SIDE.min(grid.height - y);
        for x in (0..grid.width).step_by(SIDE as usize) {
            let width = SIDE.min(grid.width - x);
            let (left, top) = grid.pixel_ul(x, y);
            let (right, bottom) = grid.pixel_ul(x + width, y + height);
            let window = BboxRenderRequest {
                bbox: [left, bottom, right, top],
                width,
                height,
                ..req
            };
            let tile =
                match render_bbox_with_request(engine, std::slice::from_ref(cog), &window).await {
                    Ok(tile) => tile,
                    Err(TilerError::NotFound(_) | TilerError::OutOfBounds(_)) => continue,
                    Err(e) => return Err(e),
                };
            let row_bytes = width as usize * sample_bytes;
            let tile_plane = row_bytes * height as usize;
            if tile.len() != tile_plane * bands {
                return Err(TilerError::Internal(
                    "unexpected statistics window size".into(),
                ));
            }
            for (dst, src) in raw
                .chunks_exact_mut(plane)
                .zip(tile.chunks_exact(tile_plane))
            {
                let start = y as usize * stride + x as usize * sample_bytes;
                for (row, data) in dst[start..]
                    .chunks_mut(stride)
                    .zip(src.chunks_exact(row_bytes))
                {
                    row[..row_bytes].copy_from_slice(data);
                }
            }
        }
    }
    Ok(raw.into())
}

#[cfg(test)]
mod tests;
