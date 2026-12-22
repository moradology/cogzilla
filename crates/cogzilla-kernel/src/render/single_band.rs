//! Monomorphized single-band fused resampling and tile rendering kernels.

use std::cell::RefCell;

use bytes::Bytes;
use cogzilla_codec::BandData;
use cogzilla_proj::CoordPlan;

use crate::colormap::ColormapLut;
use crate::png_fast::{
    encode_filtered_png_from_scratch, encode_indexed_png_from_scratch, filter_sub_ga_row,
    filter_sub_u8_row, prepare_png_scratch,
};
use crate::source::{BandSource, sample_at, transform_wide};

use super::{
    AxisTapTable, OutputFormat, ResampleMode, SCRATCH, SeparableTables, SingleBandStyle,
    SingleBlockRef, build_plte_nodata, build_plte_opaque, coord_plan_scale, empty_tile_bytes,
    encode_rgba_or_rgb_tail_wh, for_each_pixel_in_row, nearest_block_index,
    plan_separable_conv_scale, render_eval_fn, render_plane_single, sample_bilinear_outlined,
    sample_cubic, sample_general_unwidened, sample_val, widened_plane,
    widened_plane_separable_into_with_tables,
};

thread_local! {
    static SINGLE_PLANE_SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// Append a slice of `f32` samples as little-endian bytes in a single bulk copy on
/// little-endian targets (avoiding per-pixel `put_slice(&val.to_le_bytes())` overhead).
#[inline(always)]
fn extend_f32_slice_le(out: &mut Vec<u8>, row: &[f32]) {
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `f32` has no padding bytes and on little-endian targets its in-memory
        // representation is identical to `f32::to_le_bytes`.
        let bytes = unsafe {
            std::slice::from_raw_parts(row.as_ptr().cast::<u8>(), std::mem::size_of_val(row))
        };
        out.extend_from_slice(bytes);
    }
    #[cfg(not(target_endian = "little"))]
    {
        for &val in row {
            out.extend_from_slice(&val.to_le_bytes());
        }
    }
}

#[inline(always)]
fn div_mod(coord: u32, tile_dim: u32, shift: Option<u32>, mask: u32) -> (u32, u32) {
    match shift {
        Some(s) => (coord >> s, coord & mask),
        None => (coord / tile_dim, coord % tile_dim),
    }
}

#[inline(always)]
fn apply_nd_scale(v: f32, nd_ov: Option<f64>, sc_off: Option<(f64, f64)>) -> f32 {
    if let Some(nd) = nd_ov
        && f64::from(v) == nd
    {
        return f32::NAN;
    }
    if let Some((sc, off)) = sc_off
        && !v.is_nan()
    {
        return (f64::from(v) * sc + off) as f32;
    }
    v
}

/// Contiguous horizontal pixel run `[start..end)` belonging to a single block column `gx`
/// (`u32::MAX` denotes an out-of-bounds/NaN run for Nearest or a block-seam/edge fallback run for
/// Bilinear).
#[derive(Clone, Copy)]
struct XRun {
    start: usize,
    end: usize,
    gx: u32,
    max_lx: u32,
}

/// Precomputed X-axis block-run decomposition for `CoordPlan::Separable1D` + `Nearest`.
/// Computed once per tile so every row dispatches directly onto typed block slices per run
/// (typically 1–4 runs per row) instead of per-pixel shift/divide + block lookup.
struct SeparableNearestPlan<const N: usize> {
    lx: [u32; N],
    runs: Vec<XRun>,
}

impl<const N: usize> SeparableNearestPlan<N> {
    fn build<const CLEAN: bool>(u: &[f32; N], src: &BandSource<'_>) -> Self {
        let ifd_w = src.ifd_w();
        let tile_w = src.tile_w();
        let shift_x = tile_w.is_power_of_two().then(|| tile_w.trailing_zeros());
        let mask_x = tile_w.wrapping_sub(1);
        let tx0 = src.tx0();
        let grid_w = src.grid_w();

        let mut lx_arr = [0u32; N];
        let mut runs: Vec<XRun> = Vec::with_capacity((grid_w as usize).min(N) + 2);
        for px in 0..N {
            let (gx, lx) = if !CLEAN && !u[px].is_finite() {
                (u32::MAX, 0)
            } else {
                let x = src.nearest_x(u[px]);
                if !CLEAN && (x < 0 || x >= ifd_w) {
                    (u32::MAX, 0)
                } else {
                    let (tx, lx) = div_mod(x as u32, tile_w, shift_x, mask_x);
                    let gx = tx.wrapping_sub(tx0);
                    if gx >= grid_w {
                        (u32::MAX, 0)
                    } else {
                        (gx, lx)
                    }
                }
            };
            lx_arr[px] = lx;
            if let Some(last) = runs.last_mut()
                && last.gx == gx
            {
                last.end = px + 1;
                if lx > last.max_lx {
                    last.max_lx = lx;
                }
            } else {
                runs.push(XRun {
                    start: px,
                    end: px + 1,
                    gx,
                    max_lx: lx,
                });
            }
        }
        Self { lx: lx_arr, runs }
    }

    #[inline]
    fn sample_row<const CLEAN: bool>(&self, src: &BandSource<'_>, vy: f32, out: &mut [f32; N]) {
        if !CLEAN && !vy.is_finite() {
            out.fill(f32::NAN);
            return;
        }
        let y = src.nearest_y(vy);
        if !CLEAN && (y < 0 || y >= src.ifd_h()) {
            out.fill(f32::NAN);
            return;
        }
        let tile_h = src.tile_h();
        let shift_y = tile_h.is_power_of_two().then(|| tile_h.trailing_zeros());
        let mask_y = tile_h.wrapping_sub(1);
        let (ty, ly) = div_mod(y as u32, tile_h, shift_y, mask_y);
        let gy = ty.wrapping_sub(src.ty0());
        if gy >= src.grid_h() {
            out.fill(f32::NAN);
            return;
        }

        let row_off = (ly as usize) * (src.tile_w() as usize);
        let row_blocks = &src.blocks()[(gy * src.grid_w()) as usize..];
        let nd_ov = src.nodata_override_scalar();
        let sc_off = src.scale_offset_f64();

        for run in &self.runs {
            let dst = &mut out[run.start..run.end];
            if run.gx == u32::MAX {
                dst.fill(f32::NAN);
                continue;
            }
            let lx_slice = &self.lx[run.start..run.end];
            match row_blocks[run.gx as usize] {
                None => dst.fill(f32::NAN),
                Some(blk) if ly >= blk.height => dst.fill(f32::NAN),
                Some(blk) if run.max_lx < blk.width => {
                    sample_nearest_block_run(
                        &blk.data,
                        row_off,
                        run.max_lx as usize,
                        lx_slice,
                        nd_ov,
                        sc_off,
                        dst,
                    );
                }
                Some(blk) => {
                    for (o, &lx) in dst.iter_mut().zip(lx_slice.iter()) {
                        *o = if lx < blk.width {
                            sample_at(&blk.data, row_off + lx as usize, nd_ov, sc_off)
                        } else {
                            f32::NAN
                        };
                    }
                }
            }
        }
    }
}

#[inline]
fn sample_nearest_block_run(
    data: &BandData,
    row_off: usize,
    max_lx: usize,
    lx: &[u32],
    nd_ov: Option<cogzilla_raster::ScalarValue>,
    sc_off: Option<(f64, f64)>,
    dst: &mut [f32],
) {
    let row_end = row_off + max_lx + 1;
    match data {
        BandData::F32(slab) => {
            let row = &slab.as_slice()[row_off..row_end];
            for (o, &x) in dst.iter_mut().zip(lx.iter()) {
                // SAFETY: `x <= max_lx` so `x < row.len()`.
                *o = unsafe { *row.get_unchecked(x as usize) };
            }
        }
        BandData::U16 { data, nodata: None } => {
            let row = &data[row_off..row_end];
            for (o, &x) in dst.iter_mut().zip(lx.iter()) {
                // SAFETY: Every x is at most max_lx and row includes that element.
                *o = unsafe { *row.get_unchecked(x as usize) } as f32;
            }
        }
        BandData::U16 {
            data,
            nodata: Some(nd),
        } => {
            let row = &data[row_off..row_end];
            let nd = *nd;
            for (o, &x) in dst.iter_mut().zip(lx.iter()) {
                // SAFETY: Every x is at most max_lx and row includes that element.
                let v = unsafe { *row.get_unchecked(x as usize) };
                *o = if v == nd { f32::NAN } else { v as f32 };
            }
        }
        BandData::U8 { data, nodata: None } => {
            let row = &data[row_off..row_end];
            for (o, &x) in dst.iter_mut().zip(lx.iter()) {
                // SAFETY: Every x is at most max_lx and row includes that element.
                *o = unsafe { *row.get_unchecked(x as usize) } as f32;
            }
        }
        BandData::U8 {
            data,
            nodata: Some(nd),
        } => {
            let row = &data[row_off..row_end];
            let nd = *nd;
            for (o, &x) in dst.iter_mut().zip(lx.iter()) {
                // SAFETY: Every x is at most max_lx and row includes that element.
                let v = unsafe { *row.get_unchecked(x as usize) };
                *o = if v == nd { f32::NAN } else { v as f32 };
            }
        }
        BandData::F64(s) => {
            let row = &s[row_off..row_end];
            for (o, &x) in dst.iter_mut().zip(lx.iter()) {
                // SAFETY: x <= max_lx, as for the F32 run.
                *o = transform_wide(unsafe { *row.get_unchecked(x as usize) }, nd_ov, sc_off);
            }
            return;
        }
        BandData::RgbU8Channel {
            rgb,
            channel,
            nodata,
        } => {
            let row = &rgb[row_off * 3..row_end * 3];
            let ch = *channel as usize;
            match *nodata {
                None => {
                    for (o, &x) in dst.iter_mut().zip(lx.iter()) {
                        // SAFETY: The row contains max_lx + 1 triplets and the validated channel is below three.
                        *o = unsafe { *row.get_unchecked((x as usize) * 3 + ch) } as f32;
                    }
                }
                Some(nd) => {
                    for (o, &x) in dst.iter_mut().zip(lx.iter()) {
                        // SAFETY: The row contains max_lx + 1 triplets and the validated channel is below three.
                        let v = unsafe { *row.get_unchecked((x as usize) * 3 + ch) };
                        *o = if v == nd { f32::NAN } else { v as f32 };
                    }
                }
            }
        }
        _ => {
            // Wide samples are already filtered and scaled before narrowing.
            for (o, &x) in dst.iter_mut().zip(lx.iter()) {
                *o = sample_at(data, row_off + x as usize, nd_ov, sc_off);
            }
            return;
        }
    }

    match (nd_ov, sc_off) {
        (Some(nd), Some((sc, off))) => {
            for o in dst.iter_mut() {
                let v = *o;
                if f64::from(v) == nd.as_f64() {
                    *o = f32::NAN;
                } else if !v.is_nan() {
                    *o = (f64::from(v) * sc + off) as f32;
                }
            }
        }
        (Some(nd), None) => {
            for o in dst.iter_mut() {
                if f64::from(*o) == nd.as_f64() {
                    *o = f32::NAN;
                }
            }
        }
        (None, Some((sc, off))) => {
            for o in dst.iter_mut() {
                let v = *o;
                if !v.is_nan() {
                    *o = (f64::from(v) * sc + off) as f32;
                }
            }
        }
        (None, None) => {}
    }
}

/// Precomputed X-axis interior-run decomposition for `CoordPlan::Separable1D` + `Bilinear`.
/// Interior runs guarantee both `x0` and `x0 + 1` lie strictly inside the same block column `gx`
/// and within `[0, ifd_w)`. Seam/edge pixels (`gx == u32::MAX`) fall back to `sample_bilinear`.
struct SeparableBilinearPlan<const N: usize> {
    lx: [u32; N],
    fx: [f32; N],
    runs: Vec<XRun>,
}

impl<const N: usize> SeparableBilinearPlan<N> {
    fn build(u: &[f32; N], src: &BandSource<'_>) -> Self {
        let ifd_w = src.ifd_w();
        let tile_w = src.tile_w();
        let shift_x = tile_w.is_power_of_two().then(|| tile_w.trailing_zeros());
        let mask_x = tile_w.wrapping_sub(1);
        let tx0 = src.tx0();
        let grid_w = src.grid_w();

        let mut lx_arr = [0u32; N];
        let mut fx_arr = [0.0f32; N];
        let mut runs: Vec<XRun> = Vec::with_capacity((grid_w as usize).min(N) * 2 + 2);
        for px in 0..N {
            let (gx, lx, fx) = if !u[px].is_finite() {
                (u32::MAX, 0, 0.0)
            } else {
                let (x0, fx) = src.floor_x(u[px]);
                if x0 < 0 || x0.saturating_add(1) >= ifd_w {
                    (u32::MAX, 0, fx)
                } else {
                    let (tx, lx) = div_mod(x0 as u32, tile_w, shift_x, mask_x);
                    let gx = tx.wrapping_sub(tx0);
                    if lx + 1 < tile_w && gx < grid_w {
                        (gx, lx, fx)
                    } else {
                        (u32::MAX, 0, fx)
                    }
                }
            };
            lx_arr[px] = lx;
            fx_arr[px] = fx;
            if let Some(last) = runs.last_mut()
                && last.gx == gx
            {
                last.end = px + 1;
                if lx > last.max_lx {
                    last.max_lx = lx;
                }
            } else {
                runs.push(XRun {
                    start: px,
                    end: px + 1,
                    gx,
                    max_lx: lx,
                });
            }
        }
        Self {
            lx: lx_arr,
            fx: fx_arr,
            runs,
        }
    }

    #[inline]
    fn sample_row<const CLEAN: bool>(
        &self,
        src: &BandSource<'_>,
        u: &[f32; N],
        vy: f32,
        out: &mut [f32; N],
    ) {
        if !CLEAN && !src.contains_y(vy) {
            out.fill(f32::NAN);
            return;
        }
        let (y0, fy) = src.floor_y(vy);
        let tile_h = src.tile_h();
        let shift_y = tile_h.is_power_of_two().then(|| tile_h.trailing_zeros());
        let mask_y = tile_h.wrapping_sub(1);

        let interior_y = if y0 >= 0 && y0.saturating_add(1) < src.ifd_h() {
            let (ty, ly) = div_mod(y0 as u32, tile_h, shift_y, mask_y);
            let gy = ty.wrapping_sub(src.ty0());
            if ly + 1 < tile_h && gy < src.grid_h() {
                Some((gy, ly))
            } else {
                None
            }
        } else {
            None
        };

        let Some((gy, ly)) = interior_y else {
            for px in 0..N {
                out[px] = sample_bilinear_outlined::<CLEAN>(src, u[px], vy);
            }
            return;
        };

        let tw = src.tile_w() as usize;
        let row0_off = (ly as usize) * tw;
        let row1_off = row0_off + tw;
        let row_blocks = &src.blocks()[(gy * src.grid_w()) as usize..];
        let nd_ov = src.nodata_override_scalar();
        let sc_off = src.scale_offset_f64();

        for run in &self.runs {
            if run.gx == u32::MAX {
                for px in run.start..run.end {
                    out[px] = sample_bilinear_outlined::<CLEAN>(src, u[px], vy);
                }
                continue;
            }
            match row_blocks[run.gx as usize] {
                None => out[run.start..run.end].fill(f32::NAN),
                Some(blk) if ly + 1 < blk.height && run.max_lx + 1 < blk.width => {
                    sample_bilinear_block_run::<CLEAN>(
                        &blk.data,
                        row0_off,
                        row1_off,
                        run.max_lx as usize,
                        BilinearRunParams {
                            lx: &self.lx[run.start..run.end],
                            fx: &self.fx[run.start..run.end],
                            fy,
                            nd_ov,
                            sc_off: if CLEAN { None } else { sc_off },
                        },
                        &mut out[run.start..run.end],
                    );
                    if CLEAN && let Some((sc, off)) = src.scale_offset_f64() {
                        for value in &mut out[run.start..run.end] {
                            *value = (f64::from(*value) * sc + off) as f32;
                        }
                    }
                }
                Some(_) => {
                    for px in run.start..run.end {
                        out[px] = sample_bilinear_outlined::<CLEAN>(src, u[px], vy);
                    }
                }
            }
        }
    }
}

/// Bilinear blend of four in-bounds taps.
#[inline(always)]
fn blend_quad<const CLEAN: bool>(v00: f32, v10: f32, v01: f32, v11: f32, fx: f32, fy: f32) -> f32 {
    if CLEAN {
        super::blend_clean_quad(v00, v10, v01, v11, fx, fy)
    } else {
        let w00 = (1.0 - fx) * (1.0 - fy);
        let w10 = fx * (1.0 - fy);
        let w01 = (1.0 - fx) * fy;
        let w11 = fx * fy;
        let mut sum = 0.0f32;
        let mut wsum = 0.0f32;
        let mut wtot = 0.0f32;
        wtot += w00;
        if !v00.is_nan() {
            sum += v00 * w00;
            wsum += w00;
        }
        wtot += w10;
        if !v10.is_nan() {
            sum += v10 * w10;
            wsum += w10;
        }
        wtot += w01;
        if !v01.is_nan() {
            sum += v01 * w01;
            wsum += w01;
        }
        wtot += w11;
        if !v11.is_nan() {
            sum += v11 * w11;
            wsum += w11;
        }
        if wsum >= 0.5 * wtot && wsum > 1e-6 {
            sum / wsum
        } else {
            f32::NAN
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct BilinearRunParams<'a> {
    lx: &'a [u32],
    fx: &'a [f32],
    fy: f32,
    nd_ov: Option<cogzilla_raster::ScalarValue>,
    sc_off: Option<(f64, f64)>,
}

#[inline(always)]
fn bilinear_typed_loop<const CLEAN: bool, T: Copy>(
    row0: &[T],
    row1: &[T],
    run: BilinearRunParams<'_>,
    dst: &mut [f32],
    to_f32: impl Fn(T) -> f32,
) {
    let BilinearRunParams {
        lx,
        fx,
        fy,
        nd_ov,
        sc_off,
    } = run;
    if nd_ov.is_none() && sc_off.is_none() {
        for i in 0..dst.len() {
            let x = lx[i] as usize;
            // SAFETY: caller sliced `row0`/`row1` to `max_lx + 2` and `x <= max_lx`.
            let v00 = to_f32(unsafe { *row0.get_unchecked(x) });
            // SAFETY: Both rows contain max_lx + 2 samples and x <= max_lx.
            let v10 = to_f32(unsafe { *row0.get_unchecked(x + 1) });
            // SAFETY: Both rows contain max_lx + 2 samples and x <= max_lx.
            let v01 = to_f32(unsafe { *row1.get_unchecked(x) });
            // SAFETY: Both rows contain max_lx + 2 samples and x <= max_lx.
            let v11 = to_f32(unsafe { *row1.get_unchecked(x + 1) });
            dst[i] = blend_quad::<CLEAN>(v00, v10, v01, v11, fx[i], fy);
        }
    } else {
        let nd_f64 = nd_ov.map(cogzilla_raster::ScalarValue::as_f64);
        for i in 0..dst.len() {
            let x = lx[i] as usize;
            // SAFETY: Both rows contain max_lx + 2 samples and x <= max_lx.
            let v00 = apply_nd_scale(to_f32(unsafe { *row0.get_unchecked(x) }), nd_f64, sc_off);
            // SAFETY: Both rows contain max_lx + 2 samples and x <= max_lx.
            let v10 = apply_nd_scale(
                to_f32(unsafe { *row0.get_unchecked(x + 1) }),
                nd_f64,
                sc_off,
            );
            // SAFETY: Both rows contain max_lx + 2 samples and x <= max_lx.
            let v01 = apply_nd_scale(to_f32(unsafe { *row1.get_unchecked(x) }), nd_f64, sc_off);
            // SAFETY: Both rows contain max_lx + 2 samples and x <= max_lx.
            let v11 = apply_nd_scale(
                to_f32(unsafe { *row1.get_unchecked(x + 1) }),
                nd_f64,
                sc_off,
            );
            dst[i] = blend_quad::<CLEAN>(v00, v10, v01, v11, fx[i], fy);
        }
    }
}

#[inline]
fn sample_bilinear_block_run<const CLEAN: bool>(
    data: &BandData,
    row0_off: usize,
    row1_off: usize,
    max_lx: usize,
    run: BilinearRunParams<'_>,
    dst: &mut [f32],
) {
    let BilinearRunParams {
        lx,
        fx,
        fy,
        nd_ov,
        sc_off,
    } = run;
    let span = max_lx + 2;
    match data {
        BandData::F32(slab) => {
            let sl = slab.as_slice();
            bilinear_typed_loop::<CLEAN, f32>(
                &sl[row0_off..row0_off + span],
                &sl[row1_off..row1_off + span],
                run,
                dst,
                |v| v,
            );
        }
        BandData::U16 { data, nodata: None } => {
            bilinear_typed_loop::<CLEAN, u16>(
                &data[row0_off..row0_off + span],
                &data[row1_off..row1_off + span],
                run,
                dst,
                |v| v as f32,
            );
        }
        BandData::U16 {
            data,
            nodata: Some(nd),
        } => {
            let nd = *nd;
            bilinear_typed_loop::<CLEAN, u16>(
                &data[row0_off..row0_off + span],
                &data[row1_off..row1_off + span],
                run,
                dst,
                |v| if v == nd { f32::NAN } else { v as f32 },
            );
        }
        BandData::U8 { data, nodata: None } => {
            bilinear_typed_loop::<CLEAN, u8>(
                &data[row0_off..row0_off + span],
                &data[row1_off..row1_off + span],
                run,
                dst,
                |v| v as f32,
            );
        }
        BandData::U8 {
            data,
            nodata: Some(nd),
        } => {
            let nd = *nd;
            bilinear_typed_loop::<CLEAN, u8>(
                &data[row0_off..row0_off + span],
                &data[row1_off..row1_off + span],
                run,
                dst,
                |v| if v == nd { f32::NAN } else { v as f32 },
            );
        }
        BandData::F64(s) => {
            bilinear_typed_loop::<CLEAN, f64>(
                &s[row0_off..row0_off + span],
                &s[row1_off..row1_off + span],
                BilinearRunParams {
                    nd_ov: None,
                    sc_off: None,
                    ..run
                },
                dst,
                |v| transform_wide(v, nd_ov, sc_off),
            );
        }
        BandData::RgbU8Channel {
            rgb,
            channel,
            nodata,
        } => {
            let row0 = &rgb[row0_off * 3..(row0_off + span) * 3];
            let ch = *channel as usize;
            if CLEAN
                && nodata.is_none()
                && nd_ov.is_none()
                && sc_off.is_none()
                && fy == 0.0
                && fx.iter().all(|&f| f == 0.0)
            {
                for i in 0..dst.len() {
                    let x3 = (lx[i] as usize) * 3 + ch;
                    // SAFETY: `row0` has `(max_lx + 2) * 3` bytes, `lx[i] <= max_lx`, and `ch < 3`.
                    dst[i] = unsafe { *row0.get_unchecked(x3) } as f32;
                }
                return;
            }
            let row1 = &rgb[row1_off * 3..(row1_off + span) * 3];
            let to_f32 = |v: u8| match *nodata {
                Some(nd) if v == nd => f32::NAN,
                _ => v as f32,
            };
            let nd_f64 = nd_ov.map(cogzilla_raster::ScalarValue::as_f64);
            for i in 0..dst.len() {
                let x3 = (lx[i] as usize) * 3 + ch;
                // SAFETY: Both RGB rows include the next triplet and ch < 3.
                let v00 =
                    apply_nd_scale(to_f32(unsafe { *row0.get_unchecked(x3) }), nd_f64, sc_off);
                let v10 = apply_nd_scale(
                    // SAFETY: Both RGB rows include the next triplet and ch < 3.
                    to_f32(unsafe { *row0.get_unchecked(x3 + 3) }),
                    nd_f64,
                    sc_off,
                );
                // SAFETY: Both RGB rows include the next triplet and ch < 3.
                let v01 =
                    apply_nd_scale(to_f32(unsafe { *row1.get_unchecked(x3) }), nd_f64, sc_off);
                let v11 = apply_nd_scale(
                    // SAFETY: Both RGB rows include the next triplet and ch < 3.
                    to_f32(unsafe { *row1.get_unchecked(x3 + 3) }),
                    nd_f64,
                    sc_off,
                );
                dst[i] = blend_quad::<CLEAN>(v00, v10, v01, v11, fx[i], fy);
            }
        }
        _ => {
            for i in 0..dst.len() {
                let x = lx[i] as usize;
                let v00 = sample_at(data, row0_off + x, nd_ov, sc_off);
                let v10 = sample_at(data, row0_off + x + 1, nd_ov, sc_off);
                let v01 = sample_at(data, row1_off + x, nd_ov, sc_off);
                let v11 = sample_at(data, row1_off + x + 1, nd_ov, sc_off);
                dst[i] = blend_quad::<CLEAN>(v00, v10, v01, v11, fx[i], fy);
            }
        }
    }
}

/// Encode raw little-endian `f32` rows from a monomorphized row-producing closure.
#[inline(always)]
fn encode_single_band_raw_rows<const N: usize>(
    mut sample_row: impl FnMut(usize, &mut [f32; N]),
) -> Bytes {
    let mut out = Vec::with_capacity(N * N * 4);
    let mut row_f32 = [0.0f32; N];
    for py in 0..N {
        sample_row(py, &mut row_f32);
        extend_f32_slice_le(&mut out, &row_f32);
    }
    Bytes::from(out)
}

/// Encode a pre-filtered opaque `u8` PNG as Grayscale-0 or opaque Indexed-3 depending on `colormap`.
#[inline]
pub(super) fn encode_opaque_filtered_png_from_scratch(
    width: u32,
    height: u32,
    colormap: crate::colormap::ColormapName,
    scratch: &mut Vec<u8>,
    filtered_len: usize,
) -> Bytes {
    if matches!(colormap, crate::colormap::ColormapName::Grayscale) {
        encode_filtered_png_from_scratch(width, height, 0, scratch, filtered_len)
    } else {
        let plte = build_plte_opaque(colormap.lut());
        encode_indexed_png_from_scratch(width, height, plte, None, scratch, filtered_len)
    }
}

/// Encode an opaque `width x height` visual image whose `0..=255` colormap indices are written
/// per scanline by `fill_u8_row(py, &mut row_idx)`.
#[inline(always)]
pub(super) fn encode_opaque_u8_index_rows_wh(
    width: usize,
    height: usize,
    style: &SingleBandStyle,
    img_buf: &mut Vec<u8>,
    row_buf: &mut Vec<u8>,
    mut fill_u8_row: impl FnMut(usize, &mut [u8]),
) -> Bytes {
    match style.format {
        OutputFormat::Png => {
            let stride = 1 + width;
            let total = height * stride;
            prepare_png_scratch(img_buf, total);
            if row_buf.len() < width {
                row_buf.resize(width, 0);
            }
            for py in 0..height {
                let row_idx = &mut row_buf[..width];
                fill_u8_row(py, row_idx);
                filter_sub_u8_row(row_idx, &mut img_buf[py * stride..(py + 1) * stride]);
            }
            encode_opaque_filtered_png_from_scratch(
                width as u32,
                height as u32,
                style.colormap,
                img_buf,
                total,
            )
        }
        OutputFormat::Jxl {
            quality, lossless, ..
        } if matches!(style.colormap, crate::colormap::ColormapName::Grayscale) => {
            let total = width * height;
            if img_buf.len() < total {
                img_buf.resize(total, 0);
            }
            for py in 0..height {
                fill_u8_row(py, &mut img_buf[py * width..(py + 1) * width]);
            }
            crate::jxl::encode_jxl_gray(
                width as u32,
                height as u32,
                &img_buf[..total],
                quality,
                lossless,
            )
        }
        OutputFormat::Webp { .. }
        | OutputFormat::Avif { .. }
        | OutputFormat::Jxl { .. }
        | OutputFormat::Jpeg { .. }
        | OutputFormat::RawRgba => {
            let lut: &ColormapLut = style.colormap.lut();
            let total = width * height * 3;
            if img_buf.len() < total {
                img_buf.resize(total, 0);
            }
            if row_buf.len() < width {
                row_buf.resize(width, 0);
            }
            let buf = &mut img_buf[..total];
            for py in 0..height {
                let row_idx = &mut row_buf[..width];
                fill_u8_row(py, row_idx);
                let row_off = py * width * 3;
                for px in 0..width {
                    let rgb = lut.rgb_table()[usize::from(row_idx[px])];
                    let off = row_off + px * 3;
                    buf[off] = rgb[0];
                    buf[off + 1] = rgb[1];
                    buf[off + 2] = rgb[2];
                }
            }
            encode_rgba_or_rgb_tail_wh(width as u32, height as u32, buf, true, style.format)
        }
        _ => unreachable!("encode_opaque_u8_index_rows_wh only handles visual formats"),
    }
}

/// Square `N x N` wrapper over [`encode_opaque_u8_index_rows_wh`] so LLVM constant-folds strides.
#[inline(always)]
pub(super) fn encode_opaque_u8_index_rows<const N: usize>(
    style: &SingleBandStyle,
    img_buf: &mut Vec<u8>,
    row_buf: &mut Vec<u8>,
    fill_u8_row: impl FnMut(usize, &mut [u8]),
) -> Bytes {
    encode_opaque_u8_index_rows_wh(N, N, style, img_buf, row_buf, fill_u8_row)
}

/// Encode a styled single-band `width x height` visual image using caller-provided scratch buffers
/// and a monomorphized row-producing closure `sample_row(py, &mut row_f32)`.
#[inline(always)]
pub(super) fn encode_single_band_f32_rows_wh<const CLEAN: bool>(
    width: usize,
    height: usize,
    style: &SingleBandStyle,
    img_buf: &mut Vec<u8>,
    row_buf: &mut Vec<u8>,
    row_f32: &mut [f32],
    mut sample_row: impl FnMut(usize, &mut [f32]),
) -> Bytes {
    let ramp = cogzilla_raster::RescaleSpec::new(style.rescale_min, style.rescale_max);

    if CLEAN {
        return encode_opaque_u8_index_rows_wh(
            width,
            height,
            style,
            img_buf,
            row_buf,
            |py, row_idx| {
                sample_row(py, row_f32);
                for px in 0..width {
                    row_idx[px] = ramp.apply_u8(row_f32[px]);
                }
            },
        );
    }

    let lut: &ColormapLut = style.colormap.lut();
    match style.format {
        OutputFormat::Png => {
            if matches!(style.colormap, crate::colormap::ColormapName::Grayscale) {
                let ga_stride = 1 + width * 2;
                let ga_total = height * ga_stride;
                prepare_png_scratch(img_buf, ga_total);
                if row_buf.len() < width * 2 {
                    row_buf.resize(width * 2, 0);
                }
                for py in 0..height {
                    sample_row(py, row_f32);
                    let row_ga = &mut row_buf[..width * 2];
                    for px in 0..width {
                        let val = row_f32[px];
                        let off = px * 2;
                        let ga = ramp.apply_finite_u8(val).map_or([0, 0], |grey| [grey, 255]);
                        row_ga[off..off + 2].copy_from_slice(&ga);
                    }
                    filter_sub_ga_row(row_ga, &mut img_buf[py * ga_stride..(py + 1) * ga_stride]);
                }
                encode_filtered_png_from_scratch(width as u32, height as u32, 4, img_buf, ga_total)
            } else {
                let stride = 1 + width;
                let total = height * stride;
                prepare_png_scratch(img_buf, total);
                if row_buf.len() < width {
                    row_buf.resize(width, 0);
                }
                let pal = build_plte_nodata(lut);
                for py in 0..height {
                    sample_row(py, row_f32);
                    let row_idx = &mut row_buf[..width];
                    for px in 0..width {
                        let val = row_f32[px];
                        row_idx[px] = ramp.apply_finite_u8(val).map_or(0, |byte| pal.index(byte));
                    }
                    filter_sub_u8_row(row_idx, &mut img_buf[py * stride..(py + 1) * stride]);
                }
                encode_indexed_png_from_scratch(
                    width as u32,
                    height as u32,
                    pal.plte(),
                    Some(&[0u8]),
                    img_buf,
                    total,
                )
            }
        }
        OutputFormat::Webp { .. }
        | OutputFormat::Avif { .. }
        | OutputFormat::Jxl { .. }
        | OutputFormat::Jpeg { .. }
        | OutputFormat::RawRgba => {
            let total = width * height * 4;
            if img_buf.len() < total {
                img_buf.resize(total, 0);
            }
            let buf = &mut img_buf[..total];
            for py in 0..height {
                sample_row(py, row_f32);
                let row_off = py * width * 4;
                for px in 0..width {
                    let val = row_f32[px];
                    let px_u32 = ramp
                        .apply_finite_u8(val)
                        .map_or(0, |byte| lut.rgba_u32()[usize::from(byte)]);
                    let off = row_off + px * 4;
                    buf[off..off + 4].copy_from_slice(&px_u32.to_le_bytes());
                }
            }
            if let OutputFormat::Jxl {
                quality, lossless, ..
            } = style.format
                && matches!(style.colormap, crate::colormap::ColormapName::Grayscale)
            {
                return crate::jxl::encode_jxl_grey_rgba(
                    width as u32,
                    height as u32,
                    buf,
                    false,
                    quality,
                    lossless,
                );
            }
            encode_rgba_or_rgb_tail_wh(width as u32, height as u32, buf, false, style.format)
        }
        _ => unreachable!("encode_single_band_f32_rows_wh only handles visual formats"),
    }
}

/// Encode a styled single-band `N x N` tile using caller-provided scratch buffers and a
/// monomorphized row-producing closure `sample_row(py, &mut row_f32)`.
#[inline(always)]
pub(super) fn encode_single_band_rows_with_scratch<const N: usize, const CLEAN: bool>(
    style: &SingleBandStyle,
    img_buf: &mut Vec<u8>,
    row_buf: &mut Vec<u8>,
    mut sample_row: impl FnMut(usize, &mut [f32; N]),
) -> Bytes {
    match style.format {
        OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64 => {
            encode_single_band_raw_rows::<N>(sample_row)
        }
        _ => {
            let mut row_f32 = [0.0f32; N];
            encode_single_band_f32_rows_wh::<CLEAN>(
                N,
                N,
                style,
                img_buf,
                row_buf,
                &mut row_f32,
                |py, row| {
                    if let Ok(arr) = <&mut [f32; N]>::try_from(row) {
                        sample_row(py, arr);
                    }
                },
            )
        }
    }
}

/// Encode a styled single-band `N x N` tile from a row-producing closure
/// `sample_row(py, &mut row_f32)`, borrowing thread-local [`SCRATCH`] buffers.
#[inline(always)]
pub(super) fn render_single_from_rows<const N: usize, const CLEAN: bool>(
    style: &SingleBandStyle,
    sample_row: impl FnMut(usize, &mut [f32; N]),
) -> Bytes {
    #[cfg(target_arch = "wasm32")]
    {
        let mut sample_row = sample_row;
        encode_single_rows::<N, CLEAN>(style, &mut sample_row)
    }
    #[cfg(not(target_arch = "wasm32"))]
    encode_single_rows::<N, CLEAN>(style, sample_row)
}

// Share all format loops across wasm row producers. The indirect call is once per row.
#[cfg_attr(target_arch = "wasm32", inline(never))]
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn encode_single_rows<const N: usize, const CLEAN: bool>(
    style: &SingleBandStyle,
    #[cfg(target_arch = "wasm32")] sample_row: &mut dyn FnMut(usize, &mut [f32; N]),
    #[cfg(not(target_arch = "wasm32"))] sample_row: impl FnMut(usize, &mut [f32; N]),
) -> Bytes {
    match style.format {
        OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64 => {
            encode_single_band_raw_rows::<N>(sample_row)
        }
        _ => SCRATCH.with(|cell| {
            let mut guard = cell.borrow_mut();
            let sc = &mut *guard;
            encode_single_band_rows_with_scratch::<N, CLEAN>(
                style,
                &mut sc.img_buf,
                &mut sc.row_buf,
                sample_row,
            )
        }),
    }
}

/// Generic per-pixel single-band renderer used for non-separable coordinate plans and as the
/// bit-exact reference oracle in unit tests.
#[cfg(test)]
pub(super) fn render_single_generic<const N: usize, const BILINEAR: bool, const CLEAN: bool>(
    plan: &CoordPlan<N>,
    src: &BandSource<'_>,
    style: &SingleBandStyle,
) -> Bytes {
    render_single_from_rows::<N, CLEAN>(style, |py, row_f32| {
        for_each_pixel_in_row(plan, py, |px, u, v| {
            row_f32[px] = sample_val::<BILINEAR, CLEAN>(src, u, v);
        });
    })
}

// ============================================================================
// Monomorphized Single-Band Fused Kernels (with SIMD Flat-Block Fast Path!)
// ============================================================================

enum SingleBandSink<'a> {
    Bytes(&'a SingleBandStyle),
    Slice(&'a mut [f32]),
}

#[inline(always)]
fn write_single_rows_into<const N: usize>(
    dst: &mut [f32],
    mut sample_row: impl FnMut(usize, &mut [f32; N]),
) {
    for (py, row_slice) in dst.chunks_exact_mut(N).take(N).enumerate() {
        if let Some(row_f32) = row_slice.first_chunk_mut::<N>() {
            sample_row(py, row_f32);
        }
    }
}

#[inline(always)]
fn finish_single_rows<const N: usize>(
    sink: SingleBandSink<'_>,
    opaque: bool,
    sample_row: impl FnMut(usize, &mut [f32; N]),
) -> Option<Bytes> {
    match sink {
        SingleBandSink::Bytes(style) => Some(if opaque {
            render_single_from_rows::<N, true>(style, sample_row)
        } else {
            render_single_from_rows::<N, false>(style, sample_row)
        }),
        SingleBandSink::Slice(dst) => {
            write_single_rows_into::<N>(dst, sample_row);
            None
        }
    }
}

pub(super) fn render_single_specialized<const N: usize, const BILINEAR: bool, const CLEAN: bool>(
    plan: &CoordPlan<N>,
    src: &BandSource<'_>,
    style: &SingleBandStyle,
) -> Bytes {
    match render_single_specialized_sink::<N, BILINEAR, CLEAN>(
        plan,
        src,
        SingleBandSink::Bytes(style),
    ) {
        Some(bytes) => bytes,
        None => unreachable!("SingleBandSink::Bytes always yields Bytes"),
    }
}

fn render_single_specialized_sink<const N: usize, const BILINEAR: bool, const CLEAN: bool>(
    plan: &CoordPlan<N>,
    src: &BandSource<'_>,
    sink: SingleBandSink<'_>,
) -> Option<Bytes> {
    // `CLEAN` picks the sampling arithmetic; an infinity leaves that alone but needs transparency.
    let opaque = CLEAN && src.all_finite();

    // Ultra-hot Nearest path: Separable1D + Nearest + CleanFastPath + Single-Block (F32/U16/U8)!
    // Hoists `[usize; N]` X-indices once outside `for py in 0..N` for direct flat slice indexing.
    if !BILINEAR
        && CLEAN
        && let (CoordPlan::Separable1D { u, v, .. }, Some(blk)) =
            (plan, SingleBlockRef::from_source(src))
    {
        let x_idx = blk.precompute_nearest_x(u);
        if !opaque {
            return finish_single_rows::<N>(sink, false, |py, row_f32| {
                blk.sample_nearest_row_f32(&x_idx, v[py], row_f32);
            });
        }
        match sink {
            SingleBandSink::Slice(dst) => {
                write_single_rows_into::<N>(dst, |py, row_f32| {
                    blk.sample_nearest_row_f32(&x_idx, v[py], row_f32);
                });
                return None;
            }
            SingleBandSink::Bytes(style) => {
                let ramp = cogzilla_raster::RescaleSpec::new(style.rescale_min, style.rescale_max);
                let max_y = (blk.height() as i32 - 1).max(0);
                let br = blk.base_row();
                match style.format {
                    OutputFormat::RawF32
                    | OutputFormat::RawF64
                    | OutputFormat::Npy
                    | OutputFormat::NpyF64 => {
                        return Some(encode_single_band_raw_rows::<N>(|py, row_f32| {
                            blk.sample_nearest_row_f32(&x_idx, v[py], row_f32);
                        }));
                    }
                    OutputFormat::Png
                    | OutputFormat::Webp { .. }
                    | OutputFormat::Avif { .. }
                    | OutputFormat::Jxl { .. }
                    | OutputFormat::Jpeg { .. }
                    | OutputFormat::RawRgba => {
                        return Some(SCRATCH.with(|cell| {
                            let mut guard = cell.borrow_mut();
                            let sc = &mut *guard;
                            let y_row =
                                |py: usize| -> usize { nearest_block_index(v[py], br, max_y) };
                            match blk {
                                SingleBlockRef::F32(flat, _, _, row_stride) => {
                                    encode_opaque_u8_index_rows::<N>(
                                        style,
                                        &mut sc.img_buf,
                                        &mut sc.row_buf,
                                        |py, row_idx| {
                                            let row = &flat[y_row(py) * row_stride..];
                                            for px in 0..N {
                                                row_idx[px] = ramp.apply_u8(row[x_idx[px]]);
                                            }
                                        },
                                    )
                                }
                                SingleBlockRef::U16(flat, _, _, row_stride) => {
                                    encode_opaque_u8_index_rows::<N>(
                                        style,
                                        &mut sc.img_buf,
                                        &mut sc.row_buf,
                                        |py, row_idx| {
                                            let row = &flat[y_row(py) * row_stride..];
                                            for px in 0..N {
                                                row_idx[px] = ramp.apply_u8(row[x_idx[px]] as f32);
                                            }
                                        },
                                    )
                                }
                                SingleBlockRef::U8(flat, _, _, row_stride) => {
                                    let mut u8_lut = [0u8; 256];
                                    for i in 0..256 {
                                        u8_lut[i] = ramp.apply_u8(i as f32);
                                    }
                                    encode_opaque_u8_index_rows::<N>(
                                        style,
                                        &mut sc.img_buf,
                                        &mut sc.row_buf,
                                        |py, row_idx| {
                                            let row = &flat[y_row(py) * row_stride..];
                                            for px in 0..N {
                                                row_idx[px] = u8_lut[row[x_idx[px]] as usize];
                                            }
                                        },
                                    )
                                }
                            }
                        }));
                    }
                }
            }
        }
    }

    // Ultra-hot SIMD path: Separable1D + Bilinear + CleanFastPath + Single-Block (F32/U16/U8)!
    if BILINEAR
        && CLEAN
        && let (CoordPlan::Separable1D { u, v, .. }, Some(blk)) =
            (plan, SingleBlockRef::from_source(src))
    {
        return finish_single_rows::<N>(sink, opaque, |py, row_f32| {
            blk.sample_bilinear_row_f32(u, v[py], row_f32);
        });
    }

    // Multi-block / general separable row-run fast path: splits each row into contiguous
    // same-block runs once per tile and dispatches directly onto typed block slices.
    if let CoordPlan::Separable1D { u, v, .. } = plan {
        if !BILINEAR {
            let x_plan = SeparableNearestPlan::<N>::build::<CLEAN>(u, src);
            return finish_single_rows::<N>(sink, opaque, |py, row_f32| {
                x_plan.sample_row::<CLEAN>(src, v[py], row_f32);
            });
        } else {
            let x_plan = SeparableBilinearPlan::<N>::build(u, src);
            return finish_single_rows::<N>(sink, opaque, |py, row_f32| {
                x_plan.sample_row::<CLEAN>(src, u, v[py], row_f32);
            });
        }
    }

    finish_single_rows::<N>(sink, opaque, |py, row_f32| {
        for_each_pixel_in_row(plan, py, |px, u, v| {
            row_f32[px] = sample_val::<BILINEAR, CLEAN>(src, u, v);
        });
    })
}

/// Sample a single band directly into an `N * N` contiguous `f32` slice (`dst`), bypassing
/// `OutputFormat::RawF32` byte serialization and intermediate buffer allocations.
pub fn sample_single_band_into<const N: usize>(
    plan: &CoordPlan<N>,
    src: &BandSource<'_>,
    resample: ResampleMode,
    dst: &mut [f32],
) {
    debug_assert_eq!(src.origin(), plan.origin());
    let len = N * N;
    assert!(
        dst.len() >= len,
        "sample_single_band_into destination too small ({} < {})",
        dst.len(),
        len
    );
    let dst = &mut dst[..len];
    if src.all_nodata() {
        dst.fill(f32::NAN);
        return;
    }
    if src.is_complex() {
        let style = SingleBandStyle {
            rescale_min: 0.0,
            rescale_max: 1.0,
            colormap: crate::colormap::ColormapName::Grayscale,
            resample,
            format: OutputFormat::RawF32,
        };
        let raw = super::complex::render_complex_tile(
            plan,
            src,
            &style,
            cogzilla_raster::ComplexMode::Amplitude,
        );
        for (out, chunk) in dst.iter_mut().zip(raw.chunks_exact(4)) {
            *out = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        return;
    }
    let clean = super::clean_sampler(plan, resample)(src);

    match (resample, clean) {
        (ResampleMode::Nearest, true) => {
            let _ = render_single_specialized_sink::<N, false, true>(
                plan,
                src,
                SingleBandSink::Slice(dst),
            );
        }
        (ResampleMode::Nearest, false) => {
            let _ = render_single_specialized_sink::<N, false, false>(
                plan,
                src,
                SingleBandSink::Slice(dst),
            );
        }
        (mode, _) if plan_separable_conv_scale(plan, mode).is_some() => {
            let (sx, sy) = coord_plan_scale(plan);
            if let CoordPlan::Separable1D { u, v, .. } = plan {
                let cols = AxisTapTable::build(mode, &u[..], sx, src.ifd_w(), src.origin().col);
                let rows = AxisTapTable::build(mode, &v[..], sy, src.ifd_h(), src.origin().row);
                widened_plane_separable_into_with_tables(
                    &u[..],
                    &v[..],
                    src,
                    SeparableTables {
                        mode,
                        scale_x: sx,
                        scale_y: sy,
                        cols: &cols,
                        rows: &rows,
                    },
                    dst,
                );
            } else {
                let plane = widened_plane(plan, src, mode, sx, sy);
                dst.copy_from_slice(&plane[..len]);
            }
        }
        (ResampleMode::Bilinear, true) => {
            let _ = render_single_specialized_sink::<N, true, true>(
                plan,
                src,
                SingleBandSink::Slice(dst),
            );
        }
        (ResampleMode::Bilinear, false) => {
            let _ = render_single_specialized_sink::<N, true, false>(
                plan,
                src,
                SingleBandSink::Slice(dst),
            );
        }
        (ResampleMode::Cubic, _) => {
            let _ = finish_single_rows::<N>(SingleBandSink::Slice(dst), false, |py, row_f32| {
                for_each_pixel_in_row(plan, py, |px, u, v| {
                    row_f32[px] = sample_cubic(src, u, v);
                });
            });
        }
        (other, _) => {
            let (sx, sy) = coord_plan_scale(plan);
            let _ = finish_single_rows::<N>(SingleBandSink::Slice(dst), false, |py, row_f32| {
                for_each_pixel_in_row(plan, py, |px, u, v| {
                    row_f32[px] = sample_general_unwidened(src, u, v, sx, sy, other);
                });
            });
        }
    }
}

/// Sample `srcs.len()` bands directly into a contiguous CHW `f32` slice (`srcs.len() * N * N`),
/// fusing 3-band aligned RGB bilinear resampling into a single pass over shared interleaved
/// `RgbU8Channel` blocks and hoisted `SeparableBilinearPlan`.
pub fn sample_bands_into<const N: usize>(
    plan: &CoordPlan<N>,
    srcs: &[BandSource<'_>],
    resample: ResampleMode,
    dst: &mut [f32],
) {
    debug_assert!(srcs.iter().all(|src| src.origin() == plan.origin()));
    let npix = N * N;
    let needed = srcs.len() * npix;
    assert!(
        dst.len() >= needed,
        "sample_bands_into destination too small ({} < {})",
        dst.len(),
        needed
    );
    if srcs.len() == 3
        && resample == ResampleMode::Bilinear
        && plan_separable_conv_scale(plan, resample).is_none()
        && let CoordPlan::Separable1D { u, v, .. } = plan
        && !srcs[0].is_complex()
        && !srcs[1].is_complex()
        && !srcs[2].is_complex()
        && srcs[0].same_grid_as(&srcs[1])
        && srcs[0].same_grid_as(&srcs[2])
        && srcs[0].ifd_w() == srcs[1].ifd_w()
        && srcs[0].ifd_w() == srcs[2].ifd_w()
        && srcs[0].ifd_h() == srcs[1].ifd_h()
        && srcs[0].ifd_h() == srcs[2].ifd_h()
        && srcs
            .iter()
            .all(|s| s.nodata_override().is_none() && s.scale_offset().is_none())
    {
        if srcs[0].all_nodata() && srcs[1].all_nodata() && srcs[2].all_nodata() {
            dst[..needed].fill(f32::NAN);
            return;
        }
        let clean = super::clean_sampler(plan, resample);
        let [c0_clean, c1_clean, c2_clean] = [&srcs[0], &srcs[1], &srcs[2]].map(clean);
        if c0_clean == c1_clean && c1_clean == c2_clean {
            if c0_clean {
                sample_rgb_bands_bilinear_separable::<N, true>(u, v, srcs, &mut dst[..needed]);
            } else {
                sample_rgb_bands_bilinear_separable::<N, false>(u, v, srcs, &mut dst[..needed]);
            }
            return;
        }
    }
    for (b, src) in srcs.iter().enumerate() {
        sample_single_band_into::<N>(plan, src, resample, &mut dst[b * npix..(b + 1) * npix]);
    }
}

fn sample_rgb_bands_bilinear_separable<const N: usize, const CLEAN: bool>(
    u: &[f32; N],
    v: &[f32; N],
    srcs: &[BandSource<'_>],
    dst: &mut [f32],
) {
    let npix = N * N;
    let bplan = SeparableBilinearPlan::<N>::build(u, &srcs[0]);
    let (dst_r, rest) = dst.split_at_mut(npix);
    let (dst_g, dst_b) = rest.split_at_mut(npix);
    let tile_h = srcs[0].tile_h();
    let shift_y = tile_h.is_power_of_two().then(|| tile_h.trailing_zeros());
    let mask_y = tile_h.wrapping_sub(1);
    let tw = srcs[0].tile_w() as usize;
    let gw = srcs[0].grid_w();
    let gh = srcs[0].grid_h();

    for py in 0..N {
        let vy = v[py];
        let rr_row = &mut dst_r[py * N..(py + 1) * N];
        let rg_row = &mut dst_g[py * N..(py + 1) * N];
        let rb_row = &mut dst_b[py * N..(py + 1) * N];
        if !CLEAN && !srcs[0].contains_y(vy) {
            rr_row.fill(f32::NAN);
            rg_row.fill(f32::NAN);
            rb_row.fill(f32::NAN);
            continue;
        }
        let (y0, fy) = srcs[0].floor_y(vy);
        let interior_y = if y0 >= 0 && y0.saturating_add(1) < srcs[0].ifd_h() {
            let (ty, ly) = div_mod(y0 as u32, tile_h, shift_y, mask_y);
            let gy = ty.wrapping_sub(srcs[0].ty0());
            (ly + 1 < tile_h && gy < gh).then_some((gy, ly))
        } else {
            None
        };
        let Some((gy, ly)) = interior_y else {
            for px in 0..N {
                let ux = u[px];
                rr_row[px] = sample_bilinear_outlined::<CLEAN>(&srcs[0], ux, vy);
                rg_row[px] = sample_bilinear_outlined::<CLEAN>(&srcs[1], ux, vy);
                rb_row[px] = sample_bilinear_outlined::<CLEAN>(&srcs[2], ux, vy);
            }
            continue;
        };
        let row0_off = (ly as usize) * tw;
        let row1_off = row0_off + tw;
        let base_idx = (gy * gw) as usize;
        let b0_row = &srcs[0].blocks()[base_idx..];
        let b1_row = &srcs[1].blocks()[base_idx..];
        let b2_row = &srcs[2].blocks()[base_idx..];

        for run in &bplan.runs {
            let (s, e) = (run.start, run.end);
            if run.gx == u32::MAX {
                for px in s..e {
                    let ux = u[px];
                    rr_row[px] = sample_bilinear_outlined::<CLEAN>(&srcs[0], ux, vy);
                    rg_row[px] = sample_bilinear_outlined::<CLEAN>(&srcs[1], ux, vy);
                    rb_row[px] = sample_bilinear_outlined::<CLEAN>(&srcs[2], ux, vy);
                }
                continue;
            }
            let gx = run.gx as usize;
            match (b0_row[gx], b1_row[gx], b2_row[gx]) {
                (None, None, None) => {
                    rr_row[s..e].fill(f32::NAN);
                    rg_row[s..e].fill(f32::NAN);
                    rb_row[s..e].fill(f32::NAN);
                }
                (Some(k0), Some(k1), Some(k2))
                    if ly + 1 < k0.height
                        && run.max_lx + 1 < k0.width
                        && (k1.width, k1.height) == (k0.width, k0.height)
                        && (k2.width, k2.height) == (k0.width, k0.height) =>
                {
                    if let (
                        BandData::RgbU8Channel {
                            rgb: rgb0,
                            channel: 0,
                            nodata: None,
                        },
                        BandData::RgbU8Channel {
                            rgb: rgb1,
                            channel: 1,
                            nodata: None,
                        },
                        BandData::RgbU8Channel {
                            rgb: rgb2,
                            channel: 2,
                            nodata: None,
                        },
                    ) = (&k0.data, &k1.data, &k2.data)
                        && std::ptr::eq(rgb0.as_ptr(), rgb1.as_ptr())
                        && std::ptr::eq(rgb0.as_ptr(), rgb2.as_ptr())
                    {
                        let span = (run.max_lx as usize) + 2;
                        let row0 = &rgb0[row0_off * 3..(row0_off + span) * 3];
                        let row1 = &rgb0[row1_off * 3..(row1_off + span) * 3];
                        let lx = &bplan.lx[s..e];
                        let fx = &bplan.fx[s..e];
                        let rr = &mut rr_row[s..e];
                        let rg = &mut rg_row[s..e];
                        let rb = &mut rb_row[s..e];
                        for i in 0..rr.len() {
                            let x3 = (lx[i] as usize) * 3;
                            let f = fx[i];
                            if let (
                                Some(&[r00, g00, b00, r10, g10, b10]),
                                Some(&[r01, g01, b01, r11, g11, b11]),
                            ) = (
                                row0.get(x3..).and_then(|r| r.first_chunk::<6>()),
                                row1.get(x3..).and_then(|r| r.first_chunk::<6>()),
                            ) {
                                rr[i] = super::blend_clean_quad(
                                    r00 as f32, r10 as f32, r01 as f32, r11 as f32, f, fy,
                                );
                                rg[i] = super::blend_clean_quad(
                                    g00 as f32, g10 as f32, g01 as f32, g11 as f32, f, fy,
                                );
                                rb[i] = super::blend_clean_quad(
                                    b00 as f32, b10 as f32, b01 as f32, b11 as f32, f, fy,
                                );
                            }
                        }
                    } else {
                        let params = BilinearRunParams {
                            lx: &bplan.lx[s..e],
                            fx: &bplan.fx[s..e],
                            fy,
                            nd_ov: None,
                            sc_off: None,
                        };
                        sample_bilinear_block_run::<CLEAN>(
                            &k0.data,
                            row0_off,
                            row1_off,
                            run.max_lx as usize,
                            params,
                            &mut rr_row[s..e],
                        );
                        sample_bilinear_block_run::<CLEAN>(
                            &k1.data,
                            row0_off,
                            row1_off,
                            run.max_lx as usize,
                            params,
                            &mut rg_row[s..e],
                        );
                        sample_bilinear_block_run::<CLEAN>(
                            &k2.data,
                            row0_off,
                            row1_off,
                            run.max_lx as usize,
                            params,
                            &mut rb_row[s..e],
                        );
                    }
                }
                _ => {
                    for px in s..e {
                        let ux = u[px];
                        rr_row[px] = sample_bilinear_outlined::<CLEAN>(&srcs[0], ux, vy);
                        rg_row[px] = sample_bilinear_outlined::<CLEAN>(&srcs[1], ux, vy);
                        rb_row[px] = sample_bilinear_outlined::<CLEAN>(&srcs[2], ux, vy);
                    }
                }
            }
        }
    }
}

pub fn render_single_band<const N: usize>(
    plan: &CoordPlan<N>,
    src: &BandSource<'_>,
    style: &SingleBandStyle,
) -> Bytes {
    debug_assert_eq!(src.origin(), plan.origin());
    if src.all_nodata() {
        return empty_tile_bytes(N as u32, style.format, 1);
    }
    if src.is_complex() {
        return super::complex::render_complex_tile(
            plan,
            src,
            style,
            cogzilla_raster::ComplexMode::Amplitude,
        );
    }
    let clean = super::clean_sampler(plan, style.resample)(src);

    match (style.resample, clean) {
        (ResampleMode::Nearest, true) => {
            render_single_specialized::<N, false, true>(plan, src, style)
        }
        (ResampleMode::Nearest, false) => {
            render_single_specialized::<N, false, false>(plan, src, style)
        }
        (mode, _) if plan_separable_conv_scale(plan, mode).is_some() => {
            let (sx, sy) = coord_plan_scale(plan);
            if let CoordPlan::Separable1D { u, v, .. } = plan {
                let cols = AxisTapTable::build(mode, &u[..], sx, src.ifd_w(), src.origin().col);
                let rows = AxisTapTable::build(mode, &v[..], sy, src.ifd_h(), src.origin().row);
                SINGLE_PLANE_SCRATCH.with(|cell| {
                    let mut plane = cell.borrow_mut();
                    let len = N * N;
                    if plane.len() < len {
                        plane.resize(len, 0.0);
                    }
                    widened_plane_separable_into_with_tables(
                        &u[..],
                        &v[..],
                        src,
                        SeparableTables {
                            mode,
                            scale_x: sx,
                            scale_y: sy,
                            cols: &cols,
                            rows: &rows,
                        },
                        &mut plane[..len],
                    );
                    let out = render_plane_single::<N>(&plane[..len], style);
                    super::trim_tls_vec(&mut plane, super::MAX_TLS_F32_ELEMS);
                    out
                })
            } else {
                render_plane_single::<N>(&widened_plane(plan, src, mode, sx, sy), style)
            }
        }
        (ResampleMode::Bilinear, true) => {
            render_single_specialized::<N, true, true>(plan, src, style)
        }
        (ResampleMode::Bilinear, false) => {
            render_single_specialized::<N, true, false>(plan, src, style)
        }
        (ResampleMode::Cubic, _) => render_eval_fn(plan, style, |u, v| sample_cubic(src, u, v)),
        (other, _) => {
            let (sx, sy) = coord_plan_scale(plan);
            render_eval_fn(plan, style, |u, v| {
                sample_general_unwidened(src, u, v, sx, sy, other)
            })
        }
    }
}

#[cfg(test)]
mod tests;
