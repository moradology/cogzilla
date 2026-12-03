//! Monomorphized single-band fused resampling and tile rendering kernels.

use std::cell::RefCell;

use bytes::Bytes;
use cogzilla_codec::BandData;
use cogzilla_proj::CoordPlan;

use crate::colormap::{ColormapLut, nodata_index};
use crate::png_fast::{
    encode_filtered_png, encode_indexed_png, filter_sub_ga_row, filter_sub_u8_row,
};
use crate::source::BandSource;

use super::{
    AxisTapTable, OutputFormat, ResampleMode, SCRATCH, SeparableTables, SingleBandStyle,
    SingleBlockRef, build_plte_nodata, build_plte_opaque, coord_plan_scale, empty_tile_bytes,
    encode_rgba_or_rgb_tail, fast_floor_i32, for_each_pixel_in_row, plan_separable_conv_scale,
    render_eval_fn, render_plane_single, rescale_u8, safe_rescale_denom, sample_bilinear,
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
fn apply_nd_scale(v: f32, nd_ov: Option<f64>, sc_off: Option<(f32, f32)>) -> f32 {
    if let Some(nd) = nd_ov
        && f64::from(v) == nd
    {
        return f32::NAN;
    }
    if let Some((sc, off)) = sc_off
        && !v.is_nan()
    {
        return v * sc + off;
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
                let x = fast_floor_i32(u[px] + 0.5).0;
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
        let y = fast_floor_i32(vy + 0.5).0;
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
        let nd_ov = src.nodata_override();
        let sc_off = src.scale_offset();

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
                            let v = unsafe { blk.data.get_f32_unchecked(row_off + lx as usize) };
                            apply_nd_scale(v, nd_ov, sc_off)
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
    nd_ov: Option<f64>,
    sc_off: Option<(f32, f32)>,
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
                let v = unsafe { *row.get_unchecked(x as usize) };
                *o = if v == nd { f32::NAN } else { v as f32 };
            }
        }
        BandData::U8 { data, nodata: None } => {
            let row = &data[row_off..row_end];
            for (o, &x) in dst.iter_mut().zip(lx.iter()) {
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
                let v = unsafe { *row.get_unchecked(x as usize) };
                *o = if v == nd { f32::NAN } else { v as f32 };
            }
        }
        BandData::F64(s) => {
            let row = &s[row_off..row_end];
            for (o, &x) in dst.iter_mut().zip(lx.iter()) {
                let v = unsafe { *row.get_unchecked(x as usize) };
                *o = if nd_ov == Some(v) { f32::NAN } else { v as f32 };
            }
        }
        BandData::I64 { .. } | BandData::U64 { .. } => {
            for (o, &x) in dst.iter_mut().zip(lx.iter()) {
                *o = unsafe { data.get_f32_unchecked(row_off + x as usize) };
            }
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
                        *o = unsafe { *row.get_unchecked((x as usize) * 3 + ch) } as f32;
                    }
                }
                Some(nd) => {
                    for (o, &x) in dst.iter_mut().zip(lx.iter()) {
                        let v = unsafe { *row.get_unchecked((x as usize) * 3 + ch) };
                        *o = if v == nd { f32::NAN } else { v as f32 };
                    }
                }
            }
        }
        _ => {
            for (o, &x) in dst.iter_mut().zip(lx.iter()) {
                *o = unsafe { data.get_f32_unchecked(row_off + x as usize) };
            }
        }
    }

    match (nd_ov, sc_off) {
        (Some(nd), Some((sc, off))) => {
            for o in dst.iter_mut() {
                let v = *o;
                if f64::from(v) == nd {
                    *o = f32::NAN;
                } else if !v.is_nan() {
                    *o = v * sc + off;
                }
            }
        }
        (Some(nd), None) => {
            for o in dst.iter_mut() {
                if f64::from(*o) == nd {
                    *o = f32::NAN;
                }
            }
        }
        (None, Some((sc, off))) => {
            for o in dst.iter_mut() {
                let v = *o;
                if !v.is_nan() {
                    *o = v * sc + off;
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
                let (x0, fx) = fast_floor_i32(u[px]);
                if x0 < 0 || x0 + 1 >= ifd_w {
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
        if !CLEAN && !BandSource::axis_contains_sample(vy, src.ifd_h()) {
            out.fill(f32::NAN);
            return;
        }
        let (y0, fy) = fast_floor_i32(vy);
        let tile_h = src.tile_h();
        let shift_y = tile_h.is_power_of_two().then(|| tile_h.trailing_zeros());
        let mask_y = tile_h.wrapping_sub(1);

        let interior_y = if y0 >= 0 && y0 + 1 < src.ifd_h() {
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
                out[px] = sample_bilinear::<CLEAN>(src, u[px], vy);
            }
            return;
        };

        let tw = src.tile_w() as usize;
        let row0_off = (ly as usize) * tw;
        let row1_off = row0_off + tw;
        let row_blocks = &src.blocks()[(gy * src.grid_w()) as usize..];
        let nd_ov = src.nodata_override();
        let sc_off = src.scale_offset();

        for run in &self.runs {
            if run.gx == u32::MAX {
                for px in run.start..run.end {
                    out[px] = sample_bilinear::<CLEAN>(src, u[px], vy);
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
                            sc_off,
                        },
                        &mut out[run.start..run.end],
                    );
                }
                Some(_) => {
                    for px in run.start..run.end {
                        out[px] = sample_bilinear::<CLEAN>(src, u[px], vy);
                    }
                }
            }
        }
    }
}

/// Bit-identical bilinear quad blend matching `sample_bilinear::<CLEAN>` for 4 in-bounds taps.
#[inline(always)]
fn blend_quad<const CLEAN: bool>(v00: f32, v10: f32, v01: f32, v11: f32, fx: f32, fy: f32) -> f32 {
    if CLEAN {
        let top = v00 + (v10 - v00) * fx;
        let bot = v01 + (v11 - v01) * fx;
        top + (bot - top) * fy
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
    nd_ov: Option<f64>,
    sc_off: Option<(f32, f32)>,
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
            let v10 = to_f32(unsafe { *row0.get_unchecked(x + 1) });
            let v01 = to_f32(unsafe { *row1.get_unchecked(x) });
            let v11 = to_f32(unsafe { *row1.get_unchecked(x + 1) });
            dst[i] = blend_quad::<CLEAN>(v00, v10, v01, v11, fx[i], fy);
        }
    } else {
        for i in 0..dst.len() {
            let x = lx[i] as usize;
            let v00 = apply_nd_scale(to_f32(unsafe { *row0.get_unchecked(x) }), nd_ov, sc_off);
            let v10 = apply_nd_scale(to_f32(unsafe { *row0.get_unchecked(x + 1) }), nd_ov, sc_off);
            let v01 = apply_nd_scale(to_f32(unsafe { *row1.get_unchecked(x) }), nd_ov, sc_off);
            let v11 = apply_nd_scale(to_f32(unsafe { *row1.get_unchecked(x + 1) }), nd_ov, sc_off);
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
                run,
                dst,
                |v| v as f32,
            );
        }
        BandData::I64 { .. } | BandData::U64 { .. } => {
            let r0: Vec<f32> = (0..span)
                .map(|i| unsafe { data.get_f32_unchecked(row0_off + i) })
                .collect();
            let r1: Vec<f32> = (0..span)
                .map(|i| unsafe { data.get_f32_unchecked(row1_off + i) })
                .collect();
            bilinear_typed_loop::<CLEAN, f32>(&r0, &r1, run, dst, |v| v);
        }
        BandData::RgbU8Channel {
            rgb,
            channel,
            nodata,
        } => {
            let row0 = &rgb[row0_off * 3..(row0_off + span) * 3];
            let row1 = &rgb[row1_off * 3..(row1_off + span) * 3];
            let ch = *channel as usize;
            let to_f32 = |v: u8| match *nodata {
                Some(nd) if v == nd => f32::NAN,
                _ => v as f32,
            };
            for i in 0..dst.len() {
                let x3 = (lx[i] as usize) * 3 + ch;
                let v00 = apply_nd_scale(to_f32(unsafe { *row0.get_unchecked(x3) }), nd_ov, sc_off);
                let v10 =
                    apply_nd_scale(to_f32(unsafe { *row0.get_unchecked(x3 + 3) }), nd_ov, sc_off);
                let v01 = apply_nd_scale(to_f32(unsafe { *row1.get_unchecked(x3) }), nd_ov, sc_off);
                let v11 =
                    apply_nd_scale(to_f32(unsafe { *row1.get_unchecked(x3 + 3) }), nd_ov, sc_off);
                dst[i] = blend_quad::<CLEAN>(v00, v10, v01, v11, fx[i], fy);
            }
        }
        _ => {
            for i in 0..dst.len() {
                let x = lx[i] as usize;
                let v00 = apply_nd_scale(
                    unsafe { data.get_f32_unchecked(row0_off + x) },
                    nd_ov,
                    sc_off,
                );
                let v10 = apply_nd_scale(
                    unsafe { data.get_f32_unchecked(row0_off + x + 1) },
                    nd_ov,
                    sc_off,
                );
                let v01 = apply_nd_scale(
                    unsafe { data.get_f32_unchecked(row1_off + x) },
                    nd_ov,
                    sc_off,
                );
                let v11 = apply_nd_scale(
                    unsafe { data.get_f32_unchecked(row1_off + x + 1) },
                    nd_ov,
                    sc_off,
                );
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

/// Encode a styled single-band `N x N` tile using caller-provided scratch buffers and a
/// monomorphized row-producing closure `sample_row(py, &mut row_f32)`.
#[inline(always)]
pub(super) fn encode_single_band_rows_with_scratch<const N: usize, const CLEAN: bool>(
    style: &SingleBandStyle,
    img_buf: &mut Vec<u8>,
    row_buf: &mut Vec<u8>,
    mut sample_row: impl FnMut(usize, &mut [f32; N]),
) -> Bytes {
    let range = safe_rescale_denom(style.rescale_min, style.rescale_max);
    let inv_range = 255.0 / range;
    let min_val = style.rescale_min;

    match style.format {
        OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64 => {
            encode_single_band_raw_rows::<N>(sample_row)
        }
        OutputFormat::Png => {
            let lut: &ColormapLut = style.colormap.lut();
            let mut row_f32 = [0.0f32; N];
            let stride = 1 + N;
            let total = N * stride;
            if img_buf.len() < total {
                img_buf.resize(total, 0);
            }
            if row_buf.len() < N {
                row_buf.resize(N, 0);
            }
            if CLEAN {
                for py in 0..N {
                    sample_row(py, &mut row_f32);
                    let row_idx = &mut row_buf[..N];
                    for px in 0..N {
                        row_idx[px] = rescale_u8(row_f32[px], inv_range, min_val);
                    }
                    filter_sub_u8_row(row_idx, &mut img_buf[py * stride..(py + 1) * stride]);
                }
                if matches!(style.colormap, crate::colormap::ColormapName::Grayscale) {
                    encode_filtered_png(N as u32, N as u32, 0, &img_buf[..total])
                } else {
                    let plte = build_plte_opaque(lut);
                    encode_indexed_png(N as u32, N as u32, plte, None, &img_buf[..total])
                }
            } else if matches!(style.colormap, crate::colormap::ColormapName::Grayscale) {
                let ga_stride = 1 + N * 2;
                let ga_total = N * ga_stride;
                if img_buf.len() < ga_total {
                    img_buf.resize(ga_total, 0);
                }
                if row_buf.len() < N * 2 {
                    row_buf.resize(N * 2, 0);
                }
                for py in 0..N {
                    sample_row(py, &mut row_f32);
                    let row_ga = &mut row_buf[..N * 2];
                    for px in 0..N {
                        let val = row_f32[px];
                        let off = px * 2;
                        if val.is_nan() {
                            row_ga[off] = 0;
                            row_ga[off + 1] = 0;
                        } else {
                            row_ga[off] = rescale_u8(val, inv_range, min_val);
                            row_ga[off + 1] = 255;
                        }
                    }
                    filter_sub_ga_row(row_ga, &mut img_buf[py * ga_stride..(py + 1) * ga_stride]);
                }
                encode_filtered_png(N as u32, N as u32, 4, &img_buf[..ga_total])
            } else {
                let (plte, merged) = build_plte_nodata(lut);
                for py in 0..N {
                    sample_row(py, &mut row_f32);
                    let row_idx = &mut row_buf[..N];
                    for px in 0..N {
                        let val = row_f32[px];
                        if val.is_nan() {
                            row_idx[px] = 0;
                        } else {
                            row_idx[px] = nodata_index(rescale_u8(val, inv_range, min_val), merged);
                        }
                    }
                    filter_sub_u8_row(row_idx, &mut img_buf[py * stride..(py + 1) * stride]);
                }
                encode_indexed_png(N as u32, N as u32, plte, Some(&[0u8]), &img_buf[..total])
            }
        }
        OutputFormat::Webp { .. } | OutputFormat::Jpeg { .. } | OutputFormat::RawRgba => {
            let lut: &ColormapLut = style.colormap.lut();
            let mut row_f32 = [0.0f32; N];
            if CLEAN {
                let total = N * N * 3;
                if img_buf.len() < total {
                    img_buf.resize(total, 0);
                }
                let buf = &mut img_buf[..total];
                for py in 0..N {
                    sample_row(py, &mut row_f32);
                    let row_off = py * N * 3;
                    for px in 0..N {
                        let idx = rescale_u8(row_f32[px], inv_range, min_val) as usize;
                        let rgb = unsafe { *lut.rgb.get_unchecked(idx) };
                        let off = row_off + px * 3;
                        buf[off] = rgb[0];
                        buf[off + 1] = rgb[1];
                        buf[off + 2] = rgb[2];
                    }
                }
                encode_rgba_or_rgb_tail(N as u32, buf, true, style.format)
            } else {
                let total = N * N * 4;
                if img_buf.len() < total {
                    img_buf.resize(total, 0);
                }
                let buf = &mut img_buf[..total];
                for py in 0..N {
                    sample_row(py, &mut row_f32);
                    let row_off = py * N * 4;
                    for px in 0..N {
                        let val = row_f32[px];
                        let px_u32 = if val.is_nan() {
                            0
                        } else {
                            let idx = rescale_u8(val, inv_range, min_val) as usize;
                            unsafe { *lut.rgba_u32.get_unchecked(idx) }
                        };
                        let off = row_off + px * 4;
                        buf[off..off + 4].copy_from_slice(&px_u32.to_ne_bytes());
                    }
                }
                encode_rgba_or_rgb_tail(N as u32, buf, false, style.format)
            }
        }
    }
}

/// Encode a styled single-band `N x N` tile from a monomorphized row-producing closure
/// `sample_row(py, &mut row_f32)`, borrowing thread-local [`SCRATCH`] buffers.
#[inline(always)]
pub(super) fn render_single_from_rows<const N: usize, const CLEAN: bool>(
    style: &SingleBandStyle,
    sample_row: impl FnMut(usize, &mut [f32; N]),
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

pub(super) fn render_single_specialized<const N: usize, const BILINEAR: bool, const CLEAN: bool>(
    plan: &CoordPlan<N>,
    src: &BandSource<'_>,
    style: &SingleBandStyle,
) -> Bytes {
    let range = safe_rescale_denom(style.rescale_min, style.rescale_max);
    let inv_range = 255.0 / range;
    let min_val = style.rescale_min;

    // Ultra-hot Nearest path: Separable1D + Nearest + CleanFastPath + Single-Block (F32/U16/U8)!
    // Hoists `[usize; N]` X-indices once outside `for py in 0..N` for direct flat slice indexing.
    if !BILINEAR && CLEAN
        && let (CoordPlan::Separable1D { u, v, .. }, Some(blk)) =
            (plan, SingleBlockRef::from_source(src))
        {
            let x_idx = blk.precompute_nearest_x(u);
            let max_y = (blk.height() as i32 - 1).max(0);
            let br_f = blk.base_row() as f32;
            match style.format {
                OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64 => {
                    let mut out = Vec::with_capacity(N * N * 4);
                    let mut row_f32 = [0.0f32; N];
                    for py in 0..N {
                        blk.sample_nearest_row_f32(&x_idx, v[py], &mut row_f32);
                        extend_f32_slice_le(&mut out, &row_f32);
                    }
                    return Bytes::from(out);
                }
                OutputFormat::Png => {
                    let lut: &ColormapLut = style.colormap.lut();
                    let plte = build_plte_opaque(lut);
                    return SCRATCH.with(|cell| {
                        let mut guard = cell.borrow_mut();
                        let sc = &mut *guard;
                        let stride = 1 + N;
                        let total = N * stride;
                        if sc.img_buf.len() < total {
                            sc.img_buf.resize(total, 0);
                        }
                        if sc.row_buf.len() < N {
                            sc.row_buf.resize(N, 0);
                        }
                        match blk {
                            SingleBlockRef::F32(flat, _, _, row_stride) => {
                                for py in 0..N {
                                    let y0 = fast_floor_i32(v[py] + 0.5 - br_f)
                                        .0
                                        .clamp(0, max_y) as usize;
                                    let row = &flat[y0 * row_stride..];
                                    let row_idx = &mut sc.row_buf[..N];
                                    for px in 0..N {
                                        row_idx[px] =
                                            rescale_u8(row[x_idx[px]], inv_range, min_val);
                                    }
                                    filter_sub_u8_row(
                                        row_idx,
                                        &mut sc.img_buf[py * stride..(py + 1) * stride],
                                    );
                                }
                            }
                            SingleBlockRef::U16(flat, _, _, row_stride) => {
                                for py in 0..N {
                                    let y0 = fast_floor_i32(v[py] + 0.5 - br_f)
                                        .0
                                        .clamp(0, max_y) as usize;
                                    let row = &flat[y0 * row_stride..];
                                    let row_idx = &mut sc.row_buf[..N];
                                    for px in 0..N {
                                        row_idx[px] =
                                            rescale_u8(row[x_idx[px]] as f32, inv_range, min_val);
                                    }
                                    filter_sub_u8_row(
                                        row_idx,
                                        &mut sc.img_buf[py * stride..(py + 1) * stride],
                                    );
                                }
                            }
                            SingleBlockRef::U8(flat, _, _, row_stride) => {
                                let mut u8_lut = [0u8; 256];
                                for i in 0..256 {
                                    u8_lut[i] = rescale_u8(i as f32, inv_range, min_val);
                                }
                                for py in 0..N {
                                    let y0 = fast_floor_i32(v[py] + 0.5 - br_f)
                                        .0
                                        .clamp(0, max_y) as usize;
                                    let row = &flat[y0 * row_stride..];
                                    let row_idx = &mut sc.row_buf[..N];
                                    for px in 0..N {
                                        row_idx[px] = u8_lut[row[x_idx[px]] as usize];
                                    }
                                    filter_sub_u8_row(
                                        row_idx,
                                        &mut sc.img_buf[py * stride..(py + 1) * stride],
                                    );
                                }
                            }
                        }
                        if matches!(style.colormap, crate::colormap::ColormapName::Grayscale) {
                            encode_filtered_png(N as u32, N as u32, 0, &sc.img_buf[..total])
                        } else {
                            encode_indexed_png(N as u32, N as u32, plte, None, &sc.img_buf[..total])
                        }
                    });
                }
                OutputFormat::Webp { .. } | OutputFormat::Jpeg { .. } | OutputFormat::RawRgba => {
                    let lut: &ColormapLut = style.colormap.lut();
                    return SCRATCH.with(|cell| {
                        let mut guard = cell.borrow_mut();
                        let sc = &mut *guard;
                        let total = N * N * 3;
                        if sc.img_buf.len() < total {
                            sc.img_buf.resize(total, 0);
                        }
                        let buf = &mut sc.img_buf[..total];
                        match blk {
                            SingleBlockRef::F32(flat, _, _, row_stride) => {
                                for py in 0..N {
                                    let y0 = fast_floor_i32(v[py] + 0.5 - br_f)
                                        .0
                                        .clamp(0, max_y) as usize;
                                    let row = &flat[y0 * row_stride..];
                                    let row_off = py * N * 3;
                                    for px in 0..N {
                                        let idx =
                                            rescale_u8(row[x_idx[px]], inv_range, min_val) as usize;
                                        let c = lut.rgb[idx];
                                        let off = row_off + px * 3;
                                        buf[off] = c[0];
                                        buf[off + 1] = c[1];
                                        buf[off + 2] = c[2];
                                    }
                                }
                            }
                            SingleBlockRef::U16(flat, _, _, row_stride) => {
                                for py in 0..N {
                                    let y0 = fast_floor_i32(v[py] + 0.5 - br_f)
                                        .0
                                        .clamp(0, max_y) as usize;
                                    let row = &flat[y0 * row_stride..];
                                    let row_off = py * N * 3;
                                    for px in 0..N {
                                        let idx = rescale_u8(
                                            row[x_idx[px]] as f32,
                                            inv_range,
                                            min_val,
                                        ) as usize;
                                        let c = lut.rgb[idx];
                                        let off = row_off + px * 3;
                                        buf[off] = c[0];
                                        buf[off + 1] = c[1];
                                        buf[off + 2] = c[2];
                                    }
                                }
                            }
                            SingleBlockRef::U8(flat, _, _, row_stride) => {
                                let mut rgb_lut = [[0u8; 3]; 256];
                                for i in 0..256 {
                                    rgb_lut[i] =
                                        lut.rgb[rescale_u8(i as f32, inv_range, min_val) as usize];
                                }
                                for py in 0..N {
                                    let y0 = fast_floor_i32(v[py] + 0.5 - br_f)
                                        .0
                                        .clamp(0, max_y) as usize;
                                    let row = &flat[y0 * row_stride..];
                                    let row_off = py * N * 3;
                                    for px in 0..N {
                                        let c = rgb_lut[row[x_idx[px]] as usize];
                                        let off = row_off + px * 3;
                                        buf[off] = c[0];
                                        buf[off + 1] = c[1];
                                        buf[off + 2] = c[2];
                                    }
                                }
                            }
                        }
                        encode_rgba_or_rgb_tail(N as u32, buf, true, style.format)
                    });
                }
            }
        }

    // Ultra-hot SIMD path: Separable1D + Bilinear + CleanFastPath + Single-Block (F32/U16/U8)!
    if BILINEAR && CLEAN
        && let (CoordPlan::Separable1D { u, v, .. }, Some(blk)) =
            (plan, SingleBlockRef::from_source(src))
    {
        return render_single_from_rows::<N, true>(style, |py, row_f32| {
            blk.sample_bilinear_row_f32(u, v[py], row_f32);
        });
    }

    // Multi-block / general separable row-run fast path: splits each row into contiguous
    // same-block runs once per tile and dispatches directly onto typed block slices.
    if let CoordPlan::Separable1D { u, v, .. } = plan {
        if !BILINEAR {
            let x_plan = SeparableNearestPlan::<N>::build::<CLEAN>(u, src);
            return render_single_from_rows::<N, CLEAN>(style, |py, row_f32| {
                x_plan.sample_row::<CLEAN>(src, v[py], row_f32);
            });
        } else {
            let x_plan = SeparableBilinearPlan::<N>::build(u, src);
            return render_single_from_rows::<N, CLEAN>(style, |py, row_f32| {
                x_plan.sample_row::<CLEAN>(src, u, v[py], row_f32);
            });
        }
    }

    render_single_generic::<N, BILINEAR, CLEAN>(plan, src, style)
}

pub fn render_single_band<const N: usize>(
    plan: &CoordPlan<N>,
    src: &BandSource<'_>,
    style: &SingleBandStyle,
) -> Bytes {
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
    let (c0, c1, r0, r1) = plan.src_pixel_bounds();
    let clean = plan.all_in_bounds() && src.is_clean_inbounds(c0, c1, r0, r1);

    match (style.resample, clean) {
        (ResampleMode::Nearest, true) => render_single_specialized::<N, false, true>(plan, src, style),
        (ResampleMode::Nearest, false) => render_single_specialized::<N, false, false>(plan, src, style),
        (mode, _) if plan_separable_conv_scale(plan, mode).is_some() => {
            let (sx, sy) = coord_plan_scale(plan);
            if let CoordPlan::Separable1D { u, v, .. } = plan {
                let cols = AxisTapTable::build(mode, &u[..], sx, src.ifd_w());
                let rows = AxisTapTable::build(mode, &v[..], sy, src.ifd_h());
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
        (ResampleMode::Bilinear, true) => render_single_specialized::<N, true, true>(plan, src, style),
        (ResampleMode::Bilinear, false) => render_single_specialized::<N, true, false>(plan, src, style),
        (ResampleMode::Cubic, _) => render_eval_fn(plan, style, |u, v| sample_cubic(src, u, v)),
        (other, _) => {
            let (sx, sy) = coord_plan_scale(plan);
            render_eval_fn(plan, style, |u, v| sample_general_unwidened(src, u, v, sx, sy, other))
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::Read;
    use std::sync::Arc;

    use cogzilla_codec::{AlignedF32Slab, BandData, BlockStats, DecodedBand};
    use flate2::read::ZlibDecoder;

    use super::*;
    use crate::colormap::ColormapName;

    type MultiBlockCase<'a> = (
        &'static str,
        [Option<&'a DecodedBand>; 2],
        Option<f64>,
        Option<(f32, f32)>,
    );

    fn clean_stats(min: f32, max: f32) -> BlockStats {
        BlockStats {
            all_nodata: false,
            no_nodata: true,
            min,
            max,
        }
    }

    fn dirty_stats(min: f32, max: f32) -> BlockStats {
        BlockStats {
            all_nodata: false,
            no_nodata: false,
            min,
            max,
        }
    }

    fn all_nodata_stats() -> BlockStats {
        BlockStats {
            all_nodata: true,
            no_nodata: false,
            min: f32::NAN,
            max: f32::NAN,
        }
    }

    fn f32_band_strided(
        w: u32,
        h: u32,
        stride_w: u32,
        no_nodata: bool,
        f: impl Fn(u32, u32) -> f32,
    ) -> DecodedBand {
        let mut slab = AlignedF32Slab::filled((stride_w * h) as usize, f32::NAN);
        let dst = slab.as_mut_slice();
        let mut min = f32::INFINITY;
        let mut max = f32::NEG_INFINITY;
        for r in 0..h {
            for c in 0..w {
                let v = f(c, r);
                dst[(r * stride_w + c) as usize] = v;
                if v.is_finite() {
                    min = min.min(v);
                    max = max.max(v);
                }
            }
        }
        DecodedBand {
            width: w,
            height: h,
            data: BandData::F32(slab),
            stats: if no_nodata {
                clean_stats(min, max)
            } else {
                dirty_stats(min, max)
            },
        }
    }

    fn f32_band(w: u32, h: u32, no_nodata: bool, f: impl Fn(u32, u32) -> f32) -> DecodedBand {
        f32_band_strided(w, h, w, no_nodata, f)
    }

    fn u16_band(w: u32, h: u32, nodata: Option<u16>, f: impl Fn(u32, u32) -> u16) -> DecodedBand {
        let mut data = Vec::with_capacity((w * h) as usize);
        for r in 0..h {
            for c in 0..w {
                data.push(f(c, r));
            }
        }
        DecodedBand {
            width: w,
            height: h,
            data: BandData::U16 {
                data: data.into_boxed_slice(),
                nodata,
            },
            stats: if nodata.is_none() {
                clean_stats(0.0, 65535.0)
            } else {
                dirty_stats(0.0, 65535.0)
            },
        }
    }

    fn u8_band(w: u32, h: u32, nodata: Option<u8>, f: impl Fn(u32, u32) -> u8) -> DecodedBand {
        let mut data = Vec::with_capacity((w * h) as usize);
        for r in 0..h {
            for c in 0..w {
                data.push(f(c, r));
            }
        }
        DecodedBand {
            width: w,
            height: h,
            data: BandData::U8 {
                data: data.into_boxed_slice(),
                nodata,
            },
            stats: if nodata.is_none() {
                clean_stats(0.0, 255.0)
            } else {
                dirty_stats(0.0, 255.0)
            },
        }
    }

    fn f64_band(w: u32, h: u32, no_nodata: bool, f: impl Fn(u32, u32) -> f64) -> DecodedBand {
        let mut data = Vec::with_capacity((w * h) as usize);
        for r in 0..h {
            for c in 0..w {
                data.push(f(c, r));
            }
        }
        DecodedBand {
            width: w,
            height: h,
            data: BandData::F64(data.into_boxed_slice()),
            stats: if no_nodata {
                clean_stats(0.0, 1000.0)
            } else {
                dirty_stats(0.0, 1000.0)
            },
        }
    }

    fn i64_band(
        w: u32,
        h: u32,
        nodata: Option<i64>,
        valid: Option<Box<[u8]>>,
        f: impl Fn(u32, u32) -> i64,
    ) -> DecodedBand {
        let mut data = Vec::with_capacity((w * h) as usize);
        for r in 0..h {
            for c in 0..w {
                data.push(f(c, r));
            }
        }
        let clean = nodata.is_none() && valid.is_none();
        DecodedBand {
            width: w,
            height: h,
            data: BandData::I64 {
                data: data.into_boxed_slice(),
                nodata,
                valid,
            },
            stats: if clean {
                clean_stats(-1000.0, 1000.0)
            } else {
                dirty_stats(-1000.0, 1000.0)
            },
        }
    }

    fn u64_band(w: u32, h: u32, nodata: Option<u64>, f: impl Fn(u32, u32) -> u64) -> DecodedBand {
        let mut data = Vec::with_capacity((w * h) as usize);
        for r in 0..h {
            for c in 0..w {
                data.push(f(c, r));
            }
        }
        DecodedBand {
            width: w,
            height: h,
            data: BandData::U64 {
                data: data.into_boxed_slice(),
                nodata,
                valid: None,
            },
            stats: if nodata.is_none() {
                clean_stats(0.0, 1000.0)
            } else {
                dirty_stats(0.0, 1000.0)
            },
        }
    }

    fn rgb_ch_band(
        w: u32,
        h: u32,
        channel: u8,
        nodata: Option<u8>,
        f: impl Fn(u32, u32) -> [u8; 3],
    ) -> DecodedBand {
        let mut rgb = Vec::with_capacity((w * h * 3) as usize);
        for r in 0..h {
            for c in 0..w {
                rgb.extend_from_slice(&f(c, r));
            }
        }
        DecodedBand {
            width: w,
            height: h,
            data: BandData::RgbU8Channel {
                rgb: Arc::from(rgb.into_boxed_slice()),
                channel,
                nodata,
            },
            stats: if nodata.is_none() {
                clean_stats(0.0, 255.0)
            } else {
                dirty_stats(0.0, 255.0)
            },
        }
    }

    fn sep_plan<const N: usize>(
        u_fn: impl Fn(usize) -> f32,
        v_fn: impl Fn(usize) -> f32,
        bounds: (i32, i32, i32, i32),
        all_in_bounds: bool,
    ) -> CoordPlan<N> {
        CoordPlan::Separable1D {
            u: Box::new(std::array::from_fn(u_fn)),
            v: Box::new(std::array::from_fn(v_fn)),
            src_min_col: bounds.0,
            src_max_col: bounds.1,
            src_min_row: bounds.2,
            src_max_row: bounds.3,
            all_in_bounds,
        }
    }

    fn exact_plan<const N: usize>(
        uv_fn: impl Fn(usize, usize) -> (f32, f32),
        bounds: (i32, i32, i32, i32),
        all_in_bounds: bool,
    ) -> CoordPlan<N> {
        let mut u = Vec::with_capacity(N * N);
        let mut v = Vec::with_capacity(N * N);
        for py in 0..N {
            for px in 0..N {
                let (cu, cv) = uv_fn(px, py);
                u.push(cu);
                v.push(cv);
            }
        }
        CoordPlan::Exact2D {
            u: u.into_boxed_slice(),
            v: v.into_boxed_slice(),
            src_min_col: bounds.0,
            src_max_col: bounds.1,
            src_min_row: bounds.2,
            src_max_row: bounds.3,
            all_in_bounds,
        }
    }

    fn bytes_to_f32s(bytes: &[u8]) -> Vec<f32> {
        assert_eq!(bytes.len() % 4, 0);
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    fn assert_f32_slice_close(got: &[f32], want: &[f32], tol: f32, label: &str) {
        assert_eq!(got.len(), want.len(), "{label}: length mismatch");
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            if w.is_nan() {
                assert!(g.is_nan(), "{label}[{i}]: expected NaN, got {g}");
            } else {
                assert!(
                    !g.is_nan() && (g - w).abs() <= tol,
                    "{label}[{i}]: got {g}, want {w} (tol {tol})"
                );
            }
        }
    }

    struct DecodedPng {
        width: u32,
        height: u32,
        bit_depth: u8,
        color_type: u8,
        plte: Option<Vec<u8>>,
        trns: Option<Vec<u8>>,
        pixels: Vec<u8>,
    }

    fn decode_png(bytes: &[u8]) -> DecodedPng {
        assert!(bytes.len() > 8 && &bytes[..8] == b"\x89PNG\r\n\x1a\n", "bad PNG signature");
        let mut pos = 8usize;
        let mut width = 0u32;
        let mut height = 0u32;
        let mut bit_depth = 0u8;
        let mut color_type = 0u8;
        let mut plte = None;
        let mut trns = None;
        let mut idat = Vec::new();
        while pos + 12 <= bytes.len() {
            let len = u32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
            let ctype = &bytes[pos + 4..pos + 8];
            let data = &bytes[pos + 8..pos + 8 + len];
            match ctype {
                b"IHDR" => {
                    width = u32::from_be_bytes(data[0..4].try_into().unwrap());
                    height = u32::from_be_bytes(data[4..8].try_into().unwrap());
                    bit_depth = data[8];
                    color_type = data[9];
                }
                b"PLTE" => plte = Some(data.to_vec()),
                b"tRNS" => trns = Some(data.to_vec()),
                b"IDAT" => idat.extend_from_slice(data),
                b"IEND" => break,
                _ => {}
            }
            pos += 12 + len;
        }
        let bpp: usize = match color_type {
            0 | 3 => 1,
            2 => 3,
            4 => 2,
            6 => 4,
            other => panic!("unexpected PNG color_type {other}"),
        };
        let mut raw = Vec::new();
        ZlibDecoder::new(idat.as_slice()).read_to_end(&mut raw).unwrap();
        let row_bytes = (width as usize) * bpp;
        assert_eq!(raw.len(), (height as usize) * (1 + row_bytes));
        let mut pixels = Vec::with_capacity((height as usize) * row_bytes);
        for y in 0..height as usize {
            let row = &raw[y * (1 + row_bytes)..(y + 1) * (1 + row_bytes)];
            let filter = row[0];
            let start = pixels.len();
            match filter {
                0 => pixels.extend_from_slice(&row[1..]),
                1 => {
                    for i in 0..row_bytes {
                        let left = if i >= bpp { pixels[start + i - bpp] } else { 0 };
                        pixels.push(row[1 + i].wrapping_add(left));
                    }
                }
                other => panic!("unexpected PNG filter {other}"),
            }
        }
        DecodedPng {
            width,
            height,
            bit_depth,
            color_type,
            plte,
            trns,
            pixels,
        }
    }

    #[test]
    fn extend_f32_slice_le_preserves_exact_le_bits_and_appends() {
        let mut out = vec![0xAAu8, 0xBB];
        extend_f32_slice_le(&mut out, &[]);
        assert_eq!(out, vec![0xAA, 0xBB]);

        let vals = [0.0f32, -0.0, 1.5, -42.25, f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
        extend_f32_slice_le(&mut out, &vals);
        assert_eq!(&out[..2], &[0xAA, 0xBB]);
        let payload = &out[2..];
        assert_eq!(payload.len(), vals.len() * 4);
        for (i, &v) in vals.iter().enumerate() {
            assert_eq!(&payload[i * 4..(i + 1) * 4], &v.to_le_bytes());
        }
    }

    #[test]
    fn div_mod_matches_for_pow2_and_non_pow2_tiles() {
        for tile_dim in [1u32, 3, 7, 8, 13, 16, 256, 300] {
            let shift = tile_dim.is_power_of_two().then(|| tile_dim.trailing_zeros());
            let mask = tile_dim.wrapping_sub(1);
            for coord in [0u32, 1, tile_dim - 1, tile_dim, tile_dim + 1, 999, 65535] {
                assert_eq!(
                    div_mod(coord, tile_dim, shift, mask),
                    (coord / tile_dim, coord % tile_dim),
                    "tile_dim={tile_dim}, coord={coord}"
                );
            }
        }
    }

    #[test]
    fn apply_nd_scale_all_four_combinations_and_nan_precedence() {
        // (None, None): identity
        assert_eq!(apply_nd_scale(10.0, None, None), 10.0);
        assert!(apply_nd_scale(f32::NAN, None, None).is_nan());

        // (Some(nd), None): nodata becomes NaN, others unchanged
        assert!(apply_nd_scale(-9999.0, Some(-9999.0), None).is_nan());
        assert_eq!(apply_nd_scale(42.0, Some(-9999.0), None), 42.0);
        assert!(apply_nd_scale(f32::NAN, Some(-9999.0), None).is_nan());

        // (None, Some((sc, off))): affine transform, NaN preserved
        assert_eq!(apply_nd_scale(10.0, None, Some((2.5, -5.0))), 20.0);
        assert!(apply_nd_scale(f32::NAN, None, Some((2.5, -5.0))).is_nan());

        // (Some(nd), Some((sc, off))): nodata checked BEFORE scale
        assert!(apply_nd_scale(0.0, Some(0.0), Some((2.0, 100.0))).is_nan());
        assert_eq!(apply_nd_scale(5.0, Some(0.0), Some((2.0, 100.0))), 110.0);
        assert!(apply_nd_scale(f32::NAN, Some(0.0), Some((2.0, 100.0))).is_nan());
    }

    #[test]
    fn blend_quad_clean_and_dirty_nodata_weight_threshold() {
        // Clean corners
        assert_eq!(blend_quad::<true>(10.0, 20.0, 30.0, 40.0, 0.0, 0.0), 10.0);
        assert_eq!(blend_quad::<true>(10.0, 20.0, 30.0, 40.0, 1.0, 0.0), 20.0);
        assert_eq!(blend_quad::<true>(10.0, 20.0, 30.0, 40.0, 0.0, 1.0), 30.0);
        assert_eq!(blend_quad::<true>(10.0, 20.0, 30.0, 40.0, 1.0, 1.0), 40.0);

        // Interior point: clean and dirty match when all 4 taps are valid
        let c = blend_quad::<true>(10.0, 20.0, 30.0, 50.0, 0.25, 0.75);
        let d = blend_quad::<false>(10.0, 20.0, 30.0, 50.0, 0.25, 0.75);
        assert!((c - d).abs() < 1e-5, "clean={c}, dirty={d}");

        // 1 NaN tap with small weight (w11 = 0.25 * 0.25 = 0.0625 -> wsum = 0.9375 >= 0.5)
        let got = blend_quad::<false>(10.0, 20.0, 30.0, f32::NAN, 0.25, 0.25);
        let expected = (10.0 * 0.5625 + 20.0 * 0.1875 + 30.0 * 0.1875) / 0.9375;
        assert!((got - expected).abs() < 1e-5, "got={got}, expected={expected}");

        // 1 NaN tap with dominant weight (w00 = 0.75 * 0.75 = 0.5625 -> wsum = 0.4375 < 0.5) => NaN
        assert!(blend_quad::<false>(f32::NAN, 20.0, 30.0, 40.0, 0.25, 0.25).is_nan());

        // Exact boundary wsum == 0.5 * wtot => valid (uses >= 0.5)
        let boundary = blend_quad::<false>(f32::NAN, 24.0, 0.0, 0.0, 0.5, 0.0);
        assert!((boundary - 24.0).abs() < 1e-6);

        // All 4 NaN => NaN
        assert!(blend_quad::<false>(f32::NAN, f32::NAN, f32::NAN, f32::NAN, 0.5, 0.5).is_nan());
    }

    #[test]
    fn separable_nearest_plan_multiblock_sparse_partial_oob_and_non_pow2() {
        // Non-power-of-two tile 10x10, sub-grid tx0=1, ty0=2, 2x2 grid covering x=[10..26), y=[20..37)
        let b00 = f32_band_strided(10, 10, 10, false, |c, r| (r * 10 + c) as f32 + 100.0);
        // b10 is None (sparse unwritten block)
        let b01 = f32_band_strided(10, 7, 10, false, |c, r| (r * 10 + c) as f32 + 300.0);
        // Partial edge block: width=6 < tile_w=10, height=7 < tile_h=10
        let b11 = f32_band_strided(6, 7, 10, false, |c, r| (r * 10 + c) as f32 + 400.0);

        let blocks = [Some(&b00), None, Some(&b01), Some(&b11)];
        let src = BandSource::new(26, 37, 10, 10, 1, 2, 2, 2, &blocks);

        // U spans: OOB negative, pre-tx0 (x=5), b00 (x=10..19), b10/b11 valid (x=20..25),
        // b11 beyond blk.width (x=26 -> OOB ifd_w), and NaN.
        let u_vals: [f32; 16] = [
            -2.0, 5.0, 10.0, 14.2, 19.0, 20.0, 22.4, 25.0, 26.0, 28.0, f32::NAN, 11.0, 15.0,
            21.0, 24.0, 35.0,
        ];
        // V spans: OOB negative, pre-ty0 (y=15), b00 (y=20..29), b01/b11 valid (y=30..36),
        // beyond blk.height / ifd_h (y=37..39), and NaN.
        let v_vals: [f32; 16] = [
            -1.0, 15.0, 20.0, 25.0, 29.0, 30.0, 33.0, 36.0, 37.0, 39.0, f32::NAN, 21.0, 28.0,
            31.0, 35.0, 50.0,
        ];
        let plan = sep_plan::<16>(|i| u_vals[i], |i| v_vals[i], (-2, 35, -1, 50), false);
        let style = SingleBandStyle::default()
            .resample(ResampleMode::Nearest)
            .format(OutputFormat::RawF32);

        let spec = bytes_to_f32s(&render_single_specialized::<16, false, false>(&plan, &src, &style));
        let oracle = bytes_to_f32s(&render_single_generic::<16, false, false>(&plan, &src, &style));
        assert_f32_slice_close(&spec, &oracle, 0.0, "nearest_multiblock_partial_oob");

        // Spot-check specific cells:
        // (px=2, py=2) => (u=10, v=20) => b00(0,0) = 100.0
        assert_eq!(spec[2 * 16 + 2], 100.0);
        // (px=5, py=2) => (u=20, v=20) => b10 is None => NaN
        assert!(spec[2 * 16 + 5].is_nan());
        // (px=5, py=5) => (u=20, v=30) => b11(0,0) = 400.0
        assert_eq!(spec[5 * 16 + 5], 400.0);
        // (px=0, py=2) => u=-2 OOB => NaN; (px=10, py=2) => u=NaN => NaN
        assert!(spec[2 * 16].is_nan());
        assert!(spec[2 * 16 + 10].is_nan());

        // Also test ifd_w larger than partial block width so `run.max_lx >= blk.width` fallback runs.
        let src_wide = BandSource::new(30, 40, 10, 10, 1, 2, 2, 2, &blocks);
        let spec_w =
            bytes_to_f32s(&render_single_specialized::<16, false, false>(&plan, &src_wide, &style));
        let gen_w =
            bytes_to_f32s(&render_single_generic::<16, false, false>(&plan, &src_wide, &style));
        assert_f32_slice_close(&spec_w, &gen_w, 0.0, "nearest_partial_block_lx_fallback");
        // (px=8, py=5) => u=26 (lx=6 >= b11.width=6), v=30 (ly=0 < b11.height=7) => NaN
        assert!(spec_w[5 * 16 + 8].is_nan());
        // (px=5, py=8) => u=20, v=37 (ly=7 >= b11.height=7) => NaN
        assert!(spec_w[8 * 16 + 5].is_nan());
    }

    #[test]
    fn separable_nearest_all_band_data_variants_and_nd_scale_match_generic() {
        // 2x1 multi-block grid (8x8 tiles => 16x8 image) forces `SeparableNearestPlan` instead of SingleBlockRef.
        let plan = sep_plan::<16>(
            |i| (i as f32) * 0.95 + 0.1,
            |i| (i as f32) * 0.45 + 0.1,
            (0, 15, 0, 7),
            true,
        );
        let style = SingleBandStyle::default()
            .resample(ResampleMode::Nearest)
            .format(OutputFormat::RawF32);

        let b_f32_0 = f32_band(8, 8, false, |c, r| if c == 3 && r == 2 { f32::NAN } else { (r * 8 + c) as f32 });
        let b_f32_1 = f32_band(8, 8, false, |c, r| (r * 8 + c + 64) as f32);

        let b_u16_0 = u16_band(8, 8, None, |c, r| (r * 8 + c) as u16 * 10);
        let b_u16_1 = u16_band(8, 8, Some(100), |c, r| if c == 1 { 100 } else { (r * 8 + c) as u16 * 10 });

        let b_u8_0 = u8_band(8, 8, None, |c, r| (r * 8 + c) as u8 * 2);
        let b_u8_1 = u8_band(8, 8, Some(255), |c, r| if r == 4 { 255 } else { (r * 8 + c) as u8 * 2 });

        let b_f64_0 = f64_band(8, 8, false, |c, r| if c == 2 { 12345.5 } else { (r * 8 + c) as f64 * 1.5 });
        let b_f64_1 = f64_band(8, 8, false, |c, r| (r * 8 + c) as f64 * 2.5);

        let mut valid_mask = vec![1u8; 64];
        valid_mask[9] = 0;
        let b_i64_0 = i64_band(8, 8, Some(-5), Some(valid_mask.into_boxed_slice()), |c, r| {
            if c == 4 { -5 } else { (r * 8 + c) as i64 - 20 }
        });
        let b_i64_1 = i64_band(8, 8, None, None, |c, r| (r * 8 + c) as i64 * 3);

        let b_u64_0 = u64_band(8, 8, Some(0), |c, r| (r * 8 + c) as u64);
        let b_u64_1 = u64_band(8, 8, None, |c, r| (r * 8 + c + 100) as u64);

        let b_rgb_0 = rgb_ch_band(8, 8, 1, None, |c, r| [c as u8 * 10, (r * 8 + c) as u8 * 3, r as u8 * 20]);
        let b_rgb_1 = rgb_ch_band(8, 8, 2, Some(200), |c, r| {
            [0, 0, if c == 5 { 200 } else { (r * 8 + c) as u8 * 2 }]
        });

        let cases: Vec<MultiBlockCase<'_>> = vec![
            ("f32_plain", [Some(&b_f32_0), Some(&b_f32_1)], None, None),
            ("f32_nd_only", [Some(&b_f32_0), Some(&b_f32_1)], Some(10.0), None),
            ("f32_scale_only", [Some(&b_f32_0), Some(&b_f32_1)], None, Some((0.5, 12.0))),
            ("f32_nd_and_scale", [Some(&b_f32_0), Some(&b_f32_1)], Some(10.0), Some((2.0, -3.0))),
            ("u16_mixed_nd", [Some(&b_u16_0), Some(&b_u16_1)], Some(20.0), Some((0.1, 1.0))),
            ("u8_mixed_nd", [Some(&b_u8_0), Some(&b_u8_1)], Some(4.0), Some((1.5, -2.0))),
            ("f64_nd_scale", [Some(&b_f64_0), Some(&b_f64_1)], Some(12345.5), Some((0.25, 5.0))),
            ("i64_nd_valid", [Some(&b_i64_0), Some(&b_i64_1)], None, Some((1.0, 50.0))),
            ("u64_nd", [Some(&b_u64_0), Some(&b_u64_1)], Some(5.0), None),
            ("rgb_ch_mixed", [Some(&b_rgb_0), Some(&b_rgb_1)], Some(12.0), Some((0.5, 0.5))),
        ];

        for (name, blocks, nd_ov, sc_off) in cases {
            let mut src = BandSource::new(16, 8, 8, 8, 0, 0, 2, 1, &blocks).with_nodata_override(nd_ov);
            if let Some((sc, off)) = sc_off {
                src = src.with_scale_offset(sc, off);
            }
            let spec = bytes_to_f32s(&render_single_specialized::<16, false, false>(&plan, &src, &style));
            let oracle = bytes_to_f32s(&render_single_generic::<16, false, false>(&plan, &src, &style));
            assert_f32_slice_close(&spec, &oracle, 1e-6, name);
        }
    }

    #[test]
    fn separable_bilinear_plan_multiblock_seams_sparse_partial_and_oob() {
        // 2x2 grid with non-power-of-two 10x10 tiles, tx0=1, ty0=1 => covers x=[10..26), y=[10..27)
        let b00 = f32_band_strided(10, 10, 10, false, |c, r| (r * 10 + c) as f32 + 10.0);
        let b10 = f32_band_strided(6, 10, 10, false, |c, r| (r * 10 + c) as f32 + 200.0);
        // b01 is None (sparse block)
        let b11 = f32_band_strided(6, 7, 10, false, |c, r| (r * 10 + c) as f32 + 400.0);

        let blocks = [Some(&b00), Some(&b10), None, Some(&b11)];
        let src = BandSource::new(26, 27, 10, 10, 1, 1, 2, 2, &blocks);

        // Include OOB, interior of b00, horizontal seam x=19.4 (lx=9, lx+1==tile_w),
        // interior of partial b10/b11, right edge x=25.2, and NaN.
        let u_vals: [f32; 16] = [
            -1.0, 9.7, 10.25, 13.5, 18.75, 19.4, 20.25, 22.5, 24.5, 25.2, 26.5, f32::NAN, 11.1,
            15.9, 21.3, 23.7,
        ];
        // Include OOB, interior of row 0, vertical seam y=19.6 (ly=9, ly+1==tile_h),
        // interior of partial row 1, bottom edge y=26.3, and NaN.
        let v_vals: [f32; 16] = [
            -1.0, 9.8, 10.25, 14.5, 18.75, 19.6, 20.25, 22.5, 25.2, 26.3, 27.5, f32::NAN, 12.2,
            17.4, 21.8, 24.1,
        ];
        let plan = sep_plan::<16>(|i| u_vals[i], |i| v_vals[i], (-1, 27, -1, 28), false);
        let style = SingleBandStyle::default()
            .resample(ResampleMode::Bilinear)
            .format(OutputFormat::RawF32);

        let spec = bytes_to_f32s(&render_single_specialized::<16, true, false>(&plan, &src, &style));
        let oracle = bytes_to_f32s(&render_single_generic::<16, true, false>(&plan, &src, &style));
        assert_f32_slice_close(&spec, &oracle, 1e-4, "bilinear_multiblock_seams_partial_oob");

        // Sparse block b01 interior (u=13.5, v=22.5) must be NaN
        assert!(spec[7 * 16 + 3].is_nan());
        // Interior of b00 (u=10.25, v=10.25) is finite and exact:
        // b00(c, r) = 10 + 10*r + c is linear => exact value 10 + 10*0.25 + 0.25 = 12.75
        assert!((spec[2 * 16 + 2] - 12.75).abs() < 1e-5);
    }

    #[test]
    fn separable_bilinear_all_band_data_variants_and_nd_scale_match_generic() {
        let plan = sep_plan::<16>(
            |i| 0.35 + (i as f32) * 0.92,
            |i| 0.25 + (i as f32) * 0.42,
            (0, 15, 0, 7),
            true,
        );
        let style = SingleBandStyle::default()
            .resample(ResampleMode::Bilinear)
            .format(OutputFormat::RawF32);

        let b_f32_0 = f32_band(8, 8, false, |c, r| if c == 4 && r == 3 { f32::NAN } else { (r * 8 + c) as f32 * 1.25 });
        let b_f32_1 = f32_band(8, 8, false, |c, r| (r * 8 + c + 64) as f32 * 1.25);

        let b_u16_0 = u16_band(8, 8, None, |c, r| (r * 8 + c) as u16 * 15);
        let b_u16_1 = u16_band(8, 8, Some(150), |c, r| if c == 2 { 150 } else { (r * 8 + c) as u16 * 15 });

        let b_u8_0 = u8_band(8, 8, None, |c, r| (r * 8 + c) as u8 * 3);
        let b_u8_1 = u8_band(8, 8, Some(255), |c, r| if r == 2 { 255 } else { (r * 8 + c) as u8 * 3 });

        let b_f64_0 = f64_band(8, 8, false, |c, r| (r * 8 + c) as f64 * 0.75);
        let b_f64_1 = f64_band(8, 8, false, |c, r| (r * 8 + c + 64) as f64 * 0.75);

        let b_i64_0 = i64_band(8, 8, Some(-10), None, |c, r| if c == 1 { -10 } else { (r * 8 + c) as i64 - 15 });
        let b_i64_1 = i64_band(8, 8, None, None, |c, r| (r * 8 + c) as i64 * 2);

        let b_u64_0 = u64_band(8, 8, Some(0), |c, r| (r * 8 + c) as u64);
        let b_u64_1 = u64_band(8, 8, None, |c, r| (r * 8 + c + 50) as u64);

        let b_rgb_0 = rgb_ch_band(8, 8, 0, None, |c, r| [(r * 8 + c) as u8 * 2, 10, 20]);
        let b_rgb_1 = rgb_ch_band(8, 8, 0, Some(100), |c, r| {
            [if c == 3 { 100 } else { (r * 8 + c) as u8 * 2 }, 10, 20]
        });

        let cases: Vec<MultiBlockCase<'_>> = vec![
            ("f32_plain", [Some(&b_f32_0), Some(&b_f32_1)], None, None),
            ("f32_nd_scale", [Some(&b_f32_0), Some(&b_f32_1)], Some(12.5), Some((0.5, 4.0))),
            ("u16_plain", [Some(&b_u16_0), Some(&b_u16_1)], None, None),
            ("u16_nd_scale", [Some(&b_u16_0), Some(&b_u16_1)], Some(30.0), Some((0.2, -1.0))),
            ("u8_plain", [Some(&b_u8_0), Some(&b_u8_1)], None, None),
            ("u8_nd_scale", [Some(&b_u8_0), Some(&b_u8_1)], Some(6.0), Some((2.0, 1.0))),
            ("f64_plain", [Some(&b_f64_0), Some(&b_f64_1)], None, None),
            ("i64_scale", [Some(&b_i64_0), Some(&b_i64_1)], None, Some((1.5, 10.0))),
            ("u64_nd", [Some(&b_u64_0), Some(&b_u64_1)], Some(3.0), None),
            ("rgb_ch_nd_scale", [Some(&b_rgb_0), Some(&b_rgb_1)], Some(8.0), Some((0.5, 2.0))),
        ];

        for (name, blocks, nd_ov, sc_off) in cases {
            let mut src = BandSource::new(16, 8, 8, 8, 0, 0, 2, 1, &blocks).with_nodata_override(nd_ov);
            if let Some((sc, off)) = sc_off {
                src = src.with_scale_offset(sc, off);
            }
            let spec = bytes_to_f32s(&render_single_specialized::<16, true, false>(&plan, &src, &style));
            let oracle = bytes_to_f32s(&render_single_generic::<16, true, false>(&plan, &src, &style));
            assert_f32_slice_close(&spec, &oracle, 1e-4, name);
        }
    }

    #[test]
    fn ultra_hot_nearest_single_block_matches_generic_across_dtypes_and_formats() {
        // Non-zero tx0=1, ty0=2 with 32x32 block covering x=[32..64), y=[64..96)
        // Use N=13 (non-multiple-of-4) to exercise scalar tails as well.
        let b_f32 = f32_band(32, 32, true, |c, r| ((r * 32 + c) as f32) * 0.25);
        let b_u16 = u16_band(32, 32, None, |c, r| ((r * 32 + c) * 37) as u16);
        let b_u8 = u8_band(32, 32, None, |c, r| ((r * 7 + c * 11) % 256) as u8);

        let plan = sep_plan::<13>(
            |i| 32.3 + (i as f32) * 2.1,
            |i| 64.4 + (i as f32) * 2.2,
            (32, 63, 64, 95),
            true,
        );

        let formats = [
            OutputFormat::RawF32,
            OutputFormat::Png,
            OutputFormat::RawRgba,
            OutputFormat::Webp { quality: None },
            OutputFormat::Jpeg { quality: 85 },
        ];
        let colormaps = [ColormapName::Grayscale, ColormapName::Viridis];

        for (name, band, min, max) in [
            ("f32", &b_f32, 0.0f32, 256.0f32),
            ("u16", &b_u16, 100.0, 35000.0),
            ("u8", &b_u8, 10.0, 240.0),
        ] {
            let blocks = [Some(band)];
            let src = BandSource::new(64, 96, 32, 32, 1, 2, 1, 1, &blocks);
            for &fmt in &formats {
                for &cmap in &colormaps {
                    let style = SingleBandStyle::default()
                        .rescale(min, max)
                        .colormap(cmap)
                        .resample(ResampleMode::Nearest)
                        .format(fmt);
                    let spec = render_single_specialized::<13, false, true>(&plan, &src, &style);
                    let oracle = render_single_generic::<13, false, true>(&plan, &src, &style);
                    assert_eq!(
                        spec, oracle,
                        "ultra-hot nearest mismatch for {name}, fmt={fmt:?}, cmap={cmap:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn simd_bilinear_single_block_matches_scalar_generic_across_dtypes_and_non_mult4() {
        let b_f32 = f32_band(32, 32, true, |c, r| ((r * 13 + c * 7) % 250) as f32 * 0.5);
        let b_u16 = u16_band(32, 32, None, |c, r| ((r * 31 + c * 17) % 10000) as u16);
        let b_u8 = u8_band(32, 32, None, |c, r| ((r * 9 + c * 5) % 256) as u8);

        // N=13 exercises both 4-wide SIMD lanes (0..12) and the scalar tail (12..13) with tx0=1, ty0=1.
        let plan_13 = sep_plan::<13>(
            |i| 32.15 + (i as f32) * 2.13,
            |i| 32.25 + (i as f32) * 2.07,
            (32, 62, 32, 62),
            true,
        );
        // N=32 exercises 8 full 4-wide SIMD iterations.
        let plan_32 = sep_plan::<32>(
            |i| 32.1 + (i as f32) * 0.91,
            |i| 32.2 + (i as f32) * 0.89,
            (32, 62, 32, 62),
            true,
        );

        for (name, band, min, max) in [
            ("f32", &b_f32, 0.0f32, 125.0f32),
            ("u16", &b_u16, 0.0, 10000.0),
            ("u8", &b_u8, 0.0, 255.0),
        ] {
            let blocks = [Some(band)];
            let src = BandSource::new(64, 64, 32, 32, 1, 1, 1, 1, &blocks);

            let style_f32 = SingleBandStyle::default()
                .rescale(min, max)
                .resample(ResampleMode::Bilinear)
                .format(OutputFormat::RawF32);
            let spec_13 = bytes_to_f32s(&render_single_specialized::<13, true, true>(&plan_13, &src, &style_f32));
            let gen_13 = bytes_to_f32s(&render_single_generic::<13, true, true>(&plan_13, &src, &style_f32));
            assert_f32_slice_close(&spec_13, &gen_13, 1e-4, &format!("simd_bilinear_13_{name}"));

            let spec_32 = bytes_to_f32s(&render_single_specialized::<32, true, true>(&plan_32, &src, &style_f32));
            let gen_32 = bytes_to_f32s(&render_single_generic::<32, true, true>(&plan_32, &src, &style_f32));
            assert_f32_slice_close(&spec_32, &gen_32, 1e-4, &format!("simd_bilinear_32_{name}"));

            // Visual RawRgba parity within <= 1 u8 ULP (FMA rounding at half-integer boundaries)
            let style_rgba = SingleBandStyle::default()
                .rescale(min, max)
                .colormap(ColormapName::Viridis)
                .resample(ResampleMode::Bilinear)
                .format(OutputFormat::RawRgba);
            let rgba_spec = render_single_specialized::<13, true, true>(&plan_13, &src, &style_rgba);
            let rgba_gen = render_single_generic::<13, true, true>(&plan_13, &src, &style_rgba);
            assert_eq!(rgba_spec.len(), 13 * 13 * 4);
            for (i, (&a, &b)) in rgba_spec.iter().zip(rgba_gen.iter()).enumerate() {
                assert!(
                    a.abs_diff(b) <= 2,
                    "simd_bilinear_rgba_{name}[{i}]: spec={a}, gen={b}"
                );
            }
        }
    }

    #[test]
    fn encode_single_band_rows_with_scratch_png_modes_and_palette_transparency() {
        let mut img_buf = Vec::new();
        let mut row_buf = Vec::new();

        // 1. CLEAN=true + Grayscale => color_type=0 (opaque grayscale)
        let style_gray = SingleBandStyle::default()
            .rescale(0.0, 255.0)
            .colormap(ColormapName::Grayscale)
            .format(OutputFormat::Png);
        let bytes = encode_single_band_rows_with_scratch::<4, true>(
            &style_gray,
            &mut img_buf,
            &mut row_buf,
            |py, row| {
                for px in 0..4 {
                    row[px] = (py * 4 + px) as f32 * 16.0;
                }
            },
        );
        let png = decode_png(&bytes);
        assert_eq!((png.width, png.height, png.bit_depth, png.color_type), (4, 4, 8, 0));
        assert!(png.plte.is_none() && png.trns.is_none());
        let expected_gray: Vec<u8> = (0..16).map(|i| (i * 16) as u8).collect();
        assert_eq!(png.pixels, expected_gray);

        // 2. CLEAN=true + Viridis => color_type=3 (indexed palette, no tRNS)
        let style_vir = SingleBandStyle::default()
            .rescale(0.0, 255.0)
            .colormap(ColormapName::Viridis)
            .format(OutputFormat::Png);
        let bytes_vir = encode_single_band_rows_with_scratch::<4, true>(
            &style_vir,
            &mut img_buf,
            &mut row_buf,
            |py, row| {
                for px in 0..4 {
                    row[px] = (py * 4 + px) as f32 * 16.0;
                }
            },
        );
        let png_vir = decode_png(&bytes_vir);
        assert_eq!(png_vir.color_type, 3);
        assert_eq!(png_vir.plte.as_ref().map(Vec::len), Some(768));
        assert!(png_vir.trns.is_none());
        assert_eq!(png_vir.pixels, expected_gray);

        // 3. CLEAN=false + Grayscale => color_type=4 (LA: NaN -> (0,0), valid -> (v,255))
        let bytes_la = encode_single_band_rows_with_scratch::<4, false>(
            &style_gray,
            &mut img_buf,
            &mut row_buf,
            |py, row| {
                for px in 0..4 {
                    row[px] = if (py + px) % 2 == 0 { f32::NAN } else { 128.0 };
                }
            },
        );
        let png_la = decode_png(&bytes_la);
        assert_eq!(png_la.color_type, 4);
        for py in 0..4 {
            for px in 0..4 {
                let off = (py * 4 + px) * 2;
                if (py + px) % 2 == 0 {
                    assert_eq!(&png_la.pixels[off..off + 2], &[0, 0]);
                } else {
                    assert_eq!(&png_la.pixels[off..off + 2], &[128, 255]);
                }
            }
        }

        // 4. CLEAN=false + Viridis => color_type=3 with tRNS=[0], NaN -> 0, valid -> nodata_index
        let bytes_vir_nd = encode_single_band_rows_with_scratch::<4, false>(
            &style_vir,
            &mut img_buf,
            &mut row_buf,
            |py, row| {
                for px in 0..4 {
                    row[px] = if px == 0 { f32::NAN } else { (py * 60 + px * 10) as f32 };
                }
            },
        );
        let png_vir_nd = decode_png(&bytes_vir_nd);
        assert_eq!(png_vir_nd.color_type, 3);
        assert_eq!(png_vir_nd.trns.as_deref(), Some(&[0u8][..]));
        let (_, merged) = build_plte_nodata(ColormapName::Viridis.lut());
        for py in 0..4 {
            for px in 0..4 {
                let got = png_vir_nd.pixels[py * 4 + px];
                if px == 0 {
                    assert_eq!(got, 0);
                } else {
                    let v = (py * 60 + px * 10) as u8;
                    assert_eq!(got, nodata_index(v, merged));
                }
            }
        }
    }

    #[test]
    fn encode_single_band_rows_with_scratch_raw_rgba_rescale_edges_and_raw_formats() {
        let mut img_buf = Vec::new();
        let mut row_buf = Vec::new();

        // Clamping below min / above max and CLEAN=true RawRgba alpha=255
        let style_clean = SingleBandStyle::default()
            .rescale(10.0, 20.0)
            .colormap(ColormapName::Viridis)
            .format(OutputFormat::RawRgba);
        let rgba_clean = encode_single_band_rows_with_scratch::<2, true>(
            &style_clean,
            &mut img_buf,
            &mut row_buf,
            |py, row| {
                if py == 0 {
                    row[0] = -5.0; // clamps to 0
                    row[1] = 10.0; // 0
                } else {
                    row[0] = 15.0; // ~128
                    row[1] = 99.0; // clamps to 255
                }
            },
        );
        let lut = ColormapName::Viridis.lut();
        assert_eq!(&rgba_clean[0..4], &[lut.rgb[0][0], lut.rgb[0][1], lut.rgb[0][2], 255]);
        assert_eq!(&rgba_clean[4..8], &[lut.rgb[0][0], lut.rgb[0][1], lut.rgb[0][2], 255]);
        assert_eq!(&rgba_clean[12..16], &[lut.rgb[255][0], lut.rgb[255][1], lut.rgb[255][2], 255]);

        // Reversed rescale (min > max) + CLEAN=false NaN -> [0,0,0,0]
        let style_rev = SingleBandStyle::default()
            .rescale(100.0, 0.0)
            .colormap(ColormapName::Grayscale)
            .format(OutputFormat::RawRgba);
        let rgba_rev = encode_single_band_rows_with_scratch::<2, false>(
            &style_rev,
            &mut img_buf,
            &mut row_buf,
            |py, row| {
                if py == 0 {
                    row[0] = 100.0; // maps to 0
                    row[1] = 0.0; // maps to 255
                } else {
                    row[0] = f32::NAN; // transparent
                    row[1] = 50.0; // ~128
                }
            },
        );
        assert_eq!(&rgba_rev[0..4], &[0, 0, 0, 255]);
        assert_eq!(&rgba_rev[4..8], &[255, 255, 255, 255]);
        assert_eq!(&rgba_rev[8..12], &[0, 0, 0, 0]);
        assert_eq!(rgba_rev[15], 255);

        // Degenerate rescale (min == max) must not panic or produce invalid alpha
        let style_degen = SingleBandStyle::default()
            .rescale(5.0, 5.0)
            .colormap(ColormapName::Grayscale)
            .format(OutputFormat::RawRgba);
        let rgba_degen = encode_single_band_rows_with_scratch::<2, true>(
            &style_degen,
            &mut img_buf,
            &mut row_buf,
            |_, row| row.fill(5.0),
        );
        assert_eq!(rgba_degen.len(), 16);
        for px in rgba_degen.chunks_exact(4) {
            assert_eq!(px[3], 255);
        }

        // All raw-array formats emit N*N*4 little-endian f32 bytes from encode_single_band_rows_with_scratch
        for fmt in [
            OutputFormat::RawF32,
            OutputFormat::RawF64,
            OutputFormat::Npy,
            OutputFormat::NpyF64,
        ] {
            let st = SingleBandStyle::default().format(fmt);
            let raw = encode_single_band_rows_with_scratch::<2, true>(
                &st,
                &mut img_buf,
                &mut row_buf,
                |py, row| {
                    row[0] = (py * 2) as f32;
                    row[1] = (py * 2 + 1) as f32;
                },
            );
            assert_eq!(bytes_to_f32s(&raw), vec![0.0, 1.0, 2.0, 3.0]);
        }

        // WebP header check when a WebP encoder feature is enabled
        #[cfg(any(
            all(feature = "c-codecs", not(target_arch = "wasm32")),
            feature = "webp-encode"
        ))]
        {
            for q in [None, Some(80.0)] {
                let st = SingleBandStyle::default()
                    .colormap(ColormapName::Viridis)
                    .format(OutputFormat::Webp { quality: q });
                let w = encode_single_band_rows_with_scratch::<8, true>(
                    &st,
                    &mut img_buf,
                    &mut row_buf,
                    |py, row| {
                        for px in 0..8 {
                            row[px] = (py * 8 + px) as f32 * 4.0;
                        }
                    },
                );
                assert!(w.len() > 12 && &w[0..4] == b"RIFF" && &w[8..12] == b"WEBP");
            }
        }

        // JPEG SOI/EOI check when a JPEG encoder feature is enabled
        #[cfg(any(
            all(feature = "mozjpeg", not(target_arch = "wasm32")),
            feature = "jpeg-encode"
        ))]
        {
            let st = SingleBandStyle::default()
                .colormap(ColormapName::Viridis)
                .format(OutputFormat::Jpeg { quality: 85 });
            let j = encode_single_band_rows_with_scratch::<8, false>(
                &st,
                &mut img_buf,
                &mut row_buf,
                |py, row| {
                    for px in 0..8 {
                        row[px] = if px == 0 { f32::NAN } else { (py * 8 + px) as f32 * 4.0 };
                    }
                },
            );
            assert!(j.len() > 4 && j[0] == 0xFF && j[1] == 0xD8 && j[j.len() - 2] == 0xFF && j[j.len() - 1] == 0xD9);
        }
    }

    #[test]
    fn render_single_band_all_nodata_returns_empty_tile() {
        let empty_blk = DecodedBand {
            width: 8,
            height: 8,
            data: BandData::F32(AlignedF32Slab::filled(64, f32::NAN)),
            stats: all_nodata_stats(),
        };
        let blocks = [Some(&empty_blk)];
        let src = BandSource::new(8, 8, 8, 8, 0, 0, 1, 1, &blocks);
        assert!(src.all_nodata());

        let plan = sep_plan::<8>(|i| i as f32, |i| i as f32, (0, 7, 0, 7), true);
        for fmt in [OutputFormat::RawF32, OutputFormat::RawRgba, OutputFormat::Png] {
            let style = SingleBandStyle::default().format(fmt);
            let got = render_single_band(&plan, &src, &style);
            let want = empty_tile_bytes(8, fmt, 1);
            assert_eq!(got, want, "all_nodata empty tile mismatch for {fmt:?}");
        }
    }

    #[test]
    fn render_single_band_complex_dispatches_to_amplitude() {
        let mut re = AlignedF32Slab::filled(16, 0.0);
        let mut im = AlignedF32Slab::filled(16, 0.0);
        for i in 0..16 {
            if i % 2 == 0 {
                re.as_mut_slice()[i] = 3.0;
                im.as_mut_slice()[i] = 4.0; // hypot = 5.0
            } else {
                re.as_mut_slice()[i] = 5.0;
                im.as_mut_slice()[i] = 12.0; // hypot = 13.0
            }
        }
        let blk = DecodedBand {
            width: 4,
            height: 4,
            data: BandData::ComplexF32 { re, im },
            stats: clean_stats(5.0, 13.0),
        };
        let blocks = [Some(&blk)];
        let src = BandSource::new(4, 4, 4, 4, 0, 0, 1, 1, &blocks);
        assert!(src.is_complex());

        let plan = sep_plan::<4>(|i| i as f32, |i| i as f32, (0, 3, 0, 3), true);
        let style = SingleBandStyle::default()
            .resample(ResampleMode::Nearest)
            .format(OutputFormat::RawF32);
        let vals = bytes_to_f32s(&render_single_band(&plan, &src, &style));
        for (i, &v) in vals.iter().enumerate() {
            let expected = if i % 2 == 0 { 5.0 } else { 13.0 };
            assert!((v - expected).abs() < 1e-5, "complex amplitude[{i}]: got {v}, want {expected}");
        }
    }

    #[test]
    fn render_single_band_widened_separable_and_non_separable_downsampling() {
        // 32x32 linear gradient downsampled 4x to 8x8 triggers plan_separable_conv_scale -> Some.
        let blk = f32_band(32, 32, true, |c, r| (c as f32) * 2.0 + (r as f32) * 3.0 + 10.0);
        let blocks = [Some(&blk)];
        let src = BandSource::new(32, 32, 32, 32, 0, 0, 1, 1, &blocks);

        let u_fn = |i: usize| 1.5 + (i as f32) * 4.0;
        let v_fn = |i: usize| 1.5 + (i as f32) * 4.0;
        let plan_sep = sep_plan::<8>(u_fn, v_fn, (0, 31, 0, 31), true);
        let plan_exact = exact_plan::<8>(|px, py| (u_fn(px), v_fn(py)), (0, 31, 0, 31), true);

        for mode in [ResampleMode::Bilinear, ResampleMode::Cubic, ResampleMode::Lanczos] {
            assert!(
                plan_separable_conv_scale(&plan_sep, mode).is_some(),
                "expected widened path for {mode:?}"
            );
            let style = SingleBandStyle::default()
                .resample(mode)
                .format(OutputFormat::RawF32);
            let out_sep = bytes_to_f32s(&render_single_band(&plan_sep, &src, &style));
            let out_exact = bytes_to_f32s(&render_single_band(&plan_exact, &src, &style));
            assert_f32_slice_close(&out_sep, &out_exact, 1e-3, &format!("widened_{mode:?}"));
            // Interior pixel (px=3, py=4) => (u=13.5, v=17.5) => linear field = 13.5*2 + 17.5*3 + 10 = 89.5
            assert!(
                (out_sep[4 * 8 + 3] - 89.5).abs() < 0.25,
                "widened_{mode:?} interior value got {}, want ~89.5",
                out_sep[4 * 8 + 3]
            );
        }
    }

    #[test]
    fn render_single_band_unwidened_cubic_and_footprint_resample_modes() {
        // 8x8 source arranged in 2x2 tiles of [10, 20; 30, 40]
        let blk = f32_band(8, 8, true, |c, r| {
            match (c % 2, r % 2) {
                (0, 0) => 10.0,
                (1, 0) => 20.0,
                (0, 1) => 30.0,
                _ => 40.0,
            }
        });
        let blocks = [Some(&blk)];
        let src = BandSource::new(8, 8, 8, 8, 0, 0, 1, 1, &blocks);

        // 2x downsampling into 4x4: each output pixel center (0.5 + 2*i) covers an exact 2x2 block!
        let plan_2x = sep_plan::<4>(
            |i| 0.5 + (i as f32) * 2.0,
            |i| 0.5 + (i as f32) * 2.0,
            (0, 7, 0, 7),
            true,
        );

        for (mode, expected) in [
            (ResampleMode::Average, 25.0f32),
            (ResampleMode::Min, 10.0),
            (ResampleMode::Max, 40.0),
            (ResampleMode::Sum, 100.0),
            (ResampleMode::Med, 25.0),
            (ResampleMode::Rms, ((100.0 + 400.0 + 900.0 + 1600.0) / 4.0f32).sqrt()),
        ] {
            let style = SingleBandStyle::default()
                .resample(mode)
                .format(OutputFormat::RawF32);
            let out = bytes_to_f32s(&render_single_band(&plan_2x, &src, &style));
            for (i, &v) in out.iter().enumerate() {
                assert!(
                    (v - expected).abs() < 1e-4,
                    "{mode:?}[{i}]: got {v}, want {expected}"
                );
            }
        }

        // Unwidened Cubic and Gauss (1:1 scale, constant field => exact constant)
        let const_blk = f32_band(8, 8, true, |_, _| 42.5);
        let const_blocks = [Some(&const_blk)];
        let const_src = BandSource::new(8, 8, 8, 8, 0, 0, 1, 1, &const_blocks);
        let plan_1x = sep_plan::<4>(|i| 2.25 + (i as f32) * 0.5, |i| 2.25 + (i as f32) * 0.5, (2, 4, 2, 4), true);
        for mode in [ResampleMode::Cubic, ResampleMode::CubicSpline, ResampleMode::Gauss] {
            let style = SingleBandStyle::default()
                .resample(mode)
                .format(OutputFormat::RawF32);
            let out = bytes_to_f32s(&render_single_band(&plan_1x, &const_src, &style));
            for (i, &v) in out.iter().enumerate() {
                assert!((v - 42.5).abs() < 1e-4, "{mode:?}[{i}]: got {v}, want 42.5");
            }
        }
    }

    #[test]
    fn render_single_specialized_non_separable_falls_back_to_generic() {
        let blk = f32_band(16, 16, false, |c, r| {
            if c == 5 && r == 5 {
                f32::NAN
            } else {
                (r * 16 + c) as f32
            }
        });
        let blocks = [Some(&blk)];
        let src = BandSource::new(16, 16, 16, 16, 0, 0, 1, 1, &blocks);

        // Mildly rotated Exact2D plan (non-separable)
        let plan = exact_plan::<8>(
            |px, py| (2.0 + px as f32 * 0.9 + py as f32 * 0.15, 2.0 + py as f32 * 0.9 - px as f32 * 0.1),
            (1, 11, 1, 11),
            true,
        );
        let style = SingleBandStyle::default()
            .colormap(ColormapName::Viridis)
            .format(OutputFormat::RawRgba);

        assert_eq!(
            render_single_specialized::<8, false, false>(&plan, &src, &style),
            render_single_generic::<8, false, false>(&plan, &src, &style)
        );
        assert_eq!(
            render_single_specialized::<8, true, false>(&plan, &src, &style),
            render_single_generic::<8, true, false>(&plan, &src, &style)
        );
    }
}
