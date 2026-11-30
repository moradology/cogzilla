//! Monomorphized single-band fused resampling and tile rendering kernels.

use std::cell::RefCell;

use bytes::Bytes;
use cogzilla_codec::BandData;
use cogzilla_proj::CoordPlan;

use crate::colormap::{ColormapLut, nodata_index};
use crate::jpeg_fast::{encode_jpeg_rgb, encode_jpeg_rgba};
use crate::png_fast::{
    encode_filtered_png, encode_indexed_png, filter_sub_ga_row, filter_sub_u8_row,
};
use crate::source::BandSource;
use crate::webp_fast::{encode_webp_rgb, encode_webp_rgba};

use super::{
    AxisTapTable, OutputFormat, ResampleMode, SCRATCH, SingleBandStyle, SingleBlockRef,
    build_plte_nodata, build_plte_opaque, coord_plan_scale, empty_tile_bytes, fast_floor_i32,
    for_each_pixel_in_row, plan_separable_conv_scale, render_eval_fn, render_plane_single,
    rescale_u8, rgb_to_rgba_bytes, safe_rescale_denom, sample_bilinear, sample_cubic,
    sample_general_unwidened, sample_val, widened_plane, widened_plane_separable_into_with_tables,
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
fn apply_nd_scale(v: f32, nd_ov: Option<f32>, sc_off: Option<(f32, f32)>) -> f32 {
    if let Some(nd) = nd_ov
        && v == nd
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
    nd_ov: Option<f32>,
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
                *o = unsafe { *row.get_unchecked(x as usize) } as f32;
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
                if v == nd {
                    *o = f32::NAN;
                } else if !v.is_nan() {
                    *o = v * sc + off;
                }
            }
        }
        (Some(nd), None) => {
            for o in dst.iter_mut() {
                if *o == nd {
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
                        &self.lx[run.start..run.end],
                        &self.fx[run.start..run.end],
                        fy,
                        nd_ov,
                        sc_off,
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

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn bilinear_typed_loop<const CLEAN: bool, T: Copy>(
    row0: &[T],
    row1: &[T],
    lx: &[u32],
    fx: &[f32],
    fy: f32,
    nd_ov: Option<f32>,
    sc_off: Option<(f32, f32)>,
    dst: &mut [f32],
    to_f32: impl Fn(T) -> f32,
) {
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

#[allow(clippy::too_many_arguments)]
#[inline]
fn sample_bilinear_block_run<const CLEAN: bool>(
    data: &BandData,
    row0_off: usize,
    row1_off: usize,
    max_lx: usize,
    lx: &[u32],
    fx: &[f32],
    fy: f32,
    nd_ov: Option<f32>,
    sc_off: Option<(f32, f32)>,
    dst: &mut [f32],
) {
    let span = max_lx + 2;
    match data {
        BandData::F32(slab) => {
            let sl = slab.as_slice();
            bilinear_typed_loop::<CLEAN, f32>(
                &sl[row0_off..row0_off + span],
                &sl[row1_off..row1_off + span],
                lx,
                fx,
                fy,
                nd_ov,
                sc_off,
                dst,
                |v| v,
            );
        }
        BandData::U16 { data, nodata: None } => {
            bilinear_typed_loop::<CLEAN, u16>(
                &data[row0_off..row0_off + span],
                &data[row1_off..row1_off + span],
                lx,
                fx,
                fy,
                nd_ov,
                sc_off,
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
                lx,
                fx,
                fy,
                nd_ov,
                sc_off,
                dst,
                |v| if v == nd { f32::NAN } else { v as f32 },
            );
        }
        BandData::U8 { data, nodata: None } => {
            bilinear_typed_loop::<CLEAN, u8>(
                &data[row0_off..row0_off + span],
                &data[row1_off..row1_off + span],
                lx,
                fx,
                fy,
                nd_ov,
                sc_off,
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
                lx,
                fx,
                fy,
                nd_ov,
                sc_off,
                dst,
                |v| if v == nd { f32::NAN } else { v as f32 },
            );
        }
        BandData::F64(s) => {
            bilinear_typed_loop::<CLEAN, f64>(
                &s[row0_off..row0_off + span],
                &s[row1_off..row1_off + span],
                lx,
                fx,
                fy,
                nd_ov,
                sc_off,
                dst,
                |v| v as f32,
            );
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

/// Encode a single-band tile from a row-producing closure `sample_row(py, &mut row_f32)`.
#[inline]
fn render_single_from_rows<const N: usize, const CLEAN: bool>(
    style: &SingleBandStyle,
    mut sample_row: impl FnMut(usize, &mut [f32; N]),
) -> Bytes {
    let range = safe_rescale_denom(style.rescale_min, style.rescale_max);
    let inv_range = 255.0 / range;
    let min_val = style.rescale_min;

    match style.format {
        OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64 => {
            let mut out = Vec::with_capacity(N * N * 4);
            let mut row_f32 = [0.0f32; N];
            for py in 0..N {
                sample_row(py, &mut row_f32);
                extend_f32_slice_le(&mut out, &row_f32);
            }
            Bytes::from(out)
        }
        OutputFormat::Png => {
            let lut: &ColormapLut = style.colormap.lut();
            let mut row_f32 = [0.0f32; N];
            SCRATCH.with(|cell| {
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
                if CLEAN {
                    for py in 0..N {
                        sample_row(py, &mut row_f32);
                        let row_idx = &mut sc.row_buf[..N];
                        for px in 0..N {
                            row_idx[px] = rescale_u8(row_f32[px], inv_range, min_val);
                        }
                        filter_sub_u8_row(row_idx, &mut sc.img_buf[py * stride..(py + 1) * stride]);
                    }
                    if matches!(style.colormap, crate::colormap::ColormapName::Grayscale) {
                        encode_filtered_png(N as u32, N as u32, 0, &sc.img_buf[..total])
                    } else {
                        let plte = build_plte_opaque(lut);
                        encode_indexed_png(N as u32, N as u32, plte, None, &sc.img_buf[..total])
                    }
                } else if matches!(style.colormap, crate::colormap::ColormapName::Grayscale) {
                    let ga_stride = 1 + N * 2;
                    let ga_total = N * ga_stride;
                    if sc.img_buf.len() < ga_total {
                        sc.img_buf.resize(ga_total, 0);
                    }
                    if sc.row_buf.len() < N * 2 {
                        sc.row_buf.resize(N * 2, 0);
                    }
                    for py in 0..N {
                        sample_row(py, &mut row_f32);
                        let row_ga = &mut sc.row_buf[..N * 2];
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
                        filter_sub_ga_row(
                            row_ga,
                            &mut sc.img_buf[py * ga_stride..(py + 1) * ga_stride],
                        );
                    }
                    encode_filtered_png(N as u32, N as u32, 4, &sc.img_buf[..ga_total])
                } else {
                    let (plte, merged) = build_plte_nodata(lut);
                    for py in 0..N {
                        sample_row(py, &mut row_f32);
                        let row_idx = &mut sc.row_buf[..N];
                        for px in 0..N {
                            let val = row_f32[px];
                            if val.is_nan() {
                                row_idx[px] = 0;
                            } else {
                                row_idx[px] = nodata_index(rescale_u8(val, inv_range, min_val), merged);
                            }
                        }
                        filter_sub_u8_row(row_idx, &mut sc.img_buf[py * stride..(py + 1) * stride]);
                    }
                    encode_indexed_png(
                        N as u32,
                        N as u32,
                        plte,
                        Some(&[0u8]),
                        &sc.img_buf[..total],
                    )
                }
            })
        }
        OutputFormat::Webp { .. } | OutputFormat::Jpeg { .. } | OutputFormat::RawRgba => {
            let lut: &ColormapLut = style.colormap.lut();
            let mut row_f32 = [0.0f32; N];
            SCRATCH.with(|cell| {
                let mut guard = cell.borrow_mut();
                let sc = &mut *guard;
                if CLEAN {
                    let total = N * N * 3;
                    if sc.img_buf.len() < total {
                        sc.img_buf.resize(total, 0);
                    }
                    let buf = &mut sc.img_buf[..total];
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
                    match style.format {
                        OutputFormat::Jpeg { quality } => {
                            encode_jpeg_rgb(N as u32, N as u32, buf, quality)
                        }
                        OutputFormat::Webp { quality } => {
                            encode_webp_rgb(N as u32, N as u32, buf, quality)
                        }
                        OutputFormat::RawRgba => rgb_to_rgba_bytes(buf),
                        _ => unreachable!(),
                    }
                } else {
                    let total = N * N * 4;
                    if sc.img_buf.len() < total {
                        sc.img_buf.resize(total, 0);
                    }
                    let buf = &mut sc.img_buf[..total];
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
                    match style.format {
                        OutputFormat::Jpeg { quality } => {
                            encode_jpeg_rgba(N as u32, N as u32, buf, quality)
                        }
                        OutputFormat::Webp { quality } => {
                            encode_webp_rgba(N as u32, N as u32, buf, quality)
                        }
                        OutputFormat::RawRgba => Bytes::copy_from_slice(buf),
                        _ => unreachable!(),
                    }
                }
            })
        }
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
                        match style.format {
                            OutputFormat::Jpeg { quality } => {
                                encode_jpeg_rgb(N as u32, N as u32, buf, quality)
                            }
                            OutputFormat::Webp { quality } => {
                                encode_webp_rgb(N as u32, N as u32, buf, quality)
                            }
                            OutputFormat::RawRgba => rgb_to_rgba_bytes(buf),
                            _ => unreachable!(),
                        }
                    });
                }
            }
        }

    // Ultra-hot SIMD path: Separable1D + Bilinear + CleanFastPath + Single-Block (F32/U16/U8)!
    if BILINEAR && CLEAN
        && let (CoordPlan::Separable1D { u, v, .. }, Some(blk)) =
            (plan, SingleBlockRef::from_source(src))
        {
            match style.format {
                OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64 => {
                    let mut out = Vec::with_capacity(N * N * 4);
                    let mut row_f32 = [0.0f32; N];
                    for py in 0..N {
                        blk.sample_bilinear_row_f32(u, v[py], &mut row_f32);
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
                        if sc.f32_row.len() < N {
                            sc.f32_row.resize(N, 0.0);
                        }
                        for py in 0..N {
                            blk.sample_bilinear_row_f32(u, v[py], &mut sc.f32_row[..N]);
                            let row_idx = &mut sc.row_buf[..N];
                            for px in 0..N {
                                row_idx[px] = rescale_u8(sc.f32_row[px], inv_range, min_val);
                            }
                            filter_sub_u8_row(
                                row_idx,
                                &mut sc.img_buf[py * stride..(py + 1) * stride],
                            );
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
                        if sc.f32_row.len() < N {
                            sc.f32_row.resize(N, 0.0);
                        }
                        for py in 0..N {
                            blk.sample_bilinear_row_f32(u, v[py], &mut sc.f32_row[..N]);
                            let row_off = py * N * 3;
                            for px in 0..N {
                                let idx = rescale_u8(sc.f32_row[px], inv_range, min_val) as usize;
                                let rgb = unsafe { *lut.rgb.get_unchecked(idx) };
                                let off = row_off + px * 3;
                                sc.img_buf[off] = rgb[0];
                                sc.img_buf[off + 1] = rgb[1];
                                sc.img_buf[off + 2] = rgb[2];
                            }
                        }
                        match style.format {
                            OutputFormat::Jpeg { quality: jq } => {
                                encode_jpeg_rgb(N as u32, N as u32, &sc.img_buf[..total], jq)
                            }
                            OutputFormat::Webp { quality: wq } => {
                                encode_webp_rgb(N as u32, N as u32, &sc.img_buf[..total], wq)
                            }
                            OutputFormat::RawRgba => rgb_to_rgba_bytes(&sc.img_buf[..total]),
                            _ => unreachable!(),
                        }
                    });
                }
            }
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
                        &u[..], &v[..], src, mode, sx, sy, &cols, &rows, &mut plane[..len],
                    );
                    render_plane_single::<N>(&plane[..len], style)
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
