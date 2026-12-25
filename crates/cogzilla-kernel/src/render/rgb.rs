//! Monomorphized 3-band satellite RGB fused resampling and tile rendering kernels.

use std::cell::RefCell;

use bytes::Bytes;
use cogzilla_proj::CoordPlan;
use cogzilla_raster::RescaleSpec;

use crate::png_fast::{
    encode_filtered_png_from_scratch, filter_sub_rgb_row, filter_sub_rgba_row, prepare_png_scratch,
};
use crate::source::BandSource;

use super::{
    AxisTapTable, OutputFormat, PlanScale, ResampleMode, RgbStyle, SCRATCH, SeparableTables,
    coord_plan_scale, empty_tile_bytes, encode_rgba_or_rgb_tail, fast_floor_i32, fill_uv_row,
    for_each_pixel_in_row, nearest_block_index, plan_separable_conv_scale, sample_bilinear,
    sample_bilinear_outlined, sample_cubic, sample_general_unwidened, sample_nearest, sample_val,
    widened_plane, widened_plane_separable_into_with_tables, widened_rgb_separable_stream_clean,
};

thread_local! {
    static RGB_PLANE_SCRATCH: RefCell<[Vec<f32>; 3]> = const {
        RefCell::new([Vec::new(), Vec::new(), Vec::new()])
    };
}

/// Fused 3-band bilinear + rescale for a single-block raw typed slice (`u8`, `u16`, or `f32`).
/// Computes floor/frac and `(p00, p01)` once per pixel across all 3 bands, with portable SIMD
/// (NEON 4-wide / AVX2+FMA 8-wide / WASM `simd128` 4-wide) bilinear + rescale.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(super) fn bilinear_rgb_single_block_row<const N: usize, T: Copy, F>(
    u_row: &[f32; N],
    v_row: &[f32; N],
    r_slice: &[T],
    g_slice: &[T],
    b_slice: &[T],
    base_col: i32,
    base_row: i32,
    stride: usize,
    ramps: [RescaleSpec; 3],
    row_rgb: &mut [u8],
    to_f32: F,
) where
    F: Fn(T) -> f32,
{
    let min_len = r_slice.len().min(g_slice.len()).min(b_slice.len());
    assert!(
        stride >= 2
            && stride <= i32::MAX as usize
            && min_len >= 2 * stride
            && (min_len / stride) <= i32::MAX as usize
            && row_rgb.len() >= N * 3,
        "bilinear_rgb_single_block_row precondition violated (stride={stride}, min_len={min_len}, row_rgb_len={})",
        row_rgb.len()
    );
    let bc = base_col as f32;
    let br = base_row as f32;
    let r_ptr = r_slice.as_ptr();
    let g_ptr = g_slice.as_ptr();
    let b_ptr = b_slice.as_ptr();
    let max_x = (stride as i32 - 2).max(0);
    let max_y = ((min_len / stride) as i32 - 2).max(0);

    let start_px = {
        #[cfg(any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128")
        ))]
        {
            #[cfg(target_arch = "x86_64")]
            let use_simd =
                std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
            #[cfg(not(target_arch = "x86_64"))]
            let use_simd = true;
            if use_simd {
                // SAFETY: `max_x`/`max_y` clamp the 2×2 neighborhood within all 3 slices,
                // `row_rgb.len() >= N * 3`, and AVX2+FMA was checked on x86_64.
                unsafe {
                    bilinear_rgb_single_block_row_simd::<N, T, F>(
                        u_row, v_row, r_ptr, g_ptr, b_ptr, bc, br, stride, max_x, max_y, ramps,
                        row_rgb, &to_f32,
                    )
                }
            } else {
                0
            }
        }
        #[cfg(not(any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        {
            0
        }
    };

    for px in start_px..N {
        let (x0_raw, fx) = fast_floor_i32(u_row[px] - bc);
        let (y0_raw, fy) = fast_floor_i32(v_row[px] - br);
        let x0 = x0_raw.clamp(0, max_x) as usize;
        let y0 = y0_raw.clamp(0, max_y) as usize;
        let p00 = y0 * stride + x0;
        let p01 = p00 + stride;
        let off = px * 3;
        for (ch, ptr) in [r_ptr, g_ptr, b_ptr].into_iter().enumerate() {
            // SAFETY: Both coordinates are clamped for a full quad using the shortest channel length.
            unsafe {
                let v00 = to_f32(*ptr.add(p00));
                let v10 = to_f32(*ptr.add(p00 + 1));
                let v01 = to_f32(*ptr.add(p01));
                let v11 = to_f32(*ptr.add(p01 + 1));
                let top = v00 + (v10 - v00) * fx;
                let bot = v01 + (v11 - v01) * fx;
                let val = top + (bot - top) * fy;
                *row_rgb.get_unchecked_mut(off + ch) = ramps[ch].apply_u8(val);
            }
        }
    }
}

// SAFETY: Caller checks target SIMD (+AVX2/FMA on x86_64) and guarantees `r_ptr`/`g_ptr`/`b_ptr`
// cover `(max_y + 2) * stride` elements with `stride >= 2` and `row_rgb.len() >= N * 3`.
#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[allow(clippy::too_many_arguments)]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
#[cfg_attr(not(target_arch = "x86_64"), inline)]
unsafe fn bilinear_rgb_single_block_row_simd<const N: usize, T: Copy, F: Fn(T) -> f32>(
    u_row: &[f32; N],
    v_row: &[f32; N],
    r_ptr: *const T,
    g_ptr: *const T,
    b_ptr: *const T,
    bc: f32,
    br: f32,
    stride: usize,
    max_x: i32,
    max_y: i32,
    ramps: [RescaleSpec; 3],
    row_rgb: &mut [u8],
    to_f32: &F,
) -> usize {
    use crate::simd_f32::ops;
    // SAFETY: The caller checks SIMD support and all three planes cover the clamped quads. Only full vectors run.
    unsafe {
        let v_bc = ops::splat(bc);
        let v_br = ops::splat(br);

        let mut out_r = [0i32; ops::LANES];
        let mut out_g = [0i32; ops::LANES];
        let mut out_b = [0i32; ops::LANES];
        let mut px = 0usize;
        while px + ops::LANES <= N {
            let u = ops::sub(ops::load(u_row.as_ptr().add(px)), v_bc);
            let v = ops::sub(ops::load(v_row.as_ptr().add(px)), v_br);
            let (xs, fx) = ops::floor_clamp_indices(u, max_x);
            let (ys, fy) = ops::floor_clamp_indices(v, max_y);

            let mut p = [0usize; ops::LANES];
            for k in 0..ops::LANES {
                p[k] = (ys[k] as usize) * stride + (xs[k] as usize);
            }

            macro_rules! eval_band {
                ($ptr:expr, $ch:expr, $out:expr) => {{
                    let mut a00 = [0.0f32; ops::LANES];
                    let mut a10 = [0.0f32; ops::LANES];
                    let mut a01 = [0.0f32; ops::LANES];
                    let mut a11 = [0.0f32; ops::LANES];
                    for k in 0..ops::LANES {
                        let pk = p[k];
                        a00[k] = to_f32(*$ptr.add(pk));
                        a10[k] = to_f32(*$ptr.add(pk + 1));
                        a01[k] = to_f32(*$ptr.add(pk + stride));
                        a11[k] = to_f32(*$ptr.add(pk + stride + 1));
                    }
                    let v00 = ops::load(a00.as_ptr());
                    let v10 = ops::load(a10.as_ptr());
                    let v01 = ops::load(a01.as_ptr());
                    let v11 = ops::load(a11.as_ptr());
                    let top = ops::fma(ops::sub(v10, v00), fx, v00);
                    let bot = ops::fma(ops::sub(v11, v01), fx, v01);
                    let val = ops::fma(ops::sub(bot, top), fy, top);
                    let clamped = crate::simd_f32::rescale(val, ramps[$ch]);
                    ops::store_i32_trunc(&mut $out, clamped);
                }};
            }

            eval_band!(r_ptr, 0, out_r);
            eval_band!(g_ptr, 1, out_g);
            eval_band!(b_ptr, 2, out_b);

            let base = px * 3;
            for k in 0..ops::LANES {
                *row_rgb.get_unchecked_mut(base + k * 3) = out_r[k] as u8;
                *row_rgb.get_unchecked_mut(base + k * 3 + 1) = out_g[k] as u8;
                *row_rgb.get_unchecked_mut(base + k * 3 + 2) = out_b[k] as u8;
            }
            px += ops::LANES;
        }
        px
    }
}

/// Fused clean RGB nearest-neighbor scanline sampler (TiTiler default resampling):
/// - Fast path 0: shared interleaved `RgbU8` slab (single 3-byte load per pixel, direct copy on identity).
/// - Fast path 1: single-block `U8`, `U16`, or `F32` (zero block-table lookups per pixel).
/// - Fast path 2: multi-block aligned grid (computes `(x, y)` and block index once per pixel instead of 3×).
/// - Fallback: per-band `sample_nearest::<true>` for heterogeneous grids.
#[inline(always)]
fn is_identity_rgb(ramps: [RescaleSpec; 3]) -> bool {
    ramps == [RescaleSpec::new(0.0, 255.0); 3]
}

#[derive(Clone, Copy)]
struct SingleBlockGeom {
    bc: i32,
    br: i32,
    stride: usize,
    max_x: i32,
    max_y: i32,
}

#[inline(always)]
fn match_single_block_rgb_interleaved<'a>(
    srcs: &[BandSource<'a>; 3],
) -> Option<(&'a [u8], SingleBlockGeom)> {
    let (Some((rgb0, 0, bc, br, st)), Some((rgb1, 1, _, _, _)), Some((rgb2, 2, _, _, _))) = (
        srcs[0].single_block_rgb_u8(),
        srcs[1].single_block_rgb_u8(),
        srcs[2].single_block_rgb_u8(),
    ) else {
        return None;
    };
    if std::ptr::eq(rgb0.as_ptr(), rgb1.as_ptr())
        && std::ptr::eq(rgb0.as_ptr(), rgb2.as_ptr())
        && srcs[0].same_grid_as(&srcs[1])
        && srcs[0].same_grid_as(&srcs[2])
    {
        let stride = st * 3;
        let max_x = (st as i32 - 1).max(0);
        let max_y = ((rgb0.len() / stride) as i32 - 1).max(0);
        Some((
            rgb0,
            SingleBlockGeom {
                bc,
                br,
                stride,
                max_x,
                max_y,
            },
        ))
    } else {
        None
    }
}

#[inline(always)]
fn match_single_block_rgb_planar<'a, T>(
    srcs: &[BandSource<'a>; 3],
    get: impl Fn(&BandSource<'a>) -> Option<(&'a [T], i32, i32, usize)>,
) -> Option<([&'a [T]; 3], SingleBlockGeom)> {
    let (Some((r, bc, br, stride)), Some((g, bc1, br1, st1)), Some((b, bc2, br2, st2))) =
        (get(&srcs[0]), get(&srcs[1]), get(&srcs[2]))
    else {
        return None;
    };
    if bc == bc1 && br == br1 && stride == st1 && bc == bc2 && br == br2 && stride == st2 {
        let min_len = r.len().min(g.len()).min(b.len());
        let max_x = (stride as i32 - 1).max(0);
        let max_y = ((min_len / stride) as i32 - 1).max(0);
        Some((
            [r, g, b],
            SingleBlockGeom {
                bc,
                br,
                stride,
                max_x,
                max_y,
            },
        ))
    } else {
        None
    }
}

#[inline(always)]
fn sample_planar_nearest_2d_rescaled<const N: usize, T: Copy>(
    plan: &CoordPlan<N>,
    py: usize,
    (planes, geom): ([&[T]; 3], SingleBlockGeom),
    ramps: [RescaleSpec; 3],
    row_rgb: &mut [u8],
    to_f32: impl Fn(T) -> f32,
) {
    let [r, g, b] = planes;
    let mut u_row = [0.0f32; N];
    let mut v_row = [0.0f32; N];
    fill_uv_row(plan, py, &mut u_row, &mut v_row);
    for px in 0..N {
        let x = nearest_block_index(u_row[px], geom.bc, geom.max_x);
        let y = nearest_block_index(v_row[px], geom.br, geom.max_y);
        let o = y * geom.stride + x;
        let d = px * 3;
        row_rgb[d] = ramps[0].apply_u8(to_f32(r[o]));
        row_rgb[d + 1] = ramps[1].apply_u8(to_f32(g[o]));
        row_rgb[d + 2] = ramps[2].apply_u8(to_f32(b[o]));
    }
}

#[inline(always)]
fn sample_planar_nearest_1d_rescaled<const N: usize, T: Copy>(
    planes: [&[T]; 3],
    y_off: usize,
    x_idx: &[usize; N],
    ramps: [RescaleSpec; 3],
    row_rgb: &mut [u8],
    to_f32: impl Fn(T) -> f32,
) {
    let rr = &planes[0][y_off..];
    let rg = &planes[1][y_off..];
    let rb = &planes[2][y_off..];
    for px in 0..N {
        let x = x_idx[px];
        let d = px * 3;
        row_rgb[d] = ramps[0].apply_u8(to_f32(rr[x]));
        row_rgb[d + 1] = ramps[1].apply_u8(to_f32(rg[x]));
        row_rgb[d + 2] = ramps[2].apply_u8(to_f32(rb[x]));
    }
}

pub(super) fn sample_rgb_nearest_row_clean<const N: usize>(
    plan: &CoordPlan<N>,
    py: usize,
    srcs: &[BandSource<'_>; 3],
    ramps: [RescaleSpec; 3],
    row_rgb: &mut [u8],
) {
    let identity = is_identity_rgb(ramps);

    // Fast path 0: all 3 bands share ONE interleaved RGB8 slab (Sentinel-2 TCI, NAIP, JPEG/WebP RGB).
    if let Some((rgb0, g)) = match_single_block_rgb_interleaved(srcs) {
        let mut u_row = [0.0f32; N];
        let mut v_row = [0.0f32; N];
        fill_uv_row(plan, py, &mut u_row, &mut v_row);
        if identity {
            for px in 0..N {
                let x = nearest_block_index(u_row[px], g.bc, g.max_x);
                let y = nearest_block_index(v_row[px], g.br, g.max_y);
                let o = y * g.stride + x * 3;
                let d = px * 3;
                row_rgb[d] = rgb0[o];
                row_rgb[d + 1] = rgb0[o + 1];
                row_rgb[d + 2] = rgb0[o + 2];
            }
        } else {
            for px in 0..N {
                let x = nearest_block_index(u_row[px], g.bc, g.max_x);
                let y = nearest_block_index(v_row[px], g.br, g.max_y);
                let o = y * g.stride + x * 3;
                let d = px * 3;
                row_rgb[d] = ramps[0].apply_u8(rgb0[o] as f32);
                row_rgb[d + 1] = ramps[1].apply_u8(rgb0[o + 1] as f32);
                row_rgb[d + 2] = ramps[2].apply_u8(rgb0[o + 2] as f32);
            }
        }
        return;
    }

    // Fast path 1a: single-block planar U8 across all 3 bands.
    if let Some((planes, geom)) = match_single_block_rgb_planar(srcs, BandSource::single_block_u8) {
        if identity {
            let [r, g, b] = planes;
            let mut u_row = [0.0f32; N];
            let mut v_row = [0.0f32; N];
            fill_uv_row(plan, py, &mut u_row, &mut v_row);
            for px in 0..N {
                let x = nearest_block_index(u_row[px], geom.bc, geom.max_x);
                let y = nearest_block_index(v_row[px], geom.br, geom.max_y);
                let o = y * geom.stride + x;
                let d = px * 3;
                row_rgb[d] = r[o];
                row_rgb[d + 1] = g[o];
                row_rgb[d + 2] = b[o];
            }
        } else {
            sample_planar_nearest_2d_rescaled(plan, py, (planes, geom), ramps, row_rgb, f32::from);
        }
        return;
    }

    // Fast path 1b: single-block planar U16 across all 3 bands (Sentinel-2 / Landsat).
    if let Some(m) = match_single_block_rgb_planar(srcs, BandSource::single_block_u16) {
        sample_planar_nearest_2d_rescaled(plan, py, m, ramps, row_rgb, f32::from);
        return;
    }

    // Fast path 1c: single-block planar F32 across all 3 bands.
    if let Some(m) = match_single_block_rgb_planar(srcs, BandSource::single_block_flat) {
        sample_planar_nearest_2d_rescaled(plan, py, m, ramps, row_rgb, |v| v);
        return;
    }

    // Fast path 2: multi-block aligned grid across all 3 bands.
    if srcs[0].same_grid_as(&srcs[1]) && srcs[0].same_grid_as(&srcs[2]) {
        let s0 = &srcs[0];
        let s1 = &srcs[1];
        let s2 = &srcs[2];
        for_each_pixel_in_row(plan, py, |px, u, v| {
            let (x, y) = s0.clean_nearest(u, v);
            let (r, g, b) = if let Some((bidx, pidx)) = s0.pixel_loc(x, y) {
                // SAFETY: Same-grid sources share bidx. The dimension tests make pidx valid for all three bands.
                unsafe {
                    if let (Some(b0), Some(b1), Some(b2)) = (
                        *s0.blocks().get_unchecked(bidx),
                        *s1.blocks().get_unchecked(bidx),
                        *s2.blocks().get_unchecked(bidx),
                    ) && b1.width == b0.width
                        && b1.height == b0.height
                        && b2.width == b0.width
                        && b2.height == b0.height
                    {
                        (
                            s0.scale_interpolated(b0.data.get_f32_unchecked(pidx)),
                            s1.scale_interpolated(b1.data.get_f32_unchecked(pidx)),
                            s2.scale_interpolated(b2.data.get_f32_unchecked(pidx)),
                        )
                    } else {
                        (
                            s0.sample_inbounds(x, y),
                            s1.sample_inbounds(x, y),
                            s2.sample_inbounds(x, y),
                        )
                    }
                }
            } else {
                (
                    s0.sample_inbounds(x, y),
                    s1.sample_inbounds(x, y),
                    s2.sample_inbounds(x, y),
                )
            };
            let d = px * 3;
            row_rgb[d] = ramps[0].apply_u8(r);
            row_rgb[d + 1] = ramps[1].apply_u8(g);
            row_rgb[d + 2] = ramps[2].apply_u8(b);
        });
        return;
    }

    // Fallback: heterogeneous grids across bands.
    for_each_pixel_in_row(plan, py, |px, u, v| {
        let r = sample_nearest::<true>(&srcs[0], u, v);
        let g = sample_nearest::<true>(&srcs[1], u, v);
        let b = sample_nearest::<true>(&srcs[2], u, v);
        let d = px * 3;
        row_rgb[d] = ramps[0].apply_u8(r);
        row_rgb[d + 1] = ramps[1].apply_u8(g);
        row_rgb[d + 2] = ramps[2].apply_u8(b);
    });
}

/// ARM NEON 4-wide bilinear row sampler for interleaved `RgbU8Channel` on `Separable1D`
/// (hoisted `y0`/`fy` once per scanline, 1 cache-line load per sample pair).
/// Portable SIMD bilinear row sampler for interleaved `RgbU8Channel` on `Separable1D`
/// (hoisted `y0`/`fy` once per scanline) across NEON, AVX2+FMA, and WASM `simd128`.
// SAFETY: Caller checks target SIMD (+AVX2/FMA on x86_64) and guarantees `r0_ptr`/`r1_ptr` have
// `>= (max_x + 2) * 3` bytes and `row_rgb.len() >= N * 3`.
#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[allow(clippy::too_many_arguments)]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
#[cfg_attr(not(target_arch = "x86_64"), inline)]
unsafe fn bilinear_row_rgb_u8_separable_simd<const N: usize>(
    u_coords: &[f32; N],
    bc: f32,
    r0_ptr: *const u8,
    r1_ptr: *const u8,
    max_x: i32,
    fy: f32,
    ramps: [RescaleSpec; 3],
    identity: bool,
    row_rgb: &mut [u8],
) {
    use crate::simd_f32::ops;
    // SAFETY: The caller supplies two complete RGB rows, N output triplets and a supported SIMD backend.
    unsafe {
        let v_bc = ops::splat(bc);
        let v_fy = ops::splat(fy);
        let v_half = ops::splat(0.5);

        let mut out_r = [0i32; ops::LANES];
        let mut out_g = [0i32; ops::LANES];
        let mut out_b = [0i32; ops::LANES];
        let mut px = 0usize;
        while px + ops::LANES <= N {
            let u = ops::sub(ops::load(u_coords.as_ptr().add(px)), v_bc);
            let (xs, fx) = ops::floor_clamp_indices(u, max_x);
            let mut os = [0usize; ops::LANES];
            for k in 0..ops::LANES {
                os[k] = (xs[k] as usize) * 3;
            }

            macro_rules! eval_ch {
                ($ch:expr, $out:expr) => {{
                    let mut a00 = [0.0f32; ops::LANES];
                    let mut a10 = [0.0f32; ops::LANES];
                    let mut a01 = [0.0f32; ops::LANES];
                    let mut a11 = [0.0f32; ops::LANES];
                    for k in 0..ops::LANES {
                        let o = os[k];
                        a00[k] = *r0_ptr.add(o + $ch) as f32;
                        a10[k] = *r0_ptr.add(o + 3 + $ch) as f32;
                        a01[k] = *r1_ptr.add(o + $ch) as f32;
                        a11[k] = *r1_ptr.add(o + 3 + $ch) as f32;
                    }
                    let v00 = ops::load(a00.as_ptr());
                    let v10 = ops::load(a10.as_ptr());
                    let v01 = ops::load(a01.as_ptr());
                    let v11 = ops::load(a11.as_ptr());
                    let top = ops::fma(ops::sub(v10, v00), fx, v00);
                    let bot = ops::fma(ops::sub(v11, v01), fx, v01);
                    let val = ops::fma(ops::sub(bot, top), v_fy, top);
                    let rounded = if identity {
                        ops::add(val, v_half)
                    } else {
                        crate::simd_f32::rescale(val, ramps[$ch])
                    };
                    ops::store_i32_trunc(&mut $out, rounded);
                }};
            }

            eval_ch!(0, out_r);
            eval_ch!(1, out_g);
            eval_ch!(2, out_b);

            let base = px * 3;
            for k in 0..ops::LANES {
                *row_rgb.get_unchecked_mut(base + k * 3) = out_r[k] as u8;
                *row_rgb.get_unchecked_mut(base + k * 3 + 1) = out_g[k] as u8;
                *row_rgb.get_unchecked_mut(base + k * 3 + 2) = out_b[k] as u8;
            }
            px += ops::LANES;
        }
        while px < N {
            let (x0_raw, fx) = fast_floor_i32(u_coords[px] - bc);
            let o = (x0_raw.clamp(0, max_x) as usize) * 3;
            let off = px * 3;
            for ch in 0..3 {
                let v00 = *r0_ptr.add(o + ch) as f32;
                let v10 = *r0_ptr.add(o + 3 + ch) as f32;
                let v01 = *r1_ptr.add(o + ch) as f32;
                let v11 = *r1_ptr.add(o + 3 + ch) as f32;
                let top = v00 + (v10 - v00) * fx;
                let bot = v01 + (v11 - v01) * fx;
                let val = top + (bot - top) * fy;
                *row_rgb.get_unchecked_mut(off + ch) = if identity {
                    (val + 0.5) as u8
                } else {
                    ramps[ch].apply_u8(val)
                };
            }
            px += 1;
        }
    }
}

/// Fused clean RGB bilinear scanline sampler:
/// - Fast path 0: shared interleaved `RgbU8` slab (NEON/AVX2 on `Separable1D`, 1 cache-line stream).
/// - Fast path 1: single-block `U8`, `U16`, or `F32` (NEON 4-wide / AVX2 8-wide, zero block lookups).
/// - Fast path 2: multi-block aligned grid (computes floor/frac + `(bidx, p00, p01)` once per pixel instead of 3×).
/// - Fallback: per-band sampling for heterogeneous grids.
pub(super) fn sample_rgb_bilinear_row_clean<const N: usize>(
    plan: &CoordPlan<N>,
    py: usize,
    srcs: &[BandSource<'_>; 3],
    ramps: [RescaleSpec; 3],
    row_rgb: &mut [u8],
) {
    // Fast path 0: all 3 bands share ONE interleaved RGB8 slab (Sentinel-2 TCI, NAIP, JPEG/WebP RGB)
    // -> 6 contiguous bytes per row pair (1 cache line instead of 3 separate streams!)
    if let (Some((rgb0, 0, bc, br, st)), Some((rgb1, 1, _, _, _)), Some((rgb2, 2, _, _, _))) = (
        srcs[0].single_block_rgb_u8(),
        srcs[1].single_block_rgb_u8(),
        srcs[2].single_block_rgb_u8(),
    ) && std::ptr::eq(rgb0.as_ptr(), rgb1.as_ptr())
        && std::ptr::eq(rgb0.as_ptr(), rgb2.as_ptr())
        && srcs[0].same_grid_as(&srcs[1])
        && srcs[0].same_grid_as(&srcs[2])
        && st >= 2
        && row_rgb.len() >= N * 3
        && st
            .checked_mul(6)
            .is_some_and(|min_bytes| rgb0.len() >= min_bytes)
    {
        let bc_f = bc as f32;
        let br_f = br as f32;
        let ptr = rgb0.as_ptr();
        let stride3 = st * 3;
        let identity = is_identity_rgb(ramps);
        let max_x = (st as i32 - 2).max(0);
        let max_y = ((rgb0.len() / stride3) as i32 - 2).max(0);
        if let CoordPlan::Separable1D { u, v, .. } = plan
            && row_rgb.len() >= N * 3
            && rgb0.len() >= (max_y as usize + 2) * stride3
        {
            let (y0_raw, fy) = fast_floor_i32(v[py] - br_f);
            let y0 = y0_raw.clamp(0, max_y) as usize;
            // SAFETY: y0 is clamped below the last complete row.
            let r0_ptr = unsafe { ptr.add(y0 * stride3) };
            // SAFETY: The length check covers max_y + 2 rows and y0 <= max_y.
            let r1_ptr = unsafe { ptr.add((y0 + 1) * stride3) };
            #[cfg(any(
                target_arch = "aarch64",
                target_arch = "x86_64",
                all(target_arch = "wasm32", target_feature = "simd128")
            ))]
            {
                #[cfg(target_arch = "x86_64")]
                let use_simd =
                    std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
                #[cfg(not(target_arch = "x86_64"))]
                let use_simd = true;
                if use_simd {
                    // SAFETY: The feature check passed and both rows cover max_x + 2 pixels with space for N output triplets.
                    unsafe {
                        bilinear_row_rgb_u8_separable_simd::<N>(
                            u, bc_f, r0_ptr, r1_ptr, max_x, fy, ramps, identity, row_rgb,
                        );
                    }
                    return;
                }
            }
            #[cfg(not(any(
                target_arch = "aarch64",
                all(target_arch = "wasm32", target_feature = "simd128")
            )))]
            {
                for px in 0..N {
                    let (x0_raw, fx) = fast_floor_i32(u[px] - bc_f);
                    let o = (x0_raw.clamp(0, max_x) as usize) * 3;
                    let off = px * 3;
                    // SAFETY: The clamped column leaves two triplets in each row and px < N.
                    unsafe {
                        for ch in 0..3 {
                            let v00 = *r0_ptr.add(o + ch) as f32;
                            let v10 = *r0_ptr.add(o + 3 + ch) as f32;
                            let v01 = *r1_ptr.add(o + ch) as f32;
                            let v11 = *r1_ptr.add(o + 3 + ch) as f32;
                            let top = v00 + (v10 - v00) * fx;
                            let bot = v01 + (v11 - v01) * fx;
                            let val = top + (bot - top) * fy;
                            *row_rgb.get_unchecked_mut(off + ch) = if identity {
                                (val + 0.5) as u8
                            } else {
                                ramps[ch].apply_u8(val)
                            };
                        }
                    }
                }
                return;
            }
        }
        let mut u_row = [0.0f32; N];
        let mut v_row = [0.0f32; N];
        fill_uv_row(plan, py, &mut u_row, &mut v_row);
        for px in 0..N {
            let (x0_raw, fx) = fast_floor_i32(u_row[px] - bc_f);
            let (y0_raw, fy) = fast_floor_i32(v_row[px] - br_f);
            let x0 = x0_raw.clamp(0, max_x) as usize;
            let y0 = y0_raw.clamp(0, max_y) as usize;
            let p00 = y0 * stride3 + x0 * 3;
            let p01 = p00 + stride3;
            let w00 = (1.0 - fx) * (1.0 - fy);
            let w10 = fx * (1.0 - fy);
            let w01 = (1.0 - fx) * fy;
            let w11 = fx * fy;
            // SAFETY: The clamped coordinates leave a full 2x2 neighborhood of RGB triplets.
            unsafe {
                let r = (*ptr.add(p00) as f32) * w00
                    + (*ptr.add(p00 + 3) as f32) * w10
                    + (*ptr.add(p01) as f32) * w01
                    + (*ptr.add(p01 + 3) as f32) * w11;
                let g = (*ptr.add(p00 + 1) as f32) * w00
                    + (*ptr.add(p00 + 4) as f32) * w10
                    + (*ptr.add(p01 + 1) as f32) * w01
                    + (*ptr.add(p01 + 4) as f32) * w11;
                let b = (*ptr.add(p00 + 2) as f32) * w00
                    + (*ptr.add(p00 + 5) as f32) * w10
                    + (*ptr.add(p01 + 2) as f32) * w01
                    + (*ptr.add(p01 + 5) as f32) * w11;
                let off = px * 3;
                if identity {
                    *row_rgb.get_unchecked_mut(off) = (r + 0.5) as u8;
                    *row_rgb.get_unchecked_mut(off + 1) = (g + 0.5) as u8;
                    *row_rgb.get_unchecked_mut(off + 2) = (b + 0.5) as u8;
                } else {
                    *row_rgb.get_unchecked_mut(off) = ramps[0].apply_u8(r);
                    *row_rgb.get_unchecked_mut(off + 1) = ramps[1].apply_u8(g);
                    *row_rgb.get_unchecked_mut(off + 2) = ramps[2].apply_u8(b);
                }
            }
        }
        return;
    }

    // Fast path 1: all 3 bands live in a single clean block with matching native storage
    macro_rules! single_block_row {
        ($view:ident, $to_f32:expr) => {
            if let (Some((r, bc, br, st)), Some((g, _, _, _)), Some((b, _, _, _))) =
                (srcs[0].$view(), srcs[1].$view(), srcs[2].$view())
                && srcs[0].same_grid_as(&srcs[1])
                && srcs[0].same_grid_as(&srcs[2])
            {
                let mut u_row = [0.0f32; N];
                let mut v_row = [0.0f32; N];
                fill_uv_row(plan, py, &mut u_row, &mut v_row);
                bilinear_rgb_single_block_row(
                    &u_row, &v_row, r, g, b, bc, br, st, ramps, row_rgb, $to_f32,
                );
                return;
            }
        };
    }
    single_block_row!(single_block_u8, |v| v as f32);
    single_block_row!(single_block_u16, |v| v as f32);
    single_block_row!(single_block_flat, |v| v);

    // Fast path 2: multi-block aligned grid — compute floor/frac + (bidx, p00, p01) ONCE per pixel
    if srcs[0].same_grid_as(&srcs[1]) && srcs[0].same_grid_as(&srcs[2]) {
        let s0 = &srcs[0];
        let s1 = &srcs[1];
        let s2 = &srcs[2];
        #[inline(always)]
        fn eval_band_at(
            blk: &cogzilla_codec::DecodedBand,
            p00: usize,
            p01: usize,
            fx: f32,
            fy: f32,
        ) -> f32 {
            let (v00, v10, v01, v11) = match &blk.data {
                cogzilla_codec::BandData::F32(s) => {
                    let sl = s.as_slice();
                    // SAFETY: interior_quad_loc and matching validated band dimensions cover both rows through p01 + 1.
                    unsafe {
                        (
                            *sl.get_unchecked(p00),
                            *sl.get_unchecked(p00 + 1),
                            *sl.get_unchecked(p01),
                            *sl.get_unchecked(p01 + 1),
                        )
                    }
                }
                // SAFETY: interior_quad_loc and matching validated band dimensions cover both rows through p01 + 1.
                cogzilla_codec::BandData::F64(s) => unsafe {
                    (
                        *s.get_unchecked(p00) as f32,
                        *s.get_unchecked(p00 + 1) as f32,
                        *s.get_unchecked(p01) as f32,
                        *s.get_unchecked(p01 + 1) as f32,
                    )
                },
                // SAFETY: interior_quad_loc and matching validated band dimensions cover both rows through p01 + 1.
                cogzilla_codec::BandData::I64 { .. } | cogzilla_codec::BandData::U64 { .. } => unsafe {
                    (
                        blk.data.get_f32_unchecked(p00),
                        blk.data.get_f32_unchecked(p00 + 1),
                        blk.data.get_f32_unchecked(p01),
                        blk.data.get_f32_unchecked(p01 + 1),
                    )
                },
                // SAFETY: interior_quad_loc and matching validated band dimensions cover both rows through p01 + 1.
                cogzilla_codec::BandData::U16 { data, .. } => unsafe {
                    (
                        *data.get_unchecked(p00) as f32,
                        *data.get_unchecked(p00 + 1) as f32,
                        *data.get_unchecked(p01) as f32,
                        *data.get_unchecked(p01 + 1) as f32,
                    )
                },
                // SAFETY: interior_quad_loc and matching validated band dimensions cover both rows through p01 + 1.
                cogzilla_codec::BandData::U8 { data, .. } => unsafe {
                    (
                        *data.get_unchecked(p00) as f32,
                        *data.get_unchecked(p00 + 1) as f32,
                        *data.get_unchecked(p01) as f32,
                        *data.get_unchecked(p01 + 1) as f32,
                    )
                },
                // SAFETY: The validated channel is below three and the quad fits both rows of triplets.
                cogzilla_codec::BandData::RgbU8Channel { rgb, channel, .. } => unsafe {
                    let ch = *channel as usize;
                    (
                        *rgb.get_unchecked(p00 * 3 + ch) as f32,
                        *rgb.get_unchecked((p00 + 1) * 3 + ch) as f32,
                        *rgb.get_unchecked(p01 * 3 + ch) as f32,
                        *rgb.get_unchecked((p01 + 1) * 3 + ch) as f32,
                    )
                },
                cogzilla_codec::BandData::ComplexF32 { .. }
                // SAFETY: interior_quad_loc and matching validated band dimensions cover both rows through p01 + 1.
                | cogzilla_codec::BandData::ComplexF64 { .. } => unsafe {
                    (
                        blk.data.get_f32_unchecked(p00),
                        blk.data.get_f32_unchecked(p00 + 1),
                        blk.data.get_f32_unchecked(p01),
                        blk.data.get_f32_unchecked(p01 + 1),
                    )
                },
            };
            let top = v00 + (v10 - v00) * fx;
            let bot = v01 + (v11 - v01) * fx;
            top + (bot - top) * fy
        }

        for_each_pixel_in_row(plan, py, |px, u, v| {
            let ((x0, fx), (y0, fy)) = s0.clean_floor(u, v);
            let (r, g, b) =
                if let Some((bidx, p00, p01)) = s0.interior_quad_loc(x0 as u32, y0 as u32) {
                    // SAFETY: All three grids share the block index. Equal dimensions preserve the interior quad.
                    unsafe {
                        if let (Some(b0), Some(b1), Some(b2)) = (
                            *s0.blocks().get_unchecked(bidx),
                            *s1.blocks().get_unchecked(bidx),
                            *s2.blocks().get_unchecked(bidx),
                        ) && b1.width == b0.width
                            && b1.height == b0.height
                            && b2.width == b0.width
                            && b2.height == b0.height
                        {
                            (
                                s0.scale_interpolated(eval_band_at(b0, p00, p01, fx, fy)),
                                s1.scale_interpolated(eval_band_at(b1, p00, p01, fx, fy)),
                                s2.scale_interpolated(eval_band_at(b2, p00, p01, fx, fy)),
                            )
                        } else {
                            (
                                sample_bilinear_outlined::<true>(s0, u, v),
                                sample_bilinear_outlined::<true>(s1, u, v),
                                sample_bilinear_outlined::<true>(s2, u, v),
                            )
                        }
                    }
                } else {
                    (
                        sample_bilinear_outlined::<true>(s0, u, v),
                        sample_bilinear_outlined::<true>(s1, u, v),
                        sample_bilinear_outlined::<true>(s2, u, v),
                    )
                };
            let off = px * 3;
            row_rgb[off] = ramps[0].apply_u8(r);
            row_rgb[off + 1] = ramps[1].apply_u8(g);
            row_rgb[off + 2] = ramps[2].apply_u8(b);
        });
        return;
    }

    // Fallback for heterogeneous band grids
    for_each_pixel_in_row(plan, py, |px, u, v| {
        let r = sample_bilinear_outlined::<true>(&srcs[0], u, v);
        let g = sample_bilinear_outlined::<true>(&srcs[1], u, v);
        let b = sample_bilinear_outlined::<true>(&srcs[2], u, v);
        let off = px * 3;
        row_rgb[off] = ramps[0].apply_u8(r);
        row_rgb[off + 1] = ramps[1].apply_u8(g);
        row_rgb[off + 2] = ramps[2].apply_u8(b);
    });
}

/// Pre-resolved single-block `Separable1D` Nearest plan hoisted outside `for py in 0..N`
/// in `render_rgb_specialized`, eliminating `N` redundant mode dispatches, `u_row`/`v_row` copies,
/// and `N²` `fast_floor_i32` X-index computations.
pub(super) enum CleanRgbNearestPlan<'a, const N: usize> {
    InterleavedRgbU8 {
        rgb: &'a [u8],
        v: &'a [f32; N],
        br: i32,
        stride3: usize,
        max_y: i32,
        x_off3: [usize; N],
        identity: bool,
    },
    Planar {
        planes: PlanarRgbSlices<'a>,
        v: &'a [f32; N],
        br: i32,
        st: usize,
        max_y: i32,
        x_idx: [usize; N],
    },
    Generic,
}

pub(super) enum PlanarRgbSlices<'a> {
    U8 {
        planes: [&'a [u8]; 3],
        identity: bool,
    },
    U16([&'a [u16]; 3]),
    F32([&'a [f32]; 3]),
}

impl<'a, const N: usize> CleanRgbNearestPlan<'a, N> {
    fn build_planar(
        planes: PlanarRgbSlices<'a>,
        u: &[f32; N],
        v: &'a [f32; N],
        geom: SingleBlockGeom,
    ) -> Self {
        let mut x_idx = [0usize; N];
        for px in 0..N {
            x_idx[px] = nearest_block_index(u[px], geom.bc, geom.max_x);
        }
        Self::Planar {
            planes,
            v,
            br: geom.br,
            st: geom.stride,
            max_y: geom.max_y,
            x_idx,
        }
    }

    pub(super) fn build(
        plan: &'a CoordPlan<N>,
        srcs: &[BandSource<'a>; 3],
        ramps: [RescaleSpec; 3],
    ) -> Self {
        let CoordPlan::Separable1D { u, v, .. } = plan else {
            return Self::Generic;
        };
        let identity = is_identity_rgb(ramps);

        if let Some((rgb, g)) = match_single_block_rgb_interleaved(srcs) {
            let mut x_off3 = [0usize; N];
            for px in 0..N {
                x_off3[px] = nearest_block_index(u[px], g.bc, g.max_x) * 3;
            }
            return Self::InterleavedRgbU8 {
                rgb,
                v,
                br: g.br,
                stride3: g.stride,
                max_y: g.max_y,
                x_off3,
                identity,
            };
        }
        if let Some((planes, geom)) =
            match_single_block_rgb_planar(srcs, BandSource::single_block_u8)
        {
            return Self::build_planar(PlanarRgbSlices::U8 { planes, identity }, u, v, geom);
        }
        if let Some((planes, geom)) =
            match_single_block_rgb_planar(srcs, BandSource::single_block_u16)
        {
            return Self::build_planar(PlanarRgbSlices::U16(planes), u, v, geom);
        }
        if let Some((planes, geom)) =
            match_single_block_rgb_planar(srcs, BandSource::single_block_flat)
        {
            return Self::build_planar(PlanarRgbSlices::F32(planes), u, v, geom);
        }
        Self::Generic
    }

    #[inline(always)]
    pub(super) fn sample_row(
        &self,
        plan: &CoordPlan<N>,
        py: usize,
        srcs: &[BandSource<'_>; 3],
        ramps: [RescaleSpec; 3],
        row_rgb: &mut [u8],
    ) {
        match self {
            Self::InterleavedRgbU8 {
                rgb,
                v,
                br,
                stride3,
                max_y,
                x_off3,
                identity,
            } => {
                let y = nearest_block_index(v[py], *br, *max_y);
                let y_off = y * *stride3;
                let row_src = &rgb[y_off..];
                if *identity {
                    for px in 0..N {
                        let o = x_off3[px];
                        let d = px * 3;
                        row_rgb[d] = row_src[o];
                        row_rgb[d + 1] = row_src[o + 1];
                        row_rgb[d + 2] = row_src[o + 2];
                    }
                } else {
                    for px in 0..N {
                        let o = x_off3[px];
                        let d = px * 3;
                        row_rgb[d] = ramps[0].apply_u8(row_src[o] as f32);
                        row_rgb[d + 1] = ramps[1].apply_u8(row_src[o + 1] as f32);
                        row_rgb[d + 2] = ramps[2].apply_u8(row_src[o + 2] as f32);
                    }
                }
            }
            Self::Planar {
                planes,
                v,
                br,
                st,
                max_y,
                x_idx,
            } => {
                let y = nearest_block_index(v[py], *br, *max_y);
                let y_off = y * *st;
                match planes {
                    PlanarRgbSlices::U8 {
                        planes,
                        identity: true,
                    } => {
                        let rr = &planes[0][y_off..];
                        let rg = &planes[1][y_off..];
                        let rb = &planes[2][y_off..];
                        for px in 0..N {
                            let x = x_idx[px];
                            let d = px * 3;
                            row_rgb[d] = rr[x];
                            row_rgb[d + 1] = rg[x];
                            row_rgb[d + 2] = rb[x];
                        }
                    }
                    PlanarRgbSlices::U8 {
                        planes,
                        identity: false,
                    } => {
                        sample_planar_nearest_1d_rescaled(
                            *planes,
                            y_off,
                            x_idx,
                            ramps,
                            row_rgb,
                            f32::from,
                        );
                    }
                    PlanarRgbSlices::U16(planes) => {
                        sample_planar_nearest_1d_rescaled(
                            *planes,
                            y_off,
                            x_idx,
                            ramps,
                            row_rgb,
                            f32::from,
                        );
                    }
                    PlanarRgbSlices::F32(planes) => {
                        sample_planar_nearest_1d_rescaled(
                            *planes,
                            y_off,
                            x_idx,
                            ramps,
                            row_rgb,
                            |x| x,
                        );
                    }
                }
            }
            Self::Generic => sample_rgb_nearest_row_clean(plan, py, srcs, ramps, row_rgb),
        }
    }
}

/// Write one RGBA pixel: a non-finite band takes its nodata `fill`, and a pixel without a finite
/// band is transparent.
#[inline(always)]
fn write_rgb_nonclean_px(
    row_rgba: &mut [u8],
    off: usize,
    rgb: [f32; 3],
    ramps: [RescaleSpec; 3],
    fill: [f32; 3],
) {
    let [r, g, b] = rgb;
    if !r.is_finite() && !g.is_finite() && !b.is_finite() {
        row_rgba[off] = 0;
        row_rgba[off + 1] = 0;
        row_rgba[off + 2] = 0;
        row_rgba[off + 3] = 0;
    } else {
        let r = if r.is_finite() { r } else { fill[0] };
        let g = if g.is_finite() { g } else { fill[1] };
        let b = if b.is_finite() { b } else { fill[2] };
        row_rgba[off] = ramps[0].apply_u8(r);
        row_rgba[off + 1] = ramps[1].apply_u8(g);
        row_rgba[off + 2] = ramps[2].apply_u8(b);
        row_rgba[off + 3] = 255;
    }
}

#[derive(Clone, Copy)]
enum RgbBlockCache<'a> {
    Empty,
    Fallback(usize),
    Matched {
        key: usize,
        bands: [&'a cogzilla_codec::BandData; 3],
    },
    F32 {
        key: usize,
        slices: [&'a [f32]; 3],
        clean: bool,
    },
}

impl<'a> RgbBlockCache<'a> {
    fn probe(&mut self, srcs: &[BandSource<'a>; 3], key: usize) -> Self {
        if matches!(
            *self,
            Self::Fallback(k) | Self::Matched { key: k, .. } | Self::F32 { key: k, .. } if k == key
        ) {
            return *self;
        }
        use cogzilla_codec::BandData::F32;
        *self = if let [Some(r), Some(g), Some(b)] = srcs.each_ref().map(|src| src.blocks()[key])
            && (r.width, r.height) == (g.width, g.height)
            && (r.width, r.height) == (b.width, b.height)
        {
            if let [F32(rs), F32(gs), F32(bs)] = [&r.data, &g.data, &b.data] {
                Self::F32 {
                    key,
                    slices: [rs, gs, bs],
                    clean: r.stats.no_nodata && g.stats.no_nodata && b.stats.no_nodata,
                }
            } else {
                Self::Matched {
                    key,
                    bands: [&r.data, &g.data, &b.data],
                }
            }
        } else {
            Self::Fallback(key)
        };
        *self
    }
}

/// Fused 3-band non-clean RGBA row sampler for nearest-neighbor and bilinear resampling.
///
/// When all 3 bands share the same IFD dimensions and tile grid (and have no per-band
/// `nodata_override` or `scale_offset`), computes `(x, y)` and block/pixel indices once per
/// pixel instead of 3× and caches the last decoded `F32` block triple across consecutive pixels
/// in the row. Falls back to per-band `sample_val` on block/type mismatches or boundary quads,
/// preserving bit-exact output.
fn sample_rgb_row_nonclean<const N: usize, const BILINEAR: bool>(
    plan: &CoordPlan<N>,
    py: usize,
    srcs: &[BandSource<'_>; 3],
    ramps: [RescaleSpec; 3],
    fill: [f32; 3],
    row_rgba: &mut [u8],
) {
    let s0 = &srcs[0];
    let s1 = &srcs[1];
    let s2 = &srcs[2];
    let aligned = s0.same_grid_as(s1)
        && s0.same_grid_as(s2)
        && s0.ifd_w() == s1.ifd_w()
        && s0.ifd_w() == s2.ifd_w()
        && s0.ifd_h() == s1.ifd_h()
        && s0.ifd_h() == s2.ifd_h()
        && s0.nodata_override().is_none()
        && s1.nodata_override().is_none()
        && s2.nodata_override().is_none()
        && s0.scale_offset().is_none()
        && s1.scale_offset().is_none()
        && s2.scale_offset().is_none();

    if !aligned {
        let sample = if BILINEAR {
            sample_bilinear_outlined::<false>
        } else {
            sample_nearest::<false>
        };
        for_each_pixel_in_row(plan, py, |px, u, v| {
            let r = sample(s0, u, v);
            let g = sample(s1, u, v);
            let b = sample(s2, u, v);
            write_rgb_nonclean_px(row_rgba, px * 4, [r, g, b], ramps, fill);
        });
        return;
    }

    let ifd_w = s0.ifd_w() as u32;
    let ifd_h = s0.ifd_h() as u32;
    let mut cache = RgbBlockCache::Empty;

    if !BILINEAR {
        for_each_pixel_in_row(plan, py, |px, u, v| {
            let off = px * 4;
            if !u.is_finite() || !v.is_finite() {
                row_rgba[off..off + 4].fill(0);
                return;
            }
            let x = s0.nearest_x(u);
            let y = s0.nearest_y(v);
            if (x as u32) >= ifd_w || (y as u32) >= ifd_h {
                row_rgba[off..off + 4].fill(0);
                return;
            }
            let ux = x as u32;
            let uy = y as u32;
            let rgb = if let Some((key, pidx)) = s0.pixel_loc(ux, uy) {
                match cache.probe(srcs, key) {
                    RgbBlockCache::F32 { slices, .. } => {
                        // SAFETY: pixel_loc checked pidx and the cache probe matched the block dimensions.
                        slices.map(|band| unsafe { *band.get_unchecked(pidx) })
                    }
                    RgbBlockCache::Matched { bands, .. } => {
                        // SAFETY: pixel_loc checked pidx and the cache probe matched the block dimensions.
                        bands.map(|band| unsafe { band.get_f32_unchecked(pidx) })
                    }
                    RgbBlockCache::Empty | RgbBlockCache::Fallback(_) => {
                        srcs.each_ref().map(|src| src.sample_inbounds(ux, uy))
                    }
                }
            } else {
                srcs.each_ref().map(|src| src.sample_inbounds(ux, uy))
            };
            write_rgb_nonclean_px(row_rgba, off, rgb, ramps, fill);
        });
    } else {
        for_each_pixel_in_row(plan, py, |px, u, v| {
            let off = px * 4;
            if !s0.contains_sample(u, v) {
                row_rgba[off..off + 4].fill(0);
                return;
            }
            let (x0, fx) = s0.floor_x(u);
            let (y0, fy) = s0.floor_y(v);
            if x0 >= 0
                && y0 >= 0
                && (x0 as u32) + 1 < ifd_w
                && (y0 as u32) + 1 < ifd_h
                && let Some((bidx, p00, p01)) = s0.interior_quad_loc(x0 as u32, y0 as u32)
                && let RgbBlockCache::F32 {
                    slices: [rs, gs, bs],
                    clean,
                    ..
                } = cache.probe(srcs, bidx)
            {
                // SAFETY: `interior_quad_loc` verified `p00 + 1` and `p01 + 1` are in-bounds.
                let (r00, r10, r01, r11, g00, g10, g01, g11, b00, b10, b01, b11) = unsafe {
                    (
                        *rs.get_unchecked(p00),
                        *rs.get_unchecked(p00 + 1),
                        *rs.get_unchecked(p01),
                        *rs.get_unchecked(p01 + 1),
                        *gs.get_unchecked(p00),
                        *gs.get_unchecked(p00 + 1),
                        *gs.get_unchecked(p01),
                        *gs.get_unchecked(p01 + 1),
                        *bs.get_unchecked(p00),
                        *bs.get_unchecked(p00 + 1),
                        *bs.get_unchecked(p01),
                        *bs.get_unchecked(p01 + 1),
                    )
                };
                if clean
                    || (!r00.is_nan()
                        && !r10.is_nan()
                        && !r01.is_nan()
                        && !r11.is_nan()
                        && !g00.is_nan()
                        && !g10.is_nan()
                        && !g01.is_nan()
                        && !g11.is_nan()
                        && !b00.is_nan()
                        && !b10.is_nan()
                        && !b01.is_nan()
                        && !b11.is_nan())
                {
                    let w00 = (1.0 - fx) * (1.0 - fy);
                    let w10 = fx * (1.0 - fy);
                    let w01 = (1.0 - fx) * fy;
                    let w11 = fx * fy;
                    let r = r00 * w00 + r10 * w10 + r01 * w01 + r11 * w11;
                    let g = g00 * w00 + g10 * w10 + g01 * w01 + g11 * w11;
                    let b = b00 * w00 + b10 * w10 + b01 * w01 + b11 * w11;
                    // An infinite tap goes to the checked sampler, which skips it at zero weight.
                    if r.is_finite() && g.is_finite() && b.is_finite() {
                        row_rgba[off] = ramps[0].apply_u8(r);
                        row_rgba[off + 1] = ramps[1].apply_u8(g);
                        row_rgba[off + 2] = ramps[2].apply_u8(b);
                        row_rgba[off + 3] = 255;
                        return;
                    }
                }
            }
            let r = sample_bilinear_outlined::<false>(s0, u, v);
            let g = sample_bilinear_outlined::<false>(s1, u, v);
            let b = sample_bilinear_outlined::<false>(s2, u, v);
            write_rgb_nonclean_px(row_rgba, off, [r, g, b], ramps, fill);
        });
    }
}

/// Borrowed scratch-backed row sink for packed RGB8 (`RGBA == false`) or RGBA8 (`RGBA == true`)
/// `N x N` image tiles (`Png`, `Webp`, `Jpeg`, `RawRgba`).
///
/// Supports both push-style streaming ([`Self::write_row`], avoiding intermediate full-tile planes
/// on the clean widened RGB hot path) and pull-style encoding via [`encode_packed_rgb_rows`] /
/// [`encode_packed_rgb_rows_with_scratch`].
pub(super) struct PackedRgbRowSink<'a, const N: usize, const RGBA: bool> {
    format: OutputFormat,
    img_buf: &'a mut Vec<u8>,
    row_buf: &'a mut Vec<u8>,
    stride: usize,
    total: usize,
}

impl<'a, const N: usize, const RGBA: bool> PackedRgbRowSink<'a, N, RGBA> {
    const BPP: usize = if RGBA { 4 } else { 3 };
    const PNG_COLOR: u8 = if RGBA { 6 } else { 2 };

    #[inline(always)]
    pub(super) fn new(
        format: OutputFormat,
        img_buf: &'a mut Vec<u8>,
        row_buf: &'a mut Vec<u8>,
    ) -> Self {
        let (stride, total) = if matches!(format, OutputFormat::Png) {
            let stride = 1 + N * Self::BPP;
            let total = N * stride;
            prepare_png_scratch(img_buf, total);
            if row_buf.len() < N * Self::BPP {
                row_buf.resize(N * Self::BPP, 0);
            }
            (stride, total)
        } else {
            let stride = N * Self::BPP;
            let total = N * stride;
            if img_buf.len() < total {
                img_buf.resize(total, 0);
            }
            (stride, total)
        };
        Self {
            format,
            img_buf,
            row_buf,
            stride,
            total,
        }
    }

    #[inline(always)]
    pub(super) fn write_row(&mut self, py: usize, fill: impl FnOnce(&mut [u8])) {
        if matches!(self.format, OutputFormat::Png) {
            let row = &mut self.row_buf[..N * Self::BPP];
            fill(row);
            let dst = &mut self.img_buf[py * self.stride..(py + 1) * self.stride];
            if RGBA {
                filter_sub_rgba_row(row, dst);
            } else {
                filter_sub_rgb_row(row, dst);
            }
        } else {
            fill(&mut self.img_buf[py * self.stride..(py + 1) * self.stride]);
        }
    }

    #[inline(always)]
    pub(super) fn finish(self) -> Bytes {
        if matches!(self.format, OutputFormat::Png) {
            encode_filtered_png_from_scratch(
                N as u32,
                N as u32,
                Self::PNG_COLOR,
                self.img_buf,
                self.total,
            )
        } else {
            encode_rgba_or_rgb_tail(N as u32, &self.img_buf[..self.total], !RGBA, self.format)
        }
    }
}

/// Encode an `N x N` packed RGB8 (`RGBA == false`) or RGBA8 (`RGBA == true`) image tile using
/// caller-borrowed scratch buffers and a monomorphized row-producing closure `fill_row(py, row)`.
#[inline(always)]
pub(super) fn encode_packed_rgb_rows_with_scratch<const N: usize, const RGBA: bool>(
    format: OutputFormat,
    img_buf: &mut Vec<u8>,
    row_buf: &mut Vec<u8>,
    mut fill_row: impl FnMut(usize, &mut [u8]),
) -> Bytes {
    let mut sink = PackedRgbRowSink::<N, RGBA>::new(format, img_buf, row_buf);
    for py in 0..N {
        sink.write_row(py, |row| fill_row(py, row));
    }
    sink.finish()
}

/// Encode an `N x N` packed RGB8 (`RGBA == false`) or RGBA8 (`RGBA == true`) image tile, borrowing
/// thread-local [`SCRATCH`] buffers.
#[inline(always)]
pub(super) fn encode_packed_rgb_rows<const N: usize, const RGBA: bool>(
    format: OutputFormat,
    fill_row: impl FnMut(usize, &mut [u8]),
) -> Bytes {
    SCRATCH.with(|cell| {
        let mut guard = cell.borrow_mut();
        let sc = &mut *guard;
        encode_packed_rgb_rows_with_scratch::<N, RGBA>(
            format,
            &mut sc.img_buf,
            &mut sc.row_buf,
            fill_row,
        )
    })
}

/// Write band-major little-endian samples with the requested float width and NPY header.
pub(super) fn encode_sampled_planes<const N: usize, const B: usize, T: Into<f64>>(
    plan: &CoordPlan<N>,
    format: OutputFormat,
    mut sample: impl FnMut(usize, usize, f32, f32) -> [T; B],
) -> Bytes {
    encode_plane_rows::<N, B, T>(format, |py, write| {
        for_each_pixel_in_row(plan, py, |px, u, v| write(px, sample(px, py, u, v)));
    })
}

pub(super) fn encode_plane_rows<const N: usize, const B: usize, T: Into<f64>>(
    format: OutputFormat,
    mut visit_row: impl FnMut(usize, &mut dyn FnMut(usize, [T; B])),
) -> Bytes {
    let wide = matches!(format, OutputFormat::RawF64 | OutputFormat::NpyF64);
    let width = if wide { 8 } else { 4 };
    let mut out = if matches!(format, OutputFormat::Npy | OutputFormat::NpyF64) {
        super::encode_npy_header(if wide { "<f8" } else { "<f4" }, &[B, N, N])
    } else {
        Vec::new()
    };
    let start = out.len();
    out.resize(start + B * N * N * width, 0);
    for py in 0..N {
        visit_row(py, &mut |px, values| {
            for (ch, value) in values.into_iter().enumerate() {
                let value = value.into();
                let off = start + ((ch * N + py) * N + px) * width;
                if wide {
                    out[off..off + 8].copy_from_slice(&value.to_le_bytes());
                } else {
                    out[off..off + 4].copy_from_slice(&(value as f32).to_le_bytes());
                }
            }
        });
    }
    Bytes::from(out)
}

pub(super) fn sample_bands_f64<const B: usize>(
    srcs: &[BandSource<'_>; B],
    u: f32,
    v: f32,
    sx: f32,
    sy: f32,
    mode: ResampleMode,
) -> [f64; B] {
    srcs.each_ref()
        .map(|src| super::sample_f64_scaled(src, u.into(), v.into(), sx.into(), sy.into(), mode))
}

/// Expand a row from the clean samplers to RGBA, for a source without nodata that holds an
/// infinity. Finite samples keep their clean bytes, and the rest are as in
/// [`write_rgb_nonclean_px`].
#[inline(never)]
fn mask_infinite_row<const N: usize, const BILINEAR: bool>(
    plan: &CoordPlan<N>,
    py: usize,
    srcs: &[BandSource<'_>; 3],
    ramps: [RescaleSpec; 3],
    fill: [f32; 3],
    row_rgb: &[u8],
    row_rgba: &mut [u8],
) {
    for_each_pixel_in_row(plan, py, |px, u, v| {
        let dst = &mut row_rgba[px * 4..px * 4 + 4];
        let mut visible = false;
        for ch in 0..3 {
            dst[ch] = if sample_val::<BILINEAR, true>(&srcs[ch], u, v).is_finite() {
                visible = true;
                row_rgb[px * 3 + ch]
            } else {
                // The clean blend turns an infinite tap of zero weight into NaN; this one skips it.
                let value = sample_val::<BILINEAR, false>(&srcs[ch], u, v);
                visible |= value.is_finite();
                ramps[ch].apply_u8(if value.is_finite() { value } else { fill[ch] })
            };
        }
        if visible {
            dst[3] = 255;
        } else {
            dst.fill(0);
        }
    });
}

fn render_rgb_specialized<const N: usize, const BILINEAR: bool, const CLEAN: bool>(
    plan: &CoordPlan<N>,
    srcs: &[BandSource<'_>; 3],
    style: &RgbStyle,
) -> Bytes {
    let ramps = style.ramps();
    let fill = [
        srcs[0].nodata_fill(),
        srcs[1].nodata_fill(),
        srcs[2].nodata_fill(),
    ];

    match style.format {
        OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64 => {
            encode_sampled_planes(plan, style.format, |_, _, u, v| {
                srcs.each_ref()
                    .map(|src| sample_val::<BILINEAR, CLEAN>(src, u, v))
            })
        }
        OutputFormat::Png
        | OutputFormat::Webp { .. }
        | OutputFormat::Avif { .. }
        | OutputFormat::Jxl { .. }
        | OutputFormat::Jpeg { .. }
        | OutputFormat::RawRgba => {
            if CLEAN {
                let nearest_plan =
                    (!BILINEAR).then(|| CleanRgbNearestPlan::build(plan, srcs, ramps));
                let sample_row = |py: usize, row_rgb: &mut [u8]| {
                    if BILINEAR {
                        sample_rgb_bilinear_row_clean(plan, py, srcs, ramps, row_rgb);
                    } else if let Some(ref np) = nearest_plan {
                        np.sample_row(plan, py, srcs, ramps, row_rgb);
                    }
                };
                // `CLEAN` picks the sampling arithmetic; an infinity also needs transparency.
                if srcs.iter().all(BandSource::all_finite) {
                    encode_packed_rgb_rows::<N, false>(style.format, sample_row)
                } else {
                    let mut row_rgb = vec![0u8; N * 3];
                    encode_packed_rgb_rows::<N, true>(style.format, |py, row_rgba| {
                        sample_row(py, &mut row_rgb);
                        mask_infinite_row::<N, BILINEAR>(
                            plan, py, srcs, ramps, fill, &row_rgb, row_rgba,
                        );
                    })
                }
            } else {
                encode_packed_rgb_rows::<N, true>(style.format, |py, row_rgba| {
                    sample_rgb_row_nonclean::<N, BILINEAR>(plan, py, srcs, ramps, fill, row_rgba);
                })
            }
        }
    }
}

/// Direct RGB expression. Use the fused kernel on clean tiles and share the
/// validity mask across channels when any band can contain missing samples.
pub fn render_rgb_bands_strict<const N: usize>(
    plan: &CoordPlan<N>,
    srcs: &[BandSource<'_>; 3],
    style: &RgbStyle,
) -> Bytes {
    if srcs.iter().all(super::clean_sampler(plan, style.resample))
        && srcs.iter().all(BandSource::all_finite)
    {
        return render_rgb_bands(plan, srcs, style);
    }
    if matches!(style.format, OutputFormat::RawF64 | OutputFormat::NpyF64) {
        let scale = PlanScale::new(plan, style.resample);
        return encode_sampled_planes(plan, style.format, |_, _, u, v| {
            let (sx, sy) = scale.at(u, v);
            let rgb = sample_bands_f64(srcs, u, v, sx, sy, style.resample);
            if rgb.into_iter().all(f64::is_finite) {
                rgb
            } else {
                [f64::NAN; 3]
            }
        });
    }
    RGB_PLANE_SCRATCH.with(|cell| {
        let mut planes = cell.borrow_mut();
        for (plane, src) in planes.iter_mut().zip(srcs) {
            plane.resize(N * N, 0.);
            super::sample_single_band_into(plan, src, style.resample, plane);
        }
        let [r, g, b] = &mut *planes;
        for i in 0..N * N {
            if !r[i].is_finite() || !g[i].is_finite() || !b[i].is_finite() {
                (r[i], g[i], b[i]) = (f32::NAN, f32::NAN, f32::NAN);
            }
        }
        let out = render_rgb_planes(plan, [r, g, b], style, false, [0.; 3]);
        for plane in planes.iter_mut() {
            super::trim_tls_vec(plane, super::MAX_TLS_F32_ELEMS);
        }
        out
    })
}

pub fn render_rgb_bands<const N: usize>(
    plan: &CoordPlan<N>,
    srcs: &[BandSource<'_>; 3],
    style: &RgbStyle,
) -> Bytes {
    debug_assert!(srcs.iter().all(|src| src.origin() == plan.origin()));
    if srcs[0].all_nodata() && srcs[1].all_nodata() && srcs[2].all_nodata() {
        return empty_tile_bytes(N as u32, style.format, 3);
    }
    if matches!(style.format, OutputFormat::RawF64 | OutputFormat::NpyF64) {
        let scale = PlanScale::new(plan, style.resample);
        return encode_sampled_planes(plan, style.format, |_, _, u, v| {
            let (sx, sy) = scale.at(u, v);
            sample_bands_f64(srcs, u, v, sx, sy, style.resample)
        });
    }
    let fill = [
        srcs[0].nodata_fill(),
        srcs[1].nodata_fill(),
        srcs[2].nodata_fill(),
    ];
    let clean = srcs.iter().all(super::clean_sampler(plan, style.resample));
    let all_finite = srcs.iter().all(BandSource::all_finite);
    let opaque = clean && all_finite;

    match (style.resample, clean) {
        (ResampleMode::Nearest, true) => {
            render_rgb_specialized::<N, false, true>(plan, srcs, style)
        }
        (ResampleMode::Nearest, false) => {
            render_rgb_specialized::<N, false, false>(plan, srcs, style)
        }
        (mode, clean_flag)
            if plan_separable_conv_scale(plan, mode).is_some()
                || (!clean_flag
                    && mode == ResampleMode::Bilinear
                    && matches!(plan, CoordPlan::Separable1D { .. })) =>
        {
            let (sx, sy) = coord_plan_scale(plan);
            let same_dims = srcs[1].ifd_w() == srcs[0].ifd_w()
                && srcs[1].ifd_h() == srcs[0].ifd_h()
                && srcs[2].ifd_w() == srcs[0].ifd_w()
                && srcs[2].ifd_h() == srcs[0].ifd_h();
            if let (true, CoordPlan::Separable1D { u, v, .. }) = (same_dims, plan) {
                let fixed_cubic =
                    mode == ResampleMode::Cubic && !super::kernel_widens(mode, sx, sy);
                let cols = AxisTapTable::build(
                    mode,
                    &u[..],
                    sx,
                    srcs[0].ifd_w(),
                    srcs[0].origin().col,
                    fixed_cubic,
                );
                let rows = AxisTapTable::build(
                    mode,
                    &v[..],
                    sy,
                    srcs[0].ifd_h(),
                    srcs[0].origin().row,
                    fixed_cubic,
                );
                // Clean RGB JPEG/WebP/PNG hot path: stream row-by-row from L1-resident ring
                // buffers straight into `sc.img_buf`, avoiding 3 MiB of intermediate planes.
                if all_finite
                    && cols.all_taps_in_bounds(&rows, srcs)
                    && matches!(
                        style.format,
                        OutputFormat::Jpeg { .. }
                            | OutputFormat::Webp { .. }
                            | OutputFormat::Avif { .. }
                            | OutputFormat::Jxl { .. }
                            | OutputFormat::Png
                    )
                {
                    let ramps = style.ramps();
                    return SCRATCH.with(|cell| {
                        let mut guard = cell.borrow_mut();
                        let sc = &mut *guard;
                        let mut sink = PackedRgbRowSink::<N, false>::new(
                            style.format,
                            &mut sc.img_buf,
                            &mut sc.row_buf,
                        );
                        widened_rgb_separable_stream_clean(
                            u,
                            v,
                            srcs,
                            SeparableTables {
                                mode,
                                scale_x: sx,
                                scale_y: sy,
                                cols: &cols,
                                rows: &rows,
                            },
                            |py, rr, rg, rb| {
                                sink.write_row(py, |row| {
                                    for px in 0..N {
                                        let off = px * 3;
                                        row[off] = ramps[0].apply_u8(rr[px]);
                                        row[off + 1] = ramps[1].apply_u8(rg[px]);
                                        row[off + 2] = ramps[2].apply_u8(rb[px]);
                                    }
                                });
                            },
                        );
                        sink.finish()
                    });
                }
                RGB_PLANE_SCRATCH.with(|cell| {
                    let mut planes = cell.borrow_mut();
                    let len = N * N;
                    for p in planes.iter_mut() {
                        if p.len() < len {
                            p.resize(len, 0.0);
                        }
                    }
                    let tbl = SeparableTables {
                        mode,
                        scale_x: sx,
                        scale_y: sy,
                        cols: &cols,
                        rows: &rows,
                    };
                    for (p, src) in planes.iter_mut().zip(srcs) {
                        widened_plane_separable_into_with_tables(
                            &u[..],
                            &v[..],
                            src,
                            tbl,
                            &mut p[..len],
                        );
                    }
                    let out = render_rgb_planes::<N>(
                        plan,
                        planes.each_ref().map(|p| &p[..len]),
                        style,
                        opaque,
                        fill,
                    );
                    for p in planes.iter_mut() {
                        super::trim_tls_vec(p, super::MAX_TLS_F32_ELEMS);
                    }
                    out
                })
            } else {
                let planes = srcs
                    .each_ref()
                    .map(|src| widened_plane(plan, src, mode, sx, sy));
                render_rgb_planes::<N>(
                    plan,
                    [&planes[0], &planes[1], &planes[2]],
                    style,
                    opaque,
                    fill,
                )
            }
        }
        (ResampleMode::Bilinear, true) => {
            render_rgb_specialized::<N, true, true>(plan, srcs, style)
        }
        (ResampleMode::Bilinear, false) => {
            render_rgb_specialized::<N, true, false>(plan, srcs, style)
        }
        (mode, _) => {
            let scale = PlanScale::new(plan, mode);
            render_rgb_cubic::<N>(plan, style, opaque, fill, |b, u, v| {
                if mode == ResampleMode::Cubic {
                    sample_cubic(&srcs[b], u, v)
                } else {
                    let (sx, sy) = scale.at(u, v);
                    sample_general_unwidened(&srcs[b], u, v, sx, sy, mode)
                }
            })
        }
    }
}

trait RgbRowSource<const N: usize> {
    fn sample_pixel(&self, px: usize, py: usize, u: f32, v: f32) -> [f32; 3];
    fn for_each_row_pixel(&self, plan: &CoordPlan<N>, py: usize, f: impl FnMut(usize, [f32; 3]));
}

struct PlanesRgbSource<'a>([&'a [f32]; 3]);

impl<const N: usize> RgbRowSource<N> for PlanesRgbSource<'_> {
    #[inline(always)]
    fn sample_pixel(&self, px: usize, py: usize, _u: f32, _v: f32) -> [f32; 3] {
        self.0.map(|plane| plane[py * N + px])
    }

    #[inline(always)]
    fn for_each_row_pixel(
        &self,
        _plan: &CoordPlan<N>,
        py: usize,
        mut f: impl FnMut(usize, [f32; 3]),
    ) {
        let base = py * N;
        let [pr, pg, pb] = self.0;
        let (rr, rg, rb) = (
            &pr[base..base + N],
            &pg[base..base + N],
            &pb[base..base + N],
        );
        for px in 0..N {
            f(px, [rr[px], rg[px], rb[px]]);
        }
    }
}

struct SamplerRgbSource<F>(F);

impl<const N: usize, F: Fn(usize, f32, f32) -> f32> RgbRowSource<N> for SamplerRgbSource<F> {
    #[inline(always)]
    fn sample_pixel(&self, _px: usize, _py: usize, u: f32, v: f32) -> [f32; 3] {
        std::array::from_fn(|b| (self.0)(b, u, v))
    }

    #[inline(always)]
    fn for_each_row_pixel(
        &self,
        plan: &CoordPlan<N>,
        py: usize,
        mut f: impl FnMut(usize, [f32; 3]),
    ) {
        for_each_pixel_in_row(plan, py, |px, u, v| {
            f(
                px,
                [(self.0)(0, u, v), (self.0)(1, u, v), (self.0)(2, u, v)],
            );
        });
    }
}

fn render_rgb_from_source<const N: usize>(
    plan: &CoordPlan<N>,
    source: impl RgbRowSource<N>,
    style: &RgbStyle,
    opaque: bool,
    fill: [f32; 3],
) -> Bytes {
    let ramps = style.ramps();
    match style.format {
        OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64 => {
            encode_sampled_planes(plan, style.format, |px, py, u, v| {
                source.sample_pixel(px, py, u, v)
            })
        }
        OutputFormat::Png
        | OutputFormat::Webp { .. }
        | OutputFormat::Avif { .. }
        | OutputFormat::Jxl { .. }
        | OutputFormat::Jpeg { .. }
        | OutputFormat::RawRgba => {
            if opaque && !matches!(style.format, OutputFormat::RawRgba) {
                encode_packed_rgb_rows::<N, false>(style.format, |py, row| {
                    source.for_each_row_pixel(plan, py, |px, [r, g, b]| {
                        let off = px * 3;
                        row[off] = ramps[0].apply_u8(r);
                        row[off + 1] = ramps[1].apply_u8(g);
                        row[off + 2] = ramps[2].apply_u8(b);
                    });
                })
            } else {
                encode_packed_rgb_rows::<N, true>(style.format, |py, row| {
                    source.for_each_row_pixel(plan, py, |px, rgb| {
                        write_rgb_nonclean_px(row, px * 4, rgb, ramps, fill);
                    });
                })
            }
        }
    }
}

/// Direct encoder for 3 precomputed `N x N` f32 planes (zero `index_plan` allocation, direct flat
/// indexing, and 3-byte RGB fast path for clean JPEG/WebP without RGBA alpha stripping).
fn render_rgb_planes<const N: usize>(
    plan: &CoordPlan<N>,
    planes: [&[f32]; 3],
    style: &RgbStyle,
    opaque: bool,
    fill: [f32; 3],
) -> Bytes {
    render_rgb_from_source(plan, PlanesRgbSource(planes), style, opaque, fill)
}

fn render_rgb_cubic<const N: usize>(
    plan: &CoordPlan<N>,
    style: &RgbStyle,
    opaque: bool,
    fill: [f32; 3],
    sample_band: impl Fn(usize, f32, f32) -> f32,
) -> Bytes {
    render_rgb_from_source(plan, SamplerRgbSource(sample_band), style, opaque, fill)
}

/// Parameters for Lupton (2004) intensity-coupled `asinh` highlight-preserving RGB stretch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LuptonParams {
    /// Non-linearity softening parameter (`Q`, default `8.0`).
    pub q: f32,
    /// Linear normalization scale (`stretch`, default `0.5`).
    pub stretch: f32,
    /// Per-channel black-level pedestal subtracted before stretching (default `[0.0; 3]`).
    pub minimum: [f32; 3],
}

impl Default for LuptonParams {
    fn default() -> Self {
        Self {
            q: 8.0,
            stretch: 0.5,
            minimum: [0.0; 3],
        }
    }
}

/// Evaluate Lupton (2004) `asinh` RGB stretch on unclipped linear `(r, g, b)` floats.
///
/// Scales `(R - m_r, G - m_g, B - m_b)` by a single intensity-coupled factor
/// `asinh(Q * I / stretch) / (Q * I)` where `I = (R' + G' + B') / 3`, then divides all three
/// channels by `max(R_out, G_out, B_out)` when `max > 1.0` so bright clouds/sand preserve true
/// chromaticity instead of clipping independently. Output is rounded `[0.0..=255.0]`.
#[inline(always)]
pub fn lupton_rgb_f32(r: f32, g: f32, b: f32, params: &LuptonParams) -> [f32; 3] {
    lupton_rgb_f64([r.into(), g.into(), b.into()], params).map(|v| v as f32)
}

fn lupton_rgb_f64(rgb: [f64; 3], params: &LuptonParams) -> [f64; 3] {
    let [rl, gl, bl] = std::array::from_fn(|c| (rgb[c] - f64::from(params.minimum[c])).max(0.0));
    let intensity = (rl + gl + bl) * (1.0 / 3.0);
    // An infinite channel, or finite ones whose sum overflows, would give `asinh(inf) / inf = NaN`.
    if !(intensity > 0.0 && intensity.is_finite()) {
        return [0.0, 0.0, 0.0];
    }
    let q = f64::from(params.q).max(1e-6);
    let stretch = f64::from(params.stretch).max(1e-6);
    let qi = q * intensity;
    let scale = (qi / stretch).asinh() / qi;
    let mut rf = rl * scale;
    let mut gf = gl * scale;
    let mut bf = bl * scale;
    let max_c = rf.max(gf).max(bf);
    if max_c > 1.0 {
        let inv_m = 1.0 / max_c;
        rf *= inv_m;
        gf *= inv_m;
        bf *= inv_m;
    }
    [
        (rf * 255.0).clamp(0.0, 255.0).round(),
        (gf * 255.0).clamp(0.0, 255.0).round(),
        (bf * 255.0).clamp(0.0, 255.0).round(),
    ]
}

/// Convenience `u8` wrapper around [`lupton_rgb_f32`].
#[inline(always)]
pub fn lupton_rgb_u8(r: f32, g: f32, b: f32, params: &LuptonParams) -> [u8; 3] {
    let [rf, gf, bf] = lupton_rgb_f32(r, g, b, params);
    [rf as u8, gf as u8, bf as u8]
}

/// Sample a single band with an optional precomputed [`super::WidenedSampler`].
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sample_band_with_widened(
    src: &BandSource<'_>,
    u: f32,
    v: f32,
    resample: ResampleMode,
    clean: bool,
    wide: Option<&super::WidenedSampler>,
    scale_x: f32,
    scale_y: f32,
) -> f32 {
    if let Some(w) = wide {
        return w.sample(src, u, v);
    }
    match (resample, clean) {
        (ResampleMode::Cubic, _) => sample_cubic(src, u, v),
        (ResampleMode::Bilinear, true) => {
            let value = sample_bilinear::<true>(src, u, v);
            if src.all_finite() || value.is_finite() {
                value
            } else {
                // The checked sampler skips an infinite tap of zero weight.
                sample_bilinear_outlined::<false>(src, u, v)
            }
        }
        (ResampleMode::Bilinear, false) => sample_bilinear::<false>(src, u, v),
        (ResampleMode::Nearest, true) => sample_nearest::<true>(src, u, v),
        (ResampleMode::Nearest, false) => sample_nearest::<false>(src, u, v),
        (other, _) => sample_general_unwidened(src, u, v, scale_x, scale_y, other),
    }
}

pub fn render_lupton_rgb<const N: usize>(
    plan: &CoordPlan<N>,
    srcs: &[BandSource<'_>; 3],
    params: &LuptonParams,
    resample: ResampleMode,
    format: OutputFormat,
) -> Bytes {
    debug_assert!(srcs.iter().all(|src| src.origin() == plan.origin()));
    if srcs[0].all_nodata() && srcs[1].all_nodata() && srcs[2].all_nodata() {
        return empty_tile_bytes(N as u32, format, 3);
    }
    let fill = [
        srcs[0].nodata_fill(),
        srcs[1].nodata_fill(),
        srcs[2].nodata_fill(),
    ];
    let clean = srcs.iter().all(super::clean_sampler(plan, resample));
    let scale = PlanScale::new(plan, resample);
    let (scale_x, scale_y) = scale.mean;
    let widen =
        resample != ResampleMode::Nearest && super::plan_widened_scale(plan, resample).is_some();
    let wide = widen.then(|| {
        [
            super::WidenedSampler::new(resample, scale_x, scale_y),
            super::WidenedSampler::new(resample, scale_x, scale_y),
            super::WidenedSampler::new(resample, scale_x, scale_y),
        ]
    });

    let sample_rgb = |u: f32, v: f32| -> (f32, f32, f32) {
        let (scale_x, scale_y) = scale.at(u, v);
        let (w0, w1, w2) = match &wide {
            Some(w) => (Some(&w[0]), Some(&w[1]), Some(&w[2])),
            None => (None, None, None),
        };
        (
            sample_band_with_widened(&srcs[0], u, v, resample, clean, w0, scale_x, scale_y),
            sample_band_with_widened(&srcs[1], u, v, resample, clean, w1, scale_x, scale_y),
            sample_band_with_widened(&srcs[2], u, v, resample, clean, w2, scale_x, scale_y),
        )
    };

    match format {
        OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64 => {
            encode_sampled_planes(plan, format, |_, _, u, v| {
                let rgb = if matches!(format, OutputFormat::RawF64 | OutputFormat::NpyF64) {
                    let (scale_x, scale_y) = scale.at(u, v);
                    sample_bands_f64(srcs, u, v, scale_x, scale_y, resample)
                } else {
                    let (r, g, b) = sample_rgb(u, v);
                    [r, g, b].map(f64::from)
                };
                if rgb.iter().all(|v| !v.is_finite()) {
                    [f64::NAN; 3]
                } else {
                    lupton_rgb_f64(
                        std::array::from_fn(|c| {
                            if rgb[c].is_finite() {
                                rgb[c]
                            } else {
                                f64::from(fill[c])
                            }
                        }),
                        params,
                    )
                }
            })
        }
        OutputFormat::Png
        | OutputFormat::Webp { .. }
        | OutputFormat::Avif { .. }
        | OutputFormat::Jxl { .. }
        | OutputFormat::Jpeg { .. }
        | OutputFormat::RawRgba => encode_packed_rgb_rows::<N, true>(format, |py, row| {
            for_each_pixel_in_row(plan, py, |px, u, v| {
                let (r, g, b) = sample_rgb(u, v);
                let off = px * 4;
                if !r.is_finite() && !g.is_finite() && !b.is_finite() {
                    row[off..off + 4].fill(0);
                } else {
                    let [ru, gu, bu] = lupton_rgb_u8(
                        if r.is_finite() { r } else { fill[0] },
                        if g.is_finite() { g } else { fill[1] },
                        if b.is_finite() { b } else { fill[2] },
                        params,
                    );
                    row[off] = ru;
                    row[off + 1] = gu;
                    row[off + 2] = bu;
                    row[off + 3] = 255;
                }
            });
        }),
    }
}

#[cfg(test)]
mod tests;
