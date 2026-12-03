//! Fused spectral band-math, SAR RGB, and expression-VM tile renderers.

use bytes::Bytes;
use cogzilla_proj::CoordPlan;

use crate::bandmath::{SpectralExpr, fast_db_from_power};
use crate::expr_vm::ExprProgram;
use crate::png_fast::{encode_filtered_png, filter_sub_rgba_row};
use crate::source::BandSource;

use super::single_band::render_single_from_rows;
use super::{
    OutputFormat, ResampleMode, RgbStyle, SCRATCH, SingleBandStyle, SingleBlockRef, WidenedSampler,
    coord_plan_scale, empty_tile_bytes, encode_rgba_or_rgb_tail, for_each_pixel_in_row,
    plan_separable_conv_scale, plan_widened_scale, rescale_u8, safe_rescale_denom,
    sample_bilinear, sample_cubic, sample_general_unwidened, sample_nearest, widened_plane,
};

// ============================================================================
// Fused Satellite Spectral Band Math Kernels (NDVI, NDWI, NBR, SAVI, EVI)
// Zero intermediate float tile allocation — computed directly in scanline loop!
// ============================================================================

pub(super) fn render_eval_fn<const N: usize, F: Fn(f32, f32) -> f32>(
    plan: &CoordPlan<N>,
    style: &SingleBandStyle,
    eval_uv: F,
) -> Bytes {
    render_single_from_rows::<N, false>(style, |py, row_f32| {
        for_each_pixel_in_row(plan, py, |px, u, v| {
            row_f32[px] = eval_uv(u, v);
        });
    })
}

/// Encode a precomputed single-band `N x N` plane (`NaN` = no data, see [`widened_plane`]). A
/// fully valid PNG is written opaque (grey or indexed without transparency), as the clean
/// specialised samplers do; everything else goes through the non-clean row encoder.
pub(super) fn render_plane_single<const N: usize>(plane: &[f32], style: &SingleBandStyle) -> Bytes {
    let copy_row = |py: usize, row_f32: &mut [f32; N]| {
        row_f32.copy_from_slice(&plane[py * N..(py + 1) * N]);
    };
    if matches!(style.format, OutputFormat::Png) && !plane.iter().any(|v| v.is_nan()) {
        render_single_from_rows::<N, true>(style, copy_row)
    } else {
        render_single_from_rows::<N, false>(style, copy_row)
    }
}

/// Shared const-generic N-band spectral evaluation dispatcher across all `ResampleMode`s,
/// centralizing nodata short-circuit, `clean` in-bounds detection, AVX2/NEON `SingleBlockRef`
/// row sampling, and separable `widened_plane`.
fn render_nband_eval<const N: usize, const B: usize>(
    plan: &CoordPlan<N>,
    srcs: [&BandSource<'_>; B],
    style: &SingleBandStyle,
    eval: impl Fn([f32; B]) -> f32,
) -> Bytes {
    if srcs.iter().any(|s| s.all_nodata()) {
        return empty_tile_bytes(N as u32, style.format, 1);
    }
    let (c0, c1, r0, r1) = plan.src_pixel_bounds();
    let clean = plan.all_in_bounds() && srcs.iter().all(|s| s.is_clean_inbounds(c0, c1, r0, r1));
    let eval_checked = |vals: [f32; B]| {
        if vals.iter().any(|v| v.is_nan()) {
            f32::NAN
        } else {
            eval(vals)
        }
    };

    match (style.resample, clean) {
        (
            mode @ (ResampleMode::Bilinear | ResampleMode::Cubic | ResampleMode::CubicSpline | ResampleMode::Lanczos),
            is_clean,
        ) if plan_separable_conv_scale(plan, mode).is_some() => {
            let (sx, sy) = coord_plan_scale(plan);
            let planes: [Vec<f32>; B] =
                std::array::from_fn(|i| widened_plane(plan, srcs[i], mode, sx, sy));
            if is_clean {
                render_single_from_rows::<N, false>(style, |py, row_f32| {
                    let row_off = py * N;
                    for px in 0..N {
                        let vals = std::array::from_fn(|i| planes[i][row_off + px]);
                        row_f32[px] = eval(vals);
                    }
                })
            } else {
                render_single_from_rows::<N, false>(style, |py, row_f32| {
                    let row_off = py * N;
                    for px in 0..N {
                        let vals = std::array::from_fn(|i| planes[i][row_off + px]);
                        row_f32[px] = eval_checked(vals);
                    }
                })
            }
        }
        (ResampleMode::Bilinear, true) => {
            if let CoordPlan::Separable1D { u, v, .. } = plan {
                let singles: [Option<SingleBlockRef<'_>>; B] =
                    std::array::from_fn(|i| SingleBlockRef::from_source(srcs[i]));
                if singles.iter().all(Option::is_some) {
                    let mut band_rows = [[0.0f32; N]; B];
                    return render_single_from_rows::<N, false>(style, |py, row_f32| {
                        let vy = v[py];
                        for i in 0..B {
                            if let Some(ref sb) = singles[i] {
                                sb.sample_bilinear_row_f32(u, vy, &mut band_rows[i]);
                            }
                        }
                        for px in 0..N {
                            let vals = std::array::from_fn(|i| band_rows[i][px]);
                            row_f32[px] = eval(vals);
                        }
                    });
                }
            }
            render_eval_fn(plan, style, |u, v| {
                eval(std::array::from_fn(|i| sample_bilinear::<true>(srcs[i], u, v)))
            })
        }
        (ResampleMode::Bilinear, false) => render_eval_fn(plan, style, |u, v| {
            eval_checked(std::array::from_fn(|i| sample_bilinear::<false>(srcs[i], u, v)))
        }),
        (ResampleMode::Nearest, true) => {
            if let CoordPlan::Separable1D { u, v, .. } = plan {
                let singles: [Option<SingleBlockRef<'_>>; B] =
                    std::array::from_fn(|i| SingleBlockRef::from_source(srcs[i]));
                if singles.iter().all(Option::is_some) {
                    let x_idxs: [[usize; N]; B] = std::array::from_fn(|i| match &singles[i] {
                        Some(sb) => sb.precompute_nearest_x(u),
                        None => [0; N],
                    });
                    let mut band_rows = [[0.0f32; N]; B];
                    return render_single_from_rows::<N, false>(style, |py, row_f32| {
                        let vy = v[py];
                        for i in 0..B {
                            if let Some(ref sb) = singles[i] {
                                sb.sample_nearest_row_f32(&x_idxs[i], vy, &mut band_rows[i]);
                            }
                        }
                        for px in 0..N {
                            let vals = std::array::from_fn(|i| band_rows[i][px]);
                            row_f32[px] = eval(vals);
                        }
                    });
                }
            }
            render_eval_fn(plan, style, |u, v| {
                eval(std::array::from_fn(|i| sample_nearest::<true>(srcs[i], u, v)))
            })
        }
        (ResampleMode::Nearest, false) => render_eval_fn(plan, style, |u, v| {
            eval_checked(std::array::from_fn(|i| sample_nearest::<false>(srcs[i], u, v)))
        }),
        (ResampleMode::Cubic, _) => render_eval_fn(plan, style, |u, v| {
            eval_checked(std::array::from_fn(|i| sample_cubic(srcs[i], u, v)))
        }),
        (other, _) => {
            let (scale_x, scale_y) = coord_plan_scale(plan);
            render_eval_fn(plan, style, |u, v| {
                eval_checked(std::array::from_fn(|i| {
                    sample_general_unwidened(srcs[i], u, v, scale_x, scale_y, other)
                }))
            })
        }
    }
}

/// Fused 1-band spectral transform kernel (e.g. SAR linear power -> dB `10*log10(x)`).
pub fn render_bandmath1<const N: usize>(
    plan: &CoordPlan<N>,
    src: &BandSource<'_>,
    expr: SpectralExpr,
    style: &SingleBandStyle,
) -> Bytes {
    render_nband_eval(plan, [src], style, |[a]| expr.eval1(a))
}

/// Fused Dual-Pol SAR False-Color RGB kernel (`[VV, VH]` linear power -> `[VV_dB, VH_dB, VV_dB - VH_dB]`).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn sample_sar_band(
    src: &BandSource<'_>,
    u: f32,
    v: f32,
    resample: ResampleMode,
    clean: bool,
    wide: Option<&WidenedSampler>,
    scale_x: f32,
    scale_y: f32,
) -> f32 {
    if let Some(w) = wide {
        return w.sample(src, u, v);
    }
    match (resample, clean) {
        (ResampleMode::Cubic, _) => sample_cubic(src, u, v),
        (ResampleMode::Bilinear, true) => sample_bilinear::<true>(src, u, v),
        (ResampleMode::Bilinear, false) => sample_bilinear::<false>(src, u, v),
        (ResampleMode::Nearest, true) => sample_nearest::<true>(src, u, v),
        (ResampleMode::Nearest, false) => sample_nearest::<false>(src, u, v),
        (other, _) => sample_general_unwidened(src, u, v, scale_x, scale_y, other),
    }
}

pub fn render_sar_rgb<const N: usize>(
    plan: &CoordPlan<N>,
    srcs: &[BandSource<'_>; 2],
    style: &RgbStyle,
) -> Bytes {
    if srcs[0].all_nodata() || srcs[1].all_nodata() {
        return empty_tile_bytes(N as u32, style.format, 3);
    }
    let (c0, c1, r0, r1) = plan.src_pixel_bounds();
    let clean = plan.all_in_bounds()
        && srcs[0].is_clean_inbounds(c0, c1, r0, r1)
        && srcs[1].is_clean_inbounds(c0, c1, r0, r1);

    let inv = [
        255.0 / safe_rescale_denom(style.rescale_min[0], style.rescale_max[0]),
        255.0 / safe_rescale_denom(style.rescale_min[1], style.rescale_max[1]),
        255.0 / safe_rescale_denom(style.rescale_min[2], style.rescale_max[2]),
    ];
    let mins = style.rescale_min;
    let (scale_x, scale_y) = coord_plan_scale(plan);
    let widen = style.resample != ResampleMode::Nearest && plan_widened_scale(plan, style.resample).is_some();
    let wide = widen.then(|| [
        WidenedSampler::new(style.resample, scale_x, scale_y),
        WidenedSampler::new(style.resample, scale_x, scale_y),
    ]);

    let sample_pair = |u: f32, v: f32| -> (f32, f32, f32) {
        let (w0, w1) = match &wide {
            Some(w) => (Some(&w[0]), Some(&w[1])),
            None => (None, None),
        };
        let vv = sample_sar_band(&srcs[0], u, v, style.resample, clean, w0, scale_x, scale_y);
        let vh = sample_sar_band(&srcs[1], u, v, style.resample, clean, w1, scale_x, scale_y);
        let vv_db = fast_db_from_power(vv);
        let vh_db = fast_db_from_power(vh);
        (vv_db, vh_db, vv_db - vh_db)
    };

    match style.format {
        OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64 => {
            let plane_bytes = N * N * 4;
            let mut out = vec![0u8; plane_bytes * 3];
            let (r_plane, rest) = out.split_at_mut(plane_bytes);
            let (g_plane, b_plane) = rest.split_at_mut(plane_bytes);
            for py in 0..N {
                let row_off = py * N;
                for_each_pixel_in_row(plan, py, |px, u, v| {
                    let (r, g, b) = sample_pair(u, v);
                    let off = (row_off + px) * 4;
                    r_plane[off..off + 4].copy_from_slice(&r.to_le_bytes());
                    g_plane[off..off + 4].copy_from_slice(&g.to_le_bytes());
                    b_plane[off..off + 4].copy_from_slice(&b.to_le_bytes());
                });
            }
            Bytes::from(out)
        }
        OutputFormat::Png => SCRATCH.with(|cell| {
            let mut guard = cell.borrow_mut();
            let sc = &mut *guard;
            let stride = 1 + N * 4;
            let total = N * stride;
            if sc.img_buf.len() < total {
                sc.img_buf.resize(total, 0);
            }
            if sc.row_buf.len() < N * 4 {
                sc.row_buf.resize(N * 4, 0);
            }
            for py in 0..N {
                let row_rgba = &mut sc.row_buf[..N * 4];
                for_each_pixel_in_row(plan, py, |px, u, v| {
                    let (r, g, b) = sample_pair(u, v);
                    let off = px * 4;
                    if r.is_nan() || g.is_nan() {
                        row_rgba[off] = 0;
                        row_rgba[off + 1] = 0;
                        row_rgba[off + 2] = 0;
                        row_rgba[off + 3] = 0;
                    } else {
                        row_rgba[off] = rescale_u8(r, inv[0], mins[0]);
                        row_rgba[off + 1] = rescale_u8(g, inv[1], mins[1]);
                        row_rgba[off + 2] = rescale_u8(b, inv[2], mins[2]);
                        row_rgba[off + 3] = 255;
                    }
                });
                filter_sub_rgba_row(row_rgba, &mut sc.img_buf[py * stride..(py + 1) * stride]);
            }
            encode_filtered_png(N as u32, N as u32, 6, &sc.img_buf[..total])
        }),
        OutputFormat::Webp { .. } | OutputFormat::Jpeg { .. } | OutputFormat::RawRgba => SCRATCH.with(|cell| {
            let mut guard = cell.borrow_mut();
            let sc = &mut *guard;
            let total = N * N * 4;
            if sc.img_buf.len() < total {
                sc.img_buf.resize(total, 0);
            }
            let buf = &mut sc.img_buf[..total];
            for py in 0..N {
                let row_off = py * N * 4;
                for_each_pixel_in_row(plan, py, |px, u, v| {
                    let (r, g, b) = sample_pair(u, v);
                    let off = row_off + px * 4;
                    if r.is_nan() || g.is_nan() {
                        buf[off] = 0;
                        buf[off + 1] = 0;
                        buf[off + 2] = 0;
                        buf[off + 3] = 0;
                    } else {
                        buf[off] = rescale_u8(r, inv[0], mins[0]);
                        buf[off + 1] = rescale_u8(g, inv[1], mins[1]);
                        buf[off + 2] = rescale_u8(b, inv[2], mins[2]);
                        buf[off + 3] = 255;
                    }
                });
            }
            encode_rgba_or_rgb_tail(N as u32, buf, false, style.format)
        }),
    }
}

/// Fused 2-band spectral index kernel (NDVI, NDWI, NBR, SAVI, Ratio, Diff).
pub fn render_bandmath2<const N: usize>(
    plan: &CoordPlan<N>,
    srcs: &[BandSource<'_>; 2],
    expr: SpectralExpr,
    style: &SingleBandStyle,
) -> Bytes {
    render_nband_eval(plan, [&srcs[0], &srcs[1]], style, |[a, b]| expr.eval2(a, b))
}

/// Fused 3-band spectral index kernel (EVI).
pub fn render_bandmath3<const N: usize>(
    plan: &CoordPlan<N>,
    srcs: &[BandSource<'_>; 3],
    expr: SpectralExpr,
    style: &SingleBandStyle,
) -> Bytes {
    render_nband_eval(plan, [&srcs[0], &srcs[1], &srcs[2]], style, |[a, b, c]| {
        expr.eval3(a, b, c)
    })
}

/// Fused 4-band spectral index kernel (BSI).
pub fn render_bandmath4<const N: usize>(
    plan: &CoordPlan<N>,
    srcs: &[BandSource<'_>; 4],
    expr: SpectralExpr,
    style: &SingleBandStyle,
) -> Bytes {
    render_nband_eval(
        plan,
        [&srcs[0], &srcs[1], &srcs[2], &srcs[3]],
        style,
        |[a, b, c, d]| expr.eval4(a, b, c, d),
    )
}

/// Dispatch any built-in single-output `SpectralExpr` (1..=4 bands) through the fused kernel.
pub fn render_bandmath<const N: usize>(
    plan: &CoordPlan<N>,
    srcs: &[BandSource<'_>],
    expr: SpectralExpr,
    style: &SingleBandStyle,
) -> Bytes {
    match expr.required_bands() {
        1 => render_bandmath1(plan, &srcs[0], expr, style),
        2 => render_nband_eval(plan, [&srcs[0], &srcs[1]], style, |[a, b]| expr.eval2(a, b)),
        3 => render_nband_eval(
            plan,
            [&srcs[0], &srcs[1], &srcs[2]],
            style,
            |[a, b, c]| expr.eval3(a, b, c),
        ),
        4 => render_nband_eval(
            plan,
            [&srcs[0], &srcs[1], &srcs[2], &srcs[3]],
            style,
            |[a, b, c, d]| expr.eval4(a, b, c, d),
        ),
        _ => empty_tile_bytes(N as u32, style.format, 1),
    }
}

/// Evaluate an arbitrary compiled band-math bytecode program across any number of
/// bands using the scanline-vectorized [`ExprProgram::eval_row`] engine (for point-wise
/// expressions) or staged 2D halo plane evaluation (when `prog.halo_pixels() > 0`).
pub fn render_expr_vm<const N: usize>(
    plan: &CoordPlan<N>,
    srcs: &[BandSource<'_>],
    prog: &ExprProgram,
    style: &SingleBandStyle,
    ifd_dims: (u32, u32),
) -> Bytes {
    if !srcs.is_empty()
        && !prog.contains_where()
        && srcs.iter().any(|s| s.all_nodata())
    {
        return empty_tile_bytes(N as u32, style.format, 1);
    }
    let nb = srcs.len().min(16);
    let mask_oob =
        !plan.all_in_bounds() && (nb == 0 || prog.contains_where());
    let halo = prog.halo_pixels();
    if halo > 0 {
        return render_expr_vm_halo::<N>(plan, &srcs[..nb], prog, style, ifd_dims, halo, mask_oob);
    }
    let (c0, c1, r0, r1) = plan.src_pixel_bounds();
    let all_clean =
        plan.all_in_bounds() && srcs[..nb].iter().all(|s| s.is_clean_inbounds(c0, c1, r0, r1));

    let single_bands: Vec<SingleBlockRef<'_>> =
        if all_clean && matches!(style.resample, ResampleMode::Bilinear | ResampleMode::Nearest) {
            srcs[..nb]
                .iter()
                .map(SingleBlockRef::from_source)
                .collect::<Option<Vec<_>>>()
                .unwrap_or_default()
        } else {
            Vec::new()
        };
    let all_single = !single_bands.is_empty();
    let nearest_x_idxs: Vec<[usize; N]> = if all_single && style.resample == ResampleMode::Nearest {
        if let CoordPlan::Separable1D { u, .. } = plan {
            single_bands
                .iter()
                .map(|b| b.precompute_nearest_x(u))
                .collect()
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };

    let widened_planes: Vec<Vec<f32>> = match plan_separable_conv_scale(plan, style.resample) {
        Some((sx, sy)) => srcs[..nb]
            .iter()
            .map(|s| widened_plane(plan, s, style.resample, sx, sy))
            .collect(),
        None => Vec::new(),
    };

    let sample_row = |py: usize, band_rows: &mut [[f32; N]]| {
        match (style.resample, all_clean) {
            (
                ResampleMode::Bilinear | ResampleMode::Cubic | ResampleMode::CubicSpline | ResampleMode::Lanczos,
                _,
            ) if !widened_planes.is_empty() => {
                for b in 0..nb {
                    band_rows[b].copy_from_slice(&widened_planes[b][py * N..(py + 1) * N]);
                }
            }
            (ResampleMode::Bilinear, true) => {
                if let CoordPlan::Separable1D { u, v, .. } = plan
                    && all_single
                {
                    let vy = v[py];
                    for b in 0..nb {
                        single_bands[b].sample_bilinear_row_f32(u, vy, &mut band_rows[b]);
                    }
                    return;
                }
                for_each_pixel_in_row(plan, py, |px, u, v| {
                    for b in 0..nb {
                        band_rows[b][px] = sample_bilinear::<true>(&srcs[b], u, v);
                    }
                });
            }
            (ResampleMode::Bilinear, false) => {
                for_each_pixel_in_row(plan, py, |px, u, v| {
                    for b in 0..nb {
                        band_rows[b][px] = sample_bilinear::<false>(&srcs[b], u, v);
                    }
                });
            }
            (ResampleMode::Nearest, true) => {
                if let CoordPlan::Separable1D { v, .. } = plan
                    && !nearest_x_idxs.is_empty()
                {
                    let vy = v[py];
                    for b in 0..nb {
                        single_bands[b].sample_nearest_row_f32(
                            &nearest_x_idxs[b],
                            vy,
                            &mut band_rows[b],
                        );
                    }
                    return;
                }
                for_each_pixel_in_row(plan, py, |px, u, v| {
                    for b in 0..nb {
                        band_rows[b][px] = sample_nearest::<true>(&srcs[b], u, v);
                    }
                });
            }
            (ResampleMode::Nearest, false) => {
                for_each_pixel_in_row(plan, py, |px, u, v| {
                    for b in 0..nb {
                        band_rows[b][px] = sample_nearest::<false>(&srcs[b], u, v);
                    }
                });
            }
            (ResampleMode::Cubic, _) => {
                for_each_pixel_in_row(plan, py, |px, u, v| {
                    for b in 0..nb {
                        band_rows[b][px] = sample_cubic(&srcs[b], u, v);
                    }
                });
            }
            (other, _) => {
                let (scale_x, scale_y) = coord_plan_scale(plan);
                for_each_pixel_in_row(plan, py, |px, u, v| {
                    for b in 0..nb {
                        band_rows[b][px] =
                            sample_general_unwidened(&srcs[b], u, v, scale_x, scale_y, other);
                    }
                });
            }
        }
    };

    let mut band_rows = vec![[0.0f32; N]; nb];
    let mut expr_scratch: Vec<[f32; N]> = Vec::new();
    let eval_masked_row = |py: usize,
                           band_rows: &[[f32; N]],
                           expr_scratch: &mut Vec<[f32; N]>,
                           out_row: &mut [f32; N]| {
        prog.eval_row_with_scratch::<N>(band_rows, expr_scratch, out_row);
        if mask_oob {
            for_each_pixel_in_row(plan, py, |px, u, v| {
                if !BandSource::dims_contain_sample(ifd_dims.0 as i32, ifd_dims.1 as i32, u, v) {
                    out_row[px] = f32::NAN;
                }
            });
        }
    };

    render_single_from_rows::<N, false>(style, |py, out_row| {
        sample_row(py, &mut band_rows);
        eval_masked_row(py, &band_rows, &mut expr_scratch, out_row);
    })
}

fn render_expr_vm_halo<const N: usize>(
    plan: &CoordPlan<N>,
    srcs: &[BandSource<'_>],
    prog: &ExprProgram,
    style: &SingleBandStyle,
    ifd_dims: (u32, u32),
    halo: usize,
    mask_oob: bool,
) -> Bytes {
    let nb = srcs.len();
    let pad = N + 2 * halo;
    let plane_len = pad * pad;
    let out_len = N * N;

    let (mut halo_planes, mut out_plane) = SCRATCH.with(|cell| {
        let mut guard = cell.borrow_mut();
        (
            std::mem::take(&mut guard.expr_halo_planes),
            std::mem::take(&mut guard.expr_out_plane),
        )
    });

    if halo_planes.len() < nb * plane_len {
        halo_planes.resize(nb * plane_len, 0.0);
    }
    if out_plane.len() < out_len {
        out_plane.resize(out_len, 0.0);
    }

    for (b, src) in srcs.iter().enumerate() {
        let dst = &mut halo_planes[b * plane_len..(b + 1) * plane_len];
        super::dem::sample_halo_plane_into::<N>(plan, src, style.resample, halo, dst);
    }

    let plane_refs: Vec<&[f32]> = (0..nb)
        .map(|b| &halo_planes[b * plane_len..(b + 1) * plane_len])
        .collect();
    prog.eval_plane_with_halo(&plane_refs, pad, pad, &mut out_plane[..out_len]);

    if mask_oob {
        for py in 0..N {
            let row_off = py * N;
            for_each_pixel_in_row(plan, py, |px, u, v| {
                if !BandSource::dims_contain_sample(ifd_dims.0 as i32, ifd_dims.1 as i32, u, v) {
                    out_plane[row_off + px] = f32::NAN;
                }
            });
        }
    }

    let bytes = render_plane_single::<N>(&out_plane[..out_len], style);

    SCRATCH.with(|cell| {
        let mut guard = cell.borrow_mut();
        guard.expr_halo_planes = halo_planes;
        guard.expr_out_plane = out_plane;
    });

    bytes
}

#[cfg(test)]
mod tests {
    use cogzilla_codec::{AlignedF32Slab, BandData, BlockStats, DecodedBand};

    use super::*;
    use crate::colormap::ColormapName;

    fn make_f32_band(w: u32, h: u32, f: impl Fn(u32, u32) -> f32) -> DecodedBand {
        let mut slab = AlignedF32Slab::filled((w * h) as usize, 0.0);
        let dst = slab.as_mut_slice();
        let mut all_nodata = true;
        let mut no_nodata = true;
        let mut min = f32::INFINITY;
        let mut max = f32::NEG_INFINITY;
        for r in 0..h {
            for c in 0..w {
                let v = f(c, r);
                dst[(r * w + c) as usize] = v;
                if v.is_nan() {
                    no_nodata = false;
                } else {
                    all_nodata = false;
                    min = min.min(v);
                    max = max.max(v);
                }
            }
        }
        DecodedBand {
            width: w,
            height: h,
            data: BandData::F32(slab),
            stats: BlockStats {
                all_nodata,
                no_nodata,
                min,
                max,
            },
        }
    }

    fn single_src<'a>(b: &'a [Option<&'a DecodedBand>; 1]) -> BandSource<'a> {
        let d = b[0].expect("present block");
        BandSource::new(d.width, d.height, d.width, d.height, 0, 0, 1, 1, b)
    }

    fn all_nodata_src<'a>(w: u32, h: u32, empty: &'a [Option<&'a DecodedBand>; 1]) -> BandSource<'a> {
        BandSource::new(w, h, w, h, 0, 0, 1, 1, empty)
    }

    fn sep_plan<const N: usize>(
        (u0, du): (f32, f32),
        (v0, dv): (f32, f32),
        ifd_w: i32,
        ifd_h: i32,
    ) -> CoordPlan<N> {
        let u: Box<[f32; N]> = Box::new(std::array::from_fn(|i| u0 + (i as f32) * du));
        let v: Box<[f32; N]> = Box::new(std::array::from_fn(|i| v0 + (i as f32) * dv));
        let min_u = u.iter().copied().fold(f32::INFINITY, f32::min);
        let max_u = u.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let min_v = v.iter().copied().fold(f32::INFINITY, f32::min);
        let max_v = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let all_in_bounds = min_u >= 0.0 && max_u < ifd_w as f32 && min_v >= 0.0 && max_v < ifd_h as f32;
        CoordPlan::Separable1D {
            u,
            v,
            src_min_col: min_u.floor() as i32,
            src_max_col: max_u.ceil() as i32,
            src_min_row: min_v.floor() as i32,
            src_max_row: max_v.ceil() as i32,
            all_in_bounds,
        }
    }

    fn exact_plan_from_sep<const N: usize>(plan: &CoordPlan<N>) -> CoordPlan<N> {
        match plan {
            CoordPlan::Separable1D {
                u,
                v,
                src_min_col,
                src_max_col,
                src_min_row,
                src_max_row,
                all_in_bounds,
            } => {
                let mut eu = vec![0.0f32; N * N];
                let mut ev = vec![0.0f32; N * N];
                for py in 0..N {
                    for px in 0..N {
                        eu[py * N + px] = u[px];
                        ev[py * N + px] = v[py];
                    }
                }
                CoordPlan::Exact2D {
                    u: eu.into_boxed_slice(),
                    v: ev.into_boxed_slice(),
                    src_min_col: *src_min_col,
                    src_max_col: *src_max_col,
                    src_min_row: *src_min_row,
                    src_max_row: *src_max_row,
                    all_in_bounds: *all_in_bounds,
                }
            }
            _ => panic!("expected Separable1D"),
        }
    }

    fn raw_f32_style(resample: ResampleMode) -> SingleBandStyle {
        SingleBandStyle {
            rescale_min: 0.0,
            rescale_max: 1.0,
            colormap: ColormapName::Grayscale,
            resample,
            format: OutputFormat::RawF32,
        }
    }

    fn decode_f32_plane(bytes: &[u8]) -> Vec<f32> {
        assert_eq!(bytes.len() % 4, 0);
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    #[test]
    fn render_plane_single_selects_opaque_vs_transparent_png_and_preserves_raw_f32() {
        const N: usize = 8;
        let clean_plane: Vec<f32> = (0..N * N).map(|i| i as f32).collect();
        let mut dirty_plane = clean_plane.clone();
        dirty_plane[13] = f32::NAN;

        let png_style = SingleBandStyle::default().rescale(0.0, 63.0).format(OutputFormat::Png);
        let clean_png = render_plane_single::<N>(&clean_plane, &png_style);
        let dirty_png = render_plane_single::<N>(&dirty_plane, &png_style);

        // PNG signature + IHDR color type at byte offset 25 (0 = Greyscale opaque, 4 = Greyscale+Alpha).
        assert_eq!(&clean_png[..8], b"\x89PNG\r\n\x1a\n");
        assert_eq!(&dirty_png[..8], b"\x89PNG\r\n\x1a\n");
        assert_eq!(clean_png[25], 0, "clean grayscale PNG should be opaque L (color type 0)");
        assert_eq!(dirty_png[25], 4, "NaN grayscale PNG should be LA (color type 4)");

        let raw_bytes = render_plane_single::<N>(&dirty_plane, &raw_f32_style(ResampleMode::Nearest));
        let raw_vals = decode_f32_plane(&raw_bytes);
        assert_eq!(raw_vals.len(), N * N);
        for i in 0..N * N {
            if i == 13 {
                assert!(raw_vals[i].is_nan());
            } else {
                assert_eq!(raw_vals[i], dirty_plane[i]);
            }
        }
    }

    #[test]
    fn render_bandmath_all_arities_and_nodata_short_circuit() {
        const N: usize = 8;
        let b0 = make_f32_band(16, 16, |c, r| 0.2 + 0.02 * c as f32 + 0.01 * r as f32);
        let b1 = make_f32_band(16, 16, |c, r| 0.1 + 0.01 * c as f32 + 0.02 * r as f32);
        let b2 = make_f32_band(16, 16, |c, r| 0.05 + 0.005 * (c + r) as f32);
        let b3 = make_f32_band(16, 16, |_c, r| 0.15 + 0.01 * r as f32);
        let s0_blk = [Some(&b0)];
        let s1_blk = [Some(&b1)];
        let s2_blk = [Some(&b2)];
        let s3_blk = [Some(&b3)];
        let srcs = [
            single_src(&s0_blk),
            single_src(&s1_blk),
            single_src(&s2_blk),
            single_src(&s3_blk),
        ];

        let plan = sep_plan::<N>((1.0, 1.0), (2.0, 1.0), 16, 16);
        let style = raw_f32_style(ResampleMode::Nearest);

        // 1-band (Db)
        let db_out = decode_f32_plane(&render_bandmath(&plan, &srcs[..1], SpectralExpr::Db, &style));
        let db_direct = decode_f32_plane(&render_bandmath1(&plan, &srcs[0], SpectralExpr::Db, &style));
        assert_eq!(db_out, db_direct);
        for py in 0..N {
            for px in 0..N {
                let v0 = 0.2 + 0.02 * (px + 1) as f32 + 0.01 * (py + 2) as f32;
                let want = SpectralExpr::Db.eval1(v0);
                assert!((db_out[py * N + px] - want).abs() < 1e-5);
            }
        }

        // 2-band (NormalizedDiff, Savi, Ratio, Diff)
        for expr in [
            SpectralExpr::NormalizedDiff,
            SpectralExpr::Savi,
            SpectralExpr::Ratio,
            SpectralExpr::Diff,
        ] {
            let out = decode_f32_plane(&render_bandmath(&plan, &srcs[..2], expr, &style));
            let direct = decode_f32_plane(&render_bandmath2(
                &plan,
                &[single_src(&s0_blk), single_src(&s1_blk)],
                expr,
                &style,
            ));
            assert_eq!(out, direct);
            for py in 0..N {
                for px in 0..N {
                    let v0 = 0.2 + 0.02 * (px + 1) as f32 + 0.01 * (py + 2) as f32;
                    let v1 = 0.1 + 0.01 * (px + 1) as f32 + 0.02 * (py + 2) as f32;
                    let want = expr.eval2(v0, v1);
                    assert!((out[py * N + px] - want).abs() < 1e-5, "{expr:?} mismatch");
                }
            }
        }

        // 3-band (Evi)
        let evi_out = decode_f32_plane(&render_bandmath(&plan, &srcs[..3], SpectralExpr::Evi, &style));
        let evi_direct = decode_f32_plane(&render_bandmath3(
            &plan,
            &[single_src(&s0_blk), single_src(&s1_blk), single_src(&s2_blk)],
            SpectralExpr::Evi,
            &style,
        ));
        assert_eq!(evi_out, evi_direct);
        for py in 0..N {
            for px in 0..N {
                let v0 = 0.2 + 0.02 * (px + 1) as f32 + 0.01 * (py + 2) as f32;
                let v1 = 0.1 + 0.01 * (px + 1) as f32 + 0.02 * (py + 2) as f32;
                let v2 = 0.05 + 0.005 * (px + 1 + py + 2) as f32;
                assert!((evi_out[py * N + px] - SpectralExpr::Evi.eval3(v0, v1, v2)).abs() < 1e-5);
            }
        }

        // 4-band (Bsi)
        let bsi_out = decode_f32_plane(&render_bandmath(&plan, &srcs[..4], SpectralExpr::Bsi, &style));
        let bsi_direct = decode_f32_plane(&render_bandmath4(&plan, &srcs, SpectralExpr::Bsi, &style));
        assert_eq!(bsi_out, bsi_direct);
        for py in 0..N {
            for px in 0..N {
                let v0 = 0.2 + 0.02 * (px + 1) as f32 + 0.01 * (py + 2) as f32;
                let v1 = 0.1 + 0.01 * (px + 1) as f32 + 0.02 * (py + 2) as f32;
                let v2 = 0.05 + 0.005 * (px + 1 + py + 2) as f32;
                let v3 = 0.15 + 0.01 * (py + 2) as f32;
                assert!(
                    (bsi_out[py * N + px] - SpectralExpr::Bsi.eval4(v0, v1, v2, v3)).abs() < 1e-5
                );
            }
        }

        // All-nodata short-circuit returns all-NaN RawF32 tile.
        let empty_blk: [Option<&DecodedBand>; 1] = [None];
        let nd_src = all_nodata_src(16, 16, &empty_blk);
        let empty_out = decode_f32_plane(&render_bandmath2(
            &plan,
            &[single_src(&s0_blk), nd_src],
            SpectralExpr::NormalizedDiff,
            &style,
        ));
        assert_eq!(empty_out.len(), N * N);
        assert!(empty_out.iter().all(|v| v.is_nan()));
    }

    #[test]
    fn render_bandmath2_simd_separable_matches_scalar_exact2d_and_propagates_nan() {
        const N: usize = 16;
        let b0 = make_f32_band(64, 64, |c, r| 1.0 + 0.05 * c as f32 + 0.03 * r as f32);
        let b1 = make_f32_band(64, 64, |c, r| 0.5 + 0.02 * c as f32 + 0.04 * r as f32);
        let s0_blk = [Some(&b0)];
        let s1_blk = [Some(&b1)];

        // Sub-pixel offsets to exercise SingleBlockRef AVX2/NEON bilinear and nearest fast paths.
        let sep = sep_plan::<N>((2.35, 1.0), (3.65, 1.0), 64, 64);
        let exact = exact_plan_from_sep(&sep);

        for mode in [
            ResampleMode::Nearest,
            ResampleMode::Bilinear,
            ResampleMode::Cubic,
            ResampleMode::Average,
        ] {
            let style = raw_f32_style(mode);
            let out_sep = decode_f32_plane(&render_bandmath2(
                &sep,
                &[single_src(&s0_blk), single_src(&s1_blk)],
                SpectralExpr::NormalizedDiff,
                &style,
            ));
            let out_exact = decode_f32_plane(&render_bandmath2(
                &exact,
                &[single_src(&s0_blk), single_src(&s1_blk)],
                SpectralExpr::NormalizedDiff,
                &style,
            ));
            let tol = if mode == ResampleMode::Nearest { 0.0 } else { 1e-5 };
            for i in 0..N * N {
                assert!(
                    (out_sep[i] - out_exact[i]).abs() <= tol,
                    "{mode:?} idx {i}: sep={} vs exact={}",
                    out_sep[i],
                    out_exact[i]
                );
            }
        }

        // Downsampling plan (scale = 3.0) exercises widened_plane separable convolution (clean & dirty).
        let downsample = sep_plan::<N>((4.0, 3.0), (4.0, 3.0), 64, 64);
        let b0_dirty = make_f32_band(64, 64, |c, r| {
            if c == 10 && r == 10 {
                f32::NAN
            } else {
                1.0 + 0.05 * c as f32 + 0.03 * r as f32
            }
        });
        let s0_dirty = [Some(&b0_dirty)];
        for mode in [ResampleMode::Bilinear, ResampleMode::Lanczos] {
            let style = raw_f32_style(mode);
            let clean_out = decode_f32_plane(&render_bandmath2(
                &downsample,
                &[single_src(&s0_blk), single_src(&s1_blk)],
                SpectralExpr::NormalizedDiff,
                &style,
            ));
            assert!(clean_out.iter().all(|v| v.is_finite()));

            let dirty_out = decode_f32_plane(&render_bandmath2(
                &downsample,
                &[single_src(&s0_dirty), single_src(&s1_blk)],
                SpectralExpr::NormalizedDiff,
                &style,
            ));
            assert!(dirty_out.iter().any(|v| v.is_finite()));
        }

        // Dirty nearest: NaN in band 0 propagates to NaN at the exact pixel.
        let near_plan = sep_plan::<N>((8.0, 1.0), (8.0, 1.0), 64, 64);
        let dirty_near = decode_f32_plane(&render_bandmath2(
            &near_plan,
            &[single_src(&s0_dirty), single_src(&s1_blk)],
            SpectralExpr::NormalizedDiff,
            &raw_f32_style(ResampleMode::Nearest),
        ));
        // Pixel (2, 2) samples (10.0, 10.0) -> col 10, row 10 which is NaN.
        assert!(dirty_near[2 * N + 2].is_nan());
        assert!(dirty_near[0].is_finite());
    }

    #[test]
    fn render_sar_rgb_outputs_db_planes_rgba_and_png() {
        const N: usize = 8;
        // Include a zero-power pixel at (1, 1) to verify <= 0 -> NaN -> transparent RGBA.
        let vv = make_f32_band(32, 32, |c, r| {
            if c == 1 && r == 1 {
                0.0
            } else {
                0.01 * (1 + c + r) as f32
            }
        });
        let vh = make_f32_band(32, 32, |c, r| 0.002 * (1 + c + r) as f32);
        let vv_blk = [Some(&vv)];
        let vh_blk = [Some(&vh)];
        let plan = sep_plan::<N>((0.0, 1.0), (0.0, 1.0), 32, 32);

        let raw_style = RgbStyle {
            rescale_min: [-25.0, -30.0, 0.0],
            rescale_max: [0.0, -5.0, 15.0],
            resample: ResampleMode::Nearest,
            format: OutputFormat::RawF32,
        };
        let raw = render_sar_rgb(&plan, &[single_src(&vv_blk), single_src(&vh_blk)], &raw_style);
        let vals = decode_f32_plane(&raw);
        assert_eq!(vals.len(), 3 * N * N);

        let stride = N * N;
        for py in 0..N {
            for px in 0..N {
                let idx = py * N + px;
                let (r, g, b) = (vals[idx], vals[stride + idx], vals[2 * stride + idx]);
                if px == 1 && py == 1 {
                    assert!(r.is_nan() && b.is_nan());
                } else {
                    let p_vv = 0.01 * (1 + px + py) as f32;
                    let p_vh = 0.002 * (1 + px + py) as f32;
                    let want_vv = fast_db_from_power(p_vv);
                    let want_vh = fast_db_from_power(p_vh);
                    assert_eq!(r, want_vv);
                    assert_eq!(g, want_vh);
                    assert_eq!(b, want_vv - want_vh);
                }
            }
        }

        // RawRgba: zero-power pixel (1, 1) must be [0, 0, 0, 0]; valid pixels must have alpha 255.
        let rgba_style = RgbStyle {
            format: OutputFormat::RawRgba,
            ..raw_style
        };
        let rgba = render_sar_rgb(&plan, &[single_src(&vv_blk), single_src(&vh_blk)], &rgba_style);
        assert_eq!(rgba.len(), N * N * 4);
        let bad_off = (N + 1) * 4;
        assert_eq!(&rgba[bad_off..bad_off + 4], &[0, 0, 0, 0]);
        assert_eq!(rgba[3], 255);

        // Png: valid RGBA PNG signature & color type 6.
        let png_style = RgbStyle {
            format: OutputFormat::Png,
            ..raw_style
        };
        let png = render_sar_rgb(&plan, &[single_src(&vv_blk), single_src(&vh_blk)], &png_style);
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        assert_eq!(png[25], 6);

        // Widened downsampling path (scale = 3.0) with Bilinear.
        let ds_plan = sep_plan::<N>((2.0, 3.0), (2.0, 3.0), 32, 32);
        let ds_raw = render_sar_rgb(
            &ds_plan,
            &[single_src(&vv_blk), single_src(&vh_blk)],
            &RgbStyle {
                resample: ResampleMode::Bilinear,
                ..raw_style
            },
        );
        assert_eq!(ds_raw.len(), 3 * N * N * 4);

        // All-nodata short-circuit.
        let empty_blk: [Option<&DecodedBand>; 1] = [None];
        let nd_out = decode_f32_plane(&render_sar_rgb(
            &plan,
            &[all_nodata_src(32, 32, &empty_blk), single_src(&vh_blk)],
            &raw_style,
        ));
        assert_eq!(nd_out.len(), 3 * N * N);
        assert!(nd_out.iter().all(|v| v.is_nan()));
    }

    #[test]
    fn render_expr_vm_pointwise_matches_bandmath_and_handles_where_and_oob() {
        const N: usize = 8;
        let b0 = make_f32_band(32, 32, |c, r| 0.3 + 0.02 * c as f32 + 0.01 * r as f32);
        let b1 = make_f32_band(32, 32, |c, r| 0.1 + 0.01 * c as f32 + 0.02 * r as f32);
        let s0_blk = [Some(&b0)];
        let s1_blk = [Some(&b1)];

        let sep = sep_plan::<N>((1.25, 1.0), (2.75, 1.0), 32, 32);
        let exact = exact_plan_from_sep(&sep);
        let prog = ExprProgram::compile("(b1 - b2) / (b1 + b2)").expect("valid ndvi expr");

        for mode in [ResampleMode::Nearest, ResampleMode::Bilinear, ResampleMode::Cubic] {
            let style = raw_f32_style(mode);
            let vm_sep = decode_f32_plane(&render_expr_vm(
                &sep,
                &[single_src(&s0_blk), single_src(&s1_blk)],
                &prog,
                &style,
                (32, 32),
            ));
            let vm_exact = decode_f32_plane(&render_expr_vm(
                &exact,
                &[single_src(&s0_blk), single_src(&s1_blk)],
                &prog,
                &style,
                (32, 32),
            ));
            let bm = decode_f32_plane(&render_bandmath2(
                &sep,
                &[single_src(&s0_blk), single_src(&s1_blk)],
                SpectralExpr::NormalizedDiff,
                &style,
            ));
            for i in 0..N * N {
                assert!((vm_sep[i] - bm[i]).abs() < 1e-5, "{mode:?} vm vs bandmath idx {i}");
                assert!((vm_sep[i] - vm_exact[i]).abs() < 1e-5, "{mode:?} sep vs exact idx {i}");
            }
        }

        // All-nodata short-circuit when !contains_where(), vs non-short-circuit when contains_where().
        let empty_blk: [Option<&DecodedBand>; 1] = [None];
        let nd_src = all_nodata_src(32, 32, &empty_blk);
        let style = raw_f32_style(ResampleMode::Nearest);

        let no_where = ExprProgram::compile("b1 + 1.0").expect("valid expr");
        let nd_out = decode_f32_plane(&render_expr_vm(&sep, &[nd_src], &no_where, &style, (32, 32)));
        assert!(nd_out.iter().all(|v| v.is_nan()));

        let with_where = ExprProgram::compile("where(isnan(b1), 42.0, b1)").expect("valid where");
        let nd_src2 = all_nodata_src(32, 32, &empty_blk);
        let where_out =
            decode_f32_plane(&render_expr_vm(&sep, &[nd_src2], &with_where, &style, (32, 32)));
        assert!(where_out.iter().all(|&v| v == 42.0));

        // Partially out-of-bounds plan: u spans -2.0..=5.0, v spans 0.5..=7.5 on 32x32 IFD.
        // Columns px=0 (u=-2.0) and px=1 (u=-1.0) are out of bounds and must be masked to NaN.
        let oob_plan = sep_plan::<N>((-2.0, 1.0), (0.5, 1.0), 32, 32);
        let const_prog = ExprProgram::compile("7.5").expect("valid const");
        let const_out =
            decode_f32_plane(&render_expr_vm(&oob_plan, &[], &const_prog, &style, (32, 32)));
        for py in 0..N {
            for px in 0..N {
                let v = const_out[py * N + px];
                if px < 2 {
                    assert!(v.is_nan(), "zero-band OOB pixel ({px},{py}) must be NaN, got {v}");
                } else {
                    assert_eq!(v, 7.5, "zero-band in-bounds pixel ({px},{py})");
                }
            }
        }

        let nd_src3 = all_nodata_src(32, 32, &empty_blk);
        let where_oob = decode_f32_plane(&render_expr_vm(
            &oob_plan,
            &[nd_src3],
            &with_where,
            &style,
            (32, 32),
        ));
        for py in 0..N {
            for px in 0..N {
                let v = where_oob[py * N + px];
                if px < 2 {
                    assert!(v.is_nan(), "where OOB pixel ({px},{py}) must be NaN, got {v}");
                } else {
                    assert_eq!(v, 42.0, "where in-bounds pixel ({px},{py})");
                }
            }
        }
    }

    #[test]
    fn render_expr_vm_halo_evaluates_focal_and_sobel_and_masks_oob() {
        const N: usize = 8;
        // Linear ramp z(c, r) = 2*c + 3*r on 32x32 band.
        let ramp = make_f32_band(32, 32, |c, r| 2.0 * c as f32 + 3.0 * r as f32);
        let ramp_blk = [Some(&ramp)];
        let plan = sep_plan::<N>((4.0, 1.0), (5.0, 1.0), 32, 32);
        let style = raw_f32_style(ResampleMode::Nearest);

        // focal_mean of a linear ramp is exact at every interior pixel.
        let mean_prog = ExprProgram::compile("focal_mean(b1, 1)").expect("valid focal_mean");
        assert_eq!(mean_prog.halo_pixels(), 1);
        let mean_out = decode_f32_plane(&render_expr_vm(
            &plan,
            &[single_src(&ramp_blk)],
            &mean_prog,
            &style,
            (32, 32),
        ));
        for py in 0..N {
            for px in 0..N {
                let want = 2.0 * (px + 4) as f32 + 3.0 * (py + 5) as f32;
                assert!(
                    (mean_out[py * N + px] - want).abs() < 1e-4,
                    "focal_mean ({px},{py}): got {}, want {want}",
                    mean_out[py * N + px]
                );
            }
        }

        // Sobel dx and dy of 2*c + 3*r must be exact 2.0 and 3.0.
        let dx_prog = ExprProgram::compile("dx(b1)").expect("valid dx");
        let dy_prog = ExprProgram::compile("dy(b1)").expect("valid dy");
        let dx_out = decode_f32_plane(&render_expr_vm(
            &plan,
            &[single_src(&ramp_blk)],
            &dx_prog,
            &style,
            (32, 32),
        ));
        let dy_out = decode_f32_plane(&render_expr_vm(
            &plan,
            &[single_src(&ramp_blk)],
            &dy_prog,
            &style,
            (32, 32),
        ));
        assert!(dx_out.iter().all(|&v| (v - 2.0).abs() < 1e-4));
        assert!(dy_out.iter().all(|&v| (v - 3.0).abs() < 1e-4));

        // Halo expression with where() and partially OOB plan masks OOB pixels to NaN.
        let oob_plan = sep_plan::<N>((-2.0, 1.0), (2.0, 1.0), 32, 32);
        let halo_where =
            ExprProgram::compile("where(isnan(focal_max(b1, 1)), 99.0, focal_max(b1, 1))")
                .expect("valid halo where");
        let oob_out = decode_f32_plane(&render_expr_vm(
            &oob_plan,
            &[single_src(&ramp_blk)],
            &halo_where,
            &style,
            (32, 32),
        ));
        for py in 0..N {
            for px in 0..N {
                let v = oob_out[py * N + px];
                if px < 2 {
                    // u = -2.0 (px=0) and u = -1.0 (px=1) are outside [-0.5, 31.5].
                    assert!(v.is_nan(), "halo OOB pixel ({px},{py}) must be NaN, got {v}");
                } else {
                    assert!(v.is_finite(), "halo in-bounds pixel ({px},{py}) should be finite");
                }
            }
        }
    }
}

