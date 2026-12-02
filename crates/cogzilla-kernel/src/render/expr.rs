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
        let (vv, vh) = match (style.resample, clean) {
            (
                ResampleMode::Bilinear | ResampleMode::Cubic | ResampleMode::CubicSpline | ResampleMode::Lanczos,
                _,
            ) if widen => match &wide {
                Some(w) => (w[0].sample(&srcs[0], u, v), w[1].sample(&srcs[1], u, v)),
                None => (f32::NAN, f32::NAN),
            },
            (ResampleMode::Cubic, _) => (
                sample_cubic(&srcs[0], u, v),
                sample_cubic(&srcs[1], u, v),
            ),
            (ResampleMode::Bilinear, true) => (
                sample_bilinear::<true>(&srcs[0], u, v),
                sample_bilinear::<true>(&srcs[1], u, v),
            ),
            (ResampleMode::Bilinear, false) => (
                sample_bilinear::<false>(&srcs[0], u, v),
                sample_bilinear::<false>(&srcs[1], u, v),
            ),
            (ResampleMode::Nearest, true) => (
                sample_nearest::<true>(&srcs[0], u, v),
                sample_nearest::<true>(&srcs[1], u, v),
            ),
            (ResampleMode::Nearest, false) => (
                sample_nearest::<false>(&srcs[0], u, v),
                sample_nearest::<false>(&srcs[1], u, v),
            ),
            (other, _) => (
                sample_general_unwidened(&srcs[0], u, v, scale_x, scale_y, other),
                sample_general_unwidened(&srcs[1], u, v, scale_x, scale_y, other),
            ),
        };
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

/// Evaluate an arbitrary compiled TiTiler `?expression=` bytecode program across any number of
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

