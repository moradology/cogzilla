//! Fused spectral band-math, SAR RGB, and expression-VM tile renderers.

use bytes::Bytes;
use cogzilla_proj::CoordPlan;

use crate::bandmath::{SpectralExpr, fast_db_from_power};
#[cfg(feature = "expr-vm")]
use crate::expr_vm::{PointwiseProgram, Program, RowScratch};
use crate::source::BandSource;

#[cfg(feature = "expr-vm")]
use super::SCRATCH;
#[cfg(not(target_arch = "wasm32"))]
use super::sample_bilinear;
use super::single_band::render_single_from_rows;
use super::{
    OutputFormat, PlanScale, ResampleMode, RgbStyle, SingleBandStyle, SingleBlockRef,
    WidenedSampler, coord_plan_scale, empty_tile_bytes, for_each_pixel_in_row,
    plan_separable_conv_scale, plan_widened_scale, sample_cubic, sample_general_unwidened,
    sample_nearest, widened_plane,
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

/// Encode a precomputed single-band `N x N` plane (non-finite = no data, see [`widened_plane`]). A
/// fully valid PNG is written opaque (grey or indexed without transparency), as the clean
/// specialised samplers do; everything else goes through the non-clean row encoder.
pub(super) fn render_plane_single<const N: usize>(plane: &[f32], style: &SingleBandStyle) -> Bytes {
    let copy_row = |py: usize, row_f32: &mut [f32; N]| {
        row_f32.copy_from_slice(&plane[py * N..(py + 1) * N]);
    };
    if matches!(style.format, OutputFormat::Png) && plane.iter().all(|v| v.is_finite()) {
        render_single_from_rows::<N, true>(style, copy_row)
    } else {
        render_single_from_rows::<N, false>(style, copy_row)
    }
}

// Only wasm trades the fused native fallback for one sampler per tile width.
#[cfg(target_arch = "wasm32")]
#[cfg_attr(target_arch = "wasm32", inline(never))]
fn sample_band_row<const N: usize>(
    plan: &CoordPlan<N>,
    py: usize,
    src: &BandSource<'_>,
    mode: ResampleMode,
    clean: bool,
    row: &mut [f32; N],
) {
    use super::sample_bilinear_outlined;
    match (mode, clean) {
        (ResampleMode::Bilinear, true) => for_each_pixel_in_row(plan, py, |px, u, v| {
            row[px] = sample_bilinear_outlined::<true>(src, u, v);
        }),
        (ResampleMode::Bilinear, false) => for_each_pixel_in_row(plan, py, |px, u, v| {
            row[px] = sample_bilinear_outlined::<false>(src, u, v);
        }),
        (ResampleMode::Nearest, true) => for_each_pixel_in_row(plan, py, |px, u, v| {
            row[px] = sample_nearest::<true>(src, u, v);
        }),
        (ResampleMode::Nearest, false) => for_each_pixel_in_row(plan, py, |px, u, v| {
            row[px] = sample_nearest::<false>(src, u, v);
        }),
        (ResampleMode::Cubic, _) => for_each_pixel_in_row(plan, py, |px, u, v| {
            row[px] = sample_cubic(src, u, v);
        }),
        (other, _) => {
            let scale = PlanScale::new(plan, other);
            for_each_pixel_in_row(plan, py, |px, u, v| {
                let (sx, sy) = scale.at(u, v);
                row[px] = sample_general_unwidened(src, u, v, sx, sy, other);
            });
        }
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
    let clean = srcs
        .into_iter()
        .all(super::clean_sampler(plan, style.resample));
    let eval_checked = |vals: [f32; B]| {
        if vals.iter().any(|v| v.is_nan()) {
            f32::NAN
        } else {
            eval(vals)
        }
    };

    match (style.resample, clean) {
        (
            mode @ (ResampleMode::Bilinear
            | ResampleMode::Cubic
            | ResampleMode::CubicSpline
            | ResampleMode::Lanczos),
            is_clean,
        ) if plan_separable_conv_scale(plan, mode).is_some() => {
            let (sx, sy) = coord_plan_scale(plan);
            let planes: [Vec<f32>; B] =
                std::array::from_fn(|i| widened_plane(plan, srcs[i], mode, sx, sy));
            return if is_clean {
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
            };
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
        }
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
        }
        _ => {}
    }

    #[cfg(target_arch = "wasm32")]
    {
        let mut band_rows = [[0.0; N]; B];
        let unchecked = clean
            && matches!(
                style.resample,
                ResampleMode::Nearest | ResampleMode::Bilinear
            );
        render_single_from_rows::<N, false>(style, |py, row| {
            for (src, band_row) in srcs.iter().zip(&mut band_rows) {
                sample_band_row(plan, py, src, style.resample, clean, band_row);
            }
            for px in 0..N {
                let vals = std::array::from_fn(|i| band_rows[i][px]);
                row[px] = if unchecked {
                    eval(vals)
                } else {
                    eval_checked(vals)
                };
            }
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    match (style.resample, clean) {
        (ResampleMode::Bilinear, true) => render_eval_fn(plan, style, |u, v| {
            eval(std::array::from_fn(|i| {
                sample_bilinear::<true>(srcs[i], u, v)
            }))
        }),
        (ResampleMode::Bilinear, false) => render_eval_fn(plan, style, |u, v| {
            eval_checked(std::array::from_fn(|i| {
                sample_bilinear::<false>(srcs[i], u, v)
            }))
        }),
        (ResampleMode::Nearest, true) => render_eval_fn(plan, style, |u, v| {
            eval(std::array::from_fn(|i| {
                sample_nearest::<true>(srcs[i], u, v)
            }))
        }),
        (ResampleMode::Nearest, false) => render_eval_fn(plan, style, |u, v| {
            eval_checked(std::array::from_fn(|i| {
                sample_nearest::<false>(srcs[i], u, v)
            }))
        }),
        (ResampleMode::Cubic, _) => render_eval_fn(plan, style, |u, v| {
            eval_checked(std::array::from_fn(|i| sample_cubic(srcs[i], u, v)))
        }),
        (other, _) => {
            let scale = PlanScale::new(plan, other);
            render_eval_fn(plan, style, |u, v| {
                let (scale_x, scale_y) = scale.at(u, v);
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
    debug_assert_eq!(src.origin(), plan.origin());
    render_nband_eval(plan, [src], style, |[a]| expr.eval1(a))
}

/// Fused Dual-Pol SAR False-Color RGB kernel (`[VV, VH]` linear power -> `[VV_dB, VH_dB, VV_dB - VH_dB]`).
pub fn render_sar_rgb<const N: usize>(
    plan: &CoordPlan<N>,
    srcs: &[BandSource<'_>; 2],
    style: &RgbStyle,
) -> Bytes {
    debug_assert!(srcs.iter().all(|src| src.origin() == plan.origin()));
    if srcs[0].all_nodata() || srcs[1].all_nodata() {
        return empty_tile_bytes(N as u32, style.format, 3);
    }
    let clean = srcs.iter().all(super::clean_sampler(plan, style.resample));

    let ramps = style.ramps();
    let scale = PlanScale::new(plan, style.resample);
    let (scale_x, scale_y) = scale.mean;
    let widen = style.resample != ResampleMode::Nearest
        && plan_widened_scale(plan, style.resample).is_some();
    let wide = widen.then(|| {
        [
            WidenedSampler::new(style.resample, scale_x, scale_y),
            WidenedSampler::new(style.resample, scale_x, scale_y),
        ]
    });

    let sample_pair = |u: f32, v: f32| -> (f32, f32, f32) {
        let (scale_x, scale_y) = scale.at(u, v);
        let (w0, w1) = match &wide {
            Some(w) => (Some(&w[0]), Some(&w[1])),
            None => (None, None),
        };
        let vv = super::rgb::sample_band_with_widened(
            &srcs[0],
            u,
            v,
            style.resample,
            clean,
            w0,
            scale_x,
            scale_y,
        );
        let vh = super::rgb::sample_band_with_widened(
            &srcs[1],
            u,
            v,
            style.resample,
            clean,
            w1,
            scale_x,
            scale_y,
        );
        let vv_db = fast_db_from_power(vv);
        let vh_db = fast_db_from_power(vh);
        (vv_db, vh_db, vv_db - vh_db)
    };

    match style.format {
        OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64 => {
            super::rgb::encode_sampled_planes(plan, style.format, |_, _, u, v| {
                if matches!(style.format, OutputFormat::RawF64 | OutputFormat::NpyF64) {
                    let (scale_x, scale_y) = scale.at(u, v);
                    let [vv, vh] =
                        super::rgb::sample_bands_f64(srcs, u, v, scale_x, scale_y, style.resample)
                            .map(|p| if p > 0.0 { 10.0 * p.log10() } else { f64::NAN });
                    [vv, vh, vv - vh]
                } else {
                    let (r, g, b) = sample_pair(u, v);
                    [r, g, b].map(f64::from)
                }
            })
        }
        OutputFormat::Png
        | OutputFormat::Webp { .. }
        | OutputFormat::Avif { .. }
        | OutputFormat::Jxl { .. }
        | OutputFormat::Jpeg { .. }
        | OutputFormat::RawRgba => {
            super::rgb::encode_packed_rgb_rows::<N, true>(style.format, |py, row_rgba| {
                for_each_pixel_in_row(plan, py, |px, u, v| {
                    let (r, g, b) = sample_pair(u, v);
                    let off = px * 4;
                    if !r.is_finite() || !g.is_finite() {
                        row_rgba[off..off + 4].fill(0);
                    } else {
                        row_rgba[off] = ramps[0].apply_u8(r);
                        row_rgba[off + 1] = ramps[1].apply_u8(g);
                        row_rgba[off + 2] = ramps[2].apply_u8(b);
                        row_rgba[off + 3] = 255;
                    }
                });
            })
        }
    }
}

/// Fused 2-band spectral index kernel (NDVI, NDWI, NBR, SAVI, Ratio, Diff).
pub fn render_bandmath2<const N: usize>(
    plan: &CoordPlan<N>,
    srcs: &[BandSource<'_>; 2],
    expr: SpectralExpr,
    style: &SingleBandStyle,
) -> Bytes {
    debug_assert!(srcs.iter().all(|src| src.origin() == plan.origin()));
    render_nband_eval(plan, [&srcs[0], &srcs[1]], style, |[a, b]| expr.eval2(a, b))
}

/// Fused 3-band spectral index kernel (EVI).
pub fn render_bandmath3<const N: usize>(
    plan: &CoordPlan<N>,
    srcs: &[BandSource<'_>; 3],
    expr: SpectralExpr,
    style: &SingleBandStyle,
) -> Bytes {
    debug_assert!(srcs.iter().all(|src| src.origin() == plan.origin()));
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
    debug_assert!(srcs.iter().all(|src| src.origin() == plan.origin()));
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
    debug_assert!(srcs.iter().all(|src| src.origin() == plan.origin()));
    match expr.required_bands() {
        1 => render_bandmath1(plan, &srcs[0], expr, style),
        2 => render_nband_eval(plan, [&srcs[0], &srcs[1]], style, |[a, b]| expr.eval2(a, b)),
        3 => render_nband_eval(plan, [&srcs[0], &srcs[1], &srcs[2]], style, |[a, b, c]| {
            expr.eval3(a, b, c)
        }),
        4 => render_nband_eval(
            plan,
            [&srcs[0], &srcs[1], &srcs[2], &srcs[3]],
            style,
            |[a, b, c, d]| expr.eval4(a, b, c, d),
        ),
        _ => empty_tile_bytes(N as u32, style.format, 1),
    }
}

/// Evaluate an arbitrary compiled band-math program across any number of bands using the
/// scanline-vectorized [`PointwiseProgram::eval_row`] engine (for point-wise expressions) or
/// staged 2D halo plane evaluation (for [`Program::Spatial`]). `srcs[i]` feeds band slot `i`
/// (`prog.bands()[i]`); slots without a source read `NaN`.
#[cfg(feature = "expr-vm")]
pub fn render_expr_vm<const N: usize>(
    plan: &CoordPlan<N>,
    srcs: &[BandSource<'_>],
    prog: &Program,
    style: &SingleBandStyle,
    ifd_dims: (u32, u32),
) -> Bytes {
    debug_assert!(srcs.iter().all(|src| src.origin() == plan.origin()));
    if !srcs.is_empty() && prog.nan_strict() && srcs.iter().any(|s| s.all_nodata()) {
        return empty_tile_bytes(N as u32, style.format, 1);
    }
    let prog = match prog {
        Program::Pointwise(p) => p,
        Program::Spatial(_) => {
            let nb = srcs.len().min(prog.bands().len());
            return render_expr_vm_halo::<N>(plan, &srcs[..nb], prog, style, ifd_dims);
        }
    };
    render_expr_vm_rows::<N>(plan, srcs, prog, style, ifd_dims)
}

// Constant expressions can produce values outside the source. Skip the final
// centre mask only when every centre is known to be inside the requested IFD.
#[cfg(feature = "expr-vm")]
fn centres_inside<const N: usize>(plan: &CoordPlan<N>, (w, h): (u32, u32)) -> bool {
    plan.all_in_bounds()
        && plan
            .in_bounds_window(cogzilla_proj::FilterFootprint::Nearest, w, h)
            .is_some()
}

#[cfg(feature = "expr-vm")]
fn sample_extent(
    origin: cogzilla_proj::PlanOrigin,
    (w, h): (u32, u32),
) -> impl Fn(f32, f32) -> bool {
    let [left, right] = BandSource::limits(w as i32, origin.col);
    let [top, bottom] = BandSource::limits(h as i32, origin.row);
    move |u, v| u >= left && u <= right && v >= top && v <= bottom
}

#[cfg(feature = "expr-vm")]
fn render_expr_vm_rows<const N: usize>(
    plan: &CoordPlan<N>,
    srcs: &[BandSource<'_>],
    prog: &PointwiseProgram,
    style: &SingleBandStyle,
    ifd_dims: (u32, u32),
) -> Bytes {
    let slots = prog.bands().len();
    let nb = srcs.len().min(slots);
    let all_clean = srcs[..nb]
        .iter()
        .all(super::clean_sampler(plan, style.resample));

    let single_bands: Vec<SingleBlockRef<'_>> = if all_clean
        && matches!(
            style.resample,
            ResampleMode::Bilinear | ResampleMode::Nearest
        ) {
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
                ResampleMode::Bilinear
                | ResampleMode::Cubic
                | ResampleMode::CubicSpline
                | ResampleMode::Lanczos,
                _,
            ) if !widened_planes.is_empty() => {
                for b in 0..nb {
                    band_rows[b].copy_from_slice(&widened_planes[b][py * N..(py + 1) * N]);
                }
                return;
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
            }
            _ => {}
        }
        #[cfg(target_arch = "wasm32")]
        for (src, row) in srcs[..nb].iter().zip(band_rows) {
            sample_band_row(plan, py, src, style.resample, all_clean, row);
        }
        #[cfg(not(target_arch = "wasm32"))]
        match (style.resample, all_clean) {
            (ResampleMode::Bilinear, true) => {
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
                let scale = PlanScale::new(plan, other);
                for_each_pixel_in_row(plan, py, |px, u, v| {
                    let (scale_x, scale_y) = scale.at(u, v);
                    for b in 0..nb {
                        band_rows[b][px] =
                            sample_general_unwidened(&srcs[b], u, v, scale_x, scale_y, other);
                    }
                });
            }
        }
    };

    let mut band_rows = vec![[f32::NAN; N]; slots];
    let mut expr_scratch = RowScratch::<N>::new();
    let contains = sample_extent(plan.origin(), ifd_dims);
    let inside = centres_inside(plan, ifd_dims);
    render_single_from_rows::<N, false>(style, |py, out_row| {
        sample_row(py, &mut band_rows);
        prog.eval_row::<N>(&band_rows, &mut expr_scratch, out_row);
        if !inside {
            for_each_pixel_in_row(plan, py, |px, u, v| {
                if !contains(u, v) {
                    out_row[px] = f32::NAN;
                }
            });
        }
    })
}

#[cfg(feature = "expr-vm")]
fn render_expr_vm_halo<const N: usize>(
    plan: &CoordPlan<N>,
    srcs: &[BandSource<'_>],
    prog: &Program,
    style: &SingleBandStyle,
    ifd_dims: (u32, u32),
) -> Bytes {
    let halo = prog.halo();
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
    if prog
        .eval_plane(
            &plane_refs,
            rastermath::PlaneSize::new(pad, pad),
            &mut out_plane[..out_len],
        )
        .is_err()
    {
        // Fewer sources than band slots: every pixel is nodata.
        out_plane[..out_len].fill(f32::NAN);
    }

    if !centres_inside(plan, ifd_dims) {
        let contains = sample_extent(plan.origin(), ifd_dims);
        for py in 0..N {
            let row_off = py * N;
            for_each_pixel_in_row(plan, py, |px, u, v| {
                if !contains(u, v) {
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
mod tests;
