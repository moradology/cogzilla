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
    let all_in_bounds =
        min_u >= 0.0 && max_u < ifd_w as f32 && min_v >= 0.0 && max_v < ifd_h as f32;
    CoordPlan::Separable1D {
        origin: Default::default(),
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
            origin,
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
                origin: *origin,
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

    let png_style = SingleBandStyle::default()
        .rescale(0.0, 63.0)
        .format(OutputFormat::Png);
    let clean_png = render_plane_single::<N>(&clean_plane, &png_style);
    let dirty_png = render_plane_single::<N>(&dirty_plane, &png_style);

    // PNG signature + IHDR color type at byte offset 25 (0 = Greyscale opaque, 4 = Greyscale+Alpha).
    assert_eq!(&clean_png[..8], b"\x89PNG\r\n\x1a\n");
    assert_eq!(&dirty_png[..8], b"\x89PNG\r\n\x1a\n");
    assert_eq!(
        clean_png[25], 0,
        "clean grayscale PNG should be opaque L (color type 0)"
    );
    assert_eq!(
        dirty_png[25], 4,
        "NaN grayscale PNG should be LA (color type 4)"
    );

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
    let db_out = decode_f32_plane(&render_bandmath(
        &plan,
        &srcs[..1],
        SpectralExpr::Db,
        &style,
    ));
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
    let evi_out = decode_f32_plane(&render_bandmath(
        &plan,
        &srcs[..3],
        SpectralExpr::Evi,
        &style,
    ));
    let evi_direct = decode_f32_plane(&render_bandmath3(
        &plan,
        &[
            single_src(&s0_blk),
            single_src(&s1_blk),
            single_src(&s2_blk),
        ],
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
    let bsi_out = decode_f32_plane(&render_bandmath(
        &plan,
        &srcs[..4],
        SpectralExpr::Bsi,
        &style,
    ));
    let bsi_direct = decode_f32_plane(&render_bandmath4(&plan, &srcs, SpectralExpr::Bsi, &style));
    assert_eq!(bsi_out, bsi_direct);
    for py in 0..N {
        for px in 0..N {
            let v0 = 0.2 + 0.02 * (px + 1) as f32 + 0.01 * (py + 2) as f32;
            let v1 = 0.1 + 0.01 * (px + 1) as f32 + 0.02 * (py + 2) as f32;
            let v2 = 0.05 + 0.005 * (px + 1 + py + 2) as f32;
            let v3 = 0.15 + 0.01 * (py + 2) as f32;
            assert!((bsi_out[py * N + px] - SpectralExpr::Bsi.eval4(v0, v1, v2, v3)).abs() < 1e-5);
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
        let tol = if mode == ResampleMode::Nearest {
            0.0
        } else {
            1e-5
        };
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
    let raw = render_sar_rgb(
        &plan,
        &[single_src(&vv_blk), single_src(&vh_blk)],
        &raw_style,
    );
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

    let npy = render_sar_rgb(
        &plan,
        &[single_src(&vv_blk), single_src(&vh_blk)],
        &RgbStyle {
            format: OutputFormat::NpyF64,
            ..raw_style
        },
    );
    let header = super::super::encode_npy_header("<f8", &[3, N, N]);
    assert!(npy.starts_with(&header));
    assert_eq!(npy.len(), header.len() + 3 * N * N * 8);
    assert_eq!(
        f64::from_le_bytes(npy[header.len()..][..8].try_into().unwrap()),
        10.0 * f64::from(0.01_f32).log10()
    );

    // RawRgba: zero-power pixel (1, 1) must be [0, 0, 0, 0]; valid pixels must have alpha 255.
    let rgba_style = RgbStyle {
        format: OutputFormat::RawRgba,
        ..raw_style
    };
    let rgba = render_sar_rgb(
        &plan,
        &[single_src(&vv_blk), single_src(&vh_blk)],
        &rgba_style,
    );
    assert_eq!(rgba.len(), N * N * 4);
    let bad_off = (N + 1) * 4;
    assert_eq!(&rgba[bad_off..bad_off + 4], &[0, 0, 0, 0]);
    assert_eq!(rgba[3], 255);

    // Png: valid RGBA PNG signature & color type 6.
    let png_style = RgbStyle {
        format: OutputFormat::Png,
        ..raw_style
    };
    let png = render_sar_rgb(
        &plan,
        &[single_src(&vv_blk), single_src(&vh_blk)],
        &png_style,
    );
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

/// Infinite power in either polarization is transparent, like NaN or non-positive power (#3510).
#[test]
fn render_sar_rgb_infinite_power_is_transparent() {
    const N: usize = 8;
    let (inf, nan) = (f32::INFINITY, f32::NAN);
    let plan = sep_plan::<N>((0.0, 1.0), (0.0, 1.0), 32, 32);
    for (vv, vh) in [
        (inf, inf),
        (-inf, -inf),
        (inf, -inf),
        (nan, inf),
        (inf, 0.5),
        (0.5, inf),
        (0.5, -inf),
    ] {
        let [vv_band, vh_band] = [vv, vh].map(|odd| {
            make_f32_band(32, 32, |c, r| {
                if (c, r) == (1, 1) {
                    odd
                } else {
                    0.01 * (1 + c + r) as f32
                }
            })
        });
        let (vv_blk, vh_blk) = ([Some(&vv_band)], [Some(&vh_band)]);
        for resample in [ResampleMode::Nearest, ResampleMode::Bilinear] {
            let rgba = render_sar_rgb(
                &plan,
                &[single_src(&vv_blk), single_src(&vh_blk)],
                &RgbStyle {
                    rescale_min: [-25.0; 3],
                    rescale_max: [15.0; 3],
                    resample,
                    format: OutputFormat::RawRgba,
                },
            );
            let at = (N + 1) * 4;
            assert_eq!(rgba[at..at + 4], [0; 4], "{vv} {vh} {resample:?}");
            assert_eq!(rgba[3], 255);
        }
    }
}

#[cfg(feature = "expr-vm")]
#[cfg_attr(not(target_arch = "wasm32"), test)]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
fn render_expr_vm_pointwise_matches_bandmath_and_handles_where_and_oob() {
    const N: usize = 8;
    let b0 = make_f32_band(32, 32, |c, r| 0.3 + 0.02 * c as f32 + 0.01 * r as f32);
    let b1 = make_f32_band(32, 32, |c, r| 0.1 + 0.01 * c as f32 + 0.02 * r as f32);
    let s0_blk = [Some(&b0)];
    let s1_blk = [Some(&b1)];

    let sep = sep_plan::<N>((1.25, 1.0), (2.75, 1.0), 32, 32);
    let exact = exact_plan_from_sep(&sep);
    let prog = Program::compile("(b1 - b2) / (b1 + b2)").expect("valid ndvi expr");

    for mode in [
        ResampleMode::Nearest,
        ResampleMode::Bilinear,
        ResampleMode::Cubic,
    ] {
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
            assert!(
                (vm_sep[i] - bm[i]).abs() < 1e-5,
                "{mode:?} vm vs bandmath idx {i}"
            );
            assert!(
                (vm_sep[i] - vm_exact[i]).abs() < 1e-5,
                "{mode:?} sep vs exact idx {i}"
            );
        }
    }

    let empty_blk: [Option<&DecodedBand>; 1] = [None];
    let nd_src = all_nodata_src(32, 32, &empty_blk);
    let style = raw_f32_style(ResampleMode::Nearest);

    let no_where = Program::compile("b1 + 1.0").expect("valid expr");
    let nd_out = decode_f32_plane(&render_expr_vm(
        &sep,
        &[nd_src],
        &no_where,
        &style,
        (32, 32),
    ));
    assert!(nd_out.iter().all(|v| v.is_nan()));

    let with_where = Program::compile("where(isnan(b1), 42.0, b1)").expect("valid where");
    let nd_src2 = all_nodata_src(32, 32, &empty_blk);
    let where_out = decode_f32_plane(&render_expr_vm(
        &sep,
        &[nd_src2],
        &with_where,
        &style,
        (32, 32),
    ));
    assert!(where_out.iter().all(|&v| v == 42.0));

    // Partially out-of-bounds plan: u spans -2.0..=5.0, v spans 0.5..=7.5 on 32x32 IFD.
    // Columns px=0 (u=-2.0) and px=1 (u=-1.0) are out of bounds and must be masked to NaN.
    let oob_plan = sep_plan::<N>((-2.0, 1.0), (0.5, 1.0), 32, 32);
    let const_prog = Program::compile("7.5").expect("valid const");
    let const_out = decode_f32_plane(&render_expr_vm(
        &oob_plan,
        &[],
        &const_prog,
        &style,
        (32, 32),
    ));
    for py in 0..N {
        for px in 0..N {
            let v = const_out[py * N + px];
            if px < 2 {
                assert!(
                    v.is_nan(),
                    "zero-band OOB pixel ({px},{py}) must be NaN, got {v}"
                );
            } else {
                assert_eq!(v, 7.5, "zero-band in-bounds pixel ({px},{py})");
            }
        }
    }

    let isnan = Program::compile("isnan(b1)").unwrap();
    let src = all_nodata_src(32, 32, &empty_blk);
    let values = decode_f32_plane(&render_expr_vm(&oob_plan, &[src], &isnan, &style, (32, 32)));
    for row in values.chunks_exact(N) {
        assert!(row[..2].iter().all(|v| v.is_nan()));
        assert!(row[2..].iter().all(|&v| v == 1.0));
    }
}

#[cfg(feature = "expr-vm")]
#[cfg_attr(not(target_arch = "wasm32"), test)]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
fn render_expr_vm_halo_evaluates_focal_and_sobel_and_masks_oob() {
    const N: usize = 8;
    // Linear ramp z(c, r) = 2*c + 3*r on 32x32 band.
    let ramp = make_f32_band(32, 32, |c, r| 2.0 * c as f32 + 3.0 * r as f32);
    let ramp_blk = [Some(&ramp)];
    let plan = sep_plan::<N>((4.0, 1.0), (5.0, 1.0), 32, 32);
    let style = raw_f32_style(ResampleMode::Nearest);

    // focal_mean of a linear ramp is exact at every interior pixel.
    let mean_prog = Program::compile("focal_mean(b1, 1)").expect("valid focal_mean");
    assert_eq!(mean_prog.halo(), 1);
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
    let dx_prog = Program::compile("dx(b1)").expect("valid dx");
    let dy_prog = Program::compile("dy(b1)").expect("valid dy");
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
    let halo_where = Program::compile("where(isnan(focal_max(b1, 1)), 99.0, focal_max(b1, 1))")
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
                assert!(
                    v.is_nan(),
                    "halo OOB pixel ({px},{py}) must be NaN, got {v}"
                );
            } else {
                assert!(
                    v.is_finite(),
                    "halo in-bounds pixel ({px},{py}) should be finite"
                );
            }
        }
    }
}

#[test]
fn grid_renderers_match_dense_coordinates_at_arbitrary_sizes() {
    fn check<const N: usize>() {
        let band = make_f32_band(144, 144, |x, y| (x + y * 144 + 1) as f32);
        let blocks = [Some(&band)];
        let src = single_src(&blocks);
        let grid = cogzilla_proj::GridPlan::<N>::try_build(144, 144, |x, y| {
            (3.125 + x as f32 * 0.25, 5.125 + y as f32 * 0.25)
        })
        .unwrap();
        // Independent dense reference, using the shader's integer quotient and
        // remainder. The affine knot spacing is exactly representable.
        let axis = |i: usize, offset: f32| {
            let step = N as f32 / 64.0;
            let cell = i * 16 / N;
            let frac = (i * 16 % N) as f32 / N as f32;
            (offset + cell as f32 * step) + step * frac
        };
        let mut u = Vec::with_capacity(N * N);
        let mut v = Vec::with_capacity(N * N);
        for py in 0..N {
            for px in 0..N {
                u.push(axis(px, 3.125));
                v.push(axis(py, 5.125));
            }
        }
        let grid = CoordPlan::Grid2D(grid);
        let dense = CoordPlan::<N>::Exact2D {
            origin: Default::default(),
            u: u.into_boxed_slice(),
            v: v.into_boxed_slice(),
            src_min_col: 0,
            src_max_col: 143,
            src_min_row: 0,
            src_max_row: 143,
            all_in_bounds: true,
        };
        for py in 0..N {
            let mut row = ([f32::NAN; N], [f32::NAN; N]);
            let mut expected = row;
            crate::render::fill_uv_row(&grid, py, &mut row.0, &mut row.1);
            crate::render::fill_uv_row(&dense, py, &mut expected.0, &mut expected.1);
            assert_eq!(row, expected);
        }
        for mode in [ResampleMode::Nearest, ResampleMode::Bilinear] {
            let style = raw_f32_style(mode);
            let render = |plan| crate::render::render_single_band(plan, &src, &style);
            let expr = |plan| render_nband_eval(plan, [&src], &style, |[a]| a * 2.0 + 1.0);
            for (got, want) in [(render(&grid), render(&dense)), (expr(&grid), expr(&dense))] {
                assert_eq!(got.len(), N * N * 4);
                assert!(got == want, "N={N}, {mode:?}");
                assert!(
                    decode_f32_plane(&got)
                        .iter()
                        .all(|&x| x.is_finite() && x > 0.0)
                );
            }
        }
    }
    check::<1>();
    check::<2>();
    check::<7>();
    check::<15>();
    check::<16>();
    check::<17>();
    check::<24>();
    check::<31>();
    check::<32>();
    check::<33>();
    check::<255>();
    check::<256>();
    check::<257>();
    check::<513>();
}

#[test]
fn caller_supplied_bilinear_hint_cannot_authorize_other_taps() {
    let band = make_f32_band(8, 8, |x, y| (x + y) as f32);
    let blocks = [Some(&band)];
    let src = single_src(&blocks);
    let plan = sep_plan::<1>((7.0, 0.0), (0.0, 0.0), 8, 8);
    assert!(plan.all_in_bounds());
    for plan in [exact_plan_from_sep(&plan), plan] {
        assert!(crate::render::clean_sampler(&plan, ResampleMode::Nearest)(
            &src
        ));
        for mode in [
            ResampleMode::Bilinear,
            ResampleMode::Cubic,
            ResampleMode::CubicSpline,
            ResampleMode::Lanczos,
        ] {
            assert!(!crate::render::clean_sampler(&plan, mode)(&src));
        }
    }
}
