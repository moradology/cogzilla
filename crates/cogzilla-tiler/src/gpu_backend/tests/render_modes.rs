use super::super::test_support::*;
use super::super::*;
use crate::ExprProgram;
use cogzilla_codec::DecodedBand;
use cogzilla_kernel::{ColormapName, LuptonParams, RgbStyle, SpeckleAlgorithm, SpectralExpr};

#[test]
fn raw_f32_single_dem_and_expr_match_cpu() {
    let Some(gpu) = GpuBackend::try_init_test(64 * 1024 * 1024) else {
        eprintln!("skipping GPU RawF32 test (no adapter)");
        return;
    };

    let w = 256u32;
    let h = 256u32;
    let mk_band = |base: f32, amp: f32| -> DecodedBand {
        u16_band(w, h, 1.0, 2500.0, |x, y| {
            (base + amp * (x as f32 * 0.04).sin() + (amp * 0.7) * (y as f32 * 0.05).cos()).max(1.0)
                as u16
        })
    };
    let b0 = mk_band(1200.0, 400.0);
    let b1 = mk_band(600.0, 200.0);
    let bl0 = [Some(&b0)];
    let bl1 = [Some(&b1)];
    let s0 = BandSource::new(w, h, w, h, 0, 0, 1, 1, &bl0);
    let s1 = BandSource::new(w, h, w, h, 0, 0, 1, 1, &bl1);

    let n = 512usize;
    let u_coords = ramp_coords(n);
    let v_coords = ramp_coords(n);
    let coords = separable(&u_coords, &v_coords);

    // 1. Single-band RawF32 Lanczos
    if let Some(raw) = gpu.render_bbox(
        coords,
        &single_band(
            GpuBackend::cog_slab_key(500, 0, DecodeMask::Apply, 0, &s0),
            &s0,
        ),
        &f32_out(ResampleMode::Lanczos),
    ) {
        assert_eq!(raw.len(), n * n * 4);
        let mut max_err = 0.0f32;
        for py in (4..n - 4).step_by(23) {
            for px in (4..n - 4).step_by(23) {
                let off = (py * n + px) * 4;
                let gv = f32_at(&raw, off);
                let cv = cpu_sample(&s0, u_coords[px], v_coords[py], 1.0, ResampleMode::Lanczos);
                max_err = max_err.max((gv - cv).abs());
            }
        }
        assert!(max_err < 1e-2, "Single RawF32 max err {max_err} >= 1e-2");
    }

    // 2. DEM Slope (anisotropic dx != dy), Hillshade (including negative altitude), and Aspect CPU/GPU parity
    let dem_cases: &[(DemAlgorithm, f32, f32, f32)] = &[
        (DemAlgorithm::Slope { z_factor: 1.5 }, 30.0, 45.0, 2e-2),
        (
            DemAlgorithm::Hillshade {
                azimuth_deg: 315.0,
                altitude_deg: 45.0,
                z_factor: 1.0,
            },
            1.0,
            1.0,
            1.0,
        ),
        (
            DemAlgorithm::Hillshade {
                azimuth_deg: 90.0,
                altitude_deg: -15.0,
                z_factor: 1.0,
            },
            1.0,
            1.0,
            1.0,
        ),
        (
            DemAlgorithm::MultidirectionalHillshade {
                altitude_deg: 30.0,
                z_factor: 1.5,
            },
            1.0,
            1.0,
            1.0,
        ),
        (DemAlgorithm::Aspect, 30.0, 45.0, 5e-2),
        (
            DemAlgorithm::Curvature {
                kind: cogzilla_kernel::CurvatureKind::Mean,
                z_factor: 1.0,
            },
            30.0,
            45.0,
            1e-5,
        ),
        (
            DemAlgorithm::Curvature {
                kind: cogzilla_kernel::CurvatureKind::Profile,
                z_factor: 1.5,
            },
            30.0,
            45.0,
            1e-5,
        ),
        (
            DemAlgorithm::Curvature {
                kind: cogzilla_kernel::CurvatureKind::Planform,
                z_factor: 1.0,
            },
            30.0,
            45.0,
            1e-5,
        ),
        (
            DemAlgorithm::Curvature {
                kind: cogzilla_kernel::CurvatureKind::Tangential,
                z_factor: 1.0,
            },
            30.0,
            45.0,
            1e-5,
        ),
        (
            DemAlgorithm::Curvature {
                kind: cogzilla_kernel::CurvatureKind::Gaussian,
                z_factor: 1.0,
            },
            30.0,
            45.0,
            1e-6,
        ),
        (DemAlgorithm::Tri { normalize: false }, 30.0, 45.0, 1e-3),
        (DemAlgorithm::Tri { normalize: true }, 30.0, 45.0, 1e-3),
        (
            DemAlgorithm::Roughness { normalize: false },
            30.0,
            45.0,
            1e-3,
        ),
        (
            DemAlgorithm::Roughness { normalize: true },
            30.0,
            45.0,
            1e-3,
        ),
        (
            DemAlgorithm::Tpi {
                radius: 1,
                radius_m: None,
                normalize: false,
            },
            30.0,
            45.0,
            1e-3,
        ),
        (
            DemAlgorithm::Tpi {
                radius: 1,
                radius_m: None,
                normalize: true,
            },
            30.0,
            45.0,
            1e-3,
        ),
    ];
    for &(alg, dx, dy, tol) in dem_cases {
        if let Some(raw) = gpu.render_bbox(
            separable(&u_coords, &v_coords),
            &dem_bands(
                GpuBackend::cog_slab_key(500, 0, DecodeMask::Apply, 0, &s0),
                &s0,
                DemTileParams {
                    algorithm: alg,
                    pixel_size_x_m: dx,
                    pixel_size_y_m: dy,
                },
            ),
            &f32_out(ResampleMode::Bilinear),
        ) {
            assert_eq!(raw.len(), n * n * 4);
            let sample = |ix: usize, iy: usize| {
                cpu_sample(&s0, u_coords[ix], v_coords[iy], 1.0, ResampleMode::Bilinear)
            };
            let mut max_err = 0.0f32;
            for py in (4..n - 4).step_by(29) {
                for px in (4..n - 4).step_by(29) {
                    let off = (py * n + px) * 4;
                    let gv = f32_at(&raw, off);
                    let cv = cogzilla_kernel::eval_dem_stencil(
                        cogzilla_kernel::DemStencil3x3::new(
                            sample(px - 1, py - 1),
                            sample(px, py - 1),
                            sample(px + 1, py - 1),
                            sample(px - 1, py),
                            sample(px, py),
                            sample(px + 1, py),
                            sample(px - 1, py + 1),
                            sample(px, py + 1),
                            sample(px + 1, py + 1),
                        ),
                        1.0 / dx,
                        1.0 / dy,
                        alg,
                    );
                    if cv.is_nan() {
                        assert!(gv.is_nan(), "{alg:?} ({px},{py}): expected NaN, got {gv}");
                    } else {
                        let mut err = (gv - cv).abs();
                        if matches!(alg, DemAlgorithm::Aspect) && err > 180.0 {
                            err = 360.0 - err;
                        }
                        max_err = max_err.max(err);
                    }
                }
            }
            assert!(
                max_err <= tol,
                "DEM {alg:?} CPU/GPU max err {max_err} > {tol}"
            );
        }
    }
    // Multi-scale TPI (radius = 2..=32) now executes via 2-pass separable shared-memory WGSL on GPU.
    let tpi16_gpu = gpu
        .render_bbox(
            coords,
            &dem_bands(
                GpuBackend::cog_slab_key(500, 0, DecodeMask::Apply, 0, &s0),
                &s0,
                DemTileParams::isotropic(
                    DemAlgorithm::Tpi {
                        radius: 16,
                        radius_m: None,
                        normalize: false,
                    },
                    30.0,
                ),
            ),
            &f32_out(ResampleMode::Bilinear),
        )
        .expect("TPI r=16 must run on GPU");
    assert_eq!(tpi16_gpu.len(), n * n * 4);

    // 3. Expr NDVI RawF32 Lanczos
    let ndvi = ExprProgram::compile("(b1-b2)/(b1+b2)").unwrap();
    let srcs = [s0, s1];
    let key = GpuBackend::multiband_key(500, 0, DecodeMask::Apply, &ndvi.used_bands, &srcs);
    if let Some(raw) = gpu.render_bbox(
        separable(&u_coords, &v_coords),
        &GpuBboxBands::Expr {
            cache_key: key,
            srcs: &srcs,
            prog: &ndvi,
        },
        &f32_out(ResampleMode::Lanczos),
    ) {
        assert_eq!(raw.len(), n * n * 4);
        let mut max_err = 0.0f32;
        for py in (4..n - 4).step_by(23) {
            for px in (4..n - 4).step_by(23) {
                let off = (py * n + px) * 4;
                let gv = f32_at(&raw, off);
                let [c0, c1] = cpu_bands(
                    &srcs,
                    u_coords[px],
                    v_coords[py],
                    1.0,
                    ResampleMode::Lanczos,
                );
                let cv = (c0 - c1) / (c0 + c1);
                max_err = max_err.max((gv - cv).abs());
            }
        }
        assert!(max_err < 1e-3, "Expr NDVI RawF32 max err {max_err} >= 1e-3");
    }
}

#[test]
fn spectral_indices_match_cpu() {
    let Some(gpu) = GpuBackend::try_init_test(64 * 1024 * 1024) else {
        eprintln!("skipping GPU spectral test (no adapter)");
        return;
    };
    assert!(GpuBackend::compile_spectral_to_gpu(SpectralExpr::SarRgb).is_none());

    let w = 256u32;
    let h = 256u32;
    let mk_band = |base: f32, amp: f32| -> DecodedBand {
        u16_band(w, h, 10.0, 2500.0, |x, y| {
            (base + amp * (x as f32 * 0.03).sin() + (amp * 0.6) * (y as f32 * 0.04).cos()).max(10.0)
                as u16
        })
    };
    let b0 = mk_band(1500.0, 400.0);
    let b1 = mk_band(700.0, 200.0);
    let b2 = mk_band(400.0, 120.0);
    let b3 = mk_band(250.0, 90.0);
    let bl0 = [Some(&b0)];
    let bl1 = [Some(&b1)];
    let bl2 = [Some(&b2)];
    let bl3 = [Some(&b3)];
    let all_srcs = [
        BandSource::new(w, h, w, h, 0, 0, 1, 1, &bl0),
        BandSource::new(w, h, w, h, 0, 0, 1, 1, &bl1),
        BandSource::new(w, h, w, h, 0, 0, 1, 1, &bl2),
        BandSource::new(w, h, w, h, 0, 0, 1, 1, &bl3),
    ];

    let n = 512usize;
    let u_coords = ramp_coords(n);
    let v_coords = ramp_coords(n);

    // Check Db (1-band), 2-band presets, Evi (3-band), and Bsi (4-band)
    for expr in [
        SpectralExpr::Db,
        SpectralExpr::NormalizedDiff,
        SpectralExpr::Savi,
        SpectralExpr::Ratio,
        SpectralExpr::Diff,
        SpectralExpr::Evi,
        SpectralExpr::Evi2,
        SpectralExpr::Msavi,
        SpectralExpr::Rvi,
        SpectralExpr::Bsi,
    ] {
        let srcs = &all_srcs[..expr.required_bands()];
        let bands_1based: Vec<u16> = (1..=srcs.len() as u16).collect();
        let key = GpuBackend::multiband_key(888, 0, DecodeMask::Apply, &bands_1based, srcs);
        if let Some(raw) = gpu.render_bbox(
            separable(&u_coords, &v_coords),
            &GpuBboxBands::Spectral {
                cache_key: key,
                srcs,
                expr,
            },
            &f32_out(ResampleMode::Lanczos),
        ) {
            assert_eq!(raw.len(), n * n * 4);
            let mut max_err = 0.0f32;
            for py in (8..n - 8).step_by(29) {
                for px in (8..n - 8).step_by(29) {
                    let off = (py * n + px) * 4;
                    let gv = f32_at(&raw, off);
                    let vals = cpu_bands(
                        &all_srcs,
                        u_coords[px],
                        v_coords[py],
                        1.0,
                        ResampleMode::Lanczos,
                    );
                    let cv = expr.eval_slice(&vals[..expr.required_bands()]);
                    if cv.is_finite() {
                        max_err = max_err.max((gv - cv).abs());
                    }
                }
            }
            let tol = match expr {
                // CPU `fast_db_from_power` uses a fast ~0.01 dB log2 polynomial vs GPU IEEE log10
                SpectralExpr::Db | SpectralExpr::Diff => 2e-2,
                _ => 5e-3,
            };
            assert!(
                max_err < tol,
                "SpectralExpr::{expr:?} max err {max_err} >= {tol}"
            );
        }
    }
}

#[test]
fn lupton_rgb_matches_cpu() {
    let Some(gpu) = GpuBackend::try_init_test(64 * 1024 * 1024) else {
        eprintln!("skipping GPU Lupton RGB test (no adapter)");
        return;
    };
    let w = 256u32;
    let h = 256u32;
    let mk_band = |scale: f32, bias: f32| -> DecodedBand {
        u16_band(w, h, 0.0, 65000.0, |x, y| {
            // Spans 300 (dark water) to >15000 (bright glint/cloud) across the tile.
            let t = (x as f32 / w as f32).powi(2);
            (bias + scale * (200.0 + 15_000.0 * t + 300.0 * (y as f32 * 0.05).sin()))
                .clamp(0.0, 65000.0) as u16
        })
    };
    let r = mk_band(1.0, 100.0);
    let g = mk_band(0.66, 80.0);
    let b = mk_band(0.33, 50.0);
    let br = [Some(&r)];
    let bg = [Some(&g)];
    let bb = [Some(&b)];
    let srcs = [
        BandSource::new(w, h, w, h, 0, 0, 1, 1, &br),
        BandSource::new(w, h, w, h, 0, 0, 1, 1, &bg),
        BandSource::new(w, h, w, h, 0, 0, 1, 1, &bb),
    ];
    let params = LuptonParams {
        q: 8.0,
        stretch: 2000.0,
        minimum: [100.0, 80.0, 50.0],
    };
    let n = 256usize;
    let u_coords = ramp_coords(n);
    let v_coords = ramp_coords(n);
    let cf = "Saturation 1.25".parse::<ColorFormula>().unwrap();
    let key = GpuBackend::multiband_key(889, 0, DecodeMask::Apply, &[1, 2, 3], &srcs);
    if let Some(gpu_rgba) = gpu.render_bbox(
        separable(&u_coords, &v_coords),
        &GpuBboxBands::Rgb {
            cache_key: key,
            srcs: &srcs,
        },
        &GpuBboxOutput::StyledLuptonRgb {
            params: &params,
            resample: ResampleMode::Bilinear,
            format: OutputFormat::RawRgba,
            color_formula: Some(&cf),
            return_mask: true,
        },
    ) {
        assert_eq!(gpu_rgba.len(), n * n * 4);
        let mut max_diff = 0i32;
        for py in 0..n {
            for px in 0..n {
                let [cr, cg, cb] = cpu_bands(
                    &srcs,
                    u_coords[px],
                    v_coords[py],
                    1.0,
                    ResampleMode::Bilinear,
                );
                let [ru, gu, bu] = cogzilla_kernel::lupton_rgb_u8(cr, cg, cb, &params);
                let mut cpu_px = [ru, gu, bu, 255];
                cf.apply_rgba(
                    cpu_px.as_chunks_mut::<4>().0,
                    cogzilla_kernel::color_formula::Transparent::Skip,
                );
                let off = (py * n + px) * 4;
                max_diff = max_diff.max(rgb_diff(&cpu_px, &gpu_rgba[off..]));
                assert_eq!(gpu_rgba[off + 3], 255);
            }
        }
        assert!(
            max_diff <= 1,
            "GPU vs CPU Lupton RGB max_diff={max_diff} > 1"
        );
    }
}

#[test]
fn sar_rgb_and_color_formula_match_cpu() {
    let Some(gpu) = GpuBackend::try_init_test(64 * 1024 * 1024) else {
        eprintln!("skipping GPU SAR RGB test (no adapter)");
        return;
    };

    let w = 256u32;
    let h = 256u32;
    let mk_band = |base: f32, amp: f32| -> DecodedBand {
        u16_band(w, h, 5.0, 2500.0, |x, y| {
            (base + amp * (x as f32 * 0.03).sin() + (amp * 0.5) * (y as f32 * 0.04).cos()).max(5.0)
                as u16
        })
    };
    let b0 = mk_band(1000.0, 400.0);
    let b1 = mk_band(250.0, 120.0);
    let bl0 = [Some(&b0)];
    let bl1 = [Some(&b1)];
    let srcs = [
        BandSource::new(w, h, w, h, 0, 0, 1, 1, &bl0),
        BandSource::new(w, h, w, h, 0, 0, 1, 1, &bl1),
    ];

    let n = 512usize;
    let u_coords = ramp_coords(n);
    let v_coords = ramp_coords(n);
    let style = RgbStyle {
        rescale_min: [15.0, 10.0, 0.0],
        rescale_max: [35.0, 30.0, 15.0],
        resample: ResampleMode::Lanczos,
        format: OutputFormat::RawRgba,
    };
    let cf = "Gamma RGB 1.3 Saturation 1.15"
        .parse::<ColorFormula>()
        .unwrap();
    let key = GpuBackend::multiband_key(5555, 0, DecodeMask::Apply, &[1, 2], &srcs);

    if let Some(rgba) = gpu.render_bbox(
        separable(&u_coords, &v_coords),
        &GpuBboxBands::SarRgb {
            cache_key: key,
            srcs: &srcs,
        },
        &GpuBboxOutput::StyledRgb {
            style: &style,
            color_formula: Some(&cf),
            return_mask: true,
        },
    ) {
        assert_eq!(rgba.len(), n * n * 4);
        let inv = [
            255.0 / (style.rescale_max[0] - style.rescale_min[0]),
            255.0 / (style.rescale_max[1] - style.rescale_min[1]),
            255.0 / (style.rescale_max[2] - style.rescale_min[2]),
        ];
        let mut max_diff = 0i32;
        for py in (8..n - 8).step_by(23) {
            for px in (8..n - 8).step_by(23) {
                let [p0, p1] = cpu_bands(
                    &srcs,
                    u_coords[px],
                    v_coords[py],
                    1.0,
                    ResampleMode::Lanczos,
                );
                let vv = 10.0 * p0.log10();
                let vh = 10.0 * p1.log10();
                let want = cf.apply([
                    ((vv - style.rescale_min[0]) * inv[0]).clamp(0.0, 255.0) as u8,
                    ((vh - style.rescale_min[1]) * inv[1]).clamp(0.0, 255.0) as u8,
                    (((vv - vh) - style.rescale_min[2]) * inv[2]).clamp(0.0, 255.0) as u8,
                ]);
                let off = (py * n + px) * 4;
                assert_eq!(rgba[off + 3], 255);
                max_diff = max_diff.max(rgb_diff(&want, &rgba[off..]));
            }
        }
        assert!(
            max_diff <= 4,
            "SAR RGB + ColorFormula max channel diff {max_diff} > 4"
        );
    }
}

#[test]
fn color_formula_and_custom_lut_folding_match_cpu() {
    let cf = "Gamma RGB 1.6 Sigmoidal RGB 6 0.5 Saturation 1.4"
        .parse::<ColorFormula>()
        .expect("valid color_formula");
    // Verify direct_lookup or transparent custom LUT safely declines GPU
    let mut entries = [[100u8, 120, 140, 255]; 256];
    for (i, e) in entries.iter_mut().enumerate() {
        *e = [i as u8, (255 - i) as u8, ((i * 3) & 255) as u8, 255];
    }
    let direct_cmap = CustomColormapLookup::from_rgba_palette(&entries);
    assert!(
        GpuBackend::resolve_styled_rgb_lut(ColormapName::Viridis, Some(&direct_cmap), None)
            .is_none(),
        "direct_lookup custom colormap must fall back to CPU"
    );
    let opaque_cmap = CustomColormapLookup::new(
        cogzilla_kernel::CustomColormap::from_rgba_palette(&entries),
        cogzilla_kernel::ColormapKeys::Rescaled,
    );
    let folded =
        GpuBackend::resolve_styled_rgb_lut(ColormapName::Viridis, Some(&opaque_cmap), Some(&cf))
            .expect("opaque rescaled custom colormap + ColorFormula should fold");

    let Some(gpu) = GpuBackend::try_init_test(64 * 1024 * 1024) else {
        eprintln!("skipping GPU LUT formula test (no adapter)");
        return;
    };
    let w = 256u32;
    let h = 256u32;
    let band = u16_band(w, h, 100.0, 1400.0, |x, y| 100 + (x * 3 + y * 2) as u16);
    let refs = [Some(&band)];
    let src = BandSource::new(w, h, w, h, 0, 0, 1, 1, &refs);
    let n = 512usize;
    let u_coords = ramp_coords(n);
    let v_coords = ramp_coords(n);
    let style = SingleBandStyle {
        rescale_min: 100.0,
        rescale_max: 1400.0,
        colormap: ColormapName::Viridis,
        resample: ResampleMode::Lanczos,
        format: OutputFormat::RawRgba,
    };
    if let Some(rgba) = gpu.render_bbox(
        separable(&u_coords, &v_coords),
        &single_band(
            GpuBackend::cog_slab_key(9090, 0, DecodeMask::Apply, 0, &src),
            &src,
        ),
        &styled_lut(&style, &folded),
    ) {
        assert_eq!(rgba.len(), n * n * 4);
        let inv255 = 255.0 / 1300.0;
        let mut max_diff = 0i32;
        for py in (8..n - 8).step_by(29) {
            for px in (8..n - 8).step_by(29) {
                let v = cpu_sample(&src, u_coords[px], v_coords[py], 1.0, ResampleMode::Lanczos);
                let ci = ((v - 100.0) * inv255).clamp(0.0, 255.0) as usize;
                let want = cf.apply([entries[ci][0], entries[ci][1], entries[ci][2]]);
                let off = (py * n + px) * 4;
                assert_eq!(rgba[off + 3], 255);
                max_diff = max_diff.max(rgb_diff(&want, &rgba[off..]));
            }
        }
        assert!(
            max_diff <= 4,
            "LUT-folded CustomColormapLookup + ColorFormula max channel diff {max_diff} > 4"
        );
    }
}

#[test]
fn custom_expr_rgb_and_color_formula_match_cpu() {
    let Some(gpu) = GpuBackend::try_init_test(64 * 1024 * 1024) else {
        eprintln!("skipping GPU CustomExprRgb test (no adapter)");
        return;
    };
    let w = 256u32;
    let h = 256u32;
    let mk_band = |base: u16, sx: u16, sy: u16| {
        u16_band(w, h, 10.0, 2500.0, |x, y| {
            base + (x as u16 * sx) + (y as u16 * sy)
        })
    };
    let b0 = mk_band(400, 3, 2);
    let b1 = mk_band(200, 2, 3);
    let b2 = mk_band(100, 1, 2);
    let bl0 = [Some(&b0)];
    let bl1 = [Some(&b1)];
    let bl2 = [Some(&b2)];
    let srcs = [
        BandSource::new(w, h, w, h, 0, 0, 1, 1, &bl0),
        BandSource::new(w, h, w, h, 0, 0, 1, 1, &bl1),
        BandSource::new(w, h, w, h, 0, 0, 1, 1, &bl2),
    ];

    let progs = [
        ExprProgram::compile("(b1-b2)/(b1+b2)").unwrap(),
        ExprProgram::compile("b2*0.001").unwrap(),
        ExprProgram::compile("sqrt(b3)*0.02").unwrap(),
    ];
    let unique_bands = [1u16, 2, 3];
    let cf = "Gamma RGB 1.5 Sigmoidal RGB 6 0.5 Saturation 1.3"
        .parse::<ColorFormula>()
        .unwrap();
    let style = RgbStyle {
        rescale_min: [-1.0, 0.0, 0.0],
        rescale_max: [1.0, 1.5, 1.0],
        resample: ResampleMode::Lanczos,
        format: OutputFormat::RawRgba,
    };
    let n = 512usize;
    let u_coords = ramp_coords(n);
    let v_coords = ramp_coords(n);

    if let Some(rgba) = gpu.render_bbox(
        separable(&u_coords, &v_coords),
        &GpuBboxBands::ExprRgb {
            cache_key: None,
            unique_bands: &unique_bands,
            srcs: &srcs,
            progs: &progs,
        },
        &GpuBboxOutput::StyledRgb {
            style: &style,
            color_formula: Some(&cf),
            return_mask: true,
        },
    ) {
        assert_eq!(rgba.len(), n * n * 4);
        let inv = [
            255.0 / (style.rescale_max[0] - style.rescale_min[0]),
            255.0 / (style.rescale_max[1] - style.rescale_min[1]),
            255.0 / (style.rescale_max[2] - style.rescale_min[2]),
        ];
        let mut max_diff = 0i32;
        for py in (8..n - 8).step_by(29) {
            for px in (8..n - 8).step_by(29) {
                let [s0, s1, s2] = cpu_bands(
                    &srcs,
                    u_coords[px],
                    v_coords[py],
                    1.0,
                    ResampleMode::Lanczos,
                );
                let vr = (s0 - s1) / (s0 + s1);
                let vg = s1 * 0.001;
                let vb = s2.sqrt() * 0.02;
                let want = cf.apply([
                    ((vr - style.rescale_min[0]) * inv[0]).clamp(0.0, 255.0) as u8,
                    ((vg - style.rescale_min[1]) * inv[1]).clamp(0.0, 255.0) as u8,
                    ((vb - style.rescale_min[2]) * inv[2]).clamp(0.0, 255.0) as u8,
                ]);
                let off = (py * n + px) * 4;
                assert_eq!(rgba[off + 3], 255);
                max_diff = max_diff.max(rgb_diff(&want, &rgba[off..]));
            }
        }
        assert!(
            max_diff <= 4,
            "CustomExprRgb + ColorFormula max channel diff {max_diff} > 4"
        );
    }
}

/// Largest channel difference between an `n x n` colormapped tile and `lut` over the CPU values
/// `cpu(px, py)`, rescaled from `rescale_min..rescale_min + 1000`. Pixels without a CPU value must
/// be transparent, all others opaque.
fn max_lut_diff(
    rgba: &[u8],
    n: usize,
    lut: &[[u8; 3]; 256],
    rescale_min: f32,
    label: &str,
    cpu: impl Fn(usize, usize) -> f32,
) -> i32 {
    let mut max_diff = 0;
    for py in 0..n {
        for px in 0..n {
            let cv = cpu(px, py);
            let got = &rgba[(py * n + px) * 4..][..4];
            let alpha = if cv.is_finite() { 255 } else { 0 };
            assert_eq!(got[3], alpha, "{label}: alpha mismatch at ({px},{py})");
            if cv.is_finite() {
                let ci = ((cv - rescale_min) * (255.0 / 1000.0)).clamp(0.0, 255.0) as usize;
                max_diff = max_diff.max(rgb_diff(&lut[ci], got));
            }
        }
    }
    max_diff
}

/// [`max_lut_diff`] for an RGB tile rescaled from `0..1000`: a pixel is transparent when no band
/// has a CPU value, and a single missing band reads 0.
fn max_rgb_diff(rgba: &[u8], n: usize, label: &str, cpu: impl Fn(usize, usize) -> [f32; 3]) -> i32 {
    let mut max_diff = 0;
    for py in 0..n {
        for px in 0..n {
            let c = cpu(px, py);
            let got = &rgba[(py * n + px) * 4..][..4];
            let valid = c.iter().any(|v| v.is_finite());
            let alpha = if valid { 255 } else { 0 };
            assert_eq!(got[3], alpha, "{label}: alpha mismatch at ({px},{py})");
            if valid {
                let want = c.map(|v| {
                    if v.is_finite() {
                        (v * (255.0 / 1000.0)).clamp(0.0, 255.0) as u8
                    } else {
                        0
                    }
                });
                max_diff = max_diff.max(rgb_diff(&want, got));
            }
        }
    }
    max_diff
}

#[test]
fn gpu_widened_downsampling_matches_cpu_parity() {
    let Some(gpu) = GpuBackend::try_init_test(64 * 1024 * 1024) else {
        eprintln!("skipping GPU widened downsampling parity test (no adapter)");
        return;
    };

    let src_w = 256u32;
    let src_h = 256u32;
    let mk_band = |phase: f32, amp: f32| -> DecodedBand {
        f32_band(src_w, src_h, false, 0.0, 1000.0, |x, y| {
            // Include a small NaN nodata patch to exercise weight-loss fallback.
            if (20..36).contains(&x) && (20..36).contains(&y) {
                f32::NAN
            } else {
                500.0
                    + amp * (x as f32 * 0.09 + phase).sin()
                    + (amp * 0.6) * (y as f32 * 0.11 - phase).cos()
                    + 0.4 * ((x + y) as f32)
            }
        })
    };

    let b0 = mk_band(0.0, 200.0);
    let b1 = mk_band(1.1, 180.0);
    let b2 = mk_band(2.3, 160.0);
    let bl0 = [Some(&b0)];
    let bl1 = [Some(&b1)];
    let bl2 = [Some(&b2)];
    let rgb_srcs = [
        BandSource::new(src_w, src_h, src_w, src_h, 0, 0, 1, 1, &bl0),
        BandSource::new(src_w, src_h, src_w, src_h, 0, 0, 1, 1, &bl1),
        BandSource::new(src_w, src_h, src_w, src_h, 0, 0, 1, 1, &bl2),
    ];
    let s0 = &rgb_srcs[0];
    let s1 = &rgb_srcs[1];
    let expr_prog = ExprProgram::compile("b1 - b2").unwrap();

    let lut = ColormapName::Viridis.lut();
    let modes = [
        ResampleMode::Bilinear,
        ResampleMode::Cubic,
        ResampleMode::Lanczos,
    ];
    let scales = [1.5f32, 2.0, 4.0];

    for &scale in &scales {
        let dst_n = ((src_w as f32 - 16.0) / scale).floor() as usize;
        let u_coords: Vec<f32> = (0..dst_n).map(|i| 8.0 + i as f32 * scale).collect();
        let v_coords: Vec<f32> = (0..dst_n).map(|i| 8.0 + i as f32 * scale).collect();
        let coords = separable(&u_coords, &v_coords);
        let eff_scale = cogzilla_kernel::render::gdal_kernel_scale(scale);

        for &mode in &modes {
            // 1. Single-band Colormap widened parity
            let cm_style = SingleBandStyle {
                rescale_min: 0.0,
                rescale_max: 1000.0,
                colormap: ColormapName::Viridis,
                resample: mode,
                format: OutputFormat::RawRgba,
            };
            let cm_rgba = gpu
                .render_bbox(
                    coords,
                    &single_band(
                        GpuBackend::cog_slab_key(9100, 0, DecodeMask::Apply, 0, s0),
                        s0,
                    ),
                    &styled_lut(&cm_style, lut.rgb_table()),
                )
                .unwrap_or_else(|| {
                    panic!("expected GPU widened colormap at scale={scale} mode={mode:?}")
                });
            assert_eq!(cm_rgba.len(), dst_n * dst_n * 4);
            let cm_max_diff = max_lut_diff(
                &cm_rgba,
                dst_n,
                lut.rgb_table(),
                0.0,
                &format!("colormap scale={scale} mode={mode:?}"),
                |px, py| cpu_sample(s0, u_coords[px], v_coords[py], eff_scale, mode),
            );
            assert!(
                cm_max_diff <= 4,
                "widened colormap parity failed at scale={scale} mode={mode:?}: max_diff={cm_max_diff}"
            );

            // 2. 3-band RGB widened parity
            let rgb_style = RgbStyle {
                rescale_min: [0.0; 3],
                rescale_max: [1000.0; 3],
                resample: mode,
                format: OutputFormat::RawRgba,
            };
            let rgb_rgba = gpu
                .render_bbox(
                    coords,
                    &GpuBboxBands::Rgb {
                        cache_key: GpuBackend::multiband_key(
                            9101,
                            0,
                            DecodeMask::Apply,
                            &[1, 2, 3],
                            &rgb_srcs,
                        ),
                        srcs: &rgb_srcs,
                    },
                    &GpuBboxOutput::StyledRgb {
                        style: &rgb_style,
                        color_formula: None,
                        return_mask: true,
                    },
                )
                .unwrap_or_else(|| {
                    panic!("expected GPU widened RGB at scale={scale} mode={mode:?}")
                });
            assert_eq!(rgb_rgba.len(), dst_n * dst_n * 4);
            let rgb_max_diff = max_rgb_diff(
                &rgb_rgba,
                dst_n,
                &format!("RGB scale={scale} mode={mode:?}"),
                |px, py| cpu_bands(&rgb_srcs, u_coords[px], v_coords[py], eff_scale, mode),
            );
            assert!(
                rgb_max_diff <= 2,
                "widened RGB parity failed at scale={scale} mode={mode:?}: max_diff={rgb_max_diff}"
            );

            // 3. Multi-band Expr widened parity (`b1 - b2`)
            let expr_style = SingleBandStyle {
                rescale_min: -500.0,
                rescale_max: 500.0,
                colormap: ColormapName::Viridis,
                resample: mode,
                format: OutputFormat::RawRgba,
            };
            let expr_rgba = gpu
                .render_bbox(
                    coords,
                    &GpuBboxBands::Expr {
                        cache_key: GpuBackend::multiband_key(
                            9102,
                            0,
                            DecodeMask::Apply,
                            &[1, 2],
                            &rgb_srcs[..2],
                        ),
                        srcs: &rgb_srcs[..2],
                        prog: &expr_prog,
                    },
                    &styled_lut(&expr_style, lut.rgb_table()),
                )
                .unwrap_or_else(|| {
                    panic!("expected GPU widened Expr at scale={scale} mode={mode:?}")
                });
            assert_eq!(expr_rgba.len(), dst_n * dst_n * 4);
            let expr_max_diff = max_lut_diff(
                &expr_rgba,
                dst_n,
                lut.rgb_table(),
                -500.0,
                &format!("Expr scale={scale} mode={mode:?}"),
                |px, py| {
                    cpu_sample(s0, u_coords[px], v_coords[py], eff_scale, mode)
                        - cpu_sample(s1, u_coords[px], v_coords[py], eff_scale, mode)
                },
            );
            assert!(
                expr_max_diff <= 4,
                "widened Expr parity failed at scale={scale} mode={mode:?}: max_diff={expr_max_diff}"
            );
        }
    }

    // Verify scales > MAX_GPU_WIDEN_SCALE (4.0) return None for CPU fallback.
    let u_over: Vec<f32> = (0..32).map(|i| 8.0 + i as f32 * 5.0).collect();
    let v_over: Vec<f32> = (0..32).map(|i| 8.0 + i as f32 * 5.0).collect();
    let over_style = SingleBandStyle {
        rescale_min: 0.0,
        rescale_max: 1000.0,
        colormap: ColormapName::Viridis,
        resample: ResampleMode::Lanczos,
        format: OutputFormat::RawRgba,
    };
    assert!(
        gpu.render_bbox(
            separable(&u_over, &v_over),
            &single_band(
                GpuBackend::cog_slab_key(9103, 0, DecodeMask::Apply, 0, s0),
                s0
            ),
            &styled_lut(&over_style, lut.rgb_table()),
        )
        .is_none(),
        "scale > 4.0 must return None to fall back to CPU"
    );
}

#[tokio::test]
async fn gpu_widened_downsampling_tile_and_f32_paths_match_cpu() {
    let Some(gpu) = GpuBackend::try_init_always_async(64 * 1024 * 1024).await else {
        eprintln!("skipping GPU widened tile/batch/f32 parity test (no adapter)");
        return;
    };

    let src_w = 256u32;
    let src_h = 256u32;
    let mk_band = |phase: f32, amp: f32| -> DecodedBand {
        f32_band(src_w, src_h, false, 0.0, 1000.0, |x, y| {
            if (28..40).contains(&x) && (28..40).contains(&y) {
                f32::NAN
            } else {
                500.0
                    + amp * (x as f32 * 0.09 + phase).sin()
                    + (amp * 0.6) * (y as f32 * 0.11 - phase).cos()
                    + 0.35 * ((x + y) as f32)
            }
        })
    };

    let b0 = mk_band(0.0, 200.0);
    let b1 = mk_band(1.1, 180.0);
    let b2 = mk_band(2.3, 160.0);
    let bl0 = [Some(&b0)];
    let bl1 = [Some(&b1)];
    let bl2 = [Some(&b2)];
    let rgb_srcs = [
        BandSource::new(src_w, src_h, src_w, src_h, 0, 0, 1, 1, &bl0),
        BandSource::new(src_w, src_h, src_w, src_h, 0, 0, 1, 1, &bl1),
        BandSource::new(src_w, src_h, src_w, src_h, 0, 0, 1, 1, &bl2),
    ];
    let s0 = &rgb_srcs[0];
    let s1 = &rgb_srcs[1];

    const N: usize = 64;
    let scale = 2.0f32;
    let eff_scale = cogzilla_kernel::render::gdal_kernel_scale(scale);
    let u0: Vec<f32> = (0..N).map(|i| 8.0 + i as f32 * scale).collect();
    let v0: Vec<f32> = (0..N).map(|i| 8.0 + i as f32 * scale).collect();
    let coords = separable(&u0, &v0);
    let expr_prog = ExprProgram::compile("b1 - b2").unwrap();
    let lupton_params = LuptonParams {
        minimum: [0.0; 3],
        stretch: 200.0,
        q: 8.0,
    };

    for mode in [
        ResampleMode::Bilinear,
        ResampleMode::Cubic,
        ResampleMode::Lanczos,
    ] {
        // 1. tile.rs `try_render_rgb` (plain RGB CoordPlan path) at scale=2.0
        let plan = cogzilla_proj::CoordPlan::<N>::Separable1D {
            origin: Default::default(),
            u: Box::new(std::array::from_fn(|i| u0[i])),
            v: Box::new(std::array::from_fn(|i| v0[i])),
            src_min_col: 0,
            src_max_col: (src_w - 1) as i32,
            src_min_row: 0,
            src_max_row: (src_h - 1) as i32,
            all_in_bounds: true,
        };
        let rgb_style = RgbStyle {
            rescale_min: [0.0; 3],
            rescale_max: [1000.0; 3],
            resample: mode,
            format: OutputFormat::RawRgba,
        };
        let tile_rgb = gpu
            .try_render_rgb(9201, 0, [1, 2, 3], &plan, &rgb_srcs, &rgb_style)
            .await
            .unwrap_or_else(|| panic!("expected GPU widened tile RGB at mode={mode:?}"));
        assert_eq!(tile_rgb.len(), N * N * 4);
        let rgb_max_diff = max_rgb_diff(
            &tile_rgb,
            N,
            &format!("tile RGB mode={mode:?}"),
            |px, py| cpu_bands(&rgb_srcs, u0[px], v0[py], eff_scale, mode),
        );
        assert!(
            rgb_max_diff <= 2,
            "widened tile RGB parity failed ({mode:?}): max_diff={rgb_max_diff}"
        );

        // 2. bbox.rs single-band f32 at scale=2.0
        let f32_single = gpu
            .render_bbox(
                coords,
                &single_band(
                    GpuBackend::cog_slab_key(9202, 0, DecodeMask::Apply, 0, s0),
                    s0,
                ),
                &f32_out(mode),
            )
            .unwrap_or_else(|| panic!("expected GPU widened single-band f32 at mode={mode:?}"));
        assert_eq!(f32_single.len(), N * N * 4);
        let mut f32_max_err = 0.0f32;
        for py in 0..N {
            for px in 0..N {
                let off = (py * N + px) * 4;
                let gv = f32::from_le_bytes(f32_single[off..off + 4].try_into().unwrap());
                let cv = cpu_sample(s0, u0[px], v0[py], eff_scale, mode);
                if cv.is_finite() {
                    f32_max_err = f32_max_err.max((gv - cv).abs());
                } else {
                    assert!(gv.is_nan(), "f32 nodata mismatch at ({px},{py}) ({mode:?})");
                }
            }
        }
        assert!(
            f32_max_err < 1e-2,
            "widened single-band f32 parity failed ({mode:?}): max_err={f32_max_err}"
        );

        // 3. expr_translate.rs expression f32 at scale=2.0
        let f32_expr = gpu
            .render_bbox(
                coords,
                &GpuBboxBands::Expr {
                    cache_key: GpuBackend::multiband_key(
                        9203,
                        0,
                        DecodeMask::Apply,
                        &[1, 2],
                        &rgb_srcs[..2],
                    ),
                    srcs: &rgb_srcs[..2],
                    prog: &expr_prog,
                },
                &f32_out(mode),
            )
            .unwrap_or_else(|| panic!("expected GPU widened expr f32 at mode={mode:?}"));
        assert_eq!(f32_expr.len(), N * N * 4);
        let mut expr_max_err = 0.0f32;
        for py in 0..N {
            for px in 0..N {
                let off = (py * N + px) * 4;
                let gv = f32::from_le_bytes(f32_expr[off..off + 4].try_into().unwrap());
                let c0 = cpu_sample(s0, u0[px], v0[py], eff_scale, mode);
                let c1 = cpu_sample(s1, u0[px], v0[py], eff_scale, mode);
                let cv = c0 - c1;
                if cv.is_finite() {
                    expr_max_err = expr_max_err.max((gv - cv).abs());
                } else {
                    assert!(
                        gv.is_nan(),
                        "expr f32 nodata mismatch at ({px},{py}) ({mode:?})"
                    );
                }
            }
        }
        assert!(
            expr_max_err < 1e-2,
            "widened expr f32 parity failed ({mode:?}): max_err={expr_max_err}"
        );

        // 4. speckle_rgb.rs Lupton f32 at scale=2.0
        let f32_lupton = gpu
            .render_bbox(
                coords,
                &GpuBboxBands::Rgb {
                    cache_key: GpuBackend::multiband_key(
                        9204,
                        0,
                        DecodeMask::Apply,
                        &[1, 2, 3],
                        &rgb_srcs,
                    ),
                    srcs: &rgb_srcs,
                },
                &GpuBboxOutput::LuptonF32 {
                    params: &lupton_params,
                    resample: mode,
                },
            )
            .unwrap_or_else(|| panic!("expected GPU widened lupton f32 at mode={mode:?}"));
        assert_eq!(f32_lupton.len(), N * N * 3 * 4);
    }
}

/// Infinities make the same pixels transparent on the GPU and the CPU, and a partly infinite RGB
/// pixel gets the same fill (#3510).
#[test]
fn infinite_pixels_match_cpu() {
    let Some(gpu) = GpuBackend::try_init_test(64 * 1024 * 1024) else {
        eprintln!("skipping GPU infinity test (no adapter)");
        return;
    };
    // Whole offsets give an infinite neighbor zero weight.
    let cases = [
        (ResampleMode::Nearest, 0.0),
        (ResampleMode::Bilinear, 0.0),
        (ResampleMode::Bilinear, 0.3),
        (ResampleMode::Cubic, 0.0),
        (ResampleMode::Cubic, 0.3),
        (ResampleMode::Lanczos, 0.0),
        (ResampleMode::Lanczos, 0.3),
    ];
    for (resample, start) in cases {
        check_infinite_pixels::<192>(&gpu, resample, start, 0.5);
        check_infinite_pixels::<64>(&gpu, resample, start, 2.0);
    }
}

fn check_infinite_pixels<const N: usize>(
    gpu: &GpuBackend,
    resample: ResampleMode,
    start: f32,
    step: f32,
) {
    const W: u32 = 256;
    let (inf, nan) = (f32::INFINITY, f32::NAN);
    let odd: [((u32, u32), [f32; 3]); 7] = [
        ((40, 40), [inf; 3]),
        ((60, 40), [-inf; 3]),
        ((80, 40), [nan, inf, -inf]),
        ((100, 40), [inf, nan, nan]),
        ((40, 80), [inf, 100.0, 50.0]),
        ((60, 80), [60.0, -inf, inf]),
        ((80, 80), [70.0, 90.0, -inf]),
    ];
    let coords: [f32; N] = std::array::from_fn(|i| 16.0 + start + i as f32 * step);
    let plan = cogzilla_proj::CoordPlan::<N>::Separable1D {
        origin: Default::default(),
        u: Box::new(coords),
        v: Box::new(coords),
        src_min_col: 0,
        src_max_col: W as i32 - 1,
        src_min_row: 0,
        src_max_row: W as i32 - 1,
        all_in_bounds: true,
    };
    let style = |lo: f32, hi: f32| RgbStyle {
        rescale_min: [lo; 3],
        rescale_max: [hi; 3],
        resample,
        format: OutputFormat::RawRgba,
    };
    let (rgb_style, sar_style) = (style(-51.0, 204.0), style(-5.0, 25.0));
    let single_style = |format| SingleBandStyle {
        rescale_min: -51.0,
        rescale_max: 204.0,
        colormap: ColormapName::Grayscale,
        resample,
        format,
    };
    let lee = SpeckleAlgorithm::Lee {
        window: 3,
        looks: 1.0,
        to_db: false,
    };
    for clean in [true, false] {
        // Without the NaN triples, only the infinities keep the source from being opaque.
        let bands: [DecodedBand; 3] = std::array::from_fn(|b| {
            f32_band(W, W, clean, -inf, inf, |x, y| {
                let special = odd.iter().find(|(at, _)| *at == (x, y)).map(|(_, v)| v[b]);
                match special {
                    Some(v) if !(clean && v.is_nan()) => v,
                    Some(_) => inf,
                    None => 20.0 + (x as f32 + y as f32) * 0.25 + b as f32 * 9.0,
                }
            })
        });
        let blocks = bands.each_ref().map(|band| [Some(band)]);
        let source = |b: usize| BandSource::new(W, W, W, W, 0, 0, 1, 1, &blocks[b]);
        let srcs = [source(0), source(1), source(2)];
        let sar = [source(0), source(1)];
        let speckle = |format| {
            cogzilla_kernel::render_speckle_tile(
                &plan,
                &sar.each_ref(),
                lee,
                Some(SpectralExpr::SarRgb),
                &single_style(format),
                Some(&RgbStyle {
                    format,
                    ..sar_style
                }),
            )
            .unwrap()
        };
        let speckle_bands = GpuBboxBands::Speckle {
            cache_key: None,
            srcs: &sar,
            algorithm: lee,
            post: Some(SpectralExpr::SarRgb),
        };
        let rgb_out = |style| GpuBboxOutput::StyledRgb {
            style,
            color_formula: None,
            return_mask: true,
        };
        let lut: [[u8; 3]; 256] = std::array::from_fn(|i| [i as u8; 3]);
        let lut_style = single_style(OutputFormat::RawRgba);
        let case = |name| format!("{name} {resample:?} start={start} step={step} clean={clean}");
        let render = |name, bands: &GpuBboxBands<'_>, out: &GpuBboxOutput<'_>| {
            gpu.render_bbox(separable(&coords, &coords), bands, out)
                .unwrap_or_else(|| panic!("{}: GPU must render", case(name)))
        };
        for (name, cpu, bands, out) in [
            (
                "rgb",
                cogzilla_kernel::render_rgb_bands(&plan, &srcs, &rgb_style),
                GpuBboxBands::Rgb {
                    cache_key: None,
                    srcs: &srcs,
                },
                rgb_out(&rgb_style),
            ),
            (
                "sar",
                cogzilla_kernel::render_sar_rgb(&plan, &sar, &sar_style),
                GpuBboxBands::SarRgb {
                    cache_key: None,
                    srcs: &sar,
                },
                rgb_out(&sar_style),
            ),
            (
                "speckle",
                speckle(OutputFormat::RawRgba),
                speckle_bands,
                rgb_out(&sar_style),
            ),
            (
                "single",
                cogzilla_kernel::render_single_band(&plan, &srcs[0], &lut_style),
                GpuBboxBands::Single {
                    cache_key: None,
                    src: &srcs[0],
                },
                GpuBboxOutput::StyledLut {
                    style: &lut_style,
                    rgb_lut: &lut,
                    return_mask: true,
                },
            ),
        ] {
            // The GPU leaves widened SAR and speckle kernels to the CPU.
            if step > 1.0 && matches!(name, "sar" | "speckle") {
                continue;
            }
            let gpu = render(name, &bands, &out);
            assert_eq!((cpu.len(), gpu.len()), (N * N * 4, N * N * 4));
            let transparent = cpu.chunks_exact(4).filter(|px| px[3] == 0).count();
            assert!(transparent > 0, "{}: no transparent pixel", case(name));
            for (i, (c, g)) in cpu.chunks_exact(4).zip(gpu.chunks_exact(4)).enumerate() {
                assert!(
                    c[3] == g[3] && rgb_diff(c, g) <= 1,
                    "{} at {:?}: cpu {c:?}, gpu {g:?}",
                    case(name),
                    (coords[i % N], coords[i / N]),
                );
            }
        }

        if step > 1.0 {
            continue;
        }
        // Raw filtered SAR has all three channels or none.
        let cpu = speckle(OutputFormat::RawF32);
        let raw = render(
            "raw speckle",
            &GpuBboxBands::Speckle {
                cache_key: None,
                srcs: &sar,
                algorithm: lee,
                post: Some(SpectralExpr::SarRgb),
            },
            &f32_out(resample),
        );
        assert_eq!(cpu.len(), raw.len());
        for (i, (c, g)) in cpu.chunks_exact(4).zip(raw.chunks_exact(4)).enumerate() {
            let (c, g) = (f32_at(c, 0), f32_at(g, 0));
            assert_eq!(c.is_nan(), g.is_nan(), "{} at {i}", case("raw speckle"));
        }
    }
}
