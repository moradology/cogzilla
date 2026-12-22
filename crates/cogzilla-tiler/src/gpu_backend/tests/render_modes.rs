use super::super::test_support::dem_bands;
use super::super::*;
use crate::ExprProgram;
use cogzilla_codec::{BandData, BlockStats, DecodedBand};
use cogzilla_kernel::{ColormapName, LuptonParams, RgbStyle, SpectralExpr};

#[test]
fn raw_f32_single_dem_and_expr_match_cpu() {
    let Some(gpu) = GpuBackend::try_init_test(64 * 1024 * 1024) else {
        eprintln!("skipping GPU RawF32 test (no adapter)");
        return;
    };

    let w = 256u32;
    let h = 256u32;
    let mk_band = |base: f32, amp: f32| -> DecodedBand {
        let mut vals = vec![0u16; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                vals[(y * w + x) as usize] =
                    (base + amp * (x as f32 * 0.04).sin() + (amp * 0.7) * (y as f32 * 0.05).cos())
                        .max(1.0) as u16;
            }
        }
        DecodedBand {
            width: w,
            height: h,
            data: BandData::U16 {
                data: vals.into_boxed_slice(),
                nodata: None,
            },
            stats: BlockStats {
                all_nodata: false,
                no_nodata: true,
                min: 1.0,
                max: 2500.0,
            },
        }
    };
    let b0 = mk_band(1200.0, 400.0);
    let b1 = mk_band(600.0, 200.0);
    let bl0 = [Some(&b0)];
    let bl1 = [Some(&b1)];
    let s0 = BandSource::new(w, h, w, h, 0, 0, 1, 1, &bl0);
    let s1 = BandSource::new(w, h, w, h, 0, 0, 1, 1, &bl1);

    let n = 512usize;
    let u_coords: Vec<f32> = (0..n)
        .map(|i| 4.0 + (i as f32 / n as f32) * 246.0)
        .collect();
    let v_coords: Vec<f32> = (0..n)
        .map(|i| 4.0 + (i as f32 / n as f32) * 246.0)
        .collect();
    let coords = BboxCoordSource::Separable {
        u: &u_coords,
        v: &v_coords,
    };

    // 1. Single-band RawF32 Lanczos
    if let Some(raw) = gpu.render_bbox(
        coords,
        &GpuBboxBands::Single {
            cache_key: GpuBackend::cog_slab_key(500, 0, DecodeMask::Apply, 0, &s0),
            src: &s0,
        },
        &GpuBboxOutput::F32 {
            resample: ResampleMode::Lanczos,
        },
    ) {
        assert_eq!(raw.len(), n * n * 4);
        let mut max_err = 0.0f32;
        for py in (4..n - 4).step_by(23) {
            for px in (4..n - 4).step_by(23) {
                let off = (py * n + px) * 4;
                let gv = f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
                let cv = cogzilla_kernel::sample_general_scaled(
                    &s0,
                    u_coords[px],
                    v_coords[py],
                    1.0,
                    1.0,
                    ResampleMode::Lanczos,
                );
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
            BboxCoordSource::Separable {
                u: &u_coords,
                v: &v_coords,
            },
            &dem_bands(
                GpuBackend::cog_slab_key(500, 0, DecodeMask::Apply, 0, &s0),
                &s0,
                DemTileParams {
                    algorithm: alg,
                    pixel_size_x_m: dx,
                    pixel_size_y_m: dy,
                },
            ),
            &GpuBboxOutput::F32 {
                resample: ResampleMode::Bilinear,
            },
        ) {
            assert_eq!(raw.len(), n * n * 4);
            let sample = |ix: usize, iy: usize| {
                cogzilla_kernel::sample_general_scaled(
                    &s0,
                    u_coords[ix],
                    v_coords[iy],
                    1.0,
                    1.0,
                    ResampleMode::Bilinear,
                )
            };
            let mut max_err = 0.0f32;
            for py in (4..n - 4).step_by(29) {
                for px in (4..n - 4).step_by(29) {
                    let off = (py * n + px) * 4;
                    let gv =
                        f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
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
            &GpuBboxOutput::F32 {
                resample: ResampleMode::Bilinear,
            },
        )
        .expect("TPI r=16 must run on GPU");
    assert_eq!(tpi16_gpu.len(), n * n * 4);

    // 3. Expr NDVI RawF32 Lanczos
    let ndvi = ExprProgram::compile("(b1-b2)/(b1+b2)").unwrap();
    let srcs = [s0, s1];
    let key = GpuBackend::multiband_key(500, 0, DecodeMask::Apply, &ndvi.used_bands, &srcs);
    if let Some(raw) = gpu.render_bbox(
        BboxCoordSource::Separable {
            u: &u_coords,
            v: &v_coords,
        },
        &GpuBboxBands::Expr {
            cache_key: key,
            srcs: &srcs,
            prog: &ndvi,
        },
        &GpuBboxOutput::F32 {
            resample: ResampleMode::Lanczos,
        },
    ) {
        assert_eq!(raw.len(), n * n * 4);
        let mut max_err = 0.0f32;
        for py in (4..n - 4).step_by(23) {
            for px in (4..n - 4).step_by(23) {
                let off = (py * n + px) * 4;
                let gv = f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
                let c0 = cogzilla_kernel::sample_general_scaled(
                    &srcs[0],
                    u_coords[px],
                    v_coords[py],
                    1.0,
                    1.0,
                    ResampleMode::Lanczos,
                );
                let c1 = cogzilla_kernel::sample_general_scaled(
                    &srcs[1],
                    u_coords[px],
                    v_coords[py],
                    1.0,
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
        let mut vals = vec![0u16; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                vals[(y * w + x) as usize] =
                    (base + amp * (x as f32 * 0.03).sin() + (amp * 0.6) * (y as f32 * 0.04).cos())
                        .max(10.0) as u16;
            }
        }
        DecodedBand {
            width: w,
            height: h,
            data: BandData::U16 {
                data: vals.into_boxed_slice(),
                nodata: None,
            },
            stats: BlockStats {
                all_nodata: false,
                no_nodata: true,
                min: 10.0,
                max: 2500.0,
            },
        }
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
    let u_coords: Vec<f32> = (0..n)
        .map(|i| 4.0 + (i as f32 / n as f32) * 246.0)
        .collect();
    let v_coords: Vec<f32> = (0..n)
        .map(|i| 4.0 + (i as f32 / n as f32) * 246.0)
        .collect();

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
            BboxCoordSource::Separable {
                u: &u_coords,
                v: &v_coords,
            },
            &GpuBboxBands::Spectral {
                cache_key: key,
                srcs,
                expr,
            },
            &GpuBboxOutput::F32 {
                resample: ResampleMode::Lanczos,
            },
        ) {
            assert_eq!(raw.len(), n * n * 4);
            let mut max_err = 0.0f32;
            for py in (8..n - 8).step_by(29) {
                for px in (8..n - 8).step_by(29) {
                    let off = (py * n + px) * 4;
                    let gv =
                        f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
                    let mut vals = [0.0f32; 4];
                    for (b_i, slot) in vals[..expr.required_bands()].iter_mut().enumerate() {
                        *slot = cogzilla_kernel::sample_general_scaled(
                            &all_srcs[b_i],
                            u_coords[px],
                            v_coords[py],
                            1.0,
                            1.0,
                            ResampleMode::Lanczos,
                        );
                    }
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
        let mut vals = vec![0u16; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                // Spans 300 (dark water) to >15000 (bright glint/cloud) across the tile.
                let t = (x as f32 / w as f32).powi(2);
                vals[(y * w + x) as usize] = (bias
                    + scale * (200.0 + 15_000.0 * t + 300.0 * (y as f32 * 0.05).sin()))
                .clamp(0.0, 65000.0) as u16;
            }
        }
        DecodedBand {
            width: w,
            height: h,
            data: BandData::U16 {
                data: vals.into_boxed_slice(),
                nodata: None,
            },
            stats: BlockStats {
                all_nodata: false,
                no_nodata: true,
                min: 0.0,
                max: 65000.0,
            },
        }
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
    let u_coords: Vec<f32> = (0..n)
        .map(|i| 4.0 + (i as f32 / n as f32) * 246.0)
        .collect();
    let v_coords: Vec<f32> = (0..n)
        .map(|i| 4.0 + (i as f32 / n as f32) * 246.0)
        .collect();
    let cf = "Saturation 1.25".parse::<ColorFormula>().unwrap();
    let key = GpuBackend::multiband_key(889, 0, DecodeMask::Apply, &[1, 2, 3], &srcs);
    if let Some(gpu_rgba) = gpu.render_bbox(
        BboxCoordSource::Separable {
            u: &u_coords,
            v: &v_coords,
        },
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
                let cr = cogzilla_kernel::sample_general_scaled(
                    &srcs[0],
                    u_coords[px],
                    v_coords[py],
                    1.0,
                    1.0,
                    ResampleMode::Bilinear,
                );
                let cg = cogzilla_kernel::sample_general_scaled(
                    &srcs[1],
                    u_coords[px],
                    v_coords[py],
                    1.0,
                    1.0,
                    ResampleMode::Bilinear,
                );
                let cb = cogzilla_kernel::sample_general_scaled(
                    &srcs[2],
                    u_coords[px],
                    v_coords[py],
                    1.0,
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
                for c in 0..3 {
                    max_diff = max_diff.max((cpu_px[c] as i32 - gpu_rgba[off + c] as i32).abs());
                }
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
fn batched_single_band_tiles_match_single_render() {
    let Some(gpu) = GpuBackend::try_init_test(64 * 1024 * 1024) else {
        eprintln!("skipping GPU batch test (no adapter)");
        return;
    };

    let w = 512u32;
    let h = 512u32;
    let mut vals = vec![0u16; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            vals[(y * w + x) as usize] =
                (800.0 + 500.0 * (x as f32 * 0.02).sin() + 350.0 * (y as f32 * 0.03).cos()) as u16;
        }
    }
    let b0 = DecodedBand {
        width: w,
        height: h,
        data: BandData::U16 {
            data: vals.into_boxed_slice(),
            nodata: None,
        },
        stats: BlockStats {
            all_nodata: false,
            no_nodata: true,
            min: 0.0,
            max: 2000.0,
        },
    };
    let blocks = [Some(&b0)];
    let src = BandSource::new(w, h, w, h, 0, 0, 1, 1, &blocks);

    // 16 tiles (4x4 grid of 256x256 tiles) sampling sub-windows of the 512x512 slab
    let n = 256usize;
    let mut u_vecs = Vec::with_capacity(16);
    let mut v_vecs = Vec::with_capacity(16);
    for ty in 0..4 {
        for tx in 0..4 {
            let u0 = 8.0 + (tx as f32) * 120.0;
            let v0 = 8.0 + (ty as f32) * 120.0;
            u_vecs.push(
                (0..n)
                    .map(|i| u0 + (i as f32) * (116.0 / n as f32))
                    .collect::<Vec<_>>(),
            );
            v_vecs.push(
                (0..n)
                    .map(|i| v0 + (i as f32) * (116.0 / n as f32))
                    .collect::<Vec<_>>(),
            );
        }
    }
    let local: Vec<_> = u_vecs
        .iter()
        .zip(&v_vecs)
        .enumerate()
        .map(|(i, (u, v))| {
            let origin = cogzilla_proj::PlanOrigin {
                col: (i % 4) as i32 * 116,
                row: (i / 4) as i32 * 116,
            };
            (
                u.iter().map(|x| x - origin.col as f32).collect::<Vec<_>>(),
                v.iter().map(|y| y - origin.row as f32).collect::<Vec<_>>(),
                origin,
            )
        })
        .collect();
    let uvs: Vec<_> = local
        .iter()
        .map(|(u, v, o)| (u.as_slice(), v.as_slice(), *o))
        .collect();

    let style = SingleBandStyle {
        rescale_min: 0.0,
        rescale_max: 2000.0,
        colormap: ColormapName::Viridis,
        resample: ResampleMode::Lanczos,
        format: OutputFormat::RawRgba,
    };
    if let Some(batch) = gpu.try_render_single_band_batch(
        CogBandSourceId {
            cog_id: 4242,
            ifd_idx: 0,
            band0: 0,
        },
        n,
        &uvs,
        &src,
        &style,
    ) {
        assert_eq!(batch.len(), 16);
        // Every tile in the 3D batch must match single-tile GPU render bit-identically
        for idx in [0usize, 5, 10, 15] {
            let single = gpu
                .render_bbox(
                    BboxCoordSource::Separable {
                        u: &u_vecs[idx],
                        v: &v_vecs[idx],
                    },
                    &GpuBboxBands::Single {
                        cache_key: GpuBackend::cog_slab_key(4242, 0, DecodeMask::Apply, 0, &src),
                        src: &src,
                    },
                    &GpuBboxOutput::StyledLut {
                        style: &style,
                        rgb_lut: style.colormap.lut().rgb_table(),
                        return_mask: true,
                    },
                )
                .expect("warm single tile should render on GPU");
            assert_eq!(
                batch[idx], single,
                "batched tile {idx} differed from single render"
            );
        }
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
        let mut vals = vec![0u16; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                vals[(y * w + x) as usize] =
                    (base + amp * (x as f32 * 0.03).sin() + (amp * 0.5) * (y as f32 * 0.04).cos())
                        .max(5.0) as u16;
            }
        }
        DecodedBand {
            width: w,
            height: h,
            data: BandData::U16 {
                data: vals.into_boxed_slice(),
                nodata: None,
            },
            stats: BlockStats {
                all_nodata: false,
                no_nodata: true,
                min: 5.0,
                max: 2500.0,
            },
        }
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
    let u_coords: Vec<f32> = (0..n)
        .map(|i| 4.0 + (i as f32 / n as f32) * 246.0)
        .collect();
    let v_coords: Vec<f32> = (0..n)
        .map(|i| 4.0 + (i as f32 / n as f32) * 246.0)
        .collect();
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
        BboxCoordSource::Separable {
            u: &u_coords,
            v: &v_coords,
        },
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
                let p0 = cogzilla_kernel::sample_general_scaled(
                    &srcs[0],
                    u_coords[px],
                    v_coords[py],
                    1.0,
                    1.0,
                    ResampleMode::Lanczos,
                );
                let p1 = cogzilla_kernel::sample_general_scaled(
                    &srcs[1],
                    u_coords[px],
                    v_coords[py],
                    1.0,
                    1.0,
                    ResampleMode::Lanczos,
                );
                let vv = 10.0 * p0.log10();
                let vh = 10.0 * p1.log10();
                let [cr, cg, cb] = cf.apply([
                    ((vv - style.rescale_min[0]) * inv[0]).clamp(0.0, 255.0) as u8,
                    ((vh - style.rescale_min[1]) * inv[1]).clamp(0.0, 255.0) as u8,
                    (((vv - vh) - style.rescale_min[2]) * inv[2]).clamp(0.0, 255.0) as u8,
                ]);
                let off = (py * n + px) * 4;
                assert_eq!(rgba[off + 3], 255);
                max_diff = max_diff
                    .max((cr as i32 - rgba[off] as i32).abs())
                    .max((cg as i32 - rgba[off + 1] as i32).abs())
                    .max((cb as i32 - rgba[off + 2] as i32).abs());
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
    let data: Vec<u16> = (0..(w * h))
        .map(|i| 100 + ((i % w) * 3 + (i / w) * 2) as u16)
        .collect();
    let band = DecodedBand {
        width: w,
        height: h,
        data: BandData::U16 {
            data: data.into_boxed_slice(),
            nodata: None,
        },
        stats: BlockStats {
            all_nodata: false,
            no_nodata: true,
            min: 100.0,
            max: 1400.0,
        },
    };
    let refs = [Some(&band)];
    let src = BandSource::new(w, h, w, h, 0, 0, 1, 1, &refs);
    let n = 512usize;
    let u_coords: Vec<f32> = (0..n)
        .map(|i| 4.0 + i as f32 * (246.0 / n as f32))
        .collect();
    let v_coords: Vec<f32> = (0..n)
        .map(|i| 4.0 + i as f32 * (246.0 / n as f32))
        .collect();
    let style = SingleBandStyle {
        rescale_min: 100.0,
        rescale_max: 1400.0,
        colormap: ColormapName::Viridis,
        resample: ResampleMode::Lanczos,
        format: OutputFormat::RawRgba,
    };
    if let Some(rgba) = gpu.render_bbox(
        BboxCoordSource::Separable {
            u: &u_coords,
            v: &v_coords,
        },
        &GpuBboxBands::Single {
            cache_key: GpuBackend::cog_slab_key(9090, 0, DecodeMask::Apply, 0, &src),
            src: &src,
        },
        &GpuBboxOutput::StyledLut {
            style: &style,
            rgb_lut: &folded,
            return_mask: true,
        },
    ) {
        assert_eq!(rgba.len(), n * n * 4);
        let inv255 = 255.0 / 1300.0;
        let mut max_diff = 0i32;
        for py in (8..n - 8).step_by(29) {
            for px in (8..n - 8).step_by(29) {
                let v = cogzilla_kernel::sample_general_scaled(
                    &src,
                    u_coords[px],
                    v_coords[py],
                    1.0,
                    1.0,
                    ResampleMode::Lanczos,
                );
                let ci = ((v - 100.0) * inv255).clamp(0.0, 255.0) as usize;
                let [cr, cg, cb] = cf.apply([entries[ci][0], entries[ci][1], entries[ci][2]]);
                let off = (py * n + px) * 4;
                assert_eq!(rgba[off + 3], 255);
                max_diff = max_diff
                    .max((cr as i32 - rgba[off] as i32).abs())
                    .max((cg as i32 - rgba[off + 1] as i32).abs())
                    .max((cb as i32 - rgba[off + 2] as i32).abs());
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
        let vals: Vec<u16> = (0..(w * h))
            .map(|i| base + ((i % w) as u16 * sx) + ((i / w) as u16 * sy))
            .collect();
        DecodedBand {
            width: w,
            height: h,
            data: BandData::U16 {
                data: vals.into_boxed_slice(),
                nodata: None,
            },
            stats: BlockStats {
                all_nodata: false,
                no_nodata: true,
                min: 10.0,
                max: 2500.0,
            },
        }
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
    let u_coords: Vec<f32> = (0..n)
        .map(|i| 4.0 + i as f32 * (246.0 / n as f32))
        .collect();
    let v_coords: Vec<f32> = (0..n)
        .map(|i| 4.0 + i as f32 * (246.0 / n as f32))
        .collect();

    if let Some(rgba) = gpu.render_bbox(
        BboxCoordSource::Separable {
            u: &u_coords,
            v: &v_coords,
        },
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
                let s0 = cogzilla_kernel::sample_general_scaled(
                    &srcs[0],
                    u_coords[px],
                    v_coords[py],
                    1.0,
                    1.0,
                    ResampleMode::Lanczos,
                );
                let s1 = cogzilla_kernel::sample_general_scaled(
                    &srcs[1],
                    u_coords[px],
                    v_coords[py],
                    1.0,
                    1.0,
                    ResampleMode::Lanczos,
                );
                let s2 = cogzilla_kernel::sample_general_scaled(
                    &srcs[2],
                    u_coords[px],
                    v_coords[py],
                    1.0,
                    1.0,
                    ResampleMode::Lanczos,
                );
                let vr = (s0 - s1) / (s0 + s1);
                let vg = s1 * 0.001;
                let vb = s2.sqrt() * 0.02;
                let [cr, cg, cb] = cf.apply([
                    ((vr - style.rescale_min[0]) * inv[0]).clamp(0.0, 255.0) as u8,
                    ((vg - style.rescale_min[1]) * inv[1]).clamp(0.0, 255.0) as u8,
                    ((vb - style.rescale_min[2]) * inv[2]).clamp(0.0, 255.0) as u8,
                ]);
                let off = (py * n + px) * 4;
                assert_eq!(rgba[off + 3], 255);
                max_diff = max_diff
                    .max((cr as i32 - rgba[off] as i32).abs())
                    .max((cg as i32 - rgba[off + 1] as i32).abs())
                    .max((cb as i32 - rgba[off + 2] as i32).abs());
            }
        }
        assert!(
            max_diff <= 4,
            "CustomExprRgb + ColorFormula max channel diff {max_diff} > 4"
        );
    }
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
        let mut slab = cogzilla_codec::AlignedF32Slab::filled((src_w * src_h) as usize, 0.0);
        let vals = slab.as_mut_slice();
        for y in 0..src_h {
            for x in 0..src_w {
                let idx = (y * src_w + x) as usize;
                // Include a small NaN nodata patch to exercise weight-loss fallback.
                if (20..36).contains(&x) && (20..36).contains(&y) {
                    vals[idx] = f32::NAN;
                } else {
                    vals[idx] = 500.0
                        + amp * (x as f32 * 0.09 + phase).sin()
                        + (amp * 0.6) * (y as f32 * 0.11 - phase).cos()
                        + 0.4 * ((x + y) as f32);
                }
            }
        }
        DecodedBand {
            width: src_w,
            height: src_h,
            data: BandData::F32(slab),
            stats: BlockStats {
                all_nodata: false,
                no_nodata: false,
                min: 0.0,
                max: 1000.0,
            },
        }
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
    let s2 = &rgb_srcs[2];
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
        let coords = BboxCoordSource::Separable {
            u: &u_coords,
            v: &v_coords,
        };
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
                    &GpuBboxBands::Single {
                        cache_key: GpuBackend::cog_slab_key(9100, 0, DecodeMask::Apply, 0, s0),
                        src: s0,
                    },
                    &GpuBboxOutput::StyledLut {
                        style: &cm_style,
                        rgb_lut: lut.rgb_table(),
                        return_mask: true,
                    },
                )
                .unwrap_or_else(|| {
                    panic!("expected GPU widened colormap at scale={scale} mode={mode:?}")
                });
            assert_eq!(cm_rgba.len(), dst_n * dst_n * 4);
            let mut cm_max_diff = 0i32;
            for py in 0..dst_n {
                for px in 0..dst_n {
                    let cv = cogzilla_kernel::sample_general_scaled(
                        s0,
                        u_coords[px],
                        v_coords[py],
                        eff_scale,
                        eff_scale,
                        mode,
                    );
                    let off = (py * dst_n + px) * 4;
                    if !cv.is_finite() {
                        assert_eq!(
                            cm_rgba[off + 3],
                            0,
                            "colormap nodata alpha mismatch at ({px},{py}) scale={scale} mode={mode:?}"
                        );
                    } else {
                        assert_eq!(
                            cm_rgba[off + 3],
                            255,
                            "colormap valid alpha mismatch at ({px},{py}) scale={scale} mode={mode:?}"
                        );
                        let ci = ((cv - 0.0) * (255.0 / 1000.0)).clamp(0.0, 255.0) as usize;
                        for ch in 0..3 {
                            cm_max_diff = cm_max_diff.max(
                                (lut.rgb_table()[ci][ch] as i32 - cm_rgba[off + ch] as i32).abs(),
                            );
                        }
                    }
                }
            }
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
            let mut rgb_max_diff = 0i32;
            for py in 0..dst_n {
                for px in 0..dst_n {
                    let off = (py * dst_n + px) * 4;
                    let c = [
                        cogzilla_kernel::sample_general_scaled(
                            s0,
                            u_coords[px],
                            v_coords[py],
                            eff_scale,
                            eff_scale,
                            mode,
                        ),
                        cogzilla_kernel::sample_general_scaled(
                            s1,
                            u_coords[px],
                            v_coords[py],
                            eff_scale,
                            eff_scale,
                            mode,
                        ),
                        cogzilla_kernel::sample_general_scaled(
                            s2,
                            u_coords[px],
                            v_coords[py],
                            eff_scale,
                            eff_scale,
                            mode,
                        ),
                    ];
                    if c.iter().all(|v| !v.is_finite()) {
                        assert_eq!(rgb_rgba[off + 3], 0);
                    } else {
                        assert_eq!(rgb_rgba[off + 3], 255);
                        for ch in 0..3 {
                            let expected = if c[ch].is_finite() {
                                (c[ch] * (255.0 / 1000.0)).clamp(0.0, 255.0) as i32
                            } else {
                                0
                            };
                            rgb_max_diff =
                                rgb_max_diff.max((expected - rgb_rgba[off + ch] as i32).abs());
                        }
                    }
                }
            }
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
                    &GpuBboxOutput::StyledLut {
                        style: &expr_style,
                        rgb_lut: lut.rgb_table(),
                        return_mask: true,
                    },
                )
                .unwrap_or_else(|| {
                    panic!("expected GPU widened Expr at scale={scale} mode={mode:?}")
                });
            assert_eq!(expr_rgba.len(), dst_n * dst_n * 4);
            let mut expr_max_diff = 0i32;
            for py in 0..dst_n {
                for px in 0..dst_n {
                    let v0 = cogzilla_kernel::sample_general_scaled(
                        s0,
                        u_coords[px],
                        v_coords[py],
                        eff_scale,
                        eff_scale,
                        mode,
                    );
                    let v1 = cogzilla_kernel::sample_general_scaled(
                        s1,
                        u_coords[px],
                        v_coords[py],
                        eff_scale,
                        eff_scale,
                        mode,
                    );
                    let cv = v0 - v1;
                    let off = (py * dst_n + px) * 4;
                    if !cv.is_finite() {
                        assert_eq!(expr_rgba[off + 3], 0);
                    } else {
                        assert_eq!(expr_rgba[off + 3], 255);
                        let ci = ((cv + 500.0) * (255.0 / 1000.0)).clamp(0.0, 255.0) as usize;
                        for ch in 0..3 {
                            expr_max_diff = expr_max_diff.max(
                                (lut.rgb_table()[ci][ch] as i32 - expr_rgba[off + ch] as i32).abs(),
                            );
                        }
                    }
                }
            }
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
            BboxCoordSource::Separable {
                u: &u_over,
                v: &v_over,
            },
            &GpuBboxBands::Single {
                cache_key: GpuBackend::cog_slab_key(9103, 0, DecodeMask::Apply, 0, s0),
                src: s0
            },
            &GpuBboxOutput::StyledLut {
                style: &over_style,
                rgb_lut: lut.rgb_table(),
                return_mask: true
            },
        )
        .is_none(),
        "scale > 4.0 must return None to fall back to CPU"
    );
}

#[tokio::test]
async fn gpu_widened_downsampling_tile_batch_and_f32_paths_match_cpu() {
    let Some(gpu) = GpuBackend::try_init_always_async(64 * 1024 * 1024).await else {
        eprintln!("skipping GPU widened tile/batch/f32 parity test (no adapter)");
        return;
    };

    let src_w = 256u32;
    let src_h = 256u32;
    let mk_band = |phase: f32, amp: f32| -> DecodedBand {
        let mut slab = cogzilla_codec::AlignedF32Slab::filled((src_w * src_h) as usize, 0.0);
        let vals = slab.as_mut_slice();
        for y in 0..src_h {
            for x in 0..src_w {
                let idx = (y * src_w + x) as usize;
                if (28..40).contains(&x) && (28..40).contains(&y) {
                    vals[idx] = f32::NAN;
                } else {
                    vals[idx] = 500.0
                        + amp * (x as f32 * 0.09 + phase).sin()
                        + (amp * 0.6) * (y as f32 * 0.11 - phase).cos()
                        + 0.35 * ((x + y) as f32);
                }
            }
        }
        DecodedBand {
            width: src_w,
            height: src_h,
            data: BandData::F32(slab),
            stats: BlockStats {
                all_nodata: false,
                no_nodata: false,
                min: 0.0,
                max: 1000.0,
            },
        }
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
    let s2 = &rgb_srcs[2];

    const N: usize = 64;
    let scale = 2.0f32;
    let eff_scale = cogzilla_kernel::render::gdal_kernel_scale(scale);
    let u0: Vec<f32> = (0..N).map(|i| 8.0 + i as f32 * scale).collect();
    let v0: Vec<f32> = (0..N).map(|i| 8.0 + i as f32 * scale).collect();
    let u1: Vec<f32> = (0..N).map(|i| 96.0 + i as f32 * scale).collect();
    let v1: Vec<f32> = (0..N).map(|i| 96.0 + i as f32 * scale).collect();
    let coords = BboxCoordSource::Separable { u: &u0, v: &v0 };
    let lut = ColormapName::Viridis.lut();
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
        // 1. tile.rs `try_render_single_band_batch` at scale=2.0 (widened batch_tile.wgsl)
        let batch_style = SingleBandStyle {
            rescale_min: 0.0,
            rescale_max: 1000.0,
            colormap: ColormapName::Viridis,
            resample: mode,
            format: OutputFormat::RawRgba,
        };
        let batch = gpu
            .try_render_single_band_batch(
                CogBandSourceId {
                    cog_id: 9200,
                    ifd_idx: 0,
                    band0: 0,
                },
                N,
                &[
                    (&u0, &v0, Default::default()),
                    (&u1, &v1, Default::default()),
                ],
                s0,
                &batch_style,
            )
            .unwrap_or_else(|| panic!("expected GPU widened batch tile at mode={mode:?}"));
        assert_eq!(batch.len(), 2);
        let single0 = gpu
            .render_bbox(
                coords,
                &GpuBboxBands::Single {
                    cache_key: GpuBackend::cog_slab_key(9200, 0, DecodeMask::Apply, 0, s0),
                    src: s0,
                },
                &GpuBboxOutput::StyledLut {
                    style: &batch_style,
                    rgb_lut: lut.rgb_table(),
                    return_mask: true,
                },
            )
            .expect("single-band widened render must succeed");
        assert_eq!(
            batch[0], single0,
            "widened batch tile 0 must match single-band widened render bit-identically ({mode:?})"
        );
        let mut batch_max_diff = 0i32;
        for py in 0..N {
            for px in 0..N {
                let cv = cogzilla_kernel::sample_general_scaled(
                    s0, u1[px], v1[py], eff_scale, eff_scale, mode,
                );
                let off = (py * N + px) * 4;
                if !cv.is_finite() {
                    assert_eq!(batch[1][off + 3], 0);
                } else {
                    assert_eq!(batch[1][off + 3], 255);
                    let ci = (cv * (255.0 / 1000.0)).clamp(0.0, 255.0) as usize;
                    for ch in 0..3 {
                        batch_max_diff = batch_max_diff.max(
                            (lut.rgb_table()[ci][ch] as i32 - batch[1][off + ch] as i32).abs(),
                        );
                    }
                }
            }
        }
        assert!(
            batch_max_diff <= 4,
            "widened batch tile 1 CPU parity failed ({mode:?}): max_diff={batch_max_diff}"
        );

        // 2. tile.rs `try_render_rgb` (plain RGB CoordPlan path) at scale=2.0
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
        let mut rgb_max_diff = 0i32;
        for py in 0..N {
            for px in 0..N {
                let off = (py * N + px) * 4;
                let c = [
                    cogzilla_kernel::sample_general_scaled(
                        s0, u0[px], v0[py], eff_scale, eff_scale, mode,
                    ),
                    cogzilla_kernel::sample_general_scaled(
                        s1, u0[px], v0[py], eff_scale, eff_scale, mode,
                    ),
                    cogzilla_kernel::sample_general_scaled(
                        s2, u0[px], v0[py], eff_scale, eff_scale, mode,
                    ),
                ];
                if c.iter().all(|v| !v.is_finite()) {
                    assert_eq!(tile_rgb[off + 3], 0);
                } else {
                    assert_eq!(tile_rgb[off + 3], 255);
                    for ch in 0..3 {
                        let expected = if c[ch].is_finite() {
                            (c[ch] * (255.0 / 1000.0)).clamp(0.0, 255.0) as i32
                        } else {
                            0
                        };
                        rgb_max_diff =
                            rgb_max_diff.max((expected - tile_rgb[off + ch] as i32).abs());
                    }
                }
            }
        }
        assert!(
            rgb_max_diff <= 2,
            "widened tile RGB parity failed ({mode:?}): max_diff={rgb_max_diff}"
        );

        // 3. bbox.rs single-band f32 at scale=2.0
        let f32_single = gpu
            .render_bbox(
                coords,
                &GpuBboxBands::Single {
                    cache_key: GpuBackend::cog_slab_key(9202, 0, DecodeMask::Apply, 0, s0),
                    src: s0,
                },
                &GpuBboxOutput::F32 { resample: mode },
            )
            .unwrap_or_else(|| panic!("expected GPU widened single-band f32 at mode={mode:?}"));
        assert_eq!(f32_single.len(), N * N * 4);
        let mut f32_max_err = 0.0f32;
        for py in 0..N {
            for px in 0..N {
                let off = (py * N + px) * 4;
                let gv = f32::from_le_bytes(f32_single[off..off + 4].try_into().unwrap());
                let cv = cogzilla_kernel::sample_general_scaled(
                    s0, u0[px], v0[py], eff_scale, eff_scale, mode,
                );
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

        // 4. expr_translate.rs expression f32 at scale=2.0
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
                &GpuBboxOutput::F32 { resample: mode },
            )
            .unwrap_or_else(|| panic!("expected GPU widened expr f32 at mode={mode:?}"));
        assert_eq!(f32_expr.len(), N * N * 4);
        let mut expr_max_err = 0.0f32;
        for py in 0..N {
            for px in 0..N {
                let off = (py * N + px) * 4;
                let gv = f32::from_le_bytes(f32_expr[off..off + 4].try_into().unwrap());
                let c0 = cogzilla_kernel::sample_general_scaled(
                    s0, u0[px], v0[py], eff_scale, eff_scale, mode,
                );
                let c1 = cogzilla_kernel::sample_general_scaled(
                    s1, u0[px], v0[py], eff_scale, eff_scale, mode,
                );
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

        // 5. speckle_rgb.rs Lupton f32 at scale=2.0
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

    // Scale > MAX_GPU_WIDEN_SCALE (4.0) must still return None for batch tiles.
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
        gpu.try_render_single_band_batch(
            CogBandSourceId {
                cog_id: 9205,
                ifd_idx: 0,
                band0: 0,
            },
            32,
            &[
                (&u_over, &v_over, Default::default()),
                (&u_over, &v_over, Default::default())
            ],
            s0,
            &over_style,
        )
        .is_none(),
        "batch scale > 4.0 must return None to fall back to CPU"
    );
}
