use super::super::test_support::*;
use super::super::*;
use cogzilla_codec::{BandData, BlockStats, DecodedBand};
use cogzilla_kernel::{ColormapName, RgbStyle, SpeckleAlgorithm, SpectralExpr, sample_cubic};
use cogzilla_proj::CoordPlan;

#[tokio::test]
async fn commit2_tpi_windowed_and_speckle_parity() {
    let Some(gpu) = GpuBackend::try_init_always_async(64 * 1024 * 1024).await else {
        return;
    };
    const N: usize = 128;
    let mut dem_slab = cogzilla_codec::AlignedF32Slab::new_uninit(N * N);
    let mut sar_vv_slab = cogzilla_codec::AlignedF32Slab::new_uninit(N * N);
    let mut sar_vh_slab = cogzilla_codec::AlignedF32Slab::new_uninit(N * N);
    for y in 0..N {
        for x in 0..N {
            let idx = y * N + x;
            let xf = x as f32;
            let yf = y as f32;
            // DEM with ~4000 m alpine elevation offset + local ridges
            dem_slab.as_mut_slice()[idx] =
                4000.0 + 45.0 * (xf * 0.11).sin() * (yf * 0.09).cos() + 0.8 * xf - 0.5 * yf;
            // High-mean low-CV SAR backscatter (mu = 1e4, sigma ~ 1.0) to stress variance cancellation
            let hash = (((x * 73856093) ^ (y * 19349663)) & 1023) as f32 / 1023.0 - 0.5;
            let edge_jump = if x > N / 2 { 2500.0 } else { 0.0 };
            sar_vv_slab.as_mut_slice()[idx] = 10000.0 + edge_jump + 2.0 * hash;
            sar_vh_slab.as_mut_slice()[idx] = 2500.0 + 0.4 * edge_jump + 1.5 * hash;
        }
    }
    let mk_band = |slab: cogzilla_codec::AlignedF32Slab, min: f32, max: f32| DecodedBand {
        width: N as u32,
        height: N as u32,
        data: BandData::F32(slab),
        stats: BlockStats {
            all_nodata: false,
            no_nodata: true,
            min,
            max,
        },
    };
    let b_dem = mk_band(dem_slab, 3800.0, 4200.0);
    let b_vv = mk_band(sar_vv_slab, 9990.0, 13000.0);
    let b_vh = mk_band(sar_vh_slab, 2490.0, 4000.0);
    let g_dem = [Some(&b_dem)];
    let g_vv = [Some(&b_vv)];
    let g_vh = [Some(&b_vh)];
    let src_dem = BandSource::new(N as u32, N as u32, N as u32, N as u32, 0, 0, 1, 1, &g_dem);
    let src_vv = BandSource::new(N as u32, N as u32, N as u32, N as u32, 0, 0, 1, 1, &g_vv);
    let src_vh = BandSource::new(N as u32, N as u32, N as u32, N as u32, 0, 0, 1, 1, &g_vh);

    let mut u = Box::new([0.0f32; N]);
    let mut v = Box::new([0.0f32; N]);
    for i in 0..N {
        let c = 1.0 + (i as f32) * ((N as f32 - 3.0) / (N as f32 - 1.0));
        u[i] = c;
        v[i] = c;
    }
    let u_vec = u.to_vec();
    let v_vec = v.to_vec();
    let coords = separable(&u_vec, &v_vec);
    let plan = CoordPlan::<N>::Separable1D {
        origin: Default::default(),
        u,
        v,
        src_min_col: 0,
        src_max_col: (N - 1) as i32,
        src_min_row: 0,
        src_max_row: (N - 1) as i32,
        all_in_bounds: true,
    };

    // 1. Multi-scale TPI(r=4, 16, 32) RawF32 + Rgba8 + radius_m resolution parity
    for (radius, radius_m, normalize) in [
        (4, None, false),
        (16, None, true),
        (32, None, false),
        (1, Some(480.0), true),
    ] {
        let alg = DemAlgorithm::Tpi {
            radius,
            radius_m,
            normalize,
        };
        let style_f32 = SingleBandStyle {
            rescale_min: -40.0,
            rescale_max: 40.0,
            colormap: ColormapName::Grayscale,
            resample: ResampleMode::Bilinear,
            format: OutputFormat::RawF32,
        };
        let gpu_tpi = gpu
            .render_bbox(
                coords,
                &dem_bands(None, &src_dem, DemTileParams::isotropic(alg, 30.0)),
                &f32_out(ResampleMode::Bilinear),
            )
            .expect("TPI r=2..32 must execute on GPU");
        let cpu_tpi =
            cogzilla_kernel::render_dem_algorithm::<N>(&plan, &src_dem, alg, 30.0, &style_f32);
        assert_eq!(gpu_tpi.len(), cpu_tpi.len());
        let mut max_err = 0.0f32;
        for (gc, cc) in gpu_tpi.chunks_exact(4).zip(cpu_tpi.chunks_exact(4)) {
            let gv = f32_at(gc, 0);
            let cv = f32_at(cc, 0);
            assert_eq!(gv.is_finite(), cv.is_finite());
            if gv.is_finite() {
                max_err = max_err.max((gv - cv).abs());
            }
        }
        assert!(
            max_err <= 2e-3,
            "TPI {alg:?} RawF32 max err {max_err} > 2e-3"
        );

        let gpu_rgba = gpu
            .try_render_dem::<N>(
                Some(CogBandSourceId {
                    cog_id: 902,
                    ifd_idx: 0,
                    band0: 0,
                }),
                &plan,
                &src_dem,
                DemTileParams::isotropic(alg, 30.0),
                &SingleBandStyle {
                    format: OutputFormat::RawRgba,
                    ..style_f32
                },
            )
            .await
            .expect("TPI RGBA8 on GPU");
        let cpu_rgba = cogzilla_kernel::render_dem_algorithm::<N>(
            &plan,
            &src_dem,
            alg,
            30.0,
            &SingleBandStyle {
                format: OutputFormat::RawRgba,
                ..style_f32
            },
        );
        let max_px_diff = gpu_rgba
            .iter()
            .zip(cpu_rgba.iter())
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        assert!(
            max_px_diff <= 1,
            "TPI {alg:?} RGBA8 max diff {max_px_diff} > 1"
        );
    }

    // 2. Lee & GammaMap Speckle RawF32 on mu=1e4, sigma=1.0 stress data (checks zero variance cancellation!)
    for alg in [
        SpeckleAlgorithm::Lee {
            window: 5,
            looks: 1.0,
            to_db: false,
        },
        SpeckleAlgorithm::Lee {
            window: 15,
            looks: 2.0,
            to_db: true,
        },
        SpeckleAlgorithm::GammaMap {
            window: 7,
            looks: 1.0,
            to_db: false,
        },
        SpeckleAlgorithm::GammaMap {
            window: 15,
            looks: 4.0,
            to_db: true,
        },
    ] {
        let srcs1 = [BandSource::new(
            N as u32, N as u32, N as u32, N as u32, 0, 0, 1, 1, &g_vv,
        )];
        let style1 = SingleBandStyle {
            rescale_min: 0.0,
            rescale_max: 15000.0,
            colormap: ColormapName::Grayscale,
            resample: ResampleMode::Nearest,
            format: OutputFormat::RawF32,
        };
        let gpu_sp = gpu
            .try_render_speckle::<N>(
                CogMultiBandSourceId {
                    cog_id: 910,
                    ifd_idx: 0,
                    bands_1based: &[1],
                },
                &plan,
                &srcs1,
                &SpeckleTileSpec {
                    algorithm: alg,
                    post: None,
                    single_style: &style1,
                    rgb_style: None,
                },
            )
            .await
            .expect("GPU must run 1-band Speckle RawF32");
        let cpu_sp =
            cogzilla_kernel::render_speckle_tile::<N>(&plan, &[&src_vv], alg, None, &style1, None)
                .unwrap();
        assert_eq!(gpu_sp.len(), cpu_sp.len());
        let mut max_rel_err = 0.0f64;
        for (gc, cc) in gpu_sp.chunks_exact(4).zip(cpu_sp.chunks_exact(4)) {
            let gv = f32_at(gc, 0) as f64;
            let cv = f32_at(cc, 0) as f64;
            assert_eq!(gv.is_finite(), cv.is_finite());
            if gv.is_finite() {
                let rel = (gv - cv).abs() / cv.abs().max(1.0);
                max_rel_err = max_rel_err.max(rel);
            }
        }
        let tol = if alg.to_db() { 5e-4 } else { 1e-4 };
        assert!(
            max_rel_err <= tol,
            "Speckle {alg:?} RawF32 max rel err {max_rel_err} > {tol}"
        );
    }

    // 3. Multi-band Speckle -> SarRgb (RGBA8 + ColorFormula + RawF32) and NormalizedDiff post-op
    let sar_srcs = [
        BandSource::new(N as u32, N as u32, N as u32, N as u32, 0, 0, 1, 1, &g_vv),
        BandSource::new(N as u32, N as u32, N as u32, N as u32, 0, 0, 1, 1, &g_vh),
    ];
    let lee = SpeckleAlgorithm::Lee {
        window: 7,
        looks: 1.0,
        to_db: false,
    };
    let sar_style = RgbStyle {
        rescale_min: [30.0, 25.0, 0.0],
        rescale_max: [45.0, 40.0, 10.0],
        resample: ResampleMode::Nearest,
        format: OutputFormat::RawRgba,
    };
    let gpu_sar_rgba = gpu
        .render_bbox(
            coords,
            &GpuBboxBands::Speckle {
                cache_key: None,
                srcs: &sar_srcs,
                algorithm: lee,
                post: Some(SpectralExpr::SarRgb),
            },
            &GpuBboxOutput::StyledRgb {
                style: &sar_style,
                color_formula: None,
                return_mask: true,
            },
        )
        .expect("GPU must run Speckle + SarRgb RGBA8");
    let cpu_sar_rgba = cogzilla_kernel::render_speckle_tile::<N>(
        &plan,
        &[&src_vv, &src_vh],
        lee,
        Some(SpectralExpr::SarRgb),
        &SingleBandStyle {
            rescale_min: 30.0,
            rescale_max: 45.0,
            colormap: ColormapName::Grayscale,
            resample: ResampleMode::Nearest,
            format: OutputFormat::RawRgba,
        },
        Some(&sar_style),
    )
    .unwrap();
    let max_sar_diff = gpu_sar_rgba
        .iter()
        .zip(cpu_sar_rgba.iter())
        .map(|(&a, &b)| a.abs_diff(b))
        .max()
        .unwrap_or(0);
    assert!(
        max_sar_diff <= 1,
        "Speckle+SarRgb RGBA8 max diff {max_sar_diff} > 1"
    );

    let gpu_nd_f32 = gpu
        .render_bbox(
            coords,
            &GpuBboxBands::Speckle {
                cache_key: None,
                srcs: &sar_srcs,
                algorithm: lee,
                post: Some(SpectralExpr::NormalizedDiff),
            },
            &f32_out(ResampleMode::Nearest),
        )
        .expect("GPU must run Speckle + NormalizedDiff RawF32");
    let cpu_nd_f32 = cogzilla_kernel::render_speckle_tile::<N>(
        &plan,
        &[&src_vv, &src_vh],
        lee,
        Some(SpectralExpr::NormalizedDiff),
        &SingleBandStyle {
            rescale_min: -1.0,
            rescale_max: 1.0,
            colormap: ColormapName::Grayscale,
            resample: ResampleMode::Nearest,
            format: OutputFormat::RawF32,
        },
        None,
    )
    .unwrap();
    let mut max_nd_err = 0.0f32;
    for (gc, cc) in gpu_nd_f32.chunks_exact(4).zip(cpu_nd_f32.chunks_exact(4)) {
        let gv = f32_at(gc, 0);
        let cv = f32_at(cc, 0);
        if gv.is_finite() && cv.is_finite() {
            max_nd_err = max_nd_err.max((gv - cv).abs());
        }
    }
    assert!(
        max_nd_err <= 1e-4,
        "Speckle+NormalizedDiff max err {max_nd_err} > 1e-4"
    );
}

#[test]
fn commit3_pansharpen_dual_coord_parity() {
    let Some(gpu) = GpuBackend::try_init_always(64 * 1024 * 1024) else {
        return;
    };
    const MS_N: usize = 64;
    const PAN_N: usize = 128;
    let mk_plane = |n: usize, fill: &dyn Fn(usize, usize) -> f32| -> DecodedBand {
        f32_band(n as u32, n as u32, false, 0.0, 25000.0, |x, y| {
            fill(x as usize, y as usize)
        })
    };
    let b_r = mk_plane(MS_N, &|x, y| {
        3500.0 + 120.0 * (x as f32) + 80.0 * (y as f32)
    });
    let b_g = mk_plane(MS_N, &|x, y| {
        3000.0 + 90.0 * (x as f32) + 110.0 * (y as f32)
    });
    let b_b = mk_plane(MS_N, &|x, y| 2400.0 + 70.0 * (x as f32) + 60.0 * (y as f32));
    let b_nir = mk_plane(MS_N, &|x, y| {
        if x == 20 && y == 20 {
            f32::NAN
        } else {
            5200.0 + 140.0 * (x as f32) - 40.0 * (y as f32)
        }
    });
    let b_pan = mk_plane(PAN_N, &|x, y| {
        if x == 70 && y == 70 {
            f32::NAN
        } else {
            3000.0 + 55.0 * (x as f32) + 45.0 * (y as f32) + 300.0 * ((x as f32) * 0.4).sin()
        }
    });

    let g_r = [Some(&b_r)];
    let g_g = [Some(&b_g)];
    let g_b = [Some(&b_b)];
    let g_nir = [Some(&b_nir)];
    let g_pan = [Some(&b_pan)];
    let ms_srcs4 = [
        BandSource::new(
            MS_N as u32,
            MS_N as u32,
            MS_N as u32,
            MS_N as u32,
            0,
            0,
            1,
            1,
            &g_r,
        ),
        BandSource::new(
            MS_N as u32,
            MS_N as u32,
            MS_N as u32,
            MS_N as u32,
            0,
            0,
            1,
            1,
            &g_g,
        ),
        BandSource::new(
            MS_N as u32,
            MS_N as u32,
            MS_N as u32,
            MS_N as u32,
            0,
            0,
            1,
            1,
            &g_b,
        ),
        BandSource::new(
            MS_N as u32,
            MS_N as u32,
            MS_N as u32,
            MS_N as u32,
            0,
            0,
            1,
            1,
            &g_nir,
        ),
    ];
    let pan_src = BandSource::new(
        PAN_N as u32,
        PAN_N as u32,
        PAN_N as u32,
        PAN_N as u32,
        0,
        0,
        1,
        1,
        &g_pan,
    );

    let dst_w = 128usize;
    let dst_h = 128usize;
    let ms_u: Vec<f32> = (0..dst_w)
        .map(|i| 1.5 + (i as f32) * ((MS_N as f32 - 3.5) / (dst_w as f32 - 1.0)))
        .collect();
    let ms_v: Vec<f32> = ms_u.clone();
    let pan_u: Vec<f32> = (0..dst_w)
        .map(|i| 1.0 + (i as f32) * ((PAN_N as f32 - 3.0) / (dst_w as f32 - 1.0)))
        .collect();
    let pan_v: Vec<f32> = pan_u.clone();
    let ms_coords = separable(&ms_u, &ms_v);
    let pan_coords = separable(&pan_u, &pan_v);

    let bilinear_sample = |src: &BandSource<'_>, u: f32, v: f32| -> f32 {
        let x0 = u.floor() as i32;
        let y0 = v.floor() as i32;
        let fx = u - (x0 as f32);
        let fy = v - (y0 as f32);
        let v00 = src.sample_checked(x0, y0);
        let v10 = src.sample_checked(x0 + 1, y0);
        let v01 = src.sample_checked(x0, y0 + 1);
        let v11 = src.sample_checked(x0 + 1, y0 + 1);
        if v00.is_nan() || v10.is_nan() || v01.is_nan() || v11.is_nan() {
            let w_lim = src.ifd_w();
            let h_lim = src.ifd_h();
            let mut sum = 0.0f32;
            let mut wsum = 0.0f32;
            let mut wtot = 0.0f32;
            for (rx, ry, val, wt) in [
                (x0, y0, v00, (1.0 - fx) * (1.0 - fy)),
                (x0 + 1, y0, v10, fx * (1.0 - fy)),
                (x0, y0 + 1, v01, (1.0 - fx) * fy),
                (x0 + 1, y0 + 1, v11, fx * fy),
            ] {
                if rx >= 0 && rx < w_lim && ry >= 0 && ry < h_lim {
                    wtot += wt;
                    if !val.is_nan() {
                        sum += val * wt;
                        wsum += wt;
                    }
                }
            }
            if wsum >= 0.5 * wtot && wsum > 1e-6 {
                sum / wsum
            } else {
                f32::NAN
            }
        } else {
            (v00 * (1.0 - fx) + v10 * fx) * (1.0 - fy) + (v01 * (1.0 - fx) + v11 * fx) * fy
        }
    };

    let cases = [
        (
            cogzilla_kernel::PansharpenParams::from_weights(
                cogzilla_kernel::PansharpenMethod::Brovey,
                None,
                false,
            )
            .unwrap(),
            ResampleMode::Bilinear,
            ResampleMode::Bilinear,
        ),
        (
            cogzilla_kernel::PansharpenParams::from_weights(
                cogzilla_kernel::PansharpenMethod::Ihs,
                None,
                false,
            )
            .unwrap(),
            ResampleMode::Cubic,
            ResampleMode::Bilinear,
        ),
        (
            cogzilla_kernel::PansharpenParams::from_weights(
                cogzilla_kernel::PansharpenMethod::Weighted,
                Some(&[0.4, 0.4, 0.4, -0.2]),
                true,
            )
            .unwrap(),
            ResampleMode::Cubic,
            ResampleMode::Bilinear,
        ),
    ];

    for (params, ms_resamp, pan_resamp) in cases {
        let ms_slice = if params.has_nir {
            &ms_srcs4[..4]
        } else {
            &ms_srcs4[..3]
        };
        let gpu_f32 = gpu
            .render_pansharpen(&PansharpenDualRequest {
                ms_cache_key: None,
                ms_coords,
                ms_srcs: ms_slice,
                pan_cog_id: 701,
                pan_ifd_idx: 0,
                pan_decode_mask: DecodeMask::Apply,
                pan_band0: 0,
                pan_coords,
                pan_src: &pan_src,
                params: &params,
                ms_resample: ms_resamp,
                pan_resample: pan_resamp,
                rescale_min: [0.0; 3],
                rescale_max: [20000.0; 3],
                format: OutputFormat::RawF32,
                color_formula: None,
                return_mask: true,
            })
            .expect("GPU must run dual-CoordPlan Pansharpen RawF32");
        let npix = dst_w * dst_h;
        assert_eq!(gpu_f32.len(), npix * 12);
        let mut max_rel = 0.0f32;
        let mut cpu_nan_count = 0usize;
        for py in 0..dst_h {
            for px in 0..dst_w {
                let i = py * dst_w + px;
                let (mu, mv) = (ms_u[px], ms_v[py]);
                let (pu, pv) = (pan_u[px], pan_v[py]);
                let sample_ms = |s: &BandSource<'_>| -> f32 {
                    if ms_resamp == ResampleMode::Cubic {
                        sample_cubic(s, mu, mv)
                    } else {
                        bilinear_sample(s, mu, mv)
                    }
                };
                let r = sample_ms(&ms_srcs4[0]);
                let g = sample_ms(&ms_srcs4[1]);
                let b = sample_ms(&ms_srcs4[2]);
                let nir = params.has_nir.then(|| sample_ms(&ms_srcs4[3]));
                let pan = bilinear_sample(&pan_src, pu, pv);
                let [cr, cg, cb] = cogzilla_kernel::pansharpen_pixel(r, g, b, nir, pan, &params);
                for (plane_idx, cv) in [cr, cg, cb].into_iter().enumerate() {
                    let off = (plane_idx * npix + i) * 4;
                    let gv = f32::from_le_bytes(gpu_f32[off..off + 4].try_into().unwrap());
                    assert_eq!(gv.is_finite(), cv.is_finite());
                    if !cv.is_finite() {
                        if plane_idx == 0 {
                            cpu_nan_count += 1;
                        }
                    } else {
                        let rel = (gv - cv).abs() / cv.abs().max(1.0);
                        max_rel = max_rel.max(rel);
                    }
                }
            }
        }
        assert!(cpu_nan_count > 0, "expected conjunctive NaN mask hits");
        assert!(
            max_rel <= 1e-4,
            "Pansharpen {params:?} f32 max rel err {max_rel} > 1e-4"
        );

        // Also verify styled RGBA8 + ColorFormula parity (<= 1 ULP).
        let cf = "gamma RGB 1.15 saturation 1.25"
            .parse::<ColorFormula>()
            .unwrap();
        let rmin = [1000.0f32; 3];
        let rmax = [20000.0f32; 3];
        let gpu_rgba = gpu
            .render_pansharpen(&PansharpenDualRequest {
                ms_cache_key: None,
                ms_coords,
                ms_srcs: ms_slice,
                pan_cog_id: 701,
                pan_ifd_idx: 0,
                pan_decode_mask: DecodeMask::Apply,
                pan_band0: 0,
                pan_coords,
                pan_src: &pan_src,
                params: &params,
                ms_resample: ms_resamp,
                pan_resample: pan_resamp,
                rescale_min: rmin,
                rescale_max: rmax,
                format: OutputFormat::RawRgba,
                color_formula: Some(&cf),
                return_mask: true,
            })
            .expect("GPU must run dual-CoordPlan Pansharpen RawRgba");
        let inv = [
            255.0 / (rmax[0] - rmin[0]),
            255.0 / (rmax[1] - rmin[1]),
            255.0 / (rmax[2] - rmin[2]),
        ];
        let mut max_rgba_diff = 0u8;
        for py in 0..dst_h {
            for px in 0..dst_w {
                let i = py * dst_w + px;
                let (mu, mv) = (ms_u[px], ms_v[py]);
                let (pu, pv) = (pan_u[px], pan_v[py]);
                let sample_ms = |s: &BandSource<'_>| -> f32 {
                    if ms_resamp == ResampleMode::Cubic {
                        sample_cubic(s, mu, mv)
                    } else {
                        bilinear_sample(s, mu, mv)
                    }
                };
                let [cr, cg, cb] = cogzilla_kernel::pansharpen_pixel(
                    sample_ms(&ms_srcs4[0]),
                    sample_ms(&ms_srcs4[1]),
                    sample_ms(&ms_srcs4[2]),
                    params.has_nir.then(|| sample_ms(&ms_srcs4[3])),
                    bilinear_sample(&pan_src, pu, pv),
                    &params,
                );
                let expected = if cr.is_nan() || cg.is_nan() || cb.is_nan() {
                    [0, 0, 0, 0]
                } else {
                    let ru = ((cr - rmin[0]) * inv[0]).clamp(0.0, 255.0) as u8;
                    let gu = ((cg - rmin[1]) * inv[1]).clamp(0.0, 255.0) as u8;
                    let bu = ((cb - rmin[2]) * inv[2]).clamp(0.0, 255.0) as u8;
                    let [rf, gf, bf] = cf.apply([ru, gu, bu]);
                    [rf, gf, bf, 255]
                };
                let got = &gpu_rgba[i * 4..i * 4 + 4];
                assert_eq!(got[3], expected[3]);
                for c in 0..3 {
                    max_rgba_diff = max_rgba_diff.max(got[c].abs_diff(expected[c]));
                }
            }
        }
        assert!(
            max_rgba_diff <= 1,
            "Pansharpen {params:?} RGBA8+ColorFormula max diff {max_rgba_diff} > 1"
        );
    }
}

#[cfg(feature = "zarr")]
pub(super) fn temporal_meta(
    [t_len, h, w]: [usize; 3],
    [ch_t, ch_y, ch_x]: [usize; 3],
) -> cogzilla_zarr::ArrayMeta {
    cogzilla_zarr::ArrayMeta {
        version: cogzilla_zarr::ZarrVersion::V3,
        shape: vec![t_len as u64, h as u64, w as u64],
        chunk_shape: vec![ch_t as u64, ch_y as u64, ch_x as u64],
        dtype: cogzilla_raster::SampleType::Float32,
        string_dtype: None,
        endianness: cogzilla_zarr::Endianness::Little,
        fill_value: Some(f64::NAN),
        fill_value_typed: None,
        codecs: vec![cogzilla_zarr::CodecSpec {
            name: "bytes".into(),
            configuration: serde_json::json!({ "endian": "little" }),
        }],
        chunk_key: cogzilla_zarr::ChunkKeyEncoding::Default { separator: '/' },
        dimension_names: Some(vec![
            Some("time".into()),
            Some("y".into()),
            Some("x".into()),
        ]),
        attributes: Default::default(),
        unreadable: None,
        cf_unsigned: false,
        stage_plan: None,
    }
}

#[cfg(feature = "zarr")]
#[tokio::test]
async fn commit4_zarr_temporal_streaming_gpu_vs_cpu_parity() {
    let Some(gpu) = GpuBackend::try_init_always_exclusive_async(16 * 1024 * 1024).await else {
        return;
    };
    let t_len = 32usize;
    let h = 20usize;
    let w = 20usize;
    let ch_t = 8usize;
    let ch_y = 12usize;
    let ch_x = 12usize;

    let mut store = cogzilla_zarr::MemoryStore::new();
    for tz in 0..(t_len / ch_t) {
        for ty in 0..h.div_ceil(ch_y) {
            for tx in 0..w.div_ceil(ch_x) {
                // Leave chunk (ty=1, tx=1) completely unwritten in tz=1 to test sparse gaps,
                // and populate full chunk grid otherwise with ~300 K values & winter NaNs.
                if tz == 1 && ty == 1 && tx == 1 {
                    continue;
                }
                let mut buf = vec![f32::NAN; ch_t * ch_y * ch_x];
                for lz in 0..ch_t {
                    let t_idx = tz * ch_t + lz;
                    // Descending physical timestamps: newest at tz=0, lz=0
                    let t = ((t_len - 1 - t_idx) as f32) / 12.0;
                    for r in 0..ch_y {
                        let gy = ty * ch_y + r;
                        if gy >= h {
                            continue;
                        }
                        for c in 0..ch_x {
                            let gx = tx * ch_x + c;
                            if gx >= w {
                                continue;
                            }
                            let off = (lz * ch_y + r) * ch_x + c;
                            // Mix 300 K trend + gap at t_idx == 13 + NaN last step at gx == 0
                            if t_idx == 13 || (gx == 0 && t_idx == 0) {
                                buf[off] = f32::NAN;
                            } else {
                                buf[off] = 300.0 + 0.35 * t + 0.2 * ((gx + gy) as f32).sin();
                            }
                        }
                    }
                }
                let bytes: Vec<u8> = buf.iter().flat_map(|v| v.to_le_bytes()).collect();
                store.insert(format!("temp/c/{tz}/{ty}/{tx}"), bytes);
            }
        }
    }

    let meta = temporal_meta([t_len, h, w], [ch_t, ch_y, ch_x]);
    let dims = cogzilla_zarr::arrange_dims(&meta).unwrap();
    let raw_coords: Vec<(usize, f64)> = (0..t_len).map(|i| (i, (t_len - 1 - i) as f64)).collect();
    let slices =
        cogzilla_zarr::normalize_temporal_slices(&raw_coords, cogzilla_zarr::TrendUnit::Step, None)
            .unwrap();
    let caps = cogzilla_zarr::ZarrCaps::default();
    let gpu_hook = gpu.temporal_cube_gpu().expect("temporal_cube_gpu");

    // At x=0 slice 0 is NaN. The other two times coincide after an f32 cast.
    let close_times: Vec<_> = [0.0, 1000.0, 1000.0 + 2f64.powi(-16)]
        .into_iter()
        .enumerate()
        .map(|(slice_idx, t_val)| cogzilla_zarr::TemporalSlice {
            slice_idx,
            t_val,
            is_last: slice_idx == 2,
            duration_days: 1.0,
        })
        .collect();
    let slope = cogzilla_zarr::TemporalWindowRequest::new(
        "temp",
        &meta,
        &dims,
        cogzilla_zarr::TemporalOp::TrendSlope,
        &close_times,
        cogzilla_zarr::PixelWindow::new(0..1, 0..1).unwrap(),
    );
    let precision = GpuFallbackReason::PrecisionDomainExceeded.index();
    let before = gpu.fallback_snapshot().fallbacks[precision];
    let window = slope
        .read_temporal_window_with_gpu(&store, Some(gpu_hook))
        .await
        .unwrap();
    assert_eq!(gpu.fallback_snapshot().fallbacks[precision], before + 1);
    assert!(gpu.is_healthy());
    let refs = window.block_refs();
    let sample = crate::zarr::window_blocks_as_band_source(&window, &refs).sample_checked(0, 0);
    let at = |k| 300.0f32 + 0.35 * ((t_len - 1 - k) as f32 / 12.0);
    assert_eq!(sample, (at(2usize) - at(1usize)) * 65536.0);

    for op in [
        cogzilla_zarr::TemporalOp::Mean,
        cogzilla_zarr::TemporalOp::Std,
        cogzilla_zarr::TemporalOp::Min,
        cogzilla_zarr::TemporalOp::Max,
        cogzilla_zarr::TemporalOp::TrendSlope,
        cogzilla_zarr::TemporalOp::Anomaly,
        cogzilla_zarr::TemporalOp::Zscore,
    ] {
        let req = cogzilla_zarr::TemporalWindowRequest::new(
            "temp",
            &meta,
            &dims,
            op,
            &slices,
            cogzilla_zarr::PixelWindow::new(0..w as u32, 0..h as u32).unwrap(),
        )
        .with_concurrency(4)
        .with_caps(caps);
        let cpu_wb = cogzilla_zarr::read_temporal_window_with_caps(&store, &req)
            .await
            .unwrap();
        let gpu_wb = req
            .read_temporal_window_with_gpu(&store, Some(gpu_hook))
            .await
            .unwrap();

        let cpu_refs = cpu_wb.block_refs();
        let gpu_refs = gpu_wb.block_refs();
        let cpu_src = crate::zarr::window_blocks_as_band_source(&cpu_wb, &cpu_refs);
        let gpu_src = crate::zarr::window_blocks_as_band_source(&gpu_wb, &gpu_refs);

        let mut max_rel = 0.0f64;
        for r in 0..h as i32 {
            for c in 0..w as i32 {
                let cv = f64::from(cpu_src.sample_checked(c, r));
                let gv = f64::from(gpu_src.sample_checked(c, r));
                assert_eq!(
                    gv.is_finite(),
                    cv.is_finite(),
                    "Zarr streaming {op:?} at ({c},{r}): finite mismatch (gpu={gv}, cpu={cv})"
                );
                if cv.is_finite() {
                    max_rel = max_rel.max((gv - cv).abs() / cv.abs().max(1.0));
                }
            }
        }
        assert!(
            max_rel <= 1e-5,
            "Zarr streaming {op:?} max rel err {max_rel} > 1e-5"
        );
    }
}

/// The device is lost after the session starts, before its first push or before its finish (#3474).
#[cfg(feature = "zarr")]
#[tokio::test]
async fn zarr_temporal_device_loss_falls_back_to_cpu_and_is_counted() {
    use cogzilla_zarr::{
        TemporalCubeGpu, TemporalGpuSession, TemporalGpuSlotBatch, TemporalOp, TemporalSlice,
    };

    struct LoseDevice<'a> {
        gpu: &'a GpuBackend,
        at_finish: bool,
    }
    struct Session<'a> {
        inner: Box<dyn TemporalGpuSession + 'a>,
        gpu: &'a GpuBackend,
        at_finish: bool,
    }
    impl TemporalCubeGpu for LoseDevice<'_> {
        fn supports_slices(&self, op: TemporalOp, slices: &[TemporalSlice]) -> bool {
            self.gpu.supports_slices(op, slices)
        }
        fn should_use_gpu(&self, op: TemporalOp, n: usize, s: usize, w: usize, h: usize) -> bool {
            self.gpu.should_use_gpu(op, n, s, w, h)
        }
        fn start_session(&self, elems: usize) -> Result<Box<dyn TemporalGpuSession + '_>, String> {
            Ok(Box::new(Session {
                inner: self.gpu.start_session(elems)?,
                gpu: self.gpu,
                at_finish: self.at_finish,
            }))
        }
    }
    impl TemporalGpuSession for Session<'_> {
        fn push_slot_batch(&mut self, batch: TemporalGpuSlotBatch<'_>) -> Result<(), String> {
            if !self.at_finish {
                self.gpu.ctx.mark_unhealthy("test device loss");
            }
            self.inner.push_slot_batch(batch)
        }
        fn finish_grid(self: Box<Self>, op: TemporalOp, tw: u32) -> Result<Vec<f32>, String> {
            self.gpu.ctx.mark_unhealthy("test device loss");
            self.inner.finish_grid(op, tw)
        }
    }

    let meta = temporal_meta([2, 1, 2], [2, 1, 2]);
    let dims = cogzilla_zarr::arrange_dims(&meta).unwrap();
    let slices = cogzilla_zarr::normalize_temporal_slices(
        &[(0, 0.), (1, 1.)],
        cogzilla_zarr::TrendUnit::Step,
        None,
    )
    .unwrap();
    let mut store = cogzilla_zarr::MemoryStore::new();
    store.insert(
        "temp/c/0/0/0",
        [1f32, 4., 2., 9.].map(f32::to_le_bytes).concat(),
    );
    let req = cogzilla_zarr::TemporalWindowRequest::new(
        "temp",
        &meta,
        &dims,
        TemporalOp::Mean,
        &slices,
        cogzilla_zarr::PixelWindow::new(0..2, 0..1).unwrap(),
    );
    for at_finish in [false, true] {
        // A private backend: device loss is permanent and must not reach the shared one.
        let Some(gpu) = GpuBackend::try_init_always_fresh(16 * 1024 * 1024) else {
            return;
        };
        let before = gpu.fallback_snapshot().fallbacks;
        let hook = LoseDevice {
            gpu: &gpu,
            at_finish,
        };
        let window = req
            .read_temporal_window_with_gpu(&store, Some(&hook))
            .await
            .unwrap();
        let refs = window.block_refs();
        let source = crate::zarr::window_blocks_as_band_source(&window, &refs);
        assert_eq!([0, 1].map(|x| source.sample_checked(x, 0)), [1.5, 6.5]);
        let mut expected = before;
        expected[GpuFallbackReason::DeviceLost.index()] += 1;
        assert_eq!(gpu.fallback_snapshot().fallbacks, expected);
        assert!(!gpu.is_healthy());
    }
}

/// A temporal session is GPU work from start until `finish_grid` or drop (#3539).
#[cfg(feature = "zarr")]
#[test]
fn zarr_temporal_session_is_counted_in_flight_3539() {
    use cogzilla_zarr::{TemporalCubeGpu, TemporalGpuSlotBatch, TemporalOp};

    // A private backend: `in_flight` is exact, and device loss must not reach the shared one.
    let Some(gpu) = GpuBackend::try_init_always_fresh(16 * 1024 * 1024) else {
        return;
    };
    let batch = || TemporalGpuSlotBatch {
        state_base: 0,
        state_row_stride: 2,
        vw: 2,
        vh: 1,
        slices_f32: &[1., 4.],
        t_vals: &[0.],
        is_last: &[true],
        merge: false,
    };

    let mut finished = gpu.start_session(2).unwrap();
    assert_eq!(gpu.in_flight(), 1);
    let abandoned = gpu.start_session(2).unwrap();
    assert_eq!(gpu.in_flight(), 2);
    finished.push_slot_batch(batch()).unwrap();
    assert_eq!(gpu.in_flight(), 2);
    drop(abandoned);
    assert_eq!(gpu.in_flight(), 1);
    assert_eq!(finished.finish_grid(TemporalOp::Mean, 2).unwrap(), [1., 4.]);
    assert_eq!(gpu.in_flight(), 0);

    assert!(gpu.start_session(0).is_err());
    assert_eq!(gpu.in_flight(), 0);

    let mut failed_push = gpu.start_session(2).unwrap();
    let failed_finish = gpu.start_session(2).unwrap();
    gpu.ctx.mark_unhealthy("test device loss");
    assert!(failed_push.push_slot_batch(batch()).is_err());
    assert!(failed_finish.finish_grid(TemporalOp::Mean, 2).is_err());
    assert_eq!(gpu.in_flight(), 1);
    drop(failed_push);
    assert_eq!(gpu.in_flight(), 0);

    // An unhealthy device is declined at admission.
    let before = gpu.fallback_snapshot().fallbacks;
    assert!(gpu.start_session(2).is_err());
    assert_eq!(gpu.in_flight(), 0);
    let mut expected = before;
    expected[GpuFallbackReason::Unhealthy.index()] += 1;
    assert_eq!(gpu.fallback_snapshot().fallbacks, expected);
}

#[tokio::test]
async fn horizon_dem_cpu_gpu_parity() {
    let Some(gpu) = GpuBackend::try_init_always_async(64 * 1024 * 1024).await else {
        eprintln!("skipping GPU horizon test (no adapter)");
        return;
    };
    // wgpu-core 24.0.5 uses a hardcoded 60s CLEANUP_WAIT_MS in Device::maintain and
    // ignores VK_TIMEOUT (`Ok(false)`), firing map_async early if a single compute
    // dispatch exceeds 60s. On slow software adapters (e.g. Lavapipe on 2-vCPU CI),
    // a 256x256 radius=24 horizon dispatch can cross 60s; run a 64x64 radius=12 tile
    // there (32x fewer ray steps) while keeping full 256x256 radius=24 on hardware GPUs.
    if gpu.ctx.info.is_software() {
        run_horizon_dem_cpu_gpu_parity::<64>(&gpu, 12).await;
    } else {
        run_horizon_dem_cpu_gpu_parity::<256>(&gpu, 24).await;
    }
}

async fn run_horizon_dem_cpu_gpu_parity<const N: usize>(gpu: &GpuBackend, radius: u8) {
    let scale_n = 256.0 / N as f32;
    let hole_lo = (24 * N) / 256;
    let hole_hi = (36 * N) / 256;
    let dirty_quad = (hole_hi + usize::from(radius) + 4).min(N / 2);
    let band = f32_band(N as u32, N as u32, false, 400.0, 2400.0, |x, y| {
        let (x, y) = (x as usize, y as usize);
        if (hole_lo..hole_hi).contains(&x) && (hole_lo..hole_hi).contains(&y) {
            return f32::NAN;
        }
        let cx = x as f32 * scale_n - 128.0;
        let cy = y as f32 * scale_n - 128.0;
        let ridge = 1800.0 * (-(cx * cx + cy * cy) / 2400.0).exp();
        let secondary = 900.0
            * (-((x as f32 * scale_n - 180.0).powi(2) + (y as f32 * scale_n - 84.0).powi(2))
                / 960.0)
                .exp();
        400.0 + ridge + secondary
    });
    let blocks = [Some(&band)];
    let src = BandSource::new(N as u32, N as u32, N as u32, N as u32, 0, 0, 1, 1, &blocks);
    let mut u = Box::new([0.0f32; N]);
    let mut v = Box::new([0.0f32; N]);
    for i in 0..N {
        u[i] = i as f32;
        v[i] = i as f32;
    }
    let plan = CoordPlan::<N>::Separable1D {
        origin: Default::default(),
        u,
        v,
        src_min_col: 0,
        src_max_col: (N - 1) as i32,
        src_min_row: 0,
        src_max_row: (N - 1) as i32,
        all_in_bounds: true,
    };

    let horizon_algs = [
        DemAlgorithm::Svf {
            radius,
            directions: 8,
            z_factor: 1.5,
        },
        DemAlgorithm::Openness {
            kind: cogzilla_raster::OpennessKind::Positive,
            radius,
            directions: 8,
            z_factor: 1.0,
        },
        DemAlgorithm::Openness {
            kind: cogzilla_raster::OpennessKind::Negative,
            radius,
            directions: 16,
            z_factor: 1.0,
        },
        DemAlgorithm::Shadows {
            azimuth_deg: 315.0,
            altitude_deg: 20.0,
            radius,
            z_factor: 1.0,
            penumbra_deg: 0.0,
        },
        DemAlgorithm::Shadows {
            azimuth_deg: 135.0,
            altitude_deg: 25.0,
            radius,
            z_factor: 1.2,
            penumbra_deg: 0.53,
        },
    ];

    // 1. RawF32 bbox path vs CPU `eval_horizon_plane` (anisotropic dx != dy + nodata parity)
    let u_vec: Vec<f32> = (0..N).map(|i| i as f32).collect();
    let v_vec: Vec<f32> = (0..N).map(|i| i as f32).collect();
    let coords = separable(&u_vec, &v_vec);
    let dx_m = 20.0f32;
    let dy_m = 35.0f32;
    let halo = usize::from(radius);
    let pad_w = N + 2 * halo;
    let mut padded_elev = vec![f32::NAN; pad_w * pad_w];
    for py in 0..N {
        for px in 0..N {
            padded_elev[(py + halo) * pad_w + (px + halo)] =
                cpu_sample(&src, u_vec[px], v_vec[py], 1.0, ResampleMode::Bilinear);
        }
    }
    for &alg in &horizon_algs {
        let raw = gpu
            .render_bbox(
                coords,
                &dem_bands(
                    None,
                    &src,
                    DemTileParams {
                        algorithm: alg,
                        pixel_size_x_m: dx_m,
                        pixel_size_y_m: dy_m,
                    },
                ),
                &f32_out(ResampleMode::Bilinear),
            )
            .expect("GPU must execute horizon RawF32");
        assert_eq!(raw.len(), N * N * 4);
        let cpu_out =
            cogzilla_kernel::eval_horizon_plane(&padded_elev, N, N, halo, dx_m, dy_m, alg);
        let mut max_err = 0.0f32;
        let mut max_err_clean = 0.0f32;
        let mut mse = 0.0f64;
        let mut valid_cnt = 0usize;
        let mut mask_mismatches = 0usize;
        for py in 0..N {
            for px in 0..N {
                let idx = py * N + px;
                let gv = f32_at(&raw, idx * 4);
                let cv = cpu_out[idx];
                if gv.is_nan() != cv.is_nan() {
                    mask_mismatches += 1;
                } else if !cv.is_nan() {
                    let d = (gv - cv).abs();
                    max_err = max_err.max(d);
                    let df = f64::from(gv) - f64::from(cv);
                    mse += df * df;
                    valid_cnt += 1;
                    if (halo..(N - halo)).contains(&px)
                        && (halo..(N - halo)).contains(&py)
                        && !(px < dirty_quad && py < dirty_quad)
                    {
                        max_err_clean = max_err_clean.max(d);
                    }
                }
            }
        }
        let rmse = (mse / valid_cnt.max(1) as f64).sqrt();
        let scale = if matches!(alg, DemAlgorithm::Openness { .. }) {
            180.0
        } else {
            1.0
        };
        let clean_tol = if matches!(alg, DemAlgorithm::Shadows { penumbra_deg, .. } if penumbra_deg > 1e-4)
        {
            2e-3
        } else {
            1e-4 * scale
        };
        eprintln!(
            "RawF32 {alg:?}: max_err={max_err:.6}, clean_quadrant_max_err={max_err_clean:.6}, rmse={rmse:.6}"
        );
        assert_eq!(
            mask_mismatches, 0,
            "{alg:?}: nodata mask mismatches={mask_mismatches}"
        );
        assert!(
            max_err_clean < clean_tol,
            "{alg:?}: clean interior CPU/GPU max_err={max_err_clean} >= {clean_tol}"
        );
        assert!(
            rmse < 1e-3 * f64::from(scale),
            "{alg:?}: RawF32 CPU/GPU rmse={rmse} >= {}",
            1e-3 * f64::from(scale)
        );
    }

    // 2. Styled RGBA tile path (`try_render_dem::<N>`) including `shaded_relief` with horizon lighting.
    let style_gray = SingleBandStyle {
        rescale_min: 0.0,
        rescale_max: 1.0,
        colormap: ColormapName::Grayscale,
        resample: ResampleMode::Bilinear,
        format: OutputFormat::RawRgba,
    };
    let style_terrain = SingleBandStyle {
        rescale_min: 0.0,
        rescale_max: 3000.0,
        colormap: cogzilla_kernel::parse_catalog_name("terrain").unwrap(),
        resample: ResampleMode::Lanczos,
        format: OutputFormat::RawRgba,
    };
    let mut rgba_cases: Vec<(DemAlgorithm, &SingleBandStyle)> = horizon_algs
        .iter()
        .copied()
        .filter(|a| !matches!(a, DemAlgorithm::Openness { .. }))
        .map(|a| (a, &style_gray))
        .collect();
    for multi in [false, true] {
        rgba_cases.push((
            DemAlgorithm::ShadedRelief {
                azimuth_deg: 315.0,
                altitude_deg: 30.0,
                z_factor: 1.5,
                blend_intensity: 0.6,
                multidirectional: multi,
                cast_shadows: true,
                ambient_svf: 0.4,
                shadow_radius: radius,
                penumbra_deg: 0.53,
            },
            &style_terrain,
        ));
    }

    for (alg, style) in rgba_cases {
        let gpu_rgba = gpu
            .try_render_dem::<N>(
                Some(CogBandSourceId {
                    cog_id: 89,
                    ifd_idx: 0,
                    band0: 0,
                }),
                &plan,
                &src,
                DemTileParams::isotropic(alg, 30.0),
                style,
            )
            .await
            .expect("GPU must execute horizon RGBA");
        let cpu_rgba = cogzilla_kernel::render_dem_algorithm::<N>(&plan, &src, alg, 30.0, style);
        assert_eq!(gpu_rgba.len(), cpu_rgba.len());
        let (max_diff, psnr, mask_mismatches) = rgba_diff(&gpu_rgba, &cpu_rgba);
        eprintln!("Horizon {alg:?} GPU vs CPU: max_diff={max_diff}, PSNR={psnr:.2} dB");
        assert_eq!(
            mask_mismatches, 0,
            "{alg:?}: RGBA alpha mask mismatch={mask_mismatches}"
        );
        assert!(max_diff <= 2, "{alg:?}: RGBA max_diff={max_diff} > 2");
        assert!(psnr > 55.0, "{alg:?}: RGBA PSNR={psnr:.2} <= 55 dB");
    }
}
