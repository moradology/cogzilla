use super::super::test_support::*;
use super::super::*;
use crate::ExprProgram;
use cogzilla_codec::DecodedBand;
use cogzilla_kernel::{ColormapName, LuptonParams};
use cogzilla_proj::CoordPlan;

#[test]
fn multiband_and_expr_rgb_raw_f32_match_cpu() {
    let Some(gpu) = GpuBackend::try_init_test(64 * 1024 * 1024) else {
        eprintln!("skipping GPU MultiBand/ExprRgb RawF32 test (no adapter)");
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
    let b3 = mk_band(500, 2, 1);
    let bl = [[Some(&b0)], [Some(&b1)], [Some(&b2)], [Some(&b3)]];
    let srcs = bl
        .each_ref()
        .map(|r| BandSource::new(w, h, w, h, 0, 0, 1, 1, r));
    let n = 512usize;
    let u_coords = ramp_coords(n);
    let v_coords = ramp_coords(n);

    // 1. 4-band planar RawF32 cube
    if let Some(raw) = gpu.render_bbox(
        separable(&u_coords, &v_coords),
        &GpuBboxBands::MultiBand {
            cache_key: None,
            srcs: &srcs,
        },
        &f32_out(ResampleMode::Lanczos),
    ) {
        assert_eq!(raw.len(), 4 * n * n * 4);
        let mut max_err = 0.0f32;
        for band in 0..4 {
            for py in (8..n - 8).step_by(37) {
                for px in (8..n - 8).step_by(37) {
                    let off = (band * n * n + py * n + px) * 4;
                    let gv = f32_at(&raw, off);
                    let cv = cpu_sample(
                        &srcs[band],
                        u_coords[px],
                        v_coords[py],
                        1.0,
                        ResampleMode::Lanczos,
                    );
                    max_err = max_err.max((gv - cv).abs());
                }
            }
        }
        assert!(
            max_err < 1e-2,
            "4-band MultiBand RawF32 max err {max_err} >= 1e-2"
        );
    }

    // 2. 3-expression CustomExprRgb planar RawF32 cube
    let progs = [
        ExprProgram::compile("(b1-b2)/(b1+b2)").unwrap(),
        ExprProgram::compile("b2*0.001").unwrap(),
        ExprProgram::compile("sqrt(b3)").unwrap(),
    ];
    if let Some(raw) = gpu.render_bbox(
        separable(&u_coords, &v_coords),
        &GpuBboxBands::ExprRgb {
            cache_key: None,
            unique_bands: &[1, 2, 3],
            srcs: &srcs[..3],
            progs: &progs,
        },
        &f32_out(ResampleMode::Lanczos),
    ) {
        assert_eq!(raw.len(), 3 * n * n * 4);
        let mut max_err = 0.0f32;
        for py in (8..n - 8).step_by(37) {
            for px in (8..n - 8).step_by(37) {
                let [s0, s1, s2, _] = cpu_bands(
                    &srcs,
                    u_coords[px],
                    v_coords[py],
                    1.0,
                    ResampleMode::Lanczos,
                );
                let expected = [(s0 - s1) / (s0 + s1), s1 * 0.001, s2.sqrt()];
                for (c, &exp) in expected.iter().enumerate() {
                    let off = (c * n * n + py * n + px) * 4;
                    let gv = f32_at(&raw, off);
                    max_err = max_err.max((gv - exp).abs());
                }
            }
        }
        assert!(
            max_err < 1e-2,
            "CustomExprRgb RawF32 max err {max_err} >= 1e-2"
        );
    }
}

#[test]
fn nearest_resample_and_bbox_stats_match_cpu() {
    let Some(gpu) = GpuBackend::try_init_test(64 * 1024 * 1024) else {
        eprintln!("skipping nearest + stats test (no GPU adapter)");
        return;
    };
    let sw = 512usize;
    let sh = 512usize;
    let mk_band = |bias: u16, mx: usize, my: usize, modulo: usize| {
        let max = (bias as usize + modulo) as f32;
        u16_band(sw as u32, sh as u32, bias as f32, max, |x, y| {
            bias + ((x as usize * mx + y as usize * my) % modulo) as u16
        })
    };
    let b0 = mk_band(500, 7, 13, 1000);
    let b1 = mk_band(1800, 11, 5, 1200);
    let g0 = [Some(&b0)];
    let g1 = [Some(&b1)];
    let s0 = BandSource::new(sw as u32, sh as u32, sw as u32, sh as u32, 0, 0, 1, 1, &g0);
    let s1 = BandSource::new(sw as u32, sh as u32, sw as u32, sh as u32, 0, 0, 1, 1, &g1);

    let n = 1024usize;
    let u_coords: Vec<f32> = (0..n)
        .map(|i| (i as f32 / n as f32) * (sw as f32 - 1.0))
        .collect();
    let v_coords: Vec<f32> = (0..n)
        .map(|i| (i as f32 / n as f32) * (sh as f32 - 1.0))
        .collect();

    // 1. Verify bit-exact ResampleMode::Nearest single-band f32
    if let Some(raw) = gpu.render_bbox(
        separable(&u_coords, &v_coords),
        &single_band(
            GpuBackend::cog_slab_key(778, 0, DecodeMask::Apply, 0, &s0),
            &s0,
        ),
        &f32_out(ResampleMode::Nearest),
    ) {
        assert_eq!(raw.len(), n * n * 4);
        for py in (0..n).step_by(31) {
            for px in (0..n).step_by(31) {
                let expected =
                    cpu_sample(&s0, u_coords[px], v_coords[py], 1.0, ResampleMode::Nearest);
                let off = (py * n + px) * 4;
                let gv = f32_at(&raw, off);
                assert_eq!(
                    gv.to_bits(),
                    expected.to_bits(),
                    "Nearest mismatch at ({px},{py})"
                );
            }
        }
    }

    // 2. Verify single-band stats (Nearest)
    if let Some(st) = gpu.render_bbox_stats(
        separable(&u_coords, &v_coords),
        &single_band(
            GpuBackend::cog_slab_key(778, 0, DecodeMask::Apply, 0, &s0),
            &s0,
        ),
        ResampleMode::Nearest,
        10,
        &[2.0, 50.0, 98.0],
    ) {
        assert_eq!(st.valid_pixels, n * n);
        assert!((st.min.unwrap() - 500.0).abs() < 1.0);
        assert!((st.max.unwrap() - 1499.0).abs() < 1.0);
    }

    // 3. Verify expression stats (NDVI, Nearest)
    let prog = ExprProgram::compile("(b1-b2)/(b1+b2)").expect("compile ndvi");
    let st = gpu
        .render_bbox_stats(
            separable(&u_coords, &v_coords),
            &GpuBboxBands::Expr {
                cache_key: None,
                srcs: &[s1, s0],
                prog: &prog,
            },
            ResampleMode::Nearest,
            10,
            &[2.0, 50.0, 98.0],
        )
        .expect("expr stats");
    assert_eq!(st.valid_pixels, n * n);
    assert!(
        st.min.unwrap() > 0.0 && st.max.unwrap() < 1.0,
        "unexpected NDVI range: min={:?}, max={:?}",
        st.min,
        st.max
    );
    assert_eq!(st.hist_counts.iter().sum::<u64>(), (n * n) as u64);
}

#[test]
fn resolve_styled_rgb_lut_applies_formula_before_builtin_colormap() {
    let cf = "Gamma RGB 2.0"
        .parse::<ColorFormula>()
        .expect("parse gamma");
    let gpu_lut =
        GpuBackend::resolve_styled_rgb_lut(ColormapName::Viridis, None, Some(&cf)).unwrap();
    let viridis = *ColormapName::Viridis.lut().rgb_table();
    for i in 0..256 {
        let [mapped_idx, _, _] = cf.apply([i as u8, i as u8, i as u8]);
        assert_eq!(
            gpu_lut[i], viridis[mapped_idx as usize],
            "mismatch at byte {i}: color_formula must apply before built-in colormap lookup"
        );
    }
}

#[cfg(feature = "zarr")]
#[test]
fn slab_key_folds_overrides_and_supports_large_grids() {
    let blocks: Vec<Option<&cogzilla_codec::DecodedBand>> = vec![None];
    let base = BandSource::new(256, 256, 256, 256, 0, 0, 1, 1, &blocks);
    let k_base = GpuBackend::cog_slab_key(42, 0, DecodeMask::Apply, 0, &base).expect("base key");

    let with_nd =
        BandSource::new(256, 256, 256, 256, 0, 0, 1, 1, &blocks).with_nodata_override(Some(0.0));
    let k_nd = GpuBackend::cog_slab_key(42, 0, DecodeMask::Apply, 0, &with_nd).expect("nodata key");
    assert_ne!(k_base, k_nd);

    let with_unscale =
        BandSource::new(256, 256, 256, 256, 0, 0, 1, 1, &blocks).with_scale_offset(0.001, 10.0);
    let k_unscale =
        GpuBackend::cog_slab_key(42, 0, DecodeMask::Apply, 0, &with_unscale).expect("unscale key");
    assert_ne!(k_base, k_unscale);
    assert_ne!(k_nd, k_unscale);

    let k_bypass =
        GpuBackend::cog_slab_key(42, 0, DecodeMask::Bypass, 0, &base).expect("bypass key");
    assert_ne!(k_base, k_bypass);

    let huge_blocks: Vec<Option<&cogzilla_codec::DecodedBand>> = vec![None; 256];
    let huge_grid = BandSource::new(256, 2048, 256, 8, 0, 0, 1, 256, &huge_blocks);
    let k_huge = GpuBackend::cog_slab_key(42, 0, DecodeMask::Apply, 0, &huge_grid)
        .expect("grid >= 256 supported");
    assert_eq!(k_huge.raw.grid_h, 256);

    let z0 = ZarrGpuSourceKey {
        store_url: "file:///tmp/a.zarr",
        store_validator: "fs:file:100:1",
        array_path: "temp",
        pinned_slices: &[(0, 0)],
        temporal_axis: None,
        temporal_op: None,
        temporal_params: None,
        temporal_slices: &[],
        unscale: false,
        lon_wrap_shift: 0,
        nodata_override: None,
    };
    let z1 = ZarrGpuSourceKey {
        store_validator: "fs:file:100:2",
        ..z0.clone()
    };
    let z2 = ZarrGpuSourceKey {
        lon_wrap_shift: 180,
        ..z0.clone()
    };
    let z3 = ZarrGpuSourceKey {
        nodata_override: Some(cogzilla_raster::ScalarValue::F64(-7.0)),
        ..z0.clone()
    };
    let kz0 = GpuBackend::zarr_slab_key(&z0, 0, &base).unwrap();
    let kz1 = GpuBackend::zarr_slab_key(&z1, 0, &base).unwrap();
    let kz2 = GpuBackend::zarr_slab_key(&z2, 0, &base).unwrap();
    let kz3 = GpuBackend::zarr_slab_key(&z3, 0, &base).unwrap();
    let kz0_unscaled = GpuBackend::zarr_slab_key(&z0, 0, &with_unscale).unwrap();
    assert_ne!(kz0, kz1);
    assert_ne!(kz0, kz2);
    assert_ne!(kz0, kz3);
    assert_ne!(kz0, kz0_unscaled);
    assert_ne!(kz0, k_base);
}

#[test]
fn encode_indexed_u8_png_emits_l_and_la_for_grayscale_lut() {
    let mut gray = [[0u8; 3]; 256];
    for (i, c) in gray.iter_mut().enumerate() {
        *c = [i as u8; 3];
    }
    // Opaque grayscale -> PNG color_type 0 (L)
    let opaque = encode_indexed_u8_png(&[1, 128, 200, 255], 2, 2, &gray);
    assert_eq!(&opaque[..8], b"\x89PNG\r\n\x1a\n");
    assert_eq!(
        opaque[25], 0,
        "opaque grayscale PNG must use color_type 0 (L)"
    );

    // Masked grayscale -> PNG color_type 4 (LA)
    let masked = encode_indexed_u8_png(&[0, 128, 200, 255], 2, 2, &gray);
    assert_eq!(
        masked[25], 4,
        "masked grayscale PNG must use color_type 4 (LA)"
    );

    // Colored LUT -> PNG color_type 3 (Indexed P)
    let viridis = *ColormapName::Viridis.lut().rgb_table();
    let colored = encode_indexed_u8_png(&[0, 128, 200, 255], 2, 2, &viridis);
    assert_eq!(
        colored[25], 3,
        "colored LUT PNG must use color_type 3 (Indexed P)"
    );
}

#[tokio::test]
async fn derived_terrain_and_dem_with_no_source_id_match_cpu_and_bypass_slab_cache() {
    let Some(gpu) = GpuBackend::try_init_always_exclusive_async(64 * 1024 * 1024).await else {
        return;
    };
    const N: usize = 256;
    let band = f32_band(N as u32, N as u32, true, 100.0, 1400.0, |x, y| {
        100.0 + (x as f32) * 3.5 + (y as f32) * 1.25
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
    let before = gpu.slab_cache.stats();
    let gpu_terr = gpu
        .try_render_terrain::<N>(
            None,
            &plan,
            &src,
            TerrainOutputParams {
                algorithm: DemAlgorithm::Terrarium {
                    nodata_height: None,
                },
                resample: ResampleMode::Lanczos,
                format: OutputFormat::RawRgba,
            },
        )
        .await
        .expect("GPU must execute derived terrain tile");
    let cpu_terr = cogzilla_kernel::render_terrain_tile::<N>(
        &plan,
        &src,
        DemAlgorithm::Terrarium {
            nodata_height: None,
        },
        ResampleMode::Lanczos,
        OutputFormat::RawRgba,
    );
    assert_eq!(gpu_terr.len(), cpu_terr.len());
    let decode_terrarium = |px: &[u8]| -> f64 {
        f64::from(px[0]) * 256.0 + f64::from(px[1]) + f64::from(px[2]) / 256.0 - 32768.0
    };
    let mut max_elev_diff = 0.0f64;
    for (gp, cp) in gpu_terr.chunks_exact(4).zip(cpu_terr.chunks_exact(4)) {
        assert_eq!(gp[3], cp[3], "derived terrain alpha must match CPU");
        if gp[3] > 0 {
            max_elev_diff = max_elev_diff.max((decode_terrarium(gp) - decode_terrarium(cp)).abs());
        }
    }
    assert!(
        max_elev_diff <= 0.01,
        "derived terrain GPU elevation must match CPU within 0.01m (got {max_elev_diff:.6}m)"
    );

    // East of the DEM there is no sample: the shader writes what the CPU writes there, which is
    // transparent black, or a `nodata_height` as data (#1049).
    for nodata_height in [None, Some(250.0f32)] {
        let algorithm = DemAlgorithm::Terrarium { nodata_height };
        let (mut u, mut v) = (Box::new([0.0f32; N]), Box::new([0.0f32; N]));
        for i in 0..N {
            (u[i], v[i]) = ((i + N / 2) as f32, i as f32);
        }
        let plan_east = CoordPlan::<N>::Separable1D {
            origin: Default::default(),
            u,
            v,
            src_min_col: (N / 2) as i32,
            src_max_col: (N + N / 2 - 1) as i32,
            src_min_row: 0,
            src_max_row: (N - 1) as i32,
            all_in_bounds: false,
        };
        let gpu_east = gpu
            .try_render_terrain::<N>(
                None,
                &plan_east,
                &src,
                TerrainOutputParams {
                    algorithm,
                    resample: ResampleMode::Bilinear,
                    format: OutputFormat::RawRgba,
                },
            )
            .await
            .expect("GPU must execute a terrain tile that runs off the DEM");
        let cpu_east = cogzilla_kernel::render_terrain_tile::<N>(
            &plan_east,
            &src,
            algorithm,
            ResampleMode::Bilinear,
            OutputFormat::RawRgba,
        );
        let missing = cogzilla_kernel::terrain_missing_rgba(algorithm);
        assert_eq!(
            missing,
            if nodata_height.is_some() {
                [128, 250, 0, 255]
            } else {
                [0, 0, 0, 0]
            }
        );
        let last = (N / 2 * N + N - 1) * 4;
        assert_eq!(
            gpu_east[last..last + 4],
            missing,
            "GPU pixel east of the DEM ({nodata_height:?})"
        );
        assert_eq!(
            cpu_east[last..last + 4],
            missing,
            "CPU pixel east of the DEM ({nodata_height:?})"
        );
        let first = (N / 2 * N) * 4;
        assert_eq!(
            (gpu_east[first + 3], cpu_east[first + 3]),
            (255, 255),
            "pixel over the DEM is data"
        );
    }

    let style = SingleBandStyle {
        rescale_min: 0.0,
        rescale_max: 255.0,
        colormap: ColormapName::Grayscale,
        resample: ResampleMode::Lanczos,
        format: OutputFormat::RawRgba,
    };
    let gpu_dem = gpu
        .try_render_dem::<N>(
            None,
            &plan,
            &src,
            DemTileParams::isotropic(
                DemAlgorithm::Hillshade {
                    azimuth_deg: 315.0,
                    altitude_deg: 45.0,
                    z_factor: 1.0,
                },
                30.0,
            ),
            &style,
        )
        .await
        .expect("GPU must execute derived DEM tile");
    let cpu_dem = cogzilla_kernel::render_dem_algorithm::<N>(
        &plan,
        &src,
        DemAlgorithm::Hillshade {
            azimuth_deg: 315.0,
            altitude_deg: 45.0,
            z_factor: 1.0,
        },
        30.0,
        &style,
    );
    assert_eq!(gpu_dem.len(), cpu_dem.len());
    let max_diff = gpu_dem
        .iter()
        .zip(cpu_dem.iter())
        .map(|(&a, &b)| a.abs_diff(b))
        .max()
        .unwrap_or(0);
    assert!(
        max_diff <= 1,
        "derived DEM GPU output must match CPU within 1 ULP (got {max_diff})"
    );

    let after = gpu.slab_cache.stats();
    assert_eq!(
        after.entries, before.entries,
        "source_id = None must not insert derived planes into slab_cache"
    );
}

#[tokio::test]
async fn shaded_relief_cpu_gpu_parity() {
    let Some(gpu) = GpuBackend::try_init_test_async(64 * 1024 * 1024).await else {
        return;
    };
    const N: usize = 256;
    let band = f32_band(N as u32, N as u32, true, 400.0, 4000.0, |x, y| {
        let cx = x as f32 - 128.0;
        let cy = y as f32 - 128.0;
        400.0 + 3600.0 * (-(cx * cx + cy * cy) / 3200.0).exp()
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
    let style = SingleBandStyle {
        rescale_min: 0.0,
        rescale_max: 4000.0,
        colormap: cogzilla_kernel::parse_catalog_name("terrain").unwrap(),
        resample: ResampleMode::Lanczos,
        format: OutputFormat::RawRgba,
    };
    for multi in [false, true] {
        let alg = DemAlgorithm::ShadedRelief {
            azimuth_deg: 315.0,
            altitude_deg: 45.0,
            z_factor: 1.5,
            blend_intensity: 0.6,
            multidirectional: multi,
            cast_shadows: false,
            ambient_svf: 0.0,
            shadow_radius: 32,
            penumbra_deg: 0.53,
        };
        let gpu_rgba = gpu
            .try_render_dem::<N>(
                Some(CogBandSourceId {
                    cog_id: 77,
                    ifd_idx: 0,
                    band0: 0,
                }),
                &plan,
                &src,
                DemTileParams::isotropic(alg, 30.0),
                &style,
            )
            .await
            .expect("GPU must execute ShadedRelief with Lanczos3");
        let cpu_rgba = cogzilla_kernel::render_dem_algorithm::<N>(&plan, &src, alg, 30.0, &style);
        assert_eq!(gpu_rgba.len(), cpu_rgba.len());
        let (max_diff, psnr, mask_mismatches) = rgba_diff(&gpu_rgba, &cpu_rgba);
        eprintln!(
            "ShadedRelief (multidirectional={multi}) GPU vs CPU: max_diff={max_diff}, PSNR={psnr:.2} dB"
        );
        assert_eq!(mask_mismatches, 0);
        assert!(
            max_diff <= 1,
            "ShadedRelief CPU/GPU max_diff={max_diff} > 1"
        );
        assert!(psnr > 55.0, "ShadedRelief PSNR={psnr:.2} <= 55 dB");
    }
}

#[tokio::test]
async fn commit1_contours_shaded_relief_f32_cf_lupton_f32_and_terrain_from_expr_parity() {
    let Some(gpu) = GpuBackend::try_init_always_async(64 * 1024 * 1024).await else {
        return;
    };
    const N: usize = 256;
    let b0 = f32_band(N as u32, N as u32, true, 100.0, 2000.0, |x, y| {
        200.0 + 900.0 * (x as f32 * 0.03).sin().abs() + y as f32 * 2.5
    });
    let b1 = f32_band(N as u32, N as u32, true, 100.0, 2000.0, |x, y| {
        100.0 + 400.0 * (y as f32 * 0.04).cos().abs() + x as f32 * 1.2
    });
    let g0 = [Some(&b0)];
    let g1 = [Some(&b1)];
    let src0 = BandSource::new(N as u32, N as u32, N as u32, N as u32, 0, 0, 1, 1, &g0);
    let mut u = Box::new([0.0f32; N]);
    let mut v = Box::new([0.0f32; N]);
    for i in 0..N {
        // Keep coordinates inside [1.0, N - 2.0] so CPU NEON bilinear fast path stays in interior range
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

    // 1. Contours (RGBA8 + RawF32)
    let contours = DemAlgorithm::Contours {
        increment: 100.0,
        thickness: 2,
        minz: 200.0,
        maxz: 1800.0,
    };
    assert_eq!(contours.gpu_mode(), Some(14));
    let gpu_contours = gpu
        .try_render_terrain::<N>(
            Some(CogBandSourceId {
                cog_id: 81,
                ifd_idx: 0,
                band0: 0,
            }),
            &plan,
            &src0,
            TerrainOutputParams {
                algorithm: contours,
                resample: ResampleMode::Nearest,
                format: OutputFormat::RawRgba,
            },
        )
        .await
        .expect("GPU must execute Contours");
    let cpu_contours = cogzilla_kernel::render_terrain_tile::<N>(
        &plan,
        &src0,
        contours,
        ResampleMode::Nearest,
        OutputFormat::RawRgba,
    );
    let mut contour_mismatches = 0usize;
    for (gp, cp) in gpu_contours
        .chunks_exact(4)
        .zip(cpu_contours.chunks_exact(4))
    {
        if gp != cp {
            contour_mismatches += 1;
        }
    }
    assert_eq!(
        contour_mismatches, 0,
        "Contours RGBA8 mismatch count {contour_mismatches}"
    );

    let gpu_contours_f32 = gpu
        .render_bbox(
            coords,
            &GpuBboxBands::Terrain {
                cache_key: None,
                src: &src0,
                algorithm: contours,
            },
            &f32_out(ResampleMode::Nearest),
        )
        .expect("GPU must execute Contours RawF32");
    assert_eq!(gpu_contours_f32.len(), 3 * N * N * 4);

    // 2. ShadedRelief RawF32 + ColorFormula
    let sr = DemAlgorithm::ShadedRelief {
        azimuth_deg: 315.0,
        altitude_deg: 45.0,
        z_factor: 1.5,
        blend_intensity: 0.6,
        multidirectional: false,
        cast_shadows: false,
        ambient_svf: 0.0,
        shadow_radius: 64,
        penumbra_deg: 0.533,
    };
    let terrain_cmap = cogzilla_kernel::parse_catalog_name("terrain").unwrap();
    let terrain_lut = *terrain_cmap.lut().rgb_table();
    let sr_style = SingleBandStyle {
        rescale_min: 200.0,
        rescale_max: 1800.0,
        colormap: terrain_cmap,
        resample: ResampleMode::Bilinear,
        format: OutputFormat::RawRgba,
    };
    let sr_f32 = gpu
        .render_bbox(
            coords,
            &dem_bands(None, &src0, DemTileParams::isotropic(sr, 30.0)),
            &GpuBboxOutput::ShadedReliefF32 {
                style: &sr_style,
                rgb_lut: &terrain_lut,
            },
        )
        .expect("GPU must execute ShadedRelief RawF32");
    assert_eq!(sr_f32.len(), 3 * N * N * 4);
    let cf = "Gamma RGB 1.3, Saturation 1.2"
        .parse::<ColorFormula>()
        .unwrap();
    let sr_cf_rgba = gpu
        .render_bbox(
            coords,
            &dem_bands(None, &src0, DemTileParams::isotropic(sr, 30.0)),
            &GpuBboxOutput::StyledShadedRelief {
                style: &sr_style,
                rgb_lut: &terrain_lut,
                return_mask: true,
                color_formula: Some(&cf),
            },
        )
        .expect("GPU must execute ShadedRelief + ColorFormula");
    assert_eq!(sr_cf_rgba.len(), N * N * 4);
    let mut sr_cpu_rgba =
        cogzilla_kernel::render_dem_algorithm::<N>(&plan, &src0, sr, 30.0, &sr_style).to_vec();
    cf.apply_rgba(
        sr_cpu_rgba.as_chunks_mut::<4>().0,
        cogzilla_kernel::color_formula::Transparent::Skip,
    );
    let (mut max_cf_diff, mut worst_info) = (0u8, (0usize, [0u8; 4], [0u8; 4]));
    let mut cf_mse = 0.0f64;
    for i in (0..sr_cf_rgba.len().min(sr_cpu_rgba.len())).step_by(4) {
        for c in 0..4 {
            let d = sr_cf_rgba[i + c].abs_diff(sr_cpu_rgba[i + c]);
            if d > max_cf_diff {
                max_cf_diff = d;
                worst_info = (
                    i / 4,
                    [
                        sr_cf_rgba[i],
                        sr_cf_rgba[i + 1],
                        sr_cf_rgba[i + 2],
                        sr_cf_rgba[i + 3],
                    ],
                    [
                        sr_cpu_rgba[i],
                        sr_cpu_rgba[i + 1],
                        sr_cpu_rgba[i + 2],
                        sr_cpu_rgba[i + 3],
                    ],
                );
            }
            let df = f64::from(sr_cf_rgba[i + c]) - f64::from(sr_cpu_rgba[i + c]);
            cf_mse += df * df;
        }
    }
    cf_mse /= sr_cf_rgba.len().max(1) as f64;
    let cf_psnr = if cf_mse == 0.0 {
        99.0
    } else {
        10.0 * (255.0f64 * 255.0 / cf_mse).log10()
    };
    assert!(
        max_cf_diff <= 4 && cf_psnr > 50.0,
        "ShadedRelief + ColorFormula max diff {max_cf_diff}, psnr={cf_psnr:.2}, worst={worst_info:?}"
    );

    let sr_cpu_f32 = cogzilla_kernel::render_dem_algorithm::<N>(
        &plan,
        &src0,
        sr,
        30.0,
        &SingleBandStyle {
            format: OutputFormat::RawF32,
            ..sr_style
        },
    );
    assert_eq!(sr_f32.len(), sr_cpu_f32.len());
    let mut max_sr_f32_diff = 0.0f32;
    for (gc, cc) in sr_f32.chunks_exact(4).zip(sr_cpu_f32.chunks_exact(4)) {
        let gv = f32_at(gc, 0);
        let cv = f32_at(cc, 0);
        max_sr_f32_diff = max_sr_f32_diff.max((gv - cv).abs());
    }
    assert!(
        max_sr_f32_diff <= 2.0,
        "ShadedRelief RawF32 max diff {max_sr_f32_diff} > 2.0"
    );

    // 3. LuptonRgb RawF32
    let lup_params = LuptonParams {
        q: 8.0,
        stretch: 600.0,
        minimum: [100.0, 100.0, 50.0],
    };
    let mk_src0 = || BandSource::new(N as u32, N as u32, N as u32, N as u32, 0, 0, 1, 1, &g0);
    let mk_src1 = || BandSource::new(N as u32, N as u32, N as u32, N as u32, 0, 0, 1, 1, &g1);
    let rgb_srcs = [mk_src0(), mk_src1(), mk_src0()];
    let gpu_lup_f32 = gpu
        .render_bbox(
            coords,
            &GpuBboxBands::Rgb {
                cache_key: None,
                srcs: &rgb_srcs,
            },
            &GpuBboxOutput::LuptonF32 {
                params: &lup_params,
                resample: ResampleMode::Nearest,
            },
        )
        .expect("GPU must execute LuptonRgb RawF32");
    let cpu_lup_f32 = cogzilla_kernel::render_lupton_rgb::<N>(
        &plan,
        &rgb_srcs,
        &lup_params,
        ResampleMode::Nearest,
        OutputFormat::RawF32,
    );
    assert_eq!(gpu_lup_f32.len(), cpu_lup_f32.len());
    let mut max_lup_err = 0.0f32;
    for (gc, cc) in gpu_lup_f32.chunks_exact(4).zip(cpu_lup_f32.chunks_exact(4)) {
        let gv = f32_at(gc, 0);
        let cv = f32_at(cc, 0);
        max_lup_err = max_lup_err.max((gv - cv).abs());
    }
    assert!(
        max_lup_err <= 1.0,
        "LuptonRgb RawF32 max err {max_lup_err} > 1.0"
    );

    // 4. DemFromExpr & TerrainFromExpr VRAM chaining
    let prog = ExprProgram::compile("b1 - b2").unwrap();
    let expr_srcs = [mk_src0(), mk_src1()];
    let gpu_dem_expr = gpu
        .try_render_dem_from_expr::<N>(
            None,
            &plan,
            &expr_srcs,
            &prog,
            DemTileParams::isotropic(DemAlgorithm::Slope { z_factor: 1.0 }, 30.0),
            &SingleBandStyle {
                rescale_min: 0.0,
                rescale_max: 90.0,
                colormap: ColormapName::Grayscale,
                resample: ResampleMode::Bilinear,
                format: OutputFormat::RawRgba,
            },
        )
        .await
        .expect("GPU must execute DemFromExpr");
    let cpu_math_blocks =
        cogzilla_kernel::band_math_blocks(&prog, &[(&g0[..], None, None), (&g1[..], None, None)]);
    let cpu_math_refs: Vec<Option<&DecodedBand>> =
        cpu_math_blocks.iter().map(Option::as_ref).collect();
    let cpu_math_src = BandSource::new(
        N as u32,
        N as u32,
        N as u32,
        N as u32,
        0,
        0,
        1,
        1,
        &cpu_math_refs,
    );
    let cpu_dem_expr = cogzilla_kernel::render_dem_algorithm::<N>(
        &plan,
        &cpu_math_src,
        DemAlgorithm::Slope { z_factor: 1.0 },
        30.0,
        &SingleBandStyle {
            rescale_min: 0.0,
            rescale_max: 90.0,
            colormap: ColormapName::Grayscale,
            resample: ResampleMode::Bilinear,
            format: OutputFormat::RawRgba,
        },
    );
    let max_dem_expr_diff = gpu_dem_expr
        .iter()
        .zip(cpu_dem_expr.iter())
        .map(|(&a, &b)| a.abs_diff(b))
        .max()
        .unwrap_or(0);
    assert!(
        max_dem_expr_diff <= 1,
        "DemFromExpr max diff {max_dem_expr_diff} > 1"
    );

    let gpu_terr_expr = gpu
        .try_render_terrain_from_expr::<N>(
            None,
            &plan,
            &expr_srcs,
            &prog,
            TerrainOutputParams {
                algorithm: DemAlgorithm::Terrarium {
                    nodata_height: None,
                },
                resample: ResampleMode::Bilinear,
                format: OutputFormat::RawRgba,
            },
        )
        .await
        .expect("GPU must execute TerrainFromExpr");
    let cpu_terr_expr = cogzilla_kernel::render_terrain_tile::<N>(
        &plan,
        &cpu_math_src,
        DemAlgorithm::Terrarium {
            nodata_height: None,
        },
        ResampleMode::Bilinear,
        OutputFormat::RawRgba,
    );
    let mut max_terr_m_diff = 0.0f64;
    for (gc, cc) in gpu_terr_expr
        .chunks_exact(4)
        .zip(cpu_terr_expr.chunks_exact(4))
    {
        assert_eq!(gc[3], cc[3]);
        let gm = (gc[0] as f64) * 256.0 + (gc[1] as f64) + (gc[2] as f64) / 256.0 - 32768.0;
        let cm = (cc[0] as f64) * 256.0 + (cc[1] as f64) + (cc[2] as f64) / 256.0 - 32768.0;
        max_terr_m_diff = max_terr_m_diff.max((gm - cm).abs());
    }
    assert!(
        max_terr_m_diff <= 0.02,
        "TerrainFromExpr decoded m diff {max_terr_m_diff} > 0.02"
    );
}

/// One ray of the #3344 fixtures: the ridge sits `radius` pixels `toward` the azimuth, at a
/// height giving slope 1 on cardinal rays, with a nodata pixel `beside` it, off the exact ray.
#[derive(Debug, Clone, Copy)]
struct OctantRay {
    azimuth_deg: f32,
    radius: u8,
    spacing: (f32, f32),
    toward: (i32, i32),
    beside: (i32, i32),
}

impl OctantRay {
    const fn new(
        azimuth_deg: f32,
        radius: u8,
        spacing: (f32, f32),
        toward: (i32, i32),
        beside: (i32, i32),
    ) -> Self {
        Self {
            azimuth_deg,
            radius,
            spacing,
            toward,
            beside,
        }
    }

    /// A zero DEM, `2 * radius + 2` pixels square, around the output origin `(radius, radius)`.
    fn dem(&self, height_sign: f32) -> Vec<f32> {
        let r = i32::from(self.radius);
        let dim = 2 * r + 2;
        let index = |x: i32, y: i32| (y * dim + x) as usize;
        let (x, y) = (r + self.toward.0 * r, r + self.toward.1 * r);
        let mut z = vec![0.0f32; (dim * dim) as usize];
        z[index(x, y)] = height_sign * f32::from(self.radius);
        z[index(x + self.beside.0, y + self.beside.1)] = f32::NAN;
        z
    }
}

/// The 2x2 output of `alg` over `ray.dem(height_sign)`, on the GPU and on the CPU.
fn octant_ray_planes(
    gpu: &GpuBackend,
    ray: OctantRay,
    height_sign: f32,
    alg: DemAlgorithm,
) -> (Vec<f32>, Vec<f32>) {
    let halo = usize::from(ray.radius);
    let dim = 2 * halo + 2;
    let z = ray.dem(height_sign);
    let band = make_f32_band(dim as u32, dim as u32, &z);
    let blocks = [Some(&band)];
    let d = dim as u32;
    let src = BandSource::new(d, d, d, d, 0, 0, 1, 1, &blocks);
    let coords = [halo as f32, halo as f32 + 1.0];
    let (dx_m, dy_m) = ray.spacing;
    let raw = gpu
        .render_bbox(
            separable(&coords, &coords),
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
    // The output starts at DEM pixel `(halo, halo)`, so the DEM is its own padded plane.
    let cpu = cogzilla_kernel::eval_horizon_plane(&z, 2, 2, halo, dx_m, dy_m, alg);
    (decode_f32_le(&raw), cpu)
}

const CARDINAL_RAYS: [OctantRay; 4] = [
    // The #3344 reproducer.
    OctantRay::new(180.0, 20, (0.17, 1.0), (0, 1), (-1, 0)),
    OctantRay::new(0.0, 20, (0.17, 1.0), (0, -1), (-1, 0)),
    // East needs the longest ray for `f32` `cos(90 deg)` to drift past the snap threshold.
    OctantRay::new(90.0, 64, (1.0, 0.17), (1, 0), (0, 1)),
    OctantRay::new(270.0, 64, (1.0, 0.17), (-1, 0), (0, -1)),
];

/// #3344: cardinal rays must not drift off their pixel column or row into nodata.
#[test]
fn horizon_cardinal_rays_stay_on_axis_next_to_nodata() {
    let Some(gpu) = GpuBackend::try_init_always(64 * 1024 * 1024) else {
        return;
    };
    for ray in CARDINAL_RAYS {
        let radius = ray.radius;
        let openness = |kind| DemAlgorithm::Openness {
            kind,
            radius,
            directions: 4,
            z_factor: 1.0,
        };
        let cases = [
            (
                DemAlgorithm::Svf {
                    radius,
                    directions: 4,
                    z_factor: 1.0,
                },
                1.0,
                1.0 - std::f32::consts::FRAC_1_SQRT_2 / 4.0,
            ),
            (
                openness(cogzilla_raster::OpennessKind::Positive),
                1.0,
                78.75,
            ),
            (
                openness(cogzilla_raster::OpennessKind::Negative),
                -1.0,
                78.75,
            ),
        ];
        for (alg, height_sign, want) in cases {
            let (got, cpu) = octant_ray_planes(&gpu, ray, height_sign, alg);
            assert!(
                (cpu[0] - want).abs() < 1e-4,
                "CPU {alg:?} at {} deg: {cpu:?}, want {want}",
                ray.azimuth_deg
            );
            assert!(
                got.len() == 4 && got.iter().zip(&cpu).all(|(g, c)| (g - c).abs() < 1e-4),
                "{alg:?} at {} deg: GPU {got:?} != CPU {cpu:?}",
                ray.azimuth_deg
            );
        }
    }
}

/// #3344: a sun on any octant azimuth, however it is wound, casts the CPU's shadow.
#[test]
fn horizon_octant_sun_shadows_match_cpu_next_to_nodata() {
    let Some(gpu) = GpuBackend::try_init_always(64 * 1024 * 1024) else {
        return;
    };
    let diagonals = [
        OctantRay::new(45.0, 20, (1.0, 1.0), (1, -1), (-1, 0)),
        OctantRay::new(135.0, 20, (1.0, 1.0), (1, 1), (-1, 0)),
        OctantRay::new(225.0, 20, (1.0, 1.0), (-1, 1), (1, 0)),
        OctantRay::new(315.0, 20, (1.0, 1.0), (-1, -1), (1, 0)),
    ];
    let [south, north, east, west] = CARDINAL_RAYS;
    let wound = |ray: OctantRay, azimuth_deg| OctantRay { azimuth_deg, ..ray };
    let rewound = [
        wound(north, 360.0),
        wound(east, -270.0),
        wound(south, -180.0),
        wound(south, 540.0),
        wound(south, 36_180.0),
        wound(west, -90.0),
    ];
    for ray in CARDINAL_RAYS.into_iter().chain(diagonals).chain(rewound) {
        let alg = DemAlgorithm::Shadows {
            azimuth_deg: ray.azimuth_deg,
            altitude_deg: 30.0,
            radius: ray.radius,
            z_factor: 1.0,
            penumbra_deg: 0.0,
        };
        let (got, cpu) = octant_ray_planes(&gpu, ray, 1.0, alg);
        assert_eq!(cpu[0], 0.0, "CPU must shadow at {} deg", ray.azimuth_deg);
        assert_eq!(got, cpu, "GPU != CPU shadows at {} deg", ray.azimuth_deg);
    }
}

/// #3344: the fused shaded-relief rays take the same exact directions.
#[test]
fn shaded_relief_cardinal_rays_stay_on_axis_next_to_nodata() {
    let Some(gpu) = GpuBackend::try_init_always(64 * 1024 * 1024) else {
        return;
    };
    let lut = [[128u8; 3]; 256];
    let style = SingleBandStyle {
        rescale_min: -100.0,
        rescale_max: 100.0,
        colormap: ColormapName::Grayscale,
        resample: ResampleMode::Bilinear,
        format: OutputFormat::RawRgba,
    };
    for ray in CARDINAL_RAYS {
        let alg = DemAlgorithm::ShadedRelief {
            azimuth_deg: ray.azimuth_deg,
            altitude_deg: 30.0,
            z_factor: 1.0,
            blend_intensity: 0.0,
            multidirectional: false,
            cast_shadows: false,
            ambient_svf: 1.0,
            shadow_radius: ray.radius,
            penumbra_deg: 0.0,
        };
        let halo = usize::from(ray.radius);
        let dim = 2 * halo + 2;
        let z = ray.dem(1.0);
        let band = make_f32_band(dim as u32, dim as u32, &z);
        let blocks = [Some(&band)];
        let d = dim as u32;
        let src = BandSource::new(d, d, d, d, 0, 0, 1, 1, &blocks);
        let coords = [halo as f32, halo as f32 + 1.0];
        let (dx_m, dy_m) = ray.spacing;
        let got = gpu
            .render_bbox(
                separable(&coords, &coords),
                &dem_bands(
                    None,
                    &src,
                    DemTileParams {
                        algorithm: alg,
                        pixel_size_x_m: dx_m,
                        pixel_size_y_m: dy_m,
                    },
                ),
                &styled_lut(&style, &lut),
            )
            .expect("GPU must execute ShadedRelief");
        let cpu = cogzilla_kernel::eval_shaded_relief_horizon_plane(
            &z,
            cogzilla_kernel::HorizonPlaneGrid {
                w: 2,
                h: 2,
                halo,
                dx_m,
                dy_m,
            },
            cogzilla_kernel::ShadedReliefStyle {
                ramp: cogzilla_raster::RescaleSpec::new(-100.0, 100.0),
                lut_rgb: &lut,
                custom: None,
                alg,
            },
            false,
        );
        assert_eq!(
            cpu[0],
            [112, 112, 112, 255],
            "CPU at {} deg",
            ray.azimuth_deg
        );
        assert_eq!(
            got[..4],
            cpu[0],
            "GPU != CPU shaded relief at {} deg",
            ray.azimuth_deg
        );
    }
}
