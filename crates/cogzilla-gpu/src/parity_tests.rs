//! Small counterexamples exercising the public GPU dispatchers and readback.
use super::*;
use std::sync::Arc;

fn plan(u: &[f32], v: &[f32]) -> OwnedCoordPlan {
    OwnedCoordPlan::Separable1D {
        u: u.to_vec(),
        v: v.to_vec(),
    }
}

fn sample(bytes: &[u8], i: usize) -> f32 {
    f32::from_ne_bytes(bytes[i * 4..][..4].try_into().unwrap())
}

#[test]
fn batched_scales_and_topo_palette() {
    let Some(ctx) = context::test_gpu_context("batched_scales_and_topo_palette") else {
        return;
    };
    let mut batcher = GpuTileBatcher::new(&ctx);
    let row = [0., 0., 200., 0., 128., 0., 0., 0., 0.];
    let slab = GpuSlab::upload(&ctx.device, &row.repeat(4), 9, 4, 9).unwrap();
    let tiles = [
        TileCoordSlice {
            u_coords: &[2., 3., 4., 5.],
            v_coords: &[0., 1., 2., 3.],
        },
        TileCoordSlice {
            u_coords: &[2., 4., 6., 8.],
            v_coords: &[0., 1., 2., 3.],
        },
    ];
    let topo = cogzilla_kernel::parse_catalog_name("topo").unwrap().lut();
    let opts = BatchRenderOptions {
        mode: GpuColormapMode::Bilinear,
        rescale_min: 0.,
        rescale_max: 255.,
        lut_rgba_u32: topo.rgba_u32(),
        output: GpuPixelOutput::IndexedU8,
    };
    let bytes = batcher.render_batch(&slab, &tiles, opts).unwrap();
    assert_eq!([bytes[0], bytes[16]], [200, 101]);
    assert_eq!(bytes[2], 129);
    let offset = usize::from(bytes[2]) * 3;
    assert_eq!(
        topo.nodata_palette().plte()[offset..offset + 3],
        [13, 37, 19]
    );
}

#[test]
fn weighted_groups_and_fractional_coverage() {
    let Some(ctx) = context::test_gpu_context("weighted_groups_and_fractional_coverage") else {
        return;
    };
    let mut reducer = GpuWeightedStatsReducer::new(&ctx);
    let req = WeightedStatsRequest {
        covs: &[1.; 3],
        win_w: 1,
        row_areas: &[1., 1., 4.],
        area_weighted: true,
        cov_eps: 1e-12,
        pixel_set_eps: 1e-6,
        num_bins: 1,
        hist_range: None,
        percentiles: &[],
    };
    let stats = reducer
        .reduce_weighted_bands(&[&[0., 0., 1024.]], req)
        .unwrap()
        .remove(0);
    assert_eq!(
        (stats.majority, stats.minority, stats.unique_bins),
        (0., 1024., 2)
    );
    let equal = WeightedStatsRequest {
        covs: &[1.; 2],
        area_weighted: false,
        ..req
    };
    let stats = reducer
        .reduce_weighted_bands(&[&[0., 1024.]], equal)
        .unwrap()
        .remove(0);
    assert_eq!(stats.median, 512.);
    let tiny = WeightedStatsRequest {
        covs: &[2.0f32.powi(-22)],
        ..req
    };
    let stats = reducer
        .reduce_weighted_bands(&[&[7.]], tiny)
        .unwrap()
        .remove(0);
    assert_eq!(
        (stats.valid_pixels, stats.mean, stats.min, stats.max),
        (1, 7., 7., 7.)
    );
    let hist = WeightedStatsRequest {
        covs: &[1. / 256.; 256],
        win_w: 256,
        hist_range: Some((0., 10.)),
        ..req
    };
    let stats = reducer
        .reduce_weighted_bands(&[&[7., 8.].repeat(128)], hist)
        .unwrap()
        .remove(0);
    assert_eq!(stats.hist_counts, [1.]);
    let adjacent = reducer
        .reduce_weighted_bands(&[&[0., 0.125, 1024.]], req)
        .unwrap()
        .remove(0);
    assert_eq!(
        (adjacent.unique_bins, adjacent.majority, adjacent.minority),
        (3, 0., 0.)
    );
    let distinct: Vec<_> = (0..1025).map(|i| i as f32).collect();
    let dense = WeightedStatsRequest {
        covs: &[1.; 1025],
        win_w: 1025,
        ..req
    };
    assert!(matches!(
        reducer.reduce_weighted_bands(&[&distinct], dense),
        Err(GpuError::Unsupported(_))
    ));
}

#[test]
fn strided_statistics_preserve_rank_range_and_mean_correction() {
    let Some(ctx) = context::test_gpu_context("strided_statistics") else {
        return;
    };
    let mut reducer = GpuStatsReducer::new(&ctx);
    let slab = GpuSlab::upload(
        &ctx.device,
        &[16_777_218., 100., 16_777_216., 100.],
        1,
        2,
        2,
    )
    .unwrap();
    let stats = reducer.reduce_slab(&slab, None, 1, None, &[98.]).unwrap();
    assert_eq!((stats.total_pixels, stats.valid_pixels), (2, 2));
    assert_eq!((stats.mean, stats.std), (Some(16_777_217.), Some(1.)));
    assert_eq!(stats.percentiles, [(98., Some(16_777_218.))]);
    let extremes = reducer
        .reduce_f32(&[f32::MAX, -f32::MAX], None, 1, None, &[])
        .unwrap();
    assert_eq!(extremes.mean, Some(0.0));
    let planes = [vec![16_777_218.; 4096], vec![16_777_216.; 4096]].concat();
    let stats = reducer.reduce_f32(&planes, None, 1, None, &[]).unwrap();
    assert_eq!((stats.mean, stats.std), (Some(16_777_217.), Some(1.)));
    let stats = reducer
        .reduce_f32(
            &[-1037.8, 0., 1037.8],
            None,
            1,
            Some((-1037.8, 1037.8)),
            &[],
        )
        .unwrap();
    assert_eq!(stats.hist_counts, [1]);
}

#[test]
fn temporal_extrema_survive_anchor_subtraction() {
    let Some(ctx) = context::test_gpu_context("temporal_extrema") else {
        return;
    };
    let mut reducer = GpuTemporalReducer::new(&ctx);
    let flat = [33_554_432.0f32, -33_554_432.0, 1.0, -1.0];
    for (op, expected) in [
        (TemporalOp::Min, [1., -33_554_432.]),
        (TemporalOp::Max, [33_554_432., -1.]),
    ] {
        let mut grid = reducer.create_grid(2).unwrap();
        reducer
            .push_grid_batch(
                &grid,
                TemporalSlotBatch {
                    state_base: 0,
                    state_row_stride: 2,
                    width: 2,
                    height: 1,
                    slices_f32: &flat,
                    t_vals: &[0., 1.],
                    is_last: &[false, true],
                    merge: false,
                },
            )
            .unwrap();
        assert_eq!(reducer.finish_grid_buf(&mut grid, op, 2).unwrap(), expected);
    }
}

#[test]
fn mosaic_infinities_moments_and_midpoint_ties() {
    use GpuPixelSelection::*;
    let Some(ctx) = context::test_gpu_context("mosaic_infinities") else {
        return;
    };
    let mut comp = GpuMosaicCompositor::new(&ctx);
    let planes: &[&[f32]] = &[&[f32::INFINITY, 16_777_218.], &[7., 16_777_216.]];
    for (op, expected) in [
        (First, f32::INFINITY),
        (Highest, f32::INFINITY),
        (Lowest, 7.),
        (Count, 2.),
        (Mean, f32::INFINITY),
        (Median, f32::INFINITY),
        (Stdev, f32::NAN),
    ] {
        let MosaicCompositeResult::F32(out) = comp
            .composite(
                MosaicUpload::Direct {
                    planes,
                    width: 2,
                    height: 1,
                },
                op,
                MosaicOutput::F32,
            )
            .unwrap()
        else {
            panic!()
        };
        if op == Stdev {
            assert!(out[0].is_nan());
            assert_eq!(out[1], 1.);
        } else {
            assert_eq!(out[0], expected, "{op:?}");
        }
    }
    let bands: [Vec<&[f32]>; 2] = [vec![&[16_777_218.], &[16_777_216.]], vec![&[0.], &[0.]]];
    let MosaicCompositeResult::F32Bands(out) = comp
        .composite(
            MosaicUpload::DirectBands {
                bands: &bands,
                width: 1,
                height: 1,
            },
            Medoid,
            MosaicOutput::F32Bands,
        )
        .unwrap()
    else {
        panic!()
    };
    assert_eq!(out[0], [16_777_218.]);
}

#[test]
fn terrain_ray_taps_zenith_color_formula_and_tpi() {
    let Some(ctx) = context::test_gpu_context("terrain_ray_taps") else {
        return;
    };
    let gpu = GpuCoalescer::new(&ctx, 1, 0);
    let mut dem = [0.; 25 * 25];
    dem[9 * 25 + 10] = 100.;
    // From (5,10), only the fractional second tap touches this ridge.
    dem[8 * 25 + 7] = 100.;
    dem[18 * 25 + 18] = 30.;
    let slab = Arc::new(GpuSlab::upload(&ctx.device, &dem, 25, 25, 25).unwrap());
    let axis: Vec<_> = (0..25).map(|x| x as f32).collect();
    let render = |alg, dx, dy, formula, output| {
        gpu.submit(CoalescedJob::Terrain {
            source: TerrainSource::Direct(Arc::clone(&slab)),
            plan: plan(&axis, &axis),
            mode: GpuColormapMode::Nearest,
            alg,
            pixel_size_x_m: dx,
            pixel_size_y_m: dy,
            rescale_min: 0.,
            rescale_max: 255.,
            lut_u32: [0xff40_4040; 256],
            formula,
            output,
        })
        .unwrap()
    };
    let tpi = DemAlgorithm::Tpi {
        radius: 1,
        radius_m: None,
        normalize: true,
    };
    assert_eq!(
        sample(
            &render(tpi, 2., 6., None, CoalescedOutput::RawF32),
            18 * 25 + 18
        ),
        7.5
    );
    let shadow = |altitude_deg| DemAlgorithm::Shadows {
        azimuth_deg: 30.,
        altitude_deg,
        radius: 8,
        z_factor: 1.,
        penumbra_deg: 0.,
    };
    let i = 10 * 25 + 10;
    for (alt, expected) in [(45., 0.), (90., 1.)] {
        assert_eq!(
            sample(
                &render(shadow(alt), 1., 1., None, CoalescedOutput::RawF32),
                i
            ),
            expected
        );
    }
    let relief = |altitude_deg, blend_intensity, cast_shadows| DemAlgorithm::ShadedRelief {
        azimuth_deg: 30.,
        altitude_deg,
        z_factor: 1.,
        blend_intensity,
        multidirectional: false,
        cast_shadows,
        ambient_svf: 0.,
        shadow_radius: 8,
        penumbra_deg: 0.,
    };
    let rgb = |alt, blend, cast, formula| {
        let bytes = render(
            relief(alt, blend, cast),
            1.,
            1.,
            formula,
            CoalescedOutput::Rgba8,
        );
        let at = (10 * 25 + 5) * 4;
        bytes[at..at + 4].to_vec()
    };
    assert_ne!(rgb(45., 1., true, None), rgb(45., 1., false, None));
    assert_eq!(rgb(90., 1., true, None), rgb(90., 1., false, None));
    let formula = GpuColorFormula::from_gamma_sigmoidal_sat(Some(2.), None, None);
    let expected = formula.rgb_lut.as_ref().unwrap()[64] as u8;
    assert_eq!(
        rgb(90., 0., true, Some(formula)),
        [expected, expected, expected, 255]
    );
}

#[test]
fn planar_sampling_vm_and_gamma_map() {
    let Some(ctx) = context::test_gpu_context("planar_sampling_vm_and_gamma_map") else {
        return;
    };
    let gpu = GpuCoalescer::new(&ctx, 1, 0);
    let slab = |v: &[f32], w, h| {
        Arc::new(GpuMultiBandSlab::upload_bands(&ctx.device, &[v], w, h, w).unwrap())
    };
    let planar = |v: &[f32], w, h, u: &[f32], y: &[f32], mode| {
        sample(
            &gpu.submit(CoalescedJob::MultiBandF32 {
                slab: slab(v, w, h),
                plan: plan(u, y),
                mode,
            })
            .unwrap(),
            0,
        )
    };
    assert_eq!(
        planar(
            &[10., 20.],
            2,
            1,
            &[0.5f32.next_down()],
            &[0.],
            GpuColormapMode::Nearest
        ),
        10.
    );
    let row = [10., 20.];
    let rgb =
        Arc::new(GpuMultiBandSlab::upload_bands(&ctx.device, &[&row[..]; 3], 2, 1, 2).unwrap());
    let nearest = GpuColormapMode::Nearest;
    let below_half = || plan(&[0.5f32.next_down()], &[0.]);
    let formula = GpuColorFormula::from_gamma_sigmoidal_sat(None, None, None);
    let rgba = gpu
        .submit(CoalescedJob::Rgb {
            slab: Arc::clone(&rgb),
            plan: below_half(),
            mode: nearest,
            rescale_min: [0.; 3],
            rescale_max: [255.; 3],
            nodata_fill: [0.; 3],
            formula: formula.clone(),
            lupton: None,
            output: CoalescedOutput::Rgba8,
        })
        .unwrap();
    assert_eq!(rgba, [10, 10, 10, 255]);
    let pansharpened = gpu
        .submit(CoalescedJob::Pansharpen {
            ms_slab: rgb,
            ms_plan: Box::new(plan(&[0.], &[0.])),
            ms_mode: nearest,
            pan_slab: Arc::new(GpuSlab::upload(&ctx.device, &row, 2, 1, 2).unwrap()),
            pan_plan: Box::new(below_half()),
            pan_mode: nearest,
            params: Default::default(),
            rescale_min: [0.; 3],
            rescale_max: [255.; 3],
            formula,
            output: CoalescedOutput::Rgba8,
        })
        .unwrap();
    assert_eq!(pansharpened, [10, 10, 10, 255]);
    let impulse = [0., 0., 200., 0., 0., 0., 0., 0., 0.].repeat(4);
    assert_eq!(
        planar(
            &impulse,
            9,
            4,
            &[2., 4., 6., 8.],
            &[0., 1., 2., 3.],
            GpuColormapMode::Bilinear
        ),
        100.
    );
    let mut dem = [0.; 8 * 8];
    for row in dem.chunks_exact_mut(8) {
        row[4] = 1e8;
    }
    assert_eq!(
        planar(&dem, 8, 8, &[3.], &[3.], GpuColormapMode::Lanczos3),
        0.
    );
    let expr = |a, b, op| {
        let instrs = vec![
            GpuInstr::load_band(0),
            GpuInstr::push_const(b),
            GpuInstr::op(op),
        ];
        sample(
            &gpu.submit(CoalescedJob::Expr {
                slab: slab(&[a], 1, 1),
                plan: plan(&[0.], &[0.]),
                mode: GpuColormapMode::Nearest,
                instrs,
                rescale_min: 0.,
                rescale_max: 1.,
                lut_u32: [0; 256],
                output: CoalescedOutput::RawF32,
            })
            .unwrap(),
            0,
        )
    };
    assert_eq!(expr(7., f32::INFINITY, 31), 7.);
    assert_eq!(expr(-0., 3., 6).to_bits(), (-0.0f32).to_bits());
    // Subnormal 2^-130 may flush to zero on FTZ GPUs (e.g., Apple Metal); verify normal negative power too.
    assert!(matches!(
        expr(2.0f32.powi(65), -2., 6).to_bits(),
        0 | 0x80000
    ));
    assert_eq!(expr(2.0f32.powi(63), -2., 6), 2.0f32.powi(-126));
    let a = 2.0f32.powi(63);
    let out = gpu
        .submit(CoalescedJob::Speckle {
            slab: slab(&[a, a, a, 0., a, 0., 0., 0., 0.], 3, 3),
            plan: plan(&[0., 1., 2.], &[0., 1., 2.]),
            mode: GpuColormapMode::Nearest,
            alg: SpeckleAlgorithm::GammaMap {
                window: 3,
                looks: 1.,
                to_db: false,
            },
            post: GpuSpecklePost::None,
            rescale_min: [0.; 3],
            rescale_max: [1.; 3],
            lut_u32: [0; 256],
            formula: GpuColorFormula::from_gamma_sigmoidal_sat(None, None, None),
            output: CoalescedOutput::RawF32,
        })
        .unwrap();
    assert!((sample(&out, 4) / 4.199787e18 - 1.).abs() < 1e-5);
}

#[test]
fn terrain_gaussian_cancellation_and_tri_range() {
    use cogzilla_kernel::{DemStencil3x3, eval_dem_stencil};

    let Some(ctx) = context::test_gpu_context("terrain_gaussian_cancellation_and_tri_range") else {
        return;
    };
    let gpu = GpuCoalescer::new(&ctx, 1, 0);
    let render = |dem: &[f32], size, alg, spacing| {
        let axis = &[0., 1., 2.][..size as usize];
        gpu.submit(CoalescedJob::Terrain {
            source: TerrainSource::Direct(Arc::new(
                GpuSlab::upload(&ctx.device, dem, size, size, size).unwrap(),
            )),
            plan: plan(axis, axis),
            mode: GpuColormapMode::Nearest,
            alg,
            pixel_size_x_m: spacing,
            pixel_size_y_m: spacing,
            rescale_min: 0.,
            rescale_max: 255.,
            lut_u32: [0; 256],
            formula: None,
            output: CoalescedOutput::RawF32,
        })
        .unwrap()
    };
    let gaussian = DemAlgorithm::Curvature {
        kind: CurvatureKind::Gaussian,
        z_factor: 1.,
    };
    for corner in [4., 3., 5.] {
        let dem = [corner, 1., 0., 1., 0., 1., 0., 1., corner];
        let stencil = DemStencil3x3::from_rows(&dem[..3], &dem[3..6], &dem[6..], 1);
        let cpu = eval_dem_stencil(stencil, 1. / 0.03, 1. / 0.03, gaussian);
        let got = sample(&render(&dem, 3, gaussian, 0.03), 4);
        assert!((got - cpu).abs() <= cpu.abs() * 1e-6, "{got} vs {cpu}");
    }
    let nan = f32::NAN;
    for diff in [1e19, 0., 1e-24] {
        for normalize in [false, true] {
            let tri = DemAlgorithm::Tri { normalize };
            let stencil = DemStencil3x3::cross(nan, nan, 0., diff, nan);
            let cpu = eval_dem_stencil(stencil, 0.5, 0.5, tri);
            let bytes = render(&[0., diff, nan, nan], 2, tri, 2.);
            for i in 0..2 {
                let got = sample(&bytes, i);
                assert!((got - cpu).abs() <= cpu * 1e-6, "{got} vs {cpu}");
            }
            assert!(sample(&bytes, 2).is_nan());
        }
    }
}

#[test]
fn tpi_flat_planes_and_offset_relief() {
    let Some(ctx) = context::test_gpu_context("tpi_flat_planes_and_offset_relief") else {
        return;
    };
    let gpu = GpuCoalescer::new(&ctx, 1, 0);
    let render = |dem: &[f32], n: usize, radius| {
        let side = n as u32;
        let slab = Arc::new(GpuSlab::upload(&ctx.device, dem, side, side, side).unwrap());
        let axis: Vec<_> = (0..n).map(|x| x as f32).collect();
        gpu.submit(CoalescedJob::Terrain {
            source: TerrainSource::Direct(slab),
            plan: plan(&axis, &axis),
            mode: GpuColormapMode::Nearest,
            alg: DemAlgorithm::Tpi {
                radius,
                radius_m: None,
                normalize: false,
            },
            pixel_size_x_m: 1.,
            pixel_size_y_m: 1.,
            rescale_min: 0.,
            rescale_max: 255.,
            lut_u32: [0; 256],
            formula: None,
            output: CoalescedOutput::RawF32,
        })
        .unwrap()
    };
    for (n, r, z) in [
        (2, 1, 1000.),
        (3, 1, 1_000_000. + 0.125),
        (3, 2, 1000.1),
        (3, 1, 2f32.powi(126)),
        (5, 2, 2f32.powi(126)),
    ] {
        let bytes = render(&vec![z; n * n], n, r);
        for i in 0..n * n {
            let value = sample(&bytes, i);
            assert_eq!(value.to_bits(), 0, "r={r}, z={z}, i={i}: {value}");
        }
    }
    let n = 9;
    for r in [1, 2] {
        let mut dem = vec![f32::NAN; n * n];
        for case in 0..3 {
            if case == 1 {
                dem[n * n / 2] = 1_000_000.;
            }
            if case == 2 {
                for (i, z) in dem.iter_mut().enumerate() {
                    if i % 7 != 0 {
                        *z = 1_000_000. + (i * i % 23) as f32;
                    }
                }
            }
            let bytes = render(&dem, n, r);
            // Compare interior pixels with the kernel using the surrounding input as halo.
            let halo = r as usize;
            let w = n - 2 * halo;
            let expected = cogzilla_kernel::eval_tpi_windowed(&dem, w, w, halo);
            for (i, want) in expected.into_iter().enumerate() {
                let got = sample(&bytes, (i / w + halo) * n + i % w + halo);
                assert!(
                    (got.is_nan() && want.is_nan()) || (got - want).abs() < 2e-6,
                    "case={case}, r={r}, i={i}: {got} vs {want}"
                );
            }
        }
    }
}
