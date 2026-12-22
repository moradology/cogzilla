use super::*;
use crate::colormap::pack_rgb_lut;

impl FrameState {
    fn mapping_batch_mut(&mut self) -> &mut InFlightBatch {
        match self {
            Self::Mapping { batch, .. } => batch,
            Self::Free(_) => panic!("expected FrameState::Mapping"),
        }
    }
}

impl WorkerState {
    fn free_frame_count(&self) -> usize {
        self.frames.iter().filter(|f| f.state.is_free()).count()
    }
}

#[test]
fn heterogeneous_concurrent_burst_coalesces_and_matches_serial() {
    let Some(ctx) = crate::context::test_gpu_context(
        "heterogeneous_concurrent_burst_coalesces_and_matches_serial",
    ) else {
        return;
    };

    // Two distinct slabs (simulating 2 different COGs)
    let make_slab = |phase: f32| {
        let w = 256usize;
        let h = 256usize;
        let mut data = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                data[y * w + x] = 500.0
                    + 300.0 * (x as f32 * 0.04 + phase).sin()
                    + 200.0 * (y as f32 * 0.05 - phase).cos();
            }
        }
        Arc::new(GpuSlab::upload(&ctx.device, &data, w as u32, h as u32, w as u32).unwrap())
    };
    let slab_a = make_slab(0.0);
    let slab_b = make_slab(1.3);

    let n = 128usize;
    let u: Vec<f32> = (0..n)
        .map(|i| 8.0 + (i as f32 / n as f32) * 238.0)
        .collect();
    let v: Vec<f32> = (0..n)
        .map(|i| 8.0 + (i as f32 / n as f32) * 238.0)
        .collect();
    let lut = cogzilla_kernel::ColormapName::Viridis.lut();
    let lut_u32 = pack_rgb_lut(lut.rgb_table());

    let serial_coalescer = GpuCoalescer::new(&ctx, 1, 0);
    // Serial ground truth for 3 distinct job types
    let ref_cm = serial_coalescer
        .submit(CoalescedJob::Colormap {
            slab: Arc::clone(&slab_a),
            plan: OwnedCoordPlan::Separable1D {
                u: u.clone(),
                v: v.clone(),
            },
            mode: GpuColormapMode::Lanczos3,
            rescale_min: 0.0,
            rescale_max: 1200.0,
            lut_u32,
            output: CoalescedOutput::IndexedU8,
        })
        .unwrap();
    let ref_f32 = serial_coalescer
        .submit(CoalescedJob::Colormap {
            slab: Arc::clone(&slab_b),
            plan: OwnedCoordPlan::Separable1D {
                u: u.clone(),
                v: v.clone(),
            },
            mode: GpuColormapMode::Lanczos3,
            rescale_min: 0.0,
            rescale_max: 1.0,
            lut_u32: [0u32; 256],
            output: CoalescedOutput::RawF32,
        })
        .unwrap();
    let ref_dem = serial_coalescer
        .submit(CoalescedJob::Terrain {
            slab: Arc::clone(&slab_a),
            plan: OwnedCoordPlan::Separable1D {
                u: u.clone(),
                v: v.clone(),
            },
            mode: GpuColormapMode::Lanczos3,
            alg: DemAlgorithm::Hillshade {
                azimuth_deg: 315.0,
                altitude_deg: 45.0,
                z_factor: 1.0,
            },
            pixel_size_x_m: 30.0,
            pixel_size_y_m: 30.0,
            rescale_min: 0.0,
            rescale_max: 255.0,
            lut_u32,
            formula: None,
            output: CoalescedOutput::Rgba8,
        })
        .unwrap();

    let coalescer = Arc::new(GpuCoalescer::new(&ctx, 32, 1000));
    let barrier = Arc::new(std::sync::Barrier::new(12));
    let mut handles = Vec::new();
    for i in 0..12usize {
        let c = Arc::clone(&coalescer);
        let b = Arc::clone(&barrier);
        let sa = Arc::clone(&slab_a);
        let sb = Arc::clone(&slab_b);
        let uu = u.clone();
        let vv = v.clone();
        handles.push(std::thread::spawn(move || {
            b.wait();
            let job = match i % 3 {
                0 => CoalescedJob::Colormap {
                    slab: sa,
                    plan: OwnedCoordPlan::Separable1D { u: uu, v: vv },
                    mode: GpuColormapMode::Lanczos3,
                    rescale_min: 0.0,
                    rescale_max: 1200.0,
                    lut_u32,
                    output: CoalescedOutput::IndexedU8,
                },
                1 => CoalescedJob::Colormap {
                    slab: sb,
                    plan: OwnedCoordPlan::Separable1D { u: uu, v: vv },
                    mode: GpuColormapMode::Lanczos3,
                    rescale_min: 0.0,
                    rescale_max: 1200.0,
                    lut_u32,
                    output: CoalescedOutput::RawF32,
                },
                _ => CoalescedJob::Terrain {
                    slab: sa,
                    plan: OwnedCoordPlan::Separable1D { u: uu, v: vv },
                    mode: GpuColormapMode::Lanczos3,
                    alg: DemAlgorithm::Hillshade {
                        azimuth_deg: 315.0,
                        altitude_deg: 45.0,
                        z_factor: 1.0,
                    },
                    pixel_size_x_m: 30.0,
                    pixel_size_y_m: 30.0,
                    rescale_min: 0.0,
                    rescale_max: 255.0,
                    lut_u32,
                    formula: None,
                    output: CoalescedOutput::Rgba8,
                },
            };
            (i % 3, c.submit(job).unwrap())
        }));
    }

    for h in handles {
        let (kind, out) = h.join().unwrap();
        match kind {
            0 => assert_eq!(out, ref_cm, "coalesced IndexedU8 must be bit-identical"),
            1 => assert_eq!(out, ref_f32, "coalesced RawF32 must be bit-identical"),
            _ => assert_eq!(
                out, ref_dem,
                "coalesced DEM Hillshade must be bit-identical"
            ),
        }
    }
    let st = coalescer.stats();
    assert_eq!(st.jobs_executed, 12);
    assert!(
        st.batches_submitted < 12 && st.max_batch_seen >= 2,
        "expected coalescing across 12 concurrent threads, got {st:?}"
    );
}

#[test]
fn five_family_multiband_burst_matches_serial() {
    let Some(ctx) = crate::context::test_gpu_context("five_family_multiband_burst_matches_serial")
    else {
        return;
    };

    let w = 128u32;
    let h = 128u32;
    let b0: Vec<f32> = (0..(w * h))
        .map(|i| 0.05 + ((i % w) as f32 * 0.008) + ((i / w) as f32 * 0.004))
        .collect();
    let b1: Vec<f32> = (0..(w * h))
        .map(|i| 0.02 + ((i % w) as f32 * 0.003) + ((i / w) as f32 * 0.006))
        .collect();
    let b2: Vec<f32> = (0..(w * h))
        .map(|i| 0.01 + (((i % w) ^ (i / w)) as f32 * 0.005))
        .collect();

    let single_slab = Arc::new(GpuSlab::upload(&ctx.device, &b0, w, h, w).unwrap());
    let mb3_slab = Arc::new(
        GpuMultiBandSlab::upload_bands(
            &ctx.device,
            &[b0.as_slice(), b1.as_slice(), b2.as_slice()],
            w,
            h,
            w,
        )
        .unwrap(),
    );
    let sar2_slab = Arc::new(
        GpuMultiBandSlab::upload_bands(&ctx.device, &[b0.as_slice(), b1.as_slice()], w, h, w)
            .unwrap(),
    );

    let n = 64usize;
    let u: Vec<f32> = (0..n).map(|i| 4.0 + i as f32 * 1.8).collect();
    let v: Vec<f32> = (0..n).map(|i| 4.0 + i as f32 * 1.8).collect();
    let mut lut_rgb = [[0u8; 3]; 256];
    for i in 0..256 {
        lut_rgb[i] = [i as u8, (255 - i) as u8, ((i * 3) & 255) as u8];
    }
    let lut_u32 = pack_rgb_lut(&lut_rgb);

    // NDVI = (b0 - b1) / (b0 + b1)
    let ndvi_instrs = vec![
        GpuInstr::load_band(0),
        GpuInstr::load_band(1),
        GpuInstr::op(cogzilla_kernel::expr_vm::Op::Sub.wire_opcode().unwrap()),
        GpuInstr::load_band(0),
        GpuInstr::load_band(1),
        GpuInstr::op(cogzilla_kernel::expr_vm::Op::Add.wire_opcode().unwrap()),
        GpuInstr::op(cogzilla_kernel::expr_vm::Op::Div.wire_opcode().unwrap()),
    ];
    let formula = GpuColorFormula::from_gamma_sigmoidal_sat(Some(1.2), Some((6.0, 0.5)), Some(1.3));

    let serial = GpuCoalescer::new(&ctx, 1, 0);
    let plan_ref = || OwnedCoordPlan::Separable1D {
        u: u.clone(),
        v: v.clone(),
    };
    let ref_cm = serial
        .submit(CoalescedJob::Colormap {
            slab: Arc::clone(&single_slab),
            plan: plan_ref(),
            mode: GpuColormapMode::Lanczos3,
            rescale_min: 0.0,
            rescale_max: 2.0,
            lut_u32,
            output: CoalescedOutput::IndexedU8,
        })
        .unwrap();
    let ref_dem = serial
        .submit(CoalescedJob::Terrain {
            slab: Arc::clone(&single_slab),
            plan: plan_ref(),
            mode: GpuColormapMode::Cubic,
            alg: DemAlgorithm::Hillshade {
                azimuth_deg: 315.0,
                altitude_deg: 45.0,
                z_factor: 1.0,
            },
            pixel_size_x_m: 30.0,
            pixel_size_y_m: 30.0,
            rescale_min: 0.0,
            rescale_max: 255.0,
            lut_u32,
            formula: None,
            output: CoalescedOutput::Rgba8,
        })
        .unwrap();
    let ref_expr = serial
        .submit(CoalescedJob::Expr {
            slab: Arc::clone(&mb3_slab),
            plan: plan_ref(),
            mode: GpuColormapMode::Lanczos3,
            instrs: ndvi_instrs.clone(),
            rescale_min: -1.0,
            rescale_max: 1.0,
            lut_u32,
            output: CoalescedOutput::IndexedU8,
        })
        .unwrap();
    let ref_rgb = serial
        .submit(CoalescedJob::Rgb {
            slab: Arc::clone(&mb3_slab),
            plan: plan_ref(),
            mode: GpuColormapMode::Lanczos3,
            rescale_min: [0.0, 0.0, 0.0],
            rescale_max: [2.0, 2.0, 2.0],
            nodata_fill: [0.0; 3],
            formula: formula.clone(),
            lupton: None,
            output: CoalescedOutput::Rgba8,
        })
        .unwrap();
    let ref_sar = serial
        .submit(CoalescedJob::SarRgb {
            slab: Arc::clone(&sar2_slab),
            plan: plan_ref(),
            mode: GpuColormapMode::Lanczos3,
            rescale_min: [-25.0, -30.0, 0.0],
            rescale_max: [0.0, -5.0, 15.0],
            formula: formula.clone(),
        })
        .unwrap();

    let coalescer = Arc::new(GpuCoalescer::new(&ctx, 32, 2000));
    let barrier = Arc::new(std::sync::Barrier::new(15));
    let mut handles = Vec::new();
    for i in 0..15usize {
        let c = Arc::clone(&coalescer);
        let b = Arc::clone(&barrier);
        let s1 = Arc::clone(&single_slab);
        let s3 = Arc::clone(&mb3_slab);
        let s2 = Arc::clone(&sar2_slab);
        let u_c = u.clone();
        let v_c = v.clone();
        let instrs = ndvi_instrs.clone();
        let form = formula.clone();
        handles.push(std::thread::spawn(move || {
            b.wait();
            let plan = OwnedCoordPlan::Separable1D { u: u_c, v: v_c };
            let job = match i % 5 {
                0 => CoalescedJob::Colormap {
                    slab: s1,
                    plan,
                    mode: GpuColormapMode::Lanczos3,
                    rescale_min: 0.0,
                    rescale_max: 2.0,
                    lut_u32,
                    output: CoalescedOutput::IndexedU8,
                },
                1 => CoalescedJob::Terrain {
                    slab: s1,
                    plan,
                    mode: GpuColormapMode::Cubic,
                    alg: DemAlgorithm::Hillshade {
                        azimuth_deg: 315.0,
                        altitude_deg: 45.0,
                        z_factor: 1.0,
                    },
                    pixel_size_x_m: 30.0,
                    pixel_size_y_m: 30.0,
                    rescale_min: 0.0,
                    rescale_max: 255.0,
                    lut_u32,
                    formula: None,
                    output: CoalescedOutput::Rgba8,
                },
                2 => CoalescedJob::Expr {
                    slab: s3,
                    plan,
                    mode: GpuColormapMode::Lanczos3,
                    instrs,
                    rescale_min: -1.0,
                    rescale_max: 1.0,
                    lut_u32,
                    output: CoalescedOutput::IndexedU8,
                },
                3 => CoalescedJob::Rgb {
                    slab: s3,
                    plan,
                    mode: GpuColormapMode::Lanczos3,
                    rescale_min: [0.0, 0.0, 0.0],
                    rescale_max: [2.0, 2.0, 2.0],
                    nodata_fill: [0.0; 3],
                    formula: form,
                    lupton: None,
                    output: CoalescedOutput::Rgba8,
                },
                _ => CoalescedJob::SarRgb {
                    slab: s2,
                    plan,
                    mode: GpuColormapMode::Lanczos3,
                    rescale_min: [-25.0, -30.0, 0.0],
                    rescale_max: [0.0, -5.0, 15.0],
                    formula: form,
                },
            };
            (i % 5, c.submit(job).unwrap())
        }));
    }

    for h in handles {
        let (kind, out) = h.join().unwrap();
        match kind {
            0 => assert_eq!(out, ref_cm, "Colormap mismatch"),
            1 => assert_eq!(out, ref_dem, "Terrain mismatch"),
            2 => assert_eq!(out, ref_expr, "Expr NDVI mismatch"),
            3 => assert_eq!(out, ref_rgb, "Rgb+ColorFormula mismatch"),
            _ => assert_eq!(out, ref_sar, "SarRgb+ColorFormula mismatch"),
        }
    }
    let st = coalescer.stats();
    assert_eq!(st.jobs_executed, 15);
    assert!(
        st.batches_submitted < 15 && st.max_batch_seen >= 3,
        "expected multi-family coalescing across 15 threads, got {st:?}"
    );
}

#[test]
fn dem_algorithm_gpu_modes_match_terrain_wgsl() {
    let rust_cases: &[(&str, DemAlgorithm, Option<u32>)] = &[
        (
            "Hillshade",
            DemAlgorithm::Hillshade {
                azimuth_deg: 315.0,
                altitude_deg: 45.0,
                z_factor: 1.0,
            },
            Some(0),
        ),
        ("Slope", DemAlgorithm::Slope { z_factor: 1.0 }, Some(1)),
        ("Aspect", DemAlgorithm::Aspect, Some(2)),
        (
            "Terrarium",
            DemAlgorithm::Terrarium {
                nodata_height: None,
            },
            Some(3),
        ),
        (
            "TerrainRgb",
            DemAlgorithm::TerrainRgb {
                nodata_height: None,
            },
            Some(4),
        ),
        (
            "MultidirectionalHillshade",
            DemAlgorithm::MultidirectionalHillshade {
                altitude_deg: 30.0,
                z_factor: 1.0,
            },
            Some(5),
        ),
        (
            "ShadedRelief",
            DemAlgorithm::ShadedRelief {
                azimuth_deg: 315.0,
                altitude_deg: 45.0,
                z_factor: 1.0,
                blend_intensity: 0.6,
                multidirectional: false,
                cast_shadows: false,
                ambient_svf: 0.0,
                shadow_radius: 32,
                penumbra_deg: 0.53,
            },
            Some(6),
        ),
        (
            "Curvature",
            DemAlgorithm::Curvature {
                kind: cogzilla_raster::CurvatureKind::Mean,
                z_factor: 1.0,
            },
            Some(7),
        ),
        ("Tri", DemAlgorithm::Tri { normalize: false }, Some(8)),
        (
            "Roughness",
            DemAlgorithm::Roughness { normalize: false },
            Some(9),
        ),
        (
            "TpiR1",
            DemAlgorithm::Tpi {
                radius: 1,
                radius_m: None,
                normalize: false,
            },
            Some(10),
        ),
        (
            "TpiR4",
            DemAlgorithm::Tpi {
                radius: 4,
                radius_m: None,
                normalize: false,
            },
            Some(15),
        ),
        (
            "Svf",
            DemAlgorithm::Svf {
                radius: 32,
                directions: 8,
                z_factor: 1.0,
            },
            Some(11),
        ),
        (
            "Openness",
            DemAlgorithm::Openness {
                kind: cogzilla_raster::OpennessKind::Positive,
                radius: 32,
                directions: 8,
                z_factor: 1.0,
            },
            Some(12),
        ),
        (
            "Shadows",
            DemAlgorithm::Shadows {
                azimuth_deg: 315.0,
                altitude_deg: 25.0,
                radius: 32,
                z_factor: 1.0,
                penumbra_deg: 0.53,
            },
            Some(13),
        ),
        (
            "Contours",
            DemAlgorithm::Contours {
                increment: 100.0,
                thickness: 1,
                minz: 0.0,
                maxz: 1000.0,
            },
            Some(14),
        ),
    ];
    let mut rust_modes = std::collections::BTreeSet::new();
    for &(name, alg, expected) in rust_cases {
        assert_eq!(alg.gpu_mode(), expected, "{name} gpu_mode mismatch");
        if let Some(m) = alg.gpu_mode() {
            rust_modes.insert(m);
        }
    }
    crate::wire_modes::assert_wire_modes(
        include_str!("../shaders/terrain.wgsl"),
        "params.alg_mode == ",
        &rust_modes,
        "terrain.wgsl vs DemAlgorithm::gpu_mode()",
    );
}

#[test]
fn unsupported_mode_returns_unsupported_distinct_from_invalid_dimensions() {
    let Some(ctx) = crate::context::test_gpu_context(
        "unsupported_mode_returns_unsupported_distinct_from_invalid_dimensions",
    ) else {
        return;
    };
    let coalescer = GpuCoalescer::new(&ctx, 4, 200);
    let plane = vec![1.0f32; 16];
    let slab = Arc::new(
        GpuMultiBandSlab::upload_bands(&ctx.device, &[&plane, &plane, &plane], 4, 4, 4).unwrap(),
    );
    let plan = OwnedCoordPlan::Separable1D {
        u: vec![0.0, 1.0, 2.0, 3.0],
        v: vec![0.0, 1.0, 2.0, 3.0],
    };

    // Unsupported mode (Rgb with IndexedU8) must return GpuError::Unsupported.
    let err = coalescer
        .submit(CoalescedJob::Rgb {
            slab: Arc::clone(&slab),
            plan,
            mode: GpuColormapMode::Nearest,
            rescale_min: [0.0; 3],
            rescale_max: [1.0; 3],
            nodata_fill: [0.0; 3],
            formula: GpuColorFormula {
                rgb_lut: None,
                saturation: None,
            },
            lupton: None,
            output: CoalescedOutput::IndexedU8,
        })
        .unwrap_err();
    assert!(
        matches!(err, GpuError::Unsupported(_)),
        "expected GpuError::Unsupported, got {err:?}"
    );

    // Zero output dimensions must still return GpuError::InvalidDimensions.
    let dim_err = coalescer
        .submit(CoalescedJob::Rgb {
            slab: Arc::clone(&slab),
            plan: OwnedCoordPlan::Separable1D {
                u: vec![],
                v: vec![],
            },
            mode: GpuColormapMode::Nearest,
            rescale_min: [0.0; 3],
            rescale_max: [1.0; 3],
            nodata_fill: [0.0; 3],
            formula: GpuColorFormula {
                rgb_lut: None,
                saturation: None,
            },
            lupton: None,
            output: CoalescedOutput::Rgba8,
        })
        .unwrap_err();
    assert!(
        matches!(dim_err, GpuError::InvalidDimensions(_)),
        "expected GpuError::InvalidDimensions, got {dim_err:?}"
    );

    // Shader-mismatch guards: horizon-lit ShadedRelief + RawF32, and Speckle SarRgb / multiband RGB + IndexedU8.
    let plan4 = || OwnedCoordPlan::Separable1D {
        u: vec![0.0, 1.0, 2.0, 3.0],
        v: vec![0.0, 1.0, 2.0, 3.0],
    };
    let dem = Arc::new(GpuSlab::upload(&ctx.device, &plane, 4, 4, 4).unwrap());
    let err_hz = coalescer
        .submit(CoalescedJob::Terrain {
            slab: dem,
            plan: plan4(),
            mode: GpuColormapMode::Nearest,
            alg: DemAlgorithm::ShadedRelief {
                azimuth_deg: 315.0,
                altitude_deg: 45.0,
                z_factor: 1.0,
                blend_intensity: 0.5,
                multidirectional: false,
                cast_shadows: true,
                ambient_svf: 0.0,
                shadow_radius: 8,
                penumbra_deg: 0.0,
            },
            pixel_size_x_m: 10.0,
            pixel_size_y_m: 10.0,
            rescale_min: 0.0,
            rescale_max: 100.0,
            lut_u32: [0u32; 256],
            formula: None,
            output: CoalescedOutput::RawF32,
        })
        .unwrap_err();
    assert!(matches!(err_hz, GpuError::Unsupported(_)));
    for post in [GpuSpecklePost::SarRgb, GpuSpecklePost::None] {
        let err_sp = coalescer
            .submit(CoalescedJob::Speckle {
                slab: Arc::clone(&slab),
                plan: plan4(),
                mode: GpuColormapMode::Nearest,
                alg: SpeckleAlgorithm::Lee {
                    window: 3,
                    looks: 1.0,
                    to_db: false,
                },
                post,
                rescale_min: [0.0; 3],
                rescale_max: [1.0; 3],
                lut_u32: [0u32; 256],
                formula: GpuColorFormula::from_gamma_sigmoidal_sat(None, None, None),
                output: CoalescedOutput::IndexedU8,
            })
            .unwrap_err();
        assert!(matches!(err_sp, GpuError::Unsupported(_)));
    }
}

#[test]
fn failed_or_timed_out_map_drops_staging_buffer_so_frame_reuses_cleanly() {
    let Some(ctx) = crate::context::test_gpu_context(
        "failed_or_timed_out_map_drops_staging_buffer_so_frame_reuses_cleanly",
    ) else {
        return;
    };
    let mut state = WorkerState::new(&ctx, 1);
    let data = vec![0.5f32; 16];
    let slab = Arc::new(GpuSlab::upload(&ctx.device, &data, 4, 4, 4).unwrap());
    let mk_req = |slab: Arc<GpuSlab>| {
        let (tx, rx) = mpsc::sync_channel(1);
        let req = PendingRequest {
            work_class: WorkClass::Auto,
            job: CoalescedJob::Colormap {
                slab,
                plan: OwnedCoordPlan::Separable1D {
                    u: vec![0.0, 1.0, 2.0, 3.0],
                    v: vec![0.0, 1.0, 2.0, 3.0],
                },
                mode: GpuColormapMode::Nearest,
                rescale_min: 0.0,
                rescale_max: 1.0,
                lut_u32: [0xFF00_00FF; 256],
                output: CoalescedOutput::Rgba8,
            }
            .into(),
            reply: Box::new(move |res| {
                let _ = tx.send(res);
            }),
            cancelled: None,
            enqueued_at: Instant::now(),
        };
        (req, rx)
    };

    // Case 1: Simulate map timeout while the real map_async is pending/completed on frame 0.
    let (req1, rx1) = mk_req(Arc::clone(&slab));
    assert_eq!(state.submit_batch(0, vec![req1]), 1);
    // Poll so the real staging buffer actually becomes mapped (worst-case for reuse bug!).
    let _ = state.gpu.device.poll(wgpu::PollType::wait_indefinitely());
    // Replace map_rx with a channel whose sender stays alive so recv_timeout genuinely times out.
    let (_hold_tx, timeout_rx) = mpsc::channel();
    state.frames[0].state.mapping_batch_mut().map_rx = timeout_rx;
    WorkerState::finish_mapping_frame(
        &state.gpu.device,
        &mut state.frames[0],
        Duration::from_millis(5),
        &state.gpu.health,
        &state.telemetry,
    );
    let err1 = rx1.recv().unwrap().unwrap_err();
    assert!(
        matches!(err1, GpuError::BufferMap(_)),
        "expected BufferMap timeout error, got {err1:?}"
    );
    assert!(
        matches!(state.frames[0].state, FrameState::Free(None)),
        "timed-out staging buffer must be dropped (Free(None)) so frame cannot be reused while mapped"
    );
    assert_eq!(
        state.telemetry.readback_failures[ReadbackFailureReason::Timeout.index()]
            .load(Ordering::Relaxed),
        1
    );
    assert_eq!(
        state.telemetry.staging_events[StagingEvent::Discard.index()].load(Ordering::Relaxed),
        1
    );
    assert_eq!(state.telemetry.ring_in_flight.load(Ordering::Relaxed), 0);
    assert_eq!(state.telemetry.staging_bytes.load(Ordering::Relaxed), 0);

    // Reuse the exact same ring frame 0 for a new batch — must allocate a fresh staging
    // buffer and succeed without "Buffer is still mapped" / "Buffer is already mapped".
    let (req2, rx2) = mk_req(Arc::clone(&slab));
    assert_eq!(state.submit_batch(0, vec![req2]), 1);
    assert_eq!(state.drain_completed(true), 1);
    let bytes2 = rx2.recv().unwrap().unwrap();
    assert_eq!(bytes2.len(), 4 * 4 * 4);
    assert!(
        ctx.is_healthy(),
        "reusing frame after timeout must stay healthy"
    );

    // Case 2: Simulate map_async callback returning Err(BufferAsyncError).
    let (req3, rx3) = mk_req(Arc::clone(&slab));
    assert_eq!(state.submit_batch(0, vec![req3]), 1);
    let _ = state.gpu.device.poll(wgpu::PollType::wait_indefinitely());
    let (err_tx, err_rx) = mpsc::channel();
    err_tx.send(Err(wgpu::BufferAsyncError)).unwrap();
    state.frames[0].state.mapping_batch_mut().map_rx = err_rx;
    WorkerState::finish_mapping_frame(
        &state.gpu.device,
        &mut state.frames[0],
        Duration::from_secs(1),
        &state.gpu.health,
        &state.telemetry,
    );
    let err3 = rx3.recv().unwrap().unwrap_err();
    assert!(
        matches!(err3, GpuError::BufferMap(_)),
        "expected BufferMap error on BufferAsyncError, got {err3:?}"
    );
    assert!(matches!(state.frames[0].state, FrameState::Free(None)));
    assert_eq!(
        state.telemetry.readback_failures[ReadbackFailureReason::MapError.index()]
            .load(Ordering::Relaxed),
        1
    );
    assert_eq!(
        state.telemetry.staging_events[StagingEvent::Discard.index()].load(Ordering::Relaxed),
        2
    );

    // Reuse frame 0 once more and verify clean output.
    let (req4, rx4) = mk_req(slab);
    assert_eq!(state.submit_batch(0, vec![req4]), 1);
    assert_eq!(state.drain_completed(true), 1);
    let bytes4 = rx4.recv().unwrap().unwrap();
    assert_eq!(bytes4, bytes2);
    assert!(ctx.is_healthy());
    assert_eq!(
        state.telemetry.staging_events[StagingEvent::Allocate.index()].load(Ordering::Relaxed),
        3
    );
    assert_eq!(state.telemetry.readback_us.snapshot().total_count(), 2);
    assert_eq!(state.telemetry.ring_in_flight.load(Ordering::Relaxed), 0);
}

#[test]
fn oversized_idle_decay_state_machine_resets_on_use_and_shrinks_after_threshold() {
    use crate::wgpu_util::IDLE_SHRINK_COMPLETIONS;

    let mut tracker = IdleShrinkTracker::new();
    // Non-oversized buffers never trigger shrink and keep counter at 0.
    for _ in 0..100 {
        assert!(!tracker.record_completion(false, false));
        assert_eq!(tracker.idle_completions(), 0);
    }

    // Oversized buffer counts up to IDLE_SHRINK_COMPLETIONS - 1 without shrinking.
    for expected in 1..IDLE_SHRINK_COMPLETIONS {
        assert!(!tracker.record_completion(true, false));
        assert_eq!(tracker.idle_completions(), expected);
    }

    // An oversized use resets the counter back to 0 without shrinking.
    assert!(!tracker.record_completion(true, true));
    assert_eq!(tracker.idle_completions(), 0);

    // Full idle run of IDLE_SHRINK_COMPLETIONS triggers shrink on the final frame and resets.
    for _ in 1..IDLE_SHRINK_COMPLETIONS {
        assert!(!tracker.record_completion(true, false));
    }
    assert!(tracker.record_completion(true, false));
    assert_eq!(tracker.idle_completions(), 0);
}

#[test]
fn job_slot_shrinks_oversized_tpi_aux_scratch_after_idle_completions() {
    use crate::wgpu_util::IDLE_SHRINK_COMPLETIONS;

    let Some(ctx) = crate::context::test_gpu_context(
        "job_slot_shrinks_oversized_tpi_aux_scratch_after_idle_completions",
    ) else {
        return;
    };
    let mut slot = JobSlot::new(&ctx.device).expect("JobSlot::new");
    assert!(!slot.is_oversized());
    slot.ensure_aux_caps(&ctx.device, MAX_RETAINED_SLOT_AUX_WORDS + 1024)
        .expect("ensure_aux_caps grow");
    assert!(slot.is_oversized());
    assert!(slot.aux_buf.capacity() > MAX_RETAINED_SLOT_AUX_WORDS);

    // First completion used the oversized aux buffer -> counter resets to 0.
    slot.maybe_shrink_oversized(&ctx.device);
    assert!(slot.aux_buf.capacity() > MAX_RETAINED_SLOT_AUX_WORDS);

    for _ in 0..(IDLE_SHRINK_COMPLETIONS - 1) {
        slot.maybe_shrink_oversized(&ctx.device);
        assert!(slot.aux_buf.capacity() > MAX_RETAINED_SLOT_AUX_WORDS);
    }
    slot.maybe_shrink_oversized(&ctx.device);
    assert_eq!(slot.aux_buf.capacity(), 4);
    assert!(!slot.is_oversized());
}

#[test]
fn lch_saturation_preserves_clipped_channels_and_truncates_interior() {
    let pixels = [[14, 66, 178], [240, 50, 50], [50, 240, 50], [50, 50, 240]];
    let cpu = cogzilla_kernel::ColorFormula::saturation(2.).unwrap();
    let expected = pixels.map(|rgb| cpu.apply(rgb));
    assert_eq!(expected[0][1], 61);
    for i in 0..3 {
        assert_eq!(expected[i + 1][i], 255);
    }

    let Some(ctx) = crate::context::test_gpu_context("lch_saturation") else {
        return;
    };
    let coalescer = GpuCoalescer::new(&ctx, 1, 0);
    let [r, g, b] = [0, 1, 2].map(|i| pixels.map(|rgb| f32::from(rgb[i])));
    let slab =
        Arc::new(GpuMultiBandSlab::upload_bands(&ctx.device, &[&r, &g, &b], 2, 2, 2).unwrap());
    let plan = OwnedCoordPlan::Separable1D {
        u: vec![0., 1.],
        v: vec![0., 1.],
    };
    let formula = GpuColorFormula::from_gamma_sigmoidal_sat(None, None, Some(2.));
    let direct = CoalescedJob::Rgb {
        slab: slab.clone(),
        plan: plan.clone(),
        mode: GpuColormapMode::Nearest,
        rescale_min: [0.; 3],
        rescale_max: [255.; 3],
        nodata_fill: [0.; 3],
        formula: formula.clone(),
        lupton: None,
        output: CoalescedOutput::Rgba8,
    };
    let expr = CoalescedJob::ExprRgb {
        slab,
        plan,
        mode: GpuColormapMode::Nearest,
        instrs: (0..3).map(GpuInstr::load_band).collect(),
        lens: [1; 3],
        rescale_min: [0.; 3],
        rescale_max: [255.; 3],
        formula,
    };
    for job in [direct, expr] {
        let rgba = coalescer.submit(job).unwrap();
        for (i, [r, g, b]) in expected.into_iter().enumerate() {
            assert_eq!(
                rgba[4 * i..4 * i + 4],
                [r, g, b, 255],
                "input {:?}",
                pixels[i]
            );
        }
    }
}

#[test]
fn coalescer_shares_immutable_jpeg_and_stats_pipelines_with_standalone_executors() {
    let Some(ctx) = crate::context::test_gpu_context(
        "coalescer_shares_immutable_jpeg_and_stats_pipelines_with_standalone_executors",
    ) else {
        return;
    };
    let jpeg_pipe = Arc::new(JpegDctPipeline::new(&ctx.device));
    let stats_pipe = Arc::new(StatsPipeline::new(&ctx.device));
    let coalescer = GpuCoalescer::with_shared_pipelines(
        &ctx,
        2,
        0,
        Arc::clone(&jpeg_pipe),
        Arc::clone(&stats_pipe),
    );
    let jpeg_enc = crate::jpeg::GpuJpegEncoder::with_pipeline(&ctx, Arc::clone(&jpeg_pipe));
    let stats_red = crate::stats::GpuStatsReducer::with_pipeline(&ctx, Arc::clone(&stats_pipe));
    assert!(Arc::ptr_eq(coalescer.jpeg_pipeline(), jpeg_enc.pipeline()));
    assert!(Arc::ptr_eq(
        coalescer.stats_pipeline(),
        stats_red.pipeline()
    ));

    // Exercise fused PreparedOutput::JpegCoeffs and PreparedOutput::Stats readbacks.
    let data: Vec<f32> = (1..=256).map(|i| i as f32).collect();
    let slab = Arc::new(GpuSlab::upload(&ctx.device, &data, 16, 16, 16).unwrap());
    let mk_cm = |output| CoalescedJob::Colormap {
        slab: Arc::clone(&slab),
        plan: OwnedCoordPlan::Separable1D {
            u: (0..16).map(|i| i as f32).collect(),
            v: (0..16).map(|i| i as f32).collect(),
        },
        mode: GpuColormapMode::Nearest,
        rescale_min: 1.0,
        rescale_max: 256.0,
        lut_u32: [0xFF80_4020; 256],
        output,
    };
    let jpeg_out = coalescer
        .submit(mk_cm(CoalescedOutput::Rgba8).with_jpeg(85))
        .unwrap();
    assert_eq!(jpeg_out.len(), 192 * 4);
    let stats_out = coalescer
        .submit(mk_cm(CoalescedOutput::RawF32).with_stats(None, 16, None))
        .unwrap();
    let decoded = crate::stats::decode_stats_readback(&stats_out, 256, 16, None, &[]);
    assert_eq!(decoded.valid_pixels, 256);
    assert!((decoded.min.unwrap() - 1.0).abs() < 1e-5);
    assert!((decoded.max.unwrap() - 256.0).abs() < 1e-5);
}

#[test]
fn owned_coord_plan_widened_scale_small_exact2d() {
    // 1×1 Exact2D must not panic and must return Some((1.0, 1.0)).
    let plan_1x1 = OwnedCoordPlan::Exact2D {
        dst_w: 1,
        dst_h: 1,
        u: vec![5.0],
        v: vec![7.0],
    };
    assert_eq!(
        plan_1x1.widened_scale(GpuColormapMode::Bilinear),
        Some((1.0, 1.0))
    );
    assert_eq!(
        plan_1x1.widened_scale(GpuColormapMode::Lanczos3),
        Some((1.0, 1.0))
    );

    // 2×2 Exact2D with 2.0x / 3.0x downsampling: mid_r = 0, mid_c = 0 -> no OOB panic.
    let plan_2x2 = OwnedCoordPlan::Exact2D {
        dst_w: 2,
        dst_h: 2,
        u: vec![0.0, 2.0, 0.0, 2.0],
        v: vec![0.0, 0.0, 3.0, 3.0],
    };
    assert_eq!(
        plan_2x2.widened_scale(GpuColormapMode::Bilinear),
        Some((2.0, 3.0))
    );
    assert_eq!(
        plan_2x2.widened_scale(GpuColormapMode::Cubic),
        Some((2.0, 3.0))
    );
    assert_eq!(
        plan_2x2.widened_scale(GpuColormapMode::Nearest),
        Some((1.0, 1.0))
    );

    // 2×3 and 3×2 rectangular Exact2D plans must also stay strictly in bounds.
    let plan_2x3 = OwnedCoordPlan::Exact2D {
        dst_w: 2,
        dst_h: 3,
        u: vec![0.0, 1.5, 0.0, 1.5, 0.0, 1.5],
        v: vec![0.0, 0.0, 2.5, 2.5, 5.0, 5.0],
    };
    assert_eq!(
        plan_2x3.widened_scale(GpuColormapMode::Lanczos3),
        Some((1.5, 2.5))
    );

    let plan_3x2 = OwnedCoordPlan::Exact2D {
        dst_w: 3,
        dst_h: 2,
        u: vec![0.0, 4.0, 8.0, 0.0, 4.0, 8.0],
        v: vec![0.0, 0.0, 0.0, 2.0, 2.0, 2.0],
    };
    assert_eq!(
        plan_3x2.widened_scale(GpuColormapMode::Cubic),
        Some((4.0, 2.0))
    );

    // Exact2D plan with NaN at the centre coordinate must scan for a finite probe and still
    // recover the true 2.0x downsampling scale (as `cogzilla_raster::coord_scale::exact_coord_scale` does for the CPU).
    let (w, h) = (8usize, 8usize);
    let mut u = vec![0.0f32; w * h];
    let mut v = vec![0.0f32; w * h];
    for r in 0..h {
        for c in 0..w {
            u[r * w + c] = (c as f32) * 2.0;
            v[r * w + c] = (r as f32) * 2.0;
        }
    }
    let mid = (h / 2) * w + (w / 2);
    u[mid] = f32::NAN;
    v[mid] = f32::NAN;
    let plan_nan_center = OwnedCoordPlan::Exact2D {
        dst_w: w,
        dst_h: h,
        u,
        v,
    };
    assert_eq!(
        plan_nan_center.widened_scale(GpuColormapMode::Bilinear),
        Some((2.0, 2.0))
    );
}

#[test]
fn owned_coord_plan_widened_scale_declines_above_max_limit() {
    // Near-4.0 (4.04) snaps to 4.0 and remains eligible for GPU widened shading.
    let plan_404 = OwnedCoordPlan::Separable1D {
        u: (0..8).map(|i| i as f32 * 4.04).collect(),
        v: (0..8).map(|i| i as f32 * 4.0).collect(),
    };
    assert_eq!(
        plan_404.widened_scale(GpuColormapMode::Lanczos3),
        Some((4.0, 4.0))
    );

    // Anything above 4.0 after snapping (on X, Y, or both) must return None so callers fall
    // back to CPU instead of silently clamping at 4.0 in WGSL.
    let plan_x_over = OwnedCoordPlan::Separable1D {
        u: (0..8).map(|i| i as f32 * 4.1).collect(),
        v: (0..8).map(|i| i as f32 * 2.0).collect(),
    };
    for mode in [
        GpuColormapMode::Bilinear,
        GpuColormapMode::Cubic,
        GpuColormapMode::Lanczos3,
    ] {
        assert_eq!(
            plan_x_over.widened_scale(mode),
            None,
            "mode={mode:?} must decline >4x X"
        );
    }
    assert_eq!(
        plan_x_over.widened_scale(GpuColormapMode::Nearest),
        Some((1.0, 1.0)),
        "Nearest never widens and must remain eligible"
    );

    let plan_y_over = OwnedCoordPlan::Separable1D {
        u: (0..8).map(|i| i as f32 * 1.0).collect(),
        v: (0..8).map(|i| i as f32 * 8.0).collect(),
    };
    assert_eq!(plan_y_over.widened_scale(GpuColormapMode::Bilinear), None);

    // Exact2D > 4.0x must also decline.
    let plan_exact_over = OwnedCoordPlan::Exact2D {
        dst_w: 2,
        dst_h: 2,
        u: vec![0.0, 6.0, 0.0, 6.0],
        v: vec![0.0, 0.0, 2.0, 2.0],
    };
    assert_eq!(plan_exact_over.widened_scale(GpuColormapMode::Cubic), None);

    // Grid2D > 4.0x must also decline.
    let mut grid_u = [0.0f32; 289];
    let mut grid_v = [0.0f32; 289];
    for r in 0..17 {
        for c in 0..17 {
            grid_u[r * 17 + c] = (c as f32) * 16.0 * 8.0; // 8x over 256px (cell_x = 16)
            grid_v[r * 17 + c] = (r as f32) * 16.0 * 2.0;
        }
    }
    let plan_grid_over = OwnedCoordPlan::Grid2D {
        dst_w: 256,
        dst_h: 256,
        grid_u,
        grid_v,
    };
    assert_eq!(
        plan_grid_over.widened_scale(GpuColormapMode::Lanczos3),
        None
    );
}

#[test]
fn coalescer_declines_widened_scale_above_max_limit() {
    let Some(ctx) =
        crate::context::test_gpu_context("coalescer_declines_widened_scale_above_max_limit")
    else {
        return;
    };
    let coalescer = GpuCoalescer::new(&ctx, 4, 0);
    let slab = Arc::new(
        GpuSlab::upload(&ctx.device, &[1.0f32; 64 * 64], 64, 64, 64).expect("slab upload"),
    );
    let lut = [0xff00_00ffu32; 256];

    // 8x downsampling with Bilinear/Cubic/Lanczos3 must be rejected as Unsupported.
    for mode in [
        GpuColormapMode::Bilinear,
        GpuColormapMode::Cubic,
        GpuColormapMode::Lanczos3,
    ] {
        let err = coalescer
            .submit(CoalescedJob::Colormap {
                slab: Arc::clone(&slab),
                plan: OwnedCoordPlan::Separable1D {
                    u: (0..4).map(|i| i as f32 * 8.0).collect(),
                    v: (0..4).map(|i| i as f32 * 8.0).collect(),
                },
                mode,
                rescale_min: 0.0,
                rescale_max: 2.0,
                lut_u32: lut,
                output: CoalescedOutput::Rgba8,
            })
            .expect_err("8x widened job must decline GPU dispatch");
        assert!(
            matches!(err, GpuError::Unsupported(_)),
            "expected GpuError::Unsupported for {mode:?}, got {err:?}"
        );
    }

    // Nearest at 8x and Bilinear at 4x must still succeed on the same coalescer.
    let nearest_ok = coalescer.submit(CoalescedJob::Colormap {
        slab: Arc::clone(&slab),
        plan: OwnedCoordPlan::Separable1D {
            u: (0..4).map(|i| i as f32 * 8.0).collect(),
            v: (0..4).map(|i| i as f32 * 8.0).collect(),
        },
        mode: GpuColormapMode::Nearest,
        rescale_min: 0.0,
        rescale_max: 2.0,
        lut_u32: lut,
        output: CoalescedOutput::Rgba8,
    });
    assert!(
        nearest_ok.is_ok(),
        "Nearest at 8x must succeed: {nearest_ok:?}"
    );

    let boundary_ok = coalescer.submit(CoalescedJob::Colormap {
        slab,
        plan: OwnedCoordPlan::Separable1D {
            u: (0..4).map(|i| i as f32 * 4.0).collect(),
            v: (0..4).map(|i| i as f32 * 4.0).collect(),
        },
        mode: GpuColormapMode::Lanczos3,
        rescale_min: 0.0,
        rescale_max: 2.0,
        lut_u32: lut,
        output: CoalescedOutput::Rgba8,
    });
    assert!(
        boundary_ok.is_ok(),
        "Lanczos3 at 4.0x must succeed: {boundary_ok:?}"
    );
}

#[test]
fn drain_completed_non_blocking_reaps_expired_stalled_frame_at_depth_2() {
    let Ok(ctx) = GpuContext::new(crate::GpuOptions::from_env()) else {
        return;
    };
    let slab = Arc::new(GpuSlab::upload(&ctx.device, &[1.0f32; 16], 4, 4, 4).expect("slab upload"));
    let mut state = WorkerState::new(&ctx, 2);
    let (tx, rx) = mpsc::channel();
    let req = PendingRequest {
        work_class: WorkClass::Auto,
        job: CoalescedJob::Colormap {
            slab,
            plan: OwnedCoordPlan::Separable1D {
                u: vec![0.0, 1.0, 2.0, 3.0],
                v: vec![0.0, 1.0, 2.0, 3.0],
            },
            mode: GpuColormapMode::Nearest,
            rescale_min: 0.0,
            rescale_max: 1.0,
            lut_u32: [0xFF00_00FF; 256],
            output: CoalescedOutput::Rgba8,
        }
        .into(),
        reply: Box::new(move |res| {
            let _ = tx.send(res);
        }),
        cancelled: None,
        enqueued_at: Instant::now(),
    };
    let frame_idx = state.select_any_free_frame().unwrap();
    assert_eq!(state.submit_batch(frame_idx, vec![req]), 1);

    // Simulate a permanently stalled frame with an already-expired deadline while another
    // ring frame is still free (so the worker only calls `drain_completed(false)`).
    let (_hold_tx, stalled_rx) = mpsc::channel();
    {
        let batch = state.frames[frame_idx].state.mapping_batch_mut();
        batch.map_rx = stalled_rx;
        batch.ready.store(false, Ordering::Release);
        batch.deadline = Instant::now() - Duration::from_millis(1);
    }

    assert_eq!(state.drain_completed(false), 1);
    assert!(!state.has_in_flight());
    assert_eq!(state.free_frame_count(), 2);
    let err = rx.recv().unwrap().unwrap_err();
    assert!(
        matches!(err, GpuError::BufferMap(_)),
        "expected BufferMap timeout on expired stalled frame, got {err:?}"
    );
    assert!(matches!(
        state.frames[frame_idx].state,
        FrameState::Free(None)
    ));
    assert_eq!(
        state.telemetry.readback_failures[ReadbackFailureReason::Timeout.index()]
            .load(Ordering::Relaxed),
        1
    );
    assert_eq!(
        state.telemetry.staging_events[StagingEvent::Discard.index()].load(Ordering::Relaxed),
        1
    );
    assert_eq!(state.telemetry.ring_in_flight.load(Ordering::Relaxed), 0);
}

#[test]
fn coalescer_drop_drains_in_flight_frames_without_hanging() {
    let Ok(ctx) = GpuContext::new(crate::GpuOptions::from_env()) else {
        return;
    };
    let slab = Arc::new(GpuSlab::upload(&ctx.device, &[0.5f32; 16], 4, 4, 4).expect("slab upload"));
    let coalescer = GpuCoalescer::new(&ctx, 4, 0);
    let (tx, rx) = mpsc::channel();
    coalescer
        .submit_with_callback(
            CoalescedJob::Colormap {
                slab,
                plan: OwnedCoordPlan::Separable1D {
                    u: vec![0.0, 1.0, 2.0, 3.0],
                    v: vec![0.0, 1.0, 2.0, 3.0],
                },
                mode: GpuColormapMode::Nearest,
                rescale_min: 0.0,
                rescale_max: 1.0,
                lut_u32: [0xFF00_00FF; 256],
                output: CoalescedOutput::Rgba8,
            },
            move |res| {
                let _ = tx.send(res);
            },
        )
        .expect("submit");
    // Immediately drop the coalescer on a helper thread while the frame is in flight so
    // the 5s timeout bounds BOTH the worker join and the in-flight job reply.
    let (done_tx, done_rx) = mpsc::channel();
    std::thread::spawn(move || {
        drop(coalescer);
        let _ = done_tx.send(());
    });
    done_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("coalescer drop/join must not hang");
    let bytes = rx
        .recv_timeout(Duration::from_secs(5))
        .expect("in-flight job reply after drop")
        .expect("job succeeded");
    assert_eq!(bytes.len(), 4 * 4 * 4);
}

/// Empirical Oracle #8: GPU coalescer job-routing, pre-encode cancellation, out-of-order
/// ring-frame completion, and retired slot reuse oracle.
///
/// Gives every job a unique pixel pattern (including two same-family, same-size jobs) so
/// swapped results between siblings cannot hide, sandwiches a pre-encode cancelled job into
/// a mixed-size batch, holds frame 0 while draining frame 1 out of order, then verifies
/// actual slot reuse and zero leaked frames on a final sentinel job.
#[test]
fn coalescer_unique_job_routing_cancel_out_of_order_and_slot_reuse() {
    let Some(ctx) = crate::context::test_gpu_context(
        "coalescer_unique_job_routing_cancel_out_of_order_and_slot_reuse",
    ) else {
        return;
    };

    let make_unique_slab = |base: f32, dim: u32| -> Arc<GpuSlab> {
        let mut data = Vec::with_capacity((dim * dim) as usize);
        for r in 0..dim {
            for c in 0..dim {
                data.push(base + (r as f32) * 10.0 + (c as f32));
            }
        }
        Arc::new(GpuSlab::upload(&ctx.device, &data, dim, dim, dim).expect("slab upload"))
    };

    let make_job_f32 = |slab: Arc<GpuSlab>, dim: usize| CoalescedJob::Colormap {
        slab,
        plan: OwnedCoordPlan::Separable1D {
            u: (0..dim).map(|i| i as f32).collect(),
            v: (0..dim).map(|i| i as f32).collect(),
        },
        mode: GpuColormapMode::Nearest,
        rescale_min: 0.0,
        rescale_max: 1.0,
        lut_u32: [0u32; 256],
        output: CoalescedOutput::RawF32,
    };

    let lut = cogzilla_kernel::ColormapName::Viridis.lut();
    let lut_u32 = pack_rgb_lut(lut.rgb_table());
    let make_job_idx8 = |slab: Arc<GpuSlab>, dim: usize| CoalescedJob::Colormap {
        slab,
        plan: OwnedCoordPlan::Separable1D {
            u: (0..dim).map(|i| i as f32).collect(),
            v: (0..dim).map(|i| i as f32).collect(),
        },
        mode: GpuColormapMode::Nearest,
        rescale_min: 0.0,
        rescale_max: 1000.0,
        lut_u32,
        output: CoalescedOutput::IndexedU8,
    };

    let slab_a = make_unique_slab(100.0, 4);
    let slab_b = make_unique_slab(500.0, 4); // same family & same size (64B) as A, distinct values!
    let slab_c = make_unique_slab(200.0, 9); // odd 9x9 IndexedU8 (108B staging != 64B, tests sort + non-4-multiple padding!)
    let slab_d = make_unique_slab(900.0, 4); // cancelled pre-encode
    let slab_e = make_unique_slab(300.0, 4); // frame 1 out-of-order batch
    let slab_f = make_unique_slab(700.0, 4); // reused-slot sentinel

    // Serial ground truth for each unique job.
    let serial = GpuCoalescer::new(&ctx, 1, 0);
    let ref_a = serial.submit(make_job_f32(Arc::clone(&slab_a), 4)).unwrap();
    let ref_b = serial.submit(make_job_f32(Arc::clone(&slab_b), 4)).unwrap();
    let ref_c = serial
        .submit(make_job_idx8(Arc::clone(&slab_c), 9))
        .unwrap();
    let ref_e = serial.submit(make_job_f32(Arc::clone(&slab_e), 4)).unwrap();
    let ref_f = serial.submit(make_job_f32(Arc::clone(&slab_f), 4)).unwrap();
    assert_ne!(
        ref_a, ref_b,
        "sibling same-family jobs must have distinct outputs"
    );

    let mut state = WorkerState::new(&ctx, 2);
    assert_eq!(state.free_frame_count(), 2);

    let (tx_a, rx_a) = mpsc::channel();
    let (tx_b, rx_b) = mpsc::channel();
    let (tx_c, rx_c) = mpsc::channel();
    let (tx_d, rx_d) = mpsc::channel();
    let cancel_flag = Arc::new(AtomicBool::new(true));

    let batch0 = vec![
        PendingRequest {
            work_class: WorkClass::Auto,
            job: make_job_f32(slab_a, 4).into(),
            reply: Box::new(move |r| {
                let _ = tx_a.send(r);
            }),
            cancelled: None,
            enqueued_at: Instant::now(),
        },
        PendingRequest {
            work_class: WorkClass::Auto,
            job: make_job_f32(slab_d, 4).into(),
            reply: Box::new(move |r| {
                let _ = tx_d.send(r);
            }),
            cancelled: Some(cancel_flag),
            enqueued_at: Instant::now(),
        },
        PendingRequest {
            work_class: WorkClass::Auto,
            job: make_job_idx8(slab_c, 9).into(),
            reply: Box::new(move |r| {
                let _ = tx_c.send(r);
            }),
            cancelled: None,
            enqueued_at: Instant::now(),
        },
        PendingRequest {
            work_class: WorkClass::Auto,
            job: make_job_f32(slab_b, 4).into(),
            reply: Box::new(move |r| {
                let _ = tx_b.send(r);
            }),
            cancelled: None,
            enqueued_at: Instant::now(),
        },
    ];

    let frame0 = state.select_any_free_frame().unwrap();
    assert_eq!(
        state.submit_batch(frame0, batch0),
        3,
        "batch0 must submit all 3 surviving jobs"
    );

    {
        let batch = state.frames[frame0].state.mapping_batch().unwrap();
        assert_eq!(
            batch.prepared.len(),
            3,
            "cancelled job D must not be encoded"
        );
        let mut byte_lens: Vec<usize> = batch
            .prepared
            .iter()
            .map(|j| j.output.staging_bytes())
            .collect();
        byte_lens.sort();
        assert_eq!(
            byte_lens,
            vec![64, 64, 108],
            "non-uniform staging sizes (64B vs 108B)"
        );
    }

    // Pre-encode cancelled job D must fail immediately with Cancelled (never corrupting A/B/C).
    let err_d = rx_d
        .recv_timeout(Duration::from_secs(2))
        .expect("cancelled job reply")
        .unwrap_err();
    assert!(
        matches!(err_d, GpuError::Cancelled),
        "expected GpuError::Cancelled for pre-encode cancelled job D, got {err_d:?}"
    );

    // Hold frame0's completion notification so frame1 drains FIRST (out-of-order completion).
    let (saved_ready0, real_rx0) = {
        let batch = state.frames[frame0].state.mapping_batch_mut();
        let saved = Arc::clone(&batch.ready);
        let (_dummy_tx, dummy_rx) = mpsc::channel();
        batch.ready = Arc::new(AtomicBool::new(false));
        (saved, std::mem::replace(&mut batch.map_rx, dummy_rx))
    };

    // Submit batch1 (Job E) on frame1 while frame0 is held.
    let (tx_e, rx_e) = mpsc::channel();
    let frame1 = state.select_any_free_frame().unwrap();
    assert_ne!(frame0, frame1);
    assert_eq!(
        state.submit_batch(
            frame1,
            vec![PendingRequest {
                work_class: WorkClass::Auto,
                job: make_job_f32(slab_e, 4).into(),
                reply: Box::new(move |r| {
                    let _ = tx_e.send(r);
                }),
                cancelled: None,
                enqueued_at: Instant::now(),
            }],
        ),
        1
    );

    // Poll until frame1 drains while frame0 stays held (generous 10s budget for Lavapipe).
    let mut drained_f1 = 0usize;
    for _ in 0..2000 {
        drained_f1 += state.drain_completed(false);
        if drained_f1 > 0 {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(
        drained_f1, 1,
        "frame1 must drain out-of-order while frame0 is held"
    );
    assert_eq!(
        rx_e.recv_timeout(Duration::from_secs(2)).unwrap().unwrap(),
        ref_e,
        "Job E on frame1 must receive its exact unique bytes"
    );
    assert!(matches!(
        state.frames[frame1].state,
        FrameState::Free(Some(_))
    ));

    // Now restore frame0's real readiness/receiver and drain frame0.
    {
        let batch = state.frames[frame0].state.mapping_batch_mut();
        batch.ready = saved_ready0;
        batch.map_rx = real_rx0;
    }
    assert_eq!(state.drain_completed(true), 1, "frame0 must drain cleanly");
    assert_eq!(
        rx_a.recv_timeout(Duration::from_secs(2)).unwrap().unwrap(),
        ref_a,
        "Job A must receive Job A's exact bytes (not sibling B)"
    );
    assert_eq!(
        rx_b.recv_timeout(Duration::from_secs(2)).unwrap().unwrap(),
        ref_b,
        "Job B must receive Job B's exact bytes (not sibling A)"
    );
    assert_eq!(
        rx_c.recv_timeout(Duration::from_secs(2)).unwrap().unwrap(),
        ref_c,
        "Job C (9x9 IndexedU8) must receive its exact bytes"
    );
    assert!(!state.has_in_flight());
    assert_eq!(state.free_frame_count(), 2);

    // Verify FIFO free-frame rotation: frame1 drained first so it is selected first,
    // then explicitly recycle retired `frame0` for final sentinel Job F.
    assert_eq!(
        state.select_any_free_frame(),
        Some(frame1),
        "frame1 drained first and should rotate ahead of frame0"
    );
    let (tx_f, rx_f) = mpsc::channel();
    assert_eq!(
        state.submit_batch(
            frame0,
            vec![PendingRequest {
                work_class: WorkClass::Auto,
                job: make_job_f32(slab_f, 4).into(),
                reply: Box::new(move |r| {
                    let _ = tx_f.send(r);
                }),
                cancelled: None,
                enqueued_at: Instant::now(),
            }],
        ),
        1
    );
    assert_eq!(state.drain_completed(true), 1);
    assert_eq!(
        rx_f.recv_timeout(Duration::from_secs(2)).unwrap().unwrap(),
        ref_f,
        "sentinel Job F on recycled slot must receive its exact bytes"
    );
    assert!(!state.has_in_flight());
    assert_eq!(
        state.free_frame_count(),
        2,
        "zero leaked ring frames after sentinel"
    );
    assert_eq!(
        state
            .telemetry
            .cancelled_before_submit
            .load(Ordering::Relaxed),
        1
    );
    let batch_snap = state.telemetry.batch_size.snapshot();
    assert_eq!(
        batch_snap.total_count(),
        3,
        "three actual submits (sizes 3, 1, 1)"
    );
    assert_eq!(batch_snap.sum, 5);
    assert_eq!(state.telemetry.queue_wait_us.snapshot().total_count(), 5);
    assert_eq!(state.telemetry.readback_us.snapshot().total_count(), 3);
    assert_eq!(state.telemetry.ring_in_flight.load(Ordering::Relaxed), 0);
}

#[test]
fn coalescer_telemetry_tracks_grow_idle_shrink_peak_and_prep_failure() {
    let Some(ctx) = crate::context::test_gpu_context(
        "coalescer_telemetry_tracks_grow_idle_shrink_peak_and_prep_failure",
    ) else {
        return;
    };
    let mut state = WorkerState::new(&ctx, 1);
    let init_bytes = state.telemetry.staging_bytes.load(Ordering::Relaxed);
    assert_eq!(init_bytes, (512 * 512 * 4 * 4) as u64);

    let slab = Arc::new(GpuSlab::upload(&ctx.device, &[0.5f32; 16], 4, 4, 4).unwrap());

    // 1. Mixed batch with 1 invalid-dimension prep failure + 1 valid job:
    //    actual submitted batch_size must record 1 (prepared.len()), not 2.
    let (tx_bad, rx_bad) = mpsc::channel();
    let (tx_ok, rx_ok) = mpsc::channel();
    let bad_job = CoalescedJob::Colormap {
        slab: Arc::clone(&slab),
        plan: OwnedCoordPlan::Separable1D {
            u: vec![],
            v: vec![0.0],
        },
        mode: GpuColormapMode::Nearest,
        rescale_min: 0.0,
        rescale_max: 1.0,
        lut_u32: [0u32; 256],
        output: CoalescedOutput::Rgba8,
    };
    let small_job = |s: Arc<GpuSlab>| CoalescedJob::Colormap {
        slab: s,
        plan: OwnedCoordPlan::Separable1D {
            u: vec![0.0, 1.0, 2.0, 3.0],
            v: vec![0.0, 1.0, 2.0, 3.0],
        },
        mode: GpuColormapMode::Nearest,
        rescale_min: 0.0,
        rescale_max: 1.0,
        lut_u32: [0u32; 256],
        output: CoalescedOutput::Rgba8,
    };
    assert_eq!(
        state.submit_batch(
            0,
            vec![
                PendingRequest {
                    work_class: WorkClass::Auto,
                    job: bad_job.into(),
                    reply: Box::new(move |r| {
                        let _ = tx_bad.send(r);
                    }),
                    cancelled: None,
                    enqueued_at: Instant::now(),
                },
                PendingRequest {
                    work_class: WorkClass::Auto,
                    job: small_job(Arc::clone(&slab)).into(),
                    reply: Box::new(move |r| {
                        let _ = tx_ok.send(r);
                    }),
                    cancelled: None,
                    enqueued_at: Instant::now(),
                },
            ]
        ),
        1
    );
    assert_eq!(state.drain_completed(true), 1);
    assert!(rx_bad.recv().unwrap().is_err());
    assert!(rx_ok.recv().unwrap().is_ok());
    assert_eq!(state.telemetry.batch_size.snapshot().total_count(), 1);
    assert_eq!(state.telemetry.batch_size.snapshot().sum, 1);

    // 2. Oversized staging grow (> MAX_RETAINED_STAGING_WORDS = 16M words = 64 MiB):
    //    submit a 4097x4097 Rgba8 job (16_785_409 words > 16_777_216) to trigger Grow,
    //    then run OVERSIZED_IDLE_SHRINK_FRAMES small jobs to trigger Shrink while peak stays high.
    let big_dim = 4097usize;
    let max_buf = ctx.device.limits().max_buffer_size;
    if ((big_dim * big_dim * 4) as u64) <= max_buf / 2 {
        let (tx_big, rx_big) = mpsc::channel();
        assert_eq!(
            state.submit_batch(
                0,
                vec![PendingRequest {
                    work_class: WorkClass::Auto,
                    job: CoalescedJob::Colormap {
                        slab: Arc::clone(&slab),
                        plan: OwnedCoordPlan::Separable1D {
                            u: vec![0.0; big_dim],
                            v: vec![0.0; big_dim],
                        },
                        mode: GpuColormapMode::Nearest,
                        rescale_min: 0.0,
                        rescale_max: 1.0,
                        lut_u32: [0u32; 256],
                        output: CoalescedOutput::Rgba8,
                    }
                    .into(),
                    reply: Box::new(move |r| {
                        let _ = tx_big.send(r);
                    }),
                    cancelled: None,
                    enqueued_at: Instant::now(),
                }]
            ),
            1
        );
        assert_eq!(state.drain_completed(true), 1);
        assert!(rx_big.recv().unwrap().is_ok());
        assert_eq!(
            state.telemetry.staging_events[StagingEvent::Grow.index()].load(Ordering::Relaxed),
            1
        );
        let peak = state.telemetry.staging_peak_bytes.load(Ordering::Relaxed);
        assert!(peak > (MAX_RETAINED_STAGING_WORDS as u64) * 4);

        for _ in 0..crate::wgpu_util::IDLE_SHRINK_COMPLETIONS {
            let (tx_s, rx_s) = mpsc::channel();
            assert_eq!(
                state.submit_batch(
                    0,
                    vec![PendingRequest {
                        work_class: WorkClass::Auto,
                        job: small_job(Arc::clone(&slab)).into(),
                        reply: Box::new(move |r| {
                            let _ = tx_s.send(r);
                        }),
                        cancelled: None,
                        enqueued_at: Instant::now(),
                    }]
                ),
                1
            );
            assert_eq!(state.drain_completed(true), 1);
            assert!(rx_s.recv().unwrap().is_ok());
        }
        assert_eq!(
            state.telemetry.staging_events[StagingEvent::Shrink.index()].load(Ordering::Relaxed),
            1
        );
        assert_eq!(state.telemetry.staging_bytes.load(Ordering::Relaxed), 0);
        assert_eq!(
            state.telemetry.staging_peak_bytes.load(Ordering::Relaxed),
            peak,
            "peak staging bytes must be retained after idle shrink"
        );
    }
}

#[test]
fn coalescer_telemetry_records_queue_full_rejection() {
    let Some(ctx) =
        crate::context::test_gpu_context("coalescer_telemetry_records_queue_full_rejection")
    else {
        return;
    };
    let coalescer = GpuCoalescer::new(&ctx, 1, 0);
    // Saturate pending_count to max_pending to exercise QueueFull without blocking the worker.
    coalescer
        .pending_count
        .store(coalescer.max_pending, Ordering::Release);
    let slab = Arc::new(GpuSlab::upload(&ctx.device, &[0.5f32; 16], 4, 4, 4).unwrap());
    let err = coalescer
        .submit(CoalescedJob::Colormap {
            slab,
            plan: OwnedCoordPlan::Separable1D {
                u: vec![0.0, 1.0, 2.0, 3.0],
                v: vec![0.0, 1.0, 2.0, 3.0],
            },
            mode: GpuColormapMode::Nearest,
            rescale_min: 0.0,
            rescale_max: 1.0,
            lut_u32: [0u32; 256],
            output: CoalescedOutput::Rgba8,
        })
        .unwrap_err();
    assert!(matches!(err, GpuError::QueueFull));
    let snap = coalescer.telemetry_snapshot();
    assert_eq!(
        snap.rejections[CoalescerRejectionReason::QueueFull.index()],
        1
    );
    coalescer.pending_count.store(0, Ordering::Release);
}

#[test]
fn pending_permit_cas_never_overshoots_max_pending_under_concurrent_submitters() {
    use std::sync::Barrier;

    let max_pending = 4usize;
    let threads = 16usize;
    let rounds = 200usize;
    let pending_count = Arc::new(AtomicUsize::new(0));
    let max_observed = Arc::new(AtomicUsize::new(0));

    // Phase 1: Single contended wave where winners hold their permits across a barrier so
    // exactly `max_pending` submitters must succeed and the rest must be rejected.
    let start_barrier = Arc::new(Barrier::new(threads));
    let hold_barrier = Arc::new(Barrier::new(threads));
    let release_barrier = Arc::new(Barrier::new(threads));
    let accepted = Arc::new(AtomicUsize::new(0));
    let rejected = Arc::new(AtomicUsize::new(0));

    std::thread::scope(|s| {
        for _ in 0..threads {
            let pending_count = Arc::clone(&pending_count);
            let max_observed = Arc::clone(&max_observed);
            let start_barrier = Arc::clone(&start_barrier);
            let hold_barrier = Arc::clone(&hold_barrier);
            let release_barrier = Arc::clone(&release_barrier);
            let accepted = Arc::clone(&accepted);
            let rejected = Arc::clone(&rejected);
            s.spawn(move || {
                start_barrier.wait();
                let permit = PendingPermit::try_acquire(&pending_count, max_pending);
                let cur = pending_count.load(Ordering::Acquire);
                max_observed.fetch_max(cur, Ordering::AcqRel);
                if permit.is_some() {
                    accepted.fetch_add(1, Ordering::Relaxed);
                } else {
                    rejected.fetch_add(1, Ordering::Relaxed);
                }
                // Hold acquired permits until every thread has attempted acquisition and
                // observed the saturated counter.
                hold_barrier.wait();
                assert_eq!(pending_count.load(Ordering::Acquire), max_pending);
                release_barrier.wait();
                drop(permit);
            });
        }
    });
    assert_eq!(accepted.load(Ordering::Relaxed), max_pending);
    assert_eq!(rejected.load(Ordering::Relaxed), threads - max_pending);
    assert_eq!(pending_count.load(Ordering::Acquire), 0);
    assert_eq!(max_observed.load(Ordering::Acquire), max_pending);

    // Phase 2: Sustain concurrent acquire/drop churn across many rounds.
    let churn_barrier = Arc::new(Barrier::new(threads));
    std::thread::scope(|s| {
        for _ in 0..threads {
            let pending_count = Arc::clone(&pending_count);
            let max_observed = Arc::clone(&max_observed);
            let churn_barrier = Arc::clone(&churn_barrier);
            s.spawn(move || {
                churn_barrier.wait();
                for _ in 0..rounds {
                    if let Some(permit) = PendingPermit::try_acquire(&pending_count, max_pending) {
                        let cur = pending_count.load(Ordering::Acquire);
                        max_observed.fetch_max(cur, Ordering::AcqRel);
                        assert!(
                            cur <= max_pending,
                            "pending_count {cur} overshot max_pending {max_pending}"
                        );
                        drop(permit);
                    }
                }
            });
        }
    });
    assert_eq!(pending_count.load(Ordering::Acquire), 0);
    assert!(
        max_observed.load(Ordering::Acquire) <= max_pending,
        "peak pending_count overshot max_pending"
    );
}

#[test]
fn owned_coord_plan_grid2d_slice_rows_matches_full_grid_bilinear() {
    let mut grid_u = [0.0f32; 289];
    let mut grid_v = [0.0f32; 289];
    for r in 0..17usize {
        for c in 0..17usize {
            grid_u[r * 17 + c] = (c as f32) * 10.0 + (r as f32) * 0.25;
            grid_v[r * 17 + c] = (r as f32) * 20.0 - (c as f32) * 0.5;
        }
    }
    let plan = OwnedCoordPlan::Grid2D {
        dst_w: 512,
        dst_h: 512,
        grid_u,
        grid_v,
    };
    // Non-cell-aligned slice must return None.
    assert!(plan.slice_rows(0, 1).is_none());
    // Exact single-cell slice (`512 / 16 = 32` rows per cell) must match full-grid eval.
    use cogzilla_raster::grid::eval_grid_uv;
    for cell in 0..16usize {
        let y0 = cell * 32;
        let y1 = y0 + 32;
        let Some(OwnedCoordPlan::Grid2D {
            dst_w: sw,
            dst_h: sh,
            grid_u: su,
            grid_v: sv,
        }) = plan.slice_rows(y0, y1)
        else {
            panic!("expected Grid2D slice for cell {cell}");
        };
        assert_eq!((sw, sh), (512, 32));
        for local_y in [0, 7, 16, 31] {
            for px in [0, 123, 256, 511] {
                let (u_full, v_full) = eval_grid_uv(&grid_u, &grid_v, px, y0 + local_y, 512, 512);
                let (u_sub, v_sub) = eval_grid_uv(&su, &sv, px, local_y, sw, sh);
                assert!(
                    (u_full - u_sub).abs() < 1e-4 && (v_full - v_sub).abs() < 1e-4,
                    "mismatch at cell={cell} px={px} y={local_y}: full=({u_full},{v_full}) sub=({u_sub},{v_sub})"
                );
            }
        }
    }

    // Upsampled / near-1:1 scales (0.5, 0.99, 1.02) snap to 1.0 and MUST be strip-eligible;
    // genuinely downsampled scales (> 1.05) must NOT strip.
    let sep_up = OwnedCoordPlan::Separable1D {
        u: (0..512).map(|i| i as f32 * 0.5).collect(),
        v: (0..512).map(|i| i as f32 * 0.99).collect(),
    };
    assert!(sep_up.all_strips_unwidened(GpuColormapMode::Bilinear, 32));
    let sep_near1 = OwnedCoordPlan::Separable1D {
        u: (0..512).map(|i| i as f32 * 1.02).collect(),
        v: (0..512).map(|i| i as f32 * 1.02).collect(),
    };
    assert!(sep_near1.all_strips_unwidened(GpuColormapMode::Bilinear, 32));
    let sep_down = OwnedCoordPlan::Separable1D {
        u: (0..512).map(|i| i as f32 * 1.5).collect(),
        v: (0..512).map(|i| i as f32 * 1.5).collect(),
    };
    assert!(!sep_down.all_strips_unwidened(GpuColormapMode::Bilinear, 32));
}

#[test]
fn grid2d_shader_matches_cpu_with_and_without_mask() {
    // At x=16 of width 17 the last cell fraction is 1/17. Subtracting
    // 15 from the rounded global position instead flips the nearest tap.
    let grid_u = std::array::from_fn(|i| match i % 17 {
        15 => 0.0,
        16 => 8.499996,
        x => x as f32,
    });
    let grid_v = std::array::from_fn(|i| (i / 17) as f32);
    let (u, _) = cogzilla_raster::grid::eval_grid_uv(&grid_u, &grid_v, 16, 0, 17, 24);
    assert!(u < 0.5);
    assert!(grid_u[16] * (256.0 / 17.0 - 15.0) >= 0.5);
    let Some(ctx) =
        crate::context::test_gpu_context("grid2d_shader_matches_cpu_with_and_without_mask")
    else {
        return;
    };
    let coalescer = GpuCoalescer::new(&ctx, 1, 0);
    let pixels: Vec<_> = (0..32 * 32).map(|i| i as f32).collect();
    let slab = Arc::new(GpuSlab::upload(&ctx.device, &pixels, 32, 32, 32).unwrap());
    for (dst_w, dst_h) in [(1usize, 1usize), (7, 15), (17, 24), (257, 33), (513, 31)] {
        let len = dst_w * dst_h;
        for masked in [false, true] {
            let plan = if masked {
                OwnedCoordPlan::Grid2DMasked {
                    dst_w,
                    dst_h,
                    uv_packed: [grid_u, grid_v].concat(),
                    mask_bits: vec![0x55555555; len.div_ceil(32)],
                }
            } else {
                OwnedCoordPlan::Grid2D {
                    dst_w,
                    dst_h,
                    grid_u,
                    grid_v,
                }
            };
            let bytes = coalescer
                .submit(CoalescedJob::Colormap {
                    slab: Arc::clone(&slab),
                    plan,
                    mode: GpuColormapMode::Nearest,
                    rescale_min: 0.0,
                    rescale_max: 1.0,
                    lut_u32: [0; 256],
                    output: CoalescedOutput::RawF32,
                })
                .unwrap();
            assert_eq!(bytes.len(), len * 4);
            for (i, chunk) in bytes.as_chunks::<4>().0.iter().enumerate() {
                let value = f32::from_le_bytes(*chunk);
                if masked && i % 2 == 1 {
                    assert!(value.is_nan());
                } else {
                    let (u, v) = cogzilla_raster::grid::eval_grid_uv(
                        &grid_u,
                        &grid_v,
                        i % dst_w,
                        i / dst_w,
                        dst_w,
                        dst_h,
                    );
                    assert_eq!(value, pixels[v.round() as usize * 32 + u.round() as usize]);
                }
            }
        }
    }
}
