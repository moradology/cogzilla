use super::*;

#[test]
fn policy_routes_tiny_cubic_to_cpu_and_lanczos_or_large_crops_to_gpu() {
    // Synthetic M5-like profile: 1500 us floor, 12 GB/s upload, 8 GB/s readback
    let mut policy = DispatchPolicy::new(GpuProfile::synthetic(1500.0, 12.0, 8.0, true));
    policy.override_mode = PolicyOverride::Auto;

    // 256x256 warm Cubic -> should stay on CPU
    let d_small_cubic = policy.decide(&DispatchRequest {
        op: GpuOp::FusedColormapCubic,
        dst_pixels: 256 * 256,
        upload_bytes: 0,
        readback_bytes: 256 * 256,
        batch_size: 1,
        in_flight: 0,
    });
    assert!(!d_small_cubic.use_gpu);
    assert_eq!(d_small_cubic.reason, DispatchReason::CpuFasterOrBelowMargin);

    // 256x256 warm Lanczos3 -> now stays on CPU after separable SIMD + LUT optimization
    let d_small_lanczos = policy.decide(&DispatchRequest {
        op: GpuOp::FusedColormapLanczos3,
        dst_pixels: 256 * 256,
        upload_bytes: 0,
        readback_bytes: 256 * 256,
        batch_size: 1,
        in_flight: 0,
    });
    assert!(!d_small_lanczos.use_gpu);
    assert_eq!(
        d_small_lanczos.reason,
        DispatchReason::CpuFasterOrBelowMargin
    );

    // 256x256 warm DEM Horn Lanczos3 -> still routes to GPU (non-separable stencil)
    let d_small_dem = policy.decide(&DispatchRequest {
        op: GpuOp::Dem {
            alg: GpuDemAlg::Hillshade,
            mode: GpuColormapMode::Lanczos3,
        },
        dst_pixels: 256 * 256,
        upload_bytes: 0,
        readback_bytes: 256 * 256,
        batch_size: 1,
        in_flight: 0,
    });
    assert!(d_small_dem.use_gpu);
    assert_eq!(d_small_dem.reason, DispatchReason::GpuFasterByMargin);

    // 2048x2048 warm Cubic & Lanczos3 with indexed u8 readback -> should route to GPU
    let d_large_cubic = policy.decide(&DispatchRequest {
        op: GpuOp::FusedColormapCubic,
        dst_pixels: 2048 * 2048,
        upload_bytes: 0,
        readback_bytes: 2048 * 2048,
        batch_size: 1,
        in_flight: 0,
    });
    assert!(d_large_cubic.use_gpu);
    let d_large_lanczos = policy.decide(&DispatchRequest {
        op: GpuOp::FusedColormapLanczos3,
        dst_pixels: 2048 * 2048,
        upload_bytes: 0,
        readback_bytes: 2048 * 2048,
        batch_size: 1,
        in_flight: 0,
    });
    assert!(d_large_lanczos.use_gpu);

    // Backpressure fallback when queue is full
    let d_busy = policy.decide(&DispatchRequest {
        op: GpuOp::FusedColormapLanczos3,
        dst_pixels: 2048 * 2048,
        upload_bytes: 0,
        readback_bytes: 2048 * 2048,
        batch_size: 1,
        in_flight: 4,
    });
    assert!(!d_busy.use_gpu);
    assert_eq!(d_busy.reason, DispatchReason::QueueBackpressure);
}

#[test]
fn policy_override_from_lookup_parses_aliases_and_defaults_on_invalid() {
    assert_eq!(PolicyOverride::from_lookup(&|_| None), PolicyOverride::Auto);
    for v in ["auto", "AUTO", "  auto  ", "", "   ", "bogus"] {
        assert_eq!(
            PolicyOverride::from_lookup(&|k| (k == GPU_POLICY_ENV).then(|| v.into())),
            PolicyOverride::Auto,
            "value: {v:?}"
        );
    }
    for v in ["always", "FORCE", " gpu "] {
        assert_eq!(
            PolicyOverride::from_lookup(&|k| (k == GPU_POLICY_ENV).then(|| v.into())),
            PolicyOverride::Always,
            "value: {v:?}"
        );
    }
    for v in ["never", "CPU", " off "] {
        assert_eq!(
            PolicyOverride::from_lookup(&|k| (k == GPU_POLICY_ENV).then(|| v.into())),
            PolicyOverride::Never,
            "value: {v:?}"
        );
    }
    assert_eq!(PolicyOverride::Auto.as_str(), "auto");
    assert_eq!(PolicyOverride::Always.as_str(), "always");
    assert_eq!(PolicyOverride::Never.as_str(), "never");
}

#[test]
fn policy_override_always_and_never_bypass_cost_model_and_backpressure() {
    let profile = GpuProfile::synthetic(1500.0, 12.0, 8.0, true);
    let tiny_busy_req = DispatchRequest {
        op: GpuOp::ResampleBilinear,
        dst_pixels: 1,
        upload_bytes: 0,
        readback_bytes: 4,
        batch_size: 1,
        in_flight: 100,
    };
    let huge_dem_req = DispatchRequest {
        op: GpuOp::Dem {
            alg: GpuDemAlg::Hillshade,
            mode: GpuColormapMode::Lanczos3,
        },
        dst_pixels: 2048 * 2048,
        upload_bytes: 0,
        readback_bytes: 2048 * 2048,
        batch_size: 1,
        in_flight: 0,
    };

    let mut always = DispatchPolicy::new(profile);
    always.override_mode = PolicyOverride::Always;
    let d_always = always.decide(&tiny_busy_req);
    assert!(d_always.use_gpu);
    assert_eq!(d_always.reason, DispatchReason::PolicyForcedGpu);

    let mut never = DispatchPolicy::new(profile);
    never.override_mode = PolicyOverride::Never;
    let d_never = never.decide(&huge_dem_req);
    assert!(!d_never.use_gpu);
    assert_eq!(d_never.reason, DispatchReason::PolicyForcedCpu);
}

#[test]
fn policy_decide_handles_zero_pixels_and_zero_batch_size() {
    let mut policy = DispatchPolicy::new(GpuProfile::synthetic(1000.0, 10.0, 10.0, false));
    policy.override_mode = PolicyOverride::Auto;

    let decision = policy.decide(&DispatchRequest {
        op: GpuOp::ResampleCubic,
        dst_pixels: 0,
        upload_bytes: 0,
        readback_bytes: 0,
        batch_size: 0,
        in_flight: 0,
    });
    assert!(!decision.use_gpu);
    assert_eq!(decision.reason, DispatchReason::CpuFasterOrBelowMargin);
    assert_eq!(decision.est_cpu_us, 0.0);
    assert!(decision.est_gpu_us.is_finite());
    assert!((decision.est_gpu_us - 1000.0).abs() < 1e-9);
}

#[test]
fn policy_batch_amortizes_dispatch_floor_and_flips_decision() {
    let mut policy = DispatchPolicy::new(GpuProfile::synthetic(1600.0, 12.0, 8.0, true));
    policy.override_mode = PolicyOverride::Auto;

    let single = policy.decide(&DispatchRequest {
        op: GpuOp::FusedColormapLanczos3,
        dst_pixels: 512 * 512,
        upload_bytes: 0,
        readback_bytes: 512 * 512,
        batch_size: 1,
        in_flight: 0,
    });
    assert!(!single.use_gpu);
    assert_eq!(single.reason, DispatchReason::CpuFasterOrBelowMargin);

    let batched = policy.decide(&DispatchRequest {
        op: GpuOp::FusedColormapLanczos3,
        dst_pixels: 512 * 512,
        upload_bytes: 0,
        readback_bytes: 512 * 512,
        batch_size: 16,
        in_flight: 0,
    });
    assert!(batched.use_gpu);
    assert_eq!(batched.reason, DispatchReason::GpuFasterByMargin);
    assert!(batched.est_gpu_us < single.est_gpu_us);
}

#[test]
fn policy_backpressure_and_safety_margin_boundaries() {
    let mut policy = DispatchPolicy::new(GpuProfile::synthetic(100.0, 10.0, 10.0, true));
    policy.override_mode = PolicyOverride::Auto;
    policy.max_in_flight = 3;

    let base_req = DispatchRequest {
        op: GpuOp::Dem {
            alg: GpuDemAlg::Hillshade,
            mode: GpuColormapMode::Lanczos3,
        },
        dst_pixels: 256 * 256,
        upload_bytes: 0,
        readback_bytes: 256 * 256,
        batch_size: 1,
        in_flight: 2,
    };
    let below_cap = policy.decide(&base_req);
    assert!(below_cap.use_gpu);
    assert_eq!(below_cap.reason, DispatchReason::GpuFasterByMargin);

    let at_cap = policy.decide(&DispatchRequest {
        in_flight: 3,
        ..base_req
    });
    assert!(!at_cap.use_gpu);
    assert_eq!(at_cap.reason, DispatchReason::QueueBackpressure);

    // Exact safety_margin boundary uses strict `<`, so equality stays on CPU.
    policy.safety_margin = below_cap.est_cpu_us / below_cap.est_gpu_us;
    let at_margin = policy.decide(&base_req);
    assert!(!at_margin.use_gpu);
    assert_eq!(at_margin.reason, DispatchReason::CpuFasterOrBelowMargin);

    policy.safety_margin *= 0.99;
    let under_margin = policy.decide(&base_req);
    assert!(under_margin.use_gpu);
    assert_eq!(under_margin.reason, DispatchReason::GpuFasterByMargin);
}

#[test]
fn policy_covers_all_gpu_ops_and_transfer_costs() {
    let mut policy = DispatchPolicy::new(GpuProfile::synthetic(500.0, 10.0, 5.0, false));
    policy.override_mode = PolicyOverride::Auto;

    let all_ops = [
        GpuOp::ResampleBilinear,
        GpuOp::ResampleCubic,
        GpuOp::ResampleLanczos3,
        GpuOp::FusedColormapBilinear,
        GpuOp::FusedColormapCubic,
        GpuOp::FusedColormapLanczos3,
        GpuOp::Expr(GpuColormapMode::Bilinear),
        GpuOp::Expr(GpuColormapMode::Cubic),
        GpuOp::Expr(GpuColormapMode::Lanczos3),
        GpuOp::Rgb(GpuColormapMode::Bilinear),
        GpuOp::Rgb(GpuColormapMode::Cubic),
        GpuOp::Rgb(GpuColormapMode::Lanczos3),
        GpuOp::SarRgb(GpuColormapMode::Cubic),
        GpuOp::Dem {
            alg: GpuDemAlg::Hillshade,
            mode: GpuColormapMode::Cubic,
        },
        GpuOp::Dem {
            alg: GpuDemAlg::MultidirectionalHillshade,
            mode: GpuColormapMode::Cubic,
        },
        GpuOp::Dem {
            alg: GpuDemAlg::ShadedRelief {
                horizon_lighting: false,
            },
            mode: GpuColormapMode::Cubic,
        },
        GpuOp::Dem {
            alg: GpuDemAlg::ShadedRelief {
                horizon_lighting: true,
            },
            mode: GpuColormapMode::Cubic,
        },
        GpuOp::Dem {
            alg: GpuDemAlg::Slope,
            mode: GpuColormapMode::Lanczos3,
        },
        GpuOp::Dem {
            alg: GpuDemAlg::Aspect,
            mode: GpuColormapMode::Cubic,
        },
        GpuOp::Dem {
            alg: GpuDemAlg::Curvature,
            mode: GpuColormapMode::Cubic,
        },
        GpuOp::Dem {
            alg: GpuDemAlg::Tri,
            mode: GpuColormapMode::Cubic,
        },
        GpuOp::Dem {
            alg: GpuDemAlg::Roughness,
            mode: GpuColormapMode::Cubic,
        },
        GpuOp::Dem {
            alg: GpuDemAlg::Tpi { wide_radius: false },
            mode: GpuColormapMode::Cubic,
        },
        GpuOp::Dem {
            alg: GpuDemAlg::Tpi { wide_radius: true },
            mode: GpuColormapMode::Cubic,
        },
        GpuOp::Dem {
            alg: GpuDemAlg::Svf,
            mode: GpuColormapMode::Cubic,
        },
        GpuOp::Dem {
            alg: GpuDemAlg::Openness,
            mode: GpuColormapMode::Cubic,
        },
        GpuOp::Dem {
            alg: GpuDemAlg::Shadows,
            mode: GpuColormapMode::Cubic,
        },
        GpuOp::Dem {
            alg: GpuDemAlg::Contours,
            mode: GpuColormapMode::Cubic,
        },
        GpuOp::Dem {
            alg: GpuDemAlg::Terrarium,
            mode: GpuColormapMode::Cubic,
        },
        GpuOp::Dem {
            alg: GpuDemAlg::TerrainRgb,
            mode: GpuColormapMode::Lanczos3,
        },
        GpuOp::SpeckleWindowed,
        GpuOp::Pansharpen,
        GpuOp::TemporalWelford,
        GpuOp::MosaicSimple,
        GpuOp::MosaicOrder,
        GpuOp::MosaicOrderHeavy,
        GpuOp::Stats,
        GpuOp::WeightedStats,
        GpuOp::Jpeg,
    ];

    for op in all_ops {
        let base = DispatchRequest {
            op,
            dst_pixels: 512 * 512,
            upload_bytes: 0,
            readback_bytes: 0,
            batch_size: 1,
            in_flight: 0,
        };
        let warm = policy.decide(&base);
        let with_transfer = policy.decide(&DispatchRequest {
            upload_bytes: 1_000_000,
            readback_bytes: 500_000,
            ..base
        });
        assert!(warm.est_cpu_us.is_finite() && warm.est_cpu_us > 0.0);
        assert!(warm.est_gpu_us.is_finite() && warm.est_gpu_us > 0.0);
        // 1 MB / 10 GB/s = 100 us upload; 0.5 MB / 5 GB/s = 100 us readback -> +200 us.
        assert!(
            ((with_transfer.est_gpu_us - warm.est_gpu_us) - 200.0).abs() < 1e-6,
            "unexpected transfer delta for {op:?}"
        );
    }
}

#[test]
fn policy_deterministic_cutoffs_for_stats_weighted_stats_and_jpeg() {
    let rows = [
        (GpuOp::Stats, 512 * 1024, 512 * 512),
        (GpuOp::WeightedStats, 512 * 512, 256 * 256),
        (GpuOp::Jpeg, 1024 * 1024, 512 * 512),
    ];
    for unified in [true, false] {
        let mut policy = DispatchPolicy::new(GpuProfile::synthetic(999_999.0, 0.5, 0.5, unified));
        policy.override_mode = PolicyOverride::Auto;

        for (op, unified_min, discrete_min) in rows {
            let min_px = if unified { unified_min } else { discrete_min };
            let base = DispatchRequest {
                op,
                dst_pixels: min_px - 1,
                upload_bytes: 0,
                readback_bytes: 0,
                batch_size: 1,
                in_flight: 100, // busy queue must not change deterministic decision
            };
            let below = policy.decide(&base);
            assert!(!below.use_gpu, "{op:?} unified={unified}");
            assert_eq!(below.reason, DispatchReason::BelowSizeThreshold);

            let at = policy.decide(&DispatchRequest {
                dst_pixels: min_px,
                ..base
            });
            assert!(at.use_gpu, "{op:?} unified={unified}");
            assert_eq!(at.reason, DispatchReason::SizeThresholdMet);
        }
    }
}

#[test]
fn duration_us_converts_subsecond_and_multi_second_durations() {
    assert_eq!(duration_us(Duration::ZERO), 0.0);
    assert!((duration_us(Duration::from_micros(250)) - 250.0).abs() < 1e-9);
    assert!((duration_us(Duration::from_millis(1500)) - 1_500_000.0).abs() < 1e-6);
}

#[test]
fn calibration_respects_deadline_and_sticky_health() {
    let Some(ctx) = crate::context::test_gpu_context("calibration") else {
        return;
    };
    assert!(
        matches!(GpuProfile::calibrate_until(&ctx, Instant::now(), |_, _| panic!("reached readback after deadline")), Err(GpuError::DeviceError(e)) if e.contains("timed out"))
    );
    let failed =
        GpuProfile::calibrate_until(&ctx, Instant::now() + Duration::from_secs(5), |_, _| {
            Err(GpuError::BufferMap("readback failed".into()))
        });
    assert!(matches!(failed, Err(GpuError::BufferMap(e)) if e == "readback failed"));
    let profile = GpuProfile::try_calibrate(&ctx).unwrap();
    assert!(profile.readback_gb_s > 0.0 && profile.upload_gb_s > 0.0);
    ctx.mark_unhealthy("lost before calibration");
    assert!(
        matches!(DispatchPolicy::try_calibrate(&ctx), Err(GpuError::DeviceLost(e)) if e.contains("lost before calibration"))
    );
    let fallback: GpuProfile = GpuProfile::calibrate(&ctx);
    assert_eq!(fallback.upload_gb_s, 1.0);
    assert_eq!(fallback.readback_gb_s, 0.5);
    assert_eq!(fallback.unified_memory, ctx.info.unified_memory);
    let policy: DispatchPolicy = crate::GpuDispatchPolicy::calibrate(&ctx);
    assert_eq!(policy.override_mode, PolicyOverride::Never);
    assert_eq!(policy.profile.readback_gb_s, fallback.readback_gb_s);
}
