//! Shared numerical controls for #3023 and #3026. Always run the CPU
//! controls, even on hosts that cannot initialize the live WGSL backend.
use super::super::test_support::*;
use super::super::*;
use cogzilla_kernel::pixel_selection::{Fold, Selection};
use cogzilla_kernel::{DemPlaneGrid, PansharpenMethod, PansharpenParams};
use cogzilla_raster::TemporalOp;

#[derive(Clone, Copy, Debug)]
enum ComparisonPolicy {
    Exact,
    Float { abs: f32, rel: f32, max_ulp: u32 },
    CircularDegrees { abs: f32 },
}

impl ComparisonPolicy {
    fn matches(self, actual: f32, expected: f32) -> bool {
        if actual.to_bits() == expected.to_bits() || (actual.is_nan() && expected.is_nan()) {
            return true;
        }
        if !actual.is_finite() || !expected.is_finite() {
            return false;
        }
        let delta = (actual - expected).abs();
        match self {
            Self::Exact => false,
            Self::Float { abs, rel, max_ulp } => {
                delta <= abs.max(rel * expected.abs())
                    || (expected.is_sign_negative() == actual.is_sign_negative()
                        && actual.to_bits().abs_diff(expected.to_bits()) <= max_ulp)
            }
            Self::CircularDegrees { abs } => {
                let d = delta % 360.;
                d.min(360. - d) <= abs
            }
        }
    }
}

struct ConformanceCase<'a> {
    name: &'a str,
    policy: ComparisonPolicy,
    cpu: Vec<f32>,
}

impl ConformanceCase<'_> {
    fn check(&self, gpu: Option<&GpuBackend>, run: impl FnOnce(&GpuBackend) -> Vec<f32>) {
        assert!(!self.cpu.is_empty());
        let Some(gpu) = gpu else { return };
        let actual = run(gpu);
        assert_eq!(actual.len(), self.cpu.len(), "{}", self.name);
        for (lane, (&a, &e)) in actual.iter().zip(&self.cpu).enumerate() {
            assert!(
                self.policy.matches(a, e),
                "{} lane {lane}: GPU {a:?}, CPU {e:?}, {:?}",
                self.name,
                self.policy
            );
        }
    }
}

const FLOAT: ComparisonPolicy = ComparisonPolicy::Float {
    abs: 1e-6,
    rel: 5e-6,
    max_ulp: 4,
};

fn expressions(gpu: Option<&GpuBackend>) {
    // Fill more than one workgroup. Adjacent lanes include invalid and
    // opposite-sign values, and the final workgroup is only partially full.
    let inputs = [
        -0.,
        0.,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        43.,
        44.,
        45.,
        -44.,
        -45.,
        89.,
        -89.,
        90.,
        -90.,
        10.,
        -10.,
        1.,
    ];
    let values: Vec<_> = inputs.into_iter().cycle().take(17 * 17).collect();
    let band = make_f32_band(17, 17, &values);
    let blocks = [Some(&band)];
    let source = BandSource::new(17, 17, 17, 17, 0, 0, 1, 1, &blocks);
    let axis: Vec<_> = (0..17).map(|x| x as f32).collect();
    let coords = separable(&axis, &axis);
    for name in ["b1", "tanh(b1)", "sinh(b1)", "cosh(b1)"] {
        let prog = ExprProgram::compile(name).unwrap();
        let cpu: Vec<_> = values.iter().map(|&v| prog.eval(&[v])).collect();
        match name {
            "tanh(b1)" => assert_eq!(&cpu[5..10], &[1., 1., 1., -1., -1.]),
            "sinh(b1)" | "cosh(b1)" => assert!(FLOAT.matches(cpu[10], 2.244_806_4e38)),
            _ => assert_eq!(cpu[0].to_bits(), (-0.0f32).to_bits()),
        }
        let policy = if name == "b1" {
            ComparisonPolicy::Exact
        } else {
            FLOAT
        };
        ConformanceCase { name, policy, cpu }.check(gpu, |gpu| {
            let raw = gpu
                .render_bbox(
                    coords,
                    &GpuBboxBands::Expr {
                        cache_key: None,
                        srcs: std::slice::from_ref(&source),
                        prog: &prog,
                    },
                    &f32_out(ResampleMode::Nearest),
                )
                .expect("expression must dispatch");
            let output = decode_f32_le(&raw);
            if name == "tanh(b1)" {
                assert_eq!(&output[5..10], &[1., 1., 1., -1., -1.]);
            }
            output
        });
    }
}

fn terrain(gpu: Option<&GpuBackend>) {
    for (w, h) in [(1, 1), (1, 2), (2, 1), (29, 1), (3, 3)] {
        let values = if w == 3 {
            vec![1., 0., 1., 2., 1., 0., 1., -0., 1.]
        } else {
            [150., 19.].into_iter().cycle().take(w * h).collect()
        };
        let band = make_f32_band(w as u32, h as u32, &values);
        let blocks = [Some(&band)];
        let src = BandSource::new(
            band.width,
            band.height,
            band.width,
            band.height,
            0,
            0,
            1,
            1,
            &blocks,
        );
        let u: Vec<_> = (0..w).map(|x| x as f32).collect();
        let v: Vec<_> = (0..h).map(|x| x as f32).collect();
        for alg in [
            DemAlgorithm::Tpi {
                radius: 1,
                radius_m: None,
                normalize: false,
            },
            DemAlgorithm::Tri { normalize: false },
            DemAlgorithm::Aspect,
        ] {
            let cpu = cogzilla_kernel::eval_dem_scalar_plane(
                &values,
                DemPlaneGrid {
                    w,
                    h,
                    halo: 0,
                    dx_m: 1.,
                    dy_m: 1.,
                },
                alg,
            );
            let policy = match alg {
                DemAlgorithm::Aspect => {
                    if w == 3 {
                        assert_eq!(cpu[4], 90.);
                    }
                    ComparisonPolicy::CircularDegrees { abs: 0.002 }
                }
                DemAlgorithm::Tpi { .. } => {
                    if w * h == 2 {
                        assert_eq!(cpu, [131., -131.]);
                    }
                    FLOAT
                }
                _ => {
                    if w * h == 2 {
                        assert!(FLOAT.matches(cpu[0], 370.52396));
                    }
                    FLOAT
                }
            };
            ConformanceCase {
                name: &format!("{alg:?} {w}x{h}"),
                policy,
                cpu,
            }
            .check(gpu, |gpu| {
                decode_f32_le(
                    &gpu.render_bbox(
                        separable(&u, &v),
                        &dem_bands(None, &src, DemTileParams::isotropic(alg, 1.)),
                        &f32_out(ResampleMode::Nearest),
                    )
                    .expect("DEM must dispatch"),
                )
            });
        }
    }
}

fn sampling(gpu: Option<&GpuBackend>) {
    let sample = |n, values: &[f32], mode, u: &[f32], v: &[f32]| {
        let band = make_f32_band(n, n, values);
        let blocks = [Some(&band)];
        let src = BandSource::new(n, n, n, n, 0, 0, 1, 1, &blocks);
        let coords = separable(u, v);
        let (sx, sy) = coords.scale();
        let mut cpu = Vec::new();
        for &y in v {
            for &x in u {
                cpu.push(cogzilla_kernel::sample_general_scaled(
                    &src, x, y, sx, sy, mode,
                ));
            }
        }
        let policy = if n == 4 {
            assert_eq!(cpu, [56.25; 4]);
            ComparisonPolicy::Exact
        } else {
            let tent = cogzilla_kernel::sample_general_scaled(
                &src,
                u[0],
                v[0],
                sx,
                sy,
                ResampleMode::Bilinear,
            );
            assert!(
                (cpu[0] - tent).abs() > 0.01,
                "edge must exercise the signed kernel"
            );
            ComparisonPolicy::Float {
                abs: 0.001,
                rel: 1e-5,
                max_ulp: 8,
            }
        };
        ConformanceCase {
            name: &format!("{mode:?} {sx}x{sy}"),
            policy,
            cpu,
        }
        .check(gpu, |gpu| {
            decode_f32_le(
                &gpu.render_bbox(coords, &single_band(None, &src), &f32_out(mode))
                    .expect("sampling must dispatch"),
            )
        });
    };
    let mut ring = [0., 0., 100., 0.].repeat(4);
    sample(4, &ring, ResampleMode::Cubic, &[1.5], &[0., 1., 1.5, 3.]);
    ring[0] = f32::NAN;
    sample(4, &ring, ResampleMode::Cubic, &[1.5], &[1.; 4]);
    let values: Vec<_> = (0..17 * 17).map(|i| ((i * 19) % 101) as f32).collect();
    for mode in [ResampleMode::Cubic, ResampleMode::Lanczos] {
        for scale in [3.48, 3.62] {
            sample(17, &values, mode, &[8.], &[-0.5, scale - 0.5]);
            sample(17, &values, mode, &[16.5, 16.5 - scale], &[8.]);
        }
    }
}

/// Fixed kernels at raster edges and exact half weights, and widened kernels over every 3x3 nodata
/// mask (#3279).
fn nodata_ties(gpu: Option<&GpuBackend>) {
    let check = |n: u32, values: &[f32], mode, u: &[f32], v: &[f32]| {
        let band = make_f32_band(n, n, values);
        let blocks = [Some(&band)];
        let src = BandSource::new(n, n, n, n, 0, 0, 1, 1, &blocks);
        let coords = separable(u, v);
        let (sx, sy) = coords.scale();
        let cpu = cogzilla_kernel::WidenedSampler::with_grid(mode, sx, sy, u.to_vec(), v.to_vec())
            .and_then(|sampler| sampler.grid_plane(&src))
            .unwrap()
            .to_vec();
        ConformanceCase {
            name: &format!("{mode:?} {values:?}"),
            policy: ComparisonPolicy::Float {
                abs: 0.001,
                rel: 1e-5,
                max_ulp: 8,
            },
            cpu: cpu.clone(),
        }
        .check(gpu, |gpu| {
            decode_f32_le(
                &gpu.render_bbox(coords, &single_band(None, &src), &f32_out(mode))
                    .expect("sampling must dispatch"),
            )
        });
        cpu
    };
    let edge = check(
        2,
        &[10., 210.].repeat(2),
        ResampleMode::Cubic,
        &[0.25, 0.75],
        &[0., 1.],
    );
    assert_eq!(edge[0], 60.);
    let nan = f32::NAN;
    let half = check(
        6,
        &[nan, nan, nan, 50., 150., 50.].repeat(6),
        ResampleMode::Lanczos,
        &[2.5, 3.5],
        &[2., 3.],
    );
    assert!((half[0] - 22.826_087).abs() < 1e-3);
    for bits in 1..512u32 {
        let values: Vec<_> = (0..9)
            .map(|i| if bits >> i & 1 == 1 { 100. } else { nan })
            .collect();
        for mode in [
            ResampleMode::Bilinear,
            ResampleMode::Cubic,
            ResampleMode::Lanczos,
        ] {
            check(3, &values, mode, &[0.5, 1.7], &[0.5, 1.7]);
        }
    }
}

fn filters(gpu: Option<&GpuBackend>) {
    let coords = separable(&[0.], &[0.]);
    let bands = [1e-7, 0., 0., 1.].map(|v| make_f32_band(1, 1, &[v]));
    let blocks = bands.each_ref().map(|b| [Some(b)]);
    let srcs = blocks
        .each_ref()
        .map(|b| BandSource::new(1, 1, 1, 1, 0, 0, 1, 1, b));
    for method in [PansharpenMethod::Brovey, PansharpenMethod::Weighted] {
        let params = PansharpenParams {
            method,
            ..Default::default()
        };
        let cpu = cogzilla_kernel::pansharpen_pixel(1e-7, 0., 0., None, 1., &params);
        assert_eq!(cpu, [3., 0., 0.]);
        ConformanceCase {
            name: method.as_str(),
            policy: FLOAT,
            cpu: cpu.to_vec(),
        }
        .check(gpu, |gpu| {
            decode_f32_le(
                &gpu.render_pansharpen(&PansharpenDualRequest {
                    ms_cache_key: None,
                    ms_coords: coords,
                    ms_srcs: &srcs[..3],
                    pan_cog_id: 0,
                    pan_ifd_idx: 0,
                    pan_decode_mask: DecodeMask::Apply,
                    pan_band0: 0,
                    pan_coords: coords,
                    pan_src: &srcs[3],
                    params: &params,
                    ms_resample: ResampleMode::Nearest,
                    pan_resample: ResampleMode::Nearest,
                    rescale_min: [0.; 3],
                    rescale_max: [4.; 3],
                    format: OutputFormat::RawF32,
                    color_formula: None,
                    return_mask: true,
                })
                .expect("pansharpen must dispatch"),
            )
        });
    }
    let algorithm = SpeckleAlgorithm::GammaMap {
        window: 3,
        looks: 1.,
        to_db: false,
    };
    for plane in [[0., 0., 1.], [0.001, 0., 1.]] {
        let cpu = cogzilla_kernel::speckle_filter_unpadded(&plane, 3, 1, algorithm);
        if plane[0] == 0. {
            assert_eq!(cpu[1], 0.);
        } else {
            assert!(cpu[1] > 0.3);
        }
        ConformanceCase {
            name: "Gamma-MAP",
            policy: FLOAT,
            cpu,
        }
        .check(gpu, |gpu| {
            let band = make_f32_band(3, 1, &plane);
            let blocks = [Some(&band)];
            let src = BandSource::new(3, 1, 3, 1, 0, 0, 1, 1, &blocks);
            decode_f32_le(
                &gpu.render_bbox(
                    separable(&[0., 1., 2.], &[0.]),
                    &GpuBboxBands::Speckle {
                        cache_key: None,
                        srcs: &[src],
                        algorithm,
                        post: None,
                    },
                    &f32_out(ResampleMode::Nearest),
                )
                .expect("speckle must dispatch"),
            )
        });
    }
}

fn weights(covs: &[f32]) -> WeightedZonalConfig<'_> {
    WeightedZonalConfig {
        covs,
        win_w: covs.len(),
        row_areas: &[1.],
        area_weighted: true,
        cov_eps: 0.,
        pixel_set_eps: 0.,
        num_bins: 2,
        hist_range: None,
        percentiles: &[],
    }
}

#[cfg(feature = "zarr")]
fn temporal_window(
    op: TemporalOp,
    values: &[f32],
    time: impl Fn(usize) -> f64,
    gpu: Option<&dyn cogzilla_zarr::TemporalCubeGpu>,
) -> f32 {
    use cogzilla_zarr::{MemoryStore, PixelWindow, TemporalSlice, TemporalWindowRequest};
    let shape = [values.len(), 1, 1];
    let meta = super::advanced_parity::temporal_meta(shape, shape);
    let dims = cogzilla_zarr::arrange_dims(&meta).unwrap();
    let mut store = MemoryStore::new();
    store.insert(
        "temp/c/0/0/0",
        values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    let slices: Vec<_> = (0..values.len())
        .map(|i| TemporalSlice {
            slice_idx: i,
            t_val: time(i),
            duration_days: 1.,
            is_last: i + 1 == values.len(),
        })
        .collect();
    let req = TemporalWindowRequest::new(
        "temp",
        &meta,
        &dims,
        op,
        &slices,
        PixelWindow::new(0..1, 0..1).unwrap(),
    );
    let result = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(req.read_temporal_window_with_gpu(&store, gpu))
        .unwrap();
    let refs = result.block_refs();
    crate::zarr::window_blocks_as_band_source(&result, &refs).sample_checked(0, 0)
}

// Exercise the real reader's CPU routing even on a host without an adapter.
// If the semantic gate is skipped, this request would produce a zero time span.
#[cfg(feature = "zarr")]
#[test]
fn temporal_decline_precedes_narrowing() {
    use cogzilla_zarr::{TemporalCubeGpu, TemporalGpuSession, TemporalSlice};
    use std::sync::atomic::{AtomicBool, Ordering};

    struct Probe(AtomicBool);
    impl TemporalCubeGpu for Probe {
        fn supports_slices(&self, op: TemporalOp, slices: &[TemporalSlice]) -> bool {
            let decision = GpuEligibility::temporal(op, slices);
            assert_eq!(
                decision,
                GpuEligibility::Fallback(GpuFallbackReason::PrecisionDomainExceeded)
            );
            self.0.store(true, Ordering::Relaxed);
            decision == GpuEligibility::Eligible
        }

        fn should_use_gpu(&self, _: TemporalOp, _: usize, _: usize, _: usize, _: usize) -> bool {
            panic!("ineligible request reached cost policy")
        }

        fn start_session(&self, _: usize) -> Result<Box<dyn TemporalGpuSession>, String> {
            panic!("ineligible request allocated a GPU session")
        }
    }

    let probe = Probe(AtomicBool::new(false));
    let slope = temporal_window(
        TemporalOp::TrendSlope,
        &[1., 2.],
        |i| 1000. + (i as f64) * 2f64.powi(-16),
        Some(&probe),
    );
    assert!(probe.0.load(Ordering::Relaxed));
    assert_eq!(slope, 65536.);
}

fn reductions(gpu: Option<&GpuBackend>) {
    let large = 2f32.powi(65);
    for (pair, method, expected) in [
        ([8_388_608., 8_388_609.], Selection::Iqr, 0.5),
        ([0., large], Selection::Stdev, large / 2.),
    ] {
        let mut fold = Fold::<f32>::try_new(method, 1, 1, None).unwrap();
        for v in pair {
            fold.add_f32_slice(&[v], false);
        }
        let cpu = fold.finish().unwrap().values;
        assert_eq!(cpu, [expected]);
        ConformanceCase {
            name: "mosaic",
            policy: FLOAT,
            cpu,
        }
        .check(gpu, |gpu| {
            gpu.try_composite_mosaic(&MosaicCompositeRequest {
                width: 1,
                height: 1,
                input: MosaicCompositeInput::Single(&[&pair[..1], &pair[1..]]),
                method,
                output: MosaicCompositeOutput::F32,
            })
            .and_then(MosaicCompositeResult::into_f32)
            .expect("mosaic must dispatch")
        });
        let cfg = weights(&[1., 1.]);
        #[cfg(feature = "polygon-stats")]
        let std = cogzilla_zonal::compute_weighted_step_band_stats(
            &pair.map(f64::from),
            cfg.covs,
            "b1",
            &Default::default(),
        )
        .std
        .unwrap() as f32;
        #[cfg(not(feature = "polygon-stats"))]
        let std = (pair[1] - pair[0]) * 0.5;
        assert_eq!(std, expected);
        ConformanceCase {
            name: "weighted std",
            policy: FLOAT,
            cpu: vec![std],
        }
        .check(gpu, |gpu| {
            vec![
                gpu.try_reduce_weighted_zonal_stats(&[&pair], &cfg)
                    .expect("weighted stats must dispatch")[0]
                    .std as f32,
            ]
        });
    }
    for (op, values, expected) in [
        (TemporalOp::TrendSlope, &[0., 67_108_864., 1.][..], 0.5),
        (TemporalOp::Std, &[0., large][..], large / 2.),
        (TemporalOp::Zscore, &[0., large][..], 1.),
    ] {
        let n = values.len();
        let times: Vec<_> = (0..n).map(|i| i as f32).collect();
        let last: Vec<_> = (0..n).map(|i| i + 1 == n).collect();
        #[cfg(feature = "zarr")]
        let cpu = temporal_window(op, values, |i| i as f64, None);
        #[cfg(not(feature = "zarr"))]
        let cpu = expected;
        assert_eq!(cpu, expected);
        ConformanceCase {
            name: op.as_str(),
            policy: FLOAT,
            cpu: vec![cpu],
        }
        .check(gpu, |gpu| {
            let mut reducer = gpu.temporal.lock().unwrap();
            let mut run = |batch_size| {
                let mut grid = reducer.create_grid(1).unwrap();
                for (index, chunk) in values.chunks(batch_size).enumerate() {
                    let start = index * batch_size;
                    let end = start + chunk.len();
                    reducer
                        .push_grid_batch(
                            &grid,
                            cogzilla_gpu::TemporalSlotBatch {
                                state_base: 0,
                                state_row_stride: 1,
                                width: 1,
                                height: 1,
                                slices_f32: chunk,
                                t_vals: &times[start..end],
                                is_last: &last[start..end],
                                merge: index > 0,
                            },
                        )
                        .unwrap();
                }
                reducer.finish_grid_buf(&mut grid, op, 1).unwrap()
            };
            // The second batch raises the per-pixel scale after the
            // first unscaled sample has already entered the grid.
            if op != TemporalOp::TrendSlope {
                assert!(FLOAT.matches(run(1)[0], expected));
            }
            run(n)
        });
    }
}

fn run_matrix(gpu: Option<&GpuBackend>) {
    expressions(gpu);
    terrain(gpu);
    sampling(gpu);
    nodata_ties(gpu);
    filters(gpu);
    reductions(gpu);
}

#[test]
fn cpu_conformance_controls() {
    assert!(!FLOAT.matches(1., f32::INFINITY));
    assert!(!FLOAT.matches(f32::NEG_INFINITY, f32::INFINITY));
    assert!(!ComparisonPolicy::Exact.matches(-0., 0.));
    run_matrix(None);
}

#[test]
fn live_gpu_conformance() {
    let require_gpu = std::env::var("COGZILLA_REQUIRE_GPU_CONFORMANCE")
        .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    let Some(gpu) = GpuBackend::try_init_always(16 * 1024 * 1024) else {
        assert!(
            !require_gpu,
            "COGZILLA_REQUIRE_GPU_CONFORMANCE=1 set, but no GPU adapter initialized (#3307)"
        );
        return;
    };
    eprintln!("conformance adapter {:?}", gpu.ctx.info);
    run_matrix(Some(&gpu));
    assert!(gpu.is_healthy());
}

#[test]
fn float64_terrain_declines_before_gpu_upload() {
    let mut band = make_f32_band(2, 1, &[372.85, -0.05]);
    band.data = cogzilla_raster::BandData::F64(Box::new([372.85, -0.05]));
    let blocks = [Some(&band)];
    let src = BandSource::new(2, 1, 2, 1, 0, 0, 1, 1, &blocks);
    for alg in [
        DemAlgorithm::TerrainRgb {
            nodata_height: None,
        },
        DemAlgorithm::Terrarium {
            nodata_height: None,
        },
    ] {
        let op = GpuOp::dem(alg, GpuColormapMode::Nearest);
        assert_eq!(
            GpuEligibility::sources(std::slice::from_ref(&src), op),
            GpuEligibility::Fallback(GpuFallbackReason::PrecisionDomainExceeded)
        );
    }
}

#[test]
fn semantic_boundaries() {
    use GpuEligibility::{Eligible, Fallback};
    use GpuFallbackReason::*;
    assert_eq!(
        GpuEligibility::terrain(DemAlgorithm::Aspect, 1., 0.),
        Fallback(UnsupportedSpec)
    );
    let bad_weights = PansharpenParams {
        weights: [f32::INFINITY; 4],
        ..Default::default()
    };
    assert_eq!(
        GpuEligibility::pansharpen(&bad_weights),
        Fallback(UnsupportedSpec)
    );
    let trig = ExprProgram::compile("sin(b1)").unwrap();
    assert!(FLOAT.matches(trig.eval(&[1e7]), 0.4205478));
    let instrs = GpuEligibility::expr(&trig).unwrap();
    assert_eq!(
        GpuEligibility::weighted_expression(&instrs, &[&[1e7]]),
        Fallback(PrecisionDomainExceeded)
    );
    assert_eq!(GpuEligibility::stats(&[f32::NAN, -0., 1.]), Eligible);
    assert_eq!(
        GpuEligibility::stats(&[0., 2f32.powi(65)]),
        Fallback(DynamicRangeRisk)
    );
    assert_eq!(
        GpuEligibility::stats(&[f32::from_bits(1)]),
        Fallback(DynamicRangeRisk)
    );
    assert_eq!(
        GpuEligibility::weighted(&[&[0., 2f32.powi(65)]], &weights(&[1., 1.])),
        Eligible
    );
    assert_eq!(
        GpuEligibility::weighted(&[&[1.]], &weights(&[f32::NAN])),
        Fallback(UnsupportedSpec)
    );
    let mut cfg = weights(&[1.]);
    cfg.row_areas = &[f32::MAX];
    assert_eq!(
        GpuEligibility::weighted(&[&[1.]], &cfg),
        Fallback(DynamicRangeRisk)
    );
    let plane = [1e38];
    let bands = [vec![&plane[..], &plane[..]]];
    let input = MosaicCompositeInput::Bands(&bands);
    assert_eq!(
        GpuEligibility::mosaic(cogzilla_gpu::GpuPixelSelection::Mean, &input),
        Eligible
    );
    assert_eq!(
        GpuEligibility::mosaic(cogzilla_gpu::GpuPixelSelection::Medoid, &input),
        Fallback(DynamicRangeRisk)
    );

    #[cfg(feature = "zarr")]
    for (t_val, expected) in [
        (1., Eligible),
        (1000. + 2f64.powi(-16), Fallback(PrecisionDomainExceeded)),
        (f64::NAN, Fallback(DynamicRangeRisk)),
        (f64::INFINITY, Fallback(DynamicRangeRisk)),
        (1e30, Fallback(DynamicRangeRisk)),
    ] {
        let slice = cogzilla_zarr::TemporalSlice {
            slice_idx: 0,
            t_val,
            duration_days: 1.,
            is_last: true,
        };
        assert_eq!(
            GpuEligibility::temporal(TemporalOp::TrendSlope, &[slice]),
            expected
        );
    }
}

#[test]
fn semantic_fallback_preserves_health() {
    let Some(gpu) = GpuBackend::try_init_test_exclusive(16 * 1024 * 1024) else {
        return;
    };
    let before = gpu.fallback_snapshot();
    let band = make_f32_band(1, 1, &[1e7]);
    let blocks = [Some(&band)];
    let src = BandSource::new(1, 1, 1, 1, 0, 0, 1, 1, &blocks);
    let coords = separable(&[0.], &[0.]);
    let prog = ExprProgram::compile("sin(b1)").unwrap();
    let result = gpu.render_bbox(
        coords,
        &GpuBboxBands::Expr {
            cache_key: None,
            srcs: std::slice::from_ref(&src),
            prog: &prog,
        },
        &f32_out(ResampleMode::Nearest),
    );
    assert!(result.is_none());
    assert!(FLOAT.matches(prog.eval(&[src.sample_checked(0, 0)]), 0.4205478));
    assert!(
        gpu.render_bbox(
            coords,
            &single_band(None, &src),
            &f32_out(ResampleMode::Average),
        )
        .is_none()
    );
    assert!(
        gpu.try_reduce_f32_stats(&[0., f32::MAX], None, 2, None, &[])
            .is_none()
    );
    assert!(
        gpu.try_reduce_weighted_zonal_stats(&[&[1.]], &weights(&[f32::NAN]))
            .is_none()
    );

    let after = gpu.fallback_snapshot();
    let mut expected = before.fallbacks;
    for reason in [
        GpuFallbackReason::PrecisionDomainExceeded,
        GpuFallbackReason::UnsupportedResample,
        GpuFallbackReason::DynamicRangeRisk,
        GpuFallbackReason::UnsupportedSpec,
    ] {
        expected[reason.index()] += 1;
    }
    assert_eq!(after.fallbacks, expected);
    assert_eq!(before.policy_declines, after.policy_declines);
    assert_eq!(gpu.in_flight(), 0);
    assert_eq!(gpu.ctx.last_error(), None);
    let next = gpu
        .render_bbox(
            coords,
            &single_band(None, &src),
            &f32_out(ResampleMode::Nearest),
        )
        .expect("next eligible request must execute on the same device");
    assert_eq!(decode_f32_le(&next), [1e7]);
    assert!(gpu.is_healthy());

    // Under Auto policy, tiny inputs would normally be declined by cost policy,
    // yet semantic ineligibility must fire first without bumping policy_declines.
    let subnormal_const = ExprProgram::compile("b1 + 1e-40").unwrap();
    assert_eq!(
        GpuEligibility::expr_constants(&subnormal_const),
        GpuEligibility::Fallback(GpuFallbackReason::DynamicRangeRisk)
    );
    let Some(auto_gpu) = GpuBackend::try_init_test_fresh(16 * 1024 * 1024) else {
        return;
    };
    let mut auto_gpu = Arc::try_unwrap(auto_gpu).expect("fresh backend is unshared");
    auto_gpu.policy.override_mode = PolicyOverride::Auto;
    let auto_before = auto_gpu.fallback_snapshot();
    assert!(
        auto_gpu
            .try_reduce_f32_stats(&[0., f32::MAX], None, 2, None, &[])
            .is_none()
    );
    assert!(
        auto_gpu
            .try_reduce_weighted_zonal_stats(&[&[1.]], &weights(&[f32::NAN]))
            .is_none()
    );
    let auto_after = auto_gpu.fallback_snapshot();
    assert_eq!(
        auto_after.fallbacks[GpuFallbackReason::DynamicRangeRisk.index()],
        auto_before.fallbacks[GpuFallbackReason::DynamicRangeRisk.index()] + 1
    );
    assert_eq!(
        auto_after.fallbacks[GpuFallbackReason::UnsupportedSpec.index()],
        auto_before.fallbacks[GpuFallbackReason::UnsupportedSpec.index()] + 1
    );
    assert_eq!(auto_after.policy_declines, auto_before.policy_declines);
    assert!(auto_gpu.is_healthy());
}

#[test]
fn rgb_luma_gpu_parity() {
    use cogzilla_raster::SampleType;
    let gpu = GpuBackend::try_init_always(16 * 1024 * 1024);
    if let Some(gpu) = &gpu {
        eprintln!("luma adapter {:?}", gpu.ctx.info);
    } else {
        eprintln!("No adapter, checking luma translation only");
    }
    for (name, dtype, rgb, expected) in [
        ("grayscale", SampleType::Uint16, [28595.; 3], 28595.),
        ("grayscale", SampleType::Int16, [-101., -200., -50.], -153.),
        ("bitonal", SampleType::Uint8, [15., 179., 153.], 0.),
    ] {
        let expr =
            crate::algorithm_math::band_math(name, &[1, 2, 3], Some(dtype), None, 127.).unwrap();
        let prog = ExprProgram::compile(&expr).unwrap();
        GpuBackend::compile_expr_to_gpu(&prog).unwrap();
        let cpu = prog.eval(&rgb);
        assert_eq!(cpu, expected);
        ConformanceCase {
            name,
            policy: ComparisonPolicy::Exact,
            cpu: vec![cpu; 256],
        }
        .check(gpu.as_deref(), |gpu| {
            let bands = rgb.map(|v| make_f32_band(16, 16, &[v; 256]));
            let blocks = bands.each_ref().map(|b| [Some(b)]);
            let sources = blocks
                .each_ref()
                .map(|block| BandSource::new(16, 16, 16, 16, 0, 0, 1, 1, block));
            let axis: Vec<_> = (0..16).map(|v| v as f32).collect();
            let coords = separable(&axis, &axis);
            let raw = gpu
                .render_bbox(
                    coords,
                    &GpuBboxBands::Expr {
                        cache_key: None,
                        srcs: &sources,
                        prog: &prog,
                    },
                    &f32_out(ResampleMode::Nearest),
                )
                .expect("luma must dispatch");
            decode_f32_le(&raw)
        });
    }
}
