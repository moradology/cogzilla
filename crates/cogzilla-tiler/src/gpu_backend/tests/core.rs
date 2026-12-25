use super::super::test_support::*;
use super::super::*;
use crate::ExprProgram;
use cogzilla_codec::DecodedBand;
use cogzilla_gpu::CoalescedOutput;
use cogzilla_kernel::expr_vm::wire::{Arity, Op};
use cogzilla_kernel::pixel_selection::Selection;
use cogzilla_kernel::{ColormapName, RgbStyle, sample_cubic};
use rastermath::conformance::{PILOT_EXPR_CASES, PilotCase};
macro_rules! gpu_or_skip {
    ($v:ident = $init:expr, $what:literal) => {
        let Some($v) = $init else {
            eprintln!(concat!("skipping ", $what, " (no adapter)"));
            return;
        };
    };
}

type Slab = Arc<cogzilla_gpu::GpuMultiBandSlab>;

fn upload(gpu: &GpuBackend, bands: &[&[f32]], w: u32, h: u32) -> Slab {
    Arc::new(cogzilla_gpu::GpuMultiBandSlab::upload_bands(&gpu.ctx.device, bands, w, h, w).unwrap())
}

/// Compile `expr`, run it on the GPU over a `w`x`h` identity nearest-sample grid, return the raw f32 output.
fn run_expr(
    gpu: &GpuBackend,
    slab: &Slab,
    (w, h): (u32, u32),
    expr: &str,
) -> (ExprProgram, Vec<f32>) {
    let prog = ExprProgram::compile(expr).unwrap();
    let mut instrs = GpuBackend::compile_expr_to_gpu(&prog).unwrap();
    // Map prog.used_bands slots directly into the slab (b1 -> 0, b2 -> 1)
    for ins in &mut instrs {
        if ins.opcode == Op::LoadBand(0).wire_opcode().unwrap() {
            ins.imm_u32 = (prog.used_bands[ins.imm_u32 as usize] - 1) as u32;
        }
    }
    let bytes = gpu
        .coalescer
        .submit(CoalescedJob::Expr {
            slab: Arc::clone(slab),
            plan: OwnedCoordPlan::Separable1D {
                u: (0..w).map(|x| x as f32).collect(),
                v: (0..h).map(|y| y as f32).collect(),
            },
            mode: map_resample(ResampleMode::Nearest).unwrap(),
            instrs,
            rescale_min: 0.0,
            rescale_max: 1.0,
            lut_u32: [0u32; 256],
            output: CoalescedOutput::RawF32,
        })
        .unwrap_or_else(|e| panic!("GPU failed to render {expr}: {e}"));
    (prog, decode_f32_le(&bytes))
}

fn median_req<'a>(
    input: MosaicCompositeInput<'a>,
    output: MosaicCompositeOutput,
) -> MosaicCompositeRequest<'a> {
    MosaicCompositeRequest {
        width: 512,
        height: 512,
        input,
        method: Selection::Median,
        output,
    }
}

fn zonal_cfg<'a>(covs: &'a [f32], win_w: usize, row_areas: &'a [f32]) -> WeightedZonalConfig<'a> {
    WeightedZonalConfig {
        covs,
        win_w,
        row_areas,
        area_weighted: false,
        cov_eps: 0.0,
        pixel_set_eps: 0.0,
        num_bins: 10,
        hist_range: None,
        percentiles: &[50.0],
    }
}

/// 2x2 Zarr v3 store: `data` (`dtype`/`fill`/`raw`) plus float64 `y`/`x` coordinate arrays.
fn zarr_store(dtype: &str, fill: &str, raw: Vec<u8>) -> cogzilla_zarr::MemoryStore {
    let arr = |shape: &str, dtype: &str, fill: &str, dim: &str, attrs: &str| {
        format!(
            r#"{{"zarr_format":3,"node_type":"array","shape":{shape},"data_type":"{dtype}",
            "chunk_grid":{{"name":"regular","configuration":{{"chunk_shape":{shape}}}}},
            "chunk_key_encoding":{{"name":"default"}},"fill_value":{fill},
            "codecs":[{{"name":"bytes","configuration":{{"endian":"little"}}}}],
            "dimension_names":{dim},"attributes":{attrs}}}"#
        )
        .into_bytes()
    };
    let mut store = cogzilla_zarr::MemoryStore::new();
    store.insert(
        "zarr.json",
        br#"{"zarr_format":3,"node_type":"group","attributes":{}}"#.to_vec(),
    );
    store.insert(
        "data/zarr.json",
        arr("[2, 2]", dtype, fill, r#"["y", "x"]"#, "{}"),
    );
    store.insert("data/c/0/0", raw);
    for (name, std, units, vals) in [
        ("y", "latitude", "degrees_north", [1.5f64, 0.5]),
        ("x", "longitude", "degrees_east", [0.5, 1.5]),
    ] {
        let attrs = format!(r#"{{"standard_name":"{std}","units":"{units}"}}"#);
        store.insert(
            format!("{name}/zarr.json"),
            arr(
                "[2]",
                "float64",
                r#""NaN""#,
                &format!(r#"["{name}"]"#),
                &attrs,
            ),
        );
        store.insert(
            format!("{name}/c/0"),
            vals.iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        );
    }
    store
}

#[test]
fn forced_gpu_stats_returns_observed_median_and_modes() {
    gpu_or_skip!(
        gpu = GpuBackend::try_init_always(64 << 20),
        "forced GPU statistics test"
    );
    let stats = crate::band_stats::compute_f32_band_stats_with_gpu(
        Some(&gpu),
        &[0.0, 0.25, 1024.0, 1024.0],
        "b1",
        &Default::default(),
    );
    assert_eq!(stats["median"], 0.25);
    assert_eq!(stats["majority"], 1024.0);
    assert_eq!(stats["minority"], 0.0);
    assert_eq!(stats["unique"], 3);
}

#[test]
fn multiblock_u16_stitch_and_crop_matches_cpu() {
    gpu_or_skip!(
        gpu = GpuBackend::try_init_test(64 * 1024 * 1024),
        "GPU multi-block test"
    );

    // 2x2 grid of 256x256 U16 blocks = 512x512 virtual raster
    let (tw, th) = (256u32, 256u32);
    let bands: Vec<_> = (0..4u32)
        .map(|t| {
            let (ox, oy) = ((t % 2) * tw, (t / 2) * th);
            u16_band(tw, th, 500.0, 2500.0, |x, y| {
                (500 + ((ox + x) * 2 + (oy + y) * 3) % 2000) as u16
            })
        })
        .collect();
    let refs: Vec<Option<&DecodedBand>> = bands.iter().map(Some).collect();
    let src = BandSource::new(512, 512, tw, th, 0, 0, 2, 2, &refs);

    // Force GPU via 1024x1024 Lanczos3 crop spanning all 4 blocks
    let n = 1024usize;
    let u_coords: Vec<f32> = (0..n)
        .map(|i| 4.0 + i as f32 * (504.0 / n as f32))
        .collect();
    let v_coords = u_coords.clone();
    let style = SingleBandStyle {
        rescale_min: 500.0,
        rescale_max: 2500.0,
        colormap: ColormapName::Viridis,
        resample: ResampleMode::Cubic,
        format: OutputFormat::RawRgba,
    };

    // Verify stitch matches BandSource::sample_inbounds at block boundaries
    let (bc, br, sw, sh) = stitch_band_source_geom(&src).unwrap();
    assert_eq!((bc, br, sw, sh), (0, 0, 512, 512));
    let mut stitched = vec![0.0f32; (sw * sh) as usize];
    stitch_band_source_into(&src, sw, sh, &mut stitched);
    for &(x, y) in &[(0u32, 0u32), (255, 255), (256, 256), (511, 511)] {
        assert_eq!(stitched[(y * sw + x) as usize], src.sample_inbounds(x, y));
    }

    // Verify GPU RawRgba crop output against CPU sample_cubic on a 1024x1024 crop
    if let Some(rgba) = gpu.render_bbox(
        separable(&u_coords, &v_coords),
        &single_band(
            GpuBackend::cog_slab_key(99, 0, DecodeMask::Apply, 0, &src),
            &src,
        ),
        &styled_lut(&style, style.colormap.lut().rgb_table()),
    ) {
        assert_eq!(rgba.len(), n * n * 4);
        let lut = ColormapName::Viridis.lut();
        let inv255 = 255.0 / 2000.0;
        let mut max_diff = 0i32;
        for py in (0..n).step_by(17) {
            for px in (0..n).step_by(17) {
                let v = sample_cubic(&src, u_coords[px], v_coords[py]);
                let ci = ((v - 500.0) * inv255).clamp(0.0, 255.0) as usize;
                let off = (py * n + px) * 4;
                assert_eq!(rgba[off + 3], 255);
                max_diff = max_diff.max(rgb_diff(&lut.rgb_table()[ci], &rgba[off..]));
            }
        }
        assert!(
            max_diff <= 4,
            "multi-block U16 crop max channel diff {max_diff} > 4"
        );
    }
}

#[test]
fn gpu_expr_vm_translator_and_render_match_cpu() {
    let prog = ExprProgram::compile("db(b1)-db(b2)+sqrt(b3)").unwrap();
    let instrs = GpuBackend::compile_expr_to_gpu(&prog).expect("should translate to GPU VM");
    assert_eq!(instrs.len(), prog.ops().len());

    // All 16 scalar opcodes unlocked in #435 + #723 bitwise/QA opcodes must translate to GPU VM
    for expr in [
        "b1 % b2",
        "b1 % 4",
        "(b1 & b2) | (~b1)",
        "xor(b1, b2) + bitnot(b1)",
        "(b1 << 2) | (b2 >> 1)",
        "where(~bit(b2, 3) & ~in(b2, 3, 8, 9, 10), b1, 0)",
        "log1p(b1) + expm1(b2) + sign(b1 - b2)",
        "arcsin(b1) + arccos(b2) + arctan(b1) + arctan2(b1, b2)",
        "sinh(b1) + cosh(b2) + tanh(b1) + trunc(b2)",
    ] {
        let p = ExprProgram::compile(expr).unwrap_or_else(|e| panic!("compile {expr}: {e}"));
        assert!(
            GpuBackend::compile_expr_to_gpu(&p).is_ok(),
            "expected {expr} to compile to GPU VM"
        );
    }

    // Unsupported multi-band reductions, predicates, band-limit overflows, and staged focal/gradient
    // ops must cleanly return structured `GpuExprFallback` reasons for CPU fallback.
    for (expr, expected) in [
        (
            "median(b1, b2, b3)",
            GpuExprFallback::UnsupportedOp(Op::Median(Arity::new(3).unwrap())),
        ),
        (
            "std(b1, b2, b3)",
            GpuExprFallback::UnsupportedOp(Op::Std(Arity::new(3).unwrap())),
        ),
        (
            "var(b1, b2, b3)",
            GpuExprFallback::UnsupportedOp(Op::Var(Arity::new(3).unwrap())),
        ),
        ("isfinite(b1)", GpuExprFallback::UnsupportedOp(Op::IsFinite)),
        (
            "focal_max(b1, 2)",
            GpuExprFallback::SpatialHalo { halo_pixels: 2 },
        ),
        (
            "where(focal_max(in(b2, 3, 8, 9), 4), nan, b1)",
            GpuExprFallback::SpatialHalo { halo_pixels: 4 },
        ),
        ("grad(b1)", GpuExprFallback::SpatialHalo { halo_pixels: 1 }),
        (
            "b1+b2+b3+b4+b5+b6+b7+b8+b9",
            GpuExprFallback::TooManyBands { count: 9, max: 8 },
        ),
    ] {
        let p = ExprProgram::compile(expr).unwrap();
        assert_eq!(
            GpuBackend::compile_expr_to_gpu(&p).err(),
            Some(expected),
            "expected structured fallback for {expr}"
        );
    }
    assert_eq!(
        GpuBackend::compile_ops_to_gpu(&[]).err(),
        Some(GpuExprFallback::EmptyProgram)
    );

    // Metadata-vs-eligibility agreement: 8 distinct bands & high-numbered single slot succeed;
    // 9 bands fails with `GPU_MAX_BANDS`; 256 ops succeeds, 257 fails with `GPU_MAX_OPS`.
    use cogzilla_kernel::expr_vm::{GPU_MAX_BANDS, GPU_MAX_OPS};
    assert_eq!(GPU_MAX_BANDS, 8);
    assert_eq!(GPU_MAX_OPS, 256);

    let p_8 = ExprProgram::compile("b1+b2+b3+b4+b5+b6+b7+b8").unwrap();
    assert!(GpuBackend::compile_expr_to_gpu(&p_8).is_ok());
    let p_high = ExprProgram::compile("b100 + 1").unwrap();
    assert!(GpuBackend::compile_expr_to_gpu(&p_high).is_ok());

    // Build exact 256-op and 257-op programs: `b1 + 1 + 1 ...` has 1 + 2*k ops,
    // prepend `-` for even count: `-b1 + 1 + ...` has 2 + 2*k ops.
    let expr_256 = format!("-b1{}", "+1".repeat(127));
    let p_256 = ExprProgram::compile(&expr_256).unwrap();
    assert_eq!(p_256.ops().len(), GPU_MAX_OPS);
    assert!(GpuBackend::compile_expr_to_gpu(&p_256).is_ok());

    let expr_257 = format!("b1{}", "+1".repeat(128));
    let p_257 = ExprProgram::compile_with_limit(&expr_257, 300).unwrap();
    assert_eq!(p_257.ops().len(), GPU_MAX_OPS + 1);
    assert_eq!(
        GpuBackend::compile_expr_to_gpu(&p_257).err(),
        Some(GpuExprFallback::TooManyOps {
            count: GPU_MAX_OPS + 1,
            max: GPU_MAX_OPS,
        })
    );

    // Packed RGB: total 256 accepted, total 257 rejected, single channel of 256 rejected (`u8`).
    let p_1 = ExprProgram::compile("b1").unwrap();
    let p_254 = ExprProgram::compile(&format!("-b1{}", "+1".repeat(126))).unwrap();
    assert_eq!(p_254.ops().len(), 254);
    assert!(
        GpuBackend::compile_expr_rgb_to_gpu(&[p_254.clone(), p_1.clone(), p_1.clone()], &[1])
            .is_some()
    );
    let p_255 = ExprProgram::compile(&format!("b1{}", "+1".repeat(127))).unwrap();
    assert_eq!(p_255.ops().len(), 255);
    assert!(
        GpuBackend::compile_expr_rgb_to_gpu(&[p_255, p_1.clone(), p_1.clone()], &[1]).is_none()
    );
    assert!(GpuBackend::compile_expr_rgb_to_gpu(&[p_256, p_1.clone(), p_1], &[1]).is_none());
}

#[test]
fn gpu_expr_vm_scalar_opcodes_match_cpu_numerically() {
    gpu_or_skip!(
        gpu = GpuBackend::try_init_test(64 * 1024 * 1024),
        "GPU expr parity test"
    );
    let w = 256u32;
    let h = 256u32;
    let n = (w * h) as usize;
    let mut b1_vals = vec![0.0f32; n];
    let mut b2_vals = vec![0.0f32; n];
    for i in 0..n {
        // Mix positive, negative, fractional, and [-1, 1] values
        b1_vals[i] = -0.8 + (i as f32 / n as f32) * 1.6;
        b2_vals[i] = 0.25 + (i as f32 / n as f32) * 3.5;
    }
    // Inject edge-case pixels: NaN, signed zeros (±0.0, ±0.0), -1.0, out-of-domain ±1.5,
    // small ±1e-5, and single-zero `arctan2` cases (`(±0, ±1)`, `(±1, -0)`).
    let edge: [(f32, f32); 15] = [
        (f32::NAN, 1.0),
        (0.0, 0.0),
        (0.0, -0.0),
        (-0.0, 0.0),
        (-0.0, -0.0),
        (-1.0, 2.0),
        (1.5, f32::NAN),
        (-1.5, -2.5),
        (1e-5, 1e-5),
        (-1e-5, -1e-5),
        (0.0, -1.0),
        (-0.0, -1.0),
        (-0.0, 1.0),
        (1.0, -0.0),
        (-1.0, -0.0),
    ];
    for (idx, &(x, y)) in edge.iter().enumerate() {
        b1_vals[idx] = x;
        b2_vals[idx] = y;
    }
    // Every case declared in `with_pilot_expr_ops!`, one pixel each after the edge pixels.
    let mut declared = Vec::new();
    let mut px = edge.len();
    for op in PILOT_EXPR_CASES {
        let first = px;
        for case in op.cases {
            b1_vals[px] = case.args[0] as f32;
            b2_vals[px] = case.args.get(1).map_or(0.0, |&v| v as f32);
            px += 1;
        }
        for spelling in std::iter::once(op.name).chain(op.tile_aliases.iter().copied()) {
            declared.push((op.call(spelling), op, first));
        }
    }
    // The CPU-vs-GPU sweep below keeps its tolerances for the generated range only.
    let declared_px = edge.len()..px;
    let slab = upload(&gpu, &[b1_vals.as_slice(), b2_vals.as_slice()], w, h);

    let fixed = [
        "b2 % 3.0",
        "b1 % 3.0",
        "b2 % 4",
        "b1 % 9.094947e-13",
        "(floor(b2 * 10) & 7) | 1",
        "~where(b1 > 0, 1, 0)",
        "log1p(b2)",
        "log1p(b1)",
        "expm1(b1)",
        "sign(b1)",
        "arcsin(b1)",
        "arccos(b1)",
        "arctan(b1)",
        "arctan2(b1, b2)",
        "arctan2(b1, b1)",
        "sinh(b1)",
        "cosh(b1)",
        "tanh(b1)",
        "trunc(b2 * 3.0 - 5.0)",
    ];
    let exprs = fixed.iter().map(|e| (e.to_string(), None)).chain(
        declared
            .into_iter()
            .map(|(e, op, first)| (e, Some((op, first)))),
    );
    for (expr, declared) in exprs {
        let expr = expr.as_str();
        let (prog, gpu_f32) = run_expr(&gpu, &slab, (w, h), expr);
        let mut max_err = 0.0f32;
        for i in (0..n).filter(|i| !declared_px.contains(i)) {
            let slot_vals: Vec<f32> = prog
                .used_bands
                .iter()
                .map(|&bidx| if bidx == 1 { b1_vals[i] } else { b2_vals[i] })
                .collect();
            let cpu_v = prog.eval(&slot_vals);
            let gpu_v = gpu_f32[i];
            assert_eq!(
                cpu_v.is_nan(),
                gpu_v.is_nan(),
                "{expr} px {i}: cpu={cpu_v} gpu={gpu_v}"
            );
            if !cpu_v.is_nan() {
                max_err = max_err.max((cpu_v - gpu_v).abs());
            }
        }
        // Mesa Lavapipe's SPIR-V GLSL.std.450 Asin/Acos polynomial approximation has
        // max error ~2.2e-4 near |x| = 0.5..0.8; keep 1e-4 for all other scalar opcodes.
        let tol = if expr.starts_with("arcsin")
            || expr.starts_with("asin")
            || expr.starts_with("arccos")
            || expr.starts_with("acos")
        {
            5e-4
        } else {
            1e-4
        };
        if let Some((op, first)) = declared {
            for (k, case) in op.cases.iter().enumerate() {
                let gpu_v = gpu_f32[first + k];
                assert!(
                    PilotCase::matches(gpu_v.into(), case.tile.into(), f64::from(tol)),
                    "{expr} {:?}: gpu={gpu_v} declared={}",
                    case.args,
                    case.tile
                );
            }
        }
        // Pin exact IEEE-754 bit patterns for all double-zero (`(±0, ±0)` at 1..=4) and
        // single-zero (`(±0, ±1)`, `(±1, -0)` at 10..=14) `arctan2` cases.
        if expr == "arctan2(b1, b2)" {
            let expected_bits = [
                (1usize, 0.0f32),
                (2, std::f32::consts::PI),
                (3, -0.0f32),
                (4, -std::f32::consts::PI),
                (10, std::f32::consts::PI),
                (11, -std::f32::consts::PI),
                (12, -0.0f32),
                (13, std::f32::consts::FRAC_PI_2),
                (14, -std::f32::consts::FRAC_PI_2),
            ];
            for (idx, expected) in expected_bits {
                let gpu_v = gpu_f32[idx];
                assert_eq!(
                    gpu_v.to_bits(),
                    expected.to_bits(),
                    "arctan2 signed-zero px {idx} ({}, {}): expected={expected} (0x{:08x}) gpu={gpu_v} (0x{:08x})",
                    b1_vals[idx],
                    b2_vals[idx],
                    expected.to_bits(),
                    gpu_v.to_bits()
                );
            }
        }
        // The CPU db polynomial and GPU logarithm agree within the kernel's 0.015 dB bound.
        let sweep_tol = if expr == "db(b1)" { 0.015 } else { tol };
        assert!(
            max_err < sweep_tol,
            "{expr}: CPU vs GPU max_err={max_err} exceeded {sweep_tol}"
        );
    }
}

#[test]
fn gpu_expr_vm_bitwise_qa_matches_cpu() {
    gpu_or_skip!(
        gpu = GpuBackend::try_init_test(64 * 1024 * 1024),
        "GPU QA bitwise parity test"
    );
    let w = 64u32;
    let h = 64u32;
    let n = (w * h) as usize;
    let mut b1_vals = vec![0.0f32; n];
    let mut b2_vals = vec![0.0f32; n];
    let qa_cases = [
        21824.0f32, // clear Landsat C2 QA_PIXEL
        21832.0,    // cloud (bit 3)
        21840.0,    // cloud shadow (bit 4)
        (1u32 << 30) as f32,
        4_294_967_040.0,
        -7.0,
        0.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    for i in 0..n {
        b1_vals[i] = qa_cases[i % qa_cases.len()];
        b2_vals[i] = ((i % 20) as f32) - 2.0;
    }
    let slab = upload(&gpu, &[b1_vals.as_slice(), b2_vals.as_slice()], w, h);

    for expr in [
        "b1 & 24",
        "bitand(b1, 24) | b2",
        "xor(b1, b2)",
        "~b1",
        "bitnot(b1)",
        "~(b1 > 0)",
        "b1 << 2",
        "b1 >> 3",
        "shl(b2, 4)",
        "shr(b1, 8) & 3",
        "bit(b1, 3)",
        "bit(b1, 30)",
        "~bit(b1, 3) & ~bit(b1, 4)",
        "in(b2, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)",
        "where(~in(b2, 3, 8, 9, 10), b1, 0/0)",
    ] {
        let (prog, gpu_f32) = run_expr(&gpu, &slab, (w, h), expr);
        for i in 0..n {
            let slot_vals: Vec<f32> = prog
                .used_bands
                .iter()
                .map(|&bidx| if bidx == 1 { b1_vals[i] } else { b2_vals[i] })
                .collect();
            let cpu_v = prog.eval(&slot_vals);
            let gpu_v = gpu_f32[i];
            if cpu_v.is_nan() {
                assert!(gpu_v.is_nan(), "{expr} px {i}: cpu=NaN gpu={gpu_v}");
            } else {
                assert_eq!(cpu_v, gpu_v, "{expr} px {i}: cpu={cpu_v} gpu={gpu_v}");
            }
        }
    }
}

#[test]
fn bbox_exact2d_masked_single_and_dem_match_cpu() {
    gpu_or_skip!(
        gpu = GpuBackend::try_init_test(64 * 1024 * 1024),
        "GPU bbox Exact2D test"
    );

    let w = 256u32;
    let h = 256u32;
    let b0 = u16_band(w, h, 0.0, 200.0, |x, y| {
        (100.0 + 50.0 * (x as f32 * 0.04).sin() + 40.0 * (y as f32 * 0.05).cos()) as u16
    });
    let blocks = [Some(&b0)];
    let src = BandSource::new(w, h, w, h, 0, 0, 1, 1, &blocks);

    // Non-square 640x480 curved Exact2D map with a circular polygon mask (outside = NaN)
    let dst_w = 640usize;
    let dst_h = 480usize;
    let mut u_map = vec![f32::NAN; dst_w * dst_h];
    let mut v_map = vec![f32::NAN; dst_w * dst_h];
    let cx = dst_w as f32 * 0.5;
    let cy = dst_h as f32 * 0.5;
    for py in 0..dst_h {
        for px in 0..dst_w {
            let dx = (px as f32 - cx) / cx;
            let dy = (py as f32 - cy) / cy;
            if dx * dx + dy * dy <= 0.85 {
                let u = 8.0 + (px as f32 / dst_w as f32) * 238.0 + 3.0 * dy.sin();
                let v = 8.0 + (py as f32 / dst_h as f32) * 238.0 + 3.0 * dx.cos();
                u_map[py * dst_w + px] = u;
                v_map[py * dst_w + px] = v;
            }
        }
    }

    let style = SingleBandStyle {
        rescale_min: 0.0,
        rescale_max: 200.0,
        colormap: ColormapName::Viridis,
        resample: ResampleMode::Lanczos,
        format: OutputFormat::RawRgba,
    };
    if let Some(rgba) = gpu.render_bbox(
        BboxCoordSource::Exact2D {
            dst_w,
            dst_h,
            u_map: &u_map,
            v_map: &v_map,
        },
        &single_band(
            GpuBackend::cog_slab_key(777, 0, DecodeMask::Apply, 0, &src),
            &src,
        ),
        &styled_lut(&style, style.colormap.lut().rgb_table()),
    ) {
        assert_eq!(rgba.len(), dst_w * dst_h * 4);
        let lut = ColormapName::Viridis.lut();
        let inv255 = 255.0 / 200.0;
        let mut checked_inside = 0usize;
        let mut checked_outside = 0usize;
        let mut max_diff = 0i32;
        for py in (0..dst_h).step_by(11) {
            for px in (0..dst_w).step_by(11) {
                let i = py * dst_w + px;
                let off = i * 4;
                if u_map[i].is_nan() {
                    assert_eq!(rgba[off + 3], 0, "masked outside pixel must be transparent");
                    checked_outside += 1;
                } else {
                    assert_eq!(rgba[off + 3], 255);
                    let v = cpu_sample(&src, u_map[i], v_map[i], 1.0, ResampleMode::Lanczos);
                    let ci = (v * inv255).clamp(0.0, 255.0) as usize;
                    max_diff = max_diff.max(rgb_diff(&lut.rgb_table()[ci], &rgba[off..]));
                    checked_inside += 1;
                }
            }
        }
        assert!(checked_inside > 100 && checked_outside > 50);
        assert!(
            max_diff <= 4,
            "Exact2D masked bbox max channel diff {max_diff} > 4"
        );
    }
}

#[test]
fn rgb_color_formula_and_multiband_cache_match_cpu() {
    gpu_or_skip!(
        gpu = GpuBackend::try_init_test_exclusive(64 * 1024 * 1024),
        "GPU RGB color_formula test"
    );
    let cf = "Gamma RGB 1.5 Sigmoidal RGB 15 0.35 Saturation 1.2"
        .parse::<ColorFormula>()
        .unwrap();
    assert!(cf.as_single_pass().is_some());
    // Multi-stage post-saturation LUT must fall back cleanly to CPU
    let cf_complex = "Saturation 1.2 Gamma RGB 1.5"
        .parse::<ColorFormula>()
        .unwrap();
    assert!(cf_complex.as_single_pass().is_none());

    let w = 256u32;
    let h = 256u32;
    let mk_band = |offset: f32| {
        u16_band(w, h, 0.0, 2000.0, |x, y| {
            (offset + 400.0 * (x as f32 * 0.03).sin() + 300.0 * (y as f32 * 0.04).cos()).max(0.0)
                as u16
        })
    };
    let b0 = mk_band(900.0);
    let b1 = mk_band(700.0);
    let b2 = mk_band(500.0);
    let bl0 = [Some(&b0)];
    let bl1 = [Some(&b1)];
    let bl2 = [Some(&b2)];
    let srcs = [
        BandSource::new(w, h, w, h, 0, 0, 1, 1, &bl0),
        BandSource::new(w, h, w, h, 0, 0, 1, 1, &bl1),
        BandSource::new(w, h, w, h, 0, 0, 1, 1, &bl2),
    ];

    let n = 512usize;
    let u_coords = ramp_coords(n);
    let v_coords = u_coords.clone();
    let style = RgbStyle {
        rescale_min: [0.0; 3],
        rescale_max: [2000.0; 3],
        resample: ResampleMode::Lanczos,
        format: OutputFormat::RawRgba,
    };
    let key = GpuBackend::multiband_key(999, 0, DecodeMask::Apply, &[1, 2, 3], &srcs);
    assert!(key.is_some());

    // First call populates multi_slab_cache; second call hits VRAM cache with 0 upload
    let coords = || separable(&u_coords, &v_coords);
    let first = gpu.render_bbox(
        coords(),
        &GpuBboxBands::Rgb {
            cache_key: key,
            srcs: &srcs,
        },
        &GpuBboxOutput::StyledRgb {
            style: &style,
            color_formula: Some(&cf),
            return_mask: true,
        },
    );
    if let Some(rgba1) = first {
        let st1 = gpu.multi_slab_cache.stats();
        assert_eq!(st1.entries, 1);
        let rgba2 = gpu
            .render_bbox(
                coords(),
                &GpuBboxBands::Rgb {
                    cache_key: key,
                    srcs: &srcs,
                },
                &GpuBboxOutput::StyledRgb {
                    style: &style,
                    color_formula: Some(&cf),
                    return_mask: true,
                },
            )
            .expect("warm cached RGB render should use GPU");
        assert_eq!(
            rgba1, rgba2,
            "cached multi-band slab output must be bit-identical"
        );
        assert!(gpu.multi_slab_cache.stats().hits >= 1);

        let inv = 255.0 / 2000.0;
        let mut max_diff = 0i32;
        for py in (0..n).step_by(19) {
            for px in (0..n).step_by(19) {
                let [sr, sg, sb] = cpu_bands(
                    &srcs,
                    u_coords[px],
                    v_coords[py],
                    1.0,
                    ResampleMode::Lanczos,
                );
                let want = cf.apply([
                    (sr * inv).clamp(0.0, 255.0) as u8,
                    (sg * inv).clamp(0.0, 255.0) as u8,
                    (sb * inv).clamp(0.0, 255.0) as u8,
                ]);
                let off = (py * n + px) * 4;
                assert_eq!(rgba1[off + 3], 255);
                max_diff = max_diff.max(rgb_diff(&want, &rgba1[off..]));
            }
        }
        assert!(
            max_diff <= 4,
            "RGB ColorFormula max channel diff {max_diff} > 4"
        );
    }
}

#[test]
fn mosaic_median_and_styled_match_cpu() {
    gpu_or_skip!(
        gpu = GpuBackend::try_init_test(64 * 1024 * 1024),
        "GPU mosaic test"
    );

    let w = 512u32;
    let h = 512u32;
    let n_px = (w * h) as usize;
    let n_scenes = 12usize;
    let scenes: Vec<Vec<f32>> = (0..n_scenes)
        .map(|s| {
            (0..n_px)
                .map(|i| {
                    // Sprinkle 15% nodata holes across scenes
                    if (i + s * 37) % 7 == 0 {
                        return f32::NAN;
                    }
                    100.0 + 50.0 * ((i as f32) * 0.001 + (s as f32) * 0.7).sin() + (s as f32) * 8.0
                })
                .collect()
        })
        .collect();
    let refs: Vec<&[f32]> = scenes.iter().map(Vec::as_slice).collect();

    let f32_out = || MosaicCompositeOutput::F32;
    let single = || MosaicCompositeInput::Single(&refs);
    if let Some(gpu_med) = gpu
        .try_composite_mosaic(&median_req(single(), f32_out()))
        .and_then(MosaicCompositeResult::into_f32)
    {
        assert_eq!(gpu_med.len(), n_px);
        let mut scratch = Vec::with_capacity(n_scenes);
        let mut max_err = 0.0f32;
        for i in (0..n_px).step_by(31) {
            scratch.clear();
            for s in &scenes {
                if s[i].is_finite() {
                    scratch.push(s[i]);
                }
            }
            if scratch.is_empty() {
                assert!(gpu_med[i].is_nan());
            } else {
                scratch.sort_unstable_by(|a, b| a.total_cmp(b));
                let k = scratch.len();
                let cpu_v = if k % 2 == 1 {
                    scratch[k / 2]
                } else {
                    0.5 * (scratch[k / 2 - 1] + scratch[k / 2])
                };
                max_err = max_err.max((cpu_v - gpu_med[i]).abs());
            }
        }
        assert!(
            max_err < 1e-4,
            "GPU mosaic median max err {max_err} >= 1e-4"
        );
    }

    let styled = |format, return_mask| MosaicCompositeOutput::Styled {
        rescale: (50.0, 250.0),
        colormap: ColormapName::Viridis,
        format,
        return_mask,
    };
    if let Some(png) = gpu
        .try_composite_mosaic(&median_req(single(), styled(OutputFormat::Png, true)))
        .and_then(MosaicCompositeResult::into_bytes)
    {
        assert!(
            png.starts_with(b"\x89PNG"),
            "fused mosaic styled output must be valid PNG"
        );
    }

    // 1-pass fused Mosaic -> GPU JPEG
    if let Some(jpg) = gpu
        .try_composite_mosaic(&median_req(
            single(),
            styled(OutputFormat::Jpeg { quality: 85 }, false),
        ))
        .and_then(MosaicCompositeResult::into_bytes)
    {
        assert!(
            jpg.starts_with(&[0xff, 0xd8]) && jpg.ends_with(&[0xff, 0xd9]),
            "fused mosaic styled JPEG must be valid JFIF"
        );
    }

    // 1-submit batched 3-band RGB median must be bit-exact vs per-band GPU median
    let band_planes: Vec<Vec<&[f32]>> = vec![refs.clone(), refs.clone(), refs.clone()];
    if let (Some(single), Some(batched)) = (
        gpu.try_composite_mosaic(&median_req(single(), f32_out()))
            .and_then(MosaicCompositeResult::into_f32),
        gpu.try_composite_mosaic(&median_req(
            MosaicCompositeInput::Bands(&band_planes),
            f32_out(),
        ))
        .and_then(MosaicCompositeResult::into_f32_bands),
    ) {
        assert_eq!(batched.len(), 3);
        for (b, got) in batched.iter().enumerate() {
            assert_eq!(got.len(), single.len());
            for i in 0..n_px {
                assert_eq!(
                    got[i].to_bits(),
                    single[i].to_bits(),
                    "batched band {b} px {i} mismatch"
                );
            }
        }
    }

    // 1-pass fused 3-band RGB Mosaic -> GPU JPEG & RawRgba
    let rgb_planes: [&[&[f32]]; 3] = [&refs, &refs, &refs];
    if let Some(rgb_jpg) = gpu
        .try_composite_mosaic(&median_req(
            MosaicCompositeInput::Rgb(&rgb_planes),
            MosaicCompositeOutput::RgbStyled {
                rescale_min: [50.0; 3],
                rescale_max: [250.0; 3],
                format: OutputFormat::Jpeg { quality: 85 },
                return_mask: false,
            },
        ))
        .and_then(MosaicCompositeResult::into_bytes)
    {
        assert!(
            rgb_jpg.starts_with(&[0xff, 0xd8]) && rgb_jpg.ends_with(&[0xff, 0xd9]),
            "fused RGB mosaic JPEG must be valid JFIF"
        );
    }
}

fn extract_png_chunk<'a>(png: &'a [u8], tag: &[u8; 4]) -> Option<&'a [u8]> {
    if png.len() < 8 || &png[..8] != b"\x89PNG\r\n\x1a\n" {
        return None;
    }
    let mut pos = 8;
    while pos + 12 <= png.len() {
        let len = u32::from_be_bytes([png[pos], png[pos + 1], png[pos + 2], png[pos + 3]]) as usize;
        let kind = &png[pos + 4..pos + 8];
        let data_start = pos + 8;
        let data_end = data_start.checked_add(len)?;
        if data_end + 4 > png.len() {
            return None;
        }
        if kind == tag {
            return Some(&png[data_start..data_end]);
        }
        pos = data_end + 4;
    }
    None
}

#[test]
fn gpu_indexed_png_palette_matches_cpu_for_all_named_colormaps() {
    let named: Vec<(&str, ColormapName)> = [
        ("Viridis", ColormapName::Viridis),
        ("Magma", ColormapName::Magma),
        ("Plasma", ColormapName::Plasma),
        ("Inferno", ColormapName::Inferno),
        ("Turbo", ColormapName::Turbo),
        ("Terrain", ColormapName::Terrain),
        ("Coolwarm", ColormapName::Coolwarm),
        ("Ndvi/RdYlGn", ColormapName::Ndvi),
        ("Grayscale", ColormapName::Grayscale),
    ]
    .into_iter()
    .chain(
        ["gray", "spectral", "jet", "cividis", "bwr"]
            .map(|n| (n, cogzilla_kernel::parse_catalog_name(n).unwrap())),
    )
    .collect();

    for (label, cmap) in named {
        let lut = cmap.lut();
        let cpu_plte = lut.nodata_palette().plte();
        let gpu_plte = build_plte_nodata(lut.rgb_table());
        assert_eq!(
            &gpu_plte, cpu_plte,
            "GPU indexed-PNG nodata palette drifted from CPU colormap for {label}"
        );
    }

    // Reconciled Cubic policy op: single-band and multi-band share GpuColormapMode::to_policy_op.
    assert_eq!(
        GpuColormapMode::Cubic.to_policy_op(),
        GpuOp::FusedColormapCubic
    );
}

#[test]
fn gpu_indexed_png_with_nodata_matches_cpu() {
    gpu_or_skip!(
        gpu = GpuBackend::try_init_always(64 * 1024 * 1024),
        "GPU indexed-PNG parity test"
    );

    const N: usize = 256;
    let w = N as u32;
    let h = N as u32;
    let band = f32_band(w, h, false, 0.0, 1000.0, |x, y| {
        // Mix finite gradient values with nodata (NaN) pixels in border and interior patches,
        // and one pixel of each infinity.
        let is_nodata = x < 8 || y < 8 || ((x / 32 + y / 32) % 5 == 0 && x % 32 < 12);
        if is_nodata {
            f32::NAN
        } else if (x, y) == (100, 100) {
            f32::INFINITY
        } else if (x, y) == (101, 100) {
            f32::NEG_INFINITY
        } else {
            // The quarter step keeps samples off LUT index boundaries, where CPU and GPU
            // float rounding may pick neighbouring entries.
            (x as f32 * 0.5 + y as f32 * 0.5 + 0.25) / (N as f32 - 1.0) * 1000.0
        }
    });
    let blocks = [Some(&band)];
    let base = 196608 * w;
    let origin = cogzilla_proj::PlanOrigin {
        col: base as i32 + 17,
        row: 31,
    };
    let src = BandSource::new(base + w, h, w, h, 196608, 0, 1, 1, &blocks).with_origin(origin);

    let u_arr: [f32; N] = std::array::from_fn(|i| i as f32 - 17.);
    let v_arr: [f32; N] = std::array::from_fn(|i| i as f32 - 31.);
    let plan = cogzilla_proj::CoordPlan::Separable1D {
        origin,
        u: Box::new(u_arr),
        v: Box::new(v_arr),
        all_in_bounds: true,
        src_min_col: base as i32,
        src_max_col: (base + w - 1) as i32,
        src_min_row: 0,
        src_max_row: (h - 1) as i32,
    };

    for (cmap, indexed) in [
        (ColormapName::Viridis, true),
        (ColormapName::Ndvi, true),
        (ColormapName::Plasma, false),
        (ColormapName::Terrain, false),
        (
            cogzilla_kernel::parse_catalog_name("cfastie").unwrap(),
            false,
        ),
    ] {
        let style = SingleBandStyle {
            rescale_min: 0.0,
            rescale_max: 1000.0,
            colormap: cmap,
            resample: ResampleMode::Nearest,
            format: OutputFormat::Png,
        };
        let lut = cmap.lut();
        let cpu_png = cogzilla_kernel::render_single_band::<N>(&plan, &src, &style);
        let gpu_png = gpu
            .render_bbox(
                separable(&u_arr, &v_arr),
                &single_band(
                    GpuBackend::cog_slab_key(878, 0, DecodeMask::Apply, 0, &src),
                    &src,
                ),
                &styled_lut(&style, lut.rgb_table()),
            )
            .expect("GPU must render indexed PNG when policy is Always");

        // 1. Indexed palettes carry bit-identical PLTE and tRNS chunks; the others are RGBA.
        if indexed {
            let cpu_plte = extract_png_chunk(&cpu_png, b"PLTE").expect("CPU indexed PNG PLTE");
            let gpu_plte = extract_png_chunk(&gpu_png, b"PLTE").expect("GPU indexed PNG PLTE");
            assert_eq!(
                gpu_plte, cpu_plte,
                "GPU and CPU indexed-PNG PLTE chunks must be bit-identical for {cmap}"
            );
            assert_eq!(
                extract_png_chunk(&gpu_png, b"tRNS"),
                extract_png_chunk(&cpu_png, b"tRNS"),
                "GPU and CPU indexed-PNG tRNS chunks must match for {cmap}"
            );
        } else {
            for (side, png) in [("CPU", &cpu_png), ("GPU", &gpu_png)] {
                // Byte 25 is the IHDR colour type.
                assert_eq!(png[25], 6, "{side} must emit RGBA for {cmap}");
                assert!(extract_png_chunk(png, b"PLTE").is_none(), "{side} {cmap}");
            }
        }

        // 2. Decoded RGBA pixels must agree on nodata transparency and match RGB closely.
        let (cw, ch, cpu_rgba) = cogzilla_codec::png::decode_png_rgba(&cpu_png).unwrap();
        let (gw, gh, gpu_rgba) = cogzilla_codec::png::decode_png_rgba(&gpu_png).unwrap();
        assert_eq!((gw, gh), (cw, ch));
        assert_eq!((gw, gh), (w, h));
        let mut max_rgb_diff = 0i32;
        let mut nodata_count = 0usize;
        let mut valid_count = 0usize;
        for px in 0..(N * N) {
            let off = px * 4;
            assert_eq!(
                gpu_rgba[off + 3],
                cpu_rgba[off + 3],
                "alpha/nodata mismatch at pixel {px} for {cmap}"
            );
            if cpu_rgba[off + 3] == 0 {
                nodata_count += 1;
            } else {
                valid_count += 1;
                max_rgb_diff = max_rgb_diff.max(rgb_diff(&gpu_rgba[off..], &cpu_rgba[off..]));
            }
        }
        assert!(nodata_count > 0 && valid_count > 0);
        let limit = if indexed { 6 } else { 0 };
        assert!(
            max_rgb_diff <= limit,
            "GPU vs CPU masked-PNG max RGB diff {max_rgb_diff} > {limit} for {cmap}"
        );
    }
}

#[test]
fn masked_png_keeps_exact_colors_on_cpu_and_gpu_3328() {
    gpu_or_skip!(
        gpu = GpuBackend::try_init_always(64 * 1024 * 1024),
        "masked PNG exact-colour test"
    );

    // [[24, 25], [240, NaN]]: hits Plasma's merged pair (24, 25) (#3328) and Cfastie's (239, 240) (#3269).
    let band = make_f32_band(2, 2, &[24.0, 25.0, 240.0, f32::NAN]);
    let grid = [Some(&band)];
    let src = BandSource::new(2, 2, 2, 2, 0, 0, 1, 1, &grid);
    let coords = [0.0f32, 1.0];
    let plan = cogzilla_proj::CoordPlan::Separable1D {
        origin: cogzilla_proj::PlanOrigin { col: 0, row: 0 },
        u: Box::new(coords),
        v: Box::new(coords),
        all_in_bounds: true,
        src_min_col: 0,
        src_max_col: 1,
        src_min_row: 0,
        src_max_row: 1,
    };

    for name in ["plasma", "magma", "inferno", "turbo", "topo", "cfastie"] {
        let cmap = cogzilla_kernel::parse_catalog_name(name).unwrap();
        let style = SingleBandStyle {
            rescale_min: 0.0,
            rescale_max: 255.0,
            colormap: cmap,
            resample: ResampleMode::Nearest,
            format: OutputFormat::Png,
        };
        let lut = cmap.lut();
        let entry = |i: usize| lut.rgba_u32()[i].to_le_bytes();
        let want = [entry(24), entry(25), entry(240), [0; 4]].concat();

        let cpu_png = cogzilla_kernel::render_single_band::<2>(&plan, &src, &style);
        let gpu_png = gpu
            .render_bbox(
                separable(&coords, &coords),
                &single_band(None, &src),
                &styled_lut(&style, lut.rgb_table()),
            )
            .expect("GPU must render masked PNG when policy is Always");

        for (side, png) in [("CPU", cpu_png), ("GPU", gpu_png)] {
            let (w, h, rgba) = cogzilla_codec::png::decode_png_rgba(&png).unwrap();
            assert_eq!((w, h), (2, 2));
            assert_eq!(rgba, want, "{side} {name}");
        }
    }
}

#[test]
fn gpu_expr_vm_integer_exact_ops_match_cpu_1284() {
    gpu_or_skip!(
        gpu = GpuBackend::try_init_always(64 * 1024 * 1024),
        "GPU expr integer-exact parity test"
    );

    // 1. Exhaustive int16 sweep (-32768..=32767) in a 256x256 slab: covers b1 = -2989 and b1 = 32767.
    let w = 256u32;
    let h = 256u32;
    let n = (w * h) as usize;
    let i16_vals: Vec<f32> = (0..n).map(|i| (i as i32 - 32768) as f32).collect();
    let slab_i16 = upload(&gpu, &[i16_vals.as_slice()], w, h);

    for expr in [
        "floor(b1/7)",
        "ceil(b1/7)",
        "trunc(b1/7)",
        "b1%7",
        "b1%-7",
        "b1**2",
        "b1**3",
        "b1**0",
        "b1**1",
    ] {
        let (prog, gpu_f32) = run_expr(&gpu, &slab_i16, (w, h), expr);
        for i in 0..n {
            let cpu_v = prog.eval(&[i16_vals[i]]);
            let gpu_v = gpu_f32[i];
            if cpu_v.is_nan() {
                assert!(
                    gpu_v.is_nan(),
                    "{expr} b1={}: cpu=NaN gpu={gpu_v}",
                    i16_vals[i]
                );
            } else if expr == "b1**3" && cpu_v.abs() > 16_777_216.0 {
                // rastermath 0.2 evaluates small_pow(x, 3) via f64::powi(3) as f32 (single
                // rounding), whereas WGSL f32 repeated squaring rounds x*x before *x; outside
                // f32's 24-bit exact integer range they can differ by 1 ULP.
                let ulp = gpu_v.to_bits().abs_diff(cpu_v.to_bits());
                assert!(
                    ulp <= 1,
                    "{expr} b1={}: gpu={gpu_v} != cpu={cpu_v} ({ulp} ULP)",
                    i16_vals[i]
                );
            } else {
                assert_eq!(
                    gpu_v, cpu_v,
                    "{expr} b1={}: gpu={gpu_v} != cpu={cpu_v}",
                    i16_vals[i]
                );
            }
        }
        // Spot-check the specific issue #1284 values explicitly.
        if expr == "floor(b1/7)" {
            let idx = (-2989i32 + 32768) as usize;
            assert_eq!(gpu_f32[idx], -427.0);
        } else if expr == "b1**2" {
            let idx = (32767i32 + 32768) as usize;
            assert_eq!(gpu_f32[idx], (32767.0f32).powf(2.0));
        }
    }

    // 2. Negative operands & values near the f32 exact integer limit and i32::MIN / u32::MAX.
    let edge_cases: &[f32] = &[
        -2_147_483_648.0, // i32::MIN (exact in f32)
        4_294_967_296.0,  // u32::MAX rounded to f32
        4_294_967_040.0,  // largest f32 < u32::MAX
        2_147_483_520.0,  // largest f32 < i32::MAX
        16_777_216.0,     // 2^24 (f32 integer limit)
        16_777_215.0,     // 2^24 - 1
        -16_777_216.0,
        -16_777_215.0,
        -2989.0,
        2989.0,
        32767.0,
        -32768.0,
        -7.0,
        -1.0,
        0.0,
        1.0,
        7.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    let ew = 32u32;
    let eh = 32u32;
    let en = (ew * eh) as usize;
    let edge_vals: Vec<f32> = (0..en).map(|i| edge_cases[i % edge_cases.len()]).collect();
    let slab_edge = upload(&gpu, &[edge_vals.as_slice()], ew, eh);

    for expr in ["b1%7", "b1%-7", "b1%3", "b1%256", "floor(b1/7)", "b1**2"] {
        let (prog, gpu_f32) = run_expr(&gpu, &slab_edge, (ew, eh), expr);
        for (i, &x) in edge_cases.iter().enumerate() {
            let cpu_v = prog.eval(&[x]);
            let gpu_v = gpu_f32[i];
            if cpu_v.is_nan() {
                assert!(gpu_v.is_nan(), "{expr} x={x}: cpu=NaN gpu={gpu_v}");
            } else {
                assert_eq!(gpu_v, cpu_v, "{expr} x={x}: gpu={gpu_v} != cpu={cpu_v}");
            }
        }
        if expr == "b1%7" {
            assert_eq!(gpu_f32[0], 5.0, "-2147483648 % 7 must be 5");
            assert_eq!(gpu_f32[1], 4.0, "4294967296 % 7 must be 4");
        }
    }
}

#[tokio::test]
async fn zarr_tif_gpu_and_cpu_have_identical_dtype_and_mask_1284() {
    gpu_or_skip!(
        gpu = GpuBackend::try_init_always_async(64 * 1024 * 1024).await,
        "Zarr .tif GPU-vs-CPU parity test"
    );

    let cases: [(&str, &str, Vec<u8>, cogzilla_raster::SampleType); 3] = [
        (
            "uint8",
            "0",
            vec![0u8, 42, 128, 255],
            cogzilla_raster::SampleType::Uint8,
        ),
        (
            "int16",
            "-32768",
            [-32768i16, -2989, 0, 32767]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
            cogzilla_raster::SampleType::Int16,
        ),
        (
            "uint16",
            "0",
            [0u16, 100, 10000, 65535]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
            cogzilla_raster::SampleType::Uint16,
        ),
    ];

    let dst_crs = cogzilla_proj::CrsModel::from_epsg(4326).unwrap();
    let dst_bounds = [0.0, 0.0, 2.0, 2.0];
    let selection = crate::zarr::ZarrBandSelection::Single(vec![]);
    let spec = crate::zarr::ZarrRenderSpec::default();

    for (dtype, fill, raw, expected_st) in cases {
        let store = zarr_store(dtype, fill, raw);
        let hier = cogzilla_zarr::ZarrHierarchy::open(&store).await.unwrap();
        let group = hier.group(None).unwrap();
        let sel_var = cogzilla_zarr::select_variable(&hier, None, Some("data")).unwrap();
        let geo = cogzilla_zarr::resolve_geo(&store, &group, sel_var.meta)
            .await
            .unwrap();
        let caches = crate::zarr::ZarrCaches::new();
        let caps = cogzilla_zarr::ZarrCaps::from_env();
        let store_url = format!("mem://{dtype}");
        let var_ctx = crate::zarr::ctx::ZarrVarCtx::new(&store, &caches, &sel_var);

        for return_mask in [true, false] {
            let opts = crate::zarr::ZarrRenderOpts {
                resample: ResampleMode::Nearest,
                return_mask,
                ..crate::zarr::ZarrRenderOpts::default()
            };
            let target = crate::zarr::render::ZarrCoordsTarget {
                geo: &geo,
                selection: &selection,
                dst_crs: &dst_crs,
                dst_bounds,
                dst_epsg: 4326,
                out_w: 2,
                out_h: 2,
                poly_mask: None,
                opts: &opts,
                spec: &spec,
                fmt: OutputFormat::RawF32,
            };
            let test_rev = crate::zarr::ZarrSourceRevision::Virtual;
            let (cpu_tif, cpu_path) = crate::zarr::render::render_zarr_coords_with_ctx(
                crate::zarr::ctx::ZarrExecCtx::new(var_ctx, None, None, &store_url, &test_rev),
                &target,
                &caps,
            )
            .await
            .unwrap();
            let (gpu_tif, gpu_path) = crate::zarr::render::render_zarr_coords_with_ctx(
                crate::zarr::ctx::ZarrExecCtx::new(
                    var_ctx,
                    Some(&gpu),
                    None,
                    &store_url,
                    &test_rev,
                ),
                &target,
                &caps,
            )
            .await
            .unwrap();

            assert_eq!(cpu_path, crate::plan::RenderPath::FusedCpu);
            assert_eq!(gpu_path, crate::plan::RenderPath::Gpu);

            let cpu_cog = cogzilla_tiff::parse_cog(&cpu_tif).unwrap();
            let gpu_cog = cogzilla_tiff::parse_cog(&gpu_tif).unwrap();
            let c_ifd = &cpu_cog.ifds[0];
            let g_ifd = &gpu_cog.ifds[0];
            let use_extra_alpha = return_mask
                && matches!(
                    expected_st,
                    cogzilla_raster::SampleType::Uint8 | cogzilla_raster::SampleType::Uint16
                );
            let expected_spp = if use_extra_alpha { 2 } else { 1 };
            assert_eq!(c_ifd.sample_type, expected_st, "{dtype} cpu sample_type");
            assert_eq!(g_ifd.sample_type, expected_st, "{dtype} gpu sample_type");
            assert_eq!(c_ifd.samples_per_pixel, expected_spp, "{dtype} cpu spp");
            assert_eq!(g_ifd.samples_per_pixel, expected_spp, "{dtype} gpu spp");
            assert_eq!(
                g_ifd.extra_samples, c_ifd.extra_samples,
                "{dtype} return_mask={return_mask} extra_samples mismatch"
            );
            assert_eq!(
                g_ifd.mask_ifd.is_some(),
                c_ifd.mask_ifd.is_some(),
                "{dtype} return_mask={return_mask} mask_ifd presence mismatch"
            );
            assert_eq!(
                gpu_tif, cpu_tif,
                "{dtype} return_mask={return_mask}: GPU and CPU Zarr .tif bytes differ"
            );
        }
    }
}

#[tokio::test]
async fn destroyed_gpu_device_falls_back_to_cpu_without_aborting_1183() {
    gpu_or_skip!(
        gpu = GpuBackend::try_init_always_fresh(64 * 1024 * 1024),
        "GPU device-lost fallback test"
    );

    let store = zarr_store("uint8", "0", vec![10u8, 42, 128, 255]);

    let hier = cogzilla_zarr::ZarrHierarchy::open(&store).await.unwrap();
    let group = hier.group(None).unwrap();
    let sel_var = cogzilla_zarr::select_variable(&hier, None, Some("data")).unwrap();
    let geo = cogzilla_zarr::resolve_geo(&store, &group, sel_var.meta)
        .await
        .unwrap();
    let caches = crate::zarr::ZarrCaches::new();
    let dst_crs = cogzilla_proj::CrsModel::from_epsg(4326).unwrap();
    let dst_bounds = [0.0, 0.0, 2.0, 2.0];
    let selection = crate::zarr::ZarrBandSelection::Single(vec![]);
    let spec = crate::zarr::ZarrRenderSpec::default();
    let opts = crate::zarr::ZarrRenderOpts {
        resample: ResampleMode::Nearest,
        return_mask: true,
        ..crate::zarr::ZarrRenderOpts::default()
    };

    let caps = cogzilla_zarr::ZarrCaps::from_env();
    let test_rev = crate::zarr::ZarrSourceRevision::Virtual;
    let ctx = crate::zarr::ctx::ZarrExecCtx::new(
        crate::zarr::ctx::ZarrVarCtx::new(&store, &caches, &sel_var),
        Some(&gpu),
        None,
        "mem://device-lost-1183",
        &test_rev,
    );
    let target = crate::zarr::render::ZarrCoordsTarget {
        geo: &geo,
        selection: &selection,
        dst_crs: &dst_crs,
        dst_bounds,
        dst_epsg: 4326,
        out_w: 2,
        out_h: 2,
        poly_mask: None,
        opts: &opts,
        spec: &spec,
        fmt: OutputFormat::RawF32,
    };

    // 1. Healthy GPU path succeeds on GPU.
    let (gpu_bytes, healthy_path) =
        crate::zarr::render::render_zarr_coords_with_ctx(ctx, &target, &caps)
            .await
            .unwrap();
    assert_eq!(healthy_path, crate::plan::RenderPath::Gpu);
    assert!(gpu.is_healthy());

    // 2. Destroy the underlying wgpu device. Must NOT panic/abort; must mark unhealthy.
    gpu.ctx.device.destroy();
    gpu.ctx.poll_wait();
    assert!(
        !gpu.is_healthy(),
        "destroying wgpu device must mark GpuBackend unhealthy"
    );

    // 3. Subsequent render with the dead GpuBackend must fall back to CPU cleanly and match.
    let (fallback_bytes, fallback_path) =
        crate::zarr::render::render_zarr_coords_with_ctx(ctx, &target, &caps)
            .await
            .unwrap();
    assert_eq!(
        fallback_path,
        crate::plan::RenderPath::FusedCpu,
        "destroyed GPU must fall back cleanly to CPU"
    );
    assert_eq!(fallback_bytes, gpu_bytes);
    let fb = gpu.fallback_snapshot();
    assert!(
        fb.fallbacks[GpuFallbackReason::Unhealthy.index()] >= 1,
        "unhealthy fallback counter must increment on dead GPU: {:?}",
        fb.fallbacks
    );
}

#[test]
fn gpu_policy_decline_and_error_reason_mapping_is_exhaustive() {
    use cogzilla_gpu::{DispatchReason, GpuError};

    for (reason, want) in [
        (
            DispatchReason::PolicyForcedCpu,
            Some(GpuPolicyDeclineReason::PolicyForcedCpu),
        ),
        (
            DispatchReason::QueueBackpressure,
            Some(GpuPolicyDeclineReason::QueueBackpressure),
        ),
        (
            DispatchReason::CpuFasterOrBelowMargin,
            Some(GpuPolicyDeclineReason::CpuFasterOrBelowMargin),
        ),
        (DispatchReason::PolicyForcedGpu, None),
        (DispatchReason::GpuFasterByMargin, None),
        (DispatchReason::SizeThresholdMet, None),
        (DispatchReason::BelowSizeThreshold, None),
    ] {
        assert_eq!(GpuPolicyDeclineReason::from_dispatch_reason(reason), want);
    }

    for (err, want) in [
        (
            GpuError::InvalidDimensions("x".into()),
            GpuFallbackReason::InvalidDimensions,
        ),
        (
            GpuError::Unsupported("x".into()),
            GpuFallbackReason::Unsupported,
        ),
        (
            GpuError::BufferMap("x".into()),
            GpuFallbackReason::BufferMap,
        ),
        (GpuError::QueueFull, GpuFallbackReason::QueueFull),
        (
            GpuError::WorkerUnavailable,
            GpuFallbackReason::WorkerUnavailable,
        ),
        (GpuError::ReplyClosed, GpuFallbackReason::WorkerReplyClosed),
        (
            GpuError::DeviceLost("x".into()),
            GpuFallbackReason::DeviceLost,
        ),
        (
            GpuError::DeviceError("x".into()),
            GpuFallbackReason::DeviceError,
        ),
        (
            GpuError::NoAdapter {
                requested_index: None,
            },
            GpuFallbackReason::Other,
        ),
    ] {
        assert_eq!(GpuFallbackReason::from_gpu_error(&err), want);
    }
}

#[tokio::test]
async fn gpu_slab_cache_isolates_decode_mask_apply_and_bypass_single_and_multiband() {
    use cogzilla_io::MemoryByteStore;
    use cogzilla_proj::CrsModel;
    use cogzilla_tiff::fixture::GeoTiffBuilder;
    use cogzilla_tiff::geotiff::{GeoTiffLayout, GeoTiffSample};

    use crate::bbox::{BboxRenderRequest, render_bbox_with_request_and_path};
    use crate::context::TilerContext;
    use crate::ortho::OrthoOptions;
    use crate::plan::{RenderPath, RenderStyle};

    gpu_or_skip!(
        gpu = GpuBackend::try_init_always_exclusive_async(64 * 1024 * 1024).await,
        "decode_mask GPU cache isolation test"
    );

    // 16x16 chunky U8 RGBA COG: left half opaque (A=255), right half transparent (A=0),
    // with R=42, G=77, B=111 across every pixel (including under alpha=0).
    let w = 16u32;
    let h = 16u32;
    let bbox = [0.0, 0.0, 16.0, 16.0];
    let tif_bytes = bytes::Bytes::from(
        GeoTiffBuilder::new(w, h)
            .bounds(bbox)
            .extra_samples(&[2]) // unassociated alpha
            .build_raw(4, GeoTiffSample::U8, GeoTiffLayout::Chunky, |buf| {
                for _y in 0..h {
                    for x in 0..w {
                        let alpha = if x < w / 2 { 255u8 } else { 0u8 };
                        buf.extend_from_slice(&[42u8, 77u8, 111u8, alpha]);
                    }
                }
            }),
    );

    let ctx_with = |slot| {
        let store = MemoryByteStore::new();
        store.insert("mem://rgba_mask_1835.tif", tif_bytes.clone());
        TilerContext::new_with_gpu(store, 4 * 1024 * 1024, slot)
    };
    let gpu_ctx = ctx_with(crate::gpu::GpuSlot::ready(Arc::clone(&gpu.gpu)));
    let gpu_cog = gpu_ctx.open_cog("mem://rgba_mask_1835.tif").await.unwrap();
    let cpu_ctx = ctx_with(crate::gpu::GpuSlot::none());
    let cpu_cog = cpu_ctx.open_cog("mem://rgba_mask_1835.tif").await.unwrap();

    let ortho = OrthoOptions::default();
    let single_style = RenderStyle::SingleBand {
        band_1based: 1,
        rescale: (0.0, 255.0),
        colormap: ColormapName::Viridis,
    };
    let multi_style = RenderStyle::Rgb {
        require_all_valid: false,
        bands_1based: [1, 2, 3],
        rescale_min: [0.0; 3],
        rescale_max: [255.0; 3],
    };

    let assert_f32_parity = |gpu_vals: &[f32], cpu_vals: &[f32], label: &str| {
        assert_eq!(gpu_vals.len(), cpu_vals.len(), "{label}: length mismatch");
        for (i, (&g, &c)) in gpu_vals.iter().zip(cpu_vals.iter()).enumerate() {
            if c.is_nan() {
                assert!(g.is_nan(), "{label}: pixel {i} expected NaN, got {g}");
            } else {
                assert!(
                    (g - c).abs() < 1e-5,
                    "{label}: pixel {i} expected {c}, got {g}"
                );
            }
        }
    };

    for (order_name, sequence) in [
        ("apply_bypass_apply", [true, false, true]),
        ("bypass_apply_bypass", [false, true, false]),
    ] {
        gpu.slab_cache.clear();
        gpu.multi_slab_cache.clear();
        for (step, return_mask) in sequence.into_iter().enumerate() {
            for (mode_name, style, expected_bands) in [
                ("single", &single_style, &[42.0f32][..]),
                ("multiband", &multi_style, &[42.0f32, 77.0, 111.0][..]),
            ] {
                let req = BboxRenderRequest {
                    bbox,
                    dst_crs: &CrsModel::WGS84,
                    native_preview: false,
                    width: w,
                    height: h,
                    poly_mask: None,
                    style,
                    resample: ResampleMode::Nearest,
                    format: OutputFormat::RawF32,
                    nodata_override: None,
                    custom_lut: None,
                    color_formula: None,
                    return_mask,
                    unscale: false,
                    fractional_average: false,
                    ortho: &ortho,
                };
                let (gpu_bytes, gpu_path) = render_bbox_with_request_and_path(
                    &gpu_ctx,
                    std::slice::from_ref(&gpu_cog),
                    &req,
                )
                .await
                .unwrap();
                let (cpu_bytes, cpu_path) = render_bbox_with_request_and_path(
                    &cpu_ctx,
                    std::slice::from_ref(&cpu_cog),
                    &req,
                )
                .await
                .unwrap();
                assert_eq!(
                    gpu_path,
                    RenderPath::Gpu,
                    "{order_name} step {step} {mode_name} return_mask={return_mask} must use GPU"
                );
                assert_eq!(cpu_path, RenderPath::FusedCpu);

                let (gpu_vals, cpu_vals) = (decode_f32_le(&gpu_bytes), decode_f32_le(&cpu_bytes));
                let label = format!("{order_name}/step{step}/{mode_name}/mask={return_mask}");
                assert_f32_parity(&gpu_vals, &cpu_vals, &label);

                let plane_len = (w * h) as usize;
                for (b_idx, &expected) in expected_bands.iter().enumerate() {
                    let plane = &gpu_vals[b_idx * plane_len..(b_idx + 1) * plane_len];
                    // Opaque pixel (x=2, y=2) is always valid.
                    assert_eq!(
                        plane[2 * w as usize + 2],
                        expected,
                        "{label} band {b_idx} opaque"
                    );
                    // Transparent pixel (x=12, y=2) is NaN under Apply and raw value under Bypass.
                    let right_val = plane[2 * w as usize + 12];
                    if return_mask {
                        assert!(
                            right_val.is_nan(),
                            "{label} band {b_idx} alpha=0 pixel must be NaN under Apply, got {right_val}"
                        );
                    } else {
                        assert_eq!(
                            right_val, expected,
                            "{label} band {b_idx} alpha=0 pixel must preserve raw value under Bypass"
                        );
                    }
                }
            }
        }
    }
}

#[tokio::test]
async fn rotated_and_south_up_bbox_matches_cpu_3337() {
    use cogzilla_io::MemoryByteStore;
    use cogzilla_proj::CrsModel;
    use cogzilla_raster::{Affine2D, SampleType};

    use crate::bbox::{BboxRenderRequest, render_bbox_style_with_ortho_and_affine};
    use crate::plan::{RenderPath, RenderStyle};

    gpu_or_skip!(
        gpu = GpuBackend::try_init_always_exclusive_async(64 * 1024 * 1024).await,
        "rotated bbox parity test"
    );
    let tiff = bytes::Bytes::from(
        cogzilla_tiff::fixture::GeoTiffBuilder::new(96, 96)
            .bounds([0., 0., 96., 96.])
            .epsg(32631)
            .build_typed_f64_fn(SampleType::Uint8, 1, |_, x, y| {
                f64::from((x * 37 + y * 61 + x * y * 7) % 251)
            }),
    );
    let crs = CrsModel::from_epsg(32631).unwrap();
    let style = RenderStyle::SingleBand {
        band_1based: 1,
        rescale: (0., 255.),
        colormap: ColormapName::Grayscale,
    };
    let turned = |deg: f64, kx: f64, ky: f64| {
        let (sin, cos) = deg.to_radians().sin_cos();
        let (a, b, d, e) = (cos * kx, sin * ky, sin * kx, -cos * ky);
        let (c, f) = (48.3 - 8. * (a + b), 47.8 - 8. * (d + e));
        Affine2D { a, b, c, d, e, f }
    };
    let south_up = Affine2D {
        a: 3.,
        b: 0.,
        c: 10.,
        d: 0.,
        e: 3.,
        f: 11.,
    };
    let kernels = [
        ResampleMode::Bilinear,
        ResampleMode::Cubic,
        ResampleMode::Lanczos,
    ];
    let mut cases = vec![(south_up, ResampleMode::Average, false)];
    for mode in kernels {
        // Upsampling keeps the fixed kernel, so the GPU still takes it.
        cases.push((turned(30., 0.5, 0.5), mode, true));
        cases.push((turned(30., 3., 3.), mode, false));
        // The pixel covers 0.95 source pixels, but its edges alone suggest widening.
        cases.push((turned(30., 1.9, 0.5), mode, false));
    }
    for (aff, resample, on_gpu) in cases {
        let corners = [(0., 0.), (16., 0.), (0., 16.), (16., 16.)].map(|(x, y)| aff.forward(x, y));
        let bbox = corners.iter().fold(
            [
                f64::INFINITY,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NEG_INFINITY,
            ],
            |b, &(x, y)| [b[0].min(x), b[1].min(y), b[2].max(x), b[3].max(y)],
        );
        let req = BboxRenderRequest {
            dst_crs: &crs,
            ..BboxRenderRequest::new(bbox, 16, 16, &style, OutputFormat::RawF32)
        }
        .resample(resample);
        let mut planes = Vec::new();
        for slot in [
            crate::gpu::GpuSlot::ready(Arc::clone(&gpu.gpu)),
            crate::gpu::GpuSlot::none(),
        ] {
            let has_gpu = planes.is_empty();
            let store = MemoryByteStore::new();
            store.insert("mem://turned_3337.tif", tiff.clone());
            let ctx = crate::context::TilerContext::new_with_gpu(store, 4 * 1024 * 1024, slot);
            let cogs = [ctx.open_cog("mem://turned_3337.tif").await.unwrap()];
            let (bytes, receipt) =
                render_bbox_style_with_ortho_and_affine(&ctx, &cogs, &req, Some(aff))
                    .await
                    .unwrap();
            assert_eq!(
                receipt.to_render_path() == RenderPath::Gpu,
                has_gpu && on_gpu,
                "{resample} {aff:?}"
            );
            planes.push(decode_f32_le(&bytes));
        }
        for (i, (g, c)) in planes[0].iter().zip(&planes[1]).enumerate() {
            assert!(
                (g - c).abs() < 0.05,
                "{resample} {aff:?} at {i}: {g} vs {c}"
            );
            assert!(
                resample != ResampleMode::Average || c.fract() == 0.,
                "{c} is not an integer"
            );
        }
    }
}

#[test]
fn gpu_backend_shares_jpeg_pipeline_with_coalescer() {
    gpu_or_skip!(
        gpu = GpuBackend::try_init_test(16 * 1024 * 1024),
        "GPU pipeline sharing test"
    );
    let jpeg_guard = gpu.jpeg.lock().expect("jpeg mutex");
    assert!(
        Arc::ptr_eq(gpu.coalescer.jpeg_pipeline(), jpeg_guard.pipeline()),
        "GpuBackend must share a single compiled Arc<JpegDctPipeline> between GpuCoalescer and GpuJpegEncoder"
    );
}

#[test]
fn forced_gpu_enforces_hard_caps_for_9_bands_and_33_scenes() {
    gpu_or_skip!(
        gpu = GpuBackend::try_init_always_fresh(16 * 1024 * 1024),
        "GPU hard-cap test"
    );
    assert_eq!(gpu.policy.override_mode, PolicyOverride::Always);

    // 1. 9 raw bands into weighted zonal expr stats -> hard cap (1..=8) rejects BEFORE PolicyOverride::Always.
    let plane = vec![1.0f32; 64];
    let nine_bands: Vec<&[f32]> = vec![plane.as_slice(); 9];
    let covs = vec![1.0f32; 64];
    let row_areas = vec![1.0f32; 8];
    let band_ids: Vec<u16> = (1..=9).collect();
    let prog = ExprProgram::compile("b1").expect("compile b1");
    let progs: Vec<&ExprProgram> = vec![&prog];
    let cfg = zonal_cfg(&covs, 8, &row_areas);
    let before = gpu.fallback_snapshot();
    assert!(
        gpu.try_reduce_weighted_zonal_expr_stats(&band_ids, &nine_bands, &progs, &cfg)
            .is_none(),
        "9 bands must be declined even under PolicyOverride::Always"
    );
    let after_9_bands = gpu.fallback_snapshot();
    assert_eq!(
        after_9_bands.fallbacks[GpuFallbackReason::Unsupported.index()],
        before.fallbacks[GpuFallbackReason::Unsupported.index()] + 1
    );
    assert_eq!(after_9_bands.policy_declines, before.policy_declines);

    // 2. 33 scenes into mosaic composite -> hard cap (2..=32) rejects BEFORE PolicyOverride::Always.
    let scene = vec![10.0f32; 16 * 16];
    let thirty_three_scenes: Vec<&[f32]> = vec![scene.as_slice(); 33];
    assert!(
        gpu.try_composite_mosaic(&MosaicCompositeRequest {
            width: 16,
            height: 16,
            input: MosaicCompositeInput::Single(&thirty_three_scenes),
            method: Selection::Mean,
            output: MosaicCompositeOutput::F32,
        })
        .is_none(),
        "33 scenes must be declined even under PolicyOverride::Always"
    );
    let after_33_scenes = gpu.fallback_snapshot();
    assert_eq!(
        after_33_scenes.fallbacks[GpuFallbackReason::Unsupported.index()],
        after_9_bands.fallbacks[GpuFallbackReason::Unsupported.index()] + 1
    );
    assert_eq!(after_33_scenes.policy_declines, before.policy_declines);

    // 3. > 4.0x snapped widened scale -> hard cap rejects BEFORE PolicyOverride::Always.
    let u_wide: Vec<f32> = (0..16).map(|i| i as f32 * 5.0).collect();
    let v_wide: Vec<f32> = (0..16).map(|i| i as f32 * 5.0).collect();
    let coords = separable(&u_wide, &v_wide);
    assert!(
        GpuEligibility::resample_widened(ResampleMode::Cubic, &coords).is_err(),
        "5.0x widened scale must be rejected by MAX_GPU_WIDEN_SCALE"
    );
}

#[test]
fn production_gpu_op_routing_records_observable_policy_declines() {
    gpu_or_skip!(
        raw = GpuBackend::try_init_test_fresh(16 * 1024 * 1024),
        "GPU policy decline test"
    );
    let mut backend = Arc::try_unwrap(raw).expect("unique fresh backend");
    backend.policy.override_mode = PolicyOverride::Auto;
    let gpu = Arc::new(backend);

    let decline_idx = GpuPolicyDeclineReason::CpuFasterOrBelowMargin.index();
    let below_idx = GpuFallbackReason::BelowSizeThreshold.index();
    let before = gpu.fallback_snapshot().policy_declines[decline_idx];
    let before_below = gpu.fallback_snapshot().fallbacks[below_idx];

    // 1. 256×256 f32 ramp stays on CPU under Auto (preserving exact `unique` count > 1024 CDF bins).
    let ramp_256: Vec<f32> = (0..(256 * 256)).map(|i| i as f32).collect();
    assert!(
        gpu.try_reduce_f32_stats(&ramp_256, None, 10, None, &[50.0])
            .is_none()
    );
    assert_eq!(
        gpu.fallback_snapshot().fallbacks[below_idx],
        before_below + 1,
        "256x256 stats under Auto must stay on CPU via BelowSizeThreshold"
    );

    // 2. Small 100×100 weighted zonal stats stays on CPU under Auto via deterministic cutoff
    // (never routed through dynamic DispatchPolicy).
    let poly_px = vec![1.0f32; 100 * 100];
    let covs = vec![1.0f32; 100 * 100];
    let row_areas = vec![1.0f32; 100];
    let cfg = zonal_cfg(&covs, 100, &row_areas);
    assert!(
        gpu.try_reduce_weighted_zonal_stats(&[poly_px.as_slice()], &cfg)
            .is_none()
    );
    assert_eq!(
        gpu.fallback_snapshot().fallbacks[below_idx],
        before_below + 2,
        "100x100 weighted zonal stats under Auto must stay on CPU via BelowSizeThreshold"
    );
    assert_eq!(
        gpu.fallback_snapshot().policy_declines[decline_idx],
        before,
        "weighted zonal stats must not use dynamic DispatchPolicy cost routing"
    );

    // 3. Tiny 2-scene simple mosaic -> declined by DispatchPolicy(GpuOp::MosaicSimple).
    let s0 = vec![1.0f32; 64];
    let s1 = vec![2.0f32; 64];
    assert!(
        gpu.try_composite_mosaic(&MosaicCompositeRequest {
            width: 8,
            height: 8,
            input: MosaicCompositeInput::Single(&[s0.as_slice(), s1.as_slice()]),
            method: Selection::First,
            output: MosaicCompositeOutput::F32,
        })
        .is_none()
    );
    let after_mosaic = gpu.fallback_snapshot().policy_declines[decline_idx];
    assert_eq!(
        after_mosaic,
        before + 1,
        "GpuOp::MosaicSimple decline must be recorded"
    );

    // 4. Fused JPEG under Auto uses a deterministic fixed pixel cutoff (1024×1024 unified /
    // 512×512 discrete) so identical tiles always produce identical JPEG bytes/ETags.
    assert!(
        gpu.fused_jpeg_quality(8, 8, OutputFormat::Jpeg { quality: 85 })
            .is_none()
    );
    assert_eq!(
        gpu.fallback_snapshot().fallbacks[below_idx],
        before_below + 3,
        "tiny fused JPEG under Auto must stay on CPU via BelowSizeThreshold"
    );
    assert_eq!(
        gpu.fallback_snapshot().policy_declines[decline_idx],
        after_mosaic,
        "fused JPEG must not flip on dynamic DispatchPolicy load estimates"
    );
    let (fused_w, fused_h) = if gpu.ctx.info.unified_memory {
        (1024, 1024)
    } else {
        (512, 512)
    };
    assert_eq!(
        gpu.fused_jpeg_quality(fused_w, fused_h, OutputFormat::Jpeg { quality: 85 }),
        Some(85),
        "fused JPEG at deterministic Auto cutoff must select GPU"
    );

    // 5. PolicyOverride::Never observes PolicyForcedCpu on Stats, weighted stats, and JPEG,
    // while PolicyOverride::Always overrides the deterministic cutoff.
    let tiny_px = vec![1.0f32; 64];
    let mut override_backend = Arc::try_unwrap(gpu).expect("unique backend");
    override_backend.policy.override_mode = PolicyOverride::Always;
    assert_eq!(
        override_backend.fused_jpeg_quality(8, 8, OutputFormat::Jpeg { quality: 85 }),
        Some(85),
        "PolicyOverride::Always must force fused GPU JPEG even below Auto cutoff"
    );

    override_backend.policy.override_mode = PolicyOverride::Never;
    let forced_cpu_idx = GpuPolicyDeclineReason::PolicyForcedCpu.index();
    let before_never = override_backend.fallback_snapshot().policy_declines[forced_cpu_idx];
    assert!(
        override_backend
            .try_reduce_f32_stats(&tiny_px, None, 10, None, &[50.0])
            .is_none()
    );
    assert_eq!(
        override_backend.fallback_snapshot().policy_declines[forced_cpu_idx],
        before_never + 1,
        "PolicyOverride::Never must decline f32 stats"
    );
    assert!(
        override_backend
            .try_reduce_weighted_zonal_stats(&[poly_px.as_slice()], &cfg)
            .is_none()
    );
    assert_eq!(
        override_backend.fallback_snapshot().policy_declines[forced_cpu_idx],
        before_never + 2,
        "PolicyOverride::Never must decline weighted zonal stats"
    );
    assert!(
        override_backend
            .fused_jpeg_quality(fused_w, fused_h, OutputFormat::Jpeg { quality: 85 })
            .is_none()
    );
    assert_eq!(
        override_backend.fallback_snapshot().policy_declines[forced_cpu_idx],
        before_never + 3,
        "PolicyOverride::Never must decline fused GPU JPEG"
    );
    let tiny_rgba = vec![128u8; 8 * 8 * 4];
    let jpg = override_backend.encode_rgba_output(
        8,
        8,
        &tiny_rgba,
        OutputFormat::Jpeg { quality: 85 },
        false,
    );
    let expected_cpu_jpg = crate::encode::encode_rgba_output(
        8,
        8,
        &tiny_rgba,
        OutputFormat::Jpeg { quality: 85 },
        false,
    );
    assert_eq!(
        jpg, expected_cpu_jpg,
        "CPU JPEG fallback must match active build's CPU encoder output"
    );
    assert_eq!(
        override_backend.fallback_snapshot().policy_declines[forced_cpu_idx],
        before_never + 4,
        "PolicyOverride::Never must decline standalone GPU JPEG"
    );
}

#[tokio::test]
async fn gpu_rgb_applies_zero_scale_with_offset_3109() {
    use cogzilla_io::MemoryByteStore;
    use cogzilla_tiff::fixture::RawTiffBuilder;

    use crate::bbox::{BboxRenderRequest, render_bbox_with_request_and_path};
    use crate::context::TilerContext;
    use crate::plan::RenderPath;

    gpu_or_skip!(
        gpu = GpuBackend::try_init_always_exclusive_async(64 * 1024 * 1024).await,
        "zero scale GPU tile test"
    );

    let tc = cogzilla_proj::TileCoord::new(6, 33, 24);
    let bbox = cogzilla_proj::tile_bounds_3857(tc).to_array();
    let tif = RawTiffBuilder::new(256, 256)
        .bands(3)
        .photometric(2)
        .tiled(256, 256)
        .geo_bbox(3857, bbox)
        .gdal_metadata(
            r#"<GDALMetadata>
            <Item name="SCALE" sample="0" role="scale">2</Item>
            <Item name="SCALE" sample="1" role="scale">0</Item>
            <Item name="SCALE" sample="2" role="scale">-1</Item>
            <Item name="OFFSET" sample="0" role="offset">1</Item>
            <Item name="OFFSET" sample="1" role="offset">70</Item>
            <Item name="OFFSET" sample="2" role="offset">100</Item>
            </GDALMetadata>"#,
        )
        // Vary every band so that interpolation has something to blend.
        .pixels_u8(
            &(0..256 * 256)
                .flat_map(|i| {
                    let (x, y) = (i % 256, i / 256);
                    [(x % 100) as u8, (y % 200) as u8, ((x + y) % 90) as u8]
                })
                .collect::<Vec<_>>(),
        )
        .build();
    let style = crate::test_support::rgb_style([1, 2, 3], [0.0; 3], [255.0; 3]);
    let merc = cogzilla_proj::CrsModel::WEB_MERCATOR;
    // The whole tile, then its middle quarter at twice the source resolution.
    let (dx, dy) = ((bbox[2] - bbox[0]) / 4.0, (bbox[3] - bbox[1]) / 4.0);
    let inner = [bbox[0] + dx, bbox[1] + dy, bbox[2] - dx, bbox[3] - dy];
    for (window, resample) in [
        (bbox, cogzilla_kernel::ResampleMode::Nearest),
        (inner, cogzilla_kernel::ResampleMode::Bilinear),
    ] {
        let req = BboxRenderRequest::new(
            window,
            256,
            256,
            &style,
            cogzilla_kernel::OutputFormat::RawRgba,
        )
        .dst_crs(&merc)
        .resample(resample)
        .unscale(true);
        let mut tiles = Vec::new();
        for (slot, expected_path) in [
            (
                crate::gpu::GpuSlot::ready(std::sync::Arc::clone(&gpu.gpu)),
                RenderPath::Gpu,
            ),
            (crate::gpu::GpuSlot::none(), RenderPath::FusedCpu),
        ] {
            let store = MemoryByteStore::new();
            store.insert("mem://zero-scale-gpu.tif", tif.clone());
            let ctx = TilerContext::new_with_gpu(store, 16 * 1024 * 1024, slot);
            let cogs = [ctx.open_cog("mem://zero-scale-gpu.tif").await.unwrap()];
            let (out, path) = render_bbox_with_request_and_path(&ctx, &cogs, &req)
                .await
                .unwrap();
            assert_eq!(path, expected_path, "{resample}");
            assert_eq!(out.len(), 256 * 256 * 4);
            assert!(
                out.chunks_exact(4).all(|px| px[1] == 70 && px[3] == 255),
                "{resample} {expected_path:?}"
            );
            tiles.push(out);
        }
        assert!(
            tiles[0]
                .iter()
                .zip(tiles[1].iter())
                .all(|(g, c)| g.abs_diff(*c) <= 1),
            "{resample}"
        );
    }
}
