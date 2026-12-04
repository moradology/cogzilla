use super::super::*;
use cogzilla_codec::{BandData, BlockStats, DecodedBand};
use cogzilla_gpu::CoalescedOutput;
use cogzilla_kernel::expr_vm::Op;
use cogzilla_kernel::{ColormapName, ExprProgram, RgbStyle, sample_cubic};

#[test]
fn multiblock_u16_stitch_and_crop_matches_cpu() {
    let Some(gpu) = GpuBackend::try_init_test(64 * 1024 * 1024) else {
        eprintln!("skipping GPU multi-block test (no adapter)");
        return;
    };

    // 2x2 grid of 256x256 U16 blocks = 512x512 virtual raster
    let tw = 256u32;
    let th = 256u32;
    let mut bands = Vec::new();
    for ty in 0..2u32 {
        for tx in 0..2u32 {
            let mut data = vec![0u16; (tw * th) as usize];
            for y in 0..th {
                for x in 0..tw {
                    let gx = tx * tw + x;
                    let gy = ty * th + y;
                    data[(y * tw + x) as usize] = (500 + (gx * 2 + gy * 3) % 2000) as u16;
                }
            }
            bands.push(DecodedBand {
                data: BandData::U16 { data: data.into_boxed_slice(), nodata: None },
                width: tw,
                height: th,
                stats: BlockStats {
                    all_nodata: false,
                    no_nodata: true,
                    min: 500.0,
                    max: 2500.0,
                },
            });
        }
    }
    let refs: Vec<Option<&DecodedBand>> = bands.iter().map(Some).collect();
    let src = BandSource::new(512, 512, tw, th, 0, 0, 2, 2, &refs);

    // Force GPU via 1024x1024 Lanczos3 crop spanning all 4 blocks
    let n = 1024usize;
    let u_coords: Vec<f32> = (0..n).map(|i| 4.0 + i as f32 * (504.0 / n as f32)).collect();
    let v_coords: Vec<f32> = (0..n).map(|i| 4.0 + i as f32 * (504.0 / n as f32)).collect();
    let style = SingleBandStyle {
        rescale_min: 500.0,
        rescale_max: 2500.0,
        colormap: ColormapName::Viridis,
        resample: ResampleMode::Cubic,
        format: OutputFormat::RawRgba,
    };

    // Verify stitch matches BandSource::sample_inbounds at block boundaries
    let (stitched, bc, br, sw, sh) = stitch_band_source(&src).unwrap();
    assert_eq!((bc, br, sw, sh), (0, 0, 512, 512));
    for &(x, y) in &[(0u32, 0u32), (255, 255), (256, 256), (511, 511)] {
        assert_eq!(stitched[(y * sw + x) as usize], src.sample_inbounds(x, y));
    }

    // Verify GPU RawRgba crop output against CPU sample_cubic on a 1024x1024 crop
    if let Some(rgba) = gpu.try_render_bbox_single_band_with_lut(
        GpuBackend::cog_slab_key(99, 0, DecodeMask::Apply, 0, &src),
        BboxCoordSource::Separable {
            u: &u_coords,
            v: &v_coords,
        },
        &src,
        StyledOutput {
            style: &style,
            rgb_lut: &style.colormap.lut().rgb,
            return_mask: true,
        },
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
                for ch in 0..3 {
                    max_diff = max_diff.max((lut.rgb[ci][ch] as i32 - rgba[off + ch] as i32).abs());
                }
            }
        }
        assert!(max_diff <= 4, "multi-block U16 crop max channel diff {max_diff} > 4");
    }
}

#[test]
fn gpu_expr_vm_translator_and_render_match_cpu() {
    let prog = ExprProgram::compile("db(b1)-db(b2)+sqrt(b3)").unwrap();
    let instrs = GpuBackend::compile_expr_to_gpu(&prog).expect("should translate to GPU VM");
    assert_eq!(instrs.len(), prog.ops.len());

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
        ("median(b1, b2, b3)", GpuExprFallback::UnsupportedOp(Op::Median(3))),
        ("std(b1, b2, b3)", GpuExprFallback::UnsupportedOp(Op::Std(3))),
        ("var(b1, b2, b3)", GpuExprFallback::UnsupportedOp(Op::Var(3))),
        ("isfinite(b1)", GpuExprFallback::UnsupportedOp(Op::IsFinite)),
        ("focal_max(b1, 2)", GpuExprFallback::SpatialHalo { halo_pixels: 2 }),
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
}

#[test]
fn gpu_expr_vm_pilot_ops_match_cpu_and_independent_oracles() {
    let Some(gpu) = GpuBackend::try_init_test(64 * 1024 * 1024) else {
        eprintln!("skipping GPU pilot expr parity test (no adapter)");
        return;
    };

    // Build a 16x16 slab containing both declaration-driven `PILOT_OPS` inputs and independent
    // literal edge cases (signed zeros, sqrt(-1), ~bitand bool vs int, 2^32, fractional).
    let w = 16u32;
    let h = 16u32;
    let n = (w * h) as usize;
    let mut b1_vals = vec![4.0f32; n];
    let mut b2_vals = vec![3.0f32; n];

    // Fixed independent edge-case pixels at indices 0..12:
    //  0: (+0, -0)        -> arctan2 = +pi
    //  1: (-0, -0)        -> arctan2 = -pi
    //  2: (+0, +0)        -> arctan2 = +0
    //  3: (-0, +0)        -> arctan2 = -0
    //  4: (-1, 2)         -> sqrt = NaN
    //  5: (NaN, 1)        -> sqrt/arctan2/bitand = NaN
    //  6: (1, 1)          -> ~bitand(b1>0, b2>0) = 0
    //  7: (6, 3)          -> ~bitand(b1, b2) = -3
    //  8: (7, 1.5)        -> bitand = 1
    //  9: (2^32, 2^32)    -> bitand = NaN
    // 10: (1, 0)          -> ~bitand(b1>0, b2>0) = 1
    // 11: (1, 3)          -> ~bitand(b1>0, b2) = -2
    let fixed: [(f32, f32); 12] = [
        (0.0, -0.0),
        (-0.0, -0.0),
        (0.0, 0.0),
        (-0.0, 0.0),
        (-1.0, 2.0),
        (f32::NAN, 1.0),
        (1.0, 1.0),
        (6.0, 3.0),
        (7.0, 1.5),
        (4_294_967_296.0, 4_294_967_296.0),
        (1.0, 0.0),
        (1.0, 3.0),
    ];
    for (idx, &(x, y)) in fixed.iter().enumerate() {
        b1_vals[idx] = x;
        b2_vals[idx] = y;
    }
    let mut cursor = fixed.len();
    for meta in cogzilla_kernel::expr_ops::PILOT_OPS {
        for case in meta.parity_inputs {
            if cursor < n {
                b1_vals[cursor] = case.bands[0] as f32;
                b2_vals[cursor] = case.bands.get(1).copied().unwrap_or(0.0) as f32;
                cursor += 1;
            }
        }
    }

    let slab = Arc::new(
        cogzilla_gpu::GpuMultiBandSlab::upload_bands(
            &gpu.ctx.device,
            &[b1_vals.as_slice(), b2_vals.as_slice()],
            w,
            h,
            w,
        )
        .unwrap(),
    );
    let u: Vec<f32> = (0..w).map(|x| x as f32).collect();
    let v: Vec<f32> = (0..h).map(|y| y as f32).collect();

    let eval_gpu = |expr: &str| -> (ExprProgram, Vec<f32>) {
        let prog = ExprProgram::compile(expr).unwrap();
        let mut instrs = GpuBackend::compile_expr_to_gpu(&prog).unwrap();
        for ins in &mut instrs {
            if ins.opcode == Op::LoadBand(0).wire_opcode().unwrap() {
                ins.imm_u32 = (prog.used_bands[ins.imm_u32 as usize] - 1) as u32;
            }
        }
        let bytes = gpu
            .coalescer
            .submit(CoalescedJob::Expr {
                slab: Arc::clone(&slab),
                plan: OwnedCoordPlan::Separable1D {
                    u: u.clone(),
                    v: v.clone(),
                },
                mode: map_resample(ResampleMode::Nearest).unwrap(),
                instrs,
                rescale_min: 0.0,
                rescale_max: 1.0,
                lut_u32: [0u32; 256],
                output: CoalescedOutput::RawF32,
            })
            .unwrap_or_else(|e| panic!("GPU failed to render `{expr}`: {e}"));
        let vals: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        (prog, vals)
    };

    // Derive expressions for every declared pilot op (canonical name + TileF32 aliases),
    // alongside independent literal-oracle expressions.
    let mut exprs: Vec<String> = Vec::new();
    for meta in cogzilla_kernel::expr_ops::PILOT_OPS {
        let fmt_call = |name: &str| match meta.arity {
            1 => format!("{name}(b1)"),
            2 => format!("{name}(b1, b2)"),
            a => panic!("unexpected arity {a} for {name}"),
        };
        exprs.push(fmt_call(meta.canonical_name));
        for &alias in meta.tile_aliases {
            exprs.push(fmt_call(alias));
        }
    }
    for extra in [
        "sqrt(-1)",
        "~bitand(b1 > 0, b2 > 0)",
        "~bitand(b1, b2)",
        "~bitand(b1 > 0, b2)",
    ] {
        exprs.push(extra.to_string());
    }

    for expr in &exprs {
        let expr = expr.as_str();
        let (prog, gpu_vals) = eval_gpu(expr);
        for i in 0..n {
            let cpu = prog.eval_by_band(&[b1_vals[i], b2_vals[i]]);
            let g = gpu_vals[i];
            if cpu.is_nan() {
                assert!(g.is_nan(), "`{expr}` px {i}: expected NaN, got {g}");
            } else if cpu == 0.0 || cpu.is_infinite() {
                assert_eq!(
                    g.to_bits(),
                    cpu.to_bits(),
                    "`{expr}` px {i}: gpu={g} ({:#x}) vs cpu={cpu} ({:#x}) (b1={}, b2={})",
                    g.to_bits(),
                    cpu.to_bits(),
                    b1_vals[i],
                    b2_vals[i]
                );
            } else {
                let tol = 1e-5 * cpu.abs().max(1.0);
                assert!(
                    (g - cpu).abs() <= tol,
                    "`{expr}` px {i}: gpu={g} vs cpu={cpu} (b1={}, b2={})",
                    b1_vals[i],
                    b2_vals[i]
                );
            }
        }

        // Independent literal-oracle assertions on the raw GPU output.
        match expr {
            "sqrt(b1)" => {
                assert!(gpu_vals[4].is_nan(), "GPU sqrt(-1) must be NaN");
                assert!(gpu_vals[5].is_nan(), "GPU sqrt(NaN) must be NaN");
            }
            "sqrt(-1)" => {
                assert!(gpu_vals[0].is_nan(), "GPU literal sqrt(-1) must be NaN");
            }
            "arctan2(b1, b2)" | "atan2(b1, b2)" => {
                assert_eq!(gpu_vals[0].to_bits(), core::f32::consts::PI.to_bits());
                assert_eq!(gpu_vals[1].to_bits(), (-core::f32::consts::PI).to_bits());
                assert_eq!(gpu_vals[2].to_bits(), 0.0f32.to_bits());
                assert_eq!(gpu_vals[3].to_bits(), (-0.0f32).to_bits());
            }
            "bitand(b1, b2)" => {
                assert_eq!(gpu_vals[8], 1.0);
                assert!(gpu_vals[9].is_nan());
            }
            "~bitand(b1 > 0, b2 > 0)" => {
                assert_eq!(gpu_vals[6], 0.0);
                assert_eq!(gpu_vals[10], 1.0);
            }
            "~bitand(b1, b2)" => {
                assert_eq!(gpu_vals[7], -3.0);
            }
            "~bitand(b1 > 0, b2)" => {
                assert_eq!(gpu_vals[11], -2.0);
            }
            _ => {}
        }
    }
}

#[test]
fn gpu_expr_vm_scalar_opcodes_match_cpu_numerically() {
    let Some(gpu) = GpuBackend::try_init_test(64 * 1024 * 1024) else {
        eprintln!("skipping GPU expr parity test (no adapter)");
        return;
    };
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
    let edge_b1 = [
        f32::NAN, 0.0, 0.0, -0.0, -0.0, -1.0, 1.5, -1.5, 1e-5, -1e-5, 0.0, -0.0, -0.0, 1.0, -1.0,
    ];
    let edge_b2 = [
        1.0, 0.0, -0.0, 0.0, -0.0, 2.0, f32::NAN, -2.5, 1e-5, -1e-5, -1.0, -1.0, 1.0, -0.0, -0.0,
    ];
    for (idx, (&x, &y)) in edge_b1.iter().zip(edge_b2.iter()).enumerate() {
        b1_vals[idx] = x;
        b2_vals[idx] = y;
    }
    let slab = Arc::new(
        cogzilla_gpu::GpuMultiBandSlab::upload_bands(
            &gpu.ctx.device,
            &[b1_vals.as_slice(), b2_vals.as_slice()],
            w,
            h,
            w,
        )
        .unwrap(),
    );

    let u: Vec<f32> = (0..w).map(|x| x as f32).collect();
    let v: Vec<f32> = (0..h).map(|y| y as f32).collect();

    for expr in [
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
    ] {
        let prog = ExprProgram::compile(expr).unwrap();
        let mut instrs = GpuBackend::compile_expr_to_gpu(&prog).unwrap();
        // Map prog.used_bands slots directly into our 2-band slab (b1 -> 0, b2 -> 1)
        for ins in &mut instrs {
            if ins.opcode == Op::LoadBand(0).wire_opcode().unwrap() {
                ins.imm_u32 = (prog.used_bands[ins.imm_u32 as usize] - 1) as u32;
            }
        }
        let gpu_bytes = gpu
            .coalescer
            .submit(CoalescedJob::Expr {
                slab: Arc::clone(&slab),
                plan: OwnedCoordPlan::Separable1D {
                    u: u.clone(),
                    v: v.clone(),
                },
                mode: map_resample(ResampleMode::Nearest).unwrap(),
                instrs,
                rescale_min: 0.0,
                rescale_max: 1.0,
                lut_u32: [0u32; 256],
                output: CoalescedOutput::RawF32,
            })
            .unwrap_or_else(|e| panic!("GPU failed to render {expr}: {e}"));
        let gpu_f32: Vec<f32> = gpu_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let mut max_err = 0.0f32;
        for i in 0..n {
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
        // Mesa Lavapipe's SPIR-V GLSL.std.450 Asin/Acos polynomial approximation has
        // max error ~2.2e-4 near |x| = 0.8; keep 1e-4 for all other scalar opcodes.
        let tol = if expr.starts_with("arcsin") || expr.starts_with("arccos") {
            5e-4
        } else {
            1e-4
        };
        assert!(
            max_err < tol,
            "{expr}: CPU vs GPU max_err={max_err} exceeded {tol}"
        );
    }
}

#[test]
fn gpu_expr_vm_bitwise_qa_matches_cpu() {
    let Some(gpu) = GpuBackend::try_init_test(64 * 1024 * 1024) else {
        eprintln!("skipping GPU QA bitwise parity test (no adapter)");
        return;
    };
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
    let slab = Arc::new(
        cogzilla_gpu::GpuMultiBandSlab::upload_bands(
            &gpu.ctx.device,
            &[b1_vals.as_slice(), b2_vals.as_slice()],
            w,
            h,
            w,
        )
        .unwrap(),
    );
    let u: Vec<f32> = (0..w).map(|x| x as f32).collect();
    let v: Vec<f32> = (0..h).map(|y| y as f32).collect();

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
        let prog = ExprProgram::compile(expr).unwrap();
        let mut instrs = GpuBackend::compile_expr_to_gpu(&prog).unwrap();
        for ins in &mut instrs {
            if ins.opcode == Op::LoadBand(0).wire_opcode().unwrap() {
                ins.imm_u32 = (prog.used_bands[ins.imm_u32 as usize] - 1) as u32;
            }
        }
        let gpu_bytes = gpu
            .coalescer
            .submit(CoalescedJob::Expr {
                slab: Arc::clone(&slab),
                plan: OwnedCoordPlan::Separable1D {
                    u: u.clone(),
                    v: v.clone(),
                },
                mode: map_resample(ResampleMode::Nearest).unwrap(),
                instrs,
                rescale_min: 0.0,
                rescale_max: 1.0,
                lut_u32: [0u32; 256],
                output: CoalescedOutput::RawF32,
            })
            .unwrap_or_else(|e| panic!("GPU failed to render {expr}: {e}"));
        let gpu_f32: Vec<f32> = gpu_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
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
    let Some(gpu) = GpuBackend::try_init_test(64 * 1024 * 1024) else {
        eprintln!("skipping GPU bbox Exact2D test (no adapter)");
        return;
    };

    let w = 256u32;
    let h = 256u32;
    let mut vals = vec![0u16; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            vals[(y * w + x) as usize] = (100.0
                + 50.0 * (x as f32 * 0.04).sin()
                + 40.0 * (y as f32 * 0.05).cos()) as u16;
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
            max: 200.0,
        },
    };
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
    if let Some(rgba) = gpu.try_render_bbox_single_band_with_lut(
        GpuBackend::cog_slab_key(777, 0, DecodeMask::Apply, 0, &src),
        BboxCoordSource::Exact2D {
            dst_w,
            dst_h,
            u_map: &u_map,
            v_map: &v_map,
        },
        &src,
        StyledOutput {
            style: &style,
            rgb_lut: &style.colormap.lut().rgb,
            return_mask: true,
        },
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
                    let v = cogzilla_kernel::sample_general_scaled(
                        &src,
                        u_map[i],
                        v_map[i],
                        1.0,
                        1.0,
                        ResampleMode::Lanczos,
                    );
                    let ci = (v * inv255).clamp(0.0, 255.0) as usize;
                    for ch in 0..3 {
                        max_diff = max_diff.max((lut.rgb[ci][ch] as i32 - rgba[off + ch] as i32).abs());
                    }
                    checked_inside += 1;
                }
            }
        }
        assert!(checked_inside > 100 && checked_outside > 50);
        assert!(max_diff <= 4, "Exact2D masked bbox max channel diff {max_diff} > 4");
    }
}

#[test]
fn rgb_color_formula_and_multiband_cache_match_cpu() {
    let Some(gpu) = GpuBackend::try_init_test_exclusive(64 * 1024 * 1024) else {
        eprintln!("skipping GPU RGB color_formula test (no adapter)");
        return;
    };
    let cf = ColorFormula::parse("Gamma RGB 1.5 Sigmoidal RGB 15 0.35 Saturation 1.2").unwrap();
    assert!(cf.as_lut_then_saturation().is_some());
    // Multi-stage post-saturation LUT must fall back cleanly to CPU
    let cf_complex = ColorFormula::parse("Saturation 1.2 Gamma RGB 1.5").unwrap();
    assert!(cf_complex.as_lut_then_saturation().is_none());

    let w = 256u32;
    let h = 256u32;
    let mk_band = |offset: f32| -> DecodedBand {
        let mut vals = vec![0u16; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                vals[(y * w + x) as usize] = (offset
                    + 400.0 * (x as f32 * 0.03).sin()
                    + 300.0 * (y as f32 * 0.04).cos())
                    .max(0.0) as u16;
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
                max: 2000.0,
            },
        }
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
    let u_coords: Vec<f32> = (0..n).map(|i| 4.0 + (i as f32 / n as f32) * 246.0).collect();
    let v_coords: Vec<f32> = (0..n).map(|i| 4.0 + (i as f32 / n as f32) * 246.0).collect();
    let style = RgbStyle {
        rescale_min: [0.0; 3],
        rescale_max: [2000.0; 3],
        resample: ResampleMode::Lanczos,
        format: OutputFormat::RawRgba,
    };
    let key = GpuBackend::multiband_key(999, 0, DecodeMask::Apply, &[1, 2, 3], &srcs);
    assert!(key.is_some());

    // First call populates multi_slab_cache; second call hits VRAM cache with 0 upload
    let rgb_opts = RgbRenderOpts {
        style: &style,
        lupton: None,
        color_formula: Some(&cf),
    };
    let first = gpu.try_render_bbox_rgb(
        key,
        BboxCoordSource::Separable {
            u: &u_coords,
            v: &v_coords,
        },
        &srcs,
        rgb_opts,
        true,
    );
    if let Some(rgba1) = first {
        let st1 = gpu.multi_slab_cache.stats();
        assert_eq!(st1.entries, 1);
        let rgba2 = gpu
            .try_render_bbox_rgb(
                key,
                BboxCoordSource::Separable {
                    u: &u_coords,
                    v: &v_coords,
                },
                &srcs,
                rgb_opts,
                true,
            )
            .expect("warm cached RGB render should use GPU");
        assert_eq!(rgba1, rgba2, "cached multi-band slab output must be bit-identical");
        assert!(gpu.multi_slab_cache.stats().hits >= 1);

        let inv = 255.0 / 2000.0;
        let mut max_diff = 0i32;
        for py in (0..n).step_by(19) {
            for px in (0..n).step_by(19) {
                let sr = cogzilla_kernel::sample_general_scaled(
                    &srcs[0], u_coords[px], v_coords[py], 1.0, 1.0, ResampleMode::Lanczos,
                );
                let sg = cogzilla_kernel::sample_general_scaled(
                    &srcs[1], u_coords[px], v_coords[py], 1.0, 1.0, ResampleMode::Lanczos,
                );
                let sb = cogzilla_kernel::sample_general_scaled(
                    &srcs[2], u_coords[px], v_coords[py], 1.0, 1.0, ResampleMode::Lanczos,
                );
                let (cr, cg, cb) = cf.apply_rgb(
                    (sr * inv).clamp(0.0, 255.0) as u8,
                    (sg * inv).clamp(0.0, 255.0) as u8,
                    (sb * inv).clamp(0.0, 255.0) as u8,
                );
                let off = (py * n + px) * 4;
                assert_eq!(rgba1[off + 3], 255);
                max_diff = max_diff
                    .max((cr as i32 - rgba1[off] as i32).abs())
                    .max((cg as i32 - rgba1[off + 1] as i32).abs())
                    .max((cb as i32 - rgba1[off + 2] as i32).abs());
            }
        }
        assert!(max_diff <= 4, "RGB ColorFormula max channel diff {max_diff} > 4");
    }
}

#[test]
fn mosaic_median_and_styled_match_cpu() {
    let Some(gpu) = GpuBackend::try_init_test(64 * 1024 * 1024) else {
        eprintln!("skipping GPU mosaic test (no adapter)");
        return;
    };

    let w = 512u32;
    let h = 512u32;
    let n_px = (w * h) as usize;
    let n_scenes = 12usize;
    let mut scenes: Vec<Vec<f32>> = Vec::with_capacity(n_scenes);
    for s in 0..n_scenes {
        let mut plane = vec![f32::NAN; n_px];
        for i in 0..n_px {
            // Sprinkle 15% nodata holes across scenes
            if (i + s * 37) % 7 != 0 {
                plane[i] = 100.0
                    + 50.0 * ((i as f32) * 0.001 + (s as f32) * 0.7).sin()
                    + (s as f32) * 8.0;
            }
        }
        scenes.push(plane);
    }
    let refs: Vec<&[f32]> = scenes.iter().map(Vec::as_slice).collect();

    if let Some(gpu_med) = gpu
        .try_composite_mosaic(&MosaicCompositeRequest {
            width: w,
            height: h,
            input: MosaicCompositeInput::Single(&refs),
            method: GpuPixelSelection::Median,
            output: MosaicCompositeOutput::F32,
        })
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
        assert!(max_err < 1e-4, "GPU mosaic median max err {max_err} >= 1e-4");
    }

    if let Some(png) = gpu
        .try_composite_mosaic(&MosaicCompositeRequest {
            width: w,
            height: h,
            input: MosaicCompositeInput::Single(&refs),
            method: GpuPixelSelection::Median,
            output: MosaicCompositeOutput::Styled {
                rescale: (50.0, 250.0),
                colormap: ColormapName::Viridis,
                format: OutputFormat::Png,
                return_mask: true,
            },
        })
        .and_then(MosaicCompositeResult::into_bytes)
    {
        assert!(png.starts_with(b"\x89PNG"), "fused mosaic styled output must be valid PNG");
    }

    // 1-pass fused Mosaic -> GPU JPEG
    if let Some(jpg) = gpu
        .try_composite_mosaic(&MosaicCompositeRequest {
            width: w,
            height: h,
            input: MosaicCompositeInput::Single(&refs),
            method: GpuPixelSelection::Median,
            output: MosaicCompositeOutput::Styled {
                rescale: (50.0, 250.0),
                colormap: ColormapName::Viridis,
                format: OutputFormat::Jpeg { quality: 85 },
                return_mask: false,
            },
        })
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
        gpu.try_composite_mosaic(&MosaicCompositeRequest {
            width: w,
            height: h,
            input: MosaicCompositeInput::Single(&refs),
            method: GpuPixelSelection::Median,
            output: MosaicCompositeOutput::F32,
        })
        .and_then(MosaicCompositeResult::into_f32),
        gpu.try_composite_mosaic(&MosaicCompositeRequest {
            width: w,
            height: h,
            input: MosaicCompositeInput::Bands(&band_planes),
            method: GpuPixelSelection::Median,
            output: MosaicCompositeOutput::F32,
        })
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
        .try_composite_mosaic(&MosaicCompositeRequest {
            width: w,
            height: h,
            input: MosaicCompositeInput::Rgb(&rgb_planes),
            method: GpuPixelSelection::Median,
            output: MosaicCompositeOutput::RgbStyled {
                rescale_min: [50.0, 50.0, 50.0],
                rescale_max: [250.0, 250.0, 250.0],
                format: OutputFormat::Jpeg { quality: 85 },
                return_mask: false,
            },
        })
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
    let named: Vec<(&str, ColormapName)> = vec![
        ("Viridis", ColormapName::Viridis),
        ("Magma", ColormapName::Magma),
        ("Plasma", ColormapName::Plasma),
        ("Inferno", ColormapName::Inferno),
        ("Turbo", ColormapName::Turbo),
        ("Terrain", ColormapName::Terrain),
        ("Coolwarm", ColormapName::Coolwarm),
        ("Ndvi/RdYlGn", ColormapName::Ndvi),
        ("Grayscale", ColormapName::Grayscale),
        ("gray", ColormapName::from_str_opt("gray").unwrap()),
        ("spectral", ColormapName::from_str_opt("spectral").unwrap()),
        ("jet", ColormapName::from_str_opt("jet").unwrap()),
        ("cividis", ColormapName::from_str_opt("cividis").unwrap()),
        ("bwr", ColormapName::from_str_opt("bwr").unwrap()),
    ];

    for (label, cmap) in named {
        let lut = cmap.lut();
        let (cpu_plte, _) = lut.nodata_plte();
        let gpu_plte = build_plte_nodata(&lut.rgb);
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
    let Some(gpu) = GpuBackend::try_init_always(64 * 1024 * 1024) else {
        eprintln!("skipping GPU indexed-PNG parity test (no adapter)");
        return;
    };

    const N: usize = 256;
    let w = N as u32;
    let h = N as u32;
    let mut slab = cogzilla_codec::AlignedF32Slab::filled(N * N, 0.0);
    let data = slab.as_mut_slice();
    for y in 0..N {
        for x in 0..N {
            // Mix finite gradient values with nodata (NaN) pixels in border and interior patches.
            let is_nodata = x < 8 || y < 8 || ((x / 32 + y / 32) % 5 == 0 && x % 32 < 12);
            data[y * N + x] = if is_nodata {
                f32::NAN
            } else {
                (x as f32 * 0.5 + y as f32 * 0.5) / (N as f32 - 1.0) * 1000.0
            };
        }
    }
    let band = DecodedBand {
        width: w,
        height: h,
        data: BandData::F32(slab),
        stats: BlockStats {
            all_nodata: false,
            no_nodata: false,
            min: 0.0,
            max: 1000.0,
        },
    };
    let blocks = [Some(&band)];
    let src = BandSource::new(w, h, w, h, 0, 0, 1, 1, &blocks);

    let mut u_arr = [0.0f32; N];
    let mut v_arr = [0.0f32; N];
    for i in 0..N {
        u_arr[i] = i as f32;
        v_arr[i] = i as f32;
    }
    let plan = cogzilla_proj::CoordPlan::Separable1D {
        u: Box::new(u_arr),
        v: Box::new(v_arr),
        all_in_bounds: true,
        src_min_col: 0,
        src_max_col: (w - 1) as i32,
        src_min_row: 0,
        src_max_row: (h - 1) as i32,
    };

    for cmap in [
        ColormapName::Viridis,
        ColormapName::Plasma,
        ColormapName::Terrain,
        ColormapName::Ndvi,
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
            .try_render_bbox_single_band_with_lut(
                GpuBackend::cog_slab_key(878, 0, DecodeMask::Apply, 0, &src),
                BboxCoordSource::Separable {
                    u: &u_arr,
                    v: &v_arr,
                },
                &src,
                StyledOutput {
                    style: &style,
                    rgb_lut: &lut.rgb,
                    return_mask: true,
                },
            )
            .expect("GPU must render indexed PNG when policy is Always");

        // 1. Both PNGs must carry bit-identical PLTE and tRNS chunks.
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
                for ch in 0..3 {
                    let d = (gpu_rgba[off + ch] as i32 - cpu_rgba[off + ch] as i32).abs();
                    max_rgb_diff = max_rgb_diff.max(d);
                }
            }
        }
        assert!(nodata_count > 0 && valid_count > 0);
        assert!(
            max_rgb_diff <= 6,
            "GPU vs CPU indexed-PNG max RGB diff {max_rgb_diff} > 6 for {cmap}"
        );
    }
}

#[test]
fn gpu_expr_vm_integer_exact_ops_match_cpu_1284() {
    let Some(gpu) = GpuBackend::try_init_always(64 * 1024 * 1024) else {
        eprintln!("skipping GPU expr integer-exact parity test (no adapter)");
        return;
    };

    // 1. Exhaustive int16 sweep (-32768..=32767) in a 256x256 slab: covers b1 = -2989 and b1 = 32767.
    let w = 256u32;
    let h = 256u32;
    let n = (w * h) as usize;
    let i16_vals: Vec<f32> = (0..n).map(|i| (i as i32 - 32768) as f32).collect();
    let slab_i16 = Arc::new(
        cogzilla_gpu::GpuMultiBandSlab::upload_bands(
            &gpu.ctx.device,
            &[i16_vals.as_slice()],
            w,
            h,
            w,
        )
        .unwrap(),
    );
    let u256: Vec<f32> = (0..w).map(|x| x as f32).collect();
    let v256: Vec<f32> = (0..h).map(|y| y as f32).collect();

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
        let prog = ExprProgram::compile(expr).unwrap();
        let instrs = GpuBackend::compile_expr_to_gpu(&prog).unwrap();
        let gpu_bytes = gpu
            .coalescer
            .submit(CoalescedJob::Expr {
                slab: Arc::clone(&slab_i16),
                plan: OwnedCoordPlan::Separable1D {
                    u: u256.clone(),
                    v: v256.clone(),
                },
                mode: map_resample(ResampleMode::Nearest).unwrap(),
                instrs,
                rescale_min: 0.0,
                rescale_max: 1.0,
                lut_u32: [0u32; 256],
                output: CoalescedOutput::RawF32,
            })
            .unwrap_or_else(|e| panic!("GPU failed to render {expr}: {e}"));
        let gpu_f32: Vec<f32> = gpu_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        for i in 0..n {
            let cpu_v = prog.eval(&[i16_vals[i]]);
            let gpu_v = gpu_f32[i];
            if cpu_v.is_nan() {
                assert!(gpu_v.is_nan(), "{expr} b1={}: cpu=NaN gpu={gpu_v}", i16_vals[i]);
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
    let slab_edge = Arc::new(
        cogzilla_gpu::GpuMultiBandSlab::upload_bands(
            &gpu.ctx.device,
            &[edge_vals.as_slice()],
            ew,
            eh,
            ew,
        )
        .unwrap(),
    );
    let u32_c: Vec<f32> = (0..ew).map(|x| x as f32).collect();
    let v32_c: Vec<f32> = (0..eh).map(|y| y as f32).collect();

    for expr in ["b1%7", "b1%-7", "b1%3", "b1%256", "floor(b1/7)", "b1**2"] {
        let prog = ExprProgram::compile(expr).unwrap();
        let instrs = GpuBackend::compile_expr_to_gpu(&prog).unwrap();
        let gpu_bytes = gpu
            .coalescer
            .submit(CoalescedJob::Expr {
                slab: Arc::clone(&slab_edge),
                plan: OwnedCoordPlan::Separable1D {
                    u: u32_c.clone(),
                    v: v32_c.clone(),
                },
                mode: map_resample(ResampleMode::Nearest).unwrap(),
                instrs,
                rescale_min: 0.0,
                rescale_max: 1.0,
                lut_u32: [0u32; 256],
                output: CoalescedOutput::RawF32,
            })
            .unwrap_or_else(|e| panic!("GPU failed to render {expr}: {e}"));
        let gpu_f32: Vec<f32> = gpu_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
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
    let Some(gpu) = GpuBackend::try_init_always_async(64 * 1024 * 1024).await else {
        eprintln!("skipping Zarr .tif GPU-vs-CPU parity test (no adapter)");
        return;
    };

    let build_2x2_v3 = |dtype: &str, fill: &str, raw: Vec<u8>| {
        let mut store = cogzilla_zarr::MemoryStore::new();
        store.insert(
            "zarr.json",
            br#"{"zarr_format":3,"node_type":"group","attributes":{}}"#.to_vec(),
        );
        let data_json = format!(
            r#"{{
                "zarr_format": 3,
                "node_type": "array",
                "shape": [2, 2],
                "data_type": "{dtype}",
                "chunk_grid": {{"name": "regular", "configuration": {{"chunk_shape": [2, 2]}}}},
                "chunk_key_encoding": {{"name": "default"}},
                "fill_value": {fill},
                "codecs": [{{"name": "bytes", "configuration": {{"endian": "little"}}}}],
                "dimension_names": ["y", "x"],
                "attributes": {{}}
            }}"#
        );
        store.insert("data/zarr.json", data_json.into_bytes());
        store.insert("data/c/0/0", raw);
        let y_json = r#"{
            "zarr_format": 3,
            "node_type": "array",
            "shape": [2],
            "data_type": "float64",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2]}},
            "chunk_key_encoding": {"name": "default"},
            "fill_value": "NaN",
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "dimension_names": ["y"],
            "attributes": {"standard_name": "latitude", "units": "degrees_north"}
        }"#;
        store.insert("y/zarr.json", y_json.as_bytes().to_vec());
        store.insert(
            "y/c/0",
            [1.5f64, 0.5f64]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        );
        let x_json = r#"{
            "zarr_format": 3,
            "node_type": "array",
            "shape": [2],
            "data_type": "float64",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2]}},
            "chunk_key_encoding": {"name": "default"},
            "fill_value": "NaN",
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "dimension_names": ["x"],
            "attributes": {"standard_name": "longitude", "units": "degrees_east"}
        }"#;
        store.insert("x/zarr.json", x_json.as_bytes().to_vec());
        store.insert(
            "x/c/0",
            [0.5f64, 1.5f64]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        );
        store
    };

    let cases: [(&str, &str, Vec<u8>, cogzilla_raster::SampleType); 3] = [
        ("uint8", "0", vec![0u8, 42, 128, 255], cogzilla_raster::SampleType::Uint8),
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
        let store = build_2x2_v3(dtype, fill, raw);
        let hier = cogzilla_zarr::ZarrHierarchy::open(&store).await.unwrap();
        let group = hier.group(None).unwrap();
        let sel_var = cogzilla_zarr::select_variable(&hier, None, Some("data")).unwrap();
        let geo = cogzilla_zarr::resolve_geo(&store, &group, sel_var.meta)
            .await
            .unwrap();
        let caches = crate::zarr::ZarrCaches::new();

        for return_mask in [true, false] {
            let opts = crate::zarr::ZarrRenderOpts {
                resample: ResampleMode::Nearest,
                return_mask,
                ..crate::zarr::ZarrRenderOpts::default()
            };
            let (cpu_tif, cpu_path) =
                crate::zarr::render::render_zarr_coords_to_bytes_with_path(
                    &crate::zarr::ZarrCoordsRenderParams {
                        gpu: None,
                        stats: None,
                        caches: &caches,
                        store_url: &format!("mem://{dtype}"),
                        validator: "v1",
                        store: &store,
                        sel_var: &sel_var,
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
                    },
                )
                .await
                .unwrap();
            let (gpu_tif, gpu_path) =
                crate::zarr::render::render_zarr_coords_to_bytes_with_path(
                    &crate::zarr::ZarrCoordsRenderParams {
                        gpu: Some(&gpu),
                        stats: None,
                        caches: &caches,
                        store_url: &format!("mem://{dtype}"),
                        validator: "v1",
                        store: &store,
                        sel_var: &sel_var,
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
                    },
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
    let Some(gpu) = GpuBackend::try_init_always_fresh(64 * 1024 * 1024) else {
        eprintln!("skipping GPU device-lost fallback test (no adapter)");
        return;
    };

    let mut store = cogzilla_zarr::MemoryStore::new();
    store.insert(
        "zarr.json",
        br#"{"zarr_format":3,"node_type":"group","attributes":{}}"#.to_vec(),
    );
    store.insert(
        "data/zarr.json",
        br#"{
            "zarr_format": 3,
            "node_type": "array",
            "shape": [2, 2],
            "data_type": "uint8",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2]}},
            "chunk_key_encoding": {"name": "default"},
            "fill_value": 0,
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "dimension_names": ["y", "x"],
            "attributes": {}
        }"#
        .to_vec(),
    );
    store.insert("data/c/0/0", vec![10u8, 42, 128, 255]);
    store.insert(
        "y/zarr.json",
        br#"{
            "zarr_format": 3,
            "node_type": "array",
            "shape": [2],
            "data_type": "float64",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2]}},
            "chunk_key_encoding": {"name": "default"},
            "fill_value": "NaN",
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "dimension_names": ["y"],
            "attributes": {"standard_name": "latitude", "units": "degrees_north"}
        }"#
        .to_vec(),
    );
    store.insert(
        "y/c/0",
        [1.5f64, 0.5f64]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>(),
    );
    store.insert(
        "x/zarr.json",
        br#"{
            "zarr_format": 3,
            "node_type": "array",
            "shape": [2],
            "data_type": "float64",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2]}},
            "chunk_key_encoding": {"name": "default"},
            "fill_value": "NaN",
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "dimension_names": ["x"],
            "attributes": {"standard_name": "longitude", "units": "degrees_east"}
        }"#
        .to_vec(),
    );
    store.insert(
        "x/c/0",
        [0.5f64, 1.5f64]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>(),
    );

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

    // 1. Healthy GPU path succeeds on GPU.
    let (gpu_bytes, healthy_path) = crate::zarr::render::render_zarr_coords_to_bytes_with_path(
        &crate::zarr::ZarrCoordsRenderParams {
            gpu: Some(&gpu),
            stats: None,
            caches: &caches,
            store_url: "mem://device-lost-1183",
            validator: "v1",
            store: &store,
            sel_var: &sel_var,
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
        },
    )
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
        crate::zarr::render::render_zarr_coords_to_bytes_with_path(
            &crate::zarr::ZarrCoordsRenderParams {
                gpu: Some(&gpu),
                stats: None,
                caches: &caches,
                store_url: "mem://device-lost-1183",
                validator: "v1",
                store: &store,
                sel_var: &sel_var,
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
            },
        )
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

    assert_eq!(
        GpuPolicyDeclineReason::from_dispatch_reason(DispatchReason::PolicyForcedCpu),
        Some(GpuPolicyDeclineReason::PolicyForcedCpu)
    );
    assert_eq!(
        GpuPolicyDeclineReason::from_dispatch_reason(DispatchReason::QueueBackpressure),
        Some(GpuPolicyDeclineReason::QueueBackpressure)
    );
    assert_eq!(
        GpuPolicyDeclineReason::from_dispatch_reason(DispatchReason::CpuFasterOrBelowMargin),
        Some(GpuPolicyDeclineReason::CpuFasterOrBelowMargin)
    );
    assert_eq!(
        GpuPolicyDeclineReason::from_dispatch_reason(DispatchReason::PolicyForcedGpu),
        None
    );
    assert_eq!(
        GpuPolicyDeclineReason::from_dispatch_reason(DispatchReason::GpuFasterByMargin),
        None
    );

    assert_eq!(
        GpuFallbackReason::from_gpu_error(&GpuError::InvalidDimensions("x".into())),
        GpuFallbackReason::InvalidDimensions
    );
    assert_eq!(
        GpuFallbackReason::from_gpu_error(&GpuError::Unsupported("x".into())),
        GpuFallbackReason::Unsupported
    );
    assert_eq!(
        GpuFallbackReason::from_gpu_error(&GpuError::BufferMap("x".into())),
        GpuFallbackReason::BufferMap
    );
    assert_eq!(
        GpuFallbackReason::from_gpu_error(&GpuError::BufferMap("coalescer queue full".into())),
        GpuFallbackReason::QueueFull
    );
    assert_eq!(
        GpuFallbackReason::from_gpu_error(&GpuError::BufferMap("coalescer shut down".into())),
        GpuFallbackReason::WorkerUnavailable
    );
    assert_eq!(
        GpuFallbackReason::from_gpu_error(&GpuError::BufferMap("coalescer worker exited".into())),
        GpuFallbackReason::WorkerUnavailable
    );
    assert_eq!(
        GpuFallbackReason::from_gpu_error(&GpuError::BufferMap(
            "coalescer reply dropped: receiving on a closed channel".into()
        )),
        GpuFallbackReason::WorkerReplyClosed
    );
    assert_eq!(
        GpuFallbackReason::from_gpu_error(&GpuError::DeviceLost("x".into())),
        GpuFallbackReason::DeviceLost
    );
    assert_eq!(
        GpuFallbackReason::from_gpu_error(&GpuError::DeviceError("x".into())),
        GpuFallbackReason::DeviceError
    );
    assert_eq!(
        GpuFallbackReason::from_gpu_error(&GpuError::NoAdapter {
            requested_index: None
        }),
        GpuFallbackReason::Other
    );
}

#[tokio::test]
async fn gpu_slab_cache_isolates_decode_mask_apply_and_bypass_single_and_multiband() {
    use cogzilla_io::MemoryByteStore;
    use cogzilla_proj::CrsModel;
    use cogzilla_tiff::geotiff::{
        GeoTiffLayout, GeoTiffPhotometric, GeoTiffSample, GeoTiffSpec, write_geotiff,
    };

    use crate::bbox::{BboxRenderRequest, render_crs_bbox_style_with_ortho_and_path};
    use crate::context::TilerContext;
    use crate::ortho::OrthoOptions;
    use crate::plan::{RenderPath, RenderStyle};

    let Some(gpu) = GpuBackend::try_init_always_exclusive_async(64 * 1024 * 1024).await else {
        eprintln!("skipping decode_mask GPU cache isolation test (no adapter)");
        return;
    };

    // 16x16 chunky U8 RGBA COG: left half opaque (A=255), right half transparent (A=0),
    // with R=42, G=77, B=111 across every pixel (including under alpha=0).
    let w = 16u32;
    let h = 16u32;
    let bbox = [0.0, 0.0, 16.0, 16.0];
    let spec = GeoTiffSpec {
        width: w,
        height: h,
        bands: 4,
        sample: GeoTiffSample::U8,
        sample_format_tag: false,
        layout: GeoTiffLayout::Chunky,
        photometric: GeoTiffPhotometric::Rgb,
        extra_samples: &[2], // unassociated alpha
        nodata: None,
        bbox,
        epsg: 4326,
    };
    let tif_bytes = write_geotiff(&spec, |buf| {
        for _y in 0..h {
            for x in 0..w {
                let alpha = if x < w / 2 { 255u8 } else { 0u8 };
                buf.extend_from_slice(&[42u8, 77u8, 111u8, alpha]);
            }
        }
    });

    let gpu_store = MemoryByteStore::new();
    gpu_store.insert("mem://rgba_mask_1835.tif", tif_bytes.clone());
    let gpu_ctx = TilerContext::new_with_gpu(gpu_store, 4 * 1024 * 1024, Some(Arc::clone(&gpu.gpu)));
    let gpu_cog = gpu_ctx.open_cog("mem://rgba_mask_1835.tif").await.unwrap();

    let cpu_store = MemoryByteStore::new();
    cpu_store.insert("mem://rgba_mask_1835.tif", tif_bytes);
    let cpu_ctx = TilerContext::new_with_gpu(cpu_store, 4 * 1024 * 1024, None);
    let cpu_cog = cpu_ctx.open_cog("mem://rgba_mask_1835.tif").await.unwrap();

    let ortho = OrthoOptions::default();
    let single_style = RenderStyle::SingleBand {
        band_1based: 1,
        rescale: (0.0, 255.0),
        colormap: ColormapName::Viridis,
    };
    let multi_style = RenderStyle::Rgb {
        bands_1based: [1, 2, 3],
        rescale_min: [0.0; 3],
        rescale_max: [255.0; 3],
    };

    let parse_f32s = |bytes: &[u8]| -> Vec<f32> {
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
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
                    dst_crs: &CrsModel::Geographic,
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
                    ortho: &ortho,
                };
                let (gpu_bytes, gpu_path) = render_crs_bbox_style_with_ortho_and_path(
                    &gpu_ctx,
                    std::slice::from_ref(&gpu_cog),
                    &req,
                )
                .await
                .unwrap();
                let (cpu_bytes, cpu_path) = render_crs_bbox_style_with_ortho_and_path(
                    &cpu_ctx,
                    std::slice::from_ref(&cpu_cog),
                    &req,
                )
                .await
                .unwrap();
                assert_eq!(
                    gpu_path, RenderPath::Gpu,
                    "{order_name} step {step} {mode_name} return_mask={return_mask} must use GPU"
                );
                assert_eq!(cpu_path, RenderPath::FusedCpu);

                let gpu_vals = parse_f32s(&gpu_bytes);
                let cpu_vals = parse_f32s(&cpu_bytes);
                let label = format!("{order_name}/step{step}/{mode_name}/mask={return_mask}");
                assert_f32_parity(&gpu_vals, &cpu_vals, &label);

                let plane_len = (w * h) as usize;
                for (b_idx, &expected) in expected_bands.iter().enumerate() {
                    let plane = &gpu_vals[b_idx * plane_len..(b_idx + 1) * plane_len];
                    // Opaque pixel (x=2, y=2) is always valid.
                    assert_eq!(plane[2 * w as usize + 2], expected, "{label} band {b_idx} opaque");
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

#[test]
fn gpu_backend_shares_jpeg_and_stats_pipelines_with_coalescer() {
    let Some(gpu) = GpuBackend::try_init_test(16 * 1024 * 1024) else {
        eprintln!("skipping GPU pipeline sharing test (no adapter)");
        return;
    };
    let jpeg_guard = gpu.jpeg.lock().expect("jpeg mutex");
    let stats_guard = gpu.stats.lock().expect("stats mutex");
    assert!(
        Arc::ptr_eq(gpu.coalescer.jpeg_pipeline(), jpeg_guard.pipeline()),
        "GpuBackend must share a single compiled Arc<JpegDctPipeline> between GpuCoalescer and GpuJpegEncoder"
    );
    assert!(
        Arc::ptr_eq(gpu.coalescer.stats_pipeline(), stats_guard.pipeline()),
        "GpuBackend must share a single compiled Arc<StatsPipeline> between GpuCoalescer and GpuStatsReducer"
    );
}

#[test]
fn forced_gpu_enforces_hard_caps_for_9_bands_and_33_scenes() {
    let Some(gpu) = GpuBackend::try_init_always_fresh(16 * 1024 * 1024) else {
        eprintln!("skipping GPU hard-cap test (no adapter)");
        return;
    };
    assert_eq!(gpu.policy.override_mode, PolicyOverride::Always);

    // 1. 9 raw bands into weighted zonal expr stats -> hard cap (1..=8) rejects BEFORE PolicyOverride::Always.
    let plane = vec![1.0f32; 64];
    let nine_bands: Vec<&[f32]> = vec![plane.as_slice(); 9];
    let covs = vec![1.0f32; 64];
    let row_areas = vec![1.0f32; 8];
    let instrs = vec![GpuInstr::load_band(0)];
    let exprs: Vec<(&[GpuInstr], u32)> = vec![(instrs.as_slice(), 1u32)];
    let cfg = WeightedZonalConfig {
        covs: &covs,
        win_w: 8,
        row_areas: &row_areas,
        area_weighted: false,
        cov_eps: 0.0,
        pixel_set_eps: 0.0,
        num_bins: 10,
        hist_range: None,
        percentiles: &[50.0],
    };
    let before = gpu.fallback_snapshot();
    assert!(
        gpu.try_reduce_weighted_zonal_expr_stats(&nine_bands, &exprs, &cfg)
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
            method: GpuPixelSelection::Mean,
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
    let coords = BboxCoordSource::Separable {
        u: &u_wide,
        v: &v_wide,
    };
    assert!(
        map_resample_on_widened(ResampleMode::Cubic, &coords).is_none(),
        "5.0x widened scale must be rejected by MAX_GPU_WIDEN_SCALE"
    );
}

#[test]
fn production_gpu_op_routing_records_observable_policy_declines() {
    let Some(raw) = GpuBackend::try_init_test_fresh(16 * 1024 * 1024) else {
        eprintln!("skipping GPU policy decline test (no adapter)");
        return;
    };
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
    let cfg = WeightedZonalConfig {
        covs: &covs,
        win_w: 100,
        row_areas: &row_areas,
        area_weighted: false,
        cov_eps: 0.0,
        pixel_set_eps: 0.0,
        num_bins: 10,
        hist_range: None,
        percentiles: &[50.0],
    };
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
            method: GpuPixelSelection::First,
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
    assert!(gpu.fused_jpeg_quality(8, 8, OutputFormat::Jpeg { quality: 85 }).is_none());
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


