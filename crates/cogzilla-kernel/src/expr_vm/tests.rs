use super::*;

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn exp_and_pow_rows_preserve_finite_exponent_extremes() {
    let mut out = [0.0; 4];
    let x = [88.5_f32, -90.0, 0.0, 1.0];
    ExprProgram::compile("exp(b1)").unwrap().eval_row(&[x], &mut out);
    assert_eq!(out, x.map(f32::exp));
    let y = [127.5_f32, -127.0, 0.0, 1.0];
    ExprProgram::compile("b1^b2").unwrap().eval_row(&[[2.0; 4], y], &mut out);
    assert_eq!(out, y.map(|v| 2.0_f32.powf(v)));
}

#[test]
fn wide_scalar_preserves_all_uint32_bits() {
    let low_bit = ExprProgram::compile("bit(b1,0)").unwrap();
    assert_eq!(low_bit.eval_f64(&[f64::from(u32::MAX)]), 1.0);
    assert!(low_bit.eval_f64(&[f64::from(u32::MAX) + 1.0]).is_nan());
    let bitand_low = ExprProgram::compile("bitand(b1,1)").unwrap();
    assert_eq!(bitand_low.eval_f64(&[f64::from(u32::MAX)]), 1.0);
}

#[test]
fn integer_powers_preserve_subnormals_and_negative_zero() {
    let large = 2.0_f32.powi(65);
    let inv_square = ExprProgram::compile("b1^(-2)").unwrap();
    assert_eq!(inv_square.eval(&[large]), f32::from_bits(1 << 19)); // 2^-130
    let angle = ExprProgram::compile("atan2(b1^3,-1)").unwrap();
    assert_eq!(eval_pow_f32(-0.0, 3.0).to_bits(), (-0.0_f32).to_bits());
    assert!((angle.eval(&[-0.0]) + std::f32::consts::PI).abs() < 3e-7);
}

#[test]
fn median_midpoint_handles_large_bands_in_scalar_and_row() {
    let median = ExprProgram::compile("median(b1,b2)").unwrap();
    assert_eq!(median.eval(&[2e38; 2]), 2e38);
    let mut out = [0.0; 4];
    median.eval_row(&[[2e38; 4]; 2], &mut out);
    assert_eq!(out, [2e38; 4]);
}

#[test]
fn compiles_and_evaluates_titiler_expressions() {
    let prog = ExprProgram::compile("(b4 - b3) / (b4 + b3)").unwrap();
    assert_eq!(prog.used_bands, vec![4, 3]);
    let v = prog.eval(&[0.6, 0.2]);
    assert!((v - 0.5).abs() < 1e-6);

    let evi = ExprProgram::compile("2.5 * (b4 - b3) / (b4 + 6 * b3 - 7.5 * b1 + 1)").unwrap();
    assert_eq!(evi.used_bands, vec![4, 3, 1]);
    let ev = evi.eval(&[0.5, 0.1, 0.05]);
    let expected = 2.5 * (0.5 - 0.1) / (0.5 + 0.6 - 0.375 + 1.0);
    assert!((ev - expected).abs() < 1e-5);

    let db = ExprProgram::compile("10 * log10(b1)").unwrap();
    assert!((db.eval(&[0.01]) - (-20.0)).abs() < 1e-4);
}

#[test]
fn expr_vm_safety_precedence_and_nan_propagation() {
    // -b1^2 must be -(b1^2) = -9, not (-3)^2 = +9; 2^-3 must be 0.125
    let p = ExprProgram::compile("-b1^2").unwrap();
    assert!((p.eval(&[3.0]) - (-9.0)).abs() < 1e-6);
    let p2 = ExprProgram::compile("2^-3").unwrap();
    assert!((p2.eval(&[]) - 0.125).abs() < 1e-6);

    // clip with inverted bounds (lo > hi) must not panic
    let pc = ExprProgram::compile("clip(b1, 10, 5)").unwrap();
    assert!((pc.eval(&[7.0]) - 7.0).abs() < 1e-6);
    assert!((pc.eval(&[2.0]) - 5.0).abs() < 1e-6);

    // Comparisons, where(cond, a, b), ceil/floor/round (scalar & row parity)
    let pw = ExprProgram::compile("where(b1 > 0.2, ceil(b1 * 10), floor(b2))").unwrap();
    assert!((pw.eval(&[0.25, 3.9]) - 3.0).abs() < 1e-6);
    assert!((pw.eval(&[0.1, 3.9]) - 3.0).abs() < 1e-6);
    assert!((pw.eval(&[0.1, 4.9]) - 4.0).abs() < 1e-6);
    let row_b1 = [0.25f32, 0.1, 0.5, f32::NAN];
    let row_b2 = [3.9f32, 4.9, 1.2, 2.0];
    let mut out = [0.0f32; 4];
    let mut scratch = Vec::new();
    pw.eval_row_with_scratch(&[row_b1, row_b2], &mut scratch, &mut out);
    assert!((out[0] - 3.0).abs() < 1e-6);
    assert!((out[1] - 4.0).abs() < 1e-6);
    assert!((out[2] - 5.0).abs() < 1e-6);
    assert!(out[3].is_nan());

    let pr = ExprProgram::compile("where(b1 == 2, round(b2), b1 != 3)").unwrap();
    assert!((pr.eval(&[2.0, 2.6]) - 3.0).abs() < 1e-6);
    assert!((pr.eval(&[3.0, 2.6]) - 0.0).abs() < 1e-6);
    assert!((pr.eval(&[4.0, 2.6]) - 1.0).abs() < 1e-6);

    // min/max/pow must propagate NaN instead of swallowing it
    let pm = ExprProgram::compile("min(b1 / (b1 - b1), 5.0)").unwrap();
    assert!(pm.eval(&[1.0]).is_nan());

    // >16 distinct bands must be rejected at compile time
    let many_bands = (1..=17).map(|i| format!("b{i}")).collect::<Vec<_>>().join("+");
    assert!(ExprProgram::compile(&many_bands).is_err());

    // Deep nesting must be rejected cleanly instead of overflowing stack / VM
    let deep = format!("{}1{}", "(".repeat(100), ")".repeat(100));
    assert!(ExprProgram::compile(&deep).is_err());
}

#[test]
fn an_op_is_eight_bytes() {
    // The VM walks its ops for every pixel; a wider one makes all band math slower.
    assert_eq!(std::mem::size_of::<Op>(), 8);
}

#[test]
fn remainder_by_a_power_of_two_is_the_floored_remainder() {
    let fast = ExprProgram::compile("b1 % 256").unwrap();
    assert_eq!(fast.ops.last(), Some(&Op::ModPow2(256.0)));
    let general = ExprProgram::compile("b1 % (b2 + 256)").unwrap();
    assert_eq!(ExprProgram::compile("b1 % 7").unwrap().ops.last(), Some(&Op::Mod));
    let values = [0.0, 300.0, -1.0, -300.7, 255.9, 256.0, -256.0, 70_000.5, 1e10, -1e10, 16_777_215.0, -0.5];
    let mut row = [0.0f32; 12];
    fast.eval_row::<12>(&[values], &mut row);
    for (i, v) in values.into_iter().enumerate() {
        let want = general.eval(&[v, 0.0]);
        assert_eq!(fast.eval(&[v]), want, "{v} % 256");
        assert_eq!(row[i], want, "{v} % 256 over a row");
    }
    assert!(fast.eval(&[f32::NAN]).is_nan());
    assert!(fast.eval(&[f32::INFINITY]).is_nan());
    assert_eq!(ExprProgram::compile("b1 % 0.25").unwrap().eval(&[1.3]), 1.3 - 1.25);
}

#[test]
fn eval_row_matches_scalar_eval_across_all_ops() {
    let exprs = [
        "(b1 - b2) / (b1 + b2)",
        "2.5 * (b1 - b2) / (b1 + 6 * b2 - 7.5 * b3 + 1)",
        "clip(db(b1) - min(b2, max(b3, 0.1)), -30, 10)",
        "sqrt(abs(b1 - b2)) + exp(-b3)",
        "median(b1, b2, b3, b1 + b2)",
        "std(b1, b2, b3)",
        "var(b1, b2, b3)",
        "std(b1)",
        "sin(b1) + cos(b2) + tan(b3)",
        "arcsin(clip(b1, -1, 1)) + arccos(clip(b2, -1, 1)) + arctan(b3)",
        "arctan2(b1, b2) + sinh(b1) + cosh(b2) + tanh(b3)",
        "log1p(b1) + expm1(b2) + sign(b1 - b2)",
        "(b1 * 100) % 7",
        "(b1 * 1000 - 300) % 256",
        "(b2 * 100) % 0.25 + b3 % 1",
        "trunc(b1 * 100 - 50) + trunc(-b2 * 7)",
        "where((b1 > 0.5) & (b2 < 1.0), 1, ~(b3 == 0) | 0)",
    ];
    // Verify exact 4-band median (differs from mean!) and 1-band std NaN masking
    let med4 = ExprProgram::compile("median(b1, b2, b3, b4)").unwrap();
    assert!((med4.eval(&[1.0, 2.0, 3.0, 100.0]) - 2.5).abs() < 1e-6);
    assert!(med4.eval(&[1.0, f32::NAN, 3.0, 4.0]).is_nan());
    let std1 = ExprProgram::compile("std(b1)").unwrap();
    assert_eq!(std1.eval(&[42.0]), 0.0);
    assert!(std1.eval(&[f32::NAN]).is_nan());
    // Audit #68 #1: population variance/stdev (ddof=0) matching numpy.var / numpy.std
    let var2 = ExprProgram::compile("var(b1, b2)").unwrap();
    let std2 = ExprProgram::compile("std(b1, b2)").unwrap();
    assert!((var2.eval(&[10.0, 20.0]) - 25.0).abs() < 1e-6);
    assert!((std2.eval(&[10.0, 20.0]) - 5.0).abs() < 1e-6);
    let mut r_out = [0.0f32; 4];
    var2.eval_row::<4>(&[[10.0; 4], [20.0; 4]], &mut r_out);
    assert!((r_out[0] - 25.0).abs() < 1e-6);
    std2.eval_row::<4>(&[[10.0; 4], [20.0; 4]], &mut r_out);
    assert!((r_out[0] - 5.0).abs() < 1e-6);
    let mut rows = [[0.0f32; 256]; 3];
    for i in 0..256 {
        rows[0][i] = if i % 17 == 0 { f32::NAN } else if i == 5 { 0.0 } else { (i as f32 + 1.0) * 0.01 };
        rows[1][i] = if i % 23 == 0 { f32::NAN } else if i == 5 { 0.0 } else { (256 - i) as f32 * 0.005 };
        rows[2][i] = (i as f32) * 0.002 + 0.01;
    }
    for expr in exprs {
        let prog = ExprProgram::compile(expr).unwrap();
        let nb = prog.used_bands.len();
        let mut out = [0.0f32; 256];
        prog.eval_row::<256>(&rows[..nb], &mut out);
        for i in 0..256 {
            let mut vals = [0.0f32; 3];
            for b in 0..nb {
                vals[b] = rows[b][i];
            }
            let expected = prog.eval(&vals[..nb]);
            if expected.is_nan() {
                assert!(out[i].is_nan(), "expr={expr} i={i} expected NaN, got {}", out[i]);
            } else {
                assert!(
                    (out[i] - expected).abs() < 1e-5,
                    "expr={expr} i={i} mismatch: row={} vs scalar={}",
                    out[i],
                    expected
                );
            }
        }
    }
}

#[test]
fn wire_opcode_table_matches_every_op_variant() {
    let all_gpu_ops: [(&str, Op); 53] = [
        ("PushConst", Op::PushConst(0.0)),
        ("LoadBand", Op::LoadBand(0)),
        ("Add", Op::Add),
        ("Sub", Op::Sub),
        ("Mul", Op::Mul),
        ("Div", Op::Div),
        ("Pow", Op::Pow),
        ("Neg", Op::Neg),
        ("Log10", Op::Log10),
        ("Ln", Op::Ln),
        ("Log2", Op::Log2),
        ("Db", Op::Db),
        ("Exp", Op::Exp),
        ("Sqrt", Op::Sqrt),
        ("Abs", Op::Abs),
        ("Sin", Op::Sin),
        ("Cos", Op::Cos),
        ("Tan", Op::Tan),
        ("Min", Op::Min),
        ("Max", Op::Max),
        ("Clip", Op::Clip),
        ("Lt", Op::Lt),
        ("Le", Op::Le),
        ("Gt", Op::Gt),
        ("Ge", Op::Ge),
        ("Eq", Op::Eq),
        ("Ne", Op::Ne),
        ("Where", Op::Where),
        ("Ceil", Op::Ceil),
        ("Floor", Op::Floor),
        ("Round", Op::Round),
        ("Mod", Op::Mod),
        ("ModPow2", Op::ModPow2(4.0)),
        ("BitAnd", Op::BitAnd),
        ("BitOr", Op::BitOr),
        ("BitNot", Op::BitNot),
        ("Log1p", Op::Log1p),
        ("Expm1", Op::Expm1),
        ("Sign", Op::Sign),
        ("Arcsin", Op::Arcsin),
        ("Arccos", Op::Arccos),
        ("Arctan", Op::Arctan),
        ("Arctan2", Op::Arctan2),
        ("Sinh", Op::Sinh),
        ("Cosh", Op::Cosh),
        ("Tanh", Op::Tanh),
        ("Trunc", Op::Trunc),
        ("BitXor", Op::BitXor),
        ("BitNotInt", Op::BitNotInt),
        ("Shl", Op::Shl),
        ("Shr", Op::Shr),
        ("Bit", Op::Bit),
        ("In", Op::In(2)),
    ];
    assert_eq!(all_gpu_ops.len(), Op::GPU_WIRE_OPCODES.len());
    for ((name, op), &(table_name, table_id)) in all_gpu_ops.iter().zip(Op::GPU_WIRE_OPCODES.iter()) {
        assert_eq!(*name, table_name);
        assert_eq!(op.wire_opcode(), Some(table_id), "mismatch for {name}");
        assert!(op.gpu_supported(), "{name} should be gpu_supported");
    }
    for cpu_only in [Op::Median(3), Op::Std(3), Op::Var(3)] {
        assert_eq!(cpu_only.wire_opcode(), None);
        assert!(!cpu_only.gpu_supported());
    }
}

#[test]
fn bitwise_shifts_qa_bit_and_in_parity_and_edge_cases() {
    // Caret stays exponentiation so existing TiTiler formulas don't silently break.
    assert_eq!(ExprProgram::compile("2^3").unwrap().eval(&[]), 8.0);
    // Precedence matches Python/numexpr: shifts > bitand > bitor > comparisons, '+' > '<<'.
    assert_eq!(ExprProgram::compile("1 << 2 + 1").unwrap().eval(&[]), 8.0);
    assert_eq!(ExprProgram::compile("b1 & 8 == 0").unwrap().eval(&[21824.0]), 1.0);
    assert_eq!(ExprProgram::compile("b1 & 8 == 0").unwrap().eval(&[21832.0]), 0.0);
    assert_eq!(
        ExprProgram::compile("(b1 >> 8) & 3 == 1").unwrap().eval(&[16384.0 + 256.0]),
        1.0
    );
    assert_eq!(
        ExprProgram::compile("b1 >> 8 & 3 == 1").unwrap().eval(&[21824.0]),
        1.0
    );

    // `~` splits logically vs two's complement at compile time; `bit`/`in` behave as booleans.
    assert_eq!(ExprProgram::compile("~b1").unwrap().eval(&[8.0]), -9.0);
    assert_eq!(ExprProgram::compile("~b1 & 24").unwrap().eval(&[8.0]), 16.0);
    assert_eq!(ExprProgram::compile("~(b1 > 0)").unwrap().eval(&[8.0]), 0.0);
    assert_eq!(ExprProgram::compile("~(b1 > 0)").unwrap().eval(&[0.0]), 1.0);
    assert_eq!(ExprProgram::compile("~~(b1 > 0)").unwrap().eval(&[8.0]), 1.0);
    assert_eq!(ExprProgram::compile("bitnot(8)").unwrap().eval(&[]), -9.0);
    assert_eq!(ExprProgram::compile("~bit(b1, 3)").unwrap().eval(&[21824.0]), 1.0);
    assert_eq!(ExprProgram::compile("~bit(b1, 3)").unwrap().eval(&[21832.0]), 0.0);
    assert_eq!(
        ExprProgram::compile("~in(b1, 3, 8, 9, 10)").unwrap().eval(&[4.0]),
        1.0
    );
    assert_eq!(
        ExprProgram::compile("~in(b1, 3, 8, 9, 10)").unwrap().eval(&[9.0]),
        0.0
    );

    // Functional aliases (URL `&`-safe equivalents) match operators identically.
    assert_eq!(
        ExprProgram::compile("bitand(b1, 24) == 0").unwrap().eval(&[21824.0]),
        1.0
    );
    assert_eq!(
        ExprProgram::compile("xor(b1, b2)").unwrap().eval(&[0b1010 as f32, 0b1100 as f32]),
        0b0110 as f32
    );
    assert_eq!(
        ExprProgram::compile("bitxor(b1, b2)").unwrap().eval(&[0b1010 as f32, 0b1100 as f32]),
        0b0110 as f32
    );
    assert_eq!(
        ExprProgram::compile("bitor(b1, 4)").unwrap().eval(&[8.0]),
        12.0
    );
    assert_eq!(ExprProgram::compile("shl(3, 4)").unwrap().eval(&[]), 48.0);
    assert_eq!(ExprProgram::compile("shr(48, 4)").unwrap().eval(&[]), 3.0);

    // 16-candidate `in` pushes stack depth to 17 (handled cleanly by stack<=32 tier).
    let p_in16 = ExprProgram::compile(
        "in(b1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)",
    )
    .unwrap();
    assert_eq!(p_in16.eval(&[16.0]), 1.0);
    assert_eq!(p_in16.eval(&[0.0]), 0.0);
    assert!(p_in16.eval(&[f32::NAN]).is_nan());
    // 17 candidates (18 total args) rejected cleanly.
    assert!(
        ExprProgram::compile(
            "in(b1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17)"
        )
        .is_err()
    );

    // Edge cases: NaN, +/-Inf, negative/fractional shift, out-of-range float->int.
    assert!(ExprProgram::compile("b1 & 8").unwrap().eval(&[f32::INFINITY]).is_nan());
    assert!(ExprProgram::compile("b1 & 8").unwrap().eval(&[f32::NEG_INFINITY]).is_nan());
    assert!(ExprProgram::compile("bit(b1, 3)").unwrap().eval(&[f32::NAN]).is_nan());
    assert!(ExprProgram::compile("bit(b1, -1)").unwrap().eval(&[8.0]).is_nan());
    assert!(ExprProgram::compile("bit(b1, 32)").unwrap().eval(&[8.0]).is_nan());
    assert!(ExprProgram::compile("bit(b1, 1.5)").unwrap().eval(&[8.0]).is_nan());
    assert!(ExprProgram::compile("b1 << -1").unwrap().eval(&[8.0]).is_nan());
    assert!(ExprProgram::compile("b1 >> 1.5").unwrap().eval(&[8.0]).is_nan());
    assert_eq!(ExprProgram::compile("b1 << 32").unwrap().eval(&[8.0]), 0.0);
    assert_eq!(ExprProgram::compile("b1 >> 32").unwrap().eval(&[-8.0]), -1.0);
    assert_eq!(
        ExprProgram::compile("b1 & 4294967040").unwrap().eval(&[4294967040.0]),
        4294967040.0
    );
    assert!(
        ExprProgram::compile("b1 & 1")
            .unwrap()
            .eval(&[1e20])
            .is_nan()
    );

    // Landsat QA_PIXEL + Sentinel-2 SCL + row parity across SIMD/scratch.
    let qa_expr = "where(~bit(b2, 3) & ~bit(b2, 4), b1, 0/0)";
    let scl_expr = "where(~in(b2, 3, 8, 9, 10), (b1 - b3) / (b1 + b3), 0/0)";
    let parity_exprs = [
        qa_expr,
        scl_expr,
        "bitand(b1, 24) | xor(b2, b3)",
        "~b1",
        "bitnot(b1)",
        "(b1 << 2) + (b2 >> 1)",
        "in(b1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)",
    ];
    let mut r0 = [0.0f32; 32];
    let mut r1 = [0.0f32; 32];
    let mut r2 = [0.0f32; 32];
    for i in 0..32 {
        r0[i] = match i {
            0 => f32::NAN,
            1 => f32::INFINITY,
            2 => -7.0,
            3 => 21824.0,
            4 => 21832.0,
            5 => 21840.0,
            _ => i as f32,
        };
        r1[i] = match i {
            0 => 21824.0,
            1 => 21832.0,
            2 => 21840.0,
            3 => 8.0,
            4 => 4.0,
            5 => f32::NAN,
            _ => (i % 12) as f32,
        };
        r2[i] = 0.25 + (i as f32) * 0.01;
    }
    let rows = [r0, r1, r2];
    let mut scratch = Vec::new();
    for expr in parity_exprs {
        let prog = ExprProgram::compile(expr).unwrap();
        let nb = prog.used_bands.len();
        let mut out = [0.0f32; 32];
        prog.eval_row_with_scratch(&rows[..nb], &mut scratch, &mut out);
        for i in 0..32 {
            let mut vals = [0.0f32; 3];
            for b in 0..nb {
                vals[b] = rows[b][i];
            }
            let want = prog.eval(&vals[..nb]);
            if want.is_nan() {
                assert!(out[i].is_nan(), "{expr} [{i}] want NaN, got {}", out[i]);
            } else {
                assert_eq!(out[i], want, "{expr} [{i}] row vs scalar");
            }
        }
    }
}

#[test]
fn focal_and_gradient_compile_validation_and_halo_bounds() {
    // Point-wise expressions stay at halo 0 and zero stages.
    let pw = ExprProgram::compile("(b1 - b2) / (b1 + b2)").unwrap();
    assert_eq!(pw.halo_pixels(), 0);
    assert!(pw.stages.is_empty());
    assert!(!pw.contains_where());

    // Single-stage halo and `contains_where` across stages.
    let cloud = ExprProgram::compile("where(focal_max(in(b2, 3, 8, 9), 4), nan, b1)").unwrap();
    assert_eq!(cloud.halo_pixels(), 4);
    assert_eq!(cloud.stages.len(), 1);
    assert_eq!(cloud.stages[0].out_halo, 0);
    assert!(cloud.contains_where());
    assert_eq!(cloud.used_bands, vec![2, 1]);

    let inner_where = ExprProgram::compile("focal_max(where(b1 > 0, b1, 0), 2)").unwrap();
    assert_eq!(inner_where.halo_pixels(), 2);
    assert!(inner_where.contains_where());

    // Nested morphological closing/opening accumulates halo additively.
    let closing = ExprProgram::compile("focal_min(focal_max(b1 > 0.5, 3), 3)").unwrap();
    assert_eq!(closing.halo_pixels(), 6);
    assert_eq!(closing.stages.len(), 2);
    assert_eq!(closing.stages[0].out_halo, 3);
    assert_eq!(closing.stages[1].out_halo, 0);

    // Parallel branches take max, not sum.
    let par = ExprProgram::compile("focal_max(b1, 20) + focal_min(b2, 20)").unwrap();
    assert_eq!(par.halo_pixels(), 20);

    // Combined parallel + downstream Sobel gradient (r=1).
    let grad_par = ExprProgram::compile("grad(focal_max(b1, 4) + focal_min(b2, 2))").unwrap();
    assert_eq!(grad_par.halo_pixels(), 5);
    assert_eq!(grad_par.stages[0].out_halo, 1);
    assert_eq!(grad_par.stages[1].out_halo, 1);
    assert_eq!(grad_par.stages[2].out_halo, 0);

    // `LoadStage` has no GPU wire opcode.
    assert_eq!(Op::LoadStage(0).wire_opcode(), None);
    assert!(!Op::LoadStage(0).gpu_supported());

    // Invalid radii and halo > 32 chains must be rejected at compile time.
    for bad in [
        "focal_max(b1, 0)",
        "focal_max(b1, -1)",
        "focal_max(b1, 33)",
        "focal_min(b1, 1.5)",
        "focal_mean(b1, 1.0)",
        "focal_std(b1, b2)",
        "focal_max(b1, 1 + 1)",
        "focal_max(b1)",
        "focal_max(b1, 2, 3)",
        "dx()",
        "dx(b1, 1)",
        "focal_min(focal_max(b1, 20), 15)",
        "grad(focal_max(b1, 32))",
    ] {
        assert!(
            ExprProgram::compile(bad).is_err(),
            "expected compile error for invalid expr: {bad}"
        );
    }
}

#[test]
fn focal_ops_match_brute_force_reference_and_constant_10k_std_is_zero() {
    let out_w = 67usize; // intentionally not a multiple of 64 to exercise SIMD + tail
    let out_h = 29usize;

    let make_grid = |halo: usize| -> (usize, usize, Vec<f32>, Vec<f32>) {
        let fw = out_w + 2 * halo;
        let fh = out_h + 2 * halo;
        let mut b1 = vec![0.0f32; fw * fh];
        let mut b2 = vec![0.0f32; fw * fh];
        for y in 0..fh {
            for x in 0..fw {
                let idx = y * fw + x;
                // Mix smooth surface, sharp peak, and scattered NaN holes (plus an all-NaN 5x5 patch).
                let in_nan_patch = (10..15).contains(&y) && (12..17).contains(&x);
                if in_nan_patch || (x * 13 + y * 7) % 19 == 0 {
                    b1[idx] = f32::NAN;
                } else {
                    b1[idx] = 100.0 + (x as f32) * 1.25 - (y as f32) * 0.75 + ((x * y) % 11) as f32;
                }
                b2[idx] = if x == 20 && y == 15 { 8.0 } else { 4.0 };
            }
        }
        (fw, fh, b1, b2)
    };

    // 1. Brute-force reference comparison for focal_max, focal_min, focal_mean, focal_std (r=3).
    let r = 3usize;
    let (fw, fh, b1, _) = make_grid(r);
    let mut got = vec![0.0f32; out_w * out_h];

    let brute_window = |y: usize, x: usize, mode: &str| -> f32 {
        let mut vals = Vec::new();
        for dy in 0..=2 * r {
            for dx in 0..=2 * r {
                let v = b1[(y + dy) * fw + (x + dx)];
                if v.is_finite() {
                    vals.push(v as f64);
                }
            }
        }
        if vals.is_empty() {
            return f32::NAN;
        }
        match mode {
            "max" => vals.into_iter().fold(f64::NEG_INFINITY, f64::max) as f32,
            "min" => vals.into_iter().fold(f64::INFINITY, f64::min) as f32,
            "mean" => (vals.iter().sum::<f64>() / vals.len() as f64) as f32,
            "std" => {
                let n = vals.len() as f64;
                let mu = vals.iter().sum::<f64>() / n;
                let var = vals.iter().map(|v| (v - mu) * (v - mu)).sum::<f64>() / n;
                var.sqrt() as f32
            }
            _ => unreachable!(),
        }
    };

    for (expr, mode) in [
        ("focal_max(b1, 3)", "max"),
        ("focal_min(b1, 3)", "min"),
        ("focal_mean(b1, 3)", "mean"),
        ("focal_std(b1, 3)", "std"),
    ] {
        let prog = ExprProgram::compile(expr).unwrap();
        prog.eval_plane_with_halo(&[&b1], fw, fh, &mut got);
        for y in 0..out_h {
            for x in 0..out_w {
                let g = got[y * out_w + x];
                let want = brute_window(y, x, mode);
                if want.is_nan() {
                    assert!(g.is_nan(), "{expr} ({x},{y}): expected NaN, got {g}");
                } else {
                    assert!(
                        (g - want).abs() < 1e-5,
                        "{expr} ({x},{y}): got {g} vs want {want}"
                    );
                }
            }
        }
    }

    // 2. Constant high-valued reflectance (10_000.0) focal_std must be exact 0.0 (never NaN).
    let (fw5, fh5, _, _) = make_grid(5);
    let mut const_plane = vec![10_000.0f32; fw5 * fh5];
    const_plane[12 * fw5 + 14] = f32::NAN; // even with a NaN hole
    let prog_std = ExprProgram::compile("focal_std(b1, 5)").unwrap();
    prog_std.eval_plane_with_halo(&[&const_plane], fw5, fh5, &mut got);
    for (i, &v) in got.iter().enumerate() {
        assert_eq!(v, 0.0, "constant 10_000.0 focal_std at {i} was {v}");
    }

    // 3. Sentinel-2 cloud-mask dilation: `where(focal_max(in(b2, 3, 8, 9), 4), nan, b1)`.
    let (fw4, fh4, b1_4, b2_4) = make_grid(4);
    let prog_cloud =
        ExprProgram::compile("where(focal_max(in(b2, 3, 8, 9), 4), nan, b1)").unwrap();
    // `used_bands` is `[2, 1]`
    prog_cloud.eval_plane_with_halo(&[&b2_4, &b1_4], fw4, fh4, &mut got);
    for y in 0..out_h {
        for x in 0..out_w {
            let fx = x + 4;
            let fy = y + 4;
            // Cloud pixel is at (20, 15) in full coords -> dilated to [16..=24] x [11..=19].
            let dilated = (16..=24).contains(&fx) && (11..=19).contains(&fy);
            let g = got[y * out_w + x];
            let expected = b1_4[fy * fw4 + fx];
            if dilated || expected.is_nan() {
                assert!(g.is_nan(), "cloud dilation ({x},{y}): expected NaN, got {g}");
            } else {
                assert_eq!(g, expected, "cloud dilation ({x},{y})");
            }
        }
    }

    // 4. Nested morphological opening/closing `focal_min(focal_max(b1, 3), 3)` (halo = 6).
    let (fw6, fh6, mut b1_6, _) = make_grid(6);
    for v in &mut b1_6 {
        *v = if v.is_nan() { 0.0 } else { *v };
    }
    let prog_close = ExprProgram::compile("focal_min(focal_max(b1, 3), 3)").unwrap();
    prog_close.eval_plane_with_halo(&[&b1_6], fw6, fh6, &mut got);
    // Compare against explicit two-pass brute force.
    let mid_w = out_w + 6;
    let mid_h = out_h + 6;
    let mut mid = vec![0.0f32; mid_w * mid_h];
    for y in 0..mid_h {
        for x in 0..mid_w {
            let mut m = f32::NEG_INFINITY;
            for dy in 0..=6 {
                for dx in 0..=6 {
                    m = m.max(b1_6[(y + dy) * fw6 + (x + dx)]);
                }
            }
            mid[y * mid_w + x] = m;
        }
    }
    for y in 0..out_h {
        for x in 0..out_w {
            let mut m = f32::INFINITY;
            for dy in 0..=6 {
                for dx in 0..=6 {
                    m = m.min(mid[(y + dy) * mid_w + (x + dx)]);
                }
            }
            assert_eq!(got[y * out_w + x], m, "closing mismatch at ({x},{y})");
        }
    }

    // 5. Sobel dx / dy / grad on linear ramp + NaN hole propagation.
    let (fw1, fh1, _, _) = make_grid(1);
    let mut ramp = vec![0.0f32; fw1 * fh1];
    for y in 0..fh1 {
        for x in 0..fw1 {
            ramp[y * fw1 + x] = 3.0 * (x as f32) - 4.0 * (y as f32) + 50.0;
        }
    }
    ramp[5 * fw1 + 5] = f32::NAN;
    let p_dx = ExprProgram::compile("dx(b1)").unwrap();
    let p_dy = ExprProgram::compile("dy(b1)").unwrap();
    let p_grad = ExprProgram::compile("grad(b1)").unwrap();
    let mut g_dx = vec![0.0f32; out_w * out_h];
    let mut g_dy = vec![0.0f32; out_w * out_h];
    let mut g_gr = vec![0.0f32; out_w * out_h];
    p_dx.eval_plane_with_halo(&[&ramp], fw1, fh1, &mut g_dx);
    p_dy.eval_plane_with_halo(&[&ramp], fw1, fh1, &mut g_dy);
    p_grad.eval_plane_with_halo(&[&ramp], fw1, fh1, &mut g_gr);
    for y in 0..out_h {
        for x in 0..out_w {
            let fx = x + 1;
            let fy = y + 1;
            let touches_nan = (fx as isize - 5).abs() <= 1 && (fy as isize - 5).abs() <= 1;
            let idx = y * out_w + x;
            if !touches_nan {
                assert!((g_dx[idx] - 3.0).abs() < 1e-5);
                assert!((g_dy[idx] - (-4.0)).abs() < 1e-5);
                assert!((g_gr[idx] - 5.0).abs() < 1e-5);
            } else {
                assert!(g_gr[idx].is_nan(), "grad near NaN should propagate NaN");
            }
        }
    }
}

#[test]
fn round_uses_ties_to_even_scalar_and_row() {
    let prog = ExprProgram::compile("round(b1)").unwrap();
    let cases: [(f32, f32); 5] = [
        (-2.5, -2.0),
        (-1.5, -2.0),
        (0.5, 0.0),
        (1.5, 2.0),
        (2.5, 2.0),
    ];
    for (input, expected) in cases {
        assert_eq!(
            prog.eval(&[input]),
            expected,
            "scalar round({input}) expected {expected}"
        );
    }

    let row_in = [-2.5f32, -1.5, 0.5, 1.5, 2.5];
    let mut row_out = [0.0f32; 5];
    prog.eval_row(&[row_in], &mut row_out);
    assert_eq!(row_out, [-2.0, -2.0, 0.0, 2.0, 2.0]);
}

#[test]
fn eval_by_band_uses_1based_band_numbers_not_slot_order() {
    let prog = ExprProgram::compile("(b2-b1)/(b2+b1)").unwrap();
    assert_eq!(prog.used_bands, vec![2, 1]);
    // `eval_by_band(&[b1, b2])` computes (30 - 10) / (30 + 10) == +0.5 (not -0.5!).
    let val = prog.eval_by_band(&[10.0, 30.0]);
    assert!((val - 0.5).abs() < 1e-6, "expected +0.5, got {val}");

    // Contrast with slot-ordered `eval(&[b2, b1])`:
    let slot_val = prog.eval(&[30.0, 10.0]);
    assert!((slot_val - 0.5).abs() < 1e-6);

    // Missing band evaluates to NaN without panicking.
    let p4 = ExprProgram::compile("b4 - b1").unwrap();
    assert!(p4.eval_by_band(&[1.0, 2.0]).is_nan());
    assert!((p4.eval_by_band(&[1.0, 2.0, 3.0, 10.0]) - 9.0).abs() < 1e-6);
}

#[test]
fn fast_atan_and_atan2_match_ieee_within_half_microradian_1324() {
    let mut max_atan_err = 0.0f64;
    for i in -50_000..=50_000 {
        let x = (i as f32) * 0.001_37;
        let got = fast_atan_f32(x) as f64;
        let want = (x as f64).atan();
        max_atan_err = max_atan_err.max((got - want).abs());
    }
    assert!(
        max_atan_err < 5e-7,
        "fast_atan_f32 max error {max_atan_err:.3e} >= 5e-7"
    );
    // Special values for atan
    assert!(fast_atan_f32(f32::NAN).is_nan());
    assert_eq!(fast_atan_f32(f32::INFINITY), f32::INFINITY.atan());
    assert_eq!(fast_atan_f32(f32::NEG_INFINITY), f32::NEG_INFINITY.atan());
    assert_eq!(fast_atan_f32(0.0).to_bits(), 0.0f32.to_bits());
    assert_eq!(fast_atan_f32(-0.0).to_bits(), (-0.0f32).to_bits());

    let mut max_atan2_err = 0.0f64;
    for iy in -100..=100 {
        let y = (iy as f32) * 0.13;
        for ix in -100..=100 {
            let x = (ix as f32) * 0.17;
            let got = fast_atan2_f32(y, x) as f64;
            let want = (y as f64).atan2(x as f64);
            max_atan2_err = max_atan2_err.max((got - want).abs());
        }
    }
    assert!(
        max_atan2_err < 5e-7,
        "fast_atan2_f32 max error {max_atan2_err:.3e} >= 5e-7"
    );
    // IEEE-754 special values for atan2
    assert!(fast_atan2_f32(f32::NAN, 1.0).is_nan());
    assert!(fast_atan2_f32(1.0, f32::NAN).is_nan());
    for &y in &[0.0f32, -0.0, 1.0, -1.0, f32::INFINITY, f32::NEG_INFINITY] {
        for &x in &[0.0f32, -0.0, 1.0, -1.0, f32::INFINITY, f32::NEG_INFINITY] {
            let got = fast_atan2_f32(y, x);
            let want = y.atan2(x);
            assert!(
                (got - want).abs() < 5e-7 && got.is_sign_negative() == want.is_sign_negative(),
                "atan2({y}, {x}): got={got} want={want}"
            );
        }
    }
}

#[test]
fn stage_scratch_is_bounded_after_oversized_focal_eval_1629() {
    let prog = ExprProgram::compile("focal_mean(b1, 3)").unwrap();
    let halo = prog.halo_pixels();
    // 1200 x 1200 interior -> a single f32 stage plane is ~5.76 MiB (> 4 MiB budget).
    let out_w = 1200usize;
    let out_h = 1200usize;
    let full_w = out_w + 2 * halo;
    let full_h = out_h + 2 * halo;
    let band = vec![1.0f32; full_w * full_h];
    let mut out = vec![0.0f32; out_w * out_h];
    prog.eval_plane_with_halo(&[band.as_slice()], full_w, full_h, &mut out);
    assert_eq!(out[out_w + 1], 1.0);
    let retained = STAGE_SCRATCH.with(|cell| cell.borrow().retained_bytes());
    assert!(
        retained <= MAX_STAGE_SCRATCH_BYTES,
        "STAGE_SCRATCH retained {retained} bytes, exceeding cap {MAX_STAGE_SCRATCH_BYTES}"
    );
}

#[test]
fn functional_bit_ops_propagate_returns_bool_for_unary_not() {
    use crate::point_expr::Program as PointProgram;

    // Boolean operands: `~` must lower to logical NOT (`Op::BitNot`) and match `point_expr`.
    let logical_cases: &[(&str, [f32; 2], f32)] = &[
        ("~bitand(b1 > 0, b2 > 0)", [1.0, 1.0], 0.0),
        ("~bitand(b1 > 0, b2 > 0)", [1.0, 0.0], 1.0),
        ("~bitand(b1 > 0, b2 > 0)", [0.0, 0.0], 1.0),
        ("~bitor(b1 > 0, b2 > 0)", [1.0, 0.0], 0.0),
        ("~bitor(b1 > 0, b2 > 0)", [0.0, 0.0], 1.0),
        ("~xor(b1 > 0, b2 > 0)", [1.0, 1.0], 1.0),
        ("~xor(b1 > 0, b2 > 0)", [1.0, 0.0], 0.0),
        ("~xor(b1 > 0, b2 > 0)", [0.0, 0.0], 1.0),
        ("~bitxor(b1 > 0, b2 > 0)", [1.0, 0.0], 0.0),
        ("~bitxor(b1 > 0, b2 > 0)", [1.0, 1.0], 1.0),
    ];

    for &(expr, bands, expected) in logical_cases {
        let vm = ExprProgram::compile(expr).unwrap();
        assert_eq!(
            vm.ops.last(),
            Some(&Op::BitNot),
            "expected Op::BitNot for boolean `{expr}`, got {:?}",
            vm.ops
        );
        let vm_val = vm.eval(&bands);
        assert_eq!(vm_val, expected, "expr_vm mismatch for `{expr}` on {bands:?}");

        let pt = PointProgram::parse(expr, 2).unwrap();
        let pt_val = pt.eval(0, &[f64::from(bands[0]), f64::from(bands[1])]);
        assert_eq!(
            f64::from(vm_val),
            pt_val,
            "point_expr parity mismatch for `{expr}` on {bands:?}"
        );
    }

    // Operator vs function-call equivalence.
    for bands in [[0.0f32, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]] {
        assert_eq!(
            ExprProgram::compile("~bitand(b1 > 0, b2 > 0)").unwrap().eval(&bands),
            ExprProgram::compile("~((b1 > 0) & (b2 > 0))").unwrap().eval(&bands)
        );
        assert_eq!(
            ExprProgram::compile("~bitor(b1 > 0, b2 > 0)").unwrap().eval(&bands),
            ExprProgram::compile("~((b1 > 0) | (b2 > 0))").unwrap().eval(&bands)
        );
    }

    // Non-boolean (and mixed) operands: `~` must lower to bitwise integer NOT (`Op::BitNotInt`)
    // and match `point_expr`.
    let bitwise_cases: &[(&str, [f32; 2], f32)] = &[
        ("~bitand(b1, b2)", [6.0, 3.0], -3.0),     // ~(6 & 3) = ~2 = -3
        ("~bitor(b1, b2)", [6.0, 3.0], -8.0),      // ~(6 | 3) = ~7 = -8
        ("~xor(b1, b2)", [6.0, 3.0], -6.0),        // ~(6 ^ 3) = ~5 = -6
        ("~bitxor(b1, b2)", [6.0, 3.0], -6.0),     // ~(6 ^ 3) = ~5 = -6
        ("~bitand(b1 > 0, b2)", [1.0, 3.0], -2.0), // ~(1 & 3) = ~1 = -2
    ];

    for &(expr, bands, expected) in bitwise_cases {
        let vm = ExprProgram::compile(expr).unwrap();
        assert_eq!(
            vm.ops.last(),
            Some(&Op::BitNotInt),
            "expected Op::BitNotInt for non-boolean `{expr}`, got {:?}",
            vm.ops
        );
        let vm_val = vm.eval(&bands);
        assert_eq!(vm_val, expected, "expr_vm mismatch for `{expr}` on {bands:?}");

        let pt = PointProgram::parse(expr, 2).unwrap();
        let pt_val = pt.eval(0, &[f64::from(bands[0]), f64::from(bands[1])]);
        assert_eq!(
            f64::from(vm_val),
            pt_val,
            "point_expr parity mismatch for `{expr}` on {bands:?}"
        );
    }
}

#[test]
fn tiny_pow2_mod_does_not_bypass_div_epsilon_guard() {
    // 2^-40 = 9.094947e-13 is a positive normal power of two, but < DIV_EPSILON (1e-12).
    // Lowering must NOT emit Op::ModPow2 (which skips the `< 1e-12` guard).
    let prog = ExprProgram::compile("b1 % 9.094947e-13").unwrap();
    assert_eq!(
        prog.ops.last(),
        Some(&Op::Mod),
        "tiny pow2 divisor < 1e-12 must lower to Op::Mod, got {:?}",
        prog.ops
    );
    assert!(prog.eval(&[1.5]).is_nan());
    let mut out = [0.0f32; 4];
    let b1 = [0.0f32, 1.5, -3.25, 42.0];
    prog.eval_row(&[b1], &mut out);
    assert!(out.iter().all(|v| v.is_nan()), "expected all NaN, got {out:?}");

    // Constant `% c` must agree bit-for-bit with dynamic `b1 % b2` on both scalar and row
    // paths, including fractional powers of two (`0.25` via `ModPow2`, `2^-39` via `Mod`),
    // exact multiples (`-4 % 4` must agree on `+0.0` sign bit), and extreme floats up to `±3e32`.
    let dyn_prog = ExprProgram::compile("b1 % b2").unwrap();
    let samples = [
        0.0f32,
        -0.0,
        4.0,
        -4.0,
        -256.0,
        1.5,
        -1.5,
        1e30,
        -1e30,
        3e32,
        -3e32,
        f32::NAN,
        f32::INFINITY,
    ];
    for (expr, c, expect_pow2) in [
        ("b1 % 4", 4.0f32, true),
        ("b1 % 256", 256.0f32, true),
        ("b1 % 0.25", 0.25f32, true),
        ("b1 % 1.8189894e-12", 1.8189894e-12f32, false),
        ("b1 % 9.094947e-13", 9.094947e-13f32, false),
    ] {
        let cp = ExprProgram::compile(expr).unwrap();
        assert_eq!(
            matches!(cp.ops.last(), Some(Op::ModPow2(_))),
            expect_pow2,
            "{expr}: ops={:?}",
            cp.ops
        );
        let mut row_const = [0.0f32; 13];
        let mut row_dyn = [0.0f32; 13];
        let c_row = [c; 13];
        cp.eval_row::<13>(&[samples], &mut row_const);
        dyn_prog.eval_row::<13>(&[samples, c_row], &mut row_dyn);
        for (i, &a) in samples.iter().enumerate() {
            let sc = cp.eval(&[a]);
            let sd = dyn_prog.eval(&[a, c]);
            assert_eq!(sc.is_nan(), sd.is_nan(), "{expr} on {a}: const={sc} dyn={sd}");
            assert_eq!(
                row_const[i].is_nan(),
                row_dyn[i].is_nan(),
                "{expr} row on {a}: const={} dyn={}",
                row_const[i],
                row_dyn[i]
            );
            if !sc.is_nan() {
                assert_eq!(
                    sc.to_bits(),
                    sd.to_bits(),
                    "{expr} scalar bits on {a}: const={sc} (0x{:08x}) vs dyn={sd} (0x{:08x})",
                    sc.to_bits(),
                    sd.to_bits()
                );
                assert_eq!(
                    row_const[i].to_bits(),
                    row_dyn[i].to_bits(),
                    "{expr} row bits on {a}: const={} vs dyn={}",
                    row_const[i],
                    row_dyn[i]
                );
            }
        }
    }
}

#[test]
fn expr_capabilities_contract_and_modpow2_overflow_parity() {
    // Explicit capability table invariants across CPU-f32, CPU-f64, and GPU-WGSL.
    const {
        assert!(ExprCapabilities::CPU_F32.spatial_ops);
        assert!(!ExprCapabilities::CPU_F64.spatial_ops);
        assert!(!ExprCapabilities::GPU_WGSL.spatial_ops);
    }
    for (caps, max_bands, max_ops) in [
        (ExprCapabilities::CPU_F32, MAX_EXPR_BANDS, OpBudget::Default(ExprProgram::MAX_OPS)),
        (ExprCapabilities::GPU_WGSL, GPU_MAX_BANDS, OpBudget::Hard(GPU_MAX_OPS)),
    ] {
        assert_eq!(caps.dialect, ExprDialect::TileF32);
        assert_eq!(caps.precision, ExprPrecision::F32);
        assert_eq!(caps.arithmetic, ExprArithmetic::Tile { div_epsilon: DIV_EPSILON });
        assert_eq!(caps.bitwise_width, 32);
        assert_eq!(caps.max_bands, Some(max_bands));
        assert_eq!(caps.max_ops, max_ops);
        assert!(caps.caret_pow());
        assert!(caps.nan_literal());
    }

    assert_eq!(ExprCapabilities::CPU_F64.dialect, ExprDialect::PointF64);
    assert_eq!(ExprCapabilities::CPU_F64.precision, ExprPrecision::F64);
    assert_eq!(ExprCapabilities::CPU_F64.arithmetic, ExprArithmetic::PointIeeeNanToNum);
    assert_eq!(ExprCapabilities::CPU_F64.bitwise_width, 64);
    assert_eq!(ExprCapabilities::CPU_F64.max_bands, None);
    assert_eq!(ExprCapabilities::CPU_F64.max_ops, OpBudget::NoBytecode);
    assert!(!ExprCapabilities::CPU_F64.caret_pow());
    assert!(!ExprCapabilities::CPU_F64.nan_literal());

    // `gpu_supports_call` matches `Op::gpu_supported()` without a duplicate allowlist.
    assert!(gpu_supports_call(ResolvedCall::In(3)));
    assert!(gpu_supports_call(ResolvedCall::Sqrt));
    assert!(gpu_supports_call(ResolvedCall::Where));
    assert!(!gpu_supports_call(ResolvedCall::IsFinite));
    assert!(!gpu_supports_call(ResolvedCall::IsNan));
    assert!(!gpu_supports_call(ResolvedCall::IsInf));
    assert!(!gpu_supports_call(ResolvedCall::Median(3)));
    assert!(!gpu_supports_call(ResolvedCall::Dx));
    assert!(!gpu_supports_call(ResolvedCall::FocalMean));
    assert!(!gpu_supports_call(ResolvedCall::Fmod));

    // ModPow2 overflow parity: `±f32::MAX % 0.5` must return `+0.0` (matching dynamic `Mod`),
    // while non-finite inputs return `NaN` in both scalar and row VM.
    let fast = ExprProgram::compile("b1 % 0.5").unwrap();
    assert_eq!(fast.ops.last(), Some(&Op::ModPow2(0.5)));
    let dyn_mod = ExprProgram::compile("b1 % b2").unwrap();
    let row_in = [f32::MAX, -f32::MAX, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 0.0, 0.0, 0.0];
    let row_c = [0.5f32; 8];
    let mut fast_row = [0.0f32; 8];
    let mut dyn_row = [0.0f32; 8];
    fast.eval_row::<8>(&[row_in], &mut fast_row);
    dyn_mod.eval_row::<8>(&[row_in, row_c], &mut dyn_row);
    for i in 0..2 {
        let fs = fast.eval(&[row_in[i]]);
        let ds = dyn_mod.eval(&[row_in[i], 0.5]);
        assert_eq!(fs.to_bits(), 0.0f32.to_bits(), "scalar ModPow2({})", row_in[i]);
        assert_eq!(fast_row[i].to_bits(), 0.0f32.to_bits(), "row ModPow2({})", row_in[i]);
        assert_eq!(ds.to_bits(), 0.0f32.to_bits(), "scalar Mod({})", row_in[i]);
        assert_eq!(dyn_row[i].to_bits(), 0.0f32.to_bits(), "row Mod({})", row_in[i]);
    }
    for i in 2..5 {
        assert!(fast.eval(&[row_in[i]]).is_nan());
        assert!(fast_row[i].is_nan());
        assert!(dyn_mod.eval(&[row_in[i], 0.5]).is_nan());
        assert!(dyn_row[i].is_nan());
    }

    // ModPow2 underflow parity: tiny negative dividend with huge power-of-two divisor
    // (`-2^-100 % 2^90`) where `a / c` underflows to `-0.0` must return `a + c == 2^90`.
    let c_big = 2.0f32.powi(90);
    let a_tiny_neg = -(2.0f32.powi(-100));
    let fast_big = ExprProgram::compile(&format!("b1 % {c_big:e}")).unwrap();
    assert_eq!(fast_big.ops.last(), Some(&Op::ModPow2(c_big)));
    let want_big = dyn_mod.eval(&[a_tiny_neg, c_big]);
    assert_eq!(fast_big.eval(&[a_tiny_neg]).to_bits(), want_big.to_bits());
    let mut big_row = [0.0f32; 4];
    fast_big.eval_row::<4>(&[[a_tiny_neg; 4]], &mut big_row);
    assert_eq!(big_row[0].to_bits(), want_big.to_bits());

    // Row VM division fast paths (band/band, computed numerator, literal denominator)
    // must all enforce the strict `< DIV_EPSILON` guard.
    let eps_below = f32::from_bits(DIV_EPSILON.to_bits() - 1);
    let p_bb = ExprProgram::compile("b1 / b2").unwrap();
    let p_comp = ExprProgram::compile("(b1 + 1) / b2").unwrap();
    let p_lit_nan = ExprProgram::compile(&format!("b1 / {eps_below:e}")).unwrap();
    let p_lit_ok = ExprProgram::compile("b1 / 1e-12").unwrap();
    let b1 = [1.0f32; 4];
    let b2 = [eps_below, -eps_below, DIV_EPSILON, -DIV_EPSILON];
    for prog in [&p_bb, &p_comp] {
        let mut out = [0.0f32; 4];
        prog.eval_row::<4>(&[b1, b2], &mut out);
        assert!(out[0].is_nan() && out[1].is_nan());
        assert!(out[2].is_finite() && out[3].is_finite());
    }
    let mut out_nan = [0.0f32; 4];
    let mut out_ok = [0.0f32; 4];
    p_lit_nan.eval_row::<4>(&[b1], &mut out_nan);
    p_lit_ok.eval_row::<4>(&[b1], &mut out_ok);
    assert!(out_nan.iter().all(|v| v.is_nan()));
    assert!(out_ok.iter().all(|v| v.is_finite()));
}

#[test]
fn fast_tan_asin_acos_hyperbolics_accuracy_and_edge_cases_1324() {
    // 1. tan(x): dense sweep across [-100, 100] + special values
    let mut max_tan_rel = 0.0f64;
    for i in -20_000..=20_000 {
        let x = (i as f32) * 0.005_03;
        let want = (x as f64).tan();
        if want.abs() > 1e4 {
            continue;
        }
        let got = fast_tan_f32(x) as f64;
        let denom = want.abs().max(1.0);
        max_tan_rel = max_tan_rel.max((got - want).abs() / denom);
    }
    assert!(
        max_tan_rel < 2e-6,
        "fast_tan_f32 max relative error {max_tan_rel:.3e} >= 2e-6"
    );
    assert_eq!(fast_tan_f32(0.0).to_bits(), 0.0f32.to_bits());
    assert_eq!(fast_tan_f32(-0.0).to_bits(), (-0.0f32).to_bits());
    assert!(fast_tan_f32(f32::NAN).is_nan());
    assert!(fast_tan_f32(f32::INFINITY).is_nan());
    assert!(fast_tan_f32(f32::NEG_INFINITY).is_nan());
    assert!((fast_tan_f32(10_000.0) - 10_000.0_f32.tan()).abs() < 1e-6);

    // Near-pole precision for tan(x): nearest f32 values on both sides of poles.
    let pole_cases = [
        core::f32::consts::FRAC_PI_2.next_down(),
        core::f32::consts::FRAC_PI_2,
        core::f32::consts::FRAC_PI_2.next_up(),
        (-core::f32::consts::FRAC_PI_2).next_down(),
        (-core::f32::consts::FRAC_PI_2).next_up(),
        252.898_21_f32.next_down(),
        252.898_21_f32, // 252.89820861816406_f32, ~4.19e-9 past 161*pi/2
        252.898_21_f32.next_up(),
        -252.898_21_f32,
    ];
    for x in pole_cases {
        let got = fast_tan_f32(x) as f64;
        let want = (x as f64).tan();
        let rel = (got - want).abs() / want.abs();
        assert!(
            rel < 1e-6,
            "fast_tan_f32({x:?}) near pole: got={got} want={want} rel={rel:.3e}"
        );
    }

    // 2. asin(x) and acos(x): dense sweep across [-1, 1] + domain/special values
    let mut max_asin_err = 0.0f64;
    let mut max_acos_err = 0.0f64;
    for i in -20_000..=20_000 {
        let x = (i as f32) / 20_000.0;
        let got_asin = fast_asin_f32(x) as f64;
        let want_asin = (x as f64).asin();
        max_asin_err = max_asin_err.max((got_asin - want_asin).abs());

        let got_acos = fast_acos_f32(x) as f64;
        let want_acos = (x as f64).acos();
        max_acos_err = max_acos_err.max((got_acos - want_acos).abs());
    }
    assert!(
        max_asin_err < 5e-7,
        "fast_asin_f32 max error {max_asin_err:.3e} >= 5e-7"
    );
    assert!(
        max_acos_err < 5e-7,
        "fast_acos_f32 max error {max_acos_err:.3e} >= 5e-7"
    );
    assert_eq!(fast_asin_f32(0.0).to_bits(), 0.0f32.to_bits());
    assert_eq!(fast_asin_f32(-0.0).to_bits(), (-0.0f32).to_bits());
    assert_eq!(fast_asin_f32(1.0), core::f32::consts::FRAC_PI_2);
    assert_eq!(fast_asin_f32(-1.0), -core::f32::consts::FRAC_PI_2);
    assert_eq!(fast_acos_f32(1.0), 0.0);
    assert_eq!(fast_acos_f32(-1.0), core::f32::consts::PI);
    assert_eq!(fast_acos_f32(0.0), core::f32::consts::FRAC_PI_2);
    for oob in [-1.0001_f32, 1.0001, -2.0, 2.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        assert!(fast_asin_f32(oob).is_nan(), "asin({oob}) should be NaN");
        assert!(fast_acos_f32(oob).is_nan(), "acos({oob}) should be NaN");
    }

    // 3. sinh(x) and cosh(x): sweep across [-89.4, 89.4] + overflow/special values
    let mut max_sinh_rel = 0.0f64;
    let mut max_cosh_rel = 0.0f64;
    for i in -17_880..=17_880 {
        let x = (i as f32) * 0.005;
        let got_s = fast_sinh_f32(x) as f64;
        let want_s = (x as f64).sinh();
        let denom_s = want_s.abs().max(1e-7);
        max_sinh_rel = max_sinh_rel.max((got_s - want_s).abs() / denom_s);

        let got_c = fast_cosh_f32(x) as f64;
        let want_c = (x as f64).cosh();
        max_cosh_rel = max_cosh_rel.max((got_c - want_c).abs() / want_c.abs());
    }
    assert!(
        max_sinh_rel < 2e-6,
        "fast_sinh_f32 max relative error {max_sinh_rel:.3e} >= 2e-6"
    );
    assert!(
        max_cosh_rel < 2e-6,
        "fast_cosh_f32 max relative error {max_cosh_rel:.3e} >= 2e-6"
    );
    assert_eq!(fast_sinh_f32(0.0).to_bits(), 0.0f32.to_bits());
    assert_eq!(fast_sinh_f32(-0.0).to_bits(), (-0.0f32).to_bits());
    assert_eq!(fast_cosh_f32(0.0), 1.0);
    assert_eq!(fast_cosh_f32(-0.0), 1.0);
    assert!(fast_sinh_f32(89.0).is_finite());
    assert!(fast_cosh_f32(89.0).is_finite());
    assert_eq!(fast_sinh_f32(100.0), f32::INFINITY);
    assert_eq!(fast_sinh_f32(-100.0), f32::NEG_INFINITY);
    assert_eq!(fast_sinh_f32(f32::INFINITY), f32::INFINITY);
    assert_eq!(fast_sinh_f32(f32::NEG_INFINITY), f32::NEG_INFINITY);
    assert!(fast_sinh_f32(f32::NAN).is_nan());
    assert_eq!(fast_cosh_f32(100.0), f32::INFINITY);
    assert_eq!(fast_cosh_f32(-100.0), f32::INFINITY);
    assert_eq!(fast_cosh_f32(f32::INFINITY), f32::INFINITY);
    assert_eq!(fast_cosh_f32(f32::NEG_INFINITY), f32::INFINITY);
    assert!(fast_cosh_f32(f32::NAN).is_nan());

    // 4. tanh(x): sweep across [-20, 20] + saturation/special values
    let mut max_tanh_err = 0.0f64;
    for i in -20_000..=20_000 {
        let x = (i as f32) * 0.001;
        let got = fast_tanh_f32(x) as f64;
        let want = (x as f64).tanh();
        max_tanh_err = max_tanh_err.max((got - want).abs());
    }
    assert!(
        max_tanh_err < 5e-7,
        "fast_tanh_f32 max error {max_tanh_err:.3e} >= 5e-7"
    );
    assert_eq!(fast_tanh_f32(0.0).to_bits(), 0.0f32.to_bits());
    assert_eq!(fast_tanh_f32(-0.0).to_bits(), (-0.0f32).to_bits());
    assert_eq!(fast_tanh_f32(20.0), 1.0);
    assert_eq!(fast_tanh_f32(-20.0), -1.0);
    assert_eq!(fast_tanh_f32(f32::INFINITY), 1.0);
    assert_eq!(fast_tanh_f32(f32::NEG_INFINITY), -1.0);
    assert!(fast_tanh_f32(f32::NAN).is_nan());

    // Monotonicity of tanh(x) for adjacent f32 values approaching saturation around 8.5.
    let mut x = 8.4_f32;
    let mut prev = fast_tanh_f32(x);
    for _ in 0..200_000 {
        let next_x = x.next_up();
        let next_v = fast_tanh_f32(next_x);
        assert!(
            next_v >= prev,
            "fast_tanh_f32 non-monotonic: tanh({x:?})={prev:?} > tanh({next_x:?})={next_v:?}"
        );
        x = next_x;
        prev = next_v;
        if x > 9.1_f32 {
            break;
        }
    }
    assert_eq!(fast_tanh_f32(8.5_f32), 0.999_999_94_f32);
    assert_eq!(fast_tanh_f32(8.5_f32.next_up()), 0.999_999_94_f32);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn transcendental_rows_match_scalar_and_edge_cases_1324() {
    let inputs: [f32; 17] = [
        0.0,
        -0.0,
        0.25,
        -0.25,
        0.5,
        -0.5,
        0.999,
        -0.999,
        1.0,
        -1.0,
        1.5,
        -1.5,
        89.0,
        100.0,
        -100.0,
        f32::INFINITY,
        f32::NAN,
    ];
    for expr in [
        "tan(b1)",
        "asin(b1)",
        "acos(b1)",
        "atan(b1)",
        "sinh(b1)",
        "cosh(b1)",
        "tanh(b1)",
    ] {
        let prog = ExprProgram::compile(expr).unwrap();
        let mut row_out = [0.0f32; 17];
        prog.eval_row::<17>(&[inputs], &mut row_out);
        for (i, &x) in inputs.iter().enumerate() {
            let scalar = prog.eval(&[x]);
            let row = row_out[i];
            if scalar.is_nan() {
                assert!(row.is_nan(), "{expr}({x}): expected NaN, got {row}");
            } else if scalar.is_infinite() {
                assert_eq!(row, scalar, "{expr}({x}): inf mismatch");
            } else {
                let tol = 2e-6 * scalar.abs().max(1.0);
                assert!(
                    (row - scalar).abs() <= tol && row.is_sign_negative() == scalar.is_sign_negative(),
                    "{expr}({x}): row={row} vs scalar={scalar}"
                );
            }
        }
    }
}
