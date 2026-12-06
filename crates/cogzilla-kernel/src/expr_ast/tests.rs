use crate::expr_vm::ExprProgram;
use crate::point_expr::Program as PointProgram;

fn eval_both(expr: &str, bands_f64: &[f64]) -> (f32, f64) {
    let vm = ExprProgram::compile(expr)
        .unwrap_or_else(|e| panic!("expr_vm failed to compile `{expr}`: {e}"));
    let pt = PointProgram::parse(expr, bands_f64.len())
        .unwrap_or_else(|e| panic!("point_expr failed to parse `{expr}`: {e}"));
    let vm_bands: Vec<f32> = vm
        .used_bands
        .iter()
        .map(|&b| bands_f64[(b - 1) as usize] as f32)
        .collect();
    (vm.eval(&vm_bands), pt.eval(0, bands_f64))
}

#[test]
fn expr_vm_and_point_expr_agree_on_shared_corpus() {
    // 4 bands with clean integer values (so bitwise, shift, floor-div, mod, and
    // arithmetic are exact in both f32 and f64).
    let bands = [77.0_f64, 81.0, 4.0, 21824.0];

    // Exact agreement (integers, comparisons, bitwise, shifts, unary, where, predicates).
    let exact_corpus = [
        // Arithmetic & precedence
        "b1 + b2",
        "b2 - b1",
        "b1 * b3",
        "b1 + b2 * b3",
        "(b1 + b2) * -b3",
        "-b3 ** 2",
        "b3 ** 2 ** 2",
        "2 ** -3",
        "b1 // 7",
        "b1 % 7",
        "b1 % 8",
        "(-b1) % 7",
        "b1 % (-7)",
        // Unary
        "-b1",
        "+b1",
        "-(b2 - b1)",
        "~b1",
        // Comparisons
        "b1 < b2",
        "b1 <= b2",
        "b1 > b2",
        "b1 >= b2",
        "b1 == b1",
        "b1 != b2",
        "b1 == b2",
        // Bitwise & logical `|`, `&`, `~`, shifts
        "(b1 > 50) & (b2 < 100)",
        "(b1 > 100) | (b2 > 50)",
        "~(b1 > 100)",
        "b1 & b2",
        "b1 | b2",
        "b1 << 2",
        "b1 >> 2",
        "1 + 2 << 1",
        "b1 & 3 << 2",
        "b1 << 1 < 1000",
        "~(b1 << 1)",
        "b4 >> 8 & 3 == 1",
        // Functional bitwise & QA helpers
        "bitand(b4, 24) == 0",
        "bitor(8, 4)",
        "xor(10, 12)",
        "bitxor(b1, b2)",
        "bitnot(8)",
        "shl(3, 4)",
        "shr(b4, 8) & 3",
        "bit(b4, 3)",
        "~bit(b4, 3)",
        "in(b3, 1, 2, 3, 4, 9)",
        "~in(b3, 1, 2, 3, 8, 9)",
        // Conditional `where`
        "where(b1 > b2, b1, b2)",
        "where((b1 > 50) & (b2 > 50), b1 + b2, 0)",
        "where(b1 == b2, 1, -1)",
        // Rounding / min-max / predicates (non-halfway values)
        "floor(b1 / 7)",
        "ceil(b1 / 7)",
        "round(b1 / 7)",
        "minimum(b1, b2)",
        "maximum(b1, b2)",
        "isfinite(b1)",
        "isnan(b1)",
        "isinf(b1)",
        // Logical NOT over predicates, boolean `where`, and boolean combinations (#1184)
        "~isfinite(b1)",
        "~isnan(b1)",
        "~isinf(b1)",
        "~~isfinite(b1)",
        "where(~isfinite(b1), 0, b1)",
        "where(~isnan(b1), b1, 0)",
        "~where(b1 > 50, isfinite(b2), isnan(b2))",
        "~where(b1 > 100, isfinite(b2), isnan(b2))",
        "~where(b1 > 50, b1, b2)",
        "~(isnan(b1) | isinf(b1))",
        "~(isfinite(b1) & (b1 > 50))",
        "~bitand(b1 > 50, b2 > 50)",
        "~bitor(b1 > 100, b2 > 50)",
        "~xor(b1 > 50, b2 > 50)",
        "~bitxor(b1 > 100, b2 > 50)",
        "~bitand(b1, b2)",
        "~bitor(b1, b2)",
        "~xor(b1, b2)",
        // Case-insensitive band names & multi-band indexing
        "B1 + B2 + b3 + B4",
    ];

    for expr in exact_corpus {
        let (vm_val, pt_val) = eval_both(expr, &bands);
        assert_eq!(
            vm_val as f64, pt_val,
            "exact parity mismatch for `{expr}`: expr_vm={vm_val}, point_expr={pt_val}"
        );
    }

    // Predicate & logical-NOT parity over non-finite inputs (NaN, +inf, -inf) (#1184).
    let nonfinite_exprs = [
        "isfinite(b1)",
        "isnan(b1)",
        "isinf(b1)",
        "~isfinite(b1)",
        "~isnan(b1)",
        "~isinf(b1)",
        "where(~isfinite(b1), 0, b1)",
        "~(isnan(b1) | isinf(b1))",
    ];
    for sample in [5.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for expr in nonfinite_exprs {
            let (vm_val, pt_val) = eval_both(expr, &[sample]);
            assert_eq!(
                vm_val as f64, pt_val,
                "non-finite parity mismatch for `{expr}` on {sample}: expr_vm={vm_val}, point_expr={pt_val}"
            );
        }
    }

    // Floating-point & transcendental corpus: agree within f32 precision (~1e-5 relative).
    let float_corpus = [
        "(b2 - b1) / (b2 + b1)",
        "2.5 * (b2 - b1) / (b2 + 6 * b1 - 7.5 * b3 + 1)",
        "sqrt(b1)",
        "abs(-b1 / 3)",
        "exp(b3 / 10)",
        "expm1(b3 / 10)",
        "log(b1)",
        "log10(b1)",
        "log1p(b1)",
        "sin(b3)",
        "cos(b3)",
        "tan(b3)",
        "arcsin(b3 / 10)",
        "arccos(b3 / 10)",
        "arctan(b3)",
        "arctan2(b1, b2)",
        "sinh(b3 / 10)",
        "cosh(b3 / 10)",
        "tanh(b3 / 10)",
    ];

    for expr in float_corpus {
        let (vm_val, pt_val) = eval_both(expr, &bands);
        let diff = ((vm_val as f64) - pt_val).abs();
        let tol = 1e-5 * pt_val.abs().max(1.0);
        assert!(
            diff <= tol,
            "float parity mismatch for `{expr}`: expr_vm={vm_val}, point_expr={pt_val}, diff={diff}, tol={tol}"
        );
    }
}

#[test]
fn expr_vm_and_point_expr_documented_divergences_and_shared_rejections() {
    // Intentional divergence 1: division-by-zero guard.
    // - expr_vm returns NaN (transparent/nodata pixel in tile rendering) when |denom| < 1e-12.
    // - point_expr applies numpy `nan_to_num` when all referenced bands are finite
    //   (1/0 -> f64::MAX, 0/0 -> 0.0).
    let (vm_inf, pt_inf) = eval_both("b1 / b2", &[1.0, 0.0]);
    assert!(vm_inf.is_nan());
    assert_eq!(pt_inf, f64::MAX);

    let (vm_nan, pt_nan) = eval_both("b1 / b2", &[0.0, 0.0]);
    assert!(vm_nan.is_nan());
    assert_eq!(pt_nan, 0.0);

    // Unified `round` on exact half-way values (#932):
    // Both `expr_vm` (`f32::round_ties_even`), `point_expr` (`f64::round_ties_even`),
    // and WGSL `round()` (spec §17.4.37) use round-half-to-even (matching NumPy).
    for (input, expected) in [
        (-2.5, -2.0),
        (-1.5, -2.0),
        (0.5, 0.0),
        (1.5, 2.0),
        (2.5, 2.0),
    ] {
        let (vm_half, pt_half) = eval_both("round(b1)", &[input]);
        assert_eq!(
            vm_half as f64, expected,
            "expr_vm round({input}) expected {expected}, got {vm_half}"
        );
        assert_eq!(
            pt_half, expected,
            "point_expr round({input}) expected {expected}, got {pt_half}"
        );
    }

    // Shared syntax rejections via the unified `expr_ast` parser:
    let rejected = [
        "b1 < b2 < 3",
        "b1 > 100 | b2 > 5",
        "(b1 + b2",
        "b1 +",
        "b1 b2",
        "b1 = b2",
        "b1 ! b2",
        &format!("{}b1{}", "(".repeat(100), ")".repeat(100)),
    ];
    for bad in rejected {
        assert!(
            ExprProgram::compile(bad).is_err(),
            "expr_vm should reject `{bad}`"
        );
        assert!(
            PointProgram::parse(bad, 2).is_err(),
            "point_expr should reject `{bad}`"
        );
    }
}

#[test]
fn expr_dialect_corpus_signed_zero_tiny_mod_case_and_shift_width() {
    // 1. Signed-zero quadrants for `arctan2`: both evaluators follow IEEE-754.
    for (y, x, expected) in [
        (0.0_f64, -0.0_f64, std::f64::consts::PI),
        (-0.0_f64, -0.0_f64, -std::f64::consts::PI),
        (0.0_f64, 0.0_f64, 0.0_f64),
        (-0.0_f64, 0.0_f64, -0.0_f64),
    ] {
        let (vm_val, pt_val) = eval_both("arctan2(b1, b2)", &[y, x]);
        assert!(
            ((vm_val as f64) - expected).abs() < 1e-5,
            "expr_vm arctan2({y}, {x}): got {vm_val}, expected {expected}"
        );
        assert!(
            (pt_val - expected).abs() < 1e-12,
            "point_expr arctan2({y}, {x}): got {pt_val}, expected {expected}"
        );
        assert_eq!(vm_val.is_sign_negative(), expected.is_sign_negative());
        assert_eq!(pt_val.is_sign_negative(), expected.is_sign_negative());
    }

    // 2. Tiny power-of-two `%` divisor (`2^-40 = 9.094947e-13 < 1e-12`):
    // TileF32 (`expr_vm`) must apply the `< 1e-12` divisor guard and return NaN.
    let vm_tiny = ExprProgram::compile("b1 % 9.094947e-13").unwrap();
    assert!(vm_tiny.eval(&[1.5]).is_nan());

    // 3. `1 << 32` dialect expectation:
    // TileF32 shifts in 32-bit width (`>= 32 -> 0.0`), PointF64 shifts in 64-bit (`2^32`).
    let (vm_shl, pt_shl) = eval_both("1 << 32", &[1.0]);
    assert_eq!(vm_shl, 0.0);
    assert_eq!(pt_shl, 4_294_967_296.0);

    // 4. Mixed-case function calls agree across both dialects.
    let bands = [77.0_f64, 81.0];
    let (vm_sqrt, pt_sqrt) = eval_both("sQrT(B1)", &bands);
    assert!(((vm_sqrt as f64) - pt_sqrt).abs() < 1e-5);
    let (vm_min, pt_min) = eval_both("MINIMUM(b1, b2)", &bands);
    assert_eq!(vm_min as f64, pt_min);
    assert_eq!(pt_min, 77.0);
    let (vm_not, pt_not) = eval_both("~ISNAN(B1)", &bands);
    assert_eq!(vm_not as f64, pt_not);
    assert_eq!(pt_not, 1.0);

    // 5. Denominator guard boundary `1e-12 <= |d| < 1e-6` (both signs):
    // Both `expr_vm` and `point_expr` return finite agreeing quotients; `|d| < 1e-12` -> NaN in `expr_vm`.
    for d in [1e-9_f64, -1e-9_f64, 1e-7_f64, -1e-7_f64] {
        let (vm_q, pt_q) = eval_both("b1 / b2", &[1.0, d]);
        assert!(vm_q.is_finite(), "expected finite for d={d}, got {vm_q}");
        let rel = ((vm_q as f64) - pt_q).abs() / pt_q.abs();
        assert!(rel < 1e-5, "d={d}: vm={vm_q} vs pt={pt_q} (rel={rel})");
    }
    for d in [1e-13_f64, -1e-13_f64] {
        let (vm_q, _) = eval_both("b1 / b2", &[1.0, d]);
        assert!(vm_q.is_nan(), "expected NaN for d={d}, got {vm_q}");
    }

    // 6. Mixed boolean/numeric `where` under `~` lowers to integer NOT in both dialects,
    //    and out-of-range `bit(x, 32)` returns NaN in tile (0.0 via nan_to_num in point).
    let (vm_mix, pt_mix) = eval_both("~where(b1 > 50, isfinite(b2), b2)", &[77.0, 81.0]);
    assert_eq!(vm_mix, -2.0);
    assert_eq!(pt_mix, -2.0);

    let (vm_bit32, pt_bit32) = eval_both("bit(b1, 32)", &[77.0]);
    assert!(vm_bit32.is_nan());
    assert_eq!(pt_bit32, 0.0);

    // 7. PointF64 result policy on infinite band input (non-NaN triggers nan_to_num).
    let pt_inf = PointProgram::parse("b1 + 1", 1).unwrap();
    assert_eq!(pt_inf.eval(0, &[f64::INFINITY]), f64::MAX);
}
