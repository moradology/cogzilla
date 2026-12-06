use super::{PILOT_EXPR_CASES, PilotCase};
use crate::expr_vm::ExprProgram;
use crate::point_expr::Program;

/// Tile tolerance: the fast row `atan2` kernels are a few ulps from libm.
const TILE_REL: f64 = 4e-6;

#[test]
fn pilot_case_requires_exact_infinity() {
    assert!(PilotCase::matches(f64::INFINITY, f64::INFINITY, TILE_REL));
    assert!(!PilotCase::matches(f64::MAX, f64::INFINITY, TILE_REL));
    assert!(!PilotCase::matches(-f64::MAX, f64::NEG_INFINITY, TILE_REL));
}

/// Every declared case through `point_expr`, the scalar VM, and the row VM under every tile
/// spelling. Rows run each case alone (4 SIMD lanes plus a scalar tail) and all cases
/// interleaved, so the `wasm32` `simd128` kernel, its exceptional-value fallback, and the
/// scalar tail all see every input. CI also runs this on `wasm32` with and without `simd128`.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn expr_pilot_declared_cases() {
    const ALL: usize = 32;
    for op in PILOT_EXPR_CASES {
        assert!(!op.cases.is_empty() && op.cases.len() <= ALL, "{}: declare 1..={ALL} cases", op.name);
        let expr = op.call(op.name);
        let point = Program::parse(&expr, op.arity);
        assert_eq!(point.is_ok(), op.supports_point, "point dialect: {expr}");
        if let Ok(point) = point {
            for case in op.cases {
                let got = point.eval(0, case.args);
                assert!(PilotCase::matches(got, case.point, 1e-15), "point {expr} {:?}: {got} != {}", case.args, case.point);
            }
        }
        for spelling in core::iter::once(op.name).chain(op.tile_aliases.iter().copied()) {
            let expr = op.call(spelling);
            if spelling != op.name {
                assert!(Program::parse(&expr, op.arity).is_err(), "tile-only alias: {expr}");
            }
            let prog = ExprProgram::compile(&expr).unwrap();
            let check = |got: f32, case: &PilotCase, path: &str| {
                assert!(
                    PilotCase::matches(got.into(), case.tile.into(), TILE_REL),
                    "{path} {expr} {:?}: {got} != {}",
                    case.args,
                    case.tile
                );
            };
            let slot_args = |case: &PilotCase| -> Vec<f32> {
                prog.used_bands.iter().map(|&b| case.args[usize::from(b) - 1] as f32).collect()
            };
            for case in op.cases {
                check(prog.eval(&slot_args(case)), case, "scalar");
                let rows: Vec<[f32; 5]> = slot_args(case).into_iter().map(|v| [v; 5]).collect();
                let mut out = [0.0f32; 5];
                prog.eval_row(&rows, &mut out);
                for got in out {
                    check(got, case, "row");
                }
            }
            let mut rows = vec![[0.0f32; ALL]; prog.used_bands.len()];
            for lane in 0..ALL {
                for (slot, v) in slot_args(&op.cases[lane % op.cases.len()]).into_iter().enumerate() {
                    rows[slot][lane] = v;
                }
            }
            let mut out = [0.0f32; ALL];
            prog.eval_row(&rows, &mut out);
            for (lane, got) in out.into_iter().enumerate() {
                check(got, &op.cases[lane % op.cases.len()], "interleaved row");
            }
        }
    }
}
