//! Single compile-time operation metadata declaration for pilot shared expression ops
//! (`sqrt`, `bitand`, `arctan2`).
//!
//! All backend bindings — canonical name and dialect-specific aliases, arity, operand-dependent
//! result kind / boolean propagation, `point_expr` (`f64`) lowering and evaluation, `expr_vm`
//! (`f32`) lowering, scalar/row dispatch (including explicit bindings to specialized SIMD/fast
//! kernels), GPU wire opcode IDs, WGSL switch-case generation, and the cross-backend test
//! cases in [`PILOT_EXPR_CASES`] — derive from `with_pilot_expr_ops!`.

/// Single compile-time declaration for the 3 pilot operations (`sqrt`, `bitand`, `arctan2`).
///
/// Invoke with a consumer macro `$callback` and optional context tokens `$ctx` that are passed
/// through verbatim inside `[ ... ]` as the first argument to `$callback!`.
macro_rules! with_pilot_expr_ops {
    ($callback:ident $(, $($ctx:tt)*)?) => {
        $callback! {
            $( [ $($ctx)* ] )?
            // name, tile-only aliases, arity, result kind, plain in `point_expr`,
            // `point_expr` binding, scalar kernel, row kernel, GPU wire ID, WGSL function,
            // test cases `[args] => point_expr result, tile result` (literal oracles; `point_expr`
            // applies NumPy `nan_to_num` to non-finite results of non-NaN inputs, tiles keep NaN).
            Sqrt: "sqrt", [], Unary, AlwaysDouble, true,
                UnaryFn(f64::sqrt), eval_sqrt_scalar, Elementwise(eval_sqrt_f32), 13, "eval_sqrt_f32", cases[
                    [4.0] => 2.0, 2.0;
                    [2.0] => core::f64::consts::SQRT_2, core::f32::consts::SQRT_2;
                    [0.0] => 0.0, 0.0;
                    [-0.0] => -0.0, -0.0;
                    [-1.0] => 0.0, f32::NAN;
                    [f64::INFINITY] => f64::MAX, f32::INFINITY;
                    [f64::NAN] => f64::NAN, f32::NAN;
                ];
            BitAnd: "bitand", [], Binary, JoinOperands, false,
                BitOp(And), eval_bitand_scalar, Elementwise(eval_bitand_f32), 33, "eval_bitand_f32", cases[
                    [12.0, 10.0] => 8.0, 8.0;
                    [-1.0, 6.0] => 6.0, 6.0;
                    [-8.0, -3.0] => -8.0, -8.0;
                    // `point_expr` takes whole numbers only; tiles truncate toward zero.
                    [2.5, 3.0] => 0.0, 2.0;
                    [f64::INFINITY, 1.0] => 0.0, f32::NAN;
                    [f64::NAN, 1.0] => f64::NAN, f32::NAN;
                ];
            Arctan2: "arctan2", ["atan2"], Binary, AlwaysDouble, false,
                BinaryFn(f64::atan2), eval_arctan2_scalar,
                Specialized(wasm_simd = eval_atan2_row_wasm, fallback = eval_arctan2_row_scalar_f32), 42, "eval_arctan2_f32", cases[
                    [1.0, 1.0] => core::f64::consts::FRAC_PI_4, core::f32::consts::FRAC_PI_4;
                    [1.0, -1.0] => 2.356_194_490_192_345, 2.356_194_5;
                    [-1.0, -1.0] => -2.356_194_490_192_345, -2.356_194_5;
                    [-1.0, 1.0] => -core::f64::consts::FRAC_PI_4, -core::f32::consts::FRAC_PI_4;
                    [0.0, 0.0] => 0.0, 0.0;
                    [-0.0, 0.0] => -0.0, -0.0;
                    [0.0, -0.0] => core::f64::consts::PI, core::f32::consts::PI;
                    [-0.0, -0.0] => -core::f64::consts::PI, -core::f32::consts::PI;
                    [0.0, -1.0] => core::f64::consts::PI, core::f32::consts::PI;
                    [-0.0, -1.0] => -core::f64::consts::PI, -core::f32::consts::PI;
                    [1.0, -0.0] => core::f64::consts::FRAC_PI_2, core::f32::consts::FRAC_PI_2;
                    [-1.0, -0.0] => -core::f64::consts::FRAC_PI_2, -core::f32::consts::FRAC_PI_2;
                    [f64::INFINITY, f64::INFINITY] => core::f64::consts::FRAC_PI_4, core::f32::consts::FRAC_PI_4;
                    [f64::INFINITY, f64::NEG_INFINITY] => 2.356_194_490_192_345, 2.356_194_5;
                    [f64::NEG_INFINITY, f64::NEG_INFINITY] => -2.356_194_490_192_345, -2.356_194_5;
                    [f64::NEG_INFINITY, f64::INFINITY] => -core::f64::consts::FRAC_PI_4, -core::f32::consts::FRAC_PI_4;
                    [f64::INFINITY, 1.0] => core::f64::consts::FRAC_PI_2, core::f32::consts::FRAC_PI_2;
                    [f64::NEG_INFINITY, 1.0] => -core::f64::consts::FRAC_PI_2, -core::f32::consts::FRAC_PI_2;
                    [1.0, f64::INFINITY] => 0.0, 0.0;
                    [-1.0, f64::INFINITY] => -0.0, -0.0;
                    [1.0, f64::NEG_INFINITY] => core::f64::consts::PI, core::f32::consts::PI;
                    [-1.0, f64::NEG_INFINITY] => -core::f64::consts::PI, -core::f32::consts::PI;
                    [f64::NAN, 1.0] => f64::NAN, f32::NAN;
                ];
        }
    };
}
pub(crate) use with_pilot_expr_ops;

macro_rules! pilot_arity_count {
    (Unary) => {
        1usize
    };
    (Binary) => {
        2usize
    };
}
pub(crate) use pilot_arity_count;

macro_rules! pilot_wgsl_case_str {
    ($variant:ident, Unary, $wire:literal, $wgsl_fn:literal) => {
        concat!(
            "            case ",
            stringify!($wire),
            "u: { // ",
            stringify!($variant),
            "\n",
            "                let a = stack[sp - 1u];\n",
            "                stack[sp - 1u] = ",
            $wgsl_fn,
            "(a);\n",
            "            }\n",
        )
    };
    ($variant:ident, Binary, $wire:literal, $wgsl_fn:literal) => {
        concat!(
            "            case ",
            stringify!($wire),
            "u: { // ",
            stringify!($variant),
            "\n",
            "                sp -= 1u;\n",
            "                let a = stack[sp - 1u];\n",
            "                let b = stack[sp];\n",
            "                stack[sp - 1u] = ",
            $wgsl_fn,
            "(a, b);\n",
            "            }\n",
        )
    };
}

macro_rules! emit_pilot_wgsl {
    (
        $($variant:ident: $name:literal, [$($alias:literal),*], $arity:ident, $result_kind:ident, $point_plain:literal,
            $point_kind:ident($($point_arg:tt)*), $vm_scalar:ident, $vm_row_kind:ident($($vm_row_arg:tt)*), $wire:literal, $wgsl_fn:literal, cases $cases:tt;)*
    ) => {
        /// Generated WGSL `switch` cases for the pilot expression operations, spliced into
        /// `crates/cogzilla-gpu/src/shaders/common_expr_vm.wgsl` at compile/init time.
        pub const PILOT_WGSL_SWITCH_CASES: &str = concat!(
            $( pilot_wgsl_case_str!($variant, $arity, $wire, $wgsl_fn), )*
        );
    };
}

with_pilot_expr_ops!(emit_pilot_wgsl);

/// One declared input and the result each dialect must produce for it.
#[doc(hidden)]
#[derive(Debug)]
pub struct PilotCase {
    pub args: &'static [f64],
    /// `point_expr` (`f64`, TiTiler point/statistics semantics).
    pub point: f64,
    /// Tile rendering (`expr_vm` scalar and row, WGSL).
    pub tile: f32,
}

impl PilotCase {
    /// `got` matches `want` when both are NaN, or the signs agree and the relative error is
    /// within `rel` (exact for zeros and infinities).
    pub fn matches(got: f64, want: f64, rel: f64) -> bool {
        (got.is_nan() && want.is_nan())
            || (got.is_sign_negative() == want.is_sign_negative()
                && (got == want
                    || (got.is_finite() && want.is_finite() && (got - want).abs() <= rel * want.abs())))
    }
}

/// A declared operation, every spelling the tile dialect accepts, and its cases.
#[doc(hidden)]
#[derive(Debug)]
pub struct PilotOpCases {
    pub name: &'static str,
    pub tile_aliases: &'static [&'static str],
    pub arity: usize,
    pub cases: &'static [PilotCase],
}

impl PilotOpCases {
    /// The call expression over `b1`.. for `spelling`.
    pub fn call(&self, spelling: &str) -> String {
        let args: Vec<String> = (1..=self.arity).map(|i| format!("b{i}")).collect();
        format!("{spelling}({})", args.join(", "))
    }
}

macro_rules! pilot_cases {
    ([$( [$($arg:expr),+] => $point:expr, $tile:expr; )*]) => {
        &[$( PilotCase { args: &[$($arg),+], point: $point, tile: $tile }, )*]
    };
}

macro_rules! emit_pilot_cases {
    (
        $($variant:ident: $name:literal, [$($alias:literal),*], $arity:ident, $result_kind:ident, $point_plain:literal,
            $point_kind:ident($($point_arg:tt)*), $vm_scalar:ident, $vm_row_kind:ident($($vm_row_arg:tt)*), $wire:literal, $wgsl_fn:literal, cases $cases:tt;)*
    ) => {
        /// Declared cases for every pilot operation; the kernel and GPU parity tests iterate it.
        #[doc(hidden)]
        pub const PILOT_EXPR_CASES: &[PilotOpCases] = &[$(
            PilotOpCases {
                name: $name,
                tile_aliases: &[$($alias),*],
                arity: pilot_arity_count!($arity),
                cases: pilot_cases!($cases),
            },
        )*];
    };
}

with_pilot_expr_ops!(emit_pilot_cases);

#[cfg(test)]
mod tests {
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
            let point = Program::parse(&expr, op.arity).unwrap();
            for case in op.cases {
                let got = point.eval(0, case.args);
                assert!(PilotCase::matches(got, case.point, 1e-15), "point {expr} {:?}: {got} != {}", case.args, case.point);
            }
            for spelling in core::iter::once(op.name).chain(op.tile_aliases.iter().copied()) {
                let expr = op.call(spelling);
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
}
