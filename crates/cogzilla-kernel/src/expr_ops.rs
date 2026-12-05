//! Single compile-time operation metadata declaration for pilot shared expression ops
//! (`sqrt`, `bitand`, `arctan2`).
//!
//! All backend bindings — canonical name and dialect-specific aliases, arity, operand-dependent
//! result kind / boolean propagation, `point_expr` (`f64`) lowering and evaluation, `expr_vm`
//! (`f32`) lowering, scalar/row dispatch (including explicit bindings to specialized SIMD/fast
//! kernels), GPU wire opcode IDs, and WGSL switch-case generation — derive
//! from `with_pilot_expr_ops!`.

/// Single compile-time declaration for the 3 pilot operations (`sqrt`, `bitand`, `arctan2`).
///
/// Invoke with a consumer macro `$callback` and optional context tokens `$ctx` that are passed
/// through verbatim inside `[ ... ]` as the first argument to `$callback!`.
macro_rules! with_pilot_expr_ops {
    ($callback:ident $(, $($ctx:tt)*)?) => {
        $callback! {
            $( [ $($ctx)* ] )?
            // name, tile-only aliases, arity, result kind, plain in `point_expr`,
            // `point_expr` binding, scalar kernel, row kernel, GPU wire ID, WGSL function
            Sqrt: "sqrt", [], Unary, AlwaysDouble, true,
                UnaryFn(f64::sqrt), eval_sqrt_scalar, Elementwise(eval_sqrt_f32), 13, "eval_sqrt_f32";
            BitAnd: "bitand", [], Binary, JoinOperands, false,
                BitOp(And), eval_bitand_scalar, Elementwise(eval_bitand_f32), 33, "eval_bitand_f32";
            Arctan2: "arctan2", ["atan2"], Binary, AlwaysDouble, false,
                BinaryFn(f64::atan2), eval_arctan2_scalar,
                Specialized(wasm_simd = eval_atan2_row_wasm, fallback = eval_arctan2_row_scalar_f32), 42, "eval_arctan2_f32";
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
            $point_kind:ident($($point_arg:tt)*), $vm_scalar:ident, $vm_row_kind:ident($($vm_row_arg:tt)*), $wire:literal, $wgsl_fn:literal;)*
    ) => {
        /// Generated WGSL `switch` cases for the pilot expression operations, spliced into
        /// `crates/cogzilla-gpu/src/shaders/common_expr_vm.wgsl` at compile/init time.
        pub const PILOT_WGSL_SWITCH_CASES: &str = concat!(
            $( pilot_wgsl_case_str!($variant, $arity, $wire, $wgsl_fn), )*
        );
    };
}

with_pilot_expr_ops!(emit_pilot_wgsl);

#[cfg(test)]
mod tests {
    use crate::expr_vm::ExprProgram;

    /// Runs natively and on `wasm32` with and without `simd128`: lanes 0..4 take the SIMD path,
    /// 4..8 its exceptional-value fallback, and 8 the scalar tail.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn expr_pilot_row_wasm_simd_and_scalar_parity() {
        let y: [f32; 9] = [1.0, 1.0, -1.0, -1.0, 0.0, -0.0, 0.0, f32::NAN, -0.0];
        let x: [f32; 9] = [1.0, -1.0, -1.0, 1.0, -0.0, -0.0, 0.0, 1.0, 0.0];
        for expr in ["arctan2(b1, b2)", "atan2(b1, b2)"] {
            let prog = ExprProgram::compile(expr).unwrap();
            let mut out = [0.0f32; 9];
            prog.eval_row(&[y, x], &mut out);
            for i in 0..9 {
                let want = y[i].atan2(x[i]);
                assert!(
                    (want.is_nan() && out[i].is_nan())
                        || ((out[i] - want).abs() < 1e-5 && out[i].is_sign_negative() == want.is_sign_negative()),
                    "{expr} lane {i}: {} vs {want}",
                    out[i]
                );
            }
        }
    }
}
