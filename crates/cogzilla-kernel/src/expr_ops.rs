//! Named expression operations shared by the scalar VM, row VM, and GPU.
//! Point bindings are declared only for calls supported by the point dialect.
//!
//! All backend bindings — canonical name and dialect-specific aliases, arity, operand-dependent
//! result kind / boolean propagation, `point_expr` (`f64`) lowering and evaluation, `expr_vm`
//! (`f32`) lowering, scalar/row dispatch (including explicit bindings to specialized SIMD/fast
//! kernels), GPU wire opcode IDs, WGSL switch-case generation, and the cross-backend test
//! cases in [`PILOT_EXPR_CASES`] — derive from `with_pilot_expr_ops!`.

/// Declare the shared operations for each backend and the differential tests.
///
/// Invoke with a consumer macro `$callback` and optional context tokens `$ctx` that are passed
/// through verbatim inside `[ ... ]` as the first argument to `$callback!`.
macro_rules! with_pilot_expr_ops {
    ($callback:ident $(, $($ctx:tt)*)?) => {
        $callback! {
            $( [ $($ctx)* ] )?
            // VM variant (optionally `as ResolvedCallVariant`), name, tile-only aliases, arity,
            // result kind, plain in point_expr, point binding, scalar kernel, row kernel, wire ID, WGSL.
            // Cases give literal point and tile results, or just the tile result for TileOnly().
            // Point evaluation applies nan_to_num to non-finite results from non-NaN inputs.
            Sqrt: "sqrt", [], Unary, AlwaysDouble, true,
                UnaryFn(f64::sqrt), eval_sqrt_scalar, Elementwise(eval_sqrt_f32), 13, "eval_sqrt_f32(a)", cases[
                    [4.0] => 2.0, 2.0;
                    [2.0] => core::f64::consts::SQRT_2, core::f32::consts::SQRT_2;
                    [0.0] => 0.0, 0.0;
                    [-0.0] => -0.0, -0.0;
                    [-1.0] => 0.0, f32::NAN;
                    [f64::INFINITY] => f64::MAX, f32::INFINITY;
                    [f64::NAN] => f64::NAN, f32::NAN;
                ];
            Abs: "abs", [], Unary, AlwaysDouble, true,
                UnaryFn(f64::abs), Scalar::abs, Elementwise(f32::abs), 14, "select(abs(a), nan_f32(), is_nan_f32(a))", cases[
                    [-3.5] => 3.5, 3.5;
                    [0.0] => 0.0, 0.0;
                    [2.25] => 2.25, 2.25;
                    [f64::NAN] => f64::NAN, f32::NAN;
                ];
            Exp: "exp", [], Unary, AlwaysDouble, true,
                UnaryFn(f64::exp), Scalar::exp,
                Specialized(wasm_simd = eval_exp_row_wasm, fallback = f32::exp), 12, "select(exp(a), nan_f32(), is_nan_f32(a))", cases[
                    [0.0] => 1.0, 1.0;
                    [1.0] => core::f64::consts::E, core::f32::consts::E;
                    [-1.0] => 0.367_879_441_171_442_33, 0.367_879_45;
                    [f64::NAN] => f64::NAN, f32::NAN;
                ];
            Expm1: "expm1", [], Unary, AlwaysDouble, false,
                UnaryFn(f64::exp_m1), Scalar::exp_m1, Elementwise(f32::exp_m1), 37, "eval_expm1_f32(a)", cases[
                    [0.0] => 0.0, 0.0;
                    [1e-5] => 1.000_005_000_016_666_7e-5, 1.000_005e-5;
                    [1.0] => 1.718_281_828_459_045, 1.718_281_9;
                    [f64::NAN] => f64::NAN, f32::NAN;
                ];
            Ln: "log", ["ln"], Unary, AlwaysDouble, true,
                UnaryFn(f64::ln), eval_ln_scalar,
                Specialized(wasm_simd = eval_ln_row_wasm, fallback = eval_ln_f32), 9, "select(nan_f32(), log(a), a > 0.0)", cases[
                    [1.0] => 0.0, 0.0;
                    [core::f64::consts::E] => 1.0, 1.0;
                    [-1.0] => 0.0, f32::NAN;
                    [f64::NAN] => f64::NAN, f32::NAN;
                ];
            Log10: "log10", [], Unary, AlwaysDouble, true,
                UnaryFn(f64::log10), eval_log10_scalar,
                Specialized(wasm_simd = eval_log10_row_wasm, fallback = eval_log10_f32), 8, "select(nan_f32(), log(a) * INV_LN10, a > 0.0)", cases[
                    [1.0] => 0.0, 0.0;
                    [100.0] => 2.0, 2.0;
                    [-1.0] => 0.0, f32::NAN;
                    [f64::NAN] => f64::NAN, f32::NAN;
                ];
            Log1p: "log1p", [], Unary, AlwaysDouble, false,
                UnaryFn(f64::ln_1p), eval_log1p_scalar, Elementwise(eval_log1p_f32), 36, "eval_log1p_f32(a)", cases[
                    [0.0] => 0.0, 0.0;
                    [0.25] => 0.223_143_551_314_209_76, 0.223_143_55;
                    [1.0] => core::f64::consts::LN_2, core::f32::consts::LN_2;
                    [-2.0] => 0.0, f32::NAN;
                    [f64::NAN] => f64::NAN, f32::NAN;
                ];
            Sin: "sin", [], Unary, AlwaysDouble, true,
                UnaryFn(f64::sin), Scalar::sin,
                Specialized(wasm_simd = eval_sin_row_wasm, fallback = f32::sin), 15, "select(nan_f32(), sin(a), is_finite_f32(a))", cases[
                    [0.0] => 0.0, 0.0;
                    [core::f64::consts::FRAC_PI_2] => 1.0, 1.0;
                    [-core::f64::consts::FRAC_PI_2] => -1.0, -1.0;
                    [f64::NAN] => f64::NAN, f32::NAN;
                ];
            Cos: "cos", [], Unary, AlwaysDouble, true,
                UnaryFn(f64::cos), Scalar::cos,
                Specialized(wasm_simd = eval_cos_row_wasm, fallback = f32::cos), 16, "select(nan_f32(), cos(a), is_finite_f32(a))", cases[
                    [0.0] => 1.0, 1.0;
                    [core::f64::consts::PI] => -1.0, -1.0;
                    [f64::NAN] => f64::NAN, f32::NAN;
                ];
            Tan: "tan", [], Unary, AlwaysDouble, true,
                UnaryFn(f64::tan), eval_tan_scalar,
                Specialized(wasm_simd = eval_tan_row_wasm, fallback = fast_tan_f32), 17, "select(nan_f32(), tan(a), is_finite_f32(a))", cases[
                    [0.0] => 0.0, 0.0;
                    [0.5] => 0.546_302_489_843_790_5, 0.546_302_5;
                    [-0.5] => -0.546_302_489_843_790_5, -0.546_302_5;
                    [f64::NAN] => f64::NAN, f32::NAN;
                ];
            Arcsin: "arcsin", ["asin"], Unary, AlwaysDouble, true,
                UnaryFn(f64::asin), eval_arcsin_scalar,
                Specialized(wasm_simd = eval_asin_row_wasm, fallback = fast_asin_f32), 39, "select(nan_f32(), asin(a), !is_nan_f32(a) && a >= -1.0 && a <= 1.0)", cases[
                    [0.0] => 0.0, 0.0;
                    [0.5] => core::f64::consts::FRAC_PI_6, core::f32::consts::FRAC_PI_6;
                    [-1.0] => -core::f64::consts::FRAC_PI_2, -core::f32::consts::FRAC_PI_2;
                    [1.5] => 0.0, f32::NAN;
                    [f64::NAN] => f64::NAN, f32::NAN;
                ];
            Arccos: "arccos", ["acos"], Unary, AlwaysDouble, true,
                UnaryFn(f64::acos), eval_arccos_scalar,
                Specialized(wasm_simd = eval_acos_row_wasm, fallback = fast_acos_f32), 40, "select(nan_f32(), acos(a), !is_nan_f32(a) && a >= -1.0 && a <= 1.0)", cases[
                    [1.0] => 0.0, 0.0;
                    [0.5] => core::f64::consts::FRAC_PI_3, core::f32::consts::FRAC_PI_3;
                    [-1.0] => core::f64::consts::PI, core::f32::consts::PI;
                    [-1.5] => 0.0, f32::NAN;
                    [f64::NAN] => f64::NAN, f32::NAN;
                ];
            Arctan: "arctan", ["atan"], Unary, AlwaysDouble, true,
                UnaryFn(f64::atan), eval_arctan_scalar,
                Specialized(wasm_simd = eval_atan_row_wasm, fallback = fast_atan_f32), 41, "atan(a)", cases[
                    [0.0] => 0.0, 0.0;
                    [1.0] => core::f64::consts::FRAC_PI_4, core::f32::consts::FRAC_PI_4;
                    [-1.0] => -core::f64::consts::FRAC_PI_4, -core::f32::consts::FRAC_PI_4;
                    [f64::NAN] => f64::NAN, f32::NAN;
                ];
            Sinh: "sinh", [], Unary, AlwaysDouble, false,
                UnaryFn(f64::sinh), eval_sinh_scalar,
                Specialized(wasm_simd = eval_sinh_row_wasm, fallback = fast_sinh_f32), 43, "sinh(a)", cases[
                    [0.0] => 0.0, 0.0;
                    [1.0] => 1.175_201_193_643_801_4, 1.175_201_2;
                    [-1.0] => -1.175_201_193_643_801_4, -1.175_201_2;
                    [f64::NAN] => f64::NAN, f32::NAN;
                ];
            Cosh: "cosh", [], Unary, AlwaysDouble, false,
                UnaryFn(f64::cosh), eval_cosh_scalar,
                Specialized(wasm_simd = eval_cosh_row_wasm, fallback = fast_cosh_f32), 44, "cosh(a)", cases[
                    [0.0] => 1.0, 1.0;
                    [1.0] => 1.543_080_634_815_243_7, 1.543_080_6;
                    [-1.0] => 1.543_080_634_815_243_7, 1.543_080_6;
                    [f64::NAN] => f64::NAN, f32::NAN;
                ];
            Tanh: "tanh", [], Unary, AlwaysDouble, false,
                UnaryFn(f64::tanh), eval_tanh_scalar,
                Specialized(wasm_simd = eval_tanh_row_wasm, fallback = fast_tanh_f32), 45, "tanh(a)", cases[
                    [0.0] => 0.0, 0.0;
                    [1.0] => 0.761_594_155_955_764_9, 0.761_594_2;
                    [-1.0] => -0.761_594_155_955_764_9, -0.761_594_2;
                    [f64::NAN] => f64::NAN, f32::NAN;
                ];
            Floor: "floor", [], Unary, AlwaysDouble, true,
                UnaryFn(f64::floor), Scalar::floor, Elementwise(f32::floor), 29, "floor(a)", cases[
                    [1.7] => 1.0, 1.0;
                    [-1.2] => -2.0, -2.0;
                    [0.0] => 0.0, 0.0;
                    [f64::NAN] => f64::NAN, f32::NAN;
                ];
            Ceil: "ceil", [], Unary, AlwaysDouble, true,
                UnaryFn(f64::ceil), Scalar::ceil, Elementwise(f32::ceil), 28, "ceil(a)", cases[
                    [1.2] => 2.0, 2.0;
                    [-1.7] => -1.0, -1.0;
                    [0.0] => 0.0, 0.0;
                    [f64::NAN] => f64::NAN, f32::NAN;
                ];
            Round: "round", [], Unary, AlwaysDouble, false,
                UnaryFn(f64::round_ties_even), Scalar::round_ties_even, Elementwise(f32::round_ties_even), 30, "round(a)", cases[
                    [2.5] => 2.0, 2.0;
                    [3.5] => 4.0, 4.0;
                    [-2.5] => -2.0, -2.0;
                    [f64::NAN] => f64::NAN, f32::NAN;
                ];
            BitAnd: "bitand", [], Binary, JoinOperands, false,
                BitOp(And), eval_bitand_scalar, Elementwise(eval_bitand_f32), 33, "eval_bit_binary_f32(a, b, 0u)", cases[
                    [12.0, 10.0] => 8.0, 8.0;
                    [-1.0, 6.0] => 6.0, 6.0;
                    [-8.0, -3.0] => -8.0, -8.0;
                    // `point_expr` takes whole numbers only; tiles truncate toward zero.
                    [2.5, 3.0] => 0.0, 2.0;
                    [f64::INFINITY, 1.0] => 0.0, f32::NAN;
                    [f64::NAN, 1.0] => f64::NAN, f32::NAN;
                ];
            BitOr: "bitor", [], Binary, JoinOperands, false,
                BitOp(Or), eval_bitor_scalar, Elementwise(eval_bitor_f32), 34, "eval_bit_binary_f32(a, b, 1u)", cases[
                    [12.0, 10.0] => 14.0, 14.0;
                    [-8.0, 3.0] => -5.0, -5.0;
                    [f64::INFINITY, 1.0] => 0.0, f32::NAN;
                    [f64::NAN, 1.0] => f64::NAN, f32::NAN;
                ];
            BitXor: "bitxor", [], Binary, JoinOperands, false,
                BitOp(Xor), eval_bitxor_scalar, Elementwise(eval_bitxor_f32), 47, "eval_bit_binary_f32(a, b, 2u)", cases[
                    [12.0, 10.0] => 6.0, 6.0;
                    [-1.0, 5.0] => -6.0, -6.0;
                    [f64::INFINITY, 1.0] => 0.0, f32::NAN;
                    [f64::NAN, 1.0] => f64::NAN, f32::NAN;
                ];
            BitNotInt: "bitnot", [], Unary, JoinWhole1, false,
                BitNotInt(), eval_bit_not_int, Elementwise(eval_bit_not_int), 48, "eval_bitnot_f32(a)", cases[
                    [0.0] => -1.0, -1.0;
                    [5.0] => -6.0, -6.0;
                    [-1.0] => 0.0, 0.0;
                    [f64::NAN] => f64::NAN, f32::NAN;
                ];
            Shl: "shl", [], Binary, JoinWhole, false,
                Shift(true), eval_shl, Elementwise(eval_shl), 49, "eval_shift_f32(a, b, true)", cases[
                    [1.0, 3.0] => 8.0, 8.0;
                    [5.0, 2.0] => 20.0, 20.0;
                    // `point_expr` uses 64-bit shifts; tiles use 32-bit shifts.
                    [1.0, 32.0] => 4_294_967_296.0, 0.0;
                    [f64::NAN, 1.0] => f64::NAN, f32::NAN;
                ];
            Shr: "shr", [], Binary, JoinWhole, false,
                Shift(false), eval_shr, Elementwise(eval_shr), 50, "eval_shift_f32(a, b, false)", cases[
                    [20.0, 2.0] => 5.0, 5.0;
                    [-8.0, 1.0] => -4.0, -4.0;
                    [8.0, 32.0] => 0.0, 0.0;
                    [f64::NAN, 1.0] => f64::NAN, f32::NAN;
                ];
            Bit: "bit", [], Binary, AlwaysBool, false,
                Bit(), eval_bit, Elementwise(eval_bit), 51, "eval_bit_f32(a, b)", cases[
                    [10.0, 1.0] => 1.0, 1.0;
                    [10.0, 2.0] => 0.0, 0.0;
                    [10.0, 3.0] => 1.0, 1.0;
                    [f64::NAN, 0.0] => f64::NAN, f32::NAN;
                ];
            Log2: "log2", [], Unary, AlwaysDouble, false,
                TileOnly(), eval_log2, Specialized(wasm_simd = eval_log2_row_wasm, fallback = scalar32::eval_log2), 10, "select(nan_f32(), log2(a), a > 0.0)", cases[
                    [8.0] => 3.0;
                    [0.5] => -1.0;
                    [0.0] => f32::NAN;
                    [-0.0] => f32::NAN;
                    [-1.0] => f32::NAN;
                    [f64::INFINITY] => f32::INFINITY;
                    [f64::NAN] => f32::NAN;
                ];
            Db: "db", [], Unary, AlwaysDouble, false,
                TileOnly(), db_from_power, Specialized(wasm_simd = eval_db_row_wasm, fallback = fast_db_from_power), 11, "select(nan_f32(), 10.0 * log(a) * INV_LN10, a > 0.0)", cases[
                    [2.0] => 3.010_3;
                    [1.0] => 0.0;
                    [0.0] => f32::NAN;
                    [-0.0] => f32::NAN;
                    [-1.0] => f32::NAN;
                    [f64::INFINITY] => f32::INFINITY;
                    [f64::NAN] => f32::NAN;
                ];
            Sign: "sign", [], Unary, AlwaysDouble, false,
                TileOnly(), eval_sign, Elementwise(scalar32::eval_sign), 38, "select(f32(i32(a > 0.0) - i32(a < 0.0)), nan_f32(), is_nan_f32(a))", cases[
                    [-3.0] => -1.0;
                    [2.0] => 1.0;
                    [f64::NEG_INFINITY] => -1.0;
                    [-0.0] => 0.0;
                    [f64::NAN] => f32::NAN;
                ];
            Trunc: "trunc", [], Unary, AlwaysDouble, false,
                TileOnly(), Scalar::trunc, Elementwise(f32::trunc), 46, "trunc(a)", cases[
                    [1.9] => 1.0;
                    [-0.5] => -0.0;
                    [-0.0] => -0.0;
                    [f64::INFINITY] => f32::INFINITY;
                    [f64::NAN] => f32::NAN;
                ];
            Min as Minimum: "minimum", ["min"], Binary, AlwaysDouble, false,
                BinaryFn(minimum), minimum, Elementwise(scalar32::minimum), 18, "select(min(a, b), nan_f32(), is_nan_f32(a) || is_nan_f32(b))", cases[
                    [-2.0, 3.0] => -2.0, -2.0;
                    [-0.0, 1.0] => -0.0, -0.0;
                    [0.0, 0.0] => 0.0, 0.0;
                    [f64::NEG_INFINITY, f64::INFINITY] => f64::MIN, f32::NEG_INFINITY;
                    [f64::NAN, 1.0] => f64::NAN, f32::NAN;
                    [1.0, f64::NAN] => f64::NAN, f32::NAN;
                ];
            Max as Maximum: "maximum", ["max"], Binary, AlwaysDouble, false,
                BinaryFn(maximum), maximum, Elementwise(scalar32::maximum), 19, "select(max(a, b), nan_f32(), is_nan_f32(a) || is_nan_f32(b))", cases[
                    [-2.0, 3.0] => 3.0, 3.0;
                    [-1.0, -0.0] => -0.0, -0.0;
                    [0.0, 0.0] => 0.0, 0.0;
                    [f64::NEG_INFINITY, f64::INFINITY] => f64::MAX, f32::INFINITY;
                    [f64::NAN, 1.0] => f64::NAN, f32::NAN;
                    [1.0, f64::NAN] => f64::NAN, f32::NAN;
                ];
            Arctan2: "arctan2", ["atan2"], Binary, AlwaysDouble, false,
                BinaryFn(f64::atan2), eval_arctan2_scalar,
                Specialized(wasm_simd = eval_atan2_row_wasm, fallback = eval_arctan2_row_scalar_f32), 42, "eval_arctan2_f32(a, b)", cases[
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
    ($variant:ident, Unary, $wire:literal, $wgsl_expr:literal) => {
        concat!(
            "            case ",
            stringify!($wire),
            "u: { // ",
            stringify!($variant),
            "\n",
            "                let a = stack[sp - 1u];\n",
            "                stack[sp - 1u] = ",
            $wgsl_expr,
            ";\n",
            "            }\n",
        )
    };
    ($variant:ident, Binary, $wire:literal, $wgsl_expr:literal) => {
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
            $wgsl_expr,
            ";\n",
            "            }\n",
        )
    };
}

macro_rules! emit_pilot_wgsl {
    (
        $($variant:ident $(as $call:ident)?: $name:literal, [$($alias:literal),*], $arity:ident, $result_kind:ident, $point_plain:literal,
            $point_kind:ident($($point_arg:tt)*), $vm_scalar:path, $vm_row_kind:ident($($vm_row_arg:tt)*), $wire:literal, $wgsl_expr:literal, cases $cases:tt;)*
    ) => {
        /// Generated WGSL `switch` cases for the declared expression operations, spliced into
        /// `crates/cogzilla-gpu/src/shaders/common_expr_vm.wgsl` at compile/init time.
        pub const PILOT_WGSL_SWITCH_CASES: &str = concat!(
            $( pilot_wgsl_case_str!($variant, $arity, $wire, $wgsl_expr), )*
        );
    };
}

with_pilot_expr_ops!(emit_pilot_wgsl);

/// One declared input and the result each dialect must produce for it.
#[doc(hidden)]
#[derive(Debug)]
pub struct PilotCase {
    pub args: &'static [f64],
    /// Expected point result for operations that support the point dialect.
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
    #[cfg(test)]
    supports_point: bool,
    pub cases: &'static [PilotCase],
}

impl PilotOpCases {
    /// The call expression over `b1`.. for `spelling`.
    pub fn call(&self, spelling: &str) -> String {
        let args: Vec<String> = (1..=self.arity).map(|i| format!("b{i}")).collect();
        format!("{spelling}({})", args.join(", "))
    }
}

macro_rules! supports_point {
    (TileOnly) => { false };
    ($binding:ident) => { true };
}
pub(crate) use supports_point;

macro_rules! pilot_cases {
    ([$( [$($arg:expr),+] => $tile:expr; )*]) => {
        &[$( PilotCase { args: &[$($arg),+], point: f64::NAN, tile: $tile }, )*]
    };
    ([$( [$($arg:expr),+] => $point:expr, $tile:expr; )*]) => {
        &[$( PilotCase { args: &[$($arg),+], point: $point, tile: $tile }, )*]
    };
}

macro_rules! emit_pilot_cases {
    (
        $($variant:ident $(as $call:ident)?: $name:literal, [$($alias:literal),*], $arity:ident, $result_kind:ident, $point_plain:literal,
            $point_kind:ident($($point_arg:tt)*), $vm_scalar:path, $vm_row_kind:ident($($vm_row_arg:tt)*), $wire:literal, $wgsl_fn:literal, cases $cases:tt;)*
    ) => {
        /// Declared cases for every shared operation; the kernel and GPU parity tests iterate it.
        #[doc(hidden)]
        pub const PILOT_EXPR_CASES: &[PilotOpCases] = &[$(
            PilotOpCases {
                name: $name,
                tile_aliases: &[$($alias),*],
                #[cfg(test)]
                supports_point: supports_point!($point_kind),
                arity: pilot_arity_count!($arity),
                cases: pilot_cases!($cases),
            },
        )*];
    };
}

with_pilot_expr_ops!(emit_pilot_cases);

#[cfg(test)]
mod tests;
