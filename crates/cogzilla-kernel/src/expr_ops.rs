//! Single compile-time operation metadata declaration for pilot shared expression ops
//! (`sqrt`, `bitand`, `arctan2`).
//!
//! All backend bindings — canonical name and dialect-specific aliases, arity, operand-dependent
//! result kind / boolean propagation, `point_expr` (`f64`) lowering and evaluation, `expr_vm`
//! (`f32`) lowering, scalar/row dispatch (including explicit bindings to specialized SIMD/fast
//! kernels), GPU wire opcode IDs, WGSL switch-case generation, and parity test inputs — derive
//! from [`with_pilot_expr_ops!`].

/// Result-kind propagation rule shared by `expr_ast`, `point_expr`, and `expr_vm`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PilotResultKind {
    /// Always yields a floating-point (`Double` / non-boolean) result.
    AlwaysDouble,
    /// Yields `Bool` iff all operands are `Bool` (`point_expr`: `max(lhs_kind, rhs_kind)`,
    /// `expr_vm`: `lhs_bool && rhs_bool`). Observable via unary `~`.
    JoinOperands,
}

/// Intentional cross-dialect validity and domain contract for a pilot operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PilotValidity {
    /// Requires `x >= 0.0` (including `-0.0`). Out-of-domain inputs yield `NaN` in `expr_vm`/WGSL
    /// and `NaN` inside `point_expr` nodes (converted by `nan_to_num` at `Program::eval` boundary
    /// when all referenced bands are non-NaN).
    DomainNonNegative,
    /// `point_expr` operates on exact `i64` whole numbers in `|x| <= 2^53` (fractional or
    /// out-of-range -> `NaN` -> `nan_to_num` at boundary); `expr_vm`/WGSL operates on 32-bit
    /// `u32`/`i32` with truncating casts and returns `NaN` outside 32-bit range or on non-finite.
    BitwiseWidth,
    /// IEEE-754 `atan2(y, x)` signed-zero quadrants and NaN propagation across all backends
    /// (including explicit sign-bit handling in WGSL for Metal fast-math compatibility).
    IeeeSignedZero,
}

/// Classification of a generated parity input case.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PilotCaseKind {
    /// Ordinary finite inputs where `point_expr` and `expr_vm`/WGSL agree (within `f32` tol).
    Normal,
    /// Out-of-domain finite input (e.g. `sqrt(-1)`): `expr_vm`/WGSL -> `NaN`, `point_expr` -> `0.0`.
    DomainInvalid,
    /// Signed-zero quadrant or axis input where sign bits must match IEEE-754 across backends.
    SignedZero,
    /// Non-finite (`NaN`) band input: all backends must propagate `NaN`.
    NanInput,
    /// Bitwise width boundary (e.g. `2^32`): `point_expr` exact in 64-bit, `expr_vm`/WGSL `NaN`.
    BitwiseWidthDivergence,
    /// Fractional bitwise operand (e.g. `(7, 1.5)`): `point_expr` rejects (`0.0` after `nan_to_num`),
    /// `expr_vm`/WGSL truncates (`7 & 1 = 1`).
    BitwiseFractionalDivergence,
}

/// One generated parity input vector attached to a pilot operation declaration.
#[derive(Debug, Clone, Copy)]
pub struct PilotParityInput {
    pub label: &'static str,
    pub bands: &'static [f64],
    pub kind: PilotCaseKind,
}

/// Compile-time metadata descriptor for a pilot shared operation, generated from
/// [`with_pilot_expr_ops!`].
#[derive(Debug, Clone, Copy)]
pub struct PilotOpMeta {
    pub variant: &'static str,
    pub canonical_name: &'static str,
    pub tile_aliases: &'static [&'static str],
    pub arity: usize,
    pub result_kind: PilotResultKind,
    pub point_plain: bool,
    pub wire_opcode: u32,
    pub validity: PilotValidity,
    pub parity_inputs: &'static [PilotParityInput],
}

/// Single compile-time declaration for the 3 pilot operations (`sqrt`, `bitand`, `arctan2`).
///
/// Invoke with a consumer macro `$callback` and optional context tokens `$ctx` that are passed
/// through verbatim inside `[ ... ]` as the first argument to `$callback!`.
macro_rules! with_pilot_expr_ops {
    ($callback:ident $(, $($ctx:tt)*)?) => {
        $callback! {
            $( [ $($ctx)* ] )?
            Sqrt {
                name: "sqrt",
                tile_aliases: [],
                arity: Unary,
                result_kind: AlwaysDouble,
                point_plain: true,
                point_binding: UnaryFn(f64::sqrt),
                vm_scalar: eval_sqrt_f32,
                vm_row: Elementwise(eval_sqrt_f32),
                wire: 13,
                wgsl_fn: "eval_sqrt_f32",
                validity: DomainNonNegative,
                parity_inputs: [
                    ("positive_exact", &[4.0], Normal),
                    ("positive_frac", &[2.25], Normal),
                    ("zero_pos", &[0.0], Normal),
                    ("zero_neg", &[-0.0], SignedZero),
                    ("negative_domain", &[-1.0], DomainInvalid),
                    ("nan_input", &[f64::NAN], NanInput),
                ],
            },
            BitAnd {
                name: "bitand",
                tile_aliases: [],
                arity: Binary,
                result_kind: JoinOperands,
                point_plain: false,
                point_binding: BitOp(And),
                vm_scalar: eval_bitand_f32,
                vm_row: Elementwise(eval_bitand_f32),
                wire: 33,
                wgsl_fn: "eval_bitand_f32",
                validity: BitwiseWidth,
                parity_inputs: [
                    ("small_u32", &[6.0, 3.0], Normal),
                    ("negative_i32", &[-6.0, 3.0], Normal),
                    ("high_u32_bit", &[4_294_967_040.0, 255.0], Normal),
                    ("width_2pow32", &[4_294_967_296.0, 4_294_967_296.0], BitwiseWidthDivergence),
                    ("fractional_rhs", &[7.0, 1.5], BitwiseFractionalDivergence),
                    ("nan_lhs", &[f64::NAN, 3.0], NanInput),
                ],
            },
            Arctan2 {
                name: "arctan2",
                tile_aliases: ["atan2"],
                arity: Binary,
                result_kind: AlwaysDouble,
                point_plain: false,
                point_binding: BinaryFn(f64::atan2),
                vm_scalar: eval_arctan2_scalar_f32,
                vm_row: Specialized(
                    wasm_simd = eval_atan2_row_wasm,
                    fallback = eval_arctan2_row_scalar_f32,
                ),
                wire: 42,
                wgsl_fn: "eval_arctan2_f32",
                validity: IeeeSignedZero,
                parity_inputs: [
                    ("quadrant_1", &[1.0, 1.0], Normal),
                    ("quadrant_2", &[1.0, -1.0], Normal),
                    ("quadrant_3", &[-1.0, -1.0], Normal),
                    ("quadrant_4", &[-1.0, 1.0], Normal),
                    ("pos_zero_neg_zero", &[0.0, -0.0], SignedZero),
                    ("neg_zero_neg_zero", &[-0.0, -0.0], SignedZero),
                    ("pos_zero_pos_zero", &[0.0, 0.0], SignedZero),
                    ("neg_zero_pos_zero", &[-0.0, 0.0], SignedZero),
                    ("pos_zero_neg_one", &[0.0, -1.0], SignedZero),
                    ("neg_zero_neg_one", &[-0.0, -1.0], SignedZero),
                    ("pos_one_neg_zero", &[1.0, -0.0], SignedZero),
                    ("neg_one_neg_zero", &[-1.0, -0.0], SignedZero),
                    ("nan_lhs", &[f64::NAN, 1.0], NanInput),
                    ("nan_rhs", &[1.0, f64::NAN], NanInput),
                ],
            },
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

macro_rules! emit_pilot_wgsl_and_meta {
    (
        $(
            $variant:ident {
                name: $name:literal,
                tile_aliases: [$($alias:literal),* $(,)?],
                arity: $arity:ident,
                result_kind: $result_kind:ident,
                point_plain: $point_plain:literal,
                point_binding: $point_kind:ident($($point_arg:tt)*),
                vm_scalar: $vm_scalar:ident,
                vm_row: $vm_row_kind:ident($($vm_row_arg:tt)*),
                wire: $wire:literal,
                wgsl_fn: $wgsl_fn:literal,
                validity: $validity:ident,
                parity_inputs: [
                    $(($case_label:literal, $case_bands:expr, $case_kind:ident)),* $(,)?
                ],
            }
        ),* $(,)?
    ) => {
        /// Generated WGSL `switch` cases for the pilot expression operations, spliced into
        /// `crates/cogzilla-gpu/src/shaders/common_expr_vm.wgsl` at compile/init time.
        pub const PILOT_WGSL_SWITCH_CASES: &str = concat!(
            $( pilot_wgsl_case_str!($variant, $arity, $wire, $wgsl_fn), )*
        );

        /// Generated compile-time metadata table for the pilot expression operations.
        pub const PILOT_OPS: &[PilotOpMeta] = &[
            $(
                PilotOpMeta {
                    variant: stringify!($variant),
                    canonical_name: $name,
                    tile_aliases: &[$($alias),*],
                    arity: pilot_arity_count!($arity),
                    result_kind: PilotResultKind::$result_kind,
                    point_plain: $point_plain,
                    wire_opcode: $wire,
                    validity: PilotValidity::$validity,
                    parity_inputs: &[
                        $(
                            PilotParityInput {
                                label: $case_label,
                                bands: $case_bands,
                                kind: PilotCaseKind::$case_kind,
                            }
                        ),*
                    ],
                },
            )*
        ];
    };
}

with_pilot_expr_ops!(emit_pilot_wgsl_and_meta);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr_ast::ExprDialect;
    use crate::expr_vm::{ExprProgram, Op};
    use crate::point_expr::{Kind, Program as PointProgram};

    fn eval_vm_row_single(prog: &ExprProgram, bands: &[f64]) -> f32 {
        let mut rows = Vec::with_capacity(prog.used_bands.len());
        for &b1 in &prog.used_bands {
            let v = bands.get((b1 - 1) as usize).copied().unwrap_or(f64::NAN) as f32;
            rows.push([v; 4]);
        }
        let mut out = [0.0f32; 4];
        prog.eval_row(&rows, &mut out);
        out[0]
    }

    #[test]
    fn expr_pilot_declaration_driven_parity() {
        for meta in PILOT_OPS {
            let expr = match meta.arity {
                1 => format!("{}(b1)", meta.canonical_name),
                2 => format!("{}(b1, b2)", meta.canonical_name),
                n => panic!("unexpected arity {n} for {}", meta.canonical_name),
            };
            let vm_prog = ExprProgram::compile(&expr)
                .unwrap_or_else(|e| panic!("expr_vm failed to compile `{expr}`: {e}"));
            let pt_prog = PointProgram::parse(&expr, meta.arity)
                .unwrap_or_else(|e| panic!("point_expr failed to parse `{expr}`: {e}"));

            assert_eq!(
                pt_prog.plain(),
                meta.point_plain,
                "point_expr plain() mismatch for `{expr}`"
            );

            // Dialect-specific tile aliases must compile to identical VM bytecode in TileF32
            // and be rejected in PointF64.
            for &alias in meta.tile_aliases {
                let alias_expr = match meta.arity {
                    1 => format!("{alias}(b1)"),
                    2 => format!("{alias}(b1, b2)"),
                    _ => unreachable!(),
                };
                let alias_vm = ExprProgram::compile(&alias_expr)
                    .unwrap_or_else(|e| panic!("TileF32 should accept alias `{alias_expr}`: {e}"));
                assert_eq!(
                    alias_vm.ops, vm_prog.ops,
                    "alias `{alias_expr}` should lower identically to `{expr}`"
                );
                assert!(
                    PointProgram::parse(&alias_expr, meta.arity).is_err(),
                    "PointF64 should reject tile-only alias `{alias_expr}`"
                );
                assert!(ExprDialect::TileF32.resolve_call(alias, meta.arity).is_ok());
                assert!(ExprDialect::PointF64.resolve_call(alias, meta.arity).is_err());
            }

            // Declaration-driven parity inputs.
            for case in meta.parity_inputs {
                let vm_bands: Vec<f32> = case.bands.iter().map(|&v| v as f32).collect();
                let vm_scalar = vm_prog.eval(&vm_bands);
                let vm_row = eval_vm_row_single(&vm_prog, case.bands);
                let pt_val = pt_prog.eval(0, case.bands);

                match case.kind {
                    PilotCaseKind::Normal => {
                        assert!(
                            vm_scalar.is_finite() && vm_row.is_finite() && pt_val.is_finite(),
                            "{}::{}: expected finite, got vm_s={vm_scalar}, vm_r={vm_row}, pt={pt_val}",
                            meta.canonical_name,
                            case.label
                        );
                        let tol = 1e-5 * pt_val.abs().max(1.0);
                        assert!(
                            ((vm_scalar as f64) - pt_val).abs() <= tol,
                            "{}::{}: scalar={vm_scalar} vs pt={pt_val}",
                            meta.canonical_name,
                            case.label
                        );
                        assert!(
                            ((vm_row as f64) - pt_val).abs() <= tol,
                            "{}::{}: row={vm_row} vs pt={pt_val}",
                            meta.canonical_name,
                            case.label
                        );
                    }
                    PilotCaseKind::SignedZero => {
                        let tol = 1e-5 * pt_val.abs().max(1.0);
                        assert!(
                            ((vm_scalar as f64) - pt_val).abs() <= tol,
                            "{}::{}: scalar={vm_scalar} vs pt={pt_val}",
                            meta.canonical_name,
                            case.label
                        );
                        assert!(
                            ((vm_row as f64) - pt_val).abs() <= tol,
                            "{}::{}: row={vm_row} vs pt={pt_val}",
                            meta.canonical_name,
                            case.label
                        );
                        assert_eq!(
                            vm_scalar.is_sign_negative(),
                            pt_val.is_sign_negative(),
                            "{}::{}: scalar sign mismatch ({vm_scalar} vs {pt_val})",
                            meta.canonical_name,
                            case.label
                        );
                        assert_eq!(
                            vm_row.is_sign_negative(),
                            pt_val.is_sign_negative(),
                            "{}::{}: row sign mismatch ({vm_row} vs {pt_val})",
                            meta.canonical_name,
                            case.label
                        );
                    }
                    PilotCaseKind::DomainInvalid => {
                        assert!(
                            vm_scalar.is_nan() && vm_row.is_nan(),
                            "{}::{}: tile must return NaN, got scalar={vm_scalar}, row={vm_row}",
                            meta.canonical_name,
                            case.label
                        );
                        assert_eq!(
                            pt_val, 0.0,
                            "{}::{}: point_expr must convert finite-band domain NaN to 0.0",
                            meta.canonical_name, case.label
                        );
                    }
                    PilotCaseKind::NanInput => {
                        assert!(
                            vm_scalar.is_nan() && vm_row.is_nan() && pt_val.is_nan(),
                            "{}::{}: all backends must propagate NaN",
                            meta.canonical_name,
                            case.label
                        );
                    }
                    PilotCaseKind::BitwiseWidthDivergence => {
                        assert!(
                            vm_scalar.is_nan() && vm_row.is_nan(),
                            "{}::{}: 32-bit tile must return NaN on 2^32",
                            meta.canonical_name,
                            case.label
                        );
                        assert!(
                            pt_val.is_finite(),
                            "{}::{}: 64-bit point_expr must stay finite on 2^32",
                            meta.canonical_name,
                            case.label
                        );
                    }
                    PilotCaseKind::BitwiseFractionalDivergence => {
                        assert_eq!(
                            pt_val, 0.0,
                            "{}::{}: point_expr rejects fractional bitwise operand (-> 0.0 via nan_to_num)",
                            meta.canonical_name, case.label
                        );
                        assert!(
                            vm_scalar.is_finite() && vm_scalar == vm_row,
                            "{}::{}: tile truncates fractional bitwise operand",
                            meta.canonical_name,
                            case.label
                        );
                    }
                }
            }
        }
    }

    /// Independent compatibility assertions for existing wire IDs (`sqrt = 13`, `bitand = 33`,
    /// `arctan2 = 42`), checked directly against literals without reading `PILOT_OPS`.
    #[test]
    fn expr_pilot_independent_wire_ids() {
        assert_eq!(Op::Sqrt.wire_opcode(), Some(13));
        assert_eq!(Op::BitAnd.wire_opcode(), Some(33));
        assert_eq!(Op::Arctan2.wire_opcode(), Some(42));
        assert_eq!(Op::GPU_WIRE_OPCODES[13], ("Sqrt", 13));
        assert_eq!(Op::GPU_WIRE_OPCODES[33], ("BitAnd", 33));
        assert_eq!(Op::GPU_WIRE_OPCODES[42], ("Arctan2", 42));
        assert!(PILOT_WGSL_SWITCH_CASES.contains("case 13u: { // Sqrt"));
        assert!(PILOT_WGSL_SWITCH_CASES.contains("case 33u: { // BitAnd"));
        assert!(PILOT_WGSL_SWITCH_CASES.contains("case 42u: { // Arctan2"));
    }

    /// Independent literal-oracle checks for operand-dependent `bitand` / `&` boolean vs integer
    /// result kinds, fractional handling, and 32-bit vs 64-bit integer width boundaries.
    #[test]
    fn expr_pilot_independent_bitand_bool_and_int() {
        for (expr, bands, expected) in [
            ("~bitand(b1 > 0, b2 > 0)", [1.0, 1.0], 0.0),
            ("~bitand(b1 > 0, b2 > 0)", [1.0, 0.0], 1.0),
            ("~bitand(b1, b2)", [6.0, 3.0], -3.0),
            ("~((b1 > 0) & (b2 > 0))", [1.0, 1.0], 0.0),
            ("~(b1 & b2)", [6.0, 3.0], -3.0),
            ("~bitand(b1 > 0, b2)", [1.0, 3.0], -2.0),
            ("~((b1 > 0) & b2)", [1.0, 3.0], -2.0),
        ] {
            let vm = ExprProgram::compile(expr).unwrap();
            let pt = PointProgram::parse(expr, 2).unwrap();
            let vm_s = vm.eval(&[bands[0] as f32, bands[1] as f32]);
            let vm_r = eval_vm_row_single(&vm, &bands);
            let pt_v = pt.eval(0, &bands);
            assert_eq!(vm_s as f64, expected, "vm scalar `{expr}`");
            assert_eq!(vm_r as f64, expected, "vm row `{expr}`");
            assert_eq!(pt_v, expected, "point_expr `{expr}`");
        }

        // Mixed fractional operand: point_expr types as Double and rejects non-whole (nan_to_num -> 0),
        // while expr_vm truncates to u32 (7 & 1 = 1).
        let pt_frac = PointProgram::parse("bitand(b1, 1.5)", 1).unwrap();
        assert_eq!(pt_frac.kind(), Kind::Double);
        assert_eq!(pt_frac.eval(0, &[7.0]), 0.0);
        let vm_frac = ExprProgram::compile("bitand(b1, 1.5)").unwrap();
        assert_eq!(vm_frac.eval(&[7.0]), 1.0);
        assert_eq!(eval_vm_row_single(&vm_frac, &[7.0]), 1.0);

        // Bitwise width boundaries: 2^32 (exact in point_expr, NaN in tile), 2^53 (exact in point),
        // 2^53 + 2 (next representable f64 above 2^53, rejected by point_expr whole() -> 0.0).
        let pt_and = PointProgram::parse("bitand(b1, b2)", 2).unwrap();
        let vm_and = ExprProgram::compile("bitand(b1, b2)").unwrap();
        let p32 = 4_294_967_296.0_f64;
        assert_eq!(pt_and.eval(0, &[p32, p32]), p32);
        assert!(vm_and.eval(&[p32 as f32, p32 as f32]).is_nan());
        assert!(eval_vm_row_single(&vm_and, &[p32, p32]).is_nan());

        let p53 = 9_007_199_254_740_992.0_f64;
        assert_eq!(pt_and.eval(0, &[p53, p53]), p53);
        assert_eq!(pt_and.eval(0, &[p53 + 2.0, p53 + 2.0]), 0.0);
    }

    /// Independent literal-oracle checks for `arctan2` signed-zero quadrants and dialect-specific
    /// `atan2` alias.
    #[test]
    fn expr_pilot_independent_arctan2_signed_zero_and_alias() {
        let vm = ExprProgram::compile("arctan2(b1, b2)").unwrap();
        let vm_alias = ExprProgram::compile("atan2(b1, b2)").unwrap();
        assert_eq!(vm.ops, vm_alias.ops);
        assert!(PointProgram::parse("atan2(b1, b2)", 2).is_err());

        let pt = PointProgram::parse("arctan2(b1, b2)", 2).unwrap();
        assert!(!pt.plain());

        for (y, x, expected_f64, expected_f32) in [
            (0.0_f64, -0.0_f64, std::f64::consts::PI, core::f32::consts::PI),
            (-0.0_f64, -0.0_f64, -std::f64::consts::PI, -core::f32::consts::PI),
            (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f32),
            (-0.0_f64, 0.0_f64, -0.0_f64, -0.0_f32),
        ] {
            let pt_v = pt.eval(0, &[y, x]);
            let vm_s = vm.eval(&[y as f32, x as f32]);
            let vm_r = eval_vm_row_single(&vm, &[y, x]);
            let alias_r = eval_vm_row_single(&vm_alias, &[y, x]);
            assert_eq!(pt_v.to_bits(), expected_f64.to_bits(), "pt arctan2({y}, {x})");
            // macOS libm `atan2f(+0, -0)` can differ from `core::f32::consts::PI` by 1 ULP
            // (`0x40490fda` vs `0x40490fdb`), so pin sign bits and <= 1 ULP for scalar `f32::atan2`.
            assert_eq!(
                vm_s.is_sign_negative(),
                expected_f32.is_sign_negative(),
                "vm scalar arctan2({y}, {x}) sign"
            );
            assert!(
                vm_s.to_bits().abs_diff(expected_f32.to_bits()) <= 1,
                "vm scalar arctan2({y}, {x}): got {vm_s} ({:#x}), expected {expected_f32} ({:#x})",
                vm_s.to_bits(),
                expected_f32.to_bits()
            );
            assert_eq!(vm_r.to_bits(), expected_f32.to_bits(), "vm row arctan2({y}, {x})");
            assert_eq!(alias_r.to_bits(), expected_f32.to_bits(), "vm alias atan2({y}, {x})");
        }
    }

    /// Independent literal-oracle checks for `sqrt` domain rule, `point_expr` boundary `nan_to_num`,
    /// and `plain()` classification.
    #[test]
    fn expr_pilot_independent_sqrt_domain_and_boundary() {
        let pt_sqrt = PointProgram::parse("sqrt(b1)", 1).unwrap();
        assert!(pt_sqrt.plain());
        assert_eq!(pt_sqrt.eval(0, &[4.0]), 2.0);
        assert_eq!(pt_sqrt.eval(0, &[-1.0]), 0.0);
        assert!(pt_sqrt.eval(0, &[f64::NAN]).is_nan());

        // Literal `sqrt(-1)` reads no bands -> finite-band boundary converts NaN to 0.0 in point_expr.
        let pt_lit = PointProgram::parse("sqrt(-1)", 1).unwrap();
        assert_eq!(pt_lit.eval(0, &[f64::NAN]), 0.0);
        let vm_lit = ExprProgram::compile("sqrt(-1)").unwrap();
        assert!(vm_lit.eval(&[1.0]).is_nan());
        assert!(eval_vm_row_single(&vm_lit, &[1.0]).is_nan());

        // Boundary conversion check: `sqrt(b1) + 1` at -1 must evaluate `NaN + 1 = NaN` inside the
        // tree and convert to `0.0` at `Program::eval` boundary (NOT `0.0 + 1.0 = 1.0`).
        let pt_expr = PointProgram::parse("sqrt(b1) + 1", 1).unwrap();
        assert_eq!(pt_expr.eval(0, &[-1.0]), 0.0);
        let vm_expr = ExprProgram::compile("sqrt(b1) + 1").unwrap();
        assert!(vm_expr.eval(&[-1.0]).is_nan());
        assert!(eval_vm_row_single(&vm_expr, &[-1.0]).is_nan());
    }

    /// 9-lane row test compiled and executed on native AND `wasm32-unknown-unknown` (both with
    /// `+simd128` and `-simd128`). Lanes 0..4 are all ordinary finite values so `eval_atan2_row_wasm`
    /// takes the 4-wide SIMD polynomial path; lanes 4..8 exercise the exceptional fallback; lane 8
    /// exercises the scalar tail loop.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn expr_pilot_row_wasm_simd_and_scalar_parity() {
        // 1. arctan2 & atan2 alias over 9 lanes (4 ordinary + 4 exceptional + 1 tail).
        let y_row: [f32; 9] = [1.0, 1.0, -1.0, -1.0, 0.0, -0.0, 0.0, f32::NAN, -0.0];
        let x_row: [f32; 9] = [1.0, -1.0, -1.0, 1.0, -0.0, -0.0, 0.0, 1.0, 0.0];
        for expr in ["arctan2(b1, b2)", "atan2(b1, b2)"] {
            let prog = ExprProgram::compile(expr).unwrap();
            let mut out = [0.0f32; 9];
            prog.eval_row(&[y_row, x_row], &mut out);
            for i in 0..9 {
                let scalar = prog.eval(&[y_row[i], x_row[i]]);
                if scalar.is_nan() {
                    assert!(out[i].is_nan(), "{expr} lane {i}: expected NaN, got {}", out[i]);
                } else {
                    assert!(
                        (out[i] - scalar).abs() < 1e-5,
                        "{expr} lane {i}: row={} vs scalar={scalar}",
                        out[i]
                    );
                    assert_eq!(
                        out[i].is_sign_negative(),
                        scalar.is_sign_negative(),
                        "{expr} lane {i}: sign mismatch"
                    );
                }
            }
            // Pin exact signed-zero results in lanes 4, 5, 6, 8.
            assert_eq!(out[4].to_bits(), core::f32::consts::PI.to_bits());
            assert_eq!(out[5].to_bits(), (-core::f32::consts::PI).to_bits());
            assert_eq!(out[6].to_bits(), 0.0f32.to_bits());
            assert_eq!(out[8].to_bits(), (-0.0f32).to_bits());
        }

        // 2. sqrt over 9 lanes including negative domain, -0.0, and NaN.
        let s_row: [f32; 9] = [4.0, 2.25, 0.0, 9.0, -1.0, -0.0, f32::NAN, 16.0, -4.0];
        let sqrt_prog = ExprProgram::compile("sqrt(b1)").unwrap();
        let mut s_out = [0.0f32; 9];
        sqrt_prog.eval_row(&[s_row], &mut s_out);
        assert_eq!(s_out[0], 2.0);
        assert_eq!(s_out[1], 1.5);
        assert_eq!(s_out[2], 0.0);
        assert_eq!(s_out[3], 3.0);
        assert!(s_out[4].is_nan());
        assert_eq!(s_out[5].to_bits(), (-0.0f32).to_bits());
        assert!(s_out[6].is_nan());
        assert_eq!(s_out[7], 4.0);
        assert!(s_out[8].is_nan());

        // 3. ~bitand boolean vs numeric over 9 lanes.
        let a_row: [f32; 9] = [1.0, 1.0, 0.0, 6.0, 6.0, -6.0, f32::NAN, 7.0, 0.0];
        let b_row: [f32; 9] = [1.0, 0.0, 0.0, 3.0, 3.0, 3.0, 3.0, 1.5, 1.0];
        let bool_prog = ExprProgram::compile("~bitand(b1 > 0, b2 > 0)").unwrap();
        let int_prog = ExprProgram::compile("~bitand(b1, b2)").unwrap();
        let mut bool_out = [0.0f32; 9];
        let mut int_out = [0.0f32; 9];
        bool_prog.eval_row(&[a_row, b_row], &mut bool_out);
        int_prog.eval_row(&[a_row, b_row], &mut int_out);
        assert_eq!(bool_out[0], 0.0);
        assert_eq!(bool_out[1], 1.0);
        assert!(bool_out[6].is_nan());
        assert_eq!(int_out[3], -3.0);
        assert_eq!(int_out[4], -3.0);
        assert!(int_out[6].is_nan());
        assert_eq!(int_out[7], -2.0); // ~(7 & 1) = ~1 = -2
    }
}
