use std::cell::RefCell;

use crate::expr_ast::{
    BinaryOp, CmpOp, Expr, ExprDialect, MAX_EXPR_BANDS, ResolvedCall, UnaryOp, parse_expr,
    push_unique,
};
use crate::expr_focal::{SpatialOp, eval_spatial_op};

/// Maximum distinct band slots supported by the GPU WGSL expression VM.
pub const GPU_MAX_BANDS: usize = 8;

/// Hard instruction budget supported by the GPU WGSL expression VM (single or packed RGB).
pub const GPU_MAX_OPS: usize = 256;

/// Floating-point evaluation precision of an expression backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExprPrecision {
    /// 32-bit IEEE-754 floating point (`expr_vm` and `common_expr_vm.wgsl`).
    F32,
    /// 64-bit IEEE-754 floating point (`point_expr`).
    F64,
}

/// Division and non-finite arithmetic policy of an expression backend.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ExprArithmetic {
    /// Tile-rendering policy: near-zero denominators (`|d| < div_epsilon`) yield `NaN`
    /// (transparent/nodata pixel).
    Tile { div_epsilon: f32 },
    /// Point/numexpr policy: IEEE-754 division with NumPy `nan_to_num` applied when every
    /// referenced band is non-NaN (`0/0 -> 0.0`, `±1/0 -> f64::MAX / f64::MIN`).
    PointIeeeNanToNum,
}

/// Bytecode instruction-count budget of an expression backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpBudget {
    /// Tree-walking evaluator with no VM bytecode ceiling (bounded by parser byte/result limits).
    NoBytecode,
    /// Default bytecode ceiling (`ExprProgram::compile`), raisable via `compile_with_limit`.
    Default(usize),
    /// Hard bytecode ceiling enforced by the backend buffer and shader dispatch.
    Hard(usize),
}

/// Explicit compile-time capability contract for each expression backend in cogzilla.
///
/// Covers CPU-`f32` ([`Self::CPU_F32`]), CPU-`f64` ([`Self::CPU_F64`]), and GPU-WGSL
/// ([`Self::GPU_WGSL`]), serving as the single source of truth for precision, division policy,
/// bitwise width, band/op limits, and GPU call eligibility.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExprCapabilities {
    /// Front-end syntax and function-resolution dialect.
    pub dialect: ExprDialect,
    /// Native scalar evaluation precision.
    pub precision: ExprPrecision,
    /// Division-by-zero and non-finite result policy.
    pub arithmetic: ExprArithmetic,
    /// Integer bit width for bitwise and shift operators (note: `bit(x, k)` accepts `0..32` on all backends).
    pub bitwise_width: u8,
    /// Maximum distinct input bands (`None` means bounded by the caller's dataset band count).
    pub max_bands: Option<usize>,
    /// Bytecode instruction budget.
    pub max_ops: OpBudget,
    /// Whether 2D spatial neighborhood operators (`focal_*`, `dx`, `dy`, `grad`) are supported.
    pub spatial_ops: bool,
}

impl ExprCapabilities {
    /// CPU `f32` tile-rendering stack-VM (`crate::expr_vm::ExprProgram`).
    pub const CPU_F32: Self = Self {
        dialect: ExprDialect::TileF32,
        precision: ExprPrecision::F32,
        arithmetic: ExprArithmetic::Tile {
            div_epsilon: DIV_EPSILON,
        },
        bitwise_width: 32,
        max_bands: Some(MAX_EXPR_BANDS),
        max_ops: OpBudget::Default(ExprProgram::MAX_OPS),
        spatial_ops: true,
    };

    /// CPU `f64` numexpr tree-walker (`crate::point_expr::Program`).
    pub const CPU_F64: Self = Self {
        dialect: ExprDialect::PointF64,
        precision: ExprPrecision::F64,
        arithmetic: ExprArithmetic::PointIeeeNanToNum,
        bitwise_width: 64,
        max_bands: None,
        max_ops: OpBudget::NoBytecode,
        spatial_ops: false,
    };

    /// GPU WGSL `f32` stack-VM (`crates/cogzilla-gpu/src/shaders/common_expr_vm.wgsl`).
    pub const GPU_WGSL: Self = Self {
        dialect: ExprDialect::TileF32,
        precision: ExprPrecision::F32,
        arithmetic: ExprArithmetic::Tile {
            div_epsilon: DIV_EPSILON,
        },
        bitwise_width: 32,
        max_bands: Some(GPU_MAX_BANDS),
        max_ops: OpBudget::Hard(GPU_MAX_OPS),
        spatial_ops: false,
    };

    /// Whether `^` is accepted as an exponentiation alias for `**`.
    pub const fn caret_pow(self) -> bool {
        self.dialect.parse_options().allow_caret_pow
    }

    /// Whether the bare `nan` identifier literal is accepted.
    pub const fn nan_literal(self) -> bool {
        self.dialect.allows_nan_literal()
    }
}

/// Whether `call` lowers to a GPU-supported WGSL VM opcode.
pub const fn gpu_supports_call(call: ResolvedCall) -> bool {
    match pointwise_op(call) {
        Some(op) => op.gpu_supported(),
        None => false,
    }
}

/// Near-zero denominator guard shared by `expr_vm`, `bandmath`, and `common_expr_vm.wgsl`.
/// Tile rendering maps `|denom| < DIV_EPSILON` to `NaN` (transparent/nodata pixel).
pub const DIV_EPSILON: f32 = 1e-12;

macro_rules! pilot_scalar_arm_body {
    (Unary, $vm_scalar:path, $stack:ident, $sp:ident) => {{
        $stack[$sp - 1] = $vm_scalar($stack[$sp - 1]);
    }};
    (Binary, $vm_scalar:path, $stack:ident, $sp:ident) => {{
        $sp -= 1;
        let a = $stack[$sp - 1];
        let b = $stack[$sp];
        $stack[$sp - 1] = $vm_scalar(a, b);
    }};
}

macro_rules! dispatch_vm_scalar_inner {
    (
        [ $op:expr, $stack:ident, $sp:ident, { $($rest:tt)* } ]
        $($variant:ident $(as $call:ident)?: $name:literal, [$($alias:literal),*], $arity:ident, $result_kind:ident, $point_plain:literal,
            $point_kind:ident($($point_arg:tt)*), $vm_scalar:path, $vm_row_kind:ident($($vm_row_arg:tt)*), $wire:literal, $wgsl_fn:literal, cases $cases:tt;)*
    ) => {
        match $op {
            $(
                Op::$variant => pilot_scalar_arm_body!($arity, $vm_scalar, $stack, $sp),
            )*
            $($rest)*
        }
    };
}

macro_rules! dispatch_vm_scalar {
    ($op:expr, $stack:ident, $sp:ident, { $($rest:tt)* }) => {
        crate::expr_ops::with_pilot_expr_ops!(
            dispatch_vm_scalar_inner,
            $op, $stack, $sp, { $($rest)* }
        )
    };
}

// Keep scalar raster expressions on the same opcodes and nodata rules at both precisions.
mod scalar32 {
    use super::{
        CmpOp, DIV_EPSILON, MAX_EXPR_BANDS, MAX_VM_STACK, Op,
        fast_acos_f32 as eval_arccos_scalar, fast_asin_f32 as eval_arcsin_scalar,
        fast_atan_f32 as eval_arctan_scalar, fast_cosh_f32 as eval_cosh_scalar,
        fast_db_from_power as db_from_power, fast_sinh_f32 as eval_sinh_scalar,
        fast_tan_f32 as eval_tan_scalar, fast_tanh_f32 as eval_tanh_scalar,
    };
    type Scalar = f32;
    include!("expr_vm/scalar.rs");
}

#[allow(clippy::useless_conversion, reason = "shared scalar VM widens f32 or retains f64 for variance")]
mod scalar64 {
    use super::{CmpOp, DIV_EPSILON, MAX_EXPR_BANDS, MAX_VM_STACK, Op};
    type Scalar = f64;
    fn db_from_power(x: f64) -> f64 {
        if x > 0.0 { 10.0 * x.log10() } else { f64::NAN }
    }
    fn eval_tan_scalar(x: f64) -> f64 {
        x.tan()
    }
    fn eval_arcsin_scalar(x: f64) -> f64 {
        if (-1.0..=1.0).contains(&x) { x.asin() } else { f64::NAN }
    }
    fn eval_arccos_scalar(x: f64) -> f64 {
        if (-1.0..=1.0).contains(&x) { x.acos() } else { f64::NAN }
    }
    fn eval_arctan_scalar(x: f64) -> f64 {
        x.atan()
    }
    fn eval_sinh_scalar(x: f64) -> f64 {
        x.sinh()
    }
    fn eval_cosh_scalar(x: f64) -> f64 {
        x.cosh()
    }
    fn eval_tanh_scalar(x: f64) -> f64 {
        x.tanh()
    }
    include!("expr_vm/scalar.rs");
}

pub(crate) use scalar64::{maximum, minimum};

use scalar32::{
    eval_bit, eval_bit_not_int, eval_bitand_scalar as eval_bitand_f32,
    eval_bitor_scalar as eval_bitor_f32, eval_bitxor_scalar as eval_bitxor_f32,
    eval_log1p_scalar as eval_log1p_f32, eval_ops_scalar, eval_pow as eval_pow_f32, eval_shl,
    eval_shr, eval_sqrt_scalar as eval_sqrt_f32, mod_pow2_finish,
};
#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
use scalar32::{eval_ln_scalar as eval_ln_f32, eval_log10_scalar as eval_log10_f32};
pub(crate) use scalar32::tile_div;

/// Fast IEEE-754 `10 * log10(power)` for SAR gamma-naught linear power -> decibels (dB).
/// Accurate to `< 0.004 dB` across the entire positive `f32` range (far tighter than 8-bit PNG quantization)
/// and ~5x faster than `libm::log10f`, fully inlineable and branch-minimal.
#[inline(always)]
pub fn fast_db_from_power(power: f32) -> f32 {
    if power <= 0.0 || power.is_nan() {
        return f32::NAN;
    }
    if !power.is_finite() {
        return f32::INFINITY;
    }
    let (norm_power, exp_adjust) = if power < f32::MIN_POSITIVE {
        // Subnormal: scale by 2^24 so bit extraction sees a normalized mantissa.
        (power * 16_777_216.0, -24.0_f32)
    } else {
        (power, 0.0_f32)
    };
    let bits = norm_power.to_bits();
    let exp = ((bits >> 23) as i32 - 127) as f32 + exp_adjust;
    let m = f32::from_bits((bits & 0x007F_FFFF) | 0x3F80_0000); // m in [1.0, 2.0)
    // Degree-4 minimax polynomial for log2(m) on [1, 2) via t = m - 1 in [0, 1)
    let t = m - 1.0;
    // 1.442_695 is a fitted polynomial coefficient, not LOG2_E.
    #[allow(clippy::approx_constant)]
    let log2_m = (((-0.081_615_807 * t + 0.345_287_06) * t - 0.706_980_2) * t + 1.442_695) * t;
    // 10 * log10(2) = 3.010299956639812
    3.010_3 * (exp + log2_m)
}

/// 4-wide `wasm32` `simd128` vectorization of [`fast_db_from_power`] (bit-identical to scalar).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn eval_db_row_wasm(s: &mut [f32]) {
    use core::arch::wasm32::*;
    let v_zero = f32x4_splat(0.0);
    let v_one = f32x4_splat(1.0);
    let v_inf = f32x4_splat(f32::INFINITY);
    let v_nan = f32x4_splat(f32::NAN);
    let v_min_norm = f32x4_splat(f32::MIN_POSITIVE);
    let v_sub_scale = f32x4_splat(16_777_216.0);
    let v_sub_bias = f32x4_splat(-24.0);
    let v_bias = i32x4_splat(127);
    let v_mant_mask = i32x4_splat(0x007F_FFFF);
    let v_exp_one = i32x4_splat(0x3F80_0000);
    let c4 = f32x4_splat(-0.081_615_807);
    let c3 = f32x4_splat(0.345_287_06);
    let c2 = f32x4_splat(-0.706_980_2);
    #[allow(clippy::approx_constant)]
    let c1 = f32x4_splat(1.442_695);
    let v_scale = f32x4_splat(3.010_3);

    let len = s.len();
    let ptr = s.as_mut_ptr();
    let mut i = 0usize;
    while i + 4 <= len {
        unsafe {
            let x = v128_load(ptr.add(i) as *const v128);
            let is_pos = f32x4_gt(x, v_zero);
            let is_inf = f32x4_eq(x, v_inf);
            let is_sub = v128_and(is_pos, f32x4_lt(x, v_min_norm));
            let x_norm = v128_bitselect(f32x4_mul(x, v_sub_scale), x, is_sub);
            let exp_adj = v128_bitselect(v_sub_bias, v_zero, is_sub);
            let exp = f32x4_add(
                f32x4_convert_i32x4(i32x4_sub(u32x4_shr(x_norm, 23), v_bias)),
                exp_adj,
            );
            let m = v128_or(v128_and(x_norm, v_mant_mask), v_exp_one);
            let t = f32x4_sub(m, v_one);
            let p = f32x4_add(f32x4_mul(c4, t), c3);
            let p = f32x4_add(f32x4_mul(p, t), c2);
            let p = f32x4_add(f32x4_mul(p, t), c1);
            let log2_m = f32x4_mul(p, t);
            let val = f32x4_mul(v_scale, f32x4_add(exp, log2_m));
            let res = v128_bitselect(v_inf, val, is_inf);
            let res = v128_bitselect(res, v_nan, is_pos);
            v128_store(ptr.add(i) as *mut v128, res);
        }
        i += 4;
    }
    while i < len {
        s[i] = fast_db_from_power(s[i]);
        i += 1;
    }
}

/// 4-wide `wasm32` `simd128` vectorized `scale * log2(x)` (`scale = 1.0`, `LN_2`, or `LOG10_2`).
/// Uses range reduction to `m ∈ [sqrt(0.5), sqrt(2))` and the odd-series `2*u*(1 + u^2/3 + ...)`
/// in `u = (m - 1) / (m + 1)` (max error <= 2 ULP across all normal and subnormal positive `f32`).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn eval_log_row_wasm(s: &mut [f32], scale: f32) {
    use core::arch::wasm32::*;
    let v_zero = f32x4_splat(0.0);
    let v_one = f32x4_splat(1.0);
    let v_inf = f32x4_splat(f32::INFINITY);
    let v_nan = f32x4_splat(f32::NAN);
    let v_min_norm = f32x4_splat(f32::MIN_POSITIVE);
    let v_sub_scale = f32x4_splat(16_777_216.0); // 2^24
    let v_sub_bias = f32x4_splat(24.0);
    // Offset so mantissa lands in [sqrt(0.5), sqrt(2)): 0x3F80_0000 - 0x3F35_04F3 = 0x004A_FB0D.
    let v_sqrt_off = i32x4_splat(0x004A_FB0D);
    let v_sqrt_half = i32x4_splat(0x3F35_04F3);
    let v_mant_mask = i32x4_splat(0x007F_FFFF);
    let v_bias = i32x4_splat(127);
    let v_two_log2_e = f32x4_splat(2.0 * core::f32::consts::LOG2_E);
    let c3 = f32x4_splat(1.0 / 3.0);
    let c5 = f32x4_splat(1.0 / 5.0);
    let c7 = f32x4_splat(1.0 / 7.0);
    let c9 = f32x4_splat(1.0 / 9.0);
    let v_scale = f32x4_splat(scale);

    let len = s.len();
    let ptr = s.as_mut_ptr();
    let mut i = 0usize;
    while i + 4 <= len {
        unsafe {
            let x = v128_load(ptr.add(i) as *const v128);
            let is_pos = f32x4_gt(x, v_zero);
            let is_inf = f32x4_eq(x, v_inf);
            let is_sub = f32x4_lt(x, v_min_norm);
            let xn = v128_bitselect(f32x4_mul(x, v_sub_scale), x, is_sub);
            let sub_adj = v128_bitselect(v_sub_bias, v_zero, is_sub);

            let adj = i32x4_add(xn, v_sqrt_off);
            let exp = f32x4_sub(
                f32x4_convert_i32x4(i32x4_sub(u32x4_shr(adj, 23), v_bias)),
                sub_adj,
            );
            let m = i32x4_add(v128_and(adj, v_mant_mask), v_sqrt_half);
            let u = f32x4_div(f32x4_sub(m, v_one), f32x4_add(m, v_one));
            let u2 = f32x4_mul(u, u);
            let p = f32x4_add(f32x4_mul(c9, u2), c7);
            let p = f32x4_add(f32x4_mul(p, u2), c5);
            let p = f32x4_add(f32x4_mul(p, u2), c3);
            let p = f32x4_add(f32x4_mul(p, u2), v_one);
            let log2_m = f32x4_mul(f32x4_mul(v_two_log2_e, u), p);
            let val = f32x4_mul(v_scale, f32x4_add(exp, log2_m));
            let res = v128_bitselect(v_inf, val, is_inf);
            let res = v128_bitselect(res, v_nan, is_pos);
            v128_store(ptr.add(i) as *mut v128, res);
        }
        i += 4;
    }
    while i < len {
        let x = s[i];
        s[i] = if x > 0.0 { x.log2() * scale } else { f32::NAN };
        i += 1;
    }
}

/// 4-wide `wasm32` `simd128` vectorized `exp(x)` via Cody-Waite range reduction `x = k*ln(2) + r`
/// (`|r| <= ln(2)/2`) and degree-6 Taylor polynomial (<= 2 ULP across normal `f32` outputs).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn eval_exp_row_wasm(s: &mut [f32]) {
    use core::arch::wasm32::*;
    let v_one = f32x4_splat(1.0);
    let v_log2_e = f32x4_splat(core::f32::consts::LOG2_E);
    // Cody-Waite split of ln(2): LN2_HI + LN2_LO = ln(2) to 40+ bits.
    let v_ln2_hi = f32x4_splat(0.693_145_75);
    let v_ln2_lo = f32x4_splat(1.428_606_8e-6);
    let v_bias = i32x4_splat(127);
    let c2 = f32x4_splat(0.5);
    let c3 = f32x4_splat(1.0 / 6.0);
    let c4 = f32x4_splat(1.0 / 24.0);
    let c5 = f32x4_splat(1.0 / 120.0);
    let c6 = f32x4_splat(1.0 / 720.0);

    let len = s.len();
    let ptr = s.as_mut_ptr();
    let mut i = 0usize;
    while i + 4 <= len {
        unsafe {
            let x = v128_load(ptr.add(i) as *const v128);
            let kf = f32x4_nearest(f32x4_mul(x, v_log2_e));
            // Constructing 2^k from exponent bits requires a normal finite power of two.
            if v128_any_true(v128_or(f32x4_lt(kf, f32x4_splat(-126.0)), f32x4_gt(kf, f32x4_splat(127.0)))) {
                for v in &mut s[i..i + 4] {
                    *v = v.exp();
                }
                i += 4;
                continue;
            }
            let r = f32x4_sub(f32x4_sub(x, f32x4_mul(kf, v_ln2_hi)), f32x4_mul(kf, v_ln2_lo));
            let p = f32x4_add(f32x4_mul(c6, r), c5);
            let p = f32x4_add(f32x4_mul(p, r), c4);
            let p = f32x4_add(f32x4_mul(p, r), c3);
            let p = f32x4_add(f32x4_mul(p, r), c2);
            let p = f32x4_add(f32x4_mul(p, r), v_one);
            let p = f32x4_add(f32x4_mul(p, r), v_one);
            let ki = i32x4_trunc_sat_f32x4(kf);
            let pow2k = i32x4_shl(i32x4_add(ki, v_bias), 23);
            let val = f32x4_mul(p, pow2k);
            v128_store(ptr.add(i) as *mut v128, val);
        }
        i += 4;
    }
    while i < len {
        s[i] = s[i].exp();
        i += 1;
    }
}

/// Minimax odd polynomial for `atan(z)` on `z ∈ [0, 1]` (Abramowitz & Stegun 4.4.49,
/// `|err| <= 2e-8` rad across `[0, 1]`, branchless & auto-vectorizable).
#[inline(always)]
fn fast_atan_unit_f32(z: f32) -> f32 {
    let z2 = z * z;
    let p = 0.002_866_225_7_f32;
    let p = p * z2 - 0.016_165_737_f32;
    let p = p * z2 + 0.042_909_614_f32;
    let p = p * z2 - 0.075_289_64_f32;
    let p = p * z2 + 0.106_562_64_f32;
    let p = p * z2 - 0.142_089_f32;
    let p = p * z2 + 0.199_935_5_f32;
    let p = p * z2 - 0.333_331_46_f32;
    let p = p * z2 + 1.0_f32;
    z * p
}

/// Fast, branchless `atan(x)` accurate to `< 2e-7` rad across all finite `f32`, with exact
/// IEEE-754 handling of `NaN` and `±inf` (#1324).
#[inline(always)]
pub(crate) fn fast_atan_f32(x: f32) -> f32 {
    if !x.is_finite() {
        return x.atan();
    }
    let ax = x.abs();
    let r = if ax <= 1.0 {
        fast_atan_unit_f32(ax)
    } else {
        core::f32::consts::FRAC_PI_2 - fast_atan_unit_f32(1.0 / ax)
    };
    r.copysign(x)
}

/// Fast, branchless `atan2(y, x)` accurate to `< 2e-7` rad across all finite `(y, x)`, with exact
/// IEEE-754 handling of `NaN`, `±inf`, and `(±0, ±0)` (#1324).
#[inline(always)]
pub(crate) fn fast_atan2_f32(y: f32, x: f32) -> f32 {
    if !x.is_finite() || !y.is_finite() {
        return y.atan2(x);
    }
    let ax = x.abs();
    let ay = y.abs();
    let max_v = ax.max(ay);
    if max_v == 0.0 {
        return if x.is_sign_negative() {
            core::f32::consts::PI.copysign(y)
        } else {
            y
        };
    }
    let z = ax.min(ay) / max_v;
    let mut r = fast_atan_unit_f32(z);
    if ay > ax {
        r = core::f32::consts::FRAC_PI_2 - r;
    }
    if x < 0.0 {
        r = core::f32::consts::PI - r;
    }
    r.copysign(y)
}

/// 4-wide `wasm32` `simd128` vectorized `sin(x)` / `cos(x)` via Cody-Waite `pi/2` range reduction
/// and minimax polynomials on `[-pi/4, pi/4]` (max error <= 2 ULP for `|x| <= 16384`; scalar
/// fallback for non-finite or huge arguments).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn eval_sin_cos_row_wasm(s: &mut [f32], is_cos: bool) {
    use core::arch::wasm32::*;
    let v_two_over_pi = f32x4_splat(core::f32::consts::FRAC_2_PI);
    // 3-part 12-bit-mantissa Cody-Waite split of pi/2 (exact `kf * hi` and `kf * mid` for |kf| <= 4096;
    // sum matches pi/2 to 5.3e-15).
    let v_pio2_hi = f32x4_splat(f32::from_bits(0x3fc9_0000));
    let v_pio2_mid = f32x4_splat(f32::from_bits(0x39fd_a000));
    let v_pio2_lo = f32x4_splat(f32::from_bits(0x33a2_2168));
    let v_max_x = f32x4_splat(6_400.0_f32);
    let v_one = f32x4_splat(1.0);
    let v_sign_bit = i32x4_splat(i32::MIN);
    let v_i1 = i32x4_splat(1);
    let v_i2 = i32x4_splat(2);
    let v_i0 = i32x4_splat(0);
    let s3 = f32x4_splat(-1.666_666_6e-1_f32);
    let s5 = f32x4_splat(8.333_319_e-3_f32);
    let s7 = f32x4_splat(-1.983_933_5e-4_f32);
    let c2 = f32x4_splat(-0.5_f32);
    let c4 = f32x4_splat(4.166_664_6e-2_f32);
    let c6 = f32x4_splat(-1.388_731_6e-3_f32);
    let c8 = f32x4_splat(2.443_315_7e-5_f32);
    let q_off = i32x4_splat(if is_cos { 1 } else { 0 });

    let len = s.len();
    let ptr = s.as_mut_ptr();
    let mut i = 0usize;
    while i + 4 <= len {
        unsafe {
            let x = v128_load(ptr.add(i) as *const v128);
            let bad = v128_or(f32x4_ne(x, x), f32x4_gt(f32x4_abs(x), v_max_x));
            if v128_any_true(bad) {
                for j in i..i + 4 {
                    s[j] = if is_cos { s[j].cos() } else { s[j].sin() };
                }
                i += 4;
                continue;
            }
            let kf = f32x4_nearest(f32x4_mul(x, v_two_over_pi));
            let r = f32x4_sub(x, f32x4_mul(kf, v_pio2_hi));
            let r = f32x4_sub(r, f32x4_mul(kf, v_pio2_mid));
            let r = f32x4_sub(r, f32x4_mul(kf, v_pio2_lo));
            let r2 = f32x4_mul(r, r);

            // sin(r) = r * (1 + r^2 * (s3 + r^2 * (s5 + r^2 * s7)))
            let sp = f32x4_add(f32x4_mul(s7, r2), s5);
            let sp = f32x4_add(f32x4_mul(sp, r2), s3);
            let sin_r = f32x4_add(r, f32x4_mul(r, f32x4_mul(r2, sp)));

            // cos(r) = 1 + r^2 * (c2 + r^2 * (c4 + r^2 * (c6 + r^2 * c8)))
            let cp = f32x4_add(f32x4_mul(c8, r2), c6);
            let cp = f32x4_add(f32x4_mul(cp, r2), c4);
            let cp = f32x4_add(f32x4_mul(cp, r2), c2);
            let cos_r = f32x4_add(v_one, f32x4_mul(r2, cp));

            let q = i32x4_add(i32x4_trunc_sat_f32x4(kf), q_off);
            let use_cos = i32x4_ne(v128_and(q, v_i1), v_i0);
            let neg_mask = i32x4_ne(v128_and(q, v_i2), v_i0);
            let val = v128_bitselect(cos_r, sin_r, use_cos);
            let res = v128_xor(val, v128_and(neg_mask, v_sign_bit));
            v128_store(ptr.add(i) as *mut v128, res);
        }
        i += 4;
    }
    while i < len {
        s[i] = if is_cos { s[i].cos() } else { s[i].sin() };
        i += 1;
    }
}

/// 4-wide `wasm32` `simd128` vectorized `atan2(y, x)` using A&S 4.4.49 minimax polynomial on
/// `[0, 1]` (exact scalar fallback for non-finite or `(0, 0)` lanes).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn eval_atan2_row_wasm(lhs: &mut [f32], rhs: &[f32]) {
    use core::arch::wasm32::*;
    let v_zero = f32x4_splat(0.0);
    let v_one = f32x4_splat(1.0);
    let v_inf = f32x4_splat(f32::INFINITY);
    let v_pi = f32x4_splat(core::f32::consts::PI);
    let v_pio2 = f32x4_splat(core::f32::consts::FRAC_PI_2);
    let v_sign_bit = i32x4_splat(i32::MIN);
    let a17 = f32x4_splat(0.002_866_225_7_f32);
    let a15 = f32x4_splat(-0.016_165_737_f32);
    let a13 = f32x4_splat(0.042_909_614_f32);
    let a11 = f32x4_splat(-0.075_289_64_f32);
    let a9 = f32x4_splat(0.106_562_64_f32);
    let a7 = f32x4_splat(-0.142_089_f32);
    let a5 = f32x4_splat(0.199_935_5_f32);
    let a3 = f32x4_splat(-0.333_331_46_f32);

    let len = lhs.len();
    let lptr = lhs.as_mut_ptr();
    let rptr = rhs.as_ptr();
    let mut i = 0usize;
    while i + 4 <= len {
        unsafe {
            let y = v128_load(lptr.add(i) as *const v128);
            let x = v128_load(rptr.add(i) as *const v128);
            let ax = f32x4_abs(x);
            let ay = f32x4_abs(y);
            let max_v = f32x4_pmax(ax, ay);
            let bad = v128_or(
                v128_or(f32x4_ne(x, x), f32x4_ne(y, y)),
                v128_or(f32x4_eq(max_v, v_zero), f32x4_eq(max_v, v_inf)),
            );
            if v128_any_true(bad) {
                for j in i..i + 4 {
                    let a = lhs[j];
                    let b = rhs[j];
                    lhs[j] = if a.is_nan() || b.is_nan() { f32::NAN } else { fast_atan2_f32(a, b) };
                }
                i += 4;
                continue;
            }
            let z = f32x4_div(f32x4_pmin(ax, ay), max_v);
            let z2 = f32x4_mul(z, z);
            let p = f32x4_add(f32x4_mul(a17, z2), a15);
            let p = f32x4_add(f32x4_mul(p, z2), a13);
            let p = f32x4_add(f32x4_mul(p, z2), a11);
            let p = f32x4_add(f32x4_mul(p, z2), a9);
            let p = f32x4_add(f32x4_mul(p, z2), a7);
            let p = f32x4_add(f32x4_mul(p, z2), a5);
            let p = f32x4_add(f32x4_mul(p, z2), a3);
            let p = f32x4_add(f32x4_mul(p, z2), v_one);
            let r = f32x4_mul(z, p);
            let r = v128_bitselect(f32x4_sub(v_pio2, r), r, f32x4_gt(ay, ax));
            let r = v128_bitselect(f32x4_sub(v_pi, r), r, f32x4_lt(x, v_zero));
            let res = v128_or(r, v128_and(y, v_sign_bit));
            v128_store(lptr.add(i) as *mut v128, res);
        }
        i += 4;
    }
    while i < len {
        let a = lhs[i];
        let b = rhs[i];
        lhs[i] = if a.is_nan() || b.is_nan() { f32::NAN } else { fast_atan2_f32(a, b) };
        i += 1;
    }
}

/// 4-wide `wasm32` `simd128` vectorized `pow(a, b)` for positive finite bases `a > 0` via
/// `exp2(b * log2(a))` (scalar `eval_pow_f32` fallback for any lane with `a <= 0` or non-finite).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn eval_pow_row_wasm(lhs: &mut [f32], rhs: &[f32]) {
    use core::arch::wasm32::*;
    let v_one = f32x4_splat(1.0);
    let v_inf = f32x4_splat(f32::INFINITY);
    let v_min_norm = f32x4_splat(f32::MIN_POSITIVE);
    let v_sqrt_off = i32x4_splat(0x004A_FB0D);
    let v_sqrt_half = i32x4_splat(0x3F35_04F3);
    let v_mant_mask = i32x4_splat(0x007F_FFFF);
    let v_bias = i32x4_splat(127);
    let v_two_log2_e = f32x4_splat(2.0 * core::f32::consts::LOG2_E);
    let l3 = f32x4_splat(1.0 / 3.0);
    let l5 = f32x4_splat(1.0 / 5.0);
    let l7 = f32x4_splat(1.0 / 7.0);
    let l9 = f32x4_splat(1.0 / 9.0);
    let v_ln2 = f32x4_splat(core::f32::consts::LN_2);
    let v_max_t = f32x4_splat(127.0);
    let v_min_t = f32x4_splat(-126.0);
    let e2 = f32x4_splat(0.5);
    let e3 = f32x4_splat(1.0 / 6.0);
    let e4 = f32x4_splat(1.0 / 24.0);
    let e5 = f32x4_splat(1.0 / 120.0);
    let e6 = f32x4_splat(1.0 / 720.0);

    let len = lhs.len();
    let lptr = lhs.as_mut_ptr();
    let rptr = rhs.as_ptr();
    let mut i = 0usize;
    while i + 4 <= len {
        unsafe {
            let a = v128_load(lptr.add(i) as *const v128);
            let b = v128_load(rptr.add(i) as *const v128);
            // Fast path requires normal positive finite `a` and finite `b`.
            let bad = v128_or(
                v128_or(f32x4_lt(a, v_min_norm), f32x4_eq(a, v_inf)),
                v128_or(f32x4_ne(a, a), v128_or(f32x4_ne(b, b), f32x4_eq(f32x4_abs(b), v_inf))),
            );
            if v128_any_true(bad) {
                for j in i..i + 4 {
                    lhs[j] = eval_pow_f32(lhs[j], rhs[j]);
                }
                i += 4;
                continue;
            }
            let adj = i32x4_add(a, v_sqrt_off);
            let exp_a = f32x4_convert_i32x4(i32x4_sub(u32x4_shr(adj, 23), v_bias));
            let m = i32x4_add(v128_and(adj, v_mant_mask), v_sqrt_half);
            let u = f32x4_div(f32x4_sub(m, v_one), f32x4_add(m, v_one));
            let u2 = f32x4_mul(u, u);
            let lp = f32x4_add(f32x4_mul(l9, u2), l7);
            let lp = f32x4_add(f32x4_mul(lp, u2), l5);
            let lp = f32x4_add(f32x4_mul(lp, u2), l3);
            let lp = f32x4_add(f32x4_mul(lp, u2), v_one);
            let log2_a = f32x4_add(exp_a, f32x4_mul(f32x4_mul(v_two_log2_e, u), lp));

            let t = f32x4_mul(b, log2_a);
            if v128_any_true(v128_or(f32x4_gt(t, v_max_t), f32x4_lt(t, v_min_t))) {
                for j in i..i + 4 {
                    lhs[j] = eval_pow_f32(lhs[j], rhs[j]);
                }
                i += 4;
                continue;
            }
            let kf = f32x4_nearest(t);
            let r = f32x4_mul(f32x4_sub(t, kf), v_ln2);
            let ep = f32x4_add(f32x4_mul(e6, r), e5);
            let ep = f32x4_add(f32x4_mul(ep, r), e4);
            let ep = f32x4_add(f32x4_mul(ep, r), e3);
            let ep = f32x4_add(f32x4_mul(ep, r), e2);
            let ep = f32x4_add(f32x4_mul(ep, r), v_one);
            let ep = f32x4_add(f32x4_mul(ep, r), v_one);
            let ki = i32x4_trunc_sat_f32x4(kf);
            let pow2k = i32x4_shl(i32x4_add(ki, v_bias), 23);
            let val = f32x4_mul(ep, pow2k);
            v128_store(lptr.add(i) as *mut v128, val);
        }
        i += 4;
    }
    while i < len {
        lhs[i] = eval_pow_f32(lhs[i], rhs[i]);
        i += 1;
    }
}

/// Fast scalar `exp(x)` for `f32` via Cody-Waite `ln(2)` range reduction and degree-6 Taylor
/// polynomial (`<= 2 ULP` across normal outputs; exact `0.0` / `+inf` / `NaN` handling, #1324).
#[inline(always)]
fn fast_exp_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    if x > 88.722_84 {
        return f32::INFINITY;
    }
    if x < -103.972_08 {
        return 0.0;
    }
    let kf = (x * core::f32::consts::LOG2_E).round_ties_even();
    // Cody-Waite split of ln(2): LN2_HI + LN2_LO = ln(2) to 40+ bits.
    let r = (x - kf * 0.693_145_75_f32) - kf * 1.428_606_8e-6_f32;
    let p = (((((1.0 / 720.0) * r + (1.0 / 120.0)) * r + (1.0 / 24.0)) * r + (1.0 / 6.0)) * r
        + 0.5)
        * r
        + 1.0;
    let p = p * r + 1.0;
    let ki = kf as i32;
    if ki > 127 {
        // ki == 128 (x in [88.376, 88.723]): split 2^128 = 2^127 * 2.0.
        let pow2_127 = f32::from_bits(254u32 << 23);
        (p * pow2_127) * 2.0
    } else if ki < -126 {
        // Subnormal result: split 2^ki = 2^(ki + 64) * 2^-64.
        let pow2_hi = f32::from_bits(((ki + 191) as u32) << 23);
        let pow2_lo = f32::from_bits(63u32 << 23);
        (p * pow2_hi) * pow2_lo
    } else {
        let pow2k = f32::from_bits(((ki + 127) as u32) << 23);
        p * pow2k
    }
}

/// Fast scalar `tan(x)` for `f32` via 3-part Cody-Waite `pi/2` range reduction and minimax
/// `sin(r)` / `cos(r)` polynomials on `[-pi/4, pi/4]` (`|x| <= 6400`; `NaN` for non-finite,
/// `x.tan()` fallback for huge finite angles, #1324).
#[inline(always)]
pub(crate) fn fast_tan_f32(x: f32) -> f32 {
    if !x.is_finite() {
        return f32::NAN;
    }
    if x == 0.0 {
        return x;
    }
    if x.abs() > 6_400.0_f32 {
        return x.tan();
    }
    let kf = (x * core::f32::consts::FRAC_2_PI).round_ties_even();
    let pio2_hi = f32::from_bits(0x3fc9_0000);
    let pio2_mid = f32::from_bits(0x39fd_a000);
    let pio2_lo = f32::from_bits(0x33a2_2168);
    let mut r = ((x - kf * pio2_hi) - kf * pio2_mid) - kf * pio2_lo;
    // Near poles or non-zero multiples of pi/2, f32 Cody-Waite reduction loses relative
    // precision when |r| is tiny; refine with a 2-part exact-product f64 split of pi/2 (~90 bits).
    if kf != 0.0_f32 && r.abs() < 1e-4_f32 {
        let kf64 = f64::from(kf);
        // 37-bit mantissa (16 trailing zero bits) => `kf64 * pio2_64_hi` is exact for |kf| <= 4096.
        let pio2_64_hi = f64::from_bits(0x3ff9_21fb_5444_0000);
        let pio2_64_lo = 2.563_344_144_979_565_5e-12_f64;
        r = ((f64::from(x) - kf64 * pio2_64_hi) - kf64 * pio2_64_lo) as f32;
    }
    let r2 = r * r;

    let sp = (-1.983_933_5e-4_f32 * r2 + 8.333_319_e-3_f32) * r2 - 1.666_666_6e-1_f32;
    let sin_r = r + r * (r2 * sp);

    let cp = ((2.443_315_7e-5_f32 * r2 - 1.388_731_6e-3_f32) * r2 + 4.166_664_6e-2_f32) * r2
        - 0.5_f32;
    let cos_r = 1.0_f32 + r2 * cp;

    let q = kf as i32;
    if (q & 1) != 0 {
        -cos_r / sin_r
    } else {
        sin_r / cos_r
    }
}

/// Cephes degree-4 minimax polynomial `P(z)` for `(asin(sqrt(z)) - sqrt(z)) / (z * sqrt(z))`
/// on `z ∈ [0, 0.25]` (`|err| <= 2e-8` rad).
#[inline(always)]
fn fast_asin_poly_f32(z: f32) -> f32 {
    let p = 4.216_32e-2_f32;
    let p = p * z + 2.418_131e-2_f32;
    let p = p * z + 4.547_002_6e-2_f32;
    let p = p * z + 7.495_300_3e-2_f32;
    p * z + 1.666_675_2e-1_f32
}

/// Fast scalar `asin(x)` for `f32` using half-angle reduction at `|x| = 0.5` and Cephes minimax
/// polynomial (`< 5e-7` rad across `[-1, 1]`; `NaN` for `|x| > 1` or `NaN`, #1324).
#[inline(always)]
pub(crate) fn fast_asin_f32(x: f32) -> f32 {
    let a = x.abs();
    if a.is_nan() || a > 1.0_f32 {
        return f32::NAN;
    }
    let r = if a <= 0.5_f32 {
        let z = a * a;
        a + a * z * fast_asin_poly_f32(z)
    } else {
        let z = 0.5_f32 * (1.0_f32 - a);
        let s = z.sqrt();
        let y = s + s * z * fast_asin_poly_f32(z);
        core::f32::consts::FRAC_PI_2 - 2.0_f32 * y
    };
    r.copysign(x)
}

/// Fast scalar `acos(x)` for `f32` using half-angle reduction at `|x| = 0.5` and Cephes minimax
/// polynomial (`< 5e-7` rad across `[-1, 1]`, cancellation-free near `x = 1.0`; `NaN` for
/// `|x| > 1` or `NaN`, #1324).
#[inline(always)]
pub(crate) fn fast_acos_f32(x: f32) -> f32 {
    let a = x.abs();
    if a.is_nan() || a > 1.0_f32 {
        return f32::NAN;
    }
    if a <= 0.5_f32 {
        let z = a * a;
        let y = a + a * z * fast_asin_poly_f32(z);
        core::f32::consts::FRAC_PI_2 - y.copysign(x)
    } else {
        let z = 0.5_f32 * (1.0_f32 - a);
        let s = z.sqrt();
        let y = 2.0_f32 * (s + s * z * fast_asin_poly_f32(z));
        if x < 0.0_f32 {
            core::f32::consts::PI - y
        } else {
            y
        }
    }
}

/// Fast scalar `sinh(x)` for `f32`: odd Taylor polynomial on `|x| < 1`, `0.5 * (e^|x| - e^-|x|)`
/// via `fast_exp_f32` on `[1, 88]`, and half-argument squaring on `(88, 90]` so finite outputs up
/// to `~89.416` do not overflow prematurely (`±inf` beyond, `NaN` propagated, #1324).
#[inline(always)]
pub(crate) fn fast_sinh_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    let a = x.abs();
    let r = if a < 1.0_f32 {
        let x2 = a * a;
        let p = (((1.0 / 362_880.0_f32) * x2 + (1.0 / 5_040.0_f32)) * x2 + (1.0 / 120.0_f32)) * x2
            + (1.0 / 6.0_f32);
        a + a * (x2 * p)
    } else if a <= 88.0_f32 {
        let e = fast_exp_f32(a);
        0.5_f32 * (e - e.recip())
    } else if a <= 90.0_f32 {
        let t = fast_exp_f32(0.5_f32 * a);
        (0.5_f32 * t) * t
    } else {
        f32::INFINITY
    };
    r.copysign(x)
}

/// Fast scalar `cosh(x)` for `f32`: `0.5 * (e^|x| + e^-|x|)` via `fast_exp_f32` on `|x| <= 88`,
/// half-argument squaring on `(88, 90]`, `+inf` beyond, `NaN` propagated (#1324).
#[inline(always)]
pub(crate) fn fast_cosh_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    let a = x.abs();
    if a <= 88.0_f32 {
        let e = fast_exp_f32(a);
        0.5_f32 * (e + e.recip())
    } else if a <= 90.0_f32 {
        let t = fast_exp_f32(0.5_f32 * a);
        (0.5_f32 * t) * t
    } else {
        f32::INFINITY
    }
}

/// Fast scalar `tanh(x)` for `f32`: Padé [5/4] rational on `|x| < 0.5` (`< 1e-10` error, zero
/// cancellation), `1 - 2 / (e^(2|x|) + 1)` on `[0.5, 9.02)` (monotonic up to saturation), and
/// exact `±1.0` for `|x| >= 9.02` (including `±inf`; `NaN` propagated, #1324).
#[inline(always)]
pub(crate) fn fast_tanh_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    let a = x.abs();
    let r = if a < 0.5_f32 {
        let u = a * a;
        let num = (u + 105.0_f32) * u + 945.0_f32;
        let den = (15.0_f32 * u + 420.0_f32) * u + 945.0_f32;
        a * (num / den)
    } else if a < 9.02_f32 {
        let e2 = fast_exp_f32(2.0_f32 * a);
        1.0_f32 - 2.0_f32 / (e2 + 1.0_f32)
    } else {
        1.0_f32
    };
    r.copysign(x)
}

/// Internal 4-wide `wasm32` `simd128` `exp(x)` for finite lanes in the normal-output range
/// (`x ∈ [-87.3, 88.0]`, so `round(x * log2(e)) ∈ [-126, 127]` and `2^k` is a normal `f32`).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
unsafe fn fast_exp_f32x4(x: core::arch::wasm32::v128) -> core::arch::wasm32::v128 {
    use core::arch::wasm32::*;
    let v_one = f32x4_splat(1.0);
    let v_log2_e = f32x4_splat(core::f32::consts::LOG2_E);
    let v_ln2_hi = f32x4_splat(0.693_145_75);
    let v_ln2_lo = f32x4_splat(1.428_606_8e-6);
    let v_bias = i32x4_splat(127);
    let c2 = f32x4_splat(0.5);
    let c3 = f32x4_splat(1.0 / 6.0);
    let c4 = f32x4_splat(1.0 / 24.0);
    let c5 = f32x4_splat(1.0 / 120.0);
    let c6 = f32x4_splat(1.0 / 720.0);

    let kf = f32x4_nearest(f32x4_mul(x, v_log2_e));
    let r = f32x4_sub(f32x4_sub(x, f32x4_mul(kf, v_ln2_hi)), f32x4_mul(kf, v_ln2_lo));
    let p = f32x4_add(f32x4_mul(c6, r), c5);
    let p = f32x4_add(f32x4_mul(p, r), c4);
    let p = f32x4_add(f32x4_mul(p, r), c3);
    let p = f32x4_add(f32x4_mul(p, r), c2);
    let p = f32x4_add(f32x4_mul(p, r), v_one);
    let p = f32x4_add(f32x4_mul(p, r), v_one);
    let ki = i32x4_trunc_sat_f32x4(kf);
    let pow2k = i32x4_shl(i32x4_add(ki, v_bias), 23);
    f32x4_mul(p, pow2k)
}

/// 4-wide `wasm32` `simd128` vectorized `tan(x)` via Cody-Waite `pi/2` range reduction and
/// minimax `sin(r)` / `cos(r)` on `[-pi/4, pi/4]` (scalar `fast_tan_f32` fallback for non-finite
/// or `|x| > 6400`, #1324).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn eval_tan_row_wasm(s: &mut [f32]) {
    use core::arch::wasm32::*;
    let v_two_over_pi = f32x4_splat(core::f32::consts::FRAC_2_PI);
    let v_pio2_hi = f32x4_splat(f32::from_bits(0x3fc9_0000));
    let v_pio2_mid = f32x4_splat(f32::from_bits(0x39fd_a000));
    let v_pio2_lo = f32x4_splat(f32::from_bits(0x33a2_2168));
    let v_max_x = f32x4_splat(6_400.0_f32);
    let v_pole_eps = f32x4_splat(1e-4_f32);
    let v_zero = f32x4_splat(0.0);
    let v_one = f32x4_splat(1.0);
    let v_i1 = i32x4_splat(1);
    let v_i0 = i32x4_splat(0);
    let s3 = f32x4_splat(-1.666_666_6e-1_f32);
    let s5 = f32x4_splat(8.333_319_e-3_f32);
    let s7 = f32x4_splat(-1.983_933_5e-4_f32);
    let c2 = f32x4_splat(-0.5_f32);
    let c4 = f32x4_splat(4.166_664_6e-2_f32);
    let c6 = f32x4_splat(-1.388_731_6e-3_f32);
    let c8 = f32x4_splat(2.443_315_7e-5_f32);

    let len = s.len();
    let ptr = s.as_mut_ptr();
    let mut i = 0usize;
    while i + 4 <= len {
        unsafe {
            let x = v128_load(ptr.add(i) as *const v128);
            let bad = v128_or(f32x4_ne(x, x), f32x4_gt(f32x4_abs(x), v_max_x));
            if v128_any_true(bad) {
                for v in &mut s[i..i + 4] {
                    *v = fast_tan_f32(*v);
                }
                i += 4;
                continue;
            }
            let kf = f32x4_nearest(f32x4_mul(x, v_two_over_pi));
            let r = f32x4_sub(x, f32x4_mul(kf, v_pio2_hi));
            let r = f32x4_sub(r, f32x4_mul(kf, v_pio2_mid));
            let r = f32x4_sub(r, f32x4_mul(kf, v_pio2_lo));
            let near_axis = v128_and(f32x4_ne(kf, v_zero), f32x4_lt(f32x4_abs(r), v_pole_eps));
            if v128_any_true(near_axis) {
                for v in &mut s[i..i + 4] {
                    *v = fast_tan_f32(*v);
                }
                i += 4;
                continue;
            }
            let r2 = f32x4_mul(r, r);

            let sp = f32x4_add(f32x4_mul(s7, r2), s5);
            let sp = f32x4_add(f32x4_mul(sp, r2), s3);
            let sin_r = f32x4_add(r, f32x4_mul(r, f32x4_mul(r2, sp)));

            let cp = f32x4_add(f32x4_mul(c8, r2), c6);
            let cp = f32x4_add(f32x4_mul(cp, r2), c4);
            let cp = f32x4_add(f32x4_mul(cp, r2), c2);
            let cos_r = f32x4_add(v_one, f32x4_mul(r2, cp));

            let q = i32x4_trunc_sat_f32x4(kf);
            let odd = i32x4_ne(v128_and(q, v_i1), v_i0);
            let num = v128_bitselect(f32x4_neg(cos_r), sin_r, odd);
            let den = v128_bitselect(sin_r, cos_r, odd);
            let res = v128_bitselect(x, f32x4_div(num, den), f32x4_eq(x, v_zero));
            v128_store(ptr.add(i) as *mut v128, res);
        }
        i += 4;
    }
    while i < len {
        s[i] = fast_tan_f32(s[i]);
        i += 1;
    }
}

/// 4-wide `wasm32` `simd128` vectorized `asin(x)` (branchless, domain-safe, #1324).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn eval_asin_row_wasm(s: &mut [f32]) {
    use core::arch::wasm32::*;
    let v_half = f32x4_splat(0.5);
    let v_one = f32x4_splat(1.0);
    let v_two = f32x4_splat(2.0);
    let v_pio2 = f32x4_splat(core::f32::consts::FRAC_PI_2);
    let v_nan = f32x4_splat(f32::NAN);
    let v_sign_bit = i32x4_splat(i32::MIN);
    let p4 = f32x4_splat(4.216_32e-2_f32);
    let p3 = f32x4_splat(2.418_131e-2_f32);
    let p2 = f32x4_splat(4.547_002_6e-2_f32);
    let p1 = f32x4_splat(7.495_300_3e-2_f32);
    let p0 = f32x4_splat(1.666_675_2e-1_f32);

    let len = s.len();
    let ptr = s.as_mut_ptr();
    let mut i = 0usize;
    while i + 4 <= len {
        unsafe {
            let x = v128_load(ptr.add(i) as *const v128);
            let a = f32x4_abs(x);
            let valid = f32x4_le(a, v_one);
            let hi = f32x4_gt(a, v_half);
            let z_lo = f32x4_mul(a, a);
            let z_hi = f32x4_mul(v_half, f32x4_sub(v_one, a));
            let z = v128_bitselect(z_hi, z_lo, hi);
            let s_val = v128_bitselect(f32x4_sqrt(z_hi), a, hi);
            let p = f32x4_add(f32x4_mul(p4, z), p3);
            let p = f32x4_add(f32x4_mul(p, z), p2);
            let p = f32x4_add(f32x4_mul(p, z), p1);
            let p = f32x4_add(f32x4_mul(p, z), p0);
            let y = f32x4_add(s_val, f32x4_mul(f32x4_mul(s_val, z), p));
            let r_hi = f32x4_sub(v_pio2, f32x4_mul(v_two, y));
            let r = v128_bitselect(r_hi, y, hi);
            let signed = v128_or(r, v128_and(x, v_sign_bit));
            let res = v128_bitselect(signed, v_nan, valid);
            v128_store(ptr.add(i) as *mut v128, res);
        }
        i += 4;
    }
    while i < len {
        s[i] = fast_asin_f32(s[i]);
        i += 1;
    }
}

/// 4-wide `wasm32` `simd128` vectorized `acos(x)` (branchless, domain-safe, #1324).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn eval_acos_row_wasm(s: &mut [f32]) {
    use core::arch::wasm32::*;
    let v_zero = f32x4_splat(0.0);
    let v_half = f32x4_splat(0.5);
    let v_one = f32x4_splat(1.0);
    let v_two = f32x4_splat(2.0);
    let v_pi = f32x4_splat(core::f32::consts::PI);
    let v_pio2 = f32x4_splat(core::f32::consts::FRAC_PI_2);
    let v_nan = f32x4_splat(f32::NAN);
    let v_sign_bit = i32x4_splat(i32::MIN);
    let p4 = f32x4_splat(4.216_32e-2_f32);
    let p3 = f32x4_splat(2.418_131e-2_f32);
    let p2 = f32x4_splat(4.547_002_6e-2_f32);
    let p1 = f32x4_splat(7.495_300_3e-2_f32);
    let p0 = f32x4_splat(1.666_675_2e-1_f32);

    let len = s.len();
    let ptr = s.as_mut_ptr();
    let mut i = 0usize;
    while i + 4 <= len {
        unsafe {
            let x = v128_load(ptr.add(i) as *const v128);
            let a = f32x4_abs(x);
            let valid = f32x4_le(a, v_one);
            let hi = f32x4_gt(a, v_half);
            let z_lo = f32x4_mul(a, a);
            let z_hi = f32x4_mul(v_half, f32x4_sub(v_one, a));
            let z = v128_bitselect(z_hi, z_lo, hi);
            let s_val = v128_bitselect(f32x4_sqrt(z_hi), a, hi);
            let p = f32x4_add(f32x4_mul(p4, z), p3);
            let p = f32x4_add(f32x4_mul(p, z), p2);
            let p = f32x4_add(f32x4_mul(p, z), p1);
            let p = f32x4_add(f32x4_mul(p, z), p0);
            let y = f32x4_add(s_val, f32x4_mul(f32x4_mul(s_val, z), p));

            let r_lo = f32x4_sub(v_pio2, v128_or(y, v128_and(x, v_sign_bit)));
            let y2 = f32x4_mul(v_two, y);
            let r_hi = v128_bitselect(f32x4_sub(v_pi, y2), y2, f32x4_lt(x, v_zero));
            let r = v128_bitselect(r_hi, r_lo, hi);
            let res = v128_bitselect(r, v_nan, valid);
            v128_store(ptr.add(i) as *mut v128, res);
        }
        i += 4;
    }
    while i < len {
        s[i] = fast_acos_f32(s[i]);
        i += 1;
    }
}

/// 4-wide `wasm32` `simd128` vectorized `atan(x)` using A&S 4.4.49 minimax polynomial on `[0, 1]`
/// (branchless; handles `±0.0`, `±inf`, and `NaN` in SIMD, #1324).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn eval_atan_row_wasm(s: &mut [f32]) {
    use core::arch::wasm32::*;
    let v_one = f32x4_splat(1.0);
    let v_pio2 = f32x4_splat(core::f32::consts::FRAC_PI_2);
    let v_sign_bit = i32x4_splat(i32::MIN);
    let a17 = f32x4_splat(0.002_866_225_7_f32);
    let a15 = f32x4_splat(-0.016_165_737_f32);
    let a13 = f32x4_splat(0.042_909_614_f32);
    let a11 = f32x4_splat(-0.075_289_64_f32);
    let a9 = f32x4_splat(0.106_562_64_f32);
    let a7 = f32x4_splat(-0.142_089_f32);
    let a5 = f32x4_splat(0.199_935_5_f32);
    let a3 = f32x4_splat(-0.333_331_46_f32);

    let len = s.len();
    let ptr = s.as_mut_ptr();
    let mut i = 0usize;
    while i + 4 <= len {
        unsafe {
            let x = v128_load(ptr.add(i) as *const v128);
            let ax = f32x4_abs(x);
            let gt1 = f32x4_gt(ax, v_one);
            let z = v128_bitselect(f32x4_div(v_one, ax), ax, gt1);
            let z2 = f32x4_mul(z, z);
            let p = f32x4_add(f32x4_mul(a17, z2), a15);
            let p = f32x4_add(f32x4_mul(p, z2), a13);
            let p = f32x4_add(f32x4_mul(p, z2), a11);
            let p = f32x4_add(f32x4_mul(p, z2), a9);
            let p = f32x4_add(f32x4_mul(p, z2), a7);
            let p = f32x4_add(f32x4_mul(p, z2), a5);
            let p = f32x4_add(f32x4_mul(p, z2), a3);
            let p = f32x4_add(f32x4_mul(p, z2), v_one);
            let r = f32x4_mul(z, p);
            let r = v128_bitselect(f32x4_sub(v_pio2, r), r, gt1);
            let res = v128_or(r, v128_and(x, v_sign_bit));
            v128_store(ptr.add(i) as *mut v128, res);
        }
        i += 4;
    }
    while i < len {
        s[i] = fast_atan_f32(s[i]);
        i += 1;
    }
}

/// 4-wide `wasm32` `simd128` vectorized `sinh(x)` (scalar `fast_sinh_f32` fallback for `|x| > 88`
/// or `NaN`, #1324).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn eval_sinh_row_wasm(s: &mut [f32]) {
    use core::arch::wasm32::*;
    let v_half = f32x4_splat(0.5);
    let v_one = f32x4_splat(1.0);
    let v_max_x = f32x4_splat(88.0);
    let v_sign_bit = i32x4_splat(i32::MIN);
    let c3 = f32x4_splat(1.0 / 6.0_f32);
    let c5 = f32x4_splat(1.0 / 120.0_f32);
    let c7 = f32x4_splat(1.0 / 5_040.0_f32);
    let c9 = f32x4_splat(1.0 / 362_880.0_f32);

    let len = s.len();
    let ptr = s.as_mut_ptr();
    let mut i = 0usize;
    while i + 4 <= len {
        unsafe {
            let x = v128_load(ptr.add(i) as *const v128);
            let a = f32x4_abs(x);
            let bad = v128_or(f32x4_ne(x, x), f32x4_gt(a, v_max_x));
            if v128_any_true(bad) {
                for v in &mut s[i..i + 4] {
                    *v = fast_sinh_f32(*v);
                }
                i += 4;
                continue;
            }
            let x2 = f32x4_mul(a, a);
            let p = f32x4_add(f32x4_mul(c9, x2), c7);
            let p = f32x4_add(f32x4_mul(p, x2), c5);
            let p = f32x4_add(f32x4_mul(p, x2), c3);
            let r_small = f32x4_add(a, f32x4_mul(a, f32x4_mul(x2, p)));

            let e = fast_exp_f32x4(a);
            let r_large = f32x4_mul(v_half, f32x4_sub(e, f32x4_div(v_one, e)));
            let r = v128_bitselect(r_small, r_large, f32x4_lt(a, v_one));
            let res = v128_or(r, v128_and(x, v_sign_bit));
            v128_store(ptr.add(i) as *mut v128, res);
        }
        i += 4;
    }
    while i < len {
        s[i] = fast_sinh_f32(s[i]);
        i += 1;
    }
}

/// 4-wide `wasm32` `simd128` vectorized `cosh(x)` (scalar `fast_cosh_f32` fallback for `|x| > 88`
/// or `NaN`, #1324).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn eval_cosh_row_wasm(s: &mut [f32]) {
    use core::arch::wasm32::*;
    let v_half = f32x4_splat(0.5);
    let v_one = f32x4_splat(1.0);
    let v_max_x = f32x4_splat(88.0);

    let len = s.len();
    let ptr = s.as_mut_ptr();
    let mut i = 0usize;
    while i + 4 <= len {
        unsafe {
            let x = v128_load(ptr.add(i) as *const v128);
            let a = f32x4_abs(x);
            let bad = v128_or(f32x4_ne(x, x), f32x4_gt(a, v_max_x));
            if v128_any_true(bad) {
                for v in &mut s[i..i + 4] {
                    *v = fast_cosh_f32(*v);
                }
                i += 4;
                continue;
            }
            let e = fast_exp_f32x4(a);
            let res = f32x4_mul(v_half, f32x4_add(e, f32x4_div(v_one, e)));
            v128_store(ptr.add(i) as *mut v128, res);
        }
        i += 4;
    }
    while i < len {
        s[i] = fast_cosh_f32(s[i]);
        i += 1;
    }
}

/// 4-wide `wasm32` `simd128` vectorized `tanh(x)` (100% branchless; Padé [5/4] for `|x| < 0.5`,
/// `1 - 2 / (e^(2|x|) + 1)` on `[0.5, 9.02)`, exact `±1.0` beyond, `NaN` propagated, #1324).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn eval_tanh_row_wasm(s: &mut [f32]) {
    use core::arch::wasm32::*;
    let v_half = f32x4_splat(0.5);
    let v_one = f32x4_splat(1.0);
    let v_two = f32x4_splat(2.0);
    let v_sat = f32x4_splat(9.02);
    let v_nan = f32x4_splat(f32::NAN);
    let v_sign_bit = i32x4_splat(i32::MIN);
    let v_15 = f32x4_splat(15.0);
    let v_105 = f32x4_splat(105.0);
    let v_420 = f32x4_splat(420.0);
    let v_945 = f32x4_splat(945.0);

    let len = s.len();
    let ptr = s.as_mut_ptr();
    let mut i = 0usize;
    while i + 4 <= len {
        unsafe {
            let x = v128_load(ptr.add(i) as *const v128);
            let a = f32x4_abs(x);
            let is_nan = f32x4_ne(x, x);
            let is_sat = f32x4_ge(a, v_sat);
            let is_small = f32x4_lt(a, v_half);

            let u = f32x4_mul(a, a);
            let num = f32x4_add(f32x4_mul(f32x4_add(u, v_105), u), v_945);
            let den = f32x4_add(f32x4_mul(f32x4_add(f32x4_mul(v_15, u), v_420), u), v_945);
            let r_small = f32x4_mul(a, f32x4_div(num, den));

            let a_clamped = f32x4_pmin(a, v_sat);
            let e2 = fast_exp_f32x4(f32x4_mul(v_two, a_clamped));
            let r_mid = f32x4_sub(v_one, f32x4_div(v_two, f32x4_add(e2, v_one)));

            let r = v128_bitselect(r_small, r_mid, is_small);
            let r = v128_bitselect(v_one, r, is_sat);
            let signed = v128_or(r, v128_and(x, v_sign_bit));
            let res = v128_bitselect(v_nan, signed, is_nan);
            v128_store(ptr.add(i) as *mut v128, res);
        }
        i += 4;
    }
    while i < len {
        s[i] = fast_tanh_f32(s[i]);
        i += 1;
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Op {
    PushConst(f32),
    LoadBand(u8),
    /// Load precomputed output pixel from spatial stage `stage_idx` (`stages[stage_idx]`).
    LoadStage(u8),
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    /// `% c` by a constant positive power of two `c`, the floored remainder worked as
    /// `a - c * floor(a / c)`: exact for such `c`, and free of a `fmod` call per pixel. Only
    /// `c` is held, not its reciprocal too, so that an op stays eight bytes (see the test):
    /// `a / c` and `a * (1 / c)` are the same number when `c` is a power of two.
    ModPow2(f32),
    Pow,
    BitAnd,
    BitOr,
    BitNot,
    BitXor,
    BitNotInt,
    Shl,
    Shr,
    Bit,
    In(u8),
    Neg,
    Log10,
    Ln,
    Log2,
    Log1p,
    Db,
    Exp,
    Expm1,
    Sqrt,
    Abs,
    Sign,
    Sin,
    Cos,
    Tan,
    Arcsin,
    Arccos,
    Arctan,
    Arctan2,
    Sinh,
    Cosh,
    Tanh,
    Min,
    Max,
    Clip,
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
    Where,
    Ceil,
    Floor,
    Round,
    Trunc,
    IsFinite,
    IsNan,
    IsInf,
    Median(u8),
    Std(u8),
    Var(u8),
}

macro_rules! gpu_wire_ops_with_pilots {
    (
        [ $( $variant:ident $( ( $($pat:tt)* ) )? => $id:expr ),* $(,)? ]
        $($p_variant:ident $(as $p_call:ident)?: $p_name:literal, [$($p_alias:literal),*], $p_arity:ident, $p_result_kind:ident, $p_point_plain:literal,
            $p_point_kind:ident($($p_point_arg:tt)*), $p_vm_scalar:path, $p_vm_row_kind:ident($($p_vm_row_arg:tt)*), $p_wire:literal, $p_wgsl_fn:literal, cases $p_cases:tt;)*
    ) => {
        const GPU_WIRE_OPCODE_COUNT: usize =
            0usize $( + { let _ = $id; 1usize } )* $( + { let _ = $p_wire; 1usize } )*;

        const GPU_WIRE_OPCODES_SORTED: [(&str, u32); GPU_WIRE_OPCODE_COUNT] = {
            let unsorted: [(&str, u32); GPU_WIRE_OPCODE_COUNT] = [
                $( (stringify!($variant), $id), )*
                $( (stringify!($p_variant), $p_wire), )*
            ];
            let mut out: [(&str, u32); GPU_WIRE_OPCODE_COUNT] = [("", 0); GPU_WIRE_OPCODE_COUNT];
            let mut seen: [bool; GPU_WIRE_OPCODE_COUNT] = [false; GPU_WIRE_OPCODE_COUNT];
            let mut i = 0;
            while i < GPU_WIRE_OPCODE_COUNT {
                let (name, id) = unsorted[i];
                let slot = id as usize;
                assert!(slot < GPU_WIRE_OPCODE_COUNT, "GPU wire opcode out of dense range");
                assert!(!seen[slot], "duplicate GPU wire opcode");
                seen[slot] = true;
                out[slot] = (name, id);
                i += 1;
            }
            let mut j = 0;
            while j < GPU_WIRE_OPCODE_COUNT {
                assert!(seen[j], "gap in dense GPU wire opcode table");
                j += 1;
            }
            out
        };

        impl Op {
            /// Single authoritative wire opcode number shared with GPU WGSL expression evaluators.
            ///
            /// Returns `None` only for CPU-only ops (`IsFinite`, `IsNan`, `IsInf`, `Median`,
            /// `Std`, `Var`, `LoadStage`). Every other [`Op`] has a dense, stable wire opcode in `0..=52`.
            pub const fn wire_opcode(self) -> Option<u32> {
                Some(match self {
                    $( Self::$variant $( ( $($pat)* ) )? => $id, )*
                    $( Self::$p_variant => $p_wire, )*
                    Self::IsFinite
                    | Self::IsNan
                    | Self::IsInf
                    | Self::Median(_)
                    | Self::Std(_)
                    | Self::Var(_)
                    | Self::LoadStage(_) => return None,
                })
            }

            /// True when this opcode is supported by the GPU WGSL expression evaluator.
            pub const fn gpu_supported(self) -> bool {
                self.wire_opcode().is_some()
            }

            /// Exhaustive list of `(name, wire_opcode)` pairs for every GPU-supported opcode,
            /// in ascending wire-ID order and verified against `common_expr_vm.wgsl` by unit tests.
            pub const GPU_WIRE_OPCODES: &[(&str, u32)] = &GPU_WIRE_OPCODES_SORTED;
        }
    };
}

macro_rules! gpu_wire_ops {
    ($( $variant:ident $( ( $($pat:tt)* ) )? => $id:expr ),* $(,)?) => {
        crate::expr_ops::with_pilot_expr_ops!(
            gpu_wire_ops_with_pilots,
            $( $variant $( ( $($pat)* ) )? => $id, )*
        );
    };
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn eval_log2_row_wasm(s: &mut [f32]) {
    eval_log_row_wasm(s, 1.0);
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn eval_ln_row_wasm(s: &mut [f32]) {
    eval_log_row_wasm(s, core::f32::consts::LN_2);
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn eval_log10_row_wasm(s: &mut [f32]) {
    eval_log_row_wasm(s, core::f32::consts::LOG10_2);
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn eval_sin_row_wasm(s: &mut [f32]) {
    eval_sin_cos_row_wasm(s, false);
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn eval_cos_row_wasm(s: &mut [f32]) {
    eval_sin_cos_row_wasm(s, true);
}

gpu_wire_ops! {
    PushConst(_) => 0,
    LoadBand(_) => 1,
    Add => 2,
    Sub => 3,
    Mul => 4,
    Div => 5,
    Pow => 6,
    Neg => 7,
    Clip => 20,
    Lt => 21,
    Le => 22,
    Gt => 23,
    Ge => 24,
    Eq => 25,
    Ne => 26,
    Where => 27,
    Mod => 31,
    ModPow2(_) => 32,
    BitNot => 35,
    In(_) => 52,
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline(always)]
fn eval_arctan2_row_scalar_f32(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() { f32::NAN } else { fast_atan2_f32(a, b) }
}

macro_rules! pilot_row_arm_body {
    (Unary, Elementwise($func:path), $stack:ident, $sp:ident, $n:ident) => {{
        let s = &mut $stack[$sp - 1];
        for i in 0..$n {
            s[i] = $func(s[i]);
        }
    }};
    (Binary, Elementwise($func:path), $stack:ident, $sp:ident, $n:ident) => {{
        $sp -= 1;
        let (lo, hi) = $stack.split_at_mut($sp);
        let lhs = &mut lo[$sp - 1];
        let rhs = &hi[0];
        for i in 0..$n {
            lhs[i] = $func(lhs[i], rhs[i]);
        }
    }};
    (
        Unary,
        Specialized(wasm_simd = $wasm_fn:ident, fallback = $fallback_fn:path $(,)?),
        $stack:ident,
        $sp:ident,
        $n:ident
    ) => {{
        let s = &mut $stack[$sp - 1];
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        $wasm_fn(s);
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        for i in 0..$n {
            s[i] = $fallback_fn(s[i]);
        }
    }};
    (
        Binary,
        Specialized(wasm_simd = $wasm_fn:ident, fallback = $fallback_fn:path $(,)?),
        $stack:ident,
        $sp:ident,
        $n:ident
    ) => {{
        $sp -= 1;
        let (lo, hi) = $stack.split_at_mut($sp);
        let lhs = &mut lo[$sp - 1];
        let rhs = &hi[0];
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        $wasm_fn(lhs, rhs);
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        for i in 0..$n {
            lhs[i] = $fallback_fn(lhs[i], rhs[i]);
        }
    }};
}

macro_rules! dispatch_vm_row_inner {
    (
        [ $op:expr, $stack:ident, $sp:ident, $n:ident, { $($rest:tt)* } ]
        $($variant:ident $(as $call:ident)?: $name:literal, [$($alias:literal),*], $arity:ident, $result_kind:ident, $point_plain:literal,
            $point_kind:ident($($point_arg:tt)*), $vm_scalar:path, $vm_row_kind:ident($($vm_row_arg:tt)*), $wire:literal, $wgsl_fn:literal, cases $cases:tt;)*
    ) => {
        match $op {
            $(
                Op::$variant => pilot_row_arm_body!(
                    $arity,
                    $vm_row_kind($($vm_row_arg)*),
                    $stack,
                    $sp,
                    $n
                ),
            )*
            $($rest)*
        }
    };
}

macro_rules! dispatch_vm_row {
    ($op:expr, $stack:ident, $sp:ident, $n:ident, { $($rest:tt)* }) => {
        crate::expr_ops::with_pilot_expr_ops!(
            dispatch_vm_row_inner,
            $op, $stack, $sp, $n, { $($rest)* }
        )
    };
}

macro_rules! define_pilot_vm_lowering {
    (
        $($variant:ident $(as $call:ident)?: $name:literal, [$($alias:literal),*], $arity:ident, $result_kind:ident, $point_plain:literal,
            $point_kind:ident($($point_arg:tt)*), $vm_scalar:path, $vm_row_kind:ident($($vm_row_arg:tt)*), $wire:literal, $wgsl_fn:literal, cases $cases:tt;)*
    ) => {
        /// Map a resolved pointwise `TileF32` function call to its VM [`Op`].
        /// Returns `None` for spatial neighborhood operators and `PointF64`-only calls.
        pub const fn pointwise_op(call: ResolvedCall) -> Option<Op> {
            Some(match call {
                ResolvedCall::IsFinite => Op::IsFinite,
                ResolvedCall::IsNan => Op::IsNan,
                ResolvedCall::IsInf => Op::IsInf,
                ResolvedCall::Clip => Op::Clip,
                ResolvedCall::Where => Op::Where,
                ResolvedCall::In(n) => Op::In(n),
                ResolvedCall::Median(n) => Op::Median(n),
                ResolvedCall::Std(n) => Op::Std(n),
                ResolvedCall::Var(n) => Op::Var(n),
                ResolvedCall::FocalMax
                | ResolvedCall::FocalMin
                | ResolvedCall::FocalMean
                | ResolvedCall::FocalStd
                | ResolvedCall::Dx
                | ResolvedCall::Dy
                | ResolvedCall::Grad
                | ResolvedCall::Fmod
                | ResolvedCall::Arcsinh
                | ResolvedCall::Arccosh
                | ResolvedCall::Arctanh
                | ResolvedCall::Real
                | ResolvedCall::OnesLike => return None,
                $( crate::expr_ast::resolved_call!($variant $(as $call)?) => Op::$variant, )*
            })
        }

        const fn pilot_stack_pop_delta(op: Op) -> Option<usize> {
            match op {
                $( Op::$variant => Some(crate::expr_ops::pilot_arity_count!($arity) - 1), )*
                _ => None,
            }
        }
    };
}

crate::expr_ops::with_pilot_expr_ops!(define_pilot_vm_lowering);

/// One spatial neighborhood stage in a compiled [`ExprProgram`].
#[derive(Debug, Clone, PartialEq)]
pub struct ExprStage {
    pub op: SpatialOp,
    pub input_ops: Vec<Op>,
    pub input_max_depth: u8,
    pub radius: u8,
    pub out_halo: u8,
}

/// Compiled bytecode (point-wise or stage-planned spatial DAG) for any TiTiler-style band-math
/// expression (e.g. `(b1-b2)/(b1+b2)` or `where(focal_max(in(b2, 3, 8, 9), 4), nan, b1)`).
#[derive(Debug, Clone)]
pub struct ExprProgram {
    pub ops: Vec<Op>,
    /// Unique 1-based band indices referenced by the expression, in slot order `0..used_bands.len()`.
    pub used_bands: Vec<u16>,
    /// Peak VM stack depth computed at compile time (<= 32).
    pub max_depth: u8,
    /// Ordered spatial stages (topological order: dependencies before dependents). Empty for point-wise expressions.
    pub stages: Vec<ExprStage>,
    /// Total spatial halo radius required around the output domain (<= 32). `0` for point-wise expressions.
    pub halo_px: u8,
}

/// Maximum operand stack depth enforced by both CPU `expr_vm` and GPU `common_expr_vm.wgsl`.
pub const MAX_VM_STACK: usize = 32;
const MAX_STAGES: usize = 64;

fn compute_max_depth(ops: &[Op]) -> Result<u8, String> {
    let mut max_depth = 0usize;
    let mut depth = 0usize;
    for &op in ops {
        if let Some(pop_delta) = pilot_stack_pop_delta(op) {
            depth = depth.saturating_sub(pop_delta);
            continue;
        }
        match op {
            Op::PushConst(_) | Op::LoadBand(_) | Op::LoadStage(_) => {
                depth += 1;
                max_depth = max_depth.max(depth);
            }
            Op::Add
            | Op::Sub
            | Op::Mul
            | Op::Div
            | Op::Mod
            | Op::Pow
            | Op::BitOr
            | Op::BitXor
            | Op::Shl
            | Op::Shr
            | Op::Bit
            | Op::Lt
            | Op::Le
            | Op::Gt
            | Op::Ge
            | Op::Eq
            | Op::Ne => {
                depth = depth.saturating_sub(1);
            }
            Op::Clip | Op::Where => {
                depth = depth.saturating_sub(2);
            }
            Op::In(n) => {
                depth = depth.saturating_sub(n as usize);
            }
            Op::Median(n) | Op::Std(n) | Op::Var(n) => {
                depth = depth.saturating_sub((n as usize).saturating_sub(1));
            }
            _ => {}
        }
    }
    if max_depth > MAX_VM_STACK {
        return Err(format!(
            "expression nesting depth ({max_depth}) exceeds limit ({MAX_VM_STACK})"
        ));
    }
    Ok(max_depth as u8)
}

/// Maximum aggregate retained byte capacity for thread-local `STAGE_SCRATCH` across all stage
/// planes, `in_buf`, `row_stack`, and the outer `stage_planes` vector (8 MiB). Keeps typical
/// `256×256` and `512×512` multi-stage focal evaluations zero-allocation while releasing
/// oversized buffers from large focal requests on exit (`#1629`).
const MAX_STAGE_SCRATCH_BYTES: usize = 8 * 1024 * 1024;

struct StageEvalScratch {
    stage_planes: Vec<Vec<f32>>,
    in_buf: Vec<f32>,
    row_stack: Vec<[f32; 64]>,
    row_out: [f32; 64],
}

impl StageEvalScratch {
    fn new() -> Self {
        Self {
            stage_planes: Vec::new(),
            in_buf: Vec::new(),
            row_stack: Vec::new(),
            row_out: [0.0f32; 64],
        }
    }

    fn retained_bytes(&self) -> usize {
        let planes_bytes: usize = self
            .stage_planes
            .iter()
            .map(|p| p.capacity() * std::mem::size_of::<f32>())
            .sum();
        planes_bytes
            + self.stage_planes.capacity() * std::mem::size_of::<Vec<f32>>()
            + self.in_buf.capacity() * std::mem::size_of::<f32>()
            + self.row_stack.capacity() * std::mem::size_of::<[f32; 64]>()
    }

    fn trim_to_budget(&mut self) {
        if self.retained_bytes() > MAX_STAGE_SCRATCH_BYTES {
            self.stage_planes = Vec::new();
            self.in_buf = Vec::new();
            self.row_stack = Vec::new();
        }
    }
}

struct StageScratchGuard<'a>(std::cell::RefMut<'a, StageEvalScratch>);

impl Drop for StageScratchGuard<'_> {
    fn drop(&mut self) {
        self.0.trim_to_budget();
    }
}

thread_local! {
    static STAGE_SCRATCH: RefCell<StageEvalScratch> = RefCell::new(StageEvalScratch::new());
}

impl ExprProgram {
    /// Maximum allowed spatial halo radius (in pixels) for focal / gradient chains.
    pub const MAX_HALO_PX: usize = 32;

    /// Construct a point-wise (`halo_pixels() == 0`) program from prebuilt bytecode.
    pub fn from_pointwise_ops(ops: Vec<Op>, used_bands: Vec<u16>, max_depth: u8) -> Self {
        Self {
            ops,
            used_bands,
            max_depth,
            stages: Vec::new(),
            halo_px: 0,
        }
    }

    /// Spatial border halo (in pixels) required around the output domain (`0` for point-wise expressions).
    #[inline]
    pub fn halo_pixels(&self) -> usize {
        self.halo_px as usize
    }

    /// True if the root expression or any upstream spatial stage uses `Op::Where`.
    pub fn contains_where(&self) -> bool {
        self.ops.contains(&Op::Where)
            || self.stages.iter().any(|s| s.input_ops.contains(&Op::Where))
    }

    pub(crate) fn observes_nan(&self) -> bool {
        let is_nan_op = |op: &Op| matches!(op, Op::Where | Op::IsNan | Op::IsFinite | Op::IsInf);
        self.ops.iter().any(is_nan_op)
            || self.stages.iter().any(|s| s.input_ops.iter().any(is_nan_op))
    }

    /// Name of the first spatial operator in this program (used in `400` error diagnostics).
    pub fn first_spatial_op_name(&self) -> Option<&'static str> {
        self.stages.first().map(|s| s.op.name())
    }

    /// Total compiled opcode count across the root expression and all spatial stages.
    pub fn op_count(&self) -> usize {
        self.ops.len() + self.stages.iter().map(|s| s.input_ops.len()).sum::<usize>()
    }

    pub fn compile(input: &str) -> Result<Self, String> {
        Self::compile_with_limit(input, Self::MAX_OPS)
    }

    /// The ops an expression may compile to ([`Self::compile`]).
    pub const MAX_OPS: usize = 256;

    /// [`Self::compile`] with room for `max_ops` ops: for band math made of expressions that
    /// were each held to [`Self::MAX_OPS`] (an algorithm worked over an expression's
    /// outputs). A program longer than the GPU's takes is evaluated on the CPU.
    pub fn compile_with_limit(input: &str, max_ops: usize) -> Result<Self, String> {
        let max_ops = max_ops.max(Self::MAX_OPS);
        // Characters in proportion to the ops allowed: 4096 for an expression as written.
        let max_expr_chars = 16usize.saturating_mul(max_ops);
        if input.len() > max_expr_chars {
            return Err(format!(
                "expression length ({}) exceeds limit ({max_expr_chars})",
                input.len()
            ));
        }
        let ast = parse_expr(input, ExprDialect::TileF32.parse_options())?;
        let mut p = VmCompiler {
            ops: Vec::new(),
            used_bands: Vec::new(),
            stages: Vec::new(),
        };
        p.lower(&ast)?;
        let total_ops: usize =
            p.ops.len() + p.stages.iter().map(|s| s.input_ops.len()).sum::<usize>();
        if total_ops > max_ops {
            return Err(format!("expression has {total_ops} ops (max {max_ops})"));
        }
        if p.used_bands.len() > MAX_EXPR_BANDS {
            return Err(format!(
                "expression references {} distinct bands (max {MAX_EXPR_BANDS})",
                p.used_bands.len()
            ));
        }
        let max_depth = compute_max_depth(&p.ops)?;

        let mut total_halo = 0u16;
        for i in (0..p.stages.len()).rev() {
            let (dependencies, remaining) = p.stages.split_at_mut(i);
            let stage = &remaining[0];
            let in_halo = u16::from(stage.out_halo) + u16::from(stage.radius);
            if in_halo > Self::MAX_HALO_PX as u16 {
                return Err(format!(
                    "total spatial halo ({in_halo} px) exceeds maximum allowed ({} px)",
                    Self::MAX_HALO_PX
                ));
            }
            total_halo = total_halo.max(in_halo);
            for &op in &stage.input_ops {
                if let Op::LoadStage(dep) = op {
                    let dependency = &mut dependencies[dep as usize];
                    dependency.out_halo = dependency.out_halo.max(in_halo as u8);
                }
            }
        }

        Ok(Self {
            ops: p.ops,
            used_bands: p.used_bands,
            max_depth,
            stages: p.stages,
            halo_px: total_halo as u8,
        })
    }

    /// Evaluate the compiled program (point-wise or multi-stage focal DAG) over padded
    /// `full_w x full_h` band planes (`full_w = out_w + 2*halo`, `full_h = out_h + 2*halo`),
    /// writing the `out_w x out_h` interior result into `out`.
    pub fn eval_plane_with_halo(
        &self,
        band_planes: &[&[f32]],
        full_w: usize,
        full_h: usize,
        out: &mut [f32],
    ) {
        let total_halo = self.halo_pixels();
        assert!(
            full_w >= 2 * total_halo && full_h >= 2 * total_halo,
            "padded plane {full_w}x{full_h} smaller than 2*halo={}",
            2 * total_halo
        );
        let out_w = full_w - 2 * total_halo;
        let out_h = full_h - 2 * total_halo;
        if out_w == 0 || out_h == 0 {
            return;
        }
        assert!(out.len() >= out_w * out_h);
        for bp in band_planes {
            assert!(bp.len() >= full_w * full_h);
        }

        if self.stages.is_empty() {
            STAGE_SCRATCH.with(|cell| {
                let mut guard = StageScratchGuard(cell.borrow_mut());
                let sc = &mut *guard.0;
                eval_ops_rect(
                    &self.ops,
                    self.max_depth,
                    &EvalRectCtx {
                        band_planes,
                        full_w,
                        _full_h: full_h,
                        total_halo,
                        stage_planes: &[],
                        stages: &[],
                    },
                    EvalRectRegion {
                        rw: out_w,
                        rh: out_h,
                        req_halo: 0,
                    },
                    EvalRectScratch {
                        row_stack: &mut sc.row_stack,
                        row_out: &mut sc.row_out,
                    },
                    out,
                );
            });
            return;
        }

        STAGE_SCRATCH.with(|cell| {
            let mut guard = StageScratchGuard(cell.borrow_mut());
            let sc = &mut *guard.0;
            let n_stages = self.stages.len();
            if sc.stage_planes.len() < n_stages {
                sc.stage_planes.resize_with(n_stages, Vec::new);
            }
            let direct_root = self.ops.as_slice() == [Op::LoadStage((n_stages - 1) as u8)]
                && self.stages[n_stages - 1].out_halo == 0;
            for (i, stage) in self.stages.iter().enumerate() {
                let out_halo = stage.out_halo as usize;
                let radius = stage.radius as usize;
                let in_halo = out_halo + radius;
                let sw = out_w + 2 * out_halo;
                let sh = out_h + 2 * out_halo;
                let iw = out_w + 2 * in_halo;
                let ih = out_h + 2 * in_halo;

                let (prior, remaining) = sc.stage_planes.split_at_mut(i);
                let dest = if direct_root && i + 1 == n_stages {
                    &mut *out
                } else {
                    let plane = &mut remaining[0];
                    let len = sw * sh;
                    if plane.len() < len {
                        plane.resize(len, 0.0);
                    }
                    &mut plane[..len]
                };
                let input = if let [Op::LoadBand(slot)] = stage.input_ops.as_slice()
                    && in_halo == total_halo
                    && let Some(&band) = band_planes.get(*slot as usize)
                {
                    band
                } else if let [Op::LoadStage(dep)] = stage.input_ops.as_slice()
                    && (*dep as usize) < i
                    && self.stages[*dep as usize].out_halo as usize == in_halo
                {
                    &prior[*dep as usize][..iw * ih]
                } else {
                    let in_len = iw * ih;
                    if sc.in_buf.len() < in_len {
                        sc.in_buf.resize(in_len, 0.0);
                    }
                    eval_ops_rect(
                        &stage.input_ops,
                        stage.input_max_depth,
                        &EvalRectCtx {
                            band_planes,
                            full_w,
                            _full_h: full_h,
                            total_halo,
                            stage_planes: prior,
                            stages: &self.stages[..i],
                        },
                        EvalRectRegion {
                            rw: iw,
                            rh: ih,
                            req_halo: in_halo,
                        },
                        EvalRectScratch {
                            row_stack: &mut sc.row_stack,
                            row_out: &mut sc.row_out,
                        },
                        &mut sc.in_buf[..in_len],
                    );
                    &sc.in_buf[..in_len]
                };
                eval_spatial_op(stage.op, input, sw, sh, radius, dest);
            }

            if !direct_root {
                eval_ops_rect(
                    &self.ops,
                    self.max_depth,
                    &EvalRectCtx {
                        band_planes,
                        full_w,
                        _full_h: full_h,
                        total_halo,
                        stage_planes: &sc.stage_planes[..n_stages],
                        stages: &self.stages,
                    },
                    EvalRectRegion {
                        rw: out_w,
                        rh: out_h,
                        req_halo: 0,
                    },
                    EvalRectScratch {
                        row_stack: &mut sc.row_stack,
                        row_out: &mut sc.row_out,
                    },
                    out,
                );
            }
        });
    }

    /// Zero-alloc in-register stack VM evaluation for a single pixel's sampled band values.
    ///
    /// **Slot order**: `bands` is indexed by compact first-appearance slot order
    /// (`self.used_bands[slot]`), **not** by 1-based band number. For example, in
    /// `"(b2 - b1) / (b2 + b1)"`, `self.used_bands` is `[2, 1]`, so `bands[0]` is `b2`
    /// and `bands[1]` is `b1`.
    ///
    /// If you have a slice ordered by 1-based band number (`[b1, b2, b3, ...]`), call
    /// [`Self::eval_by_band`] instead.
    #[inline(always)]
    pub fn eval(&self, bands: &[f32]) -> f32 {
        eval_ops_scalar(
            &self.ops,
            |slot| bands.get(slot as usize).copied().unwrap_or(f32::NAN),
            |_| f32::NAN,
        )
    }

    /// Evaluate a wide raster pixel with operands in `used_bands` order.
    pub fn eval_f64(&self, bands: &[f64]) -> f64 {
        scalar64::eval_ops_scalar(
            &self.ops,
            |slot| bands.get(slot as usize).copied().unwrap_or(f64::NAN),
            |_| f64::NAN,
        )
    }

    /// Zero-alloc in-register stack VM evaluation for a single pixel, indexing
    /// `bands_1based` by **1-based band number** (`b1 -> bands_1based[0]`,
    /// `b2 -> bands_1based[1]`, …) rather than [`Self::used_bands`] first-appearance
    /// slot order.
    ///
    /// For example, `ExprProgram::compile("(b2-b1)/(b2+b1)")?.eval_by_band(&[10.0, 30.0])`
    /// evaluates `(30.0 - 10.0) / (30.0 + 10.0) == 0.5`. Missing or out-of-range bands
    /// evaluate to `NaN`.
    ///
    /// Compare with [`Self::eval`], which expects its slice in [`Self::used_bands`] slot
    /// order for zero-indirection inner-loop rendering.
    #[inline(always)]
    pub fn eval_by_band(&self, bands_1based: &[f32]) -> f32 {
        eval_ops_scalar(
            &self.ops,
            |slot| {
                self.used_bands
                    .get(slot as usize)
                    .and_then(|&band| band.checked_sub(1))
                    .and_then(|idx| bands_1based.get(idx as usize))
                    .copied()
                    .unwrap_or(f32::NAN)
            },
            |_| f32::NAN,
        )
    }

    /// Scanline-vectorized bytecode VM evaluation across `N` contiguous pixels (`[f32; N]`),
    /// reusing a caller-provided scratch stack buffer to avoid zeroing 8–32 KiB per scanline.
    pub fn eval_row_with_scratch<const N: usize>(
        &self,
        band_rows: &[[f32; N]],
        scratch: &mut Vec<[f32; N]>,
        out: &mut [f32; N],
    ) {
        let depth = self.max_depth as usize;
        if depth > MAX_VM_STACK || self.ops.is_empty() {
            let mut vals = [0.0f32; 16];
            let nb = band_rows.len().min(16);
            for px in 0..N {
                for b in 0..nb {
                    vals[b] = band_rows[b][px];
                }
                out[px] = self.eval(&vals[..nb]);
            }
            return;
        }
        let needed = depth.max(1);
        if scratch.len() < needed {
            scratch.resize(needed, [0.0f32; N]);
        }
        self.eval_row_with_slice(band_rows, &mut scratch[..needed], out);
    }

    /// Scanline-vectorized bytecode VM evaluation across `N` contiguous pixels (`[f32; N]`).
    /// Uses a compact 4-slot stack when `max_depth <= 4` (NDVI, NDWI, EVI, etc. — 4× less stack
    /// zeroing per scanline), 16 slots up to depth 16, and 32 slots up to `MAX_VM_STACK`.
    pub fn eval_row<const N: usize>(&self, band_rows: &[[f32; N]], out: &mut [f32; N]) {
        if (self.max_depth as usize) > MAX_VM_STACK || self.ops.is_empty() {
            let mut vals = [0.0f32; 16];
            let nb = band_rows.len().min(16);
            for px in 0..N {
                for b in 0..nb {
                    vals[b] = band_rows[b][px];
                }
                out[px] = self.eval(&vals[..nb]);
            }
            return;
        }
        if self.max_depth <= 4 {
            let mut stack = [[0.0f32; N]; 4];
            self.eval_row_with_slice(band_rows, &mut stack, out);
        } else if self.max_depth <= 16 {
            let mut stack = [[0.0f32; N]; 16];
            self.eval_row_with_slice(band_rows, &mut stack, out);
        } else {
            let mut stack = [[0.0f32; N]; MAX_VM_STACK];
            self.eval_row_with_slice(band_rows, &mut stack, out);
        }
    }

    #[inline(always)]
    fn eval_row_with_slice<const N: usize>(
        &self,
        band_rows: &[[f32; N]],
        stack: &mut [[f32; N]],
        out: &mut [f32; N],
    ) {
        #[cfg(target_arch = "wasm32")]
        if N == 64 {
            return eval_ops_chunk_64(&self.ops, RowSource::Array(band_rows), stack, out);
        }
        eval_ops_row_with_slice(&self.ops, RowSource::Array(band_rows), stack, out);
    }
}

enum RowSource<'a, const N: usize> {
    Array(&'a [[f32; N]]),
    Slices {
        bands: &'a [&'a [f32]],
        stages: &'a [&'a [f32]],
        x_off: usize,
    },
}

#[derive(Debug, Clone, Copy)]
struct EvalRectCtx<'a> {
    band_planes: &'a [&'a [f32]],
    full_w: usize,
    _full_h: usize,
    total_halo: usize,
    stage_planes: &'a [Vec<f32>],
    stages: &'a [ExprStage],
}

#[derive(Debug, Clone, Copy)]
struct EvalRectRegion {
    rw: usize,
    rh: usize,
    req_halo: usize,
}

#[derive(Debug)]
struct EvalRectScratch<'a> {
    row_stack: &'a mut Vec<[f32; 64]>,
    row_out: &'a mut [f32; 64],
}

fn eval_ops_rect(
    ops: &[Op],
    max_depth: u8,
    ctx: &EvalRectCtx<'_>,
    rect: EvalRectRegion,
    scratch: EvalRectScratch<'_>,
    out: &mut [f32],
) {
    let EvalRectCtx {
        band_planes,
        full_w,
        _full_h,
        total_halo,
        stage_planes,
        stages,
    } = *ctx;
    let EvalRectRegion { rw, rh, req_halo } = rect;
    let EvalRectScratch { row_stack, row_out } = scratch;
    let band_margin = total_halo - req_halo;
    let out_w = full_w - 2 * total_halo;
    let needed = (max_depth as usize).max(1);
    if row_stack.len() < needed {
        row_stack.resize(needed, [0.0f32; 64]);
    }
    let stack = &mut row_stack[..needed];
    let mut band_row_slices: Vec<&[f32]> = Vec::with_capacity(band_planes.len());
    let mut stage_row_slices: Vec<&[f32]> = Vec::with_capacity(stages.len());

    for y in 0..rh {
        band_row_slices.clear();
        let b_row_off = (y + band_margin) * full_w + band_margin;
        for bp in band_planes {
            band_row_slices.push(&bp[b_row_off..b_row_off + rw]);
        }
        stage_row_slices.clear();
        for (j, st) in stages.iter().enumerate() {
            let oh = st.out_halo as usize;
            if oh >= req_halo {
                let m = oh - req_halo;
                let sw = out_w + 2 * oh;
                let s_off = (y + m) * sw + m;
                stage_row_slices.push(&stage_planes[j][s_off..s_off + rw]);
            } else {
                stage_row_slices.push(&[]);
            }
        }

        let dst_row = &mut out[y * rw..(y + 1) * rw];
        let chunks = rw / 64;
        for c in 0..chunks {
            let x_off = c * 64;
            eval_ops_chunk_64::<64>(
                ops,
                RowSource::Slices {
                    bands: &band_row_slices,
                    stages: &stage_row_slices,
                    x_off,
                },
                stack,
                row_out,
            );
            dst_row[x_off..x_off + 64].copy_from_slice(row_out);
        }
        for x in (chunks * 64)..rw {
            dst_row[x] = eval_ops_scalar(
                ops,
                |slot| band_row_slices.get(slot as usize).map_or(f32::NAN, |r| r[x]),
                |idx| stage_row_slices.get(idx as usize).map_or(f32::NAN, |r| r[x]),
            );
        }
    }
}

#[inline(always)]
fn row_source_band<'a, const N: usize>(src: &'a RowSource<'_, N>, slot: u8) -> Option<&'a [f32]> {
    match src {
        RowSource::Array(band_rows) => band_rows.get(slot as usize).map(|r| r.as_slice()),
        RowSource::Slices { bands, x_off, .. } => bands
            .get(slot as usize)
            .and_then(|r| r.get(*x_off..*x_off + N)),
    }
}

// Share one interpreter between array and plane sources at width 64 on wasm.
#[cfg_attr(target_arch = "wasm32", inline(never))]
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn eval_ops_chunk_64<const N: usize>(
    ops: &[Op],
    src: RowSource<'_, N>,
    stack: &mut [[f32; N]],
    out: &mut [f32; N],
) {
    eval_ops_row_with_slice(ops, src, stack, out);
}

#[inline(always)]
fn eval_ops_row_with_slice<const N: usize>(
    ops: &[Op],
    src: RowSource<'_, N>,
    stack: &mut [[f32; N]],
    out: &mut [f32; N],
) {
    let mut sp = 0usize;
    let mut pc = 0usize;
    let len = ops.len();

    while pc < len {
        let op = ops[pc];
        // Peephole 1: LoadBand(s1), LoadBand(s2), {Add|Sub|Mul|Div} -> single pass, zero copies
        if let Op::LoadBand(s1) = op
            && pc + 2 < len
            && let Op::LoadBand(s2) = ops[pc + 1]
            && matches!(ops[pc + 2], Op::Add | Op::Sub | Op::Mul | Op::Div)
            && let (Some(r1), Some(r2)) = (row_source_band(&src, s1), row_source_band(&src, s2))
        {
            let dst = &mut stack[sp];
            match ops[pc + 2] {
                Op::Add => {
                    for i in 0..N {
                        dst[i] = r1[i] + r2[i];
                    }
                }
                Op::Sub => {
                    for i in 0..N {
                        dst[i] = r1[i] - r2[i];
                    }
                }
                Op::Mul => {
                    for i in 0..N {
                        dst[i] = r1[i] * r2[i];
                    }
                }
                Op::Div => {
                    for i in 0..N {
                        let d = r2[i];
                        dst[i] = if d.abs() < DIV_EPSILON { f32::NAN } else { r1[i] / d };
                    }
                }
                _ => unreachable!(),
            }
            sp += 1;
            pc += 3;
            continue;
        }
        // Peephole 2: LoadBand(s), {Add|Sub|Mul|Div} -> operate directly on stack[sp-1], zero copy
        if let Op::LoadBand(s) = op
            && pc + 1 < len
            && sp > 0
            && matches!(ops[pc + 1], Op::Add | Op::Sub | Op::Mul | Op::Div)
            && let Some(rhs) = row_source_band(&src, s)
        {
            let lhs = &mut stack[sp - 1];
            match ops[pc + 1] {
                Op::Add => {
                    for i in 0..N {
                        lhs[i] += rhs[i];
                    }
                }
                Op::Sub => {
                    for i in 0..N {
                        lhs[i] -= rhs[i];
                    }
                }
                Op::Mul => {
                    for i in 0..N {
                        lhs[i] *= rhs[i];
                    }
                }
                Op::Div => {
                    for i in 0..N {
                        let d = rhs[i];
                        lhs[i] = if d.abs() < DIV_EPSILON { f32::NAN } else { lhs[i] / d };
                    }
                }
                _ => unreachable!(),
            }
            pc += 2;
            continue;
        }
        // Peephole 3: PushConst(c), {Add|Sub|Mul|Div|Lt|Le|Gt|Ge|Eq|Ne} -> scalar op, zero fill
        if let Op::PushConst(c) = op
            && pc + 1 < len
            && sp > 0
            && matches!(
                ops[pc + 1],
                Op::Add
                    | Op::Sub
                    | Op::Mul
                    | Op::Div
                    | Op::Lt
                    | Op::Le
                    | Op::Gt
                    | Op::Ge
                    | Op::Eq
                    | Op::Ne
            )
        {
            let lhs = &mut stack[sp - 1];
            match ops[pc + 1] {
                Op::Add => {
                    for v in lhs.iter_mut() {
                        *v += c;
                    }
                }
                Op::Sub => {
                    for v in lhs.iter_mut() {
                        *v -= c;
                    }
                }
                Op::Mul => {
                    for v in lhs.iter_mut() {
                        *v *= c;
                    }
                }
                Op::Div => {
                    if c.abs() < DIV_EPSILON {
                        lhs.fill(f32::NAN);
                    } else {
                        for v in lhs.iter_mut() {
                            *v /= c;
                        }
                    }
                }
                Op::Lt => {
                    if c.is_nan() {
                        lhs.fill(f32::NAN);
                    } else {
                        for v in lhs.iter_mut() {
                            let a = *v;
                            let r = if a < c { 1.0f32 } else { 0.0f32 };
                            *v = if a.is_nan() { f32::NAN } else { r };
                        }
                    }
                }
                Op::Le => {
                    if c.is_nan() {
                        lhs.fill(f32::NAN);
                    } else {
                        for v in lhs.iter_mut() {
                            let a = *v;
                            let r = if a <= c { 1.0f32 } else { 0.0f32 };
                            *v = if a.is_nan() { f32::NAN } else { r };
                        }
                    }
                }
                Op::Gt => {
                    if c.is_nan() {
                        lhs.fill(f32::NAN);
                    } else {
                        for v in lhs.iter_mut() {
                            let a = *v;
                            let r = if a > c { 1.0f32 } else { 0.0f32 };
                            *v = if a.is_nan() { f32::NAN } else { r };
                        }
                    }
                }
                Op::Ge => {
                    if c.is_nan() {
                        lhs.fill(f32::NAN);
                    } else {
                        for v in lhs.iter_mut() {
                            let a = *v;
                            let r = if a >= c { 1.0f32 } else { 0.0f32 };
                            *v = if a.is_nan() { f32::NAN } else { r };
                        }
                    }
                }
                Op::Eq => {
                    if c.is_nan() {
                        lhs.fill(f32::NAN);
                    } else {
                        for v in lhs.iter_mut() {
                            let a = *v;
                            let r = if a == c { 1.0f32 } else { 0.0f32 };
                            *v = if a.is_nan() { f32::NAN } else { r };
                        }
                    }
                }
                Op::Ne => {
                    if c.is_nan() {
                        lhs.fill(f32::NAN);
                    } else {
                        for v in lhs.iter_mut() {
                            let a = *v;
                            let r = if a != c { 1.0f32 } else { 0.0f32 };
                            *v = if a.is_nan() { f32::NAN } else { r };
                        }
                    }
                }
                _ => unreachable!(),
            }
            pc += 2;
            continue;
        }
        pc += 1;
        dispatch_vm_row!(op, stack, sp, N, {
            Op::PushConst(c) => {
                stack[sp].fill(c);
                sp += 1;
            }
            Op::LoadBand(slot) => {
                match &src {
                    RowSource::Array(band_rows) => {
                        if let Some(row) = band_rows.get(slot as usize) {
                            stack[sp] = *row;
                        } else {
                            stack[sp].fill(f32::NAN);
                        }
                    }
                    RowSource::Slices { bands, x_off, .. } => {
                        if let Some(row) = bands.get(slot as usize) {
                            stack[sp].copy_from_slice(&row[*x_off..*x_off + N]);
                        } else {
                            stack[sp].fill(f32::NAN);
                        }
                    }
                }
                sp += 1;
            }
            Op::LoadStage(stage_idx) => {
                match &src {
                    RowSource::Array(_) => stack[sp].fill(f32::NAN),
                    RowSource::Slices { stages, x_off, .. } => {
                        if let Some(row) = stages.get(stage_idx as usize)
                            && row.len() >= *x_off + N
                        {
                            stack[sp].copy_from_slice(&row[*x_off..*x_off + N]);
                        } else {
                            stack[sp].fill(f32::NAN);
                        }
                    }
                }
                sp += 1;
            }
                Op::Add => {
                    sp -= 1;
                    let (lo, hi) = stack.split_at_mut(sp);
                    let lhs = &mut lo[sp - 1];
                    let rhs = &hi[0];
                    for i in 0..N {
                        lhs[i] += rhs[i];
                    }
                }
                Op::Sub => {
                    sp -= 1;
                    let (lo, hi) = stack.split_at_mut(sp);
                    let lhs = &mut lo[sp - 1];
                    let rhs = &hi[0];
                    for i in 0..N {
                        lhs[i] -= rhs[i];
                    }
                }
                Op::Mul => {
                    sp -= 1;
                    let (lo, hi) = stack.split_at_mut(sp);
                    let lhs = &mut lo[sp - 1];
                    let rhs = &hi[0];
                    for i in 0..N {
                        lhs[i] *= rhs[i];
                    }
                }
                Op::Div => {
                    sp -= 1;
                    let (lo, hi) = stack.split_at_mut(sp);
                    let lhs = &mut lo[sp - 1];
                    let rhs = &hi[0];
                    for i in 0..N {
                        let d = rhs[i];
                        lhs[i] = if d.abs() < DIV_EPSILON { f32::NAN } else { lhs[i] / d };
                    }
                }
                Op::ModPow2(c) => {
                    let s = &mut stack[sp - 1];
                    let r = c.recip();
                    for v in s.iter_mut() {
                        let a = *v;
                        *v = mod_pow2_finish(a, c, a * r);
                    }
                }
                Op::Mod => {
                    sp -= 1;
                    let (lo, hi) = stack.split_at_mut(sp);
                    let lhs = &mut lo[sp - 1];
                    let rhs = &hi[0];
                    for i in 0..N {
                        let a = lhs[i];
                        let b = rhs[i];
                        lhs[i] = if a.is_nan() || b.is_nan() || b.abs() < DIV_EPSILON {
                            f32::NAN
                        } else {
                            let r = a % b;
                            if r == 0.0 {
                                0.0_f32.copysign(b)
                            } else if (r < 0.0) != (b < 0.0) {
                                r + b
                            } else {
                                r
                            }
                        };
                    }
                }
                Op::Pow => {
                    sp -= 1;
                    let (lo, hi) = stack.split_at_mut(sp);
                    let lhs = &mut lo[sp - 1];
                    let rhs = &hi[0];
                    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                    eval_pow_row_wasm(lhs, rhs);
                    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
                    for i in 0..N {
                        lhs[i] = eval_pow_f32(lhs[i], rhs[i]);
                    }
                }
                Op::BitNot => {
                    let s = &mut stack[sp - 1];
                    for i in 0..N {
                        let x = s[i];
                        s[i] = if x.is_nan() {
                            f32::NAN
                        } else if x == 0.0 {
                            1.0
                        } else {
                            0.0
                        };
                    }
                }
                Op::In(n) => {
                    let k = n as usize;
                    let base = sp - (k + 1);
                    let (lo, hi) = stack.split_at_mut(base + 1);
                    let lhs = &mut lo[base];
                    for i in 0..N {
                        let x = lhs[i];
                        lhs[i] = if x.is_nan() {
                            f32::NAN
                        } else {
                            let mut matched = 0.0;
                            for j in 0..k {
                                if x == hi[j][i] {
                                    matched = 1.0;
                                    break;
                                }
                            }
                            matched
                        };
                    }
                    sp = base + 1;
                }
                Op::Neg => {
                    let s = &mut stack[sp - 1];
                    for i in 0..N {
                        s[i] = -s[i];
                    }
                }
                Op::Clip => {
                    let (lo_part, hi_part) = stack.split_at_mut(sp - 2);
                    let target = &mut lo_part[sp - 3];
                    let lo_v = &hi_part[0];
                    let hi_v = &hi_part[1];
                    for i in 0..N {
                        let x = target[i];
                        let a = lo_v[i];
                        let b = hi_v[i];
                        target[i] = if x.is_nan() || a.is_nan() || b.is_nan() {
                            f32::NAN
                        } else {
                            let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
                            x.clamp(lo, hi)
                        };
                    }
                    sp -= 2;
                }
                Op::Lt => {
                    sp -= 1;
                    let (lo, hi) = stack.split_at_mut(sp);
                    let lhs = &mut lo[sp - 1];
                    let rhs = &hi[0];
                    for i in 0..N {
                        let a = lhs[i];
                        let b = rhs[i];
                        let r = if a < b { 1.0f32 } else { 0.0f32 };
                        lhs[i] = if a.is_nan() | b.is_nan() { f32::NAN } else { r };
                    }
                }
                Op::Le => {
                    sp -= 1;
                    let (lo, hi) = stack.split_at_mut(sp);
                    let lhs = &mut lo[sp - 1];
                    let rhs = &hi[0];
                    for i in 0..N {
                        let a = lhs[i];
                        let b = rhs[i];
                        let r = if a <= b { 1.0f32 } else { 0.0f32 };
                        lhs[i] = if a.is_nan() | b.is_nan() { f32::NAN } else { r };
                    }
                }
                Op::Gt => {
                    sp -= 1;
                    let (lo, hi) = stack.split_at_mut(sp);
                    let lhs = &mut lo[sp - 1];
                    let rhs = &hi[0];
                    for i in 0..N {
                        let a = lhs[i];
                        let b = rhs[i];
                        let r = if a > b { 1.0f32 } else { 0.0f32 };
                        lhs[i] = if a.is_nan() | b.is_nan() { f32::NAN } else { r };
                    }
                }
                Op::Ge => {
                    sp -= 1;
                    let (lo, hi) = stack.split_at_mut(sp);
                    let lhs = &mut lo[sp - 1];
                    let rhs = &hi[0];
                    for i in 0..N {
                        let a = lhs[i];
                        let b = rhs[i];
                        let r = if a >= b { 1.0f32 } else { 0.0f32 };
                        lhs[i] = if a.is_nan() | b.is_nan() { f32::NAN } else { r };
                    }
                }
                Op::Eq => {
                    sp -= 1;
                    let (lo, hi) = stack.split_at_mut(sp);
                    let lhs = &mut lo[sp - 1];
                    let rhs = &hi[0];
                    for i in 0..N {
                        let a = lhs[i];
                        let b = rhs[i];
                        let r = if a == b { 1.0f32 } else { 0.0f32 };
                        lhs[i] = if a.is_nan() | b.is_nan() { f32::NAN } else { r };
                    }
                }
                Op::Ne => {
                    sp -= 1;
                    let (lo, hi) = stack.split_at_mut(sp);
                    let lhs = &mut lo[sp - 1];
                    let rhs = &hi[0];
                    for i in 0..N {
                        let a = lhs[i];
                        let b = rhs[i];
                        let r = if a != b { 1.0f32 } else { 0.0f32 };
                        lhs[i] = if a.is_nan() | b.is_nan() { f32::NAN } else { r };
                    }
                }
                Op::Where => {
                    let (lo_part, hi_part) = stack.split_at_mut(sp - 2);
                    let cond = &mut lo_part[sp - 3];
                    let a_v = &hi_part[0];
                    let b_v = &hi_part[1];
                    for i in 0..N {
                        let c = cond[i];
                        let v = if c != 0.0 { a_v[i] } else { b_v[i] };
                        cond[i] = if c.is_nan() { f32::NAN } else { v };
                    }
                    sp -= 2;
                }
                Op::IsFinite => {
                    let s = &mut stack[sp - 1];
                    for i in 0..N {
                        s[i] = if s[i].is_finite() { 1.0 } else { 0.0 };
                    }
                }
                Op::IsNan => {
                    let s = &mut stack[sp - 1];
                    for i in 0..N {
                        s[i] = if s[i].is_nan() { 1.0 } else { 0.0 };
                    }
                }
                Op::IsInf => {
                    let s = &mut stack[sp - 1];
                    for i in 0..N {
                        s[i] = if s[i].is_infinite() { 1.0 } else { 0.0 };
                    }
                }
                Op::Median(n) => {
                    let k = n as usize;
                    let base = sp - k;
                    let mut tmp = [0.0f32; MAX_EXPR_BANDS];
                    for i in 0..N {
                        let mut has_nan = false;
                        for j in 0..k {
                            let v = stack[base + j][i];
                            if v.is_nan() {
                                has_nan = true;
                                break;
                            }
                            tmp[j] = v;
                        }
                        stack[base][i] = if has_nan || k == 0 {
                            f32::NAN
                        } else {
                            let slice = &mut tmp[..k];
                            slice.sort_unstable_by(f32::total_cmp);
                            if k % 2 == 1 {
                                slice[k / 2]
                            } else {
                                slice[k / 2 - 1].midpoint(slice[k / 2])
                            }
                        };
                    }
                    sp = base + 1;
                }
                Op::Var(n) | Op::Std(n) => {
                    let k = n as usize;
                    let base = sp - k;
                    let is_std = matches!(op, Op::Std(_));
                    for i in 0..N {
                        let mut sum = 0.0f64;
                        let mut has_nan = false;
                        for j in 0..k {
                            let v = stack[base + j][i];
                            if v.is_nan() {
                                has_nan = true;
                                break;
                            }
                            sum += v as f64;
                        }
                        stack[base][i] = if has_nan || k == 0 {
                            f32::NAN
                        } else if k == 1 {
                            0.0
                        } else {
                            let mean = sum / (k as f64);
                            let mut sq = 0.0f64;
                            for j in 0..k {
                                let d = stack[base + j][i] as f64 - mean;
                                sq += d * d;
                            }
                            let var = sq / (k as f64);
                            if is_std { var.sqrt() as f32 } else { var as f32 }
                        };
                    }
                    sp = base + 1;
                }
        });
    }

        if sp > 0 {
            *out = stack[sp - 1];
        } else {
            out.fill(f32::NAN);
        }
}

struct VmCompiler {
    ops: Vec<Op>,
    used_bands: Vec<u16>,
    stages: Vec<ExprStage>,
}

impl VmCompiler {
    fn band_slot(&mut self, band_1based: u16) -> u8 {
        push_unique(&mut self.used_bands, band_1based) as u8
    }

    fn lower(&mut self, expr: &Expr<'_>) -> Result<bool, String> {
        match expr {
            Expr::Num { value, .. } => {
                self.ops.push(Op::PushConst(*value as f32));
                Ok(false)
            }
            Expr::Ident(raw) => {
                let name = raw.to_ascii_lowercase();
                if ExprDialect::TileF32.allows_nan_literal() && name == "nan" {
                    self.ops.push(Op::PushConst(f32::NAN));
                    Ok(false)
                } else if let Some(rest) = name.strip_prefix('b') {
                    let b = rest
                        .parse::<u16>()
                        .map_err(|_| format!("invalid band identifier '{name}'"))?;
                    if b == 0 {
                        return Err("band indices are 1-based (b1, b2, ...)".to_string());
                    }
                    let slot = self.band_slot(b);
                    self.ops.push(Op::LoadBand(slot));
                    Ok(false)
                } else {
                    Err(format!("unknown identifier '{name}'"))
                }
            }
            Expr::Unary { op, expr } => match op {
                UnaryOp::Neg => {
                    self.lower(expr)?;
                    self.ops.push(Op::Neg);
                    Ok(false)
                }
                UnaryOp::Not => {
                    let inner_bool = self.lower(expr)?;
                    self.ops
                        .push(if inner_bool { Op::BitNot } else { Op::BitNotInt });
                    Ok(inner_bool)
                }
            },
            Expr::Binary { op, lhs, rhs } => {
                let lhs_bool = self.lower(lhs)?;
                let rhs_bool = self.lower(rhs)?;
                let vm_op = match op {
                    BinaryOp::Add => Op::Add,
                    BinaryOp::Sub => Op::Sub,
                    BinaryOp::Mul => Op::Mul,
                    BinaryOp::Div => Op::Div,
                    BinaryOp::FloorDiv => {
                        self.ops.push(Op::Div);
                        Op::Floor
                    }
                    BinaryOp::Mod => {
                        // Only fold `% c` into `Op::ModPow2(c)` for powers of two in
                        // `[2^-20, 1e30]`: `c >= 2^-20` covers common fractional divisors
                        // (`0.5`, `0.25`, ...) while keeping `a / c` finite for raster
                        // magnitudes up to `±3e32`, and `c <= 1e30` (`< 2^104`) keeps
                        // `c * floor(a / c)` from overflowing.
                        const MOD_POW2_MIN: f32 = 1.0 / 1_048_576.0; // 2^-20
                        match self.ops.last() {
                            Some(&Op::PushConst(c))
                                if (MOD_POW2_MIN..=1.0e30).contains(&c)
                                    && c.is_normal()
                                    && c.to_bits() & 0x007f_ffff == 0 =>
                            {
                                self.ops.pop();
                                Op::ModPow2(c)
                            }
                            _ => Op::Mod,
                        }
                    }
                    BinaryOp::Pow => Op::Pow,
                    BinaryOp::BitAnd => {
                        let Some(pilot_op) = pointwise_op(ResolvedCall::BitAnd) else {
                            unreachable!("BitAnd is declared in expr_ops::with_pilot_expr_ops!");
                        };
                        self.ops.push(pilot_op);
                        return Ok(ResolvedCall::BitAnd.returns_bool(&[lhs_bool, rhs_bool]));
                    }
                    BinaryOp::BitOr => Op::BitOr,
                    BinaryOp::Shl => Op::Shl,
                    BinaryOp::Shr => Op::Shr,
                };
                self.ops.push(vm_op);
                Ok(matches!(op, BinaryOp::BitOr) && lhs_bool && rhs_bool)
            }
            Expr::Cmp { op, lhs, rhs } => {
                self.lower(lhs)?;
                self.lower(rhs)?;
                self.ops.push(match op {
                    CmpOp::Lt => Op::Lt,
                    CmpOp::Le => Op::Le,
                    CmpOp::Gt => Op::Gt,
                    CmpOp::Ge => Op::Ge,
                    CmpOp::Eq => Op::Eq,
                    CmpOp::Ne => Op::Ne,
                });
                Ok(true)
            }
            Expr::Call { name, args } => {
                let resolved = ExprDialect::TileF32.resolve_call(name, args.len())?;
                if let Some((spatial_op, has_radius)) = match resolved {
                    ResolvedCall::FocalMax => Some((SpatialOp::FocalMax, true)),
                    ResolvedCall::FocalMin => Some((SpatialOp::FocalMin, true)),
                    ResolvedCall::FocalMean => Some((SpatialOp::FocalMean, true)),
                    ResolvedCall::FocalStd => Some((SpatialOp::FocalStd, true)),
                    ResolvedCall::Dx => Some((SpatialOp::Dx, false)),
                    ResolvedCall::Dy => Some((SpatialOp::Dy, false)),
                    ResolvedCall::Grad => Some((SpatialOp::Grad, false)),
                    _ => None,
                } {
                    let lower_name = name.to_ascii_lowercase();
                    return self.lower_spatial_call(&lower_name, spatial_op, has_radius, args);
                }

                let mut arg_bools = [false; 3];
                for (i, arg) in args.iter().enumerate() {
                    let b = self.lower(arg)?;
                    if i < arg_bools.len() {
                        arg_bools[i] = b;
                    }
                }
                let Some(op) = pointwise_op(resolved) else {
                    unreachable!("handled above or rejected by ExprDialect::TileF32");
                };
                self.ops.push(op);
                Ok(resolved.returns_bool(&arg_bools[..args.len().min(3)]))
            }
        }
    }

    fn lower_spatial_call(
        &mut self,
        name: &str,
        op: SpatialOp,
        has_radius: bool,
        args: &[Expr<'_>],
    ) -> Result<bool, String> {
        // Arity already validated by `ExprDialect::TileF32::resolve_call`.
        let radius: u8 = if has_radius {
            match args[1] {
                Expr::Num {
                    int_val: Some(r), ..
                } if (1..=ExprProgram::MAX_HALO_PX as u32).contains(&r) => r as u8,
                _ => {
                    return Err(format!(
                        "'{name}' radius must be a constant integer literal in 1..={}",
                        ExprProgram::MAX_HALO_PX
                    ));
                }
            }
        } else {
            1
        };

        let saved_ops = std::mem::take(&mut self.ops);
        if let Err(e) = self.lower(&args[0]) {
            self.ops = saved_ops;
            return Err(e);
        }
        let input_ops = std::mem::replace(&mut self.ops, saved_ops);

        let input_max_depth = compute_max_depth(&input_ops)?;
        if self.stages.len() >= MAX_STAGES {
            return Err(format!(
                "expression has too many spatial stages (max {MAX_STAGES})"
            ));
        }
        let stage_idx = self.stages.len() as u8;
        self.stages.push(ExprStage {
            op,
            input_ops,
            input_max_depth,
            radius,
            out_halo: 0,
        });
        self.ops.push(Op::LoadStage(stage_idx));
        Ok(false)
    }
}

#[cfg(test)]
mod tests;
