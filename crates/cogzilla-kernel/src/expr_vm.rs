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

/// Map a resolved pointwise `TileF32` function call to its VM [`Op`].
/// Returns `None` for spatial neighborhood operators and `PointF64`-only calls.
pub const fn pointwise_op(call: ResolvedCall) -> Option<Op> {
    Some(match call {
        ResolvedCall::Log10 => Op::Log10,
        ResolvedCall::Ln => Op::Ln,
        ResolvedCall::Log2 => Op::Log2,
        ResolvedCall::Log1p => Op::Log1p,
        ResolvedCall::Db => Op::Db,
        ResolvedCall::Exp => Op::Exp,
        ResolvedCall::Expm1 => Op::Expm1,
        ResolvedCall::Sqrt => Op::Sqrt,
        ResolvedCall::Abs => Op::Abs,
        ResolvedCall::Sign => Op::Sign,
        ResolvedCall::Sin => Op::Sin,
        ResolvedCall::Cos => Op::Cos,
        ResolvedCall::Tan => Op::Tan,
        ResolvedCall::Arcsin => Op::Arcsin,
        ResolvedCall::Arccos => Op::Arccos,
        ResolvedCall::Arctan => Op::Arctan,
        ResolvedCall::Arctan2 => Op::Arctan2,
        ResolvedCall::Sinh => Op::Sinh,
        ResolvedCall::Cosh => Op::Cosh,
        ResolvedCall::Tanh => Op::Tanh,
        ResolvedCall::Ceil => Op::Ceil,
        ResolvedCall::Floor => Op::Floor,
        ResolvedCall::Round => Op::Round,
        ResolvedCall::Trunc => Op::Trunc,
        ResolvedCall::IsFinite => Op::IsFinite,
        ResolvedCall::IsNan => Op::IsNan,
        ResolvedCall::IsInf => Op::IsInf,
        ResolvedCall::Minimum => Op::Min,
        ResolvedCall::Maximum => Op::Max,
        ResolvedCall::Clip => Op::Clip,
        ResolvedCall::Where => Op::Where,
        ResolvedCall::BitAnd => Op::BitAnd,
        ResolvedCall::BitOr => Op::BitOr,
        ResolvedCall::BitXor => Op::BitXor,
        ResolvedCall::BitNotInt => Op::BitNotInt,
        ResolvedCall::Shl => Op::Shl,
        ResolvedCall::Shr => Op::Shr,
        ResolvedCall::Bit => Op::Bit,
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
    })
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

/// Guarded tile-rendering division shared by scalar `Op::Div` and `bandmath` presets.
#[inline(always)]
pub(crate) fn tile_div(n: f32, d: f32) -> f32 {
    if d.abs() < DIV_EPSILON { f32::NAN } else { n / d }
}

/// Shared post-quotient `ModPow2` remainder for scalar (`q = a / c`) and row (`q = a * c.recip()`).
#[inline(always)]
fn mod_pow2_finish(a: f32, c: f32, q: f32) -> f32 {
    if a.is_finite() && !q.is_finite() {
        0.0
    } else if a < 0.0 && q == 0.0 {
        a + c
    } else {
        a - c * q.floor()
    }
}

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

macro_rules! gpu_wire_ops {
    ($( $variant:ident $( ( $($pat:tt)* ) )? => $id:expr ),* $(,)?) => {
        impl Op {
            /// Single authoritative wire opcode number shared with GPU WGSL expression evaluators.
            ///
            /// Returns `None` only for CPU-only ops (`IsFinite`, `IsNan`, `IsInf`, `Median`,
            /// `Std`, `Var`, `LoadStage`). Every other [`Op`] has a dense, stable wire opcode in `0..=52`.
            pub const fn wire_opcode(self) -> Option<u32> {
                Some(match self {
                    $( Self::$variant $( ( $($pat)* ) )? => $id, )*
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
            /// verified against `common_expr_vm.wgsl` by unit tests.
            pub const GPU_WIRE_OPCODES: &[(&str, u32)] = &[
                $( (stringify!($variant), $id), )*
            ];
        }
    };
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
    Log10 => 8,
    Ln => 9,
    Log2 => 10,
    Db => 11,
    Exp => 12,
    Sqrt => 13,
    Abs => 14,
    Sin => 15,
    Cos => 16,
    Tan => 17,
    Min => 18,
    Max => 19,
    Clip => 20,
    Lt => 21,
    Le => 22,
    Gt => 23,
    Ge => 24,
    Eq => 25,
    Ne => 26,
    Where => 27,
    Ceil => 28,
    Floor => 29,
    Round => 30,
    Mod => 31,
    ModPow2(_) => 32,
    BitAnd => 33,
    BitOr => 34,
    BitNot => 35,
    Log1p => 36,
    Expm1 => 37,
    Sign => 38,
    Arcsin => 39,
    Arccos => 40,
    Arctan => 41,
    Arctan2 => 42,
    Sinh => 43,
    Cosh => 44,
    Tanh => 45,
    Trunc => 46,
    BitXor => 47,
    BitNotInt => 48,
    Shl => 49,
    Shr => 50,
    Bit => 51,
    In(_) => 52,
}

#[inline(always)]
fn eval_pow_f32(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        return f32::NAN;
    }
    if b == 0.0 {
        return 1.0;
    }
    if a == 0.0 && b < 0.0 {
        return f32::NAN;
    }
    // Invert first so a representable negative power survives intermediate squaring.
    if b.trunc() == b && b.abs() <= 16.0 {
        let mut n = b.abs() as u32;
        let mut base = if b < 0.0 { a.recip() } else { a };
        let mut acc = 1.0f32;
        while n > 0 {
            if (n & 1) != 0 {
                acc *= base;
            }
            n >>= 1;
            if n > 0 {
                base *= base;
            }
        }
        return acc;
    }
    a.powf(b)
}

#[inline(always)]
fn eval_bit_binary(
    a: f32,
    b: f32,
    op_u: impl FnOnce(u32, u32) -> u32,
    op_i: impl FnOnce(i32, i32) -> i32,
) -> f32 {
    if !a.is_finite() || !b.is_finite() {
        return f32::NAN;
    }
    if a >= 0.0 && b >= 0.0 && a <= 4_294_967_040.0 && b <= 4_294_967_040.0 {
        op_u(a as u32, b as u32) as f32
    } else if (-2_147_483_648.0..=2_147_483_520.0).contains(&a)
        && (-2_147_483_648.0..=2_147_483_520.0).contains(&b)
    {
        op_i(a as i32, b as i32) as f32
    } else {
        f32::NAN
    }
}

#[inline(always)]
fn eval_bit_not_int(x: f32) -> f32 {
    if !x.is_finite() {
        return f32::NAN;
    }
    if (-2_147_483_648.0..=2_147_483_520.0).contains(&x) {
        !(x as i32) as f32
    } else if (0.0..=4_294_967_040.0).contains(&x) {
        (!(x as u32) as i32) as f32
    } else {
        f32::NAN
    }
}

#[inline(always)]
fn eval_shl(a: f32, b: f32) -> f32 {
    if !a.is_finite() || !b.is_finite() || b < 0.0 || b.fract() != 0.0 {
        return f32::NAN;
    }
    if b >= 32.0 {
        return if (-2_147_483_648.0..=4_294_967_040.0).contains(&a) {
            0.0
        } else {
            f32::NAN
        };
    }
    let k = b as u32;
    if (0.0..=4_294_967_040.0).contains(&a) {
        (a as u32).wrapping_shl(k) as f32
    } else if (-2_147_483_648.0..0.0).contains(&a) {
        (a as i32).wrapping_shl(k) as f32
    } else {
        f32::NAN
    }
}

#[inline(always)]
fn eval_shr(a: f32, b: f32) -> f32 {
    if !a.is_finite() || !b.is_finite() || b < 0.0 || b.fract() != 0.0 {
        return f32::NAN;
    }
    if b >= 32.0 {
        return if (0.0..=4_294_967_040.0).contains(&a) {
            0.0
        } else if (-2_147_483_648.0..0.0).contains(&a) {
            -1.0
        } else {
            f32::NAN
        };
    }
    let k = b as u32;
    if (0.0..=4_294_967_040.0).contains(&a) {
        (a as u32).wrapping_shr(k) as f32
    } else if (-2_147_483_648.0..0.0).contains(&a) {
        (a as i32).wrapping_shr(k) as f32
    } else {
        f32::NAN
    }
}

#[inline(always)]
fn eval_bit(x: f32, k: f32) -> f32 {
    if !x.is_finite() || !k.is_finite() || !(0.0..32.0).contains(&k) || k.fract() != 0.0 {
        return f32::NAN;
    }
    let bit = k as u32;
    if (0.0..=4_294_967_040.0).contains(&x) {
        if (((x as u32) >> bit) & 1) != 0 { 1.0 } else { 0.0 }
    } else if (-2_147_483_648.0..0.0).contains(&x) {
        if (((x as i32) >> bit) & 1) != 0 { 1.0 } else { 0.0 }
    } else {
        f32::NAN
    }
}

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
            | Op::BitAnd
            | Op::BitOr
            | Op::BitXor
            | Op::Shl
            | Op::Shr
            | Op::Bit
            | Op::Arctan2
            | Op::Min
            | Op::Max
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

        let mut out_halos = vec![0u16; p.stages.len()];
        let mut total_halo = 0u16;
        for i in (0..p.stages.len()).rev() {
            let in_halo = out_halos[i] + u16::from(p.stages[i].radius);
            if in_halo > Self::MAX_HALO_PX as u16 {
                return Err(format!(
                    "total spatial halo ({in_halo} px) exceeds maximum allowed ({} px)",
                    Self::MAX_HALO_PX
                ));
            }
            total_halo = total_halo.max(in_halo);
            for &op in &p.stages[i].input_ops {
                if let Op::LoadStage(dep) = op {
                    let dep_idx = dep as usize;
                    out_halos[dep_idx] = out_halos[dep_idx].max(in_halo);
                }
            }
        }

        for (stage, oh) in p.stages.iter_mut().zip(out_halos) {
            stage.out_halo = oh as u8;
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
            for (i, stage) in self.stages.iter().enumerate() {
                let sw = out_w + 2 * (stage.out_halo as usize);
                let sh = out_h + 2 * (stage.out_halo as usize);
                let need = sw * sh;
                if sc.stage_planes[i].len() < need {
                    sc.stage_planes[i].resize(need, 0.0);
                }
            }

            let direct_root = self.ops.as_slice() == [Op::LoadStage((n_stages - 1) as u8)];
            for (i, stage) in self.stages.iter().enumerate() {
                let out_halo = stage.out_halo as usize;
                let radius = stage.radius as usize;
                let in_halo = out_halo + radius;
                let sw = out_w + 2 * out_halo;
                let sh = out_h + 2 * out_halo;
                let iw = out_w + 2 * in_halo;
                let ih = out_h + 2 * in_halo;

                let is_last_direct = direct_root && i + 1 == n_stages && out_halo == 0;

                // Fast zero-copy paths when stage input is directly a full-plane band or prior stage.
                if let [Op::LoadBand(slot)] = stage.input_ops.as_slice()
                    && in_halo == total_halo
                    && let Some(&bp) = band_planes.get(*slot as usize)
                {
                    if is_last_direct {
                        eval_spatial_op(stage.op, bp, sw, sh, radius, out);
                    } else {
                        eval_spatial_op(
                            stage.op,
                            bp,
                            sw,
                            sh,
                            radius,
                            &mut sc.stage_planes[i][..sw * sh],
                        );
                    }
                    continue;
                }
                if let [Op::LoadStage(dep)] = stage.input_ops.as_slice()
                    && (*dep as usize) < i
                    && self.stages[*dep as usize].out_halo as usize == in_halo
                {
                    let (prev, rest) = sc.stage_planes.split_at_mut(i);
                    let src_slice = &prev[*dep as usize][..iw * ih];
                    if is_last_direct {
                        eval_spatial_op(stage.op, src_slice, sw, sh, radius, out);
                    } else {
                        eval_spatial_op(stage.op, src_slice, sw, sh, radius, &mut rest[0][..sw * sh]);
                    }
                    continue;
                }

                // General stage input: evaluate `stage.input_ops` into `sc.in_buf` at `req_halo = in_halo`.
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
                        stage_planes: &sc.stage_planes[..i],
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
                if is_last_direct {
                    eval_spatial_op(stage.op, &sc.in_buf[..in_len], sw, sh, radius, out);
                } else {
                    eval_spatial_op(
                        stage.op,
                        &sc.in_buf[..in_len],
                        sw,
                        sh,
                        radius,
                        &mut sc.stage_planes[i][..sw * sh],
                    );
                }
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
        eval_ops_row_with_slice(&self.ops, RowSource::Array(band_rows), stack, out);
    }
}

#[inline(always)]
fn eval_ops_scalar(
    ops: &[Op],
    get_band: impl Fn(u8) -> f32,
    get_stage: impl Fn(u8) -> f32,
) -> f32 {
    let mut stack = [0.0f32; MAX_VM_STACK];
    let mut sp = 0usize;
    for &op in ops {
        match op {
            Op::PushConst(c) => {
                stack[sp] = c;
                sp += 1;
            }
            Op::LoadBand(slot) => {
                stack[sp] = get_band(slot);
                sp += 1;
            }
            Op::LoadStage(stage_idx) => {
                stack[sp] = get_stage(stage_idx);
                sp += 1;
            }
                Op::Add => {
                    sp -= 1;
                    stack[sp - 1] += stack[sp];
                }
                Op::Sub => {
                    sp -= 1;
                    stack[sp - 1] -= stack[sp];
                }
                Op::Mul => {
                    sp -= 1;
                    stack[sp - 1] *= stack[sp];
                }
                // Tile-rendering division-by-zero policy: near-zero denominators (`|d| < 1e-12`)
                // yield `NaN` (transparent/nodata pixel) matching `common_expr_vm.wgsl`.
                // Note: `point_expr::Program` intentionally uses IEEE-754 `f64` division +
                // NumPy `nan_to_num` (`1/0 -> f64::MAX`, `0/0 -> 0.0`) for TiTiler parity.
                Op::Div => {
                    sp -= 1;
                    stack[sp - 1] = tile_div(stack[sp - 1], stack[sp]);
                }
                Op::ModPow2(c) => {
                    let a = stack[sp - 1];
                    stack[sp - 1] = mod_pow2_finish(a, c, a / c);
                }
                Op::Mod => {
                    sp -= 1;
                    let a = stack[sp - 1];
                    let b = stack[sp];
                    stack[sp - 1] = if a.is_nan() || b.is_nan() || b.abs() < DIV_EPSILON {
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
                Op::Pow => {
                    sp -= 1;
                    let a = stack[sp - 1];
                    let b = stack[sp];
                    stack[sp - 1] = eval_pow_f32(a, b);
                }
                Op::BitAnd => {
                    sp -= 1;
                    let a = stack[sp - 1];
                    let b = stack[sp];
                    stack[sp - 1] = eval_bit_binary(a, b, |x, y| x & y, |x, y| x & y);
                }
                Op::BitOr => {
                    sp -= 1;
                    let a = stack[sp - 1];
                    let b = stack[sp];
                    stack[sp - 1] = eval_bit_binary(a, b, |x, y| x | y, |x, y| x | y);
                }
                Op::BitNot => {
                    let x = stack[sp - 1];
                    stack[sp - 1] = if x.is_nan() {
                        f32::NAN
                    } else if x == 0.0 {
                        1.0
                    } else {
                        0.0
                    };
                }
                Op::BitXor => {
                    sp -= 1;
                    let a = stack[sp - 1];
                    let b = stack[sp];
                    stack[sp - 1] = eval_bit_binary(a, b, |x, y| x ^ y, |x, y| x ^ y);
                }
                Op::BitNotInt => {
                    stack[sp - 1] = eval_bit_not_int(stack[sp - 1]);
                }
                Op::Shl => {
                    sp -= 1;
                    let a = stack[sp - 1];
                    let b = stack[sp];
                    stack[sp - 1] = eval_shl(a, b);
                }
                Op::Shr => {
                    sp -= 1;
                    let a = stack[sp - 1];
                    let b = stack[sp];
                    stack[sp - 1] = eval_shr(a, b);
                }
                Op::Bit => {
                    sp -= 1;
                    let x = stack[sp - 1];
                    let k = stack[sp];
                    stack[sp - 1] = eval_bit(x, k);
                }
                Op::In(n) => {
                    let k = n as usize;
                    let base = sp - (k + 1);
                    let x = stack[base];
                    let mut res = if x.is_nan() { f32::NAN } else { 0.0 };
                    if !x.is_nan() {
                        for i in 1..=k {
                            if x == stack[base + i] {
                                res = 1.0;
                                break;
                            }
                        }
                    }
                    sp = base + 1;
                    stack[base] = res;
                }
                Op::Neg => {
                    stack[sp - 1] = -stack[sp - 1];
                }
                Op::Log10 => {
                    let x = stack[sp - 1];
                    stack[sp - 1] = if x > 0.0 { x.log10() } else { f32::NAN };
                }
                Op::Ln => {
                    let x = stack[sp - 1];
                    stack[sp - 1] = if x > 0.0 { x.ln() } else { f32::NAN };
                }
                Op::Log2 => {
                    let x = stack[sp - 1];
                    stack[sp - 1] = if x > 0.0 { x.log2() } else { f32::NAN };
                }
                Op::Log1p => {
                    let x = stack[sp - 1];
                    stack[sp - 1] = if x > -1.0 { x.ln_1p() } else { f32::NAN };
                }
                Op::Db => {
                    stack[sp - 1] = fast_db_from_power(stack[sp - 1]);
                }
                Op::Exp => {
                    stack[sp - 1] = stack[sp - 1].exp();
                }
                Op::Expm1 => {
                    stack[sp - 1] = stack[sp - 1].exp_m1();
                }
                Op::Sqrt => {
                    let x = stack[sp - 1];
                    stack[sp - 1] = if x >= 0.0 { x.sqrt() } else { f32::NAN };
                }
                Op::Abs => {
                    stack[sp - 1] = stack[sp - 1].abs();
                }
                Op::Sign => {
                    let x = stack[sp - 1];
                    stack[sp - 1] = if x.is_nan() {
                        f32::NAN
                    } else if x > 0.0 {
                        1.0
                    } else if x < 0.0 {
                        -1.0
                    } else {
                        0.0
                    };
                }
                Op::Sin => {
                    stack[sp - 1] = stack[sp - 1].sin();
                }
                Op::Cos => {
                    stack[sp - 1] = stack[sp - 1].cos();
                }
                Op::Tan => {
                    stack[sp - 1] = stack[sp - 1].tan();
                }
                Op::Arcsin => {
                    let x = stack[sp - 1];
                    stack[sp - 1] = if (-1.0..=1.0).contains(&x) { x.asin() } else { f32::NAN };
                }
                Op::Arccos => {
                    let x = stack[sp - 1];
                    stack[sp - 1] = if (-1.0..=1.0).contains(&x) { x.acos() } else { f32::NAN };
                }
                Op::Arctan => {
                    stack[sp - 1] = stack[sp - 1].atan();
                }
                Op::Arctan2 => {
                    sp -= 1;
                    let a = stack[sp - 1];
                    let b = stack[sp];
                    stack[sp - 1] = if a.is_nan() || b.is_nan() { f32::NAN } else { a.atan2(b) };
                }
                Op::Sinh => {
                    stack[sp - 1] = stack[sp - 1].sinh();
                }
                Op::Cosh => {
                    stack[sp - 1] = stack[sp - 1].cosh();
                }
                Op::Tanh => {
                    stack[sp - 1] = stack[sp - 1].tanh();
                }
                Op::Min => {
                    sp -= 1;
                    let a = stack[sp - 1];
                    let b = stack[sp];
                    stack[sp - 1] = if a.is_nan() || b.is_nan() {
                        f32::NAN
                    } else {
                        a.min(b)
                    };
                }
                Op::Max => {
                    sp -= 1;
                    let a = stack[sp - 1];
                    let b = stack[sp];
                    stack[sp - 1] = if a.is_nan() || b.is_nan() {
                        f32::NAN
                    } else {
                        a.max(b)
                    };
                }
                Op::Clip => {
                    let hi = stack[sp - 1];
                    let lo = stack[sp - 2];
                    sp -= 2;
                    let x = stack[sp - 1];
                    stack[sp - 1] = if x.is_nan() || lo.is_nan() || hi.is_nan() {
                        f32::NAN
                    } else {
                        let (a, b) = if lo <= hi { (lo, hi) } else { (hi, lo) };
                        x.clamp(a, b)
                    };
                }
                Op::Lt | Op::Le | Op::Gt | Op::Ge | Op::Eq | Op::Ne => {
                    let cmp = match op {
                        Op::Lt => CmpOp::Lt,
                        Op::Le => CmpOp::Le,
                        Op::Gt => CmpOp::Gt,
                        Op::Ge => CmpOp::Ge,
                        Op::Eq => CmpOp::Eq,
                        _ => CmpOp::Ne,
                    };
                    sp -= 1;
                    let (a, b) = (stack[sp - 1], stack[sp]);
                    stack[sp - 1] = if a.is_nan() || b.is_nan() {
                        f32::NAN
                    } else if cmp.eval(a, b) {
                        1.0
                    } else {
                        0.0
                    };
                }
                Op::Where => {
                    let b = stack[sp - 1];
                    let a = stack[sp - 2];
                    sp -= 2;
                    let cond = stack[sp - 1];
                    stack[sp - 1] = if cond.is_nan() {
                        f32::NAN
                    } else if cond != 0.0 {
                        a
                    } else {
                        b
                    };
                }
                Op::Ceil => {
                    stack[sp - 1] = stack[sp - 1].ceil();
                }
                Op::Floor => {
                    stack[sp - 1] = stack[sp - 1].floor();
                }
                // Round-half-to-even (banker's rounding), matching NumPy `np.round()`,
                // WGSL `round()` (spec §17.4.37), and `point_expr` (`f64::round_ties_even`).
                Op::Round => {
                    stack[sp - 1] = stack[sp - 1].round_ties_even();
                }
                Op::Trunc => {
                    stack[sp - 1] = stack[sp - 1].trunc();
                }
                Op::IsFinite => {
                    stack[sp - 1] = if stack[sp - 1].is_finite() { 1.0 } else { 0.0 };
                }
                Op::IsNan => {
                    stack[sp - 1] = if stack[sp - 1].is_nan() { 1.0 } else { 0.0 };
                }
                Op::IsInf => {
                    stack[sp - 1] = if stack[sp - 1].is_infinite() { 1.0 } else { 0.0 };
                }
                Op::Median(n) => {
                    let k = n as usize;
                    let base = sp - k;
                    let mut tmp = [0.0f32; MAX_EXPR_BANDS];
                    let mut has_nan = false;
                    for i in 0..k {
                        let v = stack[base + i];
                        if v.is_nan() {
                            has_nan = true;
                            break;
                        }
                        tmp[i] = v;
                    }
                    sp = base + 1;
                    stack[base] = if has_nan || k == 0 {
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
                Op::Var(n) | Op::Std(n) => {
                    let k = n as usize;
                    let base = sp - k;
                    let mut sum = 0.0f64;
                    let mut has_nan = false;
                    for i in 0..k {
                        let v = stack[base + i];
                        if v.is_nan() {
                            has_nan = true;
                            break;
                        }
                        sum += v as f64;
                    }
                    sp = base + 1;
                    stack[base] = if has_nan || k == 0 {
                        f32::NAN
                    } else if k == 1 {
                        0.0
                    } else {
                        let mean = sum / (k as f64);
                        let mut sq = 0.0f64;
                        for i in 0..k {
                            let d = stack[base + i] as f64 - mean;
                            sq += d * d;
                        }
                        let var = sq / (k as f64);
                        if matches!(op, Op::Std(_)) {
                            var.sqrt() as f32
                        } else {
                            var as f32
                        }
                    };
                }
            }
        }
        if sp > 0 { stack[sp - 1] } else { f32::NAN }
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
            eval_ops_row_with_slice::<64>(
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
        match op {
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
                Op::BitAnd => {
                    sp -= 1;
                    let (lo, hi) = stack.split_at_mut(sp);
                    let lhs = &mut lo[sp - 1];
                    let rhs = &hi[0];
                    for i in 0..N {
                        lhs[i] = eval_bit_binary(lhs[i], rhs[i], |a, b| a & b, |a, b| a & b);
                    }
                }
                Op::BitOr => {
                    sp -= 1;
                    let (lo, hi) = stack.split_at_mut(sp);
                    let lhs = &mut lo[sp - 1];
                    let rhs = &hi[0];
                    for i in 0..N {
                        lhs[i] = eval_bit_binary(lhs[i], rhs[i], |a, b| a | b, |a, b| a | b);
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
                Op::BitXor => {
                    sp -= 1;
                    let (lo, hi) = stack.split_at_mut(sp);
                    let lhs = &mut lo[sp - 1];
                    let rhs = &hi[0];
                    for i in 0..N {
                        lhs[i] = eval_bit_binary(lhs[i], rhs[i], |a, b| a ^ b, |a, b| a ^ b);
                    }
                }
                Op::BitNotInt => {
                    let s = &mut stack[sp - 1];
                    for i in 0..N {
                        s[i] = eval_bit_not_int(s[i]);
                    }
                }
                Op::Shl => {
                    sp -= 1;
                    let (lo, hi) = stack.split_at_mut(sp);
                    let lhs = &mut lo[sp - 1];
                    let rhs = &hi[0];
                    for i in 0..N {
                        lhs[i] = eval_shl(lhs[i], rhs[i]);
                    }
                }
                Op::Shr => {
                    sp -= 1;
                    let (lo, hi) = stack.split_at_mut(sp);
                    let lhs = &mut lo[sp - 1];
                    let rhs = &hi[0];
                    for i in 0..N {
                        lhs[i] = eval_shr(lhs[i], rhs[i]);
                    }
                }
                Op::Bit => {
                    sp -= 1;
                    let (lo, hi) = stack.split_at_mut(sp);
                    let lhs = &mut lo[sp - 1];
                    let rhs = &hi[0];
                    for i in 0..N {
                        lhs[i] = eval_bit(lhs[i], rhs[i]);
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
                Op::Log10 => {
                    let s = &mut stack[sp - 1];
                    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                    eval_log_row_wasm(s, core::f32::consts::LOG10_2);
                    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
                    for i in 0..N {
                        let x = s[i];
                        s[i] = if x > 0.0 { x.log10() } else { f32::NAN };
                    }
                }
                Op::Ln => {
                    let s = &mut stack[sp - 1];
                    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                    eval_log_row_wasm(s, core::f32::consts::LN_2);
                    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
                    for i in 0..N {
                        let x = s[i];
                        s[i] = if x > 0.0 { x.ln() } else { f32::NAN };
                    }
                }
                Op::Log2 => {
                    let s = &mut stack[sp - 1];
                    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                    eval_log_row_wasm(s, 1.0);
                    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
                    for i in 0..N {
                        let x = s[i];
                        s[i] = if x > 0.0 { x.log2() } else { f32::NAN };
                    }
                }
                Op::Log1p => {
                    let s = &mut stack[sp - 1];
                    for i in 0..N {
                        let x = s[i];
                        s[i] = if x > -1.0 { x.ln_1p() } else { f32::NAN };
                    }
                }
                Op::Db => {
                    let s = &mut stack[sp - 1];
                    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                    eval_db_row_wasm(s);
                    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
                    for i in 0..N {
                        s[i] = fast_db_from_power(s[i]);
                    }
                }
                Op::Exp => {
                    let s = &mut stack[sp - 1];
                    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                    eval_exp_row_wasm(s);
                    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
                    for i in 0..N {
                        s[i] = s[i].exp();
                    }
                }
                Op::Expm1 => {
                    let s = &mut stack[sp - 1];
                    for i in 0..N {
                        s[i] = s[i].exp_m1();
                    }
                }
                Op::Sqrt => {
                    let s = &mut stack[sp - 1];
                    for i in 0..N {
                        let x = s[i];
                        s[i] = if x >= 0.0 { x.sqrt() } else { f32::NAN };
                    }
                }
                Op::Abs => {
                    let s = &mut stack[sp - 1];
                    for i in 0..N {
                        s[i] = s[i].abs();
                    }
                }
                Op::Sign => {
                    let s = &mut stack[sp - 1];
                    for i in 0..N {
                        let x = s[i];
                        s[i] = if x.is_nan() {
                            f32::NAN
                        } else if x > 0.0 {
                            1.0
                        } else if x < 0.0 {
                            -1.0
                        } else {
                            0.0
                        };
                    }
                }
                Op::Sin => {
                    let s = &mut stack[sp - 1];
                    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                    eval_sin_cos_row_wasm(s, false);
                    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
                    for i in 0..N {
                        s[i] = s[i].sin();
                    }
                }
                Op::Cos => {
                    let s = &mut stack[sp - 1];
                    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                    eval_sin_cos_row_wasm(s, true);
                    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
                    for i in 0..N {
                        s[i] = s[i].cos();
                    }
                }
                Op::Tan => {
                    let s = &mut stack[sp - 1];
                    for i in 0..N {
                        s[i] = s[i].tan();
                    }
                }
                Op::Arcsin => {
                    let s = &mut stack[sp - 1];
                    for i in 0..N {
                        let x = s[i];
                        s[i] = if (-1.0..=1.0).contains(&x) { x.asin() } else { f32::NAN };
                    }
                }
                Op::Arccos => {
                    let s = &mut stack[sp - 1];
                    for i in 0..N {
                        let x = s[i];
                        s[i] = if (-1.0..=1.0).contains(&x) { x.acos() } else { f32::NAN };
                    }
                }
                Op::Arctan => {
                    let s = &mut stack[sp - 1];
                    for i in 0..N {
                        s[i] = fast_atan_f32(s[i]);
                    }
                }
                Op::Arctan2 => {
                    sp -= 1;
                    let (lo, hi) = stack.split_at_mut(sp);
                    let lhs = &mut lo[sp - 1];
                    let rhs = &hi[0];
                    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                    eval_atan2_row_wasm(lhs, rhs);
                    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
                    for i in 0..N {
                        let a = lhs[i];
                        let b = rhs[i];
                        lhs[i] = if a.is_nan() || b.is_nan() { f32::NAN } else { fast_atan2_f32(a, b) };
                    }
                }
                Op::Sinh => {
                    let s = &mut stack[sp - 1];
                    for i in 0..N {
                        s[i] = s[i].sinh();
                    }
                }
                Op::Cosh => {
                    let s = &mut stack[sp - 1];
                    for i in 0..N {
                        s[i] = s[i].cosh();
                    }
                }
                Op::Tanh => {
                    let s = &mut stack[sp - 1];
                    for i in 0..N {
                        s[i] = s[i].tanh();
                    }
                }
                Op::Min => {
                    sp -= 1;
                    let (lo, hi) = stack.split_at_mut(sp);
                    let lhs = &mut lo[sp - 1];
                    let rhs = &hi[0];
                    for i in 0..N {
                        let a = lhs[i];
                        let b = rhs[i];
                        lhs[i] = if a.is_nan() || b.is_nan() { f32::NAN } else { a.min(b) };
                    }
                }
                Op::Max => {
                    sp -= 1;
                    let (lo, hi) = stack.split_at_mut(sp);
                    let lhs = &mut lo[sp - 1];
                    let rhs = &hi[0];
                    for i in 0..N {
                        let a = lhs[i];
                        let b = rhs[i];
                        lhs[i] = if a.is_nan() || b.is_nan() { f32::NAN } else { a.max(b) };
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
                Op::Ceil => {
                    let s = &mut stack[sp - 1];
                    for i in 0..N {
                        s[i] = s[i].ceil();
                    }
                }
                Op::Floor => {
                    let s = &mut stack[sp - 1];
                    for i in 0..N {
                        s[i] = s[i].floor();
                    }
                }
                Op::Round => {
                    let s = &mut stack[sp - 1];
                    for i in 0..N {
                        s[i] = s[i].round_ties_even();
                    }
                }
                Op::Trunc => {
                    let s = &mut stack[sp - 1];
                    for i in 0..N {
                        s[i] = s[i].trunc();
                    }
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
            }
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
                    BinaryOp::BitAnd => Op::BitAnd,
                    BinaryOp::BitOr => Op::BitOr,
                    BinaryOp::Shl => Op::Shl,
                    BinaryOp::Shr => Op::Shr,
                };
                self.ops.push(vm_op);
                Ok(matches!(op, BinaryOp::BitAnd | BinaryOp::BitOr) && lhs_bool && rhs_bool)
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
mod tests {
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
}
