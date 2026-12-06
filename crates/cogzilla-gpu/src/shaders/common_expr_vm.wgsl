const INV_LN10: f32 = 0.4342944819032518;
const EXPR_VM_MAX_BANDS: u32 = 8u;
const EXPR_VM_STACK_DEPTH: u32 = 32u;
const EXPR_VM_DIV_EPSILON: f32 = 1e-12;

struct GpuInstr {
    opcode: u32,
    imm_u32: u32,
    imm_f32: f32,
    _pad: u32,
}

// Bit-exact IEEE-754 fmodf(x, y) matching Rust's `f32 % f32` for all finite inputs,
// including large integers where `x - y * trunc(x / y)` loses mantissa bits (#1284).
fn fmod_f32(x: f32, y: f32) -> f32 {
    var ux: u32 = bitcast<u32>(x);
    var uy: u32 = bitcast<u32>(y);
    var ex: i32 = i32((ux >> 23u) & 0xffu);
    var ey: i32 = i32((uy >> 23u) & 0xffu);
    let sx: u32 = ux & 0x80000000u;
    ux = ux & 0x7fffffffu;
    uy = uy & 0x7fffffffu;
    if (uy == 0u || ex == 0xff || uy > 0x7f800000u) {
        return nan_f32();
    }
    if (ux <= uy) {
        if (ux == uy) {
            return bitcast<f32>(sx);
        }
        return x;
    }
    if (ex == 0) {
        let s = countLeadingZeros(ux) - 8u;
        ux = ux << s;
        ex = 1 - i32(s);
    } else {
        ux = (ux & 0x007fffffu) | 0x00800000u;
    }
    if (ey == 0) {
        let s = countLeadingZeros(uy) - 8u;
        uy = uy << s;
        ey = 1 - i32(s);
    } else {
        uy = (uy & 0x007fffffu) | 0x00800000u;
    }
    var ix: u32 = ux;
    let iy: u32 = uy;
    for (var n: i32 = ex - ey; n > 0; n = n - 1) {
        if (ix >= iy) {
            ix = ix - iy;
        }
        ix = ix << 1u;
        if (ix == 0u) {
            return bitcast<f32>(sx);
        }
    }
    if (ix >= iy) {
        ix = ix - iy;
    }
    if (ix == 0u) {
        return bitcast<f32>(sx);
    }
    let shift = countLeadingZeros(ix) - 8u;
    ix = ix << shift;
    let e_out: i32 = ey - i32(shift);
    if (e_out > 0) {
        return bitcast<f32>(sx | (u32(e_out) << 23u) | (ix & 0x007fffffu));
    }
    let rshift = u32(1 - e_out);
    if (rshift >= 24u) {
        return bitcast<f32>(sx);
    }
    return bitcast<f32>(sx | (ix >> rshift));
}

// Pilot shared expression op helpers invoked by generated switch cases from
// `cogzilla_kernel::expr_ops::PILOT_WGSL_SWITCH_CASES`.
fn eval_sqrt_f32(x: f32) -> f32 {
    return select(nan_f32(), sqrt(x), x >= 0.0);
}

fn eval_bitand_f32(a: f32, b: f32) -> f32 {
    if (!is_finite_f32(a) || !is_finite_f32(b)) {
        return nan_f32();
    } else if (a >= 0.0 && b >= 0.0 && a <= 4294967040.0 && b <= 4294967040.0) {
        return f32(u32(a) & u32(b));
    } else if (a >= -2147483648.0 && a <= 2147483520.0 && b >= -2147483648.0 && b <= 2147483520.0) {
        return f32(i32(a) & i32(b));
    } else {
        return nan_f32();
    }
}

// IEEE-754 signed-zero and infinity handling; Metal's atan2 ignores single-zero signs
// and returns NaN for infinite pairs such as atan2(+inf, -inf) (#2299).
fn eval_arctan2_f32(a: f32, b: f32) -> f32 {
    if (is_nan_f32(a) || is_nan_f32(b)) {
        return nan_f32();
    }
    let neg_a = (bitcast<u32>(a) & 0x80000000u) != 0u;
    let neg_b = (bitcast<u32>(b) & 0x80000000u) != 0u;
    let inf_a = !is_finite_f32(a);
    let inf_b = !is_finite_f32(b);
    if (inf_a && inf_b) {
        let mag = select(0.7853981633974483, 2.356194490192345, neg_b);
        return select(mag, -mag, neg_a);
    } else if (inf_a) {
        return select(1.5707963267948966, -1.5707963267948966, neg_a);
    } else if (inf_b) {
        if (neg_b) {
            return select(3.14159265358979323846, -3.14159265358979323846, neg_a);
        } else {
            return select(0.0, -0.0, neg_a);
        }
    } else if (a == 0.0) {
        if (neg_b) {
            return select(3.14159265358979323846, -3.14159265358979323846, neg_a);
        } else {
            return a;
        }
    } else if (b == 0.0) {
        return select(1.5707963267948966, -1.5707963267948966, a < 0.0);
    } else {
        return atan2(a, b);
    }
}

fn eval_expr_vm_range(
    bvals: ptr<function, array<f32, EXPR_VM_MAX_BANDS>>,
    pc_start: u32,
    pc_end: u32,
) -> f32 {
    var stack: array<f32, EXPR_VM_STACK_DEPTH>;
    var sp: u32 = 0u;

    for (var pc: u32 = pc_start; pc < pc_end; pc = pc + 1u) {
        let ins = instrs[pc];
        switch ins.opcode {
// __COGZILLA_PILOT_EXPR_CASES__
            case 0u: { // PushConst
                stack[sp] = ins.imm_f32;
                sp += 1u;
            }
            case 1u: { // LoadBand
                if (ins.imm_u32 < EXPR_VM_MAX_BANDS) {
                    stack[sp] = (*bvals)[ins.imm_u32];
                } else {
                    stack[sp] = nan_f32();
                }
                sp += 1u;
            }
            case 2u: { // Add
                sp -= 1u;
                stack[sp - 1u] = stack[sp - 1u] + stack[sp];
            }
            case 3u: { // Sub
                sp -= 1u;
                stack[sp - 1u] = stack[sp - 1u] - stack[sp];
            }
            case 4u: { // Mul
                sp -= 1u;
                stack[sp - 1u] = stack[sp - 1u] * stack[sp];
            }
            case 5u: { // Div (tile-rendering policy: |denom| < EXPR_VM_DIV_EPSILON -> NaN/transparent, matching CPU expr_vm)
                sp -= 1u;
                let denom = stack[sp];
                if (abs(denom) < EXPR_VM_DIV_EPSILON || is_nan_f32(denom)) {
                    stack[sp - 1u] = nan_f32();
                } else {
                    // One FMA refinement step corrects Metal fast-math reciprocal division
                    // back to IEEE-754 rounding so exact quotients like -2989 / 7 = -427
                    // do not lose 1 ULP and jump by 1 under floor/ceil/trunc (#1284).
                    let a = stack[sp - 1u];
                    let q = a / denom;
                    let r = fma(-q, denom, a);
                    let q_refined = q + r / denom;
                    stack[sp - 1u] = select(q, q_refined, is_finite_f32(q) && is_finite_f32(r) && r != 0.0);
                }
            }
            case 6u: { // Pow (safe for a <= 0.0; exact integer squaring for small integer exponents, #1284)
                sp -= 1u;
                let a = stack[sp - 1u];
                let b = stack[sp];
                if (is_nan_f32(a) || is_nan_f32(b)) {
                    stack[sp - 1u] = nan_f32();
                } else if (b == 0.0) {
                    stack[sp - 1u] = 1.0;
                } else if (a == 0.0) {
                    let odd = trunc(b) == b && b - 2.0 * floor(b * 0.5) == 1.0;
                    stack[sp - 1u] = select(nan_f32(), select(0.0, a, odd), b > 0.0);
                } else if (trunc(b) == b && abs(b) <= 16.0) {
                    var n = u32(abs(b));
                    var base = select(a, 1.0 / a, b < 0.0);
                    var acc: f32 = 1.0;
                    while (n > 0u) {
                        if ((n & 1u) != 0u) {
                            acc = acc * base;
                        }
                        n = n >> 1u;
                        if (n > 0u) {
                            base = base * base;
                        }
                    }
                    stack[sp - 1u] = acc;
                } else if (a > 0.0) {
                    stack[sp - 1u] = pow(a, b);
                } else if (trunc(b) == b) {
                    let mag = pow(-a, b);
                    let is_odd = abs(b - 2.0 * floor(b * 0.5)) >= 0.5;
                    stack[sp - 1u] = select(mag, -mag, is_odd);
                } else {
                    stack[sp - 1u] = nan_f32();
                }
            }
            case 7u: { // Neg
                stack[sp - 1u] = -stack[sp - 1u];
            }
            case 8u: { // Log10
                let x = stack[sp - 1u];
                stack[sp - 1u] = select(nan_f32(), log(x) * INV_LN10, x > 0.0);
            }
            case 9u: { // Ln
                let x = stack[sp - 1u];
                stack[sp - 1u] = select(nan_f32(), log(x), x > 0.0);
            }
            case 10u: { // Log2
                let x = stack[sp - 1u];
                stack[sp - 1u] = select(nan_f32(), log2(x), x > 0.0);
            }
            case 11u: { // Db (10 * log10(x) for x > 0 else NaN)
                let x = stack[sp - 1u];
                stack[sp - 1u] = select(nan_f32(), 10.0 * log(x) * INV_LN10, x > 0.0);
            }
            case 12u: { // Exp (explicit NaN guard: Metal fast-math exp(NaN) can return finite)
                let x = stack[sp - 1u];
                stack[sp - 1u] = select(exp(x), nan_f32(), is_nan_f32(x));
            }
            case 14u: { // Abs
                let x = stack[sp - 1u];
                stack[sp - 1u] = select(abs(x), nan_f32(), is_nan_f32(x));
            }
            case 15u: { // Sin (explicit finite guard: Metal fast-math sin(NaN/Inf) can return finite)
                let x = stack[sp - 1u];
                stack[sp - 1u] = select(nan_f32(), sin(x), is_finite_f32(x));
            }
            case 16u: { // Cos
                let x = stack[sp - 1u];
                stack[sp - 1u] = select(nan_f32(), cos(x), is_finite_f32(x));
            }
            case 17u: { // Tan
                let x = stack[sp - 1u];
                stack[sp - 1u] = select(nan_f32(), tan(x), is_finite_f32(x));
            }
            case 18u: { // Min (NaN-propagating)
                sp -= 1u;
                let a = stack[sp - 1u];
                let b = stack[sp];
                stack[sp - 1u] = select(min(a, b), nan_f32(), is_nan_f32(a) || is_nan_f32(b));
            }
            case 19u: { // Max (NaN-propagating)
                sp -= 1u;
                let a = stack[sp - 1u];
                let b = stack[sp];
                stack[sp - 1u] = select(max(a, b), nan_f32(), is_nan_f32(a) || is_nan_f32(b));
            }
            case 20u: { // Clip (val, lo, hi) — NaN-propagating, handles lo > hi
                sp -= 2u;
                let x = stack[sp - 1u];
                let lo = stack[sp];
                let hi = stack[sp + 1u];
                if (is_nan_f32(x) || is_nan_f32(lo) || is_nan_f32(hi)) {
                    stack[sp - 1u] = nan_f32();
                } else {
                    let a = min(lo, hi);
                    let b = max(lo, hi);
                    stack[sp - 1u] = clamp(x, a, b);
                }
            }
            case 21u: { // Lt
                sp -= 1u;
                let a = stack[sp - 1u];
                let b = stack[sp];
                stack[sp - 1u] = select(select(0.0, 1.0, a < b), nan_f32(), is_nan_f32(a) || is_nan_f32(b));
            }
            case 22u: { // Le
                sp -= 1u;
                let a = stack[sp - 1u];
                let b = stack[sp];
                stack[sp - 1u] = select(select(0.0, 1.0, a <= b), nan_f32(), is_nan_f32(a) || is_nan_f32(b));
            }
            case 23u: { // Gt
                sp -= 1u;
                let a = stack[sp - 1u];
                let b = stack[sp];
                stack[sp - 1u] = select(select(0.0, 1.0, a > b), nan_f32(), is_nan_f32(a) || is_nan_f32(b));
            }
            case 24u: { // Ge
                sp -= 1u;
                let a = stack[sp - 1u];
                let b = stack[sp];
                stack[sp - 1u] = select(select(0.0, 1.0, a >= b), nan_f32(), is_nan_f32(a) || is_nan_f32(b));
            }
            case 25u: { // Eq
                sp -= 1u;
                let a = stack[sp - 1u];
                let b = stack[sp];
                stack[sp - 1u] = select(select(0.0, 1.0, a == b), nan_f32(), is_nan_f32(a) || is_nan_f32(b));
            }
            case 26u: { // Ne
                sp -= 1u;
                let a = stack[sp - 1u];
                let b = stack[sp];
                stack[sp - 1u] = select(select(0.0, 1.0, a != b), nan_f32(), is_nan_f32(a) || is_nan_f32(b));
            }
            case 27u: { // Where (cond, a, b)
                sp -= 2u;
                let cond = stack[sp - 1u];
                let a = stack[sp];
                let b = stack[sp + 1u];
                if (is_nan_f32(cond)) {
                    stack[sp - 1u] = nan_f32();
                } else if (cond != 0.0) {
                    stack[sp - 1u] = a;
                } else {
                    stack[sp - 1u] = b;
                }
            }
            case 28u: { // Ceil
                stack[sp - 1u] = ceil(stack[sp - 1u]);
            }
            case 29u: { // Floor
                stack[sp - 1u] = floor(stack[sp - 1u]);
            }
            case 30u: { // Round (WGSL round() is round-half-to-even per WGSL spec §17.4.37, matching CPU f32::round_ties_even, point_expr f64::round_ties_even, and NumPy)
                stack[sp - 1u] = round(stack[sp - 1u]);
            }
            case 31u: { // Mod (floored remainder matching Python/NumPy & CPU)
                sp -= 1u;
                let a = stack[sp - 1u];
                let b = stack[sp];
                if (is_nan_f32(a) || is_nan_f32(b) || abs(b) < EXPR_VM_DIV_EPSILON) {
                    stack[sp - 1u] = nan_f32();
                } else {
                    let r = fmod_f32(a, b);
                    if (r == 0.0) {
                        stack[sp - 1u] = select(0.0, -0.0, b < 0.0);
                    } else {
                        stack[sp - 1u] = select(r, r + b, (r < 0.0) != (b < 0.0));
                    }
                }
            }
            case 32u: { // ModPow2 (floored remainder by constant power of two in imm_f32)
                let a = stack[sp - 1u];
                let c = ins.imm_f32;
                let q = a / c;
                if (is_finite_f32(a) && !is_finite_f32(q)) {
                    stack[sp - 1u] = 0.0;
                } else if (a < 0.0 && q == 0.0) {
                    stack[sp - 1u] = a + c;
                } else {
                    stack[sp - 1u] = a - c * floor(q);
                }
            }
            case 34u: { // BitOr
                sp -= 1u;
                let a = stack[sp - 1u];
                let b = stack[sp];
                if (!is_finite_f32(a) || !is_finite_f32(b)) {
                    stack[sp - 1u] = nan_f32();
                } else if (a >= 0.0 && b >= 0.0 && a <= 4294967040.0 && b <= 4294967040.0) {
                    stack[sp - 1u] = f32(u32(a) | u32(b));
                } else if (a >= -2147483648.0 && a <= 2147483520.0 && b >= -2147483648.0 && b <= 2147483520.0) {
                    stack[sp - 1u] = f32(i32(a) | i32(b));
                } else {
                    stack[sp - 1u] = nan_f32();
                }
            }
            case 35u: { // BitNot
                let x = stack[sp - 1u];
                stack[sp - 1u] = select(select(0.0, 1.0, x == 0.0), nan_f32(), is_nan_f32(x));
            }
            case 36u: { // Log1p
                let x = stack[sp - 1u];
                if (is_nan_f32(x) || x <= -1.0) {
                    stack[sp - 1u] = nan_f32();
                } else if (!is_finite_f32(x)) {
                    stack[sp - 1u] = x;
                } else {
                    let u = 1.0 + x;
                    stack[sp - 1u] = select(log(u) * (x / (u - 1.0)), x, u == 1.0);
                }
            }
            case 37u: { // Expm1
                let x = stack[sp - 1u];
                if (is_nan_f32(x)) {
                    stack[sp - 1u] = nan_f32();
                } else if (abs(x) < 1e-4) {
                    stack[sp - 1u] = x + 0.5 * x * x;
                } else {
                    stack[sp - 1u] = exp(x) - 1.0;
                }
            }
            case 38u: { // Sign
                let x = stack[sp - 1u];
                if (is_nan_f32(x)) {
                    stack[sp - 1u] = nan_f32();
                } else if (x > 0.0) {
                    stack[sp - 1u] = 1.0;
                } else if (x < 0.0) {
                    stack[sp - 1u] = -1.0;
                } else {
                    stack[sp - 1u] = 0.0;
                }
            }
            case 39u: { // Arcsin
                let x = stack[sp - 1u];
                if (is_nan_f32(x) || x < -1.0 || x > 1.0) {
                    stack[sp - 1u] = nan_f32();
                } else {
                    stack[sp - 1u] = asin(x);
                }
            }
            case 40u: { // Arccos
                let x = stack[sp - 1u];
                if (is_nan_f32(x) || x < -1.0 || x > 1.0) {
                    stack[sp - 1u] = nan_f32();
                } else {
                    stack[sp - 1u] = acos(x);
                }
            }
            case 41u: { // Arctan
                stack[sp - 1u] = atan(stack[sp - 1u]);
            }
            case 43u: { // Sinh
                stack[sp - 1u] = sinh(stack[sp - 1u]);
            }
            case 44u: { // Cosh
                stack[sp - 1u] = cosh(stack[sp - 1u]);
            }
            case 45u: { // Tanh
                stack[sp - 1u] = tanh(stack[sp - 1u]);
            }
            case 46u: { // Trunc
                stack[sp - 1u] = trunc(stack[sp - 1u]);
            }
            case 47u: { // BitXor
                sp -= 1u;
                let a = stack[sp - 1u];
                let b = stack[sp];
                if (!is_finite_f32(a) || !is_finite_f32(b)) {
                    stack[sp - 1u] = nan_f32();
                } else if (a >= 0.0 && b >= 0.0 && a <= 4294967040.0 && b <= 4294967040.0) {
                    stack[sp - 1u] = f32(u32(a) ^ u32(b));
                } else if (a >= -2147483648.0 && a <= 2147483520.0 && b >= -2147483648.0 && b <= 2147483520.0) {
                    stack[sp - 1u] = f32(i32(a) ^ i32(b));
                } else {
                    stack[sp - 1u] = nan_f32();
                }
            }
            case 48u: { // BitNotInt
                let x = stack[sp - 1u];
                if (!is_finite_f32(x)) {
                    stack[sp - 1u] = nan_f32();
                } else if (x >= -2147483648.0 && x <= 2147483520.0) {
                    stack[sp - 1u] = f32(~i32(x));
                } else if (x >= 0.0 && x <= 4294967040.0) {
                    stack[sp - 1u] = f32(bitcast<i32>(~u32(x)));
                } else {
                    stack[sp - 1u] = nan_f32();
                }
            }
            case 49u: { // Shl
                sp -= 1u;
                let a = stack[sp - 1u];
                let b = stack[sp];
                if (!is_finite_f32(a) || !is_finite_f32(b) || b < 0.0 || trunc(b) != b) {
                    stack[sp - 1u] = nan_f32();
                } else if (b >= 32.0) {
                    stack[sp - 1u] = select(nan_f32(), 0.0, a >= -2147483648.0 && a <= 4294967040.0);
                } else {
                    let k = u32(b);
                    if (a >= 0.0 && a <= 4294967040.0) {
                        stack[sp - 1u] = f32(u32(a) << k);
                    } else if (a >= -2147483648.0 && a < 0.0) {
                        stack[sp - 1u] = f32(i32(a) << k);
                    } else {
                        stack[sp - 1u] = nan_f32();
                    }
                }
            }
            case 50u: { // Shr
                sp -= 1u;
                let a = stack[sp - 1u];
                let b = stack[sp];
                if (!is_finite_f32(a) || !is_finite_f32(b) || b < 0.0 || trunc(b) != b) {
                    stack[sp - 1u] = nan_f32();
                } else if (b >= 32.0) {
                    if (a >= 0.0 && a <= 4294967040.0) {
                        stack[sp - 1u] = 0.0;
                    } else if (a >= -2147483648.0 && a < 0.0) {
                        stack[sp - 1u] = -1.0;
                    } else {
                        stack[sp - 1u] = nan_f32();
                    }
                } else {
                    let k = u32(b);
                    if (a >= 0.0 && a <= 4294967040.0) {
                        stack[sp - 1u] = f32(u32(a) >> k);
                    } else if (a >= -2147483648.0 && a < 0.0) {
                        stack[sp - 1u] = f32(i32(a) >> k);
                    } else {
                        stack[sp - 1u] = nan_f32();
                    }
                }
            }
            case 51u: { // Bit
                sp -= 1u;
                let x = stack[sp - 1u];
                let kf = stack[sp];
                if (!is_finite_f32(x) || !is_finite_f32(kf) || kf < 0.0 || kf >= 32.0 || trunc(kf) != kf) {
                    stack[sp - 1u] = nan_f32();
                } else {
                    let bit = u32(kf);
                    if (x >= 0.0 && x <= 4294967040.0) {
                        stack[sp - 1u] = select(0.0, 1.0, ((u32(x) >> bit) & 1u) != 0u);
                    } else if (x >= -2147483648.0 && x < 0.0) {
                        stack[sp - 1u] = select(0.0, 1.0, ((i32(x) >> bit) & 1) != 0);
                    } else {
                        stack[sp - 1u] = nan_f32();
                    }
                }
            }
            case 52u: { // In
                let k = ins.imm_u32;
                let base_sp = sp - (k + 1u);
                let x = stack[base_sp];
                var res = select(0.0, nan_f32(), is_nan_f32(x));
                if (!is_nan_f32(x)) {
                    for (var j: u32 = 1u; j <= k; j++) {
                        if (x == stack[base_sp + j]) {
                            res = 1.0;
                            break;
                        }
                    }
                }
                sp = base_sp + 1u;
                stack[base_sp] = res;
            }
            default: {}
        }
    }

    if (sp == 0u) {
        return nan_f32();
    }
    return stack[sp - 1u];
}
