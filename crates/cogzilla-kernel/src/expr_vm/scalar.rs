/// Guarded tile-rendering division shared by scalar `Op::Div` and `bandmath` presets.
#[inline(always)]
pub(crate) fn tile_div(n: Scalar, d: Scalar) -> Scalar {
    if d.abs() < Scalar::from(DIV_EPSILON) { Scalar::NAN } else { n / d }
}

/// Shared post-quotient `ModPow2` remainder for scalar (`q = a / c`) and row (`q = a * c.recip()`).
#[inline(always)]
pub(super) fn mod_pow2_finish(a: Scalar, c: Scalar, q: Scalar) -> Scalar {
    if a.is_finite() && !q.is_finite() {
        0.0
    } else if a < 0.0 && q == 0.0 {
        a + c
    } else {
        a - c * q.floor()
    }
}

#[inline(always)]
pub(super) fn eval_pow(a: Scalar, b: Scalar) -> Scalar {
    if a.is_nan() || b.is_nan() {
        return Scalar::NAN;
    }
    if b == 0.0 {
        return 1.0;
    }
    if a == 0.0 && b < 0.0 {
        return Scalar::NAN;
    }
    // Invert first so a representable negative power survives intermediate squaring.
    if b.trunc() == b && b.abs() <= 16.0 {
        let mut n = b.abs() as u32;
        let mut base = if b < 0.0 { a.recip() } else { a };
        let mut acc = 1.0 as Scalar;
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
pub(super) fn eval_bit_binary(
    a: Scalar,
    b: Scalar,
    op_u: impl FnOnce(u32, u32) -> u32,
    op_i: impl FnOnce(i32, i32) -> i32,
) -> Scalar {
    if !a.is_finite() || !b.is_finite() {
        return Scalar::NAN;
    }
    if a >= 0.0 && b >= 0.0 && a < 4_294_967_296.0 && b < 4_294_967_296.0 {
        op_u(a as u32, b as u32) as Scalar
    } else if (-2_147_483_648.0..2_147_483_648.0).contains(&a)
        && (-2_147_483_648.0..2_147_483_648.0).contains(&b)
    {
        op_i(a as i32, b as i32) as Scalar
    } else {
        Scalar::NAN
    }
}

#[inline(always)]
pub(super) fn eval_bit_not_int(x: Scalar) -> Scalar {
    if !x.is_finite() {
        return Scalar::NAN;
    }
    if (-2_147_483_648.0..2_147_483_648.0).contains(&x) {
        !(x as i32) as Scalar
    } else if (0.0..4_294_967_296.0).contains(&x) {
        (!(x as u32) as i32) as Scalar
    } else {
        Scalar::NAN
    }
}

#[inline(always)]
pub(super) fn eval_shl(a: Scalar, b: Scalar) -> Scalar {
    if !a.is_finite() || !b.is_finite() || b < 0.0 || b.fract() != 0.0 {
        return Scalar::NAN;
    }
    if b >= 32.0 {
        return if (-2_147_483_648.0..4_294_967_296.0).contains(&a) {
            0.0
        } else {
            Scalar::NAN
        };
    }
    let k = b as u32;
    if (0.0..4_294_967_296.0).contains(&a) {
        (a as u32).wrapping_shl(k) as Scalar
    } else if (-2_147_483_648.0..0.0).contains(&a) {
        (a as i32).wrapping_shl(k) as Scalar
    } else {
        Scalar::NAN
    }
}

#[inline(always)]
pub(super) fn eval_shr(a: Scalar, b: Scalar) -> Scalar {
    if !a.is_finite() || !b.is_finite() || b < 0.0 || b.fract() != 0.0 {
        return Scalar::NAN;
    }
    if b >= 32.0 {
        return if (0.0..4_294_967_296.0).contains(&a) {
            0.0
        } else if (-2_147_483_648.0..0.0).contains(&a) {
            -1.0
        } else {
            Scalar::NAN
        };
    }
    let k = b as u32;
    if (0.0..4_294_967_296.0).contains(&a) {
        (a as u32).wrapping_shr(k) as Scalar
    } else if (-2_147_483_648.0..0.0).contains(&a) {
        (a as i32).wrapping_shr(k) as Scalar
    } else {
        Scalar::NAN
    }
}

#[inline(always)]
pub(super) fn eval_bit(x: Scalar, k: Scalar) -> Scalar {
    if !x.is_finite() || !k.is_finite() || !(0.0..32.0).contains(&k) || k.fract() != 0.0 {
        return Scalar::NAN;
    }
    let bit = k as u32;
    if (0.0..4_294_967_296.0).contains(&x) {
        if (((x as u32) >> bit) & 1) != 0 { 1.0 } else { 0.0 }
    } else if (-2_147_483_648.0..0.0).contains(&x) {
        if (((x as i32) >> bit) & 1) != 0 { 1.0 } else { 0.0 }
    } else {
        Scalar::NAN
    }
}

#[inline(always)]
pub(super) fn eval_ops_scalar(
    ops: &[Op],
    get_band: impl Fn(u8) -> Scalar,
    get_stage: impl Fn(u8) -> Scalar,
) -> Scalar {
    let mut stack = [0.0 as Scalar; MAX_VM_STACK];
    let mut sp = 0usize;
    for &op in ops {
        match op {
            Op::PushConst(c) => {
                stack[sp] = Scalar::from(c);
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
                let c = Scalar::from(c);
                let a = stack[sp - 1];
                stack[sp - 1] = mod_pow2_finish(a, c, a / c);
            }
            Op::Mod => {
                sp -= 1;
                let a = stack[sp - 1];
                let b = stack[sp];
                stack[sp - 1] = if a.is_nan() || b.is_nan() || b.abs() < Scalar::from(DIV_EPSILON) {
                    Scalar::NAN
                } else {
                    let r = a % b;
                    if r == 0.0 {
                        (0.0 as Scalar).copysign(b)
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
                stack[sp - 1] = eval_pow(a, b);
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
                    Scalar::NAN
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
                let mut res = if x.is_nan() { Scalar::NAN } else { 0.0 };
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
                stack[sp - 1] = if x > 0.0 { x.log10() } else { Scalar::NAN };
            }
            Op::Ln => {
                let x = stack[sp - 1];
                stack[sp - 1] = if x > 0.0 { x.ln() } else { Scalar::NAN };
            }
            Op::Log2 => {
                let x = stack[sp - 1];
                stack[sp - 1] = if x > 0.0 { x.log2() } else { Scalar::NAN };
            }
            Op::Log1p => {
                let x = stack[sp - 1];
                stack[sp - 1] = if x > -1.0 { x.ln_1p() } else { Scalar::NAN };
            }
            Op::Db => {
                stack[sp - 1] = db_from_power(stack[sp - 1]);
            }
            Op::Exp => {
                stack[sp - 1] = stack[sp - 1].exp();
            }
            Op::Expm1 => {
                stack[sp - 1] = stack[sp - 1].exp_m1();
            }
            Op::Sqrt => {
                let x = stack[sp - 1];
                stack[sp - 1] = if x >= 0.0 { x.sqrt() } else { Scalar::NAN };
            }
            Op::Abs => {
                stack[sp - 1] = stack[sp - 1].abs();
            }
            Op::Sign => {
                let x = stack[sp - 1];
                stack[sp - 1] = if x.is_nan() {
                    Scalar::NAN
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
                stack[sp - 1] = if (-1.0..=1.0).contains(&x) { x.asin() } else { Scalar::NAN };
            }
            Op::Arccos => {
                let x = stack[sp - 1];
                stack[sp - 1] = if (-1.0..=1.0).contains(&x) { x.acos() } else { Scalar::NAN };
            }
            Op::Arctan => {
                stack[sp - 1] = stack[sp - 1].atan();
            }
            Op::Arctan2 => {
                sp -= 1;
                let a = stack[sp - 1];
                let b = stack[sp];
                stack[sp - 1] = if a.is_nan() || b.is_nan() { Scalar::NAN } else { a.atan2(b) };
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
                    Scalar::NAN
                } else {
                    a.min(b)
                };
            }
            Op::Max => {
                sp -= 1;
                let a = stack[sp - 1];
                let b = stack[sp];
                stack[sp - 1] = if a.is_nan() || b.is_nan() {
                    Scalar::NAN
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
                    Scalar::NAN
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
                    Scalar::NAN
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
                    Scalar::NAN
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
                let mut tmp = [0.0 as Scalar; MAX_EXPR_BANDS];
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
                    Scalar::NAN
                } else {
                    let slice = &mut tmp[..k];
                    slice.sort_unstable_by(Scalar::total_cmp);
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
                    sum += f64::from(v);
                }
                sp = base + 1;
                stack[base] = if has_nan || k == 0 {
                    Scalar::NAN
                } else if k == 1 {
                    0.0
                } else {
                    let mean = sum / (k as f64);
                    let mut sq = 0.0f64;
                    for i in 0..k {
                        let d = f64::from(stack[base + i]) - mean;
                        sq += d * d;
                    }
                    let var = sq / (k as f64);
                    if matches!(op, Op::Std(_)) {
                        var.sqrt() as Scalar
                    } else {
                        var as Scalar
                    }
                };
            }
        }
    }
    if sp > 0 { stack[sp - 1] } else { Scalar::NAN }
}

