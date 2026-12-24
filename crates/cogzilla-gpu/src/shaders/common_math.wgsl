const PI: f32 = 3.14159265358979323846;

fn nan_f32() -> f32 {
    return bitcast<f32>(0x7fc00000u);
}

fn is_nan_f32(v: f32) -> bool {
    let bits = bitcast<u32>(v);
    return ((bits & 0x7f800000u) == 0x7f800000u) && ((bits & 0x007fffffu) != 0u);
}

fn is_finite_f32(v: f32) -> bool {
    let bits = bitcast<u32>(v);
    return (bits & 0x7f800000u) != 0x7f800000u;
}

// Rounding allowance on a valid-weight share. Same as ResampleFloat::SHARE_TOL for f32.
const SHARE_TOL: f32 = 1e-6;

// Same inclusive half-kernel tie as ResampleFloat::MIN_SIGNED_SHARE.
fn signed_kernel_valid(weight: f32, total: f32) -> bool {
    return weight >= (0.5 - SHARE_TOL) * total && weight > 1e-6;
}

// Same as render/widened.rs::positive_share_valid. At an exact half, where rounding must not
// decide, the source pixel under the sample point does, as in GDAL.
fn positive_kernel_valid(weight: f32, total: f32, centre: f32) -> bool {
    let excess = weight - 0.5 * total;
    let tol = SHARE_TOL * total;
    return weight > 1e-6 && (excess > tol || (excess >= -tol && !is_nan_f32(centre)));
}

// Scale before subtraction/squaring, using a power of two so adjacent
// floats stay distinct. Leave ordinary data untouched and bound scaled
// magnitudes below 2^25 even when the raw inputs approach f32::MAX.
fn moment_scale(magnitude: f32) -> f32 {
    let exponent = bitcast<u32>(magnitude) >> 23u;
    return bitcast<f32>((max(exponent, 151u) - 24u) << 23u);
}

fn cubic_weights(t: f32) -> vec4<f32> {
    let t2 = t * t;
    let t3 = t2 * t;
    return vec4<f32>(
        (-0.5 * t3) + t2 - (0.5 * t),
        (1.5 * t3) - (2.5 * t2) + 1.0,
        (-1.5 * t3) + (2.0 * t2) + (0.5 * t),
        (0.5 * t3) - (0.5 * t2),
    );
}

fn lanczos3_weight(x: f32) -> f32 {
    let ax = abs(x);
    if (ax < 1e-6) {
        return 1.0;
    }
    if (ax == 1.0 || ax == 2.0 || ax >= 3.0) {
        return 0.0;
    }
    let px = PI * ax;
    let px3 = px * (1.0 / 3.0);
    return (sin(px) / px) * (sin(px3) / px3);
}

/// GDAL widened convolution kernel radius (0 = Bilinear, 1 = Cubic, 2 = Lanczos3).
fn conv_kernel_radius(mode: u32) -> f32 {
    if (mode == 0u) {
        return 1.0;
    } else if (mode == 1u) {
        return 2.0;
    } else if (mode == 2u) {
        return 3.0;
    }
    return 0.0;
}

/// GDAL widened convolution kernel weight at normalized distance `x` (0 = Bilinear, 1 = Cubic, 2 = Lanczos3).
fn conv_kernel_weight(mode: u32, x: f32) -> f32 {
    let ax = abs(x);
    if (mode == 0u) {
        return max(1.0 - ax, 0.0);
    } else if (mode == 1u) {
        if (ax < 1.0) {
            return (1.5 * ax - 2.5) * ax * ax + 1.0;
        } else if (ax < 2.0) {
            return ((-0.5 * ax + 2.5) * ax - 4.0) * ax + 2.0;
        }
        return 0.0;
    } else if (mode == 2u) {
        return lanczos3_weight(ax);
    }
    return 0.0;
}

// Identity that optimizers cannot see through. Without it, value-unsafe rewrites (NIR on
// Lavapipe, Metal fast-math) simplify the error terms below to zero. The `select` never fires:
// no arithmetic here produces that signalling-NaN bit pattern.
fn opaque_f32(v: f32) -> f32 {
    let bits = bitcast<u32>(v);
    return bitcast<f32>(select(bits, 0u, bits == 0x7f800001u));
}

// `x - y` as an unevaluated (high, low) pair (Knuth TwoDiff), with the tail rounded to the
// last `f64` place of the high part because the CPU forms this difference in `f64`. Adding and
// removing `1.5 * 2^(exponent(s) - 29)` does that rounding.
fn two_diff(x: f32, y: f32) -> vec2<f32> {
    let s = opaque_f32(x - y);
    let y_virtual = opaque_f32(x - s);
    let x_virtual = opaque_f32(s + y_virtual);
    var tail = opaque_f32(x - x_virtual) + opaque_f32(y_virtual - y);
    let unit = bitcast<f32>(bitcast<u32>(s) & 0x7f800000u) * (1.0 / 536870912.0);
    let anchor = 1.5 * unit;
    if (abs(tail) < 0.5 * unit) {
        tail = opaque_f32(anchor + tail) - anchor;
    }
    return vec2<f32>(s, tail);
}

// Double-float `d * c` for an integer `c <= 255`. The 12-bit mask split keeps both partial
// products exact. `fma` recovers the rounding error where it is fused; where it degrades to
// `a * b + c` (returning 0.0), FastTwoSum of the partial products does.
fn mul_dd(d: vec2<f32>, c: f32) -> vec2<f32> {
    let hi = bitcast<f32>(bitcast<u32>(d.x) & 0xfffff000u);
    let lo = d.x - hi;
    let p1 = hi * c;
    let p2 = lo * c;
    let p = opaque_f32(p1 + p2);
    let err_fma = fma(d.x, c, -p);
    let err_fts = p2 - opaque_f32(p - p1);
    let err = select(err_fts, err_fma, err_fma != 0.0);
    return vec2<f32>(p, err + d.y * c);
}

// `x >= y` for non-negative double-floats. The high parts are within 2x of each other on the
// last branch, so their difference is exact (Sterbenz).
fn ge_dd_safe(x: vec2<f32>, y: vec2<f32>) -> bool {
    if (x.x > 2.0 * y.x) { return true; }
    if (y.x > 2.0 * x.x) { return false; }
    return (x.x - y.x) >= (y.y - x.y);
}

// Match RescaleSpec::apply_u8 (`f64`, division last). A rounded `f32` reciprocal drops a byte
// at exact integer boundaries, so the quotient is only an estimate that double-float products
// then correct. `scale` is unused. Contours pass `offset = 1.0` to reserve slot zero.
fn rescale_byte(val: f32, start: f32, end: f32, scale: f32, offset: f32) -> u32 {
    if (start < end) {
        if (!(val > start)) { return u32(offset); }
        if (val >= end) { return 255u; }
    } else if (start > end) {
        if (!(val < start)) { return u32(offset); }
        if (val <= end) { return 255u; }
    } else {
        return u32(offset);
    }
    if (!is_finite_f32(start) || !is_finite_f32(end)) {
        return u32(offset);
    }
    // Power-of-two scaling keeps significands intact while keeping `255 * span` finite and
    // the error terms of tiny ramps above the flush-to-zero threshold.
    let mag = max(abs(start), abs(end));
    let shift = select(select(0, 64, mag < 1e-30), -16, mag > 1e34);
    let lo = ldexp(start, shift);
    let hi = ldexp(end, shift);
    let v = ldexp(val, shift);
    var a: vec2<f32>;
    var b: vec2<f32>;
    if (start < end) {
        a = two_diff(v, lo);
        b = two_diff(hi, lo);
    } else {
        a = two_diff(lo, v);
        b = two_diff(lo, hi);
    }
    let rng = 255.0 - offset;
    let max_q = 255u - u32(offset);
    let num = mul_dd(a, rng);
    var q = u32(clamp(floor(num.x / b.x), 0.0, rng));
    if (q < max_q && ge_dd_safe(num, mul_dd(b, f32(q + 1u)))) {
        q += 1u;
    }
    if (q > 0u && !ge_dd_safe(num, mul_dd(b, f32(q)))) {
        q -= 1u;
    }
    return q + u32(offset);
}

fn rescale_u8(val: f32, start: f32, end: f32, scale: f32) -> u32 {
    return rescale_byte(val, start, end, scale, 0.0);
}

/// Quantize a scalar value to an indexed PNG palette slot (0 = transparent nodata, 1..=255 =
/// palette entries merged at `nodata_merged`, matching `cogzilla_kernel::colormap::build_nodata_plte`).
fn quantize_nodata_indexed_u8(
    val: f32,
    rescale_min: f32,
    rescale_max: f32,
    inv_range_255: f32,
    nodata_merged: u32,
) -> u32 {
    let idx = rescale_u8(val, rescale_min, rescale_max, inv_range_255);
    return idx + u32(idx < nodata_merged);
}
