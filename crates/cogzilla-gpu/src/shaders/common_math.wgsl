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

// Same inclusive half-kernel tie as render/widened.rs::MIN_SIGNED_SHARE.
fn signed_kernel_valid(weight: f32, total: f32) -> bool {
    return weight >= (0.5 - 1e-6) * total && weight > 1e-6;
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

// Match RescaleSpec::apply_u8 before truncating. The rounded scale alone
// can map the exact end of a ramp to 254. Contours reserve slot zero.
fn rescale_byte(val: f32, start: f32, end: f32, scale: f32, offset: f32) -> u32 {
    if (start < end) {
        if (val <= start) { return u32(offset); }
        if (val >= end) { return 255u; }
    } else if (start > end) {
        if (val >= start) { return u32(offset); }
        if (val <= end) { return 255u; }
    } else {
        return u32(offset);
    }
    if (scale == 0.0) {
        // WGSL lacks f64, and Metal fast-math turns `a / b` into `a * rcp(b)` with flush-to-zero
        // on subnormals (`1.0 / 1.5e38 < FLT_MIN` flushes to 0). Shifting large endpoints down by
        // 2^-16 keeps both `hi - lo` finite and `1.0 / (hi - lo)` well above `FLT_MIN`.
        let shift = select(0, -16, max(abs(start), abs(end)) > 1e35);
        let lo = ldexp(start, shift);
        let hi = ldexp(end, shift);
        let v = ldexp(val, shift);
        let share = (v - lo) / (hi - lo);
        return u32(clamp(share, 0.0, 1.0) * (255.0 - offset) + offset);
    }
    return u32(clamp((val - start) * scale + offset, offset, 255.0));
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
