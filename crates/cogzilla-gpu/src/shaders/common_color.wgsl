// ---- Shared sRGB transfer & CIE LCH (D65) Saturation matching cogzilla-kernel::color_formula ----

fn srgb_to_lin(u: f32) -> f32 {
    if (u <= 0.04045) {
        return u * (1.0 / 12.92);
    }
    return pow((u + 0.055) * (1.0 / 1.055), 2.4);
}

fn srgb_u32_to_lin(u: u32) -> f32 {
    return srgb_to_lin(f32(u) * (1.0 / 255.0));
}

fn lin_to_srgb(u: f32) -> f32 {
    let c = clamp(u, 0.0, 1.0);
    if (c <= 0.0031308) {
        return c * 12.92;
    }
    return 1.055 * pow(c, 1.0 / 2.4) - 0.055;
}

/// Truncating linear-to-sRGB byte conversion (matches rio-tiler / cogzilla-kernel LCH saturation).
fn lin_to_srgb_u32(u: f32) -> u32 {
    // At the gamut limit f32 companding can produce 0.99999994 before truncation.
    if (u >= 1.0) {
        return 255u;
    }
    return u32(clamp(lin_to_srgb(u), 0.0, 1.0) * 255.0);
}

/// Rounding (`+ 0.5`) linear-to-sRGB byte conversion (matches OKLab shaded relief).
fn lin_to_srgb_u32_rounded(u: f32) -> u32 {
    return u32(clamp(lin_to_srgb(u) * 255.0 + 0.5, 0.0, 255.0));
}

fn lab_f(t: f32) -> f32 {
    if (t > 0.0088564516) {
        return pow(t, 1.0 / 3.0);
    }
    return 7.787037 * t + (16.0 / 116.0);
}

fn lab_f_inv(t: f32) -> f32 {
    if (t > 0.20689655) {
        return t * t * t;
    }
    return (t - (16.0 / 116.0)) * (1.0 / 7.787037);
}

fn apply_lch_sat(r: u32, g: u32, b: u32, sat: f32) -> vec3<u32> {
    let rl = srgb_to_lin(f32(r) * (1.0 / 255.0));
    let gl = srgb_to_lin(f32(g) * (1.0 / 255.0));
    let bl = srgb_to_lin(f32(b) * (1.0 / 255.0));

    let x = 0.4124564 * rl + 0.3575761 * gl + 0.1804375 * bl;
    let y = 0.2126729 * rl + 0.7151522 * gl + 0.0721750 * bl;
    let z = 0.0193339 * rl + 0.1191920 * gl + 0.9503041 * bl;

    let fx = lab_f(x * (1.0 / 0.95047));
    let fy = lab_f(y);
    let fz = lab_f(z * (1.0 / 1.08883));
    let a = 500.0 * (fx - fy) * sat;
    let b_lab = 200.0 * (fy - fz) * sat;

    let fx2 = fy + a * (1.0 / 500.0);
    let fz2 = fy - b_lab * (1.0 / 200.0);
    let x2 = 0.95047 * lab_f_inv(fx2);
    let y2 = lab_f_inv(fy);
    let z2 = 1.08883 * lab_f_inv(fz2);

    let rl2 = 3.2404542 * x2 - 1.5371385 * y2 - 0.4985314 * z2;
    let gl2 = -0.9692660 * x2 + 1.8760108 * y2 + 0.0415560 * z2;
    let bl2 = 0.0556434 * x2 - 0.2040259 * y2 + 1.0572252 * z2;

    return vec3<u32>(lin_to_srgb_u32(rl2), lin_to_srgb_u32(gl2), lin_to_srgb_u32(bl2));
}
