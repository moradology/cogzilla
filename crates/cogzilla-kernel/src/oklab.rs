//! Perceptual OKLab color-space conversion, interpolation, and radial linear-sRGB gamut clipping.

#[inline(always)]
pub fn srgb_to_linear_ch(u: u8) -> f32 {
    let c = (u as f32) * (1.0 / 255.0);
    if c <= 0.04045 {
        c * (1.0 / 12.92)
    } else {
        ((c + 0.055) * (1.0 / 1.055)).powf(2.4)
    }
}

#[inline(always)]
pub fn linear_to_srgb_ch(c: f32) -> u8 {
    let c = c.clamp(0.0, 1.0);
    let s = if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0 + 0.5).clamp(0.0, 255.0) as u8
}

/// Convert an sRGB triple `[r, g, b]` into OKLab `[L, a, b]`.
#[inline(always)]
#[allow(clippy::excessive_precision)]
pub fn srgb_to_oklab(rgb: [u8; 3]) -> [f32; 3] {
    let lr = srgb_to_linear_ch(rgb[0]);
    let lg = srgb_to_linear_ch(rgb[1]);
    let lb = srgb_to_linear_ch(rgb[2]);

    let l = 0.4122214708 * lr + 0.5363325363 * lg + 0.0514459929 * lb;
    let m = 0.2119034982 * lr + 0.6806995451 * lg + 0.1073969566 * lb;
    let s = 0.0883024619 * lr + 0.2817188376 * lg + 0.6299787005 * lb;

    let l_ = l.max(0.0).cbrt();
    let m_ = m.max(0.0).cbrt();
    let s_ = s.max(0.0).cbrt();

    [
        0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
        1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
        0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_,
    ]
}

/// Convert OKLab `[L, a, b]` back to sRGB `[r, g, b]` with radial linear-sRGB gamut clipping
/// toward neutral gray `g_gray = L^3` so out-of-gamut interpolations preserve hue and lightness.
#[inline(always)]
#[allow(clippy::excessive_precision)]
pub fn oklab_to_srgb(lab: [f32; 3]) -> [u8; 3] {
    let l_ok = lab[0].clamp(0.0, 1.0);
    let a_ok = lab[1];
    let b_ok = lab[2];

    let l_p = l_ok + 0.3963377774 * a_ok + 0.2158037573 * b_ok;
    let m_p = l_ok - 0.1055613458 * a_ok - 0.0638541728 * b_ok;
    let s_p = l_ok - 0.0894841775 * a_ok - 1.2914855480 * b_ok;

    let l3 = l_p * l_p * l_p;
    let m3 = m_p * m_p * m_p;
    let s3 = s_p * s_p * s_p;

    let mut or = 4.0767416621 * l3 - 3.3077115913 * m3 + 0.2309699292 * s3;
    let mut og = -1.2684380046 * l3 + 2.6097574011 * m3 - 0.3413193965 * s3;
    let mut ob = -0.0041960863 * l3 - 0.7034186147 * m3 + 1.7076147010 * s3;

    // Radial linear-sRGB gamut clip toward neutral gray at target lightness L.
    let g_gray = (l_ok * l_ok * l_ok).clamp(0.0, 1.0);
    let mut t = 1.0f32;
    for c in [or, og, ob] {
        if c < 0.0 {
            let denom = (g_gray - c).max(1e-6);
            t = t.min(g_gray / denom);
        } else if c > 1.0 {
            let denom = (c - g_gray).max(1e-6);
            t = t.min((1.0 - g_gray) / denom);
        }
    }
    if t < 1.0 {
        let t = t.max(0.0);
        or = g_gray + t * (or - g_gray);
        og = g_gray + t * (og - g_gray);
        ob = g_gray + t * (ob - g_gray);
    }

    [
        linear_to_srgb_ch(or),
        linear_to_srgb_ch(og),
        linear_to_srgb_ch(ob),
    ]
}

/// Linearly interpolate two RGBA8 stops in perceptual OKLab space (and linearly in alpha).
#[inline(always)]
pub fn lerp_oklab_rgba(c0: [u8; 4], c1: [u8; 4], t: f32) -> [u8; 4] {
    let t = t.clamp(0.0, 1.0);
    if t <= 0.0 {
        return c0;
    }
    if t >= 1.0 {
        return c1;
    }
    let lab0 = srgb_to_oklab([c0[0], c0[1], c0[2]]);
    let lab1 = srgb_to_oklab([c1[0], c1[1], c1[2]]);
    let rgb = oklab_to_srgb([
        lab0[0] + t * (lab1[0] - lab0[0]),
        lab0[1] + t * (lab1[1] - lab0[1]),
        lab0[2] + t * (lab1[2] - lab0[2]),
    ]);
    let a = (c0[3] as f32 + t * (c1[3] as f32 - c0[3] as f32))
        .round()
        .clamp(0.0, 255.0) as u8;
    [rgb[0], rgb[1], rgb[2], a]
}
