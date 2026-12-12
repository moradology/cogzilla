//! Shared OKLab colour math (Björn Ottosson's OKLab) with radial linear-sRGB gamut clipping.
//!
//! Used by hillshade modulation (`render::dem`), perceptual 1D linear colormaps
//! ([`crate::colormap::ColormapSpace::Oklab`]), and 2D bivariate colormaps ([`crate::colormap2d`]).

use std::sync::OnceLock;

/// Exact 256-entry sRGB byte -> linear `f32` lookup table (1 KiB, lazily initialized once).
#[inline(always)]
pub(crate) fn srgb_to_linear_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut t = [0.0f32; 256];
        for (i, slot) in t.iter_mut().enumerate() {
            let c = (i as f32) * (1.0 / 255.0);
            *slot = if c <= 0.04045 {
                c * (1.0 / 12.92)
            } else {
                ((c + 0.055) * (1.0 / 1.055)).powf(2.4)
            };
        }
        t
    })
}

/// Exact gather-free linear `[0, 1]` -> sRGB `u8` encoder.
///
/// Uses the exact linear toe for `c <= 0.0031308`. Above the toe, evaluates a degree-5 Chebyshev
/// polynomial in `t = c.sqrt().sqrt()` (`c^(1/4)`) approximating `255 * (1.055 * t^(5/3) - 0.055)`
/// with max error `< 0.00235` byte across all 70.4M nonlinear `f32` inputs in `[0.0031308, 1.0]`.
/// When `a = P(t) + 0.5` is more than `1/256` away from an integer boundary (~99.2% of floats),
/// truncation is guaranteed 0-LSB identical to the exact `powf(1/2.4)` encoder; otherwise falls
/// back to the exact `powf` formula.
#[cold]
#[inline(never)]
pub(crate) fn linear_to_srgb_ch_exact(c: f32) -> u8 {
    let s = 1.055 * c.powf(1.0 / 2.4) - 0.055;
    (s * 255.0 + 0.5).clamp(0.0, 255.0) as u8
}

#[inline(always)]
#[allow(clippy::excessive_precision)]
pub(crate) fn linear_to_srgb_ch(c: f32) -> u8 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.0031308 {
        return (c * (12.92 * 255.0) + 0.5).clamp(0.0, 255.0) as u8;
    }
    let t = c.sqrt().sqrt();
    let p = ((((-16.134_857_177_7 * t + 69.987_907_409_7) * t - 142.735_229_492_2) * t
        + 317.617_462_158_2)
        * t
        + 41.968_143_463_1)
        * t
        - 15.704_491_615_3;
    let a = p + 0.5;
    if (a - a.round()).abs() > (1.0 / 256.0) {
        a.clamp(0.0, 255.0) as u8
    } else {
        linear_to_srgb_ch_exact(c)
    }
}

/// Fast cube root for `x` in `[0, 1]` (OKLab LMS domain) using IEEE-754 bit-level initial guess +
/// 2 Halley iterations (<= 4 ULPs vs `powf(1/3)` across all 256^3 sRGB triples, zero `libm::powf`).
#[inline(always)]
pub(crate) fn fast_cbrt_nonneg_f32(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    let mut y = f32::from_bits(x.to_bits() / 3 + 0x2a51_7d47);
    let y3 = y * y * y;
    y *= (y3 + 2.0 * x) / (2.0 * y3 + x);
    let y3 = y * y * y;
    y * ((y3 + 2.0 * x) / (2.0 * y3 + x))
}

/// Convert sRGB bytes to OKLab `[L, a, b]`.
#[inline(always)]
#[allow(clippy::excessive_precision)]
pub fn srgb_to_oklab(rgb: [u8; 3]) -> [f32; 3] {
    let s2l = srgb_to_linear_lut();
    let lr = s2l[usize::from(rgb[0])];
    let lg = s2l[usize::from(rgb[1])];
    let lb = s2l[usize::from(rgb[2])];

    let l_ = fast_cbrt_nonneg_f32(0.4122214708 * lr + 0.5363325363 * lg + 0.0514459929 * lb);
    let m_ = fast_cbrt_nonneg_f32(0.2119034982 * lr + 0.6806995451 * lg + 0.1073969566 * lb);
    let s_ = fast_cbrt_nonneg_f32(0.0883024619 * lr + 0.2817188376 * lg + 0.6299787005 * lb);

    [
        0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
        1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
        0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_,
    ]
}

/// Pre-multiply OKLab `(a, b)` into the `(dl, dm, ds)` LMS offsets used by [`oklab_plan_to_srgb`].
#[inline(always)]
#[allow(clippy::excessive_precision)]
fn ab_to_lms_offsets(a: f32, b: f32) -> [f32; 3] {
    [
        0.3963377774 * a + 0.2158037573 * b,
        -0.1055613458 * a - 0.0638541728 * b,
        -0.0894841775 * a - 1.2914855480 * b,
    ]
}

/// Convert an sRGB triple into `[l_ok, dl, dm, ds]` where `dl/dm/ds` are the pre-multiplied
/// OKLab `(a, b)` offsets for inverse LMS reconstruction.
#[inline(always)]
pub(crate) fn srgb_to_oklab_plan(rgb: [u8; 3]) -> [f32; 4] {
    let [l, a, b] = srgb_to_oklab(rgb);
    let [dl, dm, ds] = ab_to_lms_offsets(a, b);
    [l, dl, dm, ds]
}

/// Reconstruct sRGB from a modulated OKLab lightness `l_new` and pre-multiplied `(dl, dm, ds)`
/// chroma offsets, with smooth radial linear-sRGB gamut preservation.
#[inline(always)]
#[allow(clippy::excessive_precision)]
pub(crate) fn oklab_plan_to_srgb(l_new: f32, dl: f32, dm: f32, ds: f32) -> [u8; 3] {
    let l_p = l_new + dl;
    let m_p = l_new + dm;
    let s_p = l_new + ds;

    let l3 = l_p * l_p * l_p;
    let m3 = m_p * m_p * m_p;
    let s3 = s_p * s_p * s_p;

    let mut or = 4.0767416621 * l3 - 3.3077115913 * m3 + 0.2309699292 * s3;
    let mut og = -1.2684380046 * l3 + 2.6097574011 * m3 - 0.3413193965 * s3;
    let mut ob = -0.0041960863 * l3 - 0.7034186147 * m3 + 1.7076147010 * s3;

    // Radial linear-sRGB gamut clip toward neutral gray at the target lightness L'.
    // Only min(r,g,b) can tighten the lower face (< 0) and only max(r,g,b) can tighten (> 1).
    let g_gray = (l_new * l_new * l_new).clamp(0.0, 1.0);
    let mut t = 1.0f32;
    let c_min = or.min(og).min(ob);
    if c_min < 0.0 {
        t = t.min(g_gray / (g_gray - c_min).max(1e-6));
    }
    let c_max = or.max(og).max(ob);
    if c_max > 1.0 {
        t = t.min((1.0 - g_gray) / (c_max - g_gray).max(1e-6));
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

/// Convert OKLab `[L, a, b]` to gamut-clipped sRGB bytes.
pub fn oklab_to_srgb(lab: [f32; 3]) -> [u8; 3] {
    let [l, a, b] = lab;
    let [dl, dm, ds] = ab_to_lms_offsets(a, b);
    oklab_plan_to_srgb(l, dl, dm, ds)
}

/// Interpolate two straight-alpha RGBA colours in OKLab (alpha linearly) at `t ∈ [0, 1]`.
pub fn lerp_oklab_rgba(c0: [u8; 4], c1: [u8; 4], t: f32) -> [u8; 4] {
    let p = srgb_to_oklab([c0[0], c0[1], c0[2]]);
    let q = srgb_to_oklab([c1[0], c1[1], c1[2]]);
    let [r, g, b] = oklab_to_srgb(std::array::from_fn(|k| p[k] + t * (q[k] - p[k])));
    let a = f32::from(c0[3]) + t * (f32::from(c1[3]) - f32::from(c0[3]));
    [r, g, b, a.round().clamp(0.0, 255.0) as u8]
}
