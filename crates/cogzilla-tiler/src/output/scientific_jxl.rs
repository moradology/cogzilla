//! Integer scientific JXL data and straight alpha from band-major f32 planes.

use cogzilla_codec::CodecError;
use cogzilla_codec::jxl_encode::{
    AlphaMode, JxlBitDepth, JxlEncodeOptions, JxlPlanes, encode_jxl_planes,
};

pub(crate) enum IntegerDepth {
    U8,
    U16,
}

pub(crate) fn encode_integer_planes(
    bands: &[&[f32]],
    (w, h): (u32, u32),
    depth: IntegerDepth,
    alpha: Option<&[f32]>,
    return_mask: bool,
    nodata: Option<f64>,
) -> Result<Vec<u8>, CodecError> {
    let pixels = (w as usize).checked_mul(h as usize);
    if pixels.is_none_or(|n| {
        n == 0
            || bands.is_empty()
            || bands.iter().any(|b| b.len() != n)
            || alpha.is_some_and(|a| a.len() != n)
    }) {
        return Err(CodecError::Jxl(
            "invalid scientific JXL plane dimensions".into(),
        ));
    }
    let nodata = nodata.filter(|v| v.is_finite()).unwrap_or_default();
    match depth {
        IntegerDepth::U8 => {
            let (planes, opts) = convert(bands, alpha, return_mask, nodata, u8::MAX.into(), |v| {
                v as u8
            });
            let refs: Vec<_> = planes.iter().map(Vec::as_slice).collect();
            encode_jxl_planes(JxlPlanes::U8(&refs), w, h, JxlBitDepth::Uint8, opts)
        }
        IntegerDepth::U16 => {
            let (planes, opts) = convert(bands, alpha, return_mask, nodata, u16::MAX, |v| v);
            let refs: Vec<_> = planes.iter().map(Vec::as_slice).collect();
            encode_jxl_planes(JxlPlanes::U16(&refs), w, h, JxlBitDepth::Uint16, opts)
        }
    }
}

fn convert<T: Copy>(
    bands: &[&[f32]],
    alpha: Option<&[f32]>,
    return_mask: bool,
    nodata: f64,
    max: u16,
    pack: impl Fn(u16) -> T,
) -> (Vec<Vec<T>>, JxlEncodeOptions) {
    let pixels = bands[0].len();
    let fill = pack(nodata.round().clamp(0.0, f64::from(max)) as u16);
    let mut data: Vec<_> = bands.iter().map(|_| Vec::with_capacity(pixels)).collect();
    let mut mask = Vec::new();
    let mut opts = JxlEncodeOptions::lossless();
    for i in 0..pixels {
        let coverage = alpha.map_or(255.0, |a| a[i]);
        let a = if coverage.is_finite() && bands.iter().any(|b| b[i].is_finite()) {
            (f64::from(coverage.clamp(0.0, 255.0)) * (f64::from(max) / 255.0)).round() as u16
        } else {
            0
        };
        if return_mask {
            mask.push(pack(a));
            if a < max {
                opts = opts.with_alpha(AlphaMode::Trailing);
            }
        }
        for (src, dst) in bands.iter().zip(&mut data) {
            let v = src[i];
            dst.push(if a == 0 || !v.is_finite() {
                fill
            } else {
                pack(v.round().clamp(0.0, f32::from(max)) as u16)
            });
        }
    }
    if opts.alpha() == AlphaMode::Trailing {
        data.push(mask);
    }
    (data, opts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fractional_coverage_and_mixed_validity_preserve_straight_samples() {
        let bands: &[&[f32]] = &[
            &[1.5, -1.0, 70000.0, f32::NAN, 9.0],
            &[f32::NAN, 3.0, 4.0, f32::INFINITY, 5.0],
        ];
        let alpha = [127.5, 255.0, 255.0, 255.0, f32::NAN];
        let (planes, opts) = convert(bands, Some(&alpha), true, 42.5, u16::MAX, |v| v);
        assert_eq!(opts.alpha(), AlphaMode::Trailing);
        assert_eq!(planes[0], [2, 0, 65535, 43, 43]);
        assert_eq!(planes[1], [43, 3, 4, 43, 43]);
        assert_eq!(planes[2], [32768, 65535, 65535, 0, 0]);
    }
}
