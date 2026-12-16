//! Final image/GeoTIFF output wrapping and staging option selection.

use crate::shims::GeoTiffWriteOptions;
use bytes::Bytes;
use cogzilla_kernel::OutputFormat;

use crate::TilerError;
use crate::encode::{GEOTIFF_CONTENT_TYPE, encode_auto_image};
use crate::output::select::{ScientificJxlKind, try_wrap_geotiff_fmt_with_nodata};
use cogzilla_raster::ScalarValue;

/// Output-domain finalization policy shared across encoders (#3305).
///
/// Separates internal validity from serialized output masking so packed source nodata
/// sentinels can never leak onto valid unscaled pixels and `return_mask=false` fills
/// invalid samples consistently per band.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OutputPolicy {
    pub return_mask: bool,
    pub output_nodata: Option<ScalarValue>,
}

/// Finalize per-band `f32` planes against explicit per-band validity masks according to `policy`.
///
/// - When `policy.return_mask` is `true`, invalid samples become `f32::NAN` and a combined
///   per-pixel validity mask (`255` if any band is valid, `0` otherwise) is returned.
/// - When `policy.return_mask` is `false`, invalid samples in each band are filled with
///   `policy.output_nodata` (if provided) or `0.0`, while valid samples (including valid
///   unscaled `0.0`) are preserved untouched, and `None` is returned.
pub fn finalize_masked_planes_f32(
    planes: &mut [Vec<f32>],
    band_valid: &[Vec<bool>],
    policy: OutputPolicy,
) -> Option<Vec<u8>> {
    debug_assert_eq!(planes.len(), band_valid.len());
    let pixels = planes.first().map_or(0, Vec::len);
    let fill = if policy.return_mask {
        f32::NAN
    } else {
        policy.output_nodata.map_or(0.0, |v| v.as_f64() as f32)
    };
    let mut pixel_mask = policy.return_mask.then(|| vec![0u8; pixels]);
    for (plane, valid) in planes.iter_mut().zip(band_valid.iter()) {
        for (i, (sample, &ok)) in plane.iter_mut().zip(valid.iter()).enumerate() {
            if ok {
                if let Some(mask) = pixel_mask.as_mut()
                    && i < mask.len()
                {
                    mask[i] = 255;
                }
            } else {
                *sample = fill;
            }
        }
    }
    pixel_mask
}

/// GeoTIFF options for [`try_wrap_geotiff_fmt_with_nodata`]: emit an uncompressed single-strip stage
/// when a downstream typed retype pass will rewrite the final GeoTIFF (fallback paths that keep
/// staged bytes apply the requested options via `reencode_staged_geotiff_if_needed`).
#[inline]
pub fn geotiff_stage_options(
    base_options: GeoTiffWriteOptions,
    fmt: OutputFormat,
    ct: &str,
    will_retype: bool,
) -> GeoTiffWriteOptions {
    if will_retype
        && ct == GEOTIFF_CONTENT_TYPE
        && matches!(
            fmt,
            OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64
        )
    {
        GeoTiffWriteOptions::default()
    } else {
        base_options
    }
}

#[allow(clippy::too_many_arguments)]
pub fn try_finalize_image_output(
    data: Bytes,
    ct: &'static str,
    fmt: OutputFormat,
    jxl_kind: Option<ScientificJxlKind>,
    auto_fmt: bool,
    out_w: u32,
    out_h: u32,
    bbox: [f64; 4],
    epsg: u16,
    jpeg_quality: u8,
    return_mask: bool,
    tiff_options: GeoTiffWriteOptions,
) -> Result<(Bytes, &'static str), TilerError> {
    try_finalize_image_output_with_nodata(
        data,
        ct,
        fmt,
        jxl_kind,
        auto_fmt,
        out_w,
        out_h,
        bbox,
        epsg,
        jpeg_quality,
        return_mask,
        None,
        tiff_options,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn try_finalize_image_output_with_nodata(
    data: Bytes,
    ct: &'static str,
    fmt: OutputFormat,
    jxl_kind: Option<ScientificJxlKind>,
    auto_fmt: bool,
    out_w: u32,
    out_h: u32,
    bbox: [f64; 4],
    epsg: u16,
    jpeg_quality: u8,
    return_mask: bool,
    nodata: Option<&str>,
    tiff_options: GeoTiffWriteOptions,
) -> Result<(Bytes, &'static str), TilerError> {
    if auto_fmt {
        Ok(encode_auto_image(
            out_w as usize,
            out_h as usize,
            &data,
            jpeg_quality,
            return_mask,
        ))
    } else {
        Ok((
            try_wrap_geotiff_fmt_with_nodata(
                data,
                ct,
                fmt,
                jxl_kind,
                out_w,
                out_h,
                bbox,
                epsg,
                return_mask,
                nodata,
                tiff_options,
            )?,
            ct,
        ))
    }
}

#[cfg(test)]
mod tests;
