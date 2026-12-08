//! Final image/GeoTIFF output wrapping and staging option selection.

use bytes::Bytes;
use cogzilla_kernel::OutputFormat;
use crate::shims::GeoTiffWriteOptions;

use crate::TilerError;
use crate::encode::{GEOTIFF_CONTENT_TYPE, encode_auto_image};
use crate::output::select::{
    ScientificJxlKind, try_wrap_geotiff_fmt_with_nodata, wrap_geotiff_fmt_with_nodata,
};

/// GeoTIFF options for [`wrap_geotiff_fmt_with_nodata`]: emit an uncompressed single-strip stage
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
            OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy
        )
    {
        GeoTiffWriteOptions::default()
    } else {
        base_options
    }
}

#[allow(clippy::too_many_arguments)]
pub fn finalize_image_output(
    data: Bytes,
    ct: &'static str,
    fmt: OutputFormat,
    auto_fmt: bool,
    out_w: u32,
    out_h: u32,
    bbox: [f64; 4],
    epsg: u16,
    jpeg_quality: u8,
    return_mask: bool,
    tiff_options: GeoTiffWriteOptions,
) -> (Bytes, &'static str) {
    finalize_image_output_with_nodata(
        data,
        ct,
        fmt,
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
pub fn finalize_image_output_with_nodata(
    data: Bytes,
    ct: &'static str,
    fmt: OutputFormat,
    auto_fmt: bool,
    out_w: u32,
    out_h: u32,
    bbox: [f64; 4],
    epsg: u16,
    jpeg_quality: u8,
    return_mask: bool,
    nodata: Option<&str>,
    tiff_options: GeoTiffWriteOptions,
) -> (Bytes, &'static str) {
    if auto_fmt {
        encode_auto_image(
            out_w as usize,
            out_h as usize,
            &data,
            jpeg_quality,
            return_mask,
        )
    } else {
        (
            wrap_geotiff_fmt_with_nodata(
                data,
                ct,
                fmt,
                out_w,
                out_h,
                bbox,
                epsg,
                return_mask,
                nodata,
                tiff_options,
            ),
            ct,
        )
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
