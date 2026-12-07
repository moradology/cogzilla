//! Final image/GeoTIFF output wrapping and staging option selection.

use bytes::Bytes;
use cogzilla_kernel::OutputFormat;
use cogzilla_tiff::geotiff::GeoTiffWriteOptions;

use crate::encode::encode_auto_image;
use crate::output::select::wrap_geotiff_fmt_with_nodata;

/// Preserve the requested encoding on the first write: even a scheduled typed
/// retype may return these bytes unchanged if type resolution or conversion fails.
#[inline]
pub fn geotiff_stage_options(
    base_options: GeoTiffWriteOptions,
    _fmt: OutputFormat,
    _ct: &str,
    _will_retype: bool,
) -> GeoTiffWriteOptions {
    base_options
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

#[cfg(test)]
mod tests;
