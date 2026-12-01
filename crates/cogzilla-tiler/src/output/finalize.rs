//! Final image/GeoTIFF output wrapping and staging option selection.

use bytes::Bytes;
use cogzilla_kernel::OutputFormat;
use cogzilla_tiff::geotiff::GeoTiffWriteOptions;

use crate::encode::{GEOTIFF_CONTENT_TYPE, encode_auto_image};
use crate::output::select::wrap_geotiff_fmt;

/// GeoTIFF options for [`wrap_geotiff_fmt`]: skip intermediate compression/tiling when a
/// downstream typed retype pass will rewrite the final GeoTIFF cleanly in a single pass.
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
            wrap_geotiff_fmt(
                data,
                ct,
                fmt,
                out_w,
                out_h,
                bbox,
                epsg,
                return_mask,
                tiff_options,
            ),
            ct,
        )
    }
}
