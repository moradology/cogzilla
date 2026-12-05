//! Final image/GeoTIFF output wrapping and staging option selection.

use bytes::Bytes;
use cogzilla_kernel::OutputFormat;
use cogzilla_tiff::geotiff::GeoTiffWriteOptions;

use crate::encode::{GEOTIFF_CONTENT_TYPE, encode_auto_image};
use crate::output::select::wrap_geotiff_fmt_with_nodata;

/// GeoTIFF options for [`wrap_geotiff_fmt_with_nodata`]: skip intermediate compression/tiling when a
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geotiff_stage_options_resets_only_when_retyping_float_or_npy_geotiff() {
        let custom = GeoTiffWriteOptions {
            tile_size: Some(128),
            overviews: true,
            ..GeoTiffWriteOptions::default()
        };

        // Retyping a GeoTIFF from RawF32 / RawF64 / Npy drops intermediate tiling/overviews.
        for fmt in [OutputFormat::RawF32, OutputFormat::RawF64, OutputFormat::Npy] {
            let staged = geotiff_stage_options(custom, fmt, GEOTIFF_CONTENT_TYPE, true);
            assert!(!staged.overviews, "expected default options for {fmt:?}");
        }

        // Without retype, or for visual formats / non-GeoTIFF content-type, base options persist.
        assert!(geotiff_stage_options(custom, OutputFormat::RawF32, GEOTIFF_CONTENT_TYPE, false).overviews);
        assert!(geotiff_stage_options(custom, OutputFormat::RawRgba, GEOTIFF_CONTENT_TYPE, true).overviews);
        assert!(geotiff_stage_options(custom, OutputFormat::RawF32, "image/png", true).overviews);
    }

    #[test]
    fn finalize_image_output_auto_fmt_picks_jpeg_when_opaque_and_png_when_transparent() {
        let opaque_rgba = Bytes::from([200u8, 100, 50, 255].repeat(4));
        let (jpeg_bytes, jpeg_ct) = finalize_image_output(
            opaque_rgba,
            "image/png",
            OutputFormat::RawRgba,
            true,
            2,
            2,
            [0.0, 0.0, 1.0, 1.0],
            4326,
            85,
            true,
            GeoTiffWriteOptions::default(),
        );
        // Builds without a JPEG encoder fall back to PNG.
        let (want_ct, magic): (_, &[u8]) = if cfg!(any(feature = "mozjpeg", feature = "full-codecs")) {
            ("image/jpeg", &[0xFF, 0xD8])
        } else {
            ("image/png", b"\x89PNG")
        };
        assert_eq!(jpeg_ct, want_ct);
        assert!(jpeg_bytes.starts_with(magic));

        let mut transparent_rgba = [200u8, 100, 50, 255].repeat(4);
        transparent_rgba[3] = 0;
        let (png_bytes, png_ct) = finalize_image_output(
            Bytes::from(transparent_rgba),
            "image/png",
            OutputFormat::RawRgba,
            true,
            2,
            2,
            [0.0, 0.0, 1.0, 1.0],
            4326,
            85,
            true,
            GeoTiffWriteOptions::default(),
        );
        assert_eq!(png_ct, "image/png");
        assert!(png_bytes.starts_with(b"\x89PNG"));
    }

    #[test]
    fn finalize_image_output_non_auto_wraps_geotiff_and_passes_through_png() {
        let rgba = Bytes::from([10u8, 20, 30, 255].repeat(4));
        let (tif, ct) = finalize_image_output(
            rgba,
            GEOTIFF_CONTENT_TYPE,
            OutputFormat::RawRgba,
            false,
            2,
            2,
            [0.0, 0.0, 1.0, 1.0],
            4326,
            85,
            true,
            GeoTiffWriteOptions::default(),
        );
        assert_eq!(ct, GEOTIFF_CONTENT_TYPE);
        assert!(tif.starts_with(b"II*\0"));

        let fake_png = Bytes::from_static(b"\x89PNG\r\n\x1a\npayload");
        let (passed, pass_ct) = finalize_image_output(
            fake_png.clone(),
            "image/png",
            OutputFormat::Png,
            false,
            2,
            2,
            [0.0, 0.0, 1.0, 1.0],
            4326,
            85,
            false,
            GeoTiffWriteOptions::default(),
        );
        assert_eq!(pass_ct, "image/png");
        assert_eq!(passed, fake_png);
    }

    #[test]
    fn finalize_image_output_with_nodata_writes_gdal_nodata_for_typed_npy_dtypes() {
        for (descr, payload, nd_str, exp_i64, exp_f64) in [
            ("<i2", (-9999i16).to_le_bytes().repeat(4), "-9999", Some(-9999), Some(-9999.0)),
            (
                "<i8",
                9_007_199_254_740_993i64.to_le_bytes().repeat(4),
                "9007199254740993",
                Some(9_007_199_254_740_993),
                Some(9_007_199_254_740_992.0),
            ),
            ("<f8", (-32768.25f64).to_le_bytes().repeat(4), "-32768.25", None, Some(-32768.25)),
        ] {
            let mut npy = cogzilla_kernel::encode_npy_header(descr, &[1, 2, 2]);
            npy.extend_from_slice(&payload);
            let (tif, ct) = finalize_image_output_with_nodata(
                Bytes::from(npy),
                GEOTIFF_CONTENT_TYPE,
                OutputFormat::NpyF64,
                false,
                2,
                2,
                [0.0, 0.0, 1.0, 1.0],
                4326,
                85,
                false,
                Some(nd_str),
                GeoTiffWriteOptions::default(),
            );
            assert_eq!(ct, GEOTIFF_CONTENT_TYPE);
            let idx = cogzilla_tiff::parse_cog(&tif).expect("parse geotiff");
            assert_eq!(idx.nodata_i64, exp_i64, "dtype {descr}");
            assert_eq!(idx.nodata_f64, exp_f64, "dtype {descr}");
        }
    }
}
