//! Producer-owned typed finalization core (`StagedInput` + `FinalDestination` -> final wire
//! bytes) and staging option selection (#3387).

use crate::shims::GeoTiffWriteOptions;
use bytes::Bytes;
use cogzilla_kernel::OutputFormat;
#[cfg(feature = "writer")]
use cogzilla_raster::SampleType;

use crate::TilerError;
use crate::encode::{GEOTIFF_CONTENT_TYPE, encode_auto_image, png_of_16_bits};
use crate::output::select::{
    ScientificJxlKind, png16_from_raw_f32, try_encode_scientific_jxl_from_staged,
};
#[cfg(feature = "writer")]
use cogzilla_tiff::geotiff::{encode_geotiff_f32_with_options, encode_geotiff_rgba_with_options};

/// Actual storage layout produced by a renderer prior to final container encoding (#3387).
///
/// Separates physical byte layout from the requested destination so `finalize_staged` never
/// guesses input layout via magic-byte prefix sniffing.
#[derive(Debug, Clone)]
pub enum StagedInput {
    /// Already sealed final wire bytes (JPEG, WebP, PNG, PNG16, final GeoTIFF, final NPY).
    Final {
        bytes: Bytes,
        content_type: &'static str,
    },
    /// Packed `RGBA8` canvas (`bytes.len() == width * height * 4`).
    Rgba8 {
        bytes: Bytes,
        width: u32,
        height: u32,
    },
    /// Planar little-endian `f32` CHW bytes (`bytes.len() == bands * width * height * 4`).
    RawF32 {
        bytes: Bytes,
        width: u32,
        height: u32,
    },
    /// Planar little-endian `f64` CHW bytes (`bytes.len() == bands * width * height * 8`).
    RawF64 {
        bytes: Bytes,
        width: u32,
        height: u32,
    },
    /// NumPy `.npy` container carrying its own dtype/shape header (including optional mask plane).
    Npy {
        bytes: Bytes,
        width: u32,
        height: u32,
    },
}

/// Grid placement and writer options for final GeoTIFF encoding (#3387).
#[derive(Debug, Clone, Copy)]
pub struct FinalGrid {
    pub width: u32,
    pub height: u32,
    pub bbox: [f64; 4],
    pub epsg: u16,
    pub return_mask: bool,
    pub tiff_options: GeoTiffWriteOptions,
}

/// Requested final wire product for [`finalize_staged`] (#3387).
#[derive(Debug, Clone, Copy)]
pub enum FinalDestination<'a> {
    /// Pass through already-encoded bytes with explicit MIME.
    Passthrough(&'static str),
    /// Auto-select JPEG vs. PNG from an `Rgba8` canvas.
    AutoImage { jpeg_quality: u8, return_mask: bool },
    /// 16-bit PNG from planar `f32` or `f32` NPY (with optional continuous alpha plane).
    Png16 { return_mask: bool },
    /// Lossless scientific JPEG-XL (`Uint16` or `Float32`) with explicit [`ScientificJxlKind`].
    ScientificJxl {
        kind: ScientificJxlKind,
        return_mask: bool,
        nodata: Option<&'a str>,
    },
    /// GeoTIFF with grid placement, optional inherited nodata tag, and writer options.
    GeoTiff {
        grid: FinalGrid,
        nodata: Option<&'a str>,
    },
}

/// Synchronous, fallible typed finalization core (#3387).
///
/// Dispatches strictly on `(StagedInput, FinalDestination)` without magic-byte prefix sniffing
/// on raw buffers, and returns a typed `TilerError` on malformed inputs or missing capabilities.
#[inline(never)]
pub fn finalize_staged(
    input: StagedInput,
    dst: FinalDestination<'_>,
) -> Result<(Bytes, &'static str), TilerError> {
    if let StagedInput::Final {
        bytes,
        content_type,
    } = input
    {
        return Ok((bytes, content_type));
    }

    match dst {
        FinalDestination::Passthrough(ct) => {
            let bytes = match input {
                StagedInput::Final { bytes, .. }
                | StagedInput::Rgba8 { bytes, .. }
                | StagedInput::RawF32 { bytes, .. }
                | StagedInput::RawF64 { bytes, .. }
                | StagedInput::Npy { bytes, .. } => bytes,
            };
            Ok((bytes, ct))
        }
        FinalDestination::AutoImage {
            jpeg_quality,
            return_mask,
        } => match input {
            StagedInput::Rgba8 {
                bytes,
                width,
                height,
            } => Ok(encode_auto_image(
                width as usize,
                height as usize,
                &bytes,
                jpeg_quality,
                return_mask,
            )),
            other => Err(TilerError::BadRequest(format!(
                "AutoImage finalization requires Rgba8 input, got {:?}",
                input_kind_name(&other)
            ))),
        },
        FinalDestination::Png16 { return_mask } => match input {
            StagedInput::RawF32 {
                bytes,
                width,
                height,
            } => {
                let png = png16_from_raw_f32(&bytes, width, height, return_mask).ok_or_else(
                    || {
                        TilerError::BadRequest(format!(
                            "invalid RawF32 buffer length {} for {width}x{height} 16-bit PNG",
                            bytes.len()
                        ))
                    },
                )?;
                Ok((png, "image/png"))
            }
            StagedInput::Npy {
                bytes,
                width,
                height,
            } => {
                let (shape, start) = cogzilla_raster::f32_npy_shape(&bytes).ok_or_else(|| {
                    TilerError::BadRequest("malformed `<f4` NPY buffer for 16-bit PNG".into())
                })?;
                let [planes, nh, nw] = shape[..] else {
                    return Err(TilerError::BadRequest(format!(
                        "unexpected NPY rank {} for 16-bit PNG (expected 3D CHW)",
                        shape.len()
                    )));
                };
                if nh != height as usize || nw != width as usize || planes == 0 {
                    return Err(TilerError::BadRequest(format!(
                        "NPY shape {shape:?} does not match {width}x{height} 16-bit PNG"
                    )));
                }
                let n_px = nh.checked_mul(nw).ok_or_else(|| {
                    TilerError::BadRequest("16-bit PNG dimensions overflow".into())
                })?;
                let expected = planes
                    .checked_mul(n_px)
                    .and_then(|v| v.checked_mul(4))
                    .ok_or_else(|| TilerError::BadRequest("16-bit PNG payload overflow".into()))?;
                let body = bytes.get(start..).filter(|b| b.len() == expected).ok_or_else(|| {
                    TilerError::BadRequest(format!(
                        "truncated NPY payload for {width}x{height} 16-bit PNG"
                    ))
                })?;
                let vals: Vec<f32> = body
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&c| f32::from_le_bytes(c))
                    .collect();
                let has_alpha_plane = return_mask && planes > 1;
                let n_bands = planes - usize::from(has_alpha_plane);
                if n_bands == 0 || (n_bands + usize::from(return_mask)) > 4 {
                    return Err(TilerError::BadRequest(format!(
                        "16-bit PNG supports 1..=4 channels, got {n_bands} band(s) with return_mask={return_mask}"
                    )));
                }
                let alpha_plane = has_alpha_plane.then(|| &vals[n_bands * n_px..]);
                Ok((
                    crate::encode::png_of_16_bits_with_alpha(
                        &vals[..n_bands * n_px],
                        n_bands,
                        nw,
                        nh,
                        alpha_plane,
                        return_mask,
                    ),
                    "image/png",
                ))
            }
            other => Err(TilerError::BadRequest(format!(
                "Png16 finalization requires RawF32 or Npy input, got {}",
                input_kind_name(&other)
            ))),
        },
        FinalDestination::ScientificJxl {
            kind,
            return_mask,
            nodata,
        } => {
            let (bytes, stage_fmt, w, h) = match input {
                StagedInput::Npy {
                    bytes,
                    width,
                    height,
                } => (bytes, OutputFormat::Npy, width, height),
                StagedInput::RawF32 {
                    bytes,
                    width,
                    height,
                } => (bytes, OutputFormat::RawF32, width, height),
                other => {
                    return Err(TilerError::BadRequest(format!(
                        "ScientificJxl finalization requires Npy or RawF32 input, got {}",
                        input_kind_name(&other)
                    )));
                }
            };
            let jxl = try_encode_scientific_jxl_from_staged(
                &bytes,
                stage_fmt,
                kind,
                w,
                h,
                return_mask,
                nodata,
            )?;
            Ok((jxl, "image/jxl"))
        }
        FinalDestination::GeoTiff { grid, nodata } => {
            #[cfg(not(feature = "writer"))]
            {
                let _ = (input, grid, nodata);
                Err(TilerError::NotImplemented(
                    "GeoTIFF writer feature is not enabled in this build".into(),
                ))
            }
            #[cfg(feature = "writer")]
            {
                let FinalGrid {
                    width,
                    height,
                    bbox,
                    epsg,
                    return_mask,
                    tiff_options,
                } = grid;
                if width == 0 || height == 0 {
                    return Err(TilerError::BadRequest(format!(
                        "invalid GeoTIFF dimensions {width}x{height}"
                    )));
                }
                let tif = match input {
                    StagedInput::Npy { bytes, .. } => {
                        if let Some(tif) =
                            cogzilla_tiff::geotiff::encode_geotiff_from_f32_npy_with_options(
                                &bytes,
                                bbox,
                                epsg,
                                return_mask,
                                tiff_options,
                            )
                        {
                            tif
                        } else {
                            cogzilla_tiff::geotiff::encode_geotiff_from_npy_with_nodata_and_options(
                                &bytes,
                                bbox,
                                epsg,
                                return_mask,
                                nodata,
                                tiff_options,
                            )
                            .ok_or_else(|| {
                                TilerError::BadRequest(
                                    "malformed or unsupported NPY buffer for GeoTIFF encoding"
                                        .into(),
                                )
                            })?
                        }
                    }
                    StagedInput::RawF64 { bytes, .. } => {
                        let n_px = (width as usize)
                            .checked_mul(height as usize)
                            .ok_or_else(|| {
                                TilerError::BadRequest("GeoTIFF dimensions overflow".into())
                            })?;
                        if bytes.len() < n_px * 8 || !bytes.len().is_multiple_of(n_px * 8) {
                            return Err(TilerError::BadRequest(format!(
                                "invalid RawF64 buffer length {} for {width}x{height} GeoTIFF",
                                bytes.len()
                            )));
                        }
                        let n_bands = bytes.len() / (n_px * 8);
                        let vals: Vec<f64> = bytes
                            .as_chunks::<8>()
                            .0
                            .iter()
                            .map(|&c| f64::from_le_bytes(c))
                            .collect();
                        cogzilla_tiff::geotiff::write_geotiff_typed_f64_with_options(
                            &vals,
                            n_bands,
                            SampleType::Float64,
                            cogzilla_tiff::geotiff::GeoTiffGridSpec {
                                width,
                                height,
                                bbox,
                                epsg,
                                return_mask,
                                options: tiff_options,
                            },
                        )
                    }
                    StagedInput::RawF32 { bytes, .. } => encode_geotiff_f32_with_options(
                        width,
                        height,
                        &bytes,
                        bbox,
                        epsg,
                        return_mask,
                        tiff_options,
                    ),
                    StagedInput::Rgba8 { bytes, .. } => encode_geotiff_rgba_with_options(
                        width,
                        height,
                        &bytes,
                        bbox,
                        epsg,
                        return_mask,
                        tiff_options,
                    ),
                    StagedInput::Final { bytes, .. } => bytes,
                };
                Ok((tif, GEOTIFF_CONTENT_TYPE))
            }
        }
    }
}

fn input_kind_name(input: &StagedInput) -> &'static str {
    match input {
        StagedInput::Final { .. } => "Final",
        StagedInput::Rgba8 { .. } => "Rgba8",
        StagedInput::RawF32 { .. } => "RawF32",
        StagedInput::RawF64 { .. } => "RawF64",
        StagedInput::Npy { .. } => "Npy",
    }
}

/// Legacy compatibility adapter used by `try_finalize_image_output_with_nodata` and
/// `try_wrap_geotiff_fmt` while remaining route callers migrate directly to [`finalize_staged`]
/// (#3387).
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub(crate) fn finalize_legacy_output(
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
        return finalize_staged(
            StagedInput::Rgba8 {
                bytes: data,
                width: out_w,
                height: out_h,
            },
            FinalDestination::AutoImage {
                jpeg_quality,
                return_mask,
            },
        );
    }

    if ct == GEOTIFF_CONTENT_TYPE {
        #[cfg(not(feature = "writer"))]
        {
            let _ = (data, fmt, out_w, out_h, bbox, epsg, return_mask, nodata, tiff_options);
            return Ok((Bytes::new(), ct));
        }
        #[cfg(feature = "writer")]
        {
            let grid = FinalGrid {
                width: out_w,
                height: out_h,
                bbox,
                epsg,
                return_mask,
                tiff_options,
            };
            let input = match fmt {
                OutputFormat::NpyF64 => {
                    return Ok((
                        cogzilla_tiff::geotiff::encode_geotiff_from_npy_with_nodata_and_options(
                            &data,
                            bbox,
                            epsg,
                            return_mask,
                            nodata,
                            tiff_options,
                        )
                        .unwrap_or_default(),
                        ct,
                    ));
                }
                OutputFormat::RawF64 => StagedInput::RawF64 {
                    bytes: data,
                    width: out_w,
                    height: out_h,
                },
                OutputFormat::Npy => {
                    if data.starts_with(b"\x93NUMPY") {
                        StagedInput::Npy {
                            bytes: data,
                            width: out_w,
                            height: out_h,
                        }
                    } else {
                        StagedInput::RawF32 {
                            bytes: data,
                            width: out_w,
                            height: out_h,
                        }
                    }
                }
                OutputFormat::RawF32 => StagedInput::RawF32 {
                    bytes: data,
                    width: out_w,
                    height: out_h,
                },
                _ => StagedInput::Rgba8 {
                    bytes: data,
                    width: out_w,
                    height: out_h,
                },
            };
            return finalize_staged(input, FinalDestination::GeoTiff { grid, nodata });
        }
    }

    if ct == "image/png" && matches!(fmt, OutputFormat::Npy | OutputFormat::RawF32) {
        if fmt == OutputFormat::Npy
            && data.len() >= 33
            && data.starts_with(b"\x89PNG\r\n\x1a\n")
            && &data[12..16] == b"IHDR"
        {
            return Ok((data, ct));
        }
        let input = if fmt == OutputFormat::Npy && data.starts_with(b"\x93NUMPY") {
            StagedInput::Npy {
                bytes: data,
                width: out_w,
                height: out_h,
            }
        } else {
            StagedInput::RawF32 {
                bytes: data,
                width: out_w,
                height: out_h,
            }
        };
        return match finalize_staged(input, FinalDestination::Png16 { return_mask }) {
            Ok(out) => Ok(out),
            Err(_) => {
                debug_assert!(
                    false,
                    "finalize_legacy_output: unexpected {fmt:?} buffer for {out_w}x{out_h} 16-bit PNG"
                );
                Ok((
                    png_of_16_bits(
                        &[],
                        1,
                        out_w.max(1) as usize,
                        out_h.max(1) as usize,
                        return_mask,
                    ),
                    ct,
                ))
            }
        };
    }

    if ct == "image/jxl" && matches!(fmt, OutputFormat::Npy | OutputFormat::RawF32) {
        let kind = jxl_kind.ok_or_else(|| {
            TilerError::Io(
                cogzilla_codec::CodecError::Jxl(
                    "missing explicit ScientificJxlKind for staged scientific JXL output".into(),
                )
                .into(),
            )
        })?;
        let input = if fmt == OutputFormat::Npy {
            StagedInput::Npy {
                bytes: data,
                width: out_w,
                height: out_h,
            }
        } else {
            StagedInput::RawF32 {
                bytes: data,
                width: out_w,
                height: out_h,
            }
        };
        return finalize_staged(
            input,
            FinalDestination::ScientificJxl {
                kind,
                return_mask,
                nodata,
            },
        );
    }

    finalize_staged(
        StagedInput::Final {
            bytes: data,
            content_type: ct,
        },
        FinalDestination::Passthrough(ct),
    )
}

/// GeoTIFF options for staged GeoTIFF output: emit an uncompressed single-strip stage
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

/// Typed completion produced by [`try_finalize_array_product_with_nodata`] so downstream
/// array-typing passes know the exact representation without sniffing magic bytes (#3402).
#[derive(Debug, Clone)]
pub enum ArrayProduct {
    /// Already in its final wire representation (auto image, PNG/JPEG/WebP/JXL, exact f64
    /// GeoTIFF/NPY, RGBA GeoTIFF, vector output, etc.).
    Complete(Bytes),
    /// Staged `.npy` produced on the `OutputFormat::Npy` path that may require dtype/nodata
    /// retyping or shown-array painting.
    StagedF32Npy(Bytes),
    /// Staged GeoTIFF produced on the `OutputFormat::Npy | OutputFormat::RawF32` GeoTIFF path
    /// that may require dtype/nodata retyping, expression rescale, or final GeoTIFF encoding.
    StagedTiff(Bytes),
}

impl ArrayProduct {
    /// Consume the product and return its underlying bytes.
    #[inline]
    pub fn into_bytes(self) -> Bytes {
        match self {
            Self::Complete(b) | Self::StagedF32Npy(b) | Self::StagedTiff(b) => b,
        }
    }

    /// Classify already-finalized output bytes using the producer's known `(ct, fmt, auto_fmt)`
    /// branch so downstream array typing never sniffs magic bytes (#3402).
    #[inline]
    pub fn from_finalized(bytes: Bytes, ct: &str, fmt: OutputFormat, auto_fmt: bool) -> Self {
        if auto_fmt {
            Self::Complete(bytes)
        } else if ct == GEOTIFF_CONTENT_TYPE {
            if cfg!(feature = "writer")
                && matches!(
                    fmt,
                    OutputFormat::Npy
                        | OutputFormat::RawF32
                        | OutputFormat::RawF64
                        | OutputFormat::NpyF64
                )
            {
                Self::StagedTiff(bytes)
            } else {
                Self::Complete(bytes)
            }
        } else if matches!(fmt, OutputFormat::Npy)
            && (ct == crate::encode::raster_content_type(OutputFormat::Npy)
                || ct == "application/x-npy")
        {
            Self::StagedF32Npy(bytes)
        } else {
            Self::Complete(bytes)
        }
    }
}

/// Finalize a rendered raster buffer into an [`ArrayProduct`] + HTTP content type, preserving
/// the producer's exact representation so callers never need to sniff output bytes (#3402).
#[allow(clippy::too_many_arguments)]
pub fn try_finalize_array_product_with_nodata(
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
) -> Result<(ArrayProduct, &'static str), TilerError> {
    let (bytes, out_ct) = try_finalize_image_output_with_nodata(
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
        nodata,
        tiff_options,
    )?;
    Ok((
        ArrayProduct::from_finalized(bytes, out_ct, fmt, auto_fmt),
        out_ct,
    ))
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
    finalize_legacy_output(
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
        nodata,
        tiff_options,
    )
}

#[cfg(test)]
mod tests;
