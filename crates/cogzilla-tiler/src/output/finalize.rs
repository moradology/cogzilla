//! Producer-owned typed finalization core (`StagedInput` + `FinalDestination` -> final wire
//! bytes) and staging option selection (#3387).

use crate::shims::GeoTiffWriteOptions;
use bytes::Bytes;
use cogzilla_kernel::OutputFormat;
#[cfg(feature = "writer")]
use cogzilla_raster::SampleType;

use crate::TilerError;
use crate::encode::{GEOTIFF_CONTENT_TYPE, encode_auto_image, png_of_16_bits, png_of_16_bits_with_alpha};
use crate::output::select::ScientificJxlKind;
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

impl StagedInput {
    /// Construct a typed [`StagedInput`] directly from the [`OutputFormat`] a producer rendered
    /// into, without magic-byte sniffing (#3434).
    #[inline]
    pub fn from_output_format(
        bytes: Bytes,
        fmt: OutputFormat,
        content_type: &'static str,
        width: u32,
        height: u32,
    ) -> Self {
        match fmt {
            OutputFormat::RawRgba => Self::Rgba8 {
                bytes,
                width,
                height,
            },
            OutputFormat::RawF32 => Self::RawF32 {
                bytes,
                width,
                height,
            },
            OutputFormat::RawF64 => Self::RawF64 {
                bytes,
                width,
                height,
            },
            OutputFormat::Npy | OutputFormat::NpyF64 => Self::Npy {
                bytes,
                width,
                height,
            },
            _ => Self::Final {
                bytes,
                content_type,
            },
        }
    }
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

impl<'a> FinalDestination<'a> {
    /// Resolve the typed [`FinalDestination`] for a route's requested content type, staging
    /// format, and auto-image flag (#3434).
    #[allow(clippy::too_many_arguments)]
    pub fn from_route_output(
        ct: &'static str,
        fmt: OutputFormat,
        jxl_kind: Option<ScientificJxlKind>,
        auto_fmt: bool,
        grid: FinalGrid,
        jpeg_quality: u8,
        nodata: Option<&'a str>,
    ) -> Result<Self, TilerError> {
        if auto_fmt {
            return Ok(Self::AutoImage {
                jpeg_quality,
                return_mask: grid.return_mask,
            });
        }
        if ct == GEOTIFF_CONTENT_TYPE {
            return Ok(Self::GeoTiff { grid, nodata });
        }
        if ct == "image/png" && matches!(fmt, OutputFormat::Npy | OutputFormat::RawF32) {
            return Ok(Self::Png16 {
                return_mask: grid.return_mask,
            });
        }
        if ct == "image/jxl" && matches!(fmt, OutputFormat::Npy | OutputFormat::RawF32) {
            let kind = jxl_kind.ok_or_else(|| {
                TilerError::Io(
                    cogzilla_codec::CodecError::Jxl(
                        "missing explicit ScientificJxlKind for staged scientific JXL output"
                            .into(),
                    )
                    .into(),
                )
            })?;
            return Ok(Self::ScientificJxl {
                kind,
                return_mask: grid.return_mask,
                nodata,
            });
        }
        Ok(Self::Passthrough(ct))
    }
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
                let staged =
                    parse_staged_f32_npy(&bytes, width, height, return_mask, "16-bit PNG")
                        .map_err(TilerError::BadRequest)?;
                if (staged.n_bands + usize::from(return_mask)) > 4 {
                    return Err(TilerError::BadRequest(format!(
                        "16-bit PNG supports 1..=4 channels, got {} band(s) with return_mask={return_mask}",
                        staged.n_bands
                    )));
                }
                let alpha_plane = staged
                    .has_alpha_plane
                    .then(|| &staged.vals[staged.n_bands * staged.n_px..]);
                Ok((
                    png_of_16_bits_with_alpha(
                        &staged.vals[..staged.n_bands * staged.n_px],
                        staged.n_bands,
                        width as usize,
                        height as usize,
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

struct StagedF32Npy {
    vals: Vec<f32>,
    n_bands: usize,
    has_alpha_plane: bool,
    n_px: usize,
}

fn parse_staged_f32_npy(
    data: &[u8],
    width: u32,
    height: u32,
    return_mask: bool,
    label: &str,
) -> Result<StagedF32Npy, String> {
    let n_px = (width as usize)
        .checked_mul(height as usize)
        .filter(|&n| n > 0)
        .ok_or_else(|| format!("invalid {label} dimensions {width}x{height}"))?;
    // Strictly parse `.npy` — never guess raw `f32` or emit blank fallback data.
    let (shape, start) = cogzilla_raster::f32_npy_shape(data)
        .ok_or_else(|| format!("malformed `<f4` NPY buffer for {label}"))?;
    let [planes, nh, nw] = shape[..] else {
        return Err(format!(
            "unexpected NPY rank {} for {label} (expected 3D CHW)",
            shape.len()
        ));
    };
    if nh != height as usize || nw != width as usize || planes == 0 {
        return Err(format!(
            "NPY shape {shape:?} does not match {width}x{height} {label}"
        ));
    }
    let expected = planes
        .checked_mul(n_px)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| format!("{label} NPY payload overflow"))?;
    let body = data
        .get(start..)
        .filter(|b| b.len() == expected)
        .ok_or_else(|| format!("truncated NPY payload for {width}x{height} {label}"))?;
    let vals: Vec<f32> = body
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();
    let has_alpha_plane = return_mask && planes >= 2;
    let n_bands = planes - usize::from(has_alpha_plane);
    if n_bands == 0 {
        return Err(format!("NPY buffer for {label} has zero data bands"));
    }
    Ok(StagedF32Npy {
        vals,
        n_bands,
        has_alpha_plane,
        n_px,
    })
}

fn png16_from_raw_f32(data: &[u8], w: u32, h: u32, return_mask: bool) -> Option<Bytes> {
    let n_px = (w as usize).checked_mul(h as usize).filter(|&n| n > 0)?;
    let row_bytes = n_px.checked_mul(4)?;
    let n_bands = data.len() / row_bytes;
    if n_bands >= 1
        && data.len() == n_bands * row_bytes
        && (n_bands + usize::from(return_mask)) <= 4
    {
        let vals: Vec<f32> = data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        return Some(png_of_16_bits(
            &vals,
            n_bands,
            w as usize,
            h as usize,
            return_mask,
        ));
    }
    None
}

#[cfg(all(feature = "jxl-encode", not(target_arch = "wasm32")))]
fn try_encode_scientific_jxl_from_staged(
    data: &[u8],
    stage_fmt: OutputFormat,
    kind: ScientificJxlKind,
    w: u32,
    h: u32,
    return_mask: bool,
    nodata: Option<&str>,
) -> Result<Bytes, TilerError> {
    use cogzilla_codec::CodecError;
    use cogzilla_codec::jxl_encode::{AlphaMode, JxlPlanes, JxlQuality, encode_jxl_planes};

    let jxl_err = |msg: String| TilerError::Io(CodecError::Jxl(msg).into());
    let map_codec = |e: CodecError| TilerError::Io(e.into());

    let n_px = (w as usize)
        .checked_mul(h as usize)
        .filter(|&n| n > 0)
        .ok_or_else(|| jxl_err(format!("invalid scientific JXL dimensions {w}x{h}")))?;
    use crate::output::scientific_jxl::{IntegerDepth, encode_integer_planes};
    let integer = |vals: &[f32], alpha: Option<&[f32]>| {
        let bands: Vec<_> = vals.chunks_exact(n_px).collect();
        encode_integer_planes(
            &bands,
            (w, h),
            IntegerDepth::U16,
            alpha,
            return_mask,
            nodata.and_then(|s| s.parse().ok()),
        )
        .map(Bytes::from)
        .map_err(map_codec)
    };

    match stage_fmt {
        OutputFormat::Npy => {
            let StagedF32Npy {
                mut vals,
                n_bands,
                has_alpha_plane,
                n_px,
            } = parse_staged_f32_npy(data, w, h, return_mask, "scientific JXL")
                .map_err(jxl_err)?;
            match kind {
                ScientificJxlKind::Uint16 => {
                    let alpha_src = has_alpha_plane.then(|| &vals[n_bands * n_px..]);
                    integer(&vals[..n_bands * n_px], alpha_src)
                }
                ScientificJxlKind::Float32 => {
                    if has_alpha_plane {
                        let (data_vals, alpha_vals) = vals.split_at_mut(n_bands * n_px);
                        let mut any_non_opaque = false;
                        for (i, av) in alpha_vals.iter_mut().enumerate().take(n_px) {
                            let a = if !av.is_finite() || *av <= 0.0 {
                                0.0f32
                            } else if *av >= 255.0 {
                                1.0f32
                            } else {
                                *av / 255.0f32
                            };
                            if a == 0.0 {
                                for b in 0..n_bands {
                                    data_vals[b * n_px + i] = f32::NAN;
                                }
                            }
                            if a < 1.0 {
                                any_non_opaque = true;
                            }
                            *av = a;
                        }
                        let (alpha, total_planes) = if any_non_opaque {
                            (AlphaMode::Trailing, n_bands + 1)
                        } else {
                            (AlphaMode::None, n_bands)
                        };
                        let refs: Vec<&[f32]> = (0..total_planes)
                            .map(|b| &vals[b * n_px..(b + 1) * n_px])
                            .collect();
                        encode_jxl_planes(JxlPlanes::F32(&refs), w, h, alpha, JxlQuality::Lossless)
                            .map(Bytes::from)
                            .map_err(map_codec)
                    } else {
                        let refs: Vec<&[f32]> = (0..n_bands)
                            .map(|b| &vals[b * n_px..(b + 1) * n_px])
                            .collect();
                        encode_jxl_planes(
                            JxlPlanes::F32(&refs),
                            w,
                            h,
                            AlphaMode::None,
                            JxlQuality::Lossless,
                        )
                        .map(Bytes::from)
                        .map_err(map_codec)
                    }
                }
            }
        }
        OutputFormat::RawF32 => {
            // Strictly interpret `data` as raw little-endian `f32` CHW planes — NEVER sniff
            // `\x93NUMPY` magic, which collides with valid finite `f32` pixels (`0x4D55_4E93`, `0x3F00_5950`).
            let band_bytes = n_px
                .checked_mul(4)
                .ok_or_else(|| jxl_err("scientific JXL RawF32 band size overflow".into()))?;
            if data.is_empty() || !data.len().is_multiple_of(band_bytes) {
                return Err(jxl_err(format!(
                    "malformed RawF32 staging buffer length {} for {w}x{h} scientific JXL (expected non-zero multiple of {band_bytes})",
                    data.len()
                )));
            }
            let n_bands = data.len() / band_bytes;
            let vals: Vec<f32> = data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect();
            match kind {
                ScientificJxlKind::Float32 => {
                    let refs: Vec<&[f32]> = (0..n_bands)
                        .map(|b| &vals[b * n_px..(b + 1) * n_px])
                        .collect();
                    encode_jxl_planes(
                        JxlPlanes::F32(&refs),
                        w,
                        h,
                        AlphaMode::None,
                        JxlQuality::Lossless,
                    )
                    .map(Bytes::from)
                    .map_err(map_codec)
                }
                ScientificJxlKind::Uint16 => integer(&vals, None),
            }
        }
        other => Err(jxl_err(format!(
            "unexpected staging format {other:?} for scientific JXL"
        ))),
    }
}

#[cfg(not(all(feature = "jxl-encode", not(target_arch = "wasm32"))))]
fn try_encode_scientific_jxl_from_staged(
    _: &[u8],
    _: OutputFormat,
    _: ScientificJxlKind,
    _: u32,
    _: u32,
    _: bool,
    _: Option<&str>,
) -> Result<Bytes, TilerError> {
    Err(TilerError::NotImplemented(
        "JPEG-XL encoding is not enabled in this build".into(),
    ))
}

#[cfg(test)]
mod tests;
