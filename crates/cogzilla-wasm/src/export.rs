//! Typed Cloud Optimized GeoTIFF (COG) export & standalone buffer encoding for `cogzilla-wasm`
//! (`#1872`).
//!
//! Provides two composable entry points backed by `cogzilla-tiff`'s pure-Rust COG writer:
//! 1. [`WasmEngine::export_cog`] — reads only the intersecting source windows from local or remote
//!    COG(s), runs any optional calculation (plain crop, band selection, cross-COG expression such
//!    as NDVI, DEM algorithm such as hillshade/slope/TPI, SAR speckle filter, or multi-scene
//!    mosaic), and encodes a lossless, tiled Cloud Optimized GeoTIFF with internal overviews.
//! 2. [`encode_cog_buffer`] — encodes any raster product already calculated in-browser (e.g. a
//!    `Float32Array` / `Uint8Array` / `Uint16Array` from WebGPU, JS, or custom WASM kernels) with
//!    explicit CRS, affine/bounds, nodata, and optional validity mask into a real COG.

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_tiler::geo::cog_native_epsg_and_bounds;
use cogzilla_tiler::geotiff::GeoTiffWriteOptions;
use cogzilla_tiler::{
    Affine2D, AlignedF32Slab, BandMeta, BandSelection, CogReader, Compression, CrsModel,
    DatasetReader, GeoBox, InMemoryCatalog, MosaicQuery, MosaicReader, MultiCogReader, OpenedCog,
    OutputFormat, Predictor, RasterBuffer, RasterMask, RasterPlanes, RasterStorage, ReadOpts,
    RenderPlan, RenderStyle, SampleType, SceneEntry, TilerOutputFormat, encode_raster_buffer,
    wgs84_bbox_to_3857,
};
use futures_util::future::try_join_all;
use serde::{Deserialize, Serialize};

use crate::engine::{WasmEngine, WasmError};
use crate::options::{
    RenderOptions, build_render_plan, deserialize_opt_nodata, non_empty_trimmed,
    parse_pixel_selection, parse_resample,
};

/// Default safety cap on output raster pixels (`2048 × 2048 = 4,194,304` pixels) to keep browser
/// linear memory bounded by default. Callers may raise this up to [`HARD_MAX_EXPORT_PIXELS`].
pub const DEFAULT_MAX_EXPORT_PIXELS: u64 = 4_194_304;

/// Absolute hard ceiling on output raster pixels (`8192 × 8192 = 67,108,864` pixels).
pub const HARD_MAX_EXPORT_PIXELS: u64 = 67_108_864;

/// Maximum allowed internal TIFF tile dimension (`1024 × 1024`) to bound scratch allocations.
pub const MAX_EXPORT_TILE_SIZE: u32 = 1024;

/// COG encoding options shared by [`CogExportRequest`] and [`EncodeCogSpec`].
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default)]
pub struct CogWriteOptions {
    /// Lossless compression codec: `"deflate"` (default), `"zstd"`, or `"none"`.
    pub compression: String,
    /// TIFF differencing predictor: `0` (auto: horizontal int / floating-point), `1` (none),
    /// `2` (horizontal int), or `3` (floating-point).
    pub predictor: u16,
    /// Internal tile width & height in pixels (positive multiple of 16, default `Some(256)`).
    /// Pass `None` or `Some(0)` for a stripped layout.
    pub tile_size: Option<u32>,
    /// Generate internal power-of-two COG overviews when `max(width, height) > tile_size`
    /// (default `true`).
    pub overviews: bool,
}

impl Default for CogWriteOptions {
    fn default() -> Self {
        Self {
            compression: "deflate".to_string(),
            predictor: 0,
            tile_size: Some(256),
            overviews: true,
        }
    }
}

impl CogWriteOptions {
    /// Validate and convert into `cogzilla_tiff::geotiff::GeoTiffWriteOptions`.
    pub fn to_geotiff_options(&self) -> Result<GeoTiffWriteOptions, WasmError> {
        let compression = match self.compression.trim().to_ascii_lowercase().as_str() {
            "" | "deflate" | "zlib" => Compression::Deflate,
            "zstd" => {
                #[cfg(target_arch = "wasm32")]
                {
                    return Err(WasmError::unsupported(
                        "COG zstd encoding is not supported on wasm32 (use 'deflate' or 'none')",
                    ));
                }
                #[cfg(not(target_arch = "wasm32"))]
                Compression::Zstd
            }
            "none" | "uncompressed" => Compression::None,
            other => {
                return Err(WasmError::bad_request(format!(
                    "unsupported COG compression '{other}' (expected 'deflate' or 'none')"
                )));
            }
        };
        let predictor = match self.predictor {
            0 => None,
            1 => Some(Predictor::None),
            2 => Some(Predictor::HorizontalInt),
            3 => Some(Predictor::FloatingPoint),
            other => {
                return Err(WasmError::bad_request(format!(
                    "unsupported TIFF predictor {other} (expected 0/auto, 1, 2, or 3)"
                )));
            }
        };
        let tile_size = match self.tile_size {
            None | Some(0) => None,
            Some(ts) if ts > MAX_EXPORT_TILE_SIZE => {
                return Err(WasmError::new(
                    WasmError::OUTPUT_LIMIT_EXCEEDED,
                    format!(
                        "TIFF tile_size {ts} exceeds maximum allowed tile_size ({MAX_EXPORT_TILE_SIZE})"
                    ),
                ));
            }
            Some(ts) if ts.is_multiple_of(16) => Some(ts),
            Some(ts) => {
                return Err(WasmError::bad_request(format!(
                    "invalid TIFF tile_size {ts}: must be a positive multiple of 16 (or 0/null for stripped)"
                )));
            }
        };
        Ok(GeoTiffWriteOptions {
            compression,
            predictor,
            tile_size,
            overviews: self.overviews,
            ..GeoTiffWriteOptions::default()
        })
    }
}

/// Typed request for [`WasmEngine::export_cog`].
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct CogExportRequest {
    /// Output extent `[minx, miny, maxx, maxy]` in `bounds_crs` (default `"EPSG:4326"`).
    /// When omitted, exports the primary source COG's full extent.
    pub bounds: Option<[f64; 4]>,
    /// CRS of `bounds`: `"EPSG:4326"` (default), `"EPSG:3857"`, `"native"`, or `"EPSG:<code>"`.
    pub bounds_crs: Option<String>,
    /// Target output CRS: `"native"` (default, preserves source COG CRS without reprojection),
    /// `"EPSG:4326"`, `"EPSG:3857"`, or `"EPSG:<code>"`.
    pub crs: Option<String>,
    /// Explicit output width in pixels. Must be paired with `height` (mutually exclusive with
    /// `resolution`).
    pub width: Option<u32>,
    /// Explicit output height in pixels.
    pub height: Option<u32>,
    /// Target pixel size in target CRS units (e.g. meters for projected CRS, degrees for 4326).
    pub resolution: Option<f64>,
    /// Maximum allowed output pixels (`width * height`, default [`DEFAULT_MAX_EXPORT_PIXELS`]).
    /// Fails fast with `code = "OUTPUT_LIMIT_EXCEEDED"` before reading any pixels.
    pub max_pixels: Option<u64>,
    /// Include an explicit alpha/validity mask band when output has masked pixels (`None` = auto:
    /// include mask iff any pixel is invalid; `Some(true)` = always include; `Some(false)` = omit).
    pub include_mask: Option<bool>,
    /// Optional calculation, band selection (`bidx` / `bands` scalar or array), and reading options
    /// (`expression`, `algorithm`, `extra_urls`, `pixel_selection`, `reproject`, `nodata`,
    /// `unscale`, etc.).
    #[serde(flatten)]
    pub render: RenderOptions,
    /// COG encoding options (lossless DEFLATE, 256×256 tiles, internal overviews by default).
    pub write: CogWriteOptions,
}

/// Typed specification for [`encode_cog_buffer`] — encodes any already-computed in-browser raster
/// (`TypedArray` / raw little-endian CHW bytes) into a real Cloud Optimized GeoTIFF.
#[derive(Debug, Clone, Deserialize)]
pub struct EncodeCogSpec {
    pub width: u32,
    pub height: u32,
    pub bands: u16,
    /// Sample dtype: `"uint8"`, `"int8"`, `"uint16"`, `"int16"`, `"uint32"`, `"int32"`,
    /// `"float32"`, or `"float64"`.
    pub dtype: String,
    /// Output EPSG code (e.g. `4326`, `3857`, `32610`).
    pub epsg: u16,
    /// North-up extent `[minx, miny, maxx, maxy]` in `epsg` units (mutually exclusive with
    /// `affine`).
    pub bounds: Option<[f64; 4]>,
    /// Explicit 6-element GDAL/rasterio affine transform `[a, b, c, d, e, f]` mapping pixel
    /// `(col, row)` to CRS `(a*col + b*row + c, d*col + e*row + f)`.
    pub affine: Option<[f64; 6]>,
    /// Optional `GDAL_NODATA` value (accepts numbers or `"nan"` / `"inf"` / `"-inf"` strings).
    #[serde(default, deserialize_with = "deserialize_opt_nodata")]
    pub nodata: Option<f64>,
    /// Safety cap on output pixels (default [`DEFAULT_MAX_EXPORT_PIXELS`]).
    pub max_pixels: Option<u64>,
    #[serde(default)]
    pub write: CogWriteOptions,
}

fn parse_epsg_str(raw: &str, native_epsg: Option<u16>) -> Result<(u16, CrsModel), WasmError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("native") {
        let code = native_epsg.ok_or_else(|| {
            WasmError::unsupported(
                "source COG has a custom or non-EPSG native CRS; specify an explicit target CRS such as 'EPSG:3857' or 'EPSG:4326'",
            )
        })?;
        let model = CrsModel::from_epsg(code)
            .map_err(|e| WasmError::unsupported(format!("unsupported native EPSG:{code}: {e}")))?;
        return Ok((code, model));
    }
    let code_str = trimmed
        .strip_prefix("EPSG:")
        .or_else(|| trimmed.strip_prefix("epsg:"))
        .unwrap_or(trimmed);
    let code: u16 = code_str.parse().map_err(|_| {
        WasmError::bad_request(format!(
            "invalid CRS '{trimmed}' (expected 'native' or 'EPSG:<code>')"
        ))
    })?;
    let model = CrsModel::from_epsg(code)
        .map_err(|e| WasmError::unsupported(format!("unsupported EPSG:{code}: {e}")))?;
    Ok((code, model))
}

fn validate_bounds(b: [f64; 4], label: &str) -> Result<[f64; 4], WasmError> {
    if b.iter().any(|v| !v.is_finite()) || b[0] >= b[2] || b[1] >= b[3] {
        return Err(WasmError::bad_request(format!(
            "invalid {label} bounds {:?}: expected finite [minx, miny, maxx, maxy] with min < max",
            b
        )));
    }
    Ok(b)
}

fn check_pixel_limit(width: u32, height: u32, max_pixels: Option<u64>) -> Result<(), WasmError> {
    if width == 0 || height == 0 {
        return Err(WasmError::bad_request(format!(
            "export dimensions must be non-zero (got {width}x{height})"
        )));
    }
    let cap = max_pixels
        .unwrap_or(DEFAULT_MAX_EXPORT_PIXELS)
        .clamp(1, HARD_MAX_EXPORT_PIXELS);
    let pixels = u64::from(width) * u64::from(height);
    if pixels > cap {
        return Err(WasmError::new(
            WasmError::OUTPUT_LIMIT_EXCEEDED,
            format!(
                "requested export grid {width}x{height} ({pixels} pixels) exceeds max_pixels limit ({cap})"
            ),
        ));
    }
    Ok(())
}

fn resolve_export_geobox(
    cog: &OpenedCog,
    req: &CogExportRequest,
) -> Result<GeoBox, WasmError> {
    let (native_epsg, native_bounds) = cog_native_epsg_and_bounds(cog);
    let (dst_epsg, dst_crs) = parse_epsg_str(req.crs.as_deref().unwrap_or("native"), native_epsg)?;

    let native_crs_for_transform = || -> Result<CrsModel, WasmError> {
        let code = native_epsg.ok_or_else(|| {
            WasmError::unsupported(
                "source COG has a custom or non-EPSG native CRS; specify explicit export bounds in EPSG:4326 or EPSG:3857",
            )
        })?;
        CrsModel::from_epsg(code)
            .map_err(|e| WasmError::unsupported(format!("unsupported native EPSG:{code}: {e}")))
    };

    // Determine target bounds in `dst_crs`.
    let dst_bounds = if let Some(raw_bounds) = req.bounds {
        let b = validate_bounds(raw_bounds, "export")?;
        let (_src_epsg, src_crs) =
            parse_epsg_str(req.bounds_crs.as_deref().unwrap_or("EPSG:4326"), native_epsg)?;
        if src_crs == dst_crs {
            b
        } else {
            src_crs.transform_bbox(&dst_crs, b).ok_or_else(|| {
                WasmError::bad_request("failed to project export bounds into target CRS")
            })?
        }
    } else {
        let nat_crs = native_crs_for_transform()?;
        if nat_crs == dst_crs {
            native_bounds
        } else {
            nat_crs.transform_bbox(&dst_crs, native_bounds).ok_or_else(|| {
                WasmError::bad_request("failed to project source bounds into target CRS")
            })?
        }
    };
    let dst_bounds = validate_bounds(dst_bounds, "projected export")?;

    // Determine output pixel dimensions & exact grid bounds.
    let (width, height, final_bounds) = match (req.width, req.height, req.resolution) {
        (Some(_), _, Some(_)) | (_, Some(_), Some(_)) => {
            return Err(WasmError::bad_request(
                "specify either (width, height) or resolution, not both",
            ));
        }
        (Some(w), Some(h), None) => (w, h, dst_bounds),
        (Some(_), None, None) | (None, Some(_), None) => {
            return Err(WasmError::bad_request(
                "width and height must both be provided when specifying explicit dimensions",
            ));
        }
        (None, None, Some(res)) => {
            if !res.is_finite() || res <= 0.0 {
                return Err(WasmError::bad_request(format!(
                    "resolution must be a positive finite number (got {res})"
                )));
            }
            let w_f = ((dst_bounds[2] - dst_bounds[0]) / res).ceil().max(1.0);
            let h_f = ((dst_bounds[3] - dst_bounds[1]) / res).ceil().max(1.0);
            if w_f > f64::from(u32::MAX) || h_f > f64::from(u32::MAX) {
                return Err(WasmError::new(
                    WasmError::OUTPUT_LIMIT_EXCEEDED,
                    "requested resolution produces dimensions exceeding u32::MAX",
                ));
            }
            let w = w_f as u32;
            let h = h_f as u32;
            // Preserve the exact requested pixel spacing by extending the far edges to cover dst_bounds.
            let exact_bounds = [
                dst_bounds[0],
                dst_bounds[3] - f64::from(h) * res,
                dst_bounds[0] + f64::from(w) * res,
                dst_bounds[3],
            ];
            (w, h, exact_bounds)
        }
        (None, None, None) => {
            // Derive default pixel spacing from the source footprint transformed into `dst_crs`.
            let full = cog.index.full_res();
            let src_in_dst = native_crs_for_transform()
                .ok()
                .and_then(|nat_crs| {
                    if nat_crs == dst_crs {
                        Some(native_bounds)
                    } else {
                        nat_crs.transform_bbox(&dst_crs, native_bounds)
                    }
                })
                .unwrap_or(dst_bounds);
            let span_x = (src_in_dst[2] - src_in_dst[0]).abs();
            let span_y = (src_in_dst[3] - src_in_dst[1]).abs();
            let (px_x, px_y) = if span_x > 0.0 && span_y > 0.0 && full.width > 0 && full.height > 0 {
                (span_x / f64::from(full.width), span_y / f64::from(full.height))
            } else {
                ((dst_bounds[2] - dst_bounds[0]) / 512.0, (dst_bounds[3] - dst_bounds[1]) / 512.0)
            };
            let w = ((dst_bounds[2] - dst_bounds[0]) / px_x).round().max(1.0);
            let h = ((dst_bounds[3] - dst_bounds[1]) / px_y).round().max(1.0);
            (w.min(f64::from(u32::MAX)) as u32, h.min(f64::from(u32::MAX)) as u32, dst_bounds)
        }
    };

    check_pixel_limit(width, height, req.max_pixels)?;
    let mut gb = GeoBox::from_bbox(final_bounds, dst_crs, width, height)
        .map_err(|e| WasmError::bad_request(format!("invalid export geobox: {e}")))?;
    gb.epsg = Some(dst_epsg);
    Ok(gb)
}

fn is_derived_product(opts: &RenderOptions) -> bool {
    non_empty_trimmed(opts.expression.as_deref()).is_some()
        || non_empty_trimmed(opts.algorithm.as_deref()).is_some()
        || non_empty_trimmed(opts.colormap_name.as_deref()).is_some()
        || non_empty_trimmed(opts.custom_colormap.as_deref()).is_some()
}

fn parse_sample_type(dtype: &str) -> Result<SampleType, WasmError> {
    match dtype.trim().to_ascii_lowercase().as_str() {
        "uint8" | "u8" => Ok(SampleType::Uint8),
        "int8" | "i8" => Ok(SampleType::Int8),
        "uint16" | "u16" => Ok(SampleType::Uint16),
        "int16" | "i16" => Ok(SampleType::Int16),
        "uint32" | "u32" => Ok(SampleType::Uint32),
        "int32" | "i32" => Ok(SampleType::Int32),
        "float32" | "f32" => Ok(SampleType::Float32),
        "float64" | "f64" => Ok(SampleType::Float64),
        other => Err(WasmError::bad_request(format!(
            "unsupported dtype '{other}' (expected uint8, int8, uint16, int16, uint32, int32, float32, or float64)"
        ))),
    }
}

fn bytes_to_raster_planes(raw: &[u8], sample_type: SampleType, expected_samples: usize) -> Result<RasterPlanes, WasmError> {
    let elem_bytes = match sample_type {
        SampleType::Uint8 | SampleType::Int8 => 1,
        SampleType::Uint16 | SampleType::Int16 => 2,
        SampleType::Uint32 | SampleType::Int32 | SampleType::Float32 => 4,
        SampleType::Float64 => 8,
        other => {
            return Err(WasmError::unsupported(format!(
                "unsupported GeoTIFF encode dtype {other:?}"
            )));
        }
    };
    let expected_bytes = expected_samples
        .checked_mul(elem_bytes)
        .ok_or_else(|| WasmError::bad_request("raster buffer byte size overflow"))?;
    if raw.len() != expected_bytes {
        return Err(WasmError::bad_request(format!(
            "buffer byte length mismatch: expected {expected_bytes} bytes for {expected_samples} {:?} samples, got {}",
            sample_type,
            raw.len()
        )));
    }
    Ok(match sample_type {
        SampleType::Uint8 => RasterPlanes::U8(raw.to_vec()),
        SampleType::Int8 => RasterPlanes::I8(raw.iter().map(|&b| b as i8).collect()),
        SampleType::Uint16 => RasterPlanes::U16(
            raw.chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect(),
        ),
        SampleType::Int16 => RasterPlanes::I16(
            raw.chunks_exact(2)
                .map(|c| i16::from_le_bytes([c[0], c[1]]))
                .collect(),
        ),
        SampleType::Uint32 => RasterPlanes::U32(
            raw.chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
        ),
        SampleType::Int32 => RasterPlanes::I32(
            raw.chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
        ),
        SampleType::Float32 => {
            let mut slab = AlignedF32Slab::new_uninit(expected_samples);
            for (dst, chunk) in slab.as_mut_slice().iter_mut().zip(raw.chunks_exact(4)) {
                *dst = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
            RasterPlanes::F32(slab)
        }
        SampleType::Float64 => RasterPlanes::F64(
            raw.chunks_exact(8)
                .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
                .collect(),
        ),
        other => {
            return Err(WasmError::unsupported(format!(
                "unsupported GeoTIFF encode dtype {other:?}"
            )));
        }
    })
}

/// Encode an already-computed in-browser raster buffer (CHW little-endian bytes) into a lossless,
/// tiled Cloud Optimized GeoTIFF with optional validity mask and internal overviews (`#1872`).
pub fn encode_cog_buffer(
    raw_bytes: &[u8],
    mask_bytes: Option<&[u8]>,
    spec: &EncodeCogSpec,
) -> Result<Bytes, WasmError> {
    check_pixel_limit(spec.width, spec.height, spec.max_pixels)?;
    if spec.bands == 0 {
        return Err(WasmError::bad_request("bands must be >= 1"));
    }
    let gt_opts = spec.write.to_geotiff_options()?;
    let sample_type = parse_sample_type(&spec.dtype)?;
    let crs = CrsModel::from_epsg(spec.epsg)
        .map_err(|e| WasmError::unsupported(format!("unsupported EPSG:{}: {e}", spec.epsg)))?;

    let geobox = match (spec.bounds, spec.affine) {
        (Some(_), Some(_)) => {
            return Err(WasmError::bad_request(
                "specify either bounds or affine, not both",
            ));
        }
        (None, None) => {
            return Err(WasmError::bad_request(
                "either bounds or affine must be specified",
            ));
        }
        (Some(bounds), None) => {
            let b = validate_bounds(bounds, "encode_cog")?;
            let mut gb = GeoBox::from_bbox(b, crs, spec.width, spec.height)
                .map_err(|e| WasmError::bad_request(format!("invalid geobox: {e}")))?;
            gb.epsg = Some(spec.epsg);
            gb
        }
        (None, Some(a)) => {
            if a.iter().any(|v| !v.is_finite()) {
                return Err(WasmError::bad_request("affine coefficients must be finite"));
            }
            let affine = Affine2D {
                a: a[0],
                b: a[1],
                c: a[2],
                d: a[3],
                e: a[4],
                f: a[5],
            };
            let mut gb = GeoBox::new(crs, affine, spec.width, spec.height)
                .map_err(|e| WasmError::bad_request(format!("invalid affine geobox: {e}")))?;
            gb.epsg = Some(spec.epsg);
            gb
        }
    };

    let pixels = (spec.width as usize)
        .checked_mul(spec.height as usize)
        .ok_or_else(|| WasmError::bad_request("pixel count overflow"))?;
    let bands = spec.bands as usize;
    let total_samples = bands
        .checked_mul(pixels)
        .ok_or_else(|| WasmError::bad_request("sample count overflow"))?;

    let planes = bytes_to_raster_planes(raw_bytes, sample_type, total_samples)?;
    let (mask, return_mask) = match mask_bytes {
        Some(m) => {
            if m.len() != pixels {
                return Err(WasmError::bad_request(format!(
                    "mask length mismatch: expected {pixels} bytes, got {}",
                    m.len()
                )));
            }
            let alpha: Vec<u8> = m.iter().map(|&v| if v != 0 { 255 } else { 0 }).collect();
            let pm = RasterMask::AlphaU8(alpha);
            let has_masked = !pm.is_all_valid();
            (pm, has_masked)
        }
        None => (RasterMask::AllValid, false),
    };

    let effective_nodata = spec.nodata.or_else(|| {
        (return_mask && matches!(sample_type, SampleType::Float32 | SampleType::Float64))
            .then_some(f64::NAN)
    });
    let band_meta = (0..bands)
        .map(|_| BandMeta {
            nodata: effective_nodata,
            ..BandMeta::default()
        })
        .collect();
    let buf = RasterBuffer {
        storage: RasterStorage::ContiguousChw {
            bands,
            data: planes,
        },
        mask,
        geobox,
        band_meta,
    };

    let mut plan = RenderPlan::new(
        RenderStyle::MultiBand {
            bands_1based: (1..=spec.bands).collect(),
        },
        TilerOutputFormat::GeoTiff(gt_opts),
    );
    plan.return_mask = return_mask;
    let encoded = encode_raster_buffer(&buf, &plan).map_err(WasmError::from)?;
    Ok(encoded.bytes)
}

/// Convert a resampled `RasterBuffer` (typically `F32` from `CogReader::read`) back to the
/// source's native `SampleType` for plain crops (`#1872`), preserving `nodata` on masked pixels.
fn retype_buffer_to_sample_type(buf: RasterBuffer, target: SampleType) -> RasterBuffer {
    if matches!(
        (&buf.storage, target),
        (RasterStorage::ContiguousChw { data: RasterPlanes::U8(_), .. }, SampleType::Uint8)
            | (RasterStorage::ContiguousChw { data: RasterPlanes::I8(_), .. }, SampleType::Int8)
            | (RasterStorage::ContiguousChw { data: RasterPlanes::U16(_), .. }, SampleType::Uint16)
            | (RasterStorage::ContiguousChw { data: RasterPlanes::I16(_), .. }, SampleType::Int16)
            | (RasterStorage::ContiguousChw { data: RasterPlanes::U32(_), .. }, SampleType::Uint32)
            | (RasterStorage::ContiguousChw { data: RasterPlanes::I32(_), .. }, SampleType::Int32)
            | (RasterStorage::ContiguousChw { data: RasterPlanes::F32(_), .. }, SampleType::Float32)
            | (RasterStorage::ContiguousChw { data: RasterPlanes::F64(_), .. }, SampleType::Float64)
    ) {
        return buf;
    }

    let bands = buf.bands();
    let pixels = buf.pixels();
    let total = bands * pixels;
    let alpha = buf.mask.as_alpha_slice();
    let mut f64_planes: Vec<Vec<f64>> = Vec::with_capacity(bands);
    for b in 0..bands {
        match buf.band_to_f64(b) {
            Some(p) => f64_planes.push(p),
            None => return buf,
        }
    }

    macro_rules! convert_int {
        ($ty:ty, $variant:ident) => {{
            let mut out = Vec::with_capacity(total);
            for (b, plane) in f64_planes.iter().enumerate() {
                let nd = buf
                    .band_meta
                    .get(b)
                    .and_then(|m| m.nodata)
                    .filter(|v| v.is_finite())
                    .map(|v| v.round().clamp(<$ty>::MIN as f64, <$ty>::MAX as f64) as $ty)
                    .unwrap_or(0 as $ty);
                for (i, &v) in plane.iter().take(pixels).enumerate() {
                    let invalid = !v.is_finite() || alpha.is_some_and(|a| a[i] == 0);
                    if invalid {
                        out.push(nd);
                    } else {
                        out.push(v.round().clamp(<$ty>::MIN as f64, <$ty>::MAX as f64) as $ty);
                    }
                }
            }
            RasterPlanes::$variant(out)
        }};
    }

    let planes = match target {
        SampleType::Uint8 => convert_int!(u8, U8),
        SampleType::Int8 => convert_int!(i8, I8),
        SampleType::Uint16 => convert_int!(u16, U16),
        SampleType::Int16 => convert_int!(i16, I16),
        SampleType::Uint32 => convert_int!(u32, U32),
        SampleType::Int32 => convert_int!(i32, I32),
        SampleType::Float64 => {
            let mut out = Vec::with_capacity(total);
            for plane in &f64_planes {
                out.extend_from_slice(&plane[..pixels.min(plane.len())]);
            }
            RasterPlanes::F64(out)
        }
        _ => return buf,
    };

    RasterBuffer {
        geobox: buf.geobox,
        storage: RasterStorage::ContiguousChw {
            bands,
            data: planes,
        },
        mask: buf.mask,
        band_meta: buf.band_meta,
    }
}

/// Wrap raw CHW `f32` bytes (produced by `render(..., OutputFormat::RawF32)` for derived
/// expressions, DEM algorithms, or SAR filters) into a `RasterBuffer` and encode via the unified
/// tiled COG encoder (`encode_raster_buffer`).
fn resolve_export_bands(req: &CogExportRequest, cog: &OpenedCog) -> Vec<u16> {
    if let Some(ref b) = req.render.bidx {
        let v = b.clone().into_vec();
        if !v.is_empty() {
            return v;
        }
    }
    let full = cog.index.full_res();
    let alpha_count = full
        .extra_samples
        .iter()
        .filter(|&&es| es == 1 || es == 2)
        .count() as u16;
    let data_bands = full.samples_per_pixel.saturating_sub(alpha_count).max(1);
    (1..=data_bands).collect()
}

fn reconcile_crop_nodata(buf: &mut RasterBuffer, nodata_override: Option<f64>, unscale: bool) {
    let has_masked = !buf.mask.is_all_valid();
    for meta in &mut buf.band_meta {
        if unscale {
            meta.nodata = has_masked.then_some(f64::NAN);
        } else if let Some(ov) = nodata_override {
            meta.nodata = Some(ov);
        }
    }
}

fn encode_derived_raw_f32_cog(
    raw_f32: &[u8],
    geobox: GeoBox,
    include_mask: Option<bool>,
    gt_opts: GeoTiffWriteOptions,
) -> Result<Bytes, WasmError> {
    let pixels = (geobox.width as usize) * (geobox.height as usize);
    let plane_bytes = pixels * 4;
    if pixels == 0 || raw_f32.len() < plane_bytes || !raw_f32.len().is_multiple_of(plane_bytes) {
        return Err(WasmError::internal(format!(
            "unexpected derived RawF32 byte length {} for {}x{} grid",
            raw_f32.len(),
            geobox.width,
            geobox.height
        )));
    }
    let bands = raw_f32.len() / plane_bytes;
    let total_samples = bands * pixels;
    let mut slab = AlignedF32Slab::new_uninit(total_samples);
    for (dst, chunk) in slab.as_mut_slice().iter_mut().zip(raw_f32.chunks_exact(4)) {
        *dst = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    let mut alpha = vec![0u8; pixels];
    let slice = slab.as_slice();
    for px in 0..pixels {
        let any_valid = (0..bands).any(|b| slice[b * pixels + px].is_finite());
        if any_valid {
            alpha[px] = 255;
        }
    }
    let mask = RasterMask::AlphaU8(alpha);
    let has_masked = !mask.is_all_valid();
    // Never reuse an input source nodata filter (e.g. `0`) as the output sentinel of a derived
    // Float32 product (where `0.0` is a valid NDVI/slope/diff value); use NaN when masked.
    let effective_nodata = has_masked.then_some(f64::NAN);
    let band_meta = (0..bands)
        .map(|_| BandMeta {
            nodata: effective_nodata,
            ..BandMeta::default()
        })
        .collect();
    let buf = RasterBuffer {
        geobox,
        storage: RasterStorage::ContiguousChw {
            bands,
            data: RasterPlanes::F32(slab),
        },
        mask,
        band_meta,
    };
    let mut plan = RenderPlan::new(
        RenderStyle::MultiBand {
            bands_1based: (1..=bands as u16).collect(),
        },
        TilerOutputFormat::GeoTiff(gt_opts),
    );
    plan.return_mask = include_mask.unwrap_or(has_masked);
    let encoded = encode_raster_buffer(&buf, &plan).map_err(WasmError::from)?;
    Ok(encoded.bytes)
}

impl WasmEngine {
    /// Export a selected area of a local or remote COG (plain crop preserving native dtype,
    /// derived expression/DEM/SAR product, or multi-scene mosaic) as a lossless, tiled Cloud
    /// Optimized GeoTIFF with internal overviews (`#1872`).
    pub async fn export_cog(
        &self,
        url: &str,
        req: &CogExportRequest,
    ) -> Result<Bytes, WasmError> {
        self.export_cog_with_progress(url, req, |_, _| {}).await
    }

    /// Same as [`Self::export_cog`] with a stage progress callback `(stage, fraction_0_to_1)`.
    pub async fn export_cog_with_progress<F>(
        &self,
        url: &str,
        req: &CogExportRequest,
        mut on_progress: F,
    ) -> Result<Bytes, WasmError>
    where
        F: FnMut(&'static str, f32),
    {
        let gt_opts = req.write.to_geotiff_options()?;
        let resample = parse_resample(req.render.reproject.as_deref()).map_err(WasmError::bad_request)?;
        let pixel_selection =
            parse_pixel_selection(req.render.pixel_selection.as_deref()).map_err(WasmError::bad_request)?;

        on_progress("opening", 0.1);

        // 1. Multi-scene mosaic export (`pixel_selection` + `extra_urls`).
        if let Some(method) = pixel_selection
            && !req.render.extra_urls.is_empty()
        {
            let mut all_urls = Vec::with_capacity(1 + req.render.extra_urls.len());
            all_urls.push(url.to_string());
            all_urls.extend(req.render.extra_urls.iter().cloned());
            let resolved_urls: Vec<String> = all_urls.iter().map(|u| self.resolve_uri(u)).collect();

            let opened_cogs: Vec<Arc<OpenedCog>> =
                try_join_all(resolved_urls.iter().map(|u| self.ctx.open_cog(u)))
                    .await
                    .map_err(WasmError::from)?;
            let primary = opened_cogs
                .first()
                .ok_or_else(|| WasmError::bad_request("mosaic export requires at least one URL"))?;
            let geobox = resolve_export_geobox(primary, req)?;

            on_progress("reading", 0.45);
            let total = opened_cogs.len();
            let entries: Vec<SceneEntry> = resolved_urls
                .iter()
                .zip(opened_cogs.iter())
                .enumerate()
                .map(|(i, (uri, cog))| {
                    let reader = CogReader::from_opened(Arc::clone(&self.ctx), Arc::clone(cog));
                    let bbox_3857 = wgs84_bbox_to_3857(reader.info().bounds_wgs84);
                    SceneEntry {
                        uri: uri.clone(),
                        bbox_3857,
                        priority: (total - i) as i64,
                    }
                })
                .collect();

            let catalog = Arc::new(InMemoryCatalog::new(entries));
            let query = MosaicQuery {
                pixel_selection: method,
                max_scenes: total.max(1),
                ..MosaicQuery::default()
            };
            let mosaic = MosaicReader::new(Arc::clone(&self.ctx), catalog, query);
            if is_derived_product(&req.render) {
                let band_count = primary.index.full_res().samples_per_pixel;
                let mut plan =
                    build_render_plan(&req.render, band_count, 1).map_err(WasmError::bad_request)?;
                plan.format = TilerOutputFormat::Raster(OutputFormat::RawF32);
                plan.return_mask = false;
                let raw = mosaic.render(&geobox, &plan).await.map_err(WasmError::from)?;
                on_progress("encoding", 0.85);
                let bytes = encode_derived_raw_f32_cog(
                    &raw.bytes,
                    geobox,
                    req.include_mask,
                    gt_opts,
                )?;
                on_progress("done", 1.0);
                return Ok(bytes);
            }

            let bands = BandSelection::Indices(resolve_export_bands(req, primary));
            let read_opts = ReadOpts {
                bands,
                resample,
                nodata_override: req.render.nodata,
                unscale: req.render.unscale,
                return_mask: true,
                ..ReadOpts::default()
            };
            let mut buf = mosaic.read(&geobox, &read_opts).await.map_err(WasmError::from)?;
            reconcile_crop_nodata(&mut buf, req.render.nodata, req.render.unscale);
            let primary_st = primary.index.full_res().sample_type;
            let uniform_int_dtype = !req.render.unscale
                && opened_cogs
                    .iter()
                    .all(|c| c.index.full_res().sample_type == primary_st)
                && matches!(
                    req.render.pixel_selection.as_deref().map(str::to_ascii_lowercase).as_deref(),
                    Some("first" | "last" | "lowest" | "highest")
                );
            let buf = if uniform_int_dtype {
                retype_buffer_to_sample_type(buf, primary_st)
            } else {
                buf
            };
            on_progress("encoding", 0.85);
            let mut plan = RenderPlan::new(
                RenderStyle::MultiBand {
                    bands_1based: (1..=buf.bands().max(1) as u16).collect(),
                },
                TilerOutputFormat::GeoTiff(gt_opts),
            );
            plan.return_mask = req.include_mask.unwrap_or(!buf.mask.is_all_valid());
            let encoded = encode_raster_buffer(&buf, &plan).map_err(WasmError::from)?;
            on_progress("done", 1.0);
            return Ok(encoded.bytes);
        }

        // 2. Multi-COG derived expression / `sar_rgb` export (`extra_urls` without `pixel_selection`).
        if !req.render.extra_urls.is_empty() {
            let mut all_urls = Vec::with_capacity(1 + req.render.extra_urls.len());
            all_urls.push(url.to_string());
            all_urls.extend(req.render.extra_urls.iter().cloned());
            let resolved_urls: Vec<String> = all_urls.iter().map(|u| self.resolve_uri(u)).collect();

            let cogs: Vec<Arc<OpenedCog>> =
                try_join_all(resolved_urls.iter().map(|u| self.ctx.open_cog(u)))
                    .await
                    .map_err(WasmError::from)?;
            let primary = cogs
                .first()
                .ok_or_else(|| WasmError::bad_request("multi-COG export requires at least one URL"))?;
            let geobox = resolve_export_geobox(primary, req)?;

            on_progress("reading", 0.45);
            let band_count = primary.index.full_res().samples_per_pixel;
            let mut plan = build_render_plan(&req.render, band_count, cogs.len())
                .map_err(WasmError::bad_request)?;
            plan.format = TilerOutputFormat::Raster(OutputFormat::RawF32);
            plan.return_mask = false;
            let raw = MultiCogReader::new(Arc::clone(&self.ctx), cogs)
                .render(&geobox, &plan)
                .await
                .map_err(WasmError::from)?;
            on_progress("encoding", 0.85);
            let bytes = encode_derived_raw_f32_cog(
                &raw.bytes,
                geobox,
                req.include_mask,
                gt_opts,
            )?;
            on_progress("done", 1.0);
            return Ok(bytes);
        }

        // 3. Single-COG path: plain crop (preserving native dtype) vs derived calculation.
        let resolved = self.resolve_uri(url);
        let reader = CogReader::open(Arc::clone(&self.ctx), &resolved)
            .await
            .map_err(WasmError::from)?;
        let geobox = resolve_export_geobox(&reader.cog, req)?;

        on_progress("reading", 0.45);
        if is_derived_product(&req.render) {
            let info = reader.info();
            let mut plan =
                build_render_plan(&req.render, info.band_count, 1).map_err(WasmError::bad_request)?;
            plan.format = TilerOutputFormat::Raster(OutputFormat::RawF32);
            plan.return_mask = false;
            let raw = reader.render(&geobox, &plan).await.map_err(WasmError::from)?;
            on_progress("encoding", 0.85);
            let bytes = encode_derived_raw_f32_cog(
                &raw.bytes,
                geobox,
                req.include_mask,
                gt_opts,
            )?;
            on_progress("done", 1.0);
            return Ok(bytes);
        }

        // Plain crop: read RasterBuffer and encode preserving native SampleType (when not unscaled).
        let bands = BandSelection::Indices(resolve_export_bands(req, &reader.cog));
        let read_opts = ReadOpts {
            bands,
            resample,
            nodata_override: req.render.nodata,
            unscale: req.render.unscale,
            return_mask: true,
            ..ReadOpts::default()
        };
        let mut buf = reader.read(&geobox, &read_opts).await.map_err(WasmError::from)?;
        reconcile_crop_nodata(&mut buf, req.render.nodata, req.render.unscale);
        let buf = if !req.render.unscale {
            retype_buffer_to_sample_type(buf, reader.cog.index.full_res().sample_type)
        } else {
            buf
        };
        on_progress("encoding", 0.85);
        let mut plan = RenderPlan::new(
            RenderStyle::MultiBand {
                bands_1based: (1..=buf.bands().max(1) as u16).collect(),
            },
            TilerOutputFormat::GeoTiff(gt_opts),
        );
        plan.return_mask = req.include_mask.unwrap_or(!buf.mask.is_all_valid());
        let encoded = encode_raster_buffer(&buf, &plan).map_err(WasmError::from)?;
        on_progress("done", 1.0);
        Ok(encoded.bytes)
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use cogzilla_tiler::CogReader;

    fn make_test_u16_cog(width: u32, height: u32, nodata: Option<f64>) -> Bytes {
        let mut data = Vec::with_capacity((width * height * 2) as usize);
        for y in 0..height {
            for x in 0..width {
                let val: u16 = if x < width / 4 && y < height / 4 {
                    0 // nodata corner
                } else {
                    1000 + (x as u16) * 2 + (y as u16)
                };
                data.extend_from_slice(&val.to_le_bytes());
            }
        }
        let spec = EncodeCogSpec {
            width,
            height,
            bands: 1,
            dtype: "uint16".into(),
            epsg: 4326,
            bounds: Some([-122.6, 47.4, -122.0, 47.8]),
            affine: None,
            nodata,
            max_pixels: None,
            write: CogWriteOptions::default(),
        };
        encode_cog_buffer(&data, None, &spec).expect("encode_cog_buffer u16 fixture")
    }

    #[tokio::test]
    async fn plain_crop_preserves_native_u16_dtype_bounds_nodata_and_overviews() {
        let engine = WasmEngine::default();
        let src = make_test_u16_cog(512, 512, Some(0.0));
        engine.register_local_cog("local://src_u16.tif".into(), src);

        let req = CogExportRequest {
            bounds: Some([-122.5, 47.5, -122.1, 47.7]),
            bounds_crs: Some("EPSG:4326".into()),
            crs: Some("native".into()),
            width: Some(512),
            height: Some(512),
            write: CogWriteOptions {
                compression: "deflate".into(),
                predictor: 2,
                tile_size: Some(256),
                overviews: true,
            },
            ..CogExportRequest::default()
        };
        let out = engine
            .export_cog("local://src_u16.tif", &req)
            .await
            .expect("export_cog plain crop");

        // Round-trip re-open through WasmEngine + inspect parsed COG index
        engine.register_local_cog("local://reopened.tif".into(), out);
        let reopened = engine
            .ctx
            .open_cog(&engine.resolve_uri("local://reopened.tif"))
            .await
            .expect("parse exported COG");
        assert_eq!(reopened.index.full_res().width, 512);
        assert_eq!(reopened.index.full_res().height, 512);
        assert_eq!(reopened.index.full_res().sample_type, SampleType::Uint16);
        assert!(reopened.index.ifds.len() > 1, "512x512 COG must include internal overviews");
        assert_eq!(reopened.index.nodata_f64, Some(0.0));

        let meta = engine.open_cog("local://reopened.tif").await.expect("open_cog metadata");
        assert_eq!(meta.width, 512);
        assert_eq!(meta.height, 512);
        assert!((meta.bounds[0] - (-122.5)).abs() < 1e-4);
        assert!((meta.bounds[3] - 47.7).abs() < 1e-4);
    }

    #[tokio::test]
    async fn derived_ndvi_expression_exports_float32_cog_with_expected_pixels() {
        let engine = WasmEngine::default();
        let n = 64 * 64;
        // Band 1 = Red (100), Band 2 = NIR (300) => NDVI = (300 - 100) / (300 + 100) = 0.5
        let mut raw = Vec::with_capacity(n * 2 * 2);
        for _ in 0..n {
            raw.extend_from_slice(&100u16.to_le_bytes());
        }
        for _ in 0..n {
            raw.extend_from_slice(&300u16.to_le_bytes());
        }
        let spec = EncodeCogSpec {
            width: 64,
            height: 64,
            bands: 2,
            dtype: "uint16".into(),
            epsg: 4326,
            bounds: Some([-122.6, 47.4, -122.0, 47.8]),
            affine: None,
            nodata: Some(0.0),
            max_pixels: None,
            write: CogWriteOptions::default(),
        };
        let src = encode_cog_buffer(&raw, None, &spec).unwrap();
        engine.register_local_cog("local://red_nir.tif".into(), src);

        let mut req = CogExportRequest {
            bounds: Some([-122.5, 47.5, -122.1, 47.7]),
            width: Some(64),
            height: Some(64),
            ..CogExportRequest::default()
        };
        req.render.expression = Some("(b2 - b1) / (b2 + b1)".into());
        let out = engine
            .export_cog("local://red_nir.tif", &req)
            .await
            .expect("export_cog NDVI");

        // Verify round-trip pixel value & dtype via WasmEngine + CogReader::read
        engine.register_local_cog("local://ndvi_out.tif".into(), out);
        let reader = CogReader::open(
            Arc::clone(&engine.ctx),
            &engine.resolve_uri("local://ndvi_out.tif"),
        )
        .await
        .unwrap();
        assert_eq!(reader.cog.index.full_res().sample_type, SampleType::Float32);
        assert_eq!(
            reader.cog.index.nodata_f64, None,
            "derived NDVI must not inherit source nodata=0"
        );
        let gb = GeoBox::from_bbox([-122.5, 47.5, -122.1, 47.7], CrsModel::Geographic, 16, 16).unwrap();
        let buf = reader
            .read(
                &gb,
                &ReadOpts {
                    bands: BandSelection::Indices(vec![1]),
                    ..ReadOpts::default()
                },
            )
            .await
            .unwrap();
        let vals = buf.band_to_f32(0).unwrap();
        let center = vals[8 * 16 + 8];
        assert!((center - 0.5).abs() < 1e-3, "expected NDVI ~0.5, got {center}");
    }

    #[tokio::test]
    async fn export_exceeding_max_pixels_fails_fast_with_output_limit_exceeded() {
        let engine = WasmEngine::default();
        let src = make_test_u16_cog(64, 64, None);
        engine.register_local_cog("local://small.tif".into(), src);

        let req = CogExportRequest {
            width: Some(256),
            height: Some(256),
            max_pixels: Some(1024),
            ..CogExportRequest::default()
        };
        let err = engine
            .export_cog("local://small.tif", &req)
            .await
            .expect_err("must reject export exceeding max_pixels");
        assert_eq!(err.code, WasmError::OUTPUT_LIMIT_EXCEEDED);
    }

    #[tokio::test]
    async fn encode_cog_buffer_supports_masked_f32_product_with_affine() {
        let w = 64u32;
        let h = 64u32;
        let mut raw = Vec::with_capacity((w * h * 4) as usize);
        let mut mask = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            for x in 0..w {
                let valid = !(x < 16 && y < 16);
                let v: f32 = if valid { (x + y) as f32 * 0.25 } else { f32::NAN };
                raw.extend_from_slice(&v.to_le_bytes());
                mask.push(if valid { 255 } else { 0 });
            }
        }
        let spec = EncodeCogSpec {
            width: w,
            height: h,
            bands: 1,
            dtype: "float32".into(),
            epsg: 3857,
            bounds: None,
            affine: Some([10.0, 0.0, 500_000.0, 0.0, -10.0, 5_000_000.0]),
            nodata: Some(f64::NAN),
            max_pixels: None,
            write: CogWriteOptions {
                compression: "deflate".into(),
                predictor: 3,
                tile_size: Some(64),
                overviews: false,
            },
        };
        let bytes = encode_cog_buffer(&raw, Some(&mask), &spec).expect("encode masked f32 COG");
        let engine = WasmEngine::default();
        engine.register_local_cog("local://masked_f32.tif".into(), bytes);
        let cog = engine
            .ctx
            .open_cog(&engine.resolve_uri("local://masked_f32.tif"))
            .await
            .expect("parse masked f32 COG");
        assert_eq!(cog.index.full_res().samples_per_pixel, 2, "1 data band + 1 alpha mask band");
        assert_eq!(cog.index.full_res().sample_type, SampleType::Float32);
    }

    #[test]
    fn encode_cog_spec_accepts_nan_string_rejects_singular_affine_and_huge_tile_size() {
        let spec: EncodeCogSpec = serde_json::from_str(
            r#"{"width":16,"height":16,"bands":1,"dtype":"float32","epsg":4269,"bounds":[-122.5,47.5,-122.0,47.8],"nodata":"nan"}"#,
        )
        .expect("deserialize EncodeCogSpec with string nan nodata");
        assert!(spec.nodata.unwrap().is_nan());

        let zero_affine = EncodeCogSpec {
            width: 16,
            height: 16,
            bands: 1,
            dtype: "float32".into(),
            epsg: 3857,
            bounds: None,
            affine: Some([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            nodata: None,
            max_pixels: None,
            write: CogWriteOptions::default(),
        };
        let raw = vec![0u8; 16 * 16 * 4];
        assert!(
            encode_cog_buffer(&raw, None, &zero_affine).is_err(),
            "singular all-zero affine must be rejected"
        );

        let huge_tile = CogWriteOptions {
            tile_size: Some(4096),
            ..CogWriteOptions::default()
        };
        assert_eq!(
            huge_tile.to_geotiff_options().unwrap_err().code,
            WasmError::OUTPUT_LIMIT_EXCEEDED
        );

        // Both scalar `"bands": 2` and array `"bidx": [4, 3, 2]` deserialize via flattened RenderOptions.
        let scalar_req: CogExportRequest =
            serde_json::from_str(r#"{"bands": 2, "width": 32, "height": 32}"#)
                .expect("deserialize scalar bands");
        assert_eq!(scalar_req.render.bidx.unwrap().into_vec(), vec![2]);
        let list_req: CogExportRequest =
            serde_json::from_str(r#"{"bidx": [4, 3, 2], "width": 32, "height": 32}"#)
                .expect("deserialize array bidx");
        assert_eq!(list_req.render.bidx.unwrap().into_vec(), vec![4, 3, 2]);
    }
}
