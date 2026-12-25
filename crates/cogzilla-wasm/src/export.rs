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
#[cfg(feature = "mosaic")]
use cogzilla_tiler::Selection;
use cogzilla_tiler::geo::cog_native_epsg_and_bounds;
use cogzilla_tiler::geotiff::GeoTiffWriteOptions;
use cogzilla_tiler::output::DefaultBands;
use cogzilla_tiler::{
    Affine2D, AlignedF32Slab, BandMeta, BandSelection, CogReader, Compression, CrsModel,
    DatasetReader, GeoBox, GeoTiffBufferMask, MultiCogReader, NativeCrop, OpenedCog, OutputFormat,
    RasterBuffer, RasterMask, RasterPlanes, RasterStorage, ReadOpts, ResampleMode, SampleType,
    TilerOutputFormat, encode_geotiff_from_buffer, geotiff_mask_placement,
};
use futures_util::future::try_join_all;
use serde::{Deserialize, Serialize};

use crate::engine::{WasmEngine, WasmError};
#[cfg(feature = "mosaic")]
use crate::options::parse_pixel_selection;
use crate::options::{
    RenderOptions, build_render_plan, deserialize_opt_nodata, non_empty_trimmed, parse_resample,
};

/// Default safety cap on output raster pixels (`2048 × 2048 = 4,194,304` pixels) to keep browser
/// linear memory bounded by default. Callers may raise this up to [`HARD_MAX_EXPORT_PIXELS`].
pub const DEFAULT_MAX_EXPORT_PIXELS: u64 = 4_194_304;

/// Absolute pixel ceiling for all exports. Standalone [`encode_cog_buffer`] bypasses the
/// tiler reader and can exceed [`MAX_EXPORT_AXIS`] within this pixel and working memory budget.
pub const HARD_MAX_EXPORT_PIXELS: u64 = 67_108_864;

/// Largest dimension the tiler bbox reader accepts without silently clamping the grid.
pub const MAX_EXPORT_AXIS: u32 = 4096;

/// Maximum estimated working memory for one export (1 GiB).
pub const MAX_EXPORT_WORKING_BYTES: u64 = 1024 * 1024 * 1024;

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
        let compression = if self.compression.trim().is_empty() {
            Compression::Deflate
        } else {
            let parsed = GeoTiffWriteOptions::parse_compression(&self.compression)
                .map_err(WasmError::bad_request)?;
            #[cfg(target_arch = "wasm32")]
            if parsed == Compression::Zstd {
                return Err(WasmError::unsupported(
                    "COG zstd encoding is not supported on wasm32 (use 'deflate' or 'none')",
                ));
            }
            parsed
        };
        let predictor = GeoTiffWriteOptions::parse_predictor_code(self.predictor)
            .map_err(WasmError::bad_request)?;
        let tile_size =
            GeoTiffWriteOptions::validate_tile_size(self.tile_size, Some(MAX_EXPORT_TILE_SIZE))
                .map_err(|e| match e {
                    cogzilla_tiler::geotiff::TileSizeError::ExceedsMax { .. } => {
                        WasmError::new(WasmError::OUTPUT_LIMIT_EXCEEDED, e.to_string())
                    }
                    cogzilla_tiler::geotiff::TileSizeError::NotMultipleOf16 { .. } => {
                        WasmError::bad_request(e.to_string())
                    }
                })?;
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
    /// Include a 1-bit dataset mask (`None` = auto: iff any pixel is invalid; `Some(true)` =
    /// always; `Some(false)` = omit). Where bands miss different pixels, which one mask cannot
    /// express, nodata alone marks them. A plain crop of a source with an alpha band keeps that
    /// band, and `Some(false)` omits it. The mask joins it only where GDAL would not read the
    /// alpha as validity.
    /// Canonical JSON key is `return_mask`; legacy spelling `include_mask` is accepted as a
    /// backwards-compatible alias (#973).
    #[serde(rename = "return_mask", alias = "include_mask")]
    pub include_mask: Option<bool>,
    /// Optional calculation, band selection (`bidx` / `bands` scalar or array), and reading options
    /// (`expression`, `algorithm`, `extra_urls`, `pixel_selection`, `resampling`/`reproject`,
    /// `nodata`, `unscale`, etc.).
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

fn parse_epsg_str(raw: &str, native_epsg: Option<u16>) -> Result<(u32, CrsModel), WasmError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("native") {
        let code = native_epsg.map(u32::from).ok_or_else(|| {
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
    let code: u32 = code_str.parse().map_err(|_| {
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

// Match the TIFF writer's pyramid_dims. Each edge tile occupies a full
// square, and compression cannot be assumed to reduce the payload.
fn encoded_pixels(mut width: u32, mut height: u32, options: GeoTiffWriteOptions) -> Option<u64> {
    let Some(tile) = options.tile_size else {
        return Some(u64::from(width) * u64::from(height));
    };
    let mut total = 0u64;
    loop {
        let padded_width = u64::from(width.div_ceil(tile)) * u64::from(tile);
        let padded_height = u64::from(height.div_ceil(tile)) * u64::from(tile);
        total = total.checked_add(padded_width.checked_mul(padded_height)?)?;
        if !options.overviews || width.max(height) <= tile {
            return Some(total);
        }
        width = width.div_ceil(2);
        height = height.div_ceil(2);
    }
}

fn check_export_budget(
    width: u32,
    height: u32,
    bands: usize,
    out_bytes_per_sample: usize,
    double_read: bool,
    options: GeoTiffWriteOptions,
    include_mask: bool,
) -> Result<(), WasmError> {
    let pixels = u64::from(width) * u64::from(height);
    let estimate = || {
        // Reserve the byte mask of every level, and its packed form, for automatic
        // masks until validity is known after reading.
        let encoded_bands = u16::try_from(bands).ok()?;
        let level_pixels = encoded_pixels(width, height, options)?;
        let payload = level_pixels
            .checked_mul(u64::from(encoded_bands))?
            .checked_mul(out_bytes_per_sample as u64)?
            .checked_add(if include_mask {
                level_pixels.checked_add(level_pixels.div_ceil(8))?
            } else {
                0
            })?;

        // F32 read slab, typed output, optional second 4-byte copy (derived RawF32
        // bytes, f64 reads, or joining alpha to the data bands), plus one reusable
        // band's worth of f64 scratch and a byte mask per pixel.
        let samples = pixels.checked_mul(bands as u64)?;
        let bytes_per_sample =
            (out_bytes_per_sample as u64).checked_add(if double_read { 8 } else { 4 })?;
        samples
            .checked_mul(bytes_per_sample)?
            .checked_add(pixels.checked_mul(9)?)?
            .checked_add(payload)
    };
    if estimate().is_none_or(|bytes| bytes > MAX_EXPORT_WORKING_BYTES) {
        return Err(WasmError::new(
            WasmError::OUTPUT_LIMIT_EXCEEDED,
            format!(
                "export of {pixels} pixels across {bands} bands exceeds the band or working memory limit"
            ),
        ));
    }
    Ok(())
}

fn resolve_export_geobox(cog: &OpenedCog, req: &CogExportRequest) -> Result<GeoBox, WasmError> {
    let (native_epsg, native_bounds) = cog_native_epsg_and_bounds(cog);
    let (dst_epsg, dst_crs) = parse_epsg_str(req.crs.as_deref().unwrap_or("native"), native_epsg)?;

    let native_crs_for_transform = || -> Result<CrsModel, WasmError> {
        let code = native_epsg.map(u32::from).ok_or_else(|| {
            WasmError::unsupported(
                "source COG has a custom or non-EPSG native CRS; specify explicit export bounds in EPSG:4326 or EPSG:3857",
            )
        })?;
        CrsModel::from_epsg(code)
            .map_err(|e| WasmError::unsupported(format!("unsupported native EPSG:{code}: {e}")))
    };

    let project_to_dst = |src: &CrsModel, bounds: [f64; 4]| {
        if *src == dst_crs {
            return Some(bounds);
        }
        src.transformer_to(&dst_crs)
            .bounds(cogzilla_tiler::Bounds::from_array(bounds))
            .ok()
            .map(|out| out.to_array())
    };

    // Determine target bounds in `dst_crs`.
    let dst_bounds = if let Some(raw_bounds) = req.bounds {
        let b = validate_bounds(raw_bounds, "export")?;
        let (_src_epsg, src_crs) = parse_epsg_str(
            req.bounds_crs.as_deref().unwrap_or("EPSG:4326"),
            native_epsg,
        )?;
        project_to_dst(&src_crs, b).ok_or_else(|| {
            WasmError::bad_request("failed to project export bounds into target CRS")
        })?
    } else {
        let nat_crs = native_crs_for_transform()?;
        project_to_dst(&nat_crs, native_bounds).ok_or_else(|| {
            WasmError::bad_request("failed to project source bounds into target CRS")
        })?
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
                .and_then(|nat_crs| project_to_dst(&nat_crs, native_bounds))
                .unwrap_or(dst_bounds);
            let span_x = (src_in_dst[2] - src_in_dst[0]).abs();
            let span_y = (src_in_dst[3] - src_in_dst[1]).abs();
            let (px_x, px_y) = if span_x > 0.0 && span_y > 0.0 && full.width > 0 && full.height > 0
            {
                (
                    span_x / f64::from(full.width),
                    span_y / f64::from(full.height),
                )
            } else {
                (
                    (dst_bounds[2] - dst_bounds[0]) / 512.0,
                    (dst_bounds[3] - dst_bounds[1]) / 512.0,
                )
            };
            let w = ((dst_bounds[2] - dst_bounds[0]) / px_x).round().max(1.0);
            let h = ((dst_bounds[3] - dst_bounds[1]) / px_y).round().max(1.0);
            (
                w.min(f64::from(u32::MAX)) as u32,
                h.min(f64::from(u32::MAX)) as u32,
                dst_bounds,
            )
        }
    };

    check_pixel_limit(width, height, req.max_pixels)?;
    if width > MAX_EXPORT_AXIS || height > MAX_EXPORT_AXIS {
        return Err(WasmError::new(
            WasmError::OUTPUT_LIMIT_EXCEEDED,
            format!("export grid {width}x{height} exceeds the {MAX_EXPORT_AXIS} pixel axis limit"),
        ));
    }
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

fn bytes_to_raster_planes(
    raw: &[u8],
    sample_type: SampleType,
    expected_samples: usize,
) -> Result<RasterPlanes, WasmError> {
    if !matches!(
        sample_type,
        SampleType::Uint8
            | SampleType::Int8
            | SampleType::Uint16
            | SampleType::Int16
            | SampleType::Uint32
            | SampleType::Int32
            | SampleType::Float32
            | SampleType::Float64
    ) {
        return Err(WasmError::unsupported(format!(
            "unsupported GeoTIFF encode dtype {}",
            sample_type.variant_name()
        )));
    }
    RasterPlanes::from_le_bytes(raw, sample_type, expected_samples).map_err(|e| match e {
        cogzilla_tiler::TilerError::BadRequest(msg) => WasmError::bad_request(msg),
        other => WasmError::bad_request(other.to_string()),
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
    let epsg = u32::from(spec.epsg);
    let crs = CrsModel::from_epsg(epsg)
        .map_err(|e| WasmError::unsupported(format!("unsupported EPSG:{epsg}: {e}")))?;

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
            gb.epsg = Some(epsg);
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
            gb.epsg = Some(epsg);
            gb
        }
    };

    let pixels = (spec.width as usize)
        .checked_mul(spec.height as usize)
        .ok_or_else(|| WasmError::bad_request("pixel count overflow"))?;
    let bands = spec.bands as usize;
    let return_mask = mask_bytes.is_some_and(|mask| mask.contains(&0));
    check_export_budget(
        spec.width,
        spec.height,
        bands,
        sample_type.bytes_per_sample(),
        false,
        gt_opts,
        return_mask,
    )?;
    let total_samples = bands
        .checked_mul(pixels)
        .ok_or_else(|| WasmError::bad_request("sample count overflow"))?;

    let planes = bytes_to_raster_planes(raw_bytes, sample_type, total_samples)?;
    let mask = match mask_bytes {
        Some(m) => {
            if m.len() != pixels {
                return Err(WasmError::bad_request(format!(
                    "mask length mismatch: expected {pixels} bytes, got {}",
                    m.len()
                )));
            }
            let alpha: Vec<u8> = m.iter().map(|&v| if v != 0 { 255 } else { 0 }).collect();
            RasterMask::AlphaU8(alpha)
        }
        None => RasterMask::AllValid,
    };

    let band_meta = (0..bands)
        .map(|_| BandMeta {
            nodata: spec.nodata,
            ..BandMeta::default()
        })
        .collect();
    let buf = RasterBuffer::try_new(
        geobox,
        RasterStorage::ContiguousChw {
            bands,
            data: planes,
        },
        mask,
        band_meta,
    )?;

    let placement = if return_mask {
        geotiff_mask_placement(&buf)
    } else {
        GeoTiffBufferMask::None
    };
    Ok(encode_geotiff_from_buffer(&buf, gt_opts, placement)?.bytes)
}

fn build_crop_read_opts(
    req: &CogExportRequest,
    cog: &OpenedCog,
    resample: ResampleMode,
    geobox: &GeoBox,
    gt_opts: GeoTiffWriteOptions,
    retype_to: Option<SampleType>,
) -> Result<ReadOpts, WasmError> {
    let bands = resolve_export_bands(req, cog);
    let full = cog.index.full_res();
    let alpha = full
        .alpha_channel()
        .is_some_and(|(i, _)| req.include_mask != Some(false) && !bands.contains(&(i as u16 + 1)));
    check_export_budget(
        geobox.width,
        geobox.height,
        bands.len() + usize::from(alpha),
        retype_to.unwrap_or(SampleType::Float32).bytes_per_sample(),
        alpha || full.sample_type.needs_f64(),
        gt_opts,
        req.include_mask.unwrap_or(true),
    )?;
    // Preserve budget errors for oversized exports, then validate before any block read.
    if req.render.bidx.is_some() {
        cogzilla_tiler::validate_bidx_selection(&bands, cogzilla_tiler::MAX_BIDX_BANDS)
            .map_err(WasmError::bad_request)?;
    }
    Ok(ReadOpts {
        bands: BandSelection::Indices(bands),
        resample,
        nodata_override: req.render.nodata,
        unscale: req.render.unscale,
        return_mask: true,
        ..ReadOpts::default()
    })
}

fn finish_crop_export(
    mut crop: NativeCrop,
    req: &CogExportRequest,
    gt_opts: GeoTiffWriteOptions,
    retype_to: Option<SampleType>,
    on_progress: &mut impl FnMut(&'static str, f32),
) -> Result<Bytes, WasmError> {
    crop.buffer_mut()
        .reconcile_crop_nodata(req.render.nodata, req.render.unscale);
    on_progress("encoding", 0.85);
    // Mixed-type and other unscaled crops are `Float32`, even if their samples were read in `f64`.
    let target = retype_to.unwrap_or(SampleType::Float32);
    let out = crop.encode_geotiff(Some(target), req.include_mask, gt_opts)?;
    on_progress("done", 1.0);
    Ok(out.bytes)
}

/// Nodata and band scaling that every scene of a mosaic agrees on. Mosaic reads return none.
#[cfg(feature = "mosaic")]
fn restore_shared_band_meta(
    buf: &mut RasterBuffer,
    bands: &BandSelection,
    cogs: &[Arc<OpenedCog>],
) {
    let BandSelection::Indices(bands) = bands else {
        return;
    };
    let Some((first, rest)) = cogs.split_first() else {
        return;
    };
    if buf.bands() != bands.len() {
        return;
    }
    let nodata = first.index.nodata_f64;
    let same_nodata = rest.iter().all(|c| c.index.nodata_f64 == nodata);
    for (meta, &band) in buf.band_meta_mut().iter_mut().zip(bands) {
        let band = usize::from(band - 1);
        let scaling = |c: &OpenedCog| (c.index.band_scale_f64(band), c.index.band_offset_f64(band));
        if rest.iter().all(|c| scaling(c) == scaling(first)) {
            (meta.scale, meta.offset) = scaling(first);
        }
        if same_nodata {
            meta.nodata = nodata;
        }
    }
}

fn resolve_export_bands(req: &CogExportRequest, cog: &OpenedCog) -> Vec<u16> {
    if let Some(ref b) = req.render.bidx {
        return b.clone().into_vec();
    }
    DefaultBands::of(cog.index.full_res()).iter().collect()
}

/// Wrap raw CHW `f32` bytes (produced by `render(..., OutputFormat::RawF32)` for derived
/// expressions, DEM algorithms, or SAR filters) into a `RasterBuffer` and encode via the unified
/// tiled COG encoder.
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
    check_export_budget(
        geobox.width,
        geobox.height,
        bands,
        4,
        true,
        gt_opts,
        include_mask.unwrap_or(true),
    )?;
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
    let buf = RasterBuffer::try_new(
        geobox,
        RasterStorage::ContiguousChw {
            bands,
            data: RasterPlanes::F32(slab),
        },
        mask,
        band_meta,
    )?;
    let crop = NativeCrop::from_buffer(buf);
    Ok(crop.encode_geotiff(None, include_mask, gt_opts)?.bytes)
}

async fn render_derived_export(
    reader: &impl DatasetReader,
    geobox: GeoBox,
    req: &CogExportRequest,
    bands: DefaultBands,
    asset_count: usize,
    gt_opts: GeoTiffWriteOptions,
    on_progress: &mut impl FnMut(&'static str, f32),
) -> Result<Bytes, WasmError> {
    let mut plan =
        build_render_plan(&req.render, bands, asset_count).map_err(WasmError::bad_request)?;
    check_export_budget(
        geobox.width,
        geobox.height,
        plan.style.output_bands(),
        4,
        true,
        gt_opts,
        req.include_mask.unwrap_or(true),
    )?;
    plan.format = TilerOutputFormat::Raster(OutputFormat::RawF32);
    plan.return_mask = false;
    let raw = reader
        .render(&geobox, &plan)
        .await
        .map_err(WasmError::from)?;
    on_progress("encoding", 0.85);
    let bytes = encode_derived_raw_f32_cog(&raw.bytes, geobox, req.include_mask, gt_opts)?;
    on_progress("done", 1.0);
    Ok(bytes)
}

impl WasmEngine {
    async fn open_export_cogs(
        &self,
        url: &str,
        extra_urls: &[String],
    ) -> Result<(Vec<String>, Vec<Arc<OpenedCog>>), WasmError> {
        let resolved_urls = self.resolve_urls(url, extra_urls);
        let cogs = try_join_all(resolved_urls.iter().map(|u| self.ctx.open_cog(u)))
            .await
            .map_err(WasmError::from)?;
        Ok((resolved_urls, cogs))
    }

    /// Export a selected area of a local or remote COG (plain crop preserving native dtype,
    /// derived expression/DEM/SAR product, or multi-scene mosaic) as a lossless, tiled Cloud
    /// Optimized GeoTIFF with internal overviews (`#1872`).
    pub async fn export_cog(&self, url: &str, req: &CogExportRequest) -> Result<Bytes, WasmError> {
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
        let resample =
            parse_resample(req.render.reproject.as_deref()).map_err(WasmError::bad_request)?;
        #[cfg(feature = "mosaic")]
        let pixel_selection = parse_pixel_selection(req.render.pixel_selection.as_deref())
            .map_err(WasmError::bad_request)?;

        on_progress("opening", 0.1);

        // 1. Multi-scene mosaic export (`pixel_selection` + `extra_urls`).
        #[cfg(feature = "mosaic")]
        if let Some(method) = pixel_selection
            && !req.render.extra_urls.is_empty()
        {
            let (resolved_urls, opened_cogs) =
                self.open_export_cogs(url, &req.render.extra_urls).await?;
            let primary = opened_cogs
                .first()
                .ok_or_else(|| WasmError::bad_request("mosaic export requires at least one URL"))?;
            let geobox = resolve_export_geobox(primary, req)?;

            on_progress("reading", 0.45);
            let mosaic = self.build_mosaic_reader(&resolved_urls, &opened_cogs, method);
            if is_derived_product(&req.render) {
                let bands = DefaultBands::of(primary.index.full_res());
                return render_derived_export(
                    &mosaic,
                    geobox,
                    req,
                    bands,
                    1,
                    gt_opts,
                    &mut on_progress,
                )
                .await;
            }

            let primary_st = primary.index.full_res().sample_type;
            let uniform_int_dtype = !req.render.unscale
                && opened_cogs
                    .iter()
                    .all(|c| c.index.full_res().sample_type == primary_st)
                && matches!(
                    method,
                    Selection::First | Selection::Lowest | Selection::Highest
                );
            let retype_to = uniform_int_dtype.then_some(primary_st);
            let read_opts =
                build_crop_read_opts(req, primary, resample, &geobox, gt_opts, retype_to)?;
            let mut buf = mosaic
                .read(&geobox, &read_opts)
                .await
                .map_err(WasmError::from)?;
            // Raw samples of these methods keep the meaning they have in the scenes.
            if retype_to.is_some() {
                restore_shared_band_meta(&mut buf, &read_opts.bands, &opened_cogs);
            }
            let crop = NativeCrop::from_buffer(buf);
            return finish_crop_export(crop, req, gt_opts, retype_to, &mut on_progress);
        }

        // 2. Multi-COG derived expression / `sar_rgb` export (`extra_urls` without `pixel_selection`).
        if !req.render.extra_urls.is_empty() {
            let (_, cogs) = self.open_export_cogs(url, &req.render.extra_urls).await?;
            let primary = cogs.first().ok_or_else(|| {
                WasmError::bad_request("multi-COG export requires at least one URL")
            })?;
            let geobox = resolve_export_geobox(primary, req)?;

            on_progress("reading", 0.45);
            let bands = DefaultBands::of(primary.index.full_res());
            let asset_count = cogs.len();
            let reader = MultiCogReader::new(Arc::clone(&self.ctx), cogs);
            return render_derived_export(
                &reader,
                geobox,
                req,
                bands,
                asset_count,
                gt_opts,
                &mut on_progress,
            )
            .await;
        }

        // 3. Single-COG path: plain crop (preserving native dtype) vs derived calculation.
        let resolved = self.resolve_uri(url);
        let reader = CogReader::open(Arc::clone(&self.ctx), &resolved)
            .await
            .map_err(WasmError::from)?;
        let geobox = resolve_export_geobox(&reader.cog, req)?;

        on_progress("reading", 0.45);
        if is_derived_product(&req.render) {
            let bands = DefaultBands::of(reader.cog.index.full_res());
            return render_derived_export(
                &reader,
                geobox,
                req,
                bands,
                1,
                gt_opts,
                &mut on_progress,
            )
            .await;
        }

        // Plain crop: keep the source type. Unscaled samples are fractional, so of those only
        // `Float64` keeps its type: `Float32` would turn `1e39` into `inf` (#3088).
        let source_type = reader.cog.index.full_res().sample_type;
        let retype_to =
            (!req.render.unscale || source_type == SampleType::Float64).then_some(source_type);
        let read_opts =
            build_crop_read_opts(req, &reader.cog, resample, &geobox, gt_opts, retype_to)?;
        let explicit = req.render.bidx.clone().map(|bidx| bidx.into_vec());
        let crop = reader
            .read_native_crop(&geobox, explicit.as_deref(), req.include_mask, &read_opts)
            .await
            .map_err(WasmError::from)?;
        finish_crop_export(crop, req, gt_opts, retype_to, &mut on_progress)
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;

#[cfg(all(test, not(target_arch = "wasm32")))]
mod fidelity_tests;
