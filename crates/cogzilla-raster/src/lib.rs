#![deny(unsafe_code)]
#![warn(missing_debug_implementations)]
#![warn(unreachable_pub)]
#![cfg_attr(not(test), warn(clippy::unwrap_used, clippy::expect_used))]

//! Shared raster vocabulary across all cogzilla crates (`SampleType`, `Affine2D`, and `DemAlgorithm`).
//!
//! Kept format-agnostic with zero dependencies so TIFF, Zarr, kernel, codec, projection,
//! IO, GPU, and server crates share one definition of pixel sample types, 2D geotransforms,
//! and DEM algorithm descriptors.
//!
//! # Where to Find Common Operations
//!
//! | Operation | Where to find it |
//! |---|---|
//! | Represent and inspect pixel sample types | [`SampleType`], [`SampleType::from_numpy_name`], [`SampleType::bytes_per_sample`], [`ParseEnumError`] |
//! | Convert between pixel `(col, row)` and CRS `(x, y)` | [`Affine2D`], [`Affine2D::from_gdal`], [`Affine2D::forward`], [`Affine2D::invert`], [`DEFAULT_SUBPIXEL_TOLERANCE`] |
//! | Work with bounding boxes, sizes, windows, ranges, bands, and CRS tags | [`Bounds`], [`Size`], [`PixelWindow`], [`ValueRange`], [`ByteRange`], [`BandIndex`], [`Crs`], [`bboxes_intersect`] |
//! | Convert Web Mercator (`EPSG:3857`) tiles & coordinates | [`TileCoord`], [`tile_bounds_3857`], [`tile_ground_dxy_3857`], [`lonlat_deg_to_mercator`], [`lonlat_deg_to_mercator_checked`], [`mercator_to_lonlat_deg`] |
//! | Store 64-byte SIMD-aligned decoded raster tiles & checked samples | [`AlignedF32Slab`], [`BandData`], [`BandData::sample`], [`BandValidity`], [`Sample`], [`SampleValue`], [`DecodedBand`], [`DecodedTile`], [`BlockStats`] |
//! | Carry GeoTIFF GeoKeys, GCP polynomials, RPCs, and geographic EPSG checks | [`GeoKeys`], [`GcpPoly`], [`GcpFit`], [`fit_gcps`], [`RpcCoeffs`], [`is_geographic_epsg`], [`WGS84_LIKE_GCS`] |
//! | Select DEM terrain, curvature, and openness modes | [`DemAlgorithm`], [`CurvatureKind`], [`OpennessKind`] |
//! | Configure SAR, speckle, pansharpen, and temporal ops | [`ComplexMode`], [`SpeckleAlgorithm`], [`PansharpenMethod`], [`PansharpenParams`], [`TemporalOp`] |
//! | Normalize validity masks, exact integer conversions, & inspect `.npy` headers | [`is_valid_mask_sample`], [`retype_value_with_mask`], [`exact_i64_from_f64`], [`exact_u64_from_f64`], [`f32_npy_shape`] |
//! | Percent-encode URIs, escape XML, and normalize paths | [`text::percent_encode_component`], [`text::percent_encode_path`], [`text::percent_decode_utf8`], [`text::xml_escape`], [`text::normalize_path_segments`] |
//! | Share GPU statistics & mosaic pixel-selection types | [`GpuBandStats`], [`GpuWeightedBandStats`], [`GpuPixelSelection`] |
//!
//! # Example
//!
//! Construct a 2D geotransform, parse a [`SampleType`], compute Web Mercator tile bounds, and
//! perform checked sample reads on [`BandData`] (no external files or network required):
//!
//! ```
//! use std::str::FromStr;
//! use cogzilla_raster::{
//!     Affine2D, BandData, SampleType, SampleValue, TileCoord, tile_bounds_3857,
//! };
//!
//! let gt = [500_000.0, 10.0, 0.0, 4_500_000.0, 0.0, -10.0];
//! let affine = Affine2D::from_gdal(gt);
//! assert_eq!(affine.to_gdal(), gt);
//! assert_eq!(affine.forward(0.5, 0.5), (500_005.0, 4_499_995.0));
//! let inv = affine.invert().expect("non-singular transform");
//! assert_eq!(inv.forward(500_005.0, 4_499_995.0), (0.5, 0.5));
//!
//! let dtype = SampleType::from_str("uint16")?;
//! assert_eq!(dtype, SampleType::Uint16);
//! assert_eq!(dtype.bytes_per_sample(), 2);
//!
//! let (min_x, min_y, max_x, max_y) = tile_bounds_3857(TileCoord { z: 0, x: 0, y: 0 });
//! assert!(min_x < max_x && min_y < max_y);
//!
//! let band = BandData::U16 {
//!     data: vec![10, 0, 25].into_boxed_slice(),
//!     nodata: Some(0),
//! };
//! let s0 = band.sample(0).expect("index 0 in bounds");
//! assert_eq!(s0.value, SampleValue::U16(10));
//! assert!(s0.valid);
//! let s1 = band.sample(1).expect("index 1 in bounds");
//! assert!(!s1.valid);
//! # Ok::<(), cogzilla_raster::ParseEnumError>(())
//! ```

pub mod coord_scale;
pub mod datetime;
pub mod dem;
pub mod env_parse;
pub mod flatbuffers;
pub mod fs_identity;
#[cfg(feature = "geojson")]
pub mod geojson;
pub mod georef;
pub mod hash;
pub mod mercator;
pub mod pansharpen;
#[allow(unsafe_code)]
pub mod slab;
pub mod speckle;
#[doc(hidden)]
pub mod telemetry;
pub mod temporal;
pub mod text;
pub mod uri;
pub mod vocab;
pub mod wkb;
pub mod work;
pub use dem::{CurvatureKind, DemAlgorithm, OpennessKind};
pub use fs_identity::LocalFileIdentity;
pub use georef::{
    GcpFit, GcpPoly, GeoKeys, RpcCoeffs, WGS84_LIKE_GCS, fit_gcps, is_geographic_epsg,
};
pub use mercator::{
    ORIGIN_SHIFT, TileCoord, WEB_MERCATOR_MAX_LAT, WEB_MERCATOR_R, lonlat_deg_to_mercator,
    lonlat_deg_to_mercator_checked, mercator_cos_lat, mercator_to_lonlat_deg,
    mercator_to_lonlat_rad, tile_bounds_3857, tile_ground_dxy_3857,
};

/// Nearest source cell for a full-precision pixel-center coordinate, with ties going to the
/// higher index (`0.5` -> `1`, `0.5_f64.next_down()` -> `0`).
#[inline(always)]
pub fn nearest_index_f64(x: f64) -> i32 {
    let f = x.floor();
    (f as i32).saturating_add(i32::from(x - f >= 0.5))
}
pub use pansharpen::{PansharpenMethod, PansharpenParams};
pub use slab::{
    AlignedF32Slab, BandData, BandValidity, BlockStats, DecodedBand, DecodedTile, Sample,
    SampleValue,
};
pub use speckle::SpeckleAlgorithm;
pub use temporal::TemporalOp;
pub use vocab::{BandIndex, Bounds, ByteRange, Crs, LonSpan, PixelWindow, Size, ValueRange};
pub use work::{
    WorkError, WorkingMemoryBudget, WorkingMemoryDenialSnapshot, WorkingMemoryLease,
    WorkingMemorySite, WorkingMemorySiteDenialSnapshot, WorkingMemorySnapshot,
    checked_working_bytes,
};

/// High-level cause classification shared across all Cogzilla library error types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ErrorKind {
    /// The caller cancelled the work.
    Cancelled,
    /// Malformed or invalid caller input (bad URI, invalid parameters, invalid CRS/projection).
    InvalidInput,
    /// Requested dataset, asset, object, or tile matrix set does not exist.
    NotFound,
    /// Query falls outside the dataset's spatial, temporal, or zoom extent (or produced no content).
    OutOfBounds,
    /// Access refused by policy allowlist or upstream authentication/authorization (HTTP 401/403).
    Forbidden,
    /// Feature, compression, sample format, codec, or operation is not supported.
    Unsupported,
    /// Request or payload exceeded a configured policy cap or size limit.
    LimitExceeded,
    /// Remote origin or upstream service failed (HTTP 5xx, transport error, source mutated mid-read).
    Upstream,
    /// Request or upstream operation timed out.
    Timeout,
    /// Input file, metadata, or compressed stream is structurally corrupt or truncated.
    Corrupt,
    /// Local filesystem or generic I/O failure.
    Io,
    /// Unexpected internal error.
    Internal,
}

/// Whether per-pixel alpha/nodata mask application is active when decoding source blocks.
///
/// Distinguishes masked decodes ([`DecodeMask::Apply`], the default) from unmasked decodes
/// ([`DecodeMask::Bypass`], used when `return_mask = false` on a dataset with an alpha or mask
/// band) so GPU slab caches never alias masked and unmasked slabs for the same IFD.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum DecodeMask {
    /// Apply alpha/mask bands during block decode (default).
    #[default]
    Apply,
    /// Bypass alpha/mask application during block decode (preserving raw values under alpha=0).
    Bypass,
}

impl DecodeMask {
    /// Resolve the decode mask mode given whether the source IFD has an alpha/mask band
    /// and whether the caller requested mask application (`return_mask`).
    #[inline]
    pub const fn from_mask_mode(has_alpha_or_mask: bool, return_mask: bool) -> Self {
        if !return_mask && has_alpha_or_mask {
            Self::Bypass
        } else {
            Self::Apply
        }
    }
}

/// Whether a floating-point validity mask sample represents a valid pixel.
///
/// Works uniformly across both mask conventions used in cogzilla:
/// - `.npy` masks (`255.0` valid / `0.0` masked), and
/// - retyped float GeoTIFF / `.npy` masks (`MAX` valid / `MIN` masked).
///
/// Checking `m.is_finite() && m > 0.0` ensures negative mask sentinels (such as `f32::MIN`)
/// are treated as masked rather than valid (#574).
#[inline(always)]
pub fn is_valid_mask_sample(m: f64) -> bool {
    m.is_finite() && m > 0.0
}

/// Convert a finite integral `f64` into an exact `i64` if it lies within `i64::MIN..=i64::MAX`.
///
/// Rejects `NaN`, infinities, fractional values, and `2^63` (`i64::MAX as f64` rounds up to `2^63`).
#[inline]
pub fn exact_i64_from_f64(v: f64) -> Option<i64> {
    if v.is_finite()
        && v.fract() == 0.0
        && ((i64::MIN as f64)..9_223_372_036_854_775_808.0).contains(&v)
    {
        Some(v as i64)
    } else {
        None
    }
}

/// Convert a finite non-negative integral `f64` into an exact `u64` if it lies within `0..=u64::MAX`.
///
/// Rejects `NaN`, infinities, negative values, fractional values, and `2^64`.
#[inline]
pub fn exact_u64_from_f64(v: f64) -> Option<u64> {
    if v.is_finite()
        && v.fract() == 0.0
        && (0.0..18_446_744_073_709_551_616.0).contains(&v)
    {
        Some(v as u64)
    } else {
        None
    }
}

/// Normalize a sample `v` against its pixel's optional mask sample before retyping:
/// a `NaN` on a pixel the mask marks valid (e.g. an asymmetric per-band nodata pixel in a
/// multi-band raster) becomes `nodata_fill.unwrap_or(0.0)` so the raster's own nodata
/// sentinel (such as `-9999.0`) is preserved instead of silently turning into `0.0` (#636).
#[inline(always)]
pub fn retype_value_with_mask(v: f64, mask_sample: Option<f64>, nodata_fill: Option<f64>) -> f64 {
    if v.is_nan() && mask_sample.is_some_and(is_valid_mask_sample) {
        nodata_fill.unwrap_or(0.0)
    } else {
        v
    }
}

/// Parsed NumPy `.npy` v1/v2/v3 header metadata and payload byte offset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NpyHeader<'a> {
    /// Format major version (`1`, `2`, or `3`).
    pub major: u8,
    /// Format minor version.
    pub minor: u8,
    /// Raw NumPy dtype descriptor (e.g. `"<f4"`, `"|u1"`).
    pub descr: &'a str,
    /// Whether the array is stored in Fortran (column-major) order.
    pub fortran_order: bool,
    /// Array dimensions in header order.
    pub shape: Vec<usize>,
    /// Byte offset where the raw array payload starts.
    pub data_offset: usize,
}

/// Parse a NumPy `.npy` v1/v2/v3 header, returning its descriptor, order, shape, and payload offset.
pub fn parse_npy_header(npy: &[u8]) -> Option<NpyHeader<'_>> {
    if npy.get(..6)? != b"\x93NUMPY" {
        return None;
    }
    let major = *npy.get(6)?;
    let minor = *npy.get(7)?;
    let (hdr_off, head_len) = match major {
        1 => (
            10usize,
            usize::from(u16::from_le_bytes([*npy.get(8)?, *npy.get(9)?])),
        ),
        2 | 3 => (
            12usize,
            u32::from_le_bytes([*npy.get(8)?, *npy.get(9)?, *npy.get(10)?, *npy.get(11)?]) as usize,
        ),
        _ => return None,
    };
    let data_offset = hdr_off.checked_add(head_len)?;
    let dict = std::str::from_utf8(npy.get(hdr_off..data_offset)?).ok()?;
    let descr = dict.split("'descr': '").nth(1)?.split('\'').next()?;
    let fortran_order = if dict.contains("'fortran_order': False") {
        false
    } else if dict.contains("'fortran_order': True") {
        true
    } else {
        return None;
    };
    let from = dict.find("'shape': (")? + "'shape': (".len();
    let shape = dict[from..from + dict[from..].find(')')?]
        .split(',')
        .map(str::trim)
        .filter(|dim| !dim.is_empty())
        .map(|dim| dim.parse().ok())
        .collect::<Option<Vec<usize>>>()?;
    Some(NpyHeader {
        major,
        minor,
        descr,
        fortran_order,
        shape,
        data_offset,
    })
}

/// The shape of a float32 `.npy` this workspace writes (`<f4`, C order), and where its data starts.
pub fn f32_npy_shape(npy: &[u8]) -> Option<(Vec<usize>, usize)> {
    let hdr = parse_npy_header(npy)?;
    if hdr.major != 1 || hdr.minor != 0 || hdr.descr != "<f4" || hdr.fortran_order {
        return None;
    }
    Some((hdr.shape, hdr.data_offset))
}

/// True when two axis-aligned 2D bounding boxes `[min_x, min_y, max_x, max_y]` intersect (inclusive).
#[inline]
pub fn bboxes_intersect(a: [f64; 4], b: [f64; 4]) -> bool {
    a[0] <= b[2] && a[2] >= b[0] && a[1] <= b[3] && a[3] >= b[1]
}

/// Error returned when parsing a named enum from a string fails.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseEnumError(pub String);

impl std::fmt::Display for ParseEnumError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ParseEnumError {}

/// Pixel sample type shared by TIFF/COG, Zarr, kernel, codec, and server layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SampleType {
    /// Boolean (1 byte per sample, 0 or 1; produced by Zarr stores).
    Bool,
    /// Unsigned 1-bit packed integer (TIFF `NBITS=1`, unpacked to `uint8` values `0`/`1`).
    Uint1,
    /// Unsigned 4-bit packed integer (TIFF `NBITS=4`, unpacked to `uint8` values `0..=15`).
    Uint4,
    /// Unsigned 8-bit integer (Sentinel-2 TCI, visual RGB, QA masks).
    Uint8,
    /// Signed 8-bit integer.
    Int8,
    /// Unsigned 12-bit packed integer (TIFF `NBITS=12`, unpacked to `uint16` values `0..=4095`).
    Uint12,
    /// Unsigned 16-bit integer (Landsat Collection 2, Sentinel-2 L2A).
    Uint16,
    /// Signed 16-bit integer (SRTM / Copernicus DEMs, MODIS).
    Int16,
    /// Unsigned 32-bit integer (classification / counts).
    Uint32,
    /// Signed 32-bit integer.
    Int32,
    /// Unsigned 64-bit integer.
    Uint64,
    /// Signed 64-bit integer.
    Int64,
    /// IEEE-754 16-bit half-precision float (GeoTIFF `NBITS=16` `SampleFormat=3` and Zarr stores).
    Float16,
    /// IEEE-754 32-bit float (SAR RTC, DEMs, scientific COGs).
    Float32,
    /// IEEE-754 64-bit float (scientific / geodetic rasters).
    Float64,
    /// Complex signed 16-bit integer `(re: i16, im: i16)` (TIFF `SampleFormat=5`, 32 bpp).
    CInt16,
    /// Complex signed 32-bit integer `(re: i32, im: i32)` (TIFF `SampleFormat=5`, 64 bpp).
    CInt32,
    /// Complex IEEE-754 32-bit float `(re: f32, im: f32)` (TIFF `SampleFormat=6`, 64 bpp; Zarr `complex64`).
    CFloat32,
    /// Complex IEEE-754 64-bit float `(re: f64, im: f64)` (TIFF `SampleFormat=6`, 128 bpp; Zarr `complex128`).
    CFloat64,
}

impl SampleType {
    /// True for complex `(re, im)` sample types (`CInt16`, `CInt32`, `CFloat32`, `CFloat64`).
    #[inline(always)]
    pub const fn is_complex(self) -> bool {
        matches!(
            self,
            Self::CInt16 | Self::CInt32 | Self::CFloat32 | Self::CFloat64
        )
    }

    /// Byte width of a single scalar component (`2` for `CInt16`, `4` for `CInt32`/`CFloat32`,
    /// `8` for `CFloat64`, and equal to [`Self::bytes_per_sample`] for real types).
    #[inline(always)]
    pub const fn component_bytes(self) -> usize {
        match self {
            Self::CInt16 => 2,
            Self::CInt32 | Self::CFloat32 => 4,
            Self::CFloat64 => 8,
            _ => self.bytes_per_sample(),
        }
    }

    /// Storage width of one unpacked sample in bytes.
    #[inline(always)]
    pub const fn bytes_per_sample(self) -> usize {
        match self {
            Self::Bool | Self::Uint1 | Self::Uint4 | Self::Uint8 | Self::Int8 => 1,
            Self::Uint12 | Self::Uint16 | Self::Int16 | Self::Float16 => 2,
            Self::Uint32 | Self::Int32 | Self::Float32 | Self::CInt16 => 4,
            Self::Uint64 | Self::Int64 | Self::Float64 | Self::CInt32 | Self::CFloat32 => 8,
            Self::CFloat64 => 16,
        }
    }

    /// Packed byte width of one uncompressed scanline of `width` pixels × `bands_in_tile` samples.
    /// For sub-byte / packed types (`Uint1`, `Uint4`, `Uint12`), TIFF pads each row to a byte boundary.
    #[inline(always)]
    pub const fn row_bytes(self, width: usize, bands_in_tile: usize) -> Option<usize> {
        let Some(samples) = width.checked_mul(bands_in_tile) else {
            return None;
        };
        match self {
            Self::Uint1 => Some(samples.div_ceil(8)),
            Self::Uint4 => Some(samples.div_ceil(2)),
            Self::Uint12 => match samples.checked_mul(3) {
                Some(n) => Some(n.div_ceil(2)),
                None => None,
            },
            _ => samples.checked_mul(self.bytes_per_sample()),
        }
    }

    /// Canonical NumPy/Zarr/GDAL dtype name (`"uint16"`, `"float32"`, `"bool"`, `"float16"`, …).
    /// Sub-byte / packed TIFF types (`Uint1`, `Uint4`, `Uint12`) report their unpacked GDAL / TiTiler dtype.
    #[inline(always)]
    pub const fn numpy_name(self) -> &'static str {
        match self {
            Self::Bool => "bool",
            Self::Uint1 | Self::Uint4 | Self::Uint8 => "uint8",
            Self::Int8 => "int8",
            Self::Uint12 | Self::Uint16 => "uint16",
            Self::Int16 => "int16",
            Self::Uint32 => "uint32",
            Self::Int32 => "int32",
            Self::Uint64 => "uint64",
            Self::Int64 => "int64",
            Self::Float16 => "float16",
            Self::Float32 => "float32",
            Self::Float64 => "float64",
            Self::CInt16 => "cint16",
            Self::CInt32 => "cint32",
            Self::CFloat32 => "complex64",
            Self::CFloat64 => "complex128",
        }
    }

    /// Parse a canonical NumPy dtype name (`"uint8"`, `"float32"`, `"bool"`, `"float16"`, …).
    #[inline]
    pub fn from_numpy_name(s: &str) -> Option<Self> {
        match s {
            "bool" => Some(Self::Bool),
            "uint8" => Some(Self::Uint8),
            "int8" => Some(Self::Int8),
            "uint16" => Some(Self::Uint16),
            "int16" => Some(Self::Int16),
            "uint32" => Some(Self::Uint32),
            "int32" => Some(Self::Int32),
            "uint64" => Some(Self::Uint64),
            "int64" => Some(Self::Int64),
            "float16" => Some(Self::Float16),
            "float32" => Some(Self::Float32),
            "float64" => Some(Self::Float64),
            "cint16" | "CInt16" => Some(Self::CInt16),
            "cint32" | "CInt32" => Some(Self::CInt32),
            "complex64" | "CFloat32" => Some(Self::CFloat32),
            "complex128" | "CFloat64" => Some(Self::CFloat64),
            _ => None,
        }
    }

    /// Little-endian NumPy `.npy` descriptor string (`"|u1"`, `"<u2"`, `"<f4"`, `"<c8"`, `"<c16"`, …).
    #[inline(always)]
    pub const fn npy_descr(self) -> &'static str {
        match self {
            Self::Bool => "|b1",
            Self::Uint1 | Self::Uint4 | Self::Uint8 => "|u1",
            Self::Int8 => "|i1",
            Self::Uint12 | Self::Uint16 => "<u2",
            Self::Int16 => "<i2",
            Self::Uint32 => "<u4",
            Self::Int32 => "<i4",
            Self::Uint64 => "<u8",
            Self::Int64 => "<i8",
            Self::Float16 => "<f2",
            Self::Float32 => "<f4",
            Self::Float64 => "<f8",
            Self::CInt16 | Self::CFloat32 => "<c8",
            Self::CInt32 | Self::CFloat64 => "<c16",
        }
    }

    /// The `(min, max)` range of the dtype this type is *reported* as ([`Self::numpy_name`]), for
    /// TiTiler's `dtype_ranges` default rescale. Packed types (`Uint1`, `Uint4`, `Uint12`)
    /// report their unpacked GDAL dtype's range (`0..255` / `0..65535`); floats and complex return `None`.
    #[inline(always)]
    pub const fn reported_range(self) -> Option<(f32, f32)> {
        match self {
            Self::Bool => Some((0.0, 1.0)),
            Self::Uint1 | Self::Uint4 | Self::Uint8 => Some((0.0, 255.0)),
            Self::Int8 => Some((-128.0, 127.0)),
            Self::Uint12 | Self::Uint16 => Some((0.0, 65_535.0)),
            Self::Int16 => Some((-32_768.0, 32_767.0)),
            Self::Uint32 => Some((0.0, u32::MAX as f32)),
            Self::Int32 => Some((i32::MIN as f32, i32::MAX as f32)),
            Self::Uint64 => Some((0.0, u64::MAX as f32)),
            Self::Int64 => Some((i64::MIN as f32, i64::MAX as f32)),
            Self::Float16
            | Self::Float32
            | Self::Float64
            | Self::CInt16
            | Self::CInt32
            | Self::CFloat32
            | Self::CFloat64 => None,
        }
    }

    /// The exact `(min, max)` values this sample type can actually store (`f64`), or `None`
    /// for floating-point and complex types. Used for post-resample clamping (preventing cubic/lanczos
    /// overshoot past packed bit widths: `Uint1` `0..1`, `Uint4` `0..15`, `Uint12` `0..4095`)
    /// and integer-range checks.
    #[inline(always)]
    pub const fn storable_range(self) -> Option<(f64, f64)> {
        match self {
            Self::Bool | Self::Uint1 => Some((0.0, 1.0)),
            Self::Uint4 => Some((0.0, 15.0)),
            Self::Uint8 => Some((0.0, 255.0)),
            Self::Int8 => Some((-128.0, 127.0)),
            Self::Uint12 => Some((0.0, 4095.0)),
            Self::Uint16 => Some((0.0, 65_535.0)),
            Self::Int16 => Some((-32_768.0, 32_767.0)),
            Self::Uint32 => Some((0.0, u32::MAX as f64)),
            Self::Int32 => Some((i32::MIN as f64, i32::MAX as f64)),
            Self::Uint64 => Some((0.0, u64::MAX as f64)),
            Self::Int64 => Some((i64::MIN as f64, i64::MAX as f64)),
            Self::Float16
            | Self::Float32
            | Self::Float64
            | Self::CInt16
            | Self::CInt32
            | Self::CFloat32
            | Self::CFloat64 => None,
        }
    }

    /// True when the sample type has values that cannot be represented exactly in IEEE-754 `f32`
    /// (`Uint32`, `Int32`, `Uint64`, `Int64`, `Float64`, `CInt32`, `CFloat64`), requiring `f64` storage on data paths.
    #[inline(always)]
    pub const fn needs_f64(self) -> bool {
        matches!(
            self,
            Self::Uint32
                | Self::Int32
                | Self::Uint64
                | Self::Int64
                | Self::Float64
                | Self::CInt32
                | Self::CFloat64
        )
    }
}

impl std::fmt::Display for SampleType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.numpy_name())
    }
}

impl std::str::FromStr for SampleType {
    type Err = ParseEnumError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::from_numpy_name(s).ok_or_else(|| {
            ParseEnumError(format!(
                "unknown sample type '{s}' (expected one of: bool, uint8, int8, uint16, int16, uint32, int32, uint64, int64, float16, float32, float64, cint16, cint32, complex64, complex128)"
            ))
        })
    }
}

/// Single source of truth for the `[min, max]` linear rescale denominator shared by CPU kernels
/// and GPU uniforms: guards `NaN` (`-> 1.0`), zero, and sub-`1e-20` spans (`-> 1e-20`) while
/// preserving `±Inf` so `255.0 / denom == 0.0` maps finite samples to `0` consistently.
#[inline(always)]
pub fn safe_rescale_denom(min: f32, max: f32) -> f32 {
    let d = max - min;
    if d.is_nan() {
        1.0
    } else if d.abs() < 1e-20 {
        1e-20
    } else {
        d
    }
}

/// On-the-fly scalar/interferometric projection applied after Cartesian `(re, im)` resampling
/// of complex SAR / InSAR datasets (`CInt16`, `CInt32`, `CFloat32`, `CFloat64`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ComplexMode {
    /// Magnitude `sqrt(re^2 + im^2)`.
    #[default]
    Amplitude,
    /// Linear backscatter power `re^2 + im^2`.
    Intensity,
    /// Decibel backscatter `10 * log10(re^2 + im^2)`.
    Db,
    /// Cyclic wrapped interferogram phase `atan2(im, re)` in `[-pi, pi]`.
    Phase,
    /// Real part `re`.
    Real,
    /// Imaginary part `im`.
    Imag,
    /// Two-band interferometric complex coherence `|sum(z1 * conj(z2))| / sqrt(sum(|z1|^2) * sum(|z2|^2))`.
    Coherence,
}

impl ComplexMode {
    /// Parse a `complex_mode` query parameter (ASCII case-insensitive).
    pub fn from_str_opt(s: &str) -> Option<Self> {
        let mut buf = [0u8; 16];
        let b = s.as_bytes();
        if b.len() > buf.len() {
            return None;
        }
        for (dst, &src) in buf.iter_mut().zip(b) {
            *dst = src.to_ascii_lowercase();
        }
        match std::str::from_utf8(&buf[..b.len()]).ok()? {
            "amplitude" | "amp" | "mag" | "magnitude" => Some(Self::Amplitude),
            "intensity" | "power" | "pwr" => Some(Self::Intensity),
            "db" => Some(Self::Db),
            "phase" | "angle" => Some(Self::Phase),
            "real" | "re" => Some(Self::Real),
            "imag" | "im" => Some(Self::Imag),
            "coherence" | "coh" => Some(Self::Coherence),
            _ => None,
        }
    }

    #[inline(always)]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Amplitude => "amplitude",
            Self::Intensity => "intensity",
            Self::Db => "db",
            Self::Phase => "phase",
            Self::Real => "real",
            Self::Imag => "imag",
            Self::Coherence => "coherence",
        }
    }

    /// True if this mode evaluates a two-band interferometric coherence pair.
    #[inline(always)]
    pub const fn is_coherence(self) -> bool {
        matches!(self, Self::Coherence)
    }

    /// Sensible default visual rescale range for this projection mode.
    #[inline(always)]
    pub const fn default_rescale(self) -> (f32, f32) {
        match self {
            Self::Db => (-25.0, 0.0),
            Self::Phase => (-std::f32::consts::PI, std::f32::consts::PI),
            Self::Coherence => (0.0, 1.0),
            Self::Amplitude | Self::Intensity | Self::Real | Self::Imag => (0.0, 1.0),
        }
    }
}

impl std::fmt::Display for ComplexMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for ComplexMode {
    type Err = ParseEnumError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::from_str_opt(s).ok_or_else(|| {
            ParseEnumError(format!(
                "unknown complex mode '{s}' (expected one of: amplitude, intensity, db, phase, real, imag, coherence)"
            ))
        })
    }
}

/// Default subpixel tolerance (in pixels) used when comparing raster placement and linear pixel
/// basis in pixel coordinates, independent of absolute CRS origin coordinates.
pub const DEFAULT_SUBPIXEL_TOLERANCE: f64 = 1e-6;

/// 2D affine transform mapping `(col, row)` -> `(x, y)` in source CRS:
/// `x = a * col + b * row + c`
/// `y = d * col + e * row + f`
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Affine2D {
    pub a: f64,
    pub b: f64,
    pub c: f64,
    pub d: f64,
    pub e: f64,
    pub f: f64,
}

impl Affine2D {
    /// Construct an [`Affine2D`] from a GDAL 6-element geotransform
    /// `[origin_x, pixel_w, row_rot, origin_y, col_rot, pixel_h]`.
    ///
    /// Uses GDAL's pixel-corner convention where `(col, row) = (0.0, 0.0)` is the upper-left
    /// corner of pixel `(0, 0)` and `(col + 0.5, row + 0.5)` is its center:
    /// - `x = pixel_w * col + row_rot * row + origin_x`
    /// - `y = col_rot * col + pixel_h * row + origin_y`
    #[inline(always)]
    pub const fn from_gdal(gt: [f64; 6]) -> Self {
        Self {
            a: gt[1],
            b: gt[2],
            c: gt[0],
            d: gt[4],
            e: gt[5],
            f: gt[3],
        }
    }

    /// Convert this [`Affine2D`] to a GDAL 6-element geotransform
    /// `[origin_x, pixel_w, row_rot, origin_y, col_rot, pixel_h]` (`[c, a, b, f, d, e]`,
    /// pixel-corner convention).
    #[inline(always)]
    pub const fn to_gdal(&self) -> [f64; 6] {
        [self.c, self.a, self.b, self.f, self.d, self.e]
    }

    #[inline(always)]
    pub fn forward(&self, col: f64, row: f64) -> (f64, f64) {
        (
            self.a * col + self.b * row + self.c,
            self.d * col + self.e * row + self.f,
        )
    }

    pub fn invert(&self) -> Option<Self> {
        if !self.a.is_finite()
            || !self.b.is_finite()
            || !self.c.is_finite()
            || !self.d.is_finite()
            || !self.e.is_finite()
            || !self.f.is_finite()
        {
            return None;
        }
        let det = self.a * self.e - self.b * self.d;
        if !det.is_finite() || det.abs() < 1e-30 {
            return None;
        }
        let inv = 1.0 / det;
        let a = self.e * inv;
        let b = -self.b * inv;
        let d = -self.d * inv;
        let e = self.a * inv;
        let c = -(a * self.c + b * self.f);
        let f = -(d * self.c + e * self.f);
        if !a.is_finite()
            || !b.is_finite()
            || !c.is_finite()
            || !d.is_finite()
            || !e.is_finite()
            || !f.is_finite()
        {
            return None;
        }
        Some(Self { a, b, c, d, e, f })
    }

    #[inline(always)]
    pub fn is_axis_aligned(&self) -> bool {
        self.b == 0.0 && self.d == 0.0
    }

    /// Returns `true` when `self` and `other` share the same linear pixel basis `(a, b, d, e)` in
    /// `self`'s pixel coordinates: `M_self⁻¹ * M_other ≈ I` with every matrix entry within `tol`
    /// (dimensionless pixels per pixel).
    ///
    /// Works identically for north-up, south-up, and rotated/sheared grids and is independent of
    /// absolute CRS origin coordinates `(c, f)`. Returns `false` if `self` is singular, if `tol`
    /// is negative or non-finite, or if any basis coefficient is non-finite.
    pub fn same_basis(&self, other: &Self, tol: f64) -> bool {
        if !tol.is_finite() || tol < 0.0 {
            return false;
        }
        if !other.a.is_finite()
            || !other.b.is_finite()
            || !other.d.is_finite()
            || !other.e.is_finite()
        {
            return false;
        }
        let Some(inv) = self.invert() else {
            return false;
        };
        let m00 = inv.a * other.a + inv.b * other.d;
        let m01 = inv.a * other.b + inv.b * other.e;
        let m10 = inv.d * other.a + inv.e * other.d;
        let m11 = inv.d * other.b + inv.e * other.e;
        m00.is_finite()
            && m01.is_finite()
            && m10.is_finite()
            && m11.is_finite()
            && (m00 - 1.0).abs() <= tol
            && m01.abs() <= tol
            && m10.abs() <= tol
            && (m11 - 1.0).abs() <= tol
    }

    /// Express `other`'s upper-left origin `(other.c, other.f)` in `self`'s pixel coordinates
    /// `(col, row)`.
    ///
    /// Subtracts `(other.c - self.c, other.f - self.f)` before applying `self`'s inverse linear
    /// basis so precision is independent of large CRS origin coordinates (such as UTM eastings or
    /// Web Mercator metres). Returns `None` if `self` is singular or if the result is non-finite.
    pub fn pixel_offset_of(&self, other: &Self) -> Option<(f64, f64)> {
        if !other.c.is_finite() || !other.f.is_finite() {
            return None;
        }
        let inv = self.invert()?;
        let dx = other.c - self.c;
        let dy = other.f - self.f;
        let col = inv.a * dx + inv.b * dy;
        let row = inv.d * dx + inv.e * dy;
        (col.is_finite() && row.is_finite()).then_some((col, row))
    }

    /// Returns `true` when `self` and `other` define the same pixel grid in pixel coordinates:
    /// identical linear pixel basis (`same_basis(other, subpixel_tol)`) and coincident origin
    /// (`|Δcol| <= subpixel_tol && |Δrow| <= subpixel_tol`), independent of absolute CRS
    /// coordinates.
    pub fn matches_grid(&self, other: &Self, subpixel_tol: f64) -> bool {
        if !self.same_basis(other, subpixel_tol) {
            return false;
        }
        let Some((dcol, drow)) = self.pixel_offset_of(other) else {
            return false;
        };
        dcol.abs() <= subpixel_tol && drow.abs() <= subpixel_tol
    }
}

/// Complete TiTiler-compatible band statistics computed on the GPU.
///
/// Lives in `cogzilla-raster` (plain data, no `wgpu` types) so both `cogzilla-gpu` and
/// CPU-only `--no-default-features` builds of `cogzilla-server` share the exact same type
/// definition with zero risk of stub field drift.
#[derive(Debug, Clone)]
pub struct GpuBandStats {
    pub total_pixels: usize,
    pub valid_pixels: usize,
    pub masked_pixels: usize,
    pub valid_percent: f64,
    pub min: Option<f64>,
    pub max: Option<f64>,
    pub mean: Option<f64>,
    pub sum: f64,
    pub std: Option<f64>,
    pub median: Option<f64>,
    pub majority: Option<f64>,
    pub minority: Option<f64>,
    pub unique_bins: usize,
    pub percentiles: Vec<(f64, Option<f64>)>,
    pub hist_counts: Vec<u64>,
    pub hist_edges: Vec<f64>,
}

/// Complete coverage-weighted / area-weighted zonal statistics computed on the GPU.
///
/// Lives in `cogzilla-raster` so GPU and CPU-only builds share one definition.
#[derive(Debug, Clone)]
pub struct GpuWeightedBandStats {
    pub valid_pixels: usize,
    pub masked_pixels: usize,
    pub count_cov: f64,
    pub sum_cov: f64,
    pub w_total: f64,
    pub area_valid_m2: f64,
    pub min: f64,
    pub max: f64,
    pub mean: f64,
    pub std: f64,
    pub median: f64,
    pub majority: f64,
    pub minority: f64,
    pub unique_bins: usize,
    pub percentiles: Vec<(f64, f64)>,
    pub hist_counts: Vec<f64>,
    pub hist_edges: Vec<f64>,
}

/// Pixel-selection reduction mode for GPU mosaic compositing (shared by `cogzilla-gpu` and
/// CPU-only builds of `cogzilla-server`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuPixelSelection {
    First,
    Highest,
    Lowest,
    Mean,
    Median,
    Stdev,
    Count,
    Percentile(u8),
    Iqr,
    Medoid,
}

impl GpuPixelSelection {
    /// Exhaustive list of all GPU-supported pixel-selection wire modes, ordered by wire code `0..=9`.
    pub const ALL: [Self; 10] = [
        Self::First,
        Self::Highest,
        Self::Lowest,
        Self::Mean,
        Self::Median,
        Self::Stdev,
        Self::Count,
        Self::Percentile(25),
        Self::Iqr,
        Self::Medoid,
    ];

    #[inline(always)]
    pub const fn as_u32(self) -> u32 {
        match self {
            Self::First => 0,
            Self::Highest => 1,
            Self::Lowest => 2,
            Self::Mean => 3,
            Self::Median => 4,
            Self::Stdev => 5,
            Self::Count => 6,
            Self::Percentile(_) => 7,
            Self::Iqr => 8,
            Self::Medoid => 9,
        }
    }

    /// Normalized quantile `q in [0, 1]` for `Percentile(p)` (e.g. `p25` -> `0.25`).
    #[inline(always)]
    pub const fn quantile(self) -> f32 {
        match self {
            Self::Percentile(p) => (p as f32) / 100.0,
            Self::Median => 0.5,
            _ => 0.0,
        }
    }
}

#[cfg(test)]
mod tests;
