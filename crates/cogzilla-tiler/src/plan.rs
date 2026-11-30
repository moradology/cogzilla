//! Read options, render plans, vector extraction specs, and dataset metadata primitives.

use bytes::Bytes;
use cogzilla_kernel::geotiff::GeoTiffWriteOptions;
use cogzilla_kernel::{
    ColorFormula, ColormapName, ComplexMode, CustomColormap, DemAlgorithm, ExprProgram,
    LuptonParams, OutputFormat, PansharpenParams, ResampleMode, SpeckleAlgorithm, SpectralExpr,
};
use cogzilla_raster::SampleType;
use cogzilla_zonal::StatsOptions;
use serde::{Deserialize, Serialize};

use crate::ortho::OrthoOptions;

/// Maximum number of contour/isoband levels allowed per extraction request.
pub const MAX_CONTOUR_LEVELS: usize = 256;

/// Band or derived-band selection for [`crate::reader::DatasetReader::read`].
#[derive(Debug, Clone, Default)]
pub enum BandSelection {
    Indices(Vec<u16>),
    #[default]
    All,
    /// Point-wise or multi-stage focal `ExprProgram` (#826: reader automatically samples
    /// `prog.halo_pixels()` collar & crops back to exact `GeoBox` dimensions).
    Expr(ExprProgram),
    ExprMulti(Vec<ExprProgram>),
    /// Complex SAR transformation (#829); if `mode` is `None` on complex bands, `read()`
    /// preserves raw Cartesian `(re, im)` interpolation in `BandBuffer::ComplexF32`/`ComplexF64`.
    Complex {
        band_1based: u16,
        mode: Option<ComplexMode>,
    },
    ComplexCoherence {
        bands_1based: [u16; 2],
        window: u8,
    },
    Speckle {
        bands_1based: Vec<u16>,
        algorithm: SpeckleAlgorithm,
        post: Option<SpectralExpr>,
    },
    Pansharpen {
        bands_1based: [u16; 5],
        band_count: u8,
        params: PansharpenParams,
        ms_resample: ResampleMode,
    },
}

impl BandSelection {
    /// Internal algorithmic halo in pixels required around the target `GeoBox` before cropping.
    pub fn halo_pixels(&self) -> usize {
        match self {
            Self::Indices(_) | Self::All | Self::Complex { .. } => 0,
            Self::Expr(prog) => prog.halo_pixels(),
            Self::ExprMulti(progs) => progs.iter().map(ExprProgram::halo_pixels).max().unwrap_or(0),
            Self::ComplexCoherence { window, .. } => usize::from(*window / 2),
            Self::Speckle { algorithm, .. } => algorithm.halo_pixels(),
            Self::Pansharpen { params, .. } => params.hpm_halo(),
        }
    }
}

/// Options controlling [`crate::reader::DatasetReader::read`].
#[derive(Debug, Clone)]
pub struct ReadOpts {
    pub bands: BandSelection,
    pub resample: ResampleMode,
    pub unscale: bool,
    pub nodata_override: Option<f64>,
    pub return_mask: bool,
    pub ortho: OrthoOptions,
}

impl Default for ReadOpts {
    fn default() -> Self {
        Self {
            bands: BandSelection::All,
            resample: ResampleMode::Bilinear,
            unscale: false,
            nodata_override: None,
            return_mask: true,
            ortho: OrthoOptions::default(),
        }
    }
}

/// Vector extraction mode for [`RenderStyle::Vector`] (#813).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VectorExtractMode {
    Contours,
    Isobands,
    Polygonize,
}

/// Level specification for marching-squares contours / isobands (#813).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContourExtractSpec {
    pub increment: f32,
    pub minz: Option<f32>,
    pub maxz: Option<f32>,
    pub max_levels: usize,
}

impl Default for ContourExtractSpec {
    fn default() -> Self {
        Self {
            increment: 100.0,
            minz: None,
            maxz: None,
            max_levels: MAX_CONTOUR_LEVELS,
        }
    }
}

/// Styling / algorithmic pipeline for [`crate::reader::DatasetReader::render`].
#[derive(Debug, Clone)]
pub enum RenderStyle {
    SingleBand {
        band_1based: u16,
        rescale: (f32, f32),
        colormap: ColormapName,
    },
    Rgb {
        bands_1based: [u16; 3],
        rescale_min: [f32; 3],
        rescale_max: [f32; 3],
    },
    Spectral {
        expr: SpectralExpr,
        bands_1based: [u16; 4],
        rescale: (f32, f32),
        colormap: ColormapName,
    },
    SarRgb {
        bands_1based: [u16; 2],
        rescale_min: [f32; 3],
        rescale_max: [f32; 3],
    },
    LuptonRgb {
        bands_1based: [u16; 3],
        params: LuptonParams,
    },
    ExprVm {
        prog: ExprProgram,
        rescale: (f32, f32),
        colormap: ColormapName,
    },
    ExprRgb {
        progs: [ExprProgram; 3],
        rescale_min: [f32; 3],
        rescale_max: [f32; 3],
    },
    ExprMulti {
        progs: Vec<ExprProgram>,
    },
    MultiBand {
        bands_1based: Vec<u16>,
    },
    Dem {
        band_1based: u16,
        algorithm: DemAlgorithm,
        rescale: (f32, f32),
        colormap: ColormapName,
        math: Option<ExprProgram>,
    },
    Terrain {
        band_1based: u16,
        algorithm: DemAlgorithm,
        math: Option<ExprProgram>,
    },
    Speckle {
        bands_1based: Vec<u16>,
        algorithm: SpeckleAlgorithm,
        post: Option<SpectralExpr>,
        rescale_min: [f32; 3],
        rescale_max: [f32; 3],
        colormap: ColormapName,
    },
    Complex {
        band_1based: u16,
        mode: ComplexMode,
        rescale: (f32, f32),
        colormap: ColormapName,
    },
    ComplexCoherence {
        bands_1based: [u16; 2],
        window: u8,
        rescale: (f32, f32),
        colormap: ColormapName,
    },
    Pansharpen {
        bands_1based: [u16; 5],
        band_count: u8,
        params: PansharpenParams,
        ms_resample: ResampleMode,
        rescale_min: [f32; 3],
        rescale_max: [f32; 3],
    },
    Vector {
        band_1based: u16,
        math: Option<ExprProgram>,
        mode: VectorExtractMode,
        spec: ContourExtractSpec,
        mvt_extent: u32,
        mvt_buffer: i32,
        corner_lattice: bool,
    },
}

impl RenderStyle {
    /// Internal algorithmic halo in pixels required for stencil/focal/horizon/speckle/pansharpen
    /// stages before cropping back to the exact `GeoBox` dimensions.
    pub fn halo_pixels(&self, pixel_size_m: f64) -> usize {
        match self {
            Self::SingleBand { .. }
            | Self::Rgb { .. }
            | Self::Spectral { .. }
            | Self::SarRgb { .. }
            | Self::LuptonRgb { .. }
            | Self::MultiBand { .. }
            | Self::Complex { .. } => 0,
            Self::ExprVm { prog, .. } => prog.halo_pixels(),
            Self::ExprRgb { progs, .. } => {
                progs.iter().map(ExprProgram::halo_pixels).max().unwrap_or(0)
            }
            Self::ExprMulti { progs } => {
                progs.iter().map(ExprProgram::halo_pixels).max().unwrap_or(0)
            }
            Self::Dem {
                algorithm, math, ..
            }
            | Self::Terrain {
                algorithm, math, ..
            } => {
                algorithm.halo_pixels_for_pixel_size(pixel_size_m) as usize
                    + math.as_ref().map_or(0, ExprProgram::halo_pixels)
            }
            Self::Speckle { algorithm, .. } => algorithm.halo_pixels(),
            Self::ComplexCoherence { window, .. } => usize::from(*window / 2),
            Self::Pansharpen { params, .. } => params.hpm_halo(),
            Self::Vector { math, .. } => math.as_ref().map_or(0, ExprProgram::halo_pixels),
        }
    }
}

/// Output encoding requested by [`RenderPlan`].
#[derive(Debug, Clone)]
pub enum TilerOutputFormat {
    /// JPEG when all pixels are opaque, PNG when any pixel is transparent/masked.
    Auto,
    Raster(OutputFormat),
    GeoTiff(GeoTiffWriteOptions),
    GeoJson,
    Mvt,
}

impl TilerOutputFormat {
    pub fn content_type(&self) -> &'static str {
        match self {
            Self::Auto => "image/png",
            Self::Raster(fmt) => crate::encode::raster_content_type(*fmt),
            Self::GeoTiff(_) => "image/tiff; application=geotiff",
            Self::GeoJson => "application/geo+json",
            Self::Mvt => "application/vnd.mapbox-vector-tile",
        }
    }
}

/// Complete rendering plan for [`crate::reader::DatasetReader::render`].
#[derive(Clone)]
pub struct RenderPlan {
    pub style: RenderStyle,
    pub format: TilerOutputFormat,
    pub resample: ResampleMode,
    pub unscale: bool,
    pub nodata_override: Option<f32>,
    pub return_mask: bool,
    /// User-facing output buffer in pixels (expands the output `GeoBox` on all 4 sides).
    pub buffer_px: u32,
    pub custom_colormap: Option<CustomColormap>,
    pub color_formula: Option<ColorFormula>,
    pub ortho: OrthoOptions,
}

impl RenderPlan {
    pub fn new(style: RenderStyle, format: TilerOutputFormat) -> Self {
        Self {
            style,
            format,
            resample: ResampleMode::Bilinear,
            unscale: false,
            nodata_override: None,
            return_mask: true,
            buffer_px: 0,
            custom_colormap: None,
            color_formula: None,
            ortho: OrthoOptions::default(),
        }
    }
}

/// Execution path actually taken by [`crate::reader::DatasetReader::render`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RenderPath {
    /// Zero-decode JPEG/WebP passthrough directly from source tile bytes.
    Passthrough,
    /// Fused SIMD/CPU tile or bbox render without intermediate generic f32-slab read-then-encode.
    FusedCpu,
    /// Hardware GPU compute render path.
    Gpu,
    /// Generic fallback (`DatasetReader::read` to f32 planes followed by `encode_raster_buffer`).
    Generic,
}

/// Encoded raster or vector tile payload with its canonical MIME content type and execution path.
#[derive(Debug, Clone)]
pub struct EncodedOutput {
    pub bytes: Bytes,
    pub content_type: &'static str,
    pub path: RenderPath,
}

/// Options for [`crate::reader::DatasetReader::point`].
#[derive(Debug, Clone, Default)]
pub struct PointOpts {
    pub unscale: bool,
    pub nodata_override: Option<f32>,
    pub ortho: OrthoOptions,
}

/// Result of a single-point query on a dataset.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PointResult {
    pub coordinates: [f64; 2],
    pub values: Vec<Option<f64>>,
    pub band_names: Vec<String>,
}

/// Options for [`crate::reader::DatasetReader::statistics`].
#[derive(Debug, Clone)]
pub struct DatasetStatsOpts {
    pub max_size: u32,
    pub unscale: bool,
    pub nodata_override: Option<f32>,
    pub stats: StatsOptions,
    pub ortho: OrthoOptions,
}

impl Default for DatasetStatsOpts {
    fn default() -> Self {
        Self {
            max_size: 1024,
            unscale: false,
            nodata_override: None,
            stats: StatsOptions::default(),
            ortho: OrthoOptions::default(),
        }
    }
}

/// Typed per-band statistics returned by [`crate::reader::DatasetReader::statistics`],
/// consumable directly by `cogzilla-ml` and `cogzilla-py` without JSON round-tripping.
#[derive(Debug, Clone)]
pub struct DatasetStatistics {
    pub bands: std::collections::BTreeMap<String, cogzilla_zonal::BandStats>,
}

impl DatasetStatistics {
    pub fn new() -> Self {
        Self {
            bands: std::collections::BTreeMap::new(),
        }
    }

    /// Serialize into TiTiler-compatible `{ "b1": { ... }, "b2": { ... } }` JSON.
    pub fn to_json(&self) -> serde_json::Value {
        let mut map = serde_json::Map::with_capacity(self.bands.len());
        for (k, v) in &self.bands {
            map.insert(k.clone(), v.to_json());
        }
        serde_json::Value::Object(map)
    }
}

impl Default for DatasetStatistics {
    fn default() -> Self {
        Self::new()
    }
}

/// Summary metadata returned by [`crate::reader::DatasetReader::info`].
#[derive(Debug, Clone)]
pub struct DatasetInfo {
    pub bounds_wgs84: [f64; 4],
    pub minzoom: u8,
    pub maxzoom: u8,
    pub width: u32,
    pub height: u32,
    pub band_count: u16,
    pub sample_type: SampleType,
    pub nodata: Option<f64>,
    pub band_descriptions: Vec<String>,
}
