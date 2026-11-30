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

impl VectorExtractMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Contours => "contours",
            Self::Isobands => "isobands",
            Self::Polygonize => "polygonize",
        }
    }
}

impl std::fmt::Display for VectorExtractMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for VectorExtractMode {
    type Err = cogzilla_raster::ParseEnumError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "contours" => Ok(Self::Contours),
            "isobands" => Ok(Self::Isobands),
            "polygonize" => Ok(Self::Polygonize),
            _ => Err(cogzilla_raster::ParseEnumError(format!(
                "unknown vector extract mode '{s}' (expected one of: contours, isobands, polygonize)"
            ))),
        }
    }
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
    /// Human-readable variant name for diagnostics and unsupported-style error messages.
    pub fn variant_name(&self) -> &'static str {
        match self {
            Self::SingleBand { .. } => "SingleBand",
            Self::Rgb { .. } => "Rgb",
            Self::Spectral { .. } => "Spectral",
            Self::SarRgb { .. } => "SarRgb",
            Self::LuptonRgb { .. } => "LuptonRgb",
            Self::ExprVm { .. } => "ExprVm",
            Self::ExprRgb { .. } => "ExprRgb",
            Self::ExprMulti { .. } => "ExprMulti",
            Self::MultiBand { .. } => "MultiBand",
            Self::Dem { .. } => "Dem",
            Self::Terrain { .. } => "Terrain",
            Self::Speckle { .. } => "Speckle",
            Self::Complex { .. } => "Complex",
            Self::ComplexCoherence { .. } => "ComplexCoherence",
            Self::Pansharpen { .. } => "Pansharpen",
            Self::Vector { .. } => "Vector",
        }
    }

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

    /// Output band count of this style (`3` for RGB/Terrain/SarRgb, `N` for multi-band, `1` otherwise).
    pub fn output_bands(&self) -> usize {
        match self {
            Self::Rgb { .. }
            | Self::SarRgb { .. }
            | Self::LuptonRgb { .. }
            | Self::Pansharpen { .. }
            | Self::Terrain { .. }
            | Self::ExprRgb { .. } => 3,
            Self::Dem { algorithm, .. } => algorithm.output_channels(),
            Self::MultiBand { bands_1based } => bands_1based.len().max(1),
            Self::ExprMulti { progs } => progs.len().max(1),
            Self::Speckle {
                post, bands_1based, ..
            } => {
                if matches!(post, Some(SpectralExpr::SarRgb)) {
                    3
                } else if post.is_some() {
                    1
                } else {
                    bands_1based.len().max(1)
                }
            }
            _ => 1,
        }
    }

    /// Extra destination pixels around each side needed for spatial neighbourhood stencils
    /// (`Dem`, `Speckle`, `ComplexCoherence`, or `Expr*` with focal/gradient operators).
    pub fn halo_out_px(&self) -> usize {
        match self {
            Self::Dem { algorithm, math, .. } | Self::Terrain { algorithm, math, .. } => {
                algorithm.halo_pixels() as usize + math.as_ref().map_or(0, ExprProgram::halo_pixels)
            }
            Self::Speckle { algorithm, .. } => algorithm.halo_pixels(),
            Self::ComplexCoherence { window, .. } => (*window as usize) / 2,
            Self::ExprVm { prog, .. } => prog.halo_pixels(),
            Self::ExprRgb { progs, .. } => {
                progs.iter().map(ExprProgram::halo_pixels).max().unwrap_or(0)
            }
            Self::ExprMulti { progs } => {
                progs.iter().map(ExprProgram::halo_pixels).max().unwrap_or(0)
            }
            _ => 0,
        }
    }

    /// Extra destination pixels around each side after resolving world-space DEM parameters
    /// (such as `Tpi { radius_m: Some(_) }`) against `pixel_size_m`.
    pub fn halo_out_px_for_pixel_size(&self, pixel_size_m: f64) -> usize {
        match self {
            Self::Dem { algorithm, math, .. } | Self::Terrain { algorithm, math, .. } => {
                algorithm.halo_pixels_for_pixel_size(pixel_size_m) as usize
                    + math.as_ref().map_or(0, ExprProgram::halo_pixels)
            }
            _ => self.halo_out_px(),
        }
    }

    /// Returns `true` when `?unscale=true` must be applied per-sample in `BandSource` (rather than
    /// being zero-cost folded into `SingleBand`/`Rgb` rescale bounds): raw float output (`.npy`),
    /// DEM algorithms, terrain encodings, spectral indices, SAR dB, and custom band-math expressions.
    #[inline]
    pub fn needs_source_unscale(&self, format: OutputFormat) -> bool {
        matches!(
            format,
            OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64
        ) || !matches!(self, Self::SingleBand { .. } | Self::Rgb { .. })
    }

    /// Whether this style draws one value per pixel under the grayscale map: a grey picture.
    pub fn draws_one_grey_band(&self) -> bool {
        match self {
            Self::SingleBand { colormap: ColormapName::Grayscale, .. }
            | Self::Complex { colormap: ColormapName::Grayscale, .. }
            | Self::ComplexCoherence { colormap: ColormapName::Grayscale, .. }
            | Self::Spectral { colormap: ColormapName::Grayscale, .. }
            | Self::ExprVm { colormap: ColormapName::Grayscale, .. }
            | Self::Dem { colormap: ColormapName::Grayscale, .. } => true,
            Self::Speckle {
                post,
                bands_1based,
                colormap: ColormapName::Grayscale,
                ..
            } => !matches!(post, Some(SpectralExpr::SarRgb)) && (post.is_some() || bands_1based.len() == 1),
            _ => false,
        }
    }
}

/// Output encoding requested by [`RenderPlan`].
#[derive(Debug, Clone, Default)]
pub enum TilerOutputFormat {
    /// JPEG when all pixels are opaque, PNG when any pixel is transparent/masked.
    #[default]
    Auto,
    Raster(OutputFormat),
    GeoTiff(GeoTiffWriteOptions),
    GeoJson,
    Mvt,
}

impl TilerOutputFormat {
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Raster(fmt) => fmt.as_str(),
            Self::GeoTiff(_) => "geotiff",
            Self::GeoJson => "geojson",
            Self::Mvt => "mvt",
        }
    }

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

impl std::fmt::Display for TilerOutputFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for TilerOutputFormat {
    type Err = cogzilla_raster::ParseEnumError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "tif" | "tiff" | "geotiff" => Ok(Self::GeoTiff(GeoTiffWriteOptions::default())),
            "geojson" => Ok(Self::GeoJson),
            "mvt" | "pbf" => Ok(Self::Mvt),
            other => other.parse::<OutputFormat>().map(Self::Raster).map_err(|_| {
                cogzilla_raster::ParseEnumError(format!(
                    "unknown tiler output format '{s}' (expected one of: auto, png, webp, jpeg, raw_f32, raw_f64, npy, npy_f64, raw_rgba, geotiff, geojson, mvt)"
                ))
            }),
        }
    }
}

/// Complete rendering plan for [`crate::reader::DatasetReader::render`].
#[derive(Debug, Clone)]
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

impl Default for RenderStyle {
    fn default() -> Self {
        Self::SingleBand {
            band_1based: 1,
            rescale: (0.0, 255.0),
            colormap: ColormapName::Grayscale,
        }
    }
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

impl Default for RenderPlan {
    fn default() -> Self {
        Self::new(RenderStyle::default(), TilerOutputFormat::default())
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

impl RenderPath {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Passthrough => "passthrough",
            Self::FusedCpu => "fused_cpu",
            Self::Gpu => "gpu",
            Self::Generic => "generic",
        }
    }
}

impl std::fmt::Display for RenderPath {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for RenderPath {
    type Err = cogzilla_raster::ParseEnumError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "passthrough" => Ok(Self::Passthrough),
            "fused_cpu" | "fused-cpu" | "fusedcpu" => Ok(Self::FusedCpu),
            "gpu" => Ok(Self::Gpu),
            "generic" => Ok(Self::Generic),
            _ => Err(cogzilla_raster::ParseEnumError(format!(
                "unknown render path '{s}' (expected one of: passthrough, fused_cpu, gpu, generic)"
            ))),
        }
    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::algorithms::{ALGORITHMS, AlgorithmId};
    use crate::auto_rescale::AutoRescaleCache;
    use crate::cog::{CatalogCaches, EngineStats, TilerContext};
    use crate::mosaic::MosaicQuery;
    use crate::point_batch::PointResample;
    use crate::profile::{DEFAULT_PROFILE_SAMPLES, ProfileParams, ProfileSampling};
    use crate::stac::{AssetFormat, EpochFootprintMode};
    use crate::vector::{VectorExtractMode as VecExtractMode, VectorTileFormat};
    use crate::zarr::{ZarrCaches, ZarrOpenOpts};
    use crate::zonal_grid::Bins;

    #[test]
    fn tiler_enums_display_and_from_str_roundtrip() {
        for def in ALGORITHMS {
            let id = def.id;
            assert_eq!(id.to_string(), def.name);
            assert_eq!(id.to_string().parse::<AlgorithmId>().unwrap(), id);
            for alias in def.aliases {
                assert_eq!(alias.parse::<AlgorithmId>().unwrap(), id);
            }
        }
        let err = "bogus_alg".parse::<AlgorithmId>().unwrap_err();
        assert!(err.to_string().contains("hillshade"));

        for fmt in [
            TilerOutputFormat::Auto,
            TilerOutputFormat::Raster(OutputFormat::Png),
            TilerOutputFormat::Raster(OutputFormat::Webp { quality: Some(85.0) }),
            TilerOutputFormat::Raster(OutputFormat::Jpeg { quality: 85 }),
            TilerOutputFormat::Raster(OutputFormat::RawF32),
            TilerOutputFormat::Raster(OutputFormat::RawF64),
            TilerOutputFormat::Raster(OutputFormat::Npy),
            TilerOutputFormat::Raster(OutputFormat::NpyF64),
            TilerOutputFormat::Raster(OutputFormat::RawRgba),
            TilerOutputFormat::GeoTiff(GeoTiffWriteOptions::default()),
            TilerOutputFormat::GeoJson,
            TilerOutputFormat::Mvt,
        ] {
            let s = fmt.to_string();
            let parsed: TilerOutputFormat = s.parse().unwrap();
            assert_eq!(parsed.to_string(), s);
        }
        assert_eq!("tif".parse::<TilerOutputFormat>().unwrap().to_string(), "geotiff");
        assert_eq!("pbf".parse::<TilerOutputFormat>().unwrap().to_string(), "mvt");
        let err = "bogus_fmt".parse::<TilerOutputFormat>().unwrap_err();
        assert!(err.to_string().contains("geotiff"));

        for rp in [
            RenderPath::Passthrough,
            RenderPath::FusedCpu,
            RenderPath::Gpu,
            RenderPath::Generic,
        ] {
            assert_eq!(rp.to_string().parse::<RenderPath>().unwrap(), rp);
        }
        assert_eq!("fused-cpu".parse::<RenderPath>().unwrap(), RenderPath::FusedCpu);
        assert!("bogus".parse::<RenderPath>().unwrap_err().to_string().contains("passthrough"));

        for mode in [
            VectorExtractMode::Contours,
            VectorExtractMode::Isobands,
            VectorExtractMode::Polygonize,
        ] {
            assert_eq!(mode.to_string().parse::<VectorExtractMode>().unwrap(), mode);
        }
        assert!("bogus".parse::<VectorExtractMode>().unwrap_err().to_string().contains("contours"));

        for mode in [
            VecExtractMode::Contours,
            VecExtractMode::Isobands,
            VecExtractMode::Polygonize,
        ] {
            assert_eq!(mode.to_string().parse::<VecExtractMode>().unwrap(), mode);
        }
        assert!("bogus".parse::<VecExtractMode>().unwrap_err().to_string().contains("contours"));

        for vfmt in [VectorTileFormat::GeoJson, VectorTileFormat::Mvt] {
            assert_eq!(vfmt.to_string().parse::<VectorTileFormat>().unwrap(), vfmt);
        }
        assert_eq!("pbf".parse::<VectorTileFormat>().unwrap(), VectorTileFormat::Mvt);
        assert!("bogus".parse::<VectorTileFormat>().unwrap_err().to_string().contains("geojson"));

        for pr in [PointResample::Nearest, PointResample::Bilinear, PointResample::Cubic] {
            assert_eq!(pr.to_string().parse::<PointResample>().unwrap(), pr);
        }
        assert!("bogus".parse::<PointResample>().unwrap_err().to_string().contains("nearest"));

        for af in [AssetFormat::Cog, AssetFormat::Zarr] {
            assert_eq!(af.to_string().parse::<AssetFormat>().unwrap(), af);
        }
        assert!("bogus".parse::<AssetFormat>().unwrap_err().to_string().contains("cog"));

        for fm in [EpochFootprintMode::Intersection, EpochFootprintMode::Union] {
            assert_eq!(fm.to_string().parse::<EpochFootprintMode>().unwrap(), fm);
        }
        assert!("bogus".parse::<EpochFootprintMode>().unwrap_err().to_string().contains("intersection"));
    }

    #[test]
    fn tiler_option_defaults_and_debug() {
        let plan = RenderPlan::default();
        assert_eq!(plan.format.to_string(), "auto");
        assert_eq!(plan.resample, ResampleMode::Bilinear);
        assert!(plan.return_mask);
        assert!(format!("{plan:?}").contains("RenderPlan"));

        let read_opts = ReadOpts::default();
        assert_eq!(read_opts.resample, ResampleMode::Bilinear);
        let point_opts = PointOpts::default();
        assert!(!point_opts.unscale);
        let stats_opts = DatasetStatsOpts::default();
        assert_eq!(stats_opts.max_size, 1024);
        let zarr_opts = ZarrOpenOpts::default();
        assert!(!zarr_opts.decode_times);
        let mq = MosaicQuery::default();
        assert_eq!(mq.max_scenes, 64);
        let pp = ProfileParams::default();
        assert_eq!(pp.sampling, ProfileSampling::FixedSamples(DEFAULT_PROFILE_SAMPLES));
        assert_eq!(Bins::default(), Bins::Count(10));

        let ctx = TilerContext::new(cogzilla_io::MemoryByteStore::new(), 1024 * 1024);
        let ctx_dbg = format!("{ctx:?}");
        assert!(ctx_dbg.contains("TilerContext"));
        assert!(ctx_dbg.contains("opened_cogs: 0"));

        let caches_dbg = format!("{:?}", CatalogCaches::new());
        assert!(caches_dbg.contains("CatalogCaches"));
        let zarr_dbg = format!("{:?}", ZarrCaches::new());
        assert!(zarr_dbg.contains("ZarrCaches"));
        let ar_dbg = format!("{:?}", AutoRescaleCache::new());
        assert!(ar_dbg.contains("AutoRescaleCache"));
        let es_dbg = format!("{:?}", EngineStats::default());
        assert!(es_dbg.contains("EngineStats"));
    }
}
