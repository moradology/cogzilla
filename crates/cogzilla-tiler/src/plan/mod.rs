//! Read options, render plans, vector extraction specs, and dataset metadata primitives.

pub mod dims;
#[cfg(feature = "mosaic")]
pub mod temporal;
#[cfg(feature = "server-compat")]
#[doc(hidden)]
pub mod tile;
#[cfg(not(feature = "server-compat"))]
#[allow(unused_imports, dead_code, unreachable_pub)]
pub(crate) mod tile;

#[cfg(feature = "mosaic")]
pub use self::temporal::TemporalWindow;

use bytes::Bytes;
use cogzilla_tiff::geotiff::GeoTiffWriteOptions;
use cogzilla_kernel::{
    ColorFormula, ColormapName, ComplexMode, CustomColormap, DemAlgorithm, ExprProgram,
    LuptonParams, OutputFormat, PansharpenParams, ResampleMode, SpeckleAlgorithm, SpectralExpr,
};
use cogzilla_proj::CrsModel;
use cogzilla_raster::SampleType;
use cogzilla_zonal::StatsOptions;
use serde::{Deserialize, Serialize};

use crate::ortho::OrthoOptions;

pub use crate::vector::MAX_CONTOUR_LEVELS;

/// Band or derived-band selection for [`crate::DatasetReader::read`].
#[derive(Debug, Clone, Default)]
pub enum BandSelection {
    /// Explicit list of 1-based band indices to read in order.
    Indices(Vec<u16>),
    /// Read all bands in dataset order (default).
    #[default]
    All,
    /// Single point-wise or multi-stage focal [`ExprProgram`]. Readers automatically sample
    /// a `prog.halo_pixels()` collar around the target `GeoBox` and crop back to exact dimensions.
    Expr(ExprProgram),
    /// Multiple [`ExprProgram`]s evaluated into stacked output band planes.
    ExprMulti(Vec<ExprProgram>),
    /// Complex SAR band extraction or transformation.
    ///
    /// When `mode` is `None` on complex bands, `read()` preserves raw Cartesian `(re, im)`
    /// interpolation in `BandBuffer::ComplexF32`/`ComplexF64`.
    Complex {
        /// 1-based index of the complex source band.
        band_1based: u16,
        /// Complex-to-real projection mode, or `None` to preserve raw complex samples.
        mode: Option<ComplexMode>,
    },
    /// Interferometric SAR complex coherence over a local boxcar window.
    ComplexCoherence {
        /// 1-based indices `[master, slave]` of the two complex source bands.
        bands_1based: [u16; 2],
        /// Odd square boxcar window size in pixels (e.g. `5` or `7`).
        window: u8,
    },
    /// SAR speckle filtering with an optional post-filter spectral preset.
    Speckle {
        /// 1-based source band indices to speckle-filter.
        bands_1based: Vec<u16>,
        /// Speckle filter algorithm and window parameters.
        algorithm: SpeckleAlgorithm,
        /// Optional post-filter spectral preset (e.g. [`SpectralExpr::SarRgb`]).
        post: Option<SpectralExpr>,
    },
    /// Multispectral + panchromatic pansharpening producing 3 RGB planes.
    Pansharpen {
        /// 1-based source band indices laid out as `[R, G, B, PAN, 0]` when `band_count == 4`
        /// or `[R, G, B, NIR, PAN]` when `band_count == 5`.
        bands_1based: [u16; 5],
        /// Number of active entries in `bands_1based` (`4` or `5`).
        band_count: u8,
        /// Pansharpening method, channel weights, and HPM tuning parameters.
        params: PansharpenParams,
        /// Resampling kernel used to upsample lower-resolution multispectral bands.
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

/// Options controlling [`crate::DatasetReader::read`].
#[derive(Debug, Clone)]
pub struct ReadOpts {
    /// Band or derived-band selection (default: [`BandSelection::All`]).
    pub bands: BandSelection,
    /// Spatial resampling kernel used when warping/resampling to the target `GeoBox`
    /// (default: [`ResampleMode::Bilinear`]).
    pub resample: ResampleMode,
    /// When `true`, apply dataset `scale` and `offset` metadata to produce physical values
    /// (default: `false`).
    pub unscale: bool,
    /// Explicit nodata sentinel overriding dataset metadata, or `None` to use source metadata
    /// (default: `None`).
    pub nodata_override: Option<f64>,
    /// When `true`, populate the pixel validity/alpha mask in the returned
    /// [`crate::RasterBuffer`] (default: `true`).
    pub return_mask: bool,
    /// RPC orthorectification options (default: [`OrthoOptions::default`]).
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

/// Vector extraction mode for [`RenderStyle::Vector`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VectorExtractMode {
    /// Marching-squares isolines (`LineString` geometries) at each elevation level.
    Contours,
    /// Filled marching-squares bands (`Polygon`/`MultiPolygon`) between consecutive levels.
    Isobands,
    /// Connected-component polygonization of discrete/integer raster values.
    Polygonize,
}

impl VectorExtractMode {
    /// Canonical lowercase name (`"contours"`, `"isobands"`, or `"polygonize"`).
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

/// Level specification for marching-squares contours and isobands.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContourExtractSpec {
    /// Contour interval in band/elevation units (default: `100.0`).
    pub increment: f32,
    /// Optional minimum contour level in band/elevation units; uses data minimum when `None`
    /// (default: `None`).
    pub minz: Option<f32>,
    /// Optional maximum contour level in band/elevation units; uses data maximum when `None`
    /// (default: `None`).
    pub maxz: Option<f32>,
    /// Upper bound on generated contour levels to cap extraction work
    /// (default: [`MAX_CONTOUR_LEVELS`]).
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

/// Styling / algorithmic pipeline for [`crate::DatasetReader::render`].
#[derive(Debug, Clone)]
pub enum RenderStyle {
    /// Single-band grayscale or colormapped rendering (default: band 1, rescale `(0.0, 255.0)`,
    /// [`ColormapName::Grayscale`]).
    SingleBand {
        /// 1-based index of the band to render.
        band_1based: u16,
        /// Linear rescale `(min, max)` mapped to `[0, 255]`.
        rescale: (f32, f32),
        /// Named colormap LUT applied to rescaled values.
        colormap: ColormapName,
    },
    /// Three-band RGB composite.
    Rgb {
        /// 1-based band indices `[R, G, B]`.
        bands_1based: [u16; 3],
        /// Per-channel lower rescale bounds `[R_min, G_min, B_min]`.
        rescale_min: [f32; 3],
        /// Per-channel upper rescale bounds `[R_max, G_max, B_max]`.
        rescale_max: [f32; 3],
    },
    /// Built-in single-channel spectral index preset (e.g. NDVI, NDWI, NBR).
    Spectral {
        /// Built-in spectral index formula.
        expr: SpectralExpr,
        /// 1-based input band indices; the first `expr.required_bands()` entries are used.
        bands_1based: [u16; 4],
        /// Linear rescale `(min, max)` applied to the index value before colormapping.
        rescale: (f32, f32),
        /// Named colormap LUT applied to rescaled index values.
        colormap: ColormapName,
    },
    /// Dual-polarization SAR false-color RGB composite (`[VV_dB, VH_dB, VV_dB - VH_dB]`).
    SarRgb {
        /// 1-based indices of the two SAR polarization bands (typically `[VV, VH]`).
        bands_1based: [u16; 2],
        /// Per-channel lower rescale bounds `[R_min, G_min, B_min]` in dB.
        rescale_min: [f32; 3],
        /// Per-channel upper rescale bounds `[R_max, G_max, B_max]` in dB.
        rescale_max: [f32; 3],
    },
    /// Lupton et al. asinh-stretched 3-band RGB composite for high-dynamic-range imagery.
    LuptonRgb {
        /// 1-based band indices `[R, G, B]`.
        bands_1based: [u16; 3],
        /// Lupton asinh stretch parameters (minimum, stretch, softening `Q`).
        params: LuptonParams,
    },
    /// Single-band custom [`ExprProgram`] expression rendered with a colormap.
    ExprVm {
        /// Compiled band-math expression program producing one scalar plane.
        prog: ExprProgram,
        /// Linear rescale `(min, max)` applied to expression output before colormapping.
        rescale: (f32, f32),
        /// Named colormap LUT applied to rescaled values.
        colormap: ColormapName,
    },
    /// Three custom [`ExprProgram`] expressions rendered as RGB channels.
    ExprRgb {
        /// Compiled expression programs `[R, G, B]`.
        progs: [ExprProgram; 3],
        /// Per-channel lower rescale bounds `[R_min, G_min, B_min]`.
        rescale_min: [f32; 3],
        /// Per-channel upper rescale bounds `[R_max, G_max, B_max]`.
        rescale_max: [f32; 3],
    },
    /// Arbitrary number of [`ExprProgram`] expressions stacked as multi-band numeric output.
    ExprMulti {
        /// Compiled expression programs evaluated into output planes in order.
        progs: Vec<ExprProgram>,
    },
    /// Raw multi-band passthrough selection for numeric/GeoTIFF/NPY outputs.
    MultiBand {
        /// 1-based source band indices to include in output order.
        bands_1based: Vec<u16>,
    },
    /// Digital Elevation Model derivative (hillshade, slope, aspect, TPI, etc.) rendered with a colormap.
    Dem {
        /// 1-based elevation band index (ignored when `math` is `Some`).
        band_1based: u16,
        /// DEM terrain derivative algorithm and parameters.
        algorithm: DemAlgorithm,
        /// Linear rescale `(min, max)` applied to the derivative output before colormapping.
        rescale: (f32, f32),
        /// Named colormap LUT applied to rescaled values.
        colormap: ColormapName,
        /// Optional pre-DEM [`ExprProgram`] used to compute the elevation plane instead of a single band.
        math: Option<ExprProgram>,
    },
    /// RGB elevation tile encoding (Mapbox Terrain-RGB or Terrarium).
    Terrain {
        /// 1-based elevation band index in meters (ignored when `math` is `Some`).
        band_1based: u16,
        /// Terrain encoding algorithm (e.g. `DemAlgorithm::TerrainRgb` or `DemAlgorithm::Terrarium`).
        algorithm: DemAlgorithm,
        /// Optional pre-encoding [`ExprProgram`] used to compute elevation in meters.
        math: Option<ExprProgram>,
    },
    /// SAR speckle filter with optional post-filter spectral preset and colormapping/RGB scaling.
    Speckle {
        /// 1-based source band indices to speckle-filter.
        bands_1based: Vec<u16>,
        /// Speckle filter algorithm and window parameters.
        algorithm: SpeckleAlgorithm,
        /// Optional post-filter spectral preset (e.g. [`SpectralExpr::SarRgb`]).
        post: Option<SpectralExpr>,
        /// Per-channel lower rescale bounds `[R_min, G_min, B_min]` (element 0 used for single-band output).
        rescale_min: [f32; 3],
        /// Per-channel upper rescale bounds `[R_max, G_max, B_max]` (element 0 used for single-band output).
        rescale_max: [f32; 3],
        /// Named colormap LUT applied when output is single-band.
        colormap: ColormapName,
    },
    /// Single complex SAR band projected to a real scalar (amplitude, intensity, phase, dB, etc.).
    Complex {
        /// 1-based index of the complex source band.
        band_1based: u16,
        /// Complex-to-real projection mode.
        mode: ComplexMode,
        /// Linear rescale `(min, max)` applied to projected values before colormapping.
        rescale: (f32, f32),
        /// Named colormap LUT applied to rescaled values.
        colormap: ColormapName,
    },
    /// Interferometric SAR complex coherence magnitude in `[0.0, 1.0]` over a boxcar window.
    ComplexCoherence {
        /// 1-based indices `[master, slave]` of the two complex source bands.
        bands_1based: [u16; 2],
        /// Odd square boxcar window size in pixels (e.g. `5` or `7`).
        window: u8,
        /// Linear rescale `(min, max)` applied to coherence values before colormapping.
        rescale: (f32, f32),
        /// Named colormap LUT applied to rescaled coherence values.
        colormap: ColormapName,
    },
    /// Multispectral + panchromatic pansharpening rendered as 3-band RGB.
    Pansharpen {
        /// 1-based source band indices laid out as `[R, G, B, PAN, 0]` when `band_count == 4`
        /// or `[R, G, B, NIR, PAN]` when `band_count == 5`.
        bands_1based: [u16; 5],
        /// Number of active entries in `bands_1based` (`4` or `5`).
        band_count: u8,
        /// Pansharpening method, channel weights, and HPM tuning parameters.
        params: PansharpenParams,
        /// Resampling kernel used to upsample lower-resolution multispectral bands.
        ms_resample: ResampleMode,
        /// Per-channel lower rescale bounds `[R_min, G_min, B_min]`.
        rescale_min: [f32; 3],
        /// Per-channel upper rescale bounds `[R_max, G_max, B_max]`.
        rescale_max: [f32; 3],
    },
    /// Vector feature extraction (contours, isobands, or polygonization) for GeoJSON/MVT output.
    Vector {
        /// 1-based source band index (ignored when `math` is `Some`).
        band_1based: u16,
        /// Optional [`ExprProgram`] producing the scalar field to vectorize instead of a single band.
        math: Option<ExprProgram>,
        /// Vector extraction algorithm (contours, isobands, or polygonize).
        mode: VectorExtractMode,
        /// Level interval and bounds for contours and isobands.
        spec: ContourExtractSpec,
        /// Mapbox Vector Tile coordinate extent per tile side (typically `4096`).
        mvt_extent: u32,
        /// Mapbox Vector Tile clipping buffer in MVT extent units outside the tile edge.
        mvt_buffer: i32,
        /// When `true`, sample an `(N+1) x (N+1)` vertex-corner lattice aligned to tile edges
        /// so adjacent tiles stitch seamlessly without gaps; when `false`, sample pixel centers.
        corner_lattice: bool,
    },
}

impl RenderStyle {
    /// The colour a `Terrarium` or `TerrainRgb` style gives a pixel with no elevation when a
    /// `nodata_height` was asked for (that height, opaque); `None` when the pixel stays masked.
    pub fn terrain_nodata_fill(&self) -> Option<[u8; 4]> {
        match self {
            Self::Terrain { algorithm, .. } => {
                Some(cogzilla_kernel::terrain_missing_rgba(*algorithm)).filter(|fill| fill[3] == 255)
            }
            _ => None,
        }
    }

    /// Drop a terrain encoding's `nodata_height`, for one scene of a mosaic: where the scene
    /// has no elevation the pixel then stays clear, and the next scene can fill it. The
    /// mosaic writes the height into what no scene filled, which is where TiTiler applies it
    /// (to the merged picture).
    #[cfg(feature = "mosaic")]
    pub(crate) fn drop_terrain_nodata_height(&mut self) {
        if let Self::Terrain { algorithm, .. } = self {
            *algorithm = algorithm.without_nodata_height();
        }
    }

    /// This style as one scene of a mosaic is drawn in it ([`Self::drop_terrain_nodata_height`]).
    #[cfg(feature = "mosaic")]
    pub(crate) fn for_mosaic_scene(&self) -> std::borrow::Cow<'_, Self> {
        if self.terrain_nodata_fill().is_some() {
            let mut scene = self.clone();
            scene.drop_terrain_nodata_height();
            std::borrow::Cow::Owned(scene)
        } else {
            std::borrow::Cow::Borrowed(self)
        }
    }

    /// Fold GDAL `scale`/`offset` into rescale bounds for `SingleBand`/`Rgb` styles (zero per-pixel cost).
    pub(crate) fn fold_unscale(&mut self, mut scale_offset_for_band: impl FnMut(u16) -> (f32, f32)) {
        let mut adj = |b1: u16, mn: f32, mx: f32| -> (f32, f32) {
            let (sc, off) = scale_offset_for_band(b1);
            if ((sc - 1.0).abs() < 1e-9 && off.abs() < 1e-9)
                || sc == 0.0
                || !sc.is_finite()
                || !off.is_finite()
            {
                (mn, mx)
            } else {
                let nmn = ((f64::from(mn) - f64::from(off)) / f64::from(sc)) as f32;
                let nmx = ((f64::from(mx) - f64::from(off)) / f64::from(sc)) as f32;
                if nmn.is_finite() && nmx.is_finite() {
                    (nmn, nmx)
                } else {
                    (mn, mx)
                }
            }
        };
        match self {
            Self::SingleBand {
                band_1based,
                rescale,
                ..
            } => {
                *rescale = adj(*band_1based, rescale.0, rescale.1);
            }
            Self::Rgb {
                bands_1based,
                rescale_min,
                rescale_max,
            } => {
                for k in 0..3 {
                    let (mn, mx) = adj(bands_1based[k], rescale_min[k], rescale_max[k]);
                    rescale_min[k] = mn;
                    rescale_max[k] = mx;
                }
            }
            _ => {}
        }
    }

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

    /// Returns `true` when `unscale` must be applied per-sample in `BandSource` (rather than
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

/// Inputs to [`XyzFastPathCheck::can_use_fast_path`], the single shared eligibility
/// predicate deciding whether a WebMercator XYZ tile request can take the fused XYZ
/// tile fast path (zero-decode passthrough / SIMD+GPU tile kernels) rather than the
/// general CRS bbox renderer.
///
/// Centralizing this check across `CogReader`, `MultiCogReader`, `MosaicReader`, and
/// `render_mosaic_scenes_styled` keeps all routes aligned on `return_mask == false`
/// (including files with alpha/internal masks), `RenderStyle::Speckle`, `RawF64`, and
/// `NpyF64` (#930).
#[derive(Debug, Clone, Copy)]
pub(crate) struct XyzFastPathCheck<'a> {
    pub(crate) style: &'a RenderStyle,
    pub(crate) format: OutputFormat,
    pub(crate) resample: ResampleMode,
    pub(crate) unscale: bool,
    pub(crate) tile_size: u32,
    pub(crate) has_buffer: bool,
    pub(crate) has_nodata_override: bool,
    pub(crate) has_custom_colormap: bool,
    pub(crate) has_color_formula: bool,
    pub(crate) return_mask: bool,
    /// `true` for mosaic routes (which support RGB-family `color_formula` RGBA
    /// post-processing and multi-scene `RawF64`/`NpyF64` folding, while routing
    /// `OutputFormat::Npy` through the general bbox mosaic path).
    pub(crate) mosaic_mode: bool,
}

impl XyzFastPathCheck<'_> {
    /// Returns `true` when the fused WebMercator XYZ tile fast path can render this
    /// request with bit-for-bit parity against the general CRS bbox path.
    pub(crate) fn can_use_fast_path(&self) -> bool {
        if (self.tile_size != 256 && self.tile_size != 512)
            || self.has_buffer
            || self.has_nodata_override
            || self.has_custom_colormap
            || !self.return_mask
            || matches!(self.style, RenderStyle::Vector { .. })
        {
            return false;
        }
        if self.has_color_formula {
            if !self.mosaic_mode {
                return false;
            }
            if !matches!(
                self.style,
                RenderStyle::Rgb { .. }
                    | RenderStyle::SarRgb { .. }
                    | RenderStyle::LuptonRgb { .. }
                    | RenderStyle::ExprRgb { .. }
                    | RenderStyle::Terrain { .. }
                    | RenderStyle::Pansharpen { .. }
            ) {
                return false;
            }
        }
        if matches!(self.format, OutputFormat::RawF64 | OutputFormat::NpyF64) {
            if !self.mosaic_mode {
                // Single/multi-COG exact f64 rendering lives in the CRS bbox renderer,
                // which handles all sample types, resampling modes, unscale, and styles.
                return false;
            }
            return !self.unscale
                && matches!(self.resample, ResampleMode::Nearest | ResampleMode::Bilinear | ResampleMode::Average | ResampleMode::Mode)
                && matches!(
                    self.style,
                    RenderStyle::SingleBand { .. }
                        | RenderStyle::Rgb { .. }
                        | RenderStyle::MultiBand { .. }
                );
        }
        if self.mosaic_mode && matches!(self.format, OutputFormat::Npy) {
            return false;
        }
        !matches!(
            self.style,
            RenderStyle::ExprRgb { .. }
                | RenderStyle::ExprMulti { .. }
                | RenderStyle::Pansharpen { .. }
                | RenderStyle::MultiBand { .. }
                | RenderStyle::Vector { .. }
        )
    }
}

/// Output encoding requested by [`RenderPlan`].
#[derive(Debug, Clone, Default)]
pub enum TilerOutputFormat {
    /// JPEG when all pixels are opaque, PNG when any pixel is transparent/masked (default).
    #[default]
    Auto,
    /// Raster image or raw numeric array encoding (PNG, JPEG, WebP, NPY, raw float/RGBA).
    Raster(OutputFormat),
    /// Cloud-optimized or tiled GeoTIFF encoding with explicit write options.
    GeoTiff(GeoTiffWriteOptions),
    /// RFC 7946 GeoJSON vector feature collection (for [`RenderStyle::Vector`]).
    GeoJson,
    /// Mapbox Vector Tile (`.mvt` / `.pbf`) protobuf encoding (for [`RenderStyle::Vector`]).
    Mvt,
}

impl TilerOutputFormat {
    /// Canonical lowercase format identifier (e.g. `"auto"`, `"png"`, `"geotiff"`, `"geojson"`, `"mvt"`).
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Raster(fmt) => fmt.as_str(),
            Self::GeoTiff(_) => "geotiff",
            Self::GeoJson => "geojson",
            Self::Mvt => "mvt",
        }
    }

    /// Canonical HTTP `Content-Type` MIME string for this output format.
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

/// Complete rendering plan for [`crate::DatasetReader::render`].
#[derive(Debug, Clone)]
pub struct RenderPlan {
    /// Band selection and visual/algorithmic rendering pipeline (default: [`RenderStyle::default`]).
    pub style: RenderStyle,
    /// Encoded output format (default: [`TilerOutputFormat::Auto`]).
    pub format: TilerOutputFormat,
    /// Spatial resampling kernel (default: [`ResampleMode::Bilinear`]).
    pub resample: ResampleMode,
    /// When `true`, apply dataset `scale` and `offset` metadata before styling/encoding
    /// (default: `false`).
    pub unscale: bool,
    /// Explicit nodata sentinel overriding dataset metadata, or `None` to use source metadata
    /// (default: `None`).
    pub nodata_override: Option<f64>,
    /// When `true`, preserve transparency/alpha mask in the encoded output; when `false`,
    /// output opaque RGB without an alpha channel where supported (default: `true`).
    pub return_mask: bool,
    /// User-facing output buffer in pixels, expanding the output `GeoBox` on all 4 sides
    /// (default: `0`).
    pub buffer_px: u32,
    /// Optional custom colormap overriding the named [`ColormapName`] in single-band styles
    /// (default: `None`).
    pub custom_colormap: Option<CustomColormap>,
    /// Optional rio-color style post-processing formula (gamma, sigmoidal, saturation) applied to
    /// RGB output (default: `None`).
    pub color_formula: Option<ColorFormula>,
    /// RPC orthorectification options (default: [`OrthoOptions::default`]).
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
    /// Construct a [`RenderPlan`] with the given `style` and `format` and default rendering options
    /// (`ResampleMode::Bilinear`, `unscale: false`, `return_mask: true`, `buffer_px: 0`).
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

/// Execution path actually taken by [`crate::DatasetReader::render`].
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
    /// Canonical lowercase snake_case name (`"passthrough"`, `"fused_cpu"`, `"gpu"`, or `"generic"`).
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
    /// Raw encoded bytes (PNG, JPEG, WebP, GeoTIFF, NPY, GeoJSON, MVT, etc.).
    pub bytes: Bytes,
    /// Canonical HTTP `Content-Type` MIME string for `bytes`.
    pub content_type: &'static str,
    /// Execution path that produced this payload.
    pub path: RenderPath,
}

/// Options for [`crate::DatasetReader::point`].
#[derive(Debug, Clone, Default)]
pub struct PointOpts {
    /// When `true`, apply dataset `scale` and `offset` metadata to sampled values (default: `false`).
    pub unscale: bool,
    /// Explicit nodata sentinel overriding dataset metadata, or `None` to use source metadata
    /// (default: `None`).
    pub nodata_override: Option<f64>,
    /// RPC orthorectification options (default: [`OrthoOptions::default`]).
    pub ortho: OrthoOptions,
}

/// Result of a single-point query on a dataset.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PointResult {
    /// Query location `[lon, lat]` in WGS84 degrees (or caller-supplied CRS coordinates).
    pub coordinates: [f64; 2],
    /// Sampled value per band in dataset order; `None` indicates nodata or masked pixels.
    pub values: Vec<Option<f64>>,
    /// Human-readable band identifiers aligned 1-to-1 with `values` (e.g. `"b1"`, `"b2"`).
    pub band_names: Vec<String>,
}

/// Options for [`crate::DatasetReader::statistics`].
#[derive(Debug, Clone)]
pub struct DatasetStatsOpts {
    /// Maximum pixel dimension along the longest axis when downsampling large datasets for
    /// summary statistics; `0` disables downsampling where supported (default: `1024`).
    pub max_size: u32,
    /// When `true`, apply dataset `scale` and `offset` metadata before computing statistics
    /// (default: `false`).
    pub unscale: bool,
    /// Explicit nodata sentinel overriding dataset metadata, or `None` to use source metadata
    /// (default: `None`).
    pub nodata_override: Option<f64>,
    /// Histogram, percentile, and categorical summary options (default: [`StatsOptions::default`]).
    pub stats: StatsOptions,
    /// RPC orthorectification options (default: [`OrthoOptions::default`]).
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

/// Typed per-band statistics returned by [`crate::DatasetReader::statistics`],
/// consumable directly by `cogzilla-ml` and `cogzilla-py` without JSON round-tripping.
#[derive(Debug, Clone)]
pub struct DatasetStatistics {
    /// Map of 1-based band keys (e.g. `"b1"`, `"b2"`) to typed per-band statistics.
    pub bands: std::collections::BTreeMap<String, cogzilla_zonal::BandStats>,
}

impl DatasetStatistics {
    /// Create an empty [`DatasetStatistics`] container with no bands.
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

/// Summary metadata returned by [`crate::DatasetReader::info`].
#[derive(Debug, Clone)]
pub struct DatasetInfo {
    /// Dataset spatial extent `[min_lon, min_lat, max_lon, max_lat]` in WGS84 degrees (`EPSG:4326`).
    pub bounds_wgs84: [f64; 4],
    /// Recommended minimum WebMercator XYZ tile zoom level.
    pub minzoom: u8,
    /// Recommended maximum WebMercator XYZ tile zoom level.
    pub maxzoom: u8,
    /// Native raster width in pixels (`0` for unbounded/virtual mosaics).
    pub width: u32,
    /// Native raster height in pixels (`0` for unbounded/virtual mosaics).
    pub height: u32,
    /// Number of bands in the dataset.
    pub band_count: u16,
    /// Native pixel sample data type.
    pub sample_type: SampleType,
    /// Dataset nodata sentinel value, if declared in metadata.
    pub nodata: Option<f64>,
    /// Per-band description strings in 1-based band order (may be empty if unavailable).
    pub band_descriptions: Vec<String>,
    /// Coordinate reference system of the dataset, when known.
    pub crs: Option<CrsModel>,
}

impl Default for DatasetInfo {
    fn default() -> Self {
        Self {
            bounds_wgs84: [-180.0, -90.0, 180.0, 90.0],
            minzoom: 0,
            maxzoom: 0,
            width: 0,
            height: 0,
            band_count: 0,
            sample_type: SampleType::Float32,
            nodata: None,
            band_descriptions: Vec::new(),
            crs: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::algorithms::{ALGORITHMS, AlgorithmId};
    use crate::auto_rescale::AutoRescaleCache;
    #[cfg(any(feature = "stac", feature = "mosaic"))]
    use crate::context::CatalogCaches;
    use crate::cog::{EngineStats, TilerContext};
    #[cfg(feature = "mosaic")]
    use crate::mosaic::MosaicQuery;
    use crate::point_batch::PointResample;
    use crate::profile::{DEFAULT_PROFILE_SAMPLES, ProfileParams, ProfileSampling};
    #[cfg(feature = "stac")]
    use crate::stac::{AssetFormat, EpochFootprintMode};
    use crate::vector::{VectorExtractMode as VecExtractMode, VectorTileFormat};
    #[cfg(feature = "zarr")]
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

        #[cfg(feature = "stac")]
        {
            for af in [AssetFormat::Cog, AssetFormat::Zarr] {
                assert_eq!(af.to_string().parse::<AssetFormat>().unwrap(), af);
            }
            assert!("bogus".parse::<AssetFormat>().unwrap_err().to_string().contains("cog"));

            for fm in [EpochFootprintMode::Intersection, EpochFootprintMode::Union] {
                assert_eq!(fm.to_string().parse::<EpochFootprintMode>().unwrap(), fm);
            }
            assert!(
                "bogus"
                    .parse::<EpochFootprintMode>()
                    .unwrap_err()
                    .to_string()
                    .contains("intersection")
            );
        }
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
        #[cfg(feature = "zarr")]
        {
            let zarr_opts = ZarrOpenOpts::default();
            assert!(!zarr_opts.decode_times);
        }
        #[cfg(feature = "mosaic")]
        {
            let mq = MosaicQuery::default();
            assert_eq!(mq.max_scenes, 64);
        }
        let pp = ProfileParams::default();
        assert_eq!(pp.sampling, ProfileSampling::FixedSamples(DEFAULT_PROFILE_SAMPLES));
        assert_eq!(Bins::default(), Bins::Count(10));

        let ctx = TilerContext::new(cogzilla_io::MemoryByteStore::new(), 1024 * 1024);
        let ctx_dbg = format!("{ctx:?}");
        assert!(ctx_dbg.contains("TilerContext"));
        assert!(ctx_dbg.contains("opened_cogs: 0"));

        #[cfg(any(feature = "stac", feature = "mosaic"))]
        {
            let caches_dbg = format!("{:?}", CatalogCaches::new());
            assert!(caches_dbg.contains("CatalogCaches"));
        }
        #[cfg(feature = "zarr")]
        {
            let zarr_dbg = format!("{:?}", ZarrCaches::new());
            assert!(zarr_dbg.contains("ZarrCaches"));
        }
        let ar_dbg = format!("{:?}", AutoRescaleCache::new());
        assert!(ar_dbg.contains("AutoRescaleCache"));
        let es_dbg = format!("{:?}", EngineStats::default());
        assert!(es_dbg.contains("EngineStats"));
        let info = DatasetInfo::default();
        assert!(info.crs.is_none());
    }
}
