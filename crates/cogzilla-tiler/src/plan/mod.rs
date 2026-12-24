//! Read options, render plans, vector extraction specs, and dataset metadata primitives.

pub mod dims;
pub(crate) mod eval;
pub(crate) mod grid;
pub(crate) mod op;
pub(crate) mod stack;
#[cfg(feature = "mosaic")]
pub mod temporal;
#[doc(hidden)]
pub mod tile;

#[cfg(feature = "mosaic")]
pub use self::temporal::TemporalWindow;

use crate::error::TilerError;
use crate::shims::{ExprProgram, GeoTiffWriteOptions};
use bytes::Bytes;
use cogzilla_kernel::{
    ColorFormula, ColormapName, ComplexMode, CustomColormapLookup, DemAlgorithm, LuptonParams,
    OutputFormat, PansharpenParams, ResampleMode, SpeckleAlgorithm, SpectralExpr,
};
use cogzilla_proj::{CrsModel, TileCoord};
use cogzilla_raster::SampleType;
use cogzilla_tms::{GeoBox, TmsDef};
#[cfg(feature = "zonal")]
use cogzilla_zonal::StatsOptions;
use serde::{Deserialize, Serialize};

use crate::ortho::OrthoOptions;

pub use crate::shims::MAX_CONTOUR_LEVELS;

/// Band or derived-band selection for [`crate::DatasetReader::read`].
#[derive(Debug, Clone, Default)]
pub enum BandSelection {
    /// Explicit list of 1-based band indices to read in order.
    Indices(Vec<u16>),
    /// Read all data bands in dataset order (default). A raster's alpha band (`ExtraSamples`
    /// alpha, as in RGBA or Gray+Alpha) is its validity mask and is left out, as in `point()`
    /// and `statistics()`; name its index in [`BandSelection::Indices`] to read it as a band.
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
            Self::ExprMulti(progs) => progs
                .iter()
                .map(ExprProgram::halo_pixels)
                .max()
                .unwrap_or(0),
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
    /// Contour interval in band/elevation units (default: `100.0`; HTTP/endpoint default via
    /// [`Self::from_opts`]: `crate::vector::DEFAULT_CONTOUR_INCREMENT`).
    pub increment: f64,
    /// Optional minimum contour level in band/elevation units; uses data minimum when `None`
    /// (default: `None`).
    pub minz: Option<f64>,
    /// Optional maximum contour level in band/elevation units; uses data maximum when `None`
    /// (default: `None`).
    pub maxz: Option<f64>,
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

impl ContourExtractSpec {
    /// Construct and validate a [`ContourExtractSpec`] from optional query/API parameters,
    /// defaulting `increment` to `crate::vector::DEFAULT_CONTOUR_INCREMENT` and `max_levels`
    /// to [`MAX_CONTOUR_LEVELS`].
    pub fn from_opts(
        increment: Option<f64>,
        minz: Option<f64>,
        maxz: Option<f64>,
    ) -> Result<Self, TilerError> {
        let spec = Self {
            increment: increment.unwrap_or(crate::shims::DEFAULT_CONTOUR_INCREMENT),
            minz,
            maxz,
            max_levels: MAX_CONTOUR_LEVELS,
        };
        spec.validate()?;
        Ok(spec)
    }

    /// Validate that `increment` is finite and positive, any `minz`/`maxz` bounds are finite
    /// with `minz <= maxz`, and `max_levels >= 1`.
    pub fn validate(&self) -> Result<(), TilerError> {
        if !self.increment.is_finite() || self.increment <= 0.0 {
            return Err(TilerError::BadRequest(format!(
                "invalid contour increment '{}': must be finite and > 0",
                self.increment
            )));
        }
        if let Some(lo) = self.minz
            && !lo.is_finite()
        {
            return Err(TilerError::BadRequest(format!(
                "invalid contour minz '{lo}': must be finite"
            )));
        }
        if let Some(hi) = self.maxz
            && !hi.is_finite()
        {
            return Err(TilerError::BadRequest(format!(
                "invalid contour maxz '{hi}': must be finite"
            )));
        }
        if let (Some(lo), Some(hi)) = (self.minz, self.maxz)
            && lo > hi
        {
            return Err(TilerError::BadRequest(format!(
                "invalid contour bounds: minz ({lo}) must be <= maxz ({hi})"
            )));
        }
        if self.max_levels == 0 {
            return Err(TilerError::BadRequest(
                "invalid contour max_levels '0': must be >= 1".into(),
            ));
        }
        Ok(())
    }

    /// Effective level cap: `self.max_levels` clamped to the hard DoS limit [`MAX_CONTOUR_LEVELS`].
    #[inline]
    pub fn effective_max_levels(&self) -> usize {
        self.max_levels.clamp(1, MAX_CONTOUR_LEVELS)
    }
}

/// Styling / algorithmic pipeline for [`crate::DatasetReader::render`].
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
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
        /// Direct RGB expressions share validity across all three channels.
        require_all_valid: bool,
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
    /// This style, built for the default bands `from`, over the same data bands of a scene that
    /// has them at `to`. `None` when they are in the same places.
    #[cfg(feature = "mosaic")]
    pub(crate) fn for_default_bands(
        &self,
        from: crate::output::select::DefaultBands,
        to: crate::output::select::DefaultBands,
    ) -> Option<Self> {
        if from == to {
            return None;
        }
        let at = |b: u16| from.band_in(to, b);
        let mut style = self.clone();
        match &mut style {
            Self::SingleBand { band_1based, .. } | Self::Complex { band_1based, .. } => {
                *band_1based = at(*band_1based);
            }
            Self::Rgb { bands_1based, .. } | Self::LuptonRgb { bands_1based, .. } => {
                *bands_1based = bands_1based.map(at);
            }
            Self::SarRgb { bands_1based, .. } | Self::ComplexCoherence { bands_1based, .. } => {
                *bands_1based = bands_1based.map(at);
            }
            Self::Spectral {
                expr, bands_1based, ..
            } => {
                for b in bands_1based.iter_mut().take(expr.required_bands()) {
                    *b = at(*b);
                }
            }
            Self::MultiBand { bands_1based } | Self::Speckle { bands_1based, .. } => {
                for b in bands_1based {
                    *b = at(*b);
                }
            }
            Self::Pansharpen {
                bands_1based,
                band_count,
                ..
            } => {
                for b in bands_1based.iter_mut().take(usize::from(*band_count)) {
                    *b = at(*b);
                }
            }
            Self::ExprVm { prog, .. } => *prog = prog.map_bands(at),
            Self::ExprRgb { progs, .. } => {
                for prog in progs {
                    *prog = prog.map_bands(at);
                }
            }
            Self::ExprMulti { progs } => {
                for prog in progs {
                    *prog = prog.map_bands(at);
                }
            }
            Self::Dem {
                band_1based, math, ..
            }
            | Self::Terrain {
                band_1based, math, ..
            }
            | Self::Vector {
                band_1based, math, ..
            } => {
                *band_1based = at(*band_1based);
                if let Some(prog) = math {
                    *prog = prog.map_bands(at);
                }
            }
        }
        Some(style)
    }

    /// Whether this style shows or returns bands as read. An integer band's average is then
    /// rounded to its type, as GDAL does. Every other style computes on the samples, which
    /// keep their fraction (#3337).
    pub(crate) fn reads_raw_bands(&self) -> bool {
        match self {
            Self::SingleBand { .. } | Self::Rgb { .. } | Self::MultiBand { .. } => true,
            Self::Spectral { .. }
            | Self::SarRgb { .. }
            | Self::LuptonRgb { .. }
            | Self::ExprVm { .. }
            | Self::ExprRgb { .. }
            | Self::ExprMulti { .. }
            | Self::Dem { .. }
            | Self::Terrain { .. }
            | Self::Speckle { .. }
            | Self::Complex { .. }
            | Self::ComplexCoherence { .. }
            | Self::Pansharpen { .. }
            | Self::Vector { .. } => false,
        }
    }

    /// The colour a `Terrarium` or `TerrainRgb` style gives a pixel with no elevation when a
    /// `nodata_height` was asked for (that height, opaque); `None` when the pixel stays masked.
    pub fn terrain_nodata_fill(&self) -> Option<[u8; 4]> {
        match self {
            Self::Terrain { algorithm, .. } => {
                Some(cogzilla_kernel::terrain_missing_rgba(*algorithm))
                    .filter(|fill| fill[3] == 255)
            }
            _ => None,
        }
    }

    /// Drop a terrain encoding's `nodata_height`, for one scene of a mosaic: where the scene
    /// has no elevation the pixel then stays clear, and the next scene can fill it. The
    /// mosaic writes the height into what no scene filled, which is where TiTiler applies it
    /// (to the merged picture).
    #[cfg(all(feature = "mosaic", not(target_arch = "wasm32")))]
    /// When folding a non-`First` mosaic with [`RenderStyle::Terrain`] (`terrarium`/`terrainrgb`),
    /// return the 1-band scalar elevation style to acquire per scene BEFORE compositing so
    /// `pixel_selection` composites elevations rather than base-256 RGB bytes (#3294).
    #[cfg_attr(not(feature = "native-io"), allow(dead_code))]
    pub(crate) fn terrain_elevation_scene_style(&self) -> Option<Self> {
        match self {
            Self::Terrain {
                band_1based, math, ..
            } => Some(match math {
                #[cfg(feature = "expr-vm")]
                Some(prog) => Self::ExprVm {
                    prog: prog.clone(),
                    rescale: (0.0, 255.0),
                    colormap: ColormapName::Grayscale,
                },
                #[cfg(not(feature = "expr-vm"))]
                Some(_) => Self::SingleBand {
                    band_1based: *band_1based,
                    rescale: (0.0, 255.0),
                    colormap: ColormapName::Grayscale,
                },
                None => Self::SingleBand {
                    band_1based: *band_1based,
                    rescale: (0.0, 255.0),
                    colormap: ColormapName::Grayscale,
                },
            }),
            _ => None,
        }
    }

    /// Drop any terrain `nodata_height` before rendering an individual mosaic scene so
    /// missing pixels stay transparent for later scenes.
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

    /// Whether `unscale` can be algebraically folded into rescale bounds for every band
    /// referenced by `self`.
    ///
    /// Returns `false` when `self.needs_source_unscale(format)` is true, or when any referenced
    /// band has a zero/non-finite scale or non-finite offset, or when inverse-scaling the
    /// rescale bounds overflows to non-finite `f32` (#3109).
    pub(crate) fn can_fold_unscale(
        &self,
        format: OutputFormat,
        mut scale_offset_for_band: impl FnMut(u16) -> (f64, f64),
    ) -> bool {
        if self.needs_source_unscale(format) {
            return false;
        }
        let mut band_foldable = |b1: u16, mn: f32, mx: f32| -> bool {
            let (sc, off) = scale_offset_for_band(b1);
            if !sc.is_finite() || !off.is_finite() || sc == 0.0 {
                return false;
            }
            if (sc - 1.0).abs() < 1e-9 && off.abs() < 1e-9 {
                return true;
            }
            let nmn = ((f64::from(mn) - off) / sc) as f32;
            let nmx = ((f64::from(mx) - off) / sc) as f32;
            nmn.is_finite() && nmx.is_finite()
        };
        match self {
            Self::SingleBand {
                band_1based,
                rescale,
                ..
            } => band_foldable(*band_1based, rescale.0, rescale.1),
            Self::Rgb {
                bands_1based,
                rescale_min,
                rescale_max,
                ..
            } => (0..3).all(|k| band_foldable(bands_1based[k], rescale_min[k], rescale_max[k])),
            _ => false,
        }
    }

    /// Fold GDAL `scale`/`offset` into rescale bounds for `SingleBand`/`Rgb` styles (zero per-pixel cost).
    ///
    /// Returns `true` if every referenced band was algebraically folded (or identity), and
    /// `false` (leaving `self` untouched) if any referenced band requires per-sample unscaling
    /// (for example `scale == 0.0` with a nonzero `offset`, #3109).
    pub(crate) fn fold_unscale(
        &mut self,
        mut scale_offset_for_band: impl FnMut(u16) -> (f64, f64),
    ) -> bool {
        let mut adj = |b1: u16, mn: f32, mx: f32| -> Option<(f32, f32)> {
            let (sc, off) = scale_offset_for_band(b1);
            if !sc.is_finite() || !off.is_finite() || sc == 0.0 {
                return None;
            }
            if (sc - 1.0).abs() < 1e-9 && off.abs() < 1e-9 {
                return Some((mn, mx));
            }
            let nmn = ((f64::from(mn) - off) / sc) as f32;
            let nmx = ((f64::from(mx) - off) / sc) as f32;
            (nmn.is_finite() && nmx.is_finite()).then_some((nmn, nmx))
        };
        match self {
            Self::SingleBand {
                band_1based,
                rescale,
                ..
            } => {
                let Some(next) = adj(*band_1based, rescale.0, rescale.1) else {
                    return false;
                };
                *rescale = next;
                true
            }
            Self::Rgb {
                require_all_valid: _,
                bands_1based,
                rescale_min,
                rescale_max,
            } => {
                let mut next_min = *rescale_min;
                let mut next_max = *rescale_max;
                for k in 0..3 {
                    let Some((mn, mx)) = adj(bands_1based[k], rescale_min[k], rescale_max[k])
                    else {
                        return false;
                    };
                    next_min[k] = mn;
                    next_max[k] = mx;
                }
                *rescale_min = next_min;
                *rescale_max = next_max;
                true
            }
            _ => false,
        }
    }

    pub(crate) fn requires_all_rgb_valid(&self) -> bool {
        matches!(
            self,
            Self::Rgb {
                require_all_valid: true,
                ..
            }
        )
    }

    /// Scalar math over sampled planes. Spatial programs require the halo renderer.
    pub(crate) fn pointwise_expression(&self) -> Option<&ExprProgram> {
        #[cfg(feature = "expr-vm")]
        if let Self::ExprVm { prog, .. } = self
            && prog.pointwise().is_some()
            && !prog.used_bands.is_empty()
        {
            return Some(prog);
        }
        None
    }

    /// 1-based source band indices for direct band-passthrough styles (`SingleBand`, `Rgb`, `MultiBand`).
    pub(crate) fn direct_band_indices(&self) -> Option<&[u16]> {
        match self {
            Self::SingleBand { band_1based, .. } => Some(std::slice::from_ref(band_1based)),
            Self::Rgb { bands_1based, .. } => Some(bands_1based.as_slice()),
            Self::MultiBand { bands_1based } => Some(bands_1based.as_slice()),
            _ => None,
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
}

/// Inputs to [`XyzFastPathCheck::can_use_fast_path`], the single shared eligibility
/// predicate deciding whether a WebMercator XYZ tile request can take the fused XYZ
/// tile fast path (zero-decode passthrough / SIMD+GPU tile kernels) rather than the
/// general CRS bbox renderer.
///
/// Centralizing this check across `CogReader`, `MultiCogReader`, `MosaicReader`, and
/// `render_mosaic_scenes_styled_with_coverage` keeps all routes aligned on `return_mask == false`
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
    pub(crate) has_custom_algorithm: bool,
    pub(crate) has_color_formula: bool,
    pub(crate) return_mask: bool,
    /// `true` for mosaic routes (which support RGB-family `color_formula` RGBA
    /// post-processing and multi-scene `RawF64`/`NpyF64` folding, while routing
    /// `OutputFormat::Npy` through the general bbox mosaic path).
    pub(crate) mosaic_mode: bool,
}

impl<'a> XyzFastPathCheck<'a> {
    /// Build a fast-path eligibility check directly from a `RenderPlan`.
    pub(crate) fn from_plan(
        plan: &'a RenderPlan,
        format: OutputFormat,
        tile_size: u32,
        has_nodata_override: bool,
        mosaic_mode: bool,
    ) -> Self {
        Self {
            style: &plan.style,
            format,
            resample: plan.resample,
            unscale: plan.unscale,
            tile_size,
            has_buffer: plan.buffer_px != 0,
            has_nodata_override,
            has_custom_colormap: plan.custom_colormap.is_some(),
            has_custom_algorithm: plan.custom_algorithm.is_some(),
            has_color_formula: plan.color_formula.is_some(),
            return_mask: plan.return_mask,
            mosaic_mode,
        }
    }

    /// Returns `true` when the fused WebMercator XYZ tile fast path can render this
    /// request with bit-for-bit parity against the general CRS bbox path.
    pub(crate) fn can_use_fast_path(&self) -> bool {
        if (self.tile_size != 256 && self.tile_size != 512)
            || self.has_buffer
            || self.has_nodata_override
            || self.has_custom_colormap
            || self.has_custom_algorithm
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
                && matches!(
                    self.resample,
                    ResampleMode::Nearest
                        | ResampleMode::Bilinear
                        | ResampleMode::Average
                        | ResampleMode::Mode
                )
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
            other => OutputFormat::parse_with_unknown(other, |formats| {
                format!(
                    "unknown tiler output format '{s}' (expected one of: auto, {}, geotiff, geojson, mvt)",
                    formats.join(", ")
                )
            })
            .map(Self::Raster),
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
    pub custom_colormap: Option<CustomColormapLookup>,
    /// Optional pluggable CPU pixel algorithm applied to the read [`crate::RasterBuffer`]
    /// before visual/numeric encoding (default: `None`).
    ///
    /// When `None`, built-in readers stay on their static passthrough / GPU / fused CPU fast paths.
    pub custom_algorithm: Option<crate::custom::CustomAlgorithmInvocation>,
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
            custom_algorithm: None,
            color_formula: None,
            ortho: OrthoOptions::default(),
        }
    }
}

impl RenderPlan {
    fn styled(style: RenderStyle) -> Self {
        Self::new(style, TilerOutputFormat::default())
    }

    /// Grayscale rendering of 1-based `band_1based`.
    pub fn single_band(band_1based: u16) -> Self {
        Self::styled(RenderStyle::SingleBand {
            band_1based,
            rescale: (0.0, 255.0),
            colormap: ColormapName::Grayscale,
        })
    }

    /// 3-band RGB composite of 1-based `bands_1based`, rescaled from `0..=255`.
    pub fn rgb(bands_1based: [u16; 3]) -> Self {
        Self::styled(RenderStyle::Rgb {
            require_all_valid: false,
            bands_1based,
            rescale_min: [0.0; 3],
            rescale_max: [255.0; 3],
        })
    }

    /// Raw multi-band selection of 1-based `bands_1based` (numeric / GeoTIFF / NPY outputs);
    /// defaults to NPY since `MultiBand` rejects image formats.
    pub fn multi_band(bands_1based: Vec<u16>) -> Self {
        Self::new(
            RenderStyle::MultiBand { bands_1based },
            TilerOutputFormat::Raster(OutputFormat::Npy),
        )
    }

    /// Custom band-math `program`, rescaled from `0.0..=1.0` to grayscale.
    pub fn expr(prog: ExprProgram) -> Self {
        Self::styled(RenderStyle::ExprVm {
            prog,
            rescale: (0.0, 1.0),
            colormap: ColormapName::Grayscale,
        })
    }

    /// Compile band-math `expr` into [`RenderPlan::expr`] so callers need not import `ExprProgram`.
    ///
    /// # Errors
    /// Returns [`TilerError::BadRequest`] if the expression fails to compile.
    pub fn expr_str(expr: &str) -> Result<Self, TilerError> {
        ExprProgram::compile(expr)
            .map(Self::expr)
            .map_err(TilerError::BadRequest)
    }

    /// Linear `(min, max)` rescale (applied to every channel of RGB-style plans). No-op on styles
    /// without a rescale knob (e.g. [`RenderStyle::MultiBand`]).
    pub fn with_rescale(mut self, min: f32, max: f32) -> Self {
        match &mut self.style {
            RenderStyle::SingleBand { rescale, .. }
            | RenderStyle::Spectral { rescale, .. }
            | RenderStyle::ExprVm { rescale, .. }
            | RenderStyle::Dem { rescale, .. }
            | RenderStyle::Complex { rescale, .. }
            | RenderStyle::ComplexCoherence { rescale, .. } => *rescale = (min, max),
            RenderStyle::Rgb {
                rescale_min,
                rescale_max,
                ..
            }
            | RenderStyle::SarRgb {
                rescale_min,
                rescale_max,
                ..
            }
            | RenderStyle::ExprRgb {
                rescale_min,
                rescale_max,
                ..
            }
            | RenderStyle::Speckle {
                rescale_min,
                rescale_max,
                ..
            }
            | RenderStyle::Pansharpen {
                rescale_min,
                rescale_max,
                ..
            } => {
                (*rescale_min, *rescale_max) = ([min; 3], [max; 3]);
            }
            _ => {}
        }
        self
    }

    /// Named colormap for single-channel styles. No-op on styles without a colormap.
    pub fn with_colormap(mut self, name: ColormapName) -> Self {
        match &mut self.style {
            RenderStyle::SingleBand { colormap, .. }
            | RenderStyle::Spectral { colormap, .. }
            | RenderStyle::ExprVm { colormap, .. }
            | RenderStyle::Dem { colormap, .. }
            | RenderStyle::Speckle { colormap, .. }
            | RenderStyle::Complex { colormap, .. }
            | RenderStyle::ComplexCoherence { colormap, .. } => {
                *colormap = name;
                self.custom_colormap = None;
            }
            _ => {}
        }
        self
    }

    pub fn with_resample(mut self, resample: ResampleMode) -> Self {
        self.resample = resample;
        self
    }
    pub fn with_format(mut self, format: TilerOutputFormat) -> Self {
        self.format = format;
        self
    }
    pub fn png(self) -> Self {
        self.with_format(TilerOutputFormat::Raster(OutputFormat::Png))
    }
    /// Aligned source tiles may still use zero-decode passthrough when eligible.
    pub fn jpeg(self, quality: u8) -> Self {
        self.with_format(TilerOutputFormat::Raster(OutputFormat::Jpeg { quality }))
    }
    /// Lossless WebP when `quality` is `None`. Aligned source tiles may still use zero-decode
    /// passthrough when eligible.
    pub fn webp(self, quality: Option<f32>) -> Self {
        self.with_format(TilerOutputFormat::Raster(OutputFormat::Webp { quality }))
    }
    pub fn geotiff(self, opts: GeoTiffWriteOptions) -> Self {
        self.with_format(TilerOutputFormat::GeoTiff(opts))
    }
    pub fn with_nodata(mut self, nodata: f64) -> Self {
        self.nodata_override = Some(nodata);
        self
    }
    pub fn with_unscale(mut self, unscale: bool) -> Self {
        self.unscale = unscale;
        self
    }
    pub fn with_return_mask(mut self, return_mask: bool) -> Self {
        self.return_mask = return_mask;
        self
    }

    /// Override the named colormap with a 256-entry `[r, g, b, a]` lookup table.
    pub fn with_custom_colormap_lut(mut self, lut: &[[u8; 4]; 256]) -> Self {
        self.custom_colormap = Some(CustomColormapLookup::from_rgba_lut(lut));
        self
    }

    /// Attach a pluggable CPU [`crate::CustomAlgorithm`] to transform the read [`crate::RasterBuffer`]
    /// before encoding.
    pub fn with_custom_algorithm<A: crate::custom::CustomAlgorithm>(
        mut self,
        algorithm: A,
    ) -> Self {
        self.custom_algorithm = Some(crate::custom::CustomAlgorithmInvocation::new(
            std::sync::Arc::new(algorithm),
        ));
        self
    }

    /// Attach a shared `Arc<dyn CustomAlgorithm>` to this plan.
    pub fn with_custom_algorithm_arc(
        mut self,
        algorithm: std::sync::Arc<dyn crate::custom::CustomAlgorithm>,
    ) -> Self {
        self.custom_algorithm = Some(crate::custom::CustomAlgorithmInvocation::new(algorithm));
        self
    }

    /// Attach a [`crate::CustomAlgorithmInvocation`] (algorithm + optional JSON parameters).
    pub fn with_custom_algorithm_invocation(
        mut self,
        invocation: crate::custom::CustomAlgorithmInvocation,
    ) -> Self {
        self.custom_algorithm = Some(invocation);
        self
    }
    pub fn with_buffer_px(mut self, buffer_px: u32) -> Self {
        self.buffer_px = buffer_px;
        self
    }
    pub fn with_custom_colormap(mut self, colormap: CustomColormapLookup) -> Self {
        self.custom_colormap = Some(colormap);
        self
    }
    pub fn with_color_formula(mut self, formula: ColorFormula) -> Self {
        self.color_formula = Some(formula);
        self
    }
    pub fn with_ortho(mut self, ortho: OrthoOptions) -> Self {
        self.ortho = ortho;
        self
    }
}

/// What a [`crate::DatasetReader::render_target`] call renders onto.
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)] // short-lived request value; boxing would burden `Target::Grid(geobox)` callers
pub enum Target {
    /// XYZ tile in a named OGC TileMatrixSet (preserves zero-decode passthrough & const-size fused tile paths).
    Tile {
        tms: &'static TmsDef,
        coord: TileCoord,
        size: u32,
    },
    /// Arbitrary georeferenced grid (`GeoBox`).
    Grid(GeoBox),
    /// Native-grid preview scaled down to fit within `max_size` pixels on the longest edge. Zero preserves the native grid.
    Preview { max_size: u32 },
}

impl Target {
    pub fn tile(tms: &'static TmsDef, coord: TileCoord, size: u32) -> Self {
        Self::Tile { tms, coord, size }
    }
    pub fn grid(geobox: GeoBox) -> Self {
        Self::Grid(geobox)
    }
    pub fn preview(max_size: u32) -> Self {
        Self::Preview { max_size }
    }

    /// Resolve to the concrete [`GeoBox`]; `info` is only called for [`Target::Preview`], which
    /// uses the native grid when available and otherwise spans the WGS84 bounds.
    pub fn geobox(
        &self,
        info: impl FnOnce() -> Result<DatasetInfo, TilerError>,
    ) -> Result<GeoBox, TilerError> {
        match self {
            Self::Grid(geobox) => Ok(geobox.clone()),
            Self::Tile { tms, coord, size } => Ok(GeoBox::from_tms_tile(
                tms,
                coord.z,
                coord.x,
                coord.y,
                Some(*size),
            )?),
            Self::Preview { max_size } => {
                let info = info()?;
                if info.width > 0 && info.height > 0 {
                    let (w, h) = dims::max_size_dims(info.width, info.height, *max_size);
                    let (Some(crs), Some(affine)) = (&info.crs, info.native_affine) else {
                        return Ok(GeoBox::from_bbox(info.bounds_wgs84, CrsModel::WGS84, w, h)?);
                    };
                    let (sx, sy) = (
                        f64::from(info.width) / f64::from(w),
                        f64::from(info.height) / f64::from(h),
                    );
                    let scaled = cogzilla_raster::Affine2D {
                        a: affine.a * sx,
                        b: affine.b * sy,
                        c: affine.c,
                        d: affine.d * sx,
                        e: affine.e * sy,
                        f: affine.f,
                    };
                    return Ok(GeoBox::new(crs.clone(), scaled, w, h)?);
                }

                let Some(limit) = crate::MaxSize::from_raw(*max_size).as_limit() else {
                    return Err(TilerError::BadRequest(
                        "native preview requires a dataset with pixel dimensions".into(),
                    ));
                };
                // Virtual mosaic: aspect ratio of the (normalised) WGS84 bounds.
                let norm =
                    cogzilla_tms::geobox::normalize_bbox(info.bounds_wgs84, &CrsModel::WGS84)?;
                let (bw, bh) = (norm[2] - norm[0], norm[3] - norm[1]);
                if !(bw.is_finite() && bh.is_finite() && bw > 0.0 && bh > 0.0) {
                    return Err(TilerError::BadRequest(
                        "preview needs non-empty WGS84 bounds".into(),
                    ));
                }
                let (w, h) = crate::plan::dims::bbox_aspect_dims(norm, limit.get(), None, None);
                Ok(GeoBox::from_bbox(info.bounds_wgs84, CrsModel::WGS84, w, h)?)
            }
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
#[derive(Debug, Clone, Deserialize)]
pub struct PointResult {
    /// Query location `[lon, lat]` in WGS84 degrees (or caller-supplied CRS coordinates).
    pub coordinates: [f64; 2],
    /// Sampled value per band in dataset order; `None` indicates nodata or masked pixels.
    pub values: Vec<Option<f64>>,
    /// Raw Int64/UInt64 samples aligned with `values`, empty for computed results.
    #[serde(skip)]
    pub exact_values: Vec<Option<serde_json::Number>>,
    /// Human-readable band identifiers aligned 1-to-1 with `values` (e.g. `"b1"`, `"b2"`).
    pub band_names: Vec<String>,
}

impl PointResult {
    #[cfg(feature = "stac")]
    pub(crate) fn sample_at(&self, i: usize) -> (Option<f64>, Option<serde_json::Number>) {
        (
            self.values.get(i).copied().flatten(),
            self.exact_values.get(i).cloned().flatten(),
        )
    }

    /// Prefer integer samples for the wire representation, retaining nulls and floats.
    pub fn json_values(&self) -> Vec<Option<serde_json::Number>> {
        point_numbers(&self.values, &self.exact_values)
    }
}

pub(crate) fn point_numbers(
    values: &[Option<f64>],
    exact: &[Option<serde_json::Number>],
) -> Vec<Option<serde_json::Number>> {
    values
        .iter()
        .enumerate()
        .map(|(i, v)| {
            v.and_then(|v| {
                exact
                    .get(i)
                    .cloned()
                    .flatten()
                    .or_else(|| serde_json::Number::from_f64(v))
            })
        })
        .collect()
}

impl Serialize for PointResult {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let mut result = serializer.serialize_struct("PointResult", 3)?;
        result.serialize_field("coordinates", &self.coordinates)?;
        result.serialize_field("values", &self.json_values())?;
        result.serialize_field("band_names", &self.band_names)?;
        result.end()
    }
}

/// Options for [`crate::DatasetReader::statistics`].
#[cfg(feature = "zonal")]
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

#[cfg(feature = "zonal")]
impl DatasetStatsOpts {
    pub fn size(&self) -> crate::MaxSize {
        self.max_size.into()
    }
}

#[cfg(feature = "zonal")]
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
#[cfg(feature = "zonal")]
#[derive(Debug, Clone)]
pub struct DatasetStatistics {
    /// Map of 1-based band keys (e.g. `"b1"`, `"b2"`) to typed per-band statistics.
    pub bands: std::collections::BTreeMap<String, cogzilla_zonal::BandStats>,
}

#[cfg(feature = "zonal")]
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

#[cfg(feature = "zonal")]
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
    /// Native pixel→CRS affine of the full-resolution grid (in [`Self::crs`]), when the dataset
    /// has a single regular georeferenced grid (`None` for virtual mosaics, RPC/GCP, non-affine Zarr, ...).
    pub native_affine: Option<cogzilla_raster::Affine2D>,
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
            native_affine: None,
        }
    }
}

#[cfg(test)]
mod tests;
