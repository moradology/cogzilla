use std::cell::RefCell;
use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub};

use bytes::{BufMut, Bytes, BytesMut};
use cogzilla_proj::{CoordPlan, FilterFootprint};
use cogzilla_raster::coord_scale::AxisScale;
pub use cogzilla_raster::coord_scale::{
    exact_coord_scale, grid_coord_scale, separable_coord_scale,
};

use crate::colormap::{ColormapLut, ColormapName};
use crate::jpeg_fast::{empty_black_jpeg, encode_jpeg_rgb, encode_jpeg_rgba};
use crate::png_fast::{
    empty_transparent_png, encode_filtered_png_from_scratch, filter_sub_ga_row, filter_sub_rgb_row,
    filter_sub_rgba_row, filter_sub_u8_row, prepare_png_scratch,
};

#[inline]
fn build_plte_opaque(lut: &ColormapLut) -> &[u8] {
    lut.rgb_table().as_flattened()
}

/// Checked `(pw, ph, pw * ph)` for a `(w + 2*halo) x (h + 2*halo)` padded plane.
/// Returns `None` on arithmetic overflow.
#[inline]
pub(super) fn checked_halo_dims(w: usize, h: usize, halo: usize) -> Option<(usize, usize, usize)> {
    let h2 = halo.checked_mul(2)?;
    let pw = w.checked_add(h2)?;
    let ph = h.checked_add(h2)?;
    let npad = pw.checked_mul(ph)?;
    Some((pw, ph, npad))
}

mod array;
mod complex;
mod dem;
mod expr;
mod horizon;
mod npy;
mod pansharpen;
mod rgb;
mod scalar_color;
mod single_band;
mod speckle;
mod stencil;
mod support;
mod vector_field;
mod viewshed;
mod widened;
mod wind_glyph;

pub use stencil::{
    checked_bilinear, checked_bilinear_on_axis, checked_cubic, checked_cubic_on_axis,
};
pub use support::{FootprintAxis, footprint_cells};

pub use self::array::{
    ArrayEncoding, encode_f32_array, render_f32_array, render_f32_array_to_size,
};

pub use self::complex::{
    ComplexMode, eval_coherence_plane, project_complex, project_complex_f64,
    render_complex_coherence_tile, render_complex_tile, sample_complex_f64_general_scaled,
    sample_complex_footprint_f64, sample_complex_general_scaled, sample_complex_pair_f64_scaled,
    sample_complex_pair_scaled,
};

pub use self::dem::{
    CurvatureKind, DemAlgorithm, DemPlaneGrid, DemStencil3x3, OpennessKind, ShadedReliefStyle,
    dem_gradient, empty_terrain_tile_bytes, encode_contours_rgb, encode_contours_rgb_f64,
    encode_terrain_pixel, encode_terrain_plane_rgba, encode_terrain_rgb, encode_terrarium_rgb,
    eval_dem_scalar_plane, eval_dem_stencil, eval_shaded_relief_pixel, eval_shaded_relief_plane,
    eval_shaded_relief_plane_rgba, eval_tpi_windowed, oklab_modulate_rgb, render_dem_algorithm,
    render_terrain_tile, safe_rescale_denom, terrain_missing_planes, terrain_missing_rgba,
    terrain_sample_f32, terrain_sample_rgba, write_terrain_plane_rgba,
};
#[cfg(feature = "expr-vm")]
pub use self::expr::render_expr_vm;
pub use self::expr::{
    render_bandmath, render_bandmath1, render_bandmath2, render_bandmath3, render_bandmath4,
    render_sar_rgb,
};
use self::expr::{render_eval_fn, render_plane_single};
pub use self::horizon::{
    HorizonModulateParams, HorizonPlaneGrid, eval_horizon_plane, eval_horizon_plane_with_clean,
    eval_shaded_relief_horizon_plane, oklab_modulate_rgb_horizon,
};
pub use self::npy::{
    encode_npy_exact_i64, encode_npy_exact_i64_masked, encode_npy_exact_u64,
    encode_npy_exact_u64_masked, encode_npy_f32_header, encode_npy_header, encode_npy_typed,
    encode_npy_typed_f64, encode_npy_typed_f64_with, encode_npy_typed_f64_with_alpha,
    f32_npy_shape, is_valid_mask_sample, npy_descr, retype_f32_npy_in_place_with,
    retype_f32_npy_with, retype_value_with_mask, wrap_raw_f32_as_npy,
    wrap_raw_f32_as_npy_with_alpha_mask, wrap_raw_f32_as_npy_with_mask,
};
pub use self::pansharpen::{
    PansharpenMethod, PansharpenParams, lowpass_pan_box_into, pansharpen_hpm_strip,
    pansharpen_pixel, pansharpen_scanline,
};
pub use self::rgb::{
    LuptonParams, lupton_rgb_f32, lupton_rgb_u8, render_lupton_rgb, render_rgb_bands,
    render_rgb_bands_strict,
};
pub use self::scalar_color::{
    ScalarColorizer, colorize_f32_plane_rgba, formula_levels, rescale_byte,
};
pub use self::single_band::{render_single_band, sample_bands_into, sample_single_band_into};
pub use self::speckle::{
    SpeckleAlgorithm, apply_speckle_post_planes, render_speckle_tile, speckle_filter_plane,
    speckle_filter_plane_f64_cropped, speckle_filter_plane_into, speckle_filter_unpadded,
};
pub use self::vector_field::{
    DEFAULT_WIND_PNG_RANGE, EARTH_RADIUS_M, UvFrame, VectorAlgorithm, compute_kinematics,
    pack_wind_png_rgba, rotate_uv_grid_to_earth, rotate_uv_grid_to_earth_sin_cos,
};
pub use self::viewshed::{
    VIEWSHED_NODATA, VIEWSHED_OCCLUDED, VIEWSHED_VISIBLE, ViewshedError, ViewshedParams,
    compute_viewshed,
};
use self::widened::{
    AxisTapTable, SeparableTables, lanczos3_lut, plan_separable_conv_scale,
    widened_plane_separable_into_with_tables, widened_rgb_separable_stream_clean,
};
pub use self::widened::{
    WidenedSampler, gdal_kernel_scale, kernel_widens, plan_widened_scale,
    sample_f64_kernel_widened, sample_kernel_widened, widened_kernel_radius, widened_plane,
    widened_plane_separable,
};
pub use self::wind_glyph::{
    BarbShape, DEFAULT_GLYPH_LINE_WIDTH, DEFAULT_GLYPH_SPACING, DEFAULT_QUIVER_SCALE,
    GLYPH_SPACING_RANGE, GlyphKind, GlyphStyle, GlyphVector, KNOTS_PER_MPS, MAX_BARB_KNOTS,
    MIN_GLYPH_HALO, SpeedUnits, barb_shape, render_wind_glyphs,
};

/// The palette for a colour-mapped tile that may have empty pixels
/// ([`NodataPalette::index`](crate::colormap::NodataPalette::index) places a byte value).
#[inline]
fn build_plte_nodata(lut: &ColormapLut) -> &crate::colormap::NodataPalette {
    lut.nodata_palette()
}

use crate::source::BandSource;
use crate::webp_fast::{empty_transparent_webp, encode_webp_rgb, encode_webp_rgba};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResampleMode {
    Nearest,
    Bilinear,
    Cubic,
    CubicSpline,
    Lanczos,
    Average,
    Mode,
    Gauss,
    Rms,
    Min,
    Max,
    Med,
    Q1,
    Q3,
    Sum,
}

impl ResampleMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Nearest => "nearest",
            Self::Bilinear => "bilinear",
            Self::Cubic => "cubic",
            Self::CubicSpline => "cubic_spline",
            Self::Lanczos => "lanczos",
            Self::Average => "average",
            Self::Mode => "mode",
            Self::Gauss => "gauss",
            Self::Rms => "rms",
            Self::Min => "min",
            Self::Max => "max",
            Self::Med => "med",
            Self::Q1 => "q1",
            Self::Q3 => "q3",
            Self::Sum => "sum",
        }
    }

    /// Select a GDAL Q1, median or Q3 from valid samples using a total-order comparator.
    /// Each overlapping cell contributes once, including partially covered cells.
    /// Returns None for empty input or a different resampling mode.
    pub fn order_statistic_by<T: Copy>(
        self,
        values: impl Iterator<Item = T>,
        cmp: impl FnMut(&T, &T) -> std::cmp::Ordering,
    ) -> Option<T> {
        self.order_statistic_with_sort(values, |samples| samples.sort_unstable_by(cmp))
    }

    fn order_statistic_with_sort<T: Copy>(
        self,
        mut values: impl Iterator<Item = T>,
        sort: impl FnOnce(&mut [T]),
    ) -> Option<T> {
        let mut stack = [values.next()?; 64];
        let mut len = 1;
        let mut heap = Vec::new();
        while let Some(value) = values.next() {
            if len == stack.len() {
                heap.reserve(128);
                heap.extend_from_slice(&stack);
                heap.push(value);
                heap.extend(values);
                break;
            }
            stack[len] = value;
            len += 1;
        }
        let samples = if heap.is_empty() {
            &mut stack[..len]
        } else {
            heap.as_mut_slice()
        };
        // GDAL 3.12 GWKAverageOrModeThread selects ceil(q * n) - 1.
        let n = samples.len();
        let rank = match self {
            Self::Q1 => (n - 1) / 4,
            Self::Med => (n - 1) / 2,
            Self::Q3 => n - 1 - n / 4,
            _ => return None,
        };
        sort(samples);
        Some(samples[rank])
    }
}

impl std::fmt::Display for ResampleMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for ResampleMode {
    type Err = cogzilla_raster::ParseEnumError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "nearest" | "near" => Ok(Self::Nearest),
            "bilinear" | "linear" => Ok(Self::Bilinear),
            "cubic" => Ok(Self::Cubic),
            "cubic_spline" | "cubicspline" => Ok(Self::CubicSpline),
            "lanczos" => Ok(Self::Lanczos),
            "average" | "avg" => Ok(Self::Average),
            "mode" => Ok(Self::Mode),
            "gauss" => Ok(Self::Gauss),
            "rms" => Ok(Self::Rms),
            "min" => Ok(Self::Min),
            "max" => Ok(Self::Max),
            "med" | "median" => Ok(Self::Med),
            "q1" => Ok(Self::Q1),
            "q3" => Ok(Self::Q3),
            "sum" => Ok(Self::Sum),
            _ => Err(cogzilla_raster::ParseEnumError(format!(
                "unknown resample mode '{s}' (expected one of: nearest, bilinear, cubic, cubic_spline, lanczos, average, mode, gauss, rms, min, max, med, q1, q3, sum)"
            ))),
        }
    }
}

/// What a `.jxl` request may become, decided once when the format is parsed or negotiated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JxlIntent {
    /// Explicit lossless `.jxl`: unstyled non-`uint8` data is served as bit-exact scientific JXL.
    Scientific,
    /// `Accept`-negotiated or lossy `quality=`: always 8-bit visual RGB(A).
    Visual,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum OutputFormat {
    Png,
    /// Native `c-codecs` uses lossless WebP for `None` and lossy quality for `Some(q)`.
    /// Pure Rust (`webp-encode` without native C codecs, including WASM) always
    /// writes lossless VP8L and ignores `quality`.
    Webp {
        quality: Option<f32>,
    },
    /// JPEG (lossy quality `1..=100`, default `85`).
    Jpeg {
        quality: u8,
    },
    /// AVIF (AV1 still image; `quality` `1..=100`, default `65`; rav1e `speed` `1..=10`,
    /// default `8`). Encodes only with the `avif-encode` feature.
    Avif {
        quality: u8,
        speed: u8,
    },
    /// JPEG-XL (`image/jxl`; `lossless: true` or near-lossless `quality` `1.0..=100.0`).
    /// Encodes only with the `jxl-encode` feature on non-`wasm32` targets.
    Jxl {
        quality: Option<f32>,
        lossless: bool,
        intent: JxlIntent,
    },
    RawF32,
    /// Raw CHW little-endian `f64` array (`8` bytes/sample), used for unstyled wide-dtype GeoTIFFs.
    RawF64,
    /// NumPy v1.0 `.npy` array (`shape = (C, H, W)`).
    Npy,
    /// Exact wide-dtype NumPy v1.0 `.npy` array rendered via the `f64` data path.
    NpyF64,
    /// Uncompressed RGBA8 (`N * N * 4` bytes), used internally for multi-scene mosaic compositing.
    RawRgba,
}

impl OutputFormat {
    /// JPEG-XL output; lossless requests ask for scientific output, lossy ones stay visual.
    pub const fn jxl(quality: Option<f32>, lossless: bool) -> Self {
        Self::Jxl {
            quality,
            lossless,
            intent: if lossless {
                JxlIntent::Scientific
            } else {
                JxlIntent::Visual
            },
        }
    }

    /// Restrict a JPEG-XL format to visual output (used for `Accept`-negotiated responses).
    #[must_use]
    pub const fn visual_jxl(self) -> Self {
        match self {
            Self::Jxl {
                quality, lossless, ..
            } => Self::Jxl {
                quality,
                lossless,
                intent: JxlIntent::Visual,
            },
            other => other,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Png => "png",
            Self::Webp { .. } => "webp",
            Self::Jpeg { .. } => "jpeg",
            Self::Avif { .. } => "avif",
            Self::Jxl { .. } => "jxl",
            Self::RawF32 => "raw_f32",
            Self::RawF64 => "raw_f64",
            Self::Npy => "npy",
            Self::NpyF64 => "npy_f64",
            Self::RawRgba => "raw_rgba",
        }
    }
}

impl std::fmt::Display for OutputFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for OutputFormat {
    type Err = cogzilla_raster::ParseEnumError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse_with_unknown(s, |formats| {
            format!(
                "unknown output format '{s}' (expected one of: {})",
                formats.join(", ")
            )
        })
    }
}

impl OutputFormat {
    /// Parse a raster format, letting a caller with additional formats customize
    /// the unknown-name message. Disabled encoders retain their feature errors.
    pub fn parse_with_unknown(
        s: &str,
        unknown: impl FnOnce(&[&str]) -> String,
    ) -> Result<Self, cogzilla_raster::ParseEnumError> {
        const WEBP: bool = cfg!(any(
            feature = "webp-encode",
            all(feature = "c-codecs", not(target_arch = "wasm32"))
        ));
        const JPEG: bool = cfg!(any(
            feature = "jpeg-encode",
            all(feature = "mozjpeg", not(target_arch = "wasm32"))
        ));
        const AVIF: bool = cfg!(all(feature = "avif-encode", not(target_arch = "wasm32")));
        const JXL: bool = cfg!(all(feature = "jxl-encode", not(target_arch = "wasm32")));
        match s.trim().to_ascii_lowercase().as_str() {
            "png" => Ok(Self::Png),
            "webp" if !WEBP => Err(cogzilla_raster::ParseEnumError(
                "webp requires the 'webp-encode' feature or native 'c-codecs'".into(),
            )),
            "jpeg" | "jpg" if !JPEG => Err(cogzilla_raster::ParseEnumError(
                "jpeg requires the 'jpeg-encode' feature or native 'mozjpeg'".into(),
            )),
            "avif" if !AVIF => Err(cogzilla_raster::ParseEnumError(
                "avif requires the 'avif-encode' feature on a non-WASM target".into(),
            )),
            "jxl" if !JXL => Err(cogzilla_raster::ParseEnumError(
                "jxl requires the 'jxl-encode' feature on a non-WASM target".into(),
            )),
            "webp" => Ok(Self::Webp {
                quality: Some(82.0),
            }),
            "jpeg" | "jpg" => Ok(Self::Jpeg { quality: 85 }),
            "avif" => Ok(Self::Avif {
                quality: crate::avif::DEFAULT_AVIF_QUALITY,
                speed: crate::avif::DEFAULT_AVIF_SPEED,
            }),
            "jxl" => Ok(Self::jxl(None, true)),
            "raw_f32" => Ok(Self::RawF32),
            "raw_f64" => Ok(Self::RawF64),
            "npy" => Ok(Self::Npy),
            "npy_f64" => Ok(Self::NpyF64),
            "raw_rgba" => Ok(Self::RawRgba),
            _ => {
                let mut formats = vec!["png"];
                for (enabled, name) in
                    [(WEBP, "webp"), (JPEG, "jpeg"), (AVIF, "avif"), (JXL, "jxl")]
                {
                    if enabled {
                        formats.push(name);
                    }
                }
                formats.extend(["raw_f32", "raw_f64", "npy", "npy_f64", "raw_rgba"]);
                Err(cogzilla_raster::ParseEnumError(unknown(&formats)))
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SingleBandStyle {
    pub rescale_min: f32,
    pub rescale_max: f32,
    pub colormap: ColormapName,
    pub resample: ResampleMode,
    pub format: OutputFormat,
}

impl Default for SingleBandStyle {
    /// Returns the default single-band style: `0.0..=255.0` rescale,
    /// [`ColormapName::Grayscale`], [`ResampleMode::Bilinear`], and [`OutputFormat::Png`].
    fn default() -> Self {
        Self {
            rescale_min: 0.0,
            rescale_max: 255.0,
            colormap: ColormapName::Grayscale,
            resample: ResampleMode::Bilinear,
            format: OutputFormat::Png,
        }
    }
}

impl SingleBandStyle {
    /// Set the linear rescale range `[min, max]` mapped onto `[0, 255]` before colormapping.
    ///
    /// Reversed ranges (`min > max`) are supported and invert the output ramp; values outside
    /// `[min, max]` are clamped to `0` or `255`.
    #[inline]
    pub const fn rescale(mut self, min: f32, max: f32) -> Self {
        self.rescale_min = min;
        self.rescale_max = max;
        self
    }

    /// Set the colormap applied after rescaling.
    ///
    /// With [`OutputFormat::Png`], [`ColormapName::Grayscale`] encodes as compact 8-bit
    /// greyscale (`L` when opaque, `LA` when nodata is present), while named/catalog
    /// colormaps encode as 8-bit indexed palette PNGs.
    #[inline]
    pub const fn colormap(mut self, colormap: ColormapName) -> Self {
        self.colormap = colormap;
        self
    }

    /// Set the resampling kernel used when warping or resizing source data.
    #[inline]
    pub const fn resample(mut self, resample: ResampleMode) -> Self {
        self.resample = resample;
        self
    }

    /// Set the output image or raw array encoding format.
    ///
    /// [`OutputFormat::Png`] is lossless and preserves nodata transparency (writing compact
    /// opaque grey/indexed PNGs when no nodata pixels are present).
    #[inline]
    pub const fn format(mut self, format: OutputFormat) -> Self {
        self.format = format;
        self
    }
}

#[derive(Debug, Clone, Copy)]
pub struct RgbStyle {
    pub rescale_min: [f32; 3],
    pub rescale_max: [f32; 3],
    pub resample: ResampleMode,
    pub format: OutputFormat,
}

impl Default for RgbStyle {
    /// Returns the default RGB style: `[0.0; 3]..=[255.0; 3]` rescale,
    /// [`ResampleMode::Bilinear`], and [`OutputFormat::Png`].
    fn default() -> Self {
        Self {
            rescale_min: [0.0; 3],
            rescale_max: [255.0; 3],
            resample: ResampleMode::Bilinear,
            format: OutputFormat::Png,
        }
    }
}

impl RgbStyle {
    fn ramps(&self) -> [cogzilla_raster::RescaleSpec; 3] {
        cogzilla_raster::RescaleSpec::rgb(self.rescale_min, self.rescale_max)
    }

    /// Set a uniform linear rescale range `[min, max]` mapped onto `[0, 255]` on all three RGB
    /// channels.
    ///
    /// Reversed ranges (`min > max`) are supported and invert the output ramp; values outside
    /// `[min, max]` are clamped to `0` or `255`. Use [`Self::rescale_channels`] for independent
    /// per-channel bounds.
    #[inline]
    pub const fn rescale(mut self, min: f32, max: f32) -> Self {
        self.rescale_min = [min; 3];
        self.rescale_max = [max; 3];
        self
    }

    /// Set independent per-channel `[R, G, B]` linear rescale ranges mapped onto `[0, 255]`.
    #[inline]
    pub const fn rescale_channels(mut self, min: [f32; 3], max: [f32; 3]) -> Self {
        self.rescale_min = min;
        self.rescale_max = max;
        self
    }

    /// Set the resampling kernel used when warping or resizing source data.
    #[inline]
    pub const fn resample(mut self, resample: ResampleMode) -> Self {
        self.resample = resample;
        self
    }

    /// Set the output image or raw array encoding format.
    ///
    /// [`OutputFormat::Png`] is lossless and preserves nodata transparency (writing 24-bit RGB
    /// when all pixels are opaque and 32-bit RGBA when any pixel is nodata).
    #[inline]
    pub const fn format(mut self, format: OutputFormat) -> Self {
        self.format = format;
        self
    }
}

#[derive(Default)]
struct KernelScratch {
    img_buf: Vec<u8>,
    row_buf: Vec<u8>,
    f32_row: Vec<f32>,
    dem_elev: Vec<f32>,
    expr_halo_planes: Vec<f32>,
    expr_out_plane: Vec<f32>,
    sat: speckle::MomentTables,
    diag_sw: speckle::MomentTables,
    diag_nw: speckle::MomentTables,
}

/// Maximum retained byte capacity for thread-local tile image buffers (`512×512` RGBA PNG
/// filtered = `1,049,088 B`). Keeps `256×256` and `512×512` tiles 100% zero-allocation while
/// immediately releasing oversized `@4x` (`1024×1024`, 4 MiB) buffers so worker threads do not
/// retain multi-megabyte high-watermark RSS indefinitely.
pub(super) const MAX_TLS_IMG_BYTES: usize = 512 * (1 + 512 * 4);

/// Maximum retained `f32` element capacity for thread-local single-plane scratch (`512×512` = 1 MiB).
pub(super) const MAX_TLS_F32_ELEMS: usize = 512 * 512;

/// Release oversized thread-local `Vec` backing storage when its capacity exceeds `max_elems`.
#[inline]
pub(super) fn trim_tls_vec<T>(v: &mut Vec<T>, max_elems: usize) {
    if v.capacity() > max_elems {
        *v = Vec::new();
    }
}

impl KernelScratch {
    #[inline]
    fn trim_oversized(&mut self) {
        trim_tls_vec(&mut self.img_buf, MAX_TLS_IMG_BYTES);
        trim_tls_vec(&mut self.row_buf, 512 * 4);
        trim_tls_vec(&mut self.f32_row, 512);
        trim_tls_vec(&mut self.dem_elev, MAX_TLS_F32_ELEMS);
        trim_tls_vec(&mut self.expr_halo_planes, MAX_TLS_F32_ELEMS);
        trim_tls_vec(&mut self.expr_out_plane, MAX_TLS_F32_ELEMS);
        self.sat.trim_oversized();
        self.diag_sw.trim_oversized();
        self.diag_nw.trim_oversized();
    }
}

struct KernelScratchCell(RefCell<KernelScratch>);

struct KernelScratchGuard<'a>(std::cell::RefMut<'a, KernelScratch>);

impl std::ops::Deref for KernelScratchGuard<'_> {
    type Target = KernelScratch;
    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for KernelScratchGuard<'_> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl Drop for KernelScratchGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.trim_oversized();
    }
}

impl KernelScratchCell {
    #[inline]
    fn borrow_mut(&self) -> KernelScratchGuard<'_> {
        KernelScratchGuard(self.0.borrow_mut())
    }

    #[inline]
    fn try_borrow_mut(&self) -> Result<KernelScratchGuard<'_>, std::cell::BorrowMutError> {
        self.0.try_borrow_mut().map(KernelScratchGuard)
    }
}

thread_local! {
    static SCRATCH: KernelScratchCell = KernelScratchCell(RefCell::new(KernelScratch::default()));
}

// ============================================================================
// SIMD Fast-Path Row Bilinear Samplers (Separable1D + Clean + Single-Block)
// ============================================================================

/// Compute an entire output row of `N` bilinearly resampled `f32` values directly from a single
/// Portable SIMD bilinear row sampler for flat single-block `Separable1D + CleanFastPath`
/// (hoisting `row0_ptr`, `row1_ptr`, and `fy`) across NEON, AVX2+FMA, and WASM `simd128`.
// SAFETY: Caller checks target SIMD (+AVX2/FMA on x86_64) and guarantees `row0_ptr`/`row1_ptr`
// have `>= max_x + 2` elements and `out_row.len() >= N`.
#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
#[cfg_attr(not(target_arch = "x86_64"), inline(always))]
unsafe fn bilinear_row_flat_simd<const N: usize>(
    u_coords: &[f32; N],
    base_col: i32,
    row0_ptr: *const f32,
    row1_ptr: *const f32,
    max_x: i32,
    fy: f32,
    out_row: &mut [f32],
) {
    use crate::simd_f32::ops;
    // SAFETY: The caller checked SIMD support. Splat only uses registers.
    let (v_fy, v_base) = unsafe { (ops::splat(fy), ops::splat(base_col as f32)) };
    let mut px = 0usize;

    while px + ops::LANES <= N {
        // SAFETY: px leaves a full vector in both arrays. Clamped indices leave a right neighbor in both rows.
        unsafe {
            let u = ops::sub(ops::load(u_coords.as_ptr().add(px)), v_base);
            let (idxs, fx) = ops::floor_clamp_indices(u, max_x);
            let (v00, v10) = ops::gather_f32_pairs(row0_ptr, &idxs);
            let (v01, v11) = ops::gather_f32_pairs(row1_ptr, &idxs);
            let top = ops::fma(ops::sub(v10, v00), fx, v00);
            let bot = ops::fma(ops::sub(v11, v01), fx, v01);
            let res = ops::fma(ops::sub(bot, top), v_fy, top);
            ops::store(out_row.as_mut_ptr().add(px), res);
        }
        px += ops::LANES;
    }
    let bc_f = base_col as f32;
    while px < N {
        let (x0_raw, fx) = fast_floor_i32(u_coords[px] - bc_f);
        let c = x0_raw.clamp(0, max_x) as usize;
        // SAFETY: c <= max_x and the caller supplies at least max_x + 2 elements per row.
        unsafe {
            let v00 = *row0_ptr.add(c);
            let v10 = *row0_ptr.add(c + 1);
            let v01 = *row1_ptr.add(c);
            let v11 = *row1_ptr.add(c + 1);
            let top = v00 + (v10 - v00) * fx;
            let bot = v01 + (v11 - v01) * fx;
            *out_row.get_unchecked_mut(px) = top + (bot - top) * fy;
        }
        px += 1;
    }
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn bilinear_row_flat_dispatch<const N: usize>(
    u_coords: &[f32; N],
    base_col: i32,
    row0: &[f32],
    row1: &[f32],
    fy: f32,
    out_row: &mut [f32],
) {
    let row_len = row0.len().min(row1.len());
    if row_len < 2 || out_row.len() < N {
        return;
    }
    #[cfg(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    {
        #[cfg(target_arch = "x86_64")]
        let use_simd =
            std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let use_simd = true;
        if use_simd {
            let max_x = i32::try_from(row_len - 2).unwrap_or(i32::MAX);
            // SAFETY: SIMD availability verified above; `row0`/`row1` have `>= max_x + 2` elements
            // and `out_row.len() >= N`.
            unsafe {
                bilinear_row_flat_simd::<N>(
                    u_coords,
                    base_col,
                    row0.as_ptr(),
                    row1.as_ptr(),
                    max_x,
                    fy,
                    out_row,
                );
            }
            #[cfg(not(any(
                target_arch = "aarch64",
                all(target_arch = "wasm32", target_feature = "simd128")
            )))]
            return;
        }
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        let bc = base_col as f32;
        let max_x = row0.len().min(row1.len()).saturating_sub(2);
        for px in 0..N {
            let u = u_coords[px] - bc;
            let x0_f = u.floor();
            let fx = u - x0_f;
            let x0 = (x0_f.max(0.0) as usize).min(max_x);
            // SAFETY: Both rows have at least two samples and x0 <= row_len - 2.
            let [v00, v10, v01, v11] = unsafe {
                [
                    *row0.get_unchecked(x0),
                    *row0.get_unchecked(x0 + 1),
                    *row1.get_unchecked(x0),
                    *row1.get_unchecked(x0 + 1),
                ]
            };
            let top = v00 + (v10 - v00) * fx;
            let bot = v01 + (v11 - v01) * fx;
            out_row[px] = top + (bot - top) * fy;
        }
    }
}

/// Portable SIMD bilinear row sampler for single-block `U16`/`U8` (`Separable1D + CleanFastPath`)
/// across NEON, AVX2+FMA, and WASM `simd128`.
// SAFETY: Caller checks target SIMD (+AVX2/FMA on x86_64) and guarantees `row0_ptr`/`row1_ptr`
// have `>= max_x + 2` elements and `out_row.len() >= N`.
#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[allow(clippy::too_many_arguments)]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
#[cfg_attr(not(target_arch = "x86_64"), inline)]
unsafe fn bilinear_row_typed_simd<T: Copy, F: Fn(T) -> f32, const N: usize>(
    u_coords: &[f32; N],
    base_col: i32,
    row0_ptr: *const T,
    row1_ptr: *const T,
    max_x: i32,
    fy: f32,
    out_row: &mut [f32],
    to_f32: &F,
) {
    use crate::simd_f32::ops;
    // SAFETY: The caller checked SIMD support. Splat only uses registers.
    let (v_fy, v_base) = unsafe { (ops::splat(fy), ops::splat(base_col as f32)) };
    let mut px = 0usize;
    while px + ops::LANES <= N {
        // SAFETY: px leaves a full vector in both arrays. Clamped indices leave a right neighbor in both rows.
        unsafe {
            let u = ops::sub(ops::load(u_coords.as_ptr().add(px)), v_base);
            let (idxs, fx) = ops::floor_clamp_indices(u, max_x);
            let mut a00 = [0.0f32; ops::LANES];
            let mut a10 = [0.0f32; ops::LANES];
            let mut a01 = [0.0f32; ops::LANES];
            let mut a11 = [0.0f32; ops::LANES];
            for k in 0..ops::LANES {
                let c = idxs[k] as usize;
                a00[k] = to_f32(*row0_ptr.add(c));
                a10[k] = to_f32(*row0_ptr.add(c + 1));
                a01[k] = to_f32(*row1_ptr.add(c));
                a11[k] = to_f32(*row1_ptr.add(c + 1));
            }
            let v00 = ops::load(a00.as_ptr());
            let v10 = ops::load(a10.as_ptr());
            let v01 = ops::load(a01.as_ptr());
            let v11 = ops::load(a11.as_ptr());
            let top = ops::fma(ops::sub(v10, v00), fx, v00);
            let bot = ops::fma(ops::sub(v11, v01), fx, v01);
            let res = ops::fma(ops::sub(bot, top), v_fy, top);
            ops::store(out_row.as_mut_ptr().add(px), res);
        }
        px += ops::LANES;
    }
    let bc_f = base_col as f32;
    while px < N {
        let (x0_raw, fx) = fast_floor_i32(u_coords[px] - bc_f);
        let c = x0_raw.clamp(0, max_x) as usize;
        // SAFETY: c <= max_x and the caller supplies at least max_x + 2 elements per row.
        unsafe {
            let v00 = to_f32(*row0_ptr.add(c));
            let v10 = to_f32(*row0_ptr.add(c + 1));
            let v01 = to_f32(*row1_ptr.add(c));
            let v11 = to_f32(*row1_ptr.add(c + 1));
            let top = v00 + (v10 - v00) * fx;
            let bot = v01 + (v11 - v01) * fx;
            *out_row.get_unchecked_mut(px) = top + (bot - top) * fy;
        }
        px += 1;
    }
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn bilinear_row_typed_dispatch<T: Copy, F: Fn(T) -> f32, const N: usize>(
    u_coords: &[f32; N],
    base_col: i32,
    row0: &[T],
    row1: &[T],
    fy: f32,
    out_row: &mut [f32],
    to_f32: F,
) {
    let row_len = row0.len().min(row1.len());
    if row_len < 2 || out_row.len() < N {
        return;
    }
    #[cfg(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    {
        #[cfg(target_arch = "x86_64")]
        let use_simd =
            std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let use_simd = true;
        if use_simd {
            let max_x = i32::try_from(row_len - 2).unwrap_or(i32::MAX);
            // SAFETY: SIMD availability verified above; `row0`/`row1` have `>= max_x + 2` elements
            // and `out_row.len() >= N`.
            unsafe {
                bilinear_row_typed_simd::<T, F, N>(
                    u_coords,
                    base_col,
                    row0.as_ptr(),
                    row1.as_ptr(),
                    max_x,
                    fy,
                    out_row,
                    &to_f32,
                );
            }
            #[cfg(not(any(
                target_arch = "aarch64",
                all(target_arch = "wasm32", target_feature = "simd128")
            )))]
            return;
        }
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        let bc = base_col as f32;
        let max_x_u = row_len.saturating_sub(2);
        for px in 0..N {
            let (x0_raw, fx) = fast_floor_i32(u_coords[px] - bc);
            let x0 = (x0_raw.max(0) as usize).min(max_x_u);
            // SAFETY: Both rows have at least two samples and x0 <= row_len - 2.
            let [v00, v10, v01, v11] = unsafe {
                [
                    *row0.get_unchecked(x0),
                    *row0.get_unchecked(x0 + 1),
                    *row1.get_unchecked(x0),
                    *row1.get_unchecked(x0 + 1),
                ]
            }
            .map(&to_f32);
            let top = v00 + (v10 - v00) * fx;
            let bot = v01 + (v11 - v01) * fx;
            out_row[px] = top + (bot - top) * fy;
        }
    }
}

/// Unified single-block typed view for clean (`no_nodata`, exact `f32` base, `w/h >= 2`) bands.
#[derive(Clone, Copy)]
enum SingleBlockRef<'a> {
    F32(&'a [f32], i32, i32, usize),
    U16(&'a [u16], i32, i32, usize),
    U8(&'a [u8], i32, i32, usize),
}

impl<'a> SingleBlockRef<'a> {
    #[inline(always)]
    fn from_source(src: &BandSource<'a>) -> Option<Self> {
        if let Some((s, bc, br, st)) = src.single_block_flat() {
            Some(Self::F32(s, bc, br, st))
        } else if let Some((s, bc, br, st)) = src.single_block_u16() {
            Some(Self::U16(s, bc, br, st))
        } else if let Some((s, bc, br, st)) = src.single_block_u8() {
            Some(Self::U8(s, bc, br, st))
        } else {
            None
        }
    }

    #[inline(always)]
    fn base_col(&self) -> i32 {
        match *self {
            Self::F32(_, bc, _, _) | Self::U16(_, bc, _, _) | Self::U8(_, bc, _, _) => bc,
        }
    }

    #[inline(always)]
    fn base_row(&self) -> i32 {
        match *self {
            Self::F32(_, _, br, _) | Self::U16(_, _, br, _) | Self::U8(_, _, br, _) => br,
        }
    }

    #[inline(always)]
    fn row_stride(&self) -> usize {
        match *self {
            Self::F32(_, _, _, st) | Self::U16(_, _, _, st) | Self::U8(_, _, _, st) => st,
        }
    }

    #[inline(always)]
    fn height(&self) -> usize {
        match *self {
            Self::F32(s, _, _, st) => s.len() / st,
            Self::U16(s, _, _, st) => s.len() / st,
            Self::U8(s, _, _, st) => s.len() / st,
        }
    }

    #[inline(always)]
    fn precompute_nearest_x<const N: usize>(&self, u: &[f32; N]) -> [usize; N] {
        let max_x = (self.row_stride() as i32 - 1).max(0);
        let bc = self.base_col();
        let mut x_idx = [0usize; N];
        for px in 0..N {
            x_idx[px] = nearest_block_index(u[px], bc, max_x);
        }
        x_idx
    }

    #[inline(always)]
    fn sample_nearest_row_f32<const N: usize>(&self, x_idx: &[usize; N], vy: f32, out: &mut [f32]) {
        let max_y = (self.height() as i32 - 1).max(0);
        let y0 = nearest_block_index(vy, self.base_row(), max_y);
        match *self {
            Self::F32(s, _, _, st) => {
                let row = &s[y0 * st..];
                for px in 0..N {
                    out[px] = row[x_idx[px]];
                }
            }
            Self::U16(s, _, _, st) => {
                let row = &s[y0 * st..];
                for px in 0..N {
                    out[px] = row[x_idx[px]] as f32;
                }
            }
            Self::U8(s, _, _, st) => {
                let row = &s[y0 * st..];
                for px in 0..N {
                    out[px] = row[x_idx[px]] as f32;
                }
            }
        }
    }

    #[inline(always)]
    fn sample_bilinear_row_f32<const N: usize>(&self, u: &[f32; N], vy: f32, out: &mut [f32]) {
        let max_y = (self.height() as i32 - 2).max(0);
        let (y0_raw, fy) = fast_floor_i32(vy - self.base_row() as f32);
        let y0 = y0_raw.clamp(0, max_y) as usize;
        match *self {
            Self::F32(s, bc, _, st) => {
                let r0 = &s[y0 * st..(y0 + 1) * st];
                let r1 = &s[(y0 + 1) * st..(y0 + 2) * st];
                bilinear_row_flat_dispatch::<N>(u, bc, r0, r1, fy, out);
            }
            Self::U16(s, bc, _, st) => {
                let r0 = &s[y0 * st..(y0 + 1) * st];
                let r1 = &s[(y0 + 1) * st..(y0 + 2) * st];
                bilinear_row_typed_dispatch::<u16, _, N>(u, bc, r0, r1, fy, out, |v| v as f32);
            }
            Self::U8(s, bc, _, st) => {
                let r0 = &s[y0 * st..(y0 + 1) * st];
                let r1 = &s[(y0 + 1) * st..(y0 + 2) * st];
                bilinear_row_typed_dispatch::<u8, _, N>(u, bc, r0, r1, fy, out, |v| v as f32);
            }
        }
    }
}

// ============================================================================
// General Per-Pixel Samplers
// ============================================================================

/// Branchless inline floor returning `(floor_i32, frac)` without calling libm `floorf` on
/// baseline x86-64 SSE2 builds (where `f32::floor` emits a `floorf@PLT` call per pixel).
#[inline(always)]
pub(crate) fn fast_floor_i32(x: f32) -> (i32, f32) {
    #[cfg(any(
        target_arch = "aarch64",
        target_arch = "wasm32",
        target_feature = "sse4.1"
    ))]
    {
        let f = x.floor();
        (f as i32, x - f)
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        target_arch = "wasm32",
        target_feature = "sse4.1"
    )))]
    {
        let i = x as i32;
        let adj = i.saturating_sub((i as f32 > x) as i32);
        (adj, x - (adj as f32))
    }
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
#[cfg_attr(not(target_arch = "wasm32"), inline)]
pub(crate) fn sample_bilinear_outlined<const CLEAN: bool>(
    src: &BandSource<'_>,
    u: f32,
    v: f32,
) -> f32 {
    sample_bilinear::<CLEAN>(src, u, v)
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn sample_bilinear<const CLEAN: bool>(src: &BandSource<'_>, u: f32, v: f32) -> f32 {
    if CLEAN
        || (src.scale_offset().is_some() && src.clean_interpolation() && src.contains_sample(u, v))
    {
        let ((x, fx), (y, fy)) = if CLEAN {
            src.clean_floor(u, v)
        } else {
            (src.floor_x(u), src.floor_y(v))
        };
        if CLEAN
            || (x >= 0
                && y >= 0
                && x < src.ifd_w().saturating_sub(1)
                && y < src.ifd_h().saturating_sub(1))
        {
            let (a, b, c, d) = src.raw_quad_inbounds(x as u32, y as u32);
            let raw = blend_clean_quad(a, b, c, d, fx, fy);
            if CLEAN || raw.is_finite() {
                return src.scale_interpolated(raw);
            }
        }
    }
    let Some(p) = stencil::BandStencil::for_band(src, u, v) else {
        return f32::NAN;
    };
    if (p.x as u32) < (src.ifd_w().saturating_sub(1).max(0) as u32)
        && (p.y as u32) < (src.ifd_h().saturating_sub(1).max(0) as u32)
        && src.nodata_override().is_none()
        && src.scale_offset().is_none()
    {
        let (a, b, c, d) = src.sample_quad_inbounds(p.x as u32, p.y as u32);
        let quad = [[a, b], [c, d]];
        p.bilinear(|x, y| quad[(y - p.y) as usize][(x - p.x) as usize])
    } else {
        p.bilinear(|x, y| src.sample_checked(x, y))
    }
}

/// Weight endpoints before adding. The wider intermediate avoids a second f32 rounding per axis.
#[inline(always)]
fn blend_clean_quad(a: f32, b: f32, c: f32, d: f32, fx: f32, fy: f32) -> f32 {
    let lerp = |lo: f32, hi: f32, f: f32| {
        let f = f64::from(f);
        (f64::from(lo) * (1.0 - f) + f64::from(hi) * f) as f32
    };
    lerp(lerp(a, b, fx), lerp(c, d, fx), fy)
}

#[inline(always)]
fn nearest_index_impl<T: ResampleFloat>(x: T) -> i32 {
    let (i, frac) = x.floor_and_frac();
    i.saturating_add(i32::from(frac >= T::from_f64(0.5)))
}

/// Nearest source cell for a pixel-center coordinate, with ties going to the higher index.
#[inline(always)]
pub fn nearest_index(x: f32) -> i32 {
    nearest_index_impl(x)
}

pub use cogzilla_raster::nearest_index_f64;

/// Keep fractional native preview centers for interpolation, but preserve the
/// exact nearest cell when narrowing to the shared f32 coordinate grid.
#[inline]
pub fn native_center_f32(px: usize, src: u32, dst: usize) -> f32 {
    let center = ((px as f64 + 0.5) * (src as f64 / dst as f64) - 0.5) as f32;
    let index = cogzilla_raster::native_nearest_index(px, src, dst) as i32;
    match nearest_index(center).cmp(&index) {
        std::cmp::Ordering::Greater => center.next_down(),
        std::cmp::Ordering::Less => center.next_up(),
        std::cmp::Ordering::Equal => center,
    }
}

#[inline(always)]
fn nearest_block_index(x: f32, origin: i32, max: i32) -> usize {
    nearest_index(x).saturating_sub(origin).clamp(0, max.max(0)) as usize
}

#[inline(always)]
fn sample_nearest<const CLEAN: bool>(src: &BandSource<'_>, u: f32, v: f32) -> f32 {
    if CLEAN {
        let (x, y) = src.clean_nearest(u, v);
        src.sample_inbounds(x, y)
    } else if u.is_finite() && v.is_finite() {
        src.sample_checked(src.nearest_x(u), src.nearest_y(v))
    } else {
        f32::NAN
    }
}

/// Branchless Keys/Catmull-Rom bicubic weights (`a = -0.5`, matching GDAL `GRA_Cubic`)
/// for fractional offset `t in [0.0, 1.0]`.
#[inline(always)]
fn cubic_weights<T: ResampleFloat>(t: T) -> [T; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    [
        (T::from_f64(-0.5) * t3) + t2 - (T::from_f64(0.5) * t),
        (T::from_f64(1.5) * t3) - (T::from_f64(2.5) * t2) + T::from_f64(1.0),
        (T::from_f64(-1.5) * t3) + (T::from_f64(2.0) * t2) + (T::from_f64(0.5) * t),
        (T::from_f64(0.5) * t3) - (T::from_f64(0.5) * t2),
    ]
}

/// Weighted sum of the 4x4 samples whose rows start `stride` apart from `base_ptr`.
///
/// # Safety
///
/// Four samples must be readable at each of the four rows.
#[inline(always)]
unsafe fn blend_4x4_f32(base_ptr: *const f32, stride: usize, wx: &[f32; 4], wy: &[f32; 4]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: The caller guarantees four readable samples per row, and wx has four weights.
    unsafe {
        use std::arch::aarch64::*;
        let vwx = vld1q_f32(wx.as_ptr());
        let r0 = vld1q_f32(base_ptr);
        let r1 = vld1q_f32(base_ptr.add(stride));
        let r2 = vld1q_f32(base_ptr.add(stride * 2));
        let r3 = vld1q_f32(base_ptr.add(stride * 3));
        // Vertical blend of the 4 rows first: acc = r0*wy[0] + r1*wy[1] + r2*wy[2] + r3*wy[3]
        let mut col = vmulq_n_f32(r0, wy[0]);
        col = vfmaq_n_f32(col, r1, wy[1]);
        col = vfmaq_n_f32(col, r2, wy[2]);
        col = vfmaq_n_f32(col, r3, wy[3]);
        vaddvq_f32(vmulq_f32(col, vwx))
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: The caller guarantees four readable samples per row, and wx has four weights.
    unsafe {
        use std::arch::x86_64::*;
        let vwx = _mm_loadu_ps(wx.as_ptr());
        let r0 = _mm_loadu_ps(base_ptr);
        let r1 = _mm_loadu_ps(base_ptr.add(stride));
        let r2 = _mm_loadu_ps(base_ptr.add(stride * 2));
        let r3 = _mm_loadu_ps(base_ptr.add(stride * 3));
        let col = _mm_add_ps(
            _mm_add_ps(
                _mm_mul_ps(r0, _mm_set1_ps(wy[0])),
                _mm_mul_ps(r1, _mm_set1_ps(wy[1])),
            ),
            _mm_add_ps(
                _mm_mul_ps(r2, _mm_set1_ps(wy[2])),
                _mm_mul_ps(r3, _mm_set1_ps(wy[3])),
            ),
        );
        let prod = _mm_mul_ps(col, vwx);
        let shuf = _mm_movehl_ps(prod, prod);
        let sums = _mm_add_ps(prod, shuf);
        let shuf2 = _mm_shuffle_ps::<1>(sums, sums);
        _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    // SAFETY: The caller guarantees four readable samples per row, and wx has four weights.
    unsafe {
        use core::arch::wasm32::*;
        let vwx = v128_load(wx.as_ptr() as *const v128);
        let r0 = v128_load(base_ptr as *const v128);
        let r1 = v128_load(base_ptr.add(stride) as *const v128);
        let r2 = v128_load(base_ptr.add(stride * 2) as *const v128);
        let r3 = v128_load(base_ptr.add(stride * 3) as *const v128);
        let col = f32x4_add(
            f32x4_add(
                f32x4_mul(r0, f32x4_splat(wy[0])),
                f32x4_mul(r1, f32x4_splat(wy[1])),
            ),
            f32x4_add(
                f32x4_mul(r2, f32x4_splat(wy[2])),
                f32x4_mul(r3, f32x4_splat(wy[3])),
            ),
        );
        let prod = f32x4_mul(col, vwx);
        let s1 = f32x4_add(prod, u32x4_shuffle::<2, 3, 0, 1>(prod, prod));
        let s2 = f32x4_add(s1, u32x4_shuffle::<1, 0, 3, 2>(s1, s1));
        f32x4_extract_lane::<0>(s2)
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    // SAFETY: The caller guarantees four readable samples per row, and wx has four weights.
    unsafe {
        let mut acc = 0.0f32;
        for j in 0..4 {
            let rp = base_ptr.add(j * stride);
            let row = *rp * wx[0] + *rp.add(1) * wx[1] + *rp.add(2) * wx[2] + *rp.add(3) * wx[3];
            acc += row * wy[j];
        }
        acc
    }
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
pub fn sample_cubic(src: &BandSource<'_>, u: f32, v: f32) -> f32 {
    let Some(p) = stencil::BandStencil::for_band(src, u, v) else {
        return f32::NAN;
    };

    // Fast SIMD path: all 16 samples lie strictly inside one clean f32 block.
    if let Some((base_ptr, stride)) = src.interior_4x4_f32(p.x, p.y) {
        let (wx, wy) = p.cubic_weights();
        // SAFETY: interior_4x4_f32 guarantees four rows of four readable samples.
        let value = unsafe { blend_4x4_f32(base_ptr, stride, &wx, &wy) };
        // An infinite tap of zero weight makes a NaN here. The checked sampler skips such taps.
        if src.all_finite() || value.is_finite() {
            return src.scale_interpolated(value);
        }
    }

    sample_cubic_checked(src, p)
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
#[cfg_attr(not(target_arch = "wasm32"), inline)]
fn sample_cubic_checked(src: &BandSource<'_>, p: stencil::BandStencil) -> f32 {
    p.cubic(|x, y| src.sample_checked(x, y))
}

#[inline(always)]
fn cubic_spline_weights(t: f32) -> [f32; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    let omt = 1.0 - t;
    [
        (omt * omt * omt) * (1.0 / 6.0),
        (3.0 * t3 - 6.0 * t2 + 4.0) * (1.0 / 6.0),
        (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) * (1.0 / 6.0),
        t3 * (1.0 / 6.0),
    ]
}

#[inline(always)]
fn lanczos3_weight(x: f32) -> f32 {
    lanczos3_lut(x.abs())
}

/// General sampler supporting all 15 GDAL/TiTiler resampling methods at 1:1 source scale.
#[inline]
pub fn sample_general(src: &BandSource<'_>, u: f32, v: f32, mode: ResampleMode) -> f32 {
    sample_general_scaled(src, u, v, 1.0, 1.0, mode)
}

/// General sampler supporting all 15 GDAL/TiTiler resampling methods with an explicit
/// destination-to-source pixel footprint `(scale_x, scale_y)` in source pixel units.
///
/// For footprint-based modes (`Average`, `Mode`, `Rms`, `Min`, `Max`, `Med`, `Q1`, `Q3`, `Sum`),
/// integrates over the exact source-pixel box `[u + 0.5 - 0.5*scale_x, u + 0.5 + 0.5*scale_x] x
/// [v + 0.5 - 0.5*scale_y, v + 0.5 + 0.5*scale_y]`:
/// - At 1:1 scale (`scale_x == 1, scale_y == 1`), reads the exact single source pixel (0 blur).
/// - At exact integer factors (2x, 4x, 8x, ...), computes the exact block mean / mode / stat.
/// - At non-integer factors, average, sum, RMS and mode use overlap area. Min, max and
///   the GDAL order statistics (Q1, Med, Q3) count each valid overlapping cell once.
///
/// `Bilinear`, `Cubic`, `CubicSpline` and `Lanczos` widen their kernel like GDAL when the footprint
/// shrinks the image (see [`sample_kernel_widened`]).
#[inline]
pub fn sample_general_scaled(
    src: &BandSource<'_>,
    u: f32,
    v: f32,
    scale_x: f32,
    scale_y: f32,
    mode: ResampleMode,
) -> f32 {
    if kernel_widens(mode, scale_x, scale_y) {
        return sample_kernel_widened(src, u, v, scale_x, scale_y, mode);
    }
    sample_general_unwidened(src, u, v, scale_x, scale_y, mode)
}

/// [`sample_general_scaled`] for callers that already sent widened convolution kernels to
/// [`sample_kernel_widened`]: fixed-size kernels (1:1 and upsampling) and footprint modes.
#[inline(never)]
pub fn sample_general_unwidened(
    src: &BandSource<'_>,
    u: f32,
    v: f32,
    scale_x: f32,
    scale_y: f32,
    mode: ResampleMode,
) -> f32 {
    sample_general_unwidened_impl::<f32>(src, u, v, scale_x as f64, scale_y as f64, mode)
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn sample_general_unwidened_impl<T: ResampleFloat>(
    src: &BandSource<'_>,
    u: T,
    v: T,
    scale_x: f64,
    scale_y: f64,
    mode: ResampleMode,
) -> T {
    if !u.to_f64().is_finite() || !v.to_f64().is_finite() {
        return T::NAN;
    }
    if mode.is_footprint() {
        return sample_footprint_exact_impl::<T>(
            src,
            support::horizontal_footprint(src, u.to_f64() + f64::from(T::origin(src).col), scale_x),
            support::footprint_axis(
                v.to_f64() + f64::from(T::origin(src).row),
                scale_y,
                src.ifd_h(),
            ),
            mode,
        );
    }
    if !T::contains_sample(src, u, v) {
        return T::NAN;
    }
    let half = T::from_f64(0.5);
    match mode {
        ResampleMode::Nearest => T::sample_nearest_point(src, u, v),
        ResampleMode::Bilinear => T::sample_bilinear_point(src, u, v),
        ResampleMode::Cubic => T::sample_cubic_point(src, u, v),
        ResampleMode::CubicSpline => {
            let (x0, fx) = u.floor_and_frac();
            let (y0, fy) = v.floor_and_frac();
            let x0 = x0.saturating_add(T::origin(src).col);
            let y0 = y0.saturating_add(T::origin(src).row);
            let wx = T::cubic_spline_weights(fx);
            let wy = T::cubic_spline_weights(fy);
            let w_lim = src.ifd_w();
            let h_lim = src.ifd_h();
            let mut sum = T::ZERO;
            let mut wsum = T::ZERO;
            let mut wtot = T::ZERO;
            for j in 0..4 {
                let ry = y0.saturating_add(j as i32 - 1);
                let wyj = wy[j];
                if ry < 0 || ry >= h_lim {
                    continue;
                }
                for i in 0..4 {
                    let rx = x0.saturating_add(i as i32 - 1);
                    if !src.periodic_x() && (rx < 0 || rx >= w_lim) {
                        continue;
                    }
                    let w = wx[i] * wyj;
                    if w == T::ZERO {
                        continue;
                    }
                    wtot += w;
                    let s = T::sample_checked(src, rx, ry);
                    if !s.is_nan() {
                        sum += s * w;
                        wsum += w;
                    }
                }
            }
            if wsum >= half * wtot && wsum > T::POINT_WEIGHT_EPS {
                sum / wsum
            } else {
                T::NAN
            }
        }
        ResampleMode::Lanczos => {
            let (x0, fx) = u.floor_and_frac();
            let (y0, fy) = v.floor_and_frac();
            let x0 = x0.saturating_add(T::origin(src).col);
            let y0 = y0.saturating_add(T::origin(src).row);
            let (one, two, three) = (T::from_f64(1.0), T::from_f64(2.0), T::from_f64(3.0));
            let wx = [
                T::lanczos3_weight(-two - fx),
                T::lanczos3_weight(-one - fx),
                T::lanczos3_weight(-fx),
                T::lanczos3_weight(one - fx),
                T::lanczos3_weight(two - fx),
                T::lanczos3_weight(three - fx),
            ];
            let wy = [
                T::lanczos3_weight(-two - fy),
                T::lanczos3_weight(-one - fy),
                T::lanczos3_weight(-fy),
                T::lanczos3_weight(one - fy),
                T::lanczos3_weight(two - fy),
                T::lanczos3_weight(three - fy),
            ];
            if let Some(fast) = T::lanczos_fast_block(src, x0, y0, &wx, &wy) {
                return fast;
            }
            let mut sum = T::ZERO;
            let mut wsum = T::ZERO;
            for j in 0..6 {
                let ry = y0.saturating_add(j as i32 - 2);
                let wyj = wy[j];
                for i in 0..6 {
                    let w = wx[i] * wyj;
                    if w == T::ZERO {
                        continue;
                    }
                    let s = T::sample_checked(src, x0.saturating_add(i as i32 - 2), ry);
                    if !s.is_nan() {
                        sum += s * w;
                        wsum += w;
                    }
                }
            }
            // The six weights of an axis sum to slightly less or more than 1 (#3279).
            let sum6 = |w: &[T; 6]| w.iter().fold(T::ZERO, |acc, &w| acc + w);
            if wsum >= T::MIN_SIGNED_SHARE * (sum6(&wx) * sum6(&wy)) {
                sum / wsum
            } else {
                T::sample_bilinear_point(src, u, v)
            }
        }
        ResampleMode::Gauss => {
            let w_lim = src.ifd_w();
            let h_lim = src.ifd_h();
            let abs_x = u.to_f64() + f64::from(T::origin(src).col);
            let cx = abs_x.round() as i32;
            let abs_y = v.to_f64() + f64::from(T::origin(src).row);
            let cy = abs_y.round() as i32;
            let mut sum = T::ZERO;
            let mut wsum = T::ZERO;
            let mut wtot = T::ZERO;
            for dy in -1..=1 {
                let ry = cy.saturating_add(dy);
                if ry < 0 || ry >= h_lim {
                    continue;
                }
                let ydiff = T::from_f64(f64::from(ry) - abs_y);
                for dx in -1..=1 {
                    let rx = cx.saturating_add(dx);
                    if !src.periodic_x() && (rx < 0 || rx >= w_lim) {
                        continue;
                    }
                    let xdiff = T::from_f64(f64::from(rx) - abs_x);
                    let w = (T::GAUSS_NEG_COEFF * (xdiff * xdiff + ydiff * ydiff)).exp();
                    wtot += w;
                    let s = T::sample_checked(src, rx, ry);
                    if !s.is_nan() {
                        sum += s * w;
                        wsum += w;
                    }
                }
            }
            if wsum >= half * wtot && wsum > T::POINT_WEIGHT_EPS {
                sum / wsum
            } else {
                T::NAN
            }
        }
        ResampleMode::Average
        | ResampleMode::Mode
        | ResampleMode::Rms
        | ResampleMode::Min
        | ResampleMode::Max
        | ResampleMode::Med
        | ResampleMode::Q1
        | ResampleMode::Q3
        | ResampleMode::Sum => unreachable!("handled by footprint branch above"),
    }
}

mod sealed {
    pub(super) trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
}

/// Sealed float trait (`f32` / `f64`) for monomorphized point, footprint, and widened resampling.
trait ResampleFloat:
    sealed::Sealed
    + Copy
    + PartialOrd
    + Add<Output = Self>
    + AddAssign
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    type Bits: Copy + Eq;
    const ZERO: Self;
    const ZERO_BITS: Self::Bits;
    const NAN: Self;
    const INFINITY: Self;
    const NEG_INFINITY: Self;
    const GAUSS_NEG_COEFF: Self;
    const POINT_WEIGHT_EPS: Self;
    /// Rounding allowance on a valid-weight share at the half-weight boundary.
    const SHARE_TOL: Self;
    /// Least share of the full kernel weight that must be valid for kernels with negative lobes.
    const MIN_SIGNED_SHARE: Self;

    fn origin(src: &BandSource<'_>) -> cogzilla_proj::PlanOrigin;
    fn sample_checked(src: &BandSource<'_>, ix: i32, iy: i32) -> Self;
    fn contains_sample(src: &BandSource<'_>, u: Self, v: Self) -> bool;
    fn is_nan(self) -> bool;
    fn abs(self) -> Self;
    fn exp(self) -> Self;
    fn to_f64(self) -> f64;
    fn from_f64(v: f64) -> Self;
    fn floor_and_frac(self) -> (i32, Self);
    fn normalize_zero_bits(self) -> (Self::Bits, Self);
    fn sort_unstable_total_cmp(samples: &mut [Self]);

    fn sample_nearest_point(src: &BandSource<'_>, u: Self, v: Self) -> Self;
    fn sample_bilinear_point(src: &BandSource<'_>, u: Self, v: Self) -> Self;
    fn sample_cubic_point(src: &BandSource<'_>, u: Self, v: Self) -> Self;
    fn cubic_spline_weights(t: Self) -> [Self; 4];
    fn lanczos3_weight(x: Self) -> Self;
    fn lanczos_fast_block(
        src: &BandSource<'_>,
        x0: i32,
        y0: i32,
        wx: &[Self; 6],
        wy: &[Self; 6],
    ) -> Option<Self>;
}

impl ResampleFloat for f32 {
    fn origin(src: &BandSource<'_>) -> cogzilla_proj::PlanOrigin {
        src.origin()
    }
    type Bits = u32;
    const ZERO: Self = 0.0;
    const ZERO_BITS: Self::Bits = 0;
    const NAN: Self = f32::NAN;
    const INFINITY: Self = f32::INFINITY;
    const NEG_INFINITY: Self = f32::NEG_INFINITY;
    const GAUSS_NEG_COEFF: Self = -0.888_888_9;
    const POINT_WEIGHT_EPS: Self = 1e-6;
    // Allows for f32 summation order and LUT vs analytic weights. Same as `common_math.wgsl`.
    const SHARE_TOL: Self = 1e-6;
    const MIN_SIGNED_SHARE: Self = 0.5 - Self::SHARE_TOL;

    #[inline(always)]
    fn sample_checked(src: &BandSource<'_>, ix: i32, iy: i32) -> Self {
        src.sample_checked(ix, iy)
    }
    #[inline(always)]
    fn contains_sample(src: &BandSource<'_>, u: Self, v: Self) -> bool {
        src.contains_sample(u, v)
    }
    #[inline(always)]
    fn is_nan(self) -> bool {
        self.is_nan()
    }
    #[inline(always)]
    fn abs(self) -> Self {
        self.abs()
    }
    #[inline(always)]
    fn exp(self) -> Self {
        self.exp()
    }
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self as f64
    }
    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v as f32
    }
    #[inline(always)]
    fn floor_and_frac(self) -> (i32, Self) {
        fast_floor_i32(self)
    }
    #[inline(always)]
    fn normalize_zero_bits(self) -> (u32, Self) {
        let n = if self == 0.0 { 0.0f32 } else { self };
        (n.to_bits(), n)
    }
    #[inline(always)]
    fn sort_unstable_total_cmp(samples: &mut [Self]) {
        samples.sort_unstable_by(f32::total_cmp);
    }
    #[inline(always)]
    fn sample_nearest_point(src: &BandSource<'_>, u: Self, v: Self) -> Self {
        sample_nearest::<false>(src, u, v)
    }
    #[inline(always)]
    fn sample_bilinear_point(src: &BandSource<'_>, u: Self, v: Self) -> Self {
        sample_bilinear_outlined::<false>(src, u, v)
    }
    #[inline(always)]
    fn sample_cubic_point(src: &BandSource<'_>, u: Self, v: Self) -> Self {
        sample_cubic(src, u, v)
    }
    #[inline(always)]
    fn cubic_spline_weights(t: Self) -> [Self; 4] {
        cubic_spline_weights(t)
    }
    #[inline(always)]
    fn lanczos3_weight(x: Self) -> Self {
        lanczos3_weight(x)
    }
    #[inline(always)]
    fn lanczos_fast_block(
        src: &BandSource<'_>,
        x0: i32,
        y0: i32,
        wx: &[Self; 6],
        wy: &[Self; 6],
    ) -> Option<Self> {
        if src.clean_interpolation()
            && let Some((band, base, stride)) = src.rect_in_block(x0 - 2, y0 - 2, 6, 6)
            && let Some(sl) = band.data.as_f32_slice()
        {
            let mut col = [0.0f32; 6];
            for j in 0..6 {
                let off = base + j * stride;
                let row = &sl[off..off + 6];
                let wyj = wy[j];
                for i in 0..6 {
                    col[i] += row[i] * wyj;
                }
            }
            let mut sum = 0.0f32;
            let mut wxs = 0.0f32;
            for i in 0..6 {
                sum += col[i] * wx[i];
                wxs += wx[i];
            }
            let wys: f32 = wy[0] + wy[1] + wy[2] + wy[3] + wy[4] + wy[5];
            let value = sum / (wxs * wys);
            // An infinite tap of zero weight makes a NaN here. The checked loop skips such taps.
            if src.all_finite() || value.is_finite() {
                return Some(src.scale_interpolated(value));
            }
        }
        None
    }
}

impl ResampleFloat for f64 {
    fn origin(_: &BandSource<'_>) -> cogzilla_proj::PlanOrigin {
        Default::default()
    }
    type Bits = u64;
    const ZERO: Self = 0.0;
    const ZERO_BITS: Self::Bits = 0;
    const NAN: Self = f64::NAN;
    const INFINITY: Self = f64::INFINITY;
    const NEG_INFINITY: Self = f64::NEG_INFINITY;
    const GAUSS_NEG_COEFF: Self = -(8.0 / 9.0);
    const POINT_WEIGHT_EPS: Self = 1e-12;
    const SHARE_TOL: Self = 1e-12;
    const MIN_SIGNED_SHARE: Self = 0.5 - Self::SHARE_TOL;

    #[inline(always)]
    fn sample_checked(src: &BandSource<'_>, ix: i32, iy: i32) -> Self {
        src.sample_f64_checked(ix, iy)
    }
    #[inline(always)]
    fn contains_sample(src: &BandSource<'_>, u: Self, v: Self) -> bool {
        src.contains_sample_f64(u, v)
    }
    #[inline(always)]
    fn is_nan(self) -> bool {
        self.is_nan()
    }
    #[inline(always)]
    fn abs(self) -> Self {
        self.abs()
    }
    #[inline(always)]
    fn exp(self) -> Self {
        self.exp()
    }
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self
    }
    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v
    }
    #[inline(always)]
    fn floor_and_frac(self) -> (i32, Self) {
        let i = self.floor() as i32;
        (i, self - i as f64)
    }
    #[inline(always)]
    fn normalize_zero_bits(self) -> (u64, Self) {
        let n = if self == 0.0 { 0.0f64 } else { self };
        (n.to_bits(), n)
    }
    #[inline(always)]
    fn sort_unstable_total_cmp(samples: &mut [Self]) {
        samples.sort_unstable_by(f64::total_cmp);
    }
    #[inline(always)]
    fn sample_nearest_point(src: &BandSource<'_>, u: Self, v: Self) -> Self {
        src.sample_f64_checked(nearest_index_f64(u), nearest_index_f64(v))
    }
    #[inline(always)]
    fn sample_bilinear_point(src: &BandSource<'_>, u: Self, v: Self) -> Self {
        checked_bilinear_on_axis(
            u,
            v,
            (src.ifd_w().into(), src.ifd_h().into()),
            src.x_topology(),
            |x, y| src.sample_f64_checked(x as i32, y as i32),
        )
    }
    #[inline(always)]
    fn sample_cubic_point(src: &BandSource<'_>, u: Self, v: Self) -> Self {
        checked_cubic_on_axis(
            u,
            v,
            (src.ifd_w().into(), src.ifd_h().into()),
            src.x_topology(),
            |x, y| src.sample_f64_checked(x as i32, y as i32),
        )
    }
    #[inline(always)]
    fn cubic_spline_weights(t: Self) -> [Self; 4] {
        let (t2, t3, omt) = (t * t, t * t * t, 1.0 - t);
        [
            (omt * omt * omt) / 6.0,
            (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0,
            (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0,
            t3 / 6.0,
        ]
    }
    #[inline(always)]
    fn lanczos3_weight(x: Self) -> Self {
        let ax = x.abs();
        if ax < 1e-12 {
            1.0
        } else if ax >= 3.0 || (ax - ax.round()).abs() < 1e-12 {
            0.0
        } else {
            let px = std::f64::consts::PI * ax;
            let px3 = px / 3.0;
            (px.sin() / px) * (px3.sin() / px3)
        }
    }
    #[inline(always)]
    fn lanczos_fast_block(
        _: &BandSource<'_>,
        _: i32,
        _: i32,
        _: &[Self; 6],
        _: &[Self; 6],
    ) -> Option<Self> {
        None
    }
}

/// Exact source edges for one pixel of a full-raster native preview.
#[derive(Debug)]
pub struct NativeFootprint {
    x: support::AxisBounds,
    y: support::AxisBounds,
}

impl NativeFootprint {
    pub fn new(src: &BandSource<'_>, index: usize, width: usize, height: usize) -> Self {
        // Multiply before dividing so integral edges stay integral even for repeating scales.
        let axis = |i: usize, size: i32, count: usize| {
            let edge = |n: usize| n as f64 * f64::from(size) / count as f64;
            support::axis_bounds(edge(i), edge(i + 1))
        };
        Self {
            x: axis(index % width, src.ifd_w(), width),
            y: axis(index / width, src.ifd_h(), height),
        }
    }

    pub fn cells(self) -> (std::ops::Range<i32>, std::ops::Range<i32>) {
        (self.x.2, self.y.2)
    }

    /// Source cells with their overlap area in source pixels.
    pub fn weighted_cells(self) -> impl Iterator<Item = (i32, i32, f64)> {
        let (x0, x1, cols) = self.x;
        let (y0, y1, rows) = self.y;
        rows.flat_map(move |y| {
            let wy = y1.min(f64::from(y + 1)) - y0.max(f64::from(y));
            cols.clone().map(move |x| {
                let wx = x1.min(f64::from(x + 1)) - x0.max(f64::from(x));
                (x, y, wx * wy)
            })
        })
    }

    pub fn sample_f64(self, src: &BandSource<'_>, mode: ResampleMode) -> f64 {
        sample_footprint_exact_impl(src, self.x, self.y, mode)
    }
}

/// Sample a full-raster preview without reconstructing edges from compact centers.
pub fn sample_native_footprint(
    src: &BandSource<'_>,
    index: usize,
    width: usize,
    height: usize,
    mode: ResampleMode,
    integer: bool,
) -> f64 {
    if integer && mode == ResampleMode::Average {
        native_average::<f64>(src, index, width, height)
    } else {
        NativeFootprint::new(src, index, width, height).sample_f64(src, mode)
    }
}

/// Sample a real band on a full native grid without narrowing its edges to f32.
pub fn sample_native_footprint_f32(
    src: &BandSource<'_>,
    index: usize,
    width: usize,
    height: usize,
    mode: ResampleMode,
    round_integer: bool,
) -> f32 {
    if mode == ResampleMode::Average {
        let mean = native_average::<f32>(src, index, width, height);
        // Round before narrowing so a value just below a tie cannot become a tie.
        (if round_integer { mean.round() } else { mean }) as f32
    } else {
        let fp = NativeFootprint::new(src, index, width, height);
        sample_footprint_exact_impl(src, fp.x, fp.y, mode)
    }
}

/// Round the mean of integer samples half away from zero, as GDAL's `RasterIO` does.
///
/// Footprint weights such as 1/3 are inexact, so a mean a few rounding steps below a tie counts
/// as the tie. The margin covers `f64` arithmetic only: `mean` must not come from `f32` weights.
pub fn round_integer_mean(mean: f64) -> f64 {
    let magnitude = mean.abs();
    // Past about 7e9 the bound outgrows any useful margin, and would reach 0.5 near 3.5e13.
    let margin = (64. * f64::EPSILON * magnitude.max(1.)).min(1e-4);
    let whole = magnitude.floor();
    let up = magnitude - whole >= 0.5 - margin;
    (if up { whole + 1. } else { whole }).copysign(mean)
}

/// Whole source pixels split evenly among the output pixels of one axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowAxis {
    /// First source pixel. Negative when the output starts outside the raster.
    pub start: i64,
    /// Source pixels covered by the whole output.
    pub size: u32,
    /// Output pixels.
    pub count: usize,
    /// Whether output pixels run against the source axis.
    pub flipped: bool,
}

impl WindowAxis {
    fn full(size: i32, count: usize) -> Self {
        Self {
            start: 0,
            size: size as u32,
            count,
            flipped: false,
        }
    }

    /// Source cells under output pixel `i` of a raster `dim` pixels long, with overlaps in units of `1/count` source pixels.
    /// The common denominator cancels in a mean, so even a repeating scale cannot move a
    /// half-integer below the tie.
    fn cells(self, i: usize, dim: i32) -> impl Iterator<Item = (i32, u64)> + Clone {
        let i = if self.flipped { self.count - 1 - i } else { i };
        let (unit, size) = (self.count as u64, u64::from(self.size));
        let start = i as u64 * size;
        let end = start + size;
        // A window may be far larger than the raster, so skip the cells outside it.
        let inside = |edge: i64| (edge - self.start).max(0) as u64;
        let first = (start / unit).max(inside(0));
        let last = end.div_ceil(unit).min(inside(dim.into()));
        (first..last).map(move |cell| {
            let overlap = end.min((cell + 1) * unit) - start.max(cell * unit);
            ((self.start + cell as i64) as i32, overlap)
        })
    }
}

/// Mean over output pixel `(px, py)` of an axis-aligned window, weighted by exact overlaps.
pub fn sample_window_average(
    src: &BandSource<'_>,
    (cols, rows): (WindowAxis, WindowAxis),
    (px, py): (usize, usize),
) -> f64 {
    window_average::<f64>(
        src,
        cols.cells(px, src.ifd_w()),
        rows.cells(py, src.ifd_h()),
    )
}

fn native_average<T: ResampleFloat>(
    src: &BandSource<'_>,
    index: usize,
    width: usize,
    height: usize,
) -> f64 {
    window_average::<T>(
        src,
        WindowAxis::full(src.ifd_w(), width).cells(index % width, src.ifd_w()),
        WindowAxis::full(src.ifd_h(), height).cells(index / width, src.ifd_h()),
    )
}

fn window_average<T: ResampleFloat>(
    src: &BandSource<'_>,
    cols: impl Iterator<Item = (i32, u64)> + Clone,
    rows: impl Iterator<Item = (i32, u64)>,
) -> f64 {
    let mut sum = 0.;
    let mut weight = 0u64;
    for (y, wy) in rows {
        for (x, wx) in cols.clone() {
            let value = T::sample_checked(src, x, y).to_f64();
            if !value.is_nan() {
                sum += value * (wx * wy) as f64;
                weight += wx * wy;
            }
        }
    }
    if weight == 0 {
        f64::NAN
    } else {
        sum / weight as f64
    }
}

/// Aggregate valid source pixels inside the source corner box.
#[cfg_attr(target_arch = "wasm32", inline(never))]
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn sample_footprint_exact_impl<T: ResampleFloat>(
    src: &BandSource<'_>,
    (x0, x1, cols): support::AxisBounds,
    (y0, y1, rows): support::AxisBounds,
    mode: ResampleMode,
) -> T {
    if x1 <= x0 || y1 <= y0 || cols.is_empty() || rows.is_empty() {
        return T::NAN;
    }
    // Sliver snapping at integral footprint edges is handled uniformly in `support::axis_bounds` (#3089).
    let (ix0, ix1) = (cols.start, cols.end - 1);
    let (iy0, iy1) = (rows.start, rows.end - 1);

    // Fast 1-pixel path: exact 1:1 overview read or upsampling strictly inside one source pixel.
    if ix0 == ix1 && iy0 == iy1 {
        let s = T::sample_checked(src, ix0, iy0);
        return if matches!(mode, ResampleMode::Sum) && !s.is_nan() {
            T::from_f64(s.to_f64() * (x1 - x0) * (y1 - y0))
        } else if matches!(mode, ResampleMode::Rms) {
            s.abs()
        } else {
            s
        };
    }

    // The inclusive integer bounds above contain exactly the cells with positive overlap.
    let samples = (iy0..=iy1).flat_map(|iy| {
        let wy = y1.min(f64::from(iy + 1)) - y0.max(f64::from(iy));
        (ix0..=ix1).filter_map(move |ix| {
            let value = T::sample_checked(src, ix, iy);
            let wx = x1.min(f64::from(ix + 1)) - x0.max(f64::from(ix));
            (!value.is_nan()).then_some((value, wx * wy))
        })
    });

    match mode {
        ResampleMode::Average => {
            let mut sum = 0.0f64;
            let mut wsum = 0.0f64;
            let mut count = 0usize;
            let mut first = T::NAN;
            samples.for_each(|(s, w)| {
                if count == 0 {
                    first = s;
                }
                count += 1;
                sum += s.to_f64() * w;
                wsum += w;
            });
            if count == 1 {
                first
            } else if wsum > 0.0 {
                T::from_f64(sum / wsum)
            } else {
                T::NAN
            }
        }
        ResampleMode::Sum => {
            let mut sum = 0.0f64;
            let mut any = false;
            samples.for_each(|(s, w)| {
                sum += s.to_f64() * w;
                any = true;
            });
            if any { T::from_f64(sum) } else { T::NAN }
        }
        ResampleMode::Rms => {
            let mut scale = 0.0f64;
            let mut sq = 0.0f64;
            let mut wsum = 0.0f64;
            samples.for_each(|(s, w)| {
                let magnitude = s.to_f64().abs();
                if magnitude > scale {
                    sq = sq * (scale / magnitude).powi(2) + w;
                    scale = magnitude;
                } else if magnitude == scale {
                    sq += w;
                } else {
                    sq += (magnitude / scale).powi(2) * w;
                }
                wsum += w;
            });
            if wsum > 0.0 {
                T::from_f64(scale * (sq / wsum).sqrt())
            } else {
                T::NAN
            }
        }
        ResampleMode::Min => {
            let mut best = T::INFINITY;
            let mut any = false;
            samples.for_each(|(s, _)| {
                if s < best {
                    best = s;
                }
                any = true;
            });
            if any { best } else { T::NAN }
        }
        ResampleMode::Max => {
            let mut best = T::NEG_INFINITY;
            let mut any = false;
            samples.for_each(|(s, _)| {
                if s > best {
                    best = s;
                }
                any = true;
            });
            if any { best } else { T::NAN }
        }
        ResampleMode::Mode => {
            // Stack-allocated fast path for <= 64 distinct values (covers up to 8x8 exact blocks
            // with zero heap allocation); falls back to Vec only for larger footprints.
            let mut stack_bins = [(T::ZERO_BITS, T::ZERO, 0.0f64); 64];
            let mut stack_len = 0usize;
            let mut heap_bins: Option<Vec<(T::Bits, T, f64)>> = None;
            samples.for_each(|(s, w)| {
                let (bits, norm) = s.normalize_zero_bits();
                if let Some(ref mut bins) = heap_bins {
                    for b in bins.iter_mut() {
                        if b.0 == bits {
                            b.2 += w;
                            return;
                        }
                    }
                    bins.push((bits, norm, w));
                } else {
                    for b in &mut stack_bins[..stack_len] {
                        if b.0 == bits {
                            b.2 += w;
                            return;
                        }
                    }
                    if stack_len < stack_bins.len() {
                        stack_bins[stack_len] = (bits, norm, w);
                        stack_len += 1;
                    } else {
                        let mut v = Vec::with_capacity(128);
                        v.extend_from_slice(&stack_bins);
                        v.push((bits, norm, w));
                        heap_bins = Some(v);
                    }
                }
            });
            let bins: &[(T::Bits, T, f64)] = match heap_bins {
                Some(ref v) => v.as_slice(),
                None => &stack_bins[..stack_len],
            };
            if bins.is_empty() {
                return T::NAN;
            }
            let mut best_val = bins[0].1;
            let mut best_w = bins[0].2;
            for &(_, val, wt) in &bins[1..] {
                if wt > best_w {
                    best_w = wt;
                    best_val = val;
                }
            }
            best_val
        }
        ResampleMode::Med | ResampleMode::Q1 | ResampleMode::Q3 => mode
            .order_statistic_with_sort(samples.map(|(value, _)| value), T::sort_unstable_total_cmp)
            .unwrap_or(T::NAN),
        _ => unreachable!(),
    }
}

/// Derive the actual fixed tap range once, then check it against each band's
/// dimensions and loaded blocks. Public plan hints can opt out, never opt in.
/// Widened convolution has its own tap-table checks.
fn clean_sampler<const N: usize>(
    plan: &CoordPlan<N>,
    mode: ResampleMode,
) -> impl Fn(&BandSource<'_>) -> bool {
    let filter = match mode {
        ResampleMode::Nearest => Some(FilterFootprint::Nearest),
        ResampleMode::Bilinear => Some(FilterFootprint::Bilinear),
        ResampleMode::Cubic | ResampleMode::CubicSpline => Some(FilterFootprint::Cubic),
        ResampleMode::Lanczos => Some(FilterFootprint::Lanczos),
        _ => None,
    };
    let window = filter.and_then(|filter| {
        if (!matches!(plan, CoordPlan::Grid2D(_)) && !plan.all_in_bounds())
            || plan_widened_scale(plan, mode).is_some()
        {
            return None;
        }
        // The bands can have different dimensions. Require representable taps
        // here, then check the unmodified window against each actual source.
        plan.in_bounds_window(filter, i32::MAX as u32, i32::MAX as u32)
    });
    let origin = plan.origin();
    move |src| {
        src.origin() == origin
            && window.is_some_and(|(c0, c1, r0, r1)| src.is_clean_inbounds(c0, c1, r0, r1))
    }
}

/// Estimate source-pixel footprint `(scale_x, scale_y)` per output pixel from a `CoordPlan`.
#[inline]
pub fn coord_plan_scale<const N: usize>(plan: &CoordPlan<N>) -> (f32, f32) {
    match plan {
        CoordPlan::Separable1D { u, v, .. } => separable_coord_scale(&u[..], &v[..]),
        CoordPlan::Grid2D(grid) => {
            let (u, v) = grid.knots();
            grid_coord_scale(u, v, N, N)
        }
        CoordPlan::Exact2D { u, v, .. } => exact_coord_scale(&u[..], &v[..], N, N),
    }
}

/// Largest per-pixel source scale at the edges of `plan`, for padding the source window that `mode` reads.
pub fn plan_fetch_scale<const N: usize>(plan: &CoordPlan<N>, mode: ResampleMode) -> (f32, f32) {
    let scale = PlanScale::new(plan, mode);
    match &scale.axes {
        Some((u, v)) => (u.at_ends(), v.at_ends()),
        None => scale.mean,
    }
}

/// Source pixels per output pixel of a plan at each sample position. Aggregates over a separable
/// plan follow its local spacing. Everything else has the one scale of [`coord_plan_scale`].
pub(super) struct PlanScale<'a> {
    pub(super) mean: (f32, f32),
    axes: Option<(AxisScale<'a>, AxisScale<'a>)>,
}

impl<'a> PlanScale<'a> {
    pub(super) fn new<const N: usize>(plan: &'a CoordPlan<N>, mode: ResampleMode) -> Self {
        let axes = match plan {
            CoordPlan::Separable1D { u, v, .. } if mode.is_footprint() => {
                Some((AxisScale::new(&u[..]), AxisScale::new(&v[..])))
            }
            _ => None,
        };
        Self {
            mean: coord_plan_scale(plan),
            axes,
        }
    }

    /// Scale at plan coordinates `(u, v)`.
    #[inline]
    pub(super) fn at(&self, u: f32, v: f32) -> (f32, f32) {
        match &self.axes {
            Some((x, y)) => (x.at(u), y.at(v)),
            None => self.mean,
        }
    }
}

#[inline(always)]
fn sample_val<const BILINEAR: bool, const CLEAN: bool>(
    src: &BandSource<'_>,
    u: f32,
    v: f32,
) -> f32 {
    if BILINEAR {
        sample_bilinear::<CLEAN>(src, u, v)
    } else {
        sample_nearest::<CLEAN>(src, u, v)
    }
}

/// Resample the non-finite pixels of a clean bilinear row with the checked sampler. The clean
/// blend turns an infinite tap of zero weight into NaN; the checked one skips it. Callers need
/// this only for a source that is not [`BandSource::all_finite`].
#[cold]
#[inline(never)]
fn resample_nonfinite_bilinear_row<const N: usize>(
    plan: &CoordPlan<N>,
    py: usize,
    src: &BandSource<'_>,
    row: &mut [f32],
) {
    for_each_pixel_in_row(plan, py, |px, u, v| {
        if !row[px].is_finite() {
            row[px] = sample_bilinear_outlined::<false>(src, u, v);
        }
    });
}

#[inline(always)]
fn for_each_pixel_in_row<const N: usize, F: FnMut(usize, f32, f32)>(
    plan: &CoordPlan<N>,
    py: usize,
    mut f: F,
) {
    match plan {
        CoordPlan::Separable1D { u, v, .. } => {
            let vy = v[py];
            for px in 0..N {
                f(px, u[px], vy);
            }
        }
        CoordPlan::Grid2D(grid) => grid.for_each_row_uv(py, f),
        CoordPlan::Exact2D { u, v, .. } => {
            let row_off = py * N;
            for px in 0..N {
                f(px, u[row_off + px], v[row_off + px]);
            }
        }
    }
}

/// Full-precision `f64` sampler supporting footprint scaling `(scale_x, scale_y)` for wide dtypes
/// (`Uint32`, `Int32`, `Uint64`, `Int64`, `Float64`) on numeric data-array outputs (`.npy` / raw `f64`).
#[inline]
pub fn sample_f64_scaled(
    src: &BandSource<'_>,
    u: f64,
    v: f64,
    scale_x: f64,
    scale_y: f64,
    mode: ResampleMode,
) -> f64 {
    if !u.is_finite() || !v.is_finite() {
        return f64::NAN;
    }
    let (sx32, sy32) = (scale_x as f32, scale_y as f32);
    if kernel_widens(mode, sx32, sy32) {
        return sample_f64_kernel_widened(src, u, v, sx32, sy32, mode);
    }
    sample_general_unwidened_impl::<f64>(src, u, v, scale_x, scale_y, mode)
}

/// Full-precision `f64` point/resampling sampler for wide dtypes (`Uint32`, `Int32`, `Uint64`,
/// `Int64`, `Float64`) on numeric data-array outputs (`.npy` / raw `f64`).
#[inline]
pub fn sample_f64_general(src: &BandSource<'_>, u: f64, v: f64, mode: ResampleMode) -> f64 {
    sample_general_unwidened_impl::<f64>(src, u, v, 1.0, 1.0, mode)
}

/// Build a nodata tile. An unavailable or failed image encoder returns empty bytes.
pub fn empty_tile_bytes(tile_size: u32, format: OutputFormat, num_bands: usize) -> Bytes {
    use std::sync::OnceLock;
    match format {
        OutputFormat::Png => empty_transparent_png(tile_size),
        OutputFormat::Webp { .. } => empty_transparent_webp(tile_size),
        OutputFormat::Jpeg { .. } => empty_black_jpeg(tile_size),
        OutputFormat::Avif { .. } => crate::avif::empty_transparent_avif(tile_size),
        OutputFormat::Jxl { .. } => crate::jxl::empty_transparent_jxl(tile_size),
        OutputFormat::RawF64 => {
            let count = (tile_size as usize) * (tile_size as usize) * num_bands;
            let mut buf = BytesMut::with_capacity(count * 8);
            let nan_bytes = f64::NAN.to_le_bytes();
            for _ in 0..count {
                buf.put_slice(&nan_bytes);
            }
            buf.freeze()
        }
        OutputFormat::RawF32 => {
            let build = |sz: u32, nb: usize| -> Bytes {
                let count = (sz as usize) * (sz as usize) * nb;
                let mut buf = BytesMut::with_capacity(count * 4);
                let nan_bytes = f32::NAN.to_le_bytes();
                for _ in 0..count {
                    buf.put_slice(&nan_bytes);
                }
                buf.freeze()
            };
            static F32_256_1: OnceLock<Bytes> = OnceLock::new();
            static F32_256_3: OnceLock<Bytes> = OnceLock::new();
            static F32_512_1: OnceLock<Bytes> = OnceLock::new();
            static F32_512_3: OnceLock<Bytes> = OnceLock::new();
            match (tile_size, num_bands) {
                (256, 1) => F32_256_1.get_or_init(|| build(256, 1)).clone(),
                (256, 3) => F32_256_3.get_or_init(|| build(256, 3)).clone(),
                (512, 1) => F32_512_1.get_or_init(|| build(512, 1)).clone(),
                (512, 3) => F32_512_3.get_or_init(|| build(512, 3)).clone(),
                _ => build(tile_size, num_bands),
            }
        }
        OutputFormat::Npy | OutputFormat::NpyF64 => {
            let (descr, nan): (_, &[u8]) = if matches!(format, OutputFormat::NpyF64) {
                ("<f8", &f64::NAN.to_le_bytes())
            } else {
                ("<f4", &f32::NAN.to_le_bytes())
            };
            let n = tile_size as usize;
            let mut out = encode_npy_header(descr, &[num_bands, n, n]);
            let count = num_bands * n * n;
            out.reserve_exact(count * nan.len());
            for _ in 0..count {
                out.extend_from_slice(nan);
            }
            Bytes::from(out)
        }
        OutputFormat::RawRgba => {
            static RGBA_256: OnceLock<Bytes> = OnceLock::new();
            static RGBA_512: OnceLock<Bytes> = OnceLock::new();
            match tile_size {
                256 => RGBA_256
                    .get_or_init(|| Bytes::from(vec![0u8; 256 * 256 * 4]))
                    .clone(),
                512 => RGBA_512
                    .get_or_init(|| Bytes::from(vec![0u8; 512 * 512 * 4]))
                    .clone(),
                _ => Bytes::from(vec![0u8; (tile_size as usize) * (tile_size as usize) * 4]),
            }
        }
    }
}

#[inline]
fn rgb_to_rgba_bytes(rgb: &[u8]) -> Bytes {
    let pixels = rgb.len() / 3;
    let mut out = Vec::with_capacity(pixels * 4);
    for chunk in rgb.chunks_exact(3) {
        out.extend_from_slice(&[chunk[0], chunk[1], chunk[2], 255]);
    }
    Bytes::from(out)
}

/// Encode a packed RGB8 (`is_rgb == true`) or RGBA8 (`is_rgb == false`) `width x height` buffer
/// for the `Jpeg`, `Webp`, or `RawRgba` output tail shared across renderers.
#[inline]
pub(super) fn encode_rgba_or_rgb_tail_wh(
    width: u32,
    height: u32,
    buf: &[u8],
    is_rgb: bool,
    format: OutputFormat,
) -> Bytes {
    if is_rgb {
        match format {
            OutputFormat::Jpeg { quality } => encode_jpeg_rgb(width, height, buf, quality),
            OutputFormat::Webp { quality } => encode_webp_rgb(width, height, buf, quality),
            OutputFormat::Avif { quality, speed } => {
                crate::avif::encode_avif_rgb(width, height, buf, quality, speed)
            }
            OutputFormat::Jxl {
                quality, lossless, ..
            } => crate::jxl::encode_jxl_rgb(width, height, buf, quality, lossless),
            OutputFormat::RawRgba => rgb_to_rgba_bytes(buf),
            _ => unreachable!(),
        }
    } else {
        match format {
            OutputFormat::Jpeg { quality } => encode_jpeg_rgba(width, height, buf, quality),
            OutputFormat::Webp { quality } => encode_webp_rgba(width, height, buf, quality),
            OutputFormat::Avif { quality, speed } => {
                crate::avif::encode_avif_rgba(width, height, buf, quality, speed)
            }
            OutputFormat::Jxl {
                quality, lossless, ..
            } => crate::jxl::encode_jxl_rgba(width, height, buf, quality, lossless),
            OutputFormat::RawRgba => Bytes::copy_from_slice(buf),
            _ => unreachable!(),
        }
    }
}

/// Encode a packed RGB8 (`is_rgb == true`) or RGBA8 (`is_rgb == false`) square tile buffer for the
/// `Jpeg`, `Webp`, or `RawRgba` output tail shared across renderers.
#[inline]
pub(super) fn encode_rgba_or_rgb_tail(
    size: u32,
    buf: &[u8],
    is_rgb: bool,
    format: OutputFormat,
) -> Bytes {
    encode_rgba_or_rgb_tail_wh(size, size, buf, is_rgb, format)
}

/// Encode an RGBA8 tile, using RGB for opaque PNGs. An unavailable or failed
/// encoder or a short PNG input returns empty bytes. `RawRgba` and the numeric
/// formats (`RawF32`, `RawF64`, `Npy`, `NpyF64`) copy the input RGBA bytes
/// unchanged. Use [`crate::encode_f32_array`] for actual numeric output.
pub fn encode_rgba_tile(rgba: &[u8], size: u32, all_opaque: bool, format: OutputFormat) -> Bytes {
    let n = size as usize;
    match format {
        OutputFormat::Png => {
            if n == 0
                || n.checked_mul(n)
                    .is_none_or(|pixels| pixels > rgba.len() / 4)
            {
                return Bytes::new();
            }
            let encode_with = |filtered: &mut Vec<u8>, rgb_row: &mut Vec<u8>| -> Bytes {
                if all_opaque {
                    let row_len = n * 3 + 1;
                    let total = n * row_len;
                    prepare_png_scratch(filtered, total);
                    if rgb_row.len() < n * 3 {
                        rgb_row.resize(n * 3, 0);
                    }
                    let row_buf = &mut rgb_row[..n * 3];
                    for y in 0..n {
                        let src = &rgba[y * n * 4..(y + 1) * n * 4];
                        for x in 0..n {
                            row_buf[x * 3] = src[x * 4];
                            row_buf[x * 3 + 1] = src[x * 4 + 1];
                            row_buf[x * 3 + 2] = src[x * 4 + 2];
                        }
                        filter_sub_rgb_row(row_buf, &mut filtered[y * row_len..(y + 1) * row_len]);
                    }
                    encode_filtered_png_from_scratch(size, size, 2, filtered, total)
                } else {
                    let row_len = n * 4 + 1;
                    let total = n * row_len;
                    prepare_png_scratch(filtered, total);
                    for y in 0..n {
                        let src = &rgba[y * n * 4..(y + 1) * n * 4];
                        filter_sub_rgba_row(src, &mut filtered[y * row_len..(y + 1) * row_len]);
                    }
                    encode_filtered_png_from_scratch(size, size, 6, filtered, total)
                }
            };
            SCRATCH.with(|cell| {
                if let Ok(mut guard) = cell.try_borrow_mut() {
                    let sc = &mut *guard;
                    encode_with(&mut sc.img_buf, &mut sc.row_buf)
                } else {
                    let mut filtered = Vec::new();
                    let mut rgb_row = Vec::new();
                    encode_with(&mut filtered, &mut rgb_row)
                }
            })
        }
        OutputFormat::Webp { quality } => encode_webp_rgba(size, size, rgba, quality),
        OutputFormat::Jpeg { quality } => encode_jpeg_rgba(size, size, rgba, quality),
        OutputFormat::Avif { quality, speed } => {
            crate::avif::encode_avif_rgba(size, size, rgba, quality, speed)
        }
        OutputFormat::Jxl {
            quality, lossless, ..
        } => crate::jxl::encode_jxl_rgba(size, size, rgba, quality, lossless),
        OutputFormat::RawRgba
        | OutputFormat::RawF32
        | OutputFormat::RawF64
        | OutputFormat::Npy
        | OutputFormat::NpyF64 => Bytes::copy_from_slice(rgba),
    }
}

/// [`encode_rgba_tile`] for a tile of one band drawn in grey (every pixel that is there has
/// `r == g == b`), written as TiTiler writes one band: a PNG of one channel (`L`) when every
/// pixel is there and of two (`LA`) when not, and a JPEG of one component. Other formats are
/// written as [`encode_rgba_tile`] writes them. An unavailable or failed encoder
/// or a short PNG input returns empty bytes.
pub fn encode_grey_rgba_tile(
    rgba: &[u8],
    size: u32,
    all_opaque: bool,
    format: OutputFormat,
) -> Bytes {
    let n = size as usize;
    let luma = |p: &[u8]| if p[3] == 0 { 0 } else { p[0] };
    match format {
        OutputFormat::Png => {
            if n == 0
                || n.checked_mul(n)
                    .is_none_or(|pixels| pixels > rgba.len() / 4)
            {
                return Bytes::new();
            }
            let channels = if all_opaque { 1 } else { 2 };
            let row_len = n * channels + 1;
            let total = n * row_len;
            let row_need = n * channels;
            let encode_with = |filtered: &mut Vec<u8>, row: &mut Vec<u8>| -> Bytes {
                prepare_png_scratch(filtered, total);
                if row.len() < row_need {
                    row.resize(row_need, 0);
                }
                let row_buf = &mut row[..row_need];
                for y in 0..n {
                    let src = &rgba[y * n * 4..(y + 1) * n * 4];
                    let dst = &mut filtered[y * row_len..(y + 1) * row_len];
                    if all_opaque {
                        for (p, v) in src.chunks_exact(4).zip(row_buf.iter_mut()) {
                            *v = p[0];
                        }
                        filter_sub_u8_row(row_buf, dst);
                    } else {
                        for (p, v) in src.chunks_exact(4).zip(row_buf.chunks_exact_mut(2)) {
                            v[0] = luma(p);
                            v[1] = p[3];
                        }
                        filter_sub_ga_row(row_buf, dst);
                    }
                }
                encode_filtered_png_from_scratch(
                    size,
                    size,
                    if all_opaque { 0 } else { 4 },
                    filtered,
                    total,
                )
            };
            SCRATCH.with(|cell| {
                if let Ok(mut guard) = cell.try_borrow_mut() {
                    let sc = &mut *guard;
                    encode_with(&mut sc.img_buf, &mut sc.row_buf)
                } else {
                    let mut filtered = Vec::new();
                    let mut row = Vec::new();
                    encode_with(&mut filtered, &mut row)
                }
            })
        }
        OutputFormat::Jpeg { quality } => {
            let grey: Vec<u8> = rgba.chunks_exact(4).take(n * n).map(luma).collect();
            crate::jpeg_fast::encode_jpeg_gray(size, size, &grey, quality)
        }
        OutputFormat::Jxl {
            quality, lossless, ..
        } => crate::jxl::encode_jxl_grey_rgba(size, size, rgba, all_opaque, quality, lossless),
        _ => encode_rgba_tile(rgba, size, all_opaque, format),
    }
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn fill_uv_row<const N: usize>(
    plan: &CoordPlan<N>,
    py: usize,
    u_row: &mut [f32; N],
    v_row: &mut [f32; N],
) {
    match plan {
        CoordPlan::Separable1D { u, v, .. } => {
            u_row.copy_from_slice(&u[..]);
            v_row.fill(v[py]);
        }
        CoordPlan::Grid2D(grid) => grid.for_each_row_uv(py, |px, u, v| {
            u_row[px] = u;
            v_row[px] = v;
        }),
        CoordPlan::Exact2D { u, v, .. } => {
            let row_off = py * N;
            u_row.copy_from_slice(&u[row_off..row_off + N]);
            v_row.copy_from_slice(&v[row_off..row_off + N]);
        }
    }
}

#[cfg(test)]
mod tests;
