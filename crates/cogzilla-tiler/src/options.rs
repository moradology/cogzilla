//! Canonical [`RenderOptions`] builder and option parsers shared across `cogzilla-py`,
//! `cogzilla-wasm`, `cogzilla-ml`, and downstream callers (#890).
//!
//! All algorithm names, DEM defaults, speckle filter defaults, rescale windows, colormaps,
//! resampling modes, and output formats resolve through a single source of truth so front ends
//! cannot drift.

use crate::shims::ExprProgram;
use cogzilla_kernel::{
    ColorFormula, ColormapName, OutputFormat, ResampleMode, SpeckleAlgorithm, SpectralExpr,
};

use crate::algorithm_math::preset_bands;
use crate::algorithms::{AlgorithmDef, DemParams, ParamDefault, lookup_algorithm};
use crate::error::TilerError;
use crate::ortho::OrthoOptions;
use crate::output::select::DefaultBands;
use crate::plan::{BandSelection, ReadOpts, RenderPlan, RenderStyle, TilerOutputFormat};
use crate::style::resolve::{
    bind_speckle_inputs, compile_expr_cached, preset_program, resolve_dem_style,
    resolve_expression_preset, split_expression_outputs,
};

/// Canonical default rescale window for single-band rendering.
pub const DEFAULT_SINGLE_BAND_RESCALE: (f32, f32) = (0.0, 255.0);
/// Canonical default rescale window per channel for RGB rendering.
pub const DEFAULT_RGB_RESCALE: (f32, f32) = (0.0, 255.0);
/// Canonical default rescale window for custom expressions without a spectral preset.
pub const DEFAULT_EXPR_RESCALE: (f32, f32) = (-1.0, 1.0);
/// Canonical default colormap for single-band, expression, and speckle rendering.
pub const DEFAULT_COLORMAP: ColormapName = ColormapName::Grayscale;
/// Canonical default SAR RGB rescale windows (`[VV dB, VH dB, VV-VH dB]`).
pub const DEFAULT_SAR_RGB_RESCALE: [(f32, f32); 3] = [(-20.0, 0.0), (-28.0, -8.0), (0.0, 14.0)];
/// Canonical default resampling mode.
pub const DEFAULT_RESAMPLE_MODE: ResampleMode = ResampleMode::Bilinear;
/// Canonical default JPEG encoding quality.
pub const DEFAULT_JPEG_QUALITY: u8 = 85;
/// Canonical default WebP encoding quality.
pub const DEFAULT_WEBP_QUALITY: f32 = 85.0;

/// Canonical cross-surface option-name specification (#973).
///
/// Defines the single canonical option spelling for each cross-surface concept so HTTP
/// (`cogzilla-api`), WASM (`cogzilla-wasm`), ML (`cogzilla-ml`), and Python (`cogzilla-py`)
/// stay aligned and assert parity against one shared table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CanonicalOptionSpec {
    /// Semantic concept identifier (e.g. `"bands"`, `"resampling"`, `"colormap"`).
    pub concept: &'static str,
    /// Single canonical option name accepted on every surface where the concept exists.
    pub canonical: &'static str,
    /// Documented backwards-compatible / deprecated aliases accepted on one or more surfaces.
    pub deprecated_aliases: &'static [&'static str],
}

/// Authoritative concept -> canonical option-name table shared across HTTP, WASM, ML, and Python (#973).
pub const CANONICAL_OPTION_NAMES: &[CanonicalOptionSpec] = &[
    CanonicalOptionSpec {
        concept: "bands",
        canonical: "bidx",
        deprecated_aliases: &["bands", "indexes"],
    },
    // Note: HTTP treats `reproject` as a separate warp-stage parameter distinct from overview/read
    // `resampling` (both may be supplied together with different values), whereas single-stage
    // surfaces (WASM, ML) also accept `reproject` as a legacy alias for `resampling`.
    CanonicalOptionSpec {
        concept: "resampling",
        canonical: "resampling",
        deprecated_aliases: &["resample"],
    },
    CanonicalOptionSpec {
        concept: "colormap",
        canonical: "colormap_name",
        deprecated_aliases: &["colormap"],
    },
    CanonicalOptionSpec {
        concept: "rescale",
        canonical: "rescale",
        deprecated_aliases: &[],
    },
    CanonicalOptionSpec {
        concept: "nodata",
        canonical: "nodata",
        deprecated_aliases: &[],
    },
    CanonicalOptionSpec {
        concept: "return_mask",
        canonical: "return_mask",
        deprecated_aliases: &["include_mask"],
    },
    CanonicalOptionSpec {
        concept: "scan_limit",
        canonical: "scan_limit",
        deprecated_aliases: &["limit", "max_scenes", "max_patches"],
    },
];

/// Parse a resampling mode name (ASCII case-insensitive) into [`ResampleMode`].
///
/// Delegates to [`std::str::FromStr`] on [`ResampleMode`] and rejects unknown names with [`TilerError::BadRequest`].
pub fn parse_resample_mode(name: &str) -> Result<ResampleMode, TilerError> {
    name.parse::<ResampleMode>()
        .map_err(|e| TilerError::BadRequest(e.to_string()))
}

/// Parse a colormap name (ASCII case-insensitive) into [`ColormapName`].
///
/// Delegates to [`std::str::FromStr`] on [`ColormapName`] and rejects unknown names with [`TilerError::BadRequest`].
pub fn parse_colormap(name: &str) -> Result<ColormapName, TilerError> {
    name.parse::<ColormapName>()
        .map_err(|e| TilerError::BadRequest(e.to_string()))
}

/// Parse an output format name (`"png"`, `"jpg"`, `"jpeg"`, `"webp"`, `"avif"`, `"jxl"`,
/// `"npy"`, `"tif"`, `"tiff"`, `"geotiff"`, `"auto"`, `"mvt"`, `"geojson"`) with default quality.
pub fn parse_output_format(name: &str) -> Result<TilerOutputFormat, TilerError> {
    parse_output_format_with_quality(name, None, None)
}

/// Parse a format with optional quality overrides. `jpeg_quality` controls JPEG
/// and AVIF. `webp_quality` controls WebP and JPEG XL (lossless JXL when absent).
pub fn parse_output_format_with_quality(
    name: &str,
    jpeg_quality: Option<u8>,
    webp_quality: Option<f32>,
) -> Result<TilerOutputFormat, TilerError> {
    let trimmed = name.trim();
    match trimmed.to_ascii_lowercase().as_str() {
        "auto" => Ok(TilerOutputFormat::Auto),
        "png" => Ok(TilerOutputFormat::Raster(OutputFormat::Png)),
        "jpg" | "jpeg" => Ok(TilerOutputFormat::Raster(OutputFormat::Jpeg {
            quality: jpeg_quality.unwrap_or(DEFAULT_JPEG_QUALITY),
        })),
        "webp" => Ok(TilerOutputFormat::Raster(OutputFormat::Webp {
            quality: Some(webp_quality.unwrap_or(DEFAULT_WEBP_QUALITY)),
        })),
        "avif" if cfg!(all(feature = "avif-encode", not(target_arch = "wasm32"))) => {
            Ok(TilerOutputFormat::Raster(OutputFormat::Avif {
                quality: jpeg_quality.unwrap_or(cogzilla_kernel::avif::DEFAULT_AVIF_QUALITY),
                speed: cogzilla_kernel::avif::DEFAULT_AVIF_SPEED,
            }))
        }
        "jxl" if crate::JXL_ENCODE_ENABLED => Ok(TilerOutputFormat::Raster(OutputFormat::jxl(
            webp_quality,
            webp_quality.is_none(),
        ))),
        "avif" => Err(TilerError::BadRequest(
            "avif requires the 'avif-encode' feature on a non-WASM target".into(),
        )),
        "jxl" => Err(TilerError::BadRequest(
            "jxl requires the 'jxl-encode' feature on a non-WASM target".into(),
        )),
        "npy" => Ok(TilerOutputFormat::Raster(OutputFormat::Npy)),
        "tif" | "tiff" | "geotiff" => Ok(TilerOutputFormat::GeoTiff(Default::default())),
        "mvt" => Ok(TilerOutputFormat::Mvt),
        "geojson" => Ok(TilerOutputFormat::GeoJson),
        other => Err(TilerError::BadRequest(format!(
            "unsupported output format '{other}'"
        ))),
    }
}

/// Resolve a SAR speckle filter name or alias using the authoritative [`crate::ALGORITHMS`]
/// registry, overlaying any explicit `window`, `looks`, or `to_db` overrides on the registry
/// defaults.
pub fn parse_speckle_algorithm(
    name: &str,
    window: Option<u8>,
    looks: Option<f32>,
    to_db: Option<bool>,
) -> Result<SpeckleAlgorithm, TilerError> {
    let trimmed = name.trim();
    let def = lookup_algorithm(trimmed).ok_or_else(|| {
        TilerError::BadRequest(format!("unsupported SAR speckle filter '{trimmed}'"))
    })?;
    resolve_speckle_from_def(def, window, looks, to_db).ok_or_else(|| {
        TilerError::BadRequest(format!("unsupported SAR speckle filter '{trimmed}'"))
    })
}

fn resolve_speckle_from_def(
    def: &AlgorithmDef,
    window_override: Option<u8>,
    looks_override: Option<f32>,
    to_db_override: Option<bool>,
) -> Option<SpeckleAlgorithm> {
    let mut default_window: Option<u8> = None;
    let mut default_looks: Option<f32> = None;
    let mut default_to_db: Option<bool> = None;
    for p in def.params {
        match (p.name, p.default) {
            ("window", ParamDefault::Int(v)) => default_window = u8::try_from(v).ok(),
            ("looks", ParamDefault::Float(v)) => default_looks = Some(v as f32),
            ("to_db", ParamDefault::Bool(v)) => default_to_db = Some(v),
            _ => {}
        }
    }
    let window = window_override.or(default_window)?;
    let looks = looks_override.or(default_looks)?;
    let to_db = to_db_override.or(default_to_db)?;
    def.id.to_speckle_algorithm(window, looks, to_db)
}

#[derive(Clone, Copy)]
enum OpTarget {
    Render,
    Read,
}

enum BoundOp<'a> {
    Algorithm(&'static AlgorithmDef),
    Speckle {
        bands_1based: Vec<u16>,
        algorithm: SpeckleAlgorithm,
        post: Option<SpectralExpr>,
    },
    Preset(SpectralExpr, DefaultBands),
    Exprs(Vec<ExprProgram>),
    Bands(&'a [u16]),
}

fn compile_scalar_part(
    raw: &str,
    target: OpTarget,
    bidx: &[u16],
    data_bands: DefaultBands,
) -> Result<ExprProgram, TilerError> {
    if let Some(preset) = resolve_expression_preset(raw) {
        preset_program(preset, bidx, data_bands)?.ok_or_else(|| match target {
            OpTarget::Read => TilerError::NotImplemented(format!(
                "multi-band spectral preset '{raw}' cannot be represented in ReadOpts; use into_render_plan() instead"
            )),
            OpTarget::Render => TilerError::BadRequest(format!(
                "multi-band spectral preset '{raw}' cannot be used inside a multi-expression list"
            )),
        })
    } else {
        compile_expr_cached(raw, ExprProgram::MAX_OPS)
    }
}

/// Canonical front-end rendering and reading options converted into [`RenderPlan`] or
/// [`ReadOpts`] via a single shared resolution path (#890).
#[derive(Debug, Clone)]
pub struct RenderOptions {
    /// Explicit 1-based band indices (`None` => auto-select 3-band RGB when `band_count >= 3`,
    /// else 1-band `[1]`).
    pub bands: Option<Vec<u16>>,
    /// Band-math expression, `;`-separated multi-expression, or preset (`ndvi`, `ndwi`, `nbr`,
    /// `db`, `sar_rgb`). When combined with a DEM/terrain `algorithm`, applied as pre-DEM math.
    pub expression: Option<String>,
    /// Named DEM, terrain, or SAR speckle algorithm resolved via [`lookup_algorithm`].
    pub algorithm: Option<String>,
    /// Canonical DEM / terrain parameters (overlaying [`DemParams::default`]).
    pub dem: DemParams,
    /// Optional speckle filter window size override (defaults to registry value).
    pub speckle_window: Option<u8>,
    /// Optional speckle filter equivalent number of looks override (defaults to registry value).
    pub speckle_looks: Option<f32>,
    /// Optional speckle filter linear-to-dB conversion override (defaults to registry value).
    pub speckle_to_db: Option<bool>,
    /// Optional `(min, max)` rescale window applied to single-band, expression, DEM, speckle,
    /// or uniformly across RGB channels.
    pub rescale: Option<(f32, f32)>,
    /// Optional per-channel `[(r_min, r_max), (g_min, g_max), (b_min, b_max)]` rescale for
    /// RGB, `ExprRgb`, or `SarRgb`.
    pub rescale_rgb: Option<[(f32, f32); 3]>,
    /// Optional colormap name (validated strictly via [`parse_colormap`]).
    pub colormap: Option<String>,
    /// Optional rio-color formula string (validated by parsing it as a [`ColorFormula`]).
    pub color_formula: Option<String>,
    /// Optional nodata override.
    pub nodata: Option<f64>,
    /// Apply TIFF scale/offset unscaling.
    pub unscale: bool,
    /// Optional resampling mode name (defaults to [`DEFAULT_RESAMPLE_MODE`]).
    pub resample: Option<String>,
    /// Optional output format name (defaults to `"png"`).
    pub format: Option<String>,
    /// Optional JPEG quality override (defaults to [`DEFAULT_JPEG_QUALITY`]).
    pub jpeg_quality: Option<u8>,
    /// Optional WebP quality override (defaults to [`DEFAULT_WEBP_QUALITY`]).
    pub webp_quality: Option<f32>,
    /// Whether to return/apply a validity mask (defaults to `true`).
    pub return_mask: bool,
    /// User-facing output buffer in pixels (defaults to `0`).
    pub buffer_px: u32,
    /// Orthorectification options (RPC / DEM URL).
    pub ortho: OrthoOptions,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            bands: None,
            expression: None,
            algorithm: None,
            dem: DemParams::default(),
            speckle_window: None,
            speckle_looks: None,
            speckle_to_db: None,
            rescale: None,
            rescale_rgb: None,
            colormap: None,
            color_formula: None,
            nodata: None,
            unscale: false,
            resample: None,
            format: None,
            jpeg_quality: None,
            webp_quality: None,
            return_mask: true,
            buffer_px: 0,
            ortho: OrthoOptions::default(),
        }
    }
}

impl RenderOptions {
    /// `data_bands` is asked only for an operation whose bands the request leaves out.
    fn bind_op(
        &self,
        target: OpTarget,
        data_bands: impl FnOnce() -> DefaultBands,
    ) -> Result<BoundOp<'_>, TilerError> {
        if let Some(bands) = &self.bands {
            let cap = match target {
                OpTarget::Read => usize::MAX,
                OpTarget::Render => crate::MAX_BIDX_BANDS,
            };
            crate::validate_bidx_selection(bands, cap).map_err(TilerError::BadRequest)?;
        }
        let expr_opt = self.expression.as_deref().map(str::trim);
        if let Some(alg_raw) = self
            .algorithm
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let def = lookup_algorithm(alg_raw)
                .ok_or_else(|| TilerError::BadRequest(format!("unknown algorithm '{alg_raw}'")))?;
            if let Some(algorithm) = resolve_speckle_from_def(
                def,
                self.speckle_window,
                self.speckle_looks,
                self.speckle_to_db,
            ) {
                let (bands_1based, post) = bind_speckle_inputs(
                    def.name,
                    self.bands.as_deref().unwrap_or(&[]),
                    data_bands(),
                    expr_opt,
                )?;
                return Ok(BoundOp::Speckle {
                    bands_1based,
                    algorithm,
                    post,
                });
            }
            return Ok(BoundOp::Algorithm(def));
        }

        if let Some(expr_raw) = expr_opt {
            let parts = split_expression_outputs(expr_raw, usize::MAX)?;
            if parts.len() == 1
                && let Some(preset) = resolve_expression_preset(parts[0])
            {
                return Ok(BoundOp::Preset(preset, data_bands()));
            }
            let data_bands = if parts.iter().any(|p| resolve_expression_preset(p).is_some()) {
                data_bands()
            } else {
                0.into()
            };
            let bidx = self.bands.as_deref().unwrap_or(&[]);
            let progs = parts
                .into_iter()
                .map(|p| compile_scalar_part(p, target, bidx, data_bands))
                .collect::<Result<Vec<_>, _>>()?;
            return Ok(BoundOp::Exprs(progs));
        }

        Ok(BoundOp::Bands(self.bands.as_deref().unwrap_or(&[])))
    }

    /// Resolve these options into a canonical [`RenderStyle`].
    ///
    /// `data_bands` is invoked lazily, only when the request does not itself say which bands to read.
    pub fn resolve_style<B: Into<DefaultBands>>(
        &self,
        data_bands: impl FnOnce() -> B,
    ) -> Result<RenderStyle, TilerError> {
        let explicit_colormap = self
            .colormap
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(parse_colormap)
            .transpose()?;
        self.resolve_style_with_colormap(data_bands, explicit_colormap)
    }

    /// Resolve a [`RenderStyle`] using a pre-parsed optional explicit [`ColormapName`],
    /// skipping string parsing of `self.colormap`.
    pub fn resolve_style_with_colormap<B: Into<DefaultBands>>(
        &self,
        data_bands: impl FnOnce() -> B,
        explicit_colormap: Option<ColormapName>,
    ) -> Result<RenderStyle, TilerError> {
        let data_bands = std::cell::LazyCell::new(|| data_bands().into());
        match self.bind_op(OpTarget::Render, || *data_bands)? {
            BoundOp::Algorithm(def) => {
                let band_1based = self
                    .bands
                    .as_deref()
                    .and_then(|b| b.first().copied())
                    .unwrap_or(1);
                if let Some(style) = resolve_dem_style(
                    def,
                    &self.dem,
                    band_1based,
                    self.expression
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty()),
                    self.rescale,
                    explicit_colormap,
                    DEFAULT_COLORMAP,
                )? {
                    return Ok(style);
                }
                Err(TilerError::BadRequest(format!(
                    "algorithm '{}' ({:?}) is not supported for tile rendering",
                    def.name, def.id
                )))
            }
            BoundOp::Speckle {
                bands_1based,
                algorithm,
                post,
            } => {
                let to_db = match algorithm {
                    SpeckleAlgorithm::Lee { to_db, .. }
                    | SpeckleAlgorithm::GammaMap { to_db, .. }
                    | SpeckleAlgorithm::RefinedLee { to_db, .. } => to_db,
                };
                let default_rescale = if to_db { (-25.0, 0.0) } else { (0.0, 1.0) };
                let (rmin, rmax) = self.rescale.unwrap_or(default_rescale);
                Ok(RenderStyle::Speckle {
                    bands_1based,
                    algorithm,
                    post,
                    rescale_min: [rmin; 3],
                    rescale_max: [rmax; 3],
                    colormap: explicit_colormap.unwrap_or(DEFAULT_COLORMAP),
                })
            }
            BoundOp::Preset(preset @ SpectralExpr::SarRgb, data_bands) => {
                if explicit_colormap.is_some() {
                    return Err(TilerError::BadRequest(
                        "colormap cannot be applied to multi-band or RGB output".into(),
                    ));
                }
                let bands = preset_bands(
                    preset.as_str(),
                    preset,
                    self.bands.as_deref().unwrap_or(&[]),
                    data_bands,
                )?;
                let [r, g, b] = self.rescale_rgb.unwrap_or(DEFAULT_SAR_RGB_RESCALE);
                Ok(RenderStyle::SarRgb {
                    bands_1based: [bands[0], bands[1]],
                    rescale_min: [r.0, g.0, b.0],
                    rescale_max: [r.1, g.1, b.1],
                })
            }
            BoundOp::Preset(preset, data_bands) => {
                let bidx = self.bands.as_deref().unwrap_or(&[]);
                let prog = preset_program(preset, bidx, data_bands)?.ok_or_else(|| {
                    TilerError::BadRequest(format!("unsupported spectral preset '{preset:?}'"))
                })?;
                Ok(RenderStyle::ExprVm {
                    prog,
                    rescale: self.rescale.unwrap_or_else(|| preset.default_rescale()),
                    colormap: explicit_colormap.unwrap_or(DEFAULT_COLORMAP),
                })
            }
            BoundOp::Exprs(mut progs) if progs.len() == 1 => Ok(RenderStyle::ExprVm {
                prog: progs
                    .pop()
                    .unwrap_or_else(|| unreachable!("checked len == 1")),
                rescale: self.rescale.unwrap_or(DEFAULT_EXPR_RESCALE),
                colormap: explicit_colormap.unwrap_or(DEFAULT_COLORMAP),
            }),
            BoundOp::Exprs(progs) => {
                if explicit_colormap.is_some() {
                    return Err(TilerError::BadRequest(
                        "colormap cannot be applied to multi-band or RGB output".into(),
                    ));
                }
                match <[ExprProgram; 3]>::try_from(progs) {
                    Ok(progs) => {
                        let (rescale_min, rescale_max) = self.rgb_rescale();
                        Ok(RenderStyle::ExprRgb {
                            progs,
                            rescale_min,
                            rescale_max,
                        })
                    }
                    Err(progs) => Ok(RenderStyle::ExprMulti { progs }),
                }
            }
            BoundOp::Bands(b) if !b.is_empty() => {
                if b.len() > 1 && explicit_colormap.is_some() {
                    return Err(TilerError::BadRequest(
                        "colormap cannot be applied to multi-band or RGB output".into(),
                    ));
                }
                Ok(if b.len() == 1 {
                    RenderStyle::SingleBand {
                        band_1based: b[0],
                        rescale: self.rescale.unwrap_or(DEFAULT_SINGLE_BAND_RESCALE),
                        colormap: explicit_colormap.unwrap_or(DEFAULT_COLORMAP),
                    }
                } else if b.len() == 3 {
                    let (rescale_min, rescale_max) = self.rgb_rescale();
                    RenderStyle::Rgb {
                        require_all_valid: false,
                        bands_1based: [b[0], b[1], b[2]],
                        rescale_min,
                        rescale_max,
                    }
                } else {
                    RenderStyle::MultiBand {
                        bands_1based: b.to_vec(),
                    }
                })
            }
            BoundOp::Bands(_) => {
                if explicit_colormap.is_none()
                    && let Some(bands_1based) = data_bands.first()
                {
                    let (rescale_min, rescale_max) = self.rgb_rescale();
                    Ok(RenderStyle::Rgb {
                        require_all_valid: false,
                        bands_1based,
                        rescale_min,
                        rescale_max,
                    })
                } else {
                    Ok(RenderStyle::SingleBand {
                        band_1based: 1,
                        rescale: self.rescale.unwrap_or(DEFAULT_SINGLE_BAND_RESCALE),
                        colormap: explicit_colormap.unwrap_or(DEFAULT_COLORMAP),
                    })
                }
            }
        }
    }

    /// Resolve these options into a complete [`RenderPlan`].
    pub fn into_render_plan<B: Into<DefaultBands>>(
        &self,
        data_bands: impl FnOnce() -> B,
    ) -> Result<RenderPlan, TilerError> {
        let explicit_colormap = self
            .colormap
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(parse_colormap)
            .transpose()?;
        let resample = match self
            .resample
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(r) => parse_resample_mode(r)?,
            None => DEFAULT_RESAMPLE_MODE,
        };
        self.into_render_plan_with_parsed(data_bands, explicit_colormap, resample)
    }

    /// Build a [`RenderPlan`] using pre-parsed `explicit_colormap` and `resample`, skipping
    /// repeated string parsing of `self.colormap` and `self.resample`.
    pub fn into_render_plan_with_parsed<B: Into<DefaultBands>>(
        &self,
        data_bands: impl FnOnce() -> B,
        explicit_colormap: Option<ColormapName>,
        resample: ResampleMode,
    ) -> Result<RenderPlan, TilerError> {
        let style = self.resolve_style_with_colormap(data_bands, explicit_colormap)?;
        let format = match self
            .format
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(fmt) => {
                parse_output_format_with_quality(fmt, self.jpeg_quality, self.webp_quality)?
            }
            None => TilerOutputFormat::Raster(OutputFormat::Png),
        };
        let color_formula = self
            .color_formula
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| {
                s.parse::<ColorFormula>()
                    .map_err(|e| TilerError::BadRequest(e.to_string()))
            })
            .transpose()?;

        let mut plan = RenderPlan::new(style, format);
        plan.resample = resample;
        plan.unscale = self.unscale;
        plan.nodata_override = self.nodata;
        plan.return_mask = self.return_mask;
        plan.buffer_px = self.buffer_px;
        plan.color_formula = color_formula;
        plan.ortho = self.ortho.clone();
        Ok(plan)
    }

    /// Resolve these options into [`ReadOpts`] for [`crate::DatasetReader::read`].
    pub fn into_read_opts(&self) -> Result<ReadOpts, TilerError> {
        self.into_read_opts_for(|| u16::MAX.into())
    }

    /// Resolve these options into [`ReadOpts`], supplying the dataset's default data bands so
    /// implicit spectral presets skip non-data (e.g. alpha) bands.
    pub fn into_read_opts_for(
        &self,
        data_bands: impl FnOnce() -> DefaultBands,
    ) -> Result<ReadOpts, TilerError> {
        let resample = match self
            .resample
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(r) => parse_resample_mode(r)?,
            None => DEFAULT_RESAMPLE_MODE,
        };
        let bands = match self.bind_op(OpTarget::Read, data_bands)? {
            BoundOp::Algorithm(def) => {
                return Err(TilerError::NotImplemented(format!(
                    "algorithm '{}' ({:?}) cannot be represented in ReadOpts; use into_render_plan() instead",
                    def.name, def.id
                )));
            }
            BoundOp::Speckle {
                bands_1based,
                algorithm,
                post,
            } => BandSelection::Speckle {
                bands_1based,
                algorithm,
                post,
            },
            BoundOp::Preset(preset, data_bands) => {
                let bidx = self.bands.as_deref().unwrap_or(&[]);
                BandSelection::Expr(preset_program(preset, bidx, data_bands)?.ok_or_else(|| {
                    TilerError::NotImplemented(format!(
                        "multi-band spectral preset '{}' cannot be represented in ReadOpts; use into_render_plan() instead",
                        self.expression.as_deref().unwrap_or("").trim()
                    ))
                })?)
            }
            BoundOp::Exprs(mut progs) if progs.len() == 1 => BandSelection::Expr(
                progs
                    .pop()
                    .unwrap_or_else(|| unreachable!("checked len == 1")),
            ),
            BoundOp::Exprs(progs) => BandSelection::ExprMulti(progs),
            BoundOp::Bands(b) if !b.is_empty() => BandSelection::Indices(b.to_vec()),
            BoundOp::Bands(_) => BandSelection::All,
        };

        Ok(ReadOpts {
            bands,
            resample,
            unscale: self.unscale,
            nodata_override: self.nodata,
            return_mask: self.return_mask,
            ortho: self.ortho.clone(),
        })
    }

    fn rgb_rescale(&self) -> ([f32; 3], [f32; 3]) {
        if let Some([r, g, b]) = self.rescale_rgb {
            ([r.0, g.0, b.0], [r.1, g.1, b.1])
        } else {
            let (rmin, rmax) = self.rescale.unwrap_or(DEFAULT_RGB_RESCALE);
            ([rmin; 3], [rmax; 3])
        }
    }
}

#[cfg(test)]
mod tests;
