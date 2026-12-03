//! Canonical [`RenderOptions`] builder and option parsers shared across `cogzilla-py`,
//! `cogzilla-wasm`, `cogzilla-ml`, and downstream callers (#890).
//!
//! All algorithm names, DEM defaults, speckle filter defaults, rescale windows, colormaps,
//! resampling modes, and output formats resolve through a single source of truth so front ends
//! cannot drift.

use cogzilla_kernel::{
    ColorFormula, ColormapName, ExprProgram, OutputFormat, ResampleMode, SpeckleAlgorithm,
    SpectralExpr,
};

use crate::algorithms::{AlgorithmDef, DemParams, ParamDefault, lookup_algorithm, resolve_dem_spec};
use crate::error::TilerError;
use crate::ortho::OrthoOptions;
use crate::plan::{BandSelection, ReadOpts, RenderPlan, RenderStyle, TilerOutputFormat};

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

/// Parse an output format name (`"png"`, `"jpg"`, `"jpeg"`, `"webp"`, `"npy"`, `"tif"`,
/// `"geotiff"`, `"auto"`, `"mvt"`, `"geojson"`) with canonical default encoding quality.
pub fn parse_output_format(name: &str) -> Result<TilerOutputFormat, TilerError> {
    parse_output_format_with_quality(name, None, None)
}

/// Parse an output format name with optional JPEG/WebP quality overrides.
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
    let def = lookup_algorithm(trimmed)
        .ok_or_else(|| TilerError::BadRequest(format!("unsupported SAR speckle filter '{trimmed}'")))?;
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

fn compile_single_expr(raw: &str) -> Result<(ExprProgram, (f32, f32)), TilerError> {
    if let Some(preset) = SpectralExpr::from_str_opt(raw) {
        let rescale = preset.default_rescale();
        if let Some(ops) = preset.to_ops() {
            let req = preset.required_bands();
            let prog =
                ExprProgram::from_pointwise_ops(ops.to_vec(), (1..=req as u16).collect(), 16);
            Ok((prog, rescale))
        } else {
            let prog = ExprProgram::compile("10*log10(max(b1,1e-6))")
                .map_err(|e| TilerError::BadRequest(format!("invalid expression '{raw}': {e}")))?;
            Ok((prog, (-20.0, 0.0)))
        }
    } else {
        let prog = ExprProgram::compile(raw)
            .map_err(|e| TilerError::BadRequest(format!("invalid expression '{raw}': {e}")))?;
        Ok((prog, DEFAULT_EXPR_RESCALE))
    }
}

fn compile_read_expr(raw: &str) -> Result<ExprProgram, TilerError> {
    if SpectralExpr::from_str_opt(raw).is_some_and(|preset| preset.to_ops().is_none()) {
        return Err(TilerError::NotImplemented(format!(
            "multi-band spectral preset '{raw}' cannot be represented in ReadOpts; use into_render_plan() instead"
        )));
    }
    Ok(compile_single_expr(raw)?.0)
}

fn resolve_speckle_bands(
    explicit_bands: Option<&[u16]>,
    default_single_band: u16,
    post: Option<SpectralExpr>,
) -> Vec<u16> {
    match explicit_bands {
        Some(b) if !b.is_empty() => b.to_vec(),
        _ => match post {
            Some(p) => (1..=p.required_bands() as u16).collect(),
            None => vec![default_single_band],
        },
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
    /// Optional rio-color formula string (validated via [`ColorFormula::parse`]).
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
    /// Resolve these options into a canonical [`RenderStyle`].
    ///
    /// `band_count` is invoked lazily only when neither `algorithm`, `expression`, nor explicit
    /// `bands` determines the band selection.
    pub fn resolve_style(
        &self,
        band_count: impl FnOnce() -> u16,
    ) -> Result<RenderStyle, TilerError> {
        let explicit_colormap = self
            .colormap
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(parse_colormap)
            .transpose()?;

        let expr_opt = self.expression.as_deref().map(str::trim);

        // 1. Named algorithm path (checked before standalone expression so
        //    `algorithm=hillshade&expression=b1*0.3048` attaches pre-DEM math instead of
        //    dropping the algorithm; #890).
        if let Some(alg_raw) = self
            .algorithm
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let def = lookup_algorithm(alg_raw)
                .ok_or_else(|| TilerError::BadRequest(format!("unknown algorithm '{alg_raw}'")))?;
            let band_1based = self
                .bands
                .as_deref()
                .and_then(|b| b.first().copied())
                .unwrap_or(1);

            if let Some((alg, defs)) = resolve_dem_spec(def.id, &self.dem) {
                let math = match expr_opt.filter(|s| !s.is_empty()) {
                    Some(raw) => Some(compile_single_expr(raw)?.0),
                    None => None,
                };
                if defs.is_direct_terrain {
                    return Ok(RenderStyle::Terrain {
                        band_1based,
                        algorithm: alg,
                        math,
                    });
                }
                let rescale = self.rescale.unwrap_or(defs.rescale);
                let colormap =
                    explicit_colormap.unwrap_or_else(|| defs.colormap.unwrap_or(DEFAULT_COLORMAP));
                return Ok(RenderStyle::Dem {
                    band_1based,
                    algorithm: alg,
                    rescale,
                    colormap,
                    math,
                });
            }

            if let Some(speckle) = resolve_speckle_from_def(
                def,
                self.speckle_window,
                self.speckle_looks,
                self.speckle_to_db,
            ) {
                let to_db = match speckle {
                    SpeckleAlgorithm::Lee { to_db, .. }
                    | SpeckleAlgorithm::GammaMap { to_db, .. }
                    | SpeckleAlgorithm::RefinedLee { to_db, .. } => to_db,
                };
                let default_rescale = if to_db { (-25.0, 0.0) } else { (0.0, 1.0) };
                let (rmin, rmax) = self.rescale.unwrap_or(default_rescale);
                let colormap = explicit_colormap.unwrap_or(DEFAULT_COLORMAP);
                let post = match expr_opt.filter(|s| !s.is_empty()) {
                    Some(raw) => Some(SpectralExpr::from_str_opt(raw).ok_or_else(|| {
                        TilerError::BadRequest(format!("unsupported post-speckle expression '{raw}'"))
                    })?),
                    None => None,
                };
                let bands_1based =
                    resolve_speckle_bands(self.bands.as_deref(), band_1based, post);
                return Ok(RenderStyle::Speckle {
                    bands_1based,
                    algorithm: speckle,
                    post,
                    rescale_min: [rmin; 3],
                    rescale_max: [rmax; 3],
                    colormap,
                });
            }

            return Err(TilerError::BadRequest(format!(
                "algorithm '{}' ({:?}) is not supported for tile rendering",
                def.name, def.id
            )));
        }

        // 2. Expression / preset path (`sar_rgb`, `ndvi`, `ndwi`, `nbr`, `db`, custom `ExprProgram`,
        //    or `;`-separated `ExprRgb` / `ExprMulti`).
        if let Some(expr_raw) = expr_opt {
            let parts: Vec<&str> = expr_raw
                .split(';')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect();
            if parts.is_empty() {
                return Err(TilerError::BadRequest("empty expression".into()));
            }
            if parts.len() == 1 {
                if parts[0].eq_ignore_ascii_case("sar_rgb") {
                    if explicit_colormap.is_some() {
                        return Err(TilerError::BadRequest(
                            "colormap cannot be applied to multi-band or RGB output".into(),
                        ));
                    }
                    let bands_1based = match self.bands.as_deref() {
                        Some(b) if b.len() >= 2 => [b[0], b[1]],
                        _ => [1, 2],
                    };
                    let [r, g, b] = self.rescale_rgb.unwrap_or(DEFAULT_SAR_RGB_RESCALE);
                    return Ok(RenderStyle::SarRgb {
                        bands_1based,
                        rescale_min: [r.0, g.0, b.0],
                        rescale_max: [r.1, g.1, b.1],
                    });
                }
                let (prog, default_rescale) = compile_single_expr(parts[0])?;
                let rescale = self.rescale.unwrap_or(default_rescale);
                let colormap = explicit_colormap.unwrap_or(DEFAULT_COLORMAP);
                return Ok(RenderStyle::ExprVm {
                    prog,
                    rescale,
                    colormap,
                });
            }
            if explicit_colormap.is_some() {
                return Err(TilerError::BadRequest(
                    "colormap cannot be applied to multi-band or RGB output".into(),
                ));
            }
            let mut progs = Vec::with_capacity(parts.len());
            for part in parts {
                progs.push(compile_single_expr(part)?.0);
            }
            if progs.len() == 3 {
                let (rescale_min, rescale_max) = self.rgb_rescale();
                let [p0, p1, p2]: [ExprProgram; 3] = progs
                    .try_into()
                    .unwrap_or_else(|_| unreachable!("checked len == 3"));
                return Ok(RenderStyle::ExprRgb {
                    progs: [p0, p1, p2],
                    rescale_min,
                    rescale_max,
                });
            }
            return Ok(RenderStyle::ExprMulti { progs });
        }

        // 3. Explicit band selection.
        if let Some(b) = self.bands.as_deref().filter(|b| !b.is_empty()) {
            if b.len() > 1 && explicit_colormap.is_some() {
                return Err(TilerError::BadRequest(
                    "colormap cannot be applied to multi-band or RGB output".into(),
                ));
            }
            return Ok(if b.len() == 1 {
                RenderStyle::SingleBand {
                    band_1based: b[0],
                    rescale: self.rescale.unwrap_or(DEFAULT_SINGLE_BAND_RESCALE),
                    colormap: explicit_colormap.unwrap_or(DEFAULT_COLORMAP),
                }
            } else if b.len() == 3 {
                let (rescale_min, rescale_max) = self.rgb_rescale();
                RenderStyle::Rgb {
                    bands_1based: [b[0], b[1], b[2]],
                    rescale_min,
                    rescale_max,
                }
            } else {
                RenderStyle::MultiBand {
                    bands_1based: b.to_vec(),
                }
            });
        }

        // 4. Default band selection: 3-band RGB when dataset has >= 3 bands and no explicit
        //    single-band colormap was requested; otherwise band 1 single-band.
        if explicit_colormap.is_none() && band_count() >= 3 {
            let (rescale_min, rescale_max) = self.rgb_rescale();
            Ok(RenderStyle::Rgb {
                bands_1based: [1, 2, 3],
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

    /// Resolve these options into a complete [`RenderPlan`].
    pub fn into_render_plan(
        &self,
        band_count: impl FnOnce() -> u16,
    ) -> Result<RenderPlan, TilerError> {
        let style = self.resolve_style(band_count)?;
        let format = match self
            .format
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(fmt) => parse_output_format_with_quality(fmt, self.jpeg_quality, self.webp_quality)?,
            None => TilerOutputFormat::Raster(OutputFormat::Png),
        };
        let resample = match self
            .resample
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(r) => parse_resample_mode(r)?,
            None => DEFAULT_RESAMPLE_MODE,
        };
        let color_formula = self
            .color_formula
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| ColorFormula::parse(s).map_err(TilerError::BadRequest))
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
        let resample = match self
            .resample
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(r) => parse_resample_mode(r)?,
            None => DEFAULT_RESAMPLE_MODE,
        };

        let expr_opt = self.expression.as_deref().map(str::trim);

        // 1. Named algorithm path (checked before standalone expression to match `resolve_style`
        //    precedence so DEM/terrain algorithms are never silently dropped into `Expr`).
        let bands = if let Some(alg_raw) = self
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
                let post = match expr_opt.filter(|s| !s.is_empty()) {
                    Some(raw) => Some(SpectralExpr::from_str_opt(raw).ok_or_else(|| {
                        TilerError::BadRequest(format!(
                            "unsupported post-speckle expression '{raw}'"
                        ))
                    })?),
                    None => None,
                };
                let bands_1based = resolve_speckle_bands(self.bands.as_deref(), 1, post);
                BandSelection::Speckle {
                    bands_1based,
                    algorithm,
                    post,
                }
            } else {
                return Err(TilerError::NotImplemented(format!(
                    "algorithm '{}' ({:?}) cannot be represented in ReadOpts; use into_render_plan() instead",
                    def.name, def.id
                )));
            }
        } else if let Some(expr_raw) = expr_opt {
            let parts: Vec<&str> = expr_raw
                .split(';')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect();
            if parts.is_empty() {
                return Err(TilerError::BadRequest("empty expression".into()));
            } else if parts.len() == 1 {
                BandSelection::Expr(compile_read_expr(parts[0])?)
            } else {
                let mut progs = Vec::with_capacity(parts.len());
                for p in parts {
                    progs.push(compile_read_expr(p)?);
                }
                BandSelection::ExprMulti(progs)
            }
        } else if let Some(b) = self.bands.as_deref().filter(|b| !b.is_empty()) {
            BandSelection::Indices(b.to_vec())
        } else {
            BandSelection::All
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
mod tests {
    use cogzilla_kernel::DemAlgorithm;

    use super::*;

    #[test]
    fn single_band_and_rgb_defaults() {
        let opts = RenderOptions::default();

        // 1-band dataset -> SingleBand with canonical (0, 255) + Grayscale + Bilinear + PNG.
        let plan1 = opts.into_render_plan(|| 1).unwrap();
        assert_eq!(plan1.resample, ResampleMode::Bilinear);
        assert!(matches!(
            plan1.format,
            TilerOutputFormat::Raster(OutputFormat::Png)
        ));
        match plan1.style {
            RenderStyle::SingleBand {
                band_1based,
                rescale,
                colormap,
            } => {
                assert_eq!(band_1based, 1);
                assert_eq!(rescale, (0.0, 255.0));
                assert_eq!(colormap, ColormapName::Grayscale);
            }
            other => panic!("expected SingleBand, got {other:?}"),
        }

        // 3-band dataset -> Rgb [1, 2, 3] with canonical (0, 255).
        let plan3 = opts.into_render_plan(|| 3).unwrap();
        match plan3.style {
            RenderStyle::Rgb {
                bands_1based,
                rescale_min,
                rescale_max,
            } => {
                assert_eq!(bands_1based, [1, 2, 3]);
                assert_eq!(rescale_min, [0.0; 3]);
                assert_eq!(rescale_max, [255.0; 3]);
            }
            other => panic!("expected Rgb, got {other:?}"),
        }

        // Explicit colormap on a 3-band dataset selects single-band with that colormap.
        let cmap_opts = RenderOptions {
            colormap: Some("viridis".into()),
            ..Default::default()
        };
        let plan_cmap = cmap_opts.into_render_plan(|| 3).unwrap();
        match plan_cmap.style {
            RenderStyle::SingleBand {
                band_1based,
                colormap,
                ..
            } => {
                assert_eq!(band_1based, 1);
                assert_eq!(colormap, ColormapName::Viridis);
            }
            other => panic!("expected SingleBand with explicit colormap, got {other:?}"),
        }
    }

    #[test]
    fn expression_presets_multi_expr_and_sar_rgb() {
        // Spectral preset NDVI uses preset default rescale (-1, 1) and Grayscale default colormap.
        let ndvi = RenderOptions {
            expression: Some("ndvi".into()),
            ..Default::default()
        }
        .into_render_plan(|| 4)
        .unwrap();
        match ndvi.style {
            RenderStyle::ExprVm {
                rescale, colormap, ..
            } => {
                assert_eq!(rescale, (-1.0, 1.0));
                assert_eq!(colormap, ColormapName::Grayscale);
            }
            other => panic!("expected ExprVm, got {other:?}"),
        }

        // 3 semicolon-separated expressions -> ExprRgb.
        let rgb_expr = RenderOptions {
            expression: Some("b4;b3;b2".into()),
            rescale: Some((0.0, 3000.0)),
            ..Default::default()
        }
        .into_render_plan(|| 4)
        .unwrap();
        match rgb_expr.style {
            RenderStyle::ExprRgb {
                rescale_min,
                rescale_max,
                ..
            } => {
                assert_eq!(rescale_min, [0.0; 3]);
                assert_eq!(rescale_max, [3000.0; 3]);
            }
            other => panic!("expected ExprRgb, got {other:?}"),
        }

        // 2 semicolon-separated expressions -> ExprMulti.
        let multi_expr = RenderOptions {
            expression: Some("b1+1;b2*2".into()),
            ..Default::default()
        }
        .into_render_plan(|| 2)
        .unwrap();
        match multi_expr.style {
            RenderStyle::ExprMulti { progs } => assert_eq!(progs.len(), 2),
            other => panic!("expected ExprMulti, got {other:?}"),
        }

        // SAR RGB preset -> SarRgb with canonical dB windows.
        let sar = RenderOptions {
            expression: Some("sar_rgb".into()),
            ..Default::default()
        }
        .into_render_plan(|| 2)
        .unwrap();
        match sar.style {
            RenderStyle::SarRgb {
                bands_1based,
                rescale_min,
                rescale_max,
            } => {
                assert_eq!(bands_1based, [1, 2]);
                assert_eq!(rescale_min, [-20.0, -28.0, 0.0]);
                assert_eq!(rescale_max, [0.0, -8.0, 14.0]);
            }
            other => panic!("expected SarRgb, got {other:?}"),
        }
    }

    #[test]
    fn dem_and_expression_compose_instead_of_dropping_algorithm() {
        let plan = RenderOptions {
            algorithm: Some("hillshade".into()),
            expression: Some("b1*0.3048".into()),
            ..Default::default()
        }
        .into_render_plan(|| 1)
        .unwrap();

        match plan.style {
            RenderStyle::Dem {
                band_1based,
                algorithm,
                rescale,
                colormap,
                math,
            } => {
                assert_eq!(band_1based, 1);
                assert_eq!(
                    algorithm,
                    DemAlgorithm::Hillshade {
                        azimuth_deg: 315.0,
                        altitude_deg: 45.0,
                        z_factor: 1.0,
                    }
                );
                assert_eq!(rescale, (0.0, 255.0));
                assert_eq!(colormap, ColormapName::from_str_opt("gray").unwrap());
                assert!(math.is_some(), "pre-DEM math expression must be preserved");
            }
            other => panic!("expected Dem with math, got {other:?}"),
        }

        // Direct terrain encoding (terrarium) preserves pre-DEM math too.
        let terrarium = RenderOptions {
            algorithm: Some("terrarium".into()),
            expression: Some("b1*0.3048".into()),
            ..Default::default()
        }
        .into_render_plan(|| 1)
        .unwrap();
        match terrarium.style {
            RenderStyle::Terrain { math, .. } => assert!(math.is_some()),
            other => panic!("expected Terrain, got {other:?}"),
        }
    }

    #[test]
    fn speckle_defaults_and_overrides() {
        let lee = RenderOptions {
            algorithm: Some("lee".into()),
            ..Default::default()
        }
        .into_render_plan(|| 1)
        .unwrap();
        match lee.style {
            RenderStyle::Speckle {
                algorithm,
                rescale_min,
                rescale_max,
                colormap,
                ..
            } => {
                assert_eq!(
                    algorithm,
                    SpeckleAlgorithm::Lee {
                        window: 7,
                        looks: 1.0,
                        to_db: false,
                    }
                );
                assert_eq!(rescale_min, [0.0; 3]);
                assert_eq!(rescale_max, [1.0; 3]);
                assert_eq!(colormap, ColormapName::Grayscale);
            }
            other => panic!("expected Speckle, got {other:?}"),
        }

        let db_lee = RenderOptions {
            algorithm: Some("refined-lee".into()),
            speckle_to_db: Some(true),
            speckle_window: Some(5),
            ..Default::default()
        }
        .into_render_plan(|| 1)
        .unwrap();
        match db_lee.style {
            RenderStyle::Speckle {
                algorithm,
                rescale_min,
                rescale_max,
                ..
            } => {
                assert_eq!(
                    algorithm,
                    SpeckleAlgorithm::RefinedLee {
                        window: 5,
                        looks: 1.0,
                        to_db: true,
                    }
                );
                assert_eq!(rescale_min, [-25.0; 3]);
                assert_eq!(rescale_max, [0.0; 3]);
            }
            other => panic!("expected Speckle, got {other:?}"),
        }
    }

    #[test]
    fn rejects_unknown_resample_colormap_format_and_empty_expr() {
        assert!(parse_resample_mode("bogus_filter").is_err());
        assert!(parse_colormap("not_a_cmap").is_err());
        assert!(parse_output_format("bmp").is_err());

        assert!(
            RenderOptions {
                resample: Some("bogus".into()),
                ..Default::default()
            }
            .into_render_plan(|| 1)
            .is_err()
        );
        assert!(
            RenderOptions {
                colormap: Some("not_a_cmap".into()),
                ..Default::default()
            }
            .into_render_plan(|| 1)
            .is_err()
        );
        assert!(
            RenderOptions {
                expression: Some("   ".into()),
                ..Default::default()
            }
            .into_render_plan(|| 1)
            .is_err()
        );
    }

    #[test]
    fn quality_and_color_formula_propagate() {
        let plan = RenderOptions {
            format: Some("jpeg".into()),
            jpeg_quality: Some(92),
            color_formula: Some("Gamma RGB 1.8".into()),
            resample: Some("lanczos".into()),
            unscale: true,
            nodata: Some(-9999.0),
            ..Default::default()
        }
        .into_render_plan(|| 3)
        .unwrap();

        assert!(matches!(
            plan.format,
            TilerOutputFormat::Raster(OutputFormat::Jpeg { quality: 92 })
        ));
        assert_eq!(plan.resample, ResampleMode::Lanczos);
        assert!(plan.unscale);
        assert_eq!(plan.nodata_override, Some(-9999.0));
        assert!(plan.color_formula.is_some());
    }

    #[test]
    fn into_read_opts_matches_render_options() {
        let opts = RenderOptions {
            expression: Some("b1+1;b2*2".into()),
            resample: Some("cubic".into()),
            unscale: true,
            nodata: Some(0.0),
            ..Default::default()
        };
        let ro = opts.into_read_opts().unwrap();
        assert_eq!(ro.resample, ResampleMode::Cubic);
        assert!(ro.unscale);
        assert_eq!(ro.nodata_override, Some(0.0));
        assert!(matches!(ro.bands, BandSelection::ExprMulti(ref v) if v.len() == 2));

        let speckle_ro = RenderOptions {
            algorithm: Some("gamma_map".into()),
            bands: Some(vec![1, 2]),
            ..Default::default()
        }
        .into_read_opts()
        .unwrap();
        assert!(matches!(
            speckle_ro.bands,
            BandSelection::Speckle {
                ref bands_1based,
                algorithm: SpeckleAlgorithm::GammaMap { window: 7, .. },
                post: None,
            } if bands_1based == &[1, 2]
        ));
    }

    #[test]
    fn into_read_opts_algorithm_precedence_and_unsupported_ops() {
        // DEM algorithm alone -> NotImplemented (cannot be represented in ReadOpts).
        let slope_err = RenderOptions {
            algorithm: Some("slope".into()),
            ..Default::default()
        }
        .into_read_opts()
        .unwrap_err();
        assert!(
            matches!(slope_err, TilerError::NotImplemented(_)),
            "expected NotImplemented for DEM algorithm, got {slope_err:?}"
        );

        // DEM algorithm + pre-DEM expression -> NotImplemented (algorithm checked before expression).
        let slope_expr_err = RenderOptions {
            algorithm: Some("slope".into()),
            expression: Some("b1*0.3048".into()),
            ..Default::default()
        }
        .into_read_opts()
        .unwrap_err();
        assert!(
            matches!(slope_expr_err, TilerError::NotImplemented(_)),
            "expected NotImplemented for DEM + expression, got {slope_expr_err:?}"
        );

        // Unknown algorithm -> BadRequest.
        let unknown_err = RenderOptions {
            algorithm: Some("unknown".into()),
            ..Default::default()
        }
        .into_read_opts()
        .unwrap_err();
        assert!(
            matches!(unknown_err, TilerError::BadRequest(_)),
            "expected BadRequest for unknown algorithm, got {unknown_err:?}"
        );

        // Speckle filter + compatible post-speckle SpectralExpr preserves both stages.
        let speckle_post = RenderOptions {
            algorithm: Some("gamma_map".into()),
            expression: Some("sar_rgb".into()),
            bands: Some(vec![1, 2]),
            ..Default::default()
        }
        .into_read_opts()
        .unwrap();
        assert!(matches!(
            speckle_post.bands,
            BandSelection::Speckle {
                ref bands_1based,
                algorithm: SpeckleAlgorithm::GammaMap { window: 7, .. },
                post: Some(SpectralExpr::SarRgb),
            } if bands_1based == &[1, 2]
        ));

        // Speckle filter + post-speckle preset with no explicit bands must default to
        // `required_bands()` identically in both `into_read_opts()` and `into_render_plan()`.
        let speckle_default_opts = RenderOptions {
            algorithm: Some("gamma_map".into()),
            expression: Some("sar_rgb".into()),
            ..Default::default()
        };
        let read_default = speckle_default_opts.into_read_opts().unwrap();
        let render_default = speckle_default_opts.into_render_plan(|| 2).unwrap();
        assert!(matches!(
            read_default.bands,
            BandSelection::Speckle {
                ref bands_1based,
                post: Some(SpectralExpr::SarRgb),
                ..
            } if bands_1based == &[1, 2]
        ));
        assert!(matches!(
            render_default.style,
            RenderStyle::Speckle {
                ref bands_1based,
                post: Some(SpectralExpr::SarRgb),
                ..
            } if bands_1based == &[1, 2]
        ));

        // Speckle filter + non-preset expression -> BadRequest (matches resolve_style).
        let bad_post_err = RenderOptions {
            algorithm: Some("gamma_map".into()),
            expression: Some("b1 + 1".into()),
            ..Default::default()
        }
        .into_read_opts()
        .unwrap_err();
        assert!(
            matches!(bad_post_err, TilerError::BadRequest(_)),
            "expected BadRequest for unsupported post-speckle expression, got {bad_post_err:?}"
        );

        // Standalone multi-band preset `sar_rgb` (or inside `;`-separated list) -> NotImplemented.
        for expr in ["sar_rgb", "sarrgb", "dualpol", "b1;sar_rgb"] {
            let err = RenderOptions {
                expression: Some(expr.into()),
                ..Default::default()
            }
            .into_read_opts()
            .unwrap_err();
            assert!(
                matches!(err, TilerError::NotImplemented(_)),
                "expected NotImplemented for expression '{expr}', got {err:?}"
            );
        }
    }
}
