//! JavaScript/JSON option DTOs and canonical request builders backed by `cogzilla-tiler`.
//!
//! All algorithm names, parameter defaults, rescale windows, and colormaps come directly from
//! [`cogzilla_tiler::algorithms`] (`lookup_algorithm`, `DemParams`, `resolve_dem_spec`) and
//! [`cogzilla_catalog::pixel_selection::Selection::parse`] — zero duplicated default tables (#818).

use cogzilla_catalog::pixel_selection::Selection;
use cogzilla_kernel::{
    ColormapName, CurvatureKind, ExprProgram, OutputFormat, ResampleMode, SpectralExpr,
};
use cogzilla_tiler::{
    AlgorithmId, BandRequest, DemParams, RenderPlan, RenderStyle, TilerOutputFormat,
    lookup_algorithm, resolve_dem_spec,
};
use cogzilla_tms::{GeoBox, lookup_tms};
use serde::{Deserialize, Serialize};

/// Per-tile rendering options serialized from JS as JSON.
#[derive(Debug, Default, Clone, Deserialize)]
#[serde(default)]
pub struct RenderOptions {
    /// Additional COG URLs for multi-COG band math (e.g. `[B08, B04]` for NDVI,
    /// `[VV, VH]` for `sar_rgb`, or multi-scene mosaics).
    pub extra_urls: Vec<String>,
    /// Named DEM or SAR algorithm resolved via [`cogzilla_tiler::lookup_algorithm`].
    pub algorithm: Option<String>,
    /// Expression or preset (`ndvi`, `ndwi`, `nbr`, `db`, `sar_rgb`, `(b1-b2)/(b1+b2)`).
    pub expression: Option<String>,
    /// Multi-scene mosaic pixel selection (`first`, `lowest`, `highest`, `mean`, `median`, `p25`, `medoid`).
    pub pixel_selection: Option<String>,
    /// Colormap name (`viridis`, `inferno`, `magma`, `terrain`, `rdylgn`, `rdbu_r`, `gray`, ...).
    pub colormap_name: Option<String>,
    /// Rescale `[min, max]`.
    pub rescale: Option<[f32; 2]>,
    /// Per-channel RGB rescale `[[r_min, r_max], [g_min, g_max], [b_min, b_max]]`.
    pub rescale_rgb: Option<[[f32; 2]; 3]>,
    /// Resampling filter (`nearest`, `bilinear`, `cubic`, `lanczos`).
    pub reproject: Option<String>,
    /// 1-based band index for single-band rendering (defaults to 1).
    pub bidx: Option<u16>,
    /// Optional TileMatrixSet identifier (defaults to `WebMercatorQuad`).
    pub tms: Option<String>,
    /// DEM parameters (overlaying [`DemParams::default`]).
    pub azimuth: Option<f32>,
    pub altitude: Option<f32>,
    pub z_factor: Option<f32>,
    pub blend_intensity: Option<f32>,
    pub multidirectional: Option<bool>,
    pub cast_shadows: Option<bool>,
    pub ambient_svf: Option<f32>,
    pub shadow_radius: Option<u8>,
    pub penumbra_deg: Option<f32>,
    pub curvature_kind: Option<String>,
    pub normalize: Option<bool>,
    pub radius: Option<u8>,
    pub radius_m: Option<f32>,
    pub interval: Option<f32>,
    pub contour_thickness: Option<u32>,
    pub contour_minz: Option<f32>,
    pub contour_maxz: Option<f32>,
    /// SAR speckle parameters.
    pub window: Option<u8>,
    pub looks: Option<f32>,
    pub to_db: Option<bool>,
}

/// Metadata returned by `open_cog()` to JS / MapLibre.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CogMetadata {
    pub bounds: [f64; 4],
    pub minzoom: u8,
    pub maxzoom: u8,
    pub width: u32,
    pub height: u32,
    pub bands: u16,
    pub dtype: String,
    pub epsg: u16,
}

/// Telemetry snapshot returned by `cache_stats()`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct WasmCacheStats {
    pub opened_cogs: usize,
    pub cached_blocks: usize,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub remote_bytes_fetched: u64,
    pub tiles_rendered: u64,
}

/// Per-tile Zarr rendering options serialized from JS as JSON.
#[derive(Debug, Default, Clone, Deserialize)]
#[serde(default)]
pub struct ZarrRenderOptions {
    /// Variable name inside the Zarr group (e.g. `temperature_2m`).
    pub variable: String,
    /// Optional dimension selectors (e.g. `["init_time=latest", "lead_time=first"]`
    /// or `["time=nearest::2026-01-01"]`).
    pub sel: Vec<String>,
    /// Colormap name (`viridis`, `inferno`, `magma`, `rdbu_r`, `coolwarm`, ...).
    pub colormap_name: Option<String>,
    /// Rescale `[min, max]`.
    pub rescale: Option<[f32; 2]>,
    /// Resampling filter (`nearest`, `bilinear`, `cubic`, `lanczos`).
    pub reproject: Option<String>,
    /// Optional TileMatrixSet identifier (defaults to `WebMercatorQuad`).
    pub tms: Option<String>,
}

/// Metadata returned by `open_zarr()` to JS / MapLibre.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ZarrMetadata {
    pub bounds: [f64; 4],
    pub minzoom: u8,
    pub maxzoom: u8,
    pub width: u32,
    pub height: u32,
    pub variable: String,
    pub dtype: String,
    pub time_steps: u64,
    pub selected_time_idx: u64,
}

/// Parse a resampling mode string (defaulting to [`ResampleMode::Bilinear`]).
pub fn parse_resample(s: Option<&str>) -> ResampleMode {
    match s.unwrap_or("bilinear").trim().to_ascii_lowercase().as_str() {
        "nearest" => ResampleMode::Nearest,
        "cubic" => ResampleMode::Cubic,
        "lanczos" => ResampleMode::Lanczos,
        "cubic_spline" | "cubicspline" => ResampleMode::CubicSpline,
        "average" => ResampleMode::Average,
        "mode" => ResampleMode::Mode,
        "gauss" => ResampleMode::Gauss,
        "rms" => ResampleMode::Rms,
        "min" => ResampleMode::Min,
        "max" => ResampleMode::Max,
        "med" | "median" => ResampleMode::Med,
        "q1" => ResampleMode::Q1,
        "q3" => ResampleMode::Q3,
        "sum" => ResampleMode::Sum,
        _ => ResampleMode::Bilinear,
    }
}

/// Parse a colormap name with an explicit fallback.
pub fn parse_colormap(s: Option<&str>, fallback: ColormapName) -> ColormapName {
    s.and_then(ColormapName::from_str_opt).unwrap_or(fallback)
}

/// Parse a mosaic pixel-selection string via [`cogzilla_catalog::pixel_selection::Selection::parse`].
pub fn parse_pixel_selection(s: Option<&str>) -> Option<Selection> {
    s.and_then(|raw| Selection::parse(raw.trim()))
}

/// Build canonical [`DemParams`] by overlaying only explicitly supplied [`RenderOptions`] fields
/// on top of [`DemParams::default`] (zero drifted local defaults; closes #818).
pub fn build_dem_params(opts: &RenderOptions) -> DemParams {
    let mut p = DemParams::default();
    if let Some(v) = opts.azimuth {
        p.azimuth = v;
        p.azimuth_param = Some(v);
    }
    if let Some(v) = opts.altitude {
        p.altitude = Some(v);
    }
    if let Some(v) = opts.z_factor {
        p.z_factor = v;
    }
    if let Some(v) = opts.blend_intensity {
        p.blend_intensity = v.clamp(0.0, 1.0);
    }
    if let Some(v) = opts.multidirectional {
        p.multidirectional = v;
    }
    if let Some(v) = opts.cast_shadows {
        p.cast_shadows = v;
    }
    if let Some(v) = opts.ambient_svf {
        p.ambient_svf = v;
    }
    if let Some(v) = opts.shadow_radius {
        p.shadow_radius = v;
    }
    if let Some(v) = opts.penumbra_deg {
        p.penumbra_deg = v;
    }
    if let Some(kind) = opts
        .curvature_kind
        .as_deref()
        .and_then(CurvatureKind::from_str_opt)
    {
        p.curvature_kind = kind;
    }
    if let Some(v) = opts.normalize {
        p.dem_normalize = v;
    }
    if let Some(v) = opts.radius {
        p.radius = Some(v);
    }
    if let Some(v) = opts.radius_m {
        p.tpi_radius_m = Some(v);
    }
    if let Some(v) = opts.interval {
        p.contour_increment = v;
    }
    if let Some(v) = opts.contour_thickness {
        p.contour_thickness = v;
    }
    if let Some(v) = opts.contour_minz {
        p.contour_minz = v;
    }
    if let Some(v) = opts.contour_maxz {
        p.contour_maxz = v;
    }
    if let Some([lo, hi]) = opts.rescale {
        p.minz_opt = Some(lo);
        p.maxz_opt = Some(hi);
    }
    p
}

/// Resolve a [`GeoBox`] for tile `(z, x, y)` in the requested TileMatrixSet (defaulting to
/// `WebMercatorQuad`).
pub fn resolve_tile_geobox(
    tms_id: Option<&str>,
    z: u8,
    x: u32,
    y: u32,
    tile_size: u32,
) -> Result<GeoBox, String> {
    let id = tms_id
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("WebMercatorQuad");
    let tms = lookup_tms(id).ok_or_else(|| format!("unknown TileMatrixSet '{id}'"))?;
    GeoBox::from_tms_tile(tms, z, x, y, Some(tile_size))
        .map_err(|e| format!("invalid tile ({z}/{x}/{y}) for TMS '{id}': {e}"))
}

/// Resolve [`RenderOptions`] into a canonical [`RenderStyle`] using [`cogzilla_tiler::algorithms`].
pub fn resolve_render_style(
    opts: &RenderOptions,
    band_count: u16,
    multi_cog_count: usize,
) -> Result<RenderStyle, String> {
    let total_bands = if multi_cog_count > 1 {
        multi_cog_count as u16
    } else {
        band_count
    };

    // 1. Expression / preset path (`sar_rgb`, `ndvi`, `ndwi`, `nbr`, `db`, or custom ExprProgram).
    if let Some(expr_raw) = opts.expression.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        if expr_raw.eq_ignore_ascii_case("sar_rgb") {
            let [r_rng, g_rng, b_rng] = opts
                .rescale_rgb
                .unwrap_or([[-20.0, 0.0], [-28.0, -8.0], [0.0, 14.0]]);
            return Ok(RenderStyle::SarRgb {
                bands_1based: [1, 2],
                rescale_min: [r_rng[0], g_rng[0], b_rng[0]],
                rescale_max: [r_rng[1], g_rng[1], b_rng[1]],
            });
        }
        let (prog, default_rescale) = if let Some(preset) = SpectralExpr::from_str_opt(expr_raw) {
            let rescale = preset.default_rescale();
            if let Some(ops) = preset.to_ops() {
                let req = preset.required_bands();
                (
                    ExprProgram::from_pointwise_ops(ops.to_vec(), (1..=req as u16).collect(), 16),
                    rescale,
                )
            } else {
                (
                    ExprProgram::compile("10*log10(max(b1,1e-6))")
                        .map_err(|e| format!("expression compile failed: {e}"))?,
                    (-20.0, 0.0),
                )
            }
        } else {
            let prog = ExprProgram::compile(expr_raw)
                .map_err(|e| format!("expression compile failed: {e}"))?;
            (prog, (-1.0, 1.0))
        };
        let rescale = opts
            .rescale
            .map(|[a, b]| (a, b))
            .unwrap_or(default_rescale);
        let colormap = parse_colormap(opts.colormap_name.as_deref(), ColormapName::Viridis);
        return Ok(RenderStyle::ExprVm {
            prog,
            rescale,
            colormap,
        });
    }

    // 2. Named algorithm path (authoritative `cogzilla_tiler::algorithms` registry).
    if let Some(alg_raw) = opts.algorithm.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        let def = lookup_algorithm(alg_raw)
            .ok_or_else(|| format!("unknown algorithm '{alg_raw}'"))?;
        let band_1based = opts.bidx.unwrap_or(1);

        let dem_params = build_dem_params(opts);
        if let Some((alg, defs)) = resolve_dem_spec(def.id, &dem_params) {
            if defs.is_direct_terrain {
                return Ok(RenderStyle::Terrain {
                    band_1based,
                    algorithm: alg,
                    math: None,
                });
            }
            let rescale = opts.rescale.map(|[a, b]| (a, b)).unwrap_or(defs.rescale);
            let default_cmap = defs.colormap.unwrap_or(ColormapName::Grayscale);
            let colormap = parse_colormap(opts.colormap_name.as_deref(), default_cmap);
            return Ok(RenderStyle::Dem {
                band_1based,
                algorithm: alg,
                rescale,
                colormap,
                math: None,
            });
        }

        let window = opts.window.unwrap_or(7);
        let looks = opts.looks.unwrap_or(1.0);
        let to_db = opts.to_db.unwrap_or(false);
        if let Some(speckle) = def.id.to_speckle_algorithm(window, looks, to_db) {
            let default_rescale = if to_db { (-25.0, 0.0) } else { (0.0, 1.0) };
            let (rmin, rmax) = opts.rescale.map(|[a, b]| (a, b)).unwrap_or(default_rescale);
            let colormap = parse_colormap(opts.colormap_name.as_deref(), ColormapName::Grayscale);
            return Ok(RenderStyle::Speckle {
                bands_1based: vec![band_1based],
                algorithm: speckle,
                post: None,
                rescale_min: [rmin; 3],
                rescale_max: [rmax; 3],
                colormap,
            });
        }

        return Err(format!(
            "algorithm '{}' ({:?}) is not supported in browser tile rendering",
            def.name, def.id
        ));
    }

    // 3. RGB (>=3 bands and no explicit colormap_name / single bidx) vs Single-Band.
    if total_bands >= 3 && opts.colormap_name.is_none() && opts.bidx.is_none() {
        let (rescale_min, rescale_max) = if let Some([r, g, b]) = opts.rescale_rgb {
            ([r[0], g[0], b[0]], [r[1], g[1], b[1]])
        } else {
            let (rmin, rmax) = opts.rescale.map(|[a, b]| (a, b)).unwrap_or((0.0, 255.0));
            ([rmin; 3], [rmax; 3])
        };
        return Ok(RenderStyle::Rgb {
            bands_1based: [1, 2, 3],
            rescale_min,
            rescale_max,
        });
    }

    let band_1based = opts.bidx.unwrap_or(1);
    let rescale = opts.rescale.map(|[a, b]| (a, b)).unwrap_or((0.0, 4400.0));
    let colormap = parse_colormap(opts.colormap_name.as_deref(), ColormapName::Viridis);
    Ok(RenderStyle::SingleBand {
        band_1based,
        rescale,
        colormap,
    })
}

/// Convert a [`RenderStyle`] into a [`BandRequest`] for [`cogzilla_tiler::MultiCogReader`] /
/// mixed-resolution multi-asset rendering.
pub fn render_style_to_band_request(style: &RenderStyle) -> Result<BandRequest, String> {
    match style {
        RenderStyle::SingleBand {
            band_1based,
            rescale,
            colormap,
        } => Ok(BandRequest::Single {
            band_1based: *band_1based,
            rescale: *rescale,
            colormap: *colormap,
        }),
        RenderStyle::Rgb {
            bands_1based,
            rescale_min,
            rescale_max,
        } => Ok(BandRequest::Rgb {
            bands_1based: *bands_1based,
            rescale_min: *rescale_min,
            rescale_max: *rescale_max,
        }),
        RenderStyle::Spectral {
            expr,
            bands_1based,
            rescale,
            colormap,
        } => Ok(BandRequest::Spectral {
            expr: *expr,
            bands_1based: *bands_1based,
            rescale: *rescale,
            colormap: *colormap,
        }),
        RenderStyle::SarRgb {
            bands_1based,
            rescale_min,
            rescale_max,
        } => Ok(BandRequest::SarRgb {
            bands_1based: *bands_1based,
            rescale_min: *rescale_min,
            rescale_max: *rescale_max,
        }),
        RenderStyle::ExprVm {
            prog,
            rescale,
            colormap,
        } => Ok(BandRequest::CustomExpr {
            prog: prog.clone(),
            rescale: *rescale,
            colormap: *colormap,
        }),
        RenderStyle::Dem {
            band_1based,
            algorithm,
            rescale,
            colormap,
            math,
        } => Ok(BandRequest::Dem {
            band_1based: *band_1based,
            algorithm: *algorithm,
            rescale: *rescale,
            colormap: *colormap,
            math: math.clone(),
        }),
        RenderStyle::Terrain {
            band_1based,
            algorithm,
            math,
        } => Ok(BandRequest::Terrain {
            band_1based: *band_1based,
            algorithm: *algorithm,
            math: math.clone(),
        }),
        RenderStyle::Speckle {
            bands_1based,
            algorithm,
            post,
            rescale_min,
            rescale_max,
            colormap,
        } => Ok(BandRequest::Speckle {
            bands_1based: bands_1based.clone(),
            algorithm: *algorithm,
            post: *post,
            rescale_min: *rescale_min,
            rescale_max: *rescale_max,
            colormap: *colormap,
        }),
        other => Err(format!("unsupported multi-COG render style: {other:?}")),
    }
}

/// Build a PNG [`RenderPlan`] from [`RenderOptions`].
pub fn build_render_plan(
    opts: &RenderOptions,
    band_count: u16,
    multi_cog_count: usize,
) -> Result<RenderPlan, String> {
    let style = resolve_render_style(opts, band_count, multi_cog_count)?;
    let mut plan = RenderPlan::new(style, TilerOutputFormat::Raster(OutputFormat::Png));
    plan.resample = parse_resample(opts.reproject.as_deref());
    Ok(plan)
}

/// Inspect `sel` entries for `dim=latest` and `dim=first` shorthands, separating them from
/// standard `cogzilla_zarr::parse_sel_params` selectors.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ParsedWasmZarrSel {
    pub latest_dims: Vec<String>,
    pub first_dims: Vec<String>,
    pub explicit_sel: Vec<String>,
}

pub fn split_zarr_sel_shorthands(sel: &[String]) -> ParsedWasmZarrSel {
    let mut out = ParsedWasmZarrSel::default();
    for entry in sel {
        if let Some((dim, val)) = entry.split_once('=') {
            let v = val.trim();
            if v.eq_ignore_ascii_case("latest") {
                out.latest_dims.push(dim.trim().to_string());
                continue;
            }
            if v.eq_ignore_ascii_case("first") {
                out.first_dims.push(dim.trim().to_string());
                continue;
            }
        }
        out.explicit_sel.push(entry.clone());
    }
    out
}

/// Check whether `id` is a DEM algorithm supported by [`resolve_dem_spec`].
pub fn is_dem_algorithm_id(id: AlgorithmId) -> bool {
    resolve_dem_spec(id, &DemParams::default()).is_some()
}
