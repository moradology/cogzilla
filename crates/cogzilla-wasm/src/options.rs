//! JavaScript/JSON option DTOs and canonical request builders backed by `cogzilla-tiler`.
//!
//! All algorithm names, parameter defaults, rescale windows, and colormaps come directly from
//! [`cogzilla_tiler::algorithms`] (`lookup_algorithm`, `DemParams`, `resolve_dem_spec`) and
//! [`cogzilla_catalog::pixel_selection::Selection::parse`] — zero duplicated default tables (#818).

use cogzilla_catalog::pixel_selection::Selection;
use cogzilla_kernel::{ColormapName, CurvatureKind, ResampleMode};
use cogzilla_tiler::{
    AlgorithmId, DEFAULT_RESAMPLE_MODE, DemParams, RenderOptions as TilerRenderOptions, RenderPlan,
    RenderStyle, parse_resample_mode, resolve_dem_spec,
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

/// Parse a resampling mode string via [`cogzilla_tiler::parse_resample_mode`]
/// (defaulting to [`DEFAULT_RESAMPLE_MODE`] when omitted).
pub fn parse_resample(s: Option<&str>) -> ResampleMode {
    s.and_then(|raw| parse_resample_mode(raw).ok())
        .unwrap_or(DEFAULT_RESAMPLE_MODE)
}

/// Parse a colormap name with an explicit fallback.
pub fn parse_colormap(s: Option<&str>, fallback: ColormapName) -> ColormapName {
    s.and_then(ColormapName::from_str_opt).unwrap_or(fallback)
}

/// Parse a mosaic pixel-selection string via [`cogzilla_catalog::pixel_selection::Selection::parse`].
pub fn parse_pixel_selection(s: Option<&str>) -> Option<Selection> {
    s.and_then(|raw| Selection::parse(&raw.trim().to_ascii_lowercase()))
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

fn non_empty_trimmed(opt: Option<&str>) -> Option<String> {
    opt.map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

fn to_tiler_options(opts: &RenderOptions) -> TilerRenderOptions {
    TilerRenderOptions {
        bands: opts.bidx.map(|b| vec![b]),
        expression: non_empty_trimmed(opts.expression.as_deref()),
        algorithm: non_empty_trimmed(opts.algorithm.as_deref()),
        dem: build_dem_params(opts),
        speckle_window: opts.window,
        speckle_looks: opts.looks,
        speckle_to_db: opts.to_db,
        rescale: opts.rescale.map(|[a, b]| (a, b)),
        rescale_rgb: opts
            .rescale_rgb
            .map(|[r, g, b]| [(r[0], r[1]), (g[0], g[1]), (b[0], b[1])]),
        colormap: non_empty_trimmed(opts.colormap_name.as_deref()),
        resample: non_empty_trimmed(opts.reproject.as_deref()),
        format: Some("png".to_string()),
        ..Default::default()
    }
}

/// Resolve [`RenderOptions`] into a canonical [`RenderStyle`] via [`cogzilla_tiler::RenderOptions`].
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
    to_tiler_options(opts)
        .resolve_style(|| total_bands)
        .map_err(|e| e.to_string())
}

/// Build a PNG [`RenderPlan`] from [`RenderOptions`] via [`cogzilla_tiler::RenderOptions`].
pub fn build_render_plan(
    opts: &RenderOptions,
    band_count: u16,
    multi_cog_count: usize,
) -> Result<RenderPlan, String> {
    let total_bands = if multi_cog_count > 1 {
        multi_cog_count as u16
    } else {
        band_count
    };
    to_tiler_options(opts)
        .into_render_plan(|| total_bands)
        .map_err(|e| e.to_string())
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
