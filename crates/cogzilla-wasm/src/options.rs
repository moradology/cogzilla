//! JavaScript/JSON option DTOs and canonical request builders backed by `cogzilla-tiler`.
//!
//! All algorithm names, parameter defaults, rescale windows, colormaps, resampling modes, and
//! pixel-selection methods come directly from [`cogzilla_tiler::algorithms`] (`lookup_algorithm`,
//! `DemParams`, `resolve_dem_spec`) and the canonical `std::str::FromStr` implementations
//! re-exported by `cogzilla_tiler` — zero duplicated default tables or hand-rolled parsers
//! (#818, #973).

#[cfg(feature = "mosaic")]
use cogzilla_tiler::Selection;
use cogzilla_tiler::output::DefaultBands;
use cogzilla_tiler::{
    AlgorithmId, ColormapName, ColormapSpace, CurvatureKind, CustomColormapLookup,
    DEFAULT_RESAMPLE_MODE, DemParams, GeoBox, RenderOptions as TilerRenderOptions, RenderPlan,
    RenderStyle, ResampleMode, lookup_tms, resolve_dem_spec,
};
use serde::{Deserialize, Serialize};

/// Single 1-based band index (`2`) or multi-band list (`[4, 3, 2]`) accepted by `bidx`/`bands`.
#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
#[serde(untagged)]
pub enum BandIndexInput {
    Single(u16),
    Multiple(Vec<u16>),
}

impl BandIndexInput {
    pub fn into_vec(self) -> Vec<u16> {
        match self {
            Self::Single(b) => vec![b],
            Self::Multiple(v) => v,
        }
    }
}

/// Deserialize an optional TiTiler-style custom JSON colormap from:
/// - `null` / omitted -> `None`
/// - a JSON string (trimmed; blank string or empty JSON object `"{}"` / array `"[]"` -> `None`)
/// - a raw JSON object (`{"1":[255,0,0,255]}`) or interval array (`[[[0,10],[255,0,0,255]]]`),
///   normalized to its compact JSON string representation so JS callers do not need to
///   double-encode with `JSON.stringify(...)` (empty `{}` or `[]` -> `None`).
fn deserialize_opt_custom_colormap<'de, D>(deserializer: D) -> Result<Option<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let val = Option::<serde_json::Value>::deserialize(deserializer)?;
    match val {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return Ok(None);
            }
            if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(trimmed) {
                match parsed {
                    serde_json::Value::Object(m) if m.is_empty() => return Ok(None),
                    serde_json::Value::Array(a) if a.is_empty() => return Ok(None),
                    _ => {}
                }
            }
            Ok(Some(trimmed.to_string()))
        }
        Some(serde_json::Value::Object(m)) if m.is_empty() => Ok(None),
        Some(serde_json::Value::Array(a)) if a.is_empty() => Ok(None),
        Some(v @ (serde_json::Value::Object(_) | serde_json::Value::Array(_))) => {
            serde_json::to_string(&v)
                .map(Some)
                .map_err(serde::de::Error::custom)
        }
        Some(other) => Err(serde::de::Error::custom(format!(
            "custom_colormap must be a JSON string, object, or interval array (got {other})"
        ))),
    }
}

/// Deserialize an optional `nodata` override from a JSON number (`0`, `-9999.5`), `null`, or
/// string matching the server's `parse_nodata_value` rules (finite numeric strings like `"0"` /
/// `"-9999.5"`, or case-insensitive `"nan"`, `"inf"`, `"+inf"`, `"-inf"`).
///
/// Note: in JS, `JSON.stringify({ nodata: NaN })` and `Infinity` serialize to `null` (no
/// override); pass `"nan"` / `"inf"` / `"-inf"` strings instead.
pub(crate) fn deserialize_opt_nodata<'de, D>(deserializer: D) -> Result<Option<f64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct OptNodataVisitor;

    impl<'de> serde::de::Visitor<'de> for OptNodataVisitor {
        type Value = Option<f64>;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str(
                "a finite number, null, numeric string, or one of \"nan\", \"inf\", \"+inf\", \"-inf\"",
            )
        }

        fn visit_none<E>(self) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_unit<E>(self) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_some<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
        where
            D: serde::Deserializer<'de>,
        {
            deserializer.deserialize_any(self)
        }

        fn visit_f64<E>(self, v: f64) -> Result<Self::Value, E> {
            Ok(Some(v))
        }

        fn visit_i64<E>(self, v: i64) -> Result<Self::Value, E> {
            Ok(Some(v as f64))
        }

        fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E> {
            Ok(Some(v as f64))
        }

        fn visit_str<E>(self, v: &str) -> Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            cogzilla_tiler::parse_nodata_value(v).map(Some).map_err(|_| {
                E::custom(format!(
                    "invalid nodata string {v:?}; expected a finite number or \"nan\", \"inf\", \"+inf\", \"-inf\""
                ))
            })
        }
    }

    deserializer.deserialize_option(OptNodataVisitor)
}

/// Per-tile rendering options serialized from JS as JSON.
#[derive(Debug, Default, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RenderOptions {
    /// Additional COG URLs for multi-COG band math (e.g. `[B08, B04]` for NDVI,
    /// `[VV, VH]` for `sar_rgb`, or multi-scene mosaics).
    pub extra_urls: Vec<String>,
    /// Named DEM or SAR algorithm resolved via [`cogzilla_tiler::lookup_algorithm`].
    pub algorithm: Option<String>,
    /// Expression or preset (`ndvi`, `ndwi`, `nbr`, `db`, `sar_rgb`, `(b1-b2)/(b1+b2)`).
    pub expression: Option<String>,
    #[cfg(feature = "mosaic")]
    /// Multi-scene mosaic pixel selection (`first`, `lowest`, `highest`, `mean`, `median`, `p25`, `medoid`).
    pub pixel_selection: Option<String>,
    /// Colormap name (`viridis`, `inferno`, `magma`, `terrain`, `rdylgn`, `rdbu_r`, `gray`, ...).
    #[serde(alias = "colormap")]
    pub colormap_name: Option<String>,
    /// Optional TiTiler-style custom JSON colormap (JSON string, discrete object `{"1":[255,0,0,255]}`, or interval array).
    #[serde(deserialize_with = "deserialize_opt_custom_colormap")]
    pub custom_colormap: Option<String>,
    /// Rescale `[min, max]`.
    pub rescale: Option<[f32; 2]>,
    /// Per-channel RGB rescale `[[r_min, r_max], [g_min, g_max], [b_min, b_max]]`.
    pub rescale_rgb: Option<[[f32; 2]; 3]>,
    /// Resampling filter (`nearest`, `bilinear`, `cubic`, `cubic_spline`, `lanczos`, `average`,
    /// `mode`, `gauss`, `rms`, `min`, `max`, `med`, `q1`, `q3`, `sum`, plus canonical aliases).
    /// Canonical JSON key is `resampling`; legacy spellings `reproject` and `resample` are
    /// accepted as backwards-compatible aliases (#973).
    #[serde(rename = "resampling", alias = "reproject", alias = "resample")]
    pub reproject: Option<String>,
    /// 1-based band index (`2`) or list (`[4, 3, 2]`) for band selection (defaults to 1 or RGB).
    #[serde(alias = "bands")]
    pub bidx: Option<BandIndexInput>,
    /// Optional `rio-color` formula string (e.g. `"Gamma RGB 1.5 Saturation 1.2"`).
    pub color_formula: Option<String>,
    /// Optional nodata override value (number, numeric string, or `"nan"` / `"inf"` / `"+inf"` / `"-inf"`).
    /// Note: JS `JSON.stringify({ nodata: NaN })` serializes to `null`; pass `"nan"` instead.
    #[serde(deserialize_with = "deserialize_opt_nodata")]
    pub nodata: Option<f64>,
    /// Apply TIFF `GDAL_SCALE` / `GDAL_OFFSET` unscaling before rescale/expression.
    pub unscale: bool,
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
    #[serde(alias = "dem_normalize")]
    pub normalize: Option<bool>,
    pub radius: Option<u8>,
    #[serde(alias = "tpi_radius_m")]
    pub radius_m: Option<f32>,
    #[serde(alias = "contour_increment", alias = "increment")]
    pub interval: Option<f32>,
    pub contour_thickness: Option<u32>,
    pub contour_minz: Option<f32>,
    pub contour_maxz: Option<f32>,
    /// Elevation `terrarium` / `terrainrgb` write where the DEM has no sample.
    pub nodata_height: Option<f32>,
    /// SAR speckle parameters.
    #[serde(alias = "speckle_window")]
    pub window: Option<u8>,
    #[serde(alias = "speckle_looks")]
    pub looks: Option<f32>,
    #[serde(alias = "speckle_to_db")]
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
    #[serde(default)]
    pub compressed_cache_bytes: usize,
    #[serde(default)]
    pub compressed_cache_cap: usize,
    #[serde(default)]
    pub compressed_cache_hits: u64,
}

#[cfg(feature = "zarr")]
/// Per-tile Zarr rendering options serialized from JS as JSON.
#[derive(Debug, Default, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ZarrRenderOptions {
    /// Variable name inside the Zarr group (e.g. `temperature_2m`).
    pub variable: String,
    /// Optional dimension selectors (e.g. `["init_time=latest", "lead_time=first"]`
    /// or `["time=nearest::2026-01-01"]`).
    pub sel: Vec<String>,
    /// Colormap name (`viridis`, `inferno`, `magma`, `rdbu_r`, `coolwarm`, ...).
    #[serde(alias = "colormap")]
    pub colormap_name: Option<String>,
    /// Rescale `[min, max]`.
    pub rescale: Option<[f32; 2]>,
    /// Resampling filter (`nearest`, `bilinear`, `cubic`, `cubic_spline`, `lanczos`, `average`,
    /// `mode`, `gauss`, `rms`, `min`, `max`, `med`, `q1`, `q3`, `sum`, plus canonical aliases).
    /// Canonical JSON key is `resampling`; legacy spellings `reproject` and `resample` are
    /// accepted as backwards-compatible aliases (#973).
    #[serde(rename = "resampling", alias = "reproject", alias = "resample")]
    pub reproject: Option<String>,
    /// Optional TileMatrixSet identifier (defaults to `WebMercatorQuad`).
    pub tms: Option<String>,
    /// Optional nodata override value (number, numeric string, or `"nan"` / `"inf"` / `"+inf"` / `"-inf"`).
    /// Note: JS `JSON.stringify({ nodata: NaN })` serializes to `null`; pass `"nan"` instead.
    #[serde(deserialize_with = "deserialize_opt_nodata")]
    pub nodata: Option<f64>,
    /// Apply CF `scale_factor` / `add_offset` unpacking before rescaling.
    pub unscale: bool,
    /// Optional TiTiler-style custom JSON colormap (JSON string, discrete object, or interval array).
    #[serde(deserialize_with = "deserialize_opt_custom_colormap")]
    pub custom_colormap: Option<String>,
    /// Two `(U, V)` variable names for vector-field algorithms (`wind_barbs`, `quiver`,
    /// `divergence`, `vorticity`, `shear_strain`, `wind_png`).
    pub variables: Vec<String>,
    /// Optional vector-field algorithm name (`wind_barbs`, `quiver`, `divergence`, `vorticity`,
    /// `shear_strain`, `wind_png`).
    pub algorithm: Option<String>,
    /// `(U, V)` reference frame (`auto`, `earth`, or `grid`).
    pub uv_frame: Option<String>,
    /// Wind speed units for `wind_barbs` (`m/s`, `kt`, `km/h`, `mph`).
    pub units: Option<String>,
    /// Glyph lattice spacing in pixels (`wind_barbs`, `quiver`).
    pub spacing: Option<u32>,
    /// Glyph stroke width in pixels (`wind_barbs`, `quiver`).
    pub line_width: Option<f32>,
    /// Arrow length scale in pixels per unit speed (`quiver`).
    pub scale: Option<f32>,
}

/// Options for Cesium Quantized-Mesh 1.0 (`.terrain`) tile rendering.
#[cfg(feature = "vector")]
#[derive(Debug, Default, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TerrainTileOptions {
    /// Tile row addressing (`xyz` or `tms`; defaults to `xyz`).
    pub scheme: Option<String>,
    /// Elevation lattice size per side (`17`, `33`, `65`, `129`, or `257`; defaults to `65`).
    pub grid_size: Option<u32>,
    /// Martini RTIN max geometric error in metres (`0` = full lattice; defaults to `1.0`).
    pub mesh_error: Option<f32>,
    /// 1-based elevation band index (defaults to `1`).
    pub bidx: Option<u16>,
    /// Optional nodata override value.
    #[serde(deserialize_with = "deserialize_opt_nodata")]
    pub nodata: Option<f64>,
    /// Apply TIFF `GDAL_SCALE` / `GDAL_OFFSET` unscaling.
    pub unscale: bool,
}

/// Options for observer-centred R2 geodesic viewshed computation over a DEM COG.
#[cfg(feature = "vector")]
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ViewshedOptions {
    /// Observer longitude in WGS84 degrees.
    pub lon: f64,
    /// Observer latitude in WGS84 degrees.
    pub lat: f64,
    /// Maximum sightline radius in metres (`(0, 200_000]`).
    #[serde(alias = "radius_m", alias = "max_distance")]
    pub radius: f64,
    /// Output width in pixels (`2..=1024`; defaults to `256`).
    #[serde(default)]
    pub width: Option<u32>,
    /// Output height in pixels (`2..=1024`; defaults to `256`).
    #[serde(default)]
    pub height: Option<u32>,
    /// Observer height above ground in metres (defaults to `1.7`).
    #[serde(default)]
    pub observer_height: Option<f64>,
    /// Target height above ground in metres (defaults to `0.0`).
    #[serde(default)]
    pub target_height: Option<f64>,
    /// Atmospheric refraction coefficient `k` (defaults to `0.13`).
    #[serde(default)]
    pub refraction: Option<f64>,
    /// 1-based elevation band index (defaults to `1`).
    #[serde(default)]
    pub bidx: Option<u16>,
    /// Optional nodata override value.
    #[serde(default, deserialize_with = "deserialize_opt_nodata")]
    pub nodata: Option<f64>,
    /// Apply TIFF `GDAL_SCALE` / `GDAL_OFFSET` unscaling.
    #[serde(default)]
    pub unscale: bool,
}

/// Resolved selection for one non-spatial Zarr dimension (`#1337`).
#[cfg(feature = "zarr")]
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ResolvedDimSelection {
    pub index: u64,
    pub label: String,
}

#[cfg(feature = "zarr")]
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
    #[serde(default)]
    pub selection: std::collections::BTreeMap<String, ResolvedDimSelection>,
}

/// Parse a resampling mode string via the canonical [`ResampleMode`] `FromStr` implementation
/// (defaulting to [`DEFAULT_RESAMPLE_MODE`] when omitted or blank).
///
/// Returns an error on unrecognized resampling mode names instead of silently falling back.
pub fn parse_resample(s: Option<&str>) -> Result<ResampleMode, String> {
    Ok(parse_opt(s)?.unwrap_or(DEFAULT_RESAMPLE_MODE))
}

fn parse_opt<T: std::str::FromStr<Err: ToString>>(s: Option<&str>) -> Result<Option<T>, String> {
    non_empty_trimmed(s)
        .map(|raw| raw.parse().map_err(|e: T::Err| e.to_string()))
        .transpose()
}

/// Parse an optional colormap name via the canonical [`ColormapName`] `FromStr` implementation.
///
/// Returns `Ok(None)` when omitted or blank, and an error on unrecognized colormap names.
pub(crate) fn parse_opt_colormap(s: Option<&str>) -> Result<Option<ColormapName>, String> {
    parse_opt(s)
}

/// Parse a colormap name via the canonical [`ColormapName`] `FromStr` implementation,
/// with an explicit fallback when omitted or blank.
///
/// Returns an error on unrecognized colormap names instead of silently falling back.
pub fn parse_colormap(s: Option<&str>, fallback: ColormapName) -> Result<ColormapName, String> {
    Ok(parse_opt_colormap(s)?.unwrap_or(fallback))
}

#[cfg(feature = "mosaic")]
/// Parse a mosaic pixel-selection string via the canonical [`Selection`] `FromStr` implementation.
///
/// Returns `Ok(None)` when omitted or blank, and an error on unrecognized values instead of
/// silently ignoring them.
pub fn parse_pixel_selection(s: Option<&str>) -> Result<Option<Selection>, String> {
    parse_opt(s)
}

/// Build canonical [`DemParams`] by overlaying only explicitly supplied [`RenderOptions`] fields
/// on top of [`DemParams::default`] (zero drifted local defaults; closes #818).
pub fn build_dem_params(opts: &RenderOptions) -> DemParams {
    let mut p = DemParams::default();
    if let Some(v) = opts.azimuth {
        p.azimuth = v;
        p.azimuth_param = Some(v);
    }
    p.altitude = opts.altitude.or(p.altitude);
    p.z_factor = opts.z_factor.unwrap_or(p.z_factor);
    if let Some(v) = opts.blend_intensity {
        p.blend_intensity = v.clamp(0.0, 1.0);
    }
    p.multidirectional = opts.multidirectional.unwrap_or(p.multidirectional);
    p.cast_shadows = opts.cast_shadows.unwrap_or(p.cast_shadows);
    p.ambient_svf = opts.ambient_svf.unwrap_or(p.ambient_svf);
    p.shadow_radius = opts.shadow_radius.unwrap_or(p.shadow_radius);
    p.penumbra_deg = opts.penumbra_deg.unwrap_or(p.penumbra_deg);
    if let Some(kind) = opts
        .curvature_kind
        .as_deref()
        .map(str::trim)
        .and_then(|raw| raw.parse::<CurvatureKind>().ok())
    {
        p.curvature_kind = kind;
    }
    p.dem_normalize = opts.normalize.unwrap_or(p.dem_normalize);
    p.radius = opts.radius.or(p.radius);
    p.tpi_radius_m = opts.radius_m.or(p.tpi_radius_m);
    p.contour_increment = opts.interval.unwrap_or(p.contour_increment);
    p.contour_thickness = opts.contour_thickness.unwrap_or(p.contour_thickness);
    p.contour_minz = opts.contour_minz.unwrap_or(p.contour_minz);
    p.contour_maxz = opts.contour_maxz.unwrap_or(p.contour_maxz);
    if let Some(v) = opts.nodata_height.filter(|h| h.is_finite()) {
        p.nodata_height = Some(v);
    }
    if let Some([lo, hi]) = opts.rescale {
        p.minz_opt = Some(lo);
        p.maxz_opt = Some(hi);
    }
    p
}

/// Resolve a [`cogzilla_tiler::TmsDef`] by identifier (defaulting to `WebMercatorQuad` when
/// omitted or blank).
pub fn resolve_tms_def(tms_id: Option<&str>) -> Result<&'static cogzilla_tiler::TmsDef, String> {
    let id = non_empty_trimmed(tms_id).unwrap_or("WebMercatorQuad");
    lookup_tms(id).ok_or_else(|| format!("unknown TileMatrixSet '{id}'"))
}

/// Resolve a [`GeoBox`] for tile `(z, x, y)` against a pre-resolved [`cogzilla_tiler::TmsDef`].
pub fn resolve_tile_geobox_with_tms(
    tms: &cogzilla_tiler::TmsDef,
    z: u8,
    x: u32,
    y: u32,
    tile_size: u32,
) -> Result<GeoBox, String> {
    GeoBox::from_tms_tile(tms, z, x, y, Some(tile_size))
        .map_err(|e| format!("invalid tile ({z}/{x}/{y}) for TMS '{}': {e}", tms.id))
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
    let tms = resolve_tms_def(tms_id)?;
    resolve_tile_geobox_with_tms(tms, z, x, y, tile_size)
}

pub(crate) fn non_empty_trimmed(opt: Option<&str>) -> Option<&str> {
    opt.map(str::trim).filter(|s| !s.is_empty())
}

#[cfg(test)]
fn to_tiler_options(opts: &RenderOptions) -> Result<TilerRenderOptions, String> {
    to_tiler_options_inner(opts, true, true)
}

fn to_tiler_options_inner(
    opts: &RenderOptions,
    include_resample: bool,
    include_colormap: bool,
) -> Result<TilerRenderOptions, String> {
    if let Some(raw) = non_empty_trimmed(opts.curvature_kind.as_deref()) {
        raw.parse::<CurvatureKind>().map_err(|e| e.to_string())?;
    }
    let bands = opts.bidx.clone().map(BandIndexInput::into_vec);
    if let Some(bands) = &bands {
        cogzilla_tiler::validate_bidx_selection(bands, cogzilla_tiler::MAX_BIDX_BANDS)?;
    }
    Ok(TilerRenderOptions {
        bands,
        expression: non_empty_trimmed(opts.expression.as_deref()).map(str::to_string),
        algorithm: non_empty_trimmed(opts.algorithm.as_deref()).map(str::to_string),
        dem: build_dem_params(opts),
        speckle_window: opts.window,
        speckle_looks: opts.looks,
        speckle_to_db: opts.to_db,
        rescale: opts.rescale.map(|[a, b]| (a, b)),
        rescale_rgb: opts
            .rescale_rgb
            .map(|[r, g, b]| [(r[0], r[1]), (g[0], g[1]), (b[0], b[1])]),
        colormap: include_colormap
            .then(|| non_empty_trimmed(opts.colormap_name.as_deref()).map(str::to_string))
            .flatten(),
        color_formula: non_empty_trimmed(opts.color_formula.as_deref()).map(str::to_string),
        nodata: opts.nodata,
        unscale: opts.unscale,
        resample: include_resample
            .then(|| non_empty_trimmed(opts.reproject.as_deref()).map(str::to_string))
            .flatten(),
        format: None,
        ..Default::default()
    })
}

/// Multi-COG renders read one band per COG.
fn total_bands(bands: impl Into<DefaultBands>, multi_cog_count: usize) -> DefaultBands {
    if multi_cog_count > 1 {
        (multi_cog_count as u16).into()
    } else {
        bands.into()
    }
}

/// Resolve [`RenderOptions`] into a canonical [`RenderStyle`] via [`cogzilla_tiler::RenderOptions`].
pub fn resolve_render_style(
    opts: &RenderOptions,
    bands: impl Into<DefaultBands>,
    multi_cog_count: usize,
) -> Result<RenderStyle, String> {
    to_tiler_options_inner(opts, true, true)?
        .resolve_style(|| total_bands(bands, multi_cog_count))
        .map_err(|e| e.to_string())
}

/// Returns `true` when `style` produces a single scalar channel that can accept a custom colormap.
pub(crate) fn supports_custom_colormap(style: &RenderStyle) -> bool {
    match style {
        RenderStyle::SingleBand { .. }
        | RenderStyle::Spectral { .. }
        | RenderStyle::ExprVm { .. }
        | RenderStyle::Dem { .. }
        | RenderStyle::Complex { .. }
        | RenderStyle::ComplexCoherence { .. } => true,
        RenderStyle::Speckle {
            bands_1based, post, ..
        } => post.is_none() && bands_1based.len() == 1,
        RenderStyle::Rgb { .. }
        | RenderStyle::SarRgb { .. }
        | RenderStyle::LuptonRgb { .. }
        | RenderStyle::ExprRgb { .. }
        | RenderStyle::ExprMulti { .. }
        | RenderStyle::MultiBand { .. }
        | RenderStyle::Terrain { .. }
        | RenderStyle::Pansharpen { .. }
        | RenderStyle::Vector { .. } => false,
    }
}

/// Normalize and parse an optional custom JSON colormap string.
pub(crate) fn parse_custom_colormap(
    raw: Option<&str>,
    rescale_explicit: bool,
) -> Result<Option<CustomColormapLookup>, String> {
    match non_empty_trimmed(raw) {
        None => Ok(None),
        Some(trimmed) => {
            let kind = cogzilla_tiler::plan::dims::colormap_json_kind(false, ColormapSpace::Srgb);
            cogzilla_tiler::plan::dims::parse_custom_colormap(trimmed, rescale_explicit, kind)
                .map_err(|e| e.to_string())
        }
    }
}

/// Attach a parsed `custom_colormap` to `plan`, rejecting non-single-band styles.
pub(crate) fn attach_custom_colormap(
    plan: &mut RenderPlan,
    custom_colormap: Option<&CustomColormapLookup>,
) -> Result<(), &'static str> {
    if let Some(cmap) = custom_colormap {
        if !supports_custom_colormap(&plan.style) {
            return Err("custom_colormap cannot be applied to multi-band or RGB output");
        }
        plan.custom_colormap = Some(cmap.clone());
    }
    Ok(())
}

/// Build a PNG [`RenderPlan`] from [`RenderOptions`] via [`cogzilla_tiler::RenderOptions`].
pub fn build_render_plan(
    opts: &RenderOptions,
    bands: impl Into<DefaultBands>,
    multi_cog_count: usize,
) -> Result<RenderPlan, String> {
    let mut plan = to_tiler_options_inner(opts, true, true)?
        .into_render_plan(|| total_bands(bands, multi_cog_count))
        .map_err(|e| e.to_string())?;
    let custom_colormap =
        parse_custom_colormap(opts.custom_colormap.as_deref(), opts.rescale.is_some())?;
    attach_custom_colormap(&mut plan, custom_colormap.as_ref())?;
    Ok(plan)
}

/// Build a PNG [`RenderPlan`] using pre-parsed [`ResampleMode`] and optional explicit
/// [`ColormapName`] so per-tile renders on compiled handles skip repeated string allocation and
/// parsing.
pub(crate) fn build_render_plan_with_parsed(
    opts: &RenderOptions,
    bands: impl Into<DefaultBands>,
    multi_cog_count: usize,
    resample: ResampleMode,
    explicit_colormap: Option<ColormapName>,
) -> Result<RenderPlan, String> {
    to_tiler_options_inner(opts, false, false)?
        .into_render_plan_with_parsed(
            || total_bands(bands, multi_cog_count),
            explicit_colormap,
            resample,
        )
        .map_err(|e| e.to_string())
}

/// Inspect `sel` entries for `dim=latest`, `dim=first`, and `dim=index::N` (or `dim=index:N`)
/// shorthands, separating them from standard `cogzilla_zarr::parse_sel_params` selectors.
#[cfg(feature = "zarr")]
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ParsedWasmZarrSel {
    pub latest_dims: Vec<String>,
    pub first_dims: Vec<String>,
    pub index_pins: Vec<(String, u64)>,
    pub explicit_sel: Vec<String>,
}

#[cfg(feature = "zarr")]
pub fn split_zarr_sel_shorthands(sel: &[String]) -> ParsedWasmZarrSel {
    let mut out = ParsedWasmZarrSel::default();
    for entry in sel {
        if let Some((dim, val)) = entry.split_once('=') {
            let dim_trimmed = dim.trim();
            let v = val.trim();
            if v.eq_ignore_ascii_case("latest") {
                out.latest_dims.push(dim_trimmed.to_string());
                continue;
            }
            if v.eq_ignore_ascii_case("first") {
                out.first_dims.push(dim_trimmed.to_string());
                continue;
            }
            if let Some(rest) = v
                .strip_prefix("index::")
                .or_else(|| v.strip_prefix("index:"))
                && let Ok(idx) = rest.trim().parse::<u64>()
            {
                out.index_pins.push((dim_trimmed.to_string(), idx));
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

#[cfg(test)]
mod tests;
