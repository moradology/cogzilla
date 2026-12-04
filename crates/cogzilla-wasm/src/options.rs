//! JavaScript/JSON option DTOs and canonical request builders backed by `cogzilla-tiler`.
//!
//! All algorithm names, parameter defaults, rescale windows, colormaps, resampling modes, and
//! pixel-selection methods come directly from [`cogzilla_tiler::algorithms`] (`lookup_algorithm`,
//! `DemParams`, `resolve_dem_spec`) and the canonical `std::str::FromStr` implementations
//! re-exported by `cogzilla_tiler` — zero duplicated default tables or hand-rolled parsers
//! (#818, #973).

use cogzilla_tiler::{
    AlgorithmId, ColormapName, CurvatureKind, DEFAULT_RESAMPLE_MODE, DemParams, GeoBox,
    RenderOptions as TilerRenderOptions, RenderPlan, RenderStyle, ResampleMode, Selection,
    lookup_tms, resolve_dem_spec,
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
            let trimmed = v.trim();
            if trimmed.eq_ignore_ascii_case("nan") {
                Ok(Some(f64::NAN))
            } else if trimmed.eq_ignore_ascii_case("inf") || trimmed.eq_ignore_ascii_case("+inf") {
                Ok(Some(f64::INFINITY))
            } else if trimmed.eq_ignore_ascii_case("-inf") {
                Ok(Some(f64::NEG_INFINITY))
            } else if let Ok(nd) = trimmed.parse::<f64>()
                && nd.is_finite()
            {
                Ok(Some(nd))
            } else {
                Err(E::custom(format!(
                    "invalid nodata string {v:?}; expected a finite number or \"nan\", \"inf\", \"+inf\", \"-inf\""
                )))
            }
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
    #[serde(alias = "resample")]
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
    #[serde(alias = "contour_increment")]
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
}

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
    #[serde(alias = "resample")]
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

/// Parse a resampling mode string via the canonical [`ResampleMode`] `FromStr` implementation
/// (defaulting to [`DEFAULT_RESAMPLE_MODE`] when omitted or blank).
///
/// Returns an error on unrecognized resampling mode names instead of silently falling back.
pub fn parse_resample(s: Option<&str>) -> Result<ResampleMode, String> {
    match s.map(str::trim).filter(|raw| !raw.is_empty()) {
        None => Ok(DEFAULT_RESAMPLE_MODE),
        Some(raw) => raw.parse::<ResampleMode>().map_err(|e| e.to_string()),
    }
}

/// Parse a colormap name via the canonical [`ColormapName`] `FromStr` implementation,
/// with an explicit fallback when omitted or blank.
///
/// Returns an error on unrecognized colormap names instead of silently falling back.
pub fn parse_colormap(s: Option<&str>, fallback: ColormapName) -> Result<ColormapName, String> {
    match s.map(str::trim).filter(|raw| !raw.is_empty()) {
        None => Ok(fallback),
        Some(raw) => raw.parse::<ColormapName>().map_err(|e| e.to_string()),
    }
}

/// Parse a mosaic pixel-selection string via the canonical [`Selection`] `FromStr` implementation.
///
/// Returns `Ok(None)` when omitted or blank, and an error on unrecognized values instead of
/// silently ignoring them.
pub fn parse_pixel_selection(s: Option<&str>) -> Result<Option<Selection>, String> {
    match s.map(str::trim).filter(|raw| !raw.is_empty()) {
        None => Ok(None),
        Some(raw) => raw
            .parse::<Selection>()
            .map(Some)
            .map_err(|e| e.to_string()),
    }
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
        .map(str::trim)
        .and_then(|raw| raw.parse::<CurvatureKind>().ok())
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
    if let Some(v) = opts.nodata_height.filter(|h| h.is_finite()) {
        p.nodata_height = Some(v);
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

/// Maximum number of bands accepted in `bidx`/`bands` (matches server/tiler limit).
const MAX_BIDX_BANDS: usize = 15;

pub(crate) fn non_empty_trimmed(opt: Option<&str>) -> Option<&str> {
    opt.map(str::trim).filter(|s| !s.is_empty())
}

fn to_tiler_options(opts: &RenderOptions) -> Result<TilerRenderOptions, String> {
    if let Some(raw) = non_empty_trimmed(opts.curvature_kind.as_deref()) {
        raw.parse::<CurvatureKind>().map_err(|e| e.to_string())?;
    }
    let bands = match opts.bidx.clone().map(BandIndexInput::into_vec) {
        None => None,
        Some(v) => {
            if v.is_empty() {
                return Err("bidx must contain at least one 1-based band index".to_string());
            }
            if v.len() > MAX_BIDX_BANDS {
                return Err(format!(
                    "bidx supports at most {MAX_BIDX_BANDS} bands, got {}",
                    v.len()
                ));
            }
            if v.contains(&0) {
                return Err("bidx band indices are 1-based and must be >= 1 (got 0)".to_string());
            }
            Some(v)
        }
    };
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
        colormap: non_empty_trimmed(opts.colormap_name.as_deref()).map(str::to_string),
        color_formula: non_empty_trimmed(opts.color_formula.as_deref()).map(str::to_string),
        nodata: opts.nodata,
        unscale: opts.unscale,
        resample: non_empty_trimmed(opts.reproject.as_deref()).map(str::to_string),
        format: Some("png".to_string()),
        ..Default::default()
    })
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
    to_tiler_options(opts)?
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
    to_tiler_options(opts)?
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn denies_unknown_option_keys() {
        let err = serde_json::from_str::<RenderOptions>(r#"{"bogus_key": 1}"#).unwrap_err();
        assert!(
            err.to_string().contains("unknown field"),
            "expected unknown field error, got: {err}"
        );

        let zerr = serde_json::from_str::<ZarrRenderOptions>(
            r#"{"variable":"t2m","unknown_flag":true}"#,
        )
        .unwrap_err();
        assert!(
            zerr.to_string().contains("unknown field"),
            "expected unknown field error, got: {zerr}"
        );
    }

    #[test]
    fn supports_canonical_aliases_and_existing_keys() {
        let legacy: RenderOptions = serde_json::from_str(
            r#"{"colormap_name":"viridis","reproject":"cubic"}"#,
        )
        .unwrap();
        assert_eq!(legacy.colormap_name.as_deref(), Some("viridis"));
        assert_eq!(legacy.reproject.as_deref(), Some("cubic"));

        let canonical: RenderOptions = serde_json::from_str(
            r#"{"colormap":"inferno","resample":"lanczos"}"#,
        )
        .unwrap();
        assert_eq!(canonical.colormap_name.as_deref(), Some("inferno"));
        assert_eq!(canonical.reproject.as_deref(), Some("lanczos"));

        let z_legacy: ZarrRenderOptions = serde_json::from_str(
            r#"{"variable":"t2m","colormap_name":"rdbu_r","reproject":"bilinear"}"#,
        )
        .unwrap();
        assert_eq!(z_legacy.colormap_name.as_deref(), Some("rdbu_r"));
        assert_eq!(z_legacy.reproject.as_deref(), Some("bilinear"));

        let z_canonical: ZarrRenderOptions = serde_json::from_str(
            r#"{"variable":"t2m","colormap":"coolwarm","resample":"nearest"}"#,
        )
        .unwrap();
        assert_eq!(z_canonical.colormap_name.as_deref(), Some("coolwarm"));
        assert_eq!(z_canonical.reproject.as_deref(), Some("nearest"));
    }

    #[test]
    fn rejects_unknown_enum_strings_instead_of_silent_fallback() {
        assert_eq!(parse_resample(None).unwrap(), DEFAULT_RESAMPLE_MODE);
        assert_eq!(parse_resample(Some("  ")).unwrap(), DEFAULT_RESAMPLE_MODE);
        assert_eq!(parse_resample(Some("lanczos")).unwrap(), ResampleMode::Lanczos);
        assert!(parse_resample(Some("biliner")).is_err());

        assert_eq!(
            parse_colormap(None, ColormapName::Viridis).unwrap(),
            ColormapName::Viridis
        );
        assert_eq!(
            parse_colormap(Some(""), ColormapName::Viridis).unwrap(),
            ColormapName::Viridis
        );
        assert_eq!(
            parse_colormap(Some("inferno"), ColormapName::Viridis).unwrap(),
            ColormapName::from_str_opt("inferno").unwrap()
        );
        assert!(parse_colormap(Some("not_a_real_colormap"), ColormapName::Viridis).is_err());

        assert_eq!(parse_pixel_selection(None).unwrap(), None);
        assert_eq!(parse_pixel_selection(Some("   ")).unwrap(), None);
        assert_eq!(
            parse_pixel_selection(Some("medoid")).unwrap(),
            Some(Selection::Medoid)
        );
        assert!(parse_pixel_selection(Some("bogus_selection")).is_err());

        let bad_curv = RenderOptions {
            algorithm: Some("curvature".into()),
            curvature_kind: Some("bogus_kind".into()),
            ..Default::default()
        };
        assert!(build_render_plan(&bad_curv, 1, 1).is_err());
    }

    #[test]
    fn wasm_option_parsers_match_canonical_fromstr() {
        for raw in [
            "nearest",
            "near",
            "BILINEAR",
            " linear ",
            "cubic",
            "cubic_spline",
            "cubicspline",
            "lanczos",
            "average",
            "avg",
            "mode",
            "gauss",
            "rms",
            "min",
            "max",
            "med",
            "median",
            "q1",
            "q3",
            "sum",
        ] {
            let expected = raw.parse::<ResampleMode>().unwrap();
            assert_eq!(parse_resample(Some(raw)).unwrap(), expected, "resample '{raw}'");
        }

        for raw in [
            "viridis",
            " VIRIDIS ",
            "inferno",
            "magma",
            "terrain",
            "rdylgn",
            "ndvi",
            "gray",
            "grey",
            "grayscale",
            "rdbu_r",
        ] {
            let expected = raw.parse::<ColormapName>().unwrap();
            assert_eq!(
                parse_colormap(Some(raw), ColormapName::Grayscale).unwrap(),
                expected,
                "colormap '{raw}'"
            );
        }

        for raw in [
            "first",
            "HIGHEST",
            " lowest ",
            "mean",
            "median",
            "p50",
            "percentile_50",
            "stdev",
            "std",
            "STD",
            "count",
            "lastbandlow",
            "LastBandHigh",
            "p25",
            "percentile_25",
            "iqr",
            "medoid",
            "quality_high",
            "qualityhigh",
            "quality_low",
            "qualitylow",
        ] {
            let expected = raw.parse::<Selection>().unwrap();
            assert_eq!(
                parse_pixel_selection(Some(raw)).unwrap(),
                Some(expected),
                "pixel_selection '{raw}'"
            );
        }
    }

    #[test]
    fn empty_json_deserializes_to_defaults_and_invalid_types_fail() {
        let opts: RenderOptions = serde_json::from_str("{}").unwrap();
        assert!(opts.extra_urls.is_empty());
        assert!(opts.algorithm.is_none());
        assert!(opts.expression.is_none());
        assert!(opts.pixel_selection.is_none());
        assert!(opts.colormap_name.is_none());
        assert!(opts.rescale.is_none());
        assert!(opts.rescale_rgb.is_none());
        assert!(opts.reproject.is_none());
        assert!(opts.bidx.is_none());
        assert!(opts.tms.is_none());

        let zopts: ZarrRenderOptions = serde_json::from_str("{}").unwrap();
        assert!(zopts.variable.is_empty());
        assert!(zopts.sel.is_empty());
        assert!(zopts.colormap_name.is_none());
        assert!(zopts.rescale.is_none());
        assert!(zopts.reproject.is_none());
        assert!(zopts.tms.is_none());

        // Malformed field types fail deserialization
        assert!(serde_json::from_str::<RenderOptions>(r#"{"rescale":[0.0]}"#).is_err());
        assert!(serde_json::from_str::<RenderOptions>(r#"{"bidx":"one"}"#).is_err());
        assert!(serde_json::from_str::<ZarrRenderOptions>(r#"{"sel":"not_a_list"}"#).is_err());
    }

    #[test]
    fn metadata_and_stats_serde_round_trip() {
        let cog = CogMetadata {
            bounds: [-180.0, -85.0, 180.0, 85.0],
            minzoom: 0,
            maxzoom: 14,
            width: 4096,
            height: 2048,
            bands: 3,
            dtype: "uint8".into(),
            epsg: 3857,
        };
        let cog_json = serde_json::to_string(&cog).unwrap();
        assert_eq!(serde_json::from_str::<CogMetadata>(&cog_json).unwrap(), cog);

        let stats = WasmCacheStats::default();
        assert_eq!(stats.opened_cogs, 0);
        assert_eq!(stats.cached_blocks, 0);
        assert_eq!(stats.cache_hits, 0);
        assert_eq!(stats.cache_misses, 0);
        assert_eq!(stats.remote_bytes_fetched, 0);
        assert_eq!(stats.tiles_rendered, 0);
        let stats_json = serde_json::to_string(&stats).unwrap();
        assert_eq!(serde_json::from_str::<WasmCacheStats>(&stats_json).unwrap(), stats);

        let zarr = ZarrMetadata {
            bounds: [-120.0, 30.0, -70.0, 50.0],
            minzoom: 1,
            maxzoom: 8,
            width: 1024,
            height: 512,
            variable: "temperature_2m".into(),
            dtype: "float32".into(),
            time_steps: 24,
            selected_time_idx: 23,
        };
        let zarr_json = serde_json::to_string(&zarr).unwrap();
        assert_eq!(serde_json::from_str::<ZarrMetadata>(&zarr_json).unwrap(), zarr);
    }

    #[test]
    fn build_dem_params_overlays_fields_clamps_blend_and_filters_non_finite_nodata() {
        let default_params = build_dem_params(&RenderOptions::default());
        let canonical = DemParams::default();
        assert_eq!(default_params.azimuth, canonical.azimuth);
        assert_eq!(default_params.azimuth_param, canonical.azimuth_param);
        assert_eq!(default_params.altitude, canonical.altitude);
        assert_eq!(default_params.z_factor, canonical.z_factor);
        assert_eq!(default_params.blend_intensity, canonical.blend_intensity);
        assert_eq!(default_params.curvature_kind, canonical.curvature_kind);
        assert_eq!(default_params.nodata_height, canonical.nodata_height);

        let opts = RenderOptions {
            azimuth: Some(270.0),
            altitude: Some(30.0),
            z_factor: Some(2.5),
            blend_intensity: Some(1.75), // clamped to 1.0
            multidirectional: Some(true),
            cast_shadows: Some(true),
            ambient_svf: Some(0.35),
            shadow_radius: Some(12),
            penumbra_deg: Some(4.5),
            curvature_kind: Some("profile".into()),
            normalize: Some(true),
            radius: Some(5),
            radius_m: Some(250.0),
            interval: Some(50.0),
            contour_thickness: Some(3),
            contour_minz: Some(100.0),
            contour_maxz: Some(3000.0),
            nodata_height: Some(-9999.0),
            rescale: Some([10.0, 2000.0]),
            ..Default::default()
        };
        let p = build_dem_params(&opts);
        assert_eq!(p.azimuth, 270.0);
        assert_eq!(p.azimuth_param, Some(270.0));
        assert_eq!(p.altitude, Some(30.0));
        assert_eq!(p.z_factor, 2.5);
        assert_eq!(p.blend_intensity, 1.0);
        assert!(p.multidirectional);
        assert!(p.cast_shadows);
        assert_eq!(p.ambient_svf, 0.35);
        assert_eq!(p.shadow_radius, 12);
        assert_eq!(p.penumbra_deg, 4.5);
        assert_eq!(p.curvature_kind, CurvatureKind::Profile);
        assert!(p.dem_normalize);
        assert_eq!(p.radius, Some(5));
        assert_eq!(p.tpi_radius_m, Some(250.0));
        assert_eq!(p.contour_increment, 50.0);
        assert_eq!(p.contour_thickness, 3);
        assert_eq!(p.contour_minz, 100.0);
        assert_eq!(p.contour_maxz, 3000.0);
        assert_eq!(p.nodata_height, Some(-9999.0));
        assert_eq!(p.minz_opt, Some(10.0));
        assert_eq!(p.maxz_opt, Some(2000.0));

        // Negative blend_intensity clamps to 0.0; non-finite nodata_height is ignored
        for non_finite in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let edge = RenderOptions {
                blend_intensity: Some(-0.5),
                nodata_height: Some(non_finite),
                curvature_kind: Some("not_a_curvature".into()),
                ..Default::default()
            };
            let ep = build_dem_params(&edge);
            assert_eq!(ep.blend_intensity, 0.0);
            assert_eq!(ep.nodata_height, canonical.nodata_height);
            assert_eq!(ep.curvature_kind, canonical.curvature_kind);
        }
    }

    #[test]
    fn resolve_tile_geobox_defaults_trims_and_rejects_invalid_inputs() {
        let def = resolve_tile_geobox(None, 0, 0, 0, 256).unwrap();
        let blank = resolve_tile_geobox(Some("   "), 0, 0, 0, 256).unwrap();
        let explicit = resolve_tile_geobox(Some(" WebMercatorQuad "), 0, 0, 0, 256).unwrap();
        assert_eq!(def.width, 256);
        assert_eq!(def.height, 256);
        assert_eq!(def.bounds(), blank.bounds());
        assert_eq!(def.bounds(), explicit.bounds());

        let unknown = resolve_tile_geobox(Some("DoesNotExistTMS"), 0, 0, 0, 256).unwrap_err();
        assert!(
            unknown.contains("unknown TileMatrixSet"),
            "unexpected error: {unknown}"
        );

        let oob = resolve_tile_geobox(None, 0, 1, 0, 256).unwrap_err();
        assert!(oob.contains("invalid tile"), "unexpected error: {oob}");
    }

    #[test]
    fn resolve_render_style_and_build_render_plan_handle_valid_blank_and_invalid_options() {
        // Default single-band & 3-band RGB
        assert!(resolve_render_style(&RenderOptions::default(), 1, 1).is_ok());
        assert!(resolve_render_style(&RenderOptions::default(), 3, 1).is_ok());
        assert!(build_render_plan(&RenderOptions::default(), 3, 1).is_ok());

        // Blank/whitespace strings treated as omitted
        let blanks = RenderOptions {
            algorithm: Some("   ".into()),
            expression: Some("".into()),
            colormap_name: Some("  ".into()),
            reproject: Some(" ".into()),
            ..Default::default()
        };
        assert!(build_render_plan(&blanks, 1, 1).is_ok());

        // Named DEM algorithm & multi-COG expression
        let hillshade = RenderOptions {
            algorithm: Some("hillshade".into()),
            azimuth: Some(315.0),
            altitude: Some(45.0),
            ..Default::default()
        };
        assert!(build_render_plan(&hillshade, 1, 1).is_ok());

        let ndvi = RenderOptions {
            expression: Some("ndvi".into()),
            colormap_name: Some("rdylgn".into()),
            rescale: Some([-1.0, 1.0]),
            ..Default::default()
        };
        assert!(resolve_render_style(&ndvi, 1, 2).is_ok());
        assert!(build_render_plan(&ndvi, 1, 2).is_ok());

        // Unknown algorithm, colormap, and resample fail
        let bad_alg = RenderOptions {
            algorithm: Some("nonexistent_alg".into()),
            ..Default::default()
        };
        assert!(resolve_render_style(&bad_alg, 1, 1).is_err());

        let bad_cmap = RenderOptions {
            colormap_name: Some("not_a_cmap".into()),
            ..Default::default()
        };
        assert!(build_render_plan(&bad_cmap, 1, 1).is_err());

        let bad_resample = RenderOptions {
            reproject: Some("not_a_resample".into()),
            ..Default::default()
        };
        assert!(build_render_plan(&bad_resample, 1, 1).is_err());
    }

    #[test]
    fn split_zarr_sel_shorthands_separates_latest_first_and_explicit_entries() {
        assert_eq!(split_zarr_sel_shorthands(&[]), ParsedWasmZarrSel::default());

        let input = vec![
            "init_time=latest".to_string(),
            " lead_time = FIRST ".to_string(),
            "time=nearest::2026-01-01".to_string(),
            "ensemble=LATEST".to_string(),
            "level=first".to_string(),
            "bare_token".to_string(),
        ];
        let parsed = split_zarr_sel_shorthands(&input);
        assert_eq!(parsed.latest_dims, vec!["init_time", "ensemble"]);
        assert_eq!(parsed.first_dims, vec!["lead_time", "level"]);
        assert_eq!(
            parsed.explicit_sel,
            vec!["time=nearest::2026-01-01", "bare_token"]
        );
    }

    #[test]
    fn is_dem_algorithm_id_distinguishes_dem_from_non_dem_algorithms() {
        assert!(is_dem_algorithm_id(AlgorithmId::Hillshade));
        assert!(is_dem_algorithm_id(AlgorithmId::Slope));
        assert!(is_dem_algorithm_id(AlgorithmId::Aspect));
        assert!(is_dem_algorithm_id(AlgorithmId::Curvature));
        assert!(is_dem_algorithm_id(AlgorithmId::Terrarium));
        assert!(is_dem_algorithm_id(AlgorithmId::TerrainRgb));

        assert!(!is_dem_algorithm_id(AlgorithmId::Lee));
        assert!(!is_dem_algorithm_id(AlgorithmId::Grayscale));
        assert!(!is_dem_algorithm_id(AlgorithmId::NormalizedIndex));
    }

    #[test]
    fn supports_canonical_dem_and_speckle_serde_aliases() {
        let legacy: RenderOptions = serde_json::from_str(
            r#"{
                "interval": 25.0,
                "normalize": true,
                "radius_m": 150.0,
                "window": 7,
                "looks": 4.0,
                "to_db": true
            }"#,
        )
        .unwrap();
        let canonical: RenderOptions = serde_json::from_str(
            r#"{
                "contour_increment": 25.0,
                "dem_normalize": true,
                "tpi_radius_m": 150.0,
                "speckle_window": 7,
                "speckle_looks": 4.0,
                "speckle_to_db": true
            }"#,
        )
        .unwrap();

        assert_eq!(legacy.interval, Some(25.0));
        assert_eq!(canonical.interval, Some(25.0));
        assert_eq!(legacy.normalize, Some(true));
        assert_eq!(canonical.normalize, Some(true));
        assert_eq!(legacy.radius_m, Some(150.0));
        assert_eq!(canonical.radius_m, Some(150.0));
        assert_eq!(legacy.window, Some(7));
        assert_eq!(canonical.window, Some(7));
        assert_eq!(legacy.looks, Some(4.0));
        assert_eq!(canonical.looks, Some(4.0));
        assert_eq!(legacy.to_db, Some(true));
        assert_eq!(canonical.to_db, Some(true));

        let legacy_dem = build_dem_params(&legacy);
        let canonical_dem = build_dem_params(&canonical);
        assert_eq!(legacy_dem, canonical_dem);
        assert_eq!(canonical_dem.contour_increment, 25.0);
        assert!(canonical_dem.dem_normalize);
        assert_eq!(canonical_dem.tpi_radius_m, Some(150.0));

        let tiler_opts = to_tiler_options(&canonical).unwrap();
        assert_eq!(tiler_opts.speckle_window, Some(7));
        assert_eq!(tiler_opts.speckle_looks, Some(4.0));
        assert_eq!(tiler_opts.speckle_to_db, Some(true));

        // Providing both the legacy key and its canonical alias is rejected as a duplicate field
        for dup_json in [
            r#"{"interval": 10.0, "contour_increment": 20.0}"#,
            r#"{"reproject": "nearest", "resample": "cubic"}"#,
            r#"{"colormap_name": "viridis", "colormap": "inferno"}"#,
            r#"{"normalize": true, "dem_normalize": false}"#,
            r#"{"radius_m": 100.0, "tpi_radius_m": 200.0}"#,
            r#"{"window": 3, "speckle_window": 5}"#,
            r#"{"looks": 1.0, "speckle_looks": 2.0}"#,
            r#"{"to_db": true, "speckle_to_db": false}"#,
        ] {
            let err = serde_json::from_str::<RenderOptions>(dup_json).unwrap_err();
            assert!(
                err.to_string().contains("duplicate field"),
                "expected duplicate field error for {dup_json}, got: {err}"
            );
        }
    }

    #[test]
    fn parse_resample_handles_all_canonical_modes_case_insensitively_and_rejects_invalid() {
        let cases = [
            ("nearest", ResampleMode::Nearest),
            ("NEAR", ResampleMode::Nearest),
            ("  Nearest ", ResampleMode::Nearest),
            ("bilinear", ResampleMode::Bilinear),
            ("LINEAR", ResampleMode::Bilinear),
            ("cubic", ResampleMode::Cubic),
            ("CuBiC", ResampleMode::Cubic),
            ("cubic_spline", ResampleMode::CubicSpline),
            ("CUBICSPLINE", ResampleMode::CubicSpline),
            ("lanczos", ResampleMode::Lanczos),
            ("LANCZOS", ResampleMode::Lanczos),
            ("average", ResampleMode::Average),
            ("AVG", ResampleMode::Average),
            ("mode", ResampleMode::Mode),
            ("MODE", ResampleMode::Mode),
            ("gauss", ResampleMode::Gauss),
            ("GAUSS", ResampleMode::Gauss),
            ("rms", ResampleMode::Rms),
            ("RMS", ResampleMode::Rms),
            ("min", ResampleMode::Min),
            ("MIN", ResampleMode::Min),
            ("max", ResampleMode::Max),
            ("MAX", ResampleMode::Max),
            ("med", ResampleMode::Med),
            ("MEDIAN", ResampleMode::Med),
            ("q1", ResampleMode::Q1),
            ("Q1", ResampleMode::Q1),
            ("q3", ResampleMode::Q3),
            ("Q3", ResampleMode::Q3),
            ("sum", ResampleMode::Sum),
            ("SUM", ResampleMode::Sum),
        ];

        for (raw, expected) in cases {
            assert_eq!(parse_resample(Some(raw)).unwrap(), expected, "input '{raw}'");

            // End-to-end JSON alias -> build_render_plan
            let json = format!(r#"{{"resample":"{raw}"}}"#);
            let opts: RenderOptions = serde_json::from_str(&json).unwrap();
            let plan = build_render_plan(&opts, 1, 1).unwrap();
            assert_eq!(plan.resample, expected, "render plan resample for '{raw}'");
        }

        // Invalid non-empty values return a descriptive error (never silently falling back to bilinear)
        for bad in ["biliner", "bicubic", "nearest_neighbor", "unknown_mode"] {
            let err = parse_resample(Some(bad)).unwrap_err();
            assert!(
                err.contains(bad),
                "expected error mentioning '{bad}', got: {err}"
            );
            let json = format!(r#"{{"resample":"{bad}"}}"#);
            let opts: RenderOptions = serde_json::from_str(&json).unwrap();
            assert!(
                build_render_plan(&opts, 1, 1).is_err(),
                "build_render_plan should reject invalid resample '{bad}'"
            );
        }
    }

    #[test]
    fn build_dem_params_trims_curvature_kind_consistently_with_validation() {
        let opts: RenderOptions = serde_json::from_str(
            r#"{"algorithm":"curvature","curvature_kind":" profile "}"#,
        )
        .unwrap();
        assert_eq!(build_dem_params(&opts).curvature_kind, CurvatureKind::Profile);
        assert!(build_render_plan(&opts, 1, 1).is_ok());

        let bad: RenderOptions = serde_json::from_str(
            r#"{"algorithm":"curvature","curvature_kind":"Profile"}"#,
        )
        .unwrap();
        assert!(build_render_plan(&bad, 1, 1).is_err());
    }

    #[test]
    fn bidx_accepts_single_or_array_and_forwards_unscale_nodata_color_formula() {
        let single: RenderOptions = serde_json::from_str(r#"{"bidx":2}"#).unwrap();
        let plan_s = build_render_plan(&single, 4, 1).unwrap();
        assert!(matches!(plan_s.style, RenderStyle::SingleBand { band_1based: 2, .. }));

        let multi: RenderOptions = serde_json::from_str(
            r#"{"bands":[4,3,2],"unscale":true,"nodata":0.0,"color_formula":"Gamma RGB 1.5"}"#,
        )
        .unwrap();
        let plan_m = build_render_plan(&multi, 4, 1).unwrap();
        assert!(matches!(
            plan_m.style,
            RenderStyle::Rgb {
                bands_1based: [4, 3, 2],
                ..
            }
        ));
        assert!(plan_m.unscale);
        assert_eq!(plan_m.nodata_override, Some(0.0));
        assert!(plan_m.color_formula.is_some());
    }

    #[test]
    fn bidx_rejects_empty_zero_and_over_15_bands() {
        for bad_json in [
            r#"{"bidx":[]}"#,
            r#"{"bands":[]}"#,
            r#"{"bidx":0}"#,
            r#"{"bidx":[0,1,2]}"#,
            r#"{"bands":[1,0,3]}"#,
            r#"{"bidx":[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16]}"#,
        ] {
            let opts: RenderOptions = serde_json::from_str(bad_json).unwrap();
            let err = build_render_plan(&opts, 16, 1).unwrap_err();
            assert!(
                err.contains("bidx"),
                "expected bidx validation error for {bad_json}, got: {err}"
            );
            assert!(resolve_render_style(&opts, 16, 1).is_err());
        }

        // Exactly 15 1-based bands is accepted.
        let max_valid: RenderOptions =
            serde_json::from_str(r#"{"bidx":[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]}"#).unwrap();
        let plan = build_render_plan(&max_valid, 16, 1).unwrap();
        assert!(matches!(
            plan.style,
            RenderStyle::MultiBand { ref bands_1based } if bands_1based.len() == 15
        ));
    }

    #[test]
    fn non_empty_trimmed_normalizes_blank_and_padded_strings() {
        assert_eq!(non_empty_trimmed(None), None);
        assert_eq!(non_empty_trimmed(Some("")), None);
        assert_eq!(non_empty_trimmed(Some("   \t\n ")), None);
        assert_eq!(non_empty_trimmed(Some(" viridis ")), Some("viridis"));

        let opts: RenderOptions = serde_json::from_str(
            r#"{
                "colormap_name": "  ",
                "custom_colormap": " \t ",
                "color_formula": "  ",
                "reproject": " nearest "
            }"#,
        )
        .unwrap();
        let tiler_opts = to_tiler_options(&opts).unwrap();
        assert_eq!(tiler_opts.colormap, None);
        assert_eq!(tiler_opts.color_formula, None);
        assert_eq!(tiler_opts.resample.as_deref(), Some("nearest"));
        let plan = build_render_plan(&opts, 1, 1).unwrap();
        assert_eq!(plan.resample, ResampleMode::Nearest);
        assert!(plan.color_formula.is_none());
    }

    #[test]
    fn custom_colormap_accepts_string_object_array_and_normalizes_blank_or_null() {
        // String (with whitespace) -> trimmed
        let from_str: RenderOptions =
            serde_json::from_str(r#"{"custom_colormap":"  {\"1\":[255,0,0,255]}  "}"#).unwrap();
        assert_eq!(
            from_str.custom_colormap.as_deref(),
            Some(r#"{"1":[255,0,0,255]}"#)
        );

        // Raw JSON object (no double-encoding needed)
        let from_obj: RenderOptions =
            serde_json::from_str(r#"{"custom_colormap":{"1":[255,0,0,255]}}"#).unwrap();
        assert_eq!(
            from_obj.custom_colormap.as_deref(),
            Some(r#"{"1":[255,0,0,255]}"#)
        );

        // Raw JSON interval array
        let from_arr: RenderOptions =
            serde_json::from_str(r#"{"custom_colormap":[[[0,10],[255,0,0,255]]]}"#).unwrap();
        assert_eq!(
            from_arr.custom_colormap.as_deref(),
            Some(r#"[[[0,10],[255,0,0,255]]]"#)
        );

        // ZarrRenderOptions supports all three forms as well
        let z_obj: ZarrRenderOptions = serde_json::from_str(
            r#"{"variable":"t2m","custom_colormap":{"10":[0,128,255,255]}}"#,
        )
        .unwrap();
        assert_eq!(
            z_obj.custom_colormap.as_deref(),
            Some(r#"{"10":[0,128,255,255]}"#)
        );

        let z_arr: ZarrRenderOptions = serde_json::from_str(
            r#"{"variable":"t2m","custom_colormap":[[[0,10],[0,128,255,255]]]}"#,
        )
        .unwrap();
        assert_eq!(
            z_arr.custom_colormap.as_deref(),
            Some(r#"[[[0,10],[0,128,255,255]]]"#)
        );

        // Blank strings, null, omitted, and empty JSON objects/arrays (raw or stringified) all normalize to None
        for empty_json in [
            r#"{}"#,
            r#"{"custom_colormap":null}"#,
            r#"{"custom_colormap":""}"#,
            r#"{"custom_colormap":"   \t\n "}"#,
            r#"{"custom_colormap":{}}"#,
            r#"{"custom_colormap":[]}"#,
            r#"{"custom_colormap":"{}"}"#,
            r#"{"custom_colormap":" { } "}"#,
            r#"{"custom_colormap":"[]"}"#,
            r#"{"custom_colormap":" [ ] "}"#,
        ] {
            let opts: RenderOptions = serde_json::from_str(empty_json).unwrap();
            assert_eq!(opts.custom_colormap, None, "expected None for {empty_json}");
            let zopts: ZarrRenderOptions = serde_json::from_str(empty_json).unwrap();
            assert_eq!(zopts.custom_colormap, None, "expected None for Zarr {empty_json}");
        }

        // Non-string/object/array JSON types fail cleanly
        for bad_json in [
            r#"{"custom_colormap":42}"#,
            r#"{"custom_colormap":true}"#,
        ] {
            assert!(
                serde_json::from_str::<RenderOptions>(bad_json).is_err(),
                "expected error for {bad_json}"
            );
            assert!(
                serde_json::from_str::<ZarrRenderOptions>(bad_json).is_err(),
                "expected error for Zarr {bad_json}"
            );
        }
    }

    #[test]
    fn nodata_accepts_numbers_special_float_strings_and_null_and_rejects_invalid() {
        // Numeric values
        let zero: RenderOptions = serde_json::from_str(r#"{"nodata":0}"#).unwrap();
        assert_eq!(zero.nodata, Some(0.0));
        let neg: RenderOptions = serde_json::from_str(r#"{"nodata":-9999.5}"#).unwrap();
        assert_eq!(neg.nodata, Some(-9999.5));
        let z_num: ZarrRenderOptions =
            serde_json::from_str(r#"{"variable":"t2m","nodata":-32768}"#).unwrap();
        assert_eq!(z_num.nodata, Some(-32768.0));

        // Null and omitted
        assert_eq!(
            serde_json::from_str::<RenderOptions>(r#"{"nodata":null}"#)
                .unwrap()
                .nodata,
            None
        );
        assert_eq!(
            serde_json::from_str::<ZarrRenderOptions>(r#"{"variable":"t2m","nodata":null}"#)
                .unwrap()
                .nodata,
            None
        );

        // Case-insensitive "nan"
        for s in ["nan", "NaN", "NAN", " nan "] {
            let json = format!(r#"{{"nodata":"{s}"}}"#);
            let opts: RenderOptions = serde_json::from_str(&json).unwrap();
            assert!(
                opts.nodata.is_some_and(f64::is_nan),
                "expected NaN for {json}"
            );
            let plan = build_render_plan(&opts, 1, 1).unwrap();
            assert!(plan.nodata_override.is_some_and(f64::is_nan));

            let zopts: ZarrRenderOptions = serde_json::from_str(&json).unwrap();
            assert!(
                zopts.nodata.is_some_and(f64::is_nan),
                "expected NaN for Zarr {json}"
            );
        }

        // Case-insensitive +inf
        for s in ["inf", "+inf", " INF ", " +INF "] {
            let json = format!(r#"{{"nodata":"{s}"}}"#);
            let opts: RenderOptions = serde_json::from_str(&json).unwrap();
            assert_eq!(opts.nodata, Some(f64::INFINITY), "expected +inf for {json}");
            let zopts: ZarrRenderOptions = serde_json::from_str(&json).unwrap();
            assert_eq!(
                zopts.nodata,
                Some(f64::INFINITY),
                "expected +inf for Zarr {json}"
            );
        }

        // Case-insensitive -inf
        for s in ["-inf", "-INF", " -Inf "] {
            let json = format!(r#"{{"nodata":"{s}"}}"#);
            let opts: RenderOptions = serde_json::from_str(&json).unwrap();
            assert_eq!(
                opts.nodata,
                Some(f64::NEG_INFINITY),
                "expected -inf for {json}"
            );
            let zopts: ZarrRenderOptions = serde_json::from_str(&json).unwrap();
            assert_eq!(
                zopts.nodata,
                Some(f64::NEG_INFINITY),
                "expected -inf for Zarr {json}"
            );
        }

        // Finite numeric strings (matching server parse_nodata_value)
        for (s, expected) in [("0", 0.0), ("-9999.5", -9999.5), (" -32768 ", -32768.0)] {
            let json = format!(r#"{{"nodata":"{s}"}}"#);
            let opts: RenderOptions = serde_json::from_str(&json).unwrap();
            assert_eq!(opts.nodata, Some(expected), "expected {expected} for {json}");
            let zopts: ZarrRenderOptions = serde_json::from_str(&json).unwrap();
            assert_eq!(
                zopts.nodata,
                Some(expected),
                "expected {expected} for Zarr {json}"
            );
        }

        // Invalid strings and non-number/non-string types fail cleanly
        for bad_json in [
            r#"{"nodata":""}"#,
            r#"{"nodata":"   "}"#,
            r#"{"nodata":"infinity"}"#,
            r#"{"nodata":"+infinity"}"#,
            r#"{"nodata":"-infinity"}"#,
            r#"{"nodata":"not_a_number"}"#,
            r#"{"nodata":"null"}"#,
            r#"{"nodata":true}"#,
            r#"{"nodata":[]}"#,
            r#"{"nodata":{}}"#,
        ] {
            assert!(
                serde_json::from_str::<RenderOptions>(bad_json).is_err(),
                "expected error for {bad_json}"
            );
            assert!(
                serde_json::from_str::<ZarrRenderOptions>(bad_json).is_err(),
                "expected error for Zarr {bad_json}"
            );
        }
    }
}
