//! Shared query-string parser and request-parameter primitives for all HTTP route families
//! (`/cog`, `/stac`, `/mosaicjson`, `/searches`, and `/zarr`).
//!
//! Having one parser and one set of primitive decoders (`parse_bool`, `parse_resample_mode`,
//! `parse_histogram_bins_spec`, `parse_histogram_range_spec`, `parse_nodata_value`,
//! `looks_like_rfc3339_datetime`) prevents parameter drift between route stacks.

use cogzilla_kernel::{ColorFormula, ColormapName, ResampleMode};

use crate::engine::EngineError;
use super::pixel_selection::Selection;

use super::{
    algorithm_params, parse_bbox4, parse_coord_crs_with_epsg, parse_ext_format,
    parse_pixel_selection, parse_u8_like, parse_u16_like, parse_u32_like, percent_decode,
    percent_decode_opts, query_key,
};

/// Alias for [`ParsedQuery`] as the shared request-parameter carrier across route families.
pub(super) type RequestParams = ParsedQuery;

/// The 5 genuinely Zarr-specific query parameters (`variable`, `group`, `sel`, `decode_times`,
/// `show_times`). All 12 shared parameters (`url`, `bidx`, `rescale`, `colormap_name`,
/// `resampling`/`reproject`, `nodata`, `unscale`, `return_mask`, `max_size`, `tilesize`,
/// `format`/`f`, `coord_crs`) are parsed once by [`parse_query`].
/// Push a Zarr `sel` selector string, splitting comma-separated `dim1=val1,dim2=val2` pairs
/// when every comma-separated component contains `=` while preserving single-dim selectors.
fn push_sel_spec(out: &mut Vec<String>, spec: &str) {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return;
    }
    if trimmed.contains(',') && trimmed.split(',').all(|part| part.contains('=')) {
        for part in trimmed.split(',') {
            let p = part.trim();
            if !p.is_empty() {
                out.push(p.to_string());
            }
        }
    } else {
        out.push(trimmed.to_string());
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct ZarrParams {
    pub(super) variable: Option<String>,
    pub(super) group: Option<String>,
    pub(super) sel: Vec<String>,
    pub(super) snapshot: Option<String>,
    pub(super) branch: Option<String>,
    pub(super) tag: Option<String>,
    pub(super) decode_times: bool,
    pub(super) show_times: bool,
    /// Optional `?temporal_op=` reduction across a time slice range.
    pub(super) temporal_op: Option<String>,
    /// Optional `?trend_unit=` denominator (`year`, `day`, `step`) for `temporal_op=trend_slope` / harmonics.
    pub(super) trend_unit: Option<String>,
    /// Explicit finite `?threshold=` parameter for `count_above` / `count_below` / `degree_days`
    /// (decoupled from `ParsedQuery::threshold`'s `127.0` bitonal default).
    pub(super) threshold_explicit: Option<f64>,
    /// Last-wins 0-based `bidx` (`u64`, supporting >65535 time steps such as hourly ERA5).
    pub(super) bidx: Option<u64>,
    /// Last-wins resampling mode across `resample`/`resampling`/`reproject` (preserving explicit `nearest`).
    pub(super) resample: ResampleMode,
    /// Raw parsed `tilesize`/`tile_size`/`size` (`u32`) so out-of-range values (0, >2048) still trigger 400.
    pub(super) tilesize: Option<u32>,
    /// Raw EPSG code from `coord_crs` when supplied, so unsupported codes (e.g. EPSG:9999) trigger 400.
    pub(super) coord_crs_raw_epsg: Option<u16>,
    /// Raw EPSG code from `dst_crs` when supplied, so unsupported codes (e.g. EPSG:9999) trigger 400.
    pub(super) dst_crs_raw_epsg: Option<u16>,
}

impl Default for ZarrParams {
    fn default() -> Self {
        Self {
            variable: None,
            group: None,
            sel: Vec::new(),
            snapshot: None,
            branch: None,
            tag: None,
            decode_times: true,
            show_times: false,
            temporal_op: None,
            trend_unit: None,
            threshold_explicit: None,
            bidx: None,
            resample: ResampleMode::Nearest,
            tilesize: None,
            coord_crs_raw_epsg: None,
            dst_crs_raw_epsg: None,
        }
    }
}

/// PMTiles-specific query overrides (`terrain_encoding` / `encoding` and optional `z` zoom for `/point`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct PmTilesParams {
    pub(super) terrain_encoding: Option<cogzilla_pmtiles::TerrainEncoding>,
    pub(super) encoding_error: Option<String>,
    pub(super) z: Option<u8>,
}

/// Per-route-family query extension paired with [`RequestParams`].
#[derive(Clone)]
pub(super) enum FamilyParams {
    Cog,
    Stac,
    MosaicJson,
    Searches,
    Zarr(Box<ZarrParams>),
    PmTiles(PmTilesParams),
}

/// Unified request parameters: shared [`RequestParams`] + per-family extension.
#[derive(Clone)]
pub(super) struct FamilyRequestParams {
    pub(super) common: RequestParams,
    pub(super) family: FamilyParams,
}

/// Parse a `/cog/*` (or root-level) query string into [`FamilyRequestParams`].
pub(super) fn parse_cog_request(raw_query: &str) -> FamilyRequestParams {
    FamilyRequestParams {
        common: parse_query((!raw_query.is_empty()).then_some(raw_query)),
        family: FamilyParams::Cog,
    }
}

/// Parse a `/stac/*` query string into [`FamilyRequestParams`].
pub(super) fn parse_stac_request(raw_query: &str) -> FamilyRequestParams {
    FamilyRequestParams {
        common: parse_query((!raw_query.is_empty()).then_some(raw_query)),
        family: FamilyParams::Stac,
    }
}

/// Parse a `/mosaicjson/*` (or `/mosaic/*`) query string into [`FamilyRequestParams`].
pub(super) fn parse_mosaic_request(raw_query: &str) -> FamilyRequestParams {
    FamilyRequestParams {
        common: parse_query((!raw_query.is_empty()).then_some(raw_query)),
        family: FamilyParams::MosaicJson,
    }
}

/// Parse a `/searches/*` (or `/collections/*`) query string into [`FamilyRequestParams`].
pub(super) fn parse_searches_request(raw_query: &str) -> FamilyRequestParams {
    FamilyRequestParams {
        common: parse_query((!raw_query.is_empty()).then_some(raw_query)),
        family: FamilyParams::Searches,
    }
}

/// Parse a request query string for the route family named by its leading path segment.
pub(super) fn parse_family_request(family_segment: Option<&str>, raw_query: &str) -> FamilyRequestParams {
    match family_segment {
        Some("stac") => parse_stac_request(raw_query),
        Some("mosaicjson" | "mosaic") => parse_mosaic_request(raw_query),
        Some("searches" | "collections") => parse_searches_request(raw_query),
        Some("zarr") => parse_zarr_request(raw_query),
        Some("pmtiles") => parse_pmtiles_request(raw_query),
        _ => parse_cog_request(raw_query),
    }
}

/// Parse a `/pmtiles/*` query string using [`parse_query`] for shared parameters and extracting
/// PMTiles-specific `terrain_encoding` / `encoding` overrides and optional `z` for `/point`.
pub(super) fn parse_pmtiles_request(raw_query: &str) -> FamilyRequestParams {
    let common = parse_query((!raw_query.is_empty()).then_some(raw_query));
    let mut pp = PmTilesParams::default();
    for pair in raw_query.split('&').filter(|s| !s.is_empty()) {
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        let key = query_key(k);
        match key.as_ref() {
            "terrain_encoding" | "encoding" => {
                let dec = percent_decode(v);
                if let Some(enc) = cogzilla_pmtiles::parse_terrain_encoding_str(&dec) {
                    pp.terrain_encoding = Some(enc);
                    pp.encoding_error = None;
                } else {
                    pp.encoding_error = Some(format!(
                        "unsupported {} '{dec}' (expected 'terrarium' or 'terrainrgb')",
                        key.as_ref()
                    ));
                }
            }
            "z" => {
                let dec = percent_decode(v);
                if let Some(zv) = parse_u8_like(&dec) {
                    pp.z = Some(zv);
                } else {
                    pp.encoding_error = Some(format!("invalid zoom parameter z='{dec}'"));
                }
            }
            _ => {}
        }
    }
    FamilyRequestParams {
        common,
        family: FamilyParams::PmTiles(pp),
    }
}

/// Parse a `/zarr/*` query string using [`parse_query`] for shared parameters and
/// extracting the 5 Zarr-specific fields plus Zarr's exact `bidx` (`u64`), `resample`
/// (last-wins), `tilesize` (raw `u32`), and `coord_crs` (raw EPSG) semantics.
pub(super) fn parse_zarr_request(raw_query: &str) -> FamilyRequestParams {
    let common = parse_query(Some(raw_query));
    let mut zp = ZarrParams::default();
    for pair in raw_query.split('&').filter(|s| !s.is_empty()) {
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        let key = query_key(k);
        match key.as_ref() {
            "variable" => zp.variable = Some(percent_decode(v)),
            "group" => zp.group = Some(percent_decode(v)),
            "sel" => zp.sel.push(percent_decode(v)),
            "snapshot" => zp.snapshot = Some(percent_decode(v)),
            "branch" => zp.branch = Some(percent_decode(v)),
            "tag" => zp.tag = Some(percent_decode(v)),
            "decode_times" => {
                if let Some(b) = parse_bool_encoded(v) {
                    zp.decode_times = b;
                }
            }
            "show_times" => {
                if let Some(b) = parse_bool_encoded(v) {
                    zp.show_times = b;
                }
            }
            "temporal_op" => {
                let dec = percent_decode(v);
                let trimmed = dec.trim();
                if !trimmed.is_empty() {
                    zp.temporal_op = Some(trimmed.to_string());
                }
            }
            "trend_unit" => {
                let dec = percent_decode(v);
                let trimmed = dec.trim();
                if !trimmed.is_empty() {
                    zp.trend_unit = Some(trimmed.to_string());
                }
            }
            "threshold" => {
                let dec = percent_decode(v);
                let trimmed = dec.trim();
                if let Ok(t) = trimmed.parse::<f64>()
                    && t.is_finite()
                {
                    zp.threshold_explicit = Some(t);
                } else {
                    zp.threshold_explicit = None;
                }
            }
            "bidx" | "indexes" => {
                for part in percent_decode(v).split(',') {
                    if let Ok(b) = part.trim().parse::<u64>()
                        && b >= 1
                    {
                        zp.bidx = Some(b - 1);
                    }
                }
            }
            "resample" | "resampling" | "reproject" => {
                let dec = percent_decode(v).to_ascii_lowercase();
                if let Some(m) = parse_resample_mode(&dec) {
                    zp.resample = m;
                }
            }
            "tilesize" | "tile_size" | "size" => {
                if let Ok(sz) = percent_decode(v).trim().parse::<u32>() {
                    zp.tilesize = Some(sz);
                }
            }
            "coord_crs" => {
                let dec = percent_decode(v);
                if let Ok((_, epsg)) = parse_coord_crs_with_epsg(&dec) {
                    zp.coord_crs_raw_epsg = Some(epsg);
                } else {
                    let trimmed = dec.trim();
                    let digits = trimmed
                        .strip_prefix("EPSG:")
                        .or_else(|| trimmed.strip_prefix("epsg:"))
                        .unwrap_or(trimmed);
                    if let Ok(code) = digits.trim().parse::<u16>() {
                        zp.coord_crs_raw_epsg = Some(code);
                    }
                }
            }
            "dst_crs" => {
                let dec = percent_decode(v);
                if let Ok((_, epsg)) = parse_coord_crs_with_epsg(&dec) {
                    zp.dst_crs_raw_epsg = Some(epsg);
                } else {
                    let trimmed = dec.trim();
                    let digits = trimmed
                        .strip_prefix("EPSG:")
                        .or_else(|| trimmed.strip_prefix("epsg:"))
                        .unwrap_or(trimmed);
                    if let Ok(code) = digits.trim().parse::<u16>() {
                        zp.dst_crs_raw_epsg = Some(code);
                    }
                }
            }
            _ => {}
        }
    }
    FamilyRequestParams {
        common,
        family: FamilyParams::Zarr(Box::new(zp)),
    }
}

/// Parsed histogram bin specification shared across `/cog`, `/stac`, and `/searches` statistics.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum HistogramBinsSpec {
    Count(usize),
    Edges(Vec<f64>),
}

/// Parsed `rescale=` range specification: literal `[min, max]` bounds or a percentile stretch
/// resolved lazily against dataset overview statistics (`auto` = `p2,p98`, or `p<lo>,p<hi>`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum RescaleSpec {
    Numeric(f32, f32),
    Percentile(f32, f32),
}

impl RescaleSpec {
    #[inline]
    pub(crate) fn is_percentile(&self) -> bool {
        matches!(self, Self::Percentile(_, _))
    }

    #[inline]
    pub(crate) fn as_numeric(&self) -> Option<(f32, f32)> {
        match *self {
            Self::Numeric(lo, hi) => Some((lo, hi)),
            Self::Percentile(_, _) => None,
        }
    }
}

/// One asset as the query names it, in `ParsedQuery::assets`' order: its own band math (the
/// last `|expression=` of its `assets=` entry) and its own bands (the last `|bidx=` or
/// `|indexes=` of it). `listed` when it came from `assets=`, not from `asset_bidx` alone.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct AssetEntry {
    pub(crate) name: String,
    pub(crate) expression: Option<String>,
    pub(crate) bands: Option<Vec<u16>>,
    pub(crate) variable: Option<String>,
    pub(crate) group: Option<String>,
    pub(crate) sel: Vec<String>,
    pub(crate) listed: bool,
}

#[derive(Clone)]
pub(crate) struct ParsedQuery {
    pub(super) urls: Vec<String>,
    pub(super) assets: Vec<String>,
    pub(super) asset_bidx: Vec<(String, Vec<u16>)>,
    pub(super) asset_exprs: Vec<(String, String)>,
    /// Each of `assets`, entry by entry, while it is the list as parsed.
    pub(super) asset_entries: Vec<AssetEntry>,
    /// What `asset_bidx=name|...` gives each asset, by name.
    pub(super) asset_bidx_by_name: Vec<(String, Vec<u16>)>,
    /// The assets' own band math as it was folded into `expr_raw`, for typing an array as
    /// numpy types it: each `assets` entry's band math (`None` for a plain asset), one per
    /// raster read, and the request expression over their results. `None` when nothing was
    /// folded.
    pub(super) asset_math_stages: Option<(Vec<Option<String>>, String)>,
    /// The type of the band math's results where the assets' own band math was folded into
    /// it (`expand_stac_asset_bidx`), as numpy types them stage by stage: what an algorithm
    /// over them is given. `None` when the expression is the request's own.
    pub(super) band_math_type: Option<cogzilla_raster::SampleType>,
    /// The ops the band math may compile to: more than an expression as written only where
    /// an algorithm was worked over its outputs (`algorithm_math::over_results`).
    pub(crate) expr_op_budget: usize,
    pub(super) asset_as_band: bool,
    pub(crate) bidx: Vec<u16>,
    pub(crate) rescale: Vec<RescaleSpec>,
    pub(super) colormap: ColormapName,
    pub(super) custom_colormap_json: Option<String>,
    pub(super) color_formula: Option<String>,
    pub(super) resample: ResampleMode,
    pub(super) reproject: ResampleMode,
    pub(super) tile_size: u32,
    pub(super) max_size: u32,
    pub(super) width: Option<u32>,
    pub(super) height: Option<u32>,
    pub(super) orientation_vertical: bool,
    pub(super) pixel_selection: Selection,
    pub(super) quality_expr: Option<String>,
    pub(super) use_epsg: bool,
    pub(super) percentiles: Vec<f64>,
    pub(super) histogram_bins: Option<usize>,
    pub(super) histogram_edges: Option<Vec<f64>>,
    pub(super) histogram_range: Option<(f64, f64)>,
    pub(super) categorical: bool,
    pub(super) categories: Vec<f64>,
    pub(super) area_weighted: bool,
    pub(super) webp_quality: Option<f32>,
    pub(super) jpeg_quality: u8,
    pub(crate) expr_raw: Option<String>,
    pub(crate) nodata: Option<f32>,
    pub(crate) unscale: bool,
    pub(super) strict: bool,
    pub(super) return_mask: bool,
    pub(super) return_geometry: bool,
    pub(super) zones_url: Option<String>,
    pub(super) id_field: Option<String>,
    pub(super) columns: Option<Vec<String>>,
    pub(super) shape_mask: bool,
    pub(super) buffer: f32,
    pub(super) alg_buffer: Option<f32>,
    pub(super) coord_crs_3857: bool,
    pub(super) coord_crs: Option<cogzilla_proj::CrsModel>,
    pub(super) coord_crs_epsg: Option<u16>,
    pub(super) dst_crs: Option<(cogzilla_proj::CrsModel, u16)>,
    pub(super) bounds_crs: Option<(cogzilla_proj::CrsModel, u16)>,
    pub(super) bbox_crs: Option<(cogzilla_proj::CrsModel, u16)>,
    pub(super) bbox_param: Option<[f64; 4]>,
    pub(super) format_param: Option<String>,
    pub(super) minzoom: Option<u8>,
    pub(super) maxzoom: Option<u8>,
    pub(super) tile_format: Option<String>,
    pub(super) tile_scale: Option<u32>,
    pub(crate) algorithm: Option<String>,
    pub(super) azimuth: f32,
    pub(super) azimuth_param: Option<f32>,
    pub(super) altitude: Option<f32>,
    pub(super) z_factor: f32,
    pub(super) blend_intensity: f32,
    pub(super) multidirectional: bool,
    pub(super) curvature_kind: cogzilla_raster::CurvatureKind,
    pub(super) openness_kind: cogzilla_raster::OpennessKind,
    pub(super) radius: Option<u8>,
    pub(super) tpi_radius_m: Option<f32>,
    pub(super) dem_normalize: bool,
    pub(super) directions: u8,
    pub(super) penumbra_deg: f32,
    pub(super) cast_shadows: bool,
    pub(super) ambient_svf: f32,
    pub(super) shadow_radius: u8,
    pub(crate) threshold: f32,
    pub(super) contour_increment: f32,
    pub(super) contour_thickness: u32,
    pub(super) contour_minz: f32,
    pub(super) contour_maxz: f32,
    pub(super) minz_opt: Option<f32>,
    pub(super) maxz_opt: Option<f32>,
    pub(super) speckle_window: u8,
    pub(super) speckle_looks: f32,
    pub(super) speckle_to_db: bool,
    pub(super) complex_mode: Option<cogzilla_raster::ComplexMode>,
    pub(super) complex_mode_error: Option<String>,
    /// Optional explicit `f64` contour levels (`increment`, `minz`, `maxz`) from top-level query
    /// parameters or `algorithm_params` for lossless vector contour extraction (#734).
    pub(super) contour_increment_f64: Option<f64>,
    pub(super) contour_minz_f64: Option<f64>,
    pub(super) contour_maxz_f64: Option<f64>,
    pub(crate) cast_dtype: Option<String>,
    /// `algorithm_params` as given, when it is a JSON object.
    pub(super) algorithm_params: Option<serde_json::Map<String, serde_json::Value>>,
    /// What TiTiler's model of the algorithm says of its parameters, which it answers `400`.
    pub(super) algorithm_error: Option<String>,
    /// `algorithm_params` as given when it is not JSON, which FastAPI answers `422`.
    pub(super) algorithm_params_unread: Option<String>,
    pub(super) colormap_explicit: bool,
    pub(super) colormap_name_set: bool,
    pub(super) colormap_type_linear: bool,
    /// True when `?max_size=0` was explicitly requested (full native resolution, no overview step-down).
    pub(super) max_size_zero: bool,
    /// Optional Zarr selection parameters shared with `/stac/*` polymorphic Zarr assets.
    pub(super) zarr_variable: Option<String>,
    pub(super) zarr_group: Option<String>,
    pub(super) zarr_sel: Vec<String>,
    pub(super) zarr_decode_times: bool,
    /// Optional RPC00B sensor-model & live DEM orthorectification parameters (#787).
    pub(crate) rpc_override: Option<bool>,
    pub(crate) rpc_height: Option<f64>,
    pub(crate) dem_url: Option<String>,
    pub(crate) rpc_height_offset: f64,
    /// Dynamic mosaic catalog query filters (`datetime`, `collections`, CQL2 `filter` + `filter-lang`,
    /// `scan_limit`, `sort_by_datetime`) used by `/mosaic/{name}/*` and GeoParquet `/mosaic/tiles`.
    pub(super) datetime: Option<String>,
    pub(super) collections: Vec<String>,
    pub(super) filter: Option<String>,
    pub(super) filter_lang: Option<String>,
    pub(super) scan_limit: Option<usize>,
    pub(super) sort_by_datetime: Option<bool>,
    /// Bounded dual/multi-window mosaic temporal parameters (`datetime_a`..`datetime_d`,
    /// repeatable `datetime=`, and per-window `pixel_selection_{a..d}`).
    pub(super) datetime_a: Option<String>,
    pub(super) datetime_b: Option<String>,
    pub(super) datetime_c: Option<String>,
    pub(super) datetime_d: Option<String>,
    pub(super) pixel_selection_a: Option<Selection>,
    pub(super) pixel_selection_b: Option<Selection>,
    pub(super) pixel_selection_c: Option<Selection>,
    pub(super) pixel_selection_d: Option<Selection>,
    pub(super) datetimes: Vec<String>,
    /// Optional GeoTIFF / COG output encoding parameters (`?tiff_compression=`, `?tiff_predictor=`,
    /// `?tiff_tiled=`, `?tiff_tile_size=`, `?tiff_overviews=`). Defaults preserve legacy
    /// uncompressed Classic single-strip GeoTIFFs.
    pub(crate) tiff_compression: crate::geotiff::GeoTiffCompression,
    pub(crate) tiff_predictor: crate::geotiff::GeoTiffPredictor,
    pub(crate) tiff_tiled: bool,
    pub(crate) tiff_tile_size: Option<u32>,
    pub(crate) tiff_overviews: bool,
    /// Parameter names present in the query, for per-route validation.
    pub(super) keys: Vec<String>,
    /// Values that could not be parsed or name something unsupported.
    pub(super) errors: Vec<String>,
}

/// One resolved temporal epoch window (`datetime_a`..`datetime_d` or repeatable `datetime=`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct EpochWindow {
    pub(crate) datetime: String,
    pub(crate) pixel_selection: Option<Selection>,
}

impl ParsedQuery {
    /// Drop the entry-by-entry record of the assets, for a caller that has replaced the
    /// assets' options by name: their readers then read those (`stac_entry_options`).
    #[cfg_attr(not(feature = "pgstac"), allow(dead_code))]
    pub(super) fn forget_asset_entries(&mut self) {
        self.asset_entries.clear();
        self.asset_bidx_by_name.clear();
    }

    /// True when the query requests multi-window temporal mosaic differencing
    /// (`datetime_a`/`datetime_b`..`datetime_d` or repeatable `datetime=` with >= 2 windows).
    #[inline]
    pub(crate) fn has_temporal_windows(&self) -> bool {
        self.datetime_a.is_some()
            || self.datetime_b.is_some()
            || self.datetime_c.is_some()
            || self.datetime_d.is_some()
            || self.datetimes.len() > 1
    }

    /// Resolve and validate the ordered temporal windows (`2..=4` epochs) for dual/multi-window
    /// mosaic differencing. Returns an empty `Vec` when no multi-window parameters were passed.
    pub(crate) fn temporal_windows(&self) -> Result<Vec<EpochWindow>, EngineError> {
        let has_named = self.datetime_a.is_some()
            || self.datetime_b.is_some()
            || self.datetime_c.is_some()
            || self.datetime_d.is_some();
        if has_named && self.datetimes.len() > 1 {
            return Err(EngineError::BadRequest(
                "cannot mix datetime_a/datetime_b with repeatable datetime= parameters".into(),
            ));
        }
        if has_named {
            let slots = [
                (self.datetime_a.as_deref(), self.pixel_selection_a),
                (self.datetime_b.as_deref(), self.pixel_selection_b),
                (self.datetime_c.as_deref(), self.pixel_selection_c),
                (self.datetime_d.as_deref(), self.pixel_selection_d),
            ];
            let mut windows = Vec::new();
            let mut saw_none = false;
            for (dt_opt, ps_opt) in slots {
                match dt_opt {
                    Some(_dt) if saw_none => {
                        return Err(EngineError::BadRequest(
                            "temporal windows datetime_a..datetime_d must be contiguous without gaps"
                                .into(),
                        ));
                    }
                    Some(dt) => windows.push(EpochWindow {
                        datetime: dt.to_string(),
                        pixel_selection: ps_opt,
                    }),
                    None => saw_none = true,
                }
            }
            if windows.len() < 2 {
                return Err(EngineError::BadRequest(
                    "dual-window mosaic differencing requires both datetime_a and datetime_b"
                        .into(),
                ));
            }
            return Ok(windows);
        }
        if self.datetimes.len() > 1 {
            if self.datetimes.len() > 4 {
                return Err(EngineError::BadRequest(format!(
                    "too many temporal windows ({}; max 4)",
                    self.datetimes.len()
                )));
            }
            let mut windows = Vec::with_capacity(self.datetimes.len());
            for (idx, dt) in self.datetimes.iter().enumerate() {
                if !validate_stac_datetime_range(dt) {
                    return Err(EngineError::BadRequest(format!(
                        "invalid datetime='{dt}' for temporal window t{}",
                        idx + 1
                    )));
                }
                let ps_opt = match idx {
                    0 => self.pixel_selection_a,
                    1 => self.pixel_selection_b,
                    2 => self.pixel_selection_c,
                    3 => self.pixel_selection_d,
                    _ => None,
                };
                windows.push(EpochWindow {
                    datetime: dt.clone(),
                    pixel_selection: ps_opt,
                });
            }
            return Ok(windows);
        }
        Ok(Vec::new())
    }

    /// Build the [`crate::geotiff::GeoTiffWriteOptions`] from `?tiff_*` query parameters.
    #[inline]
    pub(crate) fn geotiff_write_options(&self) -> crate::geotiff::GeoTiffWriteOptions {
        crate::geotiff::GeoTiffWriteOptions {
            compression: self.tiff_compression,
            predictor: self.tiff_predictor,
            tile_size: self.tiff_tile_size.or_else(|| self.tiff_tiled.then_some(256)),
            overviews: self.tiff_overviews,
            ..crate::geotiff::GeoTiffWriteOptions::default()
        }
    }
}

impl ParsedQuery {
    #[inline]
    pub(crate) fn ortho_options(&self) -> crate::ortho::OrthoOptions {
        crate::ortho::OrthoOptions {
            rpc_override: self.rpc_override,
            rpc_height: self.rpc_height,
            dem_url: self.dem_url.clone(),
            rpc_height_offset: self.rpc_height_offset,
        }
    }

    pub(super) fn parse_color_formula(&self) -> Result<Option<ColorFormula>, EngineError> {
        self.color_formula
            .as_deref()
            .map(ColorFormula::parse)
            .transpose()
            .map_err(EngineError::BadRequest)
    }

    #[inline]
    pub(crate) fn has_percentile_rescale(&self) -> bool {
        self.rescale.iter().any(RescaleSpec::is_percentile)
    }

    #[inline]
    pub(super) fn first_numeric_rescale(&self) -> Result<Option<(f32, f32)>, EngineError> {
        match self.rescale.first() {
            None => Ok(None),
            Some(RescaleSpec::Numeric(mn, mx)) => Ok(Some((*mn, *mx))),
            Some(RescaleSpec::Percentile(_, _)) => Err(EngineError::BadRequest(
                "rescale=auto / percentile rescale is not supported on this route; supply numeric min,max"
                    .into(),
            )),
        }
    }

    #[inline]
    pub(super) fn numeric_rescale_at(&self, idx: usize) -> Result<Option<(f32, f32)>, EngineError> {
        match self.rescale.get(idx) {
            None => Ok(None),
            Some(RescaleSpec::Numeric(mn, mx)) => Ok(Some((*mn, *mx))),
            Some(RescaleSpec::Percentile(_, _)) => Err(EngineError::BadRequest(
                "rescale=auto / percentile rescale is not supported on this route; supply numeric min,max"
                    .into(),
            )),
        }
    }

    pub(super) fn numeric_rescales(&self) -> Result<Vec<(f32, f32)>, EngineError> {
        let mut out = Vec::with_capacity(self.rescale.len());
        for r in &self.rescale {
            match *r {
                RescaleSpec::Numeric(mn, mx) => out.push((mn, mx)),
                RescaleSpec::Percentile(_, _) => {
                    return Err(EngineError::BadRequest(
                        "rescale=auto / percentile rescale is not supported on this route; supply numeric min,max"
                            .into(),
                    ));
                }
            }
        }
        Ok(out)
    }
}

/// Shared boolean query-parameter decoder across all route stacks (exact match, no whitespace trimming).
pub(super) fn parse_bool(v: &str) -> Option<bool> {
    match v.to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" | "t" | "y" => Some(true),
        "false" | "0" | "no" | "off" | "f" | "n" => Some(false),
        _ => None,
    }
}

/// Percent-decode, trim, then parse a boolean query parameter.
pub(super) fn parse_bool_encoded(v: &str) -> Option<bool> {
    parse_bool(percent_decode(v).trim())
}

/// Parse a `nodata` query value (`nan`, `inf`, `-inf`, or a finite `f32`).
pub(super) fn parse_nodata_value(raw: &str) -> Option<f32> {
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("nan") {
        Some(f32::NAN)
    } else if trimmed.eq_ignore_ascii_case("inf") || trimmed.eq_ignore_ascii_case("+inf") {
        Some(f32::INFINITY)
    } else if trimmed.eq_ignore_ascii_case("-inf") {
        Some(f32::NEG_INFINITY)
    } else if let Ok(nd) = trimmed.parse::<f32>()
        && nd.is_finite()
    {
        Some(nd)
    } else {
        None
    }
}

/// Parse `histogram_bins` (either an integer bin count in `1..=max_count` or a comma-separated
/// edge list of length `2..=max_edges`).
pub(super) fn parse_histogram_bins_spec(
    raw: &str,
    max_count: usize,
    max_edges: usize,
    strict_monotonic: bool,
) -> Result<HistogramBinsSpec, &'static str> {
    if raw.contains(',') {
        let mut edges = Vec::new();
        for tok in raw
            .trim_matches(|c| c == '[' || c == ']')
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            match tok.parse::<f64>() {
                Ok(e) if e.is_finite() => edges.push(e),
                _ => return Err("expected numeric histogram_bins edge list"),
            }
        }
        let monotonic = if strict_monotonic {
            edges.windows(2).all(|w| w[0] < w[1])
        } else {
            edges.windows(2).all(|w| w[0] <= w[1])
        };
        if edges.len() >= 2 && edges.len() <= max_edges && monotonic {
            Ok(HistogramBinsSpec::Edges(edges))
        } else {
            Err("expected strictly increasing histogram_bins edge list (2..=1001 edges)")
        }
    } else {
        match raw.trim().parse::<usize>() {
            Ok(n) if (1..=max_count).contains(&n) => Ok(HistogramBinsSpec::Count(n)),
            _ => Err("expected histogram_bins in 1..=1000 or comma-separated edge list"),
        }
    }
}

/// Parse `histogram_range=min,max` (optionally bracketed `[min,max]`).
pub(super) fn parse_histogram_range_spec(
    raw: &str,
    allow_equal: bool,
) -> Result<(f64, f64), &'static str> {
    let parts: Vec<&str> = raw
        .trim_matches(|c| c == '[' || c == ']')
        .split(',')
        .map(str::trim)
        .collect();
    if parts.len() == 2
        && let (Ok(lo), Ok(hi)) = (parts[0].parse::<f64>(), parts[1].parse::<f64>())
        && lo.is_finite()
        && hi.is_finite()
        && if allow_equal { lo <= hi } else { lo < hi }
    {
        Ok((lo, hi))
    } else {
        Err("expected histogram_range=min,max with min < max")
    }
}

/// Strict `histogram_range=min,max` parser for pgSTAC routes (rejects brackets and whitespace).
#[cfg_attr(not(feature = "pgstac"), allow(dead_code))]
pub(super) fn parse_histogram_range_strict(
    raw: &str,
    allow_equal: bool,
) -> Result<(f64, f64), &'static str> {
    if let Some((a, b)) = raw.split_once(',')
        && let (Ok(lo), Ok(hi)) = (a.parse::<f64>(), b.parse::<f64>())
        && lo.is_finite()
        && hi.is_finite()
        && if allow_equal { lo <= hi } else { lo < hi }
    {
        Ok((lo, hi))
    } else {
        Err("expected histogram_range=min,max")
    }
}

/// Validate a STAC RFC3339 datetime or interval (`start/end`, `../end`, `start/..`, or instant).
pub(super) fn validate_stac_datetime_range(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return false;
    }
    let parts: Vec<&str> = trimmed.split('/').collect();
    if parts.len() > 2 {
        return false;
    }
    let is_open = |p: &str| matches!(p, "" | "..");
    if parts.iter().all(|p| is_open(p)) {
        return false;
    }
    parts
        .iter()
        .all(|p| is_open(p) || looks_like_rfc3339_datetime(p))
}

/// Whether `s` is a date, or a date and a time, as RFC 3339 writes them.
pub(crate) fn looks_like_rfc3339_datetime(s: &str) -> bool {
    let b = s.as_bytes();
    let digits = |from: usize, n: usize| {
        b.get(from..from + n)
            .is_some_and(|d| d.iter().all(u8::is_ascii_digit))
    };
    if !(digits(0, 4)
        && b.get(4) == Some(&b'-')
        && digits(5, 2)
        && b.get(7) == Some(&b'-')
        && digits(8, 2))
    {
        return false;
    }
    if b.len() == 10 {
        return true;
    }
    if !(matches!(b[10], b'T' | b't' | b' ' | b'_')
        && digits(11, 2)
        && b.get(13) == Some(&b':')
        && digits(14, 2))
    {
        return false;
    }
    let mut at = 16;
    if b.get(at) == Some(&b':') && digits(at + 1, 2) {
        at += 3;
        if b.get(at) == Some(&b'.') {
            at += 1;
            let start = at;
            while b.get(at).is_some_and(u8::is_ascii_digit) {
                at += 1;
            }
            if at == start {
                return false;
            }
        }
    }
    match &b[at..] {
        [] | [b'Z' | b'z'] => true,
        [b'+' | b'-', rest @ ..] => {
            matches!(rest, [h1, h2, b':', m1, m2] | [h1, h2, m1, m2] if [h1, h2, m1, m2].iter().all(|c| c.is_ascii_digit()))
        }
        _ => false,
    }
}

/// Parse any supported rasterio / TiTiler resampling method name (lowercase).
pub(super) fn parse_resample_mode(raw: &str) -> Option<ResampleMode> {
    match raw {
        "nearest" => Some(ResampleMode::Nearest),
        "bilinear" => Some(ResampleMode::Bilinear),
        "cubic" => Some(ResampleMode::Cubic),
        "cubic_spline" | "cubicspline" => Some(ResampleMode::CubicSpline),
        "lanczos" => Some(ResampleMode::Lanczos),
        "average" => Some(ResampleMode::Average),
        "mode" => Some(ResampleMode::Mode),
        "gauss" => Some(ResampleMode::Gauss),
        "rms" => Some(ResampleMode::Rms),
        "min" => Some(ResampleMode::Min),
        "max" => Some(ResampleMode::Max),
        "med" => Some(ResampleMode::Med),
        "q1" => Some(ResampleMode::Q1),
        "q3" => Some(ResampleMode::Q3),
        "sum" => Some(ResampleMode::Sum),
        _ => None,
    }
}

/// Strict rasterio per-parameter resampling validation (`resampling` vs `reproject`):
/// `gauss` is read-only; `max`, `min`, `med`, `q1`, `q3`, `sum` are warp-only;
/// `cubicspline` (without underscore) is not rasterio's spelling.
#[cfg_attr(not(feature = "pgstac"), allow(dead_code))]
pub(super) fn parse_resample_mode_strict(parameter: &str, method: &str) -> Option<ResampleMode> {
    let of_the_warp = parameter == "reproject";
    match method {
        "gauss" if of_the_warp => None,
        "max" | "min" | "med" | "q1" | "q3" | "sum" if !of_the_warp => None,
        "cubicspline" => None,
        _ => parse_resample_mode(method),
    }
}

pub(super) fn parse_query(q: Option<&str>) -> ParsedQuery {
    let mut pq = ParsedQuery {
        urls: Vec::new(),
        assets: Vec::new(),
        asset_bidx: Vec::new(),
        asset_exprs: Vec::new(),
        asset_entries: Vec::new(),
        asset_bidx_by_name: Vec::new(),
        asset_math_stages: None,
        band_math_type: None,
        expr_op_budget: cogzilla_kernel::ExprProgram::MAX_OPS,
        asset_as_band: false,
        bidx: Vec::new(),
        rescale: Vec::new(),
        colormap: ColormapName::Grayscale,
        custom_colormap_json: None,
        color_formula: None,
        resample: ResampleMode::Nearest,
        reproject: ResampleMode::Nearest,
        tile_size: 256,
        max_size: 1024,
        width: None,
        height: None,
        orientation_vertical: false,
        pixel_selection: Selection::First,
        quality_expr: None,
        use_epsg: false,
        percentiles: Vec::new(),
        histogram_bins: None,
        histogram_edges: None,
        histogram_range: None,
        categorical: false,
        categories: Vec::new(),
        area_weighted: true,
        webp_quality: None,
        jpeg_quality: 85,
        expr_raw: None,
        nodata: None,
        unscale: false,
        strict: false,
        return_mask: true,
        return_geometry: true,
        zones_url: None,
        id_field: None,
        columns: None,
        shape_mask: true,
        buffer: 0.0,
        alg_buffer: None,
        coord_crs_3857: false,
        coord_crs: None,
        coord_crs_epsg: None,
        dst_crs: None,
        bounds_crs: None,
        bbox_crs: None,
        bbox_param: None,
        format_param: None,
        minzoom: None,
        maxzoom: None,
        tile_format: None,
        tile_scale: None,
        algorithm: None,
        azimuth: 315.0,
        azimuth_param: None,
        altitude: None,
        z_factor: 1.0,
        blend_intensity: 0.6,
        multidirectional: false,
        curvature_kind: cogzilla_raster::CurvatureKind::Mean,
        openness_kind: cogzilla_raster::OpennessKind::Positive,
        radius: None,
        tpi_radius_m: None,
        dem_normalize: false,
        directions: 8,
        penumbra_deg: 0.53,
        cast_shadows: false,
        ambient_svf: 0.0,
        shadow_radius: 32,
        threshold: 127.0,
        contour_increment: 35.0,
        contour_thickness: 1,
        contour_minz: -12000.0,
        contour_maxz: 8000.0,
        minz_opt: None,
        maxz_opt: None,
        speckle_window: 7,
        speckle_looks: 1.0,
        speckle_to_db: false,
        complex_mode: None,
        complex_mode_error: None,
        contour_increment_f64: None,
        contour_minz_f64: None,
        contour_maxz_f64: None,
        cast_dtype: None,
        algorithm_params: None,
        algorithm_error: None,
        algorithm_params_unread: None,
        colormap_explicit: false,
        colormap_name_set: false,
        colormap_type_linear: false,
        max_size_zero: false,
        zarr_variable: None,
        zarr_group: None,
        zarr_sel: Vec::new(),
        zarr_decode_times: true,
        rpc_override: None,
        rpc_height: None,
        dem_url: None,
        rpc_height_offset: 0.0,
        datetime: None,
        collections: Vec::new(),
        filter: None,
        filter_lang: None,
        scan_limit: None,
        sort_by_datetime: None,
        datetime_a: None,
        datetime_b: None,
        datetime_c: None,
        datetime_d: None,
        pixel_selection_a: None,
        pixel_selection_b: None,
        pixel_selection_c: None,
        pixel_selection_d: None,
        datetimes: Vec::new(),
        tiff_compression: crate::geotiff::GeoTiffCompression::None,
        tiff_predictor: crate::geotiff::GeoTiffPredictor::Auto,
        tiff_tiled: false,
        tiff_tile_size: None,
        tiff_overviews: false,
        keys: Vec::new(),
        errors: Vec::new(),
    };
    let Some(q) = q else { return pq };
    let mut pq_errors: Vec<String> = Vec::new();
    for pair in q.split('&') {
        if pair.is_empty() {
            continue;
        }
        let Some((k, v)) = pair.split_once('=') else {
            continue;
        };
        let k = query_key(k);
        let k = k.as_ref();
        pq.keys.push(k.to_string());
        let mut bad = |what: &str| pq_errors.push(format!("invalid {k}={}: {what}", percent_decode(v)));
        match k {
            // Decode `+` as space per `application/x-www-form-urlencoded` so standard HTTP clients
            // (`httpx`, `requests`, `urllib.parse.urlencode`) work on paths with spaces; literal `+`
            // is sent as `%2B`.
            "url" => pq.urls.push(percent_decode(v)),
            "assets" => {
                // Preserve literal `+` in per-asset expressions (`assets=red|expression=b1+1`).
                let dec = percent_decode_opts(v, false);
                if dec.contains('|') {
                    // TiTiler `assets=name|bidx=1,2,3`, `assets=name|indexes=1,2,3`, or `assets=name|expression=b1*2`
                    let mut parts = dec.split('|');
                    let asset_name = parts.next().map(str::trim).unwrap_or("");
                    let mut parsed = Vec::new();
                    let mut entry_bands: Option<Vec<u16>> = None;
                    let mut entry_expr: Option<&str> = None;
                    let mut entry_variable: Option<String> = None;
                    let mut entry_group: Option<String> = None;
                    let mut entry_sel: Vec<String> = Vec::new();
                    for opt in parts {
                        if let Some(bidx_str) = opt
                            .strip_prefix("bidx=")
                            .or_else(|| opt.strip_prefix("indexes="))
                        {
                            let mut these = Vec::new();
                            for tok in bidx_str.split(',') {
                                match tok.trim().parse::<u16>() {
                                    Ok(b) if b >= 1 => these.push(b),
                                    _ => bad("expected positive integer band indices in |bidx="),
                                }
                            }
                            parsed.extend_from_slice(&these);
                            entry_bands = Some(these);
                        } else if let Some(expr_str) = opt.strip_prefix("expression=") {
                            let expr_str = expr_str.trim();
                            if !expr_str.is_empty() {
                                entry_expr = Some(expr_str);
                            }
                        } else if let Some(var_str) = opt.strip_prefix("variable=") {
                            let var_str = var_str.trim();
                            if var_str.is_empty() {
                                bad("expected variable name in |variable=");
                            } else {
                                entry_variable = Some(var_str.to_string());
                            }
                        } else if let Some(grp_str) = opt.strip_prefix("group=") {
                            entry_group = Some(grp_str.trim().to_string());
                        } else if let Some(sel_str) = opt.strip_prefix("sel=") {
                            let sel_str = sel_str.trim();
                            if sel_str.is_empty() {
                                bad("expected dim=value in |sel=");
                            } else {
                                push_sel_spec(&mut entry_sel, sel_str);
                            }
                        }
                    }
                    if !asset_name.is_empty() {
                        pq.assets.push(asset_name.to_string());
                        pq.asset_entries.push(AssetEntry {
                            name: asset_name.to_string(),
                            expression: entry_expr.map(str::to_string),
                            bands: entry_bands.filter(|b| !b.is_empty()),
                            variable: entry_variable,
                            group: entry_group,
                            sel: entry_sel,
                            listed: true,
                        });
                    }
                    // One per `assets=` entry, the last `|expression=` of it: an asset asked
                    // for twice keeps both.
                    if let Some(expr_str) = entry_expr.filter(|_| !asset_name.is_empty()) {
                        pq.asset_exprs.push((asset_name.to_string(), expr_str.to_string()));
                    }
                    if !asset_name.is_empty() && !parsed.is_empty() {
                        if let Some((_, existing)) =
                            pq.asset_bidx.iter_mut().find(|(n, _)| n == asset_name)
                        {
                            existing.extend(parsed);
                        } else {
                            pq.asset_bidx.push((asset_name.to_string(), parsed));
                        }
                    }
                } else {
                    for a in dec.split(',') {
                        if !a.is_empty() {
                            pq.assets.push(a.to_string());
                            pq.asset_entries.push(AssetEntry { name: a.to_string(), listed: true, ..AssetEntry::default() });
                        }
                    }
                }
            }
            "asset_bidx" => {
                let dec = percent_decode(v);
                if let Some((name, bidx_str)) = dec.split_once('|') {
                    let name = name.trim();
                    let mut parsed = Vec::new();
                    for tok in bidx_str.split(',') {
                        match tok.trim().parse::<u16>() {
                            Ok(b) if b >= 1 => parsed.push(b),
                            _ => bad("expected positive integer band indices in asset_bidx"),
                        }
                    }
                    if !name.is_empty() {
                        if !pq.assets.iter().any(|a| a == name) {
                            pq.assets.push(name.to_string());
                            pq.asset_entries.push(AssetEntry { name: name.to_string(), ..AssetEntry::default() });
                        }
                        if !parsed.is_empty() {
                            match pq.asset_bidx_by_name.iter_mut().find(|(n, _)| n == name) {
                                Some((_, existing)) => existing.extend_from_slice(&parsed),
                                None => pq.asset_bidx_by_name.push((name.to_string(), parsed.clone())),
                            }
                        }
                        if !parsed.is_empty() {
                            if let Some((_, existing)) =
                                pq.asset_bidx.iter_mut().find(|(n, _)| n == name)
                            {
                                existing.extend(parsed);
                            } else {
                                pq.asset_bidx.push((name.to_string(), parsed));
                            }
                        }
                    }
                } else {
                    bad("expected asset_bidx=name|1,2,3");
                }
            }
            "asset_as_band" => match parse_bool_encoded(v) {
                Some(b) => pq.asset_as_band = b,
                None => bad("expected boolean"),
            },
            "format" | "f" => pq.format_param = Some(percent_decode(v).to_ascii_lowercase()),
            "bbox" => {
                let dec = percent_decode(v);
                if let Some((b, None)) = parse_bbox4(&dec) {
                    pq.bbox_param = Some(b);
                } else {
                    bad("expected bbox=minx,miny,maxx,maxy");
                }
            }
            "algorithm" => pq.algorithm = Some(percent_decode(v).to_ascii_lowercase()),
            "algorithm_params" => {
                let dec = percent_decode(v);
                match serde_json::from_str::<serde_json::Value>(&dec) {
                    Ok(serde_json::Value::Object(obj)) => {
                        // Read as pydantic's lax mode reads them (`"45"`, `true`); what the
                        // algorithm's model refuses is answered once the algorithm is known
                        // (`algorithm_error`), and a value refused here is not taken.
                        let number = |key: &str| algorithm_params::number(&obj, key).filter(|x| x.is_finite());
                        if let Some(a) = number("azimuth") {
                            // TiTiler's HillShade uses a 90°-rotated azimuth convention
                            // (default 45° == compass 315°); convert to compass degrees
                            // while preserving cogzilla's native `?azimuth=` compass param
                            // and raw compass `azimuth_param` for `shadows`.
                            pq.azimuth = (a as f32 - 90.0).rem_euclid(360.0);
                            pq.azimuth_param = Some((a as f32).rem_euclid(360.0));
                        }
                        if let Some(a) = number("angle_altitude").or_else(|| number("altitude")).or_else(|| number("angle")) {
                            pq.altitude = Some((a as f32).clamp(-90.0, 90.0));
                        }
                        if let Some(z) = number("z_exaggeration").or_else(|| number("z_factor")).or_else(|| number("zfactor")) {
                            pq.z_factor = (z as f32).max(1e-6);
                        }
                        if let Some(t) = number("threshold") {
                            pq.threshold = t as f32;
                        }
                        if let Some(val) = obj.get("output_dtype").or_else(|| obj.get("dtype")) {
                            match val.as_str() {
                                Some(dt) => pq.cast_dtype = Some(dt.to_ascii_lowercase()),
                                None => bad("output_dtype must be a string"),
                            }
                        }
                        if let Some(x) = number("increment").filter(|x| *x > 0.0) {
                            pq.contour_increment = x as f32;
                            pq.contour_increment_f64 = Some(x);
                        }
                        if let Some(t) = number("thickness").filter(|t| (0.0..=10.0).contains(t)) {
                            pq.contour_thickness = t as u32;
                        }
                        if let Some(x) = number("minz") {
                            pq.contour_minz = x as f32;
                            pq.minz_opt = Some(x as f32);
                            pq.contour_minz_f64 = Some(x);
                        }
                        if let Some(b) = number("buffer").filter(|b| (0.0..=99.0).contains(b)) {
                            pq.alg_buffer = Some(b as f32);
                        }
                        if let Some(x) = number("maxz") {
                            pq.contour_maxz = x as f32;
                            pq.maxz_opt = Some(x as f32);
                            pq.contour_maxz_f64 = Some(x);
                        }
                        if let Some(b) = number("blend_intensity") {
                            pq.blend_intensity = (b as f32).clamp(0.0, 1.0);
                        }
                        if let Some(m) = algorithm_params::boolean(&obj, "multidirectional") {
                            pq.multidirectional = m;
                        }
                        if let Some(w) = number("window")
                            .filter(|w| w.fract() == 0.0 && (3.0..=15.0).contains(w) && (*w as i64) % 2 != 0)
                        {
                            pq.speckle_window = w as u8;
                        }
                        if let Some(l) = number("looks")
                            .or_else(|| number("enl"))
                            .filter(|l| (0.25..=256.0).contains(l))
                        {
                            pq.speckle_looks = l as f32;
                        }
                        if let Some(db) = algorithm_params::boolean(&obj, "to_db") {
                            pq.speckle_to_db = db;
                        }
                        if let Some(k) = algorithm_params::string(&obj, "kind") {
                            if let Some(kind) = cogzilla_raster::CurvatureKind::from_str_opt(k) {
                                pq.curvature_kind = kind;
                            }
                            if let Some(okind) = cogzilla_raster::OpennessKind::from_str_opt(k) {
                                pq.openness_kind = okind;
                            }
                        }
                        if let Some(r) = number("radius").filter(|r| r.fract() == 0.0 && (1.0..=64.0).contains(r)) {
                            pq.radius = Some(r as u8);
                        }
                        if let Some(rm) = number("radius_m").filter(|rm| rm.is_finite() && (1.0..=100_000.0).contains(rm)) {
                            pq.tpi_radius_m = Some(rm as f32);
                        }
                        if let Some(norm) = algorithm_params::boolean(&obj, "normalize") {
                            pq.dem_normalize = norm;
                        }
                        if let Some(d) = number("directions").filter(|d| d.fract() == 0.0 && (4.0..=32.0).contains(d)) {
                            pq.directions = d as u8;
                        }
                        if let Some(p) = number("penumbra_deg").filter(|p| (0.0..=10.0).contains(p)) {
                            pq.penumbra_deg = p as f32;
                        }
                        if let Some(cs) = algorithm_params::boolean(&obj, "cast_shadows") {
                            pq.cast_shadows = cs;
                        }
                        if let Some(amb) = number("ambient_svf").filter(|a| (0.0..=1.0).contains(a)) {
                            pq.ambient_svf = amb as f32;
                        }
                        if let Some(sr) = number("shadow_radius").filter(|r| r.fract() == 0.0 && (8.0..=64.0).contains(r)) {
                            pq.shadow_radius = sr as u8;
                        }
                        pq.algorithm_params = Some(obj);
                    }
                    // Not a mapping: TiTiler fails with a 500 there, and a 400 says why here.
                    Ok(_) => pq.algorithm_error = Some("algorithm_params should be a JSON object".into()),
                    // Answered only where an algorithm is applied, as FastAPI's dependency is.
                    Err(_) => pq.algorithm_params_unread = Some(dec),
                }
            }
            "azimuth" => {
                if let Ok(a) = v.parse::<f32>()
                    && a.is_finite()
                {
                    pq.azimuth = a;
                    pq.azimuth_param = None;
                } else {
                    bad("expected a finite number");
                }
            }
            "altitude" | "angle" | "angle_altitude" => {
                if let Ok(a) = v.parse::<f32>()
                    && a.is_finite()
                {
                    pq.altitude = Some(a.clamp(-90.0, 90.0));
                } else {
                    bad("expected a finite number");
                }
            }
            "z_factor" | "zfactor" => {
                if let Ok(z) = v.parse::<f32>()
                    && z.is_finite()
                {
                    pq.z_factor = z.max(1e-6);
                } else {
                    bad("expected a finite number");
                }
            }
            "blend_intensity" => {
                if let Ok(b) = v.parse::<f32>()
                    && b.is_finite()
                {
                    pq.blend_intensity = b.clamp(0.0, 1.0);
                } else {
                    bad("expected a finite number");
                }
            }
            "multidirectional" => match parse_bool_encoded(v) {
                Some(b) => pq.multidirectional = b,
                None => bad("expected boolean"),
            },
            "kind" => {
                let dec = percent_decode(v).to_ascii_lowercase();
                if let Some(kind) = cogzilla_raster::CurvatureKind::from_str_opt(&dec) {
                    pq.curvature_kind = kind;
                } else if let Some(okind) = cogzilla_raster::OpennessKind::from_str_opt(&dec) {
                    pq.openness_kind = okind;
                } else {
                    bad("expected one of mean, profile, planform, tangential, gaussian, positive, negative");
                }
            }
            "radius" => {
                if let Ok(r) = v.parse::<i64>()
                    && (1..=64).contains(&r)
                {
                    pq.radius = Some(r as u8);
                } else {
                    bad("expected an integer between 1 and 64");
                }
            }
            "radius_m" => {
                if let Ok(rm) = v.parse::<f32>()
                    && rm.is_finite()
                    && (1.0..=100_000.0).contains(&rm)
                {
                    pq.tpi_radius_m = Some(rm);
                } else {
                    bad("expected a finite number between 1 and 100000");
                }
            }
            "normalize" => match parse_bool_encoded(v) {
                Some(b) => pq.dem_normalize = b,
                None => bad("expected boolean"),
            },
            "complex_mode" => {
                let dec = percent_decode(v);
                match cogzilla_raster::ComplexMode::from_str_opt(&dec) {
                    Some(m) => {
                        pq.complex_mode = Some(m);
                        pq.complex_mode_error = None;
                    }
                    None => {
                        let msg = format!(
                            "unsupported complex_mode '{dec}' (expected one of: amplitude, intensity, db, phase, real, imag, coherence)"
                        );
                        pq.complex_mode_error = Some(msg.clone());
                        bad(&msg);
                    }
                }
            }
            "directions" => {
                if let Ok(d) = v.parse::<i64>()
                    && (4..=32).contains(&d)
                {
                    pq.directions = d as u8;
                } else {
                    bad("expected an integer between 4 and 32");
                }
            }
            "penumbra_deg" => {
                if let Ok(p) = v.parse::<f32>()
                    && p.is_finite()
                    && (0.0..=10.0).contains(&p)
                {
                    pq.penumbra_deg = p;
                } else {
                    bad("expected a finite number between 0 and 10");
                }
            }
            "cast_shadows" => match parse_bool_encoded(v) {
                Some(b) => pq.cast_shadows = b,
                None => bad("expected boolean"),
            },
            "ambient_svf" => {
                if let Ok(a) = v.parse::<f32>()
                    && a.is_finite()
                    && (0.0..=1.0).contains(&a)
                {
                    pq.ambient_svf = a;
                } else {
                    bad("expected a finite number between 0 and 1");
                }
            }
            "shadow_radius" => {
                if let Ok(r) = v.parse::<i64>()
                    && (8..=64).contains(&r)
                {
                    pq.shadow_radius = r as u8;
                } else {
                    bad("expected an integer between 8 and 64");
                }
            }
            "increment" => {
                if let Ok(x) = percent_decode(v).trim().parse::<f64>()
                    && x.is_finite()
                    && x > 0.0
                {
                    pq.contour_increment = x as f32;
                    pq.contour_increment_f64 = Some(x);
                } else {
                    bad("expected finite contour increment > 0");
                }
            }
            "minz" => {
                if let Ok(x) = percent_decode(v).trim().parse::<f64>()
                    && x.is_finite()
                {
                    pq.contour_minz = x as f32;
                    pq.contour_minz_f64 = Some(x);
                } else {
                    bad("expected finite number");
                }
            }
            "maxz" => {
                if let Ok(x) = percent_decode(v).trim().parse::<f64>()
                    && x.is_finite()
                {
                    pq.contour_maxz = x as f32;
                    pq.contour_maxz_f64 = Some(x);
                } else {
                    bad("expected finite number");
                }
            }
            "bidx" | "indexes" => {
                for part in percent_decode(v).split(',') {
                    match parse_u16_like(part) {
                        Some(0) => bad("band indices are 1-based (>= 1)"),
                        Some(b) => pq.bidx.push(b),
                        None => bad("expected band numbers"),
                    }
                }
            }
            "rescale" => {
                let decoded = percent_decode(v);
                for group in decoded.split(';') {
                    let cleaned = group.trim().trim_matches(|c| c == '[' || c == ']').trim();
                    if cleaned.eq_ignore_ascii_case("auto") {
                        pq.rescale.push(RescaleSpec::Percentile(2.0, 98.0));
                        continue;
                    }
                    let Some((a, b)) = cleaned.split_once(',') else {
                        bad("expected finite min,max, 'auto', or p<lo>,p<hi>");
                        continue;
                    };
                    let (a, b) = (a.trim(), b.trim());
                    if let (Some(pa), Some(pb)) = (
                        a.strip_prefix('p').or_else(|| a.strip_prefix('P')),
                        b.strip_prefix('p').or_else(|| b.strip_prefix('P')),
                    ) {
                        match (pa.parse::<f32>(), pb.parse::<f32>()) {
                            (Ok(lo), Ok(hi))
                                if lo.is_finite()
                                    && hi.is_finite()
                                    && (0.0..=100.0).contains(&lo)
                                    && (0.0..=100.0).contains(&hi) =>
                            {
                                pq.rescale.push(RescaleSpec::Percentile(lo, hi));
                            }
                            _ => bad("percentile rescale p<lo>,p<hi> values must be in 0..=100"),
                        }
                    } else if a.starts_with(['p', 'P']) || b.starts_with(['p', 'P']) {
                        bad("percentile rescale requires both bounds as p<lo>,p<hi>");
                    } else {
                        match (a.parse::<f32>(), b.parse::<f32>()) {
                            (Ok(mn), Ok(mx)) if mn.is_finite() && mx.is_finite() => {
                                pq.rescale.push(RescaleSpec::Numeric(mn, mx));
                            }
                            _ => bad("expected finite min,max"),
                        }
                    }
                }
            }
            "colormap" => {
                let dec = percent_decode(v);
                let trimmed = dec.trim_start();
                if trimmed.starts_with('{') || trimmed.starts_with('[') {
                    pq.custom_colormap_json = Some(dec);
                } else if let Some(cm) = ColormapName::from_str_opt(&dec) {
                    pq.colormap = cm;
                    pq.colormap_explicit = true;
                } else {
                    bad("expected a JSON colormap or a colormap name");
                }
            }
            "colormap_name" => {
                if let Some(cm) = ColormapName::from_str_opt(&percent_decode(v)) {
                    pq.colormap = cm;
                    pq.colormap_explicit = true;
                    pq.colormap_name_set = true;
                } else {
                    bad("unknown colormap (see /colorMaps)");
                }
            }
            "color_formula" => {
                pq.color_formula = Some(percent_decode(v));
            }
            "nodata" => {
                let dec = percent_decode(v);
                match parse_nodata_value(&dec) {
                    Some(nd) => pq.nodata = Some(nd),
                    None => bad("expected a number, nan, inf, or -inf"),
                }
            }
            "unscale" => match parse_bool_encoded(v) {
                Some(b) => pq.unscale = b,
                None => bad("expected boolean"),
            },
            "strict" => match parse_bool_encoded(v) {
                Some(b) => pq.strict = b,
                None => bad("expected boolean"),
            },
            "return_mask" => match parse_bool_encoded(v) {
                Some(b) => pq.return_mask = b,
                None => bad("expected boolean"),
            },
            "return_geometry" => match parse_bool_encoded(v) {
                Some(b) => pq.return_geometry = b,
                None => bad("expected boolean"),
            },
            "zones_url" => {
                let dec = percent_decode(v);
                if !dec.trim().is_empty() {
                    pq.zones_url = Some(dec.trim().to_string());
                } else {
                    bad("zones_url must not be empty");
                }
            }
            "id_field" => {
                let dec = percent_decode(v);
                if !dec.trim().is_empty() {
                    pq.id_field = Some(dec.trim().to_string());
                }
            }
            "columns" => {
                let dec = percent_decode(v);
                let cols = pq.columns.get_or_insert_with(Vec::new);
                for item in dec.split(',') {
                    let trimmed = item.trim();
                    if !trimmed.is_empty() && !cols.iter().any(|c| c == trimmed) {
                        cols.push(trimmed.to_string());
                    }
                }
            }
            "shape_mask" => match parse_bool_encoded(v) {
                Some(b) => pq.shape_mask = b,
                None => bad("expected boolean"),
            },
            "area_weighted" => match parse_bool_encoded(v) {
                Some(b) => pq.area_weighted = b,
                None => bad("expected boolean"),
            },
            "cover_scale" | "all_touched" => {
                // Exact analytical coverage weighting needs no supersampling or binary all_touched toggle;
                // accepted and ignored for TiTiler/rasterio client compatibility.
            }
            "buffer" => {
                if let Ok(buf) = v.parse::<f32>()
                    && buf.is_finite()
                {
                    pq.buffer = buf.clamp(0.0, 256.0);
                } else {
                    bad("expected a finite number");
                }
            }
            "coord_crs" => {
                let dec = percent_decode(v);
                match parse_coord_crs_with_epsg(&dec) {
                    Ok((crs, epsg)) => {
                        pq.coord_crs_3857 = matches!(crs, cogzilla_proj::CrsModel::Epsg3857);
                        pq.coord_crs = Some(crs);
                        pq.coord_crs_epsg = Some(epsg);
                    }
                    Err(msg) => bad(&msg),
                }
            }
            "resample" | "resampling" => {
                let dec = percent_decode(v).to_ascii_lowercase();
                match parse_resample_mode(&dec) {
                    Some(m) => pq.resample = m,
                    None => {
                        bad("unsupported resampling method");
                        pq.resample = ResampleMode::Nearest;
                    }
                }
            }
            "reproject" => {
                let dec = percent_decode(v).to_ascii_lowercase();
                match parse_resample_mode(&dec) {
                    Some(m) => pq.reproject = m,
                    None => {
                        bad("unsupported reproject method");
                        pq.reproject = ResampleMode::Nearest;
                    }
                }
            }
            "tile_size" | "tilesize" | "size" => {
                let max_ts = crate::config::Config::global().max_tilesize;
                match parse_u32_like(v) {
                    Some(sz) if (1..=max_ts).contains(&sz) => pq.tile_size = sz,
                    _ => bad(&format!("expected a tile size from 1 to {max_ts}")),
                }
            }
            "scale" => match parse_u32_like(v) {
                Some(sc) if (1..=4).contains(&sc) => pq.tile_size = sc * 256,
                _ => bad("expected scale in 1..=4"),
            },
            "tile_scale" => match parse_u32_like(v) {
                Some(sc) if (1..=4).contains(&sc) => pq.tile_scale = Some(sc),
                _ => bad("expected tile_scale in 1..=4"),
            },
            "max_size" => {
                if let Some(ms) = parse_u32_like(v) {
                    // TiTiler treats max_size=0 as full native resolution (capped at 4096 for image routes).
                    pq.max_size_zero = ms == 0;
                    pq.max_size = if ms == 0 { 4096 } else { ms.clamp(1, 4096) };
                } else {
                    bad("expected a number");
                }
            }
            "quality" if v != "lossless" => {
                if let Ok(qual) = v.parse::<f32>()
                    && qual.is_finite()
                {
                    pq.webp_quality = Some(qual.clamp(1.0, 100.0));
                    pq.jpeg_quality = qual.round().clamp(1.0, 100.0) as u8;
                } else {
                    bad("expected a finite quality in 1..=100 or 'lossless'");
                }
            }
            "expr" | "expression" | "index" => {
                // Standard HTTP clients (httpx, requests, URLSearchParams) form-encode spaces as `+`
                // and literal plus as `%2B`, while raw CLI/browser URLs often write `(b1+b2)` directly.
                // Decode `+` as space when form-encoding markers are present so both work cleanly.
                let lower = v.to_ascii_lowercase();
                let plus_is_space = lower.contains("%2b")
                    || lower.contains("+-")
                    || lower.contains("-+")
                    || lower.contains("+*")
                    || lower.contains("*+")
                    || lower.contains("+/")
                    || lower.contains("/+")
                    || lower.contains("+^")
                    || lower.contains("^+")
                    || lower.contains("++")
                    || lower.contains("+(")
                    || lower.contains(")+")
                    || lower.contains(",+")
                    || lower.contains("+%2f")
                    || lower.contains("%2f+")
                    || lower.contains("+%2a")
                    || lower.contains("%2a+")
                    || lower.contains("+%5e")
                    || lower.contains("%5e+")
                    || lower.contains("+%28")
                    || lower.contains("%28+")
                    || lower.contains("+%29")
                    || lower.contains("%29+")
                    || lower.contains("%2c+")
                    || lower.contains("+%3c")
                    || lower.contains("%3c+")
                    || lower.contains("+%3e")
                    || lower.contains("%3e+")
                    || lower.contains("+%3d")
                    || lower.contains("%3d+")
                    || lower.contains("+%21")
                    || lower.contains("%21+")
                    || lower.contains("+%3b")
                    || lower.contains("%3b+")
                    || lower.contains("+<")
                    || lower.contains("<+")
                    || lower.contains("+>")
                    || lower.contains(">+")
                    || lower.contains("+=")
                    || lower.contains("=+")
                    || lower.contains("+!")
                    || lower.contains("+;")
                    || lower.contains(";+")
                    || lower.contains("+&")
                    || lower.contains("&+")
                    || lower.contains("+|")
                    || lower.contains("|+")
                    || lower.contains("+~")
                    || lower.contains("+%26")
                    || lower.contains("%26+")
                    || lower.contains("+%7c")
                    || lower.contains("%7c+")
                    || lower.contains("+%7e");
                let decoded = percent_decode_opts(v, plus_is_space);
                if !decoded.trim().is_empty() {
                    pq.expr_raw = Some(decoded);
                }
            }
            "padding" => match parse_u32_like(v) {
                Some(p) if p <= 64 => {}
                _ => bad("expected padding in 0..=64"),
            },
            "dst_crs" => {
                let dec = percent_decode(v);
                match parse_coord_crs_with_epsg(&dec) {
                    Ok(pair) => pq.dst_crs = Some(pair),
                    Err(msg) => bad(&msg),
                }
            }
            "crs" => {
                let dec = percent_decode(v);
                match parse_coord_crs_with_epsg(&dec) {
                    Ok(pair) => pq.bounds_crs = Some(pair),
                    Err(msg) => bad(&msg),
                }
            }
            "bbox-crs" | "bbox_crs" => {
                let dec = percent_decode(v);
                match parse_coord_crs_with_epsg(&dec) {
                    Ok(pair) => pq.bbox_crs = Some(pair),
                    Err(msg) => bad(&msg),
                }
            }
            "minzoom" => match parse_u8_like(v) {
                Some(z) if z <= 30 => pq.minzoom = Some(z),
                _ => bad("expected minzoom in 0..=30"),
            },
            "maxzoom" => match parse_u8_like(v) {
                Some(z) if z <= 30 => pq.maxzoom = Some(z),
                _ => bad("expected maxzoom in 0..=30"),
            },
            "tile_format" => {
                let fmt = percent_decode(v).to_ascii_lowercase();
                if parse_ext_format(&fmt, None, 85).is_ok()
                    || matches!(fmt.as_str(), "mvt" | "pbf" | "geojson")
                {
                    pq.tile_format = Some(fmt);
                } else {
                    bad("unsupported tile_format (use png, webp, jpg, f32, npy, mvt, pbf, or geojson)");
                }
            }
            "width" => match parse_u32_like(v) {
                Some(n) if (1..=4096).contains(&n) => pq.width = Some(n),
                _ => bad("expected width in 1..=4096"),
            },
            "height" => match parse_u32_like(v) {
                Some(n) if (1..=4096).contains(&n) => pq.height = Some(n),
                _ => bad("expected height in 1..=4096"),
            },
            "orientation" => match v.to_ascii_lowercase().as_str() {
                "horizontal" => pq.orientation_vertical = false,
                "vertical" => pq.orientation_vertical = true,
                _ => bad("expected horizontal or vertical"),
            },
            "use_epsg" => match parse_bool_encoded(v) {
                Some(b) => pq.use_epsg = b,
                None => bad("expected boolean"),
            },
            "p" => {
                let dec = percent_decode(v);
                for tok in dec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                    match tok.parse::<f64>() {
                        Ok(p) if p.is_finite() && (0.0..=100.0).contains(&p) => pq.percentiles.push(p),
                        _ => bad("expected percentile p in 0..=100"),
                    }
                }
            }
            "histogram_bins" => {
                let dec = percent_decode(v);
                match parse_histogram_bins_spec(&dec, 1000, 1001, true) {
                    Ok(HistogramBinsSpec::Count(n)) => pq.histogram_bins = Some(n),
                    Ok(HistogramBinsSpec::Edges(edges)) => pq.histogram_edges = Some(edges),
                    Err(msg) => bad(msg),
                }
            }
            "histogram_range" => {
                let dec = percent_decode(v);
                match parse_histogram_range_spec(&dec, false) {
                    Ok(range) => pq.histogram_range = Some(range),
                    Err(msg) => bad(msg),
                }
            }
            "categorical" => match parse_bool_encoded(v) {
                Some(b) => pq.categorical = b,
                None => bad("expected boolean"),
            },
            "c" => {
                let dec = percent_decode(v);
                for tok in dec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                    match tok.parse::<f64>() {
                        Ok(c) if c.is_finite() => pq.categories.push(c),
                        _ => bad("expected numeric category value"),
                    }
                }
            }
            "pixel_selection" => match parse_pixel_selection(v) {
                Some(ps) => pq.pixel_selection = ps,
                None => pq_errors.push(format!(
                    "unsupported pixel_selection '{v}' (expected first, highest, lowest, mean, median, stdev, count, lastbandlow, lastbandhigh, iqr, medoid, quality_high, quality_low, p1..p99, or percentile_1..percentile_99)"
                )),
            },
            "pixel_selection_a" => match parse_pixel_selection(v) {
                Some(ps) => pq.pixel_selection_a = Some(ps),
                None => bad("unsupported pixel_selection_a"),
            },
            "pixel_selection_b" => match parse_pixel_selection(v) {
                Some(ps) => pq.pixel_selection_b = Some(ps),
                None => bad("unsupported pixel_selection_b"),
            },
            "pixel_selection_c" => match parse_pixel_selection(v) {
                Some(ps) => pq.pixel_selection_c = Some(ps),
                None => bad("unsupported pixel_selection_c"),
            },
            "pixel_selection_d" => match parse_pixel_selection(v) {
                Some(ps) => pq.pixel_selection_d = Some(ps),
                None => bad("unsupported pixel_selection_d"),
            },
            _ if k.starts_with("pixel_selection_") => {
                bad("at most 4 temporal windows (pixel_selection_a..pixel_selection_d) are supported");
            }
            "datetime" => {
                let dec = percent_decode(v);
                let tr = dec.trim();
                if !tr.is_empty() {
                    pq.datetime = Some(tr.to_string());
                    pq.datetimes.push(tr.to_string());
                }
            }
            "datetime_a" | "datetime_b" | "datetime_c" | "datetime_d" => {
                let dec = percent_decode(v);
                let tr = dec.trim();
                if tr.is_empty() || !validate_stac_datetime_range(tr) {
                    bad("expected valid RFC3339 datetime or interval (e.g. 2025-07-01/2025-08-01)");
                } else {
                    match k {
                        "datetime_a" => pq.datetime_a = Some(tr.to_string()),
                        "datetime_b" => pq.datetime_b = Some(tr.to_string()),
                        "datetime_c" => pq.datetime_c = Some(tr.to_string()),
                        "datetime_d" => pq.datetime_d = Some(tr.to_string()),
                        _ => unreachable!(),
                    }
                }
            }
            _ if k.starts_with("datetime_") => {
                bad("at most 4 temporal windows (datetime_a..datetime_d) are supported");
            }
            "quality_expr" => {
                // Preserve literal `+` in arithmetic quality expressions (e.g. `(b2-b1)/(b2+b1)`).
                let dec = percent_decode_opts(v, false);
                let trimmed = dec.trim();
                if !trimmed.is_empty() {
                    pq.quality_expr = Some(trimmed.to_string());
                }
            }
            "colormap_type" => {
                let dec = percent_decode(v);
                match dec.to_ascii_lowercase().as_str() {
                    "linear" => pq.colormap_type_linear = true,
                    "explicit" | "discrete" | "" => pq.colormap_type_linear = false,
                    _ => bad("expected colormap_type=explicit or linear"),
                }
            }
            "variable" => {
                let dec = percent_decode(v);
                let tr = dec.trim();
                if !tr.is_empty() {
                    pq.zarr_variable = Some(tr.to_string());
                }
            }
            "group" => pq.zarr_group = Some(percent_decode(v)),
            "sel" => push_sel_spec(&mut pq.zarr_sel, &percent_decode(v)),
            "decode_times" => {
                if let Some(b) = parse_bool_encoded(v) {
                    pq.zarr_decode_times = b;
                }
            }
            "rpc" => match parse_bool_encoded(v) {
                Some(b) => pq.rpc_override = Some(b),
                None => bad("expected boolean"),
            },
            "rpc_height" => {
                let dec = percent_decode(v);
                match dec.trim().parse::<f64>() {
                    Ok(h) if h.is_finite() => pq.rpc_height = Some(h),
                    _ => bad("expected finite elevation in metres"),
                }
            }
            "dem_url" => {
                let dec = percent_decode(v);
                let trimmed = dec.trim();
                if trimmed.is_empty() {
                    bad("expected non-empty DEM URI");
                } else {
                    pq.dem_url = Some(trimmed.to_string());
                }
            }
            "rpc_height_offset" => {
                let dec = percent_decode(v);
                match dec.trim().parse::<f64>() {
                    Ok(off) if off.is_finite() => pq.rpc_height_offset = off,
                    _ => bad("expected finite height offset in metres"),
                }
            }
            "collections" => {
                for item in percent_decode(v).split(',').map(str::trim).filter(|s| !s.is_empty()) {
                    pq.collections.push(item.to_string());
                }
            }
            "filter" => {
                let dec = percent_decode(v);
                let tr = dec.trim();
                if !tr.is_empty() {
                    pq.filter = Some(tr.to_string());
                }
            }
            "filter-lang" | "filter_lang" => {
                let dec = percent_decode(v).trim().to_ascii_lowercase();
                if matches!(dec.as_str(), "cql2-text" | "cql2-json") {
                    pq.filter_lang = Some(dec);
                } else if !dec.is_empty() {
                    bad("expected 'cql2-text' or 'cql2-json'");
                }
            }
            "scan_limit" => match v.trim().parse::<usize>() {
                Ok(n) if n >= 1 => pq.scan_limit = Some(n),
                _ => bad("expected positive integer scan_limit"),
            },
            "sort_by_datetime" => match parse_bool_encoded(v) {
                Some(b) => pq.sort_by_datetime = Some(b),
                None => bad("expected boolean"),
            },
            "tiff_compression" => {
                let dec = percent_decode(v).to_ascii_lowercase();
                match dec.as_str() {
                    "none" => pq.tiff_compression = crate::geotiff::GeoTiffCompression::None,
                    "deflate" | "zlib" => {
                        pq.tiff_compression = crate::geotiff::GeoTiffCompression::Deflate;
                    }
                    "zstd" => pq.tiff_compression = crate::geotiff::GeoTiffCompression::Zstd,
                    _ => bad("expected none, deflate, or zstd"),
                }
            }
            "tiff_predictor" => {
                let dec = percent_decode(v).to_ascii_lowercase();
                match dec.as_str() {
                    "auto" => pq.tiff_predictor = crate::geotiff::GeoTiffPredictor::Auto,
                    "1" | "none" => pq.tiff_predictor = crate::geotiff::GeoTiffPredictor::None,
                    "2" | "horizontal" => {
                        pq.tiff_predictor = crate::geotiff::GeoTiffPredictor::Horizontal;
                    }
                    "3" | "floating_point" | "fp" => {
                        pq.tiff_predictor = crate::geotiff::GeoTiffPredictor::FloatingPoint;
                    }
                    _ => bad("expected auto, 1 (none), 2 (horizontal), or 3 (floating_point)"),
                }
            }
            "tiff_tiled" => match parse_bool_encoded(v) {
                Some(b) => pq.tiff_tiled = b,
                None => bad("expected boolean"),
            },
            "tiff_tile_size" => match parse_u32_like(v) {
                Some(sz) if (16..=4096).contains(&sz) && sz % 16 == 0 => {
                    pq.tiff_tile_size = Some(sz);
                    pq.tiff_tiled = true;
                }
                _ => bad("expected multiple of 16 in 16..=4096"),
            },
            "tiff_overviews" => match parse_bool_encoded(v) {
                Some(b) => pq.tiff_overviews = b,
                None => bad("expected boolean"),
            },
            _ => {}
        }
    }
    // TiTiler precedence: colormap_name wins over inline JSON colormap when both are supplied.
    if pq.colormap_name_set {
        pq.custom_colormap_json = None;
    }
    // DEM stencil algorithms (`hillshade`, `slope`, `aspect`, default buffer 3) crop
    // `algorithm_params.buffer` back out of the buffered input tile; since cogzilla's stencil
    // already fetches its own neighbour halo seamlessly, subtract that crop from `pq.buffer`
    // so `?algorithm={hillshade,slope,aspect}&buffer=3` all return 256×256 consistently (#623).
    if pq.buffer > 0.0
        && let Some(default_crop) = pq
            .algorithm
            .as_deref()
            .and_then(crate::algorithms::lookup_algorithm)
            .and_then(|def| def.dem_margin)
    {
        let crop = pq.alg_buffer.unwrap_or(default_crop).min(pq.buffer);
        pq.buffer = (pq.buffer - crop).max(0.0);
    }
    match (pq.algorithm.as_deref(), pq.algorithm_params.as_ref()) {
        (Some(alg), Some(params)) => pq.algorithm_error = algorithm_params::check(alg, params).err(),
        // Without an algorithm its parameters are not read, whatever they are.
        (None, _) => pq.algorithm_error = None,
        _ => {}
    }
    if pq.algorithm_error.is_none()
        && let (Some(alg), Some(r)) = (pq.algorithm.as_deref(), pq.radius)
        && let Some(def) = crate::algorithms::lookup_algorithm(alg)
        && let Some(pdef) = def.params.iter().find(|p| p.name == "radius")
    {
        let rf = f64::from(r);
        if rf < pdef.min || rf > pdef.max {
            pq.algorithm_error = Some(format!(
                "radius {r} out of range {}..={} for algorithm '{}'",
                pdef.min as i64, pdef.max as i64, def.name
            ));
        }
    }
    pq.errors = pq_errors;
    pq
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_25_parameters_parse_consistently() {
        // Exercises every one of the 25 shared query parameters listed in #417.
        let qs = concat!(
            "algorithm=hillshade",
            "&algorithm_params=%7B%22azimuth%22%3A180%2C%22z_exaggeration%22%3A2.0%7D",
            "&asset_as_band=true",
            "&assets=red&assets=nir",
            "&bbox=-122.5,46.5,-121.5,47.5",
            "&c=1&c=2",
            "&categorical=true",
            "&colormap=%7B%220%22%3A%5B0%2C0%2C0%2C255%5D%7D",
            "&colormap_name=viridis",
            "&coord_crs=epsg:3857",
            "&cover_scale=10",
            "&dst_crs=epsg:4326",
            "&expression=(b2-b1)/(b2%2Bb1)",
            "&f=png",
            "&format=webp",
            "&histogram_bins=16",
            "&histogram_range=0,100",
            "&max_size=512",
            "&maxzoom=14",
            "&minzoom=4",
            "&p=5&p=95",
            "&pixel_selection=median",
            "&tile_format=png",
            "&tilesize=512",
            "&use_epsg=true",
        );
        let pq = parse_query(Some(qs));
        assert!(pq.errors.is_empty(), "unexpected errors: {:?}", pq.errors);
        assert_eq!(pq.algorithm.as_deref(), Some("hillshade"));
        assert!(pq.algorithm_params.is_some());
        assert_eq!(pq.algorithm_error, None);
        assert!(pq.asset_as_band);
        assert_eq!(pq.assets, vec!["red", "nir"]);
        assert_eq!(pq.bbox_param, Some([-122.5, 46.5, -121.5, 47.5]));
        assert_eq!(pq.categories, vec![1.0, 2.0]);
        assert!(pq.categorical);
        assert_eq!(pq.colormap, ColormapName::from_str_opt("viridis").unwrap());
        // colormap_name wins over inline colormap JSON
        assert!(pq.custom_colormap_json.is_none());
        assert_eq!(pq.coord_crs_epsg, Some(3857));
        assert_eq!(pq.dst_crs.as_ref().map(|(_, e)| *e), Some(4326));
        assert_eq!(pq.expr_raw.as_deref(), Some("(b2-b1)/(b2+b1)"));
        assert_eq!(pq.format_param.as_deref(), Some("webp"));
        assert_eq!(pq.histogram_bins, Some(16));
        assert_eq!(pq.histogram_range, Some((0.0, 100.0)));
        assert_eq!(pq.max_size, 512);
        assert_eq!(pq.maxzoom, Some(14));
        assert_eq!(pq.minzoom, Some(4));
        assert_eq!(pq.percentiles, vec![5.0, 95.0]);
        assert_eq!(pq.pixel_selection, Selection::Median);
        assert_eq!(pq.tile_format.as_deref(), Some("png"));
        assert_eq!(pq.tile_size, 512);
        assert!(pq.use_epsg);
    }

    #[test]
    fn shared_primitives_match_expected_semantics() {
        for t in ["true", "TRUE", "1", "yes", "on", "t", "y"] {
            assert_eq!(parse_bool(t), Some(true), "{t}");
        }
        for f in ["false", "FALSE", "0", "no", "off", "f", "n"] {
            assert_eq!(parse_bool(f), Some(false), "{f}");
        }
        assert_eq!(parse_bool(" true "), None);
        assert_eq!(parse_bool(" 0 "), None);
        assert_eq!(parse_bool_encoded("%20true%20"), Some(true));
        assert_eq!(parse_bool_encoded("%200%20"), Some(false));
        assert_eq!(parse_bool("maybe"), None);

        assert!(parse_nodata_value("nan").unwrap().is_nan());
        assert_eq!(parse_nodata_value("inf"), Some(f32::INFINITY));
        assert_eq!(parse_nodata_value("-inf"), Some(f32::NEG_INFINITY));
        assert_eq!(parse_nodata_value("-9999"), Some(-9999.0));
        assert_eq!(parse_nodata_value("bad"), None);

        assert_eq!(
            parse_histogram_bins_spec("10", 1000, 1001, true),
            Ok(HistogramBinsSpec::Count(10))
        );
        assert_eq!(
            parse_histogram_bins_spec("0,50,100", 1000, 1001, true),
            Ok(HistogramBinsSpec::Edges(vec![0.0, 50.0, 100.0]))
        );
        assert!(parse_histogram_bins_spec("0,50,50", 1000, 1001, true).is_err());
        assert!(parse_histogram_bins_spec("0,50,50", 1000, 1001, false).is_ok());

        assert_eq!(parse_histogram_range_spec("0,100", false), Ok((0.0, 100.0)));
        assert!(parse_histogram_range_spec("5,5", false).is_err());
        assert_eq!(parse_histogram_range_spec("5,5", true), Ok((5.0, 5.0)));
        assert_eq!(parse_histogram_range_strict("0,100", true), Ok((0.0, 100.0)));
        assert!(parse_histogram_range_strict("[0,100]", true).is_err());
        assert!(parse_histogram_range_strict(" 0 , 100 ", true).is_err());

        assert!(looks_like_rfc3339_datetime("2024-06-15"));
        assert!(looks_like_rfc3339_datetime("2024-06-15T12:30:45Z"));
        assert!(looks_like_rfc3339_datetime("2024-06-15T12:30:45.123+02:00"));
        assert!(!looks_like_rfc3339_datetime("not-a-date"));
    }

    #[test]
    fn zarr_request_shares_common_parser_for_all_12_fields_and_parses_5_zarr_fields() {
        let qs = concat!(
            "url=https://example.com/era5.zarr",
            "&variable=temperature",
            "&group=surface",
            "&sel=time=2024-01-01",
            "&sel=level=500",
            "&bidx=2",
            "&decode_times=false",
            "&show_times=true",
            "&rescale=250,310",
            "&colormap_name=viridis",
            "&resampling=bilinear",
            "&nodata=-9999",
            "&unscale=true",
            "&return_mask=false",
            "&max_size=512",
            "&tilesize=512",
            "&format=webp",
            "&coord_crs=EPSG:3857",
        );
        let base = parse_query(Some(qs));
        let zarr = parse_zarr_request(qs);
        // All 12 common fields must match `parse_query` identically.
        assert_eq!(zarr.common.urls, base.urls);
        assert_eq!(zarr.common.bidx, vec![2]);
        assert_eq!(zarr.common.rescale, vec![RescaleSpec::Numeric(250.0, 310.0)]);
        assert_eq!(zarr.common.colormap, base.colormap);
        assert_eq!(zarr.common.resample, ResampleMode::Bilinear);
        assert_eq!(zarr.common.nodata, Some(-9999.0));
        assert!(zarr.common.unscale);
        assert!(!zarr.common.return_mask);
        assert_eq!(zarr.common.max_size, 512);
        assert_eq!(zarr.common.tile_size, 512);
        assert_eq!(zarr.common.format_param.as_deref(), Some("webp"));
        assert_eq!(zarr.common.coord_crs_epsg, Some(3857));
        // The 5 Zarr-specific fields.
        let FamilyParams::Zarr(zp) = zarr.family else {
            panic!("expected FamilyParams::Zarr");
        };
        assert_eq!(zp.variable.as_deref(), Some("temperature"));
        assert_eq!(zp.group.as_deref(), Some("surface"));
        assert_eq!(zp.sel, vec!["time=2024-01-01", "level=500"]);
        assert!(!zp.decode_times);
        assert!(zp.show_times);
    }

    #[test]
    fn zarr_request_preserves_error_inputs_precedence_and_u64_bidx() {
        // Out-of-range tilesize (0 / 9999) is preserved for 400 validation; non-numeric stays None.
        let FamilyParams::Zarr(z0) = parse_zarr_request("tilesize=0").family else { unreachable!() };
        assert_eq!(z0.tilesize, Some(0));
        let FamilyParams::Zarr(z9) = parse_zarr_request("tilesize=9999").family else { unreachable!() };
        assert_eq!(z9.tilesize, Some(9999));
        let FamilyParams::Zarr(zabc) = parse_zarr_request("tilesize=abc").family else { unreachable!() };
        assert_eq!(zabc.tilesize, None);

        // Unsupported coord_crs is preserved as raw EPSG code so handlers return 400 instead of 4326.
        let FamilyParams::Zarr(zcrs) = parse_zarr_request("coord_crs=EPSG:9999").family else { unreachable!() };
        assert_eq!(zcrs.coord_crs_raw_epsg, Some(9999));

        // resampling/reproject is strictly last-write-wins, including overriding back to nearest.
        let FamilyParams::Zarr(zr1) = parse_zarr_request("resampling=bilinear&reproject=cubic").family else { unreachable!() };
        assert_eq!(zr1.resample, ResampleMode::Cubic);
        let FamilyParams::Zarr(zr2) = parse_zarr_request("reproject=bilinear&resampling=nearest").family else { unreachable!() };
        assert_eq!(zr2.resample, ResampleMode::Nearest);

        // bidx supports > u16::MAX (e.g. hourly ERA5) and is last-wins; rescale is last-wins.
        let req = parse_zarr_request("bidx=1&bidx=70001&rescale=0,100&rescale=250,310");
        let FamilyParams::Zarr(zb) = req.family else { unreachable!() };
        assert_eq!(zb.bidx, Some(70_000));
        assert_eq!(req.common.rescale.last().copied(), Some(RescaleSpec::Numeric(250.0, 310.0)));

        // Auto / percentile rescale tokens parse cleanly into RescaleSpec::Percentile and validate bounds.
        let p_auto = parse_query(Some("rescale=auto"));
        assert!(p_auto.errors.is_empty());
        assert_eq!(p_auto.rescale, vec![RescaleSpec::Percentile(2.0, 98.0)]);

        let p_frac = parse_query(Some("rescale=p0.5,p99.5;p98,p2"));
        assert!(p_frac.errors.is_empty());
        assert_eq!(
            p_frac.rescale,
            vec![RescaleSpec::Percentile(0.5, 99.5), RescaleSpec::Percentile(98.0, 2.0)]
        );

        for bad_qs in ["rescale=p-1,p98", "rescale=p2,p101", "rescale=p2,100", "rescale=pNaN,p98"] {
            assert!(!parse_query(Some(bad_qs)).errors.is_empty(), "expected error for {bad_qs}");
        }
    }

    #[test]
    fn all_five_families_share_identical_common_parameters() {
        let qs = concat!(
            "url=https://example.com/a.tif",
            "&bidx=2",
            "&rescale=10,250",
            "&colormap_name=viridis",
            "&resampling=bilinear",
            "&reproject=cubic",
            "&nodata=-9999",
            "&unscale=true",
            "&return_mask=false",
            "&max_size=512",
            "&tilesize=512",
            "&format=webp",
            "&coord_crs=EPSG:3857",
            "&algorithm=hillshade",
            "&pixel_selection=median",
        );
        let families = [
            ("cog", parse_cog_request(qs)),
            ("stac", parse_stac_request(qs)),
            ("mosaicjson", parse_mosaic_request(qs)),
            ("searches", parse_searches_request(qs)),
            ("zarr", parse_zarr_request(qs)),
        ];
        assert!(matches!(families[0].1.family, FamilyParams::Cog));
        assert!(matches!(families[1].1.family, FamilyParams::Stac));
        assert!(matches!(families[2].1.family, FamilyParams::MosaicJson));
        assert!(matches!(families[3].1.family, FamilyParams::Searches));
        assert!(matches!(families[4].1.family, FamilyParams::Zarr(_)));

        let base = &families[0].1.common;
        for (name, req) in &families[1..] {
            let c = &req.common;
            assert_eq!(c.urls, base.urls, "{name}: urls");
            assert_eq!(c.bidx, base.bidx, "{name}: bidx");
            assert_eq!(c.rescale, base.rescale, "{name}: rescale");
            assert_eq!(c.colormap, base.colormap, "{name}: colormap");
            assert_eq!(c.resample, base.resample, "{name}: resample");
            assert_eq!(c.reproject, base.reproject, "{name}: reproject");
            assert_eq!(c.nodata, base.nodata, "{name}: nodata");
            assert_eq!(c.unscale, base.unscale, "{name}: unscale");
            assert_eq!(c.return_mask, base.return_mask, "{name}: return_mask");
            assert_eq!(c.max_size, base.max_size, "{name}: max_size");
            assert_eq!(c.tile_size, base.tile_size, "{name}: tile_size");
            assert_eq!(c.format_param, base.format_param, "{name}: format_param");
            assert_eq!(c.coord_crs_epsg, base.coord_crs_epsg, "{name}: coord_crs_epsg");
            assert_eq!(c.algorithm, base.algorithm, "{name}: algorithm");
            assert_eq!(c.pixel_selection, base.pixel_selection, "{name}: pixel_selection");
            assert_eq!(c.keys, base.keys, "{name}: keys");
            assert_eq!(c.errors, base.errors, "{name}: errors");
        }
    }

    #[test]
    fn cast_algorithm_params_accepts_output_dtype_and_dtype_alias() {
        let pq_tt = parse_query(Some("algorithm=cast&algorithm_params=%7B%22output_dtype%22%3A%22int16%22%7D"));
        assert_eq!(pq_tt.cast_dtype.as_deref(), Some("int16"));
        assert!(pq_tt.errors.is_empty());

        let pq_alias = parse_query(Some("algorithm=cast&algorithm_params=%7B%22dtype%22%3A%22UINT16%22%7D"));
        assert_eq!(pq_alias.cast_dtype.as_deref(), Some("uint16"));
        assert!(pq_alias.errors.is_empty());

        // TiTiler's canonical `output_dtype` takes precedence if both are present
        let pq_both = parse_query(Some(
            "algorithm=cast&algorithm_params=%7B%22output_dtype%22%3A%22int16%22%2C%22dtype%22%3A%22uint8%22%7D",
        ));
        assert_eq!(pq_both.cast_dtype.as_deref(), Some("int16"));
    }

    #[test]
    fn terrain_stencil_algorithms_share_consistent_buffer_crop() {
        for alg in ["hillshade", "slope", "aspect"] {
            let pq3 = parse_query(Some(&format!("algorithm={alg}&buffer=3")));
            assert_eq!(pq3.buffer, 0.0, "{alg} with buffer=3 should crop to 0.0 (256x256)");
            let pq6 = parse_query(Some(&format!("algorithm={alg}&buffer=6")));
            assert_eq!(pq6.buffer, 3.0, "{alg} with buffer=6 should crop default 3 to 3.0");
            let pq_zero_crop = parse_query(Some(&format!(
                "algorithm={alg}&buffer=3&algorithm_params=%7B%22buffer%22%3A0%7D"
            )));
            assert_eq!(
                pq_zero_crop.buffer, 3.0,
                "{alg} with algorithm_params.buffer=0 should preserve full buffer=3"
            );
        }
    }

    #[test]
    fn dual_and_multi_window_datetime_parsing_and_caps() {
        let pq = parse_query(Some(
            "datetime_a=2025-07-01/2025-08-01&datetime_b=2026-07-01/2026-08-01&pixel_selection=medoid&pixel_selection_a=first",
        ));
        assert!(pq.errors.is_empty(), "{:?}", pq.errors);
        assert!(pq.has_temporal_windows());
        let wins = pq.temporal_windows().unwrap();
        assert_eq!(wins.len(), 2);
        assert_eq!(wins[0].datetime, "2025-07-01/2025-08-01");
        assert_eq!(wins[0].pixel_selection, Some(Selection::First));
        assert_eq!(wins[1].datetime, "2026-07-01/2026-08-01");
        assert_eq!(wins[1].pixel_selection, None);

        // Single datetime= does NOT trigger multi-window mode (keeps /collections/{id} behavior).
        let single_dt = parse_query(Some("datetime=2025-07-01/2025-08-01"));
        assert!(!single_dt.has_temporal_windows());
        assert!(single_dt.temporal_windows().unwrap().is_empty());

        // Repeatable datetime= up to 4 windows works; 5th window fails with 400.
        let rep4 = parse_query(Some(
            "datetime=2022-01-01/2022-02-01&datetime=2023-01-01/2023-02-01&datetime=2024-01-01/2024-02-01&datetime=2025-01-01/2025-02-01",
        ));
        assert_eq!(rep4.temporal_windows().unwrap().len(), 4);
        let rep5 = parse_query(Some(
            "datetime=2022-01-01/2022-02-01&datetime=2023-01-01/2023-02-01&datetime=2024-01-01/2024-02-01&datetime=2025-01-01/2025-02-01&datetime=2026-01-01/2026-02-01",
        ));
        assert!(rep5.temporal_windows().is_err());

        // > 4 named windows or missing datetime_b or invalid datetime fails cleanly.
        assert!(!parse_query(Some("datetime_e=2025-01-01/2025-02-01")).errors.is_empty());
        assert!(!parse_query(Some("datetime_a=not-a-date")).errors.is_empty());
        assert!(parse_query(Some("datetime_a=2025-07-01/2025-08-01")).temporal_windows().is_err());
        assert!(parse_query(Some("datetime_a=2025-07-01/2025-08-01&datetime_c=2026-07-01/2026-08-01")).temporal_windows().is_err());
    }

    #[test]
    fn tiff_options_parsing_and_validation() {
        use crate::geotiff::{GeoTiffCompression, GeoTiffPredictor, GeoTiffWriteOptions};

        let def = parse_query(Some("url=a.tif"));
        assert!(def.errors.is_empty());
        assert_eq!(def.geotiff_write_options(), GeoTiffWriteOptions::default());
        assert!(def.geotiff_write_options().is_uncompressed_strip());

        let zstd = parse_query(Some(
            "tiff_compression=ZSTD&tiff_predictor=floating_point&tiff_tiled=true&tiff_tile_size=512&tiff_overviews=true",
        ));
        assert!(zstd.errors.is_empty(), "{:?}", zstd.errors);
        let opts = zstd.geotiff_write_options();
        assert_eq!(opts.compression, GeoTiffCompression::Zstd);
        assert_eq!(opts.predictor, GeoTiffPredictor::FloatingPoint);
        assert_eq!(opts.tile_size, Some(512));
        assert!(opts.overviews);

        let tiled_only = parse_query(Some("tiff_compression=deflate&tiff_tiled=true"));
        assert!(tiled_only.errors.is_empty());
        assert_eq!(tiled_only.geotiff_write_options().tile_size, Some(256));
        assert_eq!(
            tiled_only.geotiff_write_options().compression,
            GeoTiffCompression::Deflate
        );

        let zlib_alias = parse_query(Some("tiff_compression=zlib&tiff_predictor=2"));
        assert!(zlib_alias.errors.is_empty());
        assert_eq!(
            zlib_alias.geotiff_write_options().compression,
            GeoTiffCompression::Deflate
        );
        assert_eq!(
            zlib_alias.geotiff_write_options().predictor,
            GeoTiffPredictor::Horizontal
        );

        for bad_qs in [
            "tiff_compression=lzw",
            "tiff_predictor=9",
            "tiff_tiled=maybe",
            "tiff_tile_size=100",
            "tiff_tile_size=8",
            "tiff_tile_size=8192",
            "tiff_overviews=nope",
        ] {
            let bad = parse_query(Some(bad_qs));
            assert!(
                bad.errors.iter().any(|e| e.starts_with("invalid tiff_")),
                "expected invalid tiff_* error for {bad_qs}, got {:?}",
                bad.errors
            );
        }
    }
}
