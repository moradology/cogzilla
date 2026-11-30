use super::*;

/// Parsed histogram bin specification shared across `/cog`, `/stac`, and `/searches` statistics.
#[derive(Clone, Debug, PartialEq)]
pub(in crate::http) enum HistogramBinsSpec {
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
    pub(in crate::http) urls: Vec<String>,
    pub(in crate::http) assets: Vec<String>,
    pub(in crate::http) asset_bidx: Vec<(String, Vec<u16>)>,
    pub(in crate::http) asset_exprs: Vec<(String, String)>,
    /// Each of `assets`, entry by entry, while it is the list as parsed.
    pub(in crate::http) asset_entries: Vec<AssetEntry>,
    /// What `asset_bidx=name|...` gives each asset, by name.
    pub(in crate::http) asset_bidx_by_name: Vec<(String, Vec<u16>)>,
    /// The assets' own band math as it was folded into `expr_raw`, for typing an array as
    /// numpy types it: each `assets` entry's band math (`None` for a plain asset), one per
    /// raster read, and the request expression over their results. `None` when nothing was
    /// folded.
    pub(in crate::http) asset_math_stages: Option<(Vec<Option<String>>, String)>,
    /// The type of the band math's results where the assets' own band math was folded into
    /// it (`expand_stac_asset_bidx`), as numpy types them stage by stage: what an algorithm
    /// over them is given. `None` when the expression is the request's own.
    pub(in crate::http) band_math_type: Option<cogzilla_raster::SampleType>,
    /// The ops the band math may compile to: more than an expression as written only where
    /// an algorithm was worked over its outputs (`algorithm_math::over_results`).
    pub(crate) expr_op_budget: usize,
    pub(in crate::http) asset_as_band: bool,
    pub(crate) bidx: Vec<u16>,
    pub(crate) rescale: Vec<RescaleSpec>,
    pub(in crate::http) colormap: ColormapName,
    pub(in crate::http) custom_colormap_json: Option<String>,
    pub(in crate::http) color_formula: Option<String>,
    pub(in crate::http) resample: ResampleMode,
    pub(in crate::http) reproject: ResampleMode,
    pub(in crate::http) tile_size: u32,
    pub(in crate::http) max_size: u32,
    pub(in crate::http) width: Option<u32>,
    pub(in crate::http) height: Option<u32>,
    pub(in crate::http) orientation_vertical: bool,
    pub(in crate::http) pixel_selection: Selection,
    pub(in crate::http) quality_expr: Option<String>,
    pub(in crate::http) use_epsg: bool,
    pub(in crate::http) percentiles: Vec<f64>,
    pub(in crate::http) histogram_bins: Option<usize>,
    pub(in crate::http) histogram_edges: Option<Vec<f64>>,
    pub(in crate::http) histogram_range: Option<(f64, f64)>,
    pub(in crate::http) categorical: bool,
    pub(in crate::http) categories: Vec<f64>,
    pub(in crate::http) area_weighted: bool,
    pub(in crate::http) webp_quality: Option<f32>,
    pub(in crate::http) jpeg_quality: u8,
    pub(crate) expr_raw: Option<String>,
    pub(crate) nodata: Option<f32>,
    pub(crate) unscale: bool,
    pub(in crate::http) strict: bool,
    pub(in crate::http) return_mask: bool,
    pub(in crate::http) return_geometry: bool,
    pub(in crate::http) zones_url: Option<String>,
    pub(in crate::http) id_field: Option<String>,
    pub(in crate::http) columns: Option<Vec<String>>,
    pub(in crate::http) shape_mask: bool,
    pub(in crate::http) buffer: f32,
    pub(in crate::http) alg_buffer: Option<f32>,
    pub(in crate::http) coord_crs_3857: bool,
    pub(in crate::http) coord_crs: Option<cogzilla_proj::CrsModel>,
    pub(in crate::http) coord_crs_epsg: Option<u16>,
    pub(in crate::http) dst_crs: Option<(cogzilla_proj::CrsModel, u16)>,
    pub(in crate::http) bounds_crs: Option<(cogzilla_proj::CrsModel, u16)>,
    pub(in crate::http) bbox_crs: Option<(cogzilla_proj::CrsModel, u16)>,
    pub(in crate::http) bbox_param: Option<[f64; 4]>,
    pub(in crate::http) format_param: Option<String>,
    pub(in crate::http) minzoom: Option<u8>,
    pub(in crate::http) maxzoom: Option<u8>,
    pub(in crate::http) tile_format: Option<String>,
    pub(in crate::http) tile_scale: Option<u32>,
    pub(crate) algorithm: Option<String>,
    pub(in crate::http) azimuth: f32,
    pub(in crate::http) azimuth_param: Option<f32>,
    pub(in crate::http) altitude: Option<f32>,
    pub(in crate::http) z_factor: f32,
    pub(in crate::http) blend_intensity: f32,
    pub(in crate::http) multidirectional: bool,
    pub(in crate::http) curvature_kind: cogzilla_raster::CurvatureKind,
    pub(in crate::http) openness_kind: cogzilla_raster::OpennessKind,
    pub(in crate::http) radius: Option<u8>,
    pub(in crate::http) tpi_radius_m: Option<f32>,
    pub(in crate::http) dem_normalize: bool,
    pub(in crate::http) directions: u8,
    pub(in crate::http) penumbra_deg: f32,
    pub(in crate::http) cast_shadows: bool,
    pub(in crate::http) ambient_svf: f32,
    pub(in crate::http) shadow_radius: u8,
    pub(crate) threshold: f32,
    pub(in crate::http) contour_increment: f32,
    pub(in crate::http) contour_thickness: u32,
    pub(in crate::http) contour_minz: f32,
    pub(in crate::http) contour_maxz: f32,
    pub(in crate::http) minz_opt: Option<f32>,
    pub(in crate::http) maxz_opt: Option<f32>,
    pub(in crate::http) speckle_window: u8,
    pub(in crate::http) speckle_looks: f32,
    pub(in crate::http) speckle_to_db: bool,
    pub(in crate::http) complex_mode: Option<cogzilla_raster::ComplexMode>,
    pub(in crate::http) complex_mode_error: Option<String>,
    /// Optional explicit `f64` contour levels (`increment`, `minz`, `maxz`) from top-level query
    /// parameters or `algorithm_params` for lossless vector contour extraction (#734).
    pub(in crate::http) contour_increment_f64: Option<f64>,
    pub(in crate::http) contour_minz_f64: Option<f64>,
    pub(in crate::http) contour_maxz_f64: Option<f64>,
    pub(crate) cast_dtype: Option<String>,
    /// `algorithm_params` as given, when it is a JSON object.
    pub(in crate::http) algorithm_params: Option<serde_json::Map<String, serde_json::Value>>,
    /// What TiTiler's model of the algorithm says of its parameters, which it answers `400`.
    pub(in crate::http) algorithm_error: Option<String>,
    /// `algorithm_params` as given when it is not JSON, which FastAPI answers `422`.
    pub(in crate::http) algorithm_params_unread: Option<String>,
    pub(in crate::http) colormap_explicit: bool,
    pub(in crate::http) colormap_name_set: bool,
    pub(in crate::http) colormap_type_linear: bool,
    /// True when `?max_size=0` was explicitly requested (full native resolution, no overview step-down).
    pub(in crate::http) max_size_zero: bool,
    /// Optional Zarr selection parameters shared with `/stac/*` polymorphic Zarr assets.
    pub(in crate::http) zarr_variable: Option<String>,
    pub(in crate::http) zarr_group: Option<String>,
    pub(in crate::http) zarr_sel: Vec<String>,
    pub(in crate::http) zarr_decode_times: bool,
    /// Optional RPC00B sensor-model & live DEM orthorectification parameters (#787).
    pub(crate) rpc_override: Option<bool>,
    pub(crate) rpc_height: Option<f64>,
    pub(crate) dem_url: Option<String>,
    pub(crate) rpc_height_offset: f64,
    /// Dynamic mosaic catalog query filters (`datetime`, `collections`, CQL2 `filter` + `filter-lang`,
    /// `scan_limit`, `sort_by_datetime`) used by `/mosaic/{name}/*` and GeoParquet `/mosaic/tiles`.
    pub(in crate::http) datetime: Option<String>,
    pub(in crate::http) collections: Vec<String>,
    pub(in crate::http) filter: Option<String>,
    pub(in crate::http) filter_lang: Option<String>,
    pub(in crate::http) scan_limit: Option<usize>,
    pub(in crate::http) sort_by_datetime: Option<bool>,
    /// Bounded dual/multi-window mosaic temporal parameters (`datetime_a`..`datetime_d`,
    /// repeatable `datetime=`, and per-window `pixel_selection_{a..d}`).
    pub(in crate::http) datetime_a: Option<String>,
    pub(in crate::http) datetime_b: Option<String>,
    pub(in crate::http) datetime_c: Option<String>,
    pub(in crate::http) datetime_d: Option<String>,
    pub(in crate::http) pixel_selection_a: Option<Selection>,
    pub(in crate::http) pixel_selection_b: Option<Selection>,
    pub(in crate::http) pixel_selection_c: Option<Selection>,
    pub(in crate::http) pixel_selection_d: Option<Selection>,
    pub(in crate::http) datetimes: Vec<String>,
    /// Optional GeoTIFF / COG output encoding parameters (`?tiff_compression=`, `?tiff_predictor=`,
    /// `?tiff_tiled=`, `?tiff_tile_size=`, `?tiff_overviews=`). Defaults preserve legacy
    /// uncompressed Classic single-strip GeoTIFFs.
    pub(crate) tiff_compression: cogzilla_kernel::geotiff::GeoTiffCompression,
    pub(crate) tiff_predictor: cogzilla_kernel::geotiff::GeoTiffPredictor,
    pub(crate) tiff_tiled: bool,
    pub(crate) tiff_tile_size: Option<u32>,
    pub(crate) tiff_overviews: bool,
    /// Parameter names present in the query, for per-route validation.
    pub(in crate::http) keys: Vec<String>,
    /// Values that could not be parsed or name something unsupported.
    pub(in crate::http) errors: Vec<String>,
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
    pub(in crate::http) fn forget_asset_entries(&mut self) {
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

    /// Build the [`cogzilla_kernel::geotiff::GeoTiffWriteOptions`] from `?tiff_*` query parameters.
    #[inline]
    pub(crate) fn geotiff_write_options(&self) -> cogzilla_kernel::geotiff::GeoTiffWriteOptions {
        cogzilla_kernel::geotiff::GeoTiffWriteOptions {
            compression: self.tiff_compression,
            predictor: self.tiff_predictor,
            tile_size: self.tiff_tile_size.or_else(|| self.tiff_tiled.then_some(256)),
            overviews: self.tiff_overviews,
            ..cogzilla_kernel::geotiff::GeoTiffWriteOptions::default()
        }
    }
}

impl ParsedQuery {
    #[inline]
    pub(crate) fn ortho_options(&self) -> cogzilla_tiler::ortho::OrthoOptions {
        cogzilla_tiler::ortho::OrthoOptions {
            rpc_override: self.rpc_override,
            rpc_height: self.rpc_height,
            dem_url: self.dem_url.clone(),
            rpc_height_offset: self.rpc_height_offset,
        }
    }

    pub(in crate::http) fn parse_color_formula(&self) -> Result<Option<ColorFormula>, EngineError> {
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
    pub(in crate::http) fn first_numeric_rescale(&self) -> Result<Option<(f32, f32)>, EngineError> {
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
    pub(in crate::http) fn numeric_rescale_at(&self, idx: usize) -> Result<Option<(f32, f32)>, EngineError> {
        match self.rescale.get(idx) {
            None => Ok(None),
            Some(RescaleSpec::Numeric(mn, mx)) => Ok(Some((*mn, *mx))),
            Some(RescaleSpec::Percentile(_, _)) => Err(EngineError::BadRequest(
                "rescale=auto / percentile rescale is not supported on this route; supply numeric min,max"
                    .into(),
            )),
        }
    }

    pub(in crate::http) fn numeric_rescales(&self) -> Result<Vec<(f32, f32)>, EngineError> {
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
pub(in crate::http) fn parse_bool(v: &str) -> Option<bool> {
    match v.to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" | "t" | "y" => Some(true),
        "false" | "0" | "no" | "off" | "f" | "n" => Some(false),
        _ => None,
    }
}

/// Percent-decode, trim, then parse a boolean query parameter.
pub(in crate::http) fn parse_bool_encoded(v: &str) -> Option<bool> {
    parse_bool(percent_decode(v).trim())
}

/// Parse a `nodata` query value (`nan`, `inf`, `-inf`, or a finite `f32`).
pub(in crate::http) fn parse_nodata_value(raw: &str) -> Option<f32> {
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
pub(in crate::http) fn parse_histogram_bins_spec(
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
pub(in crate::http) fn parse_histogram_range_spec(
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
pub(in crate::http) fn parse_histogram_range_strict(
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
pub(in crate::http) fn validate_stac_datetime_range(raw: &str) -> bool {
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
pub(crate) use cogzilla_catalog::cql2::looks_like_rfc3339_datetime;

/// Parse any supported rasterio / TiTiler resampling method name (lowercase).
pub(in crate::http) fn parse_resample_mode(raw: &str) -> Option<ResampleMode> {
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
pub(in crate::http) fn parse_resample_mode_strict(parameter: &str, method: &str) -> Option<ResampleMode> {
    let of_the_warp = parameter == "reproject";
    match method {
        "gauss" if of_the_warp => None,
        "max" | "min" | "med" | "q1" | "q3" | "sum" if !of_the_warp => None,
        "cubicspline" => None,
        _ => parse_resample_mode(method),
    }
}

