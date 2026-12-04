
use cogzilla_tiler::deps::kernel::{ColorFormula, ColormapName, ResampleMode};
use cogzilla_tiler::deps::kernel::pixel_selection::Selection;
pub(crate) use crate::api::parsing::{QueryErrorKind, QueryParseError};
use crate::engine::EngineError;
use crate::http::parsing::percent_decode;
#[derive(Clone, Debug, PartialEq)]
pub(in crate::http) enum HistogramBinsSpec {
    Count(usize),
    Edges(Vec<f64>),
}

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
    pub(in crate::http) asset_entries: Vec<AssetEntry>,
    pub(in crate::http) asset_bidx_by_name: Vec<(String, Vec<u16>)>,
    pub(in crate::http) asset_math_stages: Option<(Vec<Option<String>>, String)>,
    pub(in crate::http) band_math_type: Option<cogzilla_tiler::deps::raster::SampleType>,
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
    pub(crate) nodata: Option<f64>,
    pub(crate) nodata_i64: Option<i64>,
    pub(crate) nodata_u64: Option<u64>,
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
    pub(in crate::http) coord_crs: Option<cogzilla_tiler::deps::proj::CrsModel>,
    pub(in crate::http) coord_crs_epsg: Option<u16>,
    pub(in crate::http) dst_crs: Option<(cogzilla_tiler::deps::proj::CrsModel, u16)>,
    pub(in crate::http) bounds_crs: Option<(cogzilla_tiler::deps::proj::CrsModel, u16)>,
    pub(in crate::http) bbox_crs: Option<(cogzilla_tiler::deps::proj::CrsModel, u16)>,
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
    pub(in crate::http) curvature_kind: cogzilla_tiler::deps::raster::CurvatureKind,
    pub(in crate::http) openness_kind: cogzilla_tiler::deps::raster::OpennessKind,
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
    /// `nodata_height` of `algorithm_params`: the elevation `terrarium` / `terrainrgb` write
    /// where the DEM has no sample.
    pub(in crate::http) nodata_height: Option<f32>,
    pub(in crate::http) minz_opt: Option<f32>,
    pub(in crate::http) maxz_opt: Option<f32>,
    pub(in crate::http) speckle_window: u8,
    pub(in crate::http) speckle_looks: f32,
    pub(in crate::http) speckle_to_db: bool,
    pub(in crate::http) complex_mode: Option<cogzilla_tiler::deps::raster::ComplexMode>,
    pub(in crate::http) complex_mode_error: Option<String>,
    pub(in crate::http) contour_increment_f64: Option<f64>,
    pub(in crate::http) contour_minz_f64: Option<f64>,
    pub(in crate::http) contour_maxz_f64: Option<f64>,
    pub(crate) cast_dtype: Option<String>,
    pub(in crate::http) algorithm_params: Option<serde_json::Map<String, serde_json::Value>>,
    pub(in crate::http) algorithm_error: Option<String>,
    pub(in crate::http) algorithm_params_unread: Option<String>,
    pub(in crate::http) colormap_explicit: bool,
    pub(in crate::http) colormap_name_set: bool,
    pub(in crate::http) colormap_type_linear: bool,
    pub(in crate::http) max_size_zero: bool,
    pub(in crate::http) zarr_variable: Option<String>,
    pub(in crate::http) zarr_group: Option<String>,
    pub(in crate::http) zarr_sel: Vec<String>,
    pub(in crate::http) zarr_decode_times: bool,
    pub(crate) rpc_override: Option<bool>,
    pub(crate) rpc_height: Option<f64>,
    pub(crate) dem_url: Option<String>,
    pub(crate) rpc_height_offset: f64,
    pub(in crate::http) datetime: Option<String>,
    pub(in crate::http) collections: Vec<String>,
    pub(in crate::http) filter: Option<String>,
    pub(in crate::http) filter_lang: Option<String>,
    pub(in crate::http) scan_limit: Option<usize>,
    pub(in crate::http) sort_by_datetime: Option<bool>,
    pub(in crate::http) datetime_a: Option<String>,
    pub(in crate::http) datetime_b: Option<String>,
    pub(in crate::http) datetime_c: Option<String>,
    pub(in crate::http) datetime_d: Option<String>,
    pub(in crate::http) pixel_selection_a: Option<Selection>,
    pub(in crate::http) pixel_selection_b: Option<Selection>,
    pub(in crate::http) pixel_selection_c: Option<Selection>,
    pub(in crate::http) pixel_selection_d: Option<Selection>,
    pub(in crate::http) datetimes: Vec<String>,
    pub(crate) tiff_compression: cogzilla_tiler::deps::tiff::Compression,
    pub(crate) tiff_predictor: Option<cogzilla_tiler::deps::tiff::Predictor>,
    pub(crate) tiff_tiled: bool,
    pub(crate) tiff_tile_size: Option<u32>,
    pub(crate) tiff_overviews: bool,
    pub(in crate::http) keys: Vec<String>,
    pub(in crate::http) errors: Vec<QueryParseError>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct EpochWindow {
    pub(crate) datetime: String,
    pub(crate) pixel_selection: Option<Selection>,
}

const PERCENTILE_RESCALE_ERR: &str =
    "rescale=auto / percentile rescale is not supported on this route; supply numeric min,max";

impl ParsedQuery {
    #[inline]
    pub(in crate::http) fn has_explicit_tile_size(&self) -> bool {
        self.keys
            .iter()
            .any(|k| matches!(k.as_str(), "tile_size" | "tilesize" | "size" | "scale"))
    }

    #[cfg(feature = "pgstac")]
    pub(in crate::http) fn forget_asset_entries(&mut self) {
        self.asset_entries.clear();
        self.asset_bidx_by_name.clear();
    }

    #[inline]
    pub(crate) fn has_temporal_windows(&self) -> bool {
        self.datetime_a.is_some()
            || self.datetime_b.is_some()
            || self.datetime_c.is_some()
            || self.datetime_d.is_some()
            || self.datetimes.len() > 1
    }

    pub(crate) fn temporal_windows(&self) -> Result<Vec<EpochWindow>, EngineError> {
        let slots = [
            (self.datetime_a.as_deref(), self.pixel_selection_a),
            (self.datetime_b.as_deref(), self.pixel_selection_b),
            (self.datetime_c.as_deref(), self.pixel_selection_c),
            (self.datetime_d.as_deref(), self.pixel_selection_d),
        ];
        let has_named = slots.iter().any(|(d, _)| d.is_some());
        if has_named && self.datetimes.len() > 1 {
            return Err(EngineError::BadRequest(
                "cannot mix datetime_a/datetime_b with repeatable datetime= parameters".into(),
            ));
        }
        if has_named {
            let mut windows = Vec::new();
            let mut saw_none = false;
            for (dt_opt, pixel_selection) in slots {
                match dt_opt {
                    Some(_) if saw_none => {
                        return Err(EngineError::BadRequest(
                            "temporal windows datetime_a..datetime_d must be contiguous without gaps".into(),
                        ));
                    }
                    Some(dt) => windows.push(EpochWindow { datetime: dt.to_string(), pixel_selection }),
                    None => saw_none = true,
                }
            }
            if windows.len() < 2 {
                return Err(EngineError::BadRequest(
                    "dual-window mosaic differencing requires both datetime_a and datetime_b".into(),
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
            return self
                .datetimes
                .iter()
                .enumerate()
                .map(|(idx, dt)| {
                    if !validate_stac_datetime_range(dt) {
                        return Err(EngineError::BadRequest(format!(
                            "invalid datetime='{dt}' for temporal window t{}",
                            idx + 1
                        )));
                    }
                    Ok(EpochWindow { datetime: dt.clone(), pixel_selection: slots[idx].1 })
                })
                .collect();
        }
        Ok(Vec::new())
    }

    #[inline]
    pub(crate) fn geotiff_write_options(&self) -> cogzilla_tiler::deps::tiff::geotiff::GeoTiffWriteOptions {
        cogzilla_tiler::deps::tiff::geotiff::GeoTiffWriteOptions {
            compression: self.tiff_compression,
            predictor: self.tiff_predictor,
            tile_size: self.tiff_tile_size.or_else(|| self.tiff_tiled.then_some(256)),
            overviews: self.tiff_overviews,
            ..cogzilla_tiler::deps::tiff::geotiff::GeoTiffWriteOptions::default()
        }
    }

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
        self.numeric_rescale_at(0)
    }

    #[inline]
    pub(in crate::http) fn numeric_rescale_at(&self, idx: usize) -> Result<Option<(f32, f32)>, EngineError> {
        match self.rescale.get(idx) {
            None => Ok(None),
            Some(RescaleSpec::Numeric(mn, mx)) => Ok(Some((*mn, *mx))),
            Some(RescaleSpec::Percentile(_, _)) => Err(EngineError::BadRequest(PERCENTILE_RESCALE_ERR.into())),
        }
    }

    pub(in crate::http) fn numeric_rescales(&self) -> Result<Vec<(f32, f32)>, EngineError> {
        self.rescale
            .iter()
            .map(|&r| r.as_numeric().ok_or_else(|| EngineError::BadRequest(PERCENTILE_RESCALE_ERR.into())))
            .collect()
    }

    pub(in crate::http) fn numeric_rescale_pairs(
        &self,
    ) -> Result<cogzilla_tiler::style::resolve::RescalePairs, &'static str> {
        cogzilla_tiler::style::resolve::RescalePairs::try_from_iter(
            self.rescale
                .iter()
                .map(|&r| r.as_numeric().ok_or(PERCENTILE_RESCALE_ERR)),
        )
    }

    pub(in crate::http) fn stac_zarr_open_opts(
        &self,
        nodata: Option<f64>,
        require_pinned: bool,
    ) -> crate::stac::StacZarrOpenOpts<'_> {
        crate::stac::StacZarrOpenOpts {
            top_variable: self.zarr_variable.as_deref(),
            top_group: self.zarr_group.as_deref(),
            top_sel: &self.zarr_sel,
            decode_times: self.zarr_decode_times,
            nodata,
            require_pinned,
        }
    }
}

pub(in crate::http) fn parse_bool(v: &str) -> Option<bool> {
    crate::api::parsing::parse_bool_token(v)
}

pub(in crate::http) fn decode_format_alias(raw: &str) -> String {
    let fmt = percent_decode(raw).trim().to_ascii_lowercase();
    match fmt.as_str() {
        "geotiff" => "tif".to_string(),
        "raw_f32" => "f32".to_string(),
        _ => fmt,
    }
}

pub(in crate::http) fn parse_bool_encoded(v: &str) -> Option<bool> {
    parse_bool(percent_decode(v).trim())
}

pub(in crate::http) fn parse_nodata_value(raw: &str) -> Option<f64> {
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("nan") {
        Some(f64::NAN)
    } else if trimmed.eq_ignore_ascii_case("inf") || trimmed.eq_ignore_ascii_case("+inf") {
        Some(f64::INFINITY)
    } else if trimmed.eq_ignore_ascii_case("-inf") {
        Some(f64::NEG_INFINITY)
    } else {
        trimmed.parse::<f64>().ok().filter(|nd| nd.is_finite())
    }
}

pub(in crate::http) fn parse_histogram_bins_spec(
    raw: &str,
    max_count: usize,
    max_edges: usize,
    strict_monotonic: bool,
) -> Result<HistogramBinsSpec, &'static str> {
    if raw.contains(',') {
        let edges: Vec<f64> = raw
            .trim_matches(|c| c == '[' || c == ']')
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|tok| tok.parse::<f64>().ok().filter(|e| e.is_finite()).ok_or("expected numeric histogram_bins edge list"))
            .collect::<Result<_, _>>()?;
        let monotonic = edges.windows(2).all(|w| if strict_monotonic { w[0] < w[1] } else { w[0] <= w[1] });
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

fn parse_range_pair(a: &str, b: &str, allow_equal: bool, err: &'static str) -> Result<(f64, f64), &'static str> {
    match (a.parse::<f64>(), b.parse::<f64>()) {
        (Ok(lo), Ok(hi)) if lo.is_finite() && hi.is_finite() && if allow_equal { lo <= hi } else { lo < hi } => {
            Ok((lo, hi))
        }
        _ => Err(err),
    }
}

pub(in crate::http) fn parse_histogram_range_spec(raw: &str, allow_equal: bool) -> Result<(f64, f64), &'static str> {
    let mut it = raw.trim_matches(|c| c == '[' || c == ']').split(',').map(str::trim);
    match (it.next(), it.next(), it.next()) {
        (Some(a), Some(b), None) => parse_range_pair(a, b, allow_equal, "expected histogram_range=min,max with min < max"),
        _ => Err("expected histogram_range=min,max with min < max"),
    }
}

#[cfg(any(feature = "pgstac", test))]
pub(in crate::http) fn parse_histogram_range_strict(raw: &str, allow_equal: bool) -> Result<(f64, f64), &'static str> {
    let Some((a, b)) = raw.split_once(',') else { return Err("expected histogram_range=min,max"); };
    parse_range_pair(a, b, allow_equal, "expected histogram_range=min,max")
}

pub(in crate::http) fn validate_stac_datetime_range(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return false;
    }
    let parts: Vec<&str> = trimmed.split('/').collect();
    let is_open = |p: &str| matches!(p, "" | "..");
    parts.len() <= 2
        && !parts.iter().all(|p| is_open(p))
        && parts.iter().all(|p| is_open(p) || looks_like_rfc3339_datetime(p))
}

pub(crate) use cogzilla_tiler::deps::catalog::cql2::looks_like_rfc3339_datetime;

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

#[cfg(feature = "pgstac")]
pub(in crate::http) fn parse_resample_mode_strict(parameter: &str, method: &str) -> Option<ResampleMode> {
    let of_the_warp = parameter == "reproject";
    match method {
        "gauss" if of_the_warp => None,
        "max" | "min" | "med" | "q1" | "q3" | "sum" if !of_the_warp => None,
        "cubicspline" => None,
        _ => parse_resample_mode(method),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http::query::parse_query;
    use cogzilla_tiler::deps::tiff::{Compression, Predictor};

    fn empty_query() -> ParsedQuery {
        parse_query(None)
    }

    #[test]
    fn rescale_spec_helpers() {
        let num = RescaleSpec::Numeric(0.0, 255.0);
        assert!(!num.is_percentile());
        assert_eq!(num.as_numeric(), Some((0.0, 255.0)));

        let pct = RescaleSpec::Percentile(2.0, 98.0);
        assert!(pct.is_percentile());
        assert_eq!(pct.as_numeric(), None);
    }

    #[test]
    fn has_explicit_tile_size_detects_all_size_keys() {
        let mut pq = empty_query();
        assert!(!pq.has_explicit_tile_size());

        pq.keys = vec!["assets".into(), "bidx".into(), "width".into(), "height".into()];
        assert!(!pq.has_explicit_tile_size());

        for key in ["tile_size", "tilesize", "size", "scale"] {
            pq.keys = vec!["assets".into(), key.into()];
            assert!(pq.has_explicit_tile_size(), "expected true for key '{key}'");
        }
    }

    #[cfg(feature = "pgstac")]
    #[test]
    fn forget_asset_entries_clears_structured_entries_but_keeps_asset_names() {
        let mut pq = empty_query();
        pq.assets = vec!["red".into(), "nir".into()];
        pq.asset_entries.push(AssetEntry { name: "red".into(), ..Default::default() });
        pq.asset_bidx_by_name.push(("red".into(), vec![1]));

        pq.forget_asset_entries();

        assert!(pq.asset_entries.is_empty());
        assert!(pq.asset_bidx_by_name.is_empty());
        assert_eq!(pq.assets, vec!["red".to_string(), "nir".to_string()]);
    }

    #[test]
    fn has_temporal_windows_covers_named_and_repeatable_slots() {
        let pq = empty_query();
        assert!(!pq.has_temporal_windows());

        let mut single_dt = empty_query();
        single_dt.datetimes = vec!["2023-01-01T00:00:00Z".into()];
        assert!(!single_dt.has_temporal_windows());

        let mut two_dt = empty_query();
        two_dt.datetimes = vec!["2023-01-01T00:00:00Z".into(), "2023-06-01T00:00:00Z".into()];
        assert!(two_dt.has_temporal_windows());

        for set_slot in [
            |q: &mut ParsedQuery| q.datetime_a = Some("2023-01-01T00:00:00Z".into()),
            |q: &mut ParsedQuery| q.datetime_b = Some("2023-02-01T00:00:00Z".into()),
            |q: &mut ParsedQuery| q.datetime_c = Some("2023-03-01T00:00:00Z".into()),
            |q: &mut ParsedQuery| q.datetime_d = Some("2023-04-01T00:00:00Z".into()),
        ] {
            let mut q = empty_query();
            set_slot(&mut q);
            assert!(q.has_temporal_windows());
        }
    }

    #[test]
    fn temporal_windows_validates_named_and_repeatable_forms() {
        // Empty / single datetime -> empty Vec
        assert_eq!(empty_query().temporal_windows().unwrap(), vec![]);
        let mut single = empty_query();
        single.datetimes = vec!["2023-01-01T00:00:00Z".into()];
        assert_eq!(single.temporal_windows().unwrap(), vec![]);

        // Valid named windows (a..=d) preserve per-window pixel_selection
        let mut named = empty_query();
        named.datetime_a = Some("2023-01-01T00:00:00Z/2023-03-01T00:00:00Z".into());
        named.datetime_b = Some("2023-04-01T00:00:00Z/2023-06-01T00:00:00Z".into());
        named.datetime_c = Some("2023-07-01T00:00:00Z/2023-09-01T00:00:00Z".into());
        named.pixel_selection_a = Some(Selection::First);
        named.pixel_selection_b = Some(Selection::Median);
        let windows = named.temporal_windows().unwrap();
        assert_eq!(
            windows,
            vec![
                EpochWindow {
                    datetime: "2023-01-01T00:00:00Z/2023-03-01T00:00:00Z".into(),
                    pixel_selection: Some(Selection::First),
                },
                EpochWindow {
                    datetime: "2023-04-01T00:00:00Z/2023-06-01T00:00:00Z".into(),
                    pixel_selection: Some(Selection::Median),
                },
                EpochWindow {
                    datetime: "2023-07-01T00:00:00Z/2023-09-01T00:00:00Z".into(),
                    pixel_selection: None,
                },
            ]
        );

        // Only datetime_a -> error
        let mut only_a = empty_query();
        only_a.datetime_a = Some("2023-01-01T00:00:00Z".into());
        let err = only_a.temporal_windows().unwrap_err();
        assert!(err.to_string().contains("requires both datetime_a and datetime_b"), "{err}");

        // Gap (datetime_a + datetime_c without datetime_b) -> error
        let mut gap = empty_query();
        gap.datetime_a = Some("2023-01-01T00:00:00Z".into());
        gap.datetime_c = Some("2023-03-01T00:00:00Z".into());
        let err = gap.temporal_windows().unwrap_err();
        assert!(err.to_string().contains("contiguous"), "{err}");

        // Mixing named with repeatable datetimes -> error
        let mut mixed = empty_query();
        mixed.datetime_a = Some("2023-01-01T00:00:00Z".into());
        mixed.datetimes = vec!["2023-02-01T00:00:00Z".into(), "2023-03-01T00:00:00Z".into()];
        let err = mixed.temporal_windows().unwrap_err();
        assert!(err.to_string().contains("cannot mix"), "{err}");

        // Valid repeatable datetimes pick up pixel_selection_a/b
        let mut rep = empty_query();
        rep.datetimes = vec![
            "2023-01-01T00:00:00Z/..".into(),
            "../2023-12-31T00:00:00Z".into(),
        ];
        rep.pixel_selection_b = Some(Selection::Mean);
        let windows = rep.temporal_windows().unwrap();
        assert_eq!(windows.len(), 2);
        assert_eq!(windows[0].pixel_selection, None);
        assert_eq!(windows[1].pixel_selection, Some(Selection::Mean));

        // Too many repeatable datetimes (> 4) -> error
        let mut too_many = empty_query();
        too_many.datetimes = vec!["2023-01-01T00:00:00Z".into(); 5];
        let err = too_many.temporal_windows().unwrap_err();
        assert!(err.to_string().contains("too many temporal windows (5; max 4)"), "{err}");

        // Invalid datetime in repeatable list reports 1-based window index
        let mut bad_dt = empty_query();
        bad_dt.datetimes = vec!["2023-01-01T00:00:00Z".into(), "not-a-date".into()];
        let err = bad_dt.temporal_windows().unwrap_err();
        assert!(err.to_string().contains("temporal window t2"), "{err}");
    }

    #[test]
    fn geotiff_write_options_and_ortho_options_map_fields() {
        let mut pq = empty_query();
        pq.tiff_compression = Compression::Deflate;
        pq.tiff_predictor = Some(Predictor::HorizontalInt);
        pq.tiff_tiled = false;
        pq.tiff_tile_size = None;
        pq.tiff_overviews = false;
        let opts = pq.geotiff_write_options();
        assert_eq!(opts.compression, Compression::Deflate);
        assert_eq!(opts.predictor, Some(Predictor::HorizontalInt));
        assert_eq!(opts.tile_size, None);
        assert!(!opts.overviews);

        // tiff_tiled=true defaults tile_size to 256
        pq.tiff_tiled = true;
        assert_eq!(pq.geotiff_write_options().tile_size, Some(256));

        // explicit tiff_tile_size overrides the 256 default
        pq.tiff_tile_size = Some(512);
        pq.tiff_overviews = true;
        let opts = pq.geotiff_write_options();
        assert_eq!(opts.tile_size, Some(512));
        assert!(opts.overviews);

        // ortho_options forwards all RPC/DEM fields
        pq.rpc_override = Some(true);
        pq.rpc_height = Some(123.5);
        pq.dem_url = Some("https://example.invalid/dem.tif".into());
        pq.rpc_height_offset = -12.25;
        let ortho = pq.ortho_options();
        assert_eq!(ortho.rpc_override, Some(true));
        assert_eq!(ortho.rpc_height, Some(123.5));
        assert_eq!(ortho.dem_url.as_deref(), Some("https://example.invalid/dem.tif"));
        assert_eq!(ortho.rpc_height_offset, -12.25);
    }

    #[test]
    fn parse_color_formula_accepts_valid_and_rejects_invalid() {
        let mut pq = empty_query();
        assert!(pq.parse_color_formula().unwrap().is_none());

        pq.color_formula = Some("Gamma RGB 1.5".into());
        assert!(pq.parse_color_formula().unwrap().is_some());

        pq.color_formula = Some("NotARealOp RGB 1.5".into());
        assert!(matches!(pq.parse_color_formula(), Err(EngineError::BadRequest(_))));
    }

    #[test]
    fn numeric_rescale_extractors_handle_empty_numeric_and_percentile() {
        let mut pq = empty_query();
        assert!(!pq.has_percentile_rescale());
        assert_eq!(pq.first_numeric_rescale().unwrap(), None);
        assert_eq!(pq.numeric_rescale_at(0).unwrap(), None);
        assert_eq!(pq.numeric_rescales().unwrap(), vec![]);
        assert!(pq.numeric_rescale_pairs().is_ok());

        pq.rescale = vec![RescaleSpec::Numeric(0.0, 100.0), RescaleSpec::Numeric(10.0, 200.0)];
        assert!(!pq.has_percentile_rescale());
        assert_eq!(pq.first_numeric_rescale().unwrap(), Some((0.0, 100.0)));
        assert_eq!(pq.numeric_rescale_at(1).unwrap(), Some((10.0, 200.0)));
        assert_eq!(pq.numeric_rescale_at(2).unwrap(), None);
        assert_eq!(pq.numeric_rescales().unwrap(), vec![(0.0, 100.0), (10.0, 200.0)]);
        assert!(pq.numeric_rescale_pairs().is_ok());

        pq.rescale = vec![RescaleSpec::Numeric(0.0, 100.0), RescaleSpec::Percentile(2.0, 98.0)];
        assert!(pq.has_percentile_rescale());
        assert_eq!(pq.first_numeric_rescale().unwrap(), Some((0.0, 100.0)));
        assert!(matches!(pq.numeric_rescale_at(1), Err(EngineError::BadRequest(_))));
        assert!(matches!(pq.numeric_rescales(), Err(EngineError::BadRequest(_))));
        assert_eq!(pq.numeric_rescale_pairs().unwrap_err(), PERCENTILE_RESCALE_ERR);
    }

    #[test]
    fn parse_bool_and_parse_bool_encoded_cover_all_tokens() {
        for truthy in ["true", "TRUE", "1", "yes", "Yes", "on", "ON", "t", "T", "y", "Y"] {
            assert_eq!(parse_bool(truthy), Some(true), "{truthy}");
        }
        for falsy in ["false", "FALSE", "0", "no", "No", "off", "OFF", "f", "F", "n", "N"] {
            assert_eq!(parse_bool(falsy), Some(false), "{falsy}");
        }
        for invalid in ["", "2", "maybe", " true ", "false "] {
            assert_eq!(parse_bool(invalid), None, "{invalid}");
        }

        assert_eq!(parse_bool_encoded("%20true%20"), Some(true));
        assert_eq!(parse_bool_encoded("%66alse"), Some(false));
        assert_eq!(parse_bool_encoded("%20NO%09"), Some(false));
        assert_eq!(parse_bool_encoded("%20invalid%20"), None);
    }

    #[test]
    fn parse_nodata_value_handles_special_floats_and_rejects_bad_input() {
        assert!(parse_nodata_value("nan").unwrap().is_nan());
        assert!(parse_nodata_value(" NaN ").unwrap().is_nan());
        assert_eq!(parse_nodata_value("inf"), Some(f64::INFINITY));
        assert_eq!(parse_nodata_value("+INF"), Some(f64::INFINITY));
        assert_eq!(parse_nodata_value("-inf"), Some(f64::NEG_INFINITY));
        assert_eq!(parse_nodata_value("0"), Some(0.0));
        assert_eq!(parse_nodata_value(" -9999.5 "), Some(-9999.5));

        assert_eq!(parse_nodata_value("infinity"), None);
        assert_eq!(parse_nodata_value(""), None);
        assert_eq!(parse_nodata_value("abc"), None);
    }

    #[test]
    fn parse_histogram_bins_spec_validates_counts_and_edges() {
        assert_eq!(parse_histogram_bins_spec("10", 1000, 1001, true), Ok(HistogramBinsSpec::Count(10)));
        assert_eq!(parse_histogram_bins_spec(" 1 ", 1000, 1001, true), Ok(HistogramBinsSpec::Count(1)));
        assert_eq!(parse_histogram_bins_spec("100", 100, 101, true), Ok(HistogramBinsSpec::Count(100)));
        assert!(parse_histogram_bins_spec("0", 1000, 1001, true).is_err());
        assert!(parse_histogram_bins_spec("101", 100, 101, true).is_err());
        assert!(parse_histogram_bins_spec("-5", 1000, 1001, true).is_err());
        assert!(parse_histogram_bins_spec("abc", 1000, 1001, true).is_err());

        assert_eq!(
            parse_histogram_bins_spec("[0, 10, 20]", 1000, 1001, true),
            Ok(HistogramBinsSpec::Edges(vec![0.0, 10.0, 20.0]))
        );
        assert_eq!(
            parse_histogram_bins_spec("0,10,10", 1000, 1001, false),
            Ok(HistogramBinsSpec::Edges(vec![0.0, 10.0, 10.0]))
        );
        assert!(parse_histogram_bins_spec("0,10,10", 1000, 1001, true).is_err());
        assert!(parse_histogram_bins_spec("10,5", 1000, 1001, false).is_err());
        assert!(parse_histogram_bins_spec("5,", 1000, 1001, true).is_err());
        assert!(parse_histogram_bins_spec("0,1,2,3", 1000, 3, true).is_err());
        assert!(parse_histogram_bins_spec("0,nan,10", 1000, 1001, true).is_err());
        assert!(parse_histogram_bins_spec("0,inf", 1000, 1001, true).is_err());
    }

    #[test]
    fn parse_histogram_range_spec_and_strict() {
        assert_eq!(parse_histogram_range_spec("0,100", false), Ok((0.0, 100.0)));
        assert_eq!(parse_histogram_range_spec("[ -5.5 , 12.5 ]", false), Ok((-5.5, 12.5)));
        assert!(parse_histogram_range_spec("5,5", false).is_err());
        assert_eq!(parse_histogram_range_spec("5,5", true), Ok((5.0, 5.0)));
        assert!(parse_histogram_range_spec("10,5", true).is_err());
        assert!(parse_histogram_range_spec("0,10,20", false).is_err());
        assert!(parse_histogram_range_spec("10", false).is_err());
        assert!(parse_histogram_range_spec("0,inf", false).is_err());

        assert_eq!(parse_histogram_range_strict("0,100", false), Ok((0.0, 100.0)));
        assert_eq!(parse_histogram_range_strict("5,5", true), Ok((5.0, 5.0)));
        assert!(parse_histogram_range_strict("5,5", false).is_err());
        assert!(parse_histogram_range_strict("[0,100]", false).is_err());
        assert!(parse_histogram_range_strict("0, 100", false).is_err());
        assert!(parse_histogram_range_strict("0,10,20", false).is_err());
        assert!(parse_histogram_range_strict("10", false).is_err());
    }

    #[test]
    fn validate_stac_datetime_range_accepts_rfc3339_and_open_intervals() {
        for valid in [
            "2023-01-15T00:00:00Z",
            " 2023-06-01T12:30:00+02:00 ",
            "2023-01-01T00:00:00Z/2023-12-31T23:59:59Z",
            "2023-01-01T00:00:00Z/..",
            "../2023-12-31T23:59:59Z",
            "2023-01-01T00:00:00Z/",
            "/2023-12-31T23:59:59Z",
        ] {
            assert!(validate_stac_datetime_range(valid), "expected valid: {valid}");
        }

        for invalid in [
            "",
            "   ",
            "..",
            "../..",
            "/",
            "../",
            "/..",
            "not-a-date",
            "2023-01-01T00:00:00Z/not-a-date",
            "2023-01-01T00:00:00Z/2023-06-01T00:00:00Z/2023-12-31T00:00:00Z",
        ] {
            assert!(!validate_stac_datetime_range(invalid), "expected invalid: {invalid}");
        }
    }

    #[test]
    fn parse_resample_mode_covers_all_modes_and_rejects_unknown() {
        let cases = [
            ("nearest", ResampleMode::Nearest),
            ("bilinear", ResampleMode::Bilinear),
            ("cubic", ResampleMode::Cubic),
            ("cubic_spline", ResampleMode::CubicSpline),
            ("cubicspline", ResampleMode::CubicSpline),
            ("lanczos", ResampleMode::Lanczos),
            ("average", ResampleMode::Average),
            ("mode", ResampleMode::Mode),
            ("gauss", ResampleMode::Gauss),
            ("rms", ResampleMode::Rms),
            ("min", ResampleMode::Min),
            ("max", ResampleMode::Max),
            ("med", ResampleMode::Med),
            ("q1", ResampleMode::Q1),
            ("q3", ResampleMode::Q3),
            ("sum", ResampleMode::Sum),
        ];
        for (raw, expected) in cases {
            assert_eq!(parse_resample_mode(raw), Some(expected), "{raw}");
        }
        assert_eq!(parse_resample_mode("NEAREST"), None);
        assert_eq!(parse_resample_mode("unknown"), None);
        assert_eq!(parse_resample_mode(""), None);
    }

    #[cfg(feature = "pgstac")]
    #[test]
    fn parse_resample_mode_strict_enforces_parameter_specific_allowlists() {
        // cubicspline alias is rejected for both parameters, while cubic_spline is accepted
        assert_eq!(parse_resample_mode_strict("resampling", "cubicspline"), None);
        assert_eq!(parse_resample_mode_strict("reproject", "cubicspline"), None);
        assert_eq!(parse_resample_mode_strict("resampling", "cubic_spline"), Some(ResampleMode::CubicSpline));
        assert_eq!(parse_resample_mode_strict("reproject", "cubic_spline"), Some(ResampleMode::CubicSpline));

        // gauss is valid for resampling, rejected for reproject
        assert_eq!(parse_resample_mode_strict("resampling", "gauss"), Some(ResampleMode::Gauss));
        assert_eq!(parse_resample_mode_strict("reproject", "gauss"), None);

        // warp-only aggregate modes are valid for reproject, rejected for resampling
        for (name, expected) in [
            ("max", ResampleMode::Max),
            ("min", ResampleMode::Min),
            ("med", ResampleMode::Med),
            ("q1", ResampleMode::Q1),
            ("q3", ResampleMode::Q3),
            ("sum", ResampleMode::Sum),
        ] {
            assert_eq!(parse_resample_mode_strict("reproject", name), Some(expected), "reproject/{name}");
            assert_eq!(parse_resample_mode_strict("resampling", name), None, "resampling/{name}");
        }

        // common modes accepted for both
        for name in ["nearest", "bilinear", "cubic", "lanczos", "average", "mode", "rms"] {
            assert!(parse_resample_mode_strict("resampling", name).is_some(), "resampling/{name}");
            assert!(parse_resample_mode_strict("reproject", name).is_some(), "reproject/{name}");
        }
        assert_eq!(parse_resample_mode_strict("resampling", "invalid"), None);
        assert_eq!(parse_resample_mode_strict("reproject", "invalid"), None);
    }
}
