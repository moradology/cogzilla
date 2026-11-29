//! Shared OGC API - Coverages 1.0 protocol kernel (`/coverage`, `/coverage/domainset`,
//! `/coverage/rangetype`, `/coverage/schema`) across `/cog`, `/stac`, and `/zarr` routers.

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_kernel::OutputFormat;
use cogzilla_proj::CrsModel;
use cogzilla_raster::SampleType;
use serde_json::{Value, json};

use crate::engine::{BandRequest, EngineError, TileEngine};
use crate::stac::{StacRasterAsset, StacSource};
use crate::stats::render_crs_bbox;

use super::geo::dataset_native_crs_and_bounds;
use super::stac::{
    asset_crs_and_bounds, build_resolved_band_request_for_assets, primary_resample,
    resolve_stac_poly, target_grid_asset,
};
use super::{
    GEOTIFF_CONTENT_TYPE, ParsedQuery, Resp, apply_unscale_cogs, attach_geo_headers,
    bbox_to_wgs84, data_band_count, error_to_http_response, expand_stac_asset_bidx,
    parse_coord_crs_with_epsg, percent_decode_opts, query_key, render_stac_raster_bbox_opt,
    reproject_wgs84_bounds, resolve_custom_lut, resolve_custom_lut_opt, resolve_resample,
    to_http_response, widest_sample_type,
};

const MAX_COVERAGE_DIM: u32 = 4096;
const MAX_COVJSON_VALUES: usize = 4_194_304;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CoverageFormat {
    GeoTiff,
    Npy,
    CoverageJson,
}

impl CoverageFormat {
    pub(super) fn content_type(self) -> &'static str {
        match self {
            Self::GeoTiff => GEOTIFF_CONTENT_TYPE,
            Self::Npy => "application/x-binary",
            Self::CoverageJson => "application/prs.coverage+json",
        }
    }

    pub(super) fn from_query_and_accept(
        raw_query: &str,
        accept_hdr: Option<&str>,
    ) -> Result<Self, EngineError> {
        let mut explicit: Option<String> = None;
        for pair in raw_query.split('&').filter(|s| !s.is_empty()) {
            let (k_raw, v_raw) = pair.split_once('=').unwrap_or((pair, ""));
            let k = query_key(k_raw).to_ascii_lowercase();
            if matches!(k.as_str(), "f" | "format") {
                explicit = Some(percent_decode_opts(v_raw, false).trim().to_ascii_lowercase());
            }
        }
        if let Some(fmt) = explicit {
            return match fmt.as_str() {
                "tif" | "tiff" | "geotiff" | "image/tiff" | "image/tiff; application=geotiff" => {
                    Ok(Self::GeoTiff)
                }
                "npy" | "application/x-binary" | "application/x-npy" => Ok(Self::Npy),
                "covjson"
                | "coveragejson"
                | "json"
                | "application/prs.coverage+json"
                | "application/json" => Ok(Self::CoverageJson),
                other => Err(EngineError::BadRequest(format!(
                    "unsupported coverage format '{other}' (use geotiff/tif, npy, or coveragejson)"
                ))),
            };
        }
        if let Some(accept) = accept_hdr {
            let low = accept.to_ascii_lowercase();
            if low.contains("application/prs.coverage+json") {
                return Ok(Self::CoverageJson);
            }
            if low.contains("application/x-binary") || low.contains("application/x-npy") {
                return Ok(Self::Npy);
            }
            if low.contains("application/json") && !low.contains("image/tiff") && !low.contains("*/*") {
                return Ok(Self::CoverageJson);
            }
        }
        Ok(Self::GeoTiff)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum SubsetRange {
    Point(String),
    Interval(Option<String>, Option<String>),
}

#[derive(Debug, Clone, Default)]
pub(super) struct CoveragesSubsets {
    pub(super) x: Option<(f64, f64)>,
    pub(super) y: Option<(f64, f64)>,
    pub(super) used_lat_lon: bool,
    pub(super) used_projected_xy: bool,
    pub(super) extra: Vec<(String, SubsetRange)>,
}

#[derive(Debug, Clone)]
pub(super) struct CoveragesParams {
    pub(super) format: CoverageFormat,
    pub(super) subsets: CoveragesSubsets,
    pub(super) subset_crs: Option<(CrsModel, u16)>,
    pub(super) out_crs: Option<(CrsModel, u16)>,
    pub(super) properties: Vec<String>,
    pub(super) scale_factor: Option<f64>,
    pub(super) scale_axes: Vec<(String, f64)>,
    pub(super) scale_size: Vec<(String, u32)>,
    pub(super) explicit_return_mask: bool,
}

fn split_top_level_commas(s: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut start = 0usize;
    let mut paren_depth = 0usize;
    let mut in_quote: Option<char> = None;
    let mut escaped = false;
    for (i, ch) in s.char_indices() {
        if let Some(q) = in_quote {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == q {
                in_quote = None;
            }
            continue;
        }
        match ch {
            '"' | '\'' => in_quote = Some(ch),
            '(' => paren_depth += 1,
            ')' => paren_depth = paren_depth.saturating_sub(1),
            ',' if paren_depth == 0 => {
                let p = s[start..i].trim();
                if !p.is_empty() {
                    parts.push(p.to_string());
                }
                start = i + 1;
            }
            _ => {}
        }
    }
    let tail = s[start..].trim();
    if !tail.is_empty() {
        parts.push(tail.to_string());
    }
    parts
}

fn strip_quotes(s: &str) -> String {
    let t = s.trim();
    if t.len() >= 2
        && ((t.starts_with('"') && t.ends_with('"')) || (t.starts_with('\'') && t.ends_with('\'')))
    {
        t[1..t.len() - 1].to_string()
    } else {
        t.to_string()
    }
}

fn norm_bound_opt(s: &str) -> Option<String> {
    let u = strip_quotes(s);
    let t = u.trim();
    if t.is_empty() || t == "*" {
        None
    } else {
        Some(t.to_string())
    }
}

fn looks_like_iso_start(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() >= 4
        && b[0].is_ascii_digit()
        && b[1].is_ascii_digit()
        && b[2].is_ascii_digit()
        && b[3].is_ascii_digit()
        && (b.len() == 4 || b[4] == b'-')
}

fn parse_subset_range(inner: &str) -> Result<SubsetRange, EngineError> {
    let t = inner.trim();
    if t.is_empty() {
        return Err(EngineError::BadRequest("empty subset() interval".into()));
    }
    // Quote-aware split for `low:high`
    let first = t.chars().next().unwrap();
    if first == '"' || first == '\'' {
        let mut end_q = None;
        let mut esc = false;
        for (i, ch) in t.char_indices().skip(1) {
            if esc {
                esc = false;
            } else if ch == '\\' {
                esc = true;
            } else if ch == first {
                end_q = Some(i);
                break;
            }
        }
        let Some(q_idx) = end_q else {
            return Err(EngineError::BadRequest(format!(
                "unterminated quote in subset('{t}')"
            )));
        };
        let left = norm_bound_opt(&t[..=q_idx]);
        let rest = t[q_idx + 1..].trim();
        if rest.is_empty() {
            return match left {
                Some(v) => Ok(SubsetRange::Point(v)),
                None => Err(EngineError::BadRequest("empty quoted subset value".into())),
            };
        }
        let Some(after_colon) = rest.strip_prefix(':') else {
            return Err(EngineError::BadRequest(format!(
                "expected ':' separator in subset('{t}')"
            )));
        };
        let right = norm_bound_opt(after_colon);
        if left.is_none() && right.is_none() {
            return Err(EngineError::BadRequest("subset(*:*) has no finite bound".into()));
        }
        return Ok(SubsetRange::Interval(left, right));
    }

    // Unquoted: count colons cleanly so ISO-8601 timestamps `2020-01-01T00:00:00Z` work
    // both as single values and as `2020-01-01T00:00:00Z:2020-01-02T00:00:00Z` / `...:*`.
    let colon_count = t.bytes().filter(|&b| b == b':').count();
    if colon_count == 0 {
        let val = norm_bound_opt(t).ok_or_else(|| {
            EngineError::BadRequest("single subset value cannot be '*'".into())
        })?;
        return Ok(SubsetRange::Point(val));
    }
    if colon_count == 1 {
        let (l, r) = t.split_once(':').unwrap();
        let left = norm_bound_opt(l);
        let right = norm_bound_opt(r);
        if left.is_none() && right.is_none() {
            return Err(EngineError::BadRequest("subset(*:*) has no finite bound".into()));
        }
        return Ok(SubsetRange::Interval(left, right));
    }
    // Multiple colons: look for an interval separator where RHS is `*` or starts with `YYYY-`.
    for (idx, _) in t.match_indices(':') {
        let l_raw = t[..idx].trim();
        let r_raw = t[idx + 1..].trim();
        if r_raw == "*" || looks_like_iso_start(r_raw) {
            let left = norm_bound_opt(l_raw);
            let right = norm_bound_opt(r_raw);
            return Ok(SubsetRange::Interval(left, right));
        }
    }
    // Otherwise a single timestamp containing colons (e.g. `2020-01-01T00:00:00Z`)
    Ok(SubsetRange::Point(t.to_string()))
}

fn parse_axis_parens(clause: &str) -> Result<(String, String), EngineError> {
    let trimmed = clause.trim();
    let Some(open) = trimmed.find('(') else {
        return Err(EngineError::BadRequest(format!(
            "expected Axis(value) syntax, got '{trimmed}'"
        )));
    };
    let Some(inner) = trimmed[open + 1..].strip_suffix(')') else {
        return Err(EngineError::BadRequest(format!(
            "expected closing ')' in '{trimmed}'"
        )));
    };
    let axis = trimmed[..open].trim().to_string();
    if axis.is_empty() {
        return Err(EngineError::BadRequest(format!("missing axis name in '{trimmed}'")));
    }
    Ok((axis, inner.trim().to_string()))
}

fn classify_spatial_axis(axis_lower: &str) -> Option<(bool, bool)> {
    // Returns Some((is_x_axis, is_latlon))
    match axis_lower {
        "lon" | "long" | "longitude" => Some((true, true)),
        "x" | "e" | "easting" => Some((true, false)),
        "lat" | "latitude" => Some((false, true)),
        "y" | "n" | "northing" => Some((false, false)),
        _ => None,
    }
}

impl CoveragesParams {
    pub(super) fn parse(raw_query: &str, accept_hdr: Option<&str>) -> Result<Self, EngineError> {
        let format = CoverageFormat::from_query_and_accept(raw_query, accept_hdr)?;
        let mut subsets = CoveragesSubsets::default();
        let mut subset_crs: Option<(CrsModel, u16)> = None;
        let mut out_crs: Option<(CrsModel, u16)> = None;
        let mut properties: Vec<String> = Vec::new();
        let mut scale_factor: Option<f64> = None;
        let mut scale_axes: Vec<(String, f64)> = Vec::new();
        let mut scale_size: Vec<(String, u32)> = Vec::new();
        let mut explicit_return_mask = false;

        for pair in raw_query.split('&').filter(|s| !s.is_empty()) {
            let (k_raw, v_raw) = pair.split_once('=').unwrap_or((pair, ""));
            let k = query_key(k_raw).to_ascii_lowercase();
            let v = percent_decode_opts(v_raw, false);
            match k.as_str() {
                "return_mask" => explicit_return_mask = true,
                "subset" => {
                    for clause in split_top_level_commas(&v) {
                        let (axis, inner) = parse_axis_parens(&clause)?;
                        let range = parse_subset_range(&inner)?;
                        let axis_lower = axis.to_ascii_lowercase();
                        if let Some((is_x, is_latlon)) = classify_spatial_axis(&axis_lower) {
                            if is_latlon {
                                subsets.used_lat_lon = true;
                            } else {
                                subsets.used_projected_xy = true;
                            }
                            let SubsetRange::Interval(low_opt, high_opt) = range else {
                                return Err(EngineError::BadRequest(format!(
                                    "spatial subset '{axis}({inner})' requires a low:high interval"
                                )));
                            };
                            let low = match low_opt {
                                Some(s) => s.parse::<f64>().map_err(|_| {
                                    EngineError::BadRequest(format!(
                                        "invalid numeric subset bound '{s}' for axis '{axis}'"
                                    ))
                                })?,
                                None => f64::NEG_INFINITY,
                            };
                            let high = match high_opt {
                                Some(s) => s.parse::<f64>().map_err(|_| {
                                    EngineError::BadRequest(format!(
                                        "invalid numeric subset bound '{s}' for axis '{axis}'"
                                    ))
                                })?,
                                None => f64::INFINITY,
                            };
                            if low.is_nan() || high.is_nan() || (low.is_finite() && high.is_finite() && low >= high) {
                                return Err(EngineError::BadRequest(format!(
                                    "invalid spatial subset interval for '{axis}': lower bound must be < upper bound"
                                )));
                            }
                            if is_x {
                                if subsets.x.is_some() {
                                    return Err(EngineError::BadRequest(format!(
                                        "duplicate spatial X subset axis '{axis}'"
                                    )));
                                }
                                subsets.x = Some((low, high));
                            } else {
                                if subsets.y.is_some() {
                                    return Err(EngineError::BadRequest(format!(
                                        "duplicate spatial Y subset axis '{axis}'"
                                    )));
                                }
                                subsets.y = Some((low, high));
                            }
                        } else {
                            subsets.extra.push((axis_lower, range));
                        }
                    }
                }
                "subset-crs" | "subset_crs" => {
                    let trimmed = v.trim();
                    if !trimmed.is_empty() {
                        let parsed = parse_coord_crs_with_epsg(trimmed)
                            .map_err(EngineError::BadRequest)?;
                        subset_crs = Some(parsed);
                    }
                }
                "crs" => {
                    let trimmed = v.trim();
                    if !trimmed.is_empty() {
                        let parsed = parse_coord_crs_with_epsg(trimmed)
                            .map_err(EngineError::BadRequest)?;
                        out_crs = Some(parsed);
                    }
                }
                "properties" => {
                    for p in v.split(',') {
                        let p = p.trim();
                        if !p.is_empty() {
                            properties.push(p.to_string());
                        }
                    }
                }
                "scale-factor" | "scale_factor" => {
                    let f = v.trim().parse::<f64>().map_err(|_| {
                        EngineError::BadRequest(format!("invalid scale-factor '{v}'"))
                    })?;
                    if !f.is_finite() || f <= 0.0 {
                        return Err(EngineError::BadRequest(
                            "scale-factor must be a positive finite number".into(),
                        ));
                    }
                    scale_factor = Some(f);
                }
                "scale-axes" | "scale_axes" => {
                    for clause in split_top_level_commas(&v) {
                        let (axis, inner) = parse_axis_parens(&clause)?;
                        let f = inner.parse::<f64>().map_err(|_| {
                            EngineError::BadRequest(format!(
                                "invalid scale-axes factor '{inner}' for '{axis}'"
                            ))
                        })?;
                        if !f.is_finite() || f <= 0.0 {
                            return Err(EngineError::BadRequest(format!(
                                "scale-axes factor for '{axis}' must be positive finite"
                            )));
                        }
                        scale_axes.push((axis.to_ascii_lowercase(), f));
                    }
                }
                "scale-size" | "scale_size" => {
                    for clause in split_top_level_commas(&v) {
                        let (axis, inner) = parse_axis_parens(&clause)?;
                        let sz = inner.parse::<u32>().map_err(|_| {
                            EngineError::BadRequest(format!(
                                "invalid scale-size integer '{inner}' for '{axis}'"
                            ))
                        })?;
                        if sz == 0 || sz > MAX_COVERAGE_DIM {
                            return Err(EngineError::BadRequest(format!(
                                "scale-size for '{axis}' must be in 1..={MAX_COVERAGE_DIM}"
                            )));
                        }
                        scale_size.push((axis.to_ascii_lowercase(), sz));
                    }
                }
                _ => {}
            }
        }
        let scaling_modes = usize::from(scale_factor.is_some())
            + usize::from(!scale_axes.is_empty())
            + usize::from(!scale_size.is_empty());
        if scaling_modes > 1 {
            return Err(EngineError::BadRequest(
                "specify at most one of scale-factor, scale-axes, or scale-size".into(),
            ));
        }

        Ok(Self {
            format,
            subsets,
            subset_crs,
            out_crs,
            properties,
            scale_factor,
            scale_axes,
            scale_size,
            explicit_return_mask,
        })
    }
}

pub(super) struct CoverageSpatialGrid {
    pub(super) out_crs: CrsModel,
    pub(super) out_epsg: Option<u16>,
    pub(super) out_bbox: [f64; 4],
    pub(super) out_w: u32,
    pub(super) out_h: u32,
    pub(super) is_crs84: bool,
}

fn crs_models_equivalent(a_epsg: Option<u16>, a: &CrsModel, b_epsg: Option<u16>, b: &CrsModel) -> bool {
    if a.is_wgs84_degrees() && b.is_wgs84_degrees() {
        return true;
    }
    if matches!(a, CrsModel::Epsg3857) && matches!(b, CrsModel::Epsg3857) {
        return true;
    }
    a_epsg.is_some() && a_epsg == b_epsg
}

fn transform_bbox(
    bbox: [f64; 4],
    src_epsg: Option<u16>,
    src_crs: &CrsModel,
    dst_epsg: Option<u16>,
    dst_crs: &CrsModel,
) -> Result<[f64; 4], EngineError> {
    if crs_models_equivalent(src_epsg, src_crs, dst_epsg, dst_crs) {
        return Ok(bbox);
    }
    let wgs = if src_crs.is_wgs84_degrees() {
        bbox
    } else {
        bbox_to_wgs84(bbox, Some(src_crs))?
    };
    if dst_crs.is_wgs84_degrees() {
        Ok(wgs)
    } else {
        reproject_wgs84_bounds(wgs, dst_crs)
    }
}

pub(super) fn resolve_coverage_spatial_grid(
    nat_crs: &CrsModel,
    nat_epsg: Option<u16>,
    nat_bbox: [f64; 4],
    nat_w: u32,
    nat_h: u32,
    params: &CoveragesParams,
) -> Result<CoverageSpatialGrid, EngineError> {
    let (out_crs, out_epsg, is_crs84) = match params.out_crs {
        Some((ref m, e)) => (m.clone(), Some(e), e == 4326 && params.subsets.used_lat_lon),
        None => (nat_crs.clone(), nat_epsg, false),
    };
    let nat_wgs84 = if nat_crs.is_wgs84_degrees() {
        nat_bbox
    } else {
        bbox_to_wgs84(nat_bbox, Some(nat_crs))?
    };
    let full_out_bbox = if crs_models_equivalent(nat_epsg, nat_crs, out_epsg, &out_crs) {
        nat_bbox
    } else if out_crs.is_wgs84_degrees() {
        nat_wgs84
    } else {
        reproject_wgs84_bounds(nat_wgs84, &out_crs)?
    };

    let out_bbox = if params.subsets.x.is_some() || params.subsets.y.is_some() {
        let (sub_crs, sub_epsg) = match params.subset_crs {
            Some((ref m, e)) => (m.clone(), Some(e)),
            None if params.subsets.used_lat_lon && !params.subsets.used_projected_xy => {
                (CrsModel::Geographic, Some(4326))
            }
            None => (nat_crs.clone(), nat_epsg),
        };
        let full_sub_bbox = if crs_models_equivalent(nat_epsg, nat_crs, sub_epsg, &sub_crs) {
            nat_bbox
        } else if sub_crs.is_wgs84_degrees() {
            nat_wgs84
        } else {
            reproject_wgs84_bounds(nat_wgs84, &sub_crs)?
        };
        let (sx0, sx1) = match params.subsets.x {
            Some((l, h)) => (
                if l.is_finite() { l } else { full_sub_bbox[0] },
                if h.is_finite() { h } else { full_sub_bbox[2] },
            ),
            None => (full_sub_bbox[0], full_sub_bbox[2]),
        };
        let (sy0, sy1) = match params.subsets.y {
            Some((l, h)) => (
                if l.is_finite() { l } else { full_sub_bbox[1] },
                if h.is_finite() { h } else { full_sub_bbox[3] },
            ),
            None => (full_sub_bbox[1], full_sub_bbox[3]),
        };
        if sx0 >= sx1 || sy0 >= sy1 {
            return Err(EngineError::BadRequest(format!(
                "invalid subset bounds: [{sx0}, {sy0}, {sx1}, {sy1}]"
            )));
        }
        let sub_bbox = [sx0, sy0, sx1, sy1];
        let mapped = transform_bbox(sub_bbox, sub_epsg, &sub_crs, out_epsg, &out_crs)?;
        // Reject completely disjoint subsets so clients get an explicit 400 rather than blank arrays.
        if mapped[2] <= full_out_bbox[0]
            || mapped[0] >= full_out_bbox[2]
            || mapped[3] <= full_out_bbox[1]
            || mapped[1] >= full_out_bbox[3]
        {
            return Err(EngineError::BadRequest(
                "requested spatial subset lies outside coverage domain".into(),
            ));
        }
        mapped
    } else {
        full_out_bbox
    };

    let full_span_x = (full_out_bbox[2] - full_out_bbox[0]).abs().max(1e-12);
    let full_span_y = (full_out_bbox[3] - full_out_bbox[1]).abs().max(1e-12);
    let sub_span_x = (out_bbox[2] - out_bbox[0]).abs().max(1e-12);
    let sub_span_y = (out_bbox[3] - out_bbox[1]).abs().max(1e-12);
    let base_w_f = (nat_w as f64 * (sub_span_x / full_span_x)).max(1.0);
    let base_h_f = (nat_h as f64 * (sub_span_y / full_span_y)).max(1.0);

    let (mut out_w_f, mut out_h_f) = if let Some(sf) = params.scale_factor {
        (base_w_f / sf, base_h_f / sf)
    } else if !params.scale_axes.is_empty() {
        let mut fx = 1.0f64;
        let mut fy = 1.0f64;
        for (ax, f) in &params.scale_axes {
            match classify_spatial_axis(ax) {
                Some((true, _)) => fx = *f,
                Some((false, _)) => fy = *f,
                None => {}
            }
        }
        (base_w_f / fx, base_h_f / fy)
    } else if !params.scale_size.is_empty() {
        let mut sx: Option<u32> = None;
        let mut sy: Option<u32> = None;
        for (ax, sz) in &params.scale_size {
            match classify_spatial_axis(ax) {
                Some((true, _)) => sx = Some(*sz),
                Some((false, _)) => sy = Some(*sz),
                None => {}
            }
        }
        match (sx, sy) {
            (Some(w), Some(h)) => (f64::from(w), f64::from(h)),
            (Some(w), None) => {
                let wf = f64::from(w);
                (wf, (wf * (base_h_f / base_w_f)).max(1.0))
            }
            (None, Some(h)) => {
                let hf = f64::from(h);
                ((hf * (base_w_f / base_h_f)).max(1.0), hf)
            }
            (None, None) => (base_w_f, base_h_f),
        }
    } else {
        (base_w_f, base_h_f)
    };

    let max_dim = out_w_f.max(out_h_f);
    if max_dim > f64::from(MAX_COVERAGE_DIM) {
        let down = f64::from(MAX_COVERAGE_DIM) / max_dim;
        out_w_f *= down;
        out_h_f *= down;
    }

    let out_w = (out_w_f.round() as u32).clamp(1, MAX_COVERAGE_DIM);
    let out_h = (out_h_f.round() as u32).clamp(1, MAX_COVERAGE_DIM);

    Ok(CoverageSpatialGrid {
        out_crs,
        out_epsg,
        out_bbox,
        out_w,
        out_h,
        is_crs84,
    })
}

pub(super) fn coverage_crs_uri(epsg: Option<u16>, is_crs84: bool) -> String {
    if is_crs84 {
        "http://www.opengis.net/def/crs/OGC/1.3/CRS84".to_string()
    } else if let Some(code) = epsg {
        format!("http://www.opengis.net/def/crs/EPSG/0/{code}")
    } else {
        "http://www.opengis.net/def/crs/OGC/1.3/CRS84".to_string()
    }
}

#[derive(Debug, Clone)]
pub(super) struct DomainExtraAxis {
    pub(super) label: String,
    pub(super) len: u64,
    pub(super) uom: String,
    pub(super) is_time: bool,
    pub(super) coordinates: Vec<Value>,
    pub(super) lower_bound: Value,
    pub(super) upper_bound: Value,
}

#[derive(Debug, Clone)]
pub(super) struct CoverageJsonExtraAxis {
    pub(super) key: String,
    pub(super) is_time: bool,
    pub(super) is_elevation: bool,
    pub(super) uom: Option<String>,
    pub(super) values: Vec<Value>,
}

#[derive(Debug, Clone)]
pub(super) struct CoverageFieldDesc {
    pub(super) name: String,
    pub(super) description: String,
    pub(super) sample_type: SampleType,
    pub(super) nodata: Option<f64>,
    pub(super) uom: Option<String>,
}

fn ogc_datatype_uri(st: SampleType) -> &'static str {
    match st {
        SampleType::Bool => "http://www.opengis.net/def/dataType/OGC/0/boolean",
        SampleType::Uint1 | SampleType::Uint4 | SampleType::Uint8 => {
            "http://www.opengis.net/def/dataType/OGC/0/unsignedByte"
        }
        SampleType::Int8 => "http://www.opengis.net/def/dataType/OGC/0/byte",
        SampleType::Uint12 | SampleType::Uint16 => {
            "http://www.opengis.net/def/dataType/OGC/0/unsignedShort"
        }
        SampleType::Int16 => "http://www.opengis.net/def/dataType/OGC/0/short",
        SampleType::Uint32 => "http://www.opengis.net/def/dataType/OGC/0/unsignedInt",
        SampleType::Int32 => "http://www.opengis.net/def/dataType/OGC/0/int",
        SampleType::Uint64 => "http://www.opengis.net/def/dataType/OGC/0/unsignedLong",
        SampleType::Int64 => "http://www.opengis.net/def/dataType/OGC/0/long",
        SampleType::Float16 | SampleType::Float32 => {
            "http://www.opengis.net/def/dataType/OGC/0/float32"
        }
        SampleType::Float64 => "http://www.opengis.net/def/dataType/OGC/0/float64",
    }
}

fn spatial_axis_labels_and_uom(crs: &CrsModel, is_crs84: bool) -> (&'static str, &'static str, &'static str) {
    if is_crs84 || crs.is_geographic() {
        ("Lon", "Lat", "deg")
    } else {
        ("X", "Y", "m")
    }
}

pub(super) fn build_domainset_json(
    crs_uri: &str,
    crs: &CrsModel,
    is_crs84: bool,
    bbox: [f64; 4],
    width: u32,
    height: u32,
    extra_axes: &[DomainExtraAxis],
) -> Value {
    let (x_label, y_label, uom) = spatial_axis_labels_and_uom(crs, is_crs84);
    let res_x = (bbox[2] - bbox[0]) / f64::from(width.max(1));
    let res_y = (bbox[3] - bbox[1]) / f64::from(height.max(1));

    let mut axis_labels: Vec<Value> = Vec::with_capacity(2 + extra_axes.len());
    let mut axes = Vec::with_capacity(2 + extra_axes.len());
    let mut index_labels: Vec<Value> = Vec::with_capacity(2 + extra_axes.len());
    let mut grid_axes = Vec::with_capacity(2 + extra_axes.len());

    axis_labels.push(json!(x_label));
    axis_labels.push(json!(y_label));
    axes.push(json!({
        "type": "RegularAxis",
        "axisLabel": x_label,
        "lowerBound": bbox[0],
        "upperBound": bbox[2],
        "resolution": res_x,
        "uomLabel": uom,
    }));
    axes.push(json!({
        "type": "RegularAxis",
        "axisLabel": y_label,
        "lowerBound": bbox[1],
        "upperBound": bbox[3],
        "resolution": res_y,
        "uomLabel": uom,
    }));

    index_labels.push(json!("i"));
    index_labels.push(json!("j"));
    grid_axes.push(json!({
        "type": "IndexAxis",
        "axisLabel": "i",
        "lowerBound": 0,
        "upperBound": width.saturating_sub(1),
    }));
    grid_axes.push(json!({
        "type": "IndexAxis",
        "axisLabel": "j",
        "lowerBound": 0,
        "upperBound": height.saturating_sub(1),
    }));

    for (idx, ex) in extra_axes.iter().enumerate() {
        axis_labels.push(json!(ex.label));
        let ax_obj = if !ex.coordinates.is_empty() {
            json!({
                "type": "IrregularAxis",
                "axisLabel": ex.label,
                "lowerBound": ex.lower_bound,
                "upperBound": ex.upper_bound,
                "coordinate": ex.coordinates,
                "uomLabel": ex.uom,
            })
        } else {
            json!({
                "type": "RegularAxis",
                "axisLabel": ex.label,
                "lowerBound": ex.lower_bound,
                "upperBound": ex.upper_bound,
                "uomLabel": ex.uom,
            })
        };
        axes.push(ax_obj);
        let idx_name = if ex.is_time {
            "t".to_string()
        } else {
            format!("k{idx}")
        };
        index_labels.push(json!(idx_name));
        grid_axes.push(json!({
            "type": "IndexAxis",
            "axisLabel": idx_name,
            "lowerBound": 0,
            "upperBound": ex.len.saturating_sub(1),
        }));
    }

    let grid_crs = format!(
        "http://www.opengis.net/def/crs/OGC/0/Index{}D",
        2 + extra_axes.len()
    );
    json!({
        "type": "DomainSet",
        "generalGrid": {
            "type": "GeneralGridCoverage",
            "srsName": crs_uri,
            "axisLabels": axis_labels,
            "axis": axes,
            "gridLimits": {
                "type": "GridLimits",
                "srsName": grid_crs,
                "axisLabels": index_labels,
                "axis": grid_axes,
            }
        }
    })
}

pub(super) fn build_rangetype_json(fields: &[CoverageFieldDesc]) -> Value {
    let items: Vec<Value> = fields
        .iter()
        .map(|f| {
            let mut obj = json!({
                "id": f.name,
                "type": "Quantity",
                "name": f.name,
                "description": f.description,
                "encodingInfo": {
                    "dataType": ogc_datatype_uri(f.sample_type),
                }
            });
            if let Some(nd) = f.nodata.filter(|v| v.is_finite()) {
                obj["nodata"] = json!(nd);
            }
            if let Some(ref u) = f.uom {
                obj["uom"] = json!({ "code": u });
            }
            obj
        })
        .collect();
    json!({
        "type": "DataRecord",
        "field": items,
    })
}

pub(super) fn build_schema_json(title: &str, fields: &[CoverageFieldDesc]) -> Value {
    let mut props = serde_json::Map::new();
    for (idx, f) in fields.iter().enumerate() {
        let json_ty = match f.sample_type {
            SampleType::Bool => "boolean",
            SampleType::Float16 | SampleType::Float32 | SampleType::Float64 => "number",
            _ => "integer",
        };
        let mut prop = json!({
            "title": f.name,
            "description": f.description,
            "type": json_ty,
            "x-ogc-propertySeq": idx + 1,
        });
        if let Some(ref u) = f.uom {
            prop["x-ogc-unit"] = json!(u);
        }
        props.insert(f.name.clone(), prop);
    }
    json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "title": title,
        "properties": Value::Object(props),
    })
}

fn covjson_ndarray_vals(vals: &[f64], is_int: bool) -> Vec<Value> {
    vals.iter()
        .map(|&v| {
            if !v.is_finite() {
                Value::Null
            } else if is_int {
                json!(v.round() as i64)
            } else {
                json!(v)
            }
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_coveragejson_bytes(
    crs_uri: &str,
    crs: &CrsModel,
    is_crs84: bool,
    bbox: [f64; 4],
    width: u32,
    height: u32,
    extra_axes: &[CoverageJsonExtraAxis],
    fields: &[CoverageFieldDesc],
    ranges_f64: &[Vec<f64>],
) -> Result<Bytes, EngineError> {
    let total_elems: usize = ranges_f64.iter().map(Vec::len).sum();
    if total_elems > MAX_COVJSON_VALUES {
        return Err(EngineError::BadRequest(format!(
            "CoverageJSON output has {total_elems} values (max {MAX_COVJSON_VALUES}); apply subset= or scale-factor=/scale-size= or request GeoTIFF/NPY"
        )));
    }
    let w = width as usize;
    let h = height as usize;
    let step_x = (bbox[2] - bbox[0]) / (w.max(1) as f64);
    let step_y = (bbox[3] - bbox[1]) / (h.max(1) as f64);
    let x_start = bbox[0] + 0.5 * step_x;
    let x_stop = bbox[2] - 0.5 * step_x;
    let y_start = bbox[3] - 0.5 * step_y;
    let y_stop = bbox[1] + 0.5 * step_y;

    let mut axes_obj = serde_json::Map::new();
    axes_obj.insert("x".into(), json!({ "start": x_start, "stop": x_stop, "num": w }));
    axes_obj.insert("y".into(), json!({ "start": y_start, "stop": y_stop, "num": h }));

    let mut referencing = Vec::new();
    let sys = if is_crs84 || crs.is_geographic() {
        json!({ "type": "GeographicCRS", "id": crs_uri })
    } else {
        json!({ "type": "ProjectedCRS", "id": crs_uri })
    };
    referencing.push(json!({ "coordinates": ["x", "y"], "system": sys }));

    let mut axis_names: Vec<String> = Vec::with_capacity(2 + extra_axes.len());
    let mut shape: Vec<usize> = Vec::with_capacity(2 + extra_axes.len());
    for ex in extra_axes {
        axes_obj.insert(ex.key.clone(), json!({ "values": ex.values }));
        axis_names.push(ex.key.clone());
        shape.push(ex.values.len().max(1));
        if ex.is_time {
            referencing.push(json!({
                "coordinates": [ex.key],
                "system": { "type": "TemporalRS", "calendar": "Gregorian" }
            }));
        } else if ex.is_elevation {
            let mut vref = json!({
                "coordinates": [ex.key],
                "system": { "type": "VerticalCRS" }
            });
            if let Some(ref u) = ex.uom {
                vref["system"]["cs"] = json!({ "csAxes": [{ "name": { "en": ex.key }, "unit": { "symbol": u } }] });
            }
            referencing.push(vref);
        }
    }
    axis_names.push("y".into());
    axis_names.push("x".into());
    shape.push(h);
    shape.push(w);

    let mut params_obj = serde_json::Map::new();
    let mut ranges_obj = serde_json::Map::new();
    for (f, vals) in fields.iter().zip(ranges_f64.iter()) {
        let mut p_obj = json!({
            "type": "Parameter",
            "description": { "en": f.description },
            "observedProperty": {
                "id": f.name,
                "label": { "en": f.name }
            }
        });
        if let Some(ref u) = f.uom {
            p_obj["unit"] = json!({ "symbol": u });
        }
        params_obj.insert(f.name.clone(), p_obj);

        let is_int = matches!(
            f.sample_type,
            SampleType::Uint1
                | SampleType::Uint4
                | SampleType::Uint8
                | SampleType::Int8
                | SampleType::Uint12
                | SampleType::Uint16
                | SampleType::Int16
                | SampleType::Uint32
                | SampleType::Int32
                | SampleType::Uint64
                | SampleType::Int64
        );
        let data_type = if is_int { "integer" } else { "float" };
        ranges_obj.insert(
            f.name.clone(),
            json!({
                "type": "NdArray",
                "dataType": data_type,
                "axisNames": axis_names,
                "shape": shape,
                "values": covjson_ndarray_vals(vals, is_int),
            }),
        );
    }

    let doc = json!({
        "type": "Coverage",
        "domain": {
            "type": "Domain",
            "domainType": "Grid",
            "axes": Value::Object(axes_obj),
            "referencing": referencing,
        },
        "parameters": Value::Object(params_obj),
        "ranges": Value::Object(ranges_obj),
    });
    Ok(Bytes::from(doc.to_string()))
}

fn resolve_cog_property_bands(
    cog: &cogzilla_io::OpenedCog,
    db: u16,
    pq_bidx: &[u16],
    props: &[String],
) -> Result<(Vec<u16>, Vec<CoverageFieldDesc>), EngineError> {
    let full = cog.index.full_res();
    let mut all_fields = Vec::with_capacity(usize::from(db));
    for b in 1..=db {
        let idx = usize::from(b - 1);
        let desc = cog
            .index
            .band_descriptions
            .get(idx)
            .cloned()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| format!("Band {b}"));
        let st = full.sample_type;
        all_fields.push(CoverageFieldDesc {
            name: format!("b{b}"),
            description: desc,
            sample_type: st,
            nodata: cog.index.nodata_f64.or_else(|| cog.index.nodata.map(f64::from)),
            uom: None,
        });
    }

    if props.is_empty() {
        let sel: Vec<u16> = if pq_bidx.is_empty() {
            (1..=db).collect()
        } else {
            for &b in pq_bidx {
                if b == 0 || b > db {
                    return Err(EngineError::BadRequest(format!(
                        "band index {b} out of range 1..={db}"
                    )));
                }
            }
            pq_bidx.to_vec()
        };
        let fields = sel.iter().map(|&b| all_fields[usize::from(b - 1)].clone()).collect();
        return Ok((sel, fields));
    }

    let mut sel = Vec::with_capacity(props.len());
    let mut fields = Vec::with_capacity(props.len());
    for raw in props {
        let low = raw.to_ascii_lowercase();
        let matched = if let Some(rest) = low.strip_prefix('b').and_then(|s| s.parse::<u16>().ok()) {
            Some(rest)
        } else if let Ok(n) = raw.parse::<u16>() {
            Some(n)
        } else {
            all_fields
                .iter()
                .enumerate()
                .find(|(_, f)| f.description.eq_ignore_ascii_case(raw))
                .map(|(i, _)| (i + 1) as u16)
        };
        let Some(b1) = matched.filter(|&b| b >= 1 && b <= db) else {
            let available: Vec<&str> = all_fields.iter().map(|f| f.name.as_str()).collect();
            return Err(EngineError::BadRequest(format!(
                "unknown coverage property '{raw}' (available: {})",
                available.join(", ")
            )));
        };
        sel.push(b1);
        fields.push(all_fields[usize::from(b1 - 1)].clone());
    }
    Ok((sel, fields))
}

fn raw_band_bytes_to_f64_planes(
    bytes: &[u8],
    fmt: OutputFormat,
    n_bands: usize,
    pixels: usize,
) -> Result<Vec<Vec<f64>>, EngineError> {
    let mut planes = Vec::with_capacity(n_bands);
    if matches!(fmt, OutputFormat::RawF64) && bytes.len() == n_bands * pixels * 8 {
        for bi in 0..n_bands {
            let slice = &bytes[bi * pixels * 8..(bi + 1) * pixels * 8];
            let vals = slice
                .chunks_exact(8)
                .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
                .collect();
            planes.push(vals);
        }
        return Ok(planes);
    }
    if bytes.len() == n_bands * pixels * 4 {
        for bi in 0..n_bands {
            let slice = &bytes[bi * pixels * 4..(bi + 1) * pixels * 4];
            let vals = slice
                .chunks_exact(4)
                .map(|c| f64::from(f32::from_le_bytes(c.try_into().unwrap())))
                .collect();
            planes.push(vals);
        }
        return Ok(planes);
    }
    Err(EngineError::BadRequest(format!(
        "unexpected raster buffer length {} for {} bands of {} pixels",
        bytes.len(),
        n_bands,
        pixels
    )))
}

fn stacked_band_fields(
    cogs: &[Arc<cogzilla_io::OpenedCog>],
    props: &[String],
    pq_bidx: &[u16],
    unscale: bool,
) -> Result<(BandRequest, Vec<CoverageFieldDesc>, SampleType), EngineError> {
    let mut all_fields = Vec::new();
    let db: u16;
    if cogs.len() == 1 {
        db = data_band_count(cogs[0].index.full_res());
        let (sel, fields) = resolve_cog_property_bands(&cogs[0], db, pq_bidx, props)?;
        let st = widest_sample_type(cogs);
        let eff_st = if unscale { SampleType::Float32 } else { st };
        let fields: Vec<CoverageFieldDesc> = fields
            .into_iter()
            .map(|mut f| {
                f.sample_type = eff_st;
                f
            })
            .collect();
        return Ok((BandRequest::MultiBand { bands_1based: sel }, fields, eff_st));
    }
    db = cogs.len() as u16;
    for (i, cog) in cogs.iter().enumerate() {
        let full = cog.index.full_res();
        let st = if unscale { SampleType::Float32 } else { full.sample_type };
        all_fields.push(CoverageFieldDesc {
            name: format!("b{}", i + 1),
            description: cog
                .index
                .band_descriptions
                .first()
                .cloned()
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| format!("Band {}", i + 1)),
            sample_type: st,
            nodata: cog.index.nodata_f64.or_else(|| cog.index.nodata.map(f64::from)),
            uom: None,
        });
    }
    let st = if unscale {
        SampleType::Float32
    } else {
        widest_sample_type(cogs)
    };
    if props.is_empty() && pq_bidx.is_empty() {
        return Ok((
            BandRequest::MultiBand {
                bands_1based: (1..=db).collect(),
            },
            all_fields,
            st,
        ));
    }
    let requested: Vec<u16> = if !props.is_empty() {
        props
            .iter()
            .map(|raw| {
                let low = raw.to_ascii_lowercase();
                let b_opt = low
                    .strip_prefix('b')
                    .and_then(|s| s.parse::<u16>().ok())
                    .or_else(|| raw.parse::<u16>().ok());
                b_opt.filter(|&b| b >= 1 && b <= db).ok_or_else(|| {
                    EngineError::BadRequest(format!("unknown coverage property '{raw}'"))
                })
            })
            .collect::<Result<Vec<_>, _>>()?
    } else {
        pq_bidx.to_vec()
    };
    for &b in &requested {
        if b == 0 || b > db {
            return Err(EngineError::BadRequest(format!(
                "band index {b} out of range 1..={db}"
            )));
        }
    }
    let fields = requested
        .iter()
        .map(|&b| all_fields[usize::from(b - 1)].clone())
        .collect();
    Ok((
        BandRequest::MultiBand {
            bands_1based: requested,
        },
        fields,
        st,
    ))
}

pub(super) async fn handle_cog_coverage(
    engine: &Arc<TileEngine>,
    sub: &[&str],
    _host: &str,
    raw_query: &str,
    pq: &ParsedQuery,
    accept_hdr: Option<&str>,
    if_none_match: Option<&str>,
) -> Resp {
    let res: Result<(Bytes, &'static str, Option<([f64; 4], Option<u16>, bool)>), EngineError> =
        async {
            let params = CoveragesParams::parse(raw_query, accept_hdr)?;
            let cogs = super::open_query_urls(engine, &pq.urls, pq.nodata).await?;
            let (nat_crs, nat_epsg, nat_bbox) = dataset_native_crs_and_bounds(engine, &cogs[0])?;
            let full = cogs[0].index.full_res();

            let (mut bands, fields, out_st) =
                stacked_band_fields(&cogs, &params.properties, &pq.bidx, pq.unscale)?;
            if pq.unscale {
                apply_unscale_cogs(&mut bands, &cogs, None);
            }

            let grid = resolve_coverage_spatial_grid(
                &nat_crs,
                nat_epsg,
                nat_bbox,
                full.width,
                full.height,
                &params,
            )?;
            let uri = coverage_crs_uri(grid.out_epsg, grid.is_crs84);

            match sub {
                ["domainset"] => {
                    let doc = build_domainset_json(
                        &uri,
                        &grid.out_crs,
                        grid.is_crs84,
                        grid.out_bbox,
                        grid.out_w,
                        grid.out_h,
                        &[],
                    );
                    Ok((Bytes::from(doc.to_string()), "application/json", None))
                }
                ["rangetype"] => {
                    let doc = build_rangetype_json(&fields);
                    Ok((Bytes::from(doc.to_string()), "application/json", None))
                }
                ["schema"] => {
                    let doc = build_schema_json("COG Coverage Schema", &fields);
                    Ok((Bytes::from(doc.to_string()), "application/json", None))
                }
                [] => {
                    let resample = resolve_resample(
                        Some(engine),
                        pq,
                        Some(&cogs[0]),
                        grid.out_epsg.unwrap_or(0),
                    );
                    let custom_lut = resolve_custom_lut(pq, &cogs[0], &bands)?;
                    let cf = pq.parse_color_formula()?;
                    let n_bands = fields.len().max(1);
                    let pixels = (grid.out_w as usize) * (grid.out_h as usize);
                    let cov_return_mask = params.explicit_return_mask && pq.return_mask;
                    let raw_f32 = render_crs_bbox(
                        engine,
                        &cogs,
                        grid.out_bbox,
                        &grid.out_crs,
                        grid.out_w,
                        grid.out_h,
                        None,
                        &bands,
                        resample,
                        OutputFormat::RawF32,
                        pq.nodata,
                        custom_lut.as_ref(),
                        cf.as_ref(),
                        cov_return_mask,
                        pq.unscale,
                    )
                    .await?;
                    let planes = raw_band_bytes_to_f64_planes(
                        &raw_f32,
                        OutputFormat::RawF32,
                        n_bands,
                        pixels,
                    )?;
                    match params.format {
                        CoverageFormat::GeoTiff => {
                            let flat: Vec<f64> = planes.into_iter().flatten().collect();
                            let tif = crate::geotiff::write_geotiff_typed_f64(
                                &flat,
                                n_bands,
                                grid.out_w,
                                grid.out_h,
                                out_st,
                                grid.out_bbox,
                                grid.out_epsg.unwrap_or(0),
                                cov_return_mask,
                            );
                            Ok((
                                tif,
                                CoverageFormat::GeoTiff.content_type(),
                                Some((grid.out_bbox, grid.out_epsg, grid.is_crs84)),
                            ))
                        }
                        CoverageFormat::Npy => {
                            let flat: Vec<f64> = planes.into_iter().flatten().collect();
                            let npy = cogzilla_kernel::encode_npy_typed_f64(
                                &flat,
                                n_bands,
                                grid.out_h as usize,
                                grid.out_w as usize,
                                out_st,
                                None,
                                cov_return_mask,
                            );
                            Ok((
                                npy,
                                CoverageFormat::Npy.content_type(),
                                Some((grid.out_bbox, grid.out_epsg, grid.is_crs84)),
                            ))
                        }
                        CoverageFormat::CoverageJson => {
                            let body = build_coveragejson_bytes(
                                &uri,
                                &grid.out_crs,
                                grid.is_crs84,
                                grid.out_bbox,
                                grid.out_w,
                                grid.out_h,
                                &[],
                                &fields,
                                &planes,
                            )?;
                            Ok((
                                body,
                                CoverageFormat::CoverageJson.content_type(),
                                Some((grid.out_bbox, grid.out_epsg, grid.is_crs84)),
                            ))
                        }
                    }
                }
                _ => Err(EngineError::NotFound(format!(
                    "/cog/coverage/{}",
                    sub.join("/")
                ))),
            }
        }
        .await;

    match res {
        Ok((bytes, ct, geo_meta)) => {
            let mut resp = to_http_response(engine, Ok((bytes, ct)), if_none_match);
            if let Some((bbox, epsg, is_crs84)) = geo_meta {
                attach_geo_headers(&mut resp, bbox, epsg, is_crs84);
            }
            resp
        }
        Err(e) => error_to_http_response(&e),
    }
}

pub(super) async fn handle_stac_coverage(
    engine: &Arc<TileEngine>,
    stac_source: &StacSource,
    sub: &[&str],
    stac_prefix: &str,
    _host: &str,
    raw_query: &str,
    pq: &ParsedQuery,
    accept_hdr: Option<&str>,
    if_none_match: Option<&str>,
) -> Resp {
    let res: Result<(Bytes, &'static str, Option<([f64; 4], Option<u16>, bool)>), EngineError> =
        async {
            let params = CoveragesParams::parse(raw_query, accept_hdr)?;
            let item = stac_source.clone().load(engine).await?;
            // If `?properties=` is passed and `?assets=` wasn't passed, let `?properties=` select STAC assets when names match item assets.
            let mut pq_eff = pq.clone();
            if pq_eff.assets.is_empty() && !params.properties.is_empty() {
                let matching_assets: Vec<String> = params
                    .properties
                    .iter()
                    .filter(|p| item.assets.contains_key(*p))
                    .cloned()
                    .collect();
                if matching_assets.len() == params.properties.len() {
                    pq_eff.assets = matching_assets;
                }
            }
            let (names, resolved, rewritten_expr) = resolve_stac_poly(
                engine,
                &item,
                &pq_eff,
                pq_eff.expr_raw.as_deref(),
                pq_eff.nodata,
                true,
            )
            .await?;

            // If both `?assets=` and `?properties=` were passed, filter matching assets when they match asset names.
            let (names, resolved) = if !params.properties.is_empty() && !pq.assets.is_empty() {
                let assets = resolved.as_polymorphic();
                if params.properties.iter().all(|p| names.contains(p)) {
                    let mut kept_names = Vec::new();
                    let mut kept_assets = Vec::new();
                    for prop in &params.properties {
                        if let Some(pos) = names.iter().position(|n| n == prop) {
                            kept_names.push(names[pos].clone());
                            kept_assets.push(assets[pos].clone());
                        } else {
                            return Err(EngineError::BadRequest(format!(
                                "unknown coverage property '{prop}'"
                            )));
                        }
                    }
                    let all_cogs = kept_assets
                        .iter()
                        .all(|a| matches!(a, StacRasterAsset::Cog(_)));
                    let r = if all_cogs {
                        crate::stac::ResolvedAssets::AllCog(
                            kept_assets.iter().filter_map(|a| a.as_cog().cloned()).collect(),
                        )
                    } else {
                        crate::stac::ResolvedAssets::Mixed(kept_assets)
                    };
                    (kept_names, r)
                } else {
                    (names, resolved)
                }
            } else {
                (names, resolved)
            };

            let poly_assets = resolved.as_polymorphic();
            let all_cogs: Option<Vec<Arc<cogzilla_io::OpenedCog>>> = poly_assets
                .iter()
                .all(|a| matches!(a, StacRasterAsset::Cog(_)))
                .then(|| {
                    poly_assets
                        .iter()
                        .filter_map(|a| a.as_cog().cloned())
                        .collect()
                });

            let mut slot_bands = None;
            let mut pq_render = pq_eff.clone();
            let (bands, fields, out_st, grid_asset_idx) = if let Some(ref cogs) = all_cogs {
                let expanded = if pq_render.expr_raw.is_some() || !pq_render.asset_exprs.is_empty()
                {
                    let (c, sb) = expand_stac_asset_bidx(
                        &mut pq_render,
                        &names,
                        cogs.clone(),
                        rewritten_expr.clone(),
                        stac_prefix == "stac",
                    )?;
                    slot_bands = sb;
                    c
                } else {
                    if let Some(ref rw) = rewritten_expr {
                        pq_render.expr_raw = Some(rw.clone());
                    }
                    cogs.clone()
                };
                if pq_render.expr_raw.is_none()
                    && pq_render.algorithm.is_none()
                    && pq_render.asset_exprs.is_empty()
                {
                    let (b, mut flds, st) = if expanded.len() == 1 {
                        let db = data_band_count(expanded[0].index.full_res());
                        let (sel, f) = resolve_cog_property_bands(
                            &expanded[0],
                            db,
                            &pq_render.bidx,
                            &params.properties,
                        )?;
                        (BandRequest::MultiBand { bands_1based: sel }, f, st_with_unscale(widest_sample_type(&expanded), pq_render.unscale))
                    } else {
                        let db = expanded.len() as u16;
                        let sel: Vec<u16> = if pq_render.bidx.is_empty() {
                            (1..=db).collect()
                        } else {
                            pq_render.bidx.clone()
                        };
                        let st = st_with_unscale(widest_sample_type(&expanded), pq_render.unscale);
                        let f: Vec<CoverageFieldDesc> = sel
                            .iter()
                            .enumerate()
                            .map(|(idx, _)| CoverageFieldDesc {
                                name: names.get(idx).cloned().unwrap_or_else(|| format!("b{}", idx + 1)),
                                description: names.get(idx).cloned().unwrap_or_else(|| format!("Band {}", idx + 1)),
                                sample_type: st,
                                nodata: expanded.get(idx).and_then(|c| c.index.nodata_f64.or_else(|| c.index.nodata.map(f64::from))),
                                uom: None,
                            })
                            .collect();
                        (BandRequest::MultiBand { bands_1based: sel }, f, st)
                    };
                    for f in &mut flds {
                        f.sample_type = st;
                    }
                    let g = target_grid_asset(&poly_assets, &b);
                    let idx = poly_assets
                        .iter()
                        .position(|a| std::ptr::eq(a, g))
                        .unwrap_or(0);
                    (b, flds, st, idx)
                } else {
                    let db = if expanded.len() > 1 {
                        expanded.len() as u16
                    } else {
                        data_band_count(expanded[0].index.full_res())
                    };
                    let st = widest_sample_type(&expanded);
                    let mut b = build_resolved_band_request_for_assets(
                        engine,
                        &mut pq_render,
                        &poly_assets,
                        slot_bands.as_deref(),
                        db,
                        st,
                        OutputFormat::RawF32,
                        "application/x-binary",
                    )
                    .await?;
                    if pq_render.unscale {
                        apply_unscale_cogs(&mut b, &expanded, slot_bands.as_deref());
                    }
                    let out_st = if pq_render.expr_raw.is_some() || pq_render.unscale {
                        SampleType::Float32
                    } else {
                        st
                    };
                    let nb = b.output_bands().max(1);
                    let f = (0..nb)
                        .map(|i| CoverageFieldDesc {
                            name: names.get(i).cloned().unwrap_or_else(|| format!("b{}", i + 1)),
                            description: format!("b{}", i + 1),
                            sample_type: out_st,
                            nodata: pq_render.nodata.map(f64::from),
                            uom: None,
                        })
                        .collect();
                    (b, f, out_st, 0)
                }
            } else {
                let db = poly_assets.len() as u16;
                let st = poly_assets
                    .iter()
                    .map(|a| a.sample_type())
                    .max_by_key(|t| t.bytes_per_sample())
                    .unwrap_or(SampleType::Float32);
                let out_st = st_with_unscale(st, pq_render.unscale);
                let sel: Vec<u16> = (1..=db).collect();
                let b = if let Some(ref rw) = rewritten_expr {
                    pq_render.expr_raw = Some(rw.clone());
                    build_resolved_band_request_for_assets(
                        engine,
                        &mut pq_render,
                        &poly_assets,
                        None,
                        db,
                        st,
                        OutputFormat::RawF32,
                        "application/x-binary",
                    )
                    .await?
                } else {
                    BandRequest::MultiBand { bands_1based: sel }
                };
                let nb = b.output_bands().max(1);
                let f = (0..nb)
                    .map(|i| CoverageFieldDesc {
                        name: names.get(i).cloned().unwrap_or_else(|| format!("b{}", i + 1)),
                        description: names.get(i).cloned().unwrap_or_else(|| format!("Band {}", i + 1)),
                        sample_type: out_st,
                        nodata: pq_render.nodata.map(f64::from),
                        uom: None,
                    })
                    .collect();
                (b, f, out_st, 0)
            };

            let grid_asset = &poly_assets[grid_asset_idx.min(poly_assets.len() - 1)];
            let (nat_crs, _af, nat_w, nat_h, _wgs84, _ov, nat_epsg, nat_bounds_opt) =
                asset_crs_and_bounds(engine, grid_asset)?;
            let nat_bbox = nat_bounds_opt.unwrap_or_else(|| {
                poly_assets[0].wgs84_bounds(engine).unwrap_or([-180.0, -90.0, 180.0, 90.0])
            });
            let grid = resolve_coverage_spatial_grid(
                &nat_crs,
                nat_epsg,
                nat_bbox,
                nat_w,
                nat_h,
                &params,
            )?;
            let uri = coverage_crs_uri(grid.out_epsg, grid.is_crs84);

            match sub {
                ["domainset"] => {
                    let doc = build_domainset_json(
                        &uri,
                        &grid.out_crs,
                        grid.is_crs84,
                        grid.out_bbox,
                        grid.out_w,
                        grid.out_h,
                        &[],
                    );
                    Ok((Bytes::from(doc.to_string()), "application/json", None))
                }
                ["rangetype"] => {
                    let doc = build_rangetype_json(&fields);
                    Ok((Bytes::from(doc.to_string()), "application/json", None))
                }
                ["schema"] => {
                    let doc = build_schema_json("STAC Coverage Schema", &fields);
                    Ok((Bytes::from(doc.to_string()), "application/json", None))
                }
                [] => {
                    let resample = primary_resample(
                        engine,
                        &pq_render,
                        grid_asset,
                        grid.out_epsg.unwrap_or(0),
                    );
                    let custom_lut = resolve_custom_lut_opt(
                        &pq_render,
                        all_cogs.as_ref().and_then(|c| c.first()).map(Arc::as_ref),
                        &bands,
                    )?;
                    let cf = pq_render.parse_color_formula()?;
                    let n_bands = fields.len().max(1);
                    let pixels = (grid.out_w as usize) * (grid.out_h as usize);
                    let cov_return_mask = params.explicit_return_mask && pq_render.return_mask;
                    let raw = render_stac_raster_bbox_opt(
                        engine,
                        &poly_assets,
                        slot_bands.as_deref(),
                        grid.out_bbox,
                        &grid.out_crs,
                        false,
                        grid.out_w,
                        grid.out_h,
                        None,
                        &bands,
                        resample,
                        OutputFormat::RawF32,
                        pq_render.nodata,
                        custom_lut.as_ref(),
                        cf.as_ref(),
                        cov_return_mask,
                        pq_render.unscale,
                    )
                    .await?;
                    let planes = raw_band_bytes_to_f64_planes(
                        &raw,
                        OutputFormat::RawF32,
                        n_bands,
                        pixels,
                    )?;
                    match params.format {
                        CoverageFormat::GeoTiff => {
                            let flat: Vec<f64> = planes.into_iter().flatten().collect();
                            let tif = crate::geotiff::write_geotiff_typed_f64(
                                &flat,
                                n_bands,
                                grid.out_w,
                                grid.out_h,
                                out_st,
                                grid.out_bbox,
                                grid.out_epsg.unwrap_or(0),
                                cov_return_mask,
                            );
                            Ok((
                                tif,
                                CoverageFormat::GeoTiff.content_type(),
                                Some((grid.out_bbox, grid.out_epsg, grid.is_crs84)),
                            ))
                        }
                        CoverageFormat::Npy => {
                            let flat_f32: Vec<f32> = planes
                                .into_iter()
                                .flatten()
                                .map(|v| v as f32)
                                .collect();
                            let npy = cogzilla_kernel::encode_npy_typed(
                                &flat_f32,
                                n_bands,
                                grid.out_h as usize,
                                grid.out_w as usize,
                                out_st,
                                None,
                                cov_return_mask,
                            );
                            Ok((
                                npy,
                                CoverageFormat::Npy.content_type(),
                                Some((grid.out_bbox, grid.out_epsg, grid.is_crs84)),
                            ))
                        }
                        CoverageFormat::CoverageJson => {
                            let body = build_coveragejson_bytes(
                                &uri,
                                &grid.out_crs,
                                grid.is_crs84,
                                grid.out_bbox,
                                grid.out_w,
                                grid.out_h,
                                &[],
                                &fields,
                                &planes,
                            )?;
                            Ok((
                                body,
                                CoverageFormat::CoverageJson.content_type(),
                                Some((grid.out_bbox, grid.out_epsg, grid.is_crs84)),
                            ))
                        }
                    }
                }
                _ => Err(EngineError::NotFound(format!(
                    "/{stac_prefix}/coverage/{}",
                    sub.join("/")
                ))),
            }
        }
        .await;

    match res {
        Ok((bytes, ct, geo_meta)) => {
            let mut resp = to_http_response(engine, Ok((bytes, ct)), if_none_match);
            if let Some((bbox, epsg, is_crs84)) = geo_meta {
                attach_geo_headers(&mut resp, bbox, epsg, is_crs84);
            }
            resp
        }
        Err(e) => error_to_http_response(&e),
    }
}

fn st_with_unscale(st: SampleType, unscale: bool) -> SampleType {
    if unscale {
        SampleType::Float32
    } else {
        st
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_coverages_subsets_quotes_iso_and_scale() {
        let q = "subset=Lat(10:20),Lon(-30.5:-20.5)&subset=time(%222020-01-01T00:00:00Z%22:%222020-02-01T00:00:00Z%22)&properties=tas,pr&scale-factor=2";
        let p = CoveragesParams::parse(q, None).expect("parse ok");
        assert!(p.subsets.used_lat_lon);
        assert_eq!(p.subsets.x, Some((-30.5, -20.5)));
        assert_eq!(p.subsets.y, Some((10.0, 20.0)));
        assert_eq!(
            p.subsets.extra,
            vec![(
                "time".to_string(),
                SubsetRange::Interval(
                    Some("2020-01-01T00:00:00Z".into()),
                    Some("2020-02-01T00:00:00Z".into()),
                )
            )]
        );
        assert_eq!(p.properties, vec!["tas", "pr"]);
        assert_eq!(p.scale_factor, Some(2.0));
        assert_eq!(p.format, CoverageFormat::GeoTiff);

        // Single ISO timestamp without quotes must remain Point
        let q_pt = "subset=time(2020-01-15T12:00:00Z)&f=covjson";
        let p_pt = CoveragesParams::parse(q_pt, None).expect("point ok");
        assert_eq!(p_pt.format, CoverageFormat::CoverageJson);
        assert_eq!(
            p_pt.subsets.extra,
            vec![("time".to_string(), SubsetRange::Point("2020-01-15T12:00:00Z".into()))]
        );
    }

    #[test]
    fn coverage_spatial_grid_applies_subset_crs_and_scaling() {
        let p = CoveragesParams::parse("subset=Lon(10:11),Lat(20:21)&scale-factor=2", None).unwrap();
        let g = resolve_coverage_spatial_grid(
            &CrsModel::Geographic,
            Some(4326),
            [10.0, 20.0, 12.0, 22.0],
            100,
            100,
            &p,
        )
        .unwrap();
        assert_eq!(g.out_bbox, [10.0, 20.0, 11.0, 21.0]);
        assert_eq!((g.out_w, g.out_h), (25, 25));

        let p_sz = CoveragesParams::parse("scale-size=X(40)", None).unwrap();
        let g_sz = resolve_coverage_spatial_grid(
            &CrsModel::Geographic,
            Some(4326),
            [10.0, 20.0, 12.0, 21.0],
            100,
            50,
            &p_sz,
        )
        .unwrap();
        assert_eq!((g_sz.out_w, g_sz.out_h), (40, 20));
    }

    #[test]
    fn coveragejson_serializes_3d_grid_and_nulls() {
        let fields = vec![CoverageFieldDesc {
            name: "tas".into(),
            description: "Air Temperature".into(),
            sample_type: SampleType::Float32,
            nodata: None,
            uom: Some("K".into()),
        }];
        let extra = vec![CoverageJsonExtraAxis {
            key: "t".into(),
            is_time: true,
            is_elevation: false,
            uom: Some("ISO8601".into()),
            values: vec![json!("2020-01-01T00:00:00"), json!("2020-01-02T00:00:00")],
        }];
        let vals = vec![vec![1.0, f64::NAN, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]];
        let bytes = build_coveragejson_bytes(
            "http://www.opengis.net/def/crs/OGC/1.3/CRS84",
            &CrsModel::Geographic,
            true,
            [10.0, 20.0, 12.0, 22.0],
            2,
            2,
            &extra,
            &fields,
            &vals,
        )
        .unwrap();
        let doc: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(doc["type"], "Coverage");
        assert_eq!(doc["domain"]["domainType"], "Grid");
        assert_eq!(doc["ranges"]["tas"]["shape"], json!([2, 2, 2]));
        assert_eq!(doc["ranges"]["tas"]["axisNames"], json!(["t", "y", "x"]));
        assert_eq!(doc["ranges"]["tas"]["values"][1], Value::Null);
    }
}
