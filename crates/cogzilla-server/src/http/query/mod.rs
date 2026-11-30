//! Shared query-string parser and request-parameter primitives for all HTTP route families
//! (`/cog`, `/stac`, `/mosaicjson`, `/searches`, and `/zarr`).
//!
//! Having one parser and one set of primitive decoders (`parse_bool`, `parse_resample_mode`,
//! `parse_histogram_bins_spec`, `parse_histogram_range_spec`, `parse_nodata_value`,
//! `looks_like_rfc3339_datetime`) prevents parameter drift between route stacks.

use cogzilla_kernel::{ColorFormula, ColormapName, ResampleMode};

use crate::engine::EngineError;
use cogzilla_catalog::pixel_selection::Selection;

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


mod parse;
mod parse_ext;
mod types;

pub(crate) use self::types::{AssetEntry, ParsedQuery, RescaleSpec};
pub(super) use self::types::{
    HistogramBinsSpec, parse_bool_encoded, parse_histogram_bins_spec,
    parse_histogram_range_spec, parse_nodata_value, parse_resample_mode,
    validate_stac_datetime_range,
};
#[cfg(any(feature = "pgstac", test))]
pub(super) use self::types::{
    looks_like_rfc3339_datetime, parse_bool, parse_histogram_range_strict,
};
#[cfg(feature = "pgstac")]
pub(super) use self::types::parse_resample_mode_strict;
pub(super) use self::parse::parse_query;
use self::parse_ext::parse_extended_param;

#[cfg(test)]
mod tests;
