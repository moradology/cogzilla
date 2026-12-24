//! Shared query-string parser and request-parameter primitives for all HTTP route families
//! (`/cog`, `/stac`, `/mosaicjson`, `/searches`, and `/zarr`).

#[cfg(test)]
use cogzilla_tiler::ColormapName;
use cogzilla_tiler::ResampleMode;

use super::parse_coord_crs_with_epsg;
use crate::http::parsing::{parse_u8_like, percent_decode};

pub(super) type RequestParams = ParsedQuery;

/// Push a Zarr `sel` selector string, splitting comma-separated `dim1=val1,dim2=val2` pairs
/// when every comma-separated component contains `=` while preserving single-dim selectors.
fn push_sel_spec(out: &mut Vec<String>, spec: &str) {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return;
    }
    if trimmed.contains(',') && trimmed.split(',').all(|part| part.contains('=')) {
        out.extend(
            trimmed
                .split(',')
                .map(str::trim)
                .filter(|p| !p.is_empty())
                .map(str::to_string),
        );
    } else {
        out.push(trimmed.to_string());
    }
}

fn decode_non_empty(v: &str) -> Option<String> {
    let dec = percent_decode(v);
    let trimmed = dec.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

fn parse_zarr_epsg(v: &str) -> Option<u16> {
    let dec = percent_decode(v);
    if let Ok((_, epsg)) = parse_coord_crs_with_epsg(&dec) {
        return u16::try_from(epsg).ok();
    }
    let trimmed = dec.trim();
    let digits = trimmed
        .strip_prefix("EPSG:")
        .or_else(|| trimmed.strip_prefix("epsg:"))
        .unwrap_or(trimmed);
    digits.trim().parse::<u16>().ok()
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct ZarrParams {
    pub(super) variable: Option<String>,
    /// `variables=`: `(U, V)` names for vector-field algorithms, repeated or comma-separated.
    pub(super) variables: Vec<String>,
    pub(super) group: Option<String>,
    pub(super) snapshot: Option<String>,
    pub(super) branch: Option<String>,
    pub(super) tag: Option<String>,
    pub(super) profile_pairs: Vec<(String, String)>,
    pub(super) decode_times: bool,
    pub(super) show_times: bool,
    pub(super) temporal_op: Option<String>,
    pub(super) trend_unit: Option<String>,
    pub(super) threshold_explicit: Option<f64>,
    pub(super) bidx: Vec<u64>,
    /// `resampling=` (or `resample=`): reads in the source's own CRS.
    pub(super) resample: ResampleMode,
    /// `reproject=`: warps into another CRS.
    pub(super) reproject: ResampleMode,
    pub(super) coord_crs_raw_epsg: Option<u16>,
    pub(super) dst_crs_raw_epsg: Option<u16>,
}

impl Default for ZarrParams {
    fn default() -> Self {
        Self {
            variable: None,
            variables: Vec::new(),
            group: None,
            snapshot: None,
            branch: None,
            tag: None,
            profile_pairs: Vec::new(),
            decode_times: true,
            show_times: false,
            temporal_op: None,
            trend_unit: None,
            threshold_explicit: None,
            bidx: Vec::new(),
            resample: ResampleMode::Nearest,
            reproject: ResampleMode::Nearest,
            coord_crs_raw_epsg: None,
            dst_crs_raw_epsg: None,
        }
    }
}

pub(super) fn apply_zarr_param(zp: &mut ZarrParams, k: &str, v: &str) {
    match k {
        "samples" | "step_m" | "mode" => zp.profile_pairs.push((k.to_owned(), v.to_owned())),
        "variable" => zp.variable = Some(percent_decode(v)),
        "variables" => zp.variables.extend(
            percent_decode(v)
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned),
        ),
        "group" => zp.group = Some(percent_decode(v)),
        "snapshot" => zp.snapshot = Some(percent_decode(v)),
        "branch" => zp.branch = Some(percent_decode(v)),
        "tag" => zp.tag = Some(percent_decode(v)),
        "temporal_op" => {
            if let Some(s) = decode_non_empty(v) {
                zp.temporal_op = Some(s);
            }
        }
        "trend_unit" => {
            if let Some(s) = decode_non_empty(v) {
                zp.trend_unit = Some(s);
            }
        }
        "threshold" => {
            zp.threshold_explicit = percent_decode(v)
                .trim()
                .parse::<f64>()
                .ok()
                .filter(|t| t.is_finite());
        }
        "resample" | "resampling" | "reproject" => {
            if let Some(m) = parse_resample_mode(&percent_decode(v).trim().to_ascii_lowercase()) {
                if k == "reproject" {
                    zp.reproject = m;
                } else {
                    zp.resample = m;
                }
            }
        }
        "coord_crs" => {
            if let Some(c) = parse_zarr_epsg(v) {
                zp.coord_crs_raw_epsg = Some(c);
            }
        }
        "dst_crs" => {
            if let Some(c) = parse_zarr_epsg(v) {
                zp.dst_crs_raw_epsg = Some(c);
            }
        }
        _ => {}
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct PmTilesParams {
    pub(super) terrain_encoding: Option<Result<cogzilla_tiler::pmtiles::TerrainEncoding, String>>,
    pub(super) z: Option<Result<u8, String>>,
}

pub(super) fn apply_pmtiles_param(pp: &mut PmTilesParams, k: &str, v: &str) {
    match k {
        "terrain_encoding" | "encoding" => {
            let dec = percent_decode(v);
            pp.terrain_encoding = Some(
                cogzilla_tiler::pmtiles::TerrainEncoding::parse(&dec).ok_or_else(|| {
                    format!("unsupported {k} '{dec}' (expected 'terrarium' or 'terrainrgb')")
                }),
            );
        }
        "z" => {
            let dec = percent_decode(v);
            pp.z = Some(
                parse_u8_like(&dec).ok_or_else(|| format!("invalid zoom parameter z='{dec}'")),
            );
        }
        _ => {}
    }
}

#[derive(Clone)]
pub(super) enum FamilyParams {
    Cog,
    Stac,
    MosaicJson,
    Searches,
    Zarr(Box<ZarrParams>),
    PmTiles(Box<PmTilesParams>),
}

#[derive(Clone)]
pub(super) struct FamilyRequestParams {
    pub(super) common: RequestParams,
    pub(super) family: FamilyParams,
    pub(super) dialect: QueryDialect,
    #[cfg(feature = "pgstac")]
    pub(super) pairs: Vec<(String, String)>,
    #[cfg(feature = "pgstac")]
    pub(super) normalized_query: Option<String>,
}

fn parse_simple_family(
    raw_query: &str,
    mut family: FamilyParams,
    vector_tile: bool,
) -> FamilyRequestParams {
    let common = parse::parse_query_with_opts(
        (!raw_query.is_empty()).then_some(raw_query),
        parse::ParseOpts {
            vector_tile,
            zarr: match &mut family {
                FamilyParams::Zarr(zp) => Some(zp),
                _ => None,
            },
            ..Default::default()
        },
    );
    FamilyRequestParams {
        common,
        family,
        dialect: QueryDialect::StandardCogzilla,
        #[cfg(feature = "pgstac")]
        pairs: Vec::new(),
        #[cfg(feature = "pgstac")]
        normalized_query: None,
    }
}

#[cfg(any(feature = "pgstac", test))]
pub(super) fn parse_searches_request(raw_query: &str) -> FamilyRequestParams {
    parse_searches_request_with_norm(raw_query, false)
}

fn parse_searches_request_with_norm(
    raw_query: &str,
    normalize_numbers: bool,
) -> FamilyRequestParams {
    #[cfg(feature = "pgstac")]
    {
        let mut pairs = Vec::new();
        let mut normalized_query = None;
        let common = parse::parse_query_with_opts(
            (!raw_query.is_empty()).then_some(raw_query),
            parse::ParseOpts {
                dialect: QueryDialect::StrictTiTilerPgStac,
                pairs_out: Some(&mut pairs),
                normalize_numbers,
                normalized_query_out: Some(&mut normalized_query),
                ..parse::ParseOpts::default()
            },
        );
        FamilyRequestParams {
            common,
            family: FamilyParams::Searches,
            dialect: QueryDialect::StrictTiTilerPgStac,
            pairs,
            normalized_query,
        }
    }
    #[cfg(not(feature = "pgstac"))]
    {
        let _ = normalize_numbers;
        parse_simple_family(raw_query, FamilyParams::Searches, false)
    }
}

pub(super) fn parse_family_request(
    path: &str,
    segs: &[&str],
    raw_query: &str,
) -> FamilyRequestParams {
    if segs == ["cog", "wms"] {
        // WMS owns protocol validation and the corresponding XML exceptions.
        return parse_simple_family(
            &crate::api::wms::wms_dataset_query(raw_query),
            FamilyParams::Cog,
            false,
        );
    }
    // WMTS has a fixed footprint. An explicit zero is equivalent to omitting
    // buffer, even though raster tile URLs require a positive buffer value.
    let unbuffered;
    let raw_query = if segs.last() == Some(&"WMTSCapabilities.xml") {
        unbuffered = raw_query
            .split('&')
            .filter(|pair| {
                !pair.split_once('=').is_some_and(|(k, v)| {
                    crate::api::parsing::query_key(k) == "buffer"
                        && percent_decode(v).parse::<f64>() == Ok(0.0)
                })
            })
            .collect::<Vec<_>>()
            .join("&");
        &unbuffered
    } else {
        raw_query
    };
    // Explicit zero disables the default MVT clip buffer. Use the renderer's
    // extension parser so aliases such as .pbf follow the same rules across
    // direct routes and registered `/tiles/{dataset}` / `/datasets/{name}/tiles` aliases.
    let vector_tile = match segs {
        ["cog" | "stac" | "zarr", "tiles", z, x, y]
        | ["cog" | "stac" | "zarr", "tiles", _, z, x, y]
        | ["tiles", _, z, x, y]
        | ["datasets", _, "tiles", z, x, y]
        | ["datasets", _, "tiles", _, z, x, y] => super::parsing::parse_tile_path(z, x, y)
            .and_then(|(_, _, _, _, ext)| ext)
            .and_then(cogzilla_tiler::vector::VectorTileFormat::from_ext)
            .is_some(),
        _ => false,
    };
    match segs.first().copied() {
        Some("stac") => parse_simple_family(raw_query, FamilyParams::Stac, vector_tile),
        Some("mosaicjson" | "mosaic") => {
            parse_simple_family(raw_query, FamilyParams::MosaicJson, vector_tile)
        }
        Some("searches" | "collections") => {
            let normalize_numbers =
                path.starts_with("/searches/") || path.starts_with("/collections/");
            parse_searches_request_with_norm(raw_query, normalize_numbers)
        }
        Some("zarr") => parse_simple_family(
            raw_query,
            FamilyParams::Zarr(Default::default()),
            vector_tile,
        ),
        Some("pmtiles") => parse_pmtiles_request(raw_query),
        _ => parse_simple_family(raw_query, FamilyParams::Cog, vector_tile),
    }
}

pub(super) fn parse_pmtiles_request(raw_query: &str) -> FamilyRequestParams {
    let mut pp = PmTilesParams::default();
    let common = parse::parse_query_with_opts(
        (!raw_query.is_empty()).then_some(raw_query),
        parse::ParseOpts {
            pmtiles: Some(&mut pp),
            ..parse::ParseOpts::default()
        },
    );
    FamilyRequestParams {
        common,
        family: FamilyParams::PmTiles(Box::new(pp)),
        dialect: QueryDialect::StandardCogzilla,
        #[cfg(feature = "pgstac")]
        pairs: Vec::new(),
        #[cfg(feature = "pgstac")]
        normalized_query: None,
    }
}

#[cfg(test)]
pub(super) fn parse_zarr_request(raw_query: &str) -> FamilyRequestParams {
    parse_simple_family(raw_query, FamilyParams::Zarr(Default::default()), false)
}

/// FastAPI-compatible 422 response for syntactically invalid `algorithm_params` JSON.
pub(in crate::http) fn invalid_algorithm_params_422(input: &str) -> super::Resp {
    super::responses::fastapi_detail_resp(
        "value_error",
        &["query", "algorithm_params"],
        "Value error, invalid JSON content",
        Some(input.into()),
        None,
    )
}

mod dialect;
mod parse;
mod parse_ext;
pub(crate) mod spec;
mod types;

pub(crate) use self::dialect::QueryDialect;
#[cfg(feature = "pgstac")]
pub(super) use self::dialect::{StrictRenderScope, strict_render_error};
pub(super) use self::parse::parse_query;
pub(crate) use self::types::{AssetEntry, ParsedQuery, RescaleSpec};
pub(super) use self::types::{HistogramBinsSpec, parse_bool_encoded, parse_resample_mode};
#[cfg(any(feature = "pgstac", test))]
pub(crate) use self::types::{QueryErrorKind, QueryParseError};
#[cfg(any(feature = "pgstac", test))]
pub(super) use self::types::{
    looks_like_rfc3339_datetime, parse_bool, parse_histogram_bins_spec,
    parse_histogram_range_strict,
};

#[cfg(test)]
mod tests;
