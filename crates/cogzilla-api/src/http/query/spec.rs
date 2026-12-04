//! Shared compile-time declarations for HTTP render query parameters (`rescale`, `resampling`,
//! `return_mask`) consumed by both runtime query parsing/validation and OpenAPI schema emission.

use cogzilla_tiler::deps::kernel::ResampleMode;
use serde_json::{Map, Value, json};

use crate::http::parsing::percent_decode;
use crate::http::query::types::{RescaleSpec, parse_bool_encoded};

/// Default resampling method when `resampling` / `resample` is omitted.
pub(crate) const DEFAULT_RESAMPLE: ResampleMode = ResampleMode::Nearest;

/// Default validity-mask inclusion when `return_mask` is omitted.
pub(crate) const DEFAULT_RETURN_MASK: bool = true;

macro_rules! define_resample_modes {
    ($( ($token:literal, $variant:ident, $pg_read:expr) ),* $(,)?) => {
        /// Authoritative resampling spellings: `(token, mode, allowed_in_pgstac_read)`.
        ///
        /// Single source of truth for both runtime `parse_exact` matching and OpenAPI `enum`
        /// emission (16 spellings covering all 15 [`ResampleMode`] variants; 9 allowed on pgSTAC).
        pub(crate) const RESAMPLE_MODES: &[(&str, ResampleMode, bool)] = &[
            $( ($token, ResampleMode::$variant, $pg_read), )*
        ];

        impl ResampleModeSet {
            /// Match a normalized (lowercase) resampling token against this dialect's allowlist.
            #[inline]
            pub(crate) fn parse_exact(self, token: &str) -> Option<ResampleMode> {
                let (mode, _pg_read) = match token {
                    $( $token => (ResampleMode::$variant, $pg_read), )*
                    _ => return None,
                };
                match self {
                    Self::Raster => Some(mode),
                    Self::Point => matches!(
                        mode,
                        ResampleMode::Nearest | ResampleMode::Bilinear | ResampleMode::Cubic
                    )
                    .then_some(mode),
                    #[cfg(feature = "pgstac")]
                    Self::PgRead => _pg_read.then_some(mode),
                }
            }
        }
    };
}

define_resample_modes! {
    ("nearest", Nearest, true),
    ("bilinear", Bilinear, true),
    ("cubic", Cubic, true),
    ("cubic_spline", CubicSpline, true),
    ("cubicspline", CubicSpline, false),
    ("lanczos", Lanczos, true),
    ("average", Average, true),
    ("mode", Mode, true),
    ("gauss", Gauss, true),
    ("rms", Rms, true),
    ("min", Min, false),
    ("max", Max, false),
    ("med", Med, false),
    ("q1", Q1, false),
    ("q3", Q3, false),
    ("sum", Sum, false),
}

/// Pilot render parameters backed by a single declaration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RenderParam {
    Rescale,
    Resampling,
    ReturnMask,
}

/// Route dialect governing accepted wire forms and emitted OpenAPI schemas.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ParamDialect {
    /// Standard raster routes (`/cog`, `/stac`, `/zarr`, `/mosaicjson`, `/pmtiles`).
    Raster,
    /// Point/profile/timeseries sampling routes (nearest, bilinear, cubic).
    Point,
    /// Ordinary pgSTAC mosaic tile / part / statistics routes (`check_mosaic_query`).
    #[cfg(feature = "pgstac")]
    PgMosaicTile,
    /// Strict pgSTAC render-query prevalidation routes (TileJSON, WMTS, map, bitemporal).
    #[cfg(feature = "pgstac")]
    PgRenderCheck,
}

/// Accepted `rescale` wire syntax for a dialect.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RangeSyntax {
    /// Numeric `min,max`, semicolon-separated groups, optional `[...]`, `auto`, and `p<lo>,p<hi>`.
    RasterGroups,
    /// Same group parser as [`Self::RasterGroups`], with percentile/`auto` rejected by mosaic validation.
    #[cfg(feature = "pgstac")]
    MosaicNumericGroups,
    /// Strict pgSTAC validator: comma-separated `py_number` pair, JSON `[lo,hi]`, or JSON `[[lo,hi],...]`.
    #[cfg(feature = "pgstac")]
    PgNumericOrJson,
}

/// Accepted `resampling` mode vocabulary for a dialect.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ResampleModeSet {
    /// All 16 spellings (case-insensitive after trimming on raster routes).
    Raster,
    /// Point/profile/timeseries interpolation modes (`nearest`, `bilinear`, `cubic`).
    Point,
    /// Strict lowercase pgSTAC read allowlist (9 spellings).
    #[cfg(feature = "pgstac")]
    PgRead,
}

/// Typed validation and serialization rule for a [`RenderParam`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ParamRule {
    Ranges(RangeSyntax),
    Method {
        allowed: ResampleModeSet,
        default: ResampleMode,
    },
    Flag {
        default: bool,
    },
}

/// Compile-time parameter specification shared by runtime parsers and OpenAPI generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ParamSpec {
    pub(crate) name: &'static str,
    pub(crate) alias: Option<&'static str>,
    pub(crate) rule: ParamRule,
}

impl ResampleModeSet {
    fn enum_values(self) -> Vec<Value> {
        RESAMPLE_MODES
            .iter()
            .filter(|(_, mode, _pg_read)| match self {
                Self::Raster => true,
                Self::Point => matches!(
                    mode,
                    ResampleMode::Nearest | ResampleMode::Bilinear | ResampleMode::Cubic
                ),
                #[cfg(feature = "pgstac")]
                Self::PgRead => *_pg_read,
            })
            .map(|(name, _, _)| Value::String((*name).to_string()))
            .collect()
    }
}

impl RangeSyntax {
    /// Parse one raw (percent-encoded) `rescale` query occurrence under standard group rules,
    /// appending parsed [`RescaleSpec`] entries in encounter order.
    #[inline]
    pub(crate) fn parse_raster_groups(
        raw_encoded: &str,
        out: &mut Vec<RescaleSpec>,
        bad: &mut impl FnMut(&str),
    ) {
        let decoded = percent_decode(raw_encoded);
        for group in decoded.split(';') {
            let cleaned = group.trim().trim_matches(|c| c == '[' || c == ']').trim();
            if cleaned.eq_ignore_ascii_case("auto") {
                out.push(RescaleSpec::Percentile(2.0, 98.0));
                continue;
            }
            let Some((a, b)) = cleaned.split_once(',') else {
                bad("expected finite min,max, 'auto', or p<lo>,p<hi>");
                continue;
            };
            let (a, b) = (a.trim(), b.trim());
            if let (Some(pa), Some(pb)) = (a.strip_prefix(['p', 'P']), b.strip_prefix(['p', 'P'])) {
                match (pa.parse::<f32>(), pb.parse::<f32>()) {
                    (Ok(lo), Ok(hi))
                        if lo.is_finite()
                            && hi.is_finite()
                            && (0.0..=100.0).contains(&lo)
                            && (0.0..=100.0).contains(&hi) =>
                    {
                        out.push(RescaleSpec::Percentile(lo, hi));
                    }
                    _ => bad("percentile rescale p<lo>,p<hi> values must be in 0..=100"),
                }
            } else if a.starts_with(['p', 'P']) || b.starts_with(['p', 'P']) {
                bad("percentile rescale requires both bounds as p<lo>,p<hi>");
            } else {
                match (a.parse::<f32>(), b.parse::<f32>()) {
                    (Ok(mn), Ok(mx)) if mn.is_finite() && mx.is_finite() => {
                        out.push(RescaleSpec::Numeric(mn, mx));
                    }
                    _ => bad("expected finite min,max"),
                }
            }
        }
    }

    /// Validate one decoded `rescale` value under strict pgSTAC rules (`min,max` with Python
    /// number spelling, JSON `[lo,hi]`, or JSON `[[lo,hi],...]`).
    #[cfg(feature = "pgstac")]
    #[inline]
    pub(crate) fn is_valid_pg_rescale(decoded: &str) -> bool {
        let pair = |v: &Value| {
            v.as_array()
                .is_some_and(|a| a.len() == 2 && a.iter().all(Value::is_number))
        };
        if decoded.trim_start().starts_with('[') {
            serde_json::from_str::<Value>(decoded).is_ok_and(|v| {
                pair(&v) || v.as_array().is_some_and(|a| !a.is_empty() && a.iter().all(pair))
            })
        } else {
            let mut parts = decoded.split(',');
            matches!(
                (parts.next(), parts.next(), parts.next()),
                (Some(a), Some(b), None)
                    if crate::pgstac_http::query_params::py_number(a).is_some()
                        && crate::pgstac_http::query_params::py_number(b).is_some()
            )
        }
    }
}

impl RenderParam {
    /// Return the compile-time [`ParamSpec`] for this parameter in `dialect`.
    pub(crate) const fn spec(self, dialect: ParamDialect) -> ParamSpec {
        match (self, dialect) {
            (Self::Rescale, ParamDialect::Raster | ParamDialect::Point) => ParamSpec {
                name: "rescale",
                alias: None,
                rule: ParamRule::Ranges(RangeSyntax::RasterGroups),
            },
            #[cfg(feature = "pgstac")]
            (Self::Rescale, ParamDialect::PgMosaicTile) => ParamSpec {
                name: "rescale",
                alias: None,
                rule: ParamRule::Ranges(RangeSyntax::MosaicNumericGroups),
            },
            #[cfg(feature = "pgstac")]
            (Self::Rescale, ParamDialect::PgRenderCheck) => ParamSpec {
                name: "rescale",
                alias: None,
                rule: ParamRule::Ranges(RangeSyntax::PgNumericOrJson),
            },
            (Self::Resampling, ParamDialect::Raster) => ParamSpec {
                name: "resampling",
                alias: Some("resample"),
                rule: ParamRule::Method {
                    allowed: ResampleModeSet::Raster,
                    default: DEFAULT_RESAMPLE,
                },
            },
            (Self::Resampling, ParamDialect::Point) => ParamSpec {
                name: "resampling",
                alias: Some("resample"),
                rule: ParamRule::Method {
                    allowed: ResampleModeSet::Point,
                    default: DEFAULT_RESAMPLE,
                },
            },
            #[cfg(feature = "pgstac")]
            (Self::Resampling, ParamDialect::PgMosaicTile) => ParamSpec {
                name: "resampling",
                alias: Some("resample"),
                rule: ParamRule::Method {
                    allowed: ResampleModeSet::PgRead,
                    default: DEFAULT_RESAMPLE,
                },
            },
            #[cfg(feature = "pgstac")]
            (Self::Resampling, ParamDialect::PgRenderCheck) => ParamSpec {
                name: "resampling",
                alias: None,
                rule: ParamRule::Method {
                    allowed: ResampleModeSet::PgRead,
                    default: DEFAULT_RESAMPLE,
                },
            },
            (Self::ReturnMask, _) => ParamSpec {
                name: "return_mask",
                alias: None,
                rule: ParamRule::Flag {
                    default: DEFAULT_RETURN_MASK,
                },
            },
        }
    }

    /// Look up a pilot parameter by its canonical OpenAPI name.
    #[cfg(feature = "pgstac")]
    pub(crate) fn from_name(name: &str) -> Option<Self> {
        match name {
            "rescale" => Some(Self::Rescale),
            "resampling" => Some(Self::Resampling),
            "return_mask" => Some(Self::ReturnMask),
            _ => None,
        }
    }

    /// Parse a raw (percent-encoded) boolean query value for `return_mask` on raster routes.
    #[inline]
    pub(crate) fn parse_flag_encoded(raw: &str) -> Option<bool> {
        parse_bool_encoded(raw)
    }

    /// Emit the OpenAPI 3.x parameter object for this parameter in `dialect`.
    pub(crate) fn to_openapi_param(self, dialect: ParamDialect) -> Value {
        let spec = self.spec(dialect);
        match spec.rule {
            ParamRule::Ranges(syntax) => {
                let (description, examples) = match syntax {
                    RangeSyntax::RasterGroups => (
                        "Repeatable numeric min,max rescale range(s) (comma- or semicolon-separated, optional brackets), or overview-backed quantile stretch 'auto' / p<lo>,p<hi> (e.g. p2,p98) on /cog, /stac, and /zarr",
                        examples_map(&[
                            ("single_range", "Single numeric range", json!(["0,10"])),
                            ("repeated_ranges", "Repeated numeric ranges (one per RGB band)", json!(["0,10", "20,30", "40,50"])),
                            ("semicolon_groups", "Semicolon-separated groups with optional brackets", json!(["[0,10];20,30;40,50"])),
                            ("auto_stretch", "Automatic 2-98% overview percentile stretch (/cog, /stac, /zarr)", json!(["auto"])),
                            ("percentile_stretch", "Explicit percentile stretch (/cog, /stac, /zarr)", json!(["p2,p98"])),
                        ]),
                    ),
                    #[cfg(feature = "pgstac")]
                    RangeSyntax::MosaicNumericGroups => (
                        "Repeatable numeric min,max rescale range(s) (semicolon-separated groups also accepted on non-temporal mosaic tiles). Percentile stretches ('auto', p<lo>,p<hi>) are rejected.",
                        examples_map(&[
                            ("single_range", "Single numeric range", json!(["0,10"])),
                            ("repeated_ranges", "Repeated numeric ranges (one per band)", json!(["0,10", "20,30"])),
                            ("semicolon_groups", "Semicolon-separated numeric ranges", json!(["0,10;20,30"])),
                        ]),
                    ),
                    #[cfg(feature = "pgstac")]
                    RangeSyntax::PgNumericOrJson => (
                        "Repeatable numeric min,max rescale range(s), JSON numeric pair [min,max], or JSON list of pairs [[min,max],...] (Python underscore digits allowed in min,max). Percentile stretches ('auto', p<lo>,p<hi>) are rejected.",
                        examples_map(&[
                            ("single_range", "Single numeric range", json!(["0,10"])),
                            ("repeated_ranges", "Repeated numeric ranges (one per band)", json!(["0,10", "20,30"])),
                            ("python_number", "Python numeric underscore spelling", json!(["1_0,20"])),
                            ("json_pair", "JSON numeric pair", json!(["[0,10]"])),
                            ("json_pairs", "JSON list of numeric pairs", json!(["[[0,10],[20,30]]"])),
                        ]),
                    ),
                };
                json!({
                    "name": spec.name,
                    "in": "query",
                    "required": false,
                    "style": "form",
                    "explode": true,
                    "description": description,
                    "schema": {
                        "type": "array",
                        "items": { "type": "string" }
                    },
                    "examples": examples
                })
            }
            ParamRule::Method { allowed, default } => {
                let description = match (allowed, spec.alias) {
                    (ResampleModeSet::Raster, Some(alias)) => format!(
                        "Resampling method (case-insensitive; alias '{alias}' also accepted; default '{}')",
                        default.as_str()
                    ),
                    (ResampleModeSet::Raster, None) => format!(
                        "Resampling method (case-insensitive; default '{}')",
                        default.as_str()
                    ),
                    (ResampleModeSet::Point, _) => format!(
                        "Point interpolation method (case-insensitive; default '{}')",
                        default.as_str()
                    ),
                    #[cfg(feature = "pgstac")]
                    (ResampleModeSet::PgRead, Some(alias)) => format!(
                        "Resampling method (lowercase; alias '{alias}' accepted when '{0}' is omitted; default '{1}')",
                        spec.name,
                        default.as_str()
                    ),
                    #[cfg(feature = "pgstac")]
                    (ResampleModeSet::PgRead, None) => format!(
                        "Resampling method (lowercase; default '{}')",
                        default.as_str()
                    ),
                };
                json!({
                    "name": spec.name,
                    "in": "query",
                    "required": false,
                    "style": "form",
                    "explode": true,
                    "description": description,
                    "schema": {
                        "type": "string",
                        "default": default.as_str(),
                        "enum": allowed.enum_values()
                    },
                    "example": "bilinear"
                })
            }
            ParamRule::Flag { default } => {
                json!({
                    "name": spec.name,
                    "in": "query",
                    "required": false,
                    "style": "form",
                    "explode": true,
                    "description": format!(
                        "Include alpha/validity mask in output (default {default}; accepts true/false, 1/0, yes/no, on/off, t/f, y/n)"
                    ),
                    "schema": {
                        "type": "boolean",
                        "default": default
                    },
                    "example": false
                })
            }
        }
    }
}

fn examples_map(entries: &[(&str, &str, Value)]) -> Value {
    let mut map = Map::new();
    for (key, summary, value) in entries {
        map.insert(
            (*key).to_string(),
            json!({ "summary": summary, "value": value }),
        );
    }
    Value::Object(map)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http::query::{RescaleSpec, parse_query};

    #[test]
    fn raster_spec_parser_and_openapi_agree_on_all_three_pilot_params() {
        // Omission defaults match spec
        let empty = parse_query(None);
        assert!(empty.rescale.is_empty());
        assert_eq!(empty.resample, DEFAULT_RESAMPLE);
        assert_eq!(empty.return_mask, DEFAULT_RETURN_MASK);

        // OpenAPI emits matching defaults and full 16-spelling raster enum
        let rs_doc = RenderParam::Resampling.to_openapi_param(ParamDialect::Raster);
        assert_eq!(rs_doc["schema"]["default"], DEFAULT_RESAMPLE.as_str());
        let enum_vals = rs_doc["schema"]["enum"].as_array().unwrap();
        assert_eq!(enum_vals.len(), RESAMPLE_MODES.len());
        for tok in enum_vals {
            let s = tok.as_str().unwrap();
            let pq = parse_query(Some(&format!("resampling={s}")));
            assert!(pq.errors.is_empty(), "documented resampling '{s}' must parse cleanly");
        }

        // Alias `resample` works and encounter order is preserved
        let pq_alias = parse_query(Some("resample=bilinear&resampling=cubic"));
        assert_eq!(pq_alias.resample, ResampleMode::Cubic);
        let pq_alias_rev = parse_query(Some("resampling=cubic&resample=bilinear"));
        assert_eq!(pq_alias_rev.resample, ResampleMode::Bilinear);

        // Every rescale example in Raster OpenAPI parses cleanly without errors
        let rescale_doc = RenderParam::Rescale.to_openapi_param(ParamDialect::Raster);
        for (name, ex) in rescale_doc["examples"].as_object().unwrap() {
            let vals = ex["value"].as_array().unwrap();
            let qs: String = vals
                .iter()
                .map(|v| format!("rescale={}", v.as_str().unwrap()))
                .collect::<Vec<_>>()
                .join("&");
            let pq = parse_query(Some(&qs));
            assert!(
                pq.errors.is_empty() && !pq.rescale.is_empty(),
                "raster example '{name}' ({qs}) must parse cleanly: {:?}",
                pq.errors
            );
        }

        // Order preservation for repeated rescale
        let pq_rep = parse_query(Some("rescale=0,10&rescale=20,30"));
        assert_eq!(
            pq_rep.rescale,
            vec![RescaleSpec::Numeric(0.0, 10.0), RescaleSpec::Numeric(20.0, 30.0)]
        );

        // Bad-then-good rescale records error while still appending the valid group
        let pq_mixed = parse_query(Some("rescale=0,;20,30"));
        assert_eq!(pq_mixed.errors.len(), 1);
        assert_eq!(pq_mixed.rescale, vec![RescaleSpec::Numeric(20.0, 30.0)]);

        // return_mask default and aliases
        let rm_doc = RenderParam::ReturnMask.to_openapi_param(ParamDialect::Raster);
        assert_eq!(rm_doc["schema"]["default"], DEFAULT_RETURN_MASK);
        for tok in ["false", "0", "no", "off", "f", "n"] {
            assert!(!parse_query(Some(&format!("return_mask={tok}"))).return_mask);
        }
        for tok in ["true", "1", "yes", "on", "t", "y"] {
            assert!(parse_query(Some(&format!("return_mask={tok}"))).return_mask);
        }
    }

    #[cfg(feature = "pgstac")]
    #[test]
    fn pgstac_contract_and_openapi_agree_for_ordinary_tile_and_strict_tilejson() {
        use crate::http::pgstac::{check_mosaic_query, query_pairs};
        use crate::pgstac_http::query_params::{ParamError, validate_render_query};
        use hyper::StatusCode;

        let pg_paths = crate::openapi::pgstac_paths();
        let tile_path = "/searches/{search_id}/tiles/{tileMatrixSetId}/{z}/{x}/{y}.{format}";
        let tj_path = "/searches/{search_id}/{tileMatrixSetId}/tilejson.json";
        let find = |path: &str, name: &str| -> &Value {
            pg_paths[path]["get"]["parameters"]
                .as_array()
                .unwrap()
                .iter()
                .find(|p| p["name"] == name)
                .unwrap()
        };

        // 1. Both pgSTAC routes emit the strict 9-mode resampling enum and return_mask default=true.
        for path in [tile_path, tj_path] {
            let rs = find(path, "resampling");
            assert_eq!(rs["schema"]["default"], "nearest");
            let vals: Vec<&str> = rs["schema"]["enum"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_str().unwrap())
                .collect();
            assert_eq!(vals.len(), 9, "pgSTAC resampling enum on {path}");
            assert!(!vals.contains(&"cubicspline"));
            assert!(!vals.contains(&"min"));
            assert!(!vals.contains(&"sum"));
            let rm = find(path, "return_mask");
            assert_eq!(rm["schema"]["type"], "boolean");
            assert_eq!(rm["schema"]["default"], true);
        }

        // 2. TileJSON (PgRenderCheck) accepts [0,10], [[0,10],[20,30]], 1_0,20, repeated 0,10&20,30,
        //    and rejects auto, p2,p98, and 0, with 422 "Input should be a range, as min,max".
        let tj_rescale = find(tj_path, "rescale");
        assert!(tj_rescale["examples"].get("json_pair").is_some());
        assert!(tj_rescale["examples"].get("json_pairs").is_some());
        assert!(tj_rescale["examples"].get("auto_stretch").is_none());

        let run_strict = |qs: &str| -> Option<ParamError> {
            let pairs = query_pairs(qs);
            validate_render_query(
                &pairs,
                |k, v| crate::http::query::parse_resample_mode_strict(k, v).is_some(),
                |v| cogzilla_tiler::deps::kernel::pixel_selection::Selection::parse(v).is_some(),
                |v| cogzilla_tiler::deps::kernel::ColorFormula::parse(v).is_ok(),
                |v| crate::stats::get_algorithm_json(v).is_ok(),
                |v| cogzilla_tiler::deps::kernel::ColormapName::from_str_opt(v).is_some(),
            )
        };

        for ok_qs in [
            "",
            "rescale=0,10",
            "rescale=0,10&rescale=20,30",
            "rescale=1_0,20",
            "rescale=%5B0%2C10%5D",
            "rescale=%5B%5B0%2C10%5D%2C%5B20%2C30%5D%5D",
            "resampling=cubic_spline",
            "return_mask=false",
            "return_mask=0",
        ] {
            assert!(run_strict(ok_qs).is_none(), "strict pgSTAC should accept '{ok_qs}'");
        }

        for bad_rescale in ["rescale=0,", "rescale=auto", "rescale=p2,p98"] {
            let err = run_strict(bad_rescale).unwrap_or_else(|| panic!("expected error for {bad_rescale}"));
            match err {
                ParamError::Invalid { name, msg, .. } => {
                    assert_eq!(name, "rescale");
                    assert_eq!(msg, "Input should be a range, as min,max");
                }
                other => panic!("expected Invalid 422 for {bad_rescale}, got {other:?}"),
            }
        }
        for bad_rs in ["resampling=cubicspline", "resampling=min", "resampling=BILINEAR"] {
            assert!(matches!(
                run_strict(bad_rs),
                Some(ParamError::Invalid { name: "resampling", .. })
            ));
        }
        assert!(matches!(
            run_strict("return_mask=maybe"),
            Some(ParamError::Invalid { name: "return_mask", msg, .. }) if msg == "Input should be a valid boolean"
        ));

        // 3. Ordinary pgSTAC tile (PgMosaicTile) preserves repeated rescale order, resampling alias
        //    precedence (resampling over resample), and 400 rejection for rescale=auto.
        let tile_rescale = find(tile_path, "rescale");
        assert!(tile_rescale["examples"].get("semicolon_groups").is_some());
        assert!(tile_rescale["examples"].get("auto_stretch").is_none());

        let raw_ok = "assets=visual&rescale=0,10&rescale=20,30&resample=cubic&resampling=bilinear&return_mask=0";
        let pq_ok = parse_query(Some(raw_ok));
        let mq = check_mosaic_query(&pq_ok, &query_pairs(raw_ok)).expect("valid pgSTAC tile query");
        assert_eq!(
            pq_ok.rescale,
            vec![RescaleSpec::Numeric(0.0, 10.0), RescaleSpec::Numeric(20.0, 30.0)]
        );
        assert_eq!(mq.resampling, ResampleMode::Bilinear);
        assert!(!pq_ok.return_mask);

        // When `resampling` is omitted, `resample` alias is used on ordinary pgSTAC tile.
        let raw_alias = "assets=visual&resample=cubic";
        let pq_alias = parse_query(Some(raw_alias));
        let mq_alias = check_mosaic_query(&pq_alias, &query_pairs(raw_alias)).expect("alias accepted");
        assert_eq!(mq_alias.resampling, ResampleMode::Cubic);

        // `rescale=auto` on ordinary pgSTAC tile -> 400 Bad Request.
        let raw_auto = "assets=visual&rescale=auto";
        let err_auto = check_mosaic_query(&parse_query(Some(raw_auto)), &query_pairs(raw_auto))
            .err()
            .expect("auto rejected");
        assert_eq!(err_auto.status(), StatusCode::BAD_REQUEST);

        // `rescale=0,` on ordinary pgSTAC tile -> 400 Bad Request.
        let raw_bad = "assets=visual&rescale=0,";
        let err_bad = check_mosaic_query(&parse_query(Some(raw_bad)), &query_pairs(raw_bad))
            .err()
            .expect("0, rejected");
        assert_eq!(err_bad.status(), StatusCode::BAD_REQUEST);
    }

    #[test]
    #[ignore]
    fn bench_hot_path_query_parsing() {
        use std::hint::black_box;
        use std::time::Instant;

        let cases: &[(&str, Option<&str>)] = &[
            ("empty", None),
            ("unrelated", Some("url=s3://bucket/scene.tif&bidx=1&colormap_name=viridis&tilesize=256")),
            ("render_3param", Some("url=s3://bucket/scene.tif&rescale=0,3000&resampling=bilinear&return_mask=false")),
            ("repeated_encoded", Some("url=s3://bucket/scene.tif&rescale=0%2C1000&rescale=0%2C2000&rescale=0%2C3000&resampling=cubic_spline&return_mask=1")),
        ];
        const ITERS: u64 = 200_000;
        for (label, raw) in cases {
            // Warmup
            for _ in 0..5_000 {
                black_box(parse_query(black_box(*raw)));
            }
            let t0 = Instant::now();
            for _ in 0..ITERS {
                black_box(parse_query(black_box(*raw)));
            }
            let ns = t0.elapsed().as_nanos() as f64 / ITERS as f64;
            eprintln!("BENCH_PARSE {label}: {ns:.1} ns/query");
        }
    }
}
