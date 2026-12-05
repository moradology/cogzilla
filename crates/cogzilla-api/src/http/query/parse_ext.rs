use cogzilla_tiler::deps::kernel::ColormapName;
#[cfg(test)]
use cogzilla_tiler::deps::kernel::ResampleMode;
use crate::http::parse_coord_crs_with_epsg;
use crate::http::parsing::{parse_ext_format, parse_pixel_selection, parse_u32_like, parse_u8_like, percent_decode, percent_decode_opts};
use crate::http::query::{QueryDialect, decode_non_empty, push_sel_spec};
use crate::http::query::types::{HistogramBinsSpec, ParsedQuery, QueryErrorKind, QueryParseError, RescaleSpec, parse_bool_encoded, parse_histogram_bins_spec, parse_histogram_range_spec, parse_nodata_value, parse_resample_mode, validate_stac_datetime_range};
use super::parse::{set_bool, set_opt_bool};

const EXPR_PLUS_MARKERS: &[&str] = &[
    "%2b", "+-", "-+", "+*", "*+", "+/", "/+", "+^", "^+", "++", "+(", ")+", ",+",
    "+%2f", "%2f+", "+%2a", "%2a+", "+%5e", "%5e+", "+%28", "%28+", "+%29", "%29+", "%2c+",
    "+%3c", "%3c+", "+%3e", "%3e+", "+%3d", "%3d+", "+%21", "%21+", "+%3b", "%3b+",
    "+<", "<+", "+>", ">+", "+=", "=+", "+!", "+;", ";+", "+&", "&+", "+|", "|+", "+~",
    "+%26", "%26+", "+%7c", "%7c+", "+%7e",
];

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub(super) enum ScaleTileSizeError {
    #[error("expected scale in 1..=4")]
    OutOfRange,
    #[error("scale={scale} produces tile size {tile_size} exceeding maximum {max_tile_size}")]
    ExceedsMax { scale: u32, tile_size: u32, max_tile_size: u32 },
}

pub(super) fn checked_scale_tilesize(sc: u32, max_ts: u32) -> Result<u32, ScaleTileSizeError> {
    if !(1..=4).contains(&sc) {
        return Err(ScaleTileSizeError::OutOfRange);
    }
    let sz = sc.saturating_mul(256);
    if sz > max_ts {
        return Err(ScaleTileSizeError::ExceedsMax {
            scale: sc,
            tile_size: sz,
            max_tile_size: max_ts,
        });
    }
    Ok(sz)
}

fn set_crs(dst: &mut Option<(cogzilla_tiler::deps::proj::CrsModel, u16)>, v: &str, bad: &mut impl FnMut(&str)) {
    match parse_coord_crs_with_epsg(&percent_decode(v)) {
        Ok(pair) => *dst = Some(pair),
        Err(msg) => bad(&msg),
    }
}

pub(super) fn parse_extended_param(
    k: &str,
    v: &str,
    dialect: QueryDialect,
    pq: &mut ParsedQuery,
    pq_errors: &mut Vec<QueryParseError>,
) {
    let mut bad = |what: &str| {
        pq_errors.push(QueryParseError::invalid_value(
            k.to_string(),
            format!("invalid {k}={}: {what}", percent_decode(v)),
        ));
    };
    match k {
        "rescale" => {
            for group in percent_decode(v).split(';') {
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
                    a.strip_prefix(['p', 'P']),
                    b.strip_prefix(['p', 'P']),
                ) {
                    match (pa.parse::<f32>(), pb.parse::<f32>()) {
                        (Ok(lo), Ok(hi))
                            if lo.is_finite() && hi.is_finite()
                                && (0.0..=100.0).contains(&lo) && (0.0..=100.0).contains(&hi) =>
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
            let trimmed = dec.trim();
            if trimmed.starts_with('{') || trimmed.starts_with('[') {
                // Match TiTiler / rio-tiler: empty `{}` or `[]` means "no colormap".
                let is_empty_cmap = matches!(
                    serde_json::from_str::<serde_json::Value>(trimmed),
                    Ok(serde_json::Value::Object(m)) if m.is_empty()
                ) || matches!(
                    serde_json::from_str::<serde_json::Value>(trimmed),
                    Ok(serde_json::Value::Array(a)) if a.is_empty()
                );
                if !is_empty_cmap {
                    pq.custom_colormap_json = Some(dec);
                }
            } else if let Some(cm) = ColormapName::from_str_opt(trimmed) {
                pq.colormap = cm;
                pq.colormap_explicit = true;
            } else if dec.is_empty() {
                pq_errors.push(QueryParseError::with_kind(
                    "colormap",
                    QueryErrorKind::EmptyColormap,
                    "invalid colormap=: expected a JSON colormap or a colormap name",
                ));
            } else {
                pq_errors.push(QueryParseError::invalid_value(
                    "colormap",
                    format!("invalid {k}={dec}: expected a JSON colormap or a colormap name"),
                ));
            }
        }
        "colormap_name" => {
            let dec = percent_decode(v);
            match dialect.parse_colormap_name(&dec) {
                Some(cm) => { pq.colormap = cm; pq.colormap_explicit = true; pq.colormap_name_set = true; }
                // Strict-only rejections (e.g. uppercase) are enforced by route-local strict
                // validators so last-value-wins and non-rendering routes (point/info) stay exact.
                None if ColormapName::from_str_opt(dec.trim()).is_none() => {
                    bad("unknown colormap (see /colorMaps)");
                }
                None => {}
            }
        }
        "color_formula" => pq.color_formula = Some(percent_decode(v)),
        "nodata" => {
            let decoded = percent_decode(v);
            match parse_nodata_value(&decoded) {
                Some(nd) => {
                    pq.nodata = Some(nd);
                    let trimmed = decoded.trim();
                    let int_tok = match trimmed.split_once('.') {
                        Some((head, frac)) if !frac.is_empty() && frac.bytes().all(|b| b == b'0') => head,
                        _ => trimmed,
                    };
                    pq.nodata_i64 = int_tok.parse::<i64>().ok();
                    pq.nodata_u64 = int_tok.parse::<u64>().ok();
                }
                None => bad("expected a number, nan, inf, or -inf"),
            }
        }
        "unscale" => set_bool(&mut pq.unscale, v, &mut bad),
        "strict" => set_bool(&mut pq.strict, v, &mut bad),
        "return_mask" => set_bool(&mut pq.return_mask, v, &mut bad),
        "return_geometry" => set_bool(&mut pq.return_geometry, v, &mut bad),
        "shape_mask" => set_bool(&mut pq.shape_mask, v, &mut bad),
        "area_weighted" => set_bool(&mut pq.area_weighted, v, &mut bad),
        "use_epsg" => set_bool(&mut pq.use_epsg, v, &mut bad),
        "categorical" => set_bool(&mut pq.categorical, v, &mut bad),
        "tiff_tiled" => set_bool(&mut pq.tiff_tiled, v, &mut bad),
        "tiff_overviews" => set_bool(&mut pq.tiff_overviews, v, &mut bad),
        "rpc" => set_opt_bool(&mut pq.rpc_override, v, &mut bad),
        "sort_by_datetime" => set_opt_bool(&mut pq.sort_by_datetime, v, &mut bad),
        "zones_url" => match decode_non_empty(v) {
            Some(s) => pq.zones_url = Some(s),
            None => bad("zones_url must not be empty"),
        },
        "dem_url" => match decode_non_empty(v) {
            Some(s) => pq.dem_url = Some(s),
            None => bad("expected non-empty DEM URI"),
        },
        "id_field" => if let Some(s) = decode_non_empty(v) { pq.id_field = Some(s); },
        "variable" => if let Some(s) = decode_non_empty(v) { pq.zarr_variable = Some(s); },
        "filter" => if let Some(s) = decode_non_empty(v) { pq.filter = Some(s); },
        "columns" => {
            let cols = pq.columns.get_or_insert_with(Vec::new);
            for item in percent_decode(v).split(',').map(str::trim).filter(|s| !s.is_empty()) {
                if !cols.iter().any(|c| c == item) {
                    cols.push(item.to_string());
                }
            }
        }
        "cover_scale" | "all_touched" => {}
        "buffer" => match v.parse::<f32>() {
            Ok(buf) if buf.is_finite() => pq.buffer = buf.clamp(0.0, 256.0),
            _ => bad("expected a finite number"),
        },
        "coord_crs" => match parse_coord_crs_with_epsg(&percent_decode(v)) {
            Ok((crs, epsg)) => {
                pq.coord_crs_3857 = matches!(crs, cogzilla_tiler::deps::proj::CrsModel::Epsg3857);
                pq.coord_crs = Some(crs);
                pq.coord_crs_epsg = Some(epsg);
            }
            Err(msg) => bad(&msg),
        },
        "dst_crs" => set_crs(&mut pq.dst_crs, v, &mut bad),
        "crs" => set_crs(&mut pq.bounds_crs, v, &mut bad),
        "bbox-crs" | "bbox_crs" => set_crs(&mut pq.bbox_crs, v, &mut bad),
        "resample" | "resampling" | "reproject" => {
            let is_reproject = k == "reproject";
            let dst = if is_reproject { &mut pq.reproject } else { &mut pq.resample };
            let dec = percent_decode(v);
            match dialect.parse_resample(k, &dec) {
                Some(m) => *dst = m,
                None => {
                    // Strict-only rejections (cubicspline, gauss-on-reproject, warp-only on read)
                    // are enforced by route-local strict validators so 422 shapes and canonical
                    // `resampling` over `resample` alias precedence remain exact.
                    if parse_resample_mode(&dec.trim().to_ascii_lowercase()).is_none() {
                        bad(if is_reproject { "unsupported reproject method" } else { "unsupported resampling method" });
                    }
                    *dst = super::spec::DEFAULT_RESAMPLE;
                }
            }
        }
        "tile_size" | "tilesize" | "size" => {
            let max_ts = crate::config::Config::global().max_tilesize;
            let dec = percent_decode(v);
            match parse_u32_like(&dec) {
                Some(sz) if (1..=max_ts).contains(&sz) => pq.tile_size = sz,
                _ => bad(&format!("expected a tile size from 1 to {max_ts}")),
            }
        }
        "scale" => {
            let max_ts = crate::config::Config::global().max_tilesize;
            let dec = percent_decode(v);
            match parse_u32_like(&dec) {
                Some(sc) => match checked_scale_tilesize(sc, max_ts) {
                    Ok(sz) => pq.tile_size = sz,
                    Err(err) => bad(&err.to_string()),
                },
                None => bad("expected scale in 1..=4"),
            }
        }
        "tile_scale" => {
            let dec = percent_decode(v);
            match parse_u32_like(&dec) {
                Some(sc) if (1..=4).contains(&sc) => pq.tile_scale = Some(sc),
                _ => bad("expected tile_scale in 1..=4"),
            }
        }
        "max_size" => match parse_u32_like(v) {
            Some(ms) => {
                pq.max_size_zero = ms == 0;
                pq.max_size = if ms == 0 { 4096 } else { ms.clamp(1, 4096) };
            }
            None => bad("expected a number"),
        },
        "quality" if v != "lossless" => match v.parse::<f32>() {
            Ok(qual) if qual.is_finite() => {
                pq.webp_quality = Some(qual.clamp(1.0, 100.0));
                pq.jpeg_quality = qual.round().clamp(1.0, 100.0) as u8;
            }
            _ => bad("expected a finite quality in 1..=100 or 'lossless'"),
        },
        "expr" | "expression" | "index" => {
            let lower = v.to_ascii_lowercase();
            let plus_is_space = EXPR_PLUS_MARKERS.iter().any(|m| lower.contains(m));
            let decoded = percent_decode_opts(v, plus_is_space);
            if !decoded.trim().is_empty() {
                pq.expr_raw = Some(decoded);
            }
        }
        // Accepted (0..=64) for TiTiler compatibility and ignored (no-op).
        "padding" => match parse_u32_like(v) {
            Some(p) if p <= 64 => {}
            _ => bad("expected padding in 0..=64"),
        },
        "minzoom" | "maxzoom" => match parse_u8_like(v) {
            Some(z) if z <= 30 => if k == "minzoom" { pq.minzoom = Some(z); } else { pq.maxzoom = Some(z); },
            _ => bad(&format!("expected {k} in 0..=30")),
        },
        "width" | "height" => match parse_u32_like(v) {
            Some(n) if (1..=4096).contains(&n) => if k == "width" { pq.width = Some(n); } else { pq.height = Some(n); },
            _ => bad(&format!("expected {k} in 1..=4096")),
        },
        "tile_format" => {
            let fmt = super::types::decode_format_alias(v);
            if !fmt.is_empty()
                && (parse_ext_format(&fmt, None, 85).is_ok() || matches!(fmt.as_str(), "mvt" | "pbf" | "geojson"))
            {
                pq.tile_format = Some(fmt);
            } else {
                bad("unsupported tile_format (use png, webp, jpg, f32, npy, mvt, pbf, or geojson)");
            }
        }
        "orientation" => match v.to_ascii_lowercase().as_str() {
            "horizontal" => pq.orientation_vertical = false,
            "vertical" => pq.orientation_vertical = true,
            _ => bad("expected horizontal or vertical"),
        },
        "p" => {
            for tok in percent_decode(v).split(',').map(str::trim).filter(|s| !s.is_empty()) {
                match tok.parse::<f64>() {
                    Ok(p) if p.is_finite() && (0.0..=100.0).contains(&p) => pq.percentiles.push(p),
                    _ => bad("expected percentile p in 0..=100"),
                }
            }
        }
        "histogram_bins" => match parse_histogram_bins_spec(&percent_decode(v), 1000, 1001, true) {
            Ok(HistogramBinsSpec::Count(n)) => pq.histogram_bins = Some(n),
            Ok(HistogramBinsSpec::Edges(edges)) => pq.histogram_edges = Some(edges),
            Err(msg) => bad(msg),
        },
        "histogram_range" => match parse_histogram_range_spec(&percent_decode(v), false) {
            Ok(range) => pq.histogram_range = Some(range),
            Err(msg) => bad(msg),
        },
        "c" => {
            for tok in percent_decode(v).split(',').map(str::trim).filter(|s| !s.is_empty()) {
                match tok.parse::<f64>() {
                    Ok(c) if c.is_finite() => pq.categories.push(c),
                    _ => bad("expected numeric category value"),
                }
            }
        }
        "pixel_selection" => {
            let dec = percent_decode(v);
            match parse_pixel_selection(&dec) {
                Some(ps) => pq.pixel_selection = ps,
                None => pq_errors.push(QueryParseError::with_kind(
                    "pixel_selection",
                    QueryErrorKind::UnsupportedPixelSelection,
                    format!(
                        "unsupported pixel_selection '{dec}' (expected first, highest, lowest, mean, median, stdev, count, lastbandlow, lastbandhigh, iqr, medoid, quality_high, quality_low, p1..p99, or percentile_1..percentile_99)"
                    ),
                )),
            }
        }
        "pixel_selection_a" | "pixel_selection_b" | "pixel_selection_c" | "pixel_selection_d" => {
            let dec = percent_decode(v);
            match parse_pixel_selection(&dec) {
                Some(ps) => match k {
                    "pixel_selection_a" => pq.pixel_selection_a = Some(ps),
                    "pixel_selection_b" => pq.pixel_selection_b = Some(ps),
                    "pixel_selection_c" => pq.pixel_selection_c = Some(ps),
                    _ => pq.pixel_selection_d = Some(ps),
                },
                None => bad(&format!("unsupported {k}")),
            }
        }
        _ if k.starts_with("pixel_selection_") => {
            bad("at most 4 temporal windows (pixel_selection_a..pixel_selection_d) are supported");
        }
        "datetime" => if let Some(s) = decode_non_empty(v) {
            pq.datetime = Some(s.clone());
            pq.datetimes.push(s);
        },
        "datetime_a" | "datetime_b" | "datetime_c" | "datetime_d" => {
            match decode_non_empty(v) {
                Some(s) if validate_stac_datetime_range(&s) => match k {
                    "datetime_a" => pq.datetime_a = Some(s),
                    "datetime_b" => pq.datetime_b = Some(s),
                    "datetime_c" => pq.datetime_c = Some(s),
                    _ => pq.datetime_d = Some(s),
                },
                _ => bad("expected valid RFC3339 datetime or interval (e.g. 2025-07-01/2025-08-01)"),
            }
        }
        _ if k.starts_with("datetime_") => {
            bad("at most 4 temporal windows (datetime_a..datetime_d) are supported");
        }
        "quality_expr" => {
            let dec = percent_decode_opts(v, false);
            let trimmed = dec.trim();
            if !trimmed.is_empty() {
                pq.quality_expr = Some(trimmed.to_string());
            }
        }
        "colormap_type" => match percent_decode(v).to_ascii_lowercase().as_str() {
            "linear" => pq.colormap_type_linear = true,
            "explicit" | "discrete" | "" => pq.colormap_type_linear = false,
            _ => bad("expected colormap_type=explicit or linear"),
        },
        "group" => pq.zarr_group = Some(percent_decode(v)),
        "sel" => push_sel_spec(&mut pq.zarr_sel, &percent_decode(v)),
        "decode_times" => if let Some(b) = parse_bool_encoded(v) { pq.zarr_decode_times = b; },
        "rpc_height" => match percent_decode(v).trim().parse::<f64>() {
            Ok(h) if h.is_finite() => pq.rpc_height = Some(h),
            _ => bad("expected finite elevation in metres"),
        },
        "rpc_height_offset" => match percent_decode(v).trim().parse::<f64>() {
            Ok(off) if off.is_finite() => pq.rpc_height_offset = off,
            _ => bad("expected finite height offset in metres"),
        },
        "collections" => {
            pq.collections.extend(
                percent_decode(v).split(',').map(str::trim).filter(|s| !s.is_empty()).map(str::to_string),
            );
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
        "tiff_compression" => match percent_decode(v).to_ascii_lowercase().as_str() {
            "none" => pq.tiff_compression = cogzilla_tiler::deps::tiff::Compression::None,
            "deflate" | "zlib" => pq.tiff_compression = cogzilla_tiler::deps::tiff::Compression::Deflate,
            "zstd" => pq.tiff_compression = cogzilla_tiler::deps::tiff::Compression::Zstd,
            _ => bad("expected none, deflate, or zstd"),
        },
        "tiff_predictor" => match percent_decode(v).to_ascii_lowercase().as_str() {
            "auto" => pq.tiff_predictor = None,
            "1" | "none" => pq.tiff_predictor = Some(cogzilla_tiler::deps::tiff::Predictor::None),
            "2" | "horizontal" => pq.tiff_predictor = Some(cogzilla_tiler::deps::tiff::Predictor::HorizontalInt),
            "3" | "floating_point" | "fp" => pq.tiff_predictor = Some(cogzilla_tiler::deps::tiff::Predictor::FloatingPoint),
            _ => bad("expected auto, 1 (none), 2 (horizontal), or 3 (floating_point)"),
        },
        "tiff_tile_size" => match parse_u32_like(v) {
            Some(sz) if (16..=4096).contains(&sz) && sz % 16 == 0 => {
                pq.tiff_tile_size = Some(sz);
                pq.tiff_tiled = true;
            }
            _ => bad("expected multiple of 16 in 16..=4096"),
        },
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http::query::parse_query;
    use cogzilla_tiler::deps::kernel::pixel_selection::Selection;
    use cogzilla_tiler::deps::proj::CrsModel;
    use cogzilla_tiler::deps::tiff::{Compression, Predictor};

    fn run_ext(pairs: &[(&str, &str)]) -> (ParsedQuery, Vec<QueryParseError>) {
        let mut pq = parse_query(None);
        let mut errors = Vec::new();
        for &(k, v) in pairs {
            parse_extended_param(k, v, QueryDialect::StandardCogzilla, &mut pq, &mut errors);
        }
        (pq, errors)
    }

    #[test]
    fn checked_scale_tilesize_enforces_range_and_max_limit() {
        assert_eq!(checked_scale_tilesize(0, 1024), Err(ScaleTileSizeError::OutOfRange));
        assert_eq!(checked_scale_tilesize(5, 4096), Err(ScaleTileSizeError::OutOfRange));
        assert_eq!(ScaleTileSizeError::OutOfRange.to_string(), "expected scale in 1..=4");

        assert_eq!(checked_scale_tilesize(1, 1024), Ok(256));
        assert_eq!(checked_scale_tilesize(2, 1024), Ok(512));
        assert_eq!(checked_scale_tilesize(3, 1024), Ok(768));
        assert_eq!(checked_scale_tilesize(4, 1024), Ok(1024));

        let err = checked_scale_tilesize(3, 512).unwrap_err();
        assert_eq!(
            err,
            ScaleTileSizeError::ExceedsMax { scale: 3, tile_size: 768, max_tile_size: 512 }
        );
        assert!(err.to_string().contains("768") && err.to_string().contains("512"));
    }

    #[test]
    fn rescale_parses_numeric_percentile_auto_and_rejects_invalid() {
        let (pq, errs) = run_ext(&[
            ("rescale", "0,100;[ -10.5 , 250.25 ];auto;p0,p100;P2.5,P97.5"),
        ]);
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");
        assert_eq!(
            pq.rescale,
            vec![
                RescaleSpec::Numeric(0.0, 100.0),
                RescaleSpec::Numeric(-10.5, 250.25),
                RescaleSpec::Percentile(2.0, 98.0),
                RescaleSpec::Percentile(0.0, 100.0),
                RescaleSpec::Percentile(2.5, 97.5),
            ]
        );

        let (pq_bad, errs_bad) = run_ext(&[
            ("rescale", "100"),
            ("rescale", "p2,98"),
            ("rescale", "2,p98"),
            ("rescale", "p-1,p98"),
            ("rescale", "p2,p101"),
            ("rescale", "nan,10"),
            ("rescale", "0,inf"),
            ("rescale", "foo,bar"),
        ]);
        assert!(pq_bad.rescale.is_empty());
        assert_eq!(errs_bad.len(), 8);
    }

    #[test]
    fn colormap_and_colormap_name_handle_json_names_empty_and_unknown() {
        let (pq_json, errs_json) = run_ext(&[("colormap", "%7B%220%22%3A%5B0%2C0%2C0%2C255%5D%7D")]);
        assert!(errs_json.is_empty());
        assert_eq!(pq_json.custom_colormap_json.as_deref(), Some("{\"0\":[0,0,0,255]}"));

        let (pq_arr, errs_arr) = run_ext(&[("colormap", "[[[0,10],[255,0,0,255]]]")]);
        assert!(errs_arr.is_empty());
        assert_eq!(pq_arr.custom_colormap_json.as_deref(), Some("[[[0,10],[255,0,0,255]]]"));

        let (pq_named, errs_named) = run_ext(&[("colormap", "viridis")]);
        assert!(errs_named.is_empty());
        assert_eq!(pq_named.colormap, ColormapName::Viridis);
        assert!(pq_named.colormap_explicit);
        assert!(!pq_named.colormap_name_set);

        let (pq_cm_name, errs_cm_name) = run_ext(&[("colormap_name", "plasma")]);
        assert!(errs_cm_name.is_empty());
        assert_eq!(pq_cm_name.colormap, ColormapName::Plasma);
        assert!(pq_cm_name.colormap_explicit);
        assert!(pq_cm_name.colormap_name_set);

        let (_, errs_empty) = run_ext(&[("colormap", "")]);
        assert_eq!(errs_empty.len(), 1);
        assert_eq!(errs_empty[0].kind, QueryErrorKind::EmptyColormap);

        let (_, errs_bad) = run_ext(&[("colormap", "not_a_cm"), ("colormap_name", "not_a_cm")]);
        assert_eq!(errs_bad.len(), 2);
    }

    #[test]
    fn nodata_booleans_urls_columns_and_buffer_parsing() {
        let (pq, errs) = run_ext(&[
            ("color_formula", "Gamma%20RGB%201.5"),
            ("nodata", "-9999.5"),
            ("unscale", "true"),
            ("strict", "1"),
            ("return_mask", "false"),
            ("return_geometry", "true"),
            ("shape_mask", "true"),
            ("area_weighted", "true"),
            ("use_epsg", "true"),
            ("categorical", "true"),
            ("tiff_tiled", "true"),
            ("tiff_overviews", "true"),
            ("rpc", "false"),
            ("sort_by_datetime", "true"),
            ("zones_url", "https%3A%2F%2Fexample.com%2Fzones.geojson"),
            ("dem_url", "https%3A%2F%2Fexample.com%2Fdem.tif"),
            ("id_field", "parcel_id"),
            ("variable", "temperature"),
            ("filter", "eo:cloud_cover<10"),
            ("columns", "a, b, a, "),
            ("columns", "b, c"),
            ("cover_scale", "2"),
            ("all_touched", "true"),
            ("buffer", "500"),
        ]);
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");
        assert_eq!(pq.color_formula.as_deref(), Some("Gamma RGB 1.5"));
        assert_eq!(pq.nodata, Some(-9999.5));
        assert!(pq.unscale && pq.strict && !pq.return_mask && pq.return_geometry);
        assert!(pq.shape_mask && pq.area_weighted && pq.use_epsg && pq.categorical);
        assert!(pq.tiff_tiled && pq.tiff_overviews);
        assert_eq!(pq.rpc_override, Some(false));
        assert_eq!(pq.sort_by_datetime, Some(true));
        assert_eq!(pq.zones_url.as_deref(), Some("https://example.com/zones.geojson"));
        assert_eq!(pq.dem_url.as_deref(), Some("https://example.com/dem.tif"));
        assert_eq!(pq.id_field.as_deref(), Some("parcel_id"));
        assert_eq!(pq.zarr_variable.as_deref(), Some("temperature"));
        assert_eq!(pq.filter.as_deref(), Some("eo:cloud_cover<10"));
        assert_eq!(pq.columns, Some(vec!["a".into(), "b".into(), "c".into()]));
        assert_eq!(pq.buffer, 256.0);

        let (pq_neg_buf, errs_neg) = run_ext(&[("buffer", "-12.0"), ("nodata", "nan")]);
        assert!(errs_neg.is_empty());
        assert_eq!(pq_neg_buf.buffer, 0.0);
        assert!(pq_neg_buf.nodata.unwrap().is_nan());

        let (_, errs_bad) = run_ext(&[
            ("nodata", "not_a_number"),
            ("unscale", "maybe"),
            ("rpc", "invalid"),
            ("zones_url", "   "),
            ("dem_url", ""),
            ("buffer", "nan"),
        ]);
        assert_eq!(errs_bad.len(), 6);
    }

    #[test]
    fn crs_and_resampling_params_validate_and_reset_on_error() {
        let (pq, errs) = run_ext(&[
            ("coord_crs", "EPSG:3857"),
            ("dst_crs", "EPSG:4326"),
            ("crs", "EPSG:3857"),
            ("bbox-crs", "EPSG:4326"),
            ("resample", "bilinear"),
            ("reproject", "cubic"),
        ]);
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");
        assert!(pq.coord_crs_3857);
        assert_eq!(pq.coord_crs, Some(CrsModel::Epsg3857));
        assert_eq!(pq.coord_crs_epsg, Some(3857));
        assert_eq!(pq.dst_crs, Some((CrsModel::Geographic, 4326)));
        assert_eq!(pq.bounds_crs, Some((CrsModel::Epsg3857, 3857)));
        assert_eq!(pq.bbox_crs, Some((CrsModel::Geographic, 4326)));
        assert_eq!(pq.resample, ResampleMode::Bilinear);
        assert_eq!(pq.reproject, ResampleMode::Cubic);

        let (pq_bad, errs_bad) = run_ext(&[
            ("resample", "bilinear"),
            ("resample", "bogus_mode"),
            ("reproject", "cubic"),
            ("reproject", "bogus_reproj"),
            ("coord_crs", "not_a_crs"),
            ("dst_crs", "not_a_crs"),
        ]);
        assert_eq!(errs_bad.len(), 4);
        assert_eq!(pq_bad.resample, ResampleMode::Nearest);
        assert_eq!(pq_bad.reproject, ResampleMode::Nearest);
    }

    #[test]
    fn sizing_quality_format_orientation_and_bounds_params() {
        let (pq, errs) = run_ext(&[
            ("tile_size", "256"),
            ("tile_scale", "2"),
            ("max_size", "0"),
            ("quality", "75.6"),
            ("padding", "64"),
            ("minzoom", "0"),
            ("maxzoom", "30"),
            ("width", "1"),
            ("height", "4096"),
            ("tile_format", "geotiff"),
            ("orientation", "vertical"),
        ]);
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");
        assert_eq!(pq.tile_size, 256);
        assert_eq!(pq.tile_scale, Some(2));
        assert!(pq.max_size_zero);
        assert_eq!(pq.max_size, 4096);
        assert_eq!(pq.webp_quality, Some(75.6));
        assert_eq!(pq.jpeg_quality, 76);
        assert_eq!(pq.minzoom, Some(0));
        assert_eq!(pq.maxzoom, Some(30));
        assert_eq!(pq.width, Some(1));
        assert_eq!(pq.height, Some(4096));
        assert_eq!(pq.tile_format.as_deref(), Some("tif"));
        assert!(pq.orientation_vertical);

        let (pq_alias, errs_alias) = run_ext(&[
            ("max_size", "99999"),
            ("quality", "lossless"),
            ("tile_format", "raw_f32"),
            ("orientation", "HORIZONTAL"),
        ]);
        assert!(errs_alias.is_empty());
        assert!(!pq_alias.max_size_zero);
        assert_eq!(pq_alias.max_size, 4096);
        assert_eq!(pq_alias.webp_quality, None);
        assert_eq!(pq_alias.tile_format.as_deref(), Some("f32"));
        assert!(!pq_alias.orientation_vertical);

        let (pq_clamp, errs_clamp) = run_ext(&[("quality", "150")]);
        assert!(errs_clamp.is_empty());
        assert_eq!(pq_clamp.webp_quality, Some(100.0));
        assert_eq!(pq_clamp.jpeg_quality, 100);

        let (_, errs_bad) = run_ext(&[
            ("tile_size", "0"),
            ("scale", "5"),
            ("tile_scale", "0"),
            ("max_size", "abc"),
            ("quality", "nan"),
            ("padding", "65"),
            ("minzoom", "31"),
            ("maxzoom", "abc"),
            ("width", "0"),
            ("height", "4097"),
            ("tile_format", "bmp"),
            ("orientation", "diagonal"),
        ]);
        assert_eq!(errs_bad.len(), 12);
    }

    #[test]
    fn expr_and_quality_expr_handle_plus_decoding_heuristics() {
        let (pq_add, errs) = run_ext(&[("expr", "b1+b2")]);
        assert!(errs.is_empty());
        assert_eq!(pq_add.expr_raw.as_deref(), Some("b1+b2"));

        let (pq_spaced, errs2) = run_ext(&[("expression", "(b1+%2b+b2)+/+2")]);
        assert!(errs2.is_empty());
        assert_eq!(pq_spaced.expr_raw.as_deref(), Some("(b1 + b2) / 2"));

        let (pq_empty, errs3) = run_ext(&[("index", "   "), ("quality_expr", "b1+b2")]);
        assert!(errs3.is_empty());
        assert_eq!(pq_empty.expr_raw, None);
        assert_eq!(pq_empty.quality_expr.as_deref(), Some("b1+b2"));
    }

    #[test]
    fn stats_pixel_selection_datetime_zarr_and_tiff_params() {
        let (pq, errs) = run_ext(&[
            ("p", "0,50,100"),
            ("histogram_bins", "16"),
            ("histogram_range", "0,255"),
            ("c", "1, 2.5, -3"),
            ("pixel_selection", "median"),
            ("pixel_selection_a", "first"),
            ("pixel_selection_b", "highest"),
            ("pixel_selection_c", "lowest"),
            ("pixel_selection_d", "mean"),
            ("datetime", "2025-01-01T00:00:00Z"),
            ("datetime", "2025-02-01T00:00:00Z"),
            ("datetime_a", "2025-01-01/2025-02-01"),
            ("datetime_b", "2025-03-01T00:00:00Z"),
            ("datetime_c", "2025-04-01/.."),
            ("datetime_d", "../2025-05-01"),
            ("colormap_type", "linear"),
            ("group", "measurements"),
            ("sel", "time=2025-01-01,band=red"),
            ("decode_times", "false"),
            ("rpc_height", "125.5"),
            ("rpc_height_offset", "-10.25"),
            ("collections", "col1, col2"),
            ("filter-lang", "CQL2-JSON"),
            ("scan_limit", "500"),
            ("tiff_compression", "zstd"),
            ("tiff_predictor", "fp"),
            ("tiff_tile_size", "512"),
        ]);
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");
        assert_eq!(pq.percentiles, vec![0.0, 50.0, 100.0]);
        assert_eq!(pq.histogram_bins, Some(16));
        assert_eq!(pq.histogram_range, Some((0.0, 255.0)));
        assert_eq!(pq.categories, vec![1.0, 2.5, -3.0]);
        assert_eq!(pq.pixel_selection, Selection::Median);
        assert_eq!(pq.pixel_selection_a, Some(Selection::First));
        assert_eq!(pq.pixel_selection_b, Some(Selection::Highest));
        assert_eq!(pq.pixel_selection_c, Some(Selection::Lowest));
        assert_eq!(pq.pixel_selection_d, Some(Selection::Mean));
        assert_eq!(pq.datetime.as_deref(), Some("2025-02-01T00:00:00Z"));
        assert_eq!(pq.datetimes.len(), 2);
        assert_eq!(pq.datetime_a.as_deref(), Some("2025-01-01/2025-02-01"));
        assert_eq!(pq.datetime_b.as_deref(), Some("2025-03-01T00:00:00Z"));
        assert_eq!(pq.datetime_c.as_deref(), Some("2025-04-01/.."));
        assert_eq!(pq.datetime_d.as_deref(), Some("../2025-05-01"));
        assert!(pq.colormap_type_linear);
        assert_eq!(pq.zarr_group.as_deref(), Some("measurements"));
        assert_eq!(pq.zarr_sel, vec!["time=2025-01-01".to_string(), "band=red".to_string()]);
        assert!(!pq.zarr_decode_times);
        assert_eq!(pq.rpc_height, Some(125.5));
        assert_eq!(pq.rpc_height_offset, -10.25);
        assert_eq!(pq.collections, vec!["col1".to_string(), "col2".to_string()]);
        assert_eq!(pq.filter_lang.as_deref(), Some("cql2-json"));
        assert_eq!(pq.scan_limit, Some(500));
        assert_eq!(pq.tiff_compression, Compression::Zstd);
        assert_eq!(pq.tiff_predictor, Some(Predictor::FloatingPoint));
        assert_eq!(pq.tiff_tile_size, Some(512));
        assert!(pq.tiff_tiled);

        let (pq_edges, errs_edges) = run_ext(&[
            ("histogram_bins", "0,10,20"),
            ("colormap_type", "discrete"),
            ("tiff_compression", "zlib"),
            ("tiff_predictor", "auto"),
        ]);
        assert!(errs_edges.is_empty());
        assert_eq!(pq_edges.histogram_edges, Some(vec![0.0, 10.0, 20.0]));
        assert!(!pq_edges.colormap_type_linear);
        assert_eq!(pq_edges.tiff_compression, Compression::Deflate);
        assert_eq!(pq_edges.tiff_predictor, None);

        let (_, errs_bad) = run_ext(&[
            ("p", "101"),
            ("histogram_bins", "0"),
            ("histogram_range", "10,5"),
            ("c", "nan"),
            ("pixel_selection", "bogus"),
            ("pixel_selection_a", "bogus"),
            ("pixel_selection_e", "first"),
            ("datetime_a", "not-a-date"),
            ("datetime_e", "2025-01-01"),
            ("colormap_type", "radial"),
            ("rpc_height", "inf"),
            ("rpc_height_offset", "nan"),
            ("filter_lang", "sql"),
            ("scan_limit", "0"),
            ("tiff_compression", "lz4"),
            ("tiff_predictor", "9"),
            ("tiff_tile_size", "24"),
        ]);
        assert_eq!(errs_bad.len(), 17);
        assert_eq!(errs_bad[4].kind, QueryErrorKind::UnsupportedPixelSelection);
    }

    #[test]
    fn percent_encoded_tilesize_scale_and_tile_scale_parse_cleanly() {
        let (pq_ts, errs_ts) = run_ext(&[("tilesize", "%32%35%36"), ("tile_scale", "%32")]);
        assert!(errs_ts.is_empty(), "unexpected errors: {errs_ts:?}");
        assert_eq!(pq_ts.tile_size, 256);
        assert_eq!(pq_ts.tile_scale, Some(2));

        let (pq_sc, errs_sc) = run_ext(&[("scale", "%32")]);
        assert!(errs_sc.is_empty(), "unexpected errors: {errs_sc:?}");
        assert_eq!(pq_sc.tile_size, 512);
    }
}
