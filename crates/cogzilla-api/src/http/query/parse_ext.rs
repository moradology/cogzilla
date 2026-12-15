use super::parse::{set_bool, set_opt_bool};
use crate::http::parse_coord_crs_with_epsg;
use crate::http::parsing::{
    parse_pixel_selection, parse_u8_like, parse_u32_like, percent_decode, percent_decode_opts,
};
use crate::http::query::types::{
    ParsedQuery, QueryErrorKind, QueryParseError, RescaleSpec, parse_histogram_bins_spec,
    parse_histogram_range_spec, parse_nodata_value, parse_resample_mode,
    validate_stac_datetime_range,
};
use crate::http::query::{decode_non_empty, push_sel_spec};
use cogzilla_tiler::ColormapName;
#[cfg(test)]
use cogzilla_tiler::ResampleMode;

const EXPR_PLUS_MARKERS: &[&str] = &[
    "%2b", "+-", "-+", "+*", "*+", "+/", "/+", "+^", "^+", "++", "+(", ")+", ",+", "+%2f", "%2f+",
    "+%2a", "%2a+", "+%5e", "%5e+", "+%28", "%28+", "+%29", "%29+", "%2c+", "+%3c", "%3c+", "+%3e",
    "%3e+", "+%3d", "%3d+", "+%21", "%21+", "+%3b", "%3b+", "+<", "<+", "+>", ">+", "+=", "=+",
    "+!", "+;", ";+", "+&", "&+", "+|", "|+", "+~", "+%26", "%26+", "+%7c", "%7c+", "+%7e",
];

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub(super) enum ScaleTileSizeError {
    #[error("expected scale in 1..=4")]
    OutOfRange,
    #[error("scale={scale} produces tile size {tile_size} exceeding maximum {max_tile_size}")]
    ExceedsMax {
        scale: u32,
        tile_size: u32,
        max_tile_size: u32,
    },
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

fn set_crs(dst: &mut Option<(cogzilla_tiler::CrsModel, u16)>, v: &str, bad: &mut impl FnMut(&str)) {
    match parse_coord_crs_with_epsg(&percent_decode(v)) {
        Ok((crs, epsg)) => {
            if let Ok(e) = u16::try_from(epsg) {
                *dst = Some((crs, e));
            } else {
                bad("unsupported EPSG code");
            }
        }
        Err(msg) => bad(&msg),
    }
}

#[derive(Default)]
pub(super) enum ColormapChoice {
    #[default]
    Default,
    Named(ColormapName),
    Custom(String),
}

impl ColormapChoice {
    pub(super) fn apply(self, pq: &mut ParsedQuery) {
        if pq.colormap_name_set {
            return;
        }
        match self {
            Self::Default => {}
            Self::Named(name) => {
                pq.colormap = name;
                pq.colormap_explicit = true;
            }
            Self::Custom(json) => pq.custom_colormap_json = Some(json),
        }
    }
}

pub(super) fn parse_extended_param(
    k: &str,
    v: &str,
    opts: &mut super::parse::ParseOpts<'_>,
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
                if let (Some(pa), Some(pb)) =
                    (a.strip_prefix(['p', 'P']), b.strip_prefix(['p', 'P']))
                {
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
            let trimmed = dec.trim();
            if trimmed.starts_with('{') || trimmed.starts_with('[') {
                opts.colormap = match serde_json::from_str::<serde_json::Value>(trimmed) {
                    Ok(serde_json::Value::Object(m)) if m.is_empty() => ColormapChoice::Default,
                    Ok(serde_json::Value::Array(a)) if a.is_empty() => ColormapChoice::Default,
                    _ => ColormapChoice::Custom(dec),
                };
            } else if let Ok(cm) = trimmed.parse::<ColormapName>() {
                opts.colormap = ColormapChoice::Named(cm);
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
            match opts.dialect.parse_colormap_name(&dec) {
                Some(cm) => {
                    pq.colormap = cm;
                    pq.colormap_explicit = true;
                    pq.colormap_name_set = true;
                    pq.custom_colormap_name = None;
                }
                // Strict-only rejections (e.g. uppercase) are enforced by route-local strict
                // validators so last-value-wins and non-rendering routes (point/info) stay exact.
                None if dec.trim().parse::<ColormapName>().is_err() => {
                    pq.custom_colormap_name = Some(dec.trim().to_string());
                    pq_errors.push(QueryParseError::with_kind(
                        "colormap_name",
                        QueryErrorKind::UnknownColormapName,
                        format!("invalid {k}={dec}: unknown colormap (see /colorMaps)"),
                    ));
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
                        Some((head, frac))
                            if !frac.is_empty() && frac.bytes().all(|b| b == b'0') =>
                        {
                            head
                        }
                        _ => trimmed,
                    };
                    pq.nodata_i64 = int_tok.parse::<i64>().ok();
                    pq.nodata_u64 = int_tok.parse::<u64>().ok();
                }
                None => bad("expected a number, nan, inf, or -inf"),
            }
        }
        "unscale" => set_bool(&mut pq.unscale, v, &mut bad),
        "vertical_datum" => match cogzilla_tiler::VerticalDatum::parse(&percent_decode(v)) {
            Some(d) => pq.vertical_datum = Some(d),
            None => bad("expected one of egm2008, egm96, geoid18, ellipsoid"),
        },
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
        "id_field" => {
            if let Some(s) = decode_non_empty(v) {
                pq.id_field = Some(s);
            }
        }
        "variable" => {
            if let Some(s) = decode_non_empty(v) {
                pq.zarr_variable = Some(s);
            }
        }
        "filter" => {
            if let Some(s) = decode_non_empty(v) {
                pq.filter = Some(s);
            }
        }
        "columns" => {
            let cols = pq.columns.get_or_insert_with(Vec::new);
            for item in percent_decode(v)
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                if !cols.iter().any(|c| c == item) {
                    cols.push(item.to_string());
                }
            }
        }
        "cover_scale" | "all_touched" => {}
        "buffer" => {
            match crate::api::parsing::tile_buffer(percent_decode(v).parse().ok(), opts.vector_tile)
            {
                Ok(buf) => {
                    pq.tile_buffer = buf;
                    pq.buffer = buf.pixels();
                }
                Err(msg) => bad(msg),
            }
        }
        "coord_crs" => match parse_coord_crs_with_epsg(&percent_decode(v)) {
            Ok((crs, epsg)) => {
                pq.coord_crs_3857 = matches!(crs, cogzilla_tiler::CrsModel::WEB_MERCATOR);
                pq.coord_crs = Some(crs);
                pq.coord_crs_epsg = u16::try_from(epsg).ok();
            }
            Err(msg) => bad(&msg),
        },
        "dst_crs" => set_crs(&mut pq.dst_crs, v, &mut bad),
        "crs" => set_crs(&mut pq.bounds_crs, v, &mut bad),
        "bbox-crs" | "bbox_crs" => set_crs(&mut pq.bbox_crs, v, &mut bad),
        "resample" | "resampling" | "reproject" => {
            let is_reproject = k == "reproject";
            let dst = if is_reproject {
                &mut pq.reproject
            } else {
                &mut pq.resample
            };
            let dec = percent_decode(v);
            match opts.dialect.parse_resample(k, &dec) {
                Some(m) => *dst = m,
                None => {
                    // Strict-only rejections (cubicspline, gauss-on-reproject, warp-only on read)
                    // are enforced by route-local strict validators so 422 shapes and canonical
                    // `resampling` over `resample` alias precedence remain exact.
                    if parse_resample_mode(&dec.trim().to_ascii_lowercase()).is_none() {
                        bad(if is_reproject {
                            "unsupported reproject method"
                        } else {
                            "unsupported resampling method"
                        });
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
        "max_size" => {
            match parse_u32_like(&percent_decode(v)).map(cogzilla_tiler::MaxSize::from_raw) {
                Some(size) => pq.max_size = size,
                None => bad("expected a number"),
            }
        }
        "quality" => {
            let dec = percent_decode(v);
            let trimmed = dec.trim();
            if trimmed.eq_ignore_ascii_case("lossless") {
                pq.quality_lossless = true;
                pq.webp_quality = None;
                pq.jxl_quality = None;
            } else {
                match trimmed.parse::<f32>() {
                    Ok(qual) if qual.is_finite() => {
                        let q = qual.clamp(1.0, 100.0);
                        let q_u8 = q.round().clamp(1.0, 100.0) as u8;
                        pq.quality_lossless = false;
                        pq.webp_quality = Some(q);
                        pq.jxl_quality = Some(q);
                        pq.jpeg_quality = q_u8;
                    }
                    _ => bad("expected a finite quality in 1..=100 or 'lossless'"),
                }
            }
        }
        "expr" | "expression" | "index" => {
            let lower = v.to_ascii_lowercase();
            let plus_is_space = EXPR_PLUS_MARKERS.iter().any(|m| lower.contains(m));
            let decoded = percent_decode_opts(v, plus_is_space);
            if !decoded.trim().is_empty() {
                pq.expr_raw = Some(decoded);
            }
        }
        // Accepted (0..=64) for TiTiler compatibility and ignored (no-op).
        "padding" => match parse_u32_like(&percent_decode(v)) {
            Some(p) if p <= 64 => {}
            _ => bad("expected padding in 0..=64"),
        },
        "minzoom" | "maxzoom" => match parse_u8_like(&percent_decode(v)) {
            Some(z) if z <= 30 => {
                if k == "minzoom" {
                    pq.minzoom = Some(z);
                } else {
                    pq.maxzoom = Some(z);
                }
            }
            _ => bad(&format!("expected {k} in 0..=30")),
        },
        "width" | "height" => match parse_u32_like(&percent_decode(v)) {
            Some(n) if (1..=4096).contains(&n) => {
                if k == "width" {
                    pq.width = Some(n);
                } else {
                    pq.height = Some(n);
                }
            }
            _ => bad(&format!("expected {k} in 1..=4096")),
        },
        "tile_format" => {
            let fmt = super::types::decode_format_alias(v);
            if crate::api::representation::media_type(&fmt).is_some() {
                pq.tile_format = Some(fmt);
            } else {
                let formats = crate::http::parsing::raster_extensions()
                    .collect::<Vec<_>>()
                    .join(", ");
                bad(&format!(
                    "unsupported tile_format (use {formats}, mvt, pbf, or geojson)"
                ));
            }
        }
        "orientation" => match v.to_ascii_lowercase().as_str() {
            "horizontal" => pq.orientation_vertical = false,
            "vertical" => pq.orientation_vertical = true,
            _ => bad("expected horizontal or vertical"),
        },
        "p" => {
            for tok in percent_decode(v)
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                match tok.parse::<f64>() {
                    Ok(p) if p.is_finite() && (0.0..=100.0).contains(&p) => pq.percentiles.push(p),
                    _ => bad("expected percentile p in 0..=100"),
                }
            }
        }
        "histogram_bins" => match parse_histogram_bins_spec(&percent_decode(v), 1000, 1001, true) {
            Ok(spec) => pq.histogram_bins = Some(spec),
            Err(msg) => bad(msg),
        },
        "histogram_range" => match parse_histogram_range_spec(&percent_decode(v), false) {
            Ok(range) => pq.histogram_range = Some(range),
            Err(msg) => bad(msg),
        },
        "c" => {
            for tok in percent_decode(v)
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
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
        "datetime" => {
            if let Some(s) = decode_non_empty(v) {
                pq.datetime = Some(s.clone());
                pq.datetimes.push(s);
            }
        }
        "datetime_a" | "datetime_b" | "datetime_c" | "datetime_d" => match decode_non_empty(v) {
            Some(s) if validate_stac_datetime_range(&s) => match k {
                "datetime_a" => pq.datetime_a = Some(s),
                "datetime_b" => pq.datetime_b = Some(s),
                "datetime_c" => pq.datetime_c = Some(s),
                _ => pq.datetime_d = Some(s),
            },
            _ => bad("expected valid RFC3339 datetime or interval (e.g. 2025-07-01/2025-08-01)"),
        },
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
        "colormap_2d" => match percent_decode(v).parse() {
            Ok(name) => pq.colormap_2d = Some(name),
            Err(e) => bad(&format!("{e} (see /colorMaps2d)")),
        },
        "colormap_space" => match percent_decode(v).parse() {
            Ok(space) => pq.colormap_space = space,
            Err(e) => bad(&e.to_string()),
        },
        "uv_frame" => match percent_decode(v).parse() {
            Ok(frame) => pq.uv_frame = frame,
            Err(e) => bad(&e),
        },
        "group" => pq.zarr_group = Some(percent_decode(v)),
        "sel" => push_sel_spec(&mut pq.zarr_sel, &percent_decode(v)),
        "decode_times" => {
            set_bool(&mut pq.zarr_decode_times, v, &mut bad);
            if let Some(zp) = opts.zarr.as_deref_mut() {
                zp.decode_times = pq.zarr_decode_times;
            }
        }
        "show_times" => {
            if let Some(zp) = opts.zarr.as_deref_mut() {
                set_bool(&mut zp.show_times, v, &mut bad);
            }
        }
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
                percent_decode(v)
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string),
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
        "scan_limit" => match percent_decode(v).trim().parse::<usize>() {
            Ok(n) if n >= 1 => pq.scan_limit = Some(n),
            _ => bad("expected positive integer scan_limit"),
        },
        "tiff_compression" => match percent_decode(v).to_ascii_lowercase().as_str() {
            "none" => pq.tiff_compression = cogzilla_tiler::Compression::None,
            "deflate" | "zlib" => pq.tiff_compression = cogzilla_tiler::Compression::Deflate,
            "zstd" => pq.tiff_compression = cogzilla_tiler::Compression::Zstd,
            _ => bad("expected none, deflate, or zstd"),
        },
        "tiff_predictor" => match percent_decode(v).to_ascii_lowercase().as_str() {
            "auto" => pq.tiff_predictor = None,
            "1" | "none" => pq.tiff_predictor = Some(cogzilla_tiler::Predictor::None),
            "2" | "horizontal" => {
                pq.tiff_predictor = Some(cogzilla_tiler::Predictor::HorizontalInt)
            }
            "3" | "floating_point" | "fp" => {
                pq.tiff_predictor = Some(cogzilla_tiler::Predictor::FloatingPoint)
            }
            _ => bad("expected auto, 1 (none), 2 (horizontal), or 3 (floating_point)"),
        },
        "tiff_tile_size" => match parse_u32_like(&percent_decode(v)) {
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
mod tests;
