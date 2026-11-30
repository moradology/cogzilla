use super::*;

pub(super) fn parse_extended_param(k: &str, v: &str, pq: &mut ParsedQuery, pq_errors: &mut Vec<String>) {
    let mut bad = |what: &str| pq_errors.push(format!("invalid {k}={}: {what}", percent_decode(v)));
    match k {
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
                    "none" => pq.tiff_compression = cogzilla_kernel::geotiff::GeoTiffCompression::None,
                    "deflate" | "zlib" => {
                        pq.tiff_compression = cogzilla_kernel::geotiff::GeoTiffCompression::Deflate;
                    }
                    "zstd" => pq.tiff_compression = cogzilla_kernel::geotiff::GeoTiffCompression::Zstd,
                    _ => bad("expected none, deflate, or zstd"),
                }
            }
            "tiff_predictor" => {
                let dec = percent_decode(v).to_ascii_lowercase();
                match dec.as_str() {
                    "auto" => pq.tiff_predictor = cogzilla_kernel::geotiff::GeoTiffPredictor::Auto,
                    "1" | "none" => pq.tiff_predictor = cogzilla_kernel::geotiff::GeoTiffPredictor::None,
                    "2" | "horizontal" => {
                        pq.tiff_predictor = cogzilla_kernel::geotiff::GeoTiffPredictor::Horizontal;
                    }
                    "3" | "floating_point" | "fp" => {
                        pq.tiff_predictor = cogzilla_kernel::geotiff::GeoTiffPredictor::FloatingPoint;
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
