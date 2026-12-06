
use cogzilla_tiler::deps::kernel::ColormapName;
#[cfg(test)]
use cogzilla_tiler::deps::kernel::ResampleMode;
use cogzilla_tiler::deps::kernel::pixel_selection::Selection;
use crate::http::{algorithm_params, query_key};
use crate::http::parsing::{parse_bbox4, parse_u16_like, percent_decode, percent_decode_opts};
use crate::http::query::{PmTilesParams, QueryDialect, ZarrParams, apply_pmtiles_param, apply_zarr_param, push_sel_spec};
use crate::http::query::parse_ext::parse_extended_param;
use crate::http::query::types::{AssetEntry, ParsedQuery, QueryErrorKind, QueryParseError, parse_bool_encoded};
pub(super) fn set_bool(dst: &mut bool, v: &str, bad: &mut impl FnMut(&str)) {
    match parse_bool_encoded(v) {
        Some(b) => *dst = b,
        None => bad("expected boolean"),
    }
}

pub(super) fn set_opt_bool(dst: &mut Option<bool>, v: &str, bad: &mut impl FnMut(&str)) {
    match parse_bool_encoded(v) {
        Some(b) => *dst = Some(b),
        None => bad("expected boolean"),
    }
}

fn push_bidx_entry(map: &mut Vec<(String, Vec<u16>)>, name: &str, bands: &[u16]) {
    if let Some((_, existing)) = map.iter_mut().find(|(n, _)| n == name) {
        existing.extend_from_slice(bands);
    } else {
        map.push((name.to_string(), bands.to_vec()));
    }
}

fn parse_pos_u16s(s: &str, err: &str, bad: &mut impl FnMut(&str)) -> Vec<u16> {
    let mut out = Vec::new();
    for tok in s.split(',') {
        match tok.trim().parse::<u16>() {
            Ok(b) if b >= 1 => out.push(b),
            _ => bad(err),
        }
    }
    out
}

fn parse_f32_fin(v: &str) -> Option<f32> {
    v.parse::<f32>().ok().filter(|x| x.is_finite())
}

fn parse_f32_range(v: &str, lo: f32, hi: f32, err: &str, bad: &mut impl FnMut(&str)) -> Option<f32> {
    match parse_f32_fin(v) {
        Some(x) if (lo..=hi).contains(&x) => Some(x),
        _ => { bad(err); None }
    }
}

fn parse_u8_range(v: &str, lo: i64, hi: i64, err: &str, bad: &mut impl FnMut(&str)) -> Option<u8> {
    match v.parse::<i64>() {
        Ok(n) if (lo..=hi).contains(&n) => Some(n as u8),
        _ => { bad(err); None }
    }
}

fn new_parsed_query() -> ParsedQuery {
    let dem = cogzilla_tiler::algorithms::DemParams::default();
    ParsedQuery {
        urls: vec![], assets: vec![], asset_bidx: vec![], asset_exprs: vec![],
        asset_entries: vec![], asset_bidx_by_name: vec![], asset_math_stages: None,
        band_math_type: None, expr_op_budget: cogzilla_tiler::deps::kernel::ExprProgram::MAX_OPS,
        asset_as_band: false, bidx: vec![], rescale: vec![], colormap: ColormapName::Grayscale,
        custom_colormap_json: None, color_formula: None, resample: super::spec::DEFAULT_RESAMPLE,
        reproject: super::spec::DEFAULT_RESAMPLE, tile_size: 256, max_size: 1024, width: None,
        height: None, orientation_vertical: false, pixel_selection: Selection::First,
        quality_expr: None, use_epsg: false, percentiles: vec![], histogram_bins: None,
        histogram_edges: None, histogram_range: None, categorical: false, categories: vec![],
        area_weighted: true, webp_quality: None, jpeg_quality: 85, expr_raw: None, nodata: None, nodata_i64: None, nodata_u64: None,
        unscale: false, strict: false, return_mask: super::spec::DEFAULT_RETURN_MASK, return_geometry: true, zones_url: None,
        id_field: None, columns: None, shape_mask: true, buffer: 0.0, alg_buffer: None,
        coord_crs_3857: false, coord_crs: None, coord_crs_epsg: None, dst_crs: None,
        bounds_crs: None, bbox_crs: None, bbox_param: None, format_param: None, output_dtype: None, minzoom: None,
        maxzoom: None, tile_format: None, tile_scale: None, algorithm: None, azimuth: dem.azimuth,
        azimuth_param: dem.azimuth_param, altitude: dem.altitude, z_factor: dem.z_factor,
        blend_intensity: dem.blend_intensity, multidirectional: dem.multidirectional,
        curvature_kind: dem.curvature_kind, openness_kind: dem.openness_kind, radius: dem.radius,
        tpi_radius_m: dem.tpi_radius_m, dem_normalize: dem.dem_normalize,
        directions: dem.directions, penumbra_deg: dem.penumbra_deg, cast_shadows: dem.cast_shadows,
        ambient_svf: dem.ambient_svf, shadow_radius: dem.shadow_radius,
        threshold: cogzilla_tiler::algorithms::DEFAULT_BITONAL_THRESHOLD as f32,
        contour_increment: dem.contour_increment, contour_thickness: dem.contour_thickness,
        contour_minz: dem.contour_minz, contour_maxz: dem.contour_maxz, minz_opt: dem.minz_opt,
        nodata_height: dem.nodata_height,
        maxz_opt: dem.maxz_opt, speckle_window: cogzilla_tiler::algorithms::DEFAULT_SPECKLE_WINDOW,
        speckle_looks: cogzilla_tiler::algorithms::DEFAULT_SPECKLE_LOOKS as f32,
        speckle_to_db: cogzilla_tiler::algorithms::DEFAULT_SPECKLE_TO_DB,
        complex_mode: None, complex_mode_error: None, contour_increment_f64: None,
        contour_minz_f64: None, contour_maxz_f64: None, cast_dtype: None, algorithm_params: None,
        algorithm_error: None, algorithm_params_unread: None, colormap_explicit: false,
        colormap_name_set: false, colormap_type_linear: false, max_size_zero: false,
        zarr_variable: None, zarr_group: None, zarr_sel: vec![], zarr_decode_times: true,
        rpc_override: None, rpc_height: None, dem_url: None, rpc_height_offset: 0.0,
        datetime: None, collections: vec![], filter: None, filter_lang: None, scan_limit: None,
        sort_by_datetime: None, datetime_a: None, datetime_b: None, datetime_c: None,
        datetime_d: None, pixel_selection_a: None, pixel_selection_b: None,
        pixel_selection_c: None, pixel_selection_d: None, datetimes: vec![],
        tiff_compression: cogzilla_tiler::deps::tiff::Compression::None,
        tiff_predictor: None,
        tiff_tiled: false, tiff_tile_size: None, tiff_overviews: false, keys: vec![],
        errors: vec![],
    }
}

fn apply_algorithm_params_obj(
    pq: &mut ParsedQuery,
    obj: serde_json::Map<String, serde_json::Value>,
    bad: &mut impl FnMut(&str),
) {
    let number = |key: &str| algorithm_params::number(&obj, key).filter(|x| x.is_finite());
    let int_in = |key: &str, lo: f64, hi: f64| {
        number(key).filter(|x| x.fract() == 0.0 && (lo..=hi).contains(x))
    };
    if let Some(a) = number("azimuth") {
        pq.azimuth = (a as f32 - 90.0).rem_euclid(360.0);
        pq.azimuth_param = Some((a as f32).rem_euclid(360.0));
    }
    if let Some(a) = number("angle_altitude").or_else(|| number("altitude")).or_else(|| number("angle")) {
        pq.altitude = Some((a as f32).clamp(-90.0, 90.0));
    }
    if let Some(z) = number("z_exaggeration").or_else(|| number("z_factor")).or_else(|| number("zfactor")) {
        pq.z_factor = (z as f32).max(1e-6);
    }
    if let Some(t) = number("threshold") { pq.threshold = t as f32; }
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
        (pq.contour_minz, pq.minz_opt, pq.contour_minz_f64) = (x as f32, Some(x as f32), Some(x));
    }
    if let Some(b) = number("buffer").filter(|b| (0.0..=99.0).contains(b)) {
        pq.alg_buffer = Some(b as f32);
    }
    if let Some(x) = number("maxz") {
        (pq.contour_maxz, pq.maxz_opt, pq.contour_maxz_f64) = (x as f32, Some(x as f32), Some(x));
    }
    if let Some(b) = number("blend_intensity") { pq.blend_intensity = (b as f32).clamp(0.0, 1.0); }
    if let Some(m) = algorithm_params::boolean(&obj, "multidirectional") { pq.multidirectional = m; }
    if let Some(w) = int_in("window", 3.0, 15.0).filter(|w| (*w as i64) % 2 != 0) {
        pq.speckle_window = w as u8;
    }
    if let Some(l) = number("looks").or_else(|| number("enl")).filter(|l| (0.25..=256.0).contains(l)) {
        pq.speckle_looks = l as f32;
    }
    if let Some(db) = algorithm_params::boolean(&obj, "to_db") { pq.speckle_to_db = db; }
    if let Some(k) = algorithm_params::string(&obj, "kind") {
        if let Some(kind) = cogzilla_tiler::deps::raster::CurvatureKind::from_str_opt(k) { pq.curvature_kind = kind; }
        if let Some(okind) = cogzilla_tiler::deps::raster::OpennessKind::from_str_opt(k) { pq.openness_kind = okind; }
    }
    if let Some(r) = int_in("radius", 1.0, 64.0) { pq.radius = Some(r as u8); }
    if let Some(rm) = number("radius_m").filter(|rm| (1.0..=100_000.0).contains(rm)) {
        pq.tpi_radius_m = Some(rm as f32);
    }
    if let Some(norm) = algorithm_params::boolean(&obj, "normalize") { pq.dem_normalize = norm; }
    if let Some(d) = int_in("directions", 4.0, 32.0) { pq.directions = d as u8; }
    if let Some(p) = number("penumbra_deg").filter(|p| (0.0..=10.0).contains(p)) { pq.penumbra_deg = p as f32; }
    if let Some(cs) = algorithm_params::boolean(&obj, "cast_shadows") { pq.cast_shadows = cs; }
    if let Some(amb) = number("ambient_svf").filter(|a| (0.0..=1.0).contains(a)) { pq.ambient_svf = amb as f32; }
    if let Some(sr) = int_in("shadow_radius", 8.0, 64.0) { pq.shadow_radius = sr as u8; }
    if let Some(h) = number("nodata_height").filter(|h| (-99_999.0..=99_999.0).contains(h)) {
        pq.nodata_height = Some(h as f32);
    }
    pq.algorithm_params = Some(obj);
}

#[derive(Default)]
pub(super) struct ParseOpts<'a> {
    pub(super) dialect: QueryDialect,
    pub(super) zarr: Option<&'a mut ZarrParams>,
    pub(super) pmtiles: Option<&'a mut PmTilesParams>,
    #[cfg(feature = "pgstac")]
    pub(super) pairs_out: Option<&'a mut Vec<(String, String)>>,
    #[cfg(feature = "pgstac")]
    pub(super) normalize_numbers: bool,
    #[cfg(feature = "pgstac")]
    pub(super) normalized_query_out: Option<&'a mut Option<String>>,
}

pub(in crate::http) fn parse_query(q: Option<&str>) -> ParsedQuery {
    parse_query_with_opts(q, ParseOpts::default())
}

#[cfg(test)]
pub(super) fn parse_query_with_dialect(q: Option<&str>, dialect: QueryDialect) -> ParsedQuery {
    parse_query_with_opts(q, ParseOpts { dialect, ..ParseOpts::default() })
}

enum AlgorithmParamsOutcome {
    Object,
    NonObject,
    Unreadable(String),
}

struct AlgParamsState {
    remaining: usize,
    outcome: Option<AlgorithmParamsOutcome>,
}

pub(super) fn parse_query_with_opts(q: Option<&str>, mut opts: ParseOpts<'_>) -> ParsedQuery {
    let mut pq = new_parsed_query();
    let Some(q) = q else { return pq };
    let mut pq_errors: Vec<QueryParseError> = Vec::new();
    let mut alg_params = AlgParamsState {
        remaining: q
            .split('&')
            .filter(|s| !s.is_empty())
            .filter(|pair| {
                pair.split_once('=')
                    .is_some_and(|(raw_k, _)| query_key(raw_k) == "algorithm_params")
            })
            .count(),
        outcome: None,
    };
    #[cfg(feature = "pgstac")]
    if opts.normalize_numbers {
        let mut changed = false;
        let mut kept: Vec<std::borrow::Cow<'_, str>> = Vec::new();
        for raw_part in q.split('&') {
            match super::dialect::normalize_pgstac_part(raw_part) {
                None => {
                    changed = true;
                }
                Some(effective) => {
                    if matches!(effective, std::borrow::Cow::Owned(_)) {
                        changed = true;
                    }
                    if !effective.is_empty() {
                        parse_single_part(effective.as_ref(), &mut pq, &mut pq_errors, &mut opts, &mut alg_params);
                    }
                    kept.push(effective);
                }
            }
        }
        if changed && let Some(out) = opts.normalized_query_out.as_deref_mut() {
            *out = Some(kept.join("&"));
        }
    } else {
        for pair in q.split('&').filter(|s| !s.is_empty()) {
            parse_single_part(pair, &mut pq, &mut pq_errors, &mut opts, &mut alg_params);
        }
    }
    #[cfg(not(feature = "pgstac"))]
    for pair in q.split('&').filter(|s| !s.is_empty()) {
        parse_single_part(pair, &mut pq, &mut pq_errors, &mut opts, &mut alg_params);
    }
    finalize_parsed_query(&mut pq, pq_errors, alg_params.outcome);
    pq
}

fn parse_single_part(
    pair: &str,
    pq: &mut ParsedQuery,
    pq_errors: &mut Vec<QueryParseError>,
    opts: &mut ParseOpts<'_>,
    alg_params: &mut AlgParamsState,
) {
        let kv = pair.split_once('=');
        let (raw_k, v) = kv.unwrap_or((pair, ""));
        #[cfg(feature = "pgstac")]
        if let Some(pairs) = opts.pairs_out.as_deref_mut() {
            pairs.push((percent_decode(raw_k), percent_decode(v)));
        }
        let k = query_key(raw_k);
        let k = k.as_ref();
        if let Some(zp) = opts.zarr.as_deref_mut() {
            apply_zarr_param(zp, k, v);
        }
        if let Some(pp) = opts.pmtiles.as_deref_mut() {
            apply_pmtiles_param(pp, k, v);
        }
        if kv.is_none() {
            return;
        }
        let dialect = opts.dialect;
        pq.keys.push(k.to_string());
        let mut bad = |what: &str| {
            pq_errors.push(QueryParseError::invalid_value(
                k.to_string(),
                format!("invalid {k}={}: {what}", percent_decode(v)),
            ));
        };
        match k {
            "url" => pq.urls.push(percent_decode(v)),
            "assets" => {
                let dec = percent_decode_opts(v, false);
                if dec.contains('|') {
                    let mut parts = dec.split('|');
                    let asset_name = parts.next().map(str::trim).unwrap_or("");
                    let (mut parsed, mut entry_bands, mut entry_expr) = (Vec::new(), None, None);
                    let (mut entry_variable, mut entry_group, mut entry_sel) = (None, None, Vec::new());
                    for opt in parts {
                        if let Some(s) = opt.strip_prefix("bidx=").or_else(|| opt.strip_prefix("indexes=")) {
                            let mut bad_bidx = |what: &str| {
                                pq_errors.push(QueryParseError::with_kind(
                                    "assets",
                                    QueryErrorKind::InvalidAssetBidx,
                                    format!("invalid {k}={}: {what}", percent_decode(v)),
                                ));
                            };
                            let these = parse_pos_u16s(s, "expected positive integer band indices in |bidx=", &mut bad_bidx);
                            parsed.extend_from_slice(&these);
                            entry_bands = Some(these);
                        } else if let Some(s) = opt.strip_prefix("expression=") {
                            let s = s.trim();
                            if !s.is_empty() { entry_expr = Some(s); }
                        } else if let Some(s) = opt.strip_prefix("variable=") {
                            let s = s.trim();
                            if s.is_empty() {
                                pq_errors.push(QueryParseError::invalid_value(
                                    "assets",
                                    format!("invalid {k}={}: expected variable name in |variable=", percent_decode(v)),
                                ));
                            } else {
                                entry_variable = Some(s.to_string());
                            }
                        } else if let Some(s) = opt.strip_prefix("group=") {
                            entry_group = Some(s.trim().to_string());
                        } else if let Some(s) = opt.strip_prefix("sel=") {
                            let s = s.trim();
                            if s.is_empty() {
                                pq_errors.push(QueryParseError::invalid_value(
                                    "assets",
                                    format!("invalid {k}={}: expected dim=value in |sel=", percent_decode(v)),
                                ));
                            } else {
                                push_sel_spec(&mut entry_sel, s);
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
                        if let Some(expr_str) = entry_expr {
                            pq.asset_exprs.push((asset_name.to_string(), expr_str.to_string()));
                        }
                        if !parsed.is_empty() {
                            push_bidx_entry(&mut pq.asset_bidx, asset_name, &parsed);
                        }
                    }
                } else {
                    for a in dec.split(',').filter(|a| !a.is_empty()) {
                        pq.assets.push(a.to_string());
                        pq.asset_entries.push(AssetEntry { name: a.to_string(), listed: true, ..AssetEntry::default() });
                    }
                }
            }
            "asset_bidx" => {
                let dec = percent_decode(v);
                if let Some((name, bidx_str)) = dec.split_once('|') {
                    let name = name.trim();
                    let parsed = parse_pos_u16s(bidx_str, "expected positive integer band indices in asset_bidx", &mut bad);
                    if !name.is_empty() {
                        if !pq.assets.iter().any(|a| a == name) {
                            pq.assets.push(name.to_string());
                            pq.asset_entries.push(AssetEntry { name: name.to_string(), ..AssetEntry::default() });
                        }
                        if !parsed.is_empty() {
                            push_bidx_entry(&mut pq.asset_bidx_by_name, name, &parsed);
                            push_bidx_entry(&mut pq.asset_bidx, name, &parsed);
                        }
                    }
                } else {
                    bad("expected asset_bidx=name|1,2,3");
                }
            }
            "asset_as_band" => set_bool(&mut pq.asset_as_band, v, &mut bad),
            "multidirectional" => set_bool(&mut pq.multidirectional, v, &mut bad),
            "normalize" => set_bool(&mut pq.dem_normalize, v, &mut bad),
            "cast_shadows" => set_bool(&mut pq.cast_shadows, v, &mut bad),
            "format" | "f" => pq.format_param = Some(super::types::decode_format_alias(v)),
            "output_dtype" => pq.output_dtype = Some(v.to_owned()),
            "bbox" => match parse_bbox4(&percent_decode(v)) {
                Some((b, None)) => pq.bbox_param = Some(b),
                _ => bad("expected bbox=minx,miny,maxx,maxy"),
            },
            "algorithm" => pq.algorithm = Some(percent_decode(v).to_ascii_lowercase()),
            "algorithm_params" => {
                alg_params.remaining = alg_params.remaining.saturating_sub(1);
                if alg_params.remaining == 0 {
                    let dec = percent_decode(v);
                    alg_params.outcome = Some(match serde_json::from_str::<serde_json::Value>(&dec) {
                        Ok(serde_json::Value::Object(obj)) => {
                            apply_algorithm_params_obj(pq, obj, &mut bad);
                            AlgorithmParamsOutcome::Object
                        }
                        Ok(_) => AlgorithmParamsOutcome::NonObject,
                        Err(_) => AlgorithmParamsOutcome::Unreadable(dec),
                    });
                }
            }
            "azimuth" => match parse_f32_fin(v) {
                Some(a) => { pq.azimuth = a; pq.azimuth_param = None; }
                None => bad("expected a finite number"),
            },
            "altitude" | "angle" | "angle_altitude" => match parse_f32_fin(v) {
                Some(a) => pq.altitude = Some(a.clamp(-90.0, 90.0)),
                None => bad("expected a finite number"),
            },
            "z_factor" | "zfactor" => match parse_f32_fin(v) {
                Some(z) => pq.z_factor = z.max(1e-6),
                None => bad("expected a finite number"),
            },
            "blend_intensity" => match parse_f32_fin(v) {
                Some(b) => pq.blend_intensity = b.clamp(0.0, 1.0),
                None => bad("expected a finite number"),
            },
            "kind" => {
                let dec = percent_decode(v).to_ascii_lowercase();
                if let Some(kind) = cogzilla_tiler::deps::raster::CurvatureKind::from_str_opt(&dec) {
                    pq.curvature_kind = kind;
                } else if let Some(okind) = cogzilla_tiler::deps::raster::OpennessKind::from_str_opt(&dec) {
                    pq.openness_kind = okind;
                } else {
                    bad("expected one of mean, profile, planform, tangential, gaussian, positive, negative");
                }
            }
            "radius" => if let Some(r) = parse_u8_range(v, 1, 64, "expected an integer between 1 and 64", &mut bad) {
                pq.radius = Some(r);
            },
            "radius_m" => if let Some(rm) = parse_f32_range(v, 1.0, 100_000.0, "expected a finite number between 1 and 100000", &mut bad) {
                pq.tpi_radius_m = Some(rm);
            },
            "directions" => if let Some(d) = parse_u8_range(v, 4, 32, "expected an integer between 4 and 32", &mut bad) {
                pq.directions = d;
            },
            "shadow_radius" => if let Some(r) = parse_u8_range(v, 8, 64, "expected an integer between 8 and 64", &mut bad) {
                pq.shadow_radius = r;
            },
            "penumbra_deg" => if let Some(p) = parse_f32_range(v, 0.0, 10.0, "expected a finite number between 0 and 10", &mut bad) {
                pq.penumbra_deg = p;
            },
            "ambient_svf" => if let Some(a) = parse_f32_range(v, 0.0, 1.0, "expected a finite number between 0 and 1", &mut bad) {
                pq.ambient_svf = a;
            },
            "complex_mode" => {
                let dec = percent_decode(v);
                match cogzilla_tiler::deps::raster::ComplexMode::from_str_opt(&dec) {
                    Some(m) => { pq.complex_mode = Some(m); pq.complex_mode_error = None; }
                    None => {
                        let msg = format!(
                            "unsupported complex_mode '{dec}' (expected one of: amplitude, intensity, db, phase, real, imag, coherence)"
                        );
                        pq.complex_mode_error = Some(msg.clone());
                        bad(&msg);
                    }
                }
            }
            "increment" => match percent_decode(v).trim().parse::<f64>() {
                Ok(x) if x.is_finite() && x > 0.0 => {
                    pq.contour_increment = x as f32;
                    pq.contour_increment_f64 = Some(x);
                }
                _ => bad("expected finite contour increment > 0"),
            },
            "minz" | "maxz" => match percent_decode(v).trim().parse::<f64>() {
                Ok(x) if x.is_finite() => if k == "minz" {
                    pq.contour_minz = x as f32;
                    pq.contour_minz_f64 = Some(x);
                } else {
                    pq.contour_maxz = x as f32;
                    pq.contour_maxz_f64 = Some(x);
                },
                _ => bad("expected finite number"),
            },
            "bidx" | "indexes" => {
                for part in percent_decode(v).split(',') {
                    let wide = part
                        .trim()
                        .parse::<u64>()
                        .ok()
                        .or_else(|| crate::http::parsing::parse_u32_like(part).map(u64::from));
                    match parse_u16_like(part) {
                        Some(0) => bad("band indices are 1-based (>= 1)"),
                        Some(b) => {
                            pq.bidx.push(b);
                            if let Some(zp) = opts.zarr.as_deref_mut() {
                                zp.bidx.push(u64::from(b));
                            }
                        }
                        None => match (opts.zarr.as_deref_mut(), wide) {
                            (Some(zp), Some(b)) if b >= 1 => zp.bidx.push(b),
                            _ => bad("expected band numbers"),
                        },
                    }
                }
            }
            _ => parse_extended_param(k, v, dialect, pq, pq_errors),
        }
}

fn finalize_parsed_query(
    pq: &mut ParsedQuery,
    pq_errors: Vec<QueryParseError>,
    alg_params_outcome: Option<AlgorithmParamsOutcome>,
) {
    if pq.colormap_name_set {
        pq.custom_colormap_json = None;
    }
    if pq.buffer > 0.0
        && let Some(default_crop) = pq
            .algorithm
            .as_deref()
            .and_then(cogzilla_tiler::algorithms::lookup_algorithm)
            .and_then(|def| def.dem_margin)
    {
        let crop = pq.alg_buffer.unwrap_or(default_crop).min(pq.buffer);
        pq.buffer = (pq.buffer - crop).max(0.0);
    }
    match alg_params_outcome {
        Some(AlgorithmParamsOutcome::Object) => {
            if let (Some(alg), Some(params)) = (pq.algorithm.as_deref(), pq.algorithm_params.as_ref()) {
                pq.algorithm_error = algorithm_params::check(alg, params).err();
            }
        }
        Some(AlgorithmParamsOutcome::NonObject) => {
            if pq.algorithm.is_some() {
                pq.algorithm_error = Some("algorithm_params should be a JSON object".into());
            }
        }
        Some(AlgorithmParamsOutcome::Unreadable(raw)) => {
            pq.algorithm_params_unread = Some(raw);
        }
        None => {}
    }
    if pq.algorithm_error.is_none()
        && pq.algorithm_params_unread.is_none()
        && let (Some(alg), Some(r)) = (pq.algorithm.as_deref(), pq.radius)
        && let Some(def) = cogzilla_tiler::algorithms::lookup_algorithm(alg)
        && let Some(pdef) = def.params.iter().find(|p| p.name == "radius")
        && (f64::from(r) < pdef.min || f64::from(r) > pdef.max)
    {
        pq.algorithm_error = Some(format!(
            "radius {r} out of range {}..={} for algorithm '{}'",
            pdef.min as i64, pdef.max as i64, def.name
        ));
    }
    pq.errors = pq_errors;
}

#[cfg(test)]
mod tests;
