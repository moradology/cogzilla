use super::*;

pub(in crate::http) fn parse_query(q: Option<&str>) -> ParsedQuery {
    let mut pq = ParsedQuery {
        urls: Vec::new(),
        assets: Vec::new(),
        asset_bidx: Vec::new(),
        asset_exprs: Vec::new(),
        asset_entries: Vec::new(),
        asset_bidx_by_name: Vec::new(),
        asset_math_stages: None,
        band_math_type: None,
        expr_op_budget: cogzilla_kernel::ExprProgram::MAX_OPS,
        asset_as_band: false,
        bidx: Vec::new(),
        rescale: Vec::new(),
        colormap: ColormapName::Grayscale,
        custom_colormap_json: None,
        color_formula: None,
        resample: ResampleMode::Nearest,
        reproject: ResampleMode::Nearest,
        tile_size: 256,
        max_size: 1024,
        width: None,
        height: None,
        orientation_vertical: false,
        pixel_selection: Selection::First,
        quality_expr: None,
        use_epsg: false,
        percentiles: Vec::new(),
        histogram_bins: None,
        histogram_edges: None,
        histogram_range: None,
        categorical: false,
        categories: Vec::new(),
        area_weighted: true,
        webp_quality: None,
        jpeg_quality: 85,
        expr_raw: None,
        nodata: None,
        unscale: false,
        strict: false,
        return_mask: true,
        return_geometry: true,
        zones_url: None,
        id_field: None,
        columns: None,
        shape_mask: true,
        buffer: 0.0,
        alg_buffer: None,
        coord_crs_3857: false,
        coord_crs: None,
        coord_crs_epsg: None,
        dst_crs: None,
        bounds_crs: None,
        bbox_crs: None,
        bbox_param: None,
        format_param: None,
        minzoom: None,
        maxzoom: None,
        tile_format: None,
        tile_scale: None,
        algorithm: None,
        azimuth: 315.0,
        azimuth_param: None,
        altitude: None,
        z_factor: 1.0,
        blend_intensity: 0.6,
        multidirectional: false,
        curvature_kind: cogzilla_raster::CurvatureKind::Mean,
        openness_kind: cogzilla_raster::OpennessKind::Positive,
        radius: None,
        tpi_radius_m: None,
        dem_normalize: false,
        directions: 8,
        penumbra_deg: 0.53,
        cast_shadows: false,
        ambient_svf: 0.0,
        shadow_radius: 32,
        threshold: 127.0,
        contour_increment: 35.0,
        contour_thickness: 1,
        contour_minz: -12000.0,
        contour_maxz: 8000.0,
        minz_opt: None,
        maxz_opt: None,
        speckle_window: 7,
        speckle_looks: 1.0,
        speckle_to_db: false,
        complex_mode: None,
        complex_mode_error: None,
        contour_increment_f64: None,
        contour_minz_f64: None,
        contour_maxz_f64: None,
        cast_dtype: None,
        algorithm_params: None,
        algorithm_error: None,
        algorithm_params_unread: None,
        colormap_explicit: false,
        colormap_name_set: false,
        colormap_type_linear: false,
        max_size_zero: false,
        zarr_variable: None,
        zarr_group: None,
        zarr_sel: Vec::new(),
        zarr_decode_times: true,
        rpc_override: None,
        rpc_height: None,
        dem_url: None,
        rpc_height_offset: 0.0,
        datetime: None,
        collections: Vec::new(),
        filter: None,
        filter_lang: None,
        scan_limit: None,
        sort_by_datetime: None,
        datetime_a: None,
        datetime_b: None,
        datetime_c: None,
        datetime_d: None,
        pixel_selection_a: None,
        pixel_selection_b: None,
        pixel_selection_c: None,
        pixel_selection_d: None,
        datetimes: Vec::new(),
        tiff_compression: cogzilla_kernel::geotiff::GeoTiffCompression::None,
        tiff_predictor: cogzilla_kernel::geotiff::GeoTiffPredictor::Auto,
        tiff_tiled: false,
        tiff_tile_size: None,
        tiff_overviews: false,
        keys: Vec::new(),
        errors: Vec::new(),
    };
    let Some(q) = q else { return pq };
    let mut pq_errors: Vec<String> = Vec::new();
    for pair in q.split('&') {
        if pair.is_empty() {
            continue;
        }
        let Some((k, v)) = pair.split_once('=') else {
            continue;
        };
        let k = query_key(k);
        let k = k.as_ref();
        pq.keys.push(k.to_string());
        let mut bad = |what: &str| pq_errors.push(format!("invalid {k}={}: {what}", percent_decode(v)));
        match k {
            // Decode `+` as space per `application/x-www-form-urlencoded` so standard HTTP clients
            // (`httpx`, `requests`, `urllib.parse.urlencode`) work on paths with spaces; literal `+`
            // is sent as `%2B`.
            "url" => pq.urls.push(percent_decode(v)),
            "assets" => {
                // Preserve literal `+` in per-asset expressions (`assets=red|expression=b1+1`).
                let dec = percent_decode_opts(v, false);
                if dec.contains('|') {
                    // TiTiler `assets=name|bidx=1,2,3`, `assets=name|indexes=1,2,3`, or `assets=name|expression=b1*2`
                    let mut parts = dec.split('|');
                    let asset_name = parts.next().map(str::trim).unwrap_or("");
                    let mut parsed = Vec::new();
                    let mut entry_bands: Option<Vec<u16>> = None;
                    let mut entry_expr: Option<&str> = None;
                    let mut entry_variable: Option<String> = None;
                    let mut entry_group: Option<String> = None;
                    let mut entry_sel: Vec<String> = Vec::new();
                    for opt in parts {
                        if let Some(bidx_str) = opt
                            .strip_prefix("bidx=")
                            .or_else(|| opt.strip_prefix("indexes="))
                        {
                            let mut these = Vec::new();
                            for tok in bidx_str.split(',') {
                                match tok.trim().parse::<u16>() {
                                    Ok(b) if b >= 1 => these.push(b),
                                    _ => bad("expected positive integer band indices in |bidx="),
                                }
                            }
                            parsed.extend_from_slice(&these);
                            entry_bands = Some(these);
                        } else if let Some(expr_str) = opt.strip_prefix("expression=") {
                            let expr_str = expr_str.trim();
                            if !expr_str.is_empty() {
                                entry_expr = Some(expr_str);
                            }
                        } else if let Some(var_str) = opt.strip_prefix("variable=") {
                            let var_str = var_str.trim();
                            if var_str.is_empty() {
                                bad("expected variable name in |variable=");
                            } else {
                                entry_variable = Some(var_str.to_string());
                            }
                        } else if let Some(grp_str) = opt.strip_prefix("group=") {
                            entry_group = Some(grp_str.trim().to_string());
                        } else if let Some(sel_str) = opt.strip_prefix("sel=") {
                            let sel_str = sel_str.trim();
                            if sel_str.is_empty() {
                                bad("expected dim=value in |sel=");
                            } else {
                                push_sel_spec(&mut entry_sel, sel_str);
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
                    }
                    // One per `assets=` entry, the last `|expression=` of it: an asset asked
                    // for twice keeps both.
                    if let Some(expr_str) = entry_expr.filter(|_| !asset_name.is_empty()) {
                        pq.asset_exprs.push((asset_name.to_string(), expr_str.to_string()));
                    }
                    if !asset_name.is_empty() && !parsed.is_empty() {
                        if let Some((_, existing)) =
                            pq.asset_bidx.iter_mut().find(|(n, _)| n == asset_name)
                        {
                            existing.extend(parsed);
                        } else {
                            pq.asset_bidx.push((asset_name.to_string(), parsed));
                        }
                    }
                } else {
                    for a in dec.split(',') {
                        if !a.is_empty() {
                            pq.assets.push(a.to_string());
                            pq.asset_entries.push(AssetEntry { name: a.to_string(), listed: true, ..AssetEntry::default() });
                        }
                    }
                }
            }
            "asset_bidx" => {
                let dec = percent_decode(v);
                if let Some((name, bidx_str)) = dec.split_once('|') {
                    let name = name.trim();
                    let mut parsed = Vec::new();
                    for tok in bidx_str.split(',') {
                        match tok.trim().parse::<u16>() {
                            Ok(b) if b >= 1 => parsed.push(b),
                            _ => bad("expected positive integer band indices in asset_bidx"),
                        }
                    }
                    if !name.is_empty() {
                        if !pq.assets.iter().any(|a| a == name) {
                            pq.assets.push(name.to_string());
                            pq.asset_entries.push(AssetEntry { name: name.to_string(), ..AssetEntry::default() });
                        }
                        if !parsed.is_empty() {
                            match pq.asset_bidx_by_name.iter_mut().find(|(n, _)| n == name) {
                                Some((_, existing)) => existing.extend_from_slice(&parsed),
                                None => pq.asset_bidx_by_name.push((name.to_string(), parsed.clone())),
                            }
                        }
                        if !parsed.is_empty() {
                            if let Some((_, existing)) =
                                pq.asset_bidx.iter_mut().find(|(n, _)| n == name)
                            {
                                existing.extend(parsed);
                            } else {
                                pq.asset_bidx.push((name.to_string(), parsed));
                            }
                        }
                    }
                } else {
                    bad("expected asset_bidx=name|1,2,3");
                }
            }
            "asset_as_band" => match parse_bool_encoded(v) {
                Some(b) => pq.asset_as_band = b,
                None => bad("expected boolean"),
            },
            "format" | "f" => pq.format_param = Some(percent_decode(v).to_ascii_lowercase()),
            "bbox" => {
                let dec = percent_decode(v);
                if let Some((b, None)) = parse_bbox4(&dec) {
                    pq.bbox_param = Some(b);
                } else {
                    bad("expected bbox=minx,miny,maxx,maxy");
                }
            }
            "algorithm" => pq.algorithm = Some(percent_decode(v).to_ascii_lowercase()),
            "algorithm_params" => {
                let dec = percent_decode(v);
                match serde_json::from_str::<serde_json::Value>(&dec) {
                    Ok(serde_json::Value::Object(obj)) => {
                        // Read as pydantic's lax mode reads them (`"45"`, `true`); what the
                        // algorithm's model refuses is answered once the algorithm is known
                        // (`algorithm_error`), and a value refused here is not taken.
                        let number = |key: &str| algorithm_params::number(&obj, key).filter(|x| x.is_finite());
                        if let Some(a) = number("azimuth") {
                            // TiTiler's HillShade uses a 90°-rotated azimuth convention
                            // (default 45° == compass 315°); convert to compass degrees
                            // while preserving cogzilla's native `?azimuth=` compass param
                            // and raw compass `azimuth_param` for `shadows`.
                            pq.azimuth = (a as f32 - 90.0).rem_euclid(360.0);
                            pq.azimuth_param = Some((a as f32).rem_euclid(360.0));
                        }
                        if let Some(a) = number("angle_altitude").or_else(|| number("altitude")).or_else(|| number("angle")) {
                            pq.altitude = Some((a as f32).clamp(-90.0, 90.0));
                        }
                        if let Some(z) = number("z_exaggeration").or_else(|| number("z_factor")).or_else(|| number("zfactor")) {
                            pq.z_factor = (z as f32).max(1e-6);
                        }
                        if let Some(t) = number("threshold") {
                            pq.threshold = t as f32;
                        }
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
                            pq.contour_minz = x as f32;
                            pq.minz_opt = Some(x as f32);
                            pq.contour_minz_f64 = Some(x);
                        }
                        if let Some(b) = number("buffer").filter(|b| (0.0..=99.0).contains(b)) {
                            pq.alg_buffer = Some(b as f32);
                        }
                        if let Some(x) = number("maxz") {
                            pq.contour_maxz = x as f32;
                            pq.maxz_opt = Some(x as f32);
                            pq.contour_maxz_f64 = Some(x);
                        }
                        if let Some(b) = number("blend_intensity") {
                            pq.blend_intensity = (b as f32).clamp(0.0, 1.0);
                        }
                        if let Some(m) = algorithm_params::boolean(&obj, "multidirectional") {
                            pq.multidirectional = m;
                        }
                        if let Some(w) = number("window")
                            .filter(|w| w.fract() == 0.0 && (3.0..=15.0).contains(w) && (*w as i64) % 2 != 0)
                        {
                            pq.speckle_window = w as u8;
                        }
                        if let Some(l) = number("looks")
                            .or_else(|| number("enl"))
                            .filter(|l| (0.25..=256.0).contains(l))
                        {
                            pq.speckle_looks = l as f32;
                        }
                        if let Some(db) = algorithm_params::boolean(&obj, "to_db") {
                            pq.speckle_to_db = db;
                        }
                        if let Some(k) = algorithm_params::string(&obj, "kind") {
                            if let Some(kind) = cogzilla_raster::CurvatureKind::from_str_opt(k) {
                                pq.curvature_kind = kind;
                            }
                            if let Some(okind) = cogzilla_raster::OpennessKind::from_str_opt(k) {
                                pq.openness_kind = okind;
                            }
                        }
                        if let Some(r) = number("radius").filter(|r| r.fract() == 0.0 && (1.0..=64.0).contains(r)) {
                            pq.radius = Some(r as u8);
                        }
                        if let Some(rm) = number("radius_m").filter(|rm| rm.is_finite() && (1.0..=100_000.0).contains(rm)) {
                            pq.tpi_radius_m = Some(rm as f32);
                        }
                        if let Some(norm) = algorithm_params::boolean(&obj, "normalize") {
                            pq.dem_normalize = norm;
                        }
                        if let Some(d) = number("directions").filter(|d| d.fract() == 0.0 && (4.0..=32.0).contains(d)) {
                            pq.directions = d as u8;
                        }
                        if let Some(p) = number("penumbra_deg").filter(|p| (0.0..=10.0).contains(p)) {
                            pq.penumbra_deg = p as f32;
                        }
                        if let Some(cs) = algorithm_params::boolean(&obj, "cast_shadows") {
                            pq.cast_shadows = cs;
                        }
                        if let Some(amb) = number("ambient_svf").filter(|a| (0.0..=1.0).contains(a)) {
                            pq.ambient_svf = amb as f32;
                        }
                        if let Some(sr) = number("shadow_radius").filter(|r| r.fract() == 0.0 && (8.0..=64.0).contains(r)) {
                            pq.shadow_radius = sr as u8;
                        }
                        pq.algorithm_params = Some(obj);
                    }
                    // Not a mapping: TiTiler fails with a 500 there, and a 400 says why here.
                    Ok(_) => pq.algorithm_error = Some("algorithm_params should be a JSON object".into()),
                    // Answered only where an algorithm is applied, as FastAPI's dependency is.
                    Err(_) => pq.algorithm_params_unread = Some(dec),
                }
            }
            "azimuth" => {
                if let Ok(a) = v.parse::<f32>()
                    && a.is_finite()
                {
                    pq.azimuth = a;
                    pq.azimuth_param = None;
                } else {
                    bad("expected a finite number");
                }
            }
            "altitude" | "angle" | "angle_altitude" => {
                if let Ok(a) = v.parse::<f32>()
                    && a.is_finite()
                {
                    pq.altitude = Some(a.clamp(-90.0, 90.0));
                } else {
                    bad("expected a finite number");
                }
            }
            "z_factor" | "zfactor" => {
                if let Ok(z) = v.parse::<f32>()
                    && z.is_finite()
                {
                    pq.z_factor = z.max(1e-6);
                } else {
                    bad("expected a finite number");
                }
            }
            "blend_intensity" => {
                if let Ok(b) = v.parse::<f32>()
                    && b.is_finite()
                {
                    pq.blend_intensity = b.clamp(0.0, 1.0);
                } else {
                    bad("expected a finite number");
                }
            }
            "multidirectional" => match parse_bool_encoded(v) {
                Some(b) => pq.multidirectional = b,
                None => bad("expected boolean"),
            },
            "kind" => {
                let dec = percent_decode(v).to_ascii_lowercase();
                if let Some(kind) = cogzilla_raster::CurvatureKind::from_str_opt(&dec) {
                    pq.curvature_kind = kind;
                } else if let Some(okind) = cogzilla_raster::OpennessKind::from_str_opt(&dec) {
                    pq.openness_kind = okind;
                } else {
                    bad("expected one of mean, profile, planform, tangential, gaussian, positive, negative");
                }
            }
            "radius" => {
                if let Ok(r) = v.parse::<i64>()
                    && (1..=64).contains(&r)
                {
                    pq.radius = Some(r as u8);
                } else {
                    bad("expected an integer between 1 and 64");
                }
            }
            "radius_m" => {
                if let Ok(rm) = v.parse::<f32>()
                    && rm.is_finite()
                    && (1.0..=100_000.0).contains(&rm)
                {
                    pq.tpi_radius_m = Some(rm);
                } else {
                    bad("expected a finite number between 1 and 100000");
                }
            }
            "normalize" => match parse_bool_encoded(v) {
                Some(b) => pq.dem_normalize = b,
                None => bad("expected boolean"),
            },
            "complex_mode" => {
                let dec = percent_decode(v);
                match cogzilla_raster::ComplexMode::from_str_opt(&dec) {
                    Some(m) => {
                        pq.complex_mode = Some(m);
                        pq.complex_mode_error = None;
                    }
                    None => {
                        let msg = format!(
                            "unsupported complex_mode '{dec}' (expected one of: amplitude, intensity, db, phase, real, imag, coherence)"
                        );
                        pq.complex_mode_error = Some(msg.clone());
                        bad(&msg);
                    }
                }
            }
            "directions" => {
                if let Ok(d) = v.parse::<i64>()
                    && (4..=32).contains(&d)
                {
                    pq.directions = d as u8;
                } else {
                    bad("expected an integer between 4 and 32");
                }
            }
            "penumbra_deg" => {
                if let Ok(p) = v.parse::<f32>()
                    && p.is_finite()
                    && (0.0..=10.0).contains(&p)
                {
                    pq.penumbra_deg = p;
                } else {
                    bad("expected a finite number between 0 and 10");
                }
            }
            "cast_shadows" => match parse_bool_encoded(v) {
                Some(b) => pq.cast_shadows = b,
                None => bad("expected boolean"),
            },
            "ambient_svf" => {
                if let Ok(a) = v.parse::<f32>()
                    && a.is_finite()
                    && (0.0..=1.0).contains(&a)
                {
                    pq.ambient_svf = a;
                } else {
                    bad("expected a finite number between 0 and 1");
                }
            }
            "shadow_radius" => {
                if let Ok(r) = v.parse::<i64>()
                    && (8..=64).contains(&r)
                {
                    pq.shadow_radius = r as u8;
                } else {
                    bad("expected an integer between 8 and 64");
                }
            }
            "increment" => {
                if let Ok(x) = percent_decode(v).trim().parse::<f64>()
                    && x.is_finite()
                    && x > 0.0
                {
                    pq.contour_increment = x as f32;
                    pq.contour_increment_f64 = Some(x);
                } else {
                    bad("expected finite contour increment > 0");
                }
            }
            "minz" => {
                if let Ok(x) = percent_decode(v).trim().parse::<f64>()
                    && x.is_finite()
                {
                    pq.contour_minz = x as f32;
                    pq.contour_minz_f64 = Some(x);
                } else {
                    bad("expected finite number");
                }
            }
            "maxz" => {
                if let Ok(x) = percent_decode(v).trim().parse::<f64>()
                    && x.is_finite()
                {
                    pq.contour_maxz = x as f32;
                    pq.contour_maxz_f64 = Some(x);
                } else {
                    bad("expected finite number");
                }
            }
            "bidx" | "indexes" => {
                for part in percent_decode(v).split(',') {
                    match parse_u16_like(part) {
                        Some(0) => bad("band indices are 1-based (>= 1)"),
                        Some(b) => pq.bidx.push(b),
                        None => bad("expected band numbers"),
                    }
                }
            }
            _ => parse_extended_param(k, v, &mut pq, &mut pq_errors),
        }
    }
    // TiTiler precedence: colormap_name wins over inline JSON colormap when both are supplied.
    if pq.colormap_name_set {
        pq.custom_colormap_json = None;
    }
    // DEM stencil algorithms (`hillshade`, `slope`, `aspect`, default buffer 3) crop
    // `algorithm_params.buffer` back out of the buffered input tile; since cogzilla's stencil
    // already fetches its own neighbour halo seamlessly, subtract that crop from `pq.buffer`
    // so `?algorithm={hillshade,slope,aspect}&buffer=3` all return 256×256 consistently (#623).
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
    match (pq.algorithm.as_deref(), pq.algorithm_params.as_ref()) {
        (Some(alg), Some(params)) => pq.algorithm_error = algorithm_params::check(alg, params).err(),
        // Without an algorithm its parameters are not read, whatever they are.
        (None, _) => pq.algorithm_error = None,
        _ => {}
    }
    if pq.algorithm_error.is_none()
        && let (Some(alg), Some(r)) = (pq.algorithm.as_deref(), pq.radius)
        && let Some(def) = cogzilla_tiler::algorithms::lookup_algorithm(alg)
        && let Some(pdef) = def.params.iter().find(|p| p.name == "radius")
    {
        let rf = f64::from(r);
        if rf < pdef.min || rf > pdef.max {
            pq.algorithm_error = Some(format!(
                "radius {r} out of range {}..={} for algorithm '{}'",
                pdef.min as i64, pdef.max as i64, def.name
            ));
        }
    }
    pq.errors = pq_errors;
    pq
}

