use super::*;

pub(super) fn build_ogc_tileset_json(
    host: &str,
    forwarded_prefix: &str,
    route_prefix: &str,
    tms_def: &cogzilla_tms::TmsDef,
    raw_query: &str,
    bounds: Option<[f64; 4]>,
    minzoom: Option<u8>,
    maxzoom: Option<u8>,
) -> serde_json::Value {
    let suffix = if !forwarded_prefix.is_empty() && !host.ends_with(forwarded_prefix) {
        forwarded_prefix
    } else {
        ""
    };
    let origin = if host.starts_with("http://") || host.starts_with("https://") {
        format!("{host}{suffix}")
    } else {
        format!("http://{host}{suffix}")
    };
    let q_suffix = if raw_query.is_empty() {
        String::new()
    } else {
        format!("?{raw_query}")
    };
    let tile_q: String = filter_tile_template_query(raw_query)
        .split('&')
        .filter(|pair| !pair.is_empty() && query_key(pair.split('=').next().unwrap_or("")) != "crs")
        .collect::<Vec<_>>()
        .join("&");
    let tile_q_suffix = if tile_q.is_empty() {
        String::new()
    } else {
        format!("?{tile_q}")
    };
    let [w, s, e, n] = bounds.unwrap_or([-180.0, -90.0, 180.0, 90.0]);
    let limits: Vec<serde_json::Value> = tms_def
        .matrices
        .iter()
        .filter(|m| {
            let Ok(z) = m.id.parse::<u8>() else {
                return false;
            };
            minzoom.is_none_or(|mn| z >= mn) && maxzoom.is_none_or(|mx| z <= mx)
        })
        .map(|m| {
            let (min_col, max_col, min_row, max_row) =
                tms_def.tile_limits_for_wgs84_bounds(m, [w, s, e, n]);
            serde_json::json!({
                "tileMatrix": m.id,
                "minTileRow": min_row,
                "maxTileRow": max_row,
                "minTileCol": min_col,
                "maxTileCol": max_col,
            })
        })
        .collect();
    serde_json::json!({
        "title": tms_def.id,
        "id": tms_def.id,
        "tileMatrixSetId": tms_def.id,
        "tileMatrixSetURI": format!("http://www.opengis.net/def/tilematrixset/OGC/1.0/{}", tms_def.id),
        "dataType": "map",
        "crs": tms_def.crs_uri,
        "accessConstraints": "unclassified",
        "boundingBox": {
            "lowerLeft": [w, s],
            "upperRight": [e, n],
            "crs": "http://www.opengis.net/def/crs/OGC/1.3/CRS84",
        },
        "tileMatrixSetLimits": limits,
        "links": [
            {
                "href": format!("{origin}/{route_prefix}/tiles/{}{q_suffix}", tms_def.id),
                "rel": "self",
                "type": "application/json",
                "title": tms_def.id,
            },
            {
                "href": format!("{origin}/tileMatrixSets/{}", tms_def.id),
                "rel": "http://www.opengis.net/def/rel/ogc/1.0/tiling-scheme",
                "type": "application/json",
                "title": format!("Definition of '{}' tile matrix set", tms_def.id),
            },
            {
                "href": format!("{origin}/{route_prefix}/tiles/{}/{{tileMatrix}}/{{tileCol}}/{{tileRow}}{tile_q_suffix}", tms_def.id),
                "rel": "item",
                "type": "image/png",
                "title": "Tiles",
                "templated": true,
            },
        ],
    })
}

pub(super) fn build_ogc_tilesets_list(
    host: &str,
    forwarded_prefix: &str,
    route_prefix: &str,
    raw_query: &str,
    bounds: Option<[f64; 4]>,
) -> serde_json::Value {
    let tilesets: Vec<serde_json::Value> = cogzilla_tms::ALL_TMS
        .iter()
        .map(|t| {
            build_ogc_tileset_json(
                host,
                forwarded_prefix,
                route_prefix,
                t,
                raw_query,
                bounds,
                None,
                None,
            )
        })
        .collect();
    serde_json::json!({ "tilesets": tilesets })
}

/// A 405 response with an optional `Allow` header, shared across all route families.
pub(super) fn method_not_allowed_opt(allow: Option<&str>) -> Resp {
    let body = serde_json::json!({ "detail": "Method Not Allowed" }).to_string();
    let mut resp = plain_resp(
        StatusCode::METHOD_NOT_ALLOWED,
        Bytes::from(body),
        "application/json",
    );
    if let Some(Ok(hv)) = allow.map(HeaderValue::from_str) {
        resp.headers_mut().insert(hyper::header::ALLOW, hv);
    }
    resp
}

pub(super) fn method_not_allowed_resp(allow: &'static str) -> Resp {
    method_not_allowed_opt(Some(allow))
}

pub(super) fn strip_null_object_fields(mut v: serde_json::Value) -> serde_json::Value {
    if let Some(obj) = v.as_object_mut() {
        obj.retain(|_, val| !val.is_null());
    }
    v
}

pub(super) fn utc_now_rfc3339() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    // Howard Hinnant's civil-from-days algorithm
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let hh = rem / 3600;
    let mm = (rem % 3600) / 60;
    let ss = rem % 60;
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}-{m:02}-{d:02}T{hh:02}:{mm:02}:{ss:02}Z")
}

pub(super) fn percent_encode_component(s: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = String::with_capacity(s.len());
    for &b in s.as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push('%');
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0F) as usize] as char);
        }
    }
    out
}

pub(super) fn build_stac_render_entry(
    host: &str,
    forwarded_prefix: &str,
    stac_url: &str,
    render_id: &str,
    render: &serde_json::Value,
) -> serde_json::Value {
    let suffix = if !forwarded_prefix.is_empty() && !host.ends_with(forwarded_prefix) {
        forwarded_prefix
    } else {
        ""
    };
    let origin = if host.starts_with("http://") || host.starts_with("https://") {
        format!("{host}{suffix}")
    } else {
        format!("http://{host}{suffix}")
    };
    let enc_url = percent_encode_component(stac_url);
    let enc_rid = percent_encode_component(render_id);
    let mut qs_parts = vec![format!("url={enc_url}")];
    if let Some(obj) = render.as_object() {
        for (k, v) in obj {
            let ek = percent_encode_component(k);
            match k.as_str() {
                "title" | "minmax_zoom" | "tilematrixsets" => continue,
                "assets" => {
                    if let Some(arr) = v.as_array() {
                        for a in arr {
                            if let Some(s) = a.as_str() {
                                qs_parts.push(format!("assets={}", percent_encode_component(s)));
                            }
                        }
                    }
                }
                "rescale" => {
                    if let Some(arr) = v.as_array() {
                        for pair in arr {
                            if let Some(p) = pair.as_array()
                                && p.len() == 2
                            {
                                qs_parts.push(format!("rescale={},{}", p[0], p[1]));
                            }
                        }
                    }
                }
                "bidx" => {
                    if let Some(arr) = v.as_array() {
                        for b in arr {
                            qs_parts.push(format!("bidx={b}"));
                        }
                    }
                }
                "colormap" => match v {
                    serde_json::Value::String(s) => {
                        qs_parts.push(format!("colormap={}", percent_encode_component(s)));
                    }
                    serde_json::Value::Object(_) | serde_json::Value::Array(_) => {
                        qs_parts.push(format!(
                            "colormap={}",
                            percent_encode_component(&v.to_string())
                        ));
                    }
                    _ => {}
                },
                _ => match v {
                    serde_json::Value::String(s) => {
                        qs_parts.push(format!("{ek}={}", percent_encode_component(s)));
                    }
                    serde_json::Value::Number(n) => qs_parts.push(format!("{ek}={n}")),
                    serde_json::Value::Bool(b) => qs_parts.push(format!("{ek}={b}")),
                    _ => {}
                },
            }
        }
    }
    let render_qs = qs_parts.join("&");
    serde_json::json!({
        "valid": true,
        "params": render,
        "links": [
            {
                "rel": "self",
                "type": "application/json",
                "href": format!("{origin}/stac/renders/{enc_rid}?url={enc_url}"),
            },
            {
                "rel": "tilesets-map",
                "type": "application/json",
                "title": "TileJSON",
                "href": format!("{origin}/stac/WebMercatorQuad/tilejson.json?{render_qs}"),
            },
            {
                "rel": "tilesets-map",
                "type": "application/xml",
                "title": "WMTS",
                "href": format!("{origin}/stac/WebMercatorQuad/WMTSCapabilities.xml?{render_qs}"),
            },
        ],
    })
}

pub(super) fn data_band_count(ifd: &cogzilla_tiff::IfdMeta) -> u16 {
    if cogzilla_codec::alpha_channel_index(ifd.samples_per_pixel as usize, &ifd.extra_samples)
        .is_some()
    {
        ifd.samples_per_pixel.saturating_sub(1).max(1)
    } else {
        ifd.samples_per_pixel
    }
}

pub(super) fn effective_bbox_max_size(pq: &ParsedQuery) -> u32 {
    if pq.keys.iter().any(|k| k == "max_size") {
        pq.max_size
    } else {
        // TiTiler defaults max_size=None on /bbox and /feature (full native resolution, capped at 4096)
        4096
    }
}

pub(super) fn maybe_upgrade_multiband_default(
    bands: BandRequest,
    fmt: OutputFormat,
    ct: &str,
    pq: &ParsedQuery,
    default_bands: u16,
) -> BandRequest {
    if matches!(
        bands,
        BandRequest::Complex { .. } | BandRequest::ComplexCoherence { .. }
    ) {
        return bands;
    }
    if pq.bidx.is_empty()
        && pq.expr_raw.is_none()
        && pq.algorithm.is_none()
        && (default_bands == 2 || (4..=15).contains(&default_bands))
        && (matches!(fmt, OutputFormat::Npy | OutputFormat::RawF32)
            || (ct == GEOTIFF_CONTENT_TYPE
                && pq.rescale.is_empty()
                && !pq.colormap_explicit
                && pq.custom_colormap_json.is_none()
                && pq.color_formula.is_none()))
    {
        return BandRequest::MultiBand {
            bands_1based: (1..=default_bands).collect(),
        };
    }
    bands
}

/// TiTiler's `cast`, `ceil` and `floor` keep every band. An array of other than one or
/// three bands (which are band math), on a route that writes arrays in their type
/// (`apply_array_asked`), reads them as they are, and each value is rounded and wrapped as
/// it is typed (`ArrayRule::rounding`).
pub(super) fn keep_algorithm_bands(
    bands: BandRequest,
    fmt: OutputFormat,
    ct: &str,
    pq: &ParsedQuery,
    default_bands: u16,
) -> BandRequest {
    let array = fmt == OutputFormat::Npy || ct == GEOTIFF_CONTENT_TYPE;
    let asked = if pq.bidx.is_empty() { usize::from(default_bands) } else { pq.bidx.len() };
    if matches!(pq.algorithm.as_deref(), Some("cast" | "ceil" | "floor"))
        && pq.expr_raw.is_none()
        && array
        && !array_type::shown(pq)
        && pq.asset_exprs.is_empty()
        && (asked == 2 || (4..=15).contains(&asked))
    {
        let bands_1based = if pq.bidx.is_empty() { (1..=default_bands).collect() } else { pq.bidx.clone() };
        return BandRequest::MultiBand { bands_1based };
    }
    bands
}

/// Resolve any `RescaleSpec::Percentile` parameters via `engine.auto_rescale_cache` and construct
/// the typed output [`BandRequest`] for `/cog`, `/stac`, and `/wms`.
#[allow(clippy::too_many_arguments)]
pub(super) async fn build_resolved_band_request_for_output(
    engine: &TileEngine,
    pq: &mut ParsedQuery,
    cogs: &[Arc<cogzilla_io::OpenedCog>],
    slot_bands: Option<&[u16]>,
    default_bands: u16,
    sample_type: cogzilla_raster::SampleType,
    fmt: OutputFormat,
    ct: &str,
) -> Result<BandRequest, EngineError> {
    let _ = crate::stats::auto_rescale::resolve_cog_rescale(
        engine, pq, cogs, slot_bands, default_bands, sample_type, fmt, ct,
    )
    .await?;
    build_band_request_for_output(pq, default_bands, sample_type, fmt, ct)
}

/// Resolve any `RescaleSpec::Percentile` parameters via `engine.auto_rescale_cache` and construct
/// `(TileRequest, content_type, optional_etag_salt)` for tile routes.
#[allow(clippy::too_many_arguments)]
pub(super) async fn build_resolved_tile_request_for_tms(
    engine: &TileEngine,
    tile: TileCoord,
    scale_opt: Option<u32>,
    ext_opt: Option<&str>,
    pq: &mut ParsedQuery,
    cogs: &[Arc<cogzilla_io::OpenedCog>],
    slot_bands: Option<&[u16]>,
    default_bands: u16,
    sample_type: cogzilla_raster::SampleType,
    tms_id: &str,
    typed_arrays: bool,
) -> Result<(TileRequest, &'static str, Option<String>), EngineError> {
    let eff_ext = ext_opt.or(pq.format_param.as_deref()).unwrap_or("png");
    let (format, content_type) = parse_ext_format(eff_ext, pq.webp_quality, pq.jpeg_quality)?;
    let source_cog = cogs.first().map(Arc::as_ref);
    let eff_default_bands = match source_cog {
        Some(c) if default_bands == c.index.full_res().samples_per_pixel => {
            data_band_count(c.index.full_res())
        }
        _ => default_bands,
    };
    let etag_extra = crate::stats::auto_rescale::resolve_cog_rescale(
        engine,
        pq,
        cogs,
        slot_bands,
        eff_default_bands,
        sample_type,
        format,
        content_type,
    )
    .await?;
    let (treq, ct) = build_tile_request_for_tms(
        Some(engine),
        tile,
        scale_opt,
        ext_opt,
        pq,
        default_bands,
        sample_type,
        tms_id,
        source_cog,
        typed_arrays,
    )?;
    Ok((treq, ct, etag_extra))
}

/// The bands of a request on a route that writes arrays in their type (`/cog`, `/stac`,
/// `/mosaicjson`).
pub(super) fn build_band_request_for_output(
    pq: &ParsedQuery,
    default_bands: u16,
    sample_type: cogzilla_raster::SampleType,
    fmt: OutputFormat,
    ct: &str,
) -> Result<BandRequest, EngineError> {
    let bands = build_band_request(pq, default_bands, sample_type)?;
    let bands = maybe_upgrade_multiband_default(bands, fmt, ct, pq, default_bands);
    Ok(keep_algorithm_bands(bands, fmt, ct, pq, default_bands))
}

pub(super) fn build_tile_request(
    engine: Option<&TileEngine>,
    tile: TileCoord,
    scale_opt: Option<u32>,
    ext_opt: Option<&str>,
    pq: &ParsedQuery,
    default_bands: u16,
    sample_type: cogzilla_raster::SampleType,
    is_crs84: bool,
    source_cog: Option<&cogzilla_io::OpenedCog>,
) -> Result<(TileRequest, &'static str), EngineError> {
    let tms_id = if is_crs84 {
        "WorldCRS84Quad"
    } else {
        "WebMercatorQuad"
    };
    build_tile_request_for_tms(
        engine,
        tile,
        scale_opt,
        ext_opt,
        pq,
        default_bands,
        sample_type,
        tms_id,
        source_cog,
        false,
    )
}

/// A tile request; `typed_arrays` when the route writes its arrays in their type
/// (`apply_array_asked`), which some algorithms' bands rely on ([`keep_algorithm_bands`]).
#[allow(clippy::too_many_arguments)]
pub(super) fn build_tile_request_for_tms(
    engine: Option<&TileEngine>,
    tile: TileCoord,
    scale_opt: Option<u32>,
    ext_opt: Option<&str>,
    pq: &ParsedQuery,
    default_bands: u16,
    sample_type: cogzilla_raster::SampleType,
    tms_id: &str,
    source_cog: Option<&cogzilla_io::OpenedCog>,
    typed_arrays: bool,
) -> Result<(TileRequest, &'static str), EngineError> {
    let (cols, rows, target_epsg, base_tile_size) =
        if let Some(tms_def) = cogzilla_tms::lookup_tms(tms_id) {
            let Some(m) = tms_def.matrix(tile.z) else {
                return Err(EngineError::NotFound(format!(
                    "zoom level z={} is not defined for tile matrix set '{}'",
                    tile.z, tms_id
                )));
            };
            (m.matrix_width, m.matrix_height, tms_def.epsg, m.tile_width)
        } else {
            if tile.z > 30 {
                return Err(EngineError::NotFound(format!(
                    "zoom level z={} exceeds maximum supported zoom (30)",
                    tile.z
                )));
            }
            let rows = 1u64 << (tile.z as u32);
            (rows, rows, 3857u16, 256u32)
        };
    if (tile.x as u64) >= cols || (tile.y as u64) >= rows {
        return Err(EngineError::NotFound(format!(
            "tile coordinate ({}, {}) out of range for {tms_id} z={} (expected x < {cols}, y < {rows})",
            tile.x, tile.y, tile.z
        )));
    }
    let eff_ext = ext_opt.or(pq.format_param.as_deref()).unwrap_or("png");
    let (format, content_type) = parse_ext_format(eff_ext, pq.webp_quality, pq.jpeg_quality)?;
    let eff_default_bands = match source_cog {
        Some(c) if default_bands == c.index.full_res().samples_per_pixel => {
            data_band_count(c.index.full_res())
        }
        _ => default_bands,
    };
    let bands = if typed_arrays {
        build_band_request_for_output(pq, eff_default_bands, sample_type, format, content_type)?
    } else {
        let bands = build_band_request(pq, eff_default_bands, sample_type)?;
        maybe_upgrade_multiband_default(bands, format, content_type, pq, eff_default_bands)
    };
    let format = geotiff_render_format(format, content_type, pq, source_cog, &bands, sample_type, false);
    if !matches!(format, OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64) {
        match bands {
            BandRequest::MultiBand { ref bands_1based }
                if !(pq.pixel_selection.by_last_band()
                    && matches!(bands_1based.len(), 2 | 4)) =>
            {
                return Err(EngineError::BadRequest(
                    "multi-band bidx (2 or 4..=15 bands) is only supported for .tif, .npy, or .f32 output"
                        .into(),
                ));
            }
            BandRequest::CustomExprMulti { ref progs }
                if !(pq.pixel_selection.by_last_band() && matches!(progs.len(), 2 | 4)) =>
            {
                return Err(EngineError::BadRequest(format!(
                    "unsupported expression count {} for visual image output (expected 1 or 3; use .tif, .npy, or .f32)",
                    progs.len()
                )));
            }
            _ => {}
        }
    }
    let has_explicit_tile_size = pq
        .keys
        .iter()
        .any(|k| matches!(k.as_str(), "tile_size" | "tilesize" | "size" | "scale"));
    let tile_size = match scale_opt {
        Some(sc) if (1..=4).contains(&sc) => {
            let sz = sc.saturating_mul(base_tile_size);
            if sz > 4096 {
                return Err(EngineError::BadRequest(format!(
                    "scaled tile size {sz} exceeds maximum (4096) for {tms_id}"
                )));
            }
            sz
        }
        Some(other) => {
            return Err(EngineError::BadRequest(format!(
                "invalid tile scale @{other}x (expected 1..=4)"
            )));
        }
        None => {
            if has_explicit_tile_size {
                pq.tile_size
            } else {
                base_tile_size
            }
        }
    };
    let buffered_dim = (tile_size as f32 + 2.0 * pq.buffer).round() as u32;
    if buffered_dim > 4096 {
        return Err(EngineError::BadRequest(format!(
            "buffered tile size {buffered_dim} (tile_size={tile_size}, buffer={}) exceeds maximum (4096) for {tms_id}",
            pq.buffer
        )));
    }
    Ok((
        TileRequest {
            tile,
            tile_size,
            bands,
            resample: resolve_resample(engine, pq, source_cog, target_epsg),
            format,
            unscale: pq.unscale,
        },
        content_type,
    ))
}

/// The range of an integer sample type (`None` for floats), for the statistics read.
#[allow(unused_imports)]
pub(crate) use cogzilla_tiler::helpers::array_type_range;

/// The type that holds every band of `assets` as read.
pub(super) fn reads_type<A: StacAssetLike>(assets: &[A]) -> cogzilla_raster::SampleType {
    assets
        .iter()
        .map(StacAssetLike::asset_sample_type)
        .reduce(array_type::wider_type)
        .unwrap_or(cogzilla_raster::SampleType::Float32)
}

/// The statistics' band math, each output's description and expression compiled, with the
/// request's band-math `algorithm` worked over the outputs ([`algorithm_math::over_results`]).
///
/// Also gives the histogram's edge type when an algorithm was worked over the band math: that
/// of the algorithm's output (float32 for `normalizedIndex`), not one read from the text.
pub(super) fn compile_expr_or_preset(
    text: &str,
    max_ops: usize,
    bidx: &[u16],
) -> Result<ExprProgram, EngineError> {
    if let Some(preset) = SpectralExpr::from_str_opt(text.trim())
        && let Some(ops) = preset.to_ops()
    {
        let n = preset.required_bands();
        let used_bands = if bidx.len() >= n {
            bidx[..n].to_vec()
        } else {
            (1..=n as u16).collect()
        };
        return Ok(ExprProgram::from_pointwise_ops(
            ops.to_vec(),
            used_bands,
            8,
        ));
    }
    ExprProgram::compile_with_limit(text, max_ops).map_err(EngineError::BadRequest)
}

pub(super) fn compile_stats_parts(
    pq: &ParsedQuery,
    parts: Vec<(String, String)>,
    read: Option<cogzilla_raster::SampleType>,
) -> Result<(Vec<(String, ExprProgram)>, Option<cogzilla_zonal::histogram::HistDtype>), EngineError> {
    if parts.len() > 16 {
        return Err(EngineError::BadRequest("expression exceeds max 16 semicolon-separated outputs".into()));
    }
    let typed = band_math_output_type(pq, &parts, read);
    let composed = match pq.algorithm.as_deref() {
        Some(alg) => algorithm_math::over_results(alg, typed, pq.cast_dtype.as_deref(), pq.threshold, &parts)?,
        None => None,
    };
    let (parts, max_ops, hist) = match composed {
        Some(c) => (c.outputs, c.max_ops, c.kind.map(|kind| cogzilla_zonal::histogram::HistDtype::for_sample_type(kind, false))),
        None => (parts, ExprProgram::MAX_OPS, None),
    };
    let compiled = parts
        .into_iter()
        .map(|(desc, text)| Ok((desc, compile_expr_or_preset(&text, max_ops, &pq.bidx)?)))
        .collect::<Result<Vec<_>, EngineError>>()?;
    Ok((compiled, hist))
}

pub(super) fn build_stats_options(pq: &ParsedQuery, allow_expr: bool) -> Result<StatsOptions, EngineError> {
    build_stats_options_with_bands(pq, allow_expr, 0, None)
}

/// The statistics' options; `read` is the type of the bands, when it is known.
pub(super) fn build_stats_options_with_bands(
    pq: &ParsedQuery,
    allow_expr: bool,
    default_bands: u16,
    read: Option<cogzilla_raster::SampleType>,
) -> Result<StatsOptions, EngineError> {
    let mut opts = StatsOptions { resample: pq.resample, ..StatsOptions::default() };
    if !pq.percentiles.is_empty() {
        opts.percentiles = pq.percentiles.clone();
    }
    if let Some(bins) = pq.histogram_bins {
        opts.histogram_bins = bins;
    }
    opts.histogram_edges = pq.histogram_edges.clone();
    opts.histogram_range = pq.histogram_range;
    opts.categorical = pq.categorical;
    if !pq.categories.is_empty() {
        opts.categories = Some(pq.categories.clone());
    }
    if !pq.bidx.is_empty() {
        opts.bidx = Some(pq.bidx.clone());
    }
    opts.width = pq.width;
    opts.height = pq.height;
    opts.max_size_explicit = !pq.max_size_zero && pq.keys.iter().any(|k| k == "max_size");
    opts.area_weighted = pq.area_weighted;
    if allow_expr
        && let Some(raw) = pq.expr_raw.as_deref()
    {
        let parts: Vec<(String, String)> = expression_parts(raw).map(|p| (p.to_string(), p.to_string())).collect();
        let (compiled, hist) = compile_stats_parts(pq, parts, read)?;
        for (_, prog) in &compiled {
            if prog.halo_pixels() > 0 {
                return Err(EngineError::BadRequest(format!(
                    "spatial operator '{}' requires a 2D raster neighborhood and is not supported on statistics routes",
                    prog.first_spatial_op_name().unwrap_or("focal")
                )));
            }
        }
        if !compiled.is_empty() {
            opts.expressions = Some(compiled);
        }
        if hist.is_some() {
            opts.hist_dtype = hist;
        }
    } else if allow_expr
        && let Some(alg_raw) = pq.algorithm.as_deref()
    {
        let bands: Vec<u16> = if !pq.bidx.is_empty() {
            pq.bidx.clone()
        } else {
            (1..=default_bands.clamp(1, 16)).collect()
        };
        let alg = alg_raw.to_ascii_lowercase();
        // The bands' type is not known here: they are taken as possibly fractional.
        let expr_str = algorithm_math::band_math(&alg, &bands, None, pq.cast_dtype.as_deref(), pq.threshold)
            .map_err(|e| match alg.as_str() {
                "normalizedindex" => EngineError::BadRequest(e),
                _ => EngineError::BadRequest(format!("algorithm '{alg_raw}' is not supported on statistics routes")),
            })?;
        let prog = ExprProgram::compile(&expr_str).map_err(EngineError::BadRequest)?;
        opts.expressions = Some(vec![(alg_raw.to_string(), prog)]);
    }
    Ok(opts)
}

/// Apply optional `?expression=` (supporting `;`-separated multi-band outputs) or `?bidx=`
/// filtering to a TiTiler `/point` JSON payload.
pub(super) fn apply_point_filters(
    pt: &mut serde_json::Value,
    expr_raw: Option<&str>,
    bidx: &[u16],
) -> Result<(), EngineError> {
    let Some(vals) = pt.get("values").and_then(|v| v.as_array()).cloned() else {
        return Ok(());
    };
    let names: Vec<serde_json::Value> = pt
        .get("band_names")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let descs: Vec<serde_json::Value> = pt
        .get("band_descriptions")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_else(|| names.clone());

    if let Some(raw_expr) = expr_raw {
        let parts: Vec<&str> = raw_expr
            .split(';')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if parts.is_empty() {
            return Err(EngineError::BadRequest("empty expression".into()));
        }
        if parts.len() > 16 {
            return Err(EngineError::BadRequest(
                "expression exceeds max 16 semicolon-separated outputs".into(),
            ));
        }
        let n_bands = vals.len();
        let mut out_vals = Vec::with_capacity(parts.len());
        let mut out_names = Vec::with_capacity(parts.len());
        for expr in parts {
            let prog = compile_expr_or_preset(expr, ExprProgram::MAX_OPS, &[])?;
            if prog.halo_pixels() > 0 {
                return Err(EngineError::BadRequest(format!(
                    "spatial operator '{}' requires a 2D neighborhood and cannot be evaluated on point queries",
                    prog.first_spatial_op_name().unwrap_or("focal")
                )));
            }
            let mut slot_vals = Vec::with_capacity(prog.used_bands.len());
            for &b in &prog.used_bands {
                if b == 0 || (b as usize) > n_bands {
                    return Err(EngineError::BadRequest(format!(
                        "expression references b{b} but point query only has {n_bands} bands"
                    )));
                }
                let f = vals[(b - 1) as usize]
                    .as_f64()
                    .map(|x| x as f32)
                    .unwrap_or(f32::NAN);
                slot_vals.push(f);
            }
            let res = prog.eval(&slot_vals);
            out_vals.push(if res.is_finite() {
                serde_json::json!(res)
            } else {
                serde_json::Value::Null
            });
            out_names.push(serde_json::json!(expr));
        }
        let band_names: Vec<serde_json::Value> = (1..=out_vals.len())
            .map(|i| serde_json::json!(format!("b{i}")))
            .collect();
        pt["values"] = serde_json::Value::Array(out_vals);
        pt["band_names"] = serde_json::Value::Array(band_names);
        pt["band_descriptions"] = serde_json::Value::Array(out_names);
        return Ok(());
    }

    if !bidx.is_empty() {
        let n_bands = vals.len();
        let mut f_vals = Vec::with_capacity(bidx.len());
        let mut f_names = Vec::with_capacity(bidx.len());
        let mut f_descs = Vec::with_capacity(bidx.len());
        for &b in bidx {
            if b == 0 || (b as usize) > n_bands {
                return Err(EngineError::BadRequest(format!(
                    "band {b} out of range (dataset has {n_bands} bands)"
                )));
            }
            let idx = (b - 1) as usize;
            f_vals.push(vals[idx].clone());
            f_names.push(names.get(idx).cloned().unwrap_or_else(|| serde_json::json!(format!("b{b}"))));
            f_descs.push(descs.get(idx).cloned().unwrap_or_else(|| serde_json::json!(format!("b{b}"))));
        }
        pt["values"] = serde_json::Value::Array(f_vals);
        pt["band_names"] = serde_json::Value::Array(f_names);
        pt["band_descriptions"] = serde_json::Value::Array(f_descs);
    }
    Ok(())
}

