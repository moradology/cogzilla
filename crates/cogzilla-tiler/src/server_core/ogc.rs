//! OGC API Tiles JSON builders, STAC render entry builders, stats option builders,
//! and TileRequest assembly.

use bytes::Bytes;
use cogzilla_catalog::pixel_selection::Selection;
use cogzilla_kernel::geotiff::GeoTiffWriteOptions;
use cogzilla_kernel::{ExprProgram, OutputFormat, ResampleMode};
use cogzilla_proj::TileCoord;
use cogzilla_raster::SampleType;

use crate::array_type::wider_type;
use crate::band_stats::StatsOptions;
use crate::block_store::CogBlockStore;
use crate::cog::{BandRequest, TileRequest, TilerContext};
use crate::encode::encode_auto_image;
use crate::error::TilerError;
pub use crate::stac::server_helpers::{apply_point_filters, compile_expr_or_preset, expression_parts};

use super::algorithm_math;
use super::band_request::{BandQuery, band_math_output_type, build_band_request};
use super::dims::resolve_resample;
use super::format::{
    FormatQueryView, GEOTIFF_CONTENT_TYPE, StacAssetLike, data_band_count, geotiff_render_format,
    wrap_geotiff_fmt,
};
use super::parsing::{filter_tile_template_query, parse_ext_format, query_key};

pub fn build_ogc_tileset_json(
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

pub fn build_ogc_tilesets_list(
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

pub fn strip_null_object_fields(mut v: serde_json::Value) -> serde_json::Value {
    if let Some(obj) = v.as_object_mut() {
        obj.retain(|_, val| !val.is_null());
    }
    v
}

pub fn utc_now_rfc3339() -> String {
    #[cfg(not(target_arch = "wasm32"))]
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    #[cfg(target_arch = "wasm32")]
    let secs = 0i64;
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

pub fn percent_encode_component(s: &str) -> String {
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

pub fn build_stac_render_entry(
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

/// The type that holds every band of `assets` as read.
pub fn reads_type<A: StacAssetLike>(assets: &[A]) -> SampleType {
    assets
        .iter()
        .map(StacAssetLike::asset_sample_type)
        .reduce(wider_type)
        .unwrap_or(SampleType::Float32)
}

#[allow(clippy::too_many_arguments)]
pub fn maybe_upgrade_multiband_default(
    bands: BandRequest,
    fmt: OutputFormat,
    ct: &str,
    bidx_empty: bool,
    has_expr: bool,
    has_algorithm: bool,
    has_rescale: bool,
    colormap_explicit: bool,
    has_custom_colormap: bool,
    has_color_formula: bool,
    default_bands: u16,
) -> BandRequest {
    if matches!(
        bands,
        BandRequest::Complex { .. } | BandRequest::ComplexCoherence { .. }
    ) {
        return bands;
    }
    if bidx_empty
        && !has_expr
        && !has_algorithm
        && (default_bands == 2 || (4..=15).contains(&default_bands))
        && (matches!(fmt, OutputFormat::Npy | OutputFormat::RawF32)
            || (ct == GEOTIFF_CONTENT_TYPE
                && !has_rescale
                && !colormap_explicit
                && !has_custom_colormap
                && !has_color_formula))
    {
        return BandRequest::MultiBand {
            bands_1based: (1..=default_bands).collect(),
        };
    }
    bands
}

#[allow(clippy::too_many_arguments)]
pub fn keep_algorithm_bands(
    bands: BandRequest,
    fmt: OutputFormat,
    ct: &str,
    bidx: &[u16],
    algorithm: Option<&str>,
    has_expr: bool,
    is_shown: bool,
    has_asset_exprs: bool,
    default_bands: u16,
) -> BandRequest {
    let array = fmt == OutputFormat::Npy || ct == GEOTIFF_CONTENT_TYPE;
    let asked = if bidx.is_empty() {
        usize::from(default_bands)
    } else {
        bidx.len()
    };
    if matches!(algorithm, Some("cast" | "ceil" | "floor"))
        && !has_expr
        && array
        && !is_shown
        && !has_asset_exprs
        && (asked == 2 || (4..=15).contains(&asked))
    {
        let bands_1based = if bidx.is_empty() {
            (1..=default_bands).collect()
        } else {
            bidx.to_vec()
        };
        return BandRequest::MultiBand { bands_1based };
    }
    bands
}

/// Borrowed query view for [`build_tile_request_for_tms`].
pub struct TileQueryView<'a> {
    pub band_query: BandQuery,
    pub format_param: Option<&'a str>,
    pub webp_quality: Option<f32>,
    pub jpeg_quality: u8,
    pub pixel_selection: Selection,
    pub has_explicit_tile_size: bool,
    pub tile_size: u32,
    pub buffer: f32,
    pub reproject: ResampleMode,
    pub is_shown: bool,
    pub has_asset_exprs: bool,
    pub has_color_formula: bool,
    pub return_mask: bool,
}

#[allow(clippy::too_many_arguments)]
pub fn build_tile_request_for_tms<S: CogBlockStore>(
    tiler: Option<&TilerContext<S>>,
    tile: TileCoord,
    scale_opt: Option<u32>,
    ext_opt: Option<&str>,
    q: &TileQueryView<'_>,
    default_bands: u16,
    sample_type: SampleType,
    tms_id: &str,
    source_cog: Option<&cogzilla_io::OpenedCog>,
    typed_arrays: bool,
) -> Result<(TileRequest, &'static str), TilerError> {
    let (cols, rows, target_epsg, base_tile_size) =
        if let Some(tms_def) = cogzilla_tms::lookup_tms(tms_id) {
            let Some(m) = tms_def.matrix(tile.z) else {
                return Err(TilerError::NotFound(format!(
                    "zoom level z={} is not defined for tile matrix set '{}'",
                    tile.z, tms_id
                )));
            };
            (m.matrix_width, m.matrix_height, tms_def.epsg, m.tile_width)
        } else {
            if tile.z > 30 {
                return Err(TilerError::NotFound(format!(
                    "zoom level z={} exceeds maximum supported zoom (30)",
                    tile.z
                )));
            }
            let rows = 1u64 << (tile.z as u32);
            (rows, rows, 3857u16, 256u32)
        };
    if (tile.x as u64) >= cols || (tile.y as u64) >= rows {
        return Err(TilerError::NotFound(format!(
            "tile coordinate ({}, {}) out of range for {tms_id} z={} (expected x < {cols}, y < {rows})",
            tile.x, tile.y, tile.z
        )));
    }
    let eff_ext = ext_opt.or(q.format_param).unwrap_or("png");
    let (format, content_type) = parse_ext_format(eff_ext, q.webp_quality, q.jpeg_quality)?;
    let eff_default_bands = match source_cog {
        Some(c) if default_bands == c.index.full_res().samples_per_pixel => {
            data_band_count(c.index.full_res())
        }
        _ => default_bands,
    };
    let bq = &q.band_query;
    let bands = build_band_request(bq, eff_default_bands, sample_type)?;
    let bands = maybe_upgrade_multiband_default(
        bands,
        format,
        content_type,
        bq.bidx.is_empty(),
        bq.expr_raw.is_some(),
        bq.algorithm.is_some(),
        bq.has_any_rescale,
        bq.colormap_explicit,
        bq.has_custom_colormap,
        q.has_color_formula,
        eff_default_bands,
    );
    let bands = if typed_arrays {
        keep_algorithm_bands(
            bands,
            format,
            content_type,
            &bq.bidx,
            bq.algorithm.as_deref(),
            bq.expr_raw.is_some(),
            q.is_shown,
            q.has_asset_exprs,
            eff_default_bands,
        )
    } else {
        bands
    };
    let fmt_view = FormatQueryView {
        unscale: bq.unscale,
        has_rescale: bq.has_any_rescale,
        colormap_explicit: bq.colormap_explicit,
        has_custom_colormap: bq.has_custom_colormap,
        has_color_formula: q.has_color_formula,
        is_shown: q.is_shown,
        algorithm: bq.algorithm.as_deref(),
        has_expr_raw: bq.expr_raw.is_some(),
        buffer: q.buffer,
        resample: bq.resample,
        reproject: q.reproject,
        return_mask: q.return_mask,
        has_embedded_palette: false,
    };
    let format = geotiff_render_format(
        format,
        content_type,
        &fmt_view,
        source_cog,
        &bands,
        sample_type,
        false,
    );
    if !matches!(
        format,
        OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64
    ) {
        match bands {
            BandRequest::MultiBand { ref bands_1based }
                if !(q.pixel_selection.by_last_band()
                    && matches!(bands_1based.len(), 2 | 4)) =>
            {
                return Err(TilerError::BadRequest(
                    "multi-band bidx (2 or 4..=15 bands) is only supported for .tif, .npy, or .f32 output"
                        .into(),
                ));
            }
            BandRequest::CustomExprMulti { ref progs }
                if !(q.pixel_selection.by_last_band() && matches!(progs.len(), 2 | 4)) =>
            {
                return Err(TilerError::BadRequest(format!(
                    "unsupported expression count {} for visual image output (expected 1 or 3; use .tif, .npy, or .f32)",
                    progs.len()
                )));
            }
            _ => {}
        }
    }
    let tile_size = match scale_opt {
        Some(sc) if (1..=4).contains(&sc) => {
            let sz = sc.saturating_mul(base_tile_size);
            if sz > 4096 {
                return Err(TilerError::BadRequest(format!(
                    "scaled tile size {sz} exceeds maximum (4096) for {tms_id}"
                )));
            }
            sz
        }
        Some(other) => {
            return Err(TilerError::BadRequest(format!(
                "invalid tile scale @{other}x (expected 1..=4)"
            )));
        }
        None => {
            if q.has_explicit_tile_size {
                q.tile_size
            } else {
                base_tile_size
            }
        }
    };
    let buffered_dim = (tile_size as f32 + 2.0 * q.buffer).round() as u32;
    if buffered_dim > 4096 {
        return Err(TilerError::BadRequest(format!(
            "buffered tile size {buffered_dim} (tile_size={tile_size}, buffer={}) exceeds maximum (4096) for {tms_id}",
            q.buffer
        )));
    }
    Ok((
        TileRequest {
            tile,
            tile_size,
            bands,
            resample: resolve_resample(tiler, bq.resample, q.reproject, source_cog, target_epsg),
            format,
            unscale: bq.unscale,
        },
        content_type,
    ))
}

/// Borrowed view of query fields needed for [`compile_stats_parts`] and [`build_stats_options_with_bands`].
pub struct StatsQueryView<'a> {
    pub resample: ResampleMode,
    pub percentiles: &'a [f64],
    pub histogram_bins: Option<usize>,
    pub histogram_edges: Option<&'a [f64]>,
    pub histogram_range: Option<(f64, f64)>,
    pub categorical: bool,
    pub categories: &'a [f64],
    pub bidx: &'a [u16],
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub max_size_explicit: bool,
    pub area_weighted: bool,
    pub expr_raw: Option<&'a str>,
    pub algorithm: Option<&'a str>,
    pub cast_dtype: Option<&'a str>,
    pub threshold: f32,
    pub unscale: bool,
    pub band_math_type: Option<SampleType>,
}

pub fn compile_stats_parts(
    q: &StatsQueryView<'_>,
    parts: Vec<(String, String)>,
    read: Option<SampleType>,
) -> Result<(Vec<(String, ExprProgram)>, Option<cogzilla_zonal::histogram::HistDtype>), TilerError> {
    if parts.len() > 16 {
        return Err(TilerError::BadRequest(
            "expression exceeds max 16 semicolon-separated outputs".into(),
        ));
    }
    let typed = band_math_output_type(q.band_math_type, q.unscale, &parts, read);
    let composed = match q.algorithm {
        Some(alg) => {
            algorithm_math::over_results(alg, typed, q.cast_dtype, q.threshold, &parts)?
        }
        None => None,
    };
    let (parts, max_ops, hist) = match composed {
        Some(c) => (
            c.outputs,
            c.max_ops,
            c.kind
                .map(|kind| cogzilla_zonal::histogram::HistDtype::for_sample_type(kind, false)),
        ),
        None => (parts, ExprProgram::MAX_OPS, None),
    };
    let compiled = parts
        .into_iter()
        .map(|(desc, text)| Ok((desc, compile_expr_or_preset(&text, max_ops, q.bidx)?)))
        .collect::<Result<Vec<_>, TilerError>>()?;
    Ok((compiled, hist))
}

pub fn build_stats_options_with_bands(
    q: &StatsQueryView<'_>,
    allow_expr: bool,
    default_bands: u16,
    read: Option<SampleType>,
) -> Result<StatsOptions, TilerError> {
    let mut opts = StatsOptions {
        resample: q.resample,
        ..StatsOptions::default()
    };
    if !q.percentiles.is_empty() {
        opts.percentiles = q.percentiles.to_vec();
    }
    if let Some(bins) = q.histogram_bins {
        opts.histogram_bins = bins;
    }
    opts.histogram_edges = q.histogram_edges.map(|e| e.to_vec());
    opts.histogram_range = q.histogram_range;
    opts.categorical = q.categorical;
    if !q.categories.is_empty() {
        opts.categories = Some(q.categories.to_vec());
    }
    if !q.bidx.is_empty() {
        opts.bidx = Some(q.bidx.to_vec());
    }
    opts.width = q.width;
    opts.height = q.height;
    opts.max_size_explicit = q.max_size_explicit;
    opts.area_weighted = q.area_weighted;
    if allow_expr && let Some(raw) = q.expr_raw {
        let parts: Vec<(String, String)> = expression_parts(raw)
            .map(|p| (p.to_string(), p.to_string()))
            .collect();
        let (compiled, hist) = compile_stats_parts(q, parts, read)?;
        for (_, prog) in &compiled {
            if prog.halo_pixels() > 0 {
                return Err(TilerError::BadRequest(format!(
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
    } else if allow_expr && let Some(alg_raw) = q.algorithm {
        let bands: Vec<u16> = if !q.bidx.is_empty() {
            q.bidx.to_vec()
        } else {
            (1..=default_bands.clamp(1, 16)).collect()
        };
        let alg = alg_raw.to_ascii_lowercase();
        let expr_str = algorithm_math::band_math(&alg, &bands, None, q.cast_dtype, q.threshold)
            .map_err(|e| match alg.as_str() {
                "normalizedindex" => TilerError::BadRequest(e),
                _ => TilerError::BadRequest(format!(
                    "algorithm '{alg_raw}' is not supported on statistics routes"
                )),
            })?;
        let prog = ExprProgram::compile(&expr_str).map_err(TilerError::BadRequest)?;
        opts.expressions = Some(vec![(alg_raw.to_string(), prog)]);
    }
    Ok(opts)
}

/// GeoTIFF options for [`wrap_geotiff_fmt`]: skip intermediate compression/tiling when a
/// downstream typed retype pass will rewrite the final GeoTIFF cleanly in a single pass.
#[inline]
pub fn geotiff_stage_options(
    base_options: GeoTiffWriteOptions,
    fmt: OutputFormat,
    ct: &str,
    will_retype: bool,
) -> GeoTiffWriteOptions {
    if will_retype
        && ct == GEOTIFF_CONTENT_TYPE
        && matches!(
            fmt,
            OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy
        )
    {
        GeoTiffWriteOptions::default()
    } else {
        base_options
    }
}

#[allow(clippy::too_many_arguments)]
pub fn finalize_image_output(
    data: Bytes,
    ct: &'static str,
    fmt: OutputFormat,
    auto_fmt: bool,
    out_w: u32,
    out_h: u32,
    bbox: [f64; 4],
    epsg: u16,
    jpeg_quality: u8,
    return_mask: bool,
    tiff_options: GeoTiffWriteOptions,
) -> (Bytes, &'static str) {
    if auto_fmt {
        encode_auto_image(
            out_w as usize,
            out_h as usize,
            &data,
            jpeg_quality,
            return_mask,
        )
    } else {
        (
            wrap_geotiff_fmt(
                data,
                ct,
                fmt,
                out_w,
                out_h,
                bbox,
                epsg,
                return_mask,
                tiff_options,
            ),
            ct,
        )
    }
}
