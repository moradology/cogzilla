//! `/zarr/*` HTTP routes, unified failure-to-HTTP-status table (#388), and `cogzilla-io`-backed
//! Zarr store adapter.

use std::fmt::Write as _;
use std::sync::atomic::Ordering;
use std::sync::{Arc, OnceLock};

use bytes::Bytes;
use cogzilla_kernel::{
    ColorFormula, ColormapName, CustomColormap, OutputFormat, ResampleMode, SingleBandStyle,
    render_complex_tile, render_single_band,
};
use cogzilla_proj::{CoordPlan, CrsModel, TileCoord, normalize_geographic_lon};
use cogzilla_raster::SampleType;
use cogzilla_zarr::{
    IcechunkRef, MultiscalePyramid, TemporalCubeGpu, ZarrCaps, ZarrError, ZarrGeo, ZarrHierarchy,
    ZarrWindowBlocks, select_variable,
};
use http_body_util::Full;
use hyper::header::{ACCESS_CONTROL_ALLOW_ORIGIN, CACHE_CONTROL, CONTENT_TYPE, ETAG, HeaderValue};
use hyper::{Method, Request, Response, StatusCode};
use serde_json::{Value, json};

use crate::engine::TileEngine;
use cogzilla_kernel::geotiff::GeoTiffWriteOptions;
use super::html::append_vary_accept;
use super::{parse_u8_like, parse_u32_like, parse_y_scale_ext, percent_decode};

mod metadata;
mod stats;
mod timeseries;
use self::metadata::{
    handle_bounds, handle_dataset_coordinate, handle_dataset_dict, handle_dataset_dimensions,
    handle_dataset_keys, handle_info, handle_map_html, handle_tilejson, handle_tileset,
    handle_tileset_list, handle_validate, handle_wmts, require_tms,
};
use self::stats::{handle_post_feature, handle_post_points, handle_post_profile};

/// Shared per-process [`cogzilla_tiler::zarr::ZarrCaches`] backing `/zarr/*`, `/stac/*` Zarr
/// assets, `/metrics`, `/stats`, and `POST /admin/clear-cache`.
pub(super) fn server_zarr_caches() -> &'static Arc<cogzilla_tiler::zarr::ZarrCaches> {
    static CACHES: OnceLock<Arc<cogzilla_tiler::zarr::ZarrCaches>> = OnceLock::new();
    CACHES.get_or_init(|| Arc::new(cogzilla_tiler::zarr::ZarrCaches::new()))
}

/// Append Prometheus `/metrics` lines for Zarr reads, holes, decoded bytes, and cap refusals (#386).
pub(crate) fn append_zarr_metrics(out: &mut String) {
    let st = server_zarr_caches().stats();
    let _ = writeln!(out, "# HELP cogzilla_zarr_stores_opened_total Total Zarr hierarchies opened.");
    let _ = writeln!(out, "# TYPE cogzilla_zarr_stores_opened_total counter");
    let _ = writeln!(out, "cogzilla_zarr_stores_opened_total {}", st.stores_opened);
    let _ = writeln!(out, "# HELP cogzilla_zarr_chunks_fetched_total Total Zarr chunks decoded.");
    let _ = writeln!(out, "# TYPE cogzilla_zarr_chunks_fetched_total counter");
    let _ = writeln!(out, "cogzilla_zarr_chunks_fetched_total {}", st.chunks_fetched);
    let _ = writeln!(out, "# HELP cogzilla_zarr_chunk_holes_total Unwritten Zarr chunk holes short-circuited.");
    let _ = writeln!(out, "# TYPE cogzilla_zarr_chunk_holes_total counter");
    let _ = writeln!(out, "cogzilla_zarr_chunk_holes_total {}", st.chunk_holes);
    let _ = writeln!(out, "# HELP cogzilla_zarr_bytes_decoded_total Resident bytes decoded from Zarr chunks.");
    let _ = writeln!(out, "# TYPE cogzilla_zarr_bytes_decoded_total counter");
    let _ = writeln!(out, "cogzilla_zarr_bytes_decoded_total {}", st.bytes_decoded);
    let _ = writeln!(out, "# HELP cogzilla_zarr_cap_refusals_total Zarr requests refused by fan-out or decode caps.");
    let _ = writeln!(out, "# TYPE cogzilla_zarr_cap_refusals_total counter");
    let _ = writeln!(out, "cogzilla_zarr_cap_refusals_total {}", st.cap_refusals);
    let _ = writeln!(out, "# HELP cogzilla_zarr_hierarchy_cache_entries Cached Zarr store hierarchies.");
    let _ = writeln!(out, "# TYPE cogzilla_zarr_hierarchy_cache_entries gauge");
    let _ = writeln!(out, "cogzilla_zarr_hierarchy_cache_entries {}", st.hierarchy_cache_entries);
    let _ = writeln!(out, "# HELP cogzilla_zarr_remote_chunk_cache_bytes Resident bytes in the Zarr remote chunk cache.");
    let _ = writeln!(out, "# TYPE cogzilla_zarr_remote_chunk_cache_bytes gauge");
    let _ = writeln!(out, "cogzilla_zarr_remote_chunk_cache_bytes {}", st.remote_chunk_cache_bytes);
}

/// Snapshot of Zarr telemetry and cache occupancy for `GET /stats`.
pub(crate) fn zarr_stats_json() -> Value {
    let st = server_zarr_caches().stats();
    json!({
        "stores_opened": st.stores_opened,
        "chunks_fetched": st.chunks_fetched,
        "chunk_holes": st.chunk_holes,
        "bytes_decoded": st.bytes_decoded,
        "cap_refusals": st.cap_refusals,
        "hierarchy_cache_entries": st.hierarchy_cache_entries,
        "remote_chunk_cache_bytes": st.remote_chunk_cache_bytes,
    })
}

/// Resolve [`ZarrGeo`] for `(group_path, variable)` using the per-store [`ZarrGeoCache`]
/// inside [`cogzilla_tiler::zarr::ZarrCaches`] so 1D tables and 2D curvilinear BVHs are built
/// once per store validator (#783, #820, #855).
pub(super) async fn resolve_geo_cached(
    url: Option<&str>,
    validator: &str,
    store: &ServerZarrStore,
    group: &cogzilla_zarr::GroupView<'_>,
    group_path: Option<&str>,
    variable: &str,
    meta: &cogzilla_zarr::ArrayMeta,
) -> Result<Arc<ZarrGeo>, ZarrError> {
    server_zarr_caches()
        .resolve_geo_cached(url, validator, store, group, group_path, variable, meta)
        .await
}

/// Flush all cached Zarr store hierarchies, curvilinear BVHs, remote chunks, and shard indexes.
pub(crate) fn clear_zarr_cache() {
    server_zarr_caches().clear();
}

/// Collect current freshness validators (`mtime_ns:size` or ETag) for cached/live Zarr store URIs.
pub(crate) async fn zarr_validators_hash(
    io: &Arc<cogzilla_io::CogStore>,
    urls: &[String],
) -> Option<String> {
    cogzilla_tiler::zarr::zarr_validators_hash(io, server_zarr_caches(), urls).await
}

fn zarr_cache_control_header() -> &'static HeaderValue {
    crate::config::Config::global().zarr_cache_control_header()
}

pub(super) fn record_timeseries_slab_metrics(slab: &cogzilla_zarr::TimeseriesTzSlab) {
    server_zarr_caches().record_timeseries_slab_metrics(slab);
}

/// Unified failure -> HTTP status table for every `/zarr/*` route (#388), delegating to the
/// server-wide [`super::HttpErrorClass`] rule.
///
/// - Every error message names the offending thing (keys looked for, available variables,
///   available range, rank, dimension + index, CRS, codec + supported list, chunk key, or cap).
/// - No `/zarr/*` route constructs an error status inline; all errors pass through this mapping.
pub(crate) fn classify_zarr_error(err: &ZarrError) -> super::HttpErrorClass {
    match err {
        ZarrError::NotAZarrStore { .. }
        | ZarrError::GroupNotFound { .. }
        | ZarrError::VariableNotFound { .. }
        | ZarrError::AmbiguousVariable { .. }
        | ZarrError::InvalidSel { .. }
        | ZarrError::SelOutOfRange { .. }
        | ZarrError::UnsupportedCalendar { .. }
        | ZarrError::UnsupportedRank(_)
        | ZarrError::UnsupportedSampleType(_)
        | ZarrError::UnsupportedVersion(_)
        | ZarrError::IrregularGrid { .. }
        | ZarrError::UnsupportedCrs { .. }
        | ZarrError::InvalidSelection { .. }
        | ZarrError::CapExceeded { .. }
        | ZarrError::ChunkTooLarge { .. }
        | ZarrError::MissingField { .. }
        | ZarrError::BadField { .. }
        | ZarrError::Json(_) => super::HttpErrorClass::ClientFault,

        ZarrError::NotFound { .. } => super::HttpErrorClass::NotFound,
        ZarrError::UpstreamRefused { .. } => super::HttpErrorClass::Forbidden,
        ZarrError::UpstreamTimeout { .. } => super::HttpErrorClass::UpstreamTimeout,

        ZarrError::UnsupportedCodec { .. } | ZarrError::UnsupportedOperation { .. } => {
            super::HttpErrorClass::NotImplemented
        }

        ZarrError::MissingChunk { .. }
        | ZarrError::Codec { .. }
        | ZarrError::UpstreamError { .. }
        | ZarrError::Io { .. } => super::HttpErrorClass::UpstreamFault,
    }
}

pub fn zarr_error_status(err: &ZarrError) -> StatusCode {
    classify_zarr_error(err).status()
}

/// Convert any [`ZarrError`] into a JSON HTTP error response using [`zarr_error_status`].
pub fn zarr_error_to_response(err: &ZarrError) -> Response<Full<Bytes>> {
    if matches!(err, ZarrError::CapExceeded { .. } | ZarrError::ChunkTooLarge { .. }) {
        server_zarr_caches().record_cap_refusal();
    }
    let status = zarr_error_status(err);
    let body = serde_json::to_vec(&json!({ "detail": err.to_string() })).unwrap_or_default();
    let mut resp = super::plain_full_resp(status, Bytes::from(body), "application/json");
    append_vary_accept(resp.headers_mut());
    resp
}

fn json_ok(val: &Value, content_type: &'static str) -> Response<Full<Bytes>> {
    let body = serde_json::to_vec(val).unwrap_or_default();
    let mut resp = super::plain_full_resp(StatusCode::OK, Bytes::from(body), content_type);
    append_vary_accept(resp.headers_mut());
    resp
}

/// Store adapter bridging local filesystem paths, remote URIs, and Kerchunk/Icechunk virtual
/// stores into [`ZarrStore`] via [`cogzilla_tiler::zarr::ByteStoreZarrAdapter`] (#855).
pub type ServerZarrStore = cogzilla_tiler::zarr::ByteStoreZarrAdapter<Arc<cogzilla_io::CogStore>>;

/// Parsed `/zarr/*` query parameters, projected from the shared [`super::query::parse_zarr_request`]
/// parser so all 12 common parameters follow the exact same rules as `/cog`, `/stac`,
/// `/mosaicjson`, and `/searches`.
#[derive(Clone, Debug)]
struct ZarrQuery {
    url: Option<String>,
    variable: Option<String>,
    group: Option<String>,
    sel: Vec<String>,
    snapshot: Option<String>,
    branch: Option<String>,
    tag: Option<String>,
    bidx: Option<u64>,
    decode_times: bool,
    show_times: bool,
    temporal_op: Option<String>,
    trend_unit: Option<String>,
    threshold_explicit: Option<f64>,
    rescale: Option<super::query::RescaleSpec>,
    colormap: ColormapName,
    resample: ResampleMode,
    resample_explicit: bool,
    nodata: Option<f32>,
    unscale: bool,
    return_mask: bool,
    max_size: Option<u32>,
    width: Option<u32>,
    height: Option<u32>,
    bbox_param: Option<[f64; 4]>,
    bbox_crs: Option<(CrsModel, u16)>,
    tilesize: Option<u32>,
    format: Option<String>,
    coord_crs: Option<u16>,
    dst_crs: Option<u16>,
    shape_mask: bool,
    area_weighted: bool,
    stats_opts: Result<crate::stats::StatsOptions, String>,
    algorithm: Option<String>,
    algorithm_error: Option<String>,
    algorithm_params_unread: Option<String>,
    azimuth: f32,
    azimuth_param: Option<f32>,
    altitude: Option<f32>,
    z_factor: f32,
    blend_intensity: f32,
    multidirectional: bool,
    minz_opt: Option<f32>,
    maxz_opt: Option<f32>,
    curvature_kind: cogzilla_raster::CurvatureKind,
    openness_kind: cogzilla_raster::OpennessKind,
    radius: Option<u8>,
    tpi_radius_m: Option<f32>,
    dem_normalize: bool,
    directions: u8,
    penumbra_deg: f32,
    cast_shadows: bool,
    ambient_svf: f32,
    shadow_radius: u8,
    threshold: f32,
    contour_increment: f32,
    contour_thickness: u32,
    contour_minz: f32,
    contour_maxz: f32,
    speckle_window: u8,
    speckle_looks: f32,
    speckle_to_db: bool,
    complex_mode: Option<cogzilla_raster::ComplexMode>,
    complex_mode_error: Option<String>,
    contour_increment_f64: Option<f64>,
    contour_minz_f64: Option<f64>,
    contour_maxz_f64: Option<f64>,
    expression: Option<String>,
    color_formula: Option<String>,
    custom_colormap_json: Option<String>,
    colormap_explicit: bool,
    colormap_type_linear: bool,
    buffer: f32,
    buffer_explicit: bool,
    zones_url: Option<String>,
    id_field: Option<String>,
    columns: Option<Vec<String>>,
    return_geometry: bool,
    tiff_options: GeoTiffWriteOptions,
    tiff_error: Option<String>,
}

impl ZarrQuery {
    fn from_parts(common: super::query::RequestParams, zp: super::query::ZarrParams) -> Self {
        let has_key = |names: &[&str]| common.keys.iter().any(|k| names.contains(&k.as_str()));
        let stats_opts = super::build_stats_options(&common, false).map_err(|e| e.to_string());
        let area_weighted = common.area_weighted;
        let tiff_options = common.geotiff_write_options();
        let tiff_error = common
            .errors
            .iter()
            .find(|e| e.starts_with("invalid tiff_"))
            .cloned();
        Self {
            url: common.urls.last().cloned(),
            variable: zp.variable,
            group: zp.group,
            sel: zp.sel,
            snapshot: zp.snapshot,
            branch: zp.branch,
            tag: zp.tag,
            bidx: zp.bidx,
            decode_times: zp.decode_times,
            show_times: zp.show_times,
            temporal_op: zp.temporal_op,
            trend_unit: zp.trend_unit,
            threshold_explicit: zp.threshold_explicit,
            rescale: common.rescale.last().copied(),
            colormap: common.colormap,
            resample: zp.resample,
            resample_explicit: has_key(&["resample", "resampling", "reproject"]),
            nodata: common.nodata,
            unscale: common.unscale,
            return_mask: common.return_mask,
            max_size: has_key(&["max_size"])
                .then_some(if common.max_size_zero { 0 } else { common.max_size }),
            width: common.width,
            height: common.height,
            bbox_param: common.bbox_param,
            bbox_crs: common.bbox_crs,
            tilesize: zp.tilesize,
            format: common.format_param,
            coord_crs: zp.coord_crs_raw_epsg,
            dst_crs: zp.dst_crs_raw_epsg.or_else(|| common.dst_crs.map(|(_, epsg)| epsg)),
            shape_mask: common.shape_mask,
            area_weighted,
            stats_opts,
            algorithm: common.algorithm,
            algorithm_error: common.algorithm_error,
            algorithm_params_unread: common.algorithm_params_unread,
            azimuth: common.azimuth,
            azimuth_param: common.azimuth_param,
            altitude: common.altitude,
            z_factor: common.z_factor,
            blend_intensity: common.blend_intensity,
            multidirectional: common.multidirectional,
            minz_opt: common.minz_opt,
            maxz_opt: common.maxz_opt,
            curvature_kind: common.curvature_kind,
            openness_kind: common.openness_kind,
            radius: common.radius,
            tpi_radius_m: common.tpi_radius_m,
            dem_normalize: common.dem_normalize,
            directions: common.directions,
            penumbra_deg: common.penumbra_deg,
            cast_shadows: common.cast_shadows,
            ambient_svf: common.ambient_svf,
            shadow_radius: common.shadow_radius,
            threshold: common.threshold,
            contour_increment: common.contour_increment,
            contour_thickness: common.contour_thickness,
            contour_minz: common.contour_minz,
            contour_maxz: common.contour_maxz,
            speckle_window: common.speckle_window,
            speckle_looks: common.speckle_looks,
            speckle_to_db: common.speckle_to_db,
            complex_mode: common.complex_mode,
            complex_mode_error: common.complex_mode_error,
            contour_increment_f64: common.contour_increment_f64,
            contour_minz_f64: common.contour_minz_f64,
            contour_maxz_f64: common.contour_maxz_f64,
            expression: common.expr_raw,
            color_formula: common.color_formula,
            custom_colormap_json: common.custom_colormap_json,
            colormap_explicit: common.colormap_explicit,
            colormap_type_linear: common.colormap_type_linear,
            buffer: common.buffer,
            buffer_explicit: has_key(&["buffer"]),
            zones_url: common.zones_url,
            id_field: common.id_field,
            columns: common.columns,
            return_geometry: common.return_geometry,
            tiff_options,
            tiff_error,
        }
    }

    fn needs_general_render(&self) -> bool {
        self.algorithm.is_some()
            || self.expression.is_some()
            || self.color_formula.is_some()
            || self.custom_colormap_json.is_some()
            || self.buffer > 0.0
            || !self.return_mask
    }

    fn resample_mode(&self) -> ResampleMode {
        self.resample
    }

    fn colormap(&self) -> ColormapName {
        self.colormap
    }

    fn numeric_rescale(&self) -> Option<(f32, f32)> {
        self.rescale.and_then(|r| r.as_numeric())
    }
}

pub(super) use cogzilla_tiler::zarr::{ZarrAlg, ZarrRenderOpts, ZarrRenderSpec};

impl ZarrQuery {
    fn to_dem_params(&self) -> cogzilla_tiler::algorithms::DemParams {
        cogzilla_tiler::algorithms::DemParams {
            azimuth: self.azimuth,
            azimuth_param: self.azimuth_param,
            altitude: self.altitude,
            z_factor: self.z_factor,
            blend_intensity: self.blend_intensity,
            multidirectional: self.multidirectional,
            cast_shadows: self.cast_shadows,
            ambient_svf: self.ambient_svf,
            shadow_radius: self.shadow_radius,
            penumbra_deg: self.penumbra_deg,
            curvature_kind: self.curvature_kind,
            dem_normalize: self.dem_normalize,
            radius: self.radius,
            tpi_radius_m: self.tpi_radius_m,
            directions: self.directions,
            openness_kind: self.openness_kind,
            minz_opt: self.minz_opt,
            maxz_opt: self.maxz_opt,
            contour_increment: self.contour_increment,
            contour_thickness: self.contour_thickness,
            contour_minz: self.contour_minz,
            contour_maxz: self.contour_maxz,
        }
    }

    fn to_render_opts(&self) -> ZarrRenderOpts {
        ZarrRenderOpts {
            unscale: self.unscale,
            nodata: self.nodata,
            resample: self.resample_mode(),
            complex_mode: self.complex_mode,
            rescale: self.numeric_rescale(),
            colormap: self.colormap(),
            colormap_explicit: self.colormap_explicit,
            return_mask: self.return_mask,
            tiff_options: self.tiff_options,
            has_expression: self.expression.is_some(),
            has_algorithm: self.algorithm.is_some(),
            has_colormap_override: self.custom_colormap_json.is_some(),
            has_color_formula: self.color_formula.is_some(),
        }
    }
}

fn zarr_render_spec_from_query(q: &ZarrQuery) -> Result<ZarrRenderSpec, ZarrError> {
    if !q.buffer.is_finite() || q.buffer < 0.0 || q.buffer > 256.0 {
        return Err(ZarrError::InvalidSelection {
            detail: format!("buffer {} out of range [0, 256]", q.buffer),
        });
    }
    if let Some(ref bad) = q.algorithm_params_unread {
        return Err(ZarrError::InvalidSelection {
            detail: format!("algorithm_params is not valid JSON: {bad}"),
        });
    }
    if let Some(ref msg) = q.algorithm_error {
        return Err(ZarrError::InvalidSelection {
            detail: msg.clone(),
        });
    }
    if let Some(ref msg) = q.complex_mode_error {
        return Err(ZarrError::InvalidSelection {
            detail: msg.clone(),
        });
    }
    if q.complex_mode == Some(cogzilla_raster::ComplexMode::Coherence) {
        return Err(ZarrError::InvalidSelection {
            detail: "complex_mode=coherence requires 2 bands (use a 2-band complex COG with ?bidx=1,2)".into(),
        });
    }
    if let Some(ref msg) = q.tiff_error {
        return Err(ZarrError::InvalidSelection {
            detail: msg.clone(),
        });
    }
    let expr = match q.expression.as_deref() {
        Some(s) => Some(ZarrRenderSpec::compile_single_band_expr(s)?),
        None => None,
    };
    let alg = match q.algorithm.as_deref() {
        Some(name) => {
            // Single authoritative DEM/algorithm resolver via cogzilla_tiler::algorithms::resolve_dem_spec (#848).
            let parsed = ZarrAlg::from_name(
                name,
                &q.to_dem_params(),
                q.threshold,
                q.speckle_window,
                q.speckle_looks,
                q.speckle_to_db,
            )?;
            if matches!(parsed, ZarrAlg::DemStencil { .. } | ZarrAlg::TerrainRgb(_))
                && q.rescale.is_some_and(|r| r.is_percentile())
            {
                return Err(ZarrError::InvalidSelection {
                    detail: format!(
                        "rescale=auto / percentile rescale is not supported with DEM algorithm '{name}'"
                    ),
                });
            }
            Some(parsed)
        }
        None => None,
    };
    if let Some(ref prog) = expr
        && prog.halo_pixels() > 0
        && matches!(alg, Some(ZarrAlg::Speckle(_)))
    {
        return Err(ZarrError::InvalidSelection {
            detail: format!(
                "spatial operator '{}' cannot be combined with speckle filtering on Zarr",
                prog.first_spatial_op_name().unwrap_or("focal")
            ),
        });
    }
    let custom_cmap = match q.custom_colormap_json.as_deref() {
        Some(j) => Some(
            CustomColormap::from_json_str_with_type(
                j,
                q.rescale.is_some(),
                q.colormap_type_linear,
            )
            .map_err(|e| ZarrError::InvalidSelection {
                detail: format!("invalid colormap JSON: {e}"),
            })?,
        ),
        None => None,
    };
    let color_formula = match q.color_formula.as_deref() {
        Some(s) => Some(
            ColorFormula::parse(s).map_err(|e| ZarrError::InvalidSelection {
                detail: format!("invalid color_formula '{s}': {e}"),
            })?,
        ),
        None => None,
    };
    Ok(ZarrRenderSpec {
        expr,
        alg,
        custom_cmap,
        color_formula,
    })
}

fn parse_output_format(ext: Option<&str>, q_fmt: Option<&str>) -> (OutputFormat, &'static str) {
    let raw = ext.or(q_fmt).unwrap_or("png").to_ascii_lowercase();
    match raw.as_str() {
        "tif" | "tiff" => (OutputFormat::RawF32, "image/tiff; application=geotiff"),
        // Zarr encoders treat `OutputFormat::RawF32` as GeoTIFF, so do not route raw binary
        // extensions through `parse_ext_format`'s `RawF32` sentinel.
        "f32" | "bin" | "raw" => (OutputFormat::Png, "image/png"),
        other => super::parse_ext_format(other, Some(80.0), 85)
            .unwrap_or((OutputFormat::Png, "image/png")),
    }
}

fn binary_ok_with_etag_hdr(
    body: Bytes,
    content_type: &'static str,
    etag_hdr: HeaderValue,
    if_none_match: Option<&str>,
) -> Response<Full<Bytes>> {
    let etag = etag_hdr.to_str().unwrap_or("");
    let cc = zarr_cache_control_header().clone();
    if let Some(inm) = if_none_match
        && super::etag_matches(inm, etag)
    {
        return Response::builder()
            .status(StatusCode::NOT_MODIFIED)
            .header(ETAG, etag_hdr)
            .header(CACHE_CONTROL, cc)
            .header(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"))
            .body(Full::new(Bytes::new()))
            .unwrap();
    }
    Response::builder()
        .status(StatusCode::OK)
        .header(CONTENT_TYPE, HeaderValue::from_static(content_type))
        .header(ETAG, etag_hdr)
        .header(CACHE_CONTROL, cc)
        .header(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"))
        .body(Full::new(body))
        .unwrap()
}

fn binary_ok_with_etag(
    body: Bytes,
    content_type: &'static str,
    etag_key: &str,
    if_none_match: Option<&str>,
) -> Response<Full<Bytes>> {
    let etag_hdr = crate::tile_cache::compute_tile_etag(Some(etag_key), &body);
    binary_ok_with_etag_hdr(body, content_type, etag_hdr, if_none_match)
}

fn binary_ok_from_cached_tile(
    tile: crate::tile_cache::CachedTile,
    if_none_match: Option<&str>,
) -> Response<Full<Bytes>> {
    let etag_hdr = tile
        .etag
        .unwrap_or_else(|| crate::tile_cache::compute_tile_etag(None, &tile.bytes));
    binary_ok_with_etag_hdr(tile.bytes, tile.content_type, etag_hdr, if_none_match)
}

pub(super) fn zarr_err_to_engine_err(err: ZarrError) -> crate::engine::EngineError {
    use crate::engine::EngineError;
    if matches!(err, ZarrError::CapExceeded { .. } | ZarrError::ChunkTooLarge { .. }) {
        server_zarr_caches().record_cap_refusal();
    }
    match classify_zarr_error(&err) {
        super::HttpErrorClass::NotFound => EngineError::NotFound(err.to_string()),
        super::HttpErrorClass::Forbidden => {
            EngineError::Io(cogzilla_io::IoError::Forbidden(err.to_string()))
        }
        super::HttpErrorClass::NotImplemented => EngineError::NotImplemented(err.to_string()),
        super::HttpErrorClass::UpstreamFault => EngineError::BadGateway(err.to_string()),
        super::HttpErrorClass::UpstreamTimeout => EngineError::Io(cogzilla_io::IoError::HttpStatus {
            status: 504,
            url: err.to_string(),
        }),
        super::HttpErrorClass::ClientFault | super::HttpErrorClass::Internal => {
            EngineError::BadRequest(err.to_string())
        }
    }
}

/// Main dispatcher for all `/zarr/*` routes.
pub(super) async fn handle<B>(
    ctx: super::RequestCtx<'_>,
    method: Method,
    sub: &[&str],
    pq: super::query::RequestParams,
    zp: super::query::ZarrParams,
    req: Request<B>,
) -> super::Resp
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let super::RequestCtx {
        engine,
        path,
        raw_query,
        host,
        forwarded_prefix: _,
        if_none_match,
    } = ctx;
    let accept_hdr = req
        .headers()
        .get(hyper::header::ACCEPT)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let post_body = if method == Method::POST {
        match super::read_limited_body(req.into_body()).await {
            Ok(b) => Some(b),
            Err(e) => return super::error_to_http_response(&e),
        }
    } else {
        None
    };
    let io = &engine.store;
    let is_head = method == Method::HEAD;
    let dispatch_method = if is_head { Method::GET } else { method };
    let q = ZarrQuery::from_parts(pq, zp);
    if (dispatch_method == Method::GET || dispatch_method == Method::POST) && sub == ["statistics"] {
        let mut resp = match stats::handle_statistics(
            engine,
            &dispatch_method,
            &q,
            accept_hdr.as_deref(),
            post_body.unwrap_or_default(),
        )
        .await
        {
            Ok(r) => r,
            Err(e) => super::error_to_http_response(&e),
        };
        if is_head {
            use hyper::body::Body as _;
            if let Some(len) = resp.body().size_hint().exact()
                && !resp.headers().contains_key(hyper::header::CONTENT_LENGTH)
            {
                resp.headers_mut()
                    .insert(hyper::header::CONTENT_LENGTH, HeaderValue::from(len));
            }
            *resp.body_mut() = super::RespBody::empty();
        }
        return resp;
    }
    if sub == ["timeseries"] {
        if dispatch_method != Method::POST {
            return super::method_not_allowed_resp("POST");
        }
        return match timeseries::handle_post_timeseries(
            engine,
            &q,
            accept_hdr.as_deref(),
            post_body.unwrap_or_default(),
        )
        .await
        {
            Ok(r) => r,
            Err(e) => super::error_to_http_response(&e),
        };
    }
    if let ["timeseries", coords] = sub {
        if dispatch_method != Method::GET {
            return super::method_not_allowed_resp("GET, HEAD");
        }
        let mut resp = match timeseries::handle_get_timeseries_point(
            engine,
            &q,
            &percent_decode(coords),
            accept_hdr.as_deref(),
        )
        .await
        {
            Ok(r) => r,
            Err(e) => super::error_to_http_response(&e),
        };
        if is_head {
            use hyper::body::Body as _;
            if let Some(len) = resp.body().size_hint().exact()
                && !resp.headers().contains_key(hyper::header::CONTENT_LENGTH)
            {
                resp.headers_mut()
                    .insert(hyper::header::CONTENT_LENGTH, HeaderValue::from(len));
            }
            *resp.body_mut() = super::RespBody::empty();
        }
        return resp;
    }
    let result = match (dispatch_method, sub) {
        // Metadata & introspection family (#372)
        (Method::GET, ["info"]) => handle_info(io, &q, false).await,
        (Method::GET, ["info.geojson"]) => handle_info(io, &q, true).await,
        (Method::GET, ["bounds"]) => handle_bounds(io, &q).await,
        (Method::GET, ["validate"]) => handle_validate(io, &q).await,
        (Method::GET, ["dataset"]) | (Method::GET, ["dataset", "keys"]) => {
            handle_dataset_keys(io, &q).await
        }
        (Method::GET, ["dataset", "dict"]) => handle_dataset_dict(io, &q).await,
        (Method::GET, ["dataset", "dimensions"]) => handle_dataset_dimensions(io, &q).await,
        (Method::GET, ["dataset", "coordinates", name]) => {
            handle_dataset_coordinate(io, &q, &percent_decode(name)).await
        }

        // Raster family (#373): OGC Tilesets, TileJSON, Map HTML, WMTS, Tiles, Point, Preview, BBox, GET Statistics
        (Method::GET, ["tiles"]) => handle_tileset_list(io, &q, host, raw_query).await,
        (Method::GET, ["tiles", tms]) => handle_tileset(io, &q, tms, host, raw_query).await,
        (Method::GET, ["tilejson.json"]) => {
            handle_tilejson(io, &q, "WebMercatorQuad", host, raw_query).await
        }
        (Method::GET, [tms, "tilejson.json"]) => handle_tilejson(io, &q, tms, host, raw_query).await,
        (Method::GET, ["map.html"]) => handle_map_html("WebMercatorQuad", host, raw_query),
        (Method::GET, [tms, "map.html"]) => handle_map_html(tms, host, raw_query),
        (Method::GET, ["WMTSCapabilities.xml"]) => {
            handle_wmts(io, &q, "WebMercatorQuad", host, raw_query).await
        }
        (Method::GET, [tms, "WMTSCapabilities.xml"]) => handle_wmts(io, &q, tms, host, raw_query).await,
        (Method::GET, ["tiles", tms, zs, xs, ys]) => {
            handle_tile(engine, &q, path, tms, zs, xs, ys, raw_query, if_none_match).await
        }
        (Method::GET, ["tiles", zs, xs, ys]) => {
            handle_tile(
                engine,
                &q,
                path,
                "WebMercatorQuad",
                zs,
                xs,
                ys,
                raw_query,
                if_none_match,
            )
            .await
        }
        (Method::GET, ["point", coords]) => handle_point(io, &q, &percent_decode(coords)).await,
        (Method::GET, ["preview"]) => handle_preview(engine, &q, None, None, raw_query, if_none_match).await,
        (Method::GET, [seg]) if seg.starts_with("preview.") => {
            let ext = seg.strip_prefix("preview.");
            handle_preview(engine, &q, None, ext, raw_query, if_none_match).await
        }
        (Method::GET, ["preview", dims_seg]) => match parse_dims_ext(dims_seg) {
            Ok((dims, ext)) => handle_preview(engine, &q, Some(dims), ext, raw_query, if_none_match).await,
            Err(e) => Err(e),
        },
        (Method::GET, ["bbox", bbox_seg]) => {
            let (bbox_str, ext) = split_bbox_ext(&percent_decode(bbox_seg));
            handle_bbox(engine, &q, &bbox_str, None, ext.as_deref(), raw_query, if_none_match).await
        }
        (Method::GET, ["bbox", bbox_seg, dims_seg]) => match parse_dims_ext(dims_seg) {
            Ok((dims, ext)) => {
                handle_bbox(
                    engine,
                    &q,
                    &percent_decode(bbox_seg),
                    Some(dims),
                    ext,
                    raw_query,
                    if_none_match,
                )
                .await
            }
            Err(e) => Err(e),
        },
        (Method::GET, ["contours"]) => {
            handle_get_contours(engine, &q, raw_query, if_none_match).await
        }
        // POST batch points (#733) & feature route (#374)
        (Method::POST, ["points"]) => {
            handle_post_points(io, &q, post_body.unwrap_or_default()).await
        }
        (_, ["points"]) => {
            return super::method_not_allowed_resp("POST");
        }
        (Method::POST, ["profile"]) => {
            handle_post_profile(io, &q, raw_query, post_body.unwrap_or_default()).await
        }
        (_, ["profile"]) => {
            return super::method_not_allowed_resp("POST");
        }
        (Method::POST, ["feature"]) => {
            handle_post_feature(engine, &q, None, None, post_body.unwrap_or_default()).await
        }
        (Method::POST, [seg]) if seg.starts_with("feature.") => {
            let ext = seg.strip_prefix("feature.");
            handle_post_feature(engine, &q, None, ext, post_body.unwrap_or_default()).await
        }
        (Method::POST, ["feature", dims_seg]) => match parse_dims_ext(dims_seg) {
            Ok((dims, ext)) => {
                handle_post_feature(engine, &q, Some(dims), ext, post_body.unwrap_or_default()).await
            }
            Err(e) => Err(e),
        },
        _ => {
            return Response::builder()
                .status(StatusCode::NOT_FOUND)
                .header(CONTENT_TYPE, HeaderValue::from_static("application/json"))
                .header(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"))
                .body(super::RespBody::Full(Full::new(Bytes::from(
                    r#"{"detail":"Zarr route not found"}"#,
                ))))
                .unwrap();
        }
    };

    let result: Result<Response<Full<Bytes>>, ZarrError> = result;
    let mut resp = match result {
        Ok(resp) => resp.map(super::RespBody::Full),
        Err(err) => zarr_error_to_response(&err).map(super::RespBody::Full),
    };
    if resp.status() == StatusCode::NOT_MODIFIED {
        engine
            .stats
            .http_304_not_modified
            .fetch_add(1, Ordering::Relaxed);
    }
    if is_head {
        use hyper::body::Body as _;
        if let Some(len) = resp.body().size_hint().exact()
            && !resp.headers().contains_key(hyper::header::CONTENT_LENGTH)
        {
            resp.headers_mut().insert(
                hyper::header::CONTENT_LENGTH,
                HeaderValue::from(len),
            );
        }
        *resp.body_mut() = super::RespBody::Full(Full::new(Bytes::new()));
    }
    resp
}

fn parse_dims_ext(seg: &str) -> Result<((u32, u32), Option<&str>), ZarrError> {
    let (dims_part, ext) = match seg.rfind('.') {
        Some(pos) => (&seg[..pos], Some(&seg[pos + 1..])),
        None => (seg, None),
    };
    let Some((ws, hs)) = dims_part.split_once('x').or_else(|| dims_part.split_once('X')) else {
        return Err(ZarrError::InvalidSelection {
            detail: format!("invalid dimensions segment {seg:?} (expected WxH)"),
        });
    };
    let (Ok(w), Ok(h)) = (ws.parse::<u32>(), hs.parse::<u32>()) else {
        return Err(ZarrError::InvalidSelection {
            detail: format!("invalid width/height in {seg:?}"),
        });
    };
    if w == 0 || h == 0 || w > 2048 || h > 2048 {
        return Err(ZarrError::InvalidSelection {
            detail: format!("dimensions {w}x{h} out of allowed range 1..=2048"),
        });
    }
    Ok(((w, h), ext))
}

fn split_bbox_ext(seg: &str) -> (String, Option<String>) {
    // e.g. "-123,37,-121.5,38.5.png" -> ("-123,37,-121.5,38.5", Some("png"))
    if let Some(pos) = seg.rfind('.') {
        let after = &seg[pos + 1..];
        if !after.is_empty() && after.bytes().all(|b| b.is_ascii_alphabetic()) {
            return (seg[..pos].to_string(), Some(after.to_string()));
        }
    }
    (seg.to_string(), None)
}

async fn open_store_and_hierarchy(
    io: &Arc<cogzilla_io::CogStore>,
    q: &ZarrQuery,
) -> Result<(ServerZarrStore, Arc<ZarrHierarchy>, String), ZarrError> {
    let url = q.url.as_deref().unwrap_or("");
    let ice_ref = IcechunkRef::from_parts(
        q.snapshot.as_deref(),
        q.branch.as_deref(),
        q.tag.as_deref(),
    )?;
    open_store_and_hierarchy_with_ref(io, url, &ice_ref).await
}

async fn open_store_and_hierarchy_with_ref(
    io: &Arc<cogzilla_io::CogStore>,
    url: &str,
    ice_ref: &IcechunkRef,
) -> Result<(ServerZarrStore, Arc<ZarrHierarchy>, String), ZarrError> {
    cogzilla_tiler::zarr::open_store_and_hierarchy_with_ref(
        io,
        server_zarr_caches(),
        url,
        ice_ref,
    )
    .await
}

// ============================================================================
// Raster route family (#373) — all pixels flow through BandSource + cogzilla-kernel
// ============================================================================

pub(super) use cogzilla_tiler::zarr::render::{
    ResolvedTemporalAxis, ZarrBandSelection, encode_zarr_npy, make_zarr_slab_key,
};
pub(super) use cogzilla_tiler::zarr::grid::multiscale_downsample_factor;

async fn resolve_temporal_axis_and_slices(
    store: &ServerZarrStore,
    hierarchy: &ZarrHierarchy,
    group: &cogzilla_zarr::GroupView<'_>,
    sel_var: &cogzilla_zarr::SelectedVariable<'_>,
    q: &ZarrQuery,
    require_numeric_time: bool,
) -> Result<ResolvedTemporalAxis, ZarrError> {
    cogzilla_tiler::zarr::resolve_temporal_axis_and_slices(
        store,
        hierarchy,
        group,
        sel_var,
        &q.sel,
        q.decode_times,
        require_numeric_time,
    )
    .await
}

async fn resolve_zarr_selection(
    store: &ServerZarrStore,
    hierarchy: &ZarrHierarchy,
    group: &cogzilla_zarr::GroupView<'_>,
    sel_var: &cogzilla_zarr::SelectedVariable<'_>,
    q: &ZarrQuery,
) -> Result<ZarrBandSelection, ZarrError> {
    cogzilla_tiler::zarr::resolve_zarr_selection(
        store,
        hierarchy,
        group,
        sel_var,
        &q.sel,
        q.bidx,
        q.decode_times,
        q.temporal_op.as_deref(),
        q.trend_unit.as_deref(),
        q.threshold_explicit,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn read_zarr_window_for_query(
    store: &ServerZarrStore,
    sel_var: &cogzilla_zarr::SelectedVariable<'_>,
    selection: &ZarrBandSelection,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    max_concurrency: usize,
    caps: &ZarrCaps,
    q: &ZarrQuery,
    gpu: Option<&dyn TemporalCubeGpu>,
) -> Result<ZarrWindowBlocks, ZarrError> {
    cogzilla_tiler::zarr::read_zarr_window(
        store,
        server_zarr_caches(),
        sel_var,
        selection,
        x0,
        y0,
        x1,
        y1,
        max_concurrency,
        caps,
        q.nodata,
        q.unscale,
        gpu,
    )
    .await
}

fn zarr_wide_f64_dtype(
    meta: &cogzilla_zarr::ArrayMeta,
    q: &ZarrQuery,
    selection: &ZarrBandSelection,
) -> Option<SampleType> {
    cogzilla_tiler::zarr::zarr_wide_f64_dtype(meta, &q.to_render_opts(), selection)
}

fn configure_band_source<'a>(
    wb: &'a ZarrWindowBlocks,
    refs: &'a [Option<&'a cogzilla_codec::DecodedBand>],
    dtype: SampleType,
    q: &ZarrQuery,
    selection: &ZarrBandSelection,
) -> cogzilla_kernel::BandSource<'a> {
    cogzilla_tiler::zarr::configure_band_source(wb, refs, dtype, q.unscale, q.nodata, selection)
}

#[allow(clippy::too_many_arguments)]
async fn handle_tile(
    engine: &Arc<TileEngine>,
    q: &ZarrQuery,
    path: &str,
    tms_id: &str,
    zs: &str,
    xs: &str,
    ys: &str,
    raw_query: &str,
    if_none_match: Option<&str>,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let tms = require_tms(tms_id)?;
    let (Some(z), Some(x), Some((y, scale_opt, ext_opt))) =
        (parse_u8_like(zs), parse_u32_like(xs), parse_y_scale_ext(ys))
    else {
        return Err(ZarrError::InvalidSelection {
            detail: format!("invalid tile coordinate z={zs} x={xs} y={ys}"),
        });
    };

    let tile_size = q
        .tilesize
        .unwrap_or_else(|| 256 * scale_opt.unwrap_or(1).clamp(1, 4));
    let max_ts = crate::config::Config::global().max_tilesize;
    if tile_size == 0 || tile_size > max_ts {
        return Err(ZarrError::InvalidSelection {
            detail: format!("tilesize {tile_size} out of allowed range 1..={max_ts}"),
        });
    }

    let _spec = zarr_render_spec_from_query(q)?;
    let out_dim = (tile_size as f32 + 2.0 * q.buffer).round() as u32;
    let Some(tile_bounds) = tms.tile_bounds(z, x, y, q.buffer, tile_size) else {
        return Err(ZarrError::NotFound {
            key: format!("tile {z}/{x}/{y} is out of matrix bounds for {tms_id}"),
        });
    };
    let dst_crs = tms.crs_model().map_err(|e| ZarrError::UnsupportedCrs {
        crs: tms_id.to_string(),
        detail: e.to_string(),
    })?;

    let (store, hierarchy, validator) = open_store_and_hierarchy(&engine.store, q).await?;
    // Honour GeoZarr / OME-Zarr `multiscales` when `?group=` is not explicitly pinned (#375).
    let mut effective_group = q.group.clone();
    if effective_group.is_none()
        && let Ok(root_g) = hierarchy.group(None)
        && let Ok(Some(pyr)) = MultiscalePyramid::discover(&hierarchy, &root_g, q.variable.as_deref())
    {
        let base_lvl = &pyr.levels[0];
        if let Ok(base_g) = hierarchy.group(Some(&base_lvl.group_path))
            && let Some(base_meta) = base_g.array(&base_lvl.variable)
            && let Ok(base_geo) = resolve_geo_cached(
                q.url.as_deref(),
                &validator,
                &store,
                &base_g,
                Some(&base_lvl.group_path),
                &base_lvl.variable,
                base_meta,
            )
            .await
        {
            let base_res = base_geo.nominal_resolution();
            let req_downsample = multiscale_downsample_factor(
                &dst_crs,
                tile_bounds,
                out_dim,
                &base_geo.crs.model,
                base_res,
            );
            let chosen = pyr.select_for_downsample(req_downsample);
            effective_group = Some(chosen.group_path.clone());
        }
    }
    let sel_var = select_variable(&hierarchy, effective_group.as_deref(), q.variable.as_deref())?;
    let group = hierarchy.group(effective_group.as_deref())?;
    let geo = resolve_geo_cached(
        q.url.as_deref(),
        &validator,
        &store,
        &group,
        effective_group.as_deref(),
        &sel_var.name,
        sel_var.meta,
    )
    .await?;
    let selection = resolve_zarr_selection(&store, &hierarchy, &group, &sel_var, q).await?;

    if let Some(vfmt) = ext_opt.and_then(crate::stats::contours::VectorTileFormat::from_ext) {
        let spec = zarr_contour_spec(q)?;
        let mode = crate::stats::contours::VectorExtractMode::from_tile_algorithm(
            q.algorithm.as_deref(),
        )
        .map_err(|e| ZarrError::InvalidSelection {
            detail: e.to_string(),
        })?;
        let out_epsg = q.dst_crs.unwrap_or(4326);
        let out_crs = CrsModel::from_epsg(out_epsg).map_err(|e| ZarrError::UnsupportedCrs {
            crs: format!("EPSG:{out_epsg}"),
            detail: e.to_string(),
        })?;
        let mode_rs = if q.resample_explicit {
            q.resample_mode()
        } else if mode == crate::stats::contours::VectorExtractMode::Polygonize {
            ResampleMode::Nearest
        } else {
            ResampleMode::Bilinear
        };
        let plan = super::contours::build_vector_tile_plan(
            tms,
            tms_id,
            TileCoord { z, x, y },
            tile_size,
            q.algorithm.as_deref(),
            spec,
            mode_rs,
            q.buffer_explicit,
            q.buffer,
            vfmt,
        )
        .map_err(|e| ZarrError::InvalidSelection {
            detail: e.to_string(),
        })?;
        let cache_key = format!("{path}?{raw_query}#{validator}");
        let gpu = engine.gpu.as_deref().and_then(|g| g.temporal_cube_gpu());
        let rendered = engine
            .tile_cache
            .get_or_render(cache_key, || async {
                let (plane, render_spec, _halo) = render_zarr_rect_scalar_plane(
                    &store,
                    &sel_var,
                    &geo,
                    &selection,
                    &dst_crs,
                    plan.render_bbox,
                    plan.sample_w,
                    plan.sample_h,
                    q,
                    Some(plan.resample),
                    gpu,
                )
                .await
                .map_err(zarr_err_to_engine_err)?;
                let vals: Vec<f64> = if let Some(prog) = render_spec.expr.as_ref() {
                    plane
                        .into_iter()
                        .map(|v| {
                            if v.is_finite() {
                                prog.eval(&[v]) as f64
                            } else {
                                f64::NAN
                            }
                        })
                        .collect()
                } else {
                    plane.into_iter().map(f64::from).collect()
                };
                super::contours::encode_vector_tile_bytes(&plan, vals, &dst_crs, &out_crs, vfmt)
            })
            .await;
        engine.stats.tiles_served.fetch_add(1, Ordering::Relaxed);
        return match rendered {
            Ok(cached) => Ok(binary_ok_from_cached_tile(cached, if_none_match)),
            Err(e) => Ok(super::error_to_full_http_response(&e)),
        };
    }

    let ifd_w = sel_var.meta.shape[sel_var.dims.x_axis] as u32;
    let ifd_h = sel_var.meta.shape[sel_var.dims.y_axis] as u32;


    let (fmt, content_type) = parse_output_format(ext_opt, q.format.as_deref());

    let caps = ZarrCaps::from_env();
    // Key on the full request path + query (which carries extension, format, tilesize, TMS, etc.)
    // plus the store freshness validator — the same seam used by the other four route families.
    let cache_key = format!("{path}?{raw_query}#{validator}");

    let rendered = engine
        .tile_cache
        .get_or_render_with_etag(cache_key, || async {
            let mut q_res = q.clone();
            let auto_etag = match &selection {
                ZarrBandSelection::Single(_) => {
                    crate::stats::auto_rescale::resolve_zarr_rescale(
                        engine,
                        &store,
                        &hierarchy,
                        &sel_var,
                        q.group.as_deref(),
                        q.variable.as_deref(),
                        selection.single_band_idx(),
                        &mut q_res.rescale,
                        q.expression.as_deref(),
                        q.algorithm.as_deref(),
                        q.threshold,
                        q.unscale,
                        q.nodata,
                        &validator,
                    )
                    .await
                    .map_err(zarr_err_to_engine_err)?
                }
                ZarrBandSelection::Temporal(_) => {
                    if q.rescale.as_ref().is_some_and(|r| r.is_percentile()) {
                        return Err(zarr_err_to_engine_err(ZarrError::InvalidSelection {
                            detail: "rescale=auto / percentile rescale is not supported with temporal_op".into(),
                        }));
                    }
                    None
                }
            };
            let q = &q_res;
            let (rmin, rmax) = q.numeric_rescale().unwrap_or((0.0, 255.0));
            let style = SingleBandStyle {
                rescale_min: rmin,
                rescale_max: rmax,
                colormap: q.colormap(),
                resample: q.resample_mode(),
                format: fmt,
            };
            let use_wide_f64 = zarr_wide_f64_dtype(sel_var.meta, q, &selection).is_some()
                && matches!(fmt, OutputFormat::Npy | OutputFormat::RawF32);
            let styled_tif = fmt == OutputFormat::RawF32
                && (q.rescale.is_some()
                    || q.colormap_explicit
                    || q.custom_colormap_json.is_some()
                    || q.color_formula.is_some());
            let body = if !use_wide_f64 && tile_size == 256 && !q.needs_general_render() && !styled_tif {
                let plan = cogzilla_tiler::zarr::grid::build_zarr_tile_plan::<256>(
                    tms_id,
                    TileCoord { z, x, y },
                    &dst_crs,
                    tile_bounds,
                    &geo,
                );
                let Some(plan) = plan else {
                    return Err(crate::engine::EngineError::NotFound(format!(
                        "tile {tms_id}/{z}/{x}/{y} outside Zarr dataset bounds"
                    )));
                };
                let (c0, c1, r0, r1) = plan.src_pixel_bounds();
                let pad = 2u32;
                let wx0 = (c0.max(0) as u32).saturating_sub(pad);
                let wy0 = (r0.max(0) as u32).saturating_sub(pad);
                let wx1 = ((c1.max(0) as u32) + 1 + pad).min(ifd_w);
                let wy1 = ((r1.max(0) as u32) + 1 + pad).min(ifd_h);

                let gpu = engine.gpu.as_deref().and_then(|g| g.temporal_cube_gpu());
                let wb = read_zarr_window_for_query(
                    &store,
                    &sel_var,
                    &selection,
                    wx0,
                    wy0,
                    wx1,
                    wy1,
                    16,
                    &caps,
                    q,
                    gpu,
                )
                .await
                .map_err(zarr_err_to_engine_err)?;
                let refs = wb.block_refs();
                let src = configure_band_source(&wb, &refs, sel_var.meta.dtype, q, &selection);
                let store_url = q.url.as_deref().unwrap_or("");
                let lon_wrap_shift = geo.lon_0_360;
                let cache_key = engine.gpu.as_ref().and_then(|_| {
                    make_zarr_slab_key(
                        store_url,
                        &validator,
                        &sel_var.store_prefix,
                        &selection,
                        lon_wrap_shift,
                        &src,
                    )
                });
                let render_256 = |p: &CoordPlan<256>, s: &cogzilla_kernel::BandSource<'_>, st: &SingleBandStyle| -> Bytes {
                    if s.is_complex() {
                        let cm = q.complex_mode.unwrap_or(cogzilla_raster::ComplexMode::Amplitude);
                        let mut eff = *st;
                        if q.numeric_rescale().is_none() {
                            let (r0, r1) = cm.default_rescale();
                            eff.rescale_min = r0;
                            eff.rescale_max = r1;
                        }
                        if !q.colormap_explicit && cm == cogzilla_raster::ComplexMode::Phase {
                            eff.colormap = ColormapName::from_str_opt("twilight").unwrap_or(ColormapName::Viridis);
                        }
                        render_complex_tile::<256>(p, s, &eff, cm)
                    } else {
                        render_single_band::<256>(p, s, st)
                    }
                };
                match fmt {
                    OutputFormat::RawF32 => {
                        let raw = if !src.is_complex()
                            && let Some(ref gpu) = engine.gpu
                            && let Some(gpu_raw) = gpu
                                .try_render_single_band_f32_with_key(
                                    cache_key,
                                    &plan,
                                    &src,
                                    style.resample,
                                )
                                .await
                        {
                            engine.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                            gpu_raw
                        } else {
                            render_256(
                                &plan,
                                &src,
                                &SingleBandStyle {
                                    format: OutputFormat::RawF32,
                                    ..style
                                },
                            )
                        };
                        let opts = q.to_render_opts();
                        let kind = cogzilla_tiler::zarr::resolve_zarr_tif_dtype(
                            sel_var.meta.dtype,
                            &opts,
                            None,
                            matches!(selection, ZarrBandSelection::Temporal(_)),
                        );
                        cogzilla_tiler::zarr::encode_zarr_raw_tif(
                            &raw,
                            256,
                            256,
                            tile_bounds,
                            tms.epsg,
                            &opts,
                            kind,
                        )
                    }
                    OutputFormat::Npy => {
                        let raw = if !src.is_complex()
                            && let Some(ref gpu) = engine.gpu
                            && let Some(gpu_raw) = gpu
                                .try_render_single_band_f32_with_key(
                                    cache_key,
                                    &plan,
                                    &src,
                                    style.resample,
                                )
                                .await
                        {
                            engine.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                            gpu_raw
                        } else {
                            render_256(
                                &plan,
                                &src,
                                &SingleBandStyle {
                                    format: OutputFormat::RawF32,
                                    ..style
                                },
                            )
                        };
                        let plane: Vec<f32> = raw
                            .chunks_exact(4)
                            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                            .collect();
                        encode_zarr_npy(&plane, 256, 256, q.return_mask)
                    }
                    _ => {
                        if !src.is_complex()
                            && let Some(ref gpu) = engine.gpu
                            && let Some(gpu_bytes) = gpu
                                .try_render_single_band_with_key(cache_key, &plan, &src, &style)
                                .await
                        {
                            engine.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                            gpu_bytes
                        } else {
                            render_256(&plan, &src, &style)
                        }
                    }
                }
            } else {
                // General tile size, buffered tile, or expression/algorithm/colormap/color_formula
                let gpu = engine.gpu.as_deref().and_then(|g| g.temporal_cube_gpu());
                render_zarr_rect_bytes(
                    engine,
                    q.url.as_deref().unwrap_or(""),
                    &validator,
                    &store,
                    &sel_var,
                    &geo,
                    &selection,
                    &dst_crs,
                    tile_bounds,
                    tms.epsg,
                    out_dim,
                    out_dim,
                    q,
                    fmt,
                    gpu,
                )
                .await
                .map_err(zarr_err_to_engine_err)?
            };
            Ok((body, content_type, auto_etag))
        })
        .await;

    engine.stats.tiles_served.fetch_add(1, Ordering::Relaxed);
    match rendered {
        Ok(mut cached) => {
            if validator.starts_with("icechunk:") {
                cached.etag = Some(crate::tile_cache::compute_tile_etag(
                    Some(&validator),
                    &cached.bytes,
                ));
            }
            let mut resp = binary_ok_from_cached_tile(cached, if_none_match);
            let is_crs84 = tms_id == "WorldCRS84Quad";
            super::attach_geo_headers(&mut resp, tile_bounds, Some(tms.epsg), is_crs84);
            Ok(resp)
        }
        Err(e) => Ok(super::error_to_full_http_response(&e)),
    }
}

#[allow(clippy::too_many_arguments)]
async fn render_zarr_rect_scalar_plane(
    store: &ServerZarrStore,
    sel_var: &cogzilla_zarr::SelectedVariable<'_>,
    geo: &ZarrGeo,
    selection: &ZarrBandSelection,
    dst_crs: &CrsModel,
    dst_bounds: [f64; 4],
    out_w: u32,
    out_h: u32,
    q: &ZarrQuery,
    mode_override: Option<ResampleMode>,
    gpu: Option<&dyn TemporalCubeGpu>,
) -> Result<(Vec<f32>, ZarrRenderSpec, usize), ZarrError> {
    let spec = zarr_render_spec_from_query(q)?;
    cogzilla_tiler::zarr::render_zarr_rect_scalar_plane(
        store,
        server_zarr_caches(),
        sel_var,
        geo,
        selection,
        dst_crs,
        dst_bounds,
        out_w,
        out_h,
        &q.to_render_opts(),
        spec,
        mode_override,
        gpu,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn render_zarr_coords_to_bytes(
    engine: &TileEngine,
    store_url: &str,
    validator: &str,
    store: &ServerZarrStore,
    sel_var: &cogzilla_zarr::SelectedVariable<'_>,
    geo: &ZarrGeo,
    selection: &ZarrBandSelection,
    dst_crs: &CrsModel,
    dst_bounds: [f64; 4],
    dst_epsg: u16,
    out_w: u32,
    out_h: u32,
    poly_mask: Option<&crate::stats::PolygonMask>,
    q: &ZarrQuery,
    fmt: OutputFormat,
) -> Result<Bytes, ZarrError> {
    let spec = zarr_render_spec_from_query(q)?;
    cogzilla_tiler::zarr::render_zarr_coords_to_bytes(
        engine.gpu.as_deref(),
        Some(&engine.stats),
        server_zarr_caches(),
        store_url,
        validator,
        store,
        sel_var,
        geo,
        selection,
        dst_crs,
        dst_bounds,
        dst_epsg,
        out_w,
        out_h,
        poly_mask,
        &q.to_render_opts(),
        &spec,
        fmt,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn render_zarr_rect_bytes(
    engine: &TileEngine,
    store_url: &str,
    validator: &str,
    store: &ServerZarrStore,
    sel_var: &cogzilla_zarr::SelectedVariable<'_>,
    geo: &ZarrGeo,
    selection: &ZarrBandSelection,
    dst_crs: &CrsModel,
    dst_bounds: [f64; 4],
    dst_epsg: u16,
    out_w: u32,
    out_h: u32,
    q: &ZarrQuery,
    fmt: OutputFormat,
    _gpu: Option<&dyn TemporalCubeGpu>,
) -> Result<Bytes, ZarrError> {
    render_zarr_coords_to_bytes(
        engine,
        store_url,
        validator,
        store,
        sel_var,
        geo,
        selection,
        dst_crs,
        dst_bounds,
        dst_epsg,
        out_w,
        out_h,
        None,
        q,
        fmt,
    )
    .await
}

fn zarr_contour_spec(q: &ZarrQuery) -> Result<crate::stats::contours::ContourExtractSpec, ZarrError> {
    if let Some(msg) = q.algorithm_error.as_deref() {
        return Err(ZarrError::InvalidSelection {
            detail: msg.to_string(),
        });
    }
    crate::stats::contours::ContourExtractSpec::from_opts(
        q.contour_increment_f64,
        q.contour_minz_f64,
        q.contour_maxz_f64,
    )
    .map_err(|e| ZarrError::InvalidSelection {
        detail: e.to_string(),
    })
}

async fn handle_get_contours(
    engine: &Arc<TileEngine>,
    q: &ZarrQuery,
    raw_query: &str,
    if_none_match: Option<&str>,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let mode_extract = crate::stats::contours::VectorExtractMode::from_contours_route_algorithm(
        q.algorithm.as_deref(),
    )
    .map_err(|e| ZarrError::InvalidSelection {
        detail: e.to_string(),
    })?;
    let vfmt = match q.format.as_deref().map(str::trim) {
        None | Some("") => crate::stats::contours::VectorTileFormat::GeoJson,
        Some(ext) => crate::stats::contours::VectorTileFormat::from_ext(ext).ok_or_else(|| {
            ZarrError::InvalidSelection {
                detail: format!("unsupported /contours format '{ext}' (use geojson, mvt, or pbf)"),
            }
        })?,
    };
    let spec = zarr_contour_spec(q)?;
    let (store, hierarchy, validator) = open_store_and_hierarchy(&engine.store, q).await?;
    let eff_group = if q.group.is_none()
        && let Ok(root_g) = hierarchy.group(None)
        && let Ok(Some(pyr)) = MultiscalePyramid::discover(&hierarchy, &root_g, q.variable.as_deref())
    {
        Some(pyr.levels[0].group_path.clone())
    } else {
        q.group.clone()
    };
    let sel_var = select_variable(&hierarchy, eff_group.as_deref(), q.variable.as_deref())?;
    let group = hierarchy.group(eff_group.as_deref())?;
    let geo = resolve_geo_cached(
        q.url.as_deref(),
        &validator,
        &store,
        &group,
        eff_group.as_deref(),
        &sel_var.name,
        sel_var.meta,
    )
    .await?;
    let selection = resolve_zarr_selection(&store, &hierarchy, &group, &sel_var, q).await?;

    let dst_epsg = q.dst_crs.unwrap_or(4326);
    let dst_crs = CrsModel::from_epsg(dst_epsg).map_err(|e| ZarrError::UnsupportedCrs {
        crs: format!("EPSG:{dst_epsg}"),
        detail: e.to_string(),
    })?;

    let dst_bounds = if let Some(raw_bbox) = q.bbox_param {
        let (in_crs, in_epsg) = match q.bbox_crs.as_ref() {
            Some((c, e)) => (c.clone(), *e),
            None => match q.coord_crs {
                Some(code) => (
                    CrsModel::from_epsg(code).map_err(|e| ZarrError::UnsupportedCrs {
                        crs: format!("EPSG:{code}"),
                        detail: e.to_string(),
                    })?,
                    code,
                ),
                None => (CrsModel::Geographic, 4326),
            },
        };
        let norm_bbox = super::resolve_input_bbox(raw_bbox, Some(&in_crs))
            .map_err(|e| ZarrError::InvalidSelection { detail: e.to_string() })?;
        if in_epsg == dst_epsg {
            norm_bbox
        } else {
            reproject_bbox_between_crs(norm_bbox, &in_crs, &dst_crs)?
        }
    } else if dst_epsg == geo.crs.epsg.unwrap_or(4326)
        && ((dst_crs.is_wgs84_degrees() && geo.crs.model.is_wgs84_degrees())
            || (dst_crs.is_web_mercator() && geo.crs.model.is_web_mercator()))
    {
        geo.bounds
    } else {
        reproject_bbox_between_crs(geo.bounds, &geo.crs.model, &dst_crs)?
    };

    if q.width.is_some_and(|w| w < 2) || q.height.is_some_and(|h| h < 2) {
        return Err(ZarrError::InvalidSelection {
            detail: "contour grid width and height must be >= 2".into(),
        });
    }
    let ifd_w = sel_var.meta.shape[sel_var.dims.x_axis].max(2) as u32;
    let ifd_h = sel_var.meta.shape[sel_var.dims.y_axis].max(2) as u32;
    let max_dim = match q.max_size {
        Some(0) => 4096,
        Some(m) => m.clamp(2, 4096),
        None => crate::stats::contours::DEFAULT_CONTOUR_MAX_SIZE,
    };
    let (out_w, out_h) = match (q.width, q.height) {
        (Some(w), Some(h)) => (w.clamp(2, 4096), h.clamp(2, 4096)),
        (w_opt, h_opt) => {
            let aspect = ((dst_bounds[2] - dst_bounds[0]).abs()
                / (dst_bounds[3] - dst_bounds[1]).abs().max(1e-12))
            .clamp(0.05, 20.0);
            match (w_opt, h_opt) {
                (Some(w), None) => (
                    w.clamp(2, 4096),
                    (((w as f64) / aspect).round() as u32).clamp(2, 4096),
                ),
                (None, Some(h)) => (
                    (((h as f64) * aspect).round() as u32).clamp(2, 4096),
                    h.clamp(2, 4096),
                ),
                _ => {
                    let nat_max = ifd_w.max(ifd_h).max(2);
                    let scale = (max_dim as f64 / nat_max as f64).min(1.0);
                    let w = ((ifd_w as f64 * scale).round() as u32).clamp(2, 4096);
                    let h = ((ifd_h as f64 * scale).round() as u32).clamp(2, 4096);
                    (w, h)
                }
            }
        }
    };

    let mode = if q.resample_explicit {
        q.resample_mode()
    } else if mode_extract == crate::stats::contours::VectorExtractMode::Polygonize {
        ResampleMode::Nearest
    } else {
        ResampleMode::Bilinear
    };
    let (plane, render_spec, _halo) = render_zarr_rect_scalar_plane(
        &store,
        &sel_var,
        &geo,
        &selection,
        &dst_crs,
        dst_bounds,
        out_w,
        out_h,
        q,
        Some(mode),
        engine.gpu.as_deref().and_then(|g| g.temporal_cube_gpu()),
    )
    .await?;

    let vals: Vec<f64> = if let Some(prog) = render_spec.expr.as_ref() {
        plane
            .into_iter()
            .map(|v| {
                if v.is_finite() {
                    prog.eval(&[v]) as f64
                } else {
                    f64::NAN
                }
            })
            .collect()
    } else {
        plane.into_iter().map(f64::from).collect()
    };

    let grid = cogzilla_raster::ContourGrid::from_pixel_centers(
        dst_bounds,
        out_w as usize,
        out_h as usize,
        vals,
    )
    .map_err(|e| ZarrError::InvalidSelection { detail: e })?;
    let bytes = match vfmt {
        crate::stats::contours::VectorTileFormat::GeoJson => {
            crate::stats::contours::extract_vector_geojson(
                &grid,
                &dst_crs,
                &dst_crs,
                mode_extract,
                &spec,
            )
        }
        crate::stats::contours::VectorTileFormat::Mvt => {
            crate::stats::contours::extract_vector_mvt(&grid, dst_bounds, mode_extract, &spec, 0)
        }
    }
    .map_err(|e| ZarrError::InvalidSelection {
        detail: e.to_string(),
    })?;
    let etag_key = format!("zarr:contours:{out_w}x{out_h}?{raw_query}#{validator}");
    let mut resp = binary_ok_with_etag(Bytes::from(bytes), vfmt.content_type(), &etag_key, if_none_match);
    super::attach_geo_headers(&mut resp, dst_bounds, Some(dst_epsg), false);
    Ok(resp)
}

#[allow(clippy::too_many_arguments)]
async fn render_zarr_rect(
    engine: &TileEngine,
    store_url: &str,
    validator: &str,
    store: &ServerZarrStore,
    sel_var: &cogzilla_zarr::SelectedVariable<'_>,
    geo: &ZarrGeo,
    selection: &ZarrBandSelection,
    dst_crs: &CrsModel,
    dst_bounds: [f64; 4],
    dst_epsg: u16,
    out_w: u32,
    out_h: u32,
    q: &ZarrQuery,
    fmt: OutputFormat,
    content_type: &'static str,
    etag_key: &str,
    if_none_match: Option<&str>,
    gpu: Option<&dyn TemporalCubeGpu>,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let body = render_zarr_rect_bytes(
        engine,
        store_url,
        validator,
        store,
        sel_var,
        geo,
        selection,
        dst_crs,
        dst_bounds,
        dst_epsg,
        out_w,
        out_h,
        q,
        fmt,
        gpu,
    )
    .await?;
    let mut resp = binary_ok_with_etag(body, content_type, etag_key, if_none_match);
    super::attach_geo_headers(&mut resp, dst_bounds, Some(dst_epsg), false);
    Ok(resp)
}

#[allow(clippy::too_many_arguments)]
#[cfg(test)]
fn encode_zarr_plane(
    plane: &[f32],
    out_w: u32,
    out_h: u32,
    dst_bounds: [f64; 4],
    dst_epsg: u16,
    q: &ZarrQuery,
    spec: &ZarrRenderSpec,
    fmt: OutputFormat,
) -> Bytes {
    cogzilla_tiler::zarr::encode_zarr_plane_typed(
        plane,
        out_w,
        out_h,
        dst_bounds,
        dst_epsg,
        &q.to_render_opts(),
        spec,
        fmt,
        SampleType::Float32,
        false,
    )
}

async fn handle_point(io: &Arc<cogzilla_io::CogStore>, q: &ZarrQuery, coords: &str) -> Result<Response<Full<Bytes>>, ZarrError> {
    if q.expression.is_some() {
        let spec = zarr_render_spec_from_query(q)?;
    if let Some(ZarrAlg::Vector(name)) = spec.alg {
        return Err(ZarrError::InvalidSelection {
            detail: format!(
                "algorithm '{name}' is only supported on vector outputs (.mvt, .pbf, .geojson, or /contours)"
            ),
        });
    }
        if let Some(ref prog) = spec.expr
            && prog.halo_pixels() > 0
        {
            return Err(ZarrError::InvalidSelection {
                detail: format!(
                    "spatial operator '{}' requires a 2D neighborhood and cannot be evaluated on point queries",
                    prog.first_spatial_op_name().unwrap_or("focal")
                ),
            });
        }
    }
    let Some((xs, ys)) = coords.split_once(',') else {
        return Err(ZarrError::InvalidSelection {
            detail: format!("expected /zarr/point/{{lon}},{{lat}}, got {coords:?}"),
        });
    };
    let (Ok(px), Ok(py)) = (xs.trim().parse::<f64>(), ys.trim().parse::<f64>()) else {
        return Err(ZarrError::InvalidSelection {
            detail: format!("invalid coordinates {coords:?}"),
        });
    };
    let (store, hierarchy, validator) = open_store_and_hierarchy(io, q).await?;
    let sel_var = select_variable(&hierarchy, q.group.as_deref(), q.variable.as_deref())?;
    let group = hierarchy.group(q.group.as_deref())?;
    let geo = resolve_geo_cached(
        q.url.as_deref(),
        &validator,
        &store,
        &group,
        q.group.as_deref(),
        &sel_var.name,
        sel_var.meta,
    )
    .await?;
    let selection = resolve_zarr_selection(&store, &hierarchy, &group, &sel_var, q).await?;

    let (lon, lat) = if let Some(epsg) = q.coord_crs {
        let src_crs = CrsModel::from_epsg(epsg).map_err(|e| ZarrError::UnsupportedCrs {
            crs: format!("EPSG:{epsg}"),
            detail: e.to_string(),
        })?;
        let (lon, lat) = src_crs.to_lonlat_deg(px, py);
        let norm = normalize_geographic_lon(lon).ok_or_else(|| ZarrError::NotFound {
            key: format!("longitude {px} out of range"),
        })?;
        (norm, lat)
    } else {
        let lon = normalize_geographic_lon(px).ok_or_else(|| ZarrError::NotFound {
            key: format!("longitude {px} out of range"),
        })?;
        (lon, py)
    };

    let proj = crate::stats::point_batch::ZarrPointProjection::new(
        sel_var.meta,
        sel_var.dims.x_axis,
        sel_var.dims.y_axis,
        &geo,
    )?;
    let Some((col_f, row_f)) = proj.project_lonlat(lon, lat) else {
        return Err(ZarrError::NotFound {
            key: format!("point ({px}, {py}) outside Zarr dataset bounds"),
        });
    };
    let col = col_f.floor() as i32;
    let row = row_f.floor() as i32;
    if col < 0 || row < 0 || (col as i64) >= proj.ifd_w || (row as i64) >= proj.ifd_h {
        return Err(ZarrError::NotFound {
            key: format!("point ({px}, {py}) outside Zarr dataset bounds"),
        });
    }

    let caps = ZarrCaps::from_env();
    let wb = read_zarr_window_for_query(
        &store,
        &sel_var,
        &selection,
        col as u32,
        row as u32,
        (col as u32) + 1,
        (row as u32) + 1,
        1,
        &caps,
        q,
        None,
    )
    .await?;
    let refs = wb.block_refs();
    let src = configure_band_source(&wb, &refs, sel_var.meta.dtype, q, &selection);

    let val_json = if sel_var.meta.dtype.is_complex() && !selection.is_temporal() {
        let cm = q.complex_mode.unwrap_or(cogzilla_raster::ComplexMode::Amplitude);
        let (re, im) = src.sample_complex_checked(col, row);
        let v = cogzilla_kernel::project_complex(re, im, cm);
        if v.is_finite() { json!(v) } else { Value::Null }
    } else if sel_var.meta.dtype.needs_f64() || selection.is_temporal() {
        let v = src.sample_f64_checked(col, row);
        if v.is_nan() { Value::Null } else { json!(v) }
    } else {
        let v = src.sample_checked(col, row);
        if v.is_nan() { Value::Null } else { json!(v) }
    };

    let body = json!({
        "coordinates": [px, py],
        "values": [val_json],
        "band_names": ["b1"],
    });
    Ok(json_ok(&body, "application/json"))
}

async fn handle_preview(
    engine: &Arc<TileEngine>,
    q: &ZarrQuery,
    dims: Option<(u32, u32)>,
    ext: Option<&str>,
    raw_query: &str,
    if_none_match: Option<&str>,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let _spec = zarr_render_spec_from_query(q)?;
    let (store, hierarchy, validator) = open_store_and_hierarchy(&engine.store, q).await?;
    let sel_var = select_variable(&hierarchy, q.group.as_deref(), q.variable.as_deref())?;
    let group = hierarchy.group(q.group.as_deref())?;
    let geo = resolve_geo_cached(
        q.url.as_deref(),
        &validator,
        &store,
        &group,
        q.group.as_deref(),
        &sel_var.name,
        sel_var.meta,
    )
    .await?;
    let selection = resolve_zarr_selection(&store, &hierarchy, &group, &sel_var, q).await?;
    let mut q_res = q.clone();
    let auto_etag = match &selection {
        ZarrBandSelection::Single(_) => {
            crate::stats::auto_rescale::resolve_zarr_rescale(
                engine,
                &store,
                &hierarchy,
                &sel_var,
                q.group.as_deref(),
                q.variable.as_deref(),
                selection.single_band_idx(),
                &mut q_res.rescale,
                q.expression.as_deref(),
                q.algorithm.as_deref(),
                q.threshold,
                q.unscale,
                q.nodata,
                &validator,
            )
            .await?
        }
        ZarrBandSelection::Temporal(_) => {
            if q.rescale.as_ref().is_some_and(|r| r.is_percentile()) {
                return Err(ZarrError::InvalidSelection {
                    detail: "rescale=auto / percentile rescale is not supported with temporal_op".into(),
                });
            }
            None
        }
    };
    let q = &q_res;

    let ifd_w = sel_var.meta.shape[sel_var.dims.x_axis] as u32;
    let ifd_h = sel_var.meta.shape[sel_var.dims.y_axis] as u32;
    let (out_w, out_h) = match dims {
        Some((w, h)) => (w, h),
        None => {
            let max_s = q.max_size.unwrap_or(1024);
            if max_s == 0 || (ifd_w <= max_s && ifd_h <= max_s) {
                (ifd_w.min(2048), ifd_h.min(2048))
            } else {
                let scale = (max_s as f64) / (ifd_w.max(ifd_h) as f64);
                (
                    ((ifd_w as f64 * scale).round() as u32).max(1),
                    ((ifd_h as f64 * scale).round() as u32).max(1),
                )
            }
        }
    };

    let (fmt, content_type) = parse_output_format(ext, q.format.as_deref());
    let etag_key = match auto_etag {
        Some(tag) => format!("zarr:preview:{out_w}x{out_h}?{raw_query}#{validator}|{tag}"),
        None => format!("zarr:preview:{out_w}x{out_h}?{raw_query}#{validator}"),
    };
    render_zarr_rect(
        engine,
        q.url.as_deref().unwrap_or(""),
        &validator,
        &store,
        &sel_var,
        &geo,
        &selection,
        &geo.crs.model,
        geo.bounds,
        geo.crs.epsg.unwrap_or(4326),
        out_w,
        out_h,
        q,
        fmt,
        content_type,
        &etag_key,
        if_none_match,
        engine.gpu.as_deref().and_then(|g| g.temporal_cube_gpu()),
    )
    .await
}

fn reproject_bbox_between_crs(
    bbox: [f64; 4],
    src_crs: &CrsModel,
    dst_crs: &CrsModel,
) -> Result<[f64; 4], ZarrError> {
    let wgs_bbox = super::geo::bbox_to_wgs84(bbox, Some(src_crs)).map_err(|e| {
        ZarrError::InvalidSelection {
            detail: e.to_string(),
        }
    })?;
    super::geo::reproject_wgs84_bounds(wgs_bbox, dst_crs).map_err(|e| ZarrError::InvalidSelection {
        detail: e.to_string(),
    })
}

#[allow(clippy::too_many_arguments)]
async fn handle_bbox(
    engine: &Arc<TileEngine>,
    q: &ZarrQuery,
    bbox_str: &str,
    dims: Option<(u32, u32)>,
    ext: Option<&str>,
    raw_query: &str,
    if_none_match: Option<&str>,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let _spec = zarr_render_spec_from_query(q)?;
    let parts: Vec<f64> = bbox_str
        .split(',')
        .filter_map(|s| s.trim().parse::<f64>().ok())
        .collect();
    if parts.len() != 4 || parts.iter().any(|v| !v.is_finite()) {
        return Err(ZarrError::InvalidSelection {
            detail: format!("invalid bbox {bbox_str:?} (expected minx,miny,maxx,maxy)"),
        });
    }
    let (mut minx, miny, mut maxx, maxy) = (parts[0], parts[1], parts[2], parts[3]);
    let coord_epsg = q.coord_crs.unwrap_or(4326);
    let coord_crs = CrsModel::from_epsg(coord_epsg).map_err(|e| ZarrError::UnsupportedCrs {
        crs: format!("EPSG:{coord_epsg}"),
        detail: e.to_string(),
    })?;
    if coord_crs.is_geographic() && minx > maxx {
        maxx += 360.0;
    }
    if minx >= maxx || miny >= maxy {
        return Err(ZarrError::InvalidSelection {
            detail: format!("invalid bbox ordering ({minx},{miny},{maxx},{maxy})"),
        });
    }
    let _ = &mut minx;

    let dst_epsg = q.dst_crs.unwrap_or(coord_epsg);
    let dst_crs = if dst_epsg == coord_epsg {
        coord_crs.clone()
    } else {
        CrsModel::from_epsg(dst_epsg).map_err(|e| ZarrError::UnsupportedCrs {
            crs: format!("EPSG:{dst_epsg}"),
            detail: e.to_string(),
        })?
    };
    let dst_bounds = if dst_epsg == coord_epsg {
        [minx, miny, maxx, maxy]
    } else {
        reproject_bbox_between_crs([minx, miny, maxx, maxy], &coord_crs, &dst_crs)?
    };

    let (store, hierarchy, validator) = open_store_and_hierarchy(&engine.store, q).await?;
    let sel_var = select_variable(&hierarchy, q.group.as_deref(), q.variable.as_deref())?;
    let group = hierarchy.group(q.group.as_deref())?;
    let geo = resolve_geo_cached(
        q.url.as_deref(),
        &validator,
        &store,
        &group,
        q.group.as_deref(),
        &sel_var.name,
        sel_var.meta,
    )
    .await?;
    let selection = resolve_zarr_selection(&store, &hierarchy, &group, &sel_var, q).await?;
    let mut q_res = q.clone();
    let auto_etag = match &selection {
        ZarrBandSelection::Single(_) => {
            crate::stats::auto_rescale::resolve_zarr_rescale(
                engine,
                &store,
                &hierarchy,
                &sel_var,
                q.group.as_deref(),
                q.variable.as_deref(),
                selection.single_band_idx(),
                &mut q_res.rescale,
                q.expression.as_deref(),
                q.algorithm.as_deref(),
                q.threshold,
                q.unscale,
                q.nodata,
                &validator,
            )
            .await?
        }
        ZarrBandSelection::Temporal(_) => {
            if q.rescale.as_ref().is_some_and(|r| r.is_percentile()) {
                return Err(ZarrError::InvalidSelection {
                    detail: "rescale=auto / percentile rescale is not supported with temporal_op".into(),
                });
            }
            None
        }
    };
    let q = &q_res;

    let (out_w, out_h) = dims.unwrap_or((256, 256));
    let (fmt, content_type) = parse_output_format(ext, q.format.as_deref());
    let etag_key = match auto_etag {
        Some(tag) => format!("zarr:bbox:{bbox_str}:{out_w}x{out_h}?{raw_query}#{validator}|{tag}"),
        None => format!("zarr:bbox:{bbox_str}:{out_w}x{out_h}?{raw_query}#{validator}"),
    };
    render_zarr_rect(
        engine,
        q.url.as_deref().unwrap_or(""),
        &validator,
        &store,
        &sel_var,
        &geo,
        &selection,
        &dst_crs,
        dst_bounds,
        dst_epsg,
        out_w,
        out_h,
        q,
        fmt,
        content_type,
        &etag_key,
        if_none_match,
        engine.gpu.as_deref().and_then(|g| g.temporal_cube_gpu()),
    )
    .await
}

// ============================================================================
// STAC format-polymorphic Zarr bridge (#715)
// ============================================================================

/// Opened Zarr variable handle reusable across `/stac/*` format-polymorphic routes (#715, #855).
pub(crate) type OpenedZarrAsset =
    cogzilla_tiler::zarr::OpenedZarrAsset<Arc<cogzilla_io::CogStore>>;

/// Open a STAC Zarr asset via the shared `ZarrCaches` & `CogStore` pipeline (#715, #855).
#[allow(clippy::too_many_arguments)]
pub(crate) async fn open_zarr_asset(
    io: &Arc<cogzilla_io::CogStore>,
    href: &str,
    variable_hint: Option<&str>,
    group_hint: Option<&str>,
    sel: &[String],
    bidx_0based: Option<u64>,
    decode_times: bool,
    cube_vars_hint: Option<&[String]>,
    require_pinned: bool,
) -> Result<Arc<OpenedZarrAsset>, crate::engine::EngineError> {
    Box::pin(cogzilla_tiler::zarr::open_zarr_asset(
        io,
        server_zarr_caches(),
        href,
        variable_hint,
        group_hint,
        sel,
        bidx_0based,
        decode_times,
        cube_vars_hint,
        require_pinned,
    ))
    .await
    .map_err(Into::into)
}

/// Build `/stac/info` metadata JSON matching `/zarr/info` for a Zarr STAC asset.
pub(crate) fn build_zarr_asset_info_value(z: &OpenedZarrAsset) -> Value {
    cogzilla_tiler::zarr::build_zarr_asset_info_value(z)
}

pub(crate) fn zarr_zoom_range(tms: &crate::tms::TmsDef, z: &OpenedZarrAsset) -> (u8, u8) {
    cogzilla_tiler::zarr::zarr_zoom_range(tms, z)
}

pub(crate) fn zarr_asset_covers_bbox(
    z: &OpenedZarrAsset,
    dst_crs: &CrsModel,
    dst_bounds: [f64; 4],
) -> bool {
    cogzilla_tiler::zarr::zarr_asset_covers_bbox(z, dst_crs, dst_bounds)
}

/// Sample an `OpenedZarrAsset` into an `(out_w * out_h)` `f32` plane over `(dst_bounds, dst_crs)`
/// for multi-asset STAC compositing & band math.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn sample_zarr_plane(
    z: &OpenedZarrAsset,
    dst_bounds: [f64; 4],
    dst_crs: &CrsModel,
    out_w: u32,
    out_h: u32,
    poly_mask: Option<&crate::stats::PolygonMask>,
    resample: ResampleMode,
    nodata_override: Option<f32>,
    unscale: bool,
    native_preview: bool,
) -> Result<Vec<f32>, crate::engine::EngineError> {
    Box::pin(cogzilla_tiler::zarr::sample_zarr_plane(
        z,
        dst_bounds,
        dst_crs,
        out_w,
        out_h,
        poly_mask,
        resample,
        nodata_override,
        unscale,
        native_preview,
    ))
    .await
    .map_err(Into::into)
}

/// Footprint validity check for an `OpenedZarrAsset` without fetching chunks.
pub(crate) fn sample_zarr_footprint(
    z: &OpenedZarrAsset,
    dst_bounds: [f64; 4],
    dst_crs: &CrsModel,
    out_w: u32,
    out_h: u32,
    poly_mask: Option<&crate::stats::PolygonMask>,
) -> Vec<bool> {
    cogzilla_tiler::zarr::sample_zarr_footprint(z, dst_bounds, dst_crs, out_w, out_h, poly_mask)
}

/// Exact single-point query against an `OpenedZarrAsset`, returning `{coordinates, values, band_names}`.
pub(crate) async fn query_zarr_point_value(
    z: &OpenedZarrAsset,
    lon: f64,
    lat: f64,
    orig_x: f64,
    orig_y: f64,
    unscale: bool,
    nodata_override: Option<f32>,
) -> Result<Value, crate::engine::EngineError> {
    let pt = Box::pin(cogzilla_tiler::zarr::query_zarr_point_value(
        z,
        lon,
        lat,
        orig_x,
        orig_y,
        unscale,
        nodata_override,
    ))
    .await?;
    Ok(json!({
        "coordinates": pt.coordinates,
        "values": pt.values,
        "band_names": pt.band_names,
    }))
}

/// Compute single-asset statistics JSON `{ "b1": ... }` for a Zarr STAC asset.
pub(crate) async fn compute_zarr_asset_stats(
    engine: &TileEngine,
    z: &OpenedZarrAsset,
    max_size: u32,
    unscale: bool,
    nodata_override: Option<f32>,
    opts: &crate::stats::StatsOptions,
) -> Result<Value, crate::engine::EngineError> {
    Box::pin(cogzilla_tiler::zarr::compute_zarr_asset_stats_json(
        engine.gpu.as_deref(),
        Some(&engine.stats),
        z,
        max_size,
        unscale,
        nodata_override,
        opts,
    ))
    .await
    .map_err(Into::into)
}

/// Exact analytical coverage-weighted zonal statistics on a single Zarr STAC asset.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn compute_zarr_polygon_stats(
    engine: &TileEngine,
    z: &OpenedZarrAsset,
    mask: &crate::stats::PolygonMask,
    area_weighted: bool,
    unscale: bool,
    nodata_override: Option<f32>,
    opts: &crate::stats::StatsOptions,
) -> Result<Value, crate::engine::EngineError> {
    Box::pin(cogzilla_tiler::zarr::compute_zarr_polygon_stats(
        engine.gpu.as_deref(),
        Some(&engine.stats),
        z,
        mask,
        area_weighted,
        unscale,
        nodata_override,
        opts,
    ))
    .await
    .map_err(Into::into)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;
    use std::time::Duration;
    use cogzilla_zarr::hierarchy::BoxFuture;
    use cogzilla_zarr::SUPPORTED_CODECS;

    /// Asserts every single row of #388's failure-to-HTTP-status table: both the status code AND
    /// that the JSON `detail` message names the offending thing.
    #[test]
    fn status_table_covers_every_row_of_issue_388() {
        let cases: Vec<(ZarrError, StatusCode, &str)> = vec![
            (
                ZarrError::NotAZarrStore {
                    searched: "zarr.json, .zmetadata, .zgroup, .zarray",
                },
                StatusCode::BAD_REQUEST,
                "zarr.json",
            ),
            (
                ZarrError::NotFound {
                    key: "s3://bucket/missing.zarr".into(),
                },
                StatusCode::NOT_FOUND,
                "missing.zarr",
            ),
            (
                ZarrError::UpstreamRefused {
                    key: "s3://private/store".into(),
                    status: 403,
                },
                StatusCode::FORBIDDEN,
                "403",
            ),
            (
                ZarrError::UpstreamTimeout {
                    key: "https://example.com/zarr.json".into(),
                    detail: "timed out".into(),
                },
                StatusCode::GATEWAY_TIMEOUT,
                "zarr.json",
            ),
            (
                ZarrError::UpstreamError {
                    key: "https://example.com/c/0/0".into(),
                    detail: "truncated".into(),
                },
                StatusCode::BAD_GATEWAY,
                "c/0/0",
            ),
            (
                ZarrError::AmbiguousVariable {
                    available: vec!["temp".into(), "precip".into()],
                },
                StatusCode::BAD_REQUEST,
                "precip",
            ),
            (
                ZarrError::SelOutOfRange {
                    dim: "time".into(),
                    requested: "2025-01-01".into(),
                    min: "2000-01-01".into(),
                    max: "2000-06-01".into(),
                },
                StatusCode::BAD_REQUEST,
                "2000-06-01",
            ),
            (
                ZarrError::InvalidSel {
                    detail: "conflicting sel methods for dimension \"time\"".into(),
                },
                StatusCode::BAD_REQUEST,
                "conflicting",
            ),
            (
                ZarrError::UnsupportedRank(1),
                StatusCode::BAD_REQUEST,
                "1",
            ),
            (
                ZarrError::IrregularGrid {
                    dim: "x".into(),
                    index: 3,
                    detail: "non-uniform spacing".into(),
                },
                StatusCode::BAD_REQUEST,
                "index 3",
            ),
            (
                ZarrError::UnsupportedCrs {
                    crs: "polyconic".into(),
                    detail: "not modelled".into(),
                },
                StatusCode::BAD_REQUEST,
                "polyconic",
            ),
            (
                ZarrError::UnsupportedCodec {
                    codec: "mystery".into(),
                    chunk_key: "c/0/0".into(),
                    supported: SUPPORTED_CODECS,
                },
                StatusCode::NOT_IMPLEMENTED,
                "zstd",
            ),
            (
                ZarrError::MissingChunk {
                    chunk_key: "temp/c/1/2".into(),
                },
                StatusCode::BAD_GATEWAY,
                "temp/c/1/2",
            ),
            (
                ZarrError::Codec {
                    codec: "sharding_indexed".into(),
                    chunk_key: "data/c/0/0".into(),
                    detail: "crc32c mismatch".into(),
                },
                StatusCode::BAD_GATEWAY,
                "data/c/0/0",
            ),
            (
                ZarrError::CapExceeded {
                    kind: "covering chunk count",
                    computed: 512,
                    cap: 256,
                },
                StatusCode::BAD_REQUEST,
                "512",
            ),
        ];

        for (err, expected_status, expected_substr) in cases {
            let resp = zarr_error_to_response(&err);
            assert_eq!(resp.status(), expected_status, "wrong status for {err}");
            assert!(
                err.to_string().contains(expected_substr),
                "message {:?} missing {:?}",
                err.to_string(),
                expected_substr
            );
        }
    }

    #[tokio::test]
    async fn zarr_remote_chunk_cache_singleflights_16_concurrent_misses() {
        let cache = Arc::new(cogzilla_tiler::zarr::ZarrRemoteChunkCache::new(1024 * 1024));
        let fetches = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut handles = Vec::new();
        for _ in 0..16 {
            let c = cache.clone();
            let f = fetches.clone();
            handles.push(tokio::spawn(async move {
                c.get_or_fetch("https://example.invalid/store.zarr/elev/0.0", || async {
                    f.fetch_add(1, Ordering::SeqCst);
                    tokio::time::sleep(Duration::from_millis(10)).await;
                    Ok(Some(Bytes::from_static(b"chunk-payload")))
                })
                .await
                .unwrap()
                .unwrap()
            }));
        }
        for h in handles {
            assert_eq!(h.await.unwrap(), b"chunk-payload");
        }
        assert_eq!(
            fetches.load(Ordering::SeqCst),
            1,
            "16 concurrent misses must coalesce into 1 upstream fetch"
        );
        assert_eq!(cache.inflight_len(), 0, "idle inflight lock must be pruned");
    }

    #[test]
    fn encode_zarr_npy_writes_valid_header_and_rio_tiler_f32_mask() {
        let plane = [12.5f32, f32::NAN, -3.25, 0.0];
        let with_mask = encode_zarr_npy(&plane, 2, 2, true);
        let (shape, start) = cogzilla_kernel::f32_npy_shape(&with_mask)
            .expect("encode_zarr_npy must produce a valid <f4 .npy header");
        assert_eq!(shape, vec![2, 2, 2]);
        let vals: Vec<f32> = with_mask[start..]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        // Data plane: NaN replaced by 0.0, valid values preserved
        assert_eq!(&vals[0..4], &[12.5, 0.0, -3.25, 0.0]);
        // Mask plane: f32::MAX where valid, f32::MIN where masked
        assert_eq!(&vals[4..8], &[f32::MAX, f32::MIN, f32::MAX, f32::MAX]);

        let no_mask = encode_zarr_npy(&plane, 2, 2, false);
        let (shape_nm, start_nm) = cogzilla_kernel::f32_npy_shape(&no_mask)
            .expect("return_mask=false must produce a valid <f4 .npy header");
        assert_eq!(shape_nm, vec![1, 2, 2]);
        let vals_nm: Vec<f32> = no_mask[start_nm..]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(vals_nm, vec![12.5, 0.0, -3.25, 0.0]);
    }

    #[test]
    fn multiscale_downsample_factor_handles_cross_crs_mercator_over_epsg4326() {
        // 128x128 EPSG:4326 base level over 1 deg x 1 deg -> 0.0078125 deg/px
        let base_res = 1.0 / 128.0;
        let tms = require_tms("WebMercatorQuad").unwrap();
        let b_z10 = tms.tile_bounds(10, 163, 396, 0.0, 256).unwrap();
        let b_z5 = tms.tile_bounds(5, 5, 12, 0.0, 256).unwrap();
        let f_z10 = multiscale_downsample_factor(
            &CrsModel::Epsg3857,
            b_z10,
            256,
            &CrsModel::Geographic,
            base_res,
        );
        let f_z5 = multiscale_downsample_factor(
            &CrsModel::Epsg3857,
            b_z5,
            256,
            &CrsModel::Geographic,
            base_res,
        );
        // At z=10 (~152 m/px ~= 0.0011 deg/px), factor must be < 1.0 (selects finest level 0).
        assert!(f_z10 < 1.0, "expected z10 downsample < 1.0, got {f_z10}");
        // At z=5 (~4892 m/px ~= 0.035 deg/px), factor must be > 4.0 (selects 4x coarser overview).
        assert!(f_z5 > 4.0 && f_z5 < 8.0, "expected z5 downsample in (4, 8), got {f_z5}");
    }

    #[test]
    fn zarr_query_parses_dst_crs_and_shape_mask() {
        let parsed = super::super::query::parse_zarr_request(
            "url=file:///tmp/x.zarr&coord_crs=EPSG:4326&dst_crs=EPSG:3857&shape_mask=false",
        );
        let super::super::query::FamilyParams::Zarr(zp) = parsed.family else {
            unreachable!()
        };
        let q = ZarrQuery::from_parts(parsed.common, *zp);
        assert_eq!(q.coord_crs, Some(4326));
        assert_eq!(q.dst_crs, Some(3857));
        assert!(!q.shape_mask);

        // Unsupported dst_crs preserves raw EPSG code so handlers return 400 instead of silently falling back.
        let bad = super::super::query::parse_zarr_request("dst_crs=EPSG:9999");
        let super::super::query::FamilyParams::Zarr(zp_bad) = bad.family else {
            unreachable!()
        };
        let q_bad = ZarrQuery::from_parts(bad.common, *zp_bad);
        assert_eq!(q_bad.dst_crs, Some(9999));
        assert!(q_bad.shape_mask, "shape_mask defaults to true");
        assert!(q_bad.area_weighted, "area_weighted defaults to true");

        let st = super::super::query::parse_zarr_request(
            "categorical=true&c=10&c=20&p=10&p=90&histogram_bins=5&histogram_range=0,100&area_weighted=false",
        );
        let super::super::query::FamilyParams::Zarr(zp_st) = st.family else {
            unreachable!()
        };
        let q_st = ZarrQuery::from_parts(st.common, *zp_st);
        assert!(!q_st.area_weighted);
        let opts = q_st.stats_opts.expect("valid stats opts");
        assert!(opts.categorical);
        assert_eq!(opts.categories, Some(vec![10.0, 20.0]));
        assert_eq!(opts.percentiles, vec![10.0, 90.0]);
        assert_eq!(opts.histogram_bins, 5);
        assert_eq!(opts.histogram_range, Some((0.0, 100.0)));
    }

    #[test]
    fn reproject_bbox_between_crs_handles_4326_to_3857_and_back() {
        let wgs = [-122.5, 37.5, -122.0, 38.0];
        let m = reproject_bbox_between_crs(wgs, &CrsModel::Geographic, &CrsModel::Epsg3857)
            .expect("4326 -> 3857");
        assert!(m[0] < m[2] && m[1] < m[3]);
        assert!((m[0] - (-13636637.0)).abs() < 2000.0);
        let back = reproject_bbox_between_crs(m, &CrsModel::Epsg3857, &CrsModel::Geographic)
            .expect("3857 -> 4326");
        for i in 0..4 {
            assert!(
                (back[i] - wgs[i]).abs() < 1e-4,
                "roundtrip mismatch at {i}: {} vs {}",
                back[i],
                wgs[i]
            );
        }
    }

    #[tokio::test]
    async fn shard_index_cache_deduplicates_concurrent_fetches_and_bounds_memory() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let cache = Arc::new(cogzilla_tiler::zarr::ZarrShardIndexCache::new(64));
        let calls = Arc::new(AtomicUsize::new(0));

        // 8 concurrent callers for the same shard footer should trigger exactly 1 upstream fetch.
        let mut handles = Vec::new();
        for _ in 0..8 {
            let c = Arc::clone(&cache);
            let n = Arc::clone(&calls);
            handles.push(tokio::spawn(async move {
                c.get_or_fetch("https://example.com/c/0/0#suffix:16", || async move {
                    n.fetch_add(1, Ordering::SeqCst);
                    tokio::time::sleep(std::time::Duration::from_millis(15)).await;
                    Ok(Some((Bytes::from(vec![7u8; 16]), 4096)))
                })
                .await
                .unwrap()
            }));
        }
        for h in handles {
            let (raw, tot) = h.await.unwrap().unwrap();
            assert_eq!(raw.len(), 16);
            assert_eq!(tot, 4096);
        }
        assert_eq!(calls.load(Ordering::SeqCst), 1, "singleflight must collapse 8 callers to 1 fetch");

        // Overflow the 64-byte budget with 6× 16-byte entries and verify eviction bounds memory.
        for i in 0..6 {
            cache.put(Arc::from(format!("k{i}")), Bytes::from(vec![i as u8; 16]), 1024);
        }
        assert!(cache.len() <= 4, "LRU budget must cap entries to <= 4 (64B / 16B)");
        cache.clear();
        assert!(cache.is_empty());
    }

    #[test]
    fn zarr_render_spec_applies_algorithms_expr_colormap_and_color_formula() {
        let parse_q = |qs: &str| {
            let parsed = super::super::query::parse_zarr_request(qs);
            let super::super::query::FamilyParams::Zarr(zp) = parsed.family else {
                unreachable!()
            };
            ZarrQuery::from_parts(parsed.common, *zp)
        };

        // 1. Unknown algorithm and invalid expression/color_formula must fail validation.
        for bad_qs in [
            "url=/tmp/a.zarr&algorithm=not_an_alg",
            "url=/tmp/a.zarr&expression=b1+b2",
            "url=/tmp/a.zarr&color_formula=NotAFormula 1.0",
            "url=/tmp/a.zarr&colormap={bad_json}",
        ] {
            let q = parse_q(bad_qs);
            assert!(
                zarr_render_spec_from_query(&q).is_err(),
                "expected ZarrRenderSpec error for {bad_qs}"
            );
        }

        // 2. Expression b1*2+5 transforms plane values exactly in .npy output.
        let q_expr = parse_q("url=/tmp/a.zarr&expression=b1*2+5");
        let spec_expr = zarr_render_spec_from_query(&q_expr).unwrap();
        let plane = vec![10.0f32, 20.0, 30.0, 40.0];
        let npy = encode_zarr_plane(
            &plane,
            2,
            2,
            [0.0, 0.0, 2.0, 2.0],
            3857,
            &q_expr,
            &spec_expr,
            OutputFormat::Npy,
        );
        // Header ends at newline; data is 4 f32s + 4 mask f32s.
        let hdr_end = npy.iter().position(|&b| b == b'\n').unwrap() + 1;
        let vals: Vec<f32> = npy[hdr_end..hdr_end + 16]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        assert_eq!(vals, vec![25.0, 45.0, 65.0, 85.0]);

        // 3. Slope on a 45-degree ramp (dz/dx = 1.0, dz/dy = 0.0) produces 45.0 deg.
        let q_slope = parse_q("url=/tmp/a.zarr&algorithm=slope");
        let spec_slope = zarr_render_spec_from_query(&q_slope).unwrap();
        let ramp: Vec<f32> = (0..9).map(|i| (i % 3) as f32).collect();
        let npy_s = encode_zarr_plane(
            &ramp,
            3,
            3,
            [0.0, 0.0, 3.0, 3.0],
            3857,
            &q_slope,
            &spec_slope,
            OutputFormat::Npy,
        );
        let hdr_s = npy_s.iter().position(|&b| b == b'\n').unwrap() + 1;
        let center_slope = f32::from_le_bytes([
            npy_s[hdr_s + 16],
            npy_s[hdr_s + 17],
            npy_s[hdr_s + 18],
            npy_s[hdr_s + 19],
        ]);
        assert!((center_slope - 45.0).abs() < 1e-3, "expected 45 deg slope, got {center_slope}");

        // 4. Hillshade PNG differs from raw PNG on a sloped ramp.
        let q_raw = parse_q("url=/tmp/a.zarr");
        let spec_raw = zarr_render_spec_from_query(&q_raw).unwrap();
        let png_raw = encode_zarr_plane(&ramp, 3, 3, [0.0, 0.0, 3.0, 3.0], 3857, &q_raw, &spec_raw, OutputFormat::Png);

        let q_hs = parse_q("url=/tmp/a.zarr&algorithm=hillshade");
        let spec_hs = zarr_render_spec_from_query(&q_hs).unwrap();
        let png_hs = encode_zarr_plane(&ramp, 3, 3, [0.0, 0.0, 3.0, 3.0], 3857, &q_hs, &spec_hs, OutputFormat::Png);
        assert_ne!(png_raw, png_hs, "hillshade PNG must differ from raw unshaded PNG");

        let q_mhs = parse_q("url=/tmp/a.zarr&algorithm=multidirectional_hillshade");
        let spec_mhs = zarr_render_spec_from_query(&q_mhs).unwrap();
        let png_mhs = encode_zarr_plane(&ramp, 3, 3, [0.0, 0.0, 3.0, 3.0], 3857, &q_mhs, &spec_mhs, OutputFormat::Png);
        assert_ne!(png_raw, png_mhs, "multidirectional_hillshade PNG must differ from raw PNG");

        let q_sr = parse_q("url=/tmp/a.zarr&algorithm=shaded_relief&rescale=0,2&multidirectional=true&blend_intensity=0.7");
        let spec_sr = zarr_render_spec_from_query(&q_sr).unwrap();
        let png_sr = encode_zarr_plane(&ramp, 3, 3, [0.0, 0.0, 3.0, 3.0], 3857, &q_sr, &spec_sr, OutputFormat::Png);
        assert!(matches!(png_sr[25], 2 | 6));
        assert_ne!(png_sr, png_raw, "shaded_relief PNG must differ from raw PNG");
        let npy_sr = encode_zarr_plane(&ramp, 3, 3, [0.0, 0.0, 3.0, 3.0], 3857, &q_sr, &spec_sr, OutputFormat::Npy);
        let npy_sr_hdr = std::str::from_utf8(&npy_sr[10..npy_sr.iter().position(|&b| b == b'\n').unwrap() + 1]).unwrap();
        assert!(npy_sr_hdr.contains("'descr': '|u1'"), "shaded_relief NPY must be uint8, got {npy_sr_hdr}");
        assert!(npy_sr_hdr.contains("'shape': (4, 3, 3)"), "shaded_relief NPY must be (4, H, W), got {npy_sr_hdr}");

        // 4b. Curvature on oblique z = 1e-3 * x * y evaluates z_xy != 0 (Gaussian = -1e-6) and
        // scales EPSG:4326 geographic degree boxes into metres^-1.
        let saddle: Vec<f32> = (0..9)
            .map(|i| {
                let x = ((i % 3) as f64 - 1.0) * 10.0;
                let y = (1.0 - (i / 3) as f64) * 10.0;
                (1e-3 * x * y) as f32
            })
            .collect();
        let q_kg = parse_q("url=/tmp/a.zarr&algorithm=curvature&algorithm_params=%7B%22kind%22%3A%22gaussian%22%7D");
        let spec_kg = zarr_render_spec_from_query(&q_kg).unwrap();
        let npy_kg = encode_zarr_plane(&saddle, 3, 3, [0.0, 0.0, 30.0, 30.0], 3857, &q_kg, &spec_kg, OutputFormat::Npy);
        let hdr_kg = npy_kg.iter().position(|&b| b == b'\n').unwrap() + 1;
        let center_k = f32::from_le_bytes(npy_kg[hdr_kg + 16..hdr_kg + 20].try_into().unwrap());
        assert!((center_k + 1e-6).abs() < 1e-8, "zarr gaussian saddle expected -1e-6, got {center_k}");
        // EPSG:4326 degree grid around equator -> metres conversion scales down deg^2 to physical m^-1.
        let npy_geo = encode_zarr_plane(&saddle, 3, 3, [0.0, 0.0, 0.0003, 0.0003], 4326, &q_kg, &spec_kg, OutputFormat::Npy);
        let hdr_g = npy_geo.iter().position(|&b| b == b'\n').unwrap() + 1;
        let center_kg = f32::from_le_bytes(npy_geo[hdr_g + 16..hdr_g + 20].try_into().unwrap());
        assert!(center_kg.abs() > 0.0 && center_kg.abs() < 1e-4, "4326 Gaussian must stay in m^-2, got {center_kg}");
        // Default PNG colormap for curvature uses diverging rdbu_r (different from viridis).
        let q_cm = parse_q("url=/tmp/a.zarr&algorithm=curvature");
        let spec_cm = zarr_render_spec_from_query(&q_cm).unwrap();
        let png_cm = encode_zarr_plane(&saddle, 3, 3, [0.0, 0.0, 30.0, 30.0], 3857, &q_cm, &spec_cm, OutputFormat::Png);
        assert_eq!(&png_cm[0..4], b"\x89PNG");

        // 4c. TRI, Roughness, and TPI match GDAL 3x3 exact formulas in Zarr.
        let spike: Vec<f32> = vec![10.0, 12.0, 14.0, 8.0, 25.0, 11.0, 6.0, 9.0, 15.0];
        for (qs, expected) in [
            ("url=/tmp/a.zarr&algorithm=roughness", 19.0f32),
            ("url=/tmp/a.zarr&algorithm=tpi", 14.375f32),
        ] {
            let q = parse_q(qs);
            let sp = zarr_render_spec_from_query(&q).unwrap();
            let npy = encode_zarr_plane(&spike, 3, 3, [0.0, 0.0, 3.0, 3.0], 3857, &q, &sp, OutputFormat::Npy);
            let h = npy.iter().position(|&b| b == b'\n').unwrap() + 1;
            let got = f32::from_le_bytes(npy[h + 16..h + 20].try_into().unwrap());
            assert!((got - expected).abs() < 1e-4, "{qs}: got={got} want={expected}");
        }

        // 5. Rescaled custom JSON colormap must scale [rmin, rmax] -> [0, 255] (inv_range = 255 / denom),
        // producing the exact same PNG as direct lookup on [0.0, 255.0].
        let cm_qs = "colormap=%7B%220%22%3A%5B255%2C0%2C0%2C255%5D%2C%22255%22%3A%5B0%2C0%2C255%2C255%5D%7D";
        let q_cm_rescaled = parse_q(&format!("url=/tmp/a.zarr&rescale=0,100&{cm_qs}"));
        let spec_cm_rescaled = zarr_render_spec_from_query(&q_cm_rescaled).unwrap();
        let png_cm_rescaled = encode_zarr_plane(
            &[0.0, 100.0],
            2,
            1,
            [0.0, 0.0, 2.0, 1.0],
            3857,
            &q_cm_rescaled,
            &spec_cm_rescaled,
            OutputFormat::Png,
        );
        let q_cm_direct = parse_q(&format!("url=/tmp/a.zarr&{cm_qs}"));
        let spec_cm_direct = zarr_render_spec_from_query(&q_cm_direct).unwrap();
        let png_cm_direct = encode_zarr_plane(
            &[0.0, 255.0],
            2,
            1,
            [0.0, 0.0, 2.0, 1.0],
            3857,
            &q_cm_direct,
            &spec_cm_direct,
            OutputFormat::Png,
        );
        assert_eq!(
            png_cm_rescaled, png_cm_direct,
            "rescaled custom JSON colormap [0, 100] must match direct lookup [0, 255]"
        );

        // 6. Color formula modifies rendered PNG bytes.
        let q_cf = parse_q("url=/tmp/a.zarr&rescale=0,255&color_formula=Gamma%20RGB%202.0");
        let spec_cf = zarr_render_spec_from_query(&q_cf).unwrap();
        let png_base = encode_zarr_plane(&[64.0, 128.0], 2, 1, [0.0, 0.0, 2.0, 1.0], 3857, &q_raw, &spec_raw, OutputFormat::Png);
        let png_cf = encode_zarr_plane(&[64.0, 128.0], 2, 1, [0.0, 0.0, 2.0, 1.0], 3857, &q_cf, &spec_cf, OutputFormat::Png);
        assert_ne!(png_base, png_cf, "color_formula must alter rendered PNG");

        // 7. Terrarium on .npy produces 4-band uint8 (R, G, B, mask) and on .tif produces RGBA GeoTIFF.
        let q_ter = parse_q("url=/tmp/a.zarr&algorithm=terrarium");
        let spec_ter = zarr_render_spec_from_query(&q_ter).unwrap();
        let npy_ter = encode_zarr_plane(&[100.0, 200.5], 2, 1, [0.0, 0.0, 2.0, 1.0], 3857, &q_ter, &spec_ter, OutputFormat::Npy);
        let hdr_t = npy_ter.iter().position(|&b| b == b'\n').unwrap() + 1;
        let hdr_str = std::str::from_utf8(&npy_ter[10..hdr_t]).unwrap();
        assert!(hdr_str.contains("'|u1'") && hdr_str.contains("(4, 1, 2)"), "expected (4,1,2) u8 npy, got {hdr_str}");
        let body_t = &npy_ter[hdr_t..];
        assert_eq!(body_t.len(), 8);
        // Pixel 0: 100.0m -> (128, 100, 0); Pixel 1: 200.5m -> (128, 200, 128); mask = 255, 255
        assert_eq!(body_t, &[128, 128, 100, 200, 0, 128, 255, 255]);
        let tif_ter = encode_zarr_plane(&[100.0, 200.5], 2, 1, [0.0, 0.0, 2.0, 1.0], 3857, &q_ter, &spec_ter, OutputFormat::RawF32);
        assert_eq!(&tif_ter[..2], b"II", "terrarium .tif must emit valid little-endian GeoTIFF");
    }

    #[tokio::test]
    async fn virtual_zarr_coalesces_adjacent_http_byteranges_under_default_config_and_blocks_file_pivot() {
        use cogzilla_zarr::{
            ArrayMeta, ChunkKeyEncoding, ChunkLocation, CodecSpec, Endianness,
            VirtualChunkResolver, VirtualZarrStore, ZarrError, ZarrStore, ZarrVersion,
            hdf5_fletcher32, read_chunk_window,
        };
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        // Construct a single NetCDF4-like remote payload with two contiguous fletcher32-protected chunks.
        let c0_vals: [f32; 4] = [11.0, 22.0, 33.0, 44.0];
        let c1_vals: [f32; 4] = [55.0, 66.0, 77.0, 88.0];
        let mk = |vs: [f32; 4]| {
            let mut b: Vec<u8> = vs.iter().flat_map(|v| v.to_le_bytes()).collect();
            b.extend_from_slice(&hdf5_fletcher32(&b).to_le_bytes());
            b
        };
        let c0 = mk(c0_vals);
        let c1 = mk(c1_vals);
        let mut blob = Vec::new();
        blob.extend_from_slice(&c0);
        blob.extend_from_slice(&c1);
        let blob = Arc::new(blob);

        let range_requests = Arc::new(AtomicU64::new(0));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let blob_srv = Arc::clone(&blob);
        let rr_srv = Arc::clone(&range_requests);
        let srv = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let blob_h = Arc::clone(&blob_srv);
                let rr_h = Arc::clone(&rr_srv);
                tokio::spawn(async move {
                    let mut buf = [0u8; 4096];
                    while let Ok(n) = sock.read(&mut buf).await {
                        if n == 0 {
                            break;
                        }
                        let req_str = String::from_utf8_lossy(&buf[..n]);
                        let mut range_hdr = None;
                        for line in req_str.lines() {
                            if let Some((k, v)) = line.split_once(':')
                                && k.trim().eq_ignore_ascii_case("range")
                            {
                                range_hdr = Some(v.trim().to_string());
                            }
                        }
                        let (status, body) = if let Some(r) = range_hdr {
                            rr_h.fetch_add(1, Ordering::Relaxed);
                            let spec = r.strip_prefix("bytes=").unwrap();
                            let (s_str, e_str) = spec.split_once('-').unwrap();
                            let s: usize = s_str.parse().unwrap();
                            let e: usize = e_str.parse::<usize>().unwrap().min(blob_h.len() - 1);
                            (
                                format!(
                                    "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {s}-{e}/{}\r\nContent-Length: {}\r\n\r\n",
                                    blob_h.len(),
                                    e - s + 1
                                ),
                                blob_h[s..=e].to_vec(),
                            )
                        } else {
                            (
                                format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n", blob_h.len()),
                                blob_h.as_ref().clone(),
                            )
                        };
                        if sock.write_all(status.as_bytes()).await.is_err()
                            || sock.write_all(&body).await.is_err()
                        {
                            break;
                        }
                    }
                });
            }
        });

        struct RemoteResolver {
            data_uri: Arc<str>,
            c0_len: u64,
            c1_len: u64,
        }
        impl VirtualChunkResolver for RemoteResolver {
            fn resolve_chunk<'a>(
                &'a self,
                key: &'a str,
            ) -> BoxFuture<'a, Result<Option<ChunkLocation>, ZarrError>> {
                let loc = match key {
                    "t/0.0" => Some(ChunkLocation::ByteRange {
                        uri: Arc::clone(&self.data_uri),
                        offset: 0,
                        length: self.c0_len,
                    }),
                    "t/0.1" => Some(ChunkLocation::ByteRange {
                        uri: Arc::clone(&self.data_uri),
                        offset: self.c0_len,
                        length: self.c1_len,
                    }),
                    "t/evil" => Some(ChunkLocation::ByteRange {
                        uri: Arc::from("file:///etc/passwd"),
                        offset: 0,
                        length: 16,
                    }),
                    _ => None,
                };
                Box::pin(async move { Ok(loc) })
            }
        }

        // Default CogStore (COGZILLA_RANGE_COALESCE_MS = 0): batch coalescing still collapses adjacent chunks!
        let io = Arc::new(cogzilla_io::CogStore::new(8 * 1024 * 1024));
        let server_store = ServerZarrStore::from_url(&format!("http://{addr}/manifest.json"), io, Arc::clone(server_zarr_caches())).unwrap();
        let data_uri: Arc<str> = Arc::from(format!("http://{addr}/granule.nc"));
        let vstore = VirtualZarrStore::new(
            server_store,
            RemoteResolver {
                data_uri,
                c0_len: c0.len() as u64,
                c1_len: c1.len() as u64,
            },
            true,
        );

        let meta = ArrayMeta {
            version: ZarrVersion::V2,
            shape: vec![2, 4],
            chunk_shape: vec![2, 2],
            dtype: cogzilla_raster::SampleType::Float32,
            string_dtype: None,
            endianness: Endianness::Little,
            fill_value: None,
            codecs: vec![CodecSpec {
                name: "fletcher32".into(),
                configuration: Value::Null,
            }],
            chunk_key: ChunkKeyEncoding::V2 { separator: '.' },
            dimension_names: None,
            attributes: std::collections::BTreeMap::new(),
            order_f: false,
        };

        let blocks = read_chunk_window(&vstore, "t", &meta, 0, 0, 4, 2).await.unwrap();
        assert_eq!(blocks.blocks.len(), 2);
        assert_eq!(blocks.blocks[0].as_ref().unwrap().data.get_f32(0), 11.0);
        assert_eq!(blocks.blocks[1].as_ref().unwrap().data.get_f32(3), 88.0);
        assert_eq!(
            range_requests.load(Ordering::Relaxed),
            1,
            "adjacent virtual ByteRange chunks must coalesce into 1 HTTP Range GET even with default COGZILLA_RANGE_COALESCE_MS=0"
        );

        // Remote->local SSRF pivot must return 403 even when COGZILLA_ALLOWED_URL_PREFIXES is unset.
        let err = vstore.get_external_ranges("file:///etc/passwd", &[(0, 16)]).await.unwrap_err();
        assert_eq!(classify_zarr_error(&err).status(), StatusCode::FORBIDDEN);
        let err_local = vstore.get_external_ranges("/etc/passwd", &[(0, 16)]).await.unwrap_err();
        assert_eq!(classify_zarr_error(&err_local).status(), StatusCode::FORBIDDEN);

        srv.abort();
    }

    #[tokio::test]
    async fn kerchunk_json_serves_info_tiles_point_with_fletcher32_and_range_coalescing() {
        use cogzilla_zarr::hdf5_fletcher32;
        use http_body_util::BodyExt;
        use std::collections::HashMap;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        fn b64(data: &[u8]) -> String {
            const TAB: &[u8; 64] =
                b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
            for chunk in data.chunks(3) {
                let b0 = chunk[0] as usize;
                let b1 = *chunk.get(1).unwrap_or(&0) as usize;
                let b2 = *chunk.get(2).unwrap_or(&0) as usize;
                let n = (b0 << 16) | (b1 << 8) | b2;
                out.push(TAB[(n >> 18) & 63] as char);
                out.push(TAB[(n >> 12) & 63] as char);
                out.push(if chunk.len() > 1 { TAB[(n >> 6) & 63] as char } else { '=' });
                out.push(if chunk.len() > 2 { TAB[n & 63] as char } else { '=' });
            }
            out
        }

        let mk_f32_fletcher_zlib = |vals: &[f32]| {
            let mut raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            raw.extend_from_slice(&hdf5_fletcher32(&raw).to_le_bytes());
            cogzilla_codec::compress_zlib(&raw).unwrap()
        };
        // 32x32 virtual NetCDF4/HDF5 SST field tiled into four 16x16 chunks with varied Kerchunk
        // backing forms (2x coalesced ByteRange in granule.nc, 1x inline base64, 1x WholeObject).
        let mut q0 = Vec::with_capacity(256);
        let mut q1 = Vec::with_capacity(256);
        let mut q2 = Vec::with_capacity(256);
        let mut q3 = Vec::with_capacity(256);
        for r in 0..32usize {
            for c in 0..32usize {
                let x = (c as f32) / 31.0;
                let y = (r as f32) / 31.0;
                let v = 10.0
                    + 70.0 * (0.5 + 0.5 * ((x * 4.5).sin() * (y * 3.8).cos()))
                    + 20.0 * (1.0 - y);
                match (r < 16, c < 16) {
                    (true, true) => q0.push(v),
                    (true, false) => q1.push(v),
                    (false, true) => q2.push(v),
                    (false, false) => q3.push(v),
                }
            }
        }
        // Known sample at (lon=1.0, lat=1.0) -> col=16, row=15 -> q1[15*16 + 0] = q1[240].
        q1[15 * 16] = 35.0;

        let c0 = mk_f32_fletcher_zlib(&q0);
        let c1 = mk_f32_fletcher_zlib(&q1);
        let c2_inline = mk_f32_fletcher_zlib(&q2);
        let c3_whole = mk_f32_fletcher_zlib(&q3);

        let mut nc_blob = Vec::new();
        nc_blob.extend_from_slice(&c0);
        nc_blob.extend_from_slice(&c1);

        let lat_bytes: Vec<u8> = (0..32)
            .map(|r| 31.0f64 - (r as f64) * 2.0)
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let lon_bytes: Vec<u8> = (0..32)
            .map(|c| -31.0f64 + (c as f64) * 2.0)
            .flat_map(|v| v.to_le_bytes())
            .collect();

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let manifest = serde_json::json!({
            "version": 1,
            "templates": {
                "cdn": format!("http://{addr}/netcdf")
            },
            "refs": {
                ".zgroup": r#"{"zarr_format":2}"#,
                "lat/.zarray": r#"{"zarr_format":2,"shape":[32],"chunks":[32],"dtype":"<f8","fill_value":null,"order":"C","compressor":null}"#,
                "lat/.zattrs": r#"{"_ARRAY_DIMENSIONS":["lat"],"units":"degrees_north"}"#,
                "lat/0": format!("base64:{}", b64(&lat_bytes)),
                "lon/.zarray": r#"{"zarr_format":2,"shape":[32],"chunks":[32],"dtype":"<f8","fill_value":null,"order":"C","compressor":null}"#,
                "lon/.zattrs": r#"{"_ARRAY_DIMENSIONS":["lon"],"units":"degrees_east"}"#,
                "lon/0": format!("base64:{}", b64(&lon_bytes)),
                "temp/.zarray": r#"{"zarr_format":2,"shape":[32,32],"chunks":[16,16],"dtype":"<f4","fill_value":"NaN","order":"C","dimension_separator":".","filters":[{"id":"fletcher32"}],"compressor":{"id":"zlib","level":6}}"#,
                "temp/.zattrs": r#"{"_ARRAY_DIMENSIONS":["lat","lon"],"units":"K"}"#,
                "temp/0.0": ["{{cdn}}/granule.nc", 0, c0.len()],
                "temp/0.1": ["{{cdn}}/granule.nc", c0.len(), c1.len()],
                "temp/1.0": format!("base64:{}", b64(&c2_inline)),
                "temp/1.1": ["./whole_c3.bin"]
            }
        });
        let manifest_bytes = serde_json::to_vec(&manifest).unwrap();

        let mut routes: HashMap<String, Vec<u8>> = HashMap::new();
        routes.insert("/refs.json".into(), manifest_bytes);
        routes.insert("/netcdf/granule.nc".into(), nc_blob);
        routes.insert("/whole_c3.bin".into(), c3_whole);
        let routes = Arc::new(routes);

        let manifest_gets = Arc::new(AtomicU64::new(0));
        let granule_range_gets = Arc::new(AtomicU64::new(0));

        let routes_srv = Arc::clone(&routes);
        let mg_srv = Arc::clone(&manifest_gets);
        let gr_srv = Arc::clone(&granule_range_gets);
        let srv = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let routes_h = Arc::clone(&routes_srv);
                let mg_h = Arc::clone(&mg_srv);
                let gr_h = Arc::clone(&gr_srv);
                tokio::spawn(async move {
                    let mut buf = [0u8; 8192];
                    while let Ok(n) = sock.read(&mut buf).await {
                        if n == 0 {
                            break;
                        }
                        let req_str = String::from_utf8_lossy(&buf[..n]);
                        let mut lines = req_str.lines();
                        let first = lines.next().unwrap_or("");
                        let mut parts = first.split_whitespace();
                        let method = parts.next().unwrap_or("GET");
                        let path = parts.next().unwrap_or("/");
                        let mut range_hdr = None;
                        for line in lines {
                            if let Some((k, v)) = line.split_once(':')
                                && k.trim().eq_ignore_ascii_case("range")
                            {
                                range_hdr = Some(v.trim().to_string());
                            }
                        }
                        let (hdr, body) = if let Some(blob) = routes_h.get(path) {
                            if path == "/refs.json" && method == "GET" {
                                mg_h.fetch_add(1, Ordering::Relaxed);
                            }
                            if method == "HEAD" {
                                (
                                    format!(
                                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nETag: \"kc-v1\"\r\n\r\n",
                                        blob.len()
                                    ),
                                    Vec::new(),
                                )
                            } else if let Some(r) = range_hdr {
                                if path == "/netcdf/granule.nc" {
                                    gr_h.fetch_add(1, Ordering::Relaxed);
                                }
                                let spec = r.strip_prefix("bytes=").unwrap();
                                let (s_str, e_str) = spec.split_once('-').unwrap();
                                let s: usize = s_str.parse().unwrap();
                                let e: usize = e_str.parse::<usize>().unwrap().min(blob.len() - 1);
                                (
                                    format!(
                                        "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {s}-{e}/{}\r\nContent-Length: {}\r\n\r\n",
                                        blob.len(),
                                        e - s + 1
                                    ),
                                    blob[s..=e].to_vec(),
                                )
                            } else {
                                (
                                    format!(
                                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nETag: \"kc-v1\"\r\n\r\n",
                                        blob.len()
                                    ),
                                    blob.clone(),
                                )
                            }
                        } else {
                            (
                                "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n".into(),
                                Vec::new(),
                            )
                        };
                        if sock.write_all(hdr.as_bytes()).await.is_err()
                            || (!body.is_empty() && sock.write_all(&body).await.is_err())
                        {
                            break;
                        }
                    }
                });
            }
        });

        let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
        let manifest_url = format!("http://{addr}/refs.json");

        // 1) /zarr/info (cold open parses refs.json once)
        let r_info = super::super::handle_request(
            engine.clone(),
            Request::builder()
                .uri(format!("/zarr/info?url={manifest_url}&variable=temp"))
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await
        .unwrap();
        assert_eq!(r_info.status(), StatusCode::OK);
        let info_bytes = r_info.into_body().collect().await.unwrap().to_bytes();
        let info_json: Value = serde_json::from_slice(&info_bytes).unwrap();
        assert_eq!(info_json["width"], serde_json::json!(32));
        assert_eq!(info_json["height"], serde_json::json!(32));
        assert_eq!(info_json["dtype"], "float32");

        // 2) /zarr/tiles/WebMercatorQuad/1/0/0.png -> hits ZarrHierarchyCache (0 manifest re-GETs!)
        // and coalesces granule.nc [c0, c1] adjacent byte ranges into 1 HTTP Range GET!
        let r_tile = super::super::handle_request(
            engine.clone(),
            Request::builder()
                .uri(format!(
                    "/zarr/preview/256x256.png?url={manifest_url}&variable=temp&colormap=viridis&rescale=0,100"
                ))
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await
        .unwrap();
        assert_eq!(r_tile.status(), StatusCode::OK);
        let tile_bytes = r_tile.into_body().collect().await.unwrap().to_bytes();
        assert!(tile_bytes.starts_with(b"\x89PNG\r\n\x1a\n"), "valid PNG preview");
        if let Ok(demo_path) = std::env::var("COGZILLA_WRITE_KERCHUNK_PREVIEW") {
            let _ = std::fs::write(demo_path, &tile_bytes);
        }

        // 3) /zarr/point/1.0,1.0 -> reads pixel temp[lat=1.0, lon=1.0] = q1[15, 0] = 35.0
        let r_pt = super::super::handle_request(
            engine.clone(),
            Request::builder()
                .uri(format!("/zarr/point/1.0,1.0?url={manifest_url}&variable=temp"))
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await
        .unwrap();
        assert_eq!(r_pt.status(), StatusCode::OK);
        let pt_bytes = r_pt.into_body().collect().await.unwrap().to_bytes();
        let pt_json: Value = serde_json::from_slice(&pt_bytes).unwrap();
        assert_eq!(pt_json["values"][0], serde_json::json!(35.0));

        // 4) Focal operators on /zarr/bbox & /zarr/tiles + 400 rejection on /zarr/{point,points,profile}
        let r_zb = super::super::handle_request(
            engine.clone(),
            Request::builder()
                .uri(format!("/zarr/bbox/-1.0,-1.0,1.0,1.0/16x16.npy?url={manifest_url}&variable=temp&expression=focal_max(b1,2)&return_mask=false"))
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await
        .unwrap();
        assert_eq!(r_zb.status(), StatusCode::OK);
        let zb_bytes = r_zb.into_body().collect().await.unwrap().to_bytes();
        let zb_hdr = usize::from(u16::from_le_bytes([zb_bytes[8], zb_bytes[9]]));
        assert_eq!(zb_bytes.len() - (10 + zb_hdr), 16 * 16 * 4);

        let r_zp_err = super::super::handle_request(
            engine.clone(),
            Request::builder()
                .uri(format!("/zarr/point/1.0,1.0?url={manifest_url}&variable=temp&expression=focal_max(b1,2)"))
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await
        .unwrap();
        assert_eq!(r_zp_err.status(), StatusCode::BAD_REQUEST);

        let r_zpts_err = super::super::handle_request(
            engine.clone(),
            Request::builder()
                .method(Method::POST)
                .uri(format!("/zarr/points?url={manifest_url}&variable=temp&expression=focal_mean(b1,2)"))
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(r#"{"type":"Point","coordinates":[1.0,1.0]}"#)))
                .unwrap(),
        )
        .await
        .unwrap();
        assert_eq!(r_zpts_err.status(), StatusCode::BAD_REQUEST);

        let r_zprof_err = super::super::handle_request(
            engine.clone(),
            Request::builder()
                .method(Method::POST)
                .uri(format!("/zarr/profile?url={manifest_url}&variable=temp&expression=grad(b1)"))
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(r#"{"type":"LineString","coordinates":[[0.0,0.0],[1.0,1.0]]}"#)))
                .unwrap(),
        )
        .await
        .unwrap();
        assert_eq!(r_zprof_err.status(), StatusCode::BAD_REQUEST);

        assert_eq!(
            manifest_gets.load(Ordering::Relaxed),
            1,
            "refs.json must be downloaded and parsed only once across info + tile + point"
        );
        assert_eq!(
            granule_range_gets.load(Ordering::Relaxed),
            1,
            "adjacent granule.nc chunks must coalesce into 1 Range GET and stay cached for point"
        );

        eprintln!("KERCHUNK_INFO_JSON={info_json}");
        eprintln!("KERCHUNK_POINT_JSON={pt_json}");
        eprintln!("KERCHUNK_PNG_BYTES={}", tile_bytes.len());

        srv.abort();
    }

    #[tokio::test]
    async fn kerchunk_parquet_serves_info_preview_and_coalesces_single_rowgroup() {
        use cogzilla_parquet::compact::{CompactType, CompactWriter};
        use cogzilla_parquet::{CompressionCodec, Encoding, PARQUET_MAGIC, PhysicalType, Repetition};
        use cogzilla_zarr::hdf5_fletcher32;
        use http_body_util::BodyExt;
        use std::collections::HashMap;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        fn wrap_v1(num_values: usize, raw: &[u8], comp: &[u8]) -> (Vec<u8>, usize, usize) {
            let mut hdr = CompactWriter::new();
            let mut last = 0;
            hdr.write_i32_field(&mut last, 1, 0);
            hdr.write_i32_field(&mut last, 2, raw.len() as i32);
            hdr.write_i32_field(&mut last, 3, comp.len() as i32);
            hdr.write_field_hdr(&mut last, 5, CompactType::Struct);
            let mut dh = 0;
            hdr.write_i32_field(&mut dh, 1, num_values as i32);
            hdr.write_i32_field(&mut dh, 2, Encoding::Plain as i32);
            hdr.write_i32_field(&mut dh, 3, Encoding::Rle as i32);
            hdr.write_i32_field(&mut dh, 4, Encoding::Rle as i32);
            hdr.write_stop();
            hdr.write_stop();
            let mut page = hdr.buf;
            page.extend_from_slice(comp);
            let clen = page.len();
            (page, raw.len(), clen)
        }

        fn opt_bytes(vals: &[Option<&[u8]>]) -> (Vec<u8>, usize, usize) {
            let mut raw = Vec::new();
            let mut bits = 0u8;
            for (i, v) in vals.iter().enumerate() {
                if v.is_some() {
                    bits |= 1 << i;
                }
            }
            let def_rle = [0x03u8, bits];
            raw.extend_from_slice(&(def_rle.len() as u32).to_le_bytes());
            raw.extend_from_slice(&def_rle);
            for v in vals.iter().flatten() {
                raw.extend_from_slice(&(v.len() as u32).to_le_bytes());
                raw.extend_from_slice(v);
            }
            let comp = cogzilla_codec::compress_zstd(&raw, 3).unwrap();
            wrap_v1(vals.len(), &raw, &comp)
        }

        fn req_i64(vals: &[i64]) -> (Vec<u8>, usize, usize) {
            let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            let comp = cogzilla_codec::compress_zstd(&raw, 3).unwrap();
            wrap_v1(vals.len(), &raw, &comp)
        }

        // Build 32x32 field into four 16x16 fletcher32+zlib chunks across 2 Parquet RowGroups:
        // RG0 = [0.0, 0.1] (padded far away from RG1 so we assert RG0 byte range is NEVER touched),
        // RG1 = [1.0, 1.1] stored inside granule.nc!
        let mk_chunk = |r0: usize, c0: usize| {
            let mut vals = Vec::with_capacity(256);
            for dr in 0..16usize {
                for dc in 0..16usize {
                    let x = (c0 + dc) as f32 / 31.0;
                    let y = (r0 + dr) as f32 / 31.0;
                    vals.push(20.0 + 60.0 * (0.5 + 0.5 * ((x * 5.0).cos() * (y * 4.0).sin())));
                }
            }
            let mut raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            raw.extend_from_slice(&hdf5_fletcher32(&raw).to_le_bytes());
            cogzilla_codec::compress_zlib(&raw).unwrap()
        };
        let q0 = mk_chunk(0, 0);
        let q1 = mk_chunk(0, 16);
        let q2 = mk_chunk(16, 0);
        let q3 = mk_chunk(16, 16);

        let mut nc_blob = Vec::new();
        let off_q0 = 0i64;
        nc_blob.extend_from_slice(&q0);
        let off_q1 = nc_blob.len() as i64;
        nc_blob.extend_from_slice(&q1);
        let off_q2 = nc_blob.len() as i64;
        nc_blob.extend_from_slice(&q2);
        let off_q3 = nc_blob.len() as i64;
        nc_blob.extend_from_slice(&q3);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let nc_uri = format!("http://{addr}/netcdf/pq_granule.nc");

        let rows = [
            (nc_uri.as_str(), off_q0, q0.len() as i64, None),
            (nc_uri.as_str(), off_q1, q1.len() as i64, None),
            (nc_uri.as_str(), off_q2, q2.len() as i64, None),
            (nc_uri.as_str(), off_q3, q3.len() as i64, None),
        ];
        let mut pfile = Vec::from(*PARQUET_MAGIC);
        let mut rgs_meta = Vec::new();
        let mut rg0_end = 0usize;
        for (rg_i, rg_slice) in rows.chunks(2).enumerate() {
            let mut cols_meta = Vec::new();
            let p_off = pfile.len() as i64;
            let p_page = opt_bytes(&[Some(rg_slice[0].0.as_bytes()), Some(rg_slice[1].0.as_bytes())]);
            pfile.extend_from_slice(&p_page.0);
            cols_meta.push((PhysicalType::ByteArray, "path", p_off, p_page.1, p_page.2));

            let o_off = pfile.len() as i64;
            let o_page = req_i64(&[rg_slice[0].1, rg_slice[1].1]);
            pfile.extend_from_slice(&o_page.0);
            cols_meta.push((PhysicalType::Int64, "offset", o_off, o_page.1, o_page.2));

            let s_off = pfile.len() as i64;
            let s_page = req_i64(&[rg_slice[0].2, rg_slice[1].2]);
            pfile.extend_from_slice(&s_page.0);
            cols_meta.push((PhysicalType::Int64, "size", s_off, s_page.1, s_page.2));

            let r_off = pfile.len() as i64;
            let r_page = opt_bytes(&[rg_slice[0].3, rg_slice[1].3]);
            pfile.extend_from_slice(&r_page.0);
            cols_meta.push((PhysicalType::ByteArray, "raw", r_off, r_page.1, r_page.2));

            if rg_i == 0 {
                rg0_end = pfile.len();
                // Pad 96 KiB between RG0 and RG1 so speculative 64 KiB suffix open stays strictly
                // above RG0 and only covers RG1 + footer (or proves RG0 bytes are never requested!).
                pfile.resize(pfile.len() + 96 * 1024, 0u8);
            }
            rgs_meta.push(cols_meta);
        }

        let mut fmd = CompactWriter::new();
        let mut fl = 0;
        fmd.write_i32_field(&mut fl, 1, 2);
        fmd.write_field_hdr(&mut fl, 2, CompactType::List);
        fmd.write_list_header(CompactType::Struct, 5);
        let mut sl = 0;
        fmd.write_str_field(&mut sl, 4, "schema");
        fmd.write_i32_field(&mut sl, 5, 4);
        fmd.write_stop();
        for (name, pt, rep) in [
            ("path", PhysicalType::ByteArray, Repetition::Optional),
            ("offset", PhysicalType::Int64, Repetition::Required),
            ("size", PhysicalType::Int64, Repetition::Required),
            ("raw", PhysicalType::ByteArray, Repetition::Optional),
        ] {
            let mut sl = 0;
            fmd.write_i32_field(&mut sl, 1, pt as i32);
            fmd.write_i32_field(&mut sl, 3, rep as i32);
            fmd.write_str_field(&mut sl, 4, name);
            fmd.write_stop();
        }
        fmd.write_i64_field(&mut fl, 3, 4);
        fmd.write_field_hdr(&mut fl, 4, CompactType::List);
        fmd.write_list_header(CompactType::Struct, rgs_meta.len());
        for rg_cols in &rgs_meta {
            let mut rl = 0;
            fmd.write_field_hdr(&mut rl, 1, CompactType::List);
            fmd.write_list_header(CompactType::Struct, rg_cols.len());
            for &(pt, name, off, uncomp, comp) in rg_cols {
                let mut cc = 0;
                fmd.write_i64_field(&mut cc, 2, off);
                fmd.write_field_hdr(&mut cc, 3, CompactType::Struct);
                let mut cm = 0;
                fmd.write_i32_field(&mut cm, 1, pt as i32);
                fmd.write_field_hdr(&mut cm, 2, CompactType::List);
                fmd.write_list_header(CompactType::I32, 1);
                fmd.write_i32(Encoding::Plain as i32);
                fmd.write_field_hdr(&mut cm, 3, CompactType::List);
                fmd.write_list_header(CompactType::Binary, 1);
                fmd.write_binary(name.as_bytes());
                fmd.write_i32_field(&mut cm, 4, CompressionCodec::Zstd as i32);
                fmd.write_i64_field(&mut cm, 5, 2);
                fmd.write_i64_field(&mut cm, 6, uncomp as i64);
                fmd.write_i64_field(&mut cm, 7, comp as i64);
                fmd.write_i64_field(&mut cm, 9, off);
                fmd.write_stop();
                fmd.write_stop();
            }
            fmd.write_i64_field(&mut rl, 2, 128);
            fmd.write_i64_field(&mut rl, 3, 2);
            fmd.write_stop();
        }
        fmd.write_stop();
        pfile.extend_from_slice(&fmd.buf);
        pfile.extend_from_slice(&(fmd.buf.len() as u32).to_le_bytes());
        pfile.extend_from_slice(PARQUET_MAGIC);

        let lat_bytes: Vec<u8> = (0..32)
            .map(|r| 31.0f64 - (r as f64) * 2.0)
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let lon_bytes: Vec<u8> = (0..32)
            .map(|c| -31.0f64 + (c as f64) * 2.0)
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let mut c_lat = Vec::new();
        for &b in &lat_bytes { c_lat.push(b); }
        let mut c_lon = Vec::new();
        for &b in &lon_bytes { c_lon.push(b); }

        let zmeta = serde_json::json!({
            "zarr_consolidated_format": 1,
            "record_size": 100000,
            "metadata": {
                ".zgroup": { "zarr_format": 2 },
                "lat/.zarray": { "zarr_format": 2, "shape": [32], "chunks": [32], "dtype": "<f8", "fill_value": null, "order": "C", "compressor": null },
                "lat/.zattrs": { "_ARRAY_DIMENSIONS": ["lat"], "units": "degrees_north" },
                "lon/.zarray": { "zarr_format": 2, "shape": [32], "chunks": [32], "dtype": "<f8", "fill_value": null, "order": "C", "compressor": null },
                "lon/.zattrs": { "_ARRAY_DIMENSIONS": ["lon"], "units": "degrees_east" },
                "sst/.zarray": {
                    "zarr_format": 2, "shape": [32, 32], "chunks": [16, 16],
                    "dtype": "<f4", "fill_value": "NaN", "order": "C", "dimension_separator": ".",
                    "filters": [{"id": "fletcher32"}], "compressor": {"id": "zlib", "level": 6}
                },
                "sst/.zattrs": { "_ARRAY_DIMENSIONS": ["lat", "lon"], "units": "degC" }
            }
        });

        let mut routes: HashMap<String, Vec<u8>> = HashMap::new();
        routes.insert("/store.parq/.zmetadata".into(), serde_json::to_vec(&zmeta).unwrap());
        routes.insert("/store.parq/lat/0".into(), c_lat);
        routes.insert("/store.parq/lon/0".into(), c_lon);
        routes.insert("/store.parq/sst/refs.0.parq".into(), pfile);
        routes.insert("/netcdf/pq_granule.nc".into(), nc_blob);
        let routes = Arc::new(routes);

        let parq_reqs = Arc::new(AtomicU64::new(0));
        let parq_rg0_touched = Arc::new(AtomicU64::new(0));
        let routes_srv = Arc::clone(&routes);
        let pq_srv = Arc::clone(&parq_reqs);
        let rg0_srv = Arc::clone(&parq_rg0_touched);

        let srv = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let routes_h = Arc::clone(&routes_srv);
                let pq_h = Arc::clone(&pq_srv);
                let rg0_h = Arc::clone(&rg0_srv);
                tokio::spawn(async move {
                    let mut buf = [0u8; 8192];
                    while let Ok(n) = sock.read(&mut buf).await {
                        if n == 0 {
                            break;
                        }
                        let req_str = String::from_utf8_lossy(&buf[..n]);
                        let mut lines = req_str.lines();
                        let first = lines.next().unwrap_or("");
                        let mut parts = first.split_whitespace();
                        let method = parts.next().unwrap_or("GET");
                        let path = parts.next().unwrap_or("/");
                        let mut range_hdr = None;
                        for line in lines {
                            if let Some((k, v)) = line.split_once(':')
                                && k.trim().eq_ignore_ascii_case("range")
                            {
                                range_hdr = Some(v.trim().to_string());
                            }
                        }
                        let (hdr, body) = if let Some(blob) = routes_h.get(path) {
                            if method == "HEAD" {
                                (
                                    format!(
                                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nETag: \"pq-v1\"\r\n\r\n",
                                        blob.len()
                                    ),
                                    Vec::new(),
                                )
                            } else if let Some(r) = range_hdr {
                                if path.contains("/sst/") && path.ends_with(".parq") {
                                    pq_h.fetch_add(1, Ordering::Relaxed);
                                }
                                let spec = r.strip_prefix("bytes=").unwrap();
                                let (s, e) = if let Some(suf) = spec.strip_prefix('-') {
                                    let tail_len: usize = suf.parse().unwrap();
                                    (blob.len().saturating_sub(tail_len), blob.len() - 1)
                                } else {
                                    let (s_str, e_str) = spec.split_once('-').unwrap();
                                    let s: usize = s_str.parse().unwrap();
                                    let e: usize = e_str.parse::<usize>().unwrap().min(blob.len() - 1);
                                    (s, e)
                                };
                                if path.ends_with(".parq") && s < rg0_end {
                                    rg0_h.fetch_add(1, Ordering::Relaxed);
                                }
                                (
                                    format!(
                                        "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {s}-{e}/{}\r\nContent-Length: {}\r\n\r\n",
                                        blob.len(),
                                        e - s + 1
                                    ),
                                    blob[s..=e].to_vec(),
                                )
                            } else {
                                if path.ends_with(".parq") {
                                    pq_h.fetch_add(1, Ordering::Relaxed);
                                    rg0_h.fetch_add(1, Ordering::Relaxed);
                                }
                                (
                                    format!(
                                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nETag: \"pq-v1\"\r\n\r\n",
                                        blob.len()
                                    ),
                                    blob.clone(),
                                )
                            }
                        } else {
                            (
                                "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n".into(),
                                Vec::new(),
                            )
                        };
                        if sock.write_all(hdr.as_bytes()).await.is_err()
                            || (!body.is_empty() && sock.write_all(&body).await.is_err())
                        {
                            break;
                        }
                    }
                });
            }
        });

        let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
        let store_url = format!("http://{addr}/store.parq");

        // 1) /zarr/info (opens .zmetadata with ZERO Parquet file reads!)
        let r_info = super::super::handle_request(
            engine.clone(),
            Request::builder()
                .uri(format!("/zarr/info?url={store_url}&variable=sst"))
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await
        .unwrap();
        assert_eq!(r_info.status(), StatusCode::OK);
        assert_eq!(
            parq_reqs.load(Ordering::Relaxed),
            0,
            "opening Kerchunk Parquet /info must fetch 0 Parquet files"
        );

        // 2) Render southern-half bbox (-32,-32,32,-6) strictly inside RowGroup 1 (chunks 1.0 & 1.1)!
        let r_bbox = super::super::handle_request(
            engine.clone(),
            Request::builder()
                .uri(format!(
                    "/zarr/bbox/-32,-32,32,-6/256x104.png?url={store_url}&variable=sst&colormap=plasma&rescale=20,80"
                ))
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await
        .unwrap();
        assert_eq!(r_bbox.status(), StatusCode::OK);
        let bbox_png = r_bbox.into_body().collect().await.unwrap().to_bytes();
        assert!(bbox_png.starts_with(b"\x89PNG\r\n\x1a\n"));
        if let Ok(p) = std::env::var("COGZILLA_WRITE_PARQUET_PREVIEW") {
            let _ = std::fs::write(p, &bbox_png);
        }

        // Only 1 suffix footer GET + 1 coalesced RowGroup 1 GET on refs.0.parq, and RG0 untouched!
        assert_eq!(parq_rg0_touched.load(Ordering::Relaxed), 0, "RowGroup 0 must NOT be read");
        assert!(
            parq_reqs.load(Ordering::Relaxed) <= 2,
            "expected <= 2 Range GETs (1 suffix footer + 1 coalesced RowGroup), got {}",
            parq_reqs.load(Ordering::Relaxed)
        );

        eprintln!("PARQUET_ZARR_RANGE_GETS={}", parq_reqs.load(Ordering::Relaxed));
        eprintln!("PARQUET_ZARR_PNG_BYTES={}", bbox_png.len());

        srv.abort();
    }

    // Compact back-to-front FlatBuffer encoder for HTTP Icechunk v1 tests.
    struct TestFb {
        buf: Vec<u8>,
        head: usize,
    }

    impl TestFb {
        fn new() -> Self {
            let cap = 64 * 1024;
            Self { buf: vec![0u8; cap], head: cap }
        }
        fn dist(&self) -> usize { self.buf.len() - self.head }
        fn align(&mut self, a: usize) {
            while !self.dist().is_multiple_of(a) {
                self.head -= 1;
                self.buf[self.head] = 0;
            }
        }
        fn push_raw(&mut self, b: &[u8]) -> usize {
            self.head -= b.len();
            self.buf[self.head..self.head + b.len()].copy_from_slice(b);
            self.dist()
        }
        fn finish(mut self, root: usize) -> Vec<u8> {
            self.align(4);
            let slot = self.dist() + 4;
            let rel = (slot - root) as u32;
            self.push_raw(&rel.to_le_bytes());
            self.buf[self.head..].to_vec()
        }
        fn push_str(&mut self, s: &str) -> usize {
            self.align(4);
            let pad = (4 - ((s.len() + 1) % 4)) % 4;
            for _ in 0..pad {
                self.head -= 1;
                self.buf[self.head] = 0;
            }
            self.push_raw(&[0]);
            self.push_raw(s.as_bytes());
            self.push_raw(&(s.len() as u32).to_le_bytes())
        }
        fn push_bytes(&mut self, b: &[u8]) -> usize {
            self.align(4);
            let pad = (4 - (b.len() % 4)) % 4;
            for _ in 0..pad {
                self.head -= 1;
                self.buf[self.head] = 0;
            }
            self.push_raw(b);
            self.push_raw(&(b.len() as u32).to_le_bytes())
        }
        fn push_u32_vec(&mut self, v: &[u32]) -> usize {
            self.align(4);
            for &x in v.iter().rev() { self.push_raw(&x.to_le_bytes()); }
            self.push_raw(&(v.len() as u32).to_le_bytes())
        }
        fn push_struct_vec(&mut self, items: &[&[u8]]) -> usize {
            self.align(4);
            for it in items.iter().rev() { self.push_raw(it); }
            self.push_raw(&(items.len() as u32).to_le_bytes())
        }
        fn push_table_vec(&mut self, targets: &[usize]) -> usize {
            self.align(4);
            for &t in targets.iter().rev() {
                let rel = (self.dist() + 4 - t) as u32;
                self.push_raw(&rel.to_le_bytes());
            }
            self.push_raw(&(targets.len() as u32).to_le_bytes())
        }
        fn push_table(&mut self, max_vt: usize, fields: &[(usize, Vec<u8>, Option<usize>)]) -> usize {
            let mut foffs = std::collections::HashMap::new();
            let mut cur = 4usize;
            for (vt, data, ind) in fields {
                if ind.is_some() {
                    cur = cur.div_ceil(4) * 4;
                    foffs.insert(*vt, cur);
                    cur += 4;
                } else {
                    if data.len() >= 8 { cur = cur.div_ceil(8) * 8; }
                    else if data.len() >= 4 { cur = cur.div_ceil(4) * 4; }
                    foffs.insert(*vt, cur);
                    cur += data.len();
                }
            }
            let tlen = cur.div_ceil(8) * 8;
            self.align(8);
            self.head -= tlen;
            let tp = self.head;
            let td = self.dist();
            self.buf[tp..tp + tlen].fill(0);
            for (vt, data, ind) in fields {
                let off = foffs[vt];
                if let Some(t) = ind {
                    let rel = (td - off - *t) as u32;
                    self.buf[tp + off..tp + off + 4].copy_from_slice(&rel.to_le_bytes());
                } else {
                    self.buf[tp + off..tp + off + data.len()].copy_from_slice(data);
                }
            }
            let vtl = max_vt + 2;
            self.align(4);
            let mut vtb = Vec::with_capacity(vtl);
            vtb.extend_from_slice(&(vtl as u16).to_le_bytes());
            vtb.extend_from_slice(&(tlen as u16).to_le_bytes());
            for vt in (4..vtl).step_by(2) {
                vtb.extend_from_slice(&(foffs.get(&vt).copied().unwrap_or(0) as u16).to_le_bytes());
            }
            let vd = self.push_raw(&vtb);
            let rel_vt = (vd as isize - td as isize) as i32;
            self.buf[tp..tp + 4].copy_from_slice(&rel_vt.to_le_bytes());
            td
        }
    }

    fn wrap_ic_zstd(file_type: u8, payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(39 + payload.len());
        out.extend_from_slice("ICE\u{1f9ca}CHUNK".as_bytes());
        out.extend_from_slice(b"cogzilla-test           ");
        out.push(1);
        out.push(file_type);
        out.push(1);
        out.extend_from_slice(&cogzilla_codec::compress_zstd(payload, 3).unwrap());
        out
    }

    #[allow(clippy::type_complexity)]
    fn build_ic_manifest(
        mid: [u8; 12],
        arr_chunks: Vec<(
            [u8; 8],
            Vec<(Vec<u32>, Option<Vec<u8>>, Option<([u8; 12], u64, u64)>, Option<(String, u64, u64)>)>,
        )>,
    ) -> Vec<u8> {
        let mut fb = TestFb::new();
        let mut am_tabs = Vec::with_capacity(arr_chunks.len());
        for (node_id, chunks) in arr_chunks {
            let mut ctabs = Vec::new();
            for (idx, inline, native, virt) in chunks {
                let ip = fb.push_u32_vec(&idx);
                let tab = if let Some(b) = inline {
                    let dp = fb.push_bytes(&b);
                    fb.push_table(6, &[(4, vec![], Some(ip)), (6, vec![], Some(dp))])
                } else if let Some((cid, off, len)) = native {
                    fb.push_table(12, &[(4, vec![], Some(ip)), (8, off.to_le_bytes().into(), None), (10, len.to_le_bytes().into(), None), (12, cid.into(), None)])
                } else {
                    let (loc, off, len) = virt.unwrap();
                    let lp = fb.push_str(&loc);
                    fb.push_table(14, &[(4, vec![], Some(ip)), (8, off.to_le_bytes().into(), None), (10, len.to_le_bytes().into(), None), (14, vec![], Some(lp))])
                };
                ctabs.push(tab);
            }
            let cvec = fb.push_table_vec(&ctabs);
            am_tabs.push(fb.push_table(6, &[(4, node_id.into(), None), (6, vec![], Some(cvec))]));
        }
        let avec = fb.push_table_vec(&am_tabs);
        let root = fb.push_table(6, &[(4, mid.into(), None), (6, vec![], Some(avec))]);
        wrap_ic_zstd(2, &fb.finish(root))
    }

    fn build_ic_snapshot(
        sid: [u8; 12],
        lat_id: [u8; 8],
        lon_id: [u8; 8],
        elev_id: [u8; 8],
        w: u64,
        h: u64,
        lat_json: &[u8],
        lon_json: &[u8],
        elev_json: &[u8],
        mid: [u8; 12],
    ) -> Vec<u8> {
        let mut fb = TestFb::new();
        let rp = fb.push_str("/");
        let rud = fb.push_bytes(br#"{"attributes":{}}"#);
        let gt = fb.push_table(4, &[]);
        let mut ntabs = vec![fb.push_table(
            12,
            &[(4, vec![0; 8], None), (6, vec![], Some(rp)), (8, vec![], Some(rud)), (10, vec![2], None), (12, vec![], Some(gt))],
        )];

        let mut push_arr = |nid: [u8; 8], path: &str, shape: &[u64], dims: &[&str], ud_bytes: &[u8]| {
            let mut dim_bytes = Vec::new();
            for &s in shape {
                let mut d = [0u8; 16];
                d[..8].copy_from_slice(&s.to_le_bytes());
                d[8..12].copy_from_slice(&1u32.to_le_bytes());
                dim_bytes.push(d);
            }
            let dim_slices: Vec<&[u8]> = dim_bytes.iter().map(|d| d.as_slice()).collect();
            let svec = fb.push_struct_vec(&dim_slices);
            let mut dn_tabs = Vec::new();
            for &nm in dims {
                let ns = fb.push_str(nm);
                dn_tabs.push(fb.push_table(4, &[(4, vec![], Some(ns))]));
            }
            let dvec = fb.push_table_vec(&dn_tabs);
            let mut e_bytes = Vec::new();
            for _ in shape {
                let mut e = [0u8; 8];
                e[4..8].copy_from_slice(&1u32.to_le_bytes());
                e_bytes.push(e);
            }
            let ex_slices: Vec<&[u8]> = e_bytes.iter().map(|e| e.as_slice()).collect();
            let exv = fb.push_struct_vec(&ex_slices);
            let mr = fb.push_table(6, &[(4, mid.into(), None), (6, vec![], Some(exv))]);
            let mvec = fb.push_table_vec(&[mr]);
            let ad = fb.push_table(8, &[(4, vec![], Some(svec)), (6, vec![], Some(dvec)), (8, vec![], Some(mvec))]);
            let ap = fb.push_str(path);
            let aud = fb.push_bytes(ud_bytes);
            fb.push_table(12, &[(4, nid.into(), None), (6, vec![], Some(ap)), (8, vec![], Some(aud)), (10, vec![1], None), (12, vec![], Some(ad))])
        };

        ntabs.push(push_arr(lat_id, "/lat", &[h], &["lat"], lat_json));
        ntabs.push(push_arr(lon_id, "/lon", &[w], &["lon"], lon_json));
        ntabs.push(push_arr(elev_id, "/elev", &[h, w], &["lat", "lon"], elev_json));

        let nvec = fb.push_table_vec(&ntabs);
        let root = fb.push_table(8, &[(4, sid.into(), None), (8, vec![], Some(nvec))]);
        wrap_ic_zstd(1, &fb.finish(root))
    }

    #[tokio::test]
    async fn icechunk_http_versioning_caching_etag_and_security() {
        use cogzilla_zarr::icechunk::encode_crockford;
        use http_body_util::BodyExt;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let dim: u64 = if std::env::var("COGZILLA_REAL_RAINIER_F32").is_ok() { 256 } else { 16 };
        let n_px = (dim * dim) as usize;
        let raw_t0: Vec<u8> = if let Ok(p) = std::env::var("COGZILLA_REAL_RAINIER_F32") {
            let b = std::fs::read(p).unwrap();
            assert_eq!(b.len(), n_px * 4);
            b
        } else {
            (0..n_px).flat_map(|i| (500.0 + (i as f32) * 10.0).to_le_bytes()).collect()
        };
        let raw_t1: Vec<u8> = raw_t0
            .chunks_exact(4)
            .flat_map(|c| {
                let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                let v2 = if dim == 256 {
                    if v >= 2200.0 { v } else { f32::NAN }
                } else {
                    v + 200.0
                };
                v2.to_le_bytes()
            })
            .collect();

        let (west, south, east, north) = (-121.92_f64, 46.72_f64, -121.62_f64, 46.98_f64);
        let dx = (east - west) / (dim as f64);
        let dy = -(north - south) / (dim as f64);
        let lat_raw: Vec<u8> = (0..dim).flat_map(|r| (north + (r as f64 + 0.5) * dy).to_le_bytes()).collect();
        let lon_raw: Vec<u8> = (0..dim).flat_map(|c| (west + (c as f64 + 0.5) * dx).to_le_bytes()).collect();
        let lat_json = serde_json::to_vec(&serde_json::json!({
            "zarr_format": 3, "node_type": "array", "shape": [dim], "data_type": "float64",
            "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [dim] } },
            "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
            "dimension_names": ["lat"], "attributes": { "units": "degrees_north" }
        })).unwrap();
        let lon_json = serde_json::to_vec(&serde_json::json!({
            "zarr_format": 3, "node_type": "array", "shape": [dim], "data_type": "float64",
            "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [dim] } },
            "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
            "dimension_names": ["lon"], "attributes": { "units": "degrees_east" }
        })).unwrap();
        let meta_json = serde_json::to_vec(&serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [dim, dim],
            "data_type": "float32",
            "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [dim, dim] } },
            "codecs": [
                { "name": "bytes", "configuration": { "endian": "little" } },
                { "name": "zstd", "configuration": { "level": 3 } }
            ],
            "dimension_names": ["lat", "lon"],
            "fill_value": "NaN",
            "attributes": { "units": "m" }
        }))
        .unwrap();

        let comp_t0 = cogzilla_codec::compress_zstd(&raw_t0, 3).unwrap();
        let comp_t1 = cogzilla_codec::compress_zstd(&raw_t1, 3).unwrap();

        let snap_t0 = [1u8; 12];
        let snap_t1 = [2u8; 12];
        let snap_t0_id = encode_crockford(&snap_t0);
        let snap_t1_id = encode_crockford(&snap_t1);
        let man0 = [10u8; 12];
        let man1 = [11u8; 12];
        let man0_id = encode_crockford(&man0);
        let man1_id = encode_crockford(&man1);
        let chk0 = [20u8; 12];
        let chk1 = [21u8; 12];
        let chk0_id = encode_crockford(&chk0);
        let chk1_id = encode_crockford(&chk1);
        let lat_id = [0xA1u8; 8];
        let lon_id = [0xA2u8; 8];
        let node_id = [0xAAu8; 8];

        let mut routes: std::collections::HashMap<String, Vec<u8>> = std::collections::HashMap::new();
        routes.insert(format!("/repo/snapshots/{snap_t0_id}"), build_ic_snapshot(snap_t0, lat_id, lon_id, node_id, dim, dim, &lat_json, &lon_json, &meta_json, man0));
        routes.insert(format!("/repo/snapshots/{snap_t1_id}"), build_ic_snapshot(snap_t1, lat_id, lon_id, node_id, dim, dim, &lat_json, &lon_json, &meta_json, man1));
        routes.insert(
            format!("/repo/manifests/{man0_id}"),
            build_ic_manifest(man0, vec![
                (lat_id, vec![(vec![0], Some(lat_raw.clone()), None, None)]),
                (lon_id, vec![(vec![0], Some(lon_raw.clone()), None, None)]),
                (node_id, vec![(vec![0, 0], None, Some((chk0, 0, comp_t0.len() as u64)), None)]),
            ]),
        );
        routes.insert(
            format!("/repo/manifests/{man1_id}"),
            build_ic_manifest(man1, vec![
                (lat_id, vec![(vec![0], Some(lat_raw.clone()), None, None)]),
                (lon_id, vec![(vec![0], Some(lon_raw.clone()), None, None)]),
                (node_id, vec![(vec![0, 0], None, Some((chk1, 0, comp_t1.len() as u64)), None)]),
            ]),
        );
        routes.insert(format!("/repo/chunks/{chk0_id}"), comp_t0);
        routes.insert(format!("/repo/chunks/{chk1_id}"), comp_t1);
        routes.insert("/repo/refs/tag.v1.0/ref.json".into(), format!(r#"{{"snapshot":"{snap_t0_id}"}}"#).into_bytes());
        routes.insert("/repo/refs/branch.main/ref.json".into(), format!(r#"{{"snapshot":"{snap_t1_id}"}}"#).into_bytes());

        // Also test SSRF pivot from remote Icechunk manifest -> file:///etc/passwd
        let snap_ssrf = [3u8; 12];
        let snap_ssrf_id = encode_crockford(&snap_ssrf);
        let man_ssrf = [12u8; 12];
        let man_ssrf_id = encode_crockford(&man_ssrf);
        routes.insert(format!("/repo/snapshots/{snap_ssrf_id}"), build_ic_snapshot(snap_ssrf, lat_id, lon_id, node_id, dim, dim, &lat_json, &lon_json, &meta_json, man_ssrf));
        routes.insert(
            format!("/repo/manifests/{man_ssrf_id}"),
            build_ic_manifest(man_ssrf, vec![
                (lat_id, vec![(vec![0], Some(lat_raw), None, None)]),
                (lon_id, vec![(vec![0], Some(lon_raw), None, None)]),
                (node_id, vec![(vec![0, 0], None, None, Some(("file:///etc/passwd".into(), 0, 16)))]),
            ]),
        );

        let routes = Arc::new(std::sync::Mutex::new(routes));
        let snap_t0_gets = Arc::new(AtomicU64::new(0));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let routes_s = Arc::clone(&routes);
        let s0_hits_s = Arc::clone(&snap_t0_gets);
        let t0_snap_path = format!("/repo/snapshots/{snap_t0_id}");

        let srv = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else { break; };
                let rh = Arc::clone(&routes_s);
                let s0h = Arc::clone(&s0_hits_s);
                let t0p = t0_snap_path.clone();
                tokio::spawn(async move {
                    let mut buf = [0u8; 4096];
                    while let Ok(n) = sock.read(&mut buf).await {
                        if n == 0 { break; }
                        let req = String::from_utf8_lossy(&buf[..n]);
                        let mut lines = req.lines();
                        let first = lines.next().unwrap_or("");
                        let target = first.split_whitespace().nth(1).unwrap_or("/");
                        if target == t0p { s0h.fetch_add(1, Ordering::Relaxed); }
                        let mut rng = None;
                        for line in lines {
                            if let Some((k, v)) = line.split_once(':') && k.trim().eq_ignore_ascii_case("range") {
                                rng = Some(v.trim().to_string());
                            }
                        }
                        let blob_opt = rh.lock().unwrap().get(target).cloned();
                        let (hdr, body) = if let Some(blob) = blob_opt {
                            if let Some(r) = rng {
                                let (ss, ee) = r.strip_prefix("bytes=").unwrap().split_once('-').unwrap();
                                let s: usize = ss.parse().unwrap();
                                let e: usize = ee.parse::<usize>().unwrap().min(blob.len() - 1);
                                (format!("HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {s}-{e}/{}\r\nContent-Length: {}\r\n\r\n", blob.len(), e - s + 1), blob[s..=e].to_vec())
                            } else {
                                (format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n", blob.len()), blob)
                            }
                        } else {
                            ("HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n".into(), Vec::new())
                        };
                        if sock.write_all(hdr.as_bytes()).await.is_err() || (!body.is_empty() && sock.write_all(&body).await.is_err()) {
                            break;
                        }
                    }
                });
            }
        });

        let engine = Arc::new(crate::TileEngine::new(8 * 1024 * 1024));
        let repo_url = format!("http://{addr}/repo");

        // 1) Tag v1.0 -> snapshot t0 (baseline Mt. Rainier DEM)
        let r_tag = super::super::handle_request(
            engine.clone(),
            Request::builder().uri(format!("/zarr/preview.png?url={repo_url}&tag=v1.0&variable=elev&colormap_name=terrain&rescale=500,4400")).body(Full::new(Bytes::new())).unwrap(),
        ).await.unwrap();
        let st_t0 = r_tag.status();
        let etag_t0 = r_tag.headers().get(ETAG).and_then(|v| v.to_str().ok()).unwrap_or("").to_string();
        let png_t0 = r_tag.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(st_t0, StatusCode::OK, "r_tag failed: {}", String::from_utf8_lossy(&png_t0));

        // Switch to ?snapshot=<t0> -> reuses cached snapshot (ZERO additional snapshot GETs!), and
        // repeat request with If-None-Match returns 304 Not Modified cleanly with zero network traffic.
        let before_pinned = snap_t0_gets.load(Ordering::Relaxed);
        let r_pinned = super::super::handle_request(
            engine.clone(),
            Request::builder().uri(format!("/zarr/preview.png?url={repo_url}&snapshot={snap_t0_id}&variable=elev&colormap_name=terrain&rescale=500,4400"))
                .body(Full::new(Bytes::new())).unwrap(),
        ).await.unwrap();
        assert_eq!(r_pinned.status(), StatusCode::OK);
        let etag_pinned = r_pinned.headers().get(ETAG).unwrap().to_str().unwrap().to_string();
        assert_eq!(snap_t0_gets.load(Ordering::Relaxed), before_pinned, "pinned ?snapshot= must reuse cached snapshot without upstream GETs");
        let r_pinned_304 = super::super::handle_request(
            engine.clone(),
            Request::builder().uri(format!("/zarr/preview.png?url={repo_url}&snapshot={snap_t0_id}&variable=elev&colormap_name=terrain&rescale=500,4400"))
                .header("if-none-match", &etag_pinned)
                .body(Full::new(Bytes::new())).unwrap(),
        ).await.unwrap();
        assert_eq!(r_pinned_304.status(), StatusCode::NOT_MODIFIED);
        assert_eq!(snap_t0_gets.load(Ordering::Relaxed), before_pinned);

        // 2) Branch main -> snapshot t1 (must yield distinct ETag & statistics!)
        let r_branch = super::super::handle_request(
            engine.clone(),
            Request::builder().uri(format!("/zarr/preview.png?url={repo_url}&branch=main&variable=elev&colormap_name=plasma&rescale=2200,4400")).body(Full::new(Bytes::new())).unwrap(),
        ).await.unwrap();
        let st_t1 = r_branch.status();
        let etag_t1 = r_branch.headers().get(ETAG).and_then(|v| v.to_str().ok()).unwrap_or("").to_string();
        let png_t1 = r_branch.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(st_t1, StatusCode::OK, "r_branch failed: {}", String::from_utf8_lossy(&png_t1));
        assert_ne!(etag_t0, etag_t1);

        let r_stats0 = super::super::handle_request(
            engine.clone(),
            Request::builder().uri(format!("/zarr/statistics?url={repo_url}&tag=v1.0&variable=elev")).body(Full::new(Bytes::new())).unwrap(),
        ).await.unwrap();
        let r_stats1 = super::super::handle_request(
            engine.clone(),
            Request::builder().uri(format!("/zarr/statistics?url={repo_url}&branch=main&variable=elev")).body(Full::new(Bytes::new())).unwrap(),
        ).await.unwrap();
        let s0_json: Value = serde_json::from_slice(&r_stats0.into_body().collect().await.unwrap().to_bytes()).unwrap();
        let s1_json: Value = serde_json::from_slice(&r_stats1.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_ne!(s0_json["b1"]["min"], s1_json["b1"]["min"]);

        // 3) Security & error semantics:
        // Mutual exclusion -> 400
        let r_excl = super::super::handle_request(
            engine.clone(),
            Request::builder().uri(format!("/zarr/info?url={repo_url}&branch=main&snapshot={snap_t0_id}")).body(Full::new(Bytes::new())).unwrap(),
        ).await.unwrap();
        assert_eq!(r_excl.status(), StatusCode::BAD_REQUEST);
        // Traversal -> 400
        let r_trav = super::super::handle_request(
            engine.clone(),
            Request::builder().uri(format!("/zarr/info?url={repo_url}&branch=../../etc")).body(Full::new(Bytes::new())).unwrap(),
        ).await.unwrap();
        assert_eq!(r_trav.status(), StatusCode::BAD_REQUEST);
        // Unlistable HTTP branch -> 501
        let r_501 = super::super::handle_request(
            engine.clone(),
            Request::builder().uri(format!("/zarr/info?url={repo_url}&branch=dev")).body(Full::new(Bytes::new())).unwrap(),
        ).await.unwrap();
        assert_eq!(r_501.status(), StatusCode::NOT_IMPLEMENTED);
        // Remote->local file:// virtual chunk -> 403 Forbidden
        let r_403 = super::super::handle_request(
            engine.clone(),
            Request::builder().uri(format!("/zarr/preview.png?url={repo_url}&snapshot={snap_ssrf_id}&variable=elev")).body(Full::new(Bytes::new())).unwrap(),
        ).await.unwrap();
        assert_eq!(r_403.status(), StatusCode::FORBIDDEN);

        // 4) Local filesystem branch sequence listing (refs/branch.main/<seq>.json lex-first wins)
        let local_repo = std::env::temp_dir().join("cogzilla_icechunk_local_repo_test");
        let _ = std::fs::remove_dir_all(&local_repo);
        std::fs::create_dir_all(local_repo.join("snapshots")).unwrap();
        std::fs::create_dir_all(local_repo.join("manifests")).unwrap();
        std::fs::create_dir_all(local_repo.join("chunks")).unwrap();
        std::fs::create_dir_all(local_repo.join("refs/branch.main")).unwrap();
        for (k, v) in routes.lock().unwrap().iter() {
            if let Some(rel) = k.strip_prefix("/repo/") {
                if rel.starts_with("refs/branch.") { continue; }
                let dest = local_repo.join(rel);
                std::fs::create_dir_all(dest.parent().unwrap()).unwrap();
                std::fs::write(dest, v).unwrap();
            }
        }
        std::fs::write(local_repo.join("refs/branch.main/00000001.json"), format!(r#"{{"snapshot":"{snap_t1_id}"}}"#)).unwrap();
        std::fs::write(local_repo.join("refs/branch.main/00000002.json"), format!(r#"{{"snapshot":"{snap_t0_id}"}}"#)).unwrap();
        let r_local = super::super::handle_request(
            engine.clone(),
            Request::builder().uri(format!("/zarr/info?url={}", local_repo.display())).body(Full::new(Bytes::new())).unwrap(),
        ).await.unwrap();
        assert_eq!(r_local.status(), StatusCode::OK);
        let _ = std::fs::remove_dir_all(&local_repo);

        if let Ok(out_dir) = std::env::var("COGZILLA_ICECHUNK_PREVIEW_DIR") {
            std::fs::write(format!("{out_dir}/demo_714_t0.png"), &png_t0).unwrap();
            std::fs::write(format!("{out_dir}/demo_714_t1.png"), &png_t1).unwrap();
            eprintln!("ICECHUNK_TAG_ETAG={etag_t0}");
            eprintln!("ICECHUNK_BRANCH_ETAG={etag_t1}");
            eprintln!("ICECHUNK_T0_STATS={}", s0_json["b1"]);
            eprintln!("ICECHUNK_T1_STATS={}", s1_json["b1"]);
        }

        srv.abort();
    }

    fn write_test_zarr_v3(
        dir: &std::path::Path,
        gm_attrs: Value,
        x_vals: &[f64],
        y_vals: &[f64],
        x_units: Option<&str>,
        y_units: Option<&str>,
        data: &[f32],
    ) {
        let _ = std::fs::remove_dir_all(dir);
        std::fs::create_dir_all(dir.join("gm")).unwrap();
        std::fs::create_dir_all(dir.join("x/c")).unwrap();
        std::fs::create_dir_all(dir.join("y/c")).unwrap();
        std::fs::create_dir_all(dir.join("band/c/0")).unwrap();

        let root = serde_json::json!({"zarr_format": 3, "node_type": "group", "attributes": {}});
        std::fs::write(dir.join("zarr.json"), serde_json::to_vec(&root).unwrap()).unwrap();

        let gm_meta = serde_json::json!({
            "zarr_format": 3, "node_type": "array", "shape": [],
            "data_type": "int32",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": []}},
            "chunk_key_encoding": {"name": "default"},
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "fill_value": 0,
            "attributes": gm_attrs
        });
        std::fs::write(dir.join("gm/zarr.json"), serde_json::to_vec(&gm_meta).unwrap()).unwrap();

        let mut x_attrs = serde_json::Map::new();
        x_attrs.insert("axis".into(), serde_json::json!("X"));
        if let Some(u) = x_units {
            x_attrs.insert("units".into(), serde_json::json!(u));
        }
        let x_meta = serde_json::json!({
            "zarr_format": 3, "node_type": "array", "shape": [x_vals.len()],
            "data_type": "float64",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [x_vals.len()]}},
            "chunk_key_encoding": {"name": "default"},
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "fill_value": 0.0,
            "dimension_names": ["x"],
            "attributes": x_attrs
        });
        std::fs::write(dir.join("x/zarr.json"), serde_json::to_vec(&x_meta).unwrap()).unwrap();
        let x_bytes: Vec<u8> = x_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(dir.join("x/c/0"), x_bytes).unwrap();

        let mut y_attrs = serde_json::Map::new();
        y_attrs.insert("axis".into(), serde_json::json!("Y"));
        if let Some(u) = y_units {
            y_attrs.insert("units".into(), serde_json::json!(u));
        }
        let y_meta = serde_json::json!({
            "zarr_format": 3, "node_type": "array", "shape": [y_vals.len()],
            "data_type": "float64",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [y_vals.len()]}},
            "chunk_key_encoding": {"name": "default"},
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "fill_value": 0.0,
            "dimension_names": ["y"],
            "attributes": y_attrs
        });
        std::fs::write(dir.join("y/zarr.json"), serde_json::to_vec(&y_meta).unwrap()).unwrap();
        let y_bytes: Vec<u8> = y_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(dir.join("y/c/0"), y_bytes).unwrap();

        let b_meta = serde_json::json!({
            "zarr_format": 3, "node_type": "array", "shape": [y_vals.len(), x_vals.len()],
            "data_type": "float32",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [y_vals.len(), x_vals.len()]}},
            "chunk_key_encoding": {"name": "default"},
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "fill_value": "NaN",
            "dimension_names": ["y", "x"],
            "attributes": {"grid_mapping": "gm"}
        });
        std::fs::write(dir.join("band/zarr.json"), serde_json::to_vec(&b_meta).unwrap()).unwrap();
        let b_bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(dir.join("band/c/0/0"), b_bytes).unwrap();
    }

    #[tokio::test]
    async fn zarr_info_point_tiles_support_geos_rad_m_omerc_rotated_pole_and_krovak() {
        use http_body_util::BodyExt;
        let base_tmp = std::env::temp_dir().join(format!("cogzilla_792_zarr_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base_tmp);
        std::fs::create_dir_all(&base_tmp).unwrap();
        let engine = Arc::new(TileEngine::new(32 * 1024 * 1024));

        // 1. GOES-16 full-disk geostationary in radians (sweep="x")
        let n = 64usize;
        let span = 0.151_872 * 2.0;
        let dx = span / (n as f64);
        let x_rad: Vec<f64> = (0..n).map(|i| -0.151_872 + (i as f64 + 0.5) * dx).collect();
        let y_rad: Vec<f64> = (0..n).map(|i| 0.151_872 - (i as f64 + 0.5) * dx).collect();
        let d_geos: Vec<f32> = (0..(n * n)).map(|i| (i as f32) + 10.0).collect();
        let dir_geos_rad = base_tmp.join("geos_rad.zarr");
        write_test_zarr_v3(
            &dir_geos_rad,
            serde_json::json!({
                "grid_mapping_name": "geostationary",
                "perspective_point_height": 35_786_023.0,
                "longitude_of_projection_origin": -75.0,
                "sweep_angle_axis": "x",
                "semi_major_axis": 6_378_137.0,
                "inverse_flattening": 298.257_222_101
            }),
            &x_rad,
            &y_rad,
            Some("rad"),
            Some("rad"),
            &d_geos,
        );
        let u_rad = dir_geos_rad.display().to_string();
        let r_info = super::super::handle_request(
            engine.clone(),
            Request::builder().uri(format!("/zarr/info?url={u_rad}&variable=band")).body(Full::new(Bytes::new())).unwrap(),
        ).await.unwrap();
        assert_eq!(r_info.status(), StatusCode::OK);
        let info: Value = serde_json::from_slice(&r_info.into_body().collect().await.unwrap().to_bytes()).unwrap();
        let wb = info["wgs84_bounds"].as_array().unwrap();
        assert!(wb[0].as_f64().unwrap() < -150.0 && wb[2].as_f64().unwrap() > 0.0, "wgs84_bounds={wb:?}");

        let r_pt = super::super::handle_request(
            engine.clone(),
            Request::builder().uri(format!("/zarr/point/-75.0,0.0?url={u_rad}&variable=band")).body(Full::new(Bytes::new())).unwrap(),
        ).await.unwrap();
        assert_eq!(r_pt.status(), StatusCode::OK);

        // Horizon-straddling tile (z=4/8/7: lon 0..22.5E, lat 0..21.9N) renders cleanly with Earth+space mask
        let r_tile = super::super::handle_request(
            engine.clone(),
            Request::builder().uri(format!("/zarr/tiles/WebMercatorQuad/4/8/7.npy?url={u_rad}&variable=band")).body(Full::new(Bytes::new())).unwrap(),
        ).await.unwrap();
        assert_eq!(r_tile.status(), StatusCode::OK);
        let npy = r_tile.into_body().collect().await.unwrap().to_bytes();
        let hdr = npy.iter().position(|&b| b == b'\n').unwrap() + 1;
        let payload = &npy[hdr..];
        let vals: Vec<f32> = payload.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        // Shape is [2, 256, 256]: band 0 = data, band 1 = mask (f32::MAX valid, f32::MIN space)
        let mask_plane = &vals[256 * 256..];
        let n_valid = mask_plane.iter().filter(|&&m| m > 0.0).count();
        assert!(n_valid > 0 && n_valid < 256 * 256, "expected Earth+space mix, got n_valid={n_valid}");

        // 2. Geostationary in metres (sweep="y")
        let x_m: Vec<f64> = x_rad.iter().map(|v| v * 35_785_831.0).collect();
        let y_m: Vec<f64> = y_rad.iter().map(|v| v * 35_785_831.0).collect();
        let dir_geos_m = base_tmp.join("geos_m.zarr");
        write_test_zarr_v3(
            &dir_geos_m,
            serde_json::json!({
                "grid_mapping_name": "geostationary",
                "perspective_point_height": 35_785_831.0,
                "longitude_of_projection_origin": 0.0,
                "sweep_angle_axis": "y"
            }),
            &x_m,
            &y_m,
            Some("m"),
            Some("m"),
            &d_geos,
        );
        let u_m = dir_geos_m.display().to_string();
        let r_pt_m = super::super::handle_request(
            engine.clone(),
            Request::builder().uri(format!("/zarr/point/0.0,0.0?url={u_m}&variable=band")).body(Full::new(Bytes::new())).unwrap(),
        ).await.unwrap();
        assert_eq!(r_pt_m.status(), StatusCode::OK);

        // 3. Rotated pole with 0..360 rlon [331.75..363.25] covering Central Europe (10E, 50N)
        let rlon: Vec<f64> = (0..n).map(|i| 331.75 + i as f64 * 0.5).collect();
        let rlat: Vec<f64> = (0..n).map(|i| 15.0 - i as f64 * 0.5).collect();
        let dir_rot = base_tmp.join("rotated.zarr");
        write_test_zarr_v3(
            &dir_rot,
            serde_json::json!({
                "grid_mapping_name": "rotated_latitude_longitude",
                "grid_north_pole_latitude": 39.25,
                "grid_north_pole_longitude": -162.0,
                "north_pole_grid_longitude": 0.0
            }),
            &rlon,
            &rlat,
            Some("degrees"),
            Some("degrees"),
            &d_geos,
        );
        let u_rot = dir_rot.display().to_string();
        let r_pt_rot = super::super::handle_request(
            engine.clone(),
            Request::builder().uri(format!("/zarr/point/10.0,50.0?url={u_rot}&variable=band")).body(Full::new(Bytes::new())).unwrap(),
        ).await.unwrap();
        assert_eq!(r_pt_rot.status(), StatusCode::OK);
        let r_tile_rot = super::super::handle_request(
            engine.clone(),
            Request::builder().uri(format!("/zarr/tiles/WebMercatorQuad/5/16/10.png?url={u_rot}&variable=band&rescale=0,5000")).body(Full::new(Bytes::new())).unwrap(),
        ).await.unwrap();
        assert_eq!(r_tile_rot.status(), StatusCode::OK);

        // 4. Oblique Mercator (CF "oblique_mercator")
        let crs_om = cogzilla_proj::CrsModel::from_epsg(26931).unwrap();
        let (jx, jy) = crs_om.from_lonlat_deg(-134.42, 58.30);
        let x_om: Vec<f64> = (0..n).map(|i| jx - 16_000.0 + (i as f64 + 0.5) * 500.0).collect();
        let y_om: Vec<f64> = (0..n).map(|i| jy + 16_000.0 - (i as f64 + 0.5) * 500.0).collect();
        let dir_om = base_tmp.join("omerc.zarr");
        write_test_zarr_v3(
            &dir_om,
            serde_json::json!({
                "grid_mapping_name": "oblique_mercator",
                "latitude_of_projection_origin": 57.0,
                "longitude_of_projection_origin": -133.666_666_666_667,
                "azimuth_of_central_line": 323.130_102_361_111,
                "rectified_grid_angle": 323.130_102_361_111,
                "scale_factor_at_projection_origin": 0.9999,
                "false_easting": 5_000_000.0,
                "false_northing": -5_000_000.0,
                "no_uoff": true,
                "semi_major_axis": 6_378_137.0,
                "inverse_flattening": 298.257_222_101
            }),
            &x_om,
            &y_om,
            Some("m"),
            Some("m"),
            &d_geos,
        );
        let u_om = dir_om.display().to_string();
        let r_pt_om = super::super::handle_request(
            engine.clone(),
            Request::builder().uri(format!("/zarr/point/-134.42,58.30?url={u_om}&variable=band")).body(Full::new(Bytes::new())).unwrap(),
        ).await.unwrap();
        assert_eq!(r_pt_om.status(), StatusCode::OK);

        // 5. Krovak (CF "krovak" with EPSG:5514 WKT) over Prague (14.42E, 50.08N)
        let crs_kr = cogzilla_proj::CrsModel::from_epsg(5514).unwrap();
        let (kx, ky) = crs_kr.from_lonlat_deg(14.42, 50.08);
        let x_kr: Vec<f64> = (0..n).map(|i| kx - 16_000.0 + (i as f64 + 0.5) * 500.0).collect();
        let y_kr: Vec<f64> = (0..n).map(|i| ky + 16_000.0 - (i as f64 + 0.5) * 500.0).collect();
        let dir_kr = base_tmp.join("krovak.zarr");
        write_test_zarr_v3(
            &dir_kr,
            serde_json::json!({
                "grid_mapping_name": "krovak",
                "crs_wkt": "PROJCRS[\"S-JTSK / Krovak East North\",ID[\"EPSG\",5514]]"
            }),
            &x_kr,
            &y_kr,
            Some("m"),
            Some("m"),
            &d_geos,
        );
        let u_kr = dir_kr.display().to_string();
        let r_pt_kr = super::super::handle_request(
            engine.clone(),
            Request::builder().uri(format!("/zarr/point/14.42,50.08?url={u_kr}&variable=band")).body(Full::new(Bytes::new())).unwrap(),
        ).await.unwrap();
        assert_eq!(r_pt_kr.status(), StatusCode::OK);

        let _ = std::fs::remove_dir_all(&base_tmp);
    }
}
