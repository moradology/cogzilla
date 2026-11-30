//! Thin HTTP handlers for `/zarr/statistics` (GET/POST), `/zarr/points`, `/zarr/profile`,
//! and `/zarr/feature` (POST).

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_proj::CrsModel;
use cogzilla_tiler::zarr::{
    OwnedSelectedVariable, ZarrBandSelection, resolve_zarr_feature_bounds,
    resolve_zarr_profile_target, wrap_feature_statistics,
};
use cogzilla_zarr::{SelectedVariable, ZarrError, ZarrGeo, select_variable};
use http_body_util::Full;
use hyper::header::{ACCESS_CONTROL_ALLOW_ORIGIN, CONTENT_TYPE, HeaderValue};
use hyper::{Method, Response, StatusCode};
use serde_json::Value;

use crate::engine::{EngineError, TileEngine};
// Keep transitional `crate::stats` re-exports live without editing `src/stats.rs` outside owned paths.
#[allow(unused_imports)]
use crate::stats::{PolygonMask, compute_f64_band_stats as _, gpu_band_stats_to_json as _};

use super::query::{
    ZarrQuery, open_store_and_hierarchy, open_zarr_ctx, parse_output_format,
    resolve_zarr_selection, zarr_render_spec_from_query,
};
use super::render::{render_zarr_coords_to_bytes, resolve_zarr_auto_rescale};
use super::routes::json_ok;
use super::{ServerZarrStore, resolve_geo_cached, server_zarr_caches, zarr_err_to_engine_err};

fn parse_coord_crs_opt(code: Option<u16>) -> Result<Option<CrsModel>, ZarrError> {
    code.map(|c| {
        CrsModel::from_epsg(c).map_err(|e| ZarrError::UnsupportedCrs {
            crs: format!("EPSG:{c}"),
            detail: e.to_string(),
        })
    })
    .transpose()
}

fn map_analytics_err(e: EngineError) -> ZarrError {
    match e {
        EngineError::NotFound(k) => ZarrError::NotFound { key: k },
        other => ZarrError::InvalidSelection { detail: other.to_string() },
    }
}

#[allow(clippy::too_many_arguments)]
async fn compute_zarr_mask_stats(
    engine: &TileEngine,
    store: &ServerZarrStore,
    sel_var: &SelectedVariable<'_>,
    geo: &ZarrGeo,
    selection: &ZarrBandSelection,
    mask: &PolygonMask,
    q: &ZarrQuery,
    empty_if_outside: bool,
) -> Result<Value, ZarrError> {
    let opts = q.stats_opts.as_ref().map_err(|d| ZarrError::InvalidSelection { detail: d.clone() })?;
    cogzilla_tiler::zarr::zonal::compute_zarr_mask_stats(
        engine.gpu.as_deref(), Some(&engine.stats), server_zarr_caches(), store, sel_var, geo,
        selection, mask, q.area_weighted, q.common.unscale, q.common.nodata, opts,
        empty_if_outside, engine.gpu.as_deref().and_then(|g| g.temporal_cube_gpu()),
    )
    .await
}

#[derive(Clone)]
struct ZarrMaskRunner {
    engine: Arc<TileEngine>,
    store: Arc<ServerZarrStore>,
    var: Arc<OwnedSelectedVariable>,
    geo: Arc<ZarrGeo>,
    sel: Arc<ZarrBandSelection>,
    q: ZarrQuery,
}

impl ZarrMaskRunner {
    async fn run(self, mask: Arc<PolygonMask>) -> Result<Value, EngineError> {
        let sv = self.var.as_selected();
        compute_zarr_mask_stats(
            &self.engine, &self.store, &sv, &self.geo, &self.sel, &mask, &self.q, true,
        )
        .await
        .map_err(zarr_err_to_engine_err)
    }
}

pub(super) async fn handle_statistics(
    engine: &Arc<TileEngine>,
    method: &Method,
    q: &ZarrQuery,
    accept_hdr: Option<&str>,
    body_bytes: Bytes,
) -> Result<super::super::Resp, EngineError> {
    let ndjson = super::super::statistics::wants_ndjson(accept_hdr, q.common.format_param.as_deref());
    super::super::statistics::reject_zones_url_with_body(q.common.zones_url.as_deref(), &body_bytes)?;

    let (store, hierarchy, validator) = open_store_and_hierarchy(&engine.store, q)
        .await
        .map_err(zarr_err_to_engine_err)?;
    let eff_group = cogzilla_tiler::zarr::resolve_default_multiscale_group(
        &hierarchy, q.zp.group.as_deref(), q.zp.variable.as_deref(),
    );
    let sel_var = select_variable(&hierarchy, eff_group.as_deref(), q.zp.variable.as_deref())
        .map_err(zarr_err_to_engine_err)?;
    let group = hierarchy.group(eff_group.as_deref()).map_err(zarr_err_to_engine_err)?;
    let selection = Arc::new(
        resolve_zarr_selection(&store, &hierarchy, &group, &sel_var, q)
            .await
            .map_err(zarr_err_to_engine_err)?,
    );
    let opts = q.stats_opts.as_ref().map_err(|d| EngineError::BadRequest(d.clone()))?;

    if q.common.zones_url.is_none() && (*method == Method::GET || body_bytes.is_empty()) {
        let body = cogzilla_tiler::zarr::compute_zarr_whole_stats_json(
            engine.gpu.as_deref(), Some(&engine.stats), server_zarr_caches(), q.url().unwrap_or(""),
            &validator, &store, &sel_var, &selection, q.common.unscale, q.common.nodata, opts,
        )
        .await
        .map_err(zarr_err_to_engine_err)?;
        return Ok(super::super::plain_resp(StatusCode::OK, Bytes::from(body.to_string()), "application/json"));
    }

    let geo = resolve_geo_cached(
        q.url(), &validator, &store, &group, eff_group.as_deref(), &sel_var.name, sel_var.meta,
    )
    .await
    .map_err(zarr_err_to_engine_err)?;
    let coord_crs_model = parse_coord_crs_opt(q.coord_crs).map_err(zarr_err_to_engine_err)?;

    if let Some(zones_url) = q.common.zones_url.as_deref() {
        let ds_bounds = geo.wgs84_bounds();
        let runner = ZarrMaskRunner {
            engine: Arc::clone(engine), store: Arc::new(store),
            var: Arc::new(OwnedSelectedVariable::from_selected(&sel_var)),
            geo, sel: selection, q: q.clone(),
        };
        return super::super::statistics::execute_zones_statistics(
            engine, zones_url, q.common.id_field.as_deref(), q.common.columns.as_deref(),
            q.common.return_geometry, coord_crs_model.as_ref(), Some(ds_bounds),
            q.common.bbox_param, q.common.bbox_crs.as_ref().map(|(c, _)| c), ndjson,
            move |mask, _| {
                let r = runner.clone();
                async move { Ok((r.run(mask).await?, Vec::new())) }
            },
        )
        .await;
    }

    let mut geojson: Value = serde_json::from_slice(&body_bytes)
        .map_err(|e| EngineError::BadRequest(format!("invalid GeoJSON: {e}")))?;
    if geojson.get("type").and_then(Value::as_str) == Some("FeatureCollection") {
        let runner = ZarrMaskRunner {
            engine: Arc::clone(engine), store: Arc::new(store),
            var: Arc::new(OwnedSelectedVariable::from_selected(&sel_var)),
            geo, sel: selection, q: q.clone(),
        };
        super::super::run_feature_collection_stats(
            &mut geojson,
            coord_crs_model.as_ref(),
            move |mask, _| {
                let r = runner.clone();
                async move { Ok((r.run(mask).await?, ())) }
            },
        )
        .await?;
        return Ok(super::super::statistics::format_statistics_response(
            geojson, q.common.return_geometry, ndjson, None,
        ));
    }

    let (mask, _) = PolygonMask::from_geojson_in_crs(&geojson, coord_crs_model.as_ref())?;
    let stats = compute_zarr_mask_stats(engine, &store, &sel_var, &geo, &selection, &mask, q, false)
        .await
        .map_err(zarr_err_to_engine_err)?;
    Ok(super::super::statistics::format_statistics_response(
        wrap_feature_statistics(geojson, stats), q.common.return_geometry, ndjson, None,
    ))
}

pub(super) async fn handle_post_points(
    io: &Arc<cogzilla_io::CogStore>,
    q: &ZarrQuery,
    body: Bytes,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let ctx = open_zarr_ctx(io, q, true).await?;
    let (sel_var, group) = (ctx.select_var(q)?, ctx.group()?);
    let band_idx = match resolve_zarr_selection(&ctx.store, &ctx.hierarchy, &group, &sel_var, q).await?
    {
        sel @ ZarrBandSelection::Single(_) => sel.single_band_idx(),
        ZarrBandSelection::Temporal(_) => {
            return Err(ZarrError::InvalidSelection {
                detail: "temporal reducers are not supported on POST /zarr/points".into(),
            });
        }
    };
    let coord_crs_model = parse_coord_crs_opt(q.coord_crs)?;
    let doc = super::super::analytics::handle_zarr_points_from_parts(
        &ctx.store, &sel_var.store_prefix, sel_var.meta, sel_var.dims.x_axis, sel_var.dims.y_axis,
        &ctx.geo, band_idx, coord_crs_model.as_ref(), q.zp.resample, q.common.unscale,
        q.common.nodata, q.common.expr_raw.as_deref(), &body,
    )
    .await
    .map_err(map_analytics_err)?;
    Ok(json_ok(&doc, "application/json"))
}

pub(super) async fn handle_post_profile(
    io: &Arc<cogzilla_io::CogStore>,
    q: &ZarrQuery,
    raw_query: &str,
    body: Bytes,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let ctx = open_zarr_ctx(io, q, true).await?;
    let (sel_var, group) = (ctx.select_var(q)?, ctx.group()?);
    let band_idx = match resolve_zarr_selection(&ctx.store, &ctx.hierarchy, &group, &sel_var, q).await?
    {
        sel @ ZarrBandSelection::Single(_) => sel.single_band_idx(),
        ZarrBandSelection::Temporal(_) => {
            return Err(ZarrError::InvalidSelection {
                detail: "temporal reducers are not supported on POST /zarr/profile".into(),
            });
        }
    };
    let coord_crs_model = parse_coord_crs_opt(q.coord_crs)?;
    let (prof, resample, ds_m) = super::super::analytics::prepare_zarr_profile(
        raw_query, q.zp.resample, q.resample_explicit(), coord_crs_model.as_ref(), &ctx.geo,
        sel_var.meta.shape[sel_var.dims.x_axis].min(u32::MAX as u64) as u32,
        sel_var.meta.shape[sel_var.dims.y_axis].min(u32::MAX as u64) as u32,
        &body,
    )
    .map_err(map_analytics_err)?;
    let target = resolve_zarr_profile_target(
        server_zarr_caches(), q.url(), &ctx.validator, &ctx.store, &ctx.hierarchy,
        q.zp.group.as_deref(), &sel_var, Arc::clone(&ctx.geo), band_idx, &q.zp.sel, q.zp.bidx,
        q.zp.decode_times, q.zp.temporal_op.as_deref(), q.zp.trend_unit.as_deref(),
        q.zp.threshold_explicit, ds_m,
    )
    .await;
    let doc = super::super::analytics::finish_zarr_profile(
        &ctx.store, &target.store_prefix, target.meta, target.x_axis, target.y_axis, &target.geo,
        target.band_idx, &prof, resample, q.common.unscale, q.common.nodata,
        q.common.expr_raw.as_deref(),
    )
    .await
    .map_err(map_analytics_err)?;
    Ok(json_ok(&doc, "application/json"))
}

pub(super) async fn handle_post_feature(
    engine: &Arc<TileEngine>,
    q: &ZarrQuery,
    dims: Option<(u32, u32)>,
    ext: Option<&str>,
    body: Bytes,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let geojson: Value = serde_json::from_slice(&body)?;
    let coord_crs_model = parse_coord_crs_opt(q.coord_crs)?;
    let (mask, wgs_bbox) = PolygonMask::from_geojson_in_crs(&geojson, coord_crs_model.as_ref())
        .map_err(|e| ZarrError::InvalidSelection { detail: e.to_string() })?;
    let _spec = zarr_render_spec_from_query(q)?;
    let ctx = open_zarr_ctx(&engine.store, q, false).await?;
    let (sel_var, group) = (ctx.select_var(q)?, ctx.group()?);
    let selection = resolve_zarr_selection(&ctx.store, &ctx.hierarchy, &group, &sel_var, q).await?;
    let (q_res, _) = resolve_zarr_auto_rescale(
        engine, &ctx.store, &ctx.hierarchy, &sel_var, &selection, q, &ctx.validator,
    )
    .await?;
    let (out_w, out_h) = dims.unwrap_or((256, 256));
    let (dst_crs, dst_epsg, dst_bounds) =
        resolve_zarr_feature_bounds(&mask, wgs_bbox, q_res.coord_crs, q_res.dst_crs)?;
    let (fmt, content_type) = parse_output_format(ext, q_res.common.format_param.as_deref());
    let encoded = render_zarr_coords_to_bytes(
        engine, q_res.url().unwrap_or(""), &ctx.validator, &ctx.store, &sel_var, &ctx.geo,
        &selection, &dst_crs, dst_bounds, dst_epsg, out_w, out_h, q_res.shape_mask.then_some(&mask),
        &q_res, fmt,
    )
    .await?;
    let mut resp = Response::builder()
        .status(StatusCode::OK)
        .header(CONTENT_TYPE, HeaderValue::from_static(content_type))
        .header(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"))
        .body(Full::new(encoded))
        .unwrap();
    super::super::attach_geo_headers(&mut resp, dst_bounds, Some(dst_epsg), false);
    Ok(resp)
}
