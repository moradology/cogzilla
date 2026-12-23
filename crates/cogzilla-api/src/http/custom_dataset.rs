//! HTTP route family (`/datasets/{name}/*`) serving registered custom [`DatasetReader`]s
//! (backed by [`cogzilla_tiler::Dataset::Custom`]) and registered local COGs through the
//! unified [`DatasetReader`] trait.

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_tiler::{
    DatasetReader, GeoBox, OutputFormat, PointOpts, RenderPlan, Target, TilerError,
    TilerOutputFormat,
};
use hyper::Method;

use crate::api::metadata::{TileJsonSpec, build_tilejson_3};
use crate::engine::TileEngine;
use crate::http::band_request::build_render_style;
use crate::http::geo::coord_to_lonlat;
use crate::http::ogc::{build_stats_options, effective_bbox_max_size, method_not_allowed_resp};
use crate::http::parsing::{
    ParsedTilePath, apply_tilejson_overrides, parse_bbox4, parse_point_coord, parse_pq_ext_format,
    parse_tile_path, parse_wxh_ext, project_bounds_to_crs, resolve_input_bbox, resolve_query_dims,
};
use crate::http::query::ParsedQuery;
use crate::http::request_helpers::{TileGridPlan, build_tile_geobox, resolve_custom_lut_opt};
use crate::http::responses::{
    TileGeoOpts, attach_tile_geo_headers_opts, error_to_http_response, to_http_response,
    to_http_response_cached,
};
use crate::http::{RequestCtx, Resp};

fn build_dataset_plan(
    pq: &ParsedQuery,
    info: &cogzilla_tiler::DatasetInfo,
    ext_opt: Option<&str>,
    auto_fmt: bool,
    buffer_px: u32,
) -> Result<(RenderPlan, &'static str), TilerError> {
    let eff_ext = ext_opt.or(pq.format_param.as_deref()).unwrap_or("png");
    let (raw_fmt, ct) = parse_pq_ext_format(eff_ext, pq)?;
    let default_bands = info.band_count.max(1);
    let style = build_render_style(pq, default_bands, info.sample_type)?;
    let custom_colormap = resolve_custom_lut_opt(pq, None, &style)?;
    let color_formula = pq.parse_color_formula()?;
    let format = if auto_fmt {
        TilerOutputFormat::Auto
    } else if ct == crate::http::format::GEOTIFF_CONTENT_TYPE {
        TilerOutputFormat::GeoTiff(cogzilla_tiler::GeoTiffWriteOptions::default())
    } else {
        TilerOutputFormat::Raster(raw_fmt)
    };
    let plan = RenderPlan {
        style,
        format,
        resample: pq.resample,
        unscale: pq.unscale,
        nodata_override: pq.nodata,
        return_mask: pq.return_mask,
        buffer_px,
        custom_colormap,
        custom_algorithm: pq.custom_algorithm_invocation(),
        color_formula,
        ortho: pq.ortho_options(),
    };
    Ok((plan, ct))
}

fn dataset_info_json(name: &str, info: &cogzilla_tiler::DatasetInfo) -> serde_json::Value {
    let band_metadata: Vec<serde_json::Value> = (0..usize::from(info.band_count))
        .map(|i| {
            let bname = format!("b{}", i + 1);
            let desc = info
                .band_descriptions
                .get(i)
                .filter(|s| !s.is_empty())
                .cloned()
                .unwrap_or_else(|| bname.clone());
            serde_json::json!([bname, desc])
        })
        .collect();
    serde_json::json!({
        "name": name,
        "bounds": info.bounds_wgs84,
        "minzoom": info.minzoom,
        "maxzoom": info.maxzoom,
        "width": info.width,
        "height": info.height,
        "count": info.band_count,
        "dtype": info.sample_type.numpy_name(),
        "nodata_value": info.nodata,
        "band_descriptions": band_metadata,
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn handle_registered_dataset_tile_cached(
    engine: &Arc<TileEngine>,
    dataset_name: &str,
    tms: &str,
    parsed: Option<ParsedTilePath<'_>>,
    pq: &ParsedQuery,
    path: &str,
    raw_query: &str,
    if_none_match: Option<&str>,
) -> Resp {
    handle_dataset_tile_cached_inner(
        engine,
        Some(dataset_name),
        None,
        tms,
        parsed,
        pq,
        path,
        raw_query,
        if_none_match,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn handle_dataset_tile_cached_inner(
    engine: &Arc<TileEngine>,
    dataset_name: Option<&str>,
    pre_resolved: Option<&cogzilla_tiler::DynDatasetReader>,
    tms: &str,
    parsed: Option<ParsedTilePath<'_>>,
    pq: &ParsedQuery,
    path: &str,
    raw_query: &str,
    if_none_match: Option<&str>,
) -> Resp {
    let Some((z, x, y, scale_opt, ext_opt)) = parsed else {
        return to_http_response(
            engine,
            Err(TilerError::BadRequest(
                "expected tile path {z}/{x}/{y}[@{scale}x][.{png|webp|jpg|npy|tif}]".into(),
            )),
            if_none_match,
        );
    };
    let geo_opts = TileGeoOpts::from_pq(pq);
    let cache_key = if raw_query.is_empty() {
        path.to_string()
    } else {
        format!("{path}?{raw_query}")
    };
    let engine_owned = Arc::clone(engine);
    let dataset_name_owned = dataset_name.map(str::to_string);
    let pre_resolved_owned = pre_resolved.map(Arc::clone);
    let tms_owned = tms.to_string();
    let ext_owned = ext_opt.map(str::to_string);
    let pq_owned = pq.clone();
    let cached = engine
        .tile_cache
        .get_or_render(cache_key, || {
            Box::pin(async move {
                // Re-resolve by name inside `get_or_render` (after `EpochGate` has captured
                // the flight epoch) so a request paused between pre-dispatch resolution and
                // cache admission cannot publish pixels from a superseded local COG reader.
                let dataset = match (&dataset_name_owned, pre_resolved_owned) {
                    (Some(name), _) => engine_owned
                        .dataset(name)
                        .ok_or_else(|| TilerError::NotFound(format!("unknown dataset '{name}'")))?,
                    (None, Some(ds)) => ds,
                    (None, None) => {
                        return Err(TilerError::NotFound("unknown dataset".into()));
                    }
                };
                let tms_def = cogzilla_tiler::lookup_tms(&tms_owned).ok_or_else(|| {
                    TilerError::NotFound(format!("unknown TileMatrixSet '{tms_owned}'"))
                })?;
                let tile_size = scale_opt.map_or(pq_owned.tile_size, |sc| sc.saturating_mul(256));
                let TileGridPlan {
                    geobox, buffer_px, ..
                } = build_tile_geobox(tms_def, &tms_owned, z, x, y, tile_size, pq_owned.buffer)?;
                let info = dataset.try_info()?;
                let auto_fmt = ext_owned.is_none() && pq_owned.format_param.is_none();
                let (plan, _) = build_dataset_plan(
                    &pq_owned,
                    &info,
                    ext_owned.as_deref(),
                    auto_fmt,
                    buffer_px,
                )?;
                let out = dataset.render(&geobox, &plan).await?;
                Ok((out.bytes, out.content_type, None))
            })
        })
        .await;
    let mut resp = to_http_response_cached(engine, cached, if_none_match);
    attach_tile_geo_headers_opts(&mut resp, tms, z, x, y, scale_opt, geo_opts);
    resp
}

pub(super) async fn handle(
    ctx: RequestCtx<'_>,
    method: Method,
    sub: &[&str],
    pq: ParsedQuery,
) -> Resp {
    let RequestCtx {
        engine,
        path,
        raw_query,
        host,
        if_none_match,
        ..
    } = ctx;
    if method != Method::GET {
        return method_not_allowed_resp("GET, HEAD");
    }
    if sub.is_empty() || sub == [""] {
        let origin = crate::api::normalize_http_origin(host);
        let items: Vec<serde_json::Value> = engine
            .custom_dataset_names()
            .into_iter()
            .map(|id| {
                serde_json::json!({
                    "id": id,
                    "links": [
                        {
                            "href": format!("{origin}/datasets/{id}/info"),
                            "rel": "item",
                            "type": "application/json",
                            "title": format!("Metadata for dataset {id}"),
                        },
                        {
                            "href": format!("{origin}/datasets/{id}/tilejson.json"),
                            "rel": "data",
                            "type": "application/json",
                            "title": format!("TileJSON for dataset {id}"),
                        },
                    ],
                })
            })
            .collect();
        let body = serde_json::json!({ "datasets": items }).to_string();
        return to_http_response(
            engine,
            Ok((Bytes::from(body), "application/json")),
            if_none_match,
        );
    }
    let Some((&name, rest)) = sub.split_first() else {
        return error_to_http_response(&TilerError::NotFound(ctx.path.to_string()));
    };
    let Some(dataset) = engine.dataset(name) else {
        return error_to_http_response(&TilerError::NotFound(format!("unknown dataset '{name}'")));
    };
    // `engine.dataset` may have detected a replaced local COG and advanced the store epoch;
    // flush stale tiles before any encoded-cache lookup or conditional 304.
    engine.sync_tile_cache_epoch();

    if let ["tiles", tms, zs, xs, ys] = rest {
        return handle_dataset_tile_cached_inner(
            engine,
            Some(name),
            None,
            tms,
            parse_tile_path(zs, xs, ys),
            &pq,
            path,
            raw_query,
            if_none_match,
        )
        .await;
    }
    if let ["tiles", zs, xs, ys] = rest {
        return handle_dataset_tile_cached_inner(
            engine,
            Some(name),
            None,
            "WebMercatorQuad",
            parse_tile_path(zs, xs, ys),
            &pq,
            path,
            raw_query,
            if_none_match,
        )
        .await;
    }

    let res: Result<(Bytes, &'static str), TilerError> = match rest {
        ["info"] => match dataset.try_info() {
            Ok(info) => Ok((
                Bytes::from(dataset_info_json(name, &info).to_string()),
                "application/json",
            )),
            Err(e) => Err(e),
        },
        ["bounds"] => dataset.try_info().and_then(|info| {
            let bounds = match pq.bounds_crs {
                Some((ref dst, epsg)) => {
                    let native = info
                        .crs
                        .zip(info.native_affine)
                        .and_then(|(c, a)| GeoBox::new(c, a, info.width, info.height).ok());
                    let native = native.as_ref().map(|g| (&g.crs, None, g.bounds()));
                    project_bounds_to_crs(info.bounds_wgs84, native, dst, epsg)?
                }
                None => info.bounds_wgs84,
            };
            let doc = crate::http::geo::bounds_document(bounds, pq.bounds_crs.as_ref());
            Ok((Bytes::from(doc.to_string()), "application/json"))
        }),
        [_, "tilejson.json"] | ["tilejson.json"] => {
            let tms = if rest.len() == 2 {
                rest[0]
            } else {
                "WebMercatorQuad"
            };
            match dataset.try_info() {
                Ok(info) => {
                    let origin = crate::api::normalize_http_origin(host);
                    let qs = if raw_query.is_empty() {
                        String::new()
                    } else {
                        format!("?{raw_query}")
                    };
                    let tile_url =
                        format!("{origin}/datasets/{name}/tiles/{tms}/{{z}}/{{x}}/{{y}}{qs}");
                    let mut json = build_tilejson_3(TileJsonSpec {
                        name: Some(name),
                        version: "1.0.0",
                        tiles: vec![tile_url],
                        minzoom: i64::from(info.minzoom),
                        maxzoom: i64::from(info.maxzoom),
                        bounds: info.bounds_wgs84,
                        center: None,
                        extras: vec![(
                            "data_type",
                            serde_json::json!(info.sample_type.numpy_name()),
                        )],
                    });
                    let family = format!("datasets/{name}");
                    apply_tilejson_overrides(&mut json, &pq, host, &family, tms, raw_query);
                    Ok((Bytes::from(json.to_string()), "application/json"))
                }
                Err(e) => Err(e),
            }
        }
        [p] if *p == "preview" || p.starts_with("preview.") => {
            async {
                let info = dataset.try_info()?;
                let ext_opt = p.strip_prefix("preview.");
                let auto_fmt = ext_opt.is_none() && pq.format_param.is_none();
                let (plan, _) = build_dataset_plan(&pq, &info, ext_opt, auto_fmt, 0)?;
                let out = match (pq.width, pq.height) {
                    (Some(w), Some(h)) => {
                        let geobox = GeoBox::from_bbox(
                            info.bounds_wgs84,
                            cogzilla_tiler::CrsModel::WGS84,
                            w.max(1),
                            h.max(1),
                        )?;
                        dataset.render(&geobox, &plan).await?
                    }
                    _ => {
                        let target = Target::Preview {
                            max_size: pq.image_max_size(),
                        };
                        dataset.render_target(&target, &plan).await?
                    }
                };
                Ok((out.bytes, out.content_type))
            }
            .await
        }
        ["preview", dims_ext] => {
            async {
                let (w, h, ext_opt) =
                    parse_wxh_ext(dims_ext).map_err(|e| TilerError::BadRequest(e.to_string()))?;
                let info = dataset.try_info()?;
                let auto_fmt = ext_opt.is_none() && pq.format_param.is_none();
                let (plan, _) = build_dataset_plan(&pq, &info, ext_opt, auto_fmt, 0)?;
                let geobox =
                    GeoBox::from_bbox(info.bounds_wgs84, cogzilla_tiler::CrsModel::WGS84, w, h)?;
                let out = dataset.render(&geobox, &plan).await?;
                Ok((out.bytes, out.content_type))
            }
            .await
        }
        ["bbox", bbox_str, dims_ext] => {
            async {
                let (w, h, ext_opt) =
                    parse_wxh_ext(dims_ext).map_err(|e| TilerError::BadRequest(e.to_string()))?;
                render_dataset_bbox(&dataset, &pq, bbox_str, Some((w, h)), ext_opt).await
            }
            .await
        }
        ["bbox", bbox_ext] => {
            async { render_dataset_bbox(&dataset, &pq, bbox_ext, None, None).await }.await
        }
        ["point", coord] => {
            async {
                let (x, y) = parse_point_coord(coord).ok_or_else(|| {
                    TilerError::BadRequest(format!("invalid point coordinate '{coord}'"))
                })?;
                let (lon, lat) = coord_to_lonlat(x, y, pq.coord_crs.as_ref())?;
                let opts = PointOpts {
                    unscale: pq.unscale,
                    nodata_override: pq.nodata,
                    ortho: pq.ortho_options(),
                };
                let res = dataset.point(lon, lat, &opts).await?;
                let body = serde_json::to_string(&res).map_err(|e| {
                    TilerError::Internal(format!("point JSON serialization failed: {e}"))
                })?;
                Ok((Bytes::from(body), "application/json"))
            }
            .await
        }
        ["statistics"] => {
            async {
                let stats_opts = build_stats_options(&pq, false)?;
                let opts = cogzilla_tiler::DatasetStatsOpts {
                    stats: stats_opts,
                    max_size: pq.max_size.to_raw(),
                    unscale: pq.unscale,
                    nodata_override: pq.nodata,
                    ortho: pq.ortho_options(),
                };
                let stats = dataset.statistics(&opts).await?;
                Ok((Bytes::from(stats.to_json().to_string()), "application/json"))
            }
            .await
        }
        _ => Err(TilerError::NotFound(ctx.path.to_string())),
    };

    to_http_response(engine, res, if_none_match)
}

async fn render_dataset_bbox(
    dataset: &cogzilla_tiler::DynDatasetReader,
    pq: &ParsedQuery,
    bbox_seg: &str,
    path_dims: Option<(u32, u32)>,
    ext_override: Option<&str>,
) -> Result<(Bytes, &'static str), TilerError> {
    let (raw_bbox, seg_ext) = parse_bbox4(bbox_seg)
        .ok_or_else(|| TilerError::BadRequest(format!("invalid bbox '{bbox_seg}'")))?;
    let ext_opt = ext_override.or(seg_ext);
    let in_crs = pq
        .bbox_crs
        .as_ref()
        .map(|(c, _)| c)
        .or(pq.coord_crs.as_ref());
    let wgs_bbox = resolve_input_bbox(raw_bbox, in_crs)?;
    let (dst_crs, dst_bbox) = match pq.dst_crs.as_ref() {
        Some((crs, _)) => {
            let projected = cogzilla_tiler::geo::reproject_wgs84_bounds(wgs_bbox, crs)?;
            (crs.clone(), projected)
        }
        None => (cogzilla_tiler::CrsModel::WGS84, wgs_bbox),
    };
    let (w, h) = match path_dims {
        Some((w, h)) => (w, h),
        None => {
            let max_dim = effective_bbox_max_size(pq);
            let default_dim = max_dim.min(512);
            resolve_query_dims(default_dim, default_dim, pq.width, pq.height)
        }
    };
    let info = dataset.try_info()?;
    let auto_fmt = ext_opt.is_none() && pq.format_param.is_none();
    let (mut plan, _) = build_dataset_plan(pq, &info, ext_opt, auto_fmt, 0)?;
    if matches!(plan.format, TilerOutputFormat::Auto)
        && pq.format_param.is_none()
        && ext_opt.is_none()
    {
        plan.format = TilerOutputFormat::Raster(OutputFormat::Png);
    }
    let geobox = GeoBox::from_bbox(dst_bbox, dst_crs, w, h)?;
    let out = dataset.render(&geobox, &plan).await?;
    Ok((out.bytes, out.content_type))
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_raster::SampleType;
    use cogzilla_tiler::{
        DatasetInfo, DatasetReader, DatasetStatistics, DatasetStatsOpts, EncodedOutput,
        PointResult, RasterBuffer, ReadOpts,
    };
    use http_body_util::BodyExt;

    struct ExactU64PointDataset;

    impl DatasetReader for ExactU64PointDataset {
        fn info(&self) -> DatasetInfo {
            DatasetInfo {
                bounds_wgs84: [0.0, 0.0, 1.0, 1.0],
                minzoom: 0,
                maxzoom: 12,
                width: 1,
                height: 1,
                band_count: 1,
                sample_type: SampleType::Uint64,
                nodata: None,
                band_descriptions: vec!["b1".into()],
                crs: None,
                native_affine: None,
            }
        }

        fn try_info(&self) -> Result<DatasetInfo, TilerError> {
            Ok(self.info())
        }

        fn working_mem(&self) -> Option<&Arc<cogzilla_tiler::WorkingMemoryBudget>> {
            None
        }

        async fn read(
            &self,
            _geobox: &GeoBox,
            _opts: &ReadOpts,
        ) -> Result<RasterBuffer, TilerError> {
            Err(TilerError::NotImplemented("mock".into()))
        }

        async fn render(
            &self,
            _geobox: &GeoBox,
            _plan: &RenderPlan,
        ) -> Result<EncodedOutput, TilerError> {
            Err(TilerError::NotImplemented("mock".into()))
        }

        async fn point(
            &self,
            lon: f64,
            lat: f64,
            _opts: &PointOpts,
        ) -> Result<PointResult, TilerError> {
            const EXACT_U64: u64 = 9_007_199_254_740_993;
            Ok(PointResult {
                coordinates: [lon, lat],
                values: vec![Some(EXACT_U64 as f64)],
                exact_values: vec![Some(serde_json::Number::from(EXACT_U64))],
                band_names: vec!["b1".into()],
            })
        }

        async fn statistics(
            &self,
            _opts: &DatasetStatsOpts,
        ) -> Result<DatasetStatistics, TilerError> {
            Err(TilerError::NotImplemented("mock".into()))
        }
    }

    #[tokio::test]
    async fn registered_dataset_point_preserves_exact_u64_3353() {
        let engine = Arc::new(crate::engine::TileEngine::new(1024 * 1024));
        engine.register_dataset("u64ds", ExactU64PointDataset);
        let pq = super::super::query::parse_query(None);
        let resp = handle(
            RequestCtx {
                engine: &engine,
                path: "/datasets/u64ds/point/0.5,0.5",
                raw_query: "",
                #[cfg(feature = "pgstac")]
                query_pairs: &[],
                host: "localhost",
                forwarded_prefix: "",
                if_none_match: None,
            },
            Method::GET,
            &["u64ds", "point", "0.5,0.5"],
            pq,
        )
        .await;
        assert_eq!(resp.status(), 200);
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let text = std::str::from_utf8(&bytes).expect("utf8 json");
        assert!(
            text.contains("9007199254740993"),
            "registered /datasets/{{name}}/point must preserve exact u64 token, got: {text}"
        );
    }
}
