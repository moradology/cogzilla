//! Thin HTTP handlers for `/zarr/statistics` (GET/POST), `/zarr/points`, `/zarr/profile`,
//! and `/zarr/feature` (POST), backed by [`ZarrReader`](cogzilla_tiler::ZarrReader) (`DatasetReader`).

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_tiler::deps::proj::CrsModel;
use cogzilla_tiler::DatasetReader;
use cogzilla_tiler::zarr::{
    ZarrBandSelection, compile_zarr_pointwise_expressions, resolve_zarr_feature_bounds,
    resolve_zarr_profile_target, wrap_feature_statistics,
};
use cogzilla_tiler::deps::zarr::ZarrError;
use http_body_util::Full;
use hyper::header::{ACCESS_CONTROL_ALLOW_ORIGIN, CONTENT_TYPE, HeaderValue};
use hyper::{Method, Response, StatusCode};
use serde_json::Value;

use crate::engine::{EngineError, TileEngine};
use crate::stats::PolygonMask;

use super::query::{
    ZarrQuery, open_zarr_reader, parse_output_format, resolve_zarr_band_selections,
    zarr_render_spec_from_query,
};
use super::render::{ZarrRenderGrid, render_zarr_via_reader, resolve_zarr_auto_rescale};
use crate::http::responses::json_ok;
use super::ServerZarrReader;

fn parse_coord_crs_opt(code: Option<u16>) -> Result<Option<CrsModel>, ZarrError> {
    code.map(|c| {
        CrsModel::from_epsg(c).map_err(|e| ZarrError::UnsupportedCrs {
            crs: format!("EPSG:{c}"),
            detail: e.to_string(),
        })
    })
    .transpose()
}

#[derive(Clone)]
struct ZarrMaskRunner {
    reader: Arc<ServerZarrReader>,
    q: ZarrQuery,
    bands: Arc<Vec<(String, ZarrBandSelection)>>,
}

impl ZarrMaskRunner {
    async fn run(self, mask: Arc<PolygonMask>) -> Result<Value, EngineError> {
        let opts = self
            .q
            .stats_opts
            .as_ref()
            .map_err(|d| ZarrError::InvalidSelection { detail: d.to_string() })?;
        Ok(self
            .reader
            .mask_statistics_bands_json(
                &mask,
                self.q.area_weighted,
                self.q.common.unscale,
                self.q.common.nodata,
                opts,
                true,
                &self.bands,
                self.q.common.expr_raw.as_deref(),
            )
            .await?)
    }
}

pub(super) async fn handle_statistics(
    engine: &Arc<TileEngine>,
    method: &Method,
    q: &ZarrQuery,
    accept_hdr: Option<&str>,
    body_bytes: Bytes,
) -> Result<super::super::Resp, EngineError> {
    if let Some(ref alg) = q.common.algorithm {
        return Err(EngineError::BadRequest(format!(
            "algorithm '{alg}' is not supported on /zarr/statistics"
        )));
    }
    if let Some(raw_expr) = q.common.expr_raw.as_deref() {
        let _ = compile_zarr_pointwise_expressions(raw_expr, usize::MAX)?;
    }
    let ndjson = super::super::statistics::wants_ndjson(accept_hdr, q.common.format_param.as_deref());
    super::super::statistics::reject_zones_url_with_body(q.common.zones_url.as_deref(), &body_bytes)?;

    let reader = open_zarr_reader(engine, q, true, true).await?;
    let bands = Arc::new(resolve_zarr_band_selections(&reader, q)?);
    if let Some(raw_expr) = q.common.expr_raw.as_deref() {
        let _ = compile_zarr_pointwise_expressions(raw_expr, bands.len())?;
    }
    let opts = q.stats_opts.as_ref().map_err(|d| EngineError::BadRequest(d.to_string()))?;

    if q.common.zones_url.is_none() && (*method == Method::GET || body_bytes.is_empty()) {
        let body = reader
            .whole_statistics_bands_json(
                q.common.unscale,
                q.common.nodata,
                opts,
                &bands,
                q.common.expr_raw.as_deref(),
            )
            .await?;
        return Ok(crate::http::request_helpers::plain_resp(StatusCode::OK, Bytes::from(body.to_string()), "application/json"));
    }

    let coord_crs_model = parse_coord_crs_opt(q.coord_crs)?;

    if let Some(zones_url) = q.common.zones_url.as_deref() {
        let ds_bounds = reader.info().bounds_wgs84;
        let runner = ZarrMaskRunner {
            reader: Arc::clone(&reader),
            q: q.clone(),
            bands: Arc::clone(&bands),
        };
        return super::super::statistics::execute_zones_statistics(
            engine,
            &super::super::statistics::ZonesStatsRequest {
                zones_url,
                id_field: q.common.id_field.as_deref(),
                columns: q.common.columns.as_deref(),
                return_geometry: q.common.return_geometry,
                explicit_coord_crs: coord_crs_model.as_ref(),
                dataset_wgs84_bounds: Some(ds_bounds),
                bbox_param: q.common.bbox_param,
                bbox_crs: q.common.bbox_crs.as_ref().map(|(c, _)| c),
                ndjson,
            },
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
            reader: Arc::clone(&reader),
            q: q.clone(),
            bands: Arc::clone(&bands),
        };
        crate::http::request_helpers::run_feature_collection_stats(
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

    let (mask, _) = crate::http::request_helpers::parse_feature_mask_or_null(&geojson, coord_crs_model.as_ref())?;
    let stats = reader
        .mask_statistics_bands_json(
            &mask,
            q.area_weighted,
            q.common.unscale,
            q.common.nodata,
            opts,
            true,
            &bands,
            q.common.expr_raw.as_deref(),
        )
        .await?;
    Ok(super::super::statistics::format_statistics_response(
        wrap_feature_statistics(geojson, stats), q.common.return_geometry, ndjson, None,
    ))
}

pub(super) async fn handle_post_points(
    engine: &Arc<TileEngine>,
    q: &ZarrQuery,
    body: Bytes,
) -> Result<super::super::Resp, EngineError> {
    if let Some(ref alg) = q.common.algorithm {
        return Err(EngineError::BadRequest(format!(
            "algorithm '{alg}' is not supported on POST /zarr/points"
        )));
    }
    let reader = open_zarr_reader(engine, q, true, true).await?;
    if matches!(reader.selection, ZarrBandSelection::Temporal(_)) {
        return Err(ZarrError::InvalidSelection {
            detail: "temporal reducers are not supported on POST /zarr/points".into(),
        }
        .into());
    }
    let selections = resolve_zarr_band_selections(&reader, q)?;
    let bands: Vec<(String, Option<u64>)> = selections
        .into_iter()
        .map(|(label, sel)| (label, sel.single_band_idx()))
        .collect();
    let coord_crs_model = parse_coord_crs_opt(q.coord_crs)?;
    let doc = super::super::analytics::handle_zarr_points_from_parts(
        &super::super::analytics::ZarrSampleSource {
            store: &reader.asset.store,
            array_prefix: &reader.asset.store_prefix,
            meta: &reader.asset.meta,
            x_axis: reader.asset.dims.x_axis,
            y_axis: reader.asset.dims.y_axis,
            geo: &reader.asset.geo,
            bands: &bands,
        },
        coord_crs_model.as_ref(), q.zp.resample, q.common.unscale, q.common.nodata,
        q.common.expr_raw.as_deref(), &body,
    )
    .await?;
    Ok(json_ok(&doc, "application/json"))
}

pub(super) async fn handle_post_profile(
    engine: &Arc<TileEngine>,
    q: &ZarrQuery,
    raw_query: &str,
    body: Bytes,
) -> Result<super::super::Resp, EngineError> {
    if let Some(ref alg) = q.common.algorithm {
        return Err(EngineError::BadRequest(format!(
            "algorithm '{alg}' is not supported on POST /zarr/profile"
        )));
    }
    let reader = open_zarr_reader(engine, q, true, true).await?;
    let band_idx = match &reader.selection {
        sel @ ZarrBandSelection::Single(_) => sel.single_band_idx(),
        ZarrBandSelection::Temporal(_) => {
            return Err(ZarrError::InvalidSelection {
                detail: "temporal reducers are not supported on POST /zarr/profile".into(),
            }
            .into());
        }
    };
    let selections = resolve_zarr_band_selections(&reader, q)?;
    let sel_var = reader.asset.selected_variable();
    let coord_crs_model = parse_coord_crs_opt(q.coord_crs)?;
    let params = crate::api::parsing::parse_profile_params(
        raw_query,
        q.zp.resample,
        q.resample_explicit(),
    )?;
    let (prof, resample, ds_m) = super::super::analytics::prepare_zarr_profile(
        params,
        coord_crs_model.as_ref(),
        &reader.asset.geo,
        reader.asset.meta.shape[reader.asset.dims.x_axis].min(u32::MAX as u64) as u32,
        reader.asset.meta.shape[reader.asset.dims.y_axis].min(u32::MAX as u64) as u32,
        &body,
    )?;
    let target = resolve_zarr_profile_target(
        &engine.tiler.zarr_caches, q.url(), &reader.asset.validator, &reader.asset.store,
        &reader.hierarchy, q.zp.group.as_deref(), &sel_var, Arc::clone(&reader.asset.geo),
        band_idx, &q.zp.sel, q.zp.bidx, q.zp.decode_times, q.zp.temporal_op.as_deref(),
        q.zp.trend_unit.as_deref(), q.zp.threshold_explicit, ds_m,
    )
    .await;
    let bands: Vec<(String, Option<u64>)> = if selections.len() == 1 {
        vec![(selections[0].0.clone(), target.band_idx)]
    } else {
        selections
            .into_iter()
            .map(|(label, sel)| (label, sel.single_band_idx()))
            .collect()
    };
    let doc = super::super::analytics::finish_zarr_profile(
        &super::super::analytics::ZarrSampleSource {
            store: &reader.asset.store,
            array_prefix: &target.store_prefix,
            meta: target.meta,
            x_axis: target.x_axis,
            y_axis: target.y_axis,
            geo: &target.geo,
            bands: &bands,
        },
        &prof, resample, q.common.unscale, q.common.nodata,
        q.common.expr_raw.as_deref(),
    )
    .await?;
    Ok(json_ok(&doc, "application/json"))
}

pub(super) async fn handle_post_feature(
    engine: &Arc<TileEngine>,
    q: &ZarrQuery,
    dims: Option<(u32, u32)>,
    ext: Option<&str>,
    body: Bytes,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    q.validate_single_band_bidx()?;
    let geojson: Value = serde_json::from_slice(&body)?;
    let coord_crs_model = parse_coord_crs_opt(q.coord_crs)?;
    let (mask, wgs_bbox) = PolygonMask::from_geojson_in_crs(&geojson, coord_crs_model.as_ref())
        .map_err(|e| super::render::tiler_err_to_zarr_err(e.into()))?;
    let _spec = zarr_render_spec_from_query(q)?;
    let (fmt, content_type) = parse_output_format(ext, q)?;
    let reader = open_zarr_reader(engine, q, true, false).await?;
    let (q_res, _) = resolve_zarr_auto_rescale(engine, &reader, q).await?;
    let (out_w, out_h) = dims.unwrap_or((256, 256));
    let (dst_crs, dst_epsg, dst_bounds) =
        resolve_zarr_feature_bounds(&mask, wgs_bbox, q_res.coord_crs, q_res.dst_crs)?;
    let encoded = render_zarr_via_reader(
        &reader,
        &ZarrRenderGrid { dst_crs: &dst_crs, dst_bounds, dst_epsg, out_w, out_h },
        q_res.shape_mask.then_some(&mask),
        &q_res, fmt, content_type,
    )
    .await?;
    let mut resp = Response::new(Full::new(encoded));
    resp.headers_mut().insert(CONTENT_TYPE, HeaderValue::from_static(content_type));
    resp.headers_mut().insert(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"));
    crate::http::responses::attach_geo_headers(&mut resp, dst_bounds, Some(dst_epsg), false);
    Ok(resp)
}

#[cfg(test)]
mod tests {
    use super::*;
    use http_body_util::BodyExt;
    use serde_json::json;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct TempDirGuard(PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn make_temp_dir(tag: &str) -> TempDirGuard {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "cogzilla_zarr_stats_test_{}_{}_{}",
            std::process::id(),
            tag,
            id
        ));
        std::fs::create_dir_all(&dir).unwrap();
        TempDirGuard(dir)
    }

    /// Write a minimal 4×4 geographic (EPSG:4326) Zarr v3 store covering lon [0, 4], lat [0, 4].
    fn write_geo_zarr_v3(dir: &std::path::Path, vals: &[f32; 16]) -> String {
        std::fs::create_dir_all(dir.join("x/c")).unwrap();
        std::fs::create_dir_all(dir.join("y/c")).unwrap();
        std::fs::create_dir_all(dir.join("band/c/0")).unwrap();
        let xs: [f64; 4] = [0.5, 1.5, 2.5, 3.5];
        let ys: [f64; 4] = [3.5, 2.5, 1.5, 0.5];
        let root = json!({
            "zarr_format": 3,
            "node_type": "group",
            "attributes": {"crs": "EPSG:4326"},
            "consolidated_metadata": {
                "kind": "inline",
                "metadata": {
                    "x": {
                        "zarr_format": 3, "node_type": "array", "shape": [4],
                        "data_type": "float64",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4]}},
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                        "fill_value": "NaN",
                        "dimension_names": ["x"],
                        "attributes": {}
                    },
                    "y": {
                        "zarr_format": 3, "node_type": "array", "shape": [4],
                        "data_type": "float64",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4]}},
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                        "fill_value": "NaN",
                        "dimension_names": ["y"],
                        "attributes": {}
                    },
                    "band": {
                        "zarr_format": 3, "node_type": "array", "shape": [4, 4],
                        "data_type": "float32",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4, 4]}},
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                        "fill_value": "NaN",
                        "dimension_names": ["y", "x"],
                        "attributes": {}
                    }
                }
            }
        });
        std::fs::write(dir.join("zarr.json"), serde_json::to_vec(&root).unwrap()).unwrap();
        std::fs::write(
            dir.join("x/c/0"),
            xs.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
        )
        .unwrap();
        std::fs::write(
            dir.join("y/c/0"),
            ys.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
        )
        .unwrap();
        std::fs::write(
            dir.join("band/c/0/0"),
            vals.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
        )
        .unwrap();
        dir.to_string_lossy().to_string()
    }

    /// Write a minimal 2×4×4 (time, y, x) geographic Zarr v3 store for temporal_op rejection tests.
    fn write_temporal_zarr_v3(dir: &std::path::Path) -> String {
        std::fs::create_dir_all(dir.join("time/c")).unwrap();
        std::fs::create_dir_all(dir.join("x/c")).unwrap();
        std::fs::create_dir_all(dir.join("y/c")).unwrap();
        std::fs::create_dir_all(dir.join("band/c/0/0")).unwrap();
        let times: [i64; 2] = [0, 1];
        let xs: [f64; 4] = [0.5, 1.5, 2.5, 3.5];
        let ys: [f64; 4] = [3.5, 2.5, 1.5, 0.5];
        let vals: Vec<f32> = (0..32).map(|i| i as f32).collect();
        let root = json!({
            "zarr_format": 3,
            "node_type": "group",
            "attributes": {"crs": "EPSG:4326"},
            "consolidated_metadata": {
                "kind": "inline",
                "metadata": {
                    "time": {
                        "zarr_format": 3, "node_type": "array", "shape": [2],
                        "data_type": "int64",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2]}},
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                        "fill_value": 0,
                        "dimension_names": ["time"],
                        "attributes": {"units": "days since 2024-01-01"}
                    },
                    "x": {
                        "zarr_format": 3, "node_type": "array", "shape": [4],
                        "data_type": "float64",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4]}},
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                        "fill_value": "NaN",
                        "dimension_names": ["x"],
                        "attributes": {}
                    },
                    "y": {
                        "zarr_format": 3, "node_type": "array", "shape": [4],
                        "data_type": "float64",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4]}},
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                        "fill_value": "NaN",
                        "dimension_names": ["y"],
                        "attributes": {}
                    },
                    "band": {
                        "zarr_format": 3, "node_type": "array", "shape": [2, 4, 4],
                        "data_type": "float32",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 4, 4]}},
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                        "fill_value": "NaN",
                        "dimension_names": ["time", "y", "x"],
                        "attributes": {}
                    }
                }
            }
        });
        std::fs::write(dir.join("zarr.json"), serde_json::to_vec(&root).unwrap()).unwrap();
        std::fs::write(
            dir.join("time/c/0"),
            times.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
        )
        .unwrap();
        std::fs::write(
            dir.join("x/c/0"),
            xs.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
        )
        .unwrap();
        std::fs::write(
            dir.join("y/c/0"),
            ys.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
        )
        .unwrap();
        std::fs::write(
            dir.join("band/c/0/0/0"),
            vals.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
        )
        .unwrap();
        dir.to_string_lossy().to_string()
    }

    fn parse_zarr_q(qs: &str) -> ZarrQuery {
        let parsed = crate::http::query::parse_zarr_request(qs);
        let crate::http::query::FamilyParams::Zarr(zp) = parsed.family else {
            unreachable!()
        };
        ZarrQuery::from_parts(parsed.common, *zp)
    }

    #[test]
    fn parse_coord_crs_opt_handles_none_known_epsgs_and_unsupported() {
        assert!(parse_coord_crs_opt(None).unwrap().is_none());
        assert!(matches!(
            parse_coord_crs_opt(Some(4326)).unwrap(),
            Some(CrsModel::Geographic)
        ));
        assert!(parse_coord_crs_opt(Some(3857)).unwrap().is_some());
        assert!(parse_coord_crs_opt(Some(32610)).unwrap().is_some());

        let err = parse_coord_crs_opt(Some(9999)).unwrap_err();
        assert!(matches!(err, ZarrError::UnsupportedCrs { ref crs, .. } if crs == "EPSG:9999"));
    }

    #[tokio::test]
    async fn handlers_reject_unsupported_algorithms_and_invalid_inputs_early() {
        let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));

        // handle_statistics rejects algorithm=...
        let q_alg = parse_zarr_q("url=file:///nonexistent.zarr&algorithm=hillshade");
        let err = handle_statistics(&engine, &Method::GET, &q_alg, None, Bytes::new())
            .await
            .unwrap_err();
        assert!(matches!(err, EngineError::BadRequest(ref msg) if msg.contains("/zarr/statistics")));

        // handle_statistics rejects invalid expression syntax before opening store.
        let q_expr = parse_zarr_q("url=file:///nonexistent.zarr&expression=b1+");
        assert!(handle_statistics(&engine, &Method::GET, &q_expr, None, Bytes::new()).await.is_err());

        // handle_statistics rejects zones_url combined with a non-empty POST body.
        let q_zones = parse_zarr_q("url=file:///nonexistent.zarr&zones_url=https://example.invalid/z.parquet");
        let err_zones = handle_statistics(
            &engine,
            &Method::POST,
            &q_zones,
            None,
            Bytes::from_static(b"{}"),
        )
        .await
        .unwrap_err();
        assert!(matches!(err_zones, EngineError::BadRequest(_)));

        // handle_post_points rejects algorithm=...
        let err_pts = handle_post_points(&engine, &q_alg, Bytes::new()).await.unwrap_err();
        assert!(matches!(err_pts, EngineError::BadRequest(ref msg) if msg.contains("POST /zarr/points")));

        // handle_post_profile rejects algorithm=...
        let err_prof = handle_post_profile(&engine, &q_alg, "", Bytes::new()).await.unwrap_err();
        assert!(matches!(err_prof, EngineError::BadRequest(ref msg) if msg.contains("POST /zarr/profile")));

        // handle_post_feature rejects multiple bidx, invalid JSON, and unsupported coord_crs.
        let q_multi = parse_zarr_q("url=file:///nonexistent.zarr&bidx=1&bidx=2");
        let err_multi = handle_post_feature(&engine, &q_multi, None, Some("png"), Bytes::from_static(b"{}"))
            .await
            .unwrap_err();
        assert!(matches!(err_multi, ZarrError::InvalidSelection { .. }));

        let q_plain = parse_zarr_q("url=file:///nonexistent.zarr");
        assert!(handle_post_feature(&engine, &q_plain, None, Some("png"), Bytes::from_static(b"not-json")).await.is_err());

        let q_bad_crs = parse_zarr_q("url=file:///nonexistent.zarr&coord_crs=epsg:9999");
        let poly = Bytes::from(
            json!({
                "type": "Polygon",
                "coordinates": [[[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0], [0.0, 0.0]]]
            })
            .to_string(),
        );
        let err_crs = handle_post_feature(&engine, &q_bad_crs, None, Some("png"), poly)
            .await
            .unwrap_err();
        assert!(matches!(err_crs, ZarrError::UnsupportedCrs { .. }));
    }

    #[tokio::test]
    async fn handle_statistics_supports_get_feature_feature_collection_ndjson_and_rejects_bad_json() {
        let tmp = make_temp_dir("stats");
        let vals: [f32; 16] = std::array::from_fn(|i| 1.0 + i as f32);
        let url = write_geo_zarr_v3(&tmp.0, &vals);
        let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
        let q = parse_zarr_q(&format!("url={url}&variable=band"));

        // 1. GET whole-dataset statistics.
        let resp = handle_statistics(&engine, &Method::GET, &q, None, Bytes::new())
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let doc: Value = serde_json::from_slice(&bytes).unwrap();
        let band_stats = doc.as_object().unwrap().values().next().unwrap();
        assert_eq!(band_stats["min"].as_f64().unwrap(), 1.0);
        assert_eq!(band_stats["max"].as_f64().unwrap(), 16.0);
        assert_eq!(band_stats["count"].as_u64().unwrap(), 16);

        // 2. POST invalid JSON returns BadRequest.
        let err_json = handle_statistics(&engine, &Method::POST, &q, None, Bytes::from_static(b"{bad"))
            .await
            .unwrap_err();
        assert!(matches!(err_json, EngineError::BadRequest(ref msg) if msg.contains("invalid GeoJSON")));

        // 3. POST single GeoJSON Feature.
        let feature_body = Bytes::from(
            json!({
                "type": "Feature",
                "properties": {"name": "box"},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0], [0.0, 0.0]]]
                }
            })
            .to_string(),
        );
        let resp_feat = handle_statistics(&engine, &Method::POST, &q, None, feature_body.clone())
            .await
            .unwrap();
        assert_eq!(resp_feat.status(), StatusCode::OK);
        let feat_doc: Value =
            serde_json::from_slice(&resp_feat.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        assert_eq!(feat_doc["type"], "Feature");
        assert!(feat_doc["properties"]["statistics"].is_object());

        // 4. POST FeatureCollection with NDJSON Accept header and return_geometry=false.
        let q_ndjson = parse_zarr_q(&format!("url={url}&variable=band&return_geometry=false"));
        let fc_body = Bytes::from(
            json!({
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "properties": {"id": 1},
                        "geometry": {
                            "type": "Polygon",
                            "coordinates": [[[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0], [0.0, 0.0]]]
                        }
                    },
                    {
                        "type": "Feature",
                        "properties": {"id": 2},
                        "geometry": {
                            "type": "Polygon",
                            "coordinates": [[[2.0, 2.0], [4.0, 2.0], [4.0, 4.0], [2.0, 4.0], [2.0, 2.0]]]
                        }
                    }
                ]
            })
            .to_string(),
        );
        let resp_fc = handle_statistics(
            &engine,
            &Method::POST,
            &q_ndjson,
            Some("application/x-ndjson"),
            fc_body,
        )
        .await
        .unwrap();
        assert_eq!(resp_fc.status(), StatusCode::OK);
        let ndjson_bytes = resp_fc.into_body().collect().await.unwrap().to_bytes();
        let lines: Vec<&str> = std::str::from_utf8(&ndjson_bytes).unwrap().lines().collect();
        assert_eq!(lines.len(), 2);
        for line in lines {
            let item: Value = serde_json::from_str(line).unwrap();
            assert!(item.get("geometry").is_none());
            assert!(item["statistics"].is_object());
        }
    }

    #[tokio::test]
    async fn handle_post_points_profile_and_feature_work_and_reject_temporal_reducers() {
        let tmp = make_temp_dir("points_profile_feature");
        let vals: [f32; 16] = std::array::from_fn(|i| 10.0 + (i as f32) * 2.0);
        let url = write_geo_zarr_v3(&tmp.0, &vals);
        let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
        let q = parse_zarr_q(&format!("url={url}&variable=band"));

        // 1. POST /zarr/points samples pixel centers.
        let pts_body = Bytes::from(
            json!({
                "type": "FeatureCollection",
                "features": [
                    {"type": "Feature", "properties": {}, "geometry": {"type": "Point", "coordinates": [0.5, 3.5]}},
                    {"type": "Feature", "properties": {}, "geometry": {"type": "Point", "coordinates": [3.5, 0.5]}}
                ]
            })
            .to_string(),
        );
        let resp_pts = handle_post_points(&engine, &q, pts_body).await.unwrap();
        assert_eq!(resp_pts.status(), StatusCode::OK);
        let pts_doc: Value =
            serde_json::from_slice(&resp_pts.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        let values = pts_doc["values"].as_array().unwrap();
        assert_eq!(values.len(), 2);
        assert!((values[0][0].as_f64().unwrap() - 10.0).abs() < 1e-4);
        assert!((values[1][0].as_f64().unwrap() - 40.0).abs() < 1e-4);

        // 2. POST /zarr/profile samples along a LineString.
        let line_body = Bytes::from(
            json!({
                "type": "LineString",
                "coordinates": [[0.5, 3.5], [3.5, 3.5]]
            })
            .to_string(),
        );
        let raw_q = format!("url={url}&variable=band&samples=4");
        let resp_prof = handle_post_profile(&engine, &q, &raw_q, line_body).await.unwrap();
        assert_eq!(resp_prof.status(), StatusCode::OK);
        let prof_doc: Value =
            serde_json::from_slice(&resp_prof.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        assert!(prof_doc.is_object());

        // 3. POST /zarr/feature returns PNG with CORS + geo headers.
        let poly_body = Bytes::from(
            json!({
                "type": "Polygon",
                "coordinates": [[[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0], [0.0, 0.0]]]
            })
            .to_string(),
        );
        let q_feat = parse_zarr_q(&format!("url={url}&variable=band&rescale=0,50"));
        let resp_feat = handle_post_feature(&engine, &q_feat, Some((8, 8)), Some("png"), poly_body)
            .await
            .unwrap();
        assert_eq!(resp_feat.status(), StatusCode::OK);
        assert_eq!(resp_feat.headers().get(CONTENT_TYPE).unwrap(), "image/png");
        assert_eq!(resp_feat.headers().get(ACCESS_CONTROL_ALLOW_ORIGIN).unwrap(), "*");
        assert!(resp_feat.headers().contains_key("content-bbox"));
        let png_bytes = resp_feat.into_body().collect().await.unwrap().to_bytes();
        assert!(png_bytes.starts_with(b"\x89PNG"));

        // 4. Temporal reducers are rejected on POST /zarr/points and POST /zarr/profile.
        let tmp_t = make_temp_dir("temporal");
        let t_url = write_temporal_zarr_v3(&tmp_t.0);
        let q_temp = parse_zarr_q(&format!("url={t_url}&variable=band&temporal_op=mean"));
        let err_pts_t = handle_post_points(&engine, &q_temp, Bytes::from_static(b"{}"))
            .await
            .unwrap_err();
        assert!(err_pts_t.to_string().contains("temporal reducers are not supported"));
        let err_prof_t = handle_post_profile(&engine, &q_temp, "", Bytes::from_static(b"{}"))
            .await
            .unwrap_err();
        assert!(err_prof_t.to_string().contains("temporal reducers are not supported"));
    }
}
