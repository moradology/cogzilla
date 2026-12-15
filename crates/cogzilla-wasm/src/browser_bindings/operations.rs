use super::*;

fn invalid(e: impl std::fmt::Display) -> JsValue {
    to_js_error(WasmError::bad_request(e.to_string()))
}

#[cfg(feature = "zarr")]
pub(super) async fn zarr_op(
    eng: Rc<WasmEngine>,
    url: String,
    op: ZarrOp,
) -> Result<JsValue, JsValue> {
    match op {
        ZarrOp::Open(variable, json, reload) => {
            let sel: Vec<String> = if json.trim().is_empty() {
                vec![]
            } else {
                serde_json::from_str(&json)
                    .map_err(|e| invalid(format!("invalid sel_json: {e}")))?
            };
            serialize_to_js(
                &eng.open_zarr_with_reload(&url, &variable, &sel, reload)
                    .await
                    .map_err(to_js_error)?,
            )
        }
        ZarrOp::Tile {
            z,
            x,
            y,
            options,
            rgba,
            as_view,
        } => {
            let z = tile_zoom(z).map_err(to_js_error)?;
            let bytes = match options {
                ZarrOptions::Handle(h) if rgba => {
                    eng.render_zarr_tile_rgba_with_handle(&url, z, x, y, h)
                        .await
                }
                ZarrOptions::Handle(h) => eng.render_zarr_tile_with_handle(&url, z, x, y, h).await,
                ZarrOptions::Json(json) => {
                    let opts = if json.trim().is_empty() {
                        Default::default()
                    } else {
                        serde_json::from_str(&json)
                            .map_err(|e| invalid(format!("invalid options_json: {e}")))?
                    };
                    if rgba {
                        eng.render_zarr_tile_rgba(&url, z, x, y, &opts).await
                    } else {
                        eng.render_zarr_tile(&url, z, x, y, &opts).await
                    }
                }
            }
            .map_err(to_js_error)?;
            if as_view {
                let view = if rgba {
                    WasmTileView::new_rgba(bytes)
                } else {
                    WasmTileView::new_png(bytes)
                };
                Ok(JsValue::from(view))
            } else {
                Ok(js_sys::Uint8Array::from(bytes.as_ref()).into())
            }
        }
        ZarrOp::Batch {
            parsed_inputs,
            handle,
        } => {
            let (coords, format) = parsed_inputs.map_err(to_js_error)?;
            let batch = eng
                .render_zarr_tiles_batch_with_handle(&url, &coords, handle, format)
                .await
                .map_err(to_js_error)?;
            Ok(JsValue::from(batch))
        }
    }
}

#[cfg(feature = "export-cog")]
pub(super) async fn export_op(
    eng: Rc<WasmEngine>,
    op: ExportOp,
) -> Result<js_sys::Uint8Array, JsValue> {
    let bytes = match op {
        ExportOp::Crop(url, json, progress) => {
            let req: CogExportRequest = if json.trim().is_empty() {
                Default::default()
            } else {
                serde_json::from_str(&json)
                    .map_err(|e| invalid(format!("invalid request_json: {e}")))?
            };
            eng.export_cog_with_progress(&url, &req, |stage, frac| {
                if let Some(cb) = &progress {
                    let _ = cb.call2(&JsValue::NULL, &stage.into(), &f64::from(frac).into());
                }
            })
            .await
        }
        #[cfg(feature = "wasm-split")]
        ExportOp::Encode(data, mask, json) => {
            let spec: EncodeCogSpec = serde_json::from_str(&json)
                .map_err(|e| invalid(format!("invalid spec_json: {e}")))?;
            encode_cog_buffer(&data, mask.as_deref(), &spec)
        }
    }
    .map_err(to_js_error)?;
    Ok(js_sys::Uint8Array::from(bytes.as_ref()))
}

#[cfg(feature = "zonal")]
pub(super) async fn zonal_op(
    eng: Rc<WasmEngine>,
    url: String,
    geojson: String,
    options_json: String,
) -> Result<JsValue, JsValue> {
    use cogzilla_tiler::CogReader;
    use cogzilla_tiler::polygon_stats::{PolygonMask, compute_dataset_polygon_stats};
    #[derive(serde::Deserialize, Default)]
    #[serde(deny_unknown_fields)]
    struct Options {
        max_size: Option<u32>,
    }
    let opts: Options = if options_json.trim().is_empty() {
        Default::default()
    } else {
        serde_json::from_str(&options_json).map_err(invalid)?
    };
    let (mask, bbox) = PolygonMask::from_geojson(&serde_json::from_str(&geojson).map_err(invalid)?)
        .map_err(invalid)?;
    let reader = CogReader::open(eng.ctx.clone(), &eng.resolve_uri(&url))
        .await
        .map_err(|e| to_js_error(e.into()))?;
    let stats = compute_dataset_polygon_stats(
        &reader,
        &mask,
        bbox,
        opts.max_size.unwrap_or(256),
        &Default::default(),
        &Default::default(),
    )
    .await
    .map_err(|e| to_js_error(e.into()))?;
    serialize_to_js(&stats)
}

#[cfg(feature = "parquet")]
pub(super) async fn parquet_op(
    eng: Rc<WasmEngine>,
    url: String,
    bbox_json: String,
    limit: Option<u32>,
) -> Result<JsValue, JsValue> {
    use cogzilla_tiler::GeoparquetCatalog;
    let bbox: [f64; 4] = serde_json::from_str(&bbox_json).map_err(invalid)?;
    if bbox[0] > bbox[2]
        || bbox[1] > bbox[3]
        || bbox[0] < -180.
        || bbox[2] > 180.
        || bbox[1] < -90.
        || bbox[3] > 90.
    {
        return Err(invalid("expected WGS84 bbox [west, south, east, north]"));
    }
    let catalog = GeoparquetCatalog::open(
        std::sync::Arc::new(eng.ctx.store.clone()),
        eng.resolve_uri(&url),
        Default::default(),
    )
    .await
    .map_err(invalid)?;
    let mut hrefs = catalog.query_wgs84(bbox, None).await.map_err(invalid)?;
    if let Some(limit) = limit {
        hrefs.truncate(limit as usize);
    }
    serialize_to_js(&hrefs)
}

#[cfg(feature = "vector")]
pub(super) async fn vector_op(
    eng: Rc<WasmEngine>,
    url: String,
    op: VectorOp,
    options_json: String,
) -> Result<js_sys::Uint8Array, JsValue> {
    let bytes = match op {
        VectorOp::Terrain { z, x, y } => {
            let opts = if options_json.trim().is_empty() {
                Default::default()
            } else {
                serde_json::from_str(&options_json).map_err(invalid)?
            };
            eng.render_terrain_tile(&url, z, x, y, &opts)
                .await
                .map_err(to_js_error)?
                .unwrap_or_default()
        }
        VectorOp::Viewshed => {
            let opts = serde_json::from_str(&options_json).map_err(invalid)?;
            eng.compute_viewshed_cog(&url, &opts)
                .await
                .map_err(to_js_error)?
        }
    };
    Ok(js_sys::Uint8Array::from(bytes.as_ref()))
}
