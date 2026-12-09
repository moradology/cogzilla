//! Split at future construction so each implementation and its poll function live together.
#[path = "operations.rs"]
mod operations;

use super::*;
use futures_util::future::LocalBoxFuture;
use wasm_split_helpers::{SplitLoaderError, wasm_split};

type Operation<T> = LocalBoxFuture<'static, Result<T, JsValue>>;

async fn run<T>(
    load: impl Future<Output = Result<Operation<T>, SplitLoaderError>>,
) -> Result<T, JsValue> {
    load.await
        .map_err(|error| js_sys::Error::new(&error.to_string()))?
        .await
}

#[cfg(feature = "zarr")]
#[wasm_split(zarr, fallible)]
fn load_zarr(
    eng: Rc<WasmEngine>,
    url: String,
    op: ZarrOp,
) -> Result<Operation<JsValue>, SplitLoaderError> {
    Ok(Box::pin(operations::zarr_op(eng, url, op)))
}

#[cfg(feature = "zarr")]
pub(super) async fn zarr_op(
    eng: Rc<WasmEngine>,
    url: String,
    op: ZarrOp,
) -> Result<JsValue, JsValue> {
    run(load_zarr(eng, url, op)).await
}

#[cfg(feature = "export-cog")]
#[wasm_split(export, fallible)]
fn load_export(
    eng: Rc<WasmEngine>,
    op: ExportOp,
) -> Result<Operation<js_sys::Uint8Array>, SplitLoaderError> {
    Ok(Box::pin(operations::export_op(eng, op)))
}

#[cfg(feature = "export-cog")]
pub(super) async fn export_op(
    eng: Rc<WasmEngine>,
    op: ExportOp,
) -> Result<js_sys::Uint8Array, JsValue> {
    run(load_export(eng, op)).await
}

#[cfg(feature = "zonal")]
#[wasm_split(zonal, fallible)]
fn load_zonal(
    eng: Rc<WasmEngine>,
    url: String,
    geojson: String,
    options_json: String,
) -> Result<Operation<JsValue>, SplitLoaderError> {
    Ok(Box::pin(operations::zonal_op(
        eng,
        url,
        geojson,
        options_json,
    )))
}

#[cfg(feature = "zonal")]
pub(super) async fn zonal_op(
    eng: Rc<WasmEngine>,
    url: String,
    geojson: String,
    options_json: String,
) -> Result<JsValue, JsValue> {
    run(load_zonal(eng, url, geojson, options_json)).await
}

#[cfg(feature = "parquet")]
#[wasm_split(parquet, fallible)]
fn load_parquet(
    eng: Rc<WasmEngine>,
    url: String,
    bbox_json: String,
    limit: Option<u32>,
) -> Result<Operation<JsValue>, SplitLoaderError> {
    Ok(Box::pin(operations::parquet_op(eng, url, bbox_json, limit)))
}

#[cfg(feature = "parquet")]
pub(super) async fn parquet_op(
    eng: Rc<WasmEngine>,
    url: String,
    bbox_json: String,
    limit: Option<u32>,
) -> Result<JsValue, JsValue> {
    run(load_parquet(eng, url, bbox_json, limit)).await
}

#[cfg(feature = "vector")]
#[wasm_split(vector, fallible)]
fn load_vector(
    eng: Rc<WasmEngine>,
    url: String,
    op: VectorOp,
    options_json: String,
) -> Result<Operation<js_sys::Uint8Array>, SplitLoaderError> {
    Ok(Box::pin(operations::vector_op(eng, url, op, options_json)))
}

#[cfg(feature = "vector")]
pub(super) async fn vector_op(
    eng: Rc<WasmEngine>,
    url: String,
    op: VectorOp,
    options_json: String,
) -> Result<js_sys::Uint8Array, JsValue> {
    run(load_vector(eng, url, op, options_json)).await
}
