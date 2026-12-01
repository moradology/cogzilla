//! Serverless browser/WASM Cloud Optimized GeoTIFF & Zarr tile renderer powered by
//! `cogzilla-tiler<WasmByteStore>`.
//!
//! Fetches COG headers, tile byte ranges, and Zarr v2/v3 chunks directly from CORS-enabled
//! cloud buckets via the browser `fetch()` API (or in-memory `local://` files dropped onto
//! the page), and routes all decoding, overview selection, algorithm dispatch, mosaic
//! compositing, and PNG encoding through `cogzilla-tiler`.

#![forbid(unsafe_code)]

pub mod engine;
pub mod options;
pub mod store;

pub use engine::{DEFAULT_ZARR_LATEST_TTL, WasmEngine, WasmError};
pub use options::{
    CogMetadata, ParsedWasmZarrSel, RenderOptions, WasmCacheStats, ZarrMetadata, ZarrRenderOptions,
    build_dem_params, build_render_plan, parse_colormap, parse_pixel_selection, parse_resample,
    resolve_render_style, resolve_tile_geobox, split_zarr_sel_shorthands,
};
pub use store::{StoreTelemetrySnapshot, WasmByteStore};

#[cfg(target_arch = "wasm32")]
mod browser_bindings {
    use std::cell::RefCell;
    use std::rc::Rc;

    use bytes::Bytes;
    use wasm_bindgen::prelude::*;

    use crate::{RenderOptions, WasmEngine, WasmError, ZarrRenderOptions};

    thread_local! {
        static ENGINE: RefCell<Rc<WasmEngine>> = RefCell::new(Rc::new(WasmEngine::default()));
    }

    fn engine() -> Rc<WasmEngine> {
        ENGINE.with(|cell| Rc::clone(&cell.borrow()))
    }

    fn to_js_error(err: WasmError) -> JsValue {
        let js_err = js_sys::Error::new(&err.message);
        let _ = js_sys::Reflect::set(
            js_err.as_ref(),
            &JsValue::from_str("code"),
            &JsValue::from_str(err.code),
        );
        js_err.into()
    }

    fn serialize_to_js<T: serde::Serialize>(value: &T) -> Result<JsValue, JsValue> {
        let json = serde_json::to_string(value)
            .map_err(|e| to_js_error(WasmError::internal(e.to_string())))?;
        js_sys::JSON::parse(&json)
            .map_err(|_| to_js_error(WasmError::internal("failed to parse serialized JSON result")))
    }

    /// Register an in-memory GeoTIFF byte buffer under a virtual URL (e.g. `local://myfile.tif`)
    /// so drag-and-drop local files work with zero upload.
    #[wasm_bindgen]
    pub fn register_local_cog(name: String, bytes: &[u8]) {
        engine().register_local_cog(name, Bytes::copy_from_slice(bytes));
    }

    /// Clear all registered `local://` COGs, opened dataset handles, and decoded block/chunk
    /// caches held by the WASM engine.
    #[wasm_bindgen]
    pub fn clear_caches() {
        ENGINE.with(|cell| {
            cell.borrow().clear_caches();
            *cell.borrow_mut() = Rc::new(WasmEngine::default());
        });
    }

    /// Open a remote (CORS-enabled) or registered local COG and return its bounds & metadata.
    #[wasm_bindgen]
    pub async fn open_cog(url: String) -> Result<JsValue, JsValue> {
        let meta = engine().open_cog(&url).await.map_err(to_js_error)?;
        serialize_to_js(&meta)
    }

    /// Render a 256×256 PNG tile directly in the browser (single-COG, multi-COG expression,
    /// DEM/SAR algorithms, or multi-scene mosaic).
    #[wasm_bindgen]
    pub async fn render_tile(
        url: String,
        z: u8,
        x: u32,
        y: u32,
        options_json: String,
    ) -> Result<js_sys::Uint8Array, JsValue> {
        let opts: RenderOptions = if options_json.trim().is_empty() {
            RenderOptions::default()
        } else {
            serde_json::from_str(&options_json).map_err(|e| {
                to_js_error(WasmError::bad_request(format!("invalid options_json: {e}")))
            })?
        };
        let bytes = engine()
            .render_tile(&url, z, x, y, &opts)
            .await
            .map_err(to_js_error)?;
        Ok(js_sys::Uint8Array::from(bytes.as_ref()))
    }

    /// Open a Zarr v2/v3 dataset and return its bounds, zoom range, dimensions, and time info.
    #[wasm_bindgen]
    pub async fn open_zarr(
        url: String,
        variable: String,
        sel_json: String,
    ) -> Result<JsValue, JsValue> {
        let sel: Vec<String> = if sel_json.trim().is_empty() {
            Vec::new()
        } else {
            serde_json::from_str(&sel_json).map_err(|e| {
                to_js_error(WasmError::bad_request(format!("invalid sel_json: {e}")))
            })?
        };
        let meta = engine()
            .open_zarr(&url, &variable, &sel)
            .await
            .map_err(to_js_error)?;
        serialize_to_js(&meta)
    }

    /// Render a 256×256 PNG tile from a Zarr v2/v3 variable directly in the browser.
    #[wasm_bindgen]
    pub async fn render_zarr_tile(
        url: String,
        z: u8,
        x: u32,
        y: u32,
        options_json: String,
    ) -> Result<js_sys::Uint8Array, JsValue> {
        let opts: ZarrRenderOptions = if options_json.trim().is_empty() {
            ZarrRenderOptions::default()
        } else {
            serde_json::from_str(&options_json).map_err(|e| {
                to_js_error(WasmError::bad_request(format!("invalid options_json: {e}")))
            })?
        };
        let bytes = engine()
            .render_zarr_tile(&url, z, x, y, &opts)
            .await
            .map_err(to_js_error)?;
        Ok(js_sys::Uint8Array::from(bytes.as_ref()))
    }

    /// Configure the freshness TTL (in milliseconds) for cached dynamic Zarr selectors
    /// such as `init_time=latest` (defaults to 60,000 ms; `0` revalidates on every call).
    #[wasm_bindgen]
    pub fn set_zarr_latest_ttl_ms(ms: u32) {
        engine().set_zarr_latest_ttl(std::time::Duration::from_millis(u64::from(ms)));
    }

    /// Return live client-side cache & fetch telemetry.
    #[wasm_bindgen]
    pub fn cache_stats() -> Result<JsValue, JsValue> {
        let stats = engine().cache_stats();
        serialize_to_js(&stats)
    }
}

#[cfg(target_arch = "wasm32")]
pub use browser_bindings::{
    cache_stats, clear_caches, open_cog, open_zarr, register_local_cog, render_tile,
    render_zarr_tile, set_zarr_latest_ttl_ms,
};
