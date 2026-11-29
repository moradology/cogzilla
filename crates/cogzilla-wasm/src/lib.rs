//! Serverless browser/WASM Cloud Optimized GeoTIFF & Zarr tile renderer powered by
//! `cogzilla-tiler<WasmByteStore>`.
//!
//! Fetches COG headers, tile byte ranges, and Zarr v2/v3 chunks directly from CORS-enabled
//! cloud buckets via the browser `fetch()` API (or in-memory `local://` files dropped onto
//! the page), and routes all decoding, overview selection, algorithm dispatch, mosaic
//! compositing, and PNG encoding through `cogzilla-tiler`.

pub mod engine;
pub mod options;
pub mod store;

pub use engine::WasmEngine;
pub use options::{
    CogMetadata, ParsedWasmZarrSel, RenderOptions, WasmCacheStats, ZarrMetadata, ZarrRenderOptions,
    build_dem_params, build_render_plan, parse_colormap, parse_pixel_selection, parse_resample,
    render_style_to_band_request, resolve_render_style, resolve_tile_geobox,
    split_zarr_sel_shorthands,
};
pub use store::{StoreTelemetrySnapshot, WasmByteStore};

#[cfg(target_arch = "wasm32")]
mod browser_bindings {
    use std::rc::Rc;

    use bytes::Bytes;
    use wasm_bindgen::prelude::*;

    use crate::{RenderOptions, WasmEngine, ZarrRenderOptions};

    thread_local! {
        static ENGINE: Rc<WasmEngine> = Rc::new(WasmEngine::default());
    }

    fn engine() -> Rc<WasmEngine> {
        ENGINE.with(Rc::clone)
    }

    /// Register an in-memory GeoTIFF byte buffer under a virtual URL (e.g. `local://myfile.tif`)
    /// so drag-and-drop local files work with zero upload.
    #[wasm_bindgen]
    pub fn register_local_cog(name: String, bytes: &[u8]) {
        engine().register_local_cog(name, Bytes::copy_from_slice(bytes));
    }

    /// Open a remote (CORS-enabled) or registered local COG and return its bounds & metadata.
    #[wasm_bindgen]
    pub async fn open_cog(url: String) -> Result<JsValue, JsValue> {
        let meta = engine()
            .open_cog(&url)
            .await
            .map_err(|e| JsValue::from_str(&e))?;
        let json =
            serde_json::to_string(&meta).map_err(|e| JsValue::from_str(&e.to_string()))?;
        js_sys::JSON::parse(&json)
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
            serde_json::from_str(&options_json)
                .map_err(|e| JsValue::from_str(&format!("invalid options_json: {e}")))?
        };
        let bytes = engine()
            .render_tile(&url, z, x, y, &opts)
            .await
            .map_err(|e| JsValue::from_str(&e))?;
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
            serde_json::from_str(&sel_json)
                .map_err(|e| JsValue::from_str(&format!("invalid sel_json: {e}")))?
        };
        let meta = engine()
            .open_zarr(&url, &variable, &sel)
            .await
            .map_err(|e| JsValue::from_str(&e))?;
        let json =
            serde_json::to_string(&meta).map_err(|e| JsValue::from_str(&e.to_string()))?;
        js_sys::JSON::parse(&json)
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
        let opts: ZarrRenderOptions = serde_json::from_str(&options_json)
            .map_err(|e| JsValue::from_str(&format!("invalid options_json: {e}")))?;
        let bytes = engine()
            .render_zarr_tile(&url, z, x, y, &opts)
            .await
            .map_err(|e| JsValue::from_str(&e))?;
        Ok(js_sys::Uint8Array::from(bytes.as_ref()))
    }

    /// Return live client-side cache & fetch telemetry.
    #[wasm_bindgen]
    pub fn cache_stats() -> Result<JsValue, JsValue> {
        let stats = engine().cache_stats();
        let json =
            serde_json::to_string(&stats).map_err(|e| JsValue::from_str(&e.to_string()))?;
        js_sys::JSON::parse(&json)
    }
}

#[cfg(target_arch = "wasm32")]
pub use browser_bindings::{
    cache_stats, open_cog, open_zarr, register_local_cog, render_tile, render_zarr_tile,
};
