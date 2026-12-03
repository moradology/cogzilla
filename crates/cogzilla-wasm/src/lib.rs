//! Serverless browser/WASM Cloud Optimized GeoTIFF & Zarr tile renderer powered by
//! `cogzilla-tiler<WasmByteStore>`.
//!
//! Fetches COG headers, tile byte ranges, and Zarr v2/v3 chunks directly from CORS-enabled
//! cloud buckets via the browser `fetch()` API (or in-memory `local://` files dropped onto
//! the page), and routes all decoding, overview selection, algorithm dispatch, mosaic
//! compositing, and PNG encoding through `cogzilla-tiler`.

#![forbid(unsafe_code)]

pub mod coalescer;
pub mod engine;
pub mod options;
pub mod range_cache;
pub mod store;

pub use coalescer::CoalescerConfig;
pub use engine::{
    DEFAULT_WASM_BLOCK_CACHE_BYTES, DEFAULT_ZARR_LATEST_TTL, WasmEngine, WasmError,
    normalize_block_cache_bytes,
};
pub use range_cache::{CompressedRangeCache, DEFAULT_COMPRESSED_RANGE_CACHE_BYTES};
pub use options::{
    CogMetadata, ParsedWasmZarrSel, RenderOptions, WasmCacheStats, ZarrMetadata, ZarrRenderOptions,
    build_dem_params, build_render_plan, parse_colormap, parse_pixel_selection, parse_resample,
    resolve_render_style, resolve_tile_geobox, split_zarr_sel_shorthands,
};
pub use store::{StoreTelemetrySnapshot, WasmByteStore};

#[cfg(target_arch = "wasm32")]
mod browser_bindings {
    use std::cell::RefCell;
    use std::future::Future;
    use std::pin::Pin;
    use std::rc::Rc;
    use std::task::{Context, Poll, Waker};

    use bytes::Bytes;
    use futures_util::future::{Either, select};
    use futures_util::pin_mut;
    use rustc_hash::FxHashMap;
    use wasm_bindgen::prelude::*;

    use crate::{RenderOptions, WasmEngine, WasmError, ZarrRenderOptions};

    struct CancelSlot {
        cancelled: bool,
        waker: Option<Waker>,
    }

    type CancelSlotRc = Rc<RefCell<CancelSlot>>;

    struct CancelFuture {
        slot: CancelSlotRc,
    }

    impl Future for CancelFuture {
        type Output = ();

        fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
            let mut st = self.slot.borrow_mut();
            if st.cancelled {
                Poll::Ready(())
            } else {
                st.waker = Some(cx.waker().clone());
                Poll::Pending
            }
        }
    }

    struct CancelGuard {
        request_id: u32,
        slot: CancelSlotRc,
    }

    impl Drop for CancelGuard {
        fn drop(&mut self) {
            ACTIVE_RENDERS.with(|cell| {
                let mut map = cell.borrow_mut();
                if map
                    .get(&self.request_id)
                    .is_some_and(|existing| Rc::ptr_eq(existing, &self.slot))
                {
                    map.remove(&self.request_id);
                }
            });
        }
    }

    thread_local! {
        static ENGINE: RefCell<Rc<WasmEngine>> = RefCell::new(Rc::new(WasmEngine::default()));
        static ACTIVE_RENDERS: RefCell<FxHashMap<u32, CancelSlotRc>> =
            RefCell::new(FxHashMap::default());
    }

    fn engine() -> Rc<WasmEngine> {
        ENGINE.with(|cell| Rc::clone(&cell.borrow()))
    }

    fn to_abort_error() -> JsValue {
        let js_err = js_sys::Error::new("Render aborted");
        let _ = js_sys::Reflect::set(
            js_err.as_ref(),
            &JsValue::from_str("name"),
            &JsValue::from_str("AbortError"),
        );
        let _ = js_sys::Reflect::set(
            js_err.as_ref(),
            &JsValue::from_str("code"),
            &JsValue::from_str("ABORTED"),
        );
        js_err.into()
    }

    async fn run_cancelable<F>(request_id: u32, fut: F) -> Result<js_sys::Uint8Array, JsValue>
    where
        F: Future<Output = Result<Bytes, WasmError>>,
    {
        let slot: CancelSlotRc = Rc::new(RefCell::new(CancelSlot {
            cancelled: false,
            waker: None,
        }));
        let registered = ACTIVE_RENDERS.with(|cell| {
            match cell.borrow_mut().entry(request_id) {
                std::collections::hash_map::Entry::Vacant(v) => {
                    v.insert(Rc::clone(&slot));
                    true
                }
                std::collections::hash_map::Entry::Occupied(_) => false,
            }
        });
        if !registered {
            return Err(to_js_error(WasmError::bad_request(format!(
                "duplicate active render request_id {request_id}"
            ))));
        }
        let _guard = CancelGuard {
            request_id,
            slot: Rc::clone(&slot),
        };
        let cancel_fut = CancelFuture { slot };
        pin_mut!(fut);
        pin_mut!(cancel_fut);
        match select(fut, cancel_fut).await {
            Either::Left((res, _)) => {
                let bytes = res.map_err(to_js_error)?;
                Ok(js_sys::Uint8Array::from(bytes.as_ref()))
            }
            Either::Right(((), _dropped_render_fut)) => Err(to_abort_error()),
        }
    }

    /// Cancel an in-flight cancelable tile render (`render_tile_with_handle_cancelable` /
    /// `render_zarr_tile_with_handle_cancelable`) by `request_id` (`#1385`, `#1393`).
    ///
    /// Immediately drops the Rust render future at its next await point, pruning queued
    /// coalescer ranges, decrementing shared `SpanFlight` refcounts (aborting the HTTP fetch
    /// when the last consumer cancels), and skipping decode/encode CPU work for obsolete tiles.
    #[wasm_bindgen]
    pub fn cancel_render(request_id: u32) -> bool {
        let slot = ACTIVE_RENDERS.with(|cell| cell.borrow().get(&request_id).cloned());
        if let Some(slot) = slot {
            let waker = {
                let mut st = slot.borrow_mut();
                st.cancelled = true;
                st.waker.take()
            };
            if let Some(w) = waker {
                w.wake();
            }
            true
        } else {
            false
        }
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
    ///
    /// Accepts owned `Vec<u8>` so `wasm-bindgen` copies the JS `Uint8Array` into linear memory
    /// once and transfers ownership directly into `Bytes::from(bytes)` without a second copy.
    #[wasm_bindgen]
    pub fn register_local_cog(name: String, bytes: Vec<u8>) {
        engine().register_local_cog(name, Bytes::from(bytes));
    }

    /// Register a browser `File` or `Blob` under a virtual URL (e.g. `local://myfile.tif`) for
    /// lazy `Blob.slice()` byte-range reads without loading the entire file into linear memory.
    #[wasm_bindgen]
    pub fn register_local_file(name: String, file: web_sys::Blob) {
        engine().register_local_file(name, file);
    }

    /// Clear all registered `local://` COGs, opened dataset handles, and decoded block/chunk
    /// caches held by the WASM engine, preserving the configured decoded-block cache budget.
    #[wasm_bindgen]
    pub fn clear_caches() {
        ENGINE.with(|cell| {
            let cfg = cell.borrow().ctx.store.coalescer_config();
            let rc_bytes = cell.borrow().ctx.store.compressed_range_cache_bytes();
            let budget = cell.borrow().block_cache_bytes();
            cell.borrow().clear_caches();
            let store = crate::WasmByteStore::new();
            store.set_coalescer_config(cfg);
            store.set_compressed_range_cache_bytes(rc_bytes);
            *cell.borrow_mut() = Rc::new(WasmEngine::with_block_cache_bytes(store, budget));
        });
    }

    /// Enable or disable `ReadableStream` streaming of merged `206` coalesced ranges (`#1402`).
    #[wasm_bindgen]
    pub fn set_range_coalescer_streaming(streaming: bool) {
        let mut cfg = engine().ctx.store.coalescer_config();
        cfg.streaming = streaming;
        engine().ctx.store.set_coalescer_config(cfg);
    }

    /// Configure the byte-bounded compressed-range reuse cache (`#1385`, default 16 MiB; `0` disables).
    #[wasm_bindgen]
    pub fn set_compressed_range_cache_bytes(bytes: u32) {
        engine().ctx.store.set_compressed_range_cache_bytes(bytes as usize);
    }

    /// Configure the cross-tile HTTP byte-range coalescer (`#1392`, `#1384`, `#1394`).
    ///
    /// - `enabled`: set `false` to disable cross-tile coalescing and issue per-tile ranges directly.
    /// - `window_ms`: batching window in milliseconds (`0` = microtask turn flush, `> 0` = `setTimeout`).
    /// - `max_gap_bytes`: maximum unrequested gap (bytes) bridged between adjacent ranges (`0` = adjacent/overlapping only).
    /// - `max_span_bytes`: maximum merged span size in bytes (`0` restores the default 2 MiB cap).
    #[wasm_bindgen]
    pub fn set_range_coalescer_config(
        enabled: bool,
        window_ms: u32,
        max_gap_bytes: u32,
        max_span_bytes: u32,
    ) {
        let mut cfg = crate::CoalescerConfig {
            enabled,
            window_ms,
            max_gap_bytes: u64::from(max_gap_bytes),
            ..Default::default()
        };
        if max_span_bytes > 0 {
            cfg.max_span_bytes = u64::from(max_span_bytes);
            cfg.early_flush_bytes = cfg.early_flush_bytes.max(cfg.max_span_bytes);
        }
        engine().ctx.store.set_coalescer_config(cfg);
    }

    /// Configure the decoded-block cache budget (in bytes) for this WASM instance (`#1409`).
    ///
    /// Intended to be called once during worker initialization so a multi-worker pool can split
    /// an aggregate budget across workers (e.g. `64 MiB / N`). Passing `0` restores the default
    /// 64 MiB budget; small non-zero values clamp to at least 1 MiB. Returns the effective budget.
    #[wasm_bindgen]
    pub fn set_block_cache_bytes(bytes: u32) -> u32 {
        let budget = engine().set_block_cache_bytes(bytes as usize);
        u32::try_from(budget).unwrap_or(u32::MAX)
    }

    /// Return the current decoded-block cache budget in bytes.
    #[wasm_bindgen]
    pub fn block_cache_bytes() -> u32 {
        u32::try_from(engine().block_cache_bytes()).unwrap_or(u32::MAX)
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

    /// Pre-parse and validate `RenderOptions` JSON once per layer, returning an integer handle
    /// for use with [`render_tile_with_handle`] to avoid per-tile JSON deserialization.
    #[wasm_bindgen]
    pub fn compile_render_options(options_json: String) -> Result<u32, JsValue> {
        let opts: RenderOptions = if options_json.trim().is_empty() {
            RenderOptions::default()
        } else {
            serde_json::from_str(&options_json).map_err(|e| {
                to_js_error(WasmError::bad_request(format!("invalid options_json: {e}")))
            })?
        };
        engine().compile_render_options(opts).map_err(to_js_error)
    }

    /// Release a handle previously created by [`compile_render_options`].
    #[wasm_bindgen]
    pub fn drop_render_options(handle: u32) {
        engine().drop_render_options(handle);
    }

    /// Render a 256×256 PNG tile using a pre-compiled handle from [`compile_render_options`].
    #[wasm_bindgen]
    pub async fn render_tile_with_handle(
        url: String,
        z: u8,
        x: u32,
        y: u32,
        handle: u32,
    ) -> Result<js_sys::Uint8Array, JsValue> {
        let bytes = engine()
            .render_tile_with_handle(&url, z, x, y, handle)
            .await
            .map_err(to_js_error)?;
        Ok(js_sys::Uint8Array::from(bytes.as_ref()))
    }

    /// Cancelable variant of [`render_tile_with_handle`] keyed by `request_id` (`#1385`, `#1393`).
    #[wasm_bindgen]
    pub async fn render_tile_with_handle_cancelable(
        request_id: u32,
        url: String,
        z: u8,
        x: u32,
        y: u32,
        handle: u32,
    ) -> Result<js_sys::Uint8Array, JsValue> {
        let eng = engine();
        run_cancelable(
            request_id,
            async move { eng.render_tile_with_handle(&url, z, x, y, handle).await },
        )
        .await
    }

    /// Render a 256×256 uncompressed RGBA8 tile (`262,144` bytes) for zero-PNG Canvas2D / WebGL upload.
    #[wasm_bindgen]
    pub async fn render_tile_rgba(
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
            .render_tile_rgba(&url, z, x, y, &opts)
            .await
            .map_err(to_js_error)?;
        Ok(js_sys::Uint8Array::from(bytes.as_ref()))
    }

    /// Render a 256×256 uncompressed RGBA8 tile (`262,144` bytes) using a pre-compiled handle from
    /// [`compile_render_options`].
    #[wasm_bindgen]
    pub async fn render_tile_rgba_with_handle(
        url: String,
        z: u8,
        x: u32,
        y: u32,
        handle: u32,
    ) -> Result<js_sys::Uint8Array, JsValue> {
        let bytes = engine()
            .render_tile_rgba_with_handle(&url, z, x, y, handle)
            .await
            .map_err(to_js_error)?;
        Ok(js_sys::Uint8Array::from(bytes.as_ref()))
    }

    /// Cancelable variant of [`render_tile_rgba_with_handle`] keyed by `request_id` (`#1385`, `#1393`, `#1520`).
    #[wasm_bindgen]
    pub async fn render_tile_rgba_with_handle_cancelable(
        request_id: u32,
        url: String,
        z: u8,
        x: u32,
        y: u32,
        handle: u32,
    ) -> Result<js_sys::Uint8Array, JsValue> {
        let eng = engine();
        run_cancelable(request_id, async move {
            eng.render_tile_rgba_with_handle(&url, z, x, y, handle).await
        })
        .await
    }

    /// Render a 256×256 raw little-endian `f32` tile plane (`262,144` bytes per band) for WebGL2
    /// `R32F` textures or instant client-side re-styling via [`colorize_f32_tile_rgba`].
    #[wasm_bindgen]
    pub async fn render_tile_f32_with_handle_cancelable(
        request_id: u32,
        url: String,
        z: u8,
        x: u32,
        y: u32,
        handle: u32,
    ) -> Result<js_sys::Uint8Array, JsValue> {
        let eng = engine();
        run_cancelable(request_id, async move {
            eng.render_tile_f32_with_handle(&url, z, x, y, handle).await
        })
        .await
    }

    /// Re-style a cached single-band `f32` tile plane into uncompressed RGBA8 (`plane.len() * 4`
    /// bytes) without re-resampling or re-decoding the COG.
    #[wasm_bindgen]
    pub fn colorize_f32_tile_rgba(
        plane: &[f32],
        rescale_min: f32,
        rescale_max: f32,
        colormap_name: String,
    ) -> Result<js_sys::Uint8Array, JsValue> {
        let cmap = (!colormap_name.trim().is_empty()).then_some(colormap_name.as_str());
        let rgba = WasmEngine::colorize_f32_plane_rgba(plane, rescale_min, rescale_max, cmap)
            .map_err(to_js_error)?;
        Ok(js_sys::Uint8Array::from(rgba.as_slice()))
    }

    /// Re-style a cached single-band `f32` tile plane into a compact 8-bit indexed/grayscale PNG
    /// without re-resampling.
    #[wasm_bindgen]
    pub fn colorize_f32_tile_png(
        plane: &[f32],
        width: u32,
        height: u32,
        rescale_min: f32,
        rescale_max: f32,
        colormap_name: String,
    ) -> Result<js_sys::Uint8Array, JsValue> {
        let cmap = (!colormap_name.trim().is_empty()).then_some(colormap_name.as_str());
        let png = WasmEngine::colorize_f32_plane_png(
            plane,
            width,
            height,
            rescale_min,
            rescale_max,
            cmap,
        )
        .map_err(to_js_error)?;
        Ok(js_sys::Uint8Array::from(png.as_ref()))
    }

    /// Pre-parse and validate `ZarrRenderOptions` JSON once per layer, returning an integer handle
    /// for use with [`render_zarr_tile_with_handle`].
    #[wasm_bindgen]
    pub fn compile_zarr_options(options_json: String) -> Result<u32, JsValue> {
        let opts: ZarrRenderOptions = if options_json.trim().is_empty() {
            ZarrRenderOptions::default()
        } else {
            serde_json::from_str(&options_json).map_err(|e| {
                to_js_error(WasmError::bad_request(format!("invalid options_json: {e}")))
            })?
        };
        engine().compile_zarr_options(opts).map_err(to_js_error)
    }

    /// Release a handle previously created by [`compile_zarr_options`].
    #[wasm_bindgen]
    pub fn drop_zarr_options(handle: u32) {
        engine().drop_zarr_options(handle);
    }

    /// Render a 256×256 PNG Zarr tile using a pre-compiled handle from [`compile_zarr_options`].
    #[wasm_bindgen]
    pub async fn render_zarr_tile_with_handle(
        url: String,
        z: u8,
        x: u32,
        y: u32,
        handle: u32,
    ) -> Result<js_sys::Uint8Array, JsValue> {
        let bytes = engine()
            .render_zarr_tile_with_handle(&url, z, x, y, handle)
            .await
            .map_err(to_js_error)?;
        Ok(js_sys::Uint8Array::from(bytes.as_ref()))
    }

    /// Cancelable variant of [`render_zarr_tile_with_handle`] keyed by `request_id` (`#1385`, `#1393`).
    #[wasm_bindgen]
    pub async fn render_zarr_tile_with_handle_cancelable(
        request_id: u32,
        url: String,
        z: u8,
        x: u32,
        y: u32,
        handle: u32,
    ) -> Result<js_sys::Uint8Array, JsValue> {
        let eng = engine();
        run_cancelable(request_id, async move {
            eng.render_zarr_tile_with_handle(&url, z, x, y, handle).await
        })
        .await
    }

    /// Render a 256×256 uncompressed RGBA8 Zarr tile (`262,144` bytes) for zero-PNG Canvas2D / WebGL upload.
    #[wasm_bindgen]
    pub async fn render_zarr_tile_rgba(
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
            .render_zarr_tile_rgba(&url, z, x, y, &opts)
            .await
            .map_err(to_js_error)?;
        Ok(js_sys::Uint8Array::from(bytes.as_ref()))
    }

    /// Render a 256×256 uncompressed RGBA8 Zarr tile (`262,144` bytes) using a pre-compiled handle
    /// from [`compile_zarr_options`].
    #[wasm_bindgen]
    pub async fn render_zarr_tile_rgba_with_handle(
        url: String,
        z: u8,
        x: u32,
        y: u32,
        handle: u32,
    ) -> Result<js_sys::Uint8Array, JsValue> {
        let bytes = engine()
            .render_zarr_tile_rgba_with_handle(&url, z, x, y, handle)
            .await
            .map_err(to_js_error)?;
        Ok(js_sys::Uint8Array::from(bytes.as_ref()))
    }

    /// Cancelable variant of [`render_zarr_tile_rgba_with_handle`] keyed by `request_id` (`#1385`, `#1393`, `#1520`).
    #[wasm_bindgen]
    pub async fn render_zarr_tile_rgba_with_handle_cancelable(
        request_id: u32,
        url: String,
        z: u8,
        x: u32,
        y: u32,
        handle: u32,
    ) -> Result<js_sys::Uint8Array, JsValue> {
        let eng = engine();
        run_cancelable(request_id, async move {
            eng.render_zarr_tile_rgba_with_handle(&url, z, x, y, handle)
                .await
        })
        .await
    }

    /// Configure the freshness TTL (in milliseconds) for cached dynamic Zarr selectors
    /// such as `init_time=latest` (defaults to 60,000 ms; `0` revalidates on every call).
    #[wasm_bindgen]
    pub fn set_zarr_latest_ttl_ms(ms: u32) {
        engine().set_zarr_latest_ttl(std::time::Duration::from_millis(u64::from(ms)));
    }

    /// Direct JS-accessible cache & fetch telemetry (avoids `serde_json` + `JSON.parse` overhead).
    /// Counters are exposed as `f64` (exact up to `2^53`) to match JS `Number` arithmetic.
    #[wasm_bindgen]
    pub struct WasmCacheStatsJs {
        #[wasm_bindgen(readonly)]
        pub opened_cogs: usize,
        #[wasm_bindgen(readonly)]
        pub cached_blocks: usize,
        #[wasm_bindgen(readonly)]
        pub cache_hits: f64,
        #[wasm_bindgen(readonly)]
        pub cache_misses: f64,
        #[wasm_bindgen(readonly)]
        pub remote_bytes_fetched: f64,
        #[wasm_bindgen(readonly)]
        pub tiles_rendered: f64,
    }

    /// Return live client-side cache & fetch telemetry without JSON serialization.
    #[wasm_bindgen]
    pub fn cache_stats() -> WasmCacheStatsJs {
        let stats = engine().cache_stats();
        WasmCacheStatsJs {
            opened_cogs: stats.opened_cogs,
            cached_blocks: stats.cached_blocks,
            cache_hits: stats.cache_hits as f64,
            cache_misses: stats.cache_misses as f64,
            remote_bytes_fetched: stats.remote_bytes_fetched as f64,
            tiles_rendered: stats.tiles_rendered as f64,
        }
    }
}

#[cfg(target_arch = "wasm32")]
pub use browser_bindings::{
    WasmCacheStatsJs, block_cache_bytes, cache_stats, cancel_render, clear_caches,
    colorize_f32_tile_png, colorize_f32_tile_rgba, compile_render_options, compile_zarr_options,
    drop_render_options, drop_zarr_options, open_cog, open_zarr, register_local_cog,
    register_local_file, render_tile, render_tile_f32_with_handle_cancelable, render_tile_rgba,
    render_tile_rgba_with_handle, render_tile_rgba_with_handle_cancelable,
    render_tile_with_handle, render_tile_with_handle_cancelable, render_zarr_tile,
    render_zarr_tile_rgba, render_zarr_tile_rgba_with_handle,
    render_zarr_tile_rgba_with_handle_cancelable, render_zarr_tile_with_handle,
    render_zarr_tile_with_handle_cancelable, set_block_cache_bytes,
    set_compressed_range_cache_bytes, set_range_coalescer_config, set_range_coalescer_streaming,
    set_zarr_latest_ttl_ms,
};
