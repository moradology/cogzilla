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
pub mod export;
pub mod options;
pub mod range_cache;
pub mod store;

pub use coalescer::CoalescerConfig;
pub use engine::{
    DEFAULT_WASM_BLOCK_CACHE_BYTES, DEFAULT_ZARR_LATEST_TTL, WasmEngine, WasmError,
    normalize_block_cache_bytes,
};
pub use export::{
    CogExportRequest, CogWriteOptions, DEFAULT_MAX_EXPORT_PIXELS, EncodeCogSpec,
    HARD_MAX_EXPORT_PIXELS, encode_cog_buffer,
};
pub use range_cache::{CompressedRangeCache, DEFAULT_COMPRESSED_RANGE_CACHE_BYTES};
pub use options::{
    CogMetadata, ParsedWasmZarrSel, RenderOptions, WasmCacheStats, ZarrMetadata, ZarrRenderOptions,
    build_dem_params, build_render_plan, parse_colormap, parse_pixel_selection, parse_resample,
    resolve_render_style, resolve_tile_geobox, split_zarr_sel_shorthands,
};
pub use store::{StoreTelemetrySnapshot, WasmByteStore};

/// Single-threaded cancelable render registry shared by `browser_bindings` and native unit tests (#1664).
///
/// Guarantees three ordering invariants:
/// 1. `start()` registers `request_id` synchronously before returning the future so immediate
///    same-stack `cancel(request_id)` returns `true`.
/// 2. `cancel()` detaches `request_id` from the active map synchronously (while `CancelGuard::drop`
///    verifies `Rc::ptr_eq`) so same-tick `request_id` reuse succeeds and repeated `cancel()` calls
///    return `false`.
/// 3. `select(cancel_fut, fut)` polls cancellation first so simultaneous readiness always rejects
///    with abort instead of resolving with stale pixels.
#[cfg(any(test, target_arch = "wasm32"))]
mod cancel_registry {
    use std::cell::RefCell;
    use std::future::Future;
    use std::pin::Pin;
    use std::rc::Rc;
    use std::task::{Context, Poll, Waker};

    use futures_util::future::{Either, select};
    use futures_util::pin_mut;
    use rustc_hash::FxHashMap;

    struct CancelSlot {
        cancelled: bool,
        waker: Option<Waker>,
    }

    type CancelSlotRc = Rc<RefCell<CancelSlot>>;
    type ActiveMapRc = Rc<RefCell<FxHashMap<u32, CancelSlotRc>>>;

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
        active: ActiveMapRc,
        request_id: u32,
        slot: CancelSlotRc,
    }

    impl Drop for CancelGuard {
        fn drop(&mut self) {
            let mut map = self.active.borrow_mut();
            if map
                .get(&self.request_id)
                .is_some_and(|existing| Rc::ptr_eq(existing, &self.slot))
            {
                map.remove(&self.request_id);
            }
        }
    }

    pub(crate) struct ActiveRenderRegistry {
        active: ActiveMapRc,
    }

    impl ActiveRenderRegistry {
        pub(crate) fn new() -> Self {
            Self {
                active: Rc::new(RefCell::new(FxHashMap::default())),
            }
        }

        /// Synchronously register `request_id` and return the cancelable future, or `Err(())`
        /// if another uncancelled render is already active with `request_id`.
        pub(crate) fn start<F, T, E, A>(
            &self,
            request_id: u32,
            fut: F,
            make_abort: A,
        ) -> Result<impl Future<Output = Result<T, E>> + use<F, T, E, A>, ()>
        where
            F: Future<Output = Result<T, E>>,
            A: FnOnce() -> E,
        {
            let slot: CancelSlotRc = Rc::new(RefCell::new(CancelSlot {
                cancelled: false,
                waker: None,
            }));
            let registered = match self.active.borrow_mut().entry(request_id) {
                std::collections::hash_map::Entry::Vacant(v) => {
                    v.insert(Rc::clone(&slot));
                    true
                }
                std::collections::hash_map::Entry::Occupied(_) => false,
            };
            if !registered {
                return Err(());
            }
            let guard = CancelGuard {
                active: Rc::clone(&self.active),
                request_id,
                slot: Rc::clone(&slot),
            };
            let slot_check = Rc::clone(&slot);
            let cancel_fut = CancelFuture { slot };
            Ok(async move {
                let _guard = guard;
                pin_mut!(cancel_fut);
                pin_mut!(fut);
                // Poll cancellation FIRST so if cancellation and render completion are both ready
                // on the same resumption tick, cancellation always wins (#1664).
                match select(cancel_fut, fut).await {
                    Either::Left(((), _dropped_render_fut)) => Err(make_abort()),
                    Either::Right((res, _)) => {
                        // Also re-check `cancelled` in case a synchronous JS callback invoked
                        // `cancel_render(id)` during the render's final poll (#1664).
                        if slot_check.borrow().cancelled {
                            Err(make_abort())
                        } else {
                            res
                        }
                    }
                }
            })
        }

        /// Synchronously detach `request_id` from the active table, flag its slot cancelled, and
        /// wake its task. Returns `true` iff an active render was found and cancelled.
        pub(crate) fn cancel(&self, request_id: u32) -> bool {
            let slot = self.active.borrow_mut().remove(&request_id);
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

        #[cfg(test)]
        pub(crate) fn active_len(&self) -> usize {
            self.active.borrow().len()
        }
    }
}

#[cfg(target_arch = "wasm32")]
mod browser_bindings {
    use std::cell::RefCell;
    use std::future::Future;
    use std::rc::Rc;

    use bytes::Bytes;
    use wasm_bindgen::prelude::*;
    use wasm_bindgen_futures::future_to_promise;

    use crate::cancel_registry::ActiveRenderRegistry;
    use crate::{
        CogExportRequest, EncodeCogSpec, RenderOptions, WasmEngine, WasmError, ZarrRenderOptions,
        encode_cog_buffer,
    };

    thread_local! {
        static ENGINE: RefCell<Rc<WasmEngine>> = RefCell::new(Rc::new(WasmEngine::default()));
        static ACTIVE_RENDERS: ActiveRenderRegistry = ActiveRenderRegistry::new();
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

    fn start_cancelable<F>(request_id: u32, fut: F) -> js_sys::Promise
    where
        F: Future<Output = Result<Bytes, WasmError>> + 'static,
    {
        let mapped = async move {
            let bytes = fut.await.map_err(to_js_error)?;
            Ok(JsValue::from(js_sys::Uint8Array::from(bytes.as_ref())))
        };
        match ACTIVE_RENDERS.with(|reg| reg.start(request_id, mapped, to_abort_error)) {
            Ok(cancelable) => future_to_promise(cancelable),
            Err(()) => js_sys::Promise::reject(&to_js_error(WasmError::bad_request(format!(
                "duplicate active render request_id {request_id}"
            )))),
        }
    }

    /// Cancel an in-flight cancelable tile render (`render_tile_with_handle_cancelable` /
    /// `render_zarr_tile_with_handle_cancelable`) by `request_id` (`#1385`, `#1393`, `#1664`).
    ///
    /// Synchronously detaches `request_id` from `ACTIVE_RENDERS` (allowing immediate same-tick
    /// reuse) and drops the Rust render future at its next await point, pruning queued coalescer
    /// ranges, decrementing shared `SpanFlight` refcounts (aborting the HTTP fetch when the last
    /// consumer cancels), and skipping decode/encode CPU work for obsolete tiles.
    #[wasm_bindgen]
    pub fn cancel_render(request_id: u32) -> bool {
        ACTIVE_RENDERS.with(|reg| reg.cancel(request_id))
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
    #[wasm_bindgen(unchecked_return_type = "Promise<Uint8Array>")]
    pub fn render_tile_with_handle_cancelable(
        request_id: u32,
        url: String,
        z: u8,
        x: u32,
        y: u32,
        handle: u32,
    ) -> js_sys::Promise {
        let eng = engine();
        start_cancelable(
            request_id,
            async move { eng.render_tile_with_handle(&url, z, x, y, handle).await },
        )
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
    #[wasm_bindgen(unchecked_return_type = "Promise<Uint8Array>")]
    pub fn render_tile_rgba_with_handle_cancelable(
        request_id: u32,
        url: String,
        z: u8,
        x: u32,
        y: u32,
        handle: u32,
    ) -> js_sys::Promise {
        let eng = engine();
        start_cancelable(request_id, async move {
            eng.render_tile_rgba_with_handle(&url, z, x, y, handle).await
        })
    }

    /// Render a horizontal `K×1` row strip (`min_x..=max_x` at row `y`, `K <= 8`) into one
    /// uncompressed RGBA8 buffer (`(K * 256) * 256 * 4` bytes) (#1932 Workstream 4).
    #[wasm_bindgen(unchecked_return_type = "Promise<Uint8Array>")]
    pub fn render_tile_strip_rgba_with_handle_cancelable(
        request_id: u32,
        url: String,
        z: u8,
        min_x: u32,
        max_x: u32,
        y: u32,
        handle: u32,
    ) -> js_sys::Promise {
        let eng = engine();
        start_cancelable(request_id, async move {
            eng.render_tile_strip_rgba_with_handle(&url, z, min_x, max_x, y, handle)
                .await
        })
    }

    /// Render a 256×256 raw little-endian `f32` tile plane (`262,144` bytes per band) for WebGL2
    /// `R32F` textures or instant client-side re-styling via [`colorize_f32_tile_rgba`].
    #[wasm_bindgen(unchecked_return_type = "Promise<Uint8Array>")]
    pub fn render_tile_f32_with_handle_cancelable(
        request_id: u32,
        url: String,
        z: u8,
        x: u32,
        y: u32,
        handle: u32,
    ) -> js_sys::Promise {
        let eng = engine();
        start_cancelable(request_id, async move {
            eng.render_tile_f32_with_handle(&url, z, x, y, handle).await
        })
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
    #[wasm_bindgen(unchecked_return_type = "Promise<Uint8Array>")]
    pub fn render_zarr_tile_with_handle_cancelable(
        request_id: u32,
        url: String,
        z: u8,
        x: u32,
        y: u32,
        handle: u32,
    ) -> js_sys::Promise {
        let eng = engine();
        start_cancelable(request_id, async move {
            eng.render_zarr_tile_with_handle(&url, z, x, y, handle).await
        })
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
    #[wasm_bindgen(unchecked_return_type = "Promise<Uint8Array>")]
    pub fn render_zarr_tile_rgba_with_handle_cancelable(
        request_id: u32,
        url: String,
        z: u8,
        x: u32,
        y: u32,
        handle: u32,
    ) -> js_sys::Promise {
        let eng = engine();
        start_cancelable(request_id, async move {
            eng.render_zarr_tile_rgba_with_handle(&url, z, x, y, handle)
                .await
        })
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

    /// Export a selected area of a local or remote COG (plain crop preserving native dtype,
    /// derived expression/DEM/SAR product, or multi-scene mosaic) as a Cloud Optimized GeoTIFF
    /// (`#1872`).
    #[wasm_bindgen]
    pub async fn export_cog(
        url: String,
        request_json: String,
    ) -> Result<js_sys::Uint8Array, JsValue> {
        let req: CogExportRequest = if request_json.trim().is_empty() {
            CogExportRequest::default()
        } else {
            serde_json::from_str(&request_json).map_err(|e| {
                to_js_error(WasmError::bad_request(format!("invalid request_json: {e}")))
            })?
        };
        let bytes = engine()
            .export_cog(&url, &req)
            .await
            .map_err(to_js_error)?;
        Ok(js_sys::Uint8Array::from(bytes.as_ref()))
    }

    /// Cancelable variant of [`export_cog`] keyed by `request_id`, with optional JS progress
    /// callback `(stage: string, fraction: number) => void` (`#1872`).
    ///
    /// Canceling via `cancel_render(request_id)` aborts in-flight HTTP range fetches and rejects
    /// with `AbortError` (`code = "ABORTED"`), leaving no partial download.
    #[wasm_bindgen(unchecked_return_type = "Promise<Uint8Array>")]
    pub fn export_cog_cancelable(
        request_id: u32,
        url: String,
        request_json: String,
        on_progress: Option<js_sys::Function>,
    ) -> js_sys::Promise {
        let req: CogExportRequest = if request_json.trim().is_empty() {
            CogExportRequest::default()
        } else {
            match serde_json::from_str(&request_json) {
                Ok(r) => r,
                Err(e) => {
                    return js_sys::Promise::reject(&to_js_error(WasmError::bad_request(format!(
                        "invalid request_json: {e}"
                    ))));
                }
            }
        };
        let eng = engine();
        start_cancelable(request_id, async move {
            eng.export_cog_with_progress(&url, &req, |stage, frac| {
                if let Some(ref cb) = on_progress {
                    let _ = cb.call2(
                        &JsValue::NULL,
                        &JsValue::from_str(stage),
                        &JsValue::from_f64(f64::from(frac)),
                    );
                }
            })
            .await
        })
    }

    /// Encode an already-computed in-browser raster buffer (CHW little-endian bytes from a
    /// `TypedArray`, optional 1-byte-per-pixel validity mask) into a lossless, tiled Cloud
    /// Optimized GeoTIFF with internal overviews (`#1872`).
    #[wasm_bindgen]
    pub fn encode_cog(
        data: &[u8],
        mask: Option<Vec<u8>>,
        spec_json: String,
    ) -> Result<js_sys::Uint8Array, JsValue> {
        let spec: EncodeCogSpec = serde_json::from_str(&spec_json).map_err(|e| {
            to_js_error(WasmError::bad_request(format!("invalid spec_json: {e}")))
        })?;
        let bytes = encode_cog_buffer(data, mask.as_deref(), &spec).map_err(to_js_error)?;
        Ok(js_sys::Uint8Array::from(bytes.as_ref()))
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
    drop_render_options, drop_zarr_options, encode_cog, export_cog, export_cog_cancelable,
    open_cog, open_zarr, register_local_cog, register_local_file, render_tile,
    render_tile_f32_with_handle_cancelable, render_tile_rgba, render_tile_rgba_with_handle,
    render_tile_rgba_with_handle_cancelable, render_tile_with_handle,
    render_tile_with_handle_cancelable, render_zarr_tile, render_zarr_tile_rgba,
    render_zarr_tile_rgba_with_handle, render_zarr_tile_rgba_with_handle_cancelable,
    render_zarr_tile_with_handle, render_zarr_tile_with_handle_cancelable, set_block_cache_bytes,
    set_compressed_range_cache_bytes, set_range_coalescer_config, set_range_coalescer_streaming,
    set_zarr_latest_ttl_ms,
};

#[cfg(test)]
mod cancel_registry_tests {
    use std::future::Future;
    use std::task::{Context, Poll, Waker};

    use crate::cancel_registry::ActiveRenderRegistry;

    #[test]
    fn immediate_cancel_same_tick_reuse_and_cancel_biased_select_1664() {
        let reg = ActiveRenderRegistry::new();
        let mut cx = Context::from_waker(Waker::noop());

        // 1. Synchronous registration: cancel BEFORE first poll must return true and abort.
        let mut f_imm = Box::pin(
            reg.start(1, futures_util::future::pending::<Result<u32, &'static str>>(), || "aborted")
                .expect("initial registration must succeed"),
        );
        assert_eq!(reg.active_len(), 1);
        assert!(reg.cancel(1), "cancel before first poll must succeed");
        assert!(!reg.cancel(1), "second cancel for same id must return false");
        assert_eq!(reg.active_len(), 0);
        assert_eq!(f_imm.as_mut().poll(&mut cx), Poll::Ready(Err("aborted")));
        drop(f_imm);

        // 2. Same-tick request_id reuse after cancel, BEFORE repolling the old future.
        let mut f1 = Box::pin(
            reg.start(7, futures_util::future::pending::<Result<u32, &'static str>>(), || "aborted")
                .unwrap(),
        );
        assert!(matches!(f1.as_mut().poll(&mut cx), Poll::Pending));
        // Live duplicate must still be rejected.
        assert!(
            reg.start(7, futures_util::future::pending::<Result<u32, &'static str>>(), || "aborted")
                .is_err()
        );
        assert!(reg.cancel(7));
        assert!(!reg.cancel(7));

        // Reuse id 7 immediately without polling f1.
        let mut f2 = Box::pin(
            reg.start(7, futures_util::future::pending::<Result<u32, &'static str>>(), || "aborted")
                .expect("same-tick reuse after cancel must succeed"),
        );
        assert!(matches!(f2.as_mut().poll(&mut cx), Poll::Pending));
        assert_eq!(reg.active_len(), 1);

        // Repoll and drop f1 (runs old CancelGuard::drop): must NOT remove f2.
        assert_eq!(f1.as_mut().poll(&mut cx), Poll::Ready(Err("aborted")));
        drop(f1);
        assert_eq!(reg.active_len(), 1);
        assert!(reg.cancel(7), "f2 must remain registered and cancelable");
        assert_eq!(f2.as_mut().poll(&mut cx), Poll::Ready(Err("aborted")));
        drop(f2);
        assert_eq!(reg.active_len(), 0);

        // 3. Simultaneous readiness: cancel_fut must beat an already-ready render future.
        let mut f_ready = Box::pin(
            reg.start(9, std::future::ready(Ok::<u32, &'static str>(42)), || "aborted")
                .unwrap(),
        );
        assert!(reg.cancel(9));
        assert_eq!(
            f_ready.as_mut().poll(&mut cx),
            Poll::Ready(Err("aborted")),
            "cancelled render must reject with abort even when inner future is ready"
        );
        drop(f_ready);
        assert_eq!(reg.active_len(), 0);
    }
}
