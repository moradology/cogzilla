//! Serverless browser/WASM Cloud Optimized GeoTIFF & Zarr tile renderer powered by
//! `cogzilla-tiler<WasmByteStore>`.
//!
//! Fetches COG headers, tile byte ranges, and Zarr v2/v3 chunks directly from CORS-enabled
//! cloud buckets via the browser `fetch()` API (or in-memory `local://` files dropped onto
//! the page), and routes all decoding, overview selection, algorithm dispatch, mosaic
//! compositing, and PNG encoding through `cogzilla-tiler`.

#![forbid(unsafe_code)]

pub mod batch;
pub mod coalescer;
pub mod engine;
#[cfg(feature = "export-cog")]
pub mod export;
pub mod options;
pub mod range_cache;
pub mod store;
pub mod tile_view;

pub use batch::{
    BATCH_TILE_BAD_REQUEST, BATCH_TILE_INTERNAL, BATCH_TILE_IO_ERROR, BATCH_TILE_NOT_FOUND,
    BATCH_TILE_OK, BATCH_TILE_OUTPUT_LIMIT_EXCEEDED, BATCH_TILE_UNSUPPORTED, BatchTileFormat,
    DEFAULT_BATCH_CONCURRENCY, MAX_BATCH_OUTPUT_BYTES, MAX_BATCH_TILES, WasmTileBatch,
    classify_batch_error_status, parse_packed_tile_coords,
};
pub use coalescer::CoalescerConfig;
pub use engine::{
    DEFAULT_WASM_BLOCK_CACHE_BYTES, WasmEngine, WasmError, normalize_block_cache_bytes,
};
#[cfg(feature = "zarr")]
pub use engine::DEFAULT_ZARR_LATEST_TTL;
#[cfg(feature = "export-cog")]
pub use export::{
    CogExportRequest, CogWriteOptions, DEFAULT_MAX_EXPORT_PIXELS, EncodeCogSpec,
    HARD_MAX_EXPORT_PIXELS, encode_cog_buffer,
};
pub use range_cache::{CompressedRangeCache, DEFAULT_COMPRESSED_RANGE_CACHE_BYTES};
pub use options::{
    CogMetadata, RenderOptions, WasmCacheStats, build_dem_params, build_render_plan,
    parse_colormap, parse_resample, resolve_render_style, resolve_tile_geobox,
    resolve_tile_geobox_with_tms, resolve_tms_def,
};
#[cfg(feature = "zarr")]
pub use options::{ParsedWasmZarrSel, ZarrMetadata, ZarrRenderOptions, split_zarr_sel_shorthands};
#[cfg(feature = "mosaic")]
pub use options::parse_pixel_selection;
pub use store::{StoreTelemetrySnapshot, WasmByteStore};
pub use tile_view::{WasmTileView, align_bytes_4};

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
    use std::cell::{Cell, RefCell};
    use std::future::Future;
    use std::pin::Pin;
    use std::rc::Rc;
    use std::task::{Context, Poll, Waker};

    use futures_util::future::{Either, poll_fn, select};
    use futures_util::pin_mut;
    use rustc_hash::FxHashMap;

    thread_local! {
        static POLLING_CANCELABLE: Cell<bool> = const { Cell::new(false) };
    }

    /// Returns `true` iff the current synchronous `Future::poll` frame belongs to a render
    /// registered in [`ActiveRenderRegistry`].
    #[cfg(target_arch = "wasm32")]
    #[inline]
    pub(crate) fn is_polling_cancelable() -> bool {
        POLLING_CANCELABLE.with(Cell::get)
    }

    struct CancelablePollScope {
        prev: bool,
    }

    impl CancelablePollScope {
        #[inline]
        fn enter() -> Self {
            let prev = POLLING_CANCELABLE.with(|c| c.replace(true));
            Self { prev }
        }
    }

    impl Drop for CancelablePollScope {
        #[inline]
        fn drop(&mut self) {
            POLLING_CANCELABLE.with(|c| c.set(self.prev));
        }
    }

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
                let scoped_fut = poll_fn(|cx| {
                    let _scope = CancelablePollScope::enter();
                    fut.as_mut().poll(cx)
                });
                pin_mut!(scoped_fut);
                // Poll cancellation FIRST so if cancellation and render completion are both ready
                // on the same resumption tick, cancellation always wins (#1664).
                match select(cancel_fut, scoped_fut).await {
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

    use crate::batch::{BatchTileFormat, snapshot_js_tile_coords};
    use crate::cancel_registry::ActiveRenderRegistry;
    use crate::tile_view::WasmTileView;
    use crate::{RenderOptions, WasmEngine, WasmError};
    #[cfg(feature = "export-cog")]
    use crate::{CogExportRequest, EncodeCogSpec, encode_cog_buffer};
    #[cfg(feature = "zarr")]
    use crate::ZarrRenderOptions;

    #[cfg(any(feature = "zarr", feature = "export-cog", feature = "zonal", feature = "parquet"))]
    #[cfg_attr(feature = "wasm-split", path = "split_points.rs")]
    #[cfg_attr(not(feature = "wasm-split"), path = "operations.rs")]
    mod feature_ops;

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
        start_cancelable_js(request_id, mapped)
    }

    fn start_cancelable_view<F>(
        request_id: u32,
        format: BatchTileFormat,
        width: u32,
        height: u32,
        fut: F,
    ) -> js_sys::Promise
    where
        F: Future<Output = Result<Bytes, WasmError>> + 'static,
    {
        let mapped = async move {
            let bytes = fut.await.map_err(to_js_error)?;
            Ok(JsValue::from(WasmTileView::with_format(
                bytes, format, width, height,
            )))
        };
        start_cancelable_js(request_id, mapped)
    }

    fn start_cancelable_js(
        request_id: u32,
        fut: impl Future<Output = Result<JsValue, JsValue>> + 'static,
    ) -> js_sys::Promise {
        match ACTIVE_RENDERS.with(|reg| reg.start(request_id, fut, to_abort_error)) {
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
            #[cfg(feature = "zarr")]
            let latest_ttl = cell.borrow().zarr_latest_ttl();
            cell.borrow().clear_caches();
            let store = crate::WasmByteStore::new();
            store.set_cog_latest_ttl(cell.borrow().ctx.store.cog_latest_ttl());
            store.set_coalescer_config(cfg);
            store.set_compressed_range_cache_bytes(rc_bytes);
            let engine = WasmEngine::with_block_cache_bytes(store, budget);
            #[cfg(feature = "zarr")]
            let engine = engine.with_zarr_latest_ttl(latest_ttl);
            *cell.borrow_mut() = Rc::new(engine);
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

    fn parse_json_or_default<T: Default + serde::de::DeserializeOwned>(
        raw: &str,
        label: &str,
    ) -> Result<T, JsValue> {
        if raw.trim().is_empty() {
            Ok(T::default())
        } else {
            serde_json::from_str(raw).map_err(|e| {
                to_js_error(WasmError::bad_request(format!("invalid {label}: {e}")))
            })
        }
    }

    macro_rules! wasm_tile_json_export {
        ($(#[$meta:meta])* $fn_name:ident, $opts_ty:ty, $method:ident) => {
            $(#[$meta])*
            #[wasm_bindgen]
            pub async fn $fn_name(
                url: String,
                z: u8,
                x: u32,
                y: u32,
                options_json: String,
            ) -> Result<js_sys::Uint8Array, JsValue> {
                let opts: $opts_ty = parse_json_or_default(&options_json, "options_json")?;
                let bytes = engine().$method(&url, z, x, y, &opts).await.map_err(to_js_error)?;
                Ok(js_sys::Uint8Array::from(bytes.as_ref()))
            }
        };
    }

    macro_rules! wasm_tile_handle_exports {
        ($(#[$meta:meta])* $fn_name:ident, $cancel_name:ident, $method:ident) => {
            $(#[$meta])*
            #[wasm_bindgen]
            pub async fn $fn_name(
                url: String,
                z: u8,
                x: u32,
                y: u32,
                handle: u32,
            ) -> Result<js_sys::Uint8Array, JsValue> {
                let bytes = engine().$method(&url, z, x, y, handle).await.map_err(to_js_error)?;
                Ok(js_sys::Uint8Array::from(bytes.as_ref()))
            }

            #[wasm_bindgen(unchecked_return_type = "Promise<Uint8Array>")]
            pub fn $cancel_name(
                request_id: u32,
                url: String,
                z: u8,
                x: u32,
                y: u32,
                handle: u32,
            ) -> js_sys::Promise {
                let eng = engine();
                start_cancelable(request_id, async move {
                    eng.$method(&url, z, x, y, handle).await
                })
            }
        };
    }

    /// Open a remote (CORS-enabled) or registered local COG and return its bounds & metadata.
    #[wasm_bindgen]
    pub async fn open_cog(url: String) -> Result<JsValue, JsValue> {
        let meta = engine().open_cog(&url).await.map_err(to_js_error)?;
        serialize_to_js(&meta)
    }

    wasm_tile_json_export!(
        /// Render a 256×256 PNG tile directly in the browser (single-COG, multi-COG expression,
        /// DEM/SAR algorithms, or multi-scene mosaic).
        render_tile, RenderOptions, render_tile
    );

    /// Open a Zarr v2/v3 dataset and return its bounds, zoom range, dimensions, and time info.
    #[cfg(feature = "zarr")]
    #[wasm_bindgen]
    pub async fn open_zarr(
        url: String,
        variable: String,
        sel_json: String,
    ) -> Result<JsValue, JsValue> {
        feature_ops::zarr_op(engine(), url, ZarrOp::Open(variable, sel_json)).await
    }

    #[cfg(feature = "zarr")]
    #[wasm_bindgen]
    pub async fn render_zarr_tile(
        url: String,
        z: u8,
        x: u32,
        y: u32,
        options_json: String,
    ) -> Result<js_sys::Uint8Array, JsValue> {
        feature_ops::zarr_op(
            engine(),
            url,
            ZarrOp::Tile {
                z,
                x,
                y,
                options: ZarrOptions::Json(options_json),
                rgba: false,
                as_view: false,
            },
        )
        .await
        .map(JsCast::unchecked_into)
    }

    /// Pre-parse and validate `RenderOptions` JSON once per layer, returning an integer handle
    /// for use with [`render_tile_with_handle`] to avoid per-tile JSON deserialization.
    #[wasm_bindgen]
    pub fn compile_render_options(options_json: String) -> Result<u32, JsValue> {
        let opts: RenderOptions = parse_json_or_default(&options_json, "options_json")?;
        engine().compile_render_options(opts).map_err(to_js_error)
    }

    /// Release a handle previously created by [`compile_render_options`].
    #[wasm_bindgen]
    pub fn drop_render_options(handle: u32) {
        engine().drop_render_options(handle);
    }

    wasm_tile_handle_exports!(
        /// Render a 256×256 PNG tile using a pre-compiled handle from [`compile_render_options`].
        render_tile_with_handle, render_tile_with_handle_cancelable, render_tile_with_handle
    );

    wasm_tile_json_export!(
        /// Render a 256×256 uncompressed RGBA8 tile (`262,144` bytes) for zero-PNG Canvas2D / WebGL upload.
        render_tile_rgba, RenderOptions, render_tile_rgba
    );

    wasm_tile_handle_exports!(
        /// Render a 256×256 uncompressed RGBA8 tile (`262,144` bytes) using a pre-compiled handle from
        /// [`compile_render_options`].
        render_tile_rgba_with_handle, render_tile_rgba_with_handle_cancelable, render_tile_rgba_with_handle
    );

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

    /// Zero-copy variant of [`render_tile_with_handle`] returning a [`WasmTileView`] pinned in
    /// WASM linear memory until `.free()` (`#1323`).
    #[wasm_bindgen]
    pub async fn render_tile_view_with_handle(
        url: String,
        z: u8,
        x: u32,
        y: u32,
        handle: u32,
    ) -> Result<WasmTileView, JsValue> {
        let bytes = engine()
            .render_tile_with_handle(&url, z, x, y, handle)
            .await
            .map_err(to_js_error)?;
        Ok(WasmTileView::new_png(bytes))
    }

    /// Cancelable zero-copy variant of [`render_tile_view_with_handle`] keyed by `request_id`
    /// (`#1323`, `#1664`).
    #[wasm_bindgen(unchecked_return_type = "Promise<WasmTileView>")]
    pub fn render_tile_view_with_handle_cancelable(
        request_id: u32,
        url: String,
        z: u8,
        x: u32,
        y: u32,
        handle: u32,
    ) -> js_sys::Promise {
        let eng = engine();
        start_cancelable_view(request_id, BatchTileFormat::Png, 256, 256, async move {
            eng.render_tile_with_handle(&url, z, x, y, handle).await
        })
    }

    /// Zero-copy variant of [`render_tile_rgba_with_handle`] returning a [`WasmTileView`] pinned
    /// in WASM linear memory (`262,144` bytes) for zero-copy WebGL `texImage2D` or Canvas2D
    /// `ImageData` consumption (`#1323`).
    #[wasm_bindgen]
    pub async fn render_tile_rgba_view_with_handle(
        url: String,
        z: u8,
        x: u32,
        y: u32,
        handle: u32,
    ) -> Result<WasmTileView, JsValue> {
        let bytes = engine()
            .render_tile_rgba_with_handle(&url, z, x, y, handle)
            .await
            .map_err(to_js_error)?;
        Ok(WasmTileView::new(bytes))
    }

    /// Cancelable zero-copy variant of [`render_tile_rgba_view_with_handle`] keyed by `request_id`
    /// (`#1323`, `#1664`).
    #[wasm_bindgen(unchecked_return_type = "Promise<WasmTileView>")]
    pub fn render_tile_rgba_view_with_handle_cancelable(
        request_id: u32,
        url: String,
        z: u8,
        x: u32,
        y: u32,
        handle: u32,
    ) -> js_sys::Promise {
        let eng = engine();
        start_cancelable_view(request_id, BatchTileFormat::Rgba, 256, 256, async move {
            eng.render_tile_rgba_with_handle(&url, z, x, y, handle)
                .await
        })
    }

    /// Zero-copy variant of [`render_tile_strip_rgba_with_handle_cancelable`] returning a pinned
    /// [`WasmTileView`] (`(K * 256) * 256 * 4` bytes) (`#1323`, `#1932`).
    #[wasm_bindgen(unchecked_return_type = "Promise<WasmTileView>")]
    pub fn render_tile_strip_rgba_view_with_handle_cancelable(
        request_id: u32,
        url: String,
        z: u8,
        min_x: u32,
        max_x: u32,
        y: u32,
        handle: u32,
    ) -> js_sys::Promise {
        let eng = engine();
        let strip_w = max_x
            .saturating_sub(min_x)
            .saturating_add(1)
            .saturating_mul(256);
        start_cancelable_view(request_id, BatchTileFormat::Rgba, strip_w, 256, async move {
            eng.render_tile_strip_rgba_with_handle(&url, z, min_x, max_x, y, handle)
                .await
        })
    }

    /// Render a 4-byte-aligned 256×256 raw little-endian `f32` tile plane as a zero-copy
    /// [`WasmTileView`] (consumable via `view.as_f32_view()` for WebGL2 `R32F` upload; `#1323`).
    #[wasm_bindgen]
    pub async fn render_tile_f32_view_with_handle(
        url: String,
        z: u8,
        x: u32,
        y: u32,
        handle: u32,
    ) -> Result<WasmTileView, JsValue> {
        let bytes = engine()
            .render_tile_f32_with_handle(&url, z, x, y, handle)
            .await
            .map_err(to_js_error)?;
        Ok(WasmTileView::new_f32(bytes))
    }

    /// Cancelable zero-copy variant of [`render_tile_f32_view_with_handle`] keyed by `request_id`
    /// (`#1323`, `#1664`).
    #[wasm_bindgen(unchecked_return_type = "Promise<WasmTileView>")]
    pub fn render_tile_f32_view_with_handle_cancelable(
        request_id: u32,
        url: String,
        z: u8,
        x: u32,
        y: u32,
        handle: u32,
    ) -> js_sys::Promise {
        let eng = engine();
        start_cancelable_view(request_id, BatchTileFormat::F32, 256, 256, async move {
            eng.render_tile_f32_with_handle(&url, z, x, y, handle).await
        })
    }

    /// Render a batch of packed `[z0, x0, y0, z1, x1, y1, ...]` viewport tiles using a compiled
    /// option handle and format (`"png"`, `"rgba"`, or `"f32"`), returning a single pinned
    /// [`WasmTileBatch`] (`#1323`).
    ///
    /// Snapshots `coords` synchronously before returning the `Promise` so caller-side mutations
    /// to the `Uint32Array` after calling this function never alter the in-flight batch.
    #[wasm_bindgen(unchecked_return_type = "Promise<WasmTileBatch>")]
    pub fn render_tiles_batch_with_handle(
        url: String,
        coords: js_sys::Uint32Array,
        handle: u32,
        format: String,
    ) -> js_sys::Promise {
        let parsed_inputs =
            snapshot_js_tile_coords(&coords).and_then(|c| Ok((c, BatchTileFormat::parse(&format)?)));
        let eng = engine();
        future_to_promise(async move {
            let (triples, fmt) = parsed_inputs.map_err(to_js_error)?;
            let batch = eng
                .render_tiles_batch_with_handle(&url, &triples, handle, fmt)
                .await
                .map_err(to_js_error)?;
            Ok(JsValue::from(batch))
        })
    }

    /// Cancelable variant of [`render_tiles_batch_with_handle`] keyed by `request_id` (`#1323`,
    /// `#1664`).
    ///
    /// Synchronously snapshots `coords` before yielding and registers `request_id` so
    /// `cancel_render(request_id)` aborts all in-flight batch tile futures and rejects with
    /// `AbortError` (`code = "ABORTED"`).
    #[wasm_bindgen(unchecked_return_type = "Promise<WasmTileBatch>")]
    pub fn render_tiles_batch_with_handle_cancelable(
        request_id: u32,
        url: String,
        coords: js_sys::Uint32Array,
        handle: u32,
        format: String,
    ) -> js_sys::Promise {
        let parsed_inputs =
            snapshot_js_tile_coords(&coords).and_then(|c| Ok((c, BatchTileFormat::parse(&format)?)));
        let eng = engine();
        start_cancelable_js(request_id, async move {
            let (triples, fmt) = parsed_inputs.map_err(to_js_error)?;
            let batch = eng
                .render_tiles_batch_with_handle(&url, &triples, handle, fmt)
                .await
                .map_err(to_js_error)?;
            Ok(JsValue::from(batch))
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
    #[cfg(feature = "zarr")]
    #[wasm_bindgen]
    pub fn compile_zarr_options(options_json: String) -> Result<u32, JsValue> {
        let opts: ZarrRenderOptions = parse_json_or_default(&options_json, "options_json")?;
        engine().compile_zarr_options(opts).map_err(to_js_error)
    }

    /// Release a handle previously created by [`compile_zarr_options`].
    #[cfg(feature = "zarr")]
    #[wasm_bindgen]
    pub fn drop_zarr_options(handle: u32) {
        engine().drop_zarr_options(handle);
    }

    /// Render a 256×256 PNG Zarr tile using a pre-compiled handle from [`compile_zarr_options`].
    #[cfg(feature = "zarr")]
    #[wasm_bindgen]
    pub async fn render_zarr_tile_with_handle(
        url: String,
        z: u8,
        x: u32,
        y: u32,
        handle: u32,
    ) -> Result<js_sys::Uint8Array, JsValue> {
        feature_ops::zarr_op(
            engine(),
            url,
            ZarrOp::Tile {
                z,
                x,
                y,
                options: ZarrOptions::Handle(handle),
                rgba: false,
                as_view: false,
            },
        )
        .await
        .map(JsCast::unchecked_into)
    }

    /// Cancelable variant of [`render_zarr_tile_with_handle`] keyed by `request_id` (`#1385`, `#1393`).
    #[cfg(feature = "zarr")]
    #[wasm_bindgen(unchecked_return_type = "Promise<Uint8Array>")]
    pub fn render_zarr_tile_with_handle_cancelable(
        request_id: u32,
        url: String,
        z: u8,
        x: u32,
        y: u32,
        handle: u32,
    ) -> js_sys::Promise {
        start_cancelable_js(
            request_id,
            feature_ops::zarr_op(
                engine(),
                url,
                ZarrOp::Tile {
                    z,
                    x,
                    y,
                    options: ZarrOptions::Handle(handle),
                    rgba: false,
                    as_view: false,
                },
            ),
        )
    }

    /// Render a 256×256 uncompressed RGBA8 Zarr tile (`262,144` bytes) for zero-PNG Canvas2D / WebGL upload.
    #[cfg(feature = "zarr")]
    #[wasm_bindgen]
    pub async fn render_zarr_tile_rgba(
        url: String,
        z: u8,
        x: u32,
        y: u32,
        options_json: String,
    ) -> Result<js_sys::Uint8Array, JsValue> {
        feature_ops::zarr_op(
            engine(),
            url,
            ZarrOp::Tile {
                z,
                x,
                y,
                options: ZarrOptions::Json(options_json),
                rgba: true,
                as_view: false,
            },
        )
        .await
        .map(JsCast::unchecked_into)
    }

    /// Render a 256×256 uncompressed RGBA8 Zarr tile (`262,144` bytes) using a pre-compiled handle
    /// from [`compile_zarr_options`].
    #[cfg(feature = "zarr")]
    #[wasm_bindgen]
    pub async fn render_zarr_tile_rgba_with_handle(
        url: String,
        z: u8,
        x: u32,
        y: u32,
        handle: u32,
    ) -> Result<js_sys::Uint8Array, JsValue> {
        feature_ops::zarr_op(
            engine(),
            url,
            ZarrOp::Tile {
                z,
                x,
                y,
                options: ZarrOptions::Handle(handle),
                rgba: true,
                as_view: false,
            },
        )
        .await
        .map(JsCast::unchecked_into)
    }

    /// Cancelable variant of [`render_zarr_tile_rgba_with_handle`] keyed by `request_id` (`#1385`, `#1393`, `#1520`).
    #[cfg(feature = "zarr")]
    #[wasm_bindgen(unchecked_return_type = "Promise<Uint8Array>")]
    pub fn render_zarr_tile_rgba_with_handle_cancelable(
        request_id: u32,
        url: String,
        z: u8,
        x: u32,
        y: u32,
        handle: u32,
    ) -> js_sys::Promise {
        start_cancelable_js(
            request_id,
            feature_ops::zarr_op(
                engine(),
                url,
                ZarrOp::Tile {
                    z,
                    x,
                    y,
                    options: ZarrOptions::Handle(handle),
                    rgba: true,
                    as_view: false,
                },
            ),
        )
    }

    /// Zero-copy variant of [`render_zarr_tile_with_handle`] returning a pinned [`WasmTileView`]
    /// (`#1323`).
    #[cfg(feature = "zarr")]
    #[wasm_bindgen(unchecked_return_type = "Promise<WasmTileView>")]
    pub fn render_zarr_tile_view_with_handle(
        url: String,
        z: u8,
        x: u32,
        y: u32,
        handle: u32,
    ) -> js_sys::Promise {
        future_to_promise(feature_ops::zarr_op(
            engine(),
            url,
            ZarrOp::Tile {
                z,
                x,
                y,
                options: ZarrOptions::Handle(handle),
                rgba: false,
                as_view: true,
            },
        ))
    }

    /// Cancelable zero-copy variant of [`render_zarr_tile_view_with_handle`] keyed by `request_id`
    /// (`#1323`, `#1664`).
    #[cfg(feature = "zarr")]
    #[wasm_bindgen(unchecked_return_type = "Promise<WasmTileView>")]
    pub fn render_zarr_tile_view_with_handle_cancelable(
        request_id: u32,
        url: String,
        z: u8,
        x: u32,
        y: u32,
        handle: u32,
    ) -> js_sys::Promise {
        start_cancelable_js(
            request_id,
            feature_ops::zarr_op(
                engine(),
                url,
                ZarrOp::Tile {
                    z,
                    x,
                    y,
                    options: ZarrOptions::Handle(handle),
                    rgba: false,
                    as_view: true,
                },
            ),
        )
    }

    /// Zero-copy variant of [`render_zarr_tile_rgba_with_handle`] returning a pinned
    /// [`WasmTileView`] (`262,144` bytes) (`#1323`).
    #[cfg(feature = "zarr")]
    #[wasm_bindgen(unchecked_return_type = "Promise<WasmTileView>")]
    pub fn render_zarr_tile_rgba_view_with_handle(
        url: String,
        z: u8,
        x: u32,
        y: u32,
        handle: u32,
    ) -> js_sys::Promise {
        future_to_promise(feature_ops::zarr_op(
            engine(),
            url,
            ZarrOp::Tile {
                z,
                x,
                y,
                options: ZarrOptions::Handle(handle),
                rgba: true,
                as_view: true,
            },
        ))
    }

    /// Cancelable zero-copy variant of [`render_zarr_tile_rgba_view_with_handle`] keyed by
    /// `request_id` (`#1323`, `#1664`).
    #[cfg(feature = "zarr")]
    #[wasm_bindgen(unchecked_return_type = "Promise<WasmTileView>")]
    pub fn render_zarr_tile_rgba_view_with_handle_cancelable(
        request_id: u32,
        url: String,
        z: u8,
        x: u32,
        y: u32,
        handle: u32,
    ) -> js_sys::Promise {
        start_cancelable_js(
            request_id,
            feature_ops::zarr_op(
                engine(),
                url,
                ZarrOp::Tile {
                    z,
                    x,
                    y,
                    options: ZarrOptions::Handle(handle),
                    rgba: true,
                    as_view: true,
                },
            ),
        )
    }

    /// Render a batch of packed `[z0, x0, y0, z1, x1, y1, ...]` Zarr viewport tiles using a
    /// compiled Zarr option handle and format (`"png"`, `"rgba"`, or `"f32"`), returning a single
    /// pinned [`WasmTileBatch`] (`#1323`).
    #[cfg(feature = "zarr")]
    #[wasm_bindgen(unchecked_return_type = "Promise<WasmTileBatch>")]
    pub fn render_zarr_tiles_batch_with_handle(
        url: String,
        coords: js_sys::Uint32Array,
        handle: u32,
        format: String,
    ) -> js_sys::Promise {
        let parsed_inputs =
            snapshot_js_tile_coords(&coords).and_then(|c| Ok((c, BatchTileFormat::parse(&format)?)));
        future_to_promise(feature_ops::zarr_op(
            engine(),
            url,
            ZarrOp::Batch {
                parsed_inputs,
                handle,
            },
        ))
    }

    /// Cancelable variant of [`render_zarr_tiles_batch_with_handle`] keyed by `request_id`
    /// (`#1323`, `#1664`).
    #[cfg(feature = "zarr")]
    #[wasm_bindgen(unchecked_return_type = "Promise<WasmTileBatch>")]
    pub fn render_zarr_tiles_batch_with_handle_cancelable(
        request_id: u32,
        url: String,
        coords: js_sys::Uint32Array,
        handle: u32,
        format: String,
    ) -> js_sys::Promise {
        let parsed_inputs =
            snapshot_js_tile_coords(&coords).and_then(|c| Ok((c, BatchTileFormat::parse(&format)?)));
        start_cancelable_js(
            request_id,
            feature_ops::zarr_op(
                engine(),
                url,
                ZarrOp::Batch {
                    parsed_inputs,
                    handle,
                },
            ),
        )
    }

    /// Configure how long a cacheable HTTP COG can serve warm tiles between probes.
    #[wasm_bindgen]
    pub fn set_cog_latest_ttl_ms(ms: u32) {
        engine()
            .ctx
            .store
            .set_cog_latest_ttl(std::time::Duration::from_millis(ms.into()));
    }

    /// Configure the freshness TTL (in milliseconds) for cached dynamic Zarr selectors
    /// such as `init_time=latest` (defaults to 60,000 ms; `0` revalidates on every call).
    #[cfg(feature = "zarr")]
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
    #[cfg(feature = "export-cog")]
    #[wasm_bindgen]
    pub async fn export_cog(
        url: String,
        request_json: String,
    ) -> Result<js_sys::Uint8Array, JsValue> {
        feature_ops::export_op(engine(), ExportOp::Crop(url, request_json, None)).await
    }

    /// Cancelable variant of [`export_cog`] keyed by `request_id`, with optional JS progress
    /// callback `(stage: string, fraction: number) => void` (`#1872`).
    ///
    /// Canceling via `cancel_render(request_id)` aborts in-flight HTTP range fetches and rejects
    /// with `AbortError` (`code = "ABORTED"`), leaving no partial download.
    #[cfg(feature = "export-cog")]
    #[wasm_bindgen(unchecked_return_type = "Promise<Uint8Array>")]
    pub fn export_cog_cancelable(
        request_id: u32,
        url: String,
        request_json: String,
        on_progress: Option<js_sys::Function>,
    ) -> js_sys::Promise {
        let fut = feature_ops::export_op(engine(), ExportOp::Crop(url, request_json, on_progress));
        start_cancelable_js(request_id, async move { fut.await.map(Into::into) })
    }

    /// Encode an already-computed in-browser raster buffer (CHW little-endian bytes from a
    /// `TypedArray`, optional 1-byte-per-pixel validity mask) into a lossless, tiled Cloud
    /// Optimized GeoTIFF with internal overviews (`#1872`).
    #[cfg(all(feature = "export-cog", not(feature = "wasm-split")))]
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

    /// Load the export chunk and encode a CHW raster into a tiled Cloud Optimized GeoTIFF.
    #[cfg(all(feature = "export-cog", feature = "wasm-split"))]
    #[wasm_bindgen]
    pub async fn encode_cog(
        data: Vec<u8>,
        mask: Option<Vec<u8>>,
        spec_json: String,
    ) -> Result<js_sys::Uint8Array, JsValue> {
        feature_ops::export_op(engine(), ExportOp::Encode(data, mask, spec_json)).await
    }

    #[cfg(feature = "zarr")]
    enum ZarrOptions {
        Json(String),
        Handle(u32),
    }
    #[cfg(feature = "zarr")]
    enum ZarrOp {
        Open(String, String),
        Tile {
            z: u8,
            x: u32,
            y: u32,
            options: ZarrOptions,
            rgba: bool,
            as_view: bool,
        },
        Batch {
            parsed_inputs: Result<(Vec<[u32; 3]>, BatchTileFormat), WasmError>,
            handle: u32,
        },
    }
    #[cfg(feature = "export-cog")]
    enum ExportOp {
        Crop(String, String, Option<js_sys::Function>),
        #[cfg(feature = "wasm-split")]
        Encode(Vec<u8>, Option<Vec<u8>>, String),
    }

    /// Compute coverage-weighted band statistics for a WGS84 GeoJSON polygon.
    /// The optional `max_size` JSON field defaults to 256 samples on the longest axis.
    #[cfg(feature = "zonal")]
    #[wasm_bindgen]
    pub async fn zonal_stats_cog(
        url: String,
        geojson: String,
        options_json: String,
    ) -> Result<JsValue, JsValue> {
        feature_ops::zonal_op(engine(), url, geojson, options_json).await
    }

    /// Return asset hrefs intersecting a WGS84 [west, south, east, north] JSON bbox.
    /// An optional limit caps the number of returned hrefs.
    #[cfg(feature = "parquet")]
    #[wasm_bindgen]
    pub async fn query_geoparquet_catalog(
        url: String,
        bbox_json: String,
        limit: Option<u32>,
    ) -> Result<JsValue, JsValue> {
        feature_ops::parquet_op(engine(), url, bbox_json, limit).await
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
    colorize_f32_tile_png, colorize_f32_tile_rgba, compile_render_options,
    drop_render_options, open_cog, register_local_cog, register_local_file, render_tile,
    render_tile_f32_view_with_handle, render_tile_f32_view_with_handle_cancelable,
    render_tile_f32_with_handle_cancelable, render_tile_rgba,
    render_tile_rgba_view_with_handle, render_tile_rgba_view_with_handle_cancelable,
    render_tile_rgba_with_handle, render_tile_rgba_with_handle_cancelable,
    render_tile_strip_rgba_view_with_handle_cancelable,
    render_tile_strip_rgba_with_handle_cancelable, render_tile_view_with_handle,
    render_tile_view_with_handle_cancelable, render_tile_with_handle,
    render_tile_with_handle_cancelable, render_tiles_batch_with_handle,
    render_tiles_batch_with_handle_cancelable, set_block_cache_bytes,
    set_cog_latest_ttl_ms, set_compressed_range_cache_bytes, set_range_coalescer_config,
    set_range_coalescer_streaming,
};
#[cfg(all(target_arch = "wasm32", feature = "zarr"))]
pub use browser_bindings::{
    compile_zarr_options, drop_zarr_options, open_zarr, render_zarr_tile,
    render_zarr_tile_rgba, render_zarr_tile_rgba_view_with_handle,
    render_zarr_tile_rgba_view_with_handle_cancelable, render_zarr_tile_rgba_with_handle,
    render_zarr_tile_rgba_with_handle_cancelable, render_zarr_tile_view_with_handle,
    render_zarr_tile_view_with_handle_cancelable, render_zarr_tile_with_handle,
    render_zarr_tile_with_handle_cancelable, render_zarr_tiles_batch_with_handle,
    render_zarr_tiles_batch_with_handle_cancelable, set_zarr_latest_ttl_ms,
};
#[cfg(all(target_arch = "wasm32", feature = "export-cog"))]
pub use browser_bindings::{encode_cog, export_cog, export_cog_cancelable};

#[cfg(all(target_arch = "wasm32", feature = "zonal"))]
pub use browser_bindings::zonal_stats_cog;
#[cfg(all(target_arch = "wasm32", feature = "parquet"))]
pub use browser_bindings::query_geoparquet_catalog;

#[cfg(test)]
mod cancel_registry_tests;
