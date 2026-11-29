//! Browser/WASM Zarr v2 & v3 store and tile renderer.
//!
//! Implements [`cogzilla_zarr::ZarrStore`] over the browser `fetch()` API with CORS and
//! in-memory caching for metadata, shard index suffixes, and decoded/raw byte ranges,
//! exposing `open_zarr` and `render_zarr_tile` to JavaScript / MapLibre GL JS.

use cogzilla_kernel::ResampleMode;
use cogzilla_proj::CoordPlan;
use serde::{Deserialize, Serialize};

/// Per-tile Zarr rendering options serialized from JS as JSON.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct ZarrRenderOptions {
    /// Variable name inside the Zarr group (e.g. `temperature_2m`).
    pub variable: String,
    /// Optional dimension selectors (e.g. `["time=latest"]` or `["time=nearest::2026-01-01"]`).
    pub sel: Vec<String>,
    /// Colormap name (`viridis`, `inferno`, `magma`, `rdbu_r`, `coolwarm`, ...).
    pub colormap_name: Option<String>,
    /// Rescale `[min, max]`.
    pub rescale: Option<[f32; 2]>,
    /// Resampling filter (`nearest`, `bilinear`, `cubic`, `lanczos`).
    pub reproject: Option<String>,
}

/// Metadata returned by `open_zarr()` to JS / MapLibre.
#[derive(Debug, Clone, Serialize)]
pub struct ZarrMetadata {
    pub bounds: [f64; 4],
    pub minzoom: u8,
    pub maxzoom: u8,
    pub width: u32,
    pub height: u32,
    pub variable: String,
    pub dtype: String,
    pub time_steps: u64,
    pub selected_time_idx: u64,
}

/// Parse the total byte size from an HTTP `Content-Range` header (e.g. `bytes 100-199/5000` -> `Some(5000)`).
pub fn parse_content_range_total(header: &str) -> Option<u64> {
    let (_, total_str) = header.trim().rsplit_once('/')?;
    if total_str.trim() == "*" {
        return None;
    }
    total_str.trim().parse::<u64>().ok()
}

/// Compute the inclusive-start, exclusive-end pixel window `(x0, y0, x1, y1)` needed to
/// resample a 256×256 Web Mercator tile from a Zarr array of dimensions `(ifd_w, ifd_h)`.
pub fn compute_zarr_pixel_window(
    plan: &CoordPlan<256>,
    resample: ResampleMode,
    ifd_w: u32,
    ifd_h: u32,
) -> (u32, u32, u32, u32) {
    let (src_min_col, src_max_col, src_min_row, src_max_row) = match plan {
        CoordPlan::Separable1D {
            src_min_col,
            src_max_col,
            src_min_row,
            src_max_row,
            ..
        }
        | CoordPlan::Grid2D {
            src_min_col,
            src_max_col,
            src_min_row,
            src_max_row,
            ..
        }
        | CoordPlan::Exact2D {
            src_min_col,
            src_max_col,
            src_min_row,
            src_max_row,
            ..
        } => (*src_min_col, *src_max_col, *src_min_row, *src_max_row),
    };
    let margin = match resample {
        ResampleMode::Nearest => 1,
        ResampleMode::Bilinear => 2,
        ResampleMode::Cubic => 3,
        ResampleMode::Lanczos => 4,
        _ => 3,
    } + 1;
    let x0 = src_min_col.saturating_sub(margin).max(0) as u32;
    let x1 = src_max_col
        .saturating_add(margin)
        .saturating_add(1)
        .clamp(0, ifd_w as i32) as u32;
    let y0 = src_min_row.saturating_sub(margin).max(0) as u32;
    let y1 = src_max_row
        .saturating_add(margin)
        .saturating_add(1)
        .clamp(0, ifd_h as i32) as u32;
    (x0, y0, x1, y1)
}

#[cfg(target_arch = "wasm32")]
pub(crate) mod browser_zarr {
    use super::*;
    use std::cell::RefCell;
    use std::collections::{HashMap, VecDeque};
    use std::sync::Arc;

    use cogzilla_codec::DecodedBand;
    use cogzilla_kernel::{
        BandSource, ColormapName, OutputFormat, SingleBandStyle, empty_tile_bytes,
        render_single_band,
    };
    use cogzilla_proj::{CoordPlan, TileCoord};
    use cogzilla_raster::Affine2D;
    use cogzilla_zarr::hierarchy::BoxFuture;
    use cogzilla_zarr::{
        ArrangedDims, ArrayMeta, CfTimeUnits, ChunkWindow, ZarrCaps, ZarrError, ZarrGeo,
        ZarrHierarchy, ZarrStore, parse_sel_params, read_chunk_window_with_slices_and_caps,
        read_coord_1d_values, resolve_geo, resolve_sel_indices_values, select_variable,
    };
    use wasm_bindgen::JsCast;
    use wasm_bindgen::prelude::*;
    use wasm_bindgen_futures::JsFuture;

    use crate::browser::{
        futures_join_all, record_cache_hit, record_cache_miss, record_remote_bytes,
        record_tile_rendered,
    };
    use crate::{parse_colormap, parse_resample};

    const MAX_CACHED_RANGES: usize = 256;
    const MAX_CACHED_DECODED: usize = 512;
    const MAX_CACHED_OBJECT_BYTES: usize = 2 * 1024 * 1024;

    type DecodedChunkKey = (String, String, Vec<(usize, u64)>, u32, u32);

    struct OpenedZarr {
        store: BrowserZarrStore,
        store_prefix: String,
        meta: ArrayMeta,
        dims: ArrangedDims,
        geo: ZarrGeo,
        crs_to_pixel: Affine2D,
        width: u32,
        height: u32,
        pinned: Vec<(usize, u64)>,
        js_meta: ZarrMetadata,
    }

    #[derive(Default)]
    struct ZarrCacheState {
        hierarchies: HashMap<String, Arc<ZarrHierarchy>>,
        opened: HashMap<(String, String, String), Arc<OpenedZarr>>,
        objects: HashMap<(String, String), Option<Vec<u8>>>,
        sizes: HashMap<(String, String), Option<u64>>,
        suffixes: HashMap<(String, String, u64), Option<(Vec<u8>, u64)>>,
        ranges: HashMap<(String, String, u64, u64), Option<Vec<u8>>>,
        range_order: VecDeque<(String, String, u64, u64)>,
        in_flight_ranges: HashMap<(String, String, u64, u64), js_sys::Promise>,
        in_flight_suffixes: HashMap<(String, String, u64), js_sys::Promise>,
        decoded_chunks: HashMap<DecodedChunkKey, Option<Arc<DecodedBand>>>,
        decoded_order: VecDeque<DecodedChunkKey>,
        in_flight_decoded: HashMap<DecodedChunkKey, js_sys::Promise>,
    }

    thread_local! {
        static ZARR_STATE: RefCell<ZarrCacheState> = RefCell::new(ZarrCacheState::default());
    }

    pub fn cached_zarr_count() -> usize {
        ZARR_STATE.with(|s| s.borrow().opened.len())
    }

    pub fn cached_zarr_ranges() -> usize {
        ZARR_STATE.with(|s| {
            let st = s.borrow();
            st.decoded_chunks.len() + st.ranges.len() + st.suffixes.len() + st.objects.len()
        })
    }

    /// CORS browser `fetch()`-backed [`ZarrStore`].
    ///
    /// Holds only `base_url` (caching lives in `thread_local! ZARR_STATE`), so it is
    /// `Send + Sync` with zero `unsafe`.
    #[derive(Clone)]
    struct BrowserZarrStore {
        base_url: String,
    }

    impl BrowserZarrStore {
        fn new(base_url: &str) -> Self {
            Self {
                base_url: base_url.trim_end_matches('/').to_string(),
            }
        }

        fn key_url(&self, key: &str) -> String {
            let trimmed = key.trim_start_matches('/');
            if trimmed.is_empty() {
                self.base_url.clone()
            } else {
                format!("{}/{}", self.base_url, trimmed)
            }
        }
    }

    async fn fetch_request(
        url: &str,
        method: &str,
        range_header: Option<&str>,
    ) -> Result<web_sys::Response, ZarrError> {
        let opts = web_sys::RequestInit::new();
        opts.set_method(method);
        opts.set_mode(web_sys::RequestMode::Cors);
        if let Some(range) = range_header {
            let headers = web_sys::Headers::new().map_err(|e| ZarrError::Io {
                key: url.to_string(),
                message: format!("Headers::new: {e:?}"),
            })?;
            headers.set("Range", range).map_err(|e| ZarrError::Io {
                key: url.to_string(),
                message: format!("set Range: {e:?}"),
            })?;
            opts.set_headers(&headers);
        }
        let request =
            web_sys::Request::new_with_str_and_init(url, &opts).map_err(|e| ZarrError::Io {
                key: url.to_string(),
                message: format!("Request::new: {e:?}"),
            })?;

        let global = js_sys::global();
        let resp_promise = if let Some(win) = global.dyn_ref::<web_sys::Window>() {
            win.fetch_with_request(&request)
        } else if let Some(worker) = global.dyn_ref::<web_sys::WorkerGlobalScope>() {
            worker.fetch_with_request(&request)
        } else {
            return Err(ZarrError::Io {
                key: url.to_string(),
                message: "no Window or WorkerGlobalScope for fetch".into(),
            });
        };

        let resp_val = JsFuture::from(resp_promise).await.map_err(|e| ZarrError::Io {
            key: url.to_string(),
            message: format!("fetch failed: {e:?}"),
        })?;
        resp_val
            .dyn_into::<web_sys::Response>()
            .map_err(|_| ZarrError::Io {
                key: url.to_string(),
                message: "fetch did not return a Response".into(),
            })
    }

    async fn read_response_bytes(url: &str, resp: &web_sys::Response) -> Result<Vec<u8>, ZarrError> {
        let ab = JsFuture::from(resp.array_buffer().map_err(|e| ZarrError::Io {
            key: url.to_string(),
            message: format!("array_buffer failed: {e:?}"),
        })?)
        .await
        .map_err(|e| ZarrError::Io {
            key: url.to_string(),
            message: format!("array_buffer await failed: {e:?}"),
        })?;
        let bytes = js_sys::Uint8Array::new(&ab).to_vec();
        record_remote_bytes(bytes.len() as u64);
        Ok(bytes)
    }

    impl ZarrStore for BrowserZarrStore {
        fn is_remote_store(&self) -> bool {
            true
        }

        fn get<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
            Box::pin(async move {
                let cache_key = (self.base_url.clone(), key.to_string());
                if let Some(hit) = ZARR_STATE.with(|s| s.borrow().objects.get(&cache_key).cloned()) {
                    record_cache_hit();
                    return Ok(hit);
                }
                record_cache_miss();
                let url = self.key_url(key);
                let resp = fetch_request(&url, "GET", None).await?;
                let status = resp.status();
                if status == 404 {
                    ZARR_STATE.with(|s| {
                        s.borrow_mut().objects.insert(cache_key, None);
                    });
                    return Ok(None);
                }
                if status != 200 {
                    return Err(ZarrError::UpstreamError {
                        key: key.to_string(),
                        detail: format!("HTTP {status} fetching {url}"),
                    });
                }
                let bytes = read_response_bytes(&url, &resp).await?;
                if bytes.len() <= MAX_CACHED_OBJECT_BYTES {
                    ZARR_STATE.with(|s| {
                        s.borrow_mut()
                            .objects
                            .insert(cache_key, Some(bytes.clone()));
                    });
                }
                Ok(Some(bytes))
            })
        }

        fn get_range<'a>(
            &'a self,
            key: &'a str,
            start: u64,
            end: u64,
        ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
            Box::pin(async move {
                if end <= start {
                    return Ok(Some(Vec::new()));
                }
                let cache_key = (self.base_url.clone(), key.to_string(), start, end);
                if let Some(hit) = ZARR_STATE.with(|s| s.borrow().ranges.get(&cache_key).cloned()) {
                    record_cache_hit();
                    return Ok(hit);
                }
                // Coalesce concurrent identical range fetches (single-flight).
                if let Some(existing_p) = ZARR_STATE
                    .with(|s| s.borrow().in_flight_ranges.get(&cache_key).cloned())
                {
                    let _ = JsFuture::from(existing_p).await;
                    if let Some(hit) = ZARR_STATE.with(|s| s.borrow().ranges.get(&cache_key).cloned())
                    {
                        record_cache_hit();
                        return Ok(hit);
                    }
                }

                let url = self.key_url(key);
                let ck_spawn = cache_key.clone();
                let key_owned = key.to_string();
                let p = wasm_bindgen_futures::future_to_promise(async move {
                    record_cache_miss();
                    let range_hdr = format!("bytes={start}-{}", end - 1);
                    let res: Result<Option<Vec<u8>>, ZarrError> = async {
                        let resp = fetch_request(&url, "GET", Some(&range_hdr)).await?;
                        let status = resp.status();
                        if status == 404 {
                            return Ok(None);
                        }
                        if status != 200 && status != 206 {
                            return Err(ZarrError::UpstreamError {
                                key: key_owned.clone(),
                                detail: format!(
                                    "HTTP {status} fetching range {start}..{end} of {url}"
                                ),
                            });
                        }
                        let mut bytes = read_response_bytes(&url, &resp).await?;
                        if status == 200 {
                            let s = usize::try_from(start)
                                .unwrap_or(bytes.len())
                                .min(bytes.len());
                            let e = usize::try_from(end)
                                .unwrap_or(bytes.len())
                                .min(bytes.len());
                            bytes = bytes[s..e].to_vec();
                        }
                        Ok(Some(bytes))
                    }
                    .await;
                    ZARR_STATE.with(|s| {
                        let mut st = s.borrow_mut();
                        st.in_flight_ranges.remove(&ck_spawn);
                        if let Ok(val) = &res
                            && !st.ranges.contains_key(&ck_spawn)
                        {
                            if st.range_order.len() >= MAX_CACHED_RANGES
                                && let Some(old) = st.range_order.pop_front()
                            {
                                st.ranges.remove(&old);
                            }
                            st.range_order.push_back(ck_spawn.clone());
                            st.ranges.insert(ck_spawn.clone(), val.clone());
                        }
                    });
                    match res {
                        Ok(_) => Ok(JsValue::UNDEFINED),
                        Err(e) => Err(JsValue::from_str(&e.to_string())),
                    }
                });
                ZARR_STATE.with(|s| {
                    s.borrow_mut()
                        .in_flight_ranges
                        .insert(cache_key.clone(), p.clone());
                });
                JsFuture::from(p).await.map_err(|e| ZarrError::UpstreamError {
                    key: key.to_string(),
                    detail: format!("{e:?}"),
                })?;
                Ok(ZARR_STATE
                    .with(|s| s.borrow().ranges.get(&cache_key).cloned())
                    .flatten())
            })
        }

        fn size<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<u64>, ZarrError>> {
            Box::pin(async move {
                let cache_key = (self.base_url.clone(), key.to_string());
                if let Some(hit) = ZARR_STATE.with(|s| s.borrow().sizes.get(&cache_key).copied()) {
                    record_cache_hit();
                    return Ok(hit);
                }
                record_cache_miss();
                let url = self.key_url(key);
                let resp = fetch_request(&url, "HEAD", None).await?;
                let status = resp.status();
                if status == 404 {
                    ZARR_STATE.with(|s| {
                        s.borrow_mut().sizes.insert(cache_key, None);
                    });
                    return Ok(None);
                }
                if status != 200 {
                    return Err(ZarrError::UpstreamError {
                        key: key.to_string(),
                        detail: format!("HTTP {status} HEAD {url}"),
                    });
                }
                let len = resp
                    .headers()
                    .get("content-length")
                    .ok()
                    .flatten()
                    .and_then(|v| v.trim().parse::<u64>().ok())
                    .ok_or_else(|| ZarrError::UpstreamError {
                        key: key.to_string(),
                        detail: format!("missing Content-Length on HEAD {url}"),
                    })?;
                ZARR_STATE.with(|s| {
                    s.borrow_mut().sizes.insert(cache_key, Some(len));
                });
                Ok(Some(len))
            })
        }

        fn get_suffix_with_size<'a>(
            &'a self,
            key: &'a str,
            suffix_bytes: u64,
        ) -> BoxFuture<'a, Result<Option<(Vec<u8>, u64)>, ZarrError>> {
            Box::pin(async move {
                let cache_key = (self.base_url.clone(), key.to_string(), suffix_bytes);
                if let Some(hit) = ZARR_STATE.with(|s| s.borrow().suffixes.get(&cache_key).cloned())
                {
                    record_cache_hit();
                    return Ok(hit);
                }
                if let Some(existing_p) = ZARR_STATE
                    .with(|s| s.borrow().in_flight_suffixes.get(&cache_key).cloned())
                {
                    let _ = JsFuture::from(existing_p).await;
                    if let Some(hit) =
                        ZARR_STATE.with(|s| s.borrow().suffixes.get(&cache_key).cloned())
                    {
                        record_cache_hit();
                        return Ok(hit);
                    }
                }
                let store = self.clone();
                let key_owned = key.to_string();
                let ck_spawn = cache_key.clone();
                let p = wasm_bindgen_futures::future_to_promise(async move {
                    record_cache_miss();
                    let url = store.key_url(&key_owned);
                    let range_hdr = format!("bytes=-{suffix_bytes}");
                    let res: Result<Option<(Vec<u8>, u64)>, ZarrError> = async {
                        let resp = fetch_request(&url, "GET", Some(&range_hdr)).await?;
                        let status = resp.status();
                        if status == 404 {
                            return Ok(None);
                        }
                        if status != 200 && status != 206 {
                            return Err(ZarrError::UpstreamError {
                                key: key_owned.clone(),
                                detail: format!(
                                    "HTTP {status} suffix range -{suffix_bytes} of {url}"
                                ),
                            });
                        }
                        let content_range = resp.headers().get("content-range").ok().flatten();
                        let mut bytes = read_response_bytes(&url, &resp).await?;
                        let total_size = if status == 206 {
                            if let Some(total) = content_range
                                .as_deref()
                                .and_then(parse_content_range_total)
                            {
                                total
                            } else {
                                store.size(&key_owned).await?.unwrap_or(bytes.len() as u64)
                            }
                        } else {
                            let total = bytes.len() as u64;
                            let start = total.saturating_sub(suffix_bytes) as usize;
                            bytes = bytes[start..].to_vec();
                            total
                        };
                        Ok(Some((bytes, total_size)))
                    }
                    .await;
                    ZARR_STATE.with(|s| {
                        let mut st = s.borrow_mut();
                        st.in_flight_suffixes.remove(&ck_spawn);
                        if let Ok(val) = &res {
                            st.suffixes.insert(ck_spawn.clone(), val.clone());
                        }
                    });
                    match res {
                        Ok(_) => Ok(JsValue::UNDEFINED),
                        Err(e) => Err(JsValue::from_str(&e.to_string())),
                    }
                });
                ZARR_STATE.with(|s| {
                    s.borrow_mut()
                        .in_flight_suffixes
                        .insert(cache_key.clone(), p.clone());
                });
                JsFuture::from(p).await.map_err(|e| ZarrError::UpstreamError {
                    key: key.to_string(),
                    detail: format!("{e:?}"),
                })?;
                Ok(ZARR_STATE
                    .with(|s| s.borrow().suffixes.get(&cache_key).cloned())
                    .flatten())
            })
        }

        fn get_ranges_for_key<'a>(
            &'a self,
            key: &'a str,
            ranges: &'a [(u64, u64)],
        ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, ZarrError>> {
            Box::pin(async move {
                let mut futs = Vec::with_capacity(ranges.len());
                for &(offset, len) in ranges {
                    let end = offset.checked_add(len).ok_or_else(|| ZarrError::Io {
                        key: key.to_string(),
                        message: format!("range {offset}+{len} overflows u64"),
                    })?;
                    let store = self.clone();
                    let k = key.to_string();
                    futs.push(async move { store.get_range(&k, offset, end).await });
                }
                let results = futures_join_all(futs).await;
                let mut out = Vec::with_capacity(results.len());
                for res in results {
                    out.push(res?);
                }
                Ok(out)
            })
        }
    }

    async fn get_or_open_zarr(
        url: &str,
        variable: &str,
        sel: &[String],
    ) -> Result<Arc<OpenedZarr>, String> {
        let base_url = url.trim_end_matches('/').to_string();
        let sel_key = sel.join("&");
        let cache_key = (base_url.clone(), variable.to_string(), sel_key);
        if let Some(existing) = ZARR_STATE.with(|s| s.borrow().opened.get(&cache_key).cloned()) {
            return Ok(existing);
        }

        let store = BrowserZarrStore::new(&base_url);
        let hierarchy = if let Some(h) =
            ZARR_STATE.with(|s| s.borrow().hierarchies.get(&base_url).cloned())
        {
            h
        } else {
            let h = Arc::new(
                ZarrHierarchy::open(&store)
                    .await
                    .map_err(|e| format!("ZarrHierarchy::open failed: {e}"))?,
            );
            ZARR_STATE.with(|s| {
                s.borrow_mut()
                    .hierarchies
                    .insert(base_url.clone(), Arc::clone(&h));
            });
            h
        };

        let var_opt = if variable.trim().is_empty() {
            None
        } else {
            Some(variable)
        };
        let sel_var = select_variable(&hierarchy, None, var_opt)
            .map_err(|e| format!("select_variable failed: {e}"))?;
        let group = hierarchy
            .group(None)
            .map_err(|e| format!("root group failed: {e}"))?;
        let geo = resolve_geo(&store, &group, sel_var.meta)
            .await
            .map_err(|e| format!("resolve_geo failed: {e}"))?;

        let affine = *geo
            .regular_affine()
            .ok_or_else(|| "Zarr array does not have a regular affine grid".to_string())?;
        let crs_to_pixel = affine
            .invert()
            .ok_or_else(|| "singular Zarr affine transform".to_string())?;
        let width = sel_var.meta.shape[sel_var.dims.x_axis] as u32;
        let height = sel_var.meta.shape[sel_var.dims.y_axis] as u32;

        // Parse explicit `sel` params (excluding `dim=latest` / `dim=first` shorthands).
        let mut latest_dims: Vec<String> = Vec::new();
        let mut first_dims: Vec<String> = Vec::new();
        let mut explicit_sel: Vec<String> = Vec::new();
        for s in sel {
            if let Some((d, v)) = s.split_once('=') {
                if v.trim().eq_ignore_ascii_case("latest") {
                    latest_dims.push(d.trim().to_string());
                    continue;
                }
                if v.trim().eq_ignore_ascii_case("first") {
                    first_dims.push(d.trim().to_string());
                    continue;
                }
            }
            explicit_sel.push(s.clone());
        }
        let specs = parse_sel_params(&explicit_sel)
            .map_err(|e| format!("parse_sel_params failed: {e}"))?;

        let mut pinned: Vec<(usize, u64)> = Vec::new();
        let mut time_steps = 1u64;
        let mut selected_time_idx = 0u64;

        for ns in &sel_var.dims.non_spatial {
            let dim_name = ns.name.as_deref().unwrap_or("");
            let is_lead_time = dim_name.contains("lead");
            let is_time = dim_name.contains("time") && !is_lead_time;
            if is_time {
                time_steps = ns.len;
            }
            let idx = if latest_dims.iter().any(|d| d == dim_name) {
                ns.len.saturating_sub(1)
            } else if first_dims.iter().any(|d| d == dim_name) {
                0
            } else if let Some(spec) = specs.iter().find(|sp| sp.dim == dim_name) {
                if let Some(coord_meta) = group.array(dim_name) {
                    let vals = read_coord_1d_values(&store, &group.child_prefix(dim_name), coord_meta)
                        .await
                        .map_err(|e| format!("read_coord_1d_values({dim_name}) failed: {e}"))?;
                    let cf = CfTimeUnits::from_meta(coord_meta)
                        .map_err(|e| format!("CfTimeUnits({dim_name}) failed: {e}"))?;
                    let idxs = resolve_sel_indices_values(spec, &vals, cf.as_ref())
                        .map_err(|e| format!("resolve_sel_indices({dim_name}) failed: {e}"))?;
                    idxs.first().copied().unwrap_or(0) as u64
                } else {
                    spec.values
                        .first()
                        .and_then(|v| v.parse::<u64>().ok())
                        .unwrap_or(0)
                        .min(ns.len.saturating_sub(1))
                }
            } else if is_time {
                // Default to latest init/analysis timestep when caller didn't pin time.
                ns.len.saturating_sub(1)
            } else {
                0
            };
            if is_time {
                selected_time_idx = idx;
            }
            pinned.push((ns.axis, idx));
        }

        let bounds = geo
            .crs
            .model
            .wgs84_bounds(&affine, None, width, height);
        let (minzoom, maxzoom) =
            geo.crs
                .model
                .web_mercator_zoom_range(&affine, width, height, 256.0);

        let js_meta = ZarrMetadata {
            bounds,
            minzoom,
            maxzoom,
            width,
            height,
            variable: sel_var.name.clone(),
            dtype: sel_var.meta.dtype_label(),
            time_steps,
            selected_time_idx,
        };

        let opened = Arc::new(OpenedZarr {
            store,
            store_prefix: sel_var.store_prefix,
            meta: sel_var.meta.clone(),
            dims: sel_var.dims,
            geo,
            crs_to_pixel,
            width,
            height,
            pinned,
            js_meta,
        });
        ZARR_STATE.with(|s| {
            s.borrow_mut().opened.insert(cache_key, Arc::clone(&opened));
        });
        Ok(opened)
    }

    /// Open a CORS-enabled Zarr v2/v3 store & variable and return its bounds and metadata.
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
        let opened = get_or_open_zarr(&url, &variable, &sel)
            .await
            .map_err(|e| JsValue::from_str(&e))?;
        let json = serde_json::to_string(&opened.js_meta)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        js_sys::JSON::parse(&json)
    }

    /// Render a 256×256 Web Mercator PNG tile directly from a CORS-enabled Zarr v2/v3 store.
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
            serde_json::from_str(&options_json)
                .map_err(|e| JsValue::from_str(&format!("invalid zarr options_json: {e}")))?
        };
        let bytes = render_zarr_tile_inner(&url, TileCoord { z, x, y }, &opts)
            .await
            .map_err(|e| JsValue::from_str(&e))?;
        record_tile_rendered();
        Ok(js_sys::Uint8Array::from(bytes.as_ref()))
    }

    /// Fetch and Blosc/Zstd-decode a single 2-D spatial slice `(tx, ty)` at `oz.pinned`,
    /// caching the tiny decoded `DecodedBand` in RAM and coalescing concurrent tiles via
    /// single-flight Promises so each multi-MB sharded chunk is decompressed at most once.
    async fn get_or_decode_zarr_chunk(
        oz: Arc<OpenedZarr>,
        win: ChunkWindow,
        tx: u32,
        ty: u32,
    ) -> Result<Option<Arc<DecodedBand>>, String> {
        let cache_key: DecodedChunkKey = (
            oz.store.base_url.clone(),
            oz.store_prefix.clone(),
            oz.pinned.clone(),
            tx,
            ty,
        );
        if let Some(hit) = ZARR_STATE.with(|s| s.borrow().decoded_chunks.get(&cache_key).cloned()) {
            record_cache_hit();
            return Ok(hit);
        }
        if let Some(existing_p) =
            ZARR_STATE.with(|s| s.borrow().in_flight_decoded.get(&cache_key).cloned())
        {
            let _ = JsFuture::from(existing_p).await;
            if let Some(hit) =
                ZARR_STATE.with(|s| s.borrow().decoded_chunks.get(&cache_key).cloned())
            {
                record_cache_hit();
                return Ok(hit);
            }
        }

        let ck_spawn = cache_key.clone();
        let px0 = tx.saturating_mul(win.tile_w);
        let py0 = ty.saturating_mul(win.tile_h);
        let px1 = px0.saturating_add(win.tile_w).min(win.ifd_w);
        let py1 = py0.saturating_add(win.tile_h).min(win.ifd_h);

        let p = wasm_bindgen_futures::future_to_promise(async move {
            let res = read_chunk_window_with_slices_and_caps(
                &oz.store,
                &oz.store_prefix,
                &oz.meta,
                &oz.dims,
                &oz.pinned,
                px0,
                py0,
                px1,
                py1,
                4,
                &ZarrCaps::default(),
            )
            .await
            .map(|wb| wb.blocks.into_iter().next().flatten().map(Arc::new));

            ZARR_STATE.with(|s| {
                let mut st = s.borrow_mut();
                st.in_flight_decoded.remove(&ck_spawn);
                if let Ok(val) = &res
                    && !st.decoded_chunks.contains_key(&ck_spawn)
                {
                    if st.decoded_order.len() >= MAX_CACHED_DECODED
                        && let Some(old) = st.decoded_order.pop_front()
                    {
                        st.decoded_chunks.remove(&old);
                    }
                    st.decoded_order.push_back(ck_spawn.clone());
                    st.decoded_chunks.insert(ck_spawn.clone(), val.clone());
                }
            });
            match res {
                Ok(_) => Ok(JsValue::UNDEFINED),
                Err(e) => Err(JsValue::from_str(&format!("read_chunk_window failed: {e}"))),
            }
        });
        ZARR_STATE.with(|s| {
            s.borrow_mut()
                .in_flight_decoded
                .insert(cache_key.clone(), p.clone());
        });
        JsFuture::from(p)
            .await
            .map_err(|e| format!("decode zarr chunk ({tx},{ty}) failed: {e:?}"))?;
        Ok(ZARR_STATE
            .with(|s| s.borrow().decoded_chunks.get(&cache_key).cloned())
            .flatten())
    }

    async fn render_zarr_tile_inner(
        url: &str,
        tile: TileCoord,
        opts: &ZarrRenderOptions,
    ) -> Result<bytes::Bytes, String> {
        let oz = get_or_open_zarr(url, &opts.variable, &opts.sel).await?;
        let resample = parse_resample(opts.reproject.as_deref());
        let Some(plan) = CoordPlan::<256>::build(
            &oz.geo.crs.model,
            &oz.crs_to_pixel,
            None,
            oz.width,
            oz.height,
            tile,
        ) else {
            return Ok(empty_tile_bytes(256, OutputFormat::Png, 1));
        };

        let (wx0, wy0, wx1, wy1) =
            compute_zarr_pixel_window(&plan, resample, oz.width, oz.height);
        if wx0 >= wx1 || wy0 >= wy1 {
            return Ok(empty_tile_bytes(256, OutputFormat::Png, 1));
        }

        let win = ChunkWindow::from_pixel_window_dims(&oz.meta, &oz.dims, wx0, wy0, wx1, wy1)
            .map_err(|e| format!("ChunkWindow failed: {e}"))?;
        if win.grid_w == 0 || win.grid_h == 0 {
            return Ok(empty_tile_bytes(256, OutputFormat::Png, 1));
        }

        let mut futs = Vec::with_capacity((win.grid_w * win.grid_h) as usize);
        for dy in 0..win.grid_h {
            for dx in 0..win.grid_w {
                let tx = win.tx0 + dx;
                let ty = win.ty0 + dy;
                let oz_c = Arc::clone(&oz);
                futs.push(async move { get_or_decode_zarr_chunk(oz_c, win, tx, ty).await });
            }
        }
        let results = futures_join_all(futs).await;
        let mut blocks: Vec<Option<Arc<DecodedBand>>> = Vec::with_capacity(results.len());
        for res in results {
            blocks.push(res?);
        }
        let refs: Vec<Option<&DecodedBand>> = blocks.iter().map(|b| b.as_deref()).collect();
        let mut src = BandSource::new(
            win.ifd_w,
            win.ifd_h,
            win.tile_w,
            win.tile_h,
            win.tx0,
            win.ty0,
            win.grid_w,
            win.grid_h,
            &refs,
        );
        if let Some((scale, offset)) = oz.meta.scale_offset() {
            src = src.with_scale_offset(scale, offset);
        }
        let (rmin, rmax) = opts.rescale.map(|[a, b]| (a, b)).unwrap_or((0.0, 1.0));
        let style = SingleBandStyle {
            rescale_min: rmin,
            rescale_max: rmax,
            colormap: parse_colormap(opts.colormap_name.as_deref(), ColormapName::Viridis),
            resample,
            format: OutputFormat::Png,
        };
        Ok(render_single_band::<256>(&plan, &src, &style))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_content_range_total() {
        assert_eq!(parse_content_range_total("bytes 100-199/5000"), Some(5000));
        assert_eq!(parse_content_range_total("bytes 0-0/1"), Some(1));
        assert_eq!(parse_content_range_total("bytes 0-10/*"), None);
        assert_eq!(parse_content_range_total("invalid"), None);
    }
}
