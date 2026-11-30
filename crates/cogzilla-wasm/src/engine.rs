//! Target-agnostic WASM rendering engine built directly on `cogzilla-tiler<WasmByteStore>`.
//!
//! Routes all COG, multi-COG, mosaic, and Zarr rendering through [`TilerContext`],
//! [`CogReader`], [`MultiCogReader`], [`MosaicReader`], and [`ZarrReader`].

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bytes::Bytes;
use cogzilla_catalog::{InMemoryCatalog, SceneEntry, wgs84_bbox_to_3857};
use cogzilla_io::{IoError, OpenedCog};
use cogzilla_kernel::{ColormapName, OutputFormat};
use cogzilla_tiler::{
    CogReader, DatasetReader, MosaicQuery, MosaicReader, MultiCogReader, RenderPlan, RenderStyle,
    TilerContext, TilerError, TilerOutputFormat, ZarrOpenOpts, ZarrReader,
};
use cogzilla_zarr::{CfTimeUnits, CoordValues, ZarrError, read_coord_1d_values};
use futures_util::future::try_join_all;

use crate::options::{
    CogMetadata, RenderOptions, WasmCacheStats, ZarrMetadata, ZarrRenderOptions, build_render_plan,
    parse_colormap, parse_pixel_selection, parse_resample, resolve_tile_geobox,
    split_zarr_sel_shorthands,
};
use crate::store::WasmByteStore;

/// Structured error returned by [`WasmEngine`] and converted to a JS `Error` with `.code` on
/// `wasm32`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WasmError {
    pub code: &'static str,
    pub message: String,
}

impl WasmError {
    pub const BAD_REQUEST: &'static str = "BAD_REQUEST";
    pub const NOT_FOUND: &'static str = "NOT_FOUND";
    pub const UNSUPPORTED: &'static str = "UNSUPPORTED";
    pub const IO_ERROR: &'static str = "IO_ERROR";
    pub const INTERNAL: &'static str = "INTERNAL";

    pub fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }

    pub fn bad_request(message: impl Into<String>) -> Self {
        Self::new(Self::BAD_REQUEST, message)
    }

    pub fn not_found(message: impl Into<String>) -> Self {
        Self::new(Self::NOT_FOUND, message)
    }

    pub fn unsupported(message: impl Into<String>) -> Self {
        Self::new(Self::UNSUPPORTED, message)
    }

    pub fn io_error(message: impl Into<String>) -> Self {
        Self::new(Self::IO_ERROR, message)
    }

    pub fn internal(message: impl Into<String>) -> Self {
        Self::new(Self::INTERNAL, message)
    }

    fn classify_io(err: &IoError) -> &'static str {
        match err.root() {
            IoError::HttpStatus { status: 404, .. } => Self::NOT_FOUND,
            IoError::Fs(e) if e.kind() == std::io::ErrorKind::NotFound => Self::NOT_FOUND,
            IoError::Unsupported(_) | IoError::RangeNotSupported { .. } => Self::UNSUPPORTED,
            IoError::InvalidUri(_)
            | IoError::InvalidZone(_)
            | IoError::ResponseTooLarge { .. } => Self::BAD_REQUEST,
            _ => Self::IO_ERROR,
        }
    }

    fn classify_zarr(err: &ZarrError) -> &'static str {
        match err {
            ZarrError::NotFound { .. }
            | ZarrError::GroupNotFound { .. }
            | ZarrError::VariableNotFound { .. }
            | ZarrError::MissingChunk { .. } => Self::NOT_FOUND,
            ZarrError::UnsupportedVersion(_)
            | ZarrError::UnsupportedSampleType(_)
            | ZarrError::UnsupportedRank(_)
            | ZarrError::UnsupportedCodec { .. }
            | ZarrError::UnsupportedCrs { .. }
            | ZarrError::UnsupportedCalendar { .. }
            | ZarrError::IrregularGrid { .. } => Self::UNSUPPORTED,
            ZarrError::Io { .. } => Self::IO_ERROR,
            ZarrError::InvalidSelection { .. }
            | ZarrError::InvalidSel { .. }
            | ZarrError::SelOutOfRange { .. }
            | ZarrError::AmbiguousVariable { .. }
            | ZarrError::ChunkTooLarge { .. }
            | ZarrError::NotAZarrStore { .. }
            | ZarrError::Json(_)
            | ZarrError::MissingField { .. }
            | ZarrError::BadField { .. } => Self::BAD_REQUEST,
            _ => Self::INTERNAL,
        }
    }

    fn classify_tiler(err: &TilerError) -> &'static str {
        match err {
            TilerError::Shared(inner) => Self::classify_tiler(inner),
            TilerError::BadRequest(_)
            | TilerError::Tms(_)
            | TilerError::Proj(_)
            | TilerError::PayloadTooLarge(_) => Self::BAD_REQUEST,
            TilerError::NotFound(_) | TilerError::NoContent => Self::NOT_FOUND,
            TilerError::NotImplemented(_) | TilerError::MethodNotAllowed(_) => Self::UNSUPPORTED,
            TilerError::RequestTimeout(_) | TilerError::BadGateway(_) => Self::IO_ERROR,
            TilerError::Io(io) => Self::classify_io(io),
            TilerError::Zarr(z) => Self::classify_zarr(z),
            _ => Self::INTERNAL,
        }
    }
}

impl fmt::Display for WasmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for WasmError {}

impl From<TilerError> for WasmError {
    fn from(err: TilerError) -> Self {
        Self::new(Self::classify_tiler(&err), err.to_string())
    }
}

impl From<IoError> for WasmError {
    fn from(err: IoError) -> Self {
        Self::new(Self::classify_io(&err), err.to_string())
    }
}

impl From<ZarrError> for WasmError {
    fn from(err: ZarrError) -> Self {
        Self::new(Self::classify_zarr(&err), err.to_string())
    }
}

/// Default decoded-block cache budget for browser sessions (64 MiB).
const WASM_BLOCK_CACHE_BYTES: usize = 64 * 1024 * 1024;

#[cfg(target_arch = "wasm32")]
type EngineLock<T> = std::cell::RefCell<T>;
#[cfg(not(target_arch = "wasm32"))]
type EngineLock<T> = std::sync::RwLock<T>;

struct CachedZarr {
    reader: Arc<ZarrReader<WasmByteStore>>,
    meta: ZarrMetadata,
}

#[derive(Default)]
struct EngineTables {
    /// Generation-versioned aliases for `local://` drag-and-drop COGs so re-dropping a file
    /// with the same name cleanly invalidates `TilerContext`'s internal `cog_cache` & block cache.
    local_aliases: HashMap<String, String>,
    local_generations: HashMap<String, u64>,
    opened_cogs: HashSet<String>,
    opened_zarr: HashMap<(String, String, String), Arc<CachedZarr>>,
}

/// Core tile rendering engine shared by the `wasm32` `#[wasm_bindgen]` entrypoints and native
/// host unit/parity tests.
pub struct WasmEngine {
    pub ctx: Arc<TilerContext<WasmByteStore>>,
    tables: EngineLock<EngineTables>,
    tiles_rendered: AtomicU64,
}

impl Default for WasmEngine {
    fn default() -> Self {
        Self::new(WasmByteStore::new())
    }
}

impl WasmEngine {
    pub fn new(store: WasmByteStore) -> Self {
        #[cfg_attr(target_arch = "wasm32", allow(clippy::arc_with_non_send_sync))]
        let ctx = Arc::new(TilerContext::new(store, WASM_BLOCK_CACHE_BYTES));
        #[cfg(target_arch = "wasm32")]
        let tables = std::cell::RefCell::new(EngineTables::default());
        #[cfg(not(target_arch = "wasm32"))]
        let tables = std::sync::RwLock::new(EngineTables::default());
        Self {
            ctx,
            tables,
            tiles_rendered: AtomicU64::new(0),
        }
    }

    fn with_tables<R>(&self, f: impl FnOnce(&EngineTables) -> R) -> R {
        #[cfg(target_arch = "wasm32")]
        {
            f(&self.tables.borrow())
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            f(&self.tables.read().unwrap_or_else(|e| e.into_inner()))
        }
    }

    fn with_tables_mut<R>(&self, f: impl FnOnce(&mut EngineTables) -> R) -> R {
        #[cfg(target_arch = "wasm32")]
        {
            f(&mut self.tables.borrow_mut())
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            f(&mut self.tables.write().unwrap_or_else(|e| e.into_inner()))
        }
    }

    fn resolve_uri(&self, uri: &str) -> String {
        self.with_tables(|t| {
            t.local_aliases
                .get(uri)
                .cloned()
                .unwrap_or_else(|| uri.to_string())
        })
    }

    /// Register an in-memory GeoTIFF byte buffer under a virtual URL (e.g. `local://myfile.tif`),
    /// invalidating any previously cached opened reader/metadata for `name`.
    pub fn register_local_cog(&self, name: String, bytes: Bytes) {
        let (prev_alias, next_alias) = self.with_tables_mut(|t| {
            let generation = t.local_generations.entry(name.clone()).or_insert(0);
            *generation += 1;
            let next = format!("{name}#gen={generation}");
            let prev = t.local_aliases.insert(name.clone(), next.clone());
            t.opened_cogs.remove(&name);
            (prev, next)
        });
        if let Some(old) = prev_alias {
            self.ctx.store.remove_local(&old);
        }
        self.ctx.store.register_local(next_alias, bytes);
    }

    /// Open a remote (CORS-enabled) or registered local COG and return its bounds & metadata.
    pub async fn open_cog(&self, url: &str) -> Result<CogMetadata, WasmError> {
        let resolved = self.resolve_uri(url);
        let reader = CogReader::open(Arc::clone(&self.ctx), &resolved)
            .await
            .map_err(WasmError::from)?;
        self.with_tables_mut(|t| {
            t.opened_cogs.insert(url.to_string());
        });
        let info = reader.info();
        let epsg = reader
            .cog
            .index
            .geo_keys
            .projected_cs_type
            .or(reader.cog.index.geo_keys.geographic_type)
            .unwrap_or(4326);
        Ok(CogMetadata {
            bounds: info.bounds_wgs84,
            minzoom: info.minzoom,
            maxzoom: info.maxzoom,
            width: info.width,
            height: info.height,
            bands: info.band_count,
            dtype: format!("{:?}", info.sample_type),
            epsg,
        })
    }

    /// Render a 256×256 PNG tile for a single COG, multi-COG expression (`ndvi`, `sar_rgb`,
    /// cross-resolution Sentinel-2 math), or multi-scene mosaic (`pixel_selection`).
    pub async fn render_tile(
        &self,
        url: &str,
        z: u8,
        x: u32,
        y: u32,
        opts: &RenderOptions,
    ) -> Result<Bytes, WasmError> {
        let geobox = resolve_tile_geobox(opts.tms.as_deref(), z, x, y, 256)
            .map_err(WasmError::bad_request)?;
        // Validate enum options upfront so typos fail fast before any I/O.
        let pixel_selection = parse_pixel_selection(opts.pixel_selection.as_deref())
            .map_err(WasmError::bad_request)?;
        let _ = parse_resample(opts.reproject.as_deref()).map_err(WasmError::bad_request)?;
        let _ = parse_colormap(opts.colormap_name.as_deref(), ColormapName::Grayscale)
            .map_err(WasmError::bad_request)?;

        // 0. Multi-scene mosaic path (`pixel_selection` + `extra_urls`) via `MosaicReader`.
        if let Some(method) = pixel_selection
            && !opts.extra_urls.is_empty()
        {
            let mut all_urls = Vec::with_capacity(1 + opts.extra_urls.len());
            all_urls.push(url.to_string());
            all_urls.extend(opts.extra_urls.iter().cloned());

            let resolved_urls: Vec<String> =
                all_urls.iter().map(|u| self.resolve_uri(u)).collect();
            let opened_cogs: Vec<Arc<OpenedCog>> = try_join_all(
                resolved_urls
                    .iter()
                    .map(|u| self.ctx.open_cog(u)),
            )
            .await
            .map_err(WasmError::from)?;

            self.with_tables_mut(|t| {
                for u in &all_urls {
                    t.opened_cogs.insert(u.clone());
                }
            });

            let band_count = opened_cogs
                .first()
                .map(|c| c.index.full_res().samples_per_pixel)
                .unwrap_or(3);
            let total = opened_cogs.len();
            let entries: Vec<SceneEntry> = resolved_urls
                .into_iter()
                .zip(opened_cogs.iter())
                .enumerate()
                .map(|(i, (uri, cog))| {
                    let reader = CogReader::from_opened(Arc::clone(&self.ctx), Arc::clone(cog));
                    let bbox_3857 = wgs84_bbox_to_3857(reader.info().bounds_wgs84);
                    SceneEntry {
                        uri,
                        bbox_3857,
                        priority: (total - i) as i64,
                    }
                })
                .collect();

            let catalog = Arc::new(InMemoryCatalog::new(entries));
            let query = MosaicQuery {
                pixel_selection: method,
                max_scenes: total.max(1),
                ..MosaicQuery::default()
            };
            let plan = build_render_plan(opts, band_count, 1).map_err(WasmError::bad_request)?;
            let mosaic = MosaicReader::new(Arc::clone(&self.ctx), catalog, query);
            let out = mosaic
                .render(&geobox, &plan)
                .await
                .map_err(WasmError::from)?;
            self.tiles_rendered.fetch_add(1, Ordering::Relaxed);
            return Ok(out.bytes);
        }

        // 1. Multi-COG expression / `sar_rgb` path (`extra_urls` without `pixel_selection`).
        if !opts.extra_urls.is_empty() {
            let mut all_urls = Vec::with_capacity(1 + opts.extra_urls.len());
            all_urls.push(url.to_string());
            all_urls.extend(opts.extra_urls.iter().cloned());

            let resolved_urls: Vec<String> =
                all_urls.iter().map(|u| self.resolve_uri(u)).collect();
            let cogs: Vec<Arc<OpenedCog>> = try_join_all(
                resolved_urls.iter().map(|u| self.ctx.open_cog(u)),
            )
            .await
            .map_err(WasmError::from)?;

            self.with_tables_mut(|t| {
                for u in &all_urls {
                    t.opened_cogs.insert(u.clone());
                }
            });

            let band_count = cogs
                .first()
                .map(|c| c.index.full_res().samples_per_pixel)
                .unwrap_or(1);
            let plan =
                build_render_plan(opts, band_count, cogs.len()).map_err(WasmError::bad_request)?;
            let out = MultiCogReader::new(Arc::clone(&self.ctx), cogs)
                .render(&geobox, &plan)
                .await
                .map_err(WasmError::from)?;
            self.tiles_rendered.fetch_add(1, Ordering::Relaxed);
            return Ok(out.bytes);
        }

        // 2. Single-COG path via `CogReader::render`.
        let resolved = self.resolve_uri(url);
        let reader = CogReader::open(Arc::clone(&self.ctx), &resolved)
            .await
            .map_err(WasmError::from)?;
        self.with_tables_mut(|t| {
            t.opened_cogs.insert(url.to_string());
        });
        let info = reader.info();
        let plan = build_render_plan(opts, info.band_count, 1).map_err(WasmError::bad_request)?;
        let out = reader
            .render(&geobox, &plan)
            .await
            .map_err(WasmError::from)?;
        self.tiles_rendered.fetch_add(1, Ordering::Relaxed);
        Ok(out.bytes)
    }

    async fn get_or_open_zarr(
        &self,
        url: &str,
        variable: &str,
        sel: &[String],
    ) -> Result<Arc<CachedZarr>, WasmError> {
        let base_url = url.trim_end_matches('/').to_string();
        let var_trimmed = variable.trim().to_string();
        let sel_key = sel.join("&");
        let cache_key = (base_url.clone(), var_trimmed.clone(), sel_key);

        if let Some(existing) = self.with_tables(|t| t.opened_zarr.get(&cache_key).cloned()) {
            return Ok(existing);
        }

        let var_opt = (!var_trimmed.is_empty()).then_some(var_trimmed.as_str());
        let parsed_sel = split_zarr_sel_shorthands(sel);
        let mut resolved_sel = parsed_sel.explicit_sel;

        if !parsed_sel.latest_dims.is_empty() || !parsed_sel.first_dims.is_empty() {
            // Expand WASM `dim=latest` / `dim=first` shorthands to coordinate values and
            // delegate all selector parsing and dimension pinning to `ZarrOpenOpts`.
            let base_reader = ZarrReader::open(
                &self.ctx.store,
                &self.ctx.zarr_caches,
                None,
                Some(Arc::clone(&self.ctx.stats)),
                &base_url,
                var_opt,
                None,
                &ZarrOpenOpts {
                    require_pinned: false,
                    decode_times: true,
                    ..ZarrOpenOpts::default()
                },
            )
            .await
            .map_err(WasmError::from)?;
            let group = base_reader.hierarchy.group(None).map_err(|e| {
                WasmError::new(
                    WasmError::classify_zarr(&e),
                    format!("failed to open Zarr root group: {e}"),
                )
            })?;
            for (dim, is_latest) in parsed_sel
                .latest_dims
                .iter()
                .map(|d| (d.as_str(), true))
                .chain(parsed_sel.first_dims.iter().map(|d| (d.as_str(), false)))
            {
                let coord_meta = group.array(dim).ok_or_else(|| {
                    WasmError::bad_request(format!(
                        "dimension '{dim}' has no 1D coordinate array"
                    ))
                })?;
                let vals = read_coord_1d_values(
                    &base_reader.asset.store,
                    &group.child_prefix(dim),
                    coord_meta,
                )
                .await
                .map_err(|e| {
                    WasmError::new(
                        WasmError::classify_zarr(&e),
                        format!("failed to read coordinate values for dimension '{dim}': {e}"),
                    )
                })?;
                let val_str = match &vals {
                    CoordValues::Numeric(nums) => {
                        let v = if is_latest { nums.last() } else { nums.first() }
                            .copied()
                            .ok_or_else(|| {
                                WasmError::bad_request(format!("coordinate '{dim}' is empty"))
                            })?;
                        match CfTimeUnits::from_meta(coord_meta).map_err(|e| {
                            WasmError::bad_request(format!(
                                "invalid CF time units for coordinate '{dim}': {e}"
                            ))
                        })? {
                            Some(cf) => cf.decode_to_iso(v),
                            None => format!("{v}"),
                        }
                    }
                    CoordValues::String(strs) => {
                        if is_latest { strs.last() } else { strs.first() }
                            .cloned()
                            .ok_or_else(|| {
                                WasmError::bad_request(format!("coordinate '{dim}' is empty"))
                            })?
                    }
                };
                resolved_sel.push(format!("{dim}={val_str}"));
            }
        }

        let open_opts = ZarrOpenOpts {
            sel: resolved_sel,
            require_pinned: true,
            decode_times: true,
            ..ZarrOpenOpts::default()
        };
        let reader = ZarrReader::open(
            &self.ctx.store,
            &self.ctx.zarr_caches,
            None,
            Some(Arc::clone(&self.ctx.stats)),
            &base_url,
            var_opt,
            None,
            &open_opts,
        )
        .await
        .map_err(WasmError::from)?;

        let (time_steps, selected_time_idx) = reader
            .asset
            .dims
            .non_spatial
            .iter()
            .find(|ns| {
                let name = ns.name.as_deref().unwrap_or("");
                name.contains("time") && !name.contains("lead")
            })
            .map(|ns| {
                let idx = reader
                    .asset
                    .pinned
                    .iter()
                    .find(|(axis, _)| *axis == ns.axis)
                    .map(|(_, idx)| *idx)
                    .unwrap_or(0);
                (ns.len, idx)
            })
            .unwrap_or((1, 0));

        let info = reader.info();
        let meta = ZarrMetadata {
            bounds: info.bounds_wgs84,
            minzoom: info.minzoom,
            maxzoom: info.maxzoom,
            width: info.width,
            height: info.height,
            variable: reader.asset.variable.clone(),
            dtype: reader.asset.meta.dtype_label(),
            time_steps,
            selected_time_idx,
        };
        #[cfg_attr(target_arch = "wasm32", allow(clippy::arc_with_non_send_sync))]
        let cached = Arc::new(CachedZarr { reader, meta });
        self.with_tables_mut(|t| {
            t.opened_zarr.insert(cache_key, Arc::clone(&cached));
        });
        Ok(cached)
    }

    /// Open a Zarr v2/v3 dataset and return its bounds, zoom range, dimensions, and time info.
    pub async fn open_zarr(
        &self,
        url: &str,
        variable: &str,
        sel: &[String],
    ) -> Result<ZarrMetadata, WasmError> {
        let opened = self.get_or_open_zarr(url, variable, sel).await?;
        Ok(opened.meta.clone())
    }

    /// Render a 256×256 PNG tile from a Zarr v2/v3 variable via [`ZarrReader::render`].
    pub async fn render_zarr_tile(
        &self,
        url: &str,
        z: u8,
        x: u32,
        y: u32,
        opts: &ZarrRenderOptions,
    ) -> Result<Bytes, WasmError> {
        let geobox = resolve_tile_geobox(opts.tms.as_deref(), z, x, y, 256)
            .map_err(WasmError::bad_request)?;
        let colormap = parse_colormap(opts.colormap_name.as_deref(), ColormapName::Viridis)
            .map_err(WasmError::bad_request)?;
        let resample = parse_resample(opts.reproject.as_deref()).map_err(WasmError::bad_request)?;

        let opened = self.get_or_open_zarr(url, &opts.variable, &opts.sel).await?;
        let default_rescale = (
            opened.reader.asset.valid_min.unwrap_or(0.0) as f32,
            opened.reader.asset.valid_max.unwrap_or(1.0) as f32,
        );
        let rescale = opts
            .rescale
            .map(|[a, b]| (a, b))
            .unwrap_or(default_rescale);
        let mut plan = RenderPlan::new(
            RenderStyle::SingleBand {
                band_1based: 1,
                rescale,
                colormap,
            },
            TilerOutputFormat::Raster(OutputFormat::Png),
        );
        plan.resample = resample;

        let out = opened
            .reader
            .render(&geobox, &plan)
            .await
            .map_err(WasmError::from)?;
        self.tiles_rendered.fetch_add(1, Ordering::Relaxed);
        Ok(out.bytes)
    }

    /// Clear all registered in-memory `local://` COGs and opened-dataset caches.
    pub fn clear_caches(&self) {
        self.ctx.store.clear_local();
        self.with_tables_mut(|t| {
            t.local_aliases.clear();
            t.opened_cogs.clear();
            t.opened_zarr.clear();
        });
    }

    /// Return live client-side cache & fetch telemetry.
    pub fn cache_stats(&self) -> WasmCacheStats {
        let (opened_cogs, opened_zarr) =
            self.with_tables(|t| (t.opened_cogs.len(), t.opened_zarr.len()));
        let store_tel = self.ctx.store.snapshot_telemetry();
        let zarr_stats = self.ctx.zarr_caches.stats();
        let cog_block_bytes = self.ctx.block_cache.exact_ready_bytes();
        let cog_blocks_est = if cog_block_bytes > 0 {
            (cog_block_bytes / (256 * 256)).max(1)
        } else {
            0
        };
        let zarr_cached_est = zarr_stats.hierarchy_cache_entries
            + (zarr_stats.remote_chunk_cache_bytes / (64 * 1024)) as usize
            + usize::from(zarr_stats.remote_chunk_cache_bytes > 0)
            + usize::from(zarr_stats.shard_index_cache_bytes > 0);
        WasmCacheStats {
            opened_cogs: opened_cogs + opened_zarr,
            cached_blocks: cog_blocks_est + zarr_cached_est,
            cache_hits: store_tel.cache_hits + zarr_stats.geo_cache_hits,
            cache_misses: store_tel.cache_misses + zarr_stats.geo_cache_misses,
            remote_bytes_fetched: store_tel.remote_bytes_fetched,
            tiles_rendered: self.tiles_rendered.load(Ordering::Relaxed),
        }
    }
}
