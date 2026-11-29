//! Target-agnostic WASM rendering engine built directly on `cogzilla-tiler<WasmByteStore>`.
//!
//! Routes all COG, multi-COG, mosaic, and Zarr rendering through [`TilerContext`],
//! [`CogReader`], [`MultiCogReader`], [`MosaicReader`], [`ZarrReader`], and
//! `cogzilla_tiler::stac::multi_asset::render_mixed_raster_bbox_with_ortho`.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bytes::Bytes;
use cogzilla_catalog::{InMemoryCatalog, SceneEntry, wgs84_bbox_to_3857};
use cogzilla_io::OpenedCog;
use cogzilla_kernel::{ColormapName, OutputFormat};
use cogzilla_proj::TileCoord;
use cogzilla_tiler::stac::assets::StacRasterAsset;
use cogzilla_tiler::stac::multi_asset::render_mixed_raster_bbox_with_ortho;
use cogzilla_tiler::zarr::ZarrBandSelection;
use cogzilla_tiler::{
    CogReader, DatasetReader, MosaicQuery, MosaicReader, MultiCogReader, OpenedZarrAsset,
    OrthoOptions, RenderPlan, RenderStyle, TileRequest, TilerContext, TilerOutputFormat,
    ZarrOpenOpts, ZarrReader, cogs_share_base_grid,
};
use cogzilla_zarr::{
    CfTimeUnits, parse_sel_params, read_coord_1d_values, resolve_sel_indices_values,
};
use futures_util::future::try_join_all;

use crate::options::{
    CogMetadata, RenderOptions, WasmCacheStats, ZarrMetadata, ZarrRenderOptions, build_render_plan,
    parse_colormap, parse_pixel_selection, parse_resample, render_style_to_band_request,
    resolve_render_style, resolve_tile_geobox, split_zarr_sel_shorthands,
};
use crate::store::WasmByteStore;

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
    pub async fn open_cog(&self, url: &str) -> Result<CogMetadata, String> {
        let resolved = self.resolve_uri(url);
        let reader = CogReader::open(Arc::clone(&self.ctx), &resolved)
            .await
            .map_err(|e| e.to_string())?;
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
    ) -> Result<Bytes, String> {
        let geobox = resolve_tile_geobox(opts.tms.as_deref(), z, x, y, 256)?;

        // 0. Multi-scene mosaic path (`pixel_selection` + `extra_urls`) via `MosaicReader`.
        if let Some(method) = parse_pixel_selection(opts.pixel_selection.as_deref())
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
            .map_err(|e| e.to_string())?;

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
            let plan = build_render_plan(opts, band_count, 1)?;
            let mosaic = MosaicReader::new(Arc::clone(&self.ctx), catalog, query);
            let out = mosaic
                .render(&geobox, &plan)
                .await
                .map_err(|e| e.to_string())?;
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
            .map_err(|e| e.to_string())?;

            self.with_tables_mut(|t| {
                for u in &all_urls {
                    t.opened_cogs.insert(u.clone());
                }
            });

            let band_count = cogs
                .first()
                .map(|c| c.index.full_res().samples_per_pixel)
                .unwrap_or(1);
            let style = resolve_render_style(opts, band_count, cogs.len())?;
            let bands = render_style_to_band_request(&style)?;
            let resample = parse_resample(opts.reproject.as_deref());
            let is_web_mercator = opts
                .tms
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .is_none_or(|id| id.eq_ignore_ascii_case("WebMercatorQuad"));

            let bytes = if is_web_mercator && cogs_share_base_grid(&cogs) {
                let req = TileRequest {
                    tile: TileCoord { z, x, y },
                    tile_size: 256,
                    bands,
                    resample,
                    format: OutputFormat::Png,
                    unscale: false,
                };
                MultiCogReader::new(Arc::clone(&self.ctx), cogs)
                    .render_tile(&req)
                    .await
                    .map_err(|e| e.to_string())?
            } else {
                // Cross-resolution multi-COG (e.g. 20m B11 + 10m B08, or 10m B08 + 10m B04 + 20m SCL)
                // or non-WebMercator TMS via `cogzilla-tiler`'s mixed-resolution renderer.
                let assets: Vec<StacRasterAsset> =
                    cogs.into_iter().map(StacRasterAsset::Cog).collect();
                render_mixed_raster_bbox_with_ortho(
                    &self.ctx,
                    &assets,
                    geobox.bounds(),
                    &geobox.crs,
                    false,
                    geobox.width as usize,
                    geobox.height as usize,
                    None,
                    &bands,
                    resample,
                    OutputFormat::Png,
                    None,
                    None,
                    None,
                    true,
                    false,
                    None,
                    &OrthoOptions::default(),
                )
                .await
                .map_err(|e| e.to_string())?
            };
            self.tiles_rendered.fetch_add(1, Ordering::Relaxed);
            return Ok(bytes);
        }

        // 2. Single-COG path via `CogReader::render`.
        let resolved = self.resolve_uri(url);
        let reader = CogReader::open(Arc::clone(&self.ctx), &resolved)
            .await
            .map_err(|e| e.to_string())?;
        self.with_tables_mut(|t| {
            t.opened_cogs.insert(url.to_string());
        });
        let info = reader.info();
        let plan = build_render_plan(opts, info.band_count, 1)?;
        let out = reader
            .render(&geobox, &plan)
            .await
            .map_err(|e| e.to_string())?;
        self.tiles_rendered.fetch_add(1, Ordering::Relaxed);
        Ok(out.bytes)
    }

    async fn get_or_open_zarr(
        &self,
        url: &str,
        variable: &str,
        sel: &[String],
    ) -> Result<Arc<CachedZarr>, String> {
        let base_url = url.trim_end_matches('/').to_string();
        let var_trimmed = variable.trim().to_string();
        let sel_key = sel.join("&");
        let cache_key = (base_url.clone(), var_trimmed.clone(), sel_key);

        if let Some(existing) = self.with_tables(|t| t.opened_zarr.get(&cache_key).cloned()) {
            return Ok(existing);
        }

        let var_opt = if var_trimmed.is_empty() {
            None
        } else {
            Some(var_trimmed.as_str())
        };
        let open_opts = ZarrOpenOpts {
            require_pinned: false,
            decode_times: true,
            ..ZarrOpenOpts::default()
        };
        let base_reader = ZarrReader::open(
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
        .map_err(|e| e.to_string())?;

        // Resolve `dim=latest` / `dim=first` shorthands alongside `parse_sel_params` selectors.
        let parsed_sel = split_zarr_sel_shorthands(sel);
        let specs = parse_sel_params(&parsed_sel.explicit_sel)
            .map_err(|e| format!("parse_sel_params failed: {e}"))?;
        let group = base_reader
            .hierarchy
            .group(None)
            .map_err(|e| format!("root group failed: {e}"))?;

        let mut pinned: Vec<(usize, u64)> = Vec::new();
        let mut time_steps = 1u64;
        let mut selected_time_idx = 0u64;

        for ns in &base_reader.asset.dims.non_spatial {
            let dim_name = ns.name.as_deref().unwrap_or("");
            let is_lead_time = dim_name.contains("lead");
            let is_time = dim_name.contains("time") && !is_lead_time;
            if is_time {
                time_steps = ns.len;
            }
            let idx = if parsed_sel.latest_dims.iter().any(|d| d == dim_name) {
                ns.len.saturating_sub(1)
            } else if parsed_sel.first_dims.iter().any(|d| d == dim_name) {
                0
            } else if let Some(spec) = specs.iter().find(|sp| sp.dim == dim_name) {
                if let Some(coord_meta) = group.array(dim_name) {
                    let vals = read_coord_1d_values(
                        &base_reader.asset.store,
                        &group.child_prefix(dim_name),
                        coord_meta,
                    )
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

        let mut asset = (*base_reader.asset).clone();
        asset.pinned = pinned.clone();
        let reader = Arc::new(ZarrReader {
            asset: Arc::new(OpenedZarrAsset { ..asset }),
            hierarchy: Arc::clone(&base_reader.hierarchy),
            selection: ZarrBandSelection::Single(pinned),
            gpu: None,
            stats: Some(Arc::clone(&self.ctx.stats)),
        });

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
    ) -> Result<ZarrMetadata, String> {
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
    ) -> Result<Bytes, String> {
        let opened = self.get_or_open_zarr(url, &opts.variable, &opts.sel).await?;
        let geobox = resolve_tile_geobox(opts.tms.as_deref(), z, x, y, 256)?;
        let default_rescale = (
            opened.reader.asset.valid_min.unwrap_or(0.0) as f32,
            opened.reader.asset.valid_max.unwrap_or(1.0) as f32,
        );
        let rescale = opts
            .rescale
            .map(|[a, b]| (a, b))
            .unwrap_or(default_rescale);
        let colormap = parse_colormap(opts.colormap_name.as_deref(), ColormapName::Viridis);
        let mut plan = RenderPlan::new(
            RenderStyle::SingleBand {
                band_1based: 1,
                rescale,
                colormap,
            },
            TilerOutputFormat::Raster(OutputFormat::Png),
        );
        plan.resample = parse_resample(opts.reproject.as_deref());

        let out = opened
            .reader
            .render(&geobox, &plan)
            .await
            .map_err(|e| e.to_string())?;
        self.tiles_rendered.fetch_add(1, Ordering::Relaxed);
        Ok(out.bytes)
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
