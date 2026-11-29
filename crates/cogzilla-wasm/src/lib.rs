//! Serverless browser/WASM Cloud Optimized GeoTIFF tile renderer.
//!
//! Fetches COG headers and intersecting tile byte ranges directly from CORS-enabled
//! cloud buckets via the browser `fetch()` API (or in-memory local files dropped onto
//! the page), decodes and reprojects them using `cogzilla-tiff`, `cogzilla-codec`,
//! `cogzilla-proj`, and `cogzilla-kernel`, and returns PNG bytes for MapLibre GL JS
//! `addProtocol("cogzilla", ...)`.

pub mod zarr;

#[cfg(target_arch = "wasm32")]
use std::collections::{HashMap, VecDeque};
#[cfg(target_arch = "wasm32")]
use std::sync::Arc;

#[cfg(target_arch = "wasm32")]
use cogzilla_codec::{DecodedTile, decode_tile};
use cogzilla_kernel::{
    ColormapName, DemAlgorithm, ResampleMode,
};
#[cfg(target_arch = "wasm32")]
use cogzilla_kernel::{
    BandSource, ExprProgram, OutputFormat, RgbStyle, SingleBandStyle, SpectralExpr,
    empty_tile_bytes, encode_rgba_tile, render_dem_algorithm, render_expr_vm, render_rgb_bands,
    render_sar_rgb, render_single_band, render_speckle_tile, render_terrain_tile,
};
use cogzilla_proj::{CoordPlan, CrsModel, TileCoord};
#[cfg(target_arch = "wasm32")]
use cogzilla_proj::tile_bounds_3857;
use cogzilla_raster::{CurvatureKind, SpeckleAlgorithm};
#[cfg(target_arch = "wasm32")]
use cogzilla_tiff::{PlanarConfig, TiffError, parse_cog_sparse};
use cogzilla_tiff::{CogIndex, IfdMeta};
use serde::{Deserialize, Serialize};

/// Per-tile rendering options serialized from JS as JSON.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct RenderOptions {
    /// Additional COG URLs for multi-COG band math (e.g. `[B08, B04]` for NDVI).
    pub extra_urls: Vec<String>,
    /// Named DEM or SAR algorithm (`hillshade`, `slope`, `aspect`, `tri`, `roughness`, `tpi`,
    /// `shaded_relief`, `multidirectional_hillshade`, `curvature`, `contours`, `terrarium`,
    /// `terrainrgb`, `lee`, `gamma_map`).
    pub algorithm: Option<String>,
    /// Expression or preset (`ndvi`, `ndwi`, `nbr`, `db`, `sar_rgb`, `(b1-b2)/(b1+b2)`).
    pub expression: Option<String>,
    /// Multi-scene mosaic pixel selection (`first`, `lowest`, `highest`, `mean`, `median`, `p25`, `medoid`).
    pub pixel_selection: Option<String>,
    /// Colormap name (`viridis`, `inferno`, `magma`, `terrain`, `rdylgn`, `rdbu_r`, `gray`, ...).
    pub colormap_name: Option<String>,
    /// Rescale `[min, max]`.
    pub rescale: Option<[f32; 2]>,
    /// Per-channel RGB rescale `[[r_min, r_max], [g_min, g_max], [b_min, b_max]]`.
    pub rescale_rgb: Option<[[f32; 2]; 3]>,
    /// Resampling filter (`nearest`, `bilinear`, `cubic`, `lanczos`).
    pub reproject: Option<String>,
    /// 1-based band index for single-band rendering (defaults to 1).
    pub bidx: Option<u16>,
    /// DEM parameters.
    pub azimuth: Option<f32>,
    pub altitude: Option<f32>,
    pub z_factor: Option<f32>,
    pub blend_intensity: Option<f32>,
    pub multidirectional: Option<bool>,
    pub curvature_kind: Option<String>,
    pub normalize: Option<bool>,
    pub radius: Option<u8>,
    pub radius_m: Option<f32>,
    pub interval: Option<f32>,
    /// SAR speckle parameters.
    pub window: Option<u8>,
    pub looks: Option<f32>,
    pub to_db: Option<bool>,
}

/// Metadata returned by `open_cog()` to JS / MapLibre.
#[derive(Debug, Clone, Serialize)]
pub struct CogMetadata {
    pub bounds: [f64; 4],
    pub minzoom: u8,
    pub maxzoom: u8,
    pub width: u32,
    pub height: u32,
    pub bands: u16,
    pub dtype: String,
    pub epsg: u16,
}

/// Telemetry snapshot returned by `cache_stats()`.
#[derive(Debug, Clone, Default, Serialize)]
pub struct WasmCacheStats {
    pub opened_cogs: usize,
    pub cached_blocks: usize,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub remote_bytes_fetched: u64,
    pub tiles_rendered: u64,
}

/// Select the best overview IFD for a Web Mercator tile zoom level.
pub fn select_ifd(index: &CogIndex, crs: &CrsModel, tile: TileCoord, tile_size: u32) -> usize {
    let (dx, dy) = crs.target_resolution_for_tile(tile, tile_size);
    let dst_res = dx.max(dy).max(1e-12);
    let mut best = 0usize;
    for (idx, ifd) in index.ifds.iter().enumerate() {
        let src_res = ifd.pixel_to_crs.a.hypot(ifd.pixel_to_crs.d).max(1e-12);
        if src_res <= dst_res * 1.15 {
            best = idx;
        } else {
            break;
        }
    }
    best
}

pub fn parse_resample(s: Option<&str>) -> ResampleMode {
    match s.unwrap_or("bilinear").to_ascii_lowercase().as_str() {
        "nearest" => ResampleMode::Nearest,
        "cubic" => ResampleMode::Cubic,
        "lanczos" => ResampleMode::Lanczos,
        _ => ResampleMode::Bilinear,
    }
}

pub fn parse_colormap(s: Option<&str>, fallback: ColormapName) -> ColormapName {
    s.and_then(ColormapName::from_str_opt).unwrap_or(fallback)
}

pub fn parse_dem_alg(opts: &RenderOptions) -> Option<DemAlgorithm> {
    let name = opts.algorithm.as_deref()?.to_ascii_lowercase();
    match name.as_str() {
        "hillshade" => Some(DemAlgorithm::Hillshade {
            azimuth_deg: opts.azimuth.unwrap_or(315.0),
            altitude_deg: opts.altitude.unwrap_or(45.0),
            z_factor: opts.z_factor.unwrap_or(1.5),
        }),
        "multidirectional_hillshade" => Some(DemAlgorithm::MultidirectionalHillshade {
            altitude_deg: opts.altitude.unwrap_or(30.0),
            z_factor: opts.z_factor.unwrap_or(1.5),
        }),
        "shaded_relief" => Some(DemAlgorithm::ShadedRelief {
            azimuth_deg: opts.azimuth.unwrap_or(315.0),
            altitude_deg: opts.altitude.unwrap_or(45.0),
            z_factor: opts.z_factor.unwrap_or(1.5),
            blend_intensity: opts.blend_intensity.unwrap_or(0.6).clamp(0.0, 1.0),
            multidirectional: opts.multidirectional.unwrap_or(true),
            cast_shadows: false,
            ambient_svf: 0.0,
            shadow_radius: 64,
            penumbra_deg: 0.533,
        }),
        "slope" => Some(DemAlgorithm::Slope {
            z_factor: opts.z_factor.unwrap_or(1.0),
        }),
        "aspect" => Some(DemAlgorithm::Aspect),
        "curvature" => Some(DemAlgorithm::Curvature {
            kind: opts
                .curvature_kind
                .as_deref()
                .and_then(CurvatureKind::from_str_opt)
                .unwrap_or(CurvatureKind::Profile),
            z_factor: opts.z_factor.unwrap_or(1.0),
        }),
        "tri" => Some(DemAlgorithm::Tri {
            normalize: opts.normalize.unwrap_or(false),
        }),
        "roughness" => Some(DemAlgorithm::Roughness {
            normalize: opts.normalize.unwrap_or(false),
        }),
        "tpi" => Some(DemAlgorithm::Tpi {
            radius: opts.radius.unwrap_or(1).clamp(1, 32),
            radius_m: opts.radius_m,
            normalize: opts.normalize.unwrap_or(false),
        }),
        "contours" => Some(DemAlgorithm::Contours {
            increment: opts.interval.unwrap_or(100.0).max(1e-4),
            thickness: 1,
            minz: -10_000.0,
            maxz: 10_000.0,
        }),
        "terrarium" => Some(DemAlgorithm::Terrarium),
        "terrainrgb" => Some(DemAlgorithm::TerrainRgb),
        _ => None,
    }
}

pub fn parse_speckle_alg(opts: &RenderOptions) -> Option<SpeckleAlgorithm> {
    let name = opts.algorithm.as_deref()?.to_ascii_lowercase();
    let window = opts.window.unwrap_or(7);
    let looks = opts.looks.unwrap_or(1.0);
    let to_db = opts.to_db.unwrap_or(true);
    match name.as_str() {
        "lee" => Some(SpeckleAlgorithm::Lee { window, looks, to_db }),
        "gamma_map" => Some(SpeckleAlgorithm::GammaMap { window, looks, to_db }),
        "refined_lee" | "refinedlee" | "refined-lee" => {
            Some(SpeckleAlgorithm::RefinedLee { window, looks, to_db })
        }
        _ => None,
    }
}

pub fn compute_fetch_bounds(
    plan: &CoordPlan<256>,
    resample: ResampleMode,
    halo_px: usize,
    ifd: &IfdMeta,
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
    } + (halo_px as i32) * 2
        + 2;
    let u0 = src_min_col.saturating_sub(margin).max(0) as u32;
    let u1 = src_max_col
        .saturating_add(margin)
        .min(ifd.width.saturating_sub(1) as i32)
        .max(0) as u32;
    let v0 = src_min_row.saturating_sub(margin).max(0) as u32;
    let v1 = src_max_row
        .saturating_add(margin)
        .min(ifd.height.saturating_sub(1) as i32)
        .max(0) as u32;
    let tx0 = u0 / ifd.tile_width.max(1);
    let tx1 = (u1 / ifd.tile_width.max(1)).min(ifd.tiles_across.saturating_sub(1));
    let ty0 = v0 / ifd.tile_height.max(1);
    let ty1 = (v1 / ifd.tile_height.max(1)).min(ifd.tiles_down.saturating_sub(1));
    (tx0, tx1, ty0, ty1)
}

/// Multi-scene mosaic pixel-selection strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MosaicMethod {
    First,
    Lowest,
    Highest,
    Mean,
    Median,
    Percentile(u8),
    Medoid,
}

pub fn parse_mosaic_method(s: Option<&str>) -> Option<MosaicMethod> {
    let raw = s?.trim().to_ascii_lowercase();
    match raw.as_str() {
        "first" => Some(MosaicMethod::First),
        "lowest" => Some(MosaicMethod::Lowest),
        "highest" => Some(MosaicMethod::Highest),
        "mean" => Some(MosaicMethod::Mean),
        "median" => Some(MosaicMethod::Median),
        "medoid" => Some(MosaicMethod::Medoid),
        other => {
            if let Some(p_str) = other.strip_prefix('p')
                && let Ok(p) = p_str.parse::<u8>()
                && p <= 100
            {
                return Some(MosaicMethod::Percentile(p));
            }
            None
        }
    }
}

/// Composite multiple `N*N*4` RGBA8 scene buffers using `method`.
/// Returns `(composited_rgba, all_opaque)`.
pub fn composite_rgba_scenes(scenes: &[Vec<u8>], method: MosaicMethod) -> (Vec<u8>, bool) {
    let Some(first) = scenes.first() else {
        return (Vec::new(), false);
    };
    let total_bytes = first.len();
    let n_px = total_bytes / 4;
    let mut out = vec![0u8; total_bytes];
    let mut all_opaque = true;

    let mut valid_idx: Vec<usize> = Vec::with_capacity(scenes.len());
    let mut chan_vals: Vec<u8> = Vec::with_capacity(scenes.len());

    for px in 0..n_px {
        let base = px * 4;
        valid_idx.clear();
        for (si, buf) in scenes.iter().enumerate() {
            if buf.len() >= base + 4 && buf[base + 3] > 0 {
                valid_idx.push(si);
            }
        }
        if valid_idx.is_empty() {
            all_opaque = false;
            continue;
        }
        if valid_idx.len() == 1 || matches!(method, MosaicMethod::First) {
            let b = &scenes[valid_idx[0]];
            out[base..base + 4].copy_from_slice(&b[base..base + 4]);
            if b[base + 3] < 255 {
                all_opaque = false;
            }
            continue;
        }
        match method {
            MosaicMethod::First => unreachable!(),
            MosaicMethod::Lowest => {
                let mut best_si = valid_idx[0];
                let mut best_lum = u32::MAX;
                for &si in &valid_idx {
                    let b = &scenes[si];
                    let lum = 299 * b[base] as u32 + 587 * b[base + 1] as u32 + 114 * b[base + 2] as u32;
                    if lum < best_lum {
                        best_lum = lum;
                        best_si = si;
                    }
                }
                let b = &scenes[best_si];
                out[base..base + 4].copy_from_slice(&b[base..base + 4]);
            }
            MosaicMethod::Highest => {
                let mut best_si = valid_idx[0];
                let mut best_lum = 0u32;
                for &si in &valid_idx {
                    let b = &scenes[si];
                    let lum = 299 * b[base] as u32 + 587 * b[base + 1] as u32 + 114 * b[base + 2] as u32;
                    if lum >= best_lum {
                        best_lum = lum;
                        best_si = si;
                    }
                }
                let b = &scenes[best_si];
                out[base..base + 4].copy_from_slice(&b[base..base + 4]);
            }
            MosaicMethod::Mean => {
                let cnt = valid_idx.len() as u32;
                let (mut sr, mut sg, mut sb) = (0u32, 0u32, 0u32);
                for &si in &valid_idx {
                    let b = &scenes[si];
                    sr += b[base] as u32;
                    sg += b[base + 1] as u32;
                    sb += b[base + 2] as u32;
                }
                out[base] = ((sr + cnt / 2) / cnt) as u8;
                out[base + 1] = ((sg + cnt / 2) / cnt) as u8;
                out[base + 2] = ((sb + cnt / 2) / cnt) as u8;
                out[base + 3] = 255;
            }
            MosaicMethod::Median | MosaicMethod::Percentile(_) => {
                let pct = match method {
                    MosaicMethod::Median => 50u8,
                    MosaicMethod::Percentile(p) => p,
                    _ => 50u8,
                };
                for c in 0..3 {
                    chan_vals.clear();
                    for &si in &valid_idx {
                        chan_vals.push(scenes[si][base + c]);
                    }
                    chan_vals.sort_unstable();
                    let idx = ((chan_vals.len() - 1) * (pct as usize) + 50) / 100;
                    out[base + c] = chan_vals[idx.min(chan_vals.len() - 1)];
                }
                out[base + 3] = 255;
            }
            MosaicMethod::Medoid => {
                let mut best_si = valid_idx[0];
                let mut best_dist = f32::INFINITY;
                for &si in &valid_idx {
                    let bi = &scenes[si];
                    let (ri, gi, bi_c) = (bi[base] as f32, bi[base + 1] as f32, bi[base + 2] as f32);
                    let mut sum_d = 0.0f32;
                    for &sj in &valid_idx {
                        if si == sj {
                            continue;
                        }
                        let bj = &scenes[sj];
                        let dr = ri - bj[base] as f32;
                        let dg = gi - bj[base + 1] as f32;
                        let db = bi_c - bj[base + 2] as f32;
                        sum_d += (dr * dr + dg * dg + db * db).sqrt();
                    }
                    if sum_d < best_dist {
                        best_dist = sum_d;
                        best_si = si;
                    }
                }
                let b = &scenes[best_si];
                out[base..base + 4].copy_from_slice(&b[base..base + 4]);
            }
        }
    }
    (out, all_opaque)
}

#[cfg(target_arch = "wasm32")]
pub(crate) mod browser {
    use super::*;
    use std::cell::RefCell;
    use wasm_bindgen::JsCast;
    use wasm_bindgen::prelude::*;
    use wasm_bindgen_futures::JsFuture;

    const MAX_CACHED_BLOCKS: usize = 512;

    struct OpenedCog {
        index: Arc<CogIndex>,
        crs: Arc<CrsModel>,
        meta: CogMetadata,
    }

    #[derive(Default)]
    struct EngineState {
        cogs: HashMap<String, Arc<OpenedCog>>,
        local_files: HashMap<String, Arc<Vec<u8>>>,
        blocks: HashMap<(String, usize, u32), Arc<DecodedTile>>,
        block_order: VecDeque<(String, usize, u32)>,
        cache_hits: u64,
        cache_misses: u64,
        remote_bytes_fetched: u64,
        tiles_rendered: u64,
    }

    thread_local! {
        static ENGINE: RefCell<EngineState> = RefCell::new(EngineState::default());
    }

    pub(crate) fn record_cache_hit() {
        ENGINE.with(|e| e.borrow_mut().cache_hits += 1);
    }

    pub(crate) fn record_cache_miss() {
        ENGINE.with(|e| e.borrow_mut().cache_misses += 1);
    }

    pub(crate) fn record_remote_bytes(n: u64) {
        ENGINE.with(|e| e.borrow_mut().remote_bytes_fetched += n);
    }

    pub(crate) fn record_tile_rendered() {
        ENGINE.with(|e| e.borrow_mut().tiles_rendered += 1);
    }

    async fn fetch_range_browser(url: &str, start: u64, len: usize) -> Result<Vec<u8>, String> {
        if len == 0 {
            return Ok(Vec::new());
        }
        if let Some(local) = ENGINE.with(|e| e.borrow().local_files.get(url).cloned()) {
            let s = usize::try_from(start).unwrap_or(local.len()).min(local.len());
            let e = s.saturating_add(len).min(local.len());
            return Ok(local[s..e].to_vec());
        }

        let end = start.saturating_add(len.saturating_sub(1) as u64);
        let opts = web_sys::RequestInit::new();
        opts.set_method("GET");
        opts.set_mode(web_sys::RequestMode::Cors);
        let headers = web_sys::Headers::new().map_err(|e| format!("Headers::new: {e:?}"))?;
        headers
            .set("Range", &format!("bytes={start}-{end}"))
            .map_err(|e| format!("set Range: {e:?}"))?;
        opts.set_headers(&headers);

        let request = web_sys::Request::new_with_str_and_init(url, &opts)
            .map_err(|e| format!("Request::new: {e:?}"))?;

        let global = js_sys::global();
        let resp_promise = if let Some(win) = global.dyn_ref::<web_sys::Window>() {
            win.fetch_with_request(&request)
        } else if let Some(worker) = global.dyn_ref::<web_sys::WorkerGlobalScope>() {
            worker.fetch_with_request(&request)
        } else {
            return Err("no Window or WorkerGlobalScope available for fetch".into());
        };

        let resp_val = JsFuture::from(resp_promise)
            .await
            .map_err(|e| format!("fetch failed for {url}: {e:?}"))?;
        let resp: web_sys::Response = resp_val
            .dyn_into()
            .map_err(|_| "fetch did not return a Response".to_string())?;
        let status = resp.status();
        if status != 200 && status != 206 {
            return Err(format!("HTTP {status} fetching range {start}-{end} of {url}"));
        }
        let ab = JsFuture::from(
            resp.array_buffer()
                .map_err(|e| format!("array_buffer failed: {e:?}"))?,
        )
        .await
        .map_err(|e| format!("array_buffer await failed: {e:?}"))?;
        let u8arr = js_sys::Uint8Array::new(&ab);
        let bytes = u8arr.to_vec();
        ENGINE.with(|e| {
            e.borrow_mut().remote_bytes_fetched += bytes.len() as u64;
        });
        if status == 200 && start > 0 {
            let s = usize::try_from(start).unwrap_or(bytes.len()).min(bytes.len());
            let e = s.saturating_add(len).min(bytes.len());
            return Ok(bytes[s..e].to_vec());
        }
        Ok(bytes)
    }

    async fn get_or_open_cog(url: &str) -> Result<Arc<OpenedCog>, String> {
        if let Some(existing) = ENGINE.with(|e| e.borrow().cogs.get(url).cloned()) {
            return Ok(existing);
        }
        // Fetch initial 128 KiB header (covers almost all COGs in 1 RTT), then satisfy any extra NeedRange.
        let mut chunks: Vec<(u64, Vec<u8>)> = vec![(0, fetch_range_browser(url, 0, 131_072).await?)];
        let index = {
            let mut parsed = None;
            for _ in 0..16 {
                match parse_cog_sparse(&chunks) {
                    Ok(idx) => {
                        parsed = Some(idx);
                        break;
                    }
                    Err(TiffError::NeedRange { offset, end }) => {
                        let req_len = usize::try_from(end.saturating_sub(offset))
                            .unwrap_or(65_536)
                            .max(16_384);
                        let extra = fetch_range_browser(url, offset, req_len).await?;
                        chunks.push((offset, extra));
                    }
                    Err(e) => return Err(format!("COG header parse failed: {e}")),
                }
            }
            parsed.ok_or_else(|| "COG header required >16 sparse range reads".to_string())?
        };

        let crs = CrsModel::from_geo_keys(&index.geo_keys)
            .map_err(|e| format!("unsupported CRS: {e}"))?;
        let ifd0 = index
            .ifds
            .first()
            .ok_or_else(|| "COG has no IFDs".to_string())?;
        let bounds = crs.wgs84_bounds(
            &ifd0.pixel_to_crs,
            ifd0.gcp_poly.as_deref(),
            ifd0.width,
            ifd0.height,
        );
        let (minzoom, maxzoom) = crs.web_mercator_zoom_range(
            &ifd0.pixel_to_crs,
            ifd0.width,
            ifd0.height,
            256.0,
        );
        let epsg = index
            .geo_keys
            .projected_cs_type
            .or(index.geo_keys.geographic_type)
            .unwrap_or(4326);
        let meta = CogMetadata {
            bounds,
            minzoom,
            maxzoom,
            width: ifd0.width,
            height: ifd0.height,
            bands: ifd0.samples_per_pixel,
            dtype: format!("{:?}", ifd0.sample_type),
            epsg,
        };
        let opened = Arc::new(OpenedCog {
            index: Arc::new(index),
            crs: Arc::new(crs),
            meta,
        });
        ENGINE.with(|e| {
            e.borrow_mut().cogs.insert(url.to_string(), Arc::clone(&opened));
        });
        Ok(opened)
    }

    async fn fetch_and_decode_blocks(
        url: &str,
        cog: &OpenedCog,
        ifd_idx: usize,
        indices: &[u32],
    ) -> Result<Vec<Option<Arc<DecodedTile>>>, String> {
        let ifd = &cog.index.ifds[ifd_idx];
        let mut out: Vec<Option<Arc<DecodedTile>>> = vec![None; indices.len()];
        let mut misses: Vec<(usize, u32, u64, usize)> = Vec::new();

        ENGINE.with(|e| {
            let mut st = e.borrow_mut();
            for (slot, &tile_idx) in indices.iter().enumerate() {
                let key = (url.to_string(), ifd_idx, tile_idx);
                if let Some(hit) = st.blocks.get(&key).cloned() {
                    st.cache_hits += 1;
                    out[slot] = Some(hit);
                } else {
                    st.cache_misses += 1;
                    let ti = tile_idx as usize;
                    if ti < ifd.tile_offsets.len() && ti < ifd.tile_byte_counts.len() {
                        let off = ifd.tile_offsets[ti];
                        let len = ifd.tile_byte_counts[ti] as usize;
                        if off > 0 && len > 0 {
                            misses.push((slot, tile_idx, off, len));
                        }
                    }
                }
            }
        });

        let mut futs = Vec::with_capacity(misses.len());
        for &(slot, tile_idx, off, len) in &misses {
            let u = url.to_string();
            futs.push(async move {
                let raw = fetch_range_browser(&u, off, len).await?;
                Ok::<(usize, u32, Vec<u8>), String>((slot, tile_idx, raw))
            });
        }
        let results = futures_join_all(futs).await;
        let nodata = cog.index.nodata;
        for res in results {
            let (slot, tile_idx, raw) = res?;
            let decoded = decode_tile(&raw, ifd, cog.index.byte_order, nodata)
                .map_err(|e| format!("decode_tile({tile_idx}) failed: {e}"))?;
            let arc = Arc::new(decoded);
            ENGINE.with(|e| {
                let mut st = e.borrow_mut();
                let key = (url.to_string(), ifd_idx, tile_idx);
                if !st.blocks.contains_key(&key) {
                    if st.block_order.len() >= MAX_CACHED_BLOCKS
                        && let Some(old) = st.block_order.pop_front()
                    {
                        st.blocks.remove(&old);
                    }
                    st.block_order.push_back(key.clone());
                    st.blocks.insert(key, Arc::clone(&arc));
                }
            });
            out[slot] = Some(arc);
        }
        Ok(out)
    }

    pub(crate) async fn futures_join_all<F, T>(futs: Vec<F>) -> Vec<T>
    where
        F: std::future::Future<Output = T> + 'static,
        T: 'static,
    {
        if futs.is_empty() {
            return Vec::new();
        }
        let promises = js_sys::Array::new();
        let results: Arc<RefCell<Vec<Option<T>>>> =
            Arc::new(RefCell::new((0..futs.len()).map(|_| None).collect()));
        for (i, fut) in futs.into_iter().enumerate() {
            let res_slot = Arc::clone(&results);
            let p = wasm_bindgen_futures::future_to_promise(async move {
                let val = fut.await;
                res_slot.borrow_mut()[i] = Some(val);
                Ok(JsValue::UNDEFINED)
            });
            promises.push(&p);
        }
        let _ = JsFuture::from(js_sys::Promise::all(&promises)).await;
        let mut guard = results.borrow_mut();
        guard.drain(..).map(|v| v.expect("promise resolved")).collect()
    }

    /// Register an in-memory GeoTIFF byte buffer under a virtual URL (e.g. `local://myfile.tif`)
    /// so drag-and-drop local files work with zero upload.
    #[wasm_bindgen]
    pub fn register_local_cog(name: String, bytes: &[u8]) {
        ENGINE.with(|e| {
            let mut st = e.borrow_mut();
            st.cogs.remove(&name);
            st.local_files.insert(name, Arc::new(bytes.to_vec()));
        });
    }

    /// Open a remote (CORS-enabled) or registered local COG and return its bounds & metadata.
    #[wasm_bindgen]
    pub async fn open_cog(url: String) -> Result<JsValue, JsValue> {
        let opened = get_or_open_cog(&url)
            .await
            .map_err(|e| JsValue::from_str(&e))?;
        let json = serde_json::to_string(&opened.meta)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        js_sys::JSON::parse(&json)
    }

    /// Return live client-side cache & fetch telemetry.
    #[wasm_bindgen]
    pub fn cache_stats() -> Result<JsValue, JsValue> {
        let zarr_opened = crate::zarr::browser_zarr::cached_zarr_count();
        let zarr_ranges = crate::zarr::browser_zarr::cached_zarr_ranges();
        let stats = ENGINE.with(|e| {
            let st = e.borrow();
            WasmCacheStats {
                opened_cogs: st.cogs.len() + zarr_opened,
                cached_blocks: st.blocks.len() + zarr_ranges,
                cache_hits: st.cache_hits,
                cache_misses: st.cache_misses,
                remote_bytes_fetched: st.remote_bytes_fetched,
                tiles_rendered: st.tiles_rendered,
            }
        });
        let json = serde_json::to_string(&stats)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        js_sys::JSON::parse(&json)
    }

    /// Render a 256×256 Web Mercator PNG tile directly in the browser.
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
        let bytes = render_tile_inner(&url, TileCoord { z, x, y }, &opts)
            .await
            .map_err(|e| JsValue::from_str(&e))?;
        ENGINE.with(|e| {
            e.borrow_mut().tiles_rendered += 1;
        });
        Ok(js_sys::Uint8Array::from(bytes.as_ref()))
    }

    async fn render_single_scene_rgba(
        url: &str,
        tile: TileCoord,
        resample: ResampleMode,
        rescale: Option<[f32; 2]>,
    ) -> Result<Option<Vec<u8>>, String> {
        let cog = get_or_open_cog(url).await?;
        let ifd_idx = select_ifd(&cog.index, &cog.crs, tile, 256);
        let ifd = &cog.index.ifds[ifd_idx];
        let Some(plan) = CoordPlan::<256>::build(
            &cog.crs,
            &ifd.crs_to_pixel,
            ifd.gcp_poly.as_deref(),
            ifd.width,
            ifd.height,
            tile,
        ) else {
            return Ok(None);
        };
        let (tx0, tx1, ty0, ty1) = compute_fetch_bounds(&plan, resample, 0, ifd);
        let mut indices = Vec::new();
        for ty in ty0..=ty1 {
            for tx in tx0..=tx1 {
                indices.push(ifd.tile_index(tx, ty, 0) as u32);
            }
        }
        let tiles = fetch_and_decode_blocks(url, &cog, ifd_idx, &indices).await?;
        let gw = tx1 - tx0 + 1;
        let gh = ty1 - ty0 + 1;
        if ifd.samples_per_pixel >= 3 {
            let refs_r: Vec<Option<&cogzilla_codec::DecodedBand>> = tiles
                .iter()
                .map(|t| t.as_ref().and_then(|dt| dt.bands.first()))
                .collect();
            let refs_g: Vec<Option<&cogzilla_codec::DecodedBand>> = tiles
                .iter()
                .map(|t| t.as_ref().and_then(|dt| dt.bands.get(1)))
                .collect();
            let refs_b: Vec<Option<&cogzilla_codec::DecodedBand>> = tiles
                .iter()
                .map(|t| t.as_ref().and_then(|dt| dt.bands.get(2)))
                .collect();
            let src_r = BandSource::new(ifd.width, ifd.height, ifd.tile_width, ifd.tile_height, tx0, ty0, gw, gh, &refs_r);
            let src_g = BandSource::new(ifd.width, ifd.height, ifd.tile_width, ifd.tile_height, tx0, ty0, gw, gh, &refs_g);
            let src_b = BandSource::new(ifd.width, ifd.height, ifd.tile_width, ifd.tile_height, tx0, ty0, gw, gh, &refs_b);
            let (rmin, rmax) = rescale.map(|[a, b]| (a, b)).unwrap_or((0.0, 255.0));
            let style = RgbStyle {
                rescale_min: [rmin; 3],
                rescale_max: [rmax; 3],
                resample,
                format: OutputFormat::RawRgba,
            };
            let raw = render_rgb_bands::<256>(&plan, &[src_r, src_g, src_b], &style);
            return Ok(Some(raw.to_vec()));
        }
        let refs: Vec<Option<&cogzilla_codec::DecodedBand>> = tiles
            .iter()
            .map(|t| t.as_ref().and_then(|dt| dt.bands.first()))
            .collect();
        let src = BandSource::new(ifd.width, ifd.height, ifd.tile_width, ifd.tile_height, tx0, ty0, gw, gh, &refs);
        let (rmin, rmax) = rescale.map(|[a, b]| (a, b)).unwrap_or((0.0, 255.0));
        let style = SingleBandStyle {
            rescale_min: rmin,
            rescale_max: rmax,
            colormap: ColormapName::Grayscale,
            resample,
            format: OutputFormat::RawRgba,
        };
        let raw = render_single_band::<256>(&plan, &src, &style);
        Ok(Some(raw.to_vec()))
    }

    async fn render_tile_inner(
        url: &str,
        tile: TileCoord,
        opts: &RenderOptions,
    ) -> Result<bytes::Bytes, String> {
        let resample = parse_resample(opts.reproject.as_deref());

        // 0. Multi-scene Mosaic path (`pixel_selection` + `extra_urls`)
        if let Some(method) = parse_mosaic_method(opts.pixel_selection.as_deref())
            && !opts.extra_urls.is_empty()
        {
            let mut all_urls = vec![url.to_string()];
            all_urls.extend(opts.extra_urls.iter().cloned());
            let rescale = opts.rescale;
            let mut futs = Vec::with_capacity(all_urls.len());
            for u in all_urls {
                futs.push(async move { render_single_scene_rgba(&u, tile, resample, rescale).await });
            }
            let results = futures_join_all(futs).await;
            let mut scenes: Vec<Vec<u8>> = Vec::with_capacity(results.len());
            for res in results {
                if let Some(buf) = res?
                    && buf.len() == 256 * 256 * 4
                {
                    scenes.push(buf);
                }
            }
            if scenes.is_empty() {
                return Ok(empty_tile_bytes(256, OutputFormat::Png, 3));
            }
            let (rgba, all_opaque) = composite_rgba_scenes(&scenes, method);
            return Ok(encode_rgba_tile(&rgba, 256, all_opaque, OutputFormat::Png));
        }

        let cog = get_or_open_cog(url).await?;
        let ifd_idx = select_ifd(&cog.index, &cog.crs, tile, 256);
        let ifd = &cog.index.ifds[ifd_idx];

        let Some(plan) = CoordPlan::<256>::build(
            &cog.crs,
            &ifd.crs_to_pixel,
            ifd.gcp_poly.as_deref(),
            ifd.width,
            ifd.height,
            tile,
        ) else {
            return Ok(empty_tile_bytes(256, OutputFormat::Png, 1));
        };

        let (bx0, _, bx1, _) = tile_bounds_3857(tile);
        let pixel_size_m = (bx1 - bx0) / 256.0;

        // 1. Multi-COG / Expression path (including `sar_rgb` dual-pol composite)
        if let Some(expr_str) = opts.expression.as_deref() {
            let mut all_urls = vec![url.to_string()];
            all_urls.extend(opts.extra_urls.iter().cloned());

            if expr_str.eq_ignore_ascii_case("sar_rgb") && all_urls.len() >= 2 {
                let mut opened_list = Vec::with_capacity(2);
                for u in &all_urls[..2] {
                    opened_list.push(get_or_open_cog(u).await?);
                }
                let mut decoded_sets = Vec::with_capacity(2);
                let mut grids = Vec::with_capacity(2);
                for (i, c) in opened_list.iter().enumerate() {
                    let idx = select_ifd(&c.index, &c.crs, tile, 256);
                    let c_ifd = &c.index.ifds[idx];
                    let Some(c_plan) = CoordPlan::<256>::build(
                        &c.crs,
                        &c_ifd.crs_to_pixel,
                        c_ifd.gcp_poly.as_deref(),
                        c_ifd.width,
                        c_ifd.height,
                        tile,
                    ) else {
                        return Ok(empty_tile_bytes(256, OutputFormat::Png, 3));
                    };
                    let (tx0, tx1, ty0, ty1) = compute_fetch_bounds(&c_plan, resample, 0, c_ifd);
                    let mut indices = Vec::new();
                    for ty in ty0..=ty1 {
                        for tx in tx0..=tx1 {
                            indices.push(c_ifd.tile_index(tx, ty, 0) as u32);
                        }
                    }
                    let tiles = fetch_and_decode_blocks(&all_urls[i], c, idx, &indices).await?;
                    decoded_sets.push((idx, tiles));
                    grids.push((tx0, ty0, tx1 - tx0 + 1, ty1 - ty0 + 1));
                }
                let refs0: Vec<Option<&cogzilla_codec::DecodedBand>> = decoded_sets[0]
                    .1
                    .iter()
                    .map(|t| t.as_ref().and_then(|dt| dt.bands.first()))
                    .collect();
                let refs1: Vec<Option<&cogzilla_codec::DecodedBand>> = decoded_sets[1]
                    .1
                    .iter()
                    .map(|t| t.as_ref().and_then(|dt| dt.bands.first()))
                    .collect();
                let ifd0 = &opened_list[0].index.ifds[decoded_sets[0].0];
                let ifd1 = &opened_list[1].index.ifds[decoded_sets[1].0];
                let src0 = BandSource::new(ifd0.width, ifd0.height, ifd0.tile_width, ifd0.tile_height, grids[0].0, grids[0].1, grids[0].2, grids[0].3, &refs0);
                let src1 = BandSource::new(ifd1.width, ifd1.height, ifd1.tile_width, ifd1.tile_height, grids[1].0, grids[1].1, grids[1].2, grids[1].3, &refs1);
                let [r_rng, g_rng, b_rng] = opts
                    .rescale_rgb
                    .unwrap_or([[-20.0, 0.0], [-28.0, -8.0], [0.0, 14.0]]);
                let style = RgbStyle {
                    rescale_min: [r_rng[0], g_rng[0], b_rng[0]],
                    rescale_max: [r_rng[1], g_rng[1], b_rng[1]],
                    resample,
                    format: OutputFormat::Png,
                };
                return Ok(render_sar_rgb::<256>(&plan, &[src0, src1], &style));
            }

            let (prog, default_rescale) = if let Some(preset) = SpectralExpr::from_str_opt(expr_str) {
                let rescale = preset.default_rescale();
                if let Some(ops) = preset.to_ops() {
                    let req = preset.required_bands();
                    (
                        ExprProgram::from_pointwise_ops(
                            ops.to_vec(),
                            (1..=req as u16).collect(),
                            16,
                        ),
                        rescale,
                    )
                } else {
                    (
                        ExprProgram::compile("10*log10(max(b1,1e-6))")
                            .map_err(|e| format!("expr compile: {e}"))?,
                        (-20.0, 0.0),
                    )
                }
            } else {
                let prog = ExprProgram::compile(expr_str)
                    .map_err(|e| format!("expression compile failed: {e}"))?;
                (prog, (-1.0, 1.0))
            };

            let mut opened_list = Vec::with_capacity(all_urls.len());
            for u in &all_urls {
                opened_list.push(get_or_open_cog(u).await?);
            }
            let mut decoded_sets = Vec::with_capacity(opened_list.len());
            let mut grids = Vec::with_capacity(opened_list.len());
            for (i, c) in opened_list.iter().enumerate() {
                let idx = select_ifd(&c.index, &c.crs, tile, 256);
                let c_ifd = &c.index.ifds[idx];
                let Some(c_plan) = CoordPlan::<256>::build(
                    &c.crs,
                    &c_ifd.crs_to_pixel,
                    c_ifd.gcp_poly.as_deref(),
                    c_ifd.width,
                    c_ifd.height,
                    tile,
                ) else {
                    return Ok(empty_tile_bytes(256, OutputFormat::Png, 1));
                };
                let (tx0, tx1, ty0, ty1) =
                    compute_fetch_bounds(&c_plan, resample, prog.halo_pixels(), c_ifd);
                let mut indices = Vec::new();
                for ty in ty0..=ty1 {
                    for tx in tx0..=tx1 {
                        indices.push(c_ifd.tile_index(tx, ty, 0) as u32);
                    }
                }
                let tiles = fetch_and_decode_blocks(&all_urls[i], c, idx, &indices).await?;
                decoded_sets.push((idx, tiles));
                grids.push((tx0, ty0, tx1 - tx0 + 1, ty1 - ty0 + 1));
            }

            let band_refs_owned: Vec<Vec<Option<&cogzilla_codec::DecodedBand>>> = decoded_sets
                .iter()
                .map(|(_, tiles)| {
                    tiles
                        .iter()
                        .map(|t| t.as_ref().and_then(|dt| dt.bands.first()))
                        .collect()
                })
                .collect();
            let sources: Vec<BandSource<'_>> = opened_list
                .iter()
                .enumerate()
                .map(|(i, c)| {
                    let c_ifd = &c.index.ifds[decoded_sets[i].0];
                    let (tx0, ty0, gw, gh) = grids[i];
                    BandSource::new(
                        c_ifd.width,
                        c_ifd.height,
                        c_ifd.tile_width,
                        c_ifd.tile_height,
                        tx0,
                        ty0,
                        gw,
                        gh,
                        &band_refs_owned[i],
                    )
                })
                .collect();
            let (rmin, rmax) = opts
                .rescale
                .map(|[a, b]| (a, b))
                .unwrap_or(default_rescale);
            let style = SingleBandStyle {
                rescale_min: rmin,
                rescale_max: rmax,
                colormap: parse_colormap(opts.colormap_name.as_deref(), ColormapName::Viridis),
                resample,
                format: OutputFormat::Png,
            };
            return Ok(render_expr_vm::<256>(
                &plan,
                &sources,
                &prog,
                &style,
                (ifd.width, ifd.height),
            ));
        }

        // 2. DEM Algorithm path
        if let Some(dem_alg) = parse_dem_alg(opts) {
            let resolved = dem_alg.resolve_for_pixel_size(pixel_size_m);
            let halo = resolved.halo_pixels() as usize;
            let (tx0, tx1, ty0, ty1) = compute_fetch_bounds(&plan, resample, halo, ifd);
            let band0 = opts.bidx.unwrap_or(1).saturating_sub(1);
            let mut indices = Vec::new();
            for ty in ty0..=ty1 {
                for tx in tx0..=tx1 {
                    indices.push(ifd.tile_index(tx, ty, band0) as u32);
                }
            }
            let tiles = fetch_and_decode_blocks(url, &cog, ifd_idx, &indices).await?;
            let band_in_decoded = match ifd.planar_config {
                PlanarConfig::Chunky => band0 as usize,
                PlanarConfig::Planar => 0,
            };
            let refs: Vec<Option<&cogzilla_codec::DecodedBand>> = tiles
                .iter()
                .map(|t| t.as_ref().and_then(|dt| dt.bands.get(band_in_decoded)))
                .collect();
            let src = BandSource::new(
                ifd.width,
                ifd.height,
                ifd.tile_width,
                ifd.tile_height,
                tx0,
                ty0,
                tx1 - tx0 + 1,
                ty1 - ty0 + 1,
                &refs,
            );
            if resolved.is_terrain_rgb_encoding() || matches!(resolved, DemAlgorithm::Contours { .. }) {
                return Ok(render_terrain_tile::<256>(
                    &plan,
                    &src,
                    resolved,
                    resample,
                    OutputFormat::Png,
                ));
            }
            let (rmin, rmax) = opts.rescale.map(|[a, b]| (a, b)).unwrap_or_else(|| match resolved {
                DemAlgorithm::Hillshade { .. } | DemAlgorithm::MultidirectionalHillshade { .. } => (0.0, 255.0),
                DemAlgorithm::Slope { .. } => (0.0, 60.0),
                DemAlgorithm::Aspect => (0.0, 360.0),
                DemAlgorithm::Tri { normalize: true } | DemAlgorithm::Roughness { normalize: true } => (0.0, 2.5),
                DemAlgorithm::Tpi { normalize: true, .. } => (-0.2, 0.2),
                DemAlgorithm::Tpi { .. } => (-20.0, 20.0),
                _ => (0.0, 4400.0),
            });
            let default_cmap = match resolved {
                DemAlgorithm::Hillshade { .. } | DemAlgorithm::MultidirectionalHillshade { .. } => ColormapName::Grayscale,
                DemAlgorithm::Tpi { .. } | DemAlgorithm::Curvature { .. } => {
                    ColormapName::from_str_opt("rdbu_r").unwrap_or(ColormapName::Viridis)
                }
                _ => ColormapName::Inferno,
            };
            let style = SingleBandStyle {
                rescale_min: rmin,
                rescale_max: rmax,
                colormap: parse_colormap(opts.colormap_name.as_deref(), default_cmap),
                resample,
                format: OutputFormat::Png,
            };
            return Ok(render_dem_algorithm::<256>(
                &plan,
                &src,
                resolved,
                pixel_size_m as f32,
                &style,
            ));
        }

        // 3. SAR Speckle path
        if let Some(speckle_alg) = parse_speckle_alg(opts) {
            let halo = speckle_alg.halo_pixels();
            let (tx0, tx1, ty0, ty1) = compute_fetch_bounds(&plan, resample, halo, ifd);
            let band0 = opts.bidx.unwrap_or(1).saturating_sub(1);
            let mut indices = Vec::new();
            for ty in ty0..=ty1 {
                for tx in tx0..=tx1 {
                    indices.push(ifd.tile_index(tx, ty, band0) as u32);
                }
            }
            let tiles = fetch_and_decode_blocks(url, &cog, ifd_idx, &indices).await?;
            let band_in_decoded = match ifd.planar_config {
                PlanarConfig::Chunky => band0 as usize,
                PlanarConfig::Planar => 0,
            };
            let refs: Vec<Option<&cogzilla_codec::DecodedBand>> = tiles
                .iter()
                .map(|t| t.as_ref().and_then(|dt| dt.bands.get(band_in_decoded)))
                .collect();
            let src = BandSource::new(
                ifd.width,
                ifd.height,
                ifd.tile_width,
                ifd.tile_height,
                tx0,
                ty0,
                tx1 - tx0 + 1,
                ty1 - ty0 + 1,
                &refs,
            );
            let (rmin, rmax) = opts.rescale.map(|[a, b]| (a, b)).unwrap_or((-20.0, 0.0));
            let style = SingleBandStyle {
                rescale_min: rmin,
                rescale_max: rmax,
                colormap: parse_colormap(opts.colormap_name.as_deref(), ColormapName::Grayscale),
                resample,
                format: OutputFormat::Png,
            };
            return Ok(render_speckle_tile::<256>(
                &plan,
                &[&src],
                speckle_alg,
                None,
                &style,
                None,
            ));
        }

        // 4. RGB (>=3 bands and no explicit colormap_name / single bidx) vs Single-Band
        let (tx0, tx1, ty0, ty1) = compute_fetch_bounds(&plan, resample, 0, ifd);
        if ifd.samples_per_pixel >= 3 && opts.colormap_name.is_none() && opts.bidx.is_none() {
            let mut indices = Vec::new();
            for ty in ty0..=ty1 {
                for tx in tx0..=tx1 {
                    indices.push(ifd.tile_index(tx, ty, 0) as u32);
                }
            }
            let tiles = fetch_and_decode_blocks(url, &cog, ifd_idx, &indices).await?;
            let refs_r: Vec<Option<&cogzilla_codec::DecodedBand>> = tiles
                .iter()
                .map(|t| t.as_ref().and_then(|dt| dt.bands.first()))
                .collect();
            let refs_g: Vec<Option<&cogzilla_codec::DecodedBand>> = tiles
                .iter()
                .map(|t| t.as_ref().and_then(|dt| dt.bands.get(1)))
                .collect();
            let refs_b: Vec<Option<&cogzilla_codec::DecodedBand>> = tiles
                .iter()
                .map(|t| t.as_ref().and_then(|dt| dt.bands.get(2)))
                .collect();
            let gw = tx1 - tx0 + 1;
            let gh = ty1 - ty0 + 1;
            let src_r = BandSource::new(ifd.width, ifd.height, ifd.tile_width, ifd.tile_height, tx0, ty0, gw, gh, &refs_r);
            let src_g = BandSource::new(ifd.width, ifd.height, ifd.tile_width, ifd.tile_height, tx0, ty0, gw, gh, &refs_g);
            let src_b = BandSource::new(ifd.width, ifd.height, ifd.tile_width, ifd.tile_height, tx0, ty0, gw, gh, &refs_b);
            let (rmin, rmax) = opts.rescale.map(|[a, b]| (a, b)).unwrap_or((0.0, 255.0));
            let style = RgbStyle {
                rescale_min: [rmin; 3],
                rescale_max: [rmax; 3],
                resample,
                format: OutputFormat::Png,
            };
            return Ok(render_rgb_bands::<256>(&plan, &[src_r, src_g, src_b], &style));
        }

        // Single-band fallback
        let band0 = opts.bidx.unwrap_or(1).saturating_sub(1);
        let mut indices = Vec::new();
        for ty in ty0..=ty1 {
            for tx in tx0..=tx1 {
                indices.push(ifd.tile_index(tx, ty, band0) as u32);
            }
        }
        let tiles = fetch_and_decode_blocks(url, &cog, ifd_idx, &indices).await?;
        let band_in_decoded = match ifd.planar_config {
            PlanarConfig::Chunky => band0 as usize,
            PlanarConfig::Planar => 0,
        };
        let refs: Vec<Option<&cogzilla_codec::DecodedBand>> = tiles
            .iter()
            .map(|t| t.as_ref().and_then(|dt| dt.bands.get(band_in_decoded)))
            .collect();
        let src = BandSource::new(
            ifd.width,
            ifd.height,
            ifd.tile_width,
            ifd.tile_height,
            tx0,
            ty0,
            tx1 - tx0 + 1,
            ty1 - ty0 + 1,
            &refs,
        );
        let (rmin, rmax) = opts.rescale.map(|[a, b]| (a, b)).unwrap_or((0.0, 4400.0));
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
    fn render_options_parse_dem_and_speckle() {
        let opts: RenderOptions = serde_json::from_str(
            r#"{"algorithm":"tpi","radius_m":600,"normalize":true,"colormap_name":"rdbu_r","rescale":[-0.18,0.18]}"#,
        )
        .unwrap();
        assert_eq!(
            parse_dem_alg(&opts),
            Some(DemAlgorithm::Tpi {
                radius: 1,
                radius_m: Some(600.0),
                normalize: true,
            })
        );
        let sar: RenderOptions =
            serde_json::from_str(r#"{"algorithm":"lee","window":7,"looks":1.0,"to_db":true}"#)
                .unwrap();
        assert_eq!(
            parse_speckle_alg(&sar),
            Some(SpeckleAlgorithm::Lee {
                window: 7,
                looks: 1.0,
                to_db: true,
            })
        );
    }

    #[test]
    fn mosaic_pixel_selection_and_compositing() {
        assert_eq!(parse_mosaic_method(Some("p25")), Some(MosaicMethod::Percentile(25)));
        assert_eq!(parse_mosaic_method(Some("medoid")), Some(MosaicMethod::Medoid));
        assert_eq!(parse_mosaic_method(Some("lowest")), Some(MosaicMethod::Lowest));

        // 1 pixel across 3 scenes: bright cloud (240), clear dark forest (20, 80, 30), clear forest (24, 84, 34)
        let s0 = vec![240, 240, 240, 255];
        let s1 = vec![20, 80, 30, 255];
        let s2 = vec![24, 84, 34, 255];
        let scenes = vec![s0, s1, s2];

        let (low, op) = composite_rgba_scenes(&scenes, MosaicMethod::Lowest);
        assert!(op);
        assert_eq!(low, vec![20, 80, 30, 255]);

        let (med, _) = composite_rgba_scenes(&scenes, MosaicMethod::Median);
        assert_eq!(med, vec![24, 84, 34, 255]);

        let (medoid, _) = composite_rgba_scenes(&scenes, MosaicMethod::Medoid);
        assert_eq!(medoid, vec![24, 84, 34, 255]);
    }
}
