//! Cloud-ranged PROJ GeoTIFF Deformation / Geodetic Translation Grid (GTG) loader
//! backed by `CogStore` (`COGZILLA_PROJ_DATA` + opt-in `https://cdn.proj.org/`).
//!
//! Security & isolation invariants:
//! - Offline by default: `COGZILLA_PROJ_NETWORK` must be explicitly `true`/`1`/`yes`/`on`
//!   before any outbound HTTP request is ever made.
//! - Trusted CDN isolation: outbound grid fetches use a dedicated `reqwest::Client` whose
//!   redirect policy enforces the hardcoded `https://cdn.proj.org/` prefix independently of
//!   user-dataset `COGZILLA_ALLOWED_URL_PREFIXES`. Cross-origin redirects off the trusted
//!   CDN prefix are always refused.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use cogzilla_codec::BandData;
use cogzilla_proj::{
    CrsModel, GtgGrid, VerticalDatum, required_gtg_tiles_for_bounds,
};
use cogzilla_tiff::{
    GtgIndex, PlanarConfig, TiffError, parse_gtg_tiff, parse_gtg_tiff_sparse,
};
use dashmap::DashMap;

use crate::backend::{CogSource, IoError, RemoteValidator};
use crate::store::{CogStore, OpenedCog};

pub const PROJ_DATA_ENV: &str = "COGZILLA_PROJ_DATA";
pub const PROJ_NETWORK_ENV: &str = "COGZILLA_PROJ_NETWORK";
pub const PROJ_STRICT_GRIDS_ENV: &str = "COGZILLA_PROJ_STRICT_GRIDS";
pub const TRUSTED_PROJ_CDN_PREFIX: &str = "https://cdn.proj.org/";

fn parse_env_bool(key: &str) -> bool {
    std::env::var(key)
        .map(|v| {
            let s = v.trim();
            s == "1"
                || s.eq_ignore_ascii_case("true")
                || s.eq_ignore_ascii_case("yes")
                || s.eq_ignore_ascii_case("on")
        })
        .unwrap_or(false)
}

/// Configuration for [`ProjGridCatalog`].
#[derive(Debug, Clone)]
pub struct ProjGridConfig {
    /// Local directories searched in order before any network fetch (`COGZILLA_PROJ_DATA`).
    pub local_dirs: Vec<PathBuf>,
    /// Whether ranged HTTP fetching from `trusted_cdn_prefix` is enabled (`COGZILLA_PROJ_NETWORK`).
    pub network_enabled: bool,
    /// Whether Helmert fallbacks are disallowed (`COGZILLA_PROJ_STRICT_GRIDS`).
    pub strict_grids: bool,
    /// Hardcoded trusted CDN URL prefix (always `https://cdn.proj.org/` in production;
    /// overridable in tests for local mock HTTP Range servers).
    pub trusted_cdn_prefix: String,
}

impl ProjGridConfig {
    pub fn from_env() -> Self {
        let local_dirs = std::env::var_os(PROJ_DATA_ENV)
            .map(|raw| {
                std::env::split_paths(&raw)
                    .filter(|p| !p.as_os_str().is_empty())
                    .collect()
            })
            .unwrap_or_default();
        Self {
            local_dirs,
            network_enabled: parse_env_bool(PROJ_NETWORK_ENV),
            strict_grids: parse_env_bool(PROJ_STRICT_GRIDS_ENV),
            trusted_cdn_prefix: TRUSTED_PROJ_CDN_PREFIX.to_string(),
        }
    }
}

/// Validate a grid filename (no slashes, backslashes, NULs, or `..` traversal).
fn is_safe_grid_filename(name: &str) -> bool {
    !name.is_empty()
        && !name.contains('/')
        && !name.contains('\\')
        && !name.contains("..")
        && !name.contains('%')
        && !name.bytes().any(|b| b <= 0x1f || b == 0x7f)
}

/// Verify that `url` stays strictly within `trusted_prefix` (at a path boundary) and
/// contains no control bytes or path-traversal segments.
pub fn url_matches_trusted_cdn_prefix(url: &str, trusted_prefix: &str) -> bool {
    if url.bytes().any(|b| b <= 0x1f || b == 0x7f) {
        return false;
    }
    let Ok(parsed_url) = reqwest::Url::parse(url) else {
        return false;
    };
    let Ok(parsed_prefix) = reqwest::Url::parse(trusted_prefix) else {
        return false;
    };
    if parsed_url.scheme() != parsed_prefix.scheme()
        || parsed_url.host_str() != parsed_prefix.host_str()
        || parsed_url.port_or_known_default() != parsed_prefix.port_or_known_default()
    {
        return false;
    }
    if parsed_url.path().split('/').any(|s| s == "..") {
        return false;
    }
    let norm_url = parsed_url.as_str();
    let norm_pfx = parsed_prefix.as_str();
    match norm_url.strip_prefix(norm_pfx) {
        Some(rest) => rest.is_empty() || norm_pfx.ends_with('/') || rest.starts_with('/'),
        None => false,
    }
}

fn build_trusted_cdn_client(trusted_prefix: String) -> reqwest::Client {
    let connect_timeout = std::env::var("GDAL_HTTP_CONNECTTIMEOUT")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&s| s > 0)
        .unwrap_or(10);
    let read_timeout = std::env::var("GDAL_HTTP_TIMEOUT")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&s| s > 0)
        .unwrap_or(30);
    reqwest::Client::builder()
        .pool_max_idle_per_host(16)
        .tcp_nodelay(true)
        .connect_timeout(Duration::from_secs(connect_timeout))
        .read_timeout(Duration::from_secs(read_timeout))
        .redirect(reqwest::redirect::Policy::custom(move |attempt| {
            if attempt.previous().len() >= 10 {
                return attempt.error("too many HTTP redirects");
            }
            if !url_matches_trusted_cdn_prefix(attempt.url().as_str(), &trusted_prefix) {
                let msg = format!(
                    "PROJ grid redirect to '{}' refused outside trusted CDN prefix '{}'",
                    attempt.url(),
                    trusted_prefix
                );
                return attempt.error(IoError::Forbidden(msg));
            }
            attempt.follow()
        }))
        .build()
        .expect("trusted PROJ CDN reqwest client")
}

struct OpenedGtg {
    gtg: GtgIndex,
    cog: Arc<OpenedCog>,
}

/// Async `CogStore`-backed catalog of PROJ GTG horizontal datum and vertical geoid shift grids.
pub struct ProjGridCatalog {
    store: Arc<CogStore>,
    config: ProjGridConfig,
    trusted_client: reqwest::Client,
    opened: DashMap<String, Option<Arc<OpenedGtg>>, ahash::RandomState>,
    open_locks: DashMap<String, Arc<tokio::sync::Mutex<()>>, ahash::RandomState>,
}

impl ProjGridCatalog {
    pub fn from_env(store: Arc<CogStore>) -> Self {
        Self::with_config(store, ProjGridConfig::from_env())
    }

    pub fn with_config(store: Arc<CogStore>, config: ProjGridConfig) -> Self {
        let trusted_client = build_trusted_cdn_client(config.trusted_cdn_prefix.clone());
        Self {
            store,
            config,
            trusted_client,
            opened: DashMap::with_hasher(ahash::RandomState::new()),
            open_locks: DashMap::with_hasher(ahash::RandomState::new()),
        }
    }

    pub fn config(&self) -> &ProjGridConfig {
        &self.config
    }

    /// Clear cached opened GTG metadata handles (block cache lives in `CogStore`).
    pub fn clear_cache(&self) {
        self.opened.clear();
    }

    /// Open a GTG GeoTIFF by grid filename (`COGZILLA_PROJ_DATA` first, then opt-in
    /// `trusted_cdn_prefix` when `network_enabled = true`).
    async fn get_or_open_gtg(&self, filename: &str) -> Result<Option<Arc<OpenedGtg>>, IoError> {
        if !is_safe_grid_filename(filename) {
            return Err(IoError::InvalidUri(format!(
                "unsafe PROJ grid filename '{filename}'"
            )));
        }
        if let Some(cached) = self.opened.get(filename) {
            return Ok(cached.value().clone());
        }

        let lock = self
            .open_locks
            .entry(filename.to_string())
            .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(())))
            .clone();
        let _guard = lock.lock().await;

        if let Some(cached) = self.opened.get(filename) {
            return Ok(cached.value().clone());
        }

        // 1. Local `COGZILLA_PROJ_DATA` lookup (always preferred over network).
        for dir in &self.config.local_dirs {
            let candidate = dir.join(filename);
            if Path::new(&candidate).is_file() {
                let opened = self.open_local_gtg(&candidate)?;
                self.opened
                    .insert(filename.to_string(), Some(opened.clone()));
                return Ok(Some(opened));
            }
        }

        // 2. Opt-in ranged HTTP fetch from `https://cdn.proj.org/` (never when offline).
        if !self.config.network_enabled {
            self.opened.insert(filename.to_string(), None);
            return Ok(None);
        }

        let base = self.config.trusted_cdn_prefix.trim_end_matches('/');
        let url = format!("{base}/{filename}");
        if !url_matches_trusted_cdn_prefix(&url, &self.config.trusted_cdn_prefix) {
            return Err(IoError::Forbidden(format!(
                "PROJ grid URL '{url}' outside trusted prefix '{}'",
                self.config.trusted_cdn_prefix
            )));
        }

        match self.open_remote_gtg(&url).await {
            Ok(opened) => {
                self.opened
                    .insert(filename.to_string(), Some(opened.clone()));
                Ok(Some(opened))
            }
            Err(IoError::HttpStatus { status: 404, .. }) => {
                // Missing optional grid file on CDN (try fallback candidate).
                self.opened.insert(filename.to_string(), None);
                Ok(None)
            }
            Err(e) => Err(e),
        }
    }

    fn open_local_gtg(&self, path: &Path) -> Result<Arc<OpenedGtg>, IoError> {
        let source = CogSource::open_local(path)?;
        let gtg = match &source {
            CogSource::LocalMmap { mmap } => parse_gtg_tiff(mmap)?,
            _ => unreachable!(),
        };
        let uri = path.to_string_lossy().into_owned();
        let cog = self
            .store
            .wrap_gtg_opened_cog(uri, gtg.cog_index.clone(), source, None)?;
        Ok(Arc::new(OpenedGtg { gtg, cog }))
    }

    async fn open_remote_gtg(&self, url: &str) -> Result<Arc<OpenedGtg>, IoError> {
        let source = CogSource::open_remote_limited(
            url,
            self.trusted_client.clone(),
            None,
            self.store.metrics.clone(),
            self.store.upstream_limiter.clone(),
        )?;

        const INITIAL_GTG_HEADER_BYTES: u64 = 128 * 1024;
        const MAX_HEADER_FETCH_BYTES: u64 = 32 * 1024 * 1024;
        const MAX_HEADER_FETCH_ITERS: u32 = 64;
        const MIN_SEEK_WINDOW: u64 = 32 * 1024;

        let first_resp = source
            .fetch_range_with_meta(0, INITIAL_GTG_HEADER_BYTES, None)
            .await?;
        let validator = RemoteValidator {
            etag: first_resp.etag,
            last_modified: first_resp.last_modified,
        };
        let first_chunk = first_resp.bytes.to_vec();
        let mut total_fetched = first_chunk.len() as u64;
        let mut chunks: Vec<(u64, Vec<u8>)> = vec![(0, first_chunk)];
        let mut header_fetches = 0u32;

        let gtg = loop {
            match parse_gtg_tiff_sparse(&chunks) {
                Ok(g) => break g,
                Err(TiffError::NeedRange { offset, end }) => {
                    let needed_len = end.saturating_sub(offset);
                    if needed_len > MAX_HEADER_FETCH_BYTES {
                        return Err(IoError::Tiff(TiffError::Corrupt(
                            "GTG TIFF header/IFD exceeds 32 MiB limit",
                        )));
                    }
                    header_fetches += 1;
                    if header_fetches > MAX_HEADER_FETCH_ITERS {
                        return Err(IoError::Tiff(TiffError::Corrupt(
                            "GTG TIFF header required too many incremental range fetches",
                        )));
                    }
                    let extend_idx = chunks.iter().position(|(base, data)| {
                        let cend = base.saturating_add(data.len() as u64);
                        *base <= offset && offset <= cend && end > cend
                    });
                    let seek_window =
                        (MIN_SEEK_WINDOW << header_fetches.min(5)).min(1024 * 1024);
                    let (fetch_start, fetch_end) = if let Some(idx) = extend_idx {
                        let cend = chunks[idx].0.saturating_add(chunks[idx].1.len() as u64);
                        (cend, end.max(cend.saturating_add(seek_window)))
                    } else {
                        (offset, end.max(offset.saturating_add(seek_window)))
                    };
                    let fetch_len = fetch_end.saturating_sub(fetch_start);
                    if total_fetched.saturating_add(fetch_len) > MAX_HEADER_FETCH_BYTES {
                        return Err(IoError::Tiff(TiffError::Corrupt(
                            "GTG TIFF header/IFD exceeds 32 MiB limit",
                        )));
                    }
                    let more = source
                        .fetch_range_with_meta(fetch_start, fetch_end, Some(&validator))
                        .await?
                        .bytes;
                    if more.is_empty() || fetch_start.saturating_add(more.len() as u64) < end {
                        return Err(IoError::Tiff(TiffError::NeedMoreBytes {
                            required: end,
                            available: fetch_start.saturating_add(more.len() as u64),
                        }));
                    }
                    total_fetched = total_fetched.saturating_add(more.len() as u64);
                    if let Some(idx) = extend_idx {
                        chunks[idx].1.extend_from_slice(&more);
                    } else {
                        chunks.push((fetch_start, more.to_vec()));
                    }
                }
                Err(e) => return Err(IoError::Tiff(e)),
            }
        };

        let cog = self.store.wrap_gtg_opened_cog(
            url.to_string(),
            gtg.cog_index.clone(),
            source,
            Some(validator),
        )?;
        Ok(Arc::new(OpenedGtg { gtg, cog }))
    }

    /// Resolve a horizontal or vertical GTG grid for `candidates` and prefetch ONLY the blocks
    /// intersecting `wgs84_bounds` (`[min_lon, min_lat, max_lon, max_lat]`) via `CogStore`.
    pub async fn resolve_grid_for_bounds(
        &self,
        candidates: &[&str],
        wgs84_bounds: [f64; 4],
        interp_crs: Option<&CrsModel>,
    ) -> Result<Option<Arc<GtgGrid>>, IoError> {
        for &name in candidates {
            let Some(opened) = self.get_or_open_gtg(name).await? else {
                continue;
            };
            let needed = required_gtg_tiles_for_bounds(&opened.gtg, wgs84_bounds, interp_crs);
            if needed.is_empty() {
                continue;
            }
            let grid = self
                .fetch_tiles_and_build_grid(&opened, &needed, interp_crs)
                .await?;
            return Ok(Some(Arc::new(grid)));
        }
        Ok(None)
    }

    /// Convenience helper to resolve a [`VerticalDatum`] geoid grid covering `wgs84_bounds`.
    pub async fn resolve_vertical_grid(
        &self,
        datum: VerticalDatum,
        wgs84_bounds: [f64; 4],
    ) -> Result<Option<Arc<GtgGrid>>, IoError> {
        let candidates = datum.grid_candidates();
        if candidates.is_empty() {
            return Ok(None);
        }
        self.resolve_grid_for_bounds(candidates, wgs84_bounds, None)
            .await
    }

    async fn fetch_tiles_and_build_grid(
        &self,
        opened: &OpenedGtg,
        needed: &[(usize, u32, u32)],
        interp_crs: Option<&CrsModel>,
    ) -> Result<GtgGrid, IoError> {
        // Group needed (tx, ty) tiles by subgrid index so each subgrid issues one coalesced
        // `CogStore::get_blocks_unmasked` batch.
        let mut by_subgrid: HashMap<usize, Vec<(u32, u32)>> = HashMap::new();
        for &(s_idx, tx, ty) in needed {
            let list = by_subgrid.entry(s_idx).or_default();
            if !list.contains(&(tx, ty)) {
                list.push((tx, ty));
            }
        }

        let mut tile_map: HashMap<(usize, u32, u32), Arc<[f64]>> = HashMap::new();

        for (s_idx, coords) in by_subgrid {
            let meta = &opened.gtg.subgrids[s_idx];
            let ifd_idx = meta.ifd_index;
            let ifd = &opened.cog.index.ifds[ifd_idx];
            let n_bands = ifd.samples_per_pixel as usize;
            let tile_px = (ifd.tile_width as usize).saturating_mul(ifd.tile_height as usize);

            match ifd.planar_config {
                PlanarConfig::Chunky => {
                    let indices: Vec<Option<u32>> = coords
                        .iter()
                        .map(|&(tx, ty)| Some(ifd.tile_index(tx, ty, 0) as u32))
                        .collect();
                    let decoded = self
                        .store
                        .get_blocks_unmasked(&opened.cog, ifd_idx, &indices)
                        .await?;
                    for (&(tx, ty), tile_opt) in coords.iter().zip(decoded.iter()) {
                        let Some(dt) = tile_opt else { continue };
                        let mut buf = Vec::with_capacity(n_bands * tile_px);
                        for b in 0..n_bands {
                            if let Some(band) = dt.bands.get(b) {
                                append_band_samples_f64(&band.data, tile_px, &mut buf);
                            } else {
                                buf.resize(buf.len() + tile_px, f64::NAN);
                            }
                        }
                        tile_map.insert((s_idx, tx, ty), Arc::<[f64]>::from(buf));
                    }
                }
                PlanarConfig::Planar => {
                    let mut indices = Vec::with_capacity(coords.len() * n_bands);
                    for &(tx, ty) in &coords {
                        for b in 0..n_bands {
                            indices.push(Some(ifd.tile_index(tx, ty, b as u16) as u32));
                        }
                    }
                    let decoded = self
                        .store
                        .get_blocks_unmasked(&opened.cog, ifd_idx, &indices)
                        .await?;
                    for (ci, &(tx, ty)) in coords.iter().enumerate() {
                        let mut buf = Vec::with_capacity(n_bands * tile_px);
                        for b in 0..n_bands {
                            let slot = ci * n_bands + b;
                            if let Some(dt) = decoded.get(slot).and_then(|o| o.as_ref())
                                && let Some(band) = dt.bands.first()
                            {
                                append_band_samples_f64(&band.data, tile_px, &mut buf);
                            } else {
                                buf.resize(buf.len() + tile_px, f64::NAN);
                            }
                        }
                        tile_map.insert((s_idx, tx, ty), Arc::<[f64]>::from(buf));
                    }
                }
            }
        }

        Ok(GtgGrid::from_gtg_index_with(
            &opened.gtg,
            interp_crs.cloned(),
            |s_idx, tx, ty| tile_map.get(&(s_idx, tx, ty)).cloned(),
        ))
    }
}

fn append_band_samples_f64(data: &BandData, tile_px: usize, out: &mut Vec<f64>) {
    match data {
        BandData::F64(slice) => {
            let n = slice.len().min(tile_px);
            out.extend_from_slice(&slice[..n]);
            if n < tile_px {
                out.resize(out.len() + (tile_px - n), f64::NAN);
            }
        }
        BandData::F32(slab) => {
            let slice = slab.as_slice();
            let n = slice.len().min(tile_px);
            out.extend(slice[..n].iter().map(|&v| v as f64));
            if n < tile_px {
                out.resize(out.len() + (tile_px - n), f64::NAN);
            }
        }
        BandData::U16 { data, nodata } => {
            let n = data.len().min(tile_px);
            out.extend(data[..n].iter().map(|&v| {
                if *nodata == Some(v) {
                    f64::NAN
                } else {
                    v as f64
                }
            }));
            if n < tile_px {
                out.resize(out.len() + (tile_px - n), f64::NAN);
            }
        }
        BandData::U8 { data, nodata } => {
            let n = data.len().min(tile_px);
            out.extend(data[..n].iter().map(|&v| {
                if *nodata == Some(v) {
                    f64::NAN
                } else {
                    v as f64
                }
            }));
            if n < tile_px {
                out.resize(out.len() + (tile_px - n), f64::NAN);
            }
        }
        BandData::RgbU8Channel {
            rgb,
            channel,
            nodata,
        } => {
            let n = (rgb.len() / 3).min(tile_px);
            let ch = *channel as usize;
            for i in 0..n {
                let v = rgb[i * 3 + ch];
                out.push(if *nodata == Some(v) { f64::NAN } else { v as f64 });
            }
            if n < tile_px {
                out.resize(out.len() + (tile_px - n), f64::NAN);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_proj::ShiftGrid;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Build a synthetic multi-tile GTG GeoTIFF (`Compression::Deflate`) in memory:
    /// - If `horizontal == true`: 2-band Float64 with coarse 8x8 parent (two 4x8 tiles: left/right)
    ///   plus a 4x4 `SubIFDs` (330) child refinement patch in the right half (`arc-second` or `metre`).
    /// - If `horizontal == false`: 1-band Float32 global `0..360` vertical geoid grid (8x4, two 4x4 tiles).
    fn build_synthetic_gtg_tiff(horizontal: bool, units_metres: bool) -> Vec<u8> {
        let mut buf = vec![0u8; 8];
        buf[0..2].copy_from_slice(b"II");
        buf[2..4].copy_from_slice(&42u16.to_le_bytes());

        let push_bytes = |b: &mut Vec<u8>, data: &[u8]| -> u32 {
            let off = b.len() as u32;
            b.extend_from_slice(data);
            if b.len() % 2 == 1 {
                b.push(0);
            }
            off
        };
        let push_f64s = |b: &mut Vec<u8>, vals: &[f64]| -> u32 {
            let mut raw = Vec::with_capacity(vals.len() * 8);
            for &v in vals {
                raw.extend_from_slice(&v.to_le_bytes());
            }
            push_bytes(b, &raw)
        };
        let push_u16s = |b: &mut Vec<u8>, vals: &[u16]| -> u32 {
            let mut raw = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                raw.extend_from_slice(&v.to_le_bytes());
            }
            push_bytes(b, &raw)
        };
        let push_u32s = |b: &mut Vec<u8>, vals: &[u32]| -> u32 {
            let mut raw = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                raw.extend_from_slice(&v.to_le_bytes());
            }
            push_bytes(b, &raw)
        };
        let write_ifd = |b: &mut Vec<u8>, entries: &[(u16, u16, u32, u32)], next_ifd: u32| -> u32 {
            let off = b.len() as u32;
            b.extend_from_slice(&(entries.len() as u16).to_le_bytes());
            for &(t, ty, c, v) in entries {
                b.extend_from_slice(&t.to_le_bytes());
                b.extend_from_slice(&ty.to_le_bytes());
                b.extend_from_slice(&c.to_le_bytes());
                b.extend_from_slice(&v.to_le_bytes());
            }
            b.extend_from_slice(&next_ifd.to_le_bytes());
            off
        };

        let gk_point_off = push_u16s(&mut buf, &[1, 1, 0, 1, 1025, 0, 1, 2]);

        if horizontal {
            // Coarse parent: 8x8, tile_width=4, tile_height=8 => 2 tiles:
            //   tile 0: cols 0..4 (lon -104..-101)
            //   tile 1: cols 4..8 (lon -100..-97)
            //   lat: 44..37 (dy = 1 deg)
            let unit_name = if units_metres { "metre" } else { "arc-second" };
            let (d0, d1) = if units_metres {
                ("northing_offset", "easting_offset")
            } else {
                ("latitude_offset", "longitude_offset")
            };
            let xml = format!(
                "<GDALMetadata>\
                 <Item name=\"AREA_OR_POINT\">Point</Item>\
                 <Item name=\"TYPE\">HORIZONTAL_OFFSET</Item>\
                 <Item name=\"DESCRIPTION\" sample=\"0\">{d0}</Item>\
                 <Item name=\"UNIT\" sample=\"0\">{unit_name}</Item>\
                 <Item name=\"DESCRIPTION\" sample=\"1\">{d1}</Item>\
                 <Item name=\"UNIT\" sample=\"1\">{unit_name}</Item>\
                 </GDALMetadata>\0"
            );
            let xml_off = push_bytes(&mut buf, xml.as_bytes());
            let bps_inline = u32::from_le_bytes([64, 0, 64, 0]);
            let sf_inline = u32::from_le_bytes([3, 0, 3, 0]);

            // Child SubIFD: 4x4 covering [-99.5..-98.0] x [41.5..40.0], dx=0.5, dy=0.5
            // Shift = (dlat/dn = 3.0, dlon/de = -4.0)
            let mut c_raw = Vec::with_capacity(4 * 4 * 2 * 8);
            for _ in 0..16 {
                c_raw.extend_from_slice(&3.0f64.to_le_bytes());
                c_raw.extend_from_slice(&(-4.0f64).to_le_bytes());
            }
            let c_tile_off = push_bytes(&mut buf, &c_raw);
            let c_ps_off = push_f64s(&mut buf, &[0.5, 0.5, 0.0]);
            let c_tp_off = push_f64s(&mut buf, &[0.0, 0.0, 0.0, -99.5, 41.5, 0.0]);
            let child_ifd = write_ifd(
                &mut buf,
                &[
                    (256, 4, 1, 4),
                    (257, 4, 1, 4),
                    (258, 3, 2, bps_inline),
                    (259, 3, 1, 1),
                    (277, 3, 1, 2),
                    (322, 4, 1, 4),
                    (323, 4, 1, 4),
                    (324, 4, 1, c_tile_off),
                    (325, 4, 1, c_raw.len() as u32),
                    (339, 3, 2, sf_inline),
                    (33550, 12, 3, c_ps_off),
                    (33922, 12, 6, c_tp_off),
                ],
                0,
            );

            // Parent tile 0 (left) & tile 1 (right): shift = (1.5, -2.5)
            let mut p_tile0 = Vec::with_capacity(4 * 8 * 2 * 8);
            let mut p_tile1 = Vec::with_capacity(4 * 8 * 2 * 8);
            for _ in 0..(4 * 8) {
                p_tile0.extend_from_slice(&1.5f64.to_le_bytes());
                p_tile0.extend_from_slice(&(-2.5f64).to_le_bytes());
                p_tile1.extend_from_slice(&1.5f64.to_le_bytes());
                p_tile1.extend_from_slice(&(-2.5f64).to_le_bytes());
            }
            // Place tile pixel data well after header (128+ KiB? No, keep small for unit tests,
            // and check Range offsets to verify untouched tile 0 is NOT fetched!).
            let pt0_off = push_bytes(&mut buf, &p_tile0);
            let pt1_off = push_bytes(&mut buf, &p_tile1);
            let pt_offs = push_u32s(&mut buf, &[pt0_off, pt1_off]);
            let pt_cnts = push_u32s(&mut buf, &[p_tile0.len() as u32, p_tile1.len() as u32]);
            let p_ps_off = push_f64s(&mut buf, &[1.0, 1.0, 0.0]);
            let p_tp_off = push_f64s(&mut buf, &[0.0, 0.0, 0.0, -104.0, 44.0, 0.0]);
            let root_ifd = write_ifd(
                &mut buf,
                &[
                    (256, 4, 1, 8),
                    (257, 4, 1, 8),
                    (258, 3, 2, bps_inline),
                    (259, 3, 1, 1),
                    (277, 3, 1, 2),
                    (322, 4, 1, 4),
                    (323, 4, 1, 8),
                    (324, 4, 2, pt_offs),
                    (325, 4, 2, pt_cnts),
                    (330, 13, 1, child_ifd),
                    (339, 3, 2, sf_inline),
                    (33550, 12, 3, p_ps_off),
                    (33922, 12, 6, p_tp_off),
                    (34735, 3, 8, gk_point_off),
                    (42112, 2, xml.len() as u32, xml_off),
                ],
                0,
            );
            buf[4..8].copy_from_slice(&root_ifd.to_le_bytes());
        } else {
            // Vertical 0..360 geoid grid: 8x4, dx=45 deg (0..315), dy=60 deg (90..-90)
            // Tile width=4, height=4 => 2 tiles (0..135 deg in tile 0, 180..315 deg in tile 1).
            // Values: N(lon, lat) = 10.0 + 0.1 * cos_approx = [10, 20, 30, 40 | 50, 60, 70, 80] per row.
            let xml = "<GDALMetadata>\
                 <Item name=\"AREA_OR_POINT\">Point</Item>\
                 <Item name=\"TYPE\">VERTICAL_OFFSET</Item>\
                 <Item name=\"positive\">up</Item>\
                 <Item name=\"DESCRIPTION\" sample=\"0\">geoid_undulation</Item>\
                 <Item name=\"UNIT\" sample=\"0\">metre</Item>\
                 </GDALMetadata>\0";
            let xml_off = push_bytes(&mut buf, xml.as_bytes());
            let mut t0 = Vec::with_capacity(4 * 4 * 4);
            let mut t1 = Vec::with_capacity(4 * 4 * 4);
            for _row in 0..4 {
                for c in 0..4 {
                    t0.extend_from_slice(&(((c + 1) * 10) as f32).to_le_bytes());
                    t1.extend_from_slice(&(((c + 5) * 10) as f32).to_le_bytes());
                }
            }
            let t0_off = push_bytes(&mut buf, &t0);
            let t1_off = push_bytes(&mut buf, &t1);
            let offs = push_u32s(&mut buf, &[t0_off, t1_off]);
            let cnts = push_u32s(&mut buf, &[t0.len() as u32, t1.len() as u32]);
            let ps_off = push_f64s(&mut buf, &[45.0, 60.0, 0.0]);
            let tp_off = push_f64s(&mut buf, &[0.0, 0.0, 0.0, 0.0, 90.0, 0.0]);
            let root_ifd = write_ifd(
                &mut buf,
                &[
                    (256, 4, 1, 8),
                    (257, 4, 1, 4),
                    (258, 3, 1, 32),
                    (259, 3, 1, 1),
                    (277, 3, 1, 1),
                    (322, 4, 1, 4),
                    (323, 4, 1, 4),
                    (324, 4, 2, offs),
                    (325, 4, 2, cnts),
                    (339, 3, 1, 3),
                    (33550, 12, 3, ps_off),
                    (33922, 12, 6, tp_off),
                    (34735, 3, 8, gk_point_off),
                    (42112, 2, xml.len() as u32, xml_off),
                ],
                0,
            );
            buf[4..8].copy_from_slice(&root_ifd.to_le_bytes());
        }
        buf
    }

    async fn spawn_mock_range_server(
        files: HashMap<String, Vec<u8>>,
    ) -> (String, Arc<AtomicUsize>, tokio::task::JoinHandle<()>) {
        use http_body_util::Full;
        use hyper::body::Bytes;
        use hyper::service::service_fn;
        use hyper::{Request, Response, StatusCode};
        use hyper_util::rt::TokioIo;

        let files = Arc::new(files);
        let req_count = Arc::new(AtomicUsize::new(0));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let count_c = Arc::clone(&req_count);

        let handle = tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
                let files_c = Arc::clone(&files);
                let count_inner = Arc::clone(&count_c);
                tokio::spawn(async move {
                    let svc = service_fn(move |req: Request<hyper::body::Incoming>| {
                        let files_r = Arc::clone(&files_c);
                        let count_r = Arc::clone(&count_inner);
                        async move {
                            count_r.fetch_add(1, Ordering::SeqCst);
                            let path = req.uri().path().trim_start_matches('/');
                            if path == "redirect-evil" {
                                return Ok::<_, hyper::Error>(
                                    Response::builder()
                                        .status(StatusCode::FOUND)
                                        .header("Location", "https://evil.example.com/secret.tif")
                                        .body(Full::new(Bytes::new()))
                                        .unwrap(),
                                );
                            }
                            let Some(data) = files_r.get(path) else {
                                return Ok(Response::builder()
                                    .status(StatusCode::NOT_FOUND)
                                    .body(Full::new(Bytes::new()))
                                    .unwrap());
                            };
                            if let Some(range_hdr) =
                                req.headers().get("range").and_then(|v| v.to_str().ok())
                                && let Some(spec) = range_hdr.strip_prefix("bytes=")
                                && let Some((s, e)) = spec.split_once('-')
                                && let (Ok(start), Ok(end_inc)) =
                                    (s.parse::<usize>(), e.parse::<usize>())
                            {
                                let s_clamped = start.min(data.len());
                                let e_excl = end_inc.saturating_add(1).min(data.len());
                                let body = data[s_clamped..e_excl].to_vec();
                                return Ok(Response::builder()
                                    .status(StatusCode::PARTIAL_CONTENT)
                                    .header(
                                        "Content-Range",
                                        format!(
                                            "bytes {s_clamped}-{}/{}",
                                            e_excl.saturating_sub(1),
                                            data.len()
                                        ),
                                    )
                                    .header("ETag", "\"gtg-test-v1\"")
                                    .body(Full::new(Bytes::from(body)))
                                    .unwrap());
                            }
                            Ok(Response::builder()
                                .status(StatusCode::OK)
                                .header("ETag", "\"gtg-test-v1\"")
                                .body(Full::new(Bytes::from(data.clone())))
                                .unwrap())
                        }
                    });
                    let _ = hyper::server::conn::http1::Builder::new()
                        .serve_connection(TokioIo::new(stream), svc)
                        .await;
                });
            }
        });
        (format!("http://{addr}/"), req_count, handle)
    }

    #[tokio::test]
    async fn local_proj_data_and_mock_http_range_server_respect_offline_guard_and_cache() {
        let horiz_arcsec = build_synthetic_gtg_tiff(true, false);
        let horiz_m = build_synthetic_gtg_tiff(true, true);
        let vert = build_synthetic_gtg_tiff(false, true);

        let mut files = HashMap::new();
        files.insert("test_horiz_arcsec.tif".to_string(), horiz_arcsec.clone());
        files.insert("test_horiz_metres.tif".to_string(), horiz_m);
        files.insert("us_nga_egm08_25.tif".to_string(), vert.clone());
        let (base_url, req_count, srv) = spawn_mock_range_server(files).await;

        // 1. Offline mode (network_enabled = false): zero HTTP requests!
        let store_off = Arc::new(CogStore::new(4 * 1024 * 1024));
        let cat_off = ProjGridCatalog::with_config(
            store_off,
            ProjGridConfig {
                local_dirs: Vec::new(),
                network_enabled: false,
                strict_grids: false,
                trusted_cdn_prefix: base_url.clone(),
            },
        );
        let missing = cat_off
            .resolve_grid_for_bounds(&["test_horiz_arcsec.tif"], [-99.2, 40.3, -98.3, 41.2], None)
            .await
            .unwrap();
        assert!(missing.is_none());
        assert_eq!(req_count.load(Ordering::SeqCst), 0, "offline mode must make 0 HTTP requests");

        // 2. Local COGZILLA_PROJ_DATA dir: resolves locally with 0 HTTP requests!
        let tmp_dir = std::env::temp_dir().join(format!(
            "cogzilla_proj_test_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&tmp_dir).unwrap();
        std::fs::write(tmp_dir.join("test_horiz_arcsec.tif"), &horiz_arcsec).unwrap();

        let store_loc = Arc::new(CogStore::new(4 * 1024 * 1024));
        let cat_loc = ProjGridCatalog::with_config(
            store_loc,
            ProjGridConfig {
                local_dirs: vec![tmp_dir.clone()],
                network_enabled: true,
                strict_grids: false,
                trusted_cdn_prefix: base_url.clone(),
            },
        );
        let grid_loc = cat_loc
            .resolve_grid_for_bounds(&["test_horiz_arcsec.tif"], [-99.2, 40.3, -98.3, 41.2], None)
            .await
            .unwrap()
            .expect("local GTG grid");
        assert_eq!(req_count.load(Ordering::SeqCst), 0, "local dir must take priority over network");
        // Inside child SubIFD patch: shift = (-4.0 arcsec lon, +3.0 arcsec lat)
        let (dlon, dlat) = grid_loc.shift_deg(-98.7, 40.8).unwrap();
        assert!(((dlon * 3600.0) + 4.0).abs() < 1e-11);
        assert!(((dlat * 3600.0) - 3.0).abs() < 1e-11);
        // Outside child SubIFD, inside parent: (-102.5, 42.5) -> need parent tile 0 too if in bounds
        let grid_parent = cat_loc
            .resolve_grid_for_bounds(&["test_horiz_arcsec.tif"], [-103.0, 42.0, -102.0, 43.0], None)
            .await
            .unwrap()
            .unwrap();
        let (pdlon, pdlat) = grid_parent.shift_deg(-102.5, 42.5).unwrap();
        assert!(((pdlon * 3600.0) + 2.5).abs() < 1e-11);
        assert!(((pdlat * 3600.0) - 1.5).abs() < 1e-11);
        let _ = std::fs::remove_dir_all(&tmp_dir);

        // 3. Network mode against mock Range server: fetches header + touched blocks, caches repeat
        let store_net = Arc::new(CogStore::new(4 * 1024 * 1024).without_range_coalescing());
        let cat_net = ProjGridCatalog::with_config(
            store_net,
            ProjGridConfig {
                local_dirs: Vec::new(),
                network_enabled: true,
                strict_grids: false,
                trusted_cdn_prefix: base_url.clone(),
            },
        );
        let g_vert = cat_net
            .resolve_vertical_grid(VerticalDatum::Egm2008, [-46.0, -5.0, 5.0, 5.0])
            .await
            .unwrap()
            .expect("remote vertical grid");
        let n_seam = g_vert.vertical_offset_m(-22.5, 0.0).unwrap();
        // -22.5 deg == 337.5 deg: halfway between col 7 (315 deg -> 80) and col 0 (360/0 deg -> 10) = 45.0 m!
        assert!((n_seam - 45.0).abs() < 1e-5, "remote seam N={n_seam}");
        let after_first = req_count.load(Ordering::SeqCst);
        assert!(after_first > 0);
        // Repeat request for same bbox hits CogStore RAM block cache -> 0 new HTTP requests!
        let _ = cat_net
            .resolve_vertical_grid(VerticalDatum::Egm2008, [-46.0, -5.0, 5.0, 5.0])
            .await
            .unwrap()
            .unwrap();
        assert_eq!(req_count.load(Ordering::SeqCst), after_first, "warm block cache must make 0 HTTP requests");

        // 4. Metre-unit horizontal fixture via mock Range server
        let g_m = cat_net
            .resolve_grid_for_bounds(&["test_horiz_metres.tif"], [-99.2, 40.3, -98.3, 41.2], None)
            .await
            .unwrap()
            .unwrap();
        let (dlon_m, dlat_m) = g_m.shift_deg(-98.7, 40.8).unwrap();
        let (m_lon, m_lat) = cogzilla_proj::Ellipsoid::WGS84.meters_per_degree(40.8);
        assert!(((dlon_m * m_lon) + 4.0).abs() < 1e-9);
        assert!(((dlat_m * m_lat) - 3.0).abs() < 1e-9);

        // 5. Cross-origin redirect outside trusted CDN prefix must be refused!
        assert!(!url_matches_trusted_cdn_prefix(
            "https://evil.example.com/secret.tif",
            TRUSTED_PROJ_CDN_PREFIX
        ));
        assert!(url_matches_trusted_cdn_prefix(
            "https://cdn.proj.org/us_nga_egm08_25.tif",
            TRUSTED_PROJ_CDN_PREFIX
        ));
        assert!(!url_matches_trusted_cdn_prefix(
            "https://cdn.proj.org.evil.com/us_nga_egm08_25.tif",
            TRUSTED_PROJ_CDN_PREFIX
        ));
        let redir_err = cat_net
            .get_or_open_gtg("redirect-evil")
            .await;
        assert!(redir_err.is_err(), "cross-origin redirect must be refused");

        srv.abort();
    }
}
