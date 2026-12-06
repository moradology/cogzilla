//! Pure-Rust RPC00B sensor-model resolution and single-pass cached DEM orthorectification
//! (`?rpc_height=`, `?dem_url=`, `?rpc_height_offset=`, `?rpc=`).

use std::sync::Arc;

use cogzilla_codec::DecodedTile;
use cogzilla_io::OpenedCog;
use cogzilla_proj::{CrsModel, ElevationSampler, LonDomain, RpcModel};
use cogzilla_tiff::CogIndex;

use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::error::TilerError;

/// Maximum DEM blocks prefetched for a single tile/bbox/batch request to prevent OOM on global spans.
#[cfg(not(target_arch = "wasm32"))]
const MAX_PREFETCHED_DEM_BLOCKS: usize = 256;

/// Request-level orthorectification options parsed from query parameters.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct OrthoOptions {
    /// Explicit `?rpc=true|false` override when a GeoTIFF carries both GeoTransform/GCPs and RPCs.
    pub rpc_override: Option<bool>,
    /// Constant WGS84 ellipsoidal height override `?rpc_height=<meters>` (defaults to `HEIGHT_OFF`).
    pub rpc_height: Option<f64>,
    /// Optional reference DEM COG URI `?dem_url=<uri>` (opened via `TileEngine::open_cog` / `check_uri_allowed`).
    pub dem_url: Option<String>,
    /// Geoid undulation `N` (`?rpc_height_offset=<meters>`, default `0.0`) added to sampled orthometric
    /// DEM elevation `H` (`h = H + N`).
    pub rpc_height_offset: f64,
}

impl OrthoOptions {
    #[inline]
    pub fn is_explicitly_requested(&self) -> bool {
        self.rpc_override == Some(true) || self.rpc_height.is_some() || self.dem_url.is_some()
    }
}

/// Active RPC sensor model and fallback ellipsoidal height for a single COG request.
#[derive(Debug, Clone)]
pub struct ResolvedCogRpc {
    pub model: RpcModel,
    pub base_height: f64,
}

/// Determine whether RPC orthorectification is active for `cog` under `opts`, preserving the
/// existing GeoTransform/GCP fast path on dual-georeferenced GeoTIFFs unless explicitly requested.
pub fn resolve_cog_rpc(
    cog: &OpenedCog,
    opts: &OrthoOptions,
) -> Result<Option<ResolvedCogRpc>, TilerError> {
    if opts.rpc_override == Some(true) && cog.index.rpc.is_none() {
        return Err(TilerError::BadRequest(
            "dataset has no valid RPC coefficients (rpc=true requested)".into(),
        ));
    }
    if (opts.rpc_height.is_some() || opts.dem_url.is_some()) && cog.index.rpc.is_none() {
        return Err(TilerError::BadRequest(
            "'rpc_height' and 'dem_url' require a dataset with valid RPC coefficients".into(),
        ));
    }
    if opts.rpc_override == Some(false) {
        if !cog.index.has_geo_transform {
            return Err(TilerError::BadRequest(
                "dataset is RPC-only (missing GeoTransform/GCPs); cannot disable RPC with rpc=false"
                    .into(),
            ));
        }
        return Ok(None);
    }

    let use_rpc = if !cog.index.has_geo_transform {
        cog.index.rpc.is_some()
    } else {
        opts.is_explicitly_requested()
    };
    if !use_rpc {
        return Ok(None);
    }

    let Some(ref rpc_coeffs) = cog.index.rpc else {
        return Ok(None);
    };
    let Some(model) = RpcModel::new((**rpc_coeffs).clone()) else {
        return Err(TilerError::BadRequest(
            "dataset RPC coefficients are degenerate or singular".into(),
        ));
    };
    let base_height = opts.rpc_height.unwrap_or_else(|| model.default_height());
    Ok(Some(ResolvedCogRpc { model, base_height }))
}

/// Select the optimal IFD index for an RPC dataset given target output resolution `(target_rx_deg, target_ry_deg)`
/// in WGS84 degrees/pixel. Works uniformly for both RPC-only TIFFs and dual GeoTransform+RPC TIFFs.
pub fn select_rpc_ifd(
    index: &CogIndex,
    model: &RpcModel,
    target_rx_deg: f64,
    target_ry_deg: f64,
) -> usize {
    if !index.has_geo_transform {
        return index.select_ifd(target_rx_deg, target_ry_deg);
    }
    let target = target_rx_deg.min(target_ry_deg);
    if !target.is_finite() || target <= 0.0 {
        return index.ifds.len().saturating_sub(1);
    }
    let (rx0, ry0) = model.nominal_deg_per_px();
    let full = index.full_res();
    let bw = full.width.max(1) as f64;
    let bh = full.height.max(1) as f64;
    let mut best = 0usize;
    for (i, ifd) in index.ifds.iter().enumerate().skip(1) {
        let sx = bw / (ifd.width.max(1) as f64);
        let sy = bh / (ifd.height.max(1) as f64);
        let res = (rx0 * sx).max(ry0 * sy);
        if res <= target * 1.05 {
            best = i;
        } else {
            break;
        }
    }
    best
}

/// Compute WGS84 `[min_lon, min_lat, max_lon, max_lat]` bounds for `cog`, using `RpcModel` when
/// RPC mode is active or `CrsModel::wgs84_bounds` otherwise.
pub fn cog_wgs84_bounds_with_ortho<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cog: &OpenedCog,
    opts: &OrthoOptions,
) -> Result<[f64; 4], TilerError> {
    if let Some(resolved) = resolve_cog_rpc(cog, opts)? {
        let full = cog.index.full_res();
        return Ok(resolved.model.wgs84_bounds(full.width, full.height, resolved.base_height));
    }
    let crs = engine.get_or_build_crs(cog)?;
    let full = cog.index.full_res();
    Ok(crs.wgs84_bounds(
        &full.pixel_to_crs,
        full.gcp_poly.as_deref(),
        full.width,
        full.height,
    ))
}

/// Compute WebMercatorQuad `(minzoom, maxzoom)` for `cog`, honouring active RPC orthorectification.
pub fn cog_web_mercator_zoom_range_with_ortho<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cog: &OpenedCog,
    opts: &OrthoOptions,
) -> Result<(u8, u8), TilerError> {
    if let Some(resolved) = resolve_cog_rpc(cog, opts)? {
        let full = cog.index.full_res();
        return Ok(resolved.model.web_mercator_zoom_range(
            full.width,
            full.height,
            resolved.base_height,
        ));
    }
    let crs = engine.get_or_build_crs(cog)?;
    let full = cog.index.full_res();
    let coarsest = cog.index.ifds.last().unwrap_or(full);
    let ov_factor = (full.width as f64 / coarsest.width.max(1) as f64)
        .max(full.height as f64 / coarsest.height.max(1) as f64);
    Ok(crs.web_mercator_zoom_range(&full.pixel_to_crs, full.width, full.height, ov_factor))
}

/// Compute TMS `(minzoom, maxzoom)` for `cog`, honouring active RPC orthorectification.
pub fn cog_tms_zoom_range_with_ortho<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cog: &OpenedCog,
    tms: &str,
    opts: &OrthoOptions,
) -> Result<(u8, u8), TilerError> {
    if let Some(resolved) = resolve_cog_rpc(cog, opts)? {
        let full = cog.index.full_res();
        if tms == "WorldCRS84Quad" || tms == "WGS1984Quad" {
            return Ok(resolved.model.world_crs84_zoom_range(
                full.width,
                full.height,
                resolved.base_height,
            ));
        }
        return Ok(resolved.model.web_mercator_zoom_range(
            full.width,
            full.height,
            resolved.base_height,
        ));
    }
    let crs = engine.get_or_build_crs(cog)?;
    let full = cog.index.full_res();
    let coarsest = cog.index.ifds.last().unwrap_or(full);
    let ov_factor = (full.width as f64 / coarsest.width.max(1) as f64)
        .max(full.height as f64 / coarsest.height.max(1) as f64);
    if let Some(tms_def) = cogzilla_tms::lookup_tms(tms) {
        Ok(tms_def.zoom_range_for_cog(&crs, &full.pixel_to_crs, full.width, full.height, ov_factor))
    } else if tms == "WorldCRS84Quad" {
        Ok(crs.world_crs84_zoom_range(&full.pixel_to_crs, full.width, full.height, ov_factor))
    } else {
        Ok(crs.web_mercator_zoom_range(&full.pixel_to_crs, full.width, full.height, ov_factor))
    }
}

/// Single-pass prefetched DEM block patch in memory for zero-I/O per-pixel `h(lon, lat)` evaluation.
pub struct PrefetchedDem {
    crs: CrsModel,
    ifds: Arc<[cogzilla_tiff::IfdMeta]>,
    ifd_idx: usize,
    tx0: u32,
    ty0: u32,
    grid_w: u32,
    grid_h: u32,
    tiles: Vec<Option<Arc<DecodedTile>>>,
    scale: f64,
    offset: f64,
    height_offset: f64,
    lon_domain: LonDomain,
    subcell_relief: bool,
}

impl std::fmt::Debug for PrefetchedDem {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PrefetchedDem")
            .field("crs", &self.crs)
            .field("ifd_idx", &self.ifd_idx)
            .field("grid_w", &self.grid_w)
            .field("grid_h", &self.grid_h)
            .field("tile_count", &self.tiles.len())
            .finish_non_exhaustive()
    }
}

impl PrefetchedDem {
    fn empty() -> Self {
        Self {
            crs: CrsModel::Geographic,
            ifds: Arc::default(),
            ifd_idx: 0,
            tx0: 0,
            ty0: 0,
            grid_w: 0,
            grid_h: 0,
            tiles: Vec::new(),
            scale: 1.0,
            offset: 0.0,
            height_offset: 0.0,
            lon_domain: LonDomain::NONE,
            subcell_relief: false,
        }
    }

    #[inline(always)]
    fn read_px(&self, ifd: &cogzilla_tiff::IfdMeta, px: i64, py: i64) -> f64 {
        if px < 0 || py < 0 || px >= ifd.width as i64 || py >= ifd.height as i64 {
            return f64::NAN;
        }
        let tx = (px as u32) / ifd.tile_width;
        let ty = (py as u32) / ifd.tile_height;
        if tx < self.tx0
            || ty < self.ty0
            || tx >= self.tx0 + self.grid_w
            || ty >= self.ty0 + self.grid_h
        {
            return f64::NAN;
        }
        let idx = ((ty - self.ty0) * self.grid_w + (tx - self.tx0)) as usize;
        let Some(tile) = self.tiles.get(idx).and_then(|o| o.as_ref()) else {
            return f64::NAN;
        };
        let Some(band) = tile.bands.first() else {
            return f64::NAN;
        };
        let lx = ((px as u32) % ifd.tile_width) as usize;
        let ly = ((py as u32) % ifd.tile_height) as usize;
        let pidx = ly * (ifd.tile_width as usize) + lx;
        let raw = band.data.get_f64(pidx);
        if raw.is_finite() {
            raw * self.scale + self.offset
        } else {
            f64::NAN
        }
    }
}

impl ElevationSampler for PrefetchedDem {
    #[inline]
    fn sample_lonlat(&self, lon_deg: f64, lat_deg: f64) -> Option<f64> {
        if self.grid_w == 0 || self.grid_h == 0 || !lon_deg.is_finite() || !lat_deg.is_finite() {
            return None;
        }
        let (sx, sy) = self.crs.from_lonlat_deg(lon_deg, lat_deg);
        let sx = self.lon_domain.wrap_lon_into_domain(sx);
        if !sx.is_finite() || !sy.is_finite() {
            return None;
        }
        let ifd = self.ifds.get(self.ifd_idx)?;
        let (col_f, row_f) = ifd.crs_to_pixel_pt(sx, sy);
        if !col_f.is_finite() || !row_f.is_finite() {
            return None;
        }
        let u = col_f - 0.5;
        let v = row_f - 0.5;
        let fw = ifd.width as f64;
        let fh = ifd.height as f64;
        if u < -0.5 || u > fw - 0.5 || v < -0.5 || v > fh - 0.5 {
            return None;
        }
        let x0 = u.floor() as i64;
        let y0 = v.floor() as i64;
        let fx = u - (x0 as f64);
        let fy = v - (y0 as f64);
        let weights = [
            (x0, y0, (1.0 - fx) * (1.0 - fy)),
            (x0 + 1, y0, fx * (1.0 - fy)),
            (x0, y0 + 1, (1.0 - fx) * fy),
            (x0 + 1, y0 + 1, fx * fy),
        ];
        let mut sum = 0.0f64;
        let mut wsum = 0.0f64;
        let mut wtot = 0.0f64;
        for (px, py, w) in weights {
            if px >= 0 && px < ifd.width as i64 && py >= 0 && py < ifd.height as i64 {
                wtot += w;
                let val = self.read_px(ifd, px, py);
                if val.is_finite() {
                    sum += val * w;
                    wsum += w;
                }
            }
        }
        if wsum >= 0.5 * wtot && wsum > 1e-6 {
            Some((sum / wsum) + self.height_offset)
        } else {
            None
        }
    }

    #[inline(always)]
    fn may_have_subcell_relief(&self) -> bool {
        self.subcell_relief
    }
}

/// Prefetch all DEM COG blocks intersecting `wgs_bounds` (`[min_lon, min_lat, max_lon, max_lat]`)
/// in a single coalesced `CogStore::get_blocks` call, enforcing SSRF `check_uri_allowed` via
/// `engine.open_cog(dem_url)`.
#[cfg(target_arch = "wasm32")]
pub async fn prefetch_dem_for_wgs84_bounds<S: CogBlockStore>(
    _engine: &TilerContext<S>,
    _dem_url: &str,
    _wgs_bounds: [f64; 4],
    _target_deg_res: (f64, f64),
    _height_offset: f64,
) -> Result<PrefetchedDem, TilerError> {
    Err(TilerError::NotImplemented(
        "orthorectification DEM prefetch is not enabled on wasm32".into(),
    ))
}

#[cfg(not(target_arch = "wasm32"))]
pub async fn prefetch_dem_for_wgs84_bounds<S: CogBlockStore>(
    engine: &TilerContext<S>,
    dem_url: &str,
    wgs_bounds: [f64; 4],
    target_deg_res: (f64, f64),
    height_offset: f64,
) -> Result<PrefetchedDem, TilerError> {
    cogzilla_io::check_uri_allowed(dem_url)?;
    let dem_cog = engine.open_cog(dem_url).await?;
    let dem_crs = engine.get_or_build_crs(&dem_cog)?;
    if dem_cog.index.full_res().samples_per_pixel == 0 {
        return Err(TilerError::BadRequest("DEM dataset has 0 bands".into()));
    }

    let [w, s, e, n] = wgs_bounds;
    if !w.is_finite() || !s.is_finite() || !e.is_finite() || !n.is_finite() || w > e || s > n {
        return Ok(PrefetchedDem::empty());
    }

    // Map target WGS84 degree resolution to DEM CRS resolution for optimal overview selection.
    let cx = 0.5 * (w + e);
    let cy = 0.5 * (s + n);
    let (dem_rx, dem_ry) = {
        let dlon = target_deg_res.0.abs().max(1e-9);
        let dlat = target_deg_res.1.abs().max(1e-9);
        let (x0, y0) = dem_crs.from_lonlat_deg(cx, cy);
        let (x1, y1) = dem_crs.from_lonlat_deg(cx + dlon, cy);
        let (x2, y2) = dem_crs.from_lonlat_deg(cx, cy + dlat);
        let rx = (x1 - x0).hypot(y1 - y0);
        let ry = (x2 - x0).hypot(y2 - y0);
        if rx.is_finite() && ry.is_finite() && rx > 0.0 && ry > 0.0 {
            (rx, ry)
        } else {
            (dlon, dlat)
        }
    };

    let mut dem_ifd_idx = dem_cog.index.select_ifd(dem_rx, dem_ry);
    let full = dem_cog.index.full_res();
    let full_lon_domain = dem_crs.lon_domain(&full.pixel_to_crs, full.width);

    let compute_tile_range = |ifd_idx: usize| -> Option<(u32, u32, u32, u32)> {
        let ifd = &dem_cog.index.ifds[ifd_idx];
        let mut cmin = f64::INFINITY;
        let mut cmax = f64::NEG_INFINITY;
        let mut rmin = f64::INFINITY;
        let mut rmax = f64::NEG_INFINITY;
        for iy in 0..=4 {
            let lat = s + (n - s) * (iy as f64 / 4.0);
            for ix in 0..=4 {
                let lon = w + (e - w) * (ix as f64 / 4.0);
                let (sx, sy) = dem_crs.from_lonlat_deg(lon, lat);
                let sx = full_lon_domain.wrap_lon_into_domain(sx);
                if sx.is_finite() && sy.is_finite() {
                    let (col, row) = ifd.crs_to_pixel_pt(sx, sy);
                    if col.is_finite() && row.is_finite() {
                        cmin = cmin.min(col);
                        cmax = cmax.max(col);
                        rmin = rmin.min(row);
                        rmax = rmax.max(row);
                    }
                }
            }
        }
        if !cmin.is_finite() || !rmin.is_finite() {
            return None;
        }
        let c0 = (cmin.floor() as i64) - 2;
        let c1 = (cmax.ceil() as i64) + 2;
        let r0 = (rmin.floor() as i64) - 2;
        let r1 = (rmax.ceil() as i64) + 2;
        let iw = ifd.width as i64;
        let ih = ifd.height as i64;
        if c1 < 0 || c0 >= iw || r1 < 0 || r0 >= ih {
            return None;
        }
        let tx0 = (c0.clamp(0, iw - 1) as u32) / ifd.tile_width;
        let tx1 = ((c1.clamp(0, iw - 1) as u32) / ifd.tile_width)
            .min(ifd.tiles_across.saturating_sub(1));
        let ty0 = (r0.clamp(0, ih - 1) as u32) / ifd.tile_height;
        let ty1 = ((r1.clamp(0, ih - 1) as u32) / ifd.tile_height)
            .min(ifd.tiles_down.saturating_sub(1));
        Some((tx0, tx1, ty0, ty1))
    };

    let Some(mut range) = compute_tile_range(dem_ifd_idx) else {
        return Ok(PrefetchedDem::empty());
    };

    // If a coarse request touches > MAX_PREFETCHED_DEM_BLOCKS, step down to a coarser overview if available.
    while ((range.1 - range.0 + 1) as usize) * ((range.3 - range.2 + 1) as usize)
        > MAX_PREFETCHED_DEM_BLOCKS
    {
        if dem_ifd_idx + 1 < dem_cog.index.ifds.len() {
            dem_ifd_idx += 1;
            if let Some(next_r) = compute_tile_range(dem_ifd_idx) {
                range = next_r;
                continue;
            }
            return Ok(PrefetchedDem::empty());
        }
        return Err(TilerError::BadRequest(format!(
            "DEM query touches {} blocks, exceeding limit ({MAX_PREFETCHED_DEM_BLOCKS})",
            ((range.1 - range.0 + 1) as usize) * ((range.3 - range.2 + 1) as usize)
        )));
    }

    let (tx0, tx1, ty0, ty1) = range;
    let dem_ifd = &dem_cog.index.ifds[dem_ifd_idx];
    let grid_w = tx1 - tx0 + 1;
    let grid_h = ty1 - ty0 + 1;
    let mut indices = Vec::with_capacity((grid_w * grid_h) as usize);
    for ty in ty0..=ty1 {
        for tx in tx0..=tx1 {
            indices.push(Some(dem_ifd.tile_index(tx, ty, 0) as u32));
        }
    }
    let tiles = engine.get_blocks(&dem_cog, dem_ifd_idx, &indices).await?;
    let scale = dem_cog.index.scales_f64.first().copied().unwrap_or(1.0);
    let offset = dem_cog.index.offsets_f64.first().copied().unwrap_or(0.0);

    // Check if one 16x16 grid cell spans more than 1 DEM pixel in either axis.
    let (dem_ifd_rx, dem_ifd_ry) = dem_ifd.pixel_resolution();
    let cell_crs_w = {
        let (x0, _) = dem_crs.from_lonlat_deg(w, cy);
        let (x1, _) = dem_crs.from_lonlat_deg(e, cy);
        (x1 - x0).abs() / 16.0
    };
    let cell_crs_h = {
        let (_, y0) = dem_crs.from_lonlat_deg(cx, s);
        let (_, y1) = dem_crs.from_lonlat_deg(cx, n);
        (y1 - y0).abs() / 16.0
    };
    let subcell_relief = (dem_ifd_rx > 0.0 && cell_crs_w > dem_ifd_rx * 1.1)
        || (dem_ifd_ry > 0.0 && cell_crs_h > dem_ifd_ry * 1.1);

    Ok(PrefetchedDem {
        crs: dem_crs,
        ifds: Arc::clone(&dem_cog.index.ifds),
        ifd_idx: dem_ifd_idx,
        tx0,
        ty0,
        grid_w,
        grid_h,
        tiles,
        scale,
        offset,
        height_offset,
        lon_domain: full_lon_domain,
        subcell_relief,
    })
}

/// Prefetch DEM elevations covering a batch of `(lon, lat)` query points in a single coalesced read.
pub async fn prefetch_dem_for_points<S: CogBlockStore>(
    engine: &TilerContext<S>,
    dem_url: &str,
    lonlat_pts: &[(f64, f64)],
    height_offset: f64,
) -> Result<PrefetchedDem, TilerError> {
    let mut min_lon = f64::INFINITY;
    let mut min_lat = f64::INFINITY;
    let mut max_lon = f64::NEG_INFINITY;
    let mut max_lat = f64::NEG_INFINITY;
    for &(lon, lat) in lonlat_pts {
        if lon.is_finite() && lat.is_finite() && lat.abs() <= 90.0 {
            min_lon = min_lon.min(lon);
            max_lon = max_lon.max(lon);
            min_lat = min_lat.min(lat);
            max_lat = max_lat.max(lat);
        }
    }
    if !min_lon.is_finite() {
        // Still validate DEM URL & SSRF allowlist even if all query points were NaN
        cogzilla_io::check_uri_allowed(dem_url)?;
        let _ = engine.open_cog(dem_url).await?;
        return Ok(PrefetchedDem::empty());
    }
    // Pad slightly so single-point queries don't have zero-span bbox
    prefetch_dem_for_wgs84_bounds(
        engine,
        dem_url,
        [min_lon - 1e-6, min_lat - 1e-6, max_lon + 1e-6, max_lat + 1e-6],
        (1e-9, 1e-9),
        height_offset,
    )
    .await
}

/// Estimate `(target_wgs_rx_deg, target_wgs_ry_deg)` for a bounding box in `dst_crs` of dimensions `(w, h)`.
pub fn target_deg_res_for_bbox(dst_crs: &CrsModel, bbox: [f64; 4], w: usize, h: usize) -> (f64, f64) {
    let dlx = (bbox[2] - bbox[0]).abs() / (w.max(1) as f64);
    let dly = (bbox[3] - bbox[1]).abs() / (h.max(1) as f64);
    if dst_crs.is_geographic() {
        return (dlx.max(1e-9), dly.max(1e-9));
    }
    let cx = 0.5 * (bbox[0] + bbox[2]);
    let cy = 0.5 * (bbox[1] + bbox[3]);
    let (lon0, lat0) = dst_crs.to_lonlat_deg(cx, cy);
    let (lon1, lat1) = dst_crs.to_lonlat_deg(cx + dlx, cy);
    let (lon2, lat2) = dst_crs.to_lonlat_deg(cx, cy + dly);
    let rx = (lon1 - lon0).hypot(lat1 - lat0);
    let ry = (lon2 - lon0).hypot(lat2 - lat0);
    if rx.is_finite() && ry.is_finite() && rx > 0.0 && ry > 0.0 {
        (rx, ry)
    } else {
        (1e-5, 1e-5)
    }
}

/// Conservative WGS84 `[min_lon, min_lat, max_lon, max_lat]` envelope for a bounding box in `dst_crs`.
pub fn wgs84_bounds_for_dst_bbox(dst_crs: &CrsModel, bbox: [f64; 4]) -> [f64; 4] {
    if dst_crs.is_geographic() {
        return bbox;
    }
    let mut min_lon = f64::INFINITY;
    let mut min_lat = f64::INFINITY;
    let mut max_lon = f64::NEG_INFINITY;
    let mut max_lat = f64::NEG_INFINITY;
    for iy in 0..=4 {
        let y = bbox[1] + (bbox[3] - bbox[1]) * (iy as f64 / 4.0);
        for ix in 0..=4 {
            let x = bbox[0] + (bbox[2] - bbox[0]) * (ix as f64 / 4.0);
            let (lon, lat) = dst_crs.to_lonlat_deg(x, y);
            if lon.is_finite() && lat.is_finite() {
                min_lon = min_lon.min(lon);
                max_lon = max_lon.max(lon);
                min_lat = min_lat.min(lat);
                max_lat = max_lat.max(lat);
            }
        }
    }
    if min_lon.is_finite() && min_lat.is_finite() {
        [min_lon, min_lat, max_lon, max_lat]
    } else {
        [-180.0, -90.0, 180.0, 90.0]
    }
}

/// Convert a `(x, y)` coordinate in `dst_crs` to WGS84 `(lon_deg, lat_deg)`.
#[inline(always)]
pub fn dst_xy_to_lonlat_deg(dst_crs: &CrsModel, x: f64, y: f64) -> (f64, f64) {
    match dst_crs {
        CrsModel::Geographic => {
            let lon = if x > 180.0 {
                x - 360.0
            } else if x < -180.0 {
                x + 360.0
            } else {
                x
            };
            (lon, y)
        }
        CrsModel::Epsg3857 => cogzilla_proj::mercator_to_lonlat_deg(x, y),
        other => other.to_lonlat_deg(x, y),
    }
}

/// Check whether two WGS84 bounding boxes `[min_lon, min_lat, max_lon, max_lat]` intersect,
/// handling antimeridian-crossing bboxes and +/- 360 degree shifts.
pub use crate::geo::wgs84_bboxes_intersect as wgs84_boxes_intersect;

/// Geometric intersection test between a destination CRS bounding box `tb` and an RPC00B image
/// `[0..full_w, 0..full_h]` at nominal height `base_height`.
pub fn tile_box_intersects_rpc(
    model: &RpcModel,
    full_w: u32,
    full_h: u32,
    base_height: impl Into<Option<f64>>,
    dst_crs: &CrsModel,
    tb: [f64; 4],
) -> bool {
    // Terrain can shift the footprint beyond its fixed-height bounds.
    let Some(base_height) = base_height.into() else { return true };
    let rb = model.wgs84_bounds(full_w, full_h, base_height);
    let wb = wgs84_bounds_for_dst_bbox(dst_crs, tb);
    if !wgs84_boxes_intersect(rb, wb) {
        return false;
    }
    let wf = full_w as f64;
    let hf = full_h as f64;
    let [tx0, ty0, tx1, ty1] = tb;
    let pts_per_side = 8usize;
    for iy in 0..=pts_per_side {
        let y = ty0 + (ty1 - ty0) * (iy as f64 / pts_per_side as f64);
        for ix in 0..=pts_per_side {
            let x = tx0 + (tx1 - tx0) * (ix as f64 / pts_per_side as f64);
            let (lon, lat) = dst_xy_to_lonlat_deg(dst_crs, x, y);
            if lon.is_finite() && lat.is_finite() {
                let (samp, line) = model.forward_lonlat_h(lon, lat, base_height);
                if samp.is_finite()
                    && line.is_finite()
                    && samp >= -1.0
                    && samp <= wf + 1.0
                    && line >= -1.0
                    && line <= hf + 1.0
                {
                    return true;
                }
            }
        }
    }
    // Also check if image corners/center project inside tb (small RPC scene inside large coarse tile).
    for &(sx, sy) in &[
        (0.5 * wf, 0.5 * hf),
        (0.0, 0.0),
        (wf, 0.0),
        (0.0, hf),
        (wf, hf),
    ] {
        let (lon, lat) = model.inverse_pixel_h(sx, sy, base_height);
        if lon.is_finite() && lat.is_finite() {
            let (dx, dy) = dst_crs.from_lonlat_deg(lon, lat);
            if dx.is_finite() && dy.is_finite() && dx >= tx0 && dx <= tx1 && dy >= ty0 && dy <= ty1
            {
                return true;
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_io::MemoryByteStore;
    use cogzilla_tiff::RpcCoeffs;
    use cogzilla_tiff::fixture::GeoTiffBuilder;
    use cogzilla_tiff::geotiff::{GeoTiffLayout, GeoTiffSample, GeoTiffWriteOptions};

    /// Build a well-conditioned linear RPC00B model mapping lon in [10.0, 12.0], lat in [44.0, 46.0]
    /// onto a 100x100 image (samp in [0, 100], line in [0, 100]) with height_off = 250.0m.
    fn sample_rpc() -> RpcCoeffs {
        let mut line_num_coeff = [0.0; 20];
        let mut line_den_coeff = [0.0; 20];
        let mut samp_num_coeff = [0.0; 20];
        let mut samp_den_coeff = [0.0; 20];
        line_den_coeff[0] = 1.0;
        samp_den_coeff[0] = 1.0;
        // RPC00B basis is [1, L, P, H, ...]: index 1 = L (normalized lon), index 2 = P (normalized lat).
        // samp = samp_off + samp_scale * L, line = line_off + line_scale * (-P).
        samp_num_coeff[1] = 1.0;
        line_num_coeff[2] = -1.0;
        RpcCoeffs {
            err_bias: 0.0,
            err_rand: 0.0,
            line_off: 50.0,
            samp_off: 50.0,
            lat_off: 45.0,
            long_off: 11.0,
            height_off: 250.0,
            line_scale: 50.0,
            samp_scale: 50.0,
            lat_scale: 1.0,
            long_scale: 1.0,
            height_scale: 500.0,
            line_num_coeff,
            line_den_coeff,
            samp_num_coeff,
            samp_den_coeff,
            pixel_is_area: true,
        }
    }

    fn make_f32_dem_tif(width: u32, height: u32, bbox: [f64; 4], vals: &[f32]) -> bytes::Bytes {
        GeoTiffBuilder::new(width, height)
            .bounds(bbox)
            .nodata(Some(f64::NAN))
            .options(GeoTiffWriteOptions {
                tile_size: Some(16),
                ..GeoTiffWriteOptions::default()
            })
            .build_raw(1, GeoTiffSample::F32, GeoTiffLayout::Chunky, |buf| {
                for &v in vals {
                    buf.extend_from_slice(&v.to_le_bytes());
                }
            })
            .into()
    }

    fn make_u8_scene_tif(width: u32, height: u32, overviews: bool) -> bytes::Bytes {
        GeoTiffBuilder::new(width, height)
            .bounds([10.0, 44.0, 12.0, 46.0])
            .options(GeoTiffWriteOptions {
                tile_size: Some(16),
                overviews,
                ..GeoTiffWriteOptions::default()
            })
            .build_raw(1, GeoTiffSample::U8, GeoTiffLayout::Chunky, |buf| {
                for r in 0..height {
                    for c in 0..width {
                        buf.extend_from_slice(&[((r * 13 + c) % 251) as u8]);
                    }
                }
            })
            .into()
    }

    #[test]
    fn ortho_options_is_explicitly_requested_truth_table() {
        assert!(!OrthoOptions::default().is_explicitly_requested());
        assert!(!OrthoOptions {
            rpc_override: Some(false),
            rpc_height_offset: 25.0,
            ..OrthoOptions::default()
        }
        .is_explicitly_requested());
        assert!(OrthoOptions {
            rpc_override: Some(true),
            ..OrthoOptions::default()
        }
        .is_explicitly_requested());
        assert!(OrthoOptions {
            rpc_height: Some(100.0),
            ..OrthoOptions::default()
        }
        .is_explicitly_requested());
        assert!(OrthoOptions {
            dem_url: Some("mem://dem.tif".into()),
            ..OrthoOptions::default()
        }
        .is_explicitly_requested());
    }

    #[test]
    fn target_deg_res_wgs84_bounds_and_dst_xy_helpers() {
        // Geographic target resolution clamps to >= 1e-9.
        let (rx, ry) = target_deg_res_for_bbox(&CrsModel::Geographic, [0.0, 0.0, 10.0, 5.0], 100, 50);
        assert!((rx - 0.1).abs() < 1e-12);
        assert!((ry - 0.1).abs() < 1e-12);
        let (rx_tiny, ry_tiny) = target_deg_res_for_bbox(&CrsModel::Geographic, [0.0, 0.0, 0.0, 0.0], 10, 10);
        assert_eq!((rx_tiny, ry_tiny), (1e-9, 1e-9));

        // WebMercator target resolution and WGS84 envelope.
        let m_bbox = [-111_319.49, -111_325.14, 111_319.49, 111_325.14];
        let (mrx, mry) = target_deg_res_for_bbox(&CrsModel::Epsg3857, m_bbox, 200, 200);
        assert!(mrx > 0.005 && mrx < 0.02);
        assert!(mry > 0.005 && mry < 0.02);

        let wgs = wgs84_bounds_for_dst_bbox(&CrsModel::Epsg3857, m_bbox);
        assert!((wgs[0] - (-1.0)).abs() < 0.01);
        assert!((wgs[2] - 1.0).abs() < 0.01);
        assert!((wgs[1] - (-1.0)).abs() < 0.01);
        assert!((wgs[3] - 1.0).abs() < 0.01);

        // Geographic passthrough and non-finite fallback.
        assert_eq!(
            wgs84_bounds_for_dst_bbox(&CrsModel::Geographic, [1.0, 2.0, 3.0, 4.0]),
            [1.0, 2.0, 3.0, 4.0]
        );
        assert_eq!(
            wgs84_bounds_for_dst_bbox(&CrsModel::Epsg3857, [f64::NAN, 0.0, 1.0, 1.0]),
            [-180.0, -90.0, 180.0, 90.0]
        );
        assert_eq!(
            target_deg_res_for_bbox(&CrsModel::Epsg3857, [f64::NAN, 0.0, 1.0, 1.0], 10, 10),
            (1e-5, 1e-5)
        );

        // dst_xy_to_lonlat_deg wraps geographic longitudes > 180 / < -180.
        assert_eq!(dst_xy_to_lonlat_deg(&CrsModel::Geographic, 190.0, 10.0), (-170.0, 10.0));
        assert_eq!(dst_xy_to_lonlat_deg(&CrsModel::Geographic, -190.0, -10.0), (170.0, -10.0));
        assert_eq!(dst_xy_to_lonlat_deg(&CrsModel::Geographic, 15.0, 45.0), (15.0, 45.0));
        let (lon0, lat0) = dst_xy_to_lonlat_deg(&CrsModel::Epsg3857, 0.0, 0.0);
        assert!(lon0.abs() < 1e-9 && lat0.abs() < 1e-9);
    }

    #[test]
    fn tile_box_intersects_rpc_handles_overlap_disjoint_and_enclosing_tile() {
        let model = RpcModel::new(sample_rpc()).expect("valid rpc model");
        // Directly overlapping Geographic bbox.
        assert!(tile_box_intersects_rpc(
            &model,
            100,
            100,
            250.0,
            &CrsModel::Geographic,
            [10.5, 44.5, 11.5, 45.5],
        ));
        // Completely disjoint Geographic bbox.
        assert!(!tile_box_intersects_rpc(
            &model,
            100,
            100,
            250.0,
            &CrsModel::Geographic,
            [-50.0, -20.0, -40.0, -10.0],
        ));
        // Huge coarse Geographic tile completely enclosing the small RPC scene
        // (exercises the image corners/center inverse-projection branch).
        assert!(tile_box_intersects_rpc(
            &model,
            100,
            100,
            250.0,
            &CrsModel::Geographic,
            [-180.0, -85.0, 180.0, 85.0],
        ));
        // Overlapping WebMercator tile around (11.0, 45.0).
        let (mx0, my0) = CrsModel::Epsg3857.from_lonlat_deg(10.5, 44.5);
        let (mx1, my1) = CrsModel::Epsg3857.from_lonlat_deg(11.5, 45.5);
        assert!(tile_box_intersects_rpc(
            &model,
            100,
            100,
            250.0,
            &CrsModel::Epsg3857,
            [mx0, my0, mx1, my1],
        ));
    }

    #[test]
    fn unknown_terrain_defers_base_height_rejection() {
        let mut rpc = sample_rpc();
        (rpc.long_off, rpc.lat_off, rpc.height_off) = (0., 0., 0.);
        (rpc.samp_off, rpc.line_off) = (0., 0.);
        (rpc.long_scale, rpc.lat_scale, rpc.height_scale) = (1., 1., 100.);
        (rpc.samp_scale, rpc.line_scale) = (100., 100.);
        rpc.samp_num_coeff[3] = -1.;
        rpc.line_num_coeff[2] = 1.;
        let model = RpcModel::new(rpc).unwrap();
        let bbox = [1.4, 0.4, 1.6, 0.6];
        assert_eq!(model.forward_lonlat_h(1.5, 0.5, 100.), (50., 50.));
        assert!(!tile_box_intersects_rpc(&model, 100, 100, 0., &CrsModel::Geographic, bbox));
        assert!(tile_box_intersects_rpc(&model, 100, 100, None, &CrsModel::Geographic, bbox));
    }

    #[tokio::test]
    async fn gcp_dem_lookup_and_grid_registration_use_polynomial() {
        let gcps: Vec<_> = [0., 2., 4.]
            .into_iter()
            .flat_map(|row: f64| {
                [0., 4., 8.].map(move |col| [col, row, 0., col + 0.75 * (row - 2.).powi(2) - 2., row, 0.])
            })
            .collect();
        let store = MemoryByteStore::new();
        let samples: Vec<_> = (0..45).map(|i| 100. * (i % 9) as f32).collect();
        store.insert(
            "mem://gcp",
            cogzilla_tiff::fixture::RawTiffBuilder::new(9, 5).gcps_4326(&gcps).pixels_f32(&samples).build(),
        );
        let ctx = TilerContext::new(store, 1024 * 1024);
        let dem = prefetch_dem_for_wgs84_bounds(&ctx, "mem://gcp", [2.6, 2.4, 2.8, 2.6], (0.1, 0.1), 0.)
            .await
            .unwrap();
        assert!((dem.sample_lonlat(2.6875, 2.5).unwrap() - 400.).abs() < 1e-7);
        let poly = ctx.open_cog("mem://gcp").await.unwrap();
        let mut affine = (*poly.index).clone();
        Arc::make_mut(&mut affine.ifds)[0].gcp_poly = None;
        assert_eq!(affine.ifds[0].crs_to_pixel_pt(2.6875, 2.5).0.floor(), 2.);
        assert_eq!(poly.index.ifds[0].crs_to_pixel_pt(2.6875, 2.5).0.floor(), 4.);
        let cogs = [Arc::new(OpenedCog::from_index(7103, poly.uri.clone(), affine)), poly];
        assert!(!crate::bbox::cogs_share_base_grid(&cogs));
        assert!(crate::bbox::validate_multi_cog_grid(&cogs, 0).is_err());
    }

    #[test]
    fn prefetched_dem_empty_and_debug() {
        let empty = PrefetchedDem::empty();
        assert!(!empty.may_have_subcell_relief());
        assert_eq!(empty.sample_lonlat(10.0, 45.0), None);
        assert_eq!(empty.sample_lonlat(f64::NAN, 45.0), None);
        let dbg = format!("{empty:?}");
        assert!(dbg.contains("PrefetchedDem"));
        assert!(dbg.contains("tile_count: 0"));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[tokio::test]
    async fn resolve_cog_rpc_and_select_rpc_ifd_cover_all_modes() {
        let store = MemoryByteStore::new();
        store.insert("mem://scene.tif", make_u8_scene_tif(64, 64, true));
        let ctx = TilerContext::new(store.clone(), 1024 * 1024);
        let geo_only = ctx.open_cog("mem://scene.tif").await.unwrap();

        // 1. GeoTransform-only COG (no RPC).
        assert!(resolve_cog_rpc(&geo_only, &OrthoOptions::default()).unwrap().is_none());
        assert!(
            resolve_cog_rpc(
                &geo_only,
                &OrthoOptions {
                    rpc_override: Some(false),
                    ..OrthoOptions::default()
                }
            )
            .unwrap()
            .is_none()
        );
        assert!(matches!(
            resolve_cog_rpc(
                &geo_only,
                &OrthoOptions {
                    rpc_override: Some(true),
                    ..OrthoOptions::default()
                }
            ),
            Err(TilerError::BadRequest(_))
        ));
        assert!(matches!(
            resolve_cog_rpc(
                &geo_only,
                &OrthoOptions {
                    rpc_height: Some(100.0),
                    ..OrthoOptions::default()
                }
            ),
            Err(TilerError::BadRequest(_))
        ));
        assert!(matches!(
            resolve_cog_rpc(
                &geo_only,
                &OrthoOptions {
                    dem_url: Some("mem://dem.tif".into()),
                    ..OrthoOptions::default()
                }
            ),
            Err(TilerError::BadRequest(_))
        ));

        // 2. Dual GeoTransform + RPC COG.
        let dual = store.with_rpc(&geo_only, sample_rpc());
        assert!(resolve_cog_rpc(&dual, &OrthoOptions::default()).unwrap().is_none());
        let forced = resolve_cog_rpc(
            &dual,
            &OrthoOptions {
                rpc_override: Some(true),
                ..OrthoOptions::default()
            },
        )
        .unwrap()
        .expect("rpc active");
        assert_eq!(forced.base_height, 250.0);

        let with_height = resolve_cog_rpc(
            &dual,
            &OrthoOptions {
                rpc_height: Some(777.0),
                ..OrthoOptions::default()
            },
        )
        .unwrap()
        .expect("rpc active via height");
        assert_eq!(with_height.base_height, 777.0);

        // select_rpc_ifd on dual multi-IFD COG.
        assert!(dual.index.ifds.len() >= 2);
        let (rx0, ry0) = forced.model.nominal_deg_per_px();
        assert_eq!(select_rpc_ifd(&dual.index, &forced.model, rx0 * 0.5, ry0 * 0.5), 0);
        assert!(select_rpc_ifd(&dual.index, &forced.model, rx0 * 2.5, ry0 * 2.5) >= 1);
        assert_eq!(
            select_rpc_ifd(&dual.index, &forced.model, f64::NAN, 1.0),
            dual.index.ifds.len() - 1
        );
        assert_eq!(
            select_rpc_ifd(&dual.index, &forced.model, -1.0, 1.0),
            dual.index.ifds.len() - 1
        );

        // 3. RPC-only COG (has_geo_transform = false).
        let mut rpc_only_index = (*dual.index).clone();
        rpc_only_index.has_geo_transform = false;
        let rpc_only = OpenedCog::from_index(9001, "mem://rpc_only.tif", rpc_only_index);
        let auto_rpc = resolve_cog_rpc(&rpc_only, &OrthoOptions::default())
            .unwrap()
            .expect("rpc-only activates automatically");
        assert_eq!(auto_rpc.base_height, 250.0);
        assert!(matches!(
            resolve_cog_rpc(
                &rpc_only,
                &OrthoOptions {
                    rpc_override: Some(false),
                    ..OrthoOptions::default()
                }
            ),
            Err(TilerError::BadRequest(_))
        ));
        let _ = select_rpc_ifd(&rpc_only.index, &auto_rpc.model, rx0, ry0);

        // 4. Degenerate/singular RPC coefficients return BadRequest.
        let mut bad_rpc = sample_rpc();
        bad_rpc.line_num_coeff = [0.0; 20];
        bad_rpc.samp_num_coeff = [0.0; 20];
        let mut bad_index = (*geo_only.index).clone();
        bad_index.rpc = Some(Box::new(bad_rpc));
        let bad_cog = OpenedCog::from_index(9002, "mem://bad_rpc.tif", bad_index);
        assert!(matches!(
            resolve_cog_rpc(
                &bad_cog,
                &OrthoOptions {
                    rpc_override: Some(true),
                    ..OrthoOptions::default()
                }
            ),
            Err(TilerError::BadRequest(_))
        ));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[tokio::test]
    async fn bounds_and_zoom_ranges_with_ortho_cover_geotransform_and_rpc() {
        let store = MemoryByteStore::new();
        store.insert("mem://scene.tif", make_u8_scene_tif(100, 100, false));
        let ctx = TilerContext::new(store.clone(), 1024 * 1024);
        let cog = ctx.open_cog("mem://scene.tif").await.unwrap();
        let dual = store.with_rpc(&cog, sample_rpc());

        let geo_bounds = cog_wgs84_bounds_with_ortho(&ctx, &dual, &OrthoOptions::default()).unwrap();
        assert!((geo_bounds[0] - 10.0).abs() < 1e-6);
        assert!((geo_bounds[2] - 12.0).abs() < 1e-6);

        let rpc_opts = OrthoOptions {
            rpc_override: Some(true),
            ..OrthoOptions::default()
        };
        let rpc_bounds = cog_wgs84_bounds_with_ortho(&ctx, &dual, &rpc_opts).unwrap();
        assert!((rpc_bounds[0] - 10.0).abs() < 0.05);
        assert!((rpc_bounds[2] - 12.0).abs() < 0.05);
        assert!((rpc_bounds[1] - 44.0).abs() < 0.05);
        assert!((rpc_bounds[3] - 46.0).abs() < 0.05);

        let (zmin_geo, zmax_geo) =
            cog_web_mercator_zoom_range_with_ortho(&ctx, &dual, &OrthoOptions::default()).unwrap();
        assert!(zmin_geo <= zmax_geo);
        let (zmin_rpc, zmax_rpc) =
            cog_web_mercator_zoom_range_with_ortho(&ctx, &dual, &rpc_opts).unwrap();
        assert!(zmin_rpc <= zmax_rpc);

        let (cmin_rpc, cmax_rpc) =
            cog_tms_zoom_range_with_ortho(&ctx, &dual, "WorldCRS84Quad", &rpc_opts).unwrap();
        assert!(cmin_rpc <= cmax_rpc);
        let (wmin_rpc, wmax_rpc) =
            cog_tms_zoom_range_with_ortho(&ctx, &dual, "WebMercatorQuad", &rpc_opts).unwrap();
        assert_eq!((wmin_rpc, wmax_rpc), (zmin_rpc, zmax_rpc));

        let (cmin_geo, cmax_geo) =
            cog_tms_zoom_range_with_ortho(&ctx, &dual, "WorldCRS84Quad", &OrthoOptions::default())
                .unwrap();
        assert!(cmin_geo <= cmax_geo);
        let (unk_min, unk_max) =
            cog_tms_zoom_range_with_ortho(&ctx, &dual, "UnknownTms", &OrthoOptions::default())
                .unwrap();
        assert_eq!((unk_min, unk_max), (zmin_geo, zmax_geo));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[tokio::test]
    async fn prefetch_dem_bounds_and_points_bilinear_sampling_and_edge_cases() {
        let store = MemoryByteStore::new();
        // 16x16 DEM over lon [0.0, 16.0], lat [0.0, 16.0] (1 deg/pixel).
        // Row 0 is top (lat 15.5), col 0 is left (lon 0.5).
        // Value = 100.0 + col * 10.0 + row * 100.0, with one NaN pixel at (col=15, row=15).
        let mut vals = vec![0.0f32; 16 * 16];
        for r in 0..16 {
            for c in 0..16 {
                vals[r * 16 + c] = if r == 15 && c == 15 {
                    f32::NAN
                } else {
                    100.0 + (c as f32) * 10.0 + (r as f32) * 100.0
                };
            }
        }
        store.insert("mem://dem.tif", make_f32_dem_tif(16, 16, [0.0, 0.0, 16.0, 16.0], &vals));
        let ctx = TilerContext::new(store, 1024 * 1024);

        let dem = prefetch_dem_for_wgs84_bounds(
            &ctx,
            "mem://dem.tif",
            [1.0, 1.0, 15.0, 15.0],
            (1.0, 1.0),
            12.5, // height_offset N
        )
        .await
        .unwrap();

        // Exact pixel center (col=2, row=3) -> lon=2.5, lat=16.0 - 3.5 = 12.5
        // Raw elevation = 100 + 20 + 300 = 420.0, plus height_offset 12.5 = 432.5.
        let h_center = dem.sample_lonlat(2.5, 12.5).expect("center sample");
        assert!((h_center - 432.5).abs() < 1e-4, "got {h_center}");

        // Midpoint between (col=2,row=3)=420, (3,3)=430, (2,4)=520, (3,4)=530 -> avg 475 + 12.5 = 487.5.
        let h_mid = dem.sample_lonlat(3.0, 12.0).expect("midpoint sample");
        assert!((h_mid - 487.5).abs() < 1e-4, "got {h_mid}");

        // Out-of-bounds and NaN coordinates return None.
        assert_eq!(dem.sample_lonlat(-1.0, 8.0), None);
        assert_eq!(dem.sample_lonlat(8.0, 20.0), None);
        assert_eq!(dem.sample_lonlat(f64::NAN, 8.0), None);

        // Inverted or disjoint bounds return empty DEM.
        let inv = prefetch_dem_for_wgs84_bounds(&ctx, "mem://dem.tif", [10.0, 0.0, 5.0, 5.0], (1.0, 1.0), 0.0)
            .await
            .unwrap();
        assert_eq!(inv.sample_lonlat(2.5, 12.5), None);

        let disjoint =
            prefetch_dem_for_wgs84_bounds(&ctx, "mem://dem.tif", [50.0, 50.0, 60.0, 60.0], (1.0, 1.0), 0.0)
                .await
                .unwrap();
        assert_eq!(disjoint.sample_lonlat(55.0, 55.0), None);

        // prefetch_dem_for_points: valid points vs all-NaN points.
        let dem_pts = prefetch_dem_for_points(&ctx, "mem://dem.tif", &[(2.5, 12.5)], 5.0)
            .await
            .unwrap();
        let h_pt = dem_pts.sample_lonlat(2.5, 12.5).expect("point sample");
        assert!((h_pt - 425.0).abs() < 1e-4, "got {h_pt}");

        let dem_nan = prefetch_dem_for_points(&ctx, "mem://dem.tif", &[(f64::NAN, 12.5), (2.5, 95.0)], 0.0)
            .await
            .unwrap();
        assert_eq!(dem_nan.sample_lonlat(2.5, 12.5), None);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[tokio::test]
    async fn rpc_ortho_render_preserves_asymmetric_pixel_orientation() {
        use crate::exact_f64::{ExactF64RenderRequest, render_exact_f64_array_with_ortho};
        use cogzilla_kernel::ResampleMode;
        use cogzilla_raster::SampleType;

        // 100x100 asymmetric scene where pixel (row, col) has unique value `row * 1000 + col`.
        let mut vals = Vec::with_capacity(100 * 100);
        for r in 0..100u32 {
            for c in 0..100u32 {
                vals.push((r * 1000 + c) as f32);
            }
        }
        let store = MemoryByteStore::new();
        store.insert(
            "mem://asym_rpc.tif",
            make_f32_dem_tif(100, 100, [10.0, 44.0, 12.0, 46.0], &vals),
        );
        let ctx = TilerContext::new(store.clone(), 1024 * 1024);
        let base_cog = ctx.open_cog("mem://asym_rpc.tif").await.unwrap();
        let mut rpc_only_index = (*base_cog.index).clone();
        rpc_only_index.has_geo_transform = false;
        rpc_only_index.rpc = Some(Box::new(sample_rpc()));
        let rpc_cog = OpenedCog::from_index(9010, base_cog.uri.clone(), rpc_only_index);

        let ortho = OrthoOptions::default();
        let raw = render_exact_f64_array_with_ortho(
            &ctx,
            &rpc_cog,
            &ExactF64RenderRequest {
                bbox: [10.0, 44.0, 12.0, 46.0],
                dst_crs: &CrsModel::Geographic,
                native_preview: false,
                width: 100,
                height: 100,
                poly_mask: None,
                bands_1based: &[1],
                resample: ResampleMode::Nearest,
                nodata_override: None,
                unscale: false,
                out_kind: SampleType::Float64,
                return_mask: false,
                as_raw_f64: true,
                allow_empty: false,
                ortho: &ortho,
            },
        )
        .await
        .unwrap();

        let rendered: Vec<f64> = raw
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(rendered.len(), 100 * 100);

        // Verify corners and asymmetric interior points: a lon/lat swap (transpose) or axis flip
        // would map (row=17, col=73) to a completely different value.
        let at = |row: usize, col: usize| rendered[row * 100 + col];
        assert_eq!(at(0, 0), 0.0, "NW corner");
        assert_eq!(at(0, 99), 99.0, "NE corner");
        assert_eq!(at(99, 0), 99_000.0, "SW corner");
        assert_eq!(at(99, 99), 99_099.0, "SE corner");
        assert_eq!(at(17, 73), 17_073.0, "asymmetric interior (row=17, col=73)");
        assert_eq!(at(73, 17), 73_017.0, "asymmetric interior (row=73, col=17)");
    }
}
