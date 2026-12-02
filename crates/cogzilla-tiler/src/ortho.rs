//! Pure-Rust RPC00B sensor-model resolution and single-pass cached DEM orthorectification
//! (`?rpc_height=`, `?dem_url=`, `?rpc_height_offset=`, `?rpc=`).

use std::sync::Arc;

use cogzilla_codec::DecodedTile;
use cogzilla_io::OpenedCog;
use cogzilla_proj::{CrsModel, ElevationSampler, LonDomain, RpcModel};
use cogzilla_raster::Affine2D;
use cogzilla_tiff::CogIndex;

use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::error::TilerError;

/// Maximum DEM blocks prefetched for a single tile/bbox/batch request to prevent OOM on global spans.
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
            "dataset has no valid RPC coefficients (?rpc=true requested)".into(),
        ));
    }
    if (opts.rpc_height.is_some() || opts.dem_url.is_some()) && cog.index.rpc.is_none() {
        return Err(TilerError::BadRequest(
            "?rpc_height= and ?dem_url= require a dataset with valid RPC coefficients".into(),
        ));
    }
    if opts.rpc_override == Some(false) {
        if !cog.index.has_geo_transform {
            return Err(TilerError::BadRequest(
                "dataset is RPC-only (missing GeoTransform/GCPs); cannot disable RPC with ?rpc=false"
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
    crs_to_pixel: Affine2D,
    ifd_width: u32,
    ifd_height: u32,
    tile_width: u32,
    tile_height: u32,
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
            .field("ifd_width", &self.ifd_width)
            .field("ifd_height", &self.ifd_height)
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
            crs_to_pixel: Affine2D {
                a: 1.0,
                b: 0.0,
                c: 0.0,
                d: 0.0,
                e: 1.0,
                f: 0.0,
            },
            ifd_width: 0,
            ifd_height: 0,
            tile_width: 1,
            tile_height: 1,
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
    fn read_px(&self, px: i64, py: i64) -> f64 {
        if px < 0 || py < 0 || px >= self.ifd_width as i64 || py >= self.ifd_height as i64 {
            return f64::NAN;
        }
        let tx = (px as u32) / self.tile_width;
        let ty = (py as u32) / self.tile_height;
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
        let lx = ((px as u32) % self.tile_width) as usize;
        let ly = ((py as u32) % self.tile_height) as usize;
        let pidx = ly * (self.tile_width as usize) + lx;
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
        let (col_f, row_f) = self.crs_to_pixel.forward(sx, sy);
        if !col_f.is_finite() || !row_f.is_finite() {
            return None;
        }
        let u = col_f - 0.5;
        let v = row_f - 0.5;
        let fw = self.ifd_width as f64;
        let fh = self.ifd_height as f64;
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
            if px >= 0 && px < self.ifd_width as i64 && py >= 0 && py < self.ifd_height as i64 {
                wtot += w;
                let val = self.read_px(px, py);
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
        crs_to_pixel: dem_ifd.crs_to_pixel,
        ifd_width: dem_ifd.width,
        ifd_height: dem_ifd.height,
        tile_width: dem_ifd.tile_width,
        tile_height: dem_ifd.tile_height,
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
    base_height: f64,
    dst_crs: &CrsModel,
    tb: [f64; 4],
) -> bool {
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
