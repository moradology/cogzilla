//! Pure-Rust RPC00B sensor-model resolution and single-pass cached DEM orthorectification
//! (`?rpc_height=`, `?dem_url=`, `?rpc_height_offset=`, `?rpc=`).

use std::sync::Arc;

use crate::geo::{contact_rect, lonlat_strictly_inside, outline_enters_rect};
use cogzilla_codec::DecodedTile;
use cogzilla_io::OpenedCog;
use cogzilla_proj::{
    CrsModel, CrsZoomExt, ElevationSampler, GeoBounds, LonDomain, RpcModel, RpcZoomExt,
    rpc_web_mercator_zoom_range_with, rpc_world_crs84_zoom_range_for_bounds,
};
use cogzilla_raster::SampleValue;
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
    /// DEM-aware footprint, set only by [`resolve_cog_rpc_with_terrain`] when `dem_url` is given.
    pub terrain: Option<RpcTerrainFootprint>,
}

/// Extent and zoom ranges of an RPC image draped over its `dem_url` terrain.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RpcTerrainFootprint {
    /// Unwrapped WGS84 `[min_lon, min_lat, max_lon, max_lat]`.
    pub bounds: [f64; 4],
    pub web_mercator_zoom: (u8, u8),
    pub world_crs84_zoom: (u8, u8),
}

impl ResolvedCogRpc {
    /// Unwrapped WGS84 `[min_lon, min_lat, max_lon, max_lat]` of `full`: the terrain footprint
    /// when one was sampled, else the footprint at the base height.
    pub fn wgs84_bounds(&self, full: &cogzilla_tiff::IfdMeta) -> [f64; 4] {
        match self.terrain {
            Some(t) => t.bounds,
            None => fixed_height_bounds(&self.model, full, self.base_height),
        }
    }

    /// `(minzoom, maxzoom)` in `WorldCRS84Quad`/`WGS1984Quad`, or `WebMercatorQuad` otherwise.
    fn tms_zoom_range(&self, full: &cogzilla_tiff::IfdMeta, tms: &str) -> (u8, u8) {
        let crs84 = tms == "WorldCRS84Quad" || tms == "WGS1984Quad";
        if let Some(t) = self.terrain {
            return if crs84 {
                t.world_crs84_zoom
            } else {
                t.web_mercator_zoom
            };
        }
        let (model, w, h) = (&self.model, full.width, full.height);
        if crs84 {
            model.world_crs84_zoom_range(w, h, self.base_height)
        } else {
            model.web_mercator_zoom_range(w, h, self.base_height)
        }
    }
}

fn fixed_height_bounds(model: &RpcModel, full: &cogzilla_tiff::IfdMeta, height: f64) -> [f64; 4] {
    model
        .wgs84_bounds(full.width, full.height, height)
        .to_unwrapped_bounds()
        .to_array()
}

/// Largest accepted difference between a ray's height and the terrain under it, in metres.
const TERRAIN_TOLERANCE_M: f64 = 0.01;

/// Ground position and height where the ray through image corner coordinate `(col, row)` meets
/// the terrain (`base_height` where the DEM has no value), as GDAL's `RPC_DEM` inverse does.
///
/// `None` when no such point exists, e.g. when the ray passes through the step between DEM
/// coverage and the fallback height: an unconverged height is never returned.
fn terrain_point(
    model: &RpcModel,
    dem: &PrefetchedDem,
    base_height: f64,
    col: f64,
    row: f64,
) -> Option<(f64, f64, f64)> {
    let (samp, line) = model.corner_to_rpc_samp_line(col, row);
    // Position under `height`, and how far the terrain there is above it.
    let probe = |height: f64| {
        let (lon, lat) = model.inverse_pixel_h(samp, line, height);
        (lon.is_finite() && lat.is_finite()).then(|| {
            let terrain = dem.sample_lonlat(lon, lat).unwrap_or(base_height);
            (lon, lat, terrain - height)
        })
    };
    // Heights known to be below and above the surface.
    let (mut below, mut above) = (None, None);
    // Fixed-point iteration converges at once on gentle terrain.
    let mut height = base_height;
    for _ in 0..16 {
        let Some((lon, lat, residual)) = probe(height) else {
            break;
        };
        if residual.abs() < TERRAIN_TOLERANCE_M {
            return Some((lon, lat, height));
        }
        if residual > 0.0 {
            below = Some(height);
        } else {
            above = Some(height);
        }
        if below.is_some() && above.is_some() {
            break;
        }
        height += residual;
    }
    // Steep or stepped terrain: bisect, taking any missing end from the model's height range.
    let coeffs = model.coeffs();
    let reach = coeffs.height_scale.abs();
    let end = |sign: f64| {
        let height = coeffs.height_off + sign * reach;
        probe(height).filter(|p| p.2 * sign <= 0.0).map(|_| height)
    };
    let (mut below, mut above) = (below.or_else(|| end(-1.0))?, above.or_else(|| end(1.0))?);
    for _ in 0..48 {
        let mid = 0.5 * (below + above);
        let (lon, lat, residual) = probe(mid)?;
        if residual.abs() < TERRAIN_TOLERANCE_M {
            return Some((lon, lat, mid));
        }
        if residual > 0.0 {
            below = mid;
        } else {
            above = mid;
        }
    }
    None
}

/// Sample the image edges and interior on the terrain. `None` when no point inverts.
fn terrain_footprint(
    model: &RpcModel,
    full: &cogzilla_tiff::IfdMeta,
    dem: &PrefetchedDem,
    base_height: f64,
) -> Option<RpcTerrainFootprint> {
    const INTERIOR: u32 = 32;
    let w = f64::from(full.width.max(1));
    let h = f64::from(full.height.max(1));
    let long_off = model.coeffs().long_off;
    // Longitudes stay continuous around the sensor offset until the final wrap.
    let relative = |lon: f64| (lon - long_off + 180.0).rem_euclid(360.0) - 180.0;
    let mut min = [f64::INFINITY; 2];
    let mut max = [f64::NEG_INFINITY; 2];
    let (mut height_sum, mut count) = (0.0, 0u32);
    let mut push = |fx: f64, fy: f64| {
        if let Some((lon, lat, height)) = terrain_point(model, dem, base_height, fx * w, fy * h) {
            for (i, v) in [relative(lon), lat].into_iter().enumerate() {
                min[i] = min[i].min(v);
                max[i] = max[i].max(v);
            }
            height_sum += height;
            count += 1;
        }
    };
    let edge = full.width.max(full.height).clamp(32, 256);
    for i in 0..=edge {
        let t = f64::from(i) / f64::from(edge);
        push(t, 0.0);
        push(t, 1.0);
        push(0.0, t);
        push(1.0, t);
    }
    for y in 1..INTERIOR {
        for x in 1..INTERIOR {
            push(
                f64::from(x) / f64::from(INTERIOR),
                f64::from(y) / f64::from(INTERIOR),
            );
        }
    }
    if count == 0 {
        return None;
    }
    // Same subpixel margin as the fixed-height `RpcModel::wgs84_bounds`.
    let margin = |span: f64| (span / (32.0 * w.min(h))).max(1e-12);
    let (mx, my) = (margin(max[0] - min[0]), margin(max[1] - min[1]));
    let (west, east) = if max[0] - min[0] + 2.0 * mx >= 360.0 {
        (-180.0, 180.0)
    } else {
        (min[0] - mx + long_off, max[0] + mx + long_off)
    };
    let bounds = GeoBounds::from_west_east(
        west,
        (min[1] - my).max(-90.0),
        east,
        (max[1] + my).min(90.0),
    )?
    .to_unwrapped_bounds()
    .to_array();
    let mean_height = height_sum / f64::from(count);
    let inverse = |col: f64, row: f64| {
        terrain_point(model, dem, base_height, col, row).map(|(lon, lat, _)| (lon, lat))
    };
    Some(RpcTerrainFootprint {
        bounds,
        web_mercator_zoom: rpc_web_mercator_zoom_range_with(
            model,
            full.width,
            full.height,
            mean_height,
            &|| bounds,
            &inverse,
        ),
        world_crs84_zoom: rpc_world_crs84_zoom_range_for_bounds(
            model,
            full.width,
            full.height,
            mean_height,
            bounds,
        ),
    })
}

/// [`resolve_cog_rpc`] for metadata: with `dem_url`, also drape the footprint over the DEM.
///
/// Fails like the tile routes when the DEM URL is disallowed or unreadable.
pub async fn resolve_cog_rpc_with_terrain<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cog: &OpenedCog,
    opts: &OrthoOptions,
) -> Result<Option<ResolvedCogRpc>, TilerError> {
    let Some(mut resolved) = resolve_cog_rpc(cog, opts)? else {
        return Ok(None);
    };
    let Some(dem_url) = opts.dem_url.as_deref() else {
        return Ok(Some(resolved));
    };
    let full = cog.index.full_res();
    let (model, base) = (&resolved.model, resolved.base_height);
    // Read the DEM under every place a ray can land within the model's valid height range.
    let mut window = fixed_height_bounds(model, full, base);
    let coeffs = model.coeffs();
    for height in [
        coeffs.height_off - coeffs.height_scale,
        coeffs.height_off + coeffs.height_scale,
    ] {
        let b = fixed_height_bounds(model, full, height);
        let shift = 360.0 * ((window[0] - b[0]) / 360.0).round();
        window = [
            window[0].min(b[0] + shift),
            window[1].min(b[1]),
            window[2].max(b[2] + shift),
            window[3].max(b[3]),
        ];
    }
    let dem = prefetch_dem_for_wgs84_bounds(
        engine,
        dem_url,
        window,
        model.nominal_deg_per_px(),
        opts.rpc_height_offset,
    )
    .await?;
    resolved.terrain = terrain_footprint(model, full, &dem, base);
    Ok(Some(resolved))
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
        if !cog.index.has_geo_transform() {
            return Err(TilerError::BadRequest(
                "dataset is RPC-only (missing GeoTransform/GCPs); cannot disable RPC with rpc=false"
                    .into(),
            ));
        }
        return Ok(None);
    }

    let use_rpc = if !cog.index.has_geo_transform() {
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
    let Ok(model) = RpcModel::new((**rpc_coeffs).clone()) else {
        return Err(TilerError::BadRequest(
            "dataset RPC coefficients are degenerate or singular".into(),
        ));
    };
    let base_height = opts.rpc_height.unwrap_or_else(|| model.default_height());
    Ok(Some(ResolvedCogRpc {
        model,
        base_height,
        terrain: None,
    }))
}

/// Select the optimal IFD index for an RPC dataset given target output resolution `(target_rx_deg, target_ry_deg)`
/// in WGS84 degrees/pixel. Works uniformly for both RPC-only TIFFs and dual GeoTransform+RPC TIFFs.
pub fn select_rpc_ifd(
    index: &CogIndex,
    model: &RpcModel,
    target_rx_deg: f64,
    target_ry_deg: f64,
    is_nearest: bool,
) -> usize {
    if !index.has_geo_transform() {
        return index.select_ifd(target_rx_deg, target_ry_deg, is_nearest);
    }
    let (rx0, ry0) = model.nominal_deg_per_px();
    index.select_ifd_for_base_resolution(rx0, ry0, target_rx_deg, target_ry_deg, is_nearest)
}

/// Compute WGS84 `[min_lon, min_lat, max_lon, max_lat]` bounds for `cog`, using `RpcModel` when
/// RPC mode is active or `CrsModel::wgs84_bounds` otherwise. Samples `dem_url` when given.
pub async fn cog_wgs84_bounds_with_ortho<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cog: &OpenedCog,
    opts: &OrthoOptions,
) -> Result<[f64; 4], TilerError> {
    let rpc = resolve_cog_rpc_with_terrain(engine, cog, opts).await?;
    cog_wgs84_bounds_resolved(engine, cog, rpc.as_ref())
}

/// Bounds for an already resolved sensor model.
pub fn cog_wgs84_bounds_resolved<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cog: &OpenedCog,
    rpc: Option<&ResolvedCogRpc>,
) -> Result<[f64; 4], TilerError> {
    let full = cog.index.full_res();
    if let Some(resolved) = rpc {
        return Ok(resolved.wgs84_bounds(full));
    }
    let crs = engine.get_or_build_crs(cog)?;
    Ok(crate::geo::ifd_wgs84_bounds(&crs, full))
}

/// Compute WebMercatorQuad `(minzoom, maxzoom)` for `cog`, honouring active RPC orthorectification.
pub async fn cog_web_mercator_zoom_range_with_ortho<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cog: &OpenedCog,
    opts: &OrthoOptions,
) -> Result<(u8, u8), TilerError> {
    cog_tms_zoom_range_with_ortho(engine, cog, "WebMercatorQuad", opts).await
}

/// Compute TMS `(minzoom, maxzoom)` for `cog`, honouring active RPC orthorectification.
pub async fn cog_tms_zoom_range_with_ortho<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cog: &OpenedCog,
    tms: &str,
    opts: &OrthoOptions,
) -> Result<(u8, u8), TilerError> {
    let rpc = resolve_cog_rpc_with_terrain(engine, cog, opts).await?;
    cog_tms_zoom_range_resolved(engine, cog, tms, rpc.as_ref())
}

/// Zoom range for an already resolved sensor model.
pub fn cog_tms_zoom_range_resolved<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cog: &OpenedCog,
    tms: &str,
    rpc: Option<&ResolvedCogRpc>,
) -> Result<(u8, u8), TilerError> {
    let full = cog.index.full_res();
    if let Some(resolved) = rpc {
        return Ok(resolved.tms_zoom_range(full, tms));
    }
    let crs = engine.get_or_build_crs(cog)?;
    let (p2c, w, h) = (&full.pixel_to_crs, full.width, full.height);
    if let Some(tms_def) = cogzilla_tms::lookup_tms(tms) {
        Ok(tms_def.zoom_range_for_cog(&crs, p2c, w, h))
    } else if tms == "WorldCRS84Quad" {
        Ok(crs.world_crs84_zoom_range(p2c, w, h, 1.0))
    } else {
        Ok(crs.web_mercator_zoom_range(p2c, w, h, 1.0))
    }
}

/// A rectangle of prefetched DEM blocks; its tiles start at `first` in row-major order.
#[derive(Debug, Clone, Copy)]
struct BlockRect {
    tx0: u32,
    ty0: u32,
    w: u32,
    h: u32,
    first: usize,
}

#[cfg(not(target_arch = "wasm32"))]
impl BlockRect {
    fn len(&self) -> usize {
        self.w as usize * self.h as usize
    }
}

/// Add the inclusive block range to `rects`, merging any it overlaps so no block is listed twice.
#[cfg(not(target_arch = "wasm32"))]
fn merge_block_range(rects: &mut Vec<[u32; 4]>, mut new: [u32; 4]) {
    while let Some(i) = rects
        .iter()
        .position(|r| new[0] <= r[1] && r[0] <= new[1] && new[2] <= r[3] && r[2] <= new[3])
    {
        let r = rects.swap_remove(i);
        new = [
            new[0].min(r[0]),
            new[1].max(r[1]),
            new[2].min(r[2]),
            new[3].max(r[3]),
        ];
    }
    rects.push(new);
}

/// Split `[west, east]` where a geographic DEM's columns jump: at ±180° and at the seam of its
/// longitude domain. Each piece is returned shifted into `[-180, 180]`.
#[cfg(not(target_arch = "wasm32"))]
fn longitude_pieces(west: f64, east: f64, domain: LonDomain) -> Vec<(f64, f64)> {
    let seam = match domain {
        LonDomain::Global { west, .. } => west,
        LonDomain::WrapBelow { lo, .. } => lo,
        LonDomain::WrapAbove { hi, .. } => hi,
        _ => 180.0,
    };
    let east = east.min(west + 360.0);
    let mut cuts = vec![west, east];
    for base in [180.0, seam] {
        let mut cut = base + 360.0 * ((west - base) / 360.0).ceil();
        while cut < east {
            if cut > west {
                cuts.push(cut);
            }
            cut += 360.0;
        }
    }
    cuts.sort_by(f64::total_cmp);
    cuts.windows(2)
        .map(|c| {
            // Stay just inside the piece so that a cut does not wrap to the other side.
            let inset = (0.25 * (c[1] - c[0])).min(1e-9);
            let shift = 360.0 * ((0.5 * (c[0] + c[1]) + 180.0) / 360.0).floor();
            (c[0] + inset - shift, c[1] - inset - shift)
        })
        .collect()
}

/// Single-pass prefetched DEM block patch in memory for zero-I/O per-pixel `h(lon, lat)` evaluation.
pub struct PrefetchedDem {
    crs: CrsModel,
    ifds: Arc<[cogzilla_tiff::IfdMeta]>,
    ifd_idx: usize,
    rects: Vec<BlockRect>,
    tiles: Vec<Option<Arc<DecodedTile>>>,
    scale: f64,
    offset: f64,
    unit_m: f64,
    height_offset: f64,
    lon_domain: LonDomain,
    subcell_relief: bool,
    nodata: Option<f64>,
}

impl std::fmt::Debug for PrefetchedDem {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PrefetchedDem")
            .field("crs", &self.crs)
            .field("ifd_idx", &self.ifd_idx)
            .field("rects", &self.rects)
            .field("tile_count", &self.tiles.len())
            .finish_non_exhaustive()
    }
}

impl PrefetchedDem {
    fn empty() -> Self {
        Self {
            crs: CrsModel::WGS84,
            ifds: Arc::default(),
            ifd_idx: 0,
            rects: Vec::new(),
            tiles: Vec::new(),
            scale: 1.0,
            offset: 0.0,
            unit_m: 1.0,
            height_offset: 0.0,
            lon_domain: LonDomain::Unwrapped,
            subcell_relief: false,
            nodata: None,
        }
    }

    #[inline(always)]
    fn read_px(&self, ifd: &cogzilla_tiff::IfdMeta, px: i64, py: i64) -> f64 {
        if px < 0 || py < 0 || px >= ifd.width as i64 || py >= ifd.height as i64 {
            return f64::NAN;
        }
        let tx = (px as u32) / ifd.tile_width;
        let ty = (py as u32) / ifd.tile_height;
        let Some(rect) = self
            .rects
            .iter()
            .find(|r| tx.wrapping_sub(r.tx0) < r.w && ty.wrapping_sub(r.ty0) < r.h)
        else {
            return f64::NAN;
        };
        let idx = rect.first + ((ty - rect.ty0) * rect.w + (tx - rect.tx0)) as usize;
        let Some(tile) = self.tiles.get(idx).and_then(|o| o.as_ref()) else {
            return f64::NAN;
        };
        let Some(band) = tile.bands.first() else {
            return f64::NAN;
        };
        let lx = ((px as u32) % ifd.tile_width) as usize;
        let ly = ((py as u32) % ifd.tile_height) as usize;
        let pidx = ly * (ifd.tile_width as usize) + lx;
        // Typed validity covers integer nodata and masks. A float sentinel is compared at the
        // stored precision, so that e.g. `-9999.1` matches its `f32` samples.
        let Some(sample) = band.data.sample(pidx).filter(|s| s.valid) else {
            return f64::NAN;
        };
        let raw = band.data.get_f64(pidx);
        let is_nodata = self.nodata.is_some_and(|nd| match sample.value {
            SampleValue::F32(v) => v == nd as f32,
            // `nd` is rounded here; only the typed validity above is exact.
            SampleValue::I64(_) | SampleValue::U64(_) => false,
            _ => raw == nd,
        });
        if raw.is_finite() && !is_nodata {
            (raw * self.scale + self.offset) * self.unit_m
        } else {
            f64::NAN
        }
    }
}

impl ElevationSampler for PrefetchedDem {
    #[inline]
    fn sample_lonlat(&self, lon_deg: f64, lat_deg: f64) -> Option<f64> {
        if self.rects.is_empty() || !lon_deg.is_finite() || !lat_deg.is_finite() {
            return None;
        }
        let (sx, sy) = self.crs.from_lonlat_deg_raw(lon_deg, lat_deg);
        let sx = self.lon_domain.wrap(sx);
        if !sx.is_finite() || !sy.is_finite() {
            return None;
        }
        let ifd = self.ifds.get(self.ifd_idx)?;
        let (col_f, row_f) = ifd.crs_to_pixel_pt(sx, sy);
        let value = cogzilla_kernel::checked_bilinear(
            col_f - 0.5,
            row_f - 0.5,
            (ifd.width.into(), ifd.height.into()),
            |x, y| {
                let h = self.read_px(ifd, x, y);
                if h.is_finite() { h } else { f64::NAN }
            },
        );
        value.is_finite().then_some(value + self.height_offset)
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
        let (x0, y0) = dem_crs.from_lonlat_deg_raw(cx, cy);
        let (x1, y1) = dem_crs.from_lonlat_deg_raw(cx + dlon, cy);
        let (x2, y2) = dem_crs.from_lonlat_deg_raw(cx, cy + dlat);
        let rx = (x1 - x0).hypot(y1 - y0);
        let ry = (x2 - x0).hypot(y2 - y0);
        if rx.is_finite() && ry.is_finite() && rx > 0.0 && ry > 0.0 {
            (rx, ry)
        } else {
            (dlon, dlat)
        }
    };

    let mut dem_ifd_idx = dem_cog.index.select_ifd(dem_rx, dem_ry, false);
    let full = dem_cog.index.full_res();
    let full_lon_domain = dem_crs.lon_domain(&full.pixel_to_crs, full.width);

    let pieces = if dem_crs.is_geographic() {
        longitude_pieces(w, e, full_lon_domain)
    } else {
        vec![(w, e)]
    };
    // Disjoint block ranges `[tx0, tx1, ty0, ty1]` of `ifd_idx` under the window.
    let compute_ranges = |ifd_idx: usize| -> Vec<[u32; 4]> {
        let ifd = &dem_cog.index.ifds[ifd_idx];
        let mut ranges = Vec::new();
        for &(west, east) in &pieces {
            let mut cmin = f64::INFINITY;
            let mut cmax = f64::NEG_INFINITY;
            let mut rmin = f64::INFINITY;
            let mut rmax = f64::NEG_INFINITY;
            for iy in 0..=4 {
                let lat = s + (n - s) * (iy as f64 / 4.0);
                for ix in 0..=4 {
                    let lon = west + (east - west) * (ix as f64 / 4.0);
                    let (sx, sy) = dem_crs.from_lonlat_deg_raw(lon, lat);
                    let sx = full_lon_domain.wrap(sx);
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
                continue;
            }
            let c0 = (cmin.floor() as i64) - 2;
            let c1 = (cmax.ceil() as i64) + 2;
            let r0 = (rmin.floor() as i64) - 2;
            let r1 = (rmax.ceil() as i64) + 2;
            let iw = ifd.width as i64;
            let ih = ifd.height as i64;
            if c1 < 0 || c0 >= iw || r1 < 0 || r0 >= ih {
                continue;
            }
            let tx0 = (c0.clamp(0, iw - 1) as u32) / ifd.tile_width;
            let tx1 = ((c1.clamp(0, iw - 1) as u32) / ifd.tile_width)
                .min(ifd.tiles_across.saturating_sub(1));
            let ty0 = (r0.clamp(0, ih - 1) as u32) / ifd.tile_height;
            let ty1 = ((r1.clamp(0, ih - 1) as u32) / ifd.tile_height)
                .min(ifd.tiles_down.saturating_sub(1));
            merge_block_range(&mut ranges, [tx0, tx1, ty0, ty1]);
        }
        ranges
    };
    let block_count = |ranges: &[[u32; 4]]| -> usize {
        ranges
            .iter()
            .map(|r| (r[1] - r[0] + 1) as usize * (r[3] - r[2] + 1) as usize)
            .sum()
    };

    let mut ranges = compute_ranges(dem_ifd_idx);
    // If a coarse request touches > MAX_PREFETCHED_DEM_BLOCKS, step down to a coarser overview if available.
    while block_count(&ranges) > MAX_PREFETCHED_DEM_BLOCKS {
        if dem_ifd_idx + 1 >= dem_cog.index.ifds.len() {
            return Err(TilerError::BadRequest(format!(
                "DEM query touches {} blocks, exceeding limit ({MAX_PREFETCHED_DEM_BLOCKS})",
                block_count(&ranges)
            )));
        }
        dem_ifd_idx += 1;
        ranges = compute_ranges(dem_ifd_idx);
    }
    if ranges.is_empty() {
        return Ok(PrefetchedDem::empty());
    }

    let dem_ifd = &dem_cog.index.ifds[dem_ifd_idx];
    let mut rects = Vec::with_capacity(ranges.len());
    let mut indices = Vec::with_capacity(block_count(&ranges));
    for [tx0, tx1, ty0, ty1] in ranges {
        rects.push(BlockRect {
            tx0,
            ty0,
            w: tx1 - tx0 + 1,
            h: ty1 - ty0 + 1,
            first: indices.len(),
        });
        for ty in ty0..=ty1 {
            for tx in tx0..=tx1 {
                indices.push(Some(dem_ifd.tile_index(tx, ty, 0) as u32));
            }
        }
    }
    debug_assert_eq!(
        indices.len(),
        rects.iter().map(BlockRect::len).sum::<usize>()
    );
    let tiles = engine.get_blocks(&dem_cog, dem_ifd_idx, &indices).await?;
    let scale = dem_cog.index.scales_f64.first().copied().unwrap_or(1.0);
    let offset = dem_cog.index.offsets_f64.first().copied().unwrap_or(0.0);

    // Check if one 16x16 grid cell spans more than 1 DEM pixel in either axis.
    let (dem_ifd_rx, dem_ifd_ry) = dem_ifd.pixel_resolution();
    let cell_crs_w = {
        let (x0, _) = dem_crs.from_lonlat_deg_raw(w, cy);
        let (x1, _) = dem_crs.from_lonlat_deg_raw(e, cy);
        (x1 - x0).abs() / 16.0
    };
    let cell_crs_h = {
        let (_, y0) = dem_crs.from_lonlat_deg_raw(cx, s);
        let (_, y1) = dem_crs.from_lonlat_deg_raw(cx, n);
        (y1 - y0).abs() / 16.0
    };
    let subcell_relief = (dem_ifd_rx > 0.0 && cell_crs_w > dem_ifd_rx * 1.1)
        || (dem_ifd_ry > 0.0 && cell_crs_h > dem_ifd_ry * 1.1);

    Ok(PrefetchedDem {
        crs: dem_crs,
        ifds: Arc::clone(&dem_cog.index.ifds),
        ifd_idx: dem_ifd_idx,
        rects,
        tiles,
        scale,
        offset,
        unit_m: crate::vertical::vertical_unit_m(&dem_cog.index.geo_keys)?,
        height_offset,
        lon_domain: full_lon_domain,
        subcell_relief,
        nodata: crate::cog_reader::cog_nodata(&dem_cog),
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
        [
            min_lon - 1e-6,
            min_lat - 1e-6,
            max_lon + 1e-6,
            max_lat + 1e-6,
        ],
        (1e-9, 1e-9),
        height_offset,
    )
    .await
}

/// Estimate `(target_wgs_rx_deg, target_wgs_ry_deg)` for a bounding box in `dst_crs` of dimensions `(w, h)`.
pub fn target_deg_res_for_bbox(
    dst_crs: &CrsModel,
    bbox: [f64; 4],
    w: usize,
    h: usize,
) -> (f64, f64) {
    let dlx = (bbox[2] - bbox[0]).abs() / (w.max(1) as f64);
    let dly = (bbox[3] - bbox[1]).abs() / (h.max(1) as f64);
    if dst_crs.is_geographic() {
        return (dlx.max(1e-9), dly.max(1e-9));
    }
    let cx = 0.5 * (bbox[0] + bbox[2]);
    let cy = 0.5 * (bbox[1] + bbox[3]);
    let (lon0, lat0) = dst_crs.to_lonlat_deg_raw(cx, cy);
    let (lon1, lat1) = dst_crs.to_lonlat_deg_raw(cx + dlx, cy);
    let (lon2, lat2) = dst_crs.to_lonlat_deg_raw(cx, cy + dly);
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
    dst_crs
        .transformer_to(&cogzilla_proj::CrsModel::WGS84)
        .bounds(cogzilla_proj::Bounds::from_array(bbox))
        .ok()
        .map(cogzilla_proj::Bounds::to_array)
        .unwrap_or([-180.0, -90.0, 180.0, 90.0])
}

/// Convert a `(x, y)` coordinate in `dst_crs` to WGS84 `(lon_deg, lat_deg)`.
#[inline(always)]
pub fn dst_xy_to_lonlat_deg(dst_crs: &CrsModel, x: f64, y: f64) -> (f64, f64) {
    match *dst_crs {
        CrsModel::WGS84 => {
            let lon = if x > 180.0 {
                x - 360.0
            } else if x < -180.0 {
                x + 360.0
            } else {
                x
            };
            (lon, y)
        }
        CrsModel::WEB_MERCATOR => cogzilla_proj::mercator_to_lonlat_deg(x, y),
        _ => dst_crs.to_lonlat_deg_raw(x, y),
    }
}

/// Check whether two WGS84 bounding boxes `[min_lon, min_lat, max_lon, max_lat]` intersect,
/// handling antimeridian-crossing bboxes and +/- 360 degree shifts.
pub use crate::geo::wgs84_bboxes_intersect as wgs84_boxes_intersect;

/// Geometric intersection test between a destination CRS bounding box `tb` and an RPC00B image
/// `[0..full_w, 0..full_h]` at nominal height `base_height`. Without one (a DEM decides heights)
/// every box is accepted; with one, edge or corner contact is outside.
pub fn tile_box_intersects_rpc(
    model: &RpcModel,
    full_w: u32,
    full_h: u32,
    base_height: impl Into<Option<f64>>,
    dst_crs: &CrsModel,
    tb: [f64; 4],
) -> bool {
    // Terrain can shift the footprint beyond its fixed-height bounds.
    let Some(base_height) = base_height.into() else {
        return true;
    };
    let rb = model
        .wgs84_bounds(full_w, full_h, base_height)
        .to_unwrapped_bounds()
        .to_array();
    let wb = wgs84_bounds_for_dst_bbox(dst_crs, tb);
    if !wgs84_boxes_intersect(rb, wb) {
        return false;
    }
    let wf = full_w as f64;
    let hf = full_h as f64;
    let [tx0, ty0, tx1, ty1] = tb;
    let project = |x: f64, y: f64| -> [f64; 2] {
        let (lon, lat) = dst_xy_to_lonlat_deg(dst_crs, x, y);
        model.forward_lonlat_h(lon, lat, base_height).into()
    };
    let corners = [(tx0, ty0), (tx1, ty0), (tx0, ty1), (tx1, ty1)].map(|(x, y)| project(x, y));
    // The image's outer pixel edges, in the model's own (samp, line) convention.
    let origin = model.corner_to_rpc_samp_line(0.0, 0.0).into();
    let rect = contact_rect(origin, [wf, hf], &corners);
    let pts_per_side = 8usize;
    for iy in 0..=pts_per_side {
        let y = ty0 + (ty1 - ty0) * (iy as f64 / pts_per_side as f64);
        for ix in 0..=pts_per_side {
            let x = tx0 + (tx1 - tx0) * (ix as f64 / pts_per_side as f64);
            let [samp, line] = project(x, y);
            if samp >= rect[0] && samp <= rect[2] && line >= rect[1] && line <= rect[3] {
                return true;
            }
        }
    }
    // Also check if image corners, edge midpoints or center project inside tb (small RPC scene
    // inside a large coarse tile).
    let anchored = [0.0, 0.5, 1.0].into_iter().any(|fx| {
        [0.0, 0.5, 1.0].into_iter().any(|fy| {
            let (samp, line) = model.corner_to_rpc_samp_line(fx * wf, fy * hf);
            let (lon, lat) = model.inverse_pixel_h(samp, line, base_height);
            lonlat_strictly_inside(dst_crs, tb, lon, lat)
        })
    });
    // A narrow image can cross the box between all of those points. The RPC polynomial has no
    // seam near its own footprint, but it does bow.
    let curvature_pad = |p: [f64; 2], q: [f64; 2], ratio: f64| {
        let pad = ratio * (q[0] - p[0]).hypot(q[1] - p[1]);
        Some([pad, pad])
    };
    anchored || outline_enters_rect(&project, tb, rect, &|_, _| false, &curvature_pad)
}

#[cfg(test)]
mod tests;
