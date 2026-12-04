//! Morton-ordered sparse block-grouped coordinate sampler over COG stacks and Zarr stores,
//! shared by `GET /*/point/{lon},{lat}`, `POST /*/points` (#733), and `POST /*/profile` (#732).

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

#[cfg(feature = "zarr")]
use cogzilla_codec::DecodedBand;
use cogzilla_codec::DecodedTile;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::ResampleMode;
use cogzilla_proj::{CrsModel, normalize_geographic_lon};
use cogzilla_tiff::PlanarConfig;
#[cfg(feature = "zarr")]
use cogzilla_zarr::{ZarrCaps, ZarrError, ZarrGeo, ZarrSparseChunks, ZarrStore};

use crate::block_store::CogBlockStore;
use crate::context::TilerContext;
use crate::error::TilerError;

/// 2-D Morton Z-order space-filling key interleaving `(x, y)` 16-bit/32-bit coordinates so
/// adjacent sparse blocks sort tightly for coalesced HTTP/S3 range requests and CPU cache reuse.
#[inline(always)]
pub const fn morton2d(x: u32, y: u32) -> u64 {
    #[inline(always)]
    const fn part1by1(n: u32) -> u64 {
        let mut x = n as u64;
        x = (x | (x << 16)) & 0x0000_FFFF_0000_FFFF;
        x = (x | (x << 8)) & 0x00FF_00FF_00FF_00FF;
        x = (x | (x << 4)) & 0x0F0F_0F0F_0F0F_0F0F;
        x = (x | (x << 2)) & 0x3333_3333_3333_3333;
        (x | (x << 1)) & 0x5555_5555_5555_5555
    }
    part1by1(x) | (part1by1(y) << 1)
}

/// Multi-point sampling result aligned 1:1 with input coordinates.
/// Out-of-bounds or nodata values are represented as `f64::NAN`.
#[derive(Debug, Clone)]
pub struct SampledPointMatrix {
    pub band_names: Vec<String>,
    pub band_descriptions: Vec<String>,
    pub rows: Vec<Vec<f64>>,
    pub blocks_fetched: usize,
    pub in_bounds_points: usize,
}

impl SampledPointMatrix {
    pub fn empty(band_names: Vec<String>, band_descriptions: Vec<String>, n_pts: usize) -> Self {
        let nb = band_names.len();
        Self {
            band_names,
            band_descriptions,
            rows: vec![vec![f64::NAN; nb]; n_pts],
            blocks_fetched: 0,
            in_bounds_points: 0,
        }
    }

    pub fn values_as_json_rows(&self) -> Vec<Vec<serde_json::Value>> {
        self.rows
            .iter()
            .map(|row| {
                row.iter()
                    .map(|&v| {
                        if v.is_finite() {
                            serde_json::json!(v)
                        } else {
                            serde_json::Value::Null
                        }
                    })
                    .collect()
            })
            .collect()
    }
}

/// Normalize incoming coordinates against optional `coord_crs`, enforcing §1.7 fail-fast (`400`)
/// whenever geographic WGS84 coordinates (whether `coord_crs` is omitted or explicitly WGS84 such
/// as `EPSG:4326`) exceed `[-360, 360] x [-90, 90]`, or any transformed latitude exceeds `[-90, 90]`.
pub fn normalize_batch_coords(
    raw_coords: &[[f64; 2]],
    coord_crs: Option<&CrsModel>,
    max_points: usize,
) -> Result<Vec<(f64, f64)>, TilerError> {
    if max_points > 0 && raw_coords.len() > max_points {
        return Err(TilerError::BadRequest(format!(
            "batch point count {} exceeds maximum limit ({max_points})",
            raw_coords.len()
        )));
    }
    let is_wgs84 = coord_crs.is_none_or(CrsModel::is_wgs84_degrees);
    let mut out = Vec::with_capacity(raw_coords.len());
    for (idx, &[x, y]) in raw_coords.iter().enumerate() {
        if !x.is_finite() || !y.is_finite() {
            return Err(TilerError::BadRequest(format!(
                "coordinate[{idx}] [{x}, {y}] must be finite"
            )));
        }
        let (lon, lat) = crate::geo::raw_coord_to_wgs84(x, y, coord_crs).map_err(|_| {
            TilerError::BadRequest(format!(
                "coordinate[{idx}] [{x}, {y}] could not be transformed to WGS84"
            ))
        })?;
        if (is_wgs84 && lon.abs() > 360.0) || lat.abs() > 90.0 {
            return Err(TilerError::BadRequest(format!(
                "coordinate[{idx}] [{x}, {y}] is outside WGS84 lon/lat bounds ([-360, 360] x [-90, 90]); \
                 if coordinates are in a projected CRS, specify coord_crs"
            )));
        }
        // Reject |lon| > 720 (symmetric ±2-turn rule -> caller maps to OOB or 404).
        let norm_lon = normalize_geographic_lon(lon).unwrap_or(f64::NAN);
        out.push((norm_lon, lat));
    }
    Ok(out)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PointResample {
    Nearest,
    Bilinear,
    Cubic,
}

impl PointResample {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Nearest => "nearest",
            Self::Bilinear => "bilinear",
            Self::Cubic => "cubic",
        }
    }

    pub fn from_mode(mode: ResampleMode) -> Result<Self, TilerError> {
        match mode {
            ResampleMode::Nearest => Ok(Self::Nearest),
            ResampleMode::Bilinear => Ok(Self::Bilinear),
            ResampleMode::Cubic => Ok(Self::Cubic),
            other => Err(TilerError::BadRequest(format!(
                "unsupported point resampling '{other:?}' (use nearest, bilinear, or cubic)"
            ))),
        }
    }
}

impl std::fmt::Display for PointResample {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for PointResample {
    type Err = cogzilla_raster::ParseEnumError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "nearest" => Ok(Self::Nearest),
            "bilinear" => Ok(Self::Bilinear),
            "cubic" => Ok(Self::Cubic),
            _ => Err(cogzilla_raster::ParseEnumError(format!(
                "unknown point resampling '{s}' (expected one of: nearest, bilinear, cubic)"
            ))),
        }
    }
}

/// Keys/Catmull-Rom cubic interpolation weights (`a = -0.5`, matching `cogzilla-kernel`).
#[inline(always)]
fn cubic_weights_f64(t: f64) -> [f64; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    [
        (-0.5 * t3) + t2 - (0.5 * t),
        (1.5 * t3) - (2.5 * t2) + 1.0,
        (-1.5 * t3) + (2.0 * t2) + (0.5 * t),
        (0.5 * t3) - (0.5 * t2),
    ]
}

/// IFD dimensions and tile grid geometry for [`collect_stencil_tiles`].
#[derive(Clone, Copy)]
pub(crate) struct StencilTileGrid {
    pub(crate) ifd_w: i64,
    pub(crate) ifd_h: i64,
    pub(crate) tile_w: u32,
    pub(crate) tile_h: u32,
}

/// Small-set accumulator for touched `(tx, ty)` tiles (#956): stores up to 8 unique tiles inline
/// on the stack (covering all single-point queries without SipHash/heap allocation) and promotes
/// to a `HashSet` only for larger multi-point batches.
enum TouchedTiles {
    Small { buf: [(u32, u32); 8], len: usize },
    Large(HashSet<(u32, u32)>),
}

impl TouchedTiles {
    #[inline]
    fn new() -> Self {
        Self::Small {
            buf: [(0, 0); 8],
            len: 0,
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        match self {
            Self::Small { len, .. } => *len == 0,
            Self::Large(set) => set.is_empty(),
        }
    }

    #[inline]
    fn insert(&mut self, tile: (u32, u32)) {
        match self {
            Self::Small { buf, len } => {
                if buf[..*len].contains(&tile) {
                    return;
                }
                if *len < buf.len() {
                    buf[*len] = tile;
                    *len += 1;
                } else {
                    let mut set = HashSet::with_capacity(16);
                    set.extend(buf.iter().copied());
                    set.insert(tile);
                    *self = Self::Large(set);
                }
            }
            Self::Large(set) => {
                set.insert(tile);
            }
        }
    }

    fn into_vec(self) -> Vec<(u32, u32)> {
        match self {
            Self::Small { buf, len } => buf[..len].to_vec(),
            Self::Large(set) => set.into_iter().collect(),
        }
    }
}

/// Small-map lookup for fetched tiles (#956): avoids `HashMap` allocation for `<= 8` blocks
/// (all single-point queries).
enum TileLookup<'a, K: Copy + Eq + std::hash::Hash> {
    Small(Vec<(K, &'a Arc<DecodedTile>)>),
    Large(HashMap<K, &'a Arc<DecodedTile>>),
}

impl<'a, K: Copy + Eq + std::hash::Hash> TileLookup<'a, K> {
    fn from_pairs(pairs: impl ExactSizeIterator<Item = (K, Option<&'a Arc<DecodedTile>>)>) -> Self {
        if pairs.len() <= 8 {
            let mut v = Vec::with_capacity(pairs.len());
            for (k, opt) in pairs {
                if let Some(t) = opt {
                    v.push((k, t));
                }
            }
            Self::Small(v)
        } else {
            let mut m = HashMap::with_capacity(pairs.len());
            for (k, opt) in pairs {
                if let Some(t) = opt {
                    m.insert(k, t);
                }
            }
            Self::Large(m)
        }
    }

    #[inline]
    fn get(&self, key: &K) -> Option<&'a Arc<DecodedTile>> {
        match self {
            Self::Small(v) => v.iter().find_map(|(k, t)| (k == key).then_some(*t)),
            Self::Large(m) => m.get(key).copied(),
        }
    }
}

pub(crate) fn collect_stencil_tiles_with(
    col_f: f64,
    row_f: f64,
    grid: StencilTileGrid,
    mode: PointResample,
    mut emit: impl FnMut((u32, u32)),
) -> bool {
    if !col_f.is_finite() || !row_f.is_finite() {
        return false;
    }
    let ifd_w = grid.ifd_w;
    let ifd_h = grid.ifd_h;
    let tw = grid.tile_w as i64;
    let th = grid.tile_h as i64;
    match mode {
        PointResample::Nearest => {
            let col = col_f.floor() as i64;
            let row = row_f.floor() as i64;
            if col < 0 || row < 0 || col >= ifd_w || row >= ifd_h {
                return false;
            }
            emit(((col / tw) as u32, (row / th) as u32));
            true
        }
        PointResample::Bilinear => {
            let u = col_f - 0.5;
            let v = row_f - 0.5;
            if u < -0.5 || u > (ifd_w as f64) - 0.5 || v < -0.5 || v > (ifd_h as f64) - 0.5 {
                return false;
            }
            let x0 = u.floor() as i64;
            let y0 = v.floor() as i64;
            for dy in 0..=1 {
                let py = y0 + dy;
                if py < 0 || py >= ifd_h {
                    continue;
                }
                for dx in 0..=1 {
                    let px = x0 + dx;
                    if px >= 0 && px < ifd_w {
                        emit(((px / tw) as u32, (py / th) as u32));
                    }
                }
            }
            true
        }
        PointResample::Cubic => {
            let u = col_f - 0.5;
            let v = row_f - 0.5;
            if u < -0.5 || u > (ifd_w as f64) - 0.5 || v < -0.5 || v > (ifd_h as f64) - 0.5 {
                return false;
            }
            let x0 = u.floor() as i64;
            let y0 = v.floor() as i64;
            for dy in -1..=2 {
                let py = y0 + dy;
                if py < 0 || py >= ifd_h {
                    continue;
                }
                for dx in -1..=2 {
                    let px = x0 + dx;
                    if px >= 0 && px < ifd_w {
                        emit(((px / tw) as u32, (py / th) as u32));
                    }
                }
            }
            true
        }
    }
}

#[cfg(feature = "zarr")]
pub(crate) fn collect_stencil_tiles(
    col_f: f64,
    row_f: f64,
    grid: StencilTileGrid,
    mode: PointResample,
    tile_set: &mut HashSet<(u32, u32)>,
) -> bool {
    collect_stencil_tiles_with(col_f, row_f, grid, mode, |t| {
        tile_set.insert(t);
    })
}

pub(crate) fn eval_stencil_f64(
    col_f: f64,
    row_f: f64,
    ifd_w: i64,
    ifd_h: i64,
    mode: PointResample,
    read_px: impl Fn(i64, i64) -> f64,
) -> f64 {
    match mode {
        PointResample::Nearest => {
            let col = col_f.floor() as i64;
            let row = row_f.floor() as i64;
            if col < 0 || row < 0 || col >= ifd_w || row >= ifd_h {
                return f64::NAN;
            }
            read_px(col, row)
        }
        PointResample::Bilinear => {
            let u = col_f - 0.5;
            let v = row_f - 0.5;
            if u < -0.5 || u > (ifd_w as f64) - 0.5 || v < -0.5 || v > (ifd_h as f64) - 0.5 {
                return f64::NAN;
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
                if px >= 0 && px < ifd_w && py >= 0 && py < ifd_h {
                    wtot += w;
                    let val = read_px(px, py);
                    if val.is_finite() {
                        sum += val * w;
                        wsum += w;
                    }
                }
            }
            if wsum >= 0.5 * wtot && wsum > 1e-6 {
                sum / wsum
            } else {
                f64::NAN
            }
        }
        PointResample::Cubic => {
            let u = col_f - 0.5;
            let v = row_f - 0.5;
            if u < -0.5 || u > (ifd_w as f64) - 0.5 || v < -0.5 || v > (ifd_h as f64) - 0.5 {
                return f64::NAN;
            }
            let x0 = u.floor() as i64;
            let y0 = v.floor() as i64;
            let wx = cubic_weights_f64(u - (x0 as f64));
            let wy = cubic_weights_f64(v - (y0 as f64));
            let mut sum = 0.0f64;
            let mut wsum = 0.0f64;
            for (jy, &wyv) in wy.iter().enumerate() {
                let py = y0 + (jy as i64) - 1;
                if py < 0 || py >= ifd_h {
                    continue;
                }
                for (ix, &wxv) in wx.iter().enumerate() {
                    let px = x0 + (ix as i64) - 1;
                    if px < 0 || px >= ifd_w {
                        continue;
                    }
                    let val = read_px(px, py);
                    if val.is_finite() {
                        let w = wxv * wyv;
                        sum += val * w;
                        wsum += w;
                    }
                }
            }
            if wsum.abs() > 1e-6 {
                sum / wsum
            } else {
                f64::NAN
            }
        }
    }
}

fn select_cog_bands(
    count: usize,
    extra_samples: &[u16],
    selected_1based: Option<&[u16]>,
) -> Result<(Vec<usize>, Vec<String>), TilerError> {
    if let Some(sel) = selected_1based
        && !sel.is_empty()
    {
        let mut bands = Vec::with_capacity(sel.len());
        let mut names = Vec::with_capacity(sel.len());
        for &b in sel {
            if b == 0 || (b as usize) > count {
                return Err(TilerError::BadRequest(format!(
                    "band index bidx={b} out of range (dataset has {count} bands)"
                )));
            }
            bands.push((b - 1) as usize);
            names.push(format!("b{b}"));
        }
        return Ok((bands, names));
    }
    let alpha_idx = cogzilla_codec::alpha_channel_index(count, extra_samples);
    let data_bands: Vec<usize> = (0..count).filter(|&b| Some(b) != alpha_idx).collect();
    let names = data_bands.iter().map(|&b| format!("b{}", b + 1)).collect();
    Ok((data_bands, names))
}

/// Sample a batch of WGS84 `(lon, lat)` points against an `OpenedCog` at IFD index `ifd_idx`,
/// sorting touched blocks in 2-D Morton order and enforcing `max_blocks` before reading.
#[allow(clippy::too_many_arguments)]
pub async fn sample_cog_points_at_ifd<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cog: &OpenedCog,
    ifd_idx: usize,
    lonlat_pts: &[(f64, f64)],
    selected_bands_1based: Option<&[u16]>,
    resample: ResampleMode,
    unscale: bool,
    nodata_override: Option<f64>,
    max_blocks: usize,
) -> Result<SampledPointMatrix, TilerError> {
    let ortho = crate::ortho::OrthoOptions::default();
    sample_cog_points_at_ifd_with_ortho(
        engine,
        cog,
        lonlat_pts,
        &CogPointSampleOptions {
            ifd_idx,
            selected_bands_1based,
            resample,
            unscale,
            nodata_override,
            max_blocks,
            ortho: &ortho,
        },
    )
    .await
}

/// Options for [`sample_cog_points_at_ifd_with_ortho`].
#[derive(Clone, Copy, Debug)]
pub struct CogPointSampleOptions<'a> {
    pub ifd_idx: usize,
    pub selected_bands_1based: Option<&'a [u16]>,
    pub resample: ResampleMode,
    pub unscale: bool,
    pub nodata_override: Option<f64>,
    pub max_blocks: usize,
    pub ortho: &'a crate::ortho::OrthoOptions,
}

/// [`sample_cog_points_at_ifd`] with explicit RPC00B height / DEM orthorectification options.
pub async fn sample_cog_points_at_ifd_with_ortho<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cog: &OpenedCog,
    lonlat_pts: &[(f64, f64)],
    opts: &CogPointSampleOptions<'_>,
) -> Result<SampledPointMatrix, TilerError> {
    let ifd_idx = opts.ifd_idx;
    let selected_bands_1based = opts.selected_bands_1based;
    let resample = opts.resample;
    let unscale = opts.unscale;
    let nodata_override = opts.nodata_override;
    let max_blocks = opts.max_blocks;
    let ortho = opts.ortho;
    let mode = PointResample::from_mode(resample)?;
    let crs = engine.get_or_build_crs(cog)?;
    let rpc_ctx = crate::ortho::resolve_cog_rpc(cog, ortho)?;
    let ifd = cog
        .index
        .ifds
        .get(ifd_idx)
        .unwrap_or_else(|| cog.index.full_res());
    let effective_ifd = if cog.index.ifds.get(ifd_idx).is_some() {
        ifd_idx
    } else {
        0
    };
    let count = ifd.samples_per_pixel as usize;
    let (data_bands, band_names) = select_cog_bands(count, &ifd.extra_samples, selected_bands_1based)?;
    if lonlat_pts.is_empty() {
        return Ok(SampledPointMatrix::empty(
            band_names.clone(),
            band_names,
            0,
        ));
    }

    let lon_domain = crs.lon_domain(&ifd.pixel_to_crs, ifd.width);
    let ifd_w = ifd.width as i64;
    let ifd_h = ifd.height as i64;
    let dem = if rpc_ctx.is_some() {
        if let Some(ref dem_url) = ortho.dem_url {
            Some(
                crate::ortho::prefetch_dem_for_points(
                    engine,
                    dem_url,
                    lonlat_pts,
                    ortho.rpc_height_offset,
                )
                .await?,
            )
        } else {
            None
        }
    } else {
        None
    };
    let full = cog.index.full_res();
    let rpc_scale_x = (full.width as f64) / (ifd.width.max(1) as f64);
    let rpc_scale_y = (full.height as f64) / (ifd.height.max(1) as f64);

    let mut pixel_coords: Vec<Option<(f64, f64)>> = Vec::with_capacity(lonlat_pts.len());
    let mut touched_tiles = TouchedTiles::new();

    for &(norm_lon, lat) in lonlat_pts {
        if !norm_lon.is_finite() || !lat.is_finite() || lat.abs() > 90.0 {
            pixel_coords.push(None);
            continue;
        }
        let (col_f, row_f) = if let Some(ref resolved) = rpc_ctx {
            use cogzilla_proj::ElevationSampler;
            let elev = dem
                .as_ref()
                .and_then(|d| d.sample_lonlat(norm_lon, lat))
                .unwrap_or(resolved.base_height);
            resolved.model.forward_to_ifd_corner(
                norm_lon,
                lat,
                elev,
                rpc_scale_x,
                rpc_scale_y,
            )
        } else {
            let (sx, sy) = crs.from_lonlat_deg(norm_lon, lat);
            let sx = lon_domain.wrap_lon_into_domain(sx);
            ifd.crs_to_pixel_pt(sx, sy)
        };
        if collect_stencil_tiles_with(
            col_f,
            row_f,
            StencilTileGrid {
                ifd_w,
                ifd_h,
                tile_w: ifd.tile_width,
                tile_h: ifd.tile_height,
            },
            mode,
            |t| touched_tiles.insert(t),
        ) {
            pixel_coords.push(Some((col_f, row_f)));
        } else {
            pixel_coords.push(None);
        }
    }

    if touched_tiles.is_empty() {
        return Ok(SampledPointMatrix::empty(
            band_names.clone(),
            band_names,
            lonlat_pts.len(),
        ));
    }
    let in_bounds_points = pixel_coords.iter().filter(|pc| pc.is_some()).count();

    let mut morton_tiles: Vec<(u32, u32)> = touched_tiles.into_vec();
    if morton_tiles.len() > 1 {
        morton_tiles.sort_unstable_by_key(|&(tx, ty)| (morton2d(tx, ty), ty, tx));
    }

    let maybe_unscale = |b: usize, v: f64| -> f64 {
        if let Some(nd) = nodata_override
            && !nd.is_nan()
            && v == nd
        {
            return f64::NAN;
        }
        if unscale && !v.is_nan() {
            let sc = cog.index.scales_f64.get(b).copied().unwrap_or(1.0);
            let off = cog.index.offsets_f64.get(b).copied().unwrap_or(0.0);
            v * sc + off
        } else {
            v
        }
    };

    let tw = ifd.tile_width as i64;
    let th = ifd.tile_height as i64;
    let tw_usize = ifd.tile_width as usize;

    let (rows, blocks_fetched) = match ifd.planar_config {
        PlanarConfig::Chunky => {
            if max_blocks > 0 && morton_tiles.len() > max_blocks {
                return Err(TilerError::BadRequest(format!(
                    "batch point query touches {} blocks, exceeding maximum block limit ({max_blocks})",
                    morton_tiles.len()
                )));
            }
            let indices: Vec<Option<u32>> = morton_tiles
                .iter()
                .map(|&(tx, ty)| Some(ifd.tile_index(tx, ty, 0) as u32))
                .collect();
            let tiles = engine.get_blocks(cog, effective_ifd, &indices).await?;
            let n_blocks = indices.len();
            let tile_map = TileLookup::from_pairs(
                morton_tiles
                    .iter()
                    .copied()
                    .zip(tiles.iter().map(Option::as_ref)),
            );

            let mut out_rows = Vec::with_capacity(lonlat_pts.len());
            for pc in pixel_coords {
                let Some((col_f, row_f)) = pc else {
                    out_rows.push(vec![f64::NAN; data_bands.len()]);
                    continue;
                };
                let mut row_vals = Vec::with_capacity(data_bands.len());
                for &b in &data_bands {
                    let v = eval_stencil_f64(col_f, row_f, ifd_w, ifd_h, mode, |px, py| {
                        let tx = (px / tw) as u32;
                        let ty = (py / th) as u32;
                        let pidx = ((py % th) as usize) * tw_usize + ((px % tw) as usize);
                        let raw = tile_map
                            .get(&(tx, ty))
                            .and_then(|t| t.bands.get(b))
                            .map(|band| band.data.get_f64(pidx))
                            .unwrap_or(f64::NAN);
                        maybe_unscale(b, raw)
                    });
                    row_vals.push(v);
                }
                out_rows.push(row_vals);
            }
            (out_rows, n_blocks)
        }
        PlanarConfig::Planar => {
            // Deduplicate physical band planes even if caller repeated a band in bidx (e.g. bidx=1,1,1)
            let mut uniq_bands: Vec<usize> = data_bands.clone();
            uniq_bands.sort_unstable();
            uniq_bands.dedup();

            let blocks_needed = morton_tiles.len().saturating_mul(uniq_bands.len());
            if max_blocks > 0 && blocks_needed > max_blocks {
                return Err(TilerError::BadRequest(format!(
                    "batch point query touches {blocks_needed} planar blocks, exceeding maximum block limit ({max_blocks})"
                )));
            }
            let mut keys: Vec<(u32, u32, usize)> = Vec::with_capacity(blocks_needed);
            let mut indices: Vec<Option<u32>> = Vec::with_capacity(blocks_needed);
            for &(tx, ty) in &morton_tiles {
                for &b in &uniq_bands {
                    keys.push((tx, ty, b));
                    indices.push(Some(ifd.tile_index(tx, ty, b as u16) as u32));
                }
            }
            let tiles = engine.get_blocks(cog, effective_ifd, &indices).await?;
            let tile_map = TileLookup::from_pairs(
                keys.iter()
                    .copied()
                    .zip(tiles.iter().map(Option::as_ref)),
            );

            let mut out_rows = Vec::with_capacity(lonlat_pts.len());
            for pc in pixel_coords {
                let Some((col_f, row_f)) = pc else {
                    out_rows.push(vec![f64::NAN; data_bands.len()]);
                    continue;
                };
                let mut row_vals = Vec::with_capacity(data_bands.len());
                for &b in &data_bands {
                    let v = eval_stencil_f64(col_f, row_f, ifd_w, ifd_h, mode, |px, py| {
                        let tx = (px / tw) as u32;
                        let ty = (py / th) as u32;
                        let pidx = ((py % th) as usize) * tw_usize + ((px % tw) as usize);
                        let raw = tile_map
                            .get(&(tx, ty, b))
                            .and_then(|t| t.bands.first())
                            .map(|band| band.data.get_f64(pidx))
                            .unwrap_or(f64::NAN);
                        maybe_unscale(b, raw)
                    });
                    row_vals.push(v);
                }
                out_rows.push(row_vals);
            }
            (out_rows, blocks_needed)
        }
    };

    Ok(SampledPointMatrix {
        band_names: band_names.clone(),
        band_descriptions: band_names,
        rows,
        blocks_fetched,
        in_bounds_points,
    })
}

/// Shared WGS84-to-Zarr-pixel projector and stencil collector used by `GET /zarr/point`,
/// `POST /zarr/points`, and `GET|POST /zarr/timeseries` (#797).
#[cfg(feature = "zarr")]
#[derive(Debug, Clone)]
pub struct ZarrPointProjection {
    geo: ZarrGeo,
    pub ifd_w: i64,
    pub ifd_h: i64,
    pub tile_w: u32,
    pub tile_h: u32,
}

#[cfg(feature = "zarr")]
impl ZarrPointProjection {
    pub fn new(
        meta: &cogzilla_zarr::ArrayMeta,
        x_axis: usize,
        y_axis: usize,
        geo: &ZarrGeo,
    ) -> Result<Self, ZarrError> {
        let sharding = cogzilla_zarr::ShardingConfig::from_meta(meta)?;
        let eff_chunk_shape: &[u64] = sharding
            .as_ref()
            .map(|s| s.inner_chunk_shape.as_slice())
            .unwrap_or(&meta.chunk_shape);
        let ifd_w = *meta
            .shape
            .get(x_axis)
            .ok_or_else(|| ZarrError::InvalidSelection {
                detail: format!(
                    "x_axis {x_axis} out of range for array shape of rank {}",
                    meta.shape.len()
                ),
            })? as i64;
        let ifd_h = *meta
            .shape
            .get(y_axis)
            .ok_or_else(|| ZarrError::InvalidSelection {
                detail: format!(
                    "y_axis {y_axis} out of range for array shape of rank {}",
                    meta.shape.len()
                ),
            })? as i64;
        let tile_w = (*eff_chunk_shape
            .get(x_axis)
            .ok_or_else(|| ZarrError::InvalidSelection {
                detail: format!(
                    "x_axis {x_axis} out of range for chunk shape of rank {}",
                    eff_chunk_shape.len()
                ),
            })? as u32)
            .max(1);
        let tile_h = (*eff_chunk_shape
            .get(y_axis)
            .ok_or_else(|| ZarrError::InvalidSelection {
                detail: format!(
                    "y_axis {y_axis} out of range for chunk shape of rank {}",
                    eff_chunk_shape.len()
                ),
            })? as u32)
            .max(1);
        Ok(Self {
            geo: geo.clone(),
            ifd_w,
            ifd_h,
            tile_w,
            tile_h,
        })
    }

    #[inline]
    pub fn project_lonlat(&self, norm_lon: f64, lat: f64) -> Option<(f64, f64)> {
        if !norm_lon.is_finite() || !lat.is_finite() || lat.abs() > 90.0 {
            return None;
        }
        self.geo.lonlat_to_pixel(norm_lon, lat)
    }

    #[inline]
    pub fn collect_stencil(
        &self,
        col_f: f64,
        row_f: f64,
        mode: PointResample,
        tile_set: &mut HashSet<(u32, u32)>,
    ) -> bool {
        collect_stencil_tiles(
            col_f,
            row_f,
            StencilTileGrid {
                ifd_w: self.ifd_w,
                ifd_h: self.ifd_h,
                tile_w: self.tile_w,
                tile_h: self.tile_h,
            },
            mode,
            tile_set,
        )
    }

    #[inline]
    pub fn eval_stencil_f64(
        &self,
        col_f: f64,
        row_f: f64,
        mode: PointResample,
        read_px: impl Fn(i64, i64) -> f64,
    ) -> f64 {
        eval_stencil_f64(col_f, row_f, self.ifd_w, self.ifd_h, mode, read_px)
    }
}

/// Sample a batch of WGS84 `(lon, lat)` points against a Zarr 2-D/3-D array using sparse
/// Morton-sorted chunks via [`cogzilla_zarr::SparseChunksRequest`].
#[cfg(feature = "zarr")]
#[allow(clippy::too_many_arguments)]
pub async fn sample_zarr_points(
    store: &dyn ZarrStore,
    array_prefix: &str,
    meta: &cogzilla_zarr::ArrayMeta,
    x_axis: usize,
    y_axis: usize,
    geo: &ZarrGeo,
    band_idx: Option<u64>,
    lonlat_pts: &[(f64, f64)],
    resample: ResampleMode,
    unscale: bool,
    nodata_override: Option<f64>,
    max_blocks: usize,
) -> Result<SampledPointMatrix, cogzilla_zarr::ZarrError> {
    let single = [("b1".to_string(), band_idx)];
    sample_zarr_points_bands(
        store,
        array_prefix,
        meta,
        x_axis,
        y_axis,
        geo,
        &single,
        lonlat_pts,
        resample,
        unscale,
        nodata_override,
        max_blocks,
    )
    .await
}

/// Sample a batch of WGS84 `(lon, lat)` points across one or more `(band_name, band_idx)` slices
/// of a Zarr 2-D/3-D array using sparse Morton-sorted chunks.
#[cfg(feature = "zarr")]
#[allow(clippy::too_many_arguments)]
pub async fn sample_zarr_points_bands(
    store: &dyn ZarrStore,
    array_prefix: &str,
    meta: &cogzilla_zarr::ArrayMeta,
    x_axis: usize,
    y_axis: usize,
    geo: &ZarrGeo,
    bands: &[(String, Option<u64>)],
    lonlat_pts: &[(f64, f64)],
    resample: ResampleMode,
    unscale: bool,
    nodata_override: Option<f64>,
    max_blocks: usize,
) -> Result<SampledPointMatrix, cogzilla_zarr::ZarrError> {
    let mode = PointResample::from_mode(resample).map_err(|e| ZarrError::InvalidSelection {
        detail: e.to_string(),
    })?;
    let band_names: Vec<String> = bands.iter().map(|(name, _)| name.clone()).collect();
    if lonlat_pts.is_empty() || bands.is_empty() {
        return Ok(SampledPointMatrix::empty(
            band_names.clone(),
            band_names,
            lonlat_pts.len(),
        ));
    }

    let proj = ZarrPointProjection::new(meta, x_axis, y_axis, geo)?;

    let mut pixel_coords: Vec<Option<(f64, f64)>> = Vec::with_capacity(lonlat_pts.len());
    let mut touched_chunks: HashSet<(u32, u32)> = HashSet::new();

    for &(norm_lon, lat) in lonlat_pts {
        let Some((col_f, row_f)) = proj.project_lonlat(norm_lon, lat) else {
            pixel_coords.push(None);
            continue;
        };
        if proj.collect_stencil(col_f, row_f, mode, &mut touched_chunks) {
            pixel_coords.push(Some((col_f, row_f)));
        } else {
            pixel_coords.push(None);
        }
    }

    if touched_chunks.is_empty() {
        return Ok(SampledPointMatrix::empty(
            band_names.clone(),
            band_names,
            lonlat_pts.len(),
        ));
    }
    let in_bounds_points = pixel_coords.iter().filter(|pc| pc.is_some()).count();

    let mut morton_chunks: Vec<(u32, u32)> = touched_chunks.into_iter().collect();
    morton_chunks.sort_unstable_by_key(|&(tx, ty)| (morton2d(tx, ty), ty, tx));

    let mut caps = ZarrCaps::from_env();
    let total_chunk_reads = morton_chunks.len().saturating_mul(bands.len());
    if max_blocks > 0 && total_chunk_reads > max_blocks {
        return Err(ZarrError::CapExceeded {
            kind: "covering chunk count",
            computed: total_chunk_reads,
            cap: max_blocks,
        });
    }
    if max_blocks == 0 {
        caps.max_chunks_per_request = usize::MAX;
    }

    let eff_nodata = crate::zarr::effective_zarr_nodata(
        meta.dtype,
        nodata_override,
    );
    let mut out_rows: Vec<Vec<f64>> = (0..lonlat_pts.len())
        .map(|_| Vec::with_capacity(bands.len()))
        .collect();
    let mut blocks_fetched = 0usize;

    for &(_, band_idx) in bands {
        let ZarrSparseChunks {
            ifd_w: cw_full,
            ifd_h: ch_full,
            tile_w,
            tile_h,
            scale_offset,
            chunks,
        } = cogzilla_zarr::SparseChunksRequest::new(array_prefix, meta, &morton_chunks)
            .with_band(band_idx)
            .with_concurrency(16)
            .with_caps(caps)
            .with_nodata_override(eff_nodata)
            .read_sparse_chunks(store)
            .await?;
        blocks_fetched += morton_chunks.len();

        let tw = tile_w as i64;
        let th = tile_h as i64;
        let tw_usize = tile_w as usize;
        let read_band_val = |band: &DecodedBand, pidx: usize| -> f64 {
            let mut v = band.data.get_f64(pidx);
            if unscale
                && !v.is_nan()
                && let Some((sc, off)) = scale_offset
            {
                v = v * sc + off;
            }
            v
        };

        for (pt_i, pc) in pixel_coords.iter().enumerate() {
            let Some((col_f, row_f)) = *pc else {
                out_rows[pt_i].push(f64::NAN);
                continue;
            };
            let v =
                eval_stencil_f64(col_f, row_f, cw_full as i64, ch_full as i64, mode, |px, py| {
                    let tx = (px / tw) as u32;
                    let ty = (py / th) as u32;
                    let pidx = ((py % th) as usize) * tw_usize + ((px % tw) as usize);
                    chunks
                        .get(&(tx, ty))
                        .and_then(|opt| opt.as_ref())
                        .map(|band| read_band_val(band, pidx))
                        .unwrap_or(f64::NAN)
                });
            out_rows[pt_i].push(v);
        }
    }

    Ok(SampledPointMatrix {
        band_names: band_names.clone(),
        band_descriptions: band_names,
        rows: out_rows,
        blocks_fetched,
        in_bounds_points,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_batch_coords_rejects_out_of_range_wgs84_with_explicit_epsg4326() {
        let wgs84 = CrsModel::Geographic;
        // Out-of-range latitude (lat=200) must be rejected with 400 BadRequest even when
        // coord_crs=EPSG:4326 is explicitly passed.
        for bad in [[0.0, 200.0], [0.0, -91.0], [400.0, 10.0], [-400.0, 10.0]] {
            assert!(
                matches!(
                    normalize_batch_coords(&[bad], Some(&wgs84), 100),
                    Err(TilerError::BadRequest(_))
                ),
                "expected BadRequest for {bad:?} with explicit EPSG:4326"
            );
            assert!(
                matches!(
                    normalize_batch_coords(&[bad], None, 100),
                    Err(TilerError::BadRequest(_))
                ),
                "expected BadRequest for {bad:?} with omitted coord_crs"
            );
        }

        // Valid geographic coordinates (including antimeridian wrap within [-360, 360]) succeed.
        let ok = normalize_batch_coords(&[[-122.4, 37.8], [181.5, -17.0]], Some(&wgs84), 100)
            .unwrap();
        assert_eq!(ok.len(), 2);
        assert!((ok[0].0 - (-122.4)).abs() < 1e-12);
        assert!((ok[0].1 - 37.8).abs() < 1e-12);
        assert!((ok[1].0 - (-178.5)).abs() < 1e-12);
        assert!((ok[1].1 - (-17.0)).abs() < 1e-12);

        // Single-point coord_to_lonlat also rejects out-of-range latitudes.
        assert!(matches!(
            crate::geo::coord_to_lonlat(0.0, 200.0, Some(&wgs84)),
            Err(TilerError::NotFound(_))
        ));
    }

    #[test]
    fn touched_tiles_deduplicates_inline_and_promotes_past_eight_956() {
        let mut small = TouchedTiles::new();
        assert!(small.is_empty());
        for _ in 0..3 {
            small.insert((1, 2));
            small.insert((3, 4));
        }
        assert!(matches!(small, TouchedTiles::Small { len: 2, .. }));
        let mut v = small.into_vec();
        v.sort_unstable();
        assert_eq!(v, vec![(1, 2), (3, 4)]);

        let mut promoted = TouchedTiles::new();
        for i in 0..12u32 {
            promoted.insert((i, i + 1));
            promoted.insert((i, i + 1));
        }
        assert!(matches!(promoted, TouchedTiles::Large(_)));
        let mut v = promoted.into_vec();
        v.sort_unstable();
        assert_eq!(v.len(), 12);
        assert_eq!(v[0], (0, 1));
        assert_eq!(v[11], (11, 12));
    }

    #[cfg(feature = "zarr")]
    #[test]
    fn zarr_point_projection_rejects_out_of_bounds_axes() {
        use cogzilla_raster::{Affine2D, SampleType};
        use cogzilla_zarr::{ArrayMeta, ChunkKeyEncoding, Endianness, ZarrCrs, ZarrGrid, ZarrVersion};

        let mut meta = ArrayMeta {
            version: ZarrVersion::V3,
            shape: vec![64, 128],
            chunk_shape: vec![16, 32],
            dtype: SampleType::Float32,
            string_dtype: None,
            endianness: Endianness::Little,
            fill_value: Some(f64::NAN),
            fill_value_typed: None,
            codecs: vec![],
            chunk_key: ChunkKeyEncoding::Default { separator: '/' },
            dimension_names: Some(vec![Some("y".into()), Some("x".into())]),
            attributes: Default::default(),
            unreadable: None,
            cf_unsigned: false,
        };
        let geo = ZarrGeo {
            crs: ZarrCrs {
                model: CrsModel::Geographic,
                epsg: Some(4326),
                description: "EPSG:4326".into(),
            },
            grid: ZarrGrid::Regular(Affine2D::from_gdal([0.0, 1.0, 0.0, 0.0, 0.0, -1.0])),
            width: 128,
            height: 64,
            bounds: [0.0, -64.0, 128.0, 0.0],
            x_dim: "x".into(),
            y_dim: "y".into(),
            lon_0_360: false,
            lon_wrap_shift: 0,
        };

        // In-bounds axes succeed.
        let proj = ZarrPointProjection::new(&meta, 1, 0, &geo).unwrap();
        assert_eq!((proj.ifd_w, proj.ifd_h, proj.tile_w, proj.tile_h), (128, 64, 32, 16));

        // Out-of-bounds x_axis or y_axis against shape returns InvalidSelection.
        assert!(matches!(
            ZarrPointProjection::new(&meta, 2, 0, &geo),
            Err(ZarrError::InvalidSelection { .. })
        ));
        assert!(matches!(
            ZarrPointProjection::new(&meta, 1, 2, &geo),
            Err(ZarrError::InvalidSelection { .. })
        ));

        // Out-of-bounds axis against effective chunk_shape returns InvalidSelection.
        meta.chunk_shape = vec![16];
        assert!(matches!(
            ZarrPointProjection::new(&meta, 1, 0, &geo),
            Err(ZarrError::InvalidSelection { .. })
        ));
    }
}
