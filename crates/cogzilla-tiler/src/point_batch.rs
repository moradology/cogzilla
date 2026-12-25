#![warn(missing_docs)]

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
use crate::output::select::DefaultBands;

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

/// The GDAL description of source band `band_1based`, `None` when absent or empty.
fn gdal_band_description(cog: &OpenedCog, band_1based: u16) -> Option<&str> {
    let i = usize::from(band_1based).checked_sub(1)?;
    let description = cog.index.band_descriptions.get(i)?;
    (!description.is_empty()).then_some(description.as_str())
}

/// The GDAL description of source band `band_1based`, else `b{band_1based}`.
pub fn cog_band_description(cog: &OpenedCog, band_1based: u16) -> String {
    gdal_band_description(cog, band_1based).map_or_else(|| format!("b{band_1based}"), str::to_owned)
}

/// [`cog_band_description`] for each sampled `bN` name; other names are kept.
pub fn cog_band_descriptions_for_names(cog: &OpenedCog, names: &[String]) -> Vec<String> {
    names
        .iter()
        .map(|name| {
            name.strip_prefix('b')
                .and_then(|n| n.parse().ok())
                .map_or_else(|| name.clone(), |b| cog_band_description(cog, b))
        })
        .collect()
}

/// Descriptions of a stack of each COG's first band: its GDAL description, else its stack place.
pub fn stacked_band_descriptions(cogs: &[std::sync::Arc<OpenedCog>]) -> Vec<String> {
    cogs.iter()
        .enumerate()
        .map(|(i, cog)| {
            gdal_band_description(cog, 1).map_or_else(|| format!("b{}", i + 1), str::to_owned)
        })
        .collect()
}

/// Multi-point sampling result aligned 1:1 with input coordinates.
/// Out-of-bounds or nodata values are represented as `f64::NAN`.
#[derive(Debug, Clone)]
pub struct SampledPointMatrix {
    /// Band identifiers in column order.
    pub band_names: Vec<String>,
    /// Band descriptions in column order.
    pub band_descriptions: Vec<String>,
    /// One row per requested point, one value per band.
    pub rows: Vec<Vec<f64>>,
    /// Raw 64-bit integers in row-major order, empty for floating-point results.
    pub exact_values: Vec<Option<serde_json::Number>>,
    /// Number of source blocks fetched for this batch.
    pub blocks_fetched: usize,
    /// Number of input points inside the sampling grid.
    pub in_bounds_points: usize,
}

impl SampledPointMatrix {
    /// Allocate one all-NaN row per input point.
    pub fn empty(band_names: Vec<String>, band_descriptions: Vec<String>, n_pts: usize) -> Self {
        let nb = band_names.len();
        Self {
            band_names,
            band_descriptions,
            rows: vec![vec![f64::NAN; nb]; n_pts],
            exact_values: Vec::new(),
            blocks_fetched: 0,
            in_bounds_points: 0,
        }
    }

    /// Convert rows to JSON numbers, mapping non-finite samples to null.
    pub fn values_as_json_rows(&self) -> Vec<Vec<serde_json::Value>> {
        let mut exact = self.exact_values.iter();
        self.rows
            .iter()
            .map(|row| {
                row.iter()
                    .map(|&v| {
                        exact
                            .next()
                            .and_then(Option::as_ref)
                            .cloned()
                            .map(serde_json::Value::Number)
                            .unwrap_or_else(|| serde_json::Value::from(v))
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

/// Interpolation kernel for a point sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PointResample {
    /// Use the nearest pixel.
    Nearest,
    /// Interpolate four neighboring samples.
    Bilinear,
    /// Interpolate a four-by-four neighborhood.
    Cubic,
}

impl PointResample {
    /// Canonical lowercase kernel name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Nearest => "nearest",
            Self::Bilinear => "bilinear",
            Self::Cubic => "cubic",
        }
    }

    /// Convert a raster resampling mode to a supported point kernel.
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

/// IFD dimensions and tile grid geometry for [`collect_stencil_tiles`].
#[derive(Clone, Copy)]
pub(crate) struct StencilTileGrid {
    x_topology: cogzilla_raster::AxisTopology,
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

#[inline]
pub(crate) fn nearest_point_cell(coord: f64, dim: i64) -> Option<i64> {
    if !coord.is_finite() {
        return None;
    }
    let snapped = if coord > 0.0 && coord < (dim as f64) - 1e-9 {
        let next = coord.ceil();
        if next - coord < 1e-9 { next } else { coord }
    } else {
        coord
    };
    let idx = snapped.floor() as i64;
    (idx >= 0 && idx < dim).then_some(idx)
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
            let (Some(col), Some(row)) = (
                nearest_point_cell(col_f, ifd_w),
                nearest_point_cell(row_f, ifd_h),
            ) else {
                return false;
            };
            emit(((col / tw) as u32, (row / th) as u32));
            true
        }
        PointResample::Bilinear | PointResample::Cubic => {
            let u = col_f - 0.5;
            let v = row_f - 0.5;
            if u < -0.5 || u > ifd_w as f64 - 0.5 || v < -0.5 || v > ifd_h as f64 - 0.5 {
                return false;
            }
            let kernel = if mode == PointResample::Cubic {
                ResampleMode::Cubic
            } else {
                ResampleMode::Bilinear
            };
            let (lo, hi) = kernel.fetch_margin(1.0, false, 0);
            let indices = |c: f64, dim| {
                let base = c.floor() as i64;
                base.saturating_sub(lo.into()).max(0)..=base.saturating_add(hi.into()).min(dim - 1)
            };
            for y in indices(v, ifd_h) {
                let base = u.floor() as i64;
                for tap in base.saturating_sub(lo.into())..=base.saturating_add(hi.into()) {
                    let x = grid.x_topology.resolve_index(tap);
                    if !(0..ifd_w).contains(&x) {
                        continue;
                    }
                    emit(((x / tw) as u32, (y / th) as u32));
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
    eval_stencil_on_axis(
        col_f,
        row_f,
        (ifd_w, ifd_h),
        cogzilla_raster::AxisTopology::Bounded,
        mode,
        read_px,
    )
}

fn eval_stencil_on_axis(
    col_f: f64,
    row_f: f64,
    (ifd_w, ifd_h): (i64, i64),
    topology: cogzilla_raster::AxisTopology,
    mode: PointResample,
    read_px: impl Fn(i64, i64) -> f64,
) -> f64 {
    let (u, v) = (col_f - 0.5, row_f - 0.5);
    let read = |x, y| {
        let value = read_px(x, y);
        if value.is_finite() { value } else { f64::NAN }
    };
    match mode {
        PointResample::Nearest => {
            let (Some(col), Some(row)) = (
                nearest_point_cell(col_f, ifd_w),
                nearest_point_cell(row_f, ifd_h),
            ) else {
                return f64::NAN;
            };
            read_px(col, row)
        }
        PointResample::Bilinear => {
            cogzilla_kernel::checked_bilinear_on_axis(u, v, (ifd_w, ifd_h), topology, read)
        }
        PointResample::Cubic => {
            cogzilla_kernel::checked_cubic_on_axis(u, v, (ifd_w, ifd_h), topology, read)
        }
    }
}

fn select_cog_bands(
    ifd: &cogzilla_tiff::IfdMeta,
    selected_1based: Option<&[u16]>,
) -> Result<(Vec<usize>, Vec<String>), TilerError> {
    let count = usize::from(ifd.samples_per_pixel);
    if let Some(sel) = selected_1based
        && !sel.is_empty()
    {
        let mut bands = Vec::with_capacity(sel.len());
        let mut names = Vec::with_capacity(sel.len());
        for &b in sel {
            if b == 0 || (b as usize) > count {
                return Err(TilerError::band_out_of_range(usize::from(b), count));
            }
            bands.push((b - 1) as usize);
            names.push(format!("b{b}"));
        }
        return Ok((bands, names));
    }
    Ok(DefaultBands::of(ifd)
        .iter()
        .map(|b| (usize::from(b - 1), format!("b{b}")))
        .unzip())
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

// Chunky and planar storage differ only in how a band is located in the tile map.
fn sample_cog_rows<'a>(
    grid: StencilTileGrid,
    mode: PointResample,
    pixels: Vec<Option<(f64, f64)>>,
    bands: &[usize],
    unscale: impl Fn(usize, f64) -> f64,
    mut exact: Option<&mut Vec<Option<serde_json::Number>>>,
    lookup: impl Fn(u32, u32, usize) -> Option<&'a cogzilla_raster::BandData>,
) -> Vec<Vec<f64>> {
    let (tw, th) = (i64::from(grid.tile_w), i64::from(grid.tile_h));
    let mut rows = Vec::with_capacity(pixels.len());
    for pixel in pixels {
        let Some((col, row)) = pixel else {
            if let Some(out) = exact.as_mut() {
                out.resize(out.len() + bands.len(), None);
            }
            rows.push(vec![f64::NAN; bands.len()]);
            continue;
        };
        let mut values = Vec::with_capacity(bands.len());
        for &b in bands {
            let at = |x: i64, y: i64| {
                let data = lookup((x / tw) as u32, (y / th) as u32, b)?;
                let idx = ((y % th) * tw + x % tw) as usize;
                Some((data, idx))
            };
            // Only raw nearest reads request the original integer.
            // collect_stencil_tiles_with already checked the cell is in bounds.
            let v = if let Some(out) = exact.as_mut() {
                let sample = nearest_point_cell(col, grid.ifd_w)
                    .zip(nearest_point_cell(row, grid.ifd_h))
                    .and_then(|(x, y)| at(x, y));
                out.push(sample.and_then(|(data, i)| {
                    data.get_i64(i)
                        .map(Into::into)
                        .or_else(|| data.get_u64(i).map(Into::into))
                }));
                sample.map_or(f64::NAN, |(data, i)| data.get_f64(i))
            } else {
                eval_stencil_f64(col, row, grid.ifd_w, grid.ifd_h, mode, |x, y| {
                    at(x, y).map_or(f64::NAN, |(data, i)| unscale(b, data.get_f64(i)))
                })
            };
            values.push(v);
        }
        rows.push(values);
    }
    rows
}

/// Options for [`sample_cog_points_at_ifd_with_ortho`].
#[derive(Clone, Copy, Debug)]
pub struct CogPointSampleOptions<'a> {
    /// Zero-based IFD index to sample.
    pub ifd_idx: usize,
    /// One-based band indices, in output order.
    pub selected_bands_1based: Option<&'a [u16]>,
    /// Interpolation method at each point.
    pub resample: ResampleMode,
    /// Apply band scale and offset.
    pub unscale: bool,
    /// Value to treat as missing instead of the source nodata value.
    /// For an integer that cannot round-trip through f64, apply [`OpenedCog::nodata_view`]
    /// with the exact integer before sampling and leave this field as `None`.
    pub nodata_override: Option<f64>,
    /// Maximum number of source blocks per batch.
    pub max_blocks: usize,
    /// Height and DEM settings for RPC orthorectification.
    pub ortho: &'a crate::ortho::OrthoOptions,
}

/// [`sample_cog_points_at_ifd`] with explicit RPC00B height / DEM orthorectification options.
pub async fn sample_cog_points_at_ifd_with_ortho<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cog: &OpenedCog,
    lonlat_pts: &[(f64, f64)],
    opts: &CogPointSampleOptions<'_>,
) -> Result<SampledPointMatrix, TilerError> {
    sample_cog_inner(engine, cog, lonlat_pts, opts, true).await
}

pub(crate) async fn sample_cog_inner<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cog: &OpenedCog,
    lonlat_pts: &[(f64, f64)],
    opts: &CogPointSampleOptions<'_>,
    preserve_integers: bool,
) -> Result<SampledPointMatrix, TilerError> {
    let ifd_idx = opts.ifd_idx;
    let selected_bands_1based = opts.selected_bands_1based;
    let resample = opts.resample;
    let unscale = opts.unscale;
    // Decode against the replacement sentinel before converting integer samples to f64.
    // Normal masked reads still honor internal masks and alpha.
    let view = opts
        .nodata_override
        .and_then(|nd| engine.point_nodata_view(cog, nd));
    let cog = view.as_deref().unwrap_or(cog);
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
    let (data_bands, band_names) = select_cog_bands(ifd, selected_bands_1based)?;
    let band_descriptions = cog_band_descriptions_for_names(cog, &band_names);
    if lonlat_pts.is_empty() {
        return Ok(SampledPointMatrix::empty(band_names, band_descriptions, 0));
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

    let grid = StencilTileGrid {
        x_topology: cogzilla_raster::AxisTopology::Bounded,
        ifd_w,
        ifd_h,
        tile_w: ifd.tile_width,
        tile_h: ifd.tile_height,
    };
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
            resolved
                .model
                .forward_to_ifd_corner(norm_lon, lat, elev, rpc_scale_x, rpc_scale_y)
        } else {
            let (sx, sy) = crs.from_lonlat_deg_raw(norm_lon, lat);
            let sx = lon_domain.wrap(sx);
            ifd.crs_to_pixel_pt(sx, sy)
        };
        if collect_stencil_tiles_with(col_f, row_f, grid, mode, |t| touched_tiles.insert(t)) {
            pixel_coords.push(Some((col_f, row_f)));
        } else {
            pixel_coords.push(None);
        }
    }

    if touched_tiles.is_empty() {
        return Ok(SampledPointMatrix::empty(
            band_names,
            band_descriptions,
            lonlat_pts.len(),
        ));
    }
    let in_bounds_points = pixel_coords.iter().filter(|pc| pc.is_some()).count();

    let mut morton_tiles: Vec<(u32, u32)> = touched_tiles.into_vec();
    if morton_tiles.len() > 1 {
        morton_tiles.sort_unstable_by_key(|&(tx, ty)| (morton2d(tx, ty), ty, tx));
    }

    let maybe_unscale = |b: usize, v: f64| -> f64 {
        if unscale && !v.is_nan() {
            let sc = cog.index.scales_f64.get(b).copied().unwrap_or(1.0);
            let off = cog.index.offsets_f64.get(b).copied().unwrap_or(0.0);
            v * sc + off
        } else {
            v
        }
    };

    let mut exact_values = Vec::new();
    let exact = (preserve_integers
        && !unscale
        && mode == PointResample::Nearest
        && matches!(
            ifd.sample_type,
            crate::SampleType::Int64 | crate::SampleType::Uint64
        ))
    .then_some(&mut exact_values);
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

            let out_rows = sample_cog_rows(
                grid,
                mode,
                pixel_coords,
                &data_bands,
                maybe_unscale,
                exact,
                |tx, ty, b| {
                    tile_map
                        .get(&(tx, ty))
                        .and_then(|t| t.bands.get(b))
                        .map(|band| &band.data)
                },
            );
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
            let tile_map =
                TileLookup::from_pairs(keys.iter().copied().zip(tiles.iter().map(Option::as_ref)));

            let out_rows = sample_cog_rows(
                grid,
                mode,
                pixel_coords,
                &data_bands,
                maybe_unscale,
                exact,
                |tx, ty, b| {
                    tile_map
                        .get(&(tx, ty, b))
                        .and_then(|t| t.bands.first())
                        .map(|band| &band.data)
                },
            );
            (out_rows, blocks_needed)
        }
    };

    Ok(SampledPointMatrix {
        exact_values,
        band_names,
        band_descriptions,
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
    /// Number of columns along the spatial x axis.
    pub ifd_w: i64,
    /// Number of rows along the spatial y axis.
    pub ifd_h: i64,
    /// Width of one decoded chunk, in pixels.
    pub tile_w: u32,
    /// Height of one decoded chunk, in pixels.
    pub tile_h: u32,
}

#[cfg(feature = "zarr")]
impl ZarrPointProjection {
    /// Build a projector using the spatial axes and effective chunk shape.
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

    /// Map normalized longitude and latitude in degrees to fractional pixel coordinates.
    #[inline]
    pub fn project_lonlat(&self, norm_lon: f64, lat: f64) -> Option<(f64, f64)> {
        if !norm_lon.is_finite() || !lat.is_finite() || lat.abs() > 90.0 {
            return None;
        }
        self.geo.lonlat_to_pixel(norm_lon, lat)
    }

    /// Add the chunks needed for a sample to the set, returning whether it is in bounds.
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
                x_topology: self.geo.x_topology(),
                ifd_w: self.ifd_w,
                ifd_h: self.ifd_h,
                tile_w: self.tile_w,
                tile_h: self.tile_h,
            },
            mode,
            tile_set,
        )
    }

    /// Interpolate a point using the supplied pixel reader.
    #[inline]
    pub fn eval_stencil_f64(
        &self,
        col_f: f64,
        row_f: f64,
        mode: PointResample,
        read_px: impl Fn(i64, i64) -> f64,
    ) -> f64 {
        eval_stencil_on_axis(
            col_f,
            row_f,
            (self.ifd_w, self.ifd_h),
            self.geo.x_topology(),
            mode,
            read_px,
        )
    }
}

/// Sample a batch of WGS84 `(lon, lat)` points across one or more `(band_name, band_idx)` slices
/// of a Zarr 2-D/3-D array using sparse Morton-sorted chunks via
/// [`cogzilla_zarr::SparseChunksRequest`].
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
    sample_zarr_points_bands_with_complex_mode(
        store,
        array_prefix,
        meta,
        x_axis,
        y_axis,
        geo,
        bands,
        lonlat_pts,
        resample,
        unscale,
        nodata_override,
        max_blocks,
        None,
    )
    .await
}

/// [`sample_zarr_points_bands`], projecting complex samples by `complex_mode` after
/// interpolating their real and imaginary parts. `None` is amplitude; real arrays ignore it.
#[cfg(feature = "zarr")]
#[allow(clippy::too_many_arguments)]
pub async fn sample_zarr_points_bands_with_complex_mode(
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
    complex_mode: Option<cogzilla_raster::ComplexMode>,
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

    let eff_nodata = crate::zarr::effective_zarr_nodata(meta.dtype, nodata_override);
    let projection = meta
        .dtype
        .is_complex()
        .then(|| complex_mode.unwrap_or(cogzilla_raster::ComplexMode::Amplitude));
    let mut out_rows: Vec<Vec<f64>> = (0..lonlat_pts.len())
        .map(|_| Vec::with_capacity(bands.len()))
        .collect();
    let mut blocks_fetched = 0usize;

    let cancel_probe = crate::work::current_cancel_probe();
    for &(_, band_idx) in bands {
        cancel_probe.check()?;
        let ZarrSparseChunks {
            ifd_w: _,
            ifd_h: _,
            tile_w,
            tile_h,
            scale_offset,
            chunks,
        } = cogzilla_zarr::SparseChunksRequest::new(array_prefix, meta, &morton_chunks)
            .with_band(band_idx)
            .with_concurrency(16)
            .with_caps(caps)
            .with_nodata_override(eff_nodata)
            .with_probe(cancel_probe.clone())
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
            let sample = |part: Option<usize>| {
                proj.eval_stencil_f64(col_f, row_f, mode, |px, py| {
                    let tx = (px / tw) as u32;
                    let ty = (py / th) as u32;
                    let pidx = ((py % th) as usize) * tw_usize + ((px % tw) as usize);
                    chunks
                        .get(&(tx, ty))
                        .and_then(|opt| opt.as_ref())
                        .map(|band| match part {
                            None => read_band_val(band, pidx),
                            Some(part) => {
                                let (re, im) = band.data.get_complex_f64(pidx);
                                let (sc, off) =
                                    scale_offset.filter(|_| unscale).unwrap_or((1.0, 0.0));
                                [re * sc + off, im * sc][part]
                            }
                        })
                        .unwrap_or(f64::NAN)
                })
            };
            let v = match projection {
                Some(cm) => {
                    cogzilla_kernel::project_complex_f64(sample(Some(0)), sample(Some(1)), cm)
                }
                None => sample(None),
            };
            out_rows[pt_i].push(v);
        }
    }

    Ok(SampledPointMatrix {
        exact_values: Vec::new(),
        band_names: band_names.clone(),
        band_descriptions: band_names,
        rows: out_rows,
        blocks_fetched,
        in_bounds_points,
    })
}

#[cfg(test)]
mod tests;

/// Which bands of a dataset a point query reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PointBands {
    /// The data bands, without alpha.
    Data,
    /// Every source band including alpha, so that `bidx` and `bN` index the values directly.
    Source,
}

impl PointBands {
    /// Read every source band when the request names bands itself.
    pub const fn for_request(names_bands: bool) -> Self {
        if names_bands {
            Self::Source
        } else {
            Self::Data
        }
    }

    /// Band selection for [`CogPointSampleOptions::selected_bands_1based`], `None` for the default.
    pub(crate) fn selection(self, cog: &OpenedCog) -> Option<Vec<u16>> {
        match self {
            Self::Data => None,
            Self::Source => Some((1..=cog.index.full_res().samples_per_pixel).collect()),
        }
    }
}

/// Canonical single-COG WGS84 point sample: normalizes longitude, drops a redundant
/// `nodata_override`, samples `bands` of IFD 0 with nearest resampling, and maps an
/// outside-bounds point to [`TilerError::NotFound`].
pub(crate) async fn sample_single_cog_point<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    cog: &OpenedCog,
    (lon, lat): (f64, f64),
    bands: PointBands,
    unscale: bool,
    nodata_override: Option<f64>,
    ortho: &crate::ortho::OrthoOptions,
) -> Result<crate::PointResult, TilerError> {
    let outside =
        || TilerError::OutOfBounds(format!("point ({lon}, {lat}) is outside dataset bounds"));
    let norm_lon = normalize_geographic_lon(lon).ok_or_else(outside)?;
    let sampled = sample_cog_inner(
        ctx,
        cog,
        &[(norm_lon, lat)],
        &CogPointSampleOptions {
            ifd_idx: 0,
            selected_bands_1based: bands.selection(cog).as_deref(),
            resample: ResampleMode::Nearest,
            unscale,
            nodata_override,
            max_blocks: 0,
            ortho,
        },
        true,
    )
    .await?;
    if sampled.in_bounds_points == 0 {
        return Err(outside());
    }
    Ok(crate::PointResult {
        coordinates: [lon, lat],
        values: sampled
            .rows
            .into_iter()
            .flatten()
            .map(|v| v.is_finite().then_some(v))
            .collect(),
        exact_values: sampled.exact_values,
        band_names: sampled.band_names,
    })
}
