//! Zarr zonal statistics, analytical coverage rasterization, and GPU-accelerated
//! weighted polygon statistics (`PreparedZarrZone`, `compute_zarr_mask_stats_bands_with_ctx`).
//!
//! Polygon statistics use [`crate::CoverageModel::ExactAreaFraction`]. Coverage, ground areas,
//! line lengths and the statistics themselves come from the exactcover engine (through
//! `cogzilla-zonal`); this module only maps WGS84 geometry onto the Zarr grid.

use std::collections::BTreeMap;
use std::sync::atomic::Ordering;

use cogzilla_raster::{Affine2D, ComplexMode};
use cogzilla_rt::WorkingMemorySite;
use cogzilla_zarr::{
    ArrangedDims, ArrayMeta, RectilinearAxis, TemporalCubeGpu, ZarrCaps, ZarrError, ZarrGeo,
    ZarrGrid, ZarrStore,
};
use cogzilla_zonal::{
    AreaWeights, COV_EPS, CellAreas, CellAreasView, Coverage, CoveredAreas, GeomKind, GridDesc,
    GroundMapping, HistDtype, PIXEL_SET_EPS, PolygonMask, ProjectedMask, StatsOptions, Window,
    ZonalError, ZonalGeom, ZonalGeomParts, ZonalWeights, ZoneGeometry, covered_areas_from_values,
    ec_grid, lonlat_to_dataset_crs, project_mask_to_grid, ring_lon_shifts, snap_near_int,
    visit_densified_lonlat,
};
use serde_json::Value;

use crate::engine_stats::EngineStats;
use crate::gpu::{GpuBackend, try_gpu_weighted_polygon_bands};
use crate::work::{
    exact_coverage_burn_bytes, exact_cpu_reducer_scratch_bytes, resize_lease_checked,
};
use crate::zarr::ctx::ZarrVarCtx;
use crate::zarr::render::{ZarrBandSelection, configure_band_source};
use crate::zarr::render_encode::{sample_window, zarr_meta_needs_f64};
use crate::zarr::tile::{
    exact_int64_moments, exact_int64_slices, project_complex_at, read_exact_int64_band,
};

#[derive(Debug, Clone, Copy)]
pub struct ZoneChunkPixel {
    pub lx: usize,
    pub ly: usize,
    pub cov: f64,
    pub weight: f64,
    pub area_m2: f64,
    pub length_m: f64,
    pub in_pixel_set: bool,
}

#[derive(Debug)]
pub struct ZoneChunkSlot {
    pub tx: u32,
    pub ty: u32,
    pub pixels: Vec<ZoneChunkPixel>,
    pub all_count: usize,
    pub in_set_count: usize,
}

/// Ground areas of a polygon zone's cells.
#[derive(Debug, Clone)]
pub enum ZarrZoneAreas {
    /// Full-cell areas; a cell's covered area is `coverage * area`.
    Cells(CellAreas),
    /// Covered areas integrated exactly over each cell; `full_cells` is kept when every covered
    /// area equals `coverage * full cell area` (GPU fast path).
    Covered {
        covered: CoveredAreas,
        full_cells: Option<CellAreas>,
    },
}

/// Geometry kind of a prepared Zarr zone with the physical weights it needs.
#[derive(Debug, Clone)]
pub enum ZarrZoneGeom {
    Polygon {
        areas: ZarrZoneAreas,
        /// Polygon area in squared pixels including any part outside the grid.
        total_area_px: Option<f64>,
    },
    Line {
        line_len_m: Vec<f64>,
    },
    Point,
}

impl ZarrZoneGeom {
    #[inline]
    pub fn kind(&self) -> GeomKind {
        match self {
            Self::Polygon { .. } => GeomKind::Polygon,
            Self::Line { .. } => GeomKind::Line,
            Self::Point => GeomKind::Point,
        }
    }

    #[inline]
    pub fn total_poly_area_px(&self) -> Option<f64> {
        match self {
            Self::Polygon { total_area_px, .. } => *total_area_px,
            _ => None,
        }
    }

    /// Engine weights for [`cogzilla_zonal::weighted_stats`].
    pub fn weights(&self) -> ZonalWeights<'_> {
        match self {
            Self::Polygon {
                areas,
                total_area_px,
            } => ZonalWeights::Polygon {
                areas: match areas {
                    ZarrZoneAreas::Cells(cells) => AreaWeights::Cells(cells),
                    ZarrZoneAreas::Covered { covered, .. } => AreaWeights::Covered(covered),
                },
                total_area_px: *total_area_px,
            },
            Self::Line { line_len_m } => ZonalWeights::Line {
                length_m: line_len_m,
            },
            Self::Point => ZonalWeights::Point,
        }
    }

    /// Whether polygon weights are the same for every fully covered cell (area weighting then
    /// reduces to coverage weighting).
    fn constant_area(&self) -> bool {
        matches!(self, Self::Polygon { areas: ZarrZoneAreas::Cells(c), .. } if c.is_constant())
    }

    /// Full-cell areas usable by the GPU reduction (covered area == coverage * cell area).
    fn full_cell_areas(&self) -> Option<&CellAreas> {
        match self {
            Self::Polygon {
                areas: ZarrZoneAreas::Cells(c),
                ..
            } => Some(c),
            Self::Polygon {
                areas: ZarrZoneAreas::Covered { full_cells, .. },
                ..
            } => full_cells.as_ref(),
            _ => None,
        }
    }

    fn covered_area_at(&self, dx: usize, dy: usize, c: f64) -> f64 {
        match self {
            Self::Polygon {
                areas: ZarrZoneAreas::Cells(cells),
                ..
            } => c * cells.at(dx, dy),
            Self::Polygon {
                areas: ZarrZoneAreas::Covered { covered, .. },
                ..
            } => covered.at(dx, dy),
            _ => 0.0,
        }
    }

    fn retained_bytes(&self) -> u64 {
        let cells_bytes = |c: &CellAreas| -> u64 {
            match c.view() {
                CellAreasView::PerRow(rows) => (rows.len() as u64).saturating_mul(8),
                CellAreasView::Lattice { values, .. } => (values.len() as u64).saturating_mul(8),
                _ => 0,
            }
        };
        match self {
            Self::Polygon {
                areas: ZarrZoneAreas::Cells(c),
                ..
            } => cells_bytes(c),
            Self::Polygon {
                areas:
                    ZarrZoneAreas::Covered {
                        covered,
                        full_cells,
                    },
                ..
            } => (covered.as_slice().len() as u64)
                .saturating_mul(8)
                .saturating_add(full_cells.as_ref().map_or(0, cells_bytes)),
            Self::Line { line_len_m } => (line_len_m.len() as u64).saturating_mul(8),
            Self::Point => 0,
        }
    }
}

/// Pre-rasterized exact analytical coverage & physical geometry measures for a Zarr zonal query,
/// shared between single-slice zonal stats and chunk-amortized zonal timeseries (#797).
#[derive(Debug)]
pub struct PreparedZarrZone {
    pub c0: usize,
    pub r0: usize,
    pub win_w: usize,
    pub win_h: usize,
    pub coverage: Coverage,
    pub geom: ZarrZoneGeom,
}

#[inline]
pub(super) fn outside_result(
    empty_if_outside: bool,
) -> Result<Option<PreparedZarrZone>, ZarrError> {
    if empty_if_outside {
        Ok(None)
    } else {
        Err(ZarrError::OutOfBounds {
            detail: "GeoJSON feature does not intersect Zarr dataset bounds".into(),
        })
    }
}

#[inline]
pub(super) fn zonal_err(e: ZonalError) -> ZarrError {
    ZarrError::InvalidSelection {
        detail: e.to_string(),
    }
}

type PixelPath = Vec<(f64, f64)>;
type LonLatPath = Vec<[f64; 2]>;

/// Project the mask's lines (with uniform `360°` copies on geographic 1-D grids) and points into
/// pixel space, reporting every projected vertex to `include_px`.
pub(super) fn project_lines_and_points(
    mask: &PolygonMask,
    geo: &ZarrGeo,
    mut include_px: impl FnMut(f64, f64),
) -> (Vec<PixelPath>, PixelPath) {
    let mut px_lines = Vec::new();
    let mut px_points = Vec::new();
    for line in mask.lines() {
        let line: Vec<(f64, f64)> = line.iter().map(|&[x, y]| (x, y)).collect();
        let shifts = zarr_ring_lon_shifts(&line, geo);
        for &shift in &shifts {
            let densified = densify_ring_lonlat_to_pixel_for_zarr(&line, geo, shift, line.len());
            for &(c, r) in &densified {
                include_px(c, r);
            }
            if !densified.is_empty() {
                px_lines.push(densified);
            }
        }
    }
    for &[lon, lat] in mask.points() {
        if let Some((c, r)) = geo.lonlat_to_pixel(lon, lat) {
            include_px(c, r);
            px_points.push((c, r));
        }
    }

    (px_lines, px_points)
}

/// Cell coordinate `(col, row)` -> WGS84 `(lon, lat)` degrees for any [`ZarrGeo`] grid: the inverse
/// of the mapping that coverage is rasterized in ([`ZarrGeo::crs_to_cell_unwrapped`]).
pub(super) fn zarr_pixel_to_lonlat(geo: &ZarrGeo, px: f64, py: f64) -> (f64, f64) {
    let (sx, sy) = geo.cell_to_crs(px, py);
    if !(sx.is_finite() && sy.is_finite()) {
        return (f64::NAN, f64::NAN);
    }
    geo.crs.model.to_lonlat_deg_raw(sx, sy)
}

/// An identity (pixel == grid coordinate) planar exactcover grid of the dataset's size.
pub(super) fn zarr_pixel_grid(
    ifd_w: usize,
    ifd_h: usize,
) -> Result<cogzilla_zonal::Grid, ZarrError> {
    let identity = Affine2D {
        a: 1.0,
        b: 0.0,
        c: 0.0,
        d: 0.0,
        e: 1.0,
        f: 0.0,
    };
    let (w, h) = zarr_grid_dims(ifd_w, ifd_h)?;
    ec_grid(&identity, w, h, false).map_err(zonal_err)
}

fn zarr_grid_dims(w: usize, h: usize) -> Result<(u32, u32), ZarrError> {
    let dim = |n: usize, detail: &str| {
        u32::try_from(n).map_err(|_| ZarrError::InvalidSelection {
            detail: detail.into(),
        })
    };
    Ok((dim(w, "Zarr grid too wide")?, dim(h, "Zarr grid too tall")?))
}

/// Copy of `mask` in WGS84 degrees with each polygon and line replicated at the uniform `360°`
/// shifts that overlap a geographic 1-D grid's native longitude span, and points wrapped into it.
/// With `first_copy_only`, only the first overlapping copy of each part is kept (for the
/// polygon's total area).
fn replicate_for_lon_span(
    mask: &PolygonMask,
    x_span: (f64, f64),
    first_copy_only: bool,
) -> Result<PolygonMask, ZonalError> {
    let shift_ring = |ring: &[[f64; 2]], shift: f64| -> Vec<[f64; 2]> {
        ring.iter().map(|&[x, y]| [x + shift, y]).collect()
    };
    let shifts_of = |ring: &[[f64; 2]]| -> Vec<f64> {
        let pts: Vec<(f64, f64)> = ring.iter().map(|&[x, y]| (x, y)).collect();
        let mut s = ring_lon_shifts(&pts, x_span);
        if first_copy_only {
            s.truncate(1);
        }
        s
    };
    let mut polygons = Vec::new();
    for poly in mask.polygons() {
        for shift in shifts_of(poly.first().map(Vec::as_slice).unwrap_or(&[])) {
            polygons.push(
                poly.iter()
                    .map(|r| shift_ring(r, shift))
                    .collect::<Vec<_>>(),
            );
        }
    }
    let mut lines = Vec::new();
    for line in mask.lines() {
        for shift in shifts_of(line) {
            lines.push(shift_ring(line, shift));
        }
    }
    let (lo, hi) = if x_span.0 <= x_span.1 {
        x_span
    } else {
        (x_span.1, x_span.0)
    };
    let points: Vec<[f64; 2]> = mask
        .points()
        .iter()
        .map(|&[lon, lat]| {
            let lon = if lon < lo && lon + 360.0 <= hi {
                lon + 360.0
            } else if lon > hi && lon - 360.0 >= lo {
                lon - 360.0
            } else {
                lon
            };
            [lon, lat]
        })
        .collect();
    mask_from_parts(polygons, lines, points)
}

fn mask_from_parts(
    polygons: Vec<Vec<LonLatPath>>,
    lines: Vec<LonLatPath>,
    points: LonLatPath,
) -> Result<PolygonMask, ZonalError> {
    let mut parts = Vec::new();
    if !polygons.is_empty() {
        parts.push(ZoneGeometry::MultiPolygon(polygons));
    }
    if !lines.is_empty() {
        parts.push(ZoneGeometry::MultiLineString(lines));
    }
    if !points.is_empty() {
        parts.push(ZoneGeometry::MultiPoint(points));
    }
    let geom = match parts.len() {
        0 => return Ok(PolygonMask::empty()),
        1 => parts.remove(0),
        _ => ZoneGeometry::GeometryCollection(parts),
    };
    // Shifted longitudes may leave [-360, 360]; the identity transform skips that check.
    Ok(PolygonMask::from_zone_geometry_with(&geom, |x, y| Some((x, y)))?.0)
}

/// Add vertices to `mask` where its edges cross boundaries between cells of different sizes.
///
/// A straight edge bends there in cell coordinates. The engine's adaptive densification can miss
/// such bends when they cancel at the midpoint it probes, so make them vertices. Edges parallel to
/// an axis stay straight. Only applies where each axis maps to longitude or latitude on its own;
/// otherwise, and beyond the engine's vertex limit, the adaptive densification remains.
fn split_at_uneven_edges(geo: &ZarrGeo, mask: PolygonMask) -> Result<PolygonMask, ZonalError> {
    let ZarrGrid::Rectilinear1D(rect) = &geo.grid else {
        return Ok(mask);
    };
    let crs = &geo.crs.model;
    if !super::grid::is_separable_crs_pair(&cogzilla_proj::CrsModel::WGS84, crs) {
        return Ok(mask);
    }
    let ascending = |mut v: Vec<f64>| {
        v.retain(|x| x.is_finite());
        v.sort_by(f64::total_cmp);
        v
    };
    let (mut lons, mut lats) = (rect.x.uneven_edges(), rect.y.uneven_edges());
    if !crs.is_wgs84_degrees() {
        let x0 = rect.x.edge(0);
        let y0 = rect.y.edge(0);
        lons = ascending(
            lons.iter()
                .map(|&x| crs.to_lonlat_deg_raw(x, y0).0)
                .collect(),
        );
        lats = ascending(
            lats.iter()
                .map(|&y| crs.to_lonlat_deg_raw(x0, y).1)
                .collect(),
        );
    }
    if lons.is_empty() && lats.is_empty() {
        return Ok(mask);
    }
    let periodic = rect.x.is_periodic();
    let mut vertices = 0usize;
    let mut split = |path: &[[f64; 2]]| -> Option<LonLatPath> {
        let mut out = Vec::with_capacity(path.len());
        let mut cuts: Vec<f64> = Vec::new();
        for (i, &a) in path.iter().enumerate() {
            out.push(a);
            // Polygon rings and lines both list every vertex; rings repeat the first one.
            let Some(&b) = path.get(i + 1) else { break };
            if a[0] == b[0] || a[1] == b[1] {
                continue;
            }
            cuts.clear();
            for (axis, edges) in [(0, &lons), (1, &lats)] {
                let (lo, hi) = (a[axis].min(b[axis]), a[axis].max(b[axis]));
                let (Some(&first), Some(&last)) = (edges.first(), edges.last()) else {
                    continue;
                };
                let (first_turn, last_turn) = if axis == 0 && periodic {
                    (((lo - last) / 360.0).ceil(), ((hi - first) / 360.0).floor())
                } else {
                    (0.0, 0.0)
                };
                // Every turn between the outer two adds at least one vertex.
                let limit = cogzilla_zonal::MAX_POLYGON_VERTICES;
                if last_turn - first_turn > limit as f64 {
                    return None;
                }
                for turn in first_turn as i64..=last_turn as i64 {
                    let shift = turn as f64 * 360.0;
                    let from = edges.partition_point(|e| e + shift <= lo);
                    let to = edges.partition_point(|e| e + shift < hi).max(from);
                    if vertices + out.len() + cuts.len() + (to - from) > limit {
                        return None;
                    }
                    cuts.extend(
                        edges[from..to]
                            .iter()
                            .map(|e| (e + shift - a[axis]) / (b[axis] - a[axis])),
                    );
                }
            }
            cuts.sort_by(f64::total_cmp);
            out.extend(
                cuts.iter()
                    .map(|t| [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]),
            );
        }
        vertices += out.len();
        Some(out)
    };
    let polygons = mask
        .polygons()
        .iter()
        .map(|poly| poly.iter().map(|ring| split(&closed_ring(ring))).collect())
        .collect::<Option<Vec<Vec<_>>>>();
    let lines = mask.lines().iter().map(|line| split(line)).collect();
    let (Some(polygons), Some(lines)) = (polygons, lines) else {
        return Ok(mask);
    };
    if vertices + mask.points().len() > cogzilla_zonal::MAX_POLYGON_VERTICES {
        return Ok(mask);
    }
    mask_from_parts(polygons, lines, mask.points().to_vec())
}

fn closed_ring(ring: &[[f64; 2]]) -> LonLatPath {
    let mut out = ring.to_vec();
    if out.first() != out.last() {
        out.extend(ring.first());
    }
    out
}

/// Replace the areas of fully covered cells in `parts` with exact ones on a rectilinear grid.
///
/// The engine integrates partly covered cells but takes full ones from [`CellAreas::from_mapping`],
/// which measures an area element at cell centres and may interpolate between cells, assuming that
/// neighbours are alike. Cells here can be many degrees tall or alternate in width. Where each axis
/// maps to longitude or latitude on its own, a cell's area is its column's width times its row's
/// area per degree, whatever parts cover it.
fn use_exact_full_cell_areas(
    geo: &ZarrGeo,
    projected: &ProjectedMask,
    ground: &dyn Fn(f64, f64) -> (f64, f64),
    parts: &mut ZonalGeomParts,
) -> Result<(), ZonalError> {
    /// Tolerance for keeping `full_cells`, like that for equal-area cells in `cogzilla-zonal`.
    const REL_TOL: f64 = 1e-6;
    if parts.kind != GeomKind::Polygon
        || !matches!(geo.grid, ZarrGrid::Rectilinear1D(_))
        || !super::grid::is_separable_crs_pair(&cogzilla_proj::CrsModel::WGS84, &geo.crs.model)
    {
        return Ok(());
    }
    let Some(covered) = &parts.covered else {
        return Ok(());
    };
    let window = parts.coverage.window();
    let coverage = parts.coverage.as_slice();
    let (c0, r0) = (window.col0 as f64, window.row0 as f64);
    // Longitude width through the middle, which stays below half a turn on either side.
    let widths: Vec<f64> = (0..window.width)
        .map(|dx| {
            let lon = |f: f64| ground(c0 + dx as f64 + f, r0).0;
            let half = |a: f64, b: f64| (cogzilla_proj::unwrap_lon_near(b, a) - a).abs();
            half(lon(0.0), lon(0.5)) + half(lon(0.5), lon(1.0))
        })
        .collect();
    let bands: Vec<f64> = (0..window.height)
        .map(|dy| {
            let lat = |f: f64| ground(c0, r0 + dy as f64 + f).1;
            cogzilla_zonal::wgs84::geographic_cell_area_m2([0.0, lat(0.0)], [1.0, lat(1.0)]).abs()
        })
        .collect();
    let mut same_cells = true;
    let mut values = covered.as_ref().to_vec();
    for (i, (value, _)) in values
        .iter_mut()
        .zip(coverage)
        .enumerate()
        .filter(|(_, (_, c))| **c == 1.0)
    {
        let (dx, dy) = (i % window.width, i / window.width);
        *value = widths[dx] * bands[dy];
        same_cells &= parts
            .full_cells
            .as_ref()
            .is_some_and(|cells| (cells.at(dx, dy) - *value).abs() <= REL_TOL * *value);
    }
    if !same_cells {
        parts.full_cells = None;
    }
    parts.covered = Some(covered_areas_from_values(projected, window, values)?);
    Ok(())
}

/// Project `mask` onto the Zarr grid with the exactcover engine and prepare its coverage and
/// weights. Returns `None` when the mask misses the grid.
pub(super) fn prepare_engine_zone(
    geo: &ZarrGeo,
    mask: &PolygonMask,
    ifd_w: usize,
    ifd_h: usize,
    reserve: impl FnOnce(Window) -> Result<(), ZarrError>,
) -> Result<Option<(Window, ZonalGeomParts)>, ZarrError> {
    let crs = &geo.crs.model;
    let is_geo = crs.is_geographic();
    if let ZarrGrid::Regular(aff) = &geo.grid {
        // As in sampling, a last column that repeats the first a turn later counts once.
        let columns = geo
            .x_topology()
            .unique_samples()
            .map_or(ifd_w, |n| n.min(ifd_w));
        let desc = GridDesc {
            width: u32::try_from(columns).unwrap_or(u32::MAX),
            height: u32::try_from(ifd_h).unwrap_or(u32::MAX),
            pixel_to_crs: *aff,
            gcp_poly: None,
        };
        let projected = project_mask_to_grid(mask, crs, &desc, is_geo).map_err(zonal_err)?;
        let Some(window) = projected.window() else {
            return Ok(None);
        };
        reserve(window)?;
        let geom = ZonalGeom::new(
            projected,
            GroundMapping::Crs(crs),
            Coverage::DEFAULT_MAX_CELLS,
        )
        .map_err(zonal_err)?;
        return Ok(Some((window, geom.into_parts())));
    }

    // Rectilinear / curvilinear grids: identity cell grid with a WGS84 -> cell mapping.
    let is_wgs84_geo = crs.is_wgs84_degrees();
    let x_span = geo.native_x_span();
    let to_cell = |lon: f64, lat: f64| -> Option<(f64, f64)> {
        let (sx, sy) = lonlat_to_dataset_crs(crs, is_geo, is_wgs84_geo, 0.0, lon, lat);
        let (c, r) = if x_span.is_some() {
            geo.crs_to_cell_unwrapped(sx, sy)?
        } else {
            geo.crs_to_cell_unwrapped(geo.lon_domain().wrap(sx), sy)?
        };
        Some((snap_near_int(c), snap_near_int(r)))
    };
    // On a global axis a longitude turn is a whole number of cells, however uneven. Spread them
    // evenly over 360° so the engine replicates, folds and unions parts across the seam as it does
    // on a regular geographic grid. A merged duplicate endpoint lies beyond the grid.
    let turn_cells = match &geo.grid {
        ZarrGrid::Rectilinear1D(rect) if x_span.is_some() && rect.x.is_periodic() => {
            Some(rect.x.cell_count())
        }
        _ => None,
    };
    let col_deg = turn_cells.map_or(1.0, |n| 360.0 / n as f64);
    let (projected, total_area_px) = if let Some(n) = turn_cells {
        let grid = Affine2D {
            a: col_deg,
            b: 0.0,
            c: 0.0,
            d: 0.0,
            e: 1.0,
            f: 0.0,
        };
        let (w, h) = zarr_grid_dims(n, ifd_h)?;
        let grid = ec_grid(&grid, w, h, true).map_err(zonal_err)?;
        let split = split_at_uneven_edges(geo, mask.clone()).map_err(zonal_err)?;
        let projected = split.project_with(&grid, |lon, lat| {
            to_cell(lon, lat).map(|(c, r)| (c * col_deg, r))
        });
        (projected, None)
    } else {
        let grid = zarr_pixel_grid(ifd_w, ifd_h)?;
        let project = |mask: PolygonMask| -> Result<_, ZarrError> {
            let split = split_at_uneven_edges(geo, mask).map_err(zonal_err)?;
            Ok(split.project_with(&grid, to_cell))
        };
        match x_span {
            Some(span) => {
                let replicated = replicate_for_lon_span(mask, span, false).map_err(zonal_err)?;
                let projected = project(replicated)?;
                let total = if mask.polygons().is_empty() {
                    None
                } else {
                    let first = replicate_for_lon_span(mask, span, true).map_err(zonal_err)?;
                    Some(project(first)?.area_px())
                };
                (projected, total)
            }
            None => (project(mask.clone())?, None),
        }
    };
    let Some(window) = projected.window() else {
        return Ok(None);
    };
    reserve(window)?;
    let ground = |px: f64, py: f64| zarr_pixel_to_lonlat(geo, px, py);
    let grid_ground = |x: f64, y: f64| ground(x / col_deg, y);
    let geom = ZonalGeom::new(
        projected,
        GroundMapping::Mapped(&grid_ground),
        Coverage::DEFAULT_MAX_CELLS,
    )
    .map_err(zonal_err)?;
    let projected = geom.projected().clone();
    let mut parts = geom.into_parts();
    use_exact_full_cell_areas(geo, &projected, &ground, &mut parts).map_err(zonal_err)?;
    if total_area_px.is_some() {
        parts.total_area_px = total_area_px;
    }
    Ok(Some((window, parts)))
}

impl PreparedZarrZone {
    pub fn prepare(
        var_meta: &ArrayMeta,
        dims: &ArrangedDims,
        geo: &ZarrGeo,
        mask: &PolygonMask,
        empty_if_outside: bool,
    ) -> Result<Option<Self>, ZarrError> {
        Ok(
            Self::prepare_with_working_mem(var_meta, dims, geo, mask, empty_if_outside, None)?
                .map(|(zone, _)| zone),
        )
    }

    /// Like [`Self::prepare`], but reserves checked peak rasterization working memory from
    /// `working_mem` *before* allocating coverage and geometry buffers, shrinking the returned
    /// [`cogzilla_rt::WorkingMemoryLease`] to the retained zone footprint once built.
    pub fn prepare_with_working_mem(
        var_meta: &ArrayMeta,
        dims: &ArrangedDims,
        geo: &ZarrGeo,
        mask: &PolygonMask,
        empty_if_outside: bool,
        working_mem: Option<&std::sync::Arc<cogzilla_rt::WorkingMemoryBudget>>,
    ) -> Result<Option<(Self, cogzilla_rt::WorkingMemoryLease)>, ZarrError> {
        let mut work_lease = cogzilla_rt::WorkingMemoryLease::inert();
        let zone = Self::prepare_into_lease(
            var_meta,
            dims,
            geo,
            mask,
            empty_if_outside,
            working_mem,
            &mut work_lease,
            0,
        )?;
        Ok(zone.map(|z| (z, work_lease)))
    }

    /// Build a zone from the engine's prepared parts over `window`.
    pub(super) fn from_parts(window: Window, parts: ZonalGeomParts) -> Result<Self, ZarrError> {
        let geom = match parts.kind {
            GeomKind::Polygon => ZarrZoneGeom::Polygon {
                areas: match (parts.covered, parts.full_cells) {
                    (Some(covered), full_cells) => ZarrZoneAreas::Covered {
                        covered,
                        full_cells,
                    },
                    (None, Some(cells)) => ZarrZoneAreas::Cells(cells),
                    (None, None) => {
                        return Err(ZarrError::InvalidSelection {
                            detail: "polygon zone without ground areas".into(),
                        });
                    }
                },
                total_area_px: parts.total_area_px,
            },
            GeomKind::Line => ZarrZoneGeom::Line {
                line_len_m: parts.line_len_m.unwrap_or_default(),
            },
            _ => ZarrZoneGeom::Point,
        };
        Ok(Self {
            c0: window.col0,
            r0: window.row0,
            win_w: window.width,
            win_h: window.height,
            coverage: parts.coverage,
            geom,
        })
    }

    /// Like [`Self::prepare_with_working_mem`], but grows a caller-owned request-level `work_lease`
    /// above `base_retained_bytes` so multi-feature requests never self-contend into `Busy` (503)
    /// and cleanly report `TooLarge` (413) when the cumulative footprint exceeds the budget.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_into_lease(
        var_meta: &ArrayMeta,
        dims: &ArrangedDims,
        geo: &ZarrGeo,
        mask: &PolygonMask,
        empty_if_outside: bool,
        working_mem: Option<&std::sync::Arc<cogzilla_rt::WorkingMemoryBudget>>,
        work_lease: &mut cogzilla_rt::WorkingMemoryLease,
        base_retained_bytes: u64,
    ) -> Result<Option<Self>, ZarrError> {
        if mask.is_empty() {
            return Ok(None);
        }
        if !mask.polygons().is_empty()
            && let ZarrGrid::Curvilinear2D(curv) = &geo.grid
        {
            let result = crate::zarr::zonal_curvilinear::prepare_curvilinear_into_lease(
                var_meta,
                dims,
                geo,
                curv,
                mask,
                empty_if_outside,
                working_mem,
                work_lease,
                base_retained_bytes,
            );
            if result.is_err() {
                work_lease.shrink_to(base_retained_bytes);
            }
            return result;
        }
        let ifd_w = var_meta.shape[dims.x_axis] as usize;
        let ifd_h = var_meta.shape[dims.y_axis] as usize;
        if ifd_w == 0 || ifd_h == 0 {
            return outside_result(empty_if_outside);
        }
        let reserve = |w: Window| -> Result<(), ZarrError> {
            if let Some(budget) = working_mem {
                resize_lease_checked(
                    budget,
                    work_lease,
                    WorkingMemorySite::NativeZonal,
                    exact_coverage_burn_bytes(w.width, w.height)
                        .and_then(|b| base_retained_bytes.checked_add(b)),
                )?;
            }
            Ok(())
        };
        let prepared = prepare_engine_zone(geo, mask, ifd_w, ifd_h, reserve);
        let Some((window, parts)) = (match prepared {
            Ok(p) => p,
            Err(e) => {
                work_lease.shrink_to(base_retained_bytes);
                return Err(e);
            }
        }) else {
            return outside_result(empty_if_outside);
        };
        let zone = Self::from_parts(window, parts)?;
        work_lease.shrink_to(base_retained_bytes.saturating_add(zone.retained_bytes()));
        Ok(Some(zone))
    }

    /// Per-cell coverage over the zone window.
    #[inline]
    pub fn cov(&self) -> &[f64] {
        self.coverage.as_slice()
    }

    /// The zone window on the dataset grid.
    #[inline]
    pub fn window(&self) -> Window {
        self.coverage.window()
    }

    /// Retained heap bytes held by the coverage and any geometry area/length buffer.
    #[inline]
    pub fn retained_bytes(&self) -> u64 {
        let cov_bytes = (self.cov().len() as u64).saturating_mul(8);
        cov_bytes.saturating_add(self.geom.retained_bytes())
    }

    /// Estimated CPU weighted-stats scratch bytes (`values + weights` plus radix-sort ping-pong
    /// buffer sized to covered pixels `cov > COV_EPS`: `2 * 24 = 48` bytes/covered pixel when
    /// area/length weighting allocates `(key, cov, weight)` triples, or `2 * 16 = 32` bytes/covered
    /// pixel otherwise).
    pub(crate) fn cpu_stats_scratch_bytes(&self, area_weighted: bool) -> Option<u64> {
        let covered = self.cov().iter().filter(|&&c| c > COV_EPS).count();
        let weighted = area_weighted
            && match &self.geom {
                ZarrZoneGeom::Polygon { .. } => !self.geom.constant_area(),
                ZarrZoneGeom::Line { .. } => true,
                ZarrZoneGeom::Point => false,
            };
        exact_cpu_reducer_scratch_bytes(covered, weighted)
    }

    #[inline]
    pub fn geom_kind(&self) -> GeomKind {
        self.geom.kind()
    }

    #[inline]
    pub fn total_poly_area_px(&self) -> Option<f64> {
        self.geom.total_poly_area_px()
    }

    /// Exact weighted zonal statistics JSON of `pixels` (row-major over [`Self::window`]).
    pub fn stats_json<T: cogzilla_zonal::Sample>(
        &self,
        pixels: &[T],
        area_weighted: bool,
        description: &str,
        opts: &StatsOptions,
    ) -> Result<Value, ZarrError> {
        let mut opts = opts.clone();
        opts.area_weighted = area_weighted;
        let core = opts.zonal_core();
        let stats =
            cogzilla_zonal::weighted_stats(pixels, &self.coverage, self.geom.weights(), &core)
                .map_err(zonal_err)?;
        Ok(cogzilla_zonal::BandStats::from_engine(
            stats,
            description,
            cogzilla_zonal::StatsFlavor::Zonal,
            &core,
            opts.hist_dtype,
        )
        .to_json())
    }

    /// [`Self::stats_json`] of an exact 64-bit integer band over [`Self::window`].
    pub(super) fn exact_int64_stats_json(
        &self,
        data: &cogzilla_codec::BandData,
        area_weighted: bool,
        description: &str,
        opts: &StatsOptions,
    ) -> Result<Value, ZarrError> {
        let mut opts = opts.clone();
        opts.area_weighted = area_weighted;
        if opts.hist_dtype.is_none() {
            opts.hist_dtype = Some(HistDtype::Float64);
        }
        let core = opts.zonal_core();
        let stats = cogzilla_zonal::weighted_stats_typed(
            &cogzilla_zonal::band_data(data),
            &self.coverage,
            self.geom.weights(),
            &core,
        )
        .map_err(zonal_err)?;
        let mut out = cogzilla_zonal::BandStats::from_engine(
            stats,
            description,
            cogzilla_zonal::StatsFlavor::Zonal,
            &core,
            opts.hist_dtype,
        )
        .to_json();
        let (cov, width) = (self.cov(), self.win_w);
        exact_int64_moments(&mut out, data, &|i| {
            let c = cov[i];
            let weight = match &self.geom {
                ZarrZoneGeom::Polygon { .. } if area_weighted => {
                    self.geom.covered_area_at(i % width, i / width, c)
                }
                ZarrZoneGeom::Line { line_len_m } if area_weighted => line_len_m[i],
                _ => c,
            };
            (c, weight)
        });
        Ok(out)
    }

    /// Group covered pixels (`cov > COV_EPS`) by `(tx, ty)` spatial chunk, pruning all
    /// zero-coverage spatial chunks before issuing any chunk fetches.
    pub fn active_chunk_slots(
        &self,
        tile_w: usize,
        tile_h: usize,
        area_weighted: bool,
    ) -> Vec<ZoneChunkSlot> {
        let use_area_w = matches!(self.geom, ZarrZoneGeom::Polygon { .. })
            && area_weighted
            && !self.geom.constant_area();
        let cov = self.cov();
        let mut by_chunk: BTreeMap<(u32, u32), Vec<ZoneChunkPixel>> = BTreeMap::new();
        for dy in 0..self.win_h {
            let gy = self.r0 + dy;
            let ty = (gy / tile_h) as u32;
            let ly = gy % tile_h;
            let row_off = dy * self.win_w;
            for dx in 0..self.win_w {
                let idx = row_off + dx;
                let c = cov[idx];
                if c <= COV_EPS {
                    continue;
                }
                let gx = self.c0 + dx;
                let tx = (gx / tile_w) as u32;
                let lx = gx % tile_w;
                let (area_m2, length_m, weight) = match &self.geom {
                    ZarrZoneGeom::Polygon { .. } => {
                        let a = self.geom.covered_area_at(dx, dy, c);
                        (a, 0.0, if use_area_w { a } else { c })
                    }
                    ZarrZoneGeom::Line { line_len_m } => {
                        let lm = line_len_m[idx];
                        (0.0, lm, if area_weighted { lm } else { c })
                    }
                    ZarrZoneGeom::Point => (0.0, 0.0, c),
                };
                let in_pixel_set = c > PIXEL_SET_EPS;
                by_chunk.entry((ty, tx)).or_default().push(ZoneChunkPixel {
                    lx,
                    ly,
                    cov: c,
                    weight,
                    area_m2,
                    length_m,
                    in_pixel_set,
                });
            }
        }
        by_chunk
            .into_iter()
            .map(|((ty, tx), pixels)| {
                let all_count = pixels.len();
                let in_set_count = pixels.iter().filter(|p| p.in_pixel_set).count();
                ZoneChunkSlot {
                    tx,
                    ty,
                    pixels,
                    all_count,
                    in_set_count,
                }
            })
            .collect()
    }
}

pub(crate) struct ZarrMaskStatsRequest<'a> {
    pub gpu_backend: Option<&'a GpuBackend>,
    pub stats: Option<&'a EngineStats>,
    pub geo: &'a ZarrGeo,
    pub mask: &'a PolygonMask,
    pub area_weighted: bool,
    pub unscale: bool,
    pub nodata: Option<f64>,
    pub opts: &'a StatsOptions,
    pub empty_if_outside: bool,
    pub temporal_gpu: Option<&'a dyn TemporalCubeGpu>,
}

fn empty_mask_stats(
    var_name: &str,
    opts: &StatsOptions,
    bands: &[(String, ZarrBandSelection)],
    compiled_exprs: Option<&[(String, crate::ExprProgram)]>,
) -> Value {
    if let Some(exprs) = compiled_exprs {
        let mut out = serde_json::Map::with_capacity(exprs.len());
        for (i, (name, _)) in exprs.iter().enumerate() {
            let empty = crate::zonal_native::empty_single_band_stats_json(name, opts);
            if let Some(v) = empty.get("b1") {
                out.insert(format!("b{}", i + 1), v.clone());
            }
        }
        return Value::Object(out);
    }
    let mut out = serde_json::Map::with_capacity(bands.len());
    let empty = crate::zonal_native::empty_single_band_stats_json(var_name, opts);
    if let Some(v) = empty.get("b1") {
        for (label, _) in bands {
            out.insert(label.clone(), v.clone());
        }
    }
    Value::Object(out)
}

fn mask_native_bbox(geo: &ZarrGeo, mask: &PolygonMask) -> [f64; 4] {
    mask.bbox_in_crs(&geo.crs.model).unwrap_or(geo.bounds)
}

/// Size in cells of the native window under `mask`, with no output limit.
///
/// The cells of an uneven axis follow no average resolution, so on rectilinear grids this counts
/// those that the mask's bounding box touches.
fn mask_native_window(geo: &ZarrGeo, mask: &PolygonMask) -> (u32, u32) {
    let bbox = mask_native_bbox(geo, mask);
    let average = || crate::plan::dims::native_window_size(bbox, geo.bounds, geo.width, geo.height);
    let ZarrGrid::Rectilinear1D(rect) = &geo.grid else {
        return average();
    };
    let cells = |axis: &RectilinearAxis, lo: f64, hi: f64| {
        let (a, b) = (axis.coord_to_cell(lo), axis.coord_to_cell(hi));
        (
            snap_near_int(a.min(b)).floor(),
            snap_near_int(a.max(b)).ceil(),
        )
    };
    let [west, south, east, north] = bbox;
    let (x, y) = (&rect.x, &rect.y);
    let columns = if x.is_periodic() {
        let (lo, hi) = cells(x, west, east);
        hi - lo
    } else {
        // A regional axis may be written in another longitude convention than the mask.
        let turns: &[f64] = if geo.native_x_span().is_some() {
            &[-360.0, 0.0, 360.0]
        } else {
            &[0.0]
        };
        let (lo, hi) = turns
            .iter()
            .map(|turn| (west + turn, east + turn))
            .filter(|&(w, e)| w < x.max_val && e > x.min_val)
            .map(|(w, e)| cells(x, w.max(x.min_val), e.min(x.max_val)))
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), (a, b)| {
                (lo.min(a), hi.max(b))
            });
        hi - lo
    };
    let (top, bottom) = cells(y, south.max(y.min_val), north.min(y.max_val));
    (
        columns.clamp(1.0, x.cell_count() as f64) as u32,
        (bottom - top).clamp(1.0, y.cell_count() as f64) as u32,
    )
}

/// Apply the polygon preview cap only when the native window needs downsampling.
/// Leaving dimensions unset preserves native coverage for small windows.
pub fn apply_mask_max_size(
    geo: &ZarrGeo,
    mask: &PolygonMask,
    opts: &mut StatsOptions,
    max_size: Option<u32>,
) {
    let Some(cap) = max_size else {
        return;
    };
    if cap == 0 || opts.width.is_some() || opts.height.is_some() || mask.is_empty() {
        return;
    }
    let cap = cap.min(4096);
    let (w, h) = mask_native_window(geo, mask);
    if w.max(h) <= cap {
        return;
    }
    let (width, height) =
        if let Some(dst) = opts.dst_crs.as_ref().filter(|dst| **dst != geo.crs.model) {
            let Some(bbox) = mask.densified_bbox_in_crs(dst) else {
                return;
            };
            crate::plan::dims::aspect_preserving_dims(bbox, cap)
        } else {
            crate::plan::dims::max_size_dims(w, h, cap)
        };
    opts.width = Some(width);
    opts.height = Some(height);
}

/// Exact statistics of a 64-bit integer band sampled over the whole `bbox` grid in `crs`.
fn exact_int64_grid_stats(
    data: &cogzilla_codec::BandData,
    (bbox, crs): ([f64; 4], &cogzilla_proj::CrsModel),
    (w, h): (usize, usize),
    mask: &PolygonMask,
    name: &str,
    opts: &StatsOptions,
) -> Result<Value, ZarrError> {
    let (width, height) = zarr_grid_dims(w, h)?;
    let desc = GridDesc {
        width,
        height,
        pixel_to_crs: Affine2D {
            a: (bbox[2] - bbox[0]) / w as f64,
            b: 0.0,
            c: bbox[0],
            d: 0.0,
            e: (bbox[1] - bbox[3]) / h as f64,
            f: bbox[3],
        },
        gcp_poly: None,
    };
    let projected =
        project_mask_to_grid(mask, crs, &desc, crs.is_geographic()).map_err(zonal_err)?;
    let Some(window) = projected.window() else {
        return Ok(crate::zonal_native::empty_single_band_stats_json(name, opts)["b1"].clone());
    };
    let geom = ZonalGeom::new(
        projected,
        GroundMapping::Crs(crs),
        Coverage::DEFAULT_MAX_CELLS,
    )
    .map_err(zonal_err)?;
    let zone = PreparedZarrZone::from_parts(window, geom.into_parts())?;
    let cells = || {
        (zone.r0..zone.r0 + zone.win_h)
            .flat_map(|r| (zone.c0..zone.c0 + zone.win_w).map(move |c| r * w + c))
    };
    let valid = |valid: &Option<Box<[u8]>>| {
        valid
            .as_ref()
            .map(|m| cells().map(|i| m[i]).collect::<Box<[u8]>>())
    };
    let data = match data {
        cogzilla_codec::BandData::I64 {
            data, valid: bits, ..
        } => cogzilla_codec::BandData::I64 {
            data: cells().map(|i| data[i]).collect(),
            nodata: None,
            valid: valid(bits),
        },
        cogzilla_codec::BandData::U64 {
            data, valid: bits, ..
        } => cogzilla_codec::BandData::U64 {
            data: cells().map(|i| data[i]).collect(),
            nodata: None,
            valid: valid(bits),
        },
        _ => unreachable!("exact 64-bit integer band"),
    };
    zone.exact_int64_stats_json(&data, opts.area_weighted, name, opts)
}

/// Explicit grids must sample the array at destination pixel centers before
/// evaluating expressions and coverage. Native windows cannot represent that grid.
async fn sampled_mask_stats<Z: ZarrStore>(
    ctx: ZarrVarCtx<'_, Z>,
    req: &ZarrMaskStatsRequest<'_>,
    caps: &ZarrCaps,
    bands: &[(String, ZarrBandSelection)],
    expressions: Option<&[(String, crate::ExprProgram)]>,
    complex_mode: Option<ComplexMode>,
    nodata: Option<cogzilla_raster::ScalarValue>,
) -> Result<Value, ZarrError> {
    use super::grid_coords::{ZarrRectCoordsParams, build_zarr_rect_coords};
    use cogzilla_zonal::compute_exact_grid_polygon_stats_in_crs;
    let geo = req.geo;
    let mask = req.mask;
    let opts = &StatsOptions {
        area_weighted: req.area_weighted,
        ..req.opts.clone()
    };
    let wgs = cogzilla_proj::CrsModel::WGS84;
    let dst = opts.dst_crs.as_ref().unwrap_or(&wgs);
    let mut bbox = mask
        .densified_bbox_in_crs(dst)
        .ok_or_else(|| ZarrError::InvalidSelection {
            detail: "cannot project statistics geometry".into(),
        })?;
    let (nw, nh) = mask_native_window(geo, mask);
    let (nw, nh) = crate::plan::dims::max_size_dims(nw, nh, 4096);

    for axis in 0..2 {
        if bbox[axis] == bbox[axis + 2] {
            let half = if dst.is_geographic() { 1e-5 } else { 1.0 };
            bbox[axis] -= half;
            bbox[axis + 2] += half;
        }
    }
    // Preserve native long-side resolution, using destination units for the aspect ratio.
    let (out_w, out_h) = if opts.dst_crs.is_some() && *dst != geo.crs.model {
        let dx = bbox[2] - bbox[0];
        let dy = bbox[3] - bbox[1];
        let scale = f64::from(nw.max(nh)) / dx.max(dy);
        crate::plan::dims::resolve_query_dims_f64(dx * scale, dy * scale, opts.width, opts.height)
    } else {
        crate::plan::dims::resolve_query_dims(nw, nh, opts.width, opts.height)
    };
    let (w, h) = (out_w as usize, out_h as usize);
    let var = ctx.sel_var;
    let projection = var
        .meta
        .dtype
        .is_complex()
        .then(|| complex_mode.unwrap_or(ComplexMode::Amplitude));
    // Complex expressions stay in `f64`, in twice the bytes per plane.
    let wide = projection.is_some()
        || (expressions.is_none() && zarr_meta_needs_f64(var.meta, req.unscale));
    // Reserve coordinate pairs, live sample planes and coverage/reducer scratch.
    let planes = expressions.map_or(if wide { 2 } else { 1 }, |_| {
        (bands.len() + 1) * if wide { 2 } else { 1 }
    });
    let _lease = crate::work::acquire_lease_checked(
        &ctx.caches.working_mem,
        WorkingMemorySite::StatisticsPolygonPlanes,
        crate::work::exact_grid_stats_bytes(w, h, planes + 4, opts.area_weighted),
    )?;
    let Some(grid) = build_zarr_rect_coords(&ZarrRectCoordsParams {
        dst_crs: dst,
        dst_bounds: bbox,
        geo,
        out_w,
        out_h,
        halo: 0,
        poly_mask: None,
        resample: opts.resample,
    })?
    else {
        if req.empty_if_outside {
            return Ok(empty_mask_stats(&var.name, opts, bands, expressions));
        }
        return Err(ZarrError::OutOfBounds {
            detail: "GeoJSON feature does not intersect Zarr dataset bounds".into(),
        });
    };
    let mut out = serde_json::Map::new();
    let mut inputs = Vec::new();
    let mut wide_inputs = Vec::new();
    for (label, selection) in bands {
        if expressions.is_none()
            && opts.resample == cogzilla_kernel::ResampleMode::Nearest
            && let Some(pinned) = exact_int64_slices(var.meta, req.unscale, selection)
        {
            let data = read_exact_int64_band(
                ctx,
                pinned,
                &grid.coords,
                (grid.wx0, grid.wy0, grid.wx1, grid.wy1),
                (grid.grid_w, grid.grid_h),
                caps,
                nodata,
            )
            .await?;
            let stat = exact_int64_grid_stats(&data, (bbox, dst), (w, h), mask, &var.name, opts)?;
            out.insert(label.clone(), stat);
            continue;
        }
        let projection = projection.filter(|_| !selection.is_temporal());
        let blocks = ctx
            .read_grid_scalar(
                selection,
                &grid,
                caps,
                nodata,
                req.unscale,
                if wide { None } else { req.temporal_gpu },
            )
            .await?;
        let refs = blocks.block_refs();
        let source = blocks.source(&refs);
        let stats = if wide {
            let pixels = grid.sample_plane_cpu_f64_typed(&source, opts.resample, false, projection);
            if expressions.is_some() {
                wide_inputs.push(pixels);
                continue;
            }
            compute_exact_grid_polygon_stats_in_crs(
                &[(label, &var.name, &pixels)],
                bbox,
                dst,
                w,
                h,
                mask,
                opts,
            )
        } else {
            let pixels = grid.sample_plane_cpu(&source, opts.resample, None);
            if expressions.is_some() {
                inputs.push(pixels);
                continue;
            }
            compute_exact_grid_polygon_stats_in_crs(
                &[(label, &var.name, &pixels)],
                bbox,
                dst,
                w,
                h,
                mask,
                opts,
            )
        }
        .map_err(zonal_err)?;
        out.insert(label.clone(), stats[label].clone());
    }
    if let Some(exprs) = expressions {
        for (i, (name, prog)) in exprs.iter().enumerate() {
            let stats = if wide {
                let pixels = super::ops::eval_zarr_expr_plane_f64(prog, &wide_inputs, w * h);
                let mut f64_opts = opts.clone();
                f64_opts.hist_dtype = Some(HistDtype::Float64);
                compute_exact_grid_polygon_stats_in_crs(
                    &[("b1", name, &pixels)],
                    bbox,
                    dst,
                    w,
                    h,
                    mask,
                    &f64_opts,
                )
            } else {
                let pixels = super::ops::eval_zarr_expr_plane(prog, &inputs, w * h);
                compute_exact_grid_polygon_stats_in_crs(
                    &[("b1", name, &pixels)],
                    bbox,
                    dst,
                    w,
                    h,
                    mask,
                    opts,
                )
            }
            .map_err(zonal_err)?;
            out.insert(format!("b{}", i + 1), stats["b1"].clone());
        }
    }
    Ok(Value::Object(out))
}

pub(crate) async fn compute_zarr_mask_stats_bands_with_ctx<Z: ZarrStore>(
    ctx: ZarrVarCtx<'_, Z>,
    req: &ZarrMaskStatsRequest<'_>,
    caps: &ZarrCaps,
    bands: &[(String, ZarrBandSelection)],
    expression: Option<&str>,
) -> Result<Value, ZarrError> {
    let nodata = req.nodata.map(cogzilla_raster::ScalarValue::F64);
    compute_zarr_mask_stats_bands_projected(ctx, req, caps, bands, expression, None, nodata).await
}

/// [`compute_zarr_mask_stats_bands_with_ctx`], projecting complex samples in `f64` by
/// `complex_mode` before expressions and statistics.
pub(crate) async fn compute_zarr_mask_stats_bands_projected<Z: ZarrStore>(
    ctx: ZarrVarCtx<'_, Z>,
    req: &ZarrMaskStatsRequest<'_>,
    caps: &ZarrCaps,
    bands: &[(String, ZarrBandSelection)],
    expression: Option<&str>,
    complex_mode: Option<ComplexMode>,
    nodata: Option<cogzilla_raster::ScalarValue>,
) -> Result<Value, ZarrError> {
    let sel_var = ctx.sel_var;
    let caches = ctx.caches;
    let ZarrMaskStatsRequest {
        gpu_backend,
        stats: _,
        geo,
        mask,
        area_weighted,
        unscale,
        nodata: _,
        opts,
        empty_if_outside,
        temporal_gpu,
    } = *req;
    let compiled_exprs = match expression {
        Some(raw) => Some(crate::zarr::ops::compile_zarr_pointwise_expressions(
            raw,
            bands.len(),
        )?),
        None => None,
    };
    if !mask.is_empty() && (opts.dst_crs.is_some() || opts.width.is_some() || opts.height.is_some())
    {
        let exprs = compiled_exprs.as_deref();
        return sampled_mask_stats(ctx, req, caps, bands, exprs, complex_mode, nodata).await;
    }
    let var_name = sel_var.name.as_str();
    let var_meta = sel_var.meta;
    let Some((zone, mut zone_lease)) = PreparedZarrZone::prepare_with_working_mem(
        var_meta,
        &sel_var.dims,
        geo,
        mask,
        empty_if_outside,
        Some(&caches.working_mem),
    )?
    else {
        return Ok(empty_mask_stats(
            var_name,
            opts,
            bands,
            compiled_exprs.as_deref(),
        ));
    };

    let win_len = zone.win_w * zone.win_h;
    let win_rect = (
        zone.c0 as u32,
        zone.r0 as u32,
        (zone.c0 + zone.win_w) as u32,
        (zone.r0 + zone.win_h) as u32,
    );

    let projection = var_meta
        .dtype
        .is_complex()
        .then(|| complex_mode.unwrap_or(ComplexMode::Amplitude));
    let is_wide_f64 = projection.is_some()
        || (compiled_exprs.is_none() && zarr_meta_needs_f64(var_meta, unscale));
    let live_planes = if compiled_exprs.is_some() {
        bands.len().saturating_add(1)
    } else {
        1
    };
    let base_bytes = cogzilla_rt::checked_working_bytes(&[
        win_len,
        live_planes,
        if is_wide_f64 { 8 } else { 4 },
    ])
    .and_then(|b| zone.retained_bytes().checked_add(b));
    let with_cpu_bytes =
        base_bytes.and_then(|b| b.checked_add(zone.cpu_stats_scratch_bytes(area_weighted)?));
    let runs_cpu_upfront =
        is_wide_f64 || gpu_backend.is_none() || !matches!(zone.geom, ZarrZoneGeom::Polygon { .. });
    resize_lease_checked(
        &caches.working_mem,
        &mut zone_lease,
        WorkingMemorySite::NativeZonal,
        if runs_cpu_upfront {
            with_cpu_bytes
        } else {
            base_bytes
        },
    )?;

    let (win_origin, win_size) = ((zone.c0, zone.r0), (zone.win_w, zone.win_h));
    if let Some(exprs) = compiled_exprs {
        let mut band_planes: Vec<Vec<f32>> = Vec::with_capacity(bands.len());
        let mut wide_planes = Vec::new();
        for (_, selection) in bands {
            let wb = ctx
                .read_window_scalar(
                    selection,
                    win_rect,
                    16,
                    caps,
                    nodata,
                    unscale,
                    if is_wide_f64 { None } else { temporal_gpu },
                )
                .await?;
            let refs = wb.block_refs();
            let src = configure_band_source(
                &wb,
                &refs,
                var_meta.dtype,
                unscale,
                nodata.map(cogzilla_raster::ScalarValue::as_f64),
                selection,
            );
            if is_wide_f64 {
                let projection = projection.filter(|_| !selection.is_temporal());
                wide_planes.push(sample_window(
                    win_origin,
                    win_size,
                    |c, r| match projection {
                        Some(cm) => project_complex_at(&src, c, r, cm),
                        None => src.sample_f64_checked(c, r),
                    },
                ));
            } else {
                band_planes.push(sample_window(win_origin, win_size, |c, r| {
                    src.sample_checked(c, r)
                }));
            }
        }
        let mut expr_opts = opts.clone();
        expr_opts.hist_dtype = Some(if is_wide_f64 {
            HistDtype::Float64
        } else {
            HistDtype::Float32
        });
        let mut out = serde_json::Map::with_capacity(exprs.len());
        for (i, (expr_name, prog)) in exprs.iter().enumerate() {
            if is_wide_f64 {
                let pixels =
                    crate::zarr::ops::eval_zarr_expr_plane_f64(prog, &wide_planes, win_len);
                let stat = zone.stats_json(&pixels, area_weighted, expr_name, &expr_opts)?;
                out.insert(format!("b{}", i + 1), stat);
                continue;
            }
            let eval_pixels = crate::zarr::ops::eval_zarr_expr_plane(prog, &band_planes, win_len);
            let stat = compute_zonal_f32_band_stat(
                &zone,
                &eval_pixels,
                expr_name,
                &expr_opts,
                expr_opts.hist_dtype,
                req,
                &caches.working_mem,
                &mut zone_lease,
                with_cpu_bytes,
            )?;
            out.insert(format!("b{}", i + 1), stat);
        }
        return Ok(Value::Object(out));
    }

    let mut out = serde_json::Map::with_capacity(bands.len());
    for (label, selection) in bands {
        if let Some(pinned) = exact_int64_slices(var_meta, unscale, selection) {
            let (c0, r0) = win_origin;
            let (win_w, win_h) = win_size;
            let axis = |start: usize, len: usize| {
                (start..start + len)
                    .map(|i| super::grid::compact_center(i as f64 + 0.5))
                    .collect()
            };
            let coords = super::ZarrRectCoords::Separable {
                u_cols: axis(c0, win_w),
                v_rows: axis(r0, win_h),
            };
            let data =
                read_exact_int64_band(ctx, pinned, &coords, win_rect, win_size, caps, nodata)
                    .await?;
            let stat = zone.exact_int64_stats_json(&data, area_weighted, var_name, opts)?;
            out.insert(label.clone(), stat);
            continue;
        }
        let projection = projection.filter(|_| !selection.is_temporal());
        let wb = ctx
            .read_window_scalar(
                selection,
                win_rect,
                16,
                caps,
                nodata,
                unscale,
                if is_wide_f64 { None } else { temporal_gpu },
            )
            .await?;

        let refs = wb.block_refs();
        let src = configure_band_source(
            &wb,
            &refs,
            var_meta.dtype,
            unscale,
            nodata.map(cogzilla_raster::ScalarValue::as_f64),
            selection,
        );

        let band_stat = if is_wide_f64 {
            let pixels = sample_window(win_origin, win_size, |c, r| match projection {
                Some(cm) => project_complex_at(&src, c, r, cm),
                None => src.sample_f64_checked(c, r),
            });
            let mut f64_opts = opts.clone();
            if f64_opts.hist_dtype.is_none() {
                f64_opts.hist_dtype = Some(HistDtype::Float64);
            }
            zone.stats_json(&pixels, area_weighted, var_name, &f64_opts)?
        } else {
            let pixels = sample_window(win_origin, win_size, |c, r| src.sample_checked(c, r));
            let gpu_hist_dtype = opts.hist_dtype.or_else(|| {
                Some(if selection.is_temporal() {
                    HistDtype::Float64
                } else {
                    cogzilla_zonal::hist_dtype_for(
                        var_meta.dtype,
                        unscale && src.scale_offset().is_some(),
                    )
                })
            });
            compute_zonal_f32_band_stat(
                &zone,
                &pixels,
                var_name,
                opts,
                gpu_hist_dtype,
                req,
                &caches.working_mem,
                &mut zone_lease,
                with_cpu_bytes,
            )?
        };
        out.insert(label.clone(), band_stat);
    }
    Ok(Value::Object(out))
}

#[allow(clippy::too_many_arguments)]
fn compute_zonal_f32_band_stat(
    zone: &PreparedZarrZone,
    pixels: &[f32],
    band_name: &str,
    cpu_opts: &StatsOptions,
    gpu_hist_dtype: Option<HistDtype>,
    req: &ZarrMaskStatsRequest<'_>,
    working_mem: &std::sync::Arc<cogzilla_rt::WorkingMemoryBudget>,
    zone_lease: &mut cogzilla_rt::WorkingMemoryLease,
    with_cpu_bytes: Option<u64>,
) -> Result<Value, ZarrError> {
    if let ZarrZoneGeom::Polygon { total_area_px, .. } = &zone.geom
        && let Some(gpu) = req.gpu_backend
    {
        if let Some(area_model) = zone.geom.full_cell_areas() {
            let mut opts_eff = cpu_opts.clone();
            opts_eff.area_weighted = req.area_weighted;
            opts_eff.hist_dtype = gpu_hist_dtype;
            if let Some(mut vals) = try_gpu_weighted_polygon_bands(
                gpu,
                &[(band_name, pixels)],
                zone.cov(),
                zone.win_w,
                zone.win_h,
                area_model,
                *total_area_px,
                &opts_eff,
            ) && vals.len() == 1
            {
                if let Some(st) = req.stats {
                    st.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                }
                return Ok(vals.remove(0));
            }
        }
        resize_lease_checked(
            working_mem,
            zone_lease,
            WorkingMemorySite::NativeZonal,
            with_cpu_bytes,
        )?;
    }
    zone.stats_json(pixels, req.area_weighted, band_name, cpu_opts)
}

#[inline]
pub(super) fn unwrap_quad_longitudes(pts: &mut [(f64, f64); 4]) {
    let ref_lon = pts[0].0;
    for pt in &mut pts[1..] {
        pt.0 = cogzilla_proj::unwrap_lon_near(pt.0, ref_lon);
    }
}

/// Compute uniform `360°` longitude shifts (`0.0`, `+360.0`, `-360.0`) for a ring against a
/// [`ZarrGeo`] grid without tearing rings that cross `0°` or `±180°`.
pub fn zarr_ring_lon_shifts(ring: &[(f64, f64)], geo: &ZarrGeo) -> Vec<f64> {
    let Some(x_span) = geo.native_x_span() else {
        return vec![0.0];
    };
    ring_lon_shifts(ring, x_span)
}

/// Densify and project a WGS84 `(lon, lat)` ring into native cell coordinates for any
/// [`ZarrGeo`] grid (`Regular`, `Rectilinear1D`, or `Curvilinear2D`). Vertices that do not map
/// become `(NaN, NaN)`; near-integer coordinates snap onto the grid line.
pub fn densify_ring_lonlat_to_pixel_for_zarr(
    ring: &[(f64, f64)],
    geo: &ZarrGeo,
    lon_shift_deg: f64,
    total_vertices_hint: usize,
) -> Vec<(f64, f64)> {
    let crs = &geo.crs.model;
    let is_geo_dataset = crs.is_geographic();
    let is_wgs84_geo = crs.is_wgs84_degrees();
    let c2p = geo.regular_affine().and_then(|aff| aff.invert());
    let densify = c2p.is_none() || !is_geo_dataset;
    let use_unwrapped = geo.native_x_span().is_some();
    let mut out = Vec::with_capacity(ring.len());
    if ring.len() < 2 {
        return out;
    }
    visit_densified_lonlat(ring, densify, total_vertices_hint, false, |lon, lat| {
        let (sx, sy) =
            lonlat_to_dataset_crs(crs, is_geo_dataset, is_wgs84_geo, lon_shift_deg, lon, lat);
        let px = match &c2p {
            Some(inv) => Some(inv.forward(sx, sy)),
            None if use_unwrapped => geo.crs_to_cell_unwrapped(sx, sy),
            None => geo.crs_to_cell_unwrapped(geo.lon_domain().wrap(sx), sy),
        };
        let (c, r) = px.unwrap_or((f64::NAN, f64::NAN));
        out.push((snap_near_int(c), snap_near_int(r)));
    });
    out
}

#[cfg(test)]
mod tests;
