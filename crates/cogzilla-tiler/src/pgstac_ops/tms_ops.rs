//! Portable (WASM-safe) TMS, CRS extent, polygon-mask, zonal statistics, and mosaic planning
//! helpers shared by pgSTAC routes.

use std::collections::BTreeMap;

use cogzilla_catalog::catalog::CatalogScene;
use cogzilla_kernel::pixel_selection::Selection;
use cogzilla_kernel::point_expr::Program;
use cogzilla_proj::mercator::lonlat_deg_to_mercator;
use cogzilla_proj::{CrsModel, TileCoord, mercator_to_lonlat_deg, tile_bounds_3857};
use cogzilla_raster::Affine2D;
use cogzilla_tms::{TileMatrixDef, TmsDef};
use cogzilla_zonal::PolygonMask;
use serde_json::{Value, json};

use crate::error::TilerError;
use crate::zonal_grid::{Bins, GridShape, StatsOptions, band_statistics, shape_cover_counts};

use super::warp_math::AssetSpec;

fn clamp_wgs84_bbox(b: [f64; 4]) -> [f64; 4] {
    [
        b[0].clamp(-180.0, 180.0),
        b[1].clamp(-90.0, 90.0),
        b[2].clamp(-180.0, 180.0),
        b[3].clamp(-90.0, 90.0),
    ]
}

fn is_invalid_bbox(b: [f64; 4]) -> bool {
    b.iter().any(|c| !c.is_finite()) || b[0] >= b[2] || b[1] >= b[3]
}

fn is_plain_asset(a: &AssetSpec) -> bool {
    a.expression.is_none() && a.indexes.as_ref().is_none_or(|i| i == &[1])
}

/// Closed WGS84 GeoJSON Polygon for `[west, south, east, north]`.
fn wgs84_bbox_polygon(b: [f64; 4]) -> Value {
    json!({
        "type": "Polygon",
        "coordinates": [[[b[0], b[1]], [b[0], b[3]], [b[2], b[3]], [b[2], b[1]], [b[0], b[1]]]]
    })
}

/// Convert an EPSG:3857 `[min_x, min_y, max_x, max_y]` bounding box to a closed WGS84 GeoJSON Polygon.
pub fn bbox_3857_to_wgs84_polygon(bbox: [f64; 4]) -> Value {
    let (w, s) = mercator_to_lonlat_deg(bbox[0], bbox[1]);
    let (e, n) = mercator_to_lonlat_deg(bbox[2], bbox[3]);
    wgs84_bbox_polygon([w, s, e, n])
}

/// The Web Mercator tile's outline in WGS84 as a GeoJSON polygon.
pub fn tile_polygon_wgs84(tile: TileCoord) -> Value {
    let (min_x, min_y, max_x, max_y) = tile_bounds_3857(tile);
    bbox_3857_to_wgs84_polygon([min_x, min_y, max_x, max_y])
}

/// WGS84 GeoJSON polygon covering a tile in any built-in TileMatrixSet.
pub fn tms_tile_polygon_wgs84(
    tms_def: &TmsDef,
    matrix: &TileMatrixDef,
    x: u32,
    y: u32,
) -> Option<Value> {
    let [min_x, min_y, max_x, max_y] = tms_def.tile_bounds_for_matrix(matrix, x, y, 0.0, 256)?;
    if tms_def.epsg == 4326 {
        return Some(wgs84_bbox_polygon(clamp_wgs84_bbox([min_x, min_y, max_x, max_y])));
    }
    let dst_crs = tms_def.crs_model().ok()?;
    let (mut w, mut s, mut e, mut n) =
        (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    const STEPS: usize = 8;
    for i in 0..=STEPS {
        let f = i as f64 / STEPS as f64;
        let px_x = min_x + f * (max_x - min_x);
        let px_y = min_y + f * (max_y - min_y);
        for (px, py) in [(px_x, min_y), (px_x, max_y), (min_x, px_y), (max_x, px_y)] {
            let (lon, lat) = dst_crs.to_lonlat_deg(px, py);
            if lon.is_finite() && lat.is_finite() {
                w = w.min(lon);
                e = e.max(lon);
                s = s.min(lat);
                n = n.max(lat);
            }
        }
    }
    for &pole_lat in &[90.0_f64, -90.0_f64] {
        let (px, py) = dst_crs.from_lonlat_deg(0.0, pole_lat);
        if px.is_finite()
            && py.is_finite()
            && px >= min_x
            && px <= max_x
            && py >= min_y
            && py <= max_y
        {
            w = -180.0;
            e = 180.0;
            if pole_lat > 0.0 {
                n = 90.0;
            } else {
                s = -90.0;
            }
        }
    }
    if !w.is_finite() || !s.is_finite() || !e.is_finite() || !n.is_finite() {
        return None;
    }
    Some(wgs84_bbox_polygon(clamp_wgs84_bbox([w, s, e, n])))
}

/// Compute `tileMatrixSetLimits` JSON entries for a non-WebMercator TMS.
pub fn tms_tile_limits(
    tms_def: &TmsDef,
    minzoom: i64,
    maxzoom: i64,
    bounds: [f64; 4],
) -> Vec<Value> {
    let lo = minzoom.clamp(0, 30);
    let hi = maxzoom.clamp(0, 30);
    tms_def
        .matrices
        .iter()
        .filter_map(|m| {
            let z = m.id.parse::<i64>().ok()?;
            if !(lo..=hi).contains(&z) {
                return None;
            }
            let (c0, c1, r0, r1) = tms_def.tile_limits_for_wgs84_bounds(m, bounds);
            Some(json!({
                "tileMatrix": m.id,
                "minTileRow": r0,
                "maxTileRow": r1,
                "minTileCol": c0,
                "maxTileCol": c1,
            }))
        })
        .collect()
}

/// Clamp `(minzoom, maxzoom)` and compute fallback WGS84 bounds for a non-WebMercator TMS TileJSON.
pub fn tms_tilejson_extent(
    tms_def: &TmsDef,
    minzoom: i64,
    maxzoom: i64,
    has_meta_bounds: bool,
    mut bounds: [f64; 4],
    bbox_to_wgs84: impl FnOnce([f64; 4], &CrsModel) -> Option<[f64; 4]>,
) -> (i64, i64, [f64; 4]) {
    let (tms_min, tms_max) = tms_def
        .matrices
        .iter()
        .filter_map(|m| m.id.parse::<i64>().ok())
        .fold((i64::MAX, i64::MIN), |(lo, hi), z| (lo.min(z), hi.max(z)));
    let (tms_min, tms_max) = if tms_min <= tms_max { (tms_min, tms_max) } else { (0, 24) };
    let minzoom = minzoom.clamp(tms_min, tms_max);
    let maxzoom = maxzoom.clamp(minzoom, tms_max);
    if !has_meta_bounds {
        if tms_def.epsg == 4326 {
            bounds = [-180.0, -90.0, 180.0, 90.0];
        } else if let Some(m0) = tms_def.matrices.first()
            && let Ok(crs) = tms_def.crs_model()
        {
            let x0 = m0.origin_x;
            let y1 = m0.origin_y;
            let x1 = x0 + m0.cell_size * (m0.tile_width as f64) * (m0.matrix_width as f64);
            let y0 = y1 - m0.cell_size * (m0.tile_height as f64) * (m0.matrix_height as f64);
            if let Some(wgs) = bbox_to_wgs84([x0, y0, x1, y1], &crs) {
                bounds = clamp_wgs84_bbox(wgs);
            }
        }
    }
    (minzoom, maxzoom, bounds)
}

/// Compute `(wgs84, mercator, minzoom, maxzoom)` for a projected grid (21 edge samples, rio-tiler rule).
pub fn grid_extent_wgs84_mercator(
    crs: &CrsModel,
    bounds: [f64; 4],
    width: f64,
    height: f64,
    edge_pts: &[(f64, f64)],
) -> ([f64; 4], Option<[f64; 4]>, i64, i64) {
    let lonlat: Vec<(f64, f64)> = edge_pts.iter().map(|&(x, y)| crs.to_lonlat_deg(x, y)).collect();
    let span = |pts: &[(f64, f64)]| -> Option<[f64; 4]> {
        if pts.iter().any(|p| !p.0.is_finite() || !p.1.is_finite()) {
            return None;
        }
        Some(pts.iter().fold(
            [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY],
            |a, p| [a[0].min(p.0), a[1].min(p.1), a[2].max(p.0), a[3].max(p.1)],
        ))
    };
    let wgs84 = span(&lonlat).unwrap_or([-180.0, -90.0, 180.0, 90.0]);
    let merc_pts: Vec<(f64, f64)> = if matches!(crs, CrsModel::Epsg3857) {
        edge_pts.to_vec()
    } else {
        lonlat.iter().map(|&(lon, lat)| lonlat_deg_to_mercator(lon, lat)).collect()
    };
    let mercator = span(&merc_pts);
    let pixel_to_crs = Affine2D {
        a: (bounds[2] - bounds[0]) / width,
        b: 0.0,
        c: bounds[0],
        d: 0.0,
        e: -(bounds[3] - bounds[1]) / height,
        f: bounds[3],
    };
    let (minzoom, maxzoom) =
        crs.web_mercator_zoom_range(&pixel_to_crs, width as u32, height as u32, 1.0);
    (wgs84, mercator, i64::from(minzoom), i64::from(maxzoom))
}

/// Project a WGS84 [`PolygonMask`] onto pixel coordinates of a grid over `bounds`.
pub fn rings_on_grid(
    mask: &PolygonMask,
    bounds: [f64; 4],
    (width, height): (usize, usize),
    mercator: bool,
) -> GridShape {
    let (dx, dy) = (
        (bounds[2] - bounds[0]) / width as f64,
        (bounds[3] - bounds[1]) / height as f64,
    );
    let on_grid = |&(lon, lat): &(f64, f64)| {
        let (across, up) = if mercator { lonlat_deg_to_mercator(lon, lat) } else { (lon, lat) };
        ((across - bounds[0]) / dx, (bounds[3] - up) / dy)
    };
    GridShape {
        polygons: mask
            .polygons
            .iter()
            .map(|p| p.iter().map(|r| r.iter().map(on_grid).collect()).collect())
            .collect(),
        lines: mask.lines.iter().map(|l| l.iter().map(on_grid).collect()).collect(),
        points: mask.points.iter().map(on_grid).collect(),
    }
}

/// Burn a WGS84 [`PolygonMask`] onto a grid, returning per-pixel hit counts (`scale = 1`).
pub fn burn_polygon_counts(
    mask: &PolygonMask,
    bounds: [f64; 4],
    out: (usize, usize),
    mercator: bool,
) -> Result<Vec<u32>, TilerError> {
    let shape = rings_on_grid(mask, bounds, out, mercator);
    shape_cover_counts(&shape, out.0, out.1, 1).map_err(TilerError::BadRequest)
}

/// Burn a WGS84 [`PolygonMask`] onto a grid using GDAL's all-touched rule.
pub fn burn_polygon_mask(
    mask: &PolygonMask,
    bounds: [f64; 4],
    out: (usize, usize),
    mercator: bool,
) -> Result<Vec<bool>, TilerError> {
    Ok(burn_polygon_counts(mask, bounds, out, mercator)?
        .into_iter()
        .map(|n| n > 0)
        .collect())
}

/// Histogram options for a float32 band (matching numpy's float32 `linspace` edges).
pub fn float32_bins(opts: &StatsOptions, band: &[f64]) -> StatsOptions {
    let mut out = opts.clone();
    let Bins::Count(count) = opts.bins else { return out };
    if count == 0 {
        return out;
    }
    let data_min_max = if opts.range.is_none() {
        let (lo, hi) = band
            .iter()
            .filter(|v| v.is_finite())
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &v| {
                (lo.min(v as f32), hi.max(v as f32))
            });
        if lo >= hi || !lo.is_finite() || !hi.is_finite() {
            return out;
        }
        Some((f64::from(lo), f64::from(hi)))
    } else {
        None
    };
    out.bins = Bins::Edges(cogzilla_zonal::histogram::bin_edges(
        count,
        None,
        opts.range,
        data_min_max,
        cogzilla_zonal::HistDtype::Float32,
    ));
    out
}

/// Mask and compute per-band zonal statistics over planes given a [`GridShape`] and [`StatsOptions`].
#[allow(clippy::too_many_arguments)]
pub fn compute_band_statistics_from_planes(
    mut canvas: Vec<Vec<f64>>,
    descriptions: &[String],
    rings: &GridShape,
    width: usize,
    height: usize,
    opts: &StatsOptions,
    cover_scale: usize,
    single: bool,
) -> Result<Value, TilerError> {
    let inside = shape_cover_counts(rings, width, height, 1).map_err(TilerError::BadRequest)?;
    let scale = cover_scale.max(1);
    let coverage: Vec<f32> = if scale == 1 {
        inside.iter().map(|&c| if c > 0 { 1.0 } else { 0.0 }).collect()
    } else {
        let cells = (scale * scale) as f32;
        shape_cover_counts(rings, width, height, scale)
            .map_err(TilerError::BadRequest)?
            .into_iter()
            .map(|c| c as f32 / cells)
            .collect()
    };
    let mut out = serde_json::Map::new();
    for (n, (band, description)) in canvas.iter_mut().zip(descriptions).enumerate() {
        for (v, &hit) in band.iter_mut().zip(&inside) {
            if hit == 0 {
                *v = f64::NAN;
            }
        }
        let stats = if single {
            band_statistics(band, &coverage, description, &float32_bins(opts, band))
        } else {
            band_statistics(band, &coverage, description, opts)
        };
        out.insert(format!("b{}", n + 1), stats);
    }
    Ok(Value::Object(out))
}

/// Whether a mosaic request must be composited via planes rather than the single-pass renderer.
pub fn wants_planes_mosaic(
    expr_raw: Option<&str>,
    selection: Option<Selection>,
    assets: &[AssetSpec],
    max_assets_per_scene: usize,
) -> bool {
    selection.is_some_and(Selection::by_last_band)
        || expr_raw.is_some_and(|e| e.contains(';'))
        || match assets {
            [one] => match (&one.expression, &one.indexes) {
                (Some(own), _) => expr_raw.is_some() || own.contains(';'),
                (None, Some(indexes)) => expr_raw.is_some() || !matches!(indexes.len(), 1 | 3),
                (None, None) => false,
            },
            several => {
                several.len() > max_assets_per_scene
                    || !several.iter().all(is_plain_asset)
                    || (several.len() == 2 && expr_raw.is_none())
            }
        }
}

/// Whether planes band math can parse every expression of the request.
pub fn planes_read_all_exprs(expr_raw: Option<&String>, assets: &[AssetSpec]) -> bool {
    let reads = |e: &String| Program::parse(e, usize::from(u16::MAX)).is_ok_and(|p| p.plain());
    expr_raw.is_none_or(reads) && assets.iter().all(|a| a.expression.as_ref().is_none_or(reads))
}

/// Validate single-pass renderer asset constraints and return `(override_expr, override_bidx)`.
pub fn validate_renderer_assets(
    expr_raw: Option<&str>,
    selection: Option<Selection>,
    assets: &[AssetSpec],
    max_assets_per_scene: usize,
) -> Result<(Option<String>, Option<Vec<u16>>), TilerError> {
    let unsupported = |what: &str| TilerError::BadRequest(format!("{what} is not supported by the renderer"));
    if assets.len() > max_assets_per_scene {
        return Err(unsupported(&format!("more than {max_assets_per_scene} assets per item")));
    }
    if selection.is_some_and(Selection::by_last_band) {
        return Err(unsupported("pixel_selection by the last band"));
    }
    match assets {
        [one] => {
            if let Some(expression) = &one.expression {
                if expr_raw.is_some() {
                    return Err(unsupported("an `expression` on top of an asset's own expression"));
                }
                if expression.contains(';') {
                    return Err(unsupported("an asset expression with several results"));
                }
                Ok((Some(expression.clone()), None))
            } else if let Some(indexes) = &one.indexes {
                if expr_raw.is_some() {
                    return Err(unsupported("an `expression` over bands chosen with `bidx`"));
                }
                if !matches!(indexes.len(), 1 | 3) {
                    return Err(unsupported("`bidx` with a number of bands other than one or three"));
                }
                Ok((None, Some(indexes.clone())))
            } else {
                Ok((None, None))
            }
        }
        several => {
            if !several.iter().all(is_plain_asset) {
                return Err(unsupported("options other than `bidx=1` when several assets are given"));
            }
            Ok((None, None))
        }
    }
}

/// Convert raw item fields into a [`CatalogScene`] with asset hrefs resolved relative to `self_href`.
pub fn mosaic_item_assets_to_catalog_scene(
    id: &str,
    collection: Option<&str>,
    bbox: Option<[f64; 4]>,
    raw_assets: &BTreeMap<String, Value>,
    self_href: Option<&str>,
) -> CatalogScene {
    let mut assets = BTreeMap::new();
    for (name, val) in raw_assets {
        if let Some(raw_href) = val.get("href").and_then(Value::as_str) {
            let resolved = match self_href {
                Some(base) if !base.is_empty() => crate::stac::resolve_href(base, raw_href),
                _ => raw_href.to_string(),
            };
            assets.insert(name.clone(), resolved);
        }
    }
    CatalogScene {
        id: Some(id.to_string()),
        collection: collection.map(str::to_string),
        bbox_wgs84: bbox,
        assets,
    }
}

/// Parse non-WebMercator TMS tile address `(z, x, y)`.
/// Returns `Err("z" | "x")` for invalid integer path segments, `Ok(None)` when out-of-grid.
pub fn parse_tms_tile_addr(
    tms_def: &'static TmsDef,
    zs: &str,
    xs: &str,
    y: u32,
) -> Result<Option<(&'static TileMatrixDef, u32, u32)>, &'static str> {
    let _z = zs.parse::<i32>().map_err(|_| "z")?;
    let x = xs.parse::<u32>().map_err(|_| "x")?;
    let Some(m) = tms_def.matrix_by_id(zs) else { return Ok(None) };
    if (x as u64) >= m.matrix_width || (y as u64) >= m.matrix_height {
        return Ok(None);
    }
    Ok(Some((m, x, y)))
}

/// Validation error for `pixel_selection` + `quality_expr` query parameters.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PixelSelectionParamError {
    /// Unknown `pixel_selection` value (maps to HTTP 422 validation error).
    #[error("{0}")]
    InvalidSelection(String),
    /// Incompatible `pixel_selection` / `quality_expr` pairing (maps to HTTP 400).
    #[error("{0}")]
    IncompatibleQualityExpr(String),
}

impl From<PixelSelectionParamError> for TilerError {
    fn from(err: PixelSelectionParamError) -> Self {
        Self::BadRequest(err.to_string())
    }
}

/// Validate `pixel_selection` + `quality_expr` pairing.
///
/// Parses `pixel_selection` via the canonical [`Selection`] `FromStr` implementation
/// (supporting case-insensitive names, surrounding whitespace, and aliases such as `std`
/// and `p1`..`p99` / `percentile_1`..`percentile_99`). `first` normalizes to `None` to
/// stay on the single-pass fast path.
pub fn parse_pixel_selection_with_quality(
    raw_sel: Option<&str>,
    quality_expr: Option<&str>,
) -> Result<Option<Selection>, PixelSelectionParamError> {
    let selection = match raw_sel {
        None => None,
        Some(name) => match name.parse::<Selection>() {
            Ok(Selection::First) => None,
            Ok(method) => Some(method),
            Err(err) => {
                return Err(PixelSelectionParamError::InvalidSelection(err.to_string()));
            }
        },
    };
    if quality_expr.is_some() {
        if selection.is_none_or(|s| !s.accepts_quality_expr()) {
            let name = selection.map_or_else(|| "first".into(), Selection::name);
            return Err(PixelSelectionParamError::IncompatibleQualityExpr(format!(
                "quality_expr requires pixel_selection=quality_high or quality_low (got {name})"
            )));
        }
    } else if let Some(method) = selection
        && method.requires_quality_expr()
    {
        return Err(PixelSelectionParamError::IncompatibleQualityExpr(format!(
            "pixel_selection={} requires 'quality_expr'",
            method.name()
        )));
    }
    Ok(selection)
}

pub use crate::geo::pad_degenerate_wgs84_bbox;

/// Resolved part bounding boxes in `(drawn_crs_bbox, wgs84_bbox)` order.
pub type ResolvedPartBboxes = ([f64; 4], [f64; 4]);

/// Reproject a part bbox from `(given_crs, given_epsg)` through WGS84 to `(drawn_crs, drawn_epsg)`.
/// Returns `Ok(None)` when a posted mask covers a zero-area point/line (HTTP 204).
#[allow(clippy::too_many_arguments)]
pub fn resolve_part_bboxes(
    bbox: [f64; 4],
    given_epsg: u16,
    given_crs: &CrsModel,
    drawn_epsg: u16,
    drawn_crs: &CrsModel,
    has_mask: bool,
    to_wgs84: impl FnOnce([f64; 4], &CrsModel) -> Result<[f64; 4], TilerError>,
    reproj_wgs84: impl FnOnce([f64; 4], &CrsModel) -> Result<[f64; 4], TilerError>,
) -> Result<Option<ResolvedPartBboxes>, TilerError> {
    let corners = |b: [f64; 4], to: fn(f64, f64) -> (f64, f64)| {
        let ((w, s), (e, n)) = (to(b[0], b[1]), to(b[2], b[3]));
        [w, s, e, n]
    };
    let in_degrees = match given_epsg {
        4326 => bbox,
        3857 => corners(bbox, mercator_to_lonlat_deg),
        _ => to_wgs84(bbox, given_crs)?,
    };
    const MERCATOR_EDGE: f64 = cogzilla_proj::WEB_MERCATOR_MAX_LAT;
    if drawn_epsg == 3857
        && given_epsg != 3857
        && (in_degrees[1] < -MERCATOR_EDGE || in_degrees[3] > MERCATOR_EDGE)
    {
        return Err(TilerError::BadRequest(
            "the box reaches past the edge of Web Mercator, 85.05 degrees north or south".into(),
        ));
    }
    let out_bbox = if drawn_epsg == given_epsg {
        bbox
    } else {
        match drawn_epsg {
            4326 => in_degrees,
            3857 => corners(in_degrees, lonlat_deg_to_mercator),
            _ => reproj_wgs84(in_degrees, drawn_crs)?,
        }
    };
    if is_invalid_bbox(out_bbox) {
        if has_mask && out_bbox.iter().all(|c| c.is_finite()) && (out_bbox[0] == out_bbox[2] || out_bbox[1] == out_bbox[3]) {
            return Ok(None);
        }
        return Err(TilerError::BadRequest(
            "the box has no area in the coordinate system asked for".into(),
        ));
    }
    Ok(Some((in_degrees, out_bbox)))
}

/// Resolve `(bounds, epsg)` for an item `bbox` route's `Content-Bbox` / `Content-Crs` headers.
pub fn resolve_item_bbox_placed(
    bbox: [f64; 4],
    coord_crs_raw: Option<&str>,
    dst_crs_raw: Option<&str>,
    parse_crs: impl Fn(&str) -> Option<(CrsModel, u16)>,
    to_wgs84: impl FnOnce([f64; 4], &CrsModel) -> Option<[f64; 4]>,
    reproj_wgs84: impl FnOnce([f64; 4], &CrsModel) -> Option<[f64; 4]>,
) -> Option<([f64; 4], u16)> {
    let parse_sys = |raw: Option<&str>, default: (CrsModel, u16)| match raw {
        None => Some(default),
        Some(s) => parse_crs(s),
    };
    let (given_crs, given_epsg) = parse_sys(coord_crs_raw, (CrsModel::Geographic, 4326))?;
    let (drawn_crs, drawn_epsg) = parse_sys(dst_crs_raw, (given_crs.clone(), given_epsg))?;
    let bounds = if given_epsg == drawn_epsg {
        bbox
    } else {
        let wgs_bbox = to_wgs84(bbox, &given_crs)?;
        if drawn_epsg == 4326 { wgs_bbox } else { reproj_wgs84(wgs_bbox, &drawn_crs)? }
    };
    if is_invalid_bbox(bounds) {
        return None;
    }
    Some((bounds, drawn_epsg))
}

/// Convert `(x, y)` in `coord_crs` to WGS84 `(lon, lat)` degrees.
pub fn coords_in_degrees(
    coord_crs_3857: bool,
    coord_crs: Option<&CrsModel>,
    raw_coord_crs: Option<&str>,
    x: f64,
    y: f64,
    parse_crs: impl FnOnce(&str) -> Option<(CrsModel, u16)>,
) -> Result<(f64, f64), TilerError> {
    let (lon, lat) = if coord_crs_3857 {
        mercator_to_lonlat_deg(x, y)
    } else if let Some(crs) = coord_crs {
        crs.to_lonlat_deg(x, y)
    } else if let Some(raw) = raw_coord_crs {
        let (crs, epsg) = parse_crs(raw).ok_or_else(|| {
            TilerError::BadRequest(format!(
                "coord_crs '{}' is not supported on pgSTAC mosaic routes",
                raw.to_ascii_lowercase()
            ))
        })?;
        if epsg == 4326 { (x, y) } else { crs.to_lonlat_deg(x, y) }
    } else {
        (x, y)
    };
    if !lon.is_finite() || !lat.is_finite() {
        return Err(TilerError::BadRequest(
            "coordinates are outside the domain of coord_crs".into(),
        ));
    }
    Ok((lon, lat))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn mosaic_item_assets_to_catalog_scene_resolves_relative_hrefs() {
        let assets: std::collections::BTreeMap<String, Value> = [
            ("red".into(), json!({"href": "B04.tif"})),
            ("nir".into(), json!({"href": "https://example.com/B08.tif"})),
        ]
        .into_iter()
        .collect();
        let scene = mosaic_item_assets_to_catalog_scene(
            "item-1",
            Some("sentinel-2"),
            Some([-122.5, 37.7, -122.3, 37.8]),
            &assets,
            Some("https://stac.example.com/items/scene/item.json"),
        );
        assert_eq!(scene.id.as_deref(), Some("item-1"));
        assert_eq!(scene.collection.as_deref(), Some("sentinel-2"));
        assert_eq!(
            scene.assets.get("red").map(String::as_str),
            Some("https://stac.example.com/items/scene/B04.tif")
        );
        assert_eq!(
            scene.assets.get("nir").map(String::as_str),
            Some("https://example.com/B08.tif")
        );
    }

    #[test]
    fn parse_pixel_selection_with_quality_accepts_canonical_names_and_aliases() {
        assert_eq!(parse_pixel_selection_with_quality(None, None), Ok(None));
        assert_eq!(parse_pixel_selection_with_quality(Some("first"), None), Ok(None));
        assert_eq!(parse_pixel_selection_with_quality(Some("  FIRST  "), None), Ok(None));

        let cases = [
            ("highest", Selection::Highest),
            ("lowest", Selection::Lowest),
            ("mean", Selection::Mean),
            ("median", Selection::Median),
            ("stdev", Selection::Stdev),
            ("std", Selection::Stdev),
            ("count", Selection::Count),
            ("lastbandlow", Selection::LastBandLow),
            ("lastbandhigh", Selection::LastBandHigh),
            ("iqr", Selection::Iqr),
            ("medoid", Selection::Medoid),
            ("p1", Selection::Percentile(1)),
            ("p25", Selection::Percentile(25)),
            ("p50", Selection::Median),
            ("p99", Selection::Percentile(99)),
            ("percentile_1", Selection::Percentile(1)),
            ("percentile_25", Selection::Percentile(25)),
            ("percentile_50", Selection::Median),
            ("percentile_99", Selection::Percentile(99)),
            ("  MEAN  ", Selection::Mean),
            ("\tStd\n", Selection::Stdev),
            (" P75 ", Selection::Percentile(75)),
            (" Percentile_10 ", Selection::Percentile(10)),
            ("LASTBANDHIGH", Selection::LastBandHigh),
        ];
        for (raw, expected) in cases {
            assert_eq!(
                parse_pixel_selection_with_quality(Some(raw), None),
                Ok(Some(expected)),
                "input: {raw:?}"
            );
        }
    }

    #[test]
    fn parse_pixel_selection_with_quality_enforces_quality_expr_pairing() {
        for (raw, expected) in [
            ("quality_high", Selection::QualityHigh),
            ("qualityhigh", Selection::QualityHigh),
            ("  QualityHigh  ", Selection::QualityHigh),
            ("quality_low", Selection::QualityLow),
            ("qualitylow", Selection::QualityLow),
            ("  QUALITY_LOW ", Selection::QualityLow),
        ] {
            assert_eq!(
                parse_pixel_selection_with_quality(Some(raw), Some("b1")),
                Ok(Some(expected)),
                "with quality_expr for {raw:?}"
            );
            assert_eq!(
                parse_pixel_selection_with_quality(Some(raw), None),
                Err(PixelSelectionParamError::IncompatibleQualityExpr(format!(
                    "pixel_selection={} requires 'quality_expr'",
                    expected.name()
                ))),
                "without quality_expr for {raw:?}"
            );
        }

        for (raw, got) in [(None, "first"), (Some("first"), "first"), (Some("MEAN"), "mean")] {
            assert_eq!(
                parse_pixel_selection_with_quality(raw, Some("b1")),
                Err(PixelSelectionParamError::IncompatibleQualityExpr(format!(
                    "quality_expr requires pixel_selection=quality_high or quality_low (got {got})"
                ))),
                "quality_expr rejected for {raw:?}"
            );
        }
    }

    #[test]
    fn parse_pixel_selection_with_quality_rejects_invalid_values() {
        for invalid in [
            "",
            "   ",
            "bogus",
            "p0",
            "p100",
            "p-5",
            "percentile_",
            "percentile_0",
            "percentile_100",
        ] {
            let expected_err = invalid.parse::<Selection>().unwrap_err().to_string();
            assert_eq!(
                parse_pixel_selection_with_quality(Some(invalid), None),
                Err(PixelSelectionParamError::InvalidSelection(expected_err)),
                "invalid input: {invalid:?}"
            );
        }
    }
}
